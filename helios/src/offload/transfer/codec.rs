// SPDX-License-Identifier: Apache-2.0

use super::{
    gpu_codec::{GpuRankCodec, PreparedGpuDecodeBatch, PreparedGpuDecodeUnit},
    *,
};
use super::super::OffloadPriority;
use crate::cuda::PinnedHost;
use flare_selene::{
    codec_copy::{DecodeCounters, DecodeStats, Window},
    offload::KvCompression,
    shared::{
        codec::{Checksum, Plan},
        gpu_codec::{DeviceSpan, GpuPlan},
        packed,
        wire::{
            PackedUnit,
            packed_unit::{Kind, Representation},
        },
    },
};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};

pub(crate) type SharedGpuCodecs = Arc<Mutex<HashMap<(usize, usize), Weak<Mutex<GpuRankCodec>>>>>;

fn cpu_pool() -> flare_selene::Result<&'static rayon::ThreadPool> {
    flare_selene::shared::codec::cpu_pool()
        .map_err(|e| flare_selene::geometry::invalid(e.to_string()))
}

struct CpuCodec {
    page: Plan,
    row: Plan,
    gpu_page: GpuPlan,
    gpu_row: GpuPlan,
    staging: PinnedHost,
    staging_alias: u64,
    encode_buf: Vec<u8>,
}

impl CpuCodec {
    // A restore may overwrite pinned staging but never the capture encoder's
    // output buffer. Its max packet covers the entire staging allocation.
    fn capture_spans<S: AsRef<[DeviceSpan]>>(
        &mut self,
        stream: &Stream,
        event: &Event,
        gate: Option<&TimedGate<'_, '_>>,
        spans: &[(usize, S)],
        bytes: usize,
    ) -> Result<()> {
        let cursor = gate.and_then(TimedGate::cursor);
        if cursor.is_some_and(|c| c.batch.get() != 0) {
            self.staging.bytes_mut()[..bytes].copy_from_slice(&self.encode_buf[..bytes]);
        }
        let result = copy_spans_batch(stream, event, gate, Direction::Out, spans, self.staging_alias);
        if gate.is_some_and(|g| g.paused.get()) && cursor.is_some_and(|c| c.batch.get() != 0) {
            self.encode_buf[..bytes].copy_from_slice(&self.staging.bytes()[..bytes]);
        }
        result
    }
}

struct GpuCodec {
    codec: Arc<Mutex<GpuRankCodec>>,
    page_batch_cap: usize,
}

pub(super) struct RankCodec {
    write_mode: KvCompression,
    cpu_profile: [u8; 32],
    gpu_profile: [u8; 32],
    cpu: CpuCodec,
    gpu: Option<GpuCodec>,
}

impl RankCodec {
    fn original_bytes(&self, row: bool) -> usize {
        if row {
            self.cpu.row.original_bytes()
        } else {
            self.cpu.page.original_bytes()
        }
    }

    pub(super) fn new(
        rank: usize,
        context: usize,
        stream: &Stream,
        event: &Event,
        geometry: &CacheGeometry,
        gpu_cubin: Option<&[u8]>,
        shared_gpu: Option<&SharedGpuCodecs>,
    ) -> Result<Self> {
        let ([page, row], cpu_profile) = flare_selene::shared::codec_layout::plans_and_profile(
            geometry,
            flare_selene::shared::codec_layout::REVISION_CPU,
        )
        .map_err(|e| invalid(e.to_string()))?;
        let gpu_profile = flare_selene::shared::codec_layout::profile(
            geometry,
            flare_selene::shared::codec_layout::REVISION_GPU,
        )
        .map_err(|e| invalid(e.to_string()))?;

        // Both Cpu and Gpu modes keep one CPU pinned staging buffer so Gpu mode can
        // transparently decode existing ZKV1 checkpoints and Literal shares.
        let bytes = page.original_bytes().max(row.original_bytes());
        let staging = stream.mapped_host_buffer(bytes)?;
        let staging_alias = stream.mapped_address(&staging)? as u64;
        let encode_buf = if geometry.placement == KvCompression::Cpu {
            vec![0; page.max_packet().max(row.max_packet())]
        } else {
            Vec::new()
        };

        // Always derive lightweight CPU-side `GpuPlan` metadata (0 GPU VRAM) so both
        // `cpu` and `gpu` modes can natively decode `GKV1/v2` checkpoints.
        let gpu_page = GpuPlan::from_plan(&page).map_err(|e| invalid(e.to_string()))?;
        let gpu_row = GpuPlan::from_plan(&row).map_err(|e| invalid(e.to_string()))?;

        // Only GPU mode loads the embedded GPU codec cubin and allocates the
        // worker-owned per-rank GPU workspace; CPU mode allocates no GPU VRAM.
        let gpu = match geometry.placement {
            KvCompression::Gpu => {
                let cubin = gpu_cubin
                    .ok_or_else(|| invalid("missing embedded GPU codec module for rank"))?;
                let max_spans = geometry.planes.len().max(1);
                let make_codec = || -> Result<Arc<Mutex<GpuRankCodec>>> {
                    Ok(Arc::new(Mutex::new(
                        GpuRankCodec::new(&gpu_page, &gpu_row, max_spans, cubin, stream, event)
                            .map_err(|e| invalid(e.to_string()))?,
                    )))
                };
                let codec = if let Some(shared) = shared_gpu {
                    let mut map = shared.lock().unwrap();
                    if let Some(existing) = map.get(&(context, rank)).and_then(Weak::upgrade) {
                        existing
                    } else {
                        let created = make_codec()?;
                        map.insert((context, rank), Arc::downgrade(&created));
                        created
                    }
                } else {
                    make_codec()?
                };
                let page_batch_cap = codec.lock().unwrap().page_batch_cap();
                Some(GpuCodec {
                    codec,
                    page_batch_cap,
                })
            }
            KvCompression::Cpu | KvCompression::Off => None,
        };

        // Initialize the shared CPU KV-codec rayon pool while the opening thread still
        // holds the full process cpuset, before flare-model narrows to high-capacity CPUs.
        let _ = cpu_pool().map_err(|e| invalid(e.to_string()))?;

        Ok(Self {
            write_mode: geometry.placement,
            cpu_profile,
            gpu_profile,
            cpu: CpuCodec {
                page,
                row,
                gpu_page,
                gpu_row,
                staging,
                staging_alias,
                encode_buf,
            },
            gpu,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run(
        &mut self,
        rank: usize,
        geometry: &CacheGeometry,
        layout: &RankLayout,
        stream: &Stream,
        event: &Event,
        copy_gate: Option<&TimedGate<'_, '_>>,
        counters: Option<&DecodeCounters>,
        job: &Job,
        window: &Window,
    ) -> Result<u64> {
        let mut stats = DecodeStats::default();
        let cursor = copy_gate.and_then(TimedGate::cursor);
        if let Some(c) = cursor {
            stats.transform_ns = c.transform_ns.get();
        }
        let result = match job.direction {
            Direction::In => self.restore_window(
                rank,
                geometry,
                layout,
                stream,
                event,
                copy_gate,
                job,
                window,
                &mut stats,
            ),
            Direction::Out => self.capture_window(
                rank,
                geometry,
                layout,
                stream,
                event,
                copy_gate,
                job,
                window,
                &mut stats,
            ),
        };
        if let Some(c) = cursor && copy_gate.is_some_and(|g| g.paused.get()) {
            c.transform_ns.set(stats.transform_ns);
            return result;
        }
        if let Some(counters) = counters {
            let mut totals = counters.lock().unwrap();
            totals.transform_ns += stats.transform_ns;
            totals.stored_bytes += stats.stored_bytes;
            match &result {
                Ok(_) => {
                    totals.original_bytes +=
                        self.original_bytes(false) as u64 * job.pages.len() as u64;
                    if job.row.is_some() {
                        totals.original_bytes += self.original_bytes(true) as u64;
                    }
                }
                Err(error) => {
                    totals.failed_windows += 1;
                    if let Some(cause) = error.carried() {
                        match cause.downcast_ref::<Checksum>() {
                            Some(Checksum::Stored) => totals.stored_failures += 1,
                            Some(Checksum::Original) => totals.original_failures += 1,
                            None => {}
                        }
                    }
                }
            }
        }
        if result.is_err() {
            stream.synchronize()?;
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn capture_window(
        &mut self,
        rank: usize,
        geometry: &CacheGeometry,
        layout: &RankLayout,
        stream: &Stream,
        event: &Event,
        copy_gate: Option<&TimedGate<'_, '_>>,
        job: &Job,
        window: &Window,
        stats: &mut DecodeStats,
    ) -> Result<u64> {
        let capture = window
            .capture
            .as_ref()
            .ok_or_else(|| invalid("capture job missing capture target"))?;
        reject_duplicate_pages(job)?;
        let first = window.first;
        let cursor = copy_gate.and_then(TimedGate::cursor);
        let first_page = cursor.map_or(0, |c| c.pages.get());
        let mut transferred = (first_page * self.original_bytes(false)) as u64;
        let mut stored = cursor.map_or(0, |c| c.stored.get());
        let checkpoint_pages = |count, stored| {
            if let Some(c) = cursor {
                c.pages.set(count);
                c.stored.set(stored);
            }
        };
        match self.write_mode {
            KvCompression::Gpu => {
                let page_bytes = self.original_bytes(false);
                let page_plan = &self.cpu.gpu_page;
                let gpu = self
                    .gpu
                    .as_mut()
                    .ok_or_else(|| invalid("GPU codec unavailable"))?;
                let batch_cap = if page_plan.num_mats() == 0 && page_plan.num_chunks() > 0 {
                    gpu.page_batch_cap
                } else {
                    1
                };
                if batch_cap > 1 && job.pages.len() > 1 {
                    let mut page_offset = first_page;
                    if let Some(gate) = copy_gate {
                        // With CopyEngineGate attached, pace background D2H captures in
                        // configured quanta (default 4 MiB, or one whole page when a single
                        // page exceeds the configured quantum). Under normal load, drop the
                        // gate lease immediately after D2H sync before CPU slab emission;
                        // under urgent backpressure, reuse the wave lease across consecutive
                        // chunks until the duty-cycle deadline expires or an urgent restore
                        // arrives, always acquiring CopyEngineGate before the codec mutex
                        // and releasing the codec mutex between chunks so foreground restores
                        // can claim GPU decode without waiting out the full wave.
                        let gated_batch_cap =
                            gated_gpu_page_batch_cap(batch_cap, page_bytes, Some(gate.gate()));
                        run_gated_gpu_codec_wave(
                            gate,
                            &gpu.codec,
                            job.pages[first_page..].chunks(gated_batch_cap),
                            |chunk| {
                                let mut units = Vec::with_capacity(chunk.len());
                                let mut spans_per_page = Vec::with_capacity(chunk.len());
                                for (i, (page, _)) in chunk.iter().enumerate() {
                                    spans_per_page.push(device_spans(
                                        geometry,
                                        layout,
                                        false,
                                        u64::from(page.0),
                                    )?);
                                    units.push(PackedUnit {
                                        kind: Kind::Page as i32,
                                        logical_index: first + (page_offset + i) as u64,
                                        stored_rank: rank as u32,
                                        ..Default::default()
                                    });
                                }
                                let next_page_offset = page_offset + chunk.len();
                                page_offset = next_page_offset;
                                Ok((units, spans_per_page, next_page_offset))
                            },
                            |(units, spans_per_page, next_page_offset), guard, ce, has_more| {
                                let start = Instant::now();
                                let res = guard.encode_pages_batch_with_release(
                                    page_plan,
                                    &units,
                                    &self.gpu_profile,
                                    &spans_per_page,
                                    stream,
                                    event,
                                    |bytes| {
                                        if let Some(lease) = ce.as_mut() {
                                            lease.record_capture_payload(bytes);
                                        }
                                        crate::offload::copy_gate::OffloadBatchGuard::release_unless_continuing(
                                            ce,
                                            has_more && !gate.should_yield_capture(),
                                        );
                                    },
                                    |unit, bytes| capture.push_slice(unit, bytes),
                                );
                                let stored_len = drain_on_err(stream, event, copy_gate, res)?;
                                stats.transform_ns += start.elapsed().as_nanos() as u64;
                                stored += stored_len;
                                checkpoint_pages(next_page_offset, stored);
                                Ok(())
                            },
                        )?;
                    } else {
                        // Without CopyEngineGate, pipeline up to 4 batches per wave so host slab
                        // copies overlap with GPU encoding while bounding span-list allocation.
                        const MAX_PIPELINE_BATCHES: usize = 4;
                        let wave_pages = batch_cap * MAX_PIPELINE_BATCHES;
                        for wave in job.pages.chunks(wave_pages) {
                            let mut owned_batches: Vec<(Vec<PackedUnit>, Vec<Vec<DeviceSpan>>)> =
                                Vec::with_capacity(wave.len().div_ceil(batch_cap));
                            for chunk in wave.chunks(batch_cap) {
                                let mut units = Vec::with_capacity(chunk.len());
                                let mut spans_per_page = Vec::with_capacity(chunk.len());
                                for (i, (page, _)) in chunk.iter().enumerate() {
                                    spans_per_page.push(device_spans(
                                        geometry,
                                        layout,
                                        false,
                                        u64::from(page.0),
                                    )?);
                                    units.push(PackedUnit {
                                        kind: Kind::Page as i32,
                                        logical_index: first + (page_offset + i) as u64,
                                        stored_rank: rank as u32,
                                        ..Default::default()
                                    });
                                }
                                owned_batches.push((units, spans_per_page));
                                page_offset += chunk.len();
                            }
                            let batch_refs: Vec<(&[PackedUnit], &[Vec<DeviceSpan>])> =
                                owned_batches
                                    .iter()
                                    .map(|(u, s)| (u.as_slice(), s.as_slice()))
                                    .collect();
                            let (stored_len, elapsed) =
                                with_gpu_codec_gate(None, &gpu.codec, |codec| {
                                    let start = Instant::now();
                                    let res = codec.encode_pages_batches_with(
                                        page_plan,
                                        &batch_refs,
                                        &self.gpu_profile,
                                        stream,
                                        event,
                                        |unit, bytes| capture.push_slice(unit, bytes),
                                    );
                                    Ok((
                                        drain_on_err(stream, event, None, res)?,
                                        start.elapsed(),
                                    ))
                                })?;
                            stats.transform_ns += elapsed.as_nanos() as u64;
                            stored += stored_len;
                        }
                    }
                    transferred += (page_bytes * (job.pages.len() - first_page)) as u64;
                } else {
                    for (i, (page, _)) in job.pages.iter().enumerate().skip(first_page) {
                        let spans = device_spans(geometry, layout, false, u64::from(page.0))?;
                        let base_unit = PackedUnit {
                            kind: Kind::Page as i32,
                            logical_index: first + i as u64,
                            stored_rank: rank as u32,
                            ..Default::default()
                        };
                        let (stored_len, elapsed) = with_gpu_codec_releasing_gate(
                            copy_gate,
                            &gpu.codec,
                            |codec, ce| {
                                let start = Instant::now();
                                let res = codec.encode_from_device_with_release(
                                    page_plan,
                                    base_unit,
                                    &self.gpu_profile,
                                    &spans,
                                    stream,
                                    event,
                                    |bytes| {
                                        if let Some(lease) = ce.take() { lease.complete_capture(bytes); }
                                    },
                                    |unit, bytes| {
                                        let slen = unit.stored_length;
                                        capture.push_slice(unit, bytes);
                                        slen
                                    },
                                );
                                Ok((
                                    drain_on_err(stream, event, copy_gate, res)?,
                                    start.elapsed(),
                                ))
                            },
                        )?;
                        stats.transform_ns += elapsed.as_nanos() as u64;
                        stored += stored_len;
                        transferred += page_bytes as u64;
                        checkpoint_pages(i + 1, stored);
                    }
                }
                if let Some((slot, _)) = &job.row {
                    let n = self.cpu.row.original_bytes();
                    let spans = device_spans(geometry, layout, true, u64::from(slot.0))?;
                    let base_unit = PackedUnit {
                        kind: Kind::Row as i32,
                        logical_index: 0,
                        stored_rank: rank as u32,
                        ..Default::default()
                    };
                    let (stored_len, elapsed) =
                        with_gpu_codec_releasing_gate(copy_gate, &gpu.codec, |codec, ce| {
                            let start = Instant::now();
                            let res = codec.encode_from_device_with_release(
                                &self.cpu.gpu_row,
                                base_unit,
                                &self.gpu_profile,
                                &spans,
                                stream,
                                event,
                                |bytes| {
                                    if let Some(lease) = ce.take() { lease.complete_capture(bytes); }
                                },
                                |unit, bytes| {
                                    let slen = unit.stored_length;
                                    capture.push_slice(unit, bytes);
                                    slen
                                },
                            );
                            Ok((
                                drain_on_err(stream, event, copy_gate, res)?,
                                start.elapsed(),
                            ))
                        })?;
                    stats.transform_ns += elapsed.as_nanos() as u64;
                    stored += stored_len;
                    transferred += n as u64;
                }
            }
            KvCompression::Cpu | KvCompression::Off => {
                let pool = cpu_pool()?;
                // Batch multiple pages into the existing pinned staging buffer (sized for
                // max(page, row)): one D2H burst + one sync, then parallel Rayon encode.
                let page_bytes = self.cpu.page.original_bytes();
                let batch_cap = (self.cpu.staging.bytes().len() / page_bytes.max(1)).max(1);
                let mut page_offset = first_page;
                for chunk in job.pages[first_page..].chunks(batch_cap) {
                    let mut batch_spans = Vec::with_capacity(chunk.len());
                    for (slot_idx, (page, _)) in chunk.iter().enumerate() {
                        let spans = device_spans(geometry, layout, false, u64::from(page.0))?;
                        let slot_start = slot_idx * page_bytes;
                        zero_span_gaps(
                            &mut self.cpu.staging.bytes_mut()[slot_start..slot_start + page_bytes],
                            &spans,
                        );
                        batch_spans.push((slot_start, spans));
                    }
                    self.cpu.capture_spans(stream, event, copy_gate, &batch_spans, chunk.len() * page_bytes)?;
                    let start = Instant::now();
                    let staging = self.cpu.staging.bytes();
                    let page_plan = &self.cpu.page;
                    let profile = &self.cpu_profile;
                    let encoded: Result<Vec<(PackedUnit, Vec<u8>)>> = if chunk.len() == 1 {
                        let base_unit = PackedUnit {
                            kind: Kind::Page as i32,
                            logical_index: first + page_offset as u64,
                            stored_rank: rank as u32,
                            ..Default::default()
                        };
                        let (unit, used) = page_plan
                            .encode_capture(
                                base_unit,
                                profile,
                                &staging[..page_bytes],
                                &mut self.cpu.encode_buf,
                                Some(pool),
                            )
                            .map_err(decode_error)?;
                        Ok(vec![(unit, self.cpu.encode_buf[..used].to_vec())])
                    } else {
                        let max_pkt = page_plan.max_packet();
                        pool.install(|| {
                            (0..chunk.len())
                                .into_par_iter()
                                .map(|slot_idx| {
                                    let base_unit = PackedUnit {
                                        kind: Kind::Page as i32,
                                        logical_index: first + (page_offset + slot_idx) as u64,
                                        stored_rank: rank as u32,
                                        ..Default::default()
                                    };
                                    let slot_start = slot_idx * page_bytes;
                                    let mut out = vec![0u8; max_pkt];
                                    let (unit, used) = page_plan
                                        .encode_capture(
                                            base_unit,
                                            profile,
                                            &staging[slot_start..slot_start + page_bytes],
                                            &mut out,
                                            None,
                                        )
                                        .map_err(decode_error)?;
                                    out.truncate(used);
                                    Ok((unit, out))
                                })
                                .collect()
                        })
                    };
                    let encoded = encoded?;
                    stats.transform_ns += start.elapsed().as_nanos() as u64;
                    for (unit, bytes) in encoded {
                        stored += unit.stored_length;
                        capture.push(unit, bytes);
                        transferred += page_bytes as u64;
                    }
                    page_offset += chunk.len();
                    checkpoint_pages(page_offset, stored);
                }
                if let Some((slot, _)) = &job.row {
                    let n = self.cpu.row.original_bytes();
                    let spans = device_spans(geometry, layout, true, u64::from(slot.0))?;
                    zero_span_gaps(&mut self.cpu.staging.bytes_mut()[..n], &spans);
                    self.cpu.capture_spans(stream, event, copy_gate, &[(0, spans)], n)?;
                    let base_unit = PackedUnit {
                        kind: Kind::Row as i32,
                        logical_index: 0,
                        stored_rank: rank as u32,
                        ..Default::default()
                    };
                    let start = Instant::now();
                    let (unit, used) = self
                        .cpu
                        .row
                        .encode_capture(
                            base_unit,
                            &self.cpu_profile,
                            &self.cpu.staging.bytes()[..n],
                            &mut self.cpu.encode_buf,
                            Some(pool),
                        )
                        .map_err(decode_error)?;
                    stats.transform_ns += start.elapsed().as_nanos() as u64;
                    stored += unit.stored_length;
                    capture.push(unit, self.cpu.encode_buf[..used].to_vec());
                    transferred += n as u64;
                }
            }
        }
        stats.stored_bytes = stored;
        Ok(transferred)
    }

    fn decode_route(&self, u: &PackedUnit, representation: Representation) -> Result<DecodeRoute> {
        let plan = if u.kind == Kind::Row as i32 { &self.cpu.gpu_row } else { &self.cpu.gpu_page };
        DecodeRoute::for_unit(u, representation, &self.cpu_profile, &self.gpu_profile, plan, self.gpu.is_some())
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_pages_cpu_batch(
        &mut self,
        items: &[(&PackedUnit, DecodeRoute, &[&[u8]])],
        batch_spans: &[(usize, &[DeviceSpan])],
        stream: &Stream,
        event: &Event,
        copy_gate: Option<&TimedGate<'_, '_>>,
        stats: &mut DecodeStats,
    ) -> Result<()> {
        let pool = cpu_pool()?;
        let page_bytes = self.cpu.page.original_bytes();
        let staging_slice = &mut self.cpu.staging.bytes_mut()[..items.len() * page_bytes];
        let page_plan = &self.cpu.page;
        let gpu_page_plan = &self.cpu.gpu_page;
        let start = Instant::now();
        if items.len() == 1 {
            let (u, route, chunks) = &items[0];
            decode_unit_cpu(
                u,
                *route,
                chunks,
                staging_slice,
                page_plan,
                gpu_page_plan,
                Some(pool),
            )?;
        } else {
            pool.install(|| -> Result<()> {
                staging_slice
                    .par_chunks_mut(page_bytes)
                    .zip(items.par_iter())
                    .try_for_each(|(raw, (u, route, chunks))| -> Result<()> {
                        decode_unit_cpu(u, *route, chunks, raw, page_plan, gpu_page_plan, None)
                    })
            })?;
        }
        if items
            .iter()
            .any(|(_, route, _)| *route != DecodeRoute::Literal)
        {
            stats.transform_ns += start.elapsed().as_nanos() as u64;
        }
        copy_spans_batch(
            stream,
            event,
            copy_gate,
            Direction::In,
            batch_spans,
            self.cpu.staging_alias,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn restore_single_unit(
        &mut self,
        row: bool,
        u: &PackedUnit,
        route: DecodeRoute,
        chunks: &[&[u8]],
        spans: &[DeviceSpan],
        stream: &Stream,
        event: &Event,
        copy_gate: Option<&TimedGate<'_, '_>>,
        stats: &mut DecodeStats,
    ) -> Result<usize> {
        let n = self.original_bytes(row);
        let cpu_plan = if row { &self.cpu.row } else { &self.cpu.page };
        let plan = if row { &self.cpu.gpu_row } else { &self.cpu.gpu_page };
        let raw = &mut self.cpu.staging.bytes_mut()[..n];
        let host_copy = decode_restore_unit(route, u, chunks, raw, cpu_plan, plan, stats, || {
            try_with_gpu_codec_staged(
                copy_gate,
                OffloadPriority::Urgent,
                &self.gpu.as_ref().unwrap().codec,
                || {
                    PreparedGpuDecodeUnit::prepare(plan, chunks, u.stored_crc)
                        .map_err(decode_error)
                },
                |guard, prepared| {
                    guard
                        .stage_decode_unit(plan, prepared, chunks)
                        .map_err(decode_error)
                },
                |guard, prepared| {
                    let start = Instant::now();
                    let res = guard.execute_staged_decode_unit(
                        plan,
                        prepared,
                        spans,
                        u.original_crc,
                        stream,
                        event,
                    );
                    drain_on_err(stream, event, copy_gate, res)?;
                    Ok(start.elapsed())
                },
            )
        })?;
        if host_copy {
            copy_spans_batch(
                stream,
                event,
                copy_gate,
                Direction::In,
                &[(0, spans)],
                self.cpu.staging_alias,
            )?;
        }
        Ok(n)
    }

    #[allow(clippy::too_many_arguments)]
    fn restore_window(
        &mut self,
        rank: usize,
        geometry: &CacheGeometry,
        layout: &RankLayout,
        stream: &Stream,
        event: &Event,
        copy_gate: Option<&TimedGate<'_, '_>>,
        job: &Job,
        window: &Window,
        stats: &mut DecodeStats,
    ) -> Result<u64> {
        reject_duplicate_pages(job)?;
        let first = window.first;
        let mut transferred = 0u64;
        let mut stored = 0u64;
        let page_bytes = self.cpu.page.original_bytes();
        let cpu_batch_cap = (self.cpu.staging.bytes().len() / page_bytes.max(1)).max(1);
        let gpu_batch_cap = if self.cpu.gpu_page.num_mats() == 0
            && self.cpu.gpu_page.num_chunks() > 0
        {
            self.gpu.as_ref().map_or(1, |gpu| gpu.page_batch_cap)
        } else {
            1
        };

        let mut pages = Vec::with_capacity(job.pages.len());
        for (i, (page, _)) in job.pages.iter().enumerate() {
            let index = first + i as u64;
            let spans = device_spans(geometry, layout, false, u64::from(page.0))?;
            let (u, representation, chunks) =
                select_packet(window, false, index, rank, page_bytes)?;
            let route = self.decode_route(u, representation)?;
            pages.push((u, route, chunks, spans));
        }

        // Partition the window into maximal GPU-batched, CPU-batched, and singleton runs
        // so Literal or CPU-encoded pages never disable GPU batching for later pages.
        for run in partition_restore_pages_by(
            pages.len(),
            |idx| pages[idx].1,
            gpu_batch_cap,
            cpu_batch_cap,
        ) {
            match run.kind {
                PageRunKind::GpuBatch => {
                    let slice = &pages[run.start..run.end];
                    let run_stored: u64 = slice.iter().map(|(u, _, _, _)| u.stored_length).sum();
                    let gpu_elapsed = try_with_gpu_codec_staged(
                        copy_gate,
                        OffloadPriority::Urgent,
                        &self.gpu.as_ref().unwrap().codec,
                        || {
                            let packets: Vec<(&[&[u8]], u32, u32)> = slice
                                .iter()
                                .map(|(u, _, ch, _)| (ch.as_slice(), u.stored_crc, u.original_crc))
                                .collect();
                            let prepared =
                                PreparedGpuDecodeBatch::prepare(&self.cpu.gpu_page, &packets)
                                    .map_err(decode_error)?;
                            Ok((packets, prepared))
                        },
                        |guard, (packets, prepared)| {
                            guard
                                .stage_decode_pages_batch(&self.cpu.gpu_page, prepared, packets)
                                .map_err(decode_error)
                        },
                        |guard, (packets, prepared)| {
                            let start = Instant::now();
                            let run_spans: Vec<Vec<DeviceSpan>> =
                                slice.iter().map(|(_, _, _, sp)| sp.clone()).collect();
                            let res = guard.execute_staged_decode_pages_batch(
                                &self.cpu.gpu_page,
                                prepared,
                                packets,
                                &run_spans,
                                stream,
                                event,
                            );
                            drain_on_err(stream, event, copy_gate, res)?;
                            Ok(start.elapsed())
                        },
                    )?;
                    if let Some(elapsed) = gpu_elapsed {
                        stats.transform_ns += elapsed.as_nanos() as u64;
                    } else {
                        // A peer-copy graph holds CopyEngineGate: decode this run on CPU
                        // instead of blocking foreground restore.
                        let mut off = 0usize;
                        while off < slice.len() {
                            let take = (slice.len() - off).min(cpu_batch_cap);
                            let items: Vec<(&PackedUnit, DecodeRoute, &[&[u8]])> = slice
                                [off..off + take]
                                .iter()
                                .map(|(u, _, ch, _)| (*u, DecodeRoute::GpuOnCpu, ch.as_slice()))
                                .collect();
                            let batch_spans: Vec<(usize, &[DeviceSpan])> = slice[off..off + take]
                                .iter()
                                .enumerate()
                                .map(|(s, (_, _, _, sp))| (s * page_bytes, sp.as_slice()))
                                .collect();
                            self.decode_pages_cpu_batch(
                                &items,
                                &batch_spans,
                                stream,
                                event,
                                copy_gate,
                                stats,
                            )?;
                            off += take;
                        }
                    }
                    stored += run_stored;
                    transferred += (page_bytes * slice.len()) as u64;
                }
                PageRunKind::CpuBatch => {
                    let slice = &pages[run.start..run.end];
                    let run_stored: u64 = slice.iter().map(|(u, _, _, _)| u.stored_length).sum();
                    let items: Vec<(&PackedUnit, DecodeRoute, &[&[u8]])> = slice
                        .iter()
                        .map(|(u, route, ch, _)| (*u, *route, ch.as_slice()))
                        .collect();
                    let batch_spans: Vec<(usize, &[DeviceSpan])> = slice
                        .iter()
                        .enumerate()
                        .map(|(s, (_, _, _, sp))| (s * page_bytes, sp.as_slice()))
                        .collect();
                    self.decode_pages_cpu_batch(
                        &items,
                        &batch_spans,
                        stream,
                        event,
                        copy_gate,
                        stats,
                    )?;
                    stored += run_stored;
                    transferred += (page_bytes * slice.len()) as u64;
                }
                PageRunKind::Single => {
                    let (u, route, chunks, spans) = &pages[run.start];
                    stored += u.stored_length;
                    transferred += self.restore_single_unit(
                        false,
                        u,
                        *route,
                        chunks,
                        spans,
                        stream,
                        event,
                        copy_gate,
                        stats,
                    )? as u64;
                }
            }
        }

        if let Some((slot, _)) = &job.row {
            let n = self.original_bytes(true);
            let spans = device_spans(geometry, layout, true, u64::from(slot.0))?;
            let (u, representation, chunks) = select_packet(window, true, 0, rank, n)?;
            let route = self.decode_route(u, representation)?;
            stored += u.stored_length;
            transferred += self.restore_single_unit(
                true,
                u,
                route,
                &chunks,
                &spans,
                stream,
                event,
                copy_gate,
                stats,
            )? as u64;
        }
        stats.stored_bytes = stored;
        Ok(transferred)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PageRunKind {
    GpuBatch,
    CpuBatch,
    Single,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PageRun {
    kind: PageRunKind,
    start: usize,
    end: usize,
}

fn partition_restore_pages_by(
    len: usize,
    route_at: impl Fn(usize) -> DecodeRoute,
    gpu_batch_cap: usize,
    cpu_batch_cap: usize,
) -> Vec<PageRun> {
    let gpu_cap = gpu_batch_cap.max(1);
    let cpu_cap = cpu_batch_cap.max(1);
    let mut runs = Vec::new();
    let mut i = 0;
    while i < len {
        let is_gpu = route_at(i) == DecodeRoute::GpuOnDevice;
        let cap = if is_gpu { gpu_cap } else { cpu_cap };
        let mut j = i;
        while j < len
            && (route_at(j) == DecodeRoute::GpuOnDevice) == is_gpu
            && j - i < cap
        {
            j += 1;
        }
        let kind = if j - i > 1 {
            if is_gpu {
                PageRunKind::GpuBatch
            } else {
                PageRunKind::CpuBatch
            }
        } else {
            PageRunKind::Single
        };
        runs.push(PageRun {
            kind,
            start: i,
            end: j,
        });
        i = j;
    }
    runs
}

/// Acquires `CopyEngineGate::enter_offload_batch` before locking the GPU codec mutex
/// (preserving lock order) and exposes the gate lease to `f` so capture paths can release
/// `CopyEngineGate` immediately after D2H sync while still holding the codec mutex for
/// CPU slab emission out of pinned staging memory.
fn with_gpu_codec_releasing_gate<T, R>(
    copy_gate: Option<&TimedGate<'_, '_>>,
    codec: &Mutex<T>,
    f: impl FnOnce(&mut T, &mut Option<crate::offload::copy_gate::OffloadBatchGuard<'_>>) -> Result<R>,
) -> Result<R> {
    let mut ce = copy_gate
        .map(|gate| gate.enter_offload_batch(OffloadPriority::Background))
        .transpose()?;
    let mut guard = codec.lock().unwrap();
    f(&mut guard, &mut ce)
}

/// Acquires `CopyEngineGate::enter_offload_batch` before locking the GPU codec mutex so
/// background captures waiting on active peer-copy graphs never hold the codec mutex.
fn with_gpu_codec_gate<T, R>(
    copy_gate: Option<&TimedGate<'_, '_>>,
    codec: &Mutex<T>,
    f: impl FnOnce(&mut T) -> Result<R>,
) -> Result<R> {
    with_gpu_codec_releasing_gate(copy_gate, codec, |codec, _ce| f(codec))
}

/// Runs `chunks` of gated GPU-codec background D2H captures, acquiring `CopyEngineGate`
/// before `codec.lock()` (preserving lock order) while building per-chunk descriptors and
/// releasing `codec` between every chunk so concurrent foreground restores or sleep/wake
/// can claim the codec without waiting out an urgent multi-chunk wave.
fn run_gated_gpu_codec_wave<T, C, P>(
    gate: &TimedGate<'_, '_>,
    codec: &Mutex<T>,
    mut chunks: impl ExactSizeIterator<Item = C>,
    mut prepare: impl FnMut(C) -> Result<P>,
    mut run_chunk: impl FnMut(
        P,
        &mut T,
        &mut Option<crate::offload::copy_gate::OffloadBatchGuard<'_>>,
        bool,
    ) -> Result<()>,
) -> Result<()> {
    while chunks.len() > 0 {
        let mut ce = Some(gate.enter_offload_batch(OffloadPriority::Background)?);
        while let Some(chunk) = chunks.next() {
            let has_more = chunks.len() > 0 && !gate.should_yield_capture();
            let prepared = prepare(chunk)?;
            {
                let mut guard = codec.lock().unwrap();
                run_chunk(prepared, &mut guard, &mut ce, has_more)?;
            }
            if let Some(lease) = &ce
                && chunks.len() > 0
                && !gate.should_yield_capture()
                && lease.should_continue_wave()
            {
                lease.record_continued_quantum();
                continue;
            }
            break;
        }
    }
    Ok(())
}

/// Runs CPU packet validation (`prepare`) outside both locks, stages into pinned host
/// buffers (`stage`) under `codec.try_lock()` without holding `CopyEngineGate`, and
/// acquires an immediate `CopyEngineGate` offload lease strictly around GPU H2D/kernel
/// execution (`execute`). Returns `Ok(None)` without waiting, running `prepare`, or
/// burning a wave token when another thread already holds the codec mutex or a
/// peer-copy graph blocks entry, allowing foreground restores to fall back immediately
/// to CPU decoding without duplicate CRC32 work or deadlock.
fn try_with_gpu_codec_staged<T, P, R>(
    copy_gate: Option<&TimedGate<'_, '_>>,
    priority: OffloadPriority,
    codec: &Mutex<T>,
    prepare: impl FnOnce() -> Result<P>,
    stage: impl FnOnce(&mut T, &P) -> Result<()>,
    execute: impl FnOnce(&mut T, &P) -> Result<R>,
) -> Result<Option<R>> {
    if let Some(gate) = copy_gate
        && gate.would_wait_offload(priority)?
    {
        return Ok(None);
    }
    // Bail before CPU CRC32 and header parsing when another thread already holds the
    // codec mutex, dropping the probe guard immediately so `prepare` runs unlocked.
    if codec.try_lock().is_err() {
        return Ok(None);
    }
    let prepared = prepare()?;
    // A concurrent capture or sleep thread can claim `codec.lock()` while `prepare`
    // ran unlocked; bail to CPU fallback rather than blocking.
    let Ok(mut guard) = codec.try_lock() else {
        return Ok(None);
    };
    stage(&mut guard, &prepared)?;
    // Lock-order invariant: `with_gpu_codec_releasing_gate` acquires `CopyEngineGate` before
    // `codec.lock()`, so this acquisition while holding `guard` MUST remain non-blocking
    // (`try_enter_offload_batch`) to prevent an ABBA deadlock.
    let _ce = match copy_gate {
        Some(gate) => match gate.try_enter_offload_batch(priority)? {
            Some(ce) => Some(ce),
            None => return Ok(None),
        },
        None => None,
    };
    execute(&mut guard, &prepared).map(Some)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DecodeRoute {
    Literal,
    Cpu,
    GpuOnCpu,
    GpuOnDevice,
}

impl DecodeRoute {
    fn for_unit(
        unit: &PackedUnit,
        representation: Representation,
        cpu_profile: &[u8; 32],
        gpu_profile: &[u8; 32],
        plan: &GpuPlan,
        gpu_available: bool,
    ) -> Result<Self> {
        const GPU_DECODE_MIN_BYTES: usize = 256 << 10;
        if representation == Representation::Literal {
            Ok(Self::Literal)
        } else if unit.profile.as_slice() == cpu_profile {
            Ok(Self::Cpu)
        } else if unit.profile.as_slice() == gpu_profile {
            if gpu_available && (plan.num_mats() != 0 || plan.original_bytes() >= GPU_DECODE_MIN_BYTES) {
                Ok(Self::GpuOnDevice)
            } else {
                Ok(Self::GpuOnCpu)
            }
        } else {
            Err(invalid("incompatible codec share"))
        }
    }
}

/// Return true when the validated bytes in host staging still require H2D.
#[allow(clippy::too_many_arguments)]
fn decode_restore_unit(
    mut route: DecodeRoute,
    unit: &PackedUnit,
    chunks: &[&[u8]],
    raw: &mut [u8],
    cpu: &Plan,
    gpu: &GpuPlan,
    stats: &mut DecodeStats,
    try_device: impl FnOnce() -> Result<Option<Duration>>,
) -> Result<bool> {
    if route == DecodeRoute::GpuOnDevice {
        if let Some(elapsed) = try_device()? {
            stats.transform_ns += elapsed.as_nanos() as u64;
            return Ok(false);
        }
        route = DecodeRoute::GpuOnCpu;
    }
    let pool = (route != DecodeRoute::Literal).then(cpu_pool).transpose()?;
    let start = Instant::now();
    decode_unit_cpu(unit, route, chunks, raw, cpu, gpu, pool)?;
    if route != DecodeRoute::Literal {
        stats.transform_ns += start.elapsed().as_nanos() as u64;
    }
    Ok(true)
}

fn drain_on_err_with<T, E>(
    copy_gate: Option<&TimedGate<'_, '_>>,
    res: std::result::Result<T, E>,
    drain: impl FnOnce() -> Result<()>,
    map_err: impl FnOnce(E) -> Error,
) -> Result<T> {
    match res {
        Ok(value) => Ok(value),
        Err(err) => {
            if let Err(drain_err) = drain() {
                if let Some(gate) = copy_gate {
                    gate.gate
                        .poison(format!("offload gpu codec batch did not drain: {drain_err}"));
                }
                return Err(drain_err);
            }
            Err(map_err(err))
        }
    }
}

fn drain_on_err<T>(
    stream: &Stream,
    event: &Event,
    copy_gate: Option<&TimedGate<'_, '_>>,
    res: std::io::Result<T>,
) -> Result<T> {
    drain_on_err_with(copy_gate, res, || super::drain_stream(stream, event), decode_error)
}

fn select_packet<'a>(
    window: &'a Window,
    row: bool,
    index: u64,
    rank: usize,
    original_bytes: usize,
) -> Result<(&'a PackedUnit, Representation, Vec<&'a [u8]>)> {
    let kind = (if row { Kind::Row } else { Kind::Page }) as i32;
    let packet = window
        .packets
        .iter()
        .find(|p| {
            let u = &p.unit;
            u.kind == kind
                && u.logical_index == index
                && (u.stored_rank == rank as u32 || u.replicas.contains(&(rank as u32)))
        })
        .ok_or_else(|| invalid("missing codec rank share"))?;
    let u = &packet.unit;
    // The pool lease holds the source through the all-rank fence.
    let chunks = unsafe { packet.chunks() };
    let representation = Representation::try_from(u.representation)
        .map_err(|_| invalid("unknown codec share representation"))?;
    if u.original_length != original_bytes as u64
        || u.stored_length != chunks.iter().map(|c| c.len() as u64).sum::<u64>()
    {
        return Err(invalid("incompatible codec share"));
    }
    Ok((u, representation, chunks))
}

fn decode_unit_cpu(
    u: &PackedUnit,
    route: DecodeRoute,
    chunks: &[&[u8]],
    raw: &mut [u8],
    cpu_plan: &Plan,
    gpu_plan: &GpuPlan,
    pool: Option<&rayon::ThreadPool>,
) -> Result<()> {
    match route {
        DecodeRoute::Literal => {
            let mut pos = 0;
            for c in chunks {
                let end = pos + c.len();
                raw.get_mut(pos..end)
                    .ok_or_else(|| invalid("literal length mismatch"))?
                    .copy_from_slice(c);
                pos = end;
            }
            if pos != raw.len() {
                return Err(invalid("literal length mismatch"));
            }
            packed::verify_units(std::slice::from_ref(u), raw)?;
            Ok(())
        }
        DecodeRoute::Cpu => cpu_plan
            .decode_checked(chunks, raw, u.stored_crc, u.original_crc, pool)
            .map_err(decode_error),
        DecodeRoute::GpuOnCpu => gpu_plan
            .decode_checked_cpu(chunks, raw, u.stored_crc, u.original_crc, pool)
            .map_err(decode_error),
        DecodeRoute::GpuOnDevice => Err(invalid("GPU packet dispatched to CPU decoder")),
    }
}

fn reject_duplicate_pages(job: &Job) -> Result<()> {
    if job
        .pages
        .iter()
        .enumerate()
        .any(|(i, (page, _))| job.pages[..i].iter().any(|(prior, _)| prior == page))
    {
        return Err(invalid("codec window repeats a device page"));
    }
    Ok(())
}

fn device_spans(
    geometry: &CacheGeometry,
    layout: &RankLayout,
    row: bool,
    id: u64,
) -> Result<Vec<DeviceSpan>> {
    let capacity = if row {
        geometry.row_capacity
    } else {
        geometry.page_capacity
    };
    if (row && id == 0) || id >= capacity {
        return Err(invalid("codec destination id outside cache"));
    }
    if row {
        Ok(vec![DeviceSpan {
            device: geometry.row.unit_address(id),
            offset: 0,
            length: geometry.row.unit_bytes as usize,
        }])
    } else {
        Ok(geometry
            .planes
            .iter()
            .zip(&layout.plane_offsets)
            .map(|(p, off)| DeviceSpan {
                device: p.unit_address(id),
                offset: *off as usize,
                length: p.unit_bytes as usize,
            })
            .collect())
    }
}

fn decode_error(error: std::io::Error) -> Error {
    if let Some(checksum) = error
        .get_ref()
        .and_then(|cause| cause.downcast_ref::<Checksum>())
    {
        Error::carrying(*checksum)
    } else {
        Error::carrying(error)
    }
}

fn zero_span_gaps(buf: &mut [u8], spans: &[DeviceSpan]) {
    let mut covered = 0usize;
    let mut contiguous = true;
    for s in spans {
        if s.offset != covered {
            contiguous = false;
            break;
        }
        covered += s.length;
    }
    if contiguous && covered == buf.len() {
        return;
    }
    buf.fill(0);
}

fn gated_gpu_page_batch_cap(
    batch_cap: usize,
    page_bytes: usize,
    copy_gate: Option<&super::super::CopyEngineGate>,
) -> usize {
    let limit = copy_batch_limit_for_gate(Direction::Out, copy_gate);
    batch_cap.min((limit / page_bytes.max(1)).max(1))
}

fn copy_spans_batch<S: AsRef<[DeviceSpan]>>(
    stream: &Stream,
    event: &Event,
    copy_gate: Option<&TimedGate<'_, '_>>,
    direction: Direction,
    batch: &[(usize, S)],
    host: u64,
) -> Result<()> {
    let max_batch = copy_batch_limit_for_gate(direction, copy_gate.map(TimedGate::gate));
    let mut copies = GatedCopies::new(stream, event, copy_gate, direction);
    let mut dsts = Vec::new();
    let mut srcs = Vec::new();
    let mut lens = Vec::new();
    let mut queued = 0usize;
    let cursor = copy_gate.and_then(TimedGate::cursor);
    let resume = cursor.map_or(0, |c| c.batch.get());
    let mut batch_index = 0;
    let mut flush = |dsts: &mut Vec<u64>,
                     srcs: &mut Vec<u64>,
                     lens: &mut Vec<usize>,
                     queued: &mut usize|
     -> Result<()> {
        if !lens.is_empty() {
            if batch_index >= resume {
                // Each span lies inside the rank cache; staging stays pinned through sync.
                unsafe { copies.batch(dsts, srcs, lens)?; }
                if let Some(c) = cursor {
                    c.batch.set(batch_index + 1);
                }
            }
            batch_index += 1;
            dsts.clear();
            srcs.clear();
            lens.clear();
            *queued = 0;
        }
        Ok(())
    };
    for (slot_start, spans) in batch {
        let base = host + *slot_start as u64;
        for p in spans.as_ref() {
            for start in (0..p.length).step_by(max_batch) {
                let n = (p.length - start).min(max_batch);
                if !lens.is_empty() && (lens.len() >= BATCH_ENTRIES || queued + n > max_batch) {
                    flush(&mut dsts, &mut srcs, &mut lens, &mut queued)?;
                }
                let dev = p.device + start as u64;
                let hst = base + p.offset as u64 + start as u64;
                let (dst, src) = match direction {
                    Direction::In => (dev, hst),
                    Direction::Out => (hst, dev),
                };
                dsts.push(dst);
                srcs.push(src);
                lens.push(n);
                queued += n;
            }
        }
    }
    flush(&mut dsts, &mut srcs, &mut lens, &mut queued)?;
    if let Some(c) = cursor {
        c.batch.set(0);
    }
    copies.finish()
}

#[cfg(all(test, target_os = "linux", feature = "runtime-core"))]
mod tests {
    use super::*;
    use super::super::test_backing::DrainProof;
    use std::time::Duration;
    use crate::runtime_core::driver::Driver;
    use flare_selene::{
        PageId, StateSlotId,
        codec_copy::PinnedPacket,
        geometry::{CacheGeometry, CodecField, Plane},
        offload::KvCompression,
        shared::wire::packed_unit::Kind,
    };

    #[test]
    fn rank_hub_blocked_capture_allows_sibling_cpu_decode_before_peer_release() {
        use super::super::tests::{job_with, poll_replies, spawn_hub_client};
        use flare_selene::shared::{codec_layout, gpu_codec::{MAGIC, VERSION}};

        let n = 256 << 10;
        let mut geom = [flare_selene::testing::geometry(64, &[("kv", n as u64)], 4096)];
        geom[0].placement = KvCompression::Gpu;
        geom[0].codec_fields = vec![
            CodecField { buffer: "kv".into(), offset: 0, length: n as u64, encoding: 0 },
            CodecField { buffer: "state".into(), offset: 0, length: 4096, encoding: 0 },
        ];
        let ([plan, _], cpu_profile) = codec_layout::plans_and_profile(&geom[0], codec_layout::REVISION_CPU).unwrap();
        let gpu_profile = codec_layout::profile(&geom[0], codec_layout::REVISION_GPU).unwrap();
        let gpu = GpuPlan::from_plan(&plan).unwrap();
        let proof = DrainProof::default();
        let mut packet = proof.hold(Vec::new());
        for word in [MAGIC, VERSION, n as u32, gpu.num_chunks() as u32, 0, 0] {
            packet.extend_from_slice(&word.to_le_bytes());
        }
        for _ in 0..gpu.num_chunks() { packet.extend_from_slice(&2u32.to_le_bytes()); }
        for _ in 0..gpu.num_chunks() { packet.extend_from_slice(&[1, 0x35]); }
        let expected = vec![0x35; n];
        let unit = PackedUnit {
            kind: Kind::Page as i32, representation: Representation::Packet as i32,
            original_length: n as u64, stored_length: packet.len() as u64, profile: gpu_profile.to_vec(),
            original_crc: packed::crc32(&expected), stored_crc: packed::crc32(&packet),
            ..Default::default()
        };

        // The packet allocation outlives both clients and their worker, including on unwind.
        let window = Window::restore_pinned(0, vec![unsafe {
            PinnedPacket::from_registered(unit, vec![(packet.as_ptr() as usize, packet.len())])
        }]);
        let hub = RankHub::default();
        let contexts = [(1, 0)];
        let gate = Arc::new(crate::offload::CopyEngineGate::new());
        let (decoded, observed) = mpsc::channel();
        let mut capture = spawn_hub_client(&hub, &contexts, &geom, vec![None], Some(gate.clone()),
            move |_, job, _, _, timed, _, _| {
                let run = || -> Result<u64> {
                    if job.direction == Direction::Out {
                        return with_gpu_codec_gate(timed, &Mutex::new(()), |_| Ok(17));
                    }
                    let (unit, repr, chunks) = select_packet(job.codec.as_ref().unwrap(), false, 0, 0, n)?;
                    let route = DecodeRoute::for_unit(unit, repr, &cpu_profile, &gpu_profile, &gpu, true)?;
                    assert_eq!(route, DecodeRoute::GpuOnDevice);
                    let mut raw = vec![0; n];
                    let host = decode_restore_unit(route, unit, &chunks,
                        &mut raw, &plan, &gpu, &mut DecodeStats::default(), || {
                            try_with_gpu_codec_staged(timed, OffloadPriority::Urgent, &Mutex::new(()),
                                || -> Result<()> { panic!("peer lease must prevent staging") },
                                |_, _| unreachable!(), |_, _| unreachable!())
                        })?;
                    assert!(host);
                    decoded.send(raw == expected).unwrap();
                    let _lease = timed.unwrap().enter_offload_batch(OffloadPriority::Urgent)?;
                    Ok(n as u64)
                };
                match run() { Ok(bytes) => (Ok(()), bytes), Err(e) => (Err(e), 0) }
            }).unwrap();
        let mut restore = spawn_hub_client(&hub, &contexts, &geom, vec![None], Some(gate.clone()),
            |_, _, _, _, _, _, _| unreachable!("sibling must share the rank")).unwrap();
        let timeout = Duration::from_secs(5);
        // Declared last: timeout unwinds the peer lease before either client joins.
        let peer = gate.enter_peer_graph().unwrap();
        capture.submit(job_with(1, 0, Direction::Out)).unwrap();
        gate.wait_offload_waiting(1, timeout);
        let mut inbound = job_with(1, 0, Direction::In);
        inbound.codec = Some(window);
        restore.submit(inbound).unwrap();
        assert!(observed.recv_timeout(timeout).expect("CPU decode blocked behind capture"));
        gate.wait_offload_waiting(1, timeout);
        assert_eq!(capture.ranks[0].outstanding, 1);
        assert_eq!(restore.ranks[0].outstanding, 1);
        drop(peer);
        let deadline = Instant::now() + timeout;
        for (client, expected) in [(&mut restore, n as u64), (&mut capture, 17)] {
            let reply = poll_replies(client, 1, deadline).pop().unwrap();
            reply.result.unwrap();
            assert_eq!(reply.bytes, expected);
            assert_eq!(client.ranks[0].outstanding, 0);
        }
        proof.finish(&mut [&mut capture, &mut restore]).unwrap();
    }

    fn run_roundtrip_mode(
        placement: KvCompression,
        copy_gate: Option<Arc<crate::offload::CopyEngineGate>>,
    ) {
        let driver = Driver::load().unwrap();
        let mut ctx = std::ptr::null_mut();
        unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
            driver
                .check(
                    "cuDevicePrimaryCtxRetain",
                    (driver.primary_ctx_retain)(&mut ctx, 0),
                )
                .unwrap();
        }
        struct PrimaryCtx<'a>(&'a Driver);
        impl Drop for PrimaryCtx<'_> {
            fn drop(&mut self) {
                unsafe {
                    let _ = (self.0.primary_ctx_release)(0);
                }
            }
        }
        let proof = DrainProof::default();
        let _guard = proof.hold(PrimaryCtx(&driver));
        let context = ctx as usize;
        let stream = Stream::open_lowest_priority(context, 0).unwrap();
        let (page_bytes, row_bytes) = (4096usize, 65536usize);
        let n_pages = 4usize;
        let mut page_mem = proof.hold(stream.mapped_host_buffer(page_bytes * n_pages * 2).unwrap());
        let mut row_mem = proof.hold(stream.mapped_host_buffer(row_bytes * 3).unwrap());
        let page_addr = stream.mapped_address(&page_mem).unwrap() as u64;
        let row_addr = stream.mapped_address(&row_mem).unwrap() as u64;
        let mut geometry = CacheGeometry {
            placement,
            codec_fields: vec![
                CodecField {
                    buffer: "kv".into(),
                    offset: 0,
                    length: page_bytes as u64,
                    encoding: 2, // Bfloat16
                },
                CodecField {
                    buffer: "state".into(),
                    offset: 0,
                    length: row_bytes as u64,
                    encoding: 1, // Float32Matrix128
                },
            ],
            snapshot_pages: Vec::new(),
            page_tokens: 64,
            page_capacity: (n_pages * 2) as u64,
            row_capacity: 3,
            planes: vec![Plane {
                name: "kv".into(),
                address: page_addr,
                unit_bytes: page_bytes as u64,
            }],
            row: Plane {
                name: "state".into(),
                address: row_addr,
                unit_bytes: row_bytes as u64,
            },
        };

        // Populate source pages 0..n_pages and row 1 in device-visible memory (row 0 is null).
        let src_pages: Vec<Vec<u8>> = (0..n_pages)
            .map(|p| (0..page_bytes).map(|i| (((i + p * 17) / 7) % 13) as u8).collect())
            .collect();
        let mut row1 = vec![0u8; row_bytes];
        for c in 0..128 {
            for r in 0..128 {
                let v = ((r as f32 * 0.01).sin() * (c as f32 * 0.02).cos()).to_bits();
                let idx = (c * 128 + r) * 4;
                row1[idx..idx + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        for (p, data) in src_pages.iter().enumerate() {
            page_mem.bytes_mut()[p * page_bytes..(p + 1) * page_bytes].copy_from_slice(data);
        }
        row_mem.bytes_mut()[..row_bytes].fill(0);
        row_mem.bytes_mut()[row_bytes..row_bytes * 2].copy_from_slice(&row1);
        page_mem.bytes_mut()[n_pages * page_bytes..].fill(0xa5);
        row_mem.bytes_mut()[row_bytes * 2..].fill(0xa5);

        let mut transfers = if geometry.placement == KvCompression::Gpu {
            let path = std::env::var("FLARE_TEST_KV_CODEC_CUBIN")
                .expect("set FLARE_TEST_KV_CODEC_CUBIN to a compiled kv_codec_gpu.cubin");
            let cubin = Arc::new(std::fs::read(path).unwrap());
            Copiers::with_gate(vec![cubin], copy_gate.clone())
                .start(&[(context, 0)], vec![geometry.clone()], None)
                .unwrap()
        } else {
            Copiers::with_gate(Vec::new(), copy_gate.clone())
                .start(&[(context, 0)], vec![geometry.clone()], None)
                .unwrap()
        };

        // 1. Capture VRAM -> packed host (Direction::Out) across multiple pages + row.
        let before = copy_gate.as_ref().map(|g| g.stats());
        let cap_win = Window::capture(0);
        let peer_guard = copy_gate.as_ref().map(|g| g.enter_peer_graph().unwrap());
        transfers
            .submit(Job {
                id: flare_selene::JobId(1),
                window: 0,
                direction: Direction::Out,
                pages: (0..n_pages as u32).map(|p| (PageId(p), p as usize)).collect(),
                row: Some((StateSlotId(1), vec![0])),
                replication: Default::default(),
                codec: Some(cap_win.clone()),
            })
            .unwrap();
        if let Some(guard) = peer_guard {
            std::thread::sleep(Duration::from_millis(30));
            let mut early = Vec::new();
            transfers.poll(&mut early);
            assert!(
                early.is_empty(),
                "gated codec capture completed while PeerGraphGuard was held"
            );
            drop(guard);
        }
        let cap_reply = loop {
            let mut out = Vec::new();
            transfers.poll(&mut out);
            if let Some(reply) = out.pop() {
                break reply;
            }
            std::thread::yield_now();
        };
        cap_reply.result.unwrap();
        let slots = proof.hold(cap_win.capture.as_ref().unwrap().take_sorted());
        assert_eq!(slots.len(), n_pages + 1);
        for p in 0..n_pages {
            assert_eq!(slots[p].unit.kind, Kind::Page as i32);
            assert_eq!(slots[p].unit.representation, Representation::Packet as i32);
            assert!(slots[p].bytes.len() < page_bytes);
        }
        assert_eq!(slots[n_pages].unit.kind, Kind::Row as i32);
        assert_eq!(slots[n_pages].unit.representation, Representation::Packet as i32);
        assert!(slots[n_pages].bytes.len() < row_bytes);

        // 2. Restore packed host -> VRAM pages n_pages..2*n_pages and row 2 (Direction::In)
        let captured = copy_gate.as_ref().zip(before).map(|(gate, before)| {
            let counters = gate.stats();
            assert!(counters.background_quanta > before.background_quanta);
            let payload = counters.background_payload_bytes - before.background_payload_bytes;
            if placement == KvCompression::Cpu {
                assert_eq!(payload, (page_bytes * n_pages + row_bytes) as u64);
            } else {
                assert!(payload >= slots.iter().map(|s| s.bytes.len() as u64).sum::<u64>());
            }
            counters
        });
        let restore_win = Window::restore_pinned(
            0,
            slots
                .iter()
                .map(|s| unsafe {
                    PinnedPacket::from_registered(
                        s.unit.clone(),
                        vec![(s.bytes.as_ptr() as usize, s.bytes.len())],
                    )
                })
                .collect(),
        );
        transfers
            .submit(Job {
                id: flare_selene::JobId(2),
                window: 0,
                direction: Direction::In,
                pages: (0..n_pages as u32)
                    .map(|p| (PageId(n_pages as u32 + p), p as usize))
                    .collect(),
                row: Some((StateSlotId(2), vec![0])),
                replication: Default::default(),
                codec: Some(restore_win),
            })
            .unwrap();
        let res_reply = loop {
            let mut out = Vec::new();
            transfers.poll(&mut out);
            if let Some(reply) = out.pop() {
                break reply;
            }
            std::thread::yield_now();
        };
        res_reply.result.unwrap();
        if let Some((gate, captured)) = copy_gate.as_ref().zip(captured) {
            let restored = gate.stats();
            assert_eq!((restored.background_quanta, restored.background_payload_bytes), (captured.background_quanta, captured.background_payload_bytes));
        }
        for (p, data) in src_pages.iter().enumerate() {
            let dst_off = (n_pages + p) * page_bytes;
            assert_eq!(&page_mem.bytes()[dst_off..dst_off + page_bytes], data.as_slice());
        }
        assert_eq!(&row_mem.bytes()[row_bytes * 2..row_bytes * 3], &row1);

        // 3. Corrupt stored CRC must fail cleanly and count a stored verification failure.
        let mut bad_u = slots[0].unit.clone();
        bad_u.stored_crc ^= 1;
        let bad_win = Window::restore_pinned(
            0,
            vec![unsafe {
                PinnedPacket::from_registered(
                    bad_u,
                    vec![(slots[0].bytes.as_ptr() as usize, slots[0].bytes.len())],
                )
            }],
        );
        transfers
            .submit(Job {
                id: flare_selene::JobId(3),
                window: 0,
                direction: Direction::In,
                pages: vec![(PageId(1), 0)],
                row: None,
                replication: Default::default(),
                codec: Some(bad_win),
            })
            .unwrap();
        let bad_reply = loop {
            let mut out = Vec::new();
            transfers.poll(&mut out);
            if let Some(reply) = out.pop() {
                break reply;
            }
            std::thread::yield_now();
        };
        assert!(bad_reply.result.is_err());
        let stats = *transfers.decode_counters().unwrap().lock().unwrap();
        assert_eq!(stats.stored_failures, 1);
        assert_eq!(stats.failed_windows, 1);

        geometry.placement = KvCompression::Off;
        let mut off = Copiers::new(Vec::new())
            .start(&[(context, 0)], vec![geometry], None)
            .unwrap();
        assert!(off.codec_profile().is_none());
        proof.finish(&mut [&mut transfers, &mut off]).unwrap();
    }

    #[test]
    #[ignore = "exercises CPU VRAM <-> DRAM capture and restore onto a GPU"]
    fn cpu_vram_capture_and_restore_copies_exact_bytes_and_rejects_corruption() {
        run_roundtrip_mode(KvCompression::Cpu, None);
    }

    #[test]
    #[ignore = "exercises GPU GKV1 VRAM <-> DRAM capture and restore onto a GPU"]
    fn gpu_vram_capture_and_restore_copies_exact_bytes_and_rejects_corruption() {
        run_roundtrip_mode(KvCompression::Gpu, None);
    }

    #[test]
    #[ignore = "exercises gated CPU and GPU codec capture and restore against CopyEngineGate"]
    fn gated_cpu_and_gpu_codec_capture_and_restore_defer_while_peer_graph_holds_gate() {
        let gate = Arc::new(crate::offload::CopyEngineGate::new());
        run_roundtrip_mode(KvCompression::Cpu, Some(Arc::clone(&gate)));
        run_roundtrip_mode(KvCompression::Gpu, Some(gate));
    }

    #[test]
    #[ignore = "exercises mixed CPU ZKV1 <-> GPU GKV1 cross-mode restore without abandoning cache"]
    fn mixed_cpu_and_gpu_modes_restore_each_others_packets_and_write_their_own() {
        let driver = Driver::load().unwrap();
        let mut ctx = std::ptr::null_mut();
        unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
            driver
                .check(
                    "cuDevicePrimaryCtxRetain",
                    (driver.primary_ctx_retain)(&mut ctx, 0),
                )
                .unwrap();
        }
        struct PrimaryCtx<'a>(&'a Driver);
        impl Drop for PrimaryCtx<'_> {
            fn drop(&mut self) {
                unsafe {
                    let _ = (self.0.primary_ctx_release)(0);
                }
            }
        }
        let proof = DrainProof::default();
        let _guard = proof.hold(PrimaryCtx(&driver));
        let context = ctx as usize;
        let stream = Stream::open_lowest_priority(context, 0).unwrap();
        let (page_bytes, row_bytes) = (4096usize, 65536usize);
        let mut page_mem = proof.hold(stream.mapped_host_buffer(page_bytes * 2).unwrap());
        let mut row_mem = proof.hold(stream.mapped_host_buffer(row_bytes * 3).unwrap());
        let page_addr = stream.mapped_address(&page_mem).unwrap() as u64;
        let row_addr = stream.mapped_address(&row_mem).unwrap() as u64;
        let mut base_geo = CacheGeometry {
            placement: KvCompression::Cpu,
            codec_fields: vec![
                CodecField {
                    buffer: "kv".into(),
                    offset: 0,
                    length: page_bytes as u64,
                    encoding: 2,
                },
                CodecField {
                    buffer: "state".into(),
                    offset: 0,
                    length: row_bytes as u64,
                    encoding: 1,
                },
            ],
            snapshot_pages: Vec::new(),
            page_tokens: 64,
            page_capacity: 2,
            row_capacity: 3,
            planes: vec![Plane {
                name: "kv".into(),
                address: page_addr,
                unit_bytes: page_bytes as u64,
            }],
            row: Plane {
                name: "state".into(),
                address: row_addr,
                unit_bytes: row_bytes as u64,
            },
        };
        let page0: Vec<u8> = (0..page_bytes).map(|i| ((i / 7) % 13) as u8).collect();
        let mut row1 = vec![0u8; row_bytes];
        for c in 0..128 {
            for r in 0..128 {
                let v = ((r as f32 * 0.01).sin() * (c as f32 * 0.02).cos()).to_bits();
                let idx = (c * 128 + r) * 4;
                row1[idx..idx + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        page_mem.bytes_mut()[..page_bytes].copy_from_slice(&page0);
        row_mem.bytes_mut()[..row_bytes].fill(0);
        row_mem.bytes_mut()[row_bytes..row_bytes * 2].copy_from_slice(&row1);

        let cpu_profile = flare_selene::shared::codec_layout::profile(
            &base_geo,
            flare_selene::shared::codec_layout::REVISION_CPU,
        )
        .unwrap();
        let gpu_profile = flare_selene::shared::codec_layout::profile(
            &base_geo,
            flare_selene::shared::codec_layout::REVISION_GPU,
        )
        .unwrap();
        assert_ne!(cpu_profile, gpu_profile);

        let test_cubin = || -> Vec<Arc<Vec<u8>>> {
            let path = std::env::var("FLARE_TEST_KV_CODEC_CUBIN")
                .expect("set FLARE_TEST_KV_CODEC_CUBIN to a compiled kv_codec_gpu.cubin");
            vec![Arc::new(std::fs::read(path).unwrap())]
        };
        let mut cpu_xfer = Copiers::new(Vec::new())
            .start(&[(context, 0)], vec![base_geo.clone()], None)
            .unwrap();
        base_geo.placement = KvCompression::Gpu;
        let gpu_copiers = Copiers::new(test_cubin());
        let mut gpu_xfer = gpu_copiers.start(&[(context, 0)], vec![base_geo], None).unwrap();

        // Both CPU and GPU modes advertise [ZKV1, GKV1] for full bidirectional pool interop.
        assert_eq!(cpu_xfer.codec_receive_profiles(), vec![cpu_profile, gpu_profile]);
        assert_eq!(gpu_xfer.codec_receive_profiles(), vec![cpu_profile, gpu_profile]);

        let run_one = |xfer: &mut Transfers, job: Job| {
            xfer.submit(job).unwrap();
            loop {
                let mut out = Vec::new();
                xfer.poll(&mut out);
                if let Some(reply) = out.pop() {
                    reply.result.unwrap();
                    return;
                }
                std::thread::yield_now();
            }
        };

        // 1. Capture in CPU mode (writes ZKV1 / cpu_profile)
        let cpu_cap = Window::capture(0);
        run_one(
            &mut cpu_xfer,
            Job {
                id: flare_selene::JobId(1),
                window: 0,
                direction: Direction::Out,
                pages: vec![(PageId(0), 0)],
                row: Some((StateSlotId(1), vec![0])),
                replication: Default::default(),
                codec: Some(cpu_cap.clone()),
            },
        );
        let cpu_slots = proof.hold(cpu_cap.capture.as_ref().unwrap().take_sorted());
        assert!(cpu_slots.iter().all(|s| s.unit.profile.as_slice() == cpu_profile.as_slice()));

        // 2. Restore CPU ZKV1 packets using GPU-mode Transfers (decodes on CPU -> VRAM)
        page_mem.bytes_mut()[page_bytes..].fill(0xaa);
        row_mem.bytes_mut()[row_bytes * 2..].fill(0xaa);
        let zkv_win = Window::restore_pinned(
            0,
            cpu_slots
                .iter()
                .map(|s| unsafe {
                    PinnedPacket::from_registered(
                        s.unit.clone(),
                        vec![(s.bytes.as_ptr() as usize, s.bytes.len())],
                    )
                })
                .collect(),
        );
        run_one(
            &mut gpu_xfer,
            Job {
                id: flare_selene::JobId(2),
                window: 0,
                direction: Direction::In,
                pages: vec![(PageId(1), 0)],
                row: Some((StateSlotId(2), vec![0])),
                replication: Default::default(),
                codec: Some(zkv_win),
            },
        );
        assert_eq!(&page_mem.bytes()[page_bytes..], &page0);
        assert_eq!(&row_mem.bytes()[row_bytes * 2..], &row1);

        // 3. Re-capture in GPU mode (writes GKV1 / gpu_profile)
        let gpu_cap = Window::capture(0);
        run_one(
            &mut gpu_xfer,
            Job {
                id: flare_selene::JobId(3),
                window: 0,
                direction: Direction::Out,
                pages: vec![(PageId(1), 0)],
                row: Some((StateSlotId(2), vec![0])),
                replication: Default::default(),
                codec: Some(gpu_cap.clone()),
            },
        );
        let gpu_slots = proof.hold(gpu_cap.capture.as_ref().unwrap().take_sorted());
        assert!(gpu_slots.iter().all(|s| s.unit.profile.as_slice() == gpu_profile.as_slice()));

        // 4. CPU-mode Transfers natively restores GKV1/v2 packets on CPU with zero GPU VRAM!
        page_mem.bytes_mut()[page_bytes..].fill(0x55);
        row_mem.bytes_mut()[row_bytes * 2..].fill(0x55);
        let gkv_win = Window::restore_pinned(
            0,
            gpu_slots
                .iter()
                .map(|s| unsafe {
                    PinnedPacket::from_registered(
                        s.unit.clone(),
                        vec![(s.bytes.as_ptr() as usize, s.bytes.len())],
                    )
                })
                .collect(),
        );
        run_one(
            &mut cpu_xfer,
            Job {
                id: flare_selene::JobId(4),
                window: 0,
                direction: Direction::In,
                pages: vec![(PageId(1), 0)],
                row: Some((StateSlotId(2), vec![0])),
                replication: Default::default(),
                codec: Some(gkv_win),
            },
        );
        assert_eq!(&page_mem.bytes()[page_bytes..], &page0);
        assert_eq!(&row_mem.bytes()[row_bytes * 2..], &row1);

        proof.finish(&mut [&mut cpu_xfer, &mut gpu_xfer]).unwrap();
    }

    #[test]
    fn gated_gpu_page_batch_cap_scales_with_quantum_and_keeps_whole_page_granularity() {
        let default_gate = crate::offload::CopyEngineGate::new();
        let wide_gate =
            crate::offload::CopyEngineGate::with_background_batch_bytes(Some(16 << 20)).unwrap();
        let small_gate =
            crate::offload::CopyEngineGate::with_background_batch_bytes(Some(1 << 20)).unwrap();

        // 1 MiB pages under default 4 MiB vs 16 MiB override respect batch_cap ceiling.
        assert_eq!(gated_gpu_page_batch_cap(32, 1 << 20, Some(&default_gate)), 4);
        assert_eq!(gated_gpu_page_batch_cap(32, 1 << 20, Some(&wide_gate)), 16);
        assert_eq!(gated_gpu_page_batch_cap(8, 1 << 20, Some(&wide_gate)), 8);

        // Whole-page granularity: when a single GPU-codec page exceeds the configured
        // byte quantum (e.g., 6 MiB page > 4 MiB default, or 2 MiB page > 1 MiB override),
        // the wave copies one whole page rather than splitting below page granularity.
        assert_eq!(gated_gpu_page_batch_cap(32, 6 << 20, Some(&default_gate)), 1);
        assert_eq!(gated_gpu_page_batch_cap(32, 2 << 20, Some(&small_gate)), 1);
    }

    #[test]
    fn device_spans_rejects_null_state_slot_zero() {
        let geometry = CacheGeometry {
            placement: KvCompression::Cpu,
            codec_fields: Vec::new(),
            snapshot_pages: Vec::new(),
            page_tokens: 64,
            page_capacity: 4,
            row_capacity: 4,
            planes: vec![Plane {
                name: "kv".into(),
                address: 0x1000,
                unit_bytes: 4096,
            }],
            row: Plane {
                name: "state".into(),
                address: 0x10000,
                unit_bytes: 8192,
            },
        };
        let layout = flare_selene::Layout::new(std::slice::from_ref(&geometry)).unwrap();
        assert!(device_spans(&geometry, &layout.ranks[0], false, 0).is_ok());
        assert!(device_spans(&geometry, &layout.ranks[0], true, 0).is_err());
        assert!(device_spans(&geometry, &layout.ranks[0], true, 1).is_ok());
        assert!(device_spans(&geometry, &layout.ranks[0], true, 4).is_err());
    }

    #[test]
    fn partition_restore_pages_continues_gpu_batching_after_literal_and_cpu_pages() {
        use DecodeRoute::*;
        use PageRunKind::*;

        let partition_restore_pages = |routes: &[DecodeRoute], gpu_cap: usize, cpu_cap: usize| {
            partition_restore_pages_by(routes.len(), |i| routes[i], gpu_cap, cpu_cap)
        };

        // Leading Literal page must not abort GPU batching for trailing GpuOnDevice pages.
        let runs = partition_restore_pages(
            &[Literal, GpuOnDevice, GpuOnDevice, GpuOnDevice, GpuOnDevice],
            4,
            4,
        );
        assert_eq!(
            runs,
            vec![
                PageRun { kind: Single, start: 0, end: 1 },
                PageRun { kind: GpuBatch, start: 1, end: 5 },
            ]
        );

        // Interleaved singleton GpuOnDevice, Literal, Cpu batches, and multi-page GpuOnDevice runs.
        let runs = partition_restore_pages(
            &[
                GpuOnDevice,
                Literal,
                GpuOnDevice,
                GpuOnDevice,
                GpuOnDevice,
                Cpu,
                GpuOnCpu,
                GpuOnDevice,
                GpuOnDevice,
            ],
            4,
            4,
        );
        assert_eq!(
            runs,
            vec![
                PageRun { kind: Single, start: 0, end: 1 },
                PageRun { kind: Single, start: 1, end: 2 },
                PageRun { kind: GpuBatch, start: 2, end: 5 },
                PageRun { kind: CpuBatch, start: 5, end: 7 },
                PageRun { kind: GpuBatch, start: 7, end: 9 },
            ]
        );

        // Respects gpu_batch_cap and cpu_batch_cap limits and degenerates cleanly at cap == 1.
        let runs = partition_restore_pages(
            &[GpuOnDevice, GpuOnDevice, GpuOnDevice, Cpu, Cpu, Cpu],
            2,
            2,
        );
        assert_eq!(
            runs,
            vec![
                PageRun { kind: GpuBatch, start: 0, end: 2 },
                PageRun { kind: Single, start: 2, end: 3 },
                PageRun { kind: CpuBatch, start: 3, end: 5 },
                PageRun { kind: Single, start: 5, end: 6 },
            ]
        );
        let single_cap = partition_restore_pages(&[GpuOnDevice, GpuOnDevice], 1, 4);
        assert_eq!(
            single_cap,
            vec![
                PageRun { kind: Single, start: 0, end: 1 },
                PageRun { kind: Single, start: 1, end: 2 },
            ]
        );
        assert!(partition_restore_pages(&[], 4, 4).is_empty());
    }

    #[test]
    fn copy_engine_gate_blocks_capture_and_lets_restore_fall_back_immediately() {
        use std::sync::atomic::{AtomicBool, Ordering};

        let gate = Arc::new(crate::offload::CopyEngineGate::new());
        let peer_guard = gate.enter_peer_graph().unwrap();

        let finished = Arc::new(AtomicBool::new(false));
        let gate_c = Arc::clone(&gate);
        let finished_c = Arc::clone(&finished);

        // Exercises the production capture gate helper while a peer-copy graph holds CopyEngineGate.
        let capture = std::thread::spawn(move || {
            let timed_gate = TimedGate::new(&gate_c);
            let count = Mutex::new(0usize);
            with_gpu_codec_gate(Some(&timed_gate), &count, |c| {
                *c += 1;
                Ok(())
            })
            .unwrap();
            finished_c.store(true, Ordering::Release);
            (*count.lock().unwrap(), timed_gate.wait())
        });

        gate.wait_offload_waiting(1, Duration::from_secs(10));
        let hold_started = Instant::now();
        std::thread::sleep(Duration::from_millis(30));
        let hold_elapsed = hold_started.elapsed();
        assert!(!finished.load(Ordering::Acquire));

        // While PeerGraphGuard is held, foreground try_with_gpu_codec_staged must return Ok(None)
        // immediately (without blocking on CopyEngineGate or running prepare/stage) so CPU decode runs in parallel.
        let foreground_gate = TimedGate::new(&gate);
        let fg_count = Mutex::new(0usize);
        let try_start = Instant::now();
        let prepare_ran = std::cell::Cell::new(false);
        assert!(
            try_with_gpu_codec_staged(
                Some(&foreground_gate),
                crate::offload::OffloadPriority::Urgent,
                &fg_count,
                || {
                    prepare_ran.set(true);
                    Ok(())
                },
                |_count, ()| Ok(()),
                |count, ()| {
                    *count += 1;
                    Ok(())
                },
            )
            .unwrap()
            .is_none(),
            "foreground try_with_gpu_codec_staged must fall back immediately while peer graph holds gate"
        );
        assert!(
            !prepare_ran.get(),
            "foreground fallback while peer graph holds gate must skip prepare"
        );
        assert!(
            try_start.elapsed() < Duration::from_millis(50),
            "try_with_gpu_codec_staged blocked behind PeerGraphGuard"
        );
        assert_eq!(*fg_count.lock().unwrap(), 0);

        drop(peer_guard);
        let (capture_count, gate_wait) = capture.join().unwrap();
        assert_eq!(capture_count, 1);
        assert!(
            gate_wait >= hold_elapsed / 2,
            "expected gate_wait to capture CopyEngineGate block ({hold_elapsed:?}), got {gate_wait:?}"
        );
        assert!(finished.load(Ordering::Acquire));

        // Uncontended foreground staged path succeeds through the same helper.
        assert_eq!(
            try_with_gpu_codec_staged(
                Some(&foreground_gate),
                crate::offload::OffloadPriority::Urgent,
                &fg_count,
                || Ok(10usize),
                |count, _| {
                    *count += 1;
                    Ok(())
                },
                |count, &v| Ok(*count + v),
            )
            .unwrap(),
            Some(11)
        );
    }

    #[test]
    fn try_with_gpu_codec_staged_keeps_prepare_and_stage_outside_copy_gate() {
        let gate = Arc::new(crate::offload::CopyEngineGate::new());
        let codec_count = Mutex::new(0usize);
        let timed_gate = TimedGate::new(&gate);

        let res = try_with_gpu_codec_staged(
            Some(&timed_gate),
            crate::offload::OffloadPriority::Urgent,
            &codec_count,
            || {
                let peer = gate.enter_peer_graph().unwrap();
                drop(peer);
                Ok(42usize)
            },
            |count, &prepared| {
                // Peer graphs can enter during pinned host staging.
                assert_eq!(prepared, 42);
                *count += 1;
                let peer = gate.enter_peer_graph().unwrap();
                drop(peer);
                Ok(())
            },
            |count, &prepared| {
                // CopyEngineGate IS held during CUDA H2D/kernel execution.
                assert_eq!(*count, 1);
                assert!(
                    gate.try_enter_offload_batch(crate::offload::OffloadPriority::Urgent)
                        .unwrap()
                        .is_some(),
                    "concurrent offload batches remain allowed during execute"
                );
                Ok(prepared + *count)
            },
        )
        .unwrap();
        assert_eq!(res, Some(43));

        // If a peer graph enters while staging is in progress, execute is skipped cleanly
        // (returning Ok(None)) so the caller falls back to CPU decode without blocking.
        let executed = std::cell::Cell::new(false);
        let mut peer_during_stage = None;
        let fallback = try_with_gpu_codec_staged(
            Some(&timed_gate),
            crate::offload::OffloadPriority::Urgent,
            &codec_count,
            || Ok(()),
            |_count, ()| {
                peer_during_stage = Some(gate.enter_peer_graph().unwrap());
                Ok(())
            },
            |_count, ()| {
                executed.set(true);
                Ok(())
            },
        )
        .unwrap();
        assert!(fallback.is_none());
        assert!(!executed.get());
        drop(peer_during_stage);
    }

    #[test]
    fn with_gpu_codec_releasing_gate_unblocks_peer_graph_before_cpu_emission_and_yields_per_batch() {
        use std::sync::{
            Barrier,
            atomic::{AtomicUsize, Ordering},
        };

        let gate = Arc::new(crate::offload::CopyEngineGate::new());
        let emit_entered = Arc::new(Barrier::new(2));
        let emit_release = Arc::new(Barrier::new(2));
        let batches_started = Arc::new(AtomicUsize::new(0));

        let g = Arc::clone(&gate);
        let ee = Arc::clone(&emit_entered);
        let er = Arc::clone(&emit_release);
        let bs = Arc::clone(&batches_started);
        let capture = std::thread::spawn(move || {
            let timed_gate = TimedGate::new(&g);
            let codec_count = Mutex::new(0usize);
            for batch in 0..2 {
                with_gpu_codec_releasing_gate(Some(&timed_gate), &codec_count, |count, ce| {
                    bs.fetch_add(1, Ordering::Release);
                    *count += 1;
                    // Simulated D2H sync completed: release CopyEngineGate before CPU slab memcpy.
                    ce.take();
                    if batch == 0 {
                        ee.wait();
                        er.wait();
                    }
                    Ok(())
                })
                .unwrap();
            }
            *codec_count.lock().unwrap()
        });

        // Wait until batch 0 has dropped CopyEngineGate and entered simulated CPU slab emission.
        emit_entered.wait();
        // Peer-copy graph must enter immediately while batch 0 is still performing CPU slab emission.
        let peer_guard = gate.enter_peer_graph().unwrap();
        emit_release.wait();

        // While peer_guard is held, batch 1 must yield and block at CopyEngineGate instead of
        // running back-to-back under batch 0's lease.
        gate.wait_offload_waiting(1, Duration::from_secs(5));
        assert_eq!(
            batches_started.load(Ordering::Acquire),
            1,
            "batch 1 must not start while a waiting peer-copy graph holds CopyEngineGate"
        );

        drop(peer_guard);
        let final_count = capture.join().unwrap();
        assert_eq!(batches_started.load(Ordering::Acquire), 2);
        assert_eq!(final_count, 2);

        // Error before ce.take() still releases CopyEngineGate cleanly on return.
        let timed_gate = TimedGate::new(&gate);
        let err_count = Mutex::new(0usize);
        let err = with_gpu_codec_releasing_gate(Some(&timed_gate), &err_count, |_count, ce| {
            assert!(ce.is_some());
            Err::<(), _>(invalid("simulated D2H failure"))
        });
        assert!(err.is_err());
        let _peer_after_err = gate.enter_peer_graph().unwrap();
    }

    #[test]
    fn run_gated_gpu_codec_wave_carries_urgent_lease_and_releases_codec_between_chunks() {
        use std::sync::{Arc, Barrier, Mutex, atomic::{AtomicUsize, Ordering}};

        let gate = Arc::new(crate::offload::CopyEngineGate::new());
        let codec_mutex = Arc::new(Mutex::new(0usize));
        let chunks = [10usize, 20, 30];

        // 1. Non-urgent mode: releases gate after each chunk's D2H sync and re-acquires per chunk.
        let timed = TimedGate::new(&gate);
        let mut saw_lease_count = 0usize;
        run_gated_gpu_codec_wave(
            &timed,
            &codec_mutex,
            chunks.iter().copied(),
            |chunk| {
                assert!(
                    codec_mutex.try_lock().is_ok(),
                    "codec mutex must be unlocked during per-chunk descriptor preparation"
                );
                Ok(chunk)
            },
            |chunk, count, ce, has_more| {
                assert!(ce.is_some());
                saw_lease_count += 1;
                *count += chunk;
                crate::offload::copy_gate::OffloadBatchGuard::release_unless_continuing(
                    ce, has_more,
                );
                assert!(
                    ce.is_none(),
                    "non-urgent capture must drop CopyEngineGate before CPU slab emission"
                );
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(saw_lease_count, 3);
        assert_eq!(*codec_mutex.lock().unwrap(), 60);
        assert_eq!(gate.stats().background_quanta, 3);

        // 2. Urgent wave: retains one CopyEngineGate lease across consecutive chunks while
        //    releasing `gpu.codec` between chunks so concurrent restores can claim it, and
        //    accounts each continued chunk in `background_quanta`.
        gate.set_background_urgent(true);
        gate.set_urgent_wave_deadline_for_test(Some(Duration::from_secs(5)));
        let peer_started = Arc::new(Barrier::new(2));
        let wave_chunks_run = Arc::new(AtomicUsize::new(0));
        let peer_blocked_during_wave = Arc::new(AtomicUsize::new(0));
        let g = Arc::clone(&gate);
        let m = Arc::clone(&codec_mutex);
        let ps = Arc::clone(&peer_started);
        let wc = Arc::clone(&wave_chunks_run);
        let pb = Arc::clone(&peer_blocked_during_wave);
        let worker = std::thread::spawn(move || {
            let timed = TimedGate::new(&g);
            run_gated_gpu_codec_wave(
                &timed,
                &m,
                [1usize, 2, 3].into_iter(),
                |chunk| {
                    assert!(
                        m.try_lock().is_ok(),
                        "codec mutex must be released between chunks inside an urgent wave"
                    );
                    Ok(chunk)
                },
                |chunk, count, ce, has_more| {
                    *count += chunk;
                    let idx = wc.fetch_add(1, Ordering::AcqRel);
                    if idx == 0 {
                        // Signal the peer thread once chunk 0 holds the urgent lease.
                        ps.wait();
                    }
                    if idx == 1 {
                        // Give peer thread a brief window to queue; lease stays held across chunk 1
                        // because the urgent wave deadline has not expired and no urgent restore waits.
                        assert!(ce.as_ref().is_some_and(|l| l.should_continue_wave()));
                        pb.fetch_add(1, Ordering::AcqRel);
                    }
                    crate::offload::copy_gate::OffloadBatchGuard::release_unless_continuing(
                        ce, has_more,
                    );
                    if has_more {
                        assert!(
                            ce.is_some(),
                            "urgent wave should retain CopyEngineGate across non-final chunk {idx}"
                        );
                    } else {
                        assert!(ce.is_none(), "final chunk must drop CopyEngineGate");
                    }
                    Ok(())
                },
            )
            .unwrap();
        });
        peer_started.wait();
        // Peer graph enters only after the urgent wave finishes all 3 chunks and drops its lease.
        let _peer = gate.enter_peer_graph().unwrap();
        assert_eq!(wave_chunks_run.load(Ordering::Acquire), 3);
        assert_eq!(peer_blocked_during_wave.load(Ordering::Acquire), 1);
        worker.join().unwrap();
        assert_eq!(*codec_mutex.lock().unwrap(), 66);
        // 3 non-urgent + 1 initial urgent lease + 2 continued urgent quanta = 6 total.
        assert_eq!(gate.stats().background_quanta, 6);
        drop(_peer);

        // 3. Arriving urgent demotion mid-wave stops continuation on the next D2H boundary,
        //    and errors release both codec and gate cleanly.
        gate.set_urgent_wave_deadline_for_test(Some(Duration::from_secs(5)));
        let timed = TimedGate::new(&gate);
        let mut chunks_seen = 0usize;
        let err = run_gated_gpu_codec_wave(
            &timed,
            &codec_mutex,
            [1usize, 2, 3].into_iter(),
            Ok,
            |chunk, _count, ce, has_more| {
                chunks_seen += 1;
                if chunk == 1 {
                    gate.set_background_urgent(false);
                }
                crate::offload::copy_gate::OffloadBatchGuard::release_unless_continuing(
                    ce, has_more,
                );
                if chunk == 1 {
                    assert!(ce.is_none(), "demotion must release CopyEngineGate after chunk 1");
                }
                if chunk == 2 {
                    return Err(invalid("simulated mid-wave GPU codec error"));
                }
                Ok(())
            },
        );
        assert!(err.is_err());
        assert_eq!(chunks_seen, 2);
        assert!(codec_mutex.try_lock().is_ok());
        let _peer_after_err = gate.enter_peer_graph().unwrap();
    }

    #[test]
    #[ignore = "exercises multi-tier RankHub sharing on a real CUDA GPU"]
    fn shared_rank_hub_multiplexes_raw_tiers_on_one_cuda_stream_and_reopens_cleanly() {
        use crate::offload::registrar::CudaRegistrar;
        use flare_selene::slab::{SlabPool, Slot};

        let driver = Driver::load().unwrap();
        let mut ctx = std::ptr::null_mut();
        unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
            driver
                .check(
                    "cuDevicePrimaryCtxRetain",
                    (driver.primary_ctx_retain)(&mut ctx, 0),
                )
                .unwrap();
        }
        struct PrimaryCtx<'a>(&'a Driver);
        impl Drop for PrimaryCtx<'_> {
            fn drop(&mut self) {
                unsafe {
                    let _ = (self.0.primary_ctx_release)(0);
                }
            }
        }
        let proof = DrainProof::default();
        let _guard = proof.hold(PrimaryCtx(&driver));
        let context = ctx as usize;
        let stream = Stream::open_lowest_priority(context, 0).unwrap();
        let (page_bytes, row_bytes) = (4096usize, 4096usize);
        let n_pages = 4usize;
        let mut page_mem = proof.hold(stream.mapped_host_buffer(page_bytes * n_pages * 3).unwrap());
        let mut row_mem = proof.hold(stream.mapped_host_buffer(row_bytes * 4).unwrap());
        let page_addr = stream.mapped_address(&page_mem).unwrap() as u64;
        let row_addr = stream.mapped_address(&row_mem).unwrap() as u64;
        let geometry = CacheGeometry {
            placement: KvCompression::Off,
            codec_fields: Vec::new(),
            snapshot_pages: Vec::new(),
            page_tokens: 64,
            page_capacity: (n_pages * 3) as u64,
            row_capacity: 4,
            planes: vec![Plane {
                name: "kv".into(),
                address: page_addr,
                unit_bytes: page_bytes as u64,
            }],
            row: Plane {
                name: "state".into(),
                address: row_addr,
                unit_bytes: row_bytes as u64,
            },
        };
        let layout = Layout::new(std::slice::from_ref(&geometry)).unwrap();
        let mut pool_a = proof.hold(SlabPool::new(layout.page_record_bytes, 16, 0).unwrap());
        let mut pool_b = proof.hold(SlabPool::new(layout.page_record_bytes, 16, 0).unwrap());
        pool_a.register(&CudaRegistrar, context).unwrap();
        pool_b.register(&CudaRegistrar, context).unwrap();

        let src_a: Vec<Vec<u8>> = (0..n_pages)
            .map(|p| (0..page_bytes).map(|i| ((i * 7 + p * 19 + 1) & 0xff) as u8).collect())
            .collect();
        let src_b: Vec<Vec<u8>> = (0..n_pages)
            .map(|p| (0..page_bytes).map(|i| ((i * 11 + p * 23 + 5) & 0xff) as u8).collect())
            .collect();
        let row_a: Vec<u8> = (0..row_bytes).map(|i| ((i * 3 + 9) & 0xff) as u8).collect();
        let row_b: Vec<u8> = (0..row_bytes).map(|i| ((i * 5 + 17) & 0xff) as u8).collect();
        for p in 0..n_pages {
            page_mem.bytes_mut()[p * page_bytes..(p + 1) * page_bytes].copy_from_slice(&src_a[p]);
            page_mem.bytes_mut()[(n_pages + p) * page_bytes..(n_pages + p + 1) * page_bytes]
                .copy_from_slice(&src_b[p]);
        }
        row_mem.bytes_mut()[row_bytes..row_bytes * 2].copy_from_slice(&row_a);
        row_mem.bytes_mut()[row_bytes * 2..row_bytes * 3].copy_from_slice(&row_b);

        let hub = Arc::new(RankHub::default());
        let mut tier_a = Copiers::with_gate_and_hub(Vec::new(), None, Arc::clone(&hub))
            .start(&[(context, 0)], vec![geometry.clone()], Some(&pool_a))
            .unwrap();
        let mut tier_b = Copiers::with_gate_and_hub(Vec::new(), None, Arc::clone(&hub))
            .start(&[(context, 0)], vec![geometry.clone()], Some(&pool_b))
            .unwrap();
        let worker_a = Arc::clone(tier_a.ranks[0].worker.as_ref().unwrap());
        let worker_b = Arc::clone(tier_b.ranks[0].worker.as_ref().unwrap());
        assert!(
            Arc::ptr_eq(&worker_a, &worker_b),
            "tiers attached to one RankHub must share a single per-rank worker and CUDA stream"
        );

        let wait_reply = |t: &mut Transfers| -> Reply {
            let deadline = Instant::now() + Duration::from_secs(10);
            loop {
                let mut out = Vec::new();
                t.poll(&mut out);
                if let Some(reply) = out.pop() {
                    return reply;
                }
                assert!(Instant::now() < deadline, "timed out waiting for rank hub reply");
                std::thread::yield_now();
            }
        };

        let slots_a: Vec<usize> = (0..=n_pages as u32)
            .map(|s| pool_a.slot_address(Slot(s)))
            .collect();
        let slots_b: Vec<usize> = (0..=n_pages as u32)
            .map(|s| pool_b.slot_address(Slot(s)))
            .collect();

        // Interleave captures from both tiers on the shared stream, then restore tier_a
        // while tier_b is live.
        tier_a
            .submit(Job {
                id: flare_selene::JobId(1),
                window: 0,
                direction: Direction::Out,
                pages: (0..n_pages)
                    .map(|p| (PageId(p as u32), slots_a[p]))
                    .collect(),
                row: Some((StateSlotId(1), vec![slots_a[n_pages]])),
                replication: Default::default(),
                codec: None,
            })
            .unwrap();
        tier_b
            .submit(Job {
                id: flare_selene::JobId(1),
                window: 0,
                direction: Direction::Out,
                pages: (0..n_pages)
                    .map(|p| (PageId((n_pages + p) as u32), slots_b[p]))
                    .collect(),
                row: Some((StateSlotId(2), vec![slots_b[n_pages]])),
                replication: Default::default(),
                codec: None,
            })
            .unwrap();
        let cap_a = wait_reply(&mut tier_a);
        let cap_b = wait_reply(&mut tier_b);
        cap_a.result.unwrap();
        cap_b.result.unwrap();

        page_mem.bytes_mut()[n_pages * 2 * page_bytes..].fill(0xaa);
        row_mem.bytes_mut()[row_bytes * 3..].fill(0xaa);
        tier_a
            .submit(Job {
                id: flare_selene::JobId(2),
                window: 0,
                direction: Direction::In,
                pages: (0..n_pages)
                    .map(|p| (PageId((n_pages * 2 + p) as u32), slots_a[p]))
                    .collect(),
                row: Some((StateSlotId(3), vec![slots_a[n_pages]])),
                replication: Default::default(),
                codec: None,
            })
            .unwrap();
        let res_a = wait_reply(&mut tier_a);
        res_a.result.unwrap();
        for p in 0..n_pages {
            let off = (n_pages * 2 + p) * page_bytes;
            assert_eq!(&page_mem.bytes()[off..off + page_bytes], src_a[p].as_slice());
        }
        assert_eq!(&row_mem.bytes()[row_bytes * 3..row_bytes * 4], row_a.as_slice());

        // Staggered close: closing tier_a must leave the shared stream live for tier_b.
        tier_a.close().unwrap();
        page_mem.bytes_mut()[n_pages * 2 * page_bytes..].fill(0x55);
        row_mem.bytes_mut()[row_bytes * 3..].fill(0x55);
        tier_b
            .submit(Job {
                id: flare_selene::JobId(3),
                window: 0,
                direction: Direction::In,
                pages: (0..n_pages)
                    .map(|p| (PageId((n_pages * 2 + p) as u32), slots_b[p]))
                    .collect(),
                row: Some((StateSlotId(3), vec![slots_b[n_pages]])),
                replication: Default::default(),
                codec: None,
            })
            .unwrap();
        let res_b = wait_reply(&mut tier_b);
        res_b.result.unwrap();
        for p in 0..n_pages {
            let off = (n_pages * 2 + p) * page_bytes;
            assert_eq!(&page_mem.bytes()[off..off + page_bytes], src_b[p].as_slice());
        }
        assert_eq!(&row_mem.bytes()[row_bytes * 3..row_bytes * 4], row_b.as_slice());

        // Close last tier, then reopen a fresh tier_c on the same RankHub.
        tier_b.close().unwrap();
        let mut tier_c = Copiers::with_gate_and_hub(Vec::new(), None, Arc::clone(&hub))
            .start(&[(context, 0)], vec![geometry.clone()], Some(&pool_a))
            .unwrap();
        let worker_c = Arc::clone(tier_c.ranks[0].worker.as_ref().unwrap());
        assert!(
            !Arc::ptr_eq(&worker_a, &worker_c),
            "reopen after final close must spawn a fresh per-rank worker"
        );
        page_mem.bytes_mut()[n_pages * 2 * page_bytes..].fill(0x33);
        tier_c
            .submit(Job {
                id: flare_selene::JobId(4),
                window: 0,
                direction: Direction::In,
                pages: (0..n_pages)
                    .map(|p| (PageId((n_pages * 2 + p) as u32), slots_a[p]))
                    .collect(),
                row: None,
                replication: Default::default(),
                codec: None,
            })
            .unwrap();
        wait_reply(&mut tier_c).result.unwrap();
        for p in 0..n_pages {
            let off = (n_pages * 2 + p) * page_bytes;
            assert_eq!(&page_mem.bytes()[off..off + page_bytes], src_a[p].as_slice());
        }
        tier_c.close().unwrap();

        // Measure 2-stream dedicated baseline vs 1-stream shared RankHub on 16 x 256 KiB pages
        // (4 MiB per window) for concurrent tier_a restore + tier_b capture.
        let bench_page = 256 * 1024usize;
        let bench_pages = 16usize;
        let bench_mem = proof.hold(stream.mapped_host_buffer(bench_page * bench_pages * 2).unwrap());
        let bench_row = proof.hold(stream.mapped_host_buffer(4096 * 2).unwrap());
        let bench_geom = CacheGeometry {
            placement: KvCompression::Off,
            codec_fields: Vec::new(),
            snapshot_pages: Vec::new(),
            page_tokens: 64,
            page_capacity: (bench_pages * 2) as u64,
            row_capacity: 2,
            planes: vec![Plane {
                name: "kv".into(),
                address: stream.mapped_address(&bench_mem).unwrap() as u64,
                unit_bytes: bench_page as u64,
            }],
            row: Plane {
                name: "state".into(),
                address: stream.mapped_address(&bench_row).unwrap() as u64,
                unit_bytes: 4096,
            },
        };
        let bench_layout = Layout::new(std::slice::from_ref(&bench_geom)).unwrap();
        let mut bp_a = proof.hold(SlabPool::new(bench_layout.page_record_bytes, bench_pages, 0).unwrap());
        let mut bp_b = proof.hold(SlabPool::new(bench_layout.page_record_bytes, bench_pages, 0).unwrap());
        bp_a.register(&CudaRegistrar, context).unwrap();
        bp_b.register(&CudaRegistrar, context).unwrap();
        let bs_a: Vec<usize> = (0..bench_pages as u32)
            .map(|s| bp_a.slot_address(Slot(s)))
            .collect();
        let bs_b: Vec<usize> = (0..bench_pages as u32)
            .map(|s| bp_b.slot_address(Slot(s)))
            .collect();
        let measure = |shared_hub: bool| -> (usize, Duration, Duration, Duration) {
            let (hub_a, hub_b) = if shared_hub {
                let h = Arc::new(RankHub::default());
                (Arc::clone(&h), h)
            } else {
                (Arc::new(RankHub::default()), Arc::new(RankHub::default()))
            };
            let mut ta = Copiers::with_gate_and_hub(Vec::new(), None, hub_a)
                .start(&[(context, 0)], vec![bench_geom.clone()], Some(&bp_a))
                .unwrap();
            let mut tb = Copiers::with_gate_and_hub(Vec::new(), None, hub_b)
                .start(&[(context, 0)], vec![bench_geom.clone()], Some(&bp_b))
                .unwrap();
            let workers = if Arc::ptr_eq(
                ta.ranks[0].worker.as_ref().unwrap(),
                tb.ranks[0].worker.as_ref().unwrap(),
            ) {
                1
            } else {
                2
            };
            let iters = 10u64;
            let mut total_restore_wall = Duration::ZERO;
            let mut total_restore_active = Duration::ZERO;
            let mut total_pair_wall = Duration::ZERO;
            for i in 1..=iters {
                let t0 = Instant::now();
                tb.submit(Job {
                    id: flare_selene::JobId(i),
                    window: 0,
                    direction: Direction::Out,
                    pages: (0..bench_pages)
                        .map(|p| (PageId(p as u32), bs_b[p]))
                        .collect(),
                    row: None,
                    replication: Default::default(),
                    codec: None,
                })
                .unwrap();
                let tr0 = Instant::now();
                ta.submit(Job {
                    id: flare_selene::JobId(i),
                    window: 0,
                    direction: Direction::In,
                    pages: (0..bench_pages)
                        .map(|p| (PageId((bench_pages + p) as u32), bs_a[p]))
                        .collect(),
                    row: None,
                    replication: Default::default(),
                    codec: None,
                })
                .unwrap();
                let ra = wait_reply(&mut ta);
                let restore_wall = tr0.elapsed();
                let rb = wait_reply(&mut tb);
                let pair_wall = t0.elapsed();
                ra.result.unwrap();
                rb.result.unwrap();
                total_restore_wall += restore_wall;
                total_restore_active += ra.active_elapsed.unwrap_or_default();
                total_pair_wall += pair_wall;
            }
            ta.close().unwrap();
            tb.close().unwrap();
            (
                workers,
                total_restore_wall / iters as u32,
                total_restore_active / iters as u32,
                total_pair_wall / iters as u32,
            )
        };
        let (w_ded, rw_ded, ra_ded, pw_ded) = measure(false);
        let (w_shr, rw_shr, ra_shr, pw_shr) = measure(true);
        proof.finish(&mut [&mut tier_a, &mut tier_b, &mut tier_c]).unwrap();
        assert_eq!(w_ded, 2);
        assert_eq!(w_shr, 1);
        eprintln!(
            "RANK_HUB_SM120_BENCH_4MIB dedicated(workers={w_ded}) restore_wall={rw_ded:?} restore_active={ra_ded:?} pair_wall={pw_ded:?} | shared(workers={w_shr}) restore_wall={rw_shr:?} restore_active={ra_shr:?} pair_wall={pw_shr:?}"
        );
        drop(worker_a);
        drop(worker_b);
        drop(worker_c);
    }

    #[test]
    #[ignore = "exercises multi-tier RankHub sharing with worker-owned KvCompression::Gpu codec on a real CUDA GPU"]
    fn shared_rank_hub_multiplexes_gpu_codec_tiers_teardown_and_reopen() {
        let path = std::env::var("FLARE_TEST_KV_CODEC_CUBIN")
            .expect("set FLARE_TEST_KV_CODEC_CUBIN to a compiled kv_codec_gpu.cubin");
        let cubin = Arc::new(std::fs::read(path).unwrap());

        let driver = Driver::load().unwrap();
        let mut ctx = std::ptr::null_mut();
        unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
            driver
                .check(
                    "cuDevicePrimaryCtxRetain",
                    (driver.primary_ctx_retain)(&mut ctx, 0),
                )
                .unwrap();
        }
        struct PrimaryCtx<'a>(&'a Driver);
        impl Drop for PrimaryCtx<'_> {
            fn drop(&mut self) {
                unsafe {
                    let _ = (self.0.primary_ctx_release)(0);
                }
            }
        }
        let proof = DrainProof::default();
        let _guard = proof.hold(PrimaryCtx(&driver));
        let context = ctx as usize;
        let stream = Stream::open_lowest_priority(context, 0).unwrap();
        let (page_bytes, row_bytes) = (4096usize, 65536usize);
        let n_pages = 4usize;
        let mut page_mem = proof.hold(stream.mapped_host_buffer(page_bytes * n_pages * 3).unwrap());
        let mut row_mem = proof.hold(stream.mapped_host_buffer(row_bytes * 4).unwrap());
        let page_addr = stream.mapped_address(&page_mem).unwrap() as u64;
        let row_addr = stream.mapped_address(&row_mem).unwrap() as u64;
        let geometry = CacheGeometry {
            placement: KvCompression::Gpu,
            codec_fields: vec![
                CodecField {
                    buffer: "kv".into(),
                    offset: 0,
                    length: page_bytes as u64,
                    encoding: 2,
                },
                CodecField {
                    buffer: "state".into(),
                    offset: 0,
                    length: row_bytes as u64,
                    encoding: 1,
                },
            ],
            snapshot_pages: Vec::new(),
            page_tokens: 64,
            page_capacity: (n_pages * 3) as u64,
            row_capacity: 4,
            planes: vec![Plane {
                name: "kv".into(),
                address: page_addr,
                unit_bytes: page_bytes as u64,
            }],
            row: Plane {
                name: "state".into(),
                address: row_addr,
                unit_bytes: row_bytes as u64,
            },
        };

        let src_a: Vec<Vec<u8>> = (0..n_pages)
            .map(|p| (0..page_bytes).map(|i| (((i + p * 17) / 7) % 13) as u8).collect())
            .collect();
        let src_b: Vec<Vec<u8>> = (0..n_pages)
            .map(|p| (0..page_bytes).map(|i| (((i + p * 29 + 3) / 5) % 17) as u8).collect())
            .collect();
        let mut row_a = vec![0u8; row_bytes];
        let mut row_b = vec![0u8; row_bytes];
        for c in 0..128 {
            for r in 0..128 {
                let va = ((r as f32 * 0.01).sin() * (c as f32 * 0.02).cos()).to_bits();
                let vb = ((r as f32 * 0.03).cos() * (c as f32 * 0.01).sin()).to_bits();
                let idx = (c * 128 + r) * 4;
                row_a[idx..idx + 4].copy_from_slice(&va.to_le_bytes());
                row_b[idx..idx + 4].copy_from_slice(&vb.to_le_bytes());
            }
        }
        for p in 0..n_pages {
            page_mem.bytes_mut()[p * page_bytes..(p + 1) * page_bytes].copy_from_slice(&src_a[p]);
            page_mem.bytes_mut()[(n_pages + p) * page_bytes..(n_pages + p + 1) * page_bytes]
                .copy_from_slice(&src_b[p]);
        }
        row_mem.bytes_mut()[row_bytes..row_bytes * 2].copy_from_slice(&row_a);
        row_mem.bytes_mut()[row_bytes * 2..row_bytes * 3].copy_from_slice(&row_b);

        let hub = Arc::new(RankHub::default());
        let mut tier_a = Copiers::with_gate_and_hub(vec![Arc::clone(&cubin)], None, Arc::clone(&hub))
            .start(&[(context, 0)], vec![geometry.clone()], None)
            .unwrap();
        let mut tier_b = Copiers::with_gate_and_hub(vec![Arc::clone(&cubin)], None, Arc::clone(&hub))
            .start(&[(context, 0)], vec![geometry.clone()], None)
            .unwrap();
        let worker_a = Arc::clone(tier_a.ranks[0].worker.as_ref().unwrap());
        let worker_b = Arc::clone(tier_b.ranks[0].worker.as_ref().unwrap());
        assert!(
            Arc::ptr_eq(&worker_a, &worker_b),
            "GPU codec tiers attached to one RankHub must share one worker-owned GpuRankCodec"
        );

        let wait_reply = |t: &mut Transfers| -> Reply {
            let deadline = Instant::now() + Duration::from_secs(10);
            loop {
                let mut out = Vec::new();
                t.poll(&mut out);
                if let Some(reply) = out.pop() {
                    return reply;
                }
                assert!(Instant::now() < deadline, "timed out waiting for GPU codec rank hub reply");
                std::thread::yield_now();
            }
        };

        // Capture through both tiers on the shared worker-owned GpuRankCodec.
        let win_a = Window::capture(0);
        let win_b = Window::capture(0);
        tier_a
            .submit(Job {
                id: flare_selene::JobId(1),
                window: 0,
                direction: Direction::Out,
                pages: (0..n_pages as u32).map(|p| (PageId(p), p as usize)).collect(),
                row: Some((StateSlotId(1), vec![0])),
                replication: Default::default(),
                codec: Some(win_a.clone()),
            })
            .unwrap();
        tier_b
            .submit(Job {
                id: flare_selene::JobId(1),
                window: 0,
                direction: Direction::Out,
                pages: (0..n_pages as u32)
                    .map(|p| (PageId(n_pages as u32 + p), p as usize))
                    .collect(),
                row: Some((StateSlotId(2), vec![0])),
                replication: Default::default(),
                codec: Some(win_b.clone()),
            })
            .unwrap();
        wait_reply(&mut tier_a).result.unwrap();
        wait_reply(&mut tier_b).result.unwrap();
        let slots_a = proof.hold(win_a.capture.as_ref().unwrap().take_sorted());
        let slots_b = proof.hold(win_b.capture.as_ref().unwrap().take_sorted());
        assert_eq!(slots_a.len(), n_pages + 1);
        assert_eq!(slots_b.len(), n_pages + 1);

        // Restore tier_a and verify isolated per-tier DecodeCounters (each tier counted
        // only its own capture so far, and restoring tier_a must not mutate tier_b).
        let window_bytes = (n_pages * page_bytes + row_bytes) as u64;
        assert_eq!(
            tier_a.decode_counters().unwrap().lock().unwrap().original_bytes,
            window_bytes
        );
        assert_eq!(
            tier_b.decode_counters().unwrap().lock().unwrap().original_bytes,
            window_bytes
        );
        let restore_a = Window::restore_pinned(
            0,
            slots_a
                .iter()
                .map(|s| unsafe {
                    PinnedPacket::from_registered(
                        s.unit.clone(),
                        vec![(s.bytes.as_ptr() as usize, s.bytes.len())],
                    )
                })
                .collect(),
        );
        page_mem.bytes_mut()[n_pages * 2 * page_bytes..].fill(0xa5);
        row_mem.bytes_mut()[row_bytes * 3..].fill(0xa5);
        tier_a
            .submit(Job {
                id: flare_selene::JobId(2),
                window: 0,
                direction: Direction::In,
                pages: (0..n_pages as u32)
                    .map(|p| (PageId((n_pages * 2) as u32 + p), p as usize))
                    .collect(),
                row: Some((StateSlotId(3), vec![0])),
                replication: Default::default(),
                codec: Some(restore_a),
            })
            .unwrap();
        wait_reply(&mut tier_a).result.unwrap();
        for p in 0..n_pages {
            let off = (n_pages * 2 + p) * page_bytes;
            assert_eq!(&page_mem.bytes()[off..off + page_bytes], src_a[p].as_slice());
        }
        assert_eq!(&row_mem.bytes()[row_bytes * 3..row_bytes * 4], row_a.as_slice());
        assert_eq!(
            tier_a.decode_counters().unwrap().lock().unwrap().original_bytes,
            2 * window_bytes
        );
        assert_eq!(
            tier_b.decode_counters().unwrap().lock().unwrap().original_bytes,
            window_bytes
        );

        // Staggered close: close tier_a while tier_b continues GPU decode on the shared worker.
        tier_a.close().unwrap();
        let restore_b = Window::restore_pinned(
            0,
            slots_b
                .iter()
                .map(|s| unsafe {
                    PinnedPacket::from_registered(
                        s.unit.clone(),
                        vec![(s.bytes.as_ptr() as usize, s.bytes.len())],
                    )
                })
                .collect(),
        );
        page_mem.bytes_mut()[n_pages * 2 * page_bytes..].fill(0x5a);
        row_mem.bytes_mut()[row_bytes * 3..].fill(0x5a);
        tier_b
            .submit(Job {
                id: flare_selene::JobId(3),
                window: 0,
                direction: Direction::In,
                pages: (0..n_pages as u32)
                    .map(|p| (PageId((n_pages * 2) as u32 + p), p as usize))
                    .collect(),
                row: Some((StateSlotId(3), vec![0])),
                replication: Default::default(),
                codec: Some(restore_b),
            })
            .unwrap();
        wait_reply(&mut tier_b).result.unwrap();
        for p in 0..n_pages {
            let off = (n_pages * 2 + p) * page_bytes;
            assert_eq!(&page_mem.bytes()[off..off + page_bytes], src_b[p].as_slice());
        }
        assert_eq!(&row_mem.bytes()[row_bytes * 3..row_bytes * 4], row_b.as_slice());
        assert_eq!(
            tier_b.decode_counters().unwrap().lock().unwrap().original_bytes,
            2 * window_bytes
        );

        // Close last tier (drops worker-owned GpuRankCodec), then reopen tier_c cleanly.
        tier_b.close().unwrap();
        let mut tier_c = Copiers::with_gate_and_hub(vec![cubin], None, Arc::clone(&hub))
            .start(&[(context, 0)], vec![geometry], None)
            .unwrap();
        let worker_c = Arc::clone(tier_c.ranks[0].worker.as_ref().unwrap());
        assert!(!Arc::ptr_eq(&worker_a, &worker_c));
        let restore_c = Window::restore_pinned(
            0,
            slots_a
                .iter()
                .map(|s| unsafe {
                    PinnedPacket::from_registered(
                        s.unit.clone(),
                        vec![(s.bytes.as_ptr() as usize, s.bytes.len())],
                    )
                })
                .collect(),
        );
        page_mem.bytes_mut()[n_pages * 2 * page_bytes..].fill(0x11);
        row_mem.bytes_mut()[row_bytes * 3..].fill(0x11);
        tier_c
            .submit(Job {
                id: flare_selene::JobId(4),
                window: 0,
                direction: Direction::In,
                pages: (0..n_pages as u32)
                    .map(|p| (PageId((n_pages * 2) as u32 + p), p as usize))
                    .collect(),
                row: Some((StateSlotId(3), vec![0])),
                replication: Default::default(),
                codec: Some(restore_c),
            })
            .unwrap();
        wait_reply(&mut tier_c).result.unwrap();
        for p in 0..n_pages {
            let off = (n_pages * 2 + p) * page_bytes;
            assert_eq!(&page_mem.bytes()[off..off + page_bytes], src_a[p].as_slice());
        }
        assert_eq!(&row_mem.bytes()[row_bytes * 3..row_bytes * 4], row_a.as_slice());
        proof.finish(&mut [&mut tier_a, &mut tier_b, &mut tier_c]).unwrap();
        drop(worker_a);
        drop(worker_b);
        drop(worker_c);
    }

    #[test]
    fn gpu_codec_gate_wrappers_poison_before_releasing_lease_on_drain_error() {
        use std::sync::{Arc, Barrier};
        use crate::offload::CopyEngineGate;

        for staged in [false, true] {
            let gate = Arc::new(CopyEngineGate::new());
            let entered = Arc::new(Barrier::new(2));
            let peer_ready = Arc::new(Barrier::new(2));
            let peer_gate = Arc::clone(&gate);
            let peer_entered = Arc::clone(&entered);
            let peer_ready_bg = Arc::clone(&peer_ready);
            let peer_thread = std::thread::spawn(move || {
                peer_entered.wait();
                peer_ready_bg.wait();
                peer_gate.enter_peer_graph()
            });

            let dummy_codec = Mutex::new(());
            let timed = TimedGate::new(&gate);
            let err = if !staged {
                with_gpu_codec_releasing_gate(Some(&timed), &dummy_codec, |_, ce| {
                    assert!(ce.is_some());
                    entered.wait();
                    peer_ready.wait();
                    // Give peer_thread a moment to park on the gate condvar while `ce` is held.
                    std::thread::sleep(Duration::from_millis(20));
                    drain_on_err_with(
                        Some(&timed),
                        Err::<(), std::io::Error>(std::io::Error::other("simulated cuda launch failure")),
                        || Err(decode_error(std::io::Error::other("simulated stream drain failure"))),
                        decode_error,
                    )
                })
                .unwrap_err()
            } else {
                try_with_gpu_codec_staged(
                    Some(&timed),
                    OffloadPriority::Urgent,
                    &dummy_codec,
                    || Ok(()),
                    |_, _| Ok(()),
                    |_, _| {
                        entered.wait();
                        peer_ready.wait();
                        std::thread::sleep(Duration::from_millis(20));
                        drain_on_err_with(
                            Some(&timed),
                            Err::<(), std::io::Error>(std::io::Error::other("simulated cuda decode failure")),
                            || Err(decode_error(std::io::Error::other("simulated stream drain failure"))),
                            decode_error,
                        )
                    },
                )
                .unwrap_err()
            };
            assert!(err.to_string().contains("simulated stream drain failure"));
            // Peer waiting on `ce` must wake with Poisoned, never acquire a peer graph lease!
            let peer_res = peer_thread.join().unwrap();
            assert!(
                matches!(peer_res, Err(crate::Error::Execution(crate::ExecutionError::Poisoned(_)))),
                "waiting peer graph must observe Poisoned instead of acquiring gate after drain failure: {peer_res:?}"
            );
        }
    }
}
