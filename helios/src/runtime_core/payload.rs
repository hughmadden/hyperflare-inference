/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Bounded pinned staging overlaps direct file reads with asynchronous GPU uploads.

use crate::os::FileReadAt;
use std::{
    collections::{HashSet, VecDeque},
    fs::File,
    io,
    ptr::null_mut,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
};

use super::{
    NativeResources,
    archive::PayloadFile,
    driver::{Driver, Handle},
    format::{Memory, Core, invalid},
    protobuf::wire,
};
use crate::{Result, startup::Phase};

/// Graph-body record stream. Concrete variants keep the loader statically dispatched: the legacy
/// archive reader and a payload slice reader share one length-prefixed framing.
pub(super) enum RecordReader<'a> {
    Archive(super::archive::Records),
    Slice {
        bytes: Vec<u8>,
        position: usize,
    },
    /// Streaming plaintext, used for graph bodies that may be far larger than one buffer.
    Stream(Box<dyn std::io::Read + 'a>),
}

impl RecordReader<'_> {
    pub fn read<T: prost::Message + Default>(&mut self) -> crate::Result<T> {
        match self {
            RecordReader::Archive(records) => records.read(),
            RecordReader::Stream(reader) => {
                use std::io::Read as _;
                let mut prefix = [0u8; 4];
                reader
                    .read_exact(&mut prefix)
                    .map_err(|e| invalid(format!("truncated graph record: {e}")))?;
                let size = u32::from_le_bytes(prefix) as usize;
                if size > MAX_RECORD {
                    return Err(invalid("invalid graph record size"));
                }
                let mut body = vec![0u8; size];
                reader
                    .read_exact(&mut body)
                    .map_err(|e| invalid(format!("truncated graph record: {e}")))?;
                T::decode(body.as_slice()).map_err(|_| invalid("invalid graph record"))
            }
            RecordReader::Slice { bytes, position } => {
                let start = *position;
                let prefix = bytes
                    .get(start..start + 4)
                    .ok_or_else(|| invalid("truncated graph record"))?;
                let size = u32::from_le_bytes(prefix.try_into().unwrap()) as usize;
                if size > MAX_RECORD {
                    return Err(invalid("invalid graph record size"));
                }
                let body = bytes
                    .get(start + 4..start + 4 + size)
                    .ok_or_else(|| invalid("truncated graph record"))?;
                *position = start + 4 + size;
                T::decode(body).map_err(|_| invalid("invalid graph record"))
            }
        }
    }
    pub fn finish(mut self) -> crate::Result<()> {
        match self {
            RecordReader::Archive(records) => records.finish(),
            RecordReader::Stream(ref mut reader) => {
                use std::io::Read as _;
                let mut extra = [0u8; 1];
                match reader.read(&mut extra) {
                    Ok(0) => Ok(()),
                    Ok(_) => Err(invalid("trailing graph record bytes")),
                    Err(error) => Err(invalid(format!("read graph record: {error}"))),
                }
            }
            RecordReader::Slice { bytes, position } => {
                if position == bytes.len() {
                    Ok(())
                } else {
                    Err(invalid("trailing graph record bytes"))
                }
            }
        }
    }
}

/// The read surface the loader needs from whatever opened a core: the legacy archive or a
/// payload-format source over pinned reader files. Both resolve a resource key to one container
/// range, so the upload path is shared.
pub(super) trait Files: Sync {
    fn span<'a>(&self, core: &'a Core, key: &str) -> crate::Result<&'a wire::Span>;
    fn source(&self, span: &wire::Span) -> crate::Result<(&PayloadFile, u64)>;
    fn read(&self, core: &Core, key: &str) -> crate::Result<Vec<u8>>;
    fn records<'a>(&'a self, core: &Core, key: &str) -> crate::Result<RecordReader<'a>>;
    fn path(&self) -> &std::path::Path;
    /// Index of the container holding `span` in this source's pinned-file order.
    fn source_index(&self, span: &wire::Span) -> crate::Result<usize>;
    /// A filesystem path a child process or Windows API can open for this resource.
    fn asset_path(&self, span: &wire::Span) -> crate::Result<std::path::PathBuf>;
    fn release_page_cache(&self);
    /// Files whose unbuffered read exclusion must outlive the model.
    fn retained_files(&self) -> crate::Result<Vec<std::sync::Arc<std::fs::File>>>;
    /// Direct-I/O handles for this source's containers, used by embedding readers.
    fn direct_files(
        &self,
    ) -> Box<dyn Iterator<Item = crate::Result<std::sync::Arc<std::fs::File>>> + '_>;
    /// Direct-I/O handle for one container by `source_index`, avoiding opening unrelated files.
    fn direct_file(&self, index: usize) -> crate::Result<std::sync::Arc<std::fs::File>> {
        self.direct_files()
            .nth(index)
            .transpose()?
            .ok_or_else(|| invalid("payload container index out of range"))
    }
    fn validate(&self, core: &Core) -> crate::Result<()>;
    /// Streaming plaintext of one resource: decompressed for executables, direct for stored bytes.
    /// Inspection digests through this so a resource is never materialized.
    #[cfg_attr(not(any(test, feature = "test-tools")), allow(dead_code))]
    fn resource_reader<'a>(
        &'a self,
        core: &Core,
        key: &str,
    ) -> crate::Result<Box<dyn std::io::Read + 'a>>;
}

const CHUNK: usize = 4 << 20;
const MAX_STRIDED_WHOLE_RECORD: usize = 16 << 20;
const MAX_RECORD: usize = 1 << 20;
const SLOTS: usize = 4;
pub(super) const READERS: usize = 4;
const BLOCK: usize = 4096;

struct Staging<'a> {
    driver: &'a Driver,
    buffers: Vec<Handle>,
    events: Vec<Handle>,
    stream: Handle,
}

impl<'a> Staging<'a> {
    unsafe fn new(driver: &'a Driver, count: usize, chunk: usize) -> Result<Self> {
        let mut result = Self {
            driver,
            buffers: vec![],
            events: vec![],
            stream: null_mut(),
        };
        // SAFETY: The caller has made the owning CUDA context current. Partial
        // construction retains every allocated resource for Drop.
        unsafe {
            driver.check(
                "cuStreamCreate",
                (driver.stream_create)(&mut result.stream, 1),
            )?;
            for _ in 0..count {
                let mut buffer = null_mut();
                driver.check(
                    "cuMemHostAlloc",
                    (driver.host_allocate)(&mut buffer, chunk, 0),
                )?;
                result.buffers.push(buffer);
                let mut event = null_mut();
                driver.check("cuEventCreate", (driver.event_create)(&mut event, 2))?;
                result.events.push(event);
            }
        }
        Ok(result)
    }
}
impl Drop for Staging<'_> {
    fn drop(&mut self) {
        // SAFETY: Readers have joined before staging is dropped. A failed drain
        // retains the buffers because an upload may still reference them.
        unsafe {
            if !self.stream.is_null() && (self.driver.stream_sync)(self.stream) != 0 {
                return;
            }
            for event in &self.events {
                (self.driver.event_destroy)(*event);
            }
            for buffer in &self.buffers {
                (self.driver.host_free)(*buffer);
            }
            if !self.stream.is_null() {
                (self.driver.stream_destroy)(self.stream);
            }
        }
    }
}

#[derive(Clone)]
struct StridedChunkField {
    destination_base: u64,
    destination_stride: usize,
    source_offset: usize,
    nbytes: usize,
    memory: Memory,
    alloc_index: usize,
    alloc_offset_base: usize,
}

enum ChunkTarget {
    Contiguous {
        destination: u64,
        memory: Memory,
        alloc_index: usize,
        alloc_offset: usize,
    },
    Strided {
        record_stride: usize,
        record_count: usize,
        fields: Vec<StridedChunkField>,
    },
}

struct Chunk {
    file: Arc<File>,
    file_offset: u64,
    nbytes: usize,
    target: ChunkTarget,
}

impl Chunk {
    fn read_range(&self) -> (u64, usize, usize) {
        let skip = self.file_offset as usize % BLOCK;
        (
            self.file_offset - skip as u64,
            skip,
            (skip + self.nbytes).next_multiple_of(BLOCK),
        )
    }

    fn read<'a>(&self, file: &File, buffer: &'a mut [u8]) -> io::Result<&'a [u8]> {
        let (offset, skip, nbytes) = self.read_range();
        let read = loop {
            match file.read_at(&mut buffer[..nbytes], offset) {
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                result => break result?,
            }
        };
        if read < skip + self.nbytes {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "short model payload read",
            ));
        }
        Ok(&buffer[skip..skip + self.nbytes])
    }
}

/// The owner's mapped allocations must be live and unused by graph execution.
///
/// When `peer_intervals` is nonempty, scans loaded 8-byte aligned payload words and returns the
/// names of allocations whose stored bytes contain an address within a `Memory::Peer` interval
/// (such as kernel-P2P pointer tables).
pub(super) unsafe fn load<F: Files>(
    owner: &NativeResources,
    files: &F,
    core: &Core,
    phase: &Phase,
    ranks: usize,
    peer_intervals: &[(u64, u64)],
) -> Result<HashSet<String>> {
    let chunk_bytes = ((CHUNK / ranks) & !7).max(8);
    let mut chunks = Vec::new();
    for (alloc_index, allocation) in core.allocations.iter().enumerate() {
        if allocation.is_payload_bound() {
            // Every span names the payload resource that supplies it, so initializations that draw
            // from several payloads stay exact: no ordering or contiguity is assumed across spans.
            for (source, [offset, nbytes]) in allocation.sources.iter().zip(allocation.spans()) {
                let span = files.span(core, &source.resource)?;
                let (file, base) = files.source(span)?;
                let mut file_offset = base
                    .checked_add(source.offset)
                    .ok_or_else(|| invalid("allocation source offset overflow"))?;
                for start in (0..nbytes).step_by(chunk_bytes) {
                    let nbytes = chunk_bytes.min(nbytes - start);
                    chunks.push(Chunk {
                        file: file.file.clone(),
                        file_offset,
                        nbytes,
                        target: ChunkTarget::Contiguous {
                            destination: owner.allocations[&allocation.name].address
                                + (offset + start) as u64,
                            memory: allocation.memory,
                            alloc_index,
                            alloc_offset: offset + start,
                        },
                    });
                    file_offset += nbytes as u64;
                }
            }
            continue;
        }
        let Some(file) = &allocation.file else {
            continue;
        };
        let span = files.span(core, file)?;
        let (source, mut file_offset) = files.source(span)?;
        for [offset, nbytes] in allocation.spans() {
            for start in (0..nbytes).step_by(chunk_bytes) {
                let nbytes = chunk_bytes.min(nbytes - start);
                chunks.push(Chunk {
                    file: source.file.clone(),
                    file_offset,
                    nbytes,
                    target: ChunkTarget::Contiguous {
                        destination: owner.allocations[&allocation.name].address
                            + (offset + start) as u64,
                        memory: allocation.memory,
                        alloc_index,
                        alloc_offset: offset + start,
                    },
                });
                file_offset += nbytes as u64;
            }
        }
    }
    for strided in &core.strided_initializers {
        let span = files.span(core, &strided.resource)?;
        let (file, base) = files.source(span)?;
        let base_offset = base
            .checked_add(strided.offset)
            .ok_or_else(|| invalid("strided initializer source offset overflow"))?;
        let mut resolved_fields = Vec::with_capacity(strided.fields.len());
        for field in &strided.fields {
            let alloc_index = core
                .allocations
                .iter()
                .position(|a| a.name == field.allocation)
                .ok_or_else(|| invalid("strided initializer names an absent allocation"))?;
            let allocation = &core.allocations[alloc_index];
            let destination_base = owner.allocations[&field.allocation]
                .address
                .checked_add(field.destination_offset as u64)
                .ok_or_else(|| invalid("strided initializer destination address overflow"))?;
            resolved_fields.push(StridedChunkField {
                destination_base,
                destination_stride: field.destination_stride,
                source_offset: field.source_offset,
                nbytes: field.nbytes,
                memory: allocation.memory,
                alloc_index,
                alloc_offset_base: field.destination_offset,
            });
        }
        if strided.record_stride <= MAX_STRIDED_WHOLE_RECORD {
            let records_per_chunk = (chunk_bytes / strided.record_stride).max(1);
            for first_record in (0..strided.record_count).step_by(records_per_chunk) {
                let count = records_per_chunk.min(strided.record_count - first_record);
                let file_offset = base_offset
                    .checked_add((first_record as u64) * (strided.record_stride as u64))
                    .ok_or_else(|| invalid("strided initializer file offset overflow"))?;
                let fields: Vec<StridedChunkField> = resolved_fields
                    .iter()
                    .map(|field| {
                        let advance = first_record * field.destination_stride;
                        StridedChunkField {
                            destination_base: field.destination_base + advance as u64,
                            alloc_offset_base: field.alloc_offset_base + advance,
                            ..*field
                        }
                    })
                    .collect();
                chunks.push(Chunk {
                    file: file.file.clone(),
                    file_offset,
                    nbytes: count * strided.record_stride,
                    target: ChunkTarget::Strided {
                        record_stride: strided.record_stride,
                        record_count: count,
                        fields,
                    },
                });
            }
        } else {
            // Very large records fall back to field-level contiguous chunks to bound staging memory.
            for record in 0..strided.record_count {
                let record_file_offset = base_offset
                    .checked_add((record as u64) * (strided.record_stride as u64))
                    .ok_or_else(|| invalid("strided initializer file offset overflow"))?;
                for field in &resolved_fields {
                    let advance = record * field.destination_stride;
                    for start in (0..field.nbytes).step_by(chunk_bytes) {
                        let nbytes = chunk_bytes.min(field.nbytes - start);
                        chunks.push(Chunk {
                            file: file.file.clone(),
                            file_offset: record_file_offset
                                + field.source_offset as u64
                                + start as u64,
                            nbytes,
                            target: ChunkTarget::Contiguous {
                                destination: field.destination_base
                                    + (advance + start) as u64,
                                memory: field.memory,
                                alloc_index: field.alloc_index,
                                alloc_offset: field.alloc_offset_base + advance + start,
                            },
                        });
                    }
                }
            }
        }
    }
    if chunks.is_empty() {
        return Ok(HashSet::new());
    }
    let peer_flagged: Vec<AtomicBool> = (0..core.allocations.len())
        .map(|_| AtomicBool::new(false))
        .collect();
    let count = SLOTS.min(chunks.len());
    let chunk_size = chunks
        .iter()
        .map(|chunk| chunk.read_range().2)
        .max()
        .unwrap();
    // SAFETY: The owning context is current throughout loading and cleanup.
    let staging = unsafe { Staging::new(&owner.driver, count, chunk_size)? };
    let buffers: Vec<_> = staging
        .buffers
        .iter()
        .map(|buffer| *buffer as usize)
        .collect();
    let numa = crate::numa::device_numa_node(owner.device);
    thread::scope(|scope| -> Result<()> {
        let (work, available) = mpsc::sync_channel::<(usize, usize)>(count);
        let available = Arc::new(Mutex::new(available));
        let (ready, finished) = mpsc::sync_channel(count);
        for index in 0..READERS.min(count) {
            let (available, chunks, buffers, ready, path, peer_flagged) = (
                available.clone(),
                &chunks,
                &buffers,
                ready.clone(),
                files.path().to_path_buf(),
                &peer_flagged,
            );
            thread::Builder::new()
                .name(format!("flare-reader-{index}"))
                .spawn_scoped(scope, move || {
                    let _pin = crate::numa::pin_scope(numa, "flare-reader-numa");
                    // Each reader thread holds at most one O_DIRECT descriptor at a time,
                    // reopened from the already-pinned handle without pathname lookup.
                    let mut direct: Option<(usize, File)> = None;
                    loop {
                        let Ok((slot, index)) = available.lock().unwrap().recv() else {
                            break;
                        };
                        let chunk = &chunks[index];
                        let result = (|| -> Result<()> {
                            let key = Arc::as_ptr(&chunk.file) as usize;
                            if !matches!(direct, Some((cached, _)) if cached == key) {
                                direct = None;
                                let reopened =
                                    crate::os::direct_reopen(&chunk.file).map_err(|error| {
                                        invalid(format!(
                                            "open core payload for direct I/O: {error}"
                                        ))
                                    })?;
                                direct = Some((key, reopened));
                            }
                            let file = &direct.as_ref().unwrap().1;
                            let (_, _, nbytes) = chunk.read_range();
                            // SAFETY: A slot has one reader and is returned only after
                            // its upload event completes. Host chunks are disjoint
                            // validated ranges in mappings retained until scope exit.
                            let destination = unsafe {
                                std::slice::from_raw_parts_mut(buffers[slot] as *mut u8, nbytes)
                            };
                            let bytes = chunk.read(file, destination).map_err(|error| {
                                invalid(format!(
                                    "read {} at {}: {error}",
                                    path.display(),
                                    chunk.file_offset
                                ))
                            })?;
                            match &chunk.target {
                                ChunkTarget::Contiguous {
                                    destination,
                                    memory,
                                    alloc_index,
                                    alloc_offset,
                                } => {
                                    if !peer_intervals.is_empty()
                                        && !peer_flagged[*alloc_index].load(Ordering::Relaxed)
                                        && super::contains_interval_address(
                                            bytes,
                                            peer_intervals,
                                            Some(*alloc_offset),
                                        )
                                    {
                                        peer_flagged[*alloc_index].store(true, Ordering::Relaxed);
                                    }
                                    if matches!(memory, Memory::MappedHost) {
                                        unsafe {
                                            std::ptr::copy_nonoverlapping(
                                                bytes.as_ptr(),
                                                *destination as *mut u8,
                                                chunk.nbytes,
                                            );
                                        }
                                    }
                                }
                                ChunkTarget::Strided {
                                    record_stride,
                                    record_count,
                                    fields,
                                } => {
                                    for record in 0..*record_count {
                                        let rec_base = record * *record_stride;
                                        for field in fields {
                                            let src = &bytes[rec_base + field.source_offset
                                                ..rec_base + field.source_offset + field.nbytes];
                                            if !peer_intervals.is_empty()
                                                && !peer_flagged[field.alloc_index]
                                                    .load(Ordering::Relaxed)
                                                && super::contains_interval_address(
                                                    src,
                                                    peer_intervals,
                                                    Some(
                                                        field.alloc_offset_base
                                                            + record * field.destination_stride,
                                                    ),
                                                )
                                            {
                                                peer_flagged[field.alloc_index]
                                                    .store(true, Ordering::Relaxed);
                                            }
                                            if matches!(field.memory, Memory::MappedHost) {
                                                let dst = field.destination_base
                                                    + (record * field.destination_stride) as u64;
                                                unsafe {
                                                    std::ptr::copy_nonoverlapping(
                                                        src.as_ptr(),
                                                        dst as *mut u8,
                                                        field.nbytes,
                                                    );
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            Ok(())
                        })();
                        if ready.send((slot, index, result)).is_err() {
                            break;
                        }
                    }
                })
                .map_err(|e| e.to_string())?;
        }
        drop(ready);
        let mut next = 0;
        for slot in 0..count {
            work.send((slot, next)).map_err(|e| e.to_string())?;
            next += 1;
        }
        let mut inflight = VecDeque::new();
        let mut completed = 0;
        while completed < chunks.len() {
            let read = match finished.try_recv() {
                Ok(read) => Some(read),
                Err(mpsc::TryRecvError::Empty) if !inflight.is_empty() => None,
                Err(mpsc::TryRecvError::Empty) => Some(finished.recv().map_err(|e| e.to_string())?),
                Err(mpsc::TryRecvError::Disconnected) => {
                    return Err(invalid("payload readers stopped"));
                }
            };
            let (slot, index) = if let Some((slot, index, result)) = read {
                result?;
                let chunk = &chunks[index];
                match &chunk.target {
                    ChunkTarget::Contiguous {
                        destination,
                        memory: Memory::Device,
                        ..
                    } => {
                        // SAFETY: This slot remains unavailable to readers until its
                        // event has completed; the owner retains the destination.
                        unsafe {
                            owner.driver.check(
                                "cuMemcpyHtoDAsync_v2",
                                (owner.driver.upload_async)(
                                    *destination,
                                    staging.buffers[slot].byte_add(chunk.read_range().1),
                                    chunk.nbytes,
                                    staging.stream,
                                ),
                            )?;
                            owner.driver.check(
                                "cuEventRecord",
                                (owner.driver.event_record)(staging.events[slot], staging.stream),
                            )?;
                        }
                        inflight.push_back((slot, index));
                        continue;
                    }
                    ChunkTarget::Strided {
                        record_stride,
                        record_count,
                        fields,
                    } if fields.iter().any(|field| matches!(field.memory, Memory::Device)) => {
                        let skip = chunk.read_range().1;
                        // SAFETY: This slot remains unavailable to readers until its
                        // event has completed; the owner retains every destination allocation.
                        unsafe {
                            for record in 0..*record_count {
                                let rec_base = skip + record * *record_stride;
                                for field in fields {
                                    if matches!(field.memory, Memory::Device) {
                                        let dst = field.destination_base
                                            + (record * field.destination_stride) as u64;
                                        owner.driver.check(
                                            "cuMemcpyHtoDAsync_v2",
                                            (owner.driver.upload_async)(
                                                dst,
                                                staging.buffers[slot]
                                                    .byte_add(rec_base + field.source_offset),
                                                field.nbytes,
                                                staging.stream,
                                            ),
                                        )?;
                                    }
                                }
                            }
                            owner.driver.check(
                                "cuEventRecord",
                                (owner.driver.event_record)(staging.events[slot], staging.stream),
                            )?;
                        }
                        inflight.push_back((slot, index));
                        continue;
                    }
                    ChunkTarget::Contiguous { .. } | ChunkTarget::Strided { .. } => {}
                }
                (slot, index)
            } else {
                let (slot, index) = inflight.pop_front().unwrap();
                // SAFETY: Each event follows the upload that owns this slot.
                unsafe {
                    owner.driver.check(
                        "cuEventSynchronize",
                        (owner.driver.event_sync)(staging.events[slot]),
                    )?;
                }
                (slot, index)
            };
            completed += 1;
            phase.advance_bytes(chunks[index].nbytes as u64);
            if next < chunks.len() {
                work.send((slot, next)).map_err(|e| e.to_string())?;
                next += 1;
            }
        }
        drop(work);
        Ok(())
    })?;
    let mut peer_tables = HashSet::new();
    for (alloc_index, flag) in peer_flagged.into_iter().enumerate() {
        if flag.into_inner() {
            peer_tables.insert(core.allocations[alloc_index].name.clone());
        }
    }
    Ok(peer_tables)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::OpenOptions;
    use std::io::{Seek, SeekFrom, Write};

    #[repr(align(4096))]
    struct Aligned([u8; 3 * BLOCK]);

    #[test]
    fn direct_reads_preserve_unaligned_payloads_and_accept_partial_final_blocks() {
        let path = std::env::temp_dir().join(format!("helios-direct-read-{}", std::process::id()));
        let mut file = OpenOptions::new()
            .write(true)
            .read(true)
            .create_new(true)
            .open(&path)
            .unwrap();
        let reader = crate::os::direct_file(&path, false).unwrap();
        std::fs::remove_file(path).unwrap();
        let payload: Vec<_> = (0..BLOCK + 37).map(|i| (i % 251) as u8).collect();
        for offset in [0, 7, BLOCK as u64 - 1, BLOCK as u64, (1u64 << 32) + 7] {
            file.set_len(0).unwrap();
            file.seek(SeekFrom::Start(offset)).unwrap();
            file.write_all(&payload).unwrap();
            let chunk = Chunk {
                file: Arc::new(reader.try_clone().unwrap()),
                file_offset: offset,
                nbytes: payload.len(),
                target: ChunkTarget::Contiguous {
                    destination: 0,
                    memory: Memory::Device,
                    alloc_index: 0,
                    alloc_offset: 0,
                },
            };
            let mut buffer = Aligned([0xa5; 3 * BLOCK]);
            assert_eq!(chunk.read(&reader, &mut buffer.0).unwrap(), payload);
            file.set_len(offset + payload.len() as u64 - 1).unwrap();
            assert_eq!(
                chunk.read(&reader, &mut buffer.0).unwrap_err().kind(),
                io::ErrorKind::UnexpectedEof
            );
        }
    }

    #[test]
    fn strided_initializer_scatters_records_into_device_and_host_allocations() {
        if std::env::var_os("FLARE_RUN_CUDA_TESTS").as_deref() != Some(std::ffi::OsStr::new("1")) {
            return;
        }
        use super::super::format::{
            Allocation, Context, StridedField, StridedInitializer,
        };
        use std::collections::HashMap;
        use std::path::PathBuf;

        struct SingleFile {
            path: PathBuf,
            payload: PayloadFile,
        }
        impl Files for SingleFile {
            fn span<'a>(&self, core: &'a Core, key: &str) -> Result<&'a wire::Span> {
                core.resources
                    .get(key)
                    .ok_or_else(|| invalid(format!("missing resource {key}")))
            }
            fn source(&self, span: &wire::Span) -> Result<(&PayloadFile, u64)> {
                Ok((&self.payload, self.payload.start + span.offset))
            }
            fn read(&self, _core: &Core, _key: &str) -> Result<Vec<u8>> {
                unreachable!()
            }
            fn records<'a>(&'a self, _core: &Core, _key: &str) -> Result<RecordReader<'a>> {
                unreachable!()
            }
            fn path(&self) -> &std::path::Path {
                &self.path
            }
            fn source_index(&self, _span: &wire::Span) -> Result<usize> {
                Ok(0)
            }
            fn asset_path(&self, _span: &wire::Span) -> Result<PathBuf> {
                Ok(self.path.clone())
            }
            fn release_page_cache(&self) {}
            fn retained_files(&self) -> Result<Vec<Arc<File>>> {
                Ok(vec![])
            }
            fn direct_files(&self) -> Box<dyn Iterator<Item = Result<Arc<File>>> + '_> {
                Box::new(std::iter::empty())
            }
            fn validate(&self, _core: &Core) -> Result<()> {
                Ok(())
            }
            fn resource_reader<'a>(
                &'a self,
                _core: &Core,
                _key: &str,
            ) -> Result<Box<dyn std::io::Read + 'a>> {
                unreachable!()
            }
        }

        // Build a synthetic file containing:
        // 1) 4 KiB leading header
        // 2) 5 small slabs (each 44 KiB = 32 KiB f0 + 8 KiB f1 + 2 KiB f2 + 2 KiB 0xEE tail pad)
        // 3) 1 oversized slab (> MAX_STRIDED_WHOLE_RECORD: 16 MiB + 4 KiB stride) with 8 KiB f3
        //    to exercise the large-record field-chunk fallback.
        let small_stride = 44 * 1024usize;
        let small_count = 5usize;
        let f0_len = 32 * 1024usize;
        let f1_len = 8 * 1024usize;
        let f2_len = 2 * 1024usize;
        let small_offset = 4096usize;
        let large_offset = small_offset + small_stride * small_count;
        let large_stride = MAX_STRIDED_WHOLE_RECORD + 4096;
        let f3_len = 8 * 1024usize;
        let total_len = large_offset + large_stride;

        let mut blob = vec![0xEEu8; total_len];
        for r in 0..small_count {
            let base = small_offset + r * small_stride;
            for i in 0..f0_len {
                blob[base + i] = ((r * 37 + i * 3 + 1) & 0xff) as u8;
            }
            for i in 0..f1_len {
                blob[base + f0_len + i] = ((r * 53 + i * 5 + 2) & 0xff) as u8;
            }
            for i in 0..f2_len {
                blob[base + f0_len + f1_len + i] = ((r * 71 + i * 7 + 3) & 0xff) as u8;
            }
        }
        for i in 0..f3_len {
            blob[large_offset + 4096 + i] = ((i * 11 + 9) & 0xff) as u8;
        }

        let path = std::env::temp_dir().join(format!(
            "helios-strided-load-{}.bin",
            std::process::id()
        ));
        std::fs::write(&path, &blob).unwrap();
        let file = File::open(&path).unwrap();
        let files = SingleFile {
            path: path.clone(),
            payload: PayloadFile::new(Arc::new(file), 0, total_len as u64),
        };

        let driver = Driver::load().unwrap();
        let (major, minor) = unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
            let mut dev = 0;
            driver.check("cuDeviceGet", (driver.device)(&mut dev, 0)).unwrap();
            let mut maj = 0;
            let mut min = 0;
            driver
                .check("cuDeviceGetAttribute", (driver.device_attribute)(&mut maj, 75, dev))
                .unwrap();
            driver
                .check("cuDeviceGetAttribute", (driver.device_attribute)(&mut min, 76, dev))
                .unwrap();
            (maj, min)
        };

        // Allocate w0 (Device: 5 * f0_len + 256 leading gap), w1 (Device: 5 * f1_len + f3_len),
        // and h2 (MappedHost: 4 KiB-aligned containing 5 * f2_len).
        let w0_gap = 256usize;
        let w0_bytes = w0_gap + small_count * f0_len;
        let w1_bytes = small_count * f1_len + f3_len;
        let h2_bytes = (small_count * f2_len).next_multiple_of(4096);

        let mut resources = HashMap::new();
        resources.insert(
            "strided/0".to_string(),
            wire::Span {
                filename: String::new(),
                offset: small_offset as u64,
                nbytes: (small_stride * small_count) as u64,
            },
        );
        resources.insert(
            "strided/1".to_string(),
            wire::Span {
                filename: String::new(),
                offset: large_offset as u64,
                nbytes: large_stride as u64,
            },
        );
        let core = Core {
            resources,
            events: vec![],
            architecture: [major, minor],
            allocations: vec![
                Allocation {
                    name: "w0".into(),
                    nbytes: w0_bytes,
                    alignment: 256,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: None,
                    memory: Memory::Device,
                    sizing: None,
                },
                Allocation {
                    name: "w1".into(),
                    nbytes: w1_bytes,
                    alignment: 256,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: None,
                    memory: Memory::Device,
                    sizing: None,
                },
                Allocation {
                    name: "h2".into(),
                    nbytes: h2_bytes,
                    alignment: 4096,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: Some(0x1000_0000_0000),
                    memory: Memory::MappedHost,
                    sizing: None,
                },
            ],
            strided_initializers: vec![
                StridedInitializer {
                    resource: "strided/0".into(),
                    offset: 0,
                    record_stride: small_stride,
                    record_count: small_count,
                    fields: vec![
                        StridedField {
                            allocation: "w0".into(),
                            destination_offset: w0_gap,
                            destination_stride: f0_len,
                            source_offset: 0,
                            nbytes: f0_len,
                        },
                        StridedField {
                            allocation: "w1".into(),
                            destination_offset: 0,
                            destination_stride: f1_len,
                            source_offset: f0_len,
                            nbytes: f1_len,
                        },
                        StridedField {
                            allocation: "h2".into(),
                            destination_offset: 0,
                            destination_stride: f2_len,
                            source_offset: f0_len + f1_len,
                            nbytes: f2_len,
                        },
                    ],
                },
                StridedInitializer {
                    resource: "strided/1".into(),
                    offset: 0,
                    record_stride: large_stride,
                    record_count: 1,
                    fields: vec![StridedField {
                        allocation: "w1".into(),
                        destination_offset: small_count * f1_len,
                        destination_stride: f3_len,
                        source_offset: 4096,
                        nbytes: f3_len,
                    }],
                },
            ],
            modules: vec![],
            functions: vec![],
            graphs: vec![super::super::format::Graph {
                name: "dummy".into(),
                flags: 0,
                resource: "dummy".into(),
                node_count: 1,
                edge_count: 0,
                functions: vec![],
                min_compute_sms: 0,
                max_cluster_size: 0,
            }],
            reservations: vec![],
            execution: None,
            context: Context::default(),
            external_extents: vec![],
        };
        core.validate().unwrap();

        let mut owner = unsafe { NativeResources::initialize(&core, 0).unwrap() };
        let progress = crate::startup::StartupProgress::silent();
        let phase = progress.phase("Load strided test", None);
        unsafe {
            owner.allocate(&core, &phase).unwrap();
            load(&owner, &files, &core, &phase, 1, &[]).unwrap();
            let mut got_w0 = vec![0x5Au8; w0_bytes];
            owner
                .driver
                .check(
                    "cuMemcpyDtoH_v2",
                    (owner.driver.download)(
                        got_w0.as_mut_ptr().cast(),
                        owner.allocations["w0"].address,
                        w0_bytes,
                    ),
                )
                .unwrap();
            // Leading gap was zero-filled because w0 was not 100% covered by initializers.
            assert!(got_w0[..w0_gap].iter().all(|&b| b == 0));
            for r in 0..small_count {
                let expected = &blob[small_offset + r * small_stride..][..f0_len];
                assert_eq!(&got_w0[w0_gap + r * f0_len..][..f0_len], expected);
            }

            let mut got_w1 = vec![0x5Au8; w1_bytes];
            owner
                .driver
                .check(
                    "cuMemcpyDtoH_v2",
                    (owner.driver.download)(
                        got_w1.as_mut_ptr().cast(),
                        owner.allocations["w1"].address,
                        w1_bytes,
                    ),
                )
                .unwrap();
            for r in 0..small_count {
                let expected = &blob[small_offset + r * small_stride + f0_len..][..f1_len];
                assert_eq!(&got_w1[r * f1_len..][..f1_len], expected);
            }
            assert_eq!(
                &got_w1[small_count * f1_len..][..f3_len],
                &blob[large_offset + 4096..][..f3_len]
            );

            let got_h2 = std::slice::from_raw_parts(
                owner.allocations["h2"].address as *const u8,
                h2_bytes,
            );
            for r in 0..small_count {
                let expected = &blob[small_offset + r * small_stride + f0_len + f1_len..][..f2_len];
                assert_eq!(&got_h2[r * f2_len..][..f2_len], expected);
            }
            assert!(got_h2[small_count * f2_len..].iter().all(|&b| b == 0));
        }
        let _ = std::fs::remove_file(path);
    }
}
