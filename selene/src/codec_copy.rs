// SPDX-License-Identifier: Apache-2.0

//! Stored rank shares passed between a host store and its device copier.
use crate::shared::{packed, wire::PackedUnit};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DecodeStats {
    pub original_bytes: u64,
    pub stored_bytes: u64,
    pub transform_ns: u64,
    pub failed_windows: u64,
    pub stored_failures: u64,
    pub original_failures: u64,
}

pub type DecodeCounters = Arc<std::sync::Mutex<DecodeStats>>;

/// CPU encoder configuration shared with `MemoryStore` so `cpu` mode can copy
/// raw bytes out of VRAM on the CUDA transfer thread without blocking it on
/// CPU compression, then encode DRAM slabs asynchronously on a bounded host pool.
#[cfg(feature = "codec")]
#[derive(Clone)]
pub struct HostEncoder {
    pub profile: [u8; 32],
    pub page: Arc<crate::shared::codec::Plan>,
    pub row: Arc<crate::shared::codec::Plan>,
    pub counters: Option<DecodeCounters>,
}

#[derive(Clone, Debug)]
pub struct PinnedPacket {
    pub unit: PackedUnit,
    pub(crate) spans: Vec<(usize, usize)>,
}

impl PinnedPacket {
    /// # Safety
    /// The ranges must stay registered and immutable through the last copier fence.
    #[cfg(any(test, feature = "test-support"))]
    pub unsafe fn from_registered(unit: PackedUnit, spans: Vec<(usize, usize)>) -> Self {
        Self { unit, spans }
    }
    /// # Safety
    /// The copier must still own the immutable slab pin or transport window lease.
    pub unsafe fn chunks(&self) -> Vec<&[u8]> {
        self.spans
            .iter()
            .map(|&(address, length)| unsafe {
                std::slice::from_raw_parts(address as *const u8, length)
            })
            .collect()
    }
}

#[derive(Debug)]
pub struct CaptureSlot {
    pub unit: PackedUnit,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Default)]
struct DirectSlabState {
    page_offset: usize,
    row_offset: usize,
    page_dir: Vec<(PackedUnit, usize)>,
    row_dir: Vec<(PackedUnit, usize)>,
    error: Option<&'static str>,
}

#[derive(Debug)]
struct DirectSlabTarget {
    page_addrs: Vec<usize>,
    row_addrs: Vec<usize>,
    slab_bytes: usize,
    state: std::sync::Mutex<DirectSlabState>,
}

#[derive(Debug, Default)]
pub struct CaptureWindow {
    pub units: std::sync::Mutex<Vec<CaptureSlot>>,
    direct: Option<DirectSlabTarget>,
}

impl CaptureWindow {
    pub fn with_slabs(page_addrs: Vec<usize>, row_addrs: Vec<usize>, slab_bytes: usize) -> Self {
        Self {
            units: std::sync::Mutex::new(Vec::new()),
            direct: Some(DirectSlabTarget {
                page_addrs,
                row_addrs,
                slab_bytes,
                state: std::sync::Mutex::new(DirectSlabState::default()),
            }),
        }
    }

    pub fn push(&self, unit: PackedUnit, bytes: Vec<u8>) {
        if self.try_push_direct(&unit, &bytes) {
            return;
        }
        self.units.lock().unwrap().push(CaptureSlot { unit, bytes });
    }

    /// Write an encoded unit directly into the target DRAM slabs on the calling
    /// transfer thread when a slab destination is attached (zero heap allocation
    /// and zero main-thread copy), falling back to a `Vec<u8>` slot otherwise.
    pub fn push_slice(&self, unit: PackedUnit, bytes: &[u8]) {
        if self.try_push_direct(&unit, bytes) {
            return;
        }
        self.units.lock().unwrap().push(CaptureSlot {
            unit,
            bytes: bytes.to_vec(),
        });
    }

    fn try_push_direct(&self, unit: &PackedUnit, bytes: &[u8]) -> bool {
        let Some(target) = &self.direct else {
            return false;
        };
        let is_page = unit.kind == crate::shared::wire::packed_unit::Kind::Page as i32;
        let addrs = if is_page {
            &target.page_addrs
        } else {
            &target.row_addrs
        };
        let cap = addrs.len().saturating_mul(target.slab_bytes);
        let start = {
            let mut st = target.state.lock().unwrap();
            if st.error.is_some() {
                return true;
            }
            // Compaction reads the length from the directory, not the reservation.
            if bytes.is_empty() || unit.stored_length != bytes.len() as u64 {
                st.error = Some("direct slab capture has invalid stored length");
                return true;
            }
            let offset = if is_page {
                &mut st.page_offset
            } else {
                &mut st.row_offset
            };
            let Some(end) = offset.checked_add(bytes.len()).filter(|&end| end <= cap) else {
                st.error = Some("direct slab capture exceeded allocated slab capacity");
                return true;
            };
            let start = *offset;
            *offset = end;
            if is_page {
                st.page_dir.push((unit.clone(), start));
            } else {
                st.row_dir.push((unit.clone(), start));
            }
            start
        };
        // SAFETY: exclusive non-overlapping byte range reserved inside pinned slabs
        // owned by an unpublished `MemoryStore` record until transfer completion.
        unsafe {
            write_to_slabs(addrs, target.slab_bytes, start, bytes);
        }
        true
    }

    pub fn take_direct(
        &self,
    ) -> Option<
        std::result::Result<
            (
                Vec<(PackedUnit, usize)>,
                usize,
                Vec<(PackedUnit, usize)>,
                usize,
            ),
            &'static str,
        >,
    > {
        let target = self.direct.as_ref()?;
        let mut st = target.state.lock().unwrap();
        if let Some(error) = st.error {
            return Some(Err(error));
        }
        let mut page_dir = std::mem::take(&mut st.page_dir);
        let mut row_dir = std::mem::take(&mut st.row_dir);
        page_dir.sort_by_key(|(u, _)| (u.kind, u.logical_index, u.stored_rank));
        row_dir.sort_by_key(|(u, _)| (u.kind, u.logical_index, u.stored_rank));
        // SAFETY: `take_direct` runs only after all transfer threads drain and before the
        // record is published, so this call holds exclusive access to `target` slabs.
        let page_keep = unsafe {
            dedup_and_compact_slabs(
                &target.page_addrs,
                target.slab_bytes,
                &mut page_dir,
                st.page_offset,
            )
        };
        let row_keep = unsafe {
            dedup_and_compact_slabs(
                &target.row_addrs,
                target.slab_bytes,
                &mut row_dir,
                st.row_offset,
            )
        };
        Some(Ok((page_dir, page_keep, row_dir, row_keep)))
    }

    pub fn take_sorted(&self) -> Vec<CaptureSlot> {
        let mut units = std::mem::take(&mut *self.units.lock().unwrap());
        units.sort_by_key(|s| (s.unit.kind, s.unit.logical_index, s.unit.stored_rank));
        units
    }
}

#[derive(Debug)]
pub struct Window {
    pub first: u64,
    pub packets: Vec<PinnedPacket>,
    pub capture: Option<Arc<CaptureWindow>>,
}

impl PartialEq for Window {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
    }
}
impl Eq for Window {}

impl Window {
    pub fn restore_pinned(first: u64, packets: Vec<PinnedPacket>) -> Arc<Self> {
        Arc::new(Self {
            first,
            packets,
            capture: None,
        })
    }

    pub fn capture(first: u64) -> Arc<Self> {
        Arc::new(Self {
            first,
            packets: Vec::new(),
            capture: Some(Arc::new(CaptureWindow::default())),
        })
    }

    pub fn capture_shared(first: u64, capture: Arc<CaptureWindow>) -> Arc<Self> {
        Arc::new(Self {
            first,
            packets: Vec::new(),
            capture: Some(capture),
        })
    }
}

#[cfg(feature = "codec")]
pub fn profile(geometry: &[crate::CacheGeometry]) -> Option<[u8; 32]> {
    if geometry
        .iter()
        .any(|rank| rank.placement == crate::offload::KvCompression::Off)
    {
        return None;
    }
    checked_profile(geometry).ok()
}

#[cfg(feature = "codec")]
pub fn checked_profile(geometry: &[crate::CacheGeometry]) -> std::result::Result<[u8; 32], String> {
    let mut expected = None;
    for (rank, g) in geometry.iter().enumerate() {
        let actual = g
            .checked_codec_profile()
            .map_err(|e| format!("rank {rank}: {e}"))?;
        if expected.is_some_and(|p| p != actual) {
            return Err(format!(
                "codec field layout on rank {rank} differs from rank 0"
            ));
        }
        expected = Some(actual);
    }
    expected.ok_or_else(|| "no cache ranks".to_owned())
}

#[cfg(feature = "codec")]
pub fn receive_profiles(geometry: &[crate::CacheGeometry]) -> Vec<[u8; 32]> {
    if geometry.is_empty()
        || geometry
            .iter()
            .any(|rank| rank.placement == crate::offload::KvCompression::Off)
    {
        return Vec::new();
    }
    if checked_profile(geometry).is_err() {
        return Vec::new();
    }
    let g0 = &geometry[0];
    let mut out = Vec::with_capacity(2);
    if let Ok(cpu) =
        crate::shared::codec_layout::profile(g0, crate::shared::codec_layout::REVISION_CPU)
    {
        out.push(cpu);
    }
    if let Ok(gpu) =
        crate::shared::codec_layout::profile(g0, crate::shared::codec_layout::REVISION_GPU)
        && !out.contains(&gpu)
    {
        out.push(gpu);
    }
    out
}

#[cfg(not(feature = "codec"))]
pub fn receive_profiles(_geometry: &[crate::CacheGeometry]) -> Vec<[u8; 32]> {
    Vec::new()
}

/// Return whether two packed units for the same logical item carry identical metadata and checksums.
pub(crate) fn units_metadata_match(a: &PackedUnit, b: &PackedUnit) -> bool {
    a.kind == b.kind
        && a.logical_index == b.logical_index
        && a.representation == b.representation
        && a.profile == b.profile
        && a.original_length == b.original_length
        && a.stored_length == b.stored_length
        && a.stored_crc == b.stored_crc
        && a.original_crc == b.original_crc
        && a.raw_xxh3 == b.raw_xxh3
}

/// Fold `duplicate`'s rank coverage into `target.replicas`, keeping ranks strictly ascending.
pub(crate) fn merge_replicas(target: &mut PackedUnit, duplicate: &PackedUnit) {
    target.replicas.push(duplicate.stored_rank);
    target.replicas.extend_from_slice(&duplicate.replicas);
    target.replicas.sort_unstable();
    target.replicas.dedup();
}

/// Deduplicate byte-identical per-rank [`CaptureSlot`] entries sorted by
/// `(kind, logical_index, stored_rank)`, recording dropped ranks in `PackedUnit.replicas`.
pub(crate) fn dedup_capture_slots(slots: &mut Vec<CaptureSlot>) {
    if slots.len() <= 1 {
        return;
    }
    let mut kept: Vec<CaptureSlot> = Vec::with_capacity(slots.len());
    let mut group_start = 0usize;
    for slot in std::mem::take(slots) {
        if kept.get(group_start).is_some_and(|first| {
            first.unit.kind != slot.unit.kind || first.unit.logical_index != slot.unit.logical_index
        }) {
            group_start = kept.len();
        }
        if let Some(existing) = kept[group_start..]
            .iter_mut()
            .find(|k| units_metadata_match(&k.unit, &slot.unit) && k.bytes == slot.bytes)
        {
            merge_replicas(&mut existing.unit, &slot.unit);
        } else {
            kept.push(slot);
        }
    }
    *slots = kept;
}

unsafe fn slabs_equal(
    addrs: &[usize],
    slab_bytes: usize,
    mut off_a: usize,
    mut off_b: usize,
    mut len: usize,
) -> bool {
    while len > 0 {
        let idx_a = off_a / slab_bytes;
        let within_a = off_a % slab_bytes;
        let idx_b = off_b / slab_bytes;
        let within_b = off_b % slab_bytes;
        let take = len.min(slab_bytes - within_a).min(slab_bytes - within_b);
        // SAFETY: caller owns immutable read access across both ranges inside `addrs`.
        let a = unsafe { std::slice::from_raw_parts((addrs[idx_a] + within_a) as *const u8, take) };
        let b = unsafe { std::slice::from_raw_parts((addrs[idx_b] + within_b) as *const u8, take) };
        if a != b {
            return false;
        }
        off_a += take;
        off_b += take;
        len -= take;
    }
    true
}

/// Slide a packet toward the start of a possibly fragmented slab list.
///
/// # Safety
/// The caller must exclusively own both ranges in a list of distinct, writable slabs.
unsafe fn slide_packet(
    addrs: &[usize],
    slab_bytes: usize,
    mut src: usize,
    mut dst: usize,
    mut len: usize,
) {
    assert!(
        dst < src,
        "packet slide must move toward the start of the slabs"
    );
    while len > 0 {
        let from = src % slab_bytes;
        let to = dst % slab_bytes;
        let take = len.min(slab_bytes - from).min(slab_bytes - to);
        // SAFETY: neither span crosses a slab boundary. A hole can be smaller
        // than the packet, so copy forward and allow overlap within a slab.
        unsafe {
            std::ptr::copy(
                (addrs[src / slab_bytes] + from) as *const u8,
                (addrs[dst / slab_bytes] + to) as *mut u8,
                take,
            );
        }
        src += take;
        dst += take;
        len -= take;
    }
}

/// Deduplicate byte-identical per-rank packed units inside `addrs` (with `dir` already sorted by
/// `(kind, logical_index, stored_rank)`), compacting kept payloads tightly from offset 0 when any
/// duplicate was eliminated, and returning the number of slabs required.
///
/// # Safety
/// The caller must exclusively own distinct writable slabs covering `[0, written_end)`.
/// The directory must describe disjoint, initialized reservations within that range.
unsafe fn dedup_and_compact_slabs(
    addrs: &[usize],
    slab_bytes: usize,
    dir: &mut Vec<(PackedUnit, usize)>,
    written_end: usize,
) -> usize {
    if dir.len() <= 1 || slab_bytes == 0 {
        return if slab_bytes == 0 {
            0
        } else {
            written_end.div_ceil(slab_bytes)
        };
    }
    let original_len = dir.len();
    let mut kept: Vec<(PackedUnit, usize)> = Vec::with_capacity(original_len);
    let mut group_start = 0usize;
    for (unit, offset) in dir.drain(..) {
        if kept.get(group_start).is_some_and(|(first, _)| {
            first.kind != unit.kind || first.logical_index != unit.logical_index
        }) {
            group_start = kept.len();
        }
        let duplicate = kept[group_start..].iter_mut().find(|(k, k_off)| {
            units_metadata_match(k, &unit)
                && unsafe {
                    slabs_equal(
                        addrs,
                        slab_bytes,
                        *k_off,
                        offset,
                        unit.stored_length as usize,
                    )
                }
        });
        if let Some((existing, first_offset)) = duplicate {
            // Keep the lowest rank's metadata but the earliest identical bytes.
            *first_offset = (*first_offset).min(offset);
            merge_replicas(existing, &unit);
        } else {
            kept.push((unit, offset));
        }
    }
    if kept.len() == original_len {
        *dir = kept;
        return written_end.div_ceil(slab_bytes);
    }
    // Reservations follow rank arrival, not logical page order. In reservation
    // order each destination ends at or before the next unread packet.
    kept.sort_unstable_by_key(|(_, offset)| *offset);
    let mut cursor = 0;
    for (unit, offset) in &mut kept {
        let len = unit.stored_length as usize;
        if *offset != cursor {
            // SAFETY: all comparisons finished, and the unpublished record owns
            // these disjoint reservations until the directory is returned.
            unsafe { slide_packet(addrs, slab_bytes, *offset, cursor, len) };
            *offset = cursor;
        }
        cursor += len;
    }
    // Restore and spill gather by offset in canonical directory order.
    kept.sort_unstable_by_key(|(u, _)| (u.kind, u.logical_index, u.stored_rank));
    *dir = kept;
    cursor.div_ceil(slab_bytes)
}

/// Copy `bytes` into `addrs` starting at byte offset `dst_off` across fixed-size slabs.
///
/// # Safety
/// The caller must hold exclusive mutable access to `[dst_off, dst_off + bytes.len())`
/// inside `addrs`.
pub(crate) unsafe fn write_to_slabs(
    addrs: &[usize],
    slab_bytes: usize,
    mut dst_off: usize,
    bytes: &[u8],
) {
    let mut src_pos = 0usize;
    let mut remaining = bytes.len();
    while remaining > 0 {
        let idx = dst_off / slab_bytes;
        let within = dst_off % slab_bytes;
        let take = remaining.min(slab_bytes - within);
        let addr = addrs[idx] + within;
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr().add(src_pos), addr as *mut u8, take);
        }
        dst_off += take;
        src_pos += take;
        remaining -= take;
    }
}

#[cfg(any(test, feature = "test-support"))]
pub fn reader_caps(profile: Option<[u8; 32]>) -> crate::shared::wire::CodecCaps {
    let slice: Vec<[u8; 32]> = profile.into_iter().collect();
    reader_caps_many(&slice)
}

pub fn reader_caps_many(profiles: &[[u8; 32]]) -> crate::shared::wire::CodecCaps {
    let mut caps = packed::raw_reader();
    for profile in profiles {
        if !caps
            .receive_profiles
            .iter()
            .any(|p| p.as_slice() == profile.as_slice())
        {
            caps.receive_profiles.push(profile.to_vec());
        }
    }
    caps
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::{
        packed::Layout as PackedLayout,
        record::RankSizes,
        wire::{
            PackedOffer,
            packed_unit::{Kind, Representation},
        },
    };

    fn packet_unit(kind: Kind, index: u64, rank: u32, payload: &[u8], orig_len: u64) -> PackedUnit {
        PackedUnit {
            kind: kind as i32,
            logical_index: index,
            stored_rank: rank,
            representation: Representation::Packet as i32,
            profile: vec![0x77; 32],
            original_length: orig_len,
            stored_length: payload.len() as u64,
            replicas: Vec::new(),
            stored_crc: packed::crc32(payload),
            original_crc: 0x1234_5678,
            raw_xxh3: 0,
        }
    }

    #[test]
    fn direct_slab_capture_deduplicates_identical_and_pairwise_rank_packets() {
        const SLAB_BYTES: usize = 64;
        const ORIG: u64 = 4096;
        let mut page_slabs: Vec<Vec<u8>> = (0..16).map(|_| vec![0u8; SLAB_BYTES]).collect();
        let mut row_slabs: Vec<Vec<u8>> = (0..4).map(|_| vec![0u8; SLAB_BYTES]).collect();
        let page_addrs: Vec<usize> = page_slabs
            .iter_mut()
            .map(|s| s.as_mut_ptr() as usize)
            .collect();
        let row_addrs: Vec<usize> = row_slabs
            .iter_mut()
            .map(|s| s.as_mut_ptr() as usize)
            .collect();

        let win = CaptureWindow::with_slabs(page_addrs.clone(), row_addrs.clone(), SLAB_BYTES);
        let mla_pkt = vec![0xAAu8; 40];
        let gqa_a = vec![0xB1u8; 36];
        let gqa_b = vec![0xB2u8; 36];
        let row_pkt = vec![0xCCu8; 30];

        // Push out of rank order (3, 1, 0, 2) just like concurrent per-rank transfer threads.
        for &rank in &[3u32, 1, 0, 2] {
            // Page 0: all 4 ranks identical (4:1 MLA dedup).
            win.push_slice(packet_unit(Kind::Page, 0, rank, &mla_pkt, ORIG), &mla_pkt);
            // Page 1: ranks {0, 1} identical and {2, 3} identical (2:1 GQA dedup).
            let p1 = if rank < 2 { &gqa_a } else { &gqa_b };
            win.push_slice(packet_unit(Kind::Page, 1, rank, p1, ORIG), p1);
            // Page 2: all 4 ranks distinct.
            let p2 = vec![0xD0u8 + rank as u8; 24];
            win.push_slice(packet_unit(Kind::Page, 2, rank, &p2, ORIG), &p2);
            // Row: all 4 ranks identical.
            win.push_slice(packet_unit(Kind::Row, 0, rank, &row_pkt, ORIG), &row_pkt);
        }

        let (page_dir, page_keep, row_dir, row_keep) = win.take_direct().unwrap().unwrap();
        // Kept page bytes: 40 (p0) + 36*2 (p1) + 24*4 (p2) = 208 bytes -> 4 slabs (vs 400 -> 7 slabs).
        assert_eq!(page_dir.len(), 1 + 2 + 4);
        assert_eq!(page_keep, 208usize.div_ceil(SLAB_BYTES));
        assert_eq!(page_dir[0].0.stored_rank, 0);
        assert_eq!(page_dir[0].0.replicas, vec![1, 2, 3]);
        assert_eq!(page_dir[1].0.stored_rank, 0);
        assert_eq!(page_dir[1].0.replicas, vec![1]);
        assert_eq!(page_dir[2].0.stored_rank, 2);
        assert_eq!(page_dir[2].0.replicas, vec![3]);
        for (i, (u, _)) in page_dir[3..].iter().enumerate() {
            assert_eq!(u.stored_rank, i as u32);
            assert!(u.replicas.is_empty());
        }
        // Kept row bytes: 30 bytes -> 1 slab (vs 120 -> 2 slabs).
        assert_eq!(row_dir.len(), 1);
        assert_eq!(row_keep, 1);
        assert_eq!(row_dir[0].0.stored_rank, 0);
        assert_eq!(row_dir[0].0.replicas, vec![1, 2, 3]);

        // Verify compacted bytes and v4 PackedLayout validity across all 4 ranks.
        let mut buf = vec![0u8; 40];
        crate::memory::read_from_slabs(&page_addrs, SLAB_BYTES, page_dir[0].1, &mut buf);
        assert_eq!(buf, mla_pkt);
        let mut buf2 = vec![0u8; 36];
        crate::memory::read_from_slabs(&page_addrs, SLAB_BYTES, page_dir[2].1, &mut buf2);
        assert_eq!(buf2, gqa_b);
        let mut rbuf = vec![0u8; 30];
        crate::memory::read_from_slabs(&row_addrs, SLAB_BYTES, row_dir[0].1, &mut rbuf);
        assert_eq!(rbuf, row_pkt);

        let mut units: Vec<PackedUnit> = page_dir.into_iter().map(|(u, _)| u).collect();
        units.extend(row_dir.into_iter().map(|(u, _)| u));
        let rank_sizes = vec![
            RankSizes {
                planes: vec![ORIG],
                row_bytes: ORIG,
            };
            4
        ];
        PackedLayout::new(
            PackedOffer {
                first_page: 0,
                units,
            },
            &rank_sizes,
            0,
            3,
        )
        .unwrap();
    }

    #[test]
    fn direct_capture_rejects_invalid_reservations_before_writing() {
        let length_error = "direct slab capture has invalid stored length";
        for (size, stored, error) in [
            (0, 0, length_error),
            (2, 3, length_error),
            (3, 2, length_error),
            (5, 5, "direct slab capture exceeded allocated slab capacity"),
        ] {
            let mut slab = [0u8; 4];
            let capture = CaptureWindow::with_slabs(vec![slab.as_mut_ptr() as usize], vec![], 4);
            let bytes = &b"abcde"[..size];
            let mut unit = packet_unit(Kind::Page, 0, 0, bytes, 4096);
            unit.stored_length = stored;
            capture.push_slice(unit, bytes);
            capture.push_slice(packet_unit(Kind::Page, 0, 1, b"a", 4096), b"a");
            assert_eq!(capture.take_direct().unwrap().unwrap_err(), error);
            assert_eq!(slab, [0; 4]);
        }
    }

    #[test]
    fn direct_capture_preserves_the_dense_prefix_across_rank_interleaving() {
        const SLAB: usize = 64;
        let mut slabs = [[0u8; SLAB]; 3];
        let addrs = [2, 0, 1].map(|i| slabs[i].as_mut_ptr() as usize);
        let capture = CaptureWindow::with_slabs(addrs.to_vec(), Vec::new(), SLAB);
        // Rank 1 leads. The first three packets are all needed, but the first
        // duplicate straddles a slab boundary and leaves a hole smaller than page 2.
        let mut inputs = Vec::new();
        for (page, rank, len, seed) in [
            (0, 1, 25, 1),
            (1, 1, 13, 2),
            (0, 0, 19, 3),
            (1, 0, 13, 2),
            (2, 1, 28, 4),
            (2, 0, 27, 5),
            (3, 0, 15, 6),
            (3, 1, 15, 6),
        ] {
            let bytes: Vec<u8> = (0..len).map(|i| i + seed).collect();
            let unit = packet_unit(Kind::Page, page, rank, &bytes, 4096);
            capture.push_slice(unit.clone(), &bytes);
            inputs.push(CaptureSlot { unit, bytes });
        }
        let (dir, keep, _, _) = capture.take_direct().unwrap().unwrap();
        inputs.sort_by_key(|s| (s.unit.logical_index, s.unit.stored_rank));
        dedup_capture_slots(&mut inputs);
        assert_eq!(keep, 2);
        assert_eq!(dir.len(), inputs.len());
        for ((unit, offset), expected) in dir.iter().zip(inputs) {
            assert_eq!(unit, &expected.unit);
            let mut bytes = vec![0; expected.bytes.len()];
            crate::memory::read_from_slabs(&addrs[..keep], SLAB, *offset, &mut bytes);
            assert_eq!(bytes, expected.bytes);
        }
        // The logical rank order must not force relocation of any of the 57
        // live bytes preceding the first hole, even for the shared page.
        let relocated: usize = dir[..3]
            .iter()
            .zip([38, 0, 25])
            .filter(|((_, offset), original)| offset != original)
            .map(|((unit, _), _)| unit.stored_length as usize)
            .sum();
        assert_eq!(relocated, 0, "relocated bytes before the first hole");
    }

    #[test]
    fn dedup_capture_slots_merges_identical_ranks_and_validates_layout() {
        const ORIG: u64 = 4096;
        let payload = vec![0x55u8; 48];
        let mut slots: Vec<CaptureSlot> = (0..4u32)
            .map(|r| CaptureSlot {
                unit: packet_unit(Kind::Page, 0, r, &payload, ORIG),
                bytes: payload.clone(),
            })
            .collect();
        dedup_capture_slots(&mut slots);
        assert_eq!(slots.len(), 1);
        assert_eq!(slots[0].unit.stored_rank, 0);
        assert_eq!(slots[0].unit.replicas, vec![1, 2, 3]);
        let rank_sizes = vec![
            RankSizes {
                planes: vec![ORIG],
                row_bytes: ORIG,
            };
            4
        ];
        PackedLayout::new(
            PackedOffer {
                first_page: 0,
                units: vec![slots[0].unit.clone()],
            },
            &rank_sizes,
            0,
            1,
        )
        .unwrap();
    }
}
