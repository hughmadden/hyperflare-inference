/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Bounded, direct-I/O row gathering into the same buffers used by resident tables.

use super::{DiskConfig, GatherOutcome, Stats, cache::RowCache};
use crate::{Result, os::ThpAdvice, startup::Phase};
#[cfg(unix)]
use io_uring::{EnterFlags, IoUring, opcode, types};
use std::{
    fs::File,
    sync::{Arc, atomic::Ordering},
    time::{Duration, Instant},
};

#[cfg(unix)]
use std::os::fd::{AsRawFd, FromRawFd, RawFd};

#[cfg(test)]
use std::path::Path;

#[cfg(windows)]
mod windows;

const BLOCK: usize = 4096;
const MIN_READ_BLOCK: usize = 512;
const CHUNK: usize = 64 << 10;
const DEPTH: usize = 128;
#[cfg(not(test))]
const DEFAULT_DISK_DEPTH: usize = DEPTH;
// Unit tests execute concurrently in one process under a 64 MiB RLIMIT_MEMLOCK ceiling in CI;
// bound each test DiskReader's io_uring registered staging to 512 KiB without changing
// production queue depth.
#[cfg(test)]
const DEFAULT_DISK_DEPTH: usize = 8;
const LOAD_CHUNK: usize = 8 << 20;
pub(crate) const MAX_LOAD_READERS: usize = 16;
/// Upper bound on preallocated uncached coalesced disk gather scratch bytes per table.
const DISK_BATCH_SCRATCH_MAX_BYTES: usize = 8 << 20;
const PARALLEL_GATHER_MIN_ROWS: usize = 2048;
const MAX_GATHER_THREADS: usize = 36;
const PREFETCH_DISTANCE: usize = 8;
const LOOKUP_PREFETCH_DISTANCE: usize = 16;
const GATHER_BYTES_PER_THREAD: usize = 128 << 10;

/// Aggregate concurrency limiter shared across all Engram startup loader groups, tables, and
/// planes so concurrent direct-I/O worker threads and multi-segment bounce buffers stay bounded
/// at `<= max_active` (`MAX_LOAD_READERS`).
pub(crate) struct LoaderBudget {
    state: std::sync::Mutex<usize>,
    ready: std::sync::Condvar,
    max_active: usize,
    #[cfg(test)]
    peak_active: std::sync::atomic::AtomicUsize,
}

pub(crate) struct LoaderPermit<'a> {
    budget: &'a LoaderBudget,
}

impl LoaderBudget {
    pub(crate) fn new(max_active: usize) -> Self {
        Self {
            state: std::sync::Mutex::new(0),
            ready: std::sync::Condvar::new(),
            max_active: max_active.max(1),
            #[cfg(test)]
            peak_active: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    pub(crate) fn acquire(&self) -> LoaderPermit<'_> {
        let mut active = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        while *active >= self.max_active {
            active = self
                .ready
                .wait(active)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        *active += 1;
        #[cfg(test)]
        self.peak_active.fetch_max(*active, Ordering::Relaxed);
        LoaderPermit { budget: self }
    }

    #[cfg(test)]
    pub(crate) fn peak_active(&self) -> usize {
        self.peak_active.load(Ordering::Relaxed)
    }
}

impl Drop for LoaderPermit<'_> {
    fn drop(&mut self) {
        let mut active = self
            .budget
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *active = active.saturating_sub(1);
        self.budget.ready.notify_one();
    }
}

/// Default cap on CPU threads one RAM-resident gather fans out across.
pub fn default_gather_threads() -> usize {
    static THREADS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *THREADS.get_or_init(|| {
        std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
            .clamp(1, MAX_GATHER_THREADS)
    })
}

/// Returns `(active_lanes, reads_per_lane)` when a read batch exceeds one lane's queue depth.
/// Each worker owns `DEPTH / lanes` slots, so fanning out once `reads > lane_depth` preserves
/// full multi-worker queue depth for batches up to `DEPTH` reads.
fn lane_fanout(reads: usize, lanes: usize) -> Option<(usize, usize)> {
    if lanes <= 1 {
        return None;
    }
    let lane_depth = DEPTH / lanes;
    if reads <= lane_depth {
        return None;
    }
    let active_lanes = reads.div_ceil(lane_depth).min(lanes);
    Some((active_lanes, reads.div_ceil(active_lanes)))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PlaneSegment {
    pub file: usize,
    pub offset: u64,
    pub nbytes: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Plane {
    pub segments: Vec<PlaneSegment>,
    pub nbytes: usize,
    pub row_bytes: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Planes {
    pub weights: Plane,
    pub scales: Option<Plane>,
}

impl Planes {
    #[cfg(test)]
    pub(crate) fn single(weights: Plane) -> Self {
        Self {
            weights,
            scales: None,
        }
    }

    #[cfg(test)]
    pub(crate) fn two(weights: Plane, scales: Plane) -> Self {
        Self {
            weights,
            scales: Some(scales),
        }
    }

    pub(crate) fn row_bytes(&self) -> usize {
        self.weights.row_bytes + self.scales.as_ref().map_or(0, |plane| plane.row_bytes)
    }

    pub(crate) fn scale_row_bytes(&self) -> usize {
        self.scales.as_ref().map_or(0, |plane| plane.row_bytes)
    }

    pub(crate) fn total_nbytes(&self) -> u128 {
        self.weights.nbytes as u128 + self.scales.as_ref().map_or(0, |plane| plane.nbytes as u128)
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = &Plane> {
        std::iter::once(&self.weights).chain(self.scales.as_ref())
    }

    pub(crate) fn iter_mut(&mut self) -> impl Iterator<Item = &mut Plane> {
        std::iter::once(&mut self.weights).chain(self.scales.as_mut())
    }
}

fn active_disk_file_indices(planes: &Planes, resident_scales: bool) -> Vec<usize> {
    let mut indices = Vec::new();
    for seg in &planes.weights.segments {
        indices.push(seg.file);
    }
    if !resident_scales
        && let Some(scales) = &planes.scales
    {
        for seg in &scales.segments {
            indices.push(seg.file);
        }
    }
    indices.sort_unstable();
    indices.dedup();
    indices
}

impl Plane {
    pub(crate) fn single(file: usize, offset: u64, nbytes: usize, row_bytes: usize) -> Self {
        Self {
            segments: vec![PlaneSegment {
                file,
                offset,
                nbytes,
            }],
            nbytes,
            row_bytes,
        }
    }

    pub(crate) fn from_segments(segments: Vec<PlaneSegment>, row_bytes: usize) -> Result<Self> {
        if segments.is_empty() || row_bytes == 0 {
            return Err("embedding plane requires at least one non-empty row segment".into());
        }
        let mut nbytes = 0usize;
        for seg in &segments {
            if seg.nbytes == 0 || seg.nbytes % row_bytes != 0 {
                return Err("embedding plane segment length must be a positive multiple of row width".into());
            }
            nbytes = nbytes
                .checked_add(seg.nbytes)
                .ok_or("embedding plane exceeds host range")?;
        }
        Ok(Self {
            segments,
            nbytes,
            row_bytes,
        })
    }

    pub(crate) fn resident_skip(&self) -> usize {
        if let [seg] = self.segments.as_slice() {
            (seg.offset % BLOCK as u64) as usize
        } else {
            0
        }
    }

    pub(crate) fn locate_row(&self, id: u64) -> Option<(usize, u64)> {
        let mut byte_offset = id.checked_mul(self.row_bytes as u64)?;
        if let [seg] = self.segments.as_slice() {
            if byte_offset.checked_add(self.row_bytes as u64)? > seg.nbytes as u64 {
                return None;
            }
            return Some((seg.file, seg.offset.checked_add(byte_offset)?));
        }
        for seg in &self.segments {
            if byte_offset < seg.nbytes as u64 {
                if byte_offset.checked_add(self.row_bytes as u64)? > seg.nbytes as u64 {
                    return None;
                }
                return Some((seg.file, seg.offset.checked_add(byte_offset)?));
            }
            byte_offset -= seg.nbytes as u64;
        }
        None
    }

    pub(crate) fn resident_bytes(&self) -> Result<usize> {
        self.resident_skip()
            .checked_add(self.nbytes)
            .and_then(|n| n.checked_add(BLOCK - 1))
            .map(|n| (n / BLOCK * BLOCK).max(BLOCK))
            .ok_or_else(|| "resident embedding allocation exceeds host range".into())
    }
}

#[derive(Clone, Copy)]
struct Fragment {
    file: usize,
    source: u64,
    destination: usize,
    nbytes: usize,
}

struct Read {
    file: usize,
    offset: u64,
    nbytes: usize,
    required: usize,
    fragments: std::ops::Range<usize>,
}

struct Aligned(usize, usize);
impl Aligned {
    fn new(nbytes: usize) -> Result<Self> {
        Ok(Self(
            crate::os::allocate_aligned(nbytes).map_err(|e| format!("Engram allocation: {e}"))?,
            nbytes,
        ))
    }
    fn at(&self, slot: usize) -> *mut u8 {
        (self.0 + slot * CHUNK) as *mut u8
    }
}

#[cfg(test)]
pub(super) fn open_file(path: &Path) -> Result<File> {
    crate::os::direct_file(path, false).map_err(|e| format!("open Engram core: {e}").into())
}

pub(crate) struct Resident {
    #[cfg(unix)]
    storage: ResidentMapping,
    #[cfg(windows)]
    storage: Aligned,
    /// The sealed memfd backing a shareable resident plane (`None` for process-private tables).
    #[cfg(unix)]
    file: Option<File>,
    skip: usize,
    nbytes: usize,
    // Release the table mapping and file before withdrawing its publication.
    #[cfg(target_os = "linux")]
    publication: Option<super::shared_resident::Publication>,
}

#[cfg(unix)]
struct ResidentMapping {
    address: usize,
    nbytes: usize,
    #[cfg(target_os = "linux")]
    hugetlb: bool,
}

#[cfg(unix)]
impl ResidentMapping {
    fn is_hugetlb(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            self.hugetlb
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }

    #[cfg(target_os = "linux")]
    fn open_readonly_view(file: &File) -> std::io::Result<File> {
        File::open(format!("/proc/self/fd/{}", file.as_raw_fd()))
    }

    fn map_fd(fd: std::os::fd::RawFd, nbytes: usize, protection: i32) -> std::io::Result<usize> {
        let address = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                nbytes,
                protection,
                libc::MAP_SHARED,
                fd,
                0,
            )
        };
        if address == libc::MAP_FAILED {
            Err(std::io::Error::last_os_error())
        } else {
            Ok(address as usize)
        }
    }

    fn new(file: &File, nbytes: usize, writable: bool, thp: ThpAdvice) -> Result<Self> {
        let protection = libc::PROT_READ | if writable { libc::PROT_WRITE } else { 0 };
        // Linux kernels prior to 6.7 refuse `MAP_SHARED | PROT_READ` on a write-sealed
        // memfd through an `O_RDWR` descriptor because the VMA retains `VM_MAYWRITE`.
        // Reopening `/proc/self/fd/<fd>` read-only yields a file description without
        // write permission so the mapping succeeds on every kernel while referencing
        // the same sealed backing pages.
        #[cfg(target_os = "linux")]
        let (readonly_view, reopen_error) = if !writable {
            match Self::open_readonly_view(file) {
                Ok(ro) => (Some(ro), None),
                Err(error) => (None, Some(error)),
            }
        } else {
            (None, None)
        };
        #[cfg(target_os = "linux")]
        let map_fd = readonly_view
            .as_ref()
            .map_or(file.as_raw_fd(), |ro| ro.as_raw_fd());
        #[cfg(not(target_os = "linux"))]
        let map_fd = file.as_raw_fd();

        let address = Self::map_fd(map_fd, nbytes, protection).map_err(|error| {
            #[cfg(target_os = "linux")]
            if !writable && error.raw_os_error() == Some(libc::EPERM) {
                return match &reopen_error {
                    Some(reopen) => format!(
                        "map resident embedding table: {error} (/proc/self/fd reopen failed: {reopen}; kernels older than 6.7 require a read-only fd to map a write-sealed memfd)"
                    ),
                    None => format!(
                        "map resident embedding table: {error} (kernels older than 6.7 require /proc/self/fd to map a write-sealed memfd read-only)"
                    ),
                };
            }
            format!("map resident embedding table: {error}")
        })?;
        let mapping = Self {
            address,
            nbytes,
            #[cfg(target_os = "linux")]
            hugetlb: false,
        };
        // The advice has to reach the read-only remap too: `MADV_POPULATE_READ`
        // below builds that remap's page tables, and without the hint here the
        // population is served by 4 KiB PTEs and the 2 MiB pages are never used.
        mapping.apply_thp_advice(thp)?;
        // The sealed read-only remap has its own page tables, even after loading
        // populated the backing RAM. Prepare them before row delivery starts.
        if !writable
            && unsafe {
                libc::madvise(
                    address as *mut libc::c_void,
                    nbytes,
                    libc::MADV_POPULATE_READ,
                )
            } != 0
        {
            let error = std::io::Error::last_os_error();
            return Err(format!("populate resident embedding page tables: {error}").into());
        }
        Ok(mapping)
    }

    /// Process-private anonymous memory of `nbytes`, applying explicit 2 MiB `MAP_HUGETLB`
    /// backing when opted in via `FLARE_HOST_HUGETLB=1` and supported by the host driver, or
    /// otherwise falling back to standard anonymous memory with the requested `thp` advice.
    #[cfg(test)]
    fn anonymous(nbytes: usize, thp: ThpAdvice) -> Result<Self> {
        Self::anonymous_with_hugetlb(nbytes, thp, crate::os::host_hugetlb_enabled())
    }

    fn anonymous_with_hugetlb(nbytes: usize, thp: ThpAdvice, use_hugetlb: bool) -> Result<Self> {
        if nbytes == 0 {
            return Err("map private embedding table: mapping length must be non-zero".into());
        }
        #[cfg(target_os = "linux")]
        if use_hugetlb
            && let Some((address, rounded)) = crate::os::try_map_hugetlb_2mb(nbytes)
        {
            return Ok(Self {
                address,
                nbytes: rounded,
                hugetlb: true,
            });
        }
        #[cfg(not(target_os = "linux"))]
        let _ = use_hugetlb;
        let nbytes = nbytes
            .checked_next_multiple_of(crate::os::page_size())
            .ok_or("map private embedding table: size overflows host range")?;
        let address = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                nbytes,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if address == libc::MAP_FAILED {
            return Err(format!(
                "map private embedding table: {}",
                std::io::Error::last_os_error()
            )
            .into());
        }
        let mapping = Self {
            address: address as usize,
            nbytes,
            #[cfg(target_os = "linux")]
            hugetlb: false,
        };
        mapping.apply_thp_advice(thp)?;
        Ok(mapping)
    }

    fn apply_thp_advice(&self, thp: ThpAdvice) -> Result<()> {
        #[cfg(target_os = "linux")]
        {
            let advice = match thp {
                ThpAdvice::Default => None,
                ThpAdvice::Huge => Some(libc::MADV_HUGEPAGE),
                ThpAdvice::NoHuge => Some(libc::MADV_NOHUGEPAGE),
            };
            if let Some(advice) = advice
                && unsafe { libc::madvise(self.address as *mut libc::c_void, self.nbytes, advice) }
                    != 0
            {
                let error = std::io::Error::last_os_error();
                if !matches!(error.raw_os_error(), Some(libc::EINVAL) | Some(libc::EPERM)) {
                    return Err(format!(
                        "apply transparent hugepage advice for embedding table: {error}"
                    )
                    .into());
                }
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = thp;
        Ok(())
    }

    fn make_read_only(&self) -> Result<()> {
        if unsafe {
            libc::mprotect(
                self.address as *mut libc::c_void,
                self.nbytes,
                libc::PROT_READ,
            )
        } != 0
        {
            return Err(format!(
                "make resident embedding table read-only: {}",
                std::io::Error::last_os_error()
            )
            .into());
        }
        Ok(())
    }
}

#[cfg(unix)]
impl Drop for ResidentMapping {
    fn drop(&mut self) {
        unsafe { crate::os::unmap_host(self.address, self.nbytes) };
    }
}

#[cfg(unix)]
const RESIDENT_SEALS: i32 =
    libc::F_SEAL_WRITE | libc::F_SEAL_GROW | libc::F_SEAL_SHRINK | libc::F_SEAL_SEAL;

// F_SEAL_FUTURE_WRITE requires Linux 5.1+. The read-only resident mapping also
// uses MADV_POPULATE_READ (Linux 5.14), so this does not raise the existing
// minimum kernel dependency.
#[cfg(target_os = "linux")]
const RESIDENT_FUTURE_SEALS: i32 =
    libc::F_SEAL_FUTURE_WRITE | libc::F_SEAL_GROW | libc::F_SEAL_SHRINK | libc::F_SEAL_SEAL;

#[cfg(unix)]
fn seal_resident_seals(file: &File, seals: i32) -> Result<()> {
    // Kernel-held page references can still make the write seal temporarily busy.
    // Publish only after every required seal succeeds; persistent busy state fails.
    for attempt in 0..4 {
        if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_ADD_SEALS, seals) } == 0 {
            return Ok(());
        }
        let error = std::io::Error::last_os_error();
        if error.raw_os_error() != Some(libc::EBUSY) || attempt == 3 {
            return Err(format!("seal resident embedding table: {error}").into());
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    unreachable!()
}

#[cfg(all(unix, any(test, not(target_os = "linux"))))]
fn seal_resident(file: &File) -> Result<()> {
    seal_resident_seals(file, RESIDENT_SEALS)
}

#[cfg(unix)]
fn has_resident_seals(seals: i32) -> bool {
    if seals & RESIDENT_SEALS == RESIDENT_SEALS {
        return true;
    }
    #[cfg(target_os = "linux")]
    {
        seals & RESIDENT_FUTURE_SEALS == RESIDENT_FUTURE_SEALS
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

#[cfg(unix)]
fn has_strict_resident_seals(seals: i32) -> bool {
    seals & RESIDENT_SEALS == RESIDENT_SEALS
}

/// The one text every Engram loader uses for a cancellation propagated
/// between workers. Producers and `is_load_cancelled` share this constant so
/// rewording the message can never silently degrade the originating-error
/// guarantee that `preferred_load_error` relies on.
pub(crate) const LOAD_CANCELLED: &str = "resident Engram load cancelled";

fn is_load_cancelled(error: &crate::Error) -> bool {
    error.to_string().contains(LOAD_CANCELLED)
}

/// Record the most informative load failure: keep the first error, but let a
/// real failure replace a propagated cancellation regardless of arrival order.
pub(crate) fn preferred_load_error(
    current: &mut Option<crate::Error>,
    candidate: crate::Error,
) {
    if current.as_ref().is_none_or(|existing| {
        is_load_cancelled(existing) && !is_load_cancelled(&candidate)
    }) {
        *current = Some(candidate);
    }
}

/// The write-seal strength a descriptor receiver requires from a shared plane.
#[cfg(unix)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum SealPolicy {
    /// Strict `F_SEAL_WRITE`. Receivers in independent processes must never
    /// obtain a writable alias of the memory backing their immutable slice;
    /// `F_SEAL_FUTURE_WRITE` would leave pre-existing writable aliases live.
    StrictWriteSealed,
    /// `F_SEAL_WRITE` or `F_SEAL_FUTURE_WRITE`. In-process receivers share
    /// planes whose writable mappings were already unmapped before sealing.
    ResidentSealed,
}

impl Resident {
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn load_plane_cancel(
        files: &[Arc<File>],
        plane: &Plane,
        thp: ThpAdvice,
        readers: usize,
        budget: Option<&LoaderBudget>,
        progress_phase: Option<&Phase>,
        progress_bytes: Option<&std::sync::atomic::AtomicU64>,
        cancel: Option<&std::sync::atomic::AtomicBool>,
        #[cfg(target_os = "linux")] sharing: Option<&super::SharedResident>,
    ) -> Result<Self> {
        Self::load_plane_cancel_on_node(
            files,
            plane,
            thp,
            readers,
            budget,
            progress_phase,
            progress_bytes,
            cancel,
            #[cfg(target_os = "linux")]
            sharing,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn load_plane_cancel_on_node(
        files: &[Arc<File>],
        plane: &Plane,
        thp: ThpAdvice,
        readers: usize,
        budget: Option<&LoaderBudget>,
        progress_phase: Option<&Phase>,
        progress_bytes: Option<&std::sync::atomic::AtomicU64>,
        cancel: Option<&std::sync::atomic::AtomicBool>,
        #[cfg(target_os = "linux")] sharing: Option<&super::SharedResident>,
        numa_node: Option<u32>,
    ) -> Result<Self> {
        let readers = readers.clamp(1, MAX_LOAD_READERS);
        let fill = |address: usize, extent: usize, required: usize| -> Result<()> {
            if let [seg] = plane.segments.as_slice() {
                Self::read_single_segment(
                    &files[seg.file],
                    seg.offset,
                    address,
                    extent,
                    required,
                    readers,
                    budget,
                    progress_phase,
                    progress_bytes,
                    cancel,
                    numa_node,
                )
            } else {
                Self::read_multi_segment(
                    files,
                    plane,
                    address,
                    readers,
                    budget,
                    progress_phase,
                    progress_bytes,
                    cancel,
                    numa_node,
                )
            }
        };
        #[cfg(target_os = "linux")]
        if let Some(sharing) = sharing {
            return Self::load_shared(
                files, plane, thp, progress_phase, progress_bytes, cancel, sharing, fill,
            );
        }
        Self::initialize_private_on_node(plane, thp, numa_node, fill)
    }

    #[allow(clippy::too_many_arguments)]
    fn read_multi_segment(
        files: &[Arc<File>],
        plane: &Plane,
        address: usize,
        readers: usize,
        budget: Option<&LoaderBudget>,
        progress_phase: Option<&Phase>,
        progress_bytes: Option<&std::sync::atomic::AtomicU64>,
        cancel: Option<&std::sync::atomic::AtomicBool>,
        numa_node: Option<u32>,
    ) -> Result<()> {
        let readers = readers.clamp(1, MAX_LOAD_READERS);
        let mut destination = 0usize;
        for seg in &plane.segments {
            let end = destination
                .checked_add(seg.nbytes)
                .filter(|end| *end <= plane.nbytes)
                .ok_or("embedding plane segments exceed plane length")?;
            let file = &files[seg.file];
            let seg_offset = seg.offset;
            let seg_nbytes = seg.nbytes;
            let seg_dst = address + destination;
            let worker_count = readers.min(seg_nbytes.div_ceil(LOAD_CHUNK)).max(1);
            let run_worker = |reader: usize| -> Result<()> {
                let _permit = budget.map(LoaderBudget::acquire);
                if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                    return Err(LOAD_CANCELLED.into());
                }
                // Direct I/O requires BLOCK-aligned buffers, offsets, and read lengths.
                let bounce = Aligned::new(LOAD_CHUNK + 2 * BLOCK)?;
                for begin in
                    (reader * LOAD_CHUNK..seg_nbytes).step_by(worker_count * LOAD_CHUNK)
                {
                    if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                        return Err(LOAD_CANCELLED.into());
                    }
                    let needed = LOAD_CHUNK.min(seg_nbytes - begin);
                    let raw_start = seg_offset
                        .checked_add(begin as u64)
                        .ok_or("resident Engram file offset exceeds range")?;
                    let lead = (raw_start % BLOCK as u64) as usize;
                    let aligned_start = raw_start - lead as u64;
                    let aligned_len = (lead + needed).div_ceil(BLOCK) * BLOCK;
                    // SAFETY: `bounce` is BLOCK-aligned with length >= LOAD_CHUNK + 2 * BLOCK >= aligned_len.
                    let count = unsafe {
                        crate::os::read_at_raw(
                            file,
                            bounce.0 as *mut u8,
                            aligned_len,
                            aligned_start,
                        )
                    }
                    .map_err(|e| {
                        format!("resident Engram read at {aligned_start}: {e}")
                    })?;
                    let required_bytes = lead + needed;
                    if count < required_bytes {
                        return Err(format!(
                            "resident Engram read at {aligned_start} returned {count}, requires {required_bytes} bytes"
                        )
                        .into());
                    }
                    // SAFETY: Each worker writes a disjoint `[seg_dst + begin .. + needed]` range.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            (bounce.0 + lead) as *const u8,
                            (seg_dst + begin) as *mut u8,
                            needed,
                        );
                    }
                    if let Some(phase) = progress_phase {
                        phase.advance_bytes(needed as u64);
                    }
                    if let Some(bytes) = progress_bytes {
                        bytes.fetch_add(needed as u64, Ordering::Relaxed);
                    }
                }
                Ok(())
            };
            if worker_count == 1 {
                run_worker(0)?;
            } else {
                std::thread::scope(|scope| -> Result<()> {
                    let mut workers = Vec::with_capacity(worker_count);
                    for reader in 0..worker_count {
                        workers.push(
                            std::thread::Builder::new()
                                .name(format!("flare-table-loader-{reader}"))
                                .spawn_scoped(scope, move || {
                                    crate::numa::pin_current_thread(
                                        numa_node,
                                        "flare-table-loader",
                                    );
                                    // Store cancellation the moment a worker fails or
                                    // panics so neither the sibling workers nor the
                                    // other plane wait for an in-order join to learn
                                    // about it.
                                    let result = std::panic::catch_unwind(
                                        std::panic::AssertUnwindSafe(|| run_worker(reader)),
                                    )
                                    .unwrap_or_else(|_| {
                                        if let Some(flag) = cancel {
                                            flag.store(true, Ordering::Release);
                                        }
                                        Err("resident Engram loader panicked".into())
                                    });
                                    if result.is_err() {
                                        if let Some(flag) = cancel {
                                            flag.store(true, Ordering::Release);
                                        }
                                    }
                                    result
                                })
                                .map_err(|e| {
                                    // A spawn failure must cancel the workers already
                                    // started before the scope joins them.
                                    if let Some(flag) = cancel {
                                        flag.store(true, Ordering::Release);
                                    }
                                    format!("start resident Engram loader: {e}")
                                })?,
                        );
                    }
                    let mut first_err: Option<crate::Error> = None;
                    for worker in workers {
                        match worker.join() {
                            Ok(Ok(())) => {}
                            Ok(Err(err)) => {
                                if let Some(c) = cancel {
                                    c.store(true, Ordering::Release);
                                }
                                preferred_load_error(&mut first_err, err);
                            }
                            Err(_) => {
                                if let Some(c) = cancel {
                                    c.store(true, Ordering::Release);
                                }
                                preferred_load_error(
                                    &mut first_err,
                                    "resident Engram loader panicked".into(),
                                );
                            }
                        }
                    }
                    if let Some(err) = first_err {
                        return Err(err);
                    }
                    Ok(())
                })?;
            }
            destination = end;
        }
        if destination != plane.nbytes {
            return Err("embedding plane segments do not fill their plane".into());
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn load(file: &File, plane: &Plane) -> Result<Self> {
        let [seg] = plane.segments.as_slice() else {
            return Err("single-file resident load requires a single-segment plane".into());
        };
        Self::initialize(plane, ThpAdvice::Default, |address, extent, required| {
            Self::read_single_segment(
                file,
                seg.offset,
                address,
                extent,
                required,
                MAX_LOAD_READERS,
                None,
                None,
                None,
                None,
                None,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn read_single_segment(
        file: &File,
        seg_offset: u64,
        address: usize,
        extent: usize,
        required: usize,
        readers: usize,
        budget: Option<&LoaderBudget>,
        progress_phase: Option<&Phase>,
        progress_bytes: Option<&std::sync::atomic::AtomicU64>,
        cancel: Option<&std::sync::atomic::AtomicBool>,
        numa_node: Option<u32>,
    ) -> Result<()> {
        let skip = (seg_offset % BLOCK as u64) as usize;
        let offset = seg_offset - skip as u64;
        let worker_count = readers
            .clamp(1, MAX_LOAD_READERS)
            .min(extent.div_ceil(LOAD_CHUNK))
            .max(1);
        let run_worker = |reader: usize| -> Result<()> {
            let _permit = budget.map(LoaderBudget::acquire);
            for begin in (reader * LOAD_CHUNK..extent).step_by(worker_count * LOAD_CHUNK) {
                if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                    return Err(LOAD_CANCELLED.into());
                }
                let nbytes = LOAD_CHUNK.min(extent - begin);
                let source = offset
                    .checked_add(begin as u64)
                    .ok_or("resident Engram file offset exceeds range")?;
                // SAFETY: Each reader initializes a disjoint aligned allocation range.
                let count = unsafe {
                    crate::os::read_at_raw(file, (address + begin) as *mut u8, nbytes, source)
                }
                .map_err(|e| format!("resident Engram read at {source}: {e}"))?;
                let needed = nbytes.min(required - begin);
                if count < needed {
                    return Err(format!(
                        "resident Engram read at {source} returned {count}, requires {needed} bytes"
                    )
                    .into());
                }
                if let Some(phase) = progress_phase {
                    phase.advance_bytes(nbytes as u64);
                }
                if let Some(bytes) = progress_bytes {
                    bytes.fetch_add(nbytes as u64, Ordering::Relaxed);
                }
            }
            Ok(())
        };
        if worker_count == 1 {
            return run_worker(0);
        }
        std::thread::scope(|scope| -> Result<()> {
            let mut workers = Vec::with_capacity(worker_count);
            for reader in 0..worker_count {
                workers.push(
                    std::thread::Builder::new()
                        .name(format!("flare-table-loader-{reader}"))
                        .spawn_scoped(scope, move || {
                            crate::numa::pin_current_thread(numa_node, "flare-table-loader");
                            // Store cancellation the moment a worker fails or panics
                            // so neither the sibling workers nor the other plane wait
                            // for an in-order join to learn about it.
                            let result = std::panic::catch_unwind(
                                std::panic::AssertUnwindSafe(|| run_worker(reader)),
                            )
                            .unwrap_or_else(|_| {
                                if let Some(flag) = cancel {
                                    flag.store(true, Ordering::Release);
                                }
                                Err("resident Engram loader panicked".into())
                            });
                            if result.is_err() {
                                if let Some(flag) = cancel {
                                    flag.store(true, Ordering::Release);
                                }
                            }
                            result
                        })
                        .map_err(|e| {
                            // A spawn failure must cancel the workers already
                            // started before the scope joins them.
                            if let Some(flag) = cancel {
                                flag.store(true, Ordering::Release);
                            }
                            format!("start resident Engram loader: {e}")
                        })?,
                );
            }
            let mut first_err: Option<crate::Error> = None;
            for worker in workers {
                match worker.join() {
                    Ok(Ok(())) => {}
                    Ok(Err(err)) => {
                        if let Some(c) = cancel {
                            c.store(true, Ordering::Release);
                        }
                        preferred_load_error(&mut first_err, err);
                    }
                    Err(_) => {
                        if let Some(c) = cancel {
                            c.store(true, Ordering::Release);
                        }
                        preferred_load_error(
                            &mut first_err,
                            "resident Engram loader panicked".into(),
                        );
                    }
                }
            }
            if let Some(err) = first_err {
                return Err(err);
            }
            Ok(())
        })
    }

    #[cfg(unix)]
    pub(super) fn load_segments(plane: &Plane, segments: &[(File, u64, usize)]) -> Result<Self> {
        if plane.resident_skip() != 0 {
            return Err("assembled embedding planes must start at offset zero".into());
        }
        Self::initialize(plane, ThpAdvice::Default, |address, _, _| {
            let mut destination = 0usize;
            for (file, offset, nbytes) in segments {
                let end = destination
                    .checked_add(*nbytes)
                    .filter(|end| *end <= plane.nbytes)
                    .ok_or("embedding source segments exceed their plane")?;
                let mut copied = 0;
                while copied < *nbytes {
                    let count = (*nbytes - copied).min(LOAD_CHUNK);
                    // SAFETY: Source segments initialize consecutive, disjoint ranges
                    // inside the resident allocation before it becomes immutable.
                    let read = unsafe {
                        crate::os::read_at_raw(
                            file,
                            (address + destination + copied) as *mut u8,
                            count,
                            offset + copied as u64,
                        )
                    }
                    .map_err(|error| format!("read embedding source segment: {error}"))?;
                    if read == 0 {
                        return Err(
                            "embedding source segment ended before its declared size".into()
                        );
                    }
                    copied += read;
                }
                destination = end;
            }
            if destination != plane.nbytes {
                return Err("embedding source segments do not fill their plane".into());
            }
            Ok(())
        })
    }

    /// Create the exclusive memfd backing for a resident plane.
    #[cfg(unix)]
    fn create_backing(extent: usize) -> Result<File> {
        let descriptor = unsafe {
            libc::memfd_create(
                c"flare-embedding-table".as_ptr(),
                libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
            )
        };
        if descriptor < 0 {
            return Err(format!(
                "create resident embedding table: {}",
                std::io::Error::last_os_error()
            )
            .into());
        }
        // The descriptor is newly created and owned exclusively until published.
        let backing = unsafe { File::from_raw_fd(descriptor) };
        backing
            .set_len(extent as u64)
            .map_err(|e| format!("size resident embedding table: {e}"))?;
        Ok(backing)
    }

    /// Fill, unmap and strictly seal a shared plane's memfd under the caller's
    /// population lock, returning the sealed descriptor before any read-only
    /// mapping. Publication and the publisher's own page-table populate happen
    /// in the caller after the lock is released, mirroring the attach path.
    #[cfg(target_os = "linux")]
    fn seal_shared_plane(
        plane: &Plane,
        thp: ThpAdvice,
        cancel: Option<&std::sync::atomic::AtomicBool>,
        fill: impl FnOnce(usize, usize, usize) -> Result<()>,
    ) -> Result<File> {
        let skip = plane.resident_skip();
        let required = skip
            .checked_add(plane.nbytes)
            .ok_or("resident Engram plane exceeds host range")?;
        let extent = plane.resident_bytes()?;
        let backing = Self::create_backing(extent)?;
        let storage = ResidentMapping::new(&backing, extent, true, thp)?;
        fill(storage.address, extent, required)?;
        // F_SEAL_WRITE excludes writable aliases in every process. Unmap
        // before sealing; the sealed read-only remap below rebuilds the
        // publisher's own page tables once the population lock is released.
        drop(storage);
        seal_resident_seals(&backing, RESIDENT_SEALS)?;
        if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            return Err(LOAD_CANCELLED.into());
        }
        Ok(backing)
    }

    fn initialize(
        plane: &Plane,
        thp: ThpAdvice,
        fill: impl FnOnce(usize, usize, usize) -> Result<()>,
    ) -> Result<Self> {
        Self::initialize_with_backing(plane, thp, false, fill)
    }

    /// Initialize a process-private resident plane backed by anonymous memory honoring `thp`
    /// and preferring `numa_node` when not backed by interleaved explicit 2 MiB HugeTLB pages.
    fn initialize_private_on_node(
        plane: &Plane,
        thp: ThpAdvice,
        numa_node: Option<u32>,
        fill: impl FnOnce(usize, usize, usize) -> Result<()>,
    ) -> Result<Self> {
        Self::initialize_with_backing_and_hugetlb_on_node(
            plane,
            thp,
            true,
            crate::os::host_hugetlb_enabled(),
            numa_node,
            fill,
        )
    }

    fn initialize_with_backing(
        plane: &Plane,
        thp: ThpAdvice,
        private: bool,
        fill: impl FnOnce(usize, usize, usize) -> Result<()>,
    ) -> Result<Self> {
        Self::initialize_with_backing_and_hugetlb_on_node(
            plane,
            thp,
            private,
            crate::os::host_hugetlb_enabled(),
            None,
            fill,
        )
    }

    #[cfg(test)]
    fn initialize_with_backing_and_hugetlb(
        plane: &Plane,
        thp: ThpAdvice,
        private: bool,
        use_hugetlb: bool,
        fill: impl FnOnce(usize, usize, usize) -> Result<()>,
    ) -> Result<Self> {
        Self::initialize_with_backing_and_hugetlb_on_node(
            plane,
            thp,
            private,
            use_hugetlb,
            None,
            fill,
        )
    }

    fn initialize_with_backing_and_hugetlb_on_node(
        plane: &Plane,
        thp: ThpAdvice,
        private: bool,
        use_hugetlb: bool,
        numa_node: Option<u32>,
        fill: impl FnOnce(usize, usize, usize) -> Result<()>,
    ) -> Result<Self> {
        #[cfg(windows)]
        let _ = (thp, private, use_hugetlb, numa_node);
        let skip = plane.resident_skip();
        let required = skip
            .checked_add(plane.nbytes)
            .ok_or("resident Engram plane exceeds host range")?;
        let extent = plane.resident_bytes()?;
        #[cfg(unix)]
        let (storage, backing) = if private {
            (ResidentMapping::anonymous_with_hugetlb(extent, thp, use_hugetlb)?, None)
        } else {
            let backing = Self::create_backing(extent)?;
            let storage = ResidentMapping::new(&backing, extent, true, thp)?;
            (storage, Some(backing))
        };
        #[cfg(unix)]
        let address = storage.address;
        // Preserve `MPOL_INTERLEAVE` on explicit 2 MiB HugeTLB mappings created by
        // `try_map_hugetlb_2mb`; bind standard anonymous/memfd mappings to `numa_node`.
        #[cfg(unix)]
        if !storage.is_hugetlb() {
            crate::numa::bind_memory_preferred(address, extent, numa_node);
        }
        #[cfg(windows)]
        let storage = Aligned::new(extent)?;
        #[cfg(windows)]
        let address = storage.0;
        fill(address, extent, required)?;
        #[cfg(unix)]
        match backing {
            None => {
                // Keep explicit 2 MiB MAP_HUGETLB VMAs writable: NVIDIA cuMemHostRegister_v2
                // pins user pages with FOLL_WRITE and fails on read-only VMAs.
                if !storage.is_hugetlb() {
                    storage.make_read_only()?;
                }
                Ok(Self {
                    #[cfg(target_os = "linux")]
                    publication: None,
                    storage,
                    file: None,
                    skip,
                    nbytes: plane.nbytes,
                })
            }
            Some(backing) => {
                #[cfg(target_os = "linux")]
                {
                    // Keep the populated mapping and make it read-only before sealing.
                    // Remapping a sealed file would discard every populated page table,
                    // requiring a second full populate pass over the resident tables.
                    storage.make_read_only()?;
                    seal_resident_seals(&backing, RESIDENT_FUTURE_SEALS)?;
                    Ok(Self {
                        publication: None,
                        storage,
                        file: Some(backing),
                        skip,
                        nbytes: plane.nbytes,
                    })
                }
                #[cfg(not(target_os = "linux"))]
                {
                    drop(storage);
                    seal_resident(&backing)?;
                    Self::from_shared(backing, plane)
                }
            }
        }
        #[cfg(windows)]
        {
            Ok(Self {
                storage,
                skip,
                nbytes: plane.nbytes,
            })
        }
    }

    #[cfg(unix)]
    pub(super) fn from_shared(file: File, plane: &Plane) -> Result<Self> {
        Self::map_resident_descriptor(
            file,
            plane,
            ThpAdvice::Default,
            SealPolicy::ResidentSealed,
        )
    }

    /// Verify a received descriptor's seal policy and extent without mapping
    /// it. Callers that release the population lock before mapping run this
    /// first: the kernel-held seals keep the attached bytes immutable for the
    /// remaining lifetime of the descriptor, so the check stays valid outside
    /// the lock.
    #[cfg(unix)]
    fn verify_resident_descriptor(
        file: &File,
        plane: &Plane,
        policy: SealPolicy,
    ) -> Result<usize> {
        // SAFETY: File owns the live descriptor and F_GET_SEALS takes no third argument.
        let seals = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GET_SEALS) };
        let sealed = match policy {
            SealPolicy::StrictWriteSealed => has_strict_resident_seals(seals),
            SealPolicy::ResidentSealed => has_resident_seals(seals),
        };
        if seals < 0 || !sealed {
            return Err("resident embedding table must have immutable size and contents".into());
        }
        let extent = plane.resident_bytes()?;
        if file
            .metadata()
            .map_err(|e| format!("inspect resident embedding table: {e}"))?
            .len()
            != extent as u64
        {
            return Err("shared resident embedding table extent differs from its plane".into());
        }
        Ok(extent)
    }

    #[cfg(unix)]
    fn map_resident_descriptor(
        file: File,
        plane: &Plane,
        thp: ThpAdvice,
        policy: SealPolicy,
    ) -> Result<Self> {
        let extent = Self::verify_resident_descriptor(&file, plane, policy)?;
        let skip = plane.resident_skip();
        Ok(Self {
            #[cfg(target_os = "linux")]
            publication: None,
            storage: ResidentMapping::new(&file, extent, false, thp)?,
            file: Some(file),
            skip,
            nbytes: plane.nbytes,
        })
    }

    #[cfg(target_os = "linux")]
    #[allow(clippy::too_many_arguments)]
    fn load_shared(
        files: &[Arc<File>],
        plane: &Plane,
        thp: ThpAdvice,
        progress_phase: Option<&Phase>,
        progress_bytes: Option<&std::sync::atomic::AtomicU64>,
        cancel: Option<&std::sync::atomic::AtomicBool>,
        sharing: &super::SharedResident,
        fill: impl FnOnce(usize, usize, usize) -> Result<()>,
    ) -> Result<Self> {
        let directory = sharing
            .plane(files, plane, cancel)
            .map_err(|error| format!("lock shared embedding plane: {error}"))?;
        let shared = directory
            .discover(cancel)
            .map_err(|error| format!("find shared embedding plane: {error}"))?;
        // Any live mapping can serve the descriptor to a later replica.
        let resident = if let Some(file) = shared {
            // The kernel-held seals survive the descriptor transfer, so only
            // the identity check and endpoint publication need the lock.
            // Releasing it before mapping lets concurrent attaching replicas
            // populate their page tables in parallel.
            Self::verify_resident_descriptor(&file, plane, SealPolicy::StrictWriteSealed)?;
            let publication = directory
                .publish(&file)
                .map_err(|error| format!("publish shared embedding plane: {error}"))?;
            drop(directory);
            if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                return Err(LOAD_CANCELLED.into());
            }
            let mut resident =
                Self::map_resident_descriptor(file, plane, thp, SealPolicy::StrictWriteSealed)?;
            let extent = plane.resident_bytes()? as u64;
            if let Some(phase) = progress_phase {
                phase.advance_bytes(extent);
            }
            if let Some(bytes) = progress_bytes {
                bytes.fetch_add(extent, Ordering::Relaxed);
            }
            resident.publication = Some(publication);
            resident
        } else {
            // Same lock discipline as the attach branch: fill, unmap and seal
            // under the exclusive lock, publish, release the lock, and only
            // then populate the publisher's own page tables, so a sibling's
            // failure never waits on a populate held behind the flock.
            let file = Self::seal_shared_plane(plane, thp, cancel, fill)?;
            let publication = directory
                .publish(&file)
                .map_err(|error| format!("publish shared embedding plane: {error}"))?;
            drop(directory);
            if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                return Err(LOAD_CANCELLED.into());
            }
            let mut resident =
                Self::map_resident_descriptor(file, plane, thp, SealPolicy::StrictWriteSealed)?;
            resident.publication = Some(publication);
            resident
        };
        Ok(resident)
    }

    /// The shareable memfd of this plane, or `None` for a process-private plane.
    #[cfg(unix)]
    pub(super) fn descriptor(&self) -> Option<i32> {
        self.file.as_ref().map(AsRawFd::as_raw_fd)
    }

    fn bytes(&self) -> &[u8] {
        #[cfg(unix)]
        let address = self.storage.address;
        #[cfg(windows)]
        let address = self.storage.0;
        // SAFETY: Every logical byte was initialized by successful reads, and
        // scoped readers joined before this immutable view becomes available.
        unsafe { std::slice::from_raw_parts((address + self.skip) as *const u8, self.nbytes) }
    }
}
impl Drop for Aligned {
    fn drop(&mut self) {
        unsafe { crate::os::free_aligned(self.0, self.1) };
    }
}

#[cfg(unix)]
const DISCARD_FLAG: u64 = 1u64 << 63;
#[cfg(unix)]
const DISCARD_KEEPALIVE: u64 = DISCARD_FLAG | 1;
#[cfg(unix)]
const DISCARD_PAD: u64 = DISCARD_FLAG | 2;

#[cfg(unix)]
trait UringBackend: Sized {
    fn create(entries: u32) -> std::io::Result<Self>;
    unsafe fn register_buffers(&self, buffers: &[libc::iovec]) -> std::io::Result<()>;
    fn register_files(&self, fds: &[RawFd]) -> std::io::Result<()>;
    fn unregister_buffers(&self) -> std::io::Result<()>;
    fn sq_len(&self) -> usize;
    fn sq_is_full(&self) -> bool;
    unsafe fn push_read_fixed(
        &mut self,
        file: u32,
        buf: *mut u8,
        len: u32,
        buf_index: u16,
        offset: u64,
        user_data: u64,
    ) -> std::result::Result<(), ()>;
    #[cfg(test)]
    unsafe fn push_nop(&mut self, user_data: u64) -> std::result::Result<(), ()>;
    fn submit(&self) -> std::io::Result<usize>;
    fn submit_and_wait(&self, want: usize) -> std::io::Result<usize>;
    fn enter_getevents(&self, min_complete: usize) -> std::io::Result<usize>;
    fn pop_cqe(&mut self) -> Option<(u64, i32)>;
}

#[cfg(unix)]
struct RealUring(IoUring);

#[cfg(unix)]
impl UringBackend for RealUring {
    fn create(entries: u32) -> std::io::Result<Self> {
        IoUring::new(entries).map(Self)
    }

    unsafe fn register_buffers(&self, buffers: &[libc::iovec]) -> std::io::Result<()> {
        // SAFETY: The caller keeps every registered range valid until unregistration.
        unsafe { self.0.submitter().register_buffers(buffers) }
    }

    fn register_files(&self, fds: &[RawFd]) -> std::io::Result<()> {
        self.0.submitter().register_files(fds)
    }

    fn unregister_buffers(&self) -> std::io::Result<()> {
        self.0.submitter().unregister_buffers()
    }

    fn sq_len(&self) -> usize {
        // SAFETY: The lane never holds a SubmissionQueue while querying its length.
        unsafe { self.0.submission_shared().len() }
    }

    fn sq_is_full(&self) -> bool {
        // SAFETY: The lane never holds a SubmissionQueue while querying fullness.
        unsafe { self.0.submission_shared().is_full() }
    }

    unsafe fn push_read_fixed(
        &mut self,
        file: u32,
        buf: *mut u8,
        len: u32,
        buf_index: u16,
        offset: u64,
        user_data: u64,
    ) -> std::result::Result<(), ()> {
        let entry = opcode::ReadFixed::new(types::Fixed(file), buf, len, buf_index)
            .offset(offset)
            .build()
            .user_data(user_data);
        // SAFETY: The caller passes a registered buffer index and aligned span.
        unsafe { self.0.submission().push(&entry) }
            .map(|_| ())
            .map_err(|_| ())
    }

    #[cfg(test)]
    unsafe fn push_nop(&mut self, user_data: u64) -> std::result::Result<(), ()> {
        let entry = opcode::Nop::new().build().user_data(user_data);
        // SAFETY: A NOP carries no user memory.
        unsafe { self.0.submission().push(&entry) }
            .map(|_| ())
            .map_err(|_| ())
    }

    fn submit(&self) -> std::io::Result<usize> {
        self.0.submit()
    }

    fn submit_and_wait(&self, want: usize) -> std::io::Result<usize> {
        self.0.submit_and_wait(want)
    }

    fn enter_getevents(&self, min_complete: usize) -> std::io::Result<usize> {
        // SAFETY: Submits nothing, passes no pointer, and waits for one CQE.
        unsafe {
            self.0.submitter().enter::<libc::sigset_t>(
                0,
                min_complete as u32,
                EnterFlags::GETEVENTS.bits(),
                None,
            )
        }
    }

    fn pop_cqe(&mut self) -> Option<(u64, i32)> {
        let mut completion = self.0.completion();
        completion
            .next()
            .map(|entry| (entry.user_data(), entry.result()))
    }
}

#[cfg(all(unix, test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FakeKind {
    Real,
    Pad,
    Keepalive,
    Nop,
}

#[cfg(all(unix, test))]
#[derive(Clone, Debug)]
struct FakeSqe {
    kind: FakeKind,
    file: u32,
    buf: usize,
    len: u32,
    buf_index: u16,
    offset: u64,
    user_data: u64,
}

#[cfg(all(unix, test))]
#[derive(Clone, Debug)]
enum FakeCompletePlan {
    All,
    Only {
        real: usize,
        pads: usize,
        keepalive: usize,
    },
}

#[cfg(all(unix, test))]
#[derive(Clone, Debug)]
enum FakeSubmitAction {
    Error(i32),
    Ok {
        consume: Option<usize>,
        complete: FakeCompletePlan,
    },
}

#[cfg(all(unix, test))]
#[derive(Clone, Debug)]
struct FakeRegistration {
    iov_lens: Vec<usize>,
    total_bytes: usize,
    error: Option<i32>,
}

#[cfg(all(unix, test))]
#[derive(Default)]
struct FakeEnv {
    max_registered_bytes: Option<usize>,
    registered_bytes: usize,
    register_attempts: Vec<FakeRegistration>,
    unregister_count: usize,
    unregistered_inflight_counts: Vec<usize>,
    created_entries: Vec<u32>,
    pushed_sqes: Vec<FakeSqe>,
}

#[cfg(all(unix, test))]
struct FakeRingState {
    capacity: usize,
    sq: std::collections::VecDeque<FakeSqe>,
    inflight: std::collections::VecDeque<FakeSqe>,
    cq: std::collections::VecDeque<(u64, i32)>,
    submit_script: std::collections::VecDeque<FakeSubmitAction>,
    fds: Vec<RawFd>,
    registered_bytes: usize,
}

#[cfg(all(unix, test))]
impl FakeRingState {
    fn complete(&mut self, plan: FakeCompletePlan) {
        let (all, mut real_left, mut pads_left, mut keepalive_left) = match plan {
            FakeCompletePlan::All => (true, 0, 0, 0),
            FakeCompletePlan::Only {
                real,
                pads,
                keepalive,
            } => (false, real, pads, keepalive),
        };
        let mut remaining = std::collections::VecDeque::new();
        let mut completed = Vec::new();
        while let Some(sqe) = self.inflight.pop_front() {
            let take = if all {
                true
            } else {
                match sqe.kind {
                    FakeKind::Real if real_left > 0 => {
                        real_left -= 1;
                        true
                    }
                    FakeKind::Pad if pads_left > 0 => {
                        pads_left -= 1;
                        true
                    }
                    FakeKind::Keepalive if keepalive_left > 0 => {
                        keepalive_left -= 1;
                        true
                    }
                    _ => false,
                }
            };
            if take {
                completed.push(sqe);
            } else {
                remaining.push_back(sqe);
            }
        }
        self.inflight = remaining;
        for sqe in completed {
            let result = match sqe.kind {
                FakeKind::Nop => 0,
                _ => match self.fds.get(sqe.file as usize).copied() {
                    Some(fd) => {
                        // SAFETY: The registered file descriptor and aligned staging buffer stay
                        // live for the duration of the fake completion.
                        let result = unsafe {
                            libc::pread(
                                fd,
                                sqe.buf as *mut libc::c_void,
                                sqe.len as usize,
                                sqe.offset as libc::off_t,
                            )
                        };
                        if result < 0 {
                            -std::io::Error::last_os_error()
                                .raw_os_error()
                                .unwrap_or(libc::EIO)
                        } else {
                            result as i32
                        }
                    }
                    None => -libc::EBADF,
                },
            };
            self.cq.push_back((sqe.user_data, result));
        }
    }
}

#[cfg(all(unix, test))]
thread_local! {
    static FAKE_URING_ENV: std::cell::RefCell<Option<std::sync::Arc<std::sync::Mutex<FakeEnv>>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(all(unix, test))]
struct FakeEnvHandle {
    env: std::sync::Arc<std::sync::Mutex<FakeEnv>>,
}

#[cfg(all(unix, test))]
impl FakeEnvHandle {
    fn install(max_registered_bytes: Option<usize>) -> Self {
        let env = std::sync::Arc::new(std::sync::Mutex::new(FakeEnv {
            max_registered_bytes,
            ..FakeEnv::default()
        }));
        FAKE_URING_ENV.with(|slot| {
            *slot.borrow_mut() = Some(env.clone());
        });
        Self { env }
    }
}

#[cfg(all(unix, test))]
impl Drop for FakeEnvHandle {
    fn drop(&mut self) {
        FAKE_URING_ENV.with(|slot| {
            let mut slot = slot.borrow_mut();
            if slot
                .as_ref()
                .is_some_and(|env| std::sync::Arc::ptr_eq(env, &self.env))
            {
                *slot = None;
            }
        });
    }
}

#[cfg(all(unix, test))]
struct FakeUring {
    state: std::sync::Arc<std::sync::Mutex<FakeRingState>>,
    env: std::sync::Arc<std::sync::Mutex<FakeEnv>>,
}

#[cfg(all(unix, test))]
impl FakeUring {
    fn apply_submit(&self, wait_want: Option<usize>) -> std::io::Result<usize> {
        let mut state = self.state.lock().unwrap();
        let action = state.submit_script.pop_front().unwrap_or(
            FakeSubmitAction::Ok {
                consume: None,
                complete: FakeCompletePlan::All,
            },
        );
        match action {
            FakeSubmitAction::Error(errno) => Err(std::io::Error::from_raw_os_error(errno)),
            FakeSubmitAction::Ok { consume, complete } => {
                let want = consume.unwrap_or(state.sq.len());
                let mut consumed = 0;
                for _ in 0..want {
                    let Some(sqe) = state.sq.pop_front() else {
                        break;
                    };
                    state.inflight.push_back(sqe);
                    consumed += 1;
                }
                state.complete(complete);
                let _ = wait_want;
                Ok(consumed)
            }
        }
    }
}

#[cfg(all(unix, test))]
impl UringBackend for FakeUring {
    fn create(entries: u32) -> std::io::Result<Self> {
        let env = FAKE_URING_ENV.with(|slot| {
            let mut slot = slot.borrow_mut();
            slot.get_or_insert_with(|| {
                std::sync::Arc::new(std::sync::Mutex::new(FakeEnv::default()))
            })
            .clone()
        });
        env.lock().unwrap().created_entries.push(entries);
        Ok(Self {
            state: std::sync::Arc::new(std::sync::Mutex::new(FakeRingState {
                capacity: entries.max(1) as usize,
                sq: std::collections::VecDeque::new(),
                inflight: std::collections::VecDeque::new(),
                cq: std::collections::VecDeque::new(),
                submit_script: std::collections::VecDeque::new(),
                fds: Vec::new(),
                registered_bytes: 0,
            })),
            env,
        })
    }

    unsafe fn register_buffers(&self, buffers: &[libc::iovec]) -> std::io::Result<()> {
        let iov_lens: Vec<usize> = buffers.iter().map(|buffer| buffer.iov_len).collect();
        let total_bytes: usize = iov_lens.iter().sum();
        let mut env = self.env.lock().unwrap();
        let mut state = self.state.lock().unwrap();
        let error = match env.max_registered_bytes {
            Some(limit) if env.registered_bytes.saturating_add(total_bytes) > limit => {
                Some(libc::ENOMEM)
            }
            _ => {
                env.registered_bytes = env
                    .registered_bytes
                    .checked_add(total_bytes)
                    .expect("fake registered byte overflow");
                state.registered_bytes = total_bytes;
                None
            }
        };
        env.register_attempts.push(FakeRegistration {
            iov_lens,
            total_bytes,
            error,
        });
        match error {
            Some(errno) => Err(std::io::Error::from_raw_os_error(errno)),
            None => Ok(()),
        }
    }

    fn register_files(&self, fds: &[RawFd]) -> std::io::Result<()> {
        self.state.lock().unwrap().fds = fds.to_vec();
        Ok(())
    }

    fn unregister_buffers(&self) -> std::io::Result<()> {
        let mut env = self.env.lock().unwrap();
        let mut state = self.state.lock().unwrap();
        env.registered_bytes = env.registered_bytes.saturating_sub(state.registered_bytes);
        state.registered_bytes = 0;
        env.unregister_count += 1;
        env.unregistered_inflight_counts
            .push(state.inflight.len());
        Ok(())
    }

    fn sq_len(&self) -> usize {
        self.state.lock().unwrap().sq.len()
    }

    fn sq_is_full(&self) -> bool {
        let state = self.state.lock().unwrap();
        state.sq.len() >= state.capacity
    }

    unsafe fn push_read_fixed(
        &mut self,
        file: u32,
        buf: *mut u8,
        len: u32,
        buf_index: u16,
        offset: u64,
        user_data: u64,
    ) -> std::result::Result<(), ()> {
        let kind = if user_data == DISCARD_KEEPALIVE {
            FakeKind::Keepalive
        } else if (user_data & DISCARD_FLAG) != 0 {
            FakeKind::Pad
        } else {
            FakeKind::Real
        };
        let sqe = FakeSqe {
            kind,
            file,
            buf: buf as usize,
            len,
            buf_index,
            offset,
            user_data,
        };
        {
            let mut state = self.state.lock().unwrap();
            if state.sq.len() >= state.capacity {
                return Err(());
            }
            state.sq.push_back(sqe.clone());
        }
        self.env.lock().unwrap().pushed_sqes.push(sqe);
        Ok(())
    }

    #[cfg(test)]
    unsafe fn push_nop(&mut self, user_data: u64) -> std::result::Result<(), ()> {
        let sqe = FakeSqe {
            kind: FakeKind::Nop,
            file: 0,
            buf: 0,
            len: 0,
            buf_index: 0,
            offset: 0,
            user_data,
        };
        {
            let mut state = self.state.lock().unwrap();
            if state.sq.len() >= state.capacity {
                return Err(());
            }
            state.sq.push_back(sqe.clone());
        }
        self.env.lock().unwrap().pushed_sqes.push(sqe);
        Ok(())
    }

    fn submit(&self) -> std::io::Result<usize> {
        self.apply_submit(None)
    }

    fn submit_and_wait(&self, want: usize) -> std::io::Result<usize> {
        self.apply_submit(Some(want))
    }

    fn enter_getevents(&self, min_complete: usize) -> std::io::Result<usize> {
        let mut state = self.state.lock().unwrap();
        if state.cq.len() < min_complete {
            state.complete(FakeCompletePlan::All);
        }
        Ok(state.cq.len().min(min_complete))
    }

    fn pop_cqe(&mut self) -> Option<(u64, i32)> {
        self.state.lock().unwrap().cq.pop_front()
    }
}

#[cfg(unix)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KeepaliveState {
    Idle,
    /// Pushed into userspace SQ, not yet confirmed consumed by kernel `submit()`.
    Queued,
    /// Confirmed consumed by the kernel, awaiting a CQE.
    InFlight,
}

#[cfg(unix)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KeepaliveSubmit {
    /// Keepalive SQE was confirmed consumed by the kernel (`keepalive_reads` incremented).
    Submitted,
    /// Another backing target is already due while an earlier keepalive is still
    /// in flight in the kernel; recheck completions on a short bounded cadence.
    InFlightBusy,
    /// Submission did not consume the SQE (`Ok(0)`, `EAGAIN`, `EBUSY`, repeated `EINTR`,
    /// or discard/SQ saturation); back off for a full `keepalive_interval`.
    PendingRetry,
    /// Lane cannot issue keepalive (broken, no discard buffer, no eligible active files).
    Unavailable,
}

#[cfg(unix)]
const KEEPALIVE_INFLIGHT_RECHECK: Duration = Duration::from_millis(1);

#[cfg(unix)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SqeKind {
    Real,
    Pad,
    Keepalive,
}

#[cfg(unix)]
enum LaneInitError {
    Memlock(String),
    Other(crate::Error),
}

#[cfg(unix)]
impl LaneInitError {
    fn into_error(self) -> crate::Error {
        match self {
            Self::Memlock(message) => message.into(),
            Self::Other(error) => error,
        }
    }
}

#[cfg(unix)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DiscardTarget {
    file: u32,
    len: u64,
    last_io: Instant,
}

#[cfg(unix)]
struct UnixLane<R: UringBackend = RealUring> {
    // Drop the ring before releasing the registered staging allocation.
    ring: R,
    staging: Aligned,
    free_slots: Vec<u16>,
    slot_read: Vec<usize>,
    depth: usize,
    read_block: usize,
    read_batch: usize,
    discard_buf_index: Option<u16>,
    max_discards: usize,
    discard_targets: Vec<DiscardTarget>,
    pad_batch_files: Vec<usize>,
    next_keepalive_target: usize,
    discard_rng: u64,
    keepalive_state: KeepaliveState,
    next_keepalive_retry: Option<Instant>,
    queued_keepalive_target: Option<u32>,
    sq_order: std::collections::VecDeque<SqeKind>,
    real_queued: usize,
    real_in_flight: usize,
    discard_queued: usize,
    discard_in_flight: usize,
    /// Set after a hard `io_uring_enter` failure or a panic inside `read`. A
    /// broken lane is never reused, keeping unconsumed or kernel-held slots
    /// quarantined until `ring` drops before `staging`.
    broken: Option<String>,
}

#[cfg(unix)]
#[derive(Clone, Copy)]
struct UnixOutput {
    address: usize,
    len: usize,
}

#[cfg(unix)]
impl UnixOutput {
    // SAFETY: The planner assigns each destination byte to exactly one fragment,
    // and each read (with its fragments) belongs to one worker lane. The scoped
    // join finishes every worker before the caller accesses or releases output.
    unsafe fn copy(self, fragment: &Fragment, source: *const u8) {
        assert!(fragment.destination <= self.len);
        assert!(fragment.nbytes <= self.len - fragment.destination);
        unsafe {
            std::ptr::copy_nonoverlapping(
                source,
                (self.address as *mut u8).add(fragment.destination),
                fragment.nbytes,
            );
        }
    }
}

#[cfg(unix)]
impl<R: UringBackend> Drop for UnixLane<R> {
    fn drop(&mut self) {
        if self.real_in_flight > 0 || self.discard_in_flight > 0 {
            self.drain_held();
        }
        // Synchronously release registered fixed-buffer memlock accounting before
        // closing the ring fd so teardown does not queue locked pages behind
        // deferred io_uring exit work under RLIMIT_MEMLOCK.
        let _ = self.ring.unregister_buffers();
    }
}

#[cfg(unix)]
impl<R: UringBackend> UnixLane<R> {
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn new(
        depth: usize,
        files: &[Arc<File>],
        active_files: &[usize],
        read_block: usize,
        read_batch: usize,
        keepalive_enabled: bool,
        lane_idx: usize,
    ) -> Result<Self> {
        Self::new_inner(
            depth,
            files,
            active_files,
            read_block,
            read_batch,
            keepalive_enabled,
            lane_idx,
        )
        .map_err(LaneInitError::into_error)
    }

    #[allow(clippy::too_many_arguments)]
    fn new_inner(
        depth: usize,
        files: &[Arc<File>],
        active_files: &[usize],
        read_block: usize,
        read_batch: usize,
        keepalive_enabled: bool,
        lane_idx: usize,
    ) -> std::result::Result<Self, LaneInitError> {
        let init_now = Instant::now();
        let discard_targets: Vec<DiscardTarget> = active_files
            .iter()
            .filter_map(|&idx| {
                let file = files.get(idx)?;
                let file_len = file.metadata().ok()?.len();
                (file_len >= read_block as u64).then_some(DiscardTarget {
                    file: idx as u32,
                    len: file_len,
                    last_io: init_now,
                })
            })
            .collect();
        let create_real_only = || -> std::result::Result<
            (Aligned, R, Option<u16>, usize, usize),
            LaneInitError,
        > {
            let staging = Aligned::new(depth * CHUNK).map_err(LaneInitError::Other)?;
            let ring = R::create(depth as u32).map_err(|err| {
                let message = format!("Engram io_uring: {err}");
                if err.raw_os_error() == Some(libc::ENOMEM) {
                    LaneInitError::Memlock(message)
                } else {
                    LaneInitError::Other(message.into())
                }
            })?;
            let buffers: Vec<_> = (0..depth)
                .map(|i| libc::iovec {
                    iov_base: staging.at(i).cast(),
                    iov_len: CHUNK,
                })
                .collect();
            // SAFETY: Each descriptor addresses its slot inside `staging`, which lives
            // until the ring is dropped or the buffers are explicitly unregistered.
            unsafe { ring.register_buffers(&buffers) }.map_err(|err| {
                let message = format!("register Engram staging: {err}");
                if err.raw_os_error() == Some(libc::ENOMEM) {
                    LaneInitError::Memlock(message)
                } else {
                    LaneInitError::Other(message.into())
                }
            })?;
            Ok((staging, ring, None, 1, 0))
        };
        let want_discard = !discard_targets.is_empty()
            && ((lane_idx == 0 && keepalive_enabled) || read_batch > 1);
        let (staging, ring, discard_buf_index, read_batch, max_discards) = if want_discard {
            let max_discards = (read_batch.saturating_sub(1)
                + usize::from(lane_idx == 0 && keepalive_enabled))
            .min(depth.max(2));
            let ring = match R::create((depth + max_discards).max(2) as u32) {
                Ok(ring) => Some(ring),
                Err(err) if err.raw_os_error() == Some(libc::ENOMEM) => {
                    let fallback = create_real_only()?;
                    eprintln!(
                        "warning: Engram io_uring discard ring sizing hit memory lock limit ({err}); continuing with real-read depth {depth} and optional keepalive/read-batch padding disabled"
                    );
                    return Self::finish_new(
                        fallback.0,
                        fallback.1,
                        fallback.2,
                        fallback.3,
                        fallback.4,
                        depth,
                        files,
                        read_block,
                        discard_targets,
                    );
                }
                Err(err) => {
                    return Err(LaneInitError::Other(
                        format!("Engram io_uring: {err}").into(),
                    ));
                }
            };
            let ring = ring.expect("ring created when no early fallback occurred");
            let staging = Aligned::new(depth * CHUNK + BLOCK).map_err(LaneInitError::Other)?;
            let mut buffers: Vec<_> = (0..depth)
                .map(|i| libc::iovec {
                    iov_base: staging.at(i).cast(),
                    iov_len: CHUNK,
                })
                .collect();
            buffers.push(libc::iovec {
                iov_base: (staging.0 + depth * CHUNK) as *mut libc::c_void,
                iov_len: BLOCK,
            });
            // SAFETY: Each descriptor addresses its slot inside `staging`, which lives
            // until the ring is dropped or the buffers are explicitly unregistered.
            match unsafe { ring.register_buffers(&buffers) } {
                Ok(()) => (staging, ring, Some(depth as u16), read_batch, max_discards),
                Err(err) if err.raw_os_error() == Some(libc::ENOMEM) => {
                    // Drop the expanded ring before staging so exact real-only ring
                    // entries and buffer pinning are retried with zero extra memlock.
                    drop(ring);
                    drop(staging);
                    let fallback = create_real_only()?;
                    eprintln!(
                        "warning: Engram io_uring discard buffer registration hit memory lock limit ({err}); continuing with real-read depth {depth} and optional keepalive/read-batch padding disabled"
                    );
                    fallback
                }
                Err(err) => {
                    return Err(LaneInitError::Other(
                        format!("register Engram staging: {err}").into(),
                    ));
                }
            }
        } else {
            create_real_only()?
        };
        Self::finish_new(
            staging,
            ring,
            discard_buf_index,
            read_batch,
            max_discards,
            depth,
            files,
            read_block,
            discard_targets,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_new(
        staging: Aligned,
        ring: R,
        discard_buf_index: Option<u16>,
        read_batch: usize,
        max_discards: usize,
        depth: usize,
        files: &[Arc<File>],
        read_block: usize,
        discard_targets: Vec<DiscardTarget>,
    ) -> std::result::Result<Self, LaneInitError> {
        let raw_fds: Vec<_> = files.iter().map(|file| file.as_raw_fd()).collect();
        ring.register_files(&raw_fds)
            .map_err(|err| LaneInitError::Other(format!("register Engram files: {err}").into()))?;
        let pad_batch_files = Vec::with_capacity(discard_targets.len());
        Ok(Self {
            ring,
            staging,
            free_slots: (0..depth as u16).rev().collect(),
            slot_read: vec![0; depth],
            depth,
            read_block,
            read_batch,
            discard_buf_index,
            max_discards,
            discard_targets,
            pad_batch_files,
            next_keepalive_target: 0,
            discard_rng: 0x9E37_79B9_7F4A_7C15,
            keepalive_state: KeepaliveState::Idle,
            next_keepalive_retry: None,
            queued_keepalive_target: None,
            sq_order: std::collections::VecDeque::with_capacity(depth + max_discards),
            real_queued: 0,
            real_in_flight: 0,
            discard_queued: 0,
            discard_in_flight: 0,
            broken: None,
        })
    }

    fn has_discard_buffer(&self) -> bool {
        self.discard_buf_index.is_some()
    }

    fn discard_buf_ptr(&self) -> *mut u8 {
        (self.staging.0 + self.depth * CHUNK) as *mut u8
    }

    fn next_discard_offset_for_len(&mut self, file_len: u64) -> Option<u64> {
        let block = self.read_block as u64;
        let sectors = file_len / block;
        if sectors == 0 {
            return None;
        }
        let mut x = self.discard_rng;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.discard_rng = x;
        Some((x % sectors) * block)
    }

    fn mark_file_activity(&mut self, file: u32, now: Instant) {
        for target in &mut self.discard_targets {
            if target.file == file {
                target.last_io = now;
            }
        }
    }

    fn time_until_keepalive_at(&self, now: Instant, interval: Duration) -> Option<Duration> {
        if self.discard_targets.is_empty() {
            return None;
        }
        self.discard_targets
            .iter()
            .map(|target| interval.saturating_sub(now.saturating_duration_since(target.last_io)))
            .min()
    }

    fn select_due_keepalive_target(&self, now: Instant, interval: Duration) -> Option<usize> {
        let len = self.discard_targets.len();
        if len == 0 {
            return None;
        }
        let rotation = self.next_keepalive_target % len;
        self.discard_targets
            .iter()
            .enumerate()
            .filter(|(_, target)| now.saturating_duration_since(target.last_io) >= interval)
            .min_by_key(|&(idx, target)| (target.last_io, (idx + len - rotation) % len))
            .map(|(idx, _)| idx)
    }

    fn next_pad_target_offset(&mut self, pad_index: usize) -> Option<(u32, u64)> {
        let target = if self.pad_batch_files.is_empty() {
            if self.discard_targets.is_empty() {
                return None;
            }
            self.discard_targets[pad_index % self.discard_targets.len()]
        } else {
            let file_idx = self.pad_batch_files[pad_index % self.pad_batch_files.len()] as u32;
            *self
                .discard_targets
                .iter()
                .find(|target| target.file == file_idx)?
        };
        let offset = self.next_discard_offset_for_len(target.len)?;
        Some((target.file, offset))
    }

    fn reconcile_sq_consumed(&mut self, sq_before: usize, stats: &Stats) -> (bool, u64) {
        let sq_after = self.ring.sq_len();
        let consumed = sq_before.saturating_sub(sq_after);
        let mut keepalive_consumed = false;
        let mut pads_consumed = 0u64;
        for _ in 0..consumed {
            match self.sq_order.pop_front() {
                Some(SqeKind::Real) => {
                    self.real_queued = self.real_queued.saturating_sub(1);
                    self.real_in_flight += 1;
                }
                Some(SqeKind::Pad) => {
                    self.discard_queued = self.discard_queued.saturating_sub(1);
                    self.discard_in_flight += 1;
                    pads_consumed += 1;
                }
                Some(SqeKind::Keepalive) => {
                    self.keepalive_state = KeepaliveState::InFlight;
                    self.discard_queued = self.discard_queued.saturating_sub(1);
                    self.discard_in_flight += 1;
                    if let Some(file) = self.queued_keepalive_target.take() {
                        self.mark_file_activity(file, Instant::now());
                    }
                    stats.keepalive_reads.fetch_add(1, Ordering::Relaxed);
                    keepalive_consumed = true;
                }
                None => break,
            }
        }
        (keepalive_consumed, pads_consumed)
    }

    fn reap_completions(&mut self) -> usize {
        let mut reaped = 0usize;
        while let Some((user_data, _result)) = self.ring.pop_cqe() {
            reaped += 1;
            if (user_data & DISCARD_FLAG) != 0 {
                self.discard_in_flight = self.discard_in_flight.saturating_sub(1);
                if user_data == DISCARD_KEEPALIVE {
                    self.keepalive_state = KeepaliveState::Idle;
                }
            } else {
                self.real_in_flight = self.real_in_flight.saturating_sub(1);
                self.free_slots.push(user_data as u16);
            }
        }
        reaped
    }

    fn issue_keepalive_read_for_target(
        &mut self,
        target_idx: usize,
        stats: &Stats,
    ) -> KeepaliveSubmit {
        if self.broken.is_some() || self.discard_buf_index.is_none() {
            return KeepaliveSubmit::Unavailable;
        }
        self.reap_completions();
        match self.keepalive_state {
            KeepaliveState::InFlight => return KeepaliveSubmit::InFlightBusy,
            KeepaliveState::Queued => {
                let expected_sq = self.sq_order.len();
                if self.ring.sq_len() < expected_sq {
                    let (consumed, pads) = self.reconcile_sq_consumed(expected_sq, stats);
                    if pads != 0 {
                        stats.pad_reads.fetch_add(pads, Ordering::Relaxed);
                    }
                    if consumed || self.keepalive_state == KeepaliveState::InFlight {
                        return KeepaliveSubmit::Submitted;
                    }
                }
                if self.ring.sq_len() == 0 {
                    return KeepaliveSubmit::PendingRetry;
                }
            }
            KeepaliveState::Idle => {
                if self.discard_queued + self.discard_in_flight >= self.max_discards {
                    return KeepaliveSubmit::PendingRetry;
                }
                let Some(target) = self.discard_targets.get(target_idx).copied() else {
                    return KeepaliveSubmit::Unavailable;
                };
                self.next_keepalive_target = (target_idx + 1) % self.discard_targets.len();
                let Some(offset) = self.next_discard_offset_for_len(target.len) else {
                    return KeepaliveSubmit::Unavailable;
                };
                let buf = self.discard_buf_ptr();
                let len = self.read_block as u32;
                let buf_index = self
                    .discard_buf_index
                    .expect("discard buffer checked before pushing keepalive");
                // SAFETY: The discard scratch buffer is registered at `buf_index`
                // and its offset/length are block aligned inside an active file.
                let pushed = unsafe {
                    self.ring.push_read_fixed(
                        target.file,
                        buf,
                        len,
                        buf_index,
                        offset,
                        DISCARD_KEEPALIVE,
                    )
                };
                if pushed.is_err() {
                    return KeepaliveSubmit::PendingRetry;
                }
                self.queued_keepalive_target = Some(target.file);
                self.sq_order.push_back(SqeKind::Keepalive);
                self.keepalive_state = KeepaliveState::Queued;
                self.discard_queued += 1;
            }
        }
        let sq_before = self.ring.sq_len();
        let mut eintr_retries = 0usize;
        let mut last_error: Option<std::io::Error> = None;
        loop {
            match self.ring.submit() {
                Ok(_) => break,
                Err(error)
                    if error.raw_os_error() == Some(libc::EINTR)
                        && eintr_retries < 4
                        && self.ring.sq_len() == sq_before =>
                {
                    eintr_retries += 1;
                }
                Err(error) => {
                    last_error = Some(error);
                    break;
                }
            }
        }
        let (consumed, pads) = self.reconcile_sq_consumed(sq_before, stats);
        if pads != 0 {
            stats.pad_reads.fetch_add(pads, Ordering::Relaxed);
        }
        if consumed || self.keepalive_state == KeepaliveState::InFlight {
            return KeepaliveSubmit::Submitted;
        }
        match last_error {
            Some(error)
                if matches!(
                    error.raw_os_error(),
                    Some(libc::EAGAIN | libc::EBUSY | libc::EINTR)
                ) =>
            {
                KeepaliveSubmit::PendingRetry
            }
            Some(error) => {
                let reason = format!("submit Engram keepalive: {error}");
                self.broken = Some(reason);
                self.drain_held();
                KeepaliveSubmit::Unavailable
            }
            None => KeepaliveSubmit::PendingRetry,
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn issue_keepalive_read(&mut self, stats: &Stats) -> KeepaliveSubmit {
        if self.discard_targets.is_empty() {
            return KeepaliveSubmit::Unavailable;
        }
        let target_idx = self.next_keepalive_target % self.discard_targets.len();
        self.issue_keepalive_read_for_target(target_idx, stats)
    }

    fn issue_due_keepalive_read(
        &mut self,
        now: Instant,
        interval: Duration,
        stats: &Stats,
    ) -> Option<KeepaliveSubmit> {
        if self.broken.is_some()
            || self.discard_buf_index.is_none()
            || self.discard_targets.is_empty()
        {
            return Some(KeepaliveSubmit::Unavailable);
        }
        self.reap_completions();
        match self.keepalive_state {
            KeepaliveState::InFlight => {
                if self.select_due_keepalive_target(now, interval).is_some() {
                    Some(KeepaliveSubmit::InFlightBusy)
                } else {
                    None
                }
            }
            KeepaliveState::Queued => Some(self.issue_keepalive_read_for_target(0, stats)),
            KeepaliveState::Idle => {
                let target_idx = self.select_due_keepalive_target(now, interval)?;
                Some(self.issue_keepalive_read_for_target(target_idx, stats))
            }
        }
    }

    fn time_until_keepalive(&mut self, now: Instant, interval: Duration) -> Option<Duration> {
        let reaped = self.reap_completions();
        if self.broken.is_some() || !self.has_discard_buffer() || self.discard_targets.is_empty() {
            return None;
        }
        let earliest_due = self.time_until_keepalive_at(now, interval)?;
        if let Some(retry_at) = self.next_keepalive_retry {
            if reaped > 0
                && self.keepalive_state == KeepaliveState::Idle
                && self.discard_queued + self.discard_in_flight < self.max_discards
                && !self.ring.sq_is_full()
            {
                self.next_keepalive_retry = None;
            } else {
                let retry_wait = retry_at.saturating_duration_since(now);
                return Some(retry_wait.max(earliest_due));
            }
        }
        Some(earliest_due)
    }

    fn maybe_keepalive(&mut self, now: Instant, interval: Duration, stats: &Stats) -> bool {
        if self.broken.is_some() || !self.has_discard_buffer() || self.discard_targets.is_empty() {
            return false;
        }
        let reaped = self.reap_completions();
        if let Some(retry_at) = self.next_keepalive_retry {
            if reaped > 0
                && self.keepalive_state == KeepaliveState::Idle
                && self.discard_queued + self.discard_in_flight < self.max_discards
                && !self.ring.sq_is_full()
            {
                self.next_keepalive_retry = None;
            } else if now < retry_at {
                return false;
            }
        }
        match self.issue_due_keepalive_read(now, interval, stats) {
            None => false,
            Some(KeepaliveSubmit::Submitted) => {
                self.next_keepalive_retry = None;
                true
            }
            Some(KeepaliveSubmit::InFlightBusy) => {
                self.next_keepalive_retry = Some(now + KEEPALIVE_INFLIGHT_RECHECK.min(interval));
                false
            }
            Some(KeepaliveSubmit::PendingRetry) => {
                self.next_keepalive_retry = Some(now + interval);
                false
            }
            Some(KeepaliveSubmit::Unavailable) => {
                self.next_keepalive_retry = None;
                false
            }
        }
    }

    fn gather(
        &mut self,
        reads: &[Read],
        fragments: &[Fragment],
        output: UnixOutput,
        stats: &Stats,
    ) -> Result<()> {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.read(reads, fragments, output, stats)
        }))
        .unwrap_or_else(|_| {
            let reason = "embedding read worker panicked".to_string();
            self.broken.get_or_insert_with(|| reason.clone());
            Err(reason.into())
        });
        if self.broken.is_some() {
            self.drain_held();
        }
        result
    }

    /// Wait for every completion already consumed by the kernel without
    /// resubmitting entries still sitting in the submission queue.
    fn drain_held(&mut self) {
        while self.real_in_flight + self.discard_in_flight > 0 {
            while let Some((user_data, _result)) = self.ring.pop_cqe() {
                if (user_data & DISCARD_FLAG) != 0 {
                    self.discard_in_flight = self.discard_in_flight.saturating_sub(1);
                    if user_data == DISCARD_KEEPALIVE {
                        self.keepalive_state = KeepaliveState::Idle;
                    }
                } else {
                    self.real_in_flight = self.real_in_flight.saturating_sub(1);
                    self.free_slots.push(user_data as u16);
                }
            }
            if self.real_in_flight + self.discard_in_flight == 0 {
                break;
            }
            let waited = self.ring.enter_getevents(1);
            if let Err(error) = waited {
                if matches!(
                    error.raw_os_error(),
                    Some(libc::EINTR | libc::EAGAIN | libc::EBUSY)
                ) {
                    std::thread::yield_now();
                } else {
                    break;
                }
            }
        }
    }

    fn read(
        &mut self,
        reads: &[Read],
        fragments: &[Fragment],
        output: UnixOutput,
        stats: &Stats,
    ) -> Result<()> {
        if let Some(reason) = &self.broken {
            return Err(format!("Engram io_uring lane failed earlier: {reason}").into());
        }
        self.reap_completions();
        if reads.is_empty() {
            return Ok(());
        }
        let mut timing = DiskTimings {
            stats,
            plan: 0,
            submit: 0,
            wait: 0,
            complete: 0,
        };
        let mut next_read = 0usize;
        let mut queued_reads = 0u64;
        let mut queued_bytes = 0u64;
        let mut consumed_pads = 0u64;
        let mut failure: Option<String> = None;

        while (failure.is_none() && next_read < reads.len())
            || self.real_queued > 0
            || self.real_in_flight > 0
        {
            let mut now = Instant::now();
            if failure.is_none() && next_read < reads.len() && !self.free_slots.is_empty() {
                while next_read < reads.len() && !self.ring.sq_is_full() {
                    let Some(slot) = self.free_slots.pop() else {
                        break;
                    };
                    let read = &reads[next_read];
                    let file = read.file as u32;
                    let nbytes = read.nbytes as u32;
                    let offset = read.offset;
                    let buf = self.staging.at(slot as usize);
                    // SAFETY: `slot` came from `free_slots`, so no in-flight read
                    // references its registered buffer.
                    if unsafe {
                        self.ring.push_read_fixed(
                            file,
                            buf,
                            nbytes,
                            slot,
                            offset,
                            slot as u64,
                        )
                    }
                    .is_err()
                    {
                        self.free_slots.push(slot);
                        failure = Some("Engram submission queue full".to_string());
                        break;
                    }
                    self.slot_read[slot as usize] = next_read;
                    next_read += 1;
                    self.sq_order.push_back(SqeKind::Real);
                    self.real_queued += 1;
                    queued_reads += 1;
                    queued_bytes += nbytes as u64;
                }
                if failure.is_none()
                    && next_read == reads.len()
                    && reads.len() < self.depth
                    && self.read_batch > 1
                    && self.discard_buf_index.is_some()
                {
                    self.pad_batch_files.clear();
                    for read in reads {
                        if !self.pad_batch_files.contains(&read.file)
                            && self
                                .discard_targets
                                .iter()
                                .any(|target| target.file == read.file as u32)
                        {
                            self.pad_batch_files.push(read.file);
                        }
                    }
                    let mut total_outstanding = self.real_queued
                        + self.real_in_flight
                        + self.discard_queued
                        + self.discard_in_flight;
                    let mut discard_outstanding = self.discard_queued + self.discard_in_flight;
                    let mut pad_index = 0usize;
                    while total_outstanding < self.depth
                        && total_outstanding % self.read_batch != 0
                        && discard_outstanding < self.max_discards
                        && !self.ring.sq_is_full()
                    {
                        let Some((file_id, offset)) = self.next_pad_target_offset(pad_index) else {
                            break;
                        };
                        pad_index += 1;
                        let buf = self.discard_buf_ptr();
                        let len = self.read_block as u32;
                        let buf_index = self
                            .discard_buf_index
                            .expect("discard buffer checked before padding");
                        // SAFETY: The discard scratch buffer is registered at
                        // `buf_index` and the selected offset/length are block
                        // aligned inside an active discard target file.
                        let pushed = unsafe {
                            self.ring.push_read_fixed(
                                file_id,
                                buf,
                                len,
                                buf_index,
                                offset,
                                DISCARD_PAD,
                            )
                        };
                        if pushed.is_err() {
                            break;
                        }
                        self.sq_order.push_back(SqeKind::Pad);
                        self.discard_queued += 1;
                        total_outstanding += 1;
                        discard_outstanding += 1;
                    }
                }
                let after_submit = Instant::now();
                timing.submit += after_submit.duration_since(now).as_nanos() as u64;
                now = after_submit;
            }
            if self.real_queued == 0 && self.real_in_flight == 0 {
                if failure.is_none() && next_read < reads.len() {
                    failure = Some("Engram submission queue full".to_string());
                }
                break;
            }
            let sq_before = self.ring.sq_len();
            let result = self.ring.submit_and_wait(1);
            let after_wait = Instant::now();
            timing.wait += after_wait.duration_since(now).as_nanos() as u64;
            let (_, pads) = self.reconcile_sq_consumed(sq_before, stats);
            consumed_pads += pads;
            match result {
                Ok(_) => {}
                Err(error)
                    if matches!(
                        error.raw_os_error(),
                        Some(libc::EINTR | libc::EAGAIN | libc::EBUSY)
                    ) =>
                {
                    std::thread::yield_now();
                    continue;
                }
                Err(error) => {
                    let reason = format!("submit Engram reads: {error}");
                    self.broken = Some(reason.clone());
                    stats.disk_reads.fetch_add(queued_reads, Ordering::Relaxed);
                    stats.disk_bytes.fetch_add(queued_bytes, Ordering::Relaxed);
                    if consumed_pads != 0 {
                        stats.pad_reads.fetch_add(consumed_pads, Ordering::Relaxed);
                    }
                    return Err(reason.into());
                }
            }
            while let Some((user_data, count)) = self.ring.pop_cqe() {
                if (user_data & DISCARD_FLAG) != 0 {
                    self.discard_in_flight = self.discard_in_flight.saturating_sub(1);
                    if user_data == DISCARD_KEEPALIVE {
                        self.keepalive_state = KeepaliveState::Idle;
                    }
                    continue;
                }
                self.real_in_flight = self.real_in_flight.saturating_sub(1);
                let slot = user_data as usize;
                let read = &reads[self.slot_read[slot]];
                if count < 0 || (count as usize) < read.required {
                    failure.get_or_insert_with(|| {
                        format!(
                            "Engram read at {} returned {count}, requires {} bytes",
                            read.offset, read.required
                        )
                    });
                } else if failure.is_none() {
                    for fragment in &fragments[read.fragments.clone()] {
                        // SAFETY: This lane exclusively owns each fragment; the
                        // staging slot stays untouched until returned to `free_slots`.
                        unsafe {
                            output.copy(
                                fragment,
                                self.staging
                                    .at(slot)
                                    .add((fragment.source - read.offset) as usize),
                            );
                        }
                    }
                }
                self.free_slots.push(slot as u16);
            }
            timing.complete += after_wait.elapsed().as_nanos() as u64;
        }
        // Flush once per lane to avoid cross-worker atomic contention while keeping
        // the metric aligned with armed direct-I/O requests.
        stats.disk_reads.fetch_add(queued_reads, Ordering::Relaxed);
        stats.disk_bytes.fetch_add(queued_bytes, Ordering::Relaxed);
        if consumed_pads != 0 {
            stats.pad_reads.fetch_add(consumed_pads, Ordering::Relaxed);
        }
        if let Some(error) = failure {
            return Err(error.into());
        }
        Ok(())
    }
}

#[cfg(unix)]
#[allow(clippy::too_many_arguments)]
fn build_unix_lanes_inner<R: UringBackend>(
    workers: usize,
    total_depth: usize,
    files: &[Arc<File>],
    active_files: &[usize],
    read_block: usize,
    read_batch: usize,
    keepalive_enabled: bool,
) -> std::result::Result<Vec<UnixLane<R>>, LaneInitError> {
    let depth = (total_depth / workers).max(1);
    let mut lanes = Vec::with_capacity(workers);
    for lane_idx in 0..workers {
        match UnixLane::<R>::new_inner(
            depth,
            files,
            active_files,
            read_block,
            read_batch,
            keepalive_enabled,
            lane_idx,
        ) {
            Ok(lane) => lanes.push(lane),
            Err(LaneInitError::Memlock(err)) => {
                if lanes.iter().any(|lane| lane.has_discard_buffer()) {
                    drop(lanes);
                    eprintln!(
                        "warning: Engram io_uring aggregate discard buffer registration hit memory lock limit ({err}); retrying all {workers} lane(s) with optional keepalive/read-batch padding disabled"
                    );
                    let mut lanes = Vec::with_capacity(workers);
                    for lane_idx in 0..workers {
                        lanes.push(UnixLane::<R>::new_inner(
                            depth,
                            files,
                            active_files,
                            read_block,
                            1,
                            false,
                            lane_idx,
                        )?);
                    }
                    return Ok(lanes);
                }
                return Err(LaneInitError::Memlock(err));
            }
            Err(LaneInitError::Other(err)) => return Err(LaneInitError::Other(err)),
        }
    }
    Ok(lanes)
}

#[cfg(unix)]
#[allow(clippy::too_many_arguments)]
fn build_unix_lanes<R: UringBackend>(
    workers: usize,
    total_depth: usize,
    files: &[Arc<File>],
    active_files: &[usize],
    read_block: usize,
    read_batch: usize,
    keepalive_enabled: bool,
) -> Result<Vec<UnixLane<R>>> {
    build_unix_lanes_inner::<R>(
        workers,
        total_depth,
        files,
        active_files,
        read_block,
        read_batch,
        keepalive_enabled,
    )
    .map_err(LaneInitError::into_error)
}

#[cfg(unix)]
struct UnixLaneSetSpec<'a> {
    active_files: &'a [usize],
    read_block: usize,
    read_batch: usize,
    keepalive_enabled: bool,
}

#[cfg(unix)]
fn build_unix_lane_sets<R: UringBackend>(
    workers: usize,
    total_depth: usize,
    files: &[Arc<File>],
    specs: &[UnixLaneSetSpec<'_>],
) -> Result<Vec<Vec<UnixLane<R>>>> {
    let mut lane_sets: Vec<Vec<UnixLane<R>>> = Vec::with_capacity(specs.len());
    for spec in specs {
        match build_unix_lanes_inner::<R>(
            workers,
            total_depth,
            files,
            spec.active_files,
            spec.read_block,
            spec.read_batch,
            spec.keepalive_enabled,
        ) {
            Ok(lanes) => lane_sets.push(lanes),
            Err(LaneInitError::Memlock(err)) => {
                if lane_sets.iter().flatten().any(|lane| lane.has_discard_buffer()) {
                    drop(lane_sets);
                    eprintln!(
                        "warning: Engram io_uring cross-table discard buffer registration hit memory lock limit ({err}); retrying all {} disk table(s) with optional keepalive/read-batch padding disabled",
                        specs.len()
                    );
                    let mut rebuilt = Vec::with_capacity(specs.len());
                    for spec in specs {
                        rebuilt.push(build_unix_lanes::<R>(
                            workers,
                            total_depth,
                            files,
                            spec.active_files,
                            spec.read_block,
                            1,
                            false,
                        )?);
                    }
                    return Ok(rebuilt);
                }
                return Err(err.into());
            }
            Err(LaneInitError::Other(err)) => return Err(err),
        }
    }
    Ok(lane_sets)
}

pub(crate) struct DiskReader {
    // Destroying each lane drops its io_uring before its registered staging buffer
    // and backing file descriptors.
    #[cfg(unix)]
    lanes: Vec<UnixLane>,
    #[cfg(windows)]
    windows: windows::Readers,
    #[cfg(unix)]
    _files: Vec<Arc<File>>,
    fragments: Vec<Fragment>,
    reads: Vec<Read>,
    read_block: usize,
    #[cfg(unix)]
    keepalive_interval: Option<Duration>,
    resident_scales: Option<Resident>,
    /// Bounded coalesced multi-lane batch capacity and reusable scratch buffers
    /// (populated only for uncached `Data::Disk`; zero-sized when owned by `CachedReader`).
    max_batch_rows: usize,
    batch_reqs: Vec<(i64, usize)>,
    batch_unique_ids: Vec<i64>,
    batch_groups: Vec<(usize, usize)>,
    batch_scratch: Vec<u8>,
    stats: Arc<Stats>,
    numa_node: Option<u32>,
}

// Accumulate locally so timing does not add atomic operations to each completion.
// Drop also records completed phases when a gather exits with an I/O error.
struct DiskTimings<'a> {
    stats: &'a Stats,
    plan: u64,
    submit: u64,
    wait: u64,
    complete: u64,
}

impl Drop for DiskTimings<'_> {
    fn drop(&mut self) {
        for (counter, value) in [
            (&self.stats.disk_plan_ns, self.plan),
            (&self.stats.disk_submit_ns, self.submit),
            (&self.stats.disk_wait_ns, self.wait),
            (&self.stats.disk_complete_ns, self.complete),
        ] {
            counter.fetch_add(value, Ordering::Relaxed);
        }
    }
}

impl DiskReader {
    #[cfg(test)]
    fn test_stub(stats: Arc<Stats>) -> Self {
        Self {
            #[cfg(unix)]
            lanes: Vec::new(),
            #[cfg(windows)]
            windows: windows::Readers::empty(),
            #[cfg(unix)]
            _files: Vec::new(),
            fragments: Vec::new(),
            reads: Vec::new(),
            read_block: BLOCK,
            #[cfg(unix)]
            keepalive_interval: None,
            resident_scales: None,
            max_batch_rows: 0,
            batch_reqs: Vec::new(),
            batch_unique_ids: Vec::new(),
            batch_groups: Vec::new(),
            batch_scratch: Vec::new(),
            stats,
            numa_node: None,
        }
    }

    #[cfg(test)]
    #[allow(dead_code)]
    fn from_files_with_depth(
        files: &[Arc<File>],
        stats: Arc<Stats>,
        workers: usize,
        total_depth: usize,
    ) -> Result<Self> {
        let planes = Planes::single(Plane {
            segments: (0..files.len())
                .map(|file| PlaneSegment {
                    file,
                    offset: 0,
                    nbytes: 1,
                })
                .collect(),
            nbytes: files.len(),
            row_bytes: 1,
        });
        Self::from_files_with_config(
            files,
            &planes,
            false,
            stats,
            workers,
            total_depth,
            DiskConfig::disabled(),
        )
    }

    fn from_files_with_config(
        files: &[Arc<File>],
        planes: &Planes,
        resident_scales: bool,
        stats: Arc<Stats>,
        workers: usize,
        total_depth: usize,
        config: DiskConfig,
    ) -> Result<Self> {
        Self::from_files_with_alignment_probe(
            files,
            planes,
            resident_scales,
            stats,
            workers,
            total_depth,
            config,
            |file| crate::os::direct_io_alignment(file),
        )
    }

    fn from_tables_with_config(
        files: &[Arc<File>],
        table_plans: &[(&Planes, bool)],
        stats: Arc<Stats>,
        workers: usize,
        total_depth: usize,
        config: DiskConfig,
    ) -> Result<Vec<Self>> {
        Self::from_tables_with_alignment_probe(
            files,
            table_plans,
            stats,
            workers,
            total_depth,
            config,
            |file| crate::os::direct_io_alignment(file),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_tables_with_alignment_probe(
        files: &[Arc<File>],
        table_plans: &[(&Planes, bool)],
        stats: Arc<Stats>,
        workers: usize,
        #[cfg_attr(windows, allow(unused_variables))] total_depth: usize,
        config: DiskConfig,
        align_of: impl Fn(&File) -> usize,
    ) -> Result<Vec<Self>> {
        if !matches!(workers, 1 | 2 | 4 | 8) {
            return Err("embedding table workers must be 1, 2, 4, or 8".into());
        }
        if table_plans.is_empty() {
            return Ok(Vec::new());
        }
        let mut per_table = Vec::with_capacity(table_plans.len());
        for &(planes, resident_scales) in table_plans {
            let active_files = active_disk_file_indices(planes, resident_scales);
            #[cfg(unix)]
            let detected_block = if active_files.is_empty() {
                BLOCK
            } else {
                active_files
                    .iter()
                    .filter_map(|&idx| files.get(idx))
                    .map(|file| align_of(file.as_ref()))
                    .max()
                    .unwrap_or(BLOCK)
            };
            #[cfg(not(unix))]
            let detected_block = {
                let _ = (&active_files, &align_of);
                BLOCK
            };
            #[cfg(test)]
            let detected_block = config.read_block_override.unwrap_or(detected_block);
            let read_block = if (MIN_READ_BLOCK..=BLOCK).contains(&detected_block)
                && detected_block.is_power_of_two()
                && BLOCK % detected_block == 0
                && CHUNK % detected_block == 0
            {
                detected_block
            } else {
                BLOCK
            };
            let read_batch = config
                .read_batch
                .unwrap_or_else(|| {
                    if cfg!(target_os = "linux") && read_block == MIN_READ_BLOCK {
                        8
                    } else {
                        1
                    }
                })
                .max(1);
            per_table.push((active_files, read_block, read_batch));
        }
        #[cfg(unix)]
        let lane_sets = {
            let specs: Vec<UnixLaneSetSpec<'_>> = per_table
                .iter()
                .map(|(active_files, read_block, read_batch)| UnixLaneSetSpec {
                    active_files,
                    read_block: *read_block,
                    read_batch: *read_batch,
                    keepalive_enabled: config.keepalive_ms > 0,
                })
                .collect();
            build_unix_lane_sets::<RealUring>(workers, total_depth, files, &specs)?
        };
        #[cfg(windows)]
        let windows_readers = {
            let mut windows = Vec::with_capacity(per_table.len());
            for _ in &per_table {
                windows.push(windows::Readers::new(files, workers)?);
            }
            windows
        };
        #[cfg(not(unix))]
        {
            let _ = (&config.keepalive_ms, &per_table);
        }
        #[cfg(unix)]
        let mut lane_sets = lane_sets.into_iter();
        #[cfg(windows)]
        let mut windows_readers = windows_readers.into_iter();
        let mut readers = Vec::with_capacity(per_table.len());
        for (_, read_block, _) in per_table {
            #[cfg(unix)]
            let lanes = lane_sets
                .next()
                .expect("one lane set per disk table");
            #[cfg(unix)]
            let keepalive_interval = (config.keepalive_ms > 0
                && lanes.first().is_some_and(UnixLane::has_discard_buffer))
            .then(|| Duration::from_millis(config.keepalive_ms));
            #[cfg(windows)]
            let windows = windows_readers
                .next()
                .expect("one windows reader set per disk table");
            readers.push(Self {
                #[cfg(windows)]
                windows,
                #[cfg(unix)]
                lanes,
                #[cfg(unix)]
                _files: files.to_vec(),
                fragments: Vec::new(),
                reads: Vec::new(),
                read_block,
                #[cfg(unix)]
                keepalive_interval,
                resident_scales: None,
                max_batch_rows: 0,
                batch_reqs: Vec::new(),
                batch_unique_ids: Vec::new(),
                batch_groups: Vec::new(),
                batch_scratch: Vec::new(),
                stats: stats.clone(),
                numa_node: None,
            });
        }
        Ok(readers)
    }

    #[allow(clippy::too_many_arguments)]
    fn from_files_with_alignment_probe(
        files: &[Arc<File>],
        planes: &Planes,
        resident_scales: bool,
        stats: Arc<Stats>,
        workers: usize,
        #[cfg_attr(windows, allow(unused_variables))] total_depth: usize,
        config: DiskConfig,
        align_of: impl Fn(&File) -> usize,
    ) -> Result<Self> {
        let mut readers = Self::from_tables_with_alignment_probe(
            files,
            &[(planes, resident_scales)],
            stats,
            workers,
            total_depth,
            config,
            align_of,
        )?;
        readers
            .pop()
            .ok_or_else(|| "embedding table reader was not constructed".into())
    }

    pub(super) fn workers(&self) -> usize {
        #[cfg(unix)]
        {
            self.lanes.len()
        }
        #[cfg(windows)]
        {
            self.windows.workers()
        }
    }

    /// Preallocate bounded scratch buffers for uncached coalesced multi-lane disk gathers
    /// (`Data::Disk`) so hot-path batches perform zero heap allocations and stay memory-bounded.
    fn enable_batch_scratch(&mut self, max_rows: usize, row_bytes: usize) -> Result<()> {
        if max_rows == 0 || row_bytes == 0 {
            self.max_batch_rows = 0;
            return Ok(());
        }
        let capped = max_rows.min((DISK_BATCH_SCRATCH_MAX_BYTES / row_bytes).max(1));
        let scratch_bytes = capped
            .checked_mul(row_bytes)
            .ok_or("uncached Engram batch scratch size overflow")?;
        self.batch_reqs
            .try_reserve_exact(capped)
            .map_err(|e| format!("uncached Engram batch workspace: {e}"))?;
        self.batch_unique_ids
            .try_reserve_exact(capped)
            .map_err(|e| format!("uncached Engram batch workspace: {e}"))?;
        self.batch_groups
            .try_reserve_exact(capped)
            .map_err(|e| format!("uncached Engram batch workspace: {e}"))?;
        self.batch_scratch
            .try_reserve_exact(scratch_bytes)
            .map_err(|e| format!("uncached Engram batch scratch: {e}"))?;
        self.batch_scratch.resize(scratch_bytes, 0);
        self.max_batch_rows = capped;
        Ok(())
    }

    pub(super) fn is_poisoned(&self) -> bool {
        #[cfg(unix)]
        {
            self.lanes.iter().any(|lane| lane.broken.is_some())
        }
        #[cfg(not(unix))]
        {
            false
        }
    }

    #[cfg(unix)]
    #[cfg_attr(not(test), allow(dead_code))]
    fn can_keepalive(&self) -> bool {
        self.keepalive_interval.is_some()
            && !self.lanes.is_empty()
            && self.lanes[0].broken.is_none()
            && self.lanes[0].has_discard_buffer()
            && !self.lanes[0].discard_targets.is_empty()
    }

    fn time_until_keepalive(&mut self) -> Option<Duration> {
        #[cfg(unix)]
        {
            let interval = self.keepalive_interval?;
            self.lanes
                .first_mut()
                .and_then(|lane| lane.time_until_keepalive(Instant::now(), interval))
        }
        #[cfg(not(unix))]
        {
            let _ = self;
            None
        }
    }

    fn maybe_keepalive(&mut self) -> bool {
        #[cfg(unix)]
        {
            let Some(interval) = self.keepalive_interval else {
                return false;
            };
            let stats = &self.stats;
            self.lanes
                .first_mut()
                .is_some_and(|lane| lane.maybe_keepalive(Instant::now(), interval, stats))
        }
        #[cfg(not(unix))]
        {
            let _ = self;
            false
        }
    }

    fn gather(
        &mut self,
        planes: &Planes,
        ids: &[i64],
        output: &mut [u8],
        priority: GatherPriority,
        preemptible: bool,
    ) -> Result<()> {
        let mut timing = DiskTimings {
            stats: &self.stats,
            plan: 0,
            submit: 0,
            wait: 0,
            complete: 0,
        };
        let begin = Instant::now();
        let read_block = self.read_block;
        self.fragments.clear();
        let mut base = 0;
        for (ordinal, plane) in planes.iter().enumerate() {
            if ordinal == 1 {
                if let Some(scales) = &self.resident_scales {
                    gather_resident_with_priority(
                        scales,
                        plane.row_bytes,
                        ids,
                        &mut output[base..],
                        default_gather_threads(),
                        self.numa_node,
                        priority,
                        preemptible,
                    );
                    base += ids.len() * plane.row_bytes;
                    continue;
                }
            }
            for (row, id) in ids.iter().copied().enumerate() {
                let destination = base + row * plane.row_bytes;
                if id < 0 {
                    output[destination..destination + plane.row_bytes].fill(0);
                    continue;
                }
                let (file, source) = plane
                    .locate_row(id as u64)
                    .ok_or("Engram row exceeds its table")?;
                let mut copied = 0;
                while copied < plane.row_bytes {
                    let address = source + copied as u64;
                    let nbytes = (plane.row_bytes - copied)
                        .min(read_block - (address as usize & (read_block - 1)));
                    self.fragments.push(Fragment {
                        file,
                        source: address,
                        destination: destination + copied,
                        nbytes,
                    });
                    copied += nbytes;
                }
            }
            base += ids.len() * plane.row_bytes;
        }
        self.fragments.sort_unstable_by_key(|f| (f.file, f.source));
        self.reads.clear();
        let block_u64 = read_block as u64;
        let block_mask = !(block_u64 - 1);
        for (i, fragment) in self.fragments.iter().enumerate() {
            let block = fragment.source & block_mask;
            if let Some(read) = self.reads.last_mut().filter(|r| {
                r.file == fragment.file
                    && block <= r.offset + r.nbytes as u64
                    && block + block_u64 <= r.offset + CHUNK as u64
            }) {
                read.nbytes = ((block - read.offset) as usize + read_block).max(read.nbytes);
                read.required = read
                    .required
                    .max((fragment.source - read.offset) as usize + fragment.nbytes);
                read.fragments.end = i + 1;
            } else {
                self.reads.push(Read {
                    file: fragment.file,
                    offset: block,
                    nbytes: read_block,
                    required: (fragment.source - block) as usize + fragment.nbytes,
                    fragments: i..i + 1,
                });
            }
        }
        timing.plan = begin.elapsed().as_nanos() as u64;
        #[cfg(unix)]
        let prev_keepalive_state = self
            .lanes
            .first()
            .map_or(KeepaliveState::Idle, |lane| lane.keepalive_state);
        #[cfg(unix)]
        {
            let output = UnixOutput {
                address: output.as_mut_ptr() as usize,
                len: output.len(),
            };
            if let Some((active_lanes, chunk)) = lane_fanout(self.reads.len(), self.lanes.len()) {
                let fragments = &self.fragments;
                let stats = &self.stats;
                let numa_node = self.numa_node;
                std::thread::scope(|scope| {
                    let (local, helpers) = self.lanes[..active_lanes].split_first_mut().unwrap();
                    let mut jobs = self.reads.chunks(chunk);
                    let first = jobs.next().unwrap();
                    let mut joins = Vec::with_capacity(helpers.len());
                    for (index, (lane, reads)) in helpers.iter_mut().zip(jobs).enumerate() {
                        joins.push(
                            std::thread::Builder::new()
                                .name(format!("flare-table-io-{}", index + 1))
                                .spawn_scoped(scope, move || {
                                    if !crate::numa::pin_current_thread(
                                        numa_node,
                                        "flare-table-io",
                                    ) {
                                        crate::os::unpin_current_thread();
                                    }
                                    lane.gather(reads, fragments, output, stats)
                                })
                                .map_err(|e| format!("start embedding read worker: {e}"))?,
                        );
                    }
                    let mut result = local.gather(first, fragments, output, stats);
                    for worker in joins {
                        let next = worker
                            .join()
                            .unwrap_or_else(|_| Err("embedding read worker panicked".into()));
                        if result.is_ok() {
                            result = next;
                        }
                    }
                    result
                })?;
            } else {
                self.lanes[0].gather(&self.reads, &self.fragments, output, &self.stats)?;
            }
        }
        #[cfg(windows)]
        self.windows
            .gather(&self.reads, &self.fragments, output, &self.stats)?;

        #[cfg(unix)]
        if !self.reads.is_empty() {
            let now = Instant::now();
            let mut previous_file = None;
            for read in &self.reads {
                let file = read.file as u32;
                if previous_file != Some(file) {
                    self.lanes[0].mark_file_activity(file, now);
                    previous_file = Some(file);
                }
            }
            if prev_keepalive_state != KeepaliveState::Idle
                && self.lanes[0].keepalive_state != prev_keepalive_state
            {
                self.lanes[0].next_keepalive_retry = None;
            }
        }

        Ok(())
    }
}

#[inline]
pub(super) fn prefetch_read(ptr: *const u8) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        std::arch::asm!(
            "prfm pldl1keep, [{ptr}]",
            ptr = in(reg) ptr,
            options(nostack, readonly, preserves_flags)
        );
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::x86_64::_mm_prefetch(ptr.cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let _ = ptr;
}

#[inline]
fn prefetch_row(ptr: *const u8, bytes: usize) {
    let mut offset = 0usize;
    while offset < bytes {
        prefetch_read(ptr.wrapping_add(offset));
        offset += 64;
    }
}

fn gather_thread_count(work_items: usize) -> usize {
    if work_items < PARALLEL_GATHER_MIN_ROWS {
        return 1;
    }
    std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
        .clamp(1, MAX_GATHER_THREADS)
        .min(work_items.div_ceil(PARALLEL_GATHER_MIN_ROWS / 2))
}

/// Maximum number of sibling TP lanes coalesced into one batched disk gather.
pub(super) const MAX_COALESCED_LANES: usize = u32::BITS as usize;

/// Per-lane destination slices for coalesced multi-rank Engram gathers.
pub(super) struct LaneOutput<'a> {
    pub(super) weights: &'a mut [u8],
    pub(super) scales: Option<&'a mut [u8]>,
}

#[inline]
fn locate_lane_row(offsets: &[usize], flat_row: usize) -> (usize, usize) {
    for lane in 0..offsets.len() - 1 {
        if flat_row < offsets[lane + 1] {
            return (lane, flat_row - offsets[lane]);
        }
    }
    unreachable!("flat_row out of lane offset bounds")
}

/// The first miss starts a serial disk phase after all cache hits are staged.
/// Keep one timestamp for the batch, not the sum of parallel reader durations.
#[derive(Default)]
struct CachedGatherTiming {
    fetch: Option<(Instant, bool)>,
}

impl CachedGatherTiming {
    fn start_fetch(&mut self, mixed: bool) {
        self.fetch = Some((Instant::now(), mixed));
    }

    fn record(self, stats: &Stats, count: u64, begin: Instant, succeeded: bool) {
        if !succeeded && self.fetch.is_none() {
            return;
        }
        let elapsed = duration_ns_u64(begin.elapsed());
        if let Some((start, mixed)) = self.fetch {
            let outcome = if mixed {
                GatherOutcome::Mixed
            } else {
                GatherOutcome::Disk
            };
            let cache = duration_ns_u64(start.saturating_duration_since(begin)).min(elapsed);
            stats.record_gather(count, outcome, 0, cache, elapsed - cache);
        } else {
            stats.record_gather(count, GatherOutcome::Cache, 0, elapsed, 0);
        }
    }
}

#[inline]
fn duration_ns_u64(duration: std::time::Duration) -> u64 {
    duration.as_nanos().min(u64::MAX as u128) as u64
}

pub(super) struct CachedReader {
    disk: DiskReader,
    cache: RowCache,
    requests: Vec<(i64, usize)>,
    miss_ids: Vec<i64>,
    miss_groups: Vec<(usize, usize)>,
    hit_groups: Vec<(usize, usize, usize)>,
    miss_output: Vec<u8>,
    pending_commit: Option<[usize; 2]>,
    max_rows: usize,
}

#[inline]
fn for_each_prefetched_hit(
    hits: &[(usize, usize, usize)],
    row_bytes: usize,
    mut copy: impl FnMut(&[u8], usize, usize),
) {
    for &(source, _, _) in hits.iter().take(PREFETCH_DISTANCE) {
        prefetch_row(source as *const u8, row_bytes);
    }
    for (index, &(source, begin, end)) in hits.iter().enumerate() {
        if let Some(&(next_source, _, _)) = hits.get(index + PREFETCH_DISTANCE) {
            prefetch_row(next_source as *const u8, row_bytes);
        }
        // SAFETY: `source` addresses one immutable cached row of `row_bytes`
        // bytes while no thread mutates `RowCache`.
        let row = unsafe { std::slice::from_raw_parts(source as *const u8, row_bytes) };
        copy(row, begin, end);
    }
}

fn run_parallel_hit_copy<F>(
    hits: &[(usize, usize, usize)],
    numa_node: Option<u32>,
    copy_slice: F,
) where
    F: Fn(&[(usize, usize, usize)]) + Sync,
{
    let threads = gather_thread_count(hits.len());
    if threads <= 1 {
        copy_slice(hits);
        return;
    }
    let chunk = hits.len().div_ceil(threads);
    std::thread::scope(|scope| {
        let copy_slice = &copy_slice;
        let mut parts = hits.chunks(chunk);
        let first = parts.next().unwrap_or(&[]);
        for part in parts {
            if std::thread::Builder::new()
                .spawn_scoped(scope, move || {
                    if !crate::numa::pin_current_thread(numa_node, "flare-engram-cache-gather") {
                        crate::os::unpin_current_thread();
                    }
                    copy_slice(part);
                })
                .is_err()
            {
                copy_slice(part);
            }
        }
        copy_slice(first);
    });
}

fn copy_cached_hits(
    hits: &[(usize, usize, usize)],
    requests: &[(i64, usize)],
    output: &mut [u8],
    weights: usize,
    scales: usize,
    total_rows: usize,
    numa_node: Option<u32>,
) {
    let scale_base = total_rows * weights;
    let output_base = output.as_mut_ptr() as usize;
    let row_bytes = weights + scales;
    run_parallel_hit_copy(hits, numa_node, |slice| {
        for_each_prefetched_hit(slice, row_bytes, |row, begin, end| {
            for &(_, target) in &requests[begin..end] {
                // SAFETY: Request groups partition `requests` by unique row ID, so each
                // `target` output row is written by at most one thread.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        row.as_ptr(),
                        (output_base + target * weights) as *mut u8,
                        weights,
                    );
                    if scales > 0 {
                        std::ptr::copy_nonoverlapping(
                            row.as_ptr().add(weights),
                            (output_base + scale_base + target * scales) as *mut u8,
                            scales,
                        );
                    }
                }
            }
        });
    });
}

/// Stage cached hits into coalesced per-lane destination buffers.
///
/// # Safety
/// Every active lane in `lane_offsets` must have a valid `destinations[lane].0` weights buffer
/// sized for `(lane_offsets[lane + 1] - lane_offsets[lane]) * weights` bytes, and when
/// `scales > 0`, a valid `destinations[lane].1 == Some(ptr)` scales buffer sized for
/// `(lane_offsets[lane + 1] - lane_offsets[lane]) * scales` bytes. Each `hits` source pointer
/// must remain valid and immutable for `weights + scales` bytes while this call runs, and request
/// groups must partition `requests` by unique row ID so destination rows are pairwise disjoint.
unsafe fn copy_cached_hits_lanes(
    hits: &[(usize, usize, usize)],
    requests: &[(i64, usize)],
    lane_offsets: &[usize],
    destinations: [(usize, Option<usize>); MAX_COALESCED_LANES],
    weights: usize,
    scales: usize,
    numa_node: Option<u32>,
) {
    let row_bytes = weights + scales;
    run_parallel_hit_copy(hits, numa_node, |slice| {
        for_each_prefetched_hit(slice, row_bytes, |cached_row, begin, end| {
            let weights_row = &cached_row[..weights];
            let scales_row = &cached_row[weights..];
            for &(_, flat_row) in &requests[begin..end] {
                let (lane, row_index) = locate_lane_row(lane_offsets, flat_row);
                let (weights_base, scales_base) = destinations[lane];
                // SAFETY: Caller guarantees each lane slice covers its row count and request
                // groups partition `requests` by unique row ID, so every `(lane, row_index)`
                // destination row is written by at most one thread.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        weights_row.as_ptr(),
                        (weights_base + row_index * weights) as *mut u8,
                        weights,
                    );
                    if scales > 0 {
                        let scales_base = scales_base.expect("validated scale lane destination");
                        std::ptr::copy_nonoverlapping(
                            scales_row.as_ptr(),
                            (scales_base + row_index * scales) as *mut u8,
                            scales,
                        );
                    }
                }
            }
        });
    });
}

impl CachedReader {
    pub(crate) fn workspace_bytes(planes: &Planes, max_rows: usize) -> Result<usize> {
        if max_rows == 0 {
            return Err("embedding row cache requires a nonzero gather capacity".into());
        }
        let row_bytes = planes.row_bytes();
        max_rows
            .checked_mul(
                size_of::<(i64, usize)>()
                    + size_of::<i64>()
                    + size_of::<(usize, usize)>()
                    + size_of::<(usize, usize, usize)>()
                    + row_bytes,
            )
            .and_then(|n| n.checked_add(size_of::<Self>()))
            .ok_or_else(|| "embedding row cache workspace size overflow".into())
    }

    pub(crate) fn supports_budget(planes: &Planes, budget: usize, max_rows: usize) -> bool {
        let Ok(workspace) = Self::workspace_bytes(planes, max_rows) else {
            return false;
        };
        let Some(payload_budget) = budget.checked_sub(workspace) else {
            return false;
        };
        let Some(rows) = planes.weights.nbytes.checked_div(planes.weights.row_bytes) else {
            return false;
        };
        RowCache::check_budget(payload_budget, rows, planes.row_bytes()).is_ok()
    }

    fn new(
        disk: DiskReader,
        planes: &Planes,
        budget: usize,
        max_rows: usize,
        mlock_row_cache: bool,
    ) -> Result<Self> {
        let row_bytes = planes.row_bytes();
        let workspace = Self::workspace_bytes(planes, max_rows)?;
        let payload_budget = budget
            .checked_sub(workspace)
            .ok_or("embedding row cache budget cannot hold its bounded miss workspace")?;
        fn allocated<T: Copy>(len: usize, value: T) -> Result<Vec<T>> {
            let mut data = Vec::new();
            data.try_reserve_exact(len)
                .map_err(|e| format!("embedding row cache workspace: {e}"))?;
            data.resize(len, value);
            // Touch the entire workspace at startup, including vectors whose length
            // is cleared after allocation.
            for index in (0..len).step_by((4096 / size_of::<T>()).max(1)) {
                unsafe { data.as_mut_ptr().add(index).write_volatile(data[index]) };
            }
            Ok(data)
        }
        let mut requests = allocated(max_rows, (0i64, 0usize))?;
        let mut miss_ids = allocated(max_rows, 0i64)?;
        let mut miss_groups = allocated(max_rows, (0usize, 0usize))?;
        let mut hit_groups = allocated(max_rows, (0usize, 0usize, 0usize))?;
        requests.clear();
        miss_ids.clear();
        miss_groups.clear();
        hit_groups.clear();
        let miss_output = allocated(max_rows * row_bytes, 0u8)?;
        let cache = if mlock_row_cache {
            RowCache::new_with_mlock(
                payload_budget,
                planes.weights.nbytes / planes.weights.row_bytes,
                row_bytes,
                true,
            )?
        } else {
            RowCache::new(
                payload_budget,
                planes.weights.nbytes / planes.weights.row_bytes,
                row_bytes,
            )?
        };
        let bytes = cache.bytes() + workspace;
        disk.stats
            .capacity_rows
            .fetch_add(cache.capacity() as u64, Ordering::Relaxed);
        disk.stats
            .cache_bytes
            .fetch_add(bytes as u64, Ordering::Relaxed);
        Ok(Self {
            disk,
            cache,
            requests,
            miss_ids,
            miss_groups,
            hit_groups,
            miss_output,
            pending_commit: None,
            max_rows,
        })
    }

    fn clear_pending_commit(&mut self) {
        self.pending_commit = None;
        self.miss_ids.clear();
    }

    fn record_lookup(&mut self, id: i64, hash: u64, begin: usize, end: usize) -> u64 {
        if let Some(payload) = self.cache.get_hashed(id, hash) {
            self.hit_groups
                .push((payload.as_ptr() as usize, begin, end));
            1
        } else {
            self.miss_ids.push(id);
            self.miss_groups.push((begin, end));
            0
        }
    }

    /// Resolve unique runs in sorted `requests` into hit and miss groups while prefetching
    /// candidate cache sets and updating cache usage counters in ascending ID order.
    fn lookup_sorted_requests(&mut self) -> u64 {
        let len = self.requests.len();
        let mut ring = [(0i64, 0u64, 0usize, 0usize); LOOKUP_PREFETCH_DISTANCE];
        let mut head = 0usize;
        let mut pending = 0usize;
        let mut hits = 0u64;
        let mut begin = 0usize;
        while begin < len {
            let id = self.requests[begin].0;
            let mut end = begin + 1;
            while end < len && self.requests[end].0 == id {
                end += 1;
            }
            let hash = RowCache::hash(id);
            self.cache.prefetch_lookup(hash);
            if pending == LOOKUP_PREFETCH_DISTANCE {
                let (old_id, old_hash, old_begin, old_end) = ring[head];
                head = (head + 1) % LOOKUP_PREFETCH_DISTANCE;
                pending -= 1;
                hits += self.record_lookup(old_id, old_hash, old_begin, old_end);
            }
            let tail = (head + pending) % LOOKUP_PREFETCH_DISTANCE;
            ring[tail] = (id, hash, begin, end);
            pending += 1;
            begin = end;
        }
        while pending > 0 {
            let (old_id, old_hash, old_begin, old_end) = ring[head];
            head = (head + 1) % LOOKUP_PREFETCH_DISTANCE;
            pending -= 1;
            hits += self.record_lookup(old_id, old_hash, old_begin, old_end);
        }
        hits
    }

    /// Populate `output` from cached hits and direct-I/O misses without inserting
    /// misses into the row cache yet. Returns `true` when [`Self::commit_misses`]
    /// must insert the fetched misses after the caller signals the consumer.
    fn gather_into_output(
        &mut self,
        planes: &Planes,
        ids: &[i64],
        output: &mut [u8],
        priority: GatherPriority,
        preemptible: bool,
        timing: &mut CachedGatherTiming,
    ) -> Result<bool> {
        self.clear_pending_commit();
        if ids.len() > self.max_rows {
            return Err("embedding gather exceeds the row cache workspace capacity".into());
        }
        let weights = planes.weights.row_bytes;
        let scales = planes.scale_row_bytes();
        let scale_base = ids.len() * weights;
        self.requests.clear();
        self.miss_groups.clear();
        self.hit_groups.clear();
        for (row, &id) in ids.iter().enumerate() {
            if id < 0 {
                output[row * weights..(row + 1) * weights].fill(0);
                if scales > 0 {
                    output[scale_base + row * scales..scale_base + (row + 1) * scales].fill(0);
                }
            } else {
                self.requests.push((id, row));
            }
        }
        self.requests.sort_unstable_by_key(|&(id, _)| id);
        let hits = self.lookup_sorted_requests();
        copy_cached_hits(
            &self.hit_groups,
            &self.requests,
            output,
            weights,
            scales,
            ids.len(),
            self.disk.numa_node,
        );
        self.disk.stats.hits.fetch_add(hits, Ordering::Relaxed);
        self.disk
            .stats
            .misses
            .fetch_add(self.miss_ids.len() as u64, Ordering::Relaxed);
        if self.miss_ids.is_empty() {
            return Ok(false);
        }
        timing.start_fetch(hits > 0);
        let count = self.miss_ids.len();
        if let Err(error) = self.disk.gather(
            planes,
            &self.miss_ids,
            &mut self.miss_output[..count * (weights + scales)],
            priority,
            preemptible,
        ) {
            self.clear_pending_commit();
            return Err(error);
        }
        for (index, &(begin, end)) in self.miss_groups.iter().enumerate() {
            let w = &self.miss_output[index * weights..(index + 1) * weights];
            let s = &self.miss_output
                [count * weights + index * scales..count * weights + (index + 1) * scales];
            for &(_, row) in &self.requests[begin..end] {
                output[row * weights..(row + 1) * weights].copy_from_slice(w);
                if scales > 0 {
                    output[scale_base + row * scales..scale_base + (row + 1) * scales]
                        .copy_from_slice(s);
                }
            }
        }
        self.pending_commit = Some([weights, scales]);
        Ok(true)
    }

    /// Coalesced multi-lane gather: merge all collected TP ranks' unique cache misses into
    /// one `DiskReader::gather` (`io_uring` submission), scatter cache hits and misses
    /// directly into each lane's `(weights, scales)` output slices, and defer
    /// [`Self::commit_misses`] until after the caller signals all collected ranks together.
    fn gather_batch_into_lanes(
        &mut self,
        planes: &Planes,
        lane_ids: &[&[i64]],
        lane_outputs: &mut [LaneOutput<'_>],
        priority: GatherPriority,
        preemptible: bool,
        timing: &mut CachedGatherTiming,
    ) -> Result<bool> {
        self.clear_pending_commit();
        if lane_ids.len() != lane_outputs.len()
            || lane_ids.is_empty()
            || lane_ids.len() > MAX_COALESCED_LANES
        {
            return Err("invalid coalesced Engram batch lane count".into());
        }
        let weights = planes.weights.row_bytes;
        let scales = planes.scale_row_bytes();
        let has_scales = planes.scales.is_some();
        let mut offsets = [0usize; MAX_COALESCED_LANES + 1];
        let mut total_rows = 0usize;
        for (lane, (ids, out)) in lane_ids.iter().zip(lane_outputs.iter()).enumerate() {
            let expected_w = ids
                .len()
                .checked_mul(weights)
                .ok_or("Engram host delivery size overflow")?;
            if out.weights.len() != expected_w {
                return Err("Engram staging size differs from row count".into());
            }
            match (has_scales, out.scales.as_deref()) {
                (true, Some(out_s)) => {
                    let expected_s = ids
                        .len()
                        .checked_mul(scales)
                        .ok_or("Engram host delivery size overflow")?;
                    if out_s.len() != expected_s {
                        return Err("Engram staging size differs from row count".into());
                    }
                }
                (false, None) => {}
                _ => return Err("Engram scale plane differs from destination".into()),
            }
            total_rows = total_rows
                .checked_add(ids.len())
                .ok_or("Engram coalesced batch row count overflow")?;
            offsets[lane + 1] = total_rows;
        }
        if total_rows > self.max_rows {
            return Err("embedding gather exceeds the row cache workspace capacity".into());
        }
        let lane_offsets = &offsets[..=lane_ids.len()];
        self.requests.clear();
        self.miss_groups.clear();
        self.hit_groups.clear();
        for (lane, (ids, out)) in lane_ids.iter().zip(lane_outputs.iter_mut()).enumerate() {
            let base = lane_offsets[lane];
            for (row, &id) in ids.iter().enumerate() {
                if id < 0 {
                    out.weights[row * weights..(row + 1) * weights].fill(0);
                    if let Some(out_s) = out.scales.as_deref_mut() {
                        out_s[row * scales..(row + 1) * scales].fill(0);
                    }
                } else {
                    self.requests.push((id, base + row));
                }
            }
        }
        self.requests.sort_unstable_by_key(|&(id, _)| id);
        let hits = self.lookup_sorted_requests();
        let mut destinations = [(0usize, None); MAX_COALESCED_LANES];
        for (lane, output) in lane_outputs.iter_mut().enumerate() {
            destinations[lane].0 = output.weights.as_mut_ptr() as usize;
            destinations[lane].1 = output
                .scales
                .as_deref_mut()
                .map(|scales| scales.as_mut_ptr() as usize);
        }
        // SAFETY: Validation above confirmed `lane_outputs` lengths match `lane_offsets` row
        // counts and `scales.is_some()` whenever `scales > 0`; `RowCache` is not mutated during
        // the copy and sorted `requests` groups partition destination `(lane, row)` slots.
        unsafe {
            copy_cached_hits_lanes(
                &self.hit_groups,
                &self.requests,
                lane_offsets,
                destinations,
                weights,
                scales,
                self.disk.numa_node,
            );
        }
        self.disk.stats.hits.fetch_add(hits, Ordering::Relaxed);
        self.disk
            .stats
            .misses
            .fetch_add(self.miss_ids.len() as u64, Ordering::Relaxed);
        if self.miss_ids.is_empty() {
            return Ok(false);
        }
        timing.start_fetch(hits > 0);
        let count = self.miss_ids.len();
        if let Err(error) = self.disk.gather(
            planes,
            &self.miss_ids,
            &mut self.miss_output[..count * (weights + scales)],
            priority,
            preemptible,
        ) {
            self.clear_pending_commit();
            return Err(error);
        }
        for (index, &(begin, end)) in self.miss_groups.iter().enumerate() {
            let w = &self.miss_output[index * weights..(index + 1) * weights];
            let s = &self.miss_output
                [count * weights + index * scales..count * weights + (index + 1) * scales];
            for &(_, flat_row) in &self.requests[begin..end] {
                let (lane, row) = locate_lane_row(lane_offsets, flat_row);
                lane_outputs[lane].weights[row * weights..(row + 1) * weights].copy_from_slice(w);
                if scales > 0
                    && let Some(dst_s) = lane_outputs[lane].scales.as_deref_mut()
                {
                    dst_s[row * scales..(row + 1) * scales].copy_from_slice(s);
                }
            }
        }
        self.pending_commit = Some([weights, scales]);
        Ok(true)
    }

    /// Insert misses fetched by the preceding successful [`Self::gather_into_output`]
    /// into the row cache after the staging frame has been signaled.
    fn commit_misses(&mut self) {
        let Some([weights, scales]) = self.pending_commit.take() else {
            self.miss_ids.clear();
            return;
        };
        let count = self.miss_ids.len();
        if count == 0 {
            return;
        }
        let mut added = 0u64;
        let mut evicted = 0u64;
        let mut upcoming = [(0i64, 0u64); LOOKUP_PREFETCH_DISTANCE];
        for index in 0..count.min(LOOKUP_PREFETCH_DISTANCE) {
            let id = self.miss_ids[index];
            let hash = RowCache::hash(id);
            self.cache.prefetch_sets(hash);
            upcoming[index] = (id, hash);
        }
        for index in 0..count {
            let slot = index % LOOKUP_PREFETCH_DISTANCE;
            let (id, hash) = upcoming[slot];
            let next_index = index + LOOKUP_PREFETCH_DISTANCE;
            if next_index < count {
                let next_id = self.miss_ids[next_index];
                let next_hash = RowCache::hash(next_id);
                self.cache.prefetch_sets(next_hash);
                upcoming[slot] = (next_id, next_hash);
            }
            let w = &self.miss_output[index * weights..(index + 1) * weights];
            let s = &self.miss_output
                [count * weights + index * scales..count * weights + (index + 1) * scales];
            // Only complete successful disk gathers enter the immutable cache.
            let inserted = self.cache.insert_hashed(id, hash, w, s);
            added += u64::from(inserted.added);
            evicted += u64::from(inserted.evicted);
        }
        self.miss_ids.clear();
        self.disk
            .stats
            .resident_rows
            .fetch_add(added, Ordering::Relaxed);
        self.disk
            .stats
            .evictions
            .fetch_add(evicted, Ordering::Relaxed);
    }

    fn warm(&mut self, planes: &Planes, ids: &[i64]) -> Result<usize> {
        self.clear_pending_commit();
        let weights = planes.weights.row_bytes;
        let scales = planes.scale_row_bytes();
        let limit = planes.weights.nbytes / weights;
        let mut total_loaded = 0usize;
        for chunk in ids.chunks(self.max_rows) {
            self.miss_ids.clear();
            for &id in chunk {
                if id >= 0 && (id as usize) < limit {
                    self.miss_ids.push(id);
                }
            }
            if self.miss_ids.is_empty() {
                continue;
            }
            self.miss_ids.sort_unstable();
            self.miss_ids.dedup();
            let mut misses = 0usize;
            for index in 0..self.miss_ids.len() {
                let id = self.miss_ids[index];
                if !self.cache.pin_if_present(id) {
                    self.miss_ids[misses] = id;
                    misses += 1;
                }
            }
            self.miss_ids.truncate(misses);
            if self.miss_ids.is_empty() {
                continue;
            }
            let count = self.miss_ids.len();
            if let Err(error) = self.disk.gather(
                planes,
                &self.miss_ids,
                &mut self.miss_output[..count * (weights + scales)],
                GatherPriority {
                    sequence: u64::MAX,
                    layer: u32::MAX,
                },
                true,
            ) {
                self.miss_ids.clear();
                return Err(error);
            }
            let mut added = 0u64;
            let mut evicted = 0u64;
            for (index, &id) in self.miss_ids.iter().enumerate() {
                let w = &self.miss_output[index * weights..(index + 1) * weights];
                let s = &self.miss_output
                    [count * weights + index * scales..count * weights + (index + 1) * scales];
                let inserted = self.cache.insert_advisory(id, w, s);
                added += u64::from(inserted.added);
                evicted += u64::from(inserted.evicted);
            }
            self.miss_ids.clear();
            self.disk
                .stats
                .resident_rows
                .fetch_add(added, Ordering::Relaxed);
            self.disk
                .stats
                .evictions
                .fetch_add(evicted, Ordering::Relaxed);
            self.disk
                .stats
                .prefetch_rows_loaded
                .fetch_add(count as u64, Ordering::Relaxed);
            total_loaded += count;
        }
        Ok(total_loaded)
    }

    fn is_poisoned(&self) -> bool {
        self.disk.is_poisoned()
    }
}

enum Data {
    Disk(DiskReader),
    Ram(Arc<Resident>, Option<Arc<Resident>>),
    Cached(Box<CachedReader>),
}

/// Threads a gather of `bytes` may use, capped by the configured `max_threads`.
fn gather_threads(bytes: usize, max_threads: usize) -> usize {
    (bytes / GATHER_BYTES_PER_THREAD).clamp(1, max_threads.max(1))
}

/// Chronological urgency key for CPU gather dispatch across Engram layers and TP ranks.
/// Lower `(sequence, layer)` always preempts higher `(sequence, layer)`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Ord, PartialOrd)]
struct GatherPriority {
    sequence: u64,
    layer: u32,
}

const PREEMPT_SLICE_ROWS: usize = 24_576;

struct PriorityDispatchState {
    held: bool,
    next_ticket: u64,
    waiters: Vec<(GatherPriority, u64)>,
}

struct PriorityDispatchLock {
    state: std::sync::Mutex<PriorityDispatchState>,
    wake: std::sync::Condvar,
    waiter_count: std::sync::atomic::AtomicUsize,
}

struct PriorityDispatchGuard<'a> {
    lock: &'a PriorityDispatchLock,
}

impl Drop for PriorityDispatchGuard<'_> {
    fn drop(&mut self) {
        let mut state = self.lock.state.lock().unwrap_or_else(|e| e.into_inner());
        state.held = false;
        if !state.waiters.is_empty() {
            self.lock.wake.notify_all();
        }
    }
}

impl PriorityDispatchLock {
    fn new() -> Self {
        Self {
            state: std::sync::Mutex::new(PriorityDispatchState {
                held: false,
                next_ticket: 0,
                waiters: Vec::with_capacity(8),
            }),
            wake: std::sync::Condvar::new(),
            waiter_count: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    fn acquire(&self, priority: GatherPriority) -> PriorityDispatchGuard<'_> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !state.held && state.waiters.is_empty() {
            state.held = true;
            return PriorityDispatchGuard { lock: self };
        }
        let ticket = state.next_ticket;
        state.next_ticket = state.next_ticket.wrapping_add(1);
        let me = (priority, ticket);
        state.waiters.push(me);
        self.waiter_count
            .store(state.waiters.len(), Ordering::Release);
        while state.held || state.waiters.iter().copied().min() != Some(me) {
            state = self.wake.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        if let Some(pos) = state.waiters.iter().position(|&entry| entry == me) {
            state.waiters.swap_remove(pos);
        }
        self.waiter_count
            .store(state.waiters.len(), Ordering::Release);
        state.held = true;
        PriorityDispatchGuard { lock: self }
    }

    #[inline]
    fn has_higher_priority_waiter(&self, priority: GatherPriority) -> bool {
        if self.waiter_count.load(Ordering::Acquire) == 0 {
            return false;
        }
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.waiters.iter().any(|&(waiter, _)| waiter < priority)
    }
}

struct GatherJob {
    data: *const u8,
    data_len: usize,
    scales: *const u8,
    scales_len: usize,
    ids: *const i64,
    ids_len: usize,
    output: *mut u8,
    out_scales: *mut u8,
    row_bytes: usize,
    scale_row_bytes: usize,
    threads: usize,
    generation: u64,
    shutdown: bool,
}
// SAFETY: Pointers inside GatherJob reference caller-owned slices whose lifetime strictly outlives
// the dispatch barrier (`remaining == 0`) before `GatherPool::run` returns.
unsafe impl Send for GatherJob {}
unsafe impl Sync for GatherJob {}

struct GatherShared {
    job: std::sync::Mutex<GatherJob>,
    wake: std::sync::Condvar,
    remaining: std::sync::atomic::AtomicUsize,
    panicked: std::sync::atomic::AtomicBool,
}

struct GatherPool {
    dispatch_lock: PriorityDispatchLock,
    shared: Arc<GatherShared>,
    workers: usize,
    handles: Vec<std::thread::JoinHandle<()>>,
}

impl Drop for GatherPool {
    fn drop(&mut self) {
        if self.handles.is_empty() {
            return;
        }
        {
            let mut job = self.shared.job.lock().unwrap_or_else(|e| e.into_inner());
            job.shutdown = true;
            job.generation = job.generation.wrapping_add(1);
            self.shared.wake.notify_all();
        }
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

impl GatherPool {
    fn global() -> &'static Self {
        static POOL: std::sync::OnceLock<GatherPool> = std::sync::OnceLock::new();
        POOL.get_or_init(|| {
            Self::new_with_workers(default_gather_threads().saturating_sub(1), None)
        })
    }

    fn for_node(numa_node: Option<u32>) -> &'static Self {
        #[cfg(target_os = "linux")]
        if let Some(node) = numa_node
            && let Some(slot) = {
                static NODE_POOLS: [std::sync::OnceLock<GatherPool>; 16] =
                    [const { std::sync::OnceLock::new() }; 16];
                NODE_POOLS.get(node as usize)
            }
            && crate::numa::is_strict_numa_subset(node)
        {
            return slot.get_or_init(|| {
                let workers = crate::numa::domain_cpu_count(Some(node))
                    .clamp(1, MAX_GATHER_THREADS)
                    .saturating_sub(1);
                Self::new_with_workers(workers, Some(node))
            });
        }
        #[cfg(not(target_os = "linux"))]
        let _ = numa_node;
        Self::global()
    }

    fn new_with_workers(workers: usize, numa_node: Option<u32>) -> Self {
        let shared = Arc::new(GatherShared {
            job: std::sync::Mutex::new(GatherJob {
                data: std::ptr::null(),
                data_len: 0,
                scales: std::ptr::null(),
                scales_len: 0,
                ids: std::ptr::null(),
                ids_len: 0,
                output: std::ptr::null_mut(),
                out_scales: std::ptr::null_mut(),
                row_bytes: 0,
                scale_row_bytes: 0,
                threads: 0,
                generation: 0,
                shutdown: false,
            }),
            wake: std::sync::Condvar::new(),
            remaining: std::sync::atomic::AtomicUsize::new(0),
            panicked: std::sync::atomic::AtomicBool::new(false),
        });
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            let worker_id = handles.len();
            let s = shared.clone();
            if let Ok(handle) = std::thread::Builder::new()
                .name(match numa_node {
                    Some(node) => format!("flare-gather-n{node}-{}", worker_id + 1),
                    None => format!("flare-gather-{}", worker_id + 1),
                })
                .spawn(move || {
                    if !crate::numa::pin_current_thread(numa_node, "flare-gather") {
                        crate::os::unpin_current_thread();
                    }
                    let mut seen = 0u64;
                    loop {
                        let (
                            data,
                            data_len,
                            scales,
                            scales_len,
                            ids,
                            ids_len,
                            output,
                            out_scales,
                            row_bytes,
                            scale_row_bytes,
                            threads,
                        ) = {
                            let mut guard = s.job.lock().unwrap_or_else(|e| e.into_inner());
                            while guard.generation == seen && !guard.shutdown {
                                guard = s.wake.wait(guard).unwrap_or_else(|e| e.into_inner());
                            }
                            if guard.shutdown {
                                break;
                            }
                            seen = guard.generation;
                            (
                                guard.data,
                                guard.data_len,
                                guard.scales,
                                guard.scales_len,
                                guard.ids,
                                guard.ids_len,
                                guard.output,
                                guard.out_scales,
                                guard.row_bytes,
                                guard.scale_row_bytes,
                                guard.threads,
                            )
                        };
                        let chunk_idx = worker_id + 1;
                        if chunk_idx < threads {
                            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                let rows_per = ids_len.div_ceil(threads);
                                let start = chunk_idx * rows_per;
                                if start < ids_len {
                                    let end = (start + rows_per).min(ids_len);
                                    unsafe {
                                        let data_slice = std::slice::from_raw_parts(data, data_len);
                                        let ids_slice =
                                            std::slice::from_raw_parts(ids.add(start), end - start);
                                        let out_slice = std::slice::from_raw_parts_mut(
                                            output.add(start * row_bytes),
                                            (end - start) * row_bytes,
                                        );
                                        if !scales.is_null() {
                                            let scales_slice =
                                                std::slice::from_raw_parts(scales, scales_len);
                                            let out_scales_slice = std::slice::from_raw_parts_mut(
                                                out_scales.add(start * scale_row_bytes),
                                                (end - start) * scale_row_bytes,
                                            );
                                            copy_rows_fused(
                                                data_slice,
                                                row_bytes,
                                                scales_slice,
                                                scale_row_bytes,
                                                ids_slice,
                                                out_slice,
                                                out_scales_slice,
                                            );
                                        } else {
                                            copy_rows(data_slice, row_bytes, ids_slice, out_slice);
                                        }
                                    }
                                }
                            }));
                            if res.is_err() {
                                s.panicked.store(true, Ordering::Release);
                            }
                            s.remaining.fetch_sub(1, Ordering::Release);
                        }
                    }
                })
            {
                handles.push(handle);
            }
        }
        let spawned = handles.len();
        GatherPool {
            dispatch_lock: PriorityDispatchLock::new(),
            shared,
            workers: spawned,
            handles,
        }
    }

    fn dispatch_slice(
        &self,
        data: &[u8],
        row_bytes: usize,
        ids: &[i64],
        output: &mut [u8],
        threads: usize,
    ) {
        if ids.is_empty() {
            return;
        }
        let rows_per = ids.len().div_ceil(threads);
        let active_chunks = ids.len().div_ceil(rows_per);
        if active_chunks <= 1 {
            copy_rows(data, row_bytes, ids, output);
            return;
        }
        let worker_chunks = active_chunks - 1;
        self.shared.panicked.store(false, Ordering::Release);
        self.shared.remaining.store(worker_chunks, Ordering::Release);
        {
            let mut job = self.shared.job.lock().unwrap_or_else(|e| e.into_inner());
            job.data = data.as_ptr();
            job.data_len = data.len();
            job.scales = std::ptr::null();
            job.scales_len = 0;
            job.ids = ids.as_ptr();
            job.ids_len = ids.len();
            job.output = output.as_mut_ptr();
            job.out_scales = std::ptr::null_mut();
            job.row_bytes = row_bytes;
            job.scale_row_bytes = 0;
            job.threads = active_chunks;
            job.generation = job.generation.wrapping_add(1);
            self.shared.wake.notify_all();
        }
        let end0 = rows_per.min(ids.len());
        let local_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            copy_rows(data, row_bytes, &ids[..end0], &mut output[..end0 * row_bytes]);
        }));
        let mut spins = 0u32;
        while self.shared.remaining.load(Ordering::Acquire) != 0 {
            if spins < 4096 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                std::thread::yield_now();
            }
        }
        if let Err(payload) = local_res {
            std::panic::resume_unwind(payload);
        }
        if self.shared.panicked.load(Ordering::Acquire) {
            panic!("engram gather worker panicked");
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_fused_slice(
        &self,
        weights: &[u8],
        weight_row_bytes: usize,
        scales: &[u8],
        scale_row_bytes: usize,
        ids: &[i64],
        out_weights: &mut [u8],
        out_scales: &mut [u8],
        threads: usize,
    ) {
        if ids.is_empty() {
            return;
        }
        let rows_per = ids.len().div_ceil(threads);
        let active_chunks = ids.len().div_ceil(rows_per);
        if active_chunks <= 1 {
            copy_rows_fused(
                weights,
                weight_row_bytes,
                scales,
                scale_row_bytes,
                ids,
                out_weights,
                out_scales,
            );
            return;
        }
        let worker_chunks = active_chunks - 1;
        self.shared.panicked.store(false, Ordering::Release);
        self.shared.remaining.store(worker_chunks, Ordering::Release);
        {
            let mut job = self.shared.job.lock().unwrap_or_else(|e| e.into_inner());
            job.data = weights.as_ptr();
            job.data_len = weights.len();
            job.scales = scales.as_ptr();
            job.scales_len = scales.len();
            job.ids = ids.as_ptr();
            job.ids_len = ids.len();
            job.output = out_weights.as_mut_ptr();
            job.out_scales = out_scales.as_mut_ptr();
            job.row_bytes = weight_row_bytes;
            job.scale_row_bytes = scale_row_bytes;
            job.threads = active_chunks;
            job.generation = job.generation.wrapping_add(1);
            self.shared.wake.notify_all();
        }
        let end0 = rows_per.min(ids.len());
        let local_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            copy_rows_fused(
                weights,
                weight_row_bytes,
                scales,
                scale_row_bytes,
                &ids[..end0],
                &mut out_weights[..end0 * weight_row_bytes],
                &mut out_scales[..end0 * scale_row_bytes],
            );
        }));
        let mut spins = 0u32;
        while self.shared.remaining.load(Ordering::Acquire) != 0 {
            if spins < 4096 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                std::thread::yield_now();
            }
        }
        if let Err(payload) = local_res {
            std::panic::resume_unwind(payload);
        }
        if self.shared.panicked.load(Ordering::Acquire) {
            panic!("engram gather worker panicked");
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        data: &[u8],
        row_bytes: usize,
        ids: &[i64],
        output: &mut [u8],
        threads: usize,
        priority: GatherPriority,
        preemptible: bool,
    ) {
        if ids.is_empty() {
            return;
        }
        let threads = threads.min(self.workers + 1);
        if threads <= 1 || ids.len() <= 1 {
            copy_rows(data, row_bytes, ids, output);
            return;
        }
        let slice_rows = if preemptible && ids.len() > PREEMPT_SLICE_ROWS {
            PREEMPT_SLICE_ROWS
        } else {
            ids.len()
        };
        let mut dispatch = self.dispatch_lock.acquire(priority);
        let mut offset = 0usize;
        while offset < ids.len() {
            if offset > 0 && self.dispatch_lock.has_higher_priority_waiter(priority) {
                drop(dispatch);
                dispatch = self.dispatch_lock.acquire(priority);
            }
            let end = (offset + slice_rows).min(ids.len());
            self.dispatch_slice(
                data,
                row_bytes,
                &ids[offset..end],
                &mut output[offset * row_bytes..end * row_bytes],
                threads,
            );
            offset = end;
        }
        drop(dispatch);
    }

    #[allow(clippy::too_many_arguments)]
    fn run_fused(
        &self,
        weights: &[u8],
        weight_row_bytes: usize,
        scales: &[u8],
        scale_row_bytes: usize,
        ids: &[i64],
        out_weights: &mut [u8],
        out_scales: &mut [u8],
        threads: usize,
        priority: GatherPriority,
        preemptible: bool,
    ) {
        if ids.is_empty() {
            return;
        }
        let threads = threads.min(self.workers + 1);
        if threads <= 1 || ids.len() <= 1 {
            copy_rows_fused(
                weights,
                weight_row_bytes,
                scales,
                scale_row_bytes,
                ids,
                out_weights,
                out_scales,
            );
            return;
        }
        let slice_rows = if preemptible && ids.len() > PREEMPT_SLICE_ROWS {
            PREEMPT_SLICE_ROWS
        } else {
            ids.len()
        };
        let mut dispatch = self.dispatch_lock.acquire(priority);
        let mut offset = 0usize;
        while offset < ids.len() {
            if offset > 0 && self.dispatch_lock.has_higher_priority_waiter(priority) {
                drop(dispatch);
                dispatch = self.dispatch_lock.acquire(priority);
            }
            let end = (offset + slice_rows).min(ids.len());
            self.dispatch_fused_slice(
                weights,
                weight_row_bytes,
                scales,
                scale_row_bytes,
                &ids[offset..end],
                &mut out_weights[offset * weight_row_bytes..end * weight_row_bytes],
                &mut out_scales[offset * scale_row_bytes..end * scale_row_bytes],
                threads,
            );
            offset = end;
        }
        drop(dispatch);
    }
}

#[inline(always)]
unsafe fn prefetch_id_row(base: *const u8, row_bytes: usize, id: i64) {
    if id >= 0 {
        let ptr = unsafe { base.add(id as usize * row_bytes) };
        if row_bytes == 256 {
            prefetch_read(ptr);
            prefetch_read(unsafe { ptr.add(64) });
            prefetch_read(unsafe { ptr.add(128) });
            prefetch_read(unsafe { ptr.add(192) });
        } else {
            prefetch_row(ptr, row_bytes);
        }
    }
}

fn copy_rows(data: &[u8], row_bytes: usize, ids: &[i64], output: &mut [u8]) {
    let base = data.as_ptr();
    let prefetch_init = ids.len().min(PREFETCH_DISTANCE);
    for &id in &ids[..prefetch_init] {
        // SAFETY: Every nonnegative ID in `ids` was validated against the plane extent.
        unsafe { prefetch_id_row(base, row_bytes, id) };
    }
    for (row, &id) in ids.iter().enumerate() {
        if let Some(&next_id) = ids.get(row + PREFETCH_DISTANCE) {
            // SAFETY: Every nonnegative ID in `ids` was validated against the plane extent.
            unsafe { prefetch_id_row(base, row_bytes, next_id) };
        }
        let target = &mut output[row * row_bytes..(row + 1) * row_bytes];
        if id < 0 {
            target.fill(0);
        } else {
            let start = id as usize * row_bytes;
            target.copy_from_slice(&data[start..start + row_bytes]);
        }
    }
}

fn copy_rows_fused(
    weights: &[u8],
    weight_row_bytes: usize,
    scales: &[u8],
    scale_row_bytes: usize,
    ids: &[i64],
    out_weights: &mut [u8],
    out_scales: &mut [u8],
) {
    let w_base = weights.as_ptr();
    let s_base = scales.as_ptr();
    let prefetch_init = ids.len().min(PREFETCH_DISTANCE);
    for &id in &ids[..prefetch_init] {
        // SAFETY: Every nonnegative ID in `ids` was validated against both plane extents.
        unsafe {
            prefetch_id_row(w_base, weight_row_bytes, id);
            prefetch_id_row(s_base, scale_row_bytes, id);
        }
    }
    for (row, &id) in ids.iter().enumerate() {
        if let Some(&next_id) = ids.get(row + PREFETCH_DISTANCE) {
            // SAFETY: Every nonnegative ID in `ids` was validated against both plane extents.
            unsafe {
                prefetch_id_row(w_base, weight_row_bytes, next_id);
                prefetch_id_row(s_base, scale_row_bytes, next_id);
            }
        }
        let w_target = &mut out_weights[row * weight_row_bytes..(row + 1) * weight_row_bytes];
        let s_target = &mut out_scales[row * scale_row_bytes..(row + 1) * scale_row_bytes];
        if id < 0 {
            w_target.fill(0);
            s_target.fill(0);
        } else {
            let idx = id as usize;
            let w_start = idx * weight_row_bytes;
            let s_start = idx * scale_row_bytes;
            w_target.copy_from_slice(&weights[w_start..w_start + weight_row_bytes]);
            s_target.copy_from_slice(&scales[s_start..s_start + scale_row_bytes]);
        }
    }
}

#[cfg(test)]
fn gather_resident_slice(data: &[u8], row_bytes: usize, ids: &[i64], output: &mut [u8]) {
    copy_rows(data, row_bytes, ids, output);
}

#[allow(clippy::too_many_arguments)]
fn gather_resident_with_priority(
    data: &Resident,
    row_bytes: usize,
    ids: &[i64],
    output: &mut [u8],
    max_threads: usize,
    numa_node: Option<u32>,
    priority: GatherPriority,
    preemptible: bool,
) {
    let data = data.bytes();
    let output = &mut output[..ids.len() * row_bytes];
    let threads = gather_threads(output.len(), max_threads);
    if threads > 1 {
        GatherPool::for_node(numa_node)
            .run(data, row_bytes, ids, output, threads, priority, preemptible);
        return;
    }
    copy_rows(data, row_bytes, ids, output);
}

#[allow(clippy::too_many_arguments)]
fn gather_resident_pair_slices(
    weights: &Resident,
    weight_row_bytes: usize,
    scales: &Resident,
    scale_row_bytes: usize,
    ids: &[i64],
    out_weights: &mut [u8],
    out_scales: &mut [u8],
    max_threads: usize,
    numa_node: Option<u32>,
    priority: GatherPriority,
    preemptible: bool,
) {
    let threads = gather_threads(out_weights.len() + out_scales.len(), max_threads);
    if threads > 1 {
        GatherPool::for_node(numa_node).run_fused(
            weights.bytes(),
            weight_row_bytes,
            scales.bytes(),
            scale_row_bytes,
            ids,
            out_weights,
            out_scales,
            threads,
            priority,
            preemptible,
        );
        return;
    }
    copy_rows_fused(
        weights.bytes(),
        weight_row_bytes,
        scales.bytes(),
        scale_row_bytes,
        ids,
        out_weights,
        out_scales,
    );
}

#[allow(clippy::too_many_arguments)]
fn gather_resident_pair(
    weights: &Resident,
    weight_row_bytes: usize,
    scales: &Resident,
    scale_row_bytes: usize,
    ids: &[i64],
    output: &mut [u8],
    max_threads: usize,
    numa_node: Option<u32>,
    priority: GatherPriority,
    preemptible: bool,
) {
    let weight_bytes = ids.len() * weight_row_bytes;
    let scale_bytes = ids.len() * scale_row_bytes;
    let (out_weights, rest) = output.split_at_mut(weight_bytes);
    let out_scales = &mut rest[..scale_bytes];
    gather_resident_pair_slices(
        weights,
        weight_row_bytes,
        scales,
        scale_row_bytes,
        ids,
        out_weights,
        out_scales,
        max_threads,
        numa_node,
        priority,
        preemptible,
    );
}

pub(super) fn validate_row_ids(planes: &Planes, ids: &[i64]) -> Result<()> {
    for plane in planes.iter() {
        if ids
            .iter()
            .any(|id| *id < -1 || (*id >= 0 && *id as usize >= plane.nbytes / plane.row_bytes))
        {
            return Err("Engram row exceeds its table".into());
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RowCacheInit {
    Disabled,
    Immediate(usize),
    Deferred,
}

#[cfg(test)]
impl RowCacheInit {
    fn from_budget(cache_bytes: usize) -> Self {
        if cache_bytes == 0 {
            Self::Disabled
        } else {
            Self::Immediate(cache_bytes)
        }
    }
}

pub(crate) struct Reader {
    data: Data,
    stats: Arc<Stats>,
    gather_threads: usize,
    numa_node: Option<u32>,
    priority_layer: u32,
    preemptible: bool,
}
impl Reader {
    #[cfg(test)]
    pub(super) fn open(
        path: &Path,
        planes: &Planes,
        resident: bool,
        cache_bytes: usize,
        max_rows: usize,
        stats: Arc<Stats>,
    ) -> Result<Self> {
        Self::from_files(
            &[Arc::new(open_file(path)?)],
            planes,
            resident,
            cache_bytes,
            max_rows,
            stats,
            1,
            false,
        )
        .map(|reader| reader.with_gather_threads(4))
    }
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub fn from_files(
        files: &[Arc<File>],
        planes: &Planes,
        resident: bool,
        cache_bytes: usize,
        max_rows: usize,
        stats: Arc<Stats>,
        workers: usize,
        resident_scales: bool,
    ) -> Result<Self> {
        Self::from_files_impl(
            files,
            planes,
            resident,
            RowCacheInit::from_budget(cache_bytes),
            max_rows,
            stats,
            workers,
            resident_scales,
            DEFAULT_DISK_DEPTH,
            ThpAdvice::Default,
            MAX_LOAD_READERS,
            None,
            None,
            None,
            None,
            #[cfg(target_os = "linux")]
            None,
            None,
            DiskConfig::disabled(),
            None,
        )
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn from_files_with_depth(
        files: &[Arc<File>],
        planes: &Planes,
        resident: bool,
        cache_bytes: usize,
        max_rows: usize,
        stats: Arc<Stats>,
        workers: usize,
        resident_scales: bool,
        total_depth: usize,
    ) -> Result<Self> {
        Self::from_files_impl(
            files,
            planes,
            resident,
            RowCacheInit::from_budget(cache_bytes),
            max_rows,
            stats,
            workers,
            resident_scales,
            total_depth,
            ThpAdvice::Default,
            MAX_LOAD_READERS,
            None,
            None,
            None,
            None,
            #[cfg(target_os = "linux")]
            None,
            None,
            DiskConfig::disabled(),
            None,
        )
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn from_files_with_disk_config(
        files: &[Arc<File>],
        planes: &Planes,
        resident: bool,
        cache_bytes: usize,
        max_rows: usize,
        stats: Arc<Stats>,
        workers: usize,
        resident_scales: bool,
        disk_config: DiskConfig,
    ) -> Result<Self> {
        Self::from_files_impl(
            files,
            planes,
            resident,
            RowCacheInit::from_budget(cache_bytes),
            max_rows,
            stats,
            workers,
            resident_scales,
            DEFAULT_DISK_DEPTH,
            ThpAdvice::Default,
            MAX_LOAD_READERS,
            None,
            None,
            None,
            None,
            #[cfg(target_os = "linux")]
            None,
            None,
            disk_config,
            None,
        )
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn from_files_with_progress_cancel(
        files: &[Arc<File>],
        planes: &Planes,
        resident: bool,
        row_cache: RowCacheInit,
        max_rows: usize,
        stats: Arc<Stats>,
        workers: usize,
        resident_scales: bool,
        thp: ThpAdvice,
        load_readers: usize,
        budget: Option<&LoaderBudget>,
        progress_phase: Option<&Phase>,
        progress_bytes: Option<&std::sync::atomic::AtomicU64>,
        cancel: Option<&std::sync::atomic::AtomicBool>,
        #[cfg(target_os = "linux")] sharing: Option<&super::SharedResident>,
    ) -> Result<Self> {
        Self::from_files_with_progress_cancel_on_node(
            files,
            planes,
            resident,
            row_cache,
            max_rows,
            stats,
            workers,
            resident_scales,
            thp,
            load_readers,
            budget,
            progress_phase,
            progress_bytes,
            cancel,
            #[cfg(target_os = "linux")]
            sharing,
            None,
            DiskConfig::disabled(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn from_files_with_progress_cancel_on_node(
        files: &[Arc<File>],
        planes: &Planes,
        resident: bool,
        row_cache: RowCacheInit,
        max_rows: usize,
        stats: Arc<Stats>,
        workers: usize,
        resident_scales: bool,
        thp: ThpAdvice,
        load_readers: usize,
        budget: Option<&LoaderBudget>,
        progress_phase: Option<&Phase>,
        progress_bytes: Option<&std::sync::atomic::AtomicU64>,
        cancel: Option<&std::sync::atomic::AtomicBool>,
        #[cfg(target_os = "linux")] sharing: Option<&super::SharedResident>,
        numa_node: Option<u32>,
        disk_config: DiskConfig,
    ) -> Result<Self> {
        Self::from_files_impl(
            files,
            planes,
            resident,
            row_cache,
            max_rows,
            stats,
            workers,
            resident_scales,
            DEFAULT_DISK_DEPTH,
            thp,
            load_readers,
            budget,
            progress_phase,
            progress_bytes,
            cancel,
            #[cfg(target_os = "linux")]
            sharing,
            numa_node,
            disk_config,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn from_files_with_prebuilt_disk_on_node(
        files: &[Arc<File>],
        planes: &Planes,
        resident: bool,
        row_cache: RowCacheInit,
        max_rows: usize,
        stats: Arc<Stats>,
        workers: usize,
        resident_scales: bool,
        thp: ThpAdvice,
        load_readers: usize,
        budget: Option<&LoaderBudget>,
        progress_phase: Option<&Phase>,
        progress_bytes: Option<&std::sync::atomic::AtomicU64>,
        cancel: Option<&std::sync::atomic::AtomicBool>,
        #[cfg(target_os = "linux")] sharing: Option<&super::SharedResident>,
        numa_node: Option<u32>,
        disk_config: DiskConfig,
        prebuilt_disk: Option<DiskReader>,
    ) -> Result<Self> {
        Self::from_files_impl(
            files,
            planes,
            resident,
            row_cache,
            max_rows,
            stats,
            workers,
            resident_scales,
            DEFAULT_DISK_DEPTH,
            thp,
            load_readers,
            budget,
            progress_phase,
            progress_bytes,
            cancel,
            #[cfg(target_os = "linux")]
            sharing,
            numa_node,
            disk_config,
            prebuilt_disk,
        )
    }

    pub(super) fn build_disk_readers_for_tables(
        files: &[Arc<File>],
        table_specs: &[(&Planes, bool, bool)],
        stats: Arc<Stats>,
        workers: usize,
        disk_config: DiskConfig,
    ) -> Result<Vec<Option<DiskReader>>> {
        let mut output: Vec<Option<DiskReader>> = Vec::with_capacity(table_specs.len());
        let mut disk_indices = Vec::new();
        let mut disk_inputs = Vec::new();
        for (idx, &(planes, table_ram, table_resident_scales)) in table_specs.iter().enumerate() {
            output.push(None);
            if !table_ram {
                disk_indices.push(idx);
                disk_inputs.push((planes, table_resident_scales));
            }
        }
        let disks = DiskReader::from_tables_with_config(
            files,
            &disk_inputs,
            stats,
            workers,
            DEFAULT_DISK_DEPTH,
            disk_config,
        )?;
        for (idx, disk) in disk_indices.into_iter().zip(disks) {
            output[idx] = Some(disk);
        }
        Ok(output)
    }

    #[allow(clippy::too_many_arguments)]
    fn from_files_impl(
        files: &[Arc<File>],
        planes: &Planes,
        resident: bool,
        row_cache: RowCacheInit,
        max_rows: usize,
        stats: Arc<Stats>,
        workers: usize,
        resident_scales: bool,
        total_depth: usize,
        thp: ThpAdvice,
        load_readers: usize,
        budget: Option<&LoaderBudget>,
        progress_phase: Option<&Phase>,
        progress_bytes: Option<&std::sync::atomic::AtomicU64>,
        cancel: Option<&std::sync::atomic::AtomicBool>,
        #[cfg(target_os = "linux")] sharing: Option<&super::SharedResident>,
        numa_node: Option<u32>,
        disk_config: DiskConfig,
        prebuilt_disk: Option<DiskReader>,
    ) -> Result<Self> {
        if resident && !matches!(row_cache, RowCacheInit::Disabled) {
            return Err("embedding row cache requires disk table storage".into());
        }
        if planes
            .iter()
            .flat_map(|plane| &plane.segments)
            .any(|seg| seg.file >= files.len())
        {
            return Err("embedding plane references an unknown file".into());
        }
        let load_readers = load_readers.clamp(1, MAX_LOAD_READERS);
        let data = if resident {
            if let Some(scale_plane) = &planes.scales {
                // Load weights and scales planes concurrently while respecting the shared
                // aggregate loader concurrency budget.
                let plane_readers = (load_readers / 2).max(1);
                let local_cancel = std::sync::atomic::AtomicBool::new(false);
                let cancel = cancel.unwrap_or(&local_cancel);
                let first_failure = std::sync::OnceLock::new();
                let load_plane = |plane: &Plane, name| {
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        Resident::load_plane_cancel_on_node(
                            files,
                            plane,
                            thp,
                            plane_readers,
                            budget,
                            progress_phase,
                            progress_bytes,
                            Some(cancel),
                            #[cfg(target_os = "linux")]
                            sharing,
                            numa_node,
                        )
                    }))
                    .unwrap_or_else(|_| {
                        Err(format!("resident Engram {name} loader panicked").into())
                    });
                    if result.is_err() {
                        first_failure.get_or_init(|| name);
                        cancel.store(true, Ordering::Release);
                    }
                    result
                };
                let (weights, scales) = std::thread::scope(|scope| -> Result<_> {
                    let scale_handle = std::thread::Builder::new()
                        .name("flare-table-scales".into())
                        .spawn_scoped(scope, || {
                            crate::numa::pin_current_thread(numa_node, "flare-table-scales");
                            load_plane(scale_plane, "scales")
                        })
                        .map_err(|e| {
                            // A spawn failure must cancel the weights plane
                            // and every sibling loader before the scope joins.
                            cancel.store(true, Ordering::Release);
                            format!("start resident Engram scales loader: {e}")
                        })?;
                    let weights = load_plane(&planes.weights, "weights");
                    let scales = scale_handle
                        .join()
                        .map_err(|_| "resident Engram scales loader panicked")?;
                    // Report the originating failure rather than a sibling
                    // interrupted by its cancellation; the plane that failed on
                    // its own merits is the origin, with first registration as
                    // the tie-breaker when both failed independently.
                    let self_failed = |result: &Result<Resident>| {
                        result
                            .as_ref()
                            .err()
                            .is_some_and(|error| !is_load_cancelled(error))
                    };
                    let report_scales = if self_failed(&scales) != self_failed(&weights) {
                        self_failed(&scales)
                    } else {
                        first_failure.get() == Some(&"scales")
                    };
                    if report_scales {
                        let scales = scales?;
                        Ok((weights?, scales))
                    } else {
                        Ok((weights?, scales?))
                    }
                })?;
                Data::Ram(Arc::new(weights), Some(Arc::new(scales)))
            } else {
                let weights = Resident::load_plane_cancel_on_node(
                    files,
                    &planes.weights,
                    thp,
                    load_readers,
                    budget,
                    progress_phase,
                    progress_bytes,
                    cancel,
                    #[cfg(target_os = "linux")]
                    sharing,
                    numa_node,
                )
                .map_err(|error| {
                    // A weights-only table must cancel sibling tables and rank
                    // groups as soon as it fails, not only when its handle is
                    // joined by the coordinator.
                    if let Some(flag) = cancel {
                        flag.store(true, Ordering::Release);
                    }
                    error
                })?;
                Data::Ram(Arc::new(weights), None)
            }
        } else {
            let mut disk = match prebuilt_disk {
                Some(disk) => disk,
                None => DiskReader::from_files_with_config(
                    files,
                    planes,
                    resident_scales,
                    stats.clone(),
                    workers,
                    total_depth,
                    disk_config,
                )?,
            };
            disk.numa_node = numa_node;
            if resident_scales {
                if let Some(scale_plane) = &planes.scales {
                    disk.resident_scales = Some(Resident::load_plane_cancel_on_node(
                        files,
                        scale_plane,
                        thp,
                        load_readers,
                        budget,
                        progress_phase,
                        progress_bytes,
                        cancel,
                        #[cfg(target_os = "linux")]
                        None,
                        numa_node,
                    )?);
                    stats.resident_scale_bytes.fetch_add(
                        scale_plane.resident_bytes()? as u64,
                        Ordering::Relaxed,
                    );
                }
            }
            match row_cache {
                RowCacheInit::Immediate(cache_bytes) => Data::Cached(Box::new(CachedReader::new(
                    disk,
                    planes,
                    cache_bytes,
                    max_rows,
                    disk_config.mlock_row_cache,
                )?)),
                RowCacheInit::Deferred => Data::Disk(disk),
                RowCacheInit::Disabled => {
                    disk.enable_batch_scratch(max_rows, planes.row_bytes())?;
                    Data::Disk(disk)
                }
            }
        };
        Ok(Self {
            data,
            stats,
            gather_threads: default_gather_threads(),
            numa_node,
            priority_layer: 0,
            preemptible: false,
        })
    }

    pub(super) fn into_cached(
        self,
        planes: &Planes,
        budget: usize,
        max_rows: usize,
        mlock_row_cache: bool,
    ) -> Result<Self> {
        let Self {
            data,
            stats,
            gather_threads,
            numa_node,
            priority_layer,
            preemptible,
        } = self;
        let Data::Disk(disk) = data else {
            return Err(match data {
                Data::Ram(_, _) => "embedding row cache requires disk table storage".into(),
                Data::Cached(_) => "embedding row cache is already installed".into(),
                Data::Disk(_) => unreachable!(),
            });
        };
        if budget == 0 {
            return Err("embedding row cache requires a nonzero budget".into());
        }
        let _pin = crate::numa::pin_scope(numa_node, "flare-engram-cache");
        let cached = CachedReader::new(disk, planes, budget, max_rows, mlock_row_cache)?;
        Ok(Self {
            data: Data::Cached(Box::new(cached)),
            stats,
            gather_threads,
            numa_node,
            priority_layer,
            preemptible,
        })
    }

    pub fn with_gather_threads(mut self, threads: usize) -> Self {
        self.gather_threads = threads.max(1);
        self
    }

    pub(super) fn with_numa_node(mut self, numa_node: Option<u32>) -> Self {
        self.numa_node = numa_node;
        match &mut self.data {
            Data::Disk(disk) => disk.numa_node = numa_node,
            Data::Cached(cached) => cached.disk.numa_node = numa_node,
            Data::Ram(_, _) => {}
        }
        self
    }

    pub fn with_priority_layer(mut self, layer: u32, preemptible: bool) -> Self {
        self.priority_layer = layer;
        self.preemptible = preemptible;
        self
    }

    pub(super) fn gather_threads(&self) -> usize {
        self.gather_threads
    }

    pub(super) fn ram_planes(&self) -> Option<(&Arc<Resident>, Option<&Arc<Resident>>)> {
        match &self.data {
            Data::Ram(weights, scales) => Some((weights, scales.as_ref())),
            Data::Disk(_) | Data::Cached(_) => None,
        }
    }

    pub(super) fn has_row_cache(&self) -> bool {
        matches!(self.data, Data::Cached(_))
    }

    pub(super) fn row_cache_bytes(&self) -> u64 {
        match &self.data {
            Data::Cached(cached) => cached.cache.bytes() as u64,
            Data::Ram(_, _) | Data::Disk(_) => 0,
        }
    }

    pub(super) fn has_resident_disk_scales(&self) -> bool {
        match &self.data {
            Data::Disk(disk) => disk.resident_scales.is_some(),
            Data::Cached(cached) => cached.disk.resident_scales.is_some(),
            Data::Ram(_, _) => false,
        }
    }

    pub(super) fn disk_workers(&self) -> usize {
        match &self.data {
            Data::Disk(disk) => disk.workers(),
            Data::Cached(cached) => cached.disk.workers(),
            Data::Ram(_, _) => 0,
        }
    }

    pub(super) fn time_until_keepalive(&mut self) -> Option<Duration> {
        match &mut self.data {
            Data::Disk(disk) => disk.time_until_keepalive(),
            Data::Cached(cached) => cached.disk.time_until_keepalive(),
            Data::Ram(_, _) => None,
        }
    }

    pub(super) fn maybe_keepalive(&mut self) -> bool {
        match &mut self.data {
            Data::Disk(disk) => disk.maybe_keepalive(),
            Data::Cached(cached) => cached.disk.maybe_keepalive(),
            Data::Ram(_, _) => false,
        }
    }

    pub(super) fn resident(
        weights: Arc<Resident>,
        scales: Option<Arc<Resident>>,
        stats: Arc<Stats>,
    ) -> Self {
        Self {
            data: Data::Ram(weights, scales),
            stats,
            gather_threads: default_gather_threads(),
            numa_node: None,
            priority_layer: 0,
            preemptible: false,
        }
    }

    pub(super) fn is_poisoned(&self) -> bool {
        match &self.data {
            Data::Disk(reader) => reader.is_poisoned(),
            Data::Cached(reader) => reader.is_poisoned(),
            Data::Ram(_, _) => false,
        }
    }

    pub(super) fn max_warm_rows(&self) -> usize {
        match &self.data {
            Data::Cached(reader) => reader.max_rows,
            Data::Disk(_) | Data::Ram(_, _) => usize::MAX,
        }
    }

    /// Maximum total rows across all lanes in one coalesced multi-rank gather batch.
    pub(super) fn max_batch_rows(&self) -> usize {
        match &self.data {
            Data::Cached(reader) => reader.max_rows,
            Data::Disk(reader) => reader.max_batch_rows,
            Data::Ram(_, _) => usize::MAX,
        }
    }

    #[cfg(test)]
    pub fn gather(&mut self, planes: &Planes, ids: &[i64], output: &mut [u8]) -> Result<()> {
        if self.gather_into_output(planes, ids, output)? {
            self.commit_misses();
        }
        Ok(())
    }

    /// Gather rows into `output` without inserting row-cache misses yet.
    /// Records pre-signal staging duration in `flare_engram_gather_nanoseconds_total`;
    /// call [`Self::commit_misses`] after signaling the consumer when this returns `Ok(true)`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn gather_into_output(
        &mut self,
        planes: &Planes,
        ids: &[i64],
        output: &mut [u8],
    ) -> Result<bool> {
        self.gather_into_output_with_sequence(planes, ids, output, 0)
    }

    /// Gather rows for execution step `sequence`, prioritizing lower `(sequence, layer)`
    /// requests when multiple TP ranks / layers contend on `GatherPool`.
    pub fn gather_into_output_with_sequence(
        &mut self,
        planes: &Planes,
        ids: &[i64],
        output: &mut [u8],
        sequence: u64,
    ) -> Result<bool> {
        self.clear_pending_commit();
        if ids.len().checked_mul(planes.row_bytes()) != Some(output.len()) {
            return Err("Engram staging size differs from row count".into());
        }
        validate_row_ids(planes, ids)?;
        let begin = Instant::now();
        let priority = GatherPriority {
            sequence,
            layer: self.priority_layer,
        };
        match &mut self.data {
            Data::Disk(reader) => {
                let result = reader
                    .gather(planes, ids, output, priority, self.preemptible)
                    .map(|()| false);
                let has_disk_rows = !reader.fragments.is_empty();
                let elapsed = duration_ns_u64(begin.elapsed());
                if has_disk_rows {
                    self.stats
                        .record_gather(1, GatherOutcome::Disk, 0, 0, elapsed);
                } else {
                    self.stats
                        .record_gather(1, GatherOutcome::Ram, elapsed, 0, 0);
                }
                result
            }
            Data::Cached(reader) => {
                let mut timing = CachedGatherTiming::default();
                let result = reader.gather_into_output(
                    planes, ids, output, priority, self.preemptible, &mut timing,
                );
                timing.record(&self.stats, 1, begin, result.is_ok());
                result
            }
            Data::Ram(weights, scales) => {
                if planes.scales.is_some() != scales.is_some() {
                    return Err("Engram scale plane differs from resident storage".into());
                }
                if let (Some(scale_plane), Some(scale_data)) = (&planes.scales, scales) {
                    gather_resident_pair(
                        weights,
                        planes.weights.row_bytes,
                        scale_data,
                        scale_plane.row_bytes,
                        ids,
                        output,
                        self.gather_threads,
                        self.numa_node,
                        priority,
                        self.preemptible,
                    );
                } else {
                    gather_resident_with_priority(
                        weights,
                        planes.weights.row_bytes,
                        ids,
                        output,
                        self.gather_threads,
                        self.numa_node,
                        priority,
                        self.preemptible,
                    );
                }
                let elapsed = duration_ns_u64(begin.elapsed());
                self.stats
                    .record_gather(1, GatherOutcome::Ram, elapsed, 0, 0);
                Ok(false)
            }
        }
    }

    /// Gather RAM-resident rows directly into separate `(out_weights, out_scales)` destinations
    /// (zero-double-copy `MAPPED_HOST` fast path).
    pub(super) fn gather_resident_split_with_sequence(
        &mut self,
        planes: &Planes,
        ids: &[i64],
        out_weights: &mut [u8],
        out_scales: Option<&mut [u8]>,
        sequence: u64,
    ) -> Result<bool> {
        self.clear_pending_commit();
        let Data::Ram(weights, scales) = &self.data else {
            return Err("direct split Engram gather requires RAM-resident tables".into());
        };
        let expected_w = ids
            .len()
            .checked_mul(planes.weights.row_bytes)
            .ok_or("Engram host delivery size overflow")?;
        if out_weights.len() != expected_w {
            return Err("Engram staging size differs from row count".into());
        }
        validate_row_ids(planes, ids)?;
        let begin = Instant::now();
        let priority = GatherPriority {
            sequence,
            layer: self.priority_layer,
        };
        match (&planes.scales, scales, out_scales) {
            (Some(scale_plane), Some(scale_data), Some(out_s)) => {
                let expected_s = ids
                    .len()
                    .checked_mul(scale_plane.row_bytes)
                    .ok_or("Engram host delivery size overflow")?;
                if out_s.len() != expected_s {
                    return Err("Engram staging size differs from row count".into());
                }
                gather_resident_pair_slices(
                    weights,
                    planes.weights.row_bytes,
                    scale_data,
                    scale_plane.row_bytes,
                    ids,
                    out_weights,
                    out_s,
                    self.gather_threads,
                    self.numa_node,
                    priority,
                    self.preemptible,
                );
            }
            (None, None, None) => {
                gather_resident_with_priority(
                    weights,
                    planes.weights.row_bytes,
                    ids,
                    out_weights,
                    self.gather_threads,
                    self.numa_node,
                    priority,
                    self.preemptible,
                );
            }
            _ => {
                return Err("Engram scale plane differs from resident storage".into());
            }
        }
        let elapsed = duration_ns_u64(begin.elapsed());
        self.stats
            .record_gather(1, GatherOutcome::Ram, elapsed, 0, 0);
        Ok(false)
    }

    /// Coalesced multi-lane gather: merge all collected TP ranks' unique disk misses into
    /// one `DiskReader::gather` (`io_uring` submission) and scatter directly into each
    /// rank's `(weights, scales)` output slices.
    pub(super) fn gather_batch_into_lanes(
        &mut self,
        planes: &Planes,
        lane_ids: &[&[i64]],
        lane_outputs: &mut [LaneOutput<'_>],
        sequence: u64,
    ) -> Result<bool> {
        self.clear_pending_commit();
        if lane_ids.len() != lane_outputs.len()
            || lane_ids.is_empty()
            || lane_ids.len() > MAX_COALESCED_LANES
        {
            return Err("invalid coalesced Engram batch lane count".into());
        }
        for ids in lane_ids {
            validate_row_ids(planes, ids)?;
        }
        let lanes = lane_ids.len() as u64;
        let begin = Instant::now();
        let priority = GatherPriority {
            sequence,
            layer: self.priority_layer,
        };
        match &mut self.data {
            Data::Cached(reader) => {
                let mut timing = CachedGatherTiming::default();
                let result = reader.gather_batch_into_lanes(
                    planes, lane_ids, lane_outputs, priority, self.preemptible, &mut timing,
                );
                timing.record(&self.stats, lanes, begin, result.is_ok());
                result
            }
            Data::Disk(disk) => {
                let weights = planes.weights.row_bytes;
                let scales = planes.scale_row_bytes();
                let has_scales = planes.scales.is_some();
                let mut offsets = [0usize; MAX_COALESCED_LANES + 1];
                let mut total_rows = 0usize;
                for (lane, (ids, out)) in lane_ids.iter().zip(lane_outputs.iter()).enumerate() {
                    let expected_w = ids
                        .len()
                        .checked_mul(weights)
                        .ok_or("Engram host delivery size overflow")?;
                    if out.weights.len() != expected_w {
                        return Err("Engram staging size differs from row count".into());
                    }
                    match (has_scales, out.scales.as_deref()) {
                        (true, Some(out_s)) => {
                            let expected_s = ids
                                .len()
                                .checked_mul(scales)
                                .ok_or("Engram host delivery size overflow")?;
                            if out_s.len() != expected_s {
                                return Err("Engram staging size differs from row count".into());
                            }
                        }
                        (false, None) => {}
                        _ => return Err("Engram scale plane differs from destination".into()),
                    }
                    total_rows = total_rows
                        .checked_add(ids.len())
                        .ok_or("Engram coalesced batch row count overflow")?;
                    offsets[lane + 1] = total_rows;
                }
                if total_rows > disk.max_batch_rows {
                    return Err(
                        "Engram coalesced batch exceeds bounded disk scratch capacity".into(),
                    );
                }
                let lane_offsets = &offsets[..=lane_ids.len()];
                disk.batch_reqs.clear();
                for (lane, (ids, out)) in lane_ids.iter().zip(lane_outputs.iter_mut()).enumerate()
                {
                    let base = lane_offsets[lane];
                    for (row, &id) in ids.iter().enumerate() {
                        if id < 0 {
                            out.weights[row * weights..(row + 1) * weights].fill(0);
                            if let Some(out_s) = out.scales.as_deref_mut() {
                                out_s[row * scales..(row + 1) * scales].fill(0);
                            }
                        } else {
                            disk.batch_reqs.push((id, base + row));
                        }
                    }
                }
                let has_disk_rows = !disk.batch_reqs.is_empty();
                let result = if has_disk_rows {
                    disk.batch_reqs.sort_unstable_by_key(|&(id, _)| id);
                    disk.batch_unique_ids.clear();
                    disk.batch_groups.clear();
                    let mut start = 0;
                    while start < disk.batch_reqs.len() {
                        let id = disk.batch_reqs[start].0;
                        let end = start
                            + disk.batch_reqs[start..]
                                .partition_point(|&(next, _)| next == id);
                        disk.batch_unique_ids.push(id);
                        disk.batch_groups.push((start, end));
                        start = end;
                    }
                    let count = disk.batch_unique_ids.len();
                    let needed = count * (weights + scales);
                    // Take scratch buffers out temporarily so `disk.gather` can borrow `&mut DiskReader`,
                    // then restore them before returning so their preallocated capacity is preserved.
                    let unique_ids = std::mem::take(&mut disk.batch_unique_ids);
                    let mut scratch = std::mem::take(&mut disk.batch_scratch);
                    let gather_res = disk.gather(
                        planes,
                        &unique_ids,
                        &mut scratch[..needed],
                        priority,
                        self.preemptible,
                    );
                    disk.batch_unique_ids = unique_ids;
                    let res = gather_res.map(|()| {
                        for (index, &(g_start, g_end)) in disk.batch_groups.iter().enumerate() {
                            let w = &scratch[index * weights..(index + 1) * weights];
                            let s = &scratch[count * weights + index * scales
                                ..count * weights + (index + 1) * scales];
                            for &(_, flat_row) in &disk.batch_reqs[g_start..g_end] {
                                let (lane, row) = locate_lane_row(lane_offsets, flat_row);
                                lane_outputs[lane].weights[row * weights..(row + 1) * weights]
                                    .copy_from_slice(w);
                                if scales > 0
                                    && let Some(dst_s) = lane_outputs[lane].scales.as_deref_mut()
                                {
                                    dst_s[row * scales..(row + 1) * scales].copy_from_slice(s);
                                }
                            }
                        }
                    });
                    disk.batch_scratch = scratch;
                    res.map(|()| false)
                } else {
                    Ok(false)
                };
                let elapsed = duration_ns_u64(begin.elapsed());
                if has_disk_rows {
                    self.stats
                        .record_gather(lanes, GatherOutcome::Disk, 0, 0, elapsed);
                } else {
                    self.stats
                        .record_gather(lanes, GatherOutcome::Ram, elapsed, 0, 0);
                }
                result
            }
            Data::Ram(weights_data, scales_data) => {
                if planes.scales.is_some() != scales_data.is_some() {
                    return Err("Engram scale plane differs from resident storage".into());
                }
                let weights = planes.weights.row_bytes;
                for (ids, out) in lane_ids.iter().zip(lane_outputs.iter_mut()) {
                    let expected_w = ids
                        .len()
                        .checked_mul(weights)
                        .ok_or("Engram host delivery size overflow")?;
                    if out.weights.len() != expected_w {
                        return Err("Engram staging size differs from row count".into());
                    }
                    match (&planes.scales, scales_data.as_ref(), out.scales.as_deref_mut()) {
                        (Some(scale_plane), Some(scale_data), Some(out_s)) => {
                            let expected_s = ids
                                .len()
                                .checked_mul(scale_plane.row_bytes)
                                .ok_or("Engram host delivery size overflow")?;
                            if out_s.len() != expected_s {
                                return Err("Engram staging size differs from row count".into());
                            }
                            gather_resident_pair_slices(
                                weights_data,
                                weights,
                                scale_data,
                                scale_plane.row_bytes,
                                ids,
                                out.weights,
                                out_s,
                                self.gather_threads,
                                self.numa_node,
                                priority,
                                self.preemptible,
                            );
                        }
                        (None, None, None) => {
                            gather_resident_with_priority(
                                weights_data,
                                weights,
                                ids,
                                out.weights,
                                self.gather_threads,
                                self.numa_node,
                                priority,
                                self.preemptible,
                            );
                        }
                        _ => {
                            return Err("Engram scale plane differs from resident storage".into());
                        }
                    }
                }
                let elapsed = duration_ns_u64(begin.elapsed());
                self.stats
                    .record_gather(lanes, GatherOutcome::Ram, elapsed, 0, 0);
                Ok(false)
            }
        }
    }

    /// Fetch missing advisory row IDs into the host row cache without staging GPU output.
    pub fn warm(&mut self, planes: &Planes, ids: &[i64]) -> Result<usize> {
        let Data::Cached(reader) = &mut self.data else {
            return Ok(0);
        };
        match reader.warm(planes, ids) {
            Ok(loaded) => Ok(loaded),
            Err(error) => {
                self.stats.prefetch_errors.fetch_add(1, Ordering::Relaxed);
                Err(error)
            }
        }
    }

    pub fn clear_pending_commit(&mut self) {
        if let Data::Cached(reader) = &mut self.data {
            reader.clear_pending_commit();
        }
    }

    /// Insert misses fetched by the preceding successful [`Self::gather_into_output`]
    /// into the host row cache without adding to `flare_engram_gather_nanoseconds_total`.
    pub fn commit_misses(&mut self) {
        if let Data::Cached(reader) = &mut self.data {
            reader.commit_misses();
        }
    }

    #[cfg(test)]
    pub(super) fn truncate_cache_payload_for_test(&mut self) {
        if let Data::Cached(reader) = &mut self.data {
            reader.cache.truncate_payload_for_test();
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn preferred_load_error_prefers_real_failures_over_cancellation() {
        use super::preferred_load_error;
        let cancelled: crate::Error = LOAD_CANCELLED.into();
        let disk: crate::Error = "resident Engram read at 0: Input/output error".into();
        let mut first: Option<crate::Error> = None;
        preferred_load_error(&mut first, cancelled);
        preferred_load_error(&mut first, disk.clone());
        assert_eq!(
            first.unwrap().to_string(),
            "resident Engram read at 0: Input/output error"
        );
        let mut first: Option<crate::Error> = None;
        preferred_load_error(&mut first, disk);
        preferred_load_error(&mut first, LOAD_CANCELLED.into());
        assert_eq!(
            first.unwrap().to_string(),
            "resident Engram read at 0: Input/output error"
        );
    }

    #[cfg(target_os = "linux")]
    mod shared_process {
        use super::*;
        use std::{
            io::Read,
            os::unix::{
                fs::{DirBuilderExt, MetadataExt},
                net::UnixListener,
            },
            process::{Child, Command, Stdio},
            time::{Duration, Instant, SystemTime},
        };

        // These variables select a child test harness role. Serving never reads them.
        const CHILD_DIRECTORY: &str = "FLARE_TEST_SHARED_EMBEDDING_DIRECTORY";
        const CHILD_ID: &str = "FLARE_TEST_SHARED_EMBEDDING_CHILD";
        const TIMEOUT: Duration = Duration::from_secs(15);

        struct Fixture {
            path: std::path::PathBuf,
        }

        impl Fixture {
            fn new() -> Self {
                let timestamp = SystemTime::now()
                    .duration_since(SystemTime::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos();
                let path =
                    Path::new("/tmp").join(format!("fl-{:x}-{timestamp:x}", std::process::id()));
                std::fs::DirBuilder::new()
                    .mode(0o700)
                    .create(&path)
                    .unwrap();
                let mut bytes = vec![42; 2 * BLOCK];
                bytes[BLOCK..].fill(17);
                std::fs::write(path.join("core"), bytes).unwrap();
                Self { path }
            }
        }

        impl Drop for Fixture {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.path);
            }
        }

        fn inputs(path: &Path) -> (Vec<Arc<File>>, Planes, super::super::super::SharedResident) {
            let files = vec![Arc::new(File::open(path.join("core")).unwrap())];
            let planes = Planes::two(
                Plane::single(0, 0, 32, 8),
                Plane::single(0, BLOCK as u64, 16, 4),
            );
            let sharing = super::super::super::SharedResident::new(path, [37; 32]).unwrap();
            (files, planes, sharing)
        }

        fn load(path: &Path) -> (Reader, String) {
            let (files, planes, sharing) = inputs(path);
            let mut reader = Reader::from_files_with_progress_cancel(
                &files,
                &planes,
                true,
                RowCacheInit::Disabled,
                3,
                Arc::default(),
                1,
                false,
                ThpAdvice::Default,
                2,
                None,
                None,
                None,
                None,
                Some(&sharing),
            )
            .unwrap();
            let mut bytes = [0; 24];
            reader.gather(&planes, &[0, 2], &mut bytes).unwrap();
            assert_eq!(&bytes[..16], &[42; 16]);
            assert_eq!(&bytes[16..], &[17; 8]);
            let Data::Ram(weights, Some(scales)) = &reader.data else {
                panic!("expected resident weight and scale planes");
            };
            let identity = [weights, scales].map(|plane| {
                let metadata = plane
                    .file
                    .as_ref()
                    .expect("memfd-backed plane")
                    .metadata()
                    .unwrap();
                (metadata.dev(), metadata.ino())
            });
            assert_ne!(identity[0], identity[1]);
            (reader, format!("{identity:?}"))
        }

        fn start(path: &Path, id: &str) -> Child {
            let name = concat!(
                module_path!(),
                "::independent_replicas_share_after_publisher_exit"
            )
            .strip_prefix(concat!(env!("CARGO_CRATE_NAME"), "::"))
            .unwrap();
            Command::new(std::env::current_exe().unwrap())
                .args(["--exact", name])
                .env(CHILD_DIRECTORY, path)
                .env(CHILD_ID, id)
                .stdin(Stdio::piped())
                .spawn()
                .unwrap()
        }

        fn ready(path: &Path, id: &str, child: &mut Child) -> String {
            let deadline = Instant::now() + TIMEOUT;
            loop {
                match std::fs::read_to_string(path.join(id)) {
                    Ok(identity) => return identity,
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                    Err(error) => panic!("read replica result: {error}"),
                }
                assert!(child.try_wait().unwrap().is_none(), "replica {id} exited");
                assert!(Instant::now() < deadline, "replica {id} did not attach");
                std::thread::sleep(Duration::from_millis(10));
            }
        }

        #[derive(Default)]
        struct ObservedReplicas {
            generations: Vec<String>,
            mapped: [usize; 3],
        }

        impl ObservedReplicas {
            fn transition(&mut self, replica: usize, identity: Option<&str>) {
                let before = self.projection();
                let action = if let Some(identity) = identity {
                    let generation = self.generations.iter().position(|known| known == identity);
                    self.mapped[replica] = if let Some(index) = generation {
                        index + 1
                    } else {
                        self.generations.push(identity.to_owned());
                        self.generations.len()
                    };
                    1
                } else {
                    self.mapped[replica] = 0;
                    2
                };
                println!(
                    "SHARED_RESIDENT_EDGE [{before:?}, [{action}, {}, 0], {:?}]",
                    replica + 1,
                    self.projection()
                );
            }

            fn projection(&self) -> [usize; 4] {
                let [first, second, replacement] = self.mapped;
                [self.generations.len(), first, second, replacement]
            }
        }

        #[test]
        fn independent_replicas_share_after_publisher_exit() {
            if let Some(path) = std::env::var_os(CHILD_DIRECTORY) {
                let path = Path::new(&path);
                let id = std::env::var(CHILD_ID).unwrap();
                let deadline = Instant::now() + TIMEOUT;
                while !path.join("start").exists() {
                    assert!(Instant::now() < deadline, "missing replica start signal");
                    std::thread::sleep(Duration::from_millis(10));
                }
                let (reader, identity) = load(path);
                let result = path.join(format!("{id}.tmp"));
                std::fs::write(&result, identity).unwrap();
                std::fs::rename(result, path.join(id)).unwrap();
                let _ = std::io::stdin().read(&mut [0]);
                drop(reader);
                return;
            }

            let fixture = Fixture::new();
            let mut observed = ObservedReplicas::default();
            let mut first = start(&fixture.path, "first");
            std::fs::write(fixture.path.join("start"), []).unwrap();
            let identity = ready(&fixture.path, "first", &mut first);
            observed.transition(0, Some(&identity));
            let mut second = start(&fixture.path, "second");
            let second_identity = ready(&fixture.path, "second", &mut second);
            observed.transition(1, Some(&second_identity));
            assert_eq!(identity, second_identity);

            first.kill().unwrap();
            assert!(!first.wait().unwrap().success());
            observed.transition(0, None);
            let mut replacement = start(&fixture.path, "replacement");
            let replacement_identity = ready(&fixture.path, "replacement", &mut replacement);
            observed.transition(2, Some(&replacement_identity));
            assert_eq!(identity, replacement_identity);
            assert!(second.try_wait().unwrap().is_none());
            drop(replacement.stdin.take());
            assert!(replacement.wait().unwrap().success());
            observed.transition(2, None);
            drop(second.stdin.take());
            assert!(second.wait().unwrap().success());
            observed.transition(1, None);
        }

        #[test]
        fn concurrent_cold_replicas_share_both_planes() {
            let fixture = Fixture::new();
            let mut first = start(&fixture.path, "first");
            let mut second = start(&fixture.path, "second");
            std::fs::write(fixture.path.join("start"), []).unwrap();
            let identity = ready(&fixture.path, "first", &mut first);
            assert_eq!(identity, ready(&fixture.path, "second", &mut second));

            drop(first.stdin.take());
            drop(second.stdin.take());
            assert!(first.wait().unwrap().success());
            assert!(second.wait().unwrap().success());
        }

        #[test]
        fn stalled_peer_allows_reuse_but_never_a_duplicate_table() {
            let fixture = Fixture::new();
            let (files, planes, sharing) = inputs(&fixture.path);
            let directory = sharing.plane(&files, &planes.weights, None).unwrap();
            // The unresponsive socket sorts before real publishers.
            let stalled = UnixListener::bind(directory.path().join("0.sock")).unwrap();
            assert!(matches!(directory.discover(None), Err(error) if
                matches!(error.kind(), std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock)));
            drop(directory);
            drop(stalled);

            let (owner, identity) = load(&fixture.path);
            let directory = sharing.plane(&files, &planes.weights, None).unwrap();
            let stalled = UnixListener::bind(directory.path().join("0.sock")).unwrap();
            drop(directory);
            let (_follower, follower_identity) = load(&fixture.path);
            assert_eq!(follower_identity, identity);
            drop((stalled, owner));
        }

        #[test]
        fn peer_exit_during_descriptor_exchange_allows_population() {
            let fixture = Fixture::new();
            let (files, planes, sharing) = inputs(&fixture.path);
            let directory = sharing.plane(&files, &planes.weights, None).unwrap();
            let path = directory.path().join("departing.sock");
            let listener = UnixListener::bind(&path).unwrap();
            std::thread::scope(|scope| {
                scope.spawn(move || {
                    let (stream, _) = listener.accept().unwrap();
                    drop(listener);
                    drop(stream);
                });
                assert!(directory.discover(None).unwrap().is_none());
            });
            assert!(!path.exists());
        }

        #[test]
        fn unsealed_published_plane_is_rejected() {
            let fixture = Fixture::new();
            let (files, planes, sharing) = inputs(&fixture.path);
            let directory = sharing.plane(&files, &planes.weights, None).unwrap();
            // Publish an unsealed file of exactly the plane's resident extent
            // so the seal check is the only rejection reason: a mutation that
            // bypasses the guard must be caught by the guard itself, not by
            // the extent validation that follows it.
            let unsealed = File::create(fixture.path.join("unsealed-plane")).unwrap();
            unsealed
                .set_len(planes.weights.resident_bytes().unwrap() as u64)
                .unwrap();
            let _bad_publication = directory.publish(&unsealed).unwrap();
            drop(directory);
            let result = Reader::from_files_with_progress_cancel(
                &files,
                &planes,
                true,
                RowCacheInit::Disabled,
                3,
                Arc::default(),
                1,
                false,
                ThpAdvice::Default,
                2,
                None,
                None,
                None,
                None,
                Some(&sharing),
            );
            assert!(
                matches!(result, Err(error) if error.to_string().contains("immutable size and contents")),
                "shared descriptor must be rejected by the immutable seal check"
            );
        }

        #[test]
        fn partially_sealed_published_plane_is_rejected() {
            use std::os::fd::FromRawFd;
            let fixture = Fixture::new();
            let (files, planes, sharing) = inputs(&fixture.path);
            let directory = sharing.plane(&files, &planes.weights, None).unwrap();
            // A memfd sealed with everything except F_SEAL_WRITE: fcntl
            // F_GET_SEALS succeeds, so this rejection can only come from the
            // seal-bit arm rather than the fcntl-error arm that the unsealed
            // publication exercises.
            let descriptor = unsafe {
                libc::memfd_create(
                    c"helios-partial-seal-test".as_ptr(),
                    libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
                )
            };
            assert!(descriptor >= 0);
            let partial = unsafe { File::from_raw_fd(descriptor) };
            partial
                .set_len(planes.weights.resident_bytes().unwrap() as u64)
                .unwrap();
            const PARTIAL_SEALS: i32 = libc::F_SEAL_FUTURE_WRITE
                | libc::F_SEAL_GROW
                | libc::F_SEAL_SHRINK
                | libc::F_SEAL_SEAL;
            assert_eq!(
                unsafe { libc::fcntl(partial.as_raw_fd(), libc::F_ADD_SEALS, PARTIAL_SEALS) },
                0
            );
            let seals = unsafe { libc::fcntl(partial.as_raw_fd(), libc::F_GET_SEALS) };
            assert!(
                seals >= 0 && seals & RESIDENT_SEALS != RESIDENT_SEALS,
                "partial seals: {seals:#b}"
            );
            let _bad_publication = directory.publish(&partial).unwrap();
            drop(directory);
            let result = Reader::from_files_with_progress_cancel(
                &files,
                &planes,
                true,
                RowCacheInit::Disabled,
                3,
                Arc::default(),
                1,
                false,
                ThpAdvice::Default,
                2,
                None,
                None,
                None,
                None,
                Some(&sharing),
            );
            assert!(
                matches!(result, Err(error) if error.to_string().contains("immutable size and contents")),
                "partially sealed descriptor must be rejected by the seal-bit check"
            );
        }

        #[test]
        fn plane_failure_cancels_the_sibling_population_lock() {
            for fail_weights in [true, false] {
                let fixture = Fixture::new();
                let (files, planes, sharing) = inputs(&fixture.path);
                let mut table_planes = [&planes.weights, planes.scales.as_ref().unwrap()];
                if !fail_weights {
                    table_planes.swap(0, 1);
                }
                let [failing, waiting] = table_planes;
                let directory = sharing.plane(&files, failing, None).unwrap();
                let _unsealed = directory.publish(&files[0]).unwrap();
                drop(directory);
                let waiting_lock = sharing.plane(&files, waiting, None).unwrap();
                let cancel = std::sync::atomic::AtomicBool::new(false);
                let expired = std::sync::atomic::AtomicBool::new(false);
                let (done, completion) = std::sync::mpsc::channel();
                std::thread::scope(|scope| {
                    let expired = &expired;
                    let cancel = &cancel;
                    scope.spawn(move || {
                        if completion.recv_timeout(TIMEOUT).is_err() {
                            expired.store(true, Ordering::Release);
                            cancel.store(true, Ordering::Release);
                        }
                    });
                    let result = Reader::from_files_with_progress_cancel(
                        &files,
                        &planes,
                        true,
                        RowCacheInit::Disabled,
                        3,
                        Arc::default(),
                        1,
                        false,
                        ThpAdvice::Default,
                        2,
                        None,
                        None,
                        None,
                        Some(cancel),
                        Some(&sharing),
                    );
                    done.send(()).unwrap();
                    assert!(matches!(result, Err(error) if
                        error.to_string().contains("immutable size and contents")));
                });
                assert!(
                    !expired.load(Ordering::Acquire),
                    "sibling did not release promptly"
                );
                drop(waiting_lock);
            }
        }

        #[test]
        fn shared_read_only_mappings_preserve_thp_advice() {
            let fixture = Fixture::new();
            let (files, planes, sharing) = inputs(&fixture.path);
            let load = |advice| {
                Resident::load_plane_cancel(
                    &files,
                    &planes.weights,
                    advice,
                    1,
                    None,
                    None,
                    None,
                    None,
                    Some(&sharing),
                )
                .unwrap()
            };
            let publisher = load(ThpAdvice::Huge);
            let follower = load(ThpAdvice::NoHuge);
            let smaps = std::fs::read_to_string("/proc/self/smaps").unwrap();
            for (resident, flag) in [(&publisher, "hg"), (&follower, "nh")] {
                let address = resident.storage.address;
                let flags = smaps
                    .lines()
                    .skip_while(|line| {
                        line.split_once('-')
                            .and_then(|(start, _)| usize::from_str_radix(start, 16).ok())
                            != Some(address)
                    })
                    .find_map(|line| line.strip_prefix("VmFlags:"))
                    .unwrap();
                assert!(
                    flags.split_whitespace().any(|entry| entry == flag),
                    "{flags}"
                );
            }
            assert_eq!(
                publisher
                    .file
                    .as_ref()
                    .expect("memfd-backed plane")
                    .metadata()
                    .unwrap()
                    .ino(),
                follower
                    .file
                    .as_ref()
                    .expect("memfd-backed plane")
                    .metadata()
                    .unwrap()
                    .ino()
            );
        }
    }

    use super::*;
    use std::fs::OpenOptions;

    #[test]
    fn resident_scales_preserve_bytes_and_cache_hits_without_reading_the_scale_file() {
        for (weight_row_bytes, scale_row_bytes) in [(256, 8), (80, 10)] {
            check_resident_scale_rows(weight_row_bytes, scale_row_bytes);
        }
    }

    fn check_resident_scale_rows(weight_row_bytes: usize, scale_row_bytes: usize) {
        let root = std::env::temp_dir().join(format!("helios-engram-scales-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let rows = 4097;
        let planes = Planes::two(
            Plane::single(0, 4093, rows * weight_row_bytes, weight_row_bytes),
            Plane::single(1, 4093, rows * scale_row_bytes, scale_row_bytes),
        );
        let row_bytes = weight_row_bytes + scale_row_bytes;
        let data: Vec<Vec<u8>> = planes.iter().map(|plane| {
            (0..plane.segments[0].offset as usize + plane.nbytes).map(|i| (i * 19 + i / 257) as u8).collect()
        }).collect();
        for cache in [0, 65536] {
            let mut files = Vec::new();
            for (i, bytes) in data.iter().enumerate() {
                let path = root.join(i.to_string());
                std::fs::write(&path, bytes).unwrap();
                files.push(Arc::new(open_file(&path).unwrap()));
            }
            let stats = Arc::new(Stats::default());
            let mut reader = Reader::from_files(&files, &planes, false, cache, 8, stats.clone(), 1, true).unwrap();
            assert_eq!(stats.resident_scale_bytes.load(Ordering::Relaxed), planes.scales.as_ref().unwrap().resident_bytes().unwrap() as u64);
            OpenOptions::new().write(true).open(root.join("1")).unwrap().set_len(0).unwrap();
            for ids in [vec![0, 4096, -1, 0], vec![4096, 0, -1, 0], vec![17, -1, 19]] {
                let mut expected = Vec::new();
                for (plane, bytes) in planes.iter().zip(&data) {
                    for &id in &ids {
                        if id < 0 {
                            expected.extend(std::iter::repeat_n(0, plane.row_bytes));
                        } else {
                            let start = plane.segments[0].offset as usize + id as usize * plane.row_bytes;
                            expected.extend_from_slice(&bytes[start..start + plane.row_bytes]);
                        }
                    }
                }
                let mut output = vec![0xa5; expected.len()];
                reader.gather(&planes, &ids, &mut output).unwrap();
                assert_eq!(output, expected);
            }
            assert!(stats.disk_reads.load(Ordering::Relaxed) > 0);
            if cache > 0 {
                assert_eq!(stats.hits.load(Ordering::Relaxed), 2);
                assert_eq!(stats.misses.load(Ordering::Relaxed), 4);
                let reads = stats.disk_reads.load(Ordering::Relaxed);
                reader.gather(&planes, &[17, 19], &mut vec![0; row_bytes * 2]).unwrap();
                assert_eq!(stats.disk_reads.load(Ordering::Relaxed), reads);
            }
            assert!(reader.gather(&planes, &[rows as i64], &mut vec![0; row_bytes]).is_err());
            assert!(reader.gather(&planes, &[-2], &mut vec![0; row_bytes]).is_err());
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[cfg(target_os = "linux")]
    fn unsealed_resident_file() -> File {
        let descriptor = unsafe {
            libc::memfd_create(
                c"helios-resident-seal-test".as_ptr(),
                libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
            )
        };
        assert!(descriptor >= 0);
        let file = unsafe { File::from_raw_fd(descriptor) };
        file.set_len(BLOCK as u64).unwrap();
        file
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn resident_sealing_waits_for_unmapped_pages_held_by_io() {
        use std::io::Read;
        use std::sync::mpsc::{self, RecvTimeoutError};
        use std::time::Duration;

        let file = unsealed_resident_file();
        let mapping = ResidentMapping::new(&file, BLOCK, true, ThpAdvice::Default).unwrap();
        unsafe { std::ptr::write_bytes(mapping.address as *mut u8, 0x39, BLOCK) };
        let mut descriptors = [-1; 2];
        assert_eq!(
            unsafe { libc::pipe2(descriptors.as_mut_ptr(), libc::O_CLOEXEC) },
            0
        );
        let mut reader = unsafe { File::from_raw_fd(descriptors[0]) };
        let writer = unsafe { File::from_raw_fd(descriptors[1]) };
        let vector = libc::iovec {
            iov_base: mapping.address as *mut libc::c_void,
            iov_len: BLOCK,
        };
        assert_eq!(
            unsafe { libc::vmsplice(writer.as_raw_fd(), &vector, 1, 0) },
            BLOCK as isize
        );
        drop(mapping);
        assert_eq!(
            unsafe { libc::fcntl(file.as_raw_fd(), libc::F_ADD_SEALS, RESIDENT_SEALS) },
            -1
        );
        assert_eq!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(libc::EBUSY)
        );

        std::thread::scope(|scope| {
            let (send, receive) = mpsc::channel();
            let file = &file;
            scope.spawn(move || send.send(seal_resident(file)).unwrap());
            // The I/O reference remains live beyond the kernel's initial pin wait.
            assert!(matches!(
                receive.recv_timeout(Duration::from_millis(250)),
                Err(RecvTimeoutError::Timeout)
            ));
            let mut bytes = [0; BLOCK];
            reader.read_exact(&mut bytes).unwrap();
            assert_eq!(bytes, [0x39; BLOCK]);
            receive.recv_timeout(Duration::from_secs(2)).unwrap().unwrap();
        });
        assert_eq!(
            unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GET_SEALS) } & RESIDENT_SEALS,
            RESIDENT_SEALS
        );
        assert!(file.set_len(1).is_err());
        let value = 0u8;
        assert_eq!(
            unsafe { libc::pwrite(file.as_raw_fd(), (&value as *const u8).cast(), 1, 0) },
            -1
        );
        assert_eq!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(libc::EPERM)
        );
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn resident_sealing_rejects_a_retained_writable_mapping() {
        let file = unsealed_resident_file();
        let initial_seals = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GET_SEALS) };
        let mapping = ResidentMapping::new(&file, BLOCK, true, ThpAdvice::Default).unwrap();
        assert!(seal_resident(&file).is_err());
        assert_eq!(
            unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GET_SEALS) },
            initial_seals
        );
        drop(mapping);
        seal_resident(&file).unwrap();
    }

    #[test]
    #[cfg(unix)]
    fn shared_resident_rows_are_readable_without_first_access_page_faults() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-populated-{}.bin",
            std::process::id()
        ));
        let rows = 65536;
        let second = rows * 256;
        let bytes: Vec<_> = (0..second + rows * 8)
            .map(|i| (i * 19 + i / 7) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = Planes::two(
            Plane::single(0, 0, second, 256),
            Plane::single(0, second as u64, rows * 8, 8),
        );
        let file = open_file(&path).unwrap();
        let original = (
            Arc::new(Resident::load(&file, &planes.weights).unwrap()),
            Some(Arc::new(
                Resident::load(&file, planes.scales.as_ref().unwrap()).unwrap(),
            )),
        );
        let shared = (
            Arc::new(
                Resident::from_shared(
                    original
                        .0
                        .file
                        .as_ref()
                        .unwrap()
                        .try_clone()
                        .unwrap(),
                    &planes.weights,
                )
                .unwrap(),
            ),
            Some(Arc::new(
                Resident::from_shared(
                    original
                        .1
                        .as_ref()
                        .unwrap()
                        .file
                        .as_ref()
                        .unwrap()
                        .try_clone()
                        .unwrap(),
                    planes.scales.as_ref().unwrap(),
                )
                .unwrap(),
            )),
        );
        std::fs::remove_file(path).unwrap();
        let ids: Vec<_> = (0..128).map(|i| ((i * 509 + 17) % rows) as i64).collect();
        let mut output = vec![0; ids.len() * 264];
        let mut expected = Vec::with_capacity(output.len());
        for plane in planes.iter() {
            for &id in &ids {
                let first = plane.segments[0].offset as usize + id as usize * plane.row_bytes;
                expected.extend_from_slice(&bytes[first..first + plane.row_bytes]);
            }
        }
        for (weights, scales) in [original, shared] {
            let mut reader = Reader::resident(weights, scales, Arc::default());
            // Prime the copy code and output storage without touching the selected table pages.
            reader.gather(&planes, &[0], &mut output[..264]).unwrap();
            output.fill(0xA5);
            let mut before = unsafe { std::mem::zeroed::<libc::rusage>() };
            let mut after = unsafe { std::mem::zeroed::<libc::rusage>() };
            assert_eq!(
                unsafe { libc::getrusage(libc::RUSAGE_THREAD, &mut before) },
                0
            );
            reader.gather(&planes, &ids, &mut output).unwrap();
            assert_eq!(
                unsafe { libc::getrusage(libc::RUSAGE_THREAD, &mut after) },
                0
            );
            assert_eq!(
                after.ru_minflt, before.ru_minflt,
                "row gathering faulted resident pages"
            );
            assert_eq!(after.ru_majflt, before.ru_majflt);
            assert_eq!(output, expected);
        }
    }

    #[test]
    #[cfg(unix)]
    fn shared_resident_plane_outlives_source_and_loader_and_rejects_mutation() {
        let path =
            std::env::temp_dir().join(format!("helios-engram-shared-{}.bin", std::process::id()));
        let bytes: Vec<_> = (0..12345).map(|i| (i * 19 + i / 7) as u8).collect();
        std::fs::write(&path, &bytes).unwrap();
        let plane = Plane::single(0, 97, 8192, 128);
        let original = Resident::load(&open_file(&path).unwrap(), &plane).unwrap();
        let original_file = original.file.as_ref().expect("memfd-backed plane");
        let peer = Resident::from_shared(original_file.try_clone().unwrap(), &plane).unwrap();
        let peer_file = peer.file.as_ref().expect("shared memfd-backed plane");
        use std::os::unix::fs::MetadataExt;
        assert_eq!(
            original_file.metadata().unwrap().ino(),
            peer_file.metadata().unwrap().ino()
        );
        assert!(original_file.set_len(1).is_err());
        let value = 255u8;
        assert_eq!(
            unsafe {
                libc::pwrite(
                    original.descriptor().expect("memfd descriptor"),
                    (&value as *const u8).cast(),
                    1,
                    97,
                )
            },
            -1
        );
        let wrong = Plane::single(0, 97, plane.nbytes + BLOCK, 128);
        assert!(Resident::from_shared(original_file.try_clone().unwrap(), &wrong).is_err());
        std::fs::remove_file(path).unwrap();
        drop(original);
        assert_eq!(peer.bytes(), &bytes[97..97 + 8192]);
    }

    #[test]
    fn resident_load_covers_parallel_chunks_and_rejects_truncated_planes() {
        let path =
            std::env::temp_dir().join(format!("helios-engram-bulk-{}.bin", std::process::id()));
        let rows = LOAD_CHUNK * 5 / 80 + 1;
        let first = 123;
        let second = first + rows * 80 + 37;
        let bytes: Vec<_> = (0..second + rows * 10)
            .map(|i| (i * 13 + i / 257) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = Planes::two(
            Plane::single(0, first as u64, rows * 80, 80),
            Plane::single(0, second as u64, rows * 10, 10),
        );
        let file = open_file(&path).unwrap();
        for plane in planes.iter() {
            let data = Resident::load(&file, plane).unwrap();
            let begin = plane.segments[0].offset as usize;
            assert_eq!(data.bytes(), &bytes[begin..begin + plane.nbytes]);
        }
        OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len((first + LOAD_CHUNK + 17) as u64)
            .unwrap();
        assert!(
            Resident::load(&file, &planes.weights)
                .err()
                .unwrap()
                .to_string()
                .contains("requires")
        );
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn warm_rows_avoid_disk_and_failed_misses_never_enter_the_cache() {
        let path =
            std::env::temp_dir().join(format!("helios-engram-cache-{}.bin", std::process::id()));
        let rows = 128;
        let first = 4093;
        let second = first + rows * 80 + 7;
        let bytes: Vec<u8> = (0..second + rows * 10)
            .map(|i| (i * 13 + i / 257) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = Planes::two(
            Plane::single(0, first as u64, rows * 80, 80),
            Plane::single(0, second as u64, rows * 10, 10),
        );
        let stats = Arc::new(Stats::default());
        let mut reader = Reader::open(&path, &planes, false, 65536, 32, stats.clone()).unwrap();
        assert!(stats.cache_bytes.load(Ordering::Relaxed) <= 65536);
        fn check(reader: &mut Reader, planes: &Planes, bytes: &[u8], ids: &[i64]) {
            let mut expected = Vec::new();
            for plane in planes.iter() {
                for &id in ids {
                    if id < 0 {
                        expected.extend(std::iter::repeat_n(0, plane.row_bytes));
                    } else {
                        let start = plane.segments[0].offset as usize + id as usize * plane.row_bytes;
                        expected.extend_from_slice(&bytes[start..start + plane.row_bytes]);
                    }
                }
            }
            let mut output = vec![0xa5; ids.len() * 90];
            reader.gather(planes, ids, &mut output).unwrap();
            assert_eq!(output, expected);
        }
        check(&mut reader, &planes, &bytes, &[2, 9, 2, -1, 17]);
        assert_eq!(stats.misses.load(Ordering::Relaxed), 3);
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 3);
        let reads = stats.disk_reads.load(Ordering::Relaxed);
        assert!(reads > 0);
        check(&mut reader, &planes, &bytes, &[17, 9, -1, 2, 17]);
        assert_eq!(stats.hits.load(Ordering::Relaxed), 3);
        assert_eq!(stats.disk_reads.load(Ordering::Relaxed), reads);
        assert!(reader.gather(&planes, &[128], &mut [0; 90]).is_err());
        assert!(reader.gather(&planes, &[-2], &mut [0; 90]).is_err());
        assert!(reader.gather(&planes, &[2; 33], &mut [0; 33 * 90]).is_err());
        OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(0)
            .unwrap();
        check(&mut reader, &planes, &bytes, &[9, 2]);
        assert!(reader.gather(&planes, &[20], &mut [0; 90]).is_err());
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 3);
        std::fs::write(&path, &bytes).unwrap();
        check(&mut reader, &planes, &bytes, &[20]);
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 4);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn disk_and_ram_gather_identical_rows_across_unaligned_planes() {
        let path = std::env::temp_dir().join(format!("helios-engram-{}.bin", std::process::id()));
        let rows = 4097;
        let first = 4093;
        let second = first + rows * 256 + 7;
        let bytes: Vec<_> = (0..second + rows * 8)
            .map(|i| (i * 13 + i / 257) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = Planes::two(
            Plane::single(0, first as u64, rows * 256, 256),
            Plane::single(0, second as u64, rows * 8, 8),
        );
        let ids: Vec<_> = (0..8192)
            .map(|i| {
                if i % 19 == 0 {
                    -1
                } else {
                    (i * 101 % rows) as i64
                }
            })
            .collect();
        let mut expected = Vec::new();
        for plane in planes.iter() {
            for id in &ids {
                if *id == -1 {
                    expected.extend(std::iter::repeat_n(0, plane.row_bytes));
                } else {
                    let offset = plane.segments[0].offset as usize + *id as usize * plane.row_bytes;
                    expected.extend_from_slice(&bytes[offset..offset + plane.row_bytes]);
                }
            }
        }
        for (resident, cache_bytes) in [(false, 0), (true, 0), (false, 3 << 20)] {
            let mut reader = Reader::open(
                &path,
                &planes,
                resident,
                cache_bytes,
                ids.len(),
                Arc::default(),
            )
            .unwrap();
            for _ in 0..3 {
                let mut actual = vec![0xA5; expected.len()];
                reader.gather(&planes, &ids, &mut actual).unwrap();
                assert_eq!(actual, expected);
            }
            assert!(
                reader
                    .gather(&planes, &[rows as i64], &mut [0; 264])
                    .is_err()
            );
        }
        let mut reader = Reader::open(&path, &planes, false, 0, ids.len(), Arc::default()).unwrap();
        OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(4096)
            .unwrap();
        assert!(reader.gather(&planes, &[100], &mut [0; 264]).is_err());
        std::fs::remove_file(&path).unwrap();
    }
    #[test]
    fn equal_offsets_in_separate_files_never_coalesce() {
        let root = std::env::temp_dir().join(format!("helios-engram-files-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let planes = Planes::two(
            Plane::single(0, 4093, 80 * 128, 80),
            Plane::single(1, 4093, 10 * 128, 10),
        );
        let mut files = Vec::new();
        for (i, plane) in planes.iter().enumerate() {
            let path = root.join(i.to_string());
            std::fs::write(
                &path,
                vec![i as u8 + 1; plane.segments[0].offset as usize + plane.nbytes],
            )
            .unwrap();
            files.push(Arc::new(open_file(&path).unwrap()));
        }
        for (resident, cache) in [(false, 0), (false, 65536), (true, 0)] {
            let mut reader =
                Reader::from_files(&files, &planes, resident, cache, 16, Arc::default(), 1, false).unwrap();
            for _ in 0..3 {
                let mut output = vec![0xa5; 4 * 90];
                reader
                    .gather(&planes, &[17, 2, -1, 17], &mut output)
                    .unwrap();
                assert_eq!(&output[..80], &[1; 80]);
                assert_eq!(&output[160..240], &[0; 80]);
                assert_eq!(&output[320..340], &[2; 20]);
                assert_eq!(&output[340..350], &[0; 10]);
                assert_eq!(&output[350..360], &[2; 10]);
            }
        }
        drop(files);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn parallel_resident_gather_matches_sequential_with_padding_rows() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-parallel-ram-{}.bin",
            std::process::id()
        ));
        let rows = 8192;
        let first = 123;
        let second = first + rows * 256 + 17;
        let bytes: Vec<u8> = (0..second + rows * 8)
            .map(|i| (i * 31 + i / 127) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = Planes::two(
            Plane::single(0, first as u64, rows * 256, 256),
            Plane::single(0, second as u64, rows * 8, 8),
        );
        let ids: Vec<i64> = (0..PARALLEL_GATHER_MIN_ROWS * 3 + 77)
            .map(|i| {
                if i % 23 == 0 {
                    -1
                } else {
                    ((i * 197 + 13) % rows) as i64
                }
            })
            .collect();
        let mut expected = vec![0u8; ids.len() * 264];
        let file = open_file(&path).unwrap();
        let resident = [
            Arc::new(Resident::load(&file, &planes.weights).unwrap()),
            Arc::new(Resident::load(&file, planes.scales.as_ref().unwrap()).unwrap()),
        ];
        gather_resident_slice(
            resident[0].bytes(),
            256,
            &ids,
            &mut expected[..ids.len() * 256],
        );
        gather_resident_slice(
            resident[1].bytes(),
            8,
            &ids,
            &mut expected[ids.len() * 256..],
        );
        let mut reader = Reader::open(&path, &planes, true, 0, ids.len(), Arc::default()).unwrap();
        let mut actual = vec![0xA5u8; expected.len()];
        reader.gather(&planes, &ids, &mut actual).unwrap();
        assert_eq!(actual, expected);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn parallel_cached_hit_gather_matches_disk_across_padding_and_duplicates() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-parallel-cache-{}.bin",
            std::process::id()
        ));
        let rows = 4096;
        let first = 4093;
        let second = first + rows * 256 + 11;
        let bytes: Vec<u8> = (0..second + rows * 8)
            .map(|i| (i * 17 + i / 131) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = Planes::two(
            Plane::single(0, first as u64, rows * 256, 256),
            Plane::single(0, second as u64, rows * 8, 8),
        );
        // Exceed PARALLEL_GATHER_MIN_ROWS unique cached hits with duplicates and -1 padding.
        let ids: Vec<i64> = (0..PARALLEL_GATHER_MIN_ROWS * 2 + 113)
            .map(|i| {
                if i % 29 == 0 {
                    -1
                } else {
                    ((i * 37) % 3072) as i64
                }
            })
            .collect();
        let mut expected = Vec::with_capacity(ids.len() * 264);
        for plane in planes.iter() {
            for &id in &ids {
                if id < 0 {
                    expected.extend(std::iter::repeat_n(0, plane.row_bytes));
                } else {
                    let start = plane.segments[0].offset as usize + id as usize * plane.row_bytes;
                    expected.extend_from_slice(&bytes[start..start + plane.row_bytes]);
                }
            }
        }
        let stats = Arc::new(Stats::default());
        let mut reader =
            Reader::open(&path, &planes, false, 64 << 20, ids.len(), stats.clone()).unwrap();
        // Warm cache on first pass so the follow-up gather exercises parallel copy_cached_hits.
        let mut warm = vec![0u8; expected.len()];
        reader.gather(&planes, &ids, &mut warm).unwrap();
        assert_eq!(warm, expected);
        let hits_before = stats.hits.load(Ordering::Relaxed);
        let mut actual = vec![0x5Au8; expected.len()];
        reader.gather(&planes, &ids, &mut actual).unwrap();
        assert_eq!(actual, expected);
        assert!(
            stats.hits.load(Ordering::Relaxed) - hits_before >= PARALLEL_GATHER_MIN_ROWS as u64
        );
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    #[cfg(unix)]
    fn parallel_unix_disk_workers_preserve_rows_and_propagate_truncation() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-unix-workers-{}.bin",
            std::process::id()
        ));
        // Space rows more than CHUNK (64 KiB) apart so reads cannot coalesce below DEPTH (128).
        let rows = 48000;
        let first = 4093;
        let second = first + rows * 256 + 7;
        let bytes: Vec<u8> = (0..second + rows * 8)
            .map(|i| (i * 19 + i / 257) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = Planes::two(
            Plane::single(0, first as u64, rows * 256, 256),
            Plane::single(0, second as u64, rows * 8, 8),
        );
        // Stride 300 rows = 76.8 KiB (> 64 KiB CHUNK), producing 150+ distinct disk reads (> DEPTH).
        let ids: Vec<i64> = (0..160)
            .flat_map(|i| {
                let row = (i * 300) as i64;
                if i % 13 == 0 {
                    vec![-1, row, row]
                } else {
                    vec![row]
                }
            })
            .collect();
        let mut expected = Vec::with_capacity(ids.len() * 264);
        for plane in planes.iter() {
            for &id in &ids {
                if id < 0 {
                    expected.extend(std::iter::repeat_n(0, plane.row_bytes));
                } else {
                    let start = plane.segments[0].offset as usize + id as usize * plane.row_bytes;
                    expected.extend_from_slice(&bytes[start..start + plane.row_bytes]);
                }
            }
        }
        let files = [Arc::new(open_file(&path).unwrap())];
        for workers in [1, 2, 4, 8] {
            let stats = Arc::new(Stats::default());
            let mut reader = Reader::from_files_with_depth(
                &files,
                &planes,
                false,
                0,
                ids.len(),
                stats.clone(),
                workers,
                false,
                16,
            )
            .unwrap();
            let mut actual = vec![0xA5u8; expected.len()];
            reader.gather(&planes, &ids, &mut actual).unwrap();
            assert_eq!(actual, expected, "worker count {workers} corrupted rows");
            assert!(stats.disk_reads.load(Ordering::Relaxed) > DEPTH as u64);
        }
        assert!(Reader::from_files(&files, &planes, false, 0, ids.len(), Arc::default(), 3, false).is_err());
        let mut reader =
            Reader::from_files(&files, &planes, false, 0, ids.len(), Arc::default(), 4, false)
                .unwrap();
        OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(4096)
            .unwrap();
        assert!(reader.gather(&planes, &ids, &mut vec![0u8; expected.len()]).is_err());
        // A gather after the truncation error must return correct rows, exercising
        // slot reuse after the error drain.
        std::fs::write(&path, &bytes).unwrap();
        let mut recovered = vec![0xA5u8; expected.len()];
        reader.gather(&planes, &ids, &mut recovered).unwrap();
        assert_eq!(recovered, expected);
        reader.gather(&planes, &[], &mut []).unwrap();
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    #[cfg(unix)]
    fn unix_lane_fixed_files_and_mid_window_panic_drain_and_poison() {
        let root = std::env::temp_dir().join(format!(
            "helios-engram-unix-drain-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&root).unwrap();
        let paths: Vec<_> = (0..2).map(|i| root.join(format!("{i}.bin"))).collect();
        let data: Vec<Vec<u8>> = (0..2)
            .map(|file| {
                (0..64 * BLOCK)
                    .map(|i| ((i * 17 + file * 53) % 251) as u8)
                    .collect()
            })
            .collect();
        for (path, bytes) in paths.iter().zip(&data) {
            std::fs::write(path, bytes).unwrap();
        }
        let files: Vec<_> = paths
            .iter()
            .map(|p| Arc::new(open_file(p).unwrap()))
            .collect();
        let stats = Arc::new(Stats::default());
        let mut lane =
            UnixLane::<RealUring>::new(8, &files, &[0, 1], BLOCK, 1, false, 0).unwrap();
        let reads: Vec<Read> = (0..64)
            .map(|i| Read {
                file: i % 2,
                offset: (i * BLOCK) as u64,
                nbytes: BLOCK,
                required: BLOCK,
                fragments: i..i + 1,
            })
            .collect();
        let fragments: Vec<Fragment> = (0..64)
            .map(|i| Fragment {
                file: i % 2,
                source: (i * BLOCK) as u64,
                destination: i * BLOCK,
                nbytes: BLOCK,
            })
            .collect();

        // First verify multi-file registered `types::Fixed` indices across > depth reads.
        let mut ok_out = vec![0u8; 64 * BLOCK];
        let output = UnixOutput {
            address: ok_out.as_mut_ptr() as usize,
            len: ok_out.len(),
        };
        lane.gather(&reads, &fragments, output, &stats).unwrap();
        for i in 0..64 {
            assert_eq!(
                &ok_out[i * BLOCK..(i + 1) * BLOCK],
                &data[i % 2][i * BLOCK..(i + 1) * BLOCK]
            );
        }
        assert_eq!(lane.real_queued, 0);
        assert_eq!(lane.real_in_flight, 0);
        assert_eq!(lane.discard_queued, 0);
        assert_eq!(lane.discard_in_flight, 0);
        assert_eq!(lane.free_slots.len(), 8);
        assert!(lane.broken.is_none());

        // Trigger a panic inside `output.copy` on the first completion while the
        // remaining 7 slots of the depth-8 window are still in flight in the kernel.
        let bad_output = UnixOutput {
            address: ok_out.as_mut_ptr() as usize,
            len: 0,
        };
        assert!(lane.gather(&reads, &fragments, bad_output, &stats).is_err());
        assert!(lane.broken.is_some());
        assert_eq!(lane.real_in_flight, 0);
        assert_eq!(lane.discard_in_flight, 0);
        // A poisoned lane must refuse subsequent gathers instead of reusing slots.
        assert!(lane.gather(&reads, &fragments, output, &stats).is_err());

        // An unconsumed SQE left behind after a hard submit failure must not block
        // `drain_held` waiting for a completion the kernel never received.
        assert!(unsafe { lane.ring.push_nop(0) }.is_ok());
        assert_eq!(lane.ring.sq_len(), 1);
        lane.drain_held();
        assert_eq!(lane.real_in_flight, 0);
        assert_eq!(lane.discard_in_flight, 0);
        assert_eq!(lane.ring.sq_len(), 1);
        assert!(lane.gather(&reads, &fragments, output, &stats).is_err());
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn advisory_warm_populates_row_cache_and_swallows_disk_errors_without_poisoning() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-warm-{}.bin",
            std::process::id()
        ));
        let rows = 128;
        let first = 4093;
        let second = first + rows * 80 + 7;
        let bytes: Vec<u8> = (0..second + rows * 10)
            .map(|i| (i * 23 + i / 97) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = Planes::two(
            Plane::single(0, first as u64, rows * 80, 80),
            Plane::single(0, second as u64, rows * 10, 10),
        );
        let stats = Arc::new(Stats::default());
        let mut reader = Reader::open(&path, &planes, false, 65536, 32, stats.clone()).unwrap();
        // Warm deduplicates, ignores out-of-range/negative sentinels, and loads misses into cache.
        let loaded = reader.warm(&planes, &[-1, 5, 19, 5, 999, 42]).unwrap();
        assert_eq!(loaded, 3);
        assert_eq!(stats.prefetch_rows_loaded.load(Ordering::Relaxed), 3);
        let reads_after_warm = stats.disk_reads.load(Ordering::Relaxed);
        assert!(reads_after_warm > 0);
        // Subsequent real gather hits 100% in RowCache with zero additional disk reads.
        let ids = [42, -1, 5, 19, 5];
        let mut expected = Vec::new();
        for plane in planes.iter() {
            for &id in &ids {
                if id < 0 {
                    expected.extend(std::iter::repeat_n(0, plane.row_bytes));
                } else {
                    let start = plane.segments[0].offset as usize + id as usize * plane.row_bytes;
                    expected.extend_from_slice(&bytes[start..start + plane.row_bytes]);
                }
            }
        }
        let mut actual = vec![0x5Au8; expected.len()];
        reader.gather(&planes, &ids, &mut actual).unwrap();
        assert_eq!(actual, expected);
        assert_eq!(stats.disk_reads.load(Ordering::Relaxed), reads_after_warm);
        assert_eq!(stats.hits.load(Ordering::Relaxed), 3);
        // A truncated file fails warm and bumps prefetch_errors without dropping warmed rows.
        OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(0)
            .unwrap();
        assert!(reader.warm(&planes, &[77]).is_err());
        assert_eq!(stats.prefetch_errors.load(Ordering::Relaxed), 1);
        let mut still_warm = vec![0u8; expected.len()];
        reader.gather(&planes, &ids, &mut still_warm).unwrap();
        assert_eq!(still_warm, expected);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn advisory_warm_chunks_ids_exceeding_workspace_max_rows() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-warm-chunked-{}.bin",
            std::process::id()
        ));
        let rows = 64;
        let first = 4096;
        let second = first + rows * 80;
        let bytes: Vec<u8> = (0..second + rows * 10)
            .map(|i| (i * 29 + i / 61) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = Planes::two(
            Plane::single(0, first as u64, rows * 80, 80),
            Plane::single(0, second as u64, rows * 10, 10),
        );
        let stats = Arc::new(Stats::default());
        // Workspace max_rows = 8, but warm receives 24 unique IDs (3 workspace chunks).
        let mut reader = Reader::open(&path, &planes, false, 128 << 10, 8, stats.clone()).unwrap();
        let ids: Vec<i64> = (0..24).collect();
        let loaded = reader.warm(&planes, &ids).unwrap();
        assert_eq!(loaded, 24);
        assert_eq!(stats.prefetch_rows_loaded.load(Ordering::Relaxed), 24);
        let reads_after_warm = stats.disk_reads.load(Ordering::Relaxed);
        for chunk in ids.chunks(8) {
            let mut output = vec![0u8; chunk.len() * 90];
            reader.gather(&planes, chunk, &mut output).unwrap();
        }
        // Every chunk after the first 8 rows must hit the cache with zero extra disk reads.
        assert_eq!(stats.disk_reads.load(Ordering::Relaxed), reads_after_warm);
        assert_eq!(stats.hits.load(Ordering::Relaxed), 24);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn lane_fanout_scales_workers_from_per_lane_depth() {
        assert_eq!(lane_fanout(0, 1), None);
        assert_eq!(lane_fanout(256, 1), None);
        assert_eq!(lane_fanout(64, 2), None);
        assert_eq!(lane_fanout(65, 2), Some((2, 33)));
        assert_eq!(lane_fanout(32, 4), None);
        assert_eq!(lane_fanout(33, 4), Some((2, 17)));
        assert_eq!(lane_fanout(65, 4), Some((3, 22)));
        assert_eq!(lane_fanout(128, 4), Some((4, 32)));
        assert_eq!(lane_fanout(16, 8), None);
        assert_eq!(lane_fanout(17, 8), Some((2, 9)));
        assert_eq!(lane_fanout(80, 8), Some((5, 16)));
        assert_eq!(lane_fanout(256, 8), Some((8, 32)));
    }

    #[test]
    #[cfg(unix)]
    fn unix_disk_reader_fans_out_when_reads_exceed_single_lane_depth_below_total_depth() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-qd-fanout-{}.bin",
            std::process::id()
        ));
        let rows = 28000;
        let first = 4096;
        let second = first + rows * 256;
        let bytes: Vec<u8> = (0..second + rows * 8)
            .map(|i| (i * 17 + i / 251) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = Planes::two(
            Plane::single(0, first as u64, rows * 256, 256),
            Plane::single(0, second as u64, rows * 8, 8),
        );
        // Stride 300 rows = 76.8 KiB (> 64 KiB CHUNK). With resident scales, 80 IDs
        // produce 80 reads: above lane_depth = 32 (workers = 4) and 16 (workers = 8),
        // yet <= DEPTH (128).
        let ids: Vec<i64> = (0..80).map(|i| (i * 300) as i64).collect();
        let mut expected = Vec::with_capacity(ids.len() * 264);
        for plane in planes.iter() {
            for &id in &ids {
                let start = plane.segments[0].offset as usize + id as usize * plane.row_bytes;
                expected.extend_from_slice(&bytes[start..start + plane.row_bytes]);
            }
        }
        let files = [Arc::new(open_file(&path).unwrap())];
        for workers in [2, 4, 8] {
            let stats = Arc::new(Stats::default());
            let mut reader = Reader::from_files(
                &files,
                &planes,
                false,
                0,
                ids.len(),
                stats.clone(),
                workers,
                true,
            )
            .unwrap();
            let mut actual = vec![0xA5u8; expected.len()];
            reader.gather(&planes, &ids, &mut actual).unwrap();
            assert_eq!(actual, expected, "worker count {workers} corrupted rows");
            assert_eq!(stats.disk_reads.load(Ordering::Relaxed), 80);
            // Helper lanes must have executed reads (their slot_read table was populated).
            if let Data::Disk(disk) = &reader.data {
                let used_lanes = disk
                    .lanes
                    .iter()
                    .filter(|lane| lane.slot_read.iter().any(|&idx| idx > 0))
                    .count();
                let lane_depth = DEPTH / workers;
                let expected_lanes = 80usize.div_ceil(lane_depth).min(workers);
                assert_eq!(
                    used_lanes, expected_lanes,
                    "workers={workers} should fan out across {expected_lanes} lanes for 80 reads"
                );
            }
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn retained_resident_mapping_is_read_only_and_future_seal_rejects_writable_mapping() {
        let file = unsealed_resident_file();
        let plane = Plane::single(0, 0, BLOCK, 64);
        let resident = Resident::load(&file, &plane).unwrap();
        let fd = resident.file.as_ref().unwrap().as_raw_fd();
        let seals = unsafe { libc::fcntl(fd, libc::F_GET_SEALS) };
        assert_eq!(seals & RESIDENT_FUTURE_SEALS, RESIDENT_FUTURE_SEALS);

        let writable = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                BLOCK,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            )
        };
        assert_eq!(writable, libc::MAP_FAILED);
        assert!(matches!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(libc::EACCES | libc::EPERM)
        ));

        let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
        let prefix = format!("{:x}-", resident.storage.address);
        let line = maps.lines().find(|line| line.starts_with(&prefix)).unwrap();
        let permissions = line.split_whitespace().nth(1).unwrap();
        assert!(permissions.starts_with("r--"), "{permissions}");
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn sealed_resident_readonly_mapping_drops_write_capability_via_proc_reopen() {
        let file = unsealed_resident_file();
        {
            let writable = ResidentMapping::new(&file, BLOCK, true, ThpAdvice::Default).unwrap();
            unsafe { std::ptr::write_bytes(writable.address as *mut u8, 0x5C, BLOCK) };
        }
        seal_resident(&file).unwrap();

        let ro = ResidentMapping::open_readonly_view(&file).unwrap();
        let flags = unsafe { libc::fcntl(ro.as_raw_fd(), libc::F_GETFL) };
        assert_eq!(flags & libc::O_ACCMODE, libc::O_RDONLY);

        let mapping = ResidentMapping::new(&file, BLOCK, false, ThpAdvice::Default).unwrap();
        let slice = unsafe { std::slice::from_raw_parts(mapping.address as *const u8, BLOCK) };
        assert_eq!(slice, &[0x5C; BLOCK]);
        // Without VM_MAYWRITE, upgrading the mapping to PROT_WRITE fails with EACCES.
        let rc = unsafe {
            libc::mprotect(
                mapping.address as *mut libc::c_void,
                BLOCK,
                libc::PROT_READ | libc::PROT_WRITE,
            )
        };
        assert_eq!(rc, -1);
        assert_eq!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(libc::EACCES)
        );
    }

    #[test]
    fn single_plane_bf16_gathers_across_disk_cache_ram_and_warm() {
        let path =
            std::env::temp_dir().join(format!("helios-engram-single-{}.bin", std::process::id()));
        let rows = 32;
        let row_bytes = 17920; // 8960 BF16 elements
        let offset = 4093usize;
        let bytes: Vec<u8> = (0..offset + rows * row_bytes)
            .map(|i| ((i * 29 + i / 251) & 0xFF) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = Planes::single(Plane::single(0, offset as u64, rows * row_bytes, row_bytes));
        let ids = [0i64, 31, -1, 7, 31, 0];
        let mut expected = Vec::with_capacity(ids.len() * row_bytes);
        for &id in &ids {
            if id < 0 {
                expected.extend(std::iter::repeat_n(0u8, row_bytes));
            } else {
                let start = offset + id as usize * row_bytes;
                expected.extend_from_slice(&bytes[start..start + row_bytes]);
            }
        }

        let files = [Arc::new(open_file(&path).unwrap())];
        for resident_scales in [false, true] {
            let stats = Arc::new(Stats::default());
            let mut reader =
                Reader::from_files(&files, &planes, false, 0, 8, stats.clone(), 2, resident_scales)
                    .unwrap();
            assert_eq!(stats.resident_scale_bytes.load(Ordering::Relaxed), 0);
            let mut actual = vec![0xA5u8; expected.len()];
            reader.gather(&planes, &ids, &mut actual).unwrap();
            assert_eq!(actual, expected);
            assert!(reader.gather(&planes, &[rows as i64], &mut vec![0; row_bytes]).is_err());
            assert!(reader.gather(&planes, &[-2], &mut vec![0; row_bytes]).is_err());
        }

        let stats = Arc::new(Stats::default());
        let mut cached =
            Reader::from_files(&files, &planes, false, 2 << 20, 8, stats.clone(), 1, false)
                .unwrap();
        assert_eq!(cached.warm(&planes, &[-1, 7, 31, 999]).unwrap(), 2);
        let mut actual = vec![0xA5u8; expected.len()];
        cached.gather(&planes, &ids, &mut actual).unwrap();
        assert_eq!(actual, expected);
        assert_eq!(stats.hits.load(Ordering::Relaxed), 2);
        assert_eq!(stats.misses.load(Ordering::Relaxed), 1);
        let misses_before = stats.misses.load(Ordering::Relaxed);
        cached.gather(&planes, &ids, &mut actual).unwrap();
        assert_eq!(actual, expected);
        assert_eq!(stats.misses.load(Ordering::Relaxed), misses_before);

        let mut ram =
            Reader::from_files(&files, &planes, true, 0, 8, Arc::default(), 1, false).unwrap();
        let mut actual = vec![0xA5u8; expected.len()];
        ram.gather(&planes, &ids, &mut actual).unwrap();
        assert_eq!(actual, expected);

        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn multi_segment_planes_gather_identically_across_disk_cache_ram_and_resident_scales() {
        let root = std::env::temp_dir().join(format!(
            "helios-engram-multiseg-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        // Four separate files with non-4 KiB offsets and unequal row counts, matching
        // TP1 reading four LCM canonical shard companions (weights + scales).
        let row_counts = [17usize, 31, 64, 29];
        let offsets = [112u64, 4093, 128, 8189];
        let total_rows: usize = row_counts.iter().sum();
        let mut files = Vec::new();
        let mut weight_segments = Vec::new();
        let mut scale_segments = Vec::new();
        let mut all_weights = Vec::with_capacity(total_rows * 256);
        let mut all_scales = Vec::with_capacity(total_rows * 8);
        for (i, (&rows, &off)) in row_counts.iter().zip(&offsets).enumerate() {
            let w_data: Vec<u8> = (0..rows * 256)
                .map(|j| ((i * 53 + j * 13 + j / 19) & 0xFF) as u8)
                .collect();
            let s_data: Vec<u8> = (0..rows * 8)
                .map(|j| ((i * 97 + j * 7 + 3) & 0xFF) as u8)
                .collect();
            all_weights.extend_from_slice(&w_data);
            all_scales.extend_from_slice(&s_data);

            let mut w_file = vec![0xAAu8; off as usize];
            w_file.extend_from_slice(&w_data);
            let w_path = root.join(format!("w-{i}.bin"));
            std::fs::write(&w_path, &w_file).unwrap();
            let w_idx = files.len();
            files.push(Arc::new(open_file(&w_path).unwrap()));
            weight_segments.push(PlaneSegment {
                file: w_idx,
                offset: off,
                nbytes: w_data.len(),
            });

            let mut s_file = vec![0x55u8; off as usize];
            s_file.extend_from_slice(&s_data);
            let s_path = root.join(format!("s-{i}.bin"));
            std::fs::write(&s_path, &s_file).unwrap();
            let s_idx = files.len();
            files.push(Arc::new(open_file(&s_path).unwrap()));
            scale_segments.push(PlaneSegment {
                file: s_idx,
                offset: off,
                nbytes: s_data.len(),
            });
        }

        let planes = Planes::two(
            Plane::from_segments(weight_segments, 256).unwrap(),
            Plane::from_segments(scale_segments, 8).unwrap(),
        );
        // Probe every segment boundary (0, 16, 17, 47, 48, 111, 112, 140) plus -1 sentinels.
        let ids: Vec<i64> = vec![
            0, 16, 17, 18, -1, 47, 48, 49, 111, 112, 140, 17, -1, 0, 140, 80,
        ];
        let mut expected = Vec::with_capacity(ids.len() * (256 + 8));
        for &id in &ids {
            if id < 0 {
                expected.extend(std::iter::repeat_n(0u8, 256));
            } else {
                let s = id as usize * 256;
                expected.extend_from_slice(&all_weights[s..s + 256]);
            }
        }
        for &id in &ids {
            if id < 0 {
                expected.extend(std::iter::repeat_n(0u8, 8));
            } else {
                let s = id as usize * 8;
                expected.extend_from_slice(&all_scales[s..s + 8]);
            }
        }

        for (resident, cache_bytes, resident_scales, workers) in [
            (false, 0, false, 1),
            (false, 0, true, 2),
            (false, 256 << 10, true, 2),
            (false, 256 << 10, false, 1),
            (true, 0, false, 1),
        ] {
            let mut reader = Reader::from_files(
                &files,
                &planes,
                resident,
                cache_bytes,
                ids.len(),
                Arc::default(),
                workers,
                resident_scales,
            )
            .unwrap();
            for _ in 0..2 {
                let mut actual = vec![0xA5u8; expected.len()];
                reader.gather(&planes, &ids, &mut actual).unwrap();
                assert_eq!(
                    actual, expected,
                    "mismatch for resident={resident} cache={cache_bytes} resident_scales={resident_scales}"
                );
            }
            assert!(
                reader
                    .gather(&planes, &[total_rows as i64], &mut [0; 264])
                    .is_err()
            );
        }
        // Plane::locate_row returns None on out-of-range and overflowing row IDs for both
        // single-segment and multi-segment planes instead of panicking or advancing past end.
        assert_eq!(planes.weights.locate_row(total_rows as u64), None);
        assert_eq!(planes.weights.locate_row(u64::MAX), None);
        let single_plane = Plane::single(0, 4096, 8 * 256, 256);
        assert_eq!(single_plane.locate_row(0), Some((0, 4096)));
        assert_eq!(single_plane.locate_row(7), Some((0, 4096 + 7 * 256)));
        assert_eq!(single_plane.locate_row(8), None);
        assert_eq!(single_plane.locate_row(u64::MAX), None);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn pinned_caller_disk_gather_and_cached_hits_unpin_scoped_helpers() {
        // Run from a freshly spawned thread pinned to a single CPU so we exercise both
        // `DiskReader::gather` (`workers = 2` scoped `flare-table-io-*` helpers) and
        // `copy_cached_hits` (`hits.len() >= 2048` scoped fan-out helpers) with
        // `crate::os::unpin_current_thread()` on worker entry.
        let rows = 2304usize;
        let row_bytes = 2048usize;
        let data: Vec<u8> = (0..rows * row_bytes)
            .map(|i| ((i * 31 + 7) & 0xff) as u8)
            .collect();
        let path = std::env::temp_dir().join(format!(
            "helios-engram-pinned-helpers-{}-{:?}.bin",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::write(&path, &data).unwrap();
        let file = Arc::new(open_file(&path).unwrap());
        let planes = Planes::single(Plane::single(0, 0, rows * row_bytes, row_bytes));
        // 2304 unique rows * 2048 B = 4.5 MiB = 72 64 KiB chunks (> lane_depth 64),
        // exercising both `DiskReader::gather` (`flare-table-io-1` fan-out) and
        // `copy_cached_hits` (`hit_groups.len() == 2304 >= PARALLEL_GATHER_MIN_ROWS`).
        let ids: Vec<i64> = (0..rows).map(|i| i as i64).collect();
        let mut expected = vec![0u8; ids.len() * row_bytes];
        for (slot, &id) in ids.iter().enumerate() {
            let r = id as usize;
            expected[slot * row_bytes..(slot + 1) * row_bytes]
                .copy_from_slice(&data[r * row_bytes..(r + 1) * row_bytes]);
        }

        let handle = std::thread::spawn(move || {
            crate::os::pin_current_thread(0);
            let mut reader = Reader::from_files(
                std::slice::from_ref(&file),
                &planes,
                false,
                8 << 20,
                ids.len(),
                Arc::default(),
                2,
                false,
            )
            .unwrap();
            // First gather spans 72 64 KiB reads (`lane_fanout(72, 2) == Some((2, 36))`) -> spawns `flare-table-io-1`.
            let mut out1 = vec![0xAAu8; expected.len()];
            reader.gather(&planes, &ids, &mut out1).unwrap();
            assert_eq!(out1, expected);
            // Second gather hits the row cache for all 2304 unique rows (`>= 2048` -> `copy_cached_hits` fan-out).
            let mut out2 = vec![0xBBu8; expected.len()];
            reader.gather(&planes, &ids, &mut out2).unwrap();
            assert_eq!(out2, expected);
            crate::os::unpin_current_thread();
        });
        handle.join().unwrap();
        let _ = std::fs::remove_file(&path);
    }

    #[cfg(unix)]
    struct TempFileGuard(std::path::PathBuf);

    #[cfg(unix)]
    impl TempFileGuard {
        fn new(prefix: &str, bytes: &[u8]) -> Self {
            static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let id = NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "{prefix}-{}-{id}.bin",
                std::process::id(),
            ));
            std::fs::write(&path, bytes).unwrap();
            Self(path)
        }
    }

    #[cfg(unix)]
    impl Drop for TempFileGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    #[cfg(unix)]
    #[test]
    fn private_anonymous_resident_plane_matches_memfd_bytes_without_descriptor() {
        let bytes: Vec<u8> = (0..16_384)
            .map(|i| ((i * 29 + i / 13) & 0xff) as u8)
            .collect();
        let guard = TempFileGuard::new("helios-engram-private-anon", &bytes);
        let file = Arc::new(open_file(&guard.0).unwrap());
        let plane = Plane::single(0, 113, 8192, 128);
        let shared = Resident::load(&file, &plane).unwrap();
        assert!(shared.descriptor().is_some());
        let private = Resident::load_plane_cancel(
            std::slice::from_ref(&file),
            &plane,
            ThpAdvice::Default,
            2,
            None,
            None,
            None,
            None,
            #[cfg(target_os = "linux")]
            None,
        )
        .unwrap();
        assert!(
            private.descriptor().is_none(),
            "local non-IPC resident table must use process-private anonymous mapping"
        );
        assert_eq!(private.bytes(), shared.bytes());
        assert_eq!(private.bytes(), &bytes[113..113 + 8192]);
        #[cfg(target_os = "linux")]
        {
            let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
            let prefix = format!("{:x}-", private.storage.address);
            let line = maps.lines().find(|line| line.starts_with(&prefix)).unwrap();
            let permissions = line.split_whitespace().nth(1).unwrap();
            assert_eq!(permissions, "r--p", "{line}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn private_anonymous_resident_plane_supports_multi_segment_and_thp_advice() {
        let bytes_a: Vec<u8> = (0..12_288)
            .map(|i| ((i * 31 + 7) & 0xff) as u8)
            .collect();
        let bytes_b: Vec<u8> = (0..12_288)
            .map(|i| ((i * 17 + 193) & 0xff) as u8)
            .collect();
        let guard_a = TempFileGuard::new("helios-engram-private-seg-a", &bytes_a);
        let guard_b = TempFileGuard::new("helios-engram-private-seg-b", &bytes_b);
        let files = vec![
            Arc::new(open_file(&guard_a.0).unwrap()),
            Arc::new(open_file(&guard_b.0).unwrap()),
        ];
        let plane = Plane::from_segments(
            vec![
                PlaneSegment {
                    file: 0,
                    offset: 64,
                    nbytes: 4096,
                },
                PlaneSegment {
                    file: 1,
                    offset: 128,
                    nbytes: 4096,
                },
            ],
            128,
        )
        .unwrap();
        let mut expected = Vec::with_capacity(8192);
        expected.extend_from_slice(&bytes_a[64..64 + 4096]);
        expected.extend_from_slice(&bytes_b[128..128 + 4096]);

        for advice in [ThpAdvice::Default, ThpAdvice::Huge, ThpAdvice::NoHuge] {
            let private = Resident::load_plane_cancel(
                &files,
                &plane,
                advice,
                2,
                None,
                None,
                None,
                None,
                #[cfg(target_os = "linux")]
                None,
            )
            .unwrap();
            assert!(private.descriptor().is_none());
            assert_eq!(private.bytes(), expected.as_slice());

            #[cfg(target_os = "linux")]
            {
                let smaps =
                    std::fs::read_to_string("/proc/self/smaps").expect("read /proc/self/smaps");
                let addr = private.storage.address;
                let end = addr + private.storage.nbytes;
                let mut in_vma = false;
                let mut vm_flags = None;
                for line in smaps.lines() {
                    if let Some((start_hex, end_hex)) =
                        line.split_whitespace().next().and_then(|r| r.split_once('-'))
                        && let (Ok(vma_start), Ok(vma_end)) = (
                            usize::from_str_radix(start_hex, 16),
                            usize::from_str_radix(end_hex, 16),
                        )
                    {
                        in_vma = vma_start <= addr && end <= vma_end;
                        continue;
                    }
                    if in_vma && let Some(flags_line) = line.strip_prefix("VmFlags:") {
                        vm_flags = Some(flags_line);
                        break;
                    }
                }
                let vm_flags = vm_flags.unwrap_or_else(|| {
                    panic!(
                        "missing VmFlags entry in /proc/self/smaps for [{addr:#x}, {end:#x})"
                    )
                });
                let flags: Vec<&str> = vm_flags.split_whitespace().collect();
                match advice {
                    ThpAdvice::Default => {
                        assert!(!flags.contains(&"hg"), "unexpected hg flag: {vm_flags}");
                        assert!(!flags.contains(&"nh"), "unexpected nh flag: {vm_flags}");
                    }
                    ThpAdvice::Huge => {
                        assert!(flags.contains(&"hg"), "expected hg flag: {vm_flags}");
                        assert!(!flags.contains(&"nh"), "unexpected nh flag: {vm_flags}");
                    }
                    ThpAdvice::NoHuge => {
                        assert!(flags.contains(&"nh"), "expected nh flag: {vm_flags}");
                        assert!(!flags.contains(&"hg"), "unexpected hg flag: {vm_flags}");
                    }
                }
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn anonymous_resident_mapping_rejects_zero_and_overflow_lengths() {
        assert!(ResidentMapping::anonymous(0, ThpAdvice::Default).is_err());
        assert!(ResidentMapping::anonymous(usize::MAX, ThpAdvice::Default).is_err());
        assert!(ResidentMapping::anonymous_with_hugetlb(0, ThpAdvice::Default, true).is_err());
        assert!(
            ResidentMapping::anonymous_with_hugetlb(usize::MAX, ThpAdvice::Default, true).is_err()
        );
    }

    fn cached_reader_without_disk(
        planes: &Planes,
        cache_budget: usize,
        max_rows: usize,
    ) -> CachedReader {
        CachedReader::new(
            DiskReader::test_stub(Arc::<Stats>::default()),
            planes,
            cache_budget,
            max_rows,
            false,
        )
        .unwrap()
    }

    fn staged_row_bytes(planes: &Planes, id: i64) -> (Vec<u8>, Vec<u8>) {
        let weights: Vec<u8> = (0..planes.weights.row_bytes)
            .map(|index| (id as u8).wrapping_add((index * 31) as u8))
            .collect();
        let scales: Vec<u8> = planes
            .scales
            .as_ref()
            .map(|plane| {
                (0..plane.row_bytes)
                    .map(|index| (id as u8).wrapping_add((index * 17 + 5) as u8))
                    .collect()
            })
            .unwrap_or_default();
        (weights, scales)
    }

    fn expected_lookup_groups(
        requests: &[(i64, usize)],
        is_hit: impl Fn(i64) -> bool,
    ) -> (Vec<(usize, usize)>, Vec<i64>, Vec<(usize, usize)>) {
        let mut hit_groups = Vec::new();
        let mut miss_ids = Vec::new();
        let mut miss_groups = Vec::new();
        let mut begin = 0usize;
        while begin < requests.len() {
            let id = requests[begin].0;
            let mut end = begin + 1;
            while end < requests.len() && requests[end].0 == id {
                end += 1;
            }
            if is_hit(id) {
                hit_groups.push((begin, end));
            } else {
                miss_ids.push(id);
                miss_groups.push((begin, end));
            }
            begin = end;
        }
        (hit_groups, miss_ids, miss_groups)
    }

    #[test]
    fn lookup_sorted_requests_preserves_ring_grouping_and_staging() {
        let weights_row_bytes = 8usize;
        let scales_row_bytes = 4usize;
        let rows = 1024usize;
        let planes = Planes::two(
            Plane::single(0, 0, rows * weights_row_bytes, weights_row_bytes),
            Plane::single(1, 0, rows * scales_row_bytes, scales_row_bytes),
        );
        let weights = planes.weights.row_bytes;
        let scales = planes.scale_row_bytes();
        let mut cached = cached_reader_without_disk(&planes, 4 << 20, 1024);
        for id in (0i64..512).step_by(2) {
            let (w, s) = staged_row_bytes(&planes, id);
            let inserted = cached.cache.insert_advisory(id, &w, &s);
            assert!(inserted.added && !inserted.evicted);
        }
        for unique_count in [0usize, 1, 15, 16, 17, 100] {
            cached.requests.clear();
            cached.miss_ids.clear();
            cached.miss_groups.clear();
            cached.hit_groups.clear();
            let mut next_row = 0usize;
            for id in 0..unique_count as i64 {
                for _ in 0..1 + (id as usize % 3) {
                    cached.requests.push((id, next_row));
                    next_row += 1;
                }
            }
            cached.requests.sort_unstable_by_key(|&(id, _)| id);
            let (expected_hits, expected_miss_ids, expected_miss_groups) =
                expected_lookup_groups(&cached.requests, |id| id % 2 == 0);
            let hits = cached.lookup_sorted_requests();
            assert_eq!(hits, expected_hits.len() as u64);
            assert_eq!(cached.hit_groups.len(), expected_hits.len());
            assert_eq!(cached.miss_ids, expected_miss_ids);
            assert_eq!(cached.miss_groups, expected_miss_groups);
            for (actual, expected) in cached.hit_groups.iter().zip(&expected_hits) {
                assert_eq!((actual.1, actual.2), *expected);
                assert_ne!(actual.0, 0);
            }
            let total_rows = cached.requests.len();
            let mut output = vec![0xA5u8; total_rows * (weights + scales)];
            copy_cached_hits(
                &cached.hit_groups,
                &cached.requests,
                &mut output,
                weights,
                scales,
                total_rows,
                None,
            );
            let scale_base = total_rows * weights;
            let mut expected_output = vec![0xA5u8; output.len()];
            for &(id, row) in &cached.requests {
                if id % 2 == 0 {
                    let (w, s) = staged_row_bytes(&planes, id);
                    expected_output[row * weights..(row + 1) * weights].copy_from_slice(&w);
                    expected_output[scale_base + row * scales..scale_base + (row + 1) * scales]
                        .copy_from_slice(&s);
                }
            }
            assert_eq!(
                output, expected_output,
                "single-lane staging mismatch for {unique_count} unique IDs"
            );
        }
    }

    #[test]
    fn commit_misses_prefetches_and_inserts_hashed_rows_in_order() {
        let weights_row_bytes = 8usize;
        let scales_row_bytes = 4usize;
        let rows = 4300usize;
        let planes = Planes::two(
            Plane::single(0, 0, rows * weights_row_bytes, weights_row_bytes),
            Plane::single(1, 0, rows * scales_row_bytes, scales_row_bytes),
        );
        let weights = planes.weights.row_bytes;
        let scales = planes.scale_row_bytes();
        let mut cached = cached_reader_without_disk(&planes, 4 << 20, 512);
        for count in [1usize, 15, 16, 17, 40] {
            cached.requests.clear();
            cached.miss_ids.clear();
            cached.miss_groups.clear();
            cached.hit_groups.clear();
            let ids: Vec<i64> = (0..count as i64)
                .map(|id| id * 7 + count as i64 * 100)
                .collect();
            cached.miss_ids.extend_from_slice(&ids);
            for (index, &id) in ids.iter().enumerate() {
                let (w, s) = staged_row_bytes(&planes, id);
                cached.miss_output[index * weights..(index + 1) * weights].copy_from_slice(&w);
                cached.miss_output
                    [count * weights + index * scales..count * weights + (index + 1) * scales]
                    .copy_from_slice(&s);
            }
            cached.pending_commit = Some([weights, scales]);
            cached.commit_misses();
            assert!(cached.miss_ids.is_empty());
            for &id in &ids {
                let (w, s) = staged_row_bytes(&planes, id);
                let mut expected = w;
                expected.extend_from_slice(&s);
                assert_eq!(cached.cache.get(id), Some(expected.as_slice()));
            }
        }
    }

    #[test]
    fn cached_reader_parallel_multi_lane_hits_cover_scales_padding_empty_lane_and_single_plane() {
        // 1. Two-plane (weights + scales) gather above PARALLEL_GATHER_MIN_ROWS across three
        //    lanes, including an empty lane, cross-lane duplicates, and `-1` padding rows.
        let weights = 64usize;
        let scales = 8usize;
        let plane_rows = 16_384usize;
        let planes = Planes::two(
            Plane::single(0, 0, plane_rows * weights, weights),
            Plane::single(1, 0, plane_rows * scales, scales),
        );
        let unique_rows = PARALLEL_GATHER_MIN_ROWS + 512;
        let mut reader = Reader {
            data: Data::Cached(Box::new(cached_reader_without_disk(
                &planes,
                4 << 20,
                unique_rows * 2,
            ))),
            stats: Arc::default(),
            gather_threads: 4,
            priority_layer: 0,
            preemptible: false,
            numa_node: None,
        };
        if let Data::Cached(cached) = &mut reader.data {
            for id in 0..unique_rows as i64 {
                let (w, s) = staged_row_bytes(&planes, id);
                let inserted = cached.cache.insert_advisory(id, &w, &s);
                assert!(inserted.added && !inserted.evicted);
            }
        }
        let mut lane0_ids: Vec<i64> = (0..unique_rows as i64).step_by(2).collect();
        lane0_ids.push(-1);
        lane0_ids.push(0);
        let lane1_ids: Vec<i64> = Vec::new();
        let mut lane2_ids: Vec<i64> = (1..unique_rows as i64).step_by(2).collect();
        lane2_ids.push(0);
        lane2_ids.push(-1);
        let mut lane0_w = vec![0xA5u8; lane0_ids.len() * weights];
        let mut lane0_s = vec![0xA5u8; lane0_ids.len() * scales];
        let mut lane1_w = Vec::new();
        let mut lane1_s = Vec::new();
        let mut lane2_w = vec![0xA5u8; lane2_ids.len() * weights];
        let mut lane2_s = vec![0xA5u8; lane2_ids.len() * scales];
        let pending = {
            let lane_ids: [&[i64]; 3] = [&lane0_ids, &lane1_ids, &lane2_ids];
            let mut lane_outputs = [
                LaneOutput {
                    weights: &mut lane0_w,
                    scales: Some(&mut lane0_s),
                },
                LaneOutput {
                    weights: &mut lane1_w,
                    scales: Some(&mut lane1_s),
                },
                LaneOutput {
                    weights: &mut lane2_w,
                    scales: Some(&mut lane2_s),
                },
            ];
            reader
                .gather_batch_into_lanes(&planes, &lane_ids, &mut lane_outputs, 1)
                .unwrap()
        };
        assert!(!pending);
        for (ids, got_w, got_s) in [
            (&lane0_ids, &lane0_w, &lane0_s),
            (&lane1_ids, &lane1_w, &lane1_s),
            (&lane2_ids, &lane2_w, &lane2_s),
        ] {
            for (row_idx, &id) in ids.iter().enumerate() {
                let got_w_row = &got_w[row_idx * weights..(row_idx + 1) * weights];
                let got_s_row = &got_s[row_idx * scales..(row_idx + 1) * scales];
                if id < 0 {
                    assert!(got_w_row.iter().all(|&b| b == 0));
                    assert!(got_s_row.iter().all(|&b| b == 0));
                } else {
                    let (exp_w, exp_s) = staged_row_bytes(&planes, id);
                    assert_eq!(got_w_row, exp_w.as_slice());
                    assert_eq!(got_s_row, exp_s.as_slice());
                }
            }
        }

        // 2. Single-plane (`scales: None`) gather above PARALLEL_GATHER_MIN_ROWS.
        let single_planes = Planes::single(Plane::single(0, 0, plane_rows * weights, weights));
        let mut single_reader = Reader {
            data: Data::Cached(Box::new(cached_reader_without_disk(
                &single_planes,
                4 << 20,
                unique_rows * 2,
            ))),
            stats: Arc::default(),
            gather_threads: 4,
            priority_layer: 0,
            preemptible: false,
            numa_node: None,
        };
        if let Data::Cached(cached) = &mut single_reader.data {
            for id in 0..unique_rows as i64 {
                let (w, s) = staged_row_bytes(&single_planes, id);
                assert!(s.is_empty());
                let inserted = cached.cache.insert_advisory(id, &w, &[]);
                assert!(inserted.added && !inserted.evicted);
            }
        }
        let mut s_lane0_w = vec![0xA5u8; lane0_ids.len() * weights];
        let mut s_lane2_w = vec![0xA5u8; lane2_ids.len() * weights];
        let pending = {
            let lane_ids: [&[i64]; 2] = [&lane0_ids, &lane2_ids];
            let mut lane_outputs = [
                LaneOutput {
                    weights: &mut s_lane0_w,
                    scales: None,
                },
                LaneOutput {
                    weights: &mut s_lane2_w,
                    scales: None,
                },
            ];
            single_reader
                .gather_batch_into_lanes(&single_planes, &lane_ids, &mut lane_outputs, 2)
                .unwrap()
        };
        assert!(!pending);
        for (ids, got_w) in [(&lane0_ids, &s_lane0_w), (&lane2_ids, &s_lane2_w)] {
            for (row_idx, &id) in ids.iter().enumerate() {
                let got_w_row = &got_w[row_idx * weights..(row_idx + 1) * weights];
                if id < 0 {
                    assert!(got_w_row.iter().all(|&b| b == 0));
                } else {
                    let (exp_w, _) = staged_row_bytes(&single_planes, id);
                    assert_eq!(got_w_row, exp_w.as_slice());
                }
            }
        }
    }

    #[test]
    #[ignore = "microbenchmark"]
    fn benchmark_sorted_row_cache_lookup_and_hit_copy() {
        const ITERATIONS: usize = 16;
        const POPULATED_ROWS: usize = 1_500_000;
        const ROWS: usize = 65_536;
        const WEIGHT_BYTES: usize = 256;
        const SCALE_BYTES: usize = 8;
        const ROW_BYTES: usize = WEIGHT_BYTES + SCALE_BYTES;
        const CACHE_BUDGET: usize = 768 << 20;
        let plane_rows = 2_000_000usize;
        let planes = Planes::two(
            Plane::single(0, 0, plane_rows * WEIGHT_BYTES, WEIGHT_BYTES),
            Plane::single(0, 0, plane_rows * SCALE_BYTES, SCALE_BYTES),
        );
        let max_rows = ROWS;
        let cache_bytes = CACHE_BUDGET + CachedReader::workspace_bytes(&planes, max_rows).unwrap();
        let mut reader = Reader {
            data: Data::Cached(Box::new(
                CachedReader::new(
                    DiskReader::test_stub(Arc::<Stats>::default()),
                    &planes,
                    cache_bytes,
                    max_rows,
                    false,
                )
                .unwrap(),
            )),
            stats: Arc::default(),
            gather_threads: default_gather_threads(),
            priority_layer: 0,
            preemptible: false,
            numa_node: None,
        };
        let weights_row = vec![0x5Au8; WEIGHT_BYTES];
        let scales_row = vec![0x3Cu8; SCALE_BYTES];
        let resident_ids: Vec<i64> = if let Data::Cached(cached) = &mut reader.data {
            assert!(
                cached.cache.capacity() >= POPULATED_ROWS,
                "RowCache capacity {} is below {POPULATED_ROWS}",
                cached.cache.capacity()
            );
            assert!(cached.cache.bytes() <= CACHE_BUDGET);
            for id in 0..POPULATED_ROWS as i64 {
                cached.cache.insert(id, &weights_row, &scales_row);
            }
            (0..POPULATED_ROWS as i64)
                .filter(|&id| cached.cache.get(id).is_some())
                .collect()
        } else {
            unreachable!()
        };
        assert!(
            resident_ids.len() >= 1_400_000,
            "expected DRAM-resident working set, got {} rows",
            resident_ids.len()
        );
        // Generate independent pseudo-random unsorted draws with replacement across the
        // DRAM-resident working set.
        let batches: Vec<Vec<i64>> = (0..ITERATIONS)
            .map(|iter| {
                let mut x = (iter as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                (0..ROWS)
                    .map(|_| {
                        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
                        let mut z = x;
                        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                        z ^= z >> 31;
                        resident_ids[(z as usize) % resident_ids.len()]
                    })
                    .collect()
            })
            .collect();

        let mut output = vec![0xA5u8; ROWS * ROW_BYTES];
        let mut single_durations = Vec::with_capacity(ITERATIONS);
        for ids in &batches {
            let start = Instant::now();
            let pending = reader
                .gather_into_output(&planes, ids, &mut output)
                .unwrap();
            assert!(!pending);
            single_durations.push(start.elapsed().as_nanos());
        }
        single_durations.sort_unstable();
        let single_median = single_durations[single_durations.len() / 2];

        let half = ROWS / 2;
        let mut lane0_w = vec![0xA5u8; half * WEIGHT_BYTES];
        let mut lane0_s = vec![0xA5u8; half * SCALE_BYTES];
        let mut lane1_w = vec![0xA5u8; half * WEIGHT_BYTES];
        let mut lane1_s = vec![0xA5u8; half * SCALE_BYTES];
        let mut lane_durations = Vec::with_capacity(ITERATIONS);
        for (seq, ids) in batches.iter().enumerate() {
            let lane_ids: [&[i64]; 2] = [&ids[..half], &ids[half..]];
            let start = Instant::now();
            let pending = {
                let mut lane_outputs = [
                    LaneOutput {
                        weights: &mut lane0_w,
                        scales: Some(&mut lane0_s),
                    },
                    LaneOutput {
                        weights: &mut lane1_w,
                        scales: Some(&mut lane1_s),
                    },
                ];
                reader
                    .gather_batch_into_lanes(&planes, &lane_ids, &mut lane_outputs, seq as u64 + 1)
                    .unwrap()
            };
            assert!(!pending);
            lane_durations.push(start.elapsed().as_nanos());
        }
        lane_durations.sort_unstable();
        let lane_median = lane_durations[lane_durations.len() / 2];

        println!(
            "engram row cache microbenchmark (resident={}, query={ROWS}, row_bytes={ROW_BYTES}, iters={ITERATIONS}):\n  \
             single-lane: median={:.3} ms ({:.2} ns/row)\n  \
             2-lane coalesced: median={:.3} ms ({:.2} ns/row)",
            resident_ids.len(),
            single_median as f64 / 1e6,
            single_median as f64 / ROWS as f64,
            lane_median as f64 / 1e6,
            lane_median as f64 / ROWS as f64,
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn private_resident_hugetlb_keeps_rw_or_falls_back_cleanly() {
        let payload: Vec<u8> = (0..8192).map(|i| ((i * 19 + 5) & 0xff) as u8).collect();
        let plane = Plane::single(0, 0, payload.len(), 128);
        let resident = Resident::initialize_with_backing_and_hugetlb(
            &plane,
            ThpAdvice::Huge,
            true,
            true,
            |address, extent, _| {
                assert!(extent >= payload.len());
                unsafe {
                    std::ptr::copy_nonoverlapping(payload.as_ptr(), address as *mut u8, payload.len());
                }
                Ok(())
            },
        )
        .unwrap();
        assert!(resident.descriptor().is_none());
        assert_eq!(resident.bytes(), payload.as_slice());

        let maps = std::fs::read_to_string("/proc/self/maps").expect("read /proc/self/maps");
        let addr = resident.storage.address;
        let end = addr + resident.storage.nbytes;
        let perms = maps
            .lines()
            .find_map(|line| {
                let mut fields = line.split_whitespace();
                let (s, e) = fields.next()?.split_once('-')?;
                let vma_start = usize::from_str_radix(s, 16).ok()?;
                let vma_end = usize::from_str_radix(e, 16).ok()?;
                (vma_start <= addr && end <= vma_end).then(|| fields.next().unwrap_or(""))
            })
            .expect("resident VMA present in /proc/self/maps");

        if resident.storage.is_hugetlb() {
            assert_eq!(resident.storage.nbytes, crate::os::HUGETLB_2MB);
            assert_eq!(addr % crate::os::HUGETLB_2MB, 0);
            assert!(crate::os::is_hugetlb_mapping(addr));
            assert_eq!(
                crate::os::host_mapping_len(addr, payload.len()),
                crate::os::HUGETLB_2MB
            );
            assert!(
                perms.starts_with("rw-"),
                "HugeTLB resident VMA must remain writable for cuMemHostRegister FOLL_WRITE, got {perms}"
            );
        } else {
            assert!(!crate::os::is_hugetlb_mapping(addr));
            assert_eq!(
                crate::os::host_mapping_len(addr, payload.len()),
                payload.len()
            );
            assert_eq!(
                resident.storage.nbytes,
                payload.len().next_multiple_of(crate::os::page_size())
            );
            assert!(
                perms.starts_with("r--"),
                "Fallback anonymous resident VMA must be read-only, got {perms}"
            );
        }

        drop(resident);
        assert!(
            !crate::os::is_hugetlb_mapping(addr),
            "ResidentMapping::drop must remove HugeTLB tracking entry before VA reuse"
        );
        assert_eq!(
            crate::os::host_mapping_len(addr, payload.len()),
            payload.len()
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn private_resident_hugetlb_with_nonzero_skip_tracks_base_and_clears_on_drop() {
        let payload: Vec<u8> = (0..8192).map(|i| ((i * 23 + 11) & 0xff) as u8).collect();
        let skip = 113usize;
        let plane = Plane::single(0, skip as u64, payload.len(), 128);
        assert_eq!(plane.resident_skip(), skip);
        let unrounded_extent = plane.resident_bytes().unwrap();
        assert_ne!(unrounded_extent % crate::os::HUGETLB_2MB, 0);

        let resident = Resident::initialize_with_backing_and_hugetlb(
            &plane,
            ThpAdvice::Huge,
            true,
            true,
            |address, extent, required| {
                assert_eq!(extent, unrounded_extent);
                assert_eq!(required, skip + payload.len());
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        payload.as_ptr(),
                        (address + skip) as *mut u8,
                        payload.len(),
                    );
                }
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(resident.bytes(), payload.as_slice());

        let base_addr = resident.storage.address;
        if resident.storage.is_hugetlb() {
            assert_eq!(base_addr % crate::os::HUGETLB_2MB, 0);
            assert_eq!(resident.storage.nbytes, crate::os::HUGETLB_2MB);
            assert!(crate::os::is_hugetlb_mapping(base_addr));
            assert_eq!(
                crate::os::host_mapping_len(base_addr, unrounded_extent),
                crate::os::HUGETLB_2MB
            );
            assert_eq!(
                crate::os::host_mapping_len(base_addr, payload.len()),
                crate::os::HUGETLB_2MB
            );
        } else {
            assert!(!crate::os::is_hugetlb_mapping(base_addr));
            assert_eq!(
                crate::os::host_mapping_len(base_addr, unrounded_extent),
                unrounded_extent
            );
        }

        drop(resident);
        assert!(!crate::os::is_hugetlb_mapping(base_addr));
        assert_eq!(
            crate::os::host_mapping_len(base_addr, unrounded_extent),
            unrounded_extent
        );
    }

    #[cfg(unix)]
    #[test]
    fn numa_reader_loading_and_gathering_fail_soft_and_preserve_data() {
        let rows = 512usize;
        let row_bytes = 256usize;
        let scale_bytes = 16usize;
        let payload: Vec<u8> = (0..rows * (row_bytes + scale_bytes))
            .map(|i| ((i * 29 + 3) & 0xff) as u8)
            .collect();
        let file_guard = TempFileGuard::new("helios-engram-numa-reader", &payload);
        let file = Arc::new(open_file(&file_guard.0).unwrap());
        let planes = Planes::two(
            Plane::single(0, 0, rows * row_bytes, row_bytes),
            Plane::single(0, (rows * row_bytes) as u64, rows * scale_bytes, scale_bytes),
        );
        let ids: Vec<i64> = (0..rows).map(|i| if i % 19 == 0 { -1 } else { i as i64 }).collect();
        let mut expected = vec![0u8; rows * (row_bytes + scale_bytes)];
        for (slot, &id) in ids.iter().enumerate() {
            if id >= 0 {
                let r = id as usize;
                expected[slot * row_bytes..(slot + 1) * row_bytes]
                    .copy_from_slice(&payload[r * row_bytes..(r + 1) * row_bytes]);
                let s_src = rows * row_bytes + r * scale_bytes;
                let s_dst = rows * row_bytes + slot * scale_bytes;
                expected[s_dst..s_dst + scale_bytes]
                    .copy_from_slice(&payload[s_src..s_src + scale_bytes]);
            }
        }
        // Test None, node 0, and non-existent u32::MAX (fail-soft) across RAM and cached disk.
        for numa_node in [None, Some(0), Some(u32::MAX)] {
            for (resident, cache_bytes) in [(true, 0), (false, 4 << 20)] {
                let mut reader = Reader::from_files_with_progress_cancel_on_node(
                    std::slice::from_ref(&file),
                    &planes,
                    resident,
                    RowCacheInit::from_budget(cache_bytes),
                    ids.len(),
                    Arc::default(),
                    2,
                    false,
                    ThpAdvice::Default,
                    2,
                    None,
                    None,
                    None,
                    None,
                    #[cfg(target_os = "linux")]
                    None,
                    numa_node,
                    DiskConfig::disabled(),
                )
                .unwrap()
                .with_gather_threads(4)
                .with_numa_node(numa_node);
                let mut out = vec![0x5Au8; expected.len()];
                reader.gather(&planes, &ids, &mut out).unwrap();
                assert_eq!(out, expected);
            }
        }
    }

    fn unique_test_path(prefix: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!(
            "{prefix}-{}-{}.bin",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ))
    }

    #[test]
    #[cfg(unix)]
    fn parameterized_read_block_parity_sparse_bytes_and_boundary_crossings() {
        let rows = 30_000usize;
        let w_row = 80usize;
        let s_row = 16usize;
        let weights_offset = 137usize;
        let weights_nbytes = rows * w_row;
        let scales_offset = weights_offset + weights_nbytes + 53;
        let scales_nbytes = rows * s_row;
        let total_bytes = scales_offset + scales_nbytes;
        let bytes: Vec<u8> = (0..total_bytes)
            .map(|index| ((index * 37 + index / 251) & 0xff) as u8)
            .collect();
        let path = unique_test_path("helios-engram-read-block-parity");
        std::fs::write(&path, &bytes).unwrap();
        let planes = Planes::two(
            Plane::single(0, weights_offset as u64, weights_nbytes, w_row),
            Plane::single(0, scales_offset as u64, scales_nbytes, s_row),
        );
        // Row 4 crosses a 512 B boundary and row 203 crosses a 4096 B boundary
        // for the unaligned weights plane; the sparse rows sit >64 KiB apart.
        let ids = [-1i64, 4, 203, 5_003, 10_007, 15_013, 20_011, 25_003];
        let mut expected = vec![0u8; ids.len() * (w_row + s_row)];
        let scale_base = ids.len() * w_row;
        for (slot, &id) in ids.iter().enumerate() {
            if id < 0 {
                continue;
            }
            let row = id as usize;
            let source = weights_offset + row * w_row;
            expected[slot * w_row..(slot + 1) * w_row]
                .copy_from_slice(&bytes[source..source + w_row]);
            let scale_source = scales_offset + row * s_row;
            expected[scale_base + slot * s_row..scale_base + (slot + 1) * s_row]
                .copy_from_slice(&bytes[scale_source..scale_source + s_row]);
        }
        // The full parameterized geometry check runs on buffered file handles so
        // it is portable to both 512e and 4Kn filesystems.
        let buffered = [Arc::new(File::open(&path).unwrap())];
        let mut bytes_by_block = Vec::new();
        for read_block in [512usize, 1024, 2048, 4096] {
            let config = DiskConfig {
                keepalive_ms: 0,
                read_batch: Some(1),
                mlock_row_cache: false,
                read_block_override: Some(read_block),
            };
            let stats = Arc::new(Stats::default());
            let mut reader = DiskReader::from_files_with_config(
                &buffered,
                &planes,
                false,
                stats.clone(),
                1,
                4,
                config,
            )
            .unwrap();
            assert_eq!(reader.read_block, read_block);
            let mut output = vec![0xA5u8; expected.len()];
            reader
                .gather(
                    &planes,
                    &ids,
                    &mut output,
                    GatherPriority {
                        sequence: 0,
                        layer: 0,
                    },
                    false,
                )
                .unwrap();
            assert_eq!(output, expected, "buffered read_block {read_block}");
            assert!(stats.disk_reads.load(Ordering::Relaxed) > 0);
            assert_eq!(stats.pad_reads.load(Ordering::Relaxed), 0);
            bytes_by_block.push(stats.disk_bytes.load(Ordering::Relaxed));
        }
        assert!(
            bytes_by_block.windows(2).all(|pair| pair[0] < pair[1]),
            "larger sparse read blocks must transfer more bytes: {bytes_by_block:?}"
        );
        // Live O_DIRECT coverage uses 4096 B plus whatever alignment the file
        // actually accepts, never forcing 512 B O_DIRECT on a 4Kn filesystem.
        let direct = [Arc::new(open_file(&path).unwrap())];
        let detected = crate::os::direct_io_alignment(direct[0].as_ref());
        let mut direct_blocks = vec![4096usize];
        if detected < 4096 {
            direct_blocks.push(detected);
        }
        for read_block in direct_blocks {
            let config = DiskConfig {
                keepalive_ms: 0,
                read_batch: Some(1),
                mlock_row_cache: false,
                read_block_override: Some(read_block),
            };
            let stats = Arc::new(Stats::default());
            let mut reader = DiskReader::from_files_with_config(
                &direct,
                &planes,
                false,
                stats.clone(),
                1,
                4,
                config,
            )
            .unwrap();
            assert_eq!(reader.read_block, read_block);
            let mut output = vec![0xA5u8; expected.len()];
            reader
                .gather(
                    &planes,
                    &ids,
                    &mut output,
                    GatherPriority {
                        sequence: 0,
                        layer: 0,
                    },
                    false,
                )
                .unwrap();
            assert_eq!(output, expected, "direct read_block {read_block}");
            assert!(stats.disk_reads.load(Ordering::Relaxed) > 0);
            assert_eq!(stats.pad_reads.load(Ordering::Relaxed), 0);
        }
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    #[cfg(unix)]
    fn parameterized_read_block_accepts_eof_short_reads_and_reports_truncation() {
        fn run_eof_case(read_block: usize, direct: bool) {
            let path = unique_test_path("helios-engram-read-block-eof");
            let row_bytes = 40usize;
            let plane_offset = read_block + 10;
            let plane_nbytes = row_bytes * 2;
            let file_len = read_block + 100;
            let bytes: Vec<u8> = (0..file_len)
                .map(|index| ((index * 31 + 11) & 0xff) as u8)
                .collect();
            std::fs::write(&path, &bytes).unwrap();
            let file = if direct {
                open_file(&path).unwrap()
            } else {
                File::open(&path).unwrap()
            };
            let files = [Arc::new(file)];
            let planes = Planes::single(Plane::single(
                0,
                plane_offset as u64,
                plane_nbytes,
                row_bytes,
            ));
            let config = DiskConfig {
                keepalive_ms: 0,
                read_batch: Some(1),
                mlock_row_cache: false,
                read_block_override: Some(read_block),
            };
            let stats = Arc::new(Stats::default());
            let mut reader = DiskReader::from_files_with_config(
                &files,
                &planes,
                false,
                stats.clone(),
                1,
                4,
                config,
            )
            .unwrap();
            assert_eq!(reader.read_block, read_block);
            let ids = [0i64, 1];
            let mut output = vec![0u8; plane_nbytes];
            reader
                .gather(
                    &planes,
                    &ids,
                    &mut output,
                    GatherPriority {
                        sequence: 0,
                        layer: 0,
                    },
                    false,
                )
                .unwrap();
            assert_eq!(
                output,
                bytes[plane_offset..plane_offset + plane_nbytes],
                "short read at EOF must be accepted when count >= required (direct={direct}, block={read_block})"
            );

            // Truncate below the required span: the same aligned read returns
            // fewer bytes than the fragment needs and must fail.
            std::fs::OpenOptions::new()
                .write(true)
                .open(&path)
                .unwrap()
                .set_len((read_block + 10) as u64)
                .unwrap();
            let mut second = vec![0u8; plane_nbytes];
            assert!(
                reader
                    .gather(
                        &planes,
                        &ids,
                        &mut second,
                        GatherPriority {
                            sequence: 1,
                            layer: 0,
                        },
                        false,
                    )
                    .is_err(),
                "truncated read at block {read_block} (direct={direct}) must fail"
            );
            std::fs::remove_file(&path).unwrap();
        }

        // Buffered handles cover every geometry on every filesystem.
        for read_block in [512usize, 1024, 4096] {
            run_eof_case(read_block, false);
        }

        // Live O_DIRECT coverage uses 4096 B plus the probed alignment when
        // smaller than 4096 B; a 4Kn filesystem never sees a forced 512 B read.
        let probe_path = unique_test_path("helios-engram-read-block-align-probe");
        std::fs::write(&probe_path, vec![0u8; 16 * BLOCK]).unwrap();
        let probe = open_file(&probe_path).unwrap();
        let detected = crate::os::direct_io_alignment(&probe);
        drop(probe);
        std::fs::remove_file(&probe_path).unwrap();
        run_eof_case(4096, true);
        if detected < 4096 {
            run_eof_case(detected, true);
        }
    }

    #[test]
    #[cfg(unix)]
    fn unix_lane_read_batch_padding_namespace_and_keepalive_isolation() {
        let path = unique_test_path("helios-engram-lane-discard");
        let file_bytes: Vec<u8> = (0..256 * BLOCK)
            .map(|index| ((index * 17 + index / 97) & 0xff) as u8)
            .collect();
        std::fs::write(&path, &file_bytes).unwrap();
        let files = [Arc::new(open_file(&path).unwrap())];

        // Small sparse batch: depth 8 and read_batch 8 emit 5 pads.
        let mut lane =
            UnixLane::<RealUring>::new(8, &files, &[0], BLOCK, 8, false, 0).unwrap();
        let stats = Arc::new(Stats::default());
        let reads: Vec<Read> = [0u64, 4, 16]
            .iter()
            .map(|&block| Read {
                file: 0,
                offset: block * BLOCK as u64,
                nbytes: BLOCK,
                required: BLOCK,
                fragments: 0..1,
            })
            .enumerate()
            .map(|(index, mut read)| {
                read.fragments = index..index + 1;
                read
            })
            .collect();
        let fragments: Vec<Fragment> = reads
            .iter()
            .enumerate()
            .map(|(index, read)| Fragment {
                file: 0,
                source: read.offset,
                destination: index * BLOCK,
                nbytes: BLOCK,
            })
            .collect();
        let mut output = vec![0u8; 3 * BLOCK];
        lane.gather(
            &reads,
            &fragments,
            UnixOutput {
                address: output.as_mut_ptr() as usize,
                len: output.len(),
            },
            &stats,
        )
        .unwrap();
        assert_eq!(stats.disk_reads.load(Ordering::Relaxed), 3);
        assert_eq!(stats.pad_reads.load(Ordering::Relaxed), 5);
        // Foreground completion is decoupled from late pad completions; drain
        // explicitly only where the test asserts zero leftover discards.
        lane.drain_held();
        assert_eq!(lane.real_queued, 0);
        assert_eq!(lane.real_in_flight, 0);
        assert_eq!(lane.discard_queued, 0);
        assert_eq!(lane.discard_in_flight, 0);
        assert_eq!(lane.free_slots.len(), 8);
        assert_eq!(lane.keepalive_state, KeepaliveState::Idle);
        for (index, read) in reads.iter().enumerate() {
            let start = read.offset as usize;
            assert_eq!(
                &output[index * BLOCK..(index + 1) * BLOCK],
                &file_bytes[start..start + BLOCK]
            );
        }
        // 8 reads at depth 8 already meet the batch threshold: zero pads.
        let stats8 = Arc::new(Stats::default());
        let reads8: Vec<Read> = (0..8)
            .map(|index| Read {
                file: 0,
                offset: (index * 4 * BLOCK) as u64,
                nbytes: BLOCK,
                required: BLOCK,
                fragments: index..index + 1,
            })
            .collect();
        let fragments8: Vec<Fragment> = reads8
            .iter()
            .enumerate()
            .map(|(index, read)| Fragment {
                file: 0,
                source: read.offset,
                destination: index * BLOCK,
                nbytes: BLOCK,
            })
            .collect();
        let mut output8 = vec![0u8; 8 * BLOCK];
        lane.gather(
            &reads8,
            &fragments8,
            UnixOutput {
                address: output8.as_mut_ptr() as usize,
                len: output8.len(),
            },
            &stats8,
        )
        .unwrap();
        assert_eq!(stats8.disk_reads.load(Ordering::Relaxed), 8);
        assert_eq!(stats8.pad_reads.load(Ordering::Relaxed), 0);
        lane.drain_held();
        assert_eq!(lane.discard_in_flight, 0);

        // 20 reads through an 8-slot lane still emit zero pads.
        let stats20 = Arc::new(Stats::default());
        let reads20: Vec<Read> = (0..20)
            .map(|index| Read {
                file: 0,
                offset: (index * 3 * BLOCK) as u64,
                nbytes: BLOCK,
                required: BLOCK,
                fragments: index..index + 1,
            })
            .collect();
        let fragments20: Vec<Fragment> = reads20
            .iter()
            .enumerate()
            .map(|(index, read)| Fragment {
                file: 0,
                source: read.offset,
                destination: index * BLOCK,
                nbytes: BLOCK,
            })
            .collect();
        let mut output20 = vec![0u8; 20 * BLOCK];
        lane.gather(
            &reads20,
            &fragments20,
            UnixOutput {
                address: output20.as_mut_ptr() as usize,
                len: output20.len(),
            },
            &stats20,
        )
        .unwrap();
        assert_eq!(stats20.disk_reads.load(Ordering::Relaxed), 20);
        assert_eq!(stats20.pad_reads.load(Ordering::Relaxed), 0);
        lane.drain_held();
        assert_eq!(lane.discard_in_flight, 0);

        drop(lane);
        // read_batch = 1 disables padding entirely.
        {
            let mut lane_one =
                UnixLane::<RealUring>::new(8, &files, &[0], BLOCK, 1, false, 0).unwrap();
            assert!(!lane_one.has_discard_buffer());
            let stats_one = Arc::new(Stats::default());
            let mut output_one = vec![0u8; 3 * BLOCK];
            lane_one
                .gather(
                    &reads,
                    &fragments,
                    UnixOutput {
                        address: output_one.as_mut_ptr() as usize,
                        len: output_one.len(),
                    },
                    &stats_one,
                )
                .unwrap();
            assert_eq!(stats_one.disk_reads.load(Ordering::Relaxed), 3);
            assert_eq!(stats_one.pad_reads.load(Ordering::Relaxed), 0);
        }

        // Keepalive discard completion never corrupts output, slots, or slot_read.
        {
            let mut lane_ka =
                UnixLane::<RealUring>::new(8, &files, &[0], BLOCK, 1, true, 0).unwrap();
            let stats_ka = Arc::new(Stats::default());
            assert_eq!(
                lane_ka.issue_keepalive_read(&stats_ka),
                KeepaliveSubmit::Submitted
            );
            assert_eq!(stats_ka.keepalive_reads.load(Ordering::Relaxed), 1);
            assert_eq!(lane_ka.keepalive_state, KeepaliveState::InFlight);
            assert_eq!(lane_ka.discard_in_flight, 1);
            let mut output_ka = vec![0xA5u8; 3 * BLOCK];
            lane_ka
                .gather(
                    &reads,
                    &fragments,
                    UnixOutput {
                        address: output_ka.as_mut_ptr() as usize,
                        len: output_ka.len(),
                    },
                    &stats_ka,
                )
                .unwrap();
            lane_ka.drain_held();
            assert_eq!(stats_ka.keepalive_reads.load(Ordering::Relaxed), 1);
            assert_eq!(stats_ka.disk_reads.load(Ordering::Relaxed), 3);
            assert_eq!(stats_ka.pad_reads.load(Ordering::Relaxed), 0);
            assert_eq!(lane_ka.keepalive_state, KeepaliveState::Idle);
            assert_eq!(lane_ka.real_queued, 0);
            assert_eq!(lane_ka.real_in_flight, 0);
            assert_eq!(lane_ka.discard_queued, 0);
            assert_eq!(lane_ka.discard_in_flight, 0);
            let mut free: Vec<_> = lane_ka.free_slots.iter().copied().collect();
            free.sort_unstable();
            assert_eq!(free, (0..8).collect::<Vec<u16>>());
            assert!(lane_ka.slot_read.iter().all(|&read| read < 3));
            for (index, read) in reads.iter().enumerate() {
                let start = read.offset as usize;
                assert_eq!(
                    &output_ka[index * BLOCK..(index + 1) * BLOCK],
                    &file_bytes[start..start + BLOCK]
                );
            }
        }

        // drain_held waits for a submitted keepalive completion and never
        // returns its DISCARD user_data as a free slot.
        {
            let mut lane_drain =
                UnixLane::<RealUring>::new(8, &files, &[0], BLOCK, 1, true, 0).unwrap();
            let stats_drain = Arc::new(Stats::default());
            assert_eq!(
                lane_drain.issue_keepalive_read(&stats_drain),
                KeepaliveSubmit::Submitted
            );
            assert_eq!(lane_drain.keepalive_state, KeepaliveState::InFlight);
            lane_drain.drain_held();
            assert_eq!(lane_drain.keepalive_state, KeepaliveState::Idle);
            assert_eq!(lane_drain.discard_in_flight, 0);
            assert_eq!(lane_drain.real_in_flight, 0);
            let mut drained_slots: Vec<_> = lane_drain.free_slots.iter().copied().collect();
            drained_slots.sort_unstable();
            assert_eq!(drained_slots, (0..8).collect::<Vec<u16>>());
        }

        // A mid-window panic with a keepalive in flight drains both real and
        // discard completions without pushing a discard tag into free_slots.
        {
            let mut lane_panic =
                UnixLane::<RealUring>::new(8, &files, &[0], BLOCK, 1, true, 0).unwrap();
            let stats_panic = Arc::new(Stats::default());
            assert_eq!(
                lane_panic.issue_keepalive_read(&stats_panic),
                KeepaliveSubmit::Submitted
            );
            let mut scratch = vec![0u8; 3 * BLOCK];
            let bad_output = UnixOutput {
                address: scratch.as_mut_ptr() as usize,
                len: 0,
            };
            assert!(
                lane_panic
                    .gather(&reads, &fragments, bad_output, &stats_panic)
                    .is_err()
            );
            assert!(lane_panic.broken.is_some());
            assert_eq!(lane_panic.real_in_flight, 0);
            assert_eq!(lane_panic.discard_in_flight, 0);
            assert_eq!(lane_panic.real_queued, 0);
            assert_eq!(lane_panic.discard_queued, 0);
            assert_eq!(lane_panic.keepalive_state, KeepaliveState::Idle);
            let mut panic_slots: Vec<_> = lane_panic.free_slots.iter().copied().collect();
            panic_slots.sort_unstable();
            assert_eq!(
                panic_slots.len(),
                7,
                "the panicking real slot stays quarantined, while other real slots return and no discard tag is pushed"
            );
            assert!(panic_slots.windows(2).all(|pair| pair[0] != pair[1]));
            assert!(panic_slots.iter().all(|&slot| (slot as usize) < 8));
        }
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    #[cfg(unix)]
    fn disk_reader_read_batch_and_keepalive_methods_track_stats_cleanly() {
        let row_bytes = 64usize;
        let root = std::env::temp_dir().join(format!(
            "helios-engram-disk-reader-pad-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&root).unwrap();
        let paths: Vec<_> = (0..3).map(|index| root.join(format!("{index}.bin"))).collect();
        let file_contents: Vec<Vec<u8>> = (0..3)
            .map(|index| {
                (0..16 * BLOCK)
                    .map(|offset| ((offset * 19 + index * 53) & 0xff) as u8)
                    .collect()
            })
            .collect();
        for (path, bytes) in paths.iter().zip(&file_contents) {
            std::fs::write(path, bytes).unwrap();
        }
        let planes = Planes::single(
            Plane::from_segments(
                (0..3)
                    .map(|file| PlaneSegment {
                        file,
                        offset: 0,
                        nbytes: row_bytes,
                    })
                    .collect(),
                row_bytes,
            )
            .unwrap(),
        );
        let run_case = |files: &[Arc<File>], override_block: Option<usize>, expected_block: usize| {
            let config = DiskConfig {
                keepalive_ms: 5,
                read_batch: Some(8),
                mlock_row_cache: false,
                read_block_override: override_block,
            };
            let stats = Arc::new(Stats::default());
            let mut reader = DiskReader::from_files_with_config(
                files,
                &planes,
                false,
                stats.clone(),
                1,
                8,
                config,
            )
            .unwrap();
            assert_eq!(reader.read_block, expected_block);
            assert!(reader.can_keepalive());
            assert!(reader.time_until_keepalive().is_some());
            std::thread::sleep(Duration::from_millis(6));
            assert!(reader.maybe_keepalive());
            assert_eq!(stats.keepalive_reads.load(Ordering::Relaxed), 1);
            // Reap the keepalive completion before counting batch pads so its
            // in-flight discard does not shift the padding threshold.
            let deadline = Instant::now() + Duration::from_secs(2);
            while reader.lanes[0].keepalive_state != KeepaliveState::Idle {
                reader.lanes[0].reap_completions();
                assert!(Instant::now() < deadline, "keepalive read did not complete");
                std::thread::yield_now();
            }
            let ids = [0i64, 1, 2];
            let mut output = vec![0x5Au8; 3 * row_bytes];
            reader
                .gather(
                    &planes,
                    &ids,
                    &mut output,
                    GatherPriority {
                        sequence: 0,
                        layer: 0,
                    },
                    false,
                )
                .unwrap();
            assert_eq!(stats.disk_reads.load(Ordering::Relaxed), 3);
            assert_eq!(stats.pad_reads.load(Ordering::Relaxed), 5);
            assert_eq!(
                stats.disk_bytes.load(Ordering::Relaxed),
                3 * expected_block as u64
            );
            assert_eq!(stats.keepalive_reads.load(Ordering::Relaxed), 1);
            assert!(reader.lanes[0].broken.is_none());
            reader.lanes[0].drain_held();
            assert_eq!(reader.lanes[0].real_queued, 0);
            assert_eq!(reader.lanes[0].real_in_flight, 0);
            assert_eq!(reader.lanes[0].discard_queued, 0);
            assert_eq!(reader.lanes[0].discard_in_flight, 0);
            assert_eq!(reader.lanes[0].keepalive_state, KeepaliveState::Idle);
            let mut free: Vec<_> = reader.lanes[0].free_slots.iter().copied().collect();
            free.sort_unstable();
            assert_eq!(free, (0..8).collect::<Vec<u16>>());
            for (row, &id) in ids.iter().enumerate() {
                let bytes = &file_contents[id as usize];
                assert_eq!(
                    &output[row * row_bytes..(row + 1) * row_bytes],
                    &bytes[..row_bytes]
                );
            }
        };

        // Buffered files verify exact 512 B accounting on every filesystem.
        let buffered: Vec<_> = paths
            .iter()
            .map(|path| Arc::new(File::open(path).unwrap()))
            .collect();
        run_case(&buffered, Some(512), 512);
        drop(buffered);

        // Live O_DIRECT uses the probed alignment (512 on 512e, 4096 on 4Kn).
        let direct: Vec<_> = paths
            .iter()
            .map(|path| Arc::new(open_file(path).unwrap()))
            .collect();
        let detected = crate::os::direct_io_alignment(direct[0].as_ref());
        run_case(&direct, None, detected);
        drop(direct);
        let _ = std::fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    fn run_full_depth_fake_lane_reads(
        lane: &mut UnixLane<FakeUring>,
        file_bytes: &[u8],
        depth: usize,
    ) {
        let reads: Vec<Read> = (0..depth)
            .map(|index| Read {
                file: 0,
                offset: (index * BLOCK) as u64,
                nbytes: BLOCK,
                required: BLOCK,
                fragments: index..index + 1,
            })
            .collect();
        let fragments: Vec<Fragment> = (0..depth)
            .map(|index| Fragment {
                file: 0,
                source: (index * BLOCK) as u64,
                destination: index * BLOCK,
                nbytes: BLOCK,
            })
            .collect();
        let mut output = vec![0u8; depth * BLOCK];
        let stats = Stats::default();
        lane.gather(
            &reads,
            &fragments,
            UnixOutput {
                address: output.as_mut_ptr() as usize,
                len: output.len(),
            },
            &stats,
        )
        .unwrap();
        assert_eq!(stats.disk_reads.load(Ordering::Relaxed), depth as u64);
        assert_eq!(
            stats.disk_bytes.load(Ordering::Relaxed),
            (depth * BLOCK) as u64
        );
        assert_eq!(stats.pad_reads.load(Ordering::Relaxed), 0);
        assert_eq!(lane.real_queued, 0);
        assert_eq!(lane.real_in_flight, 0);
        assert_eq!(lane.discard_queued, 0);
        assert_eq!(lane.discard_in_flight, 0);
        assert_eq!(lane.free_slots.len(), depth);
        for index in 0..depth {
            assert_eq!(
                &output[index * BLOCK..(index + 1) * BLOCK],
                &file_bytes[index * BLOCK..(index + 1) * BLOCK]
            );
        }
    }

    #[test]
    #[cfg(unix)]
    fn unix_lane_optional_discard_registration_and_enomem_fallback() {
        let file_bytes: Vec<u8> = (0..160 * BLOCK)
            .map(|index| ((index * 29 + index / 71) & 0xff) as u8)
            .collect();
        let guard = TempFileGuard::new("helios-engram-fake-w105", &file_bytes);
        let files = [Arc::new(File::open(&guard.0).unwrap())];

        // Optional discard I/O disabled: exact real depth staging and ring size.
        {
            let env = FakeEnvHandle::install(Some(128 * CHUNK));
            let mut lane =
                UnixLane::<FakeUring>::new(128, &files, &[0], BLOCK, 1, false, 0).unwrap();
            assert!(!lane.has_discard_buffer());
            assert_eq!(lane.read_batch, 1);
            assert_eq!(lane.max_discards, 0);
            assert_eq!(lane.discard_buf_index, None);
            {
                let guard = env.env.lock().unwrap();
                assert_eq!(guard.created_entries, vec![128]);
                assert_eq!(guard.register_attempts.len(), 1);
                let attempt = &guard.register_attempts[0];
                assert_eq!(attempt.error, None);
                assert_eq!(attempt.iov_lens.len(), 128);
                assert!(attempt.iov_lens.iter().all(|&len| len == CHUNK));
                assert_eq!(attempt.total_bytes, 128 * CHUNK);
                assert_eq!(guard.registered_bytes, 128 * CHUNK);
            }
            run_full_depth_fake_lane_reads(&mut lane, &file_bytes, 128);
            drop(lane);
            let guard = env.env.lock().unwrap();
            assert_eq!(guard.registered_bytes, 0);
            assert_eq!(guard.unregister_count, 1);
            assert_eq!(guard.unregistered_inflight_counts, vec![0]);
        }

        // Optional discard I/O enabled under an exact real-depth memlock budget:
        // the 129th iovec hits ENOMEM, the retry registers 128 iovecs, and full
        // real depth remains operational with discard routing disabled.
        {
            let env = FakeEnvHandle::install(Some(128 * CHUNK));
            let mut lane =
                UnixLane::<FakeUring>::new(128, &files, &[0], BLOCK, 8, true, 0).unwrap();
            assert!(!lane.has_discard_buffer());
            assert_eq!(lane.read_batch, 1);
            assert_eq!(lane.max_discards, 0);
            assert_eq!(lane.discard_buf_index, None);
            {
                let guard = env.env.lock().unwrap();
                assert_eq!(guard.created_entries, vec![136, 128]);
                assert_eq!(guard.register_attempts.len(), 2);
                let first = &guard.register_attempts[0];
                assert_eq!(first.error, Some(libc::ENOMEM));
                assert_eq!(first.iov_lens.len(), 129);
                assert_eq!(first.total_bytes, 128 * CHUNK + BLOCK);
                let second = &guard.register_attempts[1];
                assert_eq!(second.error, None);
                assert_eq!(second.iov_lens.len(), 128);
                assert!(second.iov_lens.iter().all(|&len| len == CHUNK));
                assert_eq!(second.total_bytes, 128 * CHUNK);
                assert_eq!(guard.registered_bytes, 128 * CHUNK);
            }
            run_full_depth_fake_lane_reads(&mut lane, &file_bytes, 128);
            drop(lane);
            assert_eq!(env.env.lock().unwrap().registered_bytes, 0);
        }

        // Mandatory real-buffer registration failures stay fatal.
        for (keepalive, read_batch, expected_attempts) in
            [(false, 1usize, 1usize), (true, 8usize, 2usize)]
        {
            let env = FakeEnvHandle::install(Some(128 * CHUNK - BLOCK));
            let result = UnixLane::<FakeUring>::new(
                128, &files, &[0], BLOCK, read_batch, keepalive, 0,
            );
            let Err(error) = result else {
                panic!("mandatory real registration must fail");
            };
            assert!(
                error.to_string().contains("register Engram staging"),
                "unexpected error: {error}"
            );
            let guard = env.env.lock().unwrap();
            assert_eq!(guard.register_attempts.len(), expected_attempts);
            assert!(
                guard
                    .register_attempts
                    .iter()
                    .all(|attempt| attempt.error == Some(libc::ENOMEM))
            );
            assert_eq!(guard.registered_bytes, 0);
        }

        // Repeated construction and drop across worker counts stays within an
        // exact 128 * CHUNK aggregate budget and releases every registration.
        let env = FakeEnvHandle::install(Some(128 * CHUNK));
        for _round in 0..2 {
            for workers in [1usize, 2, 4, 8] {
                let depth = 128 / workers;
                let start_attempts = env.env.lock().unwrap().register_attempts.len();
                let start_created = env.env.lock().unwrap().created_entries.len();
                let start_unregisters = env.env.lock().unwrap().unregister_count;
                let mut lanes: Vec<UnixLane<FakeUring>> = Vec::with_capacity(workers);
                for lane_idx in 0..workers {
                    let lane = UnixLane::<FakeUring>::new(
                        depth, &files, &[0], BLOCK, 1, false, lane_idx,
                    )
                    .unwrap();
                    assert!(!lane.has_discard_buffer());
                    lanes.push(lane);
                    assert_eq!(
                        env.env.lock().unwrap().registered_bytes,
                        (lane_idx + 1) * depth * CHUNK
                    );
                }
                {
                    let guard = env.env.lock().unwrap();
                    assert_eq!(guard.registered_bytes, 128 * CHUNK);
                    assert_eq!(
                        guard.created_entries[start_created..],
                        vec![depth as u32; workers]
                    );
                    let attempts = &guard.register_attempts[start_attempts..];
                    assert_eq!(attempts.len(), workers);
                    assert!(attempts.iter().all(|attempt| attempt.error.is_none()));
                    assert_eq!(
                        attempts
                            .iter()
                            .map(|attempt| attempt.total_bytes)
                            .sum::<usize>(),
                        128 * CHUNK
                    );
                    assert!(
                        attempts
                            .iter()
                            .all(|attempt| attempt.iov_lens.len() == depth)
                    );
                }
                drop(lanes);
                let guard = env.env.lock().unwrap();
                assert_eq!(guard.registered_bytes, 0);
                assert_eq!(guard.unregister_count, start_unregisters + workers);
            }
        }
    }

    #[test]
    #[cfg(unix)]
    fn build_unix_lanes_aggregates_multi_worker_pinning_fallback() {
        let file_bytes: Vec<u8> = (0..160 * BLOCK)
            .map(|index| ((index * 29 + index / 71) & 0xff) as u8)
            .collect();
        let guard = TempFileGuard::new("helios-engram-fake-w105-aggregate", &file_bytes);
        let files = [Arc::new(File::open(&guard.0).unwrap())];

        for (keepalive_enabled, read_batch) in [(true, 8usize), (true, 1usize)] {
            for workers in [1usize, 2, 4, 8] {
                let env = FakeEnvHandle::install(Some(128 * CHUNK));
                let mut lanes = build_unix_lanes::<FakeUring>(
                    workers,
                    128,
                    &files,
                    &[0],
                    BLOCK,
                    read_batch,
                    keepalive_enabled,
                )
                .unwrap_or_else(|error| {
                    panic!(
                        "aggregate fallback must fit {workers} worker(s), keepalive={keepalive_enabled}, read_batch={read_batch}: {error}"
                    )
                });
                assert_eq!(lanes.len(), workers);
                let depth = 128 / workers;
                for lane in &lanes {
                    assert!(!lane.has_discard_buffer());
                    assert_eq!(lane.read_batch, 1);
                    assert_eq!(lane.max_discards, 0);
                }
                {
                    let guard = env.env.lock().unwrap();
                    assert_eq!(guard.registered_bytes, 128 * CHUNK);
                    if workers == 2 {
                        let first = &guard.register_attempts[0];
                        assert_eq!(first.error, None);
                        assert_eq!(first.total_bytes, 64 * CHUNK + BLOCK);
                        assert!(
                            guard
                                .register_attempts
                                .iter()
                                .any(|attempt| attempt.error == Some(libc::ENOMEM)
                                    && attempt.total_bytes == 64 * CHUNK)
                        );
                        if read_batch > 1 {
                            assert!(guard.register_attempts.iter().any(|attempt| {
                                attempt.error == Some(libc::ENOMEM)
                                    && attempt.total_bytes == 64 * CHUNK + BLOCK
                            }));
                        }
                    }
                }
                for lane in &mut lanes {
                    run_full_depth_fake_lane_reads(lane, &file_bytes, depth);
                }
                drop(lanes);
                {
                    let guard = env.env.lock().unwrap();
                    assert_eq!(guard.registered_bytes, 0);
                    assert_eq!(
                        guard.unregister_count,
                        guard
                            .register_attempts
                            .iter()
                            .filter(|attempt| attempt.error.is_none())
                            .count()
                    );
                }
            }
        }

        for (keepalive_enabled, read_batch) in [(true, 8usize), (true, 1usize)] {
            for workers in [1usize, 2, 4, 8] {
                let env = FakeEnvHandle::install(Some(128 * CHUNK - BLOCK));
                let result = build_unix_lanes::<FakeUring>(
                    workers,
                    128,
                    &files,
                    &[0],
                    BLOCK,
                    read_batch,
                    keepalive_enabled,
                );
                assert!(
                    result.is_err(),
                    "insufficient mandatory budget must fail for {workers} worker(s), keepalive={keepalive_enabled}, read_batch={read_batch}"
                );
                let guard = env.env.lock().unwrap();
                assert_eq!(guard.registered_bytes, 0);
                assert_eq!(
                    guard.unregister_count,
                    guard
                        .register_attempts
                        .iter()
                        .filter(|attempt| attempt.error.is_none())
                        .count()
                );
                assert!(
                    guard
                        .register_attempts
                        .iter()
                        .any(|attempt| attempt.error == Some(libc::ENOMEM))
                );
            }
        }
    }

    #[test]
    #[cfg(unix)]
    fn build_unix_lane_sets_coordinates_cross_table_pinning_fallback() {
        let file_bytes: Vec<u8> = (0..160 * BLOCK)
            .map(|index| ((index * 29 + index / 71) & 0xff) as u8)
            .collect();
        let guard = TempFileGuard::new("helios-engram-fake-w105-cross-table", &file_bytes);
        let files = [Arc::new(File::open(&guard.0).unwrap())];
        let active_files = [0usize];

        // Exact counterexample: two tables x one worker x depth 128 under an
        // aggregate 16 MiB registration budget. Table 0 succeeds with its 4 KiB
        // optional discard buffer; table 1 is 4 KiB short even after its local
        // real-only retry, so the earlier table must be dropped and both tables
        // rebuilt without optional discard buffers.
        for (keepalive_enabled, read_batch) in [(true, 8usize), (true, 1usize)] {
            let env = FakeEnvHandle::install(Some(2 * 128 * CHUNK));
            let specs = [
                UnixLaneSetSpec {
                    active_files: &active_files,
                    read_block: BLOCK,
                    read_batch,
                    keepalive_enabled,
                },
                UnixLaneSetSpec {
                    active_files: &active_files,
                    read_block: BLOCK,
                    read_batch,
                    keepalive_enabled,
                },
            ];
            let mut lane_sets =
                build_unix_lane_sets::<FakeUring>(1, 128, &files, &specs).unwrap_or_else(|error| {
                    panic!(
                        "cross-table fallback must fit 2 tables, keepalive={keepalive_enabled}, read_batch={read_batch}: {error}"
                    )
                });
            assert_eq!(lane_sets.len(), 2);
            {
                let guard = env.env.lock().unwrap();
                assert_eq!(guard.registered_bytes, 2 * 128 * CHUNK);
                let first = &guard.register_attempts[0];
                assert_eq!(first.error, None);
                assert_eq!(first.total_bytes, 128 * CHUNK + BLOCK);
                assert!(
                    guard.register_attempts.iter().any(|attempt| {
                        attempt.error == Some(libc::ENOMEM)
                            && attempt.total_bytes == 128 * CHUNK + BLOCK
                    }),
                    "table 1 discard registration should hit ENOMEM"
                );
                assert!(
                    guard.register_attempts.iter().any(|attempt| {
                        attempt.error == Some(libc::ENOMEM)
                            && attempt.total_bytes == 128 * CHUNK
                    }),
                    "table 1 real-only retry should still be 4 KiB short"
                );
                assert_eq!(
                    guard.unregister_count, 1,
                    "dropping table 0 must synchronously unregister its discard buffer"
                );
            }
            for lanes in &lane_sets {
                assert_eq!(lanes.len(), 1);
                for lane in lanes {
                    assert!(!lane.has_discard_buffer());
                    assert_eq!(lane.read_batch, 1);
                    assert_eq!(lane.max_discards, 0);
                }
            }
            for lanes in &mut lane_sets {
                for lane in lanes {
                    run_full_depth_fake_lane_reads(lane, &file_bytes, 128);
                }
            }
            drop(lane_sets);
            {
                let guard = env.env.lock().unwrap();
                assert_eq!(guard.registered_bytes, 0);
                assert_eq!(
                    guard.unregister_count,
                    guard
                        .register_attempts
                        .iter()
                        .filter(|attempt| attempt.error.is_none())
                        .count()
                );
            }
        }

        // Two tables x two workers x depth 128 retries cleanly across the
        // multi-worker per-table aggregate boundary.
        {
            let env = FakeEnvHandle::install(Some(2 * 128 * CHUNK));
            let specs = [
                UnixLaneSetSpec {
                    active_files: &active_files,
                    read_block: BLOCK,
                    read_batch: 8,
                    keepalive_enabled: true,
                },
                UnixLaneSetSpec {
                    active_files: &active_files,
                    read_block: BLOCK,
                    read_batch: 8,
                    keepalive_enabled: true,
                },
            ];
            let mut lane_sets = build_unix_lane_sets::<FakeUring>(2, 128, &files, &specs)
                .expect("2 tables x 2 workers must fit the exact mandatory budget");
            assert_eq!(lane_sets.len(), 2);
            assert_eq!(env.env.lock().unwrap().registered_bytes, 2 * 128 * CHUNK);
            for lanes in &lane_sets {
                assert_eq!(lanes.len(), 2);
                for lane in lanes {
                    assert!(!lane.has_discard_buffer());
                    assert_eq!(lane.read_batch, 1);
                    assert_eq!(lane.max_discards, 0);
                }
            }
            for lanes in &mut lane_sets {
                for lane in lanes {
                    run_full_depth_fake_lane_reads(lane, &file_bytes, 64);
                }
            }
            drop(lane_sets);
            let guard = env.env.lock().unwrap();
            assert_eq!(guard.registered_bytes, 0);
            assert_eq!(
                guard.unregister_count,
                guard
                    .register_attempts
                    .iter()
                    .filter(|attempt| attempt.error.is_none())
                    .count()
            );
        }

        // Three tables x one worker x depth 128 also coordinate the fallback.
        {
            let env = FakeEnvHandle::install(Some(3 * 128 * CHUNK));
            let specs: Vec<_> = (0..3)
                .map(|_| UnixLaneSetSpec {
                    active_files: &active_files,
                    read_block: BLOCK,
                    read_batch: 8,
                    keepalive_enabled: true,
                })
                .collect();
            let mut lane_sets = build_unix_lane_sets::<FakeUring>(1, 128, &files, &specs)
                .expect("3 tables x 1 worker must fit the exact mandatory budget");
            assert_eq!(lane_sets.len(), 3);
            assert_eq!(env.env.lock().unwrap().registered_bytes, 3 * 128 * CHUNK);
            for lanes in &lane_sets {
                assert_eq!(lanes.len(), 1);
                for lane in lanes {
                    assert!(!lane.has_discard_buffer());
                    assert_eq!(lane.read_batch, 1);
                    assert_eq!(lane.max_discards, 0);
                }
            }
            for lanes in &mut lane_sets {
                for lane in lanes {
                    run_full_depth_fake_lane_reads(lane, &file_bytes, 128);
                }
            }
            drop(lane_sets);
            let guard = env.env.lock().unwrap();
            assert_eq!(guard.registered_bytes, 0);
            assert_eq!(
                guard.unregister_count,
                guard
                    .register_attempts
                    .iter()
                    .filter(|attempt| attempt.error.is_none())
                    .count()
            );
        }

        // Below the mandatory real-buffer budget stays fatal and leaks no registrations.
        {
            let env = FakeEnvHandle::install(Some(2 * 128 * CHUNK - BLOCK));
            let specs = [
                UnixLaneSetSpec {
                    active_files: &active_files,
                    read_block: BLOCK,
                    read_batch: 8,
                    keepalive_enabled: true,
                },
                UnixLaneSetSpec {
                    active_files: &active_files,
                    read_block: BLOCK,
                    read_batch: 8,
                    keepalive_enabled: true,
                },
            ];
            assert!(
                build_unix_lane_sets::<FakeUring>(1, 128, &files, &specs).is_err(),
                "insufficient mandatory budget must fail"
            );
            let guard = env.env.lock().unwrap();
            assert_eq!(guard.registered_bytes, 0);
            assert_eq!(
                guard.unregister_count,
                guard
                    .register_attempts
                    .iter()
                    .filter(|attempt| attempt.error.is_none())
                    .count()
            );
            assert!(
                guard
                    .register_attempts
                    .iter()
                    .any(|attempt| attempt.error == Some(libc::ENOMEM))
            );
        }
    }

    #[test]
    #[cfg(unix)]
    fn unix_lane_keepalive_submission_state_machine_recovers_from_transient_errors() {
        let env = FakeEnvHandle::install(None);
        let file_bytes: Vec<u8> = (0..64 * BLOCK)
            .map(|index| ((index * 23 + 7) & 0xff) as u8)
            .collect();
        let guard = TempFileGuard::new("helios-engram-fake-w106", &file_bytes);
        let files = [Arc::new(File::open(&guard.0).unwrap())];

        let run_case = |script: Vec<FakeSubmitAction>| {
            let mut lane =
                UnixLane::<FakeUring>::new(8, &files, &[0], BLOCK, 1, true, 0).unwrap();
            lane.ring
                .state
                .lock()
                .unwrap()
                .submit_script
                .extend(script);
            let stats = Stats::default();
            let pushed_before = env.env.lock().unwrap().pushed_sqes.len();
            assert_eq!(
                lane.issue_keepalive_read(&stats),
                KeepaliveSubmit::PendingRetry
            );
            assert_eq!(stats.keepalive_reads.load(Ordering::Relaxed), 0);
            assert_eq!(lane.keepalive_state, KeepaliveState::Queued);
            assert_eq!(lane.discard_queued, 1);
            assert_eq!(lane.discard_in_flight, 0);
            assert!(lane.broken.is_none());
            {
                let guard = env.env.lock().unwrap();
                assert_eq!(guard.pushed_sqes.len(), pushed_before + 1);
                let sqe = guard.pushed_sqes.last().unwrap();
                assert_eq!(sqe.kind, FakeKind::Keepalive);
                assert_eq!(sqe.file, 0);
            }
            assert_eq!(
                lane.issue_keepalive_read(&stats),
                KeepaliveSubmit::Submitted
            );
            assert_eq!(stats.keepalive_reads.load(Ordering::Relaxed), 1);
            assert_eq!(lane.keepalive_state, KeepaliveState::InFlight);
            assert_eq!(lane.discard_queued, 0);
            assert_eq!(lane.discard_in_flight, 1);
            assert!(lane.broken.is_none());
            assert_eq!(env.env.lock().unwrap().pushed_sqes.len(), pushed_before + 1);
            lane.reap_completions();
            assert_eq!(lane.keepalive_state, KeepaliveState::Idle);
            assert_eq!(lane.discard_in_flight, 0);

            // Real reads keep working cleanly after recovery.
            let reads = [Read {
                file: 0,
                offset: BLOCK as u64,
                nbytes: BLOCK,
                required: BLOCK,
                fragments: 0..1,
            }];
            let fragments = [Fragment {
                file: 0,
                source: BLOCK as u64,
                destination: 0,
                nbytes: BLOCK,
            }];
            let mut output = vec![0u8; BLOCK];
            lane.gather(
                &reads,
                &fragments,
                UnixOutput {
                    address: output.as_mut_ptr() as usize,
                    len: output.len(),
                },
                &stats,
            )
            .unwrap();
            assert_eq!(output, &file_bytes[BLOCK..2 * BLOCK]);
            assert_eq!(stats.disk_reads.load(Ordering::Relaxed), 1);
            assert_eq!(stats.pad_reads.load(Ordering::Relaxed), 0);
            assert!(lane.broken.is_none());
            assert_eq!(lane.real_in_flight, 0);
            drop(lane);
        };

        let complete_keepalive = FakeCompletePlan::Only {
            real: 0,
            pads: 0,
            keepalive: 1,
        };
        run_case(vec![
            FakeSubmitAction::Error(libc::EAGAIN),
            FakeSubmitAction::Ok {
                consume: Some(1),
                complete: complete_keepalive.clone(),
            },
        ]);
        run_case(vec![
            FakeSubmitAction::Error(libc::EBUSY),
            FakeSubmitAction::Ok {
                consume: Some(1),
                complete: complete_keepalive.clone(),
            },
        ]);
        run_case(vec![
            FakeSubmitAction::Ok {
                consume: Some(0),
                complete: FakeCompletePlan::Only {
                    real: 0,
                    pads: 0,
                    keepalive: 0,
                },
            },
            FakeSubmitAction::Ok {
                consume: Some(1),
                complete: complete_keepalive.clone(),
            },
        ]);
        let mut eintr = vec![FakeSubmitAction::Error(libc::EINTR); 5];
        eintr.push(FakeSubmitAction::Ok {
            consume: Some(1),
            complete: complete_keepalive,
        });
        run_case(eintr);

        // A fatal submit error marks the lane broken and drains only genuinely
        // kernel-owned requests without hanging on the unconsumed keepalive SQE.
        {
            let mut lane =
                UnixLane::<FakeUring>::new(16, &files, &[0], BLOCK, 8, true, 0).unwrap();
            lane.ring
                .state
                .lock()
                .unwrap()
                .submit_script
                .push_back(FakeSubmitAction::Ok {
                    consume: None,
                    complete: FakeCompletePlan::Only {
                        real: usize::MAX,
                        pads: 0,
                        keepalive: 0,
                    },
                });
            let stats = Stats::default();
            let reads = [Read {
                file: 0,
                offset: 0,
                nbytes: BLOCK,
                required: BLOCK,
                fragments: 0..1,
            }];
            let fragments = [Fragment {
                file: 0,
                source: 0,
                destination: 0,
                nbytes: BLOCK,
            }];
            let mut output = vec![0u8; BLOCK];
            lane.gather(
                &reads,
                &fragments,
                UnixOutput {
                    address: output.as_mut_ptr() as usize,
                    len: output.len(),
                },
                &stats,
            )
            .unwrap();
            assert_eq!(output, &file_bytes[..BLOCK]);
            assert_eq!(stats.disk_reads.load(Ordering::Relaxed), 1);
            assert_eq!(stats.pad_reads.load(Ordering::Relaxed), 7);
            assert_eq!(lane.discard_in_flight, 7);
            assert_eq!(lane.discard_queued, 0);
            assert_eq!(lane.keepalive_state, KeepaliveState::Idle);

            lane.ring
                .state
                .lock()
                .unwrap()
                .submit_script
                .push_back(FakeSubmitAction::Error(libc::EIO));
            assert_eq!(
                lane.issue_keepalive_read(&stats),
                KeepaliveSubmit::Unavailable
            );
            assert!(lane.broken.is_some());
            assert_eq!(stats.keepalive_reads.load(Ordering::Relaxed), 0);
            assert_eq!(lane.keepalive_state, KeepaliveState::Queued);
            assert_eq!(lane.discard_queued, 1);
            assert_eq!(lane.discard_in_flight, 0);
            assert_eq!(lane.real_queued, 0);
            assert_eq!(lane.real_in_flight, 0);
            assert_eq!(lane.ring.sq_len(), 1);
            drop(lane);
            let guard = env.env.lock().unwrap();
            assert_eq!(guard.unregistered_inflight_counts.last(), Some(&0));
        }

        // Partial SQ consumption FIFO interleaving: a real read completes while
        // its trailing pad remains unconsumed in the SQ; a later keepalive pushed
        // behind that pad must NOT be marked InFlight when only the pad is consumed.
        {
            let mut lane =
                UnixLane::<FakeUring>::new(8, &files, &[0], BLOCK, 2, true, 0).unwrap();
            lane.ring
                .state
                .lock()
                .unwrap()
                .submit_script
                .extend([
                    // Consume only the 1 real read; leave the 1 pad queued in the SQ.
                    FakeSubmitAction::Ok {
                        consume: Some(1),
                        complete: FakeCompletePlan::Only {
                            real: 1,
                            pads: 0,
                            keepalive: 0,
                        },
                    },
                    // First keepalive submit consumes only the older queued pad.
                    FakeSubmitAction::Ok {
                        consume: Some(1),
                        complete: FakeCompletePlan::Only {
                            real: 0,
                            pads: 1,
                            keepalive: 0,
                        },
                    },
                    // Second keepalive submit consumes the keepalive SQE itself.
                    FakeSubmitAction::Ok {
                        consume: Some(1),
                        complete: FakeCompletePlan::Only {
                            real: 0,
                            pads: 0,
                            keepalive: 1,
                        },
                    },
                ]);
            let stats = Stats::default();
            let reads = [Read {
                file: 0,
                offset: 0,
                nbytes: BLOCK,
                required: BLOCK,
                fragments: 0..1,
            }];
            let fragments = [Fragment {
                file: 0,
                source: 0,
                destination: 0,
                nbytes: BLOCK,
            }];
            let mut output = vec![0u8; BLOCK];
            lane.gather(
                &reads,
                &fragments,
                UnixOutput {
                    address: output.as_mut_ptr() as usize,
                    len: output.len(),
                },
                &stats,
            )
            .unwrap();
            assert_eq!(output, &file_bytes[..BLOCK]);
            assert_eq!(stats.pad_reads.load(Ordering::Relaxed), 0);
            assert_eq!(lane.discard_queued, 1);
            assert_eq!(lane.discard_in_flight, 0);
            assert_eq!(lane.ring.sq_len(), 1);

            assert_eq!(
                lane.issue_keepalive_read(&stats),
                KeepaliveSubmit::PendingRetry
            );
            assert_eq!(stats.pad_reads.load(Ordering::Relaxed), 1);
            assert_eq!(stats.keepalive_reads.load(Ordering::Relaxed), 0);
            assert_eq!(lane.keepalive_state, KeepaliveState::Queued);
            assert_eq!(lane.discard_queued, 1);
            assert_eq!(lane.discard_in_flight, 1);
            assert_eq!(lane.ring.sq_len(), 1);

            assert_eq!(
                lane.issue_keepalive_read(&stats),
                KeepaliveSubmit::Submitted
            );
            assert_eq!(stats.keepalive_reads.load(Ordering::Relaxed), 1);
            assert_eq!(lane.keepalive_state, KeepaliveState::InFlight);
            assert_eq!(lane.discard_queued, 0);
            assert_eq!(lane.discard_in_flight, 1);
            lane.reap_completions();
            assert_eq!(lane.keepalive_state, KeepaliveState::Idle);
            assert_eq!(lane.discard_in_flight, 0);
            assert!(lane.sq_order.is_empty());
        }
    }

    #[test]
    #[cfg(unix)]
    fn unix_lane_decouples_foreground_return_from_late_discard_completions() {
        let file_bytes: Vec<u8> = (0..64 * BLOCK)
            .map(|index| ((index * 13 + index / 29) & 0xff) as u8)
            .collect();
        let guard = TempFileGuard::new("helios-engram-fake-w108", &file_bytes);
        let files = [Arc::new(File::open(&guard.0).unwrap())];

        // Real-first completion: foreground returns with all 7 pads still in flight.
        {
            let env = FakeEnvHandle::install(None);
            let mut lane =
                UnixLane::<FakeUring>::new(8, &files, &[0], BLOCK, 8, false, 0).unwrap();
            lane.ring
                .state
                .lock()
                .unwrap()
                .submit_script
                .push_back(FakeSubmitAction::Ok {
                    consume: None,
                    complete: FakeCompletePlan::Only {
                        real: usize::MAX,
                        pads: 0,
                        keepalive: 0,
                    },
                });
            let stats = Stats::default();
            let reads = [Read {
                file: 0,
                offset: (5 * BLOCK) as u64,
                nbytes: BLOCK,
                required: BLOCK,
                fragments: 0..1,
            }];
            let fragments = [Fragment {
                file: 0,
                source: (5 * BLOCK) as u64,
                destination: 0,
                nbytes: BLOCK,
            }];
            let mut output = vec![0u8; BLOCK];
            lane.gather(
                &reads,
                &fragments,
                UnixOutput {
                    address: output.as_mut_ptr() as usize,
                    len: output.len(),
                },
                &stats,
            )
            .unwrap();
            assert_eq!(output, &file_bytes[5 * BLOCK..6 * BLOCK]);
            assert_eq!(stats.disk_reads.load(Ordering::Relaxed), 1);
            assert_eq!(stats.pad_reads.load(Ordering::Relaxed), 7);
            assert_eq!(lane.real_queued, 0);
            assert_eq!(lane.real_in_flight, 0);
            assert_eq!(lane.discard_queued, 0);
            assert_eq!(lane.discard_in_flight, 7);
            assert_eq!(lane.keepalive_state, KeepaliveState::Idle);
            assert_eq!(lane.free_slots.len(), 8);
            assert!(lane.broken.is_none());

            // A subsequent gather reaps the late pads alongside its real read
            // without starving real completion.
            let reads2 = [Read {
                file: 0,
                offset: (9 * BLOCK) as u64,
                nbytes: BLOCK,
                required: BLOCK,
                fragments: 0..1,
            }];
            let fragments2 = [Fragment {
                file: 0,
                source: (9 * BLOCK) as u64,
                destination: 0,
                nbytes: BLOCK,
            }];
            let stats2 = Stats::default();
            let mut output2 = vec![0u8; BLOCK];
            lane.gather(
                &reads2,
                &fragments2,
                UnixOutput {
                    address: output2.as_mut_ptr() as usize,
                    len: output2.len(),
                },
                &stats2,
            )
            .unwrap();
            assert_eq!(output2, &file_bytes[9 * BLOCK..10 * BLOCK]);
            assert_eq!(stats2.disk_reads.load(Ordering::Relaxed), 1);
            assert_eq!(stats2.pad_reads.load(Ordering::Relaxed), 0);
            assert_eq!(lane.discard_queued, 0);
            assert_eq!(lane.discard_in_flight, 0);
            assert_eq!(lane.real_queued, 0);
            assert_eq!(lane.real_in_flight, 0);
            assert_eq!(lane.free_slots.len(), 8);

            // Leave a fresh batch of late pads outstanding and verify Drop drains
            // them before unregistering the staging buffers.
            lane.ring
                .state
                .lock()
                .unwrap()
                .submit_script
                .push_back(FakeSubmitAction::Ok {
                    consume: None,
                    complete: FakeCompletePlan::Only {
                        real: usize::MAX,
                        pads: 0,
                        keepalive: 0,
                    },
                });
            let reads3 = [Read {
                file: 0,
                offset: (12 * BLOCK) as u64,
                nbytes: BLOCK,
                required: BLOCK,
                fragments: 0..1,
            }];
            let fragments3 = [Fragment {
                file: 0,
                source: (12 * BLOCK) as u64,
                destination: 0,
                nbytes: BLOCK,
            }];
            let stats3 = Stats::default();
            let mut output3 = vec![0u8; BLOCK];
            lane.gather(
                &reads3,
                &fragments3,
                UnixOutput {
                    address: output3.as_mut_ptr() as usize,
                    len: output3.len(),
                },
                &stats3,
            )
            .unwrap();
            assert_eq!(output3, &file_bytes[12 * BLOCK..13 * BLOCK]);
            assert_eq!(lane.discard_in_flight, 7);
            drop(lane);
            let guard = env.env.lock().unwrap();
            assert_eq!(guard.unregister_count, 1);
            assert_eq!(guard.unregistered_inflight_counts, vec![0]);
            assert_eq!(guard.registered_bytes, 0);
        }

        // Pad-first completion: early pad CQEs are ignored until the real CQE
        // arrives, then the foreground returns with remaining pads still in flight.
        {
            let env = FakeEnvHandle::install(None);
            let mut lane =
                UnixLane::<FakeUring>::new(8, &files, &[0], BLOCK, 8, false, 0).unwrap();
            {
                let mut state = lane.ring.state.lock().unwrap();
                state.submit_script.push_back(FakeSubmitAction::Ok {
                    consume: None,
                    complete: FakeCompletePlan::Only {
                        real: 0,
                        pads: 3,
                        keepalive: 0,
                    },
                });
                state.submit_script.push_back(FakeSubmitAction::Ok {
                    consume: None,
                    complete: FakeCompletePlan::Only {
                        real: usize::MAX,
                        pads: 0,
                        keepalive: 0,
                    },
                });
            }
            let stats = Stats::default();
            let reads = [Read {
                file: 0,
                offset: (15 * BLOCK) as u64,
                nbytes: BLOCK,
                required: BLOCK,
                fragments: 0..1,
            }];
            let fragments = [Fragment {
                file: 0,
                source: (15 * BLOCK) as u64,
                destination: 0,
                nbytes: BLOCK,
            }];
            let mut output = vec![0u8; BLOCK];
            lane.gather(
                &reads,
                &fragments,
                UnixOutput {
                    address: output.as_mut_ptr() as usize,
                    len: output.len(),
                },
                &stats,
            )
            .unwrap();
            assert_eq!(output, &file_bytes[15 * BLOCK..16 * BLOCK]);
            assert_eq!(stats.disk_reads.load(Ordering::Relaxed), 1);
            assert_eq!(stats.pad_reads.load(Ordering::Relaxed), 7);
            assert_eq!(lane.real_queued, 0);
            assert_eq!(lane.real_in_flight, 0);
            assert_eq!(lane.discard_queued, 0);
            assert_eq!(lane.discard_in_flight, 4);
            assert_eq!(lane.free_slots.len(), 8);
            drop(lane);
            let guard = env.env.lock().unwrap();
            assert_eq!(guard.unregister_count, 1);
            assert_eq!(guard.unregistered_inflight_counts, vec![0]);
        }

        // Delayed keepalive completion stays in flight across an entire
        // foreground gather; its late CQE clears Idle on reap and a still-late
        // keepalive is drained on Drop.
        {
            let env = FakeEnvHandle::install(None);
            let mut lane =
                UnixLane::<FakeUring>::new(8, &files, &[0], BLOCK, 1, true, 0).unwrap();
            lane.ring
                .state
                .lock()
                .unwrap()
                .submit_script
                .push_back(FakeSubmitAction::Ok {
                    consume: Some(1),
                    complete: FakeCompletePlan::Only {
                        real: 0,
                        pads: 0,
                        keepalive: 0,
                    },
                });
            let stats = Stats::default();
            assert_eq!(
                lane.issue_keepalive_read(&stats),
                KeepaliveSubmit::Submitted
            );
            assert_eq!(stats.keepalive_reads.load(Ordering::Relaxed), 1);
            assert_eq!(lane.keepalive_state, KeepaliveState::InFlight);
            assert_eq!(lane.discard_in_flight, 1);
            lane.ring
                .state
                .lock()
                .unwrap()
                .submit_script
                .push_back(FakeSubmitAction::Ok {
                    consume: None,
                    complete: FakeCompletePlan::Only {
                        real: usize::MAX,
                        pads: 0,
                        keepalive: 0,
                    },
                });
            let reads = [Read {
                file: 0,
                offset: (21 * BLOCK) as u64,
                nbytes: BLOCK,
                required: BLOCK,
                fragments: 0..1,
            }];
            let fragments = [Fragment {
                file: 0,
                source: (21 * BLOCK) as u64,
                destination: 0,
                nbytes: BLOCK,
            }];
            let mut output = vec![0u8; BLOCK];
            lane.gather(
                &reads,
                &fragments,
                UnixOutput {
                    address: output.as_mut_ptr() as usize,
                    len: output.len(),
                },
                &stats,
            )
            .unwrap();
            assert_eq!(output, &file_bytes[21 * BLOCK..22 * BLOCK]);
            assert_eq!(stats.disk_reads.load(Ordering::Relaxed), 1);
            assert_eq!(stats.pad_reads.load(Ordering::Relaxed), 0);
            assert_eq!(stats.keepalive_reads.load(Ordering::Relaxed), 1);
            assert_eq!(lane.real_queued, 0);
            assert_eq!(lane.real_in_flight, 0);
            assert_eq!(lane.discard_in_flight, 1);
            assert_eq!(lane.keepalive_state, KeepaliveState::InFlight);
            assert_eq!(lane.free_slots.len(), 8);

            lane.ring
                .state
                .lock()
                .unwrap()
                .complete(FakeCompletePlan::Only {
                    real: 0,
                    pads: 0,
                    keepalive: 1,
                });
            lane.reap_completions();
            assert_eq!(lane.keepalive_state, KeepaliveState::Idle);
            assert_eq!(lane.discard_in_flight, 0);

            lane.ring
                .state
                .lock()
                .unwrap()
                .submit_script
                .push_back(FakeSubmitAction::Ok {
                    consume: Some(1),
                    complete: FakeCompletePlan::Only {
                        real: 0,
                        pads: 0,
                        keepalive: 0,
                    },
                });
            assert_eq!(
                lane.issue_keepalive_read(&stats),
                KeepaliveSubmit::Submitted
            );
            assert_eq!(stats.keepalive_reads.load(Ordering::Relaxed), 2);
            assert_eq!(lane.discard_in_flight, 1);
            drop(lane);
            let guard = env.env.lock().unwrap();
            assert_eq!(guard.unregister_count, 1);
            assert_eq!(guard.unregistered_inflight_counts, vec![0]);
        }
    }

    #[test]
    #[cfg(unix)]
    fn disk_reader_uses_active_table_alignment_and_routes_discards_to_active_files() {
        use std::os::fd::AsRawFd;
        let root = std::env::temp_dir().join(format!(
            "helios-engram-active-files-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&root).unwrap();

        // Heterogeneous 2-file fixture: unused file 0 probes 4096 B, active file 1
        // probes 512 B. Alignment selection must ignore the unused file.
        let path0 = root.join("file0.bin");
        let path1 = root.join("file1.bin");
        let bytes0: Vec<u8> = (0..10 * BLOCK)
            .map(|index| ((index * 7 + 3) & 0xff) as u8)
            .collect();
        let bytes1: Vec<u8> = (0..20 * BLOCK)
            .map(|index| ((index * 11 + 5) & 0xff) as u8)
            .collect();
        std::fs::write(&path0, &bytes0).unwrap();
        std::fs::write(&path1, &bytes1).unwrap();
        let files = [
            Arc::new(File::open(&path0).unwrap()),
            Arc::new(File::open(&path1).unwrap()),
        ];
        let planes = Planes::single(Plane::single(1, 0, 64 * 8, 64));
        let file0_fd = files[0].as_raw_fd();
        let file1_fd = files[1].as_raw_fd();
        let align_of = |file: &File| {
            let fd = file.as_raw_fd();
            if fd == file0_fd {
                4096
            } else if fd == file1_fd {
                512
            } else {
                4096
            }
        };
        let stats = Arc::new(Stats::default());
        let reader = DiskReader::from_files_with_alignment_probe(
            &files,
            &planes,
            false,
            stats,
            1,
            4,
            DiskConfig {
                keepalive_ms: 0,
                read_batch: None,
                mlock_row_cache: false,
                read_block_override: None,
            },
            align_of,
        )
        .unwrap();
        assert_eq!(reader.read_block, 512);
        assert_eq!(
            reader.lanes[0].read_batch,
            if cfg!(target_os = "linux") { 8 } else { 1 }
        );
        assert_eq!(
            reader.lanes[0]
                .discard_targets
                .iter()
                .map(|target| (target.file, target.len))
                .collect::<Vec<_>>(),
            vec![(1, bytes1.len() as u64)]
        );
        assert!(
            reader.lanes[0]
                .discard_targets
                .iter()
                .all(|target| target.file != 0)
        );
        drop(reader);

        // Active-file derivation excludes resident scales.
        let planes_with_scales = Planes::two(
            Plane::single(1, 0, 64 * 8, 64),
            Plane::single(0, 0, 64 * 4, 64),
        );
        assert_eq!(
            active_disk_file_indices(&planes_with_scales, false),
            vec![0, 1]
        );
        assert_eq!(
            active_disk_file_indices(&planes_with_scales, true),
            vec![1]
        );

        // FakeUring SQE log: every keepalive and pad discard targets Fixed(1).
        let active = active_disk_file_indices(&planes, false);
        assert_eq!(active, vec![1]);
        let env = FakeEnvHandle::install(None);
        let mut lane =
            UnixLane::<FakeUring>::new(8, &files, &active, 512, 8, true, 0).unwrap();
        assert_eq!(
            lane.discard_targets
                .iter()
                .map(|target| (target.file, target.len))
                .collect::<Vec<_>>(),
            vec![(1, bytes1.len() as u64)]
        );
        lane.ring
            .state
            .lock()
            .unwrap()
            .submit_script
            .extend([
                FakeSubmitAction::Ok {
                    consume: Some(1),
                    complete: FakeCompletePlan::Only {
                        real: 0,
                        pads: 0,
                        keepalive: 1,
                    },
                },
                FakeSubmitAction::Ok {
                    consume: None,
                    complete: FakeCompletePlan::All,
                },
            ]);
        let stats = Stats::default();
        assert_eq!(
            lane.issue_keepalive_read(&stats),
            KeepaliveSubmit::Submitted
        );
        lane.reap_completions();
        assert_eq!(lane.keepalive_state, KeepaliveState::Idle);
        let reads = [Read {
            file: 1,
            offset: 0,
            nbytes: 512,
            required: 512,
            fragments: 0..1,
        }];
        let fragments = [Fragment {
            file: 1,
            source: 0,
            destination: 0,
            nbytes: 512,
        }];
        let mut output = vec![0u8; 512];
        lane.gather(
            &reads,
            &fragments,
            UnixOutput {
                address: output.as_mut_ptr() as usize,
                len: output.len(),
            },
            &stats,
        )
        .unwrap();
        assert_eq!(output, &bytes1[..512]);
        {
            let guard = env.env.lock().unwrap();
            let discards: Vec<_> = guard
                .pushed_sqes
                .iter()
                .filter(|sqe| matches!(sqe.kind, FakeKind::Keepalive | FakeKind::Pad))
                .collect();
            assert!(discards.iter().any(|sqe| sqe.kind == FakeKind::Keepalive));
            assert!(discards.iter().any(|sqe| sqe.kind == FakeKind::Pad));
            assert!(discards.iter().all(|sqe| sqe.file == 1));
            assert!(discards.iter().all(|sqe| sqe.file != 0));
            assert!(discards.iter().all(|sqe| sqe.buf_index == 8));
            assert!(
                guard
                    .pushed_sqes
                    .iter()
                    .filter(|sqe| sqe.kind == FakeKind::Real)
                    .all(|sqe| sqe.buf_index < 8)
            );
        }
        drop(lane);
        drop(env);

        // Striped table over two active files (unused file 0): keepalive rotates
        // across Fixed(1)/Fixed(2) using each file's own length, and padding
        // targets the active batch files.
        let path2 = root.join("file2.bin");
        let bytes2: Vec<u8> = (0..17 * BLOCK)
            .map(|index| ((index * 17 + 9) & 0xff) as u8)
            .collect();
        std::fs::write(&path2, &bytes2).unwrap();
        let striped_files = [
            Arc::new(File::open(&path0).unwrap()),
            Arc::new(File::open(&path1).unwrap()),
            Arc::new(File::open(&path2).unwrap()),
        ];
        let striped_planes = Planes::single(Plane {
            segments: vec![
                PlaneSegment {
                    file: 1,
                    offset: 0,
                    nbytes: 64 * 8,
                },
                PlaneSegment {
                    file: 2,
                    offset: 0,
                    nbytes: 64 * 4,
                },
            ],
            nbytes: 64 * 12,
            row_bytes: 64,
        });
        let striped_active = active_disk_file_indices(&striped_planes, false);
        assert_eq!(striped_active, vec![1, 2]);
        let env2 = FakeEnvHandle::install(None);
        let mut striped = UnixLane::<FakeUring>::new(
            8,
            &striped_files,
            &striped_active,
            BLOCK,
            8,
            true,
            0,
        )
        .unwrap();
        assert_eq!(
            striped
                .discard_targets
                .iter()
                .map(|target| (target.file, target.len))
                .collect::<Vec<_>>(),
            vec![(1, bytes1.len() as u64), (2, bytes2.len() as u64)]
        );
        let stats = Stats::default();
        let mut keepalive_files = Vec::new();
        for _ in 0..6 {
            let before = env2.env.lock().unwrap().pushed_sqes.len();
            assert_eq!(
                striped.issue_keepalive_read(&stats),
                KeepaliveSubmit::Submitted
            );
            striped.reap_completions();
            assert_eq!(striped.keepalive_state, KeepaliveState::Idle);
            let sqe = env2.env.lock().unwrap().pushed_sqes[before].clone();
            assert_eq!(sqe.kind, FakeKind::Keepalive);
            let target_len = if sqe.file == 1 {
                bytes1.len() as u64
            } else if sqe.file == 2 {
                bytes2.len() as u64
            } else {
                panic!("keepalive sent to inactive file {}", sqe.file);
            };
            assert_eq!(sqe.offset % BLOCK as u64, 0);
            assert!(sqe.offset + BLOCK as u64 <= target_len);
            keepalive_files.push(sqe.file);
        }
        assert_eq!(keepalive_files, vec![1, 2, 1, 2, 1, 2]);

        let gathered_before = env2.env.lock().unwrap().pushed_sqes.len();
        let reads = [
            Read {
                file: 1,
                offset: 0,
                nbytes: BLOCK,
                required: BLOCK,
                fragments: 0..1,
            },
            Read {
                file: 2,
                offset: 0,
                nbytes: BLOCK,
                required: BLOCK,
                fragments: 1..2,
            },
        ];
        let fragments = [
            Fragment {
                file: 1,
                source: 0,
                destination: 0,
                nbytes: BLOCK,
            },
            Fragment {
                file: 2,
                source: 0,
                destination: BLOCK,
                nbytes: BLOCK,
            },
        ];
        let mut output = vec![0u8; 2 * BLOCK];
        striped
            .gather(
                &reads,
                &fragments,
                UnixOutput {
                    address: output.as_mut_ptr() as usize,
                    len: output.len(),
                },
                &stats,
            )
            .unwrap();
        assert_eq!(&output[..BLOCK], &bytes1[..BLOCK]);
        assert_eq!(&output[BLOCK..], &bytes2[..BLOCK]);
        {
            let guard = env2.env.lock().unwrap();
            let pads: Vec<_> = guard.pushed_sqes[gathered_before..]
                .iter()
                .filter(|sqe| sqe.kind == FakeKind::Pad)
                .collect();
            assert_eq!(pads.len(), 6);
            let mut pad_files = Vec::new();
            for sqe in pads {
                let target_len = if sqe.file == 1 {
                    bytes1.len() as u64
                } else if sqe.file == 2 {
                    bytes2.len() as u64
                } else {
                    panic!("pad sent to inactive file {}", sqe.file);
                };
                assert_eq!(sqe.offset % BLOCK as u64, 0);
                assert!(sqe.offset + BLOCK as u64 <= target_len);
                pad_files.push(sqe.file);
            }
            assert_eq!(pad_files, vec![1, 2, 1, 2, 1, 2]);
        }
        drop(striped);
        drop(env2);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    #[cfg(unix)]
    fn striped_lane_keepalive_tracks_per_target_idle_deadlines() {
        let bytes0: Vec<u8> = (0..8 * BLOCK)
            .map(|index| ((index * 7 + 1) & 0xff) as u8)
            .collect();
        let bytes1: Vec<u8> = (0..9 * BLOCK)
            .map(|index| ((index * 13 + 3) & 0xff) as u8)
            .collect();
        let bytes2: Vec<u8> = (0..10 * BLOCK)
            .map(|index| ((index * 17 + 5) & 0xff) as u8)
            .collect();
        let guard0 = TempFileGuard::new("helios-engram-fake-w109-unused", &bytes0);
        let guard1 = TempFileGuard::new("helios-engram-fake-w109-a", &bytes1);
        let guard2 = TempFileGuard::new("helios-engram-fake-w109-b", &bytes2);
        let files = [
            Arc::new(File::open(&guard0.0).unwrap()),
            Arc::new(File::open(&guard1.0).unwrap()),
            Arc::new(File::open(&guard2.0).unwrap()),
        ];
        let env = FakeEnvHandle::install(None);
        let mut lane =
            UnixLane::<FakeUring>::new(8, &files, &[1, 2], BLOCK, 1, true, 0).unwrap();
        assert_eq!(lane.discard_buf_index, Some(8));
        assert_eq!(
            lane.discard_targets
                .iter()
                .map(|target| target.file)
                .collect::<Vec<_>>(),
            vec![1, 2]
        );
        let interval = Duration::from_millis(5);
        let t0 = Instant::now();
        for target in &mut lane.discard_targets {
            target.last_io = t0;
        }
        let stats = Stats::default();
        lane.mark_file_activity(1, t0 + Duration::from_millis(2));
        lane.mark_file_activity(1, t0 + Duration::from_millis(4));
        assert_eq!(
            lane.time_until_keepalive_at(t0 + Duration::from_millis(4), interval),
            Some(Duration::from_millis(1))
        );
        assert_eq!(
            lane.issue_due_keepalive_read(t0 + Duration::from_millis(4), interval, &stats),
            None
        );
        let t6 = t0 + Duration::from_millis(6);
        lane.mark_file_activity(1, t6);
        assert_eq!(
            lane.time_until_keepalive_at(t6, interval),
            Some(Duration::ZERO)
        );
        while Instant::now() < t6 {
            std::thread::sleep(Duration::from_millis(1));
        }
        let pushed_before = env.env.lock().unwrap().pushed_sqes.len();
        assert_eq!(
            lane.issue_due_keepalive_read(t6, interval, &stats),
            Some(KeepaliveSubmit::Submitted)
        );
        {
            let guard = env.env.lock().unwrap();
            assert_eq!(guard.pushed_sqes.len(), pushed_before + 1);
            let sqe = &guard.pushed_sqes[pushed_before];
            assert_eq!(sqe.kind, FakeKind::Keepalive);
            assert_eq!(sqe.file, 2);
            assert_ne!(sqe.file, 1);
            assert_ne!(sqe.file, 0);
            assert_eq!(sqe.buf_index, 8);
        }
        lane.reap_completions();
        assert_eq!(lane.keepalive_state, KeepaliveState::Idle);
        assert!(lane.discard_targets[1].last_io >= t6);
        assert_eq!(lane.discard_targets[0].last_io, t6);
        assert_eq!(stats.keepalive_reads.load(Ordering::Relaxed), 1);

        // Both backing files overdue with equal-age idle deadlines: each
        // keepalive refreshes one target, then none remains due.
        for target in &mut lane.discard_targets {
            target.last_io = t0;
        }
        let now = t0 + Duration::from_millis(10);
        while Instant::now() < now {
            std::thread::sleep(Duration::from_millis(1));
        }
        let stats = Stats::default();
        assert_eq!(lane.next_keepalive_target, 0);
        let pushed_before = env.env.lock().unwrap().pushed_sqes.len();
        assert_eq!(
            lane.issue_due_keepalive_read(now, interval, &stats),
            Some(KeepaliveSubmit::Submitted)
        );
        assert_eq!(env.env.lock().unwrap().pushed_sqes[pushed_before].file, 1);
        lane.reap_completions();
        assert_eq!(lane.keepalive_state, KeepaliveState::Idle);
        let pushed_before = env.env.lock().unwrap().pushed_sqes.len();
        assert_eq!(
            lane.issue_due_keepalive_read(now, interval, &stats),
            Some(KeepaliveSubmit::Submitted)
        );
        assert_eq!(env.env.lock().unwrap().pushed_sqes[pushed_before].file, 2);
        lane.reap_completions();
        assert_eq!(lane.keepalive_state, KeepaliveState::Idle);
        let pushed_before = env.env.lock().unwrap().pushed_sqes.len();
        assert_eq!(
            lane.issue_due_keepalive_read(now, interval, &stats),
            None
        );
        assert_eq!(env.env.lock().unwrap().pushed_sqes.len(), pushed_before);
        assert_eq!(stats.keepalive_reads.load(Ordering::Relaxed), 2);
        drop(lane);
        drop(env);
    }

    #[test]
    #[cfg(unix)]
    fn striped_lane_inflight_keepalive_uses_bounded_recheck_and_preserves_earliest_deadline() {
        let bytes0: Vec<u8> = (0..8 * BLOCK)
            .map(|index| ((index * 7 + 1) & 0xff) as u8)
            .collect();
        let bytes1: Vec<u8> = (0..9 * BLOCK)
            .map(|index| ((index * 13 + 3) & 0xff) as u8)
            .collect();
        let bytes2: Vec<u8> = (0..10 * BLOCK)
            .map(|index| ((index * 17 + 5) & 0xff) as u8)
            .collect();
        let guard0 = TempFileGuard::new("helios-engram-fake-w109-busy-unused", &bytes0);
        let guard1 = TempFileGuard::new("helios-engram-fake-w109-busy-a", &bytes1);
        let guard2 = TempFileGuard::new("helios-engram-fake-w109-busy-b", &bytes2);
        let files = [
            Arc::new(File::open(&guard0.0).unwrap()),
            Arc::new(File::open(&guard1.0).unwrap()),
            Arc::new(File::open(&guard2.0).unwrap()),
        ];
        let interval = Duration::from_millis(20);

        // Case A: both targets are overdue while file 1's keepalive is in flight.
        {
            let env = FakeEnvHandle::install(None);
            let mut lane =
                UnixLane::<FakeUring>::new(8, &files, &[1, 2], BLOCK, 1, true, 0).unwrap();
            assert_eq!(
                lane.discard_targets
                    .iter()
                    .map(|target| target.file)
                    .collect::<Vec<_>>(),
                vec![1, 2]
            );
            let stats = Stats::default();
            let now = Instant::now();
            let overdue = now - Duration::from_millis(25);
            for target in &mut lane.discard_targets {
                target.last_io = overdue;
            }
            lane.ring
                .state
                .lock()
                .unwrap()
                .submit_script
                .push_back(FakeSubmitAction::Ok {
                    consume: Some(1),
                    complete: FakeCompletePlan::Only {
                        real: 0,
                        pads: 0,
                        keepalive: 0,
                    },
                });
            assert!(lane.maybe_keepalive(now, interval, &stats));
            assert_eq!(lane.keepalive_state, KeepaliveState::InFlight);
            assert_eq!(lane.next_keepalive_retry, None);
            assert!(lane.discard_targets[0].last_io >= now);
            assert_eq!(lane.discard_targets[1].last_io, overdue);
            assert_eq!(stats.keepalive_reads.load(Ordering::Relaxed), 1);
            {
                let guard = env.env.lock().unwrap();
                let sqe = guard.pushed_sqes.last().unwrap();
                assert_eq!(sqe.kind, FakeKind::Keepalive);
                assert_eq!(sqe.file, 1);
                assert_eq!(sqe.buf_index, 8);
            }
            assert_eq!(
                lane.time_until_keepalive(now, interval),
                Some(Duration::ZERO)
            );
            let pushed_before = env.env.lock().unwrap().pushed_sqes.len();
            assert!(!lane.maybe_keepalive(now, interval, &stats));
            assert_eq!(
                lane.next_keepalive_retry,
                Some(now + KEEPALIVE_INFLIGHT_RECHECK)
            );
            assert_eq!(
                lane.time_until_keepalive(now, interval),
                Some(Duration::from_millis(1))
            );
            let half = now + Duration::from_micros(500);
            assert_eq!(
                lane.time_until_keepalive(half, interval),
                Some(Duration::from_micros(500))
            );
            assert!(!lane.maybe_keepalive(half, interval, &stats));
            assert_eq!(env.env.lock().unwrap().pushed_sqes.len(), pushed_before);
            let one_ms = now + Duration::from_millis(1);
            assert!(!lane.maybe_keepalive(one_ms, interval, &stats));
            assert_eq!(
                lane.time_until_keepalive(one_ms, interval),
                Some(Duration::from_millis(1))
            );
            assert_eq!(env.env.lock().unwrap().pushed_sqes.len(), pushed_before);
            lane.ring
                .state
                .lock()
                .unwrap()
                .complete(FakeCompletePlan::Only {
                    real: 0,
                    pads: 0,
                    keepalive: 1,
                });
            lane.ring
                .state
                .lock()
                .unwrap()
                .submit_script
                .push_back(FakeSubmitAction::Ok {
                    consume: Some(1),
                    complete: FakeCompletePlan::Only {
                        real: 0,
                        pads: 0,
                        keepalive: 1,
                    },
                });
            let done = now + Duration::from_micros(1200);
            assert_eq!(
                lane.time_until_keepalive(done, interval),
                Some(Duration::ZERO)
            );
            assert_eq!(lane.next_keepalive_retry, None);
            assert_eq!(lane.keepalive_state, KeepaliveState::Idle);
            assert!(lane.maybe_keepalive(done, interval, &stats));
            assert_eq!(lane.keepalive_state, KeepaliveState::InFlight);
            assert_eq!(stats.keepalive_reads.load(Ordering::Relaxed), 2);
            {
                let guard = env.env.lock().unwrap();
                assert_eq!(guard.pushed_sqes.len(), pushed_before + 1);
                let sqe = guard.pushed_sqes.last().unwrap();
                assert_eq!(sqe.kind, FakeKind::Keepalive);
                assert_eq!(sqe.file, 2);
                assert_eq!(sqe.buf_index, 8);
            }
            drop(lane);
        }

        // Case B: file 1 is overdue while file 2 is still 7 ms from its deadline.
        // An in-flight keepalive must preserve file 2's exact deadline and not
        // arm the 1 ms completion recheck.
        {
            let env = FakeEnvHandle::install(None);
            let mut lane =
                UnixLane::<FakeUring>::new(8, &files, &[1, 2], BLOCK, 1, true, 0).unwrap();
            let stats = Stats::default();
            let now = Instant::now();
            lane.discard_targets[0].last_io = now - Duration::from_millis(25);
            lane.discard_targets[1].last_io = now - Duration::from_millis(13);
            lane.ring
                .state
                .lock()
                .unwrap()
                .submit_script
                .push_back(FakeSubmitAction::Ok {
                    consume: Some(1),
                    complete: FakeCompletePlan::Only {
                        real: 0,
                        pads: 0,
                        keepalive: 0,
                    },
                });
            assert!(lane.maybe_keepalive(now, interval, &stats));
            assert_eq!(lane.keepalive_state, KeepaliveState::InFlight);
            assert_eq!(lane.next_keepalive_retry, None);
            assert_eq!(
                lane.time_until_keepalive(now, interval),
                Some(Duration::from_millis(7))
            );
            assert!(!lane.maybe_keepalive(now, interval, &stats));
            assert_eq!(lane.next_keepalive_retry, None);
            {
                let guard = env.env.lock().unwrap();
                assert_eq!(guard.pushed_sqes.len(), 1);
                let sqe = &guard.pushed_sqes[0];
                assert_eq!(sqe.kind, FakeKind::Keepalive);
                assert_eq!(sqe.file, 1);
                assert_eq!(sqe.buf_index, 8);
            }
            drop(lane);
        }

        // Case C: transient EAGAIN keeps the SQE queued and preserves the full
        // keepalive interval backoff rather than the short completion recheck.
        {
            let env = FakeEnvHandle::install(None);
            let mut lane =
                UnixLane::<FakeUring>::new(8, &files, &[1, 2], BLOCK, 1, true, 0).unwrap();
            let stats = Stats::default();
            let now = Instant::now();
            lane.discard_targets[0].last_io = now - Duration::from_millis(25);
            lane.ring
                .state
                .lock()
                .unwrap()
                .submit_script
                .push_back(FakeSubmitAction::Error(libc::EAGAIN));
            assert!(!lane.maybe_keepalive(now, interval, &stats));
            assert_eq!(lane.keepalive_state, KeepaliveState::Queued);
            assert_eq!(stats.keepalive_reads.load(Ordering::Relaxed), 0);
            assert_eq!(
                lane.time_until_keepalive(now, interval),
                Some(interval)
            );
            {
                let guard = env.env.lock().unwrap();
                assert_eq!(guard.pushed_sqes.len(), 1);
                let sqe = &guard.pushed_sqes[0];
                assert_eq!(sqe.kind, FakeKind::Keepalive);
                assert_eq!(sqe.file, 1);
            }
            drop(lane);
        }
        drop(files);
        drop((guard0, guard1, guard2));
    }

    #[test]
    #[cfg(unix)]
    fn disk_reader_keepalive_refreshes_idle_striped_backing_file() {
        let bytes0: Vec<u8> = (0..8 * BLOCK)
            .map(|index| ((index * 11 + 7) & 0xff) as u8)
            .collect();
        let bytes1: Vec<u8> = (0..8 * BLOCK)
            .map(|index| ((index * 23 + 9) & 0xff) as u8)
            .collect();
        let guard0 = TempFileGuard::new("helios-engram-w109-live-a", &bytes0);
        let guard1 = TempFileGuard::new("helios-engram-w109-live-b", &bytes1);
        let files = [
            Arc::new(File::open(&guard0.0).unwrap()),
            Arc::new(File::open(&guard1.0).unwrap()),
        ];
        let plane = Plane::from_segments(
            vec![
                PlaneSegment {
                    file: 0,
                    offset: 0,
                    nbytes: 8 * BLOCK,
                },
                PlaneSegment {
                    file: 1,
                    offset: 0,
                    nbytes: 8 * BLOCK,
                },
            ],
            BLOCK,
        )
        .unwrap();
        let planes = Planes::single(plane);
        let stats = Arc::new(Stats::default());
        let mut reader = DiskReader::from_files_with_config(
            &files,
            &planes,
            false,
            stats.clone(),
            1,
            4,
            DiskConfig {
                keepalive_ms: 5,
                read_batch: Some(1),
                mlock_row_cache: false,
                read_block_override: Some(BLOCK),
            },
        )
        .unwrap();
        assert_eq!(reader.read_block, BLOCK);
        assert_eq!(
            reader.lanes[0]
                .discard_targets
                .iter()
                .map(|target| target.file)
                .collect::<Vec<_>>(),
            vec![0, 1]
        );
        let initial_file1_last_io = reader.lanes[0].discard_targets[1].last_io;
        let ids = [0i64];
        let expected = &bytes0[..BLOCK];
        let deadline = Instant::now() + Duration::from_millis(15);
        let mut gathers = 0u64;
        while gathers < 8 || Instant::now() < deadline {
            let mut output = vec![0x5Au8; BLOCK];
            reader
                .gather(
                    &planes,
                    &ids,
                    &mut output,
                    GatherPriority {
                        sequence: 0,
                        layer: 0,
                    },
                    false,
                )
                .unwrap();
            assert_eq!(output, expected);
            gathers += 1;
            reader.maybe_keepalive();
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(gathers > 0);
        assert!(stats.disk_reads.load(Ordering::Relaxed) >= gathers);
        assert!(
            stats.keepalive_reads.load(Ordering::Relaxed) >= 1,
            "continuous file 0 traffic must not starve file 1 keepalives"
        );
        assert!(
            reader.lanes[0].discard_targets[1].last_io > initial_file1_last_io,
            "keepalive must refresh the idle file 1 target timestamp"
        );
        let drain_deadline = Instant::now() + Duration::from_secs(2);
        while reader.lanes[0].keepalive_state != KeepaliveState::Idle
            || reader.lanes[0].discard_in_flight > 0
        {
            reader.lanes[0].reap_completions();
            assert!(
                Instant::now() < drain_deadline,
                "keepalive read did not complete"
            );
            std::thread::yield_now();
        }
        reader.lanes[0].drain_held();
        assert_eq!(reader.lanes[0].real_queued, 0);
        assert_eq!(reader.lanes[0].real_in_flight, 0);
        assert_eq!(reader.lanes[0].discard_queued, 0);
        assert_eq!(reader.lanes[0].discard_in_flight, 0);
        assert!(reader.lanes[0].broken.is_none());
        assert_eq!(reader.lanes[0].free_slots.len(), 4);
        drop(reader);
    }

}
