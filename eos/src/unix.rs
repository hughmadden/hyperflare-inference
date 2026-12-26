/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use std::{
    fs::{File, OpenOptions},
    io,
    os::{fd::AsRawFd, unix::fs::OpenOptionsExt},
    path::Path,
    time::Duration,
};

/// # Safety
///
/// `address` must be valid for writes of `bytes` bytes for the call.
pub unsafe fn read_at_raw(
    file: &File,
    address: *mut u8,
    bytes: usize,
    offset: u64,
) -> io::Result<usize> {
    let offset = libc::off_t::try_from(offset).map_err(|_| io::ErrorKind::InvalidInput)?;
    loop {
        let count = unsafe { libc::pread(file.as_raw_fd(), address.cast(), bytes, offset) };
        if count >= 0 {
            return Ok(count as usize);
        }
        let error = io::Error::last_os_error();
        if error.kind() != io::ErrorKind::Interrupted {
            return Err(error);
        }
    }
}

pub fn direct_file(path: &Path, write: bool) -> io::Result<File> {
    OpenOptions::new()
        .read(!write)
        .write(write)
        .create(write)
        .truncate(write)
        .mode(0o600)
        .custom_flags(libc::O_DIRECT)
        .open(path)
}

/// Open without following symlinks, preserving existing bytes when writing.
pub fn direct_update_file(path: &Path, write: bool) -> io::Result<File> {
    let mut options = OpenOptions::new();
    options
        .read(true)
        .write(write)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_DIRECT);
    if write {
        options.create(true).truncate(false);
    }
    options.open(path)
}

pub fn direct_reopen(file: &File) -> io::Result<File> {
    direct_file(
        Path::new(&format!("/proc/self/fd/{}", file.as_raw_fd())),
        false,
    )
}

/// Smallest direct-I/O alignment the reader can use for sub-page `O_DIRECT` reads.
pub const MIN_DIRECT_IO_BLOCK: usize = 512;

/// Filesystem page size and the largest supported direct-I/O alignment.
pub const DEFAULT_DIRECT_IO_BLOCK: usize = 4096;

/// Validate a probed direct-I/O alignment: power of two, at most page size,
/// with smaller alignments clamped up to the minimum 512-byte sector.
pub fn validate_direct_io_align(align: usize) -> Option<usize> {
    if align == 0 || !align.is_power_of_two() || align > DEFAULT_DIRECT_IO_BLOCK {
        return None;
    }
    Some(align.max(MIN_DIRECT_IO_BLOCK))
}

#[cfg(target_os = "linux")]
fn fd_has_o_direct(file: &File) -> bool {
    let flags = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GETFL) };
    flags >= 0 && (flags & libc::O_DIRECT) != 0
}

#[cfg(target_os = "linux")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DirectIoStatx {
    mask: u32,
    mem_align: u32,
    offset_align: u32,
}

#[cfg(target_os = "linux")]
trait DirectIoProbe {
    fn statx_dio(&mut self) -> Option<DirectIoStatx>;
    fn blksszget(&mut self) -> Option<u32>;
    fn o_direct(&mut self) -> bool;
    fn reopen_direct(&mut self) -> bool;
    fn file_len(&mut self) -> u64;
    fn pread(&mut self, buffer: *mut u8, bytes: usize, offset: u64) -> io::Result<usize>;
}

#[cfg(target_os = "linux")]
struct FileDirectIoProbe<'a> {
    file: &'a File,
    reopened: Option<File>,
}

#[cfg(target_os = "linux")]
impl DirectIoProbe for FileDirectIoProbe<'_> {
    fn statx_dio(&mut self) -> Option<DirectIoStatx> {
        let mut stx: libc::statx = unsafe { std::mem::zeroed() };
        let rc = unsafe {
            libc::statx(
                self.file.as_raw_fd(),
                c"".as_ptr(),
                libc::AT_EMPTY_PATH,
                libc::STATX_DIOALIGN,
                &mut stx,
            )
        };
        if rc != 0 {
            return None;
        }
        Some(DirectIoStatx {
            mask: stx.stx_mask,
            mem_align: stx.stx_dio_mem_align,
            offset_align: stx.stx_dio_offset_align,
        })
    }

    fn blksszget(&mut self) -> Option<u32> {
        let mut sector: libc::c_int = 0;
        let rc = unsafe {
            libc::ioctl(self.file.as_raw_fd(), libc::BLKSSZGET as _, &mut sector)
        };
        (rc == 0).then_some(sector.max(0) as u32)
    }

    fn o_direct(&mut self) -> bool {
        fd_has_o_direct(self.file)
    }

    fn reopen_direct(&mut self) -> bool {
        match direct_reopen(self.file) {
            Ok(file) => {
                self.reopened = Some(file);
                true
            }
            Err(_) => false,
        }
    }

    fn file_len(&mut self) -> u64 {
        self.file.metadata().map(|metadata| metadata.len()).unwrap_or(0)
    }

    fn pread(&mut self, buffer: *mut u8, bytes: usize, offset: u64) -> io::Result<usize> {
        let file = self.reopened.as_ref().unwrap_or(self.file);
        // SAFETY: The probe allocated a valid aligned buffer of at least `bytes` bytes.
        unsafe { read_at_raw(file, buffer, bytes, offset) }
    }
}

#[cfg(target_os = "linux")]
struct AlignedProbeBuffer(usize);

#[cfg(target_os = "linux")]
impl Drop for AlignedProbeBuffer {
    fn drop(&mut self) {
        // SAFETY: The address and length match the `allocate_aligned` call.
        unsafe { crate::free_aligned(self.0, DEFAULT_DIRECT_IO_BLOCK) };
    }
}

#[cfg(target_os = "linux")]
fn run_direct_io_pread_probe<P: DirectIoProbe>(
    probe: &mut P,
    candidate: Option<usize>,
    file_len: u64,
) -> usize {
    if file_len == 0 {
        return DEFAULT_DIRECT_IO_BLOCK;
    }
    let scratch = match crate::allocate_aligned(DEFAULT_DIRECT_IO_BLOCK) {
        Ok(address) => AlignedProbeBuffer(address),
        Err(_) => return DEFAULT_DIRECT_IO_BLOCK,
    };
    let probe_len = candidate.unwrap_or(MIN_DIRECT_IO_BLOCK);
    let probe_offset = if file_len >= (probe_len as u64).saturating_mul(2) {
        probe_len as u64
    } else {
        0
    };
    match probe.pread(scratch.0 as *mut u8, probe_len, probe_offset) {
        Ok(_) => probe_len,
        Err(_) => DEFAULT_DIRECT_IO_BLOCK,
    }
}

#[cfg(target_os = "linux")]
fn probe_direct_io_alignment_with<P: DirectIoProbe>(probe: &mut P) -> usize {
    if let Some(dio) = probe.statx_dio()
        && (dio.mask & libc::STATX_DIOALIGN) != 0
        && dio.offset_align != 0
    {
        if dio.mem_align > DEFAULT_DIRECT_IO_BLOCK as u32 {
            return DEFAULT_DIRECT_IO_BLOCK;
        }
        if let Some(align) = validate_direct_io_align(dio.offset_align as usize) {
            if align == DEFAULT_DIRECT_IO_BLOCK {
                return DEFAULT_DIRECT_IO_BLOCK;
            }
            if probe.o_direct() {
                let file_len = probe.file_len();
                if file_len > 0 {
                    return run_direct_io_pread_probe(probe, Some(align), file_len);
                }
            }
            return align;
        }
    }
    if let Some(sector_size) = probe.blksszget()
        && let Some(align) = validate_direct_io_align(sector_size as usize)
    {
        return align;
    }
    if !probe.o_direct() && !probe.reopen_direct() {
        return DEFAULT_DIRECT_IO_BLOCK;
    }
    let file_len = probe.file_len();
    run_direct_io_pread_probe(probe, None, file_len)
}

/// Probe the smallest usable direct-I/O read alignment for `file`.
pub fn direct_io_alignment(file: &File) -> usize {
    #[cfg(target_os = "linux")]
    {
        let mut probe = FileDirectIoProbe {
            file,
            reopened: None,
        };
        probe_direct_io_alignment_with(&mut probe)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = file;
        DEFAULT_DIRECT_IO_BLOCK
    }
}

/// Current process's `RLIMIT_MEMLOCK` soft limit.
///
/// Returns `None` when `getrlimit` fails, `Some(None)` for an unlimited soft
/// limit, and `Some(Some(limit))` otherwise.
pub fn rlimit_memlock_soft() -> Option<Option<u64>> {
    #[cfg(target_os = "linux")]
    {
        let mut limit: libc::rlimit = unsafe { std::mem::zeroed() };
        if unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut limit) } != 0 {
            return None;
        }
        if limit.rlim_cur == libc::RLIM_INFINITY {
            Some(None)
        } else {
            Some(Some(limit.rlim_cur as u64))
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Whether `requested_bytes` fits in the memlock soft limit while retaining an
/// eighth-of-limit (capped at 64 MiB) reserve for other locked mappings.
pub fn memlock_has_headroom(
    requested_bytes: u64,
    soft_limit: Option<u64>,
    current_locked_bytes: u64,
) -> bool {
    match soft_limit {
        None => true,
        Some(limit) => {
            let reserve = (limit / 8).min(64u64 << 20);
            current_locked_bytes
                .saturating_add(requested_bytes)
                .saturating_add(reserve)
                <= limit
        }
    }
}

/// Best-effort `mlock` of an existing mapping; never fails the caller.
///
/// # Safety
///
/// `[address, address + bytes)` must be a mapped, writable region owned by the
/// calling process for the duration of the call.
pub unsafe fn try_mlock_best_effort(address: usize, bytes: usize) -> crate::MlockOutcome {
    #[cfg(target_os = "linux")]
    {
        use crate::MlockOutcome;
        if bytes == 0 {
            return MlockOutcome::Locked;
        }
        let requested = bytes as u64;
        if let Some(soft_limit) = rlimit_memlock_soft() {
            let current_locked = crate::process_vm_locked_bytes().unwrap_or(0);
            if !memlock_has_headroom(requested, soft_limit, current_locked) {
                return MlockOutcome::SkippedInsufficientLimit {
                    requested,
                    current_locked,
                    soft_limit: soft_limit.unwrap_or(0),
                };
            }
        }
        let rc = unsafe { libc::mlock(address as *const libc::c_void, bytes) };
        if rc == 0 {
            MlockOutcome::Locked
        } else {
            MlockOutcome::Failed(io::Error::last_os_error().raw_os_error().unwrap_or(0))
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (address, bytes);
        crate::MlockOutcome::Unsupported
    }
}

pub fn release_page_cache(file: &File) {
    unsafe {
        libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
    }
}

pub fn release_page_cache_range(file: &File, offset: u64, len: u64) {
    if len == 0 {
        return;
    }
    if let (Ok(offset), Ok(len)) = (libc::off_t::try_from(offset), libc::off_t::try_from(len)) {
        unsafe {
            libc::posix_fadvise(file.as_raw_fd(), offset, len, libc::POSIX_FADV_DONTNEED);
        }
    } else {
        release_page_cache(file);
    }
}

pub fn page_size() -> usize {
    usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap_or(4096)
}

pub fn lower_priority(nice: i32) {
    unsafe {
        let param = std::mem::zeroed();
        libc::sched_setscheduler(0, libc::SCHED_BATCH, &param);
        libc::setpriority(libc::PRIO_PROCESS, 0, nice);
    }
}

/// Maximum bytes prefaulted per `MADV_POPULATE_WRITE` call to bound `mmap_lock` hold time.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
const POPULATE_CHUNK_BYTES: usize = 64 << 20;

/// Upper bound on adaptive hugepage chunk size (unless the kernel PMD size is larger).
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
const ADAPTIVE_MAX_CHUNK_BYTES: usize = 16 << 20;

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ThpEnabled {
    Always,
    Madvise,
    Never,
    Unknown,
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ThpDefrag {
    Always,
    Defer,
    DeferPlusMadvise,
    Madvise,
    Never,
    Unknown,
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PopulationMode {
    BasePages,
    EagerHugepage,
    KernelDefaultOpportunistic,
    AdaptiveHugepage { fallback_needs_nohugepage: bool },
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ThpPolicy {
    page_size: usize,
    hpage_pmd_size: Option<usize>,
    mode: PopulationMode,
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ChunkStallCheck {
    Healthy,
    CheckCompactStall,
    Stalled,
}

/// Explicit 2 MiB Linux `MAP_HUGETLB` page size (`2,097,152` bytes).
pub const HUGETLB_2MB: usize = 2 << 20;

/// Round `bytes` up to a non-zero multiple of [`HUGETLB_2MB`] (`2,097,152` bytes).
/// Returns `None` for zero or on `usize` overflow.
pub fn align_up_hugetlb_2mb(bytes: usize) -> Option<usize> {
    if bytes == 0 {
        return None;
    }
    bytes.checked_next_multiple_of(HUGETLB_2MB)
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
const HUGETLB_DRIVER_SYMBOL: &str = "nv_get_compound_order";

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_host_hugetlb_force(value: Option<&str>) -> bool {
    matches!(
        value.map(str::trim),
        Some(s) if s.eq_ignore_ascii_case("force")
    )
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_host_hugetlb_flag(value: Option<&str>) -> bool {
    matches!(
        value.map(str::trim),
        Some(s)
            if s.eq_ignore_ascii_case("1")
                || s.eq_ignore_ascii_case("true")
                || s.eq_ignore_ascii_case("yes")
                || s.eq_ignore_ascii_case("on")
                || s.eq_ignore_ascii_case("force")
    )
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn kallsyms_line_matches_symbol(line: &str, symbol: &str) -> bool {
    line.split_whitespace().nth(2) == Some(symbol)
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn kallsyms_reader_has_symbol<R: std::io::BufRead>(reader: R, symbol: &str) -> bool {
    for line in reader.lines() {
        let Ok(line) = line else {
            return false;
        };
        if kallsyms_line_matches_symbol(&line, symbol) {
            return true;
        }
    }
    false
}

#[cfg_attr(not(test), allow(dead_code))]
fn should_use_host_hugetlb(env_value: Option<&str>, driver_supported: bool) -> bool {
    parse_host_hugetlb_force(env_value) || (parse_host_hugetlb_flag(env_value) && driver_supported)
}

#[cfg(target_os = "linux")]
fn driver_supports_hugetlb_2mb() -> bool {
    static SUPPORTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SUPPORTED.get_or_init(|| {
        let Ok(file) = std::fs::File::open("/proc/kallsyms") else {
            return false;
        };
        kallsyms_reader_has_symbol(std::io::BufReader::new(file), HUGETLB_DRIVER_SYMBOL)
    })
}

#[cfg(target_os = "linux")]
static WARNED_HUGETLB_FALLBACK: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

#[cfg(target_os = "linux")]
fn warn_hugetlb_fallback_once(message: &str) {
    if !WARNED_HUGETLB_FALLBACK.swap(true, std::sync::atomic::Ordering::Relaxed) {
        eprintln!("warning: {message}");
    }
}

/// Reports whether opt-in 2 MiB `MAP_HUGETLB` host backing is requested via
/// `FLARE_HOST_HUGETLB=1` (with `nv_get_compound_order` present in `/proc/kallsyms`)
/// or `FLARE_HOST_HUGETLB=force` (when a confined AppArmor container cannot read
/// `/proc/kallsyms` and the host launcher has verified the driver).
pub fn host_hugetlb_enabled() -> bool {
    #[cfg(target_os = "linux")]
    {
        let value = std::env::var("FLARE_HOST_HUGETLB").ok();
        if parse_host_hugetlb_force(value.as_deref()) {
            return true;
        }
        if !parse_host_hugetlb_flag(value.as_deref()) {
            return false;
        }
        if driver_supports_hugetlb_2mb() {
            true
        } else {
            warn_hugetlb_fallback_once(
                "FLARE_HOST_HUGETLB=1 requested, but kernel symbol nv_get_compound_order was not readable in /proc/kallsyms (under confined AppArmor, verify on host and set FLARE_HOST_HUGETLB=force); falling back to standard anonymous mapping",
            );
            false
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

#[cfg(target_os = "linux")]
static HUGETLB_MAPPINGS: std::sync::OnceLock<
    std::sync::Mutex<std::collections::HashMap<usize, usize>>,
> = std::sync::OnceLock::new();

#[cfg(target_os = "linux")]
fn hugetlb_mappings() -> &'static std::sync::Mutex<std::collections::HashMap<usize, usize>> {
    HUGETLB_MAPPINGS.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
}

/// Returns the actual mapped length for a host buffer returned by [`map_host`] or
/// [`try_map_hugetlb_2mb`]. For 2 MiB `MAP_HUGETLB` mappings this is the 2 MiB-rounded
/// length required by `cuMemHostRegister_v2` and `munmap`; otherwise `requested_bytes`
/// is returned unchanged.
pub fn host_mapping_len(address: usize, requested_bytes: usize) -> usize {
    #[cfg(target_os = "linux")]
    {
        hugetlb_mappings()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&address)
            .copied()
            .unwrap_or(requested_bytes)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = address;
        requested_bytes
    }
}

/// Reports whether `address` is currently tracked as an explicit 2 MiB `MAP_HUGETLB`
/// mapping created by [`map_host`] or [`try_map_hugetlb_2mb`].
pub fn is_hugetlb_mapping(address: usize) -> bool {
    #[cfg(target_os = "linux")]
    {
        hugetlb_mappings()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(&address)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = address;
        false
    }
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
const MPOL_DEFAULT: libc::c_int = 0;
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
const MPOL_PREFERRED: libc::c_int = 1;
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
const MPOL_INTERLEAVE: libc::c_int = 3;
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
const MPOL_LOCAL: libc::c_int = 4;
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
const MAX_NUMA_INTERLEAVE_NODES: u32 = 1024;

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn online_allowed_nodes(
    online: Option<&[(u32, u32)]>,
    allowed: Option<&[(u32, u32)]>,
) -> Vec<u32> {
    let Some(source) = online.or(allowed) else {
        return Vec::new();
    };
    let mut nodes: Vec<u32> = Vec::new();
    for &(start, end) in source {
        let clamped_end = end.min(MAX_NUMA_INTERLEAVE_NODES - 1);
        if start > clamped_end {
            continue;
        }
        for node in start..=clamped_end {
            if node_allowed(node, allowed) {
                nodes.push(node);
            }
        }
    }
    nodes.sort_unstable();
    nodes.dedup();
    nodes
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn numa_interleave_mask(
    online: Option<&[(u32, u32)]>,
    allowed: Option<&[(u32, u32)]>,
) -> Option<(Vec<libc::c_ulong>, libc::c_ulong)> {
    let nodes = online_allowed_nodes(online, allowed);
    if nodes.len() < 2 {
        return None;
    }
    let bits_per_word = std::mem::size_of::<libc::c_ulong>() * 8;
    let max_node = *nodes.last()? as usize;
    let words = (max_node / bits_per_word) + 1;
    let mut mask = vec![0 as libc::c_ulong; words];
    for node in nodes {
        let idx = node as usize;
        mask[idx / bits_per_word] |= (1 as libc::c_ulong) << (idx % bits_per_word);
    }
    // Linux get_nodes() evaluates `maxnode - 1` bits, so `max_node + 2` covers `0..=max_node`.
    let maxnode = (max_node + 2) as libc::c_ulong;
    Some((mask, maxnode))
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn single_node_numa_mask(
    node: u32,
    allowed: Option<&[(u32, u32)]>,
) -> Option<(Vec<libc::c_ulong>, libc::c_ulong)> {
    if node >= MAX_NUMA_INTERLEAVE_NODES || !node_allowed(node, allowed) {
        return None;
    }
    let bits_per_word = std::mem::size_of::<libc::c_ulong>() * 8;
    let idx = node as usize;
    let words = (idx / bits_per_word) + 1;
    let mut mask = vec![0 as libc::c_ulong; words];
    mask[idx / bits_per_word] |= (1 as libc::c_ulong) << (idx % bits_per_word);
    // Linux get_nodes() evaluates `maxnode - 1` bits, so `idx + 2` covers `0..=idx`.
    let maxnode = (idx + 2) as libc::c_ulong;
    Some((mask, maxnode))
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_hugetlb_2mb_page_count_bytes(contents: &str) -> Option<u64> {
    contents
        .trim()
        .parse::<u64>()
        .ok()?
        .checked_mul(HUGETLB_2MB as u64)
}

#[cfg(target_os = "linux")]
fn hugetlb_2mb_sysfs_pages(file: &str) -> Option<u64> {
    std::fs::read_to_string(format!(
        "/sys/kernel/mm/hugepages/hugepages-2048kB/{file}"
    ))
    .ok()?
    .trim()
    .parse::<u64>()
    .ok()
}

#[cfg(target_os = "linux")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Hugetlb2mbCounters {
    free_pages: u64,
    reserved_pages: u64,
    overcommit_pages: u64,
    surplus_pages: u64,
}

/// Huge pages currently usable for a new 2 MiB mapping.
///
/// `free_pages` includes pages promised to existing reservations, so subtract
/// `reserved_pages`; reservations beyond the free pool must come from the
/// overcommit quota. The overcommit quota is also reduced by already-consumed
/// surplus pages. This prevents a mapping from passing the precheck while a
/// later prefault fault delivers SIGBUS because the request exceeds remaining
/// pool plus overcommit capacity.
/// Reservation-aware available 2 MiB pages shared by mapping prechecks and
/// Selene's planning budget so fallback to 4 KiB mappings is never a surprise.
pub fn available_hugetlb_2mb_pages(
    free_pages: u64,
    reserved_pages: u64,
    overcommit_pages: u64,
    surplus_pages: u64,
) -> u64 {
    let unreserved_free = free_pages.saturating_sub(reserved_pages);
    let reserved_beyond_free = reserved_pages.saturating_sub(free_pages);
    let overcommit_consumed = surplus_pages.max(reserved_beyond_free);
    unreserved_free.saturating_add(overcommit_pages.saturating_sub(overcommit_consumed))
}

/// Byte form of [`available_hugetlb_2mb_pages`].
pub fn available_hugetlb_2mb_bytes_from_pages(
    free_pages: u64,
    reserved_pages: u64,
    overcommit_pages: u64,
    surplus_pages: u64,
) -> u64 {
    available_hugetlb_2mb_pages(
        free_pages,
        reserved_pages,
        overcommit_pages,
        surplus_pages,
    )
    .saturating_mul(HUGETLB_2MB as u64)
}

#[cfg(target_os = "linux")]
fn hugetlb_available_pages(
    free_pages: u64,
    reserved_pages: u64,
    overcommit_pages: u64,
    surplus_pages: u64,
) -> u64 {
    available_hugetlb_2mb_pages(
        free_pages,
        reserved_pages,
        overcommit_pages,
        surplus_pages,
    )
}

#[cfg(target_os = "linux")]
fn hugetlb_global_counters() -> Option<Hugetlb2mbCounters> {
    Some(Hugetlb2mbCounters {
        free_pages: hugetlb_2mb_sysfs_pages("free_hugepages")?,
        reserved_pages: hugetlb_2mb_sysfs_pages("resv_hugepages")?,
        overcommit_pages: hugetlb_2mb_sysfs_pages("nr_overcommit_hugepages")?,
        surplus_pages: hugetlb_2mb_sysfs_pages("surplus_hugepages")?,
    })
}

/// Available 2 MiB huge pages for the cpuset-allowed pool plus remaining
/// overcommit capacity.
#[cfg(target_os = "linux")]
fn hugetlb_available_pages_current() -> Option<u64> {
    let counters = hugetlb_global_counters()?;
    let free_pages = free_hugetlb_2mb_bytes()? / HUGETLB_2MB as u64;
    Some(hugetlb_available_pages(
        free_pages,
        counters.reserved_pages,
        counters.overcommit_pages,
        counters.surplus_pages,
    ))
}

/// Available 2 MiB huge pages for one NUMA node, using that node's free pages
/// and the global reservation/surplus/overcommit counters conservatively.
#[cfg(target_os = "linux")]
fn hugetlb_available_pages_on_node(node: u32) -> Option<u64> {
    let counters = hugetlb_global_counters()?;
    let node_free_pages =
        free_hugetlb_2mb_bytes_on_node(node)? / HUGETLB_2MB as u64;
    Some(hugetlb_available_pages(
        node_free_pages,
        counters.reserved_pages,
        counters.overcommit_pages,
        counters.surplus_pages,
    ))
}

/// Whether a rounded 2 MiB HugeTLB request fits within the remaining available
/// huge pages (unreserved pool free + unconsumed overcommit quota).
#[cfg(target_os = "linux")]
fn hugetlb_request_fits(rounded_bytes: usize, available_pages: u64) -> bool {
    available_pages.saturating_mul(HUGETLB_2MB as u64) >= rounded_bytes as u64
}

/// Fail-closed precheck: unavailable counters cannot prove the mapping fits,
/// so the caller falls back to a standard mapping instead of risking SIGBUS.
#[cfg(target_os = "linux")]
fn hugetlb_precheck_fits(rounded_bytes: usize, available_pages: Option<u64>) -> bool {
    available_pages.is_some_and(|available| hugetlb_request_fits(rounded_bytes, available))
}

/// Aggregate and per-node 2 MiB HugeTLB budgets from one counter snapshot.
/// The aggregate applies the global reservation, surplus and overcommit terms
/// once to the sum of allowed-node free pages. Each per-node availability view
/// applies the same terms conservatively for legacy checks, while placement
/// accounting charges each deficient node's shortfall against the single
/// shared overcommit allowance exposed here.
pub fn available_hugetlb_2mb_budget() -> Option<crate::Hugetlb2mbBudget> {
    #[cfg(target_os = "linux")]
    {
        let counters = hugetlb_global_counters()?;
        let online = std::fs::read_to_string("/sys/devices/system/node/online")
            .ok()
            .and_then(|contents| parse_node_ranges(contents.trim()));
        let allowed = read_mems_allowed_list();
        let nodes = online_allowed_nodes(online.as_deref(), allowed.as_deref());
        if nodes.is_empty() {
            return None;
        }
        let mut free_pages = Vec::with_capacity(nodes.len());
        for &node in &nodes {
            free_pages.push(free_hugetlb_2mb_bytes_on_node(node)? / HUGETLB_2MB as u64);
        }
        let mut budget = hugetlb_2mb_budget_from_node_free_pages(
            &free_pages,
            counters.reserved_pages,
            counters.overcommit_pages,
            counters.surplus_pages,
        );
        budget.node_ids = nodes;
        Some(budget)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Pure budget arithmetic shared by [`available_hugetlb_2mb_budget`] and
/// tests. The global reservation, consumed surplus and overcommit allowance
/// are applied once to the aggregate. Per-node local bytes exclude overcommit so
/// placement checks can charge the summed node shortfalls against the single
/// shared overcommit allowance.
pub fn hugetlb_2mb_budget_from_node_free_pages(
    node_free_pages: &[u64],
    reserved_pages: u64,
    overcommit_pages: u64,
    surplus_pages: u64,
) -> crate::Hugetlb2mbBudget {
    let page_bytes = HUGETLB_2MB as u64;
    let total_free_pages = node_free_pages
        .iter()
        .copied()
        .fold(0u64, u64::saturating_add);
    let total_available_bytes = hugetlb_available_pages(
        total_free_pages,
        reserved_pages,
        overcommit_pages,
        surplus_pages,
    )
    .saturating_mul(page_bytes);
    let shared_overcommit_pages = overcommit_pages.saturating_sub(
        surplus_pages.max(reserved_pages.saturating_sub(total_free_pages)),
    );
    let per_node_available_bytes = node_free_pages
        .iter()
        .map(|&free_pages| {
            hugetlb_available_pages(
                free_pages,
                reserved_pages,
                overcommit_pages,
                surplus_pages,
            )
            .saturating_mul(page_bytes)
        })
        .collect();
    let per_node_local_bytes = node_free_pages
        .iter()
        .map(|&free_pages| free_pages.saturating_sub(reserved_pages).saturating_mul(page_bytes))
        .collect();
    crate::Hugetlb2mbBudget {
        total_available_bytes,
        node_ids: (0..node_free_pages.len() as u32).collect(),
        per_node_available_bytes,
        per_node_local_bytes,
        shared_overcommit_bytes: shared_overcommit_pages.saturating_mul(page_bytes),
    }
}

/// Aggregate available bytes and per-node local (non-overcommit) bytes for the
/// supplied per-node free page counts. Kept as the compact tuple form for
/// callers that only need placement-local capacity; production planning uses
/// the full [`crate::Hugetlb2mbBudget`] from
/// [`hugetlb_2mb_budget_from_node_free_pages`].
pub fn available_hugetlb_2mb_budget_from_node_free_pages(
    node_free_pages: &[u64],
    reserved_pages: u64,
    overcommit_pages: u64,
    surplus_pages: u64,
) -> (u64, Vec<u64>) {
    let budget = hugetlb_2mb_budget_from_node_free_pages(
        node_free_pages,
        reserved_pages,
        overcommit_pages,
        surplus_pages,
    );
    (budget.total_available_bytes, budget.per_node_local_bytes)
}

/// Available 2 MiB HugeTLB bytes after subtracting reservations and already
/// consumed surplus from all cpuset-allowed nodes. `None` when counters are
/// unavailable, which both planning and mapping treat as not fitting.
pub fn available_hugetlb_2mb_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let pages = hugetlb_available_pages_current()?;
        Some(pages.saturating_mul(HUGETLB_2MB as u64))
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Per-node available 2 MiB HugeTLB bytes using the same reservation,
/// surplus and overcommit accounting as mapping.
pub fn allowed_node_available_hugetlb_2mb_bytes() -> Option<Vec<(u32, u64)>> {
    #[cfg(target_os = "linux")]
    {
        let online = std::fs::read_to_string("/sys/devices/system/node/online")
            .ok()
            .and_then(|contents| parse_node_ranges(contents.trim()));
        let allowed = read_mems_allowed_list();
        let nodes = online_allowed_nodes(online.as_deref(), allowed.as_deref());
        if nodes.is_empty() {
            return None;
        }
        let mut per_node = Vec::with_capacity(nodes.len());
        for node in nodes {
            let pages = hugetlb_available_pages_on_node(node)?;
            per_node.push((node, pages.saturating_mul(HUGETLB_2MB as u64)));
        }
        Some(per_node)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Free pre-allocated 2 MiB `MAP_HUGETLB` bytes on NUMA `node`, if readable from Linux sysfs.
pub fn free_hugetlb_2mb_bytes_on_node(node: u32) -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let path = format!(
            "/sys/devices/system/node/node{node}/hugepages/hugepages-2048kB/free_hugepages"
        );
        let contents = std::fs::read_to_string(path).ok()?;
        parse_hugetlb_2mb_page_count_bytes(&contents)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = node;
        None
    }
}

/// Free pre-allocated 2 MiB `MAP_HUGETLB` bytes for each online, cpuset-allowed NUMA node.
/// Returns `None` when per-node hugepage sysfs entries are unavailable.
pub fn allowed_node_free_hugetlb_2mb_bytes() -> Option<Vec<(u32, u64)>> {
    #[cfg(target_os = "linux")]
    {
        let online = std::fs::read_to_string("/sys/devices/system/node/online")
            .ok()
            .and_then(|contents| parse_node_ranges(contents.trim()));
        let allowed = read_mems_allowed_list();
        let nodes = online_allowed_nodes(online.as_deref(), allowed.as_deref());
        if nodes.is_empty() {
            return None;
        }
        let mut per_node = Vec::with_capacity(nodes.len());
        for node in nodes {
            per_node.push((node, free_hugetlb_2mb_bytes_on_node(node)?));
        }
        Some(per_node)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Free pre-allocated 2 MiB `MAP_HUGETLB` bytes on the cpuset-allowed online
/// NUMA nodes. Returns `None` when any allowed node counter is unavailable so
/// planning and mapping fail closed instead of trusting a global pool total
/// that may include pages outside the process cpuset.
pub fn free_hugetlb_2mb_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let per_node = allowed_node_free_hugetlb_2mb_bytes()?;
        Some(
            per_node
                .into_iter()
                .fold(0u64, |acc, (_, bytes)| acc.saturating_add(bytes)),
        )
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

#[cfg(target_os = "linux")]
fn online_allowed_numa_interleave_mask() -> Option<(Vec<libc::c_ulong>, libc::c_ulong)> {
    let online = std::fs::read_to_string("/sys/devices/system/node/online")
        .ok()
        .and_then(|contents| parse_node_ranges(contents.trim()));
    let allowed = read_mems_allowed_list();
    numa_interleave_mask(online.as_deref(), allowed.as_deref())
}

#[cfg(target_os = "linux")]
const NUMA_MASK_WORDS: usize =
    (MAX_NUMA_INTERLEAVE_NODES as usize) / (std::mem::size_of::<libc::c_ulong>() * 8);

/// Scoped best-effort `set_mempolicy(...)` guard that restores the calling thread's
/// prior NUMA memory policy on drop.
#[cfg(target_os = "linux")]
struct MempolicyGuard {
    prev_mode: libc::c_int,
    prev_mask: [libc::c_ulong; NUMA_MASK_WORDS],
    prev_maxnode: libc::c_ulong,
    has_prev_mask: bool,
    active: bool,
}

#[cfg(target_os = "linux")]
type InterleavePolicyGuard = MempolicyGuard;

#[cfg(target_os = "linux")]
impl MempolicyGuard {
    fn enter(interleave: Option<&(Vec<libc::c_ulong>, libc::c_ulong)>) -> Self {
        Self::enter_mode(MPOL_INTERLEAVE, interleave)
    }

    fn enter_mode(
        mode: libc::c_int,
        policy: Option<&(Vec<libc::c_ulong>, libc::c_ulong)>,
    ) -> Self {
        let mut guard = Self {
            prev_mode: MPOL_DEFAULT,
            prev_mask: [0; NUMA_MASK_WORDS],
            prev_maxnode: 0,
            has_prev_mask: false,
            active: false,
        };
        let Some((mask, maxnode)) = policy else {
            return guard;
        };
        let query_maxnode =
            (NUMA_MASK_WORDS * std::mem::size_of::<libc::c_ulong>() * 8) as libc::c_ulong;
        let mut prev_mode: libc::c_int = MPOL_DEFAULT;
        // SAFETY: Output pointers and lengths match `prev_mode` and `guard.prev_mask`.
        let got_prev = unsafe {
            libc::syscall(
                libc::SYS_get_mempolicy,
                &mut prev_mode as *mut libc::c_int,
                guard.prev_mask.as_mut_ptr(),
                query_maxnode,
                0 as libc::c_ulong,
                0 as libc::c_ulong,
            ) == 0
        };
        // SAFETY: `mask` holds at least `ceil((maxnode - 1) / bits_per_long)` words.
        // Widen integer variadic arguments to `c_long` / `c_ulong` for LP64 `syscall(2)` ABI.
        let set_rc = unsafe {
            libc::syscall(
                libc::SYS_set_mempolicy,
                mode as libc::c_long,
                mask.as_ptr(),
                *maxnode,
            )
        };
        if set_rc != 0 {
            return guard;
        }
        if got_prev {
            guard.prev_mode = prev_mode;
            guard.prev_maxnode = query_maxnode;
            guard.has_prev_mask = true;
        }
        guard.active = true;
        guard
    }
}

#[cfg(target_os = "linux")]
impl Drop for MempolicyGuard {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let base_mode = self.prev_mode & 0xff;
        if base_mode == MPOL_DEFAULT || base_mode == MPOL_LOCAL || !self.has_prev_mask {
            unsafe {
                libc::syscall(
                    libc::SYS_set_mempolicy,
                    MPOL_DEFAULT as libc::c_long,
                    std::ptr::null::<libc::c_ulong>(),
                    0 as libc::c_ulong,
                );
            }
        } else {
            unsafe {
                libc::syscall(
                    libc::SYS_set_mempolicy,
                    self.prev_mode as libc::c_long,
                    self.prev_mask.as_ptr(),
                    self.prev_maxnode,
                );
            }
        }
    }
}

#[cfg(target_os = "linux")]
fn apply_mbind_policy(
    ptr: *mut libc::c_void,
    len: usize,
    mode: libc::c_int,
    policy: Option<&(Vec<libc::c_ulong>, libc::c_ulong)>,
) {
    let Some((mask, maxnode)) = policy else {
        return;
    };
    // Best-effort VMA-level NUMA placement so parallel faulting threads and later reads
    // follow the intended node affinity or interleave policy deterministically.
    // Cast every integer argument explicitly to `c_ulong` so variadic `libc::syscall`
    // populates full 64-bit argument registers on x86_64 and aarch64.
    unsafe {
        let _ = libc::syscall(
            libc::SYS_mbind,
            ptr,
            len as libc::c_ulong,
            mode as libc::c_ulong,
            mask.as_ptr(),
            *maxnode,
            0 as libc::c_ulong,
        );
    }
}

#[cfg(target_os = "linux")]
fn apply_mbind_interleave(
    ptr: *mut libc::c_void,
    len: usize,
    interleave: Option<&(Vec<libc::c_ulong>, libc::c_ulong)>,
) {
    apply_mbind_policy(ptr, len, MPOL_INTERLEAVE, interleave);
}

#[cfg(target_os = "linux")]
fn parallel_prefault_hugetlb_2mb(ptr: *mut u8, rounded_bytes: usize) {
    let total_pages = rounded_bytes / HUGETLB_2MB;
    if total_pages == 0 {
        return;
    }
    let cpus = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    let workers = cpus.clamp(1, 16).min(total_pages);
    if workers <= 1 {
        for page in 0..total_pages {
            // SAFETY: `page * HUGETLB_2MB < rounded_bytes` lies inside the writable mapping.
            unsafe {
                ptr.add(page * HUGETLB_2MB).write_volatile(0);
            }
        }
        return;
    }
    let base = ptr as usize;
    let pages_per_worker = total_pages.div_ceil(workers);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for worker in 0..workers {
            let start_page = worker * pages_per_worker;
            if start_page >= total_pages {
                break;
            }
            let end_page = (start_page + pages_per_worker).min(total_pages);
            match std::thread::Builder::new()
                .name(format!("flare-hugetlb-prefault-{worker}"))
                .spawn_scoped(scope, move || {
                    let p = base as *mut u8;
                    for page in start_page..end_page {
                        // SAFETY: Workers touch disjoint 2 MiB pages inside `[base, base + rounded_bytes)`.
                        unsafe {
                            p.add(page * HUGETLB_2MB).write_volatile(0);
                        }
                    }
                }) {
                Ok(handle) => handles.push(handle),
                Err(_) => {
                    for page in start_page..end_page {
                        // SAFETY: Disjoint slice owned by this fallback branch.
                        unsafe {
                            ptr.add(page * HUGETLB_2MB).write_volatile(0);
                        }
                    }
                }
            }
        }
        for handle in handles {
            let _ = handle.join();
        }
    });
}

#[cfg(target_os = "linux")]
fn try_map_hugetlb_2mb_raw_on_node(
    bytes: usize,
    numa_node: Option<u32>,
) -> io::Result<(*mut libc::c_void, usize)> {
    let rounded = align_up_hugetlb_2mb(bytes)
        .ok_or_else(|| io::Error::from_raw_os_error(libc::EINVAL))?;
    let (mode, mask) = if let Some(node) = numa_node {
        let allowed = read_mems_allowed_list();
        if let Some(node_mask) = single_node_numa_mask(node, allowed.as_deref()) {
            // Check per-node available 2 MiB hugepages (unreserved free plus
            // remaining global overcommit quota) before mapping so per-rank
            // allocations fall back locally rather than spilling across sockets
            // or risking SIGBUS under exhaustion.
            if !hugetlb_precheck_fits(rounded, hugetlb_available_pages_on_node(node)) {
                return Err(io::Error::from_raw_os_error(libc::ENOMEM));
            }
            (MPOL_PREFERRED, Some(node_mask))
        } else {
            if !hugetlb_precheck_fits(rounded, hugetlb_available_pages_current()) {
                return Err(io::Error::from_raw_os_error(libc::ENOMEM));
            }
            (MPOL_INTERLEAVE, online_allowed_numa_interleave_mask())
        }
    } else {
        if !hugetlb_precheck_fits(rounded, hugetlb_available_pages_current()) {
            return Err(io::Error::from_raw_os_error(libc::ENOMEM));
        }
        (MPOL_INTERLEAVE, online_allowed_numa_interleave_mask())
    };
    let _policy = MempolicyGuard::enter_mode(mode, mask.as_ref());
    let ptr = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            rounded,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_HUGETLB | libc::MAP_HUGE_2MB,
            -1,
            0,
        )
    };
    if ptr == libc::MAP_FAILED {
        return Err(io::Error::last_os_error());
    }
    apply_mbind_policy(ptr, rounded, mode, mask.as_ref());
    parallel_prefault_hugetlb_2mb(ptr.cast::<u8>(), rounded);
    Ok((ptr, rounded))
}

#[cfg(target_os = "linux")]
fn try_map_hugetlb_2mb_raw(bytes: usize) -> Option<(*mut libc::c_void, usize)> {
    let Some(rounded) = align_up_hugetlb_2mb(bytes) else {
        warn_hugetlb_fallback_once(&format!(
            "FLARE_HOST_HUGETLB=1 length rounding failed for {bytes} bytes; falling back to standard anonymous mapping"
        ));
        return None;
    };
    match try_map_hugetlb_2mb_raw_on_node(bytes, None) {
        Ok(mapped) => Some(mapped),
        Err(error) => {
            warn_hugetlb_fallback_once(&format!(
                "FLARE_HOST_HUGETLB=1 2 MiB MAP_HUGETLB mmap({rounded} bytes for requested {bytes} bytes) failed ({error}); falling back to standard anonymous mapping"
            ));
            None
        }
    }
}

#[cfg(target_os = "linux")]
fn record_hugetlb_mapping(address: usize, rounded: usize) {
    hugetlb_mappings()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(address, rounded);
}

#[cfg(target_os = "linux")]
fn try_map_hugetlb_2mb_with(
    bytes: usize,
    mapper: impl FnOnce(usize) -> Option<(*mut libc::c_void, usize)>,
) -> Option<(usize, usize)> {
    mapper(bytes).map(|(ptr, rounded)| {
        let address = ptr as usize;
        record_hugetlb_mapping(address, rounded);
        (address, rounded)
    })
}

/// Attempt to allocate a private anonymous 2 MiB `MAP_HUGETLB` mapping of `bytes`
/// rounded up to [`HUGETLB_2MB`], interleaved across online NUMA nodes and pre-faulted
/// in parallel. Returns `Some((address, rounded_bytes))` on success, or `None` if
/// HugeTLB is unsupported or allocation fails.
///
/// On Linux, successful mappings are recorded in the HugeTLB length table so
/// [`is_hugetlb_mapping`] and [`host_mapping_len`] return `true` and `rounded_bytes`.
/// The caller owns the returned mapping and must release it with [`unmap_host`] so
/// the tracking entry is cleared before virtual-address reuse.
pub fn try_map_hugetlb_2mb(bytes: usize) -> Option<(usize, usize)> {
    #[cfg(target_os = "linux")]
    {
        try_map_hugetlb_2mb_with(bytes, try_map_hugetlb_2mb_raw)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = bytes;
        None
    }
}

/// Attempt to allocate a private anonymous 2 MiB `MAP_HUGETLB` mapping of `bytes`
/// rounded up to [`HUGETLB_2MB`], preferring `numa_node` when specified and cpuset-allowed
/// (or interleaving across online allowed NUMA nodes when `numa_node` is `None`), and
/// pre-fault it in parallel. Returns `Ok((address, rounded_bytes))` on success, or the
/// underlying `io::Error` (`ENOMEM`, `EINVAL`, `Unsupported`, etc.) on failure so callers
/// can log exact fallback diagnostics without global once-only suppression.
///
/// On Linux, successful mappings are recorded in the HugeTLB length table and must be
/// released with [`unmap_host`].
pub fn try_map_hugetlb_2mb_result(
    bytes: usize,
    numa_node: Option<u32>,
) -> io::Result<(usize, usize)> {
    #[cfg(target_os = "linux")]
    {
        let (ptr, rounded) = try_map_hugetlb_2mb_raw_on_node(bytes, numa_node)?;
        let address = ptr as usize;
        record_hugetlb_mapping(address, rounded);
        Ok((address, rounded))
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (bytes, numa_node);
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "2 MiB MAP_HUGETLB is only supported on Linux",
        ))
    }
}

/// Attempt to reserve a fixed, 2 MiB-aligned `MAP_FIXED_NOREPLACE | MAP_HUGETLB | MAP_HUGE_2MB`
/// mapping with NUMA `MPOL_INTERLEAVE` policy attached to the VMA (without pre-faulting, so
/// callers can overlap physical faulting with device transfers). Returns `Some(address)` on
/// success or `None` to fall back to standard `MAP_FIXED_NOREPLACE`.
pub fn try_map_fixed_hugetlb_2mb(address: usize, bytes: usize) -> Option<usize> {
    #[cfg(target_os = "linux")]
    {
        if bytes == 0
            || !address.is_multiple_of(HUGETLB_2MB)
            || !bytes.is_multiple_of(HUGETLB_2MB)
        {
            return None;
        }
        let interleave = online_allowed_numa_interleave_mask();
        let _policy = InterleavePolicyGuard::enter(interleave.as_ref());
        let ptr = unsafe {
            libc::mmap(
                address as *mut libc::c_void,
                bytes,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE
                    | libc::MAP_ANONYMOUS
                    | libc::MAP_FIXED_NOREPLACE
                    | libc::MAP_HUGETLB
                    | libc::MAP_HUGE_2MB,
                -1,
                0,
            )
        };
        if ptr == address as *mut libc::c_void {
            apply_mbind_interleave(ptr, bytes, interleave.as_ref());
            return Some(address);
        }
        let error = io::Error::last_os_error();
        if ptr != libc::MAP_FAILED {
            unsafe {
                libc::munmap(ptr, bytes);
            }
        } else if error.raw_os_error() != Some(libc::EEXIST) {
            warn_hugetlb_fallback_once(&format!(
                "FLARE_HOST_HUGETLB=1 fixed 2 MiB MAP_HUGETLB mmap({bytes} bytes at {address:#x}) failed ({error}); falling back to standard anonymous mapping"
            ));
        }
        None
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (address, bytes);
        None
    }
}

struct MappingGuard {
    ptr: *mut libc::c_void,
    bytes: usize,
    #[cfg(target_os = "linux")]
    hugetlb: bool,
}

impl MappingGuard {
    #[cfg_attr(not(test), allow(dead_code))]
    fn map(bytes: usize) -> io::Result<Self> {
        Self::map_with_hugetlb(bytes, false)
    }

    fn map_with_hugetlb(bytes: usize, use_hugetlb: bool) -> io::Result<Self> {
        #[cfg(target_os = "linux")]
        if use_hugetlb
            && let Some((ptr, rounded)) = try_map_hugetlb_2mb_raw(bytes)
        {
            return Ok(Self {
                ptr,
                bytes: rounded,
                hugetlb: true,
            });
        }
        #[cfg(not(target_os = "linux"))]
        let _ = use_hugetlb;
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                bytes,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(Self {
            ptr,
            bytes,
            #[cfg(target_os = "linux")]
            hugetlb: false,
        })
    }

    fn ptr(&self) -> *mut libc::c_void {
        self.ptr
    }

    fn commit(self) -> usize {
        let address = self.ptr as usize;
        #[cfg(target_os = "linux")]
        if self.hugetlb {
            record_hugetlb_mapping(address, self.bytes);
        }
        std::mem::forget(self);
        address
    }
}

impl Drop for MappingGuard {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` and `self.bytes` come directly from `MappingGuard::map_with_hugetlb`
        // and ownership has not been transferred through `commit`.
        unsafe {
            libc::munmap(self.ptr, self.bytes);
        }
    }
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_active_sysfs_token(contents: &str) -> Option<&str> {
    contents
        .split_whitespace()
        .find_map(|token| token.strip_prefix('[')?.strip_suffix(']'))
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_thp_enabled(contents: &str) -> ThpEnabled {
    match parse_active_sysfs_token(contents) {
        Some("always") => ThpEnabled::Always,
        Some("madvise") => ThpEnabled::Madvise,
        Some("never") => ThpEnabled::Never,
        _ => ThpEnabled::Unknown,
    }
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn is_thp_shmem_denied(contents: &str) -> bool {
    parse_active_sysfs_token(contents) == Some("deny")
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn thp_defrag_nonblocking(defrag: ThpDefrag) -> bool {
    matches!(defrag, ThpDefrag::Defer | ThpDefrag::Never)
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn should_advise_hugepage_nonblocking(enabled: ThpEnabled, defrag: ThpDefrag) -> bool {
    // Conservatively require known `always` or `madvise` (failing closed on `Unknown`),
    // unlike `select_population_mode` which falls back eagerly when sysfs is unrecognized.
    matches!(enabled, ThpEnabled::Always | ThpEnabled::Madvise) && thp_defrag_nonblocking(defrag)
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn should_advise_shared_hugepage_nonblocking(shmem_denied: bool, defrag: ThpDefrag) -> bool {
    !shmem_denied && thp_defrag_nonblocking(defrag)
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_thp_defrag(contents: &str) -> ThpDefrag {
    match parse_active_sysfs_token(contents) {
        Some("always") => ThpDefrag::Always,
        Some("defer") => ThpDefrag::Defer,
        Some("defer+madvise") => ThpDefrag::DeferPlusMadvise,
        Some("madvise") => ThpDefrag::Madvise,
        Some("never") => ThpDefrag::Never,
        _ => ThpDefrag::Unknown,
    }
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn validate_hpage_pmd_size(hpage_pmd_size: usize, base_page_size: usize) -> Option<usize> {
    if base_page_size.is_power_of_two()
        && hpage_pmd_size.is_power_of_two()
        && hpage_pmd_size > base_page_size
    {
        Some(hpage_pmd_size)
    } else {
        None
    }
}

/// Derive the default Linux PMD hugepage size from the base page size when
/// `/sys/kernel/mm/transparent_hugepage/hpage_pmd_size` is unreadable:
/// 2 MiB on 4 KiB kernels, 32 MiB on 16 KiB kernels, and 512 MiB on 64 KiB kernels.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn default_hpage_pmd_size(base_page_size: usize) -> Option<usize> {
    if !base_page_size.is_power_of_two() || base_page_size < 8 {
        return None;
    }
    let derived = (base_page_size / 8).checked_mul(base_page_size)?;
    validate_hpage_pmd_size(derived, base_page_size)
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_hpage_pmd_size(contents: &str, base_page_size: usize) -> Option<usize> {
    let parsed = contents.trim().parse::<usize>().ok()?;
    validate_hpage_pmd_size(parsed, base_page_size)
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn select_population_mode(
    enabled: ThpEnabled,
    defrag: ThpDefrag,
    hpage_pmd_size: Option<usize>,
) -> PopulationMode {
    if hpage_pmd_size.is_none() || enabled == ThpEnabled::Never {
        return PopulationMode::BasePages;
    }
    if thp_defrag_nonblocking(defrag) {
        return PopulationMode::EagerHugepage;
    }
    if enabled == ThpEnabled::Always
        && matches!(defrag, ThpDefrag::Madvise | ThpDefrag::DeferPlusMadvise)
    {
        return PopulationMode::KernelDefaultOpportunistic;
    }
    let fallback_needs_nohugepage = matches!(enabled, ThpEnabled::Always | ThpEnabled::Unknown)
        || matches!(defrag, ThpDefrag::Always | ThpDefrag::Unknown);
    PopulationMode::AdaptiveHugepage {
        fallback_needs_nohugepage,
    }
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_node_ranges(raw: &str) -> Option<Vec<(u32, u32)>> {
    let raw = raw.trim();
    if raw.is_empty() {
        return None;
    }
    let mut ranges = Vec::new();
    for part in raw.split(',') {
        let part = part.trim();
        if part.is_empty() {
            return None;
        }
        if let Some((start, end)) = part.split_once('-') {
            let start = start.trim().parse::<u32>().ok()?;
            let end = end.trim().parse::<u32>().ok()?;
            if start > end {
                return None;
            }
            ranges.push((start, end));
        } else {
            let node = part.parse::<u32>().ok()?;
            ranges.push((node, node));
        }
    }
    (!ranges.is_empty()).then_some(ranges)
}

/// Parse `Mems_allowed_list:` from `/proc/self/status` into inclusive NUMA node
/// ranges. Returns `None` when the field is absent or malformed so callers fall
/// back to summing all nodes in `/proc/buddyinfo`.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_mems_allowed_list(status: &str) -> Option<Vec<(u32, u32)>> {
    let raw = status.lines().find_map(|line| {
        line.strip_prefix("Mems_allowed_list:")
            .map(str::trim)
            .filter(|s| !s.is_empty())
    })?;
    parse_node_ranges(raw)
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn node_allowed(node: u32, allowed: Option<&[(u32, u32)]>) -> bool {
    match allowed {
        None => true,
        Some(ranges) => ranges.iter().any(|&(start, end)| node >= start && node <= end),
    }
}

/// Parse weighted free PMD-sized huge pages from `/proc/buddyinfo`, optionally
/// restricted to NUMA nodes allowed by `/proc/self/status` (`Mems_allowed_list`).
///
/// Counts `Normal` and `Movable` zones when present, falling back to all parseable
/// zones on platforms without those zone names. Returns `None` when the inputs are
/// invalid or no parseable zone lines exist.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_buddyinfo_free_hugepages_for_nodes(
    contents: &str,
    hpage_pmd_size: usize,
    base_page_size: usize,
    allowed_nodes: Option<&[(u32, u32)]>,
) -> Option<u64> {
    validate_hpage_pmd_size(hpage_pmd_size, base_page_size)?;
    let huge_order = (hpage_pmd_size / base_page_size).trailing_zeros() as usize;

    let mut preferred_total = 0u64;
    let mut saw_preferred = false;
    let mut all_total = 0u64;
    let mut saw_any = false;

    for line in contents.lines() {
        let mut tokens = line.split_whitespace();
        let mut node_id = None;
        let mut saw_zone = false;
        while let Some(token) = tokens.next() {
            if token == "Node"
                && let Some(raw_node) = tokens.next()
            {
                node_id = raw_node.trim_end_matches(',').parse::<u32>().ok();
            } else if token == "zone" {
                saw_zone = true;
                break;
            }
        }
        if !saw_zone {
            continue;
        }
        if let Some(node) = node_id
            && !node_allowed(node, allowed_nodes)
        {
            continue;
        }
        let Some(zone_name) = tokens.next() else {
            continue;
        };
        let mut zone_total = 0u64;
        let mut parsed_any_order = false;
        let mut valid_line = true;
        for (order, token) in tokens.enumerate() {
            let Ok(count) = token.parse::<u64>() else {
                valid_line = false;
                break;
            };
            parsed_any_order = true;
            if order >= huge_order && count > 0 {
                let weight = u32::try_from(order - huge_order)
                    .ok()
                    .and_then(|shift| 1u64.checked_shl(shift))
                    .unwrap_or(u64::MAX);
                zone_total = zone_total.saturating_add(count.saturating_mul(weight));
            }
        }
        if !valid_line || !parsed_any_order {
            continue;
        }
        saw_any = true;
        all_total = all_total.saturating_add(zone_total);
        if matches!(zone_name, "Normal" | "Movable") {
            saw_preferred = true;
            preferred_total = preferred_total.saturating_add(zone_total);
        }
    }

    if saw_preferred {
        Some(preferred_total)
    } else if saw_any {
        Some(all_total)
    } else {
        None
    }
}

#[cfg(test)]
fn parse_buddyinfo_free_hugepages(
    contents: &str,
    hpage_pmd_size: usize,
    base_page_size: usize,
) -> Option<u64> {
    parse_buddyinfo_free_hugepages_for_nodes(contents, hpage_pmd_size, base_page_size, None)
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_vmstat_counter(contents: &str, name: &str) -> Option<u64> {
    contents.lines().find_map(|line| {
        let mut fields = line.split_whitespace();
        if fields.next()? != name {
            return None;
        }
        let value = fields.next()?.parse::<u64>().ok()?;
        fields.next().is_none().then_some(value)
    })
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn buddyinfo_required_hugepages(chunk_hugepages: u64, total_hugepages: u64) -> u64 {
    chunk_hugepages.saturating_add((total_hugepages / 16).min(32))
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn stall_thresholds(chunk_bytes: usize) -> (Duration, Duration) {
    const GIB_PER_SEC: u128 = 1u128 << 30;
    const QUARTER_GIB_PER_SEC: u128 = 256u128 << 20;
    const NS_PER_SEC: u128 = 1_000_000_000;
    let bytes = chunk_bytes as u128;
    let floor_ns = bytes.saturating_mul(NS_PER_SEC) / GIB_PER_SEC;
    let ceiling_ns = bytes.saturating_mul(NS_PER_SEC) / QUARTER_GIB_PER_SEC;
    let stall_floor =
        Duration::from_millis(15).max(Duration::from_nanos(u64::try_from(floor_ns).unwrap_or(u64::MAX)));
    let hard_ceiling = Duration::from_millis(50)
        .max(Duration::from_nanos(u64::try_from(ceiling_ns).unwrap_or(u64::MAX)));
    (stall_floor, hard_ceiling)
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn classify_chunk_elapsed(elapsed: Duration, chunk_bytes: usize) -> ChunkStallCheck {
    let (stall_floor, hard_ceiling) = stall_thresholds(chunk_bytes);
    if elapsed <= stall_floor {
        ChunkStallCheck::Healthy
    } else if elapsed > hard_ceiling {
        ChunkStallCheck::Stalled
    } else {
        ChunkStallCheck::CheckCompactStall
    }
}

#[cfg(target_os = "linux")]
fn read_hpage_pmd_size(base_page_size: usize) -> Option<usize> {
    match std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size") {
        Ok(contents) => parse_hpage_pmd_size(&contents, base_page_size),
        Err(_) => default_hpage_pmd_size(base_page_size),
    }
}

#[cfg(target_os = "linux")]
fn detect_thp_policy() -> ThpPolicy {
    let base_page_size = page_size();
    let enabled = std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/enabled")
        .map(|contents| parse_thp_enabled(&contents))
        .unwrap_or(ThpEnabled::Unknown);
    let defrag = std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/defrag")
        .map(|contents| parse_thp_defrag(&contents))
        .unwrap_or(ThpDefrag::Unknown);
    let hpage_pmd_size = read_hpage_pmd_size(base_page_size);
    let mode = select_population_mode(enabled, defrag, hpage_pmd_size);
    ThpPolicy {
        page_size: base_page_size,
        hpage_pmd_size,
        mode,
    }
}

#[cfg(target_os = "linux")]
fn read_mems_allowed_list() -> Option<Vec<(u32, u32)>> {
    let contents = std::fs::read_to_string("/proc/self/status").ok()?;
    parse_mems_allowed_list(&contents)
}

#[cfg(target_os = "linux")]
fn read_buddyinfo_free_hugepages(
    hpage_pmd_size: usize,
    base_page_size: usize,
    allowed_nodes: Option<&[(u32, u32)]>,
) -> Option<u64> {
    let contents = std::fs::read_to_string("/proc/buddyinfo").ok()?;
    parse_buddyinfo_free_hugepages_for_nodes(&contents, hpage_pmd_size, base_page_size, allowed_nodes)
}

#[cfg(target_os = "linux")]
fn read_compact_stall() -> Option<u64> {
    let contents = std::fs::read_to_string("/proc/vmstat").ok()?;
    parse_vmstat_counter(&contents, "compact_stall")
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ShmemThp {
    Always,
    WithinSize,
    Advise,
    Force,
    Never,
    Deny,
    Unknown,
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_shmem_thp(contents: &str) -> ShmemThp {
    match parse_active_sysfs_token(contents) {
        Some("always") => ShmemThp::Always,
        Some("within_size") => ShmemThp::WithinSize,
        Some("advise") => ShmemThp::Advise,
        Some("force") => ShmemThp::Force,
        Some("never") => ShmemThp::Never,
        Some("deny") => ShmemThp::Deny,
        _ => ShmemThp::Unknown,
    }
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn shmem_thp_needs_supply_check(shmem: ShmemThp, defrag: ThpDefrag) -> bool {
    !matches!(shmem, ShmemThp::Never | ShmemThp::Deny | ShmemThp::Unknown)
        && !matches!(defrag, ThpDefrag::Defer | ThpDefrag::Never)
        && !(matches!(
            shmem,
            ShmemThp::Always | ShmemThp::WithinSize | ShmemThp::Force
        ) && matches!(defrag, ThpDefrag::Madvise | ThpDefrag::DeferPlusMadvise))
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn shmem_thp_advice_decision(
    shmem: ShmemThp,
    defrag: ThpDefrag,
    required: Option<u64>,
    free: Option<u64>,
) -> crate::ThpAdvice {
    if matches!(shmem, ShmemThp::Never | ShmemThp::Deny | ShmemThp::Unknown) {
        return crate::ThpAdvice::NoHuge;
    }
    if matches!(defrag, ThpDefrag::Defer | ThpDefrag::Never) {
        return crate::ThpAdvice::Huge;
    }
    if !shmem_thp_needs_supply_check(shmem, defrag) {
        // The kernel already uses THP for these shmem policies. Do not turn an
        // opportunistic fault into a madvise-triggered direct-compaction fault.
        return crate::ThpAdvice::Default;
    }
    if required
        .zip(free)
        .is_some_and(|(required, free)| free >= required)
    {
        crate::ThpAdvice::Huge
    } else {
        crate::ThpAdvice::NoHuge
    }
}

/// Whether a shmem mapping may request transparent huge pages without risking
/// synchronous compaction under the host's current THP policy.
///
/// Under a synchronous defrag policy, require enough free PMD-sized blocks for
/// this mapping before advising it. This mirrors the anonymous `map_host`
/// policy while accounting for the separate `shmem_enabled` control.
#[cfg(target_os = "linux")]
pub fn shmem_thp_advice(bytes: usize) -> crate::ThpAdvice {
    let shmem = std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/shmem_enabled")
        .ok()
        .map(|contents| parse_shmem_thp(&contents))
        .unwrap_or(ShmemThp::Unknown);
    let defrag = std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/defrag")
        .ok()
        .map(|contents| parse_thp_defrag(&contents))
        .unwrap_or(ThpDefrag::Unknown);
    if !shmem_thp_needs_supply_check(shmem, defrag) {
        return shmem_thp_advice_decision(shmem, defrag, None, None);
    }
    let base_page_size = page_size();
    let Some(hpage_pmd_size) = read_hpage_pmd_size(base_page_size) else {
        return crate::ThpAdvice::NoHuge;
    };
    let required = (bytes as u64).div_ceil(hpage_pmd_size as u64);
    let required = buddyinfo_required_hugepages(required, required);
    let allowed_nodes = read_mems_allowed_list();
    let free =
        read_buddyinfo_free_hugepages(hpage_pmd_size, base_page_size, allowed_nodes.as_deref());
    shmem_thp_advice_decision(shmem, defrag, Some(required), free)
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn anon_thp_needs_supply_check(enabled: ThpEnabled, defrag: ThpDefrag) -> bool {
    !matches!(enabled, ThpEnabled::Never | ThpEnabled::Unknown)
        && !matches!(defrag, ThpDefrag::Defer | ThpDefrag::Never)
        && !(enabled == ThpEnabled::Always
            && matches!(defrag, ThpDefrag::Madvise | ThpDefrag::DeferPlusMadvise))
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn anon_thp_advice_decision(
    enabled: ThpEnabled,
    defrag: ThpDefrag,
    required: Option<u64>,
    free: Option<u64>,
) -> crate::ThpAdvice {
    if matches!(enabled, ThpEnabled::Never | ThpEnabled::Unknown) {
        return crate::ThpAdvice::NoHuge;
    }
    if matches!(defrag, ThpDefrag::Defer | ThpDefrag::Never) {
        return crate::ThpAdvice::Huge;
    }
    if !anon_thp_needs_supply_check(enabled, defrag) {
        // The kernel already uses THP opportunistically for `enabled=always`
        // without direct compaction unless `MADV_HUGEPAGE` is passed.
        return crate::ThpAdvice::Default;
    }
    if required
        .zip(free)
        .is_some_and(|(required, free)| free >= required)
    {
        crate::ThpAdvice::Huge
    } else {
        crate::ThpAdvice::NoHuge
    }
}

/// Whether a private anonymous mapping may request transparent huge pages
/// without risking synchronous compaction under the host's current THP policy.
///
/// Mirrors [`shmem_thp_advice`] while consulting
/// `/sys/kernel/mm/transparent_hugepage/enabled` (which governs
/// `MAP_PRIVATE | MAP_ANONYMOUS` mappings) instead of `shmem_enabled`.
#[cfg(target_os = "linux")]
pub fn anon_thp_advice(bytes: usize) -> crate::ThpAdvice {
    let enabled = std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/enabled")
        .ok()
        .map(|contents| parse_thp_enabled(&contents))
        .unwrap_or(ThpEnabled::Unknown);
    let defrag = std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/defrag")
        .ok()
        .map(|contents| parse_thp_defrag(&contents))
        .unwrap_or(ThpDefrag::Unknown);
    if !anon_thp_needs_supply_check(enabled, defrag) {
        return anon_thp_advice_decision(enabled, defrag, None, None);
    }
    let base_page_size = page_size();
    let Some(hpage_pmd_size) = read_hpage_pmd_size(base_page_size) else {
        return crate::ThpAdvice::NoHuge;
    };
    let required = (bytes as u64).div_ceil(hpage_pmd_size as u64);
    let required = buddyinfo_required_hugepages(required, required);
    let allowed_nodes = read_mems_allowed_list();
    let free =
        read_buddyinfo_free_hugepages(hpage_pmd_size, base_page_size, allowed_nodes.as_deref());
    anon_thp_advice_decision(enabled, defrag, Some(required), free)
}

#[cfg(target_os = "linux")]
fn advise_range(ptr: *mut u8, len: usize, advice: libc::c_int) {
    if len == 0 {
        return;
    }
    // SAFETY: `ptr` is page-aligned and `[ptr, ptr + len)` lies inside the caller's mapping.
    // Advisory THP hints may return `EINVAL` on kernels without `CONFIG_TRANSPARENT_HUGEPAGE`.
    unsafe {
        let _ = libc::madvise(ptr.cast::<libc::c_void>(), len, advice);
    }
}

fn populate_chunk_volatile(ptr: *mut u8, len: usize, page_size: usize) {
    let step = page_size.max(1);
    for offset in (0..len).step_by(step) {
        // SAFETY: `offset < len` and `[ptr, ptr + len)` is writable.
        unsafe {
            ptr.add(offset).write_volatile(0);
        }
    }
}

fn populate_chunk(ptr: *mut u8, len: usize, page_size: usize) -> io::Result<()> {
    if len == 0 {
        return Ok(());
    }
    #[cfg(target_os = "linux")]
    loop {
        // SAFETY: `ptr` is page-aligned and `[ptr, ptr + len)` lies inside the writable mapping.
        let rc = unsafe { libc::madvise(ptr.cast::<libc::c_void>(), len, libc::MADV_POPULATE_WRITE) };
        if rc == 0 {
            return Ok(());
        }
        let error = io::Error::last_os_error();
        match error.raw_os_error() {
            Some(libc::EINTR) => continue,
            Some(libc::EINVAL) | Some(libc::ENOSYS) => {
                populate_chunk_volatile(ptr, len, page_size);
                return Ok(());
            }
            _ => return Err(error),
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        populate_chunk_volatile(ptr, len, page_size);
        Ok(())
    }
}

fn populate_chunks(
    ptr: *mut u8,
    len: usize,
    chunk_bytes: usize,
    page_size: usize,
) -> io::Result<()> {
    let chunk_bytes = chunk_bytes.max(page_size.max(1));
    let mut offset = 0usize;
    while offset < len {
        let step = (len - offset).min(chunk_bytes);
        // SAFETY: `offset + step <= len` and `offset` stays page-aligned when `ptr` and
        // `chunk_bytes` are page-aligned.
        populate_chunk(unsafe { ptr.add(offset) }, step, page_size)?;
        offset += step;
    }
    Ok(())
}

/// Populate a Linux anonymous mapping under synchronous-compaction THP policies while
/// preserving a single merged VMA upon return.
///
/// Before issuing any sub-range `MADV_HUGEPAGE` that splits the VMA, this function
/// faults one base page on the unsplit mapping so Linux attaches a single shared
/// `anon_vma`. Every split child inherits that `anon_vma`, allowing the final
/// whole-range `madvise` to collapse all sub-VMAs back into one VMA before CUDA or
/// RDMA host registration.
#[cfg(target_os = "linux")]
fn populate_adaptive_with(
    base_ptr: *mut u8,
    bytes: usize,
    hpage_size: usize,
    page_size: usize,
    fallback_needs_nohugepage: bool,
    mut read_free_hugepages: impl FnMut() -> Option<u64>,
    mut read_compact_stall: impl FnMut() -> Option<u64>,
) -> io::Result<()> {
    let base = base_ptr as usize;
    let Some(end) = base.checked_add(bytes) else {
        return Err(io::Error::from_raw_os_error(libc::EINVAL));
    };
    let mut aligned_end = (end / hpage_size) * hpage_size;
    let Some(aligned_start) = base
        .checked_next_multiple_of(hpage_size)
        .filter(|&start| start < aligned_end)
    else {
        if fallback_needs_nohugepage {
            advise_range(base_ptr, bytes, libc::MADV_NOHUGEPAGE);
        }
        return populate_chunks(base_ptr, bytes, POPULATE_CHUNK_BYTES, page_size);
    };

    // Single exact PMD mapping: no sub-range split is needed.
    if aligned_start == base && aligned_end == end && bytes == hpage_size {
        let required = buddyinfo_required_hugepages(1, 1);
        let low_hugepages = read_free_hugepages().is_some_and(|free| free < required);
        if low_hugepages {
            if fallback_needs_nohugepage {
                advise_range(base_ptr, bytes, libc::MADV_NOHUGEPAGE);
            }
        } else {
            advise_range(base_ptr, bytes, libc::MADV_HUGEPAGE);
        }
        return populate_chunks(base_ptr, bytes, POPULATE_CHUNK_BYTES, page_size);
    }

    if fallback_needs_nohugepage {
        advise_range(base_ptr, bytes, libc::MADV_NOHUGEPAGE);
    }

    // Anchor one shared `anon_vma` on the unsplit mapping before any sub-range `madvise`.
    if aligned_start > base {
        // SAFETY: `bytes > 0` and the mapping is writable.
        unsafe {
            base_ptr.write_volatile(0);
        }
    } else if aligned_end < end {
        // SAFETY: `bytes > 0` and `bytes - 1` lies within the writable mapping.
        unsafe {
            base_ptr.add(bytes - 1).write_volatile(0);
        }
    } else {
        // Both ends are PMD-aligned and `bytes >= 2 * hpage_size`. Anchor the final
        // byte and keep the hugepage interior disjoint from that trailing base page.
        // SAFETY: `bytes > 0` and `bytes - 1` lies within the writable mapping.
        unsafe {
            base_ptr.add(bytes - 1).write_volatile(0);
        }
        aligned_end -= hpage_size;
    }

    let prefix_len = aligned_start - base;
    if prefix_len > 0 {
        populate_chunks(base_ptr, prefix_len, POPULATE_CHUNK_BYTES, page_size)?;
    }

    let total_hugepages = ((aligned_end - aligned_start) / hpage_size) as u64;
    let max_chunk = ADAPTIVE_MAX_CHUNK_BYTES.max(hpage_size);
    let mut offset = prefix_len;
    let interior_end = aligned_end - base;
    let mut chunk_bytes = hpage_size;
    let mut fell_back = false;
    let mut consecutive_compact_stalls = 0u32;

    while offset < interior_end {
        let len = (interior_end - offset).min(chunk_bytes);
        let chunk_hugepages = (len / hpage_size) as u64;
        let required = buddyinfo_required_hugepages(chunk_hugepages, total_hugepages);
        if read_free_hugepages().is_some_and(|free| free < required) {
            fell_back = true;
            break;
        }
        let stall_before = read_compact_stall();
        // SAFETY: `offset + len <= bytes` and `offset` is PMD-aligned (hence page-aligned).
        let chunk_ptr = unsafe { base_ptr.add(offset) };
        advise_range(chunk_ptr, len, libc::MADV_HUGEPAGE);
        let started = std::time::Instant::now();
        populate_chunk(chunk_ptr, len, page_size)?;
        let elapsed = started.elapsed();
        offset += len;

        match classify_chunk_elapsed(elapsed, len) {
            ChunkStallCheck::Healthy => {
                consecutive_compact_stalls = 0;
            }
            ChunkStallCheck::Stalled => {
                fell_back = true;
                break;
            }
            ChunkStallCheck::CheckCompactStall => {
                if let (Some(before), Some(after)) = (stall_before, read_compact_stall())
                    && after > before
                {
                    consecutive_compact_stalls += 1;
                    if consecutive_compact_stalls >= 2 {
                        fell_back = true;
                        break;
                    }
                } else {
                    consecutive_compact_stalls = 0;
                }
            }
        }
        chunk_bytes = chunk_bytes.saturating_mul(2).min(max_chunk);
    }

    if offset < bytes {
        // SAFETY: `offset < bytes` and `offset` is PMD-aligned (hence page-aligned).
        // When `fallback_needs_nohugepage` is true, the unsplit mapping already carries
        // `MADV_NOHUGEPAGE` and `[offset, bytes)` was never advised `MADV_HUGEPAGE`.
        let tail_ptr = unsafe { base_ptr.add(offset) };
        let tail_len = bytes - offset;
        populate_chunks(tail_ptr, tail_len, POPULATE_CHUNK_BYTES, page_size)?;
    }

    // All pages are populated writable; unify VMA flags across the whole mapping so Linux
    // merges all sub-VMAs back into one contiguous VMA.
    let final_advice = if fell_back {
        libc::MADV_NOHUGEPAGE
    } else {
        libc::MADV_HUGEPAGE
    };
    advise_range(base_ptr, bytes, final_advice);
    Ok(())
}

#[cfg(target_os = "linux")]
fn populate_linux(guard: &MappingGuard, policy: &ThpPolicy) -> io::Result<()> {
    let base_ptr = guard.ptr().cast::<u8>();
    let bytes = guard.bytes;
    let page_size = policy.page_size.max(1);
    match policy.mode {
        PopulationMode::BasePages | PopulationMode::KernelDefaultOpportunistic => {
            populate_chunks(base_ptr, bytes, POPULATE_CHUNK_BYTES, page_size)
        }
        PopulationMode::EagerHugepage => {
            advise_range(base_ptr, bytes, libc::MADV_HUGEPAGE);
            populate_chunks(base_ptr, bytes, POPULATE_CHUNK_BYTES, page_size)
        }
        PopulationMode::AdaptiveHugepage {
            fallback_needs_nohugepage,
        } => {
            let hpage_size = policy
                .hpage_pmd_size
                .expect("adaptive mode requires validated hpage_pmd_size");
            let allowed_nodes = read_mems_allowed_list();
            populate_adaptive_with(
                base_ptr,
                bytes,
                hpage_size,
                page_size,
                fallback_needs_nohugepage,
                || read_buddyinfo_free_hugepages(hpage_size, page_size, allowed_nodes.as_deref()),
                read_compact_stall,
            )
        }
    }
}

#[cfg_attr(not(test), allow(dead_code))]
fn map_host_with(
    bytes: usize,
    populate: impl FnOnce(&MappingGuard) -> io::Result<()>,
) -> io::Result<usize> {
    map_host_with_hugetlb(bytes, false, populate)
}

fn map_host_with_hugetlb(
    bytes: usize,
    use_hugetlb: bool,
    populate: impl FnOnce(&MappingGuard) -> io::Result<()>,
) -> io::Result<usize> {
    if bytes == 0 {
        return Err(io::Error::from_raw_os_error(libc::EINVAL));
    }
    let guard = MappingGuard::map_with_hugetlb(bytes, use_hugetlb)?;
    populate(&guard)?;
    Ok(guard.commit())
}

fn map_host_mode(bytes: usize, use_hugetlb: bool) -> io::Result<usize> {
    map_host_with_hugetlb(bytes, use_hugetlb, |guard| {
        #[cfg(target_os = "linux")]
        {
            if guard.hugetlb {
                // `try_map_hugetlb_2mb_raw` already pre-faulted every 2 MiB page in parallel.
                return Ok(());
            }
            let policy = detect_thp_policy();
            populate_linux(guard, &policy)
        }
        #[cfg(not(target_os = "linux"))]
        {
            populate_chunks(
                guard.ptr().cast::<u8>(),
                guard.bytes,
                POPULATE_CHUNK_BYTES,
                page_size().max(1),
            )
        }
    })
}

pub fn map_host(bytes: usize) -> io::Result<usize> {
    let use_hugetlb = host_hugetlb_enabled();
    map_host_mode(bytes, use_hugetlb)
}

/// Allocate a standard private anonymous host mapping populated under the host's THP policy
/// without attempting explicit 2 MiB `MAP_HUGETLB` backing.
pub fn map_host_standard(bytes: usize) -> io::Result<usize> {
    map_host_mode(bytes, false)
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn population_mode_allows_nonblocking_thp_prefault(mode: PopulationMode) -> bool {
    matches!(
        mode,
        PopulationMode::EagerHugepage | PopulationMode::KernelDefaultOpportunistic
    )
}

/// Reports whether Linux transparent huge page faults are non-blocking and active on this host,
/// meaning eager hugepage-strided pre-faulting can populate PMDs without triggering synchronous
/// direct reclaim or compaction stalls. Always returns `false` on non-Linux targets.
pub fn thp_prefault_is_nonblocking() -> bool {
    #[cfg(target_os = "linux")]
    {
        population_mode_allows_nonblocking_thp_prefault(detect_thp_policy().mode)
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

/// Advise Linux `MADV_HUGEPAGE` on `[address, address + bytes)` only when
/// Linux THP `defrag` is non-blocking (`defer` or `never`) and THP is not
/// disabled for this mapping kind.
///
/// For private anonymous mappings (`shared = false`), requires `enabled` in
/// `{always, madvise}` and `defrag` in `{defer, never}`. For shared
/// shmem/tmpfs mappings (`shared = true`), requires `defrag` in `{defer, never}`
/// and additionally skips when `shmem_enabled` is `[deny]` (named tmpfs mounts
/// follow their per-mount `huge=` option rather than `shmem_enabled` except for
/// the global `deny`/`force` overrides; if `shmem_enabled` is absent, only
/// `defrag` gates advice, and on non-tmpfs filesystems `shmem_enabled=deny`
/// conservatively skips advice too).
///
/// # Safety
///
/// When `address != 0` and `bytes > 0`, `[address, address + bytes)` must be a
/// page-aligned mapping accessible to the calling process.
pub unsafe fn advise_hugepage_if_nonblocking(address: usize, bytes: usize, shared: bool) {
    #[cfg(target_os = "linux")]
    {
        if address == 0 || bytes == 0 {
            return;
        }
        let defrag = std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/defrag")
            .map(|contents| parse_thp_defrag(&contents))
            .unwrap_or(ThpDefrag::Unknown);
        if !thp_defrag_nonblocking(defrag) {
            return;
        }
        let permit = if shared {
            let shmem_denied =
                std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/shmem_enabled")
                    .map(|contents| is_thp_shmem_denied(&contents))
                    .unwrap_or(false);
            should_advise_shared_hugepage_nonblocking(shmem_denied, defrag)
        } else {
            let enabled = std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/enabled")
                .map(|contents| parse_thp_enabled(&contents))
                .unwrap_or(ThpEnabled::Unknown);
            should_advise_hugepage_nonblocking(enabled, defrag)
        };
        if permit {
            advise_range(address as *mut u8, bytes, libc::MADV_HUGEPAGE);
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (address, bytes, shared);
    }
}

#[cfg(target_os = "linux")]
fn unmap_host_tracked_with(
    address: usize,
    bytes: usize,
    unmap: impl FnOnce(usize, usize) -> io::Result<()>,
) -> io::Result<()> {
    // Keep the tracking map locked across munmap and removal so a concurrent
    // mapping that reuses this address cannot insert its new tracking entry
    // before the old entry is removed. Removing it afterwards would lose the
    // new mapping's tracked HugeTLB length.
    let mut mappings = hugetlb_mappings().lock().unwrap_or_else(|e| e.into_inner());
    let actual_bytes = mappings.get(&address).copied().unwrap_or(bytes);
    unmap(address, actual_bytes)?;
    mappings.remove(&address);
    Ok(())
}

unsafe fn unmap_host_checked(address: usize, bytes: usize) -> io::Result<()> {
    #[cfg(target_os = "linux")]
    {
        unmap_host_tracked_with(address, bytes, |address, actual_bytes| {
            let rc = unsafe { libc::munmap(address as *mut _, actual_bytes) };
            if rc == 0 {
                Ok(())
            } else {
                Err(io::Error::last_os_error())
            }
        })
    }
    #[cfg(not(target_os = "linux"))]
    {
        let rc = unsafe { libc::munmap(address as *mut _, bytes) };
        if rc == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }
}

/// # Safety
///
/// `address` and `bytes` must describe a mapping made by [`map_host`],
/// [`try_map_hugetlb_2mb`], or an untracked `mmap` that nothing else references
/// any longer, such as one the driver has already unregistered.
pub unsafe fn unmap_host(address: usize, bytes: usize) {
    let _ = unsafe { unmap_host_checked(address, bytes) };
}

/// Free bytes on the filesystem holding `path`.
pub fn free_space(path: &Path) -> io::Result<u64> {
    let text = std::ffi::CString::new(path.as_os_str().as_encoded_bytes()).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "record directory path contains a NUL byte",
        )
    })?;
    let mut stats: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: Both pointers are valid for the call; statvfs fills the struct.
    if unsafe { libc::statvfs(text.as_ptr(), &mut stats) } != 0 {
        return Err(io::Error::other(format!(
            "cannot inspect the filesystem of {}: {}",
            path.display(),
            io::Error::last_os_error()
        )));
    }
    Ok(stats.f_bavail * stats.f_frsize)
}

/// Raise the process soft open-file limit (`RLIMIT_NOFILE`) toward `desired`,
/// bounded by the current hard limit. Never lowers an existing higher soft
/// limit. Returns the resulting soft limit when `getrlimit` succeeds.
pub fn raise_open_file_limit(desired: u64) -> Option<u64> {
    let mut limit: libc::rlimit = unsafe { std::mem::zeroed() };
    // SAFETY: `getrlimit` writes into the provided `rlimit` struct.
    if unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut limit) } != 0 {
        return None;
    }
    let current = limit.rlim_cur as u64;
    if current >= desired {
        return Some(current);
    }
    let max = if limit.rlim_max == libc::RLIM_INFINITY {
        desired
    } else {
        limit.rlim_max as u64
    };
    let target = desired.min(max).min(libc::rlim_t::MAX as u64);
    if target > current {
        let updated = libc::rlimit {
            rlim_cur: target as libc::rlim_t,
            rlim_max: limit.rlim_max,
        };
        // SAFETY: `setrlimit` reads the provided `rlimit` struct.
        if unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &updated) } == 0 {
            return Some(target);
        }
    }
    Some(current)
}

#[cfg(target_os = "linux")]
fn parse_cgroup_v2_path(proc_self_cgroup: &str) -> Option<&str> {
    proc_self_cgroup
        .lines()
        .find_map(|line| line.strip_prefix("0::").map(str::trim))
}

#[cfg(target_os = "linux")]
fn parse_cgroup_v1_memory_path(proc_self_cgroup: &str) -> Option<&str> {
    proc_self_cgroup.lines().find_map(|line| {
        let mut parts = line.splitn(3, ':');
        let hierarchy = parts.next()?;
        let controllers = parts.next()?;
        let path = parts.next()?;
        if hierarchy == "0" || !controllers.split(',').any(|controller| controller == "memory") {
            return None;
        }
        Some(path.trim())
    })
}

#[cfg(target_os = "linux")]
fn parse_cgroup_limit_bytes(text: &str) -> Option<u64> {
    let trimmed = text.trim();
    if trimmed.is_empty() || trimmed == "max" {
        return None;
    }
    let limit = trimmed.parse::<u64>().ok()?;
    (limit > 0).then_some(limit)
}

#[cfg(target_os = "linux")]
fn cgroup_descendant(root: &Path, relative: &str) -> Option<std::path::PathBuf> {
    let mut path = root.to_path_buf();
    for component in Path::new(relative.trim_start_matches('/')).components() {
        match component {
            std::path::Component::Normal(part) => path.push(part),
            std::path::Component::CurDir => {}
            _ => return None,
        }
    }
    Some(path)
}

#[cfg(target_os = "linux")]
fn parse_cgroup_stat_field(memory_stat: &str, key: &str) -> u64 {
    memory_stat
        .lines()
        .find_map(|line| {
            let mut fields = line.split_whitespace();
            (fields.next()? == key).then_some(())?;
            fields.next()?.parse::<u64>().ok()
        })
        .unwrap_or(0)
}

#[cfg(target_os = "linux")]
fn clamp_cgroup_entry(
    available: u64,
    total: u64,
    limit_text: &str,
    current_text: Option<&str>,
    stat_text: Option<&str>,
    inactive_file_key: &str,
) -> (u64, u64) {
    let Some(limit) = parse_cgroup_limit_bytes(limit_text) else {
        return (available.min(total), total);
    };
    let next_total = total.min(limit);
    let next_available = match current_text.and_then(|text| text.trim().parse::<u64>().ok()) {
        Some(current) => {
            let reclaimable =
                stat_text.map_or(0, |text| parse_cgroup_stat_field(text, inactive_file_key));
            let used = current.saturating_sub(reclaimable);
            available.min(limit.saturating_sub(used))
        }
        None => available,
    };
    (next_available.min(next_total), next_total)
}

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
fn clamp_cgroup_hierarchy_memory(
    mut available: u64,
    mut total: u64,
    root: &Path,
    relative: &str,
    limit_file: &str,
    current_file: &str,
    stat_file: &str,
    inactive_file_key: &str,
) -> (u64, u64) {
    let Some(mut current) = cgroup_descendant(root, relative) else {
        return (available.min(total), total);
    };
    loop {
        if let Ok(limit_text) = std::fs::read_to_string(current.join(limit_file)) {
            let current_text = std::fs::read_to_string(current.join(current_file)).ok();
            let stat_text = std::fs::read_to_string(current.join(stat_file)).ok();
            (available, total) = clamp_cgroup_entry(
                available,
                total,
                &limit_text,
                current_text.as_deref(),
                stat_text.as_deref(),
                inactive_file_key,
            );
        }
        if current == root {
            break;
        }
        let Some(parent) = current.parent() else {
            break;
        };
        if !parent.starts_with(root) {
            break;
        }
        current = parent.to_path_buf();
    }
    (available.min(total), total)
}

#[cfg(target_os = "linux")]
fn clamp_linux_cgroup_memory_at(
    available: u64,
    total: u64,
    proc_self_cgroup: &str,
    cgroup_root: &Path,
) -> (u64, u64) {
    let (mut available, mut total) = (available.min(total), total);
    if let Some(rel) = parse_cgroup_v2_path(proc_self_cgroup) {
        (available, total) = clamp_cgroup_hierarchy_memory(
            available,
            total,
            cgroup_root,
            rel,
            "memory.max",
            "memory.current",
            "memory.stat",
            "inactive_file",
        );
    }
    if let Some(rel) = parse_cgroup_v1_memory_path(proc_self_cgroup) {
        let v1_root = cgroup_root.join("memory");
        (available, total) = clamp_cgroup_hierarchy_memory(
            available,
            total,
            &v1_root,
            rel,
            "memory.limit_in_bytes",
            "memory.usage_in_bytes",
            "memory.stat",
            "total_inactive_file",
        );
    }
    (available.min(total), total)
}

/// Clamp host `(available, total)` memory bytes to active Linux cgroup v1 and v2 memory limits.
///
/// Accounts for reclaimable file cache (`inactive_file` on cgroup v2, `total_inactive_file` on
/// cgroup v1) when usage counters are readable. On non-Linux Unix systems, returns
/// `(available.min(total), total)`.
pub fn clamp_cgroup_memory(available: u64, total: u64) -> (u64, u64) {
    #[cfg(target_os = "linux")]
    {
        if let Ok(cgroup_text) = std::fs::read_to_string("/proc/self/cgroup") {
            return clamp_linux_cgroup_memory_at(
                available,
                total,
                &cgroup_text,
                Path::new("/sys/fs/cgroup"),
            );
        }
    }
    (available.min(total), total)
}

/// Total physical host memory in bytes, clamped to active Linux cgroup memory limits when smaller.
pub fn total_host_memory() -> Option<u64> {
    // SAFETY: `sysconf` is thread-safe and reads OS configuration constants.
    let pages = unsafe { libc::sysconf(libc::_SC_PHYS_PAGES) };
    let page_bytes = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if pages <= 0 || page_bytes <= 0 {
        return None;
    }
    let physical = (pages as u64).checked_mul(page_bytes as u64)?;
    Some(clamp_cgroup_memory(physical, physical).1)
}

fn cstring_entry_name(name: &str) -> io::Result<std::ffi::CString> {
    if name.is_empty() || name.contains('/') || name == "." || name == ".." {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("invalid directory entry name: {name:?}"),
        ));
    }
    std::ffi::CString::new(name).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "directory entry name contains interior NUL",
        )
    })
}

fn clear_errno() {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    unsafe {
        *libc::__errno_location() = 0;
    }
    #[cfg(any(target_os = "macos", target_os = "ios", target_os = "freebsd"))]
    unsafe {
        *libc::__error() = 0;
    }
    #[cfg(not(any(
        target_os = "linux",
        target_os = "android",
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd"
    )))]
    compile_error!("unsupported unix target for clear_errno");
}

/// `fstatat(..., AT_SYMLINK_NOFOLLOW)` relative to an open directory descriptor.
pub fn dirfd_fstatat_nofollow(dir: &File, name: &str) -> io::Result<libc::stat> {
    let c_name = cstring_entry_name(name)?;
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    let rc = unsafe {
        libc::fstatat(
            dir.as_raw_fd(),
            c_name.as_ptr(),
            &mut st,
            libc::AT_SYMLINK_NOFOLLOW,
        )
    };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(st)
}

/// Open an existing entry read-only relative to `dir` without following symlinks or blocking on FIFOs.
pub fn dirfd_open_read_nofollow_nonblock(dir: &File, name: &str) -> io::Result<File> {
    use std::os::fd::FromRawFd;
    let c_name = cstring_entry_name(name)?;
    let fd = unsafe {
        libc::openat(
            dir.as_raw_fd(),
            c_name.as_ptr(),
            libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK,
        )
    };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(unsafe { File::from_raw_fd(fd) })
}

/// Atomically create a new regular file relative to `dir` (`O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC`).
pub fn dirfd_create_new_nofollow(dir: &File, name: &str, mode: u32) -> io::Result<File> {
    use std::os::fd::FromRawFd;
    let c_name = cstring_entry_name(name)?;
    let fd = unsafe {
        libc::openat(
            dir.as_raw_fd(),
            c_name.as_ptr(),
            libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            mode as libc::c_uint,
        )
    };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(unsafe { File::from_raw_fd(fd) })
}

/// Open an existing child directory relative to `parent` (`O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC`).
pub fn dirfd_open_dir(parent: &File, name: &str) -> io::Result<File> {
    use std::os::fd::FromRawFd;
    let c_name = cstring_entry_name(name)?;
    let fd = unsafe {
        libc::openat(
            parent.as_raw_fd(),
            c_name.as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
        )
    };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(unsafe { File::from_raw_fd(fd) })
}

/// Open an existing entry relative to `dir` with `O_DIRECT | O_NOFOLLOW | O_CLOEXEC`.
#[cfg(target_os = "linux")]
pub fn dirfd_open_direct(dir: &File, name: &str, write: bool) -> io::Result<File> {
    use std::os::fd::FromRawFd;
    let c_name = cstring_entry_name(name)?;
    let access = if write { libc::O_WRONLY } else { libc::O_RDONLY };
    let fd = unsafe {
        libc::openat(
            dir.as_raw_fd(),
            c_name.as_ptr(),
            access | libc::O_DIRECT | libc::O_NOFOLLOW | libc::O_CLOEXEC,
        )
    };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(unsafe { File::from_raw_fd(fd) })
}

/// Unlink a non-directory entry relative to `dir`.
pub fn dirfd_unlink_file(dir: &File, name: &str) -> io::Result<()> {
    let c_name = cstring_entry_name(name)?;
    let rc = unsafe { libc::unlinkat(dir.as_raw_fd(), c_name.as_ptr(), 0) };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Remove an empty child directory relative to `dir` (`unlinkat(..., AT_REMOVEDIR)`).
pub fn dirfd_unlink_dir(dir: &File, name: &str) -> io::Result<()> {
    let c_name = cstring_entry_name(name)?;
    let rc = unsafe { libc::unlinkat(dir.as_raw_fd(), c_name.as_ptr(), libc::AT_REMOVEDIR) };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Create a child directory relative to `dir` (`mkdirat`).
pub fn dirfd_mkdir(dir: &File, name: &str, mode: u32) -> io::Result<()> {
    let c_name = cstring_entry_name(name)?;
    let rc = unsafe { libc::mkdirat(dir.as_raw_fd(), c_name.as_ptr(), mode as libc::mode_t) };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Create a hard link `new` to `old` within `dir` without replacing an existing target (`linkat`).
pub fn dirfd_link_no_replace(dir: &File, old: &str, new: &str) -> io::Result<()> {
    let c_old = cstring_entry_name(old)?;
    let c_new = cstring_entry_name(new)?;
    let rc = unsafe {
        libc::linkat(
            dir.as_raw_fd(),
            c_old.as_ptr(),
            dir.as_raw_fd(),
            c_new.as_ptr(),
            0,
        )
    };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Atomically rename `from` to `to` within `dir` (`renameat`).
pub fn dirfd_rename(dir: &File, from: &str, to: &str) -> io::Result<()> {
    let c_from = cstring_entry_name(from)?;
    let c_to = cstring_entry_name(to)?;
    let rc = unsafe {
        libc::renameat(
            dir.as_raw_fd(),
            c_from.as_ptr(),
            dir.as_raw_fd(),
            c_to.as_ptr(),
        )
    };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Reopen an open directory descriptor as a fresh open file description pinned to the same
/// directory inode (`openat(dir, ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC)`). Because the
/// returned `File` has its own open file description, any `flock` held on `dir` is not shared
/// with the returned descriptor.
pub fn dirfd_reopen_dir(dir: &File) -> io::Result<File> {
    use std::os::fd::FromRawFd;
    let fd = unsafe {
        libc::openat(
            dir.as_raw_fd(),
            c".".as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC,
        )
    };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(unsafe { File::from_raw_fd(fd) })
}

/// Visit `(d_ino, name)` for UTF-8 entries (excluding `.` and `..`) of an open directory
/// descriptor without allocating per-entry strings. Stops early when `visit` returns
/// `Ok(ControlFlow::Break(()))`.
pub fn dirfd_for_each_entry(
    dir: &File,
    mut visit: impl FnMut(u64, &str) -> io::Result<std::ops::ControlFlow<()>>,
) -> io::Result<()> {
    use std::{ffi::CStr, os::fd::IntoRawFd};
    let dup_fd = dirfd_reopen_dir(dir)?.into_raw_fd();
    let dirp = unsafe { libc::fdopendir(dup_fd) };
    if dirp.is_null() {
        let err = io::Error::last_os_error();
        unsafe { libc::close(dup_fd) };
        return Err(err);
    }
    struct DirClose(*mut libc::DIR);
    impl Drop for DirClose {
        fn drop(&mut self) {
            unsafe { libc::closedir(self.0) };
        }
    }
    let _close = DirClose(dirp);
    loop {
        clear_errno();
        let entry = unsafe { libc::readdir(dirp) };
        if entry.is_null() {
            let err = io::Error::last_os_error();
            if err.raw_os_error().unwrap_or(0) != 0 {
                return Err(err);
            }
            break;
        }
        let ino = unsafe { (*entry).d_ino as u64 };
        let cstr = unsafe { CStr::from_ptr((*entry).d_name.as_ptr()) };
        if let Ok(text) = cstr.to_str()
            && text != "."
            && text != ".."
            && visit(ino, text)?.is_break()
        {
            break;
        }
    }
    Ok(())
}

/// List `(d_ino, name)` for UTF-8 entries (excluding `.` and `..`) of an open directory descriptor.
pub fn dirfd_read_entries(dir: &File) -> io::Result<Vec<(u64, String)>> {
    let mut entries = Vec::new();
    dirfd_for_each_entry(dir, |ino, name| {
        entries.push((ino, name.to_owned()));
        Ok(std::ops::ControlFlow::Continue(()))
    })?;
    Ok(entries)
}

#[cfg(target_os = "linux")]
fn online_cpus() -> usize {
    let n = unsafe { libc::sysconf(libc::_SC_NPROCESSORS_ONLN) };
    if n > 0 { n as usize } else { 1 }
}

/// Decode every CPU ID present in a Linux `cpu_set_t`, scanning up to
/// `CPU_SETSIZE` so sparse masks or offlined lower CPUs above online count
/// are preserved.
#[cfg(target_os = "linux")]
pub fn decode_cpu_set(set: &libc::cpu_set_t) -> Vec<usize> {
    let max_cpus = (std::mem::size_of::<libc::cpu_set_t>() * 8).min(libc::CPU_SETSIZE as usize);
    let mut cpus = Vec::new();
    for cpu in 0..max_cpus {
        if unsafe { libc::CPU_ISSET(cpu, set) } {
            cpus.push(cpu);
        }
    }
    cpus
}

/// Process-initial allowed CPU list from `sched_getaffinity`, captured before
/// any thread narrows its affinity via [`prefer_high_capacity_cpus`], so
/// `taskset`/cgroup CPU sets (including sparse masks or offlined lower CPUs)
/// are preserved and [`unpin_current_thread`] always restores the full initial
/// mask rather than a narrowed high-capacity subset.
#[cfg(target_os = "linux")]
pub fn allowed_cpus() -> &'static [usize] {
    static ALLOWED: std::sync::OnceLock<Vec<usize>> = std::sync::OnceLock::new();
    ALLOWED.get_or_init(|| {
        let mut cpus = Vec::new();
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) == 0 {
                cpus = decode_cpu_set(&set);
            }
        }
        if cpus.is_empty() {
            let max_cpus =
                (std::mem::size_of::<libc::cpu_set_t>() * 8).min(libc::CPU_SETSIZE as usize);
            cpus.extend(0..online_cpus().min(max_cpus));
        }
        cpus
    })
}

#[cfg(target_os = "linux")]
fn read_cpu_capacities(cpus: &[usize]) -> Option<Vec<(usize, u32)>> {
    let mut allowed_with_capacity = Vec::with_capacity(cpus.len());
    for &cpu in cpus {
        let path = format!("/sys/devices/system/cpu/cpu{cpu}/cpu_capacity");
        let text = std::fs::read_to_string(&path).ok()?;
        let cap = text.trim().parse::<u32>().ok()?;
        allowed_with_capacity.push((cpu, cap));
    }
    Some(allowed_with_capacity)
}

/// Select the high-capacity CPU subset from `(cpu_id, cpu_capacity)` pairs
/// when the allowed set spans asymmetric core tiers (such as ARM big.LITTLE).
///
/// Returns `None` when the allowed set is homogeneous, contains fewer than two
/// CPUs, has invalid zero capacities, or would collapse below two CPUs.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn select_high_capacity_cpus(allowed_with_capacity: &[(usize, u32)]) -> Option<Vec<usize>> {
    if allowed_with_capacity.len() < 2 {
        return None;
    }
    let mut min_cap = u32::MAX;
    let mut max_cap = 0u32;
    for &(_, cap) in allowed_with_capacity {
        if cap == 0 {
            return None;
        }
        min_cap = min_cap.min(cap);
        max_cap = max_cap.max(cap);
    }
    // Performance cores on asymmetric SoCs can differ by a few percent across
    // clusters (for example, ACPI CPPC capacities 997..1024 vs efficiency 718..731).
    let mut selected: Vec<usize> = allowed_with_capacity
        .iter()
        .filter(|&&(_, cap)| u64::from(cap) * 10 >= u64::from(max_cap) * 9)
        .map(|&(cpu, _)| cpu)
        .collect();
    if selected.len() < 2 {
        // Avoid collapsing multiple busy threads onto a single prime core on
        // three-tier topologies: fall back to all cores above the capacity midpoint.
        let sum = u64::from(min_cap) + u64::from(max_cap);
        selected = allowed_with_capacity
            .iter()
            .filter(|&&(_, cap)| u64::from(cap) * 2 > sum)
            .map(|&(cpu, _)| cpu)
            .collect();
    }
    if selected.len() >= 2 && selected.len() < allowed_with_capacity.len() {
        Some(selected)
    } else {
        None
    }
}

/// Derive the worker pin-candidate CPU list from the process-initial `allowed`
/// set and optional sysfs `(cpu_id, cpu_capacity)` pairs.
///
/// Returns `(candidates, is_asymmetric)`:
/// - On asymmetric topologies (`select_high_capacity_cpus` returns `Some`),
///   candidates are restricted to the high-capacity performance cores so worker
///   slots never land on efficiency cores.
/// - On homogeneous hosts or single-tier cpusets, `allowed` is preserved verbatim.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn pin_candidates_for_topology(
    allowed: &[usize],
    allowed_with_capacity: Option<&[(usize, u32)]>,
) -> (Vec<usize>, bool) {
    if let Some(high_cap) = allowed_with_capacity.and_then(select_high_capacity_cpus) {
        return (high_cap, true);
    }
    (allowed.to_vec(), false)
}

/// Pick the single CPU for `slot` from `candidates`. Returns `None` when fewer
/// than 8 candidate CPUs are available or `slot >= candidates.len()`, avoiding
/// wrapping onto CPU 0 or rank execution threads on small hosts.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn select_pin_cpu(candidates: &[usize], slot: usize) -> Option<usize> {
    (candidates.len() >= 8)
        .then(|| candidates.get(slot).copied())
        .flatten()
}

#[cfg(target_os = "linux")]
fn cached_pin_candidates() -> &'static (Vec<usize>, bool) {
    static CANDIDATES: std::sync::OnceLock<(Vec<usize>, bool)> = std::sync::OnceLock::new();
    CANDIDATES.get_or_init(|| {
        let allowed = allowed_cpus();
        let capacities = read_cpu_capacities(allowed);
        pin_candidates_for_topology(allowed, capacities.as_deref())
    })
}

/// Restrict the calling thread to high-capacity CPUs within its current
/// affinity mask on asymmetric Linux systems. No-op on homogeneous CPUs,
/// restricted cpusets that already cover one tier, or non-Linux targets.
pub fn prefer_high_capacity_cpus() {
    #[cfg(target_os = "linux")]
    {
        // Capture the process-initial full affinity mask before narrowing this
        // thread so `unpin_current_thread()` never restores a narrowed subset.
        let _ = allowed_cpus();
        let mut allowed: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        if unsafe {
            libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut allowed)
        } != 0
        {
            return;
        }
        let cpus = decode_cpu_set(&allowed);
        let Some(allowed_with_capacity) = read_cpu_capacities(&cpus) else {
            return;
        };
        let Some(selected) = select_high_capacity_cpus(&allowed_with_capacity) else {
            return;
        };
        let mut next: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        for cpu in selected {
            unsafe { libc::CPU_SET(cpu, &mut next) };
        }
        let _ =
            unsafe { libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &next) };
    }
}

#[cfg(target_os = "linux")]
fn set_thread_affinity(cpus: &[usize], context: &str) {
    let max_cpus = (std::mem::size_of::<libc::cpu_set_t>() * 8).min(libc::CPU_SETSIZE as usize);
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    let mut count = 0usize;
    for &cpu in cpus {
        if cpu < max_cpus {
            unsafe { libc::CPU_SET(cpu, &mut set) };
            count += 1;
        }
    }
    if count == 0 {
        return;
    }
    if unsafe { libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) } != 0 {
        eprintln!(
            "warning: sched_setaffinity({context}) failed: {}",
            std::io::Error::last_os_error()
        );
    }
}

/// Pin the calling thread to `slot` within the host's high-capacity worker CPU
/// candidate list (or full process-initial allowed list on homogeneous hosts).
///
/// On small hosts (`< 8` candidate CPUs) or out-of-range slots, skips single-CPU
/// pinning rather than wrapping onto CPU 0 / rank headroom, while still keeping
/// threads on high-capacity cores on asymmetric Linux topologies.
pub fn pin_current_thread(slot: usize) {
    #[cfg(target_os = "linux")]
    {
        let (candidates, asymmetric) = cached_pin_candidates();
        if let Some(cpu) = select_pin_cpu(candidates, slot) {
            set_thread_affinity(&[cpu], &format!("cpu={cpu}"));
        } else if *asymmetric {
            set_thread_affinity(candidates, "high-capacity");
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = slot;
}

/// Restore the calling thread's affinity mask to the full process-initial
/// allowed CPU set (all tiers permitted by the process's initial cpuset).
pub fn unpin_current_thread() {
    #[cfg(target_os = "linux")]
    set_thread_affinity(allowed_cpus(), "unpin");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dirfd_for_each_entry_supports_early_exit() {
        let dir = std::env::temp_dir().join(format!(
            "eos-dirfd-early-exit-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        for i in 0..8 {
            std::fs::write(dir.join(format!("entry-{i}.txt")), b"x").unwrap();
        }
        let fd = File::open(&dir).unwrap();
        let mut visited = 0usize;
        dirfd_for_each_entry(&fd, |_ino, _name| {
            visited += 1;
            if visited == 2 {
                Ok(std::ops::ControlFlow::Break(()))
            } else {
                Ok(std::ops::ControlFlow::Continue(()))
            }
        })
        .unwrap();
        assert_eq!(visited, 2, "visitor must stop immediately on ControlFlow::Break");
        let all = dirfd_read_entries(&fd).unwrap();
        assert_eq!(all.len(), 8);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn select_high_capacity_cpus_splits_asymmetric_tiers() {
        let mut gb10 = Vec::new();
        for cpu in 0..5 {
            gb10.push((cpu, 718));
        }
        for cpu in 5..10 {
            gb10.push((cpu, 997));
        }
        for cpu in 10..15 {
            gb10.push((cpu, 731));
        }
        for cpu in 15..19 {
            gb10.push((cpu, 1017));
        }
        gb10.push((19, 1024));
        assert_eq!(
            select_high_capacity_cpus(&gb10),
            Some(vec![5, 6, 7, 8, 9, 15, 16, 17, 18, 19])
        );
    }

    #[test]
    fn select_high_capacity_cpus_is_noop_on_homogeneous_or_single_tier_cpuset() {
        let homogeneous: Vec<_> = (0..16).map(|cpu| (cpu, 1024)).collect();
        assert_eq!(select_high_capacity_cpus(&homogeneous), None);

        let efficiency_only: Vec<_> = (0..5)
            .map(|cpu| (cpu, 718))
            .chain((10..15).map(|cpu| (cpu, 731)))
            .collect();
        assert_eq!(select_high_capacity_cpus(&efficiency_only), None);

        let performance_only: Vec<_> = (5..10)
            .map(|cpu| (cpu, 997))
            .chain((15..19).map(|cpu| (cpu, 1017)))
            .chain(std::iter::once((19, 1024)))
            .collect();
        assert_eq!(select_high_capacity_cpus(&performance_only), None);

        assert_eq!(select_high_capacity_cpus(&[(19, 1024)]), None);
        assert_eq!(select_high_capacity_cpus(&[(0, 0), (1, 1024)]), None);
    }

    #[test]
    fn select_high_capacity_cpus_avoids_single_core_collapse_on_three_tier_soc() {
        let three_tier = vec![
            (0, 400),
            (1, 400),
            (2, 400),
            (3, 400),
            (4, 850),
            (5, 850),
            (6, 850),
            (7, 1024),
        ];
        assert_eq!(
            select_high_capacity_cpus(&three_tier),
            Some(vec![4, 5, 6, 7])
        );
    }

    #[test]
    fn pin_candidates_on_gb10_asymmetric_topology_select_high_capacity_p_cores() {
        // Synthetic DGX Spark (GB10 / SM121): E-cores 0..5 (718) and 10..15 (731),
        // P-cores 5..10 (997) and 15..19 (1017), 19 (1024).
        let allowed: Vec<usize> = (0..20).collect();
        let mut gb10 = Vec::new();
        for cpu in 0..5 {
            gb10.push((cpu, 718));
        }
        for cpu in 5..10 {
            gb10.push((cpu, 997));
        }
        for cpu in 10..15 {
            gb10.push((cpu, 731));
        }
        for cpu in 15..19 {
            gb10.push((cpu, 1017));
        }
        gb10.push((19, 1024));

        let (candidates, asymmetric) = pin_candidates_for_topology(&allowed, Some(&gb10));
        assert!(asymmetric);
        assert_eq!(candidates, vec![5, 6, 7, 8, 9, 15, 16, 17, 18, 19]);

        // On 1-GPU DGX Spark, Engram worker slots start at `1 + devices.len() == 2`.
        // Slots 2, 3, 4 must select Cortex-X925 P-cores (7, 8, 9), never E-cores (2, 3, 4).
        assert_eq!(select_pin_cpu(&candidates, 2), Some(7));
        assert_eq!(select_pin_cpu(&candidates, 3), Some(8));
        assert_eq!(select_pin_cpu(&candidates, 4), Some(9));
        assert_eq!(select_pin_cpu(&candidates, 5), Some(15));
        // Out-of-range slots never wrap onto CPU 0 or rank execution headroom.
        assert_eq!(select_pin_cpu(&candidates, 10), None);
    }

    #[test]
    fn pin_candidates_on_homogeneous_sparse_and_small_hosts_preserve_non_collision() {
        // Homogeneous workstation without sysfs cpu_capacity (x86_64 SM120):
        // preserves the allowed list verbatim.
        let homogeneous: Vec<usize> = (0..16).collect();
        let (candidates, asymmetric) = pin_candidates_for_topology(&homogeneous, None);
        assert!(!asymmetric);
        assert_eq!(candidates, homogeneous);
        assert_eq!(select_pin_cpu(&candidates, 2), Some(2));
        assert_eq!(select_pin_cpu(&candidates, 15), Some(15));
        assert_eq!(select_pin_cpu(&candidates, 16), None);

        // Sparse taskset / cgroup mask with uniform capacities:
        let sparse = vec![8, 10, 12, 14, 16, 18, 20, 22];
        let uniform_caps: Vec<_> = sparse.iter().map(|&cpu| (cpu, 1024)).collect();
        let (sparse_candidates, sparse_asym) =
            pin_candidates_for_topology(&sparse, Some(&uniform_caps));
        assert!(!sparse_asym);
        assert_eq!(sparse_candidates, sparse);
        assert_eq!(select_pin_cpu(&sparse_candidates, 2), Some(12));
        assert_eq!(select_pin_cpu(&sparse_candidates, 8), None);

        // Small hosts (< 8 candidates) skip single-CPU pinning rather than wrapping:
        let small_hom: Vec<usize> = (0..6).collect();
        assert_eq!(select_pin_cpu(&small_hom, 0), None);
        let small_asym = vec![
            (0, 700),
            (1, 700),
            (2, 700),
            (3, 700),
            (4, 1024),
            (5, 1024),
            (6, 1024),
            (7, 1024),
        ];
        let (small_p, is_asym) =
            pin_candidates_for_topology(&(0..8).collect::<Vec<_>>(), Some(&small_asym));
        assert!(is_asym);
        assert_eq!(small_p, vec![4, 5, 6, 7]);
        assert_eq!(select_pin_cpu(&small_p, 2), None);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn decode_cpu_set_preserves_sparse_ids_at_or_above_online_cpus() {
        let onln = online_cpus();
        let max_id = (std::mem::size_of::<libc::cpu_set_t>() * 8)
            .min(libc::CPU_SETSIZE as usize)
            - 1;
        let expected: Vec<usize> = [
            0,
            onln.min(max_id),
            onln.saturating_add(2).min(max_id),
            max_id,
        ]
        .into_iter()
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();

        let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        unsafe {
            libc::CPU_ZERO(&mut set);
            for &cpu in &expected {
                libc::CPU_SET(cpu, &mut set);
            }
        }
        assert_eq!(decode_cpu_set(&set), expected);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn unpin_current_thread_restores_full_process_mask_in_scoped_child() {
        let allowed = allowed_cpus();
        let (candidates, _) = cached_pin_candidates();
        if candidates.len() < 8 {
            return;
        }
        let current_cpus = || {
            let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
            let rc = unsafe {
                libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set)
            };
            assert_eq!(rc, 0);
            decode_cpu_set(&set)
        };
        std::thread::scope(|outer| {
            outer.spawn(|| {
                prefer_high_capacity_cpus();
                pin_current_thread(0);
                let pinned = current_cpus();
                assert_eq!(pinned, vec![candidates[0]]);
                std::thread::scope(|inner| {
                    let inherited = inner.spawn(|| current_cpus()).join().unwrap();
                    assert_eq!(inherited, vec![candidates[0]]);
                    let unpinned = inner
                        .spawn(|| {
                            unpin_current_thread();
                            current_cpus()
                        })
                        .join()
                        .unwrap();
                    assert_eq!(unpinned.as_slice(), allowed);
                });
                unpin_current_thread();
            });
        });
    }

    #[test]
    fn raise_open_file_limit_never_lowers_and_respects_hard_limit() {
        let mut before: libc::rlimit = unsafe { std::mem::zeroed() };
        assert_eq!(unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut before) }, 0);
        let cur = before.rlim_cur as u64;
        assert_eq!(raise_open_file_limit(0), Some(cur));
        assert_eq!(raise_open_file_limit(cur), Some(cur));

        let desired = cur.saturating_add(16);
        let expected_max = if before.rlim_max == libc::RLIM_INFINITY {
            desired
        } else {
            before.rlim_max as u64
        };
        let raised = raise_open_file_limit(desired).expect("getrlimit succeeded");
        assert!(raised >= cur && raised <= desired.min(expected_max));
        // Restore the prior soft limit so other tests in the process see the original value.
        let _ = unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &before) };
    }

    #[derive(Debug, PartialEq, Eq)]
    struct SmapsVma {
        start: usize,
        end: usize,
        vm_flags: Option<Vec<String>>,
    }

    fn parse_smaps_header(line: &str) -> Option<(usize, usize)> {
        let range = line.split_whitespace().next()?;
        let (start, end) = range.split_once('-')?;
        let start = usize::from_str_radix(start, 16).ok()?;
        let end = usize::from_str_radix(end, 16).ok()?;
        (start < end).then_some((start, end))
    }

    fn parse_smaps_intersecting_vmas(smaps: &str, start: usize, end: usize) -> Vec<SmapsVma> {
        let mut intersecting = Vec::new();
        let mut current: Option<SmapsVma> = None;
        for line in smaps.lines() {
            if let Some((vma_start, vma_end)) = parse_smaps_header(line) {
                if let Some(vma) = current.take()
                    && vma.start < end
                    && vma.end > start
                {
                    intersecting.push(vma);
                }
                current = Some(SmapsVma {
                    start: vma_start,
                    end: vma_end,
                    vm_flags: None,
                });
            } else if let Some(rest) = line.strip_prefix("VmFlags:")
                && let Some(vma) = current.as_mut()
            {
                vma.vm_flags = Some(rest.split_whitespace().map(str::to_owned).collect());
            }
        }
        if let Some(vma) = current
            && vma.start < end
            && vma.end > start
        {
            intersecting.push(vma);
        }
        intersecting
    }

    #[test]
    fn map_host_rejects_zero_bytes_with_einval() {
        let error = map_host(0).unwrap_err();
        assert_eq!(error.raw_os_error(), Some(libc::EINVAL));
    }

    #[test]
    fn mapping_guard_unmaps_on_population_error() {
        let mut seen_ptr = 0usize;
        let error = map_host_with(page_size().max(4096), |guard| {
            seen_ptr = guard.ptr() as usize;
            Err(io::Error::from_raw_os_error(libc::ENOMEM))
        })
        .unwrap_err();
        assert_ne!(seen_ptr, 0);
        assert_eq!(error.raw_os_error(), Some(libc::ENOMEM));
    }

    #[test]
    fn thp_sysfs_parsers_extract_active_tokens_and_pmd_sizes() {
        assert_eq!(
            parse_thp_enabled("[always] madvise never\n"),
            ThpEnabled::Always
        );
        assert_eq!(
            parse_thp_enabled("always [madvise] never\n"),
            ThpEnabled::Madvise
        );
        assert_eq!(
            parse_thp_enabled("always madvise [never]\n"),
            ThpEnabled::Never
        );
        assert_eq!(parse_thp_enabled("always madvise never\n"), ThpEnabled::Unknown);
        assert_eq!(parse_thp_enabled("[future]\n"), ThpEnabled::Unknown);

        assert_eq!(
            parse_thp_defrag("[always] defer defer+madvise madvise never\n"),
            ThpDefrag::Always
        );
        assert_eq!(
            parse_thp_defrag("always [defer] defer+madvise madvise never\n"),
            ThpDefrag::Defer
        );
        assert_eq!(
            parse_thp_defrag("always defer [defer+madvise] madvise never\n"),
            ThpDefrag::DeferPlusMadvise
        );
        assert_eq!(
            parse_thp_defrag("always defer defer+madvise [madvise] never\n"),
            ThpDefrag::Madvise
        );
        assert_eq!(
            parse_thp_defrag("always defer defer+madvise madvise [never]\n"),
            ThpDefrag::Never
        );
        assert_eq!(parse_thp_defrag("unexpected"), ThpDefrag::Unknown);

        assert_eq!(
            parse_shmem_thp("[always] within_size advise force never deny\n"),
            ShmemThp::Always
        );
        assert_eq!(
            parse_shmem_thp("always [within_size] advise force never deny\n"),
            ShmemThp::WithinSize
        );
        assert_eq!(
            parse_shmem_thp("always within_size [advise] force never deny\n"),
            ShmemThp::Advise
        );
        assert_eq!(
            parse_shmem_thp("always within_size advise [force] never deny\n"),
            ShmemThp::Force
        );
        assert_eq!(
            parse_shmem_thp("always within_size advise force [never] deny\n"),
            ShmemThp::Never
        );
        assert_eq!(
            parse_shmem_thp("always within_size advise force never [deny]\n"),
            ShmemThp::Deny
        );
        assert_eq!(
            parse_shmem_thp("always within_size advise force never deny\n"),
            ShmemThp::Unknown
        );

        assert_eq!(default_hpage_pmd_size(4096), Some(2 << 20));
        assert_eq!(default_hpage_pmd_size(16384), Some(32 << 20));
        assert_eq!(default_hpage_pmd_size(65536), Some(512 << 20));
        assert_eq!(default_hpage_pmd_size(0), None);
        assert_eq!(default_hpage_pmd_size(3000), None);

        assert_eq!(parse_hpage_pmd_size("2097152\n", 4096), Some(2 << 20));
        assert_eq!(parse_hpage_pmd_size("33554432\n", 16384), Some(32 << 20));
        assert_eq!(parse_hpage_pmd_size("536870912\n", 65536), Some(512 << 20));
        assert_eq!(parse_hpage_pmd_size("4096\n", 4096), None);
        assert_eq!(parse_hpage_pmd_size("3145728\n", 4096), None);
        assert_eq!(parse_hpage_pmd_size("0\n", 4096), None);
        assert_eq!(parse_hpage_pmd_size("invalid\n", 4096), None);
        assert_eq!(parse_hpage_pmd_size("2097152\n", 3000), None);
    }

    #[test]
    fn population_mode_decision_table_covers_all_policy_combinations() {
        let pmd = Some(2 << 20);
        for enabled in [
            ThpEnabled::Always,
            ThpEnabled::Madvise,
            ThpEnabled::Never,
            ThpEnabled::Unknown,
        ] {
            for defrag in [
                ThpDefrag::Always,
                ThpDefrag::Defer,
                ThpDefrag::DeferPlusMadvise,
                ThpDefrag::Madvise,
                ThpDefrag::Never,
                ThpDefrag::Unknown,
            ] {
                assert_eq!(
                    select_population_mode(enabled, defrag, None),
                    PopulationMode::BasePages
                );
                let expected = match (enabled, defrag) {
                    (ThpEnabled::Never, _) => PopulationMode::BasePages,
                    (_, ThpDefrag::Defer | ThpDefrag::Never) => PopulationMode::EagerHugepage,
                    (ThpEnabled::Always, ThpDefrag::Madvise | ThpDefrag::DeferPlusMadvise) => {
                        PopulationMode::KernelDefaultOpportunistic
                    }
                    (ThpEnabled::Madvise, ThpDefrag::Madvise | ThpDefrag::DeferPlusMadvise) => {
                        PopulationMode::AdaptiveHugepage {
                            fallback_needs_nohugepage: false,
                        }
                    }
                    _ => PopulationMode::AdaptiveHugepage {
                        fallback_needs_nohugepage: true,
                    },
                };
                assert_eq!(
                    select_population_mode(enabled, defrag, pmd),
                    expected,
                    "enabled={enabled:?}, defrag={defrag:?}"
                );
            }
        }
    }

    #[test]
    fn anon_thp_advice_decision_table_covers_all_policy_combinations() {
        let supply_cases = [
            (None, Some(2u64), false),
            (Some(2), None, false),
            (Some(2), Some(1), false),
            (Some(2), Some(2), true),
        ];
        for enabled in [
            ThpEnabled::Always,
            ThpEnabled::Madvise,
            ThpEnabled::Never,
            ThpEnabled::Unknown,
        ] {
            for defrag in [
                ThpDefrag::Always,
                ThpDefrag::Defer,
                ThpDefrag::DeferPlusMadvise,
                ThpDefrag::Madvise,
                ThpDefrag::Never,
                ThpDefrag::Unknown,
            ] {
                let usable = !matches!(enabled, ThpEnabled::Never | ThpEnabled::Unknown);
                let kernel_default = enabled == ThpEnabled::Always
                    && matches!(defrag, ThpDefrag::Madvise | ThpDefrag::DeferPlusMadvise);
                for (required, free, supply_ok) in supply_cases {
                    let expected = if !usable {
                        crate::ThpAdvice::NoHuge
                    } else if matches!(defrag, ThpDefrag::Defer | ThpDefrag::Never) {
                        crate::ThpAdvice::Huge
                    } else if kernel_default {
                        crate::ThpAdvice::Default
                    } else if supply_ok {
                        crate::ThpAdvice::Huge
                    } else {
                        crate::ThpAdvice::NoHuge
                    };
                    assert_eq!(
                        anon_thp_advice_decision(enabled, defrag, required, free),
                        expected,
                        "enabled={enabled:?}, defrag={defrag:?}, required={required:?}, free={free:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn shmem_thp_advice_decision_table_covers_all_policy_combinations() {
        let supply_cases = [
            (None, Some(2u64), false),
            (Some(2), None, false),
            (Some(2), Some(1), false),
            (Some(2), Some(2), true),
        ];
        for shmem in [
            ShmemThp::Always,
            ShmemThp::WithinSize,
            ShmemThp::Advise,
            ShmemThp::Force,
            ShmemThp::Never,
            ShmemThp::Deny,
            ShmemThp::Unknown,
        ] {
            for defrag in [
                ThpDefrag::Always,
                ThpDefrag::Defer,
                ThpDefrag::DeferPlusMadvise,
                ThpDefrag::Madvise,
                ThpDefrag::Never,
                ThpDefrag::Unknown,
            ] {
                let usable = !matches!(shmem, ShmemThp::Never | ShmemThp::Deny | ShmemThp::Unknown);
                let kernel_default = matches!(
                    shmem,
                    ShmemThp::Always | ShmemThp::WithinSize | ShmemThp::Force
                ) && matches!(defrag, ThpDefrag::Madvise | ThpDefrag::DeferPlusMadvise);
                for (required, free, supply_ok) in supply_cases {
                    let expected = if !usable {
                        crate::ThpAdvice::NoHuge
                    } else if matches!(defrag, ThpDefrag::Defer | ThpDefrag::Never) {
                        crate::ThpAdvice::Huge
                    } else if kernel_default {
                        crate::ThpAdvice::Default
                    } else if supply_ok {
                        crate::ThpAdvice::Huge
                    } else {
                        crate::ThpAdvice::NoHuge
                    };
                    assert_eq!(
                        shmem_thp_advice_decision(shmem, defrag, required, free),
                        expected,
                        "shmem={shmem:?}, defrag={defrag:?}, required={required:?}, free={free:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn buddyinfo_parser_weights_higher_orders_handles_zones_and_saturates_overflow() {
        let two_numa = "\
Node 0, zone      DMA      1      0      0      0      0      0      0      0      0      5      3
Node 0, zone    DMA32    100     50     20     10      5      2      1      1      1      9      4
Node 0, zone   Normal   1000    500    200    100     50     20     10      5      2      3      4
Node 1, zone   Normal    800    400    150     80     40     15      8      4      1      0      2
Node 1, zone  Movable      0      0      0      0      0      0      0      0      0      1      1
";
        // For 4 KiB base pages and 2 MiB PMD (order 9):
        // Node 0 Normal: 3*1 + 4*2 = 11; Node 1 Normal: 0*1 + 2*2 = 4; Node 1 Movable: 1*1 + 1*2 = 3.
        // DMA and DMA32 are excluded when Normal/Movable exist.
        assert_eq!(
            parse_buddyinfo_free_hugepages(two_numa, 2 << 20, 4096),
            Some(18)
        );

        // NUMA mems_allowed filtering restricts summing to allowed nodes only.
        let node0_only = parse_mems_allowed_list("Name:\ttest\nMems_allowed_list:\t0\n").unwrap();
        assert_eq!(node0_only, vec![(0, 0)]);
        assert_eq!(
            parse_buddyinfo_free_hugepages_for_nodes(two_numa, 2 << 20, 4096, Some(&node0_only)),
            Some(11)
        );
        let node1_only = parse_mems_allowed_list("Mems_allowed_list:\t1\n").unwrap();
        assert_eq!(
            parse_buddyinfo_free_hugepages_for_nodes(two_numa, 2 << 20, 4096, Some(&node1_only)),
            Some(7)
        );
        assert_eq!(
            parse_mems_allowed_list("Mems_allowed_list:\t0-1,3\n"),
            Some(vec![(0, 1), (3, 3)])
        );
        assert_eq!(parse_mems_allowed_list("Mems_allowed_list:\t2-1\n"), None);
        assert_eq!(parse_mems_allowed_list("Name:\tno_field\n"), None);

        // Small ARM64 SoC without Normal or Movable zones falls back to all zones.
        let dma_only = "Node 0, zone    DMA32   10 9 8 7 6 5 4 3 2 1 2 3\n";
        // Order 9: 1*1, order 10: 2*2, order 11: 3*4 => 1 + 4 + 12 = 17.
        assert_eq!(
            parse_buddyinfo_free_hugepages(dma_only, 2 << 20, 4096),
            Some(17)
        );

        // 16 KiB base pages, 32 MiB PMD => order 11.
        assert_eq!(
            parse_buddyinfo_free_hugepages(dma_only, 32 << 20, 16384),
            Some(3)
        );

        // 64 KiB base pages, 512 MiB PMD => order 13.
        let arm64_64k = "Node 0, zone   Normal   0 0 0 0 0 0 0 0 0 0 0 0 0 5 2\n";
        assert_eq!(
            parse_buddyinfo_free_hugepages(arm64_64k, 512 << 20, 65536),
            Some(5 + 2 * 2)
        );

        // Overflow saturation on high orders and huge counts.
        let mut high_orders = String::from("Node 0, zone Normal");
        for _ in 0..80 {
            high_orders.push_str(" 0");
        }
        high_orders.push_str(" 2\n");
        assert_eq!(
            parse_buddyinfo_free_hugepages(&high_orders, 2 << 20, 4096),
            Some(u64::MAX)
        );

        // Unparseable / empty content or invalid sizes return None.
        assert_eq!(parse_buddyinfo_free_hugepages("", 2 << 20, 4096), None);
        assert_eq!(
            parse_buddyinfo_free_hugepages("not buddyinfo\n", 2 << 20, 4096),
            None
        );
        assert_eq!(parse_buddyinfo_free_hugepages(two_numa, 4096, 4096), None);
        assert_eq!(parse_buddyinfo_free_hugepages(two_numa, 3 << 20, 4096), None);
    }

    #[test]
    fn vmstat_parser_extracts_compact_stall_and_rejects_malformed_lines() {
        let vmstat = "\
nr_free_pages 123456
compact_stall 42
compact_fail 7
";
        assert_eq!(parse_vmstat_counter(vmstat, "compact_stall"), Some(42));
        assert_eq!(parse_vmstat_counter(vmstat, "compact_fail"), Some(7));
        assert_eq!(parse_vmstat_counter(vmstat, "missing"), None);
        assert_eq!(
            parse_vmstat_counter("compact_stall 42 extra\n", "compact_stall"),
            None
        );
        assert_eq!(
            parse_vmstat_counter("compact_stall nope\n", "compact_stall"),
            None
        );
    }

    #[test]
    fn buddyinfo_reserve_and_stall_thresholds_match_bounds() {
        assert_eq!(buddyinfo_required_hugepages(1, 1), 1);
        assert_eq!(buddyinfo_required_hugepages(1, 16), 2);
        assert_eq!(buddyinfo_required_hugepages(8, 512), 40);
        assert_eq!(buddyinfo_required_hugepages(8, 60_000), 40);

        let (floor_2m, ceil_2m) = stall_thresholds(2 << 20);
        assert_eq!(floor_2m, Duration::from_millis(15));
        assert_eq!(ceil_2m, Duration::from_millis(50));

        let (floor_16m, ceil_16m) = stall_thresholds(16 << 20);
        assert_eq!(floor_16m, Duration::from_micros(15_625));
        assert_eq!(ceil_16m, Duration::from_micros(62_500));

        let (floor_512m, ceil_512m) = stall_thresholds(512 << 20);
        assert_eq!(floor_512m, Duration::from_millis(500));
        assert_eq!(ceil_512m, Duration::from_millis(2_000));

        assert_eq!(
            classify_chunk_elapsed(floor_16m, 16 << 20),
            ChunkStallCheck::Healthy
        );
        assert_eq!(
            classify_chunk_elapsed(floor_16m + Duration::from_nanos(1), 16 << 20),
            ChunkStallCheck::CheckCompactStall
        );
        assert_eq!(
            classify_chunk_elapsed(ceil_16m, 16 << 20),
            ChunkStallCheck::CheckCompactStall
        );
        assert_eq!(
            classify_chunk_elapsed(ceil_16m + Duration::from_nanos(1), 16 << 20),
            ChunkStallCheck::Stalled
        );
    }

    #[test]
    fn parse_smaps_handles_merged_and_split_vmas() {
        let sample = "\
7f0000000000-7f0000600000 rw-p 00000000 00:00 0
Size:               6144 kB
VmFlags: rd wr mr mw me ac nh sd
7f0000600000-7f0000800000 rw-p 00000000 00:00 0
Size:               2048 kB
VmFlags: rd wr mr mw me ac hg sd
";
        // Lower-address merged VMA covers [0x7f0000200000, 0x7f0000600000).
        let merged = parse_smaps_intersecting_vmas(sample, 0x7f00_0020_0000, 0x7f00_0060_0000);
        assert_eq!(merged.len(), 1);
        assert!(merged[0].start <= 0x7f00_0020_0000 && merged[0].end >= 0x7f00_0060_0000);
        assert!(
            merged[0]
                .vm_flags
                .as_ref()
                .unwrap()
                .iter()
                .any(|flag| flag == "nh")
        );

        // A range spanning both entries reports two intersecting VMAs.
        let split = parse_smaps_intersecting_vmas(sample, 0x7f00_0040_0000, 0x7f00_0080_0000);
        assert_eq!(split.len(), 2);
    }

    #[test]
    fn map_host_advises_hugepages_and_prefaults_zeroed_pages() {
        let bytes = 4 << 20;
        let address = map_host(bytes).unwrap();
        let slice = unsafe { std::slice::from_raw_parts(address as *const u8, bytes) };
        assert!(slice.iter().all(|&b| b == 0));
        #[cfg(target_os = "linux")]
        if let Ok(smaps) = std::fs::read_to_string("/proc/self/smaps") {
            let vmas = parse_smaps_intersecting_vmas(&smaps, address, address + bytes);
            assert_eq!(
                vmas.len(),
                1,
                "expected a single VMA covering [{address:#x}, {:#x}), got: {vmas:?}",
                address + bytes
            );
            let vma = &vmas[0];
            assert!(
                vma.start <= address && vma.end >= address + bytes,
                "VMA [{:#x}, {:#x}) does not cover [{address:#x}, {:#x})",
                vma.start,
                vma.end,
                address + bytes
            );
            let thp_present =
                std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/enabled").is_ok();
            if thp_present && let Some(flags) = &vma.vm_flags {
                let policy = detect_thp_policy();
                match policy.mode {
                    PopulationMode::EagerHugepage => {
                        assert!(
                            flags.iter().any(|flag| flag == "hg"),
                            "expected MADV_HUGEPAGE (hg) in VmFlags, got: {flags:?}"
                        );
                    }
                    PopulationMode::AdaptiveHugepage {
                        fallback_needs_nohugepage,
                    } => {
                        let hpage_size = policy.hpage_pmd_size.unwrap();
                        let end = address + bytes;
                        let aligned_start = address.checked_next_multiple_of(hpage_size);
                        let aligned_end = (end / hpage_size) * hpage_size;
                        if aligned_start.is_none_or(|start| start >= aligned_end) {
                            if fallback_needs_nohugepage {
                                assert!(
                                    flags.iter().any(|flag| flag == "nh"),
                                    "expected MADV_NOHUGEPAGE (nh) in VmFlags, got: {flags:?}"
                                );
                            }
                        } else if !(aligned_start == Some(address)
                            && aligned_end == end
                            && bytes == hpage_size
                            && !fallback_needs_nohugepage)
                        {
                            assert!(
                                flags.iter().any(|flag| flag == "hg" || flag == "nh"),
                                "expected hg or nh in VmFlags for adaptive mode, got: {flags:?}"
                            );
                        }
                    }
                    PopulationMode::BasePages | PopulationMode::KernelDefaultOpportunistic => {}
                }
            }
        }
        unsafe { unmap_host(address, bytes) };
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn adaptive_mid_mapping_fallback_merges_into_single_vma() {
        let base_page = page_size().max(4096);
        // Bound the test stride to 2 MiB so 64 KiB ARM64 kernels do not allocate > 1 GiB.
        let stride = read_hpage_pmd_size(base_page)
            .unwrap_or(2 << 20)
            .min(2 << 20)
            .max(base_page * 2);
        let bytes = 4 * stride;
        let thp_present =
            std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/enabled").is_ok();

        for fallback_needs_nohugepage in [false, true] {
            let mut buddy_checks = 0usize;
            let address = map_host_with(bytes, |guard| {
                populate_adaptive_with(
                    guard.ptr().cast::<u8>(),
                    guard.bytes,
                    stride,
                    base_page,
                    fallback_needs_nohugepage,
                    || {
                        buddy_checks += 1;
                        if buddy_checks == 1 {
                            Some(u64::MAX)
                        } else {
                            Some(0)
                        }
                    },
                    || Some(0),
                )
            })
            .unwrap();
            assert!(
                buddy_checks >= 2,
                "expected at least one hugepage chunk followed by fallback, got {buddy_checks} checks"
            );
            let slice = unsafe { std::slice::from_raw_parts(address as *const u8, bytes) };
            assert!(slice.iter().all(|&b| b == 0));

            if let Ok(smaps) = std::fs::read_to_string("/proc/self/smaps") {
                let vmas = parse_smaps_intersecting_vmas(&smaps, address, address + bytes);
                assert_eq!(
                    vmas.len(),
                    1,
                    "expected single merged VMA after fallback (fallback_needs_nohugepage={fallback_needs_nohugepage}), got: {vmas:?}"
                );
                let vma = &vmas[0];
                assert!(vma.start <= address && vma.end >= address + bytes);
                if thp_present && let Some(flags) = &vma.vm_flags {
                    assert!(
                        flags.iter().any(|flag| flag == "nh"),
                        "expected MADV_NOHUGEPAGE (nh) after mid-mapping fallback, got: {flags:?}"
                    );
                }
            }
            unsafe { unmap_host(address, bytes) };
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn populate_linux_applies_eager_and_base_page_policies() {
        let base_page = page_size().max(4096);
        let bytes = 4 << 20;
        let thp_present =
            std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/enabled").is_ok();

        let eager_policy = ThpPolicy {
            page_size: base_page,
            hpage_pmd_size: Some(2 << 20),
            mode: PopulationMode::EagerHugepage,
        };
        let eager_addr =
            map_host_with(bytes, |guard| populate_linux(guard, &eager_policy)).unwrap();
        if let Ok(smaps) = std::fs::read_to_string("/proc/self/smaps") {
            let vmas = parse_smaps_intersecting_vmas(&smaps, eager_addr, eager_addr + bytes);
            assert_eq!(vmas.len(), 1);
            if thp_present && let Some(flags) = &vmas[0].vm_flags {
                assert!(
                    flags.iter().any(|f| f == "hg"),
                    "expected hg for EagerHugepage, got: {flags:?}"
                );
            }
        }
        unsafe { unmap_host(eager_addr, bytes) };

        let base_policy = ThpPolicy {
            page_size: base_page,
            hpage_pmd_size: None,
            mode: PopulationMode::BasePages,
        };
        let base_addr = map_host_with(bytes, |guard| populate_linux(guard, &base_policy)).unwrap();
        if let Ok(smaps) = std::fs::read_to_string("/proc/self/smaps") {
            let vmas = parse_smaps_intersecting_vmas(&smaps, base_addr, base_addr + bytes);
            assert_eq!(vmas.len(), 1);
            if thp_present && let Some(flags) = &vmas[0].vm_flags {
                assert!(
                    !flags.iter().any(|f| f == "hg" || f == "nh"),
                    "expected neither hg nor nh for BasePages, got: {flags:?}"
                );
            }
        }
        unsafe { unmap_host(base_addr, bytes) };
    }

    #[test]
    fn is_thp_shmem_denied_recognizes_deny_and_other_tokens() {
        assert!(is_thp_shmem_denied(
            "always within_size advise never [deny] force\n"
        ));
        assert!(!is_thp_shmem_denied(
            "[always] within_size advise never deny force\n"
        ));
        assert!(!is_thp_shmem_denied(
            "always [within_size] advise never deny force\n"
        ));
        assert!(!is_thp_shmem_denied(
            "always within_size [advise] never deny force\n"
        ));
        assert!(!is_thp_shmem_denied(
            "always within_size advise [never] deny force\n"
        ));
        assert!(!is_thp_shmem_denied(
            "always within_size advise never deny [force]\n"
        ));
        assert!(!is_thp_shmem_denied(
            "always within_size advise never deny force\n"
        ));
        assert!(!is_thp_shmem_denied("[unexpected]\n"));
    }

    #[test]
    fn nonblocking_hugepage_advice_policy_matrix() {
        let anon_cases = [
            (ThpEnabled::Always, ThpDefrag::Always, false),
            (ThpEnabled::Always, ThpDefrag::Defer, true),
            (ThpEnabled::Always, ThpDefrag::DeferPlusMadvise, false),
            (ThpEnabled::Always, ThpDefrag::Madvise, false),
            (ThpEnabled::Always, ThpDefrag::Never, true),
            (ThpEnabled::Always, ThpDefrag::Unknown, false),
            (ThpEnabled::Madvise, ThpDefrag::Always, false),
            (ThpEnabled::Madvise, ThpDefrag::Defer, true),
            (ThpEnabled::Madvise, ThpDefrag::DeferPlusMadvise, false),
            (ThpEnabled::Madvise, ThpDefrag::Madvise, false),
            (ThpEnabled::Madvise, ThpDefrag::Never, true),
            (ThpEnabled::Madvise, ThpDefrag::Unknown, false),
            (ThpEnabled::Never, ThpDefrag::Always, false),
            (ThpEnabled::Never, ThpDefrag::Defer, false),
            (ThpEnabled::Never, ThpDefrag::DeferPlusMadvise, false),
            (ThpEnabled::Never, ThpDefrag::Madvise, false),
            (ThpEnabled::Never, ThpDefrag::Never, false),
            (ThpEnabled::Never, ThpDefrag::Unknown, false),
            (ThpEnabled::Unknown, ThpDefrag::Always, false),
            (ThpEnabled::Unknown, ThpDefrag::Defer, false),
            (ThpEnabled::Unknown, ThpDefrag::DeferPlusMadvise, false),
            (ThpEnabled::Unknown, ThpDefrag::Madvise, false),
            (ThpEnabled::Unknown, ThpDefrag::Never, false),
            (ThpEnabled::Unknown, ThpDefrag::Unknown, false),
        ];
        for (enabled, defrag, expected) in anon_cases {
            assert_eq!(
                should_advise_hugepage_nonblocking(enabled, defrag),
                expected,
                "enabled={enabled:?}, defrag={defrag:?}"
            );
        }

        let shared_cases = [
            (false, ThpDefrag::Always, false),
            (false, ThpDefrag::Defer, true),
            (false, ThpDefrag::DeferPlusMadvise, false),
            (false, ThpDefrag::Madvise, false),
            (false, ThpDefrag::Never, true),
            (false, ThpDefrag::Unknown, false),
            (true, ThpDefrag::Always, false),
            (true, ThpDefrag::Defer, false),
            (true, ThpDefrag::DeferPlusMadvise, false),
            (true, ThpDefrag::Madvise, false),
            (true, ThpDefrag::Never, false),
            (true, ThpDefrag::Unknown, false),
        ];
        for (shmem_denied, defrag, expected) in shared_cases {
            assert_eq!(
                should_advise_shared_hugepage_nonblocking(shmem_denied, defrag),
                expected,
                "shmem_denied={shmem_denied}, defrag={defrag:?}"
            );
        }
    }

    #[test]
    fn thp_prefault_is_nonblocking_only_for_nonblocking_hugepage_modes() {
        assert!(population_mode_allows_nonblocking_thp_prefault(
            PopulationMode::EagerHugepage
        ));
        assert!(population_mode_allows_nonblocking_thp_prefault(
            PopulationMode::KernelDefaultOpportunistic
        ));
        assert!(!population_mode_allows_nonblocking_thp_prefault(
            PopulationMode::BasePages
        ));
        assert!(!population_mode_allows_nonblocking_thp_prefault(
            PopulationMode::AdaptiveHugepage {
                fallback_needs_nohugepage: false,
            }
        ));
        assert!(!population_mode_allows_nonblocking_thp_prefault(
            PopulationMode::AdaptiveHugepage {
                fallback_needs_nohugepage: true,
            }
        ));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn advise_hugepage_if_nonblocking_matches_host_thp_policy() {
        unsafe {
            advise_hugepage_if_nonblocking(0, 4096, false);
            advise_hugepage_if_nonblocking(4096, 0, true);
        }

        let bytes = 2 << 20;
        let defrag = std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/defrag")
            .map(|contents| parse_thp_defrag(&contents))
            .unwrap_or(ThpDefrag::Unknown);
        let anon_enabled = std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/enabled")
            .map(|contents| parse_thp_enabled(&contents))
            .unwrap_or(ThpEnabled::Unknown);
        let expected_anon = should_advise_hugepage_nonblocking(anon_enabled, defrag);

        let thp_present =
            std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/enabled").is_ok();
        let anon = MappingGuard::map(bytes).unwrap();
        let addr = anon.ptr() as usize;
        unsafe { advise_hugepage_if_nonblocking(addr, bytes, false) };
        if let Ok(smaps) = std::fs::read_to_string("/proc/self/smaps") {
            let vmas = parse_smaps_intersecting_vmas(&smaps, addr, addr + bytes);
            assert_eq!(vmas.len(), 1);
            if let Some(flags) = &vmas[0].vm_flags {
                if !expected_anon {
                    assert!(
                        !flags.iter().any(|f| f == "hg"),
                        "unexpected hg flag under synchronous or disabled THP: {flags:?}"
                    );
                } else if thp_present {
                    assert!(
                        flags.iter().any(|f| f == "hg"),
                        "expected hg flag when nonblocking advice is permitted: {flags:?}"
                    );
                }
            }
        }
        drop(anon);

        // Directly verify that `advise_range(..., MADV_HUGEPAGE)` sets `hg` on a fresh mapping
        // regardless of the host kernel THP defrag policy.
        let direct_anon = MappingGuard::map(bytes).unwrap();
        let direct_addr = direct_anon.ptr() as usize;
        if thp_present {
            advise_range(direct_addr as *mut u8, bytes, libc::MADV_HUGEPAGE);
            if let Ok(smaps) = std::fs::read_to_string("/proc/self/smaps") {
                let vmas = parse_smaps_intersecting_vmas(&smaps, direct_addr, direct_addr + bytes);
                assert_eq!(vmas.len(), 1);
                if let Some(flags) = &vmas[0].vm_flags {
                    assert!(
                        flags.iter().any(|f| f == "hg"),
                        "expected hg after advise_range MADV_HUGEPAGE: {flags:?}"
                    );
                }
            }
        }
        drop(direct_anon);

        let shmem_denied =
            std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/shmem_enabled")
                .map(|contents| is_thp_shmem_denied(&contents))
                .unwrap_or(false);
        let expected_shared = should_advise_shared_hugepage_nonblocking(shmem_denied, defrag);

        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let filename = format!("flare-eos-thp-test-{}-{stamp}.bin", std::process::id());
        let open_temp = |dir: std::path::PathBuf| {
            let path = dir.join(&filename);
            std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
                .open(&path)
                .map(|file| (path, file))
        };
        let (path, file) = open_temp(std::path::PathBuf::from("/dev/shm"))
            .or_else(|_| open_temp(std::env::temp_dir()))
            .unwrap();
        struct Unlink(std::path::PathBuf);
        impl Drop for Unlink {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }
        let _cleanup = Unlink(path);
        file.set_len(bytes as u64).unwrap();
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                bytes,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        assert_ne!(ptr, libc::MAP_FAILED);
        struct UnmapGuard(*mut libc::c_void, usize);
        impl Drop for UnmapGuard {
            fn drop(&mut self) {
                unsafe {
                    libc::munmap(self.0, self.1);
                }
            }
        }
        let _unmap = UnmapGuard(ptr, bytes);
        let shared_addr = ptr as usize;
        unsafe { advise_hugepage_if_nonblocking(shared_addr, bytes, true) };
        if let Ok(smaps) = std::fs::read_to_string("/proc/self/smaps") {
            let vmas = parse_smaps_intersecting_vmas(&smaps, shared_addr, shared_addr + bytes);
            assert_eq!(vmas.len(), 1);
            if let Some(flags) = &vmas[0].vm_flags {
                if !expected_shared {
                    assert!(
                        !flags.iter().any(|f| f == "hg"),
                        "unexpected hg flag on shared mapping under synchronous or denied THP: {flags:?}"
                    );
                } else if thp_present {
                    assert!(
                        flags.iter().any(|f| f == "hg"),
                        "expected hg flag on shared mapping when nonblocking advice is permitted: {flags:?}"
                    );
                }
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn total_host_memory_clamps_cgroup_v2_and_v1_hierarchies() {
        let root = std::env::temp_dir().join(format!("eos-cgroup-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let gib = 1u64 << 30;
        let physical = 64 * gib;

        // cgroup v2: parent sets 12 GiB, leaf sets "max" -> clamps to parent 12 GiB.
        let v2_parent = root.join("slice");
        let v2_leaf = v2_parent.join("leaf");
        std::fs::create_dir_all(&v2_leaf).unwrap();
        std::fs::write(v2_parent.join("memory.max"), format!("{}\n", 12 * gib)).unwrap();
        std::fs::write(v2_leaf.join("memory.max"), "max\n").unwrap();
        assert_eq!(
            clamp_linux_cgroup_memory_at(physical, physical, "0::/slice/leaf\n", &root),
            (12 * gib, 12 * gib)
        );

        // cgroup v2 with reclaimable inactive_file: 32 GiB limit using 10 GiB (6 GiB anon +
        // 4 GiB reclaimable inactive_file) exposes 26 GiB available out of 32 GiB total.
        std::fs::write(v2_parent.join("memory.max"), "max\n").unwrap();
        std::fs::write(v2_leaf.join("memory.max"), format!("{}\n", 32 * gib)).unwrap();
        std::fs::write(v2_leaf.join("memory.current"), format!("{}\n", 10 * gib)).unwrap();
        std::fs::write(
            v2_leaf.join("memory.stat"),
            format!("anon {}\ninactive_file {}\n", 6 * gib, 4 * gib),
        )
        .unwrap();
        assert_eq!(
            clamp_linux_cgroup_memory_at(200 * gib, 256 * gib, "0::/slice/leaf\n", &root),
            (26 * gib, 32 * gib)
        );
        // Host pressure tighter than cgroup ceiling keeps the tighter host value.
        assert_eq!(
            clamp_linux_cgroup_memory_at(8 * gib, 256 * gib, "0::/slice/leaf\n", &root),
            (8 * gib, 32 * gib)
        );

        // Leaf tighter than parent (8 GiB < 12 GiB) -> clamps to 8 GiB.
        std::fs::write(v2_parent.join("memory.max"), format!("{}\n", 12 * gib)).unwrap();
        std::fs::write(v2_leaf.join("memory.max"), format!("{}\n", 8 * gib)).unwrap();
        let _ = std::fs::remove_file(v2_leaf.join("memory.current"));
        assert_eq!(
            clamp_linux_cgroup_memory_at(physical, physical, "0::/slice/leaf\n", &root).1,
            8 * gib
        );

        // Limit above physical RAM never exceeds physical RAM.
        std::fs::write(v2_parent.join("memory.max"), format!("{}\n", 128 * gib)).unwrap();
        std::fs::write(v2_leaf.join("memory.max"), "max\n").unwrap();
        assert_eq!(
            clamp_linux_cgroup_memory_at(physical, physical, "0::/slice/leaf\n", &root),
            (physical, physical)
        );

        // cgroup v1: finite memory.limit_in_bytes clamps physical RAM and usage/reclaimable file
        // cache clamps available bytes; kernel unlimited sentinel does not clamp.
        let v1_leaf = root.join("memory/docker/container");
        std::fs::create_dir_all(&v1_leaf).unwrap();
        std::fs::write(
            root.join("memory/docker/memory.limit_in_bytes"),
            "9223372036854771712\n",
        )
        .unwrap();
        std::fs::write(v1_leaf.join("memory.limit_in_bytes"), "9223372036854771712\n").unwrap();
        let v1_proc = "5:cpu,cpuacct:/docker/container\n4:memory:/docker/container\n";
        assert_eq!(
            clamp_linux_cgroup_memory_at(physical, physical, v1_proc, &root),
            (physical, physical)
        );

        std::fs::write(v1_leaf.join("memory.limit_in_bytes"), format!("{}\n", 10 * gib)).unwrap();
        std::fs::write(v1_leaf.join("memory.usage_in_bytes"), format!("{}\n", 4 * gib)).unwrap();
        std::fs::write(
            v1_leaf.join("memory.stat"),
            format!("total_inactive_file {}\n", 1 * gib),
        )
        .unwrap();
        assert_eq!(
            clamp_linux_cgroup_memory_at(physical, physical, v1_proc, &root),
            (7 * gib, 10 * gib)
        );

        // Hybrid v1 + v2 takes the tightest limit across both hierarchies.
        std::fs::write(v2_leaf.join("memory.max"), format!("{}\n", 14 * gib)).unwrap();
        let hybrid_proc = "4:memory:/docker/container\n0::/slice/leaf\n";
        assert_eq!(
            clamp_linux_cgroup_memory_at(physical, physical, hybrid_proc, &root),
            (7 * gib, 10 * gib)
        );

        // Traversal path in /proc/self/cgroup is ignored safely.
        assert_eq!(
            clamp_linux_cgroup_memory_at(physical, physical, "0::/../../etc\n", &root),
            (physical, physical)
        );

        // Live OS query returns a positive value bounded by physical sysconf RAM.
        let live = total_host_memory().expect("Linux reports host memory");
        assert!(live > 0);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn dirfd_helpers_validate_names_and_round_trip() {
        use std::io::Write;
        use std::os::unix::fs::OpenOptionsExt;

        let base = std::env::temp_dir().join(format!("flare-eos-dirfd-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let dir = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECTORY | libc::O_CLOEXEC)
            .open(&base)
            .unwrap();

        for bad in ["", ".", "..", "a/b", "a\0b"] {
            assert_eq!(
                dirfd_fstatat_nofollow(&dir, bad).unwrap_err().kind(),
                io::ErrorKind::InvalidInput
            );
        }

        let mut f = dirfd_create_new_nofollow(&dir, "a.tmp", 0o600).unwrap();
        f.write_all(b"ok").unwrap();
        drop(f);
        assert_eq!(
            dirfd_create_new_nofollow(&dir, "a.tmp", 0o600).unwrap_err().kind(),
            io::ErrorKind::AlreadyExists
        );

        dirfd_link_no_replace(&dir, "a.tmp", "b.txt").unwrap();
        assert_eq!(
            dirfd_link_no_replace(&dir, "a.tmp", "b.txt").unwrap_err().kind(),
            io::ErrorKind::AlreadyExists
        );
        dirfd_unlink_file(&dir, "a.tmp").unwrap();
        dirfd_rename(&dir, "b.txt", "c.txt").unwrap();
        let st = dirfd_fstatat_nofollow(&dir, "c.txt").unwrap();
        assert_eq!(st.st_mode & libc::S_IFMT, libc::S_IFREG);
        assert_eq!(st.st_size, 2);

        dirfd_mkdir(&dir, "sub", 0o755).unwrap();
        let sub = dirfd_open_dir(&dir, "sub").unwrap();
        drop(sub);
        let names: Vec<String> = dirfd_read_entries(&dir)
            .unwrap()
            .into_iter()
            .map(|(_, n)| n)
            .collect();
        assert!(names.contains(&"c.txt".to_string()));
        assert!(names.contains(&"sub".to_string()));

        dirfd_unlink_dir(&dir, "sub").unwrap();
        dirfd_unlink_file(&dir, "c.txt").unwrap();
        let _ = std::fs::remove_dir_all(&base);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn t018_hugetlb_overcommit_budget_bounds_pool_plus_overcommit_quota() {
        let page = HUGETLB_2MB;
        // Pool free + full unused overcommit quota.
        assert_eq!(hugetlb_available_pages(8, 0, 4, 0), 12);
        // Consumed surplus pages reduce the remaining overcommit quota.
        assert_eq!(hugetlb_available_pages(8, 0, 4, 3), 9);
        // Reservations consume free pool pages and are not available.
        assert_eq!(hugetlb_available_pages(8, 5, 4, 0), 7);
        // Reservations beyond the free pool must consume overcommit quota.
        assert_eq!(hugetlb_available_pages(0, 8, 10, 0), 2);
        assert_eq!(hugetlb_available_pages(2, 5, 10, 0), 7);
        // Exhaustion clamps at zero instead of wrapping.
        assert_eq!(hugetlb_available_pages(0, 0, 0, 0), 0);
        assert_eq!(hugetlb_available_pages(1, 5, 3, 4), 0);

        assert!(hugetlb_request_fits(2 * page, 2));
        assert!(!hugetlb_request_fits(3 * page, 2));
        assert!(hugetlb_request_fits(usize::MAX, u64::MAX));
        // Unavailable counters fail closed so mapping falls back instead of risking SIGBUS.
        assert!(!hugetlb_precheck_fits(2 * page, None));
        assert!(hugetlb_precheck_fits(2 * page, Some(2)));
        assert!(!hugetlb_precheck_fits(3 * page, Some(2)));
        // Planning uses the same reservation-aware arithmetic.
        assert_eq!(hugetlb_available_pages(8, 0, 4, 0), 12);
        assert_eq!(hugetlb_available_pages(8, 4, 4, 0), 8);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn t018_unmap_holds_tracking_lock_across_munmap_for_address_reuse() {
        // Exercise the tracking critical section without touching a real mapping.
        // The unmap closure runs synchronously and deterministically proves the
        // tracking lock is held while munmap is outside the lock in the buggy
        // implementation; a competing reuse then blocks until removal completes.
        let address = 0x1000usize;
        let requested = HUGETLB_2MB;
        let reused_len = 3 * HUGETLB_2MB;
        assert!(!is_hugetlb_mapping(address));
        record_hugetlb_mapping(address, HUGETLB_2MB);

        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let unmap = std::thread::spawn(move || {
            unmap_host_tracked_with(address, requested, move |_, _| {
                assert!(
                    hugetlb_mappings().try_lock().is_err(),
                    "tracking lock must be held across munmap"
                );
                let _ = entered_tx.send(());
                let _ = release_rx.recv();
                Ok(())
            })
        });
        entered_rx.recv().unwrap();

        let (reuse_tx, reuse_rx) = std::sync::mpsc::channel();
        let reuse = std::thread::spawn(move || {
            record_hugetlb_mapping(address, reused_len);
            let _ = reuse_tx.send(());
        });
        assert!(
            reuse_rx
                .recv_timeout(std::time::Duration::from_millis(100))
                .is_err(),
            "competing tracking insertion must wait until the old unmap removes its entry"
        );
        release_tx.send(()).unwrap();
        unmap.join().unwrap().expect("simulated unmap succeeds");
        reuse.join().unwrap();

        assert!(
            is_hugetlb_mapping(address),
            "a concurrent mapping reusing the unmapped address must retain its tracking entry"
        );
        assert_eq!(
            host_mapping_len(address, requested),
            reused_len,
            "new mapping length must not be erased by the old unmap"
        );
        hugetlb_mappings()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&address);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn t018_unmap_failure_retains_hugetlb_mapping_tracking() {
        // A non-page-aligned address makes munmap fail with EINVAL.
        let address = 1usize;
        let requested = 4096;
        record_hugetlb_mapping(address, HUGETLB_2MB);
        assert!(is_hugetlb_mapping(address));
        assert_eq!(host_mapping_len(address, requested), HUGETLB_2MB);

        let error = unsafe { unmap_host_checked(address, requested) }
            .expect_err("unaligned munmap must fail");
        assert_eq!(error.raw_os_error(), Some(libc::EINVAL));
        assert!(
            is_hugetlb_mapping(address),
            "failed munmap must retain HugeTLB length tracking"
        );
        assert_eq!(host_mapping_len(address, requested), HUGETLB_2MB);

        hugetlb_mappings()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&address);
    }

    #[test]
    fn hugetlb_2mb_rounding_flag_and_kallsyms_gate() {
        assert_eq!(align_up_hugetlb_2mb(0), None);
        assert_eq!(align_up_hugetlb_2mb(1), Some(HUGETLB_2MB));
        assert_eq!(align_up_hugetlb_2mb(4096), Some(HUGETLB_2MB));
        assert_eq!(align_up_hugetlb_2mb(HUGETLB_2MB), Some(HUGETLB_2MB));
        assert_eq!(align_up_hugetlb_2mb(HUGETLB_2MB + 1), Some(2 * HUGETLB_2MB));
        assert_eq!(align_up_hugetlb_2mb(usize::MAX), None);

        for off in [None, Some(""), Some("0"), Some("false"), Some("off"), Some("no")] {
            assert!(!parse_host_hugetlb_flag(off), "unexpected enable for {off:?}");
            assert!(!should_use_host_hugetlb(off, true));
        }
        for on in [Some("1"), Some(" 1 "), Some("true"), Some("TRUE"), Some("yes"), Some("on")] {
            assert!(parse_host_hugetlb_flag(on), "expected enable for {on:?}");
            assert!(should_use_host_hugetlb(on, true));
            assert!(!should_use_host_hugetlb(on, false));
        }
        for forced in [Some("force"), Some(" FORCE ")] {
            assert!(parse_host_hugetlb_force(forced));
            assert!(parse_host_hugetlb_flag(forced));
            assert!(should_use_host_hugetlb(forced, true));
            assert!(should_use_host_hugetlb(forced, false));
        }

        let kallsyms_with_symbol = "\
0000000000000000 t __pfx_nv_get_compound_order\t[nvidia]\n\
0000000000000000 t nv_get_compound_order\t[nvidia]\n";
        let kallsyms_only_prefix = "0000000000000000 t __pfx_nv_get_compound_order\t[nvidia]\n";
        let kallsyms_missing = "ffffffffc0001000 T nvidia_open\t[nvidia]\n";
        assert!(kallsyms_reader_has_symbol(
            std::io::Cursor::new(kallsyms_with_symbol),
            HUGETLB_DRIVER_SYMBOL,
        ));
        assert!(!kallsyms_reader_has_symbol(
            std::io::Cursor::new(kallsyms_only_prefix),
            HUGETLB_DRIVER_SYMBOL,
        ));
        assert!(!kallsyms_reader_has_symbol(
            std::io::Cursor::new(kallsyms_missing),
            HUGETLB_DRIVER_SYMBOL,
        ));
    }

    #[test]
    fn numa_interleave_mask_handles_single_and_multi_socket_topologies() {
        assert_eq!(numa_interleave_mask(Some(&[(0, 0)]), Some(&[(0, 0)])), None);
        assert_eq!(numa_interleave_mask(None, None), None);

        let dual = numa_interleave_mask(Some(&[(0, 1)]), Some(&[(0, 1)])).unwrap();
        assert_eq!(dual.0, vec![0b11 as libc::c_ulong]);
        assert_eq!(dual.1, 3 as libc::c_ulong);

        // Intersect online {0, 2, 3} with allowed {0..=2} -> {0, 2}.
        let sparse = numa_interleave_mask(Some(&[(0, 0), (2, 3)]), Some(&[(0, 2)])).unwrap();
        assert_eq!(sparse.0, vec![0b101 as libc::c_ulong]);
        assert_eq!(sparse.1, 4 as libc::c_ulong);

        // Allowed restricts dual-socket online {0, 1} to single node {1} -> no interleave.
        assert_eq!(numa_interleave_mask(Some(&[(0, 1)]), Some(&[(1, 1)])), None);

        // Multi-word mask across the 64-bit word boundary.
        if std::mem::size_of::<libc::c_ulong>() == 8 {
            let wide = numa_interleave_mask(Some(&[(0, 0), (64, 64)]), None).unwrap();
            assert_eq!(wide.0, vec![1 as libc::c_ulong, 1 as libc::c_ulong]);
            assert_eq!(wide.1, 66 as libc::c_ulong);
        }
    }

    #[test]
    fn single_node_numa_mask_and_hugetlb_sysfs_count_parsing() {
        let node0 = single_node_numa_mask(0, Some(&[(0, 1)])).unwrap();
        assert_eq!(node0.0, vec![0b01 as libc::c_ulong]);
        assert_eq!(node0.1, 2 as libc::c_ulong);

        let node1 = single_node_numa_mask(1, Some(&[(0, 1)])).unwrap();
        assert_eq!(node1.0, vec![0b10 as libc::c_ulong]);
        assert_eq!(node1.1, 3 as libc::c_ulong);

        assert_eq!(single_node_numa_mask(1, Some(&[(0, 0)])), None);
        assert_eq!(single_node_numa_mask(MAX_NUMA_INTERLEAVE_NODES, None), None);

        if std::mem::size_of::<libc::c_ulong>() == 8 {
            let node64 = single_node_numa_mask(64, None).unwrap();
            assert_eq!(node64.0, vec![0 as libc::c_ulong, 1 as libc::c_ulong]);
            assert_eq!(node64.1, 66 as libc::c_ulong);
        }

        assert_eq!(parse_hugetlb_2mb_page_count_bytes("0\n"), Some(0));
        assert_eq!(
            parse_hugetlb_2mb_page_count_bytes(" 67136 \n"),
            Some(67_136u64 * HUGETLB_2MB as u64)
        );
        assert_eq!(parse_hugetlb_2mb_page_count_bytes(""), None);
        assert_eq!(parse_hugetlb_2mb_page_count_bytes("-1"), None);
        assert_eq!(parse_hugetlb_2mb_page_count_bytes(&u64::MAX.to_string()), None);
    }

    #[test]
    fn host_hugetlb_mapping_fallback_and_length_tracking() {
        let requested = page_size().max(4096);
        let address = map_host_mode(requested, true).expect("HugeTLB or fallback mapping succeeds");
        let recorded = host_mapping_len(address, requested);
        if is_hugetlb_mapping(address) {
            assert_eq!(recorded, HUGETLB_2MB);
            assert_eq!(address % HUGETLB_2MB, 0);
        } else {
            assert_eq!(recorded, requested);
        }
        // Verify mapped memory is writable and zero-initialized.
        let slice = unsafe { std::slice::from_raw_parts_mut(address as *mut u8, requested) };
        assert!(slice.iter().all(|&b| b == 0));
        slice[0] = 0x5a;
        slice[requested - 1] = 0xa5;
        assert_eq!(slice[0], 0x5a);
        assert_eq!(slice[requested - 1], 0xa5);

        unsafe { unmap_host_checked(address, requested) }.expect("unmap succeeds");
        assert!(!is_hugetlb_mapping(address));
        assert_eq!(host_mapping_len(address, requested), requested);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn try_map_hugetlb_2mb_tracks_rounded_length_and_clears_on_unmap() {
        let requested = page_size().max(4096) + 4096;
        let expected_rounded = align_up_hugetlb_2mb(requested).unwrap();

        // Exercise the live 2 MiB MAP_HUGETLB allocator when hugepages are available.
        if let Some((address, rounded)) = try_map_hugetlb_2mb(requested) {
            assert_eq!(rounded, expected_rounded);
            assert_eq!(address % HUGETLB_2MB, 0);
            assert!(is_hugetlb_mapping(address));
            assert_eq!(host_mapping_len(address, requested), rounded);
            assert_eq!(host_mapping_len(address, 4096), rounded);

            unsafe { unmap_host_checked(address, rounded) }.expect("unmap HugeTLB succeeds");
            assert!(!is_hugetlb_mapping(address));
            assert_eq!(host_mapping_len(address, requested), requested);
        }

        // Exercise the exact tracking and unmap cleanup path deterministically even on
        // hosts with zero pre-allocated 2 MiB hugepages.
        let (address, rounded) = try_map_hugetlb_2mb_with(requested, |bytes| {
            let rounded = align_up_hugetlb_2mb(bytes)?;
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    rounded,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            (ptr != libc::MAP_FAILED).then_some((ptr, rounded))
        })
        .expect("anonymous backing for HugeTLB tracking check succeeds");
        assert_eq!(rounded, expected_rounded);
        assert!(is_hugetlb_mapping(address));
        assert_eq!(host_mapping_len(address, requested), rounded);
        assert_eq!(host_mapping_len(address, 4096), rounded);

        unsafe { unmap_host_checked(address, requested) }.expect("unmap clears tracked length");
        assert!(!is_hugetlb_mapping(address));
        assert_eq!(host_mapping_len(address, requested), requested);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn interleave_policy_guard_and_mbind_accept_widened_syscall_args() {
        const MPOL_F_ADDR: libc::c_ulong = 1 << 1;

        let len = page_size().max(4096);
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(ptr, libc::MAP_FAILED);
        struct Unmap(*mut libc::c_void, usize);
        impl Drop for Unmap {
            fn drop(&mut self) {
                unsafe {
                    libc::munmap(self.0, self.1);
                }
            }
        }
        let _unmap = Unmap(ptr, len);

        // Node 0 is always present on Linux hosts; exercising a single-node interleave mask
        // validates the widened `libc::syscall` ABI for `set_mempolicy` and `mbind`.
        let mut initial_mode: libc::c_int = MPOL_DEFAULT;
        let mut mask_out = [0 as libc::c_ulong; NUMA_MASK_WORDS];
        let query_maxnode =
            (NUMA_MASK_WORDS * std::mem::size_of::<libc::c_ulong>() * 8) as libc::c_ulong;
        let got_initial = unsafe {
            libc::syscall(
                libc::SYS_get_mempolicy,
                &mut initial_mode as *mut libc::c_int,
                mask_out.as_mut_ptr(),
                query_maxnode,
                0 as libc::c_ulong,
                0 as libc::c_ulong,
            ) == 0
        };

        let single_node = (vec![1 as libc::c_ulong], 2 as libc::c_ulong);
        let guard = InterleavePolicyGuard::enter(Some(&single_node));
        if guard.active {
            let mut active_mode: libc::c_int = -1;
            let rc = unsafe {
                libc::syscall(
                    libc::SYS_get_mempolicy,
                    &mut active_mode as *mut libc::c_int,
                    mask_out.as_mut_ptr(),
                    query_maxnode,
                    0 as libc::c_ulong,
                    0 as libc::c_ulong,
                )
            };
            assert_eq!(rc, 0);
            assert_eq!(active_mode & 0xff, MPOL_INTERLEAVE);

            apply_mbind_interleave(ptr, len, Some(&single_node));
            let mut vma_mode: libc::c_int = -1;
            let rc_vma = unsafe {
                libc::syscall(
                    libc::SYS_get_mempolicy,
                    &mut vma_mode as *mut libc::c_int,
                    mask_out.as_mut_ptr(),
                    query_maxnode,
                    ptr as libc::c_ulong,
                    MPOL_F_ADDR,
                )
            };
            assert_eq!(rc_vma, 0);
            assert_eq!(vma_mode & 0xff, MPOL_INTERLEAVE);
        }
        drop(guard);

        if got_initial {
            let mut restored_mode: libc::c_int = -1;
            let rc = unsafe {
                libc::syscall(
                    libc::SYS_get_mempolicy,
                    &mut restored_mode as *mut libc::c_int,
                    mask_out.as_mut_ptr(),
                    query_maxnode,
                    0 as libc::c_ulong,
                    0 as libc::c_ulong,
                )
            };
            assert_eq!(rc, 0);
            assert_eq!(restored_mode & 0xff, initial_mode & 0xff);
        }
    }

    #[cfg(target_os = "linux")]
    #[derive(Clone, Copy)]
    struct FakeDirectIoProbe {
        statx: Option<DirectIoStatx>,
        blkssz: Option<u32>,
        o_direct: bool,
        reopen_ok: bool,
        file_len: u64,
        pread_result: Result<usize, i32>,
        reopened: bool,
        last_pread: Option<(usize, u64)>,
        pread_calls: usize,
    }

    #[cfg(target_os = "linux")]
    impl Default for FakeDirectIoProbe {
        fn default() -> Self {
            Self {
                statx: None,
                blkssz: None,
                o_direct: false,
                reopen_ok: false,
                file_len: 8192,
                pread_result: Err(libc::EINVAL),
                reopened: false,
                last_pread: None,
                pread_calls: 0,
            }
        }
    }

    #[cfg(target_os = "linux")]
    impl DirectIoProbe for FakeDirectIoProbe {
        fn statx_dio(&mut self) -> Option<DirectIoStatx> {
            self.statx
        }

        fn blksszget(&mut self) -> Option<u32> {
            self.blkssz
        }

        fn o_direct(&mut self) -> bool {
            self.o_direct
        }

        fn reopen_direct(&mut self) -> bool {
            self.reopened = self.reopen_ok;
            self.reopen_ok
        }

        fn file_len(&mut self) -> u64 {
            self.file_len
        }

        fn pread(&mut self, _buffer: *mut u8, bytes: usize, offset: u64) -> io::Result<usize> {
            self.pread_calls += 1;
            self.last_pread = Some((bytes, offset));
            match self.pread_result {
                Ok(count) => Ok(count.min(bytes)),
                Err(code) => Err(io::Error::from_raw_os_error(code)),
            }
        }
    }

    #[cfg(target_os = "linux")]
    fn dio_statx(offset_align: u32, mem_align: u32) -> Option<DirectIoStatx> {
        Some(DirectIoStatx {
            mask: libc::STATX_DIOALIGN,
            mem_align,
            offset_align,
        })
    }

    #[test]
    fn validate_direct_io_align_accepts_supported_power_of_two_alignments() {
        assert_eq!(validate_direct_io_align(0), None);
        assert_eq!(validate_direct_io_align(1), Some(MIN_DIRECT_IO_BLOCK));
        assert_eq!(validate_direct_io_align(64), Some(MIN_DIRECT_IO_BLOCK));
        assert_eq!(validate_direct_io_align(512), Some(512));
        assert_eq!(validate_direct_io_align(1024), Some(1024));
        assert_eq!(validate_direct_io_align(2048), Some(2048));
        assert_eq!(validate_direct_io_align(4096), Some(4096));
        assert_eq!(validate_direct_io_align(768), None);
        assert_eq!(validate_direct_io_align(8192), None);
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn probe_direct_io_alignment_covers_statx_blksszget_and_pread_stages() {
        for (offset_align, expected) in [(512, 512), (1024, 1024), (4096, 4096)] {
            let mut probe = FakeDirectIoProbe {
                statx: dio_statx(offset_align, 512),
                o_direct: true,
                pread_result: Ok(expected),
                ..FakeDirectIoProbe::default()
            };
            assert_eq!(
                probe_direct_io_alignment_with(&mut probe),
                expected,
                "STATX_DIOALIGN offset {offset_align}"
            );
            if expected == DEFAULT_DIRECT_IO_BLOCK {
                assert_eq!(probe.pread_calls, 0);
            } else {
                assert_eq!(probe.last_pread, Some((expected, expected as u64)));
            }
        }
        // A valid sub-page STATX_DIOALIGN without O_DIRECT is accepted without probing.
        let mut no_direct = FakeDirectIoProbe {
            statx: dio_statx(512, 512),
            o_direct: false,
            pread_result: Ok(512),
            ..FakeDirectIoProbe::default()
        };
        assert_eq!(probe_direct_io_alignment_with(&mut no_direct), 512);
        assert_eq!(no_direct.pread_calls, 0);
        assert!(!no_direct.reopened);

        // Zero, oversized, and non-power-of-two STATX_DIOALIGN values fall through.
        for bad in [0u32, 8192, 768] {
            let mut probe = FakeDirectIoProbe {
                statx: dio_statx(bad, 512),
                blkssz: Some(4096),
                o_direct: true,
                pread_result: Ok(512),
                ..FakeDirectIoProbe::default()
            };
            assert_eq!(
                probe_direct_io_alignment_with(&mut probe),
                4096,
                "bad STATX_DIOALIGN {bad} must fall through to BLKSSZGET"
            );
            assert_eq!(probe.pread_calls, 0);
        }
        // STATX_DIOALIGN bit absent is ignored even with a plausible offset alignment.
        let mut masked = FakeDirectIoProbe {
            statx: Some(DirectIoStatx {
                mask: 0,
                mem_align: 512,
                offset_align: 512,
            }),
            blkssz: Some(1024),
            ..FakeDirectIoProbe::default()
        };
        assert_eq!(probe_direct_io_alignment_with(&mut masked), 1024);

        // Memory alignment above one page falls back immediately to 4096.
        let mut oversized_mem = FakeDirectIoProbe {
            statx: dio_statx(512, 8192),
            blkssz: Some(512),
            o_direct: true,
            pread_result: Ok(512),
            ..FakeDirectIoProbe::default()
        };
        assert_eq!(
            probe_direct_io_alignment_with(&mut oversized_mem),
            DEFAULT_DIRECT_IO_BLOCK
        );
        assert_eq!(oversized_mem.pread_calls, 0);

        // STATX_DIOALIGN=512 is confirmed by pread and falls back to 4096 on EINVAL.
        let mut statx_rejected = FakeDirectIoProbe {
            statx: dio_statx(512, 512),
            o_direct: true,
            pread_result: Err(libc::EINVAL),
            ..FakeDirectIoProbe::default()
        };
        assert_eq!(
            probe_direct_io_alignment_with(&mut statx_rejected),
            DEFAULT_DIRECT_IO_BLOCK
        );
        assert_eq!(statx_rejected.last_pread, Some((512, 512)));

        // BLKSSZGET yields 512 and 4096 directly, and ENOTTY/NULL proceeds to the pread probe.
        for (sector, expected) in [(512u32, 512usize), (4096, 4096)] {
            let mut probe = FakeDirectIoProbe {
                blkssz: Some(sector),
                ..FakeDirectIoProbe::default()
            };
            assert_eq!(probe_direct_io_alignment_with(&mut probe), expected);
            assert_eq!(probe.pread_calls, 0);
            assert!(!probe.reopened);
        }
        let mut enotty = FakeDirectIoProbe {
            blkssz: None,
            o_direct: true,
            file_len: 8192,
            pread_result: Ok(512),
            ..FakeDirectIoProbe::default()
        };
        assert_eq!(probe_direct_io_alignment_with(&mut enotty), 512);
        assert_eq!(enotty.last_pread, Some((512, 512)));

        // A short file probes at offset zero; an empty file has no alignment evidence.
        let mut short = FakeDirectIoProbe {
            o_direct: true,
            file_len: 512,
            pread_result: Ok(512),
            ..FakeDirectIoProbe::default()
        };
        assert_eq!(probe_direct_io_alignment_with(&mut short), 512);
        assert_eq!(short.last_pread, Some((512, 0)));
        let mut empty = FakeDirectIoProbe {
            o_direct: true,
            file_len: 0,
            pread_result: Ok(512),
            ..FakeDirectIoProbe::default()
        };
        assert_eq!(
            probe_direct_io_alignment_with(&mut empty),
            DEFAULT_DIRECT_IO_BLOCK
        );
        assert_eq!(empty.pread_calls, 0);

        // 512 B O_DIRECT pread probe accepts 512 and rejects EINVAL as a 4Kn fallback.
        let mut pread_ok = FakeDirectIoProbe {
            o_direct: true,
            file_len: 8192,
            pread_result: Ok(512),
            ..FakeDirectIoProbe::default()
        };
        assert_eq!(probe_direct_io_alignment_with(&mut pread_ok), 512);
        assert_eq!(pread_ok.last_pread, Some((512, 512)));
        let mut pread_einval = FakeDirectIoProbe {
            o_direct: true,
            file_len: 8192,
            pread_result: Err(libc::EINVAL),
            ..FakeDirectIoProbe::default()
        };
        assert_eq!(
            probe_direct_io_alignment_with(&mut pread_einval),
            DEFAULT_DIRECT_IO_BLOCK
        );
        // Without O_DIRECT the probe reopens the file; a failed reopen falls back to 4096.
        let mut reopened = FakeDirectIoProbe {
            o_direct: false,
            reopen_ok: true,
            pread_result: Ok(512),
            ..FakeDirectIoProbe::default()
        };
        assert_eq!(probe_direct_io_alignment_with(&mut reopened), 512);
        assert!(reopened.reopened);
        assert_eq!(reopened.last_pread, Some((512, 512)));
        let mut reopen_failed = FakeDirectIoProbe {
            o_direct: false,
            reopen_ok: false,
            pread_result: Ok(512),
            ..FakeDirectIoProbe::default()
        };
        assert_eq!(
            probe_direct_io_alignment_with(&mut reopen_failed),
            DEFAULT_DIRECT_IO_BLOCK
        );
        assert_eq!(reopen_failed.pread_calls, 0);
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn live_temp_file_direct_io_alignment_is_a_supported_power_of_two() {
        let path = std::env::temp_dir().join(format!(
            "eos-direct-align-{}-{}.bin",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::write(&path, vec![0u8; 64 * 1024]).unwrap();
        let buffered = File::open(&path).unwrap();
        let alignment = direct_io_alignment(&buffered);
        assert!(
            matches!(alignment, 512 | 1024 | 2048 | 4096),
            "unexpected direct-I/O alignment {alignment}"
        );
        if let Ok(direct) = direct_file(&path, false) {
            let alignment = direct_io_alignment(&direct);
            assert!(
                matches!(alignment, 512 | 1024 | 2048 | 4096),
                "unexpected O_DIRECT alignment {alignment}"
            );
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn memlock_headroom_reserves_limit_slice_and_saturates() {
        assert!(memlock_has_headroom(u64::MAX, None, u64::MAX));
        let limit = 1000u64;
        let reserve = limit / 8;
        assert!(memlock_has_headroom(limit - reserve, Some(limit), 0));
        assert!(!memlock_has_headroom(limit - reserve + 1, Some(limit), 0));
        assert!(memlock_has_headroom(500, Some(limit), 375));
        assert!(!memlock_has_headroom(500, Some(limit), 376));
        assert!(!memlock_has_headroom(u64::MAX, Some(limit), 0));
        assert_eq!(reserve, 125);

        let capped_reserve = 64u64 << 20;
        let large_limit = capped_reserve * 16;
        assert!(memlock_has_headroom(
            large_limit - capped_reserve,
            Some(large_limit),
            0
        ));
        assert!(!memlock_has_headroom(
            large_limit - capped_reserve + 1,
            Some(large_limit),
            0
        ));
        assert!(!memlock_has_headroom(
            u64::MAX,
            Some(1u64 << 40),
            u64::MAX
        ));
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn best_effort_mlock_is_nonfatal_for_an_anonymous_mapping() {
        use crate::MlockOutcome;

        assert_eq!(unsafe { try_mlock_best_effort(0, 0) }, MlockOutcome::Locked);
        assert!(rlimit_memlock_soft().is_some());
        let bytes = crate::page_size();
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                bytes,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(ptr, libc::MAP_FAILED);
        let outcome = unsafe { try_mlock_best_effort(ptr as usize, bytes) };
        assert!(
            matches!(
                outcome,
                MlockOutcome::Locked
                    | MlockOutcome::SkippedInsufficientLimit { .. }
                    | MlockOutcome::Failed(_)
            ),
            "unexpected mlock outcome {outcome:?}"
        );
        unsafe {
            libc::munmap(ptr, bytes);
        }
    }

}
