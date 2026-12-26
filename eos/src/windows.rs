/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use std::{
    fs::{File, OpenOptions},
    io,
    os::windows::{
        ffi::OsStrExt,
        fs::OpenOptionsExt,
        io::{AsRawHandle, FromRawHandle},
    },
    path::Path,
};
use windows_sys::Win32::{
    Foundation::*,
    Storage::FileSystem::*,
    System::{IO::*, Memory::*, SystemInformation::*, Threading::*},
};

pub fn wide(path: &Path) -> io::Result<Vec<u16>> {
    let mut text: Vec<_> = path.as_os_str().encode_wide().collect();
    if text.contains(&0) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "path contains NUL",
        ));
    }
    text.push(0);
    Ok(text)
}

/// # Safety
///
/// `address` must be valid for writes of `bytes` bytes for the call.
pub unsafe fn read_at_raw(
    file: &File,
    address: *mut u8,
    bytes: usize,
    offset: u64,
) -> io::Result<usize> {
    unsafe {
        let event = CreateEventW(std::ptr::null(), 1, 0, std::ptr::null());
        if event.is_null() {
            return Err(io::Error::last_os_error());
        }
        let mut op: OVERLAPPED = std::mem::zeroed();
        op.Anonymous.Anonymous.Offset = offset as u32;
        op.Anonymous.Anonymous.OffsetHigh = (offset >> 32) as u32;
        // Suppress IOCP delivery for this synchronous positional operation.
        op.hEvent = (event as usize | 1) as HANDLE;
        let mut count = 0;
        let ok = ReadFile(
            file.as_raw_handle(),
            address,
            bytes.min(u32::MAX as usize) as u32,
            &mut count,
            &mut op,
        );
        let mut result = if ok != 0 {
            Ok(count as usize)
        } else {
            let error = GetLastError();
            if error == ERROR_IO_PENDING {
                if GetOverlappedResult(file.as_raw_handle(), &op, &mut count, 1) != 0 {
                    Ok(count as usize)
                } else {
                    Err(io::Error::last_os_error())
                }
            } else if error == ERROR_HANDLE_EOF {
                Ok(0)
            } else {
                Err(io::Error::from_raw_os_error(error as i32))
            }
        };
        if result.as_ref().err().and_then(io::Error::raw_os_error) == Some(ERROR_HANDLE_EOF as i32)
        {
            result = Ok(0);
        }
        CloseHandle(event);
        result
    }
}

fn check_alignment(file: File) -> io::Result<File> {
    unsafe {
        let mut info: FILE_STORAGE_INFO = std::mem::zeroed();
        if GetFileInformationByHandleEx(
            file.as_raw_handle(),
            FileStorageInfo,
            (&mut info as *mut FILE_STORAGE_INFO).cast(),
            std::mem::size_of_val(&info) as u32,
        ) == 0
        {
            return Err(io::Error::last_os_error());
        }
        // The performance sector size is a hint, not an unbuffered-I/O alignment requirement.
        for sector in [
            info.LogicalBytesPerSector,
            info.PhysicalBytesPerSectorForAtomicity,
        ] {
            if sector == 0 || 4096 % sector != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    format!("direct I/O sector size {sector} does not divide 4096"),
                ));
            }
        }
    }
    Ok(file)
}

pub fn direct_file(path: &Path, write: bool) -> io::Result<File> {
    let file = OpenOptions::new()
        .read(!write)
        .write(write)
        .create(write)
        .truncate(write)
        .custom_flags(FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED)
        .open(path)?;
    check_alignment(file)
}

pub fn direct_reopen(file: &File) -> io::Result<File> {
    reopen_direct(file, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE)
}

/// Keep a core immutable without retaining a buffered handle alongside its direct readers.
pub fn direct_read_guard(file: &File) -> io::Result<File> {
    reopen_direct(file, FILE_SHARE_READ)
}

fn reopen_direct(file: &File, sharing: u32) -> io::Result<File> {
    let handle = unsafe {
        ReOpenFile(
            file.as_raw_handle(),
            GENERIC_READ,
            sharing,
            FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED,
        )
    };
    if handle == INVALID_HANDLE_VALUE {
        return Err(io::Error::last_os_error());
    }
    check_alignment(unsafe { File::from_raw_handle(handle) })
}

pub const MIN_DIRECT_IO_BLOCK: usize = 512;
pub const DEFAULT_DIRECT_IO_BLOCK: usize = 4096;

/// Windows unbuffered I/O uses 4096-byte sector alignment.
pub fn direct_io_alignment(_file: &File) -> usize {
    DEFAULT_DIRECT_IO_BLOCK
}

/// Best-effort `mlock` is only implemented for Linux anonymous mappings.
///
/// # Safety
///
/// The pointer and length are ignored on Windows.
pub unsafe fn try_mlock_best_effort(_address: usize, _bytes: usize) -> crate::MlockOutcome {
    crate::MlockOutcome::Unsupported
}

pub fn release_page_cache(_: &File) {}
pub fn release_page_cache_range(_: &File, _: u64, _: u64) {}

pub fn page_size() -> usize {
    let mut info: SYSTEM_INFO = unsafe { std::mem::zeroed() };
    unsafe {
        GetSystemInfo(&mut info);
    }
    info.dwPageSize as usize
}

pub fn lower_priority(_: i32) {
    unsafe {
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    }
}

pub fn map_host(bytes: usize) -> io::Result<usize> {
    let ptr = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            bytes,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
        )
    };
    if ptr.is_null() {
        return Err(io::Error::last_os_error());
    }
    // Populate the pages before the slab enters the transfer pool.
    for offset in (0..bytes).step_by(page_size()) {
        unsafe {
            ptr.cast::<u8>().add(offset).write_volatile(0);
        }
    }
    Ok(ptr as usize)
}

/// Allocate a standard host mapping; identical to [`map_host`] on Windows.
pub fn map_host_standard(bytes: usize) -> io::Result<usize> {
    map_host(bytes)
}

/// Explicit 2 MiB Linux `MAP_HUGETLB` page size (`2,097,152` bytes).
pub const HUGETLB_2MB: usize = 2 << 20;

/// Round `bytes` up to a non-zero multiple of [`HUGETLB_2MB`].
pub fn align_up_hugetlb_2mb(bytes: usize) -> Option<usize> {
    if bytes == 0 {
        return None;
    }
    bytes.checked_next_multiple_of(HUGETLB_2MB)
}

/// Reports whether Linux 2 MiB `MAP_HUGETLB` host backing is active; always `false` on Windows.
pub fn host_hugetlb_enabled() -> bool {
    false
}

/// Returns the actual mapped length for a host buffer returned by [`map_host`].
pub fn host_mapping_len(_address: usize, requested_bytes: usize) -> usize {
    requested_bytes
}

/// Reports whether `address` is a tracked 2 MiB `MAP_HUGETLB` mapping; always `false` on Windows.
pub fn is_hugetlb_mapping(_address: usize) -> bool {
    false
}

/// Explicit 2 MiB `MAP_HUGETLB` mapping is Linux-only; always returns `None` on Windows.
pub fn try_map_hugetlb_2mb(_bytes: usize) -> Option<(usize, usize)> {
    None
}

/// Explicit 2 MiB `MAP_HUGETLB` mapping is Linux-only; always returns `Unsupported` on Windows.
pub fn try_map_hugetlb_2mb_result(
    _bytes: usize,
    _numa_node: Option<u32>,
) -> io::Result<(usize, usize)> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "2 MiB MAP_HUGETLB is only supported on Linux",
    ))
}

/// Free 2 MiB `MAP_HUGETLB` bytes on a NUMA node; always `None` on Windows.
pub fn free_hugetlb_2mb_bytes_on_node(_node: u32) -> Option<u64> {
    None
}

/// Per-node free 2 MiB `MAP_HUGETLB` bytes; always `None` on Windows.
pub fn allowed_node_free_hugetlb_2mb_bytes() -> Option<Vec<(u32, u64)>> {
    None
}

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
    .saturating_mul(2 * 1024 * 1024)
}

pub fn available_hugetlb_2mb_budget() -> Option<crate::Hugetlb2mbBudget> {
    None
}

/// Pure budget arithmetic shared with the Linux implementation for tests.
pub fn hugetlb_2mb_budget_from_node_free_pages(
    node_free_pages: &[u64],
    reserved_pages: u64,
    overcommit_pages: u64,
    surplus_pages: u64,
) -> crate::Hugetlb2mbBudget {
    let page_bytes = 2 * 1024 * 1024u64;
    let total_free_pages = node_free_pages
        .iter()
        .copied()
        .fold(0u64, u64::saturating_add);
    let total_available_bytes = available_hugetlb_2mb_pages(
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
            available_hugetlb_2mb_pages(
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

/// Aggregate available bytes and per-node local (non-overcommit) bytes.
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

pub fn available_hugetlb_2mb_bytes() -> Option<u64> {
    None
}

pub fn allowed_node_available_hugetlb_2mb_bytes() -> Option<Vec<(u32, u64)>> {
    None
}

/// Total free 2 MiB `MAP_HUGETLB` bytes; always `None` on Windows.
pub fn free_hugetlb_2mb_bytes() -> Option<u64> {
    None
}

/// Fixed 2 MiB `MAP_HUGETLB` mapping is Linux-only; always returns `None` on Windows.
pub fn try_map_fixed_hugetlb_2mb(_address: usize, _bytes: usize) -> Option<usize> {
    None
}

/// Reports whether Linux transparent huge page faults are non-blocking; always `false` on Windows.
pub fn thp_prefault_is_nonblocking() -> bool {
    false
}

/// Advise Linux `MADV_HUGEPAGE` when THP policy is non-blocking; no-op on Windows.
///
/// # Safety
///
/// When `address != 0` and `bytes > 0`, `[address, address + bytes)` must be a
/// page-aligned mapping accessible to the calling process.
pub unsafe fn advise_hugepage_if_nonblocking(_address: usize, _bytes: usize, _shared: bool) {}

/// # Safety
///
/// `address` and `bytes` must describe a mapping made by `map_host` that nothing else
/// references any longer, such as one the driver has already unregistered.
pub unsafe fn unmap_host(address: usize, _: usize) {
    unsafe {
        VirtualFree(address as *mut _, 0, MEM_RELEASE);
    }
}

pub fn free_space(path: &Path) -> io::Result<u64> {
    let text = wide(path)?;
    let mut available = 0;
    if unsafe {
        GetDiskFreeSpaceExW(
            text.as_ptr(),
            &mut available,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    } == 0
    {
        return Err(io::Error::last_os_error());
    }
    Ok(available)
}

/// Windows handle tables grow dynamically without a Unix `RLIMIT_NOFILE` soft cap.
pub fn raise_open_file_limit(_desired: u64) -> Option<u64> {
    None
}

/// Clamp host `(available, total)` memory bytes; Windows has no Linux cgroup hierarchy.
pub fn clamp_cgroup_memory(available: u64, total: u64) -> (u64, u64) {
    (available.min(total), total)
}

/// Total physical host memory in bytes, when reportable by the operating system.
pub fn total_host_memory() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    if unsafe { GlobalMemoryStatusEx(&mut status) } == 0 || status.ullTotalPhys == 0 {
        return None;
    }
    Some(status.ullTotalPhys)
}

/// CPU capacity affinity narrowing is implemented for asymmetric Linux topologies.
pub fn prefer_high_capacity_cpus() {}

/// Single-core worker pinning is implemented for Linux topologies.
pub fn pin_current_thread(_slot: usize) {}

/// Restoring the process-initial CPU affinity mask is implemented for Linux topologies.
pub fn unpin_current_thread() {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FileReadAt, completion::Queue};

    #[test]
    fn direct_core_guard_preserves_immutability_after_buffered_reader_closes() {
        let path =
            std::env::temp_dir().join(format!("flare-core-guard-{}.bin", std::process::id()));
        std::fs::write(&path, [0x39; 4096]).unwrap();
        let source = OpenOptions::new()
            .read(true)
            .share_mode(FILE_SHARE_READ)
            .open(&path)
            .unwrap();
        let guard = direct_read_guard(&source).unwrap();
        drop(source);
        assert_eq!(
            OpenOptions::new()
                .write(true)
                .open(&path)
                .unwrap_err()
                .raw_os_error(),
            Some(ERROR_SHARING_VIOLATION as i32)
        );
        assert_eq!(
            std::fs::remove_file(&path).unwrap_err().raw_os_error(),
            Some(ERROR_SHARING_VIOLATION as i32)
        );
        let reader = direct_reopen(&guard).unwrap();
        let address = map_host(4096).unwrap();
        let count = unsafe { read_at_raw(&reader, address as *mut u8, 4096, 0) }.unwrap();
        assert_eq!(count, 4096);
        assert!(
            unsafe { std::slice::from_raw_parts(address as *const u8, 4096) }
                .iter()
                .all(|value| *value == 0x39)
        );
        unsafe { unmap_host(address, 4096) };
        drop(reader);
        drop(guard);
        drop(OpenOptions::new().write(true).open(&path).unwrap());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn direct_io_completes_and_cancellation_drains_before_reuse() {
        let path = std::env::temp_dir().join(format!("flare-直接-{}.bin", std::process::id()));
        let address = map_host(8192).unwrap();
        unsafe {
            std::ptr::write_bytes(address as *mut u8, 0x71, 8192);
        }
        let file = direct_file(&path, true).unwrap();
        let mut queue = Queue::new(2).unwrap();
        queue.attach(&file).unwrap();
        for slot in 0..2 {
            unsafe {
                queue
                    .submit(
                        slot,
                        &file,
                        address + slot * 4096,
                        4096,
                        slot as u64 * 4096,
                        true,
                    )
                    .unwrap();
            }
        }
        while queue.pending() > 0 {
            assert_eq!(queue.wait().unwrap().1.unwrap(), 4096);
        }
        drop(queue);
        file.sync_all().unwrap();
        drop(file);
        let source = File::open(&path).unwrap();
        let file = direct_reopen(&source).unwrap();
        let mut queue = Queue::new(2).unwrap();
        queue.attach(&file).unwrap();
        for slot in 0..2 {
            unsafe {
                queue
                    .submit(
                        slot,
                        &file,
                        address + slot * 4096,
                        4096,
                        slot as u64 * 4096,
                        false,
                    )
                    .unwrap();
            }
        }
        queue.cancel();
        while queue.pending() > 0 {
            match queue.wait().unwrap().1 {
                Ok(n) => assert_eq!(n, 4096),
                Err(error) => {
                    assert_eq!(error.raw_os_error(), Some(ERROR_OPERATION_ABORTED as i32))
                }
            }
        }
        unsafe {
            queue.submit(0, &file, address, 4096, 4096, false).unwrap();
        }
        assert_eq!(queue.wait().unwrap().1.unwrap(), 4096);
        assert!(
            unsafe { std::slice::from_raw_parts(address as *const u8, 4096) }
                .iter()
                .all(|byte| *byte == 0x71)
        );
        let mut metadata = [0; 17];
        source.read_exact_at(&mut metadata, 4093).unwrap();
        assert_eq!(metadata, [0x71; 17]);
        drop(queue);
        drop(file);
        drop(source);
        unsafe {
            unmap_host(address, 8192);
        }
        std::fs::remove_file(path).unwrap();
    }
}
