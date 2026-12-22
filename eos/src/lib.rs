/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Host operating-system operations used by native serving.
//!
//! Unix directory-descriptor helpers support Linux, Android, macOS, iOS, and FreeBSD.

mod process;
pub use process::{
    ProcessMetrics, parse_proc_status_kib_bytes, process_metrics, process_vm_locked_bytes,
    process_vm_swap_bytes,
};
#[cfg(unix)]
mod unix;
#[cfg(unix)]
pub use unix::*;
#[cfg(windows)]
mod windows;
#[cfg(windows)]
pub use windows::*;
#[cfg(windows)]
pub mod completion;
#[cfg(windows)]
pub mod ioring;

use std::{fs::File, io};

/// Result of a best-effort `mlock` request for a host mapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MlockOutcome {
    Locked,
    SkippedInsufficientLimit {
        requested: u64,
        current_locked: u64,
        soft_limit: u64,
    },
    Failed(i32),
    Unsupported,
}

/// Transparent-hugepage advice for a newly mapped host region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThpAdvice {
    /// Leave the mapping under the kernel's current policy.
    Default,
    /// Request huge pages for the mapping.
    Huge,
    /// Explicitly request base pages for the mapping.
    NoHuge,
}

pub trait FileReadAt {
    fn read_at(&self, bytes: &mut [u8], offset: u64) -> io::Result<usize>;
    fn read_exact_at(&self, mut bytes: &mut [u8], mut offset: u64) -> io::Result<()> {
        while !bytes.is_empty() {
            match self.read_at(bytes, offset) {
                Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
                Ok(n) => {
                    offset += n as u64;
                    bytes = &mut bytes[n..];
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }
}

impl FileReadAt for File {
    fn read_at(&self, bytes: &mut [u8], offset: u64) -> io::Result<usize> {
        unsafe { read_at_raw(self, bytes.as_mut_ptr(), bytes.len(), offset) }
    }
}

pub fn allocate_aligned(bytes: usize) -> io::Result<usize> {
    let layout = std::alloc::Layout::from_size_align(bytes.max(1), 4096)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
    let ptr = unsafe { std::alloc::alloc(layout) };
    if ptr.is_null() {
        return Err(io::ErrorKind::OutOfMemory.into());
    }
    Ok(ptr as usize)
}

/// # Safety
///
/// `address` and `bytes` must be those of an unfreed [`allocate_aligned`] allocation.
pub unsafe fn free_aligned(address: usize, bytes: usize) {
    let layout = std::alloc::Layout::from_size_align(bytes.max(1), 4096).unwrap();
    unsafe { std::alloc::dealloc(address as *mut u8, layout) };
}

/// Returns free glibc malloc arena pages to the operating system after cold startup allocations.
///
/// No-op on non-Linux and non-glibc targets (including Windows, macOS, and musl).
#[cfg(all(target_os = "linux", target_env = "gnu"))]
pub fn trim_host_heap() {
    // SAFETY: `malloc_trim(0)` is a thread-safe glibc hint that releases free
    // arena pages back to the OS without invalidating live allocations.
    unsafe {
        libc::malloc_trim(0);
    }
}

/// Returns free glibc malloc arena pages to the operating system after cold startup allocations.
///
/// No-op on non-Linux and non-glibc targets (including Windows, macOS, and musl).
#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
pub fn trim_host_heap() {}

#[cfg(test)]
mod tests {
    use super::trim_host_heap;

    #[test]
    fn trim_host_heap_returns_without_affecting_live_allocations() {
        let live = vec![0xA5u8; 4096];
        let scratch = vec![0x5Au8; 1 << 20];
        drop(scratch);
        trim_host_heap();
        assert!(live.iter().all(|&byte| byte == 0xA5));
    }
}
