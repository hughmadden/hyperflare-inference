/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! NUMA topology discovery, NIC/worker thread affinity, and page-aligned host buffers.

use std::net::{IpAddr, SocketAddr};
use std::ops::Deref;
use std::ptr::NonNull;

use super::protocol::stage_err;
use crate::Result;

const MIN_NUMA_PIN_BUFFER_BYTES: usize = 64 * 1024;
const THP_HINT_THRESHOLD_BYTES: usize = 2 * 1024 * 1024;
const MAX_CPU_ID: usize = 4096;

/// Parse Linux sysfs `cpulist` syntax (e.g. `"48-95"` or `"0-3,8,16-19"`) into sorted unique CPUs.
pub(crate) fn parse_cpulist(raw: &str) -> std::result::Result<Vec<usize>, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("cpulist must not be empty".into());
    }
    let mut cpus = Vec::new();
    for token in trimmed.split(',') {
        let part = token.trim();
        if part.is_empty() {
            return Err(format!("malformed empty entry in cpulist {trimmed:?}"));
        }
        if let Some((start_s, end_s)) = part.split_once('-') {
            let start = start_s
                .trim()
                .parse::<usize>()
                .map_err(|_| format!("invalid CPU index {start_s:?} in cpulist"))?;
            let end = end_s
                .trim()
                .parse::<usize>()
                .map_err(|_| format!("invalid CPU index {end_s:?} in cpulist"))?;
            if start > end || end > MAX_CPU_ID {
                return Err(format!("invalid CPU range {start}-{end} in cpulist"));
            }
            cpus.extend(start..=end);
        } else {
            let cpu = part
                .parse::<usize>()
                .map_err(|_| format!("invalid CPU index {part:?} in cpulist"))?;
            if cpu > MAX_CPU_ID {
                return Err(format!("CPU index {cpu} exceeds {MAX_CPU_ID}"));
            }
            cpus.push(cpu);
        }
    }
    cpus.sort_unstable();
    cpus.dedup();
    Ok(cpus)
}

/// Parse Linux sysfs `numa_node` contents; returns `None` for negative/unknown (`-1`).
pub(crate) fn parse_numa_node(raw: &str) -> Option<usize> {
    let parsed = raw.trim().parse::<i32>().ok()?;
    (parsed >= 0).then_some(parsed as usize)
}

/// Compute the sorted intersection of two CPU sets while preserving allowed CPU limits.
pub(crate) fn intersect_cpu_sets(preferred: &[usize], allowed: &[usize]) -> Vec<usize> {
    let mut out = Vec::new();
    for &cpu in preferred {
        if allowed.contains(&cpu) && !out.contains(&cpu) {
            out.push(cpu);
        }
    }
    out.sort_unstable();
    out
}

#[cfg(target_os = "linux")]
mod linux {
    use super::*;
    use std::ffi::CStr;

    struct IfAddrsGuard(*mut libc::ifaddrs);
    impl Drop for IfAddrsGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { libc::freeifaddrs(self.0) };
            }
        }
    }

    pub(crate) fn resolve_net_iface_for_ip(ip: IpAddr) -> Option<String> {
        let mut head: *mut libc::ifaddrs = std::ptr::null_mut();
        if unsafe { libc::getifaddrs(&mut head) } != 0 || head.is_null() {
            return None;
        }
        let _guard = IfAddrsGuard(head);
        let mut cur = head;
        while !cur.is_null() {
            let ifa = unsafe { &*cur };
            cur = ifa.ifa_next;
            if ifa.ifa_addr.is_null() || ifa.ifa_name.is_null() {
                continue;
            }
            let family = unsafe { (*ifa.ifa_addr).sa_family } as libc::c_int;
            let matched = match (ip, family) {
                (IpAddr::V4(target), libc::AF_INET) => {
                    let sin = unsafe { &*(ifa.ifa_addr as *const libc::sockaddr_in) };
                    let addr = std::net::Ipv4Addr::from(u32::from_be(sin.sin_addr.s_addr));
                    addr == target
                }
                (IpAddr::V6(target), libc::AF_INET6) => {
                    let sin6 = unsafe { &*(ifa.ifa_addr as *const libc::sockaddr_in6) };
                    let addr = std::net::Ipv6Addr::from(sin6.sin6_addr.s6_addr);
                    addr == target
                }
                _ => false,
            };
            if matched {
                return Some(
                    unsafe { CStr::from_ptr(ifa.ifa_name) }
                        .to_string_lossy()
                        .into_owned(),
                );
            }
        }
        None
    }

    pub(crate) fn sysfs_net_numa_node(iface: &str) -> Option<usize> {
        let path = format!("/sys/class/net/{iface}/device/numa_node");
        let raw = std::fs::read_to_string(path).ok()?;
        parse_numa_node(&raw)
    }

    pub(crate) fn sysfs_ib_numa_node(dev: &str) -> Option<usize> {
        let path = format!("/sys/class/infiniband/{dev}/device/numa_node");
        let raw = std::fs::read_to_string(path).ok()?;
        parse_numa_node(&raw)
    }

    pub(crate) fn sysfs_numa_cpulist(node: usize) -> Option<Vec<usize>> {
        let path = format!("/sys/devices/system/node/node{node}/cpulist");
        let raw = std::fs::read_to_string(path).ok()?;
        parse_cpulist(&raw).ok()
    }

    pub(crate) fn current_thread_allowed_cpus() -> Option<Vec<usize>> {
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) != 0 {
                return None;
            }
            let mut out = Vec::new();
            for cpu in 0..libc::CPU_SETSIZE as usize {
                if libc::CPU_ISSET(cpu, &set) {
                    out.push(cpu);
                }
            }
            Some(out)
        }
    }

    pub(crate) fn pin_current_thread_to_cpus(cpus: &[usize]) -> std::io::Result<()> {
        if cpus.is_empty() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "cannot pin thread to empty CPU set",
            ));
        }
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            libc::CPU_ZERO(&mut set);
            let mut added = 0usize;
            for &cpu in cpus {
                if cpu < libc::CPU_SETSIZE as usize {
                    libc::CPU_SET(cpu, &mut set);
                    added += 1;
                }
            }
            if added == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "no CPUs within libc::CPU_SETSIZE",
                ));
            }
            if libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) != 0 {
                return Err(std::io::Error::last_os_error());
            }
        }
        Ok(())
    }

    pub(crate) fn bind_memory_prefer_numa(ptr: *mut u8, len: usize, node: usize) {
        const MPOL_PREFERRED: libc::c_int = 1;
        const MPOL_MF_MOVE: libc::c_uint = 1 << 1;
        if node >= std::mem::size_of::<libc::c_ulong>() * 8 || len == 0 {
            return;
        }
        let nodemask: libc::c_ulong = 1 << node;
        let maxnode: libc::c_ulong = (std::mem::size_of::<libc::c_ulong>() * 8) as libc::c_ulong;
        unsafe {
            let _ = libc::syscall(
                libc::SYS_mbind,
                ptr as *mut libc::c_void,
                len as libc::size_t,
                MPOL_PREFERRED,
                &nodemask as *const libc::c_ulong,
                maxnode,
                MPOL_MF_MOVE,
            );
        }
    }
}

#[cfg(not(target_os = "linux"))]
mod linux {
    use super::*;
    pub(crate) fn resolve_net_iface_for_ip(_ip: IpAddr) -> Option<String> {
        None
    }
    pub(crate) fn sysfs_net_numa_node(_iface: &str) -> Option<usize> {
        None
    }
    pub(crate) fn sysfs_ib_numa_node(_dev: &str) -> Option<usize> {
        None
    }
    pub(crate) fn sysfs_numa_cpulist(_node: usize) -> Option<Vec<usize>> {
        None
    }
    pub(crate) fn current_thread_allowed_cpus() -> Option<Vec<usize>> {
        None
    }
    pub(crate) fn pin_current_thread_to_cpus(_cpus: &[usize]) -> std::io::Result<()> {
        Ok(())
    }
    pub(crate) fn bind_memory_prefer_numa(_ptr: *mut u8, _len: usize, _node: usize) {}
}

pub(crate) use linux::{
    current_thread_allowed_cpus, pin_current_thread_to_cpus, resolve_net_iface_for_ip,
    sysfs_ib_numa_node, sysfs_net_numa_node, sysfs_numa_cpulist,
};

/// Detect the local NUMA node for the active RoCE HCA(s) or non-loopback network endpoint(s).
pub(crate) fn detect_stage_numa_node(addrs: &[SocketAddr], ib_devs: &[String]) -> Option<usize> {
    for dev in ib_devs {
        if let Some(node) = sysfs_ib_numa_node(dev) {
            return Some(node);
        }
    }
    for addr in addrs {
        if addr.ip().is_loopback() {
            continue;
        }
        if let Some(iface) = resolve_net_iface_for_ip(addr.ip())
            && let Some(node) = sysfs_net_numa_node(&iface)
        {
            return Some(node);
        }
    }
    None
}

/// Pin the current OS thread to CPUs on `node` intersected with current allowed affinity mask.
/// Returns `true` if `sched_setaffinity` succeeded.
pub(crate) fn pin_current_thread_to_numa(node: usize) -> bool {
    let Some(node_cpus) = sysfs_numa_cpulist(node) else {
        return false;
    };
    let target = match current_thread_allowed_cpus() {
        Some(allowed) => intersect_cpu_sets(&node_cpus, &allowed),
        None => node_cpus,
    };
    if target.is_empty() {
        return false;
    }
    pin_current_thread_to_cpus(&target).is_ok()
}

/// Page-aligned, optionally NUMA-preferred and `mlock`-pinned reusable boundary buffer.
///
/// Shrinking logical `len` retains the underlying mapping without zeroing or reallocating.
/// Growing capacity bumps `generation` so downstream CUDA host registrations and RDMA MRs
/// can rebind cleanly.
pub(crate) struct BoundaryBuffer {
    ptr: NonNull<u8>,
    len: usize,
    capacity: usize,
    generation: u64,
    numa_node: Option<usize>,
    mlocked: bool,
}

// SAFETY: `BoundaryBuffer` uniquely owns its anonymous mapping; reads/writes follow Rust borrow rules.
unsafe impl Send for BoundaryBuffer {}
unsafe impl Sync for BoundaryBuffer {}

impl Default for BoundaryBuffer {
    fn default() -> Self {
        Self::new(None)
    }
}

impl Deref for BoundaryBuffer {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl BoundaryBuffer {
    pub(crate) fn new(numa_node: Option<usize>) -> Self {
        Self {
            ptr: NonNull::dangling(),
            len: 0,
            capacity: 0,
            generation: 0,
            numa_node,
            mlocked: false,
        }
    }

    #[cfg_attr(not(feature = "roce"), allow(dead_code))]
    pub(crate) fn set_numa_node(&mut self, numa_node: Option<usize>) {
        self.numa_node = numa_node;
    }

    #[allow(dead_code)]
    pub(crate) fn numa_node(&self) -> Option<usize> {
        self.numa_node
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[cfg(test)]
    pub(crate) fn capacity(&self) -> usize {
        self.capacity
    }

    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }

    #[cfg(test)]
    pub(crate) fn is_mlocked(&self) -> bool {
        self.mlocked
    }

    pub(crate) fn as_ptr(&self) -> *const u8 {
        if self.capacity == 0 {
            std::ptr::null()
        } else {
            self.ptr.as_ptr()
        }
    }

    pub(crate) fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
        }
    }

    #[cfg(test)]
    pub(crate) fn from_slice(data: &[u8]) -> Result<Self> {
        let mut buf = Self::new(None);
        buf.copy_from_slice(data)?;
        Ok(buf)
    }

    pub(crate) fn copy_from_slice(&mut self, src: &[u8]) -> Result<()> {
        self.ensure_capacity(src.len())?;
        if !src.is_empty() {
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), self.ptr.as_ptr(), src.len());
            }
        }
        self.len = src.len();
        Ok(())
    }

    /// Ensure at least `min_bytes` of mapped page-aligned backing capacity, retaining `0..self.len`.
    pub(crate) fn ensure_capacity(&mut self, min_bytes: usize) -> Result<()> {
        if min_bytes <= self.capacity {
            return Ok(());
        }
        let page = crate::os::page_size().max(4096);
        let new_cap = min_bytes
            .checked_add(page - 1)
            .map(|v| (v / page) * page)
            .ok_or_else(|| stage_err("boundary buffer capacity overflow"))?;

        #[cfg(unix)]
        let (new_ptr, mlocked) = {
            let mapped = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    new_cap,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            if mapped == libc::MAP_FAILED {
                return Err(stage_err(format!(
                    "cannot mmap {new_cap}-byte stage boundary buffer: {}",
                    std::io::Error::last_os_error()
                )));
            }
            let raw = mapped as *mut u8;
            if let Some(node) = self.numa_node
                && new_cap >= MIN_NUMA_PIN_BUFFER_BYTES
            {
                linux::bind_memory_prefer_numa(raw, new_cap, node);
            }
            #[cfg(target_os = "linux")]
            if new_cap >= THP_HINT_THRESHOLD_BYTES {
                unsafe {
                    libc::madvise(raw as *mut libc::c_void, new_cap, libc::MADV_HUGEPAGE);
                }
            }
            if self.len > 0 {
                unsafe {
                    std::ptr::copy_nonoverlapping(self.ptr.as_ptr(), raw, self.len);
                }
            }
            // Fault uninitialized pages onto the preferred NUMA node before timed steps.
            let mut offset = (self.len / page) * page;
            if offset < self.len {
                offset = offset.saturating_add(page);
            }
            while offset < new_cap {
                unsafe {
                    std::ptr::write_volatile(raw.add(offset), 0);
                }
                offset += page;
            }
            let locked = if new_cap >= MIN_NUMA_PIN_BUFFER_BYTES {
                unsafe { libc::mlock(raw as *const libc::c_void, new_cap) == 0 }
            } else {
                false
            };
            (
                NonNull::new(raw)
                    .ok_or_else(|| stage_err("mmap returned unexpected null pointer"))?,
                locked,
            )
        };

        #[cfg(not(unix))]
        let (new_ptr, mlocked) = {
            let layout = std::alloc::Layout::from_size_align(new_cap, page)
                .map_err(|e| stage_err(format!("invalid boundary buffer layout: {e}")))?;
            let raw = unsafe { std::alloc::alloc_zeroed(layout) };
            let ptr = NonNull::new(raw)
                .ok_or_else(|| stage_err("cannot allocate stage boundary buffer"))?;
            if self.len > 0 {
                unsafe {
                    std::ptr::copy_nonoverlapping(self.ptr.as_ptr(), ptr.as_ptr(), self.len);
                }
            }
            (ptr, false)
        };

        self.release_mapping();
        self.ptr = new_ptr;
        self.capacity = new_cap;
        self.mlocked = mlocked;
        self.generation = self.generation.wrapping_add(1);
        Ok(())
    }

    /// Ensure logical length is at least `len`, preserving high-water `self.len` and returning
    /// `&mut [..len]` ready to receive payload bytes.
    pub(crate) fn as_mut_for_write(&mut self, len: usize) -> Result<&mut [u8]> {
        self.ensure_capacity(len)?;
        if self.len < len {
            self.len = len;
        }
        if len == 0 {
            Ok(&mut [])
        } else {
            Ok(unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), len) })
        }
    }

    /// Ensure logical length equals `len` after writing bytes externally (e.g., via RDMA WRITE).
    #[cfg_attr(not(feature = "roce"), allow(dead_code))]
    pub(crate) fn commit_external_len(&mut self, len: usize) -> Result<()> {
        if len > self.capacity {
            return Err(stage_err(format!(
                "external boundary length {len} exceeds buffer capacity {}",
                self.capacity
            )));
        }
        if self.len < len {
            self.len = len;
        }
        Ok(())
    }

    fn release_mapping(&mut self) {
        if self.capacity == 0 {
            return;
        }
        #[cfg(unix)]
        unsafe {
            if self.mlocked {
                let _ = libc::munlock(self.ptr.as_ptr() as *const libc::c_void, self.capacity);
            }
            let _ = libc::munmap(self.ptr.as_ptr() as *mut libc::c_void, self.capacity);
        }
        #[cfg(not(unix))]
        unsafe {
            let page = crate::os::page_size().max(4096);
            if let Ok(layout) = std::alloc::Layout::from_size_align(self.capacity, page) {
                std::alloc::dealloc(self.ptr.as_ptr(), layout);
            }
        }
        self.ptr = NonNull::dangling();
        self.capacity = 0;
        self.mlocked = false;
    }
}

impl Drop for BoundaryBuffer {
    fn drop(&mut self) {
        self.release_mapping();
        self.len = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_cpulist_expands_ranges_and_rejects_malformed() {
        assert_eq!(parse_cpulist("48-51\n").unwrap(), vec![48, 49, 50, 51]);
        assert_eq!(
            parse_cpulist("8-10, 0-2, 9, 16").unwrap(),
            vec![0, 1, 2, 8, 9, 10, 16]
        );
        assert!(parse_cpulist("").is_err());
        assert!(parse_cpulist("5-2").is_err());
        assert!(parse_cpulist("0,,1").is_err());
        assert!(parse_cpulist("abc").is_err());
    }

    #[test]
    fn parse_numa_node_handles_valid_and_negative_ids() {
        assert_eq!(parse_numa_node("1\n"), Some(1));
        assert_eq!(parse_numa_node("0"), Some(0));
        assert_eq!(parse_numa_node("-1\n"), None);
        assert_eq!(parse_numa_node(""), None);
    }

    #[test]
    fn intersect_cpu_sets_respects_cgroup_limits() {
        let node1: Vec<usize> = (48..96).collect();
        let allowed = vec![0, 1, 48, 49, 64, 96];
        assert_eq!(intersect_cpu_sets(&node1, &allowed), vec![48, 49, 64]);
        assert!(intersect_cpu_sets(&node1, &[0, 1, 2, 3]).is_empty());
    }

    #[test]
    fn boundary_buffer_is_page_aligned_preserves_prefix_and_bumps_generation() {
        let page = crate::os::page_size().max(4096);
        let mut buf = BoundaryBuffer::new(None);
        assert!(buf.is_empty());
        assert_eq!(buf.capacity(), 0);
        assert_eq!(buf.generation(), 0);

        {
            let slice = buf.as_mut_for_write(4096).unwrap();
            slice[0] = 0xaa;
            slice[4095] = 0x55;
        }
        let gen1 = buf.generation();
        assert_eq!(gen1, 1);
        assert_eq!(buf.len(), 4096);
        assert!(buf.capacity() >= 4096);
        assert_eq!((buf.as_ptr() as usize) % page, 0);

        let ptr1 = buf.as_ptr();
        {
            let small = buf.as_mut_for_write(32).unwrap();
            assert_eq!(small.len(), 32);
            small[0] = 0xbb;
        }
        assert_eq!(buf.generation(), gen1);
        assert_eq!(buf.as_ptr(), ptr1);
        assert_eq!(buf.len(), 4096);
        assert_eq!(buf[4095], 0x55);

        let big_len = page * 32;
        let big = buf.as_mut_for_write(big_len).unwrap();
        assert_eq!(big[0], 0xbb);
        assert_eq!(big[4095], 0x55);
        assert_eq!(buf.generation(), 2);
        assert_eq!((buf.as_ptr() as usize) % page, 0);
        let _ = buf.is_mlocked();
    }

    #[test]
    fn linux_sysfs_and_affinity_helpers_are_safe_on_loopback() {
        let lo = IpAddr::V4(std::net::Ipv4Addr::LOCALHOST);
        let _ = resolve_net_iface_for_ip(lo);
        assert_eq!(sysfs_net_numa_node("lo"), None);
        assert_eq!(
            detect_stage_numa_node(&["127.0.0.1:19924".parse().unwrap()], &[]),
            None
        );
        if let Some(allowed) = current_thread_allowed_cpus() {
            assert!(!allowed.is_empty());
        }
    }
}
