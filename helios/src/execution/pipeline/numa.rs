/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! NUMA topology discovery, NIC/worker thread affinity, and page-aligned host buffers.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use super::p2p::HostRegHandle;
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
            let Some(addr) = sockaddr_to_ip(ifa.ifa_addr) else {
                continue;
            };
            if addr == ip {
                return Some(
                    unsafe { CStr::from_ptr(ifa.ifa_name) }
                        .to_string_lossy()
                        .into_owned(),
                );
            }
        }
        None
    }

    pub(crate) fn resolve_net_iface_entries() -> Vec<(String, IpAddr, Option<IpAddr>)> {
        let mut head: *mut libc::ifaddrs = std::ptr::null_mut();
        if unsafe { libc::getifaddrs(&mut head) } != 0 || head.is_null() {
            return Vec::new();
        }
        let _guard = IfAddrsGuard(head);
        let mut out = Vec::new();
        let mut cur = head;
        while !cur.is_null() {
            let ifa = unsafe { &*cur };
            cur = ifa.ifa_next;
            if ifa.ifa_addr.is_null() || ifa.ifa_name.is_null() {
                continue;
            }
            let Some(addr) = sockaddr_to_ip(ifa.ifa_addr) else {
                continue;
            };
            let mask = if ifa.ifa_netmask.is_null() {
                None
            } else {
                sockaddr_to_ip(ifa.ifa_netmask)
            };
            let name = unsafe { CStr::from_ptr(ifa.ifa_name) }
                .to_string_lossy()
                .into_owned();
            out.push((name, addr, mask));
        }
        out
    }

    unsafe fn sockaddr_to_ip_inner(sa: *const libc::sockaddr) -> Option<IpAddr> {
        let family = unsafe { (*sa).sa_family } as libc::c_int;
        match family {
            libc::AF_INET => {
                let sin = unsafe { &*(sa as *const libc::sockaddr_in) };
                Some(IpAddr::V4(Ipv4Addr::from(u32::from_be(sin.sin_addr.s_addr))))
            }
            libc::AF_INET6 => {
                let sin6 = unsafe { &*(sa as *const libc::sockaddr_in6) };
                Some(IpAddr::V6(Ipv6Addr::from(sin6.sin6_addr.s6_addr)))
            }
            _ => None,
        }
    }

    fn sockaddr_to_ip(sa: *const libc::sockaddr) -> Option<IpAddr> {
        unsafe { sockaddr_to_ip_inner(sa) }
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

    pub(crate) fn bind_memory_prefer_numa(ptr: *mut u8, len: usize, node: usize) -> bool {
        const MPOL_PREFERRED: libc::c_int = 1;
        const MPOL_MF_MOVE: libc::c_uint = 1 << 1;
        if node >= std::mem::size_of::<libc::c_ulong>() * 8 || len == 0 {
            return false;
        }
        let nodemask: libc::c_ulong = 1 << node;
        let maxnode: libc::c_ulong = (std::mem::size_of::<libc::c_ulong>() * 8) as libc::c_ulong;
        unsafe {
            libc::syscall(
                libc::SYS_mbind,
                ptr as *mut libc::c_void,
                len as libc::size_t,
                MPOL_PREFERRED,
                &nodemask as *const libc::c_ulong,
                maxnode,
                MPOL_MF_MOVE,
            ) == 0
        }
    }
}

#[cfg(not(target_os = "linux"))]
mod linux {
    use super::*;
    pub(crate) fn resolve_net_iface_for_ip(_ip: IpAddr) -> Option<String> {
        None
    }
    pub(crate) fn resolve_net_iface_entries() -> Vec<(String, IpAddr, Option<IpAddr>)> {
        Vec::new()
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
    pub(crate) fn bind_memory_prefer_numa(_ptr: *mut u8, _len: usize, _node: usize) -> bool {
        false
    }
}

pub(crate) use linux::{
    current_thread_allowed_cpus, pin_current_thread_to_cpus, resolve_net_iface_entries,
    resolve_net_iface_for_ip, sysfs_ib_numa_node, sysfs_net_numa_node, sysfs_numa_cpulist,
};

pub(crate) fn ip_in_subnet(candidate: IpAddr, iface_ip: IpAddr, mask: IpAddr) -> bool {
    match (candidate, iface_ip, mask) {
        (IpAddr::V4(c), IpAddr::V4(a), IpAddr::V4(m)) => {
            let m = u32::from(m);
            (u32::from(c) & m) == (u32::from(a) & m)
        }
        (IpAddr::V6(c), IpAddr::V6(a), IpAddr::V6(m)) => {
            let m = u128::from(m);
            (u128::from(c) & m) == (u128::from(a) & m)
        }
        _ => false,
    }
}

/// Detect the local NUMA node for one specific local IP or matching L2 subnet peer IP.
pub(crate) fn detect_ip_numa_node(ip: IpAddr) -> Option<usize> {
    if ip.is_loopback() || ip.is_unspecified() {
        return None;
    }
    if let Some(iface) = resolve_net_iface_for_ip(ip)
        && let Some(node) = sysfs_net_numa_node(&iface)
    {
        return Some(node);
    }
    for (iface, iface_ip, mask) in resolve_net_iface_entries() {
        if iface_ip.is_loopback() {
            continue;
        }
        if let Some(mask) = mask
            && ip_in_subnet(ip, iface_ip, mask)
            && let Some(node) = sysfs_net_numa_node(&iface)
        {
            return Some(node);
        }
    }
    None
}

/// Detect the local NUMA node for the active RoCE HCA(s) or non-loopback network endpoint(s).
pub(crate) fn detect_stage_numa_node(addrs: &[SocketAddr], ib_devs: &[String]) -> Option<usize> {
    for dev in ib_devs {
        if let Some(node) = sysfs_ib_numa_node(dev) {
            return Some(node);
        }
    }
    for addr in addrs {
        if let Some(node) = detect_ip_numa_node(addr.ip()) {
            return Some(node);
        }
    }
    None
}

/// Compute the target CPU list for `node` intersected with `base_allowed` (or the current
/// thread's allowed mask when `base_allowed` is `None`).
pub(crate) fn target_cpus_for_numa(
    node: usize,
    base_allowed: Option<&[usize]>,
) -> Option<Vec<usize>> {
    let node_cpus = sysfs_numa_cpulist(node)?;
    let target = match base_allowed {
        Some(allowed) => intersect_cpu_sets(&node_cpus, allowed),
        None => match current_thread_allowed_cpus() {
            Some(allowed) => intersect_cpu_sets(&node_cpus, &allowed),
            None => node_cpus,
        },
    };
    (!target.is_empty()).then_some(target)
}

/// Pin the current OS thread to CPUs on `node` intersected with `base_allowed` (or current
/// allowed affinity mask when `base_allowed` is `None`). Returns `true` if `sched_setaffinity`
/// succeeded.
pub(crate) fn pin_current_thread_to_numa_with_allowed(
    node: usize,
    base_allowed: Option<&[usize]>,
) -> bool {
    let Some(target) = target_cpus_for_numa(node, base_allowed) else {
        return false;
    };
    pin_current_thread_to_cpus(&target).is_ok()
}

/// Pin the current OS thread to CPUs on `node` intersected with current allowed affinity mask.
/// Returns `true` if `sched_setaffinity` succeeded.
pub(crate) fn pin_current_thread_to_numa(node: usize) -> bool {
    pin_current_thread_to_numa_with_allowed(node, None)
}

/// Page-aligned, optionally NUMA-preferred and `mlock`-pinned reusable boundary buffer.
///
/// Shrinking logical `len` retains the underlying mapping without zeroing or reallocating.
/// Growing capacity bumps `generation` so downstream CUDA host registrations and RDMA MRs
/// can rebind cleanly.
/// CUDA host memory registration bound to the lifetime of one [`MappedSlab`].
#[derive(Debug)]
pub(crate) struct SlabHostReg {
    pub(crate) ops_id: u64,
    pub(crate) addr: usize,
    pub(crate) capacity: usize,
    pub(crate) generation: u64,
    pub(crate) handle: HostRegHandle,
}

#[derive(Debug, Default)]
struct SlabHostRegSlot {
    reg: Option<SlabHostReg>,
    unconfirmed: bool,
}

/// Reference-counted owner for a page-aligned anonymous mapping and any bound CUDA host registration.
///
/// Unregistering CUDA host memory happens in `Drop` strictly before `munlock`/`munmap`. If host
/// unregistration returns an error, `MappedSlab` skips `munlock`/`munmap` and leaks the mapping
/// safely until process exit so CUDA never observes an unmapped or reused virtual address (R02).
#[derive(Debug)]
pub(crate) struct MappedSlab {
    ptr: NonNull<u8>,
    capacity: usize,
    generation: u64,
    mlocked: bool,
    host_reg: Mutex<SlabHostRegSlot>,
    #[cfg(test)]
    unmapped_flag: Mutex<Option<Arc<std::sync::atomic::AtomicBool>>>,
}

// SAFETY: `MappedSlab` owns its immutable virtual mapping for its entire lifetime and synchronizes
// host registration attachment via `Mutex`.
unsafe impl Send for MappedSlab {}
unsafe impl Sync for MappedSlab {}

impl MappedSlab {
    pub(crate) fn capacity(&self) -> usize {
        self.capacity
    }

    #[allow(dead_code)]
    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }

    #[cfg_attr(not(any(feature = "roce", test)), allow(dead_code))]
    pub(crate) fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    #[cfg(test)]
    pub(crate) fn set_unmapped_flag(&self, flag: Arc<std::sync::atomic::AtomicBool>) {
        *self
            .unmapped_flag
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(flag);
    }

    pub(crate) fn ensure_host_registered<F>(&self, ops_id: u64, register_fn: F) -> Result<()>
    where
        F: FnOnce(*const u8, usize) -> Result<HostRegHandle>,
    {
        let addr = self.ptr.as_ptr() as usize;
        let capacity = self.capacity;
        let generation = self.generation;
        let mut guard = self
            .host_reg
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if guard.unconfirmed {
            return Err(stage_err(format!(
                "retaining mapping at {addr:#x} ({capacity} bytes) after failed CUDA host unregistration"
            )));
        }
        if let Some(existing) = guard.reg.as_ref()
            && existing.ops_id == ops_id
            && existing.addr == addr
            && existing.capacity == capacity
            && existing.generation == generation
        {
            return Ok(());
        }
        // Always unregister any stale registration before installing a new one; on failure retain
        // the mapping (`unconfirmed = true`) and refuse reuse (R02).
        if let Some(stale) = guard.reg.take()
            && let Err(err) = stale.handle.try_unregister()
        {
            guard.unconfirmed = true;
            return Err(err);
        }
        let handle = register_fn(self.ptr.as_ptr(), capacity)?;
        guard.reg = Some(SlabHostReg {
            ops_id,
            addr,
            capacity,
            generation,
            handle,
        });
        Ok(())
    }
}

impl Drop for MappedSlab {
    fn drop(&mut self) {
        // Always unregister CUDA host memory strictly BEFORE munlock/munmap; if unregistration
        // fails or is already unconfirmed, retain the raw mapping safely until process exit (R02).
        let slot = self
            .host_reg
            .get_mut()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if slot.unconfirmed {
            eprintln!(
                "warning: retaining mapped stage boundary slab at {:p} ({} bytes) due to unconfirmed CUDA host unregistration",
                self.ptr.as_ptr(),
                self.capacity
            );
            return;
        }
        if let Some(stale) = slot.reg.take()
            && let Err(err) = stale.handle.try_unregister()
        {
            slot.unconfirmed = true;
            eprintln!(
                "warning: cannot unregister CUDA host memory at {:p} ({} bytes): {err}; retaining host mapping",
                self.ptr.as_ptr(),
                self.capacity
            );
            return;
        }
        release_raw_mapping(self.ptr, self.capacity, self.mlocked);
        #[cfg(test)]
        if let Some(flag) = self
            .unmapped_flag
            .get_mut()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .as_ref()
        {
            flag.store(true, std::sync::atomic::Ordering::Release);
        }
    }
}

fn release_raw_mapping(ptr: NonNull<u8>, capacity: usize, mlocked: bool) {
    if capacity == 0 {
        return;
    }
    #[cfg(unix)]
    unsafe {
        if mlocked {
            let _ = libc::munlock(ptr.as_ptr() as *const libc::c_void, capacity);
        }
        let _ = libc::munmap(ptr.as_ptr() as *mut libc::c_void, capacity);
    }
    #[cfg(not(unix))]
    unsafe {
        let page = crate::os::page_size().max(4096);
        if let Ok(layout) = std::alloc::Layout::from_size_align(capacity, page) {
            std::alloc::dealloc(ptr.as_ptr(), layout);
        }
    }
}

/// Page-aligned, optionally NUMA-preferred and `mlock`-pinned reusable boundary buffer.
///
/// Shrinking logical `len` retains the underlying [`MappedSlab`] without zeroing or reallocating.
/// Growing capacity replaces the slab with an incremented `generation`, dropping any old CUDA
/// host registration strictly before unmapping the old backing pages.
#[derive(Debug)]
pub(crate) struct BoundaryBuffer {
    slab: Option<Arc<MappedSlab>>,
    len: usize,
    generation: u64,
    numa_node: Option<usize>,
}

// SAFETY: `BoundaryBuffer` owns an `Arc<MappedSlab>`; reads/writes follow Rust borrow rules.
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
            slab: None,
            len: 0,
            generation: 0,
            numa_node,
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

    pub(crate) fn capacity(&self) -> usize {
        self.slab.as_ref().map_or(0, |s| s.capacity)
    }

    #[allow(dead_code)]
    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }

    pub(crate) fn slab(&self) -> Option<&Arc<MappedSlab>> {
        self.slab.as_ref()
    }

    /// Release any speculative backing slab (for example when RDMA falls back to TCP).
    #[cfg_attr(not(feature = "roce"), allow(dead_code))]
    pub(crate) fn release_speculative(&mut self) {
        self.len = 0;
        self.slab = None;
    }

    #[cfg(test)]
    pub(crate) fn is_mlocked(&self) -> bool {
        self.slab.as_ref().is_some_and(|s| s.mlocked)
    }

    #[cfg_attr(not(any(feature = "roce", test)), allow(dead_code))]
    pub(crate) fn as_ptr(&self) -> *const u8 {
        self.slab
            .as_ref()
            .map_or(std::ptr::null(), |s| s.ptr.as_ptr())
    }

    pub(crate) fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else if let Some(slab) = self.slab.as_ref() {
            unsafe { std::slice::from_raw_parts(slab.ptr.as_ptr(), self.len) }
        } else {
            &[]
        }
    }

    #[cfg(test)]
    pub(crate) fn from_slice(data: &[u8]) -> Result<Self> {
        let mut buf = Self::new(None);
        buf.copy_from_slice(data)?;
        Ok(buf)
    }

    /// Copy `src` into the already-allocated slab without growing or replacing the backing
    /// mapping (fails cleanly if `src.len() > self.capacity()`, R14).
    #[cfg_attr(not(feature = "roce"), allow(dead_code))]
    pub(crate) fn copy_into_existing(&mut self, src: &[u8]) -> Result<()> {
        if src.len() > self.capacity() {
            return Err(stage_err(format!(
                "boundary length {} exceeds pre-allocated slab capacity {}",
                src.len(),
                self.capacity()
            )));
        }
        if !src.is_empty()
            && let Some(slab) = self.slab.as_ref()
        {
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), slab.ptr.as_ptr(), src.len());
            }
        }
        self.len = src.len();
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn copy_from_slice(&mut self, src: &[u8]) -> Result<()> {
        self.ensure_capacity(src.len())?;
        self.copy_into_existing(src)
    }

    /// Ensure at least `min_bytes` of mapped page-aligned backing capacity, retaining `0..self.len`.
    pub(crate) fn ensure_capacity(&mut self, min_bytes: usize) -> Result<()> {
        if min_bytes <= self.capacity() {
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
            struct AffinityRestoreGuard(Option<Vec<usize>>);
            impl Drop for AffinityRestoreGuard {
                fn drop(&mut self) {
                    if let Some(cpus) = self.0.take() {
                        let _ = linux::pin_current_thread_to_cpus(&cpus);
                    }
                }
            }
            let raw = mapped as *mut u8;
            let mut _affinity_guard = AffinityRestoreGuard(None);
            if let Some(node) = self.numa_node
                && new_cap >= MIN_NUMA_PIN_BUFFER_BYTES
                && !linux::bind_memory_prefer_numa(raw, new_cap, node)
            {
                // Container seccomp may reject `mbind` with `EPERM`; fall back to Linux
                // first-touch placement by pinning this thread to `node`'s CPUs while
                // faulting and locking the slab, then restoring the original mask on drop.
                if let Some(orig) = linux::current_thread_allowed_cpus()
                    && pin_current_thread_to_numa_with_allowed(node, Some(&orig))
                {
                    _affinity_guard.0 = Some(orig);
                }
            }
            #[cfg(target_os = "linux")]
            if new_cap >= THP_HINT_THRESHOLD_BYTES {
                unsafe {
                    libc::madvise(raw as *mut libc::c_void, new_cap, libc::MADV_HUGEPAGE);
                }
            }
            if self.len > 0
                && let Some(old_slab) = self.slab.as_ref()
            {
                unsafe {
                    std::ptr::copy_nonoverlapping(old_slab.ptr.as_ptr(), raw, self.len);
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
            if self.len > 0
                && let Some(old_slab) = self.slab.as_ref()
            {
                unsafe {
                    std::ptr::copy_nonoverlapping(old_slab.ptr.as_ptr(), ptr.as_ptr(), self.len);
                }
            }
            (ptr, false)
        };

        let next_gen = self.generation.wrapping_add(1);
        let new_slab = Arc::new(MappedSlab {
            ptr: new_ptr,
            capacity: new_cap,
            generation: next_gen,
            mlocked,
            host_reg: Mutex::new(SlabHostRegSlot::default()),
            #[cfg(test)]
            unmapped_flag: Mutex::new(None),
        });
        // Dropping `old_slab` runs `MappedSlab::drop`, which unregisters CUDA host memory
        // strictly before `munlock`/`munmap`.
        let old_slab = self.slab.replace(new_slab);
        drop(old_slab);
        self.generation = next_gen;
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
            let slab = self
                .slab
                .as_ref()
                .ok_or_else(|| stage_err("missing mapped slab after capacity allocation"))?;
            Ok(unsafe { std::slice::from_raw_parts_mut(slab.ptr.as_ptr(), len) })
        }
    }

    /// Ensure logical length equals `len` after writing bytes externally (e.g., via RDMA WRITE).
    #[cfg_attr(not(feature = "roce"), allow(dead_code))]
    pub(crate) fn commit_external_len(&mut self, len: usize) -> Result<()> {
        if len > self.capacity() {
            return Err(stage_err(format!(
                "external boundary length {len} exceeds buffer capacity {}",
                self.capacity()
            )));
        }
        if self.len < len {
            self.len = len;
        }
        Ok(())
    }
}

impl Drop for BoundaryBuffer {
    fn drop(&mut self) {
        self.slab = None;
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

    #[test]
    fn copy_into_existing_rejects_oversize_without_growing_slab() {
        let mut buf = BoundaryBuffer::new(None);
        buf.ensure_capacity(4096).unwrap();
        let ptr_before = buf.as_ptr();
        let cap_before = buf.capacity();
        let gen_before = buf.generation();

        buf.copy_into_existing(&vec![0x42u8; 256]).unwrap();
        assert_eq!(buf.len(), 256);
        assert_eq!(buf.as_ptr(), ptr_before);
        assert_eq!(buf.generation(), gen_before);

        let err = buf.copy_into_existing(&vec![0x99u8; cap_before + 1]).unwrap_err();
        assert!(err.to_string().contains("exceeds pre-allocated slab capacity"));
        assert_eq!(buf.as_ptr(), ptr_before);
        assert_eq!(buf.capacity(), cap_before);
        assert_eq!(buf.generation(), gen_before);
        assert_eq!(buf.len(), 256);
    }

    #[test]
    fn target_cpus_for_numa_preserves_multi_node_base_mask() {
        let node0: Vec<usize> = (0..48).collect();
        let node1: Vec<usize> = (48..96).collect();
        let both: Vec<usize> = (0..96).collect();
        assert!(intersect_cpu_sets(&node1, &node0).is_empty());
        assert_eq!(intersect_cpu_sets(&node1, &both), node1);
        if let (Some(n0), Some(n1)) = (sysfs_numa_cpulist(0), sysfs_numa_cpulist(1)) {
            let mut combined = n0.clone();
            combined.extend_from_slice(&n1);
            assert!(target_cpus_for_numa(1, Some(&n0)).is_none());
            assert_eq!(target_cpus_for_numa(1, Some(&combined)).unwrap(), n1);
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn boundary_buffer_numa_pin_restores_calling_thread_affinity() {
        let before = current_thread_allowed_cpus().expect("allowed cpu mask");
        let mut buf = BoundaryBuffer::new(Some(0));
        buf.ensure_capacity(MIN_NUMA_PIN_BUFFER_BYTES).unwrap();
        let after = current_thread_allowed_cpus().expect("allowed cpu mask");
        assert_eq!(after, before);
        assert!(buf.capacity() >= MIN_NUMA_PIN_BUFFER_BYTES);
    }
}
