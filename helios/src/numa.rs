/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Best-effort Linux NUMA thread affinity and memory placement helpers for
//! multi-socket hosts (e.g. dual-socket 4+4 EPYC TP8).
//!
//! Every operation is strictly fail-soft: on non-Linux hosts, single-socket or
//! non-NUMA systems, or containers where sysfs/syscalls are restricted, calls
//! log at most one warning per node and leave scheduling untouched.

/// Parse a Linux sysfs CPU list such as `"0-31,64-95\n"` into sorted,
/// deduplicated logical CPU indices.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn parse_cpulist(text: &str) -> std::result::Result<Vec<usize>, String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let mut cpus = Vec::new();
    for part in trimmed.split(',') {
        let part = part.trim();
        if part.is_empty() {
            return Err(format!("empty entry in cpulist {text:?}"));
        }
        if let Some((start_str, end_str)) = part.split_once('-') {
            let start: usize = start_str
                .trim()
                .parse()
                .map_err(|e| format!("invalid cpulist range start {part:?}: {e}"))?;
            let end: usize = end_str
                .trim()
                .parse()
                .map_err(|e| format!("invalid cpulist range end {part:?}: {e}"))?;
            if end < start {
                return Err(format!("descending cpulist range {part:?}"));
            }
            if end - start > 65_536 {
                return Err(format!("cpulist range too large: {part:?}"));
            }
            cpus.extend(start..=end);
        } else {
            let cpu: usize = part
                .parse()
                .map_err(|e| format!("invalid cpulist entry {part:?}: {e}"))?;
            cpus.push(cpu);
        }
    }
    cpus.sort_unstable();
    cpus.dedup();
    Ok(cpus)
}

#[cfg(target_os = "linux")]
static INITIAL_AFFINITY: std::sync::OnceLock<Option<libc::cpu_set_t>> =
    std::sync::OnceLock::new();

#[cfg(target_os = "linux")]
fn initial_process_affinity() -> Option<libc::cpu_set_t> {
    *INITIAL_AFFINITY.get_or_init(|| {
        // Derive the process-initial mask from `eos::allowed_cpus()` so NUMA
        // intersection never observes a thread mask already narrowed by
        // `prefer_high_capacity_cpus()` or single-CPU worker pinning.
        let allowed = crate::os::allowed_cpus();
        let max_cpu =
            (std::mem::size_of::<libc::cpu_set_t>() * 8).min(libc::CPU_SETSIZE as usize);
        let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        // SAFETY: `set` is a valid mutable `libc::cpu_set_t` and every `cpu` is bounds-checked.
        unsafe { libc::CPU_ZERO(&mut set) };
        let mut count = 0usize;
        for &cpu in allowed {
            if cpu < max_cpu {
                unsafe { libc::CPU_SET(cpu, &mut set) };
                count += 1;
            }
        }
        (count > 0).then_some(set)
    })
}

#[cfg(target_os = "linux")]
fn warn_once(key: String, message: &str) {
    use std::collections::BTreeSet;
    use std::sync::{Mutex, OnceLock};

    static WARNED: OnceLock<Mutex<BTreeSet<String>>> = OnceLock::new();
    let set = WARNED.get_or_init(|| Mutex::new(BTreeSet::new()));
    if set
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(key)
    {
        eprintln!("[flare] warning: {message}");
    }
}

#[cfg(target_os = "linux")]
#[derive(Clone)]
struct NodeAffinity {
    set: libc::cpu_set_t,
    cpus: Vec<usize>,
}

#[cfg(target_os = "linux")]
fn load_node_affinity(node: u32) -> Option<NodeAffinity> {
    let allowed = initial_process_affinity();
    let path = format!("/sys/devices/system/node/node{node}/cpulist");
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(error) => {
            warn_once(
                format!("cpulist-read-{node}"),
                &format!("cannot read {path} for NUMA pinning: {error}; leaving thread unpinned"),
            );
            return None;
        }
    };
    let parsed_cpus = match parse_cpulist(&text) {
        Ok(cpus) => cpus,
        Err(error) => {
            warn_once(
                format!("cpulist-parse-{node}"),
                &format!("cannot parse {path} for NUMA pinning: {error}; leaving thread unpinned"),
            );
            return None;
        }
    };
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    // SAFETY: `set` is a valid mutable `libc::cpu_set_t` and every `cpu` is bounds-checked
    // against `libc::CPU_SETSIZE`.
    unsafe { libc::CPU_ZERO(&mut set) };
    let max_cpu =
        (std::mem::size_of::<libc::cpu_set_t>() * 8).min(libc::CPU_SETSIZE as usize);
    let mut cpus = Vec::with_capacity(parsed_cpus.len());
    for cpu in parsed_cpus {
        if cpu >= max_cpu {
            continue;
        }
        if let Some(allowed) = allowed.as_ref() {
            if !unsafe { libc::CPU_ISSET(cpu, allowed) } {
                continue;
            }
        }
        unsafe { libc::CPU_SET(cpu, &mut set) };
        cpus.push(cpu);
    }
    if cpus.is_empty() {
        warn_once(
            format!("cpulist-empty-{node}"),
            &format!(
                "NUMA node {node} ({path}) has no CPUs allowed by current process affinity; \
                 leaving thread unpinned"
            ),
        );
        return None;
    }
    Some(NodeAffinity { set, cpus })
}

#[cfg(target_os = "linux")]
fn node_affinity(node: u32) -> Option<NodeAffinity> {
    use std::collections::BTreeMap;
    use std::sync::{Mutex, OnceLock};

    static CACHE: OnceLock<Mutex<BTreeMap<u32, Option<NodeAffinity>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(BTreeMap::new()));
    {
        let guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(cached) = guard.get(&node) {
            return cached.clone();
        }
    }
    let computed = load_node_affinity(node);
    let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
    guard.entry(node).or_insert(computed).clone()
}

/// Host NUMA node closest to CUDA device `device`, or `None` when unavailable.
pub(crate) fn device_numa_node(device: i32) -> Option<u32> {
    #[cfg(target_os = "linux")]
    {
        crate::cuda::host_numa_id(device)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = device;
        None
    }
}

/// Allowed logical CPU count for `node` when NUMA affinity is available on Linux,
/// falling back to `std::thread::available_parallelism()`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn domain_cpu_count(node: Option<u32>) -> usize {
    #[cfg(target_os = "linux")]
    if let Some(node) = node {
        if let Some(affinity) = node_affinity(node) {
            return affinity.cpus.len().max(1);
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = node;
    std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
        .max(1)
}

/// Returns `true` on Linux when `node` maps to a strict non-empty subset of the
/// process's initial allowed CPU set (i.e. a multi-socket NUMA topology where
/// isolating per-socket thread pools or per-socket CPU slots avoids cross-socket
/// interconnects). Single-socket hosts return `false`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn is_strict_numa_subset(node: u32) -> bool {
    #[cfg(target_os = "linux")]
    {
        let Some(affinity) = node_affinity(node) else {
            return false;
        };
        let total_allowed = crate::os::allowed_cpus().len();
        !affinity.cpus.is_empty() && affinity.cpus.len() < total_allowed
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = node;
        false
    }
}

/// Pin the calling thread to `node`'s allowed CPUs on Linux. Returns `true` if
/// `sched_setaffinity` succeeded; fails soft with at most one warning on error.
pub(crate) fn pin_current_thread(node: Option<u32>, label: &str) -> bool {
    #[cfg(target_os = "linux")]
    {
        let Some(node) = node else {
            return false;
        };
        let Some(affinity) = node_affinity(node) else {
            return false;
        };
        // SAFETY: `pid = 0` sets affinity for the calling thread using a validated `cpu_set_t`.
        let rc = unsafe {
            libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &affinity.set)
        };
        if rc != 0 {
            let error = std::io::Error::last_os_error();
            warn_once(
                format!("setaffinity-{node}"),
                &format!(
                    "cannot pin thread {label:?} to NUMA node {node}: {error}; continuing unpinned"
                ),
            );
            return false;
        }
        true
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (node, label);
        false
    }
}

/// Pin the calling thread to a disjoint CPU `slot` strictly inside `node` on
/// multi-socket Linux hosts. Returns `true` if NUMA-local pinning succeeded
/// (single CPU when the node has `>= 8` CPUs and `slot` is in bounds, else the
/// node's full allowed CPU mask); returns `false` on single-socket or non-Linux
/// hosts so callers fall back to `eos::pin_current_thread`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn pin_current_thread_slot_on_node(
    node: Option<u32>,
    slot: usize,
    label: &str,
) -> bool {
    #[cfg(target_os = "linux")]
    {
        let Some(node) = node else {
            return false;
        };
        if !is_strict_numa_subset(node) {
            return false;
        }
        let Some(affinity) = node_affinity(node) else {
            return false;
        };
        let target_set = if affinity.cpus.len() >= 8 {
            if let Some(&cpu) = affinity.cpus.get(slot) {
                let mut single: libc::cpu_set_t = unsafe { std::mem::zeroed() };
                // SAFETY: `cpu` was bounds-checked against `CPU_SETSIZE` in `load_node_affinity`.
                unsafe {
                    libc::CPU_ZERO(&mut single);
                    libc::CPU_SET(cpu, &mut single);
                }
                single
            } else {
                affinity.set
            }
        } else {
            affinity.set
        };
        // SAFETY: `pid = 0` sets affinity for the calling thread using a validated `cpu_set_t`.
        let rc = unsafe {
            libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &target_set)
        };
        if rc != 0 {
            let error = std::io::Error::last_os_error();
            warn_once(
                format!("setaffinity-slot-{node}"),
                &format!(
                    "cannot pin thread {label:?} to NUMA node {node} slot {slot}: {error}; \
                     continuing unpinned"
                ),
            );
            return false;
        }
        true
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (node, slot, label);
        false
    }
}

/// Query CUDA `HOST_NUMA_ID` for `device` and pin the calling thread to that node.
/// Returns `Some(node)` when CUDA reported a NUMA node and pinning succeeded.
pub(crate) fn pin_current_thread_for_device(device: i32, label: &str) -> Option<u32> {
    let node = device_numa_node(device)?;
    pin_current_thread(Some(node), label).then_some(node)
}

/// Restore the calling thread's CPU affinity to the initial unpinned process mask
/// captured before NUMA pinning began (no-op if no pinning has occurred).
pub(crate) fn restore_initial_affinity() {
    #[cfg(target_os = "linux")]
    if let Some(Some(initial)) = INITIAL_AFFINITY.get() {
        // SAFETY: `initial` was constructed from `eos::allowed_cpus()`.
        let _ = unsafe {
            libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), initial)
        };
    }
}

/// RAII guard restoring the calling thread's previous CPU affinity on drop.
pub(crate) struct PinGuard {
    #[cfg(target_os = "linux")]
    previous: Option<libc::cpu_set_t>,
}

impl PinGuard {
    /// Keep the new NUMA affinity permanently when the guarded initialization succeeds.
    pub(crate) fn disarm(&mut self) {
        #[cfg(target_os = "linux")]
        {
            self.previous = None;
        }
    }
}

#[cfg(target_os = "linux")]
impl Drop for PinGuard {
    fn drop(&mut self) {
        if let Some(previous) = self.previous {
            // SAFETY: `previous` was populated by `sched_getaffinity(0, ...)`.
            let _ = unsafe {
                libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &previous)
            };
        }
    }
}

/// Temporarily pin the calling thread to `node` until the returned guard drops.
pub(crate) fn pin_scope(node: Option<u32>, label: &str) -> PinGuard {
    #[cfg(target_os = "linux")]
    {
        let Some(node) = node else {
            return PinGuard { previous: None };
        };
        let _ = initial_process_affinity();
        let mut previous: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        // SAFETY: `pid = 0` queries the calling thread into a properly sized `cpu_set_t`.
        let got_previous = unsafe {
            libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut previous)
        } == 0;
        if pin_current_thread(Some(node), label) && got_previous {
            PinGuard {
                previous: Some(previous),
            }
        } else {
            PinGuard { previous: None }
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (node, label);
        PinGuard {}
    }
}

/// Request `MPOL_PREFERRED` NUMA placement on a freshly mapped anonymous/memfd
/// region before first touch. Strictly fail-soft: logs at most one warning if
/// `mbind` is unavailable or disallowed by container seccomp policy.
#[cfg_attr(not(unix), allow(dead_code))]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn bind_memory_preferred(address: usize, nbytes: usize, node: Option<u32>) {
    #[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        const MPOL_PREFERRED: libc::c_ulong = 1;
        let Some(node) = node else {
            return;
        };
        if address == 0 || nbytes == 0 {
            return;
        }
        let node_idx = node as usize;
        let word_bits = libc::c_ulong::BITS as usize;
        if node_idx >= word_bits {
            return;
        }
        let mask: libc::c_ulong = (1 as libc::c_ulong) << node_idx;
        // Linux `mbind` treats `maxnode - 1` as the bit count in `nodemask`, so
        // `node_idx + 2` covers bit `node_idx` within a single `c_ulong` word.
        let maxnode: libc::c_ulong = (node_idx + 2) as libc::c_ulong;
        // SAFETY: `[address, address + nbytes)` is a live page-aligned mapping;
        // `&mask` points to one valid `c_ulong` word containing bit `node_idx`.
        // Cast every integer argument explicitly to `c_ulong` so variadic
        // `libc::syscall` populates full 64-bit argument registers on LP64.
        let rc = unsafe {
            libc::syscall(
                libc::SYS_mbind,
                address as *mut libc::c_void,
                nbytes as libc::c_ulong,
                MPOL_PREFERRED,
                &mask as *const libc::c_ulong,
                maxnode,
                0 as libc::c_ulong,
            )
        };
        if rc != 0 {
            let error = std::io::Error::last_os_error();
            warn_once(
                format!("mbind-{node}"),
                &format!(
                    "cannot set MPOL_PREFERRED memory policy for NUMA node {node}: {error}; \
                     relying on first-touch thread pinning"
                ),
            );
        }
    }
    #[cfg(not(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64"))))]
    {
        let _ = (address, nbytes, node);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_cpulist_handles_ranges_singles_empty_and_duplicates() {
        assert_eq!(parse_cpulist("").unwrap(), Vec::<usize>::new());
        assert_eq!(parse_cpulist(" \n ").unwrap(), Vec::<usize>::new());
        assert_eq!(parse_cpulist("0\n").unwrap(), vec![0]);
        assert_eq!(
            parse_cpulist("0-3,8-10,2,9\n").unwrap(),
            vec![0, 1, 2, 3, 8, 9, 10]
        );
        let socket0 = parse_cpulist("0-31,64-95\n").unwrap();
        assert_eq!(socket0.len(), 64);
        assert_eq!(socket0[0], 0);
        assert_eq!(socket0[31], 31);
        assert_eq!(socket0[32], 64);
        assert_eq!(socket0[63], 95);

        assert!(parse_cpulist("5-2").is_err());
        assert!(parse_cpulist("0,,2").is_err());
        assert!(parse_cpulist("not-a-cpu").is_err());
        assert!(parse_cpulist("0-999999").is_err());
    }

    #[test]
    fn helpers_fail_soft_when_node_is_absent() {
        assert!(!pin_current_thread(None, "test"));
        assert!(!pin_current_thread_slot_on_node(None, 0, "test"));
        assert!(domain_cpu_count(None) >= 1);
        let mut guard = pin_scope(None, "test");
        guard.disarm();
        bind_memory_preferred(0, 0, None);
        restore_initial_affinity();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn nonexistent_linux_numa_node_fails_soft() {
        assert!(node_affinity(u32::MAX).is_none());
        assert!(!is_strict_numa_subset(u32::MAX));
        assert!(!pin_current_thread(Some(u32::MAX), "test"));
        assert!(!pin_current_thread_slot_on_node(Some(u32::MAX), 0, "test"));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn pin_scope_restores_previous_affinity_on_drop() {
        let handle = std::thread::spawn(|| {
            let mut before: libc::cpu_set_t = unsafe { std::mem::zeroed() };
            assert_eq!(
                unsafe {
                    libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut before)
                },
                0
            );
            let before_cpus = crate::os::decode_cpu_set(&before);
            {
                let _guard = pin_scope(Some(0), "pin-scope-test");
            }
            let mut after: libc::cpu_set_t = unsafe { std::mem::zeroed() };
            assert_eq!(
                unsafe {
                    libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut after)
                },
                0
            );
            assert_eq!(crate::os::decode_cpu_set(&after), before_cpus);
        });
        handle.join().unwrap();
    }
}
