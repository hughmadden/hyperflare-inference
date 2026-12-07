/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Best-effort Linux NUMA thread affinity and memory placement helpers for
//! multi-socket hosts (e.g. 2-socket 4+4 EPYC TP8).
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
        let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        // SAFETY: `pid = 0` queries the calling thread into a properly sized `cpu_set_t`.
        let rc = unsafe {
            libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set)
        };
        (rc == 0).then_some(set)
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
#[derive(Clone, Copy)]
struct NodeAffinity {
    set: libc::cpu_set_t,
    #[cfg(test)]
    cpu_count: usize,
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
    let cpus = match parse_cpulist(&text) {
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
    let max_cpu = libc::CPU_SETSIZE as usize;
    let mut cpu_count = 0usize;
    for cpu in cpus {
        if cpu >= max_cpu {
            continue;
        }
        if let Some(allowed) = allowed.as_ref() {
            if !unsafe { libc::CPU_ISSET(cpu, allowed) } {
                continue;
            }
        }
        unsafe { libc::CPU_SET(cpu, &mut set) };
        cpu_count += 1;
    }
    if cpu_count == 0 {
        warn_once(
            format!("cpulist-empty-{node}"),
            &format!(
                "NUMA node {node} ({path}) has no CPUs allowed by current process affinity; \
                 leaving thread unpinned"
            ),
        );
        return None;
    }
    Some(NodeAffinity {
        set,
        #[cfg(test)]
        cpu_count,
    })
}

#[cfg(target_os = "linux")]
fn node_affinity(node: u32) -> Option<NodeAffinity> {
    use std::collections::BTreeMap;
    use std::sync::{Mutex, OnceLock};

    static CACHE: OnceLock<Mutex<BTreeMap<u32, Option<NodeAffinity>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(BTreeMap::new()));
    {
        let guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&cached) = guard.get(&node) {
            return cached;
        }
    }
    let computed = load_node_affinity(node);
    let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
    *guard.entry(node).or_insert(computed)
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
#[cfg(test)]
pub(crate) fn domain_cpu_count(node: Option<u32>) -> usize {
    #[cfg(target_os = "linux")]
    if let Some(node) = node {
        if let Some(affinity) = node_affinity(node) {
            return affinity.cpu_count.max(1);
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = node;
    std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
        .max(1)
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

/// Restore the calling thread's CPU affinity to the initial unpinned process mask
/// captured before NUMA pinning began (no-op if no pinning has occurred).
#[cfg(test)]
pub(crate) fn restore_initial_affinity() {
    #[cfg(target_os = "linux")]
    if let Some(Some(initial)) = INITIAL_AFFINITY.get() {
        // SAFETY: `initial` was populated by `sched_getaffinity(0, ...)`.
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

/// Safety headroom reserved on a NUMA node before pinning a large Selene / VMM host slab
/// to that socket (`32 GiB`).
pub(crate) const SLAB_NUMA_HEADROOM_BYTES: u64 = 32 << 30;

/// Temporarily pin the calling thread to `node` when `Some(node)`, or temporarily restore
/// the initial unpinned process CPU affinity when `None`, restoring the thread's previous
/// affinity on drop.
pub(crate) fn pin_or_unpin_scope(node: Option<u32>, label: &str) -> PinGuard {
    #[cfg(target_os = "linux")]
    {
        if let Some(target) = node {
            return pin_scope(Some(target), label);
        }
        let Some(initial) = initial_process_affinity() else {
            return PinGuard { previous: None };
        };
        let mut previous: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        // SAFETY: `pid = 0` queries the calling thread into a valid `cpu_set_t`.
        let got_previous = unsafe {
            libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut previous)
        } == 0;
        // SAFETY: `initial` was captured from `sched_getaffinity(0, ...)`.
        let rc = unsafe {
            libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &initial)
        };
        if rc == 0 && got_previous {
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

/// Parse available reclaimable + free RAM (`MemFree + Active(file) + Inactive(file)`)
/// in bytes from Linux `/sys/devices/system/node/node{N}/meminfo` contents.
///
/// Pinned `MappedHost` slabs (`AnonPages`/`Unevictable`) are excluded by construction.
/// Returns `None` if `MemFree` cannot be parsed.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_node_meminfo_available_bytes(text: &str) -> Option<u64> {
    let mut mem_free: Option<u64> = None;
    let mut active_file = 0u64;
    let mut inactive_file = 0u64;
    for line in text.lines() {
        let Some((lhs, rhs)) = line.split_once(':') else {
            continue;
        };
        // Linux per-node meminfo lines look like: `Node 0 MemFree:   8373736 kB`
        let key = lhs.trim();
        let field = key
            .strip_prefix("Node ")
            .and_then(|rest| rest.trim_start().split_once(char::is_whitespace))
            .map(|(_, f)| f.trim())
            .unwrap_or(key);
        let mut parts = rhs.split_whitespace();
        let Some(raw_val) = parts.next() else {
            continue;
        };
        let Ok(val) = raw_val.parse::<u64>() else {
            continue;
        };
        let bytes = match parts.next() {
            Some("kB") | Some("KB") => val.saturating_mul(1024),
            Some("MB") | Some("mB") => val.saturating_mul(1024 * 1024),
            _ => val,
        };
        match field {
            "MemFree" => mem_free = Some(bytes),
            "Active(file)" => active_file = bytes,
            "Inactive(file)" => inactive_file = bytes,
            _ => {}
        }
    }
    Some(
        mem_free?
            .saturating_add(active_file)
            .saturating_add(inactive_file),
    )
}

/// Available host RAM (`MemFree + Active(file) + Inactive(file)`) on Linux NUMA `node`,
/// or `None` when sysfs node meminfo is unavailable.
#[cfg(target_os = "linux")]
pub(crate) fn node_available_bytes(node: u32) -> Option<u64> {
    let path = format!("/sys/devices/system/node/node{node}/meminfo");
    let text = std::fs::read_to_string(&path).ok()?;
    parse_node_meminfo_available_bytes(&text)
}

#[cfg(target_os = "linux")]
pub(crate) fn discover_node_available_bytes() -> Vec<(u32, u64)> {
    let Ok(entries) = std::fs::read_dir("/sys/devices/system/node") else {
        return Vec::new();
    };
    let mut nodes = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(s) = name.to_str() else {
            continue;
        };
        let Some(raw_id) = s.strip_prefix("node") else {
            continue;
        };
        let Ok(node_id) = raw_id.parse::<u32>() else {
            continue;
        };
        if let Some(avail) = node_available_bytes(node_id) {
            nodes.push((node_id, avail));
        }
    }
    nodes.sort_unstable_by_key(|&(id, _)| id);
    nodes
}

/// Pure NUMA placement choice for a large host slab (e.g. Selene prefix cache).
///
/// Prefers `preferred` when its available RAM covers `requested_bytes + headroom_bytes`.
/// Otherwise picks the sibling NUMA node with the most available RAM that fits
/// `requested_bytes + headroom_bytes`, or returns `None` (unpinned / OS-interleaved)
/// when no single NUMA node can hold the slab safely.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn choose_slab_numa_node(
    preferred: u32,
    node_available: &[(u32, u64)],
    requested_bytes: u64,
    headroom_bytes: u64,
) -> Option<u32> {
    let needed = requested_bytes.saturating_add(headroom_bytes);
    let Some(&(_, pref_avail)) = node_available.iter().find(|&&(id, _)| id == preferred) else {
        return Some(preferred);
    };
    if pref_avail >= needed {
        return Some(preferred);
    }
    let best_sibling = node_available
        .iter()
        .copied()
        .filter(|&(id, _)| id != preferred)
        .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)));
    match best_sibling {
        Some((sibling, avail)) if avail >= needed => Some(sibling),
        _ => None,
    }
}

/// Select the NUMA node to pin a large host slab (`requested_bytes`) with `headroom_bytes`
/// safety margin. Spills from `preferred` (e.g. Socket 0 holding MappedHost experts) to the
/// sibling node with the most available RAM (e.g. Socket 1 on dual-socket hosts), or returns
/// `None` (unpinned) when no single node has enough room.
pub(crate) fn select_numa_node_for_slab(
    preferred: Option<u32>,
    requested_bytes: u64,
    headroom_bytes: u64,
) -> Option<u32> {
    #[cfg(target_os = "linux")]
    {
        let pref = preferred?;
        let nodes = discover_node_available_bytes();
        let Some(&(_, pref_avail)) = nodes.iter().find(|&&(id, _)| id == pref) else {
            return Some(pref);
        };
        let chosen = choose_slab_numa_node(pref, &nodes, requested_bytes, headroom_bytes);
        const GIB: f64 = (1u64 << 30) as f64;
        match chosen {
            Some(node) if node == pref => Some(pref),
            Some(sibling) => {
                let sib_avail = nodes
                    .iter()
                    .find(|&&(id, _)| id == sibling)
                    .map_or(0, |&(_, a)| a);
                eprintln!(
                    "[flare] info: Selene host slab ({:.1} GiB + {:.0} GiB headroom) exceeds NUMA node {pref} \
                     available RAM ({:.1} GiB); spilling slab placement to sibling NUMA node {sibling} ({:.1} GiB available)",
                    requested_bytes as f64 / GIB,
                    headroom_bytes as f64 / GIB,
                    pref_avail as f64 / GIB,
                    sib_avail as f64 / GIB,
                );
                Some(sibling)
            }
            None => {
                let best_sib = nodes
                    .iter()
                    .copied()
                    .filter(|&(id, _)| id != pref)
                    .max_by_key(|&(_, a)| a);
                eprintln!(
                    "[flare] info: Selene host slab ({:.1} GiB + {:.0} GiB headroom) exceeds every single NUMA node \
                     (node {pref}: {:.1} GiB, best sibling: {}); leaving slab placement unpinned across NUMA nodes",
                    requested_bytes as f64 / GIB,
                    headroom_bytes as f64 / GIB,
                    pref_avail as f64 / GIB,
                    best_sib.map_or_else(
                        || "none".to_string(),
                        |(id, a)| format!("node {id}: {:.1} GiB", a as f64 / GIB)
                    ),
                );
                None
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (requested_bytes, headroom_bytes);
        preferred
    }
}

/// Request `MPOL_PREFERRED` NUMA placement on a freshly mapped anonymous/memfd
/// region before first touch. Strictly fail-soft: logs at most one warning if
/// `mbind` is unavailable or disallowed by container seccomp policy.
#[cfg_attr(not(unix), allow(dead_code))]
pub(crate) fn bind_memory_preferred(address: usize, nbytes: usize, node: Option<u32>) {
    #[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        const MPOL_PREFERRED: libc::c_int = 1;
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
        let rc = unsafe {
            libc::syscall(
                libc::SYS_mbind,
                address as *mut libc::c_void,
                nbytes as libc::c_ulong,
                MPOL_PREFERRED,
                &mask as *const libc::c_ulong,
                maxnode,
                0 as libc::c_uint,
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
        assert!(domain_cpu_count(None) >= 1);
        let _guard = pin_scope(None, "test");
        bind_memory_preferred(0, 0, None);
        restore_initial_affinity();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn nonexistent_linux_numa_node_fails_soft() {
        assert!(node_affinity(u32::MAX).is_none());
        assert!(!pin_current_thread(Some(u32::MAX), "test"));
    }

    #[test]
    fn parse_node_meminfo_sums_free_and_file_cache_excluding_pinned_anon() {
        let sample = "\
Node 0 MemTotal:       527978928 kB
Node 0 MemFree:          8373736 kB
Node 0 MemUsed:        519605192 kB
Node 0 Active(anon):   332500000 kB
Node 0 Inactive(anon):   1084764 kB
Node 0 Active(file):   120227916 kB
Node 0 Inactive(file):  50000000 kB
Node 0 Unevictable:    332400000 kB
Node 0 Mlocked:        332400000 kB
";
        let avail = parse_node_meminfo_available_bytes(sample).unwrap();
        let expected = (8_373_736u64 + 120_227_916 + 50_000_000) * 1024;
        assert_eq!(avail, expected);
        assert!(parse_node_meminfo_available_bytes("").is_none());
        assert!(parse_node_meminfo_available_bytes("Node 0 Active(file): 100 kB\n").is_none());
    }

    #[test]
    fn choose_slab_numa_node_spills_to_sibling_or_unpins_when_socket0_is_tight() {
        const GIB: u64 = 1 << 30;
        let headroom = 32 * GIB;
        // Dual-socket single-root 4-GPU scenario: Node 0 already holds 317 GiB MappedHost (~180 GiB left),
        // Node 1 has ~495 GiB available.
        let dual_socket = [(0u32, 180 * GIB), (1u32, 495 * GIB)];

        // Small slab (64 GiB + 32 GiB headroom = 96 GiB <= 180 GiB) stays on preferred Node 0.
        assert_eq!(
            choose_slab_numa_node(0, &dual_socket, 64 * GIB, headroom),
            Some(0)
        );
        // 256 GiB slab (288 GiB needed > 180 GiB on Node 0, <= 495 GiB on Node 1) spills to Node 1.
        assert_eq!(
            choose_slab_numa_node(0, &dual_socket, 256 * GIB, headroom),
            Some(1)
        );
        // 512 GiB slab (544 GiB needed > every single socket) returns None (unpinned across sockets).
        assert_eq!(
            choose_slab_numa_node(0, &dual_socket, 512 * GIB, headroom),
            None
        );
        // Single-node host where Node 0 is tight returns None instead of forcing an OOM pin.
        assert_eq!(
            choose_slab_numa_node(0, &[(0, 180 * GIB)], 256 * GIB, headroom),
            None
        );
        // Multi-sibling host picks the sibling with the most available RAM.
        let quad = [(0, 100 * GIB), (1, 300 * GIB), (2, 450 * GIB), (3, 450 * GIB)];
        assert_eq!(
            choose_slab_numa_node(0, &quad, 256 * GIB, headroom),
            Some(2)
        );
    }
}
