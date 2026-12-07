/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Choose physical cache capacities within reserved virtual address ranges.

use std::collections::HashMap;
use std::num::NonZeroU64;

use crate::model::contract::CodecLayout;
use flare_selene::{CacheGeometry, Plane, geometry::CodecField};
use super::{
    KvCacheLimit, LoadOptions, MemoryLimit, NativeModel, NativeResources,
    format::{Memory, Core, invalid},
};
use crate::{
    Result,
    startup::StartupProgress,
};

// Graphs are uploaded before sizing caches; leave room for driver bookkeeping
// and the execution streams and events created when the server starts.
pub(super) const HEADROOM_BYTES: u64 = 64 << 20;
// Base per-rank device margin when `Execution.async_transfers` channels are present,
// covering Copy Engine/signal/replay streams, events, and driver bookkeeping beyond
// the 1/512 GPU page-table overhead of CUDA-registered pinned host pools.
const ASYNC_TRANSFER_DEVICE_MARGIN_BYTES: u64 = 256 << 20;

/// Host memory budgets planned during cache sizing so post-sizing setup stages
/// never exceed the device page-table headroom reserved for them.
pub(super) struct PlannedHostBudgets {
    pub offload_host: Option<u64>,
    pub max_sequence_pages: NonZeroU64,
    pub async_transfer_host_caps: Vec<u64>,
}

/// Per-host `(available, total)` host RAM for sizing discrete-GPU pinned `AsyncTransfer` host
/// pools after reserving `host_future` bytes for prefix-cache offload and vision input windows.
/// When `apply_reserve` is false (explicit `--pool-ram`), Selene's implicit service and
/// system reserves are omitted so the caller's reserve or byte ceiling is not double-subtracted.
pub(super) fn async_transfer_host_ram(host_future: u64, apply_reserve: bool) -> (u64, u64) {
    flare_selene::offload::host_pool_budget_and_total_with_reserve(host_future, apply_reserve)
        .unwrap_or((0, 0))
}

/// Per-rank memory reservations planned for declared `Execution.async_transfers` channels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct AsyncTransferBudget {
    /// Bytes deducted from the rank's device (or unified DRAM) cache budget before sizing
    /// `DEVICE_POOL` and KV caches.
    pub(super) device_reserve: u64,
    /// Host RAM (or unified DRAM) bytes reserved for `prepare_async_transfers` so prefix-cache
    /// offload and capture sizing do not double-spend the same physical memory.
    pub(super) host_reserve: u64,
    /// Host-pool ceiling forwarded to `NativeResources::prepare_async_transfers`.
    pub(super) host_cap: u64,
}

/// Compute device and host reservations from `(alignment, max_host_pool_bytes)` pairs.
pub(super) fn async_transfer_device_reserve_from_specs(
    channels: &[(u32, u64)],
    host_ram_available: u64,
    host_ram_total: u64,
    local_ranks: usize,
    pool_ram_limit: Option<super::PoolMemoryLimit>,
    integrated: bool,
) -> AsyncTransferBudget {
    if channels.is_empty() {
        return AsyncTransferBudget {
            device_reserve: 0,
            host_reserve: 0,
            host_cap: 0,
        };
    }
    let total_bounce = channels.iter().fold(0u64, |acc, &(alignment, _)| {
        acc.saturating_add(crate::async_transfer::worker::max_bounce_pool_bytes(
            alignment,
        ))
    });
    let ranks = local_ranks.max(1) as u64;
    let cap = if integrated {
        match pool_ram_limit {
            None => 0,
            Some(limit) => {
                let fixed_cost = total_bounce
                    .saturating_add(total_bounce.div_ceil(512))
                    .saturating_add(ASYNC_TRANSFER_DEVICE_MARGIN_BYTES);
                let max_host_dram = host_ram_available.saturating_sub(fixed_cost);
                let max_host_pool = ((u128::from(max_host_dram) * 512) / 513) as u64;
                limit
                    .cap_bytes(host_ram_available, host_ram_total)
                    .min(max_host_pool)
            }
        }
    } else {
        let host_bounce = total_bounce.saturating_mul(ranks);
        let max_host_pool = (host_ram_available / ranks).saturating_sub(total_bounce);
        match pool_ram_limit {
            Some(limit) => {
                let host_cap = match limit.0 {
                    MemoryLimit::Reserve(reserve) => host_ram_available
                        .saturating_sub(host_bounce)
                        .saturating_sub(reserve),
                    _ => limit.cap_bytes(host_ram_available, host_ram_total),
                };
                (host_cap / ranks).min(max_host_pool)
            }
            None => max_host_pool,
        }
    };
    let mut remaining = cap;
    let mut host_pools = 0u64;
    for &(_, max_host_pool_bytes) in channels {
        let host_pool = crate::async_transfer::resolve_pool_bytes(
            remaining,
            None,
            max_host_pool_bytes,
            2 << 20,
        );
        remaining = remaining.saturating_sub(host_pool);
        host_pools = host_pools.saturating_add(host_pool);
    }
    let pinned = host_pools.saturating_add(total_bounce);
    // On multi-GPU UVA processes with peer access enabled, pinning host memory creates GPU MMU
    // page-table entries across peer contexts; charge the aggregate host-pinned footprint.
    let page_tables = if integrated {
        pinned.div_ceil(512)
    } else {
        pinned.saturating_mul(ranks).div_ceil(512)
    };
    let device_reserve = if integrated {
        pinned
            .saturating_add(page_tables)
            .saturating_add(ASYNC_TRANSFER_DEVICE_MARGIN_BYTES)
    } else {
        page_tables.saturating_add(ASYNC_TRANSFER_DEVICE_MARGIN_BYTES)
    };
    let host_reserve = if integrated { device_reserve } else { pinned };
    AsyncTransferBudget {
        device_reserve,
        host_reserve,
        host_cap: cap,
    }
}

/// Compute device and host reservations for one rank's declared `Execution.async_transfers`
/// channels.
fn async_transfer_device_reserve(
    core: &Core,
    host_ram_available: u64,
    host_ram_total: u64,
    local_ranks: usize,
    pool_ram_limit: Option<super::PoolMemoryLimit>,
    integrated: bool,
) -> AsyncTransferBudget {
    let Some(channels) = core
        .execution
        .as_ref()
        .map(|exec| exec.async_transfers.as_slice())
        .filter(|channels| !channels.is_empty())
    else {
        return AsyncTransferBudget {
            device_reserve: 0,
            host_reserve: 0,
            host_cap: 0,
        };
    };
    let specs: Vec<(u32, u64)> = channels
        .iter()
        .map(|c| (c.alignment, c.max_host_pool_bytes))
        .collect();
    async_transfer_device_reserve_from_specs(
        &specs,
        host_ram_available,
        host_ram_total,
        local_ranks,
        pool_ram_limit,
        integrated,
    )
}

/// Validate cluster-agreed `DEVICE_POOL` byte sizes against local proposals, minimums, and alignments.
fn validate_agreed_device_pools(
    agreed: &[u64],
    local: &[u64],
    minimums: &[u64],
    alignments: &[u64],
) -> Result<()> {
    if agreed.len() != local.len()
        || agreed.len() != minimums.len()
        || agreed.len() != alignments.len()
    {
        return Err(invalid(
            "ranks agreed on a different number of device pools than this rank declared",
        ));
    }
    for (((&chosen, &max_local), &min_local), &align) in
        agreed.iter().zip(local).zip(minimums).zip(alignments)
    {
        if chosen < min_local {
            return Err(invalid(
                "ranks agreed on a device pool size below its required minimum",
            ));
        }
        if chosen > max_local {
            return Err(invalid(
                "ranks agreed on a device pool size this rank cannot back",
            ));
        }
        if align == 0 || chosen % align != 0 {
            return Err(invalid("ranks agreed on an unaligned device pool size"));
        }
    }
    Ok(())
}

/// Aligned minimum byte footprint required by all `Capacity::DEVICE_POOL` allocations on `core`.
pub(super) fn min_device_pool_bytes(core: &Core) -> Result<u64> {
    core.allocations
        .iter()
        .filter_map(|a| a.sizing.as_ref().filter(|s| s.capacity == 2).map(|s| (a, s)))
        .try_fold(0u64, |total, (a, s)| {
            let (min_bytes, _) = crate::core::schema::sizing_bounds_bytes(
                s.unit_bytes,
                s.minimum,
                s.maximum,
                a.alignment as u64,
            )
            .ok_or_else(|| invalid("device pool minimum extent overflow"))?;
            total
                .checked_add(min_bytes)
                .ok_or_else(|| invalid("minimum device pool footprint overflow"))
        })
}
// A GPU that allocates from system memory (GB10, GA10B) shares it with the operating system and
// with the server's host allocations made after sizing: frontend workers, tokenizers and request
// buffers took about 1.4 GiB on a DGX Spark. Caches leave room for both beyond the reserve.
use flare_selene::offload::host_reserve_bytes;

#[cfg(any(unix, test))]
pub(super) fn shared_available(meminfo: &str, total: usize) -> Result<usize> {
    Ok(flare_selene::offload::available_memory(meminfo, total)?)
}

/// Reclaimable page-cache gap (`MemAvailable - MemFree`) above which a memory-limited
/// integrated-GPU `Plan cache` emits a stderr warning. Kept high (10 GiB) to avoid noisy
/// startup warnings when ordinary OS caching is present.
#[cfg(any(target_os = "linux", test))]
pub(super) const PAGE_CACHE_WARN_THRESHOLD: u64 = 10 << 30;
/// Reclaimable page-cache gap above which a failed integrated-GPU context-creation OOM
/// attaches a `drop_caches` hint. Lower than [`PAGE_CACHE_WARN_THRESHOLD`] (4 GiB) because
/// context creation has already failed and even a few GiB of cached pages can block it.
#[cfg(any(target_os = "linux", test))]
pub(super) const CTX_OOM_DROP_CACHES_THRESHOLD: u64 = 4 << 30;

#[cfg(any(target_os = "linux", test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct LinuxMemInfo {
    pub(super) free: u64,
    pub(super) available: u64,
    pub(super) cached: u64,
}

#[cfg(any(target_os = "linux", test))]
impl LinuxMemInfo {
    pub(super) fn parse(meminfo: &str) -> Option<Self> {
        let mut free = None;
        let mut available = None;
        let mut cached = None;
        for line in meminfo.lines() {
            let mut fields = line.split_whitespace();
            let Some(key) = fields.next() else {
                continue;
            };
            let target = match key {
                "MemFree:" => &mut free,
                "MemAvailable:" => &mut available,
                "Cached:" => &mut cached,
                _ => continue,
            };
            let kib = fields.next()?.parse::<u64>().ok()?;
            if fields.next()? != "kB" || fields.next().is_some() {
                return None;
            }
            *target = Some(kib.checked_mul(1024)?);
        }
        Some(Self {
            free: free?,
            available: available?,
            cached: cached?,
        })
    }

    #[cfg(target_os = "linux")]
    pub(super) fn read() -> Option<Self> {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        Self::parse(&text)
    }

    pub(super) fn reclaimable_gap(&self) -> u64 {
        self.available.saturating_sub(self.free)
    }

    pub(super) fn summary(&self) -> String {
        let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
        format!(
            "MemFree {:.2} GiB / MemAvailable {:.2} GiB / Cached {:.2} GiB",
            gib(self.free),
            gib(self.available),
            gib(self.cached),
        )
    }
}

#[cfg(any(target_os = "linux", test))]
pub(super) fn append_integrated_meminfo(
    summary: &mut String,
    meminfo: LinuxMemInfo,
    limited_by_memory: bool,
) -> Option<String> {
    summary.push_str(&format!(" · {}", meminfo.summary()));
    if limited_by_memory && meminfo.reclaimable_gap() > PAGE_CACHE_WARN_THRESHOLD {
        let gap_gib = meminfo.reclaimable_gap() as f64 / (1u64 << 30) as f64;
        Some(format!(
            "warning: integrated GPU KV cache is limited by memory while {gap_gib:.2} GiB is held in reclaimable Linux page cache; CUDA allocations may observe MemFree rather than MemAvailable",
        ))
    } else {
        None
    }
}

/// Enrich a CUDA context-creation OOM error on a Linux integrated GPU with `/proc/meminfo`
/// details when the caller supplies `Some(meminfo)`.
#[cfg(any(target_os = "linux", test))]
pub(super) fn enrich_integrated_ctx_oom(
    mut error: crate::Error,
    meminfo: Option<LinuxMemInfo>,
) -> crate::Error {
    let Some(info) = meminfo else {
        return error;
    };
    if let crate::Error::Execution(crate::ExecutionError::Driver(ref mut cuda)) = error {
        cuda.description.push_str(&format!(" ({})", info.summary()));
        if info.reclaimable_gap() > CTX_OOM_DROP_CACHES_THRESHOLD {
            cuda.description.push_str(
                "; reclaimable Linux page cache may be blocking unified-memory context creation (try `sync && echo 3 | sudo tee /proc/sys/vm/drop_caches`)",
            );
        }
    }
    error
}

/// Memory this process can commit once every page file reaches its maximum size.
///
/// WDDM charges CUDA allocations on an integrated GPU, including the dedicated carveout,
/// against the system commit limit: CPU-visible RAM plus the page files. Windows grows a
/// system-managed page file on demand, so the current limit understates what serving can
/// commit; each page file's growth to its maximum size is added to the available commit.
#[cfg(windows)]
pub(super) fn commit_available() -> Result<u64> {
    use windows_sys::{
        Wdk::System::SystemInformation::{NtQuerySystemInformation, SYSTEM_INFORMATION_CLASS},
        Win32::System::SystemInformation::{
            GetSystemInfo, GlobalMemoryStatusEx, MEMORYSTATUSEX, SYSTEM_INFO,
        },
    };
    const SYSTEM_PAGE_FILE_INFORMATION_EX: SYSTEM_INFORMATION_CLASS = 144;
    // SAFETY: each structure is zero-initialized with any required length before its call.
    unsafe {
        let mut status: MEMORYSTATUSEX = std::mem::zeroed();
        status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        if GlobalMemoryStatusEx(&mut status) == 0 {
            return Err(std::io::Error::last_os_error().to_string().into());
        }
        let mut system: SYSTEM_INFO = std::mem::zeroed();
        GetSystemInfo(&mut system);
        // Windows supports at most 16 page files; their entries and names fit in 16 KiB.
        let mut entries = vec![0u64; 2048];
        let mut returned = 0u32;
        let code = NtQuerySystemInformation(
            SYSTEM_PAGE_FILE_INFORMATION_EX,
            entries.as_mut_ptr().cast(),
            (entries.len() * size_of::<u64>()) as u32,
            &mut returned,
        );
        if code < 0 {
            return Err(format!(
                "NtQuerySystemInformation(SystemPageFileInformationEx) failed with NTSTATUS {:#010x}",
                code as u32
            )
            .into());
        }
        let returned = std::slice::from_raw_parts(
            entries.as_ptr().cast::<u8>(),
            (returned as usize).min(entries.len() * size_of::<u64>()),
        );
        Ok(status
            .ullAvailPageFile
            .saturating_add(page_file_growth(returned, u64::from(system.dwPageSize))))
    }
}

/// ntdll's SYSTEM_PAGEFILE_INFORMATION_EX, which reports sizes in pages.
#[cfg(windows)]
#[repr(C)]
struct PageFile {
    next_entry_offset: u32,
    total_size: u32,
    total_in_use: u32,
    peak_usage: u32,
    name: windows_sys::Win32::Foundation::UNICODE_STRING,
    minimum_size: u32,
    maximum_size: u32,
}

/// Bytes the page files in `entries` can still grow before reaching their maximum sizes.
#[cfg(windows)]
fn page_file_growth(entries: &[u8], page_bytes: u64) -> u64 {
    let (mut growth, mut offset) = (0u64, 0usize);
    while offset.saturating_add(size_of::<PageFile>()) <= entries.len() {
        // SAFETY: the entry lies within `entries`; unaligned reads accept any offset.
        let entry = unsafe { entries.as_ptr().add(offset).cast::<PageFile>().read_unaligned() };
        growth = growth.saturating_add(
            u64::from(entry.maximum_size.saturating_sub(entry.total_size)) * page_bytes,
        );
        if entry.next_entry_offset == 0 {
            break;
        }
        offset = offset.saturating_add(entry.next_entry_offset as usize);
    }
    growth
}

impl NativeResources {
    /// Memory the driver reports in total for the rank's device: on an integrated GPU, the
    /// system's memory.
    pub(super) unsafe fn total_memory(&self) -> Result<usize> {
        let (mut free, mut total) = (0, 0);
        unsafe {
            self.driver
                .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))?;
            self.driver.check(
                "cuMemGetInfo_v2",
                (self.driver.memory_info)(&mut free, &mut total),
            )?;
        }
        Ok(total)
    }

    pub(super) unsafe fn available_memory(&self) -> Result<usize> {
        let (mut free, mut total, mut integrated) = (0, 0, 0);
        unsafe {
            self.driver
                .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))?;
            self.driver.check(
                "cuMemGetInfo_v2",
                (self.driver.memory_info)(&mut free, &mut total),
            )?;
            self.driver.check(
                "cuDeviceGetAttribute(INTEGRATED)",
                (self.driver.device_attribute)(&mut integrated, 18, self.device),
            )?;
        }
        if integrated == 0 {
            Ok(free)
        } else {
            #[cfg(windows)]
            {
                // CUDA includes both the dedicated carveout and shared system memory, and
                // WDDM charges allocations from either against the system commit limit.
                Ok(free.min(total).min(commit_available()? as usize))
            }
            #[cfg(unix)]
            {
                let meminfo =
                    std::fs::read_to_string("/proc/meminfo").map_err(|e| e.to_string())?;
                shared_available(&meminfo, total)
            }
        }
    }
}

fn headroom(config: &serde_json::Value) -> Result<u64> {
    let reserve = config
        .get("reserve_bytes")
        .map(|value| {
            value
                .as_u64()
                .ok_or_else(|| invalid("memory reserve must be a nonnegative integer"))
        })
        .transpose()?
        .unwrap_or(0);
    reserve
        .checked_add(HEADROOM_BYTES)
        .ok_or_else(|| invalid("memory reserve overflows the device budget"))
}

/// Memory caches may use on one rank: free memory less the headroom, and on an integrated GPU
/// also the server's later host allocations and a twentieth of memory for the system when using
/// the default reserve. An explicit memory limit removes those implicit reserves.
fn budget(free: u64, total: u64, headroom: u64, integrated: bool, explicit_limit: bool) -> u64 {
    let host = if integrated && !explicit_limit {
        host_reserve_bytes(total)
    } else {
        0
    };
    free.saturating_sub(headroom.saturating_add(host))
}

/// Host memory available for prefix-cache offload on an integrated (unified-memory) GPU.
/// Honors an explicit `--memory-limit` directly without subtracting implicit service or
/// system reserves; otherwise applies the same scaled host reserve as [`budget`].
fn integrated_offload_host_budget(
    memory: MemorySnapshot,
    loaded: u64,
    limit: Option<MemoryLimit>,
    future: u64,
) -> u64 {
    match limit {
        None => flare_selene::offload::host_pool_budget_from(
            memory.free,
            memory.total,
            future,
            true,
        ),
        Some(MemoryLimit::Reserve(reserve)) => memory
            .free
            .min(memory.total)
            .saturating_sub(reserve)
            .saturating_sub(future),
        Some(limit) => {
            let physical = memory.free.min(memory.total).saturating_sub(future);
            match limit.occupied_bytes(memory.total) {
                Some(cap) => physical.min(cap.saturating_sub(loaded.saturating_add(future))),
                None => physical,
            }
        }
    }
}

/// Account for loaded storage and observed module/graph growth. The device observation is
/// taken before loading model resources; on integrated GPUs it includes host allocations too.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemorySnapshot {
    pub free: u64,
    pub total: u64,
}

impl NativeResources {
    pub(super) unsafe fn memory_snapshot(&self) -> Result<MemorySnapshot> {
        // Keep raw system availability for consumption deltas. Clamping both observations
        // to CUDA's smaller total can hide driver/graph allocations while RAM is plentiful.
        #[cfg(unix)]
        let free = if self.integrated {
            let info = std::fs::read_to_string("/proc/meminfo").map_err(|e| e.to_string())?;
            shared_available(&info, usize::MAX)? as u64
        } else {
            unsafe { self.available_memory()? as u64 }
        };
        #[cfg(windows)]
        let free = unsafe { self.available_memory()? as u64 };
        Ok(MemorySnapshot {
            free,
            total: unsafe { self.total_memory()? as u64 },
        })
    }
}

fn fixed_bytes(core: &Core, integrated: bool) -> Result<u64> {
    core
        .allocations
        .iter()
        .filter(|a| {
            a.sizing.is_none()
                && (matches!(a.memory, Memory::Device)
                    || integrated && matches!(a.memory, Memory::MappedHost))
        })
        .try_fold(0u64, |total, a| {
            total
                .checked_add(a.nbytes as u64)
                .ok_or_else(|| invalid("fixed model memory overflows the device budget"))
        })
}

pub(super) fn limited_budget(
    memory: MemorySnapshot,
    loaded: u64,
    limit: Option<MemoryLimit>,
    default_headroom: u64,
    integrated: bool,
    future: u64,
) -> Result<u64> {
    let headroom = match limit {
        None => default_headroom,
        Some(MemoryLimit::Reserve(reserve)) => reserve,
        Some(_) => 0,
    };
    let available = budget(
        memory.free.min(memory.total),
        memory.total,
        headroom,
        integrated,
        limit.is_some(),
    )
    .saturating_sub(future);
    let Some(cap) = limit.and_then(|limit| limit.occupied_bytes(memory.total)) else {
        return Ok(available);
    };
    let required = loaded
        .checked_add(future)
        .ok_or_else(|| invalid("loaded memory footprint overflows the device budget"))?;
    let remaining = cap.checked_sub(required).ok_or_else(|| invalid(format!(
        "memory limit is {cap} bytes, but loaded model resources require {required} bytes"
    )))?;
    Ok(available.min(remaining))
}

/// Token limits describe useful history. Draft-page offsets are storage required in addition
/// to that history, and depend on the selected graphs' actual page-table bindings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PageLimit {
    minimum: u64,
    maximum: u64,
}

fn max_sequence_pages(context: NonZeroU64, page_tokens: usize) -> Result<NonZeroU64> {
    let page_tokens = NonZeroU64::new(page_tokens as u64)
        .ok_or_else(|| invalid("model requires a positive cache page size"))?;
    Ok(NonZeroU64::new(context.get().div_ceil(page_tokens.get()))
        .expect("positive context divided by positive page size is non-zero"))
}

fn page_ceiling(
    mode: KvCacheLimit,
    context: u64,
    active: u64,
    contract: &crate::model::PreparedContract,
) -> Result<Option<PageLimit>> {
    if mode == KvCacheLimit::Memory {
        return Ok(None);
    }
    if context == 0 || contract.cache.page_tokens == 0 {
        return Err(invalid(
            "KV cache limit requires a positive context and page size",
        ));
    }
    let histories = if mode == KvCacheLimit::Concurrency {
        active
    } else {
        1
    };
    let draft = contract
        .cache
        .page_tables
        .iter()
        .filter(|view| {
            contract
                .graphs
                .iter()
                .any(|g| g.inputs.iter().any(|b| b.buffer == view.buffer))
        })
        .map(|view| view.page_offset as u64)
        .max()
        .unwrap_or(0);
    let maximum = context
        .div_ceil(contract.cache.page_tokens as u64)
        .checked_mul(histories)
        .and_then(|pages| draft.checked_mul(active).and_then(|n| pages.checked_add(n)))
        .ok_or_else(|| invalid("KV cache limit overflows page capacity"))?;
    let minimum = draft
        .checked_add(1)
        .and_then(|n| n.checked_mul(active))
        .ok_or_else(|| invalid("minimum KV storage overflows page capacity"))?;
    if minimum > maximum {
        return Err(invalid(
            "KV cache limit cannot hold one history page and required draft storage per active request",
        ));
    }
    Ok(Some(PageLimit { minimum, maximum }))
}

fn bytes(core: &Core, capacity: i32, units: u64) -> Result<u64> {
    core
        .allocations
        .iter()
        .filter_map(|a| {
            a.sizing
                .as_ref()
                .filter(|s| s.capacity == capacity)
                .map(|s| (a, s))
        })
        .try_fold(0u64, |total, (a, s)| {
            if units > s.maximum {
                return Err(invalid("cache capacity exceeds its virtual extent"));
            }
            let size = units
                .checked_mul(s.unit_bytes)
                .and_then(|n| n.checked_add(a.alignment as u64 - 1))
                .ok_or_else(|| invalid("cache allocation size overflow"))?
                / a.alignment as u64
                * a.alignment as u64;
            total
                .checked_add(size)
                .ok_or_else(|| invalid("cache allocation size overflow"))
        })
}

/// Physical bytes needed to back `units` continuation rows after aliasing null row zero's full
/// granules onto a single shared granule.
fn row_backing_bytes(core: &Core, units: u64) -> Result<u64> {
    let span = bytes(core, 0, units)?;
    if units == 0 {
        return Ok(span);
    }
    let saved: u64 = core
        .allocations
        .iter()
        .filter_map(|a| {
            a.sizing
                .as_ref()
                .filter(|s| s.capacity == 0)
                .map(|s| (a, s))
        })
        .map(|(a, s)| super::cache_memory::sentinel_saved_bytes(s.unit_bytes, a.alignment as u64))
        .sum();
    Ok(span - saved)
}

/// Host memory reserved for post-KV-sizing allocations: offload tiers/index/restore staging plus
/// one prepared-input staging window and one decoded-source retention window.
fn planned_host_future(offload_host: u64, input_window: u64, source_window: u64) -> Result<u64> {
    offload_host
        .checked_add(input_window)
        .and_then(|bytes| bytes.checked_add(source_window))
        .ok_or_else(|| invalid("CPU image input windows overflow host memory"))
}

/// Effective chain page count for pool-only host capture sizing.
fn capture_chain_pages(pages: u64, max_sequence_pages: NonZeroU64) -> u64 {
    pages.min(max_sequence_pages.get())
}

/// Additional per-GPU cost above the capture buffer reserved before pool registration.
fn capture_growth(
    layout: &flare_selene::Layout,
    pages: u64,
    reserved: u64,
    host_free: u64,
    shared_ranks: u64,
) -> Option<u64> {
    let slots = pages.checked_add(layout.row_slots() as u64)?;
    let extra = slots.checked_mul(layout.page_record_bytes)?.saturating_sub(reserved);
    let host_share = if shared_ranks == 0 { 0 } else { extra.div_ceil(shared_ranks) };
    if extra > host_free {
        return None;
    }
    host_share.checked_add(extra.div_ceil(512))
}

/// Number of dedicated, non-aliased continuation snapshot staging rows to back
/// directly in `fixed_bytes` so host-offload checkpoints can always capture and
/// stream out to Selene DRAM even when GPU KV (or base KV under Elastic VMM) is
/// 100% saturated.
///
/// Elastic cores scale default dedicated staging rows by
/// `min(active.clamp(16, 32), (base_kv_pages / 96).max(16))` when `base_kv_pages`
/// is known, non-elastic offload-enabled cores default to `active.clamp(16, 24)`,
/// and 0 when offload is disabled. Always overridable via `FLARE_DEDICATED_SNAPSHOT_ROWS`.
fn configured_dedicated_snapshot_rows(
    offload_enabled: bool,
    elastic_enabled: bool,
    active: u64,
    base_kv_pages: Option<u64>,
) -> (u64, bool) {
    if let Ok(raw) = std::env::var("FLARE_DEDICATED_SNAPSHOT_ROWS")
        && let Ok(parsed) = raw.trim().parse::<u64>()
    {
        return (parsed, true);
    }
    if !offload_enabled {
        (0, false)
    } else if elastic_enabled {
        let upper = active.clamp(16, 32);
        let scaled = base_kv_pages.map_or(upper, |pages| upper.min((pages / 96).max(16)));
        (scaled, false)
    } else {
        (active.clamp(16, 24), false)
    }
}

fn capacities(
    cores: &[Core],
    available: &[u64],
    active: u64,
    width: u64,
    page_tokens: u64,
    page_limit: Option<PageLimit>,
    capture_growth: impl Fn(usize, u64) -> Option<u64>,
) -> Result<(u64, u64, u64)> {
    let (rows, pages, cached, _) = capacities_with_dedicated(
        cores,
        available,
        active,
        width,
        page_tokens,
        page_limit,
        0,
        0,
        capture_growth,
    )?;
    Ok((rows, pages, cached))
}

#[allow(clippy::too_many_arguments)]
fn capacities_with_dedicated(
    cores: &[Core],
    available: &[u64],
    active: u64,
    width: u64,
    page_tokens: u64,
    page_limit: Option<PageLimit>,
    requested_dedicated: u64,
    dedicated_base_page_floor: u64,
    capture_growth: impl Fn(usize, u64) -> Option<u64>,
) -> Result<(u64, u64, u64, u64)> {
    if cores.len() != available.len()
        || cores.is_empty()
        || !(1..=64).contains(&active)
        || width == 0
        || page_tokens == 0
    {
        return Err(invalid("invalid cache planning geometry"));
    }
    let execution = active.checked_mul(width).and_then(|rows| rows.checked_add(1))
        .filter(|&rows| rows < u32::MAX as u64)
        .ok_or_else(|| invalid("cache execution row capacity exceeds state slot IDs"))?;
    let minimum_pages = page_limit.map_or(active * 8192u64.div_ceil(page_tokens), |limit| {
        limit.minimum
    });
    if minimum_pages == 0 {
        return Err(invalid("KV cache limit leaves no physical pages"));
    }
    let mut cached = u32::MAX as u64 - execution;
    let mut maximum_pages = page_limit.map_or(u64::MAX, |limit| limit.maximum);
    for (rank, (core, &budget)) in cores.iter().zip(available).enumerate() {
        let rows: Vec<_> = core
            .allocations
            .iter()
            .filter_map(|a| a.sizing.as_ref().filter(|s| s.capacity == 0))
            .collect();
        let pages: Vec<_> = core
            .allocations
            .iter()
            .filter_map(|a| a.sizing.as_ref().filter(|s| s.capacity == 1))
            .collect();
        if rows.len() != 1 || pages.is_empty() {
            return Err(invalid(
                "model requires continuation-row and KV-page allocations",
            ));
        }
        let fixed = row_backing_bytes(core, execution)?;
        if fixed > budget {
            return Err(invalid(format!(
                "selected concurrency and verification width exceed available memory: \
                 rank {rank} needs {fixed} bytes for {execution} continuation rows, \
                 but only {budget} bytes are available"
            )));
        }
        cached = cached.min((budget - fixed) / rows[0].unit_bytes);
        if rows[0].maximum < execution {
            return Err(invalid(
                "continuation virtual extent cannot hold execution state and prefix cache",
            ));
        }
        cached = cached.min(rows[0].maximum - execution);
        maximum_pages = maximum_pages.min(pages.iter().map(|s| s.maximum).min().unwrap());
    }
    if maximum_pages < minimum_pages {
        return Err(invalid(
            "prepared virtual extent cannot hold minimum KV capacity",
        ));
    }
    let fits = |rows, pages| {
        cores.iter().zip(available).enumerate().all(|(rank, (p, &budget))| {
            row_backing_bytes(p, rows)
                .and_then(|n| {
                    n.checked_add(bytes(p, 1, pages)?)
                        .ok_or_else(|| invalid("cache footprint overflow"))
                })
                .is_ok_and(|device| {
                    capture_growth(rank, pages)
                        .and_then(|extra| device.checked_add(extra))
                        .is_some_and(|total| total <= budget)
                })
        })
    };
    for (rank, (core, &budget)) in cores.iter().zip(available).enumerate() {
        let required = row_backing_bytes(core, execution)?
            .checked_add(bytes(core, 1, minimum_pages)?)
            .ok_or_else(|| invalid("cache footprint overflow"))?;
        if required > budget {
            return Err(invalid(format!(
                "available memory cannot hold execution state and minimum KV capacity: \
                 rank {rank} needs {required} bytes for {execution} continuation rows and \
                 {minimum_pages} KV pages, but only {budget} bytes are available"
            )));
        }
    }
    // Clamp dedicated staging snapshot rows so they never exceed virtual row extent,
    // prevent minimum_pages from fitting on tight budgets, or erode an auto-guarded
    // base KV floor (e.g. >= 1,024 pages at max expert cache on Elastic VMM).
    let dedicated_min_pages = {
        let guarded = dedicated_base_page_floor
            .max(minimum_pages)
            .min(maximum_pages);
        if guarded > minimum_pages && fits(execution, guarded) {
            guarded
        } else {
            minimum_pages
        }
    };
    let mut dedicated = requested_dedicated.min(cached);
    while dedicated > 0 && !fits(execution + dedicated, dedicated_min_pages) {
        dedicated -= 1;
    }
    let fixed_rows = execution + dedicated;
    let (mut low, mut high) = (minimum_pages, maximum_pages);
    while low < high {
        let mid = low + (high - low).div_ceil(2);
        if fits(fixed_rows, mid) {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    // Dedicated snapshot rows live in `fixed_rows`; additional snapshot virtual rows alias
    // KV backing so they do not consume another physical budget.
    for core in cores {
        let row = core
            .allocations
            .iter()
            .find(|a| a.sizing.as_ref().is_some_and(|s| s.capacity == 0))
            .unwrap();
        let unit = row.sizing.as_ref().unwrap().unit_bytes;
        let planes: Vec<_> = core
            .allocations
            .iter()
            .filter_map(|a| {
                a.sizing
                    .as_ref()
                    .filter(|s| s.capacity == 1)
                    .map(|s| (a, s))
            })
            .collect();
        let largest = planes.iter().map(|(_, s)| s.unit_bytes).max().unwrap();
        let largest_count = planes
            .iter()
            .filter(|(_, s)| s.unit_bytes == largest)
            .count() as u64;
        let page: u64 = planes.iter().map(|(_, s)| s.unit_bytes).sum();
        let borrowed: u64 = planes
            .iter()
            .filter(|(a, s)| {
                super::cache_memory::alias_plane(
                    s.unit_bytes,
                    largest,
                    largest_count,
                    unit,
                    page,
                    a.alignment as u64,
                )
            })
            .map(|(a, s)| (low * s.unit_bytes).div_ceil(a.alignment as u64) * a.alignment as u64)
            .sum();
        let mapped = bytes(core, 0, fixed_rows)? + borrowed;
        cached = cached.min(mapped / unit - execution);
        while cached > dedicated && bytes(core, 0, execution + cached)? > mapped {
            cached -= 1;
        }
    }
    Ok((execution + cached, low, cached, dedicated))
}

struct ElasticCachePlan<'a> {
    spec: &'a crate::model::contract::ElasticExpertCacheContract,
    bands_yield_order: Vec<crate::model::contract::ElasticExpertBandContract>,
    band_bytes: Vec<u64>,
    base_bytes_aligned: u64,
    snapshot_pages_cap: u64,
    elastic_start_page: u64,
    total_mapped_bytes: u64,
    initial_active_slots: u32,
}

impl NativeModel {
    /// Refuse an occupied limit smaller than the known fixed model storage before loading it.
    pub(super) unsafe fn check_memory_limit(
        &self,
        cores: &[Core],
        options: &LoadOptions,
        initial: &[MemorySnapshot],
        embedding_host_bytes: u64,
    ) -> Result<()> {
        if !matches!(
            options.memory_limit,
            Some(MemoryLimit::Bytes(_) | MemoryLimit::Fraction(_))
        ) {
            return Ok(());
        }
        for ((rank, core), &memory) in self.ranks.iter().zip(cores).zip(initial) {
            let fixed = if rank.integrated {
                cores
                    .iter()
                    .zip(&self.ranks)
                    .filter(|(_, r)| r.integrated)
                    .try_fold(0u64, |total, (p, _)| {
                        fixed_bytes(p, true)
                            .and_then(|n| {
                                n.checked_add(min_device_pool_bytes(p)?)
                                    .ok_or_else(|| invalid("shared fixed memory overflow"))
                            })
                            .and_then(|n| {
                                total
                                    .checked_add(n)
                                    .ok_or_else(|| invalid("shared fixed memory overflow"))
                            })
                    })?
            } else {
                fixed_bytes(core, false)?
                    .checked_add(min_device_pool_bytes(core)?)
                    .ok_or_else(|| invalid("fixed memory and device pool minimum overflow"))?
            };
            let current = unsafe { rank.memory_snapshot()? };
            let loaded = fixed
                .checked_add(if rank.integrated {
                    embedding_host_bytes
                } else {
                    0
                })
                .and_then(|fixed| fixed.checked_add(memory.free.saturating_sub(current.free)))
                .ok_or_else(|| invalid("fixed memory and context footprint overflow"))?;
            limited_budget(
                current,
                loaded,
                options.memory_limit,
                headroom(&self.server_config)?,
                rank.integrated,
                0,
            )?;
        }
        Ok(())
    }

    pub(super) unsafe fn allocate_caches(
        &mut self,
        cores: &mut [Core],
        progress: &StartupProgress,
        active: usize,
        agree: &mut dyn super::model::CacheAgreement,
        options: &LoadOptions,
        initial: &[MemorySnapshot],
        embedding_host_bytes: u64,
    ) -> Result<PlannedHostBudgets> {
        // Local host tiers register after cache backing; pool regions register before sizing.
        let reserve = headroom(&self.server_config)?;
        let page_tokens = self.server_config["page_tokens"]
            .as_u64()
            .filter(|&tokens| tokens != 0)
            .ok_or_else(|| invalid("model requires physical page geometry"))?;
        let mut contract: crate::model::PreparedContract =
            serde_json::from_value(self.server_config["model_contract"].clone())
                .map_err(|error| invalid(format!("invalid prepared storage contract: {error}")))?;
        // The core also declares graphs excluded by runtime reductions. Their storage
        // requirements must not enlarge the selected cache budget.
        contract.graphs.retain(|g| {
            cores[0]
                .execution
                .as_ref()
                .unwrap()
                .graphs
                .iter()
                .any(|graph| graph.name == g.graph)
        });
        let width = cores[0]
            .execution
            .as_ref()
            .unwrap()
            .graphs
            .iter()
            .map(|graph| {
                contract
                    .graph(&graph.name)
                    .map(|g| g.state_rows_per_request as u64)
            })
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .max()
            .unwrap_or(1);
        let observations = self
            .ranks
            .iter()
            .map(|rank| unsafe { rank.memory_snapshot() })
            .collect::<Result<Vec<_>>>()?;
        let integrated = self.ranks.iter().filter(|rank| rank.integrated).count() as u64;
        let integrated_state = (integrated > 0)
            .then(|| -> Result<(MemorySnapshot, u64)> {
                let free = observations
                    .iter()
                    .zip(&self.ranks)
                    .filter(|(_, r)| r.integrated)
                    .map(|(m, _)| m.free)
                    .min()
                    .unwrap();
                let total = observations
                    .iter()
                    .zip(&self.ranks)
                    .filter(|(_, r)| r.integrated)
                    .map(|(m, _)| m.total)
                    .min()
                    .unwrap();
                let fixed = cores
                    .iter()
                    .zip(&self.ranks)
                    .filter(|(_, r)| r.integrated)
                    .try_fold(0u64, |n, (p, _)| {
                        fixed_bytes(p, true).and_then(|bytes| {
                            n.checked_add(bytes)
                                .ok_or_else(|| invalid("shared fixed memory overflow"))
                        })
                    })?
                    .checked_add(embedding_host_bytes)
                    .ok_or_else(|| invalid("resident host memory overflows the shared budget"))?;
                let observed_drop = initial
                    .iter()
                    .zip(&self.ranks)
                    .filter(|(_, r)| r.integrated)
                    .map(|(m, _)| m.free.saturating_sub(free))
                    .max()
                    .unwrap_or(0);
                Ok((MemorySnapshot { free, total }, fixed.max(observed_drop)))
            })
            .transpose()?;
        let host_budget_for = |future: u64| -> Result<u64> {
            match integrated_state {
                Some((memory, loaded)) => Ok(integrated_offload_host_budget(
                    memory,
                    loaded,
                    options.memory_limit,
                    future,
                )),
                None => Ok(flare_selene::offload::host_pool_budget(future)?),
            }
        };
        let input_window = crate::offload::input_staging_bytes(&contract, |name| {
            cores[0]
                .execution
                .as_ref()?
                .buffers
                .iter()
                .find(|buffer| buffer.name == name)
                .map(|buffer| buffer.nbytes)
        })?;
        let context_limit = self.server_config["max_sequence_tokens"]
            .as_u64()
            .and_then(NonZeroU64::new)
            .ok_or_else(|| invalid("model requires a prepared context ceiling"))?;
        let context = context_limit.get();
        let ceiling = page_ceiling(options.kv_cache_limit, context, active as u64, &contract)?;
        let max_sequence_pages = max_sequence_pages(context_limit, contract.cache.page_tokens)?;
        let minimum_pages = ceiling.map_or(active as u64 * 8192u64.div_ceil(page_tokens), |limit| limit.minimum);
        let capture = options.prefix_cache.pool_only() && self.cluster().is_none();
        let cfg = &options.prefix_cache;
        let compression_requested = cfg.compression != crate::offload::KvCompression::Off;
        let codec_layout = if compression_requested {
            let layout = contract.cache.codec_layout.as_ref().ok_or_else(|| {
                invalid("checkpoint compression requested, but the core was exported without a codec layout")
            })?;
            Some(layout)
        } else {
            None
        };
        let mut geometry = if cfg.enabled() {
            let execution_rows = (active as u64)
                .checked_mul(width)
                .and_then(|n| n.checked_add(1))
                .filter(|&rows| rows < u32::MAX as u64)
                .ok_or_else(|| invalid("cache execution row capacity exceeds state slot IDs"))?;
            cores
                .iter()
                .map(|core| {
                    cache_geometry(
                        core,
                        contract.cache.page_tokens as u64,
                        execution_rows,
                        1,
                        codec_layout,
                    )
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        for g in &mut geometry {
            g.placement = cfg.compression;
        }
        let codec_profile = if compression_requested {
            Some(flare_selene::codec_copy::checked_profile(&geometry).map_err(invalid)?)
        } else {
            None
        };
        let has_pool = cfg.pool.is_some();
        let has_memory = cfg.memory_bytes.unwrap_or(0) != 0 || capture;
        let has_disk = cfg.disk.is_some() && cfg.disk_limit != Some(0);
        let compression_active = compression_requested && (has_pool || has_memory || has_disk);
        let codec_instances =
            (u64::from(has_pool) + u64::from(has_memory) + u64::from(has_disk)).max(1);
        let restore_host = if compression_active {
            let per_tier = geometry
                .iter()
                .try_fold(0u64, |total, g| {
                    let [page, row] = flare_selene::shared::codec_layout::plans(g)
                        .map_err(|e| invalid(format!("invalid codec layout: {e}")))?;
                    let staging = page.original_bytes().max(row.original_bytes()) as u64;
                    let encode = if cfg.compression == crate::offload::KvCompression::Cpu {
                        page.max_packet().max(row.max_packet()) as u64
                    } else {
                        // GPU pinned staging holds up to one page batch (or one row) plus metadata.
                        let page_gpu = flare_selene::shared::gpu_codec::GpuPlan::from_plan(&page)
                            .map_err(|e| invalid(format!("invalid GPU page codec plan: {e}")))?;
                        let row_gpu = flare_selene::shared::gpu_codec::GpuPlan::from_plan(&row)
                            .map_err(|e| invalid(format!("invalid GPU row codec plan: {e}")))?;
                        let batch = flare_selene::shared::gpu_codec::GpuPlan::page_batch_cap(
                            &page_gpu, &row_gpu,
                        );
                        (page_gpu.max_packet() * batch).max(row_gpu.max_packet()) as u64 + (1 << 20)
                    };
                    let share = staging.saturating_add(encode);
                    total
                        .checked_add(share)
                        .ok_or_else(|| invalid("codec restore host scratch overflows memory"))
                })?
                .saturating_mul(codec_instances);
            // Bounded async CPU host-compression wave scratch (pages) + one-rank row staging.
            let async_cpu_scratch = if has_memory && cfg.compression == crate::offload::KvCompression::Cpu {
                let mut page_max_all_ranks = 0u64;
                let mut row_staging_max = 0u64;
                let mut row_encoded_all_ranks = 0u64;
                for g in &geometry {
                    let [page, row] = flare_selene::shared::codec_layout::plans(g)
                        .map_err(|e| invalid(format!("invalid codec layout: {e}")))?;
                    page_max_all_ranks = page_max_all_ranks.saturating_add(page.max_packet() as u64);
                    row_staging_max = row_staging_max
                        .max((row.original_bytes() as u64).saturating_add(row.max_packet() as u64));
                    row_encoded_all_ranks =
                        row_encoded_all_ranks.saturating_add(row.original_bytes() as u64);
                }
                let page_wave =
                    (flare_selene::memory::CPU_COMPRESS_PAGE_SCRATCH_BYTES as u64).max(page_max_all_ranks);
                page_wave.max(row_staging_max.saturating_add(row_encoded_all_ranks))
            } else {
                0
            };
            per_tier.saturating_add(async_cpu_scratch)
        } else {
            0
        };
        let codec_device = if compression_active
            && cfg.compression == crate::offload::KvCompression::Gpu
        {
            let mut per_rank_device = 0u64;
            for g in &geometry {
                let [page, row] = flare_selene::shared::codec_layout::plans(g)
                    .map_err(|e| invalid(format!("invalid GPU codec layout: {e}")))?;
                let page_gpu = flare_selene::shared::gpu_codec::GpuPlan::from_plan(&page)
                    .map_err(|e| invalid(format!("invalid GPU page codec plan: {e}")))?;
                let row_gpu = flare_selene::shared::gpu_codec::GpuPlan::from_plan(&row)
                    .map_err(|e| invalid(format!("invalid GPU row codec plan: {e}")))?;
                let ws = flare_selene::shared::gpu_codec::GpuPlan::workspace_bytes_estimate_pair(
                    &page_gpu, &row_gpu,
                );
                per_rank_device = per_rank_device.max(ws);
            }
            per_rank_device
        } else {
            0
        };
        let (offload_bytes, offload_host, tier_host) = if cfg.enabled() {
            let layout = flare_selene::Layout::new(&geometry)?;
            let staging = input_window;
            let initial_budget = host_budget_for(if capture {
                0
            } else {
                options.prefix_cache.memory_bytes.unwrap_or(0)
            })?;
            let (device, tier_host) = options.prefix_cache.headroom_with_inputs_for_budget(
                self.ranks.len(),
                &layout,
                crate::offload::PrepareInputs {
                    max_active: active,
                    input_staging: staging,
                    shard: self.cluster().map(|cluster| (cluster.rank, cluster.world)),
                    integrated: integrated > 0,
                    max_sequence_pages: Some(max_sequence_pages),
                },
                capture.then_some(minimum_pages),
                initial_budget,
            )?;
            let device = device
                .checked_add(codec_device)
                .ok_or_else(|| invalid("GPU codec workspace overflows device memory"))?;
            let index = if staging == 0 {
                0
            } else {
                flare_selene::input::INDEX_HEADROOM_BYTES
            };
            let host = tier_host
                .checked_add(index)
                .and_then(|n| n.checked_add(restore_host))
                .ok_or_else(|| invalid("prepared input staging overflows host memory"))?;
            (device, host, tier_host)
        } else {
            (0, 0, 0)
        };
        #[cfg(feature = "images")]
        let source_window = if input_window == 0 {
            0
        } else if contract.vision.enabled() {
            let context_tokens = usize::try_from(context)
                .map_err(|_| invalid("prepared context ceiling exceeds usize"))?;
            crate::frontend::images::ImageLimits::for_vision(&contract.vision, context_tokens)?
                .source_retention_bytes()?
        } else {
            crate::frontend::images::ImageLimits::default().source_retention_bytes()?
        };
        #[cfg(not(feature = "images"))]
        let source_window = 0;
        let host_future = planned_host_future(offload_host, input_window, source_window)?;
        let mut available = Vec::new();
        let mut loaded_bytes = Vec::new();
        for (index, (rank, core)) in self.ranks.iter().zip(cores.iter()).enumerate() {
            let (memory, loaded, future, share) = if rank.integrated {
                let memory = MemorySnapshot {
                    free: observations
                        .iter()
                        .zip(&self.ranks)
                        .filter(|(_, r)| r.integrated)
                        .map(|(m, _)| m.free)
                        .min()
                        .unwrap(),
                    total: observations[index].total,
                };
                let fixed = cores
                    .iter()
                    .zip(&self.ranks)
                    .filter(|(_, r)| r.integrated)
                    .try_fold(0u64, |n, (p, _)| {
                        fixed_bytes(p, true).and_then(|bytes| {
                            n.checked_add(bytes)
                                .ok_or_else(|| invalid("shared fixed memory overflow"))
                        })
                    })?;
                let fixed = fixed.checked_add(embedding_host_bytes).ok_or_else(|| {
                    invalid("resident host memory overflows the shared budget")
                })?;
                (
                    memory,
                    fixed.max(initial[index].free.saturating_sub(memory.free)),
                    offload_bytes
                        .saturating_mul(integrated)
                        .saturating_add(host_future),
                    integrated,
                )
            } else {
                (
                    observations[index],
                    fixed_bytes(core, false)?
                        .max(initial[index].free.saturating_sub(observations[index].free)),
                    offload_bytes,
                    1,
                )
            };
            available.push(
                limited_budget(
                    memory,
                    loaded,
                    options.memory_limit,
                    reserve,
                    rank.integrated,
                    future,
                )? / share,
            );
            loaded_bytes.push(loaded / share);
        }
        let peers = if let Some(cluster) = self.cluster() {
            agree.pool(crate::offload::shard::PoolOffer {
                enabled: options.prefix_cache.pool.is_some(),
                identity: if options.prefix_cache.pool.is_some() {
                    super::model::offload_identity(&self.server_config)?
                } else {
                    [0; 32]
                },
                layout: if options.prefix_cache.pool.is_none() {
                    [0; 16]
                } else {
                    flare_selene::geometry::fingerprint(&geometry)
                },
                codec_profile,
                rank: cluster.rank,
                world: cluster.world,
                gpu_uuid: if options.prefix_cache.pool.is_some() {
                    crate::cuda::device_uuid(self.ranks[0].device)?
                } else {
                    [0; 16]
                },
            })?
        } else {
            None
        };
        let mut pool_host_charge = 0u64;
        if let Some(pool) = &options.prefix_cache.pool {
            let minimum = cores
                .iter()
                .map(|core| {
                    row_backing_bytes(core, 1 + active as u64 * width)?
                        .checked_add(bytes(core, 1, minimum_pages)?)
                        .and_then(|n| n.checked_add(min_device_pool_bytes(core).ok()?))
                        .ok_or_else(|| invalid("minimum cache footprint overflow"))
                })
                .collect::<Result<Vec<_>>>()?;
            // Reserve the minimum serving footprint before approving pool registration.
            capacities(
                cores,
                &available,
                active as u64,
                width,
                page_tokens,
                ceiling,
                |_, _| Some(0),
            )?;
            let host = host_budget_for(host_future).map_err(|error| error.to_string());
            let budget = crate::offload::pool::Budget {
                host,
                devices: available
                    .iter()
                    .zip(&minimum)
                    .zip(&self.ranks)
                    .map(|((&available, &minimum), rank)| {
                        (available.saturating_sub(minimum), rank.integrated)
                    })
                    .collect(),
            };
            let uuids = self
                .ranks
                .iter()
                .map(|rank| crate::cuda::device_uuid(rank.device))
                .collect::<Result<Vec<_>>>()?;
            let cluster = self.cluster().map(|cluster| cluster.world);
            let charges = crate::offload::pool::start(
                &mut self.offload,
                flare_selene::pool::PoolBuilder {
                    options: pool,
                    identity: super::model::offload_identity(&self.server_config)?,
                    geometry: &geometry,
                    gpu_uuids: uuids,
                    registration_context: self.ranks[0].context as usize,
                    budget,
                    peers,
                    disk: options.prefix_cache.disk.is_some()
                        && options.prefix_cache.disk_limit != Some(0),
                },
                progress,
                |approved| match cluster {
                    Some(world) => Ok(agree.pool_approved(approved, world)?),
                    None => Ok(true),
                },
            )?;
            for ((available, charge), rank) in available.iter_mut().zip(charges).zip(&self.ranks) {
                *available = available.saturating_sub(charge);
                if rank.integrated {
                    pool_host_charge = pool_host_charge.saturating_add(charge);
                }
            }
        }
        // Reserve per-rank memory for `Prepare async transfers` (GPU MMU page tables and streams
        // on discrete GPUs; full `HOST_POOL + bounce_pool + page_tables + margin` on unified-DRAM
        // integrated GPUs, coordinated with `host_future` / prefix-cache offload) before sizing
        // `DEVICE_POOL` and KV caches so `Start server` cannot OOM.
        let has_async_transfers = cores.iter().any(|core| {
            core.execution
                .as_ref()
                .is_some_and(|exec| !exec.async_transfers.is_empty())
        });
        let mut device_pool_names: Vec<String> = cores[0]
            .allocations
            .iter()
            .filter(|a| a.sizing.as_ref().is_some_and(|s| s.capacity == 2))
            .map(|a| a.name.clone())
            .collect();
        device_pool_names.sort();
        let min_kv_reserve = if has_async_transfers || !device_pool_names.is_empty() {
            let execution_rows = 1 + active as u64 * width;
            let mut reserve_vec = Vec::with_capacity(cores.len());
            for core in cores.iter() {
                let req = row_backing_bytes(core, execution_rows)?
                    .checked_add(bytes(core, 1, minimum_pages)?)
                    .ok_or_else(|| invalid("minimum cache footprint overflow"))?;
                reserve_vec.push(req);
            }
            reserve_vec
        } else {
            Vec::new()
        };
        let min_pool_reserve = if has_async_transfers || !device_pool_names.is_empty() {
            cores
                .iter()
                .map(min_device_pool_bytes)
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        let mut async_transfer_host_total = 0u64;
        let async_transfer_host_caps = if has_async_transfers {
            let discrete_ranks = self.ranks.iter().filter(|r| !r.integrated).count();
            let (discrete_avail, discrete_total) = if discrete_ranks > 0 {
                async_transfer_host_ram(host_future, options.pool_ram_limit.is_none())
            } else {
                (0, 0)
            };
            let mut caps = Vec::with_capacity(cores.len());
            for (idx, ((avail, rank), core)) in available
                .iter_mut()
                .zip(&self.ranks)
                .zip(cores.iter())
                .enumerate()
            {
                let (ram_avail, ram_total, local_ranks) = if rank.integrated {
                    (
                        avail.saturating_sub(
                            min_kv_reserve[idx].saturating_add(min_pool_reserve[idx]),
                        ),
                        observations[idx].total,
                        1,
                    )
                } else {
                    (discrete_avail, discrete_total, discrete_ranks)
                };
                let planned = async_transfer_device_reserve(
                    core,
                    ram_avail,
                    ram_total,
                    local_ranks,
                    options.pool_ram_limit,
                    rank.integrated,
                );
                *avail = avail.saturating_sub(planned.device_reserve);
                async_transfer_host_total =
                    async_transfer_host_total.saturating_add(planned.host_reserve);
                caps.push(planned.host_cap);
            }
            caps
        } else {
            vec![0; cores.len()]
        };
        // Size, agree cluster-wide, and map any `Capacity::DEVICE_POOL` allocations before
        // choosing KV page count, leaving room for execution state rows, minimum KV cache, and
        // minimum footprints of any remaining device pools.
        let mut device_pool_integrated_bytes = 0u64;
        if !device_pool_names.is_empty() {
            let mut per_pool_bounds: Vec<(u64, Vec<(u64, u64)>)> =
                Vec::with_capacity(device_pool_names.len());
            for pool_name in &device_pool_names {
                let mut pool_align = 0u64;
                let mut bounds = Vec::with_capacity(cores.len());
                for core in cores.iter() {
                    let alloc = core
                        .allocations
                        .iter()
                        .find(|a| a.name == *pool_name)
                        .ok_or_else(|| invalid("rank lacks matching device pool allocation"))?;
                    let sizing = alloc.sizing.as_ref().unwrap();
                    let align = alloc.alignment as u64;
                    if pool_align == 0 {
                        pool_align = align;
                    } else if pool_align != align {
                        return Err(invalid(
                            "ranks disagree on device pool allocation alignment",
                        ));
                    }
                    let (min_pool, max_pool) = crate::core::schema::sizing_bounds_bytes(
                        sizing.unit_bytes,
                        sizing.minimum,
                        sizing.maximum,
                        align,
                    )
                    .ok_or_else(|| invalid("device pool extent overflow"))?;
                    bounds.push((min_pool, max_pool));
                }
                per_pool_bounds.push((pool_align, bounds));
            }
            let mut remaining_for_pools = available.clone();
            let mut local_pools = Vec::with_capacity(device_pool_names.len());
            let mut pool_alignments = Vec::with_capacity(device_pool_names.len());
            let mut pool_minimums = Vec::with_capacity(device_pool_names.len());
            for (pool_idx, (pool_name, (pool_align, bounds))) in
                device_pool_names.iter().zip(&per_pool_bounds).enumerate()
            {
                let mut local_min = u64::MAX;
                let mut pool_min_bytes = 0u64;
                for (idx, &(min_pool, max_pool)) in bounds.iter().enumerate() {
                    let later_min_pools: u64 = per_pool_bounds[pool_idx + 1..]
                        .iter()
                        .try_fold(0u64, |acc, (_, later)| {
                            acc.checked_add(later[idx].0)
                                .ok_or_else(|| invalid("minimum device pool footprint overflow"))
                        })?;
                    pool_min_bytes = pool_min_bytes.max(min_pool);
                    let reserved = min_kv_reserve[idx].saturating_add(later_min_pools);
                    let avail_for_pool = remaining_for_pools[idx].saturating_sub(reserved);
                    let cap = options
                        .pool_vram_limit
                        .map(|limit| limit.cap_bytes(avail_for_pool, observations[idx].total));
                    let chosen = crate::async_transfer::resolve_pool_bytes(
                        avail_for_pool,
                        cap,
                        max_pool,
                        *pool_align,
                    );
                    if chosen < min_pool {
                        return Err(invalid(format!(
                            "device pool {pool_name} requires at least {} MiB, but only {} MiB are available",
                            min_pool >> 20,
                            chosen >> 20,
                        )));
                    }
                    local_min = local_min.min(chosen);
                }
                if local_min == u64::MAX {
                    local_min = 0;
                }
                for rem in &mut remaining_for_pools {
                    *rem = rem.saturating_sub(local_min);
                }
                local_pools.push(local_min);
                pool_alignments.push(*pool_align);
                pool_minimums.push(pool_min_bytes);
            }
            let agreed_pools = agree.device_pools(&local_pools)?;
            validate_agreed_device_pools(
                &agreed_pools,
                &local_pools,
                &pool_minimums,
                &pool_alignments,
            )?;
            for (pool_name, agreed_bytes) in device_pool_names.iter().zip(agreed_pools) {
                let mapped_usize = usize::try_from(agreed_bytes)
                    .map_err(|_| invalid("device pool size exceeds usize"))?;
                for (idx, (rank, core)) in self.ranks.iter_mut().zip(cores.iter_mut()).enumerate() {
                    let alloc = core
                        .allocations
                        .iter_mut()
                        .find(|a| a.name == *pool_name)
                        .unwrap();
                    alloc.nbytes = mapped_usize;
                    unsafe {
                        rank.map_device_pool(alloc, mapped_usize)?;
                    }
                    if let Some(exec) = core.execution.as_mut() {
                        for buf in &mut exec.buffers {
                            if buf
                                .reference
                                .as_ref()
                                .is_some_and(|r| r.allocation == *pool_name && r.offset == 0)
                            {
                                resize_device_pool_buffer(buf, agreed_bytes);
                            }
                        }
                    }
                    available[idx] = available[idx].saturating_sub(agreed_bytes);
                    if rank.integrated {
                        device_pool_integrated_bytes =
                            device_pool_integrated_bytes.saturating_add(agreed_bytes);
                    }
                }
            }
        }
        let capture_layout = capture.then(|| flare_selene::Layout::new(&geometry)).transpose()?;
        let host_growth = if capture {
            host_budget_for(
                host_future
                    .saturating_add(pool_host_charge)
                    .saturating_add(async_transfer_host_total)
                    .saturating_add(device_pool_integrated_bytes),
            )?
        } else {
            0
        };
        let virtual_pages = cores
            .iter()
            .flat_map(|p| &p.allocations)
            .filter_map(|a| a.sizing.as_ref().filter(|s| s.capacity == 1))
            .map(|s| s.maximum)
            .min()
            .unwrap();
        let elastic_setup = if let Some(elastic_spec) = contract.elastic_expert_cache.as_ref() {
            let bands_yield_order = super::elastic::validate_contract(elastic_spec)?;
            let mut kv_geometry: Option<(u64, u64, u64)> = None;
            for core in cores.iter() {
                let kv_allocs: Vec<_> = core
                    .allocations
                    .iter()
                    .filter(|a| a.sizing.as_ref().is_some_and(|s| s.capacity == 1))
                    .collect();
                if kv_allocs.len() != 1 {
                    return Err(invalid(
                        "elastic expert cache requires a single paged KV cache plane",
                    ));
                }
                let kv = kv_allocs[0];
                let sizing = kv.sizing.as_ref().unwrap();
                let tuple = (sizing.unit_bytes, kv.alignment as u64, kv.extent() as u64);
                if let Some(prev) = kv_geometry {
                    if prev != tuple {
                        return Err(invalid(
                            "ranks disagree on paged KV cache geometry for elastic expert cache",
                        ));
                    }
                } else {
                    kv_geometry = Some(tuple);
                }
            }
            let (plane0_unit_bytes, plane0_alignment, plane0_extent) = kv_geometry.unwrap();
            let (band_bytes, elastic_total_bytes) = super::elastic::band_byte_totals(
                &self.ranks,
                &bands_yield_order,
                plane0_alignment,
            )?;
            if elastic_total_bytes >= plane0_extent {
                return Err(invalid(
                    "paged KV virtual extent cannot fit elastic expert bands",
                ));
            }
            let max_base_bytes =
                (plane0_extent - elastic_total_bytes) / plane0_alignment * plane0_alignment;
            let max_base_pages = max_base_bytes / plane0_unit_bytes;
            let elastic_pages = elastic_total_bytes / plane0_unit_bytes;
            let base_max = ceiling.map_or(max_base_pages, |limit| limit.maximum.min(max_base_pages));
            let base_min = minimum_pages.saturating_sub(elastic_pages).max(1).min(base_max);
            Some((
                elastic_spec,
                bands_yield_order,
                band_bytes,
                elastic_total_bytes,
                plane0_unit_bytes,
                plane0_alignment,
                max_base_bytes,
                PageLimit {
                    minimum: base_min,
                    maximum: base_max,
                },
            ))
        } else {
            None
        };
        let planning_ceiling = elastic_setup
            .as_ref()
            .map(|setup| setup.7)
            .or(ceiling);
        let elastic_enabled = elastic_setup.is_some();
        let growth_fn = |rank: usize, pages: u64| {
            let Some(layout) = &capture_layout else {
                return Some(0);
            };
            let shared = if self.ranks[rank].integrated { integrated } else { 0 };
            capture_growth(
                layout,
                capture_chain_pages(pages, max_sequence_pages),
                tier_host,
                host_growth,
                shared,
            )
        };
        let (mut requested_dedicated, explicit_dedicated) =
            configured_dedicated_snapshot_rows(cfg.enabled(), elastic_enabled, active as u64, None);
        if !explicit_dedicated && cfg.enabled() && elastic_enabled {
            if let Ok((_, base_pages_est, _, _)) = capacities_with_dedicated(
                cores,
                &available,
                active as u64,
                width,
                page_tokens,
                planning_ceiling,
                0,
                0,
                &growth_fn,
            ) {
                requested_dedicated = configured_dedicated_snapshot_rows(
                    true,
                    true,
                    active as u64,
                    Some(base_pages_est),
                )
                .0;
            }
        }
        let dedicated_base_page_floor = if !explicit_dedicated && elastic_enabled {
            1024
        } else {
            0
        };
        let (local_rows, local_pages, _, local_dedicated) = capacities_with_dedicated(
            cores,
            &available,
            active as u64,
            width,
            page_tokens,
            planning_ceiling,
            requested_dedicated,
            dedicated_base_page_floor,
            &growth_fn,
        )?;
        // Fewer pages only shrink KV, and fewer rows only the snapshot slots aliased into it, so
        // the smallest capacity any rank can back fits every rank.
        let (mut rows, agreed_base_pages) = agree.caches((local_rows, local_pages))?;
        let execution = 1 + active as u64 * width;
        let dedicated_snapshots = local_dedicated.min(rows.saturating_sub(execution));
        if rows > local_rows || agreed_base_pages > local_pages || rows < execution {
            return Err(invalid(
                "ranks agreed on a cache capacity this rank cannot back",
            ));
        }
        let (pages, elastic_plan) = if let Some((
            elastic_spec,
            bands_yield_order,
            band_bytes,
            elastic_total_bytes,
            plane0_unit_bytes,
            plane0_alignment,
            max_base_bytes,
            _,
        )) = elastic_setup
        {
            let base_bytes_aligned = ((agreed_base_pages * plane0_unit_bytes)
                .div_ceil(plane0_alignment)
                * plane0_alignment)
                .min(max_base_bytes);
            let total_mapped_bytes = base_bytes_aligned
                .checked_add(elastic_total_bytes)
                .ok_or_else(|| invalid("elastic KV cache mapped size overflow"))?;
            let mut total_pages = (total_mapped_bytes / plane0_unit_bytes).min(virtual_pages);
            if let Some(limit) = ceiling {
                total_pages = total_pages.min(limit.maximum);
            }
            if total_pages < minimum_pages {
                return Err(invalid(format!(
                    "elastic KV capacity ({total_pages} pages) is below minimum required ({minimum_pages} pages)"
                )));
            }
            let elastic_start_page = base_bytes_aligned / plane0_unit_bytes;
            let snapshot_limit_bytes =
                (elastic_start_page * plane0_unit_bytes) / plane0_alignment * plane0_alignment;
            let snapshot_pages_cap = snapshot_limit_bytes / plane0_unit_bytes;
            let snapshot_backed_bytes =
                (snapshot_pages_cap * plane0_unit_bytes).div_ceil(plane0_alignment)
                    * plane0_alignment;
            // Ensure aliased continuation snapshots alias strictly inside [0 .. snapshot_backed_bytes)
            // so no snapshot row can ever conflict with an elastic expert band.
            let fixed_rows = execution + dedicated_snapshots;
            for core in cores.iter() {
                let allowed_row_bytes = bytes(core, 0, fixed_rows)? + snapshot_backed_bytes;
                while rows > fixed_rows && bytes(core, 0, rows)? > allowed_row_bytes {
                    rows -= 1;
                }
            }
            let initial_active_slots =
                super::elastic::resolve_initial_active_slots(elastic_spec, &bands_yield_order)?;
            (
                total_pages,
                Some(ElasticCachePlan {
                    spec: elastic_spec,
                    bands_yield_order,
                    band_bytes,
                    base_bytes_aligned,
                    snapshot_pages_cap,
                    elastic_start_page,
                    total_mapped_bytes,
                    initial_active_slots,
                }),
            )
        } else {
            (agreed_base_pages, None)
        };
        let limiting = if ceiling.is_some_and(|limit| pages == limit.maximum) {
            options.kv_cache_limit.to_string()
        } else if pages == virtual_pages {
            "prepared extent".into()
        } else {
            "memory".into()
        };
        let gib = |values: &[u64]| {
            let format = |n: u64| format!("{:.2}", n as f64 / (1u64 << 30) as f64);
            let low = format(*values.iter().min().unwrap());
            let high = format(*values.iter().max().unwrap());
            if low == high {
                low
            } else {
                format!("{low}–{high}")
            }
        };
        let mut summary = format!(
            "per GPU: {} GiB loaded · {} GiB cache budget",
            gib(&loaded_bytes),
            gib(&available),
        );
        match options
            .memory_limit
            .unwrap_or(MemoryLimit::Reserve(reserve - HEADROOM_BYTES))
        {
            MemoryLimit::Reserve(0) => {}
            MemoryLimit::Reserve(bytes) => {
                summary.push_str(&format!(" · reserve {}", MemoryLimit::Bytes(bytes)));
            }
            MemoryLimit::Bytes(bytes) => {
                summary.push_str(&format!(" · limit {}", MemoryLimit::Bytes(bytes)));
            }
            MemoryLimit::Fraction(fraction) => {
                summary.push_str(&format!(" · limit {}% of GPU memory", fraction * 100.0));
            }
        }
        match options.kv_cache_limit {
            KvCacheLimit::Memory => {}
            KvCacheLimit::Context => summary.push_str(" · KV capped at 1 context"),
            KvCacheLimit::Concurrency => {
                summary.push_str(&format!(" · KV capped at {active} contexts"));
            }
        }
        let planned_offload_host = if capture {
            let layout = capture_layout.as_ref().unwrap();
            let chain_bytes = capture_chain_pages(pages, max_sequence_pages)
                .saturating_add(layout.row_slots() as u64)
                .saturating_mul(layout.page_record_bytes);
            Some(tier_host.max(chain_bytes))
        } else if cfg.enabled() {
            Some(tier_host.saturating_sub(cfg.memory_bytes.unwrap_or(0)))
        } else {
            None
        };
        let total_snaps = rows - execution;
        let snap_summary = if dedicated_snapshots > 0 {
            format!(
                "{total_snaps} snapshot slots ({dedicated_snapshots} dedicated + {} shared)",
                total_snaps.saturating_sub(dedicated_snapshots)
            )
        } else {
            format!("{total_snaps} shared snapshot slots")
        };
        if let Some(plan) = &elastic_plan {
            summary.push_str(&format!(
                " · {pages} max KV pages ({} base + {} elastic) · {snap_summary}",
                plan.elastic_start_page,
                pages.saturating_sub(plan.elastic_start_page),
            ));
        } else {
            summary.push_str(&format!(" · {pages} KV pages · {snap_summary}"));
        }
        #[cfg(target_os = "linux")]
        let meminfo_warning = if self.ranks.iter().any(|rank| rank.integrated) {
            LinuxMemInfo::read().and_then(|info| {
                append_integrated_meminfo(&mut summary, info, limiting == "memory")
            })
        } else {
            None
        };
        progress.phase("Plan cache", None).finish(summary);
        #[cfg(target_os = "linux")]
        if let Some(warning) = meminfo_warning {
            eprintln!("{warning}");
        }
        unsafe {
            self.allocate_cache_capacity(
                cores,
                progress,
                &contract,
                codec_layout,
                cfg.compression,
                rows,
                pages,
                execution,
                dedicated_snapshots,
                &limiting,
                elastic_plan.as_ref(),
            )?;
        }
        Ok(PlannedHostBudgets {
            offload_host: planned_offload_host,
            max_sequence_pages,
            async_transfer_host_caps,
        })
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn allocate_cache_capacity(
        &mut self,
        cores: &mut [Core],
        progress: &StartupProgress,
        contract: &crate::model::PreparedContract,
        codec_layout: Option<&CodecLayout>,
        compression: crate::offload::KvCompression,
        rows: u64,
        pages: u64,
        execution: u64,
        dedicated_snapshots: u64,
        limiting: &str,
        elastic_plan: Option<&ElasticCachePlan<'_>>,
    ) -> Result<()> {
        let snapshots = rows - execution;
        // Scheduler page ids count the model contract's tokens per page, which
        // exceeds the physical page when pages are sharded across ranks.
        let logical_page_tokens = contract.cache.page_tokens as u64;
        let layout_pages = elastic_plan.map_or(pages, |plan| plan.snapshot_pages_cap);
        let mut layout_geometry = cores
            .iter()
            .map(|core| cache_geometry(core, logical_page_tokens, rows, layout_pages, codec_layout))
            .collect::<Result<Vec<_>>>()?;
        for g in &mut layout_geometry {
            g.placement = compression;
        }
        let mut layouts = cores
            .iter()
            .zip(&layout_geometry)
            .map(|(core, geometry)| {
                let alignment = |name: &str| {
                    core.allocations
                        .iter()
                        .find(|a| a.name == name)
                        .unwrap()
                        .alignment as u64
                };
                super::cache_memory::Layout::new_with_dedicated(
                    geometry,
                    rows - snapshots,
                    dedicated_snapshots,
                    &geometry
                        .planes
                        .iter()
                        .map(|p| alignment(&p.name))
                        .collect::<Vec<_>>(),
                    alignment(&geometry.row.name),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let (original, planned) = super::cache_memory::compact_cache_layouts(
            &self.ranks, &layout_geometry, &mut layouts, execution,
            super::cache_memory::local_handle_limit(std::env::consts::OS, self.cluster().is_some()),
        )?;
        if original != planned {
            progress.phase("Place cache backing", None).finish(format!(
                "{original} → {planned} estimated VMM handles across {} local GPUs",
                self.ranks.len(),
            ));
        }
        if let Some(plan) = elastic_plan {
            let elastic_start = plan.elastic_start_page as u32;
            for (layout, geom) in layouts.iter_mut().zip(&layout_geometry) {
                layout.extend_aliases_for_backing(geom, execution, elastic_start);
            }
        }
        let mut aliases = vec![u32::MAX..0; snapshots as usize];
        for layout in &layouts {
            for (union, range) in aliases.iter_mut().zip(&layout.aliases) {
                if !range.is_empty() {
                    union.start = union.start.min(range.start);
                    union.end = union.end.max(range.end);
                }
            }
        }
        for range in &mut aliases {
            if range.start >= range.end {
                *range = 0..0;
            }
        }
        let mut geometry = if elastic_plan.is_some() {
            let mut full = cores
                .iter()
                .map(|core| cache_geometry(core, logical_page_tokens, rows, pages, codec_layout))
                .collect::<Result<Vec<_>>>()?;
            for g in &mut full {
                g.placement = compression;
            }
            full
        } else {
            layout_geometry
        };
        for geometry in &mut geometry {
            geometry.snapshot_pages = aliases.clone();
        }
        let elastic_manifest = if let Some(plan) = elastic_plan {
            Some(super::elastic::build_manifest(
                plan.spec,
                &plan.bands_yield_order,
                &plan.band_bytes,
                plan.base_bytes_aligned,
                geometry[0].planes[0].unit_bytes,
                logical_page_tokens,
                pages,
                plan.initial_active_slots,
            )?)
        } else {
            None
        };
        let mut gpu_bytes = 0;
        for core in cores.iter_mut() {
            gpu_bytes += row_backing_bytes(core, (rows - snapshots) + dedicated_snapshots)?
                + elastic_plan.map_or_else(|| bytes(core, 1, pages), |plan| Ok(plan.base_bytes_aligned))?;
            for allocation in &mut core.allocations {
                if let Some(sizing) = allocation.sizing.as_ref() {
                    if sizing.capacity == 2 {
                        continue;
                    }
                    if sizing.capacity == 1
                        && let Some(plan) = elastic_plan
                    {
                        allocation.nbytes = plan.total_mapped_bytes as usize;
                    } else {
                        let units = if sizing.capacity == 0 { rows } else { pages };
                        allocation.nbytes =
                            (units * sizing.unit_bytes).div_ceil(allocation.alignment as u64) as usize
                                * allocation.alignment;
                    }
                }
            }
            for buffer in &mut core.execution.as_mut().unwrap().buffers {
                let Some(reference) = &buffer.reference else {
                    continue;
                };
                let allocation = core
                    .allocations
                    .iter()
                    .find(|a| a.name == reference.allocation)
                    .unwrap();
                if buffer.name == "state_pool" {
                    buffer.shape[0] = rows;
                    buffer.nbytes = rows * buffer.shape[1];
                } else if contract.cache.regions.iter().any(|r| {
                    r.storage.buffer == buffer.name
                        && matches!(
                            r.kind,
                            crate::model::contract::HistoryKind::PagedKeyValue
                                | crate::model::contract::HistoryKind::PagedLatent
                        )
                }) {
                    let unit = buffer.nbytes / buffer.shape[0];
                    if reference.offset != 0
                        || pages
                            .checked_mul(unit)
                            .is_none_or(|end| end > allocation.nbytes as u64)
                    {
                        return Err(invalid("paged history view exceeds physical cache backing"));
                    }
                    buffer.shape[0] = pages;
                    buffer.nbytes = pages * unit;
                }
            }
        }
        let phase = progress.phase("Allocate cache", Some(gpu_bytes));
        let elastic_map_arg = elastic_plan
            .map(|plan| (plan.base_bytes_aligned, plan.bands_yield_order.as_slice()));
        for (((rank, core), geometry), layout) in self
            .ranks
            .iter_mut()
            .zip(cores.iter())
            .zip(&geometry)
            .zip(&layouts)
        {
            unsafe {
                rank.allocate_shared_cache(core, geometry, layout, elastic_map_arg)?;
            }
        }
        // Publish capacities only after every rank has mapped and granted its cache.
        for ((rank, core), geometry) in self.ranks.iter_mut().zip(cores.iter_mut()).zip(geometry) {
            unsafe {
                rank.driver.check(
                    "cuCtxSetCurrent",
                    (rank.driver.context_set)(rank.context),
                )?;
                rank.cache = Some(geometry);
                rank.elastic = elastic_manifest.clone();
                let binding = core
                    .execution
                    .as_ref()
                    .unwrap()
                    .buffers
                    .iter()
                    .find(|b| b.name == "memory_capacity")
                    .filter(|b| b.dtype == "int64" && b.shape == [2] && b.nbytes == 16)
                    .ok_or_else(|| invalid("model lacks runtime memory capacity binding"))?;
                let reference = binding
                    .reference
                    .as_ref()
                    .ok_or_else(|| invalid("memory capacity lacks a storage reference"))?;
                let address = rank.allocations[&reference.allocation].address + reference.offset;
                let values = [rows, pages];
                rank.driver.check(
                    "cuMemcpyHtoD_v2",
                    (rank.driver.upload)(address, values.as_ptr().cast(), 16),
                )?;
                rank.execution = core.execution.clone();
            }
        }
        for core in &mut *cores {
            for allocation in &mut core.allocations {
                allocation.sizing = None;
            }
        }
        self.server_config["state_rows"] = (rows - 1).into();
        self.server_config["snapshots"] = snapshots.into();
        self.server_config["pages"] = pages.into();
        phase.finish(format!(
            "{:.1} GiB · {} KV tokens · {snapshots} shared snapshot slots · limited by {limiting}",
            gpu_bytes as f64 / (1u64 << 30) as f64,
            pages * logical_page_tokens,
        ));
        if let Some(plan) = elastic_plan {
            let seed_phase = progress.phase("Seed elastic experts", None);
            let spec = plan.spec;
            let seed_slots = plan.initial_active_slots;
            let results: Vec<Result<()>> = std::thread::scope(|scope| {
                let handles: Vec<_> = self
                    .ranks
                    .iter_mut()
                    .zip(cores.iter())
                    .map(|(rank, core)| {
                        scope.spawn(move || unsafe {
                            rank.warm_seed_elastic(core, spec, seed_slots)
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| {
                        h.join()
                            .unwrap_or_else(|_| Err(invalid("elastic warm-seed thread panicked")))
                    })
                    .collect()
            });
            for result in results {
                result?;
            }
            seed_phase.finish(format!(
                "{}/{} slots · {} layers · {} bands",
                seed_slots,
                spec.max_slots,
                spec.layers.len(),
                plan.bands_yield_order.len(),
            ));
        }
        Ok(())
    }
}

/// Codec fields name execution buffers. Each rank binds those views to its own allocations.
fn codec_fields(core: &Core, layout: &CodecLayout) -> Option<Vec<CodecField>> {
    if layout.revision != 1 {
        return None;
    }
    let buffers: HashMap<_, _> = core
        .execution
        .as_ref()?
        .buffers
        .iter()
        .map(|buffer| (buffer.name.as_str(), buffer))
        .collect();
    let units: HashMap<_, _> = core
        .allocations
        .iter()
        .filter_map(|a| Some((a.name.as_str(), a.sizing.as_ref()?.unit_bytes)))
        .collect();
    layout
        .fields
        .iter()
        .map(|field| {
            let view = buffers.get(field.buffer.as_str())?;
            let reference = view.reference.as_ref()?;
            let offset = reference.offset.checked_add(field.offset)?;
            let unit = *units.get(reference.allocation.as_str())?;
            if field.offset.checked_add(field.length)? > view.nbytes
                || offset.checked_add(field.length)? > unit
            {
                return None;
            }
            Some(CodecField {
                buffer: reference.allocation.clone(),
                offset,
                length: field.length,
                encoding: field.encoding,
            })
        })
        .collect()
}

/// Update an execution buffer view whose backing allocation is a runtime-sized `DEVICE_POOL`
/// to match the agreed physical byte count while preserving trailing row dimensions.
fn resize_device_pool_buffer(buf: &mut super::protobuf::wire::Buffer, agreed_bytes: u64) {
    let elem_bytes = match buf.dtype.as_str() {
        "uint8" | "int8" | "bool" | "float8_e4m3fn" | "float8_e5m2" => 1u64,
        "float16" | "bfloat16" | "int16" | "uint16" => 2u64,
        "float32" | "int32" | "uint32" => 4u64,
        "float64" | "int64" | "uint64" => 8u64,
        _ => 1u64,
    };
    let row_elems = buf.shape.get(1..).map_or(1u64, |tail| {
        tail.iter().copied().fold(1u64, u64::saturating_mul)
    });
    let row_bytes = row_elems.saturating_mul(elem_bytes).max(1);
    let units = agreed_bytes / row_bytes;
    buf.nbytes = units.saturating_mul(row_bytes);
    if !buf.shape.is_empty() {
        buf.shape[0] = units;
    }
}

/// The row plane and page planes of one rank in name order, read before
/// the sizing records are consumed. Peer allocations never carry sizing.
pub(super) fn cache_geometry(
    core: &Core,
    page_tokens: u64,
    rows: u64,
    pages: u64,
    layout: Option<&CodecLayout>,
) -> Result<CacheGeometry> {
    let mut row = None;
    let mut planes = Vec::new();
    for allocation in &core.allocations {
        let Some(sizing) = allocation.sizing.as_ref() else {
            continue;
        };
        let plane = Plane {
            name: allocation.name.clone(),
            address: allocation
                .address
                .ok_or_else(|| invalid("runtime-sized allocation lacks an address"))?,
            unit_bytes: sizing.unit_bytes,
        };
        if sizing.capacity == 0 {
            if row.replace(plane).is_some() {
                return Err(invalid(
                    "rank declares more than one continuation-row allocation",
                ));
            }
        } else if sizing.capacity == 1 {
            planes.push(plane);
        }
    }
    planes.sort_unstable_by(|a, b| a.name.cmp(&b.name));
    let codec_fields = match layout {
        Some(l) => codec_fields(core, l).ok_or_else(|| {
            invalid("core codec layout does not match its execution buffer views")
        })?,
        None => Vec::new(),
    };
    let geometry = CacheGeometry {
        placement: Default::default(),
        codec_fields,
        snapshot_pages: Vec::new(),
        page_tokens,
        page_capacity: pages,
        row_capacity: rows,
        row: row.ok_or_else(|| invalid("rank lacks a continuation-row allocation"))?,
        planes,
    };
    geometry.validate()?;
    Ok(geometry)
}

#[cfg(test)]
mod codec_layout_tests;

#[cfg(test)]
mod tests {
    use super::super::{
        format::{Allocation, Context, Memory},
        protobuf::wire::Sizing,
    };
    use super::*;

    #[test]
    fn integrated_memory_includes_reclaimable_ram_but_not_swap() {
        let info = "MemFree: 1024 kB\nMemAvailable: 8388608 kB\nSwapFree: 16777216 kB\n";
        assert_eq!(shared_available(info, 16 << 30).unwrap(), 8 << 30);
        assert_eq!(shared_available(info, 4 << 30).unwrap(), 4 << 30);
        for invalid in [
            "MemFree: 1024 kB\nSwapFree: 16777216 kB\n",
            "MemAvailable: -1 kB",
            "MemAvailable: 1024 MB",
            "MemAvailable: 18446744073709551615 kB",
        ] {
            assert!(shared_available(invalid, usize::MAX).is_err());
        }
    }

    #[cfg(windows)]
    #[test]
    fn windows_commit_adds_each_page_file_growth() {
        let entry = |next, total, maximum| PageFile {
            next_entry_offset: next,
            total_size: total,
            total_in_use: 0,
            peak_usage: 0,
            name: unsafe { std::mem::zeroed() },
            minimum_size: 0,
            maximum_size: maximum,
        };
        // Names follow each entry, so the second entry starts beyond the first one's size.
        let mut entries = vec![0u8; 64 + size_of::<PageFile>()];
        unsafe {
            entries.as_mut_ptr().cast::<PageFile>().write_unaligned(entry(64, 100, 300));
            entries.as_mut_ptr().add(64).cast::<PageFile>().write_unaligned(entry(0, 50, 80));
        }
        assert_eq!(page_file_growth(&entries, 4096), (200 + 30) * 4096);
        // A page file larger than its maximum contributes no growth, and the walk stops
        // at the returned length.
        unsafe {
            entries.as_mut_ptr().add(64).cast::<PageFile>().write_unaligned(entry(0, 90, 80));
        }
        assert_eq!(page_file_growth(&entries, 4096), 200 * 4096);
        assert_eq!(page_file_growth(&entries[..64], 4096), 200 * 4096);
        assert_eq!(page_file_growth(&[], 4096), 0);
        assert!(commit_available().unwrap() > 0);
    }

    #[test]
    fn serving_headroom_preserves_the_user_reserve() {
        assert_eq!(headroom(&serde_json::json!({})).unwrap(), 64 << 20);
        assert_eq!(
            headroom(&serde_json::json!({"reserve_bytes": 2u64 << 30})).unwrap(),
            (2 << 30) + (64 << 20)
        );
        for reserve in [
            serde_json::json!(-1),
            serde_json::json!(1.5),
            serde_json::json!("0"),
            serde_json::json!(null),
            serde_json::json!(u64::MAX),
        ] {
            assert!(headroom(&serde_json::json!({"reserve_bytes": reserve})).is_err());
        }
    }

    #[test]
    fn integrated_gpus_keep_host_memory_for_the_server_beyond_the_reserve() {
        let gib = 1u64 << 30;
        assert_eq!(budget(40 * gib, 120 * gib, 5 * gib, false, false), 35 * gib);
        // Two GiB for the server and a twentieth of memory for the system.
        assert_eq!(budget(40 * gib, 120 * gib, 5 * gib, true, false), 27 * gib);
        assert_eq!(budget(40 * gib, 120 * gib, 0, true, false), 32 * gib);
        assert_eq!(budget(6 * gib, 120 * gib, 0, true, false), 0);
        // Explicit memory limit drops both the host server bytes and the 5% system reserve.
        assert_eq!(budget(40 * gib, 120 * gib, 5 * gib, true, true), 35 * gib);
        // Small integrated SoCs (<= 16 GiB) scale host headroom down to 64 MiB.
        assert_eq!(
            budget(4 * gib, 8 * gib, 0, true, false),
            4 * gib - ((64 << 20) + (8 * gib) / 20)
        );
    }

    #[test]
    fn integrated_offload_host_budget_matches_small_soc_scaling_and_explicit_limits() {
        let mib = 1u64 << 20;
        let gib = 1u64 << 30;
        let orin8 = MemorySnapshot {
            free: 3 * gib,
            total: 8 * gib,
        };
        // Default uses scaled 64 MiB + total/20 reserve.
        assert_eq!(
            integrated_offload_host_budget(orin8, 4 * gib, None, 512 * mib),
            3 * gib - 512 * mib - (64 * mib + (8 * gib) / 20)
        );
        // Explicit reserve replaces implicit host/system reserve.
        assert_eq!(
            integrated_offload_host_budget(
                orin8,
                4 * gib,
                Some(MemoryLimit::Reserve(256 * mib)),
                512 * mib
            ),
            3 * gib - 256 * mib - 512 * mib
        );
        // Explicit occupied cap bounds host supply by remaining cap without implicit reserve.
        assert_eq!(
            integrated_offload_host_budget(
                orin8,
                4 * gib,
                Some(MemoryLimit::Bytes(6 * gib)),
                512 * mib
            ),
            2 * gib - 512 * mib
        );

        // Disk-only offload on integrated GPUs stays bounded at two streaming windows
        // (`intake_slots(layout, 1)`) even when an explicit `--memory-limit` unlocks
        // extra unified memory, leaving the difference for GPU KV pages, while warm+disk
        // retains concurrency-scaled intake under the same explicit/SoC budget.
        let geometry = vec![flare_selene::testing::geometry(64, &[("kv", 1 << 20)], 8 << 20)];
        let layout = flare_selene::Layout::new(&geometry).unwrap();
        let active = 16;
        let bounded =
            flare_selene::offload::intake_slots(&layout, 1) as u64 * layout.page_record_bytes;
        let full =
            flare_selene::offload::intake_slots(&layout, active) as u64 * layout.page_record_bytes;
        assert!(bounded < full);
        let inputs = crate::offload::PrepareInputs {
            max_active: active,
            input_staging: 0,
            shard: None,
            integrated: true,
            max_sequence_pages: None,
        };
        let disk_only = crate::offload::PrefixCacheOffload {
            memory_bytes: Some(0),
            disk: Some("records".into()),
            disk_limit: Some(10 * gib),
            ..Default::default()
        };
        let gb10 = MemorySnapshot {
            free: 90 * gib,
            total: 128 * gib,
        };
        let limit = Some(MemoryLimit::Bytes(100 * gib));
        let initial_disk_budget = integrated_offload_host_budget(gb10, 20 * gib, limit, 0);
        assert_eq!(initial_disk_budget, 80 * gib);
        let (disk_dev, disk_host) = disk_only
            .headroom_with_inputs_for_budget(1, &layout, inputs, None, initial_disk_budget)
            .unwrap();
        assert_eq!(disk_host, bounded);
        let kv_budget =
            limited_budget(gb10, 20 * gib, limit, HEADROOM_BYTES, true, disk_dev + disk_host)
                .unwrap();
        assert_eq!(kv_budget, 80 * gib - (disk_dev + bounded));

        let warm_bytes = 64 * mib;
        let warm_and_disk = crate::offload::PrefixCacheOffload {
            memory_bytes: Some(warm_bytes),
            ..disk_only
        };
        let orin_warm_budget = integrated_offload_host_budget(orin8, 4 * gib, None, warm_bytes);
        let (_, warm_host) = warm_and_disk
            .headroom_with_inputs_for_budget(1, &layout, inputs, None, orin_warm_budget)
            .unwrap();
        assert_eq!(warm_host, warm_bytes + bounded);
        let discrete_inputs = crate::offload::PrepareInputs {
            integrated: false,
            ..inputs
        };
        let (_, discrete_warm_host) = warm_and_disk
            .headroom_with_inputs_for_budget(1, &layout, discrete_inputs, None, orin_warm_budget)
            .unwrap();
        assert_eq!(discrete_warm_host, warm_bytes + full);
    }

    #[test]
    fn occupied_limits_include_loaded_resources_and_use_total_capacity() {
        let gib = 1u64 << 30;
        let memory = MemorySnapshot {
            free: 40 * gib,
            total: 100 * gib,
        };
        let legacy = 5 * gib + HEADROOM_BYTES;
        assert_eq!(
            limited_budget(memory, 20 * gib, None, legacy, false, 0).unwrap(),
            35 * gib - HEADROOM_BYTES
        );
        // An explicit limit replaces the default reserve without adding hidden headroom.
        assert_eq!(
            limited_budget(
                memory,
                20 * gib,
                Some(MemoryLimit::Bytes(30 * gib)),
                legacy,
                false,
                gib
            )
            .unwrap(),
            9 * gib
        );
        assert_eq!(
            limited_budget(
                memory,
                20 * gib,
                Some(MemoryLimit::Fraction(0.5)),
                legacy,
                false,
                0
            )
            .unwrap(),
            30 * gib
        );
        assert_eq!(
            limited_budget(
                memory,
                20 * gib,
                Some(MemoryLimit::Reserve(10 * gib)),
                legacy,
                false,
                0
            )
            .unwrap(),
            30 * gib
        );
        // Other processes still bound the physical supply, even when our cap is larger.
        let busy = MemorySnapshot {
            free: gib,
            ..memory
        };
        assert_eq!(
            limited_budget(
                busy,
                20 * gib,
                Some(MemoryLimit::Bytes(80 * gib)),
                legacy,
                false,
                0
            )
            .unwrap(),
            gib
        );
        assert_eq!(
            limited_budget(
                memory,
                30 * gib,
                Some(MemoryLimit::Bytes(30 * gib)),
                legacy,
                false,
                0
            )
            .unwrap(),
            0
        );
        assert!(
            limited_budget(
                memory,
                30 * gib,
                Some(MemoryLimit::Bytes(30 * gib - 1)),
                legacy,
                false,
                0
            )
            .is_err()
        );
        assert!(
            limited_budget(
                memory,
                u64::MAX,
                Some(MemoryLimit::Bytes(u64::MAX)),
                legacy,
                false,
                1
            )
            .is_err()
        );
    }

    #[test]
    fn integrated_budgets_charge_later_host_allocations_only_by_default() {
        let gib = 1u64 << 30;
        let memory = MemorySnapshot {
            free: 60 * gib,
            total: 100 * gib,
        };
        // Explicit limit uses exact loaded + future allocations without hidden reserves.
        assert_eq!(
            limited_budget(
                memory,
                20 * gib,
                Some(MemoryLimit::Bytes(40 * gib)),
                HEADROOM_BYTES,
                true,
                8 * gib
            )
            .unwrap(),
            12 * gib
        );
        // Without an explicit limit, retain default headroom, host allowance, and the 5% system share.
        assert_eq!(
            limited_budget(memory, 20 * gib, None, HEADROOM_BYTES, true, 8 * gib).unwrap(),
            45 * gib - HEADROOM_BYTES
        );
        let plentiful = MemorySnapshot {
            free: 120 * gib,
            ..memory
        };
        assert_eq!(
            limited_budget(plentiful, 0, None, HEADROOM_BYTES, true, 0).unwrap(),
            93 * gib - HEADROOM_BYTES
        );
    }

    #[test]
    fn history_limits_round_each_context_and_use_bound_page_table_offsets() {
        use crate::model::contract::{HistoryKind, PageTableView};
        let mut contract = crate::model::testing::metadata();
        contract.cache.page_tokens = 128;
        contract.cache.page_tables = vec![
            PageTableView {
                buffer: contract.graphs[0].inputs[0].buffer.clone(),
                page_offset: 2,
            },
            PageTableView {
                buffer: "unused-draft-table".into(),
                page_offset: 999,
            },
        ];
        // Cache storage semantics do not select a different sizing policy.
        for kind in [
            HistoryKind::PagedKeyValue,
            HistoryKind::PagedLatent,
            HistoryKind::SlidingWindow,
            HistoryKind::RecurrentState,
        ] {
            for region in &mut contract.cache.regions {
                region.kind = kind;
            }
            assert_eq!(
                page_ceiling(KvCacheLimit::Memory, 1025, 3, &contract).unwrap(),
                None
            );
            assert_eq!(
                page_ceiling(KvCacheLimit::Context, 1025, 3, &contract).unwrap(),
                Some(PageLimit {
                    minimum: 9,
                    maximum: 15
                })
            );
            assert_eq!(
                page_ceiling(KvCacheLimit::Concurrency, 1025, 3, &contract).unwrap(),
                Some(PageLimit {
                    minimum: 9,
                    maximum: 33
                })
            );
        }
        let mut overflow = contract.clone();
        overflow.cache.page_tokens = 1;
        assert!(page_ceiling(KvCacheLimit::Concurrency, u64::MAX, 64, &overflow).is_err());
        assert!(page_ceiling(KvCacheLimit::Context, 0, 3, &contract).is_err());
        assert!(page_ceiling(KvCacheLimit::Context, 1, 64, &contract).is_err());
    }

    fn core(row_bytes: u64, page_bytes: u64, maximum_pages: u64) -> Core {
        Core {
            resources: std::collections::HashMap::new(),
            events: vec![],
            architecture: [12, 0],
            modules: vec![],
            functions: vec![],
            graphs: vec![],
            reservations: vec![],
            execution: None,
            context: Context::default(),
            strided_initializers: vec![],
            external_extents: vec![],
            allocations: [
                ("state", 0, row_bytes, 4096),
                ("kv", 1, page_bytes, maximum_pages),
            ]
            .into_iter()
            .map(|(name, capacity, unit_bytes, maximum)| Allocation {
                name: name.into(),
                nbytes: 0,
                alignment: 65536,
                file: None,
                data_spans: vec![],
                sources: vec![],
                relocations: vec![],
                address: Some(0x200000000000),
                memory: Memory::Device,
                sizing: Some(Sizing {
                    capacity,
                    unit_bytes,
                    minimum: 0,
                    maximum,
                }),
            })
            .collect(),
        }
    }

    #[test]
    fn cache_geometry_orders_named_planes_independently_of_allocation_traversal() {
        let mut p = core(100 << 20, 2 << 20, 100000);
        p.allocations.push(Allocation {
            name: "kv-draft".into(),
            nbytes: 0,
            alignment: 65536,
            file: None,
            data_spans: vec![],
            sources: vec![],
            relocations: vec![],
            address: Some(0x300000000000),
            memory: Memory::Device,
            sizing: Some(Sizing {
                capacity: 1,
                unit_bytes: 4096,
                minimum: 0,
                maximum: 100000,
            }),
        });
        p.allocations.push(Allocation {
            name: "peer-0".into(),
            nbytes: 1 << 20,
            alignment: 65536,
            file: None,
            data_spans: vec![],
            sources: vec![],
            relocations: vec![],
            address: Some(0x400000000000),
            memory: Memory::Peer,
            sizing: None,
        });
        let geometry = cache_geometry(&p, 256, 40, 5000, None).unwrap();
        assert_eq!(geometry.page_tokens, 256);
        assert_eq!((geometry.row_capacity, geometry.page_capacity), (40, 5000));
        assert_eq!(geometry.row.name, "state");
        assert_eq!(geometry.row.unit_bytes, 100 << 20);
        assert_eq!(
            geometry
                .planes
                .iter()
                .map(|plane| (plane.name.as_str(), plane.unit_bytes))
                .collect::<Vec<_>>(),
            [("kv", 2 << 20), ("kv-draft", 4096)]
        );
        assert_eq!(geometry.planes[1].address, 0x300000000000);
        p.allocations.reverse();
        let reordered = cache_geometry(&p, 256, 40, 5000, None).unwrap();
        assert_eq!(geometry, reordered);
        assert!(geometry.same_layout(&reordered));
        let original_ranks = vec![geometry.clone(); 4];
        let mut reordered_ranks = original_ranks.clone();
        reordered_ranks[3] = reordered;
        assert_eq!(
            flare_selene::geometry::fingerprint(&original_ranks),
            flare_selene::geometry::fingerprint(&reordered_ranks),
        );
        let mut options = core(4096, 4096, 16);
        assert_eq!(
            flare_selene::geometry::fingerprint(&[
                cache_geometry(&options, 64, 8, 16, None).unwrap()
            ]),
            flare_selene::geometry::fingerprint(&[
                cache_geometry(&options, 64, 80, 160, None).unwrap()
            ])
        );
        options.allocations.push(Allocation {
            name: "state-2".into(),
            nbytes: 0,
            alignment: 65536,
            file: None,
            data_spans: vec![],
            sources: vec![],
            relocations: vec![],
            address: Some(0x500000000000),
            memory: Memory::Device,
            sizing: Some(Sizing {
                capacity: 0,
                unit_bytes: 4096,
                minimum: 0,
                maximum: 16,
            }),
        });
        assert!(cache_geometry(&options, 64, 8, 16, None).is_err());
    }

    #[test]
    fn pool_registration_reduces_kv_supply_within_occupied_and_reserve_limits() {
        let gib = 1u64 << 30;
        let cores = [core(4096, 1 << 20, 65536)];
        let memory = MemorySnapshot {
            free: 20 * gib,
            total: 32 * gib,
        };
        for limit in [
            None,
            Some(MemoryLimit::Bytes(16 * gib)),
            Some(MemoryLimit::Reserve(4 * gib)),
            Some(MemoryLimit::Fraction(0.5)),
        ] {
            let available =
                limited_budget(memory, 4 * gib, limit, HEADROOM_BYTES, false, 0).unwrap();
            let before = capacities(&cores, &[available], 1, 1, 64, None, |_, _| Some(0)).unwrap();
            let budget = crate::offload::pool::Budget {
                host: Ok(32 * gib),
                devices: vec![(available, false)],
            };
            let charges = budget.charges(32 * gib, (32 * gib) / 512);
            let after = capacities(&cores, &[available - charges[0]], 1, 1, 64, None, |_, _| Some(0)).unwrap();
            assert!(after.1 < before.1);
            assert!(after.1 >= 8192 / 64);
        }
    }

    #[test]
    fn snapshot_capacity_grows_with_borrowable_kv_backing() {
        let cores = [core(65536, 65536, 100000)];
        let mut previous = 0;
        for budget in [64 << 20, 128 << 20, 512 << 20] {
            let (rows, pages, snapshots) =
                capacities(&cores, &[budget], 4, 1, 64, None, |_, _| Some(0)).unwrap();
            assert_eq!(rows, 5 + snapshots);
            assert_eq!(snapshots, pages.min(4096 - 5));
            assert!(snapshots > previous.max(4 * 8));
            previous = snapshots;
        }
    }

    #[test]
    fn pool_capture_growth_charges_mapping_and_shared_host_memory_and_bounds_pages() {
        let layout = flare_selene::Layout::new(&[flare_selene::testing::geometry(64, &[("kv", 4096)], 4096)]).unwrap();
        let reserved = 131 * 4096;
        assert_eq!(capture_growth(&layout, 130, reserved, 0, 1), Some(0));
        assert_eq!(capture_growth(&layout, 131, reserved, 4096, 0), Some(8));
        assert_eq!(capture_growth(&layout, 131, reserved, 4096, 2), Some(2056));
        assert_eq!(capture_growth(&layout, 132, reserved, 4096, 2), None);
        let cores = [core(4096, 4096, 1024)];
        let (_, pages, _) = capacities(&cores, &[1 << 30], 1, 1, 64, None,
            |_, pages| capture_growth(&layout, pages, reserved, 4096, 1)).unwrap();
        assert_eq!(pages, 131);
    }

    #[test]
    fn pool_capture_growth_caps_at_max_sequence_pages_without_throttling_gpu_pages() {
        assert!(max_sequence_pages(NonZeroU64::new(1024).unwrap(), 0).is_err());
        assert_eq!(
            max_sequence_pages(NonZeroU64::new(1025).unwrap(), 64)
                .unwrap()
                .get(),
            17
        );
        assert_eq!(
            max_sequence_pages(NonZeroU64::new(1_048_576).unwrap(), 64)
                .unwrap()
                .get(),
            16_384
        );
        let layout =
            flare_selene::Layout::new(&[flare_selene::testing::geometry(64, &[("kv", 4096)], 4096)])
                .unwrap();
        let max_pages = NonZeroU64::new(128).unwrap();
        let reserved = (max_pages.get() + layout.row_slots() as u64) * layout.page_record_bytes;
        assert_eq!(capture_growth(&layout, 512, reserved, 0, 1), None);
        assert_eq!(
            capture_growth(&layout, capture_chain_pages(512, max_pages), reserved, 0, 1),
            Some(0)
        );
        let cores = [core(4096, 4096, 1024)];
        let (_, uncapped_pages, _) =
            capacities(&cores, &[1 << 30], 1, 1, 64, None, |_, _| Some(0)).unwrap();
        let (_, pages, _) = capacities(&cores, &[1 << 30], 1, 1, 64, None, |_, pages| {
            capture_growth(&layout, capture_chain_pages(pages, max_pages), reserved, 0, 1)
        })
        .unwrap();
        assert_eq!(pages, uncapped_pages);
        assert!(pages > max_pages.get());
    }

    #[test]
    fn lower_concurrency_and_verification_move_physical_budget_to_kv() {
        let p = [core(100 << 20, 2 << 20, 100000)];
        let budget = [80 << 30];
        let full = capacities(&p, &budget, 32, 6, 64, None, |_, _| Some(0)).unwrap();
        let reduced = capacities(&p, &budget, 4, 6, 64, None, |_, _| Some(0)).unwrap();
        let target_only = capacities(&p, &budget, 4, 1, 64, None, |_, _| Some(0)).unwrap();
        assert!(full.0 - full.2 > reduced.0 - reduced.2);
        assert!(reduced.0 - reduced.2 > target_only.0 - target_only.2);
        assert!(full.1 < reduced.1 && reduced.1 < target_only.1);
        assert_eq!(reduced.0, 1 + 4 * 6 + reduced.2);
        for (rows, pages, snapshots) in [full, reduced, target_only] {
            let used =
                row_backing_bytes(&p[0], rows - snapshots).unwrap() + bytes(&p[0], 1, pages).unwrap();
            assert!(used <= budget[0] && budget[0] - used < 2 << 20);
        }
        // Capture concurrency is deliberately absent from the allocation policy.
        assert_eq!(reduced, capacities(&p, &budget, 4, 6, 64, None, |_, _| Some(0)).unwrap());
    }

    #[test]
    fn ranks_share_capacities_and_respect_alignment_and_virtual_extents() {
        let p = [core(123456, 45678, 1000), core(246912, 91356, 1000)];
        let (rows, pages, snapshots) =
            capacities(&p, &[256 << 20, 80 << 20], 4, 3, 256, None, |_, _| Some(0)).unwrap();
        assert!(pages <= 1000);
        for (p, budget) in p.iter().zip([256 << 20, 80 << 20]) {
            assert!(
                row_backing_bytes(p, rows - snapshots).unwrap() + bytes(p, 1, pages).unwrap()
                    <= budget
            );
        }
        assert!(capacities(&p, &[256 << 20, 1 << 20], 4, 3, 256, None, |_, _| Some(0)).is_err());
        let (_, pages, _) =
            capacities(&[core(1024, 1024, 1024)], &[1 << 30], 1, 1, 64, None, |_, _| Some(0)).unwrap();
        assert_eq!(pages, 1024);
    }

    #[test]
    fn sentinel_row_savings_increase_kv_page_capacity() {
        let align = 2 << 20;
        let row_bytes = 82_143_488;
        let page_bytes = 3_481_600;
        let mut p = core(row_bytes, page_bytes, 2048);
        for a in &mut p.allocations {
            a.alignment = align as usize;
        }
        // Without sentinel aliasing, 2 rows need 158 MiB; with aliasing, 82 MiB (-76 MiB).
        assert_eq!(bytes(&p, 0, 2).unwrap(), 158 << 20);
        assert_eq!(row_backing_bytes(&p, 2).unwrap(), 82 << 20);
        let budget = 900 << 20;
        let (_, pages, _) =
            capacities(&[p], &[budget], 1, 1, 128, None, |_, _| Some(0)).unwrap();
        let expected = (budget - (82 << 20)) / page_bytes;
        assert!(
            pages >= expected - 1 && pages <= expected,
            "pages={pages}, expected≈{expected}"
        );
    }

    #[test]
    fn capped_pools_can_shrink_below_the_default_floor_without_exceeding_the_ceiling() {
        let cores = [
            core(65536, 1 << 20, 10000),
            core(65536, 2 << 20, 10000),
        ];
        let limit = Some(PageLimit {
            minimum: 4,
            maximum: 16,
        });
        for width in [1, 6] {
            let (rows, pages, snapshots) =
                capacities(&cores, &[1 << 30, 1 << 30], 4, width, 64, limit, |_, _| Some(0)).unwrap();
            assert_eq!(pages, 16);
            assert_eq!(rows - snapshots, 1 + 4 * width);
            // A busy TP rank reduces the common pool. Context mode still starts with fewer
            // pages than a full context when the usable memory budget requires it.
            let (_, pages, _) =
                capacities(&cores, &[1 << 30, 20 << 20], 4, width, 64, limit, |_, _| Some(0)).unwrap();
            assert!((4..16).contains(&pages));
        }
        assert!(capacities(&cores, &[1 << 30, 1 << 20], 4, 6, 64, limit, |_, _| Some(0)).is_err());
        assert!(capacities(&cores, &[1 << 30, 20 << 20], 4, 6, 64, None, |_, _| Some(0)).is_err());
    }

    #[test]
    #[ignore = "requires an assigned CUDA_VISIBLE_DEVICES GPU"]
    fn cuda_memory_limits_account_for_context_and_allocations() {
        use super::super::driver::Driver;
        let driver = Driver::load().unwrap();
        unsafe {
            let initial = NativeResources::memory_before_context(0).unwrap();
            let mut device = 0;
            driver
                .check("cuDeviceGet", (driver.device)(&mut device, 0))
                .unwrap();
            let mut p = core(65536, 65536, 1024);
            for (value, attribute) in p.architecture.iter_mut().zip([75, 76]) {
                driver
                    .check(
                        "cuDeviceGetAttribute",
                        (driver.device_attribute)(value, attribute, device),
                    )
                    .unwrap();
            }
            p.allocations.truncate(1);
            p.allocations[0].sizing = None;
            p.allocations[0].address = None;
            p.allocations[0].nbytes = 8 << 20;
            let mut owner = NativeResources::initialize(&p, 0).unwrap();
            let phase = StartupProgress::silent().phase("Test memory", None);
            owner.allocate(&p, &phase).unwrap();
            let memory = owner.memory_snapshot().unwrap();
            assert_eq!(memory.total, initial.total);
            let loaded = fixed_bytes(&p, owner.integrated)
                .unwrap()
                .max(initial.free.saturating_sub(memory.free));
            assert!(
                limited_budget(
                    memory,
                    loaded,
                    Some(MemoryLimit::Bytes(loaded.saturating_sub(1))),
                    0,
                    owner.integrated,
                    0
                )
                .is_err()
            );
            let cap = loaded + (16 << 20);
            assert_eq!(
                limited_budget(
                    memory,
                    loaded,
                    Some(MemoryLimit::Bytes(cap)),
                    0,
                    owner.integrated,
                    0
                )
                .unwrap(),
                16 << 20
            );
        }
    }

    #[test]
    fn planned_host_future_counts_input_window_once() {
        let tier_host = 256u64 << 20;
        let input_window = 64u64 << 20;
        let index_headroom = flare_selene::input::INDEX_HEADROOM_BYTES;
        let restore_host = 32u64 << 20;
        let source_window = 16u64 << 20;
        let offload_host = tier_host + index_headroom + restore_host;
        assert_eq!(
            planned_host_future(offload_host, input_window, source_window).unwrap(),
            tier_host + index_headroom + restore_host + input_window + source_window
        );
        assert_eq!(
            planned_host_future(0, input_window, source_window).unwrap(),
            input_window + source_window
        );
    }

    #[test]
    fn cache_geometry_ignores_device_pool_and_resizes_2d_pool_buffer() {
        let mut p = core(65536, 32768, 1024);
        p.allocations.push(Allocation {
            name: "runtime_device_pool".into(),
            memory: Memory::Device,
            address: Some(0x8900_0000_0000),
            nbytes: 0,
            alignment: 2 << 20,
            file: None,
            data_spans: vec![],
            sources: vec![],
            relocations: vec![],
            sizing: Some(Sizing {
                capacity: 2,
                unit_bytes: 2_764_800,
                minimum: 0,
                maximum: 24576,
            }),
        });
        let geom = cache_geometry(&p, 64, 16, 1024, None).unwrap();
        assert!(
            geom.planes.iter().all(|pl| pl.name != "runtime_device_pool"),
            "DEVICE_POOL allocation must not be included in KV cache planes"
        );
        assert_eq!(geom.planes.len(), 1);

        let mut buf_2d = super::super::protobuf::wire::Buffer {
            name: "runtime_device_pool".into(),
            nbytes: 128 * 2_764_800,
            dtype: "uint8".into(),
            shape: vec![128, 2_764_800],
            strides: vec![2_764_800, 1],
            reference: None,
        };
        let agreed = 12u64 << 30;
        resize_device_pool_buffer(&mut buf_2d, agreed);
        let expected_slots = agreed / 2_764_800;
        assert_eq!(buf_2d.shape, vec![expected_slots, 2_764_800]);
        assert_eq!(buf_2d.nbytes, expected_slots * 2_764_800);

        let mut buf_1d = super::super::protobuf::wire::Buffer {
            name: "flat_pool".into(),
            nbytes: 4096,
            dtype: "uint8".into(),
            shape: vec![4096],
            strides: vec![1],
            reference: None,
        };
        resize_device_pool_buffer(&mut buf_1d, 64 << 20);
        assert_eq!(buf_1d.shape, vec![64 << 20]);
        assert_eq!(buf_1d.nbytes, 64 << 20);
    }

    #[test]
    fn async_transfer_device_reserve_accounts_for_pinned_host_page_tables() {
        use super::super::{
            MemoryLimit, PoolMemoryLimit,
            protobuf::wire::{AsyncTransfer, Execution},
        };

        let gib = 1u64 << 30;
        let mib = 1u64 << 20;
        let bounce = crate::async_transfer::worker::max_bounce_pool_bytes(4096);
        let mut p = core(65536, 32768, 1024);

        // No async transfer channels -> zero device reserve and zero host cap.
        assert_eq!(
            async_transfer_device_reserve(&p, 256 * gib, 512 * gib, 1, None, false),
            AsyncTransferBudget {
                device_reserve: 0,
                host_reserve: 0,
                host_cap: 0,
            }
        );

        let channel = |name: &str, max_host: u64, alignment: u32| AsyncTransfer {
            name: name.into(),
            device_pool: "pool".into(),
            completion_slots: 64,
            ring_capacity: 64,
            alignment,
            max_host_pool_bytes: max_host,
            ..Default::default()
        };
        p.execution = Some(Execution {
            async_transfers: vec![channel("extents", 160 * gib, 4096)],
            ..Default::default()
        });

        // 160 GiB pinned host pool consumes 320 MiB of GPU MMU page tables plus bounce + base margin.
        let b160 = async_transfer_device_reserve(
            &p,
            200 * gib,
            256 * gib,
            1,
            Some(PoolMemoryLimit(MemoryLimit::Bytes(160 * gib))),
            false,
        );
        assert_eq!(b160.host_cap, 160 * gib);
        assert_eq!(b160.host_reserve, 160 * gib + bounce);
        assert_eq!(
            b160.device_reserve,
            (160 * gib + bounce).div_ceil(512) + ASYNC_TRANSFER_DEVICE_MARGIN_BYTES
        );
        assert!(b160.device_reserve > 576 * mib);

        // Zero host pool still reserves bounce-pool page tables plus base stream margin.
        let b0 = async_transfer_device_reserve(
            &p,
            200 * gib,
            256 * gib,
            1,
            Some(PoolMemoryLimit(MemoryLimit::Bytes(0))),
            false,
        );
        assert_eq!(b0.host_cap, 0);
        assert_eq!(b0.host_reserve, bounce);
        assert_eq!(
            b0.device_reserve,
            bounce.div_ceil(512) + ASYNC_TRANSFER_DEVICE_MARGIN_BYTES
        );

        // Negative RAM reserve leaves the full reserve free after accounting for bounce staging.
        let bres = async_transfer_device_reserve(
            &p,
            100 * gib,
            256 * gib,
            1,
            Some(PoolMemoryLimit(MemoryLimit::Reserve(20 * gib))),
            false,
        );
        assert_eq!(bres.host_cap, 80 * gib - bounce);
        assert_eq!(bres.host_reserve, 80 * gib);
        assert_eq!(
            bres.device_reserve,
            (80 * gib).div_ceil(512) + ASYNC_TRANSFER_DEVICE_MARGIN_BYTES
        );

        // Per-host limits divide across local discrete ranks after applying the host-wide limit
        // or reserve, and multi-rank UVA charges page tables for the aggregate host-pinned bytes.
        let b_tp8_res = async_transfer_device_reserve(
            &p,
            224 * gib,
            256 * gib,
            8,
            Some(PoolMemoryLimit(MemoryLimit::Reserve(8 * gib))),
            false,
        );
        assert_eq!(b_tp8_res.host_cap, (224 * gib - 8 * bounce - 8 * gib) / 8);
        assert_eq!(b_tp8_res.host_reserve * 8, 216 * gib);
        assert_eq!(
            b_tp8_res.device_reserve,
            (216 * gib).div_ceil(512) + ASYNC_TRANSFER_DEVICE_MARGIN_BYTES
        );
        let b_tp8_abs = async_transfer_device_reserve(
            &p,
            224 * gib,
            256 * gib,
            8,
            Some(PoolMemoryLimit(MemoryLimit::Bytes(64 * gib))),
            false,
        );
        assert_eq!(b_tp8_abs.host_cap, 8 * gib);
        assert_eq!(b_tp8_abs.host_reserve, 8 * gib + bounce);
        assert_eq!(
            b_tp8_abs.device_reserve,
            ((8 * gib + bounce) * 8).div_ceil(512) + ASYNC_TRANSFER_DEVICE_MARGIN_BYTES
        );

        // Large alignment (> 32 MiB) disables bounce staging, so reserve charges zero bounce bytes.
        p.execution.as_mut().unwrap().async_transfers[0].alignment = 64 << 20;
        let b_align = async_transfer_device_reserve(
            &p,
            200 * gib,
            256 * gib,
            1,
            Some(PoolMemoryLimit(MemoryLimit::Bytes(0))),
            false,
        );
        assert_eq!(b_align.device_reserve, ASYNC_TRANSFER_DEVICE_MARGIN_BYTES);
        assert_eq!(b_align.host_reserve, 0);

        // Large host (512 GiB channel on 1 TiB host) scales GPU page-table reserve linearly
        // and leaves bounce-pool headroom in host RAM.
        p.execution.as_mut().unwrap().async_transfers[0].alignment = 4096;
        p.execution.as_mut().unwrap().async_transfers[0].max_host_pool_bytes = 512 * gib;
        let b512 = async_transfer_device_reserve(&p, 700 * gib, 1024 * gib, 1, None, false);
        assert_eq!(b512.host_cap, 700 * gib - bounce);
        assert_eq!(b512.host_reserve, 512 * gib + bounce);
        assert_eq!(
            b512.device_reserve,
            (512 * gib + bounce).div_ceil(512) + ASYNC_TRANSFER_DEVICE_MARGIN_BYTES
        );

        // Discrete GPU with tight host RAM reserves bounce pool first so host_pool + bounce <= avail.
        let b_tight = async_transfer_device_reserve(&p, 2 * gib, 64 * gib, 1, None, false);
        assert!(b_tight.host_reserve <= 2 * gib);
        assert_eq!(b_tight.host_cap, 2 * gib - bounce);
    }

    #[test]
    fn integrated_async_transfer_deducts_full_unified_dram_and_avoids_double_spend() {
        use super::super::{
            MemoryLimit, PoolMemoryLimit,
            protobuf::wire::{AsyncTransfer, Execution},
        };

        let gib = 1u64 << 30;
        let bounce = crate::async_transfer::worker::max_bounce_pool_bytes(4096);
        let mut p = core(65536, 32768, 1024);
        p.execution = Some(Execution {
            async_transfers: vec![AsyncTransfer {
                name: "experts".into(),
                device_pool: "pool".into(),
                completion_slots: 64,
                ring_capacity: 64,
                alignment: 4096,
                max_host_pool_bytes: 160 * gib,
                ..Default::default()
            }],
            ..Default::default()
        });

        // On GB10/Jetson (integrated == true) with no explicit --pool-ram, HOST_POOL
        // defaults to 0 so unified DRAM goes to direct DEVICE_POOL + KV cache, while full bounce
        // pool + page tables + stream margin is deducted from unified DRAM.
        let avail_above_kv = 76 * gib;
        let default_gb10 =
            async_transfer_device_reserve(&p, avail_above_kv, 128 * gib, 1, None, true);
        assert_eq!(default_gb10.host_cap, 0);
        let expected_bounce_only =
            bounce + bounce.div_ceil(512) + ASYNC_TRANSFER_DEVICE_MARGIN_BYTES;
        assert_eq!(default_gb10.device_reserve, expected_bounce_only);
        assert_eq!(default_gb10.host_reserve, expected_bounce_only);

        // Explicit --pool-ram 16G deducts full 16 GiB + bounce + page tables + margin
        // from unified DRAM so DEVICE_POOL + HOST_POOL + bounce + KV cannot exceed physical DRAM.
        let explicit_16g = async_transfer_device_reserve(
            &p,
            avail_above_kv,
            128 * gib,
            1,
            Some(PoolMemoryLimit(MemoryLimit::Bytes(16 * gib))),
            true,
        );
        assert_eq!(explicit_16g.host_cap, 16 * gib);
        let expected_16g = 16 * gib
            + bounce
            + (16 * gib + bounce).div_ceil(512)
            + ASYNC_TRANSFER_DEVICE_MARGIN_BYTES;
        assert_eq!(explicit_16g.device_reserve, expected_16g);
        assert_eq!(explicit_16g.host_reserve, expected_16g);
        assert!(explicit_16g.device_reserve <= avail_above_kv);

        // Oversized explicit --pool-ram 100G clamps so unified DRAM reserve never eats
        // into min_kv_reserve.
        let oversized = async_transfer_device_reserve(
            &p,
            avail_above_kv,
            128 * gib,
            1,
            Some(PoolMemoryLimit(MemoryLimit::Bytes(100 * gib))),
            true,
        );
        assert!(
            oversized.device_reserve <= avail_above_kv,
            "integrated reserve {} exceeded headroom above min_kv {}",
            oversized.device_reserve,
            avail_above_kv
        );
        assert!(oversized.host_cap > 70 * gib);
    }

    #[test]
    fn validate_agreed_device_pools_enforces_bounds_count_and_alignment() {
        let align = 2u64 << 20;
        validate_agreed_device_pools(
            &[32 << 20, 0],
            &[64 << 20, 16 << 20],
            &[16 << 20, 0],
            &[align, align],
        )
        .unwrap();
        // Below required minimum fails.
        assert!(
            validate_agreed_device_pools(&[8 << 20], &[64 << 20], &[16 << 20], &[align])
                .unwrap_err()
                .to_string()
                .contains("below its required minimum")
        );
        // Exceeding local proposal fails.
        assert!(
            validate_agreed_device_pools(&[80 << 20], &[64 << 20], &[0], &[align])
                .unwrap_err()
                .to_string()
                .contains("cannot back")
        );
        // Misaligned size fails.
        assert!(
            validate_agreed_device_pools(&[(32 << 20) + 4096], &[64 << 20], &[0], &[align])
                .unwrap_err()
                .to_string()
                .contains("unaligned")
        );
        // Length mismatch fails.
        assert!(
            validate_agreed_device_pools(
                &[32 << 20],
                &[64 << 20, 16 << 20],
                &[0, 0],
                &[align, align],
            )
            .unwrap_err()
            .to_string()
            .contains("different number")
        );
    }

    #[test]
    fn linux_meminfo_parses_valid_and_rejects_missing_or_malformed() {
        let valid = "MemTotal:       131072000 kB
MemFree:          2097152 kB
MemAvailable:    98566144 kB
Buffers:           524288 kB
Cached:          94371840 kB
SwapTotal:              0 kB
";
        assert_eq!(
            LinuxMemInfo::parse(valid),
            Some(LinuxMemInfo {
                free: 2 << 30,
                available: 94 << 30,
                cached: 90 << 30,
            })
        );

        let zeros = "MemFree: 0 kB\nMemAvailable: 0 kB\nCached: 0 kB\n";
        assert_eq!(
            LinuxMemInfo::parse(zeros),
            Some(LinuxMemInfo {
                free: 0,
                available: 0,
                cached: 0,
            })
        );

        for invalid in [
            "",
            "MemFree: 1024 kB\nMemAvailable: 2048 kB\n",
            "MemFree: 1024 kB\nCached: 2048 kB\n",
            "MemAvailable: 1024 kB\nCached: 2048 kB\n",
            "MemFree: -1 kB\nMemAvailable: 2048 kB\nCached: 1024 kB\n",
            "MemFree: 1024 MB\nMemAvailable: 2048 kB\nCached: 1024 kB\n",
            "MemFree: 1024 kB extra\nMemAvailable: 2048 kB\nCached: 1024 kB\n",
            "MemFree: 18446744073709551615 kB\nMemAvailable: 2048 kB\nCached: 1024 kB\n",
            "MemFree: abc kB\nMemAvailable: 2048 kB\nCached: 1024 kB\n",
        ] {
            assert_eq!(LinuxMemInfo::parse(invalid), None, "input={invalid:?}");
        }
    }

    #[test]
    fn integrated_plan_cache_summary_and_page_cache_warning() {
        let polluted = LinuxMemInfo {
            free: 2 << 30,
            available: (12 << 30) + (1 << 20),
            cached: 11 << 30,
        };
        let mut summary = "per GPU: 50.00 GiB loaded · 40.00 GiB cache budget".to_owned();
        let warning = append_integrated_meminfo(&mut summary, polluted, true)
            .expect("expected warning when reclaimable gap exceeds 10 GiB and memory-limited");
        assert!(
            summary.contains("MemFree 2.00 GiB / MemAvailable 12.00 GiB / Cached 11.00 GiB"),
            "{summary}"
        );
        assert!(
            warning.contains("reclaimable Linux page cache"),
            "{warning}"
        );
        assert!(warning.contains("10.00 GiB"), "{warning}");
        assert!(
            !warning.contains("MemFree 2.00 GiB"),
            "warning should not duplicate the MemInfo triple already printed in Plan cache: {warning}"
        );

        // Not memory-limited -> still appends summary, no warning.
        let mut uncapped_summary = "per GPU: 50.00 GiB loaded".to_owned();
        assert_eq!(
            append_integrated_meminfo(&mut uncapped_summary, polluted, false),
            None
        );
        assert!(
            uncapped_summary
                .contains("MemFree 2.00 GiB / MemAvailable 12.00 GiB / Cached 11.00 GiB"),
            "{uncapped_summary}"
        );

        // Exactly 10 GiB reclaimable gap does not cross the >10 GiB threshold.
        let at_threshold = LinuxMemInfo {
            free: 2 << 30,
            available: 12 << 30,
            cached: 10 << 30,
        };
        let mut threshold_summary = "per GPU: 50.00 GiB loaded".to_owned();
        assert_eq!(
            append_integrated_meminfo(&mut threshold_summary, at_threshold, true),
            None
        );
    }

    #[test]
    fn integrated_ctx_oom_enrichment_and_drop_caches_hint() {
        let oom = |op: &str| {
            crate::Error::Execution(crate::ExecutionError::Driver(crate::CudaError {
                operation: op.into(),
                code: super::super::driver::CUDA_ERROR_OUT_OF_MEMORY,
                name: "CUDA_ERROR_OUT_OF_MEMORY".into(),
                description: "out of memory".into(),
            }))
        };
        let polluted = LinuxMemInfo {
            free: 1 << 30,
            available: 16 << 30,
            cached: 14 << 30,
        };

        for op in ["cuCtxCreate_v2", "cuDevicePrimaryCtxRetain"] {
            let enriched = enrich_integrated_ctx_oom(oom(op), Some(polluted));
            assert!(matches!(
                &enriched,
                crate::Error::Execution(crate::ExecutionError::Driver(cuda))
                    if cuda.code == super::super::driver::CUDA_ERROR_OUT_OF_MEMORY
            ));
            let text = enriched.to_string();
            assert!(text.contains(op), "{text}");
            assert!(
                text.contains("MemFree 1.00 GiB / MemAvailable 16.00 GiB / Cached 14.00 GiB"),
                "{text}"
            );
            assert!(text.contains("drop_caches"), "{text}");
        }

        // Gap <= 4 GiB attaches meminfo without the drop_caches hint.
        let clean = LinuxMemInfo {
            free: 4 << 30,
            available: 8 << 30,
            cached: 3 << 30,
        };
        let enriched_clean = enrich_integrated_ctx_oom(oom("cuCtxCreate_v2"), Some(clean));
        let clean_text = enriched_clean.to_string();
        assert!(
            clean_text.contains("MemFree 4.00 GiB / MemAvailable 8.00 GiB / Cached 3.00 GiB"),
            "{clean_text}"
        );
        assert!(!clean_text.contains("drop_caches"), "{clean_text}");

        // Missing meminfo (including discrete GPU / non-OOM caller paths) leaves the error unchanged.
        let no_info = enrich_integrated_ctx_oom(oom("cuCtxCreate_v2"), None);
        assert!(!no_info.to_string().contains("MemFree"), "{no_info}");
    }

    #[test]
    fn min_device_pool_bytes_rounds_up_to_alignment_and_sums_pools() {
        let mut p = core(4096, 4096, 16);
        assert_eq!(min_device_pool_bytes(&p).unwrap(), 0);
        // 128 * 2_764_800 = 353_894_400 B (337.5 MiB) rounds up to 338 MiB at 2 MiB alignment.
        p.allocations.push(Allocation {
            name: "pool_a".into(),
            memory: Memory::Device,
            address: Some(0x8900_0000_0000),
            nbytes: 0,
            alignment: 2 << 20,
            file: None,
            data_spans: vec![],
            sources: vec![],
            relocations: vec![],
            sizing: Some(Sizing {
                capacity: 2,
                unit_bytes: 2_764_800,
                minimum: 128,
                maximum: 24576,
            }),
        });
        assert_eq!(min_device_pool_bytes(&p).unwrap(), 338 << 20);
        p.allocations.push(Allocation {
            name: "pool_b".into(),
            memory: Memory::Device,
            address: Some(0x8A00_0000_0000),
            nbytes: 0,
            alignment: 2 << 20,
            file: None,
            data_spans: vec![],
            sources: vec![],
            relocations: vec![],
            sizing: Some(Sizing {
                capacity: 2,
                unit_bytes: 4096,
                minimum: 1,
                maximum: 1024,
            }),
        });
        assert_eq!(min_device_pool_bytes(&p).unwrap(), 340 << 20);
    }

    #[test]
    fn dedicated_snapshot_rows_auto_size_for_elastic_offload() {
        if std::env::var_os("FLARE_DEDICATED_SNAPSHOT_ROWS").is_some() {
            return;
        }
        assert_eq!(configured_dedicated_snapshot_rows(false, false, 32, None), (0, false));
        assert_eq!(configured_dedicated_snapshot_rows(false, true, 32, Some(1920)), (0, false));
        assert_eq!(configured_dedicated_snapshot_rows(true, false, 8, None), (16, false));
        assert_eq!(configured_dedicated_snapshot_rows(true, false, 20, None), (20, false));
        assert_eq!(configured_dedicated_snapshot_rows(true, false, 32, None), (24, false));
        assert_eq!(configured_dedicated_snapshot_rows(true, true, 8, None), (16, false));
        assert_eq!(configured_dedicated_snapshot_rows(true, true, 32, None), (32, false));
        assert_eq!(configured_dedicated_snapshot_rows(true, true, 64, None), (32, false));
        assert_eq!(configured_dedicated_snapshot_rows(true, true, 32, Some(1200)), (16, false));
        assert_eq!(configured_dedicated_snapshot_rows(true, true, 32, Some(1632)), (17, false));
        assert_eq!(configured_dedicated_snapshot_rows(true, true, 32, Some(1920)), (20, false));
        assert_eq!(configured_dedicated_snapshot_rows(true, true, 32, Some(4096)), (32, false));
    }
}
