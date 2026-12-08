/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Native ownership and reconstruction of prepared CUDA graph cores.

mod archive;
mod cache_memory;
#[cfg(test)]
mod cooperative_tests;
mod describe;
pub use describe::InspectionOptions;
pub mod address_space;
mod va_guard;
mod deployment_select;
pub use deployment_select::{
    CapabilitySelection, DeploymentCapabilities, DevicePoolBounds, EngramMemoryProfile,
    EngramRankBytes, Feasibility, InfeasibilityScope, RankCapability, RankMemoryProfile,
    SelectedDeployment, select_cluster_deployment,
};
mod device_memory;
pub use device_memory::DeviceCapability;
pub mod driver;
mod engram;
#[cfg(test)]
mod event_tests;
mod format;
pub use format::{CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION, kernel_cluster_size_from_bytes};
pub mod host;
mod limits;
mod metadata;
#[cfg(test)]
mod node_priority_tests;
#[cfg(test)]
mod programmatic_edge_tests;
pub use metadata::{
    unverified_metadata, unverified_metadata_for_deployment, unverified_metadata_selected,
};
mod memory;
pub use memory::{KvPlaneBounds, MemorySnapshot, host_ram_bytes, integrated_host_reserve_bytes};
mod model;
mod payload;
mod peer_access;
mod persistent_worker;
pub use persistent_worker::WorkerState;
pub mod preparation;
mod protection;
mod protobuf;
pub use protobuf::wire;
pub use preparation::{
    PREPARATION_MANIFEST_VERSION, compatible_for_combine, compatible_for_weight_reuse,
    from_legacy_rebuild_manifest, resolve_preparation, validate_preparation_manifest,
};
pub fn validate_sampling_defaults(value: &wire::DefaultSamplingParameters) -> crate::Result<()> {
    protobuf::sampling_defaults(value.clone()).map(|_| ())
}
pub fn validate_core_parameter_declarations(value: &wire::ModelContract) -> crate::Result<()> {
    protobuf::validate_core_parameter_declarations(value)
}
pub fn validate_model_variants(value: &wire::ServingContract) -> crate::Result<()> {
    protobuf::validate_model_variants(value)
}
pub const WIRE_DESCRIPTOR: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/runtime_core_descriptor.bin"));
mod publishers;
pub fn embedded_publishers() -> Result<Vec<Publisher>> {
    publishers::embedded()
}
#[cfg(any(test, feature = "test-tools"))]
pub mod test_support;
pub use protection::{
    AuthorizedCore, CoreClaim, CoreLicense, PayloadAuthorizedCore, PayloadSource,
    PayloadVerifiedCore, Publisher, VerifiedCore, VerifiedLegacyMetadata, verify_core_metadata,
    verify_legacy_metadata,
};
use std::path::Path;
mod selection;
mod stack_limit;
mod serving;
#[cfg(test)]
mod shared_memory_tests;
pub use archive::{
    CoreFile, LegacyHeader, LegacyLayout, MAX_LEGACY_HEADER, MAX_LEGACY_INDEX, MAX_LEGACY_PAYLOAD,
    core_companions, is_snapshot_blob_name, read_legacy_header, validate_companion_filename,
};
pub use limits::{KvCacheLimit, MemoryLimit, PoolMemoryLimit};
pub use model::{
    CacheAgreement, ClusterRank, NativeModel, RankNeeds, RoceSpec, core_cluster,
    core_requires_closed_ring_proxy, rank_needs, rank_ranges, reserve_bytes,
};
pub use selection::LoadOptions;

use std::collections::{HashMap, HashSet};
use std::ffi::CString;
use std::ptr::{null, null_mut};
use std::sync::Arc;

use crate::{
    BufferSpan, GraphBundle, Result,
    startup::{Phase, StartupProgress},
};
use driver::{
    AllocationProperties, CopyEndpoint, CopyParams, Driver, Handle, KernelParams, Location,
    MemsetParams, TensorMap,
};
use format::{
    Blob, CU_LAUNCH_ATTRIBUTE_COOPERATIVE, CooperativeGridPolicy, Core, Memory, Node, Reference,
    Relocation, RelocationKind, invalid,
};

struct Storage {
    base: u64,
    address: u64,
    nbytes: usize,
    memory: Memory,
    fixed: bool,
    mappings: Vec<(u64, usize)>,
}

/// Owns a CUDA context and every allocation, module, and graph loaded into it.
/// Borrowed handles remain valid until this owner is dropped, after replay drains.
pub struct NativeResources {
    driver: Arc<Driver>,
    context: Handle,
    primary_context: bool,
    device: i32,
    rank: usize,
    // Allocation base -> (local rank, CUDA device) readers, including the owner.
    peer_readers: HashMap<u64, Vec<(usize, i32)>>,
    allocations: HashMap<String, Storage>,
    modules: Vec<Handle>,
    functions: HashMap<usize, Handle>,
    templates: Vec<Handle>,
    executables: Vec<Handle>,
    names: Vec<String>,
    /// Graphs containing at least one Copy Engine `Node::Copy` with a `Memory::Peer` endpoint.
    peer_copy_graphs: Vec<bool>,
    /// Graphs referencing `Memory::Peer` through any copy, memset, kernel argument/attribute,
    /// indirect peer-pointer table allocation, or module global.
    peer_access_graphs: Vec<bool>,
    /// True on single-host PCIe multi-rank deployments where all peer-access graphs must
    /// serialize against host prefix-cache Copy Engine batches.
    gate_peer_access: bool,
    /// Allocations whose stored payload bytes contain an address inside a `Memory::Peer` range.
    peer_table_allocations: HashSet<String>,
    /// Transitive closure of `Memory::Peer` and peer-pointer-table allocations, computed in
    /// `prepare_kernels` and consumed in `prepare_graphs`.
    peer_refs: Option<(HashSet<String>, Vec<(u64, u64)>)>,
    /// Loaded CUDA modules whose globals reference `Memory::Peer` storage.
    peer_modules: HashSet<String>,
    reservations: Vec<(u64, usize)>,
    execution: Option<protobuf::wire::Execution>,
    // An integrated GPU (GB10) registers host memory without pinning it.
    integrated: bool,
    // Windows WDDM and devices lacking identity-addressed host registration back MappedHost via CUDA VMM.
    host_vmm: bool,
    events: HashMap<String, Handle>,
    cache: Option<flare_selene::CacheGeometry>,
    host_mappings: Vec<(u64, usize)>,
    #[cfg(unix)]
    host_mmap_spans: Vec<(u64, usize)>,
    #[cfg(unix)]
    host_registrations: Vec<u64>,
    green_partition: Option<persistent_worker::GreenContextPartition>,
    persistent_worker: Option<Arc<persistent_worker::PersistentWorkerRuntime>>,
    async_transfers: Vec<Arc<crate::async_transfer::AsyncTransferRuntime>>,
    applied_stack_limit: Option<stack_limit::AutoStackLimit>,
}

// SAFETY: CUDA contexts may move between threads. Resource operations bind the
// owning context, and mutable ownership serializes loading and destruction.
unsafe impl Send for NativeResources {}

pub(super) fn merge_sorted_intervals(mut intervals: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    intervals.retain(|&(start, end)| start < end);
    intervals.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for (start, end) in intervals {
        if let Some(last) = merged.last_mut().filter(|last| start <= last.1) {
            last.1 = last.1.max(end);
        } else {
            merged.push((start, end));
        }
    }
    merged
}

fn storage_intervals<'a>(storages: impl Iterator<Item = &'a Storage>) -> Vec<(u64, u64)> {
    let intervals = storages
        .filter(|storage| storage.nbytes > 0)
        .filter_map(|storage| {
            storage
                .address
                .checked_add(storage.nbytes as u64)
                .map(|end| (storage.address, end))
        })
        .collect();
    merge_sorted_intervals(intervals)
}

fn peer_address_intervals(allocations: &HashMap<String, Storage>) -> Vec<(u64, u64)> {
    storage_intervals(
        allocations
            .values()
            .filter(|storage| matches!(storage.memory, Memory::Peer)),
    )
}

#[inline]
fn address_in_intervals(value: u64, intervals: &[(u64, u64)], floor: u64, ceiling: u64) -> bool {
    if value < floor || value >= ceiling {
        return false;
    }
    let idx = intervals.partition_point(|&(start, _)| start <= value);
    idx > 0 && value < intervals[idx - 1].1
}

/// Returns true if any little-endian 64-bit value in `bytes` falls inside a sorted, disjoint
/// address interval in `intervals`.
///
/// When `aligned_start` is `Some(alloc_offset)`, scans 8-byte boundaries aligned to the
/// allocation start (fast path for large stored payload buffers such as pointer tables).
/// When `None`, scans every 8-byte window (used for small kernel parameter blobs).
pub(super) fn contains_interval_address(
    bytes: &[u8],
    intervals: &[(u64, u64)],
    aligned_start: Option<usize>,
) -> bool {
    if intervals.is_empty() || bytes.len() < 8 {
        return false;
    }
    let floor = intervals[0].0;
    let ceiling = intervals.last().unwrap().1;
    if let Some(alloc_offset) = aligned_start {
        let skip = (8 - (alloc_offset % 8)) % 8;
        if skip >= bytes.len() {
            return false;
        }
        for chunk in bytes[skip..].chunks_exact(8) {
            let value = u64::from_le_bytes(chunk.try_into().unwrap());
            if address_in_intervals(value, intervals, floor, ceiling) {
                return true;
            }
        }
        false
    } else {
        for window in bytes.windows(8) {
            let value = u64::from_le_bytes(window.try_into().unwrap());
            if address_in_intervals(value, intervals, floor, ceiling) {
                return true;
            }
        }
        false
    }
}

/// Computes the set of allocation names that are `Memory::Peer` or hold pointers to `Memory::Peer`
/// (either via explicit `Allocation.relocations` or scanned payload tables), together with their
/// sorted address intervals for matching inline fixed-address kernel parameters.
fn collect_peer_referencing_allocations(
    core: &Core,
    allocations: &HashMap<String, Storage>,
    payload_peer_tables: &HashSet<String>,
) -> (HashSet<String>, Vec<(u64, u64)>) {
    let mut peer_refs: HashSet<String> = allocations
        .iter()
        .filter(|(_, storage)| matches!(storage.memory, Memory::Peer))
        .map(|(name, _)| name.clone())
        .collect();
    for name in payload_peer_tables {
        if allocations.contains_key(name) {
            peer_refs.insert(name.clone());
        }
    }
    loop {
        let before = peer_refs.len();
        for allocation in &core.allocations {
            if !peer_refs.contains(&allocation.name)
                && allocation
                    .relocations
                    .iter()
                    .any(|rel| peer_refs.contains(&rel.target.allocation))
            {
                peer_refs.insert(allocation.name.clone());
            }
        }
        if peer_refs.len() == before {
            break;
        }
    }
    let intervals = storage_intervals(peer_refs.iter().filter_map(|name| allocations.get(name)));
    (peer_refs, intervals)
}

/// Inspect one graph node and return `(has_peer_copy_node, has_peer_access)`.
///
/// `has_peer_copy_node` is true strictly for `Node::Copy` with a `Memory::Peer` endpoint.
/// `has_peer_access` is true whenever the node references `Memory::Peer` through a copy,
/// memset, kernel argument or attribute relocation, inline fixed address into a peer or
/// peer-pointer-table allocation, or a module whose globals reference `Memory::Peer`.
fn node_peer_usage(
    node: &Node,
    function_modules: &HashMap<usize, &str>,
    allocations: &HashMap<String, Storage>,
    peer_refs: &HashSet<String>,
    peer_ref_intervals: &[(u64, u64)],
    peer_modules: &HashSet<String>,
) -> (bool, bool) {
    let is_direct_peer = |reference: &Reference| {
        allocations
            .get(&reference.allocation)
            .is_some_and(|storage| matches!(storage.memory, Memory::Peer))
    };
    let blob_references_peer = |blob: &Blob| {
        blob.relocations
            .iter()
            .any(|rel| peer_refs.contains(&rel.target.allocation))
            || contains_interval_address(&blob.data, peer_ref_intervals, None)
    };
    match node {
        Node::Copy {
            source,
            destination,
            ..
        } => {
            let copy_peer = is_direct_peer(source) || is_direct_peer(destination);
            let access_peer = copy_peer
                || peer_refs.contains(&source.allocation)
                || peer_refs.contains(&destination.allocation);
            (copy_peer, access_peer)
        }
        Node::Memset { destination, .. } => (false, peer_refs.contains(&destination.allocation)),
        Node::Kernel {
            function,
            arguments,
            attributes,
            ..
        } => {
            let module_peer = function_modules
                .get(function)
                .is_some_and(|module| peer_modules.contains(*module));
            let arg_peer = arguments.iter().any(blob_references_peer)
                || attributes
                    .iter()
                    .any(|attr| blob_references_peer(&attr.value));
            (false, module_peer || arg_peer)
        }
        Node::Empty | Node::EventWait { .. } => (false, false),
    }
}

unsafe fn device_sm_count(driver: &Driver, device: i32) -> Result<u32> {
    let mut raw_device_sms = 0;
    unsafe {
        driver.check(
            "cuDeviceGetAttribute(MULTIPROCESSOR_COUNT)",
            (driver.device_attribute)(&mut raw_device_sms, 16, device),
        )?;
    }
    u32::try_from(raw_device_sms)
        .ok()
        .filter(|&sms| sms > 0)
        .ok_or_else(|| invalid("device reported non-positive SM count"))
}

fn validate_graph_sm_bounds(
    graph_name: &str,
    min_compute_sms: u32,
    max_cluster_size: u32,
    avail_sms: u32,
    is_partition: bool,
    codec_hint: &str,
) -> Result<()> {
    let scope = if is_partition { "partition" } else { "device" };
    let hint = if is_partition { codec_hint } else { "" };
    if min_compute_sms > avail_sms {
        return Err(invalid(format!(
            "graph {graph_name} requires at least {min_compute_sms} compute SMs, but {scope} has {avail_sms} SMs{hint}",
        )));
    }
    if max_cluster_size > avail_sms {
        return Err(invalid(format!(
            "graph {graph_name} declares cluster size {max_cluster_size}, exceeding {scope} SM count {avail_sms}{hint}",
        )));
    }
    Ok(())
}

fn clamp_cooperative_grid(mut grid: [u32; 3], capacity: u64) -> Result<[u32; 3]> {
    let axis = (0..3).max_by_key(|&axis| grid[axis]).unwrap();
    let plane = u64::from(grid[(axis + 1) % 3]) * u64::from(grid[(axis + 2) % 3]);
    let max_workers = capacity / plane;
    if max_workers == 0 {
        return Err(invalid(format!(
            "cooperative kernel grid {grid:?} cannot fit {capacity} resident CTAs by reducing one dimension",
        )));
    }
    grid[axis] = u64::from(grid[axis]).min(max_workers) as u32;
    Ok(grid)
}

fn plan_cooperative_grid(
    grid: [u32; 3],
    capacity: u64,
    policy: CooperativeGridPolicy,
    launch_too_large: bool,
    graph_name: &str,
    symbol: &str,
    blocks_per_sm: i32,
    avail_sms: u32,
    codec_hint: &str,
) -> Result<Option<[u32; 3]>> {
    let total_ctas = u64::from(grid[0])
        .checked_mul(u64::from(grid[1]))
        .and_then(|xy| xy.checked_mul(u64::from(grid[2])))
        .ok_or_else(|| invalid("cooperative kernel grid size overflow"))?;
    if !launch_too_large && total_ctas <= capacity {
        return Ok(None);
    }
    if policy == CooperativeGridPolicy::Fixed {
        if total_ctas > capacity {
            return Err(invalid(format!(
                "graph {graph_name} fixed-grid cooperative kernel {symbol} requires grid {grid:?} ({total_ctas} CTAs), exceeding resident capacity {capacity} ({blocks_per_sm} blocks/SM * {avail_sms} SMs){codec_hint}",
            )));
        }
        return Err(invalid(format!(
            "graph {graph_name} fixed-grid cooperative kernel {symbol} with grid {grid:?} ({total_ctas} CTAs) was rejected by CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE (estimated resident capacity {capacity} = {blocks_per_sm} blocks/SM * {avail_sms} SMs){codec_hint}",
        )));
    }
    clamp_cooperative_grid(grid, capacity).map(Some)
}

/// An accepted core from either on-disk format, ready for a loader entry point.
pub enum ModelCore {
    Legacy(AuthorizedCore),
    Payload(PayloadAuthorizedCore),
}

impl ModelCore {
    /// Open and authorize a core, selecting the deployment and rank to serve.
    pub fn open(
        path: &Path,
        publishers: &[Publisher],
        selection: crate::core::protection::Selection,
        accepted: &str,
        verify_weights: bool,
    ) -> Result<Self> {
        match NativeResources::core_format(path)? {
            CoreFormat::Payload => {
                let verified = PayloadVerifiedCore::open(path, publishers, selection)?;
                Ok(Self::Payload(verified.authorize(accepted, verify_weights)?))
            }
            CoreFormat::Legacy => {
                let rank = match selection {
                    crate::core::protection::Selection::Deployment {
                        rank: Some(rank), ..
                    } => rank as usize,
                    _ => 0,
                };
                let verified = VerifiedCore::open(path, publishers, Some(rank))?;
                Ok(Self::Legacy(verified.authorize(accepted, verify_weights)?))
            }
        }
    }
}

/// On-disk prepared-core formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoreFormat {
    /// Signed format-4 and format-6 logical-resource cores read through the archive.
    Legacy,
    /// Payload-identity cores read through pinned payload containers.
    Payload,
}

fn payload_selection(deployment: usize, rank: u32) -> crate::core::protection::Selection {
    crate::core::protection::Selection::Deployment {
        deployment,
        rank: Some(rank),
    }
}

impl NativeResources {
    /// Load compiled code and persistent storage, then bind and instantiate graphs.
    ///
    /// # Safety
    /// The core must be trusted. Its kernels and declared bindings must obey
    /// CUDA's memory and execution contracts, including any mapped host access.
    /// Cooperative kernels declaring `COOPERATIVE_GRID_POLICY_FIXED` require
    /// exact captured grids and fail loading when resident capacity is exceeded;
    /// kernels with `COOPERATIVE_GRID_POLICY_CLAMP_LARGEST_AXIS` or
    /// `COOPERATIVE_GRID_POLICY_UNSPECIFIED` must tolerate fewer worker CTAs
    /// in the largest grid dimension.
    /// This method makes the owner's context current on the calling thread.
    pub unsafe fn load(authorized: AuthorizedCore, ordinal: i32) -> Result<Self> {
        authorized.require_loadable()?;
        let (archive, mut index) = match authorized.kind {
            protection::AuthorizedKind::Legacy { archive, index } => (archive, index),
            protection::AuthorizedKind::Payload(payload) => {
                if payload.rank_count() != 1 {
                    return Err(invalid(
                        "payload core holds several ranks; use the model loader",
                    ));
                }
                return unsafe { payload.load(0, ordinal) };
            }
        };
        if index.ranks.len() != 1 || !index.peer_memory.is_empty() || index.engram.is_some() {
            return Err(invalid("resource loader requires one independent rank"));
        }
        let core = protobuf::decode(index.ranks.remove(0))?;
        unsafe { Self::load_prepared(&archive, core, ordinal) }
    }

    /// Load an accepted core from either format.
    ///
    /// # Safety
    /// The core must be trusted and the selected device must match its architecture.
    pub unsafe fn load_any(core: ModelCore, ordinal: i32) -> Result<Self> {
        match core {
            ModelCore::Legacy(authorized) => unsafe { Self::load(authorized, ordinal) },
            ModelCore::Payload(payload) => {
                if payload.rank_count() != 1 {
                    return Err(invalid(
                        "payload core holds several ranks; use the model loader",
                    ));
                }
                unsafe { payload.load(0, ordinal) }
            }
        }
    }

    /// Detect the carrier from the safetensors header before applying its reader.
    /// Logical-resource and payload readers validate their own framing and metadata.
    pub fn core_format(path: &Path) -> Result<CoreFormat> {
        let path = if path.is_dir() {
            path.join("model.safetensors")
        } else {
            path.to_owned()
        };
        match crate::core::reader::declared_format(&path)? {
            Some(format) if format == crate::core::container::PAYLOAD_FORMAT => {
                Ok(CoreFormat::Payload)
            }
            _ => Ok(CoreFormat::Legacy),
        }
    }

    /// Load one rank of the selected deployment from either format.
    ///
    /// Each carrier authenticates the selected rank and validates its prepared
    /// execution contract before replay.
    ///
    /// # Safety
    /// The core must be trusted and the selected device must match its architecture.
    pub unsafe fn load_selected(
        path: &Path,
        publishers: &[Publisher],
        selection: crate::core::protection::Selection,
        accepted: &str,
        verify_weights: bool,
        ordinal: i32,
    ) -> Result<Self> {
        match Self::core_format(path)? {
            CoreFormat::Payload => {
                let selected = match selection {
                    crate::core::protection::Selection::Deployment {
                        deployment,
                        rank: Some(rank),
                    } => payload_selection(deployment, rank),
                    crate::core::protection::Selection::Deployment { rank: None, .. } => {
                        return Err(invalid(
                            "loading one rank requires a selected rank; use the model loader",
                        ));
                    }
                    crate::core::protection::Selection::Catalog => {
                        return Err(invalid("catalog verification cannot be loaded"));
                    }
                };
                let core = ModelCore::open(path, publishers, selected, accepted, verify_weights)?;
                unsafe { Self::load_any(core, ordinal) }
            }
            CoreFormat::Legacy => {
                let rank = match selection {
                    crate::core::protection::Selection::Deployment {
                        rank: Some(rank), ..
                    } => rank as usize,
                    _ => 0,
                };
                let verified = VerifiedCore::open(path, publishers, Some(rank))?;
                let authorized = verified.authorize(accepted, verify_weights)?;
                unsafe { Self::load(authorized, ordinal) }
            }
        }
    }

    /// Load one already-adapted rank description from files the caller opened and pinned.
    ///
    /// This is the payload-format entry point: the description came from an authenticated core
    /// body, and every resource key resolves inside one of the caller's containers.
    ///
    /// # Safety
    /// The core must be trusted and obey the CUDA execution contract, and the files it reads
    /// must stay open for the returned owner's lifetime.
    pub(in crate::runtime_core) unsafe fn load_prepared<F: payload::Files>(
        files: &F,
        core: Core,
        ordinal: i32,
    ) -> Result<Self> {
        core.validate()?;
        if core.allocations.iter().any(|a| a.sizing.is_some()) {
            return Err(invalid(
                "runtime-sized storage requires a memory model plan",
            ));
        }
        let phase = StartupProgress::silent().phase("Load model", None);
        let va_guard = va_guard::acquire(std::slice::from_ref(&core));
        let mut owner = unsafe { Self::initialize(&core, ordinal)? };
        unsafe {
            owner.reserve(&core)?;
            owner.allocate(&core, &phase)?;
            drop(va_guard);
            owner.load_payload(files, &core, &phase, 1)?;
            owner.prepare_kernels(files, &core, &phase, None, false)?;
            owner.prepare_graphs(files, &core, &phase)?;
        }
        phase.finish("");
        Ok(owner)
    }

    unsafe fn initialize(core: &Core, ordinal: i32) -> Result<Self> {
        unsafe { Self::initialize_with_options(core, ordinal, false) }
    }

    unsafe fn initialize_with_options(
        core: &Core,
        ordinal: i32,
        reserve_codec_partition: bool,
    ) -> Result<Self> {
        let driver = Arc::new(Driver::load()?);
        // SAFETY: Driver signatures are checked against cuda.h; output storage is
        // valid, and CUDA initialization precedes all context/resource operations.
        unsafe {
            driver.check("cuInit", (driver.init)(0))?;
            let mut device = 0;
            driver.check("cuDeviceGet", (driver.device)(&mut device, ordinal))?;
            for (attribute, expected) in [75, 76].into_iter().zip(core.architecture) {
                let mut value = 0;
                driver.check(
                    "cuDeviceGetAttribute",
                    (driver.device_attribute)(&mut value, attribute, device),
                )?;
                if value != expected {
                    return Err(invalid("core GPU architecture does not match device"));
                }
            }
            let device_sms = device_sm_count(&driver, device)?;
            for graph in &core.graphs {
                validate_graph_sm_bounds(
                    &graph.name,
                    graph.min_compute_sms,
                    graph.max_cluster_size,
                    device_sms,
                    false,
                    "",
                )?;
            }
            let mut integrated = 0;
            driver.check(
                "cuDeviceGetAttribute(INTEGRATED)",
                (driver.device_attribute)(&mut integrated, driver::CU_DEVICE_ATTRIBUTE_INTEGRATED, device),
            )?;
            let host_vmm = host::use_host_vmm(&driver, device)?;
            if let Some(execution) = core.execution.as_ref()
                && execution.persistent_workers.len() > 1
            {
                return Err(invalid(
                    "at most one persistent worker is supported per rank",
                ));
            }
            let wants_worker = core
                .execution
                .as_ref()
                .and_then(|execution| execution.persistent_workers.first());
            let partition_request = persistent_worker::PartitionRequest::from_options(
                wants_worker.map(|w| w.worker_sm_count),
                reserve_codec_partition,
            )?;
            let check_ctx = |operation: &str, status| -> Result<()> {
                let result = driver.check(operation, status);
                #[cfg(target_os = "linux")]
                let result = result.map_err(|error| {
                    let meminfo = (integrated != 0 && status == driver::CUDA_ERROR_OUT_OF_MEMORY)
                        .then(memory::LinuxMemInfo::read)
                        .flatten();
                    memory::enrich_integrated_ctx_oom(error, meminfo)
                });
                result
            };
            let mut context = null_mut();
            let primary_context = if let Some(request) = partition_request {
                if driver.green_ctx.is_none() {
                    if request.worker_sms().is_some() {
                        return Err(invalid(
                            "persistent worker requires CUDA driver Green Context APIs",
                        ));
                    }
                    return Err(invalid(format!(
                        "GPU prefix-cache compression requires CUDA driver Green Context APIs{}",
                        persistent_worker::CPU_CODEC_HINT
                    )));
                }
                // PyTorch records deprecated CU_CTX_MAP_HOST (0x08) from cuCtxGetFlags();
                // CUDA 11+ contexts always map host memory and cuDevicePrimaryCtxSetFlags_v2
                // rejects the bit with CUDA_ERROR_INVALID_VALUE.
                const CU_CTX_MAP_HOST: u32 = 0x08;
                let primary_flags = core.context.flags & !CU_CTX_MAP_HOST;
                if primary_flags != 0 {
                    let status = (driver.primary_ctx_set_flags)(device, primary_flags);
                    if status != 0 && status != driver::CUDA_ERROR_PRIMARY_CONTEXT_ACTIVE {
                        driver.check("cuDevicePrimaryCtxSetFlags_v2", status)?;
                    }
                }
                check_ctx(
                    "cuDevicePrimaryCtxRetain",
                    (driver.primary_ctx_retain)(&mut context, device),
                )?;
                true
            } else {
                check_ctx(
                    "cuCtxCreate_v2",
                    (driver.context_create)(&mut context, core.context.flags, device),
                )?;
                false
            };
            let owner = Self {
                driver,
                context,
                primary_context,
                device,
                rank: 0,
                peer_readers: HashMap::new(),
                allocations: HashMap::new(),
                modules: vec![],
                functions: HashMap::new(),
                templates: vec![],
                executables: vec![],
                names: vec![],
                peer_copy_graphs: vec![],
                peer_access_graphs: vec![],
                gate_peer_access: false,
                peer_table_allocations: HashSet::new(),
                peer_refs: None,
                peer_modules: HashSet::new(),
                reservations: vec![],
                execution: core.execution.clone(),
                integrated: integrated != 0,
                host_vmm,
                events: HashMap::new(),
                cache: None,
                host_mappings: Vec::new(),
                #[cfg(unix)]
                host_mmap_spans: Vec::new(),
                #[cfg(unix)]
                host_registrations: Vec::new(),
                green_partition: None,
                persistent_worker: None,
                async_transfers: Vec::new(),
                applied_stack_limit: None,
            };
            if !primary_context {
                let configured = (|| -> Result<()> {
                    for [limit, value] in &core.context.limits {
                        // Defer CU_LIMIT_STACK_SIZE until prepare_kernels analyzes the cubins
                        // once in memory so we never pre-size the context at the inflated default.
                        if *limit == stack_limit::STACK_LIMIT_ID {
                            continue;
                        }
                        owner.driver.check(
                            "cuCtxSetLimit",
                            (owner.driver.context_limit)(*limit as i32, *value),
                        )?;
                    }
                    owner.driver.check(
                        "cuCtxSetCacheConfig",
                        (owner.driver.context_cache)(core.context.cache),
                    )
                })();
                // Creation pushes the context; later operations bind it without
                // retaining creation-stack entries that could outlive the owner.
                let mut popped = null_mut();
                let restored = owner.driver.check(
                    "cuCtxPopCurrent_v2",
                    (owner.driver.context_pop)(&mut popped),
                );
                configured?;
                restored?;
                if popped != owner.context {
                    return Err(invalid(
                        "CUDA context creation stack differs from its owner",
                    ));
                }
            }
            Ok(owner)
        }
    }

    pub(super) fn pci_bus_id(&self) -> Result<String> {
        let mut buf = [0 as std::ffi::c_char; 32];
        // SAFETY: `self.driver` initialized CUDA and `self.device` is a valid device handle.
        unsafe {
            self.driver.check(
                "cuDeviceGetPCIBusId",
                (self.driver.device_pci_bus_id)(
                    buf.as_mut_ptr(),
                    buf.len() as std::ffi::c_int,
                    self.device,
                ),
            )?;
            Ok(std::ffi::CStr::from_ptr(buf.as_ptr())
                .to_string_lossy()
                .into_owned())
        }
    }

    fn address(&self, reference: &Reference) -> u64 {
        self.allocations[&reference.allocation].address + reference.offset as u64
    }

    fn relocate(&self, data: &mut [u8], relocation: &Relocation, offset: usize) -> Result<()> {
        let address = self.address(&relocation.target);
        match relocation.kind {
            RelocationKind::Pointer => {
                data[offset..offset + 8].copy_from_slice(&address.to_le_bytes())
            }
            RelocationKind::TensorMap => {
                let mut descriptor = TensorMap(data[offset..offset + 128].try_into().unwrap());
                // SAFETY: TensorMap has CUDA's required 64-byte alignment. The
                // descriptor and replacement allocation were validated before use.
                self.driver.check("cuTensorMapReplaceAddress", unsafe {
                    (self.driver.tensor_map_replace)(&mut descriptor, address as Handle)
                })?;
                data[offset..offset + 128].copy_from_slice(&descriptor.0);
            }
        }
        Ok(())
    }

    fn bind(&self, blob: &Blob) -> Result<Vec<u8>> {
        let mut data = blob.data.clone();
        for relocation in &blob.relocations {
            self.relocate(&mut data, relocation, relocation.offset)?;
        }
        Ok(data)
    }

    unsafe fn reserve(&mut self, core: &Core) -> Result<()> {
        let driver = &self.driver;
        unsafe {
            driver.check("cuCtxSetCurrent", (driver.context_set)(self.context))?;
            let bits = address_space::virtual_address_bits(self.device);
            for reservation in &core.reservations {
                address_space::check_fits(
                    "core reservation",
                    reservation.address,
                    reservation.nbytes as u64,
                    bits,
                )
                .map_err(|error| invalid(format!("{error}; re-export the core for this GPU")))?;
                let mut address = 0;
                driver.check(
                    "cuMemAddressReserve",
                    (driver.reserve)(&mut address, reservation.nbytes, 0, reservation.address, 0),
                )?;
                self.reservations.push((address, reservation.nbytes));
                if address != reservation.address {
                    return Err(invalid(format!(
                        "CUDA address collision: requested {:#x}, reserved {address:#x}",
                        reservation.address
                    )));
                }
            }
        }
        Ok(())
    }

    /// Split `allocate()` into device-only allocation so mapped-host VMA preparation and
    /// pre-faulting can overlap with device weight loading.
    unsafe fn allocate_device(&mut self, core: &Core, phase: &Phase) -> Result<()> {
        let driver = self.driver.clone();
        // SAFETY: Core validation bounds all indexes and relocation fields.
        // Every CUDA resource is immediately retained by self for error cleanup.
        unsafe {
            driver.check("cuCtxSetCurrent", (driver.context_set)(self.context))?;
            let footprint = core
                .allocations
                .iter()
                .filter(|allocation| {
                    matches!(allocation.memory, Memory::Device)
                        && !self
                            .allocations
                            .get(&allocation.name)
                            .is_some_and(|a| a.nbytes > 0)
                })
                .try_fold(0usize, |total, allocation| {
                    total.checked_add(allocation.nbytes)
                })
                .ok_or_else(|| invalid("core device footprint overflows address space"))?;
            let free = self.available_memory()?;
            if footprint > free {
                return Err(invalid(format!(
                    "core needs {footprint} device bytes; only {free} are free"
                )));
            }
            for allocation in &core.allocations {
                if matches!(allocation.memory, Memory::MappedHost)
                    || self
                        .allocations
                        .get(&allocation.name)
                        .is_some_and(|a| a.nbytes > 0)
                {
                    continue;
                }
                if allocation.sizing.is_some() {
                    self.allocations.insert(
                        allocation.name.clone(),
                        Storage {
                            base: 0,
                            address: allocation.address.unwrap(),
                            nbytes: 0,
                            memory: allocation.memory,
                            fixed: true,
                            mappings: Vec::new(),
                        },
                    );
                    continue;
                }
                let mut base = 0;
                let size = allocation.nbytes + allocation.alignment - 1;
                let address = if let Some(address) = allocation.address {
                    match allocation.memory {
                        Memory::Device => {
                            let properties = AllocationProperties {
                                kind: 1,
                                handles: 0,
                                location: Location {
                                    kind: 1,
                                    device: self.device,
                                },
                                windows: null_mut(),
                                flags: [0; 8],
                            };
                            let mut physical = 0;
                            driver.check(
                                "cuMemCreate",
                                (driver.physical_create)(
                                    &mut physical,
                                    allocation.nbytes,
                                    &properties,
                                    0,
                                ),
                            )?;
                            let mapped = (driver.map)(address, allocation.nbytes, 0, physical, 0);
                            (driver.physical_release)(physical);
                            driver.check("cuMemMap", mapped)?;
                        }
                        Memory::MappedHost => unreachable!(),
                        // The owning rank maps peer storage and grants this rank access.
                        Memory::Peer => {}
                    }
                    address
                } else {
                    driver.check("cuMemAlloc_v2", (driver.allocate)(&mut base, size))?;
                    (base + allocation.alignment as u64 - 1) & !(allocation.alignment as u64 - 1)
                };
                self.allocations.insert(
                    allocation.name.clone(),
                    Storage {
                        base,
                        address,
                        nbytes: allocation.nbytes,
                        memory: allocation.memory,
                        fixed: allocation.address.is_some(),
                        mappings: if allocation.address.is_some()
                            && matches!(allocation.memory, Memory::Device)
                        {
                            vec![(address, allocation.nbytes)]
                        } else {
                            Vec::new()
                        },
                    },
                );
                if allocation.address.is_some() && matches!(allocation.memory, Memory::Device) {
                    self.grant_storage_access(&allocation.name)?;
                }
                if allocation
                    .stored_bytes()
                    .saturating_add(core.strided_destination_bytes(&allocation.name))
                    < allocation.nbytes
                    && matches!(allocation.memory, Memory::Device)
                {
                    driver.check(
                        "cuMemsetD8_v2",
                        (driver.zero)(address, 0, allocation.nbytes),
                    )?;
                }
                phase.advance(allocation.nbytes as u64);
            }
            driver.check("cuCtxSynchronize", (driver.context_sync)())?;
        }
        Ok(())
    }

    unsafe fn allocate_mapped_host_vmm(&mut self, core: &Core, phase: &Phase) -> Result<()> {
        if self.host_mappings.is_empty() {
            unsafe { self.allocate_host(core)? };
        }
        for allocation in &core.allocations {
            if allocation.sizing.is_some()
                || !matches!(allocation.memory, Memory::MappedHost)
                || self
                    .allocations
                    .get(&allocation.name)
                    .is_some_and(|s| s.nbytes > 0)
            {
                continue;
            }
            let Some(address) = allocation.address else {
                continue;
            };
            if allocation.nbytes > 0
                && allocation
                    .stored_bytes()
                    .saturating_add(core.strided_destination_bytes(&allocation.name))
                    < allocation.nbytes
            {
                unsafe {
                    std::ptr::write_bytes(address as *mut u8, 0, allocation.nbytes);
                }
            }
            self.allocations.insert(
                allocation.name.clone(),
                Storage {
                    base: 0,
                    address,
                    nbytes: allocation.nbytes,
                    memory: allocation.memory,
                    fixed: true,
                    mappings: Vec::new(),
                },
            );
            phase.advance(allocation.nbytes as u64);
        }
        Ok(())
    }

    /// Map and pre-fault fixed `MappedHost` VMAs (without CUDA context locks) while concurrently
    /// streaming `Device` payload bytes into GPU memory. Returns the `512 MiB` registration chunks
    /// queued for `cuMemHostRegister_v2` during host payload loading.
    unsafe fn load_device_overlapping_mapped_host(
        &mut self,
        path: &Path,
        core: &Core,
        phase: &Phase,
        ranks: usize,
        device_plan: &payload::DeviceLoadPlan,
    ) -> Result<PendingHostRegistration> {
        if self.host_vmm {
            let silent = StartupProgress::silent().phase("Allocate model memory", None);
            unsafe {
                self.allocate_mapped_host_vmm(core, &silent)?;
                let peer_tables = self.load_device_plan(path, core, phase, device_plan)?;
                self.peer_table_allocations.extend(peer_tables);
            }
            return Ok(PendingHostRegistration::default());
        }
        #[cfg(unix)]
        {
            let cancel = std::sync::atomic::AtomicBool::new(false);
            let (device_result, host_result) = std::thread::scope(|scope| {
                let integrated = self.integrated;
                let peer_readers = &self.peer_readers;
                let existing = &self.allocations;
                let cancel_ref = &cancel;
                let host_worker = std::thread::Builder::new()
                    .name(format!("flare-host-alloc-{}", self.rank))
                    .spawn_scoped(scope, move || unsafe {
                        prepare_mapped_host_vmas(
                            integrated,
                            peer_readers,
                            existing,
                            core,
                            ranks,
                            cancel_ref,
                        )
                    });
                let device_result = unsafe { self.load_device_plan(path, core, phase, device_plan) };
                if device_result.is_err() {
                    cancel.store(true, std::sync::atomic::Ordering::Release);
                }
                let host_result = match host_worker {
                    Ok(handle) => match handle.join() {
                        Ok(result) => result,
                        Err(_) => Err(invalid("mapped host allocation thread panicked")),
                    },
                    Err(error) => Err(error.to_string().into()),
                };
                (device_result, host_result)
            });
            let silent = StartupProgress::silent().phase("Allocate model memory", None);
            match host_result {
                Ok((allocation, pending)) => {
                    self.attach_mapped_host(allocation, &silent);
                    let peer_tables = device_result?;
                    self.peer_table_allocations.extend(peer_tables);
                    Ok(pending)
                }
                Err(host_error) => {
                    let peer_tables = device_result?;
                    self.peer_table_allocations.extend(peer_tables);
                    Err(host_error)
                }
            }
        }
        #[cfg(not(unix))]
        {
            unreachable!("non-unix platforms always set host_vmm = true")
        }
    }

    /// Pin and GPU-map previously `mmap`-prepared `MappedHost` chunks in `512 MiB` windows,
    /// signaling `gate` after each chunk so concurrent `O_DIRECT` readers can stream into
    /// registered pages immediately.
    unsafe fn register_pending_mapped_host(
        &mut self,
        core: &Core,
        pending: PendingHostRegistration,
        gate: Option<&payload::RegistrationGate>,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> Result<()> {
        let _close_gate = GateCloseGuard(gate);
        #[cfg(unix)]
        {
            use std::sync::atomic::Ordering;

            if self.host_vmm || pending.chunks.is_empty() {
                return Ok(());
            }
            let driver = self.driver.clone();
            let result = (|| -> Result<()> {
                unsafe {
                    driver.check("cuCtxSetCurrent", (driver.context_set)(self.context))?;
                    for (chunk_addr, chunk_bytes, flags) in pending.chunks {
                        if cancel.load(Ordering::Acquire) {
                            break;
                        }
                        driver.check(
                            "cuMemHostRegister_v2",
                            (driver.host_register)(chunk_addr as Handle, chunk_bytes, flags),
                        )?;
                        self.host_registrations.push(chunk_addr);
                        if let Some(gate) = gate {
                            gate.advance();
                        }
                    }
                    if !cancel.load(Ordering::Acquire) {
                        for allocation in &core.allocations {
                            if allocation.sizing.is_some()
                                || !matches!(allocation.memory, Memory::MappedHost)
                                || allocation.nbytes == 0
                            {
                                continue;
                            }
                            let Some(address) = allocation.address else {
                                continue;
                            };
                            let mut gpu = 0;
                            driver.check(
                                "cuMemHostGetDevicePointer_v2",
                                (driver.host_device)(&mut gpu, address as Handle, 0),
                            )?;
                            if gpu != address {
                                return Err(invalid(
                                    "mapped host address differs from recorded CUDA address",
                                ));
                            }
                        }
                    }
                }
                Ok(())
            })();
            if result.is_err() {
                cancel.store(true, Ordering::Release);
            }
            result
        }
        #[cfg(not(unix))]
        {
            let _ = (core, pending, cancel);
            Ok(())
        }
    }

    #[cfg(unix)]
    fn attach_mapped_host(&mut self, allocation: MappedHostAllocation, phase: &Phase) {
        self.host_mmap_spans.extend(allocation.mappings);
        for (name, storage) in allocation.storages {
            let nbytes = storage.nbytes as u64;
            self.allocations.insert(name, storage);
            phase.advance(nbytes);
        }
    }

    unsafe fn allocate(&mut self, core: &Core, phase: &Phase) -> Result<()> {
        unsafe { self.allocate_device(core, phase)? };
        if self.host_vmm {
            unsafe { self.allocate_mapped_host_vmm(core, phase)? };
            return Ok(());
        }
        #[cfg(unix)]
        {
            let cancel = std::sync::atomic::AtomicBool::new(false);
            let (mapped, pending) = unsafe {
                prepare_mapped_host_vmas(
                    self.integrated,
                    &self.peer_readers,
                    &self.allocations,
                    core,
                    1,
                    &cancel,
                )?
            };
            self.attach_mapped_host(mapped, phase);
            unsafe { self.register_pending_mapped_host(core, pending, None, &cancel)? };
        }
        Ok(())
    }

    fn peer_intervals(&self) -> Vec<(u64, u64)> {
        peer_address_intervals(&self.allocations)
    }

    fn record_peer_tables(&mut self, tables: impl IntoIterator<Item = String>) {
        self.peer_table_allocations.extend(tables);
    }

    fn collect_device_payload_plan<F: payload::Files>(
        &self,
        files: &F,
        core: &Core,
        ranks: usize,
    ) -> Result<payload::DeviceLoadPlan> {
        payload::collect_device_chunks(self, files, core, ranks)
    }

    unsafe fn load_device_plan(
        &self,
        path: &Path,
        core: &Core,
        phase: &Phase,
        device_plan: &payload::DeviceLoadPlan,
    ) -> Result<HashSet<String>> {
        let peer_intervals = peer_address_intervals(&self.allocations);
        unsafe {
            self.driver
                .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))?;
            payload::load_device_plan(self, path, core, phase, device_plan, &peer_intervals)
        }
    }

    unsafe fn apply_payload_relocations(&mut self, core: &Core) -> Result<()> {
        let driver = self.driver.clone();
        unsafe {
            driver.check("cuCtxSetCurrent", (driver.context_set)(self.context))?;
            for allocation in &core.allocations {
                for relocation in &allocation.relocations {
                    let address =
                        self.allocations[&allocation.name].address + relocation.offset as u64;
                    let mut bytes = vec![0u8; relocation.width()];
                    driver.check(
                        "cuMemcpyDtoH_v2",
                        (driver.download)(bytes.as_mut_ptr().cast(), address, bytes.len()),
                    )?;
                    self.relocate(&mut bytes, relocation, 0)?;
                    driver.check(
                        "cuMemcpyHtoD_v2",
                        (driver.upload)(address, bytes.as_ptr().cast(), bytes.len()),
                    )?;
                }
            }
        }
        Ok(())
    }

    #[allow(dead_code)]
    unsafe fn load_payload<F: payload::Files>(
        &mut self,
        files: &F,
        core: &Core,
        phase: &Phase,
        ranks: usize,
    ) -> Result<()> {
        let peer_intervals = peer_address_intervals(&self.allocations);
        unsafe {
            self.driver
                .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))?;
            let peer_tables = payload::load(self, files, core, phase, ranks, &peer_intervals)?;
            self.peer_table_allocations.extend(peer_tables);
            self.apply_payload_relocations(core)
        }
    }

    unsafe fn prepare_kernels<F: payload::Files>(
        &mut self,
        files: &F,
        core: &Core,
        phase: &Phase,
        skip_module: Option<&str>,
        reserve_codec_partition: bool,
    ) -> Result<()> {
        unsafe {
            self.prepare_kernels_with_codec(
                files,
                core,
                phase,
                skip_module,
                reserve_codec_partition,
                None,
            )
        }
    }

    unsafe fn prepare_kernels_with_codec<F: payload::Files>(
        &mut self,
        files: &F,
        core: &Core,
        phase: &Phase,
        skip_module: Option<&str>,
        reserve_codec_partition: bool,
        codec_cubin: Option<&[u8]>,
    ) -> Result<()> {
        let driver = self.driver.clone();
        unsafe {
            // Read and decompress each non-skipped cubin once so static ELF64 stack-limit
            // analysis and cuModuleLoadData share the in-memory bytes without a second read.
            let mut loaded_images: Vec<(&format::Module, Vec<u8>)> =
                Vec::with_capacity(core.modules.len());
            for module in &core.modules {
                if skip_module == Some(module.name.as_str()) {
                    continue;
                }
                let image = files.read(core, &module.file)?;
                if !image.starts_with(b"\x7fELF") {
                    return Err(invalid("module image is not a compiled cubin"));
                }
                loaded_images.push((module, image));
            }
            // Configure recorded limits and Green Context partitions after VA
            // reservations and mappings so cuCtxSetLimit cannot claim core VA.
            let worker = core
                .execution
                .as_ref()
                .and_then(|execution| execution.persistent_workers.first());
            let partition_request = persistent_worker::PartitionRequest::from_options(
                worker.map(|w| w.worker_sm_count),
                reserve_codec_partition,
            )?;
            if partition_request.is_some() && !self.primary_context {
                return Err(invalid(
                    "green context partitioning requires primary-context initialization",
                ));
            }
            // CUDA Green Contexts derived via `cuCtxFromGreenCtx` share `CU_LIMIT_STACK_SIZE`
            // with the underlying primary context and sibling Green Contexts. Always include
            // `codec_cubin` in the static stack analysis whenever supplied, and fail closed to
            // the recorded limit if a codec partition is requested without supplying the codec
            // cubin so `codec_context` is never under-sized and never clobbers serving contexts.
            let by_name: HashMap<&str, &[u8]> = loaded_images
                .iter()
                .map(|(module, image)| (module.name.as_str(), image.as_slice()))
                .collect();
            let auto_stack = if reserve_codec_partition && codec_cubin.is_none() {
                None
            } else {
                stack_limit::analyze_core_stack_limit_from_images(core, &by_name, codec_cubin)
            };
            let effective_context = format::Context {
                flags: core.context.flags,
                cache: core.context.cache,
                limits: if let Some(ref auto) = auto_stack {
                    stack_limit::with_stack_limit(&core.context.limits, auto.target)
                } else {
                    core.context.limits.clone()
                },
            };
            if self.primary_context {
                apply_context_settings(&driver, self.context, &effective_context)?;
                if let Some(request) = partition_request {
                    let worker_graph = worker.map(|w| w.graph.as_str());
                    let (min_compute_sms, max_cluster_size) = core
                        .graphs
                        .iter()
                        .filter(|g| Some(g.name.as_str()) != worker_graph)
                        .fold((0u32, 0u32), |(min_sms, max_cluster), g| {
                            (
                                min_sms.max(g.min_compute_sms),
                                max_cluster.max(g.max_cluster_size),
                            )
                        });
                    let partition = persistent_worker::GreenContextPartition::create(
                        &driver,
                        self.device,
                        request,
                        min_compute_sms,
                        max_cluster_size,
                    )?;
                    let (worker_context, compute_context, codec_context) = (
                        partition.worker_context,
                        partition.compute_context,
                        partition.codec_context,
                    );
                    self.green_partition = Some(partition);
                    if !worker_context.is_null() {
                        apply_context_settings(&driver, worker_context, &effective_context)?;
                    }
                    apply_context_settings(&driver, compute_context, &effective_context)?;
                    if !codec_context.is_null() {
                        apply_context_settings(&driver, codec_context, &effective_context)?;
                    }
                }
            }
            driver.check("cuCtxSetCurrent", (driver.context_set)(self.context))?;
            if !self.primary_context
                && let Some(stack_bytes) =
                    stack_limit::recorded_stack_limit(&effective_context.limits)
            {
                driver.check(
                    "cuCtxSetLimit",
                    (driver.context_limit)(stack_limit::STACK_LIMIT_ID as i32, stack_bytes),
                )?;
            }
            self.applied_stack_limit = auto_stack;
            let (peer_refs, peer_ref_intervals) = collect_peer_referencing_allocations(
                core,
                &self.allocations,
                &self.peer_table_allocations,
            );
            let mut modules = HashMap::new();
            let mut loaded_iter = loaded_images.into_iter();
            for module in &core.modules {
                if skip_module == Some(module.name.as_str()) {
                    phase.advance(1);
                    continue;
                }
                let (_, image) = loaded_iter
                    .next()
                    .expect("loaded module images match non-skipped core.modules");
                let mut handle = null_mut();
                driver.check(
                    "cuModuleLoadData",
                    (driver.module_load)(&mut handle, image.as_ptr().cast()),
                )?;
                self.modules.push(handle);
                modules.insert(&module.name, handle);
                let mut module_uses_peer = false;
                for global in &module.globals {
                    let symbol = CString::new(global.symbol.as_str()).unwrap();
                    let (mut address, mut size) = (0, 0);
                    driver.check(
                        "cuModuleGetGlobal_v2",
                        (driver.module_global)(&mut address, &mut size, handle, symbol.as_ptr()),
                    )?;
                    let mut contents = files.read(core, &global.file)?;
                    if size != global.nbytes || contents.len() != size {
                        return Err(invalid(format!(
                            "module global size mismatch for {}",
                            global.symbol
                        )));
                    }
                    if !peer_ref_intervals.is_empty()
                        && (global
                            .relocations
                            .iter()
                            .any(|rel| peer_refs.contains(&rel.target.allocation))
                            || contains_interval_address(&contents, &peer_ref_intervals, Some(0)))
                    {
                        module_uses_peer = true;
                    }
                    for relocation in &global.relocations {
                        self.relocate(&mut contents, relocation, relocation.offset)?;
                    }
                    driver.check(
                        "cuMemcpyHtoD_v2",
                        (driver.upload)(address, contents.as_ptr().cast(), size),
                    )?;
                }
                if module_uses_peer {
                    self.peer_modules.insert(module.name.clone());
                }
                phase.advance(1);
            }
            for function in &core.functions {
                let symbol = CString::new(function.symbol.as_str()).unwrap();
                let mut handle = null_mut();
                driver.check(
                    "cuModuleGetFunction",
                    (driver.function)(&mut handle, modules[&function.module], symbol.as_ptr()),
                )?;
                driver.check("cuFuncLoad", (driver.function_load)(handle))?;
                for (index, expected) in function.parameter_sizes.iter().enumerate() {
                    let (mut offset, mut size) = (0, 0);
                    driver.check(
                        "cuFuncGetParamInfo",
                        (driver.parameter_info)(handle, index, &mut offset, &mut size),
                    )?;
                    if size != *expected {
                        return Err(invalid("loaded kernel parameter layout differs from core"));
                    }
                }
                let (mut offset, mut size) = (0, 0);
                let status = (driver.parameter_info)(
                    handle,
                    function.parameter_sizes.len(),
                    &mut offset,
                    &mut size,
                );
                if status != 1 {
                    return Err(invalid("loaded kernel parameter count differs from core"));
                }
                for [attribute, value] in &function.attributes {
                    driver.check(
                        "cuFuncSetAttribute",
                        (driver.function_attribute)(handle, *attribute, *value),
                    )?;
                }
                self.functions.insert(function.id, handle);
                phase.advance(1);
            }
            self.peer_refs = Some((peer_refs, peer_ref_intervals));
        }
        Ok(())
    }

    unsafe fn prepare_graphs<F: payload::Files>(
        &mut self,
        files: &F,
        core: &Core,
        phase: &Phase,
    ) -> Result<()> {
        let driver = self.driver.clone();
        unsafe {
            driver.check("cuCtxSetCurrent", (driver.context_set)(self.context))?;
            for name in &core.events {
                let mut event = null_mut();
                driver.check("cuEventCreate", (driver.event_create)(&mut event, 2))?;
                self.events.insert(name.clone(), event);
            }
            let mut dynamic_shared = HashMap::new();
            for &function in self.functions.values() {
                let mut bytes = 0;
                driver.check(
                    "cuFuncGetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)",
                    (driver.function_get_attribute)(&mut bytes, 8, function),
                )?;
                dynamic_shared.insert(function as usize, bytes as u32);
            }
            let (peer_refs, peer_ref_intervals) = self.peer_refs.take().unwrap_or_else(|| {
                collect_peer_referencing_allocations(
                    core,
                    &self.allocations,
                    &self.peer_table_allocations,
                )
            });
            let function_modules: HashMap<usize, &str> = core
                .functions
                .iter()
                .map(|entry| (entry.id, entry.module.as_str()))
                .collect();
            let function_symbols: HashMap<usize, &str> = core
                .functions
                .iter()
                .map(|entry| (entry.id, entry.symbol.as_str()))
                .collect();
            let device_sms = device_sm_count(&driver, self.device)?;
            let worker_graph_name = core
                .execution
                .as_ref()
                .and_then(|execution| execution.persistent_workers.first())
                .map(|worker| worker.graph.as_str());
            for graph in &core.graphs {
                let (graph_context, upload_stream, partition_sms, compute_coscheduled) =
                    if let Some(partition) = self.green_partition.as_ref() {
                        if worker_graph_name == Some(graph.name.as_str()) {
                            (
                                partition.worker_context,
                                partition.worker_stream,
                                Some(partition.worker_sm_count),
                                None,
                            )
                        } else {
                            (
                                partition.compute_context,
                                partition.compute_stream,
                                Some(partition.compute_sm_count),
                                Some(partition.compute_coscheduled_alignment),
                            )
                        }
                    } else {
                        (self.context, null_mut(), None, None)
                    };
                let codec_hint = if self
                    .green_partition
                    .as_ref()
                    .is_some_and(|p| !p.codec_context.is_null())
                {
                    persistent_worker::CPU_CODEC_HINT
                } else {
                    ""
                };
                let avail_sms = partition_sms.unwrap_or(device_sms);
                let (scope, effective_hint) = if partition_sms.is_some() {
                    ("partition", codec_hint)
                } else {
                    ("device", "")
                };
                validate_graph_sm_bounds(
                    &graph.name,
                    graph.min_compute_sms,
                    graph.max_cluster_size,
                    avail_sms,
                    partition_sms.is_some(),
                    effective_hint,
                )?;
                if let Some(alignment) = compute_coscheduled
                    && graph.max_cluster_size > alignment
                {
                    return Err(invalid(format!(
                        "graph {} declares cluster size {}, exceeding compute partition co-scheduled alignment {alignment}{codec_hint}",
                        graph.name, graph.max_cluster_size
                    )));
                }
                driver.check("cuCtxSetCurrent", (driver.context_set)(graph_context))?;
                let mut handle = null_mut();
                driver.check("cuGraphCreate", (driver.graph_create)(&mut handle, 0))?;
                self.templates.push(handle);
                let mut nodes = Vec::with_capacity(graph.node_count);
                let mut has_peer_copies = false;
                let mut has_peer_access = false;
                let mut records = files.records(core, &graph.resource)?;
                for _ in 0..graph.node_count {
                    let node = protobuf::node(records.read()?)?;
                    core.validate_node(&node)?;
                    if let Node::Kernel { function, .. } = &node {
                        if !graph.functions.contains(function) {
                            return Err(invalid(
                                "graph kernel is absent from its dependency index",
                            ));
                        }
                    }
                    let (node_copy_peer, node_access_peer) = node_peer_usage(
                        &node,
                        &function_modules,
                        &self.allocations,
                        &peer_refs,
                        &peer_ref_intervals,
                        &self.peer_modules,
                    );
                    has_peer_copies |= node_copy_peer;
                    has_peer_access |= node_access_peer;
                    let node = &node;
                    let mut result = null_mut();
                    match node {
                        Node::Kernel {
                            function,
                            grid,
                            block,
                            shared,
                            arguments,
                            attributes,
                            cooperative_grid_policy,
                        } => {
                            let function_handle = self.functions[function];
                            let allowance =
                                dynamic_shared.get_mut(&(function_handle as usize)).unwrap();
                            // Captured nodes retain their launch requirements even if later
                            // preparation lowers the function's dynamic shared-memory allowance.
                            if *shared > *allowance {
                                let bytes = i32::try_from(*shared).map_err(|_| {
                                    invalid(
                                        "kernel shared-memory size exceeds CUDA's attribute range",
                                    )
                                })?;
                                driver.check(
                                    "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)",
                                    (driver.function_attribute)(function_handle, 8, bytes),
                                )?;
                                *allowance = *shared;
                            }
                            let mut storage = arguments
                                .iter()
                                .map(|a| self.bind(a))
                                .collect::<Result<Vec<_>>>()?;
                            let mut pointers: Vec<_> =
                                storage.iter_mut().map(|a| a.as_mut_ptr().cast()).collect();
                            let mut params = KernelParams {
                                function: function_handle,
                                grid: *grid,
                                block: *block,
                                shared: *shared,
                                arguments: pointers.as_mut_ptr(),
                                extra: null_mut(),
                                kernel: null_mut(),
                                context: null_mut(),
                            };
                            let status =
                                (driver.graph_kernel)(&mut result, handle, null(), 0, &params);
                            if status != 0 {
                                let symbol = function_symbols
                                    .get(function)
                                    .copied()
                                    .unwrap_or("unknown");
                                driver.check(
                                    &format!(
                                        "cuGraphAddKernelNode_v2 for graph {} node {} kernel {symbol} (grid {grid:?}, block {block:?}, shared {shared})",
                                        graph.name, nodes.len()
                                    ),
                                    status,
                                )?;
                            }
                            for attribute in attributes {
                                let bytes = self.bind(&attribute.value)?;
                                let mut value = [0u64; 8];
                                std::ptr::copy_nonoverlapping(
                                    bytes.as_ptr(),
                                    value.as_mut_ptr().cast(),
                                    64,
                                );
                                if attribute.id == CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION {
                                    // Per-node check also covers legacy cores whose manifest leaves max_cluster_size at 0.
                                    let cluster_size = kernel_cluster_size_from_bytes(&bytes)?;
                                    if cluster_size > 0 {
                                        if cluster_size > avail_sms {
                                            return Err(invalid(format!(
                                                "graph {} kernel cluster size {cluster_size} exceeds {scope} SM count {avail_sms}{effective_hint}",
                                                graph.name
                                            )));
                                        }
                                        if let Some(alignment) = compute_coscheduled
                                            && cluster_size > alignment
                                        {
                                            return Err(invalid(format!(
                                                "graph {} kernel cluster size {cluster_size} exceeds compute partition co-scheduled alignment {alignment}{codec_hint}",
                                                graph.name
                                            )));
                                        }
                                    }
                                }
                                let mut status = (driver.graph_attribute)(
                                    result,
                                    attribute.id,
                                    value.as_ptr().cast(),
                                );
                                if attribute.id == CU_LAUNCH_ATTRIBUTE_COOPERATIVE
                                    && value[0] as u32 != 0
                                    && (status == 720 || (status == 0 && partition_sms.is_some()))
                                {
                                    let symbol = function_symbols
                                        .get(function)
                                        .copied()
                                        .unwrap_or("unknown");
                                    if self.resolve_cooperative_launch(
                                        &mut params,
                                        avail_sms,
                                        *cooperative_grid_policy,
                                        status == 720,
                                        &graph.name,
                                        symbol,
                                        effective_hint,
                                    )? {
                                        driver.check(
                                            "cuGraphKernelNodeSetParams_v2",
                                            (driver.graph_kernel_params)(result, &params),
                                        )?;
                                        status = (driver.graph_attribute)(
                                            result,
                                            attribute.id,
                                            value.as_ptr().cast(),
                                        );
                                    }
                                }
                                driver.check("cuGraphKernelNodeSetAttribute", status)?;
                            }
                        }
                        Node::Memset {
                            destination,
                            pitch,
                            value,
                            element_size,
                            width,
                            height,
                        } => {
                            let params = MemsetParams {
                                destination: self.address(destination),
                                pitch: *pitch,
                                value: *value,
                                element_size: *element_size,
                                width: *width,
                                height: *height,
                            };
                            let status = (driver.graph_memset)(
                                &mut result,
                                handle,
                                null(),
                                0,
                                &params,
                                graph_context,
                            );
                            if status == 1 {
                                // Tegra CUDA 12.6 rejects VMM addresses in cuGraphAddMemsetNode
                                // directly, but accepts the same memset captured as a child graph.
                                let mut stream = null_mut();
                                driver.check("cuStreamCreate", (driver.stream_create)(&mut stream, 1))?;
                                let mut child = null_mut();
                                let captured = (|| -> Result<()> {
                                    driver.check(
                                        "cuStreamBeginCapture_v2",
                                        (driver.stream_begin_capture)(stream, 2),
                                    )?;
                                    let memset_status = if params.height <= 1 {
                                        match params.element_size {
                                            1 => (driver.memset_d8_async)(
                                                params.destination,
                                                params.value as u8,
                                                params.width,
                                                stream,
                                            ),
                                            2 => (driver.memset_d16_async)(
                                                params.destination,
                                                params.value as u16,
                                                params.width,
                                                stream,
                                            ),
                                            4 => (driver.memset_d32_async)(
                                                params.destination,
                                                params.value,
                                                params.width,
                                                stream,
                                            ),
                                            _ => 1,
                                        }
                                    } else {
                                        match params.element_size {
                                            1 => (driver.memset_d2d8_async)(
                                                params.destination,
                                                params.pitch,
                                                params.value as u8,
                                                params.width,
                                                params.height,
                                                stream,
                                            ),
                                            2 => (driver.memset_d2d16_async)(
                                                params.destination,
                                                params.pitch,
                                                params.value as u16,
                                                params.width,
                                                params.height,
                                                stream,
                                            ),
                                            4 => (driver.memset_d2d32_async)(
                                                params.destination,
                                                params.pitch,
                                                params.value,
                                                params.width,
                                                params.height,
                                                stream,
                                            ),
                                            _ => 1,
                                        }
                                    };
                                    let end_status = (driver.stream_end_capture)(stream, &mut child);
                                    driver.check("cuMemsetAsync(graph capture)", memset_status)?;
                                    driver.check("cuStreamEndCapture", end_status)?;
                                    driver.check(
                                        "cuGraphAddChildGraphNode",
                                        (driver.graph_child)(&mut result, handle, null(), 0, child),
                                    )
                                })();
                                if !child.is_null() {
                                    let _ = (driver.graph_destroy)(child);
                                }
                                let _ = (driver.stream_destroy)(stream);
                                captured?;
                            } else {
                                driver.check("cuGraphAddMemsetNode", status)?;
                            }
                        }
                        Node::Empty => {
                            driver.check(
                                "cuGraphAddEmptyNode",
                                (driver.graph_empty)(&mut result, handle, null(), 0),
                            )?;
                        }
                        Node::EventWait { event } => {
                            driver.check(
                                "cuGraphAddEventWaitNode",
                                (driver.graph_event_wait)(
                                    &mut result,
                                    handle,
                                    null(),
                                    0,
                                    self.events[event],
                                ),
                            )?;
                        }
                        Node::Copy {
                            source,
                            destination,
                            nbytes,
                        } => {
                            let endpoint = |reference| CopyEndpoint {
                                memory_type: 2,
                                device: self.address(reference),
                                pitch: *nbytes,
                                height: 1,
                                ..CopyEndpoint::default()
                            };
                            let params = CopyParams {
                                source: endpoint(source),
                                destination: endpoint(destination),
                                width: *nbytes,
                                height: 1,
                                depth: 1,
                            };
                            driver.check(
                                "cuGraphAddMemcpyNode",
                                (driver.graph_copy)(
                                    &mut result,
                                    handle,
                                    null(),
                                    0,
                                    &params,
                                    graph_context,
                                ),
                            )?;
                        }
                    }
                    nodes.push(result);
                    phase.advance(1);
                }
                let mut dependencies = format::Dependencies::new(graph.node_count);
                let add_dependencies = |sources: &mut Vec<Handle>,
                                        destinations: &mut Vec<Handle>,
                                        data: &mut Vec<[u8; 8]>|
                 -> Result<()> {
                    if sources.is_empty() {
                        return Ok(());
                    }
                    driver.check(
                        "cuGraphAddDependencies_v2",
                        (driver.graph_edges)(
                            handle,
                            sources.as_ptr(),
                            destinations.as_ptr(),
                            data.as_ptr(),
                            data.len(),
                        ),
                    )?;
                    sources.clear();
                    destinations.clear();
                    data.clear();
                    Ok(())
                };
                for begin in (0..graph.edge_count).step_by(4096) {
                    let mut sources = Vec::new();
                    let mut destinations = Vec::new();
                    let mut data = Vec::new();
                    for _ in begin..(begin + 4096).min(graph.edge_count) {
                        let edge = protobuf::edge(records.read()?)?;
                        dependencies.add(&edge)?;
                        if data.last().is_some_and(|previous| previous != &edge.data) {
                            // A mixed batch can apply its first annotation to every
                            // edge. Flush at each change so programmatic ports and
                            // types survive without changing captured edge order.
                            add_dependencies(&mut sources, &mut destinations, &mut data)?;
                        }
                        sources.push(nodes[edge.source]);
                        destinations.push(nodes[edge.destination]);
                        data.push(edge.data);
                    }
                    add_dependencies(&mut sources, &mut destinations, &mut data)?;
                }
                dependencies.finish()?;
                records.finish()?;
                let mut executable = null_mut();
                driver.check(
                    "cuGraphInstantiateWithFlags",
                    (driver.graph_instantiate)(&mut executable, handle, graph.flags),
                )?;
                self.executables.push(executable);
                self.names.push(graph.name.clone());
                self.peer_copy_graphs.push(has_peer_copies);
                self.peer_access_graphs.push(has_peer_access);
                driver.check(
                    "cuGraphUpload",
                    (driver.graph_upload)(executable, upload_stream),
                )?;
                if upload_stream.is_null() {
                    driver.check("cuCtxSynchronize", (driver.context_sync)())?;
                } else {
                    driver.check("cuStreamSynchronize", (driver.stream_sync)(upload_stream))?;
                }
                driver.check("cuGraphDestroy", (driver.graph_destroy)(handle))?;
                self.templates.pop();
                phase.advance(1);
            }
            self.functions.clear();
            driver.check("cuCtxSetCurrent", (driver.context_set)(self.context))?;
            driver.check("cuCtxSynchronize", (driver.context_sync)())?;
            if let Some(worker) = core
                .execution
                .as_ref()
                .and_then(|execution| execution.persistent_workers.first())
            {
                let partition = self.green_partition.as_ref().ok_or_else(|| {
                    invalid("persistent worker requires an initialized green context partition")
                })?;
                let index = self
                    .names
                    .iter()
                    .position(|name| *name == worker.graph)
                    .ok_or_else(|| invalid("persistent worker references an unknown graph"))?;
                let stop_flag = worker
                    .stop_flag
                    .as_ref()
                    .ok_or_else(|| invalid("persistent worker requires a stop_flag reference"))?;
                let stop_alloc = self.allocation(&stop_flag.allocation)?;
                let stop_offset = protobuf::size(stop_flag.offset)?;
                if stop_offset % 4 != 0
                    || stop_offset
                        .checked_add(4)
                        .is_none_or(|end| end > stop_alloc.nbytes)
                {
                    return Err(invalid(
                        "persistent worker stop flag offset must be 4-byte aligned and in bounds",
                    ));
                }
                let stop_flag_address = stop_alloc.address + stop_offset;
                let (metrics_address, metrics_count) = match (
                    worker.metrics.as_ref(),
                    worker.metrics_count,
                ) {
                    (None, 0) => (0usize, 0usize),
                    (Some(_), 0) => {
                        return Err(invalid(
                            "persistent worker metrics reference requires a positive metrics_count",
                        ));
                    }
                    (None, _) => {
                        return Err(invalid(
                            "persistent worker metrics_count requires a metrics reference",
                        ));
                    }
                    (Some(metrics), count) => {
                        let metrics_alloc =
                            self.allocations.get(&metrics.allocation).ok_or_else(|| {
                                invalid(format!("unknown allocation {:?}", metrics.allocation))
                            })?;
                        if !matches!(metrics_alloc.memory, Memory::MappedHost) {
                            return Err(invalid(
                                "persistent worker metrics must reside in a mapped host allocation",
                            ));
                        }
                        let metrics_offset = protobuf::size(metrics.offset)?;
                        let count = count as usize;
                        let metrics_bytes = count
                            .checked_mul(std::mem::size_of::<u64>())
                            .ok_or_else(|| invalid("persistent worker metrics size overflow"))?;
                        if metrics_offset % std::mem::align_of::<u64>() != 0
                            || metrics_offset
                                .checked_add(metrics_bytes)
                                .is_none_or(|end| end > metrics_alloc.nbytes)
                        {
                            return Err(invalid(
                                "persistent worker metrics offset must be 8-byte aligned and in bounds",
                            ));
                        }
                        let address = (metrics_alloc.address as usize)
                            .checked_add(metrics_offset)
                            .ok_or_else(|| {
                                invalid("persistent worker metrics address overflow")
                            })?;
                        (address, count)
                    }
                };
                self.persistent_worker = Some(persistent_worker::PersistentWorkerRuntime::new(
                    worker.graph.clone(),
                    partition.worker_sm_count,
                    self.driver.clone(),
                    partition.worker_context,
                    partition.worker_stream,
                    self.executables[index],
                    stop_flag_address,
                    metrics_address,
                    metrics_count,
                ));
            }
        }
        Ok(())
    }

    /// True when at least one graph contains a Copy Engine `Node::Copy` targeting `Memory::Peer`.
    /// Used by `Execution.async_transfers` compatibility validation, independent of PCIe
    /// kernel-collective `CopyEngineGate` gating.
    pub(super) fn has_any_peer_copy_graphs(&self) -> bool {
        self.peer_copy_graphs.iter().any(|&has_peer| has_peer)
    }

    /// True when at least one graph touches `Memory::Peer` via copy, memset, kernel arguments,
    /// indirect pointer tables, or module globals.
    pub(super) fn has_any_peer_access_graphs(&self) -> bool {
        self.peer_access_graphs.iter().any(|&has_peer| has_peer)
    }

    /// Configure whether single-host PCIe multi-rank `CopyEngineGate` gating covers all
    /// peer-access graphs (`peer_access_graphs`) rather than only `Node::Copy(Memory::Peer)`.
    pub(super) fn set_gate_peer_access(&mut self, gate: bool) {
        self.gate_peer_access = gate;
    }

    /// True when prepared graph `index` must acquire `CopyEngineGate` during serving.
    pub(super) fn graph_uses_copy_gate(&self, index: usize) -> bool {
        if self.gate_peer_access {
            self.peer_access_graphs.get(index).copied().unwrap_or(false)
        } else {
            self.peer_copy_graphs.get(index).copied().unwrap_or(false)
        }
    }

    unsafe fn resolve_cooperative_launch(
        &self,
        params: &mut KernelParams,
        avail_sms: u32,
        policy: CooperativeGridPolicy,
        launch_too_large: bool,
        graph_name: &str,
        symbol: &str,
        codec_hint: &str,
    ) -> Result<bool> {
        let threads = params
            .block
            .iter()
            .try_fold(1i32, |n, &dim| n.checked_mul(i32::try_from(dim).ok()?))
            .ok_or_else(|| invalid("cooperative kernel block size overflow"))?;
        let mut blocks_per_sm = 0;
        unsafe {
            self.driver.check(
                "cuOccupancyMaxActiveBlocksPerMultiprocessor",
                (self.driver.occupancy)(
                    &mut blocks_per_sm,
                    params.function,
                    threads,
                    params.shared as usize,
                ),
            )?;
        }
        if blocks_per_sm <= 0 || avail_sms == 0 {
            return Err(invalid("cooperative kernel has no resident CTA capacity"));
        }
        let capacity = blocks_per_sm as u64 * u64::from(avail_sms);
        match plan_cooperative_grid(
            params.grid,
            capacity,
            policy,
            launch_too_large,
            graph_name,
            symbol,
            blocks_per_sm,
            avail_sms,
            codec_hint,
        )? {
            Some(clamped) => {
                params.grid = clamped;
                Ok(true)
            }
            None => Ok(false),
        }
    }

    pub fn graph_names(&self) -> &[String] {
        &self.names
    }

    /// The rank's prefix checkpoint storage, present after cache allocation.
    pub fn cache_geometry(&self) -> Option<&flare_selene::CacheGeometry> {
        self.cache.as_ref()
    }

    pub(super) fn execution_context(&self) -> Handle {
        self.green_partition
            .as_ref()
            .map_or(self.context, |partition| partition.compute_context)
    }

    /// CUDA context for host prefix-cache offload streams and GPU codec kernels.
    ///
    /// When GPU checkpoint compression is enabled, Helios reserves a disjoint codec
    /// green context (2-way `(codec, compute)` or 3-way `(worker, codec, compute)`)
    /// so codec kernels never contend with cooperative compute SMs. Without a codec
    /// partition, offload uses the rank's base context so DMA-only transfers do not
    /// bind to the compute green context.
    pub(super) fn offload_context(&self) -> Handle {
        self.green_partition
            .as_ref()
            .filter(|partition| !partition.codec_context.is_null())
            .map_or(self.context, |partition| partition.codec_context)
    }

    /// Map physical VMM backing for one runtime-sized `Capacity::DEVICE_POOL` allocation
    /// at its fixed reserved CUDA virtual address, grant access, and zero it.
    pub(in crate::runtime_core) unsafe fn map_device_pool(
        &mut self,
        allocation: &format::Allocation,
        nbytes: usize,
    ) -> Result<()> {
        if nbytes == 0 {
            return Ok(());
        }
        let address = allocation
            .address
            .ok_or_else(|| invalid("runtime-sized device pool requires a fixed virtual address"))?;
        if nbytes % allocation.alignment != 0 || nbytes > allocation.extent() {
            return Err(invalid(
                "runtime-sized device pool size must be aligned and within its virtual extent",
            ));
        }
        let driver = self.driver.clone();
        unsafe {
            driver.check("cuCtxSetCurrent", (driver.context_set)(self.context))?;
            let properties = AllocationProperties {
                kind: 1,
                handles: 0,
                location: Location {
                    kind: 1,
                    device: self.device,
                },
                windows: null_mut(),
                flags: [0; 8],
            };
            let mut physical = 0;
            driver.check(
                "cuMemCreate(device_pool)",
                (driver.physical_create)(&mut physical, nbytes, &properties, 0),
            )?;
            let mapped = (driver.map)(address, nbytes, 0, physical, 0);
            (driver.physical_release)(physical);
            driver.check("cuMemMap(device_pool)", mapped)?;
            if let Some(storage) = self.allocations.get_mut(&allocation.name) {
                storage.nbytes = nbytes;
                storage.mappings = vec![(address, nbytes)];
            }
            self.grant_storage_access(&allocation.name)?;
            driver.check("cuMemsetD8_v2(device_pool)", (driver.zero)(address, 0, nbytes))?;
            driver.check("cuCtxSynchronize", (driver.context_sync)())?;
        }
        Ok(())
    }

    /// Resolve authenticated external extents, allocate pinned host pools, publish startup
    /// control headers, and prepare every `Execution.async_transfers` channel on this rank.
    ///
    /// When `allow_host_pool_stepdown` is true (no explicit `--pool-ram` override), a host
    /// pool allocation or CUDA pinning failure steps the host pool size down in powers of two
    /// (aligned to 2 MiB, down to zero) so automatic configuration degrades cleanly from RAM
    /// offload toward disk offload instead of failing startup.
    pub(in crate::runtime_core) unsafe fn prepare_async_transfers<F: payload::Files>(
        &mut self,
        files: &F,
        core: &Core,
        planned_host_cap: u64,
        allow_host_pool_stepdown: bool,
        global_rank: usize,
    ) -> Result<u64> {
        let Some(execution) = core.execution.as_ref() else {
            return Ok(0);
        };
        if execution.async_transfers.is_empty() {
            return Ok(0);
        }
        let mut remaining_host = planned_host_cap;
        let mut total_extent_bytes = 0u64;
        for channel in &execution.async_transfers {
            let device_pool = self.allocation(&channel.device_pool)?;
            let control_ref = channel.control.as_ref().ok_or_else(|| {
                invalid(format!(
                    "async transfer channel {:?} lacks a control reference",
                    channel.name
                ))
            })?;
            let control_alloc = self.allocation(&control_ref.allocation)?;
            let control_offset = protobuf::size(control_ref.offset)?;
            let control_bytes = protobuf::size(channel.control_bytes)?;
            let device_completions_base = match channel.device_completions.as_ref() {
                Some(comp_ref) => {
                    let comp_alloc = self.allocation(&comp_ref.allocation)?;
                    comp_alloc.address as u64 + comp_ref.offset
                }
                None => 0,
            };

            // Resolve authenticated extents from either payload-format `external_extents` or legacy `extents`.
            let mut source_file_map: HashMap<usize, u32> = HashMap::new();
            let mut opened_files: Vec<std::fs::File> = Vec::new();
            let mut open_source = |src_idx: usize| -> Result<u32> {
                if let Some(&local_idx) = source_file_map.get(&src_idx) {
                    return Ok(local_idx);
                }
                let direct = files.direct_file(src_idx)?;
                let cloned = direct
                    .try_clone()
                    .map_err(|e| invalid(format!("clone direct core file: {e}")))?;
                let local_idx = u32::try_from(opened_files.len())
                    .map_err(|_| invalid("too many external extent files"))?;
                opened_files.push(cloned);
                source_file_map.insert(src_idx, local_idx);
                Ok(local_idx)
            };

            let extents = if let Some(table) = core
                .external_extents
                .iter()
                .find(|t| t.channel == channel.name)
            {
                let dir_bytes = files.read(core, &table.directory)?;
                let mut resolved_segments = Vec::with_capacity(table.segments.len());
                for seg_key in &table.segments {
                    let span = files.span(core, seg_key)?;
                    let src_idx = files.source_index(span)?;
                    let (_, abs_off) = files.source(span)?;
                    let local_file = open_source(src_idx)?;
                    resolved_segments.push((local_file, abs_off, span.nbytes));
                }
                crate::async_transfer::decode_extent_directory(
                    &dir_bytes,
                    &resolved_segments,
                    channel.alignment,
                )
                .map_err(invalid)?
            } else {
                let align_mask = u64::from(channel.alignment) - 1;
                let mut entries = Vec::with_capacity(channel.extents.len());
                for (idx, span) in channel.extents.iter().enumerate() {
                    let src_idx = files.source_index(span)?;
                    let (_, abs_off) = files.source(span)?;
                    if span.nbytes == 0
                        || (abs_off & align_mask) != 0
                        || (span.nbytes & align_mask) != 0
                    {
                        return Err(invalid(format!(
                            "async transfer extent {idx} violates {}-byte direct-I/O alignment",
                            channel.alignment
                        )));
                    }
                    let local_file = open_source(src_idx)?;
                    entries.push(crate::async_transfer::ExtentEntry {
                        file_index: local_file,
                        offset: abs_off,
                        nbytes: span.nbytes,
                    });
                }
                entries
            };
            total_extent_bytes = extents
                .iter()
                .fold(total_extent_bytes, |acc, ext| acc.saturating_add(ext.nbytes));

            let mut host_pool_bytes = crate::async_transfer::resolve_pool_bytes(
                remaining_host,
                None,
                channel.max_host_pool_bytes,
                2 << 20,
            );
            let runtime = loop {
                let cloned_files = opened_files
                    .iter()
                    .map(|f| {
                        f.try_clone()
                            .map_err(|e| invalid(format!("clone direct core file: {e}")))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let io_backend =
                    crate::async_transfer::io_backend::from_direct_files(cloned_files)
                        .map_err(|e| invalid(format!("create async transfer I/O backend: {e}")))?;

                let cfg = crate::async_transfer::ChannelConfig {
                    name: channel.name.clone(),
                    rank: global_rank,
                    device_pool_base: device_pool.address as u64,
                    device_pool_bytes: device_pool.nbytes as u64,
                    host_pool_bytes,
                    control_address: control_alloc.address + control_offset,
                    control_bytes,
                    device_completions_base,
                    completion_slots: channel.completion_slots,
                    ring_capacity: channel.ring_capacity,
                    alignment: channel.alignment,
                    extents: extents.clone(),
                };
                match unsafe {
                    crate::async_transfer::AsyncTransferRuntime::new(
                        cfg,
                        self.driver.clone(),
                        self.context,
                        self.device,
                        io_backend,
                    )
                } {
                    Ok(runtime) => break runtime,
                    Err(err) if allow_host_pool_stepdown && host_pool_bytes > 0 => {
                        let next = (host_pool_bytes / 2) & !((2u64 << 20) - 1);
                        host_pool_bytes = if next == host_pool_bytes { 0 } else { next };
                        let _ = err;
                    }
                    Err(err) => return Err(err),
                }
            };
            remaining_host = remaining_host.saturating_sub(host_pool_bytes);
            self.async_transfers.push(runtime);
        }
        Ok(total_extent_bytes)
    }

    /// Start all prepared `AsyncTransfer` channel workers on this rank.
    pub fn start_async_transfers(&self) -> Result<()> {
        for channel in &self.async_transfers {
            channel.start()?;
        }
        Ok(())
    }

    /// Stop and drain all prepared `AsyncTransfer` channel workers on this rank.
    pub fn stop_async_transfers(&self) -> Result<()> {
        let mut first_err = None;
        for channel in self.async_transfers.iter().rev() {
            if let Err(err) = channel.stop() {
                first_err.get_or_insert(err);
            }
        }
        match first_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    /// Lock-free telemetry snapshots for all `AsyncTransfer` channels on this rank.
    pub fn async_transfer_snapshots(&self) -> Vec<crate::async_transfer::AsyncTransferSnapshot> {
        self.async_transfers.iter().map(|c| c.snapshot()).collect()
    }

    /// Shared handles to all `AsyncTransfer` channels owned by this rank for lock-free telemetry.
    pub fn async_transfer_handles(
        &self,
    ) -> Vec<Arc<crate::async_transfer::AsyncTransferRuntime>> {
        self.async_transfers.clone()
    }

    /// Launch the prepared persistent worker graph once on its green-context worker stream.
    /// No-op when the core declares no persistent worker or the worker is already running.
    pub fn start_persistent_worker(&self) -> Result<()> {
        match self.persistent_worker.as_ref() {
            Some(worker) => worker.start(),
            None => Ok(()),
        }
    }

    /// Signal the mapped-host stop flag and drain the persistent worker stream.
    /// Idempotent when already stopped or when no persistent worker was configured.
    pub fn stop_persistent_worker(&self) -> Result<()> {
        match self.persistent_worker.as_ref() {
            Some(worker) => worker.stop(),
            None => Ok(()),
        }
    }

    /// Current lifecycle state of the rank's persistent worker, if declared.
    pub fn persistent_worker_state(&self) -> Option<WorkerState> {
        self.persistent_worker.as_ref().map(|worker| worker.state())
    }

    /// Lock-free telemetry snapshot from the rank's persistent worker, if declared.
    pub fn persistent_worker_snapshot(
        &self,
    ) -> Option<crate::execution::PersistentWorkerSnapshot> {
        self.persistent_worker
            .as_ref()
            .map(|worker| worker.snapshot())
    }
    pub(super) fn persistent_worker_control(
        &self,
    ) -> Option<crate::execution::PersistentWorkerControl> {
        self.persistent_worker
            .as_ref()
            .map(persistent_worker::PersistentWorkerRuntime::control)
    }

    pub fn graph_bundle(&self) -> GraphBundle {
        GraphBundle {
            context: self.execution_context() as usize,
            device: self.device,
            graph_execs: self.executables.iter().map(|v| *v as usize).collect(),
            buffers: self
                .allocations
                .values()
                .filter(|a| !matches!(a.memory, Memory::Peer))
                .map(|a| BufferSpan {
                    address: a.address as usize,
                    nbytes: a.nbytes,
                })
                .collect(),
        }
    }

    pub fn allocation(&self, name: &str) -> Result<BufferSpan> {
        let a = self
            .allocations
            .get(name)
            .ok_or_else(|| invalid(format!("unknown allocation {name:?}")))?;
        Ok(BufferSpan {
            address: a.address as usize,
            nbytes: a.nbytes,
        })
    }

    /// Copy an allocation after the caller has drained every replay that uses it.
    pub fn download(&self, name: &str) -> Result<Vec<u8>> {
        if matches!(
            self.persistent_worker_state(),
            Some(WorkerState::Running | WorkerState::Draining | WorkerState::FailedDrain)
        ) {
            return Err(invalid(
                "cannot synchronize primary context while persistent worker is running",
            ));
        }
        let a = self.allocation(name)?;
        let mut bytes = vec![0u8; a.nbytes];
        // SAFETY: The allocation remains owned by self and the output is sized to it.
        unsafe {
            self.driver
                .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))?;
            self.driver
                .check("cuCtxSynchronize", (self.driver.context_sync)())?;
            self.driver.check(
                "cuMemcpyDtoH_v2",
                (self.driver.download)(bytes.as_mut_ptr().cast(), a.address as u64, bytes.len()),
            )?;
        }
        Ok(bytes)
    }

    /// Replace allocation contents after draining replay on the owned context.
    pub fn upload(&self, name: &str, bytes: &[u8]) -> Result<()> {
        if matches!(
            self.persistent_worker_state(),
            Some(WorkerState::Running | WorkerState::Draining | WorkerState::FailedDrain)
        ) {
            return Err(invalid(
                "cannot synchronize primary context while persistent worker is running",
            ));
        }
        let a = self.allocation(name)?;
        if bytes.len() != a.nbytes {
            return Err(invalid("upload size differs from allocation"));
        }
        // SAFETY: The owned allocation and input span have equal validated sizes.
        unsafe {
            self.driver
                .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))?;
            self.driver
                .check("cuCtxSynchronize", (self.driver.context_sync)())?;
            self.driver.check(
                "cuMemcpyHtoD_v2",
                (self.driver.upload)(a.address as u64, bytes.as_ptr().cast(), bytes.len()),
            )?;
        }
        Ok(())
    }
}

fn stop_rank_workers(
    stop_persistent_worker: impl FnOnce() -> Result<()>,
    stop_async_transfers: impl FnOnce() -> Result<()>,
) -> bool {
    let worker_ok = stop_persistent_worker().is_ok();
    let transfers_ok = stop_async_transfers().is_ok();
    worker_ok && transfers_ok
}

impl NativeResources {
    /// Phase 1 of teardown: stop any persistent worker and all async transfer channels without
    /// short-circuiting, then synchronize this rank's CUDA context while all peer-accessible
    /// device memory, `MappedHost` mailboxes, and host workers remain live.
    ///
    /// Returns `false` when any worker, channel, or context fails to confirm drain, retaining
    /// the driver and preventing subsequent teardown phases from unmapping live memory.
    pub(super) fn drain_execution_context(&mut self) -> bool {
        if self.context.is_null() {
            return true;
        }
        let workers_drained = stop_rank_workers(
            || self.stop_persistent_worker(),
            || self.stop_async_transfers(),
        );
        if !workers_drained {
            std::mem::forget(self.driver.clone());
            self.context = null_mut();
            return false;
        }
        unsafe {
            let mut previous = null_mut();
            let had_previous = (self.driver.context_get)(&mut previous) == 0;
            let synced = (self.driver.context_set)(self.context) == 0
                && (self.driver.context_sync)() == 0;
            if had_previous && previous != self.context {
                let _ = (self.driver.context_set)(previous);
            }
            if !synced {
                std::mem::forget(self.driver.clone());
                self.context = null_mut();
                return false;
            }
            true
        }
    }

    /// Phase 2 of teardown: destroy all graphs, modules, events, streams, and device/host
    /// mappings after every rank has drained and host offload/Engram threads have joined,
    /// while peer contexts and shared VA reservations remain alive.
    pub(super) fn destroy_execution_resources(&mut self) -> bool {
        if self.context.is_null() {
            return true;
        }
        unsafe {
            let mut previous = null_mut();
            let had_previous = (self.driver.context_get)(&mut previous) == 0;
            if (self.driver.context_set)(self.context) != 0 {
                if had_previous && previous != self.context {
                    let _ = (self.driver.context_set)(previous);
                }
                std::mem::forget(self.driver.clone());
                self.context = null_mut();
                return false;
            }
            if let Some(partition) = self.green_partition.as_mut() {
                partition.destroy_streams(&self.driver);
            }
            for executable in self.executables.drain(..).rev() {
                (self.driver.executable_destroy)(executable);
            }
            for graph in self.templates.drain(..).rev() {
                (self.driver.graph_destroy)(graph);
            }
            for (_, event) in std::mem::take(&mut self.events) {
                (self.driver.event_destroy)(event);
            }
            for module in self.modules.drain(..).rev() {
                (self.driver.module_unload)(module);
            }
            if let Some(worker) = &self.persistent_worker {
                worker.invalidate_metrics();
            }
            for channel in &self.async_transfers {
                channel.invalidate_control();
            }
            for (_, allocation) in std::mem::take(&mut self.allocations) {
                if allocation.nbytes == 0 {
                    continue;
                }
                match (allocation.memory, allocation.fixed) {
                    (Memory::Device, false) => {
                        (self.driver.free)(allocation.base);
                    }
                    (Memory::Device, true) => {
                        for &(address, bytes) in &allocation.mappings {
                            (self.driver.unmap)(address, bytes);
                        }
                    }
                    (Memory::MappedHost, _) => {}
                    (Memory::Peer, _) => {}
                }
            }
            #[cfg(unix)]
            for address in self.host_registrations.drain(..).rev() {
                (self.driver.host_unregister)(address as Handle);
            }
            #[cfg(unix)]
            for (address, bytes) in self.host_mmap_spans.drain(..).rev() {
                libc::munmap(address as Handle, bytes);
            }
            for (address, bytes) in self.host_mappings.drain(..).rev() {
                (self.driver.unmap)(address, bytes);
            }
            self.async_transfers.clear();
            self.persistent_worker = None;
            if had_previous && previous != self.context {
                (self.driver.context_set)(previous);
            }
            true
        }
    }

    /// Phase 3 of teardown: destroy green contexts, release VA reservations, and destroy or
    /// release this rank's CUDA context.
    pub(super) fn release_reservations_and_context(&mut self) {
        if self.context.is_null() {
            return;
        }
        let context = std::mem::replace(&mut self.context, null_mut());
        unsafe {
            let mut previous = null_mut();
            let had_previous = (self.driver.context_get)(&mut previous) == 0;
            if (self.driver.context_set)(context) != 0 {
                std::mem::forget(self.driver.clone());
                return;
            }
            let mut previous_destroyed = false;
            if let Some(mut partition) = self.green_partition.take() {
                if (!partition.worker_context.is_null() && previous == partition.worker_context)
                    || previous == partition.compute_context
                    || (!partition.codec_context.is_null() && previous == partition.codec_context)
                {
                    previous_destroyed = true;
                }
                partition.destroy_green_contexts(&self.driver);
            }
            for (address, size) in self.reservations.drain(..).rev() {
                (self.driver.release_address)(address, size);
            }
            if self.primary_context {
                if !had_previous || previous == context || previous_destroyed {
                    let _ = (self.driver.context_set)(null_mut());
                }
                (self.driver.primary_ctx_release)(self.device);
            } else {
                (self.driver.context_destroy)(context);
            }
            if had_previous && previous != context && !previous_destroyed {
                (self.driver.context_set)(previous);
            }
        }
    }
}

impl Drop for NativeResources {
    fn drop(&mut self) {
        // SAFETY: This owner is the sole resource destroyer. On a failed drain,
        // retain the driver and all GPU resources until process termination.
        if self.drain_execution_context() && self.destroy_execution_resources() {
            self.release_reservations_and_context();
        }
    }
}

unsafe fn apply_context_settings(
    driver: &Driver,
    context: Handle,
    settings: &format::Context,
) -> Result<()> {
    unsafe {
        let mut previous = null_mut();
        let had_previous = (driver.context_get)(&mut previous) == 0;
        driver.check("cuCtxSetCurrent", (driver.context_set)(context))?;
        let configured = (|| -> Result<()> {
            for [limit, value] in &settings.limits {
                driver.check(
                    "cuCtxSetLimit",
                    (driver.context_limit)(*limit as i32, *value),
                )?;
            }
            driver.check(
                "cuCtxSetCacheConfig",
                (driver.context_cache)(settings.cache),
            )
        })();
        if had_previous && previous != context {
            let _ = (driver.context_set)(previous);
        }
        configured
    }
}

#[cfg(test)]
mod peer_usage_tests {
    use super::*;
    use format::{Allocation, Attribute, Function, Module};

    fn storage(address: u64, nbytes: usize, memory: Memory) -> Storage {
        Storage {
            base: address,
            address,
            nbytes,
            memory,
            fixed: true,
            mappings: Vec::new(),
        }
    }

    fn minimal_core(allocations: Vec<Allocation>, functions: Vec<Function>) -> Core {
        Core {
            resources: HashMap::new(),
            architecture: [12, 0],
            allocations,
            modules: vec![Module {
                name: "mod0".into(),
                file: "mod0.cubin".into(),
                globals: Vec::new(),
            }],
            functions,
            graphs: Vec::new(),
            reservations: Vec::new(),
            execution: None,
            context: format::Context::default(),
            events: Vec::new(),
            strided_initializers: Vec::new(),
            external_extents: Vec::new(),
        }
    }

    fn alloc_desc(name: &str, address: u64, nbytes: usize, memory: Memory, relocations: Vec<Relocation>) -> Allocation {
        Allocation {
            name: name.into(),
            nbytes,
            alignment: 256,
            file: None,
            data_spans: Vec::new(),
            sources: Vec::new(),
            relocations,
            address: Some(address),
            memory,
            sizing: None,
        }
    }

    #[test]
    fn node_peer_usage_distinguishes_peer_copy_nodes_from_kernel_and_table_peer_access() {
        let peer_addr = 0x0000_7f00_1000_0000u64;
        let table_addr = 0x0000_7f00_2000_0000u64;
        let reloc_table_addr = 0x0000_7f00_3000_0000u64;
        let local_addr = 0x0000_7f00_4000_0000u64;

        let mut allocations = HashMap::new();
        allocations.insert("peer_slab".into(), storage(peer_addr, 4096, Memory::Peer));
        allocations.insert("rank_data".into(), storage(table_addr, 4096, Memory::Device));
        allocations.insert(
            "reloc_table".into(),
            storage(reloc_table_addr, 4096, Memory::Device),
        );
        allocations.insert("local_buf".into(), storage(local_addr, 4096, Memory::Device));

        let core = minimal_core(
            vec![
                alloc_desc("peer_slab", peer_addr, 4096, Memory::Peer, vec![]),
                alloc_desc("rank_data", table_addr, 4096, Memory::Device, vec![]),
                alloc_desc(
                    "reloc_table",
                    reloc_table_addr,
                    4096,
                    Memory::Device,
                    vec![Relocation {
                        offset: 0,
                        target: Reference {
                            allocation: "peer_slab".into(),
                            offset: 64,
                        },
                        kind: RelocationKind::Pointer,
                    }],
                ),
                alloc_desc("local_buf", local_addr, 4096, Memory::Device, vec![]),
            ],
            vec![
                Function {
                    id: 0,
                    module: "mod0".into(),
                    symbol: "k0".into(),
                    parameter_sizes: vec![],
                    attributes: vec![],
                },
                Function {
                    id: 1,
                    module: "peer_mod".into(),
                    symbol: "k1".into(),
                    parameter_sizes: vec![],
                    attributes: vec![],
                },
            ],
        );

        let peer_intervals = peer_address_intervals(&allocations);
        let mut table_bytes = vec![0u8; 32];
        table_bytes[8..16].copy_from_slice(&(peer_addr + 128).to_le_bytes());
        assert!(contains_interval_address(&table_bytes, &peer_intervals, Some(0)));
        assert!(!contains_interval_address(&[0u8; 32], &peer_intervals, Some(0)));

        let payload_peer_tables: HashSet<String> = ["rank_data".to_string()].into_iter().collect();
        let (peer_refs, peer_ref_intervals) =
            collect_peer_referencing_allocations(&core, &allocations, &payload_peer_tables);
        assert!(peer_refs.contains("peer_slab"));
        assert!(peer_refs.contains("rank_data"));
        assert!(peer_refs.contains("reloc_table"));
        assert!(!peer_refs.contains("local_buf"));

        let function_modules: HashMap<usize, &str> =
            core.functions.iter().map(|f| (f.id, f.module.as_str())).collect();
        let peer_modules: HashSet<String> = ["peer_mod".to_string()].into_iter().collect();

        // 1. Copy Engine Node::Copy with Memory::Peer sets BOTH flags.
        let peer_copy = Node::Copy {
            source: Reference {
                allocation: "local_buf".into(),
                offset: 0,
            },
            destination: Reference {
                allocation: "peer_slab".into(),
                offset: 0,
            },
            nbytes: 64,
        };
        assert_eq!(
            node_peer_usage(
                &peer_copy,
                &function_modules,
                &allocations,
                &peer_refs,
                &peer_ref_intervals,
                &peer_modules,
            ),
            (true, true)
        );

        // 2. Local Node::Copy sets neither flag.
        let local_copy = Node::Copy {
            source: Reference {
                allocation: "local_buf".into(),
                offset: 0,
            },
            destination: Reference {
                allocation: "local_buf".into(),
                offset: 128,
            },
            nbytes: 64,
        };
        assert_eq!(
            node_peer_usage(
                &local_copy,
                &function_modules,
                &allocations,
                &peer_refs,
                &peer_ref_intervals,
                &peer_modules,
            ),
            (false, false)
        );

        // 3. Kernel passing raw fixed Memory::Peer address (e.g., PCIeTwoShotBF16) sets peer_access only.
        let kernel_inline_peer = Node::Kernel {
            function: 0,
            grid: [1, 1, 1],
            block: [32, 1, 1],
            shared: 0,
            arguments: vec![Blob {
                data: (peer_addr + 256).to_le_bytes().to_vec(),
                relocations: vec![],
            }],
            attributes: vec![],
            cooperative_grid_policy: CooperativeGridPolicy::Unspecified,
        };
        assert_eq!(
            node_peer_usage(
                &kernel_inline_peer,
                &function_modules,
                &allocations,
                &peer_refs,
                &peer_ref_intervals,
                &peer_modules,
            ),
            (false, true)
        );

        // 4. Kernel passing raw address into payload-scanned rank_data table (e.g., PCIeOneshotAllReducePool).
        let kernel_rank_data = Node::Kernel {
            function: 0,
            grid: [1, 1, 1],
            block: [32, 1, 1],
            shared: 0,
            arguments: vec![Blob {
                data: (table_addr + 128).to_le_bytes().to_vec(),
                relocations: vec![],
            }],
            attributes: vec![],
            cooperative_grid_policy: CooperativeGridPolicy::Unspecified,
        };
        assert_eq!(
            node_peer_usage(
                &kernel_rank_data,
                &function_modules,
                &allocations,
                &peer_refs,
                &peer_ref_intervals,
                &peer_modules,
            ),
            (false, true)
        );

        // 5. Kernel with relocation into reloc_table or peer_slab via attribute.
        let kernel_attr_reloc = Node::Kernel {
            function: 0,
            grid: [1, 1, 1],
            block: [32, 1, 1],
            shared: 0,
            arguments: vec![Blob {
                data: local_addr.to_le_bytes().to_vec(),
                relocations: vec![],
            }],
            attributes: vec![Attribute {
                id: 1,
                value: Blob {
                    data: vec![0u8; 64],
                    relocations: vec![Relocation {
                        offset: 0,
                        target: Reference {
                            allocation: "reloc_table".into(),
                            offset: 0,
                        },
                        kind: RelocationKind::Pointer,
                    }],
                },
            }],
            cooperative_grid_policy: CooperativeGridPolicy::Unspecified,
        };
        assert_eq!(
            node_peer_usage(
                &kernel_attr_reloc,
                &function_modules,
                &allocations,
                &peer_refs,
                &peer_ref_intervals,
                &peer_modules,
            ),
            (false, true)
        );

        // 6. Kernel in a module whose global references Memory::Peer.
        let kernel_peer_module = Node::Kernel {
            function: 1,
            grid: [1, 1, 1],
            block: [32, 1, 1],
            shared: 0,
            arguments: vec![Blob {
                data: local_addr.to_le_bytes().to_vec(),
                relocations: vec![],
            }],
            attributes: vec![],
            cooperative_grid_policy: CooperativeGridPolicy::Unspecified,
        };
        assert_eq!(
            node_peer_usage(
                &kernel_peer_module,
                &function_modules,
                &allocations,
                &peer_refs,
                &peer_ref_intervals,
                &peer_modules,
            ),
            (false, true)
        );

        // 7. Purely local kernel sets neither flag.
        let local_kernel = Node::Kernel {
            function: 0,
            grid: [1, 1, 1],
            block: [32, 1, 1],
            shared: 0,
            arguments: vec![Blob {
                data: local_addr.to_le_bytes().to_vec(),
                relocations: vec![],
            }],
            attributes: vec![],
            cooperative_grid_policy: CooperativeGridPolicy::Unspecified,
        };
        assert_eq!(
            node_peer_usage(
                &local_kernel,
                &function_modules,
                &allocations,
                &peer_refs,
                &peer_ref_intervals,
                &peer_modules,
            ),
            (false, false)
        );
    }

    #[test]
    fn stop_rank_workers_evaluates_both_stops_without_short_circuiting() {
        let mut transfers_stopped = false;
        let ok = stop_rank_workers(
            || Err(invalid("persistent worker drain failed")),
            || {
                transfers_stopped = true;
                Ok(())
            },
        );
        assert!(!ok);
        assert!(
            transfers_stopped,
            "stop_async_transfers must run even when stop_persistent_worker fails"
        );

        let mut worker_stopped = false;
        let ok = stop_rank_workers(
            || {
                worker_stopped = true;
                Ok(())
            },
            || Err(invalid("async transfer drain failed")),
        );
        assert!(!ok);
        assert!(worker_stopped);

        assert!(stop_rank_workers(|| Ok(()), || Ok(())));
    }
}

struct GateCloseGuard<'a>(Option<&'a payload::RegistrationGate>);

impl Drop for GateCloseGuard<'_> {
    fn drop(&mut self) {
        if let Some(gate) = self.0 {
            gate.close();
        }
    }
}

#[derive(Default)]
pub(super) struct PendingHostRegistration {
    #[cfg(unix)]
    chunks: Vec<(u64, usize, u32)>,
}

impl PendingHostRegistration {
    pub(super) fn is_empty(&self) -> bool {
        #[cfg(unix)]
        {
            self.chunks.is_empty()
        }
        #[cfg(not(unix))]
        {
            true
        }
    }

    pub(super) fn chunk_ends(&self) -> Vec<u64> {
        #[cfg(unix)]
        {
            self.chunks
                .iter()
                .map(|&(addr, bytes, _)| addr.saturating_add(bytes as u64))
                .collect()
        }
        #[cfg(not(unix))]
        {
            Vec::new()
        }
    }
}

#[cfg(any(unix, test))]
#[derive(Default)]
struct MappedHostAllocation {
    mappings: Vec<(u64, usize)>,
    storages: Vec<(String, Storage)>,
}

#[cfg(unix)]
struct MappedHostGuard {
    outcome: MappedHostAllocation,
}

#[cfg(unix)]
impl MappedHostGuard {
    fn new() -> Self {
        Self {
            outcome: MappedHostAllocation::default(),
        }
    }

    fn into_inner(mut self) -> MappedHostAllocation {
        std::mem::take(&mut self.outcome)
    }
}

#[cfg(unix)]
impl Drop for MappedHostGuard {
    fn drop(&mut self) {
        for (addr, bytes) in self.outcome.mappings.drain(..).rev() {
            // SAFETY: Every entry was mapped in `prepare_mapped_host_vmas_with_spawner` and has
            // not been transferred to `NativeResources::host_mmap_spans`.
            unsafe {
                libc::munmap(addr as Handle, bytes);
            }
        }
    }
}

/// Map, hint THP, and parallel-pre-fault coalesced fixed `MappedHost` VMAs without touching any
/// CUDA context or driver locks, returning `512 MiB` registration chunks for subsequent GPU pinning.
#[cfg(unix)]
unsafe fn prepare_mapped_host_vmas(
    integrated: bool,
    peer_readers: &HashMap<u64, Vec<(usize, i32)>>,
    existing_allocations: &HashMap<String, Storage>,
    core: &Core,
    ranks: usize,
    cancel: &std::sync::atomic::AtomicBool,
) -> Result<(MappedHostAllocation, PendingHostRegistration)> {
    unsafe {
        prepare_mapped_host_vmas_with_spawner(
            integrated,
            peer_readers,
            existing_allocations,
            core,
            ranks,
            cancel,
            #[cfg(target_os = "linux")]
            crate::os::thp_prefault_is_nonblocking(),
            |scope, worker_idx, work| {
                std::thread::Builder::new()
                    .name(format!("flare-prefault-{worker_idx}"))
                    .spawn_scoped(scope, work)
                    .map(|_| ())
            },
        )
    }
}

#[cfg(unix)]
#[allow(clippy::too_many_arguments)]
unsafe fn prepare_mapped_host_vmas_with_spawner<F>(
    integrated: bool,
    peer_readers: &HashMap<u64, Vec<(usize, i32)>>,
    existing_allocations: &HashMap<String, Storage>,
    core: &Core,
    ranks: usize,
    cancel: &std::sync::atomic::AtomicBool,
    #[cfg(target_os = "linux")] prefault_enabled: bool,
    #[cfg_attr(not(target_os = "linux"), allow(unused_variables))]
    spawn_worker: F,
) -> Result<(MappedHostAllocation, PendingHostRegistration)>
where
    F: for<'scope, 'env> FnMut(
        &'scope std::thread::Scope<'scope, 'env>,
        usize,
        Box<dyn FnOnce() + Send + 'scope>,
    ) -> std::io::Result<()>,
{
    use std::sync::atomic::Ordering;

    let mut pending = PendingHostRegistration::default();
    // SAFETY: Any partial mappings are owned by `MappedHostGuard` and unmapped on error,
    // cancellation, or unwind until `guard.into_inner()` transfers them to the caller.
    unsafe {
        // Coalesce contiguous fixed MappedHost allocations into shared VMAs before pinning so
        // transparent huge pages can span layer boundaries without losing alignment edges.
        let mut spans: Vec<(u64, usize, u32)> = core
            .allocations
            .iter()
            .filter(|a| {
                a.sizing.is_none()
                    && matches!(a.memory, Memory::MappedHost)
                    && a.nbytes > 0
                    && !existing_allocations
                        .get(&a.name)
                        .is_some_and(|s| s.nbytes > 0)
            })
            .filter_map(|a| {
                let addr = a.address?;
                let flags = if peer_readers.contains_key(&addr) {
                    3
                } else {
                    2
                };
                Some((addr, a.nbytes, flags))
            })
            .collect();
        if spans.is_empty() {
            return Ok((MappedHostAllocation::default(), pending));
        }
        spans.sort_unstable_by_key(|&(addr, _, _)| addr);
        let mut merged: Vec<(u64, usize, u32)> = Vec::with_capacity(spans.len());
        for (addr, nbytes, flags) in spans {
            if let Some(last) = merged.last_mut()
                && last.2 == flags
                && last.0.checked_add(last.1 as u64) == Some(addr)
            {
                last.1 = last
                    .1
                    .checked_add(nbytes)
                    .ok_or_else(|| invalid("coalesced mapped host size overflow"))?;
            } else {
                merged.push((addr, nbytes, flags));
            }
        }
        let mut guard = MappedHostGuard::new();
        let mut mapped_spans: Vec<(u64, usize, u32)> = Vec::with_capacity(merged.len());
        for (span_addr, span_bytes, flags) in merged {
            if cancel.load(Ordering::Relaxed) {
                return Ok((
                    MappedHostAllocation::default(),
                    PendingHostRegistration::default(),
                ));
            }
            let mapped = libc::mmap(
                span_addr as Handle,
                span_bytes,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
                -1,
                0,
            );
            if mapped != span_addr as Handle {
                let error = std::io::Error::last_os_error();
                return Err(invalid(format!(
                    "host address collision at {span_addr:#x}: {error}"
                )));
            }
            guard.outcome.mappings.push((span_addr, span_bytes));
            #[cfg(target_os = "linux")]
            {
                // Advise transparent huge pages only when Linux THP defrag is non-blocking
                // (`defer` or `never`), matching `eos::map_host` to avoid synchronous direct
                // compaction stalls on fragmented host memory.
                crate::os::advise_hugepage_if_nonblocking(mapped as usize, span_bytes, false);
            }
            mapped_spans.push((span_addr, span_bytes, flags));
        }
        #[cfg(target_os = "linux")]
        if prefault_enabled {
            // Pre-fault at 2 MiB stride in package allocation order across bounded CPU
            // threads before cuMemHostRegister_v2 pins the VMA: ordered FIFO slices preserve
            // scarce 512 MiB PMDs for the exporter's hot layout priority while parallelizing
            // zero-page faulting without holding any CUDA locks. Only run when Linux THP
            // faulting is non-blocking so fragmented `defrag=madvise`/`always` hosts never
            // stall in synchronous direct reclaim or compaction.
            let slices = prefault_slices(
                core.allocations
                    .iter()
                    .filter(|a| {
                        a.sizing.is_none()
                            && matches!(a.memory, Memory::MappedHost)
                            && a.nbytes > 0
                            && !existing_allocations
                                .get(&a.name)
                                .is_some_and(|s| s.nbytes > 0)
                    })
                    .filter_map(|a| a.address.map(|addr| (addr as usize, a.nbytes))),
            );
            let cpus = std::thread::available_parallelism().map_or(4, usize::from);
            let workers = (cpus / ranks.max(1)).clamp(1, 8).min(slices.len().max(1));
            prefault_mapped_slices(&slices, workers, cancel, spawn_worker)?;
            if cancel.load(Ordering::Relaxed) {
                return Ok((
                    MappedHostAllocation::default(),
                    PendingHostRegistration::default(),
                ));
            }
        }
        for &(span_addr, span_bytes, flags) in &mapped_spans {
            // Registration does not pin host memory for an integrated GPU, and a
            // swapped-out page turns each GPU access during replay into a fault.
            if integrated && libc::mlock(span_addr as Handle, span_bytes) != 0 {
                let error = std::io::Error::last_os_error();
                return Err(invalid(format!(
                    "cannot lock {span_bytes} bytes of mapped host storage: {error}; raise RLIMIT_MEMLOCK"
                )));
            }
            for (chunk_addr, chunk_bytes) in registration_chunks(span_addr, span_bytes) {
                pending.chunks.push((chunk_addr, chunk_bytes, flags));
            }
        }
        for allocation in &core.allocations {
            if allocation.sizing.is_some()
                || !matches!(allocation.memory, Memory::MappedHost)
                || existing_allocations
                    .get(&allocation.name)
                    .is_some_and(|s| s.nbytes > 0)
            {
                continue;
            }
            let Some(address) = allocation.address else {
                continue;
            };
            if allocation.nbytes > 0
                && allocation
                    .stored_bytes()
                    .saturating_add(core.strided_destination_bytes(&allocation.name))
                    < allocation.nbytes
            {
                std::ptr::write_bytes(address as *mut u8, 0, allocation.nbytes);
            }
            guard.outcome.storages.push((
                allocation.name.clone(),
                Storage {
                    base: 0,
                    address,
                    nbytes: allocation.nbytes,
                    memory: allocation.memory,
                    fixed: true,
                    mappings: Vec::new(),
                },
            ));
        }
        let outcome = guard.into_inner();
        Ok((outcome, pending))
    }
}

#[cfg(any(target_os = "linux", test))]
unsafe fn prefault_mapped_slices<F>(
    slices: &[(usize, usize)],
    workers: usize,
    cancel: &std::sync::atomic::AtomicBool,
    mut spawn_worker: F,
) -> Result<()>
where
    F: for<'scope, 'env> FnMut(
        &'scope std::thread::Scope<'scope, 'env>,
        usize,
        Box<dyn FnOnce() + Send + 'scope>,
    ) -> std::io::Result<()>,
{
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    let fault_slice = |start: usize, end: usize| {
        let mut cur = start;
        while cur < end {
            // SAFETY: Caller guarantees `start..end` is live writable anonymous memory
            // for the duration of `prefault_mapped_slices`.
            unsafe {
                std::ptr::write_volatile(cur as *mut u8, 0);
            }
            cur = match cur.checked_add(PREFAULT_STRIDE) {
                Some(next) => next,
                None => break,
            };
        }
    };
    if workers <= 1 {
        for &(start, end) in slices {
            if cancel.load(Ordering::Relaxed) {
                break;
            }
            fault_slice(start, end);
        }
        return Ok(());
    }
    let cursor = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let mut spawn_err: Option<std::io::Error> = None;
        for worker_idx in 0..workers {
            let cursor = &cursor;
            let stop = &stop;
            let work: Box<dyn FnOnce() + Send + '_> = Box::new(move || loop {
                if cancel.load(Ordering::Relaxed) || stop.load(Ordering::Relaxed) {
                    break;
                }
                let idx = cursor.fetch_add(1, Ordering::Relaxed);
                let Some(&(start, end)) = slices.get(idx) else {
                    break;
                };
                fault_slice(start, end);
            });
            if let Err(error) = spawn_worker(scope, worker_idx, work) {
                stop.store(true, Ordering::Relaxed);
                spawn_err = Some(error);
                break;
            }
        }
        // `thread::scope` joins every already-spawned worker before returning so the caller's
        // VMA cleanup guard can safely `munmap` if spawning failed.
        match spawn_err {
            Some(error) => Err(invalid(format!(
                "spawn mapped host pre-fault worker: {error}"
            ))),
            None => Ok(()),
        }
    })
}

#[cfg(any(target_os = "linux", test))]
const PREFAULT_STRIDE: usize = 2 * 1024 * 1024;
#[cfg(any(target_os = "linux", test))]
const PREFAULT_SLICE: usize = 32 * 1024 * 1024;
#[cfg(any(unix, test))]
const REGISTER_CHUNK_BYTES: usize = 512 * 1024 * 1024;

#[cfg(any(target_os = "linux", test))]
fn prefault_slices(allocations: impl Iterator<Item = (usize, usize)>) -> Vec<(usize, usize)> {
    let mut slices = Vec::new();
    for (start_addr, nbytes) in allocations {
        let Some(end_addr) = start_addr.checked_add(nbytes) else {
            continue;
        };
        let Some(mut cur) = start_addr
            .checked_add(PREFAULT_STRIDE - 1)
            .map(|v| v & !(PREFAULT_STRIDE - 1))
        else {
            continue;
        };
        while cur < end_addr {
            let slice_end = cur.saturating_add(PREFAULT_SLICE).min(end_addr);
            slices.push((cur, slice_end));
            cur = slice_end;
        }
    }
    slices
}

#[cfg(any(unix, test))]
fn registration_chunks(span_addr: u64, span_bytes: usize) -> Vec<(u64, usize)> {
    let mut chunks = Vec::new();
    let Some(span_end) = span_addr.checked_add(span_bytes as u64) else {
        return chunks;
    };
    let align = REGISTER_CHUNK_BYTES as u64;
    let mut cur = span_addr;
    while cur < span_end {
        let next_aligned = (cur.saturating_add(align)) & !(align - 1);
        let next = if next_aligned > cur {
            next_aligned.min(span_end)
        } else {
            span_end
        };
        chunks.push((cur, (next - cur) as usize));
        cur = next;
    }
    chunks
}

#[cfg(test)]
mod startup_overlap_tests {
    use super::*;

    #[test]
    fn registration_chunks_align_to_512mib_boundaries_without_splitting_pmds() {
        let align = REGISTER_CHUNK_BYTES as u64;
        let start = 4 * align + (128 << 20);
        let len = 1280 << 20;
        let chunks = registration_chunks(start, len);
        assert_eq!(
            chunks,
            vec![
                (start, 384 << 20),
                (5 * align, 512 << 20),
                (6 * align, 384 << 20),
            ]
        );
        assert_eq!(
            registration_chunks(2 * align, 2 * REGISTER_CHUNK_BYTES),
            vec![
                (2 * align, REGISTER_CHUNK_BYTES),
                (3 * align, REGISTER_CHUNK_BYTES),
            ]
        );
        assert_eq!(
            registration_chunks(0x1000_0000, 64 << 20),
            vec![(0x1000_0000, 64 << 20)]
        );
    }

    #[test]
    fn prefault_slices_preserve_allocation_order_and_2mib_alignment() {
        let a = 0x2000_0000 + (1 << 20);
        let b = 0x4000_0000;
        let slices = prefault_slices([(a, 70 << 20), (b, 16 << 20)].into_iter());
        assert_eq!(slices[0], (0x2020_0000, 0x2220_0000));
        assert_eq!(slices[1], (0x2220_0000, 0x2420_0000));
        assert_eq!(slices[2], (0x2420_0000, a + (70 << 20)));
        assert_eq!(slices[3], (b, b + (16 << 20)));
        assert_eq!(slices.len(), 4);
    }

    #[test]
    fn gate_close_guard_closes_registration_gate_on_error_and_unwind() {
        let gate = payload::RegistrationGate::new(vec![0x2000_0000]);
        let err_run = (|| -> Result<()> {
            let _guard = GateCloseGuard(Some(&gate));
            Err(invalid("simulated registration failure"))
        })();
        assert!(err_run.is_err());
        let cancel = std::sync::atomic::AtomicBool::new(false);
        assert!(
            !gate.wait_for(0, &cancel),
            "gate must be closed after early error return"
        );

        let gate_unwind = payload::RegistrationGate::new(vec![0x2000_0000]);
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = GateCloseGuard(Some(&gate_unwind));
            panic!("simulated unwind");
        }));
        assert!(panicked.is_err());
        assert!(
            !gate_unwind.wait_for(0, &cancel),
            "gate must be closed even on unwind"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn prefault_worker_spawn_failure_releases_fixed_vmas_for_retry() {
        use super::format::{Allocation, Context, Graph};

        // Reserve a free 2 MiB-aligned virtual address range spanning 2 slices (> PREFAULT_SLICE)
        // so `prepare_mapped_host_vmas_with_spawner` spawns >= 2 pre-fault workers, then release
        // it so the address is unoccupied for `MAP_FIXED_NOREPLACE`.
        let span_bytes = 2 * PREFAULT_SLICE; // 64 MiB -> 2 pre-fault slices
        let probe = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                span_bytes + PREFAULT_STRIDE,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(probe, libc::MAP_FAILED);
        let aligned_addr = ((probe as usize) + PREFAULT_STRIDE - 1) & !(PREFAULT_STRIDE - 1);
        unsafe {
            libc::munmap(probe, span_bytes + PREFAULT_STRIDE);
        }

        let core = Core {
            resources: HashMap::new(),
            events: vec![],
            architecture: [12, 0],
            allocations: vec![Allocation {
                name: "host_fixed".into(),
                nbytes: span_bytes,
                alignment: 4096,
                file: None,
                data_spans: vec![],
                sources: vec![],
                relocations: vec![],
                address: Some(aligned_addr as u64),
                memory: Memory::MappedHost,
                sizing: None,
            }],
            strided_initializers: vec![],
            modules: vec![],
            functions: vec![],
            graphs: vec![Graph {
                name: "dummy".into(),
                flags: 0,
                resource: "dummy".into(),
                node_count: 1,
                edge_count: 0,
                functions: vec![],
                min_compute_sms: 0,
                max_cluster_size: 0,
            }],
            reservations: vec![],
            execution: None,
            context: Context::default(),
            external_extents: vec![],
        };
        let peer_readers = HashMap::new();
        let existing = HashMap::new();
        let cancel = std::sync::atomic::AtomicBool::new(false);

        let err = unsafe {
            prepare_mapped_host_vmas_with_spawner(
                false,
                &peer_readers,
                &existing,
                &core,
                1,
                &cancel,
                true,
                |scope, idx, work| {
                    if idx == 1 {
                        return Err(std::io::Error::from_raw_os_error(libc::EAGAIN));
                    }
                    std::thread::Builder::new()
                        .spawn_scoped(scope, work)
                        .map(|_| ())
                },
            )
        }
        .err()
        .expect("worker spawn failure must return an error");
        assert!(
            err.to_string().contains("spawn mapped host pre-fault worker"),
            "unexpected error: {err}"
        );

        // Retry acquiring the exact same fixed address through the production VMA preparer must
        // succeed without EEXIST, proving the failed run unmapped its VMA.
        let (mapped, pending) = unsafe {
            prepare_mapped_host_vmas_with_spawner(
                false,
                &peer_readers,
                &existing,
                &core,
                1,
                &cancel,
                true,
                |scope, idx, work| {
                    std::thread::Builder::new()
                        .name(format!("flare-prefault-retry-{idx}"))
                        .spawn_scoped(scope, work)
                        .map(|_| ())
                },
            )
        }
        .expect("fixed VMA must be released after pre-fault worker spawn failure");
        assert_eq!(mapped.mappings, vec![(aligned_addr as u64, span_bytes)]);
        assert!(!pending.chunks.is_empty());
        // Release the retry mapping via the same owning guard.
        drop(MappedHostGuard { outcome: mapped });
    }
}
