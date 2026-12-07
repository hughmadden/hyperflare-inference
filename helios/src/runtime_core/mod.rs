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
mod deployment_select;
pub use deployment_select::{
    CapabilitySelection, DeploymentCapabilities, DevicePoolBounds, RankMemoryProfile,
    SelectedDeployment,
};
mod device_memory;
pub use device_memory::DeviceCapability;
pub mod driver;
mod elastic;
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
pub use memory::MemorySnapshot;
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
mod serving;
#[cfg(test)]
mod shared_memory_tests;
pub use archive::{
    CoreFile, LegacyHeader, LegacyLayout, MAX_LEGACY_HEADER, MAX_LEGACY_INDEX, MAX_LEGACY_PAYLOAD,
    core_companions, is_snapshot_blob_name, read_legacy_header, validate_companion_filename,
};
pub use limits::{KvCacheLimit, MemoryLimit, PoolMemoryLimit};
pub use model::{
    CacheAgreement, ClusterRank, NativeModel, RankNeeds, RoceSpec, core_cluster, rank_needs,
    rank_ranges, reserve_bytes,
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
use format::{Blob, Core, Memory, Node, Reference, Relocation, RelocationKind, invalid};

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
    elastic_handles: Vec<elastic::ElasticPhysicalHandle>,
    elastic: Option<crate::execution::ElasticManifest>,
    host_mappings: Vec<(u64, usize)>,
    green_partition: Option<persistent_worker::GreenContextPartition>,
    persistent_worker: Option<Arc<persistent_worker::PersistentWorkerRuntime>>,
    async_transfers: Vec<Arc<crate::async_transfer::AsyncTransferRuntime>>,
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
    /// Cooperative kernels must tolerate fewer worker CTAs in the largest grid dimension.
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
        let mut owner = unsafe { Self::initialize(&core, ordinal)? };
        unsafe {
            owner.reserve(&core)?;
            owner.allocate(&core, &phase)?;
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
                elastic_handles: Vec::new(),
                elastic: None,
                host_mappings: Vec::new(),
                green_partition: None,
                persistent_worker: None,
                async_transfers: Vec::new(),
            };
            if !primary_context {
                let configured = (|| -> Result<()> {
                    for [limit, value] in &core.context.limits {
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

    unsafe fn allocate(&mut self, core: &Core, phase: &Phase) -> Result<()> {
        unsafe { self.allocate_with_elastic(core, phase, None) }
    }

    unsafe fn allocate_with_elastic(
        &mut self,
        core: &Core,
        phase: &Phase,
        elastic: Option<(
            &crate::model::contract::ElasticExpertCacheContract,
            &[crate::model::contract::ElasticExpertBandContract],
        )>,
    ) -> Result<()> {
        if self.host_vmm && self.host_mappings.is_empty() {
            unsafe { self.allocate_host(core)? };
        }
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
                if self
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
                if let Some((spec, bands)) = elastic
                    && allocation.address.is_some()
                    && matches!(allocation.memory, Memory::Device)
                    && let Some((layer, kind)) =
                        elastic::parse_elastic_allocation_name(&allocation.name)
                {
                    let address = allocation.address.unwrap();
                    self.allocate_elastic_allocation(allocation, layer, kind, spec, bands)?;
                    self.grant_storage_access(&allocation.name)?;
                    if allocation.stored_bytes().saturating_add(
                        core.strided_destination_bytes(&allocation.name),
                    ) < allocation.nbytes
                    {
                        driver.check(
                            "cuMemsetD8_v2",
                            (driver.zero)(address, 0, allocation.nbytes),
                        )?;
                    }
                    phase.advance(allocation.nbytes as u64);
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
                        Memory::MappedHost => {
                            #[cfg(unix)]
                            if !self.host_vmm {
                                #[cfg(target_os = "linux")]
                                let (mapped, used_hugetlb) = {
                                    const HUGE_2M: usize = 2 << 20;
                                    const MAP_HUGE_2MB: libc::c_int = 21 << 26;
                                    let want_hugetlb = std::env::var("FLARE_MAPPED_HOST_HUGETLB")
                                        .map(|v| v != "0")
                                        .unwrap_or(true);
                                    let aligned_2m = (address as usize) % HUGE_2M == 0
                                        && allocation.nbytes >= HUGE_2M
                                        && allocation.nbytes % HUGE_2M == 0;
                                    let mut ptr = libc::MAP_FAILED;
                                    let mut hugetlb = false;
                                    if want_hugetlb && aligned_2m {
                                        ptr = libc::mmap(
                                            address as Handle,
                                            allocation.nbytes,
                                            libc::PROT_READ | libc::PROT_WRITE,
                                            libc::MAP_PRIVATE
                                                | libc::MAP_ANONYMOUS
                                                | libc::MAP_FIXED_NOREPLACE
                                                | libc::MAP_HUGETLB
                                                | MAP_HUGE_2MB,
                                            -1,
                                            0,
                                        );
                                        if ptr == address as Handle {
                                            hugetlb = true;
                                        }
                                    }
                                    if !hugetlb {
                                        ptr = libc::mmap(
                                            address as Handle,
                                            allocation.nbytes,
                                            libc::PROT_READ | libc::PROT_WRITE,
                                            libc::MAP_PRIVATE
                                                | libc::MAP_ANONYMOUS
                                                | libc::MAP_FIXED_NOREPLACE,
                                            -1,
                                            0,
                                        );
                                    }
                                    (ptr, hugetlb)
                                };
                                #[cfg(not(target_os = "linux"))]
                                let (mapped, used_hugetlb) = (
                                    libc::mmap(
                                        address as Handle,
                                        allocation.nbytes,
                                        libc::PROT_READ | libc::PROT_WRITE,
                                        libc::MAP_PRIVATE
                                            | libc::MAP_ANONYMOUS
                                            | libc::MAP_FIXED_NOREPLACE,
                                        -1,
                                        0,
                                    ),
                                    false,
                                );
                                if mapped != address as Handle {
                                    return Err(invalid(format!(
                                        "host address collision at {address:#x}: {}",
                                        std::io::Error::last_os_error()
                                    )));
                                }
                                #[cfg(target_os = "linux")]
                                let _pin = {
                                    let want_thp = std::env::var("FLARE_MAPPED_HOST_THP")
                                        .map(|v| v == "1")
                                        .unwrap_or(false);
                                    if !used_hugetlb
                                        && want_thp
                                        && allocation.nbytes >= (2 << 20)
                                    {
                                        let _ = libc::madvise(
                                            mapped,
                                            allocation.nbytes,
                                            libc::MADV_HUGEPAGE,
                                        );
                                    }
                                    let numa = crate::numa::device_numa_node(self.device);
                                    crate::numa::bind_memory_preferred(
                                        mapped as usize,
                                        allocation.nbytes,
                                        numa,
                                    );
                                    crate::numa::pin_scope(numa, "flare-mapped-host-pin")
                                };
                                let _ = used_hugetlb;
                                // Registration does not pin host memory for an integrated GPU, and a
                                // swapped-out page turns each GPU access during replay into a fault.
                                if self.integrated && libc::mlock(mapped, allocation.nbytes) != 0 {
                                    let error = std::io::Error::last_os_error();
                                    libc::munmap(mapped, allocation.nbytes);
                                    return Err(invalid(format!(
                                        "cannot lock {} bytes of mapped host storage: {error}; raise RLIMIT_MEMLOCK",
                                        allocation.nbytes
                                    )));
                                }
                                let status = (driver.host_register)(mapped, allocation.nbytes, 2);
                                if status != 0 {
                                    libc::munmap(mapped, allocation.nbytes);
                                }
                                driver.check("cuMemHostRegister_v2", status)?;
                            }
                        }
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
                if allocation.address.is_some() {
                    match allocation.memory {
                        Memory::Device => {
                            self.grant_storage_access(&allocation.name)?;
                        }
                        Memory::MappedHost => {
                            #[cfg(unix)]
                            if !self.host_vmm {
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
                        Memory::Peer => {}
                    }
                }
                if allocation.stored_bytes().saturating_add(core.strided_destination_bytes(&allocation.name))
                    < allocation.nbytes
                {
                    match allocation.memory {
                        Memory::MappedHost => {
                            std::ptr::write_bytes(address as *mut u8, 0, allocation.nbytes)
                        }
                        Memory::Device => driver.check(
                            "cuMemsetD8_v2",
                            (driver.zero)(address, 0, allocation.nbytes),
                        )?,
                        Memory::Peer => {}
                    }
                }
                phase.advance(allocation.nbytes as u64);
            }
            driver.check("cuCtxSynchronize", (driver.context_sync)())?;
        }
        Ok(())
    }

    unsafe fn load_payload<F: payload::Files>(
        &mut self,
        files: &F,
        core: &Core,
        phase: &Phase,
        ranks: usize,
    ) -> Result<()> {
        let driver = self.driver.clone();
        let peer_intervals = peer_address_intervals(&self.allocations);
        unsafe {
            driver.check("cuCtxSetCurrent", (driver.context_set)(self.context))?;
            let peer_tables = payload::load(self, files, core, phase, ranks, &peer_intervals)?;
            self.peer_table_allocations.extend(peer_tables);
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

    unsafe fn prepare_kernels<F: payload::Files>(
        &mut self,
        files: &F,
        core: &Core,
        phase: &Phase,
        skip_module: Option<&str>,
        reserve_codec_partition: bool,
    ) -> Result<()> {
        let driver = self.driver.clone();
        unsafe {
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
            if self.primary_context {
                apply_context_settings(&driver, self.context, &core.context)?;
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
                        apply_context_settings(&driver, worker_context, &core.context)?;
                    }
                    apply_context_settings(&driver, compute_context, &core.context)?;
                    if !codec_context.is_null() {
                        apply_context_settings(&driver, codec_context, &core.context)?;
                    }
                }
            }
            driver.check("cuCtxSetCurrent", (driver.context_set)(self.context))?;
            let (peer_refs, peer_ref_intervals) = collect_peer_referencing_allocations(
                core,
                &self.allocations,
                &self.peer_table_allocations,
            );
            let mut modules = HashMap::new();
            for module in &core.modules {
                if skip_module == Some(module.name.as_str()) {
                    phase.advance(1);
                    continue;
                }
                let image = files.read(core, &module.file)?;
                if !image.starts_with(b"\x7fELF") {
                    return Err(invalid("module image is not a compiled cubin"));
                }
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
                if let Some(avail_sms) = partition_sms {
                    if graph.min_compute_sms > avail_sms {
                        return Err(invalid(format!(
                            "graph {} requires at least {} compute SMs, but partition has {avail_sms} SMs{codec_hint}",
                            graph.name, graph.min_compute_sms
                        )));
                    }
                    if graph.max_cluster_size > avail_sms {
                        return Err(invalid(format!(
                            "graph {} declares cluster size {}, exceeding partition SM count {avail_sms}{codec_hint}",
                            graph.name, graph.max_cluster_size
                        )));
                    }
                }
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
                                let symbol = core
                                    .functions
                                    .iter()
                                    .find(|entry| entry.id == *function)
                                    .map(|entry| entry.symbol.as_str())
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
                                        if let Some(avail_sms) = partition_sms
                                            && cluster_size > avail_sms
                                        {
                                            return Err(invalid(format!(
                                                "graph {} kernel cluster size {cluster_size} exceeds partition SM count {avail_sms}{codec_hint}",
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
                                if attribute.id == 2
                                    && value[0] as u32 != 0
                                    && (status == 720 || (status == 0 && partition_sms.is_some()))
                                {
                                    self.clamp_cooperative_launch(&mut params, partition_sms)?;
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

    unsafe fn clamp_cooperative_launch(
        &self,
        params: &mut KernelParams,
        partition_sms: Option<u32>,
    ) -> Result<()> {
        let threads = params
            .block
            .iter()
            .try_fold(1i32, |n, &dim| n.checked_mul(i32::try_from(dim).ok()?))
            .ok_or_else(|| invalid("cooperative kernel block size overflow"))?;
        let (mut blocks_per_sm, mut sms) = (0, 0);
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
            if let Some(partition_sms) = partition_sms {
                sms = i32::try_from(partition_sms)
                    .map_err(|_| invalid("partition SM count exceeds CUDA attribute range"))?;
            } else if let Some(partition) = self.green_partition.as_ref() {
                sms = partition.compute_sm_count as i32;
            } else {
                self.driver.check(
                    "cuDeviceGetAttribute",
                    (self.driver.device_attribute)(&mut sms, 16, self.device),
                )?;
            }
        }
        if blocks_per_sm <= 0 || sms <= 0 {
            return Err(invalid("cooperative kernel has no resident CTA capacity"));
        }
        let capacity = blocks_per_sm as u64 * sms as u64;
        params.grid = clamp_cooperative_grid(params.grid, capacity)?;
        Ok(())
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
                    (Memory::MappedHost, _) => {
                        #[cfg(unix)]
                        if !self.host_vmm {
                            (self.driver.host_unregister)(allocation.address as Handle);
                            libc::munmap(allocation.address as Handle, allocation.nbytes);
                        }
                    }
                    (Memory::Peer, _) => {}
                }
            }
            for handle in self.elastic_handles.drain(..) {
                (self.driver.physical_release)(handle.handle);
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
