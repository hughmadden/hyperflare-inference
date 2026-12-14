/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Single-H2D + topology-aware CUDA P2P broadcast for large pipeline Stage B boundaries.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::ffi::{CStr, c_char, c_int, c_void};
use std::sync::{Arc, OnceLock};

use crate::{Error, ExecutionError, Result};

use super::numa::{BoundaryBuffer, MappedSlab, parse_numa_node};
use super::transport::split_stripe_ranges;

#[allow(dead_code)]
pub(crate) const DEFAULT_P2P_MIN_BYTES: usize = 4 * 1024 * 1024;
const PIPELINED_P2P_SLICES: usize = 4;
const MIN_MULTI_SLICE_BYTES: usize = 16 * 1024;

const CU_STREAM_NON_BLOCKING: u32 = 0x1;
const CU_EVENT_DISABLE_TIMING: u32 = 0x2;
const CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID: i32 = 134;
const CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED: u32 = 704;

#[derive(Clone, Debug)]
pub(crate) struct RankDeviceLayout {
    pub rank: usize,
    pub context: usize,
    pub device: i32,
    pub numa_node: Option<usize>,
    pub buffers: HashMap<String, (u64, usize)>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct BroadcastEdge {
    pub parent: usize,
    pub child: usize,
    pub same_socket: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct BroadcastPlan {
    pub root: usize,
    pub edges: Vec<BroadcastEdge>,
}

fn append_binary_subtree(
    root: usize,
    children: &[usize],
    same_socket: bool,
    edges: &mut Vec<BroadcastEdge>,
) {
    if children.is_empty() {
        return;
    }
    let mut parents = VecDeque::new();
    let mut children_iter = children.iter().copied();
    parents.push_back(root);
    while let Some(parent) = parents.pop_front() {
        for _ in 0..2 {
            let Some(child) = children_iter.next() else {
                return;
            };
            edges.push(BroadcastEdge {
                parent,
                child,
                same_socket,
            });
            parents.push_back(child);
        }
    }
}

/// Build an asymmetric-link-safe broadcast tree:
/// 1. Pick H2D owner `root` on `preferred_numa` (typically NIC's NUMA node, e.g. rank 4 on `gpu19`).
/// 2. Emit at most ONE cross-socket bridge edge `(root -> hub)` per remote NUMA socket, using
///    lower ranks (`0`) which have full ~22 GB/s cross-socket bandwidth on both `gpu19` and `gpu20`.
/// 3. Fan out intra-socket with degree <= 2 binary trees (`4->5,6; 5->7` and `0->1,2; 1->3`),
///    completely avoiding asymmetric slow links (`5->1` on `gpu19`, `5->{0..2}/6->{0,1}/7->{1..3}` on `gpu20`).
pub(crate) fn build_broadcast_tree(
    numa_ids: &[Option<usize>],
    preferred_numa: Option<usize>,
) -> BroadcastPlan {
    let n = numa_ids.len();
    assert!(n >= 1);
    let root = preferred_numa
        .and_then(|target| numa_ids.iter().position(|n| *n == Some(target)))
        .unwrap_or(0);

    let root_numa = numa_ids[root];
    let has_split_numa = root_numa.is_some()
        && numa_ids
            .iter()
            .any(|node| *node != root_numa);

    let mut edges = Vec::with_capacity(n.saturating_sub(1));
    if !has_split_numa {
        let others: Vec<usize> = (0..n).filter(|&r| r != root).collect();
        append_binary_subtree(root, &others, true, &mut edges);
        return BroadcastPlan { root, edges };
    }

    let mut same_socket = Vec::new();
    let mut remote_sockets: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut unknown_socket = Vec::new();
    for (rank, &node) in numa_ids.iter().enumerate() {
        if rank == root {
            continue;
        }
        match node {
            Some(id) if Some(id) == root_numa => same_socket.push(rank),
            Some(id) => remote_sockets.entry(id).or_default().push(rank),
            None => unknown_socket.push(rank),
        }
    }

    // Bridge edges first, then balanced degree-2 fanout per socket in BFS order.
    let mut cross_hubs = Vec::with_capacity(remote_sockets.len());
    for (_socket_id, group) in remote_sockets {
        let hub = group[0];
        edges.push(BroadcastEdge {
            parent: root,
            child: hub,
            same_socket: false,
        });
        cross_hubs.push((hub, group[1..].to_vec()));
    }
    if !unknown_socket.is_empty() {
        same_socket.extend(unknown_socket);
    }
    append_binary_subtree(root, &same_socket, true, &mut edges);
    for (hub, rest) in cross_hubs {
        append_binary_subtree(hub, &rest, true, &mut edges);
    }
    debug_assert_eq!(edges.len(), n - 1);
    BroadcastPlan { root, edges }
}

pub(crate) enum HostRegHandle {
    Cuda(crate::cuda::HostRegistration),
    #[cfg(test)]
    Mock(testing::MockHostReg),
}

impl HostRegHandle {
    pub(crate) fn try_unregister(self) -> Result<()> {
        match self {
            Self::Cuda(reg) => reg.try_unregister(),
            #[cfg(test)]
            Self::Mock(mock) => mock.try_unregister(),
        }
    }
}

impl std::fmt::Debug for HostRegHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cuda(_) => f.write_str("HostRegHandle::Cuda(..)"),
            #[cfg(test)]
            Self::Mock(mock) => f.debug_tuple("Mock").field(mock).finish(),
        }
    }
}

// SAFETY: `HostRegistration` owns an immutable CUDA driver host registration; unregistering
// is safe once guarded by `MappedSlab`'s mutex/drop exclusivity.
unsafe impl Send for HostRegHandle {}
unsafe impl Sync for HostRegHandle {}

pub(crate) trait P2pOps: Send + Sync {
    fn ops_id(&self) -> u64;
    fn detect_numa(&self, device: i32, context: usize) -> Option<usize>;
    fn enable_peer_access(&self, src_ctx: usize, src_dev: i32, dst_ctx: usize, dst_dev: i32) -> Result<bool>;
    unsafe fn register_host(&self, context: usize, addr: usize, nbytes: usize) -> Result<HostRegHandle>;
    fn create_stream(&self, context: usize) -> Result<u64>;
    fn destroy_stream(&self, context: usize, stream: u64);
    fn create_event(&self, context: usize) -> Result<u64>;
    fn destroy_event(&self, context: usize, event: u64);
    unsafe fn memcpy_htod_async(
        &self,
        dst_ctx: usize,
        dst_dev_ptr: u64,
        host_ptr: *const u8,
        len: usize,
        stream: u64,
    ) -> Result<()>;
    unsafe fn memcpy_peer_async(
        &self,
        dst_ptr: u64,
        dst_ctx: usize,
        src_ptr: u64,
        src_ctx: usize,
        len: usize,
        src_stream: u64,
    ) -> Result<()>;
    fn event_record(&self, ctx: usize, event: u64, stream: u64) -> Result<()>;
    fn stream_wait_event(&self, stream_ctx: usize, stream: u64, event: u64) -> Result<()>;
    fn stream_synchronize(&self, ctx: usize, stream: u64) -> Result<()>;
}

type Handle = *mut c_void;
type CudaFn<T> = libloading::Symbol<'static, T>;

struct CudaP2pApi {
    ctx_get_current: CudaFn<unsafe extern "C" fn(*mut Handle) -> u32>,
    ctx_set_current: CudaFn<unsafe extern "C" fn(Handle) -> u32>,
    device_get_attribute: CudaFn<unsafe extern "C" fn(*mut c_int, c_int, c_int) -> u32>,
    device_get_pci_bus_id: Option<CudaFn<unsafe extern "C" fn(*mut c_char, c_int, c_int) -> u32>>,
    device_can_access_peer: CudaFn<unsafe extern "C" fn(*mut c_int, c_int, c_int) -> u32>,
    ctx_enable_peer_access: CudaFn<unsafe extern "C" fn(Handle, u32) -> u32>,
    stream_create: CudaFn<unsafe extern "C" fn(*mut Handle, u32) -> u32>,
    stream_destroy: CudaFn<unsafe extern "C" fn(Handle) -> u32>,
    stream_wait_event: CudaFn<unsafe extern "C" fn(Handle, Handle, u32) -> u32>,
    stream_synchronize: CudaFn<unsafe extern "C" fn(Handle) -> u32>,
    event_create: CudaFn<unsafe extern "C" fn(*mut Handle, u32) -> u32>,
    event_record: CudaFn<unsafe extern "C" fn(Handle, Handle) -> u32>,
    event_destroy: CudaFn<unsafe extern "C" fn(Handle) -> u32>,
    memcpy_htod_async: CudaFn<unsafe extern "C" fn(u64, *const c_void, usize, Handle) -> u32>,
    memcpy_peer_async: CudaFn<unsafe extern "C" fn(u64, Handle, u64, Handle, usize, Handle) -> u32>,
    get_error_string: Option<CudaFn<unsafe extern "C" fn(u32, *mut *const c_char) -> u32>>,
}

static CUDA_P2P_API: OnceLock<std::result::Result<CudaP2pApi, String>> = OnceLock::new();

fn cuda_err(what: &str, code: u32, api: Option<&CudaP2pApi>) -> Error {
    let mut detail = format!("code {code}");
    if let Some(fns) = api
        && let Some(get_str) = &fns.get_error_string
    {
        let mut p: *const c_char = std::ptr::null();
        if unsafe { get_str(code, &mut p) } == 0 && !p.is_null() {
            detail = unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned();
        }
    }
    Error::execution(ExecutionError::State, format!("P2P {what} failed: {detail}"))
}

fn load_cuda_p2p_api() -> std::result::Result<&'static CudaP2pApi, Error> {
    CUDA_P2P_API
        .get_or_init(|| {
            let lib = crate::os::cuda_library().map_err(|e| format!("cannot load libcuda: {e}"))?;
            macro_rules! sym {
                ($name:literal) => {
                    unsafe {
                        lib.get($name)
                            .map_err(|e| format!("missing CUDA symbol {:?}: {e}", $name))?
                    }
                };
            }
            Ok(CudaP2pApi {
                ctx_get_current: sym!(b"cuCtxGetCurrent\0"),
                ctx_set_current: sym!(b"cuCtxSetCurrent\0"),
                device_get_attribute: sym!(b"cuDeviceGetAttribute\0"),
                device_get_pci_bus_id: unsafe { lib.get(b"cuDeviceGetPCIBusId\0").ok() },
                device_can_access_peer: sym!(b"cuDeviceCanAccessPeer\0"),
                ctx_enable_peer_access: sym!(b"cuCtxEnablePeerAccess\0"),
                stream_create: sym!(b"cuStreamCreate\0"),
                stream_destroy: sym!(b"cuStreamDestroy_v2\0"),
                stream_wait_event: sym!(b"cuStreamWaitEvent\0"),
                stream_synchronize: sym!(b"cuStreamSynchronize\0"),
                event_create: sym!(b"cuEventCreate\0"),
                event_record: sym!(b"cuEventRecord\0"),
                event_destroy: sym!(b"cuEventDestroy_v2\0"),
                memcpy_htod_async: sym!(b"cuMemcpyHtoDAsync_v2\0"),
                memcpy_peer_async: sym!(b"cuMemcpyPeerAsync\0"),
                get_error_string: unsafe { lib.get(b"cuGetErrorString\0").ok() },
            })
        })
        .as_ref()
        .map_err(|msg| Error::execution(ExecutionError::State, msg.clone()))
}

trait CtxApi {
    fn get_current(&self, pctx: *mut Handle) -> u32;
    fn set_current(&self, ctx: Handle) -> u32;
    fn ctx_error(&self, what: &str, code: u32) -> Error;
}

impl CtxApi for CudaP2pApi {
    fn get_current(&self, pctx: *mut Handle) -> u32 {
        unsafe { (self.ctx_get_current)(pctx) }
    }

    fn set_current(&self, ctx: Handle) -> u32 {
        unsafe { (self.ctx_set_current)(ctx) }
    }

    fn ctx_error(&self, what: &str, code: u32) -> Error {
        cuda_err(what, code, Some(self))
    }
}

struct CtxGuard<'a, A: CtxApi> {
    api: &'a A,
    prev: Handle,
    active: Handle,
}

impl<'a, A: CtxApi> CtxGuard<'a, A> {
    fn push(api: &'a A, target_ctx: usize) -> Result<Self> {
        let mut prev: Handle = std::ptr::null_mut();
        let rc = api.get_current(&mut prev);
        if rc != 0 {
            return Err(api.ctx_error("cuCtxGetCurrent", rc));
        }
        let active = target_ctx as Handle;
        if prev != active {
            let rc = api.set_current(active);
            if rc != 0 {
                return Err(api.ctx_error("cuCtxSetCurrent", rc));
            }
        }
        Ok(Self { api, prev, active })
    }
}

impl<A: CtxApi> Drop for CtxGuard<'_, A> {
    fn drop(&mut self) {
        // Restore the prior context even if it was null (`cuCtxSetCurrent(NULL)` unbinds it).
        if self.prev != self.active {
            let _ = self.api.set_current(self.prev);
        }
    }
}

pub(crate) struct CudaP2pOps {
    api: &'static CudaP2pApi,
}

impl CudaP2pOps {
    pub(crate) fn try_load() -> Result<Self> {
        Ok(Self {
            api: load_cuda_p2p_api()?,
        })
    }
}

impl P2pOps for CudaP2pOps {
    fn ops_id(&self) -> u64 {
        0
    }

    fn detect_numa(&self, device: i32, _context: usize) -> Option<usize> {
        let mut node: c_int = -1;
        if unsafe { (self.api.device_get_attribute)(&mut node, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, device) } == 0
            && node >= 0
        {
            return Some(node as usize);
        }
        if let Some(get_pci) = &self.api.device_get_pci_bus_id {
            let mut buf = [0u8; 32];
            if unsafe { get_pci(buf.as_mut_ptr().cast(), buf.len() as c_int, device) } == 0
                && let Ok(bus) = CStr::from_bytes_until_nul(&buf).map(|s| s.to_string_lossy().to_ascii_lowercase())
            {
                let path = format!("/sys/bus/pci/devices/{bus}/numa_node");
                if let Ok(raw) = std::fs::read_to_string(path) {
                    return parse_numa_node(&raw);
                }
            }
        }
        None
    }

    fn enable_peer_access(&self, src_ctx: usize, src_dev: i32, dst_ctx: usize, dst_dev: i32) -> Result<bool> {
        let mut can: c_int = 0;
        let rc = unsafe { (self.api.device_can_access_peer)(&mut can, src_dev, dst_dev) };
        if rc != 0 || can == 0 {
            return Ok(false);
        }
        let _guard = CtxGuard::push(self.api, src_ctx)?;
        let rc = unsafe { (self.api.ctx_enable_peer_access)(dst_ctx as Handle, 0) };
        if rc == 0 || rc == CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED {
            Ok(true)
        } else {
            Ok(false)
        }
    }

    unsafe fn register_host(&self, context: usize, addr: usize, nbytes: usize) -> Result<HostRegHandle> {
        let _guard = CtxGuard::push(self.api, context)?;
        let reg = unsafe { crate::cuda::register_host(context, addr, nbytes)? };
        Ok(HostRegHandle::Cuda(reg))
    }

    fn create_stream(&self, context: usize) -> Result<u64> {
        let _guard = CtxGuard::push(self.api, context)?;
        let mut handle: Handle = std::ptr::null_mut();
        let rc = unsafe { (self.api.stream_create)(&mut handle, CU_STREAM_NON_BLOCKING) };
        if rc != 0 {
            return Err(cuda_err("cuStreamCreate", rc, Some(self.api)));
        }
        Ok(handle as usize as u64)
    }

    fn destroy_stream(&self, context: usize, stream: u64) {
        if stream != 0
            && let Ok(_g) = CtxGuard::push(self.api, context)
        {
            let _ = unsafe { (self.api.stream_destroy)(stream as usize as Handle) };
        }
    }

    fn create_event(&self, context: usize) -> Result<u64> {
        let _guard = CtxGuard::push(self.api, context)?;
        let mut handle: Handle = std::ptr::null_mut();
        let rc = unsafe { (self.api.event_create)(&mut handle, CU_EVENT_DISABLE_TIMING) };
        if rc != 0 {
            return Err(cuda_err("cuEventCreate", rc, Some(self.api)));
        }
        Ok(handle as usize as u64)
    }

    fn destroy_event(&self, context: usize, event: u64) {
        if event != 0
            && let Ok(_g) = CtxGuard::push(self.api, context)
        {
            let _ = unsafe { (self.api.event_destroy)(event as usize as Handle) };
        }
    }

    unsafe fn memcpy_htod_async(
        &self,
        dst_ctx: usize,
        dst_dev_ptr: u64,
        host_ptr: *const u8,
        len: usize,
        stream: u64,
    ) -> Result<()> {
        let _guard = CtxGuard::push(self.api, dst_ctx)?;
        let rc = unsafe {
            (self.api.memcpy_htod_async)(dst_dev_ptr, host_ptr.cast(), len, stream as usize as Handle)
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(cuda_err("cuMemcpyHtoDAsync_v2", rc, Some(self.api)))
        }
    }

    unsafe fn memcpy_peer_async(
        &self,
        dst_ptr: u64,
        dst_ctx: usize,
        src_ptr: u64,
        src_ctx: usize,
        len: usize,
        src_stream: u64,
    ) -> Result<()> {
        let _guard = CtxGuard::push(self.api, src_ctx)?;
        let rc = unsafe {
            (self.api.memcpy_peer_async)(
                dst_ptr,
                dst_ctx as Handle,
                src_ptr,
                src_ctx as Handle,
                len,
                src_stream as usize as Handle,
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(cuda_err("cuMemcpyPeerAsync", rc, Some(self.api)))
        }
    }

    fn event_record(&self, ctx: usize, event: u64, stream: u64) -> Result<()> {
        let _guard = CtxGuard::push(self.api, ctx)?;
        let rc = unsafe { (self.api.event_record)(event as usize as Handle, stream as usize as Handle) };
        if rc == 0 {
            Ok(())
        } else {
            Err(cuda_err("cuEventRecord", rc, Some(self.api)))
        }
    }

    fn stream_wait_event(&self, stream_ctx: usize, stream: u64, event: u64) -> Result<()> {
        let _guard = CtxGuard::push(self.api, stream_ctx)?;
        let rc = unsafe { (self.api.stream_wait_event)(stream as usize as Handle, event as usize as Handle, 0) };
        if rc == 0 {
            Ok(())
        } else {
            Err(cuda_err("cuStreamWaitEvent", rc, Some(self.api)))
        }
    }

    fn stream_synchronize(&self, ctx: usize, stream: u64) -> Result<()> {
        let _guard = CtxGuard::push(self.api, ctx)?;
        let rc = unsafe { (self.api.stream_synchronize)(stream as usize as Handle) };
        if rc == 0 {
            Ok(())
        } else {
            Err(cuda_err("cuStreamSynchronize", rc, Some(self.api)))
        }
    }
}

struct OwnedStream {
    ops: Arc<dyn P2pOps>,
    ctx: usize,
    handle: u64,
}

impl OwnedStream {
    fn create(ops: &Arc<dyn P2pOps>, ctx: usize) -> Result<Self> {
        Ok(Self {
            ops: Arc::clone(ops),
            ctx,
            handle: ops.create_stream(ctx)?,
        })
    }

    fn into_raw(mut self) -> u64 {
        let h = self.handle;
        self.handle = 0;
        h
    }
}

impl Drop for OwnedStream {
    fn drop(&mut self) {
        if self.handle != 0 {
            self.ops.destroy_stream(self.ctx, self.handle);
        }
    }
}

struct OwnedEvent {
    ops: Arc<dyn P2pOps>,
    ctx: usize,
    handle: u64,
}

impl OwnedEvent {
    fn create(ops: &Arc<dyn P2pOps>, ctx: usize) -> Result<Self> {
        Ok(Self {
            ops: Arc::clone(ops),
            ctx,
            handle: ops.create_event(ctx)?,
        })
    }

    fn into_raw(mut self) -> u64 {
        let h = self.handle;
        self.handle = 0;
        h
    }
}

impl Drop for OwnedEvent {
    fn drop(&mut self) {
        if self.handle != 0 {
            self.ops.destroy_event(self.ctx, self.handle);
        }
    }
}

pub(crate) struct BoundaryP2pBroadcaster {
    ranks: Vec<RankDeviceLayout>,
    plan: BroadcastPlan,
    ops: Arc<dyn P2pOps>,
    min_bytes: usize,
    h2d_stream: u64,
    edge_streams: Vec<u64>,
    h2d_events: [u64; PIPELINED_P2P_SLICES],
    edge_events: Vec<[u64; PIPELINED_P2P_SLICES]>,
    undrained: bool,
}

fn has_any_eligible_binding(ranks: &[RankDeviceLayout], min_bytes: usize) -> bool {
    let Some((first, rest)) = ranks.split_first() else {
        return false;
    };
    first.buffers.iter().any(|(name, &(_, cap0))| {
        cap0 >= min_bytes
            && rest
                .iter()
                .all(|r| r.buffers.get(name).is_some_and(|&(_, cap)| cap >= min_bytes))
    })
}

impl BoundaryP2pBroadcaster {
    pub(crate) fn new_cuda(
        mut ranks: Vec<RankDeviceLayout>,
        preferred_numa: Option<usize>,
        min_bytes: usize,
    ) -> Result<Option<Self>> {
        let min_bytes = min_bytes.max(4096);
        if ranks.len() <= 1
            || ranks.iter().any(|r| r.context == 0 || r.buffers.is_empty())
            || !has_any_eligible_binding(&ranks, min_bytes)
        {
            return Ok(None);
        }
        let ops = match CudaP2pOps::try_load() {
            Ok(ops) => Arc::new(ops),
            Err(err) => {
                eprintln!("info: Stage B single-H2D P2P unavailable ({err}); using standard H2D");
                return Ok(None);
            }
        };
        for r in &mut ranks {
            if r.numa_node.is_none() {
                r.numa_node = ops.detect_numa(r.device, r.context);
            }
        }
        Self::try_with_ops_and_min_bytes(ranks, preferred_numa, ops, min_bytes)
    }

    pub(crate) fn try_with_ops_and_min_bytes(
        mut ranks: Vec<RankDeviceLayout>,
        preferred_numa: Option<usize>,
        ops: Arc<dyn P2pOps>,
        min_bytes: usize,
    ) -> Result<Option<Self>> {
        if ranks.len() <= 1
            || ranks.iter().any(|r| r.context == 0 || r.buffers.is_empty())
            || !has_any_eligible_binding(&ranks, min_bytes)
        {
            return Ok(None);
        }
        for r in &mut ranks {
            if r.numa_node.is_none() {
                r.numa_node = ops.detect_numa(r.device, r.context);
            }
        }
        let numa_ids: Vec<Option<usize>> = ranks.iter().map(|r| r.numa_node).collect();
        let plan = build_broadcast_tree(&numa_ids, preferred_numa);

        // Require direct peer access on every tree edge before creating streams or events (HFI-13).
        for edge in &plan.edges {
            let src = &ranks[edge.parent];
            let dst = &ranks[edge.child];
            match ops.enable_peer_access(src.context, src.device, dst.context, dst.device) {
                Ok(true) => {}
                Ok(false) => {
                    eprintln!(
                        "info: Stage B P2P edge rank {} -> rank {} lacks direct peer access; disabling single-H2D P2P",
                        edge.parent, edge.child
                    );
                    return Ok(None);
                }
                Err(err) => {
                    eprintln!(
                        "info: Stage B P2P peer access check failed on edge rank {} -> rank {} ({err}); disabling single-H2D P2P",
                        edge.parent, edge.child
                    );
                    return Ok(None);
                }
            }
        }

        let root_ctx = ranks[plan.root].context;
        let h2d_stream_guard = OwnedStream::create(&ops, root_ctx)?;
        let mut h2d_event_guards = Vec::with_capacity(PIPELINED_P2P_SLICES);
        for _ in 0..PIPELINED_P2P_SLICES {
            h2d_event_guards.push(OwnedEvent::create(&ops, root_ctx)?);
        }

        let mut edge_stream_guards = Vec::with_capacity(plan.edges.len());
        let mut edge_event_guards = Vec::with_capacity(plan.edges.len());
        for edge in &plan.edges {
            let src_ctx = ranks[edge.parent].context;
            edge_stream_guards.push(OwnedStream::create(&ops, src_ctx)?);
            let mut evs = Vec::with_capacity(PIPELINED_P2P_SLICES);
            for _ in 0..PIPELINED_P2P_SLICES {
                evs.push(OwnedEvent::create(&ops, src_ctx)?);
            }
            edge_event_guards.push(evs);
        }

        let h2d_events: [u64; PIPELINED_P2P_SLICES] = h2d_event_guards
            .into_iter()
            .map(OwnedEvent::into_raw)
            .collect::<Vec<_>>()
            .try_into()
            .expect("fixed P2P slice count");
        let edge_streams: Vec<u64> = edge_stream_guards
            .into_iter()
            .map(OwnedStream::into_raw)
            .collect();
        let edge_events: Vec<[u64; PIPELINED_P2P_SLICES]> = edge_event_guards
            .into_iter()
            .map(|evs| {
                evs.into_iter()
                    .map(OwnedEvent::into_raw)
                    .collect::<Vec<_>>()
                    .try_into()
                    .expect("fixed P2P slice count")
            })
            .collect();

        Ok(Some(Self {
            ranks,
            plan,
            ops,
            min_bytes,
            h2d_stream: h2d_stream_guard.into_raw(),
            edge_streams,
            h2d_events,
            edge_events,
            undrained: false,
        }))
    }

    pub(crate) fn is_undrained(&self) -> bool {
        self.undrained
    }

    #[allow(dead_code)]
    pub(crate) fn min_bytes(&self) -> usize {
        self.min_bytes
    }

    pub(crate) fn can_accelerate_upload(&self, buffer_name: &str, offset: usize, len: usize) -> bool {
        offset == 0
            && len >= self.min_bytes
            && self
                .ranks
                .iter()
                .all(|r| r.buffers.get(buffer_name).is_some_and(|&(_, cap)| len <= cap))
    }

    fn ensure_host_registered(&self, buf: &BoundaryBuffer) -> Result<Arc<MappedSlab>> {
        let slab = buf.slab().cloned().ok_or_else(|| {
            Error::execution(
                ExecutionError::State,
                "cannot register empty BoundaryBuffer without MappedSlab for single-H2D",
            )
        })?;
        if slab.capacity() == 0 || slab.as_ptr().is_null() {
            return Err(Error::execution(
                ExecutionError::State,
                "cannot register zero-capacity BoundaryBuffer for single-H2D",
            ));
        }
        let root_ctx = self.ranks[self.plan.root].context;
        let ops_id = self.ops.ops_id();
        let ops = &self.ops;
        slab.ensure_host_registered(ops_id, |ptr, cap| unsafe {
            ops.register_host(root_ctx, ptr as usize, cap)
        })?;
        Ok(slab)
    }

    pub(crate) fn broadcast_boundary(
        &mut self,
        buf: &BoundaryBuffer,
        buffer_name: &str,
        len: usize,
    ) -> Result<()> {
        if self.undrained {
            return Err(Error::execution(
                ExecutionError::State,
                "Stage B P2P broadcaster has undrained asynchronous CUDA work",
            ));
        }
        if len == 0 {
            return Ok(());
        }
        if len > buf.len() {
            return Err(Error::execution(
                ExecutionError::State,
                format!(
                    "P2P boundary broadcast length {len} exceeds buffer len {}",
                    buf.len()
                ),
            ));
        }
        let slab_arc = self.ensure_host_registered(buf)?;
        if len > slab_arc.capacity() {
            return Err(Error::execution(
                ExecutionError::State,
                format!(
                    "P2P boundary broadcast length {len} exceeds slab capacity {}",
                    slab_arc.capacity()
                ),
            ));
        }
        let dev_ptrs: Vec<u64> = self
            .ranks
            .iter()
            .map(|r| {
                r.buffers
                    .get(buffer_name)
                    .filter(|(_, cap)| len <= *cap)
                    .map(|&(ptr, _)| ptr)
                    .ok_or_else(|| {
                        Error::execution(
                            ExecutionError::State,
                            format!(
                                "missing or undersized P2P buffer {buffer_name:?} on rank {}",
                                r.rank
                            ),
                        )
                    })
            })
            .collect::<Result<_>>()?;

        let slice_count = if len >= MIN_MULTI_SLICE_BYTES {
            PIPELINED_P2P_SLICES
        } else {
            1
        };
        let ranges = split_stripe_ranges(len, slice_count);
        let root = self.plan.root;
        let root_ctx = self.ranks[root].context;
        let host_base = slab_arc.as_ptr();

        let mut h2d_active = false;
        let mut edge_active = vec![false; self.plan.edges.len()];

        let enqueue_res: Result<()> = (|| {
            let mut ready_ev = vec![0u64; self.ranks.len()];
            for (slice_idx, range) in ranges.iter().enumerate() {
                let off = range.start;
                let slen = range.len();
                if slen == 0 {
                    continue;
                }
                h2d_active = true;
                unsafe {
                    self.ops.memcpy_htod_async(
                        root_ctx,
                        dev_ptrs[root] + off as u64,
                        host_base.add(off),
                        slen,
                        self.h2d_stream,
                    )?;
                }
                self.ops
                    .event_record(root_ctx, self.h2d_events[slice_idx], self.h2d_stream)?;
                ready_ev[root] = self.h2d_events[slice_idx];

                for (edge_idx, edge) in self.plan.edges.iter().enumerate() {
                    let parent_ctx = self.ranks[edge.parent].context;
                    let child_ctx = self.ranks[edge.child].context;
                    let stream = self.edge_streams[edge_idx];
                    edge_active[edge_idx] = true;
                    self.ops
                        .stream_wait_event(parent_ctx, stream, ready_ev[edge.parent])?;
                    unsafe {
                        self.ops.memcpy_peer_async(
                            dev_ptrs[edge.child] + off as u64,
                            child_ctx,
                            dev_ptrs[edge.parent] + off as u64,
                            parent_ctx,
                            slen,
                            stream,
                        )?;
                    }
                    let ev = self.edge_events[edge_idx][slice_idx];
                    self.ops.event_record(parent_ctx, ev, stream)?;
                    ready_ev[edge.child] = ev;
                }
            }
            Ok(())
        })();

        // Always synchronize every active stream without short-circuiting (HFI-02).
        let mut all_drained = true;
        let mut sync_err: Option<Error> = None;
        if h2d_active
            && let Err(err) = self.ops.stream_synchronize(root_ctx, self.h2d_stream)
        {
            all_drained = false;
            sync_err = Some(err);
        }
        for (edge_idx, edge) in self.plan.edges.iter().enumerate() {
            if edge_active[edge_idx]
                && let Err(err) = self
                    .ops
                    .stream_synchronize(self.ranks[edge.parent].context, self.edge_streams[edge_idx])
            {
                all_drained = false;
                if sync_err.is_none() {
                    sync_err = Some(err);
                }
            }
        }

        if !all_drained {
            // Active streams did not drain cleanly: keep MappedSlab, HostRegistration, streams,
            // and events pinned through process exit so CUDA never touches freed memory (HFI-02).
            self.undrained = true;
            std::mem::forget(slab_arc);
            return Err(enqueue_res
                .err()
                .or(sync_err)
                .expect("undrained path must carry an error"));
        }

        enqueue_res?;
        if let Some(err) = sync_err {
            return Err(err);
        }
        Ok(())
    }
}

impl Drop for BoundaryP2pBroadcaster {
    fn drop(&mut self) {
        if self.undrained {
            return;
        }
        for (edge_idx, edge) in self.plan.edges.iter().enumerate() {
            let ctx = self.ranks[edge.parent].context;
            for &ev in &self.edge_events[edge_idx] {
                self.ops.destroy_event(ctx, ev);
            }
            self.ops.destroy_stream(ctx, self.edge_streams[edge_idx]);
        }
        let root_ctx = self.ranks[self.plan.root].context;
        for &ev in &self.h2d_events {
            self.ops.destroy_event(root_ctx, ev);
        }
        self.ops.destroy_stream(root_ctx, self.h2d_stream);
    }
}

#[cfg(test)]
pub(crate) mod testing {
    use super::*;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

    static NEXT_MOCK_OPS_ID: AtomicU64 = AtomicU64::new(1);

    #[derive(Clone, Debug, Eq, PartialEq)]
    pub(crate) enum HostRegEvent {
        Register { addr: usize, nbytes: usize },
        Unregister { addr: usize, nbytes: usize },
    }

    pub(crate) struct MockHostReg {
        addr: usize,
        nbytes: usize,
        active: bool,
        fail_unregister: Arc<std::sync::atomic::AtomicBool>,
        events: Arc<Mutex<Vec<HostRegEvent>>>,
        unreg_count: Arc<AtomicUsize>,
    }

    impl MockHostReg {
        fn unregister_inner(&mut self) -> Result<()> {
            if !self.active {
                return Ok(());
            }
            self.active = false;
            if self.fail_unregister.load(Ordering::Acquire) {
                return Err(Error::execution(
                    ExecutionError::State,
                    "simulated cuMemHostUnregister failure",
                ));
            }
            self.unreg_count.fetch_add(1, Ordering::Relaxed);
            self.events
                .lock()
                .unwrap()
                .push(HostRegEvent::Unregister {
                    addr: self.addr,
                    nbytes: self.nbytes,
                });
            Ok(())
        }

        pub(crate) fn try_unregister(mut self) -> Result<()> {
            self.unregister_inner()
        }
    }

    impl std::fmt::Debug for MockHostReg {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("MockHostReg")
                .field("addr", &self.addr)
                .field("nbytes", &self.nbytes)
                .finish()
        }
    }

    impl Drop for MockHostReg {
        fn drop(&mut self) {
            let _ = self.unregister_inner();
        }
    }

    struct MockState {
        next_id: u64,
        dev_a: Vec<Vec<u8>>,
        dev_b: Vec<Vec<u8>>,
        htod_owners: Vec<usize>,
        htod_slices: Vec<(usize, usize, usize)>,
        recorded_events: Vec<u64>,
        stream_last_write: HashMap<u64, (usize, usize, usize)>,
        event_producer: HashMap<u64, (usize, usize, usize)>,
        stream_waited_writes: HashMap<u64, Vec<(usize, usize, usize)>>,
        verified_parent_waits: usize,
        peer_hops: Vec<(usize, usize)>,
        peer_copies: Vec<(usize, usize, usize, usize)>,
        synced_streams: Vec<u64>,
        destroyed_streams: Vec<u64>,
        destroyed_events: Vec<u64>,
        fail_peer_access_edge: Option<(usize, usize)>,
        fail_create_stream_after: Option<usize>,
        fail_create_event_after: Option<usize>,
        fail_event_record_at: Option<usize>,
        fail_stream_sync_for_stream_idx: Option<usize>,
        created_streams: usize,
        created_events: usize,
        event_record_attempts: usize,
        sync_attempts: usize,
    }

    pub(crate) struct MockP2pBackend {
        ops_id: u64,
        numa_ids: Vec<Option<usize>>,
        htod_calls: AtomicUsize,
        peer_calls: AtomicUsize,
        host_regs: AtomicUsize,
        host_unregs: Arc<AtomicUsize>,
        fail_host_unreg: Arc<std::sync::atomic::AtomicBool>,
        host_reg_events: Arc<Mutex<Vec<HostRegEvent>>>,
        state: Mutex<MockState>,
    }

    impl MockP2pBackend {
        pub(crate) fn new(world_size: usize, numa_ids: Vec<Option<usize>>, buf_bytes: usize) -> Self {
            Self {
                ops_id: NEXT_MOCK_OPS_ID.fetch_add(1, Ordering::Relaxed),
                numa_ids,
                htod_calls: AtomicUsize::new(0),
                peer_calls: AtomicUsize::new(0),
                host_regs: AtomicUsize::new(0),
                host_unregs: Arc::new(AtomicUsize::new(0)),
                fail_host_unreg: Arc::new(std::sync::atomic::AtomicBool::new(false)),
                host_reg_events: Arc::new(Mutex::new(Vec::new())),
                state: Mutex::new(MockState {
                    next_id: 1,
                    dev_a: vec![vec![0u8; buf_bytes]; world_size],
                    dev_b: vec![vec![0u8; buf_bytes]; world_size],
                    htod_owners: Vec::new(),
                    htod_slices: Vec::new(),
                    recorded_events: Vec::new(),
                    stream_last_write: HashMap::new(),
                    event_producer: HashMap::new(),
                    stream_waited_writes: HashMap::new(),
                    verified_parent_waits: 0,
                    peer_hops: Vec::new(),
                    peer_copies: Vec::new(),
                    synced_streams: Vec::new(),
                    destroyed_streams: Vec::new(),
                    destroyed_events: Vec::new(),
                    fail_peer_access_edge: None,
                    fail_create_stream_after: None,
                    fail_create_event_after: None,
                    fail_event_record_at: None,
                    fail_stream_sync_for_stream_idx: None,
                    created_streams: 0,
                    created_events: 0,
                    event_record_attempts: 0,
                    sync_attempts: 0,
                }),
            }
        }

        pub(crate) fn rank_addrs(&self, rank: usize) -> (u64, u64) {
            let base = ((rank as u64) + 1) * 0x1_0000_0000;
            (base, base + 0x1000_0000)
        }

        pub(crate) fn htod_count(&self) -> usize {
            self.htod_calls.load(Ordering::Relaxed)
        }

        pub(crate) fn htod_slices(&self) -> Vec<(usize, usize, usize)> {
            self.state.lock().unwrap().htod_slices.clone()
        }

        pub(crate) fn peer_copy_count(&self) -> usize {
            self.peer_calls.load(Ordering::Relaxed)
        }

        pub(crate) fn peer_copies(&self) -> Vec<(usize, usize, usize, usize)> {
            self.state.lock().unwrap().peer_copies.clone()
        }

        pub(crate) fn verified_parent_waits(&self) -> usize {
            self.state.lock().unwrap().verified_parent_waits
        }

        pub(crate) fn set_fail_host_unregister(&self, fail: bool) {
            self.fail_host_unreg.store(fail, Ordering::Release);
        }

        pub(crate) fn host_reg_events(&self) -> Vec<HostRegEvent> {
            self.host_reg_events.lock().unwrap().clone()
        }

        pub(crate) fn host_unreg_count(&self) -> usize {
            self.host_unregs.load(Ordering::Relaxed)
        }

        pub(crate) fn synced_stream_count(&self) -> usize {
            self.state.lock().unwrap().synced_streams.len()
        }

        pub(crate) fn destroyed_counts(&self) -> (usize, usize) {
            let s = self.state.lock().unwrap();
            (s.destroyed_streams.len(), s.destroyed_events.len())
        }

        pub(crate) fn created_counts(&self) -> (usize, usize) {
            let s = self.state.lock().unwrap();
            (s.created_streams, s.created_events)
        }

        pub(crate) fn deny_peer_access(&self, src_rank: usize, dst_rank: usize) {
            self.state.lock().unwrap().fail_peer_access_edge = Some((src_rank, dst_rank));
        }

        pub(crate) fn fail_create_stream_after(&self, count: usize) {
            self.state.lock().unwrap().fail_create_stream_after = Some(count);
        }

        pub(crate) fn fail_create_event_after(&self, count: usize) {
            self.state.lock().unwrap().fail_create_event_after = Some(count);
        }

        pub(crate) fn fail_event_record_on_attempt(&self, attempt: usize) {
            self.state.lock().unwrap().fail_event_record_at = Some(attempt);
        }

        pub(crate) fn fail_stream_sync_on_attempt(&self, attempt: usize) {
            self.state.lock().unwrap().fail_stream_sync_for_stream_idx = Some(attempt);
        }

        pub(crate) fn htod_owners(&self) -> Vec<usize> {
            self.state.lock().unwrap().htod_owners.clone()
        }

        pub(crate) fn read_rank_a(&self, rank: usize, len: usize) -> Vec<u8> {
            self.state.lock().unwrap().dev_a[rank][..len].to_vec()
        }

        pub(crate) fn read_rank_b(&self, rank: usize, len: usize) -> Vec<u8> {
            self.state.lock().unwrap().dev_b[rank][..len].to_vec()
        }

        fn locate_ptr<'a>(state: &'a mut MockState, ptr: u64) -> (&'a mut [u8], usize) {
            let rank = ((ptr / 0x1_0000_0000) - 1) as usize;
            let rem = ptr % 0x1_0000_0000;
            if rem >= 0x1000_0000 {
                let off = (rem - 0x1000_0000) as usize;
                (&mut state.dev_b[rank][off..], off)
            } else {
                let off = rem as usize;
                (&mut state.dev_a[rank][off..], off)
            }
        }
    }

    impl P2pOps for MockP2pBackend {
        fn ops_id(&self) -> u64 {
            self.ops_id
        }

        fn detect_numa(&self, device: i32, _context: usize) -> Option<usize> {
            self.numa_ids.get(device as usize).copied().flatten()
        }

        fn enable_peer_access(&self, sc: usize, _sd: i32, dc: usize, _dd: i32) -> Result<bool> {
            let src_rank = sc.saturating_sub(100);
            let dst_rank = dc.saturating_sub(100);
            if self.state.lock().unwrap().fail_peer_access_edge == Some((src_rank, dst_rank)) {
                return Ok(false);
            }
            Ok(true)
        }

        unsafe fn register_host(&self, _ctx: usize, addr: usize, nbytes: usize) -> Result<HostRegHandle> {
            self.host_regs.fetch_add(1, Ordering::Relaxed);
            self.host_reg_events
                .lock()
                .unwrap()
                .push(HostRegEvent::Register { addr, nbytes });
            Ok(HostRegHandle::Mock(MockHostReg {
                addr,
                nbytes,
                active: true,
                fail_unregister: Arc::clone(&self.fail_host_unreg),
                events: Arc::clone(&self.host_reg_events),
                unreg_count: Arc::clone(&self.host_unregs),
            }))
        }

        fn create_stream(&self, _context: usize) -> Result<u64> {
            let mut s = self.state.lock().unwrap();
            if let Some(limit) = s.fail_create_stream_after
                && s.created_streams >= limit
            {
                return Err(Error::execution(
                    ExecutionError::State,
                    "simulated create_stream failure",
                ));
            }
            s.created_streams += 1;
            s.next_id += 1;
            Ok(s.next_id)
        }

        fn destroy_stream(&self, _context: usize, stream: u64) {
            self.state.lock().unwrap().destroyed_streams.push(stream);
        }

        fn create_event(&self, _context: usize) -> Result<u64> {
            let mut s = self.state.lock().unwrap();
            if let Some(limit) = s.fail_create_event_after
                && s.created_events >= limit
            {
                return Err(Error::execution(
                    ExecutionError::State,
                    "simulated create_event failure",
                ));
            }
            s.created_events += 1;
            s.next_id += 1;
            Ok(s.next_id)
        }

        fn destroy_event(&self, _context: usize, event: u64) {
            self.state.lock().unwrap().destroyed_events.push(event);
        }

        unsafe fn memcpy_htod_async(
            &self,
            dst_ctx: usize,
            dst_dev_ptr: u64,
            host_ptr: *const u8,
            len: usize,
            stream: u64,
        ) -> Result<()> {
            let rank = dst_ctx - 100;
            let mut s = self.state.lock().unwrap();
            if !s.htod_owners.contains(&rank) {
                s.htod_owners.push(rank);
            }
            let (dst, off) = Self::locate_ptr(&mut s, dst_dev_ptr);
            unsafe { std::ptr::copy_nonoverlapping(host_ptr, dst.as_mut_ptr(), len) };
            s.htod_slices.push((rank, off, len));
            s.stream_last_write.insert(stream, (rank, off, len));
            self.htod_calls.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }

        unsafe fn memcpy_peer_async(
            &self,
            dst_ptr: u64,
            dst_ctx: usize,
            src_ptr: u64,
            src_ctx: usize,
            len: usize,
            src_stream: u64,
        ) -> Result<()> {
            let src_rank = src_ctx - 100;
            let dst_rank = dst_ctx - 100;
            let mut s = self.state.lock().unwrap();
            let (bytes, off) = {
                let (src, off) = Self::locate_ptr(&mut s, src_ptr);
                (src[..len].to_vec(), off)
            };
            let waited = s
                .stream_waited_writes
                .get(&src_stream)
                .is_some_and(|w| w.contains(&(src_rank, off, len)));
            assert!(
                waited,
                "memcpy_peer_async on edge {src_rank}->{dst_rank} (off={off}, len={len}) lacked parent stream_wait_event dependency"
            );
            s.verified_parent_waits += 1;
            s.peer_hops.push((src_rank, dst_rank));
            s.peer_copies.push((src_rank, dst_rank, off, len));
            let (dst, _) = Self::locate_ptr(&mut s, dst_ptr);
            dst[..len].copy_from_slice(&bytes);
            s.stream_last_write.insert(src_stream, (dst_rank, off, len));
            self.peer_calls.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }

        fn event_record(&self, _ctx: usize, event: u64, stream: u64) -> Result<()> {
            let mut s = self.state.lock().unwrap();
            let attempt = s.event_record_attempts;
            s.event_record_attempts += 1;
            if s.fail_event_record_at == Some(attempt) {
                return Err(Error::execution(
                    ExecutionError::State,
                    "simulated event_record failure",
                ));
            }
            s.recorded_events.push(event);
            if let Some(write) = s.stream_last_write.get(&stream).copied() {
                s.event_producer.insert(event, write);
            }
            Ok(())
        }

        fn stream_wait_event(&self, _ctx: usize, stream: u64, event: u64) -> Result<()> {
            let mut s = self.state.lock().unwrap();
            assert!(
                s.recorded_events.contains(&event),
                "stream_wait_event waited on unrecorded event {event}"
            );
            if let Some(write) = s.event_producer.get(&event).copied() {
                s.stream_waited_writes
                    .entry(stream)
                    .or_default()
                    .push(write);
            }
            Ok(())
        }

        fn stream_synchronize(&self, _ctx: usize, stream: u64) -> Result<()> {
            let mut s = self.state.lock().unwrap();
            let attempt = s.sync_attempts;
            s.sync_attempts += 1;
            s.synced_streams.push(stream);
            if s.fail_stream_sync_for_stream_idx == Some(attempt) {
                return Err(Error::execution(
                    ExecutionError::State,
                    "simulated stream_synchronize failure",
                ));
            }
            Ok(())
        }
    }

    fn mock_layouts(ops: &MockP2pBackend, world: usize, cap: usize) -> Vec<RankDeviceLayout> {
        (0..world)
            .map(|rank| {
                let (ptr_a, _) = ops.rank_addrs(rank);
                let mut buffers = HashMap::new();
                buffers.insert("a".to_string(), (ptr_a, cap));
                RankDeviceLayout {
                    rank,
                    context: 100 + rank,
                    device: rank as i32,
                    numa_node: None,
                    buffers,
                }
            })
            .collect()
    }

    #[test]
    fn gpu19_gpu20_broadcast_tree_avoids_all_slow_links_and_uses_single_cross_socket_hop() {
        let numa = vec![
            Some(0), Some(0), Some(0), Some(0),
            Some(1), Some(1), Some(1), Some(1),
        ];
        let plan = build_broadcast_tree(&numa, Some(1));
        assert_eq!(plan.root, 4);
        assert_eq!(plan.edges.len(), 7);
        let cross: Vec<_> = plan.edges.iter().filter(|e| !e.same_socket).collect();
        assert_eq!(cross.len(), 1);
        assert_eq!((cross[0].parent, cross[0].child), (4, 0));

        // Verify zero asymmetric slow links from gpu19 (`5->1`) and gpu20 (`5->{0,1,2}`, `6->{0,1}`, `7->{1,2,3}`).
        let forbidden = [(5, 0), (5, 1), (5, 2), (6, 0), (6, 1), (7, 1), (7, 2), (7, 3)];
        for e in &plan.edges {
            assert!(
                !forbidden.contains(&(e.parent, e.child)),
                "forbidden slow P2P link ({} -> {}) selected",
                e.parent,
                e.child
            );
        }
    }

    #[test]
    fn host_registration_tracks_mapped_capacity_and_unregisters_before_growth() {
        let page = crate::os::page_size().max(4096);
        let ops = Arc::new(MockP2pBackend::new(2, vec![Some(0), Some(0)], page * 32));
        let mut broadcaster = BoundaryP2pBroadcaster::try_with_ops_and_min_bytes(
            mock_layouts(&ops, 2, page * 32),
            None,
            Arc::clone(&ops) as Arc<dyn P2pOps>,
            512,
        )
        .unwrap()
        .expect("P2P enabled");

        let mut buf = BoundaryBuffer::new(None);
        buf.copy_from_slice(&vec![0x11u8; 512]).unwrap();
        let cap1 = buf.capacity();
        assert!(cap1 >= page);
        let addr1 = buf.as_ptr() as usize;

        broadcaster.broadcast_boundary(&buf, "a", 512).unwrap();
        assert_eq!(
            ops.host_reg_events(),
            vec![HostRegEvent::Register {
                addr: addr1,
                nbytes: cap1
            }]
        );

        // Growing payload within the same mapping reuses the full-capacity registration.
        buf.copy_from_slice(&vec![0x22u8; page]).unwrap();
        assert_eq!(buf.as_ptr() as usize, addr1);
        assert_eq!(buf.capacity(), cap1);
        broadcaster.broadcast_boundary(&buf, "a", page).unwrap();
        assert_eq!(
            ops.host_reg_events(),
            vec![HostRegEvent::Register {
                addr: addr1,
                nbytes: cap1
            }]
        );

        // Growing beyond `cap1` drops the old MappedSlab -> unregisters `addr1` BEFORE `addr2`
        // is registered.
        let grown_len = page * 16;
        buf.copy_from_slice(&vec![0x33u8; grown_len]).unwrap();
        let addr2 = buf.as_ptr() as usize;
        let cap2 = buf.capacity();
        assert!(cap2 >= grown_len);
        assert_eq!(
            ops.host_reg_events(),
            vec![
                HostRegEvent::Register {
                    addr: addr1,
                    nbytes: cap1
                },
                HostRegEvent::Unregister {
                    addr: addr1,
                    nbytes: cap1
                },
            ]
        );

        broadcaster.broadcast_boundary(&buf, "a", grown_len).unwrap();
        assert_eq!(ops.read_rank_a(1, grown_len), vec![0x33u8; grown_len]);
        assert_eq!(
            ops.host_reg_events(),
            vec![
                HostRegEvent::Register {
                    addr: addr1,
                    nbytes: cap1
                },
                HostRegEvent::Unregister {
                    addr: addr1,
                    nbytes: cap1
                },
                HostRegEvent::Register {
                    addr: addr2,
                    nbytes: cap2
                },
            ]
        );
    }

    #[test]
    fn partial_error_drains_all_active_streams_and_sync_failure_pins_slab_and_handles() {
        let ops = Arc::new(MockP2pBackend::new(4, vec![Some(0); 4], 8192));
        // Slice 0 enqueues H2D + 3 edges; fail on edge 1's event_record so H2D and edges 0..=1
        // already accepted GPU work. Also fail stream sync on attempt 1 so streams are undrained.
        ops.fail_event_record_on_attempt(2);
        ops.fail_stream_sync_on_attempt(1);

        let mut broadcaster = BoundaryP2pBroadcaster::try_with_ops_and_min_bytes(
            mock_layouts(&ops, 4, 8192),
            None,
            Arc::clone(&ops) as Arc<dyn P2pOps>,
            512,
        )
        .unwrap()
        .expect("P2P enabled");

        let buf = BoundaryBuffer::from_slice(&vec![0x5a; 4096]).unwrap();
        let err = broadcaster
            .broadcast_boundary(&buf, "a", 4096)
            .expect_err("partial GPU enqueue/sync failure must error");
        assert!(err.to_string().contains("simulated"), "unexpected: {err}");
        assert!(broadcaster.is_undrained());
        // H2D stream + edge 0 + edge 1 were all synchronized without short-circuiting.
        assert_eq!(ops.synced_stream_count(), 3);

        // Even after both `buf` and `broadcaster` drop, host registration, streams, and events
        // remain retained until process exit so CUDA cannot touch freed state.
        drop(buf);
        drop(broadcaster);
        assert_eq!(ops.host_unreg_count(), 0);
        assert_eq!(ops.destroyed_counts(), (0, 0));
    }

    #[test]
    fn denied_peer_access_and_partial_stream_init_do_not_leak_handles() {
        // 1. Peer access failure cleanly disables P2P with zero created streams/events.
        let ops_no_peer = Arc::new(MockP2pBackend::new(4, vec![Some(0); 4], 4096));
        ops_no_peer.deny_peer_access(0, 2);
        assert!(
            BoundaryP2pBroadcaster::try_with_ops_and_min_bytes(
                mock_layouts(&ops_no_peer, 4, 4096),
                None,
                Arc::clone(&ops_no_peer) as Arc<dyn P2pOps>,
                512,
            )
            .unwrap()
            .is_none()
        );
        assert_eq!(ops_no_peer.created_counts(), (0, 0));

        // 2. Partial stream creation error destroys all prior streams/events via RAII guards.
        let ops_fail_stream = Arc::new(MockP2pBackend::new(4, vec![Some(0); 4], 4096));
        ops_fail_stream.fail_create_stream_after(2);
        assert!(
            BoundaryP2pBroadcaster::try_with_ops_and_min_bytes(
                mock_layouts(&ops_fail_stream, 4, 4096),
                None,
                Arc::clone(&ops_fail_stream) as Arc<dyn P2pOps>,
                512,
            )
            .is_err()
        );
        assert_eq!(
            ops_fail_stream.created_counts(),
            ops_fail_stream.destroyed_counts()
        );

        // 3. Partial event creation error destroys all prior streams/events via RAII guards.
        let ops_fail_event = Arc::new(MockP2pBackend::new(4, vec![Some(0); 4], 4096));
        ops_fail_event.fail_create_event_after(5);
        assert!(
            BoundaryP2pBroadcaster::try_with_ops_and_min_bytes(
                mock_layouts(&ops_fail_event, 4, 4096),
                None,
                Arc::clone(&ops_fail_event) as Arc<dyn P2pOps>,
                512,
            )
            .is_err()
        );
        assert_eq!(
            ops_fail_event.created_counts(),
            ops_fail_event.destroyed_counts()
        );
    }

    #[test]
    fn ctx_guard_restores_null_and_nonnull_prior_contexts() {
        use std::cell::{Cell, RefCell};
        struct FakeCtxApi {
            current: Cell<Handle>,
            calls: RefCell<Vec<usize>>,
        }
        impl CtxApi for FakeCtxApi {
            fn get_current(&self, pctx: *mut Handle) -> u32 {
                unsafe { *pctx = self.current.get() };
                0
            }
            fn set_current(&self, ctx: Handle) -> u32 {
                self.current.set(ctx);
                self.calls.borrow_mut().push(ctx as usize);
                0
            }
            fn ctx_error(&self, what: &str, code: u32) -> Error {
                cuda_err(what, code, None)
            }
        }

        let api = FakeCtxApi {
            current: Cell::new(std::ptr::null_mut()),
            calls: RefCell::new(Vec::new()),
        };
        {
            let _g = CtxGuard::push(&api, 0x1234).unwrap();
            assert_eq!(api.current.get() as usize, 0x1234);
        }
        assert!(api.current.get().is_null());
        assert_eq!(*api.calls.borrow(), vec![0x1234, 0]);

        api.calls.borrow_mut().clear();
        api.current.set(0x5678 as Handle);
        {
            let _g = CtxGuard::push(&api, 0x1234).unwrap();
            assert_eq!(api.current.get() as usize, 0x1234);
        }
        assert_eq!(api.current.get() as usize, 0x5678);
        assert_eq!(*api.calls.borrow(), vec![0x1234, 0x5678]);

        // Matching target context is a no-op on both push and drop.
        api.calls.borrow_mut().clear();
        {
            let _g = CtxGuard::push(&api, 0x5678).unwrap();
        }
        assert!(api.calls.borrow().is_empty());
    }

    #[test]
    fn unregister_failure_retains_slab_mapping_on_drop_and_replacement() {
        use std::sync::atomic::AtomicBool;

        let page = crate::os::page_size().max(4096);
        let ops = Arc::new(MockP2pBackend::new(2, vec![Some(0), Some(0)], page * 16));
        let mut broadcaster = BoundaryP2pBroadcaster::try_with_ops_and_min_bytes(
            mock_layouts(&ops, 2, page * 16),
            None,
            Arc::clone(&ops) as Arc<dyn P2pOps>,
            512,
        )
        .unwrap()
        .expect("P2P enabled");

        // Preallocate a multipage slab (4 pages) and register a short 512-byte payload:
        // full slab capacity must be registered, and unregister failure on Drop must skip munmap.
        let mut buf = BoundaryBuffer::new(None);
        buf.ensure_capacity(page * 4).unwrap();
        buf.copy_from_slice(&vec![0x4au8; 512]).unwrap();
        let cap1 = buf.capacity();
        assert!(cap1 >= page * 4);
        let addr1 = buf.as_ptr() as usize;
        let unmapped1 = Arc::new(AtomicBool::new(false));
        buf.slab().unwrap().set_unmapped_flag(Arc::clone(&unmapped1));

        broadcaster.broadcast_boundary(&buf, "a", 512).unwrap();
        assert_eq!(
            ops.host_reg_events(),
            vec![HostRegEvent::Register {
                addr: addr1,
                nbytes: cap1
            }]
        );
        ops.set_fail_host_unregister(true);
        drop(buf);
        assert!(
            !unmapped1.load(Ordering::Acquire),
            "MappedSlab::drop must retain mapping when cuMemHostUnregister fails (R02)"
        );
        assert_eq!(ops.host_unreg_count(), 0);

        // Replacement failure in `ensure_host_registered` also retains the mapping cleanly.
        let ops_ok = Arc::new(MockP2pBackend::new(2, vec![Some(0), Some(0)], page * 8));
        let ops_next = Arc::new(MockP2pBackend::new(2, vec![Some(0), Some(0)], page * 8));
        let mut bcast_a = BoundaryP2pBroadcaster::try_with_ops_and_min_bytes(
            mock_layouts(&ops_ok, 2, page * 8),
            None,
            Arc::clone(&ops_ok) as Arc<dyn P2pOps>,
            512,
        )
        .unwrap()
        .unwrap();
        let bcast_b = BoundaryP2pBroadcaster::try_with_ops_and_min_bytes(
            mock_layouts(&ops_next, 2, page * 8),
            None,
            Arc::clone(&ops_next) as Arc<dyn P2pOps>,
            512,
        )
        .unwrap()
        .unwrap();
        let mut buf2 = BoundaryBuffer::new(None);
        buf2.copy_from_slice(&vec![0x7bu8; 1024]).unwrap();
        let unmapped2 = Arc::new(AtomicBool::new(false));
        buf2.slab().unwrap().set_unmapped_flag(Arc::clone(&unmapped2));
        bcast_a.broadcast_boundary(&buf2, "a", 1024).unwrap();
        ops_ok.set_fail_host_unregister(true);
        let err = bcast_b.ensure_host_registered(&buf2).unwrap_err();
        assert!(err.to_string().contains("simulated cuMemHostUnregister failure"));
        assert!(bcast_b.ensure_host_registered(&buf2).is_err());
        drop(buf2);
        assert!(
            !unmapped2.load(Ordering::Acquire),
            "replacement unregister failure must keep mapping retained on subsequent drop"
        );
    }

    #[test]
    fn below_threshold_manifest_creates_no_cuda_resources() {
        let ops = Arc::new(MockP2pBackend::new(4, vec![Some(0); 4], 2 << 20));
        ops.fail_create_stream_after(0);
        ops.deny_peer_access(0, 1);

        // Largest common boundary is 1 MiB while threshold is 4 MiB: must disable cleanly before
        // peer access checks or stream/event creation (R17).
        let layouts = mock_layouts(&ops, 4, 1 << 20);
        assert!(
            BoundaryP2pBroadcaster::try_with_ops_and_min_bytes(
                layouts.clone(),
                None,
                Arc::clone(&ops) as Arc<dyn P2pOps>,
                4 << 20,
            )
            .unwrap()
            .is_none()
        );
        assert_eq!(ops.created_counts(), (0, 0));
        assert!(
            BoundaryP2pBroadcaster::new_cuda(layouts, None, 4 << 20)
                .unwrap()
                .is_none()
        );
    }
}
