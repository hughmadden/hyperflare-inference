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

use super::numa::{BoundaryBuffer, parse_numa_node};
use super::transport::split_stripe_ranges;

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
    Cuda(#[allow(dead_code)] crate::cuda::HostRegistration),
    #[cfg(test)]
    Mock(#[allow(dead_code)] usize),
}

pub(crate) trait P2pOps: Send + Sync {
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

struct CtxGuard<'a> {
    api: &'a CudaP2pApi,
    prev: Handle,
    active: Handle,
}

impl<'a> CtxGuard<'a> {
    fn push(api: &'a CudaP2pApi, target_ctx: usize) -> Result<Self> {
        let mut prev: Handle = std::ptr::null_mut();
        let _ = unsafe { (api.ctx_get_current)(&mut prev) };
        let active = target_ctx as Handle;
        if prev != active {
            let rc = unsafe { (api.ctx_set_current)(active) };
            if rc != 0 {
                return Err(cuda_err("cuCtxSetCurrent", rc, Some(api)));
            }
        }
        Ok(Self { api, prev, active })
    }
}

impl Drop for CtxGuard<'_> {
    fn drop(&mut self) {
        if !self.prev.is_null() && self.prev != self.active {
            let _ = unsafe { (self.api.ctx_set_current)(self.prev) };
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

pub(crate) fn p2p_min_bytes_from_env() -> Option<usize> {
    if let Ok(v) = std::env::var("FLARE_STAGE_P2P")
        && matches!(v.trim(), "0" | "false" | "FALSE" | "no" | "off")
    {
        return None;
    }
    let min_bytes = std::env::var("FLARE_STAGE_P2P_MIN_BYTES")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| v >= 4096)
        .unwrap_or(DEFAULT_P2P_MIN_BYTES);
    Some(min_bytes)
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
    host_regs: HashMap<usize, (u64, HostRegHandle)>,
}

impl BoundaryP2pBroadcaster {
    pub(crate) fn new_cuda(
        mut ranks: Vec<RankDeviceLayout>,
        preferred_numa: Option<usize>,
    ) -> Result<Option<Self>> {
        let Some(min_bytes) = p2p_min_bytes_from_env() else {
            return Ok(None);
        };
        if ranks.len() <= 1 || ranks.iter().any(|r| r.context == 0) {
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
        let effective_numa = preferred_numa.or_else(|| {
            super::numa::sysfs_ib_numa_node("mlx5_0")
                .or_else(|| super::numa::sysfs_ib_numa_node("mlx5_1"))
        });
        Self::with_ops_and_min_bytes(ranks, effective_numa, ops, min_bytes).map(Some)
    }

    pub(crate) fn with_ops_and_min_bytes(
        mut ranks: Vec<RankDeviceLayout>,
        preferred_numa: Option<usize>,
        ops: Arc<dyn P2pOps>,
        min_bytes: usize,
    ) -> Result<Self> {
        for r in &mut ranks {
            if r.numa_node.is_none() {
                r.numa_node = ops.detect_numa(r.device, r.context);
            }
        }
        let numa_ids: Vec<Option<usize>> = ranks.iter().map(|r| r.numa_node).collect();
        let plan = build_broadcast_tree(&numa_ids, preferred_numa);
        let root_ctx = ranks[plan.root].context;
        let h2d_stream = ops.create_stream(root_ctx)?;

        let mut h2d_events = [0u64; PIPELINED_P2P_SLICES];
        for slot in &mut h2d_events {
            *slot = ops.create_event(root_ctx)?;
        }

        let mut edge_streams = Vec::with_capacity(plan.edges.len());
        let mut edge_events = Vec::with_capacity(plan.edges.len());
        for edge in &plan.edges {
            let src = &ranks[edge.parent];
            let dst = &ranks[edge.child];
            let _ = ops.enable_peer_access(src.context, src.device, dst.context, dst.device);
            edge_streams.push(ops.create_stream(src.context)?);
            let mut evs = [0u64; PIPELINED_P2P_SLICES];
            for e in &mut evs {
                *e = ops.create_event(src.context)?;
            }
            edge_events.push(evs);
        }

        Ok(Self {
            ranks,
            plan,
            ops,
            min_bytes,
            h2d_stream,
            edge_streams,
            h2d_events,
            edge_events,
            host_regs: HashMap::new(),
        })
    }

    #[allow(dead_code)]
    pub(crate) fn min_bytes(&self) -> usize {
        self.min_bytes
    }

    pub(crate) fn buffer_target_key(&self, buffer_name: &str) -> Option<(u64, usize)> {
        self.ranks[0].buffers.get(buffer_name).copied()
    }

    pub(crate) fn can_accelerate_upload(&self, buffer_name: &str, offset: usize, len: usize) -> bool {
        offset == 0
            && len >= self.min_bytes
            && self
                .ranks
                .iter()
                .all(|r| r.buffers.get(buffer_name).is_some_and(|&(_, cap)| len <= cap))
    }

    fn ensure_host_registered(&mut self, buf: &BoundaryBuffer) -> Result<()> {
        let addr = buf.as_ptr() as usize;
        let cap = buf.len().max(1);
        if addr == 0 {
            return Err(Error::execution(
                ExecutionError::State,
                "cannot register null BoundaryBuffer for single-H2D",
            ));
        }
        let buf_gen = buf.generation();
        if self
            .host_regs
            .get(&addr)
            .is_some_and(|(cur_gen, _)| *cur_gen == buf_gen)
        {
            return Ok(());
        }
        self.host_regs.remove(&addr);
        if self.host_regs.len() >= 8 {
            self.host_regs.clear();
        }
        let page = crate::os::page_size().max(4096);
        let aligned_len = ((cap + page - 1) / page) * page;
        let root_ctx = self.ranks[self.plan.root].context;
        let reg = unsafe { self.ops.register_host(root_ctx, addr, aligned_len)? };
        self.host_regs.insert(addr, (buf_gen, reg));
        Ok(())
    }

    pub(crate) fn broadcast_boundary(
        &mut self,
        buf: &BoundaryBuffer,
        buffer_name: &str,
        len: usize,
    ) -> Result<()> {
        self.ensure_host_registered(buf)?;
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
        let host_base = buf.as_ptr();

        let mut ready_ev = vec![0u64; self.ranks.len()];
        for (slice_idx, range) in ranges.iter().enumerate() {
            let off = range.start;
            let slen = range.len();
            if slen == 0 {
                continue;
            }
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

        self.ops.stream_synchronize(root_ctx, self.h2d_stream)?;
        for (edge_idx, edge) in self.plan.edges.iter().enumerate() {
            self.ops
                .stream_synchronize(self.ranks[edge.parent].context, self.edge_streams[edge_idx])?;
        }
        Ok(())
    }
}

impl Drop for BoundaryP2pBroadcaster {
    fn drop(&mut self) {
        self.host_regs.clear();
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
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct MockState {
        next_id: u64,
        dev_a: Vec<Vec<u8>>,
        dev_b: Vec<Vec<u8>>,
        htod_owners: Vec<usize>,
        recorded_events: Vec<u64>,
        peer_hops: Vec<(usize, usize)>,
    }

    pub(crate) struct MockP2pBackend {
        numa_ids: Vec<Option<usize>>,
        htod_calls: AtomicUsize,
        peer_calls: AtomicUsize,
        host_regs: AtomicUsize,
        state: Mutex<MockState>,
    }

    impl MockP2pBackend {
        pub(crate) fn new(world_size: usize, numa_ids: Vec<Option<usize>>, buf_bytes: usize) -> Self {
            Self {
                numa_ids,
                htod_calls: AtomicUsize::new(0),
                peer_calls: AtomicUsize::new(0),
                host_regs: AtomicUsize::new(0),
                state: Mutex::new(MockState {
                    next_id: 1,
                    dev_a: vec![vec![0u8; buf_bytes]; world_size],
                    dev_b: vec![vec![0u8; buf_bytes]; world_size],
                    htod_owners: Vec::new(),
                    recorded_events: Vec::new(),
                    peer_hops: Vec::new(),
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

        pub(crate) fn peer_copy_count(&self) -> usize {
            self.peer_calls.load(Ordering::Relaxed)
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

        fn locate_ptr<'a>(state: &'a mut MockState, ptr: u64) -> &'a mut [u8] {
            let rank = ((ptr / 0x1_0000_0000) - 1) as usize;
            let rem = ptr % 0x1_0000_0000;
            if rem >= 0x1000_0000 {
                let off = (rem - 0x1000_0000) as usize;
                &mut state.dev_b[rank][off..]
            } else {
                &mut state.dev_a[rank][(rem as usize)..]
            }
        }
    }

    impl P2pOps for MockP2pBackend {
        fn detect_numa(&self, device: i32, _context: usize) -> Option<usize> {
            self.numa_ids.get(device as usize).copied().flatten()
        }

        fn enable_peer_access(&self, _sc: usize, _sd: i32, _dc: usize, _dd: i32) -> Result<bool> {
            Ok(true)
        }

        unsafe fn register_host(&self, _ctx: usize, _addr: usize, _nbytes: usize) -> Result<HostRegHandle> {
            let id = self.host_regs.fetch_add(1, Ordering::Relaxed) + 1;
            Ok(HostRegHandle::Mock(id))
        }

        fn create_stream(&self, _context: usize) -> Result<u64> {
            let mut s = self.state.lock().unwrap();
            s.next_id += 1;
            Ok(s.next_id)
        }

        fn destroy_stream(&self, _context: usize, _stream: u64) {}

        fn create_event(&self, _context: usize) -> Result<u64> {
            let mut s = self.state.lock().unwrap();
            s.next_id += 1;
            Ok(s.next_id)
        }

        fn destroy_event(&self, _context: usize, _event: u64) {}

        unsafe fn memcpy_htod_async(
            &self,
            dst_ctx: usize,
            dst_dev_ptr: u64,
            host_ptr: *const u8,
            len: usize,
            _stream: u64,
        ) -> Result<()> {
            let rank = dst_ctx - 100;
            let mut s = self.state.lock().unwrap();
            if !s.htod_owners.contains(&rank) {
                s.htod_owners.push(rank);
            }
            let dst = Self::locate_ptr(&mut s, dst_dev_ptr);
            unsafe { std::ptr::copy_nonoverlapping(host_ptr, dst.as_mut_ptr(), len) };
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
            _src_stream: u64,
        ) -> Result<()> {
            let src_rank = src_ctx - 100;
            let dst_rank = dst_ctx - 100;
            let mut s = self.state.lock().unwrap();
            s.peer_hops.push((src_rank, dst_rank));
            let bytes = Self::locate_ptr(&mut s, src_ptr)[..len].to_vec();
            let dst = Self::locate_ptr(&mut s, dst_ptr);
            dst[..len].copy_from_slice(&bytes);
            self.peer_calls.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }

        fn event_record(&self, _ctx: usize, event: u64, _stream: u64) -> Result<()> {
            self.state.lock().unwrap().recorded_events.push(event);
            Ok(())
        }

        fn stream_wait_event(&self, _ctx: usize, _stream: u64, event: u64) -> Result<()> {
            let s = self.state.lock().unwrap();
            assert!(
                s.recorded_events.contains(&event),
                "stream_wait_event waited on unrecorded event {event}"
            );
            Ok(())
        }

        fn stream_synchronize(&self, _ctx: usize, _stream: u64) -> Result<()> {
            Ok(())
        }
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
}
