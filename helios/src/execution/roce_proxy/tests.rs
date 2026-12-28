/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Deterministic CPU unit tests for `roce_proxy` over an in-process `MockVerbs` RDMA fabric.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::time::{Duration, Instant};

use super::abi::{
    CTRL_CREDIT, CTRL_ERROR, CTRL_PIPE_DONE, CTRL_READY_AG, CTRL_READY_RS, CTRL_READY_VL, CTRL_SEQ,
    CTRL_SLOT_CHUNK_PACKS, CTRL_SLOT_CHUNKS, CTRL_SLOT_KIND, CTRL_SLOT_NBYTES, CTRL15_CREDIT,
    CTRL15_PIPE_DONE, CTRL15_READY_AG, CTRL15_READY_RS, CTRL15_READY_VL, CTRL15_SEQ,
    CTRL15_SLOT_CHUNK_PACKS, CTRL15_SLOT_CHUNKS, CTRL15_SLOT_KIND, CTRL15_SLOT_NBYTES,
    HAIRPIN_MAX_INFLIGHT_SEGS, HAIRPIN_SEG_BYTES, KIND_GATHER_SHARDS, KIND_ONESHOT,
    KIND_REDUCE_SCATTER, KIND_RING_AG, KIND_RING_RS, KIND_RING_RSAG, KIND_RING2_STEP1,
    KIND_RING2_STEP2, KIND_TWOSHOT, KIND_VARLEN, RING2_SIGNAL_STRIDE, ROCE_ABI_VERSION,
    ROCE_ABI_VERSION_V14, ROCE_BLOB_BYTES, ROCE_CTRL_BYTES, ROCE_CTRL_BYTES_V14,
    ROCE_CTRL_BYTES_V15, ROCE_FLAG_STRIDE, ROCE_MAX_CHUNKS, ROCE_SLOTS, ROCE_VARLEN_MAX_CHUNKS,
    RingDescriptor, RingMailbox, RoceBlob, RoceLayout, RoceSeqAbi, credit_phases,
    ring_bytes, ring_inbox_offset, ring_outgoing_offset, ring_slot, roce_layout_for_abi,
};
use super::engine::{IdleProbe, RoceProxy, park_slice_for};
use super::verbs::{
    CreatedQp, HcaPortInfo, IBV_ACCESS_LOCAL_WRITE, IBV_ACCESS_REMOTE_WRITE, IBV_WC_SUCCESS,
    QpConnectParams, RdmaWriteOp, RegisteredMr, VerbsBackend, WorkCompletion,
};

#[derive(Clone)]
struct MockMrEntry {
    addr: usize,
    len: usize,
    access: std::ffi::c_int,
    is_region: bool,
}

struct MockQpState {
    cq_id: usize,
    dest_qp_num: u32,
    local_psn: u32,
    remote_psn: u32,
    dgid: [u8; 16],
}

struct MockCompletion {
    wc: WorkCompletion,
    hca_id: usize,
    is_hairpin: bool,
    payload_bytes: usize,
}

struct MockFabricInner {
    next_id: usize,
    mrs_by_rkey: HashMap<u32, MockMrEntry>,
    region_ranges: Vec<(usize, usize)>,
    reg_mr_calls: usize,
    fail_reg_mr_on_call: Option<usize>,
    dereg_mr_calls: usize,
    granted_max_inline: u32,
    cqs: HashMap<usize, VecDeque<MockCompletion>>,
    qps: HashMap<usize, MockQpState>,
    qp_hca: HashMap<usize, usize>,
    hca_rank: HashMap<usize, usize>,
    current_rank: usize,
    hairpin_pairs: HashSet<(usize, usize)>,
    /// Optional artificial completion throttling: when true, `poll_cq` releases at most
    /// one completion per call so per-HCA in-flight ceilings are exercised deterministically.
    hold_completions: bool,
    inflight_per_hca: HashMap<usize, usize>,
    peak_inflight_per_hca: HashMap<usize, usize>,
    hairpin_inflight_segs: HashMap<usize, usize>,
    peak_hairpin_inflight_segs: HashMap<usize, usize>,
    hairpin_inflight_bytes: HashMap<usize, usize>,
    peak_hairpin_inflight_bytes: HashMap<usize, usize>,
    max_hairpin_seg_bytes: usize,
    total_posted_ops: usize,
    zero_byte_signaled_writes: usize,
    region_inline_4b_writes: usize,
    region_inline_8b_writes: usize,
}

#[derive(Clone)]
struct MockVerbs {
    inner: Arc<Mutex<MockFabricInner>>,
}

impl MockVerbs {
    fn new(hold_completions: bool) -> Self {
        Self {
            inner: Arc::new(Mutex::new(MockFabricInner {
                next_id: 1,
                mrs_by_rkey: HashMap::new(),
                region_ranges: Vec::new(),
                reg_mr_calls: 0,
                fail_reg_mr_on_call: None,
                dereg_mr_calls: 0,
                granted_max_inline: 256,
                cqs: HashMap::new(),
                qps: HashMap::new(),
                qp_hca: HashMap::new(),
                hca_rank: HashMap::new(),
                current_rank: 0,
                hairpin_pairs: HashSet::new(),
                hold_completions,
                inflight_per_hca: HashMap::new(),
                peak_inflight_per_hca: HashMap::new(),
                hairpin_inflight_segs: HashMap::new(),
                peak_hairpin_inflight_segs: HashMap::new(),
                hairpin_inflight_bytes: HashMap::new(),
                peak_hairpin_inflight_bytes: HashMap::new(),
                max_hairpin_seg_bytes: 0,
                total_posted_ops: 0,
                zero_byte_signaled_writes: 0,
                region_inline_4b_writes: 0,
                region_inline_8b_writes: 0,
            })),
        }
    }

    fn register_region_range(&self, addr: usize, len: usize) {
        self.inner.lock().unwrap().region_ranges.push((addr, addr + len));
    }

    fn set_granted_max_inline(&self, max_inline: u32) {
        self.inner.lock().unwrap().granted_max_inline = max_inline;
    }

    fn region_inline_4b_writes(&self) -> usize {
        self.inner.lock().unwrap().region_inline_4b_writes
    }

    fn region_inline_8b_writes(&self) -> usize {
        self.inner.lock().unwrap().region_inline_8b_writes
    }

    fn set_current_rank(&self, rank: usize) {
        self.inner.lock().unwrap().current_rank = rank;
    }

    fn set_hairpin_masks(&self, masks: &[Vec<u8>]) {
        let mut g = self.inner.lock().unwrap();
        g.hairpin_pairs.clear();
        for (src, row) in masks.iter().enumerate() {
            for (dst, &flag) in row.iter().enumerate() {
                if flag != 0 {
                    g.hairpin_pairs.insert((src, dst));
                }
            }
        }
    }

    fn set_fail_reg_mr_on_call(&self, call_num: Option<usize>) {
        self.inner.lock().unwrap().fail_reg_mr_on_call = call_num;
    }

    fn active_mr_count(&self) -> usize {
        self.inner.lock().unwrap().mrs_by_rkey.len()
    }

    fn dereg_mr_calls(&self) -> usize {
        self.inner.lock().unwrap().dereg_mr_calls
    }

    fn peak_inflight(&self) -> usize {
        self.inner
            .lock()
            .unwrap()
            .peak_inflight_per_hca
            .values()
            .copied()
            .max()
            .unwrap_or(0)
    }

    fn peak_hairpin_inflight_segs(&self) -> usize {
        self.inner
            .lock()
            .unwrap()
            .peak_hairpin_inflight_segs
            .values()
            .copied()
            .max()
            .unwrap_or(0)
    }

    fn peak_hairpin_inflight_bytes(&self) -> usize {
        self.inner
            .lock()
            .unwrap()
            .peak_hairpin_inflight_bytes
            .values()
            .copied()
            .max()
            .unwrap_or(0)
    }

    fn max_hairpin_seg_bytes(&self) -> usize {
        self.inner.lock().unwrap().max_hairpin_seg_bytes
    }

    fn total_posted_ops(&self) -> usize {
        self.inner.lock().unwrap().total_posted_ops
    }

    fn mr_entry(&self, rkey: u32) -> Option<MockMrEntry> {
        self.inner.lock().unwrap().mrs_by_rkey.get(&rkey).cloned()
    }

    fn mr_entries(&self) -> Vec<(u32, MockMrEntry)> {
        self.inner
            .lock()
            .unwrap()
            .mrs_by_rkey
            .iter()
            .map(|(&k, v)| (k, v.clone()))
            .collect()
    }

    fn connected_qps(&self) -> Vec<(usize, u32, u32, u32)> {
        self.inner
            .lock()
            .unwrap()
            .qps
            .iter()
            .map(|(&qp_id, q)| (qp_id, q.dest_qp_num, q.local_psn, q.remote_psn))
            .collect()
    }

    fn zero_byte_signaled_writes(&self) -> usize {
        self.inner.lock().unwrap().zero_byte_signaled_writes
    }
}

impl VerbsBackend for MockVerbs {
    type HcaHandle = usize;
    type MrHandle = u32;
    type CqHandle = usize;
    type QpHandle = usize;

    fn open_hca(&self, name: &str, gid_index: u8) -> Result<(Self::HcaHandle, HcaPortInfo), String> {
        let mut g = self.inner.lock().unwrap();
        let id = g.next_id;
        g.next_id += 1;
        let owner = g.current_rank;
        g.hca_rank.insert(id, owner);
        let mut gid = [0u8; 16];
        gid[0] = id as u8;
        gid[1] = gid_index;
        gid[2] = name.len() as u8;
        Ok((
            id,
            HcaPortInfo {
                lid: id as u16,
                mtu: 5, // IBV_MTU_4096
                gid,
            },
        ))
    }

    fn close_hca(&self, hca: Self::HcaHandle) {
        self.inner.lock().unwrap().hca_rank.remove(&hca);
    }

    unsafe fn reg_mr(
        &self,
        _hca: Self::HcaHandle,
        addr: *mut u8,
        len: usize,
        access: std::ffi::c_int,
    ) -> Result<RegisteredMr<Self::MrHandle>, String> {
        let mut g = self.inner.lock().unwrap();
        g.reg_mr_calls += 1;
        if g.fail_reg_mr_on_call == Some(g.reg_mr_calls) {
            return Err("injected reg_mr ENOMEM".into());
        }
        let key = g.next_id as u32;
        g.next_id += 1;
        let addr_usize = addr as usize;
        let is_region = g
            .region_ranges
            .iter()
            .any(|&(lo, hi)| addr_usize >= lo && addr_usize < hi);
        g.mrs_by_rkey.insert(
            key,
            MockMrEntry {
                addr: addr as usize,
                len,
                access,
                is_region,
            },
        );
        Ok(RegisteredMr {
            handle: key,
            lkey: key,
            rkey: key,
        })
    }

    fn dereg_mr(&self, _hca: Self::HcaHandle, mr: Self::MrHandle) {
        let mut g = self.inner.lock().unwrap();
        g.dereg_mr_calls += 1;
        let removed = g.mrs_by_rkey.remove(&mr);
        assert!(removed.is_some(), "dereg_mr called for unknown or already-deregistered MR {mr}");
    }

    fn create_cq(&self, _hca: Self::HcaHandle, _cqe: i32) -> Result<Self::CqHandle, String> {
        let mut g = self.inner.lock().unwrap();
        let id = g.next_id;
        g.next_id += 1;
        g.cqs.insert(id, VecDeque::new());
        Ok(id)
    }

    fn destroy_cq(&self, _hca: Self::HcaHandle, cq: Self::CqHandle) {
        self.inner.lock().unwrap().cqs.remove(&cq);
    }

    fn create_rc_qp_init(
        &self,
        hca: Self::HcaHandle,
        cq: Self::CqHandle,
        _max_send_wr: u32,
    ) -> Result<CreatedQp<Self::QpHandle>, String> {
        let mut g = self.inner.lock().unwrap();
        let id = g.next_id;
        g.next_id += 1;
        g.qps.insert(
            id,
            MockQpState {
                cq_id: cq,
                dest_qp_num: 0,
                local_psn: 0,
                remote_psn: 0,
                dgid: [0; 16],
            },
        );
        g.qp_hca.insert(id, hca);
        let max_inline = g.granted_max_inline;
        Ok(CreatedQp {
            handle: id,
            qp_num: id as u32,
            max_inline,
        })
    }

    fn connect_rc_qp(&self, qp: Self::QpHandle, params: &QpConnectParams) -> Result<(), String> {
        let mut g = self.inner.lock().unwrap();
        let entry = g.qps.get_mut(&qp).ok_or_else(|| "unknown mock QP".to_string())?;
        entry.dest_qp_num = params.dest_qp_num;
        entry.local_psn = params.local_psn;
        entry.remote_psn = params.remote_psn;
        entry.dgid = params.dgid;
        Ok(())
    }

    fn destroy_qp(&self, qp: Self::QpHandle) {
        let mut g = self.inner.lock().unwrap();
        g.qps.remove(&qp);
        g.qp_hca.remove(&qp);
    }

    fn post_rdma_write_chain(&self, qp: Self::QpHandle, ops: &[RdmaWriteOp]) -> Result<(), i32> {
        let mut g = self.inner.lock().unwrap();
        let cq_id = g.qps.get(&qp).ok_or(libc::EINVAL)?.cq_id;
        let hca_id = *g.qp_hca.get(&qp).ok_or(libc::EINVAL)?;
        let src_rank = g.hca_rank.get(&hca_id).copied().unwrap_or(0);
        g.total_posted_ops += ops.len();
        // Capture payload bytes carried by this WR chain (excluding a trailing 4/8-byte inline flag).
        let chain_payload_bytes: usize = if ops.len() >= 2 {
            ops[0].length as usize
        } else if ops.len() == 1 && !(ops[0].inline && (ops[0].length == 4 || ops[0].length == 8)) {
            ops[0].length as usize
        } else {
            0
        };

        for op in ops {
            let mr = g.mrs_by_rkey.get(&op.rkey).ok_or(libc::EFAULT)?.clone();
            if (mr.access & IBV_ACCESS_REMOTE_WRITE) == 0 {
                return Err(libc::EACCES);
            }
            let remote = op.remote_addr as usize;
            let len = op.length as usize;
            if remote < mr.addr || remote + len > mr.addr + mr.len {
                return Err(libc::EFAULT);
            }
            if !op.inline && op.lkey != 0 && len > 0 {
                let lmr = g.mrs_by_rkey.get(&op.lkey).ok_or(libc::EFAULT)?;
                let local = op.local_addr as usize;
                if local < lmr.addr || local + len > lmr.addr + lmr.len {
                    return Err(libc::EFAULT);
                }
            }
            if mr.is_region && op.inline && op.lkey == 0 {
                if len == 4 {
                    g.region_inline_4b_writes += 1;
                } else if len == 8 {
                    g.region_inline_8b_writes += 1;
                }
            }
            if len > 0 {
                // SAFETY: Both local source and registered remote MR are live pinned allocations
                // owned by the test harness for the duration of the mock cluster.
                unsafe {
                    if len == 4 && remote % 4 == 0 {
                        let val = std::ptr::read_unaligned(op.local_addr as *const u32);
                        (*(remote as *const AtomicU32)).store(val, Ordering::Release);
                    } else if len == 8 && remote % 8 == 0 {
                        let val = std::ptr::read_unaligned(op.local_addr as *const u64);
                        (*(remote as *const AtomicU64)).store(val, Ordering::Release);
                    } else {
                        std::ptr::copy_nonoverlapping(
                            op.local_addr as *const u8,
                            remote as *mut u8,
                            len,
                        );
                    }
                }
            }
            if op.signaled {
                if len == 0 {
                    g.zero_byte_signaled_writes += 1;
                }
                let entry = g.inflight_per_hca.entry(hca_id).or_insert(0);
                *entry += 1;
                let cur = *entry;
                let peak = g.peak_inflight_per_hca.entry(hca_id).or_insert(0);
                if cur > *peak {
                    *peak = cur;
                }
                let dst_peer = (op.wr_id & 0xff) as usize;
                let is_hairpin = g.hairpin_pairs.contains(&(src_rank, dst_peer));
                if is_hairpin {
                    let h_segs = g.hairpin_inflight_segs.entry(hca_id).or_insert(0);
                    *h_segs += 1;
                    let cur_segs = *h_segs;
                    let peak_segs = g.peak_hairpin_inflight_segs.entry(hca_id).or_insert(0);
                    if cur_segs > *peak_segs {
                        *peak_segs = cur_segs;
                    }
                    let h_bytes = g.hairpin_inflight_bytes.entry(hca_id).or_insert(0);
                    *h_bytes += chain_payload_bytes;
                    let cur_bytes = *h_bytes;
                    let peak_bytes = g.peak_hairpin_inflight_bytes.entry(hca_id).or_insert(0);
                    if cur_bytes > *peak_bytes {
                        *peak_bytes = cur_bytes;
                    }
                    if chain_payload_bytes > g.max_hairpin_seg_bytes {
                        g.max_hairpin_seg_bytes = chain_payload_bytes;
                    }
                }
                g.cqs.get_mut(&cq_id).unwrap().push_back(MockCompletion {
                    wc: WorkCompletion {
                        wr_id: op.wr_id,
                        status: IBV_WC_SUCCESS,
                        vendor_err: 0,
                    },
                    hca_id,
                    is_hairpin,
                    payload_bytes: chain_payload_bytes,
                });
            }
        }
        Ok(())
    }

    fn poll_cq(&self, cq: Self::CqHandle, out: &mut [WorkCompletion]) -> Result<usize, i32> {
        let mut g = self.inner.lock().unwrap();
        let max_release = if g.hold_completions {
            1.min(out.len())
        } else {
            out.len()
        };
        let mut drained = Vec::with_capacity(max_release);
        {
            let queue = g.cqs.get_mut(&cq).ok_or(libc::EINVAL)?;
            while drained.len() < max_release {
                let Some(comp) = queue.pop_front() else {
                    break;
                };
                out[drained.len()] = comp.wc;
                drained.push((comp.hca_id, comp.is_hairpin, comp.payload_bytes));
            }
        }
        for (hca_id, is_hairpin, payload_bytes) in &drained {
            if let Some(v) = g.inflight_per_hca.get_mut(hca_id) {
                *v = v.saturating_sub(1);
            }
            if *is_hairpin {
                if let Some(v) = g.hairpin_inflight_segs.get_mut(hca_id) {
                    *v = v.saturating_sub(1);
                }
                if let Some(v) = g.hairpin_inflight_bytes.get_mut(hca_id) {
                    *v = v.saturating_sub(*payload_bytes);
                }
            }
        }
        Ok(drained.len())
    }

    fn wc_status_str(&self, status: u32) -> String {
        if status == IBV_WC_SUCCESS {
            "success".into()
        } else {
            format!("err({status})")
        }
    }
}

struct AlignedRegion {
    ptr: *mut u8,
    layout: std::alloc::Layout,
    len: usize,
}

// SAFETY: Exclusively owned by `MockCluster` and freed only after proxies drop.
unsafe impl Send for AlignedRegion {}
unsafe impl Sync for AlignedRegion {}

impl AlignedRegion {
    fn new_zeroed(len: usize) -> Self {
        let layout = std::alloc::Layout::from_size_align(len.max(4096), 4096).unwrap();
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!ptr.is_null(), "aligned region allocation failed");
        Self { ptr, layout, len }
    }

    fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }
}

impl std::ops::Deref for AlignedRegion {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for AlignedRegion {
    fn drop(&mut self) {
        unsafe { std::alloc::dealloc(self.ptr, self.layout) };
    }
}

struct MockCluster {
    seq_abi: RoceSeqAbi,
    n_rail: usize,
    layout: RoceLayout,
    regions: Vec<AlignedRegion>,
    proxies: Vec<RoceProxy<MockVerbs>>,
    fabric: MockVerbs,
}

impl MockCluster {
    #[allow(clippy::too_many_arguments)]
    fn new(
        world: usize,
        n_rail: usize,
        slot_bytes: u64,
        pipe_bytes: u64,
        varlen_bytes: u64,
        ring_mode: Option<bool>, // None=mesh, Some(false)=closed ring, Some(true)=open chain
        hairpin_masks: Option<&[Vec<u8>]>,
        relay_plans: Option<&[Vec<i32>]>,
        hold_completions: bool,
    ) -> Self {
        Self::new_with_abi(
            RoceSeqAbi::V14U32,
            world,
            n_rail,
            slot_bytes,
            pipe_bytes,
            varlen_bytes,
            ring_mode,
            hairpin_masks,
            relay_plans,
            hold_completions,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_with_abi(
        seq_abi: RoceSeqAbi,
        world: usize,
        n_rail: usize,
        slot_bytes: u64,
        pipe_bytes: u64,
        varlen_bytes: u64,
        ring_mode: Option<bool>, // None=mesh, Some(false)=closed ring, Some(true)=open chain
        hairpin_masks: Option<&[Vec<u8>]>,
        relay_plans: Option<&[Vec<i32>]>,
        hold_completions: bool,
        initial_seq: u64,
    ) -> Self {
        Self::build(
            seq_abi,
            world,
            n_rail,
            slot_bytes,
            pipe_bytes,
            varlen_bytes,
            ring_mode,
            hairpin_masks,
            relay_plans,
            hold_completions,
            initial_seq,
            None,
        )
    }

    /// A two-rail mesh, ring or chain cluster with 4096-byte slots at `seq_abi`, with `probe`
    /// attached to rank 0 before start; the probe holds rank 0's proxy thread on its chosen idle
    /// iteration.
    fn new_with_probe(
        seq_abi: RoceSeqAbi,
        world: usize,
        ring_mode: Option<bool>,
        hairpin_masks: Option<&[Vec<u8>]>,
        probe: Arc<IdleProbe>,
    ) -> Self {
        Self::build(
            seq_abi,
            world,
            2,
            4096,
            0,
            0,
            ring_mode,
            hairpin_masks,
            None,
            false,
            0,
            Some(probe),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        seq_abi: RoceSeqAbi,
        world: usize,
        n_rail: usize,
        slot_bytes: u64,
        pipe_bytes: u64,
        varlen_bytes: u64,
        ring_mode: Option<bool>, // None=mesh, Some(false)=closed ring, Some(true)=open chain
        hairpin_masks: Option<&[Vec<u8>]>,
        relay_plans: Option<&[Vec<i32>]>,
        hold_completions: bool,
        initial_seq: u64,
        probe: Option<Arc<IdleProbe>>,
    ) -> Self {
        let layout =
            roce_layout_for_abi(seq_abi, world, slot_bytes, pipe_bytes, varlen_bytes).unwrap();
        let fabric = MockVerbs::new(hold_completions);
        if let Some(masks) = hairpin_masks {
            fabric.set_hairpin_masks(masks);
        }
        let mut regions: Vec<AlignedRegion> = (0..world)
            .map(|_| AlignedRegion::new_zeroed(layout.total_bytes as usize))
            .collect();
        let hca_names: Vec<&str> = (0..n_rail)
            .map(|k| if k == 0 { "mlx5_0" } else { "mlx5_1" })
            .collect();
        let gids = vec![3i32; n_rail];

        let mut proxies = Vec::with_capacity(world);
        for r in 0..world {
            fabric.set_current_rank(r);
            fabric.register_region_range(regions[r].as_ptr() as usize, layout.total_bytes as usize);
            let proxy = unsafe {
                RoceProxy::create_with_backend_and_abi(
                    fabric.clone(),
                    seq_abi,
                    world,
                    r,
                    &hca_names,
                    &gids,
                    0,
                    4,
                    regions[r].as_mut_ptr(),
                    layout.total_bytes,
                    slot_bytes,
                    pipe_bytes,
                    varlen_bytes,
                )
            }
            .unwrap();
            match ring_mode {
                Some(false) => proxy.enable_ring().unwrap(),
                Some(true) => proxy.enable_ring_open().unwrap(),
                None => {}
            }
            if let Some(masks) = hairpin_masks {
                proxy.set_hairpin_peers(&masks[r]).unwrap();
            }
            if let (0, Some(probe)) = (r, &probe) {
                proxy.set_idle_probe(Arc::clone(probe)).unwrap();
            }
            proxies.push(proxy);
        }

        let mut all_blobs = Vec::with_capacity(world * ROCE_BLOB_BYTES);
        for p in &proxies {
            all_blobs.extend_from_slice(&p.local_blob().unwrap());
        }
        let mut routes = vec![0i32; world * n_rail * 2];
        for p in 0..world {
            for k in 0..n_rail {
                routes[(p * n_rail + k) * 2] = k as i32;
                routes[(p * n_rail + k) * 2 + 1] = k as i32;
            }
        }
        for (r, p) in proxies.iter().enumerate() {
            p.connect(&all_blobs, &routes, n_rail).unwrap();
            if let Some(plans) = relay_plans {
                p.set_relay(&plans[r]).unwrap();
            }
            if initial_seq != 0 {
                unsafe {
                    let ctrl = regions[r].as_ptr().add(layout.ctrl_off as usize);
                    match seq_abi {
                        RoceSeqAbi::V14U32 => {
                            (&*(ctrl.add(CTRL_SEQ * 4) as *const AtomicU32))
                                .store(initial_seq as u32, Ordering::Release);
                        }
                        RoceSeqAbi::V15U64 | RoceSeqAbi::V16U64 => {
                            (&*(ctrl.add(CTRL15_SEQ) as *const AtomicU64))
                                .store(initial_seq, Ordering::Release);
                        }
                    }
                }
            }
            p.start().unwrap();
        }
        Self {
            seq_abi,
            n_rail,
            layout,
            regions,
            proxies,
            fabric,
        }
    }

    fn ctrl_word(&self, rank: usize, idx: usize) -> &AtomicU32 {
        assert_eq!(self.seq_abi, RoceSeqAbi::V14U32);
        unsafe {
            &*(self.regions[rank]
                .as_ptr()
                .add(self.layout.ctrl_off as usize) as *const AtomicU32)
                .add(idx)
        }
    }

    fn ctrl15_u64(&self, rank: usize, byte_off: usize) -> &AtomicU64 {
        assert!(matches!(self.seq_abi, RoceSeqAbi::V15U64 | RoceSeqAbi::V16U64));
        unsafe {
            &*(self.regions[rank]
                .as_ptr()
                .add(self.layout.ctrl_off as usize + byte_off) as *const AtomicU64)
        }
    }

    fn ctrl15_u32(&self, rank: usize, byte_off: usize) -> &AtomicU32 {
        assert!(matches!(self.seq_abi, RoceSeqAbi::V15U64 | RoceSeqAbi::V16U64));
        unsafe {
            &*(self.regions[rank]
                .as_ptr()
                .add(self.layout.ctrl_off as usize + byte_off) as *const AtomicU32)
        }
    }

    fn flag_word(&self, rank: usize, byte_off: u64) -> &AtomicU32 {
        unsafe { &*(self.regions[rank].as_ptr().add(byte_off as usize) as *const AtomicU32) }
    }

    fn flag_u64(&self, rank: usize, byte_off: u64) -> &AtomicU64 {
        unsafe { &*(self.regions[rank].as_ptr().add(byte_off as usize) as *const AtomicU64) }
    }

    fn wait_u32(&self, word: &AtomicU32, expected: u32, label: &str) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while word.load(Ordering::Acquire) != expected {
            for (r, p) in self.proxies.iter().enumerate() {
                assert!(!p.failed(), "rank {r} failed while waiting for {label}: {}", p.error());
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for {label} == {expected} (got {})",
                word.load(Ordering::Acquire)
            );
            std::thread::yield_now();
        }
    }

    fn wait_u64(&self, word: &AtomicU64, expected: u64, label: &str) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while word.load(Ordering::Acquire) != expected {
            for (r, p) in self.proxies.iter().enumerate() {
                assert!(!p.failed(), "rank {r} failed while waiting for {label}: {}", p.error());
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for {label} == {expected} (got {})",
                word.load(Ordering::Acquire)
            );
            std::thread::yield_now();
        }
    }
}

impl Drop for MockCluster {
    fn drop(&mut self) {
        for p in &self.proxies {
            p.stop();
        }
        // Drop proxies before `self.regions` drops so MRs deregister while regions are live.
        self.proxies.clear();
    }
}

#[test]
fn layout_and_blob_constants_match_abi_14_and_15() {
    assert_eq!(ROCE_ABI_VERSION_V14, 14);
    assert_eq!(super::abi::ROCE_ABI_VERSION_V15, 15);
    assert_eq!(ROCE_ABI_VERSION, 16);
    assert_eq!(ROCE_CTRL_BYTES_V14, 4096);
    assert_eq!(ROCE_CTRL_BYTES_V15, 8192);
    assert_eq!(ROCE_CTRL_BYTES, 8192);
    assert_eq!(ROCE_BLOB_BYTES, 2232);

    for abi in [9, 10, 11, 14] {
        let resolved = RoceSeqAbi::from_core_abi(abi).unwrap();
        assert_eq!(resolved, RoceSeqAbi::V14U32);
        assert_eq!(resolved.wire_abi(), 14);
        assert_eq!(resolved.ctrl_bytes(), 4096);
        assert_eq!(resolved.flag_bytes(), 4);
        assert_eq!(resolved.max_seq(), i32::MAX as u64);
    }
    let abi15 = RoceSeqAbi::from_core_abi(15).unwrap();
    assert_eq!(abi15, RoceSeqAbi::V15U64);
    assert_eq!(abi15.wire_abi(), 15);
    assert_eq!(abi15.ctrl_bytes(), 8192);
    assert_eq!(abi15.flag_bytes(), 8);
    assert_eq!(abi15.max_seq(), i64::MAX as u64);
    let abi16 = RoceSeqAbi::from_core_abi(16).unwrap();
    assert_eq!(abi16, RoceSeqAbi::V16U64);
    assert_eq!(abi16.wire_abi(), 16);
    assert_eq!(abi16.ctrl_bytes(), 8192);
    assert_eq!(abi16.flag_bytes(), 8);
    assert_eq!(abi16.max_seq(), i64::MAX as u64);
    for bad in [0, 8, 12, 13, 17, u32::MAX] {
        assert_eq!(RoceSeqAbi::from_core_abi(bad), None, "ABI {bad}");
    }

    assert!(roce_layout_for_abi(RoceSeqAbi::V15U64, 1, 4096, 0, 0).is_none());
    assert!(roce_layout_for_abi(RoceSeqAbi::V15U64, 17, 4096, 0, 0).is_none());
    assert!(roce_layout_for_abi(RoceSeqAbi::V15U64, 4, 0, 0, 0).is_none());
    assert!(roce_layout_for_abi(RoceSeqAbi::V15U64, 4, 4097, 0, 0).is_none());

    for (world, slot_bytes, pipe_bytes, varlen_bytes) in [
        (2, 4096, 0, 0),
        (4, 4096, 4096, 4096),
        (8, 2 << 20, 8 << 20, 1 << 20),
        (16, 4096, 16384, 0),
    ] {
        let l14 =
            roce_layout_for_abi(RoceSeqAbi::V14U32, world, slot_bytes, pipe_bytes, varlen_bytes)
                .unwrap();
        let l15 =
            roce_layout_for_abi(RoceSeqAbi::V15U64, world, slot_bytes, pipe_bytes, varlen_bytes)
                .unwrap();

        assert_eq!(l14.recv_off, 0);
        assert_eq!(l15.recv_off, l14.recv_off);
        assert_eq!(l15.flag_off, l14.flag_off);
        assert_eq!(l15.send_off, l14.send_off);
        assert_eq!(l15.ctrl_off, l14.ctrl_off);
        assert_eq!(l15.shard_cap, l14.shard_cap);
        assert_eq!(l14.pipe_send_off, l14.ctrl_off + 4096);
        assert_eq!(l15.pipe_send_off, l15.ctrl_off + 8192);
        assert_eq!(l15.pipe_send_off - l14.pipe_send_off, 4096);
        assert_eq!(l15.pipe_recv_off - l14.pipe_recv_off, 4096);
        assert_eq!(l15.pipe_flag_off - l14.pipe_flag_off, 4096);
        assert_eq!(l15.varlen_recv_off - l14.varlen_recv_off, 4096);
        assert_eq!(l15.varlen_flag_off - l14.varlen_flag_off, 4096);
        assert_eq!(l15.total_bytes - l14.total_bytes, 4096);
    }

    let mut blob = RoceBlob::default();
    blob.region_addr = 0xdead_beef_0000;
    blob.lanes = 4;
    blob.ring_window = 16;
    blob.qp_num[1][3][2] = 777;
    let roundtrip = RoceBlob::from_bytes(&blob.to_bytes()).unwrap();
    assert_eq!(roundtrip, blob);
}

#[test]
fn credit_transition_matrix_matches_protocol() {
    assert_eq!(credit_phases(KIND_ONESHOT, KIND_TWOSHOT), 0);
    assert_eq!(credit_phases(KIND_TWOSHOT, KIND_TWOSHOT), 0);
    assert_eq!(credit_phases(KIND_REDUCE_SCATTER, KIND_REDUCE_SCATTER), 1);
    assert_eq!(credit_phases(KIND_REDUCE_SCATTER, KIND_TWOSHOT), 1);
    assert_eq!(credit_phases(KIND_TWOSHOT, KIND_GATHER_SHARDS), 2);
    assert_eq!(credit_phases(KIND_GATHER_SHARDS, KIND_GATHER_SHARDS), 2);
    assert_eq!(credit_phases(KIND_TWOSHOT, KIND_RING_RS), 1);
    assert_eq!(credit_phases(KIND_TWOSHOT, KIND_RING_AG), 2);
    assert_eq!(credit_phases(KIND_RING_RSAG, KIND_TWOSHOT), 1);
}

#[test]
fn oneshot_mesh_and_cpu_ring_relay_deliver_exact_bytes() {
    for ring_mode in [None, Some(false), Some(true)] {
        let cluster = MockCluster::new(4, 2, 4096, 0, 0, ring_mode, None, None, false);
        let seq = 1u32;
        let slot = (seq & 1) as usize;
        let nbytes = 256u32;

        // Stage distinct patterns in each rank's send[slot], then ring the doorbell.
        for r in 0..4 {
            let send_off = cluster.layout.send_off as usize + slot * 4096;
            for i in 0..(nbytes as usize) {
                unsafe {
                    *cluster.regions[r].as_ptr().add(send_off + i).cast_mut() =
                        ((r * 41 + i) & 0xff) as u8;
                }
            }
            cluster
                .ctrl_word(r, CTRL_SLOT_NBYTES + slot)
                .store(nbytes, Ordering::Relaxed);
            cluster
                .ctrl_word(r, CTRL_SLOT_KIND + slot)
                .store(KIND_ONESHOT, Ordering::Relaxed);
            cluster.ctrl_word(r, CTRL_SEQ).store(seq, Ordering::Release);
        }

        // Verify every rank receives every peer's payload and both rail flags.
        for dst in 0..4 {
            for src in 0..4 {
                if src == dst {
                    continue;
                }
                let flag_base = cluster.layout.flag_off
                    + ((src * ROCE_SLOTS + slot) * cluster.n_rail) as u64 * ROCE_FLAG_STRIDE;
                for k in 0..cluster.n_rail {
                    cluster.wait_u32(
                        cluster.flag_word(dst, flag_base + k as u64 * ROCE_FLAG_STRIDE),
                        seq,
                        &format!("oneshot mode={ring_mode:?} dst={dst} src={src} rail={k}"),
                    );
                }
                let recv_off = cluster.layout.recv_off as usize + (src * ROCE_SLOTS + slot) * 4096;
                for i in 0..(nbytes as usize) {
                    let got = cluster.regions[dst][recv_off + i];
                    let expected = ((src * 41 + i) & 0xff) as u8;
                    assert_eq!(got, expected, "mismatch mode={ring_mode:?} dst={dst} src={src} byte={i}");
                }
            }
        }
        if ring_mode.is_some() {
            let total_relayed: u64 = cluster.proxies.iter().map(|p| p.stat(3)).sum();
            assert!(total_relayed > 0, "expected CPU ring relay forwards for {ring_mode:?}");
        }
    }
}

#[test]
fn hairpin_pacing_bounds_per_hca_inflight_segments_below_128kib() {
    // 4-rank open chain where rank 0 reaches peers 2 and 3 via intermediate NIC hairpinning
    // on the same egress HCAs. An over-budget 512 KiB one-shot write must stay <= 2 segments
    // (128 KiB) in flight per egress HCA.
    let masks = vec![
        vec![0, 0, 1, 1],
        vec![0, 0, 0, 1],
        vec![1, 0, 0, 0],
        vec![1, 1, 0, 0],
    ];
    let slot_bytes = 512 * 1024;
    let cluster = MockCluster::new(4, 2, slot_bytes, 0, 0, None, Some(&masks), None, true);
    let seq = 1u32;
    let slot = 1usize;
    let nbytes = 512 * 1024u32;

    for r in 0..4 {
        let send_off = cluster.layout.send_off as usize + slot * slot_bytes as usize;
        for i in 0..(nbytes as usize) {
            unsafe {
                *cluster.regions[r].as_ptr().add(send_off + i).cast_mut() =
                    ((r * 17 + i) & 0xff) as u8;
            }
        }
        cluster
            .ctrl_word(r, CTRL_SLOT_NBYTES + slot)
            .store(nbytes, Ordering::Relaxed);
        cluster
            .ctrl_word(r, CTRL_SLOT_KIND + slot)
            .store(KIND_ONESHOT, Ordering::Relaxed);
        cluster.ctrl_word(r, CTRL_SEQ).store(seq, Ordering::Release);
    }

    for dst in 0..4 {
        for src in 0..4 {
            if src == dst {
                continue;
            }
            let flag_base = cluster.layout.flag_off
                + ((src * ROCE_SLOTS + slot) * cluster.n_rail) as u64 * ROCE_FLAG_STRIDE;
            for k in 0..cluster.n_rail {
                cluster.wait_u32(
                    cluster.flag_word(dst, flag_base + k as u64 * ROCE_FLAG_STRIDE),
                    seq,
                    &format!("hairpin dst={dst} src={src} rail={k}"),
                );
            }
        }
    }
    // Check that each 256 KiB rail stripe was sub-segmented into <= 64 KiB paced writes.
    assert!(
        cluster.fabric.total_posted_ops() > 4 * 3 * 2 * 2,
        "expected sub-segmented 64 KiB hairpin writes"
    );
    // For rank 0, peers 1 (1-hop unpaced) runs pass 0, then peers 2 and 3 (multi-hop paced)
    // run pass 1 bounded by HAIRPIN_MAX_INFLIGHT_SEGS + unpaced pass-0 drain. Verify bytes intact.
    let recv_off = cluster.layout.recv_off as usize + (0 * ROCE_SLOTS + slot) * slot_bytes as usize;
    for i in [0, 65535, 65536, 262143, 262144, (nbytes as usize) - 1] {
        assert_eq!(cluster.regions[3][recv_off + i], (i & 0xff) as u8);
    }
    assert!(
        cluster.fabric.peak_inflight() > 0,
        "expected tracked in-flight signaled WRs in mock fabric"
    );
    let peak_hairpin_segs = cluster.fabric.peak_hairpin_inflight_segs();
    let peak_hairpin_bytes = cluster.fabric.peak_hairpin_inflight_bytes();
    let max_hairpin_seg = cluster.fabric.max_hairpin_seg_bytes();
    assert!(
        peak_hairpin_segs > 0 && peak_hairpin_segs <= HAIRPIN_MAX_INFLIGHT_SEGS as usize,
        "per-egress-HCA peak in-flight hairpin segments {peak_hairpin_segs} exceeded cap {}",
        HAIRPIN_MAX_INFLIGHT_SEGS
    );
    assert!(
        peak_hairpin_bytes > 0
            && peak_hairpin_bytes <= (HAIRPIN_SEG_BYTES * HAIRPIN_MAX_INFLIGHT_SEGS) as usize,
        "per-egress-HCA peak in-flight hairpin bytes {peak_hairpin_bytes} exceeded 128 KiB cap"
    );
    assert!(
        max_hairpin_seg > 0 && max_hairpin_seg <= HAIRPIN_SEG_BYTES as usize,
        "hairpin segment size {max_hairpin_seg} exceeded 64 KiB cap"
    );
    assert_eq!(HAIRPIN_SEG_BYTES * HAIRPIN_MAX_INFLIGHT_SEGS, 128 * 1024);
}

#[test]
fn pipelined_twoshot_credit_transitions_and_allgather_relay_work_end_to_end() {
    // Paired-cable all-gather relay for 4 ranks: pairs (0,1) and (2,3).
    // Rank 0 sends directly to 1 and 2; rank 2 forwards 0's AG chunks to 3.
    let relay_plans = vec![
        vec![-1, -1, -1, 2, -1, -1, 1, -1], // rank 0: via[3]=2, forward 2->1
        vec![-1, -1, 3, -1, -1, -1, -1, 0], // rank 1: via[2]=3, forward 3->0
        vec![-1, 0, -1, -1, 3, -1, -1, -1], // rank 2: via[1]=0, forward 0->3
        vec![1, -1, -1, -1, -1, 2, -1, -1], // rank 3: via[0]=1, forward 1->2
    ];
    let cluster = MockCluster::new(4, 2, 4096, 8192, 4096, None, None, Some(&relay_plans), false);

    // Op 1: KIND_REDUCE_SCATTER, Op 2: KIND_REDUCE_SCATTER (triggers CREDIT_RS),
    // Op 3: KIND_GATHER_SHARDS, Op 4: KIND_GATHER_SHARDS (triggers CREDIT_AG + relay forwarding).
    let ops = [
        (1u32, KIND_REDUCE_SCATTER),
        (2u32, KIND_REDUCE_SCATTER),
        (3u32, KIND_GATHER_SHARDS),
        (4u32, KIND_GATHER_SHARDS),
    ];
    let nbytes = 4096u32;
    let total_packs = nbytes / 16; // 256 packs -> 64 packs per shard
    let chunk_packs = 32u32;
    let chunks = 2u32;

    for &(seq, kind) in &ops {
        let slot = (seq & 1) as usize;
        for r in 0..4 {
            let ps_off = cluster.layout.pipe_send_off as usize;
            for i in 0..(nbytes as usize) {
                unsafe {
                    *cluster.regions[r].as_ptr().add(ps_off + i).cast_mut() =
                        ((seq as usize * 13 + r * 31 + i) & 0xff) as u8;
                }
            }
            cluster
                .ctrl_word(r, CTRL_SLOT_NBYTES + slot)
                .store(nbytes, Ordering::Relaxed);
            cluster
                .ctrl_word(r, CTRL_SLOT_KIND + slot)
                .store(kind, Ordering::Relaxed);
            cluster
                .ctrl_word(r, CTRL_SLOT_CHUNK_PACKS + slot)
                .store(chunk_packs, Ordering::Relaxed);
            cluster
                .ctrl_word(r, CTRL_SLOT_CHUNKS + slot)
                .store(chunks, Ordering::Relaxed);
            for c in 0..chunks as usize {
                if kind == KIND_REDUCE_SCATTER || kind == KIND_TWOSHOT {
                    cluster
                        .ctrl_word(r, CTRL_READY_RS + c)
                        .store(seq, Ordering::Release);
                }
                if kind == KIND_GATHER_SHARDS || kind == KIND_TWOSHOT {
                    cluster
                        .ctrl_word(r, CTRL_READY_AG + c)
                        .store(seq, Ordering::Release);
                }
            }
            cluster.ctrl_word(r, CTRL_SEQ).store(seq, Ordering::Release);
        }
        for r in 0..4 {
            cluster.wait_u32(
                cluster.ctrl_word(r, CTRL_PIPE_DONE),
                seq,
                &format!("pipe_done rank={r} seq={seq} kind={kind}"),
            );
        }
        assert_eq!(total_packs / 4, chunk_packs * chunks);
    }

    let relayed: u64 = cluster.proxies.iter().map(|p| p.stat(5)).sum();
    assert!(relayed > 0, "expected all-gather relay forwards across paired cables");
    assert!(cluster.proxies.iter().all(|p| p.stat(6) == 1));
}

#[test]
fn ring2_and_1hop_closed_ring_collectives_deliver_all_shards() {
    let cluster = MockCluster::new(4, 2, 4096, 8192, 0, Some(false), None, None, false);

    // 1. Two-step 4-rank closed ring (KIND_RING2_STEP1 & KIND_RING2_STEP2).
    for (seq, kind) in [(1u32, KIND_RING2_STEP1), (2u32, KIND_RING2_STEP2)] {
        let slot = (seq & 1) as usize;
        let nbytes = 512u32;
        for r in 0..4 {
            let send_off = cluster.layout.send_off as usize + slot * 4096;
            for i in 0..(nbytes as usize) {
                unsafe {
                    *cluster.regions[r].as_ptr().add(send_off + i).cast_mut() =
                        ((seq as usize + r * 7 + i) & 0xff) as u8;
                }
            }
            cluster
                .ctrl_word(r, CTRL_SLOT_NBYTES + slot)
                .store(nbytes, Ordering::Relaxed);
            cluster
                .ctrl_word(r, CTRL_SLOT_KIND + slot)
                .store(kind, Ordering::Relaxed);
            cluster.ctrl_word(r, CTRL_SEQ).store(seq, Ordering::Release);
        }
        for dst in 0..4 {
            for nb in [(dst + 1) & 3, (dst + 3) & 3] {
                let flag_base = cluster.layout.flag_off
                    + ((nb * ROCE_SLOTS + slot) * cluster.n_rail) as u64 * ROCE_FLAG_STRIDE;
                for k in 0..cluster.n_rail {
                    cluster.wait_u32(
                        cluster.flag_word(dst, flag_base + k as u64 * ROCE_FLAG_STRIDE),
                        seq,
                        &format!("ring2 seq={seq} dst={dst} nb={nb} rail={k}"),
                    );
                }
            }
        }
    }

    // 2. 1-hop bidirectional closed-ring RS, AG, and fused RSAG (op kinds 7, 8, 9).
    let nbytes = 4096u32; // 256 packs -> 128 per dir -> 32 per shard -> 2 chunks of 16 packs
    let chunk_packs = 16u32;
    let chunks = 2u32;
    for (seq, kind) in [(3u32, KIND_RING_RS), (4u32, KIND_RING_AG), (5u32, KIND_RING_RSAG)] {
        let slot = (seq & 1) as usize;
        for r in 0..4 {
            cluster
                .ctrl_word(r, CTRL_SLOT_NBYTES + slot)
                .store(nbytes, Ordering::Relaxed);
            cluster
                .ctrl_word(r, CTRL_SLOT_KIND + slot)
                .store(kind, Ordering::Relaxed);
            cluster
                .ctrl_word(r, CTRL_SLOT_CHUNK_PACKS + slot)
                .store(chunk_packs, Ordering::Relaxed);
            cluster
                .ctrl_word(r, CTRL_SLOT_CHUNKS + slot)
                .store(chunks, Ordering::Relaxed);
            if kind == KIND_RING_RS || kind == KIND_RING_RSAG {
                for word in 0..(3 * chunks as usize) {
                    cluster
                        .ctrl_word(r, CTRL_READY_RS + word)
                        .store(seq, Ordering::Release);
                }
            }
            if kind == KIND_RING_AG || kind == KIND_RING_RSAG {
                for c in 0..chunks as usize {
                    cluster
                        .ctrl_word(r, CTRL_READY_AG + c)
                        .store(seq, Ordering::Release);
                }
            }
            cluster.ctrl_word(r, CTRL_SEQ).store(seq, Ordering::Release);
        }
        for r in 0..4 {
            cluster.wait_u32(
                cluster.ctrl_word(r, CTRL_PIPE_DONE),
                seq,
                &format!("ring_bidir rank={r} seq={seq} kind={kind}"),
            );
        }
        // Verify final AG flags landed on both directions for AG/RSAG.
        if kind == KIND_RING_AG || kind == KIND_RING_RSAG {
            for r in 0..4 {
                for dir in 0..2 {
                    let flag_row = 4 + dir;
                    let last_flag_idx = (2 * chunks as usize) + (chunks as usize - 1);
                    let flag_off = cluster.layout.pipe_flag_off
                        + (((flag_row * ROCE_MAX_CHUNKS + last_flag_idx) * cluster.n_rail) as u64)
                            * ROCE_FLAG_STRIDE;
                    for k in 0..cluster.n_rail {
                        assert_eq!(
                            cluster
                                .flag_word(r, flag_off + k as u64 * ROCE_FLAG_STRIDE)
                                .load(Ordering::Acquire),
                            seq
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn varlen_allgather_handles_nonzero_and_empty_contributions() {
    let cluster = MockCluster::new(4, 2, 4096, 0, 4096, None, None, None, false);
    let seq = 1u32;
    let slot = 1usize;
    let chunk_packs = 16u32;

    // Ranks 0, 1, 2 send 512 B (2 chunks); rank 3 sends 0 B (1 empty flag chunk).
    for r in 0..4 {
        let nbytes = if r == 3 { 0u32 } else { 512u32 };
        let chunks = if r == 3 { 1u32 } else { 2u32 };
        let row_off =
            cluster.layout.varlen_recv_off as usize + (slot * 4 + r) * 4096;
        for i in 0..(nbytes as usize) {
            unsafe {
                *cluster.regions[r].as_ptr().add(row_off + i).cast_mut() =
                    ((r * 53 + i) & 0xff) as u8;
            }
        }
        cluster
            .ctrl_word(r, CTRL_SLOT_NBYTES + slot)
            .store(nbytes, Ordering::Relaxed);
        cluster
            .ctrl_word(r, CTRL_SLOT_KIND + slot)
            .store(KIND_VARLEN, Ordering::Relaxed);
        cluster
            .ctrl_word(r, CTRL_SLOT_CHUNK_PACKS + slot)
            .store(chunk_packs, Ordering::Relaxed);
        cluster
            .ctrl_word(r, CTRL_SLOT_CHUNKS + slot)
            .store(chunks, Ordering::Relaxed);
        for c in 0..chunks as usize {
            cluster
                .ctrl_word(r, CTRL_READY_VL + c)
                .store(seq, Ordering::Release);
        }
        cluster.ctrl_word(r, CTRL_SEQ).store(seq, Ordering::Release);
    }

    for dst in 0..4 {
        for src in 0..4 {
            if src == dst {
                continue;
            }
            let chunks = if src == 3 { 1usize } else { 2usize };
            for c in 0..chunks {
                let flag_off = cluster.layout.varlen_flag_off
                    + ((((slot * 4 + src) * ROCE_VARLEN_MAX_CHUNKS + c) * cluster.n_rail) as u64)
                        * ROCE_FLAG_STRIDE;
                for k in 0..cluster.n_rail {
                    cluster.wait_u32(
                        cluster.flag_word(dst, flag_off + k as u64 * ROCE_FLAG_STRIDE),
                        seq,
                        &format!("varlen dst={dst} src={src} chunk={c} rail={k}"),
                    );
                }
            }
            if src != 3 {
                let row_off =
                    cluster.layout.varlen_recv_off as usize + (slot * 4 + src) * 4096;
                for i in 0..512 {
                    assert_eq!(cluster.regions[dst][row_off + i], ((src * 53 + i) & 0xff) as u8);
                }
            }
        }
    }
}

#[test]
fn peer_commit_precedes_rank_zero_doorbell_launch_across_barrier() {
    // Multi-thread CPU barrier test verifying rank-zero doorbell submission happens
    // strictly after peer commit publication across a cross-rank Barrier.
    let cluster = Arc::new(MockCluster::new(2, 2, 4096, 0, 0, None, None, None, false));
    let barrier = Arc::new(Barrier::new(2));
    let peer_committed = Arc::new(AtomicUsize::new(0));
    let rank0_observed_commit = Arc::new(AtomicUsize::new(0));

    let c_peer = Arc::clone(&cluster);
    let b_peer = Arc::clone(&barrier);
    let committed_peer = Arc::clone(&peer_committed);
    let peer_thread = std::thread::spawn(move || {
        // Peer publishes commit first, then releases the cross-rank barrier before launching op 1.
        committed_peer.store(1, Ordering::Release);
        b_peer.wait();
        c_peer.ctrl_word(1, CTRL_SLOT_NBYTES + 1).store(64, Ordering::Relaxed);
        c_peer.ctrl_word(1, CTRL_SLOT_KIND + 1).store(KIND_ONESHOT, Ordering::Relaxed);
        c_peer.ctrl_word(1, CTRL_SEQ).store(1, Ordering::Release);
    });

    barrier.wait();
    rank0_observed_commit.store(peer_committed.load(Ordering::Acquire), Ordering::Release);
    cluster.ctrl_word(0, CTRL_SLOT_NBYTES + 1).store(64, Ordering::Relaxed);
    cluster.ctrl_word(0, CTRL_SLOT_KIND + 1).store(KIND_ONESHOT, Ordering::Relaxed);
    cluster.ctrl_word(0, CTRL_SEQ).store(1, Ordering::Release);

    peer_thread.join().unwrap();
    assert_eq!(rank0_observed_commit.load(Ordering::Acquire), 1);

    for (dst, src) in [(0usize, 1usize), (1usize, 0usize)] {
        let flag_base = cluster.layout.flag_off
            + ((src * ROCE_SLOTS + 1) * cluster.n_rail) as u64 * ROCE_FLAG_STRIDE;
        for k in 0..cluster.n_rail {
            cluster.wait_u32(
                cluster.flag_word(dst, flag_base + k as u64 * ROCE_FLAG_STRIDE),
                1,
                "barrier oneshot",
            );
        }
    }
}

#[test]
fn enable_ring_partial_reg_mr_failure_deregisters_before_free() {
    let layout = roce_layout_for_abi(RoceSeqAbi::V15U64, 4, 4096, 0, 0).unwrap();
    let fabric = MockVerbs::new(false);
    let mut region = AlignedRegion::new_zeroed(layout.total_bytes as usize);
    let hca_names = ["mlx5_0", "mlx5_1"];
    let gids = [3i32, 3i32];

    let proxy = unsafe {
        RoceProxy::create_with_backend(
            fabric.clone(),
            4,
            0,
            &hca_names,
            &gids,
            0,
            4,
            region.as_mut_ptr(),
            layout.total_bytes,
            4096,
            0,
            0,
        )
    }
    .unwrap();
    // Main region registers 3 MRs per HCA (local, recv, credit; no tail when pipe/varlen are 0).
    assert_eq!(fabric.active_mr_count(), 6);
    assert_eq!(fabric.dereg_mr_calls(), 0);

    // Fail the 10th reg_mr call (HCA 1's ring remote MR during enable_ring) after HCA 0's
    // two ring MRs (calls 7, 8) and HCA 1's ring local MR (call 9) succeed.
    fabric.set_fail_reg_mr_on_call(Some(10));
    let err = proxy.enable_ring().unwrap_err();
    assert!(err.contains("register ring mailboxes"), "{err}");
    // All 3 partial ring MRs must have been deregistered immediately before returning Err.
    assert_eq!(fabric.active_mr_count(), 6);
    assert_eq!(fabric.dereg_mr_calls(), 3);

    // Clear fault injection and verify retry with enable_ring_open succeeds atomically
    // and sets the open-ring endpoint peer count (1 for rank 0 of 4) without leaking MRs.
    fabric.set_fail_reg_mr_on_call(None);
    proxy.enable_ring_open().unwrap();
    assert_eq!(fabric.active_mr_count(), 10);
    assert_eq!(proxy.stat(4), 1);

    drop(proxy);
    assert_eq!(fabric.active_mr_count(), 0);
    assert_eq!(fabric.dereg_mr_calls(), 13);
}

#[test]
fn pause_drain_reset_resume_supports_multiple_rollovers_across_mesh_ring_and_chain() {
    for ring_mode in [None, Some(false), Some(true)] {
        let cluster = MockCluster::new(4, 2, 4096, 8192, 4096, ring_mode, None, None, true);

        for cycle in 0..3usize {
            // Op 1: KIND_ONESHOT
            let seq = 1u32;
            let slot = (seq & 1) as usize;
            let nbytes = 256u32;
            for r in 0..4 {
                let send_off = cluster.layout.send_off as usize + slot * 4096;
                for i in 0..(nbytes as usize) {
                    unsafe {
                        *cluster.regions[r].as_ptr().add(send_off + i).cast_mut() =
                            ((cycle * 73 + r * 41 + i) & 0xff) as u8;
                    }
                }
                cluster
                    .ctrl_word(r, CTRL_SLOT_NBYTES + slot)
                    .store(nbytes, Ordering::Relaxed);
                cluster
                    .ctrl_word(r, CTRL_SLOT_KIND + slot)
                    .store(KIND_ONESHOT, Ordering::Relaxed);
                cluster.ctrl_word(r, CTRL_SEQ).store(seq, Ordering::Release);
            }
            for dst in 0..4 {
                for src in 0..4 {
                    if src == dst {
                        continue;
                    }
                    let flag_base = cluster.layout.flag_off
                        + ((src * ROCE_SLOTS + slot) * cluster.n_rail) as u64 * ROCE_FLAG_STRIDE;
                    for k in 0..cluster.n_rail {
                        cluster.wait_u32(
                            cluster.flag_word(dst, flag_base + k as u64 * ROCE_FLAG_STRIDE),
                            seq,
                            &format!("rollover oneshot mode={ring_mode:?} cycle={cycle} dst={dst} src={src} rail={k}"),
                        );
                    }
                    let recv_off = cluster.layout.recv_off as usize + (src * ROCE_SLOTS + slot) * 4096;
                    for i in 0..(nbytes as usize) {
                        assert_eq!(
                            cluster.regions[dst][recv_off + i],
                            ((cycle * 73 + src * 41 + i) & 0xff) as u8
                        );
                    }
                }
            }

            // Op 2: KIND_TWOSHOT (exercises pipe_flag_off zeroing across rollovers)
            let seq = 2u32;
            let slot = (seq & 1) as usize;
            let pipe_nbytes = 4096u32;
            let chunk_packs = 32u32;
            let chunks = 2u32;
            for r in 0..4 {
                cluster
                    .ctrl_word(r, CTRL_SLOT_NBYTES + slot)
                    .store(pipe_nbytes, Ordering::Relaxed);
                cluster
                    .ctrl_word(r, CTRL_SLOT_KIND + slot)
                    .store(KIND_TWOSHOT, Ordering::Relaxed);
                cluster
                    .ctrl_word(r, CTRL_SLOT_CHUNK_PACKS + slot)
                    .store(chunk_packs, Ordering::Relaxed);
                cluster
                    .ctrl_word(r, CTRL_SLOT_CHUNKS + slot)
                    .store(chunks, Ordering::Relaxed);
                for c in 0..chunks as usize {
                    cluster
                        .ctrl_word(r, CTRL_READY_RS + c)
                        .store(seq, Ordering::Release);
                    cluster
                        .ctrl_word(r, CTRL_READY_AG + c)
                        .store(seq, Ordering::Release);
                }
                cluster.ctrl_word(r, CTRL_SEQ).store(seq, Ordering::Release);
            }
            for r in 0..4 {
                cluster.wait_u32(
                    cluster.ctrl_word(r, CTRL_PIPE_DONE),
                    seq,
                    &format!("rollover twoshot mode={ring_mode:?} cycle={cycle} rank={r}"),
                );
            }
            for dst in 0..4 {
                for src in 0..4 {
                    if src == dst {
                        continue;
                    }
                    for phase in 0..2usize {
                        for c in 0..chunks as usize {
                            let flag_off = cluster.layout.pipe_flag_off
                                + ((((phase * 4 + src) * ROCE_MAX_CHUNKS + c) * cluster.n_rail)
                                    as u64)
                                    * ROCE_FLAG_STRIDE;
                            for k in 0..cluster.n_rail {
                                cluster.wait_u32(
                                    cluster.flag_word(dst, flag_off + k as u64 * ROCE_FLAG_STRIDE),
                                    seq,
                                    &format!(
                                        "rollover twoshot flag mode={ring_mode:?} cycle={cycle} dst={dst} src={src} phase={phase} chunk={c} rail={k}"
                                    ),
                                );
                            }
                        }
                    }
                }
            }

            // Op 3: KIND_VARLEN (exercises varlen_flag_off zeroing across rollovers)
            let seq = 3u32;
            let slot = (seq & 1) as usize;
            let vl_nbytes = 256u32;
            let vl_chunk_packs = 16u32;
            let vl_chunks = 1u32;
            for r in 0..4 {
                let row_off =
                    cluster.layout.varlen_recv_off as usize + (slot * 4 + r) * 4096;
                for i in 0..(vl_nbytes as usize) {
                    unsafe {
                        *cluster.regions[r].as_ptr().add(row_off + i).cast_mut() =
                            ((cycle * 29 + r * 53 + i) & 0xff) as u8;
                    }
                }
                cluster
                    .ctrl_word(r, CTRL_SLOT_NBYTES + slot)
                    .store(vl_nbytes, Ordering::Relaxed);
                cluster
                    .ctrl_word(r, CTRL_SLOT_KIND + slot)
                    .store(KIND_VARLEN, Ordering::Relaxed);
                cluster
                    .ctrl_word(r, CTRL_SLOT_CHUNK_PACKS + slot)
                    .store(vl_chunk_packs, Ordering::Relaxed);
                cluster
                    .ctrl_word(r, CTRL_SLOT_CHUNKS + slot)
                    .store(vl_chunks, Ordering::Relaxed);
                cluster
                    .ctrl_word(r, CTRL_READY_VL)
                    .store(seq, Ordering::Release);
                cluster.ctrl_word(r, CTRL_SEQ).store(seq, Ordering::Release);
            }
            for dst in 0..4 {
                for src in 0..4 {
                    if src == dst {
                        continue;
                    }
                    let flag_off = cluster.layout.varlen_flag_off
                        + ((((slot * 4 + src) * ROCE_VARLEN_MAX_CHUNKS) * cluster.n_rail) as u64)
                            * ROCE_FLAG_STRIDE;
                    for k in 0..cluster.n_rail {
                        cluster.wait_u32(
                            cluster.flag_word(dst, flag_off + k as u64 * ROCE_FLAG_STRIDE),
                            seq,
                            &format!("rollover varlen mode={ring_mode:?} cycle={cycle} dst={dst} src={src} rail={k}"),
                        );
                    }
                }
            }

            // Barrier 1: pause and drain all ranks concurrently so multi-hop ring ACKs complete.
            std::thread::scope(|s| {
                for p in &cluster.proxies {
                    s.spawn(move || p.pause_and_drain().unwrap());
                }
            });
            for p in &cluster.proxies {
                assert!(!p.failed());
                assert_eq!(p.stat(2), 3);
            }

            // Barrier 2: reset control/flag slices and resume all proxies.
            for p in &cluster.proxies {
                p.reset_and_resume().unwrap();
            }
            for r in 0..4 {
                assert_eq!(cluster.proxies[r].stat(2), 0);
                assert_eq!(cluster.ctrl_word(r, CTRL_SEQ).load(Ordering::Acquire), 0);
                assert_eq!(cluster.ctrl_word(r, CTRL_PIPE_DONE).load(Ordering::Acquire), 0);
                let flag_base = cluster.layout.flag_off;
                assert_eq!(cluster.flag_word(r, flag_base).load(Ordering::Acquire), 0);
                assert_eq!(
                    cluster.flag_word(r, cluster.layout.pipe_flag_off).load(Ordering::Acquire),
                    0
                );
                assert_eq!(
                    cluster.flag_word(r, cluster.layout.varlen_flag_off).load(Ordering::Acquire),
                    0
                );
            }
        }
    }
}

#[test]
fn pause_and_drain_flushes_unsignaled_ring2_wrs_mid_and_full_stride() {
    let cluster = MockCluster::new(4, 2, 4096, 8192, 0, Some(false), None, None, true);

    let run_ring2_ops = |count: u32, tag: u8| {
        for seq in 1..=count {
            let kind = if (seq & 1) == 1 {
                KIND_RING2_STEP1
            } else {
                KIND_RING2_STEP2
            };
            let slot = (seq & 1) as usize;
            let nbytes = 512u32;
            for r in 0..4 {
                let send_off = cluster.layout.send_off as usize + slot * 4096;
                for i in 0..(nbytes as usize) {
                    unsafe {
                        *cluster.regions[r].as_ptr().add(send_off + i).cast_mut() =
                            ((tag as usize + seq as usize + r * 7 + i) & 0xff) as u8;
                    }
                }
                cluster
                    .ctrl_word(r, CTRL_SLOT_NBYTES + slot)
                    .store(nbytes, Ordering::Relaxed);
                cluster
                    .ctrl_word(r, CTRL_SLOT_KIND + slot)
                    .store(kind, Ordering::Relaxed);
                cluster.ctrl_word(r, CTRL_SEQ).store(seq, Ordering::Release);
            }
            for dst in 0..4 {
                for nb in [(dst + 1) & 3, (dst + 3) & 3] {
                    let flag_base = cluster.layout.flag_off
                        + ((nb * ROCE_SLOTS + slot) * cluster.n_rail) as u64 * ROCE_FLAG_STRIDE;
                    for k in 0..cluster.n_rail {
                        cluster.wait_u32(
                            cluster.flag_word(dst, flag_base + k as u64 * ROCE_FLAG_STRIDE),
                            seq,
                            &format!("ring2 flush tag={tag} seq={seq} dst={dst} nb={nb} rail={k}"),
                        );
                    }
                }
            }
        }
    };

    // Case A: mid-stride (2 ops -> 1 unsignaled WR on every neighbor/rail).
    run_ring2_ops(2, 1);
    assert_eq!(cluster.fabric.zero_byte_signaled_writes(), 0);
    std::thread::scope(|s| {
        for p in &cluster.proxies {
            s.spawn(move || p.pause_and_drain().unwrap());
        }
    });
    // 4 ranks * 2 neighbors * 2 rails = 16 zero-byte signaled flush writes.
    assert_eq!(cluster.fabric.zero_byte_signaled_writes(), 4 * 2 * 2);
    for p in &cluster.proxies {
        p.reset_and_resume().unwrap();
    }

    // Case B: exact RING2_SIGNAL_STRIDE (16 ops -> ring2_unsignaled wraps back to 0 while
    // 15 unsignaled WRs remain unretired on every neighbor/rail).
    run_ring2_ops(RING2_SIGNAL_STRIDE as u32, 2);
    let before = cluster.fabric.zero_byte_signaled_writes();
    std::thread::scope(|s| {
        for p in &cluster.proxies {
            s.spawn(move || p.pause_and_drain().unwrap());
        }
    });
    assert_eq!(cluster.fabric.zero_byte_signaled_writes() - before, 4 * 2 * 2);
    for p in &cluster.proxies {
        p.reset_and_resume().unwrap();
    }

    // Post-rollover ring2 op at seq = 1 delivers exact bytes.
    run_ring2_ops(1, 3);
    let recv_off = cluster.layout.recv_off as usize + (1 * ROCE_SLOTS + 1) * 4096;
    // Rank 1's low half goes to its CCW neighbor (rank 0) on step 1 (odd rank -> pick_cw=false).
    assert_eq!(cluster.regions[0][recv_off], ((3 + 1 + 7) & 0xff) as u8);
}

#[test]
fn pause_and_drain_rejects_ctrl_error_unprocessed_doorbell_and_failed_proxy() {
    // 1. Latched CTRL_ERROR fails pause_and_drain and poisons subsequent reset_and_resume.
    {
        let cluster = MockCluster::new(2, 1, 4096, 0, 0, None, None, None, false);
        cluster.ctrl_word(0, CTRL_ERROR).store(7, Ordering::Release);
        let err = cluster.proxies[0].pause_and_drain().unwrap_err();
        assert!(err.contains("seq 7"), "{err}");
        assert!(cluster.proxies[0].failed());
        assert!(cluster.proxies[0].reset_and_resume().is_err());
    }

    // 2. Unprocessed doorbell (CTRL_SEQ != last_seq) fails pause_and_drain.
    {
        let cluster = MockCluster::new(2, 1, 4096, 0, 0, None, None, None, false);
        cluster.proxies[0].stop();
        cluster.ctrl_word(0, CTRL_SEQ).store(1, Ordering::Release);
        let err = cluster.proxies[0].pause_and_drain().unwrap_err();
        assert!(err.contains("unprocessed doorbell"), "{err}");
        assert!(cluster.proxies[0].failed());
    }

    // 3. Already-failed proxy fails pause_and_drain immediately.
    {
        let cluster = MockCluster::new(2, 1, 4096, 0, 0, None, None, None, false);
        cluster.ctrl_word(0, CTRL_SLOT_NBYTES + 1).store(1, Ordering::Relaxed);
        cluster.ctrl_word(0, CTRL_SLOT_KIND + 1).store(KIND_ONESHOT, Ordering::Relaxed);
        cluster.ctrl_word(0, CTRL_SEQ).store(1, Ordering::Release);
        let deadline = Instant::now() + Duration::from_secs(5);
        while !cluster.proxies[0].failed() {
            assert!(Instant::now() < deadline, "proxy did not fail on unaligned payload");
            std::thread::yield_now();
        }
        let err = cluster.proxies[0].pause_and_drain().unwrap_err();
        assert!(err.contains("already failed"), "{err}");
    }

    // 4. Calling reset_and_resume after stop() without pause_and_drain() fails closed.
    {
        let cluster = MockCluster::new(2, 1, 4096, 0, 0, None, None, None, false);
        cluster.proxies[0].stop();
        let err = cluster.proxies[0].reset_and_resume().unwrap_err();
        assert!(err.contains("pause_and_drain"), "{err}");
        assert!(cluster.proxies[0].failed());
    }
}

#[test]
fn credit_transitions_on_four_rank_open_chain_pause_and_roll_over_without_deadlock() {
    // 4-rank open chain (3 hops between ranks 0 and 3) with 2 rails and held completions.
    // Credit-requiring pipelined ops must only send relayed credits on rail 0 so no unawaited
    // rail-1 credit packet remains in transit when PAUSE_ROCE drains the chain.
    let cluster = MockCluster::new(4, 2, 4096, 8192, 0, Some(true), None, None, true);
    let nbytes = 4096u32;
    let chunk_packs = 32u32;
    let chunks = 2u32;

    for cycle in 0..2usize {
        let ops: &[(u32, u32)] = if cycle == 0 {
            &[
                (1, KIND_REDUCE_SCATTER),
                (2, KIND_REDUCE_SCATTER), // triggers CREDIT_RS over 3-hop chain
                (3, KIND_TWOSHOT),
                (4, KIND_GATHER_SHARDS), // triggers CREDIT_AG over 3-hop chain
            ]
        } else {
            &[
                (1, KIND_REDUCE_SCATTER),
                (2, KIND_REDUCE_SCATTER),
            ]
        };

        for &(seq, kind) in ops {
            let slot = (seq & 1) as usize;
            for r in 0..4 {
                cluster
                    .ctrl_word(r, CTRL_SLOT_NBYTES + slot)
                    .store(nbytes, Ordering::Relaxed);
                cluster
                    .ctrl_word(r, CTRL_SLOT_KIND + slot)
                    .store(kind, Ordering::Relaxed);
                cluster
                    .ctrl_word(r, CTRL_SLOT_CHUNK_PACKS + slot)
                    .store(chunk_packs, Ordering::Relaxed);
                cluster
                    .ctrl_word(r, CTRL_SLOT_CHUNKS + slot)
                    .store(chunks, Ordering::Relaxed);
                for c in 0..chunks as usize {
                    if kind == KIND_REDUCE_SCATTER || kind == KIND_TWOSHOT {
                        cluster
                            .ctrl_word(r, CTRL_READY_RS + c)
                            .store(seq, Ordering::Release);
                    }
                    if kind == KIND_GATHER_SHARDS || kind == KIND_TWOSHOT {
                        cluster
                            .ctrl_word(r, CTRL_READY_AG + c)
                            .store(seq, Ordering::Release);
                    }
                }
                cluster.ctrl_word(r, CTRL_SEQ).store(seq, Ordering::Release);
            }
            for r in 0..4 {
                cluster.wait_u32(
                    cluster.ctrl_word(r, CTRL_PIPE_DONE),
                    seq,
                    &format!("chain credit cycle={cycle} rank={r} seq={seq} kind={kind}"),
                );
            }
            // Wait for every destination rank to observe all incoming chunk flags before
            // starting the next op or pausing the chain, matching GPU kernel synchronization
            // prior to pause_and_drain so no multi-hop relay packet is still unforwarded at
            // an intermediate hop when downstream ranks stop.
            for dst in 0..4 {
                for src in 0..4 {
                    if src == dst {
                        continue;
                    }
                    for phase in 0..2usize {
                        let active = (phase == 0
                            && (kind == KIND_REDUCE_SCATTER || kind == KIND_TWOSHOT))
                            || (phase == 1
                                && (kind == KIND_GATHER_SHARDS || kind == KIND_TWOSHOT));
                        if !active {
                            continue;
                        }
                        for c in 0..chunks as usize {
                            let flag_off = cluster.layout.pipe_flag_off
                                + ((((phase * 4 + src) * ROCE_MAX_CHUNKS + c) * cluster.n_rail)
                                    as u64)
                                    * ROCE_FLAG_STRIDE;
                            for k in 0..cluster.n_rail {
                                cluster.wait_u32(
                                    cluster.flag_word(dst, flag_off + k as u64 * ROCE_FLAG_STRIDE),
                                    seq,
                                    &format!(
                                        "chain credit flag cycle={cycle} seq={seq} kind={kind} dst={dst} src={src} phase={phase} chunk={c} rail={k}"
                                    ),
                                );
                            }
                        }
                    }
                }
            }
        }

        // Verify rail-1 credit slots were never written on any rank.
        for r in 0..4 {
            for peer in 0..4 {
                let rail1_credit_off = cluster.layout.ctrl_off
                    + 4 * ((CTRL_CREDIT + peer) as u64)
                    + ROCE_FLAG_STRIDE;
                assert_eq!(
                    cluster.flag_word(r, rail1_credit_off).load(Ordering::Acquire),
                    0,
                    "unexpected rail-1 credit write on rank {r} for peer {peer}"
                );
            }
        }

        std::thread::scope(|s| {
            for p in &cluster.proxies {
                s.spawn(move || p.pause_and_drain().unwrap());
            }
        });
        for p in &cluster.proxies {
            assert!(!p.failed());
            p.reset_and_resume().unwrap();
        }
    }
}

fn run_abi15_oneshot(cluster: &MockCluster, world: usize, seq: u64, nbytes: u32, tag: u8) {
    let slot = (seq & 1) as usize;
    for r in 0..world {
        let send_off = cluster.layout.send_off as usize + slot * 4096;
        for i in 0..(nbytes as usize) {
            unsafe {
                *cluster.regions[r].as_ptr().add(send_off + i).cast_mut() =
                    ((tag as usize + r * 41 + i) & 0xff) as u8;
            }
        }
        cluster
            .ctrl15_u32(r, CTRL15_SLOT_NBYTES + slot * 4)
            .store(nbytes, Ordering::Relaxed);
        cluster
            .ctrl15_u32(r, CTRL15_SLOT_KIND + slot * 4)
            .store(KIND_ONESHOT, Ordering::Relaxed);
        cluster.ctrl15_u64(r, CTRL15_SEQ).store(seq, Ordering::Release);
    }
    for dst in 0..world {
        for src in 0..world {
            if src == dst {
                continue;
            }
            let flag_base = cluster.layout.flag_off
                + ((src * ROCE_SLOTS + slot) * cluster.n_rail) as u64 * ROCE_FLAG_STRIDE;
            for k in 0..cluster.n_rail {
                cluster.wait_u64(
                    cluster.flag_u64(dst, flag_base + k as u64 * ROCE_FLAG_STRIDE),
                    seq,
                    &format!("abi15 oneshot seq={seq:#x} dst={dst} src={src} rail={k}"),
                );
            }
            let recv_off = cluster.layout.recv_off as usize + (src * ROCE_SLOTS + slot) * 4096;
            for i in 0..(nbytes as usize) {
                assert_eq!(
                    cluster.regions[dst][recv_off + i],
                    ((tag as usize + src * 41 + i) & 0xff) as u8
                );
            }
        }
    }
}

fn run_abi15_pipe(
    cluster: &MockCluster,
    world: usize,
    seq: u64,
    kind: u32,
    nbytes: u32,
    chunk_packs: u32,
    chunks: u32,
) {
    let slot = (seq & 1) as usize;
    for r in 0..world {
        let ps_off = cluster.layout.pipe_send_off as usize;
        for i in 0..(nbytes as usize) {
            unsafe {
                *cluster.regions[r].as_ptr().add(ps_off + i).cast_mut() =
                    (((seq as usize) * 13 + r * 31 + i) & 0xff) as u8;
            }
        }
        cluster
            .ctrl15_u32(r, CTRL15_SLOT_NBYTES + slot * 4)
            .store(nbytes, Ordering::Relaxed);
        cluster
            .ctrl15_u32(r, CTRL15_SLOT_KIND + slot * 4)
            .store(kind, Ordering::Relaxed);
        cluster
            .ctrl15_u32(r, CTRL15_SLOT_CHUNK_PACKS + slot * 4)
            .store(chunk_packs, Ordering::Relaxed);
        cluster
            .ctrl15_u32(r, CTRL15_SLOT_CHUNKS + slot * 4)
            .store(chunks, Ordering::Relaxed);
        if kind == KIND_REDUCE_SCATTER || kind == KIND_TWOSHOT {
            for c in 0..chunks as usize {
                cluster
                    .ctrl15_u64(r, CTRL15_READY_RS + c * 8)
                    .store(seq, Ordering::Release);
            }
        }
        if kind == KIND_GATHER_SHARDS || kind == KIND_TWOSHOT {
            for c in 0..chunks as usize {
                cluster
                    .ctrl15_u64(r, CTRL15_READY_AG + c * 8)
                    .store(seq, Ordering::Release);
            }
        }
        if kind == KIND_RING_RS || kind == KIND_RING_RSAG {
            for w in 0..((world - 1) * chunks as usize) {
                cluster
                    .ctrl15_u64(r, CTRL15_READY_RS + w * 8)
                    .store(seq, Ordering::Release);
            }
        }
        if kind == KIND_RING_AG || kind == KIND_RING_RSAG {
            for c in 0..chunks as usize {
                cluster
                    .ctrl15_u64(r, CTRL15_READY_AG + c * 8)
                    .store(seq, Ordering::Release);
            }
        }
        cluster.ctrl15_u64(r, CTRL15_SEQ).store(seq, Ordering::Release);
    }
    for r in 0..world {
        cluster.wait_u64(
            cluster.ctrl15_u64(r, CTRL15_PIPE_DONE),
            seq,
            &format!("abi15 pipe_done seq={seq:#x} kind={kind} rank={r}"),
        );
    }
}

fn run_abi15_varlen(cluster: &MockCluster, world: usize, seq: u64, tag: u8) {
    let slot = (seq & 1) as usize;
    let chunk_packs = 16u32;
    for r in 0..world {
        let nbytes = if r == world - 1 { 0u32 } else { 512u32 };
        let chunks = if r == world - 1 { 1u32 } else { 2u32 };
        let row_off = cluster.layout.varlen_recv_off as usize + (slot * world + r) * 4096;
        for i in 0..(nbytes as usize) {
            unsafe {
                *cluster.regions[r].as_ptr().add(row_off + i).cast_mut() =
                    ((tag as usize + r * 53 + i) & 0xff) as u8;
            }
        }
        cluster
            .ctrl15_u32(r, CTRL15_SLOT_NBYTES + slot * 4)
            .store(nbytes, Ordering::Relaxed);
        cluster
            .ctrl15_u32(r, CTRL15_SLOT_KIND + slot * 4)
            .store(KIND_VARLEN, Ordering::Relaxed);
        cluster
            .ctrl15_u32(r, CTRL15_SLOT_CHUNK_PACKS + slot * 4)
            .store(chunk_packs, Ordering::Relaxed);
        cluster
            .ctrl15_u32(r, CTRL15_SLOT_CHUNKS + slot * 4)
            .store(chunks, Ordering::Relaxed);
        for c in 0..chunks as usize {
            cluster
                .ctrl15_u64(r, CTRL15_READY_VL + c * 8)
                .store(seq, Ordering::Release);
        }
        cluster.ctrl15_u64(r, CTRL15_SEQ).store(seq, Ordering::Release);
    }
    for dst in 0..world {
        for src in 0..world {
            if src == dst {
                continue;
            }
            let chunks = if src == world - 1 { 1usize } else { 2usize };
            for c in 0..chunks {
                let flag_off = cluster.layout.varlen_flag_off
                    + ((((slot * world + src) * ROCE_VARLEN_MAX_CHUNKS + c) * cluster.n_rail)
                        as u64)
                        * ROCE_FLAG_STRIDE;
                for k in 0..cluster.n_rail {
                    cluster.wait_u64(
                        cluster.flag_u64(dst, flag_off + k as u64 * ROCE_FLAG_STRIDE),
                        seq,
                        &format!("abi15 varlen seq={seq:#x} dst={dst} src={src} chunk={c} rail={k}"),
                    );
                }
            }
            if src != world - 1 {
                let row_off =
                    cluster.layout.varlen_recv_off as usize + (slot * world + src) * 4096;
                for i in 0..512 {
                    assert_eq!(
                        cluster.regions[dst][row_off + i],
                        ((tag as usize + src * 53 + i) & 0xff) as u8
                    );
                }
            }
        }
    }
}

fn run_abi15_ring2(cluster: &MockCluster, seq: u64, kind: u32, nbytes: u32, tag: u8) {
    let slot = (seq & 1) as usize;
    for r in 0..4 {
        let send_off = cluster.layout.send_off as usize + slot * 4096;
        for i in 0..(nbytes as usize) {
            unsafe {
                *cluster.regions[r].as_ptr().add(send_off + i).cast_mut() =
                    ((tag as usize + r * 7 + i) & 0xff) as u8;
            }
        }
        cluster
            .ctrl15_u32(r, CTRL15_SLOT_NBYTES + slot * 4)
            .store(nbytes, Ordering::Relaxed);
        cluster
            .ctrl15_u32(r, CTRL15_SLOT_KIND + slot * 4)
            .store(kind, Ordering::Relaxed);
        cluster.ctrl15_u64(r, CTRL15_SEQ).store(seq, Ordering::Release);
    }
    for dst in 0..4 {
        for nb in [(dst + 1) & 3, (dst + 3) & 3] {
            let flag_base = cluster.layout.flag_off
                + ((nb * ROCE_SLOTS + slot) * cluster.n_rail) as u64 * ROCE_FLAG_STRIDE;
            for k in 0..cluster.n_rail {
                cluster.wait_u64(
                    cluster.flag_u64(dst, flag_base + k as u64 * ROCE_FLAG_STRIDE),
                    seq,
                    &format!("abi15 ring2 seq={seq:#x} dst={dst} nb={nb} rail={k}"),
                );
            }
        }
    }
}

#[test]
fn abi15_all_collective_kinds_use_8byte_inline_flags_and_offsets() {
    // 1. Mesh with paired-cable all-gather relay: oneshot, RS -> RS (CREDIT_RS),
    //    twoshot, AG -> AG (CREDIT_AG + relay forwarding), and varlen.
    let relay_plans = vec![
        vec![-1, -1, -1, 2, -1, -1, 1, -1],
        vec![-1, -1, 3, -1, -1, -1, -1, 0],
        vec![-1, 0, -1, -1, 3, -1, -1, -1],
        vec![1, -1, -1, -1, -1, 2, -1, -1],
    ];
    let mesh = MockCluster::new_with_abi(
        RoceSeqAbi::V15U64,
        4,
        2,
        4096,
        8192,
        4096,
        None,
        None,
        Some(&relay_plans),
        false,
        0,
    );
    run_abi15_oneshot(&mesh, 4, 1, 256, 1);
    run_abi15_pipe(&mesh, 4, 2, KIND_REDUCE_SCATTER, 4096, 32, 2);
    run_abi15_pipe(&mesh, 4, 3, KIND_REDUCE_SCATTER, 4096, 32, 2);
    run_abi15_pipe(&mesh, 4, 4, KIND_TWOSHOT, 4096, 32, 2);
    run_abi15_pipe(&mesh, 4, 5, KIND_GATHER_SHARDS, 4096, 32, 2);
    run_abi15_pipe(&mesh, 4, 6, KIND_GATHER_SHARDS, 4096, 32, 2);
    run_abi15_varlen(&mesh, 4, 7, 2);
    let ag_relayed: u64 = mesh.proxies.iter().map(|p| p.stat(5)).sum();
    assert!(ag_relayed > 0, "expected ABI 15 all-gather relay forwards");
    assert_eq!(mesh.fabric.region_inline_4b_writes(), 0);
    assert!(mesh.fabric.region_inline_8b_writes() > 0);

    // 2. Closed 4-rank ring: RING2_STEP1/2, RING_RS, RING_AG, RING_RSAG, and relayed oneshot.
    let ring = MockCluster::new_with_abi(
        RoceSeqAbi::V15U64,
        4,
        2,
        4096,
        8192,
        4096,
        Some(false),
        None,
        None,
        false,
        0,
    );
    run_abi15_oneshot(&ring, 4, 1, 256, 3);
    run_abi15_ring2(&ring, 2, KIND_RING2_STEP1, 512, 4);
    run_abi15_ring2(&ring, 3, KIND_RING2_STEP2, 512, 5);
    run_abi15_pipe(&ring, 4, 4, KIND_RING_RS, 4096, 16, 2);
    run_abi15_pipe(&ring, 4, 5, KIND_RING_AG, 4096, 16, 2);
    run_abi15_pipe(&ring, 4, 6, KIND_RING_RSAG, 4096, 16, 2);
    let ring_relayed: u64 = ring.proxies.iter().map(|p| p.stat(3)).sum();
    assert!(ring_relayed > 0, "expected ABI 15 CPU ring mailbox forwards");
    assert_eq!(ring.fabric.region_inline_4b_writes(), 0);
    assert!(ring.fabric.region_inline_8b_writes() > 0);

    // 3. Open 4-rank chain: relayed credits only land on rail 0 (never rail 1 at +ROCE_FLAG_STRIDE).
    let chain = MockCluster::new_with_abi(
        RoceSeqAbi::V15U64,
        4,
        2,
        4096,
        8192,
        4096,
        Some(true),
        None,
        None,
        true,
        0,
    );
    run_abi15_pipe(&chain, 4, 1, KIND_REDUCE_SCATTER, 4096, 32, 2);
    run_abi15_pipe(&chain, 4, 2, KIND_REDUCE_SCATTER, 4096, 32, 2);
    run_abi15_pipe(&chain, 4, 3, KIND_TWOSHOT, 4096, 32, 2);
    run_abi15_pipe(&chain, 4, 4, KIND_GATHER_SHARDS, 4096, 32, 2);
    for r in 0..4 {
        for peer in 0..4 {
            let rail1_credit_off =
                chain.layout.ctrl_off + (CTRL15_CREDIT + peer * 8) as u64 + ROCE_FLAG_STRIDE;
            assert_eq!(
                chain.flag_u64(r, rail1_credit_off).load(Ordering::Acquire),
                0,
                "unexpected ABI 15 rail-1 credit write on rank {r} for peer {peer}"
            );
        }
    }
    assert_eq!(chain.fabric.region_inline_4b_writes(), 0);
    assert!(chain.fabric.region_inline_8b_writes() > 0);
}

#[test]
fn abi15_crosses_i32_max_and_u32_max_across_mesh_ring_and_chain() {
    for ring_mode in [None, Some(false), Some(true)] {
        // Crossing i32::MAX (0x7FFF_FFFE -> 0x8000_0002).
        {
            let seed = (i32::MAX as u64) - 1;
            let cluster = MockCluster::new_with_abi(
                RoceSeqAbi::V15U64,
                4,
                2,
                4096,
                8192,
                4096,
                ring_mode,
                None,
                None,
                false,
                seed,
            );
            run_abi15_oneshot(&cluster, 4, seed + 1, 256, 11);
            run_abi15_pipe(&cluster, 4, seed + 2, KIND_REDUCE_SCATTER, 4096, 32, 2);
            run_abi15_pipe(&cluster, 4, seed + 3, KIND_REDUCE_SCATTER, 4096, 32, 2);
            run_abi15_varlen(&cluster, 4, seed + 4, 12);
            for (r, p) in cluster.proxies.iter().enumerate() {
                let deadline = Instant::now() + Duration::from_secs(5);
                while p.stat(2) != seed + 4 && !p.failed() {
                    assert!(
                        Instant::now() < deadline,
                        "mode={ring_mode:?} rank={r} last_seq={} expected {}",
                        p.stat(2),
                        seed + 4
                    );
                    std::thread::yield_now();
                }
                assert!(!p.failed(), "mode={ring_mode:?} rank={r}: {}", p.error());
                assert_eq!(p.stat(2), seed + 4);
            }
            assert_eq!(cluster.fabric.region_inline_4b_writes(), 0);
            assert!(cluster.fabric.region_inline_8b_writes() > 0);
        }

        // Crossing u32::MAX (0xFFFF_FFFE -> 0x1_0000_0002, plus ring2/ring_bidir on closed ring).
        {
            let seed = (u32::MAX as u64) - 1;
            let cluster = MockCluster::new_with_abi(
                RoceSeqAbi::V15U64,
                4,
                2,
                4096,
                8192,
                4096,
                ring_mode,
                None,
                None,
                false,
                seed,
            );
            run_abi15_oneshot(&cluster, 4, seed + 1, 256, 21);
            run_abi15_pipe(&cluster, 4, seed + 2, KIND_TWOSHOT, 4096, 32, 2);
            run_abi15_pipe(&cluster, 4, seed + 3, KIND_GATHER_SHARDS, 4096, 32, 2);
            run_abi15_varlen(&cluster, 4, seed + 4, 22);
            let mut last = seed + 4;
            if ring_mode == Some(false) {
                run_abi15_ring2(&cluster, last + 1, KIND_RING2_STEP1, 512, 23);
                run_abi15_ring2(&cluster, last + 2, KIND_RING2_STEP2, 512, 24);
                run_abi15_pipe(&cluster, 4, last + 3, KIND_RING_RSAG, 4096, 16, 2);
                last += 3;
            }
            for (r, p) in cluster.proxies.iter().enumerate() {
                let deadline = Instant::now() + Duration::from_secs(5);
                while p.stat(2) != last && !p.failed() {
                    assert!(
                        Instant::now() < deadline,
                        "mode={ring_mode:?} rank={r} last_seq={} expected {last}",
                        p.stat(2)
                    );
                    std::thread::yield_now();
                }
                assert!(!p.failed(), "mode={ring_mode:?} rank={r}: {}", p.error());
                assert_eq!(p.stat(2), last);
                // Confirm high 32 bits of the 64-bit sequence actually crossed u32::MAX.
                assert_eq!(last >> 32, 1);
            }
            assert_eq!(cluster.fabric.region_inline_4b_writes(), 0);
            assert!(cluster.fabric.region_inline_8b_writes() > 0);
        }
    }
}

#[test]
fn sequence_exhaustion_ceiling_enforces_i32_max_for_v14_and_i64_max_for_v15() {
    // ABI 14 accepts i32::MAX and rejects i32::MAX + 1.
    {
        let seed = (i32::MAX as u64) - 1;
        let cluster = MockCluster::new_with_abi(
            RoceSeqAbi::V14U32,
            2,
            1,
            4096,
            0,
            0,
            None,
            None,
            None,
            false,
            seed,
        );
        let max_v14 = i32::MAX as u32;
        let slot = (max_v14 & 1) as usize;
        for r in 0..2 {
            cluster
                .ctrl_word(r, CTRL_SLOT_NBYTES + slot)
                .store(64, Ordering::Relaxed);
            cluster
                .ctrl_word(r, CTRL_SLOT_KIND + slot)
                .store(KIND_ONESHOT, Ordering::Relaxed);
            cluster.ctrl_word(r, CTRL_SEQ).store(max_v14, Ordering::Release);
        }
        let flag_off = cluster.layout.flag_off + (slot as u64) * ROCE_FLAG_STRIDE;
        cluster.wait_u32(cluster.flag_word(1, flag_off), max_v14, "v14 max_seq");
        assert!(!cluster.proxies[0].failed());

        // Pushing past i32::MAX fails immediately before posting.
        cluster
            .ctrl_word(0, CTRL_SEQ)
            .store(max_v14.wrapping_add(1), Ordering::Release);
        let deadline = Instant::now() + Duration::from_secs(5);
        while !cluster.proxies[0].failed() {
            assert!(Instant::now() < deadline, "V14 proxy did not fail at i32::MAX + 1");
            std::thread::yield_now();
        }
        assert!(
            cluster.proxies[0]
                .error()
                .contains("RoCE sequence space exhausted"),
            "{}",
            cluster.proxies[0].error()
        );
    }

    // ABI 15 accepts i64::MAX and rejects i64::MAX + 1.
    {
        let seed = (i64::MAX as u64) - 1;
        let cluster = MockCluster::new_with_abi(
            RoceSeqAbi::V15U64,
            2,
            1,
            4096,
            0,
            0,
            None,
            None,
            None,
            false,
            seed,
        );
        let max_v15 = i64::MAX as u64;
        run_abi15_oneshot(&cluster, 2, max_v15, 64, 9);
        let deadline = Instant::now() + Duration::from_secs(5);
        while cluster.proxies[0].stat(2) != max_v15 && !cluster.proxies[0].failed() {
            assert!(
                Instant::now() < deadline,
                "V15 rank 0 last_seq={} expected {max_v15}",
                cluster.proxies[0].stat(2)
            );
            std::thread::yield_now();
        }
        assert!(!cluster.proxies[0].failed());
        assert_eq!(cluster.proxies[0].stat(2), max_v15);

        cluster
            .ctrl15_u64(0, CTRL15_SEQ)
            .store(max_v15 + 1, Ordering::Release);
        let deadline = Instant::now() + Duration::from_secs(5);
        while !cluster.proxies[0].failed() {
            assert!(Instant::now() < deadline, "V15 proxy did not fail at i64::MAX + 1");
            std::thread::yield_now();
        }
        assert!(
            cluster.proxies[0]
                .error()
                .contains("RoCE sequence space exhausted"),
            "{}",
            cluster.proxies[0].error()
        );
    }
}

#[test]
fn abi15_rejects_insufficient_max_inline_data_below_8_bytes() {
    let fabric = MockVerbs::new(false);
    fabric.set_granted_max_inline(4);
    let hca_names = ["mlx5_0"];
    let gids = [3i32];

    let layout15 = roce_layout_for_abi(RoceSeqAbi::V15U64, 2, 4096, 0, 0).unwrap();
    let mut region15 = AlignedRegion::new_zeroed(layout15.total_bytes as usize);
    let err = unsafe {
        RoceProxy::create_with_backend_and_abi(
            fabric.clone(),
            RoceSeqAbi::V15U64,
            2,
            0,
            &hca_names,
            &gids,
            0,
            1,
            region15.as_mut_ptr(),
            layout15.total_bytes,
            4096,
            0,
            0,
        )
    }
    .err()
    .expect("ABI 15 must reject HCA with max_inline_data < 8");
    assert!(err.contains("need at least 8 bytes"), "{err}");
    assert_eq!(fabric.active_mr_count(), 0);

    let layout14 = roce_layout_for_abi(RoceSeqAbi::V14U32, 2, 4096, 0, 0).unwrap();
    let mut region14 = AlignedRegion::new_zeroed(layout14.total_bytes as usize);
    let proxy14 = unsafe {
        RoceProxy::create_with_backend_and_abi(
            fabric.clone(),
            RoceSeqAbi::V14U32,
            2,
            0,
            &hca_names,
            &gids,
            0,
            1,
            region14.as_mut_ptr(),
            layout14.total_bytes,
            4096,
            0,
            0,
        )
    }
    .expect("ABI 14 only requires 4 bytes inline for flags");
    let ring_err = proxy14
        .enable_ring()
        .expect_err("ring mode requires 8-byte inline bell/ACK writes");
    assert!(ring_err.contains("at least 8 bytes"), "{ring_err}");
    drop(proxy14);
    assert_eq!(fabric.active_mr_count(), 0);
}

#[test]
fn abi15_ring_service_slot_enforces_8byte_flag_offset_and_i64_max_value() {
    let inject_mailbox = |cluster: &MockCluster, flag_offset: u64, flag_value: u64| {
        cluster.proxies[1].stop();
        let blob1 = RoceBlob::from_bytes(&cluster.proxies[1].local_blob().unwrap()).unwrap();
        assert_ne!(blob1.ring_addr, 0);
        cluster.proxies[1].start().unwrap();
        let inbox_ptr = (blob1.ring_addr as *mut u8)
            .wrapping_add(ring_inbox_offset(ring_slot(0, 0, 0)))
            as *mut RingMailbox;
        unsafe {
            let desc = RingDescriptor {
                serial: 0,
                target: 2,
                offset: 0,
                flag_offset,
                flag_value,
                nbytes: 0,
                previous: 0,
                padding: [0; 72],
            };
            std::ptr::write_volatile(std::ptr::addr_of_mut!((*inbox_ptr).descriptor), desc);
            let serial_ptr =
                std::ptr::addr_of!((*inbox_ptr).descriptor.serial) as *const AtomicU64;
            (*serial_ptr).store(1, Ordering::Release);
        }
    };

    // 1. Rejects flag_offset == region_bytes - 4 without posting any RDMA write.
    {
        let cluster = MockCluster::new_with_abi(
            RoceSeqAbi::V15U64,
            4,
            1,
            4096,
            0,
            0,
            Some(false),
            None,
            None,
            false,
            0,
        );
        let region_bytes = cluster.layout.total_bytes;
        inject_mailbox(&cluster, region_bytes - 4, 1);
        let deadline = Instant::now() + Duration::from_secs(5);
        while !cluster.proxies[1].failed() {
            assert!(Instant::now() < deadline, "rank 1 did not reject out-of-bounds 8B flag_offset");
            std::thread::yield_now();
        }
        assert!(
            cluster.proxies[1].error().contains("invalid ring mailbox"),
            "{}",
            cluster.proxies[1].error()
        );
        assert_eq!(cluster.fabric.total_posted_ops(), 0);
    }

    // 2. Rejects flag_value == i64::MAX + 1 without posting any RDMA write.
    {
        let cluster = MockCluster::new_with_abi(
            RoceSeqAbi::V15U64,
            4,
            1,
            4096,
            0,
            0,
            Some(false),
            None,
            None,
            false,
            0,
        );
        let region_bytes = cluster.layout.total_bytes;
        inject_mailbox(&cluster, region_bytes - 8, (i64::MAX as u64) + 1);
        let deadline = Instant::now() + Duration::from_secs(5);
        while !cluster.proxies[1].failed() {
            assert!(Instant::now() < deadline, "rank 1 did not reject flag_value > i64::MAX");
            std::thread::yield_now();
        }
        assert!(
            cluster.proxies[1].error().contains("invalid ring mailbox"),
            "{}",
            cluster.proxies[1].error()
        );
        assert_eq!(cluster.fabric.total_posted_ops(), 0);
    }

    // 3. Accepts exact boundary flag_offset == region_bytes - 8 and flag_value == i64::MAX.
    {
        let cluster = MockCluster::new_with_abi(
            RoceSeqAbi::V15U64,
            4,
            1,
            4096,
            0,
            0,
            Some(false),
            None,
            None,
            false,
            0,
        );
        let region_bytes = cluster.layout.total_bytes;
        let max_v15 = i64::MAX as u64;
        inject_mailbox(&cluster, region_bytes - 8, max_v15);
        cluster.wait_u64(
            cluster.flag_u64(2, region_bytes - 8),
            max_v15,
            "abi15 ring boundary flag",
        );
        assert!(!cluster.proxies[1].failed());
        assert_eq!(cluster.fabric.region_inline_4b_writes(), 0);
        assert_eq!(cluster.fabric.region_inline_8b_writes(), 1);
    }
}

#[test]
fn idle_park_gating_parks_only_mesh_transports_on_wfxt_cores() {
    // (mesh, hairpin_pacing, FEAT_WFxT, counter Hz) -> ticks per 1 ms park, 0 = poll.
    assert_eq!(park_slice_for(true, false, true, 1_000_000_000), 1_000_000);
    assert_eq!(park_slice_for(true, false, true, 1000), 1);
    assert_eq!(park_slice_for(true, false, true, 999), 0);
    assert_eq!(park_slice_for(true, false, false, 1_000_000_000), 0);
    assert_eq!(park_slice_for(false, false, true, 1_000_000_000), 0);
    assert_eq!(park_slice_for(true, true, true, 1_000_000_000), 0);
}

#[test]
fn mr_isolation_excludes_send_ctrl_header_and_ring_outgoing_from_remote_write() {
    let cases = [
        (RoceSeqAbi::V15U64, 8192u64, 4096u64),
        (RoceSeqAbi::V15U64, 0u64, 4096u64),
        (RoceSeqAbi::V15U64, 0u64, 0u64),
        (RoceSeqAbi::V14U32, 8192u64, 4096u64),
        (RoceSeqAbi::V14U32, 0u64, 0u64),
    ];
    for (seq_abi, pipe_bytes, varlen_bytes) in cases {
        let layout = roce_layout_for_abi(seq_abi, 4, 4096, pipe_bytes, varlen_bytes).unwrap();
        let fabric = MockVerbs::new(false);
        let mut region = AlignedRegion::new_zeroed(layout.total_bytes as usize);
        let base = region.as_ptr() as usize;
        let hca_names = ["mlx5_0"];
        let gids = [3i32];

        let proxy = unsafe {
            RoceProxy::create_with_backend_and_abi(
                fabric.clone(),
                seq_abi,
                4,
                0,
                &hca_names,
                &gids,
                0,
                2,
                region.as_mut_ptr(),
                layout.total_bytes,
                4096,
                pipe_bytes,
                varlen_bytes,
            )
        }
        .unwrap();
        proxy.enable_ring().unwrap();

        let blob = RoceBlob::from_bytes(&proxy.local_blob().unwrap()).unwrap();
        let recv_mr = fabric.mr_entry(blob.rkey[0]).expect("exported recv rkey");
        let credit_mr = fabric
            .mr_entry(blob.credit_rkey[0])
            .expect("exported credit rkey");
        let ring_mr = fabric
            .mr_entry(blob.ring_rkey[0])
            .expect("exported ring rkey");

        let (credit_off, credit_bytes) = match seq_abi {
            RoceSeqAbi::V14U32 => (
                CTRL_CREDIT * 4,
                seq_abi.ctrl_bytes() as usize - CTRL_CREDIT * 4,
            ),
            RoceSeqAbi::V15U64 => (
                CTRL15_CREDIT,
                seq_abi.ctrl_bytes() as usize - CTRL15_CREDIT,
            ),
            RoceSeqAbi::V16U64 => (
                CTRL15_CREDIT,
                super::abi::credit_array_bytes(seq_abi) as usize,
            ),
        };
        let credit_start = base + layout.ctrl_off as usize + credit_off;
        let credit_end = credit_start + credit_bytes;
        let ring_base = blob.ring_addr as usize;
        let ring_remote_end = ring_base + ring_outgoing_offset(4, 0);
        let ring_total_end = ring_base + ring_bytes(4);

        // Every exported rkey carries REMOTE_WRITE and covers only its assigned remote-writable range.
        assert_eq!(recv_mr.access, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
        assert_eq!((recv_mr.addr, recv_mr.len), (base, layout.send_off as usize));
        assert_eq!(credit_mr.access, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
        assert_eq!(
            (credit_mr.addr, credit_mr.len),
            (credit_start, credit_end - credit_start)
        );
        assert_eq!(ring_mr.access, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
        assert_eq!(
            (ring_mr.addr, ring_mr.len),
            (ring_base, ring_remote_end - ring_base)
        );

        let mut exported_rkeys = vec![blob.rkey[0], blob.credit_rkey[0], blob.ring_rkey[0]];
        if layout.pipe_recv_off < layout.total_bytes {
            let tail_mr = fabric
                .mr_entry(blob.tail_rkey[0])
                .expect("exported tail rkey");
            assert_eq!(tail_mr.access, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
            assert_eq!(
                (tail_mr.addr, tail_mr.len),
                (
                    base + layout.pipe_recv_off as usize,
                    (layout.total_bytes - layout.pipe_recv_off) as usize,
                )
            );
            exported_rkeys.push(blob.tail_rkey[0]);
        } else {
            assert_eq!(blob.tail_rkey[0], 0, "{seq_abi:?} pipe={pipe_bytes} varlen={varlen_bytes}");
        }

        // Local-only MRs cover the full region and full ring buffer without REMOTE_WRITE.
        let entries = fabric.mr_entries();
        let local_region = entries
            .iter()
            .find(|(_, m)| m.addr == base && m.len == layout.total_bytes as usize)
            .expect("full local region MR");
        assert_eq!(local_region.1.access, IBV_ACCESS_LOCAL_WRITE);
        let local_ring = entries
            .iter()
            .find(|(_, m)| m.addr == ring_base && m.len == ring_total_end - ring_base)
            .expect("full local ring MR");
        assert_eq!(local_ring.1.access, IBV_ACCESS_LOCAL_WRITE);

        // No remote-writable MR overlaps send buffers, ctrl header, ABI-16 local descriptors,
        // pipe_send, or ring_outgoing.
        let mut excluded = vec![
            (base + layout.send_off as usize, credit_start),
            (
                credit_end,
                base + layout.ctrl_off as usize + seq_abi.ctrl_bytes() as usize,
            ),
            (ring_remote_end, ring_total_end),
        ];
        if pipe_bytes > 0 {
            excluded.push((
                base + layout.pipe_send_off as usize,
                base + layout.pipe_recv_off as usize,
            ));
        }
        for &(ex_lo, ex_hi) in &excluded {
            for &rkey in &exported_rkeys {
                let mr = fabric.mr_entry(rkey).unwrap();
                assert!(
                    mr.addr + mr.len <= ex_lo || mr.addr >= ex_hi,
                    "{seq_abi:?} pipe={pipe_bytes} varlen={varlen_bytes}: rkey {rkey} ([0x{:x}, 0x{:x})) overlaps excluded [0x{ex_lo:x}, 0x{ex_hi:x})",
                    mr.addr,
                    mr.addr + mr.len
                );
            }
        }
        // No local-only rkey is exported.
        for &rkey in &exported_rkeys {
            assert_ne!(rkey, local_region.0);
            assert_ne!(rkey, local_ring.0);
        }

        drop(proxy);
        assert_eq!(fabric.active_mr_count(), 0);
    }
}

#[test]
fn ring_service_slot_rejects_send_and_ctrl_header_targets() {
    let cases = [
        ("send buffer", 0u64, 16u64, u64::MAX),
        ("ctrl header data", 1u64, 16u64, u64::MAX),
        ("pipe send buffer", 2u64, 16u64, u64::MAX),
        ("ctrl header flag", 3u64, 0u64, 0u64),
        ("empty without flag", 4u64, 0u64, u64::MAX),
        ("zero-byte send offset", 5u64, 0u64, 0u64),
        ("data crossing send_off boundary", 6u64, 32u64, u64::MAX),
        ("flag value exceeding max_seq", 7u64, 0u64, 0u64),
        ("flag outside credit end", 8u64, 0u64, 0u64),
    ];
    for (label, which, nbytes, raw_flag_off) in cases {
        let cluster = MockCluster::new_with_abi(
            RoceSeqAbi::V15U64,
            4,
            1,
            4096,
            8192,
            0,
            Some(false),
            None,
            None,
            false,
            0,
        );
        let (offset, flag_offset, flag_value) = match which {
            0 => (cluster.layout.send_off, raw_flag_off, 1u64),
            1 => (cluster.layout.ctrl_off, raw_flag_off, 1u64),
            2 => (cluster.layout.pipe_send_off, raw_flag_off, 1u64),
            3 => (0u64, cluster.layout.ctrl_off + CTRL15_SEQ as u64, 1u64),
            4 => (0u64, raw_flag_off, 1u64),
            5 => (cluster.layout.send_off, cluster.layout.flag_off, 1u64),
            6 => (cluster.layout.send_off - 16, raw_flag_off, 1u64),
            7 => (0u64, cluster.layout.flag_off, (i64::MAX as u64) + 1),
            _ => (
                0u64,
                cluster.layout.ctrl_off + ROCE_CTRL_BYTES_V15 - 4,
                1u64,
            ),
        };
        cluster.proxies[1].stop();
        let blob1 = RoceBlob::from_bytes(&cluster.proxies[1].local_blob().unwrap()).unwrap();
        cluster.proxies[1].start().unwrap();
        let inbox_ptr = (blob1.ring_addr as *mut u8)
            .wrapping_add(ring_inbox_offset(ring_slot(0, 0, 0)))
            as *mut RingMailbox;
        unsafe {
            let desc = RingDescriptor {
                serial: 0,
                target: 2,
                offset,
                flag_offset,
                flag_value,
                nbytes,
                previous: 0,
                padding: [0; 72],
            };
            std::ptr::write_volatile(std::ptr::addr_of_mut!((*inbox_ptr).descriptor), desc);
            let serial_ptr =
                std::ptr::addr_of!((*inbox_ptr).descriptor.serial) as *const AtomicU64;
            (*serial_ptr).store(1, Ordering::Release);
        }
        let deadline = Instant::now() + Duration::from_secs(5);
        while !cluster.proxies[1].failed() {
            assert!(Instant::now() < deadline, "ring relay did not reject {label}");
            std::thread::yield_now();
        }
        assert!(
            cluster.proxies[1].error().contains("invalid ring mailbox"),
            "{label}: {}",
            cluster.proxies[1].error()
        );
        assert_eq!(cluster.fabric.total_posted_ops(), 0, "{label}");
    }
}

#[test]
fn connect_assigns_distinct_random_24bit_psns_matching_peer_blobs() {
    let cluster = MockCluster::new_with_abi(
        RoceSeqAbi::V15U64,
        2,
        2,
        4096,
        0,
        0,
        None,
        None,
        None,
        false,
        0,
    );
    cluster.proxies[0].stop();
    cluster.proxies[1].stop();
    let blob0 = RoceBlob::from_bytes(&cluster.proxies[0].local_blob().unwrap()).unwrap();
    let blob1 = RoceBlob::from_bytes(&cluster.proxies[1].local_blob().unwrap()).unwrap();

    let mut seen_psns = HashSet::new();
    for h in 0..2 {
        for l in 0..4 {
            let psn0 = blob0.sq_psn[h][1][l];
            let psn1 = blob1.sq_psn[h][0][l];
            assert!(psn0 != 0 && psn0 <= 0x00ff_ffff, "invalid PSN 0x{psn0:x}");
            assert!(psn1 != 0 && psn1 <= 0x00ff_ffff, "invalid PSN 0x{psn1:x}");
            seen_psns.insert(psn0);
            seen_psns.insert(psn1);
        }
    }
    // 16 independent 24-bit CSPRNG draws across 2 ranks * 2 HCAs * 4 lanes.
    assert!(seen_psns.len() >= 15, "expected distinct random PSNs, got {:?}", seen_psns);

    let qps = cluster.fabric.connected_qps();
    assert_eq!(qps.len(), 16);
    for (_, dest_qpn, local_psn, remote_psn) in qps {
        assert!(local_psn != 0 && local_psn <= 0x00ff_ffff);
        assert!(remote_psn != 0 && remote_psn <= 0x00ff_ffff);
        assert_ne!(dest_qpn, 0);
        // Verify each connected QP's (local_psn, remote_psn) matches the exact pair from blobs.
        let mut matched = false;
        for h in 0..2 {
            for l in 0..4 {
                if (blob0.sq_psn[h][1][l] == local_psn && blob1.sq_psn[h][0][l] == remote_psn)
                    || (blob1.sq_psn[h][0][l] == local_psn && blob0.sq_psn[h][1][l] == remote_psn)
                {
                    matched = true;
                }
            }
        }
        assert!(matched, "connected QP PSNs ({local_psn}, {remote_psn}) not found in peer blobs");
    }
}

#[test]
fn connect_validates_blob_addresses_rkeys_lanes_psns_and_peer_gid() {
    let layout = roce_layout_for_abi(RoceSeqAbi::V15U64, 2, 4096, 8192, 0).unwrap();
    let fabric = MockVerbs::new(false);
    let mut region0 = AlignedRegion::new_zeroed(layout.total_bytes as usize);
    let mut region1 = AlignedRegion::new_zeroed(layout.total_bytes as usize);
    let hca_names = ["mlx5_0"];
    let gids = [3i32];

    let make_proxy = |rank: usize, region: &mut AlignedRegion| unsafe {
        RoceProxy::create_with_backend_and_abi(
            fabric.clone(),
            RoceSeqAbi::V15U64,
            2,
            rank,
            &hca_names,
            &gids,
            0,
            2,
            region.as_mut_ptr(),
            layout.total_bytes,
            4096,
            8192,
            0,
        )
        .unwrap()
    };
    let p0 = make_proxy(0, &mut region0);
    let p1 = make_proxy(1, &mut region1);
    let blob0 = RoceBlob::from_bytes(&p0.local_blob().unwrap()).unwrap();
    let base_blob1 = RoceBlob::from_bytes(&p1.local_blob().unwrap()).unwrap();
    let routes = [0i32, 0, 0, 0];

    let try_connect = |proxy: &RoceProxy<MockVerbs>, b0: RoceBlob, b1: RoceBlob| {
        let mut joined = Vec::with_capacity(ROCE_BLOB_BYTES * 2);
        joined.extend_from_slice(&b0.to_bytes());
        joined.extend_from_slice(&b1.to_bytes());
        proxy.connect(&joined, &routes, 1)
    };

    // Zero region_addr.
    let mut bad = base_blob1;
    bad.region_addr = 0;
    assert!(try_connect(&p0, blob0, bad).unwrap_err().contains("region_addr"));

    // Overflowing region_addr.
    let mut bad = base_blob1;
    bad.region_addr = u64::MAX - 16;
    assert!(try_connect(&p0, blob0, bad).unwrap_err().contains("region_addr"));

    // Zero recv / credit / tail rkeys.
    for field in 0..3 {
        let mut bad = base_blob1;
        match field {
            0 => bad.rkey[0] = 0,
            1 => bad.credit_rkey[0] = 0,
            _ => bad.tail_rkey[0] = 0,
        }
        assert!(try_connect(&p0, blob0, bad).unwrap_err().contains("zero rkey"));
    }

    // Zero qp_num on lane > 0.
    let mut bad = base_blob1;
    bad.qp_num[0][0][1] = 0;
    assert!(try_connect(&p0, blob0, bad).unwrap_err().contains("lane 1"));

    // Zero and >24-bit PSN.
    let mut bad = base_blob1;
    bad.sq_psn[0][0][1] = 0;
    assert!(try_connect(&p0, blob0, bad).unwrap_err().contains("invalid PSN"));
    let mut bad = base_blob1;
    bad.sq_psn[0][0][0] = 0x0100_0001;
    assert!(try_connect(&p0, blob0, bad).unwrap_err().contains("invalid PSN"));

    // All-zero GID.
    let mut bad = base_blob1;
    bad.gid[0] = [0; 16];
    assert!(try_connect(&p0, blob0, bad).unwrap_err().contains("all-zero GID"));

    // Peer GID mismatch against discovered IPv4 endpoint.
    p0.set_expected_peer_ipv4s(&[
        vec![Some(std::net::Ipv4Addr::new(10, 200, 0, 10))],
        vec![Some(std::net::Ipv4Addr::new(10, 200, 0, 11))],
    ])
    .unwrap();
    let err = try_connect(&p0, blob0, base_blob1).unwrap_err();
    assert!(err.contains("10.200.0.11"), "{err}");

    // Exact IPv4-mapped RoCEv2 GID succeeds.
    let mut matching = base_blob1;
    matching.gid[0] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 10, 200, 0, 11];
    try_connect(&p0, blob0, matching).unwrap();

    // `set_expected_peer_ipv4s` rejects wrong rank counts, > MAX_DECODED_ENDPOINTS devices,
    // and calls after `start()`.
    let err = p0.set_expected_peer_ipv4s(&[vec![None]]).unwrap_err();
    assert!(err.contains("1 ranks for world 2"), "{err}");
    let err = p0
        .set_expected_peer_ipv4s(&[
            vec![None],
            vec![None; crate::execution::roce_fabric::MAX_DECODED_ENDPOINTS + 1],
        ])
        .unwrap_err();
    assert!(err.contains("max is 16"), "{err}");
    // Exactly MAX_DECODED_ENDPOINTS entries per rank is accepted before start.
    p0.set_expected_peer_ipv4s(&[
        vec![Some(std::net::Ipv4Addr::new(10, 200, 0, 10))],
        vec![
            Some(std::net::Ipv4Addr::new(10, 200, 0, 11));
            crate::execution::roce_fabric::MAX_DECODED_ENDPOINTS
        ],
    ])
    .unwrap();
    p0.start().unwrap();
    p0.stop();
    let err = p0
        .set_expected_peer_ipv4s(&[vec![None], vec![None]])
        .unwrap_err();
    assert!(err.contains("after start"), "{err}");
}

#[test]
fn connect_validates_ring_addr_overflow_and_ring_rkey_and_five_endpoint_topology() {
    use crate::execution::roce_fabric::{Fabric, Links, Shape, decode};

    // Ring-mode `connect()` rejects overflowing `ring_addr` and zero `ring_rkey`.
    let layout = roce_layout_for_abi(RoceSeqAbi::V15U64, 2, 4096, 0, 0).unwrap();
    let fabric = MockVerbs::new(false);
    let mut region0 = AlignedRegion::new_zeroed(layout.total_bytes as usize);
    let mut region1 = AlignedRegion::new_zeroed(layout.total_bytes as usize);
    let hca_names = ["mlx5_0"];
    let gids = [3i32];
    let make_ring_proxy = |rank: usize, region: &mut AlignedRegion| unsafe {
        let p = RoceProxy::create_with_backend_and_abi(
            fabric.clone(),
            RoceSeqAbi::V15U64,
            2,
            rank,
            &hca_names,
            &gids,
            0,
            1,
            region.as_mut_ptr(),
            layout.total_bytes,
            4096,
            0,
            0,
        )
        .unwrap();
        p.enable_ring().unwrap();
        p
    };
    let p0 = make_ring_proxy(0, &mut region0);
    let p1 = make_ring_proxy(1, &mut region1);
    let blob0 = RoceBlob::from_bytes(&p0.local_blob().unwrap()).unwrap();
    let base_blob1 = RoceBlob::from_bytes(&p1.local_blob().unwrap()).unwrap();
    let routes = [0i32, 0, 0, 0];
    let try_connect = |b0: RoceBlob, b1: RoceBlob| {
        let mut joined = Vec::with_capacity(ROCE_BLOB_BYTES * 2);
        joined.extend_from_slice(&b0.to_bytes());
        joined.extend_from_slice(&b1.to_bytes());
        p0.connect(&joined, &routes, 1)
    };

    let mut bad = base_blob1;
    bad.ring_addr = 0;
    assert!(
        try_connect(blob0, bad)
            .unwrap_err()
            .contains("experimental ring")
    );
    let mut bad = base_blob1;
    bad.ring_addr = u64::MAX - 16;
    assert!(try_connect(blob0, bad).unwrap_err().contains("ring_addr"));
    let mut bad = base_blob1;
    bad.ring_rkey[0] = 0;
    assert!(try_connect(blob0, bad).unwrap_err().contains("zero rkey"));

    // Five-endpoint peer record (4 active NICs + 1 orphan NIC) decodes, builds `Topology`,
    // binds into `set_expected_peer_ipv4s`, and verifies device 0's GID during `connect()`.
    let rank0_eps = decode(b"roce0 10.200.0.10/24 -\n").unwrap();
    let rank1_eps = decode(
        b"roce0 10.200.0.11/24 -\n\
          roce1 10.201.0.11/24 -\n\
          roce2 10.202.0.11/24 -\n\
          roce3 10.203.0.11/24 -\n\
          orphan 10.255.0.99/24 -\n",
    )
    .unwrap();
    assert_eq!(rank1_eps.len(), 5);
    let local_fabric = Fabric {
        endpoints: rank0_eps.clone(),
        gid_indices: vec![3],
        traffic_class: 0,
    };
    let topo = local_fabric
        .topology(&[rank0_eps, rank1_eps], 0, Shape::Mesh, Links::All)
        .unwrap();
    assert_eq!(topo.peer_ipv4s[1].len(), 5);
    p0.set_expected_peer_ipv4s(&topo.peer_ipv4s).unwrap();
    let err = try_connect(blob0, base_blob1).unwrap_err();
    assert!(err.contains("10.200.0.11"), "{err}");
    let mut matching = base_blob1;
    matching.gid[0] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 10, 200, 0, 11];
    try_connect(blob0, matching).unwrap();
}

/// What this host's proxy does early in an idle stretch: park on FEAT_WFxT Linux aarch64 cores
/// with a counter of at least 1 kHz, otherwise poll. Derived from the Linux arm64 ABI directly.
fn host_parks() -> bool {
    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    {
        let wfxt = unsafe { libc::getauxval(libc::AT_HWCAP2) } & (1 << 31) != 0;
        wfxt && crate::execution::host_wait::frequency() >= 1000
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "linux")))]
    {
        false
    }
}

/// Idle parks before the nap in the idle-loop tests: short enough that, even if every park ran to
/// its 1 ms deadline, the transition comes within about 64 ms.
const TEST_PARK_LIMIT: u64 = 64;

/// A two-rank cluster at `seq_abi` whose rank-0 proxy holds on idle iteration `hold_at`.
fn held_cluster(
    seq_abi: RoceSeqAbi,
    hold_at: u64,
    ring_mode: Option<bool>,
    hairpin: bool,
) -> (MockCluster, Arc<IdleProbe>) {
    let probe = Arc::new(IdleProbe::new(TEST_PARK_LIMIT, hold_at));
    let masks = [vec![0u8, 1], vec![1u8, 0]];
    let cluster = MockCluster::new_with_probe(
        seq_abi,
        2,
        ring_mode,
        if hairpin { Some(&masks[..]) } else { None },
        Arc::clone(&probe),
    );
    let deadline = Instant::now() + Duration::from_secs(10);
    while !probe.held.load(Ordering::Acquire) {
        assert!(
            !cluster.proxies[0].failed(),
            "{}",
            cluster.proxies[0].error()
        );
        assert!(
            Instant::now() < deadline,
            "proxy never reached idle iteration {hold_at}"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    (cluster, probe)
}

/// Ring rank 0's doorbell for sequence 1 with an op kind (10) the proxy rejects, at the cluster's
/// ABI, so dispatch shows as a failure naming that kind.
fn ring_rejected_doorbell(cluster: &MockCluster) {
    match cluster.seq_abi {
        RoceSeqAbi::V14U32 => {
            cluster
                .ctrl_word(0, CTRL_SLOT_NBYTES + 1)
                .store(64, Ordering::Relaxed);
            cluster
                .ctrl_word(0, CTRL_SLOT_KIND + 1)
                .store(99, Ordering::Relaxed);
            cluster.ctrl_word(0, CTRL_SEQ).store(1, Ordering::Release);
        }
        RoceSeqAbi::V15U64 | RoceSeqAbi::V16U64 => {
            cluster
                .ctrl15_u32(0, CTRL15_SLOT_NBYTES + 4)
                .store(64, Ordering::Relaxed);
            cluster
                .ctrl15_u32(0, CTRL15_SLOT_KIND + 4)
                .store(99, Ordering::Relaxed);
            cluster
                .ctrl15_u64(0, CTRL15_SEQ)
                .store(1, Ordering::Release);
        }
    }
}

#[test]
fn idle_proxy_parks_then_naps_and_dispatches_and_stops_in_each_wait() {
    let parks = host_parks();
    // (hold at, ring mode, hairpin pacing) -> expected (parking, napping) on that iteration.
    let cases: [(u64, Option<bool>, bool, (bool, bool)); 5] = [
        (16, None, false, (parks, false)),
        (TEST_PARK_LIMIT, None, false, (parks, false)),
        (TEST_PARK_LIMIT + 1, None, false, (false, parks)),
        (16, None, true, (false, false)),
        (16, Some(false), false, (false, false)),
    ];
    for seq_abi in [RoceSeqAbi::V14U32, RoceSeqAbi::V15U64] {
        for (hold_at, ring_mode, hairpin, expected) in cases {
            for dispatch in [true, false] {
                let label =
                    format!("{seq_abi:?} hold_at={hold_at} ring={ring_mode:?} hairpin={hairpin}");
                let (cluster, probe) = held_cluster(seq_abi, hold_at, ring_mode, hairpin);
                let held = (
                    probe.held_parking.load(Ordering::Relaxed),
                    probe.held_napping.load(Ordering::Relaxed),
                );
                assert_eq!(held, expected, "{label}");
                if dispatch {
                    // The doorbell rings while rank 0 is held, then it resumes into the selected
                    // wait.
                    ring_rejected_doorbell(&cluster);
                    probe.release.store(true, Ordering::Release);
                    let deadline = Instant::now() + Duration::from_secs(5);
                    while !cluster.proxies[0].failed() {
                        assert!(
                            Instant::now() < deadline,
                            "{label}: doorbell not dispatched"
                        );
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    assert!(
                        cluster.proxies[0]
                            .error()
                            .contains("unknown op kind 99 at seq 1"),
                        "{label}: {}",
                        cluster.proxies[0].error()
                    );
                } else {
                    // Stop while held: the proxy enters the selected wait once more and must end. A
                    // watchdog aborts the test process if `stop` (which joins the thread) hangs.
                    let stopped = Arc::new(AtomicBool::new(false));
                    let watchdog = {
                        let (stopped, label) = (Arc::clone(&stopped), label.clone());
                        std::thread::spawn(move || {
                            let deadline = Instant::now() + Duration::from_secs(10);
                            while !stopped.load(Ordering::Acquire) {
                                if Instant::now() > deadline {
                                    eprintln!(
                                        "{label}: RoceProxy::stop did not return within 10 s"
                                    );
                                    std::process::abort();
                                }
                                std::thread::sleep(Duration::from_millis(10));
                            }
                        })
                    };
                    cluster.proxies[0].stop();
                    stopped.store(true, Ordering::Release);
                    watchdog.join().unwrap();
                    assert!(
                        !cluster.proxies[0].failed(),
                        "{label}: {}",
                        cluster.proxies[0].error()
                    );
                }
            }
        }
    }
}

/// Smoke test: a doorbell rung shortly after the proxy resumes its idle loop is dispatched. On
/// cores with FEAT_WFxT the proxy is usually parked by then (the GPU-store wake itself is checked
/// in `host_wait`), but the test only asserts eventual dispatch.
#[test]
fn doorbell_rung_after_the_idle_loop_resumes_is_dispatched() {
    for seq_abi in [RoceSeqAbi::V14U32, RoceSeqAbi::V15U64] {
        let (cluster, probe) = held_cluster(seq_abi, 16, None, false);
        assert_eq!(probe.held_parking.load(Ordering::Relaxed), host_parks());
        probe.release.store(true, Ordering::Release);
        std::thread::sleep(Duration::from_millis(1));
        ring_rejected_doorbell(&cluster);
        let deadline = Instant::now() + Duration::from_secs(5);
        while !cluster.proxies[0].failed() {
            assert!(
                Instant::now() < deadline,
                "{seq_abi:?}: doorbell was not dispatched"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(
            cluster.proxies[0]
                .error()
                .contains("unknown op kind 99 at seq 1"),
            "{seq_abi:?}: {}",
            cluster.proxies[0].error()
        );
    }
}

#[cfg(all(target_arch = "aarch64", target_os = "linux"))]
mod wfet_wait {
    //! `host_wait::wait_change_wfet` on cores with FEAT_WFxT, against a bare `WFET` reference that
    //! no store can wake. Linux's event stream ends parks too; every bound scales with the measured
    //! background wake interval and is skipped, with a message, when that interval is too short to
    //! tell the behaviours apart. Bounds are on medians so that a few descheduled samples cannot
    //! fail them.
    use crate::execution::host_wait::{
        frequency, ticks, wait_change_wfet, wait_change_wfet_u64, wfxt_available,
    };
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

    #[repr(C, align(4096))]
    struct Page<T>(T);

    // Each word on its own page, so on its own exclusive reservation granule.
    static PARK_WORD: Page<AtomicU32> = Page(AtomicU32::new(5));
    static TRIAL_WORD: Page<AtomicU32> = Page(AtomicU32::new(u32::MAX));
    static CONTROL_WORD: Page<AtomicU32> = Page(AtomicU32::new(u32::MAX));
    static STORED_AT: Page<AtomicU64> = Page(AtomicU64::new(0));
    static PARK_WORD_64: Page<AtomicU64> = Page(AtomicU64::new(5 << 32 | 5));

    /// Bare WFET with no monitor armed: only events and the deadline end it.
    fn reference_wait(deadline: u64) {
        unsafe {
            std::arch::asm!(
                "clrex",
                "sevl",
                "wfe",
                ".inst 0xd5031009", // wfet x9
                in("x9") deadline,
                options(nostack),
            );
        }
    }

    fn median(mut v: Vec<u64>) -> u64 {
        v.sort_unstable();
        v[(v.len() - 1) / 2]
    }

    /// Median length in counter ticks of `n` parks with a deadline `slice` ticks away.
    fn median_park(reference: bool, slice: u64, n: usize) -> u64 {
        median(
            (0..n)
                .map(|_| {
                    let start = ticks();
                    if reference {
                        reference_wait(start + slice);
                    } else {
                        unsafe { wait_change_wfet(PARK_WORD.0.as_ptr(), 5, start + slice) };
                    }
                    ticks() - start
                })
                .collect(),
        )
    }

    /// Restrict the calling thread to `cpus`; false if the kernel refuses.
    fn pin_to(cpus: &[usize]) -> bool {
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            for &c in cpus {
                libc::CPU_SET(c, &mut set);
            }
            libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) == 0
        }
    }

    /// Restores the test thread's CPU affinity when dropped, including on a panic.
    struct AffinityGuard(Vec<usize>);

    impl Drop for AffinityGuard {
        fn drop(&mut self) {
            pin_to(&self.0);
        }
    }

    /// Spin until `word` holds `want` or `deadline` passes; false on timeout.
    fn await_value(word: &AtomicU32, want: u32, deadline: std::time::Instant) -> bool {
        while word.load(Ordering::Acquire) != want {
            if std::time::Instant::now() > deadline {
                return false;
            }
            std::hint::spin_loop();
        }
        true
    }

    fn allowed_cpus() -> Vec<usize> {
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            assert_eq!(
                libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set),
                0
            );
            (0..libc::CPU_SETSIZE as usize)
                .filter(|&c| libc::CPU_ISSET(c, &set))
                .collect()
        }
    }

    #[test]
    fn wait_change_wfet_returns_parks_honours_deadline_and_wakes_on_store() {
        if !wfxt_available() || frequency() < 1_000_000 {
            eprintln!("skipped: needs FEAT_WFxT and a counter of at least 1 MHz");
            return;
        }
        let f = frequency();
        let us = |t: u64| t as f64 * 1e6 / f as f64;
        let cpus = allowed_cpus();
        let _restore = AffinityGuard(cpus.clone());
        assert!(pin_to(&cpus[..1]), "could not pin the test thread");

        // A value that already differs returns at once: the best of three batches of 5000 calls
        // takes far less than 50 ms; parking on each call would take at least about 0.3 s.
        let best = (0..3)
            .map(|_| {
                let start = ticks();
                for _ in 0..5000 {
                    unsafe { wait_change_wfet(PARK_WORD.0.as_ptr(), 4, start + f) };
                }
                ticks() - start
            })
            .min()
            .unwrap();
        assert!(
            best < f / 20,
            "changed value parked: {:.0} us for 5000 calls",
            us(best)
        );

        let wake = median_park(true, f / 1000, 100);
        let park = median_park(false, f / 1000, 100);
        let short = wake / 8;
        let short_park = median_park(false, short, 400);
        eprintln!(
            "park, 1 ms deadline: median {:.1} us, reference {:.1} us; {:.1} us deadline: {:.1} us",
            us(park),
            us(wake),
            us(short),
            us(short_park)
        );
        let conclusive = wake >= f / 50_000; // background wakes at least 20 us apart
        if conclusive {
            // An unchanged value parks as long as the reference; a deadline at an eighth of the
            // wake interval ends most parks (ignored deadline: about eight deadlines).
            assert!(
                2 * park >= wake,
                "did not park: {:.1} us vs {:.1} us",
                us(park),
                us(wake)
            );
            assert!(
                short_park >= short / 4 && short_park <= 2 * short,
                "deadline not honoured"
            );
        } else {
            eprintln!(
                "park timing checks inconclusive: background wakes every {:.1} us",
                us(wake)
            );
        }

        // A store from another CPU ends a park through the exclusive monitor, far sooner than
        // the matched control parked in `reference_wait`. Reader and writer on two distinct CPUs.
        if cpus.len() < 2 {
            eprintln!("store trials skipped: fewer than two CPUs");
        } else {
            // Both sides of the handshake have deadlines, so neither thread can wait forever: the
            // writer gives up when a trial does not start, and the reader stops when the writer
            // reports a failed setup or a store does not arrive.
            const TRIALS: u32 = 50;
            let writer_cpu = cpus[1];
            let (ready_tx, ready_rx) = std::sync::mpsc::channel();
            let writer = std::thread::spawn(move || {
                let pinned = pin_to(&[writer_cpu]);
                ready_tx.send(pinned).unwrap();
                if !pinned {
                    return;
                }
                for i in 0..2 * TRIALS {
                    let word = if i % 2 == 1 {
                        &CONTROL_WORD.0
                    } else {
                        &TRIAL_WORD.0
                    };
                    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
                    if !await_value(word, 2 * i, deadline) {
                        return;
                    }
                    std::thread::sleep(std::time::Duration::from_micros(
                        200 + (i as u64 * 97) % 500,
                    ));
                    STORED_AT.0.store(ticks(), Ordering::Relaxed);
                    word.store(2 * i + 1, Ordering::Release);
                }
            });
            assert!(ready_rx.recv().unwrap(), "could not pin the writer thread");
            let (mut woken, mut control) = (Vec::new(), Vec::new());
            for i in 0..2 * TRIALS {
                let word = if i % 2 == 1 {
                    &CONTROL_WORD.0
                } else {
                    &TRIAL_WORD.0
                };
                word.store(2 * i, Ordering::Release);
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
                while word.load(Ordering::Acquire) == 2 * i {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "store trial {i} timed out"
                    );
                    if i % 2 == 1 {
                        reference_wait(ticks() + f / 1000);
                    } else {
                        unsafe { wait_change_wfet(word.as_ptr(), 2 * i, ticks() + f / 1000) };
                    }
                }
                let (now, at) = (ticks(), STORED_AT.0.load(Ordering::Acquire));
                if now >= at {
                    if i % 2 == 1 {
                        control.push(now - at)
                    } else {
                        woken.push(now - at)
                    }
                }
            }
            writer.join().unwrap();
            assert!(woken.len() >= 45 && control.len() >= 45);
            let (w, c) = (median(woken), median(control));
            eprintln!(
                "store seen after: median {:.1} us; control {:.1} us",
                us(w),
                us(c)
            );
            if conclusive && c >= f / 50_000 {
                assert!(
                    4 * w <= c,
                    "store did not wake the park: {:.1} vs {:.1} us",
                    us(w),
                    us(c)
                );
            } else {
                eprintln!(
                    "store-wake check inconclusive: background wakes alone take {:.1} us",
                    us(c)
                );
            }
        }
    }

    /// The 64-bit wait compares the whole word: a value differing in either half returns at once,
    /// and an unchanged one parks as long as the bare `WFET` reference.
    #[test]
    fn wait_change_wfet_u64_compares_the_whole_word_and_parks_on_an_unchanged_one() {
        if !wfxt_available() || frequency() < 1_000_000 {
            eprintln!("skipped: needs FEAT_WFxT and a counter of at least 1 MHz");
            return;
        }
        let f = frequency();
        let us = |t: u64| t as f64 * 1e6 / f as f64;
        let cpus = allowed_cpus();
        let _restore = AffinityGuard(cpus.clone());
        assert!(pin_to(&cpus[..1]), "could not pin the test thread");
        let word = PARK_WORD_64.0.as_ptr();
        let held = PARK_WORD_64.0.load(Ordering::Relaxed);
        // Values differing only in the high half, only in the low half, or in both return at
        // once: 5000 calls each take far less than 50 ms; parking would take at least 0.3 s.
        for old in [held ^ (1 << 40), held ^ 1, !held] {
            let best = (0..3)
                .map(|_| {
                    let start = ticks();
                    for _ in 0..5000 {
                        unsafe { wait_change_wfet_u64(word, old, start + f) };
                    }
                    ticks() - start
                })
                .min()
                .unwrap();
            assert!(
                best < f / 20,
                "{old:#x} parked: {:.0} us for 5000 calls",
                us(best)
            );
        }
        // An unchanged word parks: interleaved with the reference, so that both see the same
        // background wakes, the median of 200 parks with a 1 ms deadline is as long.
        let (mut wide, mut reference) = (Vec::new(), Vec::new());
        for i in 0..400 {
            let start = ticks();
            if i % 2 == 0 {
                unsafe { wait_change_wfet_u64(word, held, start + f / 1000) };
                wide.push(ticks() - start);
            } else {
                reference_wait(start + f / 1000);
                reference.push(ticks() - start);
            }
        }
        let (wide, reference) = (median(wide), median(reference));
        eprintln!(
            "unchanged u64 word, 1 ms deadline: median {:.1} us, reference {:.1} us",
            us(wide),
            us(reference)
        );
        if reference >= f / 50_000 {
            assert!(
                2 * wide >= reference,
                "u64 wait did not park: {:.1} us vs {:.1} us",
                us(wide),
                us(reference)
            );
        } else {
            eprintln!(
                "park timing check inconclusive: background wakes every {:.1} us",
                us(reference)
            );
        }
    }
}

fn spawn_star_cluster(
    seq_abi: RoceSeqAbi,
    world: usize,
    n_rail: usize,
    slot_bytes: u64,
) -> (Vec<AlignedRegion>, Vec<RoceProxy<MockVerbs>>, RoceLayout) {
    let layout = roce_layout_for_abi(seq_abi, world, slot_bytes, 0, 0).unwrap();
    let fabric = MockVerbs::new(false);
    let mut regions = Vec::with_capacity(world);
    let mut proxies = Vec::with_capacity(world);
    let hca_names: Vec<&str> = (0..n_rail)
        .map(|k| if k == 0 { "mock0" } else { "mock1" })
        .collect();
    let gids = vec![0i32; n_rail];
    for r in 0..world {
        fabric.set_current_rank(r);
        regions.push(AlignedRegion::new_zeroed(layout.total_bytes as usize));
        fabric.register_region_range(regions[r].as_ptr() as usize, layout.total_bytes as usize);
        let proxy = unsafe {
            RoceProxy::create_with_backend_abi_and_star(
                fabric.clone(),
                seq_abi,
                world,
                r,
                &hca_names,
                &gids,
                0,
                4,
                regions[r].as_mut_ptr(),
                layout.total_bytes,
                slot_bytes,
                0,
                0,
                Some(0),
            )
        }
        .unwrap();
        let expected_qps = if r == 0 {
            (world - 1) * n_rail * 4
        } else {
            n_rail * 4
        };
        assert_eq!(
            proxy.allocated_qp_count(),
            expected_qps,
            "star rank {r} must not allocate peer-to-peer QPs"
        );
        proxy.enable_star(0).unwrap();
        assert_eq!(proxy.allocated_qp_count(), expected_qps);
        proxies.push(proxy);
    }
    let mut all_blobs = Vec::with_capacity(world * ROCE_BLOB_BYTES);
    for p in &proxies {
        all_blobs.extend_from_slice(&p.local_blob().unwrap());
    }
    for (r, p) in proxies.iter().enumerate() {
        let mut routes = vec![-1i32; world * n_rail * 2];
        for peer in 0..world {
            if peer != r && (r == 0 || peer == 0) {
                for k in 0..n_rail {
                    routes[(peer * n_rail + k) * 2] = k as i32;
                    routes[(peer * n_rail + k) * 2 + 1] = k as i32;
                }
            }
        }
        // Star connect skips unlinked (r > 0 && peer > 0) pairs even with sentinel -1 routes.
        p.connect(&all_blobs, &routes, n_rail).unwrap();
        p.start().unwrap();
    }
    (regions, proxies, layout)
}

#[test]
fn hub_spoke_scatter_gather_and_zero_byte_peer_no_deadlock() {
    use super::abi::{
        CTRL16_HUB_RANK, CTRL16_PEER_NBYTES, CTRL16_PEER_OFFSET, KIND_HUB_SPOKE_GATHER,
        KIND_HUB_SPOKE_SCATTER, ROCE_MAX_PEERS,
    };

    let world = 3usize;
    let n_rail = 1usize;
    let slot_bytes = 8192u64;
    let (regions, proxies, layout) = spawn_star_cluster(RoceSeqAbi::V16U64, world, n_rail, slot_bytes);

    let wait_flag = |rank: usize, byte_off: u64, expected: u64| {
        let deadline = Instant::now() + Duration::from_secs(5);
        let atom = unsafe {
            &*(regions[rank].as_ptr().add(byte_off as usize) as *const AtomicU64)
        };
        while atom.load(Ordering::Acquire) != expected {
            for (r, p) in proxies.iter().enumerate() {
                if p.failed() {
                    panic!("rank {r} proxy failed: {}", p.error());
                }
            }
            assert!(Instant::now() < deadline, "timed out waiting for rank {rank} flag {expected}");
            std::thread::yield_now();
        }
    };

    // Seq 1 (slot 1): hub 0 scatters 4096 B to peer 1 at offset 0 and 0 B to peer 2 at offset 4096.
    let seq1 = 1u64;
    let slot1 = (seq1 & 1) as usize;
    unsafe {
        let send0 = (regions[0].as_ptr() as *mut u8)
            .add((layout.send_off + (slot1 as u64) * slot_bytes) as usize);
        std::slice::from_raw_parts_mut(send0, 4096).fill(0x5Au8);
        let ctrl0 = regions[0].as_ptr().add(layout.ctrl_off as usize);
        (&*(ctrl0.add(CTRL16_HUB_RANK) as *const AtomicU32)).store(0, Ordering::Relaxed);
        (&*(ctrl0.add(CTRL16_PEER_OFFSET + (slot1 * ROCE_MAX_PEERS + 1) * 8) as *const AtomicU64))
            .store(0, Ordering::Relaxed);
        (&*(ctrl0.add(CTRL16_PEER_NBYTES + (slot1 * ROCE_MAX_PEERS + 1) * 4) as *const AtomicU32))
            .store(4096, Ordering::Relaxed);
        (&*(ctrl0.add(CTRL16_PEER_OFFSET + (slot1 * ROCE_MAX_PEERS + 2) * 8) as *const AtomicU64))
            .store(4096, Ordering::Relaxed);
        (&*(ctrl0.add(CTRL16_PEER_NBYTES + (slot1 * ROCE_MAX_PEERS + 2) * 4) as *const AtomicU32))
            .store(0, Ordering::Relaxed);
        (&*(ctrl0.add(CTRL15_SLOT_KIND + slot1 * 4) as *const AtomicU32))
            .store(KIND_HUB_SPOKE_SCATTER, Ordering::Relaxed);
        (&*(ctrl0.add(CTRL15_SEQ) as *const AtomicU64)).store(seq1, Ordering::Release);
        // Compute peers advance seq1 in lockstep as receiver-only scatter participants.
        for peer in 1..world {
            let ctrl = regions[peer].as_ptr().add(layout.ctrl_off as usize);
            (&*(ctrl.add(CTRL16_HUB_RANK) as *const AtomicU32)).store(0, Ordering::Relaxed);
            (&*(ctrl.add(CTRL15_SLOT_KIND + slot1 * 4) as *const AtomicU32))
                .store(KIND_HUB_SPOKE_SCATTER, Ordering::Relaxed);
            (&*(ctrl.add(CTRL15_SEQ) as *const AtomicU64)).store(seq1, Ordering::Release);
        }
    }
    let hub_flag_off = layout.flag_off + (slot1 as u64) * (n_rail as u64) * ROCE_FLAG_STRIDE;
    wait_flag(1, hub_flag_off, seq1);
    wait_flag(2, hub_flag_off, seq1); // zero-byte peer still gets completion flag

    let recv1 = unsafe {
        let off = layout.recv_off + (slot1 as u64) * slot_bytes;
        std::slice::from_raw_parts(regions[1].as_ptr().add(off as usize), 4096)
    };
    assert!(recv1.iter().all(|&b| b == 0x5Au8));

    // Seq 2 (slot 0): peers 1 (2048 B) and 2 (0 B) gather back to hub 0; zero peer<->peer writes.
    let seq2 = 2u64;
    let slot2 = (seq2 & 1) as usize;
    unsafe {
        let send1 = (regions[1].as_ptr() as *mut u8)
            .add((layout.send_off + (slot2 as u64) * slot_bytes + 512) as usize);
        std::slice::from_raw_parts_mut(send1, 2048).fill(0xA5u8);
        for (peer, off, len) in [(1usize, 512u64, 2048u32), (2usize, 0u64, 0u32)] {
            let ctrl = regions[peer].as_ptr().add(layout.ctrl_off as usize);
            (&*(ctrl.add(CTRL16_HUB_RANK) as *const AtomicU32)).store(0, Ordering::Relaxed);
            (&*(ctrl.add(CTRL16_PEER_OFFSET + (slot2 * ROCE_MAX_PEERS) * 8) as *const AtomicU64))
                .store(off, Ordering::Relaxed);
            (&*(ctrl.add(CTRL16_PEER_NBYTES + (slot2 * ROCE_MAX_PEERS) * 4) as *const AtomicU32))
                .store(len, Ordering::Relaxed);
            (&*(ctrl.add(CTRL15_SLOT_KIND + slot2 * 4) as *const AtomicU32))
                .store(KIND_HUB_SPOKE_GATHER, Ordering::Relaxed);
            (&*(ctrl.add(CTRL15_SEQ) as *const AtomicU64)).store(seq2, Ordering::Release);
        }
        // Hub 0 advances seq2 in lockstep as receiver-only gather participant.
        let ctrl0 = regions[0].as_ptr().add(layout.ctrl_off as usize);
        (&*(ctrl0.add(CTRL16_HUB_RANK) as *const AtomicU32)).store(0, Ordering::Relaxed);
        (&*(ctrl0.add(CTRL15_SLOT_KIND + slot2 * 4) as *const AtomicU32))
            .store(KIND_HUB_SPOKE_GATHER, Ordering::Relaxed);
        (&*(ctrl0.add(CTRL15_SEQ) as *const AtomicU64)).store(seq2, Ordering::Release);
    }
    let p1_flag_on_hub =
        layout.flag_off + ((ROCE_SLOTS as u64) + slot2 as u64) * (n_rail as u64) * ROCE_FLAG_STRIDE;
    let p2_flag_on_hub = layout.flag_off
        + (2 * (ROCE_SLOTS as u64) + slot2 as u64) * (n_rail as u64) * ROCE_FLAG_STRIDE;
    wait_flag(0, p1_flag_on_hub, seq2);
    wait_flag(0, p2_flag_on_hub, seq2);

    let hub_recv_p1 = unsafe {
        let off = layout.recv_off + ((ROCE_SLOTS as u64) + slot2 as u64) * slot_bytes + 512;
        std::slice::from_raw_parts(regions[0].as_ptr().add(off as usize), 2048)
    };
    assert!(hub_recv_p1.iter().all(|&b| b == 0xA5u8));
    // Verify peer 1 and peer 2 never received flags from each other.
    let p2_flag_on_p1 = layout.flag_off
        + (2 * (ROCE_SLOTS as u64) + slot2 as u64) * (n_rail as u64) * ROCE_FLAG_STRIDE;
    let p1_flag_on_p2 =
        layout.flag_off + ((ROCE_SLOTS as u64) + slot2 as u64) * (n_rail as u64) * ROCE_FLAG_STRIDE;
    unsafe {
        assert_eq!(
            (&*(regions[1].as_ptr().add(p2_flag_on_p1 as usize) as *const AtomicU64))
                .load(Ordering::Acquire),
            0
        );
        assert_eq!(
            (&*(regions[2].as_ptr().add(p1_flag_on_p2 as usize) as *const AtomicU64))
                .load(Ordering::Acquire),
            0
        );
    }
    for p in proxies {
        p.stop();
    }
}


#[test]
fn hub_spoke_ops_rejected_on_v14_and_v15() {
    use super::abi::KIND_HUB_SPOKE_SCATTER;

    for seq_abi in [RoceSeqAbi::V14U32, RoceSeqAbi::V15U64] {
        let cluster = MockCluster::build(
            seq_abi, 2, 1, 4096, 0, 0, None, None, None, false, 0, None,
        );
        match seq_abi {
            RoceSeqAbi::V14U32 => {
                cluster
                    .ctrl_word(0, CTRL_SLOT_KIND + 1)
                    .store(KIND_HUB_SPOKE_SCATTER, Ordering::Relaxed);
                cluster.ctrl_word(0, CTRL_SEQ).store(1, Ordering::Release);
            }
            RoceSeqAbi::V15U64 | RoceSeqAbi::V16U64 => {
                cluster
                    .ctrl15_u32(0, CTRL15_SLOT_KIND + 4)
                    .store(KIND_HUB_SPOKE_SCATTER, Ordering::Relaxed);
                cluster
                    .ctrl15_u64(0, CTRL15_SEQ)
                    .store(1, Ordering::Release);
            }
        }
        let deadline = Instant::now() + Duration::from_secs(5);
        while !cluster.proxies[0].failed() {
            assert!(Instant::now() < deadline, "{seq_abi:?} did not reject KIND_HUB_SPOKE_SCATTER");
            std::thread::yield_now();
        }
        let err = cluster.proxies[0].error();
        assert!(err.contains("ABI 16"), "unexpected error on {seq_abi:?}: {err}");
    }
}

#[test]
fn hub_spoke_unequal_peer_layout_and_oob_sets_abort() {
    use super::abi::{
        CTRL16_HUB_RANK, CTRL16_PEER_NBYTES, CTRL16_PEER_OFFSET, CTRL16_PROXY_ABORT,
        KIND_HUB_SPOKE_SCATTER, ROCE_MAX_PEERS,
    };
    use super::PeerLayout;

    let hub_slot = 8192u64;
    let peer_slot = 4096u64;
    let hub_layout = roce_layout_for_abi(RoceSeqAbi::V16U64, 2, hub_slot, 0, 0).unwrap();
    let peer_layout = roce_layout_for_abi(RoceSeqAbi::V16U64, 2, peer_slot, 0, 0).unwrap();
    let fabric = MockVerbs::new(false);
    let mut regions = Vec::new();
    let mut proxies = Vec::new();
    for (r, lay, sb) in [(0usize, hub_layout, hub_slot), (1usize, peer_layout, peer_slot)] {
        fabric.set_current_rank(r);
        regions.push(AlignedRegion::new_zeroed(lay.total_bytes as usize));
        fabric.register_region_range(regions[r].as_ptr() as usize, lay.total_bytes as usize);
        let p = unsafe {
            RoceProxy::create_with_backend_abi_and_star(
                fabric.clone(),
                RoceSeqAbi::V16U64,
                2,
                r,
                &["mock0"],
                &[0],
                0,
                4,
                regions[r].as_mut_ptr(),
                lay.total_bytes,
                sb,
                0,
                0,
                Some(0),
            )
        }
        .unwrap();
        proxies.push(p);
    }
    proxies[0]
        .set_peer_layouts(&[
            PeerLayout {
                slot_bytes: hub_slot,
                recv_off: hub_layout.recv_off,
                flag_off: hub_layout.flag_off,
                credit_off: hub_layout.ctrl_off + CTRL15_CREDIT as u64,
                recv_region_len: hub_layout.total_bytes,
            },
            PeerLayout {
                slot_bytes: peer_slot,
                recv_off: peer_layout.recv_off,
                flag_off: peer_layout.flag_off,
                credit_off: peer_layout.ctrl_off + CTRL15_CREDIT as u64,
                recv_region_len: peer_layout.total_bytes,
            },
        ])
        .unwrap();
    let mut blobs = Vec::new();
    for p in &proxies {
        blobs.extend_from_slice(&p.local_blob().unwrap());
    }
    for (r, p) in proxies.iter().enumerate() {
        let routes = if r == 0 {
            vec![-1, -1, 0, 0]
        } else {
            vec![0, 0, -1, -1]
        };
        p.connect(&blobs, &routes, 1).unwrap();
        p.start().unwrap();
    }

    // Valid slice (2048 B at offset 2048) fits inside peer's 4096 B slot.
    let seq1 = 1u64;
    let slot1 = (seq1 & 1) as usize;
    unsafe {
        let send0 = (regions[0].as_ptr() as *mut u8)
            .add((hub_layout.send_off + (slot1 as u64) * hub_slot + 2048) as usize);
        std::slice::from_raw_parts_mut(send0, 2048).fill(0x3Cu8);
        let ctrl0 = regions[0].as_ptr().add(hub_layout.ctrl_off as usize);
        (&*(ctrl0.add(CTRL16_HUB_RANK) as *const AtomicU32)).store(0, Ordering::Relaxed);
        (&*(ctrl0.add(CTRL16_PEER_OFFSET + (slot1 * ROCE_MAX_PEERS + 1) * 8) as *const AtomicU64))
            .store(2048, Ordering::Relaxed);
        (&*(ctrl0.add(CTRL16_PEER_NBYTES + (slot1 * ROCE_MAX_PEERS + 1) * 4) as *const AtomicU32))
            .store(2048, Ordering::Relaxed);
        (&*(ctrl0.add(CTRL15_SLOT_KIND + slot1 * 4) as *const AtomicU32))
            .store(KIND_HUB_SPOKE_SCATTER, Ordering::Relaxed);
        (&*(ctrl0.add(CTRL15_SEQ) as *const AtomicU64)).store(seq1, Ordering::Release);
    }
    let flag_on_peer = peer_layout.flag_off + (slot1 as u64) * ROCE_FLAG_STRIDE;
    let deadline = Instant::now() + Duration::from_secs(5);
    unsafe {
        while (&*(regions[1].as_ptr().add(flag_on_peer as usize) as *const AtomicU64))
            .load(Ordering::Acquire)
            != seq1
        {
            assert!(Instant::now() < deadline, "valid unequal-slot scatter timed out");
            std::thread::yield_now();
        }
        let recv1 = std::slice::from_raw_parts(
            regions[1]
                .as_ptr()
                .add((peer_layout.recv_off + (slot1 as u64) * peer_slot + 2048) as usize),
            2048,
        );
        assert!(recv1.iter().all(|&b| b == 0x3Cu8));
    }

    // OOB slice (6144 B fits hub's 8192 B slot, exceeds peer's 4096 B slot) MUST fail + set CTRL16_PROXY_ABORT.
    let seq2 = 2u64;
    let slot2 = (seq2 & 1) as usize;
    unsafe {
        let ctrl0 = regions[0].as_ptr().add(hub_layout.ctrl_off as usize);
        (&*(ctrl0.add(CTRL16_PEER_OFFSET + (slot2 * ROCE_MAX_PEERS + 1) * 8) as *const AtomicU64))
            .store(0, Ordering::Relaxed);
        (&*(ctrl0.add(CTRL16_PEER_NBYTES + (slot2 * ROCE_MAX_PEERS + 1) * 4) as *const AtomicU32))
            .store(6144, Ordering::Relaxed);
        (&*(ctrl0.add(CTRL15_SLOT_KIND + slot2 * 4) as *const AtomicU32))
            .store(KIND_HUB_SPOKE_SCATTER, Ordering::Relaxed);
        (&*(ctrl0.add(CTRL15_SEQ) as *const AtomicU64)).store(seq2, Ordering::Release);
    }
    let deadline2 = Instant::now() + Duration::from_secs(5);
    while !proxies[0].failed() {
        assert!(Instant::now() < deadline2, "OOB peer write did not fail proxy");
        std::thread::yield_now();
    }
    let abort_word = unsafe {
        (&*(regions[0]
            .as_ptr()
            .add(hub_layout.ctrl_off as usize + CTRL16_PROXY_ABORT) as *const AtomicU64))
            .load(Ordering::Acquire)
    };
    assert_ne!(abort_word, 0, "CTRL16_PROXY_ABORT must be set on OOB destination write");
    assert!(proxies[0].error().contains("out of bounds"));
    for p in proxies {
        p.stop();
    }
}


#[test]
fn hub_spoke_two_slot_credit_holds_seq3_until_release() {
    use super::abi::{
        CTRL16_HUB_RANK, CTRL16_PEER_NBYTES, CTRL16_PEER_OFFSET, KIND_HUB_SPOKE_SCATTER,
        ROCE_MAX_PEERS,
    };

    let slot_bytes = 4096u64;
    let (regions, proxies, layout) = spawn_star_cluster(RoceSeqAbi::V16U64, 2, 1, slot_bytes);
    let wait_flag = |rank: usize, byte_off: u64, expected: u64| {
        let deadline = Instant::now() + Duration::from_secs(5);
        let atom = unsafe { &*(regions[rank].as_ptr().add(byte_off as usize) as *const AtomicU64) };
        while atom.load(Ordering::Acquire) != expected {
            for (r, p) in proxies.iter().enumerate() {
                if p.failed() {
                    panic!("rank {r} proxy failed: {}", p.error());
                }
            }
            assert!(Instant::now() < deadline, "timed out waiting for flag {expected}");
            std::thread::yield_now();
        }
    };
    let submit_scatter = |seq: u64, fill: u8| {
        let slot = (seq & 1) as usize;
        unsafe {
            let send0 = (regions[0].as_ptr() as *mut u8)
                .add((layout.send_off + (slot as u64) * slot_bytes) as usize);
            std::slice::from_raw_parts_mut(send0, 1024).fill(fill);
            let ctrl0 = regions[0].as_ptr().add(layout.ctrl_off as usize);
            (&*(ctrl0.add(CTRL16_HUB_RANK) as *const AtomicU32)).store(0, Ordering::Relaxed);
            (&*(ctrl0.add(CTRL16_PEER_OFFSET + (slot * ROCE_MAX_PEERS + 1) * 8) as *const AtomicU64))
                .store(0, Ordering::Relaxed);
            (&*(ctrl0.add(CTRL16_PEER_NBYTES + (slot * ROCE_MAX_PEERS + 1) * 4) as *const AtomicU32))
                .store(1024, Ordering::Relaxed);
            (&*(ctrl0.add(CTRL15_SLOT_KIND + slot * 4) as *const AtomicU32))
                .store(KIND_HUB_SPOKE_SCATTER, Ordering::Relaxed);
            (&*(ctrl0.add(CTRL15_SEQ) as *const AtomicU64)).store(seq, Ordering::Release);
        }
    };

    submit_scatter(1, 0x11);
    wait_flag(1, layout.flag_off + ROCE_FLAG_STRIDE, 1);
    submit_scatter(2, 0x22);
    wait_flag(1, layout.flag_off, 2);

    // Submit seq=3 (reuses slot 1) while peer 1 has NOT released credit >= 1.
    submit_scatter(3, 0x33);
    std::thread::sleep(Duration::from_millis(80));
    unsafe {
        let recv1_slot1 = std::slice::from_raw_parts(
            regions[1]
                .as_ptr()
                .add((layout.recv_off + slot_bytes) as usize),
            1024,
        );
        assert!(
            recv1_slot1.iter().all(|&b| b == 0x11),
            "seq=3 must NOT overwrite peer slot 1 before credit release"
        );
        // Release peer 1 local credit for seq=1 -> proxy forwards to hub -> seq=3 completes.
        let credit1_off = layout.ctrl_off as usize + CTRL15_CREDIT + 8;
        (&*(regions[1].as_ptr().add(credit1_off) as *const AtomicU64)).store(1, Ordering::Release);
    }
    wait_flag(1, layout.flag_off + ROCE_FLAG_STRIDE, 3);
    unsafe {
        let recv1_slot1 = std::slice::from_raw_parts(
            regions[1]
                .as_ptr()
                .add((layout.recv_off + slot_bytes) as usize),
            1024,
        );
        assert!(recv1_slot1.iter().all(|&b| b == 0x33));
    }
    for p in proxies {
        p.stop();
    }
}

#[test]
fn hub_spoke_credits_flush_during_idle_across_seq1_to_seq6() {
    use super::abi::{
        CTRL16_HUB_RANK, CTRL16_PEER_NBYTES, CTRL16_PEER_OFFSET, CTRL16_PROXY_ABORT,
        KIND_HUB_SPOKE_GATHER, KIND_HUB_SPOKE_SCATTER, ROCE_MAX_PEERS,
    };

    let world = 3usize;
    let n_rail = 1usize;
    let slot_bytes = 4096u64;
    let (regions, proxies, layout) =
        spawn_star_cluster(RoceSeqAbi::V16U64, world, n_rail, slot_bytes);

    let wait_u64 = |rank: usize, byte_off: u64, expected: u64, label: &str| {
        let deadline = Instant::now() + Duration::from_secs(5);
        let atom = unsafe { &*(regions[rank].as_ptr().add(byte_off as usize) as *const AtomicU64) };
        while atom.load(Ordering::Acquire) != expected {
            for (r, p) in proxies.iter().enumerate() {
                if p.failed() {
                    panic!("rank {r} proxy failed during {label}: {}", p.error());
                }
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for {label} on rank {rank} offset {byte_off} expected {expected}"
            );
            std::thread::yield_now();
        }
    };
    let write_local_credit = |rank: usize, credit: u64| unsafe {
        let off = layout.ctrl_off as usize + CTRL15_CREDIT + rank * 8;
        (&*(regions[rank].as_ptr().add(off) as *const AtomicU64)).store(credit, Ordering::Release);
    };
    let credit_off_for = |src_rank: usize| layout.ctrl_off + (CTRL15_CREDIT + src_rank * 8) as u64;

    for round in 0..3u64 {
        let scatter_seq = round * 2 + 1;
        let gather_seq = round * 2 + 2;
        let s_slot = (scatter_seq & 1) as usize;
        let g_slot = (gather_seq & 1) as usize;
        let s_fill = (0x10 + round as u8 * 0x11) & 0xff;
        let g_fill = (0x80 + round as u8 * 0x11) & 0xff;

        // Scatter: hub 0 -> peers 1 and 2.
        unsafe {
            let send0 = (regions[0].as_ptr() as *mut u8)
                .add((layout.send_off + (s_slot as u64) * slot_bytes) as usize);
            std::slice::from_raw_parts_mut(send0, 1024).fill(s_fill);
            let ctrl0 = regions[0].as_ptr().add(layout.ctrl_off as usize);
            (&*(ctrl0.add(CTRL16_HUB_RANK) as *const AtomicU32)).store(0, Ordering::Relaxed);
            for peer in 1..world {
                (&*(ctrl0.add(CTRL16_PEER_OFFSET + (s_slot * ROCE_MAX_PEERS + peer) * 8)
                    as *const AtomicU64))
                    .store(0, Ordering::Relaxed);
                (&*(ctrl0.add(CTRL16_PEER_NBYTES + (s_slot * ROCE_MAX_PEERS + peer) * 4)
                    as *const AtomicU32))
                    .store(1024, Ordering::Relaxed);
            }
            (&*(ctrl0.add(CTRL15_SLOT_KIND + s_slot * 4) as *const AtomicU32))
                .store(KIND_HUB_SPOKE_SCATTER, Ordering::Relaxed);
            (&*(ctrl0.add(CTRL15_SEQ) as *const AtomicU64)).store(scatter_seq, Ordering::Release);
            for peer in 1..world {
                let ctrl = regions[peer].as_ptr().add(layout.ctrl_off as usize);
                (&*(ctrl.add(CTRL16_HUB_RANK) as *const AtomicU32)).store(0, Ordering::Relaxed);
                (&*(ctrl.add(CTRL15_SLOT_KIND + s_slot * 4) as *const AtomicU32))
                    .store(KIND_HUB_SPOKE_SCATTER, Ordering::Relaxed);
                (&*(ctrl.add(CTRL15_SEQ) as *const AtomicU64))
                    .store(scatter_seq, Ordering::Release);
            }
        }
        let hub_flag_off = layout.flag_off + (s_slot as u64) * (n_rail as u64) * ROCE_FLAG_STRIDE;
        for peer in 1..world {
            wait_u64(peer, hub_flag_off, scatter_seq, "scatter flag");
            let recv = unsafe {
                std::slice::from_raw_parts(
                    regions[peer]
                        .as_ptr()
                        .add((layout.recv_off + (s_slot as u64) * slot_bytes) as usize),
                    1024,
                )
            };
            assert!(recv.iter().all(|&b| b == s_fill));
            // Write peer local credit while proxy is idle (before gather doorbell).
            write_local_credit(peer, scatter_seq);
            wait_u64(0, credit_off_for(peer), scatter_seq, "idle peer scatter credit");
        }

        // Gather: peers 1 and 2 -> hub 0.
        unsafe {
            for peer in 1..world {
                let send = (regions[peer].as_ptr() as *mut u8)
                    .add((layout.send_off + (g_slot as u64) * slot_bytes) as usize);
                std::slice::from_raw_parts_mut(send, 512).fill(g_fill.wrapping_add(peer as u8));
                let ctrl = regions[peer].as_ptr().add(layout.ctrl_off as usize);
                (&*(ctrl.add(CTRL16_HUB_RANK) as *const AtomicU32)).store(0, Ordering::Relaxed);
                (&*(ctrl.add(CTRL16_PEER_OFFSET + (g_slot * ROCE_MAX_PEERS) * 8)
                    as *const AtomicU64))
                    .store(0, Ordering::Relaxed);
                (&*(ctrl.add(CTRL16_PEER_NBYTES + (g_slot * ROCE_MAX_PEERS) * 4)
                    as *const AtomicU32))
                    .store(512, Ordering::Relaxed);
                (&*(ctrl.add(CTRL15_SLOT_KIND + g_slot * 4) as *const AtomicU32))
                    .store(KIND_HUB_SPOKE_GATHER, Ordering::Relaxed);
                (&*(ctrl.add(CTRL15_SEQ) as *const AtomicU64)).store(gather_seq, Ordering::Release);
            }
            let ctrl0 = regions[0].as_ptr().add(layout.ctrl_off as usize);
            (&*(ctrl0.add(CTRL16_HUB_RANK) as *const AtomicU32)).store(0, Ordering::Relaxed);
            (&*(ctrl0.add(CTRL15_SLOT_KIND + g_slot * 4) as *const AtomicU32))
                .store(KIND_HUB_SPOKE_GATHER, Ordering::Relaxed);
            (&*(ctrl0.add(CTRL15_SEQ) as *const AtomicU64)).store(gather_seq, Ordering::Release);
        }
        for peer in 1..world {
            let p_flag = layout.flag_off
                + ((peer as u64) * (ROCE_SLOTS as u64) + g_slot as u64)
                    * (n_rail as u64)
                    * ROCE_FLAG_STRIDE;
            wait_u64(0, p_flag, gather_seq, "gather flag");
            let recv0 = unsafe {
                let off = layout.recv_off
                    + ((peer as u64) * (ROCE_SLOTS as u64) + g_slot as u64) * slot_bytes;
                std::slice::from_raw_parts(regions[0].as_ptr().add(off as usize), 512)
            };
            assert!(recv0.iter().all(|&b| b == g_fill.wrapping_add(peer as u8)));
        }
        // Flush hub local credit AND peer local credits while all proxies are idle (no new seq!).
        write_local_credit(0, gather_seq);
        for peer in 1..world {
            wait_u64(peer, credit_off_for(0), gather_seq, "idle hub gather credit");
            write_local_credit(peer, gather_seq);
            wait_u64(0, credit_off_for(peer), gather_seq, "idle peer gather credit");
        }
    }

    for (r, p) in proxies.iter().enumerate() {
        assert!(!p.failed(), "rank {r} failed: {}", p.error());
        let abort_word = unsafe {
            (&*(regions[r]
                .as_ptr()
                .add(layout.ctrl_off as usize + CTRL16_PROXY_ABORT) as *const AtomicU64))
                .load(Ordering::Acquire)
        };
        assert_eq!(abort_word, 0, "unexpected proxy abort on rank {r}");
    }
    for p in proxies {
        p.stop();
    }
}
