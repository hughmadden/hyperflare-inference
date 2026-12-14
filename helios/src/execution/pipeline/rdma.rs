/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Native RoCEv2 RDMA boundary transport with multi-rail striping and clean TCP fallback.

use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use crate::execution::roce_proxy::verbs::{
    IBV_ACCESS_LOCAL_WRITE, IBV_ACCESS_REMOTE_WRITE, IBV_PORT_ACTIVE, IBV_QP_ACCESS_FLAGS,
    IBV_QP_AV, IBV_QP_DEST_QPN, IBV_QP_MAX_DEST_RD_ATOMIC, IBV_QP_MAX_QP_RD_ATOMIC,
    IBV_QP_MIN_RNR_TIMER, IBV_QP_PATH_MTU, IBV_QP_PKEY_INDEX, IBV_QP_PORT, IBV_QP_RETRY_CNT,
    IBV_QP_RNR_RETRY, IBV_QP_RQ_PSN, IBV_QP_SQ_PSN, IBV_QP_STATE, IBV_QP_TIMEOUT, IBV_QPS_INIT,
    IBV_QPS_RTR, IBV_QPS_RTS, IBV_QPT_RC, IBV_SEND_SIGNALED, IBV_WC_SUCCESS, IBV_WR_RDMA_WRITE,
    IbvAhAttr, IbvContext, IbvCq, IbvDevice, IbvGlobalRoute, IbvMr, IbvPd, IbvPortAttr, IbvQp,
    IbvQpAttr, IbvQpCap, IbvQpInitAttr, IbvRdmaWr, IbvSendWr, IbvSge, IbvWc,
};
use crate::Result;

use super::numa::{BoundaryBuffer, sysfs_ib_numa_node};
use super::protocol::{
    MAX_STAGE_RAILS, STEP_TIMEOUT, SliceReader, is_allowed_stage_ip, stage_err, write_u32,
    write_u64,
};
use super::transport::split_stripe_ranges;

pub(super) const DEFAULT_RDMA_MIN_BYTES: usize = 128 * 1024;
const ROCE_PORT: u8 = 1;
const PREFERRED_ROCE_GID_INDEX: u8 = 3;
const INITIAL_RECV_WR_DEPTH: usize = 16;
const MAX_RDMA_SEND_WR: u32 = 64;
const MAX_RDMA_RECV_WR: u32 = 32;
const RDMA_CHUNK_FALLBACK_BYTES: usize = 32 * 1024 * 1024;
const IBV_LINK_LAYER_ETHERNET: u8 = 2;
const IBV_WR_RDMA_WRITE_WITH_IMM: u32 = 1;
const IBV_WC_RECV_RDMA_WITH_IMM: u32 = 129;

#[repr(C)]
#[derive(Clone, Copy)]
struct IbvGid {
    raw: [u8; 16],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct IbvRecvWr {
    wr_id: u64,
    next: *mut IbvRecvWr,
    sg_list: *mut IbvSge,
    num_sge: c_int,
}

const _: () = assert!(std::mem::size_of::<IbvRecvWr>() == 32);
const _: () = assert!(std::mem::offset_of!(IbvRecvWr, wr_id) == 0);
const _: () = assert!(std::mem::offset_of!(IbvRecvWr, next) == 8);
const _: () = assert!(std::mem::offset_of!(IbvRecvWr, sg_list) == 16);
const _: () = assert!(std::mem::offset_of!(IbvRecvWr, num_sge) == 24);
const _: () = assert!(std::mem::size_of::<IbvWc>() == 48);
const _: () = assert!(std::mem::offset_of!(IbvWc, opcode) == 12);
const _: () = assert!(std::mem::offset_of!(IbvWc, vendor_err) == 16);
const _: () = assert!(std::mem::offset_of!(IbvWc, _rest) == 20);

fn wc_imm_data(wc: &IbvWc) -> u32 {
    u32::from_ne_bytes(wc._rest[4..8].try_into().unwrap())
}

pub(crate) fn encode_rdma_imm(seq: u64, slot: u8) -> u32 {
    let slot_bits = u32::from(slot & 0x3) << 28;
    let seq_bits = (seq as u32) & 0x0fff_ffff;
    slot_bits | seq_bits | 0x8000_0000
}

#[derive(Clone, Debug)]
pub(crate) struct DiscoveredHca {
    pub dev_name: String,
    pub numa_node: Option<usize>,
    pub port_num: u8,
    pub gid_index: u8,
    pub gid: [u8; 16],
    pub lid: u16,
    pub mtu: u32,
    pub max_msg_sz: u32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct RdmaMrInfo {
    pub mr_id: u64,
    pub local_addr: u64,
    pub lkey: u32,
    pub rkey: u32,
    pub len: usize,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct RdmaQpCreated {
    pub qp_id: u64,
    pub qp_num: u32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct RdmaWriteChunk {
    pub local_addr: u64,
    pub length: u32,
    pub lkey: u32,
    pub remote_addr: u64,
    pub rkey: u32,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct RdmaWc {
    #[allow(dead_code)]
    pub wr_id: u64,
    pub status: u32,
    pub opcode: u32,
    pub vendor_err: u32,
    pub imm_data: u32,
}

pub(crate) trait RdmaFabric: Send + Sync {
    fn discover_rails(&self, hint_devs: &[String]) -> Result<Vec<DiscoveredHca>>;
    fn open_hca(&self, spec: &DiscoveredHca) -> Result<u64>;
    /// # Safety
    /// Caller guarantees `addr..addr+len` stays mapped and unmodified in location until `dereg_mr`.
    unsafe fn reg_mr(&self, hca_id: u64, addr: *mut u8, len: usize) -> Result<RdmaMrInfo>;
    fn dereg_mr(&self, hca_id: u64, mr_id: u64);
    fn create_cq(&self, hca_id: u64, cqe: i32) -> Result<u64>;
    fn destroy_cq(&self, hca_id: u64, cq_id: u64);
    fn create_qp(
        &self,
        hca_id: u64,
        send_cq: u64,
        recv_cq: u64,
        max_send_wr: u32,
        max_recv_wr: u32,
    ) -> Result<RdmaQpCreated>;
    #[allow(clippy::too_many_arguments)]
    fn connect_qp(
        &self,
        qp_id: u64,
        port_num: u8,
        sgid_index: u8,
        path_mtu: u32,
        dest_qp_num: u32,
        dlid: u16,
        dgid: [u8; 16],
    ) -> Result<()>;
    fn destroy_qp(&self, qp_id: u64);
    fn close_hca(&self, hca_id: u64);
    fn post_recv_empty(&self, qp_id: u64, wr_id: u64) -> Result<()>;
    fn post_rdma_write_imm(
        &self,
        qp_id: u64,
        chunks: &[RdmaWriteChunk],
        imm_data: u32,
        wr_id: u64,
    ) -> Result<()>;
    fn poll_cq(&self, cq_id: u64, out: &mut [RdmaWc]) -> Result<usize>;
    fn wc_status_str(&self, status: u32) -> String;
}

struct LiveVerbsFns {
    _handle: *mut c_void,
    get_device_list: unsafe extern "C" fn(*mut c_int) -> *mut *mut IbvDevice,
    get_device_name: unsafe extern "C" fn(*mut IbvDevice) -> *const c_char,
    free_device_list: unsafe extern "C" fn(*mut *mut IbvDevice),
    open_device: unsafe extern "C" fn(*mut IbvDevice) -> *mut IbvContext,
    close_device: unsafe extern "C" fn(*mut IbvContext) -> c_int,
    query_port: unsafe extern "C" fn(*mut IbvContext, u8, *mut IbvPortAttr) -> c_int,
    query_gid: unsafe extern "C" fn(*mut IbvContext, u8, c_int, *mut IbvGid) -> c_int,
    alloc_pd: unsafe extern "C" fn(*mut IbvContext) -> *mut IbvPd,
    dealloc_pd: unsafe extern "C" fn(*mut IbvPd) -> c_int,
    reg_mr: unsafe extern "C" fn(*mut IbvPd, *mut c_void, usize, c_int) -> *mut IbvMr,
    dereg_mr: unsafe extern "C" fn(*mut IbvMr) -> c_int,
    create_cq:
        unsafe extern "C" fn(*mut IbvContext, c_int, *mut c_void, *mut c_void, c_int) -> *mut IbvCq,
    destroy_cq: unsafe extern "C" fn(*mut IbvCq) -> c_int,
    create_qp: unsafe extern "C" fn(*mut IbvPd, *mut IbvQpInitAttr) -> *mut IbvQp,
    destroy_qp: unsafe extern "C" fn(*mut IbvQp) -> c_int,
    modify_qp: unsafe extern "C" fn(*mut IbvQp, *mut IbvQpAttr, c_int) -> c_int,
    wc_status_str: unsafe extern "C" fn(u32) -> *const c_char,
}

unsafe impl Send for LiveVerbsFns {}
unsafe impl Sync for LiveVerbsFns {}

static STAGE_LIBIBVERBS: OnceLock<std::result::Result<LiveVerbsFns, String>> = OnceLock::new();

unsafe fn load_sym_v11(handle: *mut c_void, name: &CStr, ver: &CStr) -> *mut c_void {
    #[cfg(target_env = "gnu")]
    let sym = unsafe { libc::dlvsym(handle, name.as_ptr(), ver.as_ptr()) };
    #[cfg(not(target_env = "gnu"))]
    let sym = std::ptr::null_mut();
    if !sym.is_null() {
        return sym;
    }
    unsafe { libc::dlsym(handle, name.as_ptr()) }
}

fn load_stage_libibverbs() -> std::result::Result<LiveVerbsFns, String> {
    let soname = CStr::from_bytes_with_nul(b"libibverbs.so.1\0").unwrap();
    let handle = unsafe { libc::dlopen(soname.as_ptr(), libc::RTLD_NOW | libc::RTLD_GLOBAL) };
    if handle.is_null() {
        return Err("cannot load libibverbs.so.1".into());
    }
    let ver11 = CStr::from_bytes_with_nul(b"IBVERBS_1.1\0").unwrap();
    macro_rules! sym {
        ($name:literal, $ty:ty) => {{
            let cname = CString::new($name).unwrap();
            let ptr = unsafe { load_sym_v11(handle, &cname, ver11) };
            if ptr.is_null() {
                unsafe { libc::dlclose(handle) };
                return Err(format!("libibverbs.so.1 missing symbol {}", $name));
            }
            unsafe { std::mem::transmute::<*mut c_void, $ty>(ptr) }
        }};
    }
    Ok(LiveVerbsFns {
        _handle: handle,
        get_device_list: sym!("ibv_get_device_list", unsafe extern "C" fn(*mut c_int) -> *mut *mut IbvDevice),
        get_device_name: sym!("ibv_get_device_name", unsafe extern "C" fn(*mut IbvDevice) -> *const c_char),
        free_device_list: sym!("ibv_free_device_list", unsafe extern "C" fn(*mut *mut IbvDevice)),
        open_device: sym!("ibv_open_device", unsafe extern "C" fn(*mut IbvDevice) -> *mut IbvContext),
        close_device: sym!("ibv_close_device", unsafe extern "C" fn(*mut IbvContext) -> c_int),
        query_port: sym!("ibv_query_port", unsafe extern "C" fn(*mut IbvContext, u8, *mut IbvPortAttr) -> c_int),
        query_gid: sym!("ibv_query_gid", unsafe extern "C" fn(*mut IbvContext, u8, c_int, *mut IbvGid) -> c_int),
        alloc_pd: sym!("ibv_alloc_pd", unsafe extern "C" fn(*mut IbvContext) -> *mut IbvPd),
        dealloc_pd: sym!("ibv_dealloc_pd", unsafe extern "C" fn(*mut IbvPd) -> c_int),
        reg_mr: sym!("ibv_reg_mr", unsafe extern "C" fn(*mut IbvPd, *mut c_void, usize, c_int) -> *mut IbvMr),
        dereg_mr: sym!("ibv_dereg_mr", unsafe extern "C" fn(*mut IbvMr) -> c_int),
        create_cq: sym!("ibv_create_cq", unsafe extern "C" fn(*mut IbvContext, c_int, *mut c_void, *mut c_void, c_int) -> *mut IbvCq),
        destroy_cq: sym!("ibv_destroy_cq", unsafe extern "C" fn(*mut IbvCq) -> c_int),
        create_qp: sym!("ibv_create_qp", unsafe extern "C" fn(*mut IbvPd, *mut IbvQpInitAttr) -> *mut IbvQp),
        destroy_qp: sym!("ibv_destroy_qp", unsafe extern "C" fn(*mut IbvQp) -> c_int),
        modify_qp: sym!("ibv_modify_qp", unsafe extern "C" fn(*mut IbvQp, *mut IbvQpAttr, c_int) -> c_int),
        wc_status_str: sym!("ibv_wc_status_str", unsafe extern "C" fn(u32) -> *const c_char),
    })
}

fn ensure_stage_verbs() -> Result<&'static LiveVerbsFns> {
    STAGE_LIBIBVERBS
        .get_or_init(load_stage_libibverbs)
        .as_ref()
        .map_err(|e| stage_err(e.clone()))
}

fn gid_ipv4(gid: &[u8; 16]) -> Option<Ipv4Addr> {
    if gid[..10] == [0; 10] && gid[10] == 0xff && gid[11] == 0xff {
        Some(Ipv4Addr::new(gid[12], gid[13], gid[14], gid[15]))
    } else {
        None
    }
}

fn is_valid_roce_gid(gid: &[u8; 16]) -> bool {
    if gid.iter().all(|&b| b == 0) {
        return false;
    }
    if let Some(v4) = gid_ipv4(gid) {
        return !v4.is_unspecified() && is_allowed_stage_ip(IpAddr::V4(v4));
    }
    true
}

fn sysfs_gid_is_rocev2(dev_name: &str, port: u8, idx: usize) -> bool {
    let path = format!("/sys/class/infiniband/{dev_name}/ports/{port}/gid_attrs/types/{idx}");
    match std::fs::read_to_string(path) {
        Ok(raw) => raw.trim().eq_ignore_ascii_case("RoCE v2"),
        Err(_) => false,
    }
}

struct LiveHcaSlot {
    ctx: *mut IbvContext,
    pd: *mut IbvPd,
}

#[derive(Default)]
struct LiveHandleRegistry {
    next_id: u64,
    hcas: HashMap<u64, LiveHcaSlot>,
    mrs: HashMap<u64, *mut IbvMr>,
    cqs: HashMap<u64, *mut IbvCq>,
    qps: HashMap<u64, *mut IbvQp>,
}

unsafe impl Send for LiveHandleRegistry {}

#[derive(Default)]
pub(crate) struct LiveRdmaFabric {
    handles: Mutex<LiveHandleRegistry>,
}

impl LiveRdmaFabric {
    fn alloc_id(reg: &mut LiveHandleRegistry) -> u64 {
        reg.next_id += 1;
        reg.next_id
    }
}

impl RdmaFabric for LiveRdmaFabric {
    fn discover_rails(&self, hint_devs: &[String]) -> Result<Vec<DiscoveredHca>> {
        let api = ensure_stage_verbs()?;
        let mut num: c_int = 0;
        let list = unsafe { (api.get_device_list)(&mut num) };
        if list.is_null() {
            return Err(stage_err("ibv_get_device_list failed"));
        }
        let mut candidates = Vec::new();
        for i in 0..(num.max(0) as usize) {
            let dev = unsafe { *list.add(i) };
            let name = unsafe { CStr::from_ptr((api.get_device_name)(dev)) }
                .to_string_lossy()
                .into_owned();
            if !hint_devs.is_empty() && !hint_devs.contains(&name) {
                continue;
            }
            let ctx = unsafe { (api.open_device)(dev) };
            if ctx.is_null() {
                continue;
            }
            let mut port: IbvPortAttr = unsafe { std::mem::zeroed() };
            let port_ok = unsafe { (api.query_port)(ctx, ROCE_PORT, &mut port) } == 0
                && port.state == IBV_PORT_ACTIVE
                && port.link_layer == IBV_LINK_LAYER_ETHERNET;
            if port_ok {
                let tbl_len = (port.gid_tbl_len.max(0) as usize).min(32);
                let mut order: Vec<usize> = Vec::new();
                if usize::from(PREFERRED_ROCE_GID_INDEX) < tbl_len {
                    order.push(usize::from(PREFERRED_ROCE_GID_INDEX));
                }
                for idx in 0..tbl_len {
                    if idx != usize::from(PREFERRED_ROCE_GID_INDEX) {
                        order.push(idx);
                    }
                }
                let mut picked = None;
                for idx in order {
                    if !sysfs_gid_is_rocev2(&name, ROCE_PORT, idx) {
                        continue;
                    }
                    let mut gid = IbvGid { raw: [0; 16] };
                    if unsafe { (api.query_gid)(ctx, ROCE_PORT, idx as c_int, &mut gid) } == 0
                        && is_valid_roce_gid(&gid.raw)
                    {
                        picked = Some((idx as u8, gid.raw));
                        if gid_ipv4(&gid.raw).is_some() {
                            break;
                        }
                    }
                }
                if let Some((gid_index, gid)) = picked {
                    candidates.push(DiscoveredHca {
                        numa_node: sysfs_ib_numa_node(&name),
                        dev_name: name,
                        port_num: ROCE_PORT,
                        gid_index,
                        gid,
                        lid: port.lid,
                        mtu: port.active_mtu,
                        max_msg_sz: port.max_msg_sz,
                    });
                }
            }
            unsafe { (api.close_device)(ctx) };
        }
        unsafe { (api.free_device_list)(list) };
        candidates.sort_by(|a, b| a.dev_name.cmp(&b.dev_name));
        candidates.truncate(MAX_STAGE_RAILS);
        Ok(candidates)
    }

    fn open_hca(&self, spec: &DiscoveredHca) -> Result<u64> {
        let api = ensure_stage_verbs()?;
        let mut num: c_int = 0;
        let list = unsafe { (api.get_device_list)(&mut num) };
        if list.is_null() {
            return Err(stage_err("ibv_get_device_list failed"));
        }
        let mut found: *mut IbvDevice = std::ptr::null_mut();
        for i in 0..(num.max(0) as usize) {
            let dev = unsafe { *list.add(i) };
            let name = unsafe { CStr::from_ptr((api.get_device_name)(dev)) };
            if name.to_str() == Ok(spec.dev_name.as_str()) {
                found = dev;
                break;
            }
        }
        let ctx = if found.is_null() {
            std::ptr::null_mut()
        } else {
            unsafe { (api.open_device)(found) }
        };
        unsafe { (api.free_device_list)(list) };
        if ctx.is_null() {
            return Err(stage_err(format!("cannot open RDMA device {}", spec.dev_name)));
        }
        let pd = unsafe { (api.alloc_pd)(ctx) };
        if pd.is_null() {
            unsafe { (api.close_device)(ctx) };
            return Err(stage_err(format!("ibv_alloc_pd failed for {}", spec.dev_name)));
        }
        let mut reg = self.handles.lock().unwrap();
        let id = Self::alloc_id(&mut reg);
        reg.hcas.insert(id, LiveHcaSlot { ctx, pd });
        Ok(id)
    }

    unsafe fn reg_mr(&self, hca_id: u64, addr: *mut u8, len: usize) -> Result<RdmaMrInfo> {
        let api = ensure_stage_verbs()?;
        let pd = {
            let reg = self.handles.lock().unwrap();
            reg.hcas
                .get(&hca_id)
                .ok_or_else(|| stage_err("invalid HCA handle for ibv_reg_mr"))?
                .pd
        };
        let access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
        let mr = unsafe { (api.reg_mr)(pd, addr.cast(), len, access) };
        if mr.is_null() {
            return Err(stage_err(format!(
                "ibv_reg_mr({len} bytes) failed: {}",
                std::io::Error::last_os_error()
            )));
        }
        let (lkey, rkey) = unsafe { ((*mr).lkey, (*mr).rkey) };
        let mut reg = self.handles.lock().unwrap();
        let mr_id = Self::alloc_id(&mut reg);
        reg.mrs.insert(mr_id, mr);
        Ok(RdmaMrInfo {
            mr_id,
            local_addr: addr as u64,
            lkey,
            rkey,
            len,
        })
    }

    fn dereg_mr(&self, _hca_id: u64, mr_id: u64) {
        let mr = self.handles.lock().unwrap().mrs.remove(&mr_id);
        if let (Some(mr), Ok(api)) = (mr, ensure_stage_verbs()) {
            unsafe { (api.dereg_mr)(mr) };
        }
    }

    fn create_cq(&self, hca_id: u64, cqe: i32) -> Result<u64> {
        let api = ensure_stage_verbs()?;
        let ctx = {
            let reg = self.handles.lock().unwrap();
            reg.hcas
                .get(&hca_id)
                .ok_or_else(|| stage_err("invalid HCA handle for ibv_create_cq"))?
                .ctx
        };
        let cq = unsafe { (api.create_cq)(ctx, cqe, std::ptr::null_mut(), std::ptr::null_mut(), 0) };
        if cq.is_null() {
            return Err(stage_err(format!(
                "ibv_create_cq failed: {}",
                std::io::Error::last_os_error()
            )));
        }
        let mut reg = self.handles.lock().unwrap();
        let cq_id = Self::alloc_id(&mut reg);
        reg.cqs.insert(cq_id, cq);
        Ok(cq_id)
    }

    fn destroy_cq(&self, _hca_id: u64, cq_id: u64) {
        let cq = self.handles.lock().unwrap().cqs.remove(&cq_id);
        if let (Some(cq), Ok(api)) = (cq, ensure_stage_verbs()) {
            unsafe { (api.destroy_cq)(cq) };
        }
    }

    fn create_qp(
        &self,
        hca_id: u64,
        send_cq: u64,
        recv_cq: u64,
        max_send_wr: u32,
        max_recv_wr: u32,
    ) -> Result<RdmaQpCreated> {
        let api = ensure_stage_verbs()?;
        let (pd, scq, rcq) = {
            let reg = self.handles.lock().unwrap();
            let pd = reg
                .hcas
                .get(&hca_id)
                .ok_or_else(|| stage_err("invalid HCA handle for create_qp"))?
                .pd;
            let scq = *reg
                .cqs
                .get(&send_cq)
                .ok_or_else(|| stage_err("invalid send CQ for create_qp"))?;
            let rcq = *reg
                .cqs
                .get(&recv_cq)
                .ok_or_else(|| stage_err("invalid recv CQ for create_qp"))?;
            (pd, scq, rcq)
        };
        let mut attr = IbvQpInitAttr {
            qp_context: std::ptr::null_mut(),
            send_cq: scq,
            recv_cq: rcq,
            srq: std::ptr::null_mut(),
            cap: IbvQpCap {
                max_send_wr,
                max_recv_wr,
                max_send_sge: 1,
                max_recv_sge: 1,
                max_inline_data: 64,
            },
            qp_type: IBV_QPT_RC,
            sq_sig_all: 0,
        };
        let mut qp = unsafe { (api.create_qp)(pd, &mut attr) };
        if qp.is_null() {
            attr.cap.max_inline_data = 0;
            qp = unsafe { (api.create_qp)(pd, &mut attr) };
        }
        if qp.is_null() {
            return Err(stage_err(format!(
                "ibv_create_qp failed: {}",
                std::io::Error::last_os_error()
            )));
        }
        let qp_num = unsafe { (*qp).qp_num };
        let mut init = IbvQpAttr::default();
        init.qp_state = IBV_QPS_INIT;
        init.pkey_index = 0;
        init.port_num = ROCE_PORT;
        init.qp_access_flags = IBV_ACCESS_REMOTE_WRITE as c_uint;
        let rc = unsafe {
            (api.modify_qp)(
                qp,
                &mut init,
                IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS,
            )
        };
        if rc != 0 {
            unsafe { (api.destroy_qp)(qp) };
            return Err(stage_err(format!("ibv_modify_qp(INIT) failed with rc={rc}")));
        }
        let mut reg = self.handles.lock().unwrap();
        let qp_id = Self::alloc_id(&mut reg);
        reg.qps.insert(qp_id, qp);
        Ok(RdmaQpCreated { qp_id, qp_num })
    }

    fn connect_qp(
        &self,
        qp_id: u64,
        port_num: u8,
        sgid_index: u8,
        path_mtu: u32,
        dest_qp_num: u32,
        dlid: u16,
        dgid: [u8; 16],
    ) -> Result<()> {
        let api = ensure_stage_verbs()?;
        let qp = *self
            .handles
            .lock()
            .unwrap()
            .qps
            .get(&qp_id)
            .ok_or_else(|| stage_err("invalid QP handle for connect_qp"))?;
        let mut rtr = IbvQpAttr::default();
        rtr.qp_state = IBV_QPS_RTR;
        rtr.path_mtu = path_mtu;
        rtr.dest_qp_num = dest_qp_num;
        rtr.rq_psn = 0;
        rtr.max_dest_rd_atomic = 1;
        rtr.min_rnr_timer = 12;
        rtr.ah_attr = IbvAhAttr {
            grh: IbvGlobalRoute {
                dgid,
                flow_label: 0,
                sgid_index,
                hop_limit: 64,
                traffic_class: 0,
                _pad: 0,
            },
            dlid,
            sl: 0,
            src_path_bits: 0,
            static_rate: 0,
            is_global: 1,
            port_num,
            _pad: 0,
        };
        let rc = unsafe {
            (api.modify_qp)(
                qp,
                &mut rtr,
                IBV_QP_STATE
                    | IBV_QP_AV
                    | IBV_QP_PATH_MTU
                    | IBV_QP_DEST_QPN
                    | IBV_QP_RQ_PSN
                    | IBV_QP_MAX_DEST_RD_ATOMIC
                    | IBV_QP_MIN_RNR_TIMER,
            )
        };
        if rc != 0 {
            return Err(stage_err(format!("ibv_modify_qp(RTR) failed with rc={rc}")));
        }
        let mut rts = IbvQpAttr::default();
        rts.qp_state = IBV_QPS_RTS;
        rts.timeout = 14;
        rts.retry_cnt = 7;
        rts.rnr_retry = 7;
        rts.sq_psn = 0;
        rts.max_rd_atomic = 1;
        let rc = unsafe {
            (api.modify_qp)(
                qp,
                &mut rts,
                IBV_QP_STATE
                    | IBV_QP_TIMEOUT
                    | IBV_QP_RETRY_CNT
                    | IBV_QP_RNR_RETRY
                    | IBV_QP_SQ_PSN
                    | IBV_QP_MAX_QP_RD_ATOMIC,
            )
        };
        if rc != 0 {
            return Err(stage_err(format!("ibv_modify_qp(RTS) failed with rc={rc}")));
        }
        Ok(())
    }

    fn destroy_qp(&self, qp_id: u64) {
        let qp = self.handles.lock().unwrap().qps.remove(&qp_id);
        if let (Some(qp), Ok(api)) = (qp, ensure_stage_verbs()) {
            unsafe { (api.destroy_qp)(qp) };
        }
    }

    fn close_hca(&self, hca_id: u64) {
        let slot = self.handles.lock().unwrap().hcas.remove(&hca_id);
        if let (Some(slot), Ok(api)) = (slot, ensure_stage_verbs()) {
            unsafe {
                (api.dealloc_pd)(slot.pd);
                (api.close_device)(slot.ctx);
            }
        }
    }

    fn post_recv_empty(&self, qp_id: u64, wr_id: u64) -> Result<()> {
        let qp = *self
            .handles
            .lock()
            .unwrap()
            .qps
            .get(&qp_id)
            .ok_or_else(|| stage_err("invalid QP handle for post_recv"))?;
        let mut wr = IbvRecvWr {
            wr_id,
            next: std::ptr::null_mut(),
            sg_list: std::ptr::null_mut(),
            num_sge: 0,
        };
        let mut bad: *mut IbvRecvWr = std::ptr::null_mut();
        type PostRecvFn =
            unsafe extern "C" fn(*mut IbvQp, *mut IbvRecvWr, *mut *mut IbvRecvWr) -> c_int;
        let rc = unsafe {
            let fn_ptr = (*(*qp).context).ops._suffix[0];
            if fn_ptr.is_null() {
                return Err(stage_err("libibverbs context missing post_recv op"));
            }
            let post_recv: PostRecvFn = std::mem::transmute(fn_ptr);
            post_recv(qp, &mut wr, &mut bad)
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(stage_err(format!("ibv_post_recv failed with rc={rc}")))
        }
    }

    fn post_rdma_write_imm(
        &self,
        qp_id: u64,
        chunks: &[RdmaWriteChunk],
        imm_data: u32,
        wr_id: u64,
    ) -> Result<()> {
        if chunks.is_empty() || chunks.len() > MAX_RDMA_SEND_WR as usize {
            return Err(stage_err(format!(
                "invalid RDMA write chunk count {}",
                chunks.len()
            )));
        }
        let qp = *self
            .handles
            .lock()
            .unwrap()
            .qps
            .get(&qp_id)
            .ok_or_else(|| stage_err("invalid QP handle for post_send"))?;
        let mut sges = vec![IbvSge::default(); chunks.len()];
        let mut wrs: Vec<IbvSendWr> = vec![unsafe { std::mem::zeroed() }; chunks.len()];
        for (i, chunk) in chunks.iter().enumerate() {
            let is_last = i + 1 == chunks.len();
            if chunk.length == 0 {
                wrs[i].sg_list = std::ptr::null_mut();
                wrs[i].num_sge = 0;
            } else {
                sges[i] = IbvSge {
                    addr: chunk.local_addr,
                    length: chunk.length,
                    lkey: chunk.lkey,
                };
                wrs[i].sg_list = &mut sges[i];
                wrs[i].num_sge = 1;
            }
            wrs[i].wr_id = if is_last { wr_id } else { 0 };
            wrs[i].opcode = if is_last {
                IBV_WR_RDMA_WRITE_WITH_IMM
            } else {
                IBV_WR_RDMA_WRITE
            };
            wrs[i].send_flags = if is_last { IBV_SEND_SIGNALED } else { 0 };
            wrs[i].imm_data = if is_last { imm_data } else { 0 };
            wrs[i].rdma = IbvRdmaWr {
                remote_addr: chunk.remote_addr,
                rkey: chunk.rkey,
                _pad: 0,
            };
        }
        for i in 0..(wrs.len() - 1) {
            wrs[i].next = &mut wrs[i + 1];
        }
        let mut bad: *mut IbvSendWr = std::ptr::null_mut();
        let rc = unsafe {
            let post_send = (*(*qp).context)
                .ops
                .post_send
                .ok_or_else(|| stage_err("libibverbs context missing post_send op"))?;
            post_send(qp, &mut wrs[0], &mut bad)
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(stage_err(format!("ibv_post_send failed with rc={rc}")))
        }
    }

    fn poll_cq(&self, cq_id: u64, out: &mut [RdmaWc]) -> Result<usize> {
        let cq = *self
            .handles
            .lock()
            .unwrap()
            .cqs
            .get(&cq_id)
            .ok_or_else(|| stage_err("invalid CQ handle for poll_cq"))?;
        let mut raw: [IbvWc; 16] = unsafe { std::mem::zeroed() };
        let max_n = out.len().min(raw.len());
        let n = unsafe {
            let poll = (*(*cq).context)
                .ops
                .poll_cq
                .ok_or_else(|| stage_err("libibverbs context missing poll_cq op"))?;
            poll(cq, max_n as c_int, raw.as_mut_ptr())
        };
        if n < 0 {
            return Err(stage_err(format!(
                "ibv_poll_cq failed: {}",
                std::io::Error::last_os_error()
            )));
        }
        let count = n as usize;
        for i in 0..count {
            out[i] = RdmaWc {
                wr_id: raw[i].wr_id,
                status: raw[i].status,
                opcode: raw[i].opcode,
                vendor_err: raw[i].vendor_err,
                imm_data: wc_imm_data(&raw[i]),
            };
        }
        Ok(count)
    }

    fn wc_status_str(&self, status: u32) -> String {
        if let Ok(api) = ensure_stage_verbs() {
            let ptr = unsafe { (api.wc_status_str)(status) };
            if !ptr.is_null() {
                return unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned();
            }
        }
        format!("status({status})")
    }
}

#[derive(Clone, Debug)]
struct SlotMrSpec {
    remote_addr: u64,
    rkey: u32,
    cap: usize,
}

#[derive(Clone, Debug)]
struct RailOffer {
    dev_name: String,
    gid: [u8; 16],
    lid: u16,
    mtu: u32,
    max_msg_sz: u32,
    qp_num: u32,
    slots: [SlotMrSpec; 3],
}

#[derive(Clone, Debug)]
struct PairedRailReply {
    downstream_rail_index: u8,
    gid: [u8; 16],
    lid: u16,
    mtu: u32,
    qp_num: u32,
}

fn subnet_match_score(a: &[u8; 16], b: &[u8; 16]) -> u8 {
    match (gid_ipv4(a), gid_ipv4(b)) {
        (Some(va), Some(vb)) => {
            let ao = va.octets();
            let bo = vb.octets();
            if ao[0..3] == bo[0..3] {
                3
            } else if ao[0..2] == bo[0..2] {
                2
            } else {
                1
            }
        }
        _ => {
            if a[0..8] == b[0..8] {
                2
            } else {
                1
            }
        }
    }
}

pub(crate) fn rdma_disabled_by_env(connect_addrs: &[SocketAddr]) -> bool {
    if let Ok(v) = std::env::var("FLARE_STAGE_RDMA")
        && matches!(v.trim(), "0" | "false" | "FALSE" | "no" | "off")
    {
        return true;
    }
    let force_loopback = std::env::var("FLARE_STAGE_RDMA")
        .is_ok_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "on"));
    !force_loopback && connect_addrs.iter().all(|a| a.ip().is_loopback())
}

fn rdma_dev_hints() -> Vec<String> {
    std::env::var("FLARE_STAGE_RDMA_DEVS")
        .ok()
        .map(|v| {
            v.split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

pub(crate) fn rdma_min_bytes_from_env() -> usize {
    std::env::var("FLARE_STAGE_RDMA_MIN_BYTES")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| v >= 4096)
        .unwrap_or(DEFAULT_RDMA_MIN_BYTES)
}

fn write_fixed_str(dst: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    let len = bytes.len().min(64);
    dst.push(len as u8);
    dst.extend_from_slice(&bytes[..len]);
}

fn read_short_str(reader: &mut SliceReader<'_>) -> Result<String> {
    let len = reader.read_u8()? as usize;
    let raw = reader.read_bytes(len)?;
    std::str::from_utf8(raw)
        .map(ToOwned::to_owned)
        .map_err(|_| stage_err("invalid UTF-8 in RDMA setup frame"))
}

fn encode_rdma_offer(min_bytes: usize, offers: &[RailOffer]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + offers.len() * 112);
    out.push(1u8); // offer active flag
    write_u64(&mut out, min_bytes as u64);
    out.push(offers.len() as u8);
    for o in offers {
        write_fixed_str(&mut out, &o.dev_name);
        out.extend_from_slice(&o.gid);
        write_u32(&mut out, u32::from(o.lid));
        write_u32(&mut out, o.mtu);
        write_u32(&mut out, o.max_msg_sz);
        write_u32(&mut out, o.qp_num);
        for slot in &o.slots {
            write_u64(&mut out, slot.remote_addr);
            write_u32(&mut out, slot.rkey);
            write_u64(&mut out, slot.cap as u64);
        }
    }
    out
}

fn decode_rdma_offer(bytes: &[u8]) -> Result<Option<(usize, Vec<RailOffer>)>> {
    if bytes.is_empty() {
        return Ok(None);
    }
    let mut reader = SliceReader::new(bytes);
    if reader.read_u8()? == 0 {
        reader.finish()?;
        return Ok(None);
    }
    let min_bytes = reader.read_usize()?;
    let count = reader.read_u8()? as usize;
    if count > MAX_STAGE_RAILS {
        return Err(stage_err("RDMA rail offer exceeds MAX_STAGE_RAILS"));
    }
    let mut offers = Vec::with_capacity(count);
    for _ in 0..count {
        let dev_name = read_short_str(&mut reader)?;
        let gid: [u8; 16] = reader.read_bytes(16)?.try_into().unwrap();
        let lid = reader.read_u32()? as u16;
        let mtu = reader.read_u32()?;
        let max_msg_sz = reader.read_u32()?;
        let qp_num = reader.read_u32()?;
        let mut slots = Vec::with_capacity(3);
        for _ in 0..3 {
            let remote_addr = reader.read_u64()?;
            let rkey = reader.read_u32()?;
            let cap = reader.read_usize()?;
            slots.push(SlotMrSpec {
                remote_addr,
                rkey,
                cap,
            });
        }
        offers.push(RailOffer {
            dev_name,
            gid,
            lid,
            mtu,
            max_msg_sz,
            qp_num,
            slots: slots.try_into().unwrap(),
        });
    }
    reader.finish()?;
    Ok(Some((min_bytes, offers)))
}

fn encode_rdma_reply_disabled(reason: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(2 + reason.len().min(64));
    out.push(0u8);
    write_fixed_str(&mut out, reason);
    out
}

fn encode_rdma_reply_enabled(min_bytes: usize, replies: &[PairedRailReply]) -> Vec<u8> {
    let mut out = Vec::with_capacity(16 + replies.len() * 32);
    out.push(1u8);
    write_u64(&mut out, min_bytes as u64);
    out.push(replies.len() as u8);
    for r in replies {
        out.push(r.downstream_rail_index);
        out.extend_from_slice(&r.gid);
        write_u32(&mut out, u32::from(r.lid));
        write_u32(&mut out, r.mtu);
        write_u32(&mut out, r.qp_num);
    }
    out
}

fn decode_rdma_reply(bytes: &[u8]) -> Result<std::result::Result<(usize, Vec<PairedRailReply>), String>> {
    if bytes.is_empty() {
        return Ok(Err("RDMA not negotiated".into()));
    }
    let mut reader = SliceReader::new(bytes);
    let enabled = reader.read_u8()?;
    if enabled == 0 {
        let reason = read_short_str(&mut reader)?;
        reader.finish()?;
        return Ok(Err(reason));
    }
    let min_bytes = reader.read_usize()?;
    let count = reader.read_u8()? as usize;
    if count == 0 || count > MAX_STAGE_RAILS {
        return Err(stage_err("RDMA reply rail count invalid"));
    }
    let mut replies = Vec::with_capacity(count);
    for _ in 0..count {
        let downstream_rail_index = reader.read_u8()?;
        let gid: [u8; 16] = reader.read_bytes(16)?.try_into().unwrap();
        let lid = reader.read_u32()? as u16;
        let mtu = reader.read_u32()?;
        let qp_num = reader.read_u32()?;
        replies.push(PairedRailReply {
            downstream_rail_index,
            gid,
            lid,
            mtu,
            qp_num,
        });
    }
    reader.finish()?;
    Ok(Ok((min_bytes, replies)))
}

struct RxRailHandle {
    spec: DiscoveredHca,
    hca_id: u64,
    send_cq: u64,
    recv_cq: u64,
    qp_id: u64,
    slot_mrs: [RdmaMrInfo; 3],
    slot_gens: [u64; 3],
    active: bool,
}

pub(crate) struct PendingRdmaRx {
    fabric: Arc<dyn RdmaFabric>,
    rails: Vec<RxRailHandle>,
}

impl PendingRdmaRx {
    /// Prepare downstream RDMA resources (`BoundaryBuffer` allocations + MR registrations + RC QPs in INIT).
    /// Returns `(Some((pending_rx, offer_bytes)), numa_node_override)` on success, or `(None, None)`
    /// after logging an explicit fallback reason when RoCE hardware/libibverbs is absent.
    pub(crate) fn prepare(
        fabric: Arc<dyn RdmaFabric>,
        boundary_bufs: &mut [Arc<BoundaryBuffer>; 3],
        max_boundary_bytes: usize,
        numa_hint: Option<usize>,
    ) -> Result<(Vec<u8>, Option<Self>, Option<usize>)> {
        if max_boundary_bytes == 0 {
            return Ok((Vec::new(), None, None));
        }
        let min_bytes = rdma_min_bytes_from_env();
        let hints = rdma_dev_hints();
        let hcas = match fabric.discover_rails(&hints) {
            Ok(list) if !list.is_empty() => list,
            Ok(_) => {
                eprintln!(
                    "info: stage RoCEv2 discovery found no active RoCEv2 Ethernet HCA; using TCP boundary transport"
                );
                return Ok((Vec::new(), None, None));
            }
            Err(err) => {
                eprintln!("warning: stage RoCEv2 initialization unavailable ({err}); using TCP");
                return Ok((Vec::new(), None, None));
            }
        };
        let detected_numa = numa_hint.or_else(|| hcas.iter().find_map(|h| h.numa_node));
        for buf_arc in boundary_bufs.iter_mut() {
            let buf = Arc::get_mut(buf_arc)
                .ok_or_else(|| stage_err("boundary buffer unexpectedly aliased during RDMA setup"))?;
            buf.set_numa_node(detected_numa);
            buf.ensure_capacity(max_boundary_bytes)?;
        }

        let mut rails = Vec::with_capacity(hcas.len());
        let mut offers = Vec::with_capacity(hcas.len());
        let cleanup = |fabric: &dyn RdmaFabric, built: Vec<RxRailHandle>| {
            for r in built {
                fabric.destroy_qp(r.qp_id);
                for mr in r.slot_mrs {
                    fabric.dereg_mr(r.hca_id, mr.mr_id);
                }
                fabric.destroy_cq(r.hca_id, r.recv_cq);
                fabric.destroy_cq(r.hca_id, r.send_cq);
                fabric.close_hca(r.hca_id);
            }
        };

        for spec in hcas {
            let Ok(hca_id) = fabric.open_hca(&spec) else {
                cleanup(fabric.as_ref(), rails);
                return Ok((Vec::new(), None, detected_numa));
            };
            let send_cq = match fabric.create_cq(hca_id, 16) {
                Ok(c) => c,
                Err(_) => {
                    fabric.close_hca(hca_id);
                    cleanup(fabric.as_ref(), rails);
                    return Ok((Vec::new(), None, detected_numa));
                }
            };
            let recv_cq = match fabric.create_cq(hca_id, MAX_RDMA_RECV_WR as i32 * 2) {
                Ok(c) => c,
                Err(_) => {
                    fabric.destroy_cq(hca_id, send_cq);
                    fabric.close_hca(hca_id);
                    cleanup(fabric.as_ref(), rails);
                    return Ok((Vec::new(), None, detected_numa));
                }
            };
            let qp = match fabric.create_qp(hca_id, send_cq, recv_cq, 4, MAX_RDMA_RECV_WR) {
                Ok(q) => q,
                Err(_) => {
                    fabric.destroy_cq(hca_id, recv_cq);
                    fabric.destroy_cq(hca_id, send_cq);
                    fabric.close_hca(hca_id);
                    cleanup(fabric.as_ref(), rails);
                    return Ok((Vec::new(), None, detected_numa));
                }
            };
            let mut slot_mrs = Vec::with_capacity(3);
            let mut slot_gens = [0u64; 3];
            let mut reg_ok = true;
            for (i, buf) in boundary_bufs.iter().enumerate() {
                slot_gens[i] = buf.generation();
                match unsafe { fabric.reg_mr(hca_id, buf.as_ptr() as *mut u8, max_boundary_bytes) } {
                    Ok(mr) => slot_mrs.push(mr),
                    Err(err) => {
                        eprintln!(
                            "warning: ibv_reg_mr failed on {} ({err}); falling back to TCP",
                            spec.dev_name
                        );
                        reg_ok = false;
                        break;
                    }
                }
            }
            if !reg_ok {
                fabric.destroy_qp(qp.qp_id);
                for mr in slot_mrs {
                    fabric.dereg_mr(hca_id, mr.mr_id);
                }
                fabric.destroy_cq(hca_id, recv_cq);
                fabric.destroy_cq(hca_id, send_cq);
                fabric.close_hca(hca_id);
                cleanup(fabric.as_ref(), rails);
                return Ok((Vec::new(), None, detected_numa));
            }
            let mr_arr: [RdmaMrInfo; 3] = slot_mrs.try_into().unwrap();
            offers.push(RailOffer {
                dev_name: spec.dev_name.clone(),
                gid: spec.gid,
                lid: spec.lid,
                mtu: spec.mtu,
                max_msg_sz: spec.max_msg_sz,
                qp_num: qp.qp_num,
                slots: [
                    SlotMrSpec {
                        remote_addr: mr_arr[0].local_addr,
                        rkey: mr_arr[0].rkey,
                        cap: mr_arr[0].len,
                    },
                    SlotMrSpec {
                        remote_addr: mr_arr[1].local_addr,
                        rkey: mr_arr[1].rkey,
                        cap: mr_arr[1].len,
                    },
                    SlotMrSpec {
                        remote_addr: mr_arr[2].local_addr,
                        rkey: mr_arr[2].rkey,
                        cap: mr_arr[2].len,
                    },
                ],
            });
            rails.push(RxRailHandle {
                spec,
                hca_id,
                send_cq,
                recv_cq,
                qp_id: qp.qp_id,
                slot_mrs: mr_arr,
                slot_gens,
                active: false,
            });
        }
        let offer_bytes = encode_rdma_offer(min_bytes, &offers);
        Ok((
            offer_bytes,
            Some(Self { fabric, rails }),
            detected_numa,
        ))
    }

    pub(crate) fn finalize(mut self, reply_bytes: &[u8]) -> Result<Option<StageRdmaRx>> {
        let parsed = match decode_rdma_reply(reply_bytes)? {
            Ok(v) => v,
            Err(reason) => {
                eprintln!("info: stage RoCEv2 falling back to TCP: {reason}");
                return Ok(None);
            }
        };
        let (_min_bytes, replies) = parsed;
        let mut active_rails = Vec::with_capacity(replies.len());
        let mut used = vec![false; self.rails.len()];
        for r in replies {
            let idx = usize::from(r.downstream_rail_index);
            if idx >= self.rails.len() || used[idx] {
                return Err(stage_err("invalid or duplicate downstream RDMA rail index"));
            }
            used[idx] = true;
            let rail = &self.rails[idx];
            let mtu = rail.spec.mtu.min(r.mtu).max(1);
            self.fabric.connect_qp(
                rail.qp_id,
                rail.spec.port_num,
                rail.spec.gid_index,
                mtu,
                r.qp_num,
                r.lid,
                r.gid,
            )?;
            for wr_i in 0..INITIAL_RECV_WR_DEPTH {
                self.fabric.post_recv_empty(rail.qp_id, wr_i as u64)?;
            }
        }
        // Take active rails in upstream's striping order so rail indexes match 0..R.
        let mut taken: Vec<Option<RxRailHandle>> = self.rails.drain(..).map(Some).collect();
        for reply_bytes_idx in decode_rdma_reply(reply_bytes)?.unwrap().1 {
            let mut h = taken[usize::from(reply_bytes_idx.downstream_rail_index)]
                .take()
                .unwrap();
            h.active = true;
            active_rails.push(h);
        }
        for unused in taken.into_iter().flatten() {
            Self::release_handle(self.fabric.as_ref(), unused);
        }
        Ok(Some(StageRdmaRx {
            fabric: Arc::clone(&self.fabric),
            rails: active_rails,
            wr_seq: INITIAL_RECV_WR_DEPTH as u64,
        }))
    }

    fn release_handle(fabric: &dyn RdmaFabric, r: RxRailHandle) {
        fabric.destroy_qp(r.qp_id);
        for mr in r.slot_mrs {
            fabric.dereg_mr(r.hca_id, mr.mr_id);
        }
        fabric.destroy_cq(r.hca_id, r.recv_cq);
        fabric.destroy_cq(r.hca_id, r.send_cq);
        fabric.close_hca(r.hca_id);
    }
}

impl Drop for PendingRdmaRx {
    fn drop(&mut self) {
        for r in self.rails.drain(..) {
            Self::release_handle(self.fabric.as_ref(), r);
        }
    }
}

pub(crate) struct StageRdmaRx {
    fabric: Arc<dyn RdmaFabric>,
    rails: Vec<RxRailHandle>,
    wr_seq: u64,
}

impl StageRdmaRx {
    #[cfg(test)]
    pub(crate) fn rail_count(&self) -> usize {
        self.rails.len()
    }

    pub(crate) fn wait_boundary_slot(
        &mut self,
        expected_seq: u64,
        slot: u8,
        expected_imm: u32,
        data_len: usize,
        dst: &mut BoundaryBuffer,
    ) -> Result<u64> {
        let slot_idx = usize::from(slot);
        if slot_idx >= 3 {
            return Err(stage_err(format!("invalid RDMA boundary slot {slot}")));
        }
        for rail in &self.rails {
            if dst.generation() != rail.slot_gens[slot_idx]
                || data_len > rail.slot_mrs[slot_idx].len
            {
                return Err(stage_err(format!(
                    "downstream RDMA slot {slot} buffer generation or capacity mismatch"
                )));
            }
        }
        let start = Instant::now();
        let deadline = start + STEP_TIMEOUT;
        let mut completed = vec![false; self.rails.len()];
        let mut wcs = [RdmaWc::default(); 8];
        let mut spins = 0u32;
        while completed.iter().any(|&done| !done) {
            let mut progressed = false;
            for (r_idx, rail) in self.rails.iter().enumerate() {
                if completed[r_idx] {
                    continue;
                }
                let n = self.fabric.poll_cq(rail.recv_cq, &mut wcs)?;
                if n > 0 {
                    progressed = true;
                    for wc in &wcs[..n] {
                        if wc.status != IBV_WC_SUCCESS {
                            return Err(stage_err(format!(
                                "RDMA recv failed on rail {}: {} (vendor_err={})",
                                rail.spec.dev_name,
                                self.fabric.wc_status_str(wc.status),
                                wc.vendor_err
                            )));
                        }
                        if wc.opcode != IBV_WC_RECV_RDMA_WITH_IMM {
                            return Err(stage_err(format!(
                                "unexpected RDMA recv completion opcode {} on rail {}",
                                wc.opcode, rail.spec.dev_name
                            )));
                        }
                        if wc.imm_data != expected_imm {
                            return Err(stage_err(format!(
                                "RDMA immediate sequence mismatch on step {expected_seq}: expected {expected_imm:#x}, got {:#x}",
                                wc.imm_data
                            )));
                        }
                        self.wr_seq += 1;
                        self.fabric.post_recv_empty(rail.qp_id, self.wr_seq)?;
                        if completed[r_idx] {
                            return Err(stage_err("duplicate RDMA recv completion for one step"));
                        }
                        completed[r_idx] = true;
                    }
                }
            }
            if completed.iter().all(|&done| done) {
                break;
            }
            if Instant::now() >= deadline {
                return Err(stage_err(format!(
                    "timed out waiting for RoCEv2 RDMA recv completion on step {expected_seq}"
                )));
            }
            if !progressed {
                spins += 1;
                if spins < 256 {
                    std::hint::spin_loop();
                } else {
                    std::thread::yield_now();
                }
            }
        }
        let elapsed = start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        dst.commit_external_len(data_len)?;
        Ok(elapsed)
    }
}

impl Drop for StageRdmaRx {
    fn drop(&mut self) {
        for r in self.rails.drain(..) {
            PendingRdmaRx::release_handle(self.fabric.as_ref(), r);
        }
    }
}

struct TxRailHandle {
    spec: DiscoveredHca,
    hca_id: u64,
    send_cq: u64,
    recv_cq: u64,
    qp_id: u64,
    tx_mr: RdmaMrInfo,
    remote_slots: [SlotMrSpec; 3],
    max_chunk_bytes: usize,
}

pub(crate) struct StageRdmaTx {
    fabric: Arc<dyn RdmaFabric>,
    min_bytes: usize,
    tx_buf: BoundaryBuffer,
    rails: Vec<TxRailHandle>,
    wr_seq: u64,
}

impl StageRdmaTx {
    pub(crate) fn setup_from_offer(
        fabric: Arc<dyn RdmaFabric>,
        offer_bytes: &[u8],
        max_boundary_bytes: usize,
        numa_hint: Option<usize>,
    ) -> Result<(Vec<u8>, Option<Self>, Option<usize>)> {
        let Some((min_bytes, offers)) = decode_rdma_offer(offer_bytes)? else {
            return Ok((encode_rdma_reply_disabled("downstream offered TCP only"), None, None));
        };
        if offers.is_empty() || max_boundary_bytes == 0 {
            return Ok((encode_rdma_reply_disabled("no active downstream RDMA rails"), None, None));
        }
        let hints = rdma_dev_hints();
        let mut local_hcas = match fabric.discover_rails(&hints) {
            Ok(list) if !list.is_empty() => list,
            Ok(_) => {
                eprintln!(
                    "info: upstream RoCEv2 discovery found no active Ethernet HCA; using TCP"
                );
                return Ok((
                    encode_rdma_reply_disabled("upstream has no active RoCEv2 Ethernet HCA"),
                    None,
                    None,
                ));
            }
            Err(err) => {
                eprintln!("warning: upstream RoCEv2 initialization failed ({err}); using TCP");
                return Ok((encode_rdma_reply_disabled(&err.to_string()), None, None));
            }
        };

        let detected_numa = numa_hint.or_else(|| local_hcas.iter().find_map(|h| h.numa_node));
        let mut tx_buf = BoundaryBuffer::new(detected_numa);
        tx_buf.ensure_capacity(max_boundary_bytes)?;

        // Pair each local HCA greedily with best-matching subnet downstream offer.
        let mut pairs: Vec<(DiscoveredHca, usize, &RailOffer)> = Vec::new();
        let mut used_offers = vec![false; offers.len()];
        while !local_hcas.is_empty() {
            let mut best: Option<(u8, usize, usize)> = None;
            for (li, lh) in local_hcas.iter().enumerate() {
                for (ri, ro) in offers.iter().enumerate() {
                    if used_offers[ri] {
                        continue;
                    }
                    let score = subnet_match_score(&lh.gid, &ro.gid);
                    if best.is_none_or(|(bscore, _, _)| score > bscore) {
                        best = Some((score, li, ri));
                    }
                }
            }
            let Some((_, li, ri)) = best else {
                break;
            };
            let hca = local_hcas.remove(li);
            used_offers[ri] = true;
            pairs.push((hca, ri, &offers[ri]));
        }
        if pairs.is_empty() {
            return Ok((
                encode_rdma_reply_disabled("no matching upstream/downstream RoCEv2 rails"),
                None,
                detected_numa,
            ));
        }

        let mut rails: Vec<TxRailHandle> = Vec::with_capacity(pairs.len());
        let mut replies = Vec::with_capacity(pairs.len());
        for (spec, down_idx, offer) in pairs {
            let Ok(hca_id) = fabric.open_hca(&spec) else {
                for r in rails.drain(..) {
                    Self::release_handle(fabric.as_ref(), r);
                }
                return Ok((
                    encode_rdma_reply_disabled("upstream cannot open HCA"),
                    None,
                    detected_numa,
                ));
            };
            let send_cq = match fabric.create_cq(hca_id, 64) {
                Ok(c) => c,
                Err(_) => {
                    fabric.close_hca(hca_id);
                    for r in rails.drain(..) {
                        Self::release_handle(fabric.as_ref(), r);
                    }
                    return Ok((
                        encode_rdma_reply_disabled("upstream ibv_create_cq failed"),
                        None,
                        detected_numa,
                    ));
                }
            };
            let recv_cq = match fabric.create_cq(hca_id, 8) {
                Ok(c) => c,
                Err(_) => {
                    fabric.destroy_cq(hca_id, send_cq);
                    fabric.close_hca(hca_id);
                    for r in rails.drain(..) {
                        Self::release_handle(fabric.as_ref(), r);
                    }
                    return Ok((
                        encode_rdma_reply_disabled("upstream ibv_create_cq failed"),
                        None,
                        detected_numa,
                    ));
                }
            };
            let qp = match fabric.create_qp(hca_id, send_cq, recv_cq, MAX_RDMA_SEND_WR, 1) {
                Ok(q) => q,
                Err(_) => {
                    fabric.destroy_cq(hca_id, recv_cq);
                    fabric.destroy_cq(hca_id, send_cq);
                    fabric.close_hca(hca_id);
                    for r in rails.drain(..) {
                        Self::release_handle(fabric.as_ref(), r);
                    }
                    return Ok((
                        encode_rdma_reply_disabled("upstream ibv_create_qp failed"),
                        None,
                        detected_numa,
                    ));
                }
            };
            let tx_mr = match unsafe {
                fabric.reg_mr(hca_id, tx_buf.as_ptr() as *mut u8, max_boundary_bytes)
            } {
                Ok(mr) => mr,
                Err(_) => {
                    fabric.destroy_qp(qp.qp_id);
                    fabric.destroy_cq(hca_id, recv_cq);
                    fabric.destroy_cq(hca_id, send_cq);
                    fabric.close_hca(hca_id);
                    for r in rails.drain(..) {
                        Self::release_handle(fabric.as_ref(), r);
                    }
                    return Ok((
                        encode_rdma_reply_disabled("upstream ibv_reg_mr failed"),
                        None,
                        detected_numa,
                    ));
                }
            };
            let mtu = spec.mtu.min(offer.mtu).max(1);
            if let Err(err) = fabric.connect_qp(
                qp.qp_id,
                spec.port_num,
                spec.gid_index,
                mtu,
                offer.qp_num,
                offer.lid,
                offer.gid,
            ) {
                fabric.destroy_qp(qp.qp_id);
                fabric.dereg_mr(hca_id, tx_mr.mr_id);
                fabric.destroy_cq(hca_id, recv_cq);
                fabric.destroy_cq(hca_id, send_cq);
                fabric.close_hca(hca_id);
                for r in rails.drain(..) {
                    Self::release_handle(fabric.as_ref(), r);
                }
                return Ok((
                    encode_rdma_reply_disabled(&err.to_string()),
                    None,
                    detected_numa,
                ));
            }
            let max_chunk_bytes = usize::try_from(spec.max_msg_sz.min(offer.max_msg_sz))
                .ok()
                .filter(|&v| v >= 4096)
                .unwrap_or(RDMA_CHUNK_FALLBACK_BYTES)
                .min(128 * 1024 * 1024);
            replies.push(PairedRailReply {
                downstream_rail_index: down_idx as u8,
                gid: spec.gid,
                lid: spec.lid,
                mtu,
                qp_num: qp.qp_num,
            });
            rails.push(TxRailHandle {
                spec,
                hca_id,
                send_cq,
                recv_cq,
                qp_id: qp.qp_id,
                tx_mr,
                remote_slots: offer.slots.clone(),
                max_chunk_bytes,
            });
        }

        let effective_min = min_bytes.max(rdma_min_bytes_from_env());
        let reply_bytes = encode_rdma_reply_enabled(effective_min, &replies);
        Ok((
            reply_bytes,
            Some(Self {
                fabric,
                min_bytes: effective_min,
                tx_buf,
                rails,
                wr_seq: 0,
            }),
            detected_numa,
        ))
    }

    pub(crate) fn min_bytes(&self) -> usize {
        self.min_bytes
    }

    #[cfg(test)]
    pub(crate) fn rail_count(&self) -> usize {
        self.rails.len()
    }

    pub(crate) fn send_boundary_slot(
        &mut self,
        seq: u64,
        slot: u8,
        payload: &[u8],
    ) -> Result<(u64, u32)> {
        let slot_idx = usize::from(slot);
        if slot_idx >= 3 {
            return Err(stage_err(format!("invalid RDMA boundary slot {slot}")));
        }
        let tx_gen = self.tx_buf.generation();
        self.tx_buf.copy_from_slice(payload)?;
        if self.tx_buf.generation() != tx_gen {
            return Err(stage_err(
                "upstream boundary exceeded pre-registered RDMA TX buffer capacity",
            ));
        }
        let imm = encode_rdma_imm(seq, slot);
        let ranges = split_stripe_ranges(payload.len(), self.rails.len());
        let start = Instant::now();
        let mut wrs_posted = 0usize;
        for (r_idx, rail) in self.rails.iter().enumerate() {
            let range = &ranges[r_idx];
            if payload.len() > rail.remote_slots[slot_idx].cap {
                return Err(stage_err(format!(
                    "boundary length {} exceeds remote RDMA slot capacity {}",
                    payload.len(),
                    rail.remote_slots[slot_idx].cap
                )));
            }
            let chunk_cap = rail.max_chunk_bytes.max(4096);
            let mut chunks = Vec::new();
            let mut off = range.start;
            while off < range.end {
                let len = (range.end - off).min(chunk_cap);
                chunks.push(RdmaWriteChunk {
                    local_addr: rail.tx_mr.local_addr + off as u64,
                    length: len as u32,
                    lkey: rail.tx_mr.lkey,
                    remote_addr: rail.remote_slots[slot_idx].remote_addr + off as u64,
                    rkey: rail.remote_slots[slot_idx].rkey,
                });
                off += len;
            }
            if chunks.is_empty() {
                chunks.push(RdmaWriteChunk {
                    local_addr: rail.tx_mr.local_addr,
                    length: 0,
                    lkey: rail.tx_mr.lkey,
                    remote_addr: rail.remote_slots[slot_idx].remote_addr,
                    rkey: rail.remote_slots[slot_idx].rkey,
                });
            }
            self.wr_seq += 1;
            self.fabric
                .post_rdma_write_imm(rail.qp_id, &chunks, imm, self.wr_seq)?;
            wrs_posted += 1;
        }

        let deadline = start + STEP_TIMEOUT;
        let mut completed = vec![false; wrs_posted];
        let mut wcs = [RdmaWc::default(); 8];
        let mut spins = 0u32;
        while completed.iter().any(|&c| !c) {
            let mut progressed = false;
            for (r_idx, rail) in self.rails.iter().enumerate() {
                if completed[r_idx] {
                    continue;
                }
                let n = self.fabric.poll_cq(rail.send_cq, &mut wcs)?;
                if n > 0 {
                    progressed = true;
                    for wc in &wcs[..n] {
                        if wc.status != IBV_WC_SUCCESS {
                            return Err(stage_err(format!(
                                "RDMA send failed on rail {}: {} (vendor_err={})",
                                rail.spec.dev_name,
                                self.fabric.wc_status_str(wc.status),
                                wc.vendor_err
                            )));
                        }
                        completed[r_idx] = true;
                    }
                }
            }
            if completed.iter().all(|&c| c) {
                break;
            }
            if Instant::now() >= deadline {
                return Err(stage_err(format!(
                    "timed out waiting for RoCEv2 RDMA send completion on step {seq}"
                )));
            }
            if !progressed {
                spins += 1;
                if spins < 256 {
                    std::hint::spin_loop();
                } else {
                    std::thread::yield_now();
                }
            }
        }
        let wire_ns = start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        Ok((wire_ns, imm))
    }

    fn release_handle(fabric: &dyn RdmaFabric, r: TxRailHandle) {
        fabric.destroy_qp(r.qp_id);
        fabric.dereg_mr(r.hca_id, r.tx_mr.mr_id);
        fabric.destroy_cq(r.hca_id, r.recv_cq);
        fabric.destroy_cq(r.hca_id, r.send_cq);
        fabric.close_hca(r.hca_id);
    }
}

impl Drop for StageRdmaTx {
    fn drop(&mut self) {
        for r in self.rails.drain(..) {
            Self::release_handle(self.fabric.as_ref(), r);
        }
    }
}

#[cfg(test)]
pub(crate) mod testing {
    use super::*;
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct MockMr {
        addr: u64,
        len: usize,
        rkey: u32,
    }

    struct MockQp {
        send_cq: u64,
        recv_cq: u64,
        peer_qp: Option<u64>,
        posted_recvs: VecDeque<u64>,
        connected: bool,
    }

    #[derive(Default)]
    struct MockState {
        next_id: u64,
        mrs: HashMap<u64, MockMr>,
        cqs: HashMap<u64, VecDeque<RdmaWc>>,
        qps: HashMap<u64, MockQp>,
        qpn_to_qp: HashMap<u32, u64>,
    }

    pub(crate) struct MockStageRdmaFabric {
        available: bool,
        mr_regs: AtomicUsize,
        write_imm_count: AtomicUsize,
        inject_send_err: std::sync::atomic::AtomicBool,
        state: Mutex<MockState>,
    }

    impl MockStageRdmaFabric {
        pub(crate) fn dual_rail_rocev2() -> Self {
            Self {
                available: true,
                mr_regs: AtomicUsize::new(0),
                write_imm_count: AtomicUsize::new(0),
                inject_send_err: std::sync::atomic::AtomicBool::new(false),
                state: Mutex::new(MockState::default()),
            }
        }

        pub(crate) fn unavailable() -> Self {
            Self {
                available: false,
                mr_regs: AtomicUsize::new(0),
                write_imm_count: AtomicUsize::new(0),
                inject_send_err: std::sync::atomic::AtomicBool::new(false),
                state: Mutex::new(MockState::default()),
            }
        }

        pub(crate) fn mr_registrations(&self) -> usize {
            self.mr_regs.load(Ordering::Relaxed)
        }

        pub(crate) fn rdma_write_imm_count(&self) -> usize {
            self.write_imm_count.load(Ordering::Relaxed)
        }

        fn make_ipv4_gid(a: u8, b: u8, c: u8, d: u8) -> [u8; 16] {
            let mut g = [0u8; 16];
            g[10] = 0xff;
            g[11] = 0xff;
            g[12] = a;
            g[13] = b;
            g[14] = c;
            g[15] = d;
            g
        }
    }

    impl RdmaFabric for MockStageRdmaFabric {
        fn discover_rails(&self, _hint_devs: &[String]) -> Result<Vec<DiscoveredHca>> {
            if !self.available {
                return Ok(Vec::new());
            }
            Ok(vec![
                DiscoveredHca {
                    dev_name: "mlx5_0".into(),
                    numa_node: Some(1),
                    port_num: 1,
                    gid_index: 3,
                    gid: Self::make_ipv4_gid(10, 210, 0, 119),
                    lid: 0,
                    mtu: 5,
                    max_msg_sz: 64 * 1024 * 1024,
                },
                DiscoveredHca {
                    dev_name: "mlx5_1".into(),
                    numa_node: Some(1),
                    port_num: 1,
                    gid_index: 3,
                    gid: Self::make_ipv4_gid(10, 210, 1, 119),
                    lid: 0,
                    mtu: 5,
                    max_msg_sz: 64 * 1024 * 1024,
                },
            ])
        }

        fn open_hca(&self, _spec: &DiscoveredHca) -> Result<u64> {
            let mut s = self.state.lock().unwrap();
            s.next_id += 1;
            Ok(s.next_id)
        }

        unsafe fn reg_mr(&self, _hca_id: u64, addr: *mut u8, len: usize) -> Result<RdmaMrInfo> {
            let mut s = self.state.lock().unwrap();
            s.next_id += 1;
            let mr_id = s.next_id;
            let rkey = 0x1000_0000 + mr_id as u32;
            s.mrs.insert(
                mr_id,
                MockMr {
                    addr: addr as u64,
                    len,
                    rkey,
                },
            );
            self.mr_regs.fetch_add(1, Ordering::Relaxed);
            Ok(RdmaMrInfo {
                mr_id,
                local_addr: addr as u64,
                lkey: rkey ^ 0x5555,
                rkey,
                len,
            })
        }

        fn dereg_mr(&self, _hca_id: u64, mr_id: u64) {
            self.state.lock().unwrap().mrs.remove(&mr_id);
        }

        fn create_cq(&self, _hca_id: u64, _cqe: i32) -> Result<u64> {
            let mut s = self.state.lock().unwrap();
            s.next_id += 1;
            let cq_id = s.next_id;
            s.cqs.insert(cq_id, VecDeque::new());
            Ok(cq_id)
        }

        fn destroy_cq(&self, _hca_id: u64, cq_id: u64) {
            self.state.lock().unwrap().cqs.remove(&cq_id);
        }

        fn create_qp(
            &self,
            _hca_id: u64,
            send_cq: u64,
            recv_cq: u64,
            _max_send_wr: u32,
            _max_recv_wr: u32,
        ) -> Result<RdmaQpCreated> {
            let mut s = self.state.lock().unwrap();
            s.next_id += 1;
            let qp_id = s.next_id;
            let qp_num = (qp_id as u32) + 1000;
            s.qps.insert(
                qp_id,
                MockQp {
                    send_cq,
                    recv_cq,
                    peer_qp: None,
                    posted_recvs: VecDeque::new(),
                    connected: false,
                },
            );
            s.qpn_to_qp.insert(qp_num, qp_id);
            Ok(RdmaQpCreated { qp_id, qp_num })
        }

        fn connect_qp(
            &self,
            qp_id: u64,
            _port_num: u8,
            _sgid_index: u8,
            _path_mtu: u32,
            dest_qp_num: u32,
            _dlid: u16,
            _dgid: [u8; 16],
        ) -> Result<()> {
            let mut s = self.state.lock().unwrap();
            let peer_id = *s
                .qpn_to_qp
                .get(&dest_qp_num)
                .ok_or_else(|| stage_err("mock connect_qp unknown dest QPN"))?;
            let qp = s.qps.get_mut(&qp_id).unwrap();
            qp.peer_qp = Some(peer_id);
            qp.connected = true;
            Ok(())
        }

        fn destroy_qp(&self, qp_id: u64) {
            self.state.lock().unwrap().qps.remove(&qp_id);
        }

        fn close_hca(&self, _hca_id: u64) {}

        fn post_recv_empty(&self, qp_id: u64, wr_id: u64) -> Result<()> {
            let mut s = self.state.lock().unwrap();
            let qp = s
                .qps
                .get_mut(&qp_id)
                .ok_or_else(|| stage_err("unknown mock QP in post_recv"))?;
            qp.posted_recvs.push_back(wr_id);
            Ok(())
        }

        fn post_rdma_write_imm(
            &self,
            qp_id: u64,
            chunks: &[RdmaWriteChunk],
            imm_data: u32,
            wr_id: u64,
        ) -> Result<()> {
            let mut s = self.state.lock().unwrap();
            let (send_cq, peer_qp_id) = {
                let qp = s
                    .qps
                    .get(&qp_id)
                    .ok_or_else(|| stage_err("unknown mock QP in post_rdma_write_imm"))?;
                if !qp.connected {
                    return Err(stage_err("mock QP not connected"));
                }
                (qp.send_cq, qp.peer_qp.unwrap())
            };
            if self.inject_send_err.load(Ordering::Relaxed) {
                s.cqs.get_mut(&send_cq).unwrap().push_back(RdmaWc {
                    wr_id,
                    status: 12,
                    opcode: 0,
                    vendor_err: 0xde,
                    imm_data: 0,
                });
                return Ok(());
            }
            for ch in chunks {
                let valid = s.mrs.values().any(|mr| {
                    mr.rkey == ch.rkey
                        && ch.remote_addr >= mr.addr
                        && ch.remote_addr + (ch.length as u64) <= mr.addr + (mr.len as u64)
                });
                if !valid {
                    return Err(stage_err("mock RDMA remote rkey/bounds violation"));
                }
                if ch.length > 0 {
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            ch.local_addr as *const u8,
                            ch.remote_addr as *mut u8,
                            ch.length as usize,
                        );
                    }
                }
            }
            let (recv_cq, recv_wr_id) = {
                let peer = s.qps.get_mut(&peer_qp_id).unwrap();
                let rw = peer
                    .posted_recvs
                    .pop_front()
                    .ok_or_else(|| stage_err("mock peer RQ underflow (no RECV WR posted)"))?;
                (peer.recv_cq, rw)
            };
            s.cqs.get_mut(&send_cq).unwrap().push_back(RdmaWc {
                wr_id,
                status: IBV_WC_SUCCESS,
                opcode: 0,
                vendor_err: 0,
                imm_data: 0,
            });
            s.cqs.get_mut(&recv_cq).unwrap().push_back(RdmaWc {
                wr_id: recv_wr_id,
                status: IBV_WC_SUCCESS,
                opcode: IBV_WC_RECV_RDMA_WITH_IMM,
                vendor_err: 0,
                imm_data,
            });
            self.write_imm_count.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }

        fn poll_cq(&self, cq_id: u64, out: &mut [RdmaWc]) -> Result<usize> {
            let mut s = self.state.lock().unwrap();
            let q = s
                .cqs
                .get_mut(&cq_id)
                .ok_or_else(|| stage_err("unknown mock CQ in poll_cq"))?;
            let mut n = 0usize;
            while n < out.len() {
                let Some(wc) = q.pop_front() else {
                    break;
                };
                out[n] = wc;
                n += 1;
            }
            Ok(n)
        }

        fn wc_status_str(&self, status: u32) -> String {
            format!("mock_status({status})")
        }
    }

    #[test]
    fn subnet_pairing_prefers_exact_ipv4_slash24_match() {
        let g0 = MockStageRdmaFabric::make_ipv4_gid(10, 210, 0, 119);
        let g1 = MockStageRdmaFabric::make_ipv4_gid(10, 210, 1, 119);
        let r0 = MockStageRdmaFabric::make_ipv4_gid(10, 210, 0, 120);
        let r1 = MockStageRdmaFabric::make_ipv4_gid(10, 210, 1, 120);
        assert_eq!(subnet_match_score(&g0, &r0), 3);
        assert_eq!(subnet_match_score(&g1, &r1), 3);
        assert_eq!(subnet_match_score(&g0, &r1), 2);
    }

    #[test]
    fn rdma_cq_error_and_imm_mismatch_fail_closed() {
        let fabric = Arc::new(MockStageRdmaFabric::dual_rail_rocev2());
        let cap = 256 * 1024;
        let mut rx_bufs = [
            Arc::new(BoundaryBuffer::new(None)),
            Arc::new(BoundaryBuffer::new(None)),
            Arc::new(BoundaryBuffer::new(None)),
        ];
        let (offer, pending, _) =
            PendingRdmaRx::prepare(fabric.clone(), &mut rx_bufs, cap, None).unwrap();
        let (reply, tx_opt, _) =
            StageRdmaTx::setup_from_offer(fabric.clone(), &offer, cap, None).unwrap();
        let mut tx = tx_opt.unwrap();
        let mut rx = pending.unwrap().finalize(&reply).unwrap().unwrap();
        assert_eq!(tx.rail_count(), 2);
        assert_eq!(rx.rail_count(), 2);

        // 1. Mismatched immediate tag detected on RX CQ fails closed.
        let payload = vec![0x5a; cap];
        let (_ns, imm) = tx.send_boundary_slot(10, 1, &payload).unwrap();
        let buf = Arc::get_mut(&mut rx_bufs[1]).unwrap();
        let err = rx.wait_boundary_slot(10, 1, imm ^ 1, cap, buf).unwrap_err();
        assert!(err.to_string().contains("immediate sequence mismatch"));

        // 2. Active send CQ error fails closed cleanly.
        fabric.inject_send_err.store(true, Ordering::Relaxed);
        let err = tx.send_boundary_slot(11, 0, &payload).unwrap_err();
        assert!(err.to_string().contains("RDMA send failed"));
    }
}
