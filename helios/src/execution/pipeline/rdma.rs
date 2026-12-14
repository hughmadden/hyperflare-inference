/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Native RoCEv2 RDMA boundary transport with multi-rail striping and clean TCP fallback.

use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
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

use super::numa::{
    BoundaryBuffer, MappedSlab, ip_in_subnet, resolve_net_iface_entries, sysfs_ib_numa_node,
};
use super::protocol::{
    MAX_BOUNDARY_BYTES, MAX_STAGE_RAILS, STEP_TIMEOUT, SliceReader, StageRdmaConfig,
    StageRdmaMode, constant_time_eq, hmac_blake2b_256_bytes, is_allowed_stage_ip, stage_err,
    write_u32, write_u64,
};
use super::transport::{encode_rdma_reply_disabled, split_stripe_ranges};

#[cfg(test)]
pub(super) const DEFAULT_RDMA_MIN_BYTES: usize = super::protocol::DEFAULT_STAGE_RDMA_MIN_BYTES;
const ROCE_PORT: u8 = 1;
const PREFERRED_ROCE_GID_INDEX: u8 = 3;
const INITIAL_RECV_WR_DEPTH: usize = 16;
const MAX_RDMA_SEND_WR: u32 = 64;
const MAX_RDMA_RECV_WR: u32 = 32;
const RDMA_CHUNK_FALLBACK_BYTES: usize = 32 * 1024 * 1024;
const RDMA_HOST_HEADROOM_BYTES: usize = 64 * 1024 * 1024;
const IBV_LINK_LAYER_ETHERNET: u8 = 2;
const IBV_WR_RDMA_WRITE_WITH_IMM: u32 = 1;
const IBV_WC_RDMA_WRITE: u32 = 1;
const IBV_WC_RECV_RDMA_WITH_IMM: u32 = 129;
const IBV_ACCESS_RELAXED_ORDERING: c_int = 1 << 20;

#[repr(C, align(8))]
#[derive(Clone, Copy)]
struct IbvGid {
    raw: [u8; 16],
}

const _: () = assert!(std::mem::size_of::<IbvGid>() == 16);
const _: () = assert!(std::mem::align_of::<IbvGid>() >= 8);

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
    fn discover_rails(
        &self,
        hint_devs: &[String],
        configured_stage_ips: &[IpAddr],
    ) -> Result<Vec<DiscoveredHca>>;
    fn open_hca(&self, spec: &DiscoveredHca) -> Result<u64>;
    /// # Safety
    /// Caller guarantees `addr..addr+len` stays mapped and unmodified in location until `dereg_mr`.
    unsafe fn reg_mr(&self, hca_id: u64, addr: *mut u8, len: usize) -> Result<RdmaMrInfo>;
    fn dereg_mr(&self, hca_id: u64, mr_id: u64) -> Result<()>;
    fn create_cq(&self, hca_id: u64, cqe: i32) -> Result<u64>;
    fn destroy_cq(&self, hca_id: u64, cq_id: u64) -> Result<()>;
    fn create_qp(
        &self,
        hca_id: u64,
        send_cq: u64,
        recv_cq: u64,
        max_send_wr: u32,
        max_recv_wr: u32,
    ) -> Result<RdmaQpCreated>;
    fn init_qp(&self, qp_id: u64, port_num: u8) -> Result<()>;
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
        traffic_class: u8,
    ) -> Result<()>;
    fn destroy_qp(&self, qp_id: u64) -> Result<()>;
    fn close_hca(&self, hca_id: u64) -> Result<()>;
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

fn gid_to_ip(gid: &[u8; 16]) -> IpAddr {
    if let Some(v4) = gid_ipv4(gid) {
        IpAddr::V4(v4)
    } else {
        IpAddr::V6(Ipv6Addr::from(*gid))
    }
}

fn is_valid_roce_gid(gid: &[u8; 16]) -> bool {
    let v6 = Ipv6Addr::from(*gid);
    if v6.is_unspecified() || v6.is_loopback() {
        return false;
    }
    if let Some(v4) = gid_ipv4(gid) {
        return !v4.is_unspecified()
            && !v4.is_loopback()
            && is_allowed_stage_ip(IpAddr::V4(v4));
    }
    is_allowed_stage_ip(IpAddr::V6(v6))
}

fn default_stage_mask(ip: IpAddr) -> IpAddr {
    match ip {
        IpAddr::V4(_) => IpAddr::V4(Ipv4Addr::new(255, 255, 255, 0)),
        IpAddr::V6(_) => IpAddr::V6(Ipv6Addr::new(
            0xffff, 0xffff, 0xffff, 0xffff, 0, 0, 0, 0,
        )),
    }
}

fn mask_prefix_bits(mask: IpAddr) -> u32 {
    match mask {
        IpAddr::V4(m) => u32::from(m).count_ones(),
        IpAddr::V6(m) => u128::from(m).count_ones(),
    }
}

fn resolve_subnet_mask_for_ip(
    target: IpAddr,
    iface_entries: &[(String, IpAddr, Option<IpAddr>)],
) -> IpAddr {
    let mut best: Option<(u32, IpAddr)> = None;
    for (_name, iface_ip, mask) in iface_entries {
        if iface_ip.is_loopback() || !is_allowed_stage_ip(*iface_ip) {
            continue;
        }
        let Some(m) = *mask else {
            continue;
        };
        if *iface_ip == target {
            return m;
        }
        if ip_in_subnet(target, *iface_ip, m) {
            let bits = mask_prefix_bits(m);
            if best.is_none_or(|(b, _)| bits > b) {
                best = Some((bits, m));
            }
        }
    }
    best.map_or_else(|| default_stage_mask(target), |(_, m)| m)
}

#[derive(Clone, Debug)]
struct StageSubnetScope {
    subnets: Vec<(IpAddr, IpAddr)>,
}

impl StageSubnetScope {
    #[cfg(test)]
    fn from_stage_ips(configured_ips: &[IpAddr]) -> Self {
        let entries = resolve_net_iface_entries();
        Self::from_stage_ips_with_ifaces(configured_ips, &entries)
    }

    fn from_stage_ips_with_ifaces(
        configured_ips: &[IpAddr],
        iface_entries: &[(String, IpAddr, Option<IpAddr>)],
    ) -> Self {
        let subnets: Vec<(IpAddr, IpAddr)> = configured_ips
            .iter()
            .copied()
            .filter(|ip| !ip.is_loopback() && !ip.is_unspecified() && is_allowed_stage_ip(*ip))
            .map(|ip| (ip, resolve_subnet_mask_for_ip(ip, iface_entries)))
            .collect();
        Self { subnets }
    }

    fn allows_gid(&self, gid: &[u8; 16]) -> bool {
        if !is_valid_roce_gid(gid) {
            return false;
        }
        if self.subnets.is_empty() {
            return true;
        }
        let ip = gid_to_ip(gid);
        self.subnets
            .iter()
            .any(|&(subnet_ip, mask)| ip_in_subnet(ip, subnet_ip, mask))
    }
}

fn pick_eligible_roce_gid<'a>(
    gids: impl IntoIterator<Item = (u8, [u8; 16])>,
    scope: &StageSubnetScope,
) -> Option<(u8, [u8; 16])> {
    let mut picked = None;
    for (idx, raw) in gids {
        if !scope.allows_gid(&raw) {
            continue;
        }
        picked = Some((idx, raw));
        if gid_ipv4(&raw).is_some() {
            break;
        }
    }
    picked
}

fn peer_gid_match_score_with_ifaces(
    local_gid: &[u8; 16],
    peer_gid: &[u8; 16],
    scope: &StageSubnetScope,
    iface_entries: &[(String, IpAddr, Option<IpAddr>)],
) -> u8 {
    if !is_valid_roce_gid(local_gid) || !scope.allows_gid(peer_gid) {
        return 0;
    }
    let local_ip = gid_to_ip(local_gid);
    let peer_ip = gid_to_ip(peer_gid);
    let local_mask = resolve_subnet_mask_for_ip(local_ip, iface_entries);
    if !ip_in_subnet(peer_ip, local_ip, local_mask) {
        return 0;
    }
    match (gid_ipv4(local_gid), gid_ipv4(peer_gid)) {
        (Some(va), Some(vb)) => {
            if va.octets()[0..3] == vb.octets()[0..3] {
                3
            } else {
                // Explicitly configured wider local subnet (e.g. /23).
                1
            }
        }
        (None, None) => {
            if local_gid[0..8] == peer_gid[0..8] {
                2
            } else {
                1
            }
        }
        _ => 0,
    }
}

#[cfg(test)]
fn filter_hcas_for_stage(
    hcas: Vec<DiscoveredHca>,
    configured_stage_ips: &[IpAddr],
) -> Vec<DiscoveredHca> {
    let scope = StageSubnetScope::from_stage_ips(configured_stage_ips);
    hcas.into_iter()
        .filter(|hca| scope.allows_gid(&hca.gid))
        .collect()
}

fn sysfs_gid_is_rocev2(dev_name: &str, port: u8, idx: usize) -> bool {
    let path = format!("/sys/class/infiniband/{dev_name}/ports/{port}/gid_attrs/types/{idx}");
    match std::fs::read_to_string(path) {
        Ok(raw) => raw.trim().eq_ignore_ascii_case("RoCE v2"),
        Err(_) => false,
    }
}

fn parse_sysfs_traffic_class(raw: &str) -> Option<u8> {
    let trimmed = raw.trim();
    let after_prefix = trimmed.strip_prefix("tclass=").unwrap_or(trimmed);
    let token = after_prefix.split_whitespace().next()?;
    token.parse::<u8>().ok()
}

fn resolve_roce_traffic_class(explicit: Option<u8>, dev_name: &str, port_num: u8) -> u8 {
    if let Some(tc) = explicit {
        return tc;
    }
    let configfs_path =
        format!("/sys/kernel/config/rdma_cm/{dev_name}/ports/{port_num}/default_roce_tos");
    if let Ok(raw) = std::fs::read_to_string(configfs_path)
        && let Some(tc) = parse_sysfs_traffic_class(&raw)
    {
        return tc;
    }
    let sysfs_path = format!("/sys/class/infiniband/{dev_name}/tc/{port_num}/traffic_class");
    if let Ok(raw) = std::fs::read_to_string(sysfs_path)
        && let Some(tc) = parse_sysfs_traffic_class(&raw)
    {
        return tc;
    }
    0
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
    fn discover_rails(
        &self,
        hint_devs: &[String],
        configured_stage_ips: &[IpAddr],
    ) -> Result<Vec<DiscoveredHca>> {
        let api = ensure_stage_verbs()?;
        let mut num: c_int = 0;
        let list = unsafe { (api.get_device_list)(&mut num) };
        if list.is_null() {
            return Err(stage_err("ibv_get_device_list failed"));
        }
        let iface_entries = resolve_net_iface_entries();
        let scope = StageSubnetScope::from_stage_ips_with_ifaces(
            configured_stage_ips,
            &iface_entries,
        );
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
                let picked = pick_eligible_roce_gid(
                    order.into_iter().filter_map(|idx| {
                        if !sysfs_gid_is_rocev2(&name, ROCE_PORT, idx) {
                            return None;
                        }
                        let mut gid = IbvGid { raw: [0; 16] };
                        (unsafe { (api.query_gid)(ctx, ROCE_PORT, idx as c_int, &mut gid) } == 0)
                            .then_some((idx as u8, gid.raw))
                    }),
                    &scope,
                );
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
        let base_access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
        let mut mr = unsafe {
            (api.reg_mr)(
                pd,
                addr.cast(),
                len,
                base_access | IBV_ACCESS_RELAXED_ORDERING,
            )
        };
        if mr.is_null() {
            mr = unsafe { (api.reg_mr)(pd, addr.cast(), len, base_access) };
        }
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

    fn dereg_mr(&self, _hca_id: u64, mr_id: u64) -> Result<()> {
        let mr = {
            let reg = self.handles.lock().unwrap();
            reg.mrs.get(&mr_id).copied()
        };
        let Some(mr) = mr else {
            return Ok(());
        };
        let api = ensure_stage_verbs()?;
        let rc = unsafe { (api.dereg_mr)(mr) };
        if rc != 0 {
            return Err(stage_err(format!("ibv_dereg_mr failed with rc={rc}")));
        }
        self.handles.lock().unwrap().mrs.remove(&mr_id);
        Ok(())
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

    fn destroy_cq(&self, _hca_id: u64, cq_id: u64) -> Result<()> {
        let cq = {
            let reg = self.handles.lock().unwrap();
            reg.cqs.get(&cq_id).copied()
        };
        let Some(cq) = cq else {
            return Ok(());
        };
        let api = ensure_stage_verbs()?;
        let rc = unsafe { (api.destroy_cq)(cq) };
        if rc != 0 {
            return Err(stage_err(format!("ibv_destroy_cq failed with rc={rc}")));
        }
        self.handles.lock().unwrap().cqs.remove(&cq_id);
        Ok(())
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
        let mut reg = self.handles.lock().unwrap();
        let qp_id = Self::alloc_id(&mut reg);
        reg.qps.insert(qp_id, qp);
        Ok(RdmaQpCreated { qp_id, qp_num })
    }

    fn init_qp(&self, qp_id: u64, port_num: u8) -> Result<()> {
        let api = ensure_stage_verbs()?;
        let qp = *self
            .handles
            .lock()
            .unwrap()
            .qps
            .get(&qp_id)
            .ok_or_else(|| stage_err("invalid QP handle for init_qp"))?;
        let mut init = IbvQpAttr::default();
        init.qp_state = IBV_QPS_INIT;
        init.pkey_index = 0;
        init.port_num = port_num;
        init.qp_access_flags = IBV_ACCESS_REMOTE_WRITE as c_uint;
        let rc = unsafe {
            (api.modify_qp)(
                qp,
                &mut init,
                IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS,
            )
        };
        if rc != 0 {
            return Err(stage_err(format!("ibv_modify_qp(INIT) failed with rc={rc}")));
        }
        Ok(())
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
        traffic_class: u8,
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
                traffic_class,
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

    fn destroy_qp(&self, qp_id: u64) -> Result<()> {
        let qp = {
            let reg = self.handles.lock().unwrap();
            reg.qps.get(&qp_id).copied()
        };
        let Some(qp) = qp else {
            return Ok(());
        };
        let api = ensure_stage_verbs()?;
        let rc = unsafe { (api.destroy_qp)(qp) };
        if rc != 0 {
            return Err(stage_err(format!("ibv_destroy_qp failed with rc={rc}")));
        }
        self.handles.lock().unwrap().qps.remove(&qp_id);
        Ok(())
    }

    fn close_hca(&self, hca_id: u64) -> Result<()> {
        let slot = {
            let reg = self.handles.lock().unwrap();
            reg.hcas.get(&hca_id).map(|s| (s.ctx, s.pd))
        };
        let Some((ctx, pd)) = slot else {
            return Ok(());
        };
        let api = ensure_stage_verbs()?;
        let pd_rc = unsafe { (api.dealloc_pd)(pd) };
        if pd_rc != 0 {
            return Err(stage_err(format!("ibv_dealloc_pd failed with rc={pd_rc}")));
        }
        let dev_rc = unsafe { (api.close_device)(ctx) };
        if dev_rc != 0 {
            return Err(stage_err(format!(
                "ibv_close_device failed with rc={dev_rc}"
            )));
        }
        self.handles.lock().unwrap().hcas.remove(&hca_id);
        Ok(())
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

#[cfg(test)]
fn subnet_match_score(a: &[u8; 16], b: &[u8; 16]) -> u8 {
    if !is_valid_roce_gid(a) || !is_valid_roce_gid(b) {
        return 0;
    }
    match (gid_ipv4(a), gid_ipv4(b)) {
        (Some(va), Some(vb)) => {
            if va.octets()[0..3] == vb.octets()[0..3] {
                3
            } else {
                0
            }
        }
        (None, None) => {
            if a[0..8] == b[0..8] {
                2
            } else {
                0
            }
        }
        _ => 0,
    }
}

pub(crate) fn rdma_enabled_for_endpoints(config: &StageRdmaConfig, addrs: &[IpAddr]) -> bool {
    match config.mode {
        StageRdmaMode::Off => false,
        StageRdmaMode::On => true,
        StageRdmaMode::Auto => !addrs
            .iter()
            .all(|ip| ip.is_loopback() || ip.is_unspecified()),
    }
}

fn host_ram_allows_rdma_slabs_with_meminfo(
    slab_bytes: usize,
    slab_count: usize,
    meminfo: Option<&str>,
    total_ram: u64,
) -> bool {
    let Some(needed) = slab_bytes.checked_mul(slab_count) else {
        return false;
    };
    if needed == 0 {
        return true;
    }
    let Some(raw) = meminfo else {
        return true;
    };
    let Ok(avail) = flare_selene::offload::available_memory(raw, total_ram as usize) else {
        return true;
    };
    let headroom = RDMA_HOST_HEADROOM_BYTES.min(avail / 4) as u64;
    (needed as u64).saturating_add(headroom) <= avail as u64
}

fn rdma_fits_host_memory(slab_bytes: usize, slab_count: usize) -> bool {
    #[cfg(target_os = "linux")]
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok();
    #[cfg(not(target_os = "linux"))]
    let meminfo: Option<String> = None;
    let total = crate::os::total_host_memory().unwrap_or(0) as u64;
    host_ram_allows_rdma_slabs_with_meminfo(slab_bytes, slab_count, meminfo.as_deref(), total)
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

fn validate_wire_lid(lid: u32) -> Result<u16> {
    u16::try_from(lid).map_err(|_| stage_err(format!("RDMA wire LID {lid} exceeds u16::MAX")))
}

fn validate_wire_mtu(mtu: u32) -> Result<u32> {
    if !(1..=5).contains(&mtu) {
        return Err(stage_err(format!("invalid RDMA MTU enum {mtu}")));
    }
    Ok(mtu)
}

fn encode_rdma_offer(
    session_key: &[u8; 32],
    client_challenge: &[u8; 32],
    min_bytes: usize,
    offers: &[RailOffer],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + offers.len() * 112 + 32);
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
    let mac = hmac_blake2b_256_bytes(
        session_key,
        b"flare-stage-rdma-offer-v1",
        &[client_challenge, &out],
    );
    out.extend_from_slice(&mac);
    out
}

fn decode_rdma_offer(
    session_key: &[u8; 32],
    client_challenge: &[u8; 32],
    bytes: &[u8],
) -> Result<Option<(usize, Vec<RailOffer>)>> {
    if bytes.is_empty() {
        return Ok(None);
    }
    if bytes.len() < 32 {
        return Err(stage_err("truncated RDMA offer payload"));
    }
    let (payload, rx_mac) = bytes.split_at(bytes.len() - 32);
    let rx_arr: &[u8; 32] = rx_mac
        .try_into()
        .map_err(|_| stage_err("invalid RDMA offer MAC length"))?;
    let expected_mac = hmac_blake2b_256_bytes(
        session_key,
        b"flare-stage-rdma-offer-v1",
        &[client_challenge, payload],
    );
    if !constant_time_eq(rx_arr, &expected_mac) {
        return Err(stage_err("RDMA offer descriptor authentication failed"));
    }
    let mut reader = SliceReader::new(payload);
    let active = reader.read_u8()?;
    match active {
        0 => {
            reader.finish()?;
            return Ok(None);
        }
        1 => {}
        other => return Err(stage_err(format!("invalid RDMA offer flag {other}"))),
    }
    let min_bytes = reader.read_usize()?;
    if !(4096..=MAX_BOUNDARY_BYTES).contains(&min_bytes) {
        return Err(stage_err(format!(
            "RDMA offer min_bytes {min_bytes} out of range 4096..={MAX_BOUNDARY_BYTES}"
        )));
    }
    let count = reader.read_u8()? as usize;
    if count > MAX_STAGE_RAILS {
        return Err(stage_err("RDMA rail offer exceeds MAX_STAGE_RAILS"));
    }
    let mut offers = Vec::with_capacity(count);
    for _ in 0..count {
        let dev_name = read_short_str(&mut reader)?;
        let gid: [u8; 16] = reader.read_bytes(16)?.try_into().unwrap();
        if !is_valid_roce_gid(&gid) {
            return Err(stage_err(format!(
                "RDMA offer GID {} violates stage IP policy",
                gid_to_ip(&gid)
            )));
        }
        let lid = validate_wire_lid(reader.read_u32()?)?;
        let mtu = validate_wire_mtu(reader.read_u32()?)?;
        let max_msg_sz = reader.read_u32()?;
        let qp_num = reader.read_u32()?;
        let mut slots = Vec::with_capacity(3);
        for _ in 0..3 {
            let remote_addr = reader.read_u64()?;
            let rkey = reader.read_u32()?;
            let cap = reader.read_usize()?;
            if remote_addr == 0 || cap == 0 || cap > MAX_BOUNDARY_BYTES {
                return Err(stage_err("RDMA offer slot address or capacity out of range"));
            }
            if remote_addr.checked_add(cap as u64).is_none() {
                return Err(stage_err("RDMA offer slot remote_addr + cap overflow"));
            }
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

fn encode_rdma_reply_enabled(
    session_key: &[u8; 32],
    client_challenge: &[u8; 32],
    server_challenge: &[u8; 32],
    offer_bytes: &[u8],
    min_bytes: usize,
    replies: &[PairedRailReply],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(16 + replies.len() * 32 + 32);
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
    let mac = hmac_blake2b_256_bytes(
        session_key,
        b"flare-stage-rdma-reply-v1",
        &[client_challenge, server_challenge, offer_bytes, &out],
    );
    out.extend_from_slice(&mac);
    out
}

fn decode_rdma_reply(
    session_key: &[u8; 32],
    client_challenge: &[u8; 32],
    server_challenge: &[u8; 32],
    offer_bytes: &[u8],
    bytes: &[u8],
) -> Result<std::result::Result<(usize, Vec<PairedRailReply>), String>> {
    if bytes.is_empty() && offer_bytes.is_empty() {
        return Ok(Err("RDMA not negotiated".into()));
    }
    if bytes.len() < 32 {
        return Err(stage_err("truncated RDMA reply payload"));
    }
    let (payload, rx_mac) = bytes.split_at(bytes.len() - 32);
    let rx_arr: &[u8; 32] = rx_mac
        .try_into()
        .map_err(|_| stage_err("invalid RDMA reply MAC length"))?;
    let expected_mac = hmac_blake2b_256_bytes(
        session_key,
        b"flare-stage-rdma-reply-v1",
        &[client_challenge, server_challenge, offer_bytes, payload],
    );
    if !constant_time_eq(rx_arr, &expected_mac) {
        return Err(stage_err("RDMA reply descriptor authentication failed"));
    }
    let mut reader = SliceReader::new(payload);
    let enabled = reader.read_u8()?;
    match enabled {
        0 => {
            let reason = read_short_str(&mut reader)?;
            reader.finish()?;
            return Ok(Err(reason));
        }
        1 => {}
        other => return Err(stage_err(format!("invalid RDMA reply flag {other}"))),
    }
    let min_bytes = reader.read_usize()?;
    if !(4096..=MAX_BOUNDARY_BYTES).contains(&min_bytes) {
        return Err(stage_err(format!(
            "RDMA reply min_bytes {min_bytes} out of range 4096..={MAX_BOUNDARY_BYTES}"
        )));
    }
    let count = reader.read_u8()? as usize;
    if count == 0 || count > MAX_STAGE_RAILS {
        return Err(stage_err("RDMA reply rail count invalid"));
    }
    let mut replies = Vec::with_capacity(count);
    for _ in 0..count {
        let downstream_rail_index = reader.read_u8()?;
        let gid: [u8; 16] = reader.read_bytes(16)?.try_into().unwrap();
        if !is_valid_roce_gid(&gid) {
            return Err(stage_err(format!(
                "RDMA reply GID {} violates stage IP policy",
                gid_to_ip(&gid)
            )));
        }
        let lid = validate_wire_lid(reader.read_u32()?)?;
        let mtu = validate_wire_mtu(reader.read_u32()?)?;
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

/// Tear down any partially or fully initialized verbs handles on one rail in strict dependency
/// order: `destroy_qp` -> `dereg_mr` -> `destroy_cq` -> `close_hca`.
///
/// Returns `(slabs_unconfirmed, result)` where `slabs_unconfirmed == true` means a live QP or
/// un-deregistered MR may still reference backing host memory and callers MUST retain/forget the
/// backing `MappedSlab`s until process exit (HFI-04 / HFI-11 / R01 / R05).
fn release_partial_rail(
    fabric: &dyn RdmaFabric,
    hca_id: u64,
    qp_id: Option<u64>,
    mr_ids: &[u64],
    send_cq: Option<u64>,
    recv_cq: Option<u64>,
) -> (bool, Result<()>) {
    if let Some(qp) = qp_id
        && let Err(err) = fabric.destroy_qp(qp)
    {
        return (true, Err(err));
    }
    let mut first_err = None;
    let mut mr_failed = false;
    for &mr_id in mr_ids {
        if let Err(err) = fabric.dereg_mr(hca_id, mr_id) {
            mr_failed = true;
            if first_err.is_none() {
                first_err = Some(err);
            }
        }
    }
    if mr_failed {
        return (
            true,
            Err(first_err.expect("mr_failed implies first_err is Some")),
        );
    }
    let mut cq_failed = false;
    for cq_id in [recv_cq, send_cq].into_iter().flatten() {
        if let Err(err) = fabric.destroy_cq(hca_id, cq_id) {
            cq_failed = true;
            if first_err.is_none() {
                first_err = Some(err);
            }
        }
    }
    if !cq_failed
        && let Err(err) = fabric.close_hca(hca_id)
        && first_err.is_none()
    {
        first_err = Some(err);
    }
    match first_err {
        Some(err) => (false, Err(err)),
        None => (false, Ok(())),
    }
}

struct RxRailHandle {
    spec: DiscoveredHca,
    hca_id: u64,
    send_cq: u64,
    recv_cq: u64,
    qp_id: u64,
    slot_mrs: [RdmaMrInfo; 3],
    slot_gens: [u64; 3],
    next_rx_wr_id: u64,
    next_post_wr_id: u64,
    active: bool,
}

fn teardown_rx_handles(
    fabric: &Arc<dyn RdmaFabric>,
    rails: &mut Vec<RxRailHandle>,
) -> (bool, Option<crate::Error>) {
    let mut first_err = None;
    let mut slabs_unconfirmed = false;
    for r in rails.drain(..) {
        let mr_ids = [
            r.slot_mrs[0].mr_id,
            r.slot_mrs[1].mr_id,
            r.slot_mrs[2].mr_id,
        ];
        let (unconfirmed, res) = release_partial_rail(
            fabric.as_ref(),
            r.hca_id,
            Some(r.qp_id),
            &mr_ids,
            Some(r.send_cq),
            Some(r.recv_cq),
        );
        slabs_unconfirmed |= unconfirmed;
        if let Err(err) = res
            && first_err.is_none()
        {
            first_err = Some(err);
        }
    }
    (slabs_unconfirmed, first_err)
}

fn teardown_rx_rails(
    fabric: &Arc<dyn RdmaFabric>,
    rails: &mut Vec<RxRailHandle>,
    slabs: &mut Option<[Arc<MappedSlab>; 3]>,
) -> Result<()> {
    let (slabs_unconfirmed, first_err) = teardown_rx_handles(fabric, rails);
    if slabs_unconfirmed {
        if let Some(retained) = slabs.take() {
            std::mem::forget(retained);
        }
    } else {
        drop(slabs.take());
    }
    if let Some(err) = first_err {
        std::mem::forget(Arc::clone(fabric));
        return Err(err);
    }
    Ok(())
}

struct PartialRailHandles {
    hca_id: u64,
    qp_id: Option<u64>,
    mr_ids: Vec<u64>,
    send_cq: Option<u64>,
    recv_cq: Option<u64>,
}

fn rollback_rx_setup(
    fabric: &Arc<dyn RdmaFabric>,
    partial: Option<PartialRailHandles>,
    prior_rails: &mut Vec<RxRailHandle>,
    slabs: &mut Option<[Arc<MappedSlab>; 3]>,
    boundary_bufs: &mut [Arc<BoundaryBuffer>; 3],
) -> Result<()> {
    let (p_unconfirmed, p_err) = match partial {
        Some(p) => {
            let (u, res) = release_partial_rail(
                fabric.as_ref(),
                p.hca_id,
                p.qp_id,
                &p.mr_ids,
                p.send_cq,
                p.recv_cq,
            );
            (u, res.err())
        }
        None => (false, None),
    };
    let (r_unconfirmed, r_err) = teardown_rx_handles(fabric, prior_rails);
    let slabs_unconfirmed = p_unconfirmed || r_unconfirmed;
    let first_err = p_err.or(r_err);
    if slabs_unconfirmed {
        if let Some(retained) = slabs.take() {
            std::mem::forget(retained);
        }
    } else {
        drop(slabs.take());
        for buf_arc in boundary_bufs.iter_mut() {
            if let Some(buf) = Arc::get_mut(buf_arc) {
                buf.release_speculative();
            }
        }
    }
    if let Some(err) = first_err {
        std::mem::forget(Arc::clone(fabric));
        return Err(err);
    }
    Ok(())
}

pub(crate) struct PendingRdmaRx {
    fabric: Arc<dyn RdmaFabric>,
    rails: Vec<RxRailHandle>,
    slabs: Option<[Arc<MappedSlab>; 3]>,
    configured_stage_ips: Vec<IpAddr>,
    traffic_class: Option<u8>,
    session_key: [u8; 32],
    client_challenge: [u8; 32],
    offer_bytes: Vec<u8>,
}

impl PendingRdmaRx {
    /// Prepare downstream RDMA resources (`BoundaryBuffer` allocations + MR registrations + RC QPs in INIT).
    /// Returns `(offer_bytes, Some(pending_rx), detected_numa)` on success, or `(Vec::new(), None, None)`
    /// without leaving speculative slab allocations behind when RDMA is skipped or unavailable.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare(
        fabric: Arc<dyn RdmaFabric>,
        boundary_bufs: &mut [Arc<BoundaryBuffer>; 3],
        max_boundary_bytes: usize,
        numa_hint: Option<usize>,
        config: &StageRdmaConfig,
        configured_stage_ips: &[IpAddr],
        session_key: &[u8; 32],
        client_challenge: &[u8; 32],
    ) -> Result<(Vec<u8>, Option<Self>, Option<usize>)> {
        if config.mode == StageRdmaMode::Off || !rdma_enabled_for_endpoints(config, configured_stage_ips) {
            return Ok((Vec::new(), None, None));
        }
        let min_bytes = config.min_bytes.max(4096);
        // HFI-14: Skip speculative RDMA slab allocation and MR registration when max payload < threshold.
        if max_boundary_bytes == 0 || max_boundary_bytes < min_bytes {
            return Ok((Vec::new(), None, None));
        }
        let hcas = match fabric.discover_rails(&config.devs, configured_stage_ips) {
            Ok(list) => list,
            Err(err) => {
                eprintln!("warning: stage RoCEv2 initialization unavailable ({err}); using TCP");
                return Ok((Vec::new(), None, None));
            }
        };
        if hcas.is_empty() {
            eprintln!(
                "info: stage RoCEv2 discovery found no active Ethernet HCA matching stage subnet policy; using TCP boundary transport"
            );
            return Ok((Vec::new(), None, None));
        }
        if !rdma_fits_host_memory(max_boundary_bytes, 3) {
            eprintln!(
                "warning: stage RoCEv2 boundary slabs ({} bytes x 3) exceed available host memory headroom; using TCP",
                max_boundary_bytes
            );
            return Ok((Vec::new(), None, None));
        }

        let detected_numa = numa_hint.or_else(|| hcas.iter().find_map(|h| h.numa_node));
        for buf_arc in boundary_bufs.iter_mut() {
            let buf = Arc::get_mut(buf_arc)
                .ok_or_else(|| stage_err("boundary buffer unexpectedly aliased during RDMA setup"))?;
            buf.set_numa_node(detected_numa);
            buf.ensure_capacity(max_boundary_bytes)?;
        }
        let slab_arr: [Arc<MappedSlab>; 3] = [
            Arc::clone(
                boundary_bufs[0]
                    .slab()
                    .ok_or_else(|| stage_err("missing slab 0 after RDMA capacity allocation"))?,
            ),
            Arc::clone(
                boundary_bufs[1]
                    .slab()
                    .ok_or_else(|| stage_err("missing slab 1 after RDMA capacity allocation"))?,
            ),
            Arc::clone(
                boundary_bufs[2]
                    .slab()
                    .ok_or_else(|| stage_err("missing slab 2 after RDMA capacity allocation"))?,
            ),
        ];
        let mut slabs = Some(slab_arr);

        let mut rails = Vec::with_capacity(hcas.len());
        let mut offers = Vec::with_capacity(hcas.len());

        for spec in hcas {
            let Ok(hca_id) = fabric.open_hca(&spec) else {
                rollback_rx_setup(&fabric, None, &mut rails, &mut slabs, boundary_bufs)?;
                return Ok((Vec::new(), None, detected_numa));
            };
            let send_cq = match fabric.create_cq(hca_id, 16) {
                Ok(c) => c,
                Err(_) => {
                    rollback_rx_setup(
                        &fabric,
                        Some(PartialRailHandles {
                            hca_id,
                            qp_id: None,
                            mr_ids: Vec::new(),
                            send_cq: None,
                            recv_cq: None,
                        }),
                        &mut rails,
                        &mut slabs,
                        boundary_bufs,
                    )?;
                    return Ok((Vec::new(), None, detected_numa));
                }
            };
            let recv_cq = match fabric.create_cq(hca_id, MAX_RDMA_RECV_WR as i32 * 2) {
                Ok(c) => c,
                Err(_) => {
                    rollback_rx_setup(
                        &fabric,
                        Some(PartialRailHandles {
                            hca_id,
                            qp_id: None,
                            mr_ids: Vec::new(),
                            send_cq: Some(send_cq),
                            recv_cq: None,
                        }),
                        &mut rails,
                        &mut slabs,
                        boundary_bufs,
                    )?;
                    return Ok((Vec::new(), None, detected_numa));
                }
            };
            let qp = match fabric.create_qp(hca_id, send_cq, recv_cq, 4, MAX_RDMA_RECV_WR) {
                Ok(q) => q,
                Err(_) => {
                    rollback_rx_setup(
                        &fabric,
                        Some(PartialRailHandles {
                            hca_id,
                            qp_id: None,
                            mr_ids: Vec::new(),
                            send_cq: Some(send_cq),
                            recv_cq: Some(recv_cq),
                        }),
                        &mut rails,
                        &mut slabs,
                        boundary_bufs,
                    )?;
                    return Ok((Vec::new(), None, detected_numa));
                }
            };
            if let Err(err) = fabric.init_qp(qp.qp_id, spec.port_num) {
                eprintln!(
                    "warning: ibv_modify_qp(INIT) failed on {} ({err}); falling back to TCP",
                    spec.dev_name
                );
                rollback_rx_setup(
                    &fabric,
                    Some(PartialRailHandles {
                        hca_id,
                        qp_id: Some(qp.qp_id),
                        mr_ids: Vec::new(),
                        send_cq: Some(send_cq),
                        recv_cq: Some(recv_cq),
                    }),
                    &mut rails,
                    &mut slabs,
                    boundary_bufs,
                )?;
                return Ok((Vec::new(), None, detected_numa));
            }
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
                let mr_ids: Vec<u64> = slot_mrs.iter().map(|m| m.mr_id).collect();
                rollback_rx_setup(
                    &fabric,
                    Some(PartialRailHandles {
                        hca_id,
                        qp_id: Some(qp.qp_id),
                        mr_ids,
                        send_cq: Some(send_cq),
                        recv_cq: Some(recv_cq),
                    }),
                    &mut rails,
                    &mut slabs,
                    boundary_bufs,
                )?;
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
                next_rx_wr_id: 0,
                next_post_wr_id: INITIAL_RECV_WR_DEPTH as u64,
                active: false,
            });
        }
        let offer_bytes = encode_rdma_offer(session_key, client_challenge, min_bytes, &offers);
        Ok((
            offer_bytes.clone(),
            Some(Self {
                fabric,
                rails,
                slabs,
                configured_stage_ips: configured_stage_ips.to_vec(),
                traffic_class: config.traffic_class,
                session_key: *session_key,
                client_challenge: *client_challenge,
                offer_bytes,
            }),
            detected_numa,
        ))
    }

    fn release_pending(&mut self) -> Result<()> {
        teardown_rx_rails(&self.fabric, &mut self.rails, &mut self.slabs)
    }

    pub(crate) fn finalize(
        mut self,
        reply_bytes: &[u8],
        server_challenge: &[u8; 32],
    ) -> Result<Option<StageRdmaRx>> {
        let parsed = match decode_rdma_reply(
            &self.session_key,
            &self.client_challenge,
            server_challenge,
            &self.offer_bytes,
            reply_bytes,
        ) {
            Ok(Ok(v)) => v,
            Ok(Err(reason)) => {
                eprintln!("info: stage RoCEv2 falling back to TCP: {reason}");
                self.release_pending()?;
                return Ok(None);
            }
            Err(err) => {
                self.release_pending()?;
                return Err(err);
            }
        };
        let (_min_bytes, replies) = parsed;
        let iface_entries = resolve_net_iface_entries();
        let scope = StageSubnetScope::from_stage_ips_with_ifaces(
            &self.configured_stage_ips,
            &iface_entries,
        );
        let mut used = vec![false; self.rails.len()];
        for r in &replies {
            let idx = usize::from(r.downstream_rail_index);
            if idx >= self.rails.len() || used[idx] {
                self.release_pending()?;
                return Err(stage_err("invalid or duplicate downstream RDMA rail index"));
            }
            if peer_gid_match_score_with_ifaces(
                &self.rails[idx].spec.gid,
                &r.gid,
                &scope,
                &iface_entries,
            ) == 0
            {
                self.release_pending()?;
                return Err(stage_err(format!(
                    "RDMA reply rail {idx} GID {} does not match offered local subnet",
                    gid_to_ip(&r.gid)
                )));
            }
            used[idx] = true;
        }

        // Connect QPs and post initial recv WRs; if a local verbs op fails after the TCP session
        // is established, clean up partial verbs state and fall back cleanly to TCP (HFI-08).
        let mut connected_tclasses = Vec::with_capacity(replies.len());
        for r in &replies {
            let idx = usize::from(r.downstream_rail_index);
            let rail = &self.rails[idx];
            let mtu = rail.spec.mtu.min(r.mtu).max(1);
            let tc = resolve_roce_traffic_class(
                self.traffic_class,
                &rail.spec.dev_name,
                rail.spec.port_num,
            );
            if let Err(err) = self.fabric.connect_qp(
                rail.qp_id,
                rail.spec.port_num,
                rail.spec.gid_index,
                mtu,
                r.qp_num,
                r.lid,
                r.gid,
                tc,
            ) {
                eprintln!(
                    "warning: downstream RoCEv2 connect_qp failed on {} ({err}); falling back to TCP",
                    rail.spec.dev_name
                );
                self.release_pending()?;
                return Ok(None);
            }
            connected_tclasses.push(tc);
            for wr_i in 0..INITIAL_RECV_WR_DEPTH {
                if let Err(err) = self.fabric.post_recv_empty(rail.qp_id, wr_i as u64) {
                    eprintln!(
                        "warning: downstream RoCEv2 post_recv failed on {} ({err}); falling back to TCP",
                        rail.spec.dev_name
                    );
                    self.release_pending()?;
                    return Ok(None);
                }
            }
        }

        // Take active rails in upstream's striping order so rail indexes match 0..R.
        let mut taken: Vec<Option<RxRailHandle>> = self.rails.drain(..).map(Some).collect();
        let mut active_rails = Vec::with_capacity(replies.len());
        for r in &replies {
            let mut h = taken[usize::from(r.downstream_rail_index)]
                .take()
                .expect("validated unique rail index");
            h.active = true;
            active_rails.push(h);
        }
        let mut unused_rails: Vec<RxRailHandle> = taken.into_iter().flatten().collect();
        if !unused_rails.is_empty() {
            let (u_unconfirmed, u_err) = teardown_rx_handles(&self.fabric, &mut unused_rails);
            if u_unconfirmed || u_err.is_some() {
                // Attempt cleanup of every active rail as well and retain slabs iff any QP/MR
                // release across unused or active rails remained unconfirmed (R01).
                let (a_unconfirmed, a_err) =
                    teardown_rx_handles(&self.fabric, &mut active_rails);
                if u_unconfirmed || a_unconfirmed {
                    if let Some(retained) = self.slabs.take() {
                        std::mem::forget(retained);
                    }
                } else {
                    drop(self.slabs.take());
                }
                std::mem::forget(Arc::clone(&self.fabric));
                return Err(u_err
                    .or(a_err)
                    .unwrap_or_else(|| stage_err("unused RDMA rail teardown failed")));
            }
        }
        let slabs = self.slabs.take();
        let rail_names: Vec<&str> = active_rails
            .iter()
            .map(|r| r.spec.dev_name.as_str())
            .collect();
        let tc_strs: Vec<String> = connected_tclasses.iter().map(u8::to_string).collect();
        eprintln!(
            "info: downstream stage RoCEv2 active: {} rail(s) [{}], tclass=[{}]",
            active_rails.len(),
            rail_names.join(", "),
            tc_strs.join(", "),
        );
        Ok(Some(StageRdmaRx {
            fabric: Arc::clone(&self.fabric),
            rails: active_rails,
            slabs,
        }))
    }
}

impl Drop for PendingRdmaRx {
    fn drop(&mut self) {
        let _ = self.release_pending();
    }
}

pub(crate) struct StageRdmaRx {
    fabric: Arc<dyn RdmaFabric>,
    rails: Vec<RxRailHandle>,
    slabs: Option<[Arc<MappedSlab>; 3]>,
}

impl StageRdmaRx {
    #[cfg(test)]
    pub(crate) fn rail_count(&self) -> usize {
        self.rails.len()
    }

    pub(crate) fn rx_numa_node(&self) -> Option<usize> {
        self.rails.iter().find_map(|r| r.spec.numa_node)
    }

    /// Tear down all QPs/MRs/CQs/HCAs in dependency order before dropping backing slabs.
    pub(crate) fn drain_teardown(&mut self) -> Result<()> {
        teardown_rx_rails(&self.fabric, &mut self.rails, &mut self.slabs)
    }

    pub(crate) fn wait_boundary_slot(
        &mut self,
        expected_seq: u64,
        slot: u8,
        data_len: usize,
        dst: &mut BoundaryBuffer,
    ) -> Result<u64> {
        let slot_idx = usize::from(slot);
        if slot_idx >= 3 {
            return Err(stage_err(format!("invalid RDMA boundary slot {slot}")));
        }
        // Derive expected immediate locally from (expected_seq, slot) instead of trusting
        // any sender-supplied immediate echo on the control frame (HFI-10).
        let expected_imm = encode_rdma_imm(expected_seq, slot);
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
            for (r_idx, rail) in self.rails.iter_mut().enumerate() {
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
                        if wc.wr_id != rail.next_rx_wr_id {
                            return Err(stage_err(format!(
                                "RDMA recv wr_id mismatch on rail {}: expected {}, got {}",
                                rail.spec.dev_name, rail.next_rx_wr_id, wc.wr_id
                            )));
                        }
                        if wc.imm_data != expected_imm {
                            return Err(stage_err(format!(
                                "RDMA immediate sequence mismatch on step {expected_seq} slot {slot}: expected {expected_imm:#x}, got {:#x}",
                                wc.imm_data
                            )));
                        }
                        if completed[r_idx] {
                            return Err(stage_err("duplicate RDMA recv completion for one step"));
                        }
                        rail.next_rx_wr_id += 1;
                        let post_id = rail.next_post_wr_id;
                        rail.next_post_wr_id += 1;
                        self.fabric.post_recv_empty(rail.qp_id, post_id)?;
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
        let _ = self.drain_teardown();
    }
}

struct TxRailHandle {
    spec: DiscoveredHca,
    traffic_class: u8,
    hca_id: u64,
    send_cq: u64,
    recv_cq: u64,
    qp_id: u64,
    tx_mr: RdmaMrInfo,
    remote_slots: [SlotMrSpec; 3],
    max_chunk_bytes: usize,
}

fn teardown_tx_handles(
    fabric: &Arc<dyn RdmaFabric>,
    rails: &mut Vec<TxRailHandle>,
) -> (bool, Option<crate::Error>) {
    let mut first_err = None;
    let mut slabs_unconfirmed = false;
    for r in rails.drain(..) {
        let mr_ids = [r.tx_mr.mr_id];
        let (unconfirmed, res) = release_partial_rail(
            fabric.as_ref(),
            r.hca_id,
            Some(r.qp_id),
            &mr_ids,
            Some(r.send_cq),
            Some(r.recv_cq),
        );
        slabs_unconfirmed |= unconfirmed;
        if let Err(err) = res
            && first_err.is_none()
        {
            first_err = Some(err);
        }
    }
    (slabs_unconfirmed, first_err)
}

fn teardown_tx_rails(
    fabric: &Arc<dyn RdmaFabric>,
    rails: &mut Vec<TxRailHandle>,
    tx_buf: &mut Option<TxSlab>,
) -> Result<()> {
    let (slabs_unconfirmed, first_err) = teardown_tx_handles(fabric, rails);
    if slabs_unconfirmed {
        if let Some(buf) = tx_buf.take() {
            std::mem::forget(buf);
        }
    } else {
        drop(tx_buf.take());
    }
    if let Some(err) = first_err {
        std::mem::forget(Arc::clone(fabric));
        return Err(err);
    }
    Ok(())
}

fn rollback_tx_setup(
    fabric: &Arc<dyn RdmaFabric>,
    partial: Option<PartialRailHandles>,
    prior_rails: &mut Vec<TxRailHandle>,
    tx_buf: &mut Option<TxSlab>,
) -> Result<()> {
    let (p_unconfirmed, p_err) = match partial {
        Some(p) => {
            let (u, res) = release_partial_rail(
                fabric.as_ref(),
                p.hca_id,
                p.qp_id,
                &p.mr_ids,
                p.send_cq,
                p.recv_cq,
            );
            (u, res.err())
        }
        None => (false, None),
    };
    let (r_unconfirmed, r_err) = teardown_tx_handles(fabric, prior_rails);
    let slabs_unconfirmed = p_unconfirmed || r_unconfirmed;
    let first_err = p_err.or(r_err);
    if slabs_unconfirmed {
        if let Some(buf) = tx_buf.take() {
            std::mem::forget(buf);
        }
    } else {
        drop(tx_buf.take());
    }
    if let Some(err) = first_err {
        std::mem::forget(Arc::clone(fabric));
        return Err(err);
    }
    Ok(())
}

enum TxSlab {
    Owned(BoundaryBuffer),
    External(Arc<MappedSlab>),
}

impl TxSlab {
    fn as_ptr(&self) -> *const u8 {
        match self {
            Self::Owned(buf) => buf.as_ptr(),
            Self::External(slab) => slab.as_ptr(),
        }
    }

    fn capacity(&self) -> usize {
        match self {
            Self::Owned(buf) => buf.capacity(),
            Self::External(slab) => slab.capacity(),
        }
    }

    #[cfg(test)]
    fn generation(&self) -> u64 {
        match self {
            Self::Owned(buf) => buf.generation(),
            Self::External(slab) => slab.generation(),
        }
    }

    fn matches_external(&self, slab_ptr: usize) -> bool {
        matches!(self, Self::External(slab) if slab.as_ptr() as usize == slab_ptr)
    }
}

enum TxRailSetupOutcome {
    Enabled {
        rails: Vec<TxRailHandle>,
        replies: Vec<PairedRailReply>,
        tx_buf: TxSlab,
        detected_numa: Option<usize>,
    },
    Disabled {
        reply_bytes: Vec<u8>,
        detected_numa: Option<usize>,
        external_reg_mr_failed: bool,
    },
}

pub(crate) struct StageRdmaTx {
    fabric: Arc<dyn RdmaFabric>,
    min_bytes: usize,
    tx_buf: Option<TxSlab>,
    rails: Vec<TxRailHandle>,
    wr_seq: u64,
}

impl StageRdmaTx {
    #[allow(clippy::too_many_arguments)]
    #[cfg(test)]
    pub(crate) fn setup_from_offer(
        fabric: Arc<dyn RdmaFabric>,
        offer_bytes: &[u8],
        max_boundary_bytes: usize,
        numa_hint: Option<usize>,
        config: &StageRdmaConfig,
        configured_stage_ips: &[IpAddr],
        session_key: &[u8; 32],
        client_challenge: &[u8; 32],
        server_challenge: &[u8; 32],
    ) -> Result<(Vec<u8>, Option<Self>, Option<usize>)> {
        let mut teardown_failed = false;
        Self::setup_from_offer_checked(
            fabric,
            offer_bytes,
            max_boundary_bytes,
            numa_hint,
            config,
            configured_stage_ips,
            session_key,
            client_challenge,
            server_challenge,
            None,
            &mut teardown_failed,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn setup_rails_with_slab(
        fabric: &Arc<dyn RdmaFabric>,
        pairs: &[(DiscoveredHca, usize, &RailOffer)],
        max_boundary_bytes: usize,
        numa_hint: Option<usize>,
        traffic_class: Option<u8>,
        external_tx_slab: Option<Arc<MappedSlab>>,
        session_key: &[u8; 32],
        client_challenge: &[u8; 32],
        server_challenge: &[u8; 32],
        offer_bytes: &[u8],
        teardown_failed: &mut bool,
    ) -> Result<TxRailSetupOutcome> {
        let detected_numa = numa_hint.or_else(|| pairs.iter().find_map(|(h, _, _)| h.numa_node));
        let (is_external, reg_len, mut tx_buf) = match external_tx_slab {
            Some(slab) => (true, slab.capacity(), Some(TxSlab::External(slab))),
            None => {
                if !rdma_fits_host_memory(max_boundary_bytes, 1) {
                    return Ok(TxRailSetupOutcome::Disabled {
                        reply_bytes: encode_rdma_reply_disabled(
                            session_key,
                            client_challenge,
                            server_challenge,
                            offer_bytes,
                            "insufficient host memory headroom for RDMA TX slab",
                        ),
                        detected_numa: numa_hint,
                        external_reg_mr_failed: false,
                    });
                }
                let mut buf = BoundaryBuffer::new(detected_numa);
                buf.ensure_capacity(max_boundary_bytes)?;
                (false, max_boundary_bytes, Some(TxSlab::Owned(buf)))
            }
        };

        let mut rails: Vec<TxRailHandle> = Vec::with_capacity(pairs.len());
        let mut replies = Vec::with_capacity(pairs.len());
        for (spec, down_idx, offer) in pairs {
            let Ok(hca_id) = fabric.open_hca(spec) else {
                if let Err(err) = rollback_tx_setup(fabric, None, &mut rails, &mut tx_buf) {
                    *teardown_failed = true;
                    return Err(err);
                }
                return Ok(TxRailSetupOutcome::Disabled {
                    reply_bytes: encode_rdma_reply_disabled(
                        session_key,
                        client_challenge,
                        server_challenge,
                        offer_bytes,
                        "upstream cannot open HCA",
                    ),
                    detected_numa,
                    external_reg_mr_failed: false,
                });
            };
            let send_cq = match fabric.create_cq(hca_id, 64) {
                Ok(c) => c,
                Err(_) => {
                    if let Err(err) = rollback_tx_setup(
                        fabric,
                        Some(PartialRailHandles {
                            hca_id,
                            qp_id: None,
                            mr_ids: Vec::new(),
                            send_cq: None,
                            recv_cq: None,
                        }),
                        &mut rails,
                        &mut tx_buf,
                    ) {
                        *teardown_failed = true;
                        return Err(err);
                    }
                    return Ok(TxRailSetupOutcome::Disabled {
                        reply_bytes: encode_rdma_reply_disabled(
                            session_key,
                            client_challenge,
                            server_challenge,
                            offer_bytes,
                            "upstream ibv_create_cq failed",
                        ),
                        detected_numa,
                        external_reg_mr_failed: false,
                    });
                }
            };
            let recv_cq = match fabric.create_cq(hca_id, 8) {
                Ok(c) => c,
                Err(_) => {
                    if let Err(err) = rollback_tx_setup(
                        fabric,
                        Some(PartialRailHandles {
                            hca_id,
                            qp_id: None,
                            mr_ids: Vec::new(),
                            send_cq: Some(send_cq),
                            recv_cq: None,
                        }),
                        &mut rails,
                        &mut tx_buf,
                    ) {
                        *teardown_failed = true;
                        return Err(err);
                    }
                    return Ok(TxRailSetupOutcome::Disabled {
                        reply_bytes: encode_rdma_reply_disabled(
                            session_key,
                            client_challenge,
                            server_challenge,
                            offer_bytes,
                            "upstream ibv_create_cq failed",
                        ),
                        detected_numa,
                        external_reg_mr_failed: false,
                    });
                }
            };
            let qp = match fabric.create_qp(hca_id, send_cq, recv_cq, MAX_RDMA_SEND_WR, 1) {
                Ok(q) => q,
                Err(_) => {
                    if let Err(err) = rollback_tx_setup(
                        fabric,
                        Some(PartialRailHandles {
                            hca_id,
                            qp_id: None,
                            mr_ids: Vec::new(),
                            send_cq: Some(send_cq),
                            recv_cq: Some(recv_cq),
                        }),
                        &mut rails,
                        &mut tx_buf,
                    ) {
                        *teardown_failed = true;
                        return Err(err);
                    }
                    return Ok(TxRailSetupOutcome::Disabled {
                        reply_bytes: encode_rdma_reply_disabled(
                            session_key,
                            client_challenge,
                            server_challenge,
                            offer_bytes,
                            "upstream ibv_create_qp failed",
                        ),
                        detected_numa,
                        external_reg_mr_failed: false,
                    });
                }
            };
            if let Err(err) = fabric.init_qp(qp.qp_id, spec.port_num) {
                if let Err(rb_err) = rollback_tx_setup(
                    fabric,
                    Some(PartialRailHandles {
                        hca_id,
                        qp_id: Some(qp.qp_id),
                        mr_ids: Vec::new(),
                        send_cq: Some(send_cq),
                        recv_cq: Some(recv_cq),
                    }),
                    &mut rails,
                    &mut tx_buf,
                ) {
                    *teardown_failed = true;
                    return Err(rb_err);
                }
                return Ok(TxRailSetupOutcome::Disabled {
                    reply_bytes: encode_rdma_reply_disabled(
                        session_key,
                        client_challenge,
                        server_challenge,
                        offer_bytes,
                        &err.to_string(),
                    ),
                    detected_numa,
                    external_reg_mr_failed: false,
                });
            }
            let tx_ptr = tx_buf
                .as_ref()
                .expect("tx_buf initialized")
                .as_ptr() as *mut u8;
            let tx_mr = match unsafe { fabric.reg_mr(hca_id, tx_ptr, reg_len) } {
                Ok(mr) => mr,
                Err(_) => {
                    if let Err(rb_err) = rollback_tx_setup(
                        fabric,
                        Some(PartialRailHandles {
                            hca_id,
                            qp_id: Some(qp.qp_id),
                            mr_ids: Vec::new(),
                            send_cq: Some(send_cq),
                            recv_cq: Some(recv_cq),
                        }),
                        &mut rails,
                        &mut tx_buf,
                    ) {
                        *teardown_failed = true;
                        return Err(rb_err);
                    }
                    return Ok(TxRailSetupOutcome::Disabled {
                        reply_bytes: encode_rdma_reply_disabled(
                            session_key,
                            client_challenge,
                            server_challenge,
                            offer_bytes,
                            "upstream ibv_reg_mr failed",
                        ),
                        detected_numa,
                        external_reg_mr_failed: is_external,
                    });
                }
            };
            let mtu = spec.mtu.min(offer.mtu).max(1);
            let resolved_tc =
                resolve_roce_traffic_class(traffic_class, &spec.dev_name, spec.port_num);
            if let Err(err) = fabric.connect_qp(
                qp.qp_id,
                spec.port_num,
                spec.gid_index,
                mtu,
                offer.qp_num,
                offer.lid,
                offer.gid,
                resolved_tc,
            ) {
                if let Err(rb_err) = rollback_tx_setup(
                    fabric,
                    Some(PartialRailHandles {
                        hca_id,
                        qp_id: Some(qp.qp_id),
                        mr_ids: vec![tx_mr.mr_id],
                        send_cq: Some(send_cq),
                        recv_cq: Some(recv_cq),
                    }),
                    &mut rails,
                    &mut tx_buf,
                ) {
                    *teardown_failed = true;
                    return Err(rb_err);
                }
                return Ok(TxRailSetupOutcome::Disabled {
                    reply_bytes: encode_rdma_reply_disabled(
                        session_key,
                        client_challenge,
                        server_challenge,
                        offer_bytes,
                        &err.to_string(),
                    ),
                    detected_numa,
                    external_reg_mr_failed: false,
                });
            }
            let max_chunk_bytes = usize::try_from(spec.max_msg_sz.min(offer.max_msg_sz))
                .ok()
                .filter(|&v| v >= 4096)
                .unwrap_or(RDMA_CHUNK_FALLBACK_BYTES)
                .min(128 * 1024 * 1024);
            replies.push(PairedRailReply {
                downstream_rail_index: *down_idx as u8,
                gid: spec.gid,
                lid: spec.lid,
                mtu,
                qp_num: qp.qp_num,
            });
            rails.push(TxRailHandle {
                spec: spec.clone(),
                traffic_class: resolved_tc,
                hca_id,
                send_cq,
                recv_cq,
                qp_id: qp.qp_id,
                tx_mr,
                remote_slots: offer.slots.clone(),
                max_chunk_bytes,
            });
        }

        Ok(TxRailSetupOutcome::Enabled {
            rails,
            replies,
            tx_buf: tx_buf.expect("tx_buf retained on success"),
            detected_numa,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn setup_from_offer_checked(
        fabric: Arc<dyn RdmaFabric>,
        offer_bytes: &[u8],
        max_boundary_bytes: usize,
        numa_hint: Option<usize>,
        config: &StageRdmaConfig,
        configured_stage_ips: &[IpAddr],
        session_key: &[u8; 32],
        client_challenge: &[u8; 32],
        server_challenge: &[u8; 32],
        external_tx_slab: Option<Arc<MappedSlab>>,
        teardown_failed: &mut bool,
    ) -> Result<(Vec<u8>, Option<Self>, Option<usize>)> {
        let Some((min_bytes, offers)) = decode_rdma_offer(session_key, client_challenge, offer_bytes)? else {
            return Ok((
                encode_rdma_reply_disabled(
                    session_key,
                    client_challenge,
                    server_challenge,
                    offer_bytes,
                    "downstream offered TCP only",
                ),
                None,
                None,
            ));
        };
        if config.mode == StageRdmaMode::Off || !rdma_enabled_for_endpoints(config, configured_stage_ips) {
            return Ok((
                encode_rdma_reply_disabled(
                    session_key,
                    client_challenge,
                    server_challenge,
                    offer_bytes,
                    "upstream RDMA disabled by configuration",
                ),
                None,
                None,
            ));
        }
        let effective_min = min_bytes.max(config.min_bytes).max(4096);
        if offers.is_empty() || max_boundary_bytes == 0 || max_boundary_bytes < effective_min {
            return Ok((
                encode_rdma_reply_disabled(
                    session_key,
                    client_challenge,
                    server_challenge,
                    offer_bytes,
                    "boundary below RDMA threshold",
                ),
                None,
                None,
            ));
        }
        let mut local_hcas = match fabric.discover_rails(&config.devs, configured_stage_ips) {
            Ok(list) => list,
            Err(err) => {
                eprintln!("warning: upstream RoCEv2 initialization failed ({err}); using TCP");
                return Ok((
                    encode_rdma_reply_disabled(
                        session_key,
                        client_challenge,
                        server_challenge,
                        offer_bytes,
                        &err.to_string(),
                    ),
                    None,
                    None,
                ));
            }
        };
        if local_hcas.is_empty() {
            eprintln!(
                "info: upstream RoCEv2 discovery found no active Ethernet HCA matching stage subnet policy; using TCP"
            );
            return Ok((
                encode_rdma_reply_disabled(
                    session_key,
                    client_challenge,
                    server_challenge,
                    offer_bytes,
                    "upstream has no active RoCEv2 Ethernet HCA",
                ),
                None,
                None,
            ));
        }

        // Pair local HCAs with downstream offers BEFORE allocating TX slabs, enforcing the
        // selected local interface's exact subnet in both directions (R06/HFI-14).
        let iface_entries = resolve_net_iface_entries();
        let scope =
            StageSubnetScope::from_stage_ips_with_ifaces(configured_stage_ips, &iface_entries);
        let mut pairs: Vec<(DiscoveredHca, usize, &RailOffer)> = Vec::new();
        let mut used_offers = vec![false; offers.len()];
        while !local_hcas.is_empty() {
            let mut best: Option<(u8, usize, usize)> = None;
            for (li, lh) in local_hcas.iter().enumerate() {
                for (ri, ro) in offers.iter().enumerate() {
                    if used_offers[ri] {
                        continue;
                    }
                    let score = peer_gid_match_score_with_ifaces(
                        &lh.gid,
                        &ro.gid,
                        &scope,
                        &iface_entries,
                    );
                    if score > 0 && best.is_none_or(|(bscore, _, _)| score > bscore) {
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
                encode_rdma_reply_disabled(
                    session_key,
                    client_challenge,
                    server_challenge,
                    offer_bytes,
                    "no matching upstream/downstream RoCEv2 subnets",
                ),
                None,
                numa_hint,
            ));
        }

        let eligible_external = external_tx_slab.filter(|slab| slab.capacity() >= max_boundary_bytes);
        let outcome = match Self::setup_rails_with_slab(
            &fabric,
            &pairs,
            max_boundary_bytes,
            numa_hint,
            config.traffic_class,
            eligible_external,
            session_key,
            client_challenge,
            server_challenge,
            offer_bytes,
            teardown_failed,
        )? {
            TxRailSetupOutcome::Disabled {
                external_reg_mr_failed: true,
                ..
            } => {
                eprintln!(
                    "warning: upstream ibv_reg_mr failed on CUDA-registered output slab; falling back to internal RDMA TX slab"
                );
                Self::setup_rails_with_slab(
                    &fabric,
                    &pairs,
                    max_boundary_bytes,
                    numa_hint,
                    config.traffic_class,
                    None,
                    session_key,
                    client_challenge,
                    server_challenge,
                    offer_bytes,
                    teardown_failed,
                )?
            }
            other => other,
        };

        let (rails, replies, tx_buf, detected_numa) = match outcome {
            TxRailSetupOutcome::Enabled {
                rails,
                replies,
                tx_buf,
                detected_numa,
            } => (rails, replies, tx_buf, detected_numa),
            TxRailSetupOutcome::Disabled {
                reply_bytes,
                detected_numa,
                ..
            } => return Ok((reply_bytes, None, detected_numa)),
        };

        let reply_bytes = encode_rdma_reply_enabled(
            session_key,
            client_challenge,
            server_challenge,
            offer_bytes,
            effective_min,
            &replies,
        );
        let rail_names: Vec<&str> = rails.iter().map(|r| r.spec.dev_name.as_str()).collect();
        let tc_strs: Vec<String> = rails.iter().map(|r| r.traffic_class.to_string()).collect();
        let zero_copy = matches!(tx_buf, TxSlab::External(_));
        eprintln!(
            "info: upstream stage RoCEv2 active: {} rail(s) [{}], tclass=[{}], zero_copy={zero_copy}",
            rails.len(),
            rail_names.join(", "),
            tc_strs.join(", "),
        );
        Ok((
            reply_bytes,
            Some(Self {
                fabric,
                min_bytes: effective_min,
                tx_buf: Some(tx_buf),
                rails,
                wr_seq: 0,
            }),
            detected_numa,
        ))
    }

    pub(crate) fn min_bytes(&self) -> usize {
        self.min_bytes
    }

    pub(crate) fn matches_external_slab(&self, slab_ptr: usize) -> bool {
        self.tx_buf
            .as_ref()
            .is_some_and(|buf| buf.matches_external(slab_ptr))
    }

    #[cfg(test)]
    pub(crate) fn rail_count(&self) -> usize {
        self.rails.len()
    }

    /// Tear down all TX QPs/MRs/CQs/HCAs in dependency order before dropping `tx_buf`.
    pub(crate) fn drain_teardown(&mut self) -> Result<()> {
        teardown_tx_rails(&self.fabric, &mut self.rails, &mut self.tx_buf)
    }

    pub(crate) fn send_boundary_slot(
        &mut self,
        seq: u64,
        slot: u8,
        payload: &[u8],
    ) -> Result<(u64, u32)> {
        let tx_buf = match self.tx_buf.as_mut() {
            Some(TxSlab::Owned(buf)) => buf,
            Some(TxSlab::External(_)) => {
                return Err(stage_err(
                    "upstream RDMA TX configured for external slab requires in-place send",
                ));
            }
            None => return Err(stage_err("upstream RDMA TX buffer already torn down")),
        };
        if payload.len() > tx_buf.capacity() {
            return Err(stage_err(format!(
                "upstream boundary length {} exceeds pre-registered RDMA TX capacity {}",
                payload.len(),
                tx_buf.capacity()
            )));
        }
        let tx_gen = tx_buf.generation();
        tx_buf.copy_into_existing(payload)?;
        if tx_buf.generation() != tx_gen {
            return Err(stage_err(
                "upstream boundary changed pre-registered RDMA TX buffer generation",
            ));
        }
        self.send_boundary_slot_at(seq, slot, 0, payload.len())
    }

    pub(crate) fn send_boundary_slot_inplace(
        &mut self,
        seq: u64,
        slot: u8,
        local_offset: usize,
        len: usize,
    ) -> Result<(u64, u32)> {
        match self.tx_buf.as_ref() {
            Some(TxSlab::External(_)) => self.send_boundary_slot_at(seq, slot, local_offset, len),
            Some(TxSlab::Owned(_)) => Err(stage_err(
                "upstream RDMA TX configured for internal buffer cannot send external slab in-place",
            )),
            None => Err(stage_err("upstream RDMA TX buffer already torn down")),
        }
    }

    fn send_boundary_slot_at(
        &mut self,
        seq: u64,
        slot: u8,
        local_offset: usize,
        len: usize,
    ) -> Result<(u64, u32)> {
        let slot_idx = usize::from(slot);
        if slot_idx >= 3 {
            return Err(stage_err(format!("invalid RDMA boundary slot {slot}")));
        }
        let tx_buf = self
            .tx_buf
            .as_ref()
            .ok_or_else(|| stage_err("upstream RDMA TX buffer already torn down"))?;
        let end_offset = local_offset
            .checked_add(len)
            .ok_or_else(|| stage_err("upstream boundary offset overflow"))?;
        if end_offset > tx_buf.capacity() {
            return Err(stage_err(format!(
                "upstream boundary length {len} (offset {local_offset}) exceeds pre-registered RDMA TX capacity {}",
                tx_buf.capacity()
            )));
        }
        let imm = encode_rdma_imm(seq, slot);
        let ranges = split_stripe_ranges(len, self.rails.len());

        // Preflight ALL rails, ranges, checked end-addresses, and WR counts BEFORE posting any
        // RDMA WR to any rail (HFI-09).
        let mut prepared_chunks: Vec<Vec<RdmaWriteChunk>> = Vec::with_capacity(self.rails.len());
        for (r_idx, rail) in self.rails.iter().enumerate() {
            let range = &ranges[r_idx];
            let remote_slot = &rail.remote_slots[slot_idx];
            if len > remote_slot.cap || range.end > remote_slot.cap {
                return Err(stage_err(format!(
                    "boundary length {len} exceeds remote RDMA slot capacity {}",
                    remote_slot.cap
                )));
            }
            let local_slot_end = rail
                .tx_mr
                .local_addr
                .checked_add(rail.tx_mr.len as u64)
                .ok_or_else(|| stage_err("RDMA local MR address overflow"))?;
            let local_rel_end = local_offset
                .checked_add(range.end)
                .ok_or_else(|| stage_err("RDMA local stripe offset overflow"))?;
            let local_write_end = rail
                .tx_mr
                .local_addr
                .checked_add(local_rel_end as u64)
                .ok_or_else(|| stage_err("RDMA local stripe address overflow"))?;
            if local_write_end > local_slot_end {
                return Err(stage_err("RDMA local stripe exceeds registered MR"));
            }
            let remote_slot_end = remote_slot
                .remote_addr
                .checked_add(remote_slot.cap as u64)
                .ok_or_else(|| stage_err("RDMA remote slot end-address overflow"))?;
            let remote_write_end = remote_slot
                .remote_addr
                .checked_add(range.end as u64)
                .ok_or_else(|| stage_err("RDMA remote stripe end-address overflow"))?;
            if remote_write_end > remote_slot_end {
                return Err(stage_err("RDMA remote stripe exceeds registered slot"));
            }

            let chunk_cap = rail.max_chunk_bytes.max(4096);
            let mut chunks = Vec::new();
            let mut off = range.start;
            while off < range.end {
                let chunk_len = (range.end - off).min(chunk_cap);
                let len_u32 = u32::try_from(chunk_len)
                    .map_err(|_| stage_err(format!("RDMA chunk length {chunk_len} exceeds u32::MAX")))?;
                let src_off = local_offset
                    .checked_add(off)
                    .ok_or_else(|| stage_err("RDMA local chunk offset overflow"))?;
                let local_addr = rail
                    .tx_mr
                    .local_addr
                    .checked_add(src_off as u64)
                    .ok_or_else(|| stage_err("RDMA local chunk address overflow"))?;
                let remote_addr = remote_slot
                    .remote_addr
                    .checked_add(off as u64)
                    .ok_or_else(|| stage_err("RDMA remote chunk address overflow"))?;
                chunks.push(RdmaWriteChunk {
                    local_addr,
                    length: len_u32,
                    lkey: rail.tx_mr.lkey,
                    remote_addr,
                    rkey: remote_slot.rkey,
                });
                off += chunk_len;
            }
            if chunks.is_empty() {
                chunks.push(RdmaWriteChunk {
                    local_addr: rail.tx_mr.local_addr,
                    length: 0,
                    lkey: rail.tx_mr.lkey,
                    remote_addr: remote_slot.remote_addr,
                    rkey: remote_slot.rkey,
                });
            }
            if chunks.len() > MAX_RDMA_SEND_WR as usize {
                return Err(stage_err(format!(
                    "RDMA chunk chain {} exceeds MAX_RDMA_SEND_WR ({MAX_RDMA_SEND_WR})",
                    chunks.len()
                )));
            }
            prepared_chunks.push(chunks);
        }

        let start = Instant::now();
        let mut expected_wr_ids = Vec::with_capacity(self.rails.len());
        for (rail, chunks) in self.rails.iter().zip(prepared_chunks.iter()) {
            self.wr_seq += 1;
            let wr_id = self.wr_seq;
            self.fabric
                .post_rdma_write_imm(rail.qp_id, chunks, imm, wr_id)?;
            expected_wr_ids.push(wr_id);
        }

        let deadline = start + STEP_TIMEOUT;
        let mut completed = vec![false; expected_wr_ids.len()];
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
                        if wc.opcode != IBV_WC_RDMA_WRITE {
                            return Err(stage_err(format!(
                                "unexpected RDMA send completion opcode {} on rail {}",
                                wc.opcode, rail.spec.dev_name
                            )));
                        }
                        if wc.wr_id != expected_wr_ids[r_idx] {
                            return Err(stage_err(format!(
                                "RDMA send completion wr_id mismatch on rail {}: expected {}, got {}",
                                rail.spec.dev_name, expected_wr_ids[r_idx], wc.wr_id
                            )));
                        }
                        if completed[r_idx] {
                            return Err(stage_err("duplicate RDMA send completion for one step"));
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
}

impl Drop for StageRdmaTx {
    fn drop(&mut self) {
        let _ = self.drain_teardown();
    }
}

#[cfg(test)]
pub(crate) mod testing {
    use super::*;
    use std::collections::{HashSet, VecDeque};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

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
        send_opcode_override: Option<u32>,
        send_wr_id_override: Option<u64>,
    }

    #[derive(Default)]
    struct EndpointCtl {
        custom_hcas: Option<Vec<DiscoveredHca>>,
        multi_gid_hcas: Option<Vec<(DiscoveredHca, Vec<(u8, [u8; 16])>)>>,
        owned_hcas: HashSet<u64>,
        owned_qps: HashSet<u64>,
        owned_mrs: HashSet<u64>,
        owned_cqs: HashSet<u64>,
        qp_create_order: Vec<u64>,
        qp_recv_posts: HashMap<u64, usize>,
        hca_devs: HashMap<u64, String>,
        qp_devs: HashMap<u64, String>,
        hca_open_calls: usize,
        create_cq_calls: usize,
        create_qp_calls: usize,
        init_qp_calls: usize,
        reg_mr_calls: usize,
        connect_calls: usize,
        connect_traffic_classes: Vec<u8>,
        post_recv_calls: usize,
        destroy_qp_calls: usize,
        destroy_cq_calls: usize,
        close_hca_calls: usize,
        fail_open_hca_after: Option<usize>,
        fail_create_cq_after: Option<usize>,
        fail_create_qp_after: Option<usize>,
        fail_init_qp_after: Option<usize>,
        fail_reg_mr_after: Option<usize>,
        fail_reg_mr_addrs: HashSet<u64>,
        fail_connect_qp_after: Option<usize>,
        fail_connect_qp_on_dev: Option<String>,
        fail_post_recv_on_dev: Option<String>,
        fail_destroy_qp_on_dev: Option<String>,
        fail_destroy_qp_on_call: Option<usize>,
        fail_destroy_cq_after: Option<usize>,
        fail_close_hca_after: Option<usize>,
    }

    pub(crate) struct MockStageRdmaFabric {
        available: bool,
        mr_regs: AtomicUsize,
        write_imm_count: AtomicUsize,
        inject_send_err: AtomicBool,
        inject_post_recv_err: AtomicBool,
        inject_destroy_qp_err: AtomicBool,
        inject_dereg_mr_err: AtomicBool,
        state: Arc<Mutex<MockState>>,
        ctl: Mutex<EndpointCtl>,
    }

    impl MockStageRdmaFabric {
        fn with_shared(available: bool, state: Arc<Mutex<MockState>>) -> Self {
            Self {
                available,
                mr_regs: AtomicUsize::new(0),
                write_imm_count: AtomicUsize::new(0),
                inject_send_err: AtomicBool::new(false),
                inject_post_recv_err: AtomicBool::new(false),
                inject_destroy_qp_err: AtomicBool::new(false),
                inject_dereg_mr_err: AtomicBool::new(false),
                state,
                ctl: Mutex::new(EndpointCtl::default()),
            }
        }

        pub(crate) fn dual_rail_rocev2() -> Self {
            Self::with_shared(true, Arc::new(Mutex::new(MockState::default())))
        }

        /// Construct an `(upstream, downstream)` mock fabric pair sharing the same QPN/MR/CQ
        /// directory so QP connects verify actual peer QPNs across both endpoints while isolating
        /// per-endpoint handle ownership and fault injection (R10).
        pub(crate) fn dual_rail_rocev2_pair() -> (Arc<Self>, Arc<Self>) {
            let shared = Arc::new(Mutex::new(MockState::default()));
            (
                Arc::new(Self::with_shared(true, Arc::clone(&shared))),
                Arc::new(Self::with_shared(true, shared)),
            )
        }

        pub(crate) fn unavailable() -> Self {
            Self::with_shared(false, Arc::new(Mutex::new(MockState::default())))
        }

        pub(crate) fn with_custom_hcas(hcas: Vec<DiscoveredHca>) -> Self {
            let fabric = Self::dual_rail_rocev2();
            fabric.ctl.lock().unwrap().custom_hcas = Some(hcas);
            fabric
        }

        pub(crate) fn with_multi_gid_hcas(
            hcas: Vec<(DiscoveredHca, Vec<(u8, [u8; 16])>)>,
        ) -> Self {
            let fabric = Self::dual_rail_rocev2();
            fabric.ctl.lock().unwrap().multi_gid_hcas = Some(hcas);
            fabric
        }

        #[allow(dead_code)]
        pub(crate) fn mr_registrations(&self) -> usize {
            self.mr_regs.load(Ordering::Relaxed)
        }

        pub(crate) fn rdma_write_imm_count(&self) -> usize {
            self.write_imm_count.load(Ordering::Relaxed)
        }

        pub(crate) fn active_handles(&self) -> (usize, usize, usize) {
            let c = self.ctl.lock().unwrap();
            (c.owned_qps.len(), c.owned_mrs.len(), c.owned_cqs.len())
        }

        pub(crate) fn active_hcas(&self) -> usize {
            self.ctl.lock().unwrap().owned_hcas.len()
        }

        pub(crate) fn connect_calls(&self) -> usize {
            self.ctl.lock().unwrap().connect_calls
        }

        pub(crate) fn connect_traffic_classes(&self) -> Vec<u8> {
            self.ctl.lock().unwrap().connect_traffic_classes.clone()
        }

        pub(crate) fn recv_posts_on_qp_index(&self, idx: usize) -> usize {
            let c = self.ctl.lock().unwrap();
            c.qp_create_order
                .get(idx)
                .and_then(|qp| c.qp_recv_posts.get(qp).copied())
                .unwrap_or(0)
        }

        pub(crate) fn fail_connect_qp_after(&self, count: usize) {
            self.ctl.lock().unwrap().fail_connect_qp_after = Some(count);
        }

        pub(crate) fn fail_connect_qp_on_dev(&self, dev: &str) {
            self.ctl.lock().unwrap().fail_connect_qp_on_dev = Some(dev.to_string());
        }

        pub(crate) fn fail_post_recv_on_dev(&self, dev: &str) {
            self.ctl.lock().unwrap().fail_post_recv_on_dev = Some(dev.to_string());
        }

        pub(crate) fn fail_open_hca_after(&self, count: usize) {
            self.ctl.lock().unwrap().fail_open_hca_after = Some(count);
        }

        pub(crate) fn fail_create_cq_after(&self, count: usize) {
            self.ctl.lock().unwrap().fail_create_cq_after = Some(count);
        }

        pub(crate) fn fail_create_qp_after(&self, count: usize) {
            self.ctl.lock().unwrap().fail_create_qp_after = Some(count);
        }

        pub(crate) fn fail_init_qp_after(&self, count: usize) {
            self.ctl.lock().unwrap().fail_init_qp_after = Some(count);
        }

        pub(crate) fn fail_reg_mr_after(&self, count: usize) {
            self.ctl.lock().unwrap().fail_reg_mr_after = Some(count);
        }

        pub(crate) fn fail_reg_mr_for_addr(&self, addr: u64) {
            self.ctl.lock().unwrap().fail_reg_mr_addrs.insert(addr);
        }

        pub(crate) fn set_inject_dereg_mr_err(&self, fail: bool) {
            self.inject_dereg_mr_err.store(fail, Ordering::Relaxed);
        }

        pub(crate) fn fail_destroy_qp_on_dev(&self, dev: &str) {
            self.ctl.lock().unwrap().fail_destroy_qp_on_dev = Some(dev.to_string());
        }

        pub(crate) fn fail_destroy_qp_on_call(&self, call_idx: usize) {
            self.ctl.lock().unwrap().fail_destroy_qp_on_call = Some(call_idx);
        }

        pub(crate) fn fail_destroy_cq_after(&self, count: usize) {
            self.ctl.lock().unwrap().fail_destroy_cq_after = Some(count);
        }

        pub(crate) fn fail_close_hca_after(&self, count: usize) {
            self.ctl.lock().unwrap().fail_close_hca_after = Some(count);
        }

        pub(crate) fn set_fail_post_recv(&self, fail: bool) {
            self.inject_post_recv_err.store(fail, Ordering::Relaxed);
        }

        pub(crate) fn set_fail_destroy_qp(&self, fail: bool) {
            self.inject_destroy_qp_err.store(fail, Ordering::Relaxed);
        }

        pub(crate) fn set_fail_dereg_mr(&self, fail: bool) {
            self.inject_dereg_mr_err.store(fail, Ordering::Relaxed);
        }

        pub(crate) fn set_send_wc_override(&self, opcode: Option<u32>, wr_id: Option<u64>) {
            let mut s = self.state.lock().unwrap();
            s.send_opcode_override = opcode;
            s.send_wr_id_override = wr_id;
        }

        pub(crate) fn make_ipv4_gid(a: u8, b: u8, c: u8, d: u8) -> [u8; 16] {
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
        fn discover_rails(
            &self,
            hint_devs: &[String],
            configured_stage_ips: &[IpAddr],
        ) -> Result<Vec<DiscoveredHca>> {
            if !self.available {
                return Ok(Vec::new());
            }
            let scope = StageSubnetScope::from_stage_ips(configured_stage_ips);
            if let Some(multi) = self.ctl.lock().unwrap().multi_gid_hcas.clone() {
                let mut out: Vec<DiscoveredHca> = multi
                    .into_iter()
                    .filter(|(h, _)| hint_devs.is_empty() || hint_devs.contains(&h.dev_name))
                    .filter_map(|(mut h, gids)| {
                        let (gid_index, gid) = pick_eligible_roce_gid(gids, &scope)?;
                        h.gid_index = gid_index;
                        h.gid = gid;
                        Some(h)
                    })
                    .collect();
                out.sort_by(|a, b| a.dev_name.cmp(&b.dev_name));
                out.truncate(MAX_STAGE_RAILS);
                return Ok(out);
            }
            if let Some(custom) = self.ctl.lock().unwrap().custom_hcas.clone() {
                let mut out: Vec<DiscoveredHca> = custom
                    .into_iter()
                    .filter(|h| hint_devs.is_empty() || hint_devs.contains(&h.dev_name))
                    .filter(|h| scope.allows_gid(&h.gid))
                    .collect();
                out.sort_by(|a, b| a.dev_name.cmp(&b.dev_name));
                out.truncate(MAX_STAGE_RAILS);
                return Ok(out);
            }
            let hcas = vec![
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
            ];
            let mut out: Vec<DiscoveredHca> = hcas
                .into_iter()
                .filter(|h| hint_devs.is_empty() || hint_devs.contains(&h.dev_name))
                .filter(|h| scope.allows_gid(&h.gid))
                .collect();
            out.sort_by(|a, b| a.dev_name.cmp(&b.dev_name));
            out.truncate(MAX_STAGE_RAILS);
            Ok(out)
        }

        fn open_hca(&self, spec: &DiscoveredHca) -> Result<u64> {
            let mut c = self.ctl.lock().unwrap();
            let call = c.hca_open_calls;
            c.hca_open_calls += 1;
            if c.fail_open_hca_after.is_some_and(|l| call >= l) {
                return Err(stage_err("simulated ibv_open_device failure"));
            }
            let mut s = self.state.lock().unwrap();
            s.next_id += 1;
            let id = s.next_id;
            c.owned_hcas.insert(id);
            c.hca_devs.insert(id, spec.dev_name.clone());
            Ok(id)
        }

        unsafe fn reg_mr(&self, _hca_id: u64, addr: *mut u8, len: usize) -> Result<RdmaMrInfo> {
            let mut c = self.ctl.lock().unwrap();
            let call = c.reg_mr_calls;
            c.reg_mr_calls += 1;
            if c.fail_reg_mr_after.is_some_and(|l| call >= l)
                || c.fail_reg_mr_addrs.contains(&(addr as u64))
            {
                return Err(stage_err("simulated ibv_reg_mr failure"));
            }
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
            c.owned_mrs.insert(mr_id);
            self.mr_regs.fetch_add(1, Ordering::Relaxed);
            Ok(RdmaMrInfo {
                mr_id,
                local_addr: addr as u64,
                lkey: rkey ^ 0x5555,
                rkey,
                len,
            })
        }

        fn dereg_mr(&self, _hca_id: u64, mr_id: u64) -> Result<()> {
            if self.inject_dereg_mr_err.load(Ordering::Relaxed) {
                return Err(stage_err("simulated ibv_dereg_mr failure"));
            }
            self.state.lock().unwrap().mrs.remove(&mr_id);
            self.ctl.lock().unwrap().owned_mrs.remove(&mr_id);
            Ok(())
        }

        fn create_cq(&self, _hca_id: u64, _cqe: i32) -> Result<u64> {
            let mut c = self.ctl.lock().unwrap();
            let call = c.create_cq_calls;
            c.create_cq_calls += 1;
            if c.fail_create_cq_after.is_some_and(|l| call >= l) {
                return Err(stage_err("simulated ibv_create_cq failure"));
            }
            let mut s = self.state.lock().unwrap();
            s.next_id += 1;
            let cq_id = s.next_id;
            s.cqs.insert(cq_id, VecDeque::new());
            c.owned_cqs.insert(cq_id);
            Ok(cq_id)
        }

        fn destroy_cq(&self, _hca_id: u64, cq_id: u64) -> Result<()> {
            let mut c = self.ctl.lock().unwrap();
            let call = c.destroy_cq_calls;
            c.destroy_cq_calls += 1;
            if c.fail_destroy_cq_after.is_some_and(|l| call >= l) {
                return Err(stage_err("simulated ibv_destroy_cq failure"));
            }
            self.state.lock().unwrap().cqs.remove(&cq_id);
            c.owned_cqs.remove(&cq_id);
            Ok(())
        }

        fn create_qp(
            &self,
            hca_id: u64,
            send_cq: u64,
            recv_cq: u64,
            _max_send_wr: u32,
            _max_recv_wr: u32,
        ) -> Result<RdmaQpCreated> {
            let mut c = self.ctl.lock().unwrap();
            let call = c.create_qp_calls;
            c.create_qp_calls += 1;
            if c.fail_create_qp_after.is_some_and(|l| call >= l) {
                return Err(stage_err("simulated ibv_create_qp failure"));
            }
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
            c.owned_qps.insert(qp_id);
            c.qp_create_order.push(qp_id);
            if let Some(dev) = c.hca_devs.get(&hca_id).cloned() {
                c.qp_devs.insert(qp_id, dev);
            }
            Ok(RdmaQpCreated { qp_id, qp_num })
        }

        fn init_qp(&self, _qp_id: u64, _port_num: u8) -> Result<()> {
            let mut c = self.ctl.lock().unwrap();
            let call = c.init_qp_calls;
            c.init_qp_calls += 1;
            if c.fail_init_qp_after.is_some_and(|l| call >= l) {
                return Err(stage_err("simulated ibv_modify_qp(INIT) failure"));
            }
            Ok(())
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
            traffic_class: u8,
        ) -> Result<()> {
            let mut c = self.ctl.lock().unwrap();
            let call_idx = c.connect_calls;
            c.connect_calls += 1;
            if let Some(limit) = c.fail_connect_qp_after
                && call_idx >= limit
            {
                return Err(stage_err("simulated connect_qp failure"));
            }
            if let Some(target_dev) = c.fail_connect_qp_on_dev.as_deref()
                && c.qp_devs.get(&qp_id).map(String::as_str) == Some(target_dev)
            {
                return Err(stage_err(format!("simulated connect_qp failure on {target_dev}")));
            }
            c.connect_traffic_classes.push(traffic_class);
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

        fn destroy_qp(&self, qp_id: u64) -> Result<()> {
            let mut c = self.ctl.lock().unwrap();
            let call = c.destroy_qp_calls;
            c.destroy_qp_calls += 1;
            if self.inject_destroy_qp_err.load(Ordering::Relaxed) {
                return Err(stage_err("simulated ibv_destroy_qp failure"));
            }
            if c.fail_destroy_qp_on_call == Some(call) {
                return Err(stage_err("simulated ibv_destroy_qp failure on call"));
            }
            if let Some(target_dev) = c.fail_destroy_qp_on_dev.as_deref()
                && c.qp_devs.get(&qp_id).map(String::as_str) == Some(target_dev)
            {
                return Err(stage_err(format!("simulated ibv_destroy_qp failure on {target_dev}")));
            }
            self.state.lock().unwrap().qps.remove(&qp_id);
            c.owned_qps.remove(&qp_id);
            Ok(())
        }

        fn close_hca(&self, hca_id: u64) -> Result<()> {
            let mut c = self.ctl.lock().unwrap();
            let call = c.close_hca_calls;
            c.close_hca_calls += 1;
            if c.fail_close_hca_after.is_some_and(|l| call >= l) {
                return Err(stage_err("simulated ibv_close_device failure"));
            }
            c.owned_hcas.remove(&hca_id);
            Ok(())
        }

        fn post_recv_empty(&self, qp_id: u64, wr_id: u64) -> Result<()> {
            let mut c = self.ctl.lock().unwrap();
            c.post_recv_calls += 1;
            if self.inject_post_recv_err.load(Ordering::Relaxed) {
                return Err(stage_err("simulated post_recv_empty failure"));
            }
            if let Some(target_dev) = c.fail_post_recv_on_dev.as_deref()
                && c.qp_devs.get(&qp_id).map(String::as_str) == Some(target_dev)
            {
                return Err(stage_err(format!("simulated post_recv_empty failure on {target_dev}")));
            }
            let mut s = self.state.lock().unwrap();
            let qp = s
                .qps
                .get_mut(&qp_id)
                .ok_or_else(|| stage_err("unknown mock QP in post_recv"))?;
            qp.posted_recvs.push_back(wr_id);
            *c.qp_recv_posts.entry(qp_id).or_default() += 1;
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
                    opcode: IBV_WC_RDMA_WRITE,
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
            let send_opcode = s.send_opcode_override.unwrap_or(IBV_WC_RDMA_WRITE);
            let send_wr_id = s.send_wr_id_override.unwrap_or(wr_id);
            s.cqs.get_mut(&send_cq).unwrap().push_back(RdmaWc {
                wr_id: send_wr_id,
                status: IBV_WC_SUCCESS,
                opcode: send_opcode,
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

    fn test_rdma_cfg() -> StageRdmaConfig {
        StageRdmaConfig {
            mode: StageRdmaMode::On,
            devs: Vec::new(),
            min_bytes: DEFAULT_RDMA_MIN_BYTES,
            traffic_class: None,
        }
    }

    #[test]
    fn subnet_pairing_prefers_exact_ipv4_slash24_and_rejects_unrelated_or_global() {
        let g0 = MockStageRdmaFabric::make_ipv4_gid(10, 210, 0, 119);
        let g1 = MockStageRdmaFabric::make_ipv4_gid(10, 210, 1, 119);
        let r0 = MockStageRdmaFabric::make_ipv4_gid(10, 210, 0, 120);
        let r1 = MockStageRdmaFabric::make_ipv4_gid(10, 210, 1, 120);
        let unrelated = MockStageRdmaFabric::make_ipv4_gid(192, 168, 99, 5);
        let global_v6: [u8; 16] = "2001:db8::1".parse::<Ipv6Addr>().unwrap().octets();
        let ula_v6_a: [u8; 16] = "fd00:210::1".parse::<Ipv6Addr>().unwrap().octets();
        let ula_v6_b: [u8; 16] = "fd00:210::2".parse::<Ipv6Addr>().unwrap().octets();

        assert_eq!(subnet_match_score(&g0, &r0), 3);
        assert_eq!(subnet_match_score(&g1, &r1), 3);
        assert_eq!(
            subnet_match_score(&g0, &r1),
            0,
            "disjoint /24 networks in same /16 must not pair by default (R06)"
        );
        assert_eq!(subnet_match_score(&g0, &unrelated), 0);
        assert!(!is_valid_roce_gid(&global_v6));
        assert_eq!(subnet_match_score(&global_v6, &global_v6), 0);
        assert!(is_valid_roce_gid(&ula_v6_a));
        assert_eq!(subnet_match_score(&ula_v6_a, &ula_v6_b), 2);
        assert_eq!(subnet_match_score(&g0, &ula_v6_a), 0);
    }

    #[test]
    fn rdma_discovery_rejects_global_ipv6_and_unrelated_subnets() {
        let stage_ips = ["10.210.0.119".parse::<IpAddr>().unwrap()];
        let hcas = vec![
            DiscoveredHca {
                dev_name: "mlx5_global".into(),
                numa_node: Some(0),
                port_num: 1,
                gid_index: 3,
                gid: "2001:db8::1".parse::<Ipv6Addr>().unwrap().octets(),
                lid: 0,
                mtu: 5,
                max_msg_sz: 1 << 30,
            },
            DiscoveredHca {
                dev_name: "mlx5_unrelated".into(),
                numa_node: Some(0),
                port_num: 1,
                gid_index: 3,
                gid: MockStageRdmaFabric::make_ipv4_gid(172, 16, 42, 9),
                lid: 0,
                mtu: 5,
                max_msg_sz: 1 << 30,
            },
            DiscoveredHca {
                dev_name: "mlx5_stage".into(),
                numa_node: Some(1),
                port_num: 1,
                gid_index: 3,
                gid: MockStageRdmaFabric::make_ipv4_gid(10, 210, 0, 120),
                lid: 0,
                mtu: 5,
                max_msg_sz: 1 << 30,
            },
        ];
        let filtered = filter_hcas_for_stage(hcas.clone(), &stage_ips);
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].dev_name, "mlx5_stage");

        // R15: Multi-GID HCA with unrelated private GID at index 3 and stage GID at index 5 picks
        // index 5 AFTER stage subnet filtering, and >MAX_STAGE_RAILS unrelated HCAs do not starve
        // alphabetically later matching HCAs.
        let multi_fabric = Arc::new(MockStageRdmaFabric::with_multi_gid_hcas(vec![
            (
                DiscoveredHca {
                    dev_name: "mlx5_00_unrelated".into(),
                    numa_node: Some(0),
                    port_num: 1,
                    gid_index: 3,
                    gid: [0; 16],
                    lid: 0,
                    mtu: 5,
                    max_msg_sz: 1 << 30,
                },
                vec![(3, MockStageRdmaFabric::make_ipv4_gid(172, 16, 1, 5))],
            ),
            (
                DiscoveredHca {
                    dev_name: "mlx5_01_unrelated".into(),
                    numa_node: Some(0),
                    port_num: 1,
                    gid_index: 3,
                    gid: [0; 16],
                    lid: 0,
                    mtu: 5,
                    max_msg_sz: 1 << 30,
                },
                vec![(3, MockStageRdmaFabric::make_ipv4_gid(172, 16, 2, 5))],
            ),
            (
                DiscoveredHca {
                    dev_name: "mlx5_02_unrelated".into(),
                    numa_node: Some(0),
                    port_num: 1,
                    gid_index: 3,
                    gid: [0; 16],
                    lid: 0,
                    mtu: 5,
                    max_msg_sz: 1 << 30,
                },
                vec![(3, MockStageRdmaFabric::make_ipv4_gid(172, 16, 3, 5))],
            ),
            (
                DiscoveredHca {
                    dev_name: "mlx5_03_unrelated".into(),
                    numa_node: Some(0),
                    port_num: 1,
                    gid_index: 3,
                    gid: [0; 16],
                    lid: 0,
                    mtu: 5,
                    max_msg_sz: 1 << 30,
                },
                vec![(3, MockStageRdmaFabric::make_ipv4_gid(172, 16, 4, 5))],
            ),
            (
                DiscoveredHca {
                    dev_name: "mlx5_99_multi".into(),
                    numa_node: Some(1),
                    port_num: 1,
                    gid_index: 0,
                    gid: [0; 16],
                    lid: 0,
                    mtu: 5,
                    max_msg_sz: 1 << 30,
                },
                vec![
                    (3, MockStageRdmaFabric::make_ipv4_gid(172, 16, 42, 9)),
                    (5, MockStageRdmaFabric::make_ipv4_gid(10, 210, 0, 120)),
                ],
            ),
        ]));
        let discovered = multi_fabric.discover_rails(&[], &stage_ips).unwrap();
        assert_eq!(discovered.len(), 1);
        assert_eq!(discovered[0].dev_name, "mlx5_99_multi");
        assert_eq!(discovered[0].gid_index, 5);
        assert_eq!(
            gid_to_ip(&discovered[0].gid),
            "10.210.0.120".parse::<IpAddr>().unwrap()
        );

        // R06: Disjoint /24 networks in the same /16 (10.210.0.0/24 vs 10.210.1.0/24) are rejected
        // under default /24 policy AND when an explicit /24 local interface mask exists, while an
        // explicit /23 OS interface mask permits cross-.0/.1 pairing on that interface.
        let g0 = MockStageRdmaFabric::make_ipv4_gid(10, 210, 0, 119);
        let r1 = MockStageRdmaFabric::make_ipv4_gid(10, 210, 1, 120);
        let empty_scope = StageSubnetScope::from_stage_ips_with_ifaces(&[], &[]);
        assert_eq!(
            peer_gid_match_score_with_ifaces(&g0, &r1, &empty_scope, &[]),
            0
        );
        let ifaces_24 = vec![(
            "eth0".to_string(),
            "10.210.0.119".parse().unwrap(),
            Some("255.255.255.0".parse().unwrap()),
        )];
        let scope_24 = StageSubnetScope::from_stage_ips_with_ifaces(&stage_ips, &ifaces_24);
        assert_eq!(
            peer_gid_match_score_with_ifaces(&g0, &r1, &scope_24, &ifaces_24),
            0
        );
        let ifaces_23 = vec![(
            "eth0".to_string(),
            "10.210.0.119".parse().unwrap(),
            Some("255.255.254.0".parse().unwrap()),
        )];
        let scope_23 = StageSubnetScope::from_stage_ips_with_ifaces(&stage_ips, &ifaces_23);
        assert_eq!(
            peer_gid_match_score_with_ifaces(&g0, &r1, &scope_23, &ifaces_23),
            1
        );

        // Opposite HCA device restrictions on disjoint /24 networks (`mlx5_0` on B vs `mlx5_1` on A)
        // must fail pairing and fall back to TCP cleanly, AND PendingRdmaRx::finalize rejects a
        // cross-/24 reply GID.
        let (f_up_disjoint, f_dn_disjoint) = MockStageRdmaFabric::dual_rail_rocev2_pair();
        let mut rx_bufs = [
            Arc::new(BoundaryBuffer::new(None)),
            Arc::new(BoundaryBuffer::new(None)),
            Arc::new(BoundaryBuffer::new(None)),
        ];
        let cfg_b = StageRdmaConfig {
            mode: StageRdmaMode::On,
            devs: vec!["mlx5_0".into()],
            min_bytes: DEFAULT_RDMA_MIN_BYTES,
            traffic_class: None,
        };
        let cfg_a = StageRdmaConfig {
            mode: StageRdmaMode::On,
            devs: vec!["mlx5_1".into()],
            min_bytes: DEFAULT_RDMA_MIN_BYTES,
            traffic_class: None,
        };
        let (offer_d, pending_d, _) = PendingRdmaRx::prepare(
            f_dn_disjoint.clone(),
            &mut rx_bufs,
            256 * 1024,
            None,
            &cfg_b,
            &[],
            &[0x11u8; 32],
            &[0x22u8; 32],
        )
        .unwrap();
        let (reply_d, tx_d, _) = StageRdmaTx::setup_from_offer(
            f_up_disjoint.clone(),
            &offer_d,
            256 * 1024,
            None,
            &cfg_a,
            &[],
            &[0x11u8; 32],
            &[0x22u8; 32],
            &[0x33u8; 32],
        )
        .unwrap();
        assert!(tx_d.is_none());
        assert!(
            pending_d
                .unwrap()
                .finalize(&reply_d, &[0x33u8; 32])
                .unwrap()
                .is_none()
        );
        assert_eq!(f_dn_disjoint.active_handles(), (0, 0, 0));

        // Direct tampered cross-/24 reply GID in finalize must be rejected.
        let (f_up2, f_dn2) = MockStageRdmaFabric::dual_rail_rocev2_pair();
        let (offer_2, pending_2, _) = PendingRdmaRx::prepare(
            f_dn2,
            &mut rx_bufs,
            256 * 1024,
            None,
            &cfg_b,
            &[],
            &[0x11u8; 32],
            &[0x22u8; 32],
        )
        .unwrap();
        let cross_reply = encode_rdma_reply_enabled(
            &[0x11u8; 32],
            &[0x22u8; 32],
            &[0x33u8; 32],
            &offer_2,
            DEFAULT_RDMA_MIN_BYTES,
            &[PairedRailReply {
                downstream_rail_index: 0,
                gid: r1,
                lid: 0,
                mtu: 5,
                qp_num: 1001,
            }],
        );
        drop(f_up2);
        let err = pending_2
            .unwrap()
            .finalize(&cross_reply, &[0x33u8; 32])
            .err()
            .expect("cross-/24 reply GID must fail finalize");
        assert!(err.to_string().contains("does not match offered local subnet"));

        // Verify PendingRdmaRx::prepare ignores global IPv6 and unrelated subnets when none match.
        let non_matching_only = vec![hcas[0].clone(), hcas[1].clone()];
        let bad_fabric = Arc::new(MockStageRdmaFabric::with_custom_hcas(non_matching_only));
        let (offer, pending, _) = PendingRdmaRx::prepare(
            bad_fabric,
            &mut rx_bufs,
            256 * 1024,
            None,
            &test_rdma_cfg(),
            &stage_ips,
            &[0x11u8; 32],
            &[0x22u8; 32],
        )
        .unwrap();
        assert!(offer.is_empty());
        assert!(pending.is_none());
    }

    #[test]
    fn rdma_cq_error_imm_and_tx_wc_validation_fail_closed() {
        let fabric = Arc::new(MockStageRdmaFabric::dual_rail_rocev2());
        let cap = 256 * 1024;
        let cfg = test_rdma_cfg();
        let key = [0x44u8; 32];
        let c_chal = [0x55u8; 32];
        let s_chal = [0x66u8; 32];
        let mut rx_bufs = [
            Arc::new(BoundaryBuffer::new(None)),
            Arc::new(BoundaryBuffer::new(None)),
            Arc::new(BoundaryBuffer::new(None)),
        ];
        let (offer, pending, _) = PendingRdmaRx::prepare(
            fabric.clone(),
            &mut rx_bufs,
            cap,
            None,
            &cfg,
            &[],
            &key,
            &c_chal,
        )
        .unwrap();
        let (reply, tx_opt, _) = StageRdmaTx::setup_from_offer(
            fabric.clone(),
            &offer,
            cap,
            None,
            &cfg,
            &[],
            &key,
            &c_chal,
            &s_chal,
        )
        .unwrap();
        let mut tx = tx_opt.unwrap();
        let mut rx = pending.unwrap().finalize(&reply, &s_chal).unwrap().unwrap();
        assert_eq!(tx.rail_count(), 2);
        assert_eq!(rx.rail_count(), 2);

        // 1. Stale/wrong immediate detected locally on RX without trusting peer-supplied imm (HFI-10).
        let payload = vec![0x5a; cap];
        let (_ns, _imm) = tx.send_boundary_slot(10, 1, &payload).unwrap();
        let buf = Arc::get_mut(&mut rx_bufs[1]).unwrap();
        let err = rx.wait_boundary_slot(9, 1, cap, buf).unwrap_err();
        assert!(err.to_string().contains("immediate sequence mismatch"));

        // 2. Wrong TX completion opcode fails closed (HFI-10).
        fabric.set_send_wc_override(Some(0), None);
        let err = tx.send_boundary_slot(11, 0, &payload).unwrap_err();
        assert!(err.to_string().contains("unexpected RDMA send completion opcode"));
        fabric.set_send_wc_override(None, Some(999_999));
        let err = tx.send_boundary_slot(12, 0, &payload).unwrap_err();
        assert!(err.to_string().contains("wr_id mismatch"));
        fabric.set_send_wc_override(None, None);

        // 3. Active send CQ error fails closed cleanly.
        fabric.inject_send_err.store(true, Ordering::Relaxed);
        let err = tx.send_boundary_slot(13, 0, &payload).unwrap_err();
        assert!(err.to_string().contains("RDMA send failed"));
    }

    #[test]
    fn rdma_offer_reply_authentication_and_wire_checks_reject_tampering_and_overflow() {
        let key = [0x12u8; 32];
        let other = [0x34u8; 32];
        let c_chal = [0x56u8; 32];
        let s_chal = [0x78u8; 32];
        let cfg = test_rdma_cfg();
        let fabric = Arc::new(MockStageRdmaFabric::dual_rail_rocev2());
        let cap = 256 * 1024;
        let mut rx_bufs = [
            Arc::new(BoundaryBuffer::new(None)),
            Arc::new(BoundaryBuffer::new(None)),
            Arc::new(BoundaryBuffer::new(None)),
        ];
        let (offer, _pending, _) = PendingRdmaRx::prepare(
            fabric.clone(),
            &mut rx_bufs,
            cap,
            None,
            &cfg,
            &[],
            &key,
            &c_chal,
        )
        .unwrap();

        // Wrong key rejects offer before pairing or slab allocation.
        assert!(decode_rdma_offer(&other, &c_chal, &offer).is_err());

        // Wire LID overflow (`> u16::MAX`) and checked remote_addr + cap overflow fail before QP ops.
        let overflow_offer = encode_rdma_offer(
            &key,
            &c_chal,
            DEFAULT_RDMA_MIN_BYTES,
            &[RailOffer {
                dev_name: "mlx5_0".into(),
                gid: MockStageRdmaFabric::make_ipv4_gid(10, 210, 0, 120),
                lid: 0,
                mtu: 5,
                max_msg_sz: 1 << 30,
                qp_num: 10,
                slots: [
                    SlotMrSpec {
                        remote_addr: u64::MAX - 1024,
                        rkey: 1,
                        cap: 4096,
                    },
                    SlotMrSpec {
                        remote_addr: 0x1000,
                        rkey: 2,
                        cap: 4096,
                    },
                    SlotMrSpec {
                        remote_addr: 0x2000,
                        rkey: 3,
                        cap: 4096,
                    },
                ],
            }],
        );
        assert!(decode_rdma_offer(&key, &c_chal, &overflow_offer).is_err());

        // Construct an offer with u32 LID exceeding u16::MAX manually and sign it.
        let mut bad_lid_payload = Vec::new();
        bad_lid_payload.push(1u8);
        write_u64(&mut bad_lid_payload, DEFAULT_RDMA_MIN_BYTES as u64);
        bad_lid_payload.push(1u8);
        write_fixed_str(&mut bad_lid_payload, "mlx5_0");
        bad_lid_payload.extend_from_slice(&MockStageRdmaFabric::make_ipv4_gid(10, 210, 0, 120));
        write_u32(&mut bad_lid_payload, u32::from(u16::MAX) + 1);
        write_u32(&mut bad_lid_payload, 5);
        write_u32(&mut bad_lid_payload, 1 << 20);
        write_u32(&mut bad_lid_payload, 42);
        for s in 0..3u64 {
            write_u64(&mut bad_lid_payload, 0x1_0000 + s * 0x1_0000);
            write_u32(&mut bad_lid_payload, (s + 1) as u32);
            write_u64(&mut bad_lid_payload, 4096);
        }
        let mac = hmac_blake2b_256_bytes(&key, b"flare-stage-rdma-offer-v1", &[&c_chal, &bad_lid_payload]);
        bad_lid_payload.extend_from_slice(&mac);
        assert!(decode_rdma_offer(&key, &c_chal, &bad_lid_payload).is_err());

        // Reply bound to offer rejects mismatched server_challenge / wrong offer.
        let (reply, _tx, _) = StageRdmaTx::setup_from_offer(
            fabric,
            &offer,
            cap,
            None,
            &cfg,
            &[],
            &key,
            &c_chal,
            &s_chal,
        )
        .unwrap();
        assert!(decode_rdma_reply(&key, &c_chal, &[0x99u8; 32], &offer, &reply).is_err());
        assert!(decode_rdma_reply(&key, &c_chal, &s_chal, b"other-offer", &reply).is_err());
    }

    #[test]
    fn rdma_preflight_rejects_oversized_or_wrapping_descriptors_with_zero_writes() {
        let fabric = Arc::new(MockStageRdmaFabric::dual_rail_rocev2());
        let cap = 1024 * 1024;
        let cfg = test_rdma_cfg();
        let key = [0x21u8; 32];
        let c_chal = [0x22u8; 32];
        let s_chal = [0x23u8; 32];
        let mut rx_bufs = [
            Arc::new(BoundaryBuffer::new(None)),
            Arc::new(BoundaryBuffer::new(None)),
            Arc::new(BoundaryBuffer::new(None)),
        ];
        let (offer, pending, _) = PendingRdmaRx::prepare(
            fabric.clone(),
            &mut rx_bufs,
            cap,
            None,
            &cfg,
            &[],
            &key,
            &c_chal,
        )
        .unwrap();
        let (reply, tx_opt, _) = StageRdmaTx::setup_from_offer(
            fabric.clone(),
            &offer,
            cap,
            None,
            &cfg,
            &[],
            &key,
            &c_chal,
            &s_chal,
        )
        .unwrap();
        let mut tx = tx_opt.unwrap();
        let _rx = pending.unwrap().finalize(&reply, &s_chal).unwrap().unwrap();

        // Force rail 1's remote slot 0 to reject range check AFTER rail 0 passes: preflight MUST
        // reject BEFORE rail 0 posts any WR (zero RDMA writes).
        tx.rails[1].remote_slots[0].cap = 16 * 1024;
        let payload = vec![0x77u8; cap];
        let err = tx.send_boundary_slot(1, 0, &payload).unwrap_err();
        assert!(err.to_string().contains("exceeds remote RDMA slot capacity"));
        assert_eq!(fabric.rdma_write_imm_count(), 0);

        // With 1 MiB split across 2 rails (512 KiB each) and 4096-byte chunking, rail 1 needs
        // 128 chunks (> MAX_RDMA_SEND_WR = 64) after rail 0 passes -> must reject with zero writes.
        tx.rails[1].remote_slots[0].cap = cap;
        tx.rails[1].max_chunk_bytes = 4096;
        let err = tx.send_boundary_slot(2, 0, &payload).unwrap_err();
        assert!(err.to_string().contains("MAX_RDMA_SEND_WR"));
        assert_eq!(fabric.rdma_write_imm_count(), 0);

        // R14: Oversized payload exceeding pre-allocated TX slab capacity MUST fail BEFORE copying
        // or growing/replacing the registered TX BoundaryBuffer mapping.
        let tx_ptr_before = tx.tx_buf.as_ref().unwrap().as_ptr();
        let tx_cap_before = tx.tx_buf.as_ref().unwrap().capacity();
        let tx_gen_before = tx.tx_buf.as_ref().unwrap().generation();
        let oversized = vec![0xabu8; tx_cap_before + 4096];
        let err = tx.send_boundary_slot(3, 0, &oversized).unwrap_err();
        assert!(err.to_string().contains("exceeds pre-registered RDMA TX capacity"));
        let tx_buf_after = tx.tx_buf.as_ref().unwrap();
        assert_eq!(tx_buf_after.as_ptr(), tx_ptr_before);
        assert_eq!(tx_buf_after.capacity(), tx_cap_before);
        assert_eq!(tx_buf_after.generation(), tx_gen_before);
        assert_eq!(fabric.rdma_write_imm_count(), 0);
    }

    #[test]
    fn rdma_local_finalize_failure_releases_handles_and_falls_back_to_tcp() {
        let (fabric_up, fabric_down) = MockStageRdmaFabric::dual_rail_rocev2_pair();
        let cap = 256 * 1024;
        let cfg = test_rdma_cfg();
        let key = [0x31u8; 32];
        let c_chal = [0x32u8; 32];
        let s_chal = [0x33u8; 32];
        let mut rx_bufs = [
            Arc::new(BoundaryBuffer::new(None)),
            Arc::new(BoundaryBuffer::new(None)),
            Arc::new(BoundaryBuffer::new(None)),
        ];
        let (offer, pending, _) = PendingRdmaRx::prepare(
            fabric_down.clone(),
            &mut rx_bufs,
            cap,
            None,
            &cfg,
            &[],
            &key,
            &c_chal,
        )
        .unwrap();
        let (reply, tx_opt, _) = StageRdmaTx::setup_from_offer(
            fabric_up.clone(),
            &offer,
            cap,
            None,
            &cfg,
            &[],
            &key,
            &c_chal,
            &s_chal,
        )
        .unwrap();
        assert_eq!(fabric_up.connect_calls(), 2);

        // Fail local connect_qp specifically on SECOND rail ("mlx5_1") during downstream finalize (R10):
        // rail 0 must have connected and posted INITIAL_RECV_WR_DEPTH recvs before rail 1 fails.
        fabric_down.fail_connect_qp_on_dev("mlx5_1");
        let rx_opt = pending.unwrap().finalize(&reply, &s_chal).unwrap();
        assert!(rx_opt.is_none(), "local connect_qp failure must fall back cleanly");
        assert_eq!(fabric_down.connect_calls(), 2);
        assert_eq!(fabric_down.recv_posts_on_qp_index(0), INITIAL_RECV_WR_DEPTH);
        assert_eq!(fabric_down.active_handles(), (0, 0, 0));
        assert_eq!(fabric_down.active_hcas(), 0);
        drop(tx_opt);
        assert_eq!(fabric_up.active_handles(), (0, 0, 0));

        // Fail post_recv_empty specifically on SECOND rail ("mlx5_1") after rail 0 posted all recvs.
        let (fabric2_up, fabric2_down) = MockStageRdmaFabric::dual_rail_rocev2_pair();
        let (offer2, pending2, _) = PendingRdmaRx::prepare(
            fabric2_down.clone(),
            &mut rx_bufs,
            cap,
            None,
            &cfg,
            &[],
            &key,
            &c_chal,
        )
        .unwrap();
        let (reply2, tx2, _) = StageRdmaTx::setup_from_offer(
            fabric2_up,
            &offer2,
            cap,
            None,
            &cfg,
            &[],
            &key,
            &c_chal,
            &s_chal,
        )
        .unwrap();
        drop(tx2);
        fabric2_down.fail_post_recv_on_dev("mlx5_1");
        let rx_opt2 = pending2.unwrap().finalize(&reply2, &s_chal).unwrap();
        assert!(rx_opt2.is_none(), "local post_recv failure must fall back cleanly");
        assert_eq!(fabric2_down.recv_posts_on_qp_index(0), INITIAL_RECV_WR_DEPTH);
        assert_eq!(fabric2_down.active_handles(), (0, 0, 0));
        assert_eq!(fabric2_down.active_hcas(), 0);
    }

    #[test]
    fn rdma_subset_unused_rail_and_partial_verbs_init_rollback_keep_unified_cleanup() {
        let cap = 256 * 1024;
        let key = [0x61u8; 32];
        let c_chal = [0x62u8; 32];
        let s_chal = [0x63u8; 32];

        // 1. R01: Subset selection where A picks only rail 0 ("mlx5_0") and B drops unused "mlx5_1".
        //    If destroying unused "mlx5_1" fails, active "mlx5_0" MUST ALSO be torn down and slabs
        //    retained rather than leaked/unmapped.
        let (f_up, f_down) = MockStageRdmaFabric::dual_rail_rocev2_pair();
        let mut rx_bufs = [
            Arc::new(BoundaryBuffer::new(None)),
            Arc::new(BoundaryBuffer::new(None)),
            Arc::new(BoundaryBuffer::new(None)),
        ];
        let cfg_b = test_rdma_cfg();
        let cfg_a_single = StageRdmaConfig {
            mode: StageRdmaMode::On,
            devs: vec!["mlx5_0".into()],
            min_bytes: DEFAULT_RDMA_MIN_BYTES,
            traffic_class: None,
        };
        let (offer, pending, _) = PendingRdmaRx::prepare(
            f_down.clone(),
            &mut rx_bufs,
            cap,
            None,
            &cfg_b,
            &[],
            &key,
            &c_chal,
        )
        .unwrap();
        let (reply, tx_opt, _) = StageRdmaTx::setup_from_offer(
            f_up,
            &offer,
            cap,
            None,
            &cfg_a_single,
            &[],
            &key,
            &c_chal,
            &s_chal,
        )
        .unwrap();
        drop(tx_opt);
        let slab0_weak = Arc::downgrade(rx_bufs[0].slab().unwrap());
        drop(rx_bufs);
        f_down.fail_destroy_qp_on_dev("mlx5_1");
        let err = pending
            .unwrap()
            .finalize(&reply, &s_chal)
            .err()
            .expect("unused rail destroy_qp failure must error");
        assert!(err.to_string().contains("mlx5_1"));
        assert!(
            slab0_weak.upgrade().is_some(),
            "unused-rail unconfirmed destroy must retain slabs"
        );
        // Active rail mlx5_0 (1 QP, 3 MRs, 2 CQs, 1 HCA) MUST have been cleaned up; only unconfirmed
        // mlx5_1 remains.
        assert_eq!(f_down.active_handles(), (1, 3, 2));
        assert_eq!(f_down.active_hcas(), 1);

        // 2. R05 / R01: Second-rail verbs init failure (`init_qp` on rail 1):
        //    (a) Clean rollback frees both rails & speculative slabs and falls back to TCP.
        let mut rx_bufs2 = [
            Arc::new(BoundaryBuffer::new(None)),
            Arc::new(BoundaryBuffer::new(None)),
            Arc::new(BoundaryBuffer::new(None)),
        ];
        let f_rx_clean = Arc::new(MockStageRdmaFabric::dual_rail_rocev2());
        f_rx_clean.fail_init_qp_after(1);
        let (off_c, pend_c, _) = PendingRdmaRx::prepare(
            f_rx_clean.clone(),
            &mut rx_bufs2,
            cap,
            None,
            &cfg_b,
            &[],
            &key,
            &c_chal,
        )
        .unwrap();
        assert!(off_c.is_empty() && pend_c.is_none());
        assert_eq!(f_rx_clean.active_handles(), (0, 0, 0));
        assert_eq!(f_rx_clean.active_hcas(), 0);
        assert!(rx_bufs2.iter().all(|b| b.capacity() == 0));

        //    (b) `init_qp` fails on rail 1 AND `destroy_qp` ALSO fails during rail 1 rollback:
        //        prior rail 0 MUST STILL be cleaned up (not bypassed!) and error propagates.
        let f_rx_fail_rb = Arc::new(MockStageRdmaFabric::dual_rail_rocev2());
        f_rx_fail_rb.fail_init_qp_after(1);
        f_rx_fail_rb.fail_destroy_qp_on_call(0);
        let err = PendingRdmaRx::prepare(
            f_rx_fail_rb.clone(),
            &mut rx_bufs2,
            cap,
            None,
            &cfg_b,
            &[],
            &key,
            &c_chal,
        )
        .err()
        .expect("unconfirmed init rollback must error");
        assert!(err.to_string().contains("ibv_destroy_qp failure"));
        // Rail 0's QP/MRs/CQs/HCA were destroyed; only rail 1's unconfirmed QP + 2 CQs + 1 HCA remain.
        assert_eq!(f_rx_fail_rb.active_handles(), (1, 0, 2));
        assert_eq!(f_rx_fail_rb.active_hcas(), 1);

        //    (c) Same on upstream StageRdmaTx when rail 1 `init_qp` fails and `destroy_cq` fails on rollback.
        let (f_tx_up, f_tx_dn) = MockStageRdmaFabric::dual_rail_rocev2_pair();
        let mut rx_bufs3 = [
            Arc::new(BoundaryBuffer::new(None)),
            Arc::new(BoundaryBuffer::new(None)),
            Arc::new(BoundaryBuffer::new(None)),
        ];
        let (offer3, pend3, _) = PendingRdmaRx::prepare(
            f_tx_dn,
            &mut rx_bufs3,
            cap,
            None,
            &cfg_b,
            &[],
            &key,
            &c_chal,
        )
        .unwrap();
        f_tx_up.fail_init_qp_after(1);
        f_tx_up.fail_destroy_cq_after(0);
        let mut teardown_failed = false;
        let err = StageRdmaTx::setup_from_offer_checked(
            f_tx_up.clone(),
            &offer3,
            cap,
            None,
            &cfg_b,
            &[],
            &key,
            &c_chal,
            &s_chal,
            None,
            &mut teardown_failed,
        )
        .err()
        .expect("TX partial init CQ destroy failure must propagate");
        assert!(err.to_string().contains("ibv_destroy_cq failure"));
        assert!(teardown_failed);
        drop(pend3);
    }

    #[test]
    fn rdma_skips_below_threshold_and_respects_memory_budget() {
        let fabric = Arc::new(MockStageRdmaFabric::dual_rail_rocev2());
        let cfg = test_rdma_cfg();
        let key = [0x51u8; 32];
        let c_chal = [0x52u8; 32];
        let mut rx_bufs = [
            Arc::new(BoundaryBuffer::new(None)),
            Arc::new(BoundaryBuffer::new(None)),
            Arc::new(BoundaryBuffer::new(None)),
        ];
        let small_cap = DEFAULT_RDMA_MIN_BYTES - 4096;
        let (offer, pending, _) = PendingRdmaRx::prepare(
            fabric.clone(),
            &mut rx_bufs,
            small_cap,
            None,
            &cfg,
            &[],
            &key,
            &c_chal,
        )
        .unwrap();
        assert!(offer.is_empty());
        assert!(pending.is_none());
        assert_eq!(fabric.mr_registrations(), 0);
        assert!(rx_bufs.iter().all(|b| b.capacity() == 0));

        // Host memory budget guard rejects slabs exceeding MemAvailable headroom.
        let low_mem = "MemAvailable:    16384 kB\n";
        assert!(!host_ram_allows_rdma_slabs_with_meminfo(
            16 * 1024 * 1024,
            3,
            Some(low_mem),
            64 * 1024 * 1024,
        ));
        let high_mem = "MemAvailable:    1048576 kB\n";
        assert!(host_ram_allows_rdma_slabs_with_meminfo(
            16 * 1024 * 1024,
            3,
            Some(high_mem),
            2 * 1024 * 1024 * 1024,
        ));
    }

    #[test]
    fn rdma_teardown_retains_slabs_and_handles_when_verbs_destroy_fails() {
        let fabric = Arc::new(MockStageRdmaFabric::dual_rail_rocev2());
        let cap = 256 * 1024;
        let cfg = test_rdma_cfg();
        let key = [0x71u8; 32];
        let c_chal = [0x72u8; 32];
        let s_chal = [0x73u8; 32];
        let mut rx_bufs = [
            Arc::new(BoundaryBuffer::new(None)),
            Arc::new(BoundaryBuffer::new(None)),
            Arc::new(BoundaryBuffer::new(None)),
        ];
        let (offer, pending, _) = PendingRdmaRx::prepare(
            fabric.clone(),
            &mut rx_bufs,
            cap,
            None,
            &cfg,
            &[],
            &key,
            &c_chal,
        )
        .unwrap();
        let (reply, tx_opt, _) = StageRdmaTx::setup_from_offer(
            fabric.clone(),
            &offer,
            cap,
            None,
            &cfg,
            &[],
            &key,
            &c_chal,
            &s_chal,
        )
        .unwrap();
        drop(tx_opt);

        let mut rx = pending.unwrap().finalize(&reply, &s_chal).unwrap().unwrap();
        // Grab a Weak ref to slot 0's MappedSlab, then drop `rx_bufs` (simulating StageClient drop
        // while PeerStore/StageChannel survives).
        let slab0_weak = Arc::downgrade(rx_bufs[0].slab().unwrap());
        drop(rx_bufs);
        assert!(slab0_weak.upgrade().is_some(), "StageRdmaRx must retain MappedSlab");

        // Failing `destroy_qp` prevents dereg_mr and keeps MappedSlab alive through drain_teardown.
        fabric.set_fail_destroy_qp(true);
        let err = rx.drain_teardown().expect_err("destroy_qp failure must surface");
        assert!(err.to_string().contains("ibv_destroy_qp failure"));
        assert!(
            slab0_weak.upgrade().is_some(),
            "unconfirmed QP teardown must keep MappedSlab mapped"
        );
        let (qps, mrs, cqs) = fabric.active_handles();
        assert!(qps > 0 && mrs > 0 && cqs > 0);
    }

    #[test]
    fn rdma_tx_external_slab_sends_nonzero_offset_in_place() {
        let (f_up, f_dn) = MockStageRdmaFabric::dual_rail_rocev2_pair();
        let cap = 256 * 1024;
        let offset = 4096usize;
        let cfg = test_rdma_cfg();
        let key = [0x41u8; 32];
        let c_chal = [0x42u8; 32];
        let s_chal = [0x43u8; 32];
        let mut rx_bufs = [
            Arc::new(BoundaryBuffer::new(None)),
            Arc::new(BoundaryBuffer::new(None)),
            Arc::new(BoundaryBuffer::new(None)),
        ];
        let (offer, pending, _) = PendingRdmaRx::prepare(
            f_dn,
            &mut rx_bufs,
            cap,
            None,
            &cfg,
            &[],
            &key,
            &c_chal,
        )
        .unwrap();

        let mut ext_buf = BoundaryBuffer::new(None);
        ext_buf.ensure_capacity(offset + cap).unwrap();
        let ext_slab = Arc::clone(ext_buf.slab().unwrap());
        let expected: Vec<u8> = (0..cap).map(|i| ((i * 29 + 7) & 0xff) as u8).collect();
        unsafe {
            let ptr = ext_slab.as_ptr() as *mut u8;
            std::ptr::write_bytes(ptr, 0xaa, offset);
            std::ptr::copy_nonoverlapping(expected.as_ptr(), ptr.add(offset), cap);
        }

        let mut teardown_failed = false;
        let (reply, tx_opt, _) = StageRdmaTx::setup_from_offer_checked(
            f_up.clone(),
            &offer,
            cap,
            None,
            &cfg,
            &[],
            &key,
            &c_chal,
            &s_chal,
            Some(Arc::clone(&ext_slab)),
            &mut teardown_failed,
        )
        .unwrap();
        assert!(!teardown_failed);
        let mut tx = tx_opt.expect("external slab RDMA TX must initialize");
        assert!(tx.matches_external_slab(ext_slab.as_ptr() as usize));
        let mut rx = pending.unwrap().finalize(&reply, &s_chal).unwrap().unwrap();

        // Ownership contract: internal-only send must reject External mode.
        assert!(tx.send_boundary_slot(1, 0, &expected).is_err());

        tx.send_boundary_slot_inplace(1, 0, offset, cap).unwrap();
        let [mut rx0, _rx1, _rx2] = rx_bufs;
        let target = Arc::get_mut(&mut rx0).expect("unique rx_buf[0]");
        rx.wait_boundary_slot(1, 0, cap, target).unwrap();
        assert_eq!(target.as_slice(), expected.as_slice());

        drop(tx);
        drop(rx);
        assert_eq!(f_up.active_handles(), (0, 0, 0));
    }

    #[test]
    fn rdma_tx_external_reg_mr_failure_falls_back_to_internal_slab() {
        let (f_up, f_dn) = MockStageRdmaFabric::dual_rail_rocev2_pair();
        let cap = 256 * 1024;
        let cfg = test_rdma_cfg();
        let key = [0x61u8; 32];
        let c_chal = [0x62u8; 32];
        let s_chal = [0x63u8; 32];
        let mut rx_bufs = [
            Arc::new(BoundaryBuffer::new(None)),
            Arc::new(BoundaryBuffer::new(None)),
            Arc::new(BoundaryBuffer::new(None)),
        ];
        let (offer, pending, _) = PendingRdmaRx::prepare(
            f_dn,
            &mut rx_bufs,
            cap,
            None,
            &cfg,
            &[],
            &key,
            &c_chal,
        )
        .unwrap();

        let mut ext_buf = BoundaryBuffer::new(None);
        ext_buf.ensure_capacity(cap).unwrap();
        let ext_slab = Arc::clone(ext_buf.slab().unwrap());
        f_up.fail_reg_mr_for_addr(ext_slab.as_ptr() as u64);

        let mut teardown_failed = false;
        let (reply, tx_opt, _) = StageRdmaTx::setup_from_offer_checked(
            f_up.clone(),
            &offer,
            cap,
            None,
            &cfg,
            &[],
            &key,
            &c_chal,
            &s_chal,
            Some(Arc::clone(&ext_slab)),
            &mut teardown_failed,
        )
        .unwrap();
        assert!(!teardown_failed);
        let mut tx = tx_opt.expect("fallback to internal BoundaryBuffer must keep RDMA enabled");
        assert!(!tx.matches_external_slab(ext_slab.as_ptr() as usize));
        let mut rx = pending.unwrap().finalize(&reply, &s_chal).unwrap().unwrap();

        let expected: Vec<u8> = (0..cap).map(|i| ((i * 17 + 3) & 0xff) as u8).collect();
        tx.send_boundary_slot(1, 0, &expected).unwrap();
        let [mut rx0, _rx1, _rx2] = rx_bufs;
        let rx_buf0 = Arc::get_mut(&mut rx0).expect("unique rx_buf[0]");
        rx.wait_boundary_slot(1, 0, cap, rx_buf0).unwrap();
        assert_eq!(rx_buf0.as_slice(), expected.as_slice());
    }

    #[test]
    fn rdma_tx_external_slab_unconfirmed_dereg_mr_retains_mapping() {
        let (f_up, f_dn) = MockStageRdmaFabric::dual_rail_rocev2_pair();
        let cap = 256 * 1024;
        let cfg = test_rdma_cfg();
        let key = [0x81u8; 32];
        let c_chal = [0x82u8; 32];
        let s_chal = [0x83u8; 32];
        let mut rx_bufs = [
            Arc::new(BoundaryBuffer::new(None)),
            Arc::new(BoundaryBuffer::new(None)),
            Arc::new(BoundaryBuffer::new(None)),
        ];
        let (offer, pending, _) = PendingRdmaRx::prepare(
            f_dn,
            &mut rx_bufs,
            cap,
            None,
            &cfg,
            &[],
            &key,
            &c_chal,
        )
        .unwrap();

        let mut ext_buf = BoundaryBuffer::new(None);
        ext_buf.ensure_capacity(cap).unwrap();
        let ext_slab = Arc::clone(ext_buf.slab().unwrap());
        drop(ext_buf);
        let unmapped = Arc::new(AtomicBool::new(false));
        ext_slab.set_unmapped_flag(Arc::clone(&unmapped));

        let mut teardown_failed = false;
        let (_reply, tx_opt, _) = StageRdmaTx::setup_from_offer_checked(
            f_up.clone(),
            &offer,
            cap,
            None,
            &cfg,
            &[],
            &key,
            &c_chal,
            &s_chal,
            Some(Arc::clone(&ext_slab)),
            &mut teardown_failed,
        )
        .unwrap();
        assert!(!teardown_failed);
        let mut tx = tx_opt.expect("external slab RDMA TX must initialize");

        f_up.set_inject_dereg_mr_err(true);
        let err = tx.drain_teardown().expect_err("dereg_mr failure must surface");
        assert!(err.to_string().contains("ibv_dereg_mr failure"));
        drop(tx);
        drop(ext_slab);
        assert!(
            !unmapped.load(std::sync::atomic::Ordering::Acquire),
            "unconfirmed external slab MR teardown must retain MappedSlab mapping indefinitely"
        );
        drop(pending);
        drop(rx_bufs);
    }

    #[test]
    fn parse_sysfs_traffic_class_handles_configfs_and_ofed_formats() {
        assert_eq!(parse_sysfs_traffic_class("106\n"), Some(106));
        assert_eq!(parse_sysfs_traffic_class("tclass=106\n"), Some(106));
        assert_eq!(parse_sysfs_traffic_class("0\n"), Some(0));
        assert_eq!(parse_sysfs_traffic_class("-1\n"), None);
        assert_eq!(parse_sysfs_traffic_class("256\n"), None);
        assert_eq!(parse_sysfs_traffic_class("garbage"), None);
    }

    #[test]
    fn explicit_rdma_traffic_class_propagates_to_upstream_and_downstream_qps() {
        let (f_up, f_dn) = MockStageRdmaFabric::dual_rail_rocev2_pair();
        let cap = 256 * 1024;
        let cfg = StageRdmaConfig {
            mode: StageRdmaMode::On,
            devs: Vec::new(),
            min_bytes: DEFAULT_RDMA_MIN_BYTES,
            traffic_class: Some(106),
        };
        let key = [0x91u8; 32];
        let c_chal = [0x92u8; 32];
        let s_chal = [0x93u8; 32];
        let mut rx_bufs = [
            Arc::new(BoundaryBuffer::new(None)),
            Arc::new(BoundaryBuffer::new(None)),
            Arc::new(BoundaryBuffer::new(None)),
        ];
        let (offer, pending, _) = PendingRdmaRx::prepare(
            f_dn.clone(),
            &mut rx_bufs,
            cap,
            None,
            &cfg,
            &[],
            &key,
            &c_chal,
        )
        .unwrap();
        let (reply, tx_opt, _) = StageRdmaTx::setup_from_offer(
            f_up.clone(),
            &offer,
            cap,
            None,
            &cfg,
            &[],
            &key,
            &c_chal,
            &s_chal,
        )
        .unwrap();
        let tx = tx_opt.expect("dual-rail RDMA TX must initialize");
        let rx = pending
            .unwrap()
            .finalize(&reply, &s_chal)
            .unwrap()
            .expect("dual-rail RDMA RX must finalize");
        assert_eq!(f_up.connect_traffic_classes(), vec![106, 106]);
        assert_eq!(f_dn.connect_traffic_classes(), vec![106, 106]);
        drop(tx);
        drop(rx);
        drop(rx_bufs);
    }
}
