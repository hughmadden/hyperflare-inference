/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Lazy `libibverbs.so.1` dynamic loader (`dlopen`/`dlvsym`) and zero-cost
//! `VerbsBackend` trait so the RoCE proxy compiles without linking `libibverbs`
//! and runs deterministic CPU unit tests over a mock RDMA fabric.

use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::mem::MaybeUninit;
use std::ptr::NonNull;
use std::sync::OnceLock;

use super::abi::ROCE_PORT;

pub const IBV_PORT_ACTIVE: u32 = 4;
pub const IBV_QPT_RC: u32 = 2;
pub const IBV_QPS_INIT: u32 = 1;
pub const IBV_QPS_RTR: u32 = 2;
pub const IBV_QPS_RTS: u32 = 3;

pub const IBV_ACCESS_LOCAL_WRITE: c_int = 1;
pub const IBV_ACCESS_REMOTE_WRITE: c_int = 2;

pub const IBV_WR_RDMA_WRITE: u32 = 0;
pub const IBV_SEND_SIGNALED: u32 = 2;
pub const IBV_SEND_INLINE: u32 = 8;
pub const IBV_WC_SUCCESS: u32 = 0;

pub const IBV_QP_STATE: c_int = 1 << 0;
pub const IBV_QP_ACCESS_FLAGS: c_int = 1 << 3;
pub const IBV_QP_PKEY_INDEX: c_int = 1 << 4;
pub const IBV_QP_PORT: c_int = 1 << 5;
pub const IBV_QP_AV: c_int = 1 << 7;
pub const IBV_QP_PATH_MTU: c_int = 1 << 8;
pub const IBV_QP_TIMEOUT: c_int = 1 << 9;
pub const IBV_QP_RETRY_CNT: c_int = 1 << 10;
pub const IBV_QP_RNR_RETRY: c_int = 1 << 11;
pub const IBV_QP_RQ_PSN: c_int = 1 << 12;
pub const IBV_QP_MAX_QP_RD_ATOMIC: c_int = 1 << 13;
pub const IBV_QP_MIN_RNR_TIMER: c_int = 1 << 15;
pub const IBV_QP_SQ_PSN: c_int = 1 << 16;
pub const IBV_QP_MAX_DEST_RD_ATOMIC: c_int = 1 << 17;
pub const IBV_QP_DEST_QPN: c_int = 1 << 20;

#[repr(C)]
pub struct IbvDevice {
    _private: [u8; 0],
}

#[repr(C)]
pub struct IbvPd {
    _private: [u8; 0],
}

#[repr(C)]
pub struct IbvContextOps {
    pub _prefix: [*mut c_void; 11],
    pub poll_cq:
        Option<unsafe extern "C" fn(cq: *mut IbvCq, num_entries: c_int, wc: *mut IbvWc) -> c_int>,
    pub _middle: [*mut c_void; 13],
    pub post_send: Option<
        unsafe extern "C" fn(
            qp: *mut IbvQp,
            wr: *mut IbvSendWr,
            bad_wr: *mut *mut IbvSendWr,
        ) -> c_int,
    >,
    pub _suffix: [*mut c_void; 6],
}

#[repr(C)]
pub struct IbvContext {
    pub device: *mut IbvDevice,
    pub ops: IbvContextOps,
    pub cmd_fd: c_int,
    pub async_fd: c_int,
    pub num_comp_vectors: c_int,
    pub mutex: libc::pthread_mutex_t,
    pub abi_compat: *mut c_void,
}

#[repr(C)]
pub struct IbvMr {
    pub context: *mut IbvContext,
    pub pd: *mut IbvPd,
    pub addr: *mut c_void,
    pub length: usize,
    pub handle: u32,
    pub lkey: u32,
    pub rkey: u32,
}

#[repr(C)]
pub struct IbvCq {
    pub context: *mut IbvContext,
    pub channel: *mut c_void,
    pub cq_context: *mut c_void,
    pub handle: u32,
    pub cqe: c_int,
    pub _rest: [u8; 96],
}

#[repr(C)]
pub struct IbvQp {
    pub context: *mut IbvContext,
    pub qp_context: *mut c_void,
    pub pd: *mut IbvPd,
    pub send_cq: *mut IbvCq,
    pub recv_cq: *mut IbvCq,
    pub srq: *mut c_void,
    pub handle: u32,
    pub qp_num: u32,
    pub state: u32,
    pub qp_type: u32,
    pub _rest: [u8; 96],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct IbvPortAttr {
    pub state: u32,
    pub max_mtu: u32,
    pub active_mtu: u32,
    pub gid_tbl_len: c_int,
    pub port_cap_flags: u32,
    pub max_msg_sz: u32,
    pub bad_pkey_cntr: u32,
    pub qkey_viol_cntr: u32,
    pub pkey_tbl_len: u16,
    pub lid: u16,
    pub sm_lid: u16,
    pub lmc: u8,
    pub max_vl_num: u8,
    pub sm_sl: u8,
    pub subnet_timeout: u8,
    pub init_type_reply: u8,
    pub active_width: u8,
    pub active_speed: u8,
    pub phys_state: u8,
    pub link_layer: u8,
    pub flags: u8,
    pub port_cap_flags2: u16,
    pub active_speed_ex: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct IbvQpCap {
    pub max_send_wr: u32,
    pub max_recv_wr: u32,
    pub max_send_sge: u32,
    pub max_recv_sge: u32,
    pub max_inline_data: u32,
}

#[repr(C)]
pub struct IbvQpInitAttr {
    pub qp_context: *mut c_void,
    pub send_cq: *mut IbvCq,
    pub recv_cq: *mut IbvCq,
    pub srq: *mut c_void,
    pub cap: IbvQpCap,
    pub qp_type: u32,
    pub sq_sig_all: c_int,
}

#[repr(C, align(8))]
#[derive(Clone, Copy, Default)]
pub struct IbvGlobalRoute {
    pub dgid: [u8; 16],
    pub flow_label: u32,
    pub sgid_index: u8,
    pub hop_limit: u8,
    pub traffic_class: u8,
    pub _pad: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct IbvAhAttr {
    pub grh: IbvGlobalRoute,
    pub dlid: u16,
    pub sl: u8,
    pub src_path_bits: u8,
    pub static_rate: u8,
    pub is_global: u8,
    pub port_num: u8,
    pub _pad: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct IbvQpAttr {
    pub qp_state: u32,
    pub cur_qp_state: u32,
    pub path_mtu: u32,
    pub path_mig_state: u32,
    pub qkey: u32,
    pub rq_psn: u32,
    pub sq_psn: u32,
    pub dest_qp_num: u32,
    pub qp_access_flags: c_uint,
    pub cap: IbvQpCap,
    pub ah_attr: IbvAhAttr,
    pub alt_ah_attr: IbvAhAttr,
    pub pkey_index: u16,
    pub alt_pkey_index: u16,
    pub en_sqd_async_notify: u8,
    pub sq_draining: u8,
    pub max_rd_atomic: u8,
    pub max_dest_rd_atomic: u8,
    pub min_rnr_timer: u8,
    pub port_num: u8,
    pub timeout: u8,
    pub retry_cnt: u8,
    pub rnr_retry: u8,
    pub alt_port_num: u8,
    pub alt_timeout: u8,
    pub _pad: u8,
    pub rate_limit: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct IbvSge {
    pub addr: u64,
    pub length: u32,
    pub lkey: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct IbvRdmaWr {
    pub remote_addr: u64,
    pub rkey: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct IbvSendWr {
    pub wr_id: u64,
    pub next: *mut IbvSendWr,
    pub sg_list: *mut IbvSge,
    pub num_sge: c_int,
    pub opcode: u32,
    pub send_flags: c_uint,
    pub imm_data: u32,
    pub rdma: IbvRdmaWr,
    pub _union_tail: [u64; 9],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct IbvWc {
    pub wr_id: u64,
    pub status: u32,
    pub opcode: u32,
    pub vendor_err: u32,
    pub _rest: [u8; 28],
}

// Compile-time Linux 64-bit libibverbs 1.1 ABI assertions (match <infiniband/verbs.h>).
const _: () = assert!(std::mem::size_of::<IbvContextOps>() == 256);
const _: () = assert!(std::mem::offset_of!(IbvContextOps, poll_cq) == 88);
const _: () = assert!(std::mem::offset_of!(IbvContextOps, post_send) == 200);
const _: () = assert!(std::mem::offset_of!(IbvContext, ops) == 8);
const _: () = assert!(std::mem::size_of::<IbvMr>() == 48);
const _: () = assert!(std::mem::offset_of!(IbvMr, lkey) == 36);
const _: () = assert!(std::mem::offset_of!(IbvMr, rkey) == 40);
const _: () = assert!(std::mem::size_of::<IbvCq>() == 128);
const _: () = assert!(std::mem::size_of::<IbvQp>() == 160);
const _: () = assert!(std::mem::offset_of!(IbvQp, qp_num) == 52);
const _: () = assert!(std::mem::size_of::<IbvPortAttr>() == 56);
const _: () = assert!(std::mem::offset_of!(IbvPortAttr, active_mtu) == 8);
const _: () = assert!(std::mem::offset_of!(IbvPortAttr, lid) == 34);
const _: () = assert!(std::mem::size_of::<IbvQpCap>() == 20);
const _: () = assert!(std::mem::size_of::<IbvQpInitAttr>() == 64);
const _: () = assert!(std::mem::size_of::<IbvGlobalRoute>() == 24);
const _: () = assert!(std::mem::align_of::<IbvGlobalRoute>() == 8);
const _: () = assert!(std::mem::size_of::<IbvAhAttr>() == 32);
const _: () = assert!(std::mem::align_of::<IbvAhAttr>() == 8);
const _: () = assert!(std::mem::size_of::<IbvQpAttr>() == 144);
const _: () = assert!(std::mem::align_of::<IbvQpAttr>() == 8);
const _: () = assert!(std::mem::offset_of!(IbvQpAttr, ah_attr) == 56);
const _: () = assert!(std::mem::offset_of!(IbvQpAttr, pkey_index) == 120);
const _: () = assert!(std::mem::offset_of!(IbvQpAttr, max_rd_atomic) == 126);
const _: () = assert!(std::mem::offset_of!(IbvQpAttr, port_num) == 129);
const _: () = assert!(std::mem::offset_of!(IbvQpAttr, alt_timeout) == 134);
const _: () = assert!(std::mem::offset_of!(IbvQpAttr, rate_limit) == 136);
const _: () = assert!(std::mem::size_of::<IbvSge>() == 16);
const _: () = assert!(std::mem::size_of::<IbvSendWr>() == 128);
const _: () = assert!(std::mem::offset_of!(IbvSendWr, send_flags) == 32);
const _: () = assert!(std::mem::offset_of!(IbvSendWr, rdma) == 40);
const _: () = assert!(std::mem::size_of::<IbvWc>() == 48);
const _: () = assert!(std::mem::offset_of!(IbvWc, vendor_err) == 16);

#[repr(C)]
#[derive(Clone, Copy)]
struct IbvGid {
    raw: [u8; 16],
}

pub struct LibibverbsApi {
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

// SAFETY: `LibibverbsApi` holds process-lifetime function pointers resolved from `libibverbs.so.1`.
unsafe impl Send for LibibverbsApi {}
unsafe impl Sync for LibibverbsApi {}

static LIBIBVERBS: OnceLock<Result<LibibverbsApi, String>> = OnceLock::new();

unsafe fn load_sym(handle: *mut c_void, name: &CStr, version: &CStr) -> *mut c_void {
    #[cfg(target_env = "gnu")]
    let sym = unsafe { libc::dlvsym(handle, name.as_ptr(), version.as_ptr()) };
    #[cfg(not(target_env = "gnu"))]
    let sym = std::ptr::null_mut();
    if !sym.is_null() {
        return sym;
    }
    unsafe { libc::dlsym(handle, name.as_ptr()) }
}

fn load_libibverbs() -> Result<LibibverbsApi, String> {
    let soname = CStr::from_bytes_with_nul(b"libibverbs.so.1\0").unwrap();
    // RTLD_GLOBAL allows older provider plugins that omit DT_NEEDED on libibverbs.so.1
    // to resolve verbs symbols.
    let handle = unsafe { libc::dlopen(soname.as_ptr(), libc::RTLD_NOW | libc::RTLD_GLOBAL) };
    if handle.is_null() {
        let detail = unsafe {
            let err = libc::dlerror();
            if err.is_null() {
                "unknown dlopen error".to_string()
            } else {
                CStr::from_ptr(err).to_string_lossy().into_owned()
            }
        };
        return Err(format!(
            "cannot load libibverbs.so.1 ({detail}); install libibverbs1 and ibverbs-providers for multi-host RoCE serving"
        ));
    }

    let ver11 = CStr::from_bytes_with_nul(b"IBVERBS_1.1\0").unwrap();
    macro_rules! sym {
        ($name:literal, $ty:ty) => {{
            let cname = CString::new($name).unwrap();
            let ptr = unsafe { load_sym(handle, &cname, ver11) };
            if ptr.is_null() {
                unsafe { libc::dlclose(handle) };
                return Err(format!(
                    "libibverbs.so.1 is missing required symbol {}",
                    $name
                ));
            }
            unsafe { std::mem::transmute::<*mut c_void, $ty>(ptr) }
        }};
    }

    Ok(LibibverbsApi {
        _handle: handle,
        get_device_list: sym!(
            "ibv_get_device_list",
            unsafe extern "C" fn(*mut c_int) -> *mut *mut IbvDevice
        ),
        get_device_name: sym!(
            "ibv_get_device_name",
            unsafe extern "C" fn(*mut IbvDevice) -> *const c_char
        ),
        free_device_list: sym!(
            "ibv_free_device_list",
            unsafe extern "C" fn(*mut *mut IbvDevice)
        ),
        open_device: sym!(
            "ibv_open_device",
            unsafe extern "C" fn(*mut IbvDevice) -> *mut IbvContext
        ),
        close_device: sym!(
            "ibv_close_device",
            unsafe extern "C" fn(*mut IbvContext) -> c_int
        ),
        query_port: sym!(
            "ibv_query_port",
            unsafe extern "C" fn(*mut IbvContext, u8, *mut IbvPortAttr) -> c_int
        ),
        query_gid: sym!(
            "ibv_query_gid",
            unsafe extern "C" fn(*mut IbvContext, u8, c_int, *mut IbvGid) -> c_int
        ),
        alloc_pd: sym!(
            "ibv_alloc_pd",
            unsafe extern "C" fn(*mut IbvContext) -> *mut IbvPd
        ),
        dealloc_pd: sym!("ibv_dealloc_pd", unsafe extern "C" fn(*mut IbvPd) -> c_int),
        reg_mr: sym!(
            "ibv_reg_mr",
            unsafe extern "C" fn(*mut IbvPd, *mut c_void, usize, c_int) -> *mut IbvMr
        ),
        dereg_mr: sym!("ibv_dereg_mr", unsafe extern "C" fn(*mut IbvMr) -> c_int),
        create_cq: sym!(
            "ibv_create_cq",
            unsafe extern "C" fn(
                *mut IbvContext,
                c_int,
                *mut c_void,
                *mut c_void,
                c_int,
            ) -> *mut IbvCq
        ),
        destroy_cq: sym!("ibv_destroy_cq", unsafe extern "C" fn(*mut IbvCq) -> c_int),
        create_qp: sym!(
            "ibv_create_qp",
            unsafe extern "C" fn(*mut IbvPd, *mut IbvQpInitAttr) -> *mut IbvQp
        ),
        destroy_qp: sym!("ibv_destroy_qp", unsafe extern "C" fn(*mut IbvQp) -> c_int),
        modify_qp: sym!(
            "ibv_modify_qp",
            unsafe extern "C" fn(*mut IbvQp, *mut IbvQpAttr, c_int) -> c_int
        ),
        wc_status_str: sym!(
            "ibv_wc_status_str",
            unsafe extern "C" fn(u32) -> *const c_char
        ),
    })
}

/// Ensure `libibverbs.so.1` and all required verbs symbols are loaded.
pub fn ensure_libibverbs() -> Result<&'static LibibverbsApi, String> {
    LIBIBVERBS
        .get_or_init(load_libibverbs)
        .as_ref()
        .map_err(|e| e.clone())
}

/// One RDMA write work request in a 1..3-element chain posted on a reliable QP.
#[derive(Clone, Copy, Debug)]
pub struct RdmaWriteOp {
    pub wr_id: u64,
    pub local_addr: u64,
    pub length: u32,
    pub lkey: u32,
    pub remote_addr: u64,
    pub rkey: u32,
    pub inline: bool,
    pub signaled: bool,
}

/// Completion polled from a CQ.
#[derive(Clone, Copy, Debug, Default)]
pub struct WorkCompletion {
    pub wr_id: u64,
    pub status: u32,
    pub vendor_err: u32,
}

/// Port and GID attributes queried when opening an HCA.
#[derive(Clone, Copy, Debug)]
pub struct HcaPortInfo {
    pub lid: u16,
    pub mtu: u32,
    pub gid: [u8; 16],
}

/// Parameters for transitioning an RC QP from INIT -> RTR -> RTS.
#[derive(Clone, Copy, Debug)]
pub struct QpConnectParams {
    pub path_mtu: u32,
    pub dest_qp_num: u32,
    pub dlid: u16,
    pub dgid: [u8; 16],
    pub sgid_index: u8,
    pub traffic_class: u8,
}

/// Registered memory region handle returned by a `VerbsBackend`.
#[derive(Clone, Copy, Debug)]
pub struct RegisteredMr<M: Copy> {
    pub handle: M,
    pub lkey: u32,
    pub rkey: u32,
}

/// Queue pair handle returned by a `VerbsBackend`.
#[derive(Clone, Copy, Debug)]
pub struct CreatedQp<Q: Copy> {
    pub handle: Q,
    pub qp_num: u32,
    pub max_inline: u32,
}

/// Minimal RDMA verbs surface required by `RoceProxy`.
///
/// Monomorphized over `LiveVerbs` in production (zero dynamic-dispatch overhead)
/// and over `MockVerbs` in CPU unit tests.
pub trait VerbsBackend: Send + Sync + 'static {
    type HcaHandle: Copy + Send + Sync;
    type MrHandle: Copy + Send + Sync;
    type CqHandle: Copy + Send + Sync;
    type QpHandle: Copy + Send + Sync;

    fn open_hca(&self, name: &str, gid_index: u8)
    -> Result<(Self::HcaHandle, HcaPortInfo), String>;
    fn close_hca(&self, hca: Self::HcaHandle);

    /// # Safety
    /// `addr..addr+len` must point to live, pinned host memory until `dereg_mr` returns.
    unsafe fn reg_mr(
        &self,
        hca: Self::HcaHandle,
        addr: *mut u8,
        len: usize,
    ) -> Result<RegisteredMr<Self::MrHandle>, String>;
    fn dereg_mr(&self, hca: Self::HcaHandle, mr: Self::MrHandle);

    fn create_cq(&self, hca: Self::HcaHandle, cqe: i32) -> Result<Self::CqHandle, String>;
    fn destroy_cq(&self, hca: Self::HcaHandle, cq: Self::CqHandle);

    fn create_rc_qp_init(
        &self,
        hca: Self::HcaHandle,
        cq: Self::CqHandle,
        max_send_wr: u32,
    ) -> Result<CreatedQp<Self::QpHandle>, String>;
    fn connect_rc_qp(&self, qp: Self::QpHandle, params: &QpConnectParams) -> Result<(), String>;
    fn destroy_qp(&self, qp: Self::QpHandle);

    fn post_rdma_write_chain(&self, qp: Self::QpHandle, ops: &[RdmaWriteOp]) -> Result<(), i32>;

    /// Poll up to `out.len()` completions into `out`, returning the initialized prefix.
    fn poll_cq<'a>(
        &self,
        cq: Self::CqHandle,
        out: &'a mut [MaybeUninit<WorkCompletion>],
    ) -> Result<&'a mut [WorkCompletion], i32>;

    fn wc_status_str(&self, status: u32) -> String;
}

/// Populate only the active `0..ops.len()` work request and SGE slots for a 1..=3 WR chain,
/// returning a raw pointer to `wrs[0]` with provenance covering the full `wrs` array.
#[inline]
pub(super) fn build_rdma_write_chain(
    ops: &[RdmaWriteOp],
    sges: &mut [MaybeUninit<IbvSge>; 3],
    wrs: &mut [MaybeUninit<IbvSendWr>; 3],
) -> Result<*mut IbvSendWr, i32> {
    let n = ops.len();
    if n == 0 || n > 3 {
        return Err(libc::EINVAL);
    }
    let sge_base = sges.as_mut_ptr().cast::<IbvSge>();
    let wr_base = wrs.as_mut_ptr().cast::<IbvSendWr>();
    for (i, op) in ops.iter().enumerate() {
        let mut flags = 0u32;
        if op.inline {
            flags |= IBV_SEND_INLINE;
        }
        if op.signaled {
            flags |= IBV_SEND_SIGNALED;
        }
        let (sg_list, num_sge) = if op.length == 0 {
            (std::ptr::null_mut(), 0)
        } else {
            // SAFETY: `i < n <= 3`, and `sge_base` remains valid for the caller's `sges` lifetime.
            let sge_ptr = unsafe { sge_base.add(i) };
            unsafe {
                sge_ptr.write(IbvSge {
                    addr: op.local_addr,
                    length: op.length,
                    lkey: op.lkey,
                });
            }
            (sge_ptr, 1)
        };
        let next = if i + 1 < n {
            // SAFETY: `i + 1 < n <= 3`, within `wrs`.
            unsafe { wr_base.add(i + 1) }
        } else {
            std::ptr::null_mut()
        };
        // SAFETY: `i < n <= 3`, within `wrs`. All fields of `IbvSendWr` are explicitly initialized
        // with no implicit padding bytes, and `wr_base` preserves provenance across linked WRs.
        unsafe {
            wr_base.add(i).write(IbvSendWr {
                wr_id: op.wr_id,
                next,
                sg_list,
                num_sge,
                opcode: IBV_WR_RDMA_WRITE,
                send_flags: flags,
                imm_data: 0,
                rdma: IbvRdmaWr {
                    remote_addr: op.remote_addr,
                    rkey: op.rkey,
                    _pad: 0,
                },
                _union_tail: [0; 9],
            });
        }
    }
    Ok(wr_base)
}

/// Extract the fields guaranteed by libibverbs from a single CQE returned by `ibv_poll_cq`.
///
/// SAFETY: `slot` must point to a CQE written by `ibv_poll_cq` (which guarantees `wr_id` and
/// `status` on every returned CQE, and `vendor_err` whenever `status != IBV_WC_SUCCESS`). Reading
/// fields via raw pointers avoids constructing `&IbvWc` over provider-unwritten fields.
#[inline]
pub(super) unsafe fn decode_raw_wc(slot: &MaybeUninit<IbvWc>) -> WorkCompletion {
    let ptr = slot.as_ptr();
    let wr_id = unsafe { std::ptr::addr_of!((*ptr).wr_id).read() };
    let status = unsafe { std::ptr::addr_of!((*ptr).status).read() };
    let vendor_err = if status != IBV_WC_SUCCESS {
        unsafe { std::ptr::addr_of!((*ptr).vendor_err).read() }
    } else {
        0
    };
    WorkCompletion {
        wr_id,
        status,
        vendor_err,
    }
}

fn errno_msg(what: &str, code: i32) -> String {
    if code == 0 {
        return format!("{what}: failed");
    }
    let detail = std::io::Error::from_raw_os_error(code).to_string();
    format!("{what}: {detail}")
}

fn last_errno() -> i32 {
    std::io::Error::last_os_error().raw_os_error().unwrap_or(0)
}

#[derive(Clone, Copy)]
pub struct LiveHca {
    ctx: NonNull<IbvContext>,
    pd: NonNull<IbvPd>,
}

// SAFETY: `ibv_context` and `ibv_pd` handles are thread-safe per libibverbs contract.
unsafe impl Send for LiveHca {}
unsafe impl Sync for LiveHca {}

#[derive(Clone, Copy)]
pub struct LiveMr(NonNull<IbvMr>);
unsafe impl Send for LiveMr {}
unsafe impl Sync for LiveMr {}

#[derive(Clone, Copy)]
pub struct LiveCq(NonNull<IbvCq>);
unsafe impl Send for LiveCq {}
unsafe impl Sync for LiveCq {}

#[derive(Clone, Copy)]
pub struct LiveQp(NonNull<IbvQp>);
unsafe impl Send for LiveQp {}
unsafe impl Sync for LiveQp {}

/// Production `VerbsBackend` backed by lazily `dlopen`'d `libibverbs.so.1`.
#[derive(Clone, Copy, Default)]
pub struct LiveVerbs;

impl VerbsBackend for LiveVerbs {
    type HcaHandle = LiveHca;
    type MrHandle = LiveMr;
    type CqHandle = LiveCq;
    type QpHandle = LiveQp;

    fn open_hca(
        &self,
        name: &str,
        gid_index: u8,
    ) -> Result<(Self::HcaHandle, HcaPortInfo), String> {
        let api = ensure_libibverbs()?;
        let mut num: c_int = 0;
        let list = unsafe { (api.get_device_list)(&mut num) };
        if list.is_null() {
            return Err(errno_msg("ibv_get_device_list", last_errno()));
        }
        let mut found: *mut IbvDevice = std::ptr::null_mut();
        for i in 0..(num.max(0) as usize) {
            let dev = unsafe { *list.add(i) };
            let dev_name = unsafe { CStr::from_ptr((api.get_device_name)(dev)) };
            if dev_name.to_str() == Ok(name) {
                found = dev;
                break;
            }
        }
        if found.is_null() {
            unsafe { (api.free_device_list)(list) };
            return Err(format!("RDMA device {name} not found"));
        }
        let ctx = unsafe { (api.open_device)(found) };
        unsafe { (api.free_device_list)(list) };
        let Some(ctx) = NonNull::new(ctx) else {
            return Err(errno_msg("ibv_open_device", last_errno()));
        };

        let mut port: IbvPortAttr = unsafe { std::mem::zeroed() };
        if unsafe { (api.query_port)(ctx.as_ptr(), ROCE_PORT, &mut port) } != 0 {
            let err = errno_msg("ibv_query_port", last_errno());
            unsafe { (api.close_device)(ctx.as_ptr()) };
            return Err(err);
        }
        if port.state != IBV_PORT_ACTIVE {
            unsafe { (api.close_device)(ctx.as_ptr()) };
            return Err(format!("RDMA device {name} port {ROCE_PORT} is not active"));
        }
        let mut gid = IbvGid { raw: [0; 16] };
        if unsafe { (api.query_gid)(ctx.as_ptr(), ROCE_PORT, gid_index as c_int, &mut gid) } != 0 {
            let err = errno_msg("ibv_query_gid", last_errno());
            unsafe { (api.close_device)(ctx.as_ptr()) };
            return Err(err);
        }
        let Some(pd) = NonNull::new(unsafe { (api.alloc_pd)(ctx.as_ptr()) }) else {
            let err = errno_msg("ibv_alloc_pd", last_errno());
            unsafe { (api.close_device)(ctx.as_ptr()) };
            return Err(err);
        };
        Ok((
            LiveHca { ctx, pd },
            HcaPortInfo {
                lid: port.lid,
                mtu: port.active_mtu,
                gid: gid.raw,
            },
        ))
    }

    fn close_hca(&self, hca: Self::HcaHandle) {
        if let Ok(api) = ensure_libibverbs() {
            unsafe {
                (api.dealloc_pd)(hca.pd.as_ptr());
                (api.close_device)(hca.ctx.as_ptr());
            }
        }
    }

    unsafe fn reg_mr(
        &self,
        hca: Self::HcaHandle,
        addr: *mut u8,
        len: usize,
    ) -> Result<RegisteredMr<Self::MrHandle>, String> {
        let api = ensure_libibverbs()?;
        let access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
        let mr = unsafe { (api.reg_mr)(hca.pd.as_ptr(), addr.cast(), len, access) };
        let Some(mr) = NonNull::new(mr) else {
            return Err(errno_msg("ibv_reg_mr", last_errno()));
        };
        let (lkey, rkey) = unsafe { ((*mr.as_ptr()).lkey, (*mr.as_ptr()).rkey) };
        Ok(RegisteredMr {
            handle: LiveMr(mr),
            lkey,
            rkey,
        })
    }

    fn dereg_mr(&self, _hca: Self::HcaHandle, mr: Self::MrHandle) {
        if let Ok(api) = ensure_libibverbs() {
            unsafe { (api.dereg_mr)(mr.0.as_ptr()) };
        }
    }

    fn create_cq(&self, hca: Self::HcaHandle, cqe: i32) -> Result<Self::CqHandle, String> {
        let api = ensure_libibverbs()?;
        let cq = unsafe {
            (api.create_cq)(
                hca.ctx.as_ptr(),
                cqe as c_int,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
            )
        };
        NonNull::new(cq)
            .map(LiveCq)
            .ok_or_else(|| errno_msg("ibv_create_cq", last_errno()))
    }

    fn destroy_cq(&self, _hca: Self::HcaHandle, cq: Self::CqHandle) {
        if let Ok(api) = ensure_libibverbs() {
            unsafe { (api.destroy_cq)(cq.0.as_ptr()) };
        }
    }

    fn create_rc_qp_init(
        &self,
        hca: Self::HcaHandle,
        cq: Self::CqHandle,
        max_send_wr: u32,
    ) -> Result<CreatedQp<Self::QpHandle>, String> {
        let api = ensure_libibverbs()?;
        let mut attr = IbvQpInitAttr {
            qp_context: std::ptr::null_mut(),
            send_cq: cq.0.as_ptr(),
            recv_cq: cq.0.as_ptr(),
            srq: std::ptr::null_mut(),
            cap: IbvQpCap {
                max_send_wr,
                max_recv_wr: 1,
                max_send_sge: 1,
                max_recv_sge: 1,
                max_inline_data: 256,
            },
            qp_type: IBV_QPT_RC,
            sq_sig_all: 0,
        };
        let mut qp = unsafe { (api.create_qp)(hca.pd.as_ptr(), &mut attr) };
        if qp.is_null() {
            attr.cap.max_inline_data = 16;
            qp = unsafe { (api.create_qp)(hca.pd.as_ptr(), &mut attr) };
        }
        let Some(qp) = NonNull::new(qp) else {
            return Err(errno_msg("ibv_create_qp", last_errno()));
        };
        if attr.cap.max_inline_data < 8 {
            unsafe { (api.destroy_qp)(qp.as_ptr()) };
            return Err(format!(
                "HCA granted max_inline_data={}, need at least 8 bytes",
                attr.cap.max_inline_data
            ));
        }

        let mut init = IbvQpAttr::default();
        init.qp_state = IBV_QPS_INIT;
        init.pkey_index = 0;
        init.port_num = ROCE_PORT;
        init.qp_access_flags = IBV_ACCESS_REMOTE_WRITE as c_uint;
        let rc = unsafe {
            (api.modify_qp)(
                qp.as_ptr(),
                &mut init,
                IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS,
            )
        };
        if rc != 0 {
            unsafe { (api.destroy_qp)(qp.as_ptr()) };
            return Err(errno_msg("ibv_modify_qp(INIT)", rc));
        }
        let qp_num = unsafe { (*qp.as_ptr()).qp_num };
        Ok(CreatedQp {
            handle: LiveQp(qp),
            qp_num,
            max_inline: attr.cap.max_inline_data,
        })
    }

    fn connect_rc_qp(&self, qp: Self::QpHandle, params: &QpConnectParams) -> Result<(), String> {
        let api = ensure_libibverbs()?;
        let mut rtr = IbvQpAttr::default();
        rtr.qp_state = IBV_QPS_RTR;
        rtr.path_mtu = params.path_mtu;
        rtr.dest_qp_num = params.dest_qp_num;
        rtr.rq_psn = 0;
        rtr.max_dest_rd_atomic = 1;
        rtr.min_rnr_timer = 12;
        rtr.ah_attr.is_global = 1;
        rtr.ah_attr.dlid = params.dlid;
        rtr.ah_attr.sl = 0;
        rtr.ah_attr.src_path_bits = 0;
        rtr.ah_attr.port_num = ROCE_PORT;
        rtr.ah_attr.grh.dgid = params.dgid;
        rtr.ah_attr.grh.sgid_index = params.sgid_index;
        rtr.ah_attr.grh.hop_limit = 64;
        rtr.ah_attr.grh.traffic_class = params.traffic_class;
        rtr.ah_attr.grh.flow_label = 0;
        let rc = unsafe {
            (api.modify_qp)(
                qp.0.as_ptr(),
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
            return Err(errno_msg("ibv_modify_qp(RTR)", rc));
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
                qp.0.as_ptr(),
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
            return Err(errno_msg("ibv_modify_qp(RTS)", rc));
        }
        Ok(())
    }

    fn destroy_qp(&self, qp: Self::QpHandle) {
        if let Ok(api) = ensure_libibverbs() {
            unsafe { (api.destroy_qp)(qp.0.as_ptr()) };
        }
    }

    #[inline]
    fn post_rdma_write_chain(&self, qp: Self::QpHandle, ops: &[RdmaWriteOp]) -> Result<(), i32> {
        let mut sges = [MaybeUninit::<IbvSge>::uninit(); 3];
        let mut wrs = [MaybeUninit::<IbvSendWr>::uninit(); 3];
        let wr_head = build_rdma_write_chain(ops, &mut sges, &mut wrs)?;
        let mut bad: *mut IbvSendWr = std::ptr::null_mut();
        let rc = unsafe {
            let post_fn = (*(*qp.0.as_ptr()).context)
                .ops
                .post_send
                .expect("libibverbs context missing post_send op");
            post_fn(qp.0.as_ptr(), wr_head, &mut bad)
        };
        if rc == 0 { Ok(()) } else { Err(rc) }
    }

    #[inline]
    fn poll_cq<'a>(
        &self,
        cq: Self::CqHandle,
        out: &'a mut [MaybeUninit<WorkCompletion>],
    ) -> Result<&'a mut [WorkCompletion], i32> {
        if out.is_empty() {
            return Ok(&mut []);
        }
        let mut raw = [MaybeUninit::<IbvWc>::uninit(); 32];
        let max_n = out.len().min(raw.len());
        let n = unsafe {
            let poll_fn = (*(*cq.0.as_ptr()).context)
                .ops
                .poll_cq
                .expect("libibverbs context missing poll_cq op");
            poll_fn(
                cq.0.as_ptr(),
                max_n as c_int,
                raw.as_mut_ptr().cast::<IbvWc>(),
            )
        };
        if n < 0 {
            return Err(last_errno());
        }
        let count = n as usize;
        if count > max_n {
            return Err(libc::EPROTO);
        }
        for i in 0..count {
            // SAFETY: `ibv_poll_cq` wrote `count <= max_n` CQEs into `raw[..count]`.
            let wc = unsafe { decode_raw_wc(&raw[i]) };
            out[i].write(wc);
        }
        // SAFETY: `out[..count]` were each written above with `count <= max_n <= out.len()`.
        Ok(unsafe {
            std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<WorkCompletion>(), count)
        })
    }

    fn wc_status_str(&self, status: u32) -> String {
        if let Ok(api) = ensure_libibverbs() {
            let ptr = unsafe { (api.wc_status_str)(status) };
            if !ptr.is_null() {
                return unsafe { CStr::from_ptr(ptr) }
                    .to_string_lossy()
                    .into_owned();
            }
        }
        format!("status({status})")
    }
}
