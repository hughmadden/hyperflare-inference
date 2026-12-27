/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Kernel-visible shared-memory ABIs (`ROCE_ABI_VERSION_V14 = 14` for legacy
//! 32-bit sequence cores at ABIs 9, 10, 11, and 14 over a 4 KiB control page;
//! `ROCE_ABI_VERSION = 15` for 64-bit sequence cores over an 8 KiB control
//! page), layout geometry, and wire blob types shared between Helios's RoCE
//! proxy and captured GPU kernels.

pub const ROCE_MAX_PEERS: usize = 16;
pub const ROCE_MAX_HCAS: usize = 4;
pub const ROCE_MAX_RAILS: usize = 2;
pub const ROCE_MAX_LANES: usize = 4;
pub const ROCE_SLOTS: usize = 2;
pub const ROCE_FLAG_STRIDE: u64 = 128;
pub const ROCE_PORT: u8 = 1;
pub const ROCE_SEND_DEPTH: u32 = 512;

// Signaled-op ceilings per (HCA, peer, lane) QP. Direct stripes chain two WRs
// and ring relay packets chain three. Keeping local origin writes strictly
// below the relay forwarding cap preserves lane-0 priority for inbound relays
// while leaving room for up to ROCE_MAX_PEERS * RING_WINDOW unreserved
// per-origin ACKs plus provider SQE overhead.
pub const ROCE_RELAY_OPS: u32 = ROCE_SEND_DEPTH / 8;
pub const ROCE_RESERVE_OPS: u32 = 48;

pub const ROCE_ABI_VERSION_V14: u32 = 14;
pub const ROCE_ABI_VERSION_V15: u32 = 15;
pub const ROCE_ABI_VERSION: u32 = 16;
pub const ROCE_DEFAULT_LANES: usize = 4;
pub const ROCE_MAX_CHUNKS: usize = 64;
pub const ROCE_VARLEN_MAX_CHUNKS: usize = 512;
pub const ROCE_CTRL_BYTES_V14: u64 = 4096;
pub const ROCE_CTRL_BYTES_V15: u64 = 8192;
pub const ROCE_CTRL_BYTES: u64 = ROCE_CTRL_BYTES_V15;

/// Sequence width and control-page layout variant shared between captured GPU
/// kernels and the native Rust RoCE proxy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoceSeqAbi {
    /// Legacy 32-bit sequences over a 4 KiB control page (core proxy ABIs 9, 10, 11, and 14).
    V14U32,
    /// 64-bit sequences over an 8 KiB control page (core proxy ABI 15).
    V15U64,
    /// 64-bit sequences over an 8 KiB control page with hub-spoke scatter/gather ops (ABI 16).
    V16U64,
}

impl RoceSeqAbi {
    /// Map a core's recorded `proxy_abi` to the corresponding shared-memory ABI.
    ///
    /// ABI 9, 10, 11, and 14 share the 32-bit sequence and 4 KiB control-page layout.
    /// ABI 15 widens sequences, readiness flags, and credits to 64-bit over an 8 KiB
    /// control page. ABI 16 adds hub-and-spoke scatter/gather descriptors in the
    /// unused tail of the same 8 KiB control page. ABI 12, 13, and versions above 16
    /// are unsupported.
    #[inline]
    pub const fn from_core_abi(abi: u32) -> Option<Self> {
        match abi {
            9 | 10 | 11 | 14 => Some(Self::V14U32),
            15 => Some(Self::V15U64),
            16 => Some(Self::V16U64),
            _ => None,
        }
    }

    /// Normalized wire ABI tag carried in queue-pair rendezvous records.
    #[inline]
    pub const fn wire_abi(self) -> u32 {
        match self {
            Self::V14U32 => ROCE_ABI_VERSION_V14,
            Self::V15U64 => ROCE_ABI_VERSION_V15,
            Self::V16U64 => ROCE_ABI_VERSION,
        }
    }

    /// Size in bytes of the control page at `ctrl_off`.
    #[inline]
    pub const fn ctrl_bytes(self) -> u64 {
        match self {
            Self::V14U32 => ROCE_CTRL_BYTES_V14,
            Self::V15U64 | Self::V16U64 => ROCE_CTRL_BYTES_V15,
        }
    }

    /// Byte width of inline RDMA readiness and credit writes (`4` for V14, `8` for V15/V16).
    #[inline]
    pub const fn flag_bytes(self) -> u32 {
        match self {
            Self::V14U32 => 4,
            Self::V15U64 | Self::V16U64 => 8,
        }
    }

    /// Highest valid collective sequence before exhaustion (`i32::MAX` for V14, `i64::MAX` for V15/V16).
    #[inline]
    pub const fn max_seq(self) -> u64 {
        match self {
            Self::V14U32 => i32::MAX as u64,
            Self::V15U64 | Self::V16U64 => i64::MAX as u64,
        }
    }

    /// Control-page byte offsets for this ABI.
    #[cfg_attr(not(feature = "roce"), allow(dead_code))]
    #[inline]
    pub(crate) const fn ctrl_offsets(self) -> &'static RoceCtrlOffsets {
        match self {
            Self::V14U32 => &CTRL_OFFSETS_V14,
            Self::V15U64 | Self::V16U64 => &CTRL_OFFSETS_V15,
        }
    }
}

/// Byte offsets of control-page fields for a given [`RoceSeqAbi`].
#[cfg_attr(not(feature = "roce"), allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RoceCtrlOffsets {
    pub seq: usize,
    pub error: usize,
    pub pipe_done: usize,
    pub slot_nbytes: usize,
    pub slot_kind: usize,
    pub slot_chunk_packs: usize,
    pub slot_chunks: usize,
    pub ready_rs: usize,
    pub ready_ag: usize,
    pub ready_vl: usize,
    pub credit: usize,
}

#[cfg_attr(not(feature = "roce"), allow(dead_code))]
const CTRL_OFFSETS_V14: RoceCtrlOffsets = RoceCtrlOffsets {
    seq: CTRL_SEQ * 4,
    error: CTRL_ERROR * 4,
    pipe_done: CTRL_PIPE_DONE * 4,
    slot_nbytes: CTRL_SLOT_NBYTES * 4,
    slot_kind: CTRL_SLOT_KIND * 4,
    slot_chunk_packs: CTRL_SLOT_CHUNK_PACKS * 4,
    slot_chunks: CTRL_SLOT_CHUNKS * 4,
    ready_rs: CTRL_READY_RS * 4,
    ready_ag: CTRL_READY_AG * 4,
    ready_vl: CTRL_READY_VL * 4,
    credit: CTRL_CREDIT * 4,
};

#[cfg_attr(not(feature = "roce"), allow(dead_code))]
const CTRL_OFFSETS_V15: RoceCtrlOffsets = RoceCtrlOffsets {
    seq: CTRL15_SEQ,
    error: CTRL15_ERROR,
    pipe_done: CTRL15_PIPE_DONE,
    slot_nbytes: CTRL15_SLOT_NBYTES,
    slot_kind: CTRL15_SLOT_KIND,
    slot_chunk_packs: CTRL15_SLOT_CHUNK_PACKS,
    slot_chunks: CTRL15_SLOT_CHUNKS,
    ready_rs: CTRL15_READY_RS,
    ready_ag: CTRL15_READY_AG,
    ready_vl: CTRL15_READY_VL,
    credit: CTRL15_CREDIT,
};

// Legacy ABI 9/10/11/14 control-page u32 word offsets (`ROCE_CTRL_BYTES_V14 = 4096`).
pub const CTRL_SEQ: usize = 0;
pub const CTRL_ERROR: usize = 2;
pub const CTRL_ERROR_PEER: usize = 3;
pub const CTRL_SLOT_NBYTES: usize = 4;
pub const CTRL_ERROR_HCA: usize = 6;
pub const CTRL_ERROR_KIND: usize = 7;
pub const CTRL_SLOT_KIND: usize = 8;
pub const CTRL_SLOT_CHUNK_PACKS: usize = 10;
pub const CTRL_SLOT_CHUNKS: usize = 12;
pub const CTRL_PIPE_DONE: usize = 48;
pub const CTRL_READY_RS: usize = 64;
pub const CTRL_READY_AG: usize = 128;
pub const CTRL_READY_VL: usize = 256;
pub const CTRL_CREDIT: usize = 768;

// ABI 15 control-page byte offsets (`ROCE_CTRL_BYTES_V15 = 8192`).
// Sequence words are u64; per-slot descriptors and error diagnostics are u32.
pub const CTRL15_SEQ: usize = 0x0000;
pub const CTRL15_ERROR: usize = 0x0008;
pub const CTRL15_SLOT_NBYTES: usize = 0x0010;
pub const CTRL15_SLOT_KIND: usize = 0x0018;
pub const CTRL15_SLOT_CHUNK_PACKS: usize = 0x0020;
pub const CTRL15_SLOT_CHUNKS: usize = 0x0028;
pub const CTRL15_ERROR_PEER: usize = 0x0030;
pub const CTRL15_ERROR_HCA: usize = 0x0034;
pub const CTRL15_ERROR_KIND: usize = 0x0038;
pub const CTRL15_RESERVED: usize = 0x003C;
pub const CTRL15_PIPE_DONE: usize = 0x0080;
pub const CTRL15_READY_RS: usize = 0x0100;
pub const CTRL15_READY_AG: usize = 0x0300;
pub const CTRL15_READY_VL: usize = 0x0500;
pub const CTRL15_CREDIT: usize = 0x1500;

// ABI 16 hub-and-spoke descriptor offsets in the unused tail of the 8 KiB control page.
// Indexed as `[slot][peer]` with `slot in 0..ROCE_SLOTS` and `peer in 0..ROCE_MAX_PEERS`.
// All CTRL16_* fields lie strictly outside the remote-writable credit MR (`0x1500..0x1600`).
pub const CTRL16_PEER_OFFSET: usize = 0x1600;
pub const CTRL16_PEER_NBYTES: usize = 0x1700;
pub const CTRL16_HUB_RANK: usize = 0x1780;
/// Sticky GPU-visible abort word (u64) set on fatal proxy errors or active-step watchdog timeout.
pub const CTRL16_PROXY_ABORT: usize = 0x1788;

/// Byte size of the remote-writable credit array registered via `credit_rkey`.
/// Strictly excludes all local outbound ABI-16 descriptors (`0x1600..0x2000`).
#[inline]
pub const fn credit_array_bytes(seq_abi: RoceSeqAbi) -> u64 {
    (ROCE_MAX_PEERS as u64) * (seq_abi.flag_bytes() as u64)
        + ((ROCE_MAX_RAILS - 1) as u64) * ROCE_FLAG_STRIDE
}

// Start-of-op credit phase masks.
pub const CREDIT_RS: u32 = 1;
pub const CREDIT_AG: u32 = 2;

// Operation kinds written by captured GPU kernels into ctrl[CTRL_SLOT_KIND + slot].
pub const KIND_ONESHOT: u32 = 0;
pub const KIND_TWOSHOT: u32 = 1;
pub const KIND_VARLEN: u32 = 2;
pub const KIND_REDUCE_SCATTER: u32 = 3;
pub const KIND_GATHER_SHARDS: u32 = 4;
pub const KIND_RING2_STEP1: u32 = 5;
pub const KIND_RING2_STEP2: u32 = 6;
pub const KIND_RING_RS: u32 = 7;
pub const KIND_RING_AG: u32 = 8;
pub const KIND_RING_RSAG: u32 = 9;
pub const KIND_HUB_SPOKE_SCATTER: u32 = 10;
pub const KIND_HUB_SPOKE_GATHER: u32 = 11;

// Two-step 4-rank closed-ring batched signaling bounds.
pub const RING2_SIGNAL_STRIDE: u8 = 16;
pub const RING2_MAX_OUTSTANDING: u32 = 6;

// Hardware-hairpin multi-hop transit pacing (128 KiB per egress HCA across all
// multi-hop peers and lanes, bounded below ConnectX-7's 512 KiB hairpin RQ SRAM).
pub const HAIRPIN_SEG_BYTES: u32 = 64 * 1024;
pub const HAIRPIN_MAX_INFLIGHT_SEGS: u32 = 2;

// Pipelined phase masks.
pub const PIPE_PHASE_RS: u32 = 1;
pub const PIPE_PHASE_AG: u32 = 2;

// Idle spin iterations before sleeping 20 us between doorbell polls.
pub const ROCE_IDLE_SPINS: u64 = 20_000_000;
// Idle doorbell parks in WFET (FEAT_WFxT cores, mesh transports) before the proxy naps like the
// polling loop does after ROCE_IDLE_SPINS: at most this many 1 ms park budgets.
pub const ROCE_WFE_IDLE_PARKS: u64 = 8192;

// While parking, the proxy drains completions every 8 parks instead of every 64 polls. Every post
// on a parking (non-ring) transport waits in reserve(), so each (HCA, peer, lane) queue pair owes
// at most ROCE_RESERVE_OPS signaled ops of at most two work requests each; an error flushes each of
// them with its own completion. Each HCA's CQ holds ROCE_SEND_DEPTH * ROCE_MAX_PEERS completions
// per lane, so it cannot overrun between drains.
const _: () = assert!(
    2 * ROCE_RESERVE_OPS * (ROCE_MAX_PEERS as u32 - 1) <= ROCE_SEND_DEPTH * ROCE_MAX_PEERS as u32
);

// Experimental CPU ring relay mailbox geometry.
pub const RING_CHUNK_BYTES: usize = 65_536;
pub const RING_WINDOW: usize = 16;
pub const RING_COMPLETION: u64 = 1u64 << 63;

const _: () = assert!(ROCE_RESERVE_OPS < ROCE_RELAY_OPS);
const _: () = assert!(
    CTRL_CREDIT >= CTRL_READY_VL + ROCE_VARLEN_MAX_CHUNKS
        && ((CTRL_CREDIT + ROCE_MAX_PEERS) as u64) * 4
            + ((ROCE_MAX_RAILS - 1) as u64) * ROCE_FLAG_STRIDE
            <= ROCE_CTRL_BYTES_V14
);
const _: () = assert!(CTRL15_SEQ % 8 == 0 && CTRL15_SEQ + 8 <= CTRL15_ERROR);
const _: () = assert!(CTRL15_ERROR % 8 == 0 && CTRL15_ERROR + 8 <= CTRL15_SLOT_NBYTES);
const _: () = assert!(CTRL15_SLOT_NBYTES % 4 == 0 && CTRL15_SLOT_NBYTES + 8 <= CTRL15_SLOT_KIND);
const _: () =
    assert!(CTRL15_SLOT_KIND % 4 == 0 && CTRL15_SLOT_KIND + 8 <= CTRL15_SLOT_CHUNK_PACKS);
const _: () =
    assert!(CTRL15_SLOT_CHUNK_PACKS % 4 == 0 && CTRL15_SLOT_CHUNK_PACKS + 8 <= CTRL15_SLOT_CHUNKS);
const _: () = assert!(CTRL15_SLOT_CHUNKS % 4 == 0 && CTRL15_SLOT_CHUNKS + 8 <= CTRL15_ERROR_PEER);
const _: () = assert!(CTRL15_ERROR_PEER % 4 == 0 && CTRL15_ERROR_PEER + 4 <= CTRL15_ERROR_HCA);
const _: () = assert!(CTRL15_ERROR_HCA % 4 == 0 && CTRL15_ERROR_HCA + 4 <= CTRL15_ERROR_KIND);
const _: () = assert!(CTRL15_ERROR_KIND % 4 == 0 && CTRL15_ERROR_KIND + 4 <= CTRL15_RESERVED);
const _: () = assert!(CTRL15_RESERVED % 4 == 0 && CTRL15_RESERVED + 4 <= CTRL15_PIPE_DONE);
const _: () = assert!(
    CTRL15_PIPE_DONE % (ROCE_FLAG_STRIDE as usize) == 0
        && CTRL15_PIPE_DONE + (ROCE_FLAG_STRIDE as usize) <= CTRL15_READY_RS
);
const _: () = assert!(
    CTRL15_READY_RS % 8 == 0 && CTRL15_READY_RS + ROCE_MAX_CHUNKS * 8 <= CTRL15_READY_AG
);
const _: () = assert!(
    CTRL15_READY_AG % 8 == 0 && CTRL15_READY_AG + ROCE_MAX_CHUNKS * 8 <= CTRL15_READY_VL
);
const _: () = assert!(
    CTRL15_READY_VL % 8 == 0 && CTRL15_READY_VL + ROCE_VARLEN_MAX_CHUNKS * 8 <= CTRL15_CREDIT
);
const _: () = assert!(
    ROCE_FLAG_STRIDE % 8 == 0 && (ROCE_MAX_PEERS as u64) * 8 <= ROCE_FLAG_STRIDE
);
const _: () = assert!(
    CTRL15_CREDIT % 8 == 0
        && (CTRL15_CREDIT as u64)
            + (ROCE_MAX_PEERS as u64) * 8
            + ((ROCE_MAX_RAILS - 1) as u64) * ROCE_FLAG_STRIDE
            <= CTRL16_PEER_OFFSET as u64
);
const _: () = assert!(
    CTRL16_PEER_OFFSET % 8 == 0
        && CTRL16_PEER_OFFSET + ROCE_SLOTS * ROCE_MAX_PEERS * 8 <= CTRL16_PEER_NBYTES
        && CTRL16_PEER_NBYTES % 4 == 0
        && CTRL16_PEER_NBYTES + ROCE_SLOTS * ROCE_MAX_PEERS * 4 <= CTRL16_HUB_RANK
        && CTRL16_HUB_RANK % 4 == 0
        && CTRL16_HUB_RANK + 4 <= CTRL16_PROXY_ABORT
        && CTRL16_PROXY_ABORT % 8 == 0
        && (CTRL16_PROXY_ABORT as u64) + 8 <= ROCE_CTRL_BYTES_V15
);
const _: () = assert!((RING2_SIGNAL_STRIDE & (RING2_SIGNAL_STRIDE - 1)) == 0);
const _: () = assert!(HAIRPIN_MAX_INFLIGHT_SEGS < ROCE_RESERVE_OPS);
const _: () = assert!(
    ROCE_RELAY_OPS * 3 + (ROCE_MAX_PEERS * RING_WINDOW) as u32 <= ROCE_SEND_DEPTH
);
const _: () = assert!(
    RING2_MAX_OUTSTANDING * (RING2_SIGNAL_STRIDE as u32) * 2
        + ((RING2_SIGNAL_STRIDE as u32) - 1) * 2
        + 1
        + ROCE_RELAY_OPS * 3
        + 4 * (RING_WINDOW as u32)
        <= ROCE_SEND_DEPTH
);

/// Descriptor prepended to every CPU ring relay mailbox slot (128 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RingDescriptor {
    pub serial: u64,
    pub target: u64,
    pub offset: u64,
    pub flag_offset: u64,
    pub flag_value: u64,
    pub nbytes: u64,
    pub previous: u64,
    pub padding: [u8; 72],
}

const _: () = assert!(std::mem::size_of::<RingDescriptor>() == 128);

impl Default for RingDescriptor {
    fn default() -> Self {
        Self {
            serial: 0,
            target: 0,
            offset: 0,
            flag_offset: 0,
            flag_value: 0,
            nbytes: 0,
            previous: 0,
            padding: [0; 72],
        }
    }
}

/// One ring relay mailbox slot (128-byte descriptor followed by 64 KiB payload).
#[repr(C)]
pub struct RingMailbox {
    pub descriptor: RingDescriptor,
    pub data: [u8; RING_CHUNK_BYTES],
}

const _: () = assert!(std::mem::size_of::<RingMailbox>() == 128 + RING_CHUNK_BYTES);
const _: () = assert!(std::mem::offset_of!(RingMailbox, data) == 128);

/// Queue-pair and memory registration record exchanged between ranks (2,232 bytes).
///
/// `rkey` covers only the receive and flag region (`0..send_off`), `credit_rkey` covers only the
/// control-page credit array (`ctrl_off + credit_off..ctrl_off + ctrl_bytes`), `tail_rkey` covers
/// only the pipelined and variable-length receive/flag tail (`pipe_recv_off..total_bytes`, zero
/// when neither region is allocated), and `ring_rkey` covers only the ring inbox and ack prefix
/// (`0..ring_outgoing_offset(world, 0)`). Send buffers, the control-page header, and outgoing ring
/// descriptors are never backed by any exported `rkey`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoceBlob {
    pub region_addr: u64,
    pub ring_addr: u64,
    pub ring_rkey: [u32; ROCE_MAX_HCAS],
    pub rkey: [u32; ROCE_MAX_HCAS],
    pub lid: [u16; ROCE_MAX_HCAS],
    pub gid: [[u8; 16]; ROCE_MAX_HCAS],
    pub mtu: [u32; ROCE_MAX_HCAS],
    pub qp_num: [[[u32; ROCE_MAX_LANES]; ROCE_MAX_PEERS]; ROCE_MAX_HCAS],
    pub lanes: u32,
    pub ring_window: u32,
    pub ring_bytes: u64,
    pub credit_rkey: [u32; ROCE_MAX_HCAS],
    pub tail_rkey: [u32; ROCE_MAX_HCAS],
    pub sq_psn: [[[u32; ROCE_MAX_LANES]; ROCE_MAX_PEERS]; ROCE_MAX_HCAS],
}

pub const ROCE_BLOB_BYTES: usize = std::mem::size_of::<RoceBlob>();
const _: () = assert!(ROCE_BLOB_BYTES == 2232);

impl Default for RoceBlob {
    fn default() -> Self {
        Self {
            region_addr: 0,
            ring_addr: 0,
            ring_rkey: [0; ROCE_MAX_HCAS],
            rkey: [0; ROCE_MAX_HCAS],
            lid: [0; ROCE_MAX_HCAS],
            gid: [[0; 16]; ROCE_MAX_HCAS],
            mtu: [0; ROCE_MAX_HCAS],
            qp_num: [[[0; ROCE_MAX_LANES]; ROCE_MAX_PEERS]; ROCE_MAX_HCAS],
            lanes: 0,
            ring_window: 0,
            ring_bytes: 0,
            credit_rkey: [0; ROCE_MAX_HCAS],
            tail_rkey: [0; ROCE_MAX_HCAS],
            sq_psn: [[[0; ROCE_MAX_LANES]; ROCE_MAX_PEERS]; ROCE_MAX_HCAS],
        }
    }
}

impl RoceBlob {
    pub fn to_bytes(&self) -> [u8; ROCE_BLOB_BYTES] {
        // SAFETY: `RoceBlob` is `#[repr(C)]` with no padding bytes (verified by size == 2232).
        unsafe { std::mem::transmute::<RoceBlob, [u8; ROCE_BLOB_BYTES]>(*self) }
    }

    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let arr: [u8; ROCE_BLOB_BYTES] = bytes.try_into().ok()?;
        // SAFETY: Any bit pattern of length `ROCE_BLOB_BYTES` is valid for `RoceBlob`.
        Some(unsafe { std::mem::transmute::<[u8; ROCE_BLOB_BYTES], RoceBlob>(arr) })
    }
}

#[inline]
pub const fn ring_slot(origin: usize, rail: usize, slot: usize) -> usize {
    (origin * ROCE_MAX_RAILS + rail) * RING_WINDOW + slot
}

#[inline]
pub const fn ring_slots(world: usize) -> usize {
    world * ROCE_MAX_RAILS * RING_WINDOW
}

#[inline]
pub const fn ring_inbox_offset(index: usize) -> usize {
    index * std::mem::size_of::<RingMailbox>()
}

#[inline]
pub const fn ring_ack_offset(world: usize, index: usize) -> usize {
    ring_slots(world) * std::mem::size_of::<RingMailbox>() + index * std::mem::size_of::<u64>()
}

#[inline]
pub const fn ring_outgoing_offset(world: usize, index: usize) -> usize {
    ring_slots(world) * (std::mem::size_of::<RingMailbox>() + std::mem::size_of::<u64>())
        + index * std::mem::size_of::<RingDescriptor>()
}

#[inline]
pub const fn ring_bytes(world: usize) -> usize {
    ring_slots(world)
        * (std::mem::size_of::<RingMailbox>()
            + std::mem::size_of::<u64>()
            + std::mem::size_of::<RingDescriptor>())
}

/// Computed pinned-region layout offsets for a RoCE transport geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoceLayout {
    pub recv_off: u64,
    pub flag_off: u64,
    pub send_off: u64,
    pub ctrl_off: u64,
    pub total_bytes: u64,
    pub flag_stride: u64,
    pub slots: u64,
    pub pipe_send_off: u64,
    pub pipe_recv_off: u64,
    pub pipe_flag_off: u64,
    pub shard_cap: u64,
    pub max_chunks: u64,
    pub pipe_bytes: u64,
    pub varlen_recv_off: u64,
    pub varlen_flag_off: u64,
    pub varlen_bytes: u64,
    pub varlen_max_chunks: u64,
}

impl RoceLayout {
    pub fn to_array(&self) -> [u64; 17] {
        [
            self.recv_off,
            self.flag_off,
            self.send_off,
            self.ctrl_off,
            self.total_bytes,
            self.flag_stride,
            self.slots,
            self.pipe_send_off,
            self.pipe_recv_off,
            self.pipe_flag_off,
            self.shard_cap,
            self.max_chunks,
            self.pipe_bytes,
            self.varlen_recv_off,
            self.varlen_flag_off,
            self.varlen_bytes,
            self.varlen_max_chunks,
        ]
    }
}

/// Compute the 17-word pinned-region layout matching GPU kernels for `abi`.
pub fn roce_layout_for_abi(
    abi: RoceSeqAbi,
    world: usize,
    slot_bytes: u64,
    pipe_bytes: u64,
    varlen_bytes: u64,
) -> Option<RoceLayout> {
    if !(2..=ROCE_MAX_PEERS).contains(&world)
        || slot_bytes == 0
        || slot_bytes % 4096 != 0
        || pipe_bytes % 4096 != 0
        || varlen_bytes % 4096 != 0
        || slot_bytes > (1u64 << 40)
        || pipe_bytes > (1u64 << 32)
        || varlen_bytes > (1u64 << 32)
    {
        return None;
    }
    let world_u64 = world as u64;
    let slots_u64 = ROCE_SLOTS as u64;
    let max_rails_u64 = ROCE_MAX_RAILS as u64;
    let recv_bytes = (world_u64 * slots_u64).checked_mul(slot_bytes)?;
    let flag_bytes = (world_u64 * slots_u64 * max_rails_u64).checked_mul(ROCE_FLAG_STRIDE)?;
    let send_bytes = slots_u64.checked_mul(slot_bytes)?;
    let send_off = recv_bytes.checked_add(flag_bytes)?;
    let ctrl_off = send_off.checked_add(send_bytes)?;
    let pipe_send_off = ctrl_off.checked_add(abi.ctrl_bytes())?;

    let shard_packs = (pipe_bytes / 16)
        .checked_add(world_u64 - 1)?
        / world_u64;
    let shard_cap = shard_packs
        .checked_mul(16)?
        .checked_add(4095)?
        / 4096
        * 4096;
    let pipe_recv_off = pipe_send_off.checked_add(pipe_bytes)?;
    let pipe_recv_bytes = world_u64.checked_mul(2)?.checked_mul(shard_cap)?;
    let pipe_flag_off = pipe_recv_off.checked_add(pipe_recv_bytes)?;
    let pipe_flag_bytes = if pipe_bytes == 0 {
        0
    } else {
        2u64 * world_u64 * (ROCE_MAX_CHUNKS as u64) * max_rails_u64 * ROCE_FLAG_STRIDE
    };
    let varlen_recv_off = pipe_flag_off.checked_add(pipe_flag_bytes)?;
    let varlen_recv_bytes = slots_u64.checked_mul(world_u64)?.checked_mul(varlen_bytes)?;
    let varlen_flag_off = varlen_recv_off.checked_add(varlen_recv_bytes)?;
    let varlen_flag_bytes = if varlen_bytes == 0 {
        0
    } else {
        slots_u64 * world_u64 * (ROCE_VARLEN_MAX_CHUNKS as u64) * max_rails_u64 * ROCE_FLAG_STRIDE
    };
    let total_bytes = varlen_flag_off.checked_add(varlen_flag_bytes)?;

    Some(RoceLayout {
        recv_off: 0,
        flag_off: recv_bytes,
        send_off,
        ctrl_off,
        total_bytes,
        flag_stride: ROCE_FLAG_STRIDE,
        slots: slots_u64,
        pipe_send_off,
        pipe_recv_off,
        pipe_flag_off,
        shard_cap,
        max_chunks: ROCE_MAX_CHUNKS as u64,
        pipe_bytes,
        varlen_recv_off,
        varlen_flag_off,
        varlen_bytes,
        varlen_max_chunks: ROCE_VARLEN_MAX_CHUNKS as u64,
    })
}

#[inline]
pub const fn kind_phases(kind: u32) -> u32 {
    match kind {
        KIND_TWOSHOT | KIND_RING_RSAG => PIPE_PHASE_RS | PIPE_PHASE_AG,
        KIND_REDUCE_SCATTER | KIND_RING_RS => PIPE_PHASE_RS,
        KIND_GATHER_SHARDS | KIND_RING_AG => PIPE_PHASE_AG,
        _ => 0,
    }
}

#[inline]
pub const fn kind_1hop(kind: u32) -> bool {
    kind >= KIND_RING_RS && kind <= KIND_RING_RSAG
}

/// Phases of an op of `kind` following `prev` that must wait for every peer's
/// start-of-op credit before posting.
#[inline]
pub const fn credit_phases(prev: u32, kind: u32) -> u32 {
    let prev_p = kind_phases(prev);
    let cur_p = kind_phases(kind);
    if prev_p == 0 || cur_p == 0 {
        return 0;
    }
    if kind_1hop(prev) != kind_1hop(kind) {
        return if (cur_p & PIPE_PHASE_RS) != 0 {
            CREDIT_RS
        } else {
            CREDIT_AG
        };
    }
    let mut need = 0u32;
    if prev_p == PIPE_PHASE_RS && (cur_p & PIPE_PHASE_RS) != 0 {
        need |= CREDIT_RS;
    }
    if (prev_p & PIPE_PHASE_AG) != 0 && cur_p == PIPE_PHASE_AG {
        need |= CREDIT_AG;
    }
    need
}

#[inline]
pub const fn rail_stripe_packs(packs: u32, rail: usize, n_rail: usize) -> u32 {
    let n = n_rail as u32;
    packs / n + if (rail as u32) < (packs % n) { 1 } else { 0 }
}

#[inline]
pub const fn shard_start(world: usize, total: u32, shard: usize) -> u32 {
    ((shard as u64 * total as u64) / world as u64) as u32
}

#[inline]
pub const fn ring_dir_shard_bounds(
    world: usize,
    dir: usize,
    shard: usize,
    total: u32,
) -> (u32, u32) {
    let half_p = total / 2;
    let base = if dir == 0 { 0 } else { half_p };
    let len = if dir == 0 { half_p } else { total - half_p };
    let first = base + ((shard as u64 * len as u64) / world as u64) as u32;
    let end = base + (((shard + 1) as u64 * len as u64) / world as u64) as u32;
    (first, end)
}
