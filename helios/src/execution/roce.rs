/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! RoCEnante's native Rust RDMA transport for cores whose ranks run on separate hosts.
//!
//! A rank's graphs launch RoCE doorbell kernels against a pinned region restored at its recorded
//! address. This side opens the devices of the fabric this host discovered (`roce_fabric`),
//! registers that region, exchanges queue-pair records with every peer, connects each peer's
//! rails, and runs the native Rust posting thread (`roce_proxy`).

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use super::roce_fabric::{Shape, Topology};
use super::roce_proxy::abi::{
    CTRL_ERROR, CTRL_ERROR_HCA, CTRL_ERROR_KIND, CTRL_ERROR_PEER, CTRL15_ERROR,
    CTRL15_ERROR_HCA, CTRL15_ERROR_KIND, CTRL15_ERROR_PEER,
};
use super::roce_proxy::{
    LiveVerbs, ROCE_ABI_VERSION, ROCE_BLOB_BYTES, ROCE_DEFAULT_LANES, RoceProxy, RoceSeqAbi,
    ensure_libibverbs, roce_layout_for_abi,
};
use crate::runtime_core::RoceSpec;
use crate::{ExecutionError, Failure, Result};

/// The highest proxy ABI compiled into this runtime (`16`); legacy cores at
/// ABIs 9, 10, 11, 14 (`RoceSeqAbi::V14U32`) and 15 (`RoceSeqAbi::V15U64`) are also supported.
pub const PROXY_ABI: u32 = ROCE_ABI_VERSION;
/// Default between-frame sequence rollover threshold for legacy 32-bit sequence transports
/// (proxy ABIs 9–14): half of `i32::MAX`, leaving over one billion collectives of headroom.
pub const LEGACY_ROLLOVER_THRESHOLD: u32 = 1 << 30;
/// Reliable queue pairs per rail; cores record no lane count so every rank uses the same count.
const PROXY_LANES: usize = ROCE_DEFAULT_LANES;
/// Error-kind sentinel written after a variable-length all-gather met a byte count it cannot send.
const INVALID_VARLEN_COUNT: u32 = 1;

fn failure(message: impl Into<String>) -> crate::Error {
    ExecutionError::Poisoned(Failure::new(message.into())).into()
}

fn peer_blobs(records: &[Vec<u8>], world: usize, wire_abi: u32) -> Result<Vec<u8>> {
    // Records carry the active core's normalized wire ABI (14 for legacy 32-bit cores, 15 for
    // 64-bit cores); every rank must agree on flag width and queue-pair lane layout before connect.
    let size = ROCE_BLOB_BYTES;
    if records.len() != world {
        return Err(failure(format!(
            "RoCE queue-pair records must cover all {world} ranks, got {}",
            records.len()
        )));
    }
    for (rank, record) in records.iter().enumerate() {
        if record.len() < 4 || record[..4] != wire_abi.to_le_bytes() {
            return Err(failure(format!(
                "RoCE queue-pair record for rank {rank} does not match native proxy ABI {wire_abi}"
            )));
        }
        if record.len() != size + 4 {
            return Err(failure(format!(
                "RoCE queue-pair blob for rank {rank} is {} bytes, expected {size} bytes (all ranks must run matching builds)",
                record.len() - 4
            )));
        }
    }
    Ok(records
        .iter()
        .flat_map(|record| record[4..].iter().copied())
        .collect())
}

/// One rank's connected transport. Dropping it stops the proxy and releases the HCAs; the region
/// itself belongs to the core.
pub struct RoceTransport {
    proxy: RoceProxy<LiveVerbs>,
    spec: RoceSpec,
    seq_abi: RoceSeqAbi,
    topology: Topology,
    // Base pointer of the live control page (`ctrl_off`, 4 KiB for V14U32, 8 KiB for V15U64).
    control: *const u8,
}

// SAFETY: `RoceProxy` manages its worker thread with internal synchronization and `control` points
// to atomic words inside the core's live pinned region.
unsafe impl Send for RoceTransport {}
unsafe impl Sync for RoceTransport {}

impl RoceTransport {
    /// Open the topology's devices and register the restored region.
    ///
    /// # Safety
    /// `spec.region_address` must name `spec.region_bytes` of mapped, locked host memory that the
    /// core restored for this rank and that outlives the transport; no graph may run on it
    /// before `connect` returns.
    pub unsafe fn open(spec: &RoceSpec, topology: &Topology) -> Result<Self> {
        // ABI 9, 10, 11, and 14 share the 32-bit sequence and 4 KiB control-page layout
        // (`RoceSeqAbi::V14U32`, with automatic between-frame rollover). ABI 15 widens
        // sequences, readiness flags, and credits to 64-bit over an 8 KiB control page
        // (`RoceSeqAbi::V15U64`, rollover disabled). ABI 12, 13, and versions above 15 are
        // not accepted.
        let Some(seq_abi) = RoceSeqAbi::from_core_abi(spec.proxy_abi) else {
            return Err(failure(format!(
                "core RoCE kernels use proxy ABI {}, this runtime supports 9, 10, 11, 14, 15, and {PROXY_ABI}",
                spec.proxy_abi
            )));
        };
        let Some(layout) = roce_layout_for_abi(
            seq_abi,
            spec.world,
            spec.slot_bytes,
            spec.pipe_bytes,
            spec.varlen_bytes,
        ) else {
            return Err(failure(
                "core RoCE region differs from the proxy's layout for its geometry",
            ));
        };
        if layout.ctrl_off != spec.ctrl_offset || layout.total_bytes != spec.region_bytes {
            return Err(failure(
                "core RoCE region differs from the proxy's layout for its geometry",
            ));
        }
        topology.shape.validate_serving_world(spec.world)?;
        topology
            .shape
            .validate_serving_collectives(spec.requires_closed_ring_proxy)?;
        if topology.routes.len() != spec.world
            || !(1..=super::roce_fabric::MAX_RAILS).contains(&topology.rails)
        {
            return Err(failure(format!(
                "RoCE topology does not match the core's ranks: {} routes and {} rails for {} ranks",
                topology.routes.len(),
                topology.rails,
                spec.world
            )));
        }
        for (peer, links) in topology.routes.iter().enumerate() {
            let absent = !topology.shape.linked(spec.rank, peer, spec.world);
            if absent != links.is_empty()
                || (!absent && links.len() != topology.rails)
                || links
                    .iter()
                    .any(|(local, _)| *local as usize >= topology.hcas.len())
            {
                return Err(failure(format!(
                    "RoCE topology does not match the core's ranks: rank {} has {} links to rank {peer}, expected {} ({} rails, {} HCAs)",
                    spec.rank,
                    links.len(),
                    if absent { 0 } else { topology.rails },
                    topology.rails,
                    topology.hcas.len()
                )));
            }
        }
        if topology.direct.len() != spec.world {
            return Err(failure(format!(
                "RoCE topology has {} direct-link flags for {} ranks",
                topology.direct.len(),
                spec.world
            )));
        }
        if topology.hairpin_transit.len() != spec.world {
            return Err(failure(format!(
                "RoCE topology has {} hairpin-transit flags for {} ranks",
                topology.hairpin_transit.len(),
                spec.world
            )));
        }
        if !topology.peer_ipv4s.is_empty() {
            if topology.peer_ipv4s.len() != spec.world {
                return Err(failure(format!(
                    "RoCE peer address binding failed: expected peer IPv4 table has {} ranks for world {}",
                    topology.peer_ipv4s.len(),
                    spec.world
                )));
            }
            for (peer, devs) in topology.peer_ipv4s.iter().enumerate() {
                if devs.len() > super::roce_fabric::MAX_DECODED_ENDPOINTS {
                    return Err(failure(format!(
                        "RoCE peer address binding failed: rank {peer} lists {} devices in expected IPv4 table; max is {}",
                        devs.len(),
                        super::roce_fabric::MAX_DECODED_ENDPOINTS
                    )));
                }
            }
        }
        if topology.gid_indices.len() != topology.hcas.len() {
            return Err(failure(format!(
                "RoCE topology has {} GID indices for {} HCAs",
                topology.gid_indices.len(),
                topology.hcas.len()
            )));
        }
        if topology.hcas.iter().any(|name| name.as_bytes().contains(&0)) {
            return Err(failure("RoCE HCA name contains a NUL byte"));
        }
        if spec.region_address == 0 {
            return Err(failure("RoCE transport region address is null"));
        }
        if spec.region_address % u64::from(seq_abi.flag_bytes()) != 0 {
            return Err(failure("RoCE transport region address is misaligned"));
        }
        if let Err(text) = ensure_libibverbs() {
            return Err(failure(format!("RoCE transport setup failed: {text}")));
        }
        let region = spec.region_address as *mut u8;
        // Flags and the control record must start at zero: every rank begins again at sequence 1.
        unsafe { std::ptr::write_bytes(region, 0, spec.region_bytes as usize) };
        let hca_names: Vec<&str> = topology.hcas.iter().map(|s| s.as_str()).collect();
        let gid_indices: Vec<i32> = topology.gid_indices.iter().map(|&g| g as i32).collect();
        let proxy = unsafe {
            if topology.shape == Shape::Star {
                RoceProxy::create_star_with_gids_and_abi(
                    seq_abi,
                    spec.world,
                    spec.rank,
                    0,
                    &hca_names,
                    &gid_indices,
                    topology.traffic_class as i32,
                    PROXY_LANES,
                    region,
                    spec.region_bytes,
                    spec.slot_bytes,
                    spec.pipe_bytes,
                    spec.varlen_bytes,
                )
            } else {
                RoceProxy::create_with_gids_and_abi(
                    seq_abi,
                    spec.world,
                    spec.rank,
                    &hca_names,
                    &gid_indices,
                    topology.traffic_class as i32,
                    PROXY_LANES,
                    region,
                    spec.region_bytes,
                    spec.slot_bytes,
                    spec.pipe_bytes,
                    spec.varlen_bytes,
                )
            }
        }
        .map_err(|text| failure(format!("RoCE transport setup failed: {text}")))?;

        if !topology.peer_ipv4s.is_empty() {
            proxy
                .set_expected_peer_ipv4s(&topology.peer_ipv4s)
                .map_err(|message| failure(format!("RoCE peer address binding failed: {message}")))?;
        }
        let setup_res = match topology.shape {
            Shape::Mesh => Ok(()),
            Shape::Star => proxy.enable_star(0),
            Shape::HairpinRing | Shape::HairpinChain => {
                let transit = hairpin_transit_mask(topology, spec.rank);
                proxy.set_hairpin_peers(&transit)
            }
            Shape::Ring => proxy.enable_ring(),
            Shape::Chain => proxy.enable_ring_open(),
        };
        if let Err(message) = setup_res {
            return Err(failure(format!("RoCE ring setup failed: {message}")));
        }
        Ok(Self {
            proxy,
            spec: spec.clone(),
            seq_abi,
            topology: topology.clone(),
            control: (spec.region_address + spec.ctrl_offset) as *const u8,
        })
    }

    pub fn spec(&self) -> &RoceSpec {
        &self.spec
    }

    pub fn topology(&self) -> &Topology {
        &self.topology
    }

    /// This rank's queue-pair record, sent to every peer.
    pub fn local_record(&self) -> Result<Vec<u8>> {
        let record = self
            .proxy
            .local_blob()
            .map_err(|_| failure("RoCE queue-pair record does not fit its buffer"))?;
        let mut versioned = Vec::with_capacity(record.len() + 4);
        versioned.extend_from_slice(&self.seq_abi.wire_abi().to_le_bytes());
        versioned.extend_from_slice(&record);
        Ok(versioned)
    }

    /// Connect every peer's rails from all ranks' records, in rank order, and start posting.
    pub fn connect(&mut self, records: &[Vec<u8>]) -> Result<()> {
        let joined = peer_blobs(records, self.spec.world, self.seq_abi.wire_abi())?;
        let rails = self.topology.rails;
        let mut routes = Vec::with_capacity(self.spec.world * rails * 2);
        for (peer, links) in self.topology.routes.iter().enumerate() {
            for rail in 0..rails {
                let (local, remote) =
                    if !self.topology.shape.linked(self.spec.rank, peer, self.spec.world) {
                        (0, 0)
                    } else {
                        links[rail]
                    };
                routes.push(local as i32);
                routes.push(remote as i32);
            }
        }
        self.proxy
            .connect(&joined, &routes, rails)
            .map_err(|err| failure(format!("RoCE queue-pair connect failed: {err}")))?;
        self.proxy
            .start()
            .map_err(|err| failure(format!("RoCE proxy thread failed to start: {err}")))?;
        Ok(())
    }
}

impl super::manifest::CollectiveTransport for RoceTransport {
    /// Fast, data-race-free check safe while a GPU frame is still running: inspects only the CPU
    /// proxy failure flag without reading GPU-written control words.
    fn check_running(&self) -> Result<()> {
        if self.proxy.failed() {
            return Err(failure(format!(
                "RoCE proxy failed: {}",
                self.proxy.error()
            )));
        }
        Ok(())
    }

    /// Fail when the proxy stopped or a kernel's peer wait timed out; a frame that completed after
    /// either carries no trustworthy collective result.
    fn health(&self) -> Result<()> {
        self.check_running()?;
        // SAFETY: `self.control` points to the live control page (`ctrl_bytes` wide,
        // `seq_abi.flag_bytes()`-aligned).
        unsafe { check_control(self.seq_abi, self.spec.rank, self.control) }
    }

    /// True when this legacy 32-bit sequence transport (proxy ABIs 9, 10, 11, and 14) has a
    /// nonzero device counters region and its CPU-tracked proxy sequence has reached the
    /// between-frame rollover threshold. Always `false` for 64-bit ABI 15 transports. Reads only
    /// CPU proxy state (never GPU-written control words).
    fn needs_rollover(&self) -> bool {
        if !matches!(self.seq_abi, RoceSeqAbi::V14U32) || self.counters_region().is_none() {
            return false;
        }
        legacy_needs_rollover(
            self.seq_abi,
            self.proxy.last_seq(),
            LEGACY_ROLLOVER_THRESHOLD,
        )
    }

    /// Device address and byte length of the collective counters buffer reset during rollover.
    fn counters_region(&self) -> Option<(u64, usize)> {
        counters_region_for(&self.spec)
    }

    /// Stop the proxy worker thread and drain all in-flight RDMA writes and relay mailboxes.
    fn pause_and_drain(&self) -> Result<()> {
        self.proxy
            .pause_and_drain()
            .map_err(|err| failure(format!("RoCE proxy pause failed: {err}")))
    }

    /// Zero host control and flag regions, reset sequence tracking, and restart the proxy thread.
    fn reset_and_resume(&self) -> Result<()> {
        self.proxy
            .reset_and_resume()
            .map_err(|err| failure(format!("RoCE proxy reset failed: {err}")))
    }
}

#[inline]
fn legacy_needs_rollover(seq_abi: RoceSeqAbi, seq: u64, threshold: u32) -> bool {
    matches!(seq_abi, RoceSeqAbi::V14U32) && threshold > 0 && seq >= u64::from(threshold)
}

#[inline]
fn counters_region_for(spec: &RoceSpec) -> Option<(u64, usize)> {
    if spec.counters_address == 0 || spec.counters_bytes == 0 {
        return None;
    }
    usize::try_from(spec.counters_bytes)
        .ok()
        .map(|bytes| (spec.counters_address, bytes))
}

/// Inspect the GPU-written error fields on the live control page.
///
/// # Safety
/// `control` must be `seq_abi.flag_bytes()`-aligned and valid for reads across `seq_abi.ctrl_bytes()` bytes.
unsafe fn check_control(seq_abi: RoceSeqAbi, rank: usize, control: *const u8) -> Result<()> {
    let (sequence, error_peer, error_hca, error_kind) = match seq_abi {
        RoceSeqAbi::V14U32 => unsafe {
            let seq = (&*(control.add(CTRL_ERROR * 4) as *const AtomicU32))
                .load(Ordering::Acquire) as u64;
            let peer = (&*(control.add(CTRL_ERROR_PEER * 4) as *const AtomicU32))
                .load(Ordering::Relaxed);
            let hca = (&*(control.add(CTRL_ERROR_HCA * 4) as *const AtomicU32))
                .load(Ordering::Relaxed);
            let kind = (&*(control.add(CTRL_ERROR_KIND * 4) as *const AtomicU32))
                .load(Ordering::Relaxed);
            (seq, peer, hca, kind)
        },
        RoceSeqAbi::V15U64 | RoceSeqAbi::V16U64 => unsafe {
            let seq = (&*(control.add(CTRL15_ERROR) as *const AtomicU64)).load(Ordering::Acquire);
            let peer =
                (&*(control.add(CTRL15_ERROR_PEER) as *const AtomicU32)).load(Ordering::Relaxed);
            let hca =
                (&*(control.add(CTRL15_ERROR_HCA) as *const AtomicU32)).load(Ordering::Relaxed);
            let kind =
                (&*(control.add(CTRL15_ERROR_KIND) as *const AtomicU32)).load(Ordering::Relaxed);
            (seq, peer, hca, kind)
        },
    };
    if sequence != 0 && error_kind == INVALID_VARLEN_COUNT {
        return Err(failure(format!(
            "RoCE variable-length all-gather at sequence {sequence} received an unusable \
             byte count for rank {error_peer}; every rank stopped before sending, and the \
             transport is poisoned",
        )));
    }
    if sequence != 0 {
        return Err(failure(format!(
            "RoCE collective on rank {rank} timed out waiting for rank {error_peer}, HCA \
             {error_hca}, at sequence {sequence}; the transport is poisoned",
        )));
    }
    Ok(())
}

fn hairpin_transit_mask(topology: &Topology, rank: usize) -> Vec<u8> {
    if !topology.shape.is_hairpin() {
        return vec![0; topology.hairpin_transit.len()];
    }
    topology
        .hairpin_transit
        .iter()
        .enumerate()
        .map(|(peer, &transit)| u8::from(peer != rank && transit))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::super::roce_proxy::ROCE_ABI_VERSION_V14;
    use super::*;

    fn specification_for_abi(proxy_abi: u32) -> (Vec<u8>, RoceSpec, Topology) {
        let seq_abi = RoceSeqAbi::from_core_abi(proxy_abi).unwrap();
        let layout = roce_layout_for_abi(seq_abi, 4, 4096, 4096, 4096).unwrap();
        let mut region = vec![0x5a; layout.total_bytes as usize];
        let spec = RoceSpec {
            proxy_abi,
            world: 4,
            rank: 0,
            region_address: region.as_mut_ptr() as u64,
            region_bytes: layout.total_bytes,
            counters_address: 0,
            counters_bytes: 0,
            slot_bytes: 4096,
            pipe_bytes: 4096,
            varlen_bytes: 4096,
            ctrl_offset: layout.ctrl_off,
            requires_closed_ring_proxy: false,
        };
        let topology = Topology {
            hcas: vec!["rail0".into(), "rail1".into()],
            gid_indices: vec![3, 3],
            traffic_class: 0,
            rails: 2,
            routes: vec![vec![], vec![(0, 0), (1, 1)], vec![], vec![(0, 0), (1, 1)]],
            direct: vec![false; 4],
            hairpin_transit: vec![false; 4],
            peer_ipv4s: vec![vec![]; 4],
            shape: Shape::Ring,
            links: super::super::roce_fabric::Links::All,
        };
        (region, spec, topology)
    }

    fn specification() -> (Vec<u8>, RoceSpec, Topology) {
        specification_for_abi(PROXY_ABI)
    }

    #[test]
    fn native_proxy_abi_matches_core_contract() {
        assert_eq!(ROCE_ABI_VERSION, PROXY_ABI);
        assert_eq!(PROXY_ABI, 16);
        assert_eq!(
            super::super::roce_proxy::ROCE_ABI_VERSION_V15,
            15
        );
        assert_eq!(ROCE_ABI_VERSION_V14, 14);
    }

    #[test]
    fn compatible_core_abis_still_validate_the_captured_region() {
        let (region14, spec14, topology) = specification_for_abi(14);
        let (region15, spec15, _) = specification_for_abi(15);

        for abi in [8, 9, 10, 11, 12, 13, 14, 15, 16, 17] {
            let (base_region, mut spec) = if matches!(abi, 15 | 16) {
                (&region15, spec15.clone())
            } else {
                (&region14, spec14.clone())
            };
            spec.proxy_abi = abi;
            spec.ctrl_offset += 128;
            let error = unsafe { RoceTransport::open(&spec, &topology) }
                .err()
                .expect("invalid layout must fail")
                .to_string();
            assert!(
                error.contains(if matches!(abi, 9 | 10 | 11 | 14 | 15 | 16) {
                    "region differs"
                } else {
                    "proxy ABI"
                }),
                "ABI {abi}: {error}"
            );
            assert!(base_region.iter().all(|byte| *byte == 0x5a));
        }

        // Cross-ABI layout mismatch: ABI 15 core with ABI 14 4 KiB layout and ABI 14 core with
        // ABI 15 8 KiB layout must both fail preflight before touching the region.
        let mut abi15_with_v14_layout = spec14.clone();
        abi15_with_v14_layout.proxy_abi = 15;
        let err = unsafe { RoceTransport::open(&abi15_with_v14_layout, &topology) }
            .err()
            .expect("ABI 15 core with V14 layout must fail")
            .to_string();
        assert!(err.contains("region differs"), "{err}");
        assert!(region14.iter().all(|byte| *byte == 0x5a));

        let mut abi14_with_v15_layout = spec15.clone();
        abi14_with_v15_layout.proxy_abi = 14;
        let err = unsafe { RoceTransport::open(&abi14_with_v15_layout, &topology) }
            .err()
            .expect("ABI 14 core with V15 layout must fail")
            .to_string();
        assert!(err.contains("region differs"), "{err}");
        assert!(region15.iter().all(|byte| *byte == 0x5a));

        // Valid ABI 9/10/11/14 (4 KiB layout) and ABI 15 (8 KiB layout) pass ABI + layout
        // validation and proceed to the null-address check without modifying memory.
        for abi in [9, 10, 11, 14, 15] {
            let (_, mut spec, topo) = specification_for_abi(abi);
            spec.region_address = 0;
            let err = unsafe { RoceTransport::open(&spec, &topo) }
                .err()
                .expect("null address must fail after ABI and layout checks")
                .to_string();
            assert!(
                err.contains("region address is null"),
                "ABI {abi} should pass layout validation: {err}"
            );
        }
    }

    #[test]
    fn closed_ring_collective_core_rejected_for_hairpin_and_allowed_for_ring_proxy_at_same_abi() {
        let (region, mut spec, mut topology) = specification();
        assert_eq!(spec.proxy_abi, PROXY_ABI);
        spec.requires_closed_ring_proxy = true;

        for (shape, routes) in [
            (
                Shape::HairpinRing,
                vec![
                    vec![],
                    vec![(0, 0), (1, 1)],
                    vec![(0, 0), (1, 1)],
                    vec![(0, 0), (1, 1)],
                ],
            ),
            (
                Shape::HairpinChain,
                vec![
                    vec![],
                    vec![(0, 0), (1, 1)],
                    vec![(0, 0), (1, 1)],
                    vec![(0, 0), (1, 1)],
                ],
            ),
            (
                Shape::Mesh,
                vec![
                    vec![],
                    vec![(0, 0), (1, 1)],
                    vec![(0, 0), (1, 1)],
                    vec![(0, 0), (1, 1)],
                ],
            ),
            (
                Shape::Chain,
                vec![vec![], vec![(0, 0), (1, 1)], vec![], vec![]],
            ),
        ] {
            let mut topo = topology.clone();
            topo.shape = shape;
            topo.routes = routes;
            let err = unsafe { RoceTransport::open(&spec, &topo) }
                .err()
                .expect("closed-ring core must not open without CPU ring proxy")
                .to_string();
            assert!(
                err.contains("--roce-ring --roce-proxy"),
                "{shape:?}: {err}"
            );
            assert!(region.iter().all(|byte| *byte == 0x5a));
        }

        let mut ring_spec = spec.clone();
        ring_spec.region_address = 0;
        let err = unsafe { RoceTransport::open(&ring_spec, &topology) }
            .err()
            .expect("null address must fail after collective check")
            .to_string();
        assert!(err.contains("region address is null"), "{err}");

        let mut mesh_spec = spec;
        mesh_spec.requires_closed_ring_proxy = false;
        mesh_spec.region_address = 0;
        topology.shape = Shape::HairpinRing;
        topology.routes = vec![
            vec![],
            vec![(0, 0), (1, 1)],
            vec![(0, 0), (1, 1)],
            vec![(0, 0), (1, 1)],
        ];
        let err = unsafe { RoceTransport::open(&mesh_spec, &topology) }
            .err()
            .expect("null address must fail after collective check")
            .to_string();
        assert!(err.contains("region address is null"), "{err}");
    }

    #[test]
    fn peer_records_require_one_native_ring_protocol() {
        let size = ROCE_BLOB_BYTES;
        assert_eq!(size, 2232);
        let record = |abi: u32, value: u8| {
            let mut bytes = abi.to_le_bytes().to_vec();
            bytes.extend(vec![value; size]);
            bytes
        };
        for wire_abi in [ROCE_ABI_VERSION_V14, PROXY_ABI] {
            let records = vec![record(wire_abi, 0x12), record(wire_abi, 0x34)];
            let expected = [vec![0x12; size], vec![0x34; size]].concat();
            assert_eq!(peer_blobs(&records, 2, wire_abi).unwrap(), expected);
            assert!(peer_blobs(&records, 3, wire_abi).is_err());
            let mut legacy = records.clone();
            legacy[1].truncate(4 + 1176);
            let err = peer_blobs(&legacy, 2, wire_abi).unwrap_err().to_string();
            assert!(err.contains("1176 bytes, expected 2232 bytes"), "{err}");
            let mut foreign = records.clone();
            foreign[1] = record(9, 0x34);
            let err = peer_blobs(&foreign, 2, wire_abi).unwrap_err().to_string();
            assert!(err.contains("native proxy ABI"), "{err}");
            let mut unversioned = records.clone();
            unversioned[1] = vec![0; size];
            assert!(peer_blobs(&unversioned, 2, wire_abi).is_err());
            let mut truncated = records;
            truncated[1].truncate(3);
            assert!(peer_blobs(&truncated, 2, wire_abi).is_err());
        }

        // Cross-rank ABI 14 vs ABI 15 mismatch must be rejected before connecting.
        let mixed = vec![
            record(ROCE_ABI_VERSION_V14, 0x12),
            record(PROXY_ABI, 0x34),
        ];
        assert!(peer_blobs(&mixed, 2, ROCE_ABI_VERSION_V14).is_err());
        assert!(peer_blobs(&mixed, 2, PROXY_ABI).is_err());
    }

    #[test]
    fn rejects_incompatible_core_and_routes_before_modifying_region() {
        let (region, spec, topology) = specification();
        for case in 0..15 {
            let mut spec = spec.clone();
            let mut topology = topology.clone();
            match case {
                0 => spec.proxy_abi += 1,
                1 => spec.ctrl_offset += 128,
                2 => spec.region_bytes -= 128,
                3 => {
                    topology.routes.pop();
                }
                4 => topology.rails = 0,
                5 => topology.rails = 3,
                6 => topology.routes[0] = vec![(0, 0), (1, 1)],
                7 => topology.routes[1].clear(),
                8 => topology.routes[2] = vec![(0, 0), (1, 1)],
                9 => topology.routes[3][1].0 = 2,
                10 => {
                    topology.gid_indices.pop();
                }
                11 => {
                    topology.direct.pop();
                }
                12 => {
                    topology.hairpin_transit.pop();
                }
                13 => {
                    topology.peer_ipv4s.pop();
                }
                14 => {
                    topology.peer_ipv4s[1] =
                        vec![None; super::super::roce_fabric::MAX_DECODED_ENDPOINTS + 1];
                }
                _ => unreachable!(),
            }
            let result = unsafe { RoceTransport::open(&spec, &topology) };
            assert!(
                result.is_err(),
                "invalid transport case {case} passed preflight"
            );
            assert!(region.iter().all(|byte| *byte == 0x5a));
        }

        // Five-endpoint peer records (e.g., four active rail NICs plus one orphan NIC) pass
        // `peer_ipv4s` preflight without triggering an address-binding error.
        let mut five_ep_spec = spec;
        five_ep_spec.region_address = 0;
        let mut five_ep_topology = topology;
        five_ep_topology.peer_ipv4s[1] = vec![None; 5];
        let err = unsafe { RoceTransport::open(&five_ep_spec, &five_ep_topology) }
            .err()
            .expect("null address must fail after peer_ipv4s preflight")
            .to_string();
        assert!(err.contains("region address is null"), "{err}");
    }

    #[test]
    fn hairpin_open_rejects_more_than_four_ranks_before_modifying_region() {
        let layout = roce_layout_for_abi(RoceSeqAbi::V15U64, 6, 4096, 4096, 4096).unwrap();
        let mut region = vec![0x5a; layout.total_bytes as usize];
        let spec = RoceSpec {
            proxy_abi: PROXY_ABI,
            world: 6,
            rank: 0,
            region_address: region.as_mut_ptr() as u64,
            region_bytes: layout.total_bytes,
            counters_address: 0,
            counters_bytes: 0,
            slot_bytes: 4096,
            pipe_bytes: 4096,
            varlen_bytes: 4096,
            ctrl_offset: layout.ctrl_off,
            requires_closed_ring_proxy: false,
        };
        let full_routes = vec![
            vec![],
            vec![(0, 0), (1, 1)],
            vec![(0, 0), (1, 1)],
            vec![(0, 0), (1, 1)],
            vec![(0, 0), (1, 1)],
            vec![(0, 0), (1, 1)],
        ];
        for shape in [Shape::HairpinRing, Shape::HairpinChain] {
            let topology = Topology {
                hcas: vec!["rail0".into(), "rail1".into()],
                gid_indices: vec![3, 3],
                traffic_class: 0,
                rails: 2,
                routes: full_routes.clone(),
                direct: vec![false; 6],
                hairpin_transit: vec![false, false, true, true, true, false],
                peer_ipv4s: vec![vec![]; 6],
                shape,
                links: super::super::roce_fabric::Links::All,
            };
            let err = unsafe { RoceTransport::open(&spec, &topology) }
                .err()
                .expect("6-rank hairpin transport must be rejected")
                .to_string();
            assert!(err.contains("at most 4 ranks"), "{shape:?}: {err}");
            assert!(err.contains("--roce-proxy"), "{shape:?}: {err}");
            assert!(region.iter().all(|byte| *byte == 0x5a));
        }

        let mut ring_spec = spec;
        ring_spec.region_address = 0;
        let ring_topology = Topology {
            hcas: vec!["rail0".into(), "rail1".into()],
            gid_indices: vec![3, 3],
            traffic_class: 0,
            rails: 2,
            routes: vec![
                vec![],
                vec![(0, 0), (1, 1)],
                vec![],
                vec![],
                vec![],
                vec![(0, 0), (1, 1)],
            ],
            direct: vec![false; 6],
            hairpin_transit: vec![false; 6],
            peer_ipv4s: vec![vec![]; 6],
            shape: Shape::Ring,
            links: super::super::roce_fabric::Links::All,
        };
        let err = unsafe { RoceTransport::open(&ring_spec, &ring_topology) }
            .err()
            .expect("null address must fail after world validation")
            .to_string();
        assert!(err.contains("region address is null"), "{err}");
    }

    #[test]
    fn control_errors_stay_poisoned_across_health_checks() {
        // Legacy ABI 14 control page (u32 error words at offsets 8, 12, 24, 28).
        let words14: [AtomicU32; 16] = std::array::from_fn(|_| AtomicU32::new(0));
        let ptr14 = words14.as_ptr().cast::<u8>();
        unsafe { check_control(RoceSeqAbi::V14U32, 2, ptr14).unwrap() };
        words14[CTRL_ERROR_PEER].store(1, Ordering::Relaxed);
        words14[CTRL_ERROR_HCA].store(1, Ordering::Relaxed);
        words14[CTRL_ERROR_KIND].store(INVALID_VARLEN_COUNT, Ordering::Relaxed);
        unsafe { check_control(RoceSeqAbi::V14U32, 2, ptr14).unwrap() };
        words14[CTRL_ERROR].store(37, Ordering::Release);
        let error = unsafe { check_control(RoceSeqAbi::V14U32, 2, ptr14) }
            .unwrap_err()
            .to_string();
        assert!(error.contains("variable-length all-gather at sequence 37"));
        assert!(error.contains("rank 1"));
        assert!(error.contains("transport is poisoned"));
        words14[CTRL_ERROR_KIND].store(0, Ordering::Relaxed);
        let error = unsafe { check_control(RoceSeqAbi::V14U32, 2, ptr14) }
            .unwrap_err()
            .to_string();
        assert!(error.contains("rank 2 timed out waiting for rank 1, HCA 1"));
        assert!(error.contains("sequence 37"));
        assert!(error.contains("transport is poisoned"));
        assert!(unsafe { check_control(RoceSeqAbi::V14U32, 2, ptr14) }.is_err());

        // ABI 15 control page (u64 CTRL15_ERROR at 0x08, u32 diagnostics at 0x30/0x34/0x38).
        let mut page15 = vec![0u64; 1024];
        let ptr15 = page15.as_mut_ptr().cast::<u8>();
        unsafe { check_control(RoceSeqAbi::V15U64, 3, ptr15).unwrap() };
        let big_seq: u64 = (1u64 << 32) + 42;
        unsafe {
            (&*(ptr15.add(CTRL15_ERROR_PEER) as *const AtomicU32)).store(2, Ordering::Relaxed);
            (&*(ptr15.add(CTRL15_ERROR_HCA) as *const AtomicU32)).store(1, Ordering::Relaxed);
            (&*(ptr15.add(CTRL15_ERROR_KIND) as *const AtomicU32))
                .store(INVALID_VARLEN_COUNT, Ordering::Relaxed);
            check_control(RoceSeqAbi::V15U64, 3, ptr15).unwrap();
            (&*(ptr15.add(CTRL15_ERROR) as *const AtomicU64)).store(big_seq, Ordering::Release);
        }
        let error = unsafe { check_control(RoceSeqAbi::V15U64, 3, ptr15) }
            .unwrap_err()
            .to_string();
        assert!(error.contains(&format!("variable-length all-gather at sequence {big_seq}")), "{error}");
        assert!(error.contains("rank 2"), "{error}");
        assert!(error.contains("transport is poisoned"), "{error}");

        unsafe {
            (&*(ptr15.add(CTRL15_ERROR_KIND) as *const AtomicU32)).store(0, Ordering::Relaxed);
        }
        let error = unsafe { check_control(RoceSeqAbi::V15U64, 3, ptr15) }
            .unwrap_err()
            .to_string();
        assert!(error.contains("rank 3 timed out waiting for rank 2, HCA 1"), "{error}");
        assert!(error.contains(&format!("sequence {big_seq}")), "{error}");
        assert!(error.contains("transport is poisoned"), "{error}");
        assert!(unsafe { check_control(RoceSeqAbi::V15U64, 3, ptr15) }.is_err());
    }

    #[test]
    fn lazy_libibverbs_loader_resolves_symbols_or_reports_install_hint() {
        if let Err(text) = ensure_libibverbs() {
            assert!(
                text.contains("libibverbs.so.1") && text.contains("libibverbs1"),
                "unexpected dlopen error: {text}"
            );
        }
    }

    #[test]
    fn roce_create_with_gids_rejects_mismatched_and_out_of_range_gid_indices() {
        let (mut region, spec, _) = specification();
        let names = ["rail0", "rail1"];

        let err = unsafe {
            RoceProxy::create_with_gids(
                spec.world,
                spec.rank,
                &names,
                &[],
                0,
                PROXY_LANES,
                region.as_mut_ptr(),
                spec.region_bytes,
                spec.slot_bytes,
                spec.pipe_bytes,
                spec.varlen_bytes,
            )
        }
        .err()
        .expect("empty gid_indices must fail");
        assert!(err.contains("invalid roce runtime geometry"), "{err}");

        for bad in [-1, 256] {
            let err = unsafe {
                RoceProxy::create_with_gids(
                    spec.world,
                    spec.rank,
                    &names,
                    &[3, bad],
                    0,
                    PROXY_LANES,
                    region.as_mut_ptr(),
                    spec.region_bytes,
                    spec.slot_bytes,
                    spec.pipe_bytes,
                    spec.varlen_bytes,
                )
            }
            .err()
            .expect("out-of-range gid must fail");
            assert!(
                err.contains(&format!("invalid roce gid index {bad} for HCA 1")),
                "{err}"
            );
        }
    }

    #[test]
    fn hairpin_transit_mask_paces_only_multihop_peers() {
        use super::super::roce_fabric::{Endpoint, Fabric, Links};

        let endpoint = |name: &str, address: &str| {
            let (ip, prefix) = address.split_once('/').unwrap();
            Endpoint {
                name: name.into(),
                ipv4: Some((ip.parse().unwrap(), prefix.parse().unwrap())),
                ..Default::default()
            }
        };
        let topology_for =
            |endpoints: &[Vec<Endpoint>], rank: usize, shape: Shape, links: Links| {
                let fabric = Fabric {
                    gid_indices: vec![3; endpoints[rank].len()],
                    traffic_class: 0,
                    endpoints: endpoints[rank].clone(),
                };
                fabric.topology(endpoints, rank, shape, links).unwrap()
            };

        let ring4: Vec<Vec<Endpoint>> = (0..4)
            .map(|rank| {
                let prev = (rank + 3) % 4;
                vec![
                    endpoint("cw0", &format!("10.{}.0.1/30", rank + 1)),
                    endpoint("cw1", &format!("10.{}.1.1/30", rank + 1)),
                    endpoint("ccw0", &format!("10.{}.0.2/30", prev + 1)),
                    endpoint("ccw1", &format!("10.{}.1.2/30", prev + 1)),
                ]
            })
            .collect();
        let topo = topology_for(&ring4, 1, Shape::HairpinRing, Links::All);
        assert_eq!(hairpin_transit_mask(&topo, 1), vec![0, 0, 0, 1]);

        let ring2 = vec![
            vec![
                endpoint("d0", "10.1.0.1/30"),
                endpoint("d1", "10.1.1.1/30"),
            ],
            vec![
                endpoint("d0", "10.1.0.2/30"),
                endpoint("d1", "10.1.1.2/30"),
            ],
        ];
        let topo = topology_for(&ring2, 0, Shape::HairpinRing, Links::All);
        assert_eq!(hairpin_transit_mask(&topo, 0), vec![0, 0]);

        let chain4 = vec![
            vec![
                endpoint("r0", "10.1.0.1/30"),
                endpoint("r1", "10.1.1.1/30"),
            ],
            vec![
                endpoint("l0", "10.1.0.2/30"),
                endpoint("l1", "10.1.1.2/30"),
                endpoint("r0", "10.2.0.1/30"),
                endpoint("r1", "10.2.1.1/30"),
            ],
            vec![
                endpoint("l0", "10.2.0.2/30"),
                endpoint("l1", "10.2.1.2/30"),
                endpoint("r0", "10.3.0.1/30"),
                endpoint("r1", "10.3.1.1/30"),
            ],
            vec![
                endpoint("l0", "10.3.0.2/30"),
                endpoint("l1", "10.3.1.2/30"),
            ],
        ];
        let topo = topology_for(&chain4, 0, Shape::HairpinChain, Links::All);
        assert_eq!(hairpin_transit_mask(&topo, 0), vec![0, 0, 1, 1]);
        let topo = topology_for(&chain4, 1, Shape::HairpinChain, Links::All);
        assert_eq!(hairpin_transit_mask(&topo, 1), vec![0, 0, 0, 1]);

        let switched4: Vec<Vec<Endpoint>> = (0..4)
            .map(|rank| {
                vec![
                    endpoint("f0", &format!("10.1.0.{}/24", rank + 1)),
                    endpoint("f1", &format!("10.2.0.{}/24", rank + 1)),
                ]
            })
            .collect();
        for shape in [Shape::HairpinRing, Shape::HairpinChain] {
            for links in [Links::All, Links::Shared] {
                let topo = topology_for(&switched4, 0, shape, links);
                assert_eq!(
                    hairpin_transit_mask(&topo, 0),
                    vec![0, 0, 0, 0],
                    "{shape:?} {links:?}"
                );
            }
        }
    }

    #[test]
    fn legacy_rollover_threshold_and_counters_region_follow_abi_contract() {
        assert_eq!(LEGACY_ROLLOVER_THRESHOLD, 1 << 30);
        for abi in [9, 10, 11, 14] {
            let seq_abi = RoceSeqAbi::from_core_abi(abi).unwrap();
            assert_eq!(seq_abi, RoceSeqAbi::V14U32);
            assert!(!legacy_needs_rollover(
                seq_abi,
                u64::from(LEGACY_ROLLOVER_THRESHOLD - 1),
                LEGACY_ROLLOVER_THRESHOLD
            ));
            assert!(legacy_needs_rollover(
                seq_abi,
                u64::from(LEGACY_ROLLOVER_THRESHOLD),
                LEGACY_ROLLOVER_THRESHOLD
            ));
            assert!(legacy_needs_rollover(
                seq_abi,
                u64::from(LEGACY_ROLLOVER_THRESHOLD + 5),
                LEGACY_ROLLOVER_THRESHOLD
            ));
            assert!(!legacy_needs_rollover(seq_abi, 10, 0));
        }
        assert_eq!(RoceSeqAbi::from_core_abi(15), Some(RoceSeqAbi::V15U64));
        for seq in [
            u64::from(LEGACY_ROLLOVER_THRESHOLD),
            u64::from(u32::MAX),
            (1u64 << 40) + 7,
        ] {
            assert!(!legacy_needs_rollover(
                RoceSeqAbi::V15U64,
                seq,
                LEGACY_ROLLOVER_THRESHOLD
            ));
            assert!(!legacy_needs_rollover(RoceSeqAbi::V15U64, seq, 1));
        }

        let (_region, mut spec, _topology) = specification();
        assert_eq!(counters_region_for(&spec), None);
        spec.counters_address = 0x7f00_0000;
        assert_eq!(counters_region_for(&spec), None);
        spec.counters_bytes = 4096;
        assert_eq!(counters_region_for(&spec), Some((0x7f00_0000, 4096)));
        spec.counters_address = 0;
        assert_eq!(counters_region_for(&spec), None);
    }

    #[test]
    fn misaligned_region_address_is_rejected_before_modifying_region() {
        for (abi, offsets) in [(14u32, &[1u64, 2, 3][..]), (15u32, &[1u64, 2, 4, 6][..])] {
            let (region, base_spec, topology) = specification_for_abi(abi);
            assert_eq!(base_spec.region_address % 8, 0);
            for &offset in offsets {
                let mut spec = base_spec.clone();
                spec.region_address += offset;
                let err = unsafe { RoceTransport::open(&spec, &topology) }
                    .err()
                    .expect("misaligned region_address must fail")
                    .to_string();
                assert!(
                    err.contains("misaligned"),
                    "ABI {abi} offset +{offset}: {err}"
                );
                assert!(region.iter().all(|byte| *byte == 0x5a));
            }
        }
    }
}
