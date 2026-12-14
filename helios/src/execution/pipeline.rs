/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Two-stage pipeline execution pairing two local rank groups over authenticated TCP.
//!
//! Stage B (downstream) owns the sole scheduler and HTTP server and wraps its local rank executor
//! in [`StageClient`]. Stage A (upstream) runs a local rank executor driven by [`serve_upstream`]
//! instead of starting an HTTP server. While B runs a prefill that needs no feedback, A can
//! run the next prefill. Decode waits for B to publish the previous sample for each slot
//! to `pipeline_pending`. Disjoint decode batches can overlap when enabled. Each rank group
//! executes its frames in order.

#[cfg(feature = "server")]
mod mirror;
#[cfg(feature = "server")]
pub(crate) use mirror::PeerStoreSample;
pub(crate) mod numa;
pub(crate) mod p2p;
pub(crate) mod protocol;
#[cfg(feature = "roce")]
pub(crate) mod rdma;
pub(crate) mod transport;

#[cfg(test)]
mod tests;

pub(crate) use numa::BoundaryBuffer;

use crate::offload::PeerGraphLeases;
use std::cell::RefCell;
use std::collections::{HashSet, VecDeque};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crate::cache::{Fence, PageId};
use crate::execution::{
    CompletionRecord, ExecutionManifest, FrameCompletion, GraphExecutor, GraphKind, Upload,
};
use crate::{Error, ExecutionError, Failure, Result, Shutdown};

use protocol::{
    HANDSHAKE_TIMEOUT, MAX_MIGRATE_PAIRS, STEP_TIMEOUT, StageChannel, StageSummary, TAG_DRAIN_REQ,
    TAG_MIGRATE_KV_REQ, TAG_STEP_REQ, decode_and_validate_step_header, decode_drain_request,
    decode_migrate_kv_request, io_err, stage_err,
};

pub use protocol::{
    DEFAULT_STAGE_P2P_MIN_BYTES, DEFAULT_STAGE_RDMA_MIN_BYTES, MAX_BOUNDARY_BYTES,
    PIPELINE_IN_PREFIX, PIPELINE_OUT_PREFIX, PIPELINE_PENDING_BUFFER, StageMetadata,
    StageP2pConfig, StageRdmaConfig, StageRdmaMode, StageRole, StageSecret,
    has_pipeline_bindings, is_allowed_stage_ip, is_boundary_graph_kind, is_pipeline_buffer_name,
    is_supported_pipeline_graph_kind, parse_stage_addr, parse_stage_addrs,
};

const ACCEPT_POLL_INTERVAL: Duration = Duration::from_millis(50);
const POLL_SPIN_WINDOW: Duration = Duration::from_micros(500);
const POLL_SLEEP_INTERVAL: Duration = Duration::from_micros(50);

/// Configuration for upstream stage A (`--stage-listen`).
#[derive(Clone, Debug)]
pub struct StageUpstreamConfig {
    pub listen_addr: SocketAddr,
    /// Optional extra TCP rail listeners (in addition to `listen_addr`).
    pub extra_listen_addrs: Vec<SocketAddr>,
    pub rdma: StageRdmaConfig,
    pub secret: StageSecret,
    pub metadata: StageMetadata,
}

/// Configuration for downstream stage B (`--stage-connect`).
#[derive(Clone, Debug)]
pub struct StageDownstreamConfig {
    pub connect_addr: SocketAddr,
    /// Optional extra TCP rail endpoints (matching upstream's extra listeners).
    pub extra_connect_addrs: Vec<SocketAddr>,
    /// Explicit RoCEv2 RDMA transport policy.
    pub rdma: StageRdmaConfig,
    /// Explicit Stage B single-H2D + CUDA P2P broadcast policy.
    pub p2p: StageP2pConfig,
    /// Limit the decode cohort to leave independent work for the other stage.
    pub decode_batch: Option<usize>,
    /// Preferred prompt chunk size when competing with interactive work.
    pub prefill_slice: Option<std::num::NonZeroUsize>,
    /// Optional active copy budget shared across admissions between two GPU completions.
    pub migration_pages: Option<std::num::NonZeroUsize>,
    /// Minimum active decode population for balancing the two frames.
    pub split_from: Option<std::num::NonZeroUsize>,
    pub secret: StageSecret,
    pub metadata: StageMetadata,
}

/// Abstract local rank-group executor backend used by both upstream stage A and downstream stage B.
pub(crate) trait StageBackend {
    fn manifest(&self) -> &ExecutionManifest;
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    fn can_submit_step(
        &self,
        graph: usize,
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> bool;
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    fn next_fence(&self) -> Result<Fence>;
    fn submit_step(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
        boundary: Option<&Arc<BoundaryBuffer>>,
    ) -> Result<Option<Fence>>;
    fn poll(&mut self) -> Result<Option<FrameCompletion>>;
    fn poll_borrowed_outputs(&mut self) -> Result<Option<FrameCompletion>> {
        self.poll()
    }
    fn output_readback_slab(&self) -> Option<Arc<numa::MappedSlab>> {
        None
    }
    fn borrowed_output_readbacks(
        &self,
        _graph_index: usize,
    ) -> Result<Option<Vec<crate::execution::transport::BorrowedOutputReadback<'_>>>> {
        Ok(None)
    }
    fn park(&self) -> bool;
    fn outstanding(&self) -> usize;
    fn is_poisoned(&self) -> bool;
    fn synchronize_idle(&self) -> Result<()>;
    fn migrate_kv_pages(&mut self, pairs: &[(PageId, PageId)]) -> Result<()>;
    #[cfg(feature = "server")]
    fn prefix_store(&mut self) -> Option<&mut mirror::Service> {
        None
    }
    fn close(&mut self) -> Shutdown;
}

enum LocalRankInner {
    Local(Box<GraphExecutor>),
    Threaded(Box<super::threaded::ThreadedExecutor>),
}

/// Local single-rank or same-process multi-rank CUDA executor owned by one pipeline stage.
pub(crate) struct LocalRankBackend {
    manifest: ExecutionManifest,
    inner: LocalRankInner,
    leases: PeerGraphLeases,
    #[cfg(feature = "server")]
    store: Option<mirror::Service>,
    shutdown: Option<Shutdown>,
}

impl LocalRankBackend {
    /// # Safety
    /// Prepared graphs, contexts, buffers, and b12x IPC allocations in `manifest` and `peers`
    /// must remain retained until `close` confirms `drained == true`.
    pub(crate) unsafe fn new_stage_a(
        manifest: ExecutionManifest,
        peers: Vec<ExecutionManifest>,
        output_readback_numa: Option<usize>,
    ) -> Result<Self> {
        unsafe { Self::new_inner(manifest, peers, None, output_readback_numa) }
    }

    pub(crate) unsafe fn new_stage_b(
        manifest: ExecutionManifest,
        peers: Vec<ExecutionManifest>,
        p2p: StageP2pConfig,
        receive_nic_numa: Option<usize>,
    ) -> Result<Self> {
        unsafe { Self::new_inner(manifest, peers, Some((p2p, receive_nic_numa)), None) }
    }

    unsafe fn new_inner(
        manifest: ExecutionManifest,
        peers: Vec<ExecutionManifest>,
        stage_b_p2p: Option<(StageP2pConfig, Option<usize>)>,
        output_readback_numa: Option<usize>,
    ) -> Result<Self> {
        let copy = manifest.clone();
        let mut graphs = manifest.peer_copy_graphs.clone();
        for peer in &peers {
            if peer.peer_copy_graphs.len() > graphs.len() {
                graphs.resize(peer.peer_copy_graphs.len(), false);
            }
            for (local, &flag) in graphs.iter_mut().zip(&peer.peer_copy_graphs) {
                *local |= flag;
            }
        }
        let gate = manifest
            .offload
            .as_ref()
            .and_then(|binding| binding.copy_gate());
        let effective_stage_b_p2p = match stage_b_p2p {
            Some((mut p2p, numa)) => {
                if p2p.enabled
                    && super::threaded::resolve_stage_b_p2p(&manifest, Some((p2p.min_bytes, numa)))
                        .is_none()
                {
                    p2p.enabled = false;
                }
                Some((p2p, numa))
            }
            None => None,
        };
        let inner = if peers.is_empty() {
            LocalRankInner::Local(Box::new(unsafe {
                GraphExecutor::new_with_output_numa(manifest, output_readback_numa)?
            }))
        } else if let Some((p2p, receive_nic_numa)) = effective_stage_b_p2p {
            LocalRankInner::Threaded(Box::new(unsafe {
                super::threaded::ThreadedExecutor::new_stage_b(
                    manifest,
                    peers,
                    p2p,
                    receive_nic_numa,
                )?
            }))
        } else {
            LocalRankInner::Threaded(Box::new(unsafe {
                super::threaded::ThreadedExecutor::new_stage_a(
                    manifest,
                    peers,
                    output_readback_numa,
                )?
            }))
        };
        Ok(Self {
            manifest: copy,
            inner,
            leases: PeerGraphLeases::new(gate, graphs),
            #[cfg(feature = "server")]
            store: None,
            shutdown: None,
        })
    }
}

impl LocalRankBackend {
    fn finish_poll(&mut self, result: &Result<Option<FrameCompletion>>) {
        match result {
            Ok(Some(frame)) => self.leases.release_through(frame.fence),
            Err(_) if self.is_poisoned() && !self.leases.is_empty() => {
                let msg = result.as_ref().unwrap_err().to_string();
                self.leases.poison(msg);
            }
            _ => {}
        }
    }
}

impl StageBackend for LocalRankBackend {
    fn manifest(&self) -> &ExecutionManifest {
        &self.manifest
    }

    fn can_submit_step(
        &self,
        graph: usize,
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> bool {
        match &self.inner {
            LocalRankInner::Local(executor) => {
                executor.can_submit_step(graph, requires_empty_queue, blocks_following)
            }
            LocalRankInner::Threaded(executor) => {
                executor.can_submit_step(graph, requires_empty_queue, blocks_following)
            }
        }
    }

    fn next_fence(&self) -> Result<Fence> {
        match &self.inner {
            LocalRankInner::Local(executor) => executor.next_fence(),
            LocalRankInner::Threaded(executor) => executor.next_fence(),
        }
    }

    fn submit_step(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
        boundary: Option<&Arc<BoundaryBuffer>>,
    ) -> Result<Option<Fence>> {
        self.leases.with_submit_lease(
            graph,
            &mut self.inner,
            |inner| match inner {
                LocalRankInner::Local(exec) => {
                    exec.submit_step(graph, uploads, requires_empty_queue, blocks_following)
                }
                LocalRankInner::Threaded(exec) => {
                    exec.submit_stage_step(graph, uploads, requires_empty_queue, blocks_following, boundary)
                }
            },
            |inner| match inner {
                LocalRankInner::Local(exec) => exec.is_poisoned(),
                LocalRankInner::Threaded(exec) => exec.is_poisoned(),
            },
        )
    }

    fn poll(&mut self) -> Result<Option<FrameCompletion>> {
        let result = match &mut self.inner {
            LocalRankInner::Local(executor) => executor.poll(),
            LocalRankInner::Threaded(executor) => executor.poll(),
        };
        self.finish_poll(&result);
        result
    }

    fn poll_borrowed_outputs(&mut self) -> Result<Option<FrameCompletion>> {
        let result = match &mut self.inner {
            LocalRankInner::Local(executor) => executor.poll_borrowed_outputs(),
            LocalRankInner::Threaded(executor) => executor.poll_borrowed_outputs(),
        };
        self.finish_poll(&result);
        result
    }

    fn output_readback_slab(&self) -> Option<Arc<numa::MappedSlab>> {
        match &self.inner {
            LocalRankInner::Local(executor) => executor.output_readback_slab(),
            LocalRankInner::Threaded(executor) => executor.output_readback_slab(),
        }
    }

    fn borrowed_output_readbacks(
        &self,
        graph_index: usize,
    ) -> Result<Option<Vec<crate::execution::transport::BorrowedOutputReadback<'_>>>> {
        match &self.inner {
            LocalRankInner::Local(executor) => {
                executor.borrowed_output_readbacks(graph_index).map(Some)
            }
            LocalRankInner::Threaded(executor) => executor.borrowed_output_readbacks(graph_index),
        }
    }

    fn park(&self) -> bool {
        match &self.inner {
            LocalRankInner::Local(executor) => executor.park(),
            LocalRankInner::Threaded(_) => false,
        }
    }

    fn outstanding(&self) -> usize {
        match &self.inner {
            LocalRankInner::Local(executor) => executor.outstanding(),
            LocalRankInner::Threaded(executor) => executor.outstanding(),
        }
    }

    fn is_poisoned(&self) -> bool {
        match &self.inner {
            LocalRankInner::Local(executor) => executor.is_poisoned(),
            LocalRankInner::Threaded(executor) => executor.is_poisoned(),
        }
    }

    fn synchronize_idle(&self) -> Result<()> {
        match &self.inner {
            LocalRankInner::Local(executor) => executor.synchronize_idle(),
            LocalRankInner::Threaded(executor) => executor.synchronize_idle(),
        }
    }

    fn migrate_kv_pages(&mut self, pairs: &[(PageId, PageId)]) -> Result<()> {
        match &mut self.inner {
            LocalRankInner::Local(executor) => executor.migrate_kv_pages(pairs),
            LocalRankInner::Threaded(executor) => {
                #[cfg(feature = "server")]
                {
                    executor.migrate_kv_pages(pairs)
                }
                #[cfg(not(feature = "server"))]
                {
                    let _ = (executor, pairs);
                    Err(Error::execution(
                        ExecutionError::State,
                        "multi-rank KV page migration requires the server feature",
                    ))
                }
            }
        }
    }

    #[cfg(feature = "server")]
    fn prefix_store(&mut self) -> Option<&mut mirror::Service> {
        self.store.as_mut()
    }

    fn close(&mut self) -> Shutdown {
        if let Some(shutdown) = &self.shutdown {
            return shutdown.clone();
        }
        let shutdown = match &mut self.inner {
            LocalRankInner::Local(executor) => executor.close(),
            LocalRankInner::Threaded(executor) => executor.close(),
        };
        self.leases.finish_shutdown(&shutdown);
        #[cfg(feature = "server")]
        let shutdown = mirror::drain(self.store.take(), shutdown);
        self.shutdown = Some(shutdown.clone());
        shutdown
    }
}

/// All ranks on a stage must belong to the same local offload group.
pub(super) fn validate_offload(
    root: &ExecutionManifest,
    peers: &[ExecutionManifest],
) -> Result<()> {
    if root
        .offload
        .as_ref()
        .is_some_and(|b| b.rank() != 0 || b.sharded())
    {
        return Err(stage_err(
            "a pipeline stage needs a local prefix store on rank zero",
        ));
    }
    for (index, peer) in peers.iter().enumerate() {
        match (&root.offload, &peer.offload) {
            (None, None) => {}
            (Some(first), Some(other)) if first.shares(other) && other.rank() == index + 1 => {}
            _ => return Err(stage_err("stage ranks must share one local prefix store")),
        }
    }
    Ok(())
}

/// Pre-validated downstream TCP connection established before constructing local CUDA executors.
pub(crate) struct ConnectedDownstream {
    decode_batch: Option<usize>,
    prefill_slice: Option<std::num::NonZeroUsize>,
    migration_pages: Option<std::num::NonZeroUsize>,
    split_from: Option<std::num::NonZeroUsize>,
    channel: StageChannel,
    boundary_bufs: [Arc<BoundaryBuffer>; 3],
    receive_nic_numa: Option<usize>,
    downstream_summary: StageSummary,
    upstream_summary: StageSummary,
}

impl ConnectedDownstream {
    pub(crate) fn receive_numa_node(&self) -> Option<usize> {
        self.receive_nic_numa
    }
}

// Both groups load independent weight sets before they can meet. If B
// finishes first, a refused connection can mean that A is still loading.
// Never retry a handshake or resume an existing session.
fn connect_before_deadline(
    budget: Duration,
    mut connect: impl FnMut(Duration) -> std::io::Result<TcpStream>,
) -> std::io::Result<TcpStream> {
    let start = Instant::now();
    let mut delay = Duration::from_millis(100);
    loop {
        let remaining = budget.saturating_sub(start.elapsed());
        if remaining.is_zero() {
            return Err(std::io::ErrorKind::TimedOut.into());
        }
        match connect(remaining) {
            Err(error) if error.kind() == std::io::ErrorKind::ConnectionRefused => {
                let remaining = budget.saturating_sub(start.elapsed());
                if remaining <= delay {
                    return Err(error);
                }
                std::thread::sleep(delay);
                delay = (delay * 2).min(Duration::from_secs(1));
            }
            result => return result,
        }
    }
}

// A short always-sampling tail cannot continue a deferred prompt.
// Cores without terminal graphs can use any single-request chunk.
fn has_prefill_slice(manifest: &ExecutionManifest, limit: usize) -> bool {
    let terminal = |g: &crate::execution::GraphDescriptor| {
        g.kind == GraphKind::TerminalPrefill && g.batch_capacity == 1
    };
    let deferred = manifest.graphs.iter().any(terminal);
    manifest.graphs.iter().any(|g| {
        g.kind == GraphKind::Prefill
            && g.batch_capacity == 1
            && g.token_capacity <= limit
            && (!deferred || manifest.graphs.iter().any(|t| {
                terminal(t) && t.token_capacity == g.token_capacity
            }))
    })
}

/// Validate a downstream manifest, connect to upstream stage A, and complete the mutual handshake.
pub(crate) fn connect_downstream(
    manifest: &ExecutionManifest,
    config: &StageDownstreamConfig,
) -> Result<ConnectedDownstream> {
    #[cfg(feature = "roce")]
    let fabric = {
        let mut addrs: Vec<std::net::IpAddr> = vec![config.connect_addr.ip()];
        addrs.extend(config.extra_connect_addrs.iter().map(SocketAddr::ip));
        rdma::rdma_enabled_for_endpoints(&config.rdma, &addrs)
            .then(|| Arc::new(rdma::LiveRdmaFabric::default()) as Arc<dyn rdma::RdmaFabric>)
    };
    connect_downstream_with_opt_rdma(
        manifest,
        config,
        #[cfg(feature = "roce")]
        fabric,
    )
}

fn connect_downstream_with_opt_rdma(
    manifest: &ExecutionManifest,
    config: &StageDownstreamConfig,
    #[cfg(feature = "roce")] rdma_fabric: Option<Arc<dyn rdma::RdmaFabric>>,
) -> Result<ConnectedDownstream> {
    if config.decode_batch.is_some_and(|n| !(1..=manifest.max_active).contains(&n)) {
        return Err(stage_err("decode batch must fit the active request slots"));
    }
    if let Some(n) = config.split_from
        && (config.decode_batch.is_none() || !(2..=manifest.max_active).contains(&n.get()))
    {
        return Err(stage_err("split threshold needs a decode cap and two or more active slots"));
    }
    if config.migration_pages.is_some_and(|n| !(2..=MAX_MIGRATE_PAIRS).contains(&n.get())) {
        return Err(stage_err("migration budget must fit one swap and the stage copy limit"));
    }
    if config.prefill_slice.is_some_and(|limit| !has_prefill_slice(manifest, limit.get())) {
        return Err(stage_err("prefill slice is below the smallest usable middle chunk"));
    }
    if config.connect_addr.port() == 0 || !is_allowed_stage_ip(config.connect_addr.ip()) {
        return Err(Error::execution(
            ExecutionError::State,
            format!(
                "downstream stage connect address {} is not an allowed loopback or private endpoint",
                config.connect_addr
            ),
        ));
    }
    let mut all_addrs = vec![config.connect_addr];
    for &extra in &config.extra_connect_addrs {
        if extra.port() == 0 || !is_allowed_stage_ip(extra.ip()) {
            return Err(Error::execution(
                ExecutionError::State,
                format!(
                    "downstream extra stage rail address {extra} is not an allowed loopback or private endpoint"
                ),
            ));
        }
        if all_addrs.contains(&extra) {
            return Err(stage_err(format!("duplicate downstream stage rail address {extra}")));
        }
        all_addrs.push(extra);
    }
    let downstream_summary =
        StageSummary::from_manifest(manifest, StageRole::Downstream, &config.metadata)?;
    let stream = connect_before_deadline(HANDSHAKE_TIMEOUT, |remaining| {
        TcpStream::connect_timeout(&config.connect_addr, remaining)
    })
    .map_err(|error| {
        ExecutionError::Worker(Failure::caused_by(
            format!(
                "cannot connect to upstream pipeline stage at {}",
                config.connect_addr
            ),
            error,
        ))
    })?;
    let mut channel = StageChannel::new(stream)?;
    let upstream_summary = channel.handshake_downstream(&config.secret, &downstream_summary)?;
    let local_ip_addrs: Vec<SocketAddr> = channel
        .stream_mut()
        .local_addr()
        .into_iter()
        .collect();
    let numa_node = numa::detect_stage_numa_node(&local_ip_addrs, &[]);
    let mut boundary_bufs: [Arc<BoundaryBuffer>; 3] =
        std::array::from_fn(|_| Arc::new(BoundaryBuffer::new(numa_node)));
    let receive_nic_numa = negotiate_downstream_data_plane(
        &mut channel,
        config,
        &upstream_summary,
        &mut boundary_bufs,
        numa_node,
        #[cfg(feature = "roce")]
        rdma_fabric,
    )?;
    Ok(ConnectedDownstream {
        decode_batch: config.decode_batch,
        prefill_slice: config.prefill_slice,
        migration_pages: config.migration_pages,
        split_from: config.split_from,
        channel,
        boundary_bufs,
        receive_nic_numa,
        downstream_summary,
        upstream_summary,
    })
}

fn negotiate_downstream_data_plane(
    channel: &mut StageChannel,
    config: &StageDownstreamConfig,
    upstream_summary: &StageSummary,
    boundary_bufs: &mut [Arc<BoundaryBuffer>; 3],
    #[cfg_attr(not(feature = "roce"), allow(unused_mut))] mut numa_node: Option<usize>,
    #[cfg(feature = "roce")] rdma_fabric: Option<Arc<dyn rdma::RdmaFabric>>,
) -> Result<Option<usize>> {
    let max_boundary_bytes = upstream_summary
        .graphs
        .iter()
        .filter_map(|g| g.boundary.as_ref().map(|b| b.nbytes))
        .max()
        .unwrap_or(0);
    let session_key = *channel.session_key()?;
    let client_challenge = transport::new_rail_challenge()?;
    #[cfg(feature = "roce")]
    let mut configured_stage_ips: Vec<std::net::IpAddr> = channel
        .stream_mut()
        .local_addr()
        .into_iter()
        .map(|a| a.ip())
        .chain(std::iter::once(config.connect_addr.ip()))
        .chain(config.extra_connect_addrs.iter().map(SocketAddr::ip))
        .collect();
    #[cfg(feature = "roce")]
    let (rdma_offer, pending_rdma) = if let Some(fabric) = rdma_fabric {
        let (offer, pending, detected_numa) = rdma::PendingRdmaRx::prepare(
            fabric,
            boundary_bufs,
            max_boundary_bytes,
            numa_node,
            &config.rdma,
            &configured_stage_ips,
            &session_key,
            &client_challenge,
        )?;
        if numa_node.is_none() {
            numa_node = detected_numa;
        }
        (offer, pending)
    } else {
        (Vec::new(), None)
    };
    #[cfg(not(feature = "roce"))]
    let rdma_offer: Vec<u8> = {
        let _ = (max_boundary_bytes, boundary_bufs);
        Vec::new()
    };
    let req_body = transport::encode_data_setup_req_tcp(
        &session_key,
        &client_challenge,
        config.extra_connect_addrs.len(),
        &rdma_offer,
    );
    channel.send_control(protocol::TAG_DATA_SETUP_REQ, &req_body)?;
    let (tag, reply_body) = channel.recv_control(HANDSHAKE_TIMEOUT)?;
    if tag == protocol::TAG_ERROR {
        let msg = String::from_utf8_lossy(&reply_body);
        return Err(stage_err(format!("upstream rejected stage data plane setup: {msg}")));
    }
    if tag != protocol::TAG_DATA_SETUP_OK {
        return Err(stage_err(format!(
            "expected upstream data setup reply {}, received {tag}",
            protocol::TAG_DATA_SETUP_OK
        )));
    }
    let (agreed_extra_tcp, server_challenge, rdma_reply) =
        transport::decode_data_setup_ok(&session_key, &client_challenge, &reply_body)?;
    if agreed_extra_tcp != config.extra_connect_addrs.len() {
        return Err(stage_err(format!(
            "stage TCP rail count mismatch: downstream configured {}, upstream agreed {agreed_extra_tcp}",
            config.extra_connect_addrs.len()
        )));
    }
    let mut receive_nic_numa = numa_node;
    if agreed_extra_tcp > 0 {
        let extra_streams = transport::connect_extra_tcp_rails(
            &config.extra_connect_addrs,
            &session_key,
            &server_challenge,
            HANDSHAKE_TIMEOUT,
        )?;
        #[cfg(feature = "roce")]
        for s in &extra_streams {
            if let Ok(local) = s.local_addr() {
                configured_stage_ips.push(local.ip());
            }
        }
        let striped = transport::StripedTcpTransport::from_extra_streams(extra_streams, numa_node)?;
        if receive_nic_numa.is_none() {
            receive_nic_numa = striped.worker_numa_nodes().iter().copied().flatten().next();
        }
        channel.set_striped_tcp(striped);
    }
    #[cfg(feature = "roce")]
    let rdma_active = if let Some(pending) = pending_rdma {
        if let Some(rdma_rx) = pending.finalize(rdma_reply, &server_challenge)? {
            if let Some(rdma_numa) = rdma_rx.rx_numa_node() {
                receive_nic_numa = Some(rdma_numa);
            }
            channel.set_rdma_rx(rdma_rx);
            true
        } else {
            // TCP fallback (either upstream declined or local QP setup failed): release
            // speculative RDMA backing slabs immediately (HFI-14).
            for buf_arc in boundary_bufs.iter_mut() {
                if let Some(buf) = Arc::get_mut(buf_arc) {
                    buf.release_speculative();
                }
            }
            false
        }
    } else {
        false
    };
    #[cfg(not(feature = "roce"))]
    let rdma_active = {
        let _ = rdma_reply;
        false
    };
    let confirm_body = transport::encode_data_setup_confirm(
        &session_key,
        &client_challenge,
        &server_challenge,
        rdma_active,
    );
    channel.send_control(protocol::TAG_DATA_SETUP_CONFIRM, &confirm_body)?;
    Ok(receive_nic_numa)
}

#[allow(clippy::too_many_arguments)]
fn handle_upstream_data_setup(
    channel: &mut StageChannel,
    header: &[u8],
    extra_listeners: &[TcpListener],
    summary: &StageSummary,
    stop: &AtomicBool,
    #[cfg_attr(not(feature = "roce"), allow(unused_mut))] mut numa_node: Option<usize>,
    base_allowed_cpus: Option<&[usize]>,
    #[cfg_attr(not(feature = "roce"), allow(unused_variables))]
    external_tx_slab: Option<Arc<numa::MappedSlab>>,
    #[cfg(feature = "roce")] rdma_config: &StageRdmaConfig,
    #[cfg(feature = "roce")] rdma_fabric: Option<Arc<dyn rdma::RdmaFabric>>,
) -> Result<Option<usize>> {
    let session_key = *channel.session_key()?;
    let (client_challenge, requested_extra_tcp, rdma_offer) =
        transport::decode_data_setup_req(&session_key, header)?;
    if requested_extra_tcp != extra_listeners.len() {
        let msg = format!(
            "stage TCP rail count mismatch: upstream listens on {} rails, downstream requested {requested_extra_tcp}",
            extra_listeners.len()
        );
        let _ = channel.send_error(&msg);
        return Err(stage_err(msg));
    }
    let server_challenge = transport::new_rail_challenge()?;
    let max_boundary_bytes = summary
        .graphs
        .iter()
        .filter_map(|g| g.boundary.as_ref().map(|b| b.nbytes))
        .max()
        .unwrap_or(0);
    #[cfg(feature = "roce")]
    let (rdma_reply, rdma_tx) = if let Some(fabric) = rdma_fabric {
        let configured_ips: Vec<std::net::IpAddr> = channel
            .stream_mut()
            .local_addr()
            .into_iter()
            .map(|a| a.ip())
            .chain(
                extra_listeners
                    .iter()
                    .filter_map(|l| l.local_addr().ok().map(|a| a.ip())),
            )
            .collect();
        let mut teardown_failed = false;
        let (reply, tx, detected_numa) = match rdma::StageRdmaTx::setup_from_offer_checked(
            fabric,
            rdma_offer,
            max_boundary_bytes,
            numa_node,
            rdma_config,
            &configured_ips,
            &session_key,
            &client_challenge,
            &server_challenge,
            external_tx_slab,
            &mut teardown_failed,
        ) {
            Ok(ok) => ok,
            Err(err) => {
                if teardown_failed {
                    channel.record_rdma_drain_error(err.to_string());
                }
                return Err(err);
            }
        };
        if numa_node.is_none() {
            numa_node = detected_numa;
        }
        (reply, tx)
    } else {
        (
            transport::encode_rdma_reply_disabled(
                &session_key,
                &client_challenge,
                &server_challenge,
                rdma_offer,
                "upstream RDMA disabled",
            ),
            None,
        )
    };
    #[cfg(feature = "roce")]
    if let Some(tx) = rdma_tx {
        // Attach TX immediately so any subsequent error in setup still flows through channel drain (R04).
        channel.set_rdma_tx(tx);
    }
    #[cfg(not(feature = "roce"))]
    let rdma_reply: Vec<u8> = {
        let _ = max_boundary_bytes;
        transport::encode_rdma_reply_disabled(
            &session_key,
            &client_challenge,
            &server_challenge,
            rdma_offer,
            "upstream built without RoCE support",
        )
    };
    let reply = transport::encode_data_setup_ok(
        &session_key,
        &client_challenge,
        extra_listeners.len(),
        &server_challenge,
        &rdma_reply,
    );
    channel.send_control(protocol::TAG_DATA_SETUP_OK, &reply)?;
    if !extra_listeners.is_empty() {
        let extra_streams = transport::accept_extra_tcp_rails(
            extra_listeners,
            &session_key,
            &server_challenge,
            HANDSHAKE_TIMEOUT,
            stop,
        )?;
        let striped = transport::StripedTcpTransport::from_extra_streams_with_cpus(
            extra_streams,
            numa_node,
            base_allowed_cpus,
        )?;
        channel.set_striped_tcp(striped);
    }
    let (confirm_tag, confirm_body) = channel.recv_control(HANDSHAKE_TIMEOUT)?;
    if confirm_tag == protocol::TAG_ERROR {
        return Err(stage_err(format!(
            "downstream aborted stage data setup: {}",
            String::from_utf8_lossy(&confirm_body)
        )));
    }
    if confirm_tag != protocol::TAG_DATA_SETUP_CONFIRM {
        return Err(stage_err(format!(
            "expected downstream data setup confirm {}, received {confirm_tag}",
            protocol::TAG_DATA_SETUP_CONFIRM
        )));
    }
    let rdma_confirmed = transport::decode_data_setup_confirm(
        &session_key,
        &client_challenge,
        &server_challenge,
        &confirm_body,
    )?;
    #[cfg(feature = "roce")]
    if !rdma_confirmed {
        channel.drain_and_clear_rdma_tx()?;
    } else if !channel.has_rdma_tx() {
        return Err(stage_err(
            "downstream confirmed RDMA when upstream did not enable RDMA",
        ));
    }
    #[cfg(not(feature = "roce"))]
    if rdma_confirmed {
        return Err(stage_err(
            "downstream confirmed RDMA on build without RoCE support",
        ));
    }
    Ok(numa_node)
}

/// Durations use the monotonic clock on the host performing each operation.
/// The upstream and read intervals are both contained in the handoff.
/// Local submission follows the handoff and can overlap a previous frame.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct StageTiming {
    pub(crate) handoff_ns: u64,
    pub(crate) upstream_ns: u64,
    pub(crate) upstream_gpu_ns: u64,
    pub(crate) wire_ns: u64,
    pub(crate) boundary_read_ns: u64,
    pub(crate) boundary_bytes: usize,
    pub(crate) local_submit_ns: u64,
}

fn elapsed_ns(start: Instant) -> u64 {
    start.elapsed().as_nanos().min(u64::MAX as u128) as u64
}

struct SubmittedFrame {
    decode_slots: u64,
    fence: Fence,
    timing: StageTiming,
    graph: usize,
    blocks_following: bool,
}

/// Downstream stage B coordinator that pairs a local rank executor with stage A.
pub(crate) struct StageClient<B: StageBackend> {
    pub(super) decode_batch: Option<usize>,
    pub(super) prefill_slice: Option<std::num::NonZeroUsize>,
    pub(super) migration_pages: Option<std::num::NonZeroUsize>,
    pub(super) split_from: Option<std::num::NonZeroUsize>,
    local: B,
    // Both users run on the sole model worker. Neither holds the borrow
    // across a GPU wait or another call into the scheduler.
    channel: Rc<RefCell<StageChannel>>,
    downstream_summary: StageSummary,
    upstream_summary: StageSummary,
    next_seq: u64,
    pending_tokens: Vec<i64>,
    slot_generations: Vec<i64>,
    pending_bytes: Vec<u8>,
    // Two peer slots may retain the previous frames. Receiving into the
    // third buffer cannot overwrite bytes still needed by either slot.
    boundary_bufs: [Arc<BoundaryBuffer>; 3],
    pending: VecDeque<SubmittedFrame>,
    poison: Option<Error>,
    closed: bool,
    shutdown: Option<Shutdown>,
}

impl<B: StageBackend> StageClient<B> {
    pub(crate) fn from_connected(local: B, connected: ConnectedDownstream) -> Self {
        let max_active = connected.downstream_summary.max_active;
        Self {
            local,
            channel: Rc::new(RefCell::new(connected.channel)),
            decode_batch: connected.decode_batch,
            prefill_slice: connected.prefill_slice,
            migration_pages: connected.migration_pages,
            split_from: connected.split_from,
            downstream_summary: connected.downstream_summary,
            upstream_summary: connected.upstream_summary,
            next_seq: 1,
            pending_tokens: vec![-1; max_active],
            slot_generations: vec![0; max_active],
            pending_bytes: vec![0u8; max_active.saturating_mul(std::mem::size_of::<i64>())],
            boundary_bufs: connected.boundary_bufs,
            pending: VecDeque::with_capacity(2),
            poison: None,
            closed: false,
            shutdown: None,
        }
    }

    #[cfg(feature = "server")]
    pub(super) fn mirror(
        &self,
        store: Box<dyn flare_selene::HostStore>,
        sample: PeerStoreSample,
    ) -> Box<dyn flare_selene::HostStore> {
        mirror::paired(store, self.channel.clone(), sample)
    }

    #[cfg(test)]
    pub(super) fn connect(local: B, config: &StageDownstreamConfig) -> Result<Self> {
        let connected = connect_downstream(local.manifest(), config)?;
        Ok(Self::from_connected(local, connected))
    }

    #[cfg(all(test, feature = "roce"))]
    pub(super) fn connect_with_rdma(
        local: B,
        config: &StageDownstreamConfig,
        fabric: Arc<dyn rdma::RdmaFabric>,
    ) -> Result<Self> {
        let connected =
            connect_downstream_with_opt_rdma(local.manifest(), config, Some(fabric))?;
        Ok(Self::from_connected(local, connected))
    }

    #[cfg(test)]
    pub(super) fn pending_tokens(&self) -> &[i64] {
        &self.pending_tokens
    }

    #[cfg(test)]
    pub(super) fn tcp_rail_transfer_counts(&self) -> Option<(Vec<u64>, Vec<u64>)> {
        self.channel.borrow().tcp_rail_transfer_counts()
    }

    #[cfg(all(test, feature = "roce"))]
    fn channel_clone(&self) -> Rc<RefCell<StageChannel>> {
        Rc::clone(&self.channel)
    }

    #[cfg(all(test, feature = "roce"))]
    pub(super) fn boundary_slab_weak(&self, slot: usize) -> Option<std::sync::Weak<numa::MappedSlab>> {
        self.boundary_bufs.get(slot).and_then(|b| b.slab().map(Arc::downgrade))
    }

    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(crate) fn manifest(&self) -> &ExecutionManifest {
        self.local.manifest()
    }

    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(crate) fn can_submit_with_slots(
        &self,
        graph: usize,
        requires_empty_queue: bool,
        blocks_following: bool,
        decode_slots: u64,
    ) -> bool {
        let Some(desc) = self.downstream_summary.graphs.get(graph) else {
            return false;
        };
        if decode_slots != 0
            && (desc.kind != GraphKind::Decode
                || self.decode_batch.is_none_or(|limit| {
                    decode_slots.count_ones() as usize > limit.min(desc.batch_capacity)
                })
                || (self.pending_tokens.len() < 64 && decode_slots >> self.pending_tokens.len() != 0))
        {
            return false;
        }
        let (empty, barrier) =
            Self::barriers(desc.kind, requires_empty_queue, blocks_following, decode_slots);
        !self.is_poisoned()
            && !self.closed
            && self.pending.len() == self.local.outstanding()
            && self.pending.len() < 2
            && self
                .pending
                .back()
                .is_none_or(|prior| {
                    if empty || prior.blocks_following {
                        return false;
                    }
                    if decode_slots == 0 {
                        return prior.decode_slots == 0
                            || (desc.kind == GraphKind::Prefill && !barrier);
                    }
                    if prior.decode_slots == 0 {
                        return self.downstream_summary.graphs[prior.graph].kind == GraphKind::Prefill;
                    }
                    prior.decode_slots & decode_slots == 0
                })
            && self.local.can_submit_step(graph, empty, barrier)
    }

    // A sees B's sampled tokens only when poll retires the previous frame.
    // A masked decode may overlap another disjoint decode or an
    // independent middle prompt chunk in either order. The scheduler
    // verifies the prompt owns a different slot before clearing its barrier.
    // Untracked decode, edits and terminal sampling retain their barriers.
    fn barriers(kind: GraphKind, empty: bool, barrier: bool, decode_slots: u64) -> (bool, bool) {
        match kind {
            GraphKind::Decode if decode_slots != 0 => (empty, barrier),
            GraphKind::Prefill => (empty, barrier),
            GraphKind::TerminalPrefill => (empty, true),
            _ => (true, true),
        }
    }

    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(crate) fn next_fence(&self) -> Result<Fence> {
        self.check_healthy()?;
        self.local.next_fence()
    }

    pub(crate) fn submit(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        _grammar: bool,
    ) -> Result<Option<Fence>> {
        self.submit_step(graph, uploads, true, true)
    }

    pub(crate) fn submit_step(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> Result<Option<Fence>> {
        self.submit_with_slots(graph, uploads, requires_empty_queue, blocks_following, 0)
    }

    pub(crate) fn submit_with_slots(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
        decode_slots: u64,
    ) -> Result<Option<Fence>> {
        self.check_healthy()?;
        if graph >= self.downstream_summary.graphs.len() {
            return Err(Error::execution(
                ExecutionError::State,
                format!("pipeline graph index {graph} out of range"),
            ));
        }
        // Reject before sending any bytes. Once A advances, refusal by B poisons the pair.
        if !self.can_submit_with_slots(graph, requires_empty_queue, blocks_following, decode_slots) {
            return Ok(None);
        }
        for upload in uploads {
            if is_pipeline_buffer_name(upload.buffer) {
                return Err(Error::execution(
                    ExecutionError::Upload,
                    format!(
                        "caller cannot directly supply pipeline buffer {:?}",
                        upload.buffer
                    ),
                ));
            }
        }

        let seq = self.allocate_seq()?;
        let graph_kind = self.downstream_summary.graphs[graph].kind;
        let (empty, barrier) = Self::barriers(graph_kind, requires_empty_queue, blocks_following, decode_slots);

        let (index, dst) = self.boundary_bufs.iter_mut().enumerate()
            .find_map(|(index, buf)| Arc::get_mut(buf).map(|dst| (index, dst)))
            .ok_or_else(|| stage_err("no free boundary receive buffer"))?;
        let handoff_start = Instant::now();
        let upstream_result = {
            let graph_name = self.downstream_summary.graphs[graph].name.as_str();
            let expected_boundary = self.upstream_summary.graphs[graph].boundary.as_ref();
            let mut upstream_uploads = Vec::with_capacity(uploads.len() + 1);
            for upload in uploads {
                upstream_uploads.push(Upload {
                    buffer: upload.buffer,
                    offset: upload.offset,
                    bytes: upload.bytes,
                });
            }
            if graph_kind == GraphKind::Decode {
                encode_pending_tokens(&self.pending_tokens, decode_slots, &mut self.pending_bytes);
                upstream_uploads.push(Upload {
                    buffer: PIPELINE_PENDING_BUFFER,
                    offset: 0,
                    bytes: &self.pending_bytes,
                });
            }
            let mut channel = self.channel.borrow_mut();
            #[cfg(feature = "roce")]
            let slot_arg = channel.has_rdma_rx().then_some(index as u8);
            #[cfg(not(feature = "roce"))]
            let slot_arg: Option<u8> = None;
            channel
                .send_step_request_for_slot(seq, graph, graph_name, &upstream_uploads, slot_arg)
                .and_then(|()| {
                    channel.recv_step_ok_for_slot(seq, graph, expected_boundary, index, dst)
                })
        };
        let mut timing = match upstream_result {
            Ok(timing) => timing,
            Err(error) => {
                self.poison(error.clone());
                return Err(error);
            }
        };
        timing.handoff_ns = elapsed_ns(handoff_start);
        let submit_start = Instant::now();
        let local_result = (|| -> Result<Option<Fence>> {
            let mut local_uploads = Vec::with_capacity(uploads.len() + 1);
            for upload in uploads {
                local_uploads.push(Upload {
                    buffer: upload.buffer,
                    offset: upload.offset,
                    bytes: upload.bytes,
                });
            }
            if let Some(boundary_in) = &self.downstream_summary.graphs[graph].boundary {
                if timing.boundary_bytes != boundary_in.nbytes {
                    return Err(stage_err(format!(
                        "received boundary payload length {} does not match downstream {:?} size {}",
                        timing.boundary_bytes,
                        boundary_in.name,
                        boundary_in.nbytes
                    )));
                }
                local_uploads.push(Upload {
                    buffer: boundary_in.name.as_str(),
                    offset: 0,
                    bytes: &self.boundary_bufs[index][..timing.boundary_bytes],
                });
            }
            let boundary = (timing.boundary_bytes != 0).then_some(&self.boundary_bufs[index]);
            self.local
                .submit_step(graph, &local_uploads, empty, barrier, boundary)
        })();
        match local_result {
            Ok(Some(fence)) => {
                timing.local_submit_ns = elapsed_ns(submit_start);
                self.pending.push_back(SubmittedFrame {
                    decode_slots,
                    fence,
                    timing,
                    graph,
                    blocks_following: barrier,
                });
                Ok(Some(fence))
            }
            Ok(None) => {
                let error = stage_err(
                    "downstream local executor refused step after upstream stage committed it",
                );
                self.poison(error.clone());
                Err(error)
            }
            Err(error) => {
                self.poison(error.clone());
                Err(error)
            }
        }
    }

    pub(crate) fn poll(&mut self) -> Result<Option<FrameCompletion>> {
        self.check_healthy()?;
        match self.local.poll() {
            Ok(None) => Ok(None),
            Ok(Some(mut completion)) => {
                let Some(frame) = self.pending.pop_front().filter(|frame| {
                    frame.fence == completion.fence && frame.graph == completion.graph_index
                }) else {
                    let error =
                        stage_err("downstream completion does not match the oldest pipeline frame");
                    self.poison(error.clone());
                    return Err(error);
                };
                // Rank GPU event intervals cover only B. Include the preceding round trip
                // in the dispatch-to-observation wall time without changing CUDA samples.
                completion.timing.wall_ns =
                    completion.timing.wall_ns.saturating_add(frame.timing.handoff_ns);
                update_pending_tokens(
                    &mut self.pending_tokens,
                    &mut self.slot_generations,
                    self.downstream_summary.graphs[completion.graph_index].kind,
                    &completion.records,
                );
                Ok(Some(completion))
            }
            Err(error) => {
                self.poison(error.clone());
                Err(error)
            }
        }
    }

    pub(crate) fn park(&self) -> bool {
        self.local.park()
    }

    pub(crate) fn outstanding(&self) -> usize {
        self.local.outstanding()
    }

    #[cfg(any(feature = "server", test))]
    pub(crate) fn last_stage_timing(&self) -> Option<StageTiming> {
        self.pending.back().map(|frame| frame.timing)
    }

    pub(crate) fn is_poisoned(&self) -> bool {
        self.poison.is_some() || self.local.is_poisoned()
    }

    pub(crate) fn synchronize_idle(&self) -> Result<()> {
        self.check_healthy()?;
        self.local.synchronize_idle()
    }

    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(crate) fn migrate_kv_pages(&mut self, pairs: &[(PageId, PageId)]) -> Result<()> {
        self.check_healthy()?;
        if !self.pending.is_empty() || self.local.outstanding() != 0 {
            return Err(Error::execution(
                ExecutionError::State,
                "cannot migrate KV pages while a pipeline step is in flight",
            ));
        }
        let cache = self.downstream_summary.cache.as_ref().ok_or_else(|| {
            Error::execution(
                ExecutionError::Manifest,
                "KV page migration requires cache geometry on both stages",
            )
        })?;
        if cache.effective_device_pages.is_none() {
            return Err(Error::execution(
                ExecutionError::State,
                "KV page migration requires verified matching device_pages tier metadata on both stages",
            ));
        }
        if pairs.is_empty() {
            return Ok(());
        }
        if pairs.len() > MAX_MIGRATE_PAIRS || pairs.len() as u64 > cache.page_capacity {
            return Err(Error::execution(
                ExecutionError::State,
                "KV page migration pair count exceeds cache page capacity",
            ));
        }
        let mut seen_dsts = HashSet::with_capacity(pairs.len());
        for &(src, dst) in pairs {
            if u64::from(src.0) >= cache.page_capacity || u64::from(dst.0) >= cache.page_capacity {
                return Err(Error::execution(
                    ExecutionError::State,
                    format!(
                        "KV page migration pair ({}, {}) exceeds page_capacity {}",
                        src.0, dst.0, cache.page_capacity
                    ),
                ));
            }
            if !seen_dsts.insert(dst.0) {
                return Err(Error::execution(
                    ExecutionError::State,
                    format!(
                        "KV page migration contains duplicate destination page {}",
                        dst.0
                    ),
                ));
            }
        }

        if pairs.iter().any(|(src, _)| seen_dsts.contains(&src.0)) {
            return Err(Error::execution(
                ExecutionError::State,
                "KV page migration source and destination sets overlap",
            ));
        }

        let seq = self.allocate_seq()?;
        let result = (|| -> Result<()> {
            self.channel
                .borrow_mut()
                .send_migrate_kv_request(seq, pairs)?;
            // The scheduler pinned the sources and reserved disjoint, free
            // destinations. Each group can populate its own planes immediately.
            // Observe both completions before allowing any mapping to change.
            let local = self.local.migrate_kv_pages(pairs);
            let remote = self.channel.borrow_mut().recv_migrate_kv_ok(seq);
            local.and(remote)
        })();
        if let Err(error) = result {
            self.poison(error.clone());
            return Err(error);
        }
        Ok(())
    }

    pub(crate) fn close(&mut self) -> Shutdown {
        if let Some(shutdown) = &self.shutdown {
            return shutdown.clone();
        }
        self.closed = true;
        let mut shutdown = self.local.close();
        if self.poison.is_none() && shutdown.drained {
            let drain_result = (|| -> Result<()> {
                let seq = self.allocate_seq()?;
                self.channel.borrow_mut().send_drain_request(seq)?;
                self.channel.borrow_mut().recv_drain_ok(seq)
            })();
            if let Err(error) = drain_result
                && shutdown.error.is_none()
            {
                shutdown.error = Some(error);
            }
        } else if shutdown.error.is_none() {
            shutdown.error = self.poison.clone();
        }
        if let Err(error) = self.channel.borrow_mut().drain_rdma() {
            shutdown.drained = false;
            if shutdown.error.is_none() {
                shutdown.error = Some(error);
            }
        }
        self.channel.borrow_mut().shutdown();
        self.shutdown = Some(shutdown.clone());
        shutdown
    }

    fn check_healthy(&self) -> Result<()> {
        if let Some(error) = &self.poison {
            return Err(ExecutionError::Poisoned(Failure::caused_by(
                format!("pipeline stage client failed: {error}"),
                error.clone(),
            ))
            .into());
        }
        if self.closed {
            return Err(Error::execution(
                ExecutionError::Closed,
                "pipeline stage client is closed",
            ));
        }
        Ok(())
    }

    fn allocate_seq(&mut self) -> Result<u64> {
        let seq = self.next_seq;
        self.next_seq = self
            .next_seq
            .checked_add(1)
            .ok_or_else(|| stage_err("pipeline sequence counter exhausted"))?;
        Ok(seq)
    }

    fn poison(&mut self, error: Error) {
        self.poison.get_or_insert(error);
        self.channel.borrow_mut().shutdown();
    }
}

impl<B: StageBackend> Drop for StageClient<B> {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

// The upstream graph copies the entire slot vector before consuming the
// current cohort. Keep the other samples on the downstream owner until
// their own frame arrives. Zero denotes an unpartitioned decode.
fn encode_pending_tokens(tokens: &[i64], decode_slots: u64, dst: &mut Vec<u8>) {
    dst.clear();
    dst.reserve(std::mem::size_of_val(tokens));
    for (slot, &pending) in tokens.iter().enumerate() {
        let token = if decode_slots == 0 || decode_slots & (1u64 << slot) != 0 {
            pending
        } else {
            -1
        };
        dst.extend_from_slice(&token.to_le_bytes());
    }
}

/// Update downstream stage B's per-slot pending token table after completing a local frame.
///
/// Inactive slots (`status == 0`) are untouched so interleaved prefill or vision steps preserve
/// pending tokens for active decode slots. `Snapshot` and `Vision` preserve existing pending
/// tokens unless a generation change or device error occurs. `Init` and `Restore` clear the slot
/// to `-1` across cancellation and reuse. Sampling graphs (`Prefill`, `TerminalPrefill`, `Resume`,
/// `Decode`) store `record.token_id` when continuing (`status == 1`) with an emitted sample and
/// clear to `-1` when no token is emitted, when finished (`status == 2`), or on error.
fn update_pending_tokens(
    pending_tokens: &mut [i64],
    slot_generations: &mut [i64],
    kind: GraphKind,
    records: &[CompletionRecord],
) {
    for (slot, record) in records.iter().enumerate().take(pending_tokens.len()) {
        if record.status == 0 {
            continue;
        }
        if record.generation != slot_generations[slot] {
            slot_generations[slot] = record.generation;
            pending_tokens[slot] = -1;
        }
        if record.status == 3 || record.error_code != 0 {
            pending_tokens[slot] = -1;
            continue;
        }
        match kind {
            GraphKind::Init | GraphKind::Restore => {
                pending_tokens[slot] = -1;
            }
            GraphKind::Snapshot | GraphKind::Vision => {}
            GraphKind::Prefill
            | GraphKind::TerminalPrefill
            | GraphKind::Resume
            | GraphKind::Decode => {
                if record.status == 2 {
                    pending_tokens[slot] = -1;
                } else if record.status == 1 {
                    let emitted = record
                        .vector
                        .as_ref()
                        .is_none_or(|vector| vector.emitted_count > 0);
                    if emitted && record.token_id >= 0 {
                        pending_tokens[slot] = record.token_id;
                    } else {
                        pending_tokens[slot] = -1;
                    }
                }
            }
            _ => {
                pending_tokens[slot] = -1;
            }
        }
    }
}

/// Run upstream stage A for a local rank group (`owner.manifests()`), accepting one paired
/// downstream stage B over authenticated TCP and draining cleanly before returning.
///
/// # Safety
/// Prepared graphs, contexts, buffers, and b12x IPC allocations in `manifests` must remain
/// retained until the returned [`Shutdown`] reports `drained == true`.
pub unsafe fn serve_upstream(
    mut manifests: Vec<ExecutionManifest>,
    config: StageUpstreamConfig,
    stop: &AtomicBool,
) -> Shutdown {
    if manifests.is_empty() {
        return Shutdown {
            drained: true,
            error: Some(Error::execution(
                ExecutionError::Manifest,
                "upstream pipeline stage requires at least one rank manifest",
            )),
        };
    }
    if !is_allowed_stage_ip(config.listen_addr.ip()) {
        return Shutdown {
            drained: true,
            error: Some(Error::execution(
                ExecutionError::State,
                format!(
                    "upstream stage listen address {} is outside allowed loopback and private ranges",
                    config.listen_addr
                ),
            )),
        };
    }
        let mut all_listen = vec![config.listen_addr];
    for &extra in &config.extra_listen_addrs {
        if !is_allowed_stage_ip(extra.ip()) {
            return Shutdown {
                drained: true,
                error: Some(Error::execution(
                    ExecutionError::State,
                    format!(
                        "upstream extra stage listen address {extra} is outside allowed loopback and private ranges"
                    ),
                )),
            };
        }
        if all_listen.contains(&extra) {
            return Shutdown {
                drained: true,
                error: Some(stage_err(format!("duplicate upstream stage rail address {extra}"))),
            };
        }
        all_listen.push(extra);
    }
    let root = manifests.remove(0);
    let summary = match StageSummary::from_manifest(&root, StageRole::Upstream, &config.metadata) {
        Ok(summary) => summary,
        Err(error) => {
            return Shutdown {
                drained: true,
                error: Some(error),
            };
        }
    };
    if let Err(error) = validate_offload(&root, &manifests) {
        return Shutdown {
            drained: true,
            error: Some(error),
        };
    }
    for peer in &manifests {
        if let Err(error) = peer.validate() {
            return Shutdown {
                drained: true,
                error: Some(error),
            };
        }
    }

    // Codec module loading must precede persistent worker graph startup.
    #[cfg(feature = "server")]
    let store = match mirror::open(&root) {
        Ok(store) => store,
        Err(error) => {
            return Shutdown {
                drained: true,
                error: Some(error),
            };
        }
    };
    let stage_numa = numa::detect_stage_numa_node(&all_listen, &config.rdma.devs);
    let mut backend = match unsafe { LocalRankBackend::new_stage_a(root, manifests, stage_numa) } {
        Ok(backend) => backend,
        Err(error) => {
            let shutdown = Shutdown {
                drained: true,
                error: Some(error),
            };
            #[cfg(feature = "server")]
            let shutdown = mirror::drain(store, shutdown);
            return shutdown;
        }
    };
    #[cfg(feature = "server")]
    {
        backend.store = store;
    }

    let listener = match TcpListener::bind(config.listen_addr) {
        Ok(listener) => listener,
        Err(error) => {
            let mut shutdown = backend.close();
            if shutdown.error.is_none() {
                shutdown.error = Some(
                    ExecutionError::Worker(Failure::caused_by(
                        format!(
                            "cannot bind upstream pipeline stage listener on {}",
                            config.listen_addr
                        ),
                        error,
                    ))
                    .into(),
                );
            }
            return shutdown;
        }
    };
    let mut extra_listeners = Vec::with_capacity(config.extra_listen_addrs.len());
    for &extra_addr in &config.extra_listen_addrs {
        match TcpListener::bind(extra_addr) {
            Ok(extra) => extra_listeners.push(extra),
            Err(error) => {
                let mut shutdown = backend.close();
                if shutdown.error.is_none() {
                    shutdown.error = Some(
                        ExecutionError::Worker(Failure::caused_by(
                            format!(
                                "cannot bind extra upstream pipeline stage listener on {extra_addr}"
                            ),
                            error,
                        ))
                        .into(),
                    );
                }
                return shutdown;
            }
        }
    }
    serve_upstream_on_listeners(
        backend,
        listener,
        extra_listeners,
        &config.rdma,
        &config.secret,
        &summary,
        stop,
    )
}

#[cfg(test)]
fn serve_upstream_on_listener<B: StageBackend>(
    backend: B,
    listener: TcpListener,
    secret: &StageSecret,
    summary: &StageSummary,
    stop: &AtomicBool,
) -> Shutdown {
    let default_rdma = StageRdmaConfig::default();
    serve_upstream_on_listeners(
        backend,
        listener,
        Vec::new(),
        &default_rdma,
        secret,
        summary,
        stop,
    )
}

#[cfg(all(test, feature = "roce"))]
fn serve_upstream_with_rdma<B: StageBackend>(
    backend: B,
    listener: TcpListener,
    extra_listeners: Vec<TcpListener>,
    rdma_config: &StageRdmaConfig,
    secret: &StageSecret,
    summary: &StageSummary,
    stop: &AtomicBool,
    fabric: Arc<dyn rdma::RdmaFabric>,
) -> Shutdown {
    serve_upstream_on_listeners_inner(
        backend,
        listener,
        extra_listeners,
        rdma_config,
        secret,
        summary,
        stop,
        Some(fabric),
    )
}

fn serve_upstream_on_listeners<B: StageBackend>(
    backend: B,
    listener: TcpListener,
    extra_listeners: Vec<TcpListener>,
    rdma_config: &StageRdmaConfig,
    secret: &StageSecret,
    summary: &StageSummary,
    stop: &AtomicBool,
) -> Shutdown {
    serve_upstream_on_listeners_inner(
        backend,
        listener,
        extra_listeners,
        rdma_config,
        secret,
        summary,
        stop,
        #[cfg(feature = "roce")]
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn serve_upstream_on_listeners_inner<B: StageBackend>(
    mut backend: B,
    listener: TcpListener,
    extra_listeners: Vec<TcpListener>,
    #[cfg_attr(not(feature = "roce"), allow(unused_variables))] rdma_config: &StageRdmaConfig,
    secret: &StageSecret,
    summary: &StageSummary,
    stop: &AtomicBool,
    #[cfg(feature = "roce")] rdma_override: Option<Arc<dyn rdma::RdmaFabric>>,
) -> Shutdown {
    if let Err(error) = listener.set_nonblocking(true) {
        let mut shutdown = backend.close();
        if shutdown.error.is_none() {
            shutdown.error = Some(io_err(error));
        }
        return shutdown;
    }

    let accepted = loop {
        if stop.load(Ordering::Relaxed) {
            return backend.close();
        }
        match listener.accept() {
            Ok((stream, peer_addr)) => {
                if !is_allowed_stage_ip(peer_addr.ip()) {
                    drop(stream);
                    let mut shutdown = backend.close();
                    if shutdown.error.is_none() {
                        shutdown.error = Some(stage_err(format!(
                            "rejected upstream stage connection from disallowed peer address {}",
                            peer_addr.ip()
                        )));
                    }
                    return shutdown;
                }
                break stream;
            }
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(ACCEPT_POLL_INTERVAL);
            }
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(error) => {
                let mut shutdown = backend.close();
                if shutdown.error.is_none() {
                    shutdown.error = Some(io_err(error));
                }
                return shutdown;
            }
        }
    };
    // Close the listener once the single paired downstream session is accepted.
    drop(listener);

    let (session_result, rdma_drained) = serve_upstream_session(
        &mut backend,
        accepted,
        extra_listeners,
        #[cfg(feature = "roce")]
        rdma_config,
        secret,
        summary,
        stop,
        #[cfg(feature = "roce")]
        rdma_override,
    );
    let mut shutdown = backend.close();
    if !rdma_drained {
        shutdown.drained = false;
    }
    if shutdown.error.is_none() {
        shutdown.error = session_result.err();
    }
    shutdown
}

#[allow(clippy::too_many_arguments)]
fn serve_upstream_session<B: StageBackend>(
    backend: &mut B,
    stream: TcpStream,
    extra_listeners: Vec<TcpListener>,
    #[cfg(feature = "roce")] rdma_config: &StageRdmaConfig,
    secret: &StageSecret,
    summary: &StageSummary,
    stop: &AtomicBool,
    #[cfg(feature = "roce")] rdma_override: Option<Arc<dyn rdma::RdmaFabric>>,
) -> (Result<()>, bool) {
    let mut channel = match StageChannel::new(stream) {
        Ok(channel) => channel,
        Err(err) => return (Err(err), true),
    };
    let result = serve_upstream_session_loop(
        backend,
        &mut channel,
        extra_listeners,
        #[cfg(feature = "roce")]
        rdma_config,
        secret,
        summary,
        stop,
        #[cfg(feature = "roce")]
        rdma_override,
    );
    match channel.drain_rdma() {
        Ok(()) => (result, true),
        Err(drain_err) => (Err(result.err().unwrap_or(drain_err)), false),
    }
}

#[allow(clippy::too_many_arguments)]
fn serve_upstream_session_loop<B: StageBackend>(
    backend: &mut B,
    channel: &mut StageChannel,
    extra_listeners: Vec<TcpListener>,
    #[cfg(feature = "roce")] rdma_config: &StageRdmaConfig,
    secret: &StageSecret,
    summary: &StageSummary,
    stop: &AtomicBool,
    #[cfg(feature = "roce")] rdma_override: Option<Arc<dyn rdma::RdmaFabric>>,
) -> Result<()> {
    let _downstream_summary = channel.handshake_upstream(secret, summary)?;
    let local_addrs: Vec<SocketAddr> = channel
        .stream_mut()
        .local_addr()
        .into_iter()
        .chain(extra_listeners.iter().filter_map(|l| l.local_addr().ok()))
        .collect();
    #[cfg(feature = "roce")]
    let mut rdma_fabric = rdma_override.or_else(|| {
        let local_ips: Vec<std::net::IpAddr> = local_addrs.iter().map(SocketAddr::ip).collect();
        rdma::rdma_enabled_for_endpoints(rdma_config, &local_ips)
            .then(|| Arc::new(rdma::LiveRdmaFabric::default()) as Arc<dyn rdma::RdmaFabric>)
    });
    let base_allowed_cpus = numa::current_thread_allowed_cpus();
    let mut numa_node = numa::detect_stage_numa_node(&local_addrs, &[]);
    let mut numa_pinned = false;

    let mut extra_listeners = Some(extra_listeners);
    let mut data_setup_done = false;
    let mut expected_seq = 1u64;
    let mut rx_payload = Vec::new();
    let page_capacity = summary.cache.as_ref().map(|cache| cache.page_capacity);
    let has_verified_tier_start = summary
        .cache
        .as_ref()
        .is_some_and(|cache| cache.effective_device_pages.is_some());

    loop {
        let Some((tag, header)) = channel.recv_request_header_or_stop(stop)? else {
            return Ok(());
        };
        match tag {
            protocol::TAG_DATA_SETUP_REQ => {
                if data_setup_done || expected_seq != 1 {
                    let msg = "unexpected or duplicate stage data plane setup request";
                    let _ = channel.send_error(msg);
                    return Err(stage_err(msg));
                }
                let listeners = extra_listeners.take().unwrap_or_default();
                let resolved_numa = handle_upstream_data_setup(
                    channel,
                    &header,
                    &listeners,
                    summary,
                    stop,
                    numa_node,
                    base_allowed_cpus.as_deref(),
                    backend.output_readback_slab(),
                    #[cfg(feature = "roce")]
                    rdma_config,
                    #[cfg(feature = "roce")]
                    rdma_fabric.take(),
                )?;
                drop(listeners);
                // Pin coordinator NUMA only AFTER extra rail workers have spawned so workers inherit
                // the full base CPU mask rather than a narrowed NUMA mask (R16).
                numa_node = resolved_numa;
                if let Some(node) = numa_node
                    && !numa_pinned
                {
                    let _ = numa::pin_current_thread_to_numa(node);
                    numa_pinned = true;
                }
                data_setup_done = true;
            }
            TAG_STEP_REQ => {
                if let Some(pending_listeners) = extra_listeners.as_ref()
                    && !pending_listeners.is_empty()
                    && !data_setup_done
                {
                    let msg = format!(
                        "stage TCP rail count mismatch: upstream requires {} extra rails before step execution",
                        pending_listeners.len()
                    );
                    let _ = channel.send_error(&msg);
                    return Err(stage_err(msg));
                }
                if !numa_pinned {
                    if let Some(node) = numa_node {
                        let _ = numa::pin_current_thread_to_numa(node);
                    }
                    numa_pinned = true;
                }
                let step_result = (|| -> Result<()> {
                    let session_key = *channel.session_key()?;
                    let req = decode_and_validate_step_header(
                        &header,
                        &session_key,
                        expected_seq,
                        backend.manifest(),
                    )?;
                    expected_seq = expected_seq
                        .checked_add(1)
                        .ok_or_else(|| stage_err("upstream pipeline sequence overflow"))?;
                    channel.read_payload_exact(&mut rx_payload, req.total_payload_bytes)?;

                    if backend.outstanding() != 0 {
                        return Err(stage_err(
                            "upstream stage received step while another frame is outstanding",
                        ));
                    }
                    let service_start = Instant::now();
                    let mut uploads = Vec::with_capacity(req.spans.len());
                    for span in &req.spans {
                        uploads.push(Upload {
                            buffer: span.buffer.as_str(),
                            offset: span.offset,
                            bytes: &rx_payload[span.start..span.end],
                        });
                    }
                    let fence = backend
                        .submit_step(req.graph_index, &uploads, true, true, None)?
                        .ok_or_else(|| {
                            stage_err("upstream local executor refused lock-step submission")
                        })?;
                    let completion =
                        wait_for_completion_borrowed(backend, fence, req.graph_index)?;
                    check_upstream_records(&completion.records)?;
                    let upstream_gpu_ns = completion
                        .timing
                        .gpu_ns
                        .iter()
                        .flatten()
                        .copied()
                        .max()
                        .unwrap_or(0);

                    let expected_boundary = summary.graphs[req.graph_index].boundary.as_ref();
                    let graph_name = summary.graphs[req.graph_index].name.as_str();
                    if let Some(borrowed) = backend.borrowed_output_readbacks(req.graph_index)? {
                        let payload = select_single_boundary(
                            graph_name,
                            expected_boundary,
                            borrowed.iter().map(protocol::BoundaryPayload::from),
                        )?;
                        channel.send_step_ok_for_slot_borrowed(
                            req.seq,
                            req.graph_index,
                            elapsed_ns(service_start),
                            upstream_gpu_ns,
                            payload,
                            expected_boundary.and(req.dst_slot),
                        )
                    } else {
                        let payload = select_single_boundary(
                            graph_name,
                            expected_boundary,
                            completion.outputs.iter().map(protocol::BoundaryPayload::from),
                        )?;
                        channel.send_step_ok_for_slot_borrowed(
                            req.seq,
                            req.graph_index,
                            elapsed_ns(service_start),
                            upstream_gpu_ns,
                            payload,
                            expected_boundary.and(req.dst_slot),
                        )
                    }
                })();
                if let Err(error) = step_result {
                    let _ = channel.send_error(&error.to_string());
                    return Err(error);
                }
            }
            TAG_MIGRATE_KV_REQ => {
                let migrate_result = (|| -> Result<()> {
                    if !has_verified_tier_start {
                        return Err(stage_err(
                            "upstream KV page migration requires verified device_pages tier metadata",
                        ));
                    }
                    let (seq, pairs) =
                        decode_migrate_kv_request(&header, expected_seq, page_capacity)?;
                    expected_seq = expected_seq
                        .checked_add(1)
                        .ok_or_else(|| stage_err("upstream pipeline sequence overflow"))?;
                    if backend.outstanding() != 0 {
                        return Err(stage_err(
                            "upstream stage cannot migrate KV pages while a frame is outstanding",
                        ));
                    }
                    backend.migrate_kv_pages(&pairs)?;
                    channel.send_migrate_kv_ok(seq)
                })();
                if let Err(error) = migrate_result {
                    let _ = channel.send_error(&error.to_string());
                    return Err(error);
                }
            }
            #[cfg(feature = "server")]
            protocol::TAG_PREFIX_REQ if summary.offload => {
                let result = backend
                    .prefix_store()
                    .ok_or_else(|| stage_err("upstream prefix store is unavailable"))
                    .and_then(|store| store.handle(&header))
                    .and_then(|reply| channel.send_control(protocol::TAG_PREFIX_OK, &reply));
                if let Err(error) = result {
                    let _ = channel.send_error(&error.to_string());
                    return Err(error);
                }
            }
            TAG_DRAIN_REQ => {
                let seq = match decode_drain_request(&header, expected_seq) {
                    Ok(seq) => seq,
                    Err(error) => {
                        let _ = channel.send_error(&error.to_string());
                        return Err(error);
                    }
                };
                let shutdown = backend.close();
                if !shutdown.drained {
                    let message = shutdown.error.as_ref().map_or_else(
                        || "upstream stage failed to drain".to_owned(),
                        ToString::to_string,
                    );
                    let _ = channel.send_error(&message);
                    return Err(shutdown
                        .error
                        .unwrap_or_else(|| stage_err("upstream stage failed to drain")));
                }
                if let Some(error) = shutdown.error {
                    let _ = channel.send_error(&error.to_string());
                    return Err(error);
                }
                channel.drain_rdma().inspect_err(|err| {
                    let _ = channel.send_error(&err.to_string());
                })?;
                channel.send_drain_ok(seq)?;
                return Ok(());
            }
            other => {
                let error = stage_err(format!("unexpected pipeline request tag {other}"));
                let _ = channel.send_error(&error.to_string());
                return Err(error);
            }
        }
    }
}

fn select_single_boundary<'a>(
    graph_name: &str,
    expected: Option<&protocol::BufferSpec>,
    mut outputs: impl ExactSizeIterator<Item = protocol::BoundaryPayload<'a>>,
) -> Result<Option<protocol::BoundaryPayload<'a>>> {
    match expected {
        Some(expected) => {
            if outputs.len() != 1 {
                return Err(stage_err(format!(
                    "upstream graph {graph_name:?} produced {} outputs; expected 1 ({:?})",
                    outputs.len(),
                    expected.name
                )));
            }
            let output = outputs.next().expect("validated length 1");
            if output.buffer_name != expected.name
                || output.dtype != expected.dtype
                || output.shape != expected.shape.as_slice()
                || output.bytes.len() != expected.nbytes
            {
                return Err(stage_err(format!(
                    "upstream graph {graph_name:?} produced mismatched boundary {:?} {:?}{:?} ({} bytes); expected {:?} {:?}{:?} ({} bytes)",
                    output.buffer_name,
                    output.dtype,
                    output.shape,
                    output.bytes.len(),
                    expected.name,
                    expected.dtype,
                    expected.shape,
                    expected.nbytes
                )));
            }
            Ok(Some(output))
        }
        None => {
            if outputs.len() != 0 {
                return Err(stage_err(format!(
                    "upstream non-generation graph {graph_name:?} produced unexpected output readbacks"
                )));
            }
            Ok(None)
        }
    }
}

fn wait_for_completion_borrowed<B: StageBackend>(
    backend: &mut B,
    expected_fence: Fence,
    expected_graph: usize,
) -> Result<FrameCompletion> {
    let started = Instant::now();
    loop {
        if let Some(completion) = backend.poll_borrowed_outputs()? {
            if completion.fence != expected_fence || completion.graph_index != expected_graph {
                return Err(stage_err(format!(
                    "upstream stage completion mismatch: expected fence {} graph {}, got fence {} graph {}",
                    expected_fence.0, expected_graph, completion.fence.0, completion.graph_index
                )));
            }
            return Ok(completion);
        }
        let elapsed = started.elapsed();
        if elapsed >= STEP_TIMEOUT {
            return Err(stage_err(format!(
                "upstream stage execution timed out after {}s on graph {expected_graph}",
                STEP_TIMEOUT.as_secs()
            )));
        }
        if !backend.park() {
            if elapsed < POLL_SPIN_WINDOW {
                std::thread::yield_now();
            } else {
                std::thread::sleep(POLL_SLEEP_INTERVAL);
            }
        }
    }
}

/// Fail closed on any upstream device error (`status == 3` or nonzero `error_code`) while ignoring
/// non-error upstream completion metadata (such as dummy resume tokens).
fn check_upstream_records(records: &[CompletionRecord]) -> Result<()> {
    for (slot, record) in records.iter().enumerate() {
        if record.status == 3 || record.error_code != 0 {
            return Err(Error::execution(
                ExecutionError::Completion,
                format!(
                    "upstream stage slot {slot} reported device error (status={}, error_code={})",
                    record.status, record.error_code
                ),
            ));
        }
    }
    Ok(())
}
