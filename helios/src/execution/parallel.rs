/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Native rank coordination over process-local CUDA executors and control sockets.

#[cfg(all(test, target_os = "linux", feature = "runtime-core"))]
mod cuda_tests;
#[cfg(test)]
mod socket_tests;
#[cfg(test)]
mod tests;
pub(super) mod wire;

use std::{
    collections::VecDeque,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};

#[cfg(any(feature = "server", test))]
use super::{SleepOutcome, WakeOutcome};
use super::{
    ExecutionManifest, FrameCompletion, GraphExecutor, OwnedUpload, RankStream, SleepController,
    SleepLevel, StepSideband, Upload,
    kv_migration::{KvMigrationOutcome, KvMigrationStart},
    threaded::protocol,
    watchdog::{
        RankWedgeWatchdog, WATCHDOG_GRACE, WATCHDOG_POLL, WatchdogCallGuard, WatchdogState,
    },
};
use crate::{AdmissionError, Error, Result, Shutdown, cache::Fence, offload::OffloadPriority};
use wire::*;

fn encode_recoverable_error(err: &Error) -> Vec<u8> {
    let code = match err {
        Error::Admission(AdmissionError::Capacity(_) | AdmissionError::Unavailable(_)) => {
            REPLY_RECOVERABLE_CAPACITY
        }
        Error::Admission(AdmissionError::Conflict(_)) => REPLY_RECOVERABLE_CONFLICT,
        _ => REPLY_RECOVERABLE_INVALID,
    };
    let msg = err.to_string();
    let mut out = Vec::with_capacity(1 + msg.len());
    out.push(code);
    out.extend_from_slice(msg.as_bytes());
    out
}

fn decode_recoverable_status<'a>(rank: usize, reply: &'a [u8]) -> Result<&'a [u8]> {
    let (&status, rest) = reply
        .split_first()
        .ok_or_else(|| invalid(format!("rank {rank} returned empty sleep/wake reply")))?;
    match status {
        REPLY_OK => Ok(rest),
        REPLY_RECOVERABLE_INVALID => Err(Error::admission(
            AdmissionError::Invalid,
            format!("rank {rank}: {}", String::from_utf8_lossy(rest)),
        )),
        REPLY_RECOVERABLE_CAPACITY => Err(Error::admission(
            AdmissionError::Capacity,
            format!("rank {rank}: {}", String::from_utf8_lossy(rest)),
        )),
        REPLY_RECOVERABLE_CONFLICT => Err(Error::admission(
            AdmissionError::Conflict,
            format!("rank {rank}: {}", String::from_utf8_lossy(rest)),
        )),
        other => Err(invalid(format!(
            "rank {rank} returned unknown sleep/wake status {other}"
        ))),
    }
}

/// Short spin window before falling back to kernel socket polling, keeping
/// fast local/LAN handoffs free of sleep wakeup latency.
const HANDOFF_SPIN_BUDGET: Duration = Duration::from_micros(30);
/// Maximum coordinator socket wait slice while waiting on peer `READY` or `COMPLETE`.
#[cfg(unix)]
const COORDINATOR_HANDOFF_POLL_SLICE: Duration = Duration::from_micros(250);
/// Maximum peer socket wait slice while waiting purely on `COMMIT` after `READY`.
#[cfg(unix)]
const PEER_COMMIT_POLL_SLICE: Duration = Duration::from_millis(100);

/// Poll interval while an asynchronous KV migration is in flight without an active GPU frame.
/// Starts short so small copies complete promptly, then widens to bound wakeups during multi-ms
/// PCIe batches while `poll_readable_once` still wakes immediately on socket traffic.
fn migration_poll_slice(waited: Duration) -> Duration {
    if waited < Duration::from_millis(1) {
        Duration::from_micros(50)
    } else if waited < Duration::from_millis(5) {
        Duration::from_micros(250)
    } else {
        Duration::from_millis(1)
    }
}

fn peer_migration_active<E: ParallelRankEngine>(
    migration_started: Option<Instant>,
    executor: &E,
) -> bool {
    migration_started.is_some() || executor.migration_in_flight()
}

fn finish_undrained_migration_exit(root_error: Error, drain_result: Result<()>) -> Error {
    match drain_result {
        Ok(()) => root_error,
        Err(drain_error) => invalid(format!(
            "{root_error} (frame drain also failed: {drain_error})"
        )),
    }
}

struct Peer {
    channel: Channel,
}

struct Pending {
    fence: Fence,
    graph: usize,
    coord_local: bool,
    peer_fence: Option<Fence>,
    requires_empty_queue: bool,
    blocks_following: bool,
    grammar_dma_rows: usize,
    grammar_masks_sent: bool,
    uploads: Vec<OwnedUpload>,
    sideband: StepSideband,
    dispatched: Instant,
    committed: bool,
    queued: bool,
    ready: Vec<bool>,
    completions: Vec<Option<FrameCompletion>>,
    peer_output_digests: Vec<Vec<protocol::OutputDigest>>,
}
impl Pending {
    fn uploads(&self) -> Vec<Upload<'_>> {
        self.uploads.iter().map(|upload| Upload {
            buffer: &upload.buffer, offset: upload.offset, bytes: &upload.bytes,
        }).collect()
    }
}
impl protocol::PendingFrame for Pending {
    fn fence(&self) -> Fence {
        self.fence
    }
    fn graph(&self) -> usize {
        self.graph
    }
    fn blocks_following(&self) -> bool {
        self.blocks_following
    }
    fn committed(&self) -> bool {
        self.committed
    }
    fn ready(&self) -> &[bool] {
        &self.ready
    }
    fn ready_mut(&mut self) -> &mut [bool] {
        &mut self.ready
    }
    fn completions(&self) -> &[Option<FrameCompletion>] {
        &self.completions
    }
    fn completions_mut(&mut self) -> &mut [Option<FrameCompletion>] {
        &mut self.completions
    }
}
fn ready_frame(pending: &mut VecDeque<Pending>, rank: usize, fence: Fence, graph: usize) -> Result<()> {
    protocol::record_ready(pending, rank, fence, graph)
}
#[cfg(test)]
fn completion_frame(pending: &mut VecDeque<Pending>, rank: usize, fence: Fence, graph: usize) -> Result<&mut Pending> {
    let frame = pending.iter_mut().find(|frame| frame.completions[rank + 1].is_none())
        .ok_or_else(|| invalid("unexpected rank completion"))?;
    if !frame.committed || frame.fence != fence || frame.graph != graph {
        return Err(invalid("rank completion order or identity differs"));
    }
    Ok(frame)
}
fn window_available(pending: &VecDeque<Pending>, grammar: bool, manifest: &ExecutionManifest) -> bool {
    protocol::can_submit_pending(pending, grammar, manifest)
}

fn identity(fence: Fence, graph: usize) -> [u8; 16] {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&fence.0.to_le_bytes());
    bytes[8..].copy_from_slice(&(graph as u64).to_le_bytes());
    bytes
}
fn read_identity(bytes: &[u8]) -> Result<(Fence, usize)> {
    let mut reader = Reader(bytes);
    let value = (Fence(reader.number()? as u64), reader.number()?);
    reader.end()?;
    Ok(value)
}

trait ParallelRankEngine {
    fn manifest(&self) -> &ExecutionManifest;
    fn outstanding(&self) -> usize;
    fn park(&self) -> bool;
    #[cfg_attr(not(unix), allow(dead_code))]
    fn park_sleep_hint(&self) -> Option<Duration> {
        None
    }
    fn can_submit(&self, grammar: bool) -> bool;
    fn can_submit_step(
        &self,
        graph: usize,
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> bool;
    fn next_fence(&self) -> Result<Fence>;
    fn validate_submission_step(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> Result<Option<Fence>>;
    fn validate_submission_step_with_sideband(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
        _persistent_uploads: &[OwnedUpload],
    ) -> Result<Option<Fence>> {
        self.validate_submission_step(graph, uploads, requires_empty_queue, blocks_following)
    }
    fn submit_step(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> Result<Option<Fence>>;
    fn submit_step_with_sideband(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
        _persistent_uploads: &[OwnedUpload],
    ) -> Result<Option<Fence>> {
        self.submit_step(graph, uploads, requires_empty_queue, blocks_following)
    }
    fn poll(&mut self) -> Result<Option<FrameCompletion>>;
    fn run_tuning_graph(&mut self, _index: usize) -> Result<()> {
        Ok(())
    }
    fn replay_wake_tuning_graph(&mut self, _index: usize, _deadline: Instant) -> Result<()> {
        Ok(())
    }
    fn poison_error(&self) -> Option<Error> {
        None
    }
    fn has_undrained_tuning(&self) -> bool {
        false
    }
    fn finish_startup(&mut self) -> Result<()> {
        Ok(())
    }
    fn synchronize_idle(&self) -> Result<()> {
        Ok(())
    }
    fn upload_buffers(&mut self, _uploads: &[Upload<'_>]) -> Result<()> {
        Ok(())
    }
    #[cfg(any(feature = "server", test))]
    fn read_buffer(&mut self, _buffer: &str, _offset: usize, _nbytes: usize) -> Result<Vec<u8>> {
        Err(invalid("rank engine does not support buffer readback"))
    }
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    fn start_kv_migration(
        &mut self,
        _pairs: &[(crate::cache::PageId, crate::cache::PageId)],
        _priority: OffloadPriority,
        _required_fence: Fence,
    ) -> Result<KvMigrationStart> {
        Ok(KvMigrationStart::Completed)
    }
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    fn poll_kv_migration(&mut self) -> Result<Option<KvMigrationOutcome>> {
        Ok(None)
    }
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    fn migration_in_flight(&self) -> bool {
        false
    }
    fn needs_collective_rollover(&self) -> bool {
        false
    }
    fn pause_collectives(&mut self) -> Result<()> {
        Ok(())
    }
    fn reset_collectives(&mut self) -> Result<()> {
        Ok(())
    }
    fn deliver_grammar_masks(
        &self,
        _fence: Fence,
        _dma_rows: usize,
        _used_compact_rows: usize,
        _row_mask_index: &[i32],
        _compact_masks: &[i32],
    ) -> Result<()> {
        Err(invalid(
            "executor does not support replicated grammar masks",
        ))
    }
    fn close(&mut self) -> Shutdown;
    fn abandon(&mut self, error: Error) -> Shutdown;
}

impl ParallelRankEngine for GraphExecutor {
    fn manifest(&self) -> &ExecutionManifest {
        GraphExecutor::manifest(self)
    }
    fn outstanding(&self) -> usize {
        GraphExecutor::outstanding(self)
    }
    fn park(&self) -> bool {
        GraphExecutor::park(self)
    }
    fn park_sleep_hint(&self) -> Option<Duration> {
        GraphExecutor::park_sleep_hint(self)
    }
    fn can_submit(&self, grammar: bool) -> bool {
        GraphExecutor::can_submit(self, grammar)
    }
    fn can_submit_step(
        &self,
        graph: usize,
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> bool {
        GraphExecutor::can_submit_step(self, graph, requires_empty_queue, blocks_following)
    }
    fn next_fence(&self) -> Result<Fence> {
        GraphExecutor::next_fence(self)
    }
    fn validate_submission_step(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> Result<Option<Fence>> {
        GraphExecutor::validate_submission_step(
            self,
            graph,
            uploads,
            requires_empty_queue,
            blocks_following,
        )
    }
    fn validate_submission_step_with_sideband(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
        persistent_uploads: &[OwnedUpload],
    ) -> Result<Option<Fence>> {
        GraphExecutor::validate_submission_step_with_sideband(
            self,
            graph,
            uploads,
            requires_empty_queue,
            blocks_following,
            persistent_uploads,
        )
    }
    fn submit_step(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> Result<Option<Fence>> {
        GraphExecutor::submit_step(
            self,
            graph,
            uploads,
            requires_empty_queue,
            blocks_following,
        )
    }
    fn submit_step_with_sideband(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
        persistent_uploads: &[OwnedUpload],
    ) -> Result<Option<Fence>> {
        GraphExecutor::submit_step_with_sideband(
            self,
            graph,
            uploads,
            requires_empty_queue,
            blocks_following,
            persistent_uploads,
        )
    }
    fn poll(&mut self) -> Result<Option<FrameCompletion>> {
        GraphExecutor::poll(self)
    }
    fn run_tuning_graph(&mut self, index: usize) -> Result<()> {
        GraphExecutor::run_tuning_graph(self, index)
    }
    fn replay_wake_tuning_graph(&mut self, index: usize, deadline: Instant) -> Result<()> {
        GraphExecutor::replay_wake_tuning_graph(self, index, deadline)
    }
    fn poison_error(&self) -> Option<Error> {
        GraphExecutor::poison_error(self)
    }
    fn has_undrained_tuning(&self) -> bool {
        GraphExecutor::has_undrained_tuning(self)
    }
    fn finish_startup(&mut self) -> Result<()> {
        GraphExecutor::finish_startup(self)
    }
    fn synchronize_idle(&self) -> Result<()> {
        GraphExecutor::synchronize_idle(self)
    }
    fn upload_buffers(&mut self, uploads: &[Upload<'_>]) -> Result<()> {
        GraphExecutor::upload_buffers(self, uploads)
    }
    #[cfg(any(feature = "server", test))]
    fn read_buffer(&mut self, buffer: &str, offset: usize, nbytes: usize) -> Result<Vec<u8>> {
        GraphExecutor::read_buffer(self, buffer, offset, nbytes)
    }
    fn start_kv_migration(
        &mut self,
        pairs: &[(crate::cache::PageId, crate::cache::PageId)],
        priority: OffloadPriority,
        required_fence: Fence,
    ) -> Result<KvMigrationStart> {
        GraphExecutor::start_kv_migration(self, pairs, priority, required_fence)
    }
    fn poll_kv_migration(&mut self) -> Result<Option<KvMigrationOutcome>> {
        GraphExecutor::poll_kv_migration(self)
    }
    fn migration_in_flight(&self) -> bool {
        GraphExecutor::migration_in_flight(self)
    }
    fn needs_collective_rollover(&self) -> bool {
        GraphExecutor::needs_collective_rollover(self)
    }
    fn pause_collectives(&mut self) -> Result<()> {
        GraphExecutor::pause_collectives(self)
    }
    fn reset_collectives(&mut self) -> Result<()> {
        GraphExecutor::reset_collectives(self)
    }
    fn deliver_grammar_masks(
        &self,
        fence: Fence,
        dma_rows: usize,
        used_compact_rows: usize,
        row_mask_index: &[i32],
        compact_masks: &[i32],
    ) -> Result<()> {
        GraphExecutor::deliver_grammar_masks(
            self,
            fence,
            dma_rows,
            used_compact_rows,
            row_mask_index,
            compact_masks,
        )
    }
    fn close(&mut self) -> Shutdown {
        GraphExecutor::close(self)
    }
    fn abandon(&mut self, error: Error) -> Shutdown {
        GraphExecutor::abandon(self, error)
    }
}

#[cfg_attr(not(feature = "server"), allow(dead_code))]
struct InFlightParallelMigration {
    local_done: bool,
    peer_done: Vec<bool>,
    first_error: Option<Error>,
    started: Instant,
}

struct ParallelCoordinator<E: ParallelRankEngine> {
    local: E,
    peers: Vec<Peer>,
    pending: VecDeque<Pending>,
    migration: Option<InFlightParallelMigration>,
    prepare_buf: Vec<u8>,
    grammar_buf: Vec<u8>,
    grammar_rx: Option<mpsc::Receiver<crate::grammar_delivery::ReplicatedFrame>>,
    grammar_ready_count: Arc<AtomicUsize>,
    #[cfg(unix)]
    last_activity: Instant,
    watchdog_state: Arc<WatchdogState>,
    watchdog: Option<RankWedgeWatchdog>,
    reset_pending: bool,
    poison: Option<Error>,
    shutdown: Option<Shutdown>,
    timeout: Duration,
    last_poll: Option<Instant>,
    /// True for asymmetric hub-and-spoke topologies where coordinator and compute peers
    /// intentionally expose different graph/output/cache layouts and tuning lists.
    hub_spoke: bool,
    /// Maps `[peer_idx][coord_graph_idx] -> Option<peer_graph_idx>` for hub-and-spoke topologies.
    peer_graph_map: Vec<Vec<Option<usize>>>,
    /// Monotonic peer-side fence counter (advances only on remote hub-and-spoke graphs).
    next_peer_fence: u64,
}

fn empty_peer_completion(fence: Fence, graph_index: usize) -> FrameCompletion {
    FrameCompletion {
        fence,
        graph_index,
        timing: super::ExecutionTiming::default(),
        records: super::transport::CompletionRecords::from(Vec::new()),
        logprobs: None,
        prompt_logprobs: None,
        proposal_confidence: None,
        speculative_survival: None,
        outputs: Vec::new(),
        video_outputs: Vec::new(),
    }
}

const TUNE_INDEPENDENT: usize = usize::MAX;
const HELLO_HUB_SPOKE_MAGIC: &[u8; 4] = b"HS15";

/// Rank zero owns request scheduling; peer processes execute identical graph steps.
/// Two frame slots include preparation and unconsumed all-rank completions.
pub struct TensorParallelExecutor(ParallelCoordinator<GraphExecutor>);

impl TensorParallelExecutor {
    /// # Safety
    /// GraphExecutor's ownership contract applies. Each socket must connect to a
    /// distinct prepared rank in order 1..world; every owner includes its b12x IPC
    /// runtime and remains retained until coordinated shutdown confirms drain.
    pub unsafe fn new(manifest: ExecutionManifest, sockets: Vec<RankStream>) -> Result<Self> {
        ParallelCoordinator::new_with_mode(manifest, sockets, false, |manifest| {
            // SAFETY: The caller retains all rank-local prepared resources through drain.
            unsafe { GraphExecutor::new_unstarted(manifest) }
        })
        .map(Self)
    }

    /// Asymmetric hub-and-spoke coordinator entry point where compute peers expose their own
    /// routed-compute manifests and tuning graph lists.
    ///
    /// # Safety
    /// Same ownership invariants as [`Self::new`].
    #[allow(dead_code)]
    pub(crate) unsafe fn new_hub_spoke(
        manifest: ExecutionManifest,
        sockets: Vec<RankStream>,
    ) -> Result<Self> {
        ParallelCoordinator::new_with_mode(manifest, sockets, true, |manifest| {
            // SAFETY: The caller retains all rank-local prepared resources through drain.
            unsafe { GraphExecutor::new_unstarted(manifest) }
        })
        .map(Self)
    }
}

impl<E: ParallelRankEngine> ParallelCoordinator<E> {
    #[cfg(test)]
    fn new_with(
        manifest: ExecutionManifest,
        sockets: Vec<RankStream>,
        make_local: impl FnOnce(ExecutionManifest) -> Result<E>,
    ) -> Result<Self> {
        Self::new_with_mode(manifest, sockets, false, make_local)
    }

    fn new_with_mode(
        manifest: ExecutionManifest,
        sockets: Vec<RankStream>,
        hub_spoke: bool,
        make_local: impl FnOnce(ExecutionManifest) -> Result<E>,
    ) -> Result<Self> {
        let world = sockets.len() + 1;
        if world > 16 {
            return Err(invalid("tensor parallelism supports at most sixteen ranks"));
        }
        if world < 2 {
            return Err(invalid("tensor parallelism requires at least two ranks"));
        }
        if !manifest.persistent_workers.is_empty() {
            return Err(invalid(
                "persistent workers are only supported on single-rank cores",
            ));
        }
        if let Some(gd) = &manifest.grammar_delivery
            && (gd.controller.is_peer() || gd.rank != 0 || gd.controller.world() != 1)
        {
            return Err(invalid(
                "multi-host rank 0 requires a rank-0 coordinator grammar_delivery controller",
            ));
        }
        manifest.validate()?;
        wire::validate_completion_packet(&manifest)?;
        let expected = layout(&manifest);
        let mut peers = Vec::new();
        let mut peer_graph_map: Vec<Vec<Option<usize>>> = Vec::new();
        for (index, socket) in sockets.into_iter().enumerate() {
            let mut channel = Channel::new(socket)?;
            let hello = channel.receive(HELLO)?;
            let mut reader = Reader(&hello);
            if hub_spoke {
                if reader.bytes(HELLO_HUB_SPOKE_MAGIC.len())? != HELLO_HUB_SPOKE_MAGIC {
                    return Err(invalid(
                        "hub-and-spoke coordinator requires asymmetric hub-and-spoke peer HELLO",
                    ));
                }
                if reader.number()? != index + 1 || reader.number()? != world {
                    return Err(invalid("hub-and-spoke rank identity or world size differs"));
                }
                let peer_graph_count = reader.number()?;
                if peer_graph_count > 65_536 {
                    return Err(invalid("hub-and-spoke peer graph table exceeds limit"));
                }
                let mut peer_graphs =
                    std::collections::HashMap::with_capacity(peer_graph_count);
                for peer_graph_idx in 0..peer_graph_count {
                    let name_len = reader.number()?;
                    let name_bytes = reader.bytes(name_len)?;
                    let name = std::str::from_utf8(name_bytes)
                        .map_err(|_| invalid("hub-and-spoke peer graph name is not valid UTF-8"))?
                        .to_owned();
                    if peer_graphs.insert(name, peer_graph_idx).is_some() {
                        return Err(invalid("hub-and-spoke peer declared duplicate graph name"));
                    }
                }
                let mapping: Vec<Option<usize>> = manifest
                    .graphs
                    .iter()
                    .map(|g| peer_graphs.get(&g.name).copied())
                    .collect();
                if let Some(first_mapping) = peer_graph_map.first() {
                    for (coord_idx, g) in manifest.graphs.iter().enumerate() {
                        if first_mapping[coord_idx].is_some() != mapping[coord_idx].is_some() {
                            return Err(invalid(format!(
                                "hub-and-spoke peers disagree on whether graph {:?} is remote or coordinator-local",
                                g.name
                            )));
                        }
                    }
                }
                peer_graph_map.push(mapping);
            } else if reader.number()? != index + 1 || reader.number()? != world || reader.0 != expected {
                return Err(invalid(
                    "tensor-parallel rank identity, protocol version, graph I/O schema, or cache ownership layout differs",
                ));
            }
            peers.push(Peer {
                channel,
            });
        }
        // SAFETY: The caller retains all rank-local prepared resources through drain.
        let mut local = make_local(manifest)?;
        let startup = (|| -> Result<()> {
            if hub_spoke {
                // Each hub-and-spoke rank runs its own referenced tuning graphs behind one common
                // readiness barrier so asymmetric ranks with different or empty lists never fail.
                let mut failure = None;
                for index in local.manifest().referenced_tuning_graphs() {
                    if let Err(error) = local.run_tuning_graph(index) {
                        failure.get_or_insert(error);
                        break;
                    }
                }
                let local_err = failure.as_ref().map(|e| e.to_string()).unwrap_or_default();
                for peer in &mut peers {
                    if let Err(error) = peer.channel.send(TUNE, local_err.as_bytes()) {
                        eprintln!("startup rank tuning sync failed: {error}; terminating the CUDA process");
                        std::process::abort();
                    }
                }
                for peer in &mut peers {
                    match peer.channel.receive(TUNED) {
                        Ok(reply) if reply.is_empty() => {}
                        Ok(reply) => {
                            failure.get_or_insert_with(|| {
                                invalid(String::from_utf8_lossy(&reply).into_owned())
                            });
                        }
                        Err(error) => {
                            eprintln!("startup rank completion is unconfirmed: {error}; terminating the CUDA process");
                            std::process::abort();
                        }
                    }
                }
                if let Some(error) = failure { return Err(error); }
            } else {
                for index in local.manifest().referenced_tuning_graphs() {
                    let mut bytes = Vec::new();
                    number(&mut bytes, index);
                    for (sent, peer) in peers.iter_mut().enumerate() {
                        if let Err(error) = peer.channel.send(TUNE, &bytes) {
                            eprintln!("startup rank {sent} dispatch is unconfirmed: {error}; terminating the CUDA process");
                            std::process::abort();
                        }
                    }
                    let mut failure = local.run_tuning_graph(index).err();
                    for peer in &mut peers {
                        match peer.channel.receive(TUNED) {
                            Ok(reply) if reply.starts_with(&bytes) => {
                                if reply.len() != bytes.len() {
                                    failure.get_or_insert_with(|| {
                                        invalid(String::from_utf8_lossy(&reply[bytes.len()..]).into_owned())
                                    });
                                }
                            }
                            reply => {
                                let message = reply.err().map_or_else(
                                    || "rank tuning completion identity differs".to_string(),
                                    |error| error.to_string(),
                                );
                                eprintln!("startup rank completion is unconfirmed: {message}; terminating the CUDA process");
                                std::process::abort();
                            }
                        }
                    }
                    if let Some(error) = failure { return Err(error); }
                }
            }
            for peer in &mut peers { peer.channel.send(READY, &[])?; }
            local.finish_startup()?;
            for peer in &mut peers {
                if !peer.channel.receive(STARTED)?.is_empty() {
                    return Err(invalid("rank startup completion payload is not empty"));
                }
            }
            #[cfg(unix)]
            for peer in &mut peers {
                peer.channel.nonblocking(true)?;
            }
            Ok(())
        })();
        if let Err(error) = startup {
            // Tuning completion is confirmed on every rank before ordinary errors.
            let sent: Vec<_> = peers.iter_mut().map(|peer| peer.channel.send(DRAIN, &[]).is_ok()).collect();
            for (peer, sent) in peers.iter_mut().zip(sent) {
                if sent {
                    loop {
                        match peer.channel.wait(false) {
                            Ok((STARTED, bytes)) if bytes.is_empty() => continue,
                            Ok((DRAINED, bytes)) if bytes.is_empty() => {
                                let _ = peer.channel.send(RELEASE, &[]);
                                break;
                            }
                            _ => break,
                        }
                    }
                }
                let _ = peer.channel.stream.shutdown(std::net::Shutdown::Both);
            }
            if !local.close().drained {
                eprintln!("startup coordinator cleanup did not drain; terminating the CUDA process");
                std::process::abort();
            }
            return Err(error);
        }
        let watchdog_state = Arc::new(WatchdogState::new());
        let watchdog = RankWedgeWatchdog::spawn(
            "flare-watchdog",
            || false,
            Arc::clone(&watchdog_state),
            TIMEOUT + WATCHDOG_GRACE,
            WATCHDOG_GRACE,
            WATCHDOG_POLL,
            move |reason| {
                eprintln!(
                    "tensor-parallel socket coordinator wedged ({reason:?}); terminating the CUDA process",
                );
                std::process::abort();
            },
        )?;
        let grammar_ready_count = Arc::new(AtomicUsize::new(0));
        let grammar_rx = local.manifest().grammar_delivery.as_ref().map(|gd| {
            let (tx, rx) = mpsc::channel();
            gd.controller
                .set_replication_sink(tx, Arc::clone(&grammar_ready_count));
            rx
        });
        Ok(Self {
            local,
            peers,
            pending: VecDeque::with_capacity(2),
            migration: None,
            prepare_buf: Vec::new(),
            grammar_buf: Vec::new(),
            grammar_rx,
            grammar_ready_count,
            #[cfg(unix)]
            last_activity: Instant::now(),
            watchdog_state,
            watchdog: Some(watchdog),
            reset_pending: false,
            poison: None,
            shutdown: None,
            timeout: TIMEOUT,
            last_poll: None,
            hub_spoke,
            peer_graph_map,
            next_peer_fence: 1,
        })
    }
}

impl TensorParallelExecutor {
    pub fn outstanding(&self) -> usize {
        self.0.outstanding()
    }

    /// Park briefly while waiting on peer handoff (`READY`/`COMPLETE`) or rank zero's
    /// running frame, waking immediately when any waited-on peer socket becomes readable.
    pub fn park(&self) -> bool {
        self.0.park()
    }

    pub fn manifest(&self) -> &ExecutionManifest {
        self.0.manifest()
    }

    pub fn can_submit(&self, grammar: bool) -> bool {
        self.0.can_submit(grammar)
    }

    #[cfg(feature = "server")]
    pub(crate) fn can_submit_step(
        &self,
        graph: usize,
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> bool {
        self.0
            .can_submit_step(graph, requires_empty_queue, blocks_following)
    }

    pub fn next_fence(&self) -> Result<Fence> {
        self.0.next_fence()
    }

    pub fn submit(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        grammar: bool,
    ) -> Result<Option<Fence>> {
        self.0.submit(graph, uploads, grammar)
    }

    #[allow(dead_code)]
    pub(crate) fn submit_step(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> Result<Option<Fence>> {
        self.0.submit_step_with_sideband(
            graph,
            uploads,
            requires_empty_queue,
            blocks_following,
            StepSideband::default(),
        )
    }

    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(crate) fn submit_step_with_sideband(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
        sideband: StepSideband,
    ) -> Result<Option<Fence>> {
        self.0.submit_step_with_sideband(
            graph,
            uploads,
            requires_empty_queue,
            blocks_following,
            sideband,
        )
    }

    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(crate) fn set_engram_overlay(
        &mut self,
        state: Option<&crate::engram::EngramOverlayState>,
    ) -> Result<()> {
        self.0.set_engram_overlay(state)
    }

    pub fn poll(&mut self) -> Result<Option<FrameCompletion>> {
        self.0.poll()
    }

    pub(crate) fn is_poisoned(&self) -> bool {
        self.0.poison.is_some()
    }

    #[cfg(any(feature = "server", test))]
    pub(crate) fn synchronize_idle(&self) -> Result<()> {
        self.0.synchronize_idle()
    }

    #[cfg(any(feature = "server", test))]
    pub(crate) fn world_size(&self) -> usize {
        self.0.world_size()
    }

    #[cfg(any(feature = "server", test))]
    pub(crate) fn upload_rank_buffers(&mut self, per_rank: Vec<Vec<OwnedUpload>>) -> Result<()> {
        self.0.upload_rank_buffers(per_rank)
    }

    #[cfg(any(feature = "server", test))]
    pub(crate) fn read_rank0_buffer(
        &mut self,
        buffer: &str,
        offset: usize,
        nbytes: usize,
    ) -> Result<Vec<u8>> {
        self.0.read_rank0_buffer(buffer, offset, nbytes)
    }

    #[cfg(any(feature = "server", test))]
    pub(crate) fn validate_peers_sleep(&mut self, level: SleepLevel) -> Result<()> {
        self.0.validate_peers_sleep(level)
    }

    #[cfg(any(feature = "server", test))]
    pub(crate) fn sleep_peers(
        &mut self,
        level: SleepLevel,
        timeout: Duration,
    ) -> Result<SleepOutcome> {
        self.0.sleep_peers(level, timeout)
    }

    #[cfg(any(feature = "server", test))]
    pub(crate) fn downgrade_peers(&mut self, timeout: Duration) -> Result<SleepOutcome> {
        self.0.downgrade_peers(timeout)
    }

    #[cfg(any(feature = "server", test))]
    pub(crate) fn wake_peers(
        &mut self,
        current_level: SleepLevel,
        timeout: Duration,
    ) -> Result<WakeOutcome> {
        self.0.wake_peers(current_level, timeout)
    }

    #[cfg(any(feature = "server", test))]
    pub(crate) fn replay_wake_tuning(&mut self, timeout: Duration) -> Result<()> {
        self.0.replay_wake_tuning(timeout)
    }

    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(crate) fn start_kv_migration(
        &mut self,
        pairs: &[(crate::cache::PageId, crate::cache::PageId)],
        priority: OffloadPriority,
        required_fence: Fence,
    ) -> Result<KvMigrationStart> {
        self.0.start_kv_migration(pairs, priority, required_fence)
    }

    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(crate) fn poll_kv_migration(&mut self) -> Result<Option<KvMigrationOutcome>> {
        self.0.poll_kv_migration()
    }

    pub fn close(&mut self) -> Shutdown {
        self.0.close()
    }
}

fn drain_peers_on_close(
    peers: &mut [Peer],
    watchdog: Option<&WatchdogState>,
) -> Result<()> {
    let mut first_error: Option<Error> = None;
    let mut sent = vec![false; peers.len()];
    for (peer, did_send) in peers.iter_mut().zip(&mut sent) {
        match peer
            .channel
            .nonblocking(false)
            .and_then(|()| peer.channel.send(DRAIN, &[]))
        {
            Ok(()) => {
                *did_send = true;
            }
            Err(error) => {
                first_error.get_or_insert(error);
            }
        }
        if let Some(watchdog) = watchdog {
            watchdog.record_progress();
        }
    }
    let deadline = Instant::now() + TIMEOUT;
    for (peer, did_send) in peers.iter_mut().zip(sent) {
        if !did_send {
            continue;
        }
        let mut saw_migrated_kv = false;
        loop {
            match peer.channel.wait_until(Some(deadline)) {
                Ok((DRAINED, bytes)) if bytes.is_empty() => break,
                Ok((DRAINED, _)) => {
                    first_error.get_or_insert_with(|| invalid("unexpected rank drain payload"));
                    break;
                }
                Ok((MIGRATED_KV, _)) if !saw_migrated_kv => {
                    // A healthy peer with an active migration may emit its trailing MIGRATED_KV
                    // reply before calling executor.close() and sending DRAINED.
                    saw_migrated_kv = true;
                    if let Some(watchdog) = watchdog {
                        watchdog.record_progress();
                    }
                }
                Ok((tag, _)) => {
                    first_error.get_or_insert_with(|| {
                        invalid(format!("expected rank message {DRAINED}, received {tag}"))
                    });
                    break;
                }
                Err(error) => {
                    first_error.get_or_insert(error);
                    break;
                }
            }
        }
        if let Some(watchdog) = watchdog {
            watchdog.record_progress();
        }
    }
    match first_error {
        Some(error) => Err(error),
        None => Ok(()),
    }
}

impl<E: ParallelRankEngine> ParallelCoordinator<E> {
    fn outstanding(&self) -> usize {
        self.pending.len()
    }

    fn park(&self) -> bool {
        if self.pending.is_empty() && self.migration.is_none() {
            return false;
        }
        if self.grammar_ready_count.load(Ordering::Acquire) > 0 {
            return true;
        }
        if self
            .peers
            .iter()
            .any(|peer| peer.channel.has_complete_buffered_packet())
        {
            return true;
        }
        // A local fence wake on an active frame cannot signal peer READY for a
        // second, uncommitted frame, an in-flight KV migration, or pending
        // replicated grammar masks; service peer sockets instead of local.park().
        let awaiting_grammar_masks = self
            .pending
            .iter()
            .any(|frame| frame.committed && frame.grammar_dma_rows > 0 && !frame.grammar_masks_sent);
        let awaiting_peer_handoff = self.local.outstanding() == 0
            || self.pending.iter().any(|frame| !frame.committed)
            || awaiting_grammar_masks;
        #[cfg(unix)]
        {
            let slice = if self.pending.is_empty() {
                // Only KV migration is in flight: start with a short poll slice when local rank 0
                // is copying so small local batches complete promptly, then widen to the standard
                // handoff slice.
                let local_busy = self.migration.as_ref().is_some_and(|m| !m.local_done);
                Some(if local_busy {
                    migration_poll_slice(self.last_activity.elapsed())
                        .min(COORDINATOR_HANDOFF_POLL_SLICE)
                } else {
                    COORDINATOR_HANDOFF_POLL_SLICE
                })
            } else if awaiting_grammar_masks {
                Some(Duration::from_micros(50))
            } else if awaiting_peer_handoff {
                Some(COORDINATOR_HANDOFF_POLL_SLICE)
            } else {
                self.local.park_sleep_hint()
            };
            if let Some(slice) = slice {
                if self.last_activity.elapsed() < HANDOFF_SPIN_BUDGET {
                    return false;
                }
                let mut fds = [0 as std::os::fd::RawFd; 16];
                let mut fd_count = 0usize;
                for (index, peer) in self.peers.iter().enumerate() {
                    let waited_frame = self.pending.iter().any(|frame| {
                        !frame.coord_local
                            && ((!frame.committed && !frame.ready[index])
                                || (frame.committed && frame.completions[index + 1].is_none()))
                    });
                    let waited_migration = self
                        .migration
                        .as_ref()
                        .is_some_and(|m| !m.peer_done[index]);
                    if (waited_frame || waited_migration) && fd_count < fds.len() {
                        fds[fd_count] = peer.channel.stream.raw_fd();
                        fd_count += 1;
                    }
                }
                if fd_count > 0 {
                    return RankStream::poll_any_readable(&fds[..fd_count], slice).is_ok();
                }
            }
        }
        if self.pending.is_empty() || awaiting_peer_handoff {
            return false;
        }
        self.local.park()
    }

    fn manifest(&self) -> &ExecutionManifest {
        self.local.manifest()
    }

    fn can_submit(&self, grammar: bool) -> bool {
        self.poison.is_none()
            && self.shutdown.is_none()
            && !(self.reset_pending && (!self.pending.is_empty() || self.migration.is_some()))
            && window_available(&self.pending, grammar, self.local.manifest())
            && self.local.can_submit(grammar)
    }

    fn can_submit_step(
        &self,
        graph: usize,
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> bool {
        self.poison.is_none()
            && self.shutdown.is_none()
            && !(self.reset_pending && (!self.pending.is_empty() || self.migration.is_some()))
            && protocol::can_submit_pending_step(
                &self.pending,
                graph,
                requires_empty_queue,
                blocks_following,
                self.local.manifest(),
            )
            && self
                .local
                .can_submit_step(graph, requires_empty_queue, blocks_following)
    }

    fn next_fence(&self) -> Result<Fence> {
        if let Some(error) = &self.poison {
            return Err(error.clone());
        }
        if self.shutdown.is_some() {
            return Err(invalid("tensor-parallel executor is closed"));
        }
        match self.pending.back() {
            Some(frame) if !frame.committed => Ok(Fence(frame.fence.0 + 1)),
            _ => self.local.next_fence(),
        }
    }

    fn submit(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        grammar: bool,
    ) -> Result<Option<Fence>> {
        let (requires_empty_queue, blocks_following) =
            protocol::single_flag_step_barriers(self.local.manifest(), graph, grammar);
        self.submit_step(graph, uploads, requires_empty_queue, blocks_following)
    }

    fn submit_step(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> Result<Option<Fence>> {
        self.submit_step_with_sideband(
            graph,
            uploads,
            requires_empty_queue,
            blocks_following,
            StepSideband::default(),
        )
    }

    fn is_coord_local_graph(&self, graph: usize) -> bool {
        self.hub_spoke
            && self
                .peer_graph_map
                .first()
                .is_some_and(|m| m.get(graph).copied().flatten().is_none())
    }

    fn submit_step_with_sideband(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
        sideband: StepSideband,
    ) -> Result<Option<Fence>> {
        if let Some(error) = &self.poison {
            return Err(error.clone());
        }
        if self.shutdown.is_some() {
            return Err(invalid("tensor-parallel executor is closed"));
        }
        let mut wd_guard = WatchdogCallGuard::enter(
            &self.watchdog_state,
            !self.pending.is_empty() || self.migration.is_some(),
        );
        let Some(descriptor) = self.local.manifest().graphs.get(graph) else {
            return Err(Error::execution(
                crate::ExecutionError::Upload,
                "graph index out of range",
            ));
        };
        let (requires_empty_queue, blocks_following) =
            protocol::effective_step_barriers(descriptor, requires_empty_queue, blocks_following);
        let graph_grammar_delivery = descriptor.grammar_delivery;
        let graph_sampling_rows = descriptor.sampling_rows();
        if !self.can_submit_step(graph, requires_empty_queue, blocks_following) {
            return Ok(None);
        }
        if self.pending.is_empty()
            && (self.reset_pending || self.local.needs_collective_rollover())
        {
            if self.migration.is_some() {
                self.reset_pending = true;
                return Ok(None);
            }
            self.rollover_collectives()?;
        }
        let Some(fence) = (match self.local.validate_submission_step_with_sideband(
            graph,
            uploads,
            requires_empty_queue,
            blocks_following,
            &sideband.persistent_uploads,
        ) {
            Ok(fence) => fence,
            Err(error) => {
                if let Some(poison) = self.local.poison_error() {
                    self.poison = Some(poison);
                }
                return Err(error);
            }
        }) else {
            return Ok(None);
        };
        let grammar_dma_rows = if graph_grammar_delivery
            && let Some(gd) = &self.local.manifest().grammar_delivery
        {
            gd.controller
                .resolve_and_stage_step_hint(fence.0, graph_sampling_rows)
        } else {
            0
        };
        let queued = !self.pending.is_empty();
        if self.is_coord_local_graph(graph) {
            match self.local.submit_step_with_sideband(
                graph,
                uploads,
                requires_empty_queue,
                blocks_following,
                &sideband.persistent_uploads,
            ) {
                Ok(Some(submitted)) if submitted == fence => {}
                Ok(Some(_)) => {
                    if graph_grammar_delivery
                        && let Some(gd) = &self.local.manifest().grammar_delivery
                    {
                        gd.controller.clear_step_hint(fence.0);
                    }
                    let error = invalid("rank-zero coordinator-local submission fence changed");
                    self.poison = Some(error.clone());
                    return Err(error);
                }
                Ok(None) => {
                    if graph_grammar_delivery
                        && let Some(gd) = &self.local.manifest().grammar_delivery
                    {
                        gd.controller.clear_step_hint(fence.0);
                    }
                    return Ok(None);
                }
                Err(error) => {
                    if graph_grammar_delivery
                        && let Some(gd) = &self.local.manifest().grammar_delivery
                    {
                        gd.controller.clear_step_hint(fence.0);
                    }
                    if let Some(poison) = self.local.poison_error() {
                        self.poison = Some(poison);
                    }
                    return Err(error);
                }
            }
            if !queued {
                self.last_poll = Some(Instant::now());
            }
            let mut completions = Vec::with_capacity(self.peers.len() + 1);
            completions.push(None);
            for _ in 0..self.peers.len() {
                completions.push(Some(empty_peer_completion(fence, graph)));
            }
            self.pending.push_back(Pending {
                fence,
                graph,
                coord_local: true,
                peer_fence: None,
                requires_empty_queue,
                blocks_following,
                grammar_dma_rows,
                grammar_masks_sent: grammar_dma_rows == 0,
                dispatched: Instant::now(),
                committed: true,
                queued,
                uploads: Vec::new(),
                sideband: StepSideband::default(),
                ready: vec![true; self.peers.len()],
                completions,
                peer_output_digests: vec![Vec::new(); self.peers.len()],
            });
            #[cfg(unix)]
            {
                self.last_activity = Instant::now();
            }
            self.watchdog_state.record_progress();
            wd_guard.keep_busy = true;
            return Ok(Some(fence));
        }
        let peer_fence = if self.hub_spoke {
            if self.next_peer_fence > i64::MAX as u64 {
                if graph_grammar_delivery
                    && let Some(gd) = &self.local.manifest().grammar_delivery
                {
                    gd.controller.clear_step_hint(fence.0);
                }
                return Err(Error::execution(
                    crate::ExecutionError::Capacity,
                    "hub-and-spoke peer submission sequence exhausted",
                ));
            }
            Fence(self.next_peer_fence)
        } else {
            fence
        };
        let result = if self.hub_spoke {
            let mut send_res = Ok(());
            for (peer_idx, peer) in self.peers.iter_mut().enumerate() {
                let Some(peer_graph) = self.peer_graph_map[peer_idx]
                    .get(graph)
                    .copied()
                    .flatten()
                else {
                    send_res = Err(invalid(format!(
                        "hub-and-spoke peer {} lacks graph mapping for coordinator graph {graph}",
                        peer_idx + 1
                    )));
                    break;
                };
                if let Err(err) = wire::prepare_hub_spoke_into(
                    &mut self.prepare_buf,
                    peer_fence,
                    peer_graph,
                    requires_empty_queue,
                    blocks_following,
                    |tag, bytes| peer.channel.send(tag, bytes),
                ) {
                    send_res = Err(err);
                    break;
                }
            }
            send_res
        } else {
            wire::prepare_with_grammar_and_sideband_into(
                &mut self.prepare_buf,
                self.local.manifest(),
                fence,
                graph,
                requires_empty_queue,
                blocks_following,
                grammar_dma_rows,
                uploads,
                &sideband,
                |tag, bytes| {
                    for peer in &mut self.peers {
                        peer.channel.send(tag, bytes)?;
                    }
                    Ok(())
                },
            )
        };
        if let Err(error) = result {
            if graph_grammar_delivery
                && let Some(gd) = &self.local.manifest().grammar_delivery
            {
                gd.controller.clear_step_hint(fence.0);
            }
            self.poison = Some(error.clone());
            return Err(error);
        }
        if self.hub_spoke {
            self.next_peer_fence += 1;
        }
        if !queued {
            self.last_poll = Some(Instant::now());
        }
        self.pending.push_back(Pending {
            fence,
            graph,
            coord_local: false,
            peer_fence: Some(peer_fence),
            requires_empty_queue,
            blocks_following,
            grammar_dma_rows,
            grammar_masks_sent: grammar_dma_rows == 0,
            dispatched: Instant::now(),
            committed: false,
            queued,
            uploads: uploads
                .iter()
                .map(|u| OwnedUpload {
                    buffer: u.buffer.to_owned(),
                    offset: u.offset,
                    bytes: u.bytes.to_vec(),
                })
                .collect(),
            sideband,
            ready: vec![false; self.peers.len()],
            completions: (0..=self.peers.len()).map(|_| None).collect(),
            peer_output_digests: vec![Vec::new(); self.peers.len()],
        });
        #[cfg(unix)]
        {
            self.last_activity = Instant::now();
        }
        self.watchdog_state.record_progress();
        wd_guard.keep_busy = true;
        Ok(Some(fence))
    }

    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    fn start_kv_migration(
        &mut self,
        pairs: &[(crate::cache::PageId, crate::cache::PageId)],
        priority: OffloadPriority,
        required_fence: Fence,
    ) -> Result<KvMigrationStart> {
        if let Some(error) = &self.poison {
            return Err(error.clone());
        }
        if self.shutdown.is_some() {
            return Err(invalid("tensor-parallel executor is closed"));
        }
        if self.migration.is_some() {
            return Err(invalid("KV page migration is already in flight"));
        }
        if pairs.is_empty() {
            return Ok(KvMigrationStart::Completed);
        }
        let mut wd_guard = WatchdogCallGuard::enter(&self.watchdog_state, !self.pending.is_empty());
        if self.pending.is_empty() && self.reset_pending {
            self.rollover_collectives()?;
        }
        // Dispatch to peers before starting local rank 0 so peer ranks overlap immediately.
        let payload = encode_kv_migration_request(pairs, priority, required_fence);
        for peer in &mut self.peers {
            if let Err(error) = peer.channel.send(MIGRATE_KV, &payload) {
                self.poison = Some(error.clone());
                return Err(error);
            }
        }
        let (local_done, first_error) =
            match self.local.start_kv_migration(pairs, priority, required_fence) {
                Ok(KvMigrationStart::Completed) => (true, None),
                Ok(KvMigrationStart::Pending) => (false, None),
                Err(error) => (true, Some(error)),
            };
        #[cfg(unix)]
        {
            self.last_activity = Instant::now();
        }
        self.watchdog_state.record_progress();
        if local_done && self.peers.is_empty() {
            if let Some(error) = first_error {
                return Err(error);
            }
            return Ok(KvMigrationStart::Completed);
        }
        self.migration = Some(InFlightParallelMigration {
            local_done,
            peer_done: vec![false; self.peers.len()],
            first_error,
            started: Instant::now(),
        });
        wd_guard.keep_busy = true;
        Ok(KvMigrationStart::Pending)
    }

    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    fn poll_kv_migration(&mut self) -> Result<Option<KvMigrationOutcome>> {
        if self.migration.is_none() {
            return Ok(None);
        }
        if let Some(error) = &self.poison {
            return Err(error.clone());
        }
        if self.shutdown.is_some() {
            return Err(invalid("tensor-parallel executor is closed"));
        }
        let mut wd_guard = WatchdogCallGuard::enter(&self.watchdog_state, true);
        if let Err(error) = self.poll_peer_channels() {
            self.poison = Some(error.clone());
            self.migration = None;
            return Err(error);
        }
        if let Some(state) = self.migration.as_mut()
            && !state.local_done
        {
            match self.local.poll_kv_migration() {
                Ok(Some(outcome)) => {
                    state.local_done = true;
                    if let Err(error) = outcome.result {
                        if !outcome.drained {
                            self.poison = Some(error.clone());
                            self.migration = None;
                            return Err(error);
                        }
                        state.first_error.get_or_insert(error);
                    }
                }
                Ok(None) => {}
                Err(error) => {
                    self.poison = Some(error.clone());
                    self.migration = None;
                    return Err(error);
                }
            }
        }
        let finished = self
            .migration
            .as_ref()
            .is_some_and(|s| s.local_done && s.peer_done.iter().all(|&done| done));
        if finished {
            let state = self.migration.take().unwrap();
            self.watchdog_state.record_progress();
            wd_guard.keep_busy = !self.pending.is_empty();
            if let Some(error) = state.first_error {
                return Ok(Some(KvMigrationOutcome::err(error, true)));
            }
            return Ok(Some(KvMigrationOutcome::ok()));
        }
        if let Some(state) = self.migration.as_ref()
            && state.started.elapsed() > self.timeout
        {
            let error = invalid("rank KV migration response deadline expired");
            self.poison = Some(error.clone());
            self.migration = None;
            return Err(error);
        }
        wd_guard.keep_busy = true;
        Ok(None)
    }

    /// Starts a migration and polls it to completion.
    #[cfg(test)]
    fn migrate_kv_pages(
        &mut self,
        pairs: &[(crate::cache::PageId, crate::cache::PageId)],
    ) -> Result<()> {
        let _wd_guard = WatchdogCallGuard::enter(&self.watchdog_state, false);
        match self.start_kv_migration(pairs, OffloadPriority::Urgent, Fence(0))? {
            KvMigrationStart::Completed => Ok(()),
            KvMigrationStart::Pending => loop {
                if let Some(outcome) = self.poll_kv_migration()? {
                    if let Err(error) = outcome.result {
                        self.poison = Some(error.clone());
                        return Err(error);
                    }
                    return Ok(());
                }
                if !self.park() {
                    std::thread::sleep(Duration::from_micros(50));
                }
            },
        }
    }

    fn poll(&mut self) -> Result<Option<FrameCompletion>> {
        self.poll_inner(true)
    }

    fn poll_inner(&mut self, allow_rollover: bool) -> Result<Option<FrameCompletion>> {
        if let Some(error) = &self.poison {
            return Err(error.clone());
        }
        if self.shutdown.is_some() {
            return Err(invalid("tensor-parallel executor is closed"));
        }
        let mut wd_guard = WatchdogCallGuard::enter(
            &self.watchdog_state,
            !self.pending.is_empty() || self.migration.is_some(),
        );
        let outcome = match self.poll_ranks(allow_rollover) {
            Ok(None) => Ok(None),
            Ok(Some(completion)) => {
                self.watchdog_state.record_progress();
                Ok(Some(completion))
            }
            Err(error) => {
                self.poison = Some(error.clone());
                Err(error)
            }
        };
        wd_guard.keep_busy = !self.pending.is_empty() || self.migration.is_some();
        outcome
    }

    fn poll_peer_channels(&mut self) -> Result<()> {
        for (index, peer) in self.peers.iter_mut().enumerate() {
            peer.channel.nonblocking(true)?;
            let result = (|| -> Result<()> {
                while let Some((tag, bytes)) = peer.channel.poll()? {
                    if tag == READY {
                        let (fence, graph) = read_identity(&bytes)?;
                        if self.hub_spoke {
                            let frame = self
                                .pending
                                .iter_mut()
                                .find(|frame| !frame.coord_local && frame.peer_fence == Some(fence))
                                .ok_or_else(|| {
                                    invalid("unexpected hub-and-spoke rank readiness fence")
                                })?;
                            if self.peer_graph_map[index].get(frame.graph).copied().flatten()
                                != Some(graph)
                                || frame.ready[index]
                                || frame.committed
                            {
                                return Err(invalid(
                                    "hub-and-spoke rank readiness identity or state differs",
                                ));
                            }
                            frame.ready[index] = true;
                        } else {
                            ready_frame(&mut self.pending, index, fence, graph)?;
                        }
                        #[cfg(unix)]
                        {
                            self.last_activity = Instant::now();
                        }
                        self.watchdog_state.record_progress();
                    } else if tag == COMPLETE {
                        let mut reader = Reader(&bytes);
                        let fence = Fence(reader.number()? as u64);
                        let graph = reader.number()?;
                        let timing = wire::timing(&mut reader)?;
                        let (
                            resolved_fence,
                            resolved_graph,
                            proposal_confidence,
                            speculative_survival,
                            records,
                            output_digests,
                        ) = if self.hub_spoke {
                            if reader.number()? != 0 {
                                return Err(invalid(
                                    "hub-and-spoke peer cannot emit proposal confidence",
                                ));
                            }
                            if reader.number()? != 0 {
                                return Err(invalid(
                                    "hub-and-spoke peer cannot emit speculative survival",
                                ));
                            }
                            reader.end()?;
                            let expected = self
                                .pending
                                .iter()
                                .find(|frame| frame.completions[index + 1].is_none())
                                .ok_or_else(|| invalid("unexpected rank completion"))?;
                            if expected.coord_local
                                || !expected.committed
                                || expected.peer_fence != Some(fence)
                                || self.peer_graph_map[index]
                                    .get(expected.graph)
                                    .copied()
                                    .flatten()
                                    != Some(graph)
                            {
                                return Err(invalid(
                                    "hub-and-spoke rank completion order or identity differs",
                                ));
                            }
                            (
                                expected.fence,
                                expected.graph,
                                None,
                                None,
                                super::transport::CompletionRecords::from(Vec::new()),
                                Vec::new(),
                            )
                        } else {
                            let proposal_confidence = wire::proposal_confidence(
                                &mut reader,
                                self.local.manifest().request_capacity(),
                                self.local.manifest().completion_token_capacity,
                            )?;
                            let speculative_survival = wire::speculative_survival(
                                &mut reader,
                                self.local.manifest().request_capacity(),
                                self.local.manifest().completion_token_capacity,
                            )?;
                            let completion_bytes = self.local.manifest().completion_bytes();
                            if reader.0.len() < completion_bytes {
                                return Err(invalid("rank completion size differs from its ABI"));
                            }
                            let allow_audio_output_samples = self
                                .local
                                .manifest()
                                .allows_audio_output_samples(graph);
                            let records = super::transport::decode_records_with_options(
                                reader.bytes(completion_bytes)?,
                                fence,
                                self.local.manifest().request_capacity(),
                                self.local.manifest().completion_fields(),
                                allow_audio_output_samples,
                            )?;
                            let output_digests =
                                wire::output_digests(&mut reader, self.local.manifest(), graph)?;
                            reader.end()?;
                            (
                                fence,
                                graph,
                                proposal_confidence,
                                speculative_survival,
                                records,
                                output_digests,
                            )
                        };
                        let completion = FrameCompletion {
                            logprobs: None,
                            prompt_logprobs: None,
                            proposal_confidence,
                            speculative_survival,
                            outputs: Vec::new(),
                            video_outputs: Vec::new(),
                            fence: resolved_fence,
                            graph_index: resolved_graph,
                            timing,
                            records,
                        };
                        protocol::record_peer_completion(&mut self.pending, index, completion)?;
                        if let Some(frame) = self
                            .pending
                            .iter_mut()
                            .find(|frame| frame.fence == resolved_fence)
                        {
                            frame.peer_output_digests[index] = output_digests;
                        }
                        #[cfg(unix)]
                        {
                            self.last_activity = Instant::now();
                        }
                        self.watchdog_state.record_progress();
                    } else if tag == MIGRATED_KV {
                        let outcome = decode_kv_migration_outcome(index + 1, &bytes)?;
                        let Some(state) = self.migration.as_mut() else {
                            return Err(invalid(format!(
                                "rank {} sent unexpected KV migration reply with no migration in flight",
                                index + 1
                            )));
                        };
                        if state.peer_done[index] {
                            return Err(invalid(format!(
                                "rank {} sent duplicate KV migration reply",
                                index + 1
                            )));
                        }
                        state.peer_done[index] = true;
                        #[cfg(unix)]
                        {
                            self.last_activity = Instant::now();
                        }
                        self.watchdog_state.record_progress();
                        if let Err(error) = outcome.result {
                            if !outcome.drained {
                                // The peer's copy stream did not drain and the peer stops serving.
                                // Fail immediately so `poll_ranks` poisons before committing any
                                // READY frame and `poll_kv_migration` blocks further submissions.
                                self.migration = None;
                                return Err(error);
                            }
                            state.first_error.get_or_insert(error);
                        }
                    } else {
                        return Err(invalid("unexpected rank message"));
                    }
                }
                Ok(())
            })();
            #[cfg(not(unix))]
            peer.channel.nonblocking(false)?;
            result?;
        }
        Ok(())
    }

    fn flush_grammar_masks(&mut self) -> Result<()> {
        if self.hub_spoke {
            return Ok(());
        }
        let Some(rx) = self.grammar_rx.as_ref() else {
            return Ok(());
        };
        while let Ok(frame) = rx.try_recv() {
            self.grammar_ready_count.fetch_sub(1, Ordering::AcqRel);
            wire::encode_grammar_masks_into(&mut self.grammar_buf, &frame);
            for peer in &mut self.peers {
                peer.channel.send(GRAMMAR_MASKS, &self.grammar_buf)?;
            }
            if let Some(pending) = self
                .pending
                .iter_mut()
                .find(|pending| pending.fence.0 == frame.sequence)
            {
                pending.grammar_masks_sent = true;
            }
            #[cfg(unix)]
            {
                self.last_activity = Instant::now();
            }
            self.watchdog_state.record_progress();
        }
        Ok(())
    }

    fn poll_ranks(&mut self, allow_rollover: bool) -> Result<Option<FrameCompletion>> {
        self.flush_grammar_masks()?;
        if allow_rollover
            && self.reset_pending
            && self.pending.is_empty()
            && self.migration.is_none()
        {
            self.rollover_collectives()?;
        }
        if self.pending.is_empty() {
            self.last_poll = None;
            // When only a KV migration is active, `poll_kv_migration()` services peer sockets once
            // per worker tick; avoid duplicating socket reads inside `poll_ranks()`.
            if self.migration.is_none() {
                self.poll_peer_channels()?;
            }
            return Ok(None);
        }
        const HOST_POLL_STALL_WARN_THRESHOLD: Duration = Duration::from_secs(1);
        let now = Instant::now();
        let prev_poll = self.last_poll.replace(now);
        if let Some(prev) = prev_poll {
            let gap = now.saturating_duration_since(prev);
            if gap >= HOST_POLL_STALL_WARN_THRESHOLD {
                eprintln!(
                    "warning: tensor-parallel host poll gap of {} ms with {} pending frame(s)",
                    gap.as_millis(),
                    self.pending.len(),
                );
            }
        }
        if let Some(completion) = self.local.poll()? {
            protocol::record_local_completion(&mut self.pending, completion)?;
            #[cfg(unix)]
            {
                self.last_activity = Instant::now();
            }
            self.watchdog_state.record_progress();
        }
        self.poll_peer_channels()?;
        for frame in &mut self.pending {
            if frame.committed { continue; }
            if frame.dispatched.elapsed() > self.timeout {
                // Never commit/launch an uncommitted frame that already exceeded its deadline;
                // preserve FIFO order so it fails once any completed front frame is harvested.
                break;
            }
            if !protocol::ready_to_commit(frame) { break; }
            let uploads = frame.uploads();
            if self.local.validate_submission_step_with_sideband(
                frame.graph,
                &uploads,
                frame.requires_empty_queue,
                frame.blocks_following,
                &frame.sideband.persistent_uploads,
            )? != Some(frame.fence)
            {
                return Err(invalid("rank-zero reservation changed before commit"));
            }
            let peer_maps = &self.peer_graph_map;
            let mut peer_idx = 0usize;
            let hub_spoke = self.hub_spoke;
            let commit_fence = if hub_spoke {
                frame.peer_fence.ok_or_else(|| {
                    invalid("missing peer fence for hub-and-spoke remote frame")
                })?
            } else {
                frame.fence
            };
            protocol::commit_and_launch(
                &mut self.peers,
                |peer| {
                    let target_graph = if hub_spoke {
                        let pg = peer_maps[peer_idx]
                            .get(frame.graph)
                            .copied()
                            .flatten()
                            .ok_or_else(|| {
                                invalid("missing peer graph mapping for hub-and-spoke commit")
                            })?;
                        peer_idx += 1;
                        pg
                    } else {
                        frame.graph
                    };
                    let payload = identity(commit_fence, target_graph);
                    peer.channel.send(COMMIT, &payload)
                },
                || {
                    if self.local.submit_step_with_sideband(
                        frame.graph,
                        &uploads,
                        frame.requires_empty_queue,
                        frame.blocks_following,
                        &frame.sideband.persistent_uploads,
                    )? != Some(frame.fence)
                    {
                        return Err(invalid(
                            "rank-zero submission changed after coordinated validation",
                        ));
                    }
                    Ok(())
                },
            )?;
            frame.committed = true;
            #[cfg(unix)]
            {
                self.last_activity = Instant::now();
            }
            self.watchdog_state.record_progress();
        }
        self.flush_grammar_masks()?;
        let Some(mut frame) = protocol::pop_completed_front(&mut self.pending) else {
            if let Some((frame, elapsed)) = self.pending.iter().find_map(|frame| {
                let elapsed = frame.dispatched.elapsed();
                (elapsed > self.timeout).then_some((frame, elapsed))
            }) {
                return Err(invalid(protocol::format_completion_deadline_error(
                    frame,
                    self.local.manifest(),
                    elapsed,
                    self.pending.len(),
                )));
            }
            self.last_poll = (!self.pending.is_empty()).then_some(now);
            return Ok(None);
        };
        self.last_poll = (!self.pending.is_empty()).then_some(now);
        let rescued_elapsed = frame.dispatched.elapsed();
        if rescued_elapsed > self.timeout {
            eprintln!(
                "warning: tensor-parallel frame rescued past completion deadline (graph_index={}, fence={}, elapsed_ms={}, timeout_ms={})",
                frame.graph,
                frame.fence.0,
                rescued_elapsed.as_millis(),
                self.timeout.as_millis(),
            );
        }
        let mut root = frame.completions[0].take().unwrap();
        if !frame.coord_local {
            let descriptor = &self.local.manifest().graphs[root.graph_index];
            let root_digests = if !self.hub_spoke {
                protocol::root_output_digests(&root, self.local.manifest())?
            } else {
                Vec::new()
            };
            let peer_digests = frame.peer_output_digests;
            for (index, completion) in frame.completions.into_iter().skip(1).enumerate() {
                let completion = completion.unwrap();
                if !self.hub_spoke {
                    let agreement = if uses_speculative_agreement(descriptor) {
                        agree_speculative
                    } else {
                        agree
                    };
                    agreement(&root, &completion)
                        .map_err(|error| invalid(format!("rank {}: {error}", index + 1)))?;
                    protocol::agree_output_digests(&root_digests, &peer_digests[index])
                        .map_err(|error| invalid(format!("rank {}: {error}", index + 1)))?;
                    root.timing.merge_rank(index + 1, completion.timing)?;
                } else {
                    root.timing.gpu_ns[index + 1] = completion.timing.gpu_ns[0];
                }
            }
        }
        root.timing.queued = frame.queued;
        root.timing.wall_ns = frame.dispatched.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        if allow_rollover && self.local.needs_collective_rollover() {
            self.reset_pending = true;
        }
        Ok(Some(root))
    }

    /// Coordinate a two-phase collective sequence rollover across rank zero and all peers while
    /// idle: first pause and drain every rank's GPU stream and RDMA proxy, then reset device
    /// counters, host control/flag regions, and proxy workers before resuming submissions.
    fn rollover_collectives(&mut self) -> Result<()> {
        if let Some(error) = &self.poison {
            return Err(error.clone());
        }
        if !self.pending.is_empty() || self.local.outstanding() != 0 || self.migration.is_some() {
            let error = invalid("cannot roll over collectives while frames or KV migrations are outstanding");
            self.poison = Some(error.clone());
            return Err(error);
        }
        self.watchdog_state.record_progress();
        let operation = (|| -> Result<()> {
            let deadline = Instant::now() + self.timeout.max(Duration::from_secs(1));

            // Barrier 1: pause and drain every rank before any rank zeroes control/flag memory
            // or device counters.
            for peer in &mut self.peers {
                peer.channel.send(PAUSE_ROCE, &[])?;
            }
            self.local.pause_collectives()?;
            for peer in &mut self.peers {
                let reply = peer
                    .channel
                    .receive_until(PAUSED_ROCE, deadline)
                    .map_err(|error| invalid(format!("rank RoCE pause barrier failed: {error}")))?;
                if !reply.is_empty() {
                    return Err(invalid("unexpected rank RoCE pause reply payload"));
                }
            }
            self.watchdog_state.record_progress();

            // Barrier 2: every rank is now paused with zero GPU kernels and zero RDMA WRs in
            // flight. Reset counters, zero host control/flag slices, and restart all proxies.
            for peer in &mut self.peers {
                peer.channel.send(RESET_ROCE, &[])?;
            }
            self.local.reset_collectives()?;
            for peer in &mut self.peers {
                let reply = peer
                    .channel
                    .receive_until(RESUMED_ROCE, deadline)
                    .map_err(|error| invalid(format!("rank RoCE reset barrier failed: {error}")))?;
                if !reply.is_empty() {
                    return Err(invalid("unexpected rank RoCE reset reply payload"));
                }
            }
            self.watchdog_state.record_progress();
            Ok(())
        })();
        match operation {
            Ok(()) => {
                self.reset_pending = false;
                Ok(())
            }
            Err(error) => {
                self.poison = Some(error.clone());
                Err(error)
            }
        }
    }

    #[cfg(any(feature = "server", test))]
    fn synchronize_idle(&self) -> Result<()> {
        if !self.pending.is_empty() || self.local.outstanding() != 0 || self.migration.is_some() {
            return Err(invalid(
                "cannot synchronize parallel executor while frames or KV migrations are outstanding",
            ));
        }
        self.local.synchronize_idle()
    }

    #[cfg(any(feature = "server", test))]
    fn world_size(&self) -> usize {
        self.peers.len() + 1
    }

    /// Upload distinct persistent buffer slices to rank zero and every peer rank in parallel
    /// while the execution queue is idle.
    #[cfg(any(feature = "server", test))]
    fn upload_rank_buffers(&mut self, mut per_rank: Vec<Vec<OwnedUpload>>) -> Result<()> {
        if let Some(error) = &self.poison {
            return Err(error.clone());
        }
        if self.shutdown.is_some() {
            return Err(invalid("tensor-parallel executor is closed"));
        }
        let world_size = self.world_size();
        if per_rank.len() != world_size {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "rank buffer upload expected {world_size} rank payloads, got {}",
                    per_rank.len()
                ),
            ));
        }
        if !self.pending.is_empty() || self.local.outstanding() != 0 || self.migration.is_some() {
            return Err(Error::execution(
                crate::ExecutionError::State,
                "cannot upload rank buffers while frames or KV migrations are outstanding",
            ));
        }
        // Validate every rank's uploads against rank zero's manifest layout before sending
        // anything on the wire (every peer's HELLO layout matched rank zero at startup).
        let layout = rank_buffer_layout(self.local.manifest());
        for (rank_idx, uploads) in per_rank.iter().enumerate() {
            for upload in uploads {
                let Some(entry) = layout.iter().find(|entry| entry.name == upload.buffer) else {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        format!(
                            "rank {rank_idx} buffer upload references unknown buffer {:?}",
                            upload.buffer
                        ),
                    ));
                };
                if !upload.offset.is_multiple_of(entry.align)
                    || !upload.bytes.len().is_multiple_of(entry.align)
                {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        format!(
                            "rank {rank_idx} buffer upload to {:?} is not aligned to dtype size {}",
                            upload.buffer, entry.align
                        ),
                    ));
                }
                if upload
                    .offset
                    .checked_add(upload.bytes.len())
                    .is_none_or(|end| end > entry.nbytes)
                {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        format!(
                            "rank {rank_idx} buffer upload to {:?} exceeds buffer extent {}",
                            upload.buffer, entry.nbytes
                        ),
                    ));
                }
            }
        }
        self.watchdog_state.record_progress();
        let rank0_uploads = per_rank.remove(0);
        let deadline = Instant::now() + self.timeout.max(Duration::from_secs(1));
        let watchdog = self.watchdog_state.clone();
        let layout_ref = &layout;
        let (local_result, peer_results) = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(self.peers.len());
            for (peer_idx, (peer, uploads)) in
                self.peers.iter_mut().zip(per_rank.into_iter()).enumerate()
            {
                let rank = peer_idx + 1;
                let wd = watchdog.clone();
                handles.push(scope.spawn(move || -> (usize, Result<()>) {
                    let outcome = (|| -> Result<()> {
                        #[cfg(not(unix))]
                        peer.channel.nonblocking(false)?;
                        let mut packet = Vec::new();
                        encode_rank_buffer_uploads_into(
                            &mut packet,
                            layout_ref,
                            &uploads,
                            |tag, data| {
                                peer.channel.send(tag, data)?;
                                wd.record_progress();
                                Ok(())
                            },
                        )?;
                        let reply = peer
                            .channel
                            .receive_until(UPLOADED_RANK_BUFFERS, deadline)?;
                        wd.record_progress();
                        let rest = decode_recoverable_status(rank, &reply)?;
                        Reader(rest).end()?;
                        Ok(())
                    })();
                    (rank, outcome)
                }));
            }
            let borrowed: Vec<Upload<'_>> = rank0_uploads
                .iter()
                .map(|upload| Upload {
                    buffer: &upload.buffer,
                    offset: upload.offset,
                    bytes: &upload.bytes,
                })
                .collect();
            let local_result = self.local.upload_buffers(&borrowed);
            watchdog.record_progress();
            let mut peer_results = Vec::with_capacity(handles.len());
            for handle in handles {
                match handle.join() {
                    Ok(item) => peer_results.push(item),
                    Err(_) => peer_results.push((
                        0,
                        Err(invalid("rank buffer upload worker thread panicked")),
                    )),
                }
            }
            (local_result, peer_results)
        });
        let mut fatal_error: Option<Error> = None;
        let mut recoverable_error: Option<Error> = None;
        let mut record_err = |err: Error| match err {
            err @ Error::Admission(_) => {
                recoverable_error.get_or_insert(err);
            }
            err => {
                fatal_error.get_or_insert(err);
            }
        };
        if let Err(err) = local_result {
            record_err(err);
        }
        for (_rank, result) in peer_results {
            if let Err(err) = result {
                record_err(err);
            }
        }
        if let Some(err) = fatal_error {
            self.poison = Some(err.clone());
            return Err(err);
        }
        if let Some(err) = recoverable_error {
            return Err(err);
        }
        self.watchdog_state.record_progress();
        Ok(())
    }

    /// Broadcast a CPU shadow Engram overlay snapshot (or clear `None`) to every peer process
    /// in parallel while the execution queue is idle.
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    fn set_engram_overlay(
        &mut self,
        state: Option<&crate::engram::EngramOverlayState>,
    ) -> Result<()> {
        if let Some(error) = &self.poison {
            return Err(error.clone());
        }
        if self.shutdown.is_some() {
            return Err(invalid("tensor-parallel executor is closed"));
        }
        if !self.pending.is_empty() || self.local.outstanding() != 0 || self.migration.is_some() {
            return Err(Error::execution(
                crate::ExecutionError::State,
                "cannot update peer Engram overlay while frames or KV migrations are outstanding",
            ));
        }
        let encoded = crate::engram::encode_engram_overlay_state(state);
        self.watchdog_state.record_progress();
        let deadline = Instant::now() + self.timeout.max(Duration::from_secs(1));
        let watchdog = self.watchdog_state.clone();
        let payload_ref = encoded.as_slice();
        let peer_results = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(self.peers.len());
            for (peer_idx, peer) in self.peers.iter_mut().enumerate() {
                let rank = peer_idx + 1;
                let wd = watchdog.clone();
                handles.push(scope.spawn(move || -> (usize, Result<()>) {
                    let outcome = (|| -> Result<()> {
                        #[cfg(not(unix))]
                        peer.channel.nonblocking(false)?;
                        send_engram_overlay_bytes(payload_ref, |tag, data| {
                            peer.channel.send(tag, data)?;
                            wd.record_progress();
                            Ok(())
                        })?;
                        let reply = peer
                            .channel
                            .receive_until(ENGRAM_OVERLAY_ACK, deadline)?;
                        wd.record_progress();
                        let rest = decode_recoverable_status(rank, &reply)?;
                        Reader(rest).end()?;
                        Ok(())
                    })();
                    (rank, outcome)
                }));
            }
            let mut results = Vec::with_capacity(handles.len());
            for handle in handles {
                match handle.join() {
                    Ok(item) => results.push(item),
                    Err(_) => results.push((
                        0,
                        Err(invalid("rank Engram overlay broadcast thread panicked")),
                    )),
                }
            }
            results
        });
        for (_rank, result) in peer_results {
            if let Err(err) = result {
                if !matches!(err, Error::Admission(_)) {
                    self.poison = Some(err.clone());
                }
                return Err(err);
            }
        }
        self.watchdog_state.record_progress();
        Ok(())
    }

    #[cfg(any(feature = "server", test))]
    fn read_rank0_buffer(
        &mut self,
        buffer: &str,
        offset: usize,
        nbytes: usize,
    ) -> Result<Vec<u8>> {
        if let Some(error) = &self.poison {
            return Err(error.clone());
        }
        if self.shutdown.is_some() {
            return Err(invalid("tensor-parallel executor is closed"));
        }
        if !self.pending.is_empty() || self.local.outstanding() != 0 || self.migration.is_some() {
            return Err(Error::execution(
                crate::ExecutionError::State,
                "cannot read rank-0 buffer while frames or KV migrations are outstanding",
            ));
        }
        self.local.read_buffer(buffer, offset, nbytes)
    }

    /// Broadcast an idle control message to every peer and collect every reply within `timeout`.
    ///
    /// Transport/framing failures poison the coordinator. Recoverable peer rejections encoded in
    /// the reply body are returned without poisoning so callers can roll back or retry cleanly.
    #[cfg(any(feature = "server", test))]
    fn exchange_idle_peers(
        &mut self,
        sync_local: bool,
        send_tag: u8,
        payload: &[u8],
        reply_tag: u8,
        timeout: Duration,
    ) -> Result<Vec<Vec<u8>>> {
        if let Some(error) = &self.poison {
            return Err(error.clone());
        }
        if !self.pending.is_empty() || self.local.outstanding() != 0 || self.migration.is_some() {
            return Err(invalid(
                "cannot run idle rank control while frames or KV migrations are outstanding",
            ));
        }
        if sync_local {
            self.local.synchronize_idle()?;
        }
        let deadline = Instant::now() + timeout.max(Duration::from_secs(1));
        let operation = (|| -> Result<Vec<Vec<u8>>> {
            for peer in &mut self.peers {
                #[cfg(not(unix))]
                peer.channel.nonblocking(false)?;
                peer.channel.send(send_tag, payload)?;
            }
            let mut replies = Vec::with_capacity(self.peers.len());
            for peer in &mut self.peers {
                replies.push(peer.channel.receive_until(reply_tag, deadline)?);
            }
            Ok(replies)
        })();
        match operation {
            Ok(replies) => Ok(replies),
            Err(error) => {
                self.poison = Some(error.clone());
                Err(error)
            }
        }
    }

    #[cfg(any(feature = "server", test))]
    fn validate_peers_sleep(&mut self, level: SleepLevel) -> Result<()> {
        let replies = self.exchange_idle_peers(
            false,
            SLEEP,
            &[SLEEP_OP_VALIDATE, level.as_u8()],
            SLEPT,
            TIMEOUT,
        )?;
        let mut recoverable_err: Option<Error> = None;
        for (index, reply) in replies.iter().enumerate() {
            match decode_recoverable_status(index + 1, reply) {
                Ok(payload) => {
                    if let Err(err) = Reader(payload).end() {
                        self.poison = Some(err.clone());
                        return Err(err);
                    }
                }
                Err(err @ Error::Admission(_)) => {
                    if recoverable_err.is_none() {
                        recoverable_err = Some(err);
                    }
                }
                Err(err) => {
                    self.poison = Some(err.clone());
                    return Err(err);
                }
            }
        }
        if let Some(err) = recoverable_err {
            return Err(err);
        }
        Ok(())
    }

    #[cfg(any(feature = "server", test))]
    fn sleep_peers(&mut self, level: SleepLevel, timeout: Duration) -> Result<SleepOutcome> {
        self.sleep_peers_inner(level, timeout, false, true)
    }

    /// Downgrade already-sleeping peers from level 1 to level 2 without ever invoking `wake_peers`
    /// on failure. If every peer rejects with a recoverable admission error, peers stay at level 1
    /// and the coordinator remains healthy; if any peer already dropped level-1 backups while
    /// another peer failed, poison the coordinator and fail closed.
    #[cfg(any(feature = "server", test))]
    fn downgrade_peers(&mut self, timeout: Duration) -> Result<SleepOutcome> {
        self.sleep_peers_inner(SleepLevel::Level2, timeout, true, false)
    }

    #[cfg(any(feature = "server", test))]
    fn sleep_peers_inner(
        &mut self,
        level: SleepLevel,
        timeout: Duration,
        is_downgrade: bool,
        allow_rollback: bool,
    ) -> Result<SleepOutcome> {
        let wait = timeout.saturating_add(SLEEP_TIMEOUT_PAD).max(TIMEOUT);
        let replies = self.exchange_idle_peers(
            !is_downgrade && allow_rollback,
            SLEEP,
            &[SLEEP_OP_EXECUTE, level.as_u8()],
            SLEPT,
            wait,
        )?;
        let mut reclaimed_bytes = 0u64;
        let mut kept_mapped_bytes = 0u64;
        let mut host_backup_bytes = 0u64;
        let mut recoverable_err: Option<Error> = None;
        let mut any_slept = false;
        for (index, reply) in replies.iter().enumerate() {
            match decode_recoverable_status(index + 1, reply) {
                Ok(payload) => {
                    any_slept = true;
                    let parsed = (|| -> Result<(u64, u64, u64)> {
                        let mut reader = Reader(payload);
                        let reclaimed = reader.number()? as u64;
                        let kept = reader.number()? as u64;
                        let backup = reader.number()? as u64;
                        reader.end()?;
                        Ok((reclaimed, kept, backup))
                    })();
                    match parsed {
                        Ok((reclaimed, kept, backup)) => {
                            reclaimed_bytes = reclaimed_bytes.saturating_add(reclaimed);
                            kept_mapped_bytes = kept_mapped_bytes.saturating_add(kept);
                            host_backup_bytes = host_backup_bytes.saturating_add(backup);
                        }
                        Err(err) => {
                            self.poison = Some(err.clone());
                            return Err(err);
                        }
                    }
                }
                Err(err @ Error::Admission(_)) => {
                    if recoverable_err.is_none() {
                        recoverable_err = Some(err);
                    }
                }
                Err(err) => {
                    self.poison = Some(err.clone());
                    return Err(err);
                }
            }
        }
        if let Some(err) = recoverable_err {
            if is_downgrade {
                if any_slept {
                    let split = invalid(format!(
                        "partial level-1 -> level-2 downgrade split peer ranks: {err}"
                    ));
                    self.poison = Some(split.clone());
                    return Err(split);
                }
                return Err(err);
            }
            if any_slept && allow_rollback {
                if self.local.manifest().async_transfers.is_some() {
                    // Sleeping peers unmapped their reloadable DEVICE_POOL slabs while other ranks
                    // stayed awake with live pools; waking only the subset of sleeping peers
                    // cannot safely replay cross-host wake tuning graphs without deadlocking or
                    // leaving uninitialized pools, so fail closed.
                    let split = invalid(format!(
                        "partial sleep split peer ranks on an Execution.async_transfers core: {err}"
                    ));
                    self.poison = Some(split.clone());
                    return Err(split);
                }
                // Roll back peers that already slept so the cluster remains awake and consistent.
                if let Err(wake_err) = self.wake_peers_inner(None, WAKE_TIMEOUT) {
                    let fatal = invalid(format!(
                        "sleep rollback failed to wake already-sleeping peers: {wake_err}"
                    ));
                    self.poison = Some(fatal.clone());
                    return Err(fatal);
                }
            }
            return Err(err);
        }
        Ok(SleepOutcome {
            level: level.as_u8(),
            reclaimed_bytes,
            kept_mapped_bytes,
            host_backup_bytes,
        })
    }

    #[cfg(any(feature = "server", test))]
    fn wake_peers(
        &mut self,
        current_level: SleepLevel,
        timeout: Duration,
    ) -> Result<WakeOutcome> {
        self.wake_peers_inner(Some(current_level), timeout)
    }

    #[cfg(any(feature = "server", test))]
    fn wake_peers_inner(
        &mut self,
        rollback_level: Option<SleepLevel>,
        timeout: Duration,
    ) -> Result<WakeOutcome> {
        let wait = timeout.max(WAKE_TIMEOUT);
        let replies = self.exchange_idle_peers(false, WAKE, &[], WOKEN, wait)?;
        let mut restored_bytes = 0u64;
        let mut recoverable_err: Option<Error> = None;
        let mut any_woken = false;
        for (index, reply) in replies.iter().enumerate() {
            match decode_recoverable_status(index + 1, reply) {
                Ok(payload) => {
                    any_woken = true;
                    let parsed = (|| -> Result<u64> {
                        let mut reader = Reader(payload);
                        let restored = reader.number()? as u64;
                        reader.end()?;
                        Ok(restored)
                    })();
                    match parsed {
                        Ok(restored) => {
                            restored_bytes = restored_bytes.saturating_add(restored);
                        }
                        Err(err) => {
                            self.poison = Some(err.clone());
                            return Err(err);
                        }
                    }
                }
                Err(err @ Error::Admission(_)) => {
                    if recoverable_err.is_none() {
                        recoverable_err = Some(err);
                    }
                }
                Err(err) => {
                    self.poison = Some(err.clone());
                    return Err(err);
                }
            }
        }
        if let Some(err) = recoverable_err {
            if any_woken
                && let Some(level) = rollback_level
                && let Err(resleep_err) = self.sleep_peers_inner(level, WAKE_TIMEOUT, false, false)
            {
                let fatal = invalid(format!(
                    "wake rollback failed to re-sleep already-awake peers after peer rejected ({err}): {resleep_err}"
                ));
                self.poison = Some(fatal.clone());
                return Err(fatal);
            }
            return Err(err);
        }
        Ok(WakeOutcome { restored_bytes })
    }

    /// Coordinate concurrent post-wake `TUNE`/`TUNED` replay across rank zero and every peer for
    /// `Execution.async_transfers` cores after every rank has completed VMM remap, restoration,
    /// and async-transfer channel startup.
    #[cfg(any(feature = "server", test))]
    fn replay_wake_tuning(&mut self, timeout: Duration) -> Result<()> {
        if self.shutdown.is_some() {
            return Err(Error::execution(
                crate::ExecutionError::Closed,
                "executor is closed",
            ));
        }
        if let Some(error) = &self.poison {
            return Err(error.clone());
        }
        if let Some(error) = self.local.poison_error() {
            self.poison = Some(error.clone());
            return Err(error);
        }
        if !self.pending.is_empty() || self.local.outstanding() != 0 || self.migration.is_some() {
            let error = invalid("cannot replay wake tuning while frames or KV migrations are outstanding");
            self.poison = Some(error.clone());
            return Err(error);
        }
        if self.local.manifest().async_transfers.is_none() {
            return Ok(());
        }
        let order = self.local.manifest().referenced_tuning_graphs();
        if !self.hub_spoke && order.is_empty() {
            let error = invalid(
                "multi-host wake for Execution.async_transfers core requires referenced Execution.tuning_graphs",
            );
            self.poison = Some(error.clone());
            return Err(error);
        }
        // Keep the step watchdog idle across wake tuning replay (for example, large NVMe pool
        // pre-warm can take up to 540 s, exceeding the 150 s step stall budget).
        self.watchdog_state.mark_idle();
        self.watchdog_state.record_progress();
        let started = Instant::now();
        let tuning_deadline = started + timeout.min(super::transport::WAKE_TUNING_TIMEOUT);
        let drain_cushion = super::transport::WAKE_TUNING_DRAIN_TIMEOUT + Duration::from_secs(5);
        let socket_deadline = tuning_deadline + drain_cushion;
        let operation = (|| -> Result<()> {
            let mut bytes = Vec::with_capacity(16);
            if self.hub_spoke {
                let Some(remaining) = tuning_deadline
                    .checked_duration_since(Instant::now())
                    .filter(|d| !d.is_zero())
                else {
                    return Err(Error::execution(
                        crate::ExecutionError::Drain,
                        "hub-and-spoke wake tuning exceeded aggregate completion deadline",
                    ));
                };
                if let Some(collectives) = &self.local.manifest().collectives {
                    collectives.check_running()?;
                }
                self.local.manifest().check_async_transfers()?;
                let remaining_ms = remaining
                    .as_millis()
                    .saturating_add(u128::from(remaining.subsec_nanos() % 1_000_000 != 0))
                    .min(super::transport::WAKE_TUNING_TIMEOUT.as_millis())
                    .max(1) as usize;
                bytes.clear();
                number(&mut bytes, TUNE_INDEPENDENT);
                number(&mut bytes, remaining_ms);
                for (peer_idx, peer) in self.peers.iter_mut().enumerate() {
                    #[cfg(not(unix))]
                    peer.channel.nonblocking(false)?;
                    if let Err(error) = peer.channel.send(TUNE, &bytes) {
                        return Err(invalid(format!(
                            "wake tuning dispatch to rank {} failed: {error}",
                            peer_idx + 1,
                        )));
                    }
                }
                let local_deadline = tuning_deadline.max(Instant::now() + Duration::from_millis(1));
                let mut failure = None;
                for index in order {
                    if let Err(error) = self.local.replay_wake_tuning_graph(index, local_deadline) {
                        failure.get_or_insert(error);
                        break;
                    }
                }
                for (peer_idx, peer) in self.peers.iter_mut().enumerate() {
                    match peer.channel.receive_until(TUNED, socket_deadline) {
                        Ok(reply) if reply.starts_with(&bytes) => {
                            if reply.len() != bytes.len() {
                                let msg = String::from_utf8_lossy(&reply[bytes.len()..]);
                                failure.get_or_insert_with(|| {
                                    invalid(format!(
                                        "rank {} wake tuning failed: {msg}",
                                        peer_idx + 1,
                                    ))
                                });
                            }
                        }
                        Ok(_) => {
                            return Err(invalid(format!(
                                "rank {} wake tuning completion identity differs",
                                peer_idx + 1,
                            )));
                        }
                        Err(error) => {
                            return Err(invalid(format!(
                                "rank {} wake tuning completion failed: {error}",
                                peer_idx + 1,
                            )));
                        }
                    }
                }
                self.watchdog_state.record_progress();
                if let Some(error) = failure {
                    return Err(error);
                }
                return Ok(());
            }
            for index in order {
                // Validate rank zero's local preconditions and remaining deadline BEFORE
                // broadcasting `TUNE` so a local fault or expired budget never strands healthy
                // peers inside a cross-host collective.
                let Some(remaining) = tuning_deadline
                    .checked_duration_since(Instant::now())
                    .filter(|d| !d.is_zero())
                else {
                    return Err(Error::execution(
                        crate::ExecutionError::Drain,
                        format!(
                            "wake tuning graph {:?} exceeded {} s aggregate completion deadline",
                            self.local.manifest().tuning_graphs[index].name,
                            super::transport::WAKE_TUNING_TIMEOUT.as_secs()
                        ),
                    ));
                };
                if let Some(collectives) = &self.local.manifest().collectives {
                    collectives.check_running()?;
                }
                self.local.manifest().check_async_transfers()?;
                let remaining_ms = remaining
                    .as_millis()
                    .saturating_add(u128::from(remaining.subsec_nanos() % 1_000_000 != 0))
                    .min(super::transport::WAKE_TUNING_TIMEOUT.as_millis())
                    .max(1) as usize;
                bytes.clear();
                number(&mut bytes, index);
                number(&mut bytes, remaining_ms);
                // Broadcast `TUNE(index, remaining_ms)` to every peer BEFORE launching locally so
                // all ranks enter any cross-host collective inside tuning graph `index`
                // concurrently under one bounded budget.
                for (peer_idx, peer) in self.peers.iter_mut().enumerate() {
                    #[cfg(not(unix))]
                    peer.channel.nonblocking(false)?;
                    if let Err(error) = peer.channel.send(TUNE, &bytes) {
                        return Err(invalid(format!(
                            "wake tuning dispatch to rank {} failed for graph {index}: {error}",
                            peer_idx + 1,
                        )));
                    }
                }
                // Once peers have received `TUNE`, keep rank zero's pre-enqueue deadline at least
                // 1 ms in the future so a socket-send microsecond slip cannot prevent rank zero
                // from entering a collective that peers are launching.
                let local_deadline = tuning_deadline.max(Instant::now() + Duration::from_millis(1));
                let mut failure = self
                    .local
                    .replay_wake_tuning_graph(index, local_deadline)
                    .err();
                for (peer_idx, peer) in self.peers.iter_mut().enumerate() {
                    match peer.channel.receive_until(TUNED, socket_deadline) {
                        Ok(reply) if reply.starts_with(&bytes) => {
                            if reply.len() != bytes.len() {
                                let msg = String::from_utf8_lossy(&reply[bytes.len()..]);
                                failure.get_or_insert_with(|| {
                                    invalid(format!(
                                        "rank {} wake tuning graph {index} failed: {msg}",
                                        peer_idx + 1,
                                    ))
                                });
                            }
                        }
                        Ok(_) => {
                            return Err(invalid(format!(
                                "rank {} wake tuning completion identity differs for graph {index}",
                                peer_idx + 1,
                            )));
                        }
                        Err(error) => {
                            return Err(invalid(format!(
                                "rank {} wake tuning completion failed for graph {index}: {error}",
                                peer_idx + 1,
                            )));
                        }
                    }
                }
                self.watchdog_state.record_progress();
                if let Some(error) = failure {
                    return Err(error);
                }
            }
            Ok(())
        })();
        match operation {
            Ok(()) => Ok(()),
            Err(error) => {
                self.poison = Some(error.clone());
                Err(error)
            }
        }
    }

    fn close(&mut self) -> Shutdown {
        if let Some(shutdown) = &self.shutdown {
            return shutdown.clone();
        }
        self.watchdog_state.begin_close();
        // A drained migration failure leaves the executor serviceable, so close still drains
        // every rank cleanly but reports the copy error in `Shutdown::error`.
        let mut migration_error = None;
        let pending_result = (|| -> Result<()> {
            while !self.pending.is_empty() || self.migration.is_some() {
                if !self.pending.is_empty() {
                    self.poll_inner(false)?;
                }
                if self.migration.is_some()
                    && let Some(KvMigrationOutcome {
                        result: Err(error), ..
                    }) = self.poll_kv_migration()?
                {
                    migration_error.get_or_insert(error);
                }
                if (!self.pending.is_empty() || self.migration.is_some()) && !self.park() {
                    std::thread::sleep(Duration::from_micros(50));
                }
            }
            Ok(())
        })();
        self.watchdog_state.record_progress();
        let poison = self.poison.clone();
        // When no frame or migration remains pending, send DRAIN to idle peers even on poisoned
        // close so healthy peers synchronize their local streams instead of hitting raw socket
        // EOF, while keeping local abandoned and withholding RELEASE to preserve
        // FailureRetainsOwnership.
        let drain_result = match pending_result {
            Ok(()) => drain_peers_on_close(&mut self.peers, Some(&self.watchdog_state)),
            Err(error) => Err(error),
        };
        let result = match (poison, drain_result) {
            (Some(error), _) => Err(error),
            (None, other) => other,
        };
        self.watchdog_state.record_progress();
        let shutdown = match result {
            Err(error) => {
                if let Some(gd) = &self.local.manifest().grammar_delivery {
                    gd.controller.cancel();
                }
                self.local.abandon(error)
            }
            Ok(()) => {
                let mut shutdown = self.local.close();
                if shutdown.error.is_none() {
                    shutdown.error = migration_error;
                }
                shutdown
            }
        };
        if shutdown.drained {
            // All GPU streams have drained. A lost release can retain a peer's
            // owner, but cannot make any rank free resources still used by CUDA.
            for peer in &mut self.peers {
                let _ = peer.channel.send(RELEASE, &[]);
            }
        }
        if let Some(gd) = &self.local.manifest().grammar_delivery {
            gd.controller.clear_replication_sink();
        }
        self.grammar_rx = None;
        for peer in &self.peers {
            let _ = peer.channel.stream.shutdown(std::net::Shutdown::Both);
        }
        drop(self.watchdog.take());
        self.shutdown = Some(shutdown.clone());
        shutdown
    }
}

impl<E: ParallelRankEngine> Drop for ParallelCoordinator<E> {
    fn drop(&mut self) {
        self.close();
    }
}

pub(super) fn agree(root: &FrameCompletion, peer: &FrameCompletion) -> Result<()> {
    if root.fence != peer.fence || root.graph_index != peer.graph_index {
        return Err(invalid("rank completion identity differs"));
    }
    if root.records.len() != peer.records.len() {
        return Err(invalid("rank completion record counts differ"));
    }
    match (&root.proposal_confidence, &peer.proposal_confidence) {
        (None, None) => {}
        (Some(root_values), Some(peer_values)) => {
            for (values, records) in [(root_values, &root.records), (peer_values, &peer.records)] {
                if values.len() != records.len() || values.iter().zip(records.iter()).any(|(row, record)|
                    record.vector.as_ref().is_none_or(|vector| row.len() + 1 != vector.tokens.len())) {
                    return Err(invalid("proposal confidence geometry differs from completion capacity"));
                }
            }
            // Only the root completion is returned to the shared scheduler.
            // Peer estimates do not select execution or enter the root's curve;
            // their floating-point agreement is not a control-plane invariant.
            // Validate every reported probability and keep exact request-state
            // agreement below, without requiring replicated arithmetic identity.
            for (row, (a, b)) in root_values.iter().zip(peer_values).enumerate() {
                for (draft, (&a, &b)) in a.iter().zip(b).enumerate() {
                    if !(0.0..=1.0).contains(&a) || !(0.0..=1.0).contains(&b) {
                        return Err(invalid(format!(
                            "tensor-parallel proposal confidence is invalid at row {row}, draft {draft}: root {a:?}, peer {b:?}; graph {}, fence {}",
                            root.graph_index, root.fence.0,
                        )));
                    }
                }
            }
        }
        _ => return Err(invalid("tensor-parallel proposal confidence presence differs")),
    }
    match (&root.speculative_survival, &peer.speculative_survival) {
        (None, None) => {}
        (Some(root_values), Some(peer_values)) => {
            super::validate_speculative_survival(root_values, &root.records)?;
            super::validate_speculative_survival(peer_values, &peer.records)?;
            if root_values.iter().flatten().zip(peer_values.iter().flatten())
                .any(|(a, b)| (*a == -1.0) != (*b == -1.0)) {
                return Err(invalid("tensor-parallel speculative survival observation extents differ"));
            }
        }
        _ => return Err(invalid("tensor-parallel speculative survival presence differs")),
    }
    for (lane, (a, b)) in root.records.iter().zip(peer.records.iter()).enumerate() {
        if a.generation != b.generation
            || a.submission_sequence != b.submission_sequence
            || a.consumed_tokens != b.consumed_tokens
            || a.error_code != b.error_code
            || !(a.status == b.status || a.status == 2 && b.status == 1)
        {
            return Err(invalid(format!(
                "tensor-parallel request epochs, consumption, or status differ at graph {}, fence {}, lane {lane}: root {a:?}, peer {b:?}",
                root.graph_index, root.fence.0,
            )));
        }
    }
    Ok(())
}

pub(super) fn uses_speculative_agreement(graph: &super::GraphDescriptor) -> bool {
    graph.kind == super::GraphKind::Speculative
        || (graph.kind == super::GraphKind::Mixed && graph.token_capacity > 1)
}

pub(super) fn agree_speculative(root: &FrameCompletion, peer: &FrameCompletion) -> Result<()> {
    agree(root, peer)?;
    for (a, b) in root.records.iter().zip(peer.records.iter()) {
        // Inactive token/vector payload is undefined. Retain the base
        // transport agreement above, and compare only committed active values.
        if a.status == 0 && b.status == 0 { continue; }
        if a.generation != b.generation || a.submission_sequence != b.submission_sequence
            || a.consumed_tokens != b.consumed_tokens || a.generated_tokens != b.generated_tokens
            || a.token_id != b.token_id || a.status != b.status || a.error_code != b.error_code
            || a.reserved != b.reserved || a.vector != b.vector {
            return Err(invalid("speculative rank completion prefixes or committed state differ"));
        }
    }
    Ok(())
}

fn startup_message<E: ParallelRankEngine>(channel: &mut Channel, executor: &mut E, expected: u8) -> Result<Option<Vec<u8>>> {
    let (tag, bytes) = channel.wait(false)?;
    if tag == DRAIN && bytes.is_empty() {
        let shutdown = executor.close();
        if !shutdown.drained {
            return Err(shutdown.error.unwrap_or_else(|| invalid("startup rank did not drain")));
        }
        channel.send(DRAINED, &[])?;
        if !channel.receive(RELEASE)?.is_empty() {
            return Err(invalid("unexpected startup release payload"));
        }
        return Ok(None);
    }
    if tag != expected { return Err(invalid("unexpected startup rank command")); }
    Ok(Some(bytes))
}

/// Poll this peer's migration. A poll error (such as a disconnected worker) leaves the copy
/// stream state unknown and is reported as an undrained failure so submitted frames still drain.
fn poll_rank_migration<E: ParallelRankEngine>(executor: &mut E) -> Option<KvMigrationOutcome> {
    executor
        .poll_kv_migration()
        .unwrap_or_else(|error| Some(KvMigrationOutcome::err(error, false)))
}

/// Error of a migration whose copy stream could not be drained; this peer must stop serving.
fn undrained_migration_error(outcome: &KvMigrationOutcome) -> Option<Error> {
    match &outcome.result {
        Err(error) if !outcome.drained => Some(error.clone()),
        _ => None,
    }
}

#[derive(Default)]
struct PeerGrammarScratch {
    row_mask_index: Vec<i32>,
    compact_masks: Vec<i32>,
}

/// Drain graph frames already submitted on a peer before abandoning after an undrained migration.
fn drain_peer_outstanding_frames<E: ParallelRankEngine>(
    executor: &mut E,
    channel: &mut Channel,
    leases: &mut crate::offload::PeerGraphLeases,
    started: &mut VecDeque<Instant>,
    completion_buf: &mut Vec<u8>,
    grammar_scratch: &mut PeerGrammarScratch,
    watchdog_state: &Arc<WatchdogState>,
    timeout: Duration,
    hub_spoke: bool,
) -> Result<()> {
    let deadline = Instant::now() + timeout;
    let mut channel_closed = false;
    while executor.outstanding() != 0 {
        let mut made_progress = false;
        if !channel_closed {
            #[cfg(not(unix))]
            let _ = channel.nonblocking(true);
            let message = channel.poll();
            #[cfg(not(unix))]
            let _ = channel.nonblocking(false);
            match message {
                Ok(Some((GRAMMAR_MASKS, bytes))) => {
                    let delivered = wire::decode_grammar_masks_into(
                        &bytes,
                        executor.manifest(),
                        &mut grammar_scratch.row_mask_index,
                        &mut grammar_scratch.compact_masks,
                    )
                    .and_then(|(fence, dma_rows, used_compact_rows)| {
                        executor.deliver_grammar_masks(
                            fence,
                            dma_rows,
                            used_compact_rows,
                            &grammar_scratch.row_mask_index,
                            &grammar_scratch.compact_masks,
                        )
                    });
                    if delivered.is_err() {
                        channel_closed = true;
                        if let Some(gd) = &executor.manifest().grammar_delivery {
                            gd.controller.cancel();
                        }
                    }
                    watchdog_state.record_progress();
                    made_progress = true;
                }
                Ok(Some(_)) => {
                    watchdog_state.record_progress();
                    made_progress = true;
                }
                Ok(None) => {}
                Err(_) => {
                    channel_closed = true;
                    if let Some(gd) = &executor.manifest().grammar_delivery {
                        gd.controller.cancel();
                    }
                }
            }
        }
        if let Some(completed) = executor.poll()? {
            if let Some(binding) = &executor.manifest().engram {
                binding.shared.overlay().clear_step(completed.fence.0);
            }
            leases.release_through(completed.fence);
            started.pop_front();
            if !channel_closed {
                if hub_spoke {
                    wire::completion_hub_spoke_into(&completed, completion_buf);
                } else {
                    wire::completion_into(&completed, completion_buf);
                    wire::append_output_digests(completion_buf, &completed.outputs);
                }
                let _ = channel.send(COMPLETE, completion_buf);
            }
            watchdog_state.record_progress();
            continue;
        }
        if Instant::now() >= deadline {
            if let Some(gd) = &executor.manifest().grammar_delivery {
                gd.controller.cancel();
            }
            return Err(invalid("rank graph completion deadline expired during drain"));
        }
        if !made_progress && !executor.park() {
            std::thread::sleep(Duration::from_micros(50));
        }
    }
    Ok(())
}

#[cfg(test)]
fn serve_rank_loop<E: ParallelRankEngine>(
    executor: &mut E,
    channel: &mut Channel,
    leases: &mut crate::offload::PeerGraphLeases,
    watchdog_state: &Arc<WatchdogState>,
    timeout: Duration,
    sleep_controller: Option<&Arc<dyn SleepController>>,
) -> Result<()> {
    serve_rank_loop_mode(
        executor,
        channel,
        leases,
        watchdog_state,
        timeout,
        sleep_controller,
        false,
    )
}

fn serve_rank_loop_mode<E: ParallelRankEngine>(
    executor: &mut E,
    channel: &mut Channel,
    leases: &mut crate::offload::PeerGraphLeases,
    watchdog_state: &Arc<WatchdogState>,
    timeout: Duration,
    sleep_controller: Option<&Arc<dyn SleepController>>,
    hub_spoke: bool,
) -> Result<()> {
    #[cfg(unix)]
    channel.nonblocking(true)?;
    let mut prepared: Option<(Fence, usize, bool, bool, usize, Vec<OwnedUpload>, StepSideband)> =
        None;
    let mut ready_pending = false;
    let mut prepared_at: Option<Instant> = None;
    let mut migration_started: Option<Instant> = None;
    // Set when an undrained migration failure or timeout occurs after `READY` was already sent
    // for `prepared`. The peer must resolve that prepared frame (`COMMIT` -> submit & drain, or
    // `DRAIN`/EOF/timeout -> drop & drain prior frames) before exiting so no collective strands.
    let mut latched_undrained_error: Option<Error> = None;
    let mut started = VecDeque::new();
    let mut completion_buf = Vec::new();
    let mut grammar_scratch = PeerGrammarScratch::default();
    enum WakeTuningState {
        Closed,
        Ready,
        Active { deadline: Instant, next_pos: usize },
    }

    let mut idle_since: Option<Instant> = None;
    let mut roce_paused = false;
    let mut wake_tuning_state = WakeTuningState::Closed;
    loop {
        let migrating =
            latched_undrained_error.is_none() && peer_migration_active(migration_started, executor);
        let active = executor.outstanding() != 0 || prepared.is_some() || migrating;
        if active {
            watchdog_state.mark_busy();
        } else {
            watchdog_state.mark_idle();
        }
        let message = if active {
            #[cfg(not(unix))]
            channel.nonblocking(true)?;
            let message = channel.poll();
            #[cfg(not(unix))]
            channel.nonblocking(false)?;
            match message {
                Ok(message) => message,
                Err(error) => {
                    if let Some(undrained_error) = latched_undrained_error.take() {
                        let drain = drain_peer_outstanding_frames(
                            executor,
                            channel,
                            leases,
                            &mut started,
                            &mut completion_buf,
                            &mut grammar_scratch,
                            watchdog_state,
                            timeout,
                            hub_spoke,
                        );
                        return Err(finish_undrained_migration_exit(undrained_error, drain));
                    }
                    return Err(error);
                }
            }
        } else {
            idle_since = None;
            Some(channel.wait(true)?)
        };
        let mut progress = message.is_some();
        if let Some((tag, bytes)) = message {
            if tag == DRAIN {
                watchdog_state.begin_close();
            } else if tag == SLEEP || tag == WAKE || tag == TUNE {
                // Sleep backup, level-2 disk reload, and wake-time tuning replay can legitimately
                // exceed the 150 s step watchdog stall timeout; keep the watchdog idle across
                // idle VMM and tuning transitions while retaining peer-exit and active-step stall
                // detection.
                watchdog_state.mark_idle();
                watchdog_state.record_progress();
            } else {
                watchdog_state.mark_busy();
                watchdog_state.record_progress();
            }
            if latched_undrained_error.is_some() && tag != COMMIT && tag != GRAMMAR_MASKS {
                // Once an undrained migration error is latched while awaiting a prepared frame's
                // decision, `DRAIN` (or any unexpected command) proves `COMMIT` was never sent on
                // this ordered control stream; drop the uncommitted frame, drain already-submitted
                // frames, and exit without accepting further work.
                let error = latched_undrained_error.take().unwrap();
                let drain = drain_peer_outstanding_frames(
                    executor,
                    channel,
                    leases,
                    &mut started,
                    &mut completion_buf,
                    &mut grammar_scratch,
                    watchdog_state,
                    timeout,
                    hub_spoke,
                );
                return Err(finish_undrained_migration_exit(error, drain));
            }
            if tag != TUNE {
                wake_tuning_state = WakeTuningState::Closed;
            }
            match tag {
                DRAIN if bytes.is_empty() => {
                    if executor.outstanding() != 0 || prepared.is_some() {
                        return Err(invalid("rank drain arrived with outstanding frames"));
                    }
                    let mig_start = Instant::now();
                    while peer_migration_active(migration_started, executor) {
                        if let Some(outcome) = poll_rank_migration(executor) {
                            let undrained = undrained_migration_error(&outcome);
                            let reply = encode_kv_migration_outcome(&outcome);
                            let _ = channel.send(MIGRATED_KV, &reply);
                            watchdog_state.record_progress();
                            if let Some(error) = undrained {
                                return Err(error);
                            }
                            break;
                        }
                        if mig_start.elapsed() > timeout {
                            return Err(invalid("rank KV migration drain deadline expired"));
                        }
                        std::thread::sleep(migration_poll_slice(mig_start.elapsed()));
                    }
                    let shutdown = executor.close();
                    if !shutdown.drained {
                        return Err(shutdown.error.unwrap_or_else(|| invalid("rank did not drain")));
                    }
                    watchdog_state.record_progress();
                    channel.nonblocking(false)?;
                    channel.send(DRAINED, &[])?;
                    watchdog_state.record_progress();
                    if !channel.receive(RELEASE)?.is_empty() {
                        return Err(invalid("unexpected rank release payload"));
                    }
                    return Ok(());
                }
                PREPARE | PREPARE_MORE => {
                    if roce_paused {
                        return Err(invalid("rank prepare arrived while RoCE collectives are paused"));
                    }
                    if prepared.is_some() { return Err(invalid("rank already has a prepared frame")); }
                    let (
                        fence,
                        graph,
                        requires_empty_queue,
                        blocks_following,
                        grammar_dma_rows,
                        owned,
                        sideband,
                    ) = receive_prepare_with_mode(
                        channel,
                        executor.manifest(),
                        tag,
                        bytes,
                        !hub_spoke,
                    )?;
                    if hub_spoke && (!owned.is_empty() || !sideband.is_empty()) {
                        return Err(invalid(
                            "hub-and-spoke compute peer PREPARE must carry zero uploads and no sideband",
                        ));
                    }
                    let uploads: Vec<_> = owned.iter().map(|upload| Upload {
                        buffer: &upload.buffer, offset: upload.offset, bytes: &upload.bytes,
                    }).collect();
                    if executor.validate_submission_step_with_sideband(
                        graph,
                        &uploads,
                        requires_empty_queue,
                        blocks_following,
                        &sideband.persistent_uploads,
                    )? != Some(fence)
                    {
                        return Err(invalid("rank submission sequence or capacity differs"));
                    }
                    prepared = Some((
                        fence,
                        graph,
                        requires_empty_queue,
                        blocks_following,
                        grammar_dma_rows,
                        owned,
                        sideband,
                    ));
                    if leases.should_drain_for_offload() {
                        ready_pending = true;
                        prepared_at = None;
                    } else {
                        let payload = identity(fence, graph);
                        channel.send(READY, &payload)?;
                        prepared_at = Some(Instant::now());
                    }
                    watchdog_state.record_progress();
                }
                COMMIT => {
                    if roce_paused {
                        return Err(invalid("rank commit arrived while RoCE collectives are paused"));
                    }
                    if ready_pending {
                        return Err(invalid("rank commit arrived before READY"));
                    }
                    let (fence, graph) = read_identity(&bytes)?;
                    prepared_at = None;
                    let (
                        expected,
                        expected_graph,
                        requires_empty_queue,
                        blocks_following,
                        grammar_dma_rows,
                        owned,
                        sideband,
                    ) = prepared
                        .take()
                        .ok_or_else(|| invalid("rank commit arrived without preparation"))?;
                    if fence != expected || graph != expected_graph {
                        return Err(invalid("rank commit identity differs"));
                    }
                    let engram_overlay = executor
                        .manifest()
                        .engram
                        .as_ref()
                        .map(|binding| binding.shared.overlay());
                    let registered_engram_step = if let Some(ref handle) = engram_overlay
                        && handle.is_active()
                    {
                        let mask = (!sideband.engram_step_mask.is_empty())
                            .then(|| Arc::<[bool]>::from(sideband.engram_step_mask.as_slice()));
                        handle.register_step(fence.0, mask)
                    } else {
                        false
                    };
                    let uploads: Vec<_> = owned.iter().map(|upload| Upload {
                        buffer: &upload.buffer, offset: upload.offset, bytes: &upload.bytes,
                    }).collect();
                    let staged_grammar_hint = if executor.manifest().graphs[graph].grammar_delivery
                        && let Some(gd) = &executor.manifest().grammar_delivery
                    {
                        gd.controller.stage_step_hint(fence.0, grammar_dma_rows);
                        true
                    } else {
                        false
                    };
                    let submit_res = leases.with_submit_lease(
                        graph,
                        executor,
                        |executor| {
                            if executor.submit_step_with_sideband(
                                graph,
                                &uploads,
                                requires_empty_queue,
                                blocks_following,
                                &sideband.persistent_uploads,
                            )? != Some(fence)
                            {
                                return Err(invalid("rank lost its prepared submission"));
                            }
                            Ok(Some(fence))
                        },
                        |_| true,
                    );
                    if submit_res.is_err() {
                        if staged_grammar_hint
                            && let Some(gd) = &executor.manifest().grammar_delivery
                        {
                            gd.controller.clear_step_hint(fence.0);
                        }
                        if registered_engram_step
                            && let Some(ref handle) = engram_overlay
                        {
                            handle.clear_step(fence.0);
                        }
                    }
                    let submitted = submit_res?;
                    debug_assert_eq!(submitted, Some(fence));
                    started.push_back(Instant::now());
                    watchdog_state.record_progress();
                    if let Some(error) = latched_undrained_error.take() {
                        // Frame `fence` was already committed by rank zero before it observed our
                        // undrained migration failure; drain all submitted frames (including this
                        // newly launched collective) before exiting.
                        let drain = drain_peer_outstanding_frames(
                            executor,
                            channel,
                            leases,
                            &mut started,
                            &mut completion_buf,
                            &mut grammar_scratch,
                            watchdog_state,
                            timeout,
                            hub_spoke,
                        );
                        return Err(finish_undrained_migration_exit(error, drain));
                    }
                }
                GRAMMAR_MASKS => {
                    let (fence, dma_rows, used_compact_rows) = wire::decode_grammar_masks_into(
                        &bytes,
                        executor.manifest(),
                        &mut grammar_scratch.row_mask_index,
                        &mut grammar_scratch.compact_masks,
                    )?;
                    executor.deliver_grammar_masks(
                        fence,
                        dma_rows,
                        used_compact_rows,
                        &grammar_scratch.row_mask_index,
                        &grammar_scratch.compact_masks,
                    )?;
                    watchdog_state.record_progress();
                }
                SLEEP => {
                    if roce_paused {
                        return Err(invalid("rank sleep arrived while RoCE collectives are paused"));
                    }
                    if active {
                        return Err(invalid("rank sleep arrived with outstanding frames"));
                    }
                    if bytes.len() != 2 {
                        return Err(invalid("invalid rank sleep payload"));
                    }
                    let op = bytes[0];
                    let level = SleepLevel::from_u8(bytes[1])?;
                    let Some(controller) = sleep_controller else {
                        let reply = encode_recoverable_error(&Error::admission(
                            crate::AdmissionError::Invalid,
                            "peer rank has no VMM sleep controller",
                        ));
                        channel.send(SLEPT, &reply)?;
                        watchdog_state.record_progress();
                        continue;
                    };
                    if executor.manifest().async_transfers.is_some()
                        && !controller.defers_wake_tuning()
                    {
                        let reply = encode_recoverable_error(&Error::admission(
                            crate::AdmissionError::Invalid,
                            "peer VMM sleep controller does not defer wake tuning for multi-host Execution.async_transfers core",
                        ));
                        channel.send(SLEPT, &reply)?;
                        watchdog_state.record_progress();
                        continue;
                    }
                    match op {
                        SLEEP_OP_VALIDATE => {
                            let reply = match controller.validate(level) {
                                Ok(()) => vec![REPLY_OK],
                                Err(err) if matches!(err, Error::Admission(_)) => {
                                    encode_recoverable_error(&err)
                                }
                                Err(err) => return Err(err),
                            };
                            channel.send(SLEPT, &reply)?;
                        }
                        SLEEP_OP_EXECUTE => {
                            executor.synchronize_idle()?;
                            let reply = match controller.sleep(level) {
                                Ok(outcome) => {
                                    let mut out = Vec::with_capacity(25);
                                    out.push(REPLY_OK);
                                    number(&mut out, outcome.reclaimed_bytes as usize);
                                    number(&mut out, outcome.kept_mapped_bytes as usize);
                                    number(&mut out, outcome.host_backup_bytes as usize);
                                    out
                                }
                                Err(err) if matches!(err, Error::Admission(_)) => {
                                    encode_recoverable_error(&err)
                                }
                                Err(err) => return Err(err),
                            };
                            channel.send(SLEPT, &reply)?;
                        }
                        _ => return Err(invalid("invalid rank sleep operation")),
                    }
                    watchdog_state.record_progress();
                }
                WAKE if bytes.is_empty() => {
                    if roce_paused {
                        return Err(invalid("rank wake arrived while RoCE collectives are paused"));
                    }
                    if active {
                        return Err(invalid("rank wake arrived with outstanding frames"));
                    }
                    let Some(controller) = sleep_controller else {
                        let reply = encode_recoverable_error(&Error::admission(
                            crate::AdmissionError::Invalid,
                            "peer rank has no VMM sleep controller",
                        ));
                        channel.send(WOKEN, &reply)?;
                        watchdog_state.record_progress();
                        continue;
                    };
                    if executor.manifest().async_transfers.is_some()
                        && !controller.defers_wake_tuning()
                    {
                        return Err(invalid(
                            "peer VMM sleep controller does not defer wake tuning for multi-host Execution.async_transfers core",
                        ));
                    }
                    let reply = match controller.wake() {
                        Ok(outcome) => {
                            wake_tuning_state = WakeTuningState::Ready;
                            let mut out = Vec::with_capacity(9);
                            out.push(REPLY_OK);
                            number(&mut out, outcome.restored_bytes as usize);
                            out
                        }
                        Err(err) if matches!(err, Error::Admission(_)) => {
                            encode_recoverable_error(&err)
                        }
                        Err(err) => return Err(err),
                    };
                    channel.send(WOKEN, &reply)?;
                    watchdog_state.record_progress();
                }
                TUNE => {
                    if roce_paused {
                        return Err(invalid(
                            "rank wake tuning arrived while RoCE collectives are paused",
                        ));
                    }
                    if active {
                        return Err(invalid(
                            "rank wake tuning arrived with outstanding frames",
                        ));
                    }
                    if executor.manifest().async_transfers.is_none() {
                        return Err(invalid(
                            "rank wake tuning arrived for a core without Execution.async_transfers",
                        ));
                    }
                    let mut reader = Reader(&bytes);
                    let index = reader.number()?;
                    let remaining_ms = reader.number()?;
                    reader.end()?;
                    if remaining_ms == 0 {
                        return Err(invalid(
                            "rank wake tuning arrived with zero remaining budget",
                        ));
                    }
                    let order = executor.manifest().referenced_tuning_graphs();
                    if index == TUNE_INDEPENDENT {
                        let peer_budget = Duration::from_millis(remaining_ms as u64)
                            .min(super::transport::WAKE_TUNING_TIMEOUT);
                        let deadline = match wake_tuning_state {
                            WakeTuningState::Closed => {
                                return Err(invalid(
                                    "rank wake tuning arrived without a preceding successful WAKE",
                                ));
                            }
                            WakeTuningState::Ready => Instant::now() + peer_budget,
                            WakeTuningState::Active { .. } => {
                                return Err(invalid(
                                    "independent hub-spoke wake tuning cannot overlap per-graph wake tuning",
                                ));
                            }
                        };
                        let mut reply = bytes;
                        let mut tuning_result = Ok(());
                        for gidx in order {
                            if let Err(error) = executor.replay_wake_tuning_graph(gidx, deadline) {
                                tuning_result = Err(error);
                                break;
                            }
                        }
                        wake_tuning_state = WakeTuningState::Closed;
                        if let Err(error) = &tuning_result {
                            reply.extend(error.to_string().as_bytes());
                        }
                        channel.send(TUNED, &reply)?;
                        watchdog_state.record_progress();
                        if let Err(error) = tuning_result
                            && executor.has_undrained_tuning()
                        {
                            return Err(error);
                        }
                        continue;
                    }
                    if order.is_empty() {
                        return Err(invalid(
                            "rank wake tuning arrived for a core without referenced Execution.tuning_graphs",
                        ));
                    }
                    let peer_budget = Duration::from_millis(remaining_ms as u64)
                        .min(super::transport::WAKE_TUNING_TIMEOUT);
                    let (deadline, next_pos) = match wake_tuning_state {
                        WakeTuningState::Closed => {
                            return Err(invalid(
                                "rank wake tuning arrived without a preceding successful WAKE",
                            ));
                        }
                        WakeTuningState::Ready => (Instant::now() + peer_budget, 0),
                        WakeTuningState::Active { deadline, next_pos } => {
                            (deadline.min(Instant::now() + peer_budget), next_pos)
                        }
                    };
                    if order.get(next_pos) != Some(&index) {
                        return Err(invalid(format!(
                            "rank wake tuning graph order differs from the manifest (expected {:?}, got {index})",
                            order.get(next_pos),
                        )));
                    }
                    let mut reply = bytes;
                    let tuning_result = executor.replay_wake_tuning_graph(index, deadline);
                    wake_tuning_state = if tuning_result.is_ok() && next_pos + 1 < order.len() {
                        WakeTuningState::Active {
                            deadline,
                            next_pos: next_pos + 1,
                        }
                    } else {
                        WakeTuningState::Closed
                    };
                    if let Err(error) = &tuning_result {
                        reply.extend(error.to_string().as_bytes());
                    }
                    channel.send(TUNED, &reply)?;
                    watchdog_state.record_progress();
                    if let Err(error) = tuning_result
                        && executor.has_undrained_tuning()
                    {
                        return Err(error);
                    }
                }
                MIGRATE_KV => {
                    if roce_paused {
                        return Err(invalid("rank KV migration arrived while RoCE collectives are paused"));
                    }
                    if peer_migration_active(migration_started, executor) {
                        return Err(invalid("rank KV migration arrived while another migration is in flight"));
                    }
                    let (priority, required_fence, pairs) = decode_kv_migration_request(&bytes)?;
                    match executor.start_kv_migration(&pairs, priority, required_fence) {
                        Ok(KvMigrationStart::Completed) => {
                            let reply = encode_kv_migration_outcome(&KvMigrationOutcome::ok());
                            channel.send(MIGRATED_KV, &reply)?;
                        }
                        Ok(KvMigrationStart::Pending) => {
                            migration_started = Some(Instant::now());
                        }
                        Err(error) => {
                            let reply = encode_kv_migration_outcome(
                                &KvMigrationOutcome::err(error, true),
                            );
                            channel.send(MIGRATED_KV, &reply)?;
                        }
                    }
                    watchdog_state.record_progress();
                }
                PAUSE_ROCE if bytes.is_empty() => {
                    if active {
                        return Err(invalid("rank RoCE pause arrived with outstanding frames"));
                    }
                    if roce_paused {
                        return Err(invalid("duplicate rank RoCE pause"));
                    }
                    executor.pause_collectives()?;
                    roce_paused = true;
                    channel.send(PAUSED_ROCE, &[])?;
                    watchdog_state.record_progress();
                }
                RESET_ROCE if bytes.is_empty() => {
                    if active {
                        return Err(invalid("rank RoCE reset arrived with outstanding frames"));
                    }
                    if !roce_paused {
                        return Err(invalid("rank RoCE reset arrived without prior pause"));
                    }
                    executor.reset_collectives()?;
                    roce_paused = false;
                    channel.send(RESUMED_ROCE, &[])?;
                    watchdog_state.record_progress();
                }
                UPLOAD_RANK_BUFFERS | UPLOAD_RANK_BUFFERS_MORE => {
                    if roce_paused {
                        return Err(invalid(
                            "rank buffer upload arrived while RoCE collectives are paused",
                        ));
                    }
                    if active {
                        return Err(invalid(
                            "rank buffer upload arrived with outstanding frames",
                        ));
                    }
                    let owned =
                        receive_rank_buffer_uploads(channel, executor.manifest(), tag, bytes)?;
                    let uploads: Vec<Upload<'_>> = owned
                        .iter()
                        .map(|upload| Upload {
                            buffer: &upload.buffer,
                            offset: upload.offset,
                            bytes: &upload.bytes,
                        })
                        .collect();
                    match executor.upload_buffers(&uploads) {
                        Ok(()) => {
                            channel.send(UPLOADED_RANK_BUFFERS, &[REPLY_OK])?;
                        }
                        Err(err) if matches!(err, Error::Admission(_)) => {
                            let reply = encode_recoverable_error(&err);
                            channel.send(UPLOADED_RANK_BUFFERS, &reply)?;
                        }
                        Err(err) => return Err(err),
                    }
                    watchdog_state.record_progress();
                }
                SET_ENGRAM_OVERLAY | SET_ENGRAM_OVERLAY_MORE => {
                    if roce_paused {
                        return Err(invalid(
                            "rank Engram overlay arrived while RoCE collectives are paused",
                        ));
                    }
                    if active {
                        return Err(invalid(
                            "rank Engram overlay arrived with outstanding frames",
                        ));
                    }
                    match receive_engram_overlay(channel, tag, bytes) {
                        Ok(next_state) => {
                            if let Some(binding) = &executor.manifest().engram {
                                binding.shared.overlay().set(next_state);
                            }
                            channel.send(ENGRAM_OVERLAY_ACK, &[REPLY_OK])?;
                        }
                        Err(err) => {
                            let reply = encode_recoverable_error(&err);
                            channel.send(ENGRAM_OVERLAY_ACK, &reply)?;
                        }
                    }
                    watchdog_state.record_progress();
                }
                _ => return Err(invalid("unexpected rank command")),
            }
        }
        if let Some(completed) = executor.poll()? {
            progress = true;
            if let Some(binding) = &executor.manifest().engram {
                binding.shared.overlay().clear_step(completed.fence.0);
            }
            leases.release_through(completed.fence);
            started.pop_front();
            if hub_spoke {
                wire::completion_hub_spoke_into(&completed, &mut completion_buf);
            } else {
                wire::completion_into(&completed, &mut completion_buf);
                wire::append_output_digests(&mut completion_buf, &completed.outputs);
            }
            channel.send(COMPLETE, &completion_buf)?;
            watchdog_state.record_progress();
        }
        if latched_undrained_error.is_none()
            && peer_migration_active(migration_started, executor)
            && let Some(outcome) = poll_rank_migration(executor)
        {
            progress = true;
            migration_started = None;
            let undrained = undrained_migration_error(&outcome);
            let reply = encode_kv_migration_outcome(&outcome);
            let send_result = channel.send(MIGRATED_KV, &reply);
            watchdog_state.record_progress();
            if let Some(error) = undrained {
                if prepared.is_some() && !ready_pending {
                    // `READY` was already sent for `prepared`; keep the loop alive until rank zero
                    // sends `COMMIT` (which we must launch and drain) or `DRAIN`/EOF/timeout.
                    latched_undrained_error = Some(error);
                } else {
                    // No `READY` is outstanding, so rank zero cannot commit `prepared`; drain
                    // frames already submitted and exit without accepting further steps.
                    let drain = drain_peer_outstanding_frames(
                        executor,
                        channel,
                        leases,
                        &mut started,
                        &mut completion_buf,
                        &mut grammar_scratch,
                        watchdog_state,
                        timeout,
                        hub_spoke,
                    );
                    return Err(finish_undrained_migration_exit(error, drain));
                }
            } else {
                send_result?;
            }
        }
        if latched_undrained_error.is_none()
            && ready_pending
            && !leases.should_drain_for_offload()
        {
            progress = true;
            if let Some((fence, graph, _, _, _, _, _)) = prepared.as_ref() {
                let payload = identity(*fence, *graph);
                channel.send(READY, &payload)?;
                prepared_at = Some(Instant::now());
                watchdog_state.record_progress();
            }
            ready_pending = false;
        }
        if prepared_at.is_some_and(|time| time.elapsed() > timeout) {
            if let Some(error) = latched_undrained_error.take() {
                let drain = drain_peer_outstanding_frames(
                    executor,
                    channel,
                    leases,
                    &mut started,
                    &mut completion_buf,
                    &mut grammar_scratch,
                    watchdog_state,
                    timeout,
                    hub_spoke,
                );
                return Err(finish_undrained_migration_exit(error, drain));
            }
            return Err(invalid("rank commit deadline expired after preparation"));
        }
        if started.front().is_some_and(|time| time.elapsed() > timeout) {
            return Err(invalid("rank graph completion deadline expired"));
        }
        if latched_undrained_error.is_none()
            && migration_started.is_some_and(|time| time.elapsed() > timeout)
        {
            migration_started = None;
            let error = invalid("rank KV migration completion deadline expired");
            let reply = encode_kv_migration_outcome(&KvMigrationOutcome::err(error.clone(), false));
            let _ = channel.send(MIGRATED_KV, &reply);
            watchdog_state.record_progress();
            if prepared.is_some() && !ready_pending {
                latched_undrained_error = Some(error);
            } else {
                let drain = drain_peer_outstanding_frames(
                    executor,
                    channel,
                    leases,
                    &mut started,
                    &mut completion_buf,
                    &mut grammar_scratch,
                    watchdog_state,
                    timeout,
                    hub_spoke,
                );
                return Err(finish_undrained_migration_exit(error, drain));
            }
        }
        let still_migrating =
            latched_undrained_error.is_none() && peer_migration_active(migration_started, executor);
        let still_active = executor.outstanding() != 0 || prepared.is_some() || still_migrating;
        if !still_active {
            idle_since = None;
            continue;
        }
        watchdog_state.mark_busy();
        if progress || channel.has_complete_buffered_packet() {
            idle_since = None;
            continue;
        }
        let waited = idle_since.get_or_insert_with(Instant::now).elapsed();
        if prepared.is_some() && !ready_pending && executor.outstanding() == 0 {
            // Pure handoff wait: no GPU work in flight, waiting strictly for COMMIT (and
            // polling an overlapping KV migration with adaptive backoff if active).
            if waited < HANDOFF_SPIN_BUDGET {
                std::hint::spin_loop();
            } else {
                #[cfg(unix)]
                {
                    if let Some(at) = prepared_at {
                        let remaining = timeout.saturating_sub(at.elapsed());
                        if remaining.is_zero() {
                            if let Some(error) = latched_undrained_error.take() {
                                return Err(error);
                            }
                            return Err(invalid(
                                "rank commit deadline expired after preparation",
                            ));
                        }
                        let cap = if still_migrating {
                            migration_poll_slice(waited)
                        } else {
                            PEER_COMMIT_POLL_SLICE
                        };
                        let _ = channel.poll_readable_once(remaining.min(cap))?;
                    }
                }
                #[cfg(not(unix))]
                {
                    if still_migrating {
                        std::thread::sleep(migration_poll_slice(waited));
                    } else {
                        std::thread::yield_now();
                    }
                }
            }
        } else if ready_pending {
            // Draining in-flight GPU work for offload leases before sending READY.
            if !executor.park() {
                std::hint::spin_loop();
                std::thread::yield_now();
            }
        } else if executor.outstanding() == 0 && still_migrating {
            // Only KV migration is in flight: wake immediately on incoming PREPARE/DRAIN,
            // otherwise poll migration completion with adaptive backoff.
            let slice = migration_poll_slice(waited);
            #[cfg(unix)]
            {
                let _ = channel.poll_readable_once(slice)?;
            }
            #[cfg(not(unix))]
            {
                std::thread::sleep(slice);
            }
        } else {
            // Active GPU frame in flight and socket may deliver pipelined PREPARE or COMMIT.
            #[cfg(unix)]
            let parked = if let Some(slice) = executor.park_sleep_hint() {
                if waited < HANDOFF_SPIN_BUDGET {
                    std::hint::spin_loop();
                } else {
                    let _ = channel.poll_readable_once(slice)?;
                }
                true
            } else {
                false
            };
            #[cfg(not(unix))]
            let parked = false;
            // A local fence wake cannot signal COMMIT for a second, prepared frame.
            if !parked && (prepared.is_some() || !executor.park()) {
                std::hint::spin_loop();
                std::thread::yield_now();
            }
        }
    }
}

/// Run a peer's native control loop until coordinated drain and release.
///
/// # Safety
/// The caller retains all graph owners and b12x IPC mappings when drained is
/// false. A failed collective requires coordinated process termination before
/// reclaiming those resources; this function never synchronizes a stranded graph.
pub unsafe fn serve_rank(
    manifest: ExecutionManifest,
    socket: RankStream,
    rank: usize,
    world: usize,
) -> Shutdown {
    unsafe { serve_rank_with_sleep(manifest, socket, rank, world, None) }
}

/// Run a peer's native control loop with optional VMM sleep/wake control.
///
/// # Safety
/// Same ownership and drain obligations as [`serve_rank`].
pub unsafe fn serve_rank_with_sleep(
    manifest: ExecutionManifest,
    socket: RankStream,
    rank: usize,
    world: usize,
    sleep_controller: Option<Arc<dyn SleepController>>,
) -> Shutdown {
    if !manifest.persistent_workers.is_empty() {
        return Shutdown {
            drained: true,
            error: Some(invalid(
                "persistent workers are only supported on single-rank cores",
            )),
        };
    }
    if let Some(gd) = &manifest.grammar_delivery
        && (!gd.controller.is_peer() || gd.rank != 0 || gd.controller.world() != 1)
    {
        return Shutdown {
            drained: true,
            error: Some(invalid(
                "multi-host peer rank requires a peer-mode grammar_delivery controller",
            )),
        };
    }
    if let Err(error) = manifest.validate().and_then(|_| wire::validate_completion_packet(&manifest)) {
        return Shutdown { drained: true, error: Some(error) };
    }
    let leases = crate::offload::PeerGraphLeases::new(
        manifest
            .copy_gate
            .clone()
            .or_else(|| manifest.offload.as_ref().and_then(|b| b.copy_gate())),
        manifest.peer_copy_graphs.clone(),
    );
    let hub_spoke = manifest.is_hub_spoke();
    let executor = match unsafe { GraphExecutor::new_unstarted_peer(manifest) } {
        Ok(executor) => executor,
        Err(error) => {
            return Shutdown {
                drained: true,
                error: Some(error),
            };
        }
    };
    serve_rank_with_mode(
        socket,
        rank,
        world,
        leases,
        executor,
        sleep_controller,
        hub_spoke,
    )
}

#[cfg(test)]
fn serve_rank_with<E: ParallelRankEngine>(
    socket: RankStream,
    rank: usize,
    world: usize,
    leases: crate::offload::PeerGraphLeases,
    executor: E,
) -> Shutdown {
    serve_rank_with_mode(socket, rank, world, leases, executor, None, false)
}

#[cfg(test)]
#[allow(dead_code)]
fn serve_hub_spoke_rank_with<E: ParallelRankEngine>(
    socket: RankStream,
    rank: usize,
    world: usize,
    leases: crate::offload::PeerGraphLeases,
    executor: E,
) -> Shutdown {
    serve_rank_with_mode(socket, rank, world, leases, executor, None, true)
}

#[cfg(test)]
fn serve_rank_with_controller<E: ParallelRankEngine>(
    socket: RankStream,
    rank: usize,
    world: usize,
    leases: crate::offload::PeerGraphLeases,
    executor: E,
    sleep_controller: Option<Arc<dyn SleepController>>,
) -> Shutdown {
    serve_rank_with_mode(socket, rank, world, leases, executor, sleep_controller, false)
}

fn serve_rank_with_mode<E: ParallelRankEngine>(
    socket: RankStream,
    rank: usize,
    world: usize,
    leases: crate::offload::PeerGraphLeases,
    executor: E,
    sleep_controller: Option<Arc<dyn SleepController>>,
    hub_spoke: bool,
) -> Shutdown {
    // Rebind in original serve_rank declaration order so local-variable LIFO drop
    // guarantees executor always drops before leases on return, error, or unwind.
    let mut leases = leases;
    let mut executor = executor;
    let watchdog_state = Arc::new(WatchdogState::new());
    let mut watchdog: Option<RankWedgeWatchdog> = None;
    let result = (|| -> Result<()> {
        if world < 2 || !(1..world).contains(&rank) {
            return Err(invalid("invalid tensor-parallel peer identity"));
        }
        if let Some(gd) = &executor.manifest().grammar_delivery
            && (!gd.controller.is_peer() || gd.rank != 0 || gd.controller.world() != 1)
        {
            return Err(invalid(
                "multi-host peer rank requires a peer-mode grammar_delivery controller",
            ));
        }
        let mut channel = Channel::new(socket)?;
        let result = (|| -> Result<()> {
            let mut hello = Vec::new();
            if hub_spoke {
                hello.extend_from_slice(HELLO_HUB_SPOKE_MAGIC);
            }
            number(&mut hello, rank);
            number(&mut hello, world);
            if hub_spoke {
                number(&mut hello, executor.manifest().graphs.len());
                for graph in &executor.manifest().graphs {
                    wire::string(&mut hello, &graph.name);
                }
            }
            hello.extend(layout(executor.manifest()));
            channel.send(HELLO, &hello)?;
            if hub_spoke {
                let Some(coord_tune) = startup_message(&mut channel, &mut executor, TUNE)? else { return Ok(()); };
                let mut reply = Vec::new();
                for index in executor.manifest().referenced_tuning_graphs() {
                    if let Err(error) = executor.run_tuning_graph(index) {
                        reply.extend(error.to_string().as_bytes());
                        break;
                    }
                }
                channel.send(TUNED, &reply)?;
                if !coord_tune.is_empty() {
                    return Err(invalid(String::from_utf8_lossy(&coord_tune).into_owned()));
                }
            } else {
                for expected_index in executor.manifest().referenced_tuning_graphs() {
                    let Some(bytes) = startup_message(&mut channel, &mut executor, TUNE)? else { return Ok(()); };
                    let mut reader = Reader(&bytes);
                    let index = reader.number()?;
                    reader.end()?;
                    if index != expected_index {
                        return Err(invalid("rank startup tuning order differs"));
                    }
                    let mut reply = bytes;
                    if let Err(error) = executor.run_tuning_graph(index) {
                        reply.extend(error.to_string().as_bytes());
                    }
                    channel.send(TUNED, &reply)?;
                }
            }
            let Some(ready) = startup_message(&mut channel, &mut executor, READY)? else { return Ok(()); };
            if !ready.is_empty() {
                return Err(invalid("unexpected coordinator readiness payload"));
            }
            executor.finish_startup()?;
            channel.send(STARTED, &[])?;
            watchdog = Some(RankWedgeWatchdog::spawn(
                "flare-peer-wd",
                || false,
                Arc::clone(&watchdog_state),
                TIMEOUT + WATCHDOG_GRACE,
                WATCHDOG_GRACE,
                WATCHDOG_POLL,
                move |reason| {
                    eprintln!(
                        "tensor-parallel peer rank {rank} wedged ({reason:?}); terminating the CUDA process",
                    );
                    std::process::abort();
                },
            )?);
            flare_eos::prefer_high_capacity_cpus();
            serve_rank_loop_mode(
                &mut executor,
                &mut channel,
                &mut leases,
                &watchdog_state,
                TIMEOUT,
                sleep_controller.as_ref(),
                hub_spoke,
            )
        })();
        if let Err(error) = &result {
            watchdog_state.begin_close();
            let _ = channel.nonblocking(false);
            let _ = channel.send(FAILED, error.to_string().as_bytes());
        }
        result
    })();
    watchdog_state.begin_close();
    let shutdown = match result {
        Ok(()) => executor.close(),
        Err(error) => {
            if let Some(gd) = &executor.manifest().grammar_delivery {
                gd.controller.cancel();
            }
            executor.abandon(error)
        }
    };
    leases.finish_shutdown(&shutdown);
    drop(watchdog.take());
    shutdown
}
