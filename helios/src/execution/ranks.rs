/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Direct scheduler execution on one CUDA rank or a coordinated rank group.

#[cfg(feature = "server")]
use super::{OwnedUpload, SleepLevel, SleepOutcome, WakeOutcome};
use super::{
    ExecutionManifest, FrameCompletion, GraphExecutor, RankStream, StepSideband,
    TensorParallelExecutor, Upload,
};
use crate::{Result, Shutdown, cache::Fence, offload::PeerGraphLeases};

pub enum RankPeers {
    Processes(Vec<RankStream>),
    Threads(Vec<ExecutionManifest>),
}

enum RankExecutorInner {
    Threaded(Box<super::threaded::ThreadedExecutor>),
    Local(Box<GraphExecutor>),
    Parallel(Box<TensorParallelExecutor>),
}

impl RankExecutorInner {
    #[allow(dead_code)]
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

    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    fn submit_step_with_sideband(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
        sideband: StepSideband,
    ) -> Result<Option<Fence>> {
        match self {
            Self::Local(executor) => executor.submit_step_with_sideband(
                graph,
                uploads,
                requires_empty_queue,
                blocks_following,
                &sideband.persistent_uploads,
            ),
            Self::Parallel(executor) => executor.submit_step_with_sideband(
                graph,
                uploads,
                requires_empty_queue,
                blocks_following,
                sideband,
            ),
            Self::Threaded(executor) => executor.submit_step_with_sideband(
                graph,
                uploads,
                requires_empty_queue,
                blocks_following,
                &sideband.persistent_uploads,
            ),
        }
    }

    #[cfg(feature = "server")]
    fn set_engram_overlay(
        &mut self,
        state: Option<&crate::engram::EngramOverlayState>,
    ) -> Result<()> {
        match self {
            Self::Local(_) | Self::Threaded(_) => Ok(()),
            Self::Parallel(executor) => executor.set_engram_overlay(state),
        }
    }

    #[allow(dead_code)]
    fn submit(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        grammar: bool,
    ) -> Result<Option<Fence>> {
        match self {
            Self::Local(executor) => executor.submit(graph, uploads, grammar),
            Self::Parallel(executor) => executor.submit(graph, uploads, grammar),
            Self::Threaded(executor) => executor.submit(graph, uploads, grammar),
        }
    }

    fn poll(&mut self) -> Result<Option<FrameCompletion>> {
        match self {
            Self::Local(executor) => executor.poll(),
            Self::Parallel(executor) => executor.poll(),
            Self::Threaded(executor) => executor.poll(),
        }
    }

    fn park(&self) -> bool {
        match self {
            Self::Local(executor) => executor.park(),
            Self::Parallel(executor) => executor.park(),
            Self::Threaded(_) => false,
        }
    }

    fn outstanding(&self) -> usize {
        match self {
            Self::Local(executor) => executor.outstanding(),
            Self::Parallel(executor) => executor.outstanding(),
            Self::Threaded(executor) => executor.outstanding(),
        }
    }

    #[cfg(feature = "server")]
    fn manifest(&self) -> &ExecutionManifest {
        match self {
            Self::Local(executor) => executor.manifest(),
            Self::Parallel(executor) => executor.manifest(),
            Self::Threaded(executor) => executor.manifest(),
        }
    }

    #[cfg(feature = "server")]
    fn can_submit_step(&self, graph: usize, requires_empty_queue: bool, blocks_following: bool) -> bool {
        match self {
            Self::Local(executor) => {
                executor.can_submit_step(graph, requires_empty_queue, blocks_following)
            }
            Self::Parallel(executor) => {
                executor.can_submit_step(graph, requires_empty_queue, blocks_following)
            }
            Self::Threaded(executor) => {
                executor.can_submit_step(graph, requires_empty_queue, blocks_following)
            }
        }
    }

    #[cfg(feature = "server")]
    fn next_fence(&self) -> Result<Fence> {
        match self {
            Self::Local(executor) => executor.next_fence(),
            Self::Parallel(executor) => executor.next_fence(),
            Self::Threaded(executor) => executor.next_fence(),
        }
    }

    fn is_poisoned(&self) -> bool {
        match self {
            Self::Local(executor) => executor.is_poisoned(),
            Self::Parallel(executor) => executor.is_poisoned(),
            Self::Threaded(executor) => executor.is_poisoned(),
        }
    }

    #[cfg(feature = "server")]
    fn synchronize_idle(&self) -> Result<()> {
        match self {
            Self::Local(executor) => executor.synchronize_idle(),
            Self::Parallel(executor) => executor.synchronize_idle(),
            Self::Threaded(executor) => executor.synchronize_idle(),
        }
    }

    #[cfg(feature = "server")]
    fn world_size(&self) -> usize {
        match self {
            Self::Local(_) => 1,
            Self::Parallel(executor) => executor.world_size(),
            Self::Threaded(executor) => executor.world_size(),
        }
    }

    #[cfg(feature = "server")]
    fn upload_rank_buffers(&mut self, per_rank: Vec<Vec<OwnedUpload>>) -> Result<()> {
        match self {
            Self::Local(executor) => {
                if per_rank.len() != 1 {
                    return Err(crate::Error::admission(
                        crate::AdmissionError::Invalid,
                        format!(
                            "rank buffer upload expected 1 rank payload for local executor, got {}",
                            per_rank.len()
                        ),
                    ));
                }
                let borrowed: Vec<Upload<'_>> = per_rank[0]
                    .iter()
                    .map(|u| Upload {
                        buffer: &u.buffer,
                        offset: u.offset,
                        bytes: &u.bytes,
                    })
                    .collect();
                executor.upload_buffers(&borrowed)
            }
            Self::Parallel(executor) => executor.upload_rank_buffers(per_rank),
            Self::Threaded(executor) => executor.upload_rank_buffers(per_rank),
        }
    }

    #[cfg(feature = "server")]
    fn read_rank0_buffer(
        &mut self,
        buffer: &str,
        offset: usize,
        nbytes: usize,
    ) -> Result<Vec<u8>> {
        match self {
            Self::Local(executor) => executor.read_buffer(buffer, offset, nbytes),
            Self::Parallel(executor) => executor.read_rank0_buffer(buffer, offset, nbytes),
            Self::Threaded(executor) => executor.read_rank0_buffer(buffer, offset, nbytes),
        }
    }

    #[cfg(feature = "server")]
    fn validate_peers_sleep(&mut self, level: SleepLevel) -> Result<()> {
        match self {
            Self::Local(_) | Self::Threaded(_) => Ok(()),
            Self::Parallel(executor) => executor.validate_peers_sleep(level),
        }
    }

    #[cfg(feature = "server")]
    fn sleep_peers(
        &mut self,
        level: SleepLevel,
        timeout: std::time::Duration,
    ) -> Result<Option<SleepOutcome>> {
        match self {
            Self::Local(_) | Self::Threaded(_) => Ok(None),
            Self::Parallel(executor) => executor.sleep_peers(level, timeout).map(Some),
        }
    }

    #[cfg(feature = "server")]
    fn downgrade_peers(
        &mut self,
        timeout: std::time::Duration,
    ) -> Result<Option<SleepOutcome>> {
        match self {
            Self::Local(_) | Self::Threaded(_) => Ok(None),
            Self::Parallel(executor) => executor.downgrade_peers(timeout).map(Some),
        }
    }

    #[cfg(feature = "server")]
    fn wake_peers(
        &mut self,
        current_level: SleepLevel,
        timeout: std::time::Duration,
    ) -> Result<Option<WakeOutcome>> {
        match self {
            Self::Local(_) | Self::Threaded(_) => Ok(None),
            Self::Parallel(executor) => executor.wake_peers(current_level, timeout).map(Some),
        }
    }

    #[cfg(feature = "server")]
    fn coordinates_wake_tuning(&self) -> bool {
        matches!(self, Self::Parallel(_)) && self.manifest().async_transfers.is_some()
    }

    #[cfg(feature = "server")]
    fn replay_wake_tuning(&mut self, timeout: std::time::Duration) -> Result<()> {
        match self {
            Self::Local(_) | Self::Threaded(_) => Ok(()),
            Self::Parallel(executor) => executor.replay_wake_tuning(timeout),
        }
    }

    fn close(&mut self) -> Shutdown {
        match self {
            Self::Local(executor) => executor.close(),
            Self::Parallel(executor) => executor.close(),
            Self::Threaded(executor) => executor.close(),
        }
    }
}

pub(crate) struct RankExecutor {
    inner: RankExecutorInner,
    leases: PeerGraphLeases,
}

fn merge_peer_copy_graphs(manifest: &ExecutionManifest, peers: Option<&RankPeers>) -> Vec<bool> {
    let mut merged = manifest.peer_copy_graphs.clone();
    if let Some(RankPeers::Threads(ranks)) = peers {
        for peer in ranks {
            if peer.peer_copy_graphs.len() > merged.len() {
                merged.resize(peer.peer_copy_graphs.len(), false);
            }
            for (dst, &src) in merged.iter_mut().zip(&peer.peer_copy_graphs) {
                *dst |= src;
            }
        }
    }
    merged
}

impl RankExecutor {
    /// # Safety
    /// Prepared graphs, contexts, buffers, and b12x IPC allocations must remain
    /// retained until coordinated drain. Peer sockets identify ranks 1..world.
    pub(crate) unsafe fn new(
        manifest: ExecutionManifest,
        peers: Option<RankPeers>,
    ) -> Result<Self> {
        let copy_gate = manifest
            .copy_gate
            .clone()
            .or_else(|| manifest.offload.as_ref().and_then(|b| b.copy_gate()));
        let peer_copy_graphs = merge_peer_copy_graphs(&manifest, peers.as_ref());
        let inner = match peers {
            Some(RankPeers::Threads(ranks)) => {
                unsafe { super::threaded::ThreadedExecutor::new(manifest, ranks) }
                    .map(|executor| RankExecutorInner::Threaded(Box::new(executor)))?
            }
            Some(RankPeers::Processes(peers)) => {
                let hub_spoke = manifest.is_hub_spoke();
                unsafe {
                    if hub_spoke {
                        TensorParallelExecutor::new_hub_spoke(manifest, peers)
                    } else {
                        TensorParallelExecutor::new(manifest, peers)
                    }
                }
                .map(|executor| RankExecutorInner::Parallel(Box::new(executor)))?
            }
            None => unsafe { GraphExecutor::new(manifest) }
                .map(|executor| RankExecutorInner::Local(Box::new(executor)))?,
        };
        Ok(Self {
            inner,
            leases: PeerGraphLeases::new(copy_gate, peer_copy_graphs),
        })
    }

    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(crate) fn submit_step(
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

    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(crate) fn submit_step_with_sideband(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
        sideband: StepSideband,
    ) -> Result<Option<Fence>> {
        let inner = &mut self.inner;
        self.leases.with_submit_lease(
            graph,
            inner,
            |inner| {
                inner.submit_step_with_sideband(
                    graph,
                    uploads,
                    requires_empty_queue,
                    blocks_following,
                    sideband,
                )
            },
            |inner| inner.is_poisoned(),
        )
    }

    #[cfg(feature = "server")]
    pub(crate) fn set_engram_overlay(
        &mut self,
        state: Option<&crate::engram::EngramOverlayState>,
    ) -> Result<()> {
        self.inner.set_engram_overlay(state)
    }

    #[allow(dead_code)]
    pub(crate) fn submit(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        grammar: bool,
    ) -> Result<Option<Fence>> {
        let inner = &mut self.inner;
        self.leases.with_submit_lease(
            graph,
            inner,
            |inner| inner.submit(graph, uploads, grammar),
            |inner| inner.is_poisoned(),
        )
    }

    pub(crate) fn poll(&mut self) -> Result<Option<FrameCompletion>> {
        match self.inner.poll() {
            Ok(completion) => {
                if let Some(ref frame) = completion {
                    self.leases.release_through(frame.fence);
                }
                Ok(completion)
            }
            Err(error) => {
                if self.inner.is_poisoned() && !self.leases.is_empty() {
                    self.leases.poison(error.to_string());
                }
                Err(error)
            }
        }
    }

    /// Wait briefly for this rank's running frame; false when the caller should keep polling.
    pub(crate) fn park(&self) -> bool {
        self.inner.park()
    }

    pub(crate) fn outstanding(&self) -> usize {
        self.inner.outstanding()
    }

    #[cfg(feature = "server")]
    pub(crate) fn manifest(&self) -> &ExecutionManifest {
        self.inner.manifest()
    }

    #[cfg(feature = "server")]
    pub(crate) fn can_submit_step(
        &self,
        graph: usize,
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> bool {
        !self.leases.should_drain_for_offload()
            && self
                .inner
                .can_submit_step(graph, requires_empty_queue, blocks_following)
    }

    #[cfg(feature = "server")]
    pub(crate) fn next_fence(&self) -> Result<Fence> {
        self.inner.next_fence()
    }

    #[cfg(feature = "server")]
    pub(crate) fn has_copy_gate(&self) -> bool {
        self.leases.has_gate()
    }

    #[cfg(feature = "server")]
    pub(crate) fn set_offload_background_urgent(&self, urgent: bool) {
        self.leases.set_background_urgent(urgent);
    }

    #[cfg(feature = "server")]
    pub(crate) fn synchronize_idle(&self) -> Result<()> {
        self.inner.synchronize_idle()
    }

    #[cfg(feature = "server")]
    pub(crate) fn world_size(&self) -> usize {
        self.inner.world_size()
    }

    #[cfg(feature = "server")]
    pub(crate) fn upload_rank_buffers(&mut self, per_rank: Vec<Vec<OwnedUpload>>) -> Result<()> {
        self.inner.upload_rank_buffers(per_rank)
    }

    #[cfg(feature = "server")]
    pub(crate) fn read_rank0_buffer(
        &mut self,
        buffer: &str,
        offset: usize,
        nbytes: usize,
    ) -> Result<Vec<u8>> {
        self.inner.read_rank0_buffer(buffer, offset, nbytes)
    }

    #[cfg(feature = "server")]
    pub(crate) fn validate_peers_sleep(&mut self, level: SleepLevel) -> Result<()> {
        self.inner.validate_peers_sleep(level)
    }

    #[cfg(feature = "server")]
    pub(crate) fn sleep_peers(
        &mut self,
        level: SleepLevel,
        timeout: std::time::Duration,
    ) -> Result<Option<SleepOutcome>> {
        self.inner.sleep_peers(level, timeout)
    }

    #[cfg(feature = "server")]
    pub(crate) fn downgrade_peers(
        &mut self,
        timeout: std::time::Duration,
    ) -> Result<Option<SleepOutcome>> {
        self.inner.downgrade_peers(timeout)
    }

    #[cfg(feature = "server")]
    pub(crate) fn wake_peers(
        &mut self,
        current_level: SleepLevel,
        timeout: std::time::Duration,
    ) -> Result<Option<WakeOutcome>> {
        self.inner.wake_peers(current_level, timeout)
    }

    #[cfg(feature = "server")]
    pub(crate) fn coordinates_wake_tuning(&self) -> bool {
        self.inner.coordinates_wake_tuning()
    }

    #[cfg(feature = "server")]
    pub(crate) fn replay_wake_tuning(&mut self, timeout: std::time::Duration) -> Result<()> {
        self.inner.replay_wake_tuning(timeout)
    }

    /// True when this executor supports copying KV pages between device VRAM and host-backed VMM tiers.
    #[cfg(feature = "server")]
    pub(crate) fn supports_kv_page_migration(&self) -> bool {
        self.manifest().cache.is_some()
    }

    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(crate) fn start_kv_migration(
        &mut self,
        pairs: &[(crate::cache::PageId, crate::cache::PageId)],
        priority: crate::offload::OffloadPriority,
        required_fence: Fence,
    ) -> Result<super::kv_migration::KvMigrationStart> {
        match &mut self.inner {
            RankExecutorInner::Local(executor) => {
                executor.start_kv_migration(pairs, priority, required_fence)
            }
            RankExecutorInner::Threaded(executor) => {
                executor.start_kv_migration(pairs, priority, required_fence)
            }
            RankExecutorInner::Parallel(executor) => {
                executor.start_kv_migration(pairs, priority, required_fence)
            }
        }
    }

    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(crate) fn poll_kv_migration(
        &mut self,
    ) -> Result<Option<super::kv_migration::KvMigrationOutcome>> {
        match &mut self.inner {
            RankExecutorInner::Local(executor) => {
                // A lost migration worker or an undrained copy stream may still write pages,
                // so this executor stops submitting.
                let outcome = executor.poll_kv_migration().inspect_err(|error| {
                    executor.poison(error.clone());
                })?;
                if let Some(super::kv_migration::KvMigrationOutcome {
                    result: Err(error),
                    drained: false,
                }) = &outcome
                {
                    executor.poison(error.clone());
                }
                Ok(outcome)
            }
            RankExecutorInner::Threaded(executor) => executor.poll_kv_migration(),
            RankExecutorInner::Parallel(executor) => executor.poll_kv_migration(),
        }
    }


    pub(crate) fn close(&mut self) -> Shutdown {
        // Drain graph frames holding `CopyEngineGate` peer-copy graph leases through
        // `self.poll()` before `self.inner.close()` waits on any in-flight `KvMigrationWorker`,
        // whose copies may wait on the same gate. Without held leases, `inner.close()` drains
        // the frames in its own shutdown order.
        while !self.leases.is_empty() && self.inner.outstanding() > 0 {
            match self.poll() {
                Ok(Some(_)) => {}
                Ok(None) => {
                    // A successful park already waited on the hardware; otherwise back off
                    // instead of spinning on `poll`.
                    if !self.park() {
                        std::thread::sleep(std::time::Duration::from_micros(50));
                    }
                }
                Err(error) => {
                    self.leases.poison(error.to_string());
                    break;
                }
            }
        }
        let shutdown = self.inner.close();
        self.leases.finish_shutdown(&shutdown);
        shutdown
    }
}

impl Drop for RankExecutor {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::tests::manifest;

    #[test]
    fn merge_peer_copy_graphs_unions_asymmetric_local_ranks() {
        let mut root = manifest();
        root.peer_copy_graphs = vec![false, true];
        let mut peer = manifest();
        peer.peer_copy_graphs = vec![true, false, true];
        let peers = RankPeers::Threads(vec![peer]);

        let merged = merge_peer_copy_graphs(&root, Some(&peers));
        assert_eq!(merged, vec![true, true, true]);
    }

    #[test]
    fn manifest_rejects_mismatched_peer_copy_graphs_length() {
        let mut bad = manifest();
        bad.peer_copy_graphs = vec![true, false];
        let err = bad
            .validate()
            .expect_err("mismatched peer_copy_graphs length must fail validation");
        assert!(
            err.to_string().contains("peer_copy_graphs"),
            "unexpected validation error: {err}"
        );
    }

    #[test]
    fn peer_graph_leases_uses_manifest_copy_gate_when_offload_disabled() {
        let mut root = manifest();
        let gate = std::sync::Arc::new(crate::offload::CopyEngineGate::new());
        root.copy_gate = Some(gate.clone());
        root.offload = None;
        let resolved = root
            .copy_gate
            .clone()
            .or_else(|| root.offload.as_ref().and_then(|b| b.copy_gate()));
        assert!(resolved.is_some());
        let leases = PeerGraphLeases::new(resolved, vec![true]);
        assert!(leases.has_gate());
    }
}
