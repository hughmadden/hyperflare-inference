/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Direct scheduler execution on one CUDA rank or a coordinated rank group.

use super::{
    ExecutionManifest, FrameCompletion, GraphExecutor, RankStream, SleepLevel, SleepOutcome,
    TensorParallelExecutor, Upload, WakeOutcome,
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
    Pipeline(Box<super::pipeline::StageClient<super::pipeline::LocalRankBackend>>),
}

impl RankExecutorInner {
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    fn submit_step(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
        decode_slots: u64,
    ) -> Result<Option<Fence>> {
        match self {
            Self::Local(executor) => {
                executor.submit_step(graph, uploads, requires_empty_queue, blocks_following)
            }
            // Multi-process / cross-node socket ranks (`RankPeers::Processes`) retain the
            // single-flag wire protocol and conservatively drain the queue before any
            // `blocks_following` step.
            Self::Parallel(executor) => {
                executor.submit(graph, uploads, requires_empty_queue || blocks_following)
            }
            Self::Threaded(executor) => {
                executor.submit_step(graph, uploads, requires_empty_queue, blocks_following)
            }
            Self::Pipeline(executor) => {
                executor.submit_with_slots(graph, uploads, requires_empty_queue, blocks_following, decode_slots)
            }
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
            Self::Pipeline(executor) => executor.submit(graph, uploads, grammar),
        }
    }

    fn poll(&mut self) -> Result<Option<FrameCompletion>> {
        match self {
            Self::Local(executor) => executor.poll(),
            Self::Parallel(executor) => executor.poll(),
            Self::Threaded(executor) => executor.poll(),
            Self::Pipeline(executor) => executor.poll(),
        }
    }

    fn park(&self) -> bool {
        match self {
            Self::Local(executor) => executor.park(),
            Self::Parallel(executor) => executor.park(),
            Self::Threaded(_) => false,
            Self::Pipeline(executor) => executor.park(),
        }
    }

    fn outstanding(&self) -> usize {
        match self {
            Self::Local(executor) => executor.outstanding(),
            Self::Parallel(executor) => executor.outstanding(),
            Self::Threaded(executor) => executor.outstanding(),
            Self::Pipeline(executor) => executor.outstanding(),
        }
    }

    #[cfg(feature = "server")]
    fn manifest(&self) -> &ExecutionManifest {
        match self {
            Self::Local(executor) => executor.manifest(),
            Self::Parallel(executor) => executor.manifest(),
            Self::Threaded(executor) => executor.manifest(),
            Self::Pipeline(executor) => executor.manifest(),
        }
    }

    #[cfg(feature = "server")]
    fn can_submit_step(
        &self,
        graph: usize,
        requires_empty_queue: bool,
        blocks_following: bool,
        decode_slots: u64,
    ) -> bool {
        match self {
            Self::Local(executor) => {
                executor.can_submit_step(graph, requires_empty_queue, blocks_following)
            }
            Self::Parallel(executor) => {
                executor.can_submit(requires_empty_queue || blocks_following)
            }
            Self::Threaded(executor) => {
                executor.can_submit_step(graph, requires_empty_queue, blocks_following)
            }
            Self::Pipeline(executor) => {
                executor.can_submit_with_slots(graph, requires_empty_queue, blocks_following, decode_slots)
            }
        }
    }

    #[cfg(feature = "server")]
    fn next_fence(&self) -> Result<Fence> {
        match self {
            Self::Local(executor) => executor.next_fence(),
            Self::Parallel(executor) => executor.next_fence(),
            Self::Threaded(executor) => executor.next_fence(),
            Self::Pipeline(executor) => executor.next_fence(),
        }
    }

    fn is_poisoned(&self) -> bool {
        match self {
            Self::Local(executor) => executor.is_poisoned(),
            Self::Parallel(executor) => executor.is_poisoned(),
            Self::Threaded(executor) => executor.is_poisoned(),
            Self::Pipeline(executor) => executor.is_poisoned(),
        }
    }

    fn synchronize_idle(&self) -> Result<()> {
        match self {
            Self::Local(executor) => executor.synchronize_idle(),
            Self::Parallel(executor) => executor.synchronize_idle(),
            Self::Threaded(executor) => executor.synchronize_idle(),
            Self::Pipeline(executor) => executor.synchronize_idle(),
        }
    }

    fn validate_peers_sleep(&mut self, level: SleepLevel) -> Result<()> {
        match self {
            Self::Local(_) | Self::Threaded(_) => Ok(()),
            Self::Parallel(executor) => executor.validate_peers_sleep(level),
            Self::Pipeline(_) => Err(crate::Error::execution(
                crate::ExecutionError::State,
                "sleep is not supported on paired pipeline stages",
            )),
        }
    }

    fn sleep_peers(
        &mut self,
        level: SleepLevel,
        timeout: std::time::Duration,
    ) -> Result<Option<SleepOutcome>> {
        match self {
            Self::Local(_) | Self::Threaded(_) => Ok(None),
            Self::Parallel(executor) => executor.sleep_peers(level, timeout).map(Some),
            Self::Pipeline(_) => Err(crate::Error::execution(
                crate::ExecutionError::State,
                "sleep is not supported on paired pipeline stages",
            )),
        }
    }

    fn downgrade_peers(
        &mut self,
        timeout: std::time::Duration,
    ) -> Result<Option<SleepOutcome>> {
        match self {
            Self::Local(_) | Self::Threaded(_) => Ok(None),
            Self::Parallel(executor) => executor.downgrade_peers(timeout).map(Some),
            Self::Pipeline(_) => Err(crate::Error::execution(
                crate::ExecutionError::State,
                "sleep is not supported on paired pipeline stages",
            )),
        }
    }

    fn wake_peers(
        &mut self,
        current_level: SleepLevel,
        timeout: std::time::Duration,
    ) -> Result<Option<WakeOutcome>> {
        match self {
            Self::Local(_) | Self::Threaded(_) => Ok(None),
            Self::Parallel(executor) => executor.wake_peers(current_level, timeout).map(Some),
            Self::Pipeline(_) => Err(crate::Error::execution(
                crate::ExecutionError::State,
                "sleep is not supported on paired pipeline stages",
            )),
        }
    }

    fn close(&mut self) -> Shutdown {
        match self {
            Self::Local(executor) => executor.close(),
            Self::Parallel(executor) => executor.close(),
            Self::Threaded(executor) => executor.close(),
            Self::Pipeline(executor) => executor.close(),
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
        unsafe { Self::with_stage(manifest, peers, None) }
    }

    /// # Safety
    /// The same resource and drain requirements as `new` apply to both rank groups.
    pub(crate) unsafe fn with_stage(
        manifest: ExecutionManifest,
        peers: Option<RankPeers>,
        stage: Option<super::pipeline::StageDownstreamConfig>,
    ) -> Result<Self> {
        match stage {
            Some(config) => {
                let peer_manifests = match peers {
                    None => Vec::new(),
                    Some(RankPeers::Threads(ranks)) => ranks,
                    Some(RankPeers::Processes(_)) => {
                        return Err(crate::Error::execution(
                            crate::ExecutionError::State,
                            "paired two-stage serving supports local single-rank or same-process threaded TP groups only",
                        ));
                    }
                };
                super::pipeline::validate_offload(&manifest, &peer_manifests)?;
                let gate = manifest
                    .offload
                    .as_ref()
                    .and_then(|binding| binding.copy_gate());
                let mut p2p_cfg = config.p2p;
                if p2p_cfg.enabled
                    && super::threaded::resolve_stage_b_p2p(&manifest, Some((p2p_cfg.min_bytes, None)))
                        .is_none()
                {
                    p2p_cfg.enabled = false;
                }
                let connected = super::pipeline::connect_downstream(&manifest, &config)?;
                let receive_nic_numa = connected.receive_numa_node();
                let local = unsafe {
                    super::pipeline::LocalRankBackend::new_stage_b(
                        manifest,
                        peer_manifests,
                        p2p_cfg,
                        receive_nic_numa,
                    )?
                };
                let client = super::pipeline::StageClient::from_connected(local, connected);
                return Ok(Self {
                    inner: RankExecutorInner::Pipeline(Box::new(client)),
                    // The local backend holds the graph lease only during local
                    // execution. Keep the gate here for scheduler urgency updates.
                    leases: PeerGraphLeases::new(gate, Vec::new()),
                });
            }
            None => {
                let peer_has_pipeline = match peers.as_ref() {
                    Some(RankPeers::Threads(ranks)) => {
                        ranks.iter().any(super::pipeline::has_pipeline_bindings)
                    }
                    _ => false,
                };
                if super::pipeline::has_pipeline_bindings(&manifest) || peer_has_pipeline {
                    return Err(crate::Error::execution(
                        crate::ExecutionError::Manifest,
                        "partial pipeline core requires --stage-listen or --stage-connect",
                    ));
                }
            }
        }
        let copy_gate = manifest.offload.as_ref().and_then(|b| b.copy_gate());
        let peer_copy_graphs = merge_peer_copy_graphs(&manifest, peers.as_ref());
        let inner = match peers {
            Some(RankPeers::Threads(ranks)) => {
                unsafe { super::threaded::ThreadedExecutor::new(manifest, ranks) }
                    .map(|executor| RankExecutorInner::Threaded(Box::new(executor)))?
            }
            Some(RankPeers::Processes(peers)) => {
                unsafe { TensorParallelExecutor::new(manifest, peers) }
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
        decode_slots: u64,
    ) -> Result<Option<Fence>> {
        let inner = &mut self.inner;
        self.leases.with_submit_lease(
            graph,
            inner,
            |inner| inner.submit_step(graph, uploads, requires_empty_queue, blocks_following, decode_slots),
            |inner| inner.is_poisoned(),
        )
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
        decode_slots: u64,
    ) -> bool {
        !self.leases.should_drain_for_offload()
            && self
                .inner
                .can_submit_step(graph, requires_empty_queue, blocks_following, decode_slots)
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
    pub(crate) fn stage_decode_batch(&self) -> Option<usize> {
        match &self.inner {
            RankExecutorInner::Pipeline(stage) => stage.decode_batch,
            _ => None,
        }
    }

    #[cfg(feature = "server")]
    pub(crate) fn stage_prefill_slice(&self) -> Option<usize> {
        match &self.inner {
            RankExecutorInner::Pipeline(stage) => stage.prefill_slice.map(std::num::NonZeroUsize::get),
            _ => None,
        }
    }

    #[cfg(feature = "server")]
    pub(crate) fn stage_migration_pages(&self) -> Option<usize> {
        match &self.inner {
            RankExecutorInner::Pipeline(stage) => stage.migration_pages.map(std::num::NonZeroUsize::get),
            _ => None,
        }
    }

    #[cfg(feature = "server")]
    pub(crate) fn stage_split_from(&self) -> Option<usize> {
        match &self.inner {
            RankExecutorInner::Pipeline(stage) => stage.split_from.map(std::num::NonZeroUsize::get),
            _ => None,
        }
    }

    #[cfg(feature = "server")]
    pub(crate) fn last_stage_timing(&self) -> Option<crate::execution::pipeline::StageTiming> {
        match &self.inner {
            RankExecutorInner::Pipeline(stage) => stage.last_stage_timing(),
            _ => None,
        }
    }

    #[cfg(feature = "server")]
    pub(crate) fn is_multi_host(&self) -> bool {
        matches!(self.inner, RankExecutorInner::Parallel(_))
    }

    /// True when this executor supports copying KV pages between device VRAM and host-backed VMM tiers.
    #[cfg(feature = "server")]
    pub(crate) fn supports_kv_page_migration(&self) -> bool {
        self.manifest().cache.is_some()
    }

    #[cfg(feature = "server")]
    pub(crate) fn migrate_kv_pages(
        &mut self,
        pairs: &[(crate::cache::PageId, crate::cache::PageId)],
    ) -> Result<()> {
        match &mut self.inner {
            RankExecutorInner::Local(executor) => executor.migrate_kv_pages(pairs),
            RankExecutorInner::Threaded(executor) => executor.migrate_kv_pages(pairs),
            RankExecutorInner::Parallel(executor) => executor.migrate_kv_pages(pairs),
            RankExecutorInner::Pipeline(executor) => executor.migrate_kv_pages(pairs),
        }
    }

    #[cfg(feature = "server")]
    pub(crate) fn bind_prefix_store(
        &self,
        store: Box<dyn flare_selene::HostStore>,
        sample: super::pipeline::PeerStoreSample,
    ) -> Box<dyn flare_selene::HostStore> {
        match &self.inner {
            RankExecutorInner::Pipeline(client) => client.mirror(store, sample),
            _ => store,
        }
    }

    pub(crate) fn close(&mut self) -> Shutdown {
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
}
