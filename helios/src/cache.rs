/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Immutable terminal prefix metadata with explicit GPU readiness and retirement.

mod hash;

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ops::ControlFlow;

use crate::Result;
pub use flare_selene::{CheckpointId, PageId};
pub use hash::{
    merge_untrusted_span_conditioning, untrusted_span_conditioning_events, ConditioningEvent,
    OverlayDigest, PrefixHistory, PrefixKey, HASH_BLOCK_TOKENS,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SnapshotId(pub u32);

/// Completion on one ordered timeline covering every relevant GPU stream.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct Fence(pub u64);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum RetentionRole {
    #[default]
    Endpoint,
    Message,
    Anchor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct RetentionRank {
    pub use_epoch: u64,
    pub role: RetentionRole,
    pub consumed_tokens: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct StateSnapshot {
    pub id: SnapshotId,
    pub consumed_tokens: u64,
}

#[derive(Clone, Debug)]
pub struct Publication {
    pub parent: Option<CheckpointId>,
    pub consumed_tokens: u64,
    pub tail_pages: Vec<PageId>,
    pub snapshot: StateSnapshot,
    pub ready_after: Fence,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PublishResult {
    Created { id: CheckpointId, ready: bool },
    Existing { id: CheckpointId, ready: bool },
}

impl PublishResult {
    pub fn id(self) -> CheckpointId {
        match self {
            Self::Created { id, .. } | Self::Existing { id, .. } => id,
        }
    }
}

/// Reuse priority multiplier for cross-request reused checkpoints in GDSF
/// eviction ordering (`f = 4` for reused entries, `1` for un-reused entries).
const REUSE_PRIORITY_MULTIPLIER: u128 = 4;

/// Subtree heat for a device-VRAM demotion candidate, separating subtree protection and
/// access recency from `child_count > 0` / role tie-breakers so destructive host-tier
/// eviction only displaces strictly colder host leaves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DemotionHeat {
    pub(crate) subtree_protected: bool,
    pub(crate) subtree_accessed: u64,
    pub(crate) self_protected: bool,
}

/// Ordering key for host-tier leaf eviction victims (coldest evicted first).
pub(crate) type HostEvictionKey = (bool, u64, RetentionRole, CheckpointId);

/// Cold-start prefill cost fallback (8,000 tokens/s = 125,000 ns/token) used
/// when a checkpoint is published before prefill graphs have been measured.
pub(crate) const FALLBACK_NS_PER_TOKEN: u64 = 125_000;

/// Maximum compacted ancestor keys retained per surviving GPU checkpoint for
/// zero-copy GPU cache split lookups.
const MAX_COMPACTED_ANCESTORS_PER_CHECKPOINT: usize = 256;

/// Per-request prefix-cache write ceiling derived from HTTP `Cache-Control`
/// request directives (RFC 9111 `no-store`) or continuation ephemerality.
///
/// Ordered from least restrictive (`Default`) to most restrictive (`NoStore`)
/// so combining directives selects the strictest policy via `Ord::max`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PrefixCacheWritePolicy {
    /// Publish GPU checkpoints and offer them to any attached host store.
    #[default]
    Default,
    /// Publish GPU checkpoints for in-VRAM reuse without offering them to any
    /// attached host/disk/pool store; existing GPU and host prefixes remain readable.
    GpuOnly,
    /// Do not publish new GPU checkpoints, initiate host/pool inbound restores,
    /// mutate shared checkpoint retention roles, or emit host-offload offers
    /// for this request; existing GPU VRAM prefixes remain readable.
    NoStore,
}

impl PrefixCacheWritePolicy {
    /// Whether a request with this policy may publish GPU checkpoints or
    /// restore inbound host/pool checkpoints into GPU VRAM.
    pub fn allows_gpu_checkpoints(self) -> bool {
        !matches!(self, Self::NoStore)
    }

    /// Whether a request with this policy may offer checkpoints or reuse
    /// notifications to an attached host/disk/pool store.
    pub fn allows_host_offload(self) -> bool {
        matches!(self, Self::Default)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CheckpointCost {
    pub prefill_ns: u64,
    pub snapshot_backing_pages: usize,
    pub host_restore_ns: Option<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CompactedAncestor {
    key: PrefixKey,
    bucket: [u8; 16],
}

#[derive(Clone, Debug)]
pub struct Checkpoint {
    id: CheckpointId,
    parent: Option<CheckpointId>,
    prefix: PrefixKey,
    bucket: [u8; 16],
    tail_pages: Vec<PageId>,
    /// Ancestor keys compacted into this checkpoint's `tail_pages`, sorted
    /// strictly descending by `consumed_tokens`.
    compacted_ancestors: Vec<CompactedAncestor>,
    snapshot: SnapshotId,
    ready_after: Fence,
    ready: bool,
    last_use: Fence,
    child_count: usize,
    only_child: Option<CheckpointId>,
    direct_pins: u64,
    pins: u64,
    accessed: u64,
    role: RetentionRole,
    preserve_boundary: bool,
    reused: bool,
    prefill_ns: u64,
    snapshot_backing_pages: usize,
    host_restore_ns: Option<u64>,
    clock_base_l: u128,
    offloadable: bool,
}

impl Checkpoint {
    pub fn retention_rank(&self) -> RetentionRank {
        RetentionRank {
            use_epoch: self.accessed,
            role: self.role,
            consumed_tokens: self.prefix.consumed_tokens,
        }
    }

    pub fn id(&self) -> CheckpointId {
        self.id
    }
    pub fn parent(&self) -> Option<CheckpointId> {
        self.parent
    }
    pub fn prefix(&self) -> PrefixKey {
        self.prefix
    }
    /// Digest of the aligned hash-block boundary at or below the endpoint, which
    /// keys host-store buckets.
    pub fn bucket(&self) -> [u8; 16] {
        self.bucket
    }
    pub fn tail_pages(&self) -> &[PageId] {
        &self.tail_pages
    }
    pub fn snapshot(&self) -> SnapshotId {
        self.snapshot
    }
    pub fn ready(&self) -> bool {
        self.ready
    }

    pub fn pin_count(&self) -> u64 {
        self.pins
    }
    pub fn child_count(&self) -> usize {
        self.child_count
    }
    pub(crate) fn only_child(&self) -> Option<CheckpointId> {
        self.only_child
    }
    pub fn prefill_ns(&self) -> u64 {
        self.prefill_ns
    }
    pub fn host_restore_ns(&self) -> Option<u64> {
        self.host_restore_ns
    }
    #[cfg(test)]
    pub(crate) fn preserves_boundary(&self) -> bool {
        self.preserve_boundary
    }
    pub(crate) fn last_use_fence(&self) -> Fence {
        self.last_use
    }
    /// Highest GPU fence that wrote or read this checkpoint's pages.
    pub(crate) fn last_write_fence(&self) -> Fence {
        self.last_use.max(self.ready_after)
    }
    /// Whether this checkpoint may be offered to attached host/disk/pool stores.
    pub(crate) fn offloadable(&self) -> bool {
        self.offloadable
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Lookup {
    pub checkpoint: Option<CheckpointId>,
    pub consumed_tokens: u64,
    pub pages: Vec<PageId>,
    pub snapshot: Option<SnapshotId>,
}

/// Compacted ancestor whose complete KV pages remain resident inside a ready
/// GPU checkpoint's `tail_pages`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompactedMatch {
    pub child: CheckpointId,
    pub key: PrefixKey,
}

/// Logically evicted resources, which are not yet permission to reuse storage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RetiredResources {
    pub checkpoint: CheckpointId,
    pub key: PrefixKey,
    /// The single child that took this checkpoint's pages when it was compacted.
    pub heir: Option<CheckpointId>,
    pub pages: Vec<PageId>,
    pub snapshot: SnapshotId,
    pub retire_after: Fence,
}

/// Storage that eviction could retire, as projected by `reclaimable_if_pinned`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Reclaimable {
    pub pages: Vec<PageId>,
    pub snapshots: Vec<SnapshotId>,
}

/// One release reported by `PrefixCheckpointCache::walk_reclaimable`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReclaimStep<'a> {
    /// A snapshot id that eviction could release.
    Snapshot(SnapshotId),
    /// KV pages that eviction could release.
    Pages(&'a [PageId]),
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReclaimedResources {
    pub pages: Vec<PageId>,
    pub snapshots: Vec<SnapshotId>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CompletionUpdate {
    pub published: Vec<CheckpointId>,
    pub reusable: ReclaimedResources,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EvictionTarget {
    pub pages: usize,
    pub snapshots: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EvictionReport {
    pub retired: Vec<RetiredResources>,
    pub pages_scheduled: usize,
    pub snapshots_scheduled: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheStats {
    pub published_checkpoints: usize,
    pub pending_checkpoints: usize,
    pub cached_pages: usize,
    pub pinned_cached_pages: usize,
    pub idle_cached_pages: usize,
    pub retired_pages: usize,
    pub retired_snapshots: usize,
    pub owned_pages: usize,
    pub owned_snapshots: usize,
}

/// CPU cache policy over externally allocated GPU storage.
///
/// A Created result transfers logical ownership of the proposal's private pages
/// and snapshot to this cache. Existing or error retains them with the caller;
/// pending writes to unused duplicate resources still require caller retirement.
/// Snapshot IDs cover the recipe's complete continuation state and saved hidden
/// vector. Page IDs cover every layer's corresponding immutable cache storage.
#[derive(Clone)]
pub struct PrefixCheckpointCache {
    identity: [u8; 32],
    page_tokens: usize,
    page_capacity: u32,
    snapshot_capacity: u32,
    nodes: BTreeMap<CheckpointId, Checkpoint>,
    /// Checkpoints indexed by `(consumed_tokens, id)` so reverse iteration walks
    /// every subtree bottom-up in O(visited) with zero allocation even after splits
    /// assign parent IDs above child IDs.
    nodes_by_depth: BTreeSet<(u64, CheckpointId)>,
    prefixes: HashMap<PrefixKey, CheckpointId>,
    /// Compacted ancestors indexed by their aligned hash-block bucket digest so
    /// split lookups probe only matching prefix blocks without scanning `nodes`.
    compacted_by_bucket: HashMap<[u8; 16], HashSet<(PrefixKey, CheckpointId)>>,
    owned_pages: HashSet<PageId>,
    owned_snapshots: HashSet<SnapshotId>,
    retirement: Vec<RetiredResources>,
    completed: Fence,
    next_id: u64,
    clock: u64,
    /// Ready and unready checkpoints and their tail pages, kept as `nodes` changes so
    /// `stats` does not scan it. The runtime loop reads stats on every pass.
    ready_checkpoints: usize,
    unready_checkpoints: usize,
    tail_pages: usize,
    ready_tail_pages: usize,
    pinned_tail_pages: usize,
    direct_pinned_checkpoints: usize,
    /// Monotonic GDSF inflation clock (ns per freed VRAM page) advanced on leaf
    /// evictions so recomputation value and recency unify without turnover cliffs.
    inflation_l: u128,
}

impl PrefixCheckpointCache {
    pub fn new(
        identity: [u8; 32],
        page_capacity: u32,
        snapshot_capacity: u32,
        page_tokens: usize,
    ) -> Result<Self> {
        if page_tokens == 0 {
            return Err("physical cache pages require a positive token capacity".into());
        }
        Ok(Self {
            identity,
            page_tokens,
            page_capacity,
            snapshot_capacity,
            nodes: BTreeMap::new(),
            nodes_by_depth: BTreeSet::new(),
            prefixes: HashMap::new(),
            compacted_by_bucket: HashMap::new(),
            owned_pages: HashSet::new(),
            owned_snapshots: HashSet::new(),
            retirement: Vec::new(),
            completed: Fence(0),
            next_id: 1,
            clock: 0,
            ready_checkpoints: 0,
            unready_checkpoints: 0,
            tail_pages: 0,
            ready_tail_pages: 0,
            pinned_tail_pages: 0,
            direct_pinned_checkpoints: 0,
            inflation_l: 0,
        })
    }

    /// Add a checkpoint entering `nodes` to the counts `stats` reports.
    fn count(&mut self, node: &Checkpoint) {
        debug_assert_eq!(node.pins, 0);
        if node.ready {
            self.ready_checkpoints += 1;
            self.ready_tail_pages += node.tail_pages.len();
        } else {
            self.unready_checkpoints += 1;
        }
        self.tail_pages += node.tail_pages.len();
    }

    /// Remove a checkpoint leaving `nodes` from the counts `stats` reports.
    fn uncount(&mut self, node: &Checkpoint) {
        debug_assert_eq!(node.direct_pins, 0, "retired pinned checkpoint");
        if node.ready {
            self.ready_checkpoints -= 1;
            self.ready_tail_pages -= node.tail_pages.len();
        } else {
            self.unready_checkpoints -= 1;
        }
        self.tail_pages -= node.tail_pages.len();
    }

    pub fn completed(&self) -> Fence {
        self.completed
    }

    pub fn checkpoint(&self, id: CheckpointId) -> Result<&Checkpoint> {
        self.nodes.get(&id).ok_or_else(|| {
            crate::Error::execution(
                crate::ExecutionError::State,
                format!("unknown or retired checkpoint {}", id.value()),
            )
        })
    }

    pub(crate) fn has_pins(&self) -> bool {
        self.direct_pinned_checkpoints != 0
    }

    pub(crate) fn single_child(&self, id: CheckpointId) -> Option<CheckpointId> {
        let node = self.nodes.get(&id)?;
        debug_assert_eq!(
            node.only_child,
            (node.child_count == 1).then(|| {
                self.nodes
                    .values()
                    .find(|child| child.parent == Some(id))
                    .map(|child| child.id)
                    .unwrap()
            })
        );
        node.only_child
    }

    /// The GPU-ready checkpoint published under `prefix`, if any.
    pub fn ready_by_prefix(&self, prefix: &PrefixKey) -> Option<CheckpointId> {
        let id = *self.prefixes.get(prefix)?;
        self.nodes[&id].ready.then_some(id)
    }

    /// Checkpoints from `id` up to the root, each followed by its parent.
    pub(crate) fn chain(&self, id: CheckpointId) -> Result<Vec<CheckpointId>> {
        let mut chain = Vec::new();
        let mut next = Some(id);
        while let Some(id) = next {
            let checkpoint = self.checkpoint(id)?;
            chain.push(id);
            next = checkpoint.parent;
        }
        Ok(chain)
    }

    fn history_matches(&self, history: &PrefixHistory) -> Result<()> {
        if history.identity() != self.identity {
            return Err("prefix history belongs to a different model/recipe identity".into());
        }
        Ok(())
    }

    #[cfg(test)]
    pub fn publish(
        &mut self,
        history: &PrefixHistory,
        proposal: &Publication,
    ) -> Result<PublishResult> {
        self.publish_with_retention(history, proposal, RetentionRole::Endpoint, 0)
    }

    pub fn new_use_epoch(&mut self) -> Result<u64> {
        self.clock = self
            .clock
            .checked_add(1)
            .ok_or("cache demand epoch exhausted")?;
        Ok(self.clock)
    }

    /// Whether a checkpoint carries cross-request reuse protection weight.
    fn is_protected(&self, node: &Checkpoint) -> bool {
        node.reused
    }

    fn node_span_tokens(&self, node: &Checkpoint) -> u64 {
        let parent_tokens = node
            .parent
            .and_then(|parent| self.nodes.get(&parent))
            .map_or(0, |parent| parent.prefix.consumed_tokens);
        node.prefix.consumed_tokens.saturating_sub(parent_tokens)
    }

    fn effective_prefill_ns(&self, node: &Checkpoint) -> u64 {
        if node.prefill_ns > 0 {
            node.prefill_ns
        } else {
            self.node_span_tokens(node)
                .saturating_mul(FALLBACK_NS_PER_TOKEN)
        }
    }

    fn miss_cost_ns(&self, node: &Checkpoint, role_preserving: bool) -> u64 {
        if role_preserving {
            return 0;
        }
        let prefill = self.effective_prefill_ns(node);
        match node.host_restore_ns {
            Some(restore_ns) => prefill.min(restore_ns),
            None => prefill,
        }
    }

    fn freed_pages(node: &Checkpoint, freeable_snapshot_pages: Option<usize>) -> u64 {
        let snap = freeable_snapshot_pages.unwrap_or(node.snapshot_backing_pages);
        if node.child_count == 0 {
            node.tail_pages.len().saturating_add(snap).max(1) as u64
        } else {
            snap.max(1) as u64
        }
    }

    /// GDSF eviction priority (ns per freed VRAM page, smallest evicted first).
    pub(crate) fn gdsf_priority(
        &self,
        node: &Checkpoint,
        role_preserving: bool,
        freeable_snapshot_pages: Option<usize>,
    ) -> u128 {
        let miss = self.miss_cost_ns(node, role_preserving);
        if miss == 0 {
            return 0;
        }
        let mult = if node.reused {
            REUSE_PRIORITY_MULTIPLIER
        } else {
            1
        };
        let freed = u128::from(Self::freed_pages(node, freeable_snapshot_pages));
        let density = u128::from(miss).saturating_mul(mult) / freed;
        node.clock_base_l.saturating_add(density)
    }

    #[cfg(test)]
    pub(crate) fn eviction_key(&self, node: &Checkpoint) -> (u128, RetentionRank, CheckpointId) {
        let role_preserving = self.is_role_preserving(node);
        (
            self.gdsf_priority(node, role_preserving, None),
            node.retention_rank(),
            node.id,
        )
    }

    /// Record or clear the host-RAM restore latency for a checkpoint without
    /// advancing its recency clock.
    pub fn set_host_restore_ns(&mut self, id: CheckpointId, restore_ns: Option<u64>) {
        if let Some(node) = self.nodes.get_mut(&id) {
            node.host_restore_ns = restore_ns;
        }
    }

    /// Clear all host-resident restore latency hints (for example, after the host
    /// store evicts or expires records so VRAM eviction never relies on stale hints).
    pub fn clear_host_restore_hints(&mut self) {
        for node in self.nodes.values_mut() {
            node.host_restore_ns = None;
        }
    }

    fn mark_reused(&mut self, id: CheckpointId) {
        let node = self.nodes.get_mut(&id).unwrap();
        node.reused = true;
    }

    /// Refresh this snapshot's demand; sharing ancestor pages does not reuse their snapshots.
    pub fn touch(&mut self, id: CheckpointId, use_epoch: u64) -> Result<()> {
        self.checkpoint(id)?;
        let base_l = self.inflation_l;
        let node = self.nodes.get_mut(&id).unwrap();
        node.accessed = node.accessed.max(use_epoch);
        node.clock_base_l = node.clock_base_l.max(base_l);
        Ok(())
    }

    /// Refresh demand recency and record a cross-request prefix reuse hit.
    pub fn touch_hit(&mut self, id: CheckpointId, use_epoch: u64) -> Result<()> {
        self.touch(id, use_epoch)?;
        self.mark_reused(id);
        Ok(())
    }

    pub fn promote(&mut self, id: CheckpointId, role: RetentionRole, use_epoch: u64) -> Result<()> {
        self.touch(id, use_epoch)?;
        let node = self.nodes.get_mut(&id).unwrap();
        node.role = node.role.max(role);
        Ok(())
    }

    /// Marks an interior boundary checkpoint (such as a message anchor preceding
    /// an open reasoning block) so single-child compaction into a descendant is
    /// not treated as role-preserving cost-zero compaction.
    pub(crate) fn preserve_boundary(&mut self, id: CheckpointId) -> Result<()> {
        self.checkpoint(id)?;
        self.nodes.get_mut(&id).unwrap().preserve_boundary = true;
        Ok(())
    }

    /// Promotes a checkpoint and its ancestor chain from GPU-only
    /// (`offloadable = false`) to host-offloadable (`offloadable = true`).
    /// Promotion is monotone and never demotes an already-offloadable shared
    /// prefix back to GPU-only.
    pub(crate) fn mark_offloadable(&mut self, id: CheckpointId) -> Result<()> {
        for ancestor in self.chain(id)? {
            self.nodes.get_mut(&ancestor).unwrap().offloadable = true;
        }
        Ok(())
    }

    pub fn publish_with_retention(
        &mut self,
        history: &PrefixHistory,
        proposal: &Publication,
        role: RetentionRole,
        use_epoch: u64,
    ) -> Result<PublishResult> {
        self.publish_with_retention_and_cost(
            history,
            proposal,
            role,
            use_epoch,
            true,
            CheckpointCost::default(),
        )
    }

    pub(crate) fn publish_with_retention_and_cost(
        &mut self,
        history: &PrefixHistory,
        proposal: &Publication,
        role: RetentionRole,
        use_epoch: u64,
        record_existing_hit: bool,
        cost: CheckpointCost,
    ) -> Result<PublishResult> {
        self.publish_with_retention_cost_and_offloadable(
            history,
            proposal,
            role,
            use_epoch,
            record_existing_hit,
            cost,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn publish_with_retention_cost_and_offloadable(
        &mut self,
        history: &PrefixHistory,
        proposal: &Publication,
        role: RetentionRole,
        use_epoch: u64,
        record_existing_hit: bool,
        cost: CheckpointCost,
        offloadable: bool,
    ) -> Result<PublishResult> {
        self.history_matches(history)?;
        let prefix = history.key_at(proposal.consumed_tokens).ok_or(
            "checkpoint endpoint must be an existing nonempty prefix in the supplied history",
        )?;
        let bucket = history.bucket_at(proposal.consumed_tokens).ok_or(
            "checkpoint endpoint has no aligned hash-block boundary in the supplied history",
        )?;
        if proposal.consumed_tokens == 0
            || proposal.snapshot.consumed_tokens != proposal.consumed_tokens
        {
            return Err(
                "snapshot consumed-token length must exactly equal the checkpoint endpoint".into(),
            );
        }
        let parent_chain = match proposal.parent {
            Some(id) => self.chain(id)?,
            None => Vec::new(),
        };
        let parent_len = if let Some(id) = proposal.parent {
            let parent = self.checkpoint(id)?;
            if !parent.ready {
                return Err("checkpoint parent is not GPU-ready".into());
            }
            if history.key_at(parent.prefix.consumed_tokens) != Some(parent.prefix) {
                return Err("checkpoint parent does not match the supplied prefix history".into());
            }
            parent.prefix.consumed_tokens
        } else {
            0
        };
        let tail_tokens = proposal
            .consumed_tokens
            .checked_sub(parent_len)
            .ok_or("checkpoint endpoint precedes its parent")?;
        if tail_tokens == 0
            || proposal.consumed_tokens / self.page_tokens as u64
                - parent_len / self.page_tokens as u64
                != proposal.tail_pages.len() as u64
        {
            return Err(
                "checkpoint must extend its parent and transfer exactly the additional complete pages"
                    .into(),
            );
        }
        let mut candidate_pages = HashSet::new();
        for page in &proposal.tail_pages {
            if page.0 >= self.page_capacity
                || self.owned_pages.contains(page)
                || !candidate_pages.insert(*page)
            {
                return Err(
                    "checkpoint tail pages are out of capacity, duplicated, or already owned"
                        .into(),
                );
            }
        }
        if proposal.snapshot.id.0 >= self.snapshot_capacity
            || self.owned_snapshots.contains(&proposal.snapshot.id)
        {
            return Err("checkpoint snapshot is out of capacity or already owned".into());
        }
        if let Some(id) = self.prefixes.get(&prefix).copied() {
            let existing = self.nodes.get_mut(&id).unwrap();
            existing.role = existing.role.max(role);
            existing.prefill_ns = existing.prefill_ns.max(cost.prefill_ns);
            if let Some(restore_ns) = cost.host_restore_ns {
                existing.host_restore_ns = Some(
                    existing
                        .host_restore_ns
                        .map_or(restore_ns, |prev| prev.min(restore_ns)),
                );
            }
            let ready = existing.ready;
            if offloadable {
                self.mark_offloadable(id)?;
            }
            if record_existing_hit {
                self.touch_hit(id, use_epoch)?;
            } else {
                self.touch(id, use_epoch)?;
            }
            for ancestor in parent_chain {
                let node = self.nodes.get_mut(&ancestor).unwrap();
                node.last_use = node.last_use.max(proposal.ready_after);
                if offloadable {
                    node.offloadable = true;
                }
            }
            return Ok(PublishResult::Existing { id, ready });
        }
        let inherited_reuse = proposal.parent.is_some_and(|parent_id| {
            let parent = &self.nodes[&parent_id];
            self.is_protected(parent) && parent_len.saturating_mul(2) >= tail_tokens
        });
        let next_id = self
            .next_id
            .checked_add(1)
            .ok_or("checkpoint ID counter exhausted")?;
        let id = CheckpointId::new(self.next_id);
        let ready = proposal.ready_after <= self.completed;
        let node = Checkpoint {
            id,
            parent: proposal.parent,
            prefix,
            bucket,
            tail_pages: proposal.tail_pages.clone(),
            compacted_ancestors: Vec::new(),
            snapshot: proposal.snapshot.id,
            ready_after: proposal.ready_after,
            ready,
            last_use: proposal.ready_after,
            child_count: 0,
            only_child: None,
            direct_pins: 0,
            pins: 0,
            accessed: use_epoch,
            role,
            preserve_boundary: false,
            reused: inherited_reuse,
            prefill_ns: cost.prefill_ns,
            snapshot_backing_pages: cost.snapshot_backing_pages,
            host_restore_ns: cost.host_restore_ns,
            clock_base_l: self.inflation_l,
            offloadable,
        };
        self.next_id = next_id;
        self.owned_pages.extend(candidate_pages);
        self.owned_snapshots.insert(proposal.snapshot.id);
        if let Some(parent) = proposal.parent {
            let parent_node = self.nodes.get_mut(&parent).unwrap();
            parent_node.child_count += 1;
            parent_node.only_child = if parent_node.child_count == 1 {
                Some(id)
            } else {
                None
            };
        }
        for ancestor in parent_chain {
            let node = self.nodes.get_mut(&ancestor).unwrap();
            node.last_use = node.last_use.max(proposal.ready_after);
            if offloadable {
                node.offloadable = true;
            }
        }
        self.prefixes.insert(prefix, id);
        self.count(&node);
        self.nodes_by_depth.insert((prefix.consumed_tokens, id));
        self.nodes.insert(id, node);
        Ok(PublishResult::Created { id, ready })
    }

    pub fn lookup(&self, history: &PrefixHistory) -> Result<Lookup> {
        self.history_matches(history)?;
        let selected = self
            .nodes
            .values()
            .filter(|node| {
                node.ready && history.key_at(node.prefix.consumed_tokens) == Some(node.prefix)
            })
            .max_by_key(|node| node.prefix.consumed_tokens)
            .map(|node| node.id);
        match selected {
            None => Ok(Lookup::default()),
            Some(id) => {
                let node = &self.nodes[&id];
                Ok(Lookup {
                    checkpoint: Some(id),
                    consumed_tokens: node.prefix.consumed_tokens,
                    pages: self.page_chain(id)?,
                    snapshot: Some(node.snapshot),
                })
            }
        }
    }

    fn insert_compacted_index(&mut self, child_id: CheckpointId, entries: &[CompactedAncestor]) {
        for &anc in entries {
            self.compacted_by_bucket
                .entry(anc.bucket)
                .or_default()
                .insert((anc.key, child_id));
        }
    }

    fn remove_compacted_index(&mut self, child_id: CheckpointId, entries: &[CompactedAncestor]) {
        for &anc in entries {
            if let Some(bucket) = self.compacted_by_bucket.get_mut(&anc.bucket) {
                bucket.remove(&(anc.key, child_id));
                if bucket.is_empty() {
                    self.compacted_by_bucket.remove(&anc.bucket);
                }
            }
        }
    }

    /// Deepest compacted ancestor matching `history` strictly above
    /// `resident_tokens` and strictly below `before` whose KV pages remain
    /// resident inside a ready GPU checkpoint.
    #[cfg(test)]
    pub(crate) fn lookup_compacted(
        &self,
        history: &PrefixHistory,
        resident_tokens: u64,
        before: u64,
    ) -> Result<Option<CompactedMatch>> {
        self.find_compacted_map(history, resident_tokens, before, Some)
    }

    /// Probes compacted ancestors matching `history` strictly above
    /// `resident_tokens` and strictly below `before` in descending token order,
    /// returning the first non-`None` result produced by `accept`.
    #[cfg(any(feature = "server", test))]
    pub(crate) fn find_compacted_map<T>(
        &self,
        history: &PrefixHistory,
        resident_tokens: u64,
        before: u64,
        mut accept: impl FnMut(CompactedMatch) -> Option<T>,
    ) -> Result<Option<T>> {
        self.history_matches(history)?;
        if self.compacted_by_bucket.is_empty() {
            return Ok(None);
        }
        let total = history.token_count().min(before.saturating_sub(1));
        if total <= resident_tokens {
            return Ok(None);
        }
        let block = HASH_BLOCK_TOKENS as u64;
        let Some(root) = history.key_at(0) else {
            return Ok(None);
        };
        let boundaries = history.aligned_boundaries();
        let probes = boundaries
            .iter()
            .rev()
            .filter(|boundary| boundary.consumed_tokens <= total)
            .chain(std::iter::once(&root))
            .take_while(|boundary| boundary.consumed_tokens + block > resident_tokens);
        let mut candidates: Vec<(PrefixKey, CheckpointId)> = Vec::new();
        for boundary in probes {
            let Some(entries) = self.compacted_by_bucket.get(&boundary.digest) else {
                continue;
            };
            candidates.clear();
            for &(key, child_id) in entries {
                if key.consumed_tokens > resident_tokens && key.consumed_tokens <= total {
                    candidates.push((key, child_id));
                }
            }
            if candidates.is_empty() {
                continue;
            }
            candidates.sort_unstable_by(|a, b| {
                b.0.consumed_tokens
                    .cmp(&a.0.consumed_tokens)
                    .then_with(|| a.0.digest.cmp(&b.0.digest))
                    .then_with(|| a.1.cmp(&b.1))
            });
            let mut last_rejected_key: Option<PrefixKey> = None;
            for &(key, child_id) in &candidates {
                if last_rejected_key == Some(key) {
                    continue;
                }
                let Some(node) = self.nodes.get(&child_id) else {
                    continue;
                };
                if !node.ready || node.prefix.consumed_tokens <= key.consumed_tokens {
                    continue;
                }
                if history.key_at(key.consumed_tokens) != Some(key) {
                    last_rejected_key = Some(key);
                    continue;
                }
                let parent_ok = node.parent.is_none_or(|pid| {
                    let parent = &self.nodes[&pid];
                    parent.ready
                        && parent.prefix.consumed_tokens < key.consumed_tokens
                        && history.bucket_at(parent.prefix.consumed_tokens) == Some(parent.bucket)
                        && history.key_at(parent.prefix.consumed_tokens) == Some(parent.prefix)
                });
                if !parent_ok {
                    continue;
                }
                if let Some(found) = accept(CompactedMatch {
                    child: child_id,
                    key,
                }) {
                    return Ok(Some(found));
                }
                last_rejected_key = Some(key);
            }
        }
        Ok(None)
    }

    /// Resolves the ready checkpoint in `child_id`'s ancestor chain (starting at
    /// `child_id`) whose `compacted_ancestors` currently holds `prefix`.
    ///
    /// When a concurrent split of a deeper compacted ancestor inserts a new
    /// parent above `child_id`, shallower compacted ancestors transfer onto that
    /// new parent; walking `self.chain(child_id)` locates the current ready
    /// holder while the caller's pin on `child_id` keeps every ancestor pinned.
    pub(crate) fn resolve_split_target(
        &self,
        child_id: CheckpointId,
        prefix: PrefixKey,
    ) -> Result<CheckpointId> {
        for ancestor_id in self.chain(child_id)? {
            let node = &self.nodes[&ancestor_id];
            if node.prefix.consumed_tokens <= prefix.consumed_tokens {
                break;
            }
            if node.ready
                && node
                    .compacted_ancestors
                    .iter()
                    .any(|anc| anc.key == prefix)
            {
                return Ok(ancestor_id);
            }
        }
        Err("target prefix is not a compacted ancestor of the child checkpoint".into())
    }

    /// Validates that `child_id` (or a ready ancestor in its chain after a
    /// concurrent deeper split) holds the compacted ancestor at `consumed_tokens`
    /// in `history`, returning `(target_id, parent, parent_len, split_pages)`.
    fn validate_split_target(
        &self,
        child_id: CheckpointId,
        history: &PrefixHistory,
        consumed_tokens: u64,
        prefix: PrefixKey,
    ) -> Result<(CheckpointId, Option<CheckpointId>, u64, usize)> {
        let child = self.checkpoint(child_id)?;
        if !child.ready {
            return Err("cannot split an unready checkpoint".into());
        }
        if consumed_tokens >= child.prefix.consumed_tokens {
            return Err("split endpoint must strictly precede child checkpoint".into());
        }
        let target_id = self.resolve_split_target(child_id, prefix)?;
        let target = &self.nodes[&target_id];
        let parent = target.parent;
        let parent_len = if let Some(pid) = parent {
            let parent_node = self.checkpoint(pid)?;
            if !parent_node.ready {
                return Err("split parent checkpoint is not GPU-ready".into());
            }
            if history.key_at(parent_node.prefix.consumed_tokens) != Some(parent_node.prefix) {
                return Err("split parent does not match the supplied prefix history".into());
            }
            parent_node.prefix.consumed_tokens
        } else {
            0
        };
        if consumed_tokens <= parent_len {
            return Err("split endpoint must strictly follow child's current parent".into());
        }
        let split_pages = (consumed_tokens / self.page_tokens as u64
            - parent_len / self.page_tokens as u64) as usize;
        if split_pages > target.tail_pages.len() {
            return Err("split page count exceeds child tail pages".into());
        }
        Ok((target_id, parent, parent_len, split_pages))
    }

    /// Read-only check that `child_id` can be split in place at `consumed_tokens`
    /// along `history`.
    pub(crate) fn can_split_compacted_ancestor(
        &self,
        child_id: CheckpointId,
        history: &PrefixHistory,
        consumed_tokens: u64,
    ) -> Result<()> {
        self.history_matches(history)?;
        if consumed_tokens == 0 {
            return Err("split endpoint must be positive".into());
        }
        let prefix = history
            .key_at(consumed_tokens)
            .ok_or("split endpoint must be an existing prefix in the supplied history")?;
        if self.prefixes.contains_key(&prefix) {
            return Ok(());
        }
        let _ = self.validate_split_target(child_id, history, consumed_tokens, prefix)?;
        Ok(())
    }

    /// Splits a compacted ancestor out of `child_id.tail_pages` in place with
    /// zero KV page copies, binding the restored continuation `snapshot` row to
    /// the re-created ancestor while preserving pins, `last_use` fences, GDSF
    /// metadata, and child page chains.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn split_compacted_ancestor(
        &mut self,
        child_id: CheckpointId,
        history: &PrefixHistory,
        consumed_tokens: u64,
        snapshot: StateSnapshot,
        ready_after: Fence,
        role: RetentionRole,
        use_epoch: u64,
        record_existing_hit: bool,
        cost: CheckpointCost,
        offloadable: bool,
    ) -> Result<PublishResult> {
        self.history_matches(history)?;
        if ready_after > self.completed {
            return Err("split checkpoint must be GPU-ready at split time".into());
        }
        let prefix = history.key_at(consumed_tokens).ok_or(
            "split endpoint must be an existing nonempty prefix in the supplied history",
        )?;
        let bucket = history.bucket_at(consumed_tokens).ok_or(
            "split endpoint has no aligned hash-block boundary in the supplied history",
        )?;
        if consumed_tokens == 0 || snapshot.consumed_tokens != consumed_tokens {
            return Err(
                "snapshot consumed-token length must exactly equal the split endpoint".into(),
            );
        }
        if snapshot.id.0 >= self.snapshot_capacity || self.owned_snapshots.contains(&snapshot.id) {
            return Err("checkpoint snapshot is out of capacity or already owned".into());
        }
        if let Some(id) = self.prefixes.get(&prefix).copied() {
            let parent_chain = match self.nodes[&id].parent {
                Some(parent) => self.chain(parent)?,
                None => Vec::new(),
            };
            let existing = self.nodes.get_mut(&id).unwrap();
            existing.role = existing.role.max(role);
            existing.prefill_ns = existing.prefill_ns.max(cost.prefill_ns);
            if let Some(restore_ns) = cost.host_restore_ns {
                existing.host_restore_ns = Some(
                    existing
                        .host_restore_ns
                        .map_or(restore_ns, |prev| prev.min(restore_ns)),
                );
            }
            let ready = existing.ready;
            if offloadable {
                self.mark_offloadable(id)?;
            }
            if record_existing_hit {
                self.touch_hit(id, use_epoch)?;
            } else {
                self.touch(id, use_epoch)?;
            }
            for ancestor in parent_chain {
                let node = self.nodes.get_mut(&ancestor).unwrap();
                node.last_use = node.last_use.max(ready_after);
                if offloadable {
                    node.offloadable = true;
                }
            }
            return Ok(PublishResult::Existing { id, ready });
        }
        let (target_id, parent, parent_len, split_pages) =
            self.validate_split_target(child_id, history, consumed_tokens, prefix)?;
        let parent_chain = match parent {
            Some(pid) => self.chain(pid)?,
            None => Vec::new(),
        };
        let tail_tokens = consumed_tokens - parent_len;
        let inherited_reuse = parent.is_some_and(|parent_id| {
            let parent_node = &self.nodes[&parent_id];
            self.is_protected(parent_node) && parent_len.saturating_mul(2) >= tail_tokens
        });
        let next_id = self
            .next_id
            .checked_add(1)
            .ok_or("checkpoint ID counter exhausted")?;
        let id = CheckpointId::new(self.next_id);
        let a_eff_prefill = if cost.prefill_ns > 0 {
            cost.prefill_ns
        } else {
            tail_tokens.saturating_mul(FALLBACK_NS_PER_TOKEN)
        };
        let (
            ancestor_pages,
            ancestor_compacted,
            removed_prefix,
            child_pins,
            child_last_use,
            ancestor_offloadable,
        ) = {
            let child = self.nodes.get_mut(&target_id).unwrap();
            let suffix = child.tail_pages.split_off(split_pages);
            let ancestor_pages = std::mem::replace(&mut child.tail_pages, suffix);
            let mut ancestor_compacted = Vec::new();
            let mut removed_prefix = None;
            child.compacted_ancestors.retain(|&anc| {
                if anc.key.consumed_tokens < consumed_tokens {
                    ancestor_compacted.push(anc);
                    false
                } else if anc.key == prefix {
                    removed_prefix = Some(anc);
                    false
                } else {
                    true
                }
            });
            child.parent = Some(id);
            if child.prefill_ns > 0 {
                child.prefill_ns = child.prefill_ns.saturating_sub(a_eff_prefill);
            }
            (
                ancestor_pages,
                ancestor_compacted,
                removed_prefix,
                child.pins,
                child.last_use,
                offloadable || child.offloadable,
            )
        };
        if let Some(anc) = removed_prefix {
            self.remove_compacted_index(target_id, std::slice::from_ref(&anc));
        }
        self.remove_compacted_index(target_id, &ancestor_compacted);
        self.insert_compacted_index(id, &ancestor_compacted);
        if let Some(pid) = parent {
            let parent_node = self.nodes.get_mut(&pid).unwrap();
            if parent_node.only_child == Some(target_id) {
                parent_node.only_child = Some(id);
            }
        }
        for ancestor in parent_chain {
            let node = self.nodes.get_mut(&ancestor).unwrap();
            node.last_use = node.last_use.max(ready_after);
            if ancestor_offloadable {
                node.offloadable = true;
            }
        }
        let node = Checkpoint {
            id,
            parent,
            prefix,
            bucket,
            tail_pages: ancestor_pages,
            compacted_ancestors: ancestor_compacted,
            snapshot: snapshot.id,
            ready_after,
            ready: true,
            last_use: child_last_use.max(ready_after),
            child_count: 1,
            only_child: Some(target_id),
            direct_pins: 0,
            pins: child_pins,
            accessed: use_epoch,
            role,
            preserve_boundary: false,
            reused: inherited_reuse,
            prefill_ns: cost.prefill_ns,
            snapshot_backing_pages: cost.snapshot_backing_pages,
            host_restore_ns: cost.host_restore_ns,
            clock_base_l: self.inflation_l,
            offloadable: ancestor_offloadable,
        };
        self.next_id = next_id;
        self.owned_snapshots.insert(snapshot.id);
        self.prefixes.insert(prefix, id);
        // Pages moved 1:1 from ready `target_id` to ready `node` with identical pin state,
        // so `tail_pages`, `ready_tail_pages`, `pinned_tail_pages`, and
        // `direct_pinned_checkpoints` remain unchanged.
        self.ready_checkpoints += 1;
        self.nodes_by_depth.insert((prefix.consumed_tokens, id));
        self.nodes.insert(id, node);
        Ok(PublishResult::Created { id, ready: true })
    }

    pub fn page_chain(&self, id: CheckpointId) -> Result<Vec<PageId>> {
        let mut pages = Vec::new();
        for ancestor in self.chain(id)?.into_iter().rev() {
            pages.extend_from_slice(&self.nodes[&ancestor].tail_pages);
        }
        Ok(pages)
    }

    pub fn pin(&mut self, id: CheckpointId) -> Result<()> {
        if !self.checkpoint(id)?.ready {
            return Err("cannot pin a checkpoint before GPU readiness".into());
        }
        let chain = self.chain(id)?;
        if self.nodes[&id].direct_pins == u64::MAX
            || chain.iter().any(|id| self.nodes[id].pins == u64::MAX)
        {
            return Err("checkpoint reference count exhausted".into());
        }
        let node = self.nodes.get_mut(&id).unwrap();
        if node.direct_pins == 0 {
            self.direct_pinned_checkpoints += 1;
        }
        node.direct_pins += 1;
        for ancestor in chain {
            let ancestor_node = self.nodes.get_mut(&ancestor).unwrap();
            if ancestor_node.pins == 0 {
                self.pinned_tail_pages += ancestor_node.tail_pages.len();
            }
            ancestor_node.pins += 1;
        }
        Ok(())
    }

    pub fn unpin(&mut self, id: CheckpointId) -> Result<()> {
        if self.checkpoint(id)?.direct_pins == 0 {
            return Err("checkpoint has no direct pin to release".into());
        }
        let chain = self.chain(id)?;
        let node = self.nodes.get_mut(&id).unwrap();
        node.direct_pins -= 1;
        if node.direct_pins == 0 {
            self.direct_pinned_checkpoints -= 1;
        }
        for ancestor in chain {
            let ancestor_node = self.nodes.get_mut(&ancestor).unwrap();
            ancestor_node.pins -= 1;
            if ancestor_node.pins == 0 {
                self.pinned_tail_pages -= ancestor_node.tail_pages.len();
            }
        }
        Ok(())
    }

    /// Record GPU reads before submission; pinning alone does not track GPU use.
    pub fn mark_used(&mut self, id: CheckpointId, through: Fence) -> Result<()> {
        if !self.checkpoint(id)?.ready {
            return Err("cannot use a checkpoint before GPU readiness".into());
        }
        for ancestor in self.chain(id)? {
            let node = self.nodes.get_mut(&ancestor).unwrap();
            node.last_use = node.last_use.max(through);
        }
        Ok(())
    }

    /// Returns true when `ancestor` is `leaf` itself or any parent in `leaf`'s prefix chain.
    pub(crate) fn has_ancestor(&self, leaf: CheckpointId, ancestor: CheckpointId) -> bool {
        if leaf == ancestor {
            return true;
        }
        let Some(ancestor_tokens) = self
            .nodes
            .get(&ancestor)
            .map(|cp| cp.prefix.consumed_tokens)
        else {
            return false;
        };
        let mut cur = self.nodes.get(&leaf);
        while let Some(node) = cur {
            if node.id == ancestor {
                return true;
            }
            if node.prefix.consumed_tokens <= ancestor_tokens {
                return false;
            }
            cur = node.parent.and_then(|parent_id| self.nodes.get(&parent_id));
        }
        false
    }

    /// Checkpoints that demotion must skip: `exclude_leaf` and its ancestor chain, or an empty
    /// set (which does not allocate) when `exclude_leaf` is `None`. Fails closed if `exclude_leaf`
    /// names an unknown checkpoint.
    pub(crate) fn demotion_excluded_set(
        &self,
        exclude_leaf: Option<CheckpointId>,
    ) -> Result<HashSet<CheckpointId>> {
        self.demotion_excluded(exclude_leaf)
    }

    fn demotion_excluded(
        &self,
        exclude_leaf: Option<CheckpointId>,
    ) -> Result<HashSet<CheckpointId>> {
        match exclude_leaf {
            None => Ok(HashSet::new()),
            Some(leaf) => Ok(self.chain(leaf)?.into_iter().collect()),
        }
    }

    /// Whether `node` is idle, unpinned, GPU-quiescent, outside `excluded`, and still holds a
    /// device-VRAM page (`page_id < device_pages`) that demotion could move to host VMM.
    fn demotion_eligible(
        &self,
        node: &Checkpoint,
        device_pages: u32,
        excluded: &HashSet<CheckpointId>,
    ) -> bool {
        node.ready
            && node.pins == 0
            && node.last_use <= self.completed
            && !excluded.contains(&node.id)
            && node.tail_pages.iter().any(|p| p.0 < device_pages)
    }

    fn demotion_subtree_state(&self) -> (HashMap<CheckpointId, u64>, HashMap<CheckpointId, bool>) {
        let mut subtree_accessed: HashMap<CheckpointId, u64> =
            HashMap::with_capacity(self.nodes.len());
        let mut subtree_protected: HashMap<CheckpointId, bool> =
            HashMap::with_capacity(self.nodes.len());
        for &(_, id) in self.nodes_by_depth.iter().rev() {
            let node = &self.nodes[&id];
            let acc = subtree_accessed
                .get(&node.id)
                .copied()
                .unwrap_or(0)
                .max(node.accessed);
            subtree_accessed.insert(node.id, acc);
            let prot = subtree_protected
                .get(&node.id)
                .copied()
                .unwrap_or(false)
                || self.is_protected(node);
            subtree_protected.insert(node.id, prot);
            if let Some(parent) = node.parent {
                debug_assert!(
                    self.nodes[&parent].prefix.consumed_tokens < node.prefix.consumed_tokens
                );
                let p_acc = subtree_accessed.entry(parent).or_insert(0);
                *p_acc = (*p_acc).max(acc);
                let p_prot = subtree_protected.entry(parent).or_insert(false);
                *p_prot |= prot;
            }
        }
        (subtree_accessed, subtree_protected)
    }

    fn demotion_heat(
        &self,
        node: &Checkpoint,
        subtree_accessed: &HashMap<CheckpointId, u64>,
        subtree_protected: &HashMap<CheckpointId, bool>,
    ) -> DemotionHeat {
        DemotionHeat {
            subtree_protected: subtree_protected.get(&node.id).copied().unwrap_or(false),
            subtree_accessed: subtree_accessed
                .get(&node.id)
                .copied()
                .unwrap_or(node.accessed),
            self_protected: self.is_protected(node),
        }
    }

    /// Recomputes `DemotionHeat` for a single checkpoint `id` after cache mutations (such as
    /// compacting a hotter single-child descendant under `id`).
    pub(crate) fn demotion_heat_for(&self, id: CheckpointId) -> Option<DemotionHeat> {
        let node = self.nodes.get(&id)?;
        if node.child_count == 0 {
            let self_protected = self.is_protected(node);
            return Some(DemotionHeat {
                subtree_protected: self_protected,
                subtree_accessed: node.accessed,
                self_protected,
            });
        }
        let (subtree_accessed, subtree_protected) = self.demotion_subtree_state();
        Some(self.demotion_heat(node, &subtree_accessed, &subtree_protected))
    }

    fn demotion_key(
        node: &Checkpoint,
        heat: DemotionHeat,
    ) -> (bool, u64, bool, RetentionRole, CheckpointId) {
        (
            heat.subtree_protected,
            heat.subtree_accessed,
            node.child_count > 0,
            node.role,
            node.id,
        )
    }

    pub(crate) fn host_eviction_key(&self, node: &Checkpoint) -> HostEvictionKey {
        debug_assert_eq!(node.child_count, 0);
        (self.is_protected(node), node.accessed, node.role, node.id)
    }

    /// Returns all idle, unpinned, GPU-quiescent checkpoints that still hold at least one
    /// device-VRAM page (`page_id < device_pages`) together with their subtree heat, excluding
    /// `excluded`, ordered from lowest to highest demotion priority.
    pub(crate) fn demotable_device_checkpoints_with_heat_excluding(
        &self,
        device_pages: u32,
        excluded: &HashSet<CheckpointId>,
    ) -> Vec<(CheckpointId, DemotionHeat)> {
        let eligible: Vec<&Checkpoint> = self
            .nodes
            .values()
            .filter(|node| self.demotion_eligible(node, device_pages, excluded))
            .collect();
        if eligible.is_empty() {
            return Vec::new();
        }
        let (subtree_accessed, subtree_protected) = self.demotion_subtree_state();
        let mut candidates: Vec<_> = eligible
            .into_iter()
            .map(|node| {
                let heat = self.demotion_heat(node, &subtree_accessed, &subtree_protected);
                (Self::demotion_key(node, heat), node.id, heat)
            })
            .collect();
        candidates.sort_unstable_by_key(|&(key, _, _)| key);
        candidates
            .into_iter()
            .map(|(_, id, heat)| (id, heat))
            .collect()
    }

    /// Returns all idle, unpinned, GPU-quiescent checkpoints that still hold at least one
    /// device-VRAM page (`page_id < device_pages`), excluding `exclude_leaf` and its ancestor
    /// chain when specified, ordered from lowest to highest demotion priority.
    ///
    /// Descendant reuse protection and access recency propagate upward in one pass so shared
    /// system-prompt roots reflect active child sessions and every descendant demotes before its
    /// own ancestor (tie-breaking equal `subtree_accessed` via `child_count > 0`). Within each
    /// protection tier, access recency precedes `child_count > 0` and `RetentionRole`, so hot
    /// session leaves are not demoted ahead of cold sessions' interior checkpoints.
    ///
    /// Without an eligible checkpoint it returns before building the subtree state, so a
    /// caller polling under device pressure with every device checkpoint pinned or in use
    /// allocates nothing. Fails closed to an empty list if `exclude_leaf` is unknown.
    #[cfg(test)]
    pub(crate) fn demotable_device_checkpoints_excluding(
        &self,
        device_pages: u32,
        exclude_leaf: Option<CheckpointId>,
    ) -> Vec<CheckpointId> {
        let Ok(excluded) = self.demotion_excluded(exclude_leaf) else {
            return Vec::new();
        };
        self.demotable_device_checkpoints_with_heat_excluding(device_pages, &excluded)
            .into_iter()
            .map(|(id, _)| id)
            .collect()
    }

    /// Selects the lowest-priority idle, unpinned, GPU-quiescent checkpoint that still holds at
    /// least one device-VRAM page (`page_id < device_pages`) together with its subtree heat,
    /// excluding `excluded`.
    pub(crate) fn demotable_device_checkpoint_with_heat_excluding(
        &self,
        device_pages: u32,
        excluded: &HashSet<CheckpointId>,
    ) -> Option<(CheckpointId, DemotionHeat)> {
        let eligible = |node: &&Checkpoint| self.demotion_eligible(node, device_pages, excluded);
        if !self.nodes.values().any(|node| eligible(&node)) {
            return None;
        }
        let (subtree_accessed, subtree_protected) = self.demotion_subtree_state();
        self.nodes
            .values()
            .filter(eligible)
            .map(|node| {
                let heat = self.demotion_heat(node, &subtree_accessed, &subtree_protected);
                (node.id, heat, Self::demotion_key(node, heat))
            })
            .min_by_key(|&(_, _, key)| key)
            .map(|(id, heat, _)| (id, heat))
    }

    /// Selects the lowest-priority idle, unpinned, GPU-quiescent checkpoint that still holds at
    /// least one device-VRAM page (`page_id < device_pages`), excluding `exclude_leaf` and its
    /// ancestor chain when specified. Fails closed to `None` if `exclude_leaf` is unknown.
    #[cfg(test)]
    pub(crate) fn demotable_device_checkpoint_excluding(
        &self,
        device_pages: u32,
        exclude_leaf: Option<CheckpointId>,
    ) -> Option<CheckpointId> {
        let Ok(excluded) = self.demotion_excluded(exclude_leaf) else {
            return None;
        };
        self.demotable_device_checkpoint_with_heat_excluding(device_pages, &excluded)
            .map(|(id, _)| id)
    }

    /// Whether `node` is strictly colder than `candidate` (with `candidate_heat`) for destructive
    /// host-tier eviction during demotion.
    ///
    /// Comparing strictly on `(is_protected, accessed)` excludes `child_count > 0`, role, and ID
    /// tie-breakers so an interior device checkpoint cannot displace an equally-hot host `Anchor`
    /// or its own hottest descendant. For descendants of `candidate`, `node.accessed` must also
    /// be strictly older than `candidate_heat.subtree_accessed` (and a non-protected ancestor
    /// cannot borrow a descendant's protection to evict a protected descendant), preventing a
    /// reused parent in VRAM from cannibalizing its own latest turn in host VMM.
    pub(crate) fn is_strictly_colder_host_victim(
        &self,
        node: &Checkpoint,
        candidate: CheckpointId,
        candidate_heat: DemotionHeat,
    ) -> bool {
        let node_protected = self.is_protected(node);
        if (node_protected, node.accessed)
            >= (
                candidate_heat.subtree_protected,
                candidate_heat.subtree_accessed,
            )
        {
            return false;
        }
        if self.has_ancestor(node.id, candidate) {
            return node.accessed < candidate_heat.subtree_accessed
                && (!node_protected || candidate_heat.self_protected);
        }
        true
    }

    /// Whether `node` is a ready, unpinned, GPU-quiescent host-tier leaf outside `excluded`
    /// that can be considered for destructive host-tier eviction during demotion.
    pub(crate) fn is_evictable_host_leaf(
        &self,
        node: &Checkpoint,
        device_pages: u32,
        excluded: &HashSet<CheckpointId>,
    ) -> bool {
        node.ready
            && node.pins == 0
            && node.child_count == 0
            && node.last_use.max(node.ready_after) <= self.completed
            && !excluded.contains(&node.id)
            && node.tail_pages.iter().all(|p| p.0 >= device_pages)
    }

    pub(crate) fn compact_ancestor_key(&self, node: &Checkpoint) -> HostEvictionKey {
        debug_assert_eq!(node.child_count, 1);
        (self.is_protected(node), node.accessed, node.role, node.id)
    }

    /// Whether `node` is a ready, unpinned, GPU-quiescent, role-preserving single-child ancestor
    /// outside `excluded` whose compaction preserves all KV pages while retiring its snapshot.
    pub(crate) fn is_compactable_host_snapshot_ancestor(
        &self,
        node: &Checkpoint,
        excluded: &HashSet<CheckpointId>,
    ) -> bool {
        node.ready
            && node.pins == 0
            && node.child_count == 1
            && node.last_write_fence() <= self.completed
            && !excluded.contains(&node.id)
            && self.is_role_preserving(node)
    }

    /// Whether `node`'s snapshot aliases at least one host VMM page (`page_id >= device_pages`).
    pub(crate) fn snapshot_has_host_pages(
        node: &Checkpoint,
        device_pages: u32,
        snapshot_pages: &[std::ops::Range<u32>],
    ) -> bool {
        snapshot_pages
            .get(node.snapshot.0 as usize)
            .is_some_and(|range| range.start.max(device_pages) < range.end)
    }

    /// Whether immediately retiring `node`'s snapshot drops at least one host VMM page
    /// (`page_id >= device_pages`) from `page_snapshot_refs == 1` to `0`.
    pub(crate) fn snapshot_frees_unaliased_host_page(
        node: &Checkpoint,
        device_pages: u32,
        page_snapshot_refs: &[u32],
        snapshot_pages: &[std::ops::Range<u32>],
    ) -> bool {
        snapshot_pages
            .get(node.snapshot.0 as usize)
            .is_some_and(|range| {
                let start = range.start.max(device_pages);
                start < range.end && (start..range.end).any(|p| page_snapshot_refs[p as usize] == 1)
            })
    }

    /// Whether immediately retiring host-tier leaf `node` frees at least one unaliased host VMM
    /// page (`page_id >= device_pages`).
    pub(crate) fn host_leaf_frees_unaliased_page(
        node: &Checkpoint,
        device_pages: u32,
        page_snapshot_refs: &[u32],
        snapshot_pages: &[std::ops::Range<u32>],
    ) -> bool {
        let frees_tail = node
            .tail_pages
            .iter()
            .any(|p| page_snapshot_refs[p.0 as usize] == 0);
        frees_tail
            || Self::snapshot_frees_unaliased_host_page(
                node,
                device_pages,
                page_snapshot_refs,
                snapshot_pages,
            )
    }

    /// Collects all ready, unpinned, GPU-quiescent, role-preserving single-child ancestors
    /// outside `excluded` whose snapshot overlaps host VMM pages, ordered coldest first by
    /// `(is_protected, accessed, role, id)` so demotion can free host-aliased snapshot pages
    /// without losing KV history.
    pub(crate) fn compactable_host_snapshot_ancestors(
        &self,
        device_pages: u32,
        snapshot_pages: &[std::ops::Range<u32>],
        excluded: &HashSet<CheckpointId>,
    ) -> Vec<(HostEvictionKey, CheckpointId)> {
        self.nodes
            .values()
            .filter(|node| {
                self.is_compactable_host_snapshot_ancestor(node, excluded)
                    && Self::snapshot_has_host_pages(node, device_pages, snapshot_pages)
            })
            .map(|node| (self.compact_ancestor_key(node), node.id))
            .collect()
    }

    /// Collects ready, unpinned, GPU-quiescent host-tier leaf checkpoints outside `excluded` in a
    /// single pass, keyed by `(is_protected, accessed, role, id)` for min-heap eviction order.
    /// When `colder_than` is provided, retains only leaves strictly colder than that candidate.
    pub(crate) fn host_leaf_eviction_candidates(
        &self,
        device_pages: u32,
        colder_than: Option<(CheckpointId, DemotionHeat)>,
        excluded: &HashSet<CheckpointId>,
    ) -> Vec<(HostEvictionKey, CheckpointId)> {
        self.nodes
            .values()
            .filter(|node| {
                self.is_evictable_host_leaf(node, device_pages, excluded)
                    && colder_than.is_none_or(|(candidate, heat)| {
                        self.is_strictly_colder_host_victim(node, candidate, heat)
                    })
            })
            .map(|node| (self.host_eviction_key(node), node.id))
            .collect()
    }

    /// Returns every idle, unpinned, GPU-quiescent checkpoint in `leaf`'s chain (including
    /// `leaf`) that still holds at least one host VMM page (`page_id >= device_pages`), ordered
    /// from the root toward `leaf`.
    ///
    /// Shallowest shared ancestors come first so that, under a limited promotion budget,
    /// concurrent turns sharing a system prompt converge onto device-resident roots.
    pub fn promotable_host_checkpoints(
        &self,
        leaf: CheckpointId,
        device_pages: u32,
    ) -> Vec<CheckpointId> {
        let Ok(mut chain) = self.chain(leaf) else {
            return Vec::new();
        };
        chain.retain(|id| {
            let node = &self.nodes[id];
            node.ready
                && node.pins == 0
                && node.last_use <= self.completed
                && node.tail_pages.iter().any(|p| p.0 >= device_pages)
        });
        chain.reverse();
        chain
    }

    /// Counts host VMM pages (`page_id >= device_pages`) held by idle, unpinned, GPU-quiescent
    /// checkpoints along `leaf`'s ancestor chain.
    pub fn promotable_host_page_count(&self, leaf: CheckpointId, device_pages: u32) -> usize {
        let Ok(chain) = self.chain(leaf) else {
            return 0;
        };
        chain
            .into_iter()
            .filter_map(|id| {
                let node = &self.nodes[&id];
                (node.ready && node.pins == 0 && node.last_use <= self.completed)
                    .then(|| node.tail_pages.iter().filter(|p| p.0 >= device_pages).count())
            })
            .sum()
    }

    /// Atomically replaces physical page IDs owned by an idle, unpinned, GPU-quiescent
    /// checkpoint after its KV planes have been copied to the destination page slots.
    pub fn remap_tail_pages(
        &mut self,
        id: CheckpointId,
        swaps: &[(PageId, PageId)],
    ) -> Result<()> {
        if self.try_remap_tail_pages(id, swaps)? {
            Ok(())
        } else {
            Err("page migration source does not belong to target checkpoint".into())
        }
    }

    /// Like [`Self::remap_tail_pages`], returning `Ok(false)` without mutating state when a
    /// concurrent split has moved one or more source pages out of `id`'s `tail_pages`.
    pub(crate) fn try_remap_tail_pages(
        &mut self,
        id: CheckpointId,
        swaps: &[(PageId, PageId)],
    ) -> Result<bool> {
        if swaps.is_empty() {
            return Ok(true);
        }
        let node = self.checkpoint(id)?;
        if !node.ready || node.pins != 0 || node.last_use > self.completed {
            return Err("cannot remap pages of an active, pinned, or unreadied checkpoint".into());
        }
        let mut mapping = HashMap::with_capacity(swaps.len());
        let mut destinations = HashSet::with_capacity(swaps.len());
        for &(old, new) in swaps {
            if old == new || new.0 >= self.page_capacity {
                return Err("invalid page migration destination".into());
            }
            if mapping.insert(old, new).is_some() || !destinations.insert(new) {
                return Err("duplicate source or destination page in migration".into());
            }
            if !self.owned_pages.contains(&old) || self.owned_pages.contains(&new) {
                return Err("page migration violates cache ownership".into());
            }
        }
        let node = self.nodes.get_mut(&id).unwrap();
        let mut matched_positions = Vec::with_capacity(swaps.len());
        for (pos, page) in node.tail_pages.iter().enumerate() {
            if let Some(&new) = mapping.get(page) {
                matched_positions.push((pos, *page, new));
            }
        }
        if matched_positions.len() != swaps.len() {
            return Ok(false);
        }
        for (pos, old, new) in matched_positions {
            self.owned_pages.remove(&old);
            self.owned_pages.insert(new);
            node.tail_pages[pos] = new;
        }
        Ok(true)
    }

    fn retire_leaf(&mut self, id: CheckpointId) -> RetiredResources {
        self.retire_leaf_with_only_child(id, None, None)
    }

    fn retire_leaf_with_only_child(
        &mut self,
        id: CheckpointId,
        known_only_child: Option<Option<CheckpointId>>,
        freeable_snapshot_pages: Option<usize>,
    ) -> RetiredResources {
        self.retire_leaf_inner(id, known_only_child, freeable_snapshot_pages, true)
    }

    fn retire_leaf_inner(
        &mut self,
        id: CheckpointId,
        known_only_child: Option<Option<CheckpointId>>,
        freeable_snapshot_pages: Option<usize>,
        advance_inflation: bool,
    ) -> RetiredResources {
        let leaf_priority = if advance_inflation {
            self.nodes
                .get(&id)
                .filter(|node| node.ready)
                .map(|node| self.gdsf_priority(node, false, freeable_snapshot_pages))
                .unwrap_or(0)
        } else {
            0
        };
        let node = self.nodes.remove(&id).unwrap();
        self.nodes_by_depth
            .remove(&(node.prefix.consumed_tokens, id));
        self.remove_compacted_index(id, &node.compacted_ancestors);
        self.uncount(&node);
        if advance_inflation && node.ready && leaf_priority > 0 {
            self.inflation_l = self.inflation_l.max(leaf_priority);
        }
        self.prefixes.remove(&node.prefix);
        if let Some(parent) = node.parent {
            let new_count = {
                let parent_node = self.nodes.get_mut(&parent).unwrap();
                parent_node.child_count -= 1;
                parent_node.child_count
            };
            let only_child = if let Some(known) = known_only_child {
                known
            } else if new_count == 1 {
                self.nodes
                    .values()
                    .find(|child| child.parent == Some(parent))
                    .map(|child| child.id)
            } else {
                None
            };
            self.nodes.get_mut(&parent).unwrap().only_child = only_child;
        }
        let retired = RetiredResources {
            checkpoint: id,
            key: node.prefix,
            heir: None,
            pages: node.tail_pages,
            snapshot: node.snapshot,
            retire_after: node.last_use.max(node.ready_after),
        };
        self.retirement.push(retired.clone());
        retired
    }

    fn compact_ancestor(&mut self, id: CheckpointId) -> RetiredResources {
        self.compact_ancestor_with_freeable_snapshot_pages(id, None)
    }

    fn compact_ancestor_with_freeable_snapshot_pages(
        &mut self,
        id: CheckpointId,
        freeable_snapshot_pages: Option<usize>,
    ) -> RetiredResources {
        let (compaction_priority, node_eff_prefill_ns, child_eff_prefill_ns) = {
            let node = &self.nodes[&id];
            let role_preserving = self.is_role_preserving(node);
            let prio = if node.ready {
                self.gdsf_priority(node, role_preserving, freeable_snapshot_pages)
            } else {
                0
            };
            let heir = node
                .only_child
                .expect("single-child ancestor must track its heir");
            (
                prio,
                self.effective_prefill_ns(node),
                self.effective_prefill_ns(&self.nodes[&heir]),
            )
        };
        let node = self.nodes.remove(&id).unwrap();
        self.nodes_by_depth
            .remove(&(node.prefix.consumed_tokens, id));
        self.remove_compacted_index(id, &node.compacted_ancestors);
        let moved_pages = node.tail_pages.len();
        let moved_prefill_ns = node.prefill_ns;
        let moved_unoffloaded_pages = moved_pages > 0 && node.host_restore_ns.is_none();
        // The ancestor leaves the counts, while its pages stay cached in its heir.
        // `uncount` intentionally leaves `pinned_tail_pages` unchanged because
        // `node.pins == child.pins`, so pinned pages transfer 1:1 into `child`.
        self.uncount(&node);
        self.tail_pages += moved_pages;
        let heir = node
            .only_child
            .expect("single-child ancestor must track its heir");
        let promoted = CompactedAncestor {
            key: node.prefix,
            bucket: node.bucket,
        };
        let remaining = MAX_COMPACTED_ANCESTORS_PER_CHECKPOINT
            .saturating_sub(self.nodes[&heir].compacted_ancestors.len());
        let child_ready = {
            let child = self.nodes.get_mut(&heir).unwrap();
            debug_assert_eq!(child.parent, Some(id));
            debug_assert_eq!(node.direct_pins, 0);
            debug_assert_eq!(node.child_count, 1);
            debug_assert_eq!(node.pins, child.pins);
            let mut pages = node.tail_pages;
            pages.append(&mut child.tail_pages);
            child.tail_pages = pages;
            if remaining > 0 {
                debug_assert!(
                    child
                        .compacted_ancestors
                        .last()
                        .is_none_or(|anc| anc.key.consumed_tokens > node.prefix.consumed_tokens)
                );
                child.compacted_ancestors.extend(
                    std::iter::once(promoted)
                        .chain(node.compacted_ancestors.iter().copied())
                        .take(remaining),
                );
                debug_assert!(
                    child
                        .compacted_ancestors
                        .windows(2)
                        .all(|w| w[0].key.consumed_tokens > w[1].key.consumed_tokens)
                );
            }
            child.parent = node.parent;
            if child.prefill_ns > 0 || moved_prefill_ns > 0 {
                child.prefill_ns = child_eff_prefill_ns.saturating_add(node_eff_prefill_ns);
            }
            if moved_unoffloaded_pages {
                child.host_restore_ns = None;
            }
            // Transferred pages retain outstanding reads from the removed ancestor.
            child.last_use = child.last_use.max(node.last_use).max(node.ready_after);
            child.ready
        };
        if remaining > 0 {
            self.insert_compacted_index(heir, std::slice::from_ref(&promoted));
            let carried = (remaining - 1).min(node.compacted_ancestors.len());
            self.insert_compacted_index(heir, &node.compacted_ancestors[..carried]);
        }
        if let Some(parent) = node.parent {
            let parent_node = self.nodes.get_mut(&parent).unwrap();
            if parent_node.only_child == Some(id) {
                parent_node.only_child = Some(heir);
            }
        }
        if child_ready {
            self.ready_tail_pages += moved_pages;
        }
        if node.ready && compaction_priority > 0 {
            self.inflation_l = self.inflation_l.max(compaction_priority);
        }
        self.prefixes.remove(&node.prefix);
        let retired = RetiredResources {
            checkpoint: id,
            key: node.prefix,
            heir: Some(heir),
            pages: Vec::new(),
            snapshot: node.snapshot,
            retire_after: node.last_use.max(node.ready_after),
        };
        self.retirement.push(retired.clone());
        retired
    }

    pub fn cancel_publication(&mut self, id: CheckpointId) -> Result<RetiredResources> {
        let node = self.checkpoint(id)?;
        if node.ready || node.pins != 0 || node.child_count != 0 {
            return Err(
                "only an unpublished, unreferenced leaf publication can be cancelled".into(),
            );
        }
        Ok(self.retire_leaf(id))
    }

    fn is_eviction_candidate(node: &Checkpoint) -> bool {
        node.ready
            && ((node.pins == 0 && node.child_count == 0)
                || (node.direct_pins == 0 && node.child_count == 1))
    }

    fn eviction_candidates(&self) -> impl Iterator<Item = &Checkpoint> {
        self.nodes
            .values()
            .filter(|node| Self::is_eviction_candidate(node))
    }

    fn age_discounted_protected_cost_ns(&self, node: &Checkpoint, rank: RetentionRank) -> u64 {
        let miss = self.miss_cost_ns(node, false);
        if miss == 0 {
            return 0;
        }
        let age = rank.use_epoch.saturating_sub(node.accessed);
        miss / age.saturating_add(1)
    }

    fn is_role_preserving(&self, node: &Checkpoint) -> bool {
        !node.preserve_boundary
            && node.child_count != 0
            && (node.role == RetentionRole::Endpoint
                || node
                    .only_child
                    .and_then(|child_id| self.nodes.get(&child_id))
                    .is_some_and(|child| child.role >= node.role))
    }

    fn eligible_eviction_candidates(
        &self,
        below: Option<RetentionRank>,
        immediate: bool,
        protected_cost_budget_ns: Option<u64>,
        track_role_preserving: bool,
    ) -> impl Iterator<Item = (&Checkpoint, u64, bool)> {
        self.eviction_candidates()
            .filter(move |node| {
                below.is_none_or(|rank| {
                    (node.retention_rank(), node.id.value()) < (rank, self.next_id)
                })
            })
            .filter(move |node| !immediate || node.last_use.max(node.ready_after) <= self.completed)
            .filter_map(move |node| {
                let role_preserving = track_role_preserving && self.is_role_preserving(node);
                let cost = match (below, protected_cost_budget_ns) {
                    (Some(rank), Some(budget_ns)) => {
                        let cost_ns = if role_preserving
                            || (node.child_count == 0
                                && node.role == RetentionRole::Endpoint
                                && node.parent.is_some())
                        {
                            0
                        } else {
                            self.age_discounted_protected_cost_ns(node, rank)
                        };
                        if cost_ns > budget_ns {
                            return None;
                        }
                        cost_ns
                    }
                    _ => 0,
                };
                Some((node, cost, role_preserving))
            })
    }

    pub(crate) fn evictable_snapshots(
        &self,
        below: Option<RetentionRank>,
        immediate: bool,
        protected_token_budget: Option<u64>,
    ) -> impl Iterator<Item = SnapshotId> {
        let track_role_preserving = below.is_some() && protected_token_budget.is_some();
        self.eligible_eviction_candidates(
            below,
            immediate,
            protected_token_budget,
            track_role_preserving,
        )
        .map(|(node, _, _)| node.snapshot)
    }

    fn select_eviction_candidate<K: Ord>(
        &self,
        below: Option<RetentionRank>,
        immediate: bool,
        protected_token_budget: Option<u64>,
        mut priority: impl FnMut(&Checkpoint, bool, bool) -> K,
    ) -> Option<(CheckpointId, u64)> {
        self.eligible_eviction_candidates(below, immediate, protected_token_budget, true)
            .min_by_key(|(node, cost, role_preserving)| {
                let spends_protected_budget = protected_token_budget.is_some() && *cost > 0;
                (
                    priority(node, *role_preserving, spends_protected_budget),
                    node.retention_rank(),
                    node.id,
                )
            })
            .map(|(node, cost, _)| (node.id, cost))
    }

    pub(crate) fn eviction_candidate_with_priority<K: Ord>(
        &self,
        below: Option<RetentionRank>,
        immediate: bool,
        protected_token_budget: Option<u64>,
        priority: impl FnMut(&Checkpoint, bool, bool) -> K,
    ) -> Option<(CheckpointId, u64)> {
        self.select_eviction_candidate(below, immediate, protected_token_budget, priority)
    }

    pub(crate) fn eviction_candidate_within_budget(
        &self,
        below: Option<RetentionRank>,
        immediate: bool,
        protected_token_budget: Option<u64>,
    ) -> Option<(CheckpointId, u64)> {
        self.select_eviction_candidate(
            below,
            immediate,
            protected_token_budget,
            |node, role_preserving, spends_protected_budget| {
                (
                    spends_protected_budget,
                    self.gdsf_priority(node, role_preserving, None),
                )
            },
        )
    }

    pub(crate) fn eviction_candidate(
        &self,
        below: Option<RetentionRank>,
        immediate: bool,
    ) -> Option<CheckpointId> {
        self.eviction_candidate_within_budget(below, immediate, None)
            .map(|(id, _)| id)
    }

    pub(crate) fn evict_checkpoint(&mut self, id: CheckpointId) -> Result<RetiredResources> {
        self.evict_checkpoint_with_freeable_snapshot_pages(id, None)
    }

    pub(crate) fn evict_checkpoint_with_freeable_snapshot_pages(
        &mut self,
        id: CheckpointId,
        freeable_snapshot_pages: Option<usize>,
    ) -> Result<RetiredResources> {
        let Some(node) = self.nodes.get(&id) else {
            return Err("checkpoint is pinned or required by cache branches".into());
        };
        if !Self::is_eviction_candidate(node) {
            return Err("checkpoint is pinned or required by cache branches".into());
        }
        let is_leaf = node.child_count == 0;
        Ok(if is_leaf {
            self.retire_leaf_with_only_child(id, None, freeable_snapshot_pages)
        } else {
            self.compact_ancestor_with_freeable_snapshot_pages(id, freeable_snapshot_pages)
        })
    }

    /// Retire removable checkpoints ordered by GDSF priority (cost-zero
    /// role-preserving compactions first when only snapshots are needed, and
    /// page-releasing victims first when KV pages are required). Only
    /// advance_completed permits reuse of the returned storage.
    pub fn evict(&mut self, target: EvictionTarget) -> EvictionReport {
        self.evict_within_page_limit(target, self.page_capacity)
    }

    /// Like [`Self::evict`], but treats only tail pages below `writable_page_limit` as
    /// releasable under page pressure so shared read-only host-VMM checkpoints are not
    /// evicted ahead of checkpoints that release writable device VRAM.
    ///
    /// Snapshot-aliased page-pressure paths route through `evict_for_pressure_cached`, which
    /// additionally clamps `snapshot_pages` alias spans to `< writable_page_limit`.
    pub(crate) fn evict_within_page_limit(
        &mut self,
        target: EvictionTarget,
        writable_page_limit: u32,
    ) -> EvictionReport {
        let mut report = EvictionReport::default();
        let mut writable_pages_scheduled = 0usize;
        while writable_pages_scheduled < target.pages
            || report.snapshots_scheduled < target.snapshots
        {
            let need_pages = writable_pages_scheduled < target.pages;
            let id = if need_pages {
                self.eviction_candidate_with_priority(
                    None,
                    false,
                    None,
                    |node, role_preserving, spends_protected_budget| {
                        let can_free_page = (node.child_count == 0
                            && node.tail_pages.iter().any(|p| p.0 < writable_page_limit))
                            || node.snapshot_backing_pages > 0;
                        (
                            !can_free_page,
                            spends_protected_budget,
                            self.gdsf_priority(node, role_preserving, None),
                        )
                    },
                )
                .map(|(id, _)| id)
            } else {
                self.eviction_candidate(None, false)
            };
            let Some(id) = id else {
                break;
            };
            let retired = self.evict_checkpoint(id).unwrap();
            writable_pages_scheduled += retired
                .pages
                .iter()
                .filter(|p| p.0 < writable_page_limit)
                .count();
            report.pages_scheduled += retired.pages.len();
            report.snapshots_scheduled += 1;
            report.retired.push(retired);
            if target.pages != 0 && report.snapshots_scheduled >= target.snapshots {
                break;
            }
        }
        report
    }

    /// Retire every removable ready checkpoint (unpinned leaves and compactable ancestors)
    /// in O(N) bottom-up worklist order without disturbing pinned entries or bypassing GPU
    /// read retirement fences.
    pub fn evict_all_unpinned(&mut self) -> EvictionReport {
        let mut report = EvictionReport::default();
        if self.nodes.is_empty() {
            return report;
        }
        let mut children: HashMap<CheckpointId, Vec<CheckpointId>> = HashMap::new();
        let mut worklist: Vec<CheckpointId> = Vec::new();
        for node in self.nodes.values() {
            if let Some(parent) = node.parent {
                children.entry(parent).or_default().push(node.id);
            }
            if node.ready
                && ((node.pins == 0 && node.child_count == 0)
                    || (node.direct_pins == 0 && node.child_count == 1))
            {
                worklist.push(node.id);
            }
        }
        while let Some(id) = worklist.pop() {
            let Some((ready, pins, direct_pins, child_count, parent)) = self.nodes.get(&id).map(
                |node| {
                    (
                        node.ready,
                        node.pins,
                        node.direct_pins,
                        node.child_count,
                        node.parent,
                    )
                },
            ) else {
                continue;
            };
            if !ready {
                continue;
            }
            let retired = if pins == 0 && child_count == 0 {
                let only_child = if let Some(parent_id) = parent {
                    let list = children.entry(parent_id).or_default();
                    if let Some(pos) = list.iter().position(|&c| c == id) {
                        list.swap_remove(pos);
                    }
                    Some(if list.len() == 1 { Some(list[0]) } else { None })
                } else {
                    None
                };
                children.remove(&id);
                let retired = self.retire_leaf_with_only_child(id, only_child, None);
                if let Some(parent_id) = parent {
                    worklist.push(parent_id);
                }
                retired
            } else if direct_pins == 0 && child_count == 1 {
                let retired = self.compact_ancestor(id);
                let heir = retired.heir.expect("compact_ancestor must report heir");
                children.remove(&id);
                if let Some(parent_id) = parent {
                    let list = children.entry(parent_id).or_default();
                    if let Some(slot) = list.iter_mut().find(|c| **c == id) {
                        *slot = heir;
                    }
                    worklist.push(parent_id);
                }
                worklist.push(heir);
                retired
            } else {
                continue;
            };
            report.pages_scheduled += retired.pages.len();
            report.snapshots_scheduled += 1;
            report.retired.push(retired);
        }
        report
    }

    /// Retire every unpinned, ready leaf checkpoint (bottom-up) matching any
    /// history in `histories` strictly deeper than `retain_up_to_tokens`.
    /// Checkpoints at or below `retain_up_to_tokens`, pinned checkpoints (and
    /// their ancestors), and sibling branches (including siblings sharing a
    /// common intermediate prefix above `retain_up_to_tokens`) remain
    /// untouched, GPU read retirement fences stay enforced, and GDSF
    /// `inflation_l` is not advanced.
    pub fn evict_branch(
        &mut self,
        histories: &[PrefixHistory],
        retain_up_to_tokens: u64,
    ) -> Result<EvictionReport> {
        for history in histories {
            self.history_matches(history)?;
        }
        let mut report = EvictionReport::default();
        if self.nodes.is_empty() || histories.is_empty() {
            return Ok(report);
        }
        let mut in_branch: HashSet<CheckpointId> = HashSet::new();
        for node in self.nodes.values() {
            if node.prefix.consumed_tokens > retain_up_to_tokens
                && histories.iter().any(|history| {
                    node.prefix.consumed_tokens <= history.token_count()
                        && history.bucket_at(node.prefix.consumed_tokens) == Some(node.bucket)
                        && history.key_at(node.prefix.consumed_tokens) == Some(node.prefix)
                })
            {
                in_branch.insert(node.id);
            }
        }
        if in_branch.is_empty() {
            return Ok(report);
        }
        let affected_parents: HashSet<CheckpointId> = in_branch
            .iter()
            .filter_map(|id| self.nodes.get(id).and_then(|node| node.parent))
            .collect();
        let mut children: HashMap<CheckpointId, Vec<CheckpointId>> =
            HashMap::with_capacity(affected_parents.len());
        if !affected_parents.is_empty() {
            for node in self.nodes.values() {
                if let Some(parent) = node.parent
                    && affected_parents.contains(&parent)
                {
                    children.entry(parent).or_default().push(node.id);
                }
            }
        }
        let mut worklist: Vec<CheckpointId> = in_branch
            .iter()
            .copied()
            .filter(|id| {
                self.nodes
                    .get(id)
                    .is_some_and(|node| node.ready && node.pins == 0 && node.child_count == 0)
            })
            .collect();
        while let Some(id) = worklist.pop() {
            let Some((ready, pins, child_count, parent)) = self
                .nodes
                .get(&id)
                .map(|node| (node.ready, node.pins, node.child_count, node.parent))
            else {
                continue;
            };
            if !ready || pins != 0 || child_count != 0 || !in_branch.contains(&id) {
                continue;
            }
            let only_child = if let Some(parent_id) = parent {
                let list = children.entry(parent_id).or_default();
                if let Some(pos) = list.iter().position(|&c| c == id) {
                    list.swap_remove(pos);
                }
                Some(if list.len() == 1 { Some(list[0]) } else { None })
            } else {
                None
            };
            children.remove(&id);
            let retired = self.retire_leaf_inner(id, only_child, None, false);
            if let Some(parent_id) = parent
                && in_branch.contains(&parent_id)
            {
                worklist.push(parent_id);
            }
            report.pages_scheduled += retired.pages.len();
            report.snapshots_scheduled += 1;
            report.retired.push(retired);
        }
        Ok(report)
    }

    /// What `evict` could retire if `pin(id)` had happened: both of its rules
    /// run to a fixpoint on the pin-adjusted counts, read-only. A node's
    /// unready children count as live; compaction reclaims a node's snapshot and
    /// moves its pages to the surviving child, which keeps them.
    pub fn reclaimable_if_pinned(&self, id: CheckpointId) -> Result<Reclaimable> {
        Ok(self.reclaimable(&self.chain(id)?))
    }

    /// What `evict` could retire with every checkpoint in `chain` additionally pinned.
    pub(crate) fn reclaimable(&self, chain: &[CheckpointId]) -> Reclaimable {
        let mut out = Reclaimable::default();
        let _ = self.walk_chain_reclaimable(chain, |step| {
            match step {
                ReclaimStep::Snapshot(id) => out.snapshots.push(id),
                ReclaimStep::Pages(pages) => out.pages.extend_from_slice(pages),
            }
            ControlFlow::Continue(())
        });
        out
    }

    /// Reports to `visit` each snapshot id and page run that `evict` could retire, with
    /// `pinned`'s chain additionally pinned when given, until `visit` breaks. Fails only for
    /// an unknown `pinned` checkpoint.
    pub(crate) fn walk_reclaimable<'a>(
        &'a self,
        pinned: Option<CheckpointId>,
        visit: impl FnMut(ReclaimStep<'a>) -> ControlFlow<()>,
    ) -> Result<ControlFlow<()>> {
        let chain = match pinned {
            Some(id) => self.chain(id)?,
            None => Vec::new(),
        };
        Ok(self.walk_chain_reclaimable(&chain, visit))
    }

    /// Runs both eviction rules to a fixpoint on the counts adjusted for `chain` being pinned,
    /// read-only, so a walk that `visit` stops early costs only the checkpoints it visited.
    ///
    /// Every parent has strictly fewer consumed tokens than its children, so visiting
    /// checkpoints in descending `(consumed_tokens, id)` order decides each one after its
    /// whole subtree, on final live child counts, and decides it once — even after
    /// `split_compacted_ancestor` assigns a fresh id above its child's id. A checkpoint
    /// the walk compacts therefore keeps a surviving child: its pages move into a subtree
    /// the fixpoint retains, and only its snapshot is reclaimed. The only overlay is the
    /// live child count of parents that lost a child.
    fn walk_chain_reclaimable<'a>(
        &'a self,
        chain: &[CheckpointId],
        mut visit: impl FnMut(ReclaimStep<'a>) -> ControlFlow<()>,
    ) -> ControlFlow<()> {
        // `chain` runs leaf to root, so its consumed token counts descend like the walk.
        debug_assert!(chain.windows(2).all(|pair| {
            self.nodes[&pair[0]].prefix.consumed_tokens
                > self.nodes[&pair[1]].prefix.consumed_tokens
        }));
        let mut chain_cursor = chain
            .iter()
            .map(|&id| (self.nodes[&id].prefix.consumed_tokens, id))
            .peekable();
        let direct =
            |node: &Checkpoint| node.direct_pins + u64::from(chain.first() == Some(&node.id));
        let mut live: HashMap<CheckpointId, usize> = HashMap::new();
        for &(_, id) in self.nodes_by_depth.iter().rev() {
            let node = &self.nodes[&id];
            if !node.ready {
                continue;
            }
            let node_key = (node.prefix.consumed_tokens, node.id);
            while chain_cursor.next_if(|&key| key > node_key).is_some() {}
            let in_chain = chain_cursor.next_if(|&(_, cid)| cid == node.id).is_some();
            let pinned = node.pins + u64::from(in_chain);
            let children = live.get(&node.id).copied().unwrap_or(node.child_count);
            if pinned == 0 && children == 0 {
                visit(ReclaimStep::Snapshot(node.snapshot))?;
                visit(ReclaimStep::Pages(&node.tail_pages))?;
                if let Some(up) = node.parent {
                    debug_assert!(
                        self.nodes[&up].prefix.consumed_tokens < node.prefix.consumed_tokens
                    );
                    *live.entry(up).or_insert(self.nodes[&up].child_count) -= 1;
                }
            } else if direct(node) == 0 && children == 1 {
                visit(ReclaimStep::Snapshot(node.snapshot))?;
            }
        }
        ControlFlow::Continue(())
    }

    pub(crate) fn pending_retirement(&self) -> &[RetiredResources] {
        &self.retirement
    }

    /// Publish completed snapshots and release retired IDs on an ordered fence.
    /// The caller must cover model work and asynchronous copies with this fence.
    pub fn advance_completed(&mut self, completed: Fence) -> Result<CompletionUpdate> {
        if completed < self.completed {
            return Err("completed GPU fence must not move backwards".into());
        }
        self.completed = completed;
        let mut update = CompletionUpdate::default();
        if self.unready_checkpoints > 0 {
            for node in self.nodes.values_mut() {
                if !node.ready && node.ready_after <= completed {
                    node.ready = true;
                    self.ready_tail_pages += node.tail_pages.len();
                    update.published.push(node.id);
                }
            }
            self.unready_checkpoints -= update.published.len();
            self.ready_checkpoints += update.published.len();
        }
        self.retirement.retain(|record| {
            if record.retire_after > completed {
                return true;
            }
            for page in &record.pages {
                self.owned_pages.remove(page);
            }
            self.owned_snapshots.remove(&record.snapshot);
            update.reusable.pages.extend_from_slice(&record.pages);
            update.reusable.snapshots.push(record.snapshot);
            false
        });
        Ok(update)
    }

    /// True when the cache holds zero published, pending, owned, or retiring resources.
    pub fn is_empty(&self) -> bool {
        self.ready_checkpoints == 0
            && self.unready_checkpoints == 0
            && self.owned_pages.is_empty()
            && self.owned_snapshots.is_empty()
            && self.retirement.is_empty()
    }

    pub fn stats(&self) -> CacheStats {
        // Tests check the kept counts against a full scan on every read.
        #[cfg(test)]
        assert_eq!(
            (
                self.ready_checkpoints,
                self.unready_checkpoints,
                self.tail_pages,
                self.ready_tail_pages,
                self.pinned_tail_pages,
                self.direct_pinned_checkpoints,
            ),
            (
                self.nodes.values().filter(|node| node.ready).count(),
                self.nodes.values().filter(|node| !node.ready).count(),
                self.nodes.values().map(|node| node.tail_pages.len()).sum::<usize>(),
                self.nodes
                    .values()
                    .filter(|node| node.ready)
                    .map(|node| node.tail_pages.len())
                    .sum::<usize>(),
                self.nodes
                    .values()
                    .filter(|node| node.pins != 0)
                    .map(|node| node.tail_pages.len())
                    .sum::<usize>(),
                self.nodes.values().filter(|node| node.direct_pins != 0).count(),
            ),
            "cache counts drifted from the checkpoints they count"
        );
        #[cfg(test)]
        for node in self.nodes.values() {
            let expected = (node.child_count == 1).then(|| {
                self.nodes
                    .values()
                    .find(|child| child.parent == Some(node.id))
                    .map(|child| child.id)
                    .expect("single-child checkpoint missing its child")
            });
            assert_eq!(
                node.only_child, expected,
                "only_child drifted for checkpoint {:?}",
                node.id
            );
        }
        #[cfg(test)]
        {
            let expected_depth: BTreeSet<(u64, CheckpointId)> = self
                .nodes
                .values()
                .map(|node| (node.prefix.consumed_tokens, node.id))
                .collect();
            assert_eq!(
                self.nodes_by_depth, expected_depth,
                "nodes_by_depth drifted from cache nodes"
            );
            let mut expected_compacted: HashMap<[u8; 16], HashSet<(PrefixKey, CheckpointId)>> =
                HashMap::new();
            for node in self.nodes.values() {
                for &anc in &node.compacted_ancestors {
                    expected_compacted
                        .entry(anc.bucket)
                        .or_default()
                        .insert((anc.key, node.id));
                }
            }
            assert_eq!(
                self.compacted_by_bucket, expected_compacted,
                "compacted_by_bucket drifted from checkpoint compacted_ancestors"
            );
        }
        debug_assert!(self.pinned_tail_pages <= self.tail_pages);
        CacheStats {
            published_checkpoints: self.ready_checkpoints,
            pending_checkpoints: self.unready_checkpoints,
            cached_pages: self.tail_pages,
            pinned_cached_pages: self.pinned_tail_pages,
            idle_cached_pages: self.tail_pages.saturating_sub(self.pinned_tail_pages),
            retired_pages: self
                .retirement
                .iter()
                .map(|record| record.pages.len())
                .sum(),
            retired_snapshots: self.retirement.len(),
            owned_pages: self.owned_pages.len(),
            owned_snapshots: self.owned_snapshots.len(),
        }
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod lifecycle_tests;
