/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Immutable terminal prefix metadata with explicit GPU readiness and retirement.

mod hash;

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::Result;
pub use flare_selene::{CheckpointId, PageId};
pub use hash::{ConditioningEvent, PrefixHistory, PrefixKey, HASH_BLOCK_TOKENS};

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

#[derive(Clone, Debug)]
pub struct Checkpoint {
    id: CheckpointId,
    parent: Option<CheckpointId>,
    prefix: PrefixKey,
    bucket: [u8; 16],
    tail_pages: Vec<PageId>,
    snapshot: SnapshotId,
    ready_after: Fence,
    ready: bool,
    last_use: Fence,
    child_count: usize,
    direct_pins: u64,
    pins: u64,
    /// Direct pins held by active requests, a subset of `direct_pins`.
    direct_request_pins: u64,
    /// Request pins held on this checkpoint or a descendant, a subset of `pins`.
    request_pins: u64,
    accessed: u64,
    role: RetentionRole,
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
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Lookup {
    pub checkpoint: Option<CheckpointId>,
    pub consumed_tokens: u64,
    pub pages: Vec<PageId>,
    pub snapshot: Option<SnapshotId>,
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
    /// Distinct tail pages of checkpoints pinned by active requests.
    pub request_pinned_pages: usize,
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
    prefixes: HashMap<PrefixKey, CheckpointId>,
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
    /// Tail pages of checkpoints with `request_pins > 0`, kept as pins change so
    /// `stats` does not scan `nodes`.
    request_pinned_pages: usize,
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
            prefixes: HashMap::new(),
            owned_pages: HashSet::new(),
            owned_snapshots: HashSet::new(),
            retirement: Vec::new(),
            completed: Fence(0),
            next_id: 1,
            clock: 0,
            ready_checkpoints: 0,
            unready_checkpoints: 0,
            tail_pages: 0,
            request_pinned_pages: 0,
        })
    }

    /// Add a checkpoint entering `nodes` to the counts `stats` reports.
    fn count(&mut self, node: &Checkpoint) {
        if node.ready {
            self.ready_checkpoints += 1;
        } else {
            self.unready_checkpoints += 1;
        }
        self.tail_pages += node.tail_pages.len();
    }

    /// Remove a checkpoint leaving `nodes` from the counts `stats` reports.
    fn uncount(&mut self, node: &Checkpoint) {
        if node.ready {
            self.ready_checkpoints -= 1;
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

    #[cfg(feature = "server")]
    pub(crate) fn has_pins(&self) -> bool {
        self.nodes.values().any(|node| node.direct_pins != 0)
    }

    pub(crate) fn single_child(&self, id: CheckpointId) -> Option<CheckpointId> {
        if self.nodes.get(&id)?.child_count != 1 {
            return None;
        }
        self.nodes
            .values()
            .find(|node| node.parent == Some(id))
            .map(|node| node.id)
    }

    /// The GPU-ready checkpoint published under `prefix`, if any.
    pub fn ready_by_prefix(&self, prefix: &PrefixKey) -> Option<CheckpointId> {
        let id = *self.prefixes.get(prefix)?;
        self.nodes[&id].ready.then_some(id)
    }

    /// Checkpoints from the root to `id`, each with its parent.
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

    /// Refresh this snapshot's demand; sharing ancestor pages does not reuse their snapshots.
    pub fn touch(&mut self, id: CheckpointId, use_epoch: u64) -> Result<()> {
        self.checkpoint(id)?;
        let node = self.nodes.get_mut(&id).unwrap();
        node.accessed = node.accessed.max(use_epoch);
        Ok(())
    }

    pub fn promote(&mut self, id: CheckpointId, role: RetentionRole, use_epoch: u64) -> Result<()> {
        self.touch(id, use_epoch)?;
        let node = self.nodes.get_mut(&id).unwrap();
        node.role = node.role.max(role);
        Ok(())
    }

    pub fn publish_with_retention(
        &mut self,
        history: &PrefixHistory,
        proposal: &Publication,
        role: RetentionRole,
        use_epoch: u64,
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
            existing.accessed = existing.accessed.max(use_epoch);
            existing.role = existing.role.max(role);
            let ready = existing.ready;
            self.touch(id, use_epoch)?;
            for ancestor in parent_chain {
                let node = self.nodes.get_mut(&ancestor).unwrap();
                node.last_use = node.last_use.max(proposal.ready_after);
            }
            return Ok(PublishResult::Existing { id, ready });
        }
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
            snapshot: proposal.snapshot.id,
            ready_after: proposal.ready_after,
            ready,
            last_use: proposal.ready_after,
            child_count: 0,
            direct_pins: 0,
            pins: 0,
            direct_request_pins: 0,
            request_pins: 0,
            accessed: use_epoch,
            role,
        };
        self.next_id = next_id;
        self.owned_pages.extend(candidate_pages);
        self.owned_snapshots.insert(proposal.snapshot.id);
        if let Some(parent) = proposal.parent {
            self.nodes.get_mut(&parent).unwrap().child_count += 1;
        }
        for ancestor in parent_chain {
            let node = self.nodes.get_mut(&ancestor).unwrap();
            node.last_use = node.last_use.max(proposal.ready_after);
        }
        self.prefixes.insert(prefix, id);
        self.count(&node);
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
            None => Ok(Lookup {
                checkpoint: None,
                consumed_tokens: 0,
                pages: Vec::new(),
                snapshot: None,
            }),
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

    pub fn page_chain(&self, id: CheckpointId) -> Result<Vec<PageId>> {
        let mut pages = Vec::new();
        for ancestor in self.chain(id)?.into_iter().rev() {
            pages.extend_from_slice(&self.nodes[&ancestor].tail_pages);
        }
        Ok(pages)
    }

    fn pin_with(&mut self, id: CheckpointId, request: bool) -> Result<()> {
        if !self.checkpoint(id)?.ready {
            return Err("cannot pin a checkpoint before GPU readiness".into());
        }
        let chain = self.chain(id)?;
        if self.nodes[&id].direct_pins == u64::MAX
            || chain.iter().any(|id| self.nodes[id].pins == u64::MAX)
        {
            return Err("checkpoint reference count exhausted".into());
        }
        self.nodes.get_mut(&id).unwrap().direct_pins += 1;
        if request {
            self.nodes.get_mut(&id).unwrap().direct_request_pins += 1;
        }
        for ancestor in chain {
            let node = self.nodes.get_mut(&ancestor).unwrap();
            node.pins += 1;
            if request {
                node.request_pins += 1;
                if node.request_pins == 1 {
                    self.request_pinned_pages += node.tail_pages.len();
                }
            }
        }
        Ok(())
    }

    fn unpin_with(&mut self, id: CheckpointId, request: bool) -> Result<()> {
        if request && self.checkpoint(id)?.direct_request_pins == 0 {
            return Err("checkpoint has no request pin to release".into());
        }
        if self.checkpoint(id)?.direct_pins == 0 {
            return Err("checkpoint has no direct pin to release".into());
        }
        let chain = self.chain(id)?;
        self.nodes.get_mut(&id).unwrap().direct_pins -= 1;
        if request {
            self.nodes.get_mut(&id).unwrap().direct_request_pins -= 1;
        }
        for ancestor in chain {
            let node = self.nodes.get_mut(&ancestor).unwrap();
            node.pins -= 1;
            if request {
                debug_assert!(node.request_pins > 0);
                node.request_pins -= 1;
                if node.request_pins == 0 {
                    self.request_pinned_pages -= node.tail_pages.len();
                }
            }
        }
        Ok(())
    }

    pub fn pin(&mut self, id: CheckpointId) -> Result<()> {
        self.pin_with(id, false)
    }

    pub fn unpin(&mut self, id: CheckpointId) -> Result<()> {
        self.unpin_with(id, false)
    }

    /// Pins a checkpoint on behalf of an active request. Request pins also count the
    /// tail pages of the pinned checkpoints, each page once; a request's own private
    /// pages are counted by the scheduler, which holds them.
    pub fn pin_request(&mut self, id: CheckpointId) -> Result<()> {
        self.pin_with(id, true)
    }

    pub fn unpin_request(&mut self, id: CheckpointId) -> Result<()> {
        self.unpin_with(id, true)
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

    fn retire_leaf(&mut self, id: CheckpointId) -> RetiredResources {
        let node = self.nodes.remove(&id).unwrap();
        self.uncount(&node);
        self.prefixes.remove(&node.prefix);
        if let Some(parent) = node.parent {
            self.nodes.get_mut(&parent).unwrap().child_count -= 1;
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
        let node = self.nodes.remove(&id).unwrap();
        // The ancestor leaves the counts, while its pages stay cached in its heir.
        self.uncount(&node);
        self.tail_pages += node.tail_pages.len();
        let child = self
            .nodes
            .values_mut()
            .find(|child| child.parent == Some(id))
            .unwrap();
        debug_assert_eq!(node.direct_pins, 0);
        debug_assert_eq!(node.child_count, 1);
        debug_assert_eq!(node.pins, child.pins);
        // Both nodes are counted or neither is, and the pages move into the counted heir.
        debug_assert_eq!(node.request_pins, child.request_pins);
        let heir = child.id;
        let mut pages = node.tail_pages;
        pages.append(&mut child.tail_pages);
        child.tail_pages = pages;
        child.parent = node.parent;
        // Transferred pages retain outstanding reads from the removed ancestor.
        child.last_use = child.last_use.max(node.last_use).max(node.ready_after);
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

    fn eviction_candidates(&self) -> impl Iterator<Item = &Checkpoint> {
        self.nodes.values().filter(|node| {
            node.ready
                && ((node.pins == 0 && node.child_count == 0)
                    || (node.direct_pins == 0 && node.child_count == 1))
        })
    }

    pub(crate) fn eviction_candidate(
        &self,
        below: Option<RetentionRank>,
        immediate: bool,
    ) -> Option<CheckpointId> {
        self.eviction_candidates()
            .filter(|node| {
                below.is_none_or(|rank| {
                    (node.retention_rank(), node.id.value()) < (rank, self.next_id)
                })
            })
            .filter(|node| !immediate || node.last_use.max(node.ready_after) <= self.completed)
            .min_by_key(|node| (node.retention_rank(), node.id))
            .map(|node| node.id)
    }

    pub(crate) fn evict_checkpoint(&mut self, id: CheckpointId) -> Result<RetiredResources> {
        if !self.eviction_candidates().any(|node| node.id == id) {
            return Err("checkpoint is pinned or required by cache branches".into());
        }
        Ok(if self.nodes[&id].child_count == 0 {
            self.retire_leaf(id)
        } else {
            self.compact_ancestor(id)
        })
    }

    /// Retire removable checkpoints in demand-recency and retention-role order.
    /// Only advance_completed permits reuse of the returned storage.
    pub fn evict(&mut self, target: EvictionTarget) -> EvictionReport {
        let mut report = EvictionReport::default();
        while report.pages_scheduled < target.pages || report.snapshots_scheduled < target.snapshots
        {
            let Some(id) = self.eviction_candidate(None, false) else {
                break;
            };
            let retired = self.evict_checkpoint(id).unwrap();
            report.pages_scheduled += retired.pages.len();
            report.snapshots_scheduled += 1;
            report.retired.push(retired);
            if target.pages != 0 && report.snapshots_scheduled >= target.snapshots {
                break;
            }
        }
        report
    }

    /// Retire every unpinned cached leaf checkpoint whose subtree owns any page in `pages`.
    /// Callers must advance completed fences before reusing the retired storage.
    pub fn evict_overlapping_pages(&mut self, pages: std::ops::Range<u32>) -> EvictionReport {
        let mut report = EvictionReport::default();
        if pages.is_empty() {
            return report;
        }
        let overlaps = |tail: &[PageId]| tail.iter().any(|p| pages.contains(&p.0));
        loop {
            let mut dirty: HashSet<CheckpointId> = self
                .nodes
                .values()
                .filter(|node| overlaps(&node.tail_pages))
                .map(|node| node.id)
                .collect();
            if dirty.is_empty() {
                break;
            }
            loop {
                let mut grew = false;
                for node in self.nodes.values() {
                    if !dirty.contains(&node.id)
                        && node.parent.is_some_and(|parent| dirty.contains(&parent))
                    {
                        dirty.insert(node.id);
                        grew = true;
                    }
                }
                if !grew {
                    break;
                }
            }
            let candidate = self
                .nodes
                .values()
                .filter(|node| {
                    dirty.contains(&node.id)
                        && node.ready
                        && node.pins == 0
                        && node.child_count == 0
                })
                .min_by_key(|node| (node.retention_rank(), node.id))
                .map(|node| node.id);
            let Some(id) = candidate else {
                break;
            };
            let retired = self.retire_leaf(id);
            report.pages_scheduled += retired.pages.len();
            report.snapshots_scheduled += 1;
            report.retired.push(retired);
        }
        report
    }

    /// Pages in `pages` currently owned by live or pending-retirement checkpoints.
    pub fn owned_pages_in_range(&self, pages: std::ops::Range<u32>) -> Vec<PageId> {
        self.owned_pages
            .iter()
            .copied()
            .filter(|page| pages.contains(&page.0))
            .collect()
    }

    /// Sorted unique GPU-ready cached pages inside `pages` that can be safely relocated
    /// via device-to-device copy.
    ///
    /// Skips unready checkpoints, pages pending retirement, and any checkpoint with a
    /// non-request pin (`node.pins > node.request_pins`, e.g. Selene outbound copy-out or
    /// host admission ticket parent, which may read the source GPU pages asynchronously).
    pub fn relocatable_pages_in_range(&self, pages: std::ops::Range<u32>) -> Vec<PageId> {
        if pages.is_empty() {
            return Vec::new();
        }
        let retired: HashSet<PageId> = self
            .retirement
            .iter()
            .flat_map(|record| record.pages.iter().copied())
            .collect();
        let mut out = Vec::new();
        for node in self.nodes.values() {
            if !node.ready || node.pins != node.request_pins {
                continue;
            }
            for &page in &node.tail_pages {
                if pages.contains(&page.0) && !retired.contains(&page) {
                    out.push(page);
                }
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Atomically remap GPU-ready cached page IDs after device-to-device relocation.
    ///
    /// Rejects self-mappings, out-of-capacity or already-owned destinations, duplicate
    /// destinations, pages pending retirement, and pages owned by unready or
    /// non-request-pinned checkpoints without mutating cache state.
    pub fn remap_pages(&mut self, mapping: &HashMap<PageId, PageId>) -> Result<()> {
        if mapping.is_empty() {
            return Ok(());
        }
        let retired: HashSet<PageId> = self
            .retirement
            .iter()
            .flat_map(|record| record.pages.iter().copied())
            .collect();
        let mut seen_dst = HashSet::with_capacity(mapping.len());
        for (&src, &dst) in mapping {
            if src == dst {
                return Err("cannot remap a cached page onto itself".into());
            }
            if dst.0 >= self.page_capacity {
                return Err("remapped destination page exceeds cache page capacity".into());
            }
            if !self.owned_pages.contains(&src) {
                return Err("cannot remap a page not owned by the prefix cache".into());
            }
            if self.owned_pages.contains(&dst) {
                return Err("remapped destination page is already owned by the prefix cache".into());
            }
            if !seen_dst.insert(dst) {
                return Err("remapped destination pages must be unique".into());
            }
            if retired.contains(&src) {
                return Err("cannot remap a cached page pending retirement".into());
            }
        }
        let mut matched = 0usize;
        for node in self.nodes.values() {
            let eligible = node.ready && node.pins == node.request_pins;
            for page in &node.tail_pages {
                if mapping.contains_key(page) {
                    if !eligible {
                        return Err(
                            "cannot remap a page owned by an unready or non-request-pinned checkpoint"
                                .into(),
                        );
                    }
                    matched += 1;
                }
            }
        }
        if matched != mapping.len() {
            return Err("remapped source page was not found in active checkpoints".into());
        }
        for node in self.nodes.values_mut() {
            for page in &mut node.tail_pages {
                if let Some(&dst) = mapping.get(page) {
                    *page = dst;
                }
            }
        }
        for &src in mapping.keys() {
            self.owned_pages.remove(&src);
        }
        for &dst in mapping.values() {
            self.owned_pages.insert(dst);
        }
        Ok(())
    }

    /// What `evict` could retire if `pin(id)` had happened: both of its rules
    /// run to a fixpoint on the pin-adjusted counts, read-only. A node's
    /// unready children count as live; compaction keeps a node's pages (they
    /// move to its child and are reclaimed with it) and reclaims its snapshot.
    pub fn reclaimable_if_pinned(&self, id: CheckpointId) -> Result<Reclaimable> {
        Ok(self.reclaimable(&self.chain(id)?))
    }

    fn reclaimable(&self, chain: &[CheckpointId]) -> Reclaimable {
        let pinned = |node: &Checkpoint| node.pins + u64::from(chain.contains(&node.id));
        let direct =
            |node: &Checkpoint| node.direct_pins + u64::from(chain.first() == Some(&node.id));
        let mut live: HashMap<CheckpointId, usize> = HashMap::new();
        let mut kids: HashMap<CheckpointId, Vec<CheckpointId>> = HashMap::new();
        let mut parent: HashMap<CheckpointId, Option<CheckpointId>> = HashMap::new();
        for node in self.nodes.values() {
            live.insert(node.id, node.child_count);
            parent.insert(node.id, node.parent);
            if let Some(up) = node.parent {
                kids.entry(up).or_default().push(node.id);
            }
        }
        // Nodes whose pages a node now holds because they were compacted into it.
        let mut absorbed: HashMap<CheckpointId, Vec<CheckpointId>> = HashMap::new();
        let mut removed = HashSet::new();
        let mut out = Reclaimable::default();
        let mut work: Vec<_> = self.nodes.keys().copied().collect();
        while let Some(next) = work.pop() {
            if removed.contains(&next) {
                continue;
            }
            let node = &self.nodes[&next];
            if !node.ready {
                continue;
            }
            let children = live[&next];
            if pinned(node) == 0 && children == 0 {
                removed.insert(next);
                out.snapshots.push(node.snapshot);
                out.pages.extend_from_slice(&node.tail_pages);
                for from in absorbed.remove(&next).unwrap_or_default() {
                    out.pages.extend_from_slice(&self.nodes[&from].tail_pages);
                }
                if let Some(up) = parent[&next] {
                    *live.get_mut(&up).unwrap() -= 1;
                    work.push(up);
                }
            } else if direct(node) == 0 && children == 1 {
                let heir = kids[&next]
                    .iter()
                    .copied()
                    .find(|child| !removed.contains(child) && parent[child] == Some(next))
                    .unwrap();
                removed.insert(next);
                out.snapshots.push(node.snapshot);
                let mut moved = absorbed.remove(&next).unwrap_or_default();
                moved.push(next);
                absorbed.entry(heir).or_default().extend(moved);
                let up = parent[&next];
                parent.insert(heir, up);
                if let Some(up) = up {
                    kids.entry(up).or_default().push(heir);
                }
            }
        }
        out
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
        for node in self.nodes.values_mut() {
            if !node.ready && node.ready_after <= completed {
                node.ready = true;
                update.published.push(node.id);
            }
        }
        self.unready_checkpoints -= update.published.len();
        self.ready_checkpoints += update.published.len();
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

    pub fn stats(&self) -> CacheStats {
        // Tests check the kept counts against a full scan on every read.
        #[cfg(test)]
        assert_eq!(
            (
                self.ready_checkpoints,
                self.unready_checkpoints,
                self.tail_pages,
                self.request_pinned_pages
            ),
            (
                self.nodes.values().filter(|node| node.ready).count(),
                self.nodes.values().filter(|node| !node.ready).count(),
                self.nodes.values().map(|node| node.tail_pages.len()).sum::<usize>(),
                self.nodes
                    .values()
                    .filter(|node| node.request_pins > 0)
                    .map(|node| node.tail_pages.len())
                    .sum::<usize>(),
            ),
            "cache counts drifted from the checkpoints they count"
        );
        CacheStats {
            published_checkpoints: self.ready_checkpoints,
            pending_checkpoints: self.unready_checkpoints,
            cached_pages: self.tail_pages,
            request_pinned_pages: self.request_pinned_pages,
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
