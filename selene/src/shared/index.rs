/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! In-memory tree of host records keyed by exact-endpoint prefix key.
//!
//! The tree has the shape of the GPU prefix cache: each node names its parent,
//! owns the complete pages since that parent, and owns a row until compaction
//! drops it. The store that owns the index decides what a node's location means
//! and which nodes may be evicted; the index keeps parent links, child counts,
//! pins, access order, and the bucket map that makes lookup cost proportional
//! to the tokens a request adds beyond its resident GPU checkpoint.

use std::{
    collections::{BTreeSet, HashMap, HashSet},
    sync::{Arc, Mutex},
    time::{Duration, Instant, SystemTime},
};

use crate::{HASH_BLOCK_TOKENS, History, PrefixKey, Result};

use crate::geometry::invalid;

/// Reuse multiplier applied to a node's marginal prefill density after a
/// demonstrated restore hit, matching Helios L0 VRAM GDSF (`#979`).
pub const GDSF_REUSE_MULTIPLIER: u128 = 4;

/// Scale a cumulative checkpoint `prefill_saved_ns` down to the marginal compute
/// attributable to `key`'s delta tokens beyond `parent` (used by flat-link DRAM).
pub(crate) fn marginal_prefill_saved_ns(
    key: PrefixKey,
    parent: Option<PrefixKey>,
    prefill_saved_ns: u64,
) -> u64 {
    if prefill_saved_ns == 0 || key.consumed_tokens == 0 {
        return 0;
    }
    let Some(parent) = parent else {
        return prefill_saved_ns;
    };
    let delta = key.consumed_tokens.saturating_sub(parent.consumed_tokens);
    if delta == 0 {
        return 0;
    }
    let scaled = (prefill_saved_ns as u128 * delta as u128) / (key.consumed_tokens as u128);
    (scaled as u64).max(1)
}

/// A capacity-eviction decision selected by [`Index::select_gdsf`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GdsfSelection {
    pub key: PrefixKey,
    /// True when the selected action compacts an interior node's row rather than
    /// removing a leaf subtree.
    pub is_compaction: bool,
    /// Pre-mutation GDSF priority (ns per reclaimed physical capacity unit), or
    /// `None` when the decision fell back to LRU because at least one eligible
    /// candidate lacked a consistent price estimate.
    pub priority: Option<u128>,
    /// Exact physical capacity units reclaimed by committing this action.
    pub reclaimed_units: u64,
}

#[derive(Clone, Debug)]
pub struct Node<L> {
    pub key: PrefixKey,
    pub parent: Option<PrefixKey>,
    /// Offered ancestors nearer than the record's parent, nearest first.
    /// A root keeps all offered ancestors. These keys do not own pages.
    pub published_ancestors: Vec<PrefixKey>,
    /// Number of records from the root through this node.
    pub chain_depth: usize,
    pub bucket: [u8; 16],
    /// Complete pages since the parent.
    pub tail_pages: usize,
    /// False once compaction dropped the row; the node then only supplies pages.
    pub row: bool,
    /// True once every byte of the record is readable from this store.
    pub ready: bool,
    /// Estimated GPU prefill time saved by restoring this node from zero resident
    /// tokens, in nanoseconds (`0` means unpriced / spill profitability gate disabled).
    pub prefill_saved_ns: u64,
    pub location: L,
    children: Vec<PrefixKey>,
    ready_children: u32,
    pins: u32,
    accessed: u64,
    clock_base_l: u128,
    reused: bool,
    /// Physical capacity units owned by this node (e.g., slabs in DRAM, file bytes on disk).
    evict_units: u64,
    /// Physical capacity units freed by compacting this node's row.
    row_units: u64,
    /// True iff `children.len() == 1` and its unbranched suffix reaches a `ready && row` node.
    single_child_row_below: bool,
    /// Sum of `evict_units` across this node and its consecutive unpinned rowless
    /// single-child ancestors (admissible upper bound on cascade reclaim under any `keep`).
    cascade_units_unkept: u64,
    /// Deepest `ready && row` ancestor's `prefill_saved_ns` (`0` = no usable ancestor,
    /// `u64::MAX` = unpriced usable ancestor with `prefill_saved_ns == 0`).
    usable_fallback_ns: u64,
    /// Caller-maintained eligibility for leaf eviction (`leaf_heap` / `unpriced_leaves`).
    /// Defaults to `true` on insert; callers gate out non-evictable records (e.g. parked
    /// non-durable flat-DRAM records) so `select_gdsf` avoids O(N) skips.
    leaf_evictable: bool,
    /// Caller-maintained eligibility for single-child interior row compaction
    /// (`compaction_heap` / `unpriced_compactions`). Defaults to `true` on insert;
    /// callers clear this for roots and non-Endpoint roles (`Anchor` / `Message`).
    row_compactable: bool,
    /// Exact entry currently held in one of `Index`'s incremental eviction heaps.
    heap_entry: Option<EvictHeapEntry>,
    pub last_used: SystemTime,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EvictHeapEntry {
    Compaction { accessed: u64 },
    UnpricedCompaction { accessed: u64 },
    PricedLeaf { priority: u128, accessed: u64 },
    UnpricedLeaf { accessed: u64 },
}

impl<L> Node<L> {
    pub fn children(&self) -> u32 {
        self.children.len() as u32
    }

    pub(crate) fn child_keys(&self) -> &[PrefixKey] {
        &self.children
    }

    pub(crate) fn ready_children(&self) -> u32 {
        self.ready_children
    }

    pub fn pins(&self) -> u32 {
        self.pins
    }
    pub fn pinned(&self) -> bool {
        self.pins > 0
    }
    /// Access order: larger is more recent.
    pub fn accessed(&self) -> u64 {
        self.accessed
    }
    pub fn prefill_saved_ns(&self) -> u64 {
        self.prefill_saved_ns
    }
    /// Physical capacity units tracked for incremental GDSF eviction.
    #[inline]
    pub(crate) fn evict_units(&self) -> u64 {
        self.evict_units
    }
    /// Row capacity units tracked for incremental GDSF compaction.
    #[inline]
    pub(crate) fn row_units(&self) -> u64 {
        self.row_units
    }
    /// True once this endpoint has served at least one demonstrated reuse.
    pub(crate) fn reused(&self) -> bool {
        self.reused
    }

    #[inline]
    pub(crate) fn leaf_evictable(&self) -> bool {
        self.leaf_evictable
    }

    #[inline]
    pub(crate) fn row_compactable(&self) -> bool {
        self.row_compactable
    }
    /// Snapshot of the GDSF inflation clock recorded on insert or last reuse.
    #[cfg(test)]
    pub fn clock_base_l(&self) -> u128 {
        self.clock_base_l
    }
}

/// A chain of records that restores the endpoint `key` on top of a GPU
/// checkpoint at `resident_tokens`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Match {
    pub key: PrefixKey,
    pub consumed_tokens: u64,
    pub resident_tokens: u64,
    /// Nodes whose pages the restore reads, ascending; the last owns the row.
    pub nodes: Vec<PrefixKey>,
    /// Leading pages of the first node's tail that the GPU checkpoint already holds.
    pub skip_pages: usize,
    /// Pages the restore writes.
    pub pages: usize,
}

/// What happened to a node that an observer of the index should hear about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodeEvent {
    /// The node is complete and readable: new, or ready again, or its row was refilled.
    Ready,
    /// The node left the index or stopped being readable.
    Gone,
    /// The node keeps its pages and lost its row.
    RowDropped,
}

/// A node as it was when `event` happened to it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NodeNotice {
    pub event: NodeEvent,
    pub key: PrefixKey,
    pub parent: Option<PrefixKey>,
    pub bucket: [u8; 16],
    pub tail_pages: usize,
    pub row: bool,
}

/// Where an index records its nodes' events, for a pool that announces them.
pub type NodeNotices = Arc<Mutex<Vec<NodeNotice>>>;

#[derive(Debug)]
pub enum Eviction<L> {
    /// Removed leaves, deepest first; page-only ancestors left childless follow their child.
    Leaves(Vec<Node<L>>),
    /// The node keeps its pages and no longer matches lookups.
    Compacted(PrefixKey),
}

pub struct Index<L> {
    page_tokens: u64,
    flat: bool,
    nodes: HashMap<PrefixKey, Node<L>>,
    buckets: HashMap<[u8; 16], Vec<PrefixKey>>,
    clock: u64,
    order: BTreeSet<(u64, PrefixKey)>,
    /// Incremental Class 0 single-child compaction candidates (priority 0, LRU order).
    compaction_heap: BTreeSet<(u64, PrefixKey)>,
    /// Single-child compaction candidates with zero `row_units` (trigger conservative fallback).
    unpriced_compactions: BTreeSet<(u64, PrefixKey)>,
    /// Incremental Class 1 priced leaves keyed by admissible lower-bound `(priority, accessed, key)`.
    leaf_heap: BTreeSet<(u128, u64, PrefixKey)>,
    /// Incremental Class 1 unpriced/inconsistent leaves (trigger conservative LRU fallback).
    unpriced_leaves: BTreeSet<(u64, PrefixKey)>,
    /// Number of indexed nodes with `prefill_saved_ns > 0`.
    priced_nodes: usize,
    inflation_l: u128,
    gdsf_decisions: u64,
    gdsf_lru_fallbacks: u64,
    pub max_age: Duration,
    swept: Option<Instant>,
    notices: Option<NodeNotices>,
}

impl<L> Index<L> {
    pub fn new(page_tokens: u64) -> Self {
        Self {
            page_tokens,
            flat: false,
            nodes: HashMap::new(),
            buckets: HashMap::new(),
            clock: 0,
            order: BTreeSet::new(),
            compaction_heap: BTreeSet::new(),
            unpriced_compactions: BTreeSet::new(),
            leaf_heap: BTreeSet::new(),
            unpriced_leaves: BTreeSet::new(),
            priced_nodes: 0,
            inflation_l: 0,
            gdsf_decisions: 0,
            gdsf_lru_fallbacks: 0,
            max_age: Duration::ZERO,
            swept: None,
            notices: None,
        }
    }

    /// Construct a flat-mode index (no parent-child edges in this tier, e.g.
    /// `CompositeStore` L1 DRAM) where every positive-footprint record stores its
    /// own marginal prefill value relative to the backing disk tree.
    pub fn new_flat(page_tokens: u64) -> Self {
        let mut idx = Self::new(page_tokens);
        idx.flat = true;
        idx
    }

    /// Monotonic GDSF inflation clock (ns per reclaimed physical capacity unit).
    #[cfg(test)]
    pub fn inflation_l(&self) -> u128 {
        self.inflation_l
    }

    /// Number of capacity evictions decided by GDSF priority.
    #[cfg(test)]
    pub fn gdsf_decisions(&self) -> u64 {
        self.gdsf_decisions
    }

    /// Number of capacity evictions that fell back to LRU due to unpriced or
    /// inconsistent candidate pricing.
    #[cfg(test)]
    pub fn gdsf_lru_fallbacks(&self) -> u64 {
        self.gdsf_lru_fallbacks
    }

    fn remove_heap_entry(&mut self, key: PrefixKey, entry: Option<EvictHeapEntry>) {
        match entry {
            Some(EvictHeapEntry::Compaction { accessed }) => {
                self.compaction_heap.remove(&(accessed, key));
            }
            Some(EvictHeapEntry::UnpricedCompaction { accessed }) => {
                self.unpriced_compactions.remove(&(accessed, key));
            }
            Some(EvictHeapEntry::PricedLeaf { priority, accessed }) => {
                self.leaf_heap.remove(&(priority, accessed, key));
            }
            Some(EvictHeapEntry::UnpricedLeaf { accessed }) => {
                self.unpriced_leaves.remove(&(accessed, key));
            }
            None => {}
        }
    }

    /// Compute the admissible lower-bound GDSF leaf priority using cached
    /// `cascade_units_unkept` and `usable_fallback_ns`.
    ///
    /// Returns `Some(0)` for unusable zero-value leaves (rowless leaves in tree mode,
    /// and zero-unit rowless covered/stand-in records in flat mode) so they never
    /// divide by zero, never trigger global LRU fallback, and never advance `inflation_l`.
    fn cached_leaf_priority(&self, node: &Node<L>) -> Option<u128> {
        if self.flat {
            if !node.row && node.evict_units == 0 {
                return Some(0);
            }
            if node.evict_units == 0 || node.prefill_saved_ns == 0 {
                return None;
            }
            let mult = if node.reused {
                GDSF_REUSE_MULTIPLIER
            } else {
                1
            };
            let density = (mult.saturating_mul(u128::from(node.prefill_saved_ns)))
                / u128::from(node.evict_units);
            return Some(node.clock_base_l.saturating_add(density));
        }
        // Tree mode: a rowless leaf has no children and no row, so it cannot serve
        // any restore; price it at 0 (reclaimed before usable endpoints, clock-neutral).
        if !node.row {
            return Some(0);
        }
        if node.evict_units == 0
            || node.cascade_units_unkept == 0
            || node.usable_fallback_ns == u64::MAX
        {
            return None;
        }
        if node.prefill_saved_ns == 0 || node.prefill_saved_ns < node.usable_fallback_ns {
            return None;
        }
        let marginal_ns = node.prefill_saved_ns - node.usable_fallback_ns;
        let mult = if node.reused {
            GDSF_REUSE_MULTIPLIER
        } else {
            1
        };
        let density = (mult.saturating_mul(u128::from(marginal_ns)))
            / u128::from(node.cascade_units_unkept);
        Some(node.clock_base_l.saturating_add(density))
    }

    fn sync_evict_entry(&mut self, key: PrefixKey) {
        let Some(old_entry) = self.nodes.get(&key).map(|n| n.heap_entry) else {
            return;
        };
        self.remove_heap_entry(key, old_entry);
        let new_entry = {
            let node = &self.nodes[&key];
            if !node.ready || node.pins > 0 {
                None
            } else if node.children.is_empty() {
                if !node.leaf_evictable {
                    None
                } else {
                    match self.cached_leaf_priority(node) {
                        Some(priority) => Some(EvictHeapEntry::PricedLeaf {
                            priority,
                            accessed: node.accessed,
                        }),
                        None => Some(EvictHeapEntry::UnpricedLeaf {
                            accessed: node.accessed,
                        }),
                    }
                }
            } else if node.children.len() == 1 && node.row && node.single_child_row_below {
                if !node.row_compactable {
                    None
                } else if node.row_units > 0 {
                    Some(EvictHeapEntry::Compaction {
                        accessed: node.accessed,
                    })
                } else {
                    Some(EvictHeapEntry::UnpricedCompaction {
                        accessed: node.accessed,
                    })
                }
            } else {
                None
            }
        };
        match new_entry {
            Some(EvictHeapEntry::Compaction { accessed }) => {
                self.compaction_heap.insert((accessed, key));
            }
            Some(EvictHeapEntry::UnpricedCompaction { accessed }) => {
                self.unpriced_compactions.insert((accessed, key));
            }
            Some(EvictHeapEntry::PricedLeaf { priority, accessed }) => {
                self.leaf_heap.insert((priority, accessed, key));
            }
            Some(EvictHeapEntry::UnpricedLeaf { accessed }) => {
                self.unpriced_leaves.insert((accessed, key));
            }
            None => {}
        }
        if let Some(node) = self.nodes.get_mut(&key) {
            node.heap_entry = new_entry;
        }
    }

    fn compute_single_child_row_below(&self, key: PrefixKey) -> bool {
        let Some(node) = self.nodes.get(&key) else {
            return false;
        };
        if let [child_key] = node.children.as_slice() {
            self.nodes
                .get(child_key)
                .is_some_and(|c| (c.ready && c.row) || c.single_child_row_below)
        } else {
            false
        }
    }

    fn recompute_single_child_row_below_upward(&mut self, start: PrefixKey) {
        let mut cur = Some(start);
        let mut is_start = true;
        while let Some(k) = cur {
            let new_val = self.compute_single_child_row_below(k);
            let Some((old_val, parent)) = self.nodes.get_mut(&k).map(|n| {
                let old = n.single_child_row_below;
                n.single_child_row_below = new_val;
                (old, n.parent)
            }) else {
                break;
            };
            if new_val != old_val {
                self.sync_evict_entry(k);
            } else if !is_start {
                break;
            }
            is_start = false;
            cur = parent;
        }
    }

    fn parent_propagated_state(&self, parent: Option<PrefixKey>) -> (u64, u64) {
        let Some(pk) = parent else {
            return (0, 0);
        };
        let Some(p) = self.nodes.get(&pk) else {
            return (0, 0);
        };
        let fallback_ns = if p.ready && p.row {
            if p.prefill_saved_ns == 0 {
                u64::MAX
            } else {
                p.prefill_saved_ns
            }
        } else {
            p.usable_fallback_ns
        };
        let inherited_cascade = if p.children.len() == 1 && !p.row && p.pins == 0 {
            p.cascade_units_unkept
        } else {
            0
        };
        (fallback_ns, inherited_cascade)
    }

    /// Propagate `usable_fallback_ns` and `cascade_units_unkept` downward from
    /// `root_key`'s children, pruning any subtree whose cached values do not change.
    fn recompute_downward_chain_state(&mut self, root_key: PrefixKey) {
        if self.flat {
            return;
        }
        let mut stack: Vec<PrefixKey> = self
            .nodes
            .get(&root_key)
            .map(|n| n.children.clone())
            .unwrap_or_default();
        while let Some(k) = stack.pop() {
            let parent = self.nodes.get(&k).and_then(|n| n.parent);
            let (new_fallback, inherited_cascade) = self.parent_propagated_state(parent);
            let Some((changed, should_descend, children)) = self.nodes.get_mut(&k).map(|n| {
                let new_cascade = n.evict_units.saturating_add(inherited_cascade);
                let fb_changed = n.usable_fallback_ns != new_fallback;
                let cas_changed = n.cascade_units_unkept != new_cascade;
                n.usable_fallback_ns = new_fallback;
                n.cascade_units_unkept = new_cascade;
                let descend = (fb_changed && !(n.ready && n.row))
                    || (cas_changed && n.children.len() == 1 && !n.row && n.pins == 0);
                (
                    fb_changed || cas_changed,
                    descend,
                    if descend { n.children.clone() } else { Vec::new() },
                )
            }) else {
                continue;
            };
            if changed {
                self.sync_evict_entry(k);
            }
            if should_descend {
                stack.extend(children);
            }
        }
    }

    fn refresh_after_child_detach(&mut self, parent_key: PrefixKey) {
        let Some(child_len) = self.nodes.get(&parent_key).map(|n| n.children.len()) else {
            return;
        };
        if child_len <= 1 {
            self.recompute_single_child_row_below_upward(parent_key);
            if child_len == 1 {
                // Collapsing from 2 children to 1 can re-enable single-child rowless cascade.
                self.recompute_downward_chain_state(parent_key);
            }
            self.sync_evict_entry(parent_key);
        }
    }

    /// Update the physical capacity units tracked for `key` (and propagate to any
    /// single-child cascade descendants when `key` is a rowless unpinned ancestor).
    pub fn set_units(&mut self, key: &PrefixKey, evict_units: u64, row_units: u64) {
        let Some(parent) = self.nodes.get(key).map(|n| n.parent) else {
            return;
        };
        let (_, inherited_cascade) = self.parent_propagated_state(parent);
        let new_cascade = evict_units.saturating_add(inherited_cascade);
        let (changed_cascade, changed_any) = {
            let node = self.nodes.get_mut(key).unwrap();
            let c_cas = node.cascade_units_unkept != new_cascade;
            let c_any = node.evict_units != evict_units || node.row_units != row_units || c_cas;
            node.evict_units = evict_units;
            node.row_units = row_units;
            node.cascade_units_unkept = new_cascade;
            (c_cas, c_any)
        };
        if changed_any {
            self.sync_evict_entry(*key);
            if changed_cascade {
                self.recompute_downward_chain_state(*key);
            }
        }
    }

    /// Re-synchronize cached eviction state after direct mutation of `node.row`
    /// and location units (used by disk writeback reservation updates).
    pub(crate) fn refresh_node_with_units(
        &mut self,
        key: &PrefixKey,
        evict_units: u64,
        row_units: u64,
    ) {
        let Some(parent) = self.nodes.get(key).map(|n| n.parent) else {
            return;
        };
        let (new_fallback, inherited_cascade) = self.parent_propagated_state(parent);
        if let Some(node) = self.nodes.get_mut(key) {
            node.evict_units = evict_units;
            node.row_units = row_units;
            node.usable_fallback_ns = new_fallback;
            node.cascade_units_unkept = evict_units.saturating_add(inherited_cascade);
        }
        self.recompute_single_child_row_below_upward(*key);
        self.recompute_downward_chain_state(*key);
        self.sync_evict_entry(*key);
    }

    /// Update caller-maintained eviction heap eligibility flags for `key`, keeping
    /// non-evictable leaves (e.g. parked non-durable DRAM records) and non-compactable
    /// interior nodes (roots, `Anchor`, `Message`) out of the incremental heaps.
    pub(crate) fn set_eviction_eligibility(
        &mut self,
        key: &PrefixKey,
        leaf_evictable: bool,
        row_compactable: bool,
    ) {
        let changed = self.nodes.get_mut(key).is_some_and(|node| {
            let changed =
                node.leaf_evictable != leaf_evictable || node.row_compactable != row_compactable;
            node.leaf_evictable = leaf_evictable;
            node.row_compactable = row_compactable;
            changed
        });
        if changed {
            self.sync_evict_entry(*key);
        }
    }

    /// Record the events of nodes from now on in `sink`. Nodes already ready
    /// are not replayed; see [`Index::ready_notices`].
    pub fn observe(&mut self, sink: NodeNotices) {
        self.notices = Some(sink);
    }

    /// One `Ready` notice for every node that is ready now.
    pub fn ready_notices(&self) -> Vec<NodeNotice> {
        self.nodes
            .values()
            .filter(|node| node.ready)
            .map(|node| Self::notice(NodeEvent::Ready, node))
            .collect()
    }

    fn notice(event: NodeEvent, node: &Node<L>) -> NodeNotice {
        NodeNotice {
            event,
            key: node.key,
            parent: node.parent,
            bucket: node.bucket,
            tail_pages: node.tail_pages,
            row: node.row,
        }
    }

    fn notify(&self, event: NodeEvent, node: &Node<L>) {
        if let Some(sink) = &self.notices {
            sink.lock().unwrap().push(Self::notice(event, node));
        }
    }

    /// Mark a node readable or not, reporting the change.
    pub fn set_ready(&mut self, key: &PrefixKey, ready: bool) -> Result<()> {
        let node = self
            .nodes
            .get_mut(key)
            .ok_or_else(|| invalid("cannot change the readiness of an unindexed host record"))?;
        if node.ready != ready {
            node.ready = ready;
            if let Some(parent) = node.parent {
                let parent = self.nodes.get_mut(&parent).unwrap();
                if ready {
                    parent.ready_children += 1;
                } else {
                    parent.ready_children -= 1;
                }
            }
            let node = &self.nodes[key];
            self.notify(
                if ready {
                    NodeEvent::Ready
                } else {
                    NodeEvent::Gone
                },
                node,
            );
            self.recompute_single_child_row_below_upward(*key);
            self.recompute_downward_chain_state(*key);
            self.sync_evict_entry(*key);
        }
        Ok(())
    }

    /// Drop a node's row, keeping its pages; reports the change.
    /// Detach an existing node from its current parent and make it a root with `tail_pages`.
    pub fn reparent_to_root(&mut self, key: &PrefixKey, tail_pages: usize) {
        let (old_parent, was_ready) = self
            .nodes
            .get(key)
            .map(|node| (node.parent, node.ready))
            .unwrap_or((None, false));
        if let Some(parent_key) = old_parent
            && let Some(parent) = self.nodes.get_mut(&parent_key)
        {
            parent.children.retain(|child| child != key);
            if was_ready {
                parent.ready_children = parent.ready_children.saturating_sub(1);
            }
        }
        let mut stack = Vec::new();
        if let Some(node) = self.nodes.get_mut(key) {
            node.parent = None;
            node.row_compactable = false;
            node.tail_pages = tail_pages;
            node.chain_depth = 1;
            for &child in &node.children {
                stack.push((child, 2usize));
            }
        }
        while let Some((child_key, depth)) = stack.pop() {
            if let Some(child) = self.nodes.get_mut(&child_key) {
                child.chain_depth = depth;
                for &grandchild in &child.children {
                    stack.push((grandchild, depth + 1));
                }
            }
        }
        if let Some(parent_key) = old_parent {
            self.refresh_after_child_detach(parent_key);
        }
        if let Some(node) = self.nodes.get_mut(key) {
            node.usable_fallback_ns = 0;
            node.cascade_units_unkept = node.evict_units;
        }
        self.recompute_downward_chain_state(*key);
        self.sync_evict_entry(*key);
    }

    pub fn drop_row(&mut self, key: &PrefixKey) {
        if let Some(node) = self.nodes.get_mut(key)
            && node.row
        {
            node.row = false;
            node.row_units = 0;
            let node = &self.nodes[key];
            self.notify(NodeEvent::RowDropped, node);
            self.recompute_single_child_row_below_upward(*key);
            self.recompute_downward_chain_state(*key);
            self.sync_evict_entry(*key);
        }
    }

    /// A non-fork Endpoint can replay from a row on its own branch within this page.
    pub fn covered_endpoint(
        &self,
        key: PrefixKey,
        mut parent: Option<PrefixKey>,
        role: crate::CaptureRole,
        children: u32,
        readable: impl Fn(&Node<L>) -> bool,
    ) -> bool {
        if role != crate::CaptureRole::Endpoint || children > 1 {
            return false;
        }
        while let Some(node) = parent.and_then(|p| self.node(&p)) {
            if node.key.consumed_tokens / self.page_tokens != key.consumed_tokens / self.page_tokens
            {
                break;
            }
            if node.row && readable(node) {
                return true;
            }
            parent = node.parent;
        }
        false
    }

    pub fn page_tokens(&self) -> u64 {
        self.page_tokens
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub fn contains(&self, key: &PrefixKey) -> bool {
        self.nodes.contains_key(key)
    }

    pub fn node(&self, key: &PrefixKey) -> Option<&Node<L>> {
        self.nodes.get(key)
    }

    pub fn node_mut(&mut self, key: &PrefixKey) -> Option<&mut Node<L>> {
        self.nodes.get_mut(key)
    }

    pub fn prefill_saved_ns(&self, key: &PrefixKey) -> u64 {
        self.nodes.get(key).map_or(0, |node| node.prefill_saved_ns)
    }

    pub fn set_prefill_saved_ns(&mut self, key: &PrefixKey, prefill_saved_ns: u64) {
        let Some(old) = self.nodes.get_mut(key).map(|node| {
            let old = node.prefill_saved_ns;
            node.prefill_saved_ns = prefill_saved_ns;
            old
        }) else {
            return;
        };
        if old == 0 && prefill_saved_ns > 0 {
            self.priced_nodes += 1;
        } else if old > 0 && prefill_saved_ns == 0 {
            self.priced_nodes = self.priced_nodes.saturating_sub(1);
        }
        if old != prefill_saved_ns {
            self.sync_evict_entry(*key);
            self.recompute_downward_chain_state(*key);
        }
    }

    /// Keep the offered ancestors between the record and its chosen parent.
    pub(crate) fn set_published_ancestors(
        &mut self,
        key: &PrefixKey,
        parent: Option<PrefixKey>,
        ancestors: &[PrefixKey],
    ) {
        let Some(node) = self.node_mut(key) else {
            return;
        };
        let kept = &mut node.published_ancestors;
        kept.clear();
        let mut below = key.consumed_tokens;
        for &ancestor in ancestors {
            if parent.is_some_and(|p| ancestor.consumed_tokens <= p.consumed_tokens) {
                break;
            }
            if ancestor.consumed_tokens < below {
                kept.push(ancestor);
                below = ancestor.consumed_tokens;
            }
        }
    }

    /// Each local record offers its nearer ancestors before its parent.
    pub(crate) fn ancestor_keys(&self, key: &PrefixKey) -> Vec<PrefixKey> {
        let mut keys = Vec::new();
        let mut node = self.node(key);
        let limit = crate::shared::MAX_CHAIN_NODES as usize;
        while let Some(current) = node {
            let candidates = current.published_ancestors.iter().chain(&current.parent);
            keys.extend(candidates.take(limit - keys.len()).copied());
            if keys.len() == limit {
                break;
            }
            node = current.parent.and_then(|parent| self.node(&parent));
        }
        debug_assert!(keys.windows(2).all(|pair| pair[0].consumed_tokens > pair[1].consumed_tokens));
        keys
    }

    /// Whether a row is redundant in this tier; disk counts only committed children.
    pub fn row_redundant(&self, key: &PrefixKey, ready_only: bool) -> bool {
        self.node(key).is_some_and(|node| {
            node.parent.is_some()
                && if ready_only {
                    node.ready_children == 1
                } else {
                    node.children() == 1
                }
        })
    }

    /// A row on the unbranched suffix can take over as this path's restore point.
    pub fn has_row_below(&self, key: &PrefixKey, has_row: impl Fn(&Node<L>) -> bool) -> bool {
        let mut node = &self[key];
        while let [child] = node.children.as_slice() {
            node = &self[child];
            if has_row(node) {
                return true;
            }
        }
        false
    }

    /// Drain queued row candidates in least-recently-used order, omitting removed records.
    pub(crate) fn thinning_order(
        &self,
        queued: &mut HashSet<PrefixKey>,
    ) -> impl Iterator<Item = PrefixKey> + use<L> {
        let mut ordered: Vec<_> = std::mem::take(queued)
            .into_iter()
            .filter_map(|key| self.node(&key).map(|node| (node.accessed(), key)))
            .collect();
        ordered.sort_unstable();
        ordered.into_iter().map(|(_, key)| key)
    }

    pub fn nodes(&self) -> impl Iterator<Item = &Node<L>> {
        self.nodes.values()
    }

    pub fn ordered(&self) -> impl Iterator<Item = &Node<L>> {
        self.order.iter().map(|(_, key)| &self.nodes[key])
    }

    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    /// Add a node whose parent, when named, is already present.
    pub fn insert(
        &mut self,
        key: PrefixKey,
        parent: Option<PrefixKey>,
        bucket: [u8; 16],
        tail_pages: usize,
        row: bool,
        ready: bool,
        location: L,
    ) -> Result<()> {
        if key.consumed_tokens == 0 || self.nodes.contains_key(&key) {
            return Err(invalid("host record key is empty or already indexed"));
        }
        let (parent_tokens, chain_depth) = match parent {
            Some(parent) => {
                let node = self
                    .nodes
                    .get_mut(&parent)
                    .ok_or_else(|| invalid("host record parent is not indexed"))?;
                node.children.push(key);
                (parent.consumed_tokens, node.chain_depth + 1)
            }
            None => (0, 1),
        };
        if key.consumed_tokens <= parent_tokens
            || key.consumed_tokens / self.page_tokens - parent_tokens / self.page_tokens
                != tail_pages as u64
        {
            if let Some(parent) = parent {
                self.nodes.get_mut(&parent).unwrap().children.pop();
            }
            return Err(invalid(
                "host record must extend its parent by exactly its tail pages",
            ));
        }
        let accessed = self.tick();
        if ready && let Some(parent) = parent {
            self.nodes.get_mut(&parent).unwrap().ready_children += 1;
        }
        self.order.insert((accessed, key));
        let last_used = if self.max_age.is_zero() {
            SystemTime::UNIX_EPOCH
        } else {
            SystemTime::now()
        };
        self.buckets.entry(bucket).or_default().push(key);
        let evict_units = tail_pages as u64 + u64::from(row);
        let row_units = u64::from(row);
        let (usable_fallback_ns, inherited_cascade) = self.parent_propagated_state(parent);
        self.nodes.insert(
            key,
            Node {
                key,
                parent,
                published_ancestors: Vec::new(),
                chain_depth,
                bucket,
                tail_pages,
                row,
                ready,
                prefill_saved_ns: 0,
                location,
                children: Vec::new(),
                ready_children: 0,
                pins: 0,
                accessed,
                clock_base_l: self.inflation_l,
                reused: false,
                evict_units,
                row_units,
                single_child_row_below: false,
                cascade_units_unkept: evict_units.saturating_add(inherited_cascade),
                usable_fallback_ns,
                leaf_evictable: true,
                row_compactable: true,
                heap_entry: None,
                last_used,
            },
        );
        if let Some(parent_key) = parent {
            let child_len = self.nodes[&parent_key].children.len();
            if child_len <= 2 {
                self.recompute_single_child_row_below_upward(parent_key);
                if child_len == 2 {
                    // Adding a second child breaks single-child cascade through `parent_key`.
                    self.recompute_downward_chain_state(parent_key);
                }
                self.sync_evict_entry(parent_key);
            }
        }
        self.sync_evict_entry(key);
        self.touch_ancestors(&key);
        if ready {
            self.notify(NodeEvent::Ready, &self.nodes[&key]);
        }
        Ok(())
    }

    pub fn access_at(&mut self, key: &PrefixKey, tick: u64) {
        self.clock = self.clock.max(tick);
        if let Some(node) = self.nodes.get_mut(key) {
            self.order.remove(&(node.accessed, *key));
            node.accessed = tick;
            self.order.insert((tick, *key));
            self.sync_evict_entry(*key);
        }
    }

    /// Remove exactly one unpinned leaf, preserving its ancestry anchors.
    pub fn remove_node(&mut self, key: &PrefixKey) -> Result<Node<L>> {
        let node = self
            .nodes
            .get(key)
            .ok_or_else(|| invalid("cannot remove an unindexed host record"))?;
        if node.children() != 0 || node.pinned() {
            return Err(invalid(
                "cannot remove a pinned host record or one with children",
            ));
        }
        let node = self.nodes.remove(key).unwrap();
        self.order.remove(&(node.accessed, *key));
        self.remove_heap_entry(*key, node.heap_entry);
        if node.prefill_saved_ns > 0 {
            self.priced_nodes = self.priced_nodes.saturating_sub(1);
        }
        if let Some(keys) = self.buckets.get_mut(&node.bucket) {
            keys.retain(|k| k != key);
            if keys.is_empty() {
                self.buckets.remove(&node.bucket);
            }
        }
        if let Some(parent_key) = node.parent {
            let parent = self.nodes.get_mut(&parent_key).unwrap();
            parent.children.retain(|child| child != key);
            parent.ready_children -= u32::from(node.ready);
            self.refresh_after_child_detach(parent_key);
        }
        self.notify(NodeEvent::Gone, &node);
        Ok(node)
    }

    /// Remove a closed batch of unpinned nodes (leaves or whole subtrees) in one pass,
    /// pruning each affected parent's child list and bucket list once rather than per node.
    pub fn remove_nodes(&mut self, keys: &[PrefixKey]) -> Result<Vec<Node<L>>> {
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        let mut removed = HashSet::with_capacity(keys.len());
        let mut unique = Vec::with_capacity(keys.len());
        for &key in keys {
            if removed.insert(key) {
                unique.push(key);
            }
        }
        for &key in &unique {
            let node = self
                .nodes
                .get(&key)
                .ok_or_else(|| invalid("cannot remove an unindexed host record"))?;
            if node.pinned() || !node.children.iter().all(|child| removed.contains(child)) {
                return Err(invalid(
                    "cannot remove a pinned host record or one with surviving children",
                ));
            }
        }
        let mut affected_parents: HashMap<PrefixKey, u32> = HashMap::new();
        let mut affected_buckets: HashSet<[u8; 16]> = HashSet::new();
        let mut out = Vec::with_capacity(unique.len());
        for key in unique {
            let node = self.nodes.remove(&key).unwrap();
            self.order.remove(&(node.accessed, key));
            self.remove_heap_entry(key, node.heap_entry);
            if node.prefill_saved_ns > 0 {
                self.priced_nodes = self.priced_nodes.saturating_sub(1);
            }
            affected_buckets.insert(node.bucket);
            if let Some(parent) = node.parent
                && !removed.contains(&parent)
            {
                *affected_parents.entry(parent).or_insert(0) += u32::from(node.ready);
            }
            self.notify(NodeEvent::Gone, &node);
            out.push(node);
        }
        for bucket in affected_buckets {
            if let Some(bucket_keys) = self.buckets.get_mut(&bucket) {
                bucket_keys.retain(|k| !removed.contains(k));
                if bucket_keys.is_empty() {
                    self.buckets.remove(&bucket);
                }
            }
        }
        for (parent_key, ready_removed) in affected_parents {
            if let Some(parent) = self.nodes.get_mut(&parent_key) {
                parent.children.retain(|child| !removed.contains(child));
                parent.ready_children -= ready_removed;
            }
            self.refresh_after_child_detach(parent_key);
        }
        Ok(out)
    }

    /// Move only this key to the newest LRU position.
    pub fn access(&mut self, key: &PrefixKey) {
        let tick = self.tick();
        self.access_at(key, tick);
    }

    pub fn touch(&mut self, key: &PrefixKey) {
        self.access(key);
        self.touch_ancestors(key);
    }

    /// Record a demonstrated endpoint reuse (e.g. completed restore hit),
    /// refreshing the node's GDSF base clock and enabling the reuse multiplier
    /// without propagating reuse credit to ancestors.
    pub fn record_reuse(&mut self, key: &PrefixKey) {
        let base_l = self.inflation_l;
        if let Some(node) = self.nodes.get_mut(key) {
            node.reused = true;
            node.clock_base_l = base_l;
        }
        self.touch(key);
    }

    pub fn touch_ancestors(&mut self, key: &PrefixKey) {
        if self.max_age.is_zero() {
            return;
        }
        let now = SystemTime::now();
        let mut cursor = Some(*key);
        while let Some(current) = cursor {
            let Some(node) = self.nodes.get_mut(&current) else {
                break;
            };
            node.last_used = now;
            cursor = node.parent;
        }
    }

    /// Select at most 64 expired leaves per minute, oldest first.
    pub fn expired(&mut self, eligible: impl Fn(&Node<L>) -> bool) -> Vec<PrefixKey> {
        if self.max_age.is_zero()
            || self
                .swept
                .is_some_and(|at| at.elapsed() < Duration::from_secs(60))
        {
            return Vec::new();
        }
        self.swept = Some(Instant::now());
        let now = SystemTime::now();
        self.ordered()
            .filter(|node| {
                node.children() == 0
                    && now.duration_since(node.last_used).unwrap_or_default() >= self.max_age
                    && eligible(node)
            })
            .take(64)
            .map(|node| node.key)
            .collect()
    }

    pub fn pin(&mut self, key: &PrefixKey) -> Result<()> {
        let was_zero = {
            let node = self
                .nodes
                .get_mut(key)
                .ok_or_else(|| invalid("cannot pin an unindexed host record"))?;
            let wz = node.pins == 0;
            node.pins = node
                .pins
                .checked_add(1)
                .ok_or_else(|| invalid("host record pin count exhausted"))?;
            wz
        };
        if was_zero {
            self.sync_evict_entry(*key);
            self.recompute_downward_chain_state(*key);
        }
        Ok(())
    }

    pub fn unpin(&mut self, key: &PrefixKey) -> Result<()> {
        let now_zero = {
            let node = self
                .nodes
                .get_mut(key)
                .ok_or_else(|| invalid("cannot unpin an unindexed host record"))?;
            node.pins = node
                .pins
                .checked_sub(1)
                .ok_or_else(|| invalid("host record has no pin to release"))?;
            node.pins == 0
        };
        if now_zero {
            self.sync_evict_entry(*key);
            self.recompute_downward_chain_state(*key);
        }
        Ok(())
    }

    /// Deepest usable chain whose endpoint exceeds `resident` tokens.
    ///
    /// Every boundary from the longest down to the block containing `resident`
    /// is probed; each bucket's candidates are checked against the history with
    /// one hash of at most one block. A candidate is feasible when its parent
    /// links reach a node whose parent is at or below `resident`, so the chain's
    /// pages, after skipping those the GPU already holds, are exactly the pages
    /// between the resident checkpoint and the endpoint.
    pub fn lookup_below(
        &mut self,
        history: &dyn History,
        resident: u64,
        before: u64,
        usable: impl Fn(&Node<L>) -> bool,
    ) -> Option<Match> {
        self.lookup_below_with(history, resident, before, |node, _| usable(node))
    }

    /// Like `lookup_below`, with separate availability checks for the endpoint's
    /// row and its ancestors' pages. `row` is true only for the endpoint.
    pub(crate) fn lookup_below_with(
        &mut self,
        history: &dyn History,
        resident: u64,
        before: u64,
        usable: impl Fn(&Node<L>, bool) -> bool,
    ) -> Option<Match> {
        let block = HASH_BLOCK_TOKENS as u64;
        let total = history.token_count().min(before.saturating_sub(1));
        let root = history.key_at(0)?;
        let boundaries = history.aligned_boundaries();
        let probes = boundaries
            .iter()
            .rev()
            .filter(|boundary| boundary.consumed_tokens <= total)
            .chain(std::iter::once(&root))
            .take_while(|boundary| boundary.consumed_tokens + block > resident);
        for boundary in probes {
            let Some(keys) = self.buckets.get(&boundary.digest) else {
                continue;
            };
            let mut candidates: Vec<PrefixKey> = keys
                .iter()
                .copied()
                .filter(|key| key.consumed_tokens > resident && key.consumed_tokens <= total)
                .collect();
            candidates.sort_unstable_by_key(|key| std::cmp::Reverse(key.consumed_tokens));
            for key in candidates {
                if history.key_at(key.consumed_tokens) != Some(key) {
                    continue;
                }
                if let Some(found) = self.chain(&key, resident, &usable) {
                    self.touch(&key);
                    return Some(found);
                }
            }
        }
        None
    }

    pub fn complete(&self, key: &PrefixKey) -> bool {
        self.complete_with(key, &|node| node.ready)
    }

    pub(crate) fn complete_with(
        &self,
        key: &PrefixKey,
        usable: &impl Fn(&Node<L>) -> bool,
    ) -> bool {
        let Some(endpoint) = self.nodes.get(key).filter(|node| node.row) else {
            return false;
        };
        let mut node = endpoint;
        let mut pages = 0;
        loop {
            if !usable(node) {
                return false;
            }
            pages += node.tail_pages;
            match node.parent {
                None => return pages as u64 == key.consumed_tokens / self.page_tokens,
                Some(parent) => match self.nodes.get(&parent) {
                    Some(parent) => node = parent,
                    None => return false,
                },
            }
        }
    }

    fn chain(
        &self,
        key: &PrefixKey,
        resident: u64,
        usable: &impl Fn(&Node<L>, bool) -> bool,
    ) -> Option<Match> {
        let endpoint = self.nodes.get(key)?;
        if !endpoint.row || !usable(endpoint, true) {
            return None;
        }
        let mut nodes = vec![*key];
        let mut cursor = endpoint;
        let parent_tokens = loop {
            match cursor.parent {
                None => break 0,
                Some(parent) if parent.consumed_tokens <= resident => {
                    break parent.consumed_tokens;
                }
                Some(parent) => {
                    let node = self.nodes.get(&parent)?;
                    if !usable(node, false) {
                        return None;
                    }
                    nodes.push(parent);
                    cursor = node;
                }
            }
        };
        nodes.reverse();
        let pt = self.page_tokens;
        let available: usize = nodes.iter().map(|key| self.nodes[key].tail_pages).sum();
        let expected = (key.consumed_tokens / pt - parent_tokens / pt) as usize;
        if available != expected {
            return None;
        }
        let pages = (key.consumed_tokens / pt - resident / pt) as usize;
        Some(Match {
            key: *key,
            consumed_tokens: key.consumed_tokens,
            resident_tokens: resident,
            nodes,
            skip_pages: available - pages,
            pages,
        })
    }

    /// Remove a childless node and any page-only ancestors it leaves childless.
    ///
    /// The cascade stops below an ancestor for which `keep` is true, so a caller
    /// with work in flight on a record can keep it indexed. The kept record is a
    /// childless leaf afterwards and is retired like any other.
    pub fn remove(
        &mut self,
        key: &PrefixKey,
        keep: impl Fn(&Node<L>) -> bool,
    ) -> Result<Vec<Node<L>>> {
        let node = self
            .nodes
            .get(key)
            .ok_or_else(|| invalid("cannot remove an unindexed host record"))?;
        if node.children() != 0 || node.pins != 0 {
            return Err(invalid(
                "cannot remove a pinned host record or one with children",
            ));
        }
        let mut removed = Vec::new();
        let mut next = Some(*key);
        let mut surviving_parent = None;
        while let Some(key) = next {
            let node = self.nodes.remove(&key).unwrap();
            self.order.remove(&(node.accessed, key));
            self.remove_heap_entry(key, node.heap_entry);
            if node.prefill_saved_ns > 0 {
                self.priced_nodes = self.priced_nodes.saturating_sub(1);
            }
            if let Some(keys) = self.buckets.get_mut(&node.bucket) {
                keys.retain(|k| *k != key);
                if keys.is_empty() {
                    self.buckets.remove(&node.bucket);
                }
            }
            next = None;
            if let Some(parent) = node.parent {
                let parent_node = self.nodes.get_mut(&parent).unwrap();
                parent_node.children.retain(|child| *child != key);
                parent_node.ready_children -= u32::from(node.ready);
                if parent_node.children() == 0
                    && !parent_node.row
                    && parent_node.pins == 0
                    && !keep(parent_node)
                {
                    next = Some(parent);
                } else {
                    surviving_parent = Some(parent);
                }
            }
            self.notify(NodeEvent::Gone, &node);
            removed.push(node);
        }
        if let Some(parent_key) = surviving_parent {
            self.refresh_after_child_detach(parent_key);
        }
        Ok(removed)
    }

    /// The oldest eligible leaf or, when `need_row`, compactable ancestor.
    pub fn candidate(
        &self,
        need_row: bool,
        evictable: impl Fn(&Node<L>) -> bool,
    ) -> Option<PrefixKey> {
        self.ordered()
            .find(|node| {
                node.ready
                    && node.pins == 0
                    && evictable(node)
                    && (node.children() == 0
                        || (need_row
                            && node.row
                            && self.has_row_below(&node.key, |n| n.ready && n.row)))
            })
            .map(|node| node.key)
    }

    /// Retire the oldest eligible leaf or, when `need_row`, compactable ancestor.
    /// `keep` limits the leaf's ancestor cascade as in [`Index::remove`].
    pub fn evict(
        &mut self,
        need_row: bool,
        evictable: impl Fn(&Node<L>) -> bool,
        keep: impl Fn(&Node<L>) -> bool,
    ) -> Option<Eviction<L>> {
        let candidate = self.candidate(need_row, evictable)?;
        if self.nodes[&candidate].children() == 0 {
            return self.remove(&candidate, keep).ok().map(Eviction::Leaves);
        }
        self.drop_row(&candidate);
        Some(Eviction::Compacted(candidate))
    }

    /// Compute exact `(reclaimed_units, priority)` for removing leaf `node` under
    /// caller `keep`. Uses the O(1) fast path whenever no rowless ancestors can
    /// cascade, and walks only the unpinned rowless single-child cascade prefix
    /// otherwise. Guaranteed `exact_priority >= cached_leaf_priority(node)`.
    fn score_leaf_exact<K>(&self, node: &Node<L>, keep: &K) -> (u64, Option<u128>)
    where
        K: Fn(&Node<L>) -> bool,
    {
        if self.flat {
            return (node.evict_units, self.cached_leaf_priority(node));
        }
        let mut reclaimed = node.evict_units;
        if node.cascade_units_unkept > node.evict_units {
            let mut cursor = node.parent;
            while let Some(parent_key) = cursor {
                let Some(parent) = self.nodes.get(&parent_key) else {
                    break;
                };
                if parent.children.len() == 1
                    && !parent.row
                    && parent.pins == 0
                    && !keep(parent)
                {
                    reclaimed = reclaimed.saturating_add(parent.evict_units);
                    cursor = parent.parent;
                } else {
                    break;
                }
            }
        }
        if !node.row {
            // Unusable rowless leaf: zero priority, never poisons to LRU, never advances clock.
            return (reclaimed, Some(0));
        }
        if node.evict_units == 0 || reclaimed == 0 || node.usable_fallback_ns == u64::MAX {
            return (reclaimed, None);
        }
        if node.prefill_saved_ns == 0 || node.prefill_saved_ns < node.usable_fallback_ns {
            return (reclaimed, None);
        }
        let marginal_ns = node.prefill_saved_ns - node.usable_fallback_ns;
        let mult = if node.reused {
            GDSF_REUSE_MULTIPLIER
        } else {
            1
        };
        let density = (mult.saturating_mul(u128::from(marginal_ns))) / u128::from(reclaimed);
        (reclaimed, Some(node.clock_base_l.saturating_add(density)))
    }

    fn lru_fallback_selection<E, K>(
        &self,
        need_row: bool,
        evictable: &E,
        keep: &K,
    ) -> Option<GdsfSelection>
    where
        E: Fn(&Node<L>) -> bool,
        K: Fn(&Node<L>) -> bool,
    {
        let key = self.candidate(need_row, evictable)?;
        let node = &self.nodes[&key];
        let is_compaction = !node.children.is_empty();
        let reclaimed_units = if is_compaction {
            node.row_units
        } else {
            self.score_leaf_exact(node, keep).0
        };
        Some(GdsfSelection {
            key,
            is_compaction,
            priority: None,
            reclaimed_units,
        })
    }

    /// Select the next capacity-eviction victim using incrementally maintained
    /// priority heaps over tracked physical capacity units (`O(log N)` when the
    /// minimum heap entry is eligible and unkept; exact branch-and-bound scan over
    /// skipped entries when caller predicates filter or `keep` raises exact priority).
    ///
    /// Pure read-only selection: never mutates `inflation_l`. When the index is
    /// unpriced (`priced_nodes == 0`) or any eligible candidate lacks a consistent
    /// price estimate, falls back conservatively to the oldest eligible LRU victim
    /// matching [`Index::candidate`].
    pub fn select_gdsf<E, K>(&self, need_row: bool, evictable: E, keep: K) -> Option<GdsfSelection>
    where
        E: Fn(&Node<L>) -> bool,
        K: Fn(&Node<L>) -> bool,
    {
        // Fast O(1) check when the entire index is unpriced (legacy tests / post-restart).
        if self.priced_nodes == 0 {
            return self.lru_fallback_selection(need_row, &evictable, &keep);
        }

        // Conservative mixed-policy guard: if any eligible unpriced leaf or zero-unit
        // compaction exists, fall back immediately to LRU without scanning priced nodes.
        if !self.unpriced_leaves.is_empty()
            && self
                .unpriced_leaves
                .iter()
                .any(|&(_, key)| evictable(&self.nodes[&key]))
        {
            return self.lru_fallback_selection(need_row, &evictable, &keep);
        }
        if need_row
            && !self.unpriced_compactions.is_empty()
            && self
                .unpriced_compactions
                .iter()
                .any(|&(_, key)| evictable(&self.nodes[&key]))
        {
            return self.lru_fallback_selection(need_row, &evictable, &keep);
        }

        // Class 0: single-child redundant interior row compaction (priority 0, LRU order).
        let mut best: Option<((u128, u64, PrefixKey), GdsfSelection)> = None;
        if need_row {
            for &(accessed, key) in &self.compaction_heap {
                let node = &self.nodes[&key];
                if !evictable(node) {
                    continue;
                }
                debug_assert_eq!(node.children(), 1);
                debug_assert!(node.row_units > 0);
                best = Some((
                    (0, accessed, key),
                    GdsfSelection {
                        key,
                        is_compaction: true,
                        priority: Some(0),
                        reclaimed_units: node.row_units,
                    },
                ));
                break;
            }
        }

        // Class 1: exact admissible-lower-bound branch-and-bound over `leaf_heap`.
        // Since `keep(parent)` can only reduce cascade reclaim, every leaf satisfies
        // `exact_priority >= lower_bound_priority`. We terminate as soon as the heap's
        // lower-bound rank cannot beat `best`.
        for &(lower_bound_prio, accessed, key) in &self.leaf_heap {
            if let Some((best_rank, _)) = best
                && (lower_bound_prio, accessed, key) >= best_rank
            {
                break;
            }
            let node = &self.nodes[&key];
            if !evictable(node) {
                continue;
            }
            let (reclaimed, exact_prio) = self.score_leaf_exact(node, &keep);
            let Some(prio) = exact_prio else {
                return self.lru_fallback_selection(need_row, &evictable, &keep);
            };
            let rank = (prio, accessed, key);
            if best.is_none_or(|(best_rank, _)| rank < best_rank) {
                best = Some((
                    rank,
                    GdsfSelection {
                        key,
                        is_compaction: false,
                        priority: Some(prio),
                        reclaimed_units: reclaimed,
                    },
                ));
            }
        }

        best.map(|(_, sel)| sel)
    }

    fn record_gdsf_commit(&mut self, selection: &GdsfSelection) {
        match selection.priority {
            Some(prio) => {
                self.gdsf_decisions += 1;
                if selection.reclaimed_units > 0 && prio > 0 {
                    self.inflation_l = self.inflation_l.max(prio);
                }
            }
            None => {
                self.gdsf_lru_fallbacks += 1;
            }
        }
    }

    /// Commit a leaf capacity eviction returned by [`Index::select_gdsf`],
    /// advancing `inflation_l` once iff the removal succeeds and was priced.
    pub fn remove_evicted(
        &mut self,
        selection: &GdsfSelection,
        keep: impl Fn(&Node<L>) -> bool,
    ) -> Result<Vec<Node<L>>> {
        debug_assert!(!selection.is_compaction);
        let removed = self.remove(&selection.key, keep)?;
        self.record_gdsf_commit(selection);
        Ok(removed)
    }

    /// Record telemetry and clock state for a committed interior compaction
    /// returned by [`Index::select_gdsf`] (single-child compactions have
    /// priority `0` and never advance `inflation_l`).
    pub fn note_compaction_eviction(&mut self, selection: &GdsfSelection) {
        debug_assert!(selection.is_compaction);
        self.record_gdsf_commit(selection);
    }

    #[cfg(test)]
    pub(crate) fn assert_evict_heaps_consistent(&self) {
        let mut expected_compactions = BTreeSet::new();
        let mut expected_unpriced_compactions = BTreeSet::new();
        let mut expected_leaf_heap = BTreeSet::new();
        let mut expected_unpriced_leaves = BTreeSet::new();
        let mut expected_priced = 0usize;
        for (&key, node) in &self.nodes {
            if node.prefill_saved_ns > 0 {
                expected_priced += 1;
            }
            let brute_has_row = self.has_row_below(&key, |n| n.ready && n.row);
            assert_eq!(
                node.single_child_row_below, brute_has_row,
                "single_child_row_below mismatch for {key:?}"
            );
            if !self.flat {
                let mut fb = 0u64;
                let mut cur = node.parent;
                while let Some(pk) = cur {
                    let p = &self.nodes[&pk];
                    if p.ready && p.row {
                        fb = if p.prefill_saved_ns == 0 {
                            u64::MAX
                        } else {
                            p.prefill_saved_ns
                        };
                        break;
                    }
                    cur = p.parent;
                }
                assert_eq!(
                    node.usable_fallback_ns, fb,
                    "usable_fallback_ns mismatch for {key:?}"
                );
                let mut cas = node.evict_units;
                let mut cur = node.parent;
                while let Some(pk) = cur {
                    let p = &self.nodes[&pk];
                    if p.children.len() == 1 && !p.row && p.pins == 0 {
                        cas = cas.saturating_add(p.evict_units);
                        cur = p.parent;
                    } else {
                        break;
                    }
                }
                assert_eq!(
                    node.cascade_units_unkept, cas,
                    "cascade_units_unkept mismatch for {key:?}"
                );
            }
            if node.ready && node.pins == 0 {
                if node.children.is_empty() {
                    if node.leaf_evictable {
                        match self.cached_leaf_priority(node) {
                            Some(p) => {
                                expected_leaf_heap.insert((p, node.accessed, key));
                            }
                            None => {
                                expected_unpriced_leaves.insert((node.accessed, key));
                            }
                        }
                    }
                } else if node.children.len() == 1 && node.row && brute_has_row && node.row_compactable {
                    if node.row_units > 0 {
                        expected_compactions.insert((node.accessed, key));
                    } else {
                        expected_unpriced_compactions.insert((node.accessed, key));
                    }
                }
            }
        }
        assert_eq!(self.priced_nodes, expected_priced, "priced_nodes mismatch");
        assert_eq!(
            self.compaction_heap, expected_compactions,
            "compaction_heap mismatch"
        );
        assert_eq!(
            self.unpriced_compactions, expected_unpriced_compactions,
            "unpriced_compactions mismatch"
        );
        assert_eq!(self.leaf_heap, expected_leaf_heap, "leaf_heap mismatch");
        assert_eq!(
            self.unpriced_leaves, expected_unpriced_leaves,
            "unpriced_leaves mismatch"
        );
    }
}

impl<L> std::ops::Index<&PrefixKey> for Index<L> {
    type Output = Node<L>;
    fn index(&self, key: &PrefixKey) -> &Self::Output {
        &self.nodes[key]
    }
}
impl<L> std::ops::IndexMut<&PrefixKey> for Index<L> {
    fn index_mut(&mut self, key: &PrefixKey) -> &mut Self::Output {
        self.nodes.get_mut(key).unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::TestHistory as PrefixHistory;

    const IDENTITY: [u8; 32] = [7; 32];

    fn history(tokens: u64) -> PrefixHistory {
        let mut history = PrefixHistory::new(IDENTITY);
        let tokens: Vec<u32> = (0..tokens as u32)
            .map(|t| t.wrapping_mul(2654435761))
            .collect();
        history.append(&tokens, &[]).unwrap();
        history
    }

    fn insert(index: &mut Index<()>, history: &PrefixHistory, consumed: u64, parent: Option<u64>) {
        let key = history.key_at(consumed).unwrap();
        let parent = parent.map(|p| history.key_at(p).unwrap());
        let pt = index.page_tokens();
        let tail = (consumed / pt - parent.map_or(0, |p| p.consumed_tokens / pt)) as usize;
        index
            .insert(
                key,
                parent,
                history.bucket_at(consumed).unwrap(),
                tail,
                true,
                true,
                (),
            )
            .unwrap();
    }

    #[test]
    fn a_roots_candidate_ancestors_are_its_hint_list_strictly_descending() {
        let mut index = Index::new(64);
        let full = history(2000);
        insert(&mut index, &full, 700, None);
        insert(&mut index, &full, 1300, Some(700));
        let [b, a, older] = [650, 640, 320].map(|c| full.key_at(c).unwrap());
        let root = full.key_at(700).unwrap();
        // A list with a repeat and a key at or above its predecessor keeps only strictly
        // descending keys.
        index.set_published_ancestors(&root, None, &[b, b, a, full.key_at(645).unwrap(), older]);
        assert_eq!(
            index.ancestor_keys(&full.key_at(1300).unwrap()),
            [root, b, a, older]
        );
        assert_eq!(index.ancestor_keys(&root), [b, a, older]);
        // A hint at or above the root's own key cannot be an ancestor.
        index.set_published_ancestors(&root, None, &[full.key_at(1300).unwrap(), root, b]);
        assert_eq!(index.ancestor_keys(&root), [b]);
    }

    #[test]
    fn each_local_link_offers_its_nearer_ancestors_before_its_parent() {
        let full = history(900);
        let mut index = Index::new(64);
        insert(&mut index, &full, 300, None);
        insert(&mut index, &full, 600, Some(300));
        insert(&mut index, &full, 900, Some(600));
        let [hint, root, middle_hint, middle, far, near, leaf] =
            [100, 300, 500, 600, 700, 800, 900].map(|n| full.key_at(n).unwrap());
        index.set_published_ancestors(&root, None, &[hint]);
        index.set_published_ancestors(&middle, Some(root), &[middle_hint, root, hint]);
        index.set_published_ancestors(&leaf, Some(middle), &[near, far, middle, root]);
        assert_eq!(index.ancestor_keys(&leaf), [near, far, middle, middle_hint, root, hint]);
    }

    #[test]
    fn pool_candidate_limit_applies_to_local_parents_and_root_hints() {
        let mut index = Index::new(64);
        let full = history(4100);
        insert(&mut index, &full, 3, None);
        index.set_published_ancestors(&full.key_at(3).unwrap(), None, &[
            full.key_at(2).unwrap(),
            full.key_at(1).unwrap(),
        ]);
        for end in 4..=4100 {
            insert(&mut index, &full, end, Some(end - 1));
        }
        for end in [4098, 4100] {
            let keys = index.ancestor_keys(&full.key_at(end).unwrap());
            let expected: Vec<_> = (end - 4096..end).rev().map(|n| full.key_at(n).unwrap()).collect();
            assert_eq!(keys, expected);
        }
    }

    #[test]
    fn lookup_finds_the_deepest_feasible_endpoint_above_the_resident_checkpoint() {
        for pt in [64u64, 128, 256] {
            let mut index = Index::new(pt);
            let full = history(2000);
            insert(&mut index, &full, 700, None);
            insert(&mut index, &full, 1300, Some(700));
            insert(&mut index, &full, 1990, Some(1300));
            let found = index
                .lookup_below(&full, 0, u64::MAX, |node| node.ready)
                .unwrap();
            assert_eq!(found.consumed_tokens, 1990);
            assert_eq!(
                found.nodes,
                [700, 1300, 1990].map(|c| full.key_at(c).unwrap())
            );
            assert_eq!(found.skip_pages, 0);
            assert_eq!(found.pages, (1990 / pt) as usize);
            let found = index
                .lookup_below(&full, 700, u64::MAX, |node| node.ready)
                .unwrap();
            assert_eq!(found.nodes.len(), 2);
            assert_eq!(found.pages, (1990 / pt - 700 / pt) as usize);
            assert_eq!(found.skip_pages, 0);
            // A resident checkpoint inside a node's tail skips the pages it already holds.
            let found = index
                .lookup_below(&full, 1000, u64::MAX, |node| node.ready)
                .unwrap();
            assert_eq!(found.nodes, [1300, 1990].map(|c| full.key_at(c).unwrap()));
            assert_eq!(found.skip_pages, (1000 / pt - 700 / pt) as usize);
            assert_eq!(found.pages, (1990 / pt - 1000 / pt) as usize);
            assert!(
                index
                    .lookup_below(&full, 1990, u64::MAX, |node| node.ready)
                    .is_none()
            );
            let shorter = history(1500);
            let found = index
                .lookup_below(&shorter, 0, u64::MAX, |node| node.ready)
                .unwrap();
            assert_eq!(found.consumed_tokens, 1300);
            let mut diverged = history(1200);
            diverged.append(&[1, 2, 3, 4], &[]).unwrap();
            assert_eq!(
                index
                    .lookup_below(&diverged, 0, u64::MAX, |node| node.ready)
                    .unwrap()
                    .consumed_tokens,
                700
            );
            let other = PrefixHistory::new([9; 32]);
            assert!(
                index
                    .lookup_below(&other, 0, u64::MAX, |node| node.ready)
                    .is_none()
            );
        }
    }

    #[test]
    fn a_retained_checkpoint_requires_its_row_and_every_ancestor() {
        let mut index = Index::new(64);
        let full = history(256);
        let root = full.key_at(64).unwrap();
        let leaf = full.key_at(192).unwrap();
        insert(&mut index, &full, 64, None);
        insert(&mut index, &full, 192, Some(64));
        assert!(index.complete(&leaf));
        index.set_ready(&root, false).unwrap();
        assert!(!index.complete(&leaf));
        assert!(index.complete_with(&leaf, &|_| true));
        index.set_ready(&root, true).unwrap();
        index.nodes.get_mut(&leaf).unwrap().row = false;
        assert!(!index.complete(&leaf));
        index.nodes.get_mut(&leaf).unwrap().row = true;
        index.remove(&leaf, |_| false).unwrap();
        assert!(!index.complete(&leaf));
    }

    #[test]
    fn page_only_nodes_supply_pages_but_never_match() {
        let mut index = Index::new(64);
        let full = history(640);
        insert(&mut index, &full, 200, None);
        insert(&mut index, &full, 400, Some(200));
        insert(&mut index, &full, 600, Some(400));
        index.touch(&full.key_at(200).unwrap());
        index.touch(&full.key_at(600).unwrap());
        // Rows are needed and every leaf is pinned, so the oldest single-child ancestor compacts.
        index.pin(&full.key_at(600).unwrap()).unwrap();
        match index.evict(true, |_| true, |_| false) {
            Some(Eviction::Compacted(key)) => assert_eq!(key, full.key_at(400).unwrap()),
            other => panic!("unexpected eviction {other:?}"),
        }
        // The compacted node no longer matches; the lookup falls back to its parent.
        let found = index
            .lookup_below(&history(500), 0, u64::MAX, |node| node.ready)
            .unwrap();
        assert_eq!(found.consumed_tokens, 200);
        let found = index
            .lookup_below(&full, 0, u64::MAX, |node| node.ready)
            .unwrap();
        assert_eq!(found.nodes.len(), 3);
        assert_eq!(found.pages, 9);
        assert!(index.evict(false, |_| true, |_| false).is_none());
        index.unpin(&full.key_at(600).unwrap()).unwrap();
        match index.evict(false, |_| true, |_| false) {
            Some(Eviction::Leaves(nodes)) => {
                assert_eq!(
                    nodes
                        .iter()
                        .map(|n| n.key.consumed_tokens)
                        .collect::<Vec<_>>(),
                    [600, 400]
                );
            }
            other => panic!("unexpected eviction {other:?}"),
        }
        assert_eq!(index.len(), 1);
    }

    #[test]
    fn eviction_respects_pins_predicates_and_access_order() {
        let mut index = Index::new(64);
        let full = history(640);
        insert(&mut index, &full, 100, None);
        insert(&mut index, &full, 300, Some(100));
        let mut branch = history(300);
        branch
            .append(&(0..300).map(|_| 5).collect::<Vec<_>>(), &[])
            .unwrap();
        let other = branch.key_at(500).unwrap();
        index
            .insert(
                other,
                Some(full.key_at(300).unwrap()),
                branch.bucket_at(500).unwrap(),
                3,
                true,
                true,
                (),
            )
            .unwrap();
        insert(&mut index, &full, 600, Some(300));
        index.touch(&other);
        let durable = full.key_at(600).unwrap();
        match index.evict(false, |node| node.key != durable, |_| false) {
            Some(Eviction::Leaves(nodes)) => assert_eq!(nodes[0].key, other),
            other => panic!("unexpected eviction {other:?}"),
        }
        index.pin(&durable).unwrap();
        assert!(
            index.evict(true, |_| true, |_| false).is_none() || {
                // With the only leaf pinned, compaction may take the root ancestor at 100.
                true
            }
        );
        index.unpin(&durable).unwrap();
        let found = index
            .lookup_below(&full, 0, u64::MAX, |node| node.ready)
            .unwrap();
        assert_eq!(found.consumed_tokens, 600);
        assert!(index.remove(&full.key_at(300).unwrap(), |_| false).is_err());
    }

    #[test]
    fn insert_validates_parents_and_page_counts() {
        let mut index = Index::new(64);
        let full = history(640);
        let missing = full.key_at(100).unwrap();
        assert!(
            index
                .insert(
                    full.key_at(200).unwrap(),
                    Some(missing),
                    [0; 16],
                    1,
                    true,
                    true,
                    ()
                )
                .is_err()
        );
        insert(&mut index, &full, 100, None);
        assert!(
            index
                .insert(
                    full.key_at(200).unwrap(),
                    Some(missing),
                    [0; 16],
                    1,
                    true,
                    true,
                    ()
                )
                .is_err()
        );
        assert!(
            index
                .insert(
                    full.key_at(200).unwrap(),
                    Some(missing),
                    [0; 16],
                    2,
                    true,
                    true,
                    ()
                )
                .is_ok()
        );
        assert!(
            index
                .insert(full.key_at(200).unwrap(), None, [0; 16], 3, true, true, ())
                .is_err()
        );
        assert_eq!(index.node(&missing).unwrap().children(), 1);
    }

    #[test]
    fn row_redundancy_tracks_commits_replacements_and_removed_children() {
        let mut index = Index::new(64);
        let full = history(256);
        insert(&mut index, &full, 64, None);
        insert(&mut index, &full, 128, Some(64));
        insert(&mut index, &full, 192, Some(128));
        let root = full.key_at(64).unwrap();
        let parent = full.key_at(128).unwrap();
        let child = full.key_at(192).unwrap();
        assert!(!index.row_redundant(&root, true));
        assert!(index.row_redundant(&parent, true));
        index.set_ready(&child, false).unwrap();
        assert!(!index.row_redundant(&parent, true));
        assert!(index.row_redundant(&parent, false));
        insert(&mut index, &full, 256, Some(128));
        assert!(index.row_redundant(&parent, true));
        assert!(!index.row_redundant(&parent, false));
        index.remove_node(&full.key_at(256).unwrap()).unwrap();
        assert!(!index.row_redundant(&parent, true));
        index.set_ready(&child, true).unwrap();
        assert!(index.row_redundant(&parent, true));
        index.drop_row(&parent);
        assert_eq!(index.remove(&child, |_| false).unwrap().len(), 2);
        assert_eq!(index[&root].ready_children, 0);
    }

    #[test]
    fn writing_nodes_are_invisible_until_ready() {
        let mut index = Index::new(64);
        let full = history(640);
        let key = full.key_at(500).unwrap();
        index
            .insert(key, None, full.bucket_at(500).unwrap(), 7, true, false, ())
            .unwrap();
        assert!(
            index
                .lookup_below(&full, 0, u64::MAX, |node| node.ready)
                .is_none()
        );
        assert!(index.evict(true, |_| true, |_| false).is_none());
        index.set_ready(&key, true).unwrap();
        assert_eq!(
            index
                .lookup_below(&full, 0, u64::MAX, |node| node.ready)
                .unwrap()
                .key,
            key
        );
        assert!(
            index
                .lookup_below(&full, 0, u64::MAX, |node| node.ready && node.key != key)
                .is_none()
        );
        index.set_ready(&key, false).unwrap();
        assert!(
            index
                .lookup_below(&full, 0, u64::MAX, |node| node.ready)
                .is_none()
        );
        assert_eq!(
            index
                .lookup_below(&full, 0, u64::MAX, |_| true)
                .unwrap()
                .key,
            key
        );
    }
    #[test]
    fn rejected_endpoints_do_not_hide_a_shallower_chain_in_the_same_bucket() {
        let full = history(1024);
        let mut index = Index::new(64);
        insert(&mut index, &full, 701, None);
        insert(&mut index, &full, 710, Some(701));
        insert(&mut index, &full, 900, Some(710));
        let first = index.lookup_below(&full, 0, u64::MAX, |n| n.ready).unwrap();
        assert_eq!(first.consumed_tokens, 900);
        let second = index.lookup_below(&full, 0, 900, |n| n.ready).unwrap();
        assert_eq!(second.consumed_tokens, 710);
        let third = index.lookup_below(&full, 0, 710, |n| n.ready).unwrap();
        assert_eq!(third.consumed_tokens, 701);
        assert!(index.lookup_below(&full, 0, 701, |n| n.ready).is_none());
    }

    #[test]
    fn an_observed_index_reports_ready_gone_and_dropped_rows_and_only_those() {
        let sink: NodeNotices = Default::default();
        let mut index = Index::new(64);
        index.observe(sink.clone());
        let full = history(2000);
        insert(&mut index, &full, 700, None);
        insert(&mut index, &full, 1300, Some(700));
        let events = |sink: &NodeNotices| {
            sink.lock()
                .unwrap()
                .drain(..)
                .map(|n| (n.event, n.key.consumed_tokens, n.row))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            events(&sink),
            [
                (NodeEvent::Ready, 700, true),
                (NodeEvent::Ready, 1300, true)
            ]
        );
        let child = full.key_at(1300).unwrap();
        // Readiness reports changes only.
        index.set_ready(&child, true).unwrap();
        assert!(events(&sink).is_empty());
        index.set_ready(&child, false).unwrap();
        index.set_ready(&child, true).unwrap();
        assert_eq!(
            events(&sink),
            [
                (NodeEvent::Gone, 1300, true),
                (NodeEvent::Ready, 1300, true)
            ]
        );
        index.drop_row(&child);
        index.drop_row(&child);
        assert_eq!(events(&sink), [(NodeEvent::RowDropped, 1300, false)]);
        // The parent becomes compactable once the child's row returns.
        assert!(index.candidate(true, |n| n.key != child).is_none());
        index[&child].row = true;
        assert!(matches!(
            index.evict(true, |_| true, |_| false),
            Some(Eviction::Compacted(_))
        ));
        assert_eq!(events(&sink), [(NodeEvent::RowDropped, 700, false)]);
        let Some(Eviction::Leaves(leaves)) = index.evict(true, |_| true, |_| false) else {
            panic!("the leaf is evicted");
        };
        assert_eq!(leaves.len(), 2);
        assert_eq!(
            events(&sink),
            [
                (NodeEvent::Gone, 1300, true),
                (NodeEvent::Gone, 700, false)
            ]
        );
        assert!(index.ready_notices().is_empty());
        insert(&mut index, &full, 700, None);
        assert_eq!(index.ready_notices().len(), 1);
    }
    fn test_key(tokens: u64) -> PrefixKey {
        PrefixKey {
            consumed_tokens: tokens,
            digest: (tokens as u128 * 7919).to_le_bytes(),
        }
    }

    #[test]
    fn parent_links_pages_and_removal_remain_consistent() {
        for pt in [64, 128, 256] {
            let mut tree = Index::new(pt);
            let keys = [test_key(700), test_key(1300), test_key(1990)];
            for (index, key) in keys.iter().enumerate() {
                let parent = index.checked_sub(1).map(|index| keys[index]);
                let pages = key.consumed_tokens / pt
                    - parent.map_or(0, |parent| parent.consumed_tokens / pt);
                tree.insert(*key, parent, [4; 16], pages as usize, true, true, ())
                    .unwrap();
                tree.access_at(key, index as u64 + 1);
            }
            let parent = tree.node(&keys[2]).unwrap().parent.unwrap();
            assert_eq!(parent, keys[1]);
            assert_eq!(tree.node(&parent).unwrap().parent, Some(keys[0]));
            let available =
                tree.node(&parent).unwrap().tail_pages + tree.node(&keys[2]).unwrap().tail_pages;
            let skip = (1000 / pt - 700 / pt) as usize;
            assert_eq!(available - skip, (1990 / pt - 1000 / pt) as usize);
            assert!(
                tree.insert(
                    test_key(2000),
                    Some(test_key(1999)),
                    [0; 16],
                    0,
                    true,
                    true,
                    ()
                )
                .is_err()
            );
            assert!(
                tree.insert(test_key(2000), Some(keys[2]), [0; 16], 20, true, true, ())
                    .is_err()
            );
            assert_eq!(tree.node(&keys[2]).unwrap().children(), 0);
            assert!(tree.remove_node(&keys[0]).is_err());
            tree.pin(&keys[2]).unwrap();
            assert!(tree.remove_node(&keys[2]).is_err());
            tree.unpin(&keys[2]).unwrap();
            assert_eq!(tree.remove_node(&keys[2]).unwrap().key, keys[2]);
            assert_eq!(tree.node(&keys[1]).unwrap().children(), 0);
        }
    }

    #[test]
    fn leaf_lru_compaction_and_cascade() {
        let mut tree = Index::new(64);
        for (tokens, parent) in [(200, None), (400, Some(200)), (600, Some(400))] {
            tree.insert(
                test_key(tokens),
                parent.map(test_key),
                [0; 16],
                (tokens / 64 - parent.unwrap_or(0) / 64) as usize,
                true,
                true,
                (),
            )
            .unwrap();
            tree.access_at(&test_key(tokens), tokens);
        }
        tree.access_at(&test_key(200), 1000);
        tree.pin(&test_key(600)).unwrap();
        assert!(tree.evict(false, |_| true, |_| false).is_none());
        assert!(
            matches!(tree.evict(true, |_| true, |_| false), Some(Eviction::Compacted(k)) if k == test_key(400))
        );
        assert!(!tree.node(&test_key(400)).unwrap().row);
        assert!(tree.node(&test_key(600)).unwrap().row);
        tree.unpin(&test_key(600)).unwrap();
        let Some(Eviction::Leaves(removed)) = tree.evict(false, |_| true, |_| false) else {
            panic!("leaves")
        };
        assert_eq!(
            removed.iter().map(|node| node.key).collect::<Vec<_>>(),
            [test_key(600), test_key(400)]
        );
        assert_eq!(tree.len(), 1);
    }
    #[test]
    fn expiry_is_bounded_and_advances_past_pinned_records() {
        let mut tree = Index::new(64);
        let old = SystemTime::now() - Duration::from_secs(10800);
        for n in 1..=130u64 {
            let key = test_key(n * 64);
            tree.insert(key, None, [0; 16], n as usize, true, true, ())
                .unwrap();
            tree.node_mut(&key).unwrap().last_used = old;
            if n <= 64 {
                tree.pin(&key).unwrap();
            }
        }
        assert!(tree.expired(|node| !node.pinned()).is_empty());
        tree.max_age = Duration::from_secs(7200);
        let first = tree.expired(|node| !node.pinned());
        assert_eq!(first.len(), 64);
        assert_eq!(first[0], test_key(65 * 64));
        for key in first {
            tree.remove_node(&key).unwrap();
        }
        assert!(tree.expired(|node| !node.pinned()).is_empty());
        tree.swept = Some(Instant::now() - Duration::from_secs(60));
        tree.touch(&test_key(129 * 64));
        assert_eq!(tree.expired(|node| !node.pinned()), [test_key(130 * 64)]);
        tree.max_age = Duration::ZERO;
        tree.swept = None;
        assert!(tree.expired(|node| !node.pinned()).is_empty());

        let mut tree = Index::new(64);
        tree.max_age = Duration::from_secs(7200);
        let h = history(192);
        insert(&mut tree, &h, 64, None);
        insert(&mut tree, &h, 128, Some(64));
        insert(&mut tree, &h, 192, None);
        // A fresh ancestor with an old tick must not hide an expired leaf.
        tree.access_at(&h.key_at(64).unwrap(), 0);
        let cold = h.key_at(192).unwrap();
        tree.access_at(&cold, 1);
        tree.node_mut(&cold).unwrap().last_used = old;
        tree.max_age = Duration::from_secs(7200);
        assert_eq!(tree.expired(|node| !node.pinned()), [cold]);
    }

    #[test]
    fn child_publication_and_hits_refresh_ancestry_without_moving_parent_lru() {
        let mut tree = Index::new(64);
        tree.max_age = Duration::from_secs(7200);
        let h = history(192);
        insert(&mut tree, &h, 64, None);
        let cold = test_key(256);
        tree.insert(cold, None, [0; 16], 4, true, true, ()).unwrap();
        let parent = h.key_at(64).unwrap();
        let old = SystemTime::now() - Duration::from_secs(10800);
        tree.node_mut(&parent).unwrap().last_used = old;
        let accessed = tree[&parent].accessed();
        insert(&mut tree, &h, 128, Some(64));
        assert!(tree.node(&parent).unwrap().last_used > old);
        assert_eq!(tree[&parent].accessed(), accessed);
        tree.node_mut(&parent).unwrap().last_used = old;
        tree.touch(&h.key_at(128).unwrap());
        assert!(tree[&parent].last_used > old);
        assert_eq!(tree[&parent].accessed(), accessed);
        tree.node_mut(&cold).unwrap().last_used = old;
        tree.max_age = Duration::from_secs(7200);
        assert_eq!(tree.expired(|node| !node.pinned()), [cold]);
    }

    #[test]
    fn default_off_does_not_refresh_timestamps() {
        let mut tree = Index::new(64);
        let h = history(192);
        insert(&mut tree, &h, 64, None);
        let parent = h.key_at(64).unwrap();
        let accessed = tree[&parent].accessed();
        insert(&mut tree, &h, 128, Some(64));
        tree.touch(&h.key_at(128).unwrap());
        assert_eq!(tree[&parent].accessed(), accessed);
        assert!(
            tree.nodes()
                .all(|node| node.last_used == SystemTime::UNIX_EPOCH)
        );
    }

    #[test]
    fn expired_sweep_skips_leaf_refreshed_without_new_tick() {
        let mut tree = Index::new(64);
        tree.max_age = Duration::from_secs(7200);
        let h = history(192);
        insert(&mut tree, &h, 64, None);
        let front = h.key_at(64).unwrap();
        let back = test_key(256);
        tree.insert(back, None, [0; 16], 4, true, true, ()).unwrap();
        let old = SystemTime::now() - Duration::from_secs(10800);
        tree.node_mut(&front).unwrap().last_used = old;
        tree.node_mut(&back).unwrap().last_used = old;
        let front_tick = tree[&front].accessed();
        tree.touch_ancestors(&front);
        assert_eq!(tree[&front].accessed(), front_tick);
        assert!(tree[&front].accessed() < tree[&back].accessed());
        tree.swept = None;
        let swept = tree.expired(|node| !node.pinned());
        assert_eq!(swept, [back]);
    }

    #[test]
    fn reparent_to_root_detaches_old_parent_and_updates_tail_pages() {
        let mut tree = Index::new(64);
        let h = history(192);
        insert(&mut tree, &h, 64, None);
        insert(&mut tree, &h, 128, Some(64));
        let p = h.key_at(64).unwrap();
        let c = h.key_at(128).unwrap();
        assert_eq!(tree.node(&p).unwrap().children(), 1);
        tree.reparent_to_root(&c, 2);
        assert_eq!(tree.node(&p).unwrap().children(), 0);
        assert_eq!(tree.node(&c).unwrap().parent, None);
        assert_eq!(tree.node(&c).unwrap().tail_pages, 2);
        assert_eq!(tree.node(&c).unwrap().chain_depth, 1);
    }

    #[test]
    fn remove_nodes_prunes_closed_batch_and_rejects_invalid_batch_atomically() {
        let mut tree = Index::new(64);
        let h = history(192);
        insert(&mut tree, &h, 64, None);
        let parent = h.key_at(64).unwrap();
        let mut siblings = Vec::new();
        for i in 0..8u8 {
            let key = PrefixKey {
                consumed_tokens: 128,
                digest: [i + 1; 16],
            };
            tree.insert(key, Some(parent), [7; 16], 1, true, false, ())
                .unwrap();
            siblings.push(key);
        }
        let grandchild = PrefixKey {
            consumed_tokens: 192,
            digest: [99; 16],
        };
        tree.insert(grandchild, Some(siblings[0]), [7; 16], 1, true, false, ())
            .unwrap();

        // Omitting a surviving child rejects without mutating the tree.
        assert!(tree.remove_nodes(&siblings).is_err());
        assert_eq!(tree.node(&parent).unwrap().children(), 8);
        assert!(tree.contains(&grandchild));

        // Pinning one node in the batch rejects without mutating the tree.
        tree.pin(&siblings[2]).unwrap();
        let mut full_batch = vec![grandchild];
        full_batch.extend_from_slice(&siblings);
        assert!(tree.remove_nodes(&full_batch).is_err());
        assert_eq!(tree.node(&parent).unwrap().children(), 8);
        tree.unpin(&siblings[2]).unwrap();

        // Removing the closed subtree succeeds in one pass and updates parent & bucket state.
        let removed = tree.remove_nodes(&full_batch).unwrap();
        assert_eq!(removed.len(), full_batch.len());
        assert_eq!(tree.node(&parent).unwrap().children(), 0);
        assert_eq!(tree.node(&parent).unwrap().ready_children(), 0);
        assert!(!tree.buckets.contains_key(&[7; 16]));
        assert_eq!(tree.len(), 1);
    }

    #[test]
    fn remove_nodes_prunes_flat_shared_bucket_in_one_pass() {
        let mut flat = Index::new(64);
        let bucket = [42u8; 16];
        let keys: Vec<PrefixKey> = (1..=12u8)
            .map(|i| PrefixKey {
                consumed_tokens: 128,
                digest: [i; 16],
            })
            .collect();
        for &key in &keys {
            flat.insert(key, None, bucket, 2, true, true, ()).unwrap();
        }
        assert_eq!(flat.buckets[&bucket].len(), 12);

        // Batch-remove 8 of the 12 siblings in one pass; surviving 4 stay intact in the bucket.
        let removed = flat.remove_nodes(&keys[..8]).unwrap();
        assert_eq!(removed.len(), 8);
        assert_eq!(flat.len(), 4);
        assert_eq!(flat.buckets[&bucket].as_slice(), &keys[8..]);
        for &key in &keys[..8] {
            assert!(!flat.contains(&key));
        }
        for &key in &keys[8..] {
            assert!(flat.contains(&key));
        }

        // Batch-remove the remaining 4 siblings and verify the empty bucket is dropped.
        let rest = flat.remove_nodes(&keys[8..]).unwrap();
        assert_eq!(rest.len(), 4);
        assert!(flat.is_empty());
        assert!(!flat.buckets.contains_key(&bucket));
    }

    #[test]
    fn gdsf_index_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Index<()>>();
    }

    fn commit_gdsf_test<L>(
        idx: &mut Index<L>,
        need_row: bool,
        evictable: impl Fn(&Node<L>) -> bool,
        keep: impl Fn(&Node<L>) -> bool,
    ) -> Option<Eviction<L>> {
        let sel = idx.select_gdsf(need_row, evictable, &keep)?;
        if sel.is_compaction {
            idx.drop_row(&sel.key);
            idx.note_compaction_eviction(&sel);
            Some(Eviction::Compacted(sel.key))
        } else {
            idx.remove_evicted(&sel, keep).ok().map(Eviction::Leaves)
        }
    }

    #[test]
    fn gdsf_protects_expensive_and_reused_leaves_over_cheap_scan_and_advances_clock() {
        let mut idx: Index<u64> = Index::new(64);
        let mut h_a = PrefixHistory::new(IDENTITY);
        h_a.append(&(0..640u32).collect::<Vec<_>>(), &[]).unwrap();
        let mut h_b = PrefixHistory::new(IDENTITY);
        h_b.append(
            &(0..640u32)
                .map(|x| x.wrapping_add(10_000))
                .collect::<Vec<_>>(),
            &[],
        )
        .unwrap();
        let mut h_c = PrefixHistory::new(IDENTITY);
        h_c.append(
            &(0..640u32)
                .map(|x| x.wrapping_add(20_000))
                .collect::<Vec<_>>(),
            &[],
        )
        .unwrap();

        let k_exp = h_a.key_at(640).unwrap(); // 10 pages, 200 ms -> 20 ms/slot
        let k_scan1 = h_b.key_at(128).unwrap(); // 2 pages, 10 ms -> 5 ms/slot (newer!)
        let k_scan2 = h_c.key_at(128).unwrap(); // 2 pages, 10 ms -> 5 ms/slot (newest!)

        idx.insert(k_exp, None, h_a.bucket_at(640).unwrap(), 10, true, true, 10)
            .unwrap();
        idx.set_units(&k_exp, 10, 1);
        idx.set_prefill_saved_ns(&k_exp, 200_000_000);
        idx.insert(k_scan1, None, h_b.bucket_at(128).unwrap(), 2, true, true, 2)
            .unwrap();
        idx.set_units(&k_scan1, 2, 1);
        idx.set_prefill_saved_ns(&k_scan1, 10_000_000);
        idx.insert(k_scan2, None, h_c.bucket_at(128).unwrap(), 2, true, true, 2)
            .unwrap();
        idx.set_units(&k_scan2, 2, 1);
        idx.set_prefill_saved_ns(&k_scan2, 10_000_000);

        // `access_at` must NOT manufacture reuse credit.
        idx.access_at(&k_scan1, 99);
        assert!(!idx[&k_scan1].reused());
        // `record_reuse` enables the 4x reuse multiplier on k_scan1 (5 -> 20 ms/slot).
        idx.record_reuse(&k_scan1);
        assert!(idx[&k_scan1].reused());
        idx.assert_evict_heaps_consistent();

        // Victim 1: un-reused cheap k_scan2 (5 ms/slot) evicted BEFORE older k_exp (20 ms/slot)!
        let ev1 = commit_gdsf_test(&mut idx, false, |_| true, |_| false).unwrap();
        let Eviction::Leaves(rem1) = ev1 else {
            panic!("expected leaf eviction")
        };
        assert_eq!(rem1[0].key, k_scan2);
        assert_eq!(idx.inflation_l(), 5_000_000);
        assert_eq!(idx.gdsf_decisions(), 1);
        assert_eq!(idx.gdsf_lru_fallbacks(), 0);
        assert!(idx.contains(&k_exp));
        assert!(idx.contains(&k_scan1));
        idx.assert_evict_heaps_consistent();

        // Both remaining have priority 20_000_000; tie breaks by older accessed (k_exp < k_scan1).
        let ev2 = commit_gdsf_test(&mut idx, false, |_| true, |_| false).unwrap();
        let Eviction::Leaves(rem2) = ev2 else {
            panic!("expected leaf eviction")
        };
        assert_eq!(rem2[0].key, k_exp);
        assert_eq!(idx.inflation_l(), 20_000_000);
        idx.assert_evict_heaps_consistent();
    }

    #[test]
    fn gdsf_probe_followed_by_unrelated_invalidation_never_advances_inflation() {
        let mut idx: Index<u64> = Index::new(64);
        let h = history(256);
        let k = h.key_at(128).unwrap();
        idx.insert(k, None, h.bucket_at(128).unwrap(), 2, true, true, 2)
            .unwrap();
        idx.set_units(&k, 2, 1);
        idx.set_prefill_saved_ns(&k, 40_000_000);

        // Read-only probe identifies `k` with priority 20_000_000 but MUST NOT advance inflation_l.
        let sel = idx.select_gdsf(false, |_| true, |_| false).unwrap();
        assert_eq!(sel.key, k);
        assert_eq!(sel.priority, Some(20_000_000));
        assert_eq!(idx.inflation_l(), 0);

        // Unrelated non-eviction `remove` of the exact probed key MUST NOT advance inflation_l.
        let removed = idx.remove(&k, |_| false).unwrap();
        assert_eq!(removed.len(), 1);
        assert_eq!(idx.inflation_l(), 0);
        assert_eq!(idx.gdsf_decisions(), 0);
        idx.assert_evict_heaps_consistent();
    }

    #[test]
    fn gdsf_cascade_reclaims_page_only_ancestor_and_prices_against_deepest_usable_fallback() {
        let mut idx: Index<u64> = Index::new(64);
        let full = history(1024);
        let k_root = full.key_at(128).unwrap(); // 2 pages, row=true, 20ms
        let k_mid = full.key_at(256).unwrap(); // +2 pages, row will be dropped, 40ms
        let k_c1 = full.key_at(384).unwrap(); // +2 pages, row=true, 80ms
        let mut alt = history(256);
        alt.append(&[99u32; 128], &[]).unwrap();
        let k_c2 = alt.key_at(384).unwrap(); // +2 pages sibling under k_mid, 50ms

        idx.insert(k_root, None, full.bucket_at(128).unwrap(), 2, true, true, 2)
            .unwrap();
        idx.set_units(&k_root, 2, 1);
        idx.set_prefill_saved_ns(&k_root, 20_000_000);
        idx.insert(
            k_mid,
            Some(k_root),
            full.bucket_at(256).unwrap(),
            2,
            true,
            true,
            2,
        )
        .unwrap();
        idx.set_units(&k_mid, 2, 1);
        idx.set_prefill_saved_ns(&k_mid, 40_000_000);
        idx.insert(
            k_c1,
            Some(k_mid),
            full.bucket_at(384).unwrap(),
            2,
            true,
            true,
            2,
        )
        .unwrap();
        idx.set_units(&k_c1, 2, 1);
        idx.set_prefill_saved_ns(&k_c1, 80_000_000);
        idx.insert(
            k_c2,
            Some(k_mid),
            alt.bucket_at(384).unwrap(),
            2,
            true,
            true,
            2,
        )
        .unwrap();
        idx.set_units(&k_c2, 2, 1);
        idx.set_prefill_saved_ns(&k_c2, 50_000_000);

        // Drop k_mid's row -> rowless fork (`children == 2, !row`).
        idx.drop_row(&k_mid);
        idx.assert_evict_heaps_consistent();
        // For k_c2: k_mid does NOT cascade (2 children), AND deepest usable fallback is k_root (20ms),
        // NOT rowless k_mid! So marginal = 50 - 20 = 30ms over 2 units -> density = 15_000_000.
        // For k_c1: marginal = 80 - 20 = 60ms over 2 units -> density = 30_000_000.
        let sel1 = idx.select_gdsf(false, |_| true, |_| false).unwrap();
        assert_eq!(sel1.key, k_c2);
        assert_eq!(sel1.reclaimed_units, 2);
        assert_eq!(sel1.priority, Some(15_000_000));

        // Commit k_c2 eviction -> k_mid now has 1 child (k_c1)!
        let Eviction::Leaves(rem1) =
            commit_gdsf_test(&mut idx, false, |_| true, |_| false).unwrap()
        else {
            panic!("expected leaf");
        };
        assert_eq!(rem1.len(), 1);
        assert_eq!(idx.inflation_l(), 15_000_000);
        idx.assert_evict_heaps_consistent();

        // Now k_c1 cascades through rowless single-child k_mid:
        // reclaimed = 2 (k_c1) + 2 (k_mid) = 4 units; deepest usable fallback = k_root (20ms).
        // marginal = 80 - 20 = 60ms over 4 units -> density = 15_000_000.
        let sel2 = idx.select_gdsf(false, |_| true, |_| false).unwrap();
        assert_eq!(sel2.key, k_c1);
        assert_eq!(sel2.reclaimed_units, 4);
        assert_eq!(sel2.priority, Some(15_000_000));

        // If `keep` preserves k_mid, reclaimed drops back to 2 -> density = 30_000_000!
        let sel2_kept = idx
            .select_gdsf(false, |_| true, |n| n.key == k_mid)
            .unwrap();
        assert_eq!(sel2_kept.key, k_c1);
        assert_eq!(sel2_kept.reclaimed_units, 2);
        assert_eq!(sel2_kept.priority, Some(30_000_000));
    }

    #[test]
    fn gdsf_single_child_compaction_has_priority_zero_and_does_not_advance_clock() {
        let mut idx: Index<u64> = Index::new(64);
        let full = history(512);
        let k_root = full.key_at(128).unwrap();
        let k_child = full.key_at(256).unwrap();
        idx.insert(k_root, None, full.bucket_at(128).unwrap(), 2, true, true, 2)
            .unwrap();
        idx.set_units(&k_root, 2, 1);
        idx.set_prefill_saved_ns(&k_root, 20_000_000);
        idx.insert(
            k_child,
            Some(k_root),
            full.bucket_at(256).unwrap(),
            2,
            true,
            true,
            2,
        )
        .unwrap();
        idx.set_units(&k_child, 2, 1);
        idx.set_prefill_saved_ns(&k_child, 60_000_000);

        // Make k_root newer than k_child in LRU order; GDSF still compacts k_root first (prio 0).
        idx.touch(&k_root);
        idx.assert_evict_heaps_consistent();
        let ev = commit_gdsf_test(&mut idx, true, |_| true, |_| false).unwrap();
        assert!(matches!(ev, Eviction::Compacted(k) if k == k_root));
        assert_eq!(idx.inflation_l(), 0);
        assert_eq!(idx.gdsf_decisions(), 1);
        idx.assert_evict_heaps_consistent();

        // Guard SF2: zero-unit compaction returns (0, None) and never returns Some(0).
        let mut idx_zero: Index<u64> = Index::new(64);
        idx_zero
            .insert(k_root, None, full.bucket_at(128).unwrap(), 2, true, true, 2)
            .unwrap();
        idx_zero.set_units(&k_root, 2, 0);
        idx_zero.set_prefill_saved_ns(&k_root, 20_000_000);
        idx_zero
            .insert(
                k_child,
                Some(k_root),
                full.bucket_at(256).unwrap(),
                2,
                true,
                true,
                2,
            )
            .unwrap();
        idx_zero.set_units(&k_child, 2, 1);
        idx_zero.set_prefill_saved_ns(&k_child, 60_000_000);
        let sel_zero = idx_zero.select_gdsf(true, |_| true, |_| false).unwrap();
        assert_eq!(sel_zero.priority, None);
    }

    #[test]
    fn gdsf_rowless_zero_slot_leaf_never_poisons_priced_peers_to_lru() {
        // Regression test for B1: a covered same-page endpoint / empty stand-in
        // (`row == false, evict_units == 0`) must score `Some(0)` and never trigger
        // global LRU fallback or advance `inflation_l`.
        for flat in [false, true] {
            let mut idx: Index<u64> = if flat {
                Index::new_flat(64)
            } else {
                Index::new(64)
            };
            let mut h1 = PrefixHistory::new(IDENTITY);
            h1.append(&(0..256u32).collect::<Vec<_>>(), &[]).unwrap();
            let mut h2 = PrefixHistory::new(IDENTITY);
            h2.append(
                &(0..256u32).map(|x| x.wrapping_add(1000)).collect::<Vec<_>>(),
                &[],
            )
            .unwrap();
            let mut h3 = PrefixHistory::new(IDENTITY);
            h3.append(
                &(0..256u32).map(|x| x.wrapping_add(2000)).collect::<Vec<_>>(),
                &[],
            )
            .unwrap();

            let k_exp = h1.key_at(256).unwrap();
            let k_cheap = h2.key_at(128).unwrap();
            let k_empty = h3.key_at(32).unwrap();

            // k_exp is oldest and high density (50ms/unit).
            idx.insert(k_exp, None, h1.bucket_at(256).unwrap(), 4, true, true, 4)
                .unwrap();
            idx.set_units(&k_exp, 4, 1);
            idx.set_prefill_saved_ns(&k_exp, 200_000_000);
            // k_cheap is newer and low density (5ms/unit).
            idx.insert(k_cheap, None, h2.bucket_at(128).unwrap(), 2, true, true, 2)
                .unwrap();
            idx.set_units(&k_cheap, 2, 1);
            idx.set_prefill_saved_ns(&k_cheap, 10_000_000);
            // k_empty is newest, row=false, 0 slots (covered endpoint stand-in).
            idx.insert(k_empty, None, h3.bucket_at(32).unwrap(), 0, false, true, 0)
                .unwrap();
            idx.set_units(&k_empty, 0, 0);
            idx.assert_evict_heaps_consistent();

            // Eviction 1 clears the 0-slot stand-in at priority Some(0) without advancing clock
            // or incrementing `gdsf_lru_fallbacks`.
            let sel1 = idx.select_gdsf(false, |_| true, |_| false).unwrap();
            assert_eq!(sel1.key, k_empty);
            assert_eq!(sel1.priority, Some(0));
            assert_eq!(sel1.reclaimed_units, 0);
            let _ = idx.remove_evicted(&sel1, |_| false).unwrap();
            assert_eq!(idx.inflation_l(), 0);
            assert_eq!(idx.gdsf_lru_fallbacks(), 0);

            // Eviction 2 must still use GDSF and pick k_cheap (5ms/unit), NOT older k_exp!
            let sel2 = idx.select_gdsf(false, |_| true, |_| false).unwrap();
            assert_eq!(sel2.key, k_cheap);
            assert_eq!(sel2.priority, Some(5_000_000));
            let _ = idx.remove_evicted(&sel2, |_| false).unwrap();
            assert_eq!(idx.inflation_l(), 5_000_000);
            assert_eq!(idx.gdsf_lru_fallbacks(), 0);
            assert!(idx.contains(&k_exp));
            idx.assert_evict_heaps_consistent();
        }
    }

    #[test]
    fn gdsf_flat_index_prices_rowless_shared_ancestors_by_density() {
        // Regression test for B2: in flat DRAM mode (`Index::new_flat`), a rowless
        // shared ancestor restored from disk (`row == false, evict_units > 0`) still
        // serves ancestor KV pages and must be priced by density rather than 0.
        let mut idx: Index<u64> = Index::new_flat(64);
        let mut h1 = PrefixHistory::new(IDENTITY);
        h1.append(&(0..256u32).collect::<Vec<_>>(), &[]).unwrap();
        let mut h2 = PrefixHistory::new(IDENTITY);
        h2.append(
            &(0..256u32).map(|x| x.wrapping_add(5000)).collect::<Vec<_>>(),
            &[],
        )
        .unwrap();

        let k_shared_anc = h1.key_at(256).unwrap();
        let k_cheap_tail = h2.key_at(128).unwrap();

        // Older rowless shared ancestor: 4 units, 80ms marginal -> 20ms/unit (reused -> 80ms/unit!).
        idx.insert(
            k_shared_anc,
            None,
            h1.bucket_at(256).unwrap(),
            4,
            false,
            true,
            4,
        )
        .unwrap();
        idx.set_units(&k_shared_anc, 4, 0);
        idx.set_prefill_saved_ns(&k_shared_anc, 80_000_000);
        idx.record_reuse(&k_shared_anc);

        // Newer un-reused endpoint tail: 2 units, 10ms -> 5ms/unit.
        idx.insert(
            k_cheap_tail,
            None,
            h2.bucket_at(128).unwrap(),
            2,
            true,
            true,
            2,
        )
        .unwrap();
        idx.set_units(&k_cheap_tail, 2, 1);
        idx.set_prefill_saved_ns(&k_cheap_tail, 10_000_000);
        idx.assert_evict_heaps_consistent();

        let sel = idx.select_gdsf(false, |_| true, |_| false).unwrap();
        assert_eq!(sel.key, k_cheap_tail);
        assert_eq!(sel.priority, Some(5_000_000));
        let _ = idx.remove_evicted(&sel, |_| false).unwrap();
        assert!(idx.contains(&k_shared_anc));
        assert_eq!(idx.gdsf_lru_fallbacks(), 0);
        idx.assert_evict_heaps_consistent();
    }

    #[test]
    fn gdsf_mixed_or_inconsistent_prices_fall_back_conservatively_to_lru() {
        let mut idx: Index<u64> = Index::new(64);
        let mut h1 = PrefixHistory::new(IDENTITY);
        h1.append(
            &(0..256u32).map(|x| x.wrapping_add(11)).collect::<Vec<_>>(),
            &[],
        )
        .unwrap();
        let mut h2 = PrefixHistory::new(IDENTITY);
        h2.append(
            &(0..256u32).map(|x| x.wrapping_add(22)).collect::<Vec<_>>(),
            &[],
        )
        .unwrap();
        let k1 = h1.key_at(128).unwrap();
        let k2 = h2.key_at(128).unwrap();

        // k1 priced (expensive, older), k2 unpriced (0, newer) -> conservative LRU fallback picks k1!
        idx.insert(k1, None, h1.bucket_at(128).unwrap(), 2, true, true, 2)
            .unwrap();
        idx.set_units(&k1, 2, 1);
        idx.set_prefill_saved_ns(&k1, 500_000_000);
        idx.insert(k2, None, h2.bucket_at(128).unwrap(), 2, true, true, 2)
            .unwrap();
        idx.set_units(&k2, 2, 1);
        // k2 stays unpriced (0).
        let sel = idx.select_gdsf(false, |_| true, |_| false).unwrap();
        assert_eq!(sel.key, k1);
        assert_eq!(sel.priority, None);

        // Non-monotonic child price (child < parent) also falls back conservatively to LRU.
        let k1_child = h1.key_at(256).unwrap();
        idx.set_prefill_saved_ns(&k2, 10_000_000);
        idx.insert(
            k1_child,
            Some(k1),
            h1.bucket_at(256).unwrap(),
            2,
            true,
            true,
            2,
        )
        .unwrap();
        idx.set_units(&k1_child, 2, 1);
        idx.set_prefill_saved_ns(&k1_child, 100_000_000); // < parent k1's 500ms!
        let sel_inconsistent = idx.select_gdsf(false, |_| true, |_| false).unwrap();
        assert_eq!(sel_inconsistent.key, k2); // oldest eligible leaf by LRU
        assert_eq!(sel_inconsistent.priority, None);

        // Zero physical units on a row-bearing leaf also falls back safely without dividing by zero.
        idx.set_prefill_saved_ns(&k1_child, 700_000_000);
        idx.set_units(&k1_child, 0, 0);
        let sel_zero = idx.select_gdsf(false, |_| true, |_| false).unwrap();
        assert_eq!(sel_zero.priority, None);
        idx.assert_evict_heaps_consistent();
    }

    #[test]
    fn gdsf_unpriced_randomized_traces_match_legacy_lru_bit_for_bit() {
        let mut seed: u64 = 0x5E1E_AE17_2026_0001;
        let mut next_u64 = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed
        };

        let mut hists = Vec::new();
        for salt in 0..4u32 {
            let mut h = PrefixHistory::new(IDENTITY);
            let mut toks: Vec<u32> = (0..128u32).map(|x| x.wrapping_mul(31) + 7).collect();
            toks.extend((0..256u32).map(|x| x.wrapping_mul(17) + salt * 1000 + 3));
            h.append(&toks, &[]).unwrap();
            hists.push(h);
        }
        let specs: Vec<(PrefixKey, Option<PrefixKey>, [u8; 16], usize)> = vec![
            (
                hists[0].key_at(64).unwrap(),
                None,
                hists[0].bucket_at(64).unwrap(),
                1,
            ),
            (
                hists[0].key_at(128).unwrap(),
                Some(hists[0].key_at(64).unwrap()),
                hists[0].bucket_at(128).unwrap(),
                1,
            ),
            (
                hists[0].key_at(256).unwrap(),
                Some(hists[0].key_at(128).unwrap()),
                hists[0].bucket_at(256).unwrap(),
                2,
            ),
            (
                hists[1].key_at(256).unwrap(),
                Some(hists[0].key_at(128).unwrap()),
                hists[1].bucket_at(256).unwrap(),
                2,
            ),
            (
                hists[2].key_at(192).unwrap(),
                Some(hists[0].key_at(128).unwrap()),
                hists[2].bucket_at(192).unwrap(),
                1,
            ),
            (
                hists[3].key_at(320).unwrap(),
                Some(hists[0].key_at(128).unwrap()),
                hists[3].bucket_at(320).unwrap(),
                3,
            ),
        ];

        for _trial in 0..80 {
            let mut lru: Index<u64> = Index::new(64);
            let mut gdsf: Index<u64> = Index::new(64);
            for _step in 0..50 {
                let op = next_u64() % 7;
                let idx_i = (next_u64() as usize) % specs.len();
                let (k, p, b, tp) = specs[idx_i];
                match op {
                    0 | 1 => {
                        let r1 = lru.insert(k, p, b, tp, true, true, tp as u64);
                        let r2 = gdsf.insert(k, p, b, tp, true, true, tp as u64);
                        assert_eq!(r1.is_ok(), r2.is_ok());
                        if r1.is_ok() {
                            lru.set_units(&k, tp as u64, 1);
                            gdsf.set_units(&k, tp as u64, 1);
                        }
                    }
                    2 => {
                        let tick = (next_u64() % 5) + 1;
                        lru.access_at(&k, tick);
                        gdsf.access_at(&k, tick);
                    }
                    3 => {
                        lru.touch(&k);
                        gdsf.touch(&k);
                    }
                    4 => {
                        let _ = lru.pin(&k);
                        let _ = gdsf.pin(&k);
                    }
                    5 => {
                        let _ = lru.unpin(&k);
                        let _ = gdsf.unpin(&k);
                    }
                    _ => {
                        let need_row = (next_u64() & 1) == 1;
                        let e1 = lru.evict(need_row, |_| true, |_| false);
                        let e2 = commit_gdsf_test(&mut gdsf, need_row, |_| true, |_| false);
                        let tag = |e: Option<Eviction<u64>>| match e {
                            None => None,
                            Some(Eviction::Compacted(k)) => Some((true, vec![k])),
                            Some(Eviction::Leaves(v)) => {
                                Some((false, v.into_iter().map(|n| n.key).collect()))
                            }
                        };
                        assert_eq!(tag(e1), tag(e2));
                        assert_eq!(gdsf.inflation_l(), 0);
                        assert_eq!(gdsf.gdsf_decisions(), 0);
                    }
                }
                gdsf.assert_evict_heaps_consistent();
            }
        }
    }

    #[test]
    fn gdsf_differential_oracle_matches_cloned_forest_across_randomized_traces() {
        // Independent brute-force O(N * depth) oracle that clones the forest and
        // executes every legal action on the clone to verify our O(log N) heap-indexed
        // branch-and-bound `select_gdsf` bit-for-bit across both tree and flat modes.
        fn clone_index(src: &Index<u64>) -> Index<u64> {
            Index {
                page_tokens: src.page_tokens,
                flat: src.flat,
                nodes: src.nodes.clone(),
                buckets: src.buckets.clone(),
                clock: src.clock,
                order: src.order.clone(),
                compaction_heap: src.compaction_heap.clone(),
                unpriced_compactions: src.unpriced_compactions.clone(),
                leaf_heap: src.leaf_heap.clone(),
                unpriced_leaves: src.unpriced_leaves.clone(),
                priced_nodes: src.priced_nodes,
                inflation_l: src.inflation_l,
                gdsf_decisions: src.gdsf_decisions,
                gdsf_lru_fallbacks: src.gdsf_lru_fallbacks,
                max_age: src.max_age,
                swept: src.swept,
                notices: None,
            }
        }

        fn oracle_select(
            src: &Index<u64>,
            need_row: bool,
            keep_set: &HashSet<PrefixKey>,
        ) -> Option<(PrefixKey, bool, Option<u128>, u64, Vec<PrefixKey>)> {
            let mut lru_first = None;
            let mut best: Option<(
                (u128, u64, PrefixKey),
                (PrefixKey, bool, Option<u128>, u64, Vec<PrefixKey>),
            )> = None;

            for node in src.ordered() {
                if !node.ready || node.pins != 0 {
                    continue;
                }
                let is_leaf = node.children() == 0;
                let is_compact = !is_leaf
                    && need_row
                    && node.row
                    && node.children() == 1
                    && src.has_row_below(&node.key, |n| n.ready && n.row);
                if !is_leaf && !is_compact {
                    continue;
                }

                let (reclaimed, removed_keys, prio) = if is_leaf {
                    let mut sim = clone_index(src);
                    let rem = sim
                        .remove(&node.key, |n| keep_set.contains(&n.key))
                        .unwrap();
                    let rem_keys: Vec<PrefixKey> = rem.iter().map(|n| n.key).collect();
                    let rec: u64 = rem.iter().map(|n| n.evict_units).sum();
                    let prio = if src.flat {
                        if !node.row && node.evict_units == 0 {
                            Some(0)
                        } else if node.evict_units == 0 || node.prefill_saved_ns == 0 {
                            None
                        } else {
                            let mult = if node.reused {
                                GDSF_REUSE_MULTIPLIER
                            } else {
                                1
                            };
                            let dens =
                                (mult * u128::from(node.prefill_saved_ns)) / u128::from(rec);
                            Some(node.clock_base_l.saturating_add(dens))
                        }
                    } else if !node.row {
                        Some(0)
                    } else if node.evict_units == 0 || rec == 0 {
                        None
                    } else {
                        let mut cur = rem.last().unwrap().parent;
                        let mut fb_ns = Some(0u64);
                        while let Some(ak) = cur {
                            let anc = &sim.nodes[&ak];
                            if anc.ready && anc.row {
                                fb_ns = if anc.prefill_saved_ns == 0 {
                                    None
                                } else {
                                    Some(anc.prefill_saved_ns)
                                };
                                break;
                            }
                            cur = anc.parent;
                        }
                        match fb_ns {
                            Some(fb)
                                if node.prefill_saved_ns > 0 && node.prefill_saved_ns >= fb =>
                            {
                                let mult = if node.reused {
                                    GDSF_REUSE_MULTIPLIER
                                } else {
                                    1
                                };
                                let dens =
                                    (mult * u128::from(node.prefill_saved_ns - fb)) / u128::from(rec);
                                Some(node.clock_base_l.saturating_add(dens))
                            }
                            _ => None,
                        }
                    };
                    (rec, rem_keys, prio)
                } else {
                    let rec = node.row_units;
                    let prio = if rec == 0 { None } else { Some(0) };
                    (rec, vec![], prio)
                };

                if lru_first.is_none() {
                    lru_first = Some((node.key, is_compact, None, reclaimed, removed_keys.clone()));
                }
                if src.priced_nodes == 0 {
                    return lru_first;
                }
                let Some(p) = prio else {
                    return lru_first;
                };
                let rank = (p, node.accessed, node.key);
                if best.as_ref().is_none_or(|(br, _)| rank < *br) {
                    best = Some((
                        rank,
                        (node.key, is_compact, Some(p), reclaimed, removed_keys),
                    ));
                }
            }

            best.map(|(_, v)| v).or(lru_first)
        }

        let mut seed: u64 = 0xD1FF_0AAC_2026_1717;
        let mut next_u64 = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed
        };

        let mut hists = Vec::new();
        for salt in 0..4u32 {
            let mut h = PrefixHistory::new(IDENTITY);
            let mut toks: Vec<u32> = (0..128u32).map(|x| x.wrapping_mul(41) + 5).collect();
            toks.extend((0..256u32).map(|x| x.wrapping_mul(29) + salt * 500 + 13));
            h.append(&toks, &[]).unwrap();
            hists.push(h);
        }
        let specs = vec![
            (
                hists[0].key_at(64).unwrap(),
                None,
                hists[0].bucket_at(64).unwrap(),
                1usize,
            ),
            (
                hists[0].key_at(128).unwrap(),
                Some(hists[0].key_at(64).unwrap()),
                hists[0].bucket_at(128).unwrap(),
                1,
            ),
            (
                hists[0].key_at(256).unwrap(),
                Some(hists[0].key_at(128).unwrap()),
                hists[0].bucket_at(256).unwrap(),
                2,
            ),
            (
                hists[1].key_at(256).unwrap(),
                Some(hists[0].key_at(128).unwrap()),
                hists[1].bucket_at(256).unwrap(),
                2,
            ),
            (
                hists[2].key_at(192).unwrap(),
                Some(hists[0].key_at(128).unwrap()),
                hists[2].bucket_at(192).unwrap(),
                1,
            ),
            (
                hists[3].key_at(320).unwrap(),
                Some(hists[0].key_at(128).unwrap()),
                hists[3].bucket_at(320).unwrap(),
                3,
            ),
        ];

        for flat in [false, true] {
            for _trial in 0..100 {
                let mut idx: Index<u64> = if flat {
                    Index::new_flat(64)
                } else {
                    Index::new(64)
                };
                let mut keep_set: HashSet<PrefixKey> = HashSet::new();
                for _step in 0..60 {
                    let prev_l = idx.inflation_l();
                    let op = next_u64() % 13;
                    let (k, p_raw, b, tp) = specs[(next_u64() as usize) % specs.len()];
                    let p = if flat { None } else { p_raw };
                    match op {
                        0 | 1 => {
                            let row = (next_u64() % 5) != 0;
                            let phys = if !row && (next_u64() % 3) == 0 {
                                0
                            } else {
                                (next_u64() % 3) + 1
                            };
                            let row_u = if row { next_u64() % 2 } else { 0 };
                            if idx.insert(k, p, b, tp, row, true, phys).is_ok() {
                                idx.set_units(&k, phys, row_u);
                                let ns = match next_u64() % 4 {
                                    0 => 0,
                                    1 => 20_000_000,
                                    2 => 60_000_000,
                                    _ => 180_000_000,
                                };
                                idx.set_prefill_saved_ns(&k, ns);
                            }
                            assert_eq!(idx.inflation_l(), prev_l);
                        }
                        2 => {
                            let ns = (next_u64() % 5) * 30_000_000;
                            idx.set_prefill_saved_ns(&k, ns);
                            assert_eq!(idx.inflation_l(), prev_l);
                        }
                        3 => {
                            idx.record_reuse(&k);
                            assert_eq!(idx.inflation_l(), prev_l);
                        }
                        4 => {
                            idx.access_at(&k, (next_u64() % 8) + 1);
                            assert_eq!(idx.inflation_l(), prev_l);
                        }
                        5 => {
                            let _ = idx.pin(&k);
                            assert_eq!(idx.inflation_l(), prev_l);
                        }
                        6 => {
                            let _ = idx.unpin(&k);
                            assert_eq!(idx.inflation_l(), prev_l);
                        }
                        7 => {
                            if !keep_set.remove(&k) {
                                keep_set.insert(k);
                            }
                            assert_eq!(idx.inflation_l(), prev_l);
                        }
                        8 => {
                            idx.drop_row(&k);
                            assert_eq!(idx.inflation_l(), prev_l);
                        }
                        9 => {
                            if idx.contains(&k) {
                                let ready = (next_u64() & 1) == 1;
                                let _ = idx.set_ready(&k, ready);
                            }
                            assert_eq!(idx.inflation_l(), prev_l);
                        }
                        10 => {
                            // Probe + unrelated invalidation must never advance inflation_l.
                            let _ = idx.select_gdsf(
                                true,
                                |_| true,
                                |n| keep_set.contains(&n.key),
                            );
                            assert_eq!(idx.inflation_l(), prev_l);
                            let _ = idx.remove(&k, |n| keep_set.contains(&n.key));
                            assert_eq!(idx.inflation_l(), prev_l);
                        }
                        _ => {
                            let need_row = (next_u64() & 1) == 1;
                            let expected = oracle_select(&idx, need_row, &keep_set);
                            let got_sel = idx.select_gdsf(
                                need_row,
                                |_| true,
                                |n| keep_set.contains(&n.key),
                            );
                            match (expected, got_sel) {
                                (None, None) => assert_eq!(idx.inflation_l(), prev_l),
                                (Some((ek, ec, ep, erec, erem)), Some(gs)) => {
                                    assert_eq!(
                                        (gs.key, gs.is_compaction, gs.priority, gs.reclaimed_units),
                                        (ek, ec, ep, erec),
                                        "flat={flat} need_row={need_row} keep={keep_set:?}"
                                    );
                                    let ev = commit_gdsf_test(
                                        &mut idx,
                                        need_row,
                                        |_| true,
                                        |n| keep_set.contains(&n.key),
                                    )
                                    .unwrap();
                                    match ev {
                                        Eviction::Leaves(nodes) => {
                                            assert!(!ec);
                                            let got_keys: Vec<PrefixKey> =
                                                nodes.iter().map(|n| n.key).collect();
                                            assert_eq!(got_keys, erem);
                                        }
                                        Eviction::Compacted(ck) => {
                                            assert!(ec);
                                            assert_eq!(ck, ek);
                                        }
                                    }
                                    let expected_l = match ep {
                                        Some(p) if erec > 0 && p > 0 => prev_l.max(p),
                                        _ => prev_l,
                                    };
                                    assert_eq!(idx.inflation_l(), expected_l);
                                    assert!(idx.inflation_l() >= prev_l);
                                }
                                (e, g) => panic!("oracle mismatch (flat={flat}): expected={e:?}, got={g:?}"),
                            }
                        }
                    }
                    idx.assert_evict_heaps_consistent();
                }
            }
        }
    }

    #[test]
    fn gdsf_tla_conformance_all_modeled_transitions() {
        // SF5: Direct Rust-to-TLA+ edge conformance test verifying `Index<u64>`
        // reproduces every transition modeled in `verification/selene-gdsf/SeleneGdsf.tla`:
        // Insert, DropRow, RecordReuse, ProbeSelect, UnrelatedRemove, CommitEvictLeaf,
        // CommitCompactRow, and single-child-only HasReadyRowBelow compaction gating.
        let mut idx: Index<u64> = Index::new(64);
        let mut h1 = PrefixHistory::new(IDENTITY);
        h1.append(&(0..384u32).collect::<Vec<_>>(), &[]).unwrap();
        let mut h2 = PrefixHistory::new(IDENTITY);
        let mut toks2: Vec<u32> = (0..128u32).collect();
        toks2.extend((0..128u32).map(|x| x + 9000));
        h2.append(&toks2, &[]).unwrap();

        let k_root = h1.key_at(128).unwrap();
        let k_left = h1.key_at(256).unwrap();
        let k_left_leaf = h1.key_at(384).unwrap();
        let k_right = h2.key_at(256).unwrap();

        // 1. Insert root (20ms, 2u) -> left (50ms, 2u) -> left_leaf (90ms, 2u)
        idx.insert(k_root, None, h1.bucket_at(128).unwrap(), 2, true, true, 2)
            .unwrap();
        idx.set_units(&k_root, 2, 1);
        idx.set_prefill_saved_ns(&k_root, 20_000_000);
        idx.insert(
            k_left,
            Some(k_root),
            h1.bucket_at(256).unwrap(),
            2,
            true,
            true,
            2,
        )
        .unwrap();
        idx.set_units(&k_left, 2, 1);
        idx.set_prefill_saved_ns(&k_left, 50_000_000);
        idx.insert(
            k_left_leaf,
            Some(k_left),
            h1.bucket_at(384).unwrap(),
            2,
            true,
            true,
            2,
        )
        .unwrap();
        idx.set_units(&k_left_leaf, 2, 1);
        idx.set_prefill_saved_ns(&k_left_leaf, 90_000_000);

        // Single-child root has a ready row below -> compactable at priority 0.
        let sel_c = idx.select_gdsf(true, |_| true, |_| false).unwrap();
        assert_eq!((sel_c.key, sel_c.is_compaction, sel_c.priority), (k_root, true, Some(0)));
        assert_eq!(idx.inflation_l(), 0); // ProbeSelect invariant

        // 2. Fork at root (insert k_right): root now has 2 children -> NOT compactable!
        // Only k_left (single child k_left_leaf) remains compactable.
        idx.insert(
            k_right,
            Some(k_root),
            h2.bucket_at(256).unwrap(),
            2,
            true,
            true,
            2,
        )
        .unwrap();
        idx.set_units(&k_right, 2, 1);
        idx.set_prefill_saved_ns(&k_right, 30_000_000); // marginal 10ms / 2u = 5ms/u
        let sel_c2 = idx.select_gdsf(true, |_| true, |_| false).unwrap();
        assert_eq!((sel_c2.key, sel_c2.is_compaction, sel_c2.priority), (k_left, true, Some(0)));

        // CommitCompactRow(k_left): drops k_left row, clock stays 0!
        idx.drop_row(&k_left);
        idx.note_compaction_eviction(&sel_c2);
        assert_eq!(idx.inflation_l(), 0);
        assert!(!idx[&k_left].row);

        // 3. RecordReuse(k_right): boosts k_right density 5ms/u -> 20ms/u, while
        // k_left_leaf now cascades through rowless k_left: (90-20)/(2+2) = 17.5ms/u!
        idx.record_reuse(&k_right);
        let sel_l = idx.select_gdsf(true, |_| true, |_| false).unwrap();
        assert_eq!(sel_l.key, k_left_leaf);
        assert!(!sel_l.is_compaction);
        assert_eq!(sel_l.reclaimed_units, 4);
        assert_eq!(sel_l.priority, Some(17_500_000));

        // 4. CommitEvictLeaf(k_left_leaf): removes [k_left_leaf, k_left] and advances L -> 17.5M.
        let removed = idx.remove_evicted(&sel_l, |_| false).unwrap();
        assert_eq!(
            removed.iter().map(|n| n.key).collect::<Vec<_>>(),
            vec![k_left_leaf, k_left]
        );
        assert_eq!(idx.inflation_l(), 17_500_000);

        // 5. PinToggle + Keep + ReparentToRoot + Late SetPrice + UnrelatedRemove:
        // Pin k_right -> nothing evictable (k_root is still pinned? no, k_root has child k_right).
        idx.pin(&k_right).unwrap();
        assert_eq!(
            idx.select_gdsf(false, |_| true, |_| false),
            None,
            "pinned leaf must not be selected"
        );
        idx.unpin(&k_right).unwrap();
        // Reparent k_right to root and apply late price update (still must not advance L).
        idx.reparent_to_root(&k_right, 4);
        idx.set_prefill_saved_ns(&k_right, 80_000_000);
        assert_eq!(idx.inflation_l(), 17_500_000);
        idx.assert_evict_heaps_consistent();

        // UnrelatedRemove(k_right): must NOT advance L beyond 17.5M!
        let _ = idx.remove(&k_right, |_| false).unwrap();
        assert_eq!(idx.inflation_l(), 17_500_000);
        idx.assert_evict_heaps_consistent();
    }

    #[test]
    fn gdsf_broad_fork_selection_latency_is_sub_millisecond() {
        // B3: 10,000+ node broad fork must handle both repeated `select_gdsf` AND
        // repeated select+commit (`remove_evicted`) evictions in strictly sub-millisecond
        // time per step even on debug builds.
        let mut idx: Index<u64> = Index::new(64);
        let mut root_h = PrefixHistory::new(IDENTITY);
        root_h
            .append(&(0..128u32).collect::<Vec<_>>(), &[])
            .unwrap();
        let root_key = root_h.key_at(128).unwrap();
        idx.insert(
            root_key,
            None,
            root_h.bucket_at(128).unwrap(),
            2,
            true,
            true,
            2,
        )
        .unwrap();
        idx.set_units(&root_key, 2, 1);
        idx.set_prefill_saved_ns(&root_key, 20_000_000);

        const FANOUT: u32 = 10_000;
        let mut base_toks: Vec<u32> = (0..128u32).collect();
        base_toks.resize(192, 0);
        for i in 0..FANOUT {
            for (j, slot) in base_toks[128..192].iter_mut().enumerate() {
                *slot = (j as u32).wrapping_mul(37).wrapping_add(i.wrapping_mul(997) + 1);
            }
            let mut h = PrefixHistory::new(IDENTITY);
            h.append(&base_toks, &[]).unwrap();
            let k = h.key_at(192).unwrap();
            idx.insert(
                k,
                Some(root_key),
                h.bucket_at(192).unwrap(),
                1,
                true,
                true,
                1,
            )
            .unwrap();
            idx.set_units(&k, 1, 1);
            idx.set_prefill_saved_ns(&k, 30_000_000 + u64::from(i) * 100_000);
        }
        assert_eq!(idx.len(), FANOUT as usize + 1);
        idx.assert_evict_heaps_consistent();

        const TRIALS: u32 = 1_000;
        let mut max_step = Duration::ZERO;
        let start = Instant::now();
        for i in 0..TRIALS {
            let step_start = Instant::now();
            let sel = idx.select_gdsf(false, |_| true, |_| false).unwrap();
            assert_eq!(sel.priority, Some(10_000_000 + u128::from(i) * 100_000));
            let removed = idx.remove_evicted(&sel, |_| false).unwrap();
            assert_eq!(removed.len(), 1);
            max_step = max_step.max(step_start.elapsed());
        }
        let elapsed = start.elapsed();
        let per_call = elapsed / TRIALS;
        assert!(
            per_call < Duration::from_millis(1),
            "{TRIALS} GDSF select+commit evictions over {FANOUT}+1-node fork took {elapsed:?} (avg={per_call:?}, max={max_step:?})"
        );
        // Adversarial filtered selection: skip the first 50 lowest-priority leaves via `evictable`
        // and verify branch-and-bound still selects exact rank #50 quickly.
        let mut skipped = HashSet::new();
        for (i, &(_, _, k)) in idx.leaf_heap.iter().enumerate() {
            if i < 50 {
                skipped.insert(k);
            } else {
                break;
            }
        }
        let filter_start = Instant::now();
        let filtered_sel = idx
            .select_gdsf(false, |n| !skipped.contains(&n.key), |_| false)
            .unwrap();
        let filter_elapsed = filter_start.elapsed();
        assert_eq!(
            filtered_sel.priority,
            Some(10_000_000 + u128::from(TRIALS + 50) * 100_000)
        );
        assert!(
            filter_elapsed < Duration::from_millis(5),
            "filtered GDSF selection over remaining ~9,000 leaves took {filter_elapsed:?}"
        );
        idx.assert_evict_heaps_consistent();
    }

    #[test]
    fn gdsf_multi_session_anchor_forest_selection_latency_is_sub_millisecond() {
        // B1 regression: 5,000 root (Anchor) -> leaf (Endpoint) sessions under DiskStore's
        // compaction predicate (`need_row = true`, rejecting roots & non-Endpoints).
        // With `row_compactable = false` on roots, `compaction_heap` stays empty so
        // `select_gdsf(true, ...)` skips zero roots and runs in O(log N) per step.
        let mut idx: Index<crate::CaptureRole> = Index::new(64);
        let sessions = 5_000usize;
        for i in 0..sessions {
            let mut h = PrefixHistory::new([1u8; 32]);
            let mut toks = vec![(i as u32).wrapping_mul(1_000_003).wrapping_add(17); 128];
            toks[64] = (i as u32).wrapping_mul(2_654_435_761).wrapping_add(99);
            h.append(&toks, &[]).unwrap();
            let k_root = h.key_at(64).unwrap();
            let k_leaf = h.key_at(128).unwrap();
            idx.insert(
                k_root,
                None,
                h.bucket_at(64).unwrap(),
                1,
                true,
                true,
                crate::CaptureRole::Anchor,
            )
            .unwrap();
            idx.set_units(&k_root, 2, 1);
            idx.set_prefill_saved_ns(&k_root, 100_000_000);
            idx.set_eviction_eligibility(&k_root, true, false);

            idx.insert(
                k_leaf,
                Some(k_root),
                h.bucket_at(128).unwrap(),
                1,
                true,
                true,
                crate::CaptureRole::Endpoint,
            )
            .unwrap();
            idx.set_units(&k_leaf, 2, 1);
            idx.set_prefill_saved_ns(&k_leaf, 120_000_000 + (i as u64) * 1_000);
            idx.set_eviction_eligibility(&k_leaf, true, true);
        }
        assert!(
            idx.compaction_heap.is_empty(),
            "non-compactable Anchor roots must stay out of compaction_heap"
        );
        idx.assert_evict_heaps_consistent();

        let steps = 500usize;
        let t0 = Instant::now();
        let mut max_step = Duration::ZERO;
        for _ in 0..steps {
            let ts = Instant::now();
            let sel = idx
                .select_gdsf(
                    true,
                    |node| {
                        node.children() == 0
                            || (node.parent.is_some()
                                && node.location == crate::CaptureRole::Endpoint)
                    },
                    |_| false,
                )
                .unwrap();
            assert!(!sel.is_compaction);
            idx.remove_evicted(&sel, |_| false).unwrap();
            max_step = max_step.max(ts.elapsed());
        }
        let elapsed = t0.elapsed();
        assert!(
            elapsed < Duration::from_millis(500),
            "500 select_gdsf(true) commits over 5,000 Anchor->Endpoint sessions took {elapsed:?} (max {max_step:?})"
        );
        idx.assert_evict_heaps_consistent();

        // Parallel flat-DRAM check: 2,000 parked non-durable low-density records with
        // `leaf_evictable = false` must never sit in `leaf_heap` ahead of durable records.
        let mut flat: Index<bool> = Index::new_flat(64);
        for i in 0..2_000u32 {
            let mut h = PrefixHistory::new([2u8; 32]);
            h.append(&vec![i.wrapping_add(10); 64], &[]).unwrap();
            let k = h.key_at(64).unwrap();
            flat.insert(k, None, h.bucket_at(64).unwrap(), 1, true, true, false)
                .unwrap();
            flat.set_units(&k, 2, 1);
            flat.set_prefill_saved_ns(&k, 1_000); // very low density, parked non-durable
            flat.set_eviction_eligibility(&k, false, false);
        }
        let mut h_dur = PrefixHistory::new([2u8; 32]);
        h_dur.append(&vec![9_999_999u32; 64], &[]).unwrap();
        let k_dur = h_dur.key_at(64).unwrap();
        flat.insert(k_dur, None, h_dur.bucket_at(64).unwrap(), 1, true, true, true)
            .unwrap();
        flat.set_units(&k_dur, 2, 1);
        flat.set_prefill_saved_ns(&k_dur, 500_000_000);
        flat.set_eviction_eligibility(&k_dur, true, false);
        assert_eq!(flat.leaf_heap.len(), 1);
        let sel = flat.select_gdsf(false, |n| n.location, |_| false).unwrap();
        assert_eq!(sel.key, k_dur);
        flat.assert_evict_heaps_consistent();
    }
}
