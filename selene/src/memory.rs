/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Records retained in registered host memory.
//!
//! A record holds a checkpoint's pages and row pieces in a shared [`SlabPool`].
//! `store` allocates slots, evicting under the tree policy of the
//! [`Index`] when the pool is full, and copies the published GPU checkpoint out
//! through the shared [`PageCopier`](super::PageCopier) in windows of at most
//! [`WINDOW_PAGES`] pages; the record stays resident until evicted. `fetch`
//! copies a looked-up chain of resident records back into the ids a ticket
//! names. At most [`IN_FLIGHT_WINDOWS`] windows of one record are submitted at
//! a time; the rest wait in the store and follow as replies arrive.
//!
//! A checkpoint whose parent's copy-out is still in flight is held back until
//! that copy-out finishes, then stored as the parent's child, or as a root
//! record holding its whole chain when the parent's copy-out failed. A
//! held-back checkpoint that cannot start reports Deferred and releases
//! the checkpoints held back behind it the same way. Index edges therefore
//! only ever point at ready records, so a failed copy-out can always remove
//! its node, and a parent is pinned while its child's slots are allocated so
//! eviction cannot remove the record the child extends.
//!
//! Restores are submitted before copy-outs whenever the queue has room, and
//! `close` waits up to [`CLOSE_TIMEOUT`] for transfers in progress before
//! stopping the threads.
//!
//! Inside a composite store the memory index holds no tree: every node is a
//! root whose slots hold only the checkpoint's tail pages, the disk index
//! supplies chains, and `fetch_chain` reads page counts from the slots. Such a
//! store answers no lookups of its own.

#[cfg(feature = "codec")]
use std::sync::{Condvar, Mutex, mpsc};
use std::{
    collections::{BTreeMap, HashMap, HashSet, VecDeque},
    sync::{Arc, PoisonError},
    time::{Duration, Instant},
};

use crate::levels::Rate;
use crate::{
    CheckpointId, Error, ExportRefusal, History, PageId, PrefixKey, Result, StateSlotId,
    index::{NodeEvent, NodeNotice},
    pool::{
        Announcer, HostPin, IndexEntry, MemoryPin, Releases, Tier as PoolTier, TierView,
        engine::hostfill::HostFiller,
        pins::{MemorySpan, host_chain_kept},
        tiers::{HashJob, RecordSums},
    },
};

#[cfg(test)]
use super::INITIAL_MEMORY_RATE;
use super::{
    HostHit, HostStore, InboundTicket, JobId, Layout, PublishedCheckpoint, Retirement, Retiring,
    StoreEvent, StoreOutcome, StoreReason, StoreStats, Tier,
    copier::{CLOSE_TIMEOUT, Direction, Job, Reply, SharedCopier},
    geometry::invalid,
    index::{Index, Match, Node},
    slab::{SlabPool, Slot, WINDOW_PAGES},
};

/// Windows of one record submitted to the transfer threads at a time.
pub const IN_FLIGHT_WINDOWS: usize = crate::shared::WINDOW_CREDITS as usize;

/// Default minimum sanity floor for local pinned DRAM restore bandwidth (4.0 GB/s).
/// Prevents transient CopyEngineGate / queue-wait stalls from hallucinating MB/s DRAM
/// rates and rejecting valid local DRAM restores (`cost_rejected`). Overridable via
/// `FLARE_SELENE_DRAM_MIN_RATE_GBS` (set `0` to disable).
pub const DEFAULT_DRAM_MIN_RATE_BYTES_PER_SEC: f64 = 4.0e9;

pub(crate) fn configured_dram_min_rate_bytes_per_sec() -> f64 {
    if let Ok(raw) = std::env::var("FLARE_SELENE_DRAM_MIN_RATE_GBS")
        && let Ok(gbs) = raw.trim().parse::<f64>()
        && gbs.is_finite()
        && gbs >= 0.0
    {
        return gbs * 1.0e9;
    }
    DEFAULT_DRAM_MIN_RATE_BYTES_PER_SEC
}

fn env_dram_min_rate_bytes_per_sec() -> Option<f64> {
    let raw = std::env::var("FLARE_SELENE_DRAM_MIN_RATE_GBS").ok()?;
    let gbs = raw.trim().parse::<f64>().ok()?;
    (gbs.is_finite() && gbs >= 0.0).then_some(gbs * 1.0e9)
}

/// Compact packed unit directory stored tightly inside a [`MemoryRecord`]'s slabs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedMemory {
    pub first_page: u64,
    pub page_count: usize,
    pub pages: Vec<(crate::shared::wire::PackedUnit, usize)>,
    pub row: Option<Vec<(crate::shared::wire::PackedUnit, usize)>>,
}

impl PackedMemory {
    pub fn stored_bytes(&self, row: bool) -> u64 {
        let pages: u64 = self.pages.iter().map(|(u, _)| u.stored_length).sum();
        let row_bytes: u64 = if row {
            self.row
                .as_ref()
                .map_or(0, |r| r.iter().map(|(u, _)| u.stored_length).sum())
        } else {
            0
        };
        pages + row_bytes
    }

    pub fn required_profiles(&self, row: bool) -> Vec<Vec<u8>> {
        let row_units = if row {
            self.row.as_deref().unwrap_or(&[])
        } else {
            &[]
        };
        let mut profiles: Vec<Vec<u8>> = self
            .pages
            .iter()
            .chain(row_units)
            .filter(|(u, _)| {
                u.representation
                    == crate::shared::wire::packed_unit::Representation::Packet as i32
            })
            .map(|(u, _)| u.profile.clone())
            .collect();
        profiles.sort_unstable();
        profiles.dedup();
        profiles
    }
}

/// Map byte range `[offset..offset + len)` across `slab_addrs` into contiguous `(addr, len)` spans.
pub(crate) fn slab_spans(
    slab_addrs: &[usize],
    slab_bytes: usize,
    mut offset: usize,
    mut len: usize,
) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    while len > 0 {
        let idx = offset / slab_bytes;
        let within = offset % slab_bytes;
        let take = len.min(slab_bytes - within);
        out.push((slab_addrs[idx] + within, take));
        offset += take;
        len -= take;
    }
    out
}

/// Copy `dst.len()` bytes starting at `offset` out of pinned slabs.
pub(crate) fn read_from_slabs(
    slab_addrs: &[usize],
    slab_bytes: usize,
    offset: usize,
    dst: &mut [u8],
) {
    let mut pos = 0usize;
    for (addr, len) in slab_spans(slab_addrs, slab_bytes, offset, dst.len()) {
        // SAFETY: the caller holds a pin on the record's slabs.
        let src = unsafe { std::slice::from_raw_parts(addr as *const u8, len) };
        dst[pos..pos + len].copy_from_slice(src);
        pos += len;
    }
}

/// Write packed units sequentially from offset 0 into `slab_addrs`, returning
/// `(directory, slabs_kept)`. Callers pass `parallel = false` while holding the
/// pool handle on the store thread and `parallel = true` on the background host-codec
/// worker thread.
///
/// # Safety
/// The caller must hold exclusive ownership of `slab_addrs` (an unpublished, pinned
/// record) and have finished any reads from those slabs.
unsafe fn write_packed_into_slabs(
    slab_addrs: &[usize],
    slab_bytes: usize,
    items: &[(&crate::shared::wire::PackedUnit, &[u8])],
    parallel: bool,
) -> (Vec<(crate::shared::wire::PackedUnit, usize)>, usize) {
    let mut dir = Vec::with_capacity(items.len());
    let mut writes = Vec::with_capacity(items.len());
    let mut offset = 0usize;
    for &(unit, bytes) in items {
        dir.push((unit.clone(), offset));
        writes.push((offset, bytes));
        offset += bytes.len();
    }
    #[cfg(feature = "codec")]
    if parallel {
        use rayon::prelude::*;
        writes.par_iter().for_each(|&(start, bytes)| {
            // SAFETY: exclusive ownership guaranteed by caller; each unit writes
            // a strictly disjoint byte range inside `slab_addrs[..keep]`.
            unsafe {
                crate::codec_copy::write_to_slabs(slab_addrs, slab_bytes, start, bytes);
            }
        });
        return (dir, offset.div_ceil(slab_bytes));
    }
    #[cfg(not(feature = "codec"))]
    let _ = parallel;
    for &(start, bytes) in &writes {
        // SAFETY: exclusive ownership guaranteed by caller.
        unsafe {
            crate::codec_copy::write_to_slabs(slab_addrs, slab_bytes, start, bytes);
        }
    }
    let keep = offset.div_ceil(slab_bytes);
    (dir, keep)
}

fn pack_slices_into_slabs(
    pool: &SlabPool,
    slots: &mut Vec<Slot>,
    items: &[(&crate::shared::wire::PackedUnit, &[u8])],
) -> Vec<(crate::shared::wire::PackedUnit, usize)> {
    let addrs: Vec<usize> = slots.iter().map(|&s| pool.slot_address(s)).collect();
    // SAFETY: this unpublished record exclusively owns these slots.
    let (dir, keep) = unsafe { write_packed_into_slabs(&addrs, pool.page_bytes(), items, false) };
    if keep < slots.len() {
        pool.release(slots.drain(keep..));
    }
    dir
}

/// Slabs holding one record. `durable` is set by the composite once the disk
/// copy is complete; a standalone memory store treats every record as durable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryRecord {
    pub capture_role: crate::CaptureRole,
    pub pages: Vec<Slot>,
    pub row: Option<Vec<Slot>>,
    pub durable: bool,
    pub replication: crate::record::Replication,
    pub packed: Option<Arc<PackedMemory>>,
    pub(crate) drain_skip_counted: bool,
}

impl MemoryRecord {
    pub(crate) fn page_count(&self) -> usize {
        self.packed
            .as_ref()
            .map_or(self.pages.len(), |p| p.page_count)
    }

    pub(crate) fn slots(&self) -> usize {
        self.pages.chunk_by(|a, b| a == b).count() + self.row.as_ref().map_or(0, Vec::len)
    }

    pub(crate) fn page_addresses(
        &self,
        pool: &SlabPool,
        layout: &Layout,
        skip: usize,
    ) -> Vec<usize> {
        let page_bytes = if self.replication.pages {
            layout.page_share(0) as usize
        } else {
            pool.page_bytes()
        };
        self.pages[skip..]
            .iter()
            .enumerate()
            .map(|(i, slot)| pool.slot_address(*slot) + (i + skip) * page_bytes % pool.page_bytes())
            .collect()
    }
}

/// Windows of one record: those not yet submitted and the count in flight.
/// After a failed window the remaining windows are dropped, so the record
/// completes once its submitted windows have replied.
#[derive(Debug)]
struct Pending {
    queued: VecDeque<Job>,
    in_flight: usize,
    bytes: u64,
    error: Option<Error>,
}

impl Pending {
    fn new(queued: VecDeque<Job>) -> Self {
        Self {
            queued,
            in_flight: 0,
            bytes: 0,
            error: None,
        }
    }

    /// Submit queued windows until [`IN_FLIGHT_WINDOWS`] are in flight. A
    /// refused window stays at the front of the queue and its error is
    /// returned; the windows accepted before it count as in flight.
    fn pump(&mut self, submit: &mut impl FnMut(Job) -> Result<()>) -> Option<Error> {
        while self.error.is_none() && self.in_flight < IN_FLIGHT_WINDOWS {
            let Some(job) = self.queued.front() else {
                break;
            };
            if let Err(error) = submit(job.clone()) {
                return Some(error);
            }
            self.queued.pop_front();
            self.in_flight += 1;
        }
        None
    }

    fn absorb(&mut self, reply: Reply) {
        self.in_flight = self.in_flight.saturating_sub(1);
        self.bytes += reply.bytes;
        if let Err(error) = reply.result {
            self.fail(error);
        }
    }

    fn fail(&mut self, error: Error) {
        self.error.get_or_insert(error);
        self.queued.clear();
    }

    fn done(&self) -> bool {
        self.in_flight == 0 && self.queued.is_empty()
    }
}

#[derive(Debug)]
struct Outbound {
    refill: bool,
    checkpoint: CheckpointId,
    key: PrefixKey,
    first_page: u64,
    tail_pages: usize,
    captures: Vec<Arc<crate::codec_copy::CaptureWindow>>,
    pending: Pending,
}

#[derive(Debug)]
struct Inbound {
    key: PrefixKey,
    /// Chain nodes pinned for the transfer, ascending.
    nodes: Vec<PrefixKey>,
    /// Tokens the restore saves over recomputation.
    tokens: u64,
    /// KV pages transferred by this restore (`0` for a row-only restore).
    pages: usize,
    pending: Pending,
}

/// Shape and role acknowledged by the pool manager when a DRAM record completed
/// handover. Proves only that the local copy is safe to discard locally without
/// another pool put while its local state stays within this acknowledged shape
/// and role; it does not guarantee the manager still retains the record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PoolHandover {
    capture_role: crate::CaptureRole,
    row: bool,
    forked: bool,
    descendant_row: bool,
}

/// Cached top-down pool eligibility state for one indexed record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PoolCoverage {
    /// Whether this node is eligible for pool spill (standalone or fork-dedup).
    eligible: bool,
    /// Covered pages propagated to children (`self_pages` when persisted or
    /// eligible, otherwise the nearest pool-anchor ancestor's pages).
    covered_pages: u64,
    /// Whether this node or an ancestor carries a row or is already persisted in
    /// the pool, so a cold manager can anchor a put chain at or above it.
    has_row_ancestor: bool,
}

/// The store's bookkeeping: the index, the pool, the per-record transfer
/// state, and the counters. It submits windows through a caller-supplied
/// function, so it is exercised without transfer threads.
struct Core {
    index: Index<MemoryRecord>,
    pool: SlabPool,
    /// Ready, unpinned, durable slots eligible for local eviction.
    clean_slots: usize,
    /// Clean slots whose subtrees contain no un-evictable descendants (maintained when `!flat && spill`).
    reclaimable_clean_slots: usize,
    /// Per-node count of direct children whose subtree contains a `!locally_evictable` node
    /// (maintained when `!flat && spill`; empty otherwise).
    blocked_children: HashMap<PrefixKey, u32>,
    layout: Arc<Layout>,
    identity: [u8; 32],
    /// Every node is a root; the composite's disk index owns the tree.
    flat: bool,
    /// Pool-only capture buffer: drop moved records immediately after handover.
    pass_through: bool,
    /// Shutdown drain is active: push all unpersisted records without re-offering clean copies.
    draining: bool,
    pack_shares: bool,
    codec_enabled: bool,
    async_host_codec: bool,
    compressing: HashSet<PrefixKey>,
    pending_compress: VecDeque<CompressTask>,
    outbound: BTreeMap<JobId, Outbound>,
    inbound: BTreeMap<JobId, Inbound>,
    /// Publications waiting for the copy-out of the named parent key.
    deferred: Vec<(PrefixKey, PublishedCheckpoint)>,
    stats: StoreStats,
    outbound_rate: Rate,
    inbound_rate: Rate,
    active_inbound_rate: Rate,
    dram_min_rate: f64,
    next_job: u64,
    /// Eviction hands records to the pool's manager instead of dropping them.
    spill: bool,
    /// Records chosen for the manager and not yet taken by the pool store.
    retiring: Vec<Retiring>,
    /// Records held until their moves end, with their slot counts.
    held: HashMap<PrefixKey, usize>,
    /// Records whose moves ended and that leave once nothing reads them.
    finishing: Vec<PrefixKey>,
    /// Parents whose committed child made their row redundant, waiting for pins.
    thinning: HashSet<PrefixKey>,
    /// Checksum-backed holdings announced to the pool.
    announced: std::collections::HashSet<PrefixKey>,
    /// Announced records whose current local shape and role were acknowledged by
    /// the pool manager and are retained as cheaply-evictable clean L1 copies.
    persisted_in_pool: HashMap<PrefixKey, PoolHandover>,
    /// Pool spill destination level and measured restore rate when attached to a pool.
    pool_spill_policy: Option<crate::store::PoolSpillPolicy>,
    /// Per-node top-down pool coverage and spill eligibility (populated iff `pool_spill_policy.is_some()`).
    pool_coverage: HashMap<PrefixKey, PoolCoverage>,
    /// Keys evicted from a flat memory store since the last `take_evicted` call.
    evicted: Vec<PrefixKey>,
}

/// Where a standalone store puts a publication, from its offered ancestors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ParentChoice<'a> {
    /// The nearest known ancestor is ready: link under it.
    Ready(PrefixKey, &'a [PageId]),
    /// The nearest known ancestor is still copying out: wait for it.
    Waiting(PrefixKey),
    /// No offered ancestor is known: store a root holding the whole chain.
    Root,
}

/// Uncompressed logical chain bytes restored from the pool when starting at zero
/// resident tokens, matching pool admission's byte-rate denominator in O(1).
fn memory_pool_chain_bytes(layout: &Layout, node: &Node<MemoryRecord>) -> u64 {
    let pages = node.key.consumed_tokens / layout.page_tokens;
    layout.record_bytes_for(pages, node.row)
}

impl Core {
    fn reused(&mut self, key: &PrefixKey) {
        self.index.touch(key);
    }

    fn new(identity: [u8; 32], pool: SlabPool, layout: Layout, flat: bool) -> Self {
        let pack_shares = pool.rank_parts().is_none() && layout.ranks.len() > 1;
        let initial_rate = crate::store::initial_memory_rate_for_ranks(layout.ranks.len());
        Self {
            index: Index::new(layout.page_tokens),
            pool,
            clean_slots: 0,
            reclaimable_clean_slots: 0,
            blocked_children: HashMap::new(),
            layout: Arc::new(layout),
            identity,
            flat,
            pass_through: false,
            draining: false,
            pack_shares,
            codec_enabled: false,
            async_host_codec: false,
            compressing: HashSet::new(),
            pending_compress: VecDeque::new(),
            outbound: BTreeMap::new(),
            inbound: BTreeMap::new(),
            deferred: Vec::new(),
            stats: StoreStats::default(),
            outbound_rate: Rate::new(initial_rate),
            inbound_rate: Rate::new(initial_rate),
            active_inbound_rate: Rate::new(initial_rate),
            dram_min_rate: env_dram_min_rate_bytes_per_sec().unwrap_or(0.0),
            next_job: 1,
            spill: false,
            retiring: Vec::new(),
            held: HashMap::new(),
            finishing: Vec::new(),
            thinning: HashSet::new(),
            announced: Default::default(),
            persisted_in_pool: HashMap::new(),
            pool_spill_policy: None,
            pool_coverage: HashMap::new(),
            evicted: Vec::new(),
        }
    }

    fn next_job(&mut self) -> JobId {
        let id = JobId(self.next_job);
        self.next_job += 1;
        id
    }

    /// Windows accepted by the transfer threads whose replies are outstanding.
    fn in_flight_jobs(&self) -> usize {
        self.outbound
            .values()
            .map(|outbound| outbound.pending.in_flight)
            .chain(
                self.inbound
                    .values()
                    .map(|inbound| inbound.pending.in_flight),
            )
            .sum()
    }

    fn deferred_key(&self, key: &PrefixKey) -> bool {
        self.deferred
            .iter()
            .any(|(_, checkpoint)| checkpoint.key == *key)
    }

    /// The key is indexed, or waits for its parent, so its bytes exist or will.
    fn known(&self, key: &PrefixKey) -> bool {
        self.index.contains(key) || self.deferred_key(key)
    }

    /// The key's copy-out has been accepted and has not completed.
    fn copying_out(&self, key: &PrefixKey) -> bool {
        self.index.node(key).is_some_and(|node| !node.ready) || self.deferred_key(key)
    }

    /// The one parent choice for a standalone store, used by the store, its
    /// preflight and the retry of a deferred publication. It walks the offered
    /// ancestors nearest first, skipping keys this index does not know, and stops
    /// at the first known one: ready, the record links under it; still copying
    /// out, the record waits for it. With none known it is a root.
    fn select_parent<'a>(&self, checkpoint: &'a PublishedCheckpoint) -> ParentChoice<'a> {
        for key in checkpoint.offered() {
            if self.index.node(&key).is_some_and(|node| node.ready)
                && let Some(tail) = checkpoint.tail_below(&key, self.layout.page_tokens)
            {
                return ParentChoice::Ready(key, tail);
            }
            if self.copying_out(&key) {
                return ParentChoice::Waiting(key);
            }
        }
        ParentChoice::Root
    }

    /// The record shape for a standalone store: a child of the selected ready
    /// ancestor holding the pages after it, or a root holding the whole chain.
    /// A publication that waits for an ancestor is sized as a root.
    fn shape<'a>(&self, checkpoint: &'a PublishedCheckpoint) -> (Option<PrefixKey>, &'a [PageId]) {
        match self.select_parent(checkpoint) {
            ParentChoice::Ready(parent, tail) => (Some(parent), tail),
            ParentChoice::Waiting(_) | ParentChoice::Root => (None, &checkpoint.chain_pages),
        }
    }

    /// Count a record that was not linked under the nearest offered ancestor.
    fn count_copy(
        &mut self,
        checkpoint: &PublishedCheckpoint,
        parent: Option<PrefixKey>,
        pages: usize,
    ) {
        if parent.is_none() {
            let reason = crate::RootReason::from_nearest(checkpoint.parent());
            self.stats.root_records[0][reason as usize] += 1;
            self.stats.root_pages[0][reason as usize] += pages as u64;
        } else if parent != checkpoint.parent() {
            self.stats.deeper_link_records[0] += 1;
            self.stats.deeper_link_pages[0] += pages as u64;
        }
    }

    fn needs_row(&self, checkpoint: &PublishedCheckpoint, parent: Option<PrefixKey>) -> bool {
        let old = self.index.node(&checkpoint.key);
        let role = old.map_or(checkpoint.capture_role, |n| {
            n.location.capture_role.merge(checkpoint.capture_role)
        });
        self.flat
            || !self.index.covered_endpoint(
                checkpoint.key,
                parent,
                role,
                old.map_or(0, |n| n.children()),
                |n| n.ready,
            )
    }

    fn store(&mut self, checkpoint: &PublishedCheckpoint) -> Result<bool> {
        if checkpoint.tail_pages > checkpoint.chain_pages.len() {
            self.stats.store_failed += 1;
            return Err(invalid(format!(
                "published checkpoint claims {} tail pages of a {}-page chain",
                checkpoint.tail_pages,
                checkpoint.chain_pages.len()
            )));
        }
        if self.known(&checkpoint.key) {
            self.stats.store_skipped += 1;
            return Ok(false);
        }
        if !self.flat
            && let ParentChoice::Waiting(ancestor) = self.select_parent(checkpoint)
        {
            self.deferred.push((ancestor, checkpoint.clone()));
            return Ok(true);
        }
        let (parent, tail) = self.shape(checkpoint);
        self.store_record(checkpoint, parent, tail, true)
    }

    /// Start a copy-out, counting a skip or a failure to start.
    fn store_record(
        &mut self,
        checkpoint: &PublishedCheckpoint,
        parent: Option<PrefixKey>,
        tail: &[PageId],
        durable: bool,
    ) -> Result<bool> {
        let result = self.start_record(
            checkpoint,
            parent,
            tail,
            durable,
            self.needs_row(checkpoint, parent),
        );
        match &result {
            Ok(true) => self.count_copy(checkpoint, parent, tail.len()),
            Ok(false) => self.stats.store_skipped += 1,
            Err(_) => self.stats.store_failed += 1,
        }
        result
    }

    /// Allocate and index the record and queue its windows. `Ok(false)` when
    /// the key is known or no slots could be freed.
    fn start_record(
        &mut self,
        checkpoint: &PublishedCheckpoint,
        parent: Option<PrefixKey>,
        tail: &[PageId],
        durable: bool,
        row: bool,
    ) -> Result<bool> {
        if self.known(&checkpoint.key) {
            return Ok(false);
        }
        let indexed_parent = if self.flat { None } else { parent };
        // Eviction during allocation must not remove the record being extended.
        if let Some(parent) = &indexed_parent
            && self.pin_record(parent).is_err()
        {
            return Err(invalid("host record parent is not indexed"));
        }
        let allocated = self.allocate(
            checkpoint.key,
            indexed_parent,
            checkpoint.bucket,
            tail.len(),
            row,
            durable,
        );
        if let Some(parent) = &indexed_parent {
            let _ = self.unpin_record(parent);
        }
        let Some(record) = allocated? else {
            return Ok(false);
        };
        self.index[&checkpoint.key].location.capture_role = checkpoint.capture_role;
        self.update_clean_slots(&checkpoint.key, |core| {
            core.index
                .set_prefill_saved_ns(&checkpoint.key, checkpoint.prefill_saved_ns);
        });
        self.index.set_published_ancestors(&checkpoint.key, parent, &checkpoint.ancestors);
        let id = self.next_job();
        let pages = tail
            .iter()
            .zip(&record.pages)
            .map(|(page, slot)| (*page, self.pool.slot_address(*slot)));
        let row = record
            .row
            .as_ref()
            .map(|slots| (checkpoint.slot, self.pool.addresses(slots)));
        let mut queued = windows(id, Direction::Out, pages, row);
        let first_page =
            (checkpoint.key.consumed_tokens / self.layout.page_tokens).saturating_sub(tail.len() as u64);
        let mut captures = Vec::new();
        if self.codec_enabled
            && !self.async_host_codec
            && crate::shared::packed::fits_units(
                tail.len(),
                record.row.is_some(),
                self.layout.ranks.len(),
            )
        {
            debug_assert!(self.pool.rank_parts().is_none());
            let page_addrs = self.pool.addresses(&record.pages);
            let row_addrs = record
                .row
                .as_ref()
                .map(|slots| self.pool.addresses(slots))
                .unwrap_or_default();
            let direct_capture = Arc::new(crate::codec_copy::CaptureWindow::with_slabs(
                page_addrs,
                row_addrs,
                self.pool.page_bytes(),
            ));
            let mut page_cursor = first_page;
            for job in &mut queued {
                let win =
                    crate::codec_copy::Window::capture_shared(page_cursor, direct_capture.clone());
                page_cursor += job.pages.len() as u64;
                job.codec = Some(win);
            }
            captures.push(direct_capture);
        }
        self.outbound.insert(
            id,
            Outbound {
                refill: false,
                checkpoint: checkpoint.id,
                key: checkpoint.key,
                first_page,
                tail_pages: tail.len(),
                captures,
                pending: Pending::new(queued),
            },
        );
        Ok(true)
    }

    /// Allocate slots for a record, evicting durable unpinned records until
    /// they fit, and index it unready and pinned. `Ok(None)` when the pool
    /// cannot hold the record or nothing evictable remains.
    fn allocate(
        &mut self,
        key: PrefixKey,
        parent: Option<PrefixKey>,
        bucket: [u8; 16],
        tail_pages: usize,
        row: bool,
        durable: bool,
    ) -> Result<Option<MemoryRecord>> {
        let needed = self.layout.record_slots(tail_pages, row);
        let Some(mut slots) = self.allocate_slots(needed, row) else {
            return Ok(None);
        };
        let row_slots = slots.split_off(tail_pages);
        let record = MemoryRecord {
            capture_role: crate::CaptureRole::Endpoint,
            pages: slots,
            row: row.then_some(row_slots),
            durable,
            replication: Default::default(),
            packed: None,
            drain_skip_counted: false,
        };
        // The index requires a root's tail to cover its whole chain; a flat
        // store's roots hold only their checkpoint's tail, so their count is
        // the chain's and `fetch_chain` reads page counts from the slots.
        let index_pages = if self.flat {
            (key.consumed_tokens / self.layout.page_tokens) as usize
        } else {
            tail_pages
        };
        if let Err(error) =
            self.index
                .insert(key, parent, bucket, index_pages, row, false, record.clone())
        {
            self.release(&record);
            return Err(error);
        }
        if self.pool_spill_policy.is_some() {
            let (parent_cov, parent_has_row) = parent
                .and_then(|p| self.pool_coverage.get(&p))
                .map_or((0, false), |cov| (cov.covered_pages, cov.has_row_ancestor));
            let cov = self.eval_node_coverage(&self.index[&key], parent_cov, parent_has_row);
            self.pool_coverage.insert(key, cov);
        }
        // The newly inserted node starts unready (`!locally_evictable`), so its subtree is dirty.
        self.propagate_subtree_dirty(parent, 1);
        if let Some(p) = parent {
            self.update_clean_slots(&p, |_| {});
        }
        self.refresh_ancestors(parent);
        self.pin_record(&key)?;
        #[cfg(any(debug_assertions, test))]
        self.assert_clean_slots_invariant();
        Ok(Some(record))
    }

    fn allocate_slots(&mut self, needed: usize, row: bool) -> Option<Vec<Slot>> {
        if needed == 0 {
            return Some(Vec::new());
        }
        if !self.fits(needed) {
            return None;
        }
        if self.free_retention_slots() < needed {
            self.thin_rows_for(needed);
        }
        if self.spill && self.retire_for(self.shortfall(needed)) {
            return None;
        }
        while self.pool.free_slots() < needed + self.pool.intake_slots() {
            let Some(candidate) = self.index.candidate(row, |node| {
                self.evictable(node)
                    && (node.children() == 0
                        || (node.parent.is_some()
                            && node.ready_children() == 1
                            && node.location.capture_role == crate::CaptureRole::Endpoint))
            }) else {
                return None;
            };
            if self.index[&candidate].children() == 0 {
                let spill = self.spill;
                let announced = &self.announced;
                let persisted_in_pool = &self.persisted_in_pool;
                let pool_coverage = &self.pool_coverage;
                let layout = &self.layout;
                let policy = self.pool_spill_policy;
                let Ok(nodes) = self.index.remove(&candidate, |node| {
                    let can_persist = pool_coverage
                        .get(&node.key)
                        .map_or(node.parent.is_some() || node.row, |cov| cov.has_row_ancestor);
                    let needs_spill = spill
                        && announced.contains(&node.key)
                        && !persisted_in_pool.contains_key(&node.key)
                        && can_persist
                        && policy.is_none_or(|p| {
                            p.standalone_profitable(
                                memory_pool_chain_bytes(layout, node),
                                node.prefill_saved_ns,
                            )
                        });
                    !(node.location.durable && !needs_spill)
                }) else {
                    return None;
                };
                if self.spill && !self.flat {
                    for node in &nodes {
                        let can_persist = self
                            .pool_coverage
                            .get(&node.key)
                            .map_or(node.parent.is_some() || node.row, |cov| cov.has_row_ancestor);
                        if !node.location.drain_skip_counted
                            && self.announced.contains(&node.key)
                            && !self.persisted_in_pool.contains_key(&node.key)
                            && can_persist
                            && self.pool_spill_policy.is_some_and(|p| {
                                !p.standalone_profitable(
                                    memory_pool_chain_bytes(&self.layout, node),
                                    node.prefill_saved_ns,
                                )
                            })
                        {
                            self.stats.spill_skipped_unprofitable[1] += 1;
                            self.stats.spill_skipped_unprofitable_bytes[1] +=
                                self.layout
                                    .record_bytes_for(node.tail_pages as u64, node.row);
                        }
                    }
                }
                self.stats.dropped[0] += if self.flat { 0 } else { nodes.len() as u64 };
                self.release_removed(&nodes);
            } else {
                self.stats.dropped[0] += u64::from(!self.flat);
                let dropped = self.drop_row(&candidate);
                debug_assert!(dropped);
            }
        }
        self.pool.allocate(needed)
    }

    fn refill_row(&mut self, checkpoint: &PublishedCheckpoint) -> Result<StoreOutcome> {
        let key = checkpoint.key;
        self.pin_record(&key)?;
        let Some(slots) = self.allocate_slots(self.layout.row_slots(), true) else {
            self.unpin_record(&key)?;
            return Ok(StoreOutcome::Retry(StoreReason::Slabs));
        };
        self.index.set_ready(&key, false)?;
        self.update_clean_slots(&key, |core| {
            core.persisted_in_pool.remove(&key);
        });
        #[cfg(any(debug_assertions, test))]
        self.assert_clean_slots_invariant();
        let addresses = self.pool.addresses(&slots);
        self.index[&key].location.row = Some(slots);
        let id = self.next_job();
        let mut queued = windows(
            id,
            Direction::Out,
            std::iter::empty(),
            Some((checkpoint.slot, addresses.clone())),
        );
        let mut captures = Vec::new();
        if self.codec_enabled
            && !self.async_host_codec
            && self.index[&key].location.packed.is_some()
        {
            debug_assert!(self.pool.rank_parts().is_none());
            let direct_capture = Arc::new(crate::codec_copy::CaptureWindow::with_slabs(
                Vec::new(),
                addresses,
                self.pool.page_bytes(),
            ));
            for job in &mut queued {
                job.codec = Some(crate::codec_copy::Window::capture_shared(
                    0,
                    direct_capture.clone(),
                ));
            }
            captures.push(direct_capture);
        }
        self.outbound.insert(
            id,
            Outbound {
                checkpoint: checkpoint.id,
                key,
                first_page: 0,
                tail_pages: 0,
                captures,
                refill: true,
                pending: Pending::new(queued),
            },
        );
        Ok(StoreOutcome::Queued)
    }

    /// Whether `node` can be persisted to the pool: either `node` itself or an
    /// ancestor carries a row or is already acknowledged in the pool.
    fn can_persist_in_pool(&self, node: &Node<MemoryRecord>) -> bool {
        if let Some(cov) = self.pool_coverage.get(&node.key) {
            return cov.has_row_ancestor;
        }
        let mut cursor = Some(node);
        while let Some(curr) = cursor {
            if curr.row || self.persisted_in_pool.contains_key(&curr.key) {
                return true;
            }
            cursor = curr.parent.and_then(|p| self.index.node(&p));
        }
        false
    }

    /// Whether `key` has an announced, durable, ready ancestor that has not yet
    /// been cleanly handed off at its current shape and role.
    fn has_unpersisted_ancestor(&self, key: &PrefixKey) -> bool {
        let mut cursor = self.index.node(key).and_then(|node| node.parent);
        while let Some(ancestor) = cursor {
            let Some(node) = self.index.node(&ancestor) else {
                break;
            };
            if node.ready
                && node.location.durable
                && self.announced.contains(&ancestor)
                && !self.persisted_in_pool.contains_key(&ancestor)
                && self.can_persist_in_pool(node)
                && self.spill_eligible_pool_node(node)
            {
                return true;
            }
            cursor = node.parent;
        }
        false
    }

    /// Prune locally evictable, unprofitable leaves during shutdown drain and
    /// account each uncounted pruned node once in `spill_skipped_unprofitable[1]`.
    fn prune_unprofitable_drain_leaves(&mut self) {
        if !self.spill || self.flat {
            return;
        }
        while let Some(key) = self.index.candidate(false, |node| {
            self.locally_evictable(node) && !self.spill_eligible_pool_node(node)
        }) {
            let skipped_bytes = self.index.node(&key).and_then(|node| {
                (!node.location.drain_skip_counted
                    && self.announced.contains(&key)
                    && !self.persisted_in_pool.contains_key(&key)
                    && self.can_persist_in_pool(node))
                .then(|| {
                    self.layout
                        .record_bytes_for(node.tail_pages as u64, node.row)
                })
            });
            if self.remove_single_record(&key).is_err() {
                break;
            }
            if let Some(bytes) = skipped_bytes {
                self.stats.spill_skipped_unprofitable[1] += 1;
                self.stats.spill_skipped_unprofitable_bytes[1] += bytes;
            }
            self.stats.progress += 1;
        }
    }

    /// Account any remaining announced, unpersisted, non-retiring, unprofitable
    /// records during shutdown drain whose final disposition is known (no active
    /// or pending-drain descendant can still pull them into a cascade as a
    /// required predecessor).
    fn count_unprofitable_drain_skips(&mut self) {
        if !self.spill || self.flat {
            return;
        }
        let mut active_ancestors = HashSet::new();
        for node in self.index.nodes() {
            let active = !node.ready
                || self.held.contains_key(&node.key)
                || self.finishing.contains(&node.key)
                || (node.location.durable
                    && (!self.announced.contains(&node.key)
                        || (!self.persisted_in_pool.contains_key(&node.key)
                            && self.can_persist_in_pool(node)
                            && self.spill_eligible_pool_node(node))));
            if active {
                let mut cursor = node.parent;
                while let Some(anc) = cursor {
                    if !active_ancestors.insert(anc) {
                        break;
                    }
                    cursor = self.index.node(&anc).and_then(|n| n.parent);
                }
            }
        }
        for (parent_key, _) in &self.deferred {
            let mut cursor = Some(*parent_key);
            while let Some(anc) = cursor {
                if !active_ancestors.insert(anc) {
                    break;
                }
                cursor = self.index.node(&anc).and_then(|n| n.parent);
            }
        }
        let skipped: Vec<(PrefixKey, u64)> = self
            .index
            .nodes()
            .filter(|node| {
                node.ready
                    && node.location.durable
                    && !node.location.drain_skip_counted
                    && !active_ancestors.contains(&node.key)
                    && self.announced.contains(&node.key)
                    && !self.persisted_in_pool.contains_key(&node.key)
                    && !self.held.contains_key(&node.key)
                    && !self.finishing.contains(&node.key)
                    && self.can_persist_in_pool(node)
                    && !self.spill_eligible_pool_node(node)
            })
            .map(|node| {
                (
                    node.key,
                    self.layout
                        .record_bytes_for(node.tail_pages as u64, node.row),
                )
            })
            .collect();
        for (key, bytes) in skipped {
            if let Some(node) = self.index.node_mut(&key) {
                node.location.drain_skip_counted = true;
                self.stats.spill_skipped_unprofitable[1] += 1;
                self.stats.spill_skipped_unprofitable_bytes[1] += bytes;
            }
        }
    }

    /// Hold bounded cold leaves until they cover the missing slots.
    /// A full tier waits while any such records remain held.
    fn retire_for(&mut self, need_slots: usize) -> bool {
        if need_slots == 0 {
            return false;
        }
        if self.draining {
            self.prune_unprofitable_drain_leaves();
        }
        let mut slots: usize = self.held.values().sum();
        for _ in 0..crate::pool::cascade::MOVES_MAX {
            if slots >= need_slots || self.held.len() >= crate::pool::cascade::MOVES_MAX {
                break;
            }
            let Some(key) = self.index.candidate(false, |node| {
                node.location.durable
                    && self.announced.contains(&node.key)
                    && self.can_persist_in_pool(node)
                    && self.spill_eligible_pool_node(node)
                    && (!self.persisted_in_pool.contains_key(&node.key)
                        || self.has_unpersisted_ancestor(&node.key))
            }) else {
                break;
            };
            let Some(node) = self.index.node(&key) else {
                break;
            };
            let held_slots = node.location.slots();
            let mut retiring = self.retirement_record(key).unwrap();
            retiring.ancestor_keys = self.index.ancestor_keys(&key);
            if self.pin_record(&key).is_err() {
                break;
            }
            slots += held_slots;
            self.held.insert(key, held_slots);
            self.retiring.push(retiring);
        }
        !self.held.is_empty()
    }

    fn retirement_record(&self, key: PrefixKey) -> Option<Retiring> {
        let node = self.index.node(&key)?;
        Some(Retiring {
            tier: PoolTier::Dram,
            capture_role: node.location.capture_role,
            child_paths: node.children(),
            key,
            parent: node.parent,
            ancestor_keys: Vec::new(),
            bucket: node.bucket,
            tail_pages: node.tail_pages,
            row: self.offers_row(node),
            descendant_row: self.has_descendant_row(&key),
        })
    }

    fn offers_row(&self, node: &Node<MemoryRecord>) -> bool {
        node.row
            && !self.index.covered_endpoint(
                node.key,
                node.parent,
                node.location.capture_role,
                node.children(),
                |n| n.ready,
            )
    }

    fn has_descendant_row(&self, key: &PrefixKey) -> bool {
        self.index
            .has_row_below(key, |n| n.ready && self.offers_row(n))
    }

    #[cfg(test)]
    fn pool_chain_bytes(&self, key: &PrefixKey) -> u64 {
        self.index
            .node(key)
            .map_or(0, |node| memory_pool_chain_bytes(&self.layout, node))
    }

    fn eval_node_coverage(
        &self,
        node: &Node<MemoryRecord>,
        parent_covered_pages: u64,
        parent_has_row_ancestor: bool,
    ) -> PoolCoverage {
        let self_pages = node.key.consumed_tokens / self.layout.page_tokens;
        let persisted = self.persisted_in_pool.contains_key(&node.key);
        let has_row_ancestor = parent_has_row_ancestor || node.row || persisted;
        let eligible = if !has_row_ancestor {
            false
        } else {
            let standalone = self.pool_spill_policy.is_none_or(|p| {
                p.standalone_profitable(
                    memory_pool_chain_bytes(&self.layout, node),
                    node.prefill_saved_ns,
                )
            });
            standalone
                || (node.children() >= 2
                    && crate::store::fork_dedup_profitable(
                        self_pages.saturating_sub(parent_covered_pages),
                        node.children(),
                        self.layout.page_record_bytes,
                        self.layout.row_record_bytes,
                    ))
        };
        let is_anchor = eligible || persisted;
        let covered_pages = if is_anchor {
            self_pages
        } else {
            parent_covered_pages
        };
        PoolCoverage {
            eligible,
            covered_pages,
            has_row_ancestor,
        }
    }

    fn spill_eligible_pool_node(&self, node: &Node<MemoryRecord>) -> bool {
        if self.pool_spill_policy.is_none() {
            return true;
        }
        self.pool_coverage.get(&node.key).map_or_else(
            || {
                let (parent_cov, parent_has_row) = node
                    .parent
                    .and_then(|p| self.pool_coverage.get(&p))
                    .map_or((0, false), |cov| (cov.covered_pages, cov.has_row_ancestor));
                self.eval_node_coverage(node, parent_cov, parent_has_row)
                    .eligible
            },
            |cov| cov.eligible,
        )
    }

    fn spill_eligible_pool(&self, key: PrefixKey) -> bool {
        self.index
            .node(&key)
            .is_none_or(|node| self.spill_eligible_pool_node(node))
    }

    fn is_blocked(&self, key: &PrefixKey) -> bool {
        self.blocked_children.get(key).copied().unwrap_or(0) > 0
    }

    fn propagate_subtree_dirty(&mut self, mut parent: Option<PrefixKey>, delta: i32) {
        if self.flat || !self.spill || delta == 0 {
            return;
        }
        while let Some(key) = parent {
            let Some(node) = self.index.node(&key) else {
                break;
            };
            let next_parent = node.parent;
            let node_clean = self.clean_slots(node);
            let node_dirty = !self.locally_evictable(node);
            let old_count = self.blocked_children.get(&key).copied().unwrap_or(0);
            let new_count = if delta > 0 {
                old_count + 1
            } else {
                old_count
                    .checked_sub(1)
                    .expect("blocked_children underflow")
            };
            if new_count == 0 {
                self.blocked_children.remove(&key);
            } else {
                self.blocked_children.insert(key, new_count);
            }
            let was_blocked = old_count > 0;
            let now_blocked = new_count > 0;
            if was_blocked != now_blocked {
                if now_blocked {
                    self.reclaimable_clean_slots -= node_clean;
                } else {
                    self.reclaimable_clean_slots += node_clean;
                }
                let was_subtree_dirty = node_dirty || was_blocked;
                let now_subtree_dirty = node_dirty || now_blocked;
                if was_subtree_dirty != now_subtree_dirty {
                    parent = next_parent;
                    continue;
                }
            }
            break;
        }
    }

    fn recompute_clean_slots_unchecked(&mut self) {
        self.pool_coverage.clear();
        if !self.flat && self.pool_spill_policy.is_some() {
            // Single top-down O(n) traversal from roots to leaves carrying
            // `(covered_pages, has_row_ancestor)`.
            let mut stack: Vec<(PrefixKey, u64, bool)> = self
                .index
                .nodes()
                .filter(|node| node.parent.is_none())
                .map(|node| (node.key, 0u64, false))
                .collect();
            while let Some((key, parent_covered, parent_has_row)) = stack.pop() {
                let Some(node) = self.index.node(&key) else {
                    continue;
                };
                let cov = self.eval_node_coverage(node, parent_covered, parent_has_row);
                self.pool_coverage.insert(key, cov);
                for &child in node.child_keys() {
                    stack.push((child, cov.covered_pages, cov.has_row_ancestor));
                }
            }
        }
        self.clean_slots = self.index.nodes().map(|node| self.clean_slots(node)).sum();
        self.blocked_children.clear();
        if self.flat || !self.spill {
            self.reclaimable_clean_slots = self.clean_slots;
            return;
        }
        // Each node is inserted into `marked` at most once -> strictly O(n) total work.
        let mut marked = HashSet::new();
        for node in self.index.nodes() {
            if !self.locally_evictable(node) {
                let mut cur = node.key;
                while marked.insert(cur) {
                    let Some(parent) = self.index.node(&cur).and_then(|n| n.parent) else {
                        break;
                    };
                    *self.blocked_children.entry(parent).or_insert(0) += 1;
                    cur = parent;
                }
            }
        }
        self.reclaimable_clean_slots = self
            .index
            .nodes()
            .filter(|node| !self.blocked_children.contains_key(&node.key))
            .map(|node| self.clean_slots(node))
            .sum();
    }

    fn recompute_clean_slots(&mut self) {
        self.recompute_clean_slots_unchecked();
        #[cfg(any(debug_assertions, test))]
        self.assert_clean_slots_invariant();
    }

    fn set_pool_spill_policy(&mut self, policy: Option<crate::store::PoolSpillPolicy>) {
        if self.flat || self.pool_spill_policy == policy {
            return;
        }
        self.pool_spill_policy = policy;
        self.recompute_clean_slots();
    }

    fn evictable_with_persist(&self, node: &Node<MemoryRecord>, can_persist: bool) -> bool {
        let needs_spill = self.spill
            && self.announced.contains(&node.key)
            && !self.persisted_in_pool.contains_key(&node.key)
            && can_persist
            && self.spill_eligible_pool_node(node);
        node.location.durable && !needs_spill
    }

    fn evictable(&self, node: &Node<MemoryRecord>) -> bool {
        self.evictable_with_persist(node, self.can_persist_in_pool(node))
    }

    fn locally_evictable(&self, node: &Node<MemoryRecord>) -> bool {
        node.ready && !node.pinned() && self.evictable(node)
    }

    fn handover_valid(&self, node: &Node<MemoryRecord>, handover: PoolHandover) -> bool {
        if node.location.capture_role > handover.capture_role {
            return false;
        }
        !self.offers_row(node)
            || (handover.row
                && (handover.forked || node.children() < 2)
                && (!handover.descendant_row || self.has_descendant_row(&node.key)))
    }

    fn chain_ready(&self, key: &PrefixKey) -> bool {
        let mut cursor = Some(*key);
        while let Some(current) = cursor {
            let Some(node) = self.index.node(&current) else {
                return false;
            };
            if !node.ready {
                return false;
            }
            cursor = node.parent;
        }
        true
    }

    fn propagate_pool_coverage_children(
        &mut self,
        parent_key: PrefixKey,
        parent_covered: u64,
        parent_has_row: bool,
    ) {
        if self.pool_spill_policy.is_none() {
            return;
        }
        let Some(children) = self
            .index
            .node(&parent_key)
            .map(|node| node.child_keys().to_vec())
        else {
            return;
        };
        let mut stack: Vec<(PrefixKey, u64, bool)> = children
            .into_iter()
            .map(|child| (child, parent_covered, parent_has_row))
            .collect();
        while let Some((key, inherited_covered, inherited_has_row)) = stack.pop() {
            let Some(node) = self.index.node(&key) else {
                continue;
            };
            let old_cov = self.pool_coverage.get(&key).copied();
            let new_cov = self.eval_node_coverage(node, inherited_covered, inherited_has_row);
            if old_cov == Some(new_cov) {
                continue;
            }
            let before_clean = self.clean_slots(node);
            let before_dirty = !self.locally_evictable(node);
            let blocked = self.is_blocked(&key);
            let parent = node.parent;
            let children = if old_cov.map(|c| (c.covered_pages, c.has_row_ancestor))
                != Some((new_cov.covered_pages, new_cov.has_row_ancestor))
            {
                node.child_keys().to_vec()
            } else {
                Vec::new()
            };
            self.pool_coverage.insert(key, new_cov);
            let node = self.index.node(&key).unwrap();
            let after_clean = self.clean_slots(node);
            let after_dirty = !self.locally_evictable(node);
            self.clean_slots = self.clean_slots - before_clean + after_clean;
            if !self.flat && self.spill {
                if !blocked {
                    self.reclaimable_clean_slots =
                        self.reclaimable_clean_slots - before_clean + after_clean;
                }
                let delta =
                    i32::from(after_dirty || blocked) - i32::from(before_dirty || blocked);
                self.propagate_subtree_dirty(parent, delta);
            }
            for child in children {
                stack.push((child, new_cov.covered_pages, new_cov.has_row_ancestor));
            }
        }
    }

    fn update_clean_slots<R>(&mut self, key: &PrefixKey, mutate: impl FnOnce(&mut Self) -> R) -> R {
        let before = self.index.node(key).map(|node| {
            (
                self.clean_slots(node),
                !self.locally_evictable(node),
                self.is_blocked(key),
                node.parent,
                self.pool_coverage.get(key).copied(),
                self.can_persist_in_pool(node),
            )
        });
        let out = mutate(self);
        if let Some((before_clean, before_dirty, blocked, parent, before_cov, before_can_persist)) =
            before
        {
            let new_cov = if self.pool_spill_policy.is_some() {
                self.index.node(key).map(|node| {
                    let (parent_cov, parent_has_row) = node
                        .parent
                        .and_then(|p| self.pool_coverage.get(&p))
                        .map_or((0, false), |cov| (cov.covered_pages, cov.has_row_ancestor));
                    self.eval_node_coverage(node, parent_cov, parent_has_row)
                })
            } else {
                None
            };
            if let Some(cov) = new_cov {
                self.pool_coverage.insert(*key, cov);
            } else {
                self.pool_coverage.remove(key);
            }
            let (after_clean, after_dirty, after_can_persist) = self
                .index
                .node(key)
                .map_or((0, true, false), |node| {
                    (
                        self.clean_slots(node),
                        !self.locally_evictable(node),
                        self.can_persist_in_pool(node),
                    )
                });
            self.clean_slots = self.clean_slots - before_clean + after_clean;
            if !self.flat && self.spill {
                if !blocked {
                    self.reclaimable_clean_slots =
                        self.reclaimable_clean_slots - before_clean + after_clean;
                }
                let delta =
                    i32::from(after_dirty || blocked) - i32::from(before_dirty || blocked);
                self.propagate_subtree_dirty(parent, delta);
            }
            if let Some(cov) = new_cov {
                if before_cov.map(|c| (c.covered_pages, c.has_row_ancestor))
                    != Some((cov.covered_pages, cov.has_row_ancestor))
                {
                    self.propagate_pool_coverage_children(
                        *key,
                        cov.covered_pages,
                        cov.has_row_ancestor,
                    );
                }
            } else if after_can_persist != before_can_persist {
                self.recompute_clean_slots_unchecked();
            }
        }
        out
    }

    fn release_removed(&mut self, nodes: &[Node<MemoryRecord>]) {
        if nodes.is_empty() {
            return;
        }
        let surviving_parent = nodes.last().and_then(|node| node.parent);
        let surviving_has_anchor = surviving_parent
            .and_then(|p| self.index.node(&p))
            .is_some_and(|node| self.can_persist_in_pool(node));
        let mut top_was_subtree_dirty = false;
        for (idx, node) in nodes.iter().enumerate() {
            self.thinning.remove(&node.key);
            let was_blocked = self.blocked_children.remove(&node.key).unwrap_or(0) > 0;
            let can_persist = self.pool_coverage.get(&node.key).map_or_else(
                || {
                    surviving_has_anchor
                        || nodes[idx..]
                            .iter()
                            .any(|anc| anc.row || self.persisted_in_pool.contains_key(&anc.key))
                },
                |cov| cov.has_row_ancestor,
            );
            let locally_evictable =
                node.ready && !node.pinned() && self.evictable_with_persist(node, can_persist);
            let node_clean = if locally_evictable {
                node.location.slots()
            } else {
                0
            };
            let node_dirty = !locally_evictable;
            self.clean_slots -= node_clean;
            if !self.flat && self.spill && !was_blocked {
                self.reclaimable_clean_slots -= node_clean;
            }
            if idx + 1 == nodes.len() {
                top_was_subtree_dirty = node_dirty || was_blocked;
            }
            self.pool_coverage.remove(&node.key);
            self.persisted_in_pool.remove(&node.key);
            if self.flat {
                self.evicted.push(node.key);
            }
            self.release(&node.location);
        }
        if top_was_subtree_dirty {
            self.propagate_subtree_dirty(surviving_parent, -1);
        }
        if let Some(parent_key) = surviving_parent {
            self.update_clean_slots(&parent_key, |_| {});
        }
        self.refresh_ancestors(surviving_parent);
        #[cfg(any(debug_assertions, test))]
        self.assert_clean_slots_invariant();
    }

    fn refresh_handover(&mut self, key: &PrefixKey) {
        let Some(&handover) = self.persisted_in_pool.get(key) else {
            return;
        };
        let Some(node) = self.index.node(key) else {
            self.persisted_in_pool.remove(key);
            return;
        };
        if !node.ready || !node.location.durable || !self.handover_valid(node, handover) {
            self.update_clean_slots(key, |core| {
                core.persisted_in_pool.remove(key);
            });
        }
    }

    fn refresh_ancestors(&mut self, mut key: Option<PrefixKey>) {
        if self.persisted_in_pool.is_empty() {
            return;
        }
        while let Some(current) = key {
            self.refresh_handover(&current);
            key = self.index.node(&current).and_then(|node| node.parent);
        }
    }

    fn refresh_same_page_descendants(&mut self, key: &PrefixKey) {
        if self.persisted_in_pool.is_empty() {
            return;
        }
        let page = key.consumed_tokens / self.layout.page_tokens;
        let same_page: Vec<PrefixKey> = self
            .persisted_in_pool
            .keys()
            .copied()
            .filter(|k| {
                k.consumed_tokens > key.consumed_tokens
                    && k.consumed_tokens / self.layout.page_tokens == page
            })
            .collect();
        for descendant in same_page {
            self.refresh_handover(&descendant);
        }
    }

    fn promote_role(&mut self, key: &PrefixKey, role: crate::CaptureRole) {
        let Some(node) = self.index.node_mut(key) else {
            return;
        };
        let merged = node.location.capture_role.merge(role);
        if merged == node.location.capture_role {
            return;
        }
        node.location.capture_role = merged;
        self.refresh_handover(key);
        #[cfg(any(debug_assertions, test))]
        self.assert_clean_slots_invariant();
    }

    fn mark_persisted_in_pool(&mut self, offered: &Retiring) {
        if offered.tier != PoolTier::Dram || !self.announced.contains(&offered.key) {
            return;
        }
        let Some(node) = self.index.node(&offered.key) else {
            return;
        };
        if !node.ready || !node.location.durable {
            return;
        }
        let handover = PoolHandover {
            capture_role: offered.capture_role,
            row: offered.row,
            forked: offered.child_paths >= 2,
            descendant_row: offered.descendant_row,
        };
        if !self.handover_valid(node, handover) || !self.chain_ready(&offered.key) {
            return;
        }
        self.update_clean_slots(&offered.key, |core| {
            core.persisted_in_pool.insert(offered.key, handover);
        });
    }

    #[cfg(any(debug_assertions, test))]
    fn assert_clean_slots_invariant(&self) {
        for (key, handover) in &self.persisted_in_pool {
            assert!(
                self.announced.contains(key),
                "persisted_in_pool key {key:?} must be announced"
            );
            let node = self
                .index
                .node(key)
                .expect("persisted_in_pool key must exist in index");
            assert!(
                node.ready && node.location.durable,
                "persisted_in_pool key {key:?} must be ready and durable"
            );
            assert!(
                self.handover_valid(node, *handover),
                "persisted_in_pool key {key:?} no longer matches acknowledged handover {handover:?}"
            );
        }
        if self.pool_spill_policy.is_some() {
            let mut expected_coverage = HashMap::new();
            let mut stack: Vec<(PrefixKey, u64, bool)> = self
                .index
                .nodes()
                .filter(|node| node.parent.is_none())
                .map(|node| (node.key, 0u64, false))
                .collect();
            while let Some((key, parent_covered, parent_has_row)) = stack.pop() {
                let Some(node) = self.index.node(&key) else {
                    continue;
                };
                let cov = self.eval_node_coverage(node, parent_covered, parent_has_row);
                expected_coverage.insert(key, cov);
                for &child in node.child_keys() {
                    stack.push((child, cov.covered_pages, cov.has_row_ancestor));
                }
            }
            assert_eq!(
                self.pool_coverage, expected_coverage,
                "pool_coverage drifted from top-down index scan"
            );
        } else {
            assert!(
                self.pool_coverage.is_empty(),
                "pool_coverage must be empty without a pool_spill_policy"
            );
        }
        let scanned: usize = self.index.nodes().map(|node| self.clean_slots(node)).sum();
        assert_eq!(
            self.clean_slots, scanned,
            "clean_slots counter ({}) drifted from index scan ({scanned})",
            self.clean_slots
        );
        let scanned_reclaimable = if self.flat || !self.spill || scanned == 0 {
            scanned
        } else {
            let mut blocked = HashSet::new();
            for node in self.index.nodes() {
                if !self.locally_evictable(node) {
                    let mut cursor = node.parent;
                    while let Some(parent) = cursor {
                        if !blocked.insert(parent) {
                            break;
                        }
                        cursor = self.index.node(&parent).and_then(|n| n.parent);
                    }
                }
            }
            self.index
                .nodes()
                .filter(|node| !blocked.contains(&node.key))
                .map(|node| self.clean_slots(node))
                .sum()
        };
        assert_eq!(
            self.reclaimable_clean_slots(),
            scanned_reclaimable,
            "reclaimable_clean_slots ({}) drifted from index scan ({scanned_reclaimable})",
            self.reclaimable_clean_slots()
        );
    }

    fn clean_slots(&self, node: &Node<MemoryRecord>) -> usize {
        if self.locally_evictable(node) {
            node.location.slots()
        } else {
            0
        }
    }

    /// Clean slots whose subtrees contain no un-evictable descendants, so local
    /// leaf-first eviction can actually reclaim them without waiting for a pool put.
    fn reclaimable_clean_slots(&self) -> usize {
        if self.flat || !self.spill || self.clean_slots == 0 {
            return self.clean_slots;
        }
        self.reclaimable_clean_slots
    }

    fn pin_record(&mut self, key: &PrefixKey) -> Result<()> {
        self.update_clean_slots(key, |core| core.index.pin(key))?;
        #[cfg(any(debug_assertions, test))]
        self.assert_clean_slots_invariant();
        Ok(())
    }

    fn unpin_record(&mut self, key: &PrefixKey) -> Result<()> {
        if self.held.contains_key(key) && self.index[key].pins() == 1 {
            return Err(invalid("the retirement still holds this host record"));
        }
        self.update_clean_slots(key, |core| core.index.unpin(key))?;
        #[cfg(any(debug_assertions, test))]
        self.assert_clean_slots_invariant();
        Ok(())
    }

    fn set_spill(&mut self, enabled: bool) {
        if self.spill == enabled {
            return;
        }
        self.spill = enabled;
        self.recompute_clean_slots();
    }

    fn fits(&self, slots: usize) -> bool {
        slots + self.pool.intake_slots() <= self.pool.slot_count()
    }

    fn shortfall(&self, slots: usize) -> usize {
        self.reserve(slots + self.pool.intake_slots())
    }

    fn reserve(&self, slots: usize) -> usize {
        if self.pool.free_slots() >= slots {
            return 0;
        }
        slots.saturating_sub(self.pool.free_slots() + self.reclaimable_clean_slots())
    }

    /// The move of a held record ended: retain cleanly in L1 on warm handover,
    /// drop on pass-through / refusal / leaf-only fallback, or retry on failure.
    fn retired(&mut self, key: &PrefixKey, how: Retirement, offered: &[Retiring]) {
        if self.held.remove(key).is_none() {
            return;
        }
        let _ = self.unpin_record(key);
        self.stats.held[0] += u64::from(how == Retirement::Failed);
        self.stats.progress += 1;
        match how {
            Retirement::Failed => {}
            Retirement::Dropped | Retirement::MovedLeaf => {
                for item in offered {
                    if item.key == *key {
                        continue;
                    }
                    if let Some(node) = self.index.node_mut(&item.key) {
                        node.location.drain_skip_counted = true;
                    }
                    if !self.pass_through {
                        self.mark_persisted_in_pool(item);
                    }
                }
                self.finishing.push(*key);
                self.finish_retired();
            }
            Retirement::Moved => {
                for item in offered {
                    if let Some(node) = self.index.node_mut(&item.key) {
                        node.location.drain_skip_counted = true;
                    }
                }
                if self.pass_through {
                    let mut cursor = Some(*key);
                    while let Some(k) = cursor {
                        let skip_bytes = self.index.node(&k).and_then(|node| {
                            (self.spill
                                && !self.flat
                                && !node.location.drain_skip_counted
                                && self.announced.contains(&k)
                                && !self.persisted_in_pool.contains_key(&k)
                                && self.can_persist_in_pool(node)
                                && !self.spill_eligible_pool_node(node))
                            .then(|| {
                                self.layout
                                    .record_bytes_for(node.tail_pages as u64, node.row)
                            })
                        });
                        if let Some(bytes) = skip_bytes {
                            if let Some(node) = self.index.node_mut(&k) {
                                node.location.drain_skip_counted = true;
                            }
                            self.stats.spill_skipped_unprofitable[1] += 1;
                            self.stats.spill_skipped_unprofitable_bytes[1] += bytes;
                        }
                        self.finishing.push(k);
                        cursor = self
                            .index
                            .node(&k)
                            .and_then(|node| node.parent)
                            .filter(|p| self.index[p].children() == 1);
                    }
                    self.finish_retired();
                } else {
                    for item in offered {
                        self.mark_persisted_in_pool(item);
                    }
                    if self.draining {
                        self.count_unprofitable_drain_skips();
                    }
                }
            }
        }
        #[cfg(any(debug_assertions, test))]
        self.assert_clean_slots_invariant();
    }

    /// Remove the records whose moves ended, once no export pin still reads
    /// them. A record that gained a child meanwhile stays.
    fn finish_retired(&mut self) {
        let mut finishing = std::mem::take(&mut self.finishing);
        finishing.sort_unstable_by_key(|key| std::cmp::Reverse(key.consumed_tokens));
        finishing.dedup();
        let mut waiting = HashSet::new();
        finishing.retain(|key| {
            let Some(node) = self.index.node(key) else {
                return false;
            };
            if node.pinned() || waiting.contains(key) {
                if let Some(parent) = node.parent {
                    waiting.insert(parent);
                }
                return true;
            }
            if node.children() == 0 {
                if let Ok(removed) = self.index.remove(key, |_| false) {
                    if self.draining {
                        for pruned in &removed {
                            if pruned.key != *key
                                && pruned.ready
                                && pruned.location.durable
                                && !pruned.location.drain_skip_counted
                                && !self.persisted_in_pool.contains_key(&pruned.key)
                                && self.announced.contains(&pruned.key)
                                && self.can_persist_in_pool(pruned)
                                && !self.spill_eligible_pool_node(pruned)
                            {
                                let bytes = self
                                    .layout
                                    .record_bytes_for(pruned.tail_pages as u64, pruned.row);
                                self.stats.spill_skipped_unprofitable[1] += 1;
                                self.stats.spill_skipped_unprofitable_bytes[1] += bytes;
                            }
                        }
                    }
                    self.release_removed(&removed);
                    self.stats.progress += 1;
                }
            }
            false
        });
        self.finishing = finishing;
        if self.draining {
            self.prune_unprofitable_drain_leaves();
            self.count_unprofitable_drain_skips();
        }
    }

    fn release(&mut self, record: &MemoryRecord) {
        self.stats.progress += 1;
        self.pool.release(
            record
                .pages
                .iter()
                .chain(record.row.iter().flatten())
                .copied(),
        );
    }

    fn allocate_record(
        &mut self,
        key: PrefixKey,
        bucket: [u8; 16],
        tail_pages: usize,
        row: bool,
    ) -> Result<Option<MemoryRecord>> {
        self.allocate(key, None, bucket, tail_pages, row, true)
    }

    fn complete_record(&mut self, key: &PrefixKey, success: bool) -> Result<()> {
        if success && self.index.node(key).is_some_and(|node| !node.ready) {
            if self.pack_shares && self.index[key].location.packed.is_none() {
                self.pack_shares(key);
            }
            let r = self.index[key].location.replication;
            let packed_dedup = self.index[key].location.packed.as_ref().is_some_and(|p| {
                p.pages.iter().any(|(u, _)| !u.replicas.is_empty())
                    || p.row
                        .as_ref()
                        .is_some_and(|rows| rows.iter().any(|(u, _)| !u.replicas.is_empty()))
            });
            if r.pages || r.row || packed_dedup {
                self.stats.packed_records[0] += 1;
            } else {
                self.stats.per_rank_records[0] += 1;
            }
        }
        self.unpin_record(key)?;
        self.stats.progress += 1;
        if success {
            if !self.index[key].ready {
                self.update_clean_slots(key, |core| core.index.set_ready(key, true))?;
            }
            if let Some(parent) = self.index[key].parent {
                self.thinning.insert(parent);
            }
            self.thin_rows();
            #[cfg(any(debug_assertions, test))]
            self.assert_clean_slots_invariant();
            return Ok(());
        }
        self.remove_record(key)
    }

    /// Copy-out has drained and the unpublished record has no readers.
    fn pack_shares(&mut self, key: &PrefixKey) {
        let layout = &self.layout;
        let pool = &self.pool;
        let record = &mut self.index.node_mut(key).unwrap().location;
        let addresses = record.page_addresses(pool, layout, 0);
        let row = record.row.as_ref().map(|row| pool.addresses(row));
        record.replication = crate::record::identical(layout, &addresses, row.as_deref());
        if record.replication.pages {
            let share = layout.page_share(0) as usize;
            let per_slot = pool.page_bytes() / share;
            let original = record.pages.clone();
            for (i, slot) in record.pages.iter_mut().enumerate() {
                *slot = original[i / per_slot];
            }
            for (source, destination) in
                addresses.iter().zip(record.page_addresses(pool, layout, 0))
            {
                // SAFETY: Only this unpublished record owns these slots; packing moves backwards.
                unsafe {
                    std::ptr::copy(*source as *const u8, destination as *mut u8, share);
                }
            }
            pool.release(
                original
                    .into_iter()
                    .skip(record.pages.len().div_ceil(per_slot)),
            );
        }
        if record.replication.row {
            let row = record.row.as_mut().unwrap();
            let addresses = pool.addresses(row);
            crate::record::copy_row(
                layout,
                &addresses,
                &crate::record::replicated_row_layout(layout),
            );
            pool.release(row.drain((layout.row_share(0) as usize).div_ceil(pool.page_bytes())..));
        }
    }

    /// Release an idle row without changing the record's page storage.
    fn drop_row(&mut self, key: &PrefixKey) -> bool {
        let Some(node) = self.index.node(key) else {
            return true;
        };
        if node.location.row.is_none() {
            return true;
        }
        if !node.ready || node.pinned() {
            return false;
        }
        let parent = node.parent;
        self.thinning.remove(key);
        let row = self.update_clean_slots(key, |core| {
            core.index.drop_row(key);
            let record = &mut core.index.node_mut(key).unwrap().location;
            let row = record.row.take();
            record.replication.row = false;
            if let Some(packed) = record.packed.as_mut() {
                Arc::make_mut(packed).row = None;
            }
            row
        });
        if let Some(row) = row {
            self.pool.release(row);
        }
        self.refresh_same_page_descendants(key);
        self.refresh_ancestors(parent);
        self.stats.progress += 1;
        #[cfg(any(debug_assertions, test))]
        self.assert_clean_slots_invariant();
        true
    }

    fn thin(&mut self, key: &PrefixKey) -> bool {
        let row = self.index.node(key).is_some_and(|node| node.row);
        let dropped = self.drop_row(key);
        self.stats.rows_thinned[0] += u64::from(row && dropped);
        dropped
    }

    fn thin_rows(&mut self) {
        self.thin_rows_for(self.layout.row_slots().saturating_mul(2));
    }

    fn free_retention_slots(&self) -> usize {
        self.pool
            .free_slots()
            .saturating_sub(self.pool.intake_slots())
    }

    fn thin_rows_for(&mut self, headroom: usize) {
        // Intake slots belong to transfers, not checkpoint retention. Reclaim
        // redundant rows before an incoming record evicts reusable endpoints.
        if self.free_retention_slots() > headroom {
            return;
        }
        // A single child does not prove its parent's row useless: a request that
        // branches from the parent (a side request, or history the client renders
        // differently) leaves the parent as the only resume point of the main
        // conversation. Reclaim the least recently used rows first, and only as
        // many as the headroom needs, so recently used parents keep theirs.
        let mut queued = self.index.thinning_order(&mut self.thinning);
        for key in queued.by_ref() {
            if !self.index[&key].row
                || self.index[&key].location.capture_role != crate::CaptureRole::Endpoint
                || !self.index.row_redundant(&key, false)
                || self.index[&key].ready_children() != 1
            {
                continue;
            }
            if !self.index.has_row_below(&key, |n| n.ready && n.row) {
                self.thinning.insert(key);
                continue;
            }
            if !self.thin(&key) {
                self.thinning.insert(key);
            }
            if self.free_retention_slots() > headroom {
                break;
            }
        }
        self.thinning.extend(queued);
    }

    fn mark_durable(&mut self, key: &PrefixKey) -> Result<()> {
        if !self.index.contains(key) {
            return Err(invalid("cannot mark an unindexed host record durable"));
        }
        self.update_clean_slots(key, |core| {
            core.index.node_mut(key).unwrap().location.durable = true;
        });
        self.stats.progress += 1;
        #[cfg(any(debug_assertions, test))]
        self.assert_clean_slots_invariant();
        Ok(())
    }

    fn record(&self, key: &PrefixKey) -> Option<&MemoryRecord> {
        self.index
            .node(key)
            .filter(|node| node.ready)
            .map(|node| &node.location)
    }

    fn remove_record(&mut self, key: &PrefixKey) -> Result<()> {
        let removed = self.index.remove(key, |_| false)?;
        self.release_removed(&removed);
        Ok(())
    }

    /// Batch-remove unpinned, childless-closure records in one index pass,
    /// returning keys from `keys` that remain indexed because they are pinned
    /// or still have surviving children.
    fn remove_records(&mut self, keys: &[PrefixKey]) -> Vec<PrefixKey> {
        if keys.is_empty() {
            return Vec::new();
        }
        let mut unique = Vec::with_capacity(keys.len());
        let mut seen = HashSet::with_capacity(keys.len());
        for &key in keys {
            if seen.insert(key) && self.index.contains(&key) {
                unique.push(key);
            }
        }
        if unique.is_empty() {
            return Vec::new();
        }
        let mut removable = Vec::with_capacity(unique.len());
        let mut removable_set = HashSet::with_capacity(unique.len());
        let mut deferred = Vec::new();
        if !self.flat {
            unique.sort_unstable_by_key(|k| std::cmp::Reverse(k.consumed_tokens));
        }
        for key in unique {
            let Some(node) = self.index.node(&key) else {
                continue;
            };
            if !node.pinned()
                && node
                    .child_keys()
                    .iter()
                    .all(|child| removable_set.contains(child))
            {
                removable_set.insert(key);
                removable.push(key);
            } else {
                deferred.push(key);
            }
        }
        if !removable.is_empty() {
            let pre: HashMap<PrefixKey, (usize, bool)> = removable
                .iter()
                .filter_map(|key| {
                    let node = self.index.node(key)?;
                    Some((*key, (self.clean_slots(node), !self.locally_evictable(node))))
                })
                .collect();
            let nodes = self
                .index
                .remove_nodes(&removable)
                .expect("validated removable memory batch");
            let mut surviving_parents = HashSet::new();
            let mut dirty_removed_per_parent: HashMap<PrefixKey, usize> = HashMap::new();
            for node in &nodes {
                self.thinning.remove(&node.key);
                let was_blocked = self.blocked_children.remove(&node.key).unwrap_or(0) > 0;
                let (node_clean, node_dirty) = pre[&node.key];
                self.clean_slots -= node_clean;
                if !self.flat && self.spill && !was_blocked {
                    self.reclaimable_clean_slots -= node_clean;
                }
                if let Some(parent) = node.parent
                    && !removable_set.contains(&parent)
                {
                    surviving_parents.insert(parent);
                    if node_dirty || was_blocked {
                        *dirty_removed_per_parent.entry(parent).or_insert(0) += 1;
                    }
                }
                self.pool_coverage.remove(&node.key);
                self.persisted_in_pool.remove(&node.key);
                if self.flat {
                    self.evicted.push(node.key);
                }
                self.release(&node.location);
            }
            for (parent, count) in dirty_removed_per_parent {
                for _ in 0..count {
                    self.propagate_subtree_dirty(Some(parent), -1);
                }
            }
            for parent in surviving_parents {
                self.update_clean_slots(&parent, |_| {});
                self.refresh_ancestors(Some(parent));
            }
            #[cfg(any(debug_assertions, test))]
            self.assert_clean_slots_invariant();
        }
        deferred
    }

    fn remove_single_record(&mut self, key: &PrefixKey) -> Result<()> {
        let node = self.index.remove_node(key)?;
        self.release_removed(std::slice::from_ref(&node));
        Ok(())
    }

    fn lookup(&mut self, history: &dyn History, resident: u64, before: u64) -> Option<HostHit> {
        if self.flat {
            return None;
        }
        self.stats.lookups += 1;
        let chain = self
            .index
            .lookup_below(history, resident, before, |node| node.ready)?;
        self.stats.hits += 1;
        let bytes = self.layout.record_bytes(chain.pages as u64);
        Some(HostHit {
            key: chain.key,
            consumed_tokens: chain.consumed_tokens,
            resident_tokens: chain.resident_tokens,
            pages: chain.pages,
            bytes,
            tier: Tier::Dram,
            pooled: false,
            estimated_seconds: bytes as f64 / self.effective_inbound_rate(),
            chain,
        })
    }

    fn fetch_chain(&mut self, chain: &Match, ticket: InboundTicket) -> Result<()> {
        if ticket.key != chain.key {
            return Err(invalid(
                "inbound ticket and host chain name different endpoint keys",
            ));
        }
        let Some((last, _)) = chain.nodes.split_last() else {
            return Err(invalid("host chain names no records"));
        };
        if self
            .inbound
            .values()
            .any(|inbound| inbound.key == ticket.key)
        {
            return Err(invalid("an inbound transfer for this key is in flight"));
        }
        let any_packed = chain.nodes.iter().any(|key| {
            self.index
                .node(key)
                .is_some_and(|n| n.ready && n.location.packed.is_some())
        });
        if any_packed {
            return self.fetch_mixed_chain(chain, ticket);
        }
        let mut slots = Vec::with_capacity(chain.pages);
        let id = self.next_job();
        let mut groups: Vec<(bool, Vec<(PageId, usize)>)> = Vec::new();
        let mut row = None;
        let mut row_replicated = false;
        for (position, key) in chain.nodes.iter().enumerate() {
            let node = self
                .index
                .node(key)
                .ok_or_else(|| invalid("host chain names a record that is not resident"))?;
            if !node.ready {
                return Err(invalid(
                    "host chain names a record whose copy is incomplete",
                ));
            }
            let record = &node.location;
            let skip = if position == 0 { chain.skip_pages } else { 0 };
            if skip > record.pages.len() {
                return Err(invalid(format!(
                    "host chain skips {skip} pages of a {}-page record",
                    record.pages.len()
                )));
            }
            let addresses = record.page_addresses(&self.pool, &self.layout, skip);
            let offset = slots.len();
            slots.extend_from_slice(&addresses);
            if key == last {
                let slot = record
                    .row
                    .as_ref()
                    .ok_or_else(|| invalid("host chain endpoint has no row"))?;
                row = Some((ticket.slot, self.pool.addresses(slot)));
                row_replicated = record.replication.row;
            }
            let ids = ticket
                .pages
                .get(offset..slots.len())
                .ok_or_else(|| invalid("host chain exceeds ticket pages"))?;
            if groups
                .last()
                .is_none_or(|g| g.0 != record.replication.pages)
            {
                groups.push((record.replication.pages, Vec::new()));
            }
            groups
                .last_mut()
                .unwrap()
                .1
                .extend(ids.iter().copied().zip(addresses));
        }
        if slots.len() != ticket.pages.len() || slots.len() != chain.pages {
            return Err(invalid(format!(
                "host chain supplies {} pages for a ticket of {} and a match of {}",
                slots.len(),
                ticket.pages.len(),
                chain.pages
            )));
        }
        for (pinned, key) in chain.nodes.iter().enumerate() {
            if let Err(error) = self.pin_record(key) {
                for key in &chain.nodes[..pinned] {
                    let _ = self.unpin_record(key);
                }
                return Err(error);
            }
        }
        let mut queued = VecDeque::new();
        let last = groups.len() - 1;
        for (i, (packed, pages)) in groups.into_iter().enumerate() {
            let mut group = windows(id, Direction::In, pages, row.clone().filter(|_| i == last));
            for job in &mut group {
                job.replication = crate::record::Replication {
                    pages: packed,
                    row: row_replicated && job.row.is_some(),
                };
                job.window += queued.len() as u32;
            }
            queued.extend(group);
        }
        if chain.pages > 0 {
            self.inbound_rate.started();
            self.active_inbound_rate.started();
        }
        self.inbound.insert(
            id,
            Inbound {
                key: ticket.key,
                nodes: chain.nodes.clone(),
                tokens: chain.consumed_tokens.saturating_sub(chain.resident_tokens),
                pages: chain.pages,
                pending: Pending::new(queued),
            },
        );
        Ok(())
    }

    fn fetch_mixed_chain(&mut self, chain: &Match, ticket: InboundTicket) -> Result<()> {
        let Some((last, _)) = chain.nodes.split_last() else {
            return Err(invalid("host chain names no records"));
        };
        let slab_bytes = self.pool.page_bytes();
        let mut total_pages = 0usize;
        for (position, key) in chain.nodes.iter().enumerate() {
            let node = self
                .index
                .node(key)
                .filter(|n| n.ready)
                .ok_or_else(|| invalid("host chain names an unready record"))?;
            let skip = if position == 0 { chain.skip_pages } else { 0 };
            let page_count = node.location.page_count();
            if skip > page_count {
                return Err(invalid("host chain skips beyond record pages"));
            }
            if key == last && node.location.row.is_none() {
                return Err(invalid("host chain endpoint has no row"));
            }
            total_pages += page_count - skip;
        }
        if total_pages != ticket.pages.len() || total_pages != chain.pages {
            return Err(invalid("mixed host chain disagrees with ticket pages"));
        }
        for (pinned, key) in chain.nodes.iter().enumerate() {
            if let Err(error) = self.pin_record(key) {
                for key in &chain.nodes[..pinned] {
                    let _ = self.unpin_record(key);
                }
                return Err(error);
            }
        }
        let id = self.next_job();
        let mut queued = VecDeque::new();
        let mut page_offset = 0usize;
        for (position, key) in chain.nodes.iter().enumerate() {
            let node = self.index.node(key).unwrap();
            let record = &node.location;
            let skip = if position == 0 { chain.skip_pages } else { 0 };
            let count = record.page_count() - skip;
            let is_last = key == last;
            let ids = &ticket.pages[page_offset..page_offset + count];
            page_offset += count;
            if let Some(packed) = &record.packed {
                let page_addrs = self.pool.addresses(&record.pages);
                let start = packed.first_page + skip as u64;
                let end = packed.first_page + packed.page_count as u64;
                let page_packets: Vec<_> = packed
                    .pages
                    .iter()
                    .filter(|(u, _)| u.logical_index >= start && u.logical_index < end)
                    .map(|(u, off)| crate::codec_copy::PinnedPacket {
                        unit: u.clone(),
                        spans: slab_spans(&page_addrs, slab_bytes, *off, u.stored_length as usize),
                    })
                    .collect();
                let row_packets: Vec<_> = if is_last {
                    let row_addrs = self.pool.addresses(record.row.as_ref().unwrap());
                    packed
                        .row
                        .as_ref()
                        .unwrap()
                        .iter()
                        .map(|(u, off)| crate::codec_copy::PinnedPacket {
                            unit: u.clone(),
                            spans: slab_spans(&row_addrs, slab_bytes, *off, u.stored_length as usize),
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                if ids.is_empty() && is_last {
                    queued.push_back(Job {
                        codec: Some(crate::codec_copy::Window::restore_pinned(0, row_packets)),
                        replication: Default::default(),
                        id,
                        window: queued.len() as u32,
                        direction: Direction::In,
                        pages: Vec::new(),
                        row: Some((ticket.slot, vec![0])),
                    });
                } else {
                    let chunks: Vec<_> = ids.chunks(WINDOW_PAGES).collect();
                    let mut logical_cursor = start;
                    for (idx, chunk) in chunks.iter().enumerate() {
                        let win_end = logical_cursor + chunk.len() as u64;
                        let mut packets: Vec<_> = page_packets
                            .iter()
                            .filter(|p| {
                                p.unit.logical_index >= logical_cursor
                                    && p.unit.logical_index < win_end
                            })
                            .cloned()
                            .collect();
                        let row = if is_last && idx + 1 == chunks.len() {
                            packets.extend(row_packets.iter().cloned());
                            Some((ticket.slot, vec![0]))
                        } else {
                            None
                        };
                        queued.push_back(Job {
                            codec: Some(crate::codec_copy::Window::restore_pinned(
                                logical_cursor,
                                packets,
                            )),
                            replication: Default::default(),
                            id,
                            window: queued.len() as u32,
                            direction: Direction::In,
                            pages: chunk.iter().map(|&p| (p, 0)).collect(),
                            row,
                        });
                        logical_cursor = win_end;
                    }
                }
            } else {
                let addresses = record.page_addresses(&self.pool, &self.layout, skip);
                let row = is_last.then(|| {
                    (
                        ticket.slot,
                        self.pool.addresses(record.row.as_ref().unwrap()),
                    )
                });
                let mut group = windows(
                    id,
                    Direction::In,
                    ids.iter().copied().zip(addresses),
                    row,
                );
                for job in &mut group {
                    job.replication = crate::record::Replication {
                        pages: record.replication.pages,
                        row: record.replication.row && job.row.is_some(),
                    };
                    job.window += queued.len() as u32;
                }
                queued.extend(group);
            }
        }
        if chain.pages > 0 {
            self.inbound_rate.started();
            self.active_inbound_rate.started();
        }
        self.inbound.insert(
            id,
            Inbound {
                key: ticket.key,
                nodes: chain.nodes.clone(),
                tokens: chain.consumed_tokens.saturating_sub(chain.resident_tokens),
                pages: chain.pages,
                pending: Pending::new(queued),
            },
        );
        Ok(())
    }

    /// Effective DRAM inbound transfer rate (bytes/sec), clamped above `dram_min_rate`.
    fn effective_inbound_rate(&self) -> f64 {
        self.inbound_rate.get().max(self.dram_min_rate).max(1.0)
    }

    /// Account for one completed window; a reply for a job this store did not
    /// submit is ignored.
    fn absorb(&mut self, reply: Reply) {
        if let Some(outbound) = self.outbound.get_mut(&reply.id) {
            self.outbound_rate.observe(reply.bytes, reply.elapsed);
            outbound.pending.absorb(reply);
        } else if let Some(inbound) = self.inbound.get_mut(&reply.id) {
            if inbound.pages > 0 && reply.result.is_ok() {
                self.inbound_rate.observe(reply.bytes, reply.elapsed);
                self.active_inbound_rate
                    .observe(reply.bytes, reply.active_elapsed());
            }
            inbound.pending.absorb(reply);
        }
    }

    /// Submit queued windows, restores before copy-outs. A refused window
    /// waits for a reply to free the queue, unless nothing is in flight to
    /// produce one: then its record fails.
    fn pump(&mut self, submit: &mut impl FnMut(Job) -> Result<()>) {
        let ids: Vec<JobId> = self.inbound.keys().copied().collect();
        for id in ids {
            let refused = self
                .inbound
                .get_mut(&id)
                .and_then(|inbound| inbound.pending.pump(submit));
            if let Some(error) = refused
                && self.in_flight_jobs() == 0
                && let Some(inbound) = self.inbound.get_mut(&id)
            {
                inbound.pending.fail(error);
            }
            // Drain inbound restores FIFO per request so a burst of concurrent
            // restores completes one-by-one rather than interleaving round-robin
            // behind CopyEngineGate stalls. Once the head restore has submitted
            // its final queued window, the next restore pipelines seamlessly.
            if self
                .inbound
                .get(&id)
                .is_some_and(|inbound| !inbound.pending.queued.is_empty())
            {
                break;
            }
        }
        let ids: Vec<JobId> = self.outbound.keys().copied().collect();
        for id in ids {
            let refused = self
                .outbound
                .get_mut(&id)
                .and_then(|outbound| outbound.pending.pump(submit));
            if let Some(error) = refused
                && self.in_flight_jobs() == 0
                && let Some(outbound) = self.outbound.get_mut(&id)
            {
                outbound.pending.fail(error);
            }
        }
    }

    /// Finish every record whose windows have all replied, then start the
    /// publications that waited for a finished copy-out.
    fn settle(&mut self, events: &mut Vec<StoreEvent>) {
        let done: Vec<JobId> = self
            .outbound
            .iter()
            .filter(|(_, outbound)| outbound.pending.done())
            .map(|(id, _)| *id)
            .collect();
        for id in done {
            if let Some(outbound) = self.outbound.remove(&id) {
                self.finish_outbound(outbound, events);
            }
        }
        let done: Vec<JobId> = self
            .inbound
            .iter()
            .filter(|(_, inbound)| inbound.pending.done())
            .map(|(id, _)| *id)
            .collect();
        for id in done {
            if let Some(inbound) = self.inbound.remove(&id) {
                self.finish_inbound(inbound, events);
            }
        }
        self.thin_rows();
    }

    fn finish_outbound(&mut self, outbound: Outbound, events: &mut Vec<StoreEvent>) {
        self.stats.progress += 1;
        let Outbound {
            checkpoint,
            key,
            first_page,
            tail_pages,
            captures,
            pending,
            refill,
        } = outbound;
        let result = if refill {
            let result = match pending.error {
                None => {
                    if self.async_host_codec && self.index[&key].location.packed.is_some() {
                        let row_addrs = self.index[&key]
                            .location
                            .row
                            .as_ref()
                            .map(|slots| self.pool.addresses(slots));
                        self.compressing.insert(key);
                        self.pending_compress.push_back(CompressTask {
                            checkpoint,
                            key,
                            refill: true,
                            raw_bytes: pending.bytes,
                            first_page: 0,
                            tail_pages: 0,
                            page_addrs: Vec::new(),
                            row_addrs,
                        });
                        return;
                    } else if let Some(direct) = captures.first().and_then(|c| c.take_direct()) {
                        match direct {
                            Ok((_, _, row_dir, row_keep)) => {
                                let row_slots = self.index[&key].location.row.as_mut().unwrap();
                                if row_keep < row_slots.len() {
                                    self.pool.release(row_slots.drain(row_keep..));
                                }
                                if let Some(packed) = self.index[&key].location.packed.as_mut() {
                                    Arc::make_mut(packed).row = Some(row_dir);
                                }
                            }
                            Err(msg) => {
                                self.pool
                                    .release(self.index[&key].location.row.take().unwrap());
                                self.stats.store_failed += 1;
                                self.index
                                    .set_ready(&key, true)
                                    .expect("refill holds the indexed record");
                                self.unpin_record(&key).expect("refill owns a pin");
                                events.push(StoreEvent::Stored {
                                    checkpoint,
                                    key,
                                    result: Err(invalid(msg)),
                                });
                                self.start_deferred(&key, events);
                                return;
                            }
                        }
                    }
                    self.update_clean_slots(&key, |core| {
                        core.index[&key].row = true;
                    });
                    self.stats.row_refills += 1;
                    self.stats.bytes_out += pending.bytes;
                    Ok(pending.bytes)
                }
                Some(error) => {
                    self.pool
                        .release(self.index[&key].location.row.take().unwrap());
                    self.stats.store_failed += 1;
                    Err(error)
                }
            };
            self.index
                .set_ready(&key, true)
                .expect("refill holds the indexed record");
            self.unpin_record(&key).expect("refill owns a pin");
            #[cfg(any(debug_assertions, test))]
            self.assert_clean_slots_invariant();
            result
        } else {
            match pending.error {
                None => {
                    let row_addrs = self.index[&key]
                        .location
                        .row
                        .as_ref()
                        .map(|slots| self.pool.addresses(slots));
                    if self.async_host_codec
                        && crate::shared::packed::fits_units(
                            tail_pages,
                            row_addrs.is_some(),
                            self.layout.ranks.len(),
                        )
                    {
                        let page_addrs = self.pool.addresses(&self.index[&key].location.pages);
                        zero_raw_page_gaps(&self.layout, &page_addrs);
                        self.compressing.insert(key);
                        self.pending_compress.push_back(CompressTask {
                            checkpoint,
                            key,
                            refill: false,
                            raw_bytes: pending.bytes,
                            first_page,
                            tail_pages,
                            page_addrs,
                            row_addrs,
                        });
                        return;
                    } else {
                        let mut direct_err = None;
                        if let Some(direct) = captures.first().and_then(|c| c.take_direct()) {
                            let node = self.index.node_mut(&key).unwrap();
                            let page_count = tail_pages;
                            let record = &mut node.location;
                            match direct {
                                Ok((page_dir, page_keep, row_dir, row_keep)) => {
                                    if page_keep < record.pages.len() {
                                        self.pool.release(record.pages.drain(page_keep..));
                                    }
                                    let row_dir = record.row.as_mut().map(|row_slots| {
                                        if row_keep < row_slots.len() {
                                            self.pool.release(row_slots.drain(row_keep..));
                                        }
                                        row_dir
                                    });
                                    record.packed = Some(Arc::new(PackedMemory {
                                        first_page,
                                        page_count,
                                        pages: page_dir,
                                        row: row_dir,
                                    }));
                                }
                                Err(msg) => {
                                    direct_err = Some(invalid(msg));
                                }
                            }
                        }
                        if let Some(error) = direct_err {
                            self.stats.store_failed += 1;
                            if let Err(removal) = self.complete_record(&key, false) {
                                Err(invalid(format!("{error}; {removal}")))
                            } else {
                                Err(error)
                            }
                        } else {
                            match self.complete_record(&key, true) {
                                Ok(()) => {
                                    self.stats.stored += 1;
                                    self.stats.bytes_out += pending.bytes;
                                    Ok(pending.bytes)
                                }
                                Err(error) => Err(error),
                            }
                        }
                    }
                }
                Some(error) => {
                    self.stats.store_failed += 1;
                    if let Err(removal) = self.complete_record(&key, false) {
                        Err(invalid(format!("{error}; {removal}")))
                    } else {
                        Err(error)
                    }
                }
            }
        };
        events.push(StoreEvent::Stored {
            checkpoint,
            key,
            result,
        });
        self.start_deferred(&key, events);
    }

    /// Start the publications that waited for `finished`. One that cannot
    /// start fails with an event, and the publications waiting for it follow
    /// in turn, so nothing waits for a key whose copy-out will never finish.
    fn start_deferred(&mut self, finished: &PrefixKey, events: &mut Vec<StoreEvent>) {
        let mut finished = vec![*finished];
        while let Some(parent) = finished.pop() {
            let mut waiting = Vec::new();
            self.deferred.retain(|(waited, checkpoint)| {
                if *waited == parent {
                    waiting.push(checkpoint.clone());
                    false
                } else {
                    true
                }
            });
            for checkpoint in waiting {
                // The ancestor that finished may have failed, leaving a deeper one
                // still copying out to wait for.
                if let ParentChoice::Waiting(ancestor) = self.select_parent(&checkpoint) {
                    self.deferred.push((ancestor, checkpoint));
                    continue;
                }
                let (parent, tail) = self.shape(&checkpoint);
                let result = match self.start_record(
                    &checkpoint,
                    parent,
                    tail,
                    true,
                    self.needs_row(&checkpoint, parent),
                ) {
                    Ok(true) => {
                        self.count_copy(&checkpoint, parent, tail.len());
                        continue;
                    }
                    Ok(false) => {
                        events.push(StoreEvent::Deferred {
                            checkpoint: checkpoint.id,
                            reason: StoreReason::Slabs,
                        });
                        finished.push(checkpoint.key);
                        continue;
                    }
                    Err(error) => Err(error),
                };
                self.stats.store_failed += 1;
                events.push(StoreEvent::Stored {
                    checkpoint: checkpoint.id,
                    key: checkpoint.key,
                    result,
                });
                finished.push(checkpoint.key);
            }
        }
    }

    fn finish_inbound(&mut self, inbound: Inbound, events: &mut Vec<StoreEvent>) {
        self.stats.progress += 1;
        let Inbound {
            key,
            nodes,
            tokens,
            pending,
            pages: _,
        } = inbound;
        for node in &nodes {
            let _ = self.unpin_record(node);
        }
        let result = match pending.error {
            None => {
                for node in &nodes {
                    self.index.access(node);
                }
                if let Some(key) = nodes.last() {
                    self.index.touch_ancestors(key);
                }
                self.stats.fetched += 1;
                self.stats.restores_by_tier[crate::Tier::Dram as usize] += 1;
                self.stats.bytes_in += pending.bytes;
                self.stats.reused_tokens += tokens;
                Ok(pending.bytes)
            }
            Some(error) => {
                self.stats.fetch_failed += 1;
                Err(error)
            }
        };
        events.push(StoreEvent::Fetched { key, result });
    }

    /// Drop every transfer in progress: unready records leave the index and
    /// pinned chains are released. No event follows.
    fn abandon(&mut self) {
        self.deferred.clear();
        let outbound = std::mem::take(&mut self.outbound);
        for (_, mut outbound) in outbound {
            outbound.pending.error = Some(invalid("host copy abandoned"));
            self.finish_outbound(outbound, &mut Vec::new());
        }
        let inbound = std::mem::take(&mut self.inbound);
        for (_, inbound) in inbound {
            for node in &inbound.nodes {
                let _ = self.unpin_record(node);
            }
        }
    }

    fn resident_bytes(&self) -> u64 {
        let pages = (self.pool.slot_count() - self.pool.free_slots()) as u64;
        pages * self.pool.page_bytes() as u64
    }

    fn stats(&self) -> StoreStats {
        let mut path = HashSet::new();
        for tip in self.held.keys() {
            let mut cursor = Some(*tip);
            while let Some(key) = cursor {
                if !path.insert(key) {
                    break;
                }
                cursor = self.index[&key].parent;
            }
        }
        let slots: usize = path
            .iter()
            .map(|key| self.index[key].location.slots())
            .sum();
        StoreStats {
            retirement_pinned_bytes: slots as u64 * self.pool.page_bytes() as u64,
            outbound_in_flight: self.outbound.len() + self.deferred.len(),
            inbound_in_flight: self.inbound.len(),
            memory_records: self.index.len(),
            slots_used: self.pool.slot_count() - self.pool.free_slots(),
            slots_total: self.pool.slot_count(),
            intake_slots: self.pool.intake_slots(),
            memory_bytes: self.resident_bytes(),
            outbound_rate: self.outbound_rate.get(),
            inbound_rate: self.effective_inbound_rate(),
            ..self.stats
        }
    }
}

/// Split a record into transfer windows of at most [`WINDOW_PAGES`] pages,
/// attaching the row to the last one. A row alone needs one window. An empty
/// link needs none.
fn windows(
    id: JobId,
    direction: Direction,
    pages: impl IntoIterator<Item = (PageId, usize)>,
    row: Option<(StateSlotId, Vec<usize>)>,
) -> VecDeque<Job> {
    let pages: Vec<(PageId, usize)> = pages.into_iter().collect();
    let mut queued = VecDeque::with_capacity(pages.len().div_ceil(WINDOW_PAGES).max(1));
    let mut chunks = pages.chunks(WINDOW_PAGES).peekable();
    while let Some(chunk) = chunks.next() {
        let last = chunks.peek().is_none();
        queued.push_back(Job {
            codec: None,
            replication: Default::default(),
            id,
            window: queued.len() as u32,
            direction,
            pages: chunk.to_vec(),
            row: if last { row.clone() } else { None },
        });
    }
    if queued.is_empty() && row.is_some() {
        queued.push_back(Job {
            codec: None,
            replication: Default::default(),
            id,
            window: 0,
            direction,
            pages: Vec::new(),
            row,
        });
    }
    queued
}

struct HashingState {
    /// Active hash jobs that each hold one pin on this record.
    in_flight: usize,
    /// Pending notice for the active hash job; cleared if `Gone` invalidated it.
    notice: Option<NodeNotice>,
    /// Replacement notice received while an invalidated hash job was still draining.
    rehash: Option<NodeNotice>,
}

/// What a memory store keeps to announce its records and serve them as exports.
struct Announce {
    view: TierView,
    hasher: HostFiller<PrefixKey>,
    /// Ready records being hashed, pinned until every in-flight hash job completes.
    hashing: HashMap<PrefixKey, HashingState>,
    /// The checksums committed with each announced record.
    sums: HashMap<PrefixKey, Arc<RecordSums>>,
    releases: Releases,
}

impl Drop for Announce {
    fn drop(&mut self) {
        self.hasher.join();
    }
}

#[cfg(feature = "codec")]
fn host_compress_pool() -> Result<&'static rayon::ThreadPool> {
    crate::shared::codec::cpu_pool().map_err(|e| invalid(e.to_string()))
}

fn zero_raw_page_gaps(layout: &Layout, page_addrs: &[usize]) {
    for &slab in page_addrs {
        for (r, rank) in layout.ranks.iter().enumerate() {
            let share = layout.page_share(r) as usize;
            let base = slab + rank.page_offset as usize;
            let mut cursor = 0usize;
            for (&off, &len) in rank.plane_offsets.iter().zip(&rank.plane_bytes) {
                let start = off as usize;
                let end = start + len as usize;
                if start > cursor {
                    // SAFETY: outbound owns these pinned, unpublished raw slabs.
                    unsafe {
                        std::ptr::write_bytes((base + cursor) as *mut u8, 0, start - cursor);
                    }
                }
                cursor = end;
            }
            if share > cursor {
                // SAFETY: outbound owns these pinned, unpublished raw slabs.
                unsafe {
                    std::ptr::write_bytes((base + cursor) as *mut u8, 0, share - cursor);
                }
            }
        }
    }
}

/// Upper bound on page scratch retained during one background CPU compression wave.
/// Every encoded page share is at most its raw share, so compacting wave-by-wave into
/// the record's own slabs never overtakes unread pages and avoids checkpoint-sized scratch.
pub const CPU_COMPRESS_PAGE_SCRATCH_BYTES: usize = 16 << 20;

#[cfg(feature = "codec")]
#[derive(Default)]
struct CompressScratch {
    page_out: Vec<Vec<u8>>,
}

#[cfg_attr(not(feature = "codec"), allow(dead_code))]
struct CompressTask {
    checkpoint: CheckpointId,
    key: PrefixKey,
    refill: bool,
    raw_bytes: u64,
    first_page: u64,
    tail_pages: usize,
    page_addrs: Vec<usize>,
    row_addrs: Option<Vec<usize>>,
}

#[cfg(feature = "codec")]
struct PackedDirs {
    page_dir: Vec<(crate::shared::wire::PackedUnit, usize)>,
    page_keep: usize,
    row_dir: Option<(Vec<(crate::shared::wire::PackedUnit, usize)>, usize)>,
}

#[cfg(feature = "codec")]
struct CompressedRecord {
    checkpoint: CheckpointId,
    key: PrefixKey,
    refill: bool,
    raw_bytes: u64,
    first_page: u64,
    tail_pages: usize,
    scratch: CompressScratch,
    result: std::result::Result<PackedDirs, String>,
}

#[cfg(feature = "codec")]
struct AsyncCompressor {
    encoder: crate::codec_copy::HostEncoder,
    layout: Arc<Layout>,
    slab_bytes: usize,
    tx: mpsc::Sender<CompressedRecord>,
    rx: mpsc::Receiver<CompressedRecord>,
    active: Arc<(Mutex<usize>, Condvar)>,
    scratch: Option<CompressScratch>,
    queue: VecDeque<CompressTask>,
}

#[cfg(feature = "codec")]
impl AsyncCompressor {
    fn new(encoder: crate::codec_copy::HostEncoder, layout: Arc<Layout>, slab_bytes: usize) -> Self {
        let (tx, rx) = mpsc::channel();
        Self {
            encoder,
            layout,
            slab_bytes,
            tx,
            rx,
            active: Arc::new((Mutex::new(0), Condvar::new())),
            scratch: Some(CompressScratch::default()),
            queue: VecDeque::new(),
        }
    }

    fn is_idle(&self) -> bool {
        self.queue.is_empty()
            && *self.active.0.lock().unwrap_or_else(PoisonError::into_inner) == 0
    }

    fn pump_spawns(&mut self) {
        let Some(scratch) = self.scratch.take() else {
            return;
        };
        let Some(task) = self.queue.pop_front() else {
            self.scratch = Some(scratch);
            return;
        };
        let Ok(pool) = host_compress_pool() else {
            self.scratch = Some(scratch);
            let _ = self.tx.send(CompressedRecord {
                checkpoint: task.checkpoint,
                key: task.key,
                refill: task.refill,
                raw_bytes: task.raw_bytes,
                first_page: task.first_page,
                tail_pages: task.tail_pages,
                scratch: CompressScratch::default(),
                result: Err("host KV compression pool unavailable".into()),
            });
            return;
        };
        {
            let mut active = self.active.0.lock().unwrap_or_else(PoisonError::into_inner);
            *active += 1;
        }
        let encoder = self.encoder.clone();
        let layout = self.layout.clone();
        let slab_bytes = self.slab_bytes;
        let tx = self.tx.clone();
        let active = self.active.clone();
        struct ActiveGuard(Arc<(Mutex<usize>, Condvar)>);
        impl Drop for ActiveGuard {
            fn drop(&mut self) {
                let mut count = self.0.0.lock().unwrap_or_else(PoisonError::into_inner);
                *count = count.saturating_sub(1);
                if *count == 0 {
                    self.0.1.notify_all();
                }
            }
        }
        pool.spawn(move || {
            let _guard = ActiveGuard(active);
            let record = encode_host_task(pool, &encoder, &layout, slab_bytes, scratch, task);
            let _ = tx.send(record);
        });
    }
}

#[cfg(feature = "codec")]
impl Drop for AsyncCompressor {
    fn drop(&mut self) {
        let mut count = self.active.0.lock().unwrap_or_else(PoisonError::into_inner);
        while *count > 0 {
            count = self
                .active
                .1
                .wait(count)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }
}

#[cfg(feature = "codec")]
fn encode_host_task(
    pool: &rayon::ThreadPool,
    encoder: &crate::codec_copy::HostEncoder,
    layout: &Layout,
    slab_bytes: usize,
    mut scratch: CompressScratch,
    task: CompressTask,
) -> CompressedRecord {
    use crate::shared::wire::{PackedUnit, packed_unit::Kind};
    use rayon::prelude::*;

    let start = Instant::now();
    let ranks = layout.ranks.len();
    let page_jobs = task.page_addrs.len() * ranks;

    let mut stored_bytes = 0u64;
    let encode_result = (|| -> std::result::Result<PackedDirs, String> {
        let (page_dir, page_keep) = if page_jobs > 0 {
            let max_pkt = encoder.page.max_packet();
            let wave_pages = (CPU_COMPRESS_PAGE_SCRATCH_BYTES / (ranks * max_pkt).max(1))
                .clamp(1, 32)
                .min(task.page_addrs.len());
            let wave_jobs = wave_pages * ranks;
            if scratch.page_out.len() < wave_jobs {
                scratch.page_out.resize_with(wave_jobs, || vec![0u8; max_pkt]);
            }
            for buf in &mut scratch.page_out[..wave_jobs] {
                if buf.len() < max_pkt {
                    buf.resize(max_pkt, 0);
                }
            }
            let mut page_dir = Vec::with_capacity(page_jobs);
            let mut out_offset = 0usize;
            for wave_start in (0..task.page_addrs.len()).step_by(wave_pages) {
                let wave_end = (wave_start + wave_pages).min(task.page_addrs.len());
                let cur_jobs = (wave_end - wave_start) * ranks;
                let results: Vec<std::result::Result<(PackedUnit, usize), String>> = scratch
                    .page_out[..cur_jobs]
                    .par_iter_mut()
                    .enumerate()
                    .map(|(idx, out)| {
                        let p = wave_start + idx / ranks;
                        let r = idx % ranks;
                        let share = layout.page_share(r) as usize;
                        let ptr = (task.page_addrs[p] + layout.ranks[r].page_offset as usize)
                            as *const u8;
                        // SAFETY: unpublished pinned record exclusively owned by this task;
                        // prior waves wrote strictly within `[0..wave_start * slab_bytes)`.
                        let raw = unsafe { std::slice::from_raw_parts(ptr, share) };
                        let base = PackedUnit {
                            kind: Kind::Page as i32,
                            logical_index: task.first_page + p as u64,
                            stored_rank: r as u32,
                            ..Default::default()
                        };
                        encoder
                            .page
                            .encode_capture(base, &encoder.profile, raw, out, None)
                            .map_err(|e| e.to_string())
                    })
                    .collect();
                let mut writes: Vec<(usize, usize, usize)> = Vec::with_capacity(cur_jobs);
                let mut page_kept: Vec<(usize, PackedUnit, usize)> = Vec::with_capacity(ranks);
                let mut results_iter = results.into_iter().enumerate();
                for _ in wave_start..wave_end {
                    page_kept.clear();
                    for _ in 0..ranks {
                        let (idx, res) = results_iter.next().unwrap();
                        let (unit, used) = res?;
                        if ranks > 1
                            && let Some((_, existing, _)) =
                                page_kept.iter_mut().find(|(k_idx, k_unit, k_used)| {
                                    *k_used == used
                                        && crate::codec_copy::units_metadata_match(k_unit, &unit)
                                        && scratch.page_out[*k_idx][..*k_used]
                                            == scratch.page_out[idx][..used]
                                })
                        {
                            crate::codec_copy::merge_replicas(existing, &unit);
                        } else {
                            page_kept.push((idx, unit, used));
                        }
                    }
                    for (idx, unit, used) in page_kept.drain(..) {
                        stored_bytes += unit.stored_length;
                        page_dir.push((unit, out_offset));
                        writes.push((idx, out_offset, used));
                        out_offset += used;
                    }
                }
                debug_assert!(out_offset <= wave_end * slab_bytes);
                writes.par_iter().for_each(|&(idx, start, used)| {
                    // SAFETY: reads for `wave_start..wave_end` finished above and every
                    // wave entry writes a disjoint range inside `task.page_addrs[..wave_end]`.
                    unsafe {
                        crate::codec_copy::write_to_slabs(
                            &task.page_addrs,
                            slab_bytes,
                            start,
                            &scratch.page_out[idx][..used],
                        );
                    }
                });
            }
            (page_dir, out_offset.div_ceil(slab_bytes))
        } else {
            (Vec::new(), 0)
        };

        let row_dir = if let Some(row_addrs) = &task.row_addrs {
            // Release page-wave buffers before row allocation so page and row scratch never
            // overlap in peak memory (matching `helios::runtime_core::memory` budgeting).
            scratch.page_out.clear();
            scratch.page_out.shrink_to_fit();
            // Encode one rank at a time using one shared raw+packet staging pair (each
            // rank already parallelizes internally across `pool`) and drop the transient
            // buffers once compacted so row scratch is never retained across checkpoints.
            let max_pkt = encoder.row.max_packet();
            let row_orig = encoder.row.original_bytes();
            let mut row_raw = vec![0u8; row_orig];
            let mut row_buf = vec![0u8; max_pkt];
            let mut encoded_rows: Vec<(PackedUnit, Vec<u8>)> = Vec::with_capacity(ranks);
            for r in 0..ranks {
                let share = layout.page_share(r) as usize;
                let row_bytes = layout.ranks[r].row_bytes as usize;
                let mut off = 0usize;
                for &slot_addr in row_addrs {
                    if off >= row_bytes {
                        break;
                    }
                    let take = (row_bytes - off).min(share);
                    let src = (slot_addr + layout.ranks[r].page_offset as usize) as *const u8;
                    // SAFETY: unpublished pinned row slabs exclusively owned by this task.
                    let slice = unsafe { std::slice::from_raw_parts(src, take) };
                    row_raw[off..off + take].copy_from_slice(slice);
                    off += take;
                }
                if row_orig > row_bytes {
                    row_raw[row_bytes..row_orig].fill(0);
                }
                let base = PackedUnit {
                    kind: Kind::Row as i32,
                    logical_index: 0,
                    stored_rank: r as u32,
                    ..Default::default()
                };
                let (unit, used) = encoder
                    .row
                    .encode_capture(base, &encoder.profile, &row_raw, &mut row_buf, Some(pool))
                    .map_err(|e| e.to_string())?;
                if ranks > 1
                    && let Some((existing, _)) = encoded_rows.iter_mut().find(|(k_unit, k_bytes)| {
                        crate::codec_copy::units_metadata_match(k_unit, &unit)
                            && k_bytes.as_slice() == &row_buf[..used]
                    })
                {
                    crate::codec_copy::merge_replicas(existing, &unit);
                } else {
                    stored_bytes += unit.stored_length;
                    encoded_rows.push((unit, row_buf[..used].to_vec()));
                }
            }
            drop(row_raw);
            drop(row_buf);
            let slices: Vec<(&PackedUnit, &[u8])> = encoded_rows
                .iter()
                .map(|(unit, bytes)| (unit, bytes.as_slice()))
                .collect();
            // SAFETY: all raw row reads have finished; we now compact into `row_addrs`.
            Some(unsafe { write_packed_into_slabs(row_addrs, slab_bytes, &slices, true) })
        } else {
            None
        };

        Ok(PackedDirs {
            page_dir,
            page_keep,
            row_dir,
        })
    })();

    if let Some(counters) = &encoder.counters {
        let mut totals = counters.lock().unwrap_or_else(PoisonError::into_inner);
        totals.transform_ns += start.elapsed().as_nanos() as u64;
        match &encode_result {
            Ok(_) => {
                totals.original_bytes +=
                    (task.page_addrs.len() * ranks) as u64 * encoder.page.original_bytes() as u64;
                if task.row_addrs.is_some() {
                    totals.original_bytes += ranks as u64 * encoder.row.original_bytes() as u64;
                }
                totals.stored_bytes += stored_bytes;
            }
            Err(_) => {
                totals.failed_windows += 1;
            }
        }
    }

    CompressedRecord {
        checkpoint: task.checkpoint,
        key: task.key,
        refill: task.refill,
        raw_bytes: task.raw_bytes,
        first_page: task.first_page,
        tail_pages: task.tail_pages,
        scratch,
        result: encode_result,
    }
}

pub struct MemoryStore {
    // Dropped first: checksum, async compression, and copy threads access slabs the core owns.
    announce: Option<Announce>,
    #[cfg(feature = "codec")]
    compressor: Option<AsyncCompressor>,
    transfers: SharedCopier,
    core: Core,
    /// Reply scratch reused across polls.
    replies: Vec<Reply>,
    /// Completions produced outside `poll`, delivered by the next `poll`.
    events: Vec<StoreEvent>,
}

impl MemoryStore {
    /// A standalone store whose index mirrors the GPU checkpoint tree.
    pub fn new(identity: [u8; 32], pool: SlabPool, transfers: SharedCopier) -> Result<Self> {
        Self::open(identity, pool, transfers, false, false)
    }

    /// A store inside a composite: every node is a root and the composite's
    /// disk index owns parent links.
    pub fn new_flat(identity: [u8; 32], pool: SlabPool, transfers: SharedCopier) -> Result<Self> {
        Self::open(identity, pool, transfers, true, false)
    }

    /// Configure the minimum DRAM inbound restore bandwidth floor (bytes/sec)
    /// applied to online lookup estimates and reported `inbound_rate` stats.
    pub fn set_dram_min_rate(&mut self, bytes_per_sec: f64) {
        if bytes_per_sec.is_finite() && bytes_per_sec >= 0.0 {
            self.core.dram_min_rate = bytes_per_sec;
        }
    }

    pub(crate) fn open(
        identity: [u8; 32],
        pool: SlabPool,
        transfers: SharedCopier,
        flat: bool,
        pass_through: bool,
    ) -> Result<Self> {
        #[cfg(feature = "codec")]
        let (layout, codec_enabled, async_encoder) = {
            let guard = transfers.lock().unwrap_or_else(PoisonError::into_inner);
            let async_encoder = if pool.rank_parts().is_none() {
                guard.async_host_codec()
            } else {
                None
            };
            (
                guard.layout().clone(),
                guard.codec_profile().is_some(),
                async_encoder,
            )
        };
        #[cfg(not(feature = "codec"))]
        let (layout, codec_enabled) = {
            let guard = transfers.lock().unwrap_or_else(PoisonError::into_inner);
            (guard.layout().clone(), guard.codec_profile().is_some())
        };
        if pool.page_bytes() as u64 != layout.page_record_bytes {
            return Err(invalid("slot size disagrees with the record layout"));
        }
        let mut core = Core::new(identity, pool, layout, flat);
        core.pass_through = pass_through;
        core.codec_enabled = codec_enabled;
        #[cfg(feature = "codec")]
        let compressor = {
            let slab_bytes = core.pool.page_bytes();
            async_encoder.map(|enc| {
                core.async_host_codec = true;
                core.pack_shares = false;
                AsyncCompressor::new(enc, core.layout.clone(), slab_bytes)
            })
        };
        Ok(Self {
            core,
            announce: None,
            #[cfg(feature = "codec")]
            compressor,
            transfers,
            replies: Vec::new(),
            events: Vec::new(),
        })
    }

    pub(crate) fn compressing_slots(&self) -> usize {
        self.core
            .compressing
            .iter()
            .filter_map(|key| self.core.index.node(key))
            .map(|node| node.location.slots())
            .sum()
    }

    #[cfg(not(feature = "codec"))]
    fn drain_compressed(&mut self, _events: &mut Vec<StoreEvent>) {}

    #[cfg(feature = "codec")]
    fn drain_compressed(&mut self, events: &mut Vec<StoreEvent>) {
        let mut completed = Vec::new();
        {
            let Some(compressor) = self.compressor.as_mut() else {
                return;
            };
            while let Some(task) = self.core.pending_compress.pop_front() {
                compressor.queue.push_back(task);
            }
            while let Ok(done) = compressor.rx.try_recv() {
                completed.push(done);
            }
        }
        for mut rec in completed {
            let scratch = std::mem::take(&mut rec.scratch);
            if let Some(compressor) = self.compressor.as_mut() {
                // Release wave scratch once the queue drains so idle replicas retain 0 B.
                compressor.scratch = Some(if compressor.queue.is_empty() {
                    CompressScratch::default()
                } else {
                    scratch
                });
            }
            let key = rec.key;
            self.apply_compressed(rec, events);
            self.core.start_deferred(&key, events);
        }
        if let Some(compressor) = self.compressor.as_mut() {
            compressor.pump_spawns();
        }
    }

    #[cfg(feature = "codec")]
    fn apply_compressed(&mut self, rec: CompressedRecord, events: &mut Vec<StoreEvent>) {
        self.core.compressing.remove(&rec.key);
        self.core.stats.progress += 1;
        if self.core.index.node(&rec.key).is_none() {
            return;
        }
        if rec.refill {
            let result = match rec.result {
                Ok(dirs) => {
                    if let (Some(row_slots), Some((row_dir, row_keep))) = (
                        self.core.index[&rec.key].location.row.as_mut(),
                        dirs.row_dir,
                    ) {
                        if row_keep < row_slots.len() {
                            self.core.pool.release(row_slots.drain(row_keep..));
                        }
                        if let Some(packed) = self.core.index[&rec.key].location.packed.as_mut() {
                            Arc::make_mut(packed).row = Some(row_dir);
                        }
                    }
                    self.core.update_clean_slots(&rec.key, |core| {
                        core.index[&rec.key].row = true;
                    });
                    self.core.stats.row_refills += 1;
                    self.core.stats.bytes_out += rec.raw_bytes;
                    Ok(rec.raw_bytes)
                }
                Err(msg) => {
                    if let Some(row_slots) = self.core.index[&rec.key].location.row.take() {
                        self.core.pool.release(row_slots);
                    }
                    self.core.stats.store_failed += 1;
                    Err(invalid(msg))
                }
            };
            let _ = self.core.index.set_ready(&rec.key, true);
            let _ = self.core.unpin_record(&rec.key);
            #[cfg(any(debug_assertions, test))]
            self.core.assert_clean_slots_invariant();
            events.push(StoreEvent::Stored {
                checkpoint: rec.checkpoint,
                key: rec.key,
                result,
            });
            return;
        }

        let result = match rec.result {
            Ok(dirs) => {
                {
                    let node = self.core.index.node_mut(&rec.key).unwrap();
                    let record = &mut node.location;
                    if dirs.page_keep < record.pages.len() {
                        self.core.pool.release(record.pages.drain(dirs.page_keep..));
                    }
                    let row_dir = match (record.row.as_mut(), dirs.row_dir) {
                        (Some(row_slots), Some((dir, keep))) => {
                            if keep < row_slots.len() {
                                self.core.pool.release(row_slots.drain(keep..));
                            }
                            Some(dir)
                        }
                        _ => None,
                    };
                    record.packed = Some(Arc::new(PackedMemory {
                        first_page: rec.first_page,
                        page_count: rec.tail_pages,
                        pages: dirs.page_dir,
                        row: row_dir,
                    }));
                }
                match self.core.complete_record(&rec.key, true) {
                    Ok(()) => {
                        self.core.stats.stored += 1;
                        self.core.stats.bytes_out += rec.raw_bytes;
                        Ok(rec.raw_bytes)
                    }
                    Err(error) => Err(error),
                }
            }
            Err(msg) => {
                self.core.stats.store_failed += 1;
                if let Err(removal) = self.core.complete_record(&rec.key, false) {
                    Err(invalid(format!("{msg}; {removal}")))
                } else {
                    Err(invalid(msg))
                }
            }
        };
        events.push(StoreEvent::Stored {
            checkpoint: rec.checkpoint,
            key: rec.key,
            result,
        });
    }

    pub fn flat(&self) -> bool {
        self.core.flat
    }

    pub(crate) fn index_mut(&mut self) -> &mut Index<MemoryRecord> {
        &mut self.core.index
    }

    pub fn index(&self) -> &Index<MemoryRecord> {
        &self.core.index
    }

    pub fn transfers(&self) -> &SharedCopier {
        &self.transfers
    }

    pub(crate) fn fits(&self, slots: usize) -> bool {
        self.core.fits(slots)
    }

    /// Active DRAM-to-GPU inbound transfer rate (excluding worker queue wait,
    /// execution-gate wait, and host poll delay when reported by the copier).
    pub(crate) fn active_inbound_rate(&self) -> f64 {
        self.core.active_inbound_rate.get()
    }

    pub(crate) fn shortfall(&self, slots: usize) -> usize {
        self.core.shortfall(slots)
    }

    pub(crate) fn held_slots(&self) -> usize {
        self.core.pool.slot_count() - self.core.pool.free_slots() - self.core.clean_slots
    }

    pub(crate) fn reserve(&self, slots: usize) -> usize {
        self.core.reserve(slots)
    }

    pub fn pool(&self) -> &SlabPool {
        &self.core.pool
    }

    pub fn identity(&self) -> [u8; 32] {
        self.core.identity
    }

    pub fn layout(&self) -> &Layout {
        &self.core.layout
    }

    /// Store the checkpoint's `tail` pages and row as a record with the given
    /// parent link; the composite decides the shape from its disk index. Under
    /// flat links the node is inserted as a root whatever `parent` says.
    pub fn store_record(
        &mut self,
        checkpoint: &PublishedCheckpoint,
        parent: Option<PrefixKey>,
        tail: &[PageId],
        durable: bool,
    ) -> Result<bool> {
        let accepted = self.core.store_record(checkpoint, parent, tail, durable)?;
        if accepted {
            self.pump();
        }
        Ok(accepted)
    }

    /// Index the zero-page link without allocating a row or starting a device copy.
    pub(crate) fn store_empty(
        &mut self,
        checkpoint: &PublishedCheckpoint,
        parent: Option<PrefixKey>,
    ) -> Result<bool> {
        self.core.start_record(checkpoint, parent, &[], false, false)
    }

    /// Allocate slots for a record read in from elsewhere, evicting under the
    /// policy, and index it unready and pinned; `None` when no slots can be
    /// freed. The record is durable: it exists outside this store already.
    pub fn allocate_record(
        &mut self,
        key: PrefixKey,
        bucket: [u8; 16],
        tail_pages: usize,
        row: bool,
    ) -> Result<Option<MemoryRecord>> {
        self.core.allocate_record(key, bucket, tail_pages, row)
    }

    /// Finish a record from `allocate_record`: on success it becomes ready and
    /// unpinned; on failure it is unpinned, removed, and its slots released.
    pub fn complete_record(&mut self, key: &PrefixKey, success: bool) -> Result<()> {
        self.core.complete_record(key, success)
    }

    /// Pack a v4 record payload read from disk into an allocated record's slabs and complete it.
    pub fn complete_packed_record(
        &mut self,
        key: &PrefixKey,
        layout: &crate::shared::packed::Layout,
        payload: &[u8],
        row: bool,
    ) -> Result<()> {
        let page_units = layout
            .units(0, layout.page_count(), false)
            .ok_or_else(|| invalid("packed layout disagrees with requested page count"))?;
        fn slice_units<'a>(
            units: &'a [crate::shared::wire::PackedUnit],
            buf: &'a [u8],
        ) -> Result<Vec<(&'a crate::shared::wire::PackedUnit, &'a [u8])>> {
            let mut slices = Vec::with_capacity(units.len());
            let mut cursor = 0usize;
            for unit in units {
                let len = usize::try_from(unit.stored_length)
                    .map_err(|_| invalid("packed unit length overflow"))?;
                let slice = buf
                    .get(cursor..cursor + len)
                    .ok_or_else(|| invalid("packed record payload truncated"))?;
                cursor += len;
                slices.push((unit, slice));
            }
            if cursor != buf.len() {
                return Err(invalid("packed record payload has trailing bytes"));
            }
            Ok(slices)
        }
        let page_bytes: usize = page_units
            .iter()
            .try_fold(0usize, |acc, u| {
                acc.checked_add(usize::try_from(u.stored_length).ok()?)
            })
            .ok_or_else(|| invalid("packed page unit length overflow"))?;
        let (page_payload, row_payload) = payload
            .split_at_checked(page_bytes)
            .ok_or_else(|| invalid("packed record payload truncated"))?;
        // Verify page units separately from row units so callers can quarantine damaged
        // ancestor disk pages (`is_record_read() == true`) without conflating row-only errors.
        crate::shared::packed::verify_units(page_units, page_payload)
            .map_err(|e| e.with_record_read())?;
        let page_slices = slice_units(page_units, page_payload)?;
        let row_slices = if row {
            let row_units = layout
                .units(layout.page_count(), 0, true)
                .ok_or_else(|| invalid("packed layout missing requested row"))?;
            crate::shared::packed::verify_units(row_units, row_payload)?;
            slice_units(row_units, row_payload)?
        } else {
            if !row_payload.is_empty() {
                return Err(invalid("packed record payload has trailing bytes"));
            }
            Vec::new()
        };
        let node = self
            .core
            .index
            .node_mut(key)
            .ok_or_else(|| invalid("cannot complete an unindexed packed host record"))?;
        let record = &mut node.location;
        let page_dir = pack_slices_into_slabs(&self.core.pool, &mut record.pages, &page_slices);
        let row_dir = if row {
            let row_slots = record
                .row
                .as_mut()
                .ok_or_else(|| invalid("packed host record has no row slabs"))?;
            Some(pack_slices_into_slabs(&self.core.pool, row_slots, &row_slices))
        } else {
            None
        };
        record.packed = Some(Arc::new(PackedMemory {
            first_page: layout.offer().first_page,
            page_count: layout.page_count(),
            pages: page_dir,
            row: row_dir,
        }));
        self.core.complete_record(key, true)
    }

    pub fn mark_durable(&mut self, key: &PrefixKey) -> Result<()> {
        self.core.mark_durable(key)
    }

    /// A copy-out that landed in a composite is not durable until its file
    /// commits; promoted DRAM-only records and tests clear durability with this.
    pub(crate) fn mark_volatile(&mut self, key: &PrefixKey) {
        if self.core.index.contains(key) {
            self.core.update_clean_slots(key, |core| {
                core.persisted_in_pool.remove(key);
                core.index.node_mut(key).unwrap().location.durable = false;
            });
            #[cfg(any(debug_assertions, test))]
            self.core.assert_clean_slots_invariant();
        }
    }

    /// Backfill `prefill_saved_ns` on an already-indexed record whose stored savings are zero.
    pub(crate) fn backfill_prefill_saved_ns(&mut self, key: &PrefixKey, prefill_saved_ns: u64) {
        if prefill_saved_ns > 0
            && self.core.index.contains(key)
            && self.core.index.prefill_saved_ns(key) == 0
        {
            self.core.update_clean_slots(key, |core| {
                core.index.set_prefill_saved_ns(key, prefill_saved_ns);
            });
            #[cfg(any(debug_assertions, test))]
            self.core.assert_clean_slots_invariant();
        }
    }

    /// Keys evicted from a flat memory store since the previous call.
    pub(crate) fn take_evicted(&mut self) -> Vec<PrefixKey> {
        std::mem::take(&mut self.core.evicted)
    }

    /// The checksums committed with a ready, announced record. A removed
    /// record's sums are dropped by the next flush, which every poll runs
    /// before it can spill, so a spill never sees another record's sums.
    pub fn announced_sums(&self, key: &PrefixKey) -> Option<Arc<RecordSums>> {
        self.announce.as_ref()?.sums.get(key).cloned()
    }

    pub(crate) fn promote_role(&mut self, key: PrefixKey, role: crate::CaptureRole) {
        self.core.promote_role(&key, role);
    }

    /// Slots kept free or cleanly reclaimable ahead of new captures:
    /// the non-borrowable disk streaming reserve (`intake_slots`), plus bounded
    /// foreground capture headroom inside the warm retention region, plus any
    /// slots currently held by in-flight host compression.
    pub(crate) fn maintenance_target(&self) -> usize {
        let streaming_reserve = self.pool().intake_slots();
        let retention_slots = self.pool().slot_count().saturating_sub(streaming_reserve);
        let capture_headroom =
            crate::offload::capture_headroom_slots(&self.core.layout, retention_slots);
        streaming_reserve
            .saturating_add(capture_headroom)
            .saturating_add(self.compressing_slots())
    }

    fn node_pending_pool_drain(&self, node: &Node<MemoryRecord>) -> bool {
        if !node.ready {
            return true;
        }
        if self
            .announce
            .as_ref()
            .is_some_and(|a| a.hashing.contains_key(&node.key))
        {
            return true;
        }
        if self.core.held.contains_key(&node.key) || self.core.finishing.contains(&node.key) {
            return true;
        }
        if !self.core.can_persist_in_pool(node) {
            return false;
        }
        if self.core.persisted_in_pool.contains_key(&node.key) {
            return false;
        }
        self.core.spill_eligible_pool_node(node)
    }

    /// The slots of a ready record.
    pub fn record(&self, key: &PrefixKey) -> Option<&MemoryRecord> {
        self.core.record(key)
    }

    pub(crate) fn drop_row(&mut self, key: &PrefixKey) -> bool {
        self.core.thin(key)
    }

    pub(crate) fn free_retention_slots(&self) -> usize {
        self.core.free_retention_slots()
    }

    /// Remove an unpinned childless record and release its slots.
    pub fn remove_record(&mut self, key: &PrefixKey) -> Result<()> {
        self.core.remove_record(key)
    }

    /// Batch-remove unpinned, childless-closure copies in one index pass,
    /// returning keys that remain indexed because they are pinned or have children.
    pub(crate) fn remove_copies(&mut self, keys: &[PrefixKey]) -> Vec<PrefixKey> {
        self.core.remove_records(keys)
    }

    /// Hold a record in place while a job outside this store references its
    /// slots: eviction and removal refuse pinned records.
    pub fn pin_record(&mut self, key: &PrefixKey) -> Result<()> {
        self.core.pin_record(key)
    }

    pub fn unpin_record(&mut self, key: &PrefixKey) -> Result<()> {
        self.core.unpin_record(key)?;
        self.core.stats.progress += 1;
        Ok(())
    }

    /// Copy a chain of resident records into the ticket's ids. An error means
    /// nothing was submitted and no event follows.
    pub fn fetch_chain(&mut self, chain: &Match, ticket: InboundTicket) -> Result<()> {
        self.core.fetch_chain(chain, ticket)?;
        self.pump();
        Ok(())
    }

    /// Announce this store's records through `announcer` and serve them as
    /// exports. Records get their checksums on a thread of their own before they
    /// are announced. A pool split by rank is not readable by the CPU and
    /// announces nothing.
    pub fn announce_records(&mut self, announcer: Announcer) -> Result<()> {
        if self.announce.is_some() || self.core.pool.rank_parts().is_some() {
            return Ok(());
        }
        if self
            .core
            .index
            .nodes()
            .any(|n| n.location.replication != Default::default())
        {
            return Err(invalid("cannot announce replicated records to a pool"));
        }
        self.core.pack_shares = false;
        let wake = announcer.wake.clone();
        let view = TierView::new(announcer, PoolTier::Dram, &self.core.layout);
        self.core.index.observe(view.sink());
        // What is resident already counts as newly ready.
        view.sink()
            .lock()
            .unwrap()
            .extend(self.core.index.ready_notices());
        self.announce = Some(Announce {
            view,
            hasher: HostFiller::start(wake)
                .map_err(|e| invalid(format!("cannot start the checksum worker: {e}")))?,
            hashing: HashMap::new(),
            sums: HashMap::new(),
            releases: Releases::default(),
        });
        Ok(())
    }

    /// Release finished exports' pins, collect checksums and announce what
    /// changed. `parent_of` gives the parent to announce a record under, from
    /// the record's own and its key; a flat store's records have none of their
    /// own.
    pub fn flush_announcements(
        &mut self,
        parent_of: &dyn Fn(&PrefixKey, Option<PrefixKey>) -> Option<PrefixKey>,
        spilled_to: &dyn Fn(&PrefixKey) -> Option<IndexEntry>,
    ) {
        let Some(a) = self.announce.as_mut() else {
            return;
        };
        for key in a.releases.drain() {
            let _ = self.core.unpin_record(&key);
            self.core.stats.progress += 1;
        }
        let mut done = Vec::new();
        a.hasher.collect(&mut done);
        let mut rehash = Vec::new();
        for done in done {
            let Some(state) = a.hashing.get_mut(&done.owner) else {
                continue;
            };
            state.in_flight = state.in_flight.saturating_sub(1);
            let notice = state.notice.take();
            let pending_rehash = if state.in_flight == 0 {
                let removed = a.hashing.remove(&done.owner).expect("present");
                removed.rehash
            } else {
                None
            };
            self.core.stats.progress += 1;
            if let Some(mut notice) = notice
                && let Some(node) = self.core.index.node(&done.owner).filter(|n| n.ready)
            {
                notice.row = node.row;
                a.sums.insert(
                    done.owner,
                    Arc::new(done.result.expect("hashing pinned slots cannot fail")),
                );
                a.view
                    .announce(&notice, parent_of(&notice.key, notice.parent));
                self.core.update_clean_slots(&done.owner, |core| {
                    core.announced.insert(done.owner);
                });
            }
            let _ = self.core.unpin_record(&done.owner);
            if let Some(next) = pending_rehash {
                rehash.push(next);
            }
        }
        let mut notices = rehash;
        notices.extend(a.view.drain());
        for notice in notices {
            let key = notice.key;
            match notice.event {
                NodeEvent::Ready => {
                    if let Some(state) = a.hashing.get_mut(&key) {
                        if state.notice.is_none() {
                            state.rehash = Some(notice);
                        }
                        continue;
                    }
                    let Some(node) = self.core.index.node(&key).filter(|n| n.ready) else {
                        continue;
                    };
                    if let Some(packed) = node.location.packed.as_ref() {
                        // Packed records already carry per-unit CRC32 integrity fields.
                        // Announce them with their packed metadata and required profiles so
                        // codec-compatible peers can claim directly from DRAM while
                        // incompatible readers skip them and Cascade retires them packed.
                        let mut updated = notice;
                        updated.row = node.row;
                        let meta = (
                            packed.stored_bytes(node.row),
                            packed.required_profiles(node.row),
                        );
                        a.view.announce_packed(
                            &updated,
                            parent_of(&updated.key, updated.parent),
                            Some(meta),
                        );
                        if !self.core.announced.contains(&key) {
                            a.sums.insert(
                                key,
                                Arc::new(RecordSums {
                                    pages: Vec::new(),
                                    row: None,
                                }),
                            );
                            self.core.update_clean_slots(&key, |core| {
                                core.announced.insert(key);
                            });
                        }
                        continue;
                    }
                    debug_assert!(
                        !node.location.replication.row && !node.location.replication.pages
                    );
                    let pool = &self.core.pool;
                    let job = HashJob {
                        key,
                        pages: pool.addresses(&node.location.pages),
                        row: node
                            .location
                            .row
                            .as_ref()
                            .map(|slots| pool.addresses(slots)),
                        layout: self.core.layout.clone(),
                    };
                    if self.core.pin_record(&key).is_ok() {
                        if a.hasher.submit_hash(job) {
                            a.hashing.insert(
                                key,
                                HashingState {
                                    in_flight: 1,
                                    notice: Some(notice),
                                    rehash: None,
                                },
                            );
                        } else {
                            let _ = self.core.unpin_record(&key);
                        }
                    }
                }
                NodeEvent::Gone => {
                    if let Some(state) = a.hashing.get_mut(&key) {
                        state.notice = None;
                        state.rehash = None;
                    }
                    a.sums.remove(&key);
                    self.core.update_clean_slots(&key, |core| {
                        core.announced.remove(&key);
                        core.persisted_in_pool.remove(&key);
                    });
                    match spilled_to(&key) {
                        Some(to) => a.view.spill(&key, to),
                        None => a.view.retire(&key),
                    }
                }
                NodeEvent::RowDropped => {
                    if a.view.contains(&key) && a.sums.contains_key(&key) {
                        let packed = self
                            .core
                            .index
                            .node(&key)
                            .and_then(|n| n.location.packed.as_ref())
                            .map(|p| (p.stored_bytes(false), p.required_profiles(false)));
                        a.view
                            .announce_packed(&notice, parent_of(&key, notice.parent), packed);
                    }
                }
            }
        }
        self.core.finish_retired();
        #[cfg(any(debug_assertions, test))]
        self.core.assert_clean_slots_invariant();
    }

    /// Pin the resident records `keys` (ascending, the last the endpoint) for an
    /// export from `begin_tokens`, serving the checksums committed with them.
    pub fn pin_export_chain(
        &mut self,
        keys: &[PrefixKey],
        begin_tokens: u64,
        want_row: bool,
    ) -> std::result::Result<Box<dyn HostPin>, ExportRefusal> {
        let (Some(a), Some(endpoint)) = (self.announce.as_ref(), keys.last()) else {
            return Err(ExportRefusal::NotFound);
        };
        if !a.view.contains(endpoint) {
            return Err(ExportRefusal::NotFound);
        }
        let pool = &self.core.pool;
        let mut nodes = Vec::with_capacity(keys.len());
        let mut spans = Vec::with_capacity(keys.len());
        for (position, key) in keys.iter().enumerate() {
            let node = self
                .core
                .index
                .node(key)
                .filter(|node| node.ready)
                .ok_or(ExportRefusal::ChainGap)?;
            let Some(sums) = a.sums.get(key).filter(|_| a.view.contains(key)) else {
                return Err(ExportRefusal::ChainGap);
            };
            if want_row && position + 1 == keys.len() && node.location.row.is_none() {
                return Err(ExportRefusal::ChainGap);
            }
            let page_count = node
                .location
                .packed
                .as_ref()
                .map_or(node.location.pages.len(), |p| p.page_count);
            nodes.push((*key, page_count));
            spans.push(MemorySpan {
                pages: pool.addresses(&node.location.pages),
                row: node
                    .location
                    .row
                    .as_ref()
                    .map(|slots| pool.addresses(slots)),
                sums: sums.clone(),
                packed: node.location.packed.clone(),
                slab_bytes: pool.page_bytes(),
            });
        }
        let page_tokens = self.core.layout.page_tokens;
        let (chain, kept) = host_chain_kept(page_tokens, begin_tokens, want_row, &nodes);
        if chain.total_pages
            != (endpoint.consumed_tokens / page_tokens).saturating_sub(begin_tokens / page_tokens)
        {
            return Err(ExportRefusal::ChainGap);
        }
        // Windows name records by their place in the chain, which leaves out nodes with no page.
        let mut spans: Vec<Option<MemorySpan>> = spans.into_iter().map(Some).collect();
        let spans: Vec<MemorySpan> = kept.iter().filter_map(|&i| spans[i].take()).collect();
        for (position, key) in keys.iter().enumerate() {
            if self.core.pin_record(key).is_err() {
                for pinned in &keys[..position] {
                    let _ = self.core.unpin_record(pinned);
                }
                return Err(ExportRefusal::NotFound);
            }
        }
        Ok(Box::new(MemoryPin {
            chain,
            spans,
            layout: self.core.layout.clone(),
            keys: keys.to_vec(),
            releases: a.releases.clone(),
        }))
    }

    /// The keys from the record holding the page that contains `begin_tokens` up
    /// to `endpoint`, ascending, following this store's own parent links.
    fn export_chain(
        &self,
        endpoint: &PrefixKey,
        begin_tokens: u64,
    ) -> std::result::Result<Vec<PrefixKey>, ExportRefusal> {
        let page_tokens = self.core.layout.page_tokens;
        let start_page = begin_tokens / page_tokens;
        let mut chain = Vec::new();
        let mut key = *endpoint;
        loop {
            let node = self.core.index.node(&key).ok_or(ExportRefusal::NotFound)?;
            chain.push(key);
            let start = (key.consumed_tokens / page_tokens).saturating_sub(node.tail_pages as u64);
            if start <= start_page {
                break;
            }
            key = node.parent.ok_or(ExportRefusal::ChainGap)?;
        }
        chain.reverse();
        Ok(chain)
    }

    fn pump(&mut self) {
        let mut transfers = self
            .transfers
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        self.core.pump(&mut |job| transfers.submit(job));
        drop(transfers);
        self.core.settle(&mut self.events);
    }
}

impl HostStore for MemoryStore {
    fn reused(&mut self, key: PrefixKey) {
        self.core.reused(&key);
    }

    fn lookup(&mut self, history: &dyn History, resident: u64, before: u64) -> Option<HostHit> {
        self.core.lookup(history, resident, before)
    }

    fn store(&mut self, checkpoint: &PublishedCheckpoint) -> Result<StoreOutcome> {
        if self.core.copying_out(&checkpoint.key) {
            self.core.stats.store_skipped += 1;
            return Ok(StoreOutcome::Retry(StoreReason::Inflight));
        }
        let covered = self
            .core
            .index
            .node(&checkpoint.key)
            .is_some_and(|node| !self.core.needs_row(checkpoint, node.parent));
        if self.core.index.contains(&checkpoint.key) {
            self.core.promote_role(&checkpoint.key, checkpoint.capture_role);
            if checkpoint.prefill_saved_ns > 0
                && self.core.index.prefill_saved_ns(&checkpoint.key) == 0
            {
                self.core.update_clean_slots(&checkpoint.key, |core| {
                    core.index
                        .set_prefill_saved_ns(&checkpoint.key, checkpoint.prefill_saved_ns);
                });
            }
            let node = &self.core.index[&checkpoint.key];
            if node.ready && (node.row || covered) {
                self.core.stats.store_skipped += 1;
                self.core.index.touch_ancestors(&checkpoint.key);
                return Ok(StoreOutcome::Present);
            }
            if node.pinned() {
                self.core.stats.store_skipped += 1;
                return Ok(StoreOutcome::Retry(StoreReason::Inflight));
            }
            let result = self.core.refill_row(checkpoint)?;
            self.pump();
            return Ok(result);
        }
        let (parent, tail) = self.core.shape(checkpoint);
        let row = self.core.needs_row(checkpoint, parent);
        if !self
            .core
            .fits(self.core.layout.record_slots(tail.len(), row))
        {
            self.core.stats.store_skipped += 1;
            self.core.stats.dropped[1] += 1;
            return Ok(StoreOutcome::Oversize);
        }
        let accepted = self.core.store(checkpoint)?;
        if accepted {
            self.pump();
        }
        Ok(if accepted {
            StoreOutcome::Queued
        } else {
            StoreOutcome::Retry(StoreReason::Slabs)
        })
    }

    fn fetch(&mut self, hit: HostHit, ticket: InboundTicket) -> Result<()> {
        self.fetch_chain(&hit.chain, ticket)
    }

    fn poll(&mut self, events: &mut Vec<StoreEvent>) -> Result<()> {
        events.append(&mut self.events);
        self.drain_compressed(events);
        self.transfers
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .poll(&mut self.replies);
        for reply in self.replies.drain(..) {
            self.core.absorb(reply);
        }
        self.core.settle(events);
        self.drain_compressed(events);
        self.pump();
        events.append(&mut self.events);
        // Inside a composite the disk index supplies parents, so it flushes.
        if !self.core.flat {
            for key in self.core.index.expired(|node| !node.pinned()) {
                if self.core.remove_record(&key).is_ok() {
                    self.core.stats.expired[0] += 1;
                }
            }
            self.flush_announcements(&|_, parent| parent, &|_| None);
            if self.core.spill {
                if self.core.pass_through || self.core.draining {
                    self.core.retire_for(self.pool().slot_count());
                } else {
                    let target = self.maintenance_target();
                    self.core.retire_for(self.core.reserve(target));
                }
            }
        }
        Ok(())
    }

    fn stats(&self) -> StoreStats {
        let mut stats = self.core.stats();
        if let Some(counters) = self
            .transfers
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .decode_counters()
        {
            stats.decode = *counters.lock().unwrap();
        }
        stats
    }

    /// Wait up to [`CLOSE_TIMEOUT`] for records in transfer to finish, so
    /// copy-outs that complete become resident, then stop the transfer
    /// threads and abandon whatever remains after a confirmed drain. Events
    /// raised meanwhile are dropped: nothing polls a closed store.
    fn close(&mut self) -> Result<()> {
        let deadline = Instant::now() + CLOSE_TIMEOUT;
        let mut events = Vec::new();
        let busy = |store: &Self| {
            #[cfg(feature = "codec")]
            let compressor_idle = store.compressor.as_ref().is_none_or(|c| c.is_idle());
            #[cfg(not(feature = "codec"))]
            let compressor_idle = true;
            !(store.core.outbound.is_empty()
                && store.core.inbound.is_empty()
                && store.core.compressing.is_empty()
                && store.core.pending_compress.is_empty()
                && compressor_idle)
        };
        while busy(self) && Instant::now() < deadline {
            let _ = self.poll(&mut events);
            events.clear();
            if busy(self) {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        #[cfg(feature = "codec")]
        let compressor_busy = self.compressor.as_ref().is_some_and(|c| !c.is_idle());
        #[cfg(not(feature = "codec"))]
        let compressor_busy = false;
        let closed = self
            .transfers
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .close();
        if closed.is_err() || compressor_busy {
            self.core.pool.leak();
        }
        closed?;
        if compressor_busy {
            #[cfg(feature = "codec")]
            if let Some(compressor) = self.compressor.take() {
                std::mem::forget(compressor);
            }
            return Err(Error::new(
                "host KV compression did not finish before close",
            ));
        }
        self.core.abandon();
        self.events.clear();
        Ok(())
    }
}

impl crate::store::TierStore for MemoryStore {
    fn begin_pool_drain(&mut self) -> Option<(usize, u64)> {
        if self.core.flat || self.announce.is_none() {
            return None;
        }
        self.core.draining = true;
        self.core.prune_unprofitable_drain_leaves();
        self.core.count_unprofitable_drain_skips();
        let mut count = 0usize;
        let mut resident = 0u64;
        {
            let core = &self.core;
            let record_bytes = |pages: usize, row: bool| {
                pages as u64 * core.layout.page_record_bytes
                    + u64::from(row) * core.layout.row_record_bytes
            };
            for node in core.index.nodes() {
                if self.node_pending_pool_drain(node) {
                    count += 1;
                    resident += if let Some(packed) = &node.location.packed {
                        packed.stored_bytes(node.row)
                    } else {
                        record_bytes(node.tail_pages, node.row)
                    };
                }
            }
            let deferred: u64 = core
                .deferred
                .iter()
                .map(|(_, copy)| record_bytes(copy.tail_pages, true))
                .sum();
            resident += deferred;
            count += core.deferred.len();
        }
        Some((count, resident))
    }
    fn pending_pool_drain(&self) -> usize {
        if self.core.flat || self.announce.is_none() {
            return 0;
        }
        self.core
            .index
            .nodes()
            .filter(|node| self.node_pending_pool_drain(node))
            .count()
            + self.core.deferred.len()
    }
    fn announce_to(&mut self, announcer: Announcer) {
        if let Err(error) = self.announce_records(announcer) {
            eprintln!("warning: host memory records will not be shared: {error}");
        }
    }
    fn pin_export(
        &mut self,
        tier: PoolTier,
        key: PrefixKey,
        begin_tokens: u64,
        want_row: bool,
    ) -> std::result::Result<Box<dyn HostPin>, ExportRefusal> {
        if tier != PoolTier::Dram || self.core.flat {
            return Err(ExportRefusal::NotFound);
        }
        let chain = self.export_chain(&key, begin_tokens)?;
        self.pin_export_chain(&chain, begin_tokens, want_row)
    }
    fn set_spill(&mut self, enabled: bool) {
        let enabled = enabled && !self.core.flat && self.announce.is_some();
        self.core.stats.progress += u64::from(self.core.spill != enabled);
        self.core.set_spill(enabled);
    }
    fn set_pool_spill_policy(&mut self, policy: Option<crate::store::PoolSpillPolicy>) {
        if !self.core.flat {
            self.core.set_pool_spill_policy(policy);
        }
    }
    fn spill_eligible_pool(&self, key: PrefixKey) -> bool {
        self.core.spill_eligible_pool(key)
    }
    fn persisted_in_pool(&self, key: PrefixKey) -> bool {
        self.core.persisted_in_pool.contains_key(&key)
    }
    fn record_is_packed(&self, key: PrefixKey) -> bool {
        self.core
            .index
            .node(&key)
            .is_some_and(|node| node.location.packed.is_some())
    }
    fn retirement_predecessor(&self, key: PrefixKey, candidates: bool) -> Option<Retiring> {
        let mut record = self.core.retirement_record(key)?;
        if candidates {
            record.ancestor_keys = self.core.index.ancestor_keys(&key);
        }
        Some(record)
    }
    fn take_retiring(&mut self) -> Vec<Retiring> {
        std::mem::take(&mut self.core.retiring)
    }
    fn retired(&mut self, key: PrefixKey, tier: PoolTier, how: Retirement, offered: &[Retiring]) {
        if tier == PoolTier::Dram {
            self.core.retired(&key, how, offered);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::TestHistory as PrefixHistory;
    use crate::testing::{geometry, poll_until};

    const IDENTITY: [u8; 32] = [7; 32];
    const PAGE: u64 = 8192;
    const ROW: u64 = 4096;
    const PT: u64 = 64;

    /// One rank with two 4 KiB planes and a 4 KiB row: 8 KiB page records, 4 KiB row records.
    fn layout() -> Layout {
        Layout::new(&[geometry(PT, &[("k", 4096), ("v", 4096)], 4096)]).unwrap()
    }

    fn host_pool(warm: usize) -> SlabPool {
        SlabPool::new(
            PAGE,
            warm + crate::offload::intake_slots(&layout(), 1),
            crate::offload::intake_slots(&layout(), 1),
        )
        .unwrap()
    }

    fn store_core(pages: usize, rows: usize, flat: bool) -> Core {
        let pool = host_pool(pages + rows * layout().row_slots());
        Core::new(IDENTITY, pool, layout(), flat)
    }

    fn history(tokens: u64, salt: u32) -> PrefixHistory {
        let mut history = PrefixHistory::new(IDENTITY);
        let tokens: Vec<u32> = (0..tokens as u32)
            .map(|t| t.wrapping_mul(2654435761).wrapping_add(salt))
            .collect();
        history.append(&tokens, &[]).unwrap();
        history
    }

    /// The `n`th checkpoint id a GPU cache mints.
    fn checkpoint_id(n: u32) -> CheckpointId {
        CheckpointId::new(u64::from(n))
    }

    /// A publication at `consumed` tokens whose chain pages are numbered from
    /// `first_page`, with the last `consumed / PT - parent / PT` belonging to it.
    fn published(
        history: &PrefixHistory,
        consumed: u64,
        parent: Option<u64>,
        first_page: u32,
        slot: u32,
    ) -> PublishedCheckpoint {
        let chain = (consumed / PT) as u32;
        let tail = chain - parent.map_or(0, |p| (p / PT) as u32);
        let parent = parent.map(|tokens| history.key_at(tokens).unwrap());
        PublishedCheckpoint {
            capture_role: crate::CaptureRole::Endpoint,
            id: checkpoint_id(slot),
            key: history.key_at(consumed).unwrap(),
            ancestors: parent.into_iter().collect(),
            bucket: history.bucket_at(consumed).unwrap(),
            chain_pages: (first_page..first_page + chain).map(PageId).collect(),
            tail_pages: tail as usize,
            slot: StateSlotId(slot),
            prefill_saved_ns: 0,
        }
    }

    fn reply(job: &Job, result: Result<()>) -> Reply {
        let bytes = if result.is_ok() {
            job.pages.len() as u64 * PAGE + if job.row.is_some() { ROW } else { 0 }
        } else {
            0
        };
        Reply {
            id: job.id,
            window: job.window,
            direction: job.direction,
            result,
            bytes,
            elapsed: Duration::from_millis(1),
            active_elapsed: None,
        }
    }

    /// Pumps `core` through a submit stub that accepts every window.
    fn pump_into(core: &mut Core, submitted: &mut Vec<Job>) {
        core.pump(&mut |job| {
            submitted.push(job);
            Ok(())
        });
    }

    /// Completes a store accepted by `core` through a submit stub, returning its events.
    fn finish(core: &mut Core) -> Vec<StoreEvent> {
        let mut events = Vec::new();
        loop {
            let mut submitted = Vec::new();
            core.pump(&mut |job| {
                submitted.push(job);
                Ok(())
            });
            if submitted.is_empty() {
                core.settle(&mut events);
                if core.outbound.is_empty() && core.inbound.is_empty() {
                    assert_clean_slots(core);
                    return events;
                }
                panic!("records remain with nothing submitted");
            }
            for job in &submitted {
                core.absorb(reply(job, Ok(())));
            }
            core.settle(&mut events);
        }
    }

    fn stored(events: &[StoreEvent]) -> Vec<(PrefixKey, Option<u64>)> {
        events
            .iter()
            .map(|event| match event {
                StoreEvent::Stored { key, result, .. } => (*key, result.as_ref().ok().copied()),
                StoreEvent::Fetched { .. } => panic!("unexpected fetch event"),
                _ => panic!("unexpected event"),
            })
            .collect()
    }

    #[test]
    fn conversation_rows_survive_with_headroom_and_restore_at_each_endpoint() {
        let geometry = [geometry(PT, &[("kv", PAGE)], ROW)];
        let (copier, gpu) = crate::testing::SimulatedGpu::shared_mapped(&geometry).unwrap();
        let mut store = MemoryStore::new(IDENTITY, host_pool(32), copier).unwrap();
        let full = history(8 * PT, 1);
        let mut events = Vec::new();
        for turn in 1..=8u32 {
            gpu.pages
                .lock()
                .unwrap()
                .insert(turn - 1, vec![turn as u8; PAGE as usize]);
            gpu.rows
                .lock()
                .unwrap()
                .insert(turn, vec![turn as u8; ROW as usize]);
            let mut checkpoint = published(
                &full,
                u64::from(turn) * PT,
                (turn > 1).then(|| u64::from(turn - 1) * PT),
                0,
                turn,
            );
            checkpoint.capture_role = crate::CaptureRole::Message;
            assert_eq!(store.store(&checkpoint).unwrap(), StoreOutcome::Queued);
            store.poll(&mut events).unwrap();
            assert_eq!(
                store.core.index.nodes().filter(|n| n.row).count(),
                turn as usize
            );
            assert_clean_slots(&store.core);
        }
        assert_eq!(store.pool().slot_count() - store.pool().free_slots(), 16);
        assert_eq!(store.stats().rows_thinned, [0, 0]);
        for (tokens, expected) in [(8 * PT, 8 * PT), (7 * PT, 7 * PT)] {
            let hit = store.lookup(&history(tokens, 1), 0, u64::MAX).unwrap();
            assert_eq!(hit.consumed_tokens, expected);
            // Every endpoint resumes directly at its retained row.
            assert_eq!(tokens - hit.consumed_tokens, 0);
            store
                .fetch(
                    hit.clone(),
                    InboundTicket {
                        key: hit.key,
                        pages: (100..100 + hit.pages as u32).map(PageId).collect(),
                        slot: StateSlotId(20),
                    },
                )
                .unwrap();
            events.clear();
            store.poll(&mut events).unwrap();
            assert!(matches!(
                events.as_slice(),
                [StoreEvent::Fetched { result: Ok(_), .. }]
            ));
            for page in 0..hit.pages as u32 {
                assert_eq!(
                    gpu.pages.lock().unwrap()[&(100 + page)],
                    vec![(page + 1) as u8; PAGE as usize]
                );
            }
            assert_eq!(
                gpu.rows.lock().unwrap()[&20],
                vec![(expected / PT) as u8; ROW as usize]
            );
        }
        store.close().unwrap();
    }

    #[test]
    fn rows_survive_commit_and_pins_and_existing_branches() {
        let layout = Layout::new(&[geometry(PT, &[("kv", PAGE)], 3 * PAGE)]).unwrap();
        let mut core = Core::new(IDENTITY, host_pool(64), layout, false);
        let full = history(320, 1);
        let root = published(&full, 64, None, 0, 1);
        let parent = published(&full, 128, Some(64), 0, 2);
        for checkpoint in [&root, &parent] {
            core.store(checkpoint).unwrap();
            finish(&mut core);
        }
        let child = published(&full, 192, Some(128), 0, 3);
        core.store(&child).unwrap();
        assert!(core.index[&parent.key].row);
        core.complete_record(&child.key, false).unwrap();
        core.outbound.clear();
        assert!(core.index[&parent.key].row);
        core.pin_record(&parent.key).unwrap();
        core.store(&child).unwrap();
        finish(&mut core);
        assert!(core.index[&parent.key].row);
        let before = core.pool.free_slots();
        core.unpin_record(&parent.key).unwrap();
        core.settle(&mut Vec::new());
        assert_eq!(core.pool.free_slots(), before);
        assert!(core.record(&parent.key).unwrap().row.is_some());
        assert_eq!(core.record(&parent.key).unwrap().pages.len(), 1);
        assert_clean_slots(&core);

        // A late fork retains both the page carrier and its parent's row.
        let mut branch = history(128, 1);
        branch.append(&[99; 128], &[]).unwrap();
        let sibling = published(&branch, 192, Some(128), 10, 4);
        core.store(&sibling).unwrap();
        finish(&mut core);
        assert_eq!(core.index[&parent.key].children(), 2);
        assert!(core.index[&parent.key].row);
        assert!(core.index[&child.key].row && core.index[&sibling.key].row);

        // A branch formed while its row is pinned retains that row and both tips.
        core.pin_record(&child.key).unwrap();
        let leaf = published(&full, 256, Some(192), 0, 5);
        core.store(&leaf).unwrap();
        finish(&mut core);
        let mut fork = history(192, 1);
        fork.append(&[98; 64], &[]).unwrap();
        let fork = published(&fork, 256, Some(192), 20, 6);
        core.store(&fork).unwrap();
        finish(&mut core);
        core.unpin_record(&child.key).unwrap();
        core.settle(&mut Vec::new());
        assert!(core.index[&root.key].row && core.index[&child.key].row);
        assert!(core.index[&leaf.key].row && core.index[&fork.key].row);
        let tip = published(&full, 320, Some(256), 0, 7);
        core.store(&tip).unwrap();
        finish(&mut core);
        assert_eq!(
            core.lookup(&history(256, 1), 0, u64::MAX).unwrap().key,
            leaf.key
        );
        assert_clean_slots(&core);
    }

    #[test]
    fn pressure_keeps_the_last_row_above_a_covered_tip() {
        let mut core = store_core(32, 8, false);
        let full = history(192, 1);
        let parent = published(&full, 128, Some(64), 0, 2);
        let tip = published(&full, 134, Some(128), 0, 3);
        for cp in [
            published(&full, 64, None, 0, 1),
            parent.clone(),
            tip.clone(),
        ] {
            assert!(core.store(&cp).unwrap());
            finish(&mut core);
        }
        assert!(!core.index[&tip.key].row);
        core.thin_rows_for(usize::MAX);
        assert_eq!(core.lookup(&full, 0, u64::MAX).unwrap().key, parent.key);
        assert!(
            core.index
                .candidate(true, |n| n.key == parent.key)
                .is_none()
        );
        let deep = published(&full, 192, Some(134), 0, 4);
        assert!(core.store(&deep).unwrap());
        finish(&mut core);
        core.thin_rows_for(usize::MAX);
        assert!(!core.index[&parent.key].row);
        assert_eq!(core.lookup(&full, 0, u64::MAX).unwrap().key, deep.key);
    }

    #[test]
    fn same_page_endpoint_replays_from_the_exact_message_boundary() {
        use crate::CaptureRole::{Anchor, Message};
        let mut core = store_core(64, 16, false);
        let full = history(134, 1);
        let mut branch = history(64, 1);
        branch.append(&[42; 71], &[]).unwrap();
        let root = published(&full, 64, None, 0, 1);
        let mut anchor = published(&full, 128, Some(64), 0, 2);
        anchor.capture_role = Anchor;
        let mut message = published(&full, 129, Some(128), 0, 3);
        message.capture_role = Message;
        let endpoint = published(&full, 134, Some(129), 0, 4);
        let sibling = published(&branch, 135, Some(64), 0, 5);
        for record in [&root, &anchor, &message, &sibling] {
            assert!(core.store(record).unwrap());
            finish(&mut core);
        }
        core.store(&endpoint).unwrap();
        finish(&mut core);
        assert_eq!(core.lookup(&full, 0, 129).unwrap().key, anchor.key);
        assert_eq!(core.lookup(&full, 0, 130).unwrap().key, message.key);
        assert!(core.index.node(&endpoint.key).is_none_or(|node| !node.row));
        let hit = core.lookup(&full, 0, u64::MAX).unwrap();
        assert_eq!(hit.key, message.key);
        assert_eq!(endpoint.key.consumed_tokens - hit.consumed_tokens, 5);
        assert_eq!(core.lookup(&branch, 0, u64::MAX).unwrap().key, sibling.key);
    }

    #[test]
    fn retirement_offers_a_covered_endpoint_row_only_if_it_becomes_a_fork() {
        let mut core = store_core(64, 16, false);
        let full = history(192, 1);
        let root = published(&full, 128, None, 0, 1);
        let endpoint = published(&full, 134, Some(128), 0, 2);
        for record in [&root, &endpoint] {
            assert!(core.store(record).unwrap());
            finish(&mut core);
        }
        // An existing holder can still have a row from an earlier capture.
        assert_eq!(core.refill_row(&endpoint).unwrap(), StoreOutcome::Queued);
        finish(&mut core);
        assert!(core.index[&endpoint.key].row);
        assert!(!core.retirement_record(endpoint.key).unwrap().row);
        let child = published(&full, 192, Some(134), 0, 3);
        assert!(core.store(&child).unwrap());
        finish(&mut core);
        assert!(!core.retirement_record(endpoint.key).unwrap().row);
        let mut branch = history(134, 1);
        branch.append(&[42; 58], &[]).unwrap();
        let sibling = published(&branch, 192, Some(134), 0, 4);
        assert!(core.store(&sibling).unwrap());
        finish(&mut core);
        let offered = core.retirement_record(endpoint.key).unwrap();
        assert_eq!(offered.child_paths, 2);
        assert!(offered.row);
        assert!(core.retirement_record(root.key).unwrap().row);
    }

    #[test]
    fn row_thinning_uses_warm_headroom_for_each_row_geometry() {
        use crate::CaptureRole::{Anchor, Endpoint, Message};
        for role in [Endpoint, Message, Anchor] {
            for row_slots in [1, 3] {
                for headroom in [2 * row_slots, 2 * row_slots + 1] {
                    let layout =
                        Layout::new(&[geometry(PT, &[("kv", PAGE)], row_slots as u64 * PAGE)])
                            .unwrap();
                    assert_eq!(layout.row_slots(), row_slots);
                    let intake = crate::offload::intake_slots(&layout, 1);
                    let warm = 3 * (1 + row_slots) + headroom;
                    let pool = SlabPool::new(PAGE, warm + intake, intake).unwrap();
                    let mut core = Core::new(IDENTITY, pool, layout, false);
                    let full = history(192, 1);
                    let mut checkpoints = [
                        published(&full, 64, None, 0, 1),
                        published(&full, 128, Some(64), 0, 2),
                        published(&full, 192, Some(128), 0, 3),
                    ];
                    checkpoints[1].capture_role = role;
                    for checkpoint in &checkpoints {
                        assert!(core.store(checkpoint).unwrap());
                        finish(&mut core);
                    }
                    let thinned = role == Endpoint && headroom == 2 * row_slots;
                    assert_eq!(
                        core.index[&checkpoints[1].key].row, !thinned,
                        "role={role:?}, row_slots={row_slots}, warm headroom={headroom}, intake={intake}"
                    );
                    assert_eq!(
                        core.pool.free_slots(),
                        intake + headroom + usize::from(thinned) * row_slots
                    );
                    assert!(core.index[&checkpoints[0].key].row);
                    assert!(core.index[&checkpoints[2].key].row);
                    assert_clean_slots(&core);
                }
            }
        }
    }

    #[test]
    fn pressure_thins_redundant_rows_before_allocating_another_endpoint() {
        for (warm_slots, next_endpoint) in [(7, 256), (9, 384)] {
            let mut core = store_core(warm_slots - 1, 1, false);
            let full = history(next_endpoint, 1);
            let root = published(&full, 64, None, 0, 1);
            let middle = published(&full, 128, Some(64), 0, 2);
            let child = published(&full, 192, Some(128), 0, 3);
            let tip = published(&full, next_endpoint, Some(192), 0, 4);
            for checkpoint in [&root, &middle, &child, &tip] {
                assert!(core.store(checkpoint).unwrap());
                finish(&mut core);
            }
            assert!(core.index[&root.key].row, "warm slots={warm_slots}");
            assert!(!core.index[&middle.key].row);
            assert_eq!(
                core.lookup(&history(64, 1), 0, u64::MAX).map(|hit| hit.key),
                Some(root.key)
            );
            assert!(core.pool.free_slots() >= core.pool.intake_slots());
            assert_clean_slots(&core);
        }
    }

    #[test]
    fn pressure_keeps_the_row_of_a_recently_used_parent_whose_child_branched_away() {
        let mut core = store_core(4, 6, false);
        let main = history(256, 1);
        let root = published(&main, 64, None, 0, 1);
        let older = published(&main, 128, Some(64), 0, 2);
        let resume = published(&main, 192, Some(128), 0, 3);
        for checkpoint in [&root, &older, &resume] {
            assert!(core.store(checkpoint).unwrap());
            finish(&mut core);
        }
        // A side request reuses the main conversation's last checkpoint and
        // then diverges, so its record cannot resume the main conversation.
        core.reused(&resume.key);
        let mut branch = PrefixHistory::new(IDENTITY);
        let shared: Vec<u32> = (0..192u32)
            .map(|t| t.wrapping_mul(2654435761).wrapping_add(1))
            .collect();
        branch.append(&shared, &[]).unwrap();
        branch
            .append(&(0..64u32).map(|t| 7_000_000 + t).collect::<Vec<_>>(), &[])
            .unwrap();
        let side = published(&branch, 256, Some(192), 0, 4);
        assert!(core.store(&side).unwrap());
        finish(&mut core);
        assert!(
            !core.index[&older.key].row,
            "the older redundant row is reclaimed first"
        );
        assert!(
            core.index[&resume.key].row,
            "the recently used parent keeps its row"
        );
        assert_eq!(
            core.lookup(&main, 0, u64::MAX).map(|hit| hit.key),
            Some(resume.key)
        );
        assert_clean_slots(&core);
    }

    #[test]
    fn pressure_thinning_waits_for_the_last_row_pin() {
        let mut core = store_core(6, 1, false);
        let full = history(192, 1);
        let root = published(&full, 64, None, 0, 1);
        let parent = published(&full, 128, Some(64), 0, 2);
        let child = published(&full, 192, Some(128), 0, 3);
        for checkpoint in [&root, &parent] {
            assert!(core.store(checkpoint).unwrap());
            finish(&mut core);
        }
        core.pin_record(&parent.key).unwrap();
        assert!(core.store(&child).unwrap());
        finish(&mut core);
        assert!(core.index[&parent.key].row);
        assert!(core.thinning.contains(&parent.key));
        let before = core.pool.free_slots();
        core.unpin_record(&parent.key).unwrap();
        core.settle(&mut Vec::new());
        assert!(!core.index[&parent.key].row);
        assert_eq!(core.pool.free_slots(), before + core.layout.row_slots());
        assert!(!core.thinning.contains(&parent.key));
        assert_clean_slots(&core);
    }

    #[test]
    fn thinning_queue_keeps_only_resident_records_after_removal_and_eviction() {
        for remove_explicitly in [false, true] {
            let mut core = store_core(7, 1, false);
            for salt in 1..=64 {
                let full = history(192, salt);
                let checkpoints = [
                    published(&full, 64, None, 0, 1),
                    published(&full, 128, Some(64), 0, 2),
                    published(&full, 192, Some(128), 0, 3),
                ];
                for checkpoint in &checkpoints {
                    assert!(core.store(checkpoint).unwrap());
                    finish(&mut core);
                }
                if remove_explicitly {
                    // Expiration and explicit removal share this record-removal path.
                    for checkpoint in checkpoints.iter().rev() {
                        if core.index.contains(&checkpoint.key) {
                            core.remove_record(&checkpoint.key).unwrap();
                        }
                    }
                }
                assert!(
                    core.thinning.iter().all(|key| core.index.contains(key)),
                    "stale thinning keys after chain {salt}, explicit removal={remove_explicitly}"
                );
                assert!(core.thinning.len() <= core.index.len());
                assert_clean_slots(&core);
            }
        }
    }

    #[test]
    fn a_record_one_slot_larger_than_warm_is_oversize() {
        let geometry = [geometry(PT, &[("kv", PAGE)], ROW)];
        let (copier, _) = crate::testing::SimulatedGpu::shared_mapped(&geometry).unwrap();
        let mut store = MemoryStore::new(IDENTITY, host_pool(1), copier).unwrap();
        let checkpoint = published(&history(64, 1), 64, None, 0, 1);
        assert_eq!(store.store(&checkpoint).unwrap(), StoreOutcome::Oversize);
        store.close().unwrap();
    }

    #[test]
    fn releasing_a_host_pin_notifies_capacity_waiters() {
        let geometry = [crate::testing::geometry(64, &[("kv", PAGE)], ROW)];
        let (copier, _) = crate::testing::SimulatedGpu::shared_mapped(&geometry).unwrap();
        let pool = host_pool(2);
        let mut store = MemoryStore::new(IDENTITY, pool, copier).unwrap();
        let checkpoint = published(&history(64, 1), 64, None, 0, 1);
        assert_eq!(store.store(&checkpoint).unwrap(), StoreOutcome::Queued);
        let mut events = Vec::new();
        store.poll(&mut events).unwrap();
        store.pin_record(&checkpoint.key).unwrap();
        let progress = store.stats().progress;
        assert_eq!(
            store.pool().free_slots() + store.core.clean_slots,
            store.pool().intake_slots()
        );
        store.unpin_record(&checkpoint.key).unwrap();
        assert!(store.stats().progress > progress);
        assert_eq!(
            store.pool().free_slots() + store.core.clean_slots,
            store.pool().intake_slots() + 2
        );
        store.close().unwrap();
    }

    #[test]
    fn published_prompt_copy_survives_reply_and_gpu_storage_reuse() {
        let geometry = [crate::testing::geometry(64, &[("kv", PAGE)], ROW)];
        let (copier, gpu) = crate::testing::SimulatedGpu::shared_mapped(&geometry).unwrap();
        let pool = host_pool(4);
        let mut store = MemoryStore::new(IDENTITY, pool, copier).unwrap();
        let full = history(128, 1);
        let prompt = published(&full, 64, None, 0, 1);
        let reply = published(&full, 128, Some(64), 0, 2);
        gpu.pages.lock().unwrap().insert(0, vec![3; PAGE as usize]);
        gpu.rows.lock().unwrap().insert(1, vec![17; ROW as usize]);
        assert_eq!(store.store(&prompt).unwrap(), StoreOutcome::Queued);
        let mut events = Vec::new();
        store.poll(&mut events).unwrap();
        assert!(matches!(
            events.as_slice(),
            [StoreEvent::Stored { result: Ok(_), .. }]
        ));
        gpu.pages.lock().unwrap().insert(1, vec![4; PAGE as usize]);
        gpu.rows.lock().unwrap().insert(2, vec![18; ROW as usize]);
        assert_eq!(store.store(&reply).unwrap(), StoreOutcome::Queued);
        events.clear();
        store.poll(&mut events).unwrap();
        assert!(matches!(
            events.as_slice(),
            [StoreEvent::Stored { result: Ok(_), .. }]
        ));
        gpu.pages.lock().unwrap().insert(0, vec![99; PAGE as usize]);
        gpu.rows.lock().unwrap().insert(1, vec![99; ROW as usize]);
        let hit = store.lookup(&full, 0, 128).unwrap();
        assert_eq!(hit.key, prompt.key);
        store
            .fetch(
                hit,
                InboundTicket {
                    key: prompt.key,
                    pages: vec![PageId(10)],
                    slot: StateSlotId(3),
                },
            )
            .unwrap();
        events.clear();
        store.poll(&mut events).unwrap();
        assert!(matches!(
            events.as_slice(),
            [StoreEvent::Fetched { result: Ok(_), .. }]
        ));
        assert_eq!(gpu.pages.lock().unwrap()[&10], vec![3; PAGE as usize]);
        assert_eq!(gpu.rows.lock().unwrap()[&3], vec![17; ROW as usize]);
        store.close().unwrap();
    }

    #[test]
    fn gpu_reuse_refreshes_the_host_record_before_eviction() {
        let mut core = store_core(2, 2, false);
        let a = published(&history(64, 1), 64, None, 0, 1);
        let b = published(&history(64, 2), 64, None, 1, 2);
        let c = published(&history(64, 3), 64, None, 2, 3);
        for record in [&a, &b] {
            assert!(core.store(record).unwrap());
            finish(&mut core);
        }
        core.reused(&a.key);
        assert!(core.store(&c).unwrap());
        assert!(core.index.contains(&a.key));
        assert!(!core.index.contains(&b.key));
        finish(&mut core);
    }

    #[test]
    fn gpu_reuse_cannot_prevent_row_compaction_or_recreate_a_host_copy() {
        let mut core = store_core(3, 3, false);
        let full = history(128, 1);
        let root = published(&full, 1, None, 0, 99);
        assert!(core.store(&root).unwrap());
        finish(&mut core);
        let interior = published(&full, 64, Some(1), 0, 1);
        let child = published(&full, 128, Some(64), 0, 2);
        let stranger = published(&history(64, 2), 64, None, 2, 3);
        assert!(core.store(&interior).unwrap());
        finish(&mut core);
        assert!(core.store(&child).unwrap());
        finish(&mut core);
        core.pin_record(&child.key).unwrap();
        core.reused(&interior.key);
        assert!(core.store(&stranger).unwrap());
        finish(&mut core);
        assert!(!core.index.node(&interior.key).unwrap().row);
        core.reused(&interior.key);
        assert_eq!(core.lookup(&full, 0, 128).unwrap().key, root.key);
        core.unpin_record(&child.key).unwrap();
    }

    #[test]
    fn a_stored_root_keeps_its_offered_ancestors_for_the_pool_put() {
        let mut core = store_core(32, 4, false);
        let full = history(1200, 1);
        // No ancestor is indexed, so the record is a root that still names them all.
        let mut root = published(&full, 400, Some(200), 10, 1);
        root.ancestors.push(full.key_at(128).unwrap());
        assert!(core.store(&root).unwrap());
        assert_eq!(
            core.index.ancestor_keys(&root.key),
            [full.key_at(200).unwrap(), full.key_at(128).unwrap()]
        );
    }

    /// A publication at `consumed` whose offered ancestors are `ancestors`, nearest
    /// first, the nearest being its `parent`.
    fn published_under(
        history: &PrefixHistory,
        consumed: u64,
        ancestors: &[u64],
        first_page: u32,
        slot: u32,
    ) -> PublishedCheckpoint {
        let mut checkpoint = published(
            history,
            consumed,
            ancestors.first().copied(),
            first_page,
            slot,
        );
        checkpoint.ancestors = ancestors
            .iter()
            .map(|tokens| history.key_at(*tokens).unwrap())
            .collect();
        checkpoint
    }

    /// The pages the queued copy of `key` reads, in order.
    fn queued_pages(core: &Core, key: PrefixKey) -> Vec<PageId> {
        let (_, outbound) = core
            .outbound
            .iter()
            .find(|(_, outbound)| outbound.key == key)
            .expect("the record is copying out");
        outbound
            .pending
            .queued
            .iter()
            .flat_map(|job| job.pages.iter().map(|(page, _)| *page))
            .collect()
    }

    /// Poll `store` until every copy-out it accepted has finished.
    fn settle_store(store: &mut MemoryStore) {
        let deadline = Instant::now() + Duration::from_secs(20);
        let mut events = Vec::new();
        while !store.core.outbound.is_empty() {
            assert!(Instant::now() < deadline, "copy-outs did not finish");
            store.poll(&mut events).unwrap();
            std::thread::yield_now();
        }
    }

    /// Store `checkpoint` as an Anchor and finish its copy.
    fn store_anchor(core: &mut Core, history: &PrefixHistory, consumed: u64, slot: u32) {
        let mut anchor = published(history, consumed, None, 0, slot);
        anchor.capture_role = crate::CaptureRole::Anchor;
        assert!(core.store(&anchor).unwrap());
        finish(core);
    }

    #[test]
    fn a_terminal_endpoint_links_under_the_held_anchor_past_an_unstored_prompt_end() {
        // Anchor A (a row, held) at 10 pages; the prompt-end Endpoint B shares A's
        // page and is never stored; the terminal Endpoint C is 7 pages past A.
        let mut core = store_core(64, 8, false);
        let full = history(1200, 1);
        store_anchor(&mut core, &full, 640, 1);
        let anchor = full.key_at(640).unwrap();
        let terminal = published_under(&full, 1098, &[642, 640], 0, 3);
        assert_eq!(terminal.parent(), Some(full.key_at(642).unwrap()));
        assert!(core.store(&terminal).unwrap());
        let node = core.index.node(&terminal.key).unwrap();
        assert_eq!(node.parent, Some(anchor));
        assert_eq!(node.tail_pages, 7);
        assert!(node.location.row.is_some());
        let copied = queued_pages(&core, terminal.key);
        assert_eq!(copied, (10..17).map(PageId).collect::<Vec<_>>());
        // The Anchor was the lineage's first root; C is the one linked deeper than its
        // nearest offered ancestor, and copied only its seven pages.
        assert_eq!(core.stats().root_records[0], [1, 0]);
        assert_eq!(core.stats().deeper_link_records[0], 1);
        assert_eq!(core.stats().root_pages[0], [10, 0]);
        assert_eq!(core.stats().deeper_link_pages[0], 7);
        finish(&mut core);
        // The chain restores whole: A's ten pages, then the seven.
        let hit = core.lookup(&full, 0, u64::MAX).unwrap();
        assert_eq!(hit.key, terminal.key);
        assert_eq!(hit.pages, 17);
    }

    #[test]
    fn root_copies_count_pages_by_whether_ancestors_were_offered() {
        let mut core = store_core(64, 8, false);
        let full = history(1200, 1);
        let terminal = published_under(&full, 1098, &[642, 640], 0, 3);
        assert!(core.store(&terminal).unwrap());
        let node = core.index.node(&terminal.key).unwrap();
        assert_eq!(node.parent, None);
        assert_eq!(node.tail_pages, 17);
        assert_eq!(
            queued_pages(&core, terminal.key),
            (0..17).map(PageId).collect::<Vec<_>>()
        );
        assert_eq!(core.stats().root_records[0], [0, 1]);
        assert_eq!(core.stats().deeper_link_records[0], 0);
        assert_eq!(core.stats().root_pages[0], [0, 17]);
        assert_eq!(core.stats().deeper_link_pages[0], 0);
        // Without any offered ancestor the reason is the first of its lineage.
        let first = published(&full, 1200, None, 100, 4);
        assert!(core.store(&first).unwrap());
        assert_eq!(core.stats().root_records[0], [1, 1]);
        assert_eq!(core.stats().deeper_link_records[0], 0);
        assert_eq!(core.stats().root_pages[0], [18, 17]);
        assert_eq!(core.stats().deeper_link_pages[0], 0);
        // The offered ancestors are the hint a pool put carries for the root.
        assert_eq!(
            core.index.ancestor_keys(&terminal.key),
            [full.key_at(642).unwrap(), full.key_at(640).unwrap()]
        );
    }

    #[test]
    fn the_deepest_held_ancestor_wins_over_a_shallower_one() {
        let mut core = store_core(96, 8, false);
        let full = history(1200, 1);
        store_anchor(&mut core, &full, 320, 1);
        let shallow = full.key_at(320).unwrap();
        let deep = published_under(&full, 640, &[320], 0, 2);
        assert!(core.store(&deep).unwrap());
        finish(&mut core);
        assert_eq!(core.index[&deep.key].parent, Some(shallow));
        let terminal = published_under(&full, 1098, &[642, 640, 320], 0, 3);
        assert!(core.store(&terminal).unwrap());
        assert_eq!(core.index[&terminal.key].parent, Some(deep.key));
        assert_eq!(core.index[&terminal.key].tail_pages, 7);
        finish(&mut core);
    }

    #[test]
    fn a_held_same_page_message_ahead_of_an_unheld_anchor_is_the_parent() {
        // The Anchor X is not held. The Message M shares X's page, is held, and is
        // nearer: M is the only held key.
        let mut core = store_core(64, 8, false);
        let full = history(1200, 1);
        let mut message = published(&full, 330, None, 0, 1);
        message.capture_role = crate::CaptureRole::Message;
        assert!(core.store(&message).unwrap());
        finish(&mut core);
        let terminal = published_under(&full, 522, &[340, 330, 320], 0, 2);
        assert!(core.store(&terminal).unwrap());
        let node = core.index.node(&terminal.key).unwrap();
        assert_eq!(node.parent, Some(message.key));
        assert_eq!(node.tail_pages, 3);
        assert_eq!(
            queued_pages(&core, terminal.key),
            (5..8).map(PageId).collect::<Vec<_>>()
        );
        finish(&mut core);
    }

    #[test]
    fn a_publication_waits_for_the_first_known_ancestor_still_copying_out() {
        // The nearest ancestor was never stored. The next copy-out is in flight and a
        // deeper one is ready: the publication waits for the nearer one rather than
        // copying pages the nearer one will hold.
        let mut core = store_core(96, 8, false);
        let full = history(1200, 1);
        store_anchor(&mut core, &full, 320, 1);
        let held = published_under(&full, 640, &[320], 0, 2);
        assert!(core.store(&held).unwrap());
        let terminal = published_under(&full, 1098, &[700, 640, 320], 0, 3);
        assert!(core.store(&terminal).unwrap());
        assert!(!core.index.contains(&terminal.key));
        assert_eq!(core.deferred.len(), 1);
        assert_eq!(core.deferred[0].0, held.key);
        finish(&mut core);
        let node = core.index.node(&terminal.key).unwrap();
        assert_eq!(node.parent, Some(held.key));
        assert_eq!(node.tail_pages, 7);
        assert!(core.deferred.is_empty());
        finish(&mut core);
    }

    #[test]
    fn a_failed_copy_defers_its_child_until_the_next_ancestor_is_ready() {
        let mut core = store_core(96, 8, false);
        let full = history(1200, 1);
        let near = published_under(&full, 640, &[], 0, 1);
        let far = published_under(&full, 320, &[], 100, 2);
        assert!(core.store(&far).unwrap());
        assert!(core.store(&near).unwrap());
        let terminal = published_under(&full, 1098, &[640, 320], 0, 3);
        assert!(core.store(&terminal).unwrap());
        assert_eq!(core.deferred[0].0, near.key);
        // The nearer copy-out fails while the farther is still in flight.
        let mut submitted = Vec::new();
        pump_into(&mut core, &mut submitted);
        let (failing, running): (Vec<_>, Vec<_>) = submitted
            .iter()
            .partition(|job| job.pages.first().map(|(page, _)| *page) == Some(PageId(0)));
        let mut events = Vec::new();
        for job in &failing {
            core.absorb(reply(job, Err(invalid("copy engine fault"))));
        }
        core.settle(&mut events);
        assert!(!core.index.contains(&near.key));
        // It waits on the farther ancestor, which is still copying out.
        assert_eq!(core.deferred.len(), 1);
        assert_eq!(core.deferred[0].0, far.key);
        assert!(!core.index.contains(&terminal.key));
        for job in &running {
            core.absorb(reply(job, Ok(())));
        }
        core.settle(&mut events);
        finish(&mut core);
        let node = core.index.node(&terminal.key).unwrap();
        assert_eq!(node.parent, Some(far.key));
        assert_eq!(node.tail_pages, 12);
    }

    /// An Endpoint that shares its page with a held Anchor keeps no row of its own:
    /// the Anchor's row and an in-page replay restore it. That holds only when the
    /// record is stored under the Anchor, so the row and the parent must agree.
    fn assert_row_follows_parent(core: &Core, key: PrefixKey, anchor: PrefixKey) {
        let node = core.index.node(&key).expect("the endpoint is stored");
        if !node.row {
            assert_eq!(
                node.parent,
                Some(anchor),
                "an endpoint without a row must hang under the row that covers it"
            );
            assert!(core.index.covered_endpoint(
                key,
                node.parent,
                crate::CaptureRole::Endpoint,
                node.children(),
                |n| n.ready
            ));
        }
    }

    #[test]
    fn store_links_a_covered_endpoint_to_its_covering_row() {
        let full = history(1200, 1);
        // The Anchor at 640 tokens holds a row; the unstored prompt-end sits at 642 and
        // the terminal Endpoint at 650 shares their page, so the Anchor covers it.
        let covered = published_under(&full, 650, &[642, 640], 0, 3);
        let anchor = full.key_at(640).unwrap();

        let mut core = store_core(64, 8, false);
        store_anchor(&mut core, &full, 640, 1);
        assert!(core.store(&covered).unwrap());
        assert!(!core.index[&covered.key].row);
        assert_row_follows_parent(&core, covered.key, anchor);
        finish(&mut core);
    }

    #[test]
    fn deferred_retry_links_a_covered_endpoint_to_its_covering_row() {
        let full = history(1200, 1);
        let covered = published_under(&full, 650, &[642, 640], 0, 3);
        let anchor = full.key_at(640).unwrap();
        let mut core = store_core(64, 8, false);
        let mut first = published(&full, 640, None, 0, 1);
        first.capture_role = crate::CaptureRole::Anchor;
        assert!(core.store(&first).unwrap());
        assert!(core.store(&covered).unwrap());
        assert_eq!(core.deferred.len(), 1);
        finish(&mut core);
        assert!(!core.index[&covered.key].row);
        assert_row_follows_parent(&core, covered.key, anchor);
    }

    #[test]
    fn preflight_links_a_covered_endpoint_to_its_covering_row() {
        let full = history(1200, 1);
        let covered = published_under(&full, 650, &[642, 640], 0, 3);
        let anchor = full.key_at(640).unwrap();
        let geometry = [geometry(PT, &[("kv", PAGE)], ROW)];
        let (copier, _) = crate::testing::SimulatedGpu::shared_mapped(&geometry).unwrap();
        let mut store = MemoryStore::new(IDENTITY, host_pool(64), copier).unwrap();
        let mut first = published(&full, 640, None, 0, 1);
        first.capture_role = crate::CaptureRole::Anchor;
        assert_eq!(store.store(&first).unwrap(), StoreOutcome::Queued);
        settle_store(&mut store);
        assert_eq!(store.store(&covered).unwrap(), StoreOutcome::Queued);
        assert!(!store.core.index[&covered.key].row);
        assert_row_follows_parent(&store.core, covered.key, anchor);
        store.close().unwrap();
    }

    #[test]
    fn terminal_anchor_and_branch_restore_exact_bytes() {
        // Two ranks, each with its own planes and row share.
        let geometry = [
            geometry(PT, &[("kv", PAGE)], ROW),
            geometry(PT, &[("kv", PAGE)], ROW),
        ];
        let layout = Layout::new(&geometry).unwrap();
        let (page_bytes, row_bytes) = (
            layout.page_record_bytes as usize,
            layout.row_record_bytes as usize,
        );
        let (copier, gpu) = crate::testing::SimulatedGpu::shared_mapped(&geometry).unwrap();
        let intake = crate::offload::intake_slots(&layout, 1);
        let pool = SlabPool::new(page_bytes as u64, 64 + intake, intake).unwrap();
        let mut store = MemoryStore::new(IDENTITY, pool, copier).unwrap();
        let page = |index: u32| -> Vec<u8> {
            (0..page_bytes)
                .map(|byte| (index as usize * 29 + byte / PAGE as usize * 71 + byte % 251) as u8)
                .collect()
        };
        let row = |slot: u32| -> Vec<u8> {
            (0..row_bytes)
                .map(|byte| (slot as usize * 17 + byte / ROW as usize * 91 + byte % 251) as u8)
                .collect()
        };
        for index in 0..17 {
            gpu.pages.lock().unwrap().insert(index, page(index));
        }
        gpu.rows.lock().unwrap().insert(1, row(1));
        gpu.rows.lock().unwrap().insert(3, row(3));
        let full = history(1200, 1);
        let mut anchor = published(&full, 640, None, 0, 1);
        anchor.capture_role = crate::CaptureRole::Anchor;
        // The prompt-end shares the Anchor's page and is never stored.
        let terminal = published_under(&full, 1098, &[642, 640], 0, 3);
        assert_eq!(store.store(&anchor).unwrap(), StoreOutcome::Queued);
        settle_store(&mut store);
        assert_eq!(store.store(&terminal).unwrap(), StoreOutcome::Queued);
        settle_store(&mut store);
        assert_eq!(
            store.core.index[&terminal.key].parent,
            Some(anchor.key),
            "the terminal links under the Anchor"
        );

        let mut branch = history(640, 1);
        branch.append(&[99; 300], &[]).unwrap();
        let mut scratch = 100u32;
        for (history, key, pages, slot) in [
            (history(1098, 1), terminal.key, 17u32, 3u32),
            (history(640, 1), anchor.key, 10, 1),
            (branch, anchor.key, 10, 1),
        ] {
            let hit = store.lookup(&history, 0, u64::MAX).unwrap();
            assert_eq!((hit.key, hit.pages), (key, pages as usize));
            store
                .fetch(
                    hit,
                    InboundTicket {
                        key,
                        pages: (scratch..scratch + pages).map(PageId).collect(),
                        slot: StateSlotId(scratch),
                    },
                )
                .unwrap();
            crate::testing::poll_until(&mut store, Instant::now() + Duration::from_secs(20), |event| {
                matches!(event, StoreEvent::Fetched { result: Ok(_), .. })
            });
            for index in 0..pages {
                assert_eq!(
                    gpu.pages.lock().unwrap()[&(scratch + index)],
                    page(index),
                    "page {index} of the restore of {key:?}"
                );
            }
            assert_eq!(gpu.rows.lock().unwrap()[&scratch], row(slot));
            scratch += 100;
        }
        store.close().unwrap();
    }

    #[test]
    fn the_preflight_sizes_a_record_under_the_ancestor_the_store_will_choose() {
        // The chain is too large to hold as a root, but the Anchor holds its first two
        // pages, so the record is stored under it. The preflight must not call it
        // oversize because it priced the whole chain.
        let geometry = [geometry(PT, &[("kv", PAGE)], ROW)];
        let (copier, _) = crate::testing::SimulatedGpu::shared_mapped(&geometry).unwrap();
        let mut store = MemoryStore::new(IDENTITY, host_pool(12), copier).unwrap();
        let full = history(1200, 1);
        let mut anchor = published(&full, 128, None, 0, 1);
        anchor.capture_role = crate::CaptureRole::Anchor;
        assert_eq!(store.store(&anchor).unwrap(), StoreOutcome::Queued);
        settle_store(&mut store);
        // 12 pages and a row cannot be a root in 12 slots; 10 pages and a row can.
        let terminal = published_under(&full, 12 * PT + 5, &[130, 128], 0, 2);
        assert_ne!(store.store(&terminal).unwrap(), StoreOutcome::Oversize);
        store.close().unwrap();
    }

    #[test]
    fn store_dedupes_shapes_and_defers_children_of_records_in_flight() {
        let mut core = store_core(32, 4, false);
        let full = history(1200, 1);
        let root = published(&full, 200, None, 10, 1);
        assert!(core.store(&root).unwrap());
        assert!(!core.store(&root).unwrap());
        assert_eq!(core.stats().store_skipped, 1);
        assert_eq!(core.outbound.len(), 1);
        let node = core.index.node(&root.key).unwrap();
        assert!(!node.ready);
        assert!(node.pinned());
        assert_eq!(node.location.pages.len(), 3);
        assert!(node.location.row.is_some());
        assert!(node.location.durable);
        assert_eq!(core.pool.free_slots(), core.pool.intake_slots() + 32);

        // The child arrives while the root's copy-out is in flight: it waits.
        let child = published(&full, 400, Some(200), 10, 2);
        assert!(core.store(&child).unwrap());
        assert!(!core.store(&child).unwrap());
        assert!(!core.index.contains(&child.key));
        assert_eq!(core.deferred.len(), 1);
        assert_eq!(core.stats().outbound_in_flight, 2);

        let mut submitted = Vec::new();
        core.pump(&mut |job| {
            submitted.push(job);
            Ok(())
        });
        assert_eq!(submitted.len(), 1);
        let job = &submitted[0];
        assert_eq!(job.direction, Direction::Out);
        assert_eq!(
            job.pages.iter().map(|(page, _)| *page).collect::<Vec<_>>(),
            [PageId(10), PageId(11), PageId(12)]
        );
        assert_eq!(job.row.clone().map(|(slot, _)| slot), Some(StateSlotId(1)));
        let slots = &core.index.node(&root.key).unwrap().location;
        for ((_, address), slot) in job.pages.iter().zip(&slots.pages) {
            assert_eq!(*address, core.pool.slot_address(*slot));
        }
        assert_eq!(
            job.row.as_ref().unwrap().1[0],
            core.pool.slot_address(slots.row.as_ref().unwrap()[0])
        );

        let mut events = Vec::new();
        core.absorb(reply(job, Ok(())));
        core.settle(&mut events);
        assert_eq!(stored(&events), [(root.key, Some(3 * PAGE + ROW))]);
        let node = core.index.node(&root.key).unwrap();
        assert!(node.ready);
        assert!(!node.pinned());
        assert_eq!(core.stats().stored, 1);
        assert_eq!(core.stats().bytes_out, 3 * PAGE + ROW);

        // The deferred child starts as the root's child with only its tail pages.
        assert!(core.deferred.is_empty());
        assert_eq!(core.outbound.len(), 1);
        let node = core.index.node(&child.key).unwrap();
        assert_eq!(node.parent, Some(root.key));
        assert_eq!(node.tail_pages, 3);
        assert_eq!(node.location.pages.len(), 3);
        assert_eq!(core.index.node(&root.key).unwrap().children(), 1);
        let job = core
            .outbound
            .values()
            .next()
            .unwrap()
            .pending
            .queued
            .front()
            .unwrap()
            .clone();
        assert_eq!(
            job.pages.iter().map(|(page, _)| *page).collect::<Vec<_>>(),
            [PageId(13), PageId(14), PageId(15)]
        );
        assert_eq!(
            stored(&finish(&mut core)),
            [(child.key, Some(3 * PAGE + ROW))]
        );

        // A checkpoint whose parent is absent becomes a root holding its whole chain.
        let orphan = published(&full, 1000, Some(900), 40, 3);
        assert!(core.store(&orphan).unwrap());
        let node = core.index.node(&orphan.key).unwrap();
        assert_eq!(node.parent, None);
        assert_eq!(node.tail_pages, 15);
        assert_eq!(node.location.pages.len(), 15);
        let job = core
            .outbound
            .values()
            .next()
            .unwrap()
            .pending
            .queued
            .front()
            .unwrap()
            .clone();
        assert_eq!(job.pages.len(), 15);
        assert_eq!(job.pages[0].0, PageId(40));
        assert_eq!(
            stored(&finish(&mut core)),
            [(orphan.key, Some(15 * PAGE + ROW))]
        );
        assert_eq!(core.index.len(), 3);
        assert_eq!(core.stats().memory_records, 3);
        assert_eq!(core.stats().memory_bytes, 24 * PAGE);

        let mut bad = published(&full, 600, Some(400), 50, 4);
        bad.tail_pages = bad.chain_pages.len() + 1;
        assert!(core.store(&bad).is_err());
        assert!(!core.index.contains(&bad.key));
    }

    #[test]
    fn a_failed_copy_out_removes_the_record_and_restarts_children_as_roots() {
        let mut core = store_core(32, 4, false);
        let full = history(1200, 2);
        let root = published(&full, 200, None, 0, 1);
        let child = published(&full, 400, Some(200), 0, 2);
        assert!(core.store(&root).unwrap());
        assert!(core.store(&child).unwrap());
        let mut submitted = Vec::new();
        core.pump(&mut |job| {
            submitted.push(job);
            Ok(())
        });
        assert_eq!(submitted.len(), 1);
        let mut events = Vec::new();
        core.absorb(reply(&submitted[0], Err(invalid("copy engine fault"))));
        core.settle(&mut events);
        assert_eq!(stored(&events), [(root.key, None)]);
        assert!(!core.index.contains(&root.key));
        assert_eq!(core.stats().store_failed, 1);
        // The child no longer has a parent in the index: it stores its whole chain.
        let node = core.index.node(&child.key).unwrap();
        assert_eq!(node.parent, None);
        assert_eq!(node.location.pages.len(), 6);
        assert_eq!(core.pool.free_slots(), core.pool.intake_slots() + 29);
        assert_eq!(
            stored(&finish(&mut core)),
            [(child.key, Some(6 * PAGE + ROW))]
        );
        assert_eq!(core.pool.free_slots(), core.pool.intake_slots() + 29);
        assert_eq!(core.stats().stored, 1);
    }

    #[test]
    fn windows_hold_sixty_four_pages_and_two_are_in_flight_at_a_time() {
        let pages: Vec<(PageId, usize)> = (0..200u32).map(|id| (PageId(id), 0x1000)).collect();
        let row = Some((StateSlotId(5), vec![0x9000]));
        let queued = windows(JobId(3), Direction::Out, pages.clone(), row.clone());
        assert_eq!(queued.len(), 4);
        for (window, job) in queued.iter().enumerate() {
            assert_eq!(job.id, JobId(3));
            assert_eq!(job.window as usize, window);
            assert_eq!(job.direction, Direction::Out);
            let expected = if window == 3 { 8 } else { WINDOW_PAGES };
            assert_eq!(job.pages.len(), expected);
            assert_eq!(job.pages[0].0, PageId(window as u32 * WINDOW_PAGES as u32));
            assert_eq!(job.row, if window == 3 { row.clone() } else { None });
        }
        let exact = windows(JobId(4), Direction::In, pages[..128].to_vec(), row.clone());
        assert_eq!(exact.len(), 2);
        assert_eq!(exact[1].row, row);
        let only_row = windows(JobId(5), Direction::In, Vec::new(), row.clone());
        assert_eq!(only_row.len(), 1);
        assert!(only_row[0].pages.is_empty());
        assert_eq!(only_row[0].row, row);
        assert!(windows(JobId(6), Direction::In, Vec::new(), None).is_empty());

        let mut core = store_core(256, 2, false);
        let long = history(200 * PT + 1, 3);
        let checkpoint = published(&long, 200 * PT + 1, None, 0, 1);
        assert!(core.store(&checkpoint).unwrap());
        let mut submitted = Vec::new();
        pump_into(&mut core, &mut submitted);
        assert_eq!(submitted.len(), 2);
        assert_eq!(core.in_flight_jobs(), 2);
        {
            let pending = &core.outbound.values().next().unwrap().pending;
            assert_eq!(pending.in_flight, 2);
            assert_eq!(pending.queued.len(), 2);
            assert_eq!(pending.queued[0].window, 2);
        }
        pump_into(&mut core, &mut submitted);
        assert_eq!(submitted.len(), 2);

        let mut events = Vec::new();
        core.absorb(reply(&submitted[0], Ok(())));
        core.settle(&mut events);
        assert!(events.is_empty());
        pump_into(&mut core, &mut submitted);
        assert_eq!(submitted.len(), 3);
        assert_eq!(submitted[2].window, 2);
        assert!(submitted[2].row.is_none());
        core.absorb(reply(&submitted[1], Ok(())));
        core.absorb(reply(&submitted[2], Ok(())));
        core.settle(&mut events);
        assert!(events.is_empty());
        pump_into(&mut core, &mut submitted);
        assert_eq!(submitted.len(), 4);
        assert_eq!(submitted[3].window, 3);
        assert_eq!(submitted[3].pages.len(), 8);
        assert!(submitted[3].row.is_some());
        core.absorb(reply(&submitted[3], Ok(())));
        core.settle(&mut events);
        assert_eq!(stored(&events), [(checkpoint.key, Some(200 * PAGE + ROW))]);
        assert_eq!(core.in_flight_jobs(), 0);
        assert!(core.outbound.is_empty());
        assert!(core.index.node(&checkpoint.key).unwrap().ready);
    }

    #[test]
    fn a_refused_window_waits_while_replies_are_due_and_fails_otherwise() {
        let mut core = store_core(32, 4, false);
        let full = history(1200, 4);
        let first = published(&full, 200, None, 0, 1);
        let second = published(&full, 300, None, 10, 2);
        assert!(core.store(&first).unwrap());
        let mut accepted = Vec::new();
        core.pump(&mut |job| {
            accepted.push(job);
            Ok(())
        });
        assert_eq!(accepted.len(), 1);
        // The queue refuses the second record while the first is in flight: it waits.
        assert!(core.store(&second).unwrap());
        core.pump(&mut |_| Err(invalid("offload queue for rank 0 holds 16 jobs")));
        let waiting = core
            .outbound
            .values()
            .find(|outbound| outbound.key == second.key)
            .unwrap();
        assert_eq!(waiting.pending.in_flight, 0);
        assert_eq!(waiting.pending.queued.len(), 1);
        assert!(waiting.pending.error.is_none());
        let mut events = Vec::new();
        core.absorb(reply(&accepted[0], Ok(())));
        core.settle(&mut events);
        assert_eq!(stored(&events), [(first.key, Some(3 * PAGE + ROW))]);
        events.clear();
        core.pump(&mut |job| {
            accepted.push(job);
            Ok(())
        });
        assert_eq!(accepted.len(), 2);
        assert_eq!(accepted[1].id, JobId(2));
        core.absorb(reply(&accepted[1], Ok(())));
        core.settle(&mut events);
        assert_eq!(stored(&events), [(second.key, Some(4 * PAGE + ROW))]);

        // With nothing in flight a refusal fails the record and frees its slots.
        let third = published(&full, 500, None, 20, 3);
        let free = core.pool.free_slots();
        assert!(core.store(&third).unwrap());
        events.clear();
        core.pump(&mut |_| Err(invalid("offload thread for rank 0 has stopped")));
        core.settle(&mut events);
        assert_eq!(stored(&events), [(third.key, None)]);
        assert!(!core.index.contains(&third.key));
        assert_eq!(core.pool.free_slots(), free);
        assert_eq!(core.stats().store_failed, 1);
        assert_eq!(core.stats().stored, 2);
    }

    #[test]
    fn eviction_releases_the_slabs_of_durable_leaves_and_compacts_rows() {
        let mut core = store_core(9, 3, false);
        let full = history(1200, 5);
        let other = history(300, 6);
        let root = published(&full, 1, None, 0, 99);
        assert!(core.store(&root).unwrap());
        finish(&mut core);
        let interior = published(&full, 200, Some(1), 0, 1);
        let child = published(&full, 400, Some(200), 0, 2);
        assert!(core.store(&interior).unwrap());
        finish(&mut core);
        assert!(core.store(&child).unwrap());
        assert_eq!(core.pool.free_slots(), core.pool.intake_slots() + 3);

        // The parent keeps its row until the child successfully commits.
        let stranger = published(&other, 250, None, 20, 3);
        assert!(!core.store(&stranger).unwrap());
        assert!(core.record(&interior.key).unwrap().row.is_some());
        assert_eq!(stored(&finish(&mut core)).len(), 1);
        core.pin_record(&child.key).unwrap();
        assert!(core.store(&stranger).unwrap());
        let interior_node = core.index.node(&interior.key).unwrap();
        assert!(!interior_node.row);
        assert_eq!(interior_node.location.row, None);
        assert_eq!(interior_node.location.pages.len(), 3);
        assert!(core.index.contains(&child.key));
        assert_eq!(core.pool.free_slots(), core.pool.intake_slots());

        // Nothing is evictable for the pages a further record needs: it is skipped.
        let late = published(&other, 64, None, 30, 4);
        assert!(!core.store(&late).unwrap());
        assert_eq!(core.stats().store_skipped, 2);
        assert!(!core.index.contains(&late.key));
        assert_eq!(stored(&finish(&mut core)).len(), 1);
        core.unpin_record(&child.key).unwrap();

        // The compacted interior record no longer matches but still supplies its pages.
        assert_eq!(
            core.lookup(&history(250, 5), 0, u64::MAX).unwrap().key,
            root.key
        );
        let found = core.lookup(&full, 0, u64::MAX).unwrap();
        assert_eq!(found.chain.nodes, [root.key, interior.key, child.key]);

        // With every record ready, the least recently used leaf goes first;
        // the lookup touched the child, so the stranger is older.
        assert!(core.store(&late).unwrap());
        assert!(!core.index.contains(&stranger.key));
        assert!(core.index.contains(&child.key));
        assert!(core.index.contains(&interior.key));
        assert_eq!(core.pool.free_slots(), core.pool.intake_slots() + 2);
        finish(&mut core);

        // Removing the child leaves the page-only parent childless: both go.
        core.index.touch(&late.key);
        let wide = published(&other, 300, None, 40, 5);
        assert!(core.store(&wide).unwrap());
        assert!(!core.index.contains(&child.key));
        assert!(!core.index.contains(&interior.key));
        assert!(core.index.contains(&late.key));
        assert_eq!(core.pool.free_slots(), core.pool.intake_slots() + 4);
        finish(&mut core);

        // Records that are not durable are never evicted.
        let mut core = store_core(3, 1, false);
        let fresh = published(&full, 200, None, 0, 1);
        assert!(
            core.store_record(&fresh, None, &fresh.chain_pages, false)
                .unwrap()
        );
        finish(&mut core);
        assert!(!core.store(&stranger).unwrap());
        assert!(core.index.contains(&fresh.key));
        core.mark_durable(&fresh.key).unwrap();
        assert!(core.store(&stranger).unwrap());
        assert!(!core.index.contains(&fresh.key));
        assert!(core.index.contains(&stranger.key));
        finish(&mut core);

        // A record larger than the pool is refused without evicting anything.
        let huge = published(&full, 1200, None, 0, 2);
        assert!(!core.store(&huge).unwrap());
        assert!(core.index.contains(&stranger.key));
        assert_eq!(core.pool.free_slots(), core.pool.intake_slots());
    }

    #[test]
    fn row_compaction_releases_every_piece_of_the_coldest_interior_row() {
        let layout = Layout::new(&[geometry(PT, &[("kv", 4096)], 12288)]).unwrap();
        let pool = SlabPool::new(
            layout.page_record_bytes,
            15 + crate::offload::intake_slots(&layout, 1),
            crate::offload::intake_slots(&layout, 1),
        )
        .unwrap();
        let mut core = Core::new(IDENTITY, pool, layout, false);
        let full = history(128, 1);
        let interior = full.key_at(64).unwrap();
        let child = full.key_at(128).unwrap();
        let fresh = history(64, 2).key_at(64).unwrap();
        let root = full.key_at(1).unwrap();
        core.allocate(root, None, [1; 16], 0, true, true)
            .unwrap()
            .unwrap();
        core.complete_record(&root, true).unwrap();
        let old = core
            .allocate(interior, Some(root), [1; 16], 1, true, true)
            .unwrap()
            .unwrap();
        core.complete_record(&interior, true).unwrap();
        core.allocate(child, Some(interior), [1; 16], 1, true, true)
            .unwrap()
            .unwrap();
        core.complete_record(&child, true).unwrap();
        core.allocate(fresh, None, [2; 16], 1, true, true)
            .unwrap()
            .unwrap();
        core.complete_record(&fresh, true).unwrap();
        assert_eq!(core.pool.free_slots(), core.pool.intake_slots() + 3);
        assert_eq!(old.row.as_ref().unwrap().len(), 3);
        let free = core.pool.allocate(core.pool.free_slots()).unwrap();
        assert!(
            old.row
                .as_ref()
                .unwrap()
                .iter()
                .all(|slot| free.contains(slot))
        );
        core.pool.release(free);
        let next = history(1, 3).key_at(1).unwrap();
        let allocated = core
            .allocate(next, None, [3; 16], 0, true, true)
            .unwrap()
            .unwrap();
        assert_eq!(allocated.row.as_ref().unwrap().len(), 3);
        assert!(core.index[&root].row);
        assert_clean_slots(&core);
        assert!(core.index.node(&interior).unwrap().location.row.is_none());
        assert!(core.index.contains(&fresh));
        assert!(core.index.contains(&child));
        assert_eq!(core.pool.free_slots(), core.pool.intake_slots());
    }

    #[test]
    fn composite_records_are_allocated_completed_and_removed_through_the_flat_index() {
        let mut core = store_core(16, 4, true);
        let full = history(1200, 7);
        let key = full.key_at(400).unwrap();
        let bucket = full.bucket_at(400).unwrap();
        let record = core.allocate_record(key, bucket, 2, true).unwrap().unwrap();
        assert_eq!(record.pages.len(), 2);
        assert!(record.row.is_some());
        assert!(record.durable);
        let node = core.index.node(&key).unwrap();
        assert!(!node.ready);
        assert!(node.pinned());
        assert_eq!(node.parent, None);
        assert_eq!(node.location, record);
        assert!(core.record(&key).is_none());
        assert!(core.allocate_record(key, bucket, 2, true).is_err());
        core.complete_record(&key, true).unwrap();
        let node = core.index.node(&key).unwrap();
        assert!(node.ready);
        assert!(!node.pinned());
        assert_eq!(core.record(&key), Some(&record));
        core.remove_record(&key).unwrap();
        assert!(core.remove_record(&key).is_err());
        assert_eq!(core.pool.free_slots(), core.pool.intake_slots() + 20);

        let paged = core
            .allocate_record(key, bucket, 3, false)
            .unwrap()
            .unwrap();
        assert_eq!(paged.row, None);
        assert!(!core.index.node(&key).unwrap().row);
        core.complete_record(&key, false).unwrap();
        assert!(!core.index.contains(&key));
        assert_eq!(core.pool.free_slots(), core.pool.intake_slots() + 20);
        assert!(core.complete_record(&key, false).is_err());
        assert!(core.mark_durable(&key).is_err());

        // A child record under flat links is a root holding only its tail.
        let child = published(&full, 400, Some(200), 10, 2);
        let parent = child.parent().unwrap();
        let tail = child.tail_below(&parent, PT).unwrap();
        assert!(
            core.store_record(&child, Some(parent), tail, false)
                .unwrap()
        );
        assert!(
            !core
                .store_record(&child, Some(parent), tail, false)
                .unwrap()
        );
        let node = core.index.node(&child.key).unwrap();
        assert_eq!(node.parent, None);
        assert_eq!(node.tail_pages, 6);
        assert_eq!(node.location.pages.len(), 3);
        assert!(!node.location.durable);
        let job = core
            .outbound
            .values()
            .next()
            .unwrap()
            .pending
            .queued
            .front()
            .unwrap()
            .clone();
        assert_eq!(
            job.pages.iter().map(|(page, _)| *page).collect::<Vec<_>>(),
            [PageId(13), PageId(14), PageId(15)]
        );
        finish(&mut core);
        core.mark_durable(&child.key).unwrap();
        assert!(core.record(&child.key).unwrap().durable);
        assert!(core.lookup(&full, 0, u64::MAX).is_none());
        assert_eq!(core.stats().lookups, 0);
    }

    #[test]
    fn fetch_chain_validates_the_ticket_pins_the_chain_and_reports_completion() {
        let mut core = store_core(32, 4, false);
        let full = history(1200, 8);
        let root = published(&full, 200, None, 0, 1);
        let child = published(&full, 400, Some(200), 0, 2);
        assert!(core.store(&root).unwrap());
        finish(&mut core);
        assert!(core.store(&child).unwrap());
        finish(&mut core);
        let root_slabs = core.record(&root.key).unwrap().clone();
        let child_slabs = core.record(&child.key).unwrap().clone();

        // A resident checkpoint inside the root's tail skips the page it holds.
        let hit = core.lookup(&full, 100, u64::MAX).unwrap();
        assert_eq!(hit.key, child.key);
        assert_eq!(hit.tier, Tier::Dram);
        assert_eq!(hit.pages, 5);
        assert_eq!(hit.bytes, 5 * PAGE + ROW);
        assert_eq!(hit.chain.skip_pages, 1);
        assert!((hit.estimated_seconds - hit.bytes as f64 / INITIAL_MEMORY_RATE).abs() < 1e-12);
        assert_eq!(core.stats().lookups, 1);
        assert_eq!(core.stats().hits, 1);
        assert!(core.lookup(&history(100, 9), 0, u64::MAX).is_none());
        assert_eq!(core.stats().lookups, 2);
        assert_eq!(core.stats().hits, 1);

        let ticket = |pages: u32, slot: u32| InboundTicket {
            key: child.key,
            pages: (100..100 + pages).map(PageId).collect(),
            slot: StateSlotId(slot),
        };
        assert!(core.fetch_chain(&hit.chain, ticket(4, 7)).is_err());
        let mut wrong = ticket(5, 7);
        wrong.key = root.key;
        assert!(core.fetch_chain(&hit.chain, wrong).is_err());
        let mut hollow = hit.chain.clone();
        hollow.nodes.clear();
        assert!(core.fetch_chain(&hollow, ticket(5, 7)).is_err());
        let mut stranger = hit.chain.clone();
        stranger.nodes[0] = full.key_at(100).unwrap();
        assert!(core.fetch_chain(&stranger, ticket(5, 7)).is_err());
        assert!(!core.index.node(&root.key).unwrap().pinned());
        assert!(!core.index.node(&child.key).unwrap().pinned());
        assert!(core.inbound.is_empty());

        core.fetch_chain(&hit.chain, ticket(5, 7)).unwrap();
        assert!(core.fetch_chain(&hit.chain, ticket(5, 8)).is_err());
        assert!(core.index.node(&root.key).unwrap().pinned());
        assert!(core.index.node(&child.key).unwrap().pinned());
        assert_eq!(core.stats().inbound_in_flight, 1);
        let mut submitted = Vec::new();
        core.pump(&mut |job| {
            submitted.push(job);
            Ok(())
        });
        assert_eq!(submitted.len(), 1);
        let job = &submitted[0];
        assert_eq!(job.direction, Direction::In);
        let expected: Vec<(PageId, usize)> = (100..105)
            .map(PageId)
            .zip(
                root_slabs.pages[1..]
                    .iter()
                    .chain(&child_slabs.pages)
                    .map(|slot| core.pool.slot_address(*slot)),
            )
            .collect();
        assert_eq!(job.pages, expected);
        assert_eq!(
            job.row,
            Some((
                StateSlotId(7),
                vec![core.pool.slot_address(child_slabs.row.as_ref().unwrap()[0])]
            ))
        );
        // While the chain is pinned, eviction cannot take it.
        assert!(core.index.evict(true, |_| true, |_| false).is_none());
        let mut events = Vec::new();
        core.absorb(reply(job, Ok(())));
        core.settle(&mut events);
        match events.as_slice() {
            [StoreEvent::Fetched { key, result }] => {
                assert_eq!(*key, child.key);
                assert_eq!(*result.as_ref().unwrap(), 5 * PAGE + ROW);
            }
            other => panic!("unexpected events {other:?}"),
        }
        assert!(!core.index.node(&root.key).unwrap().pinned());
        assert!(!core.index.node(&child.key).unwrap().pinned());
        let stats = core.stats();
        assert_eq!(stats.fetched, 1);
        assert_eq!(stats.bytes_in, 5 * PAGE + ROW);
        assert_eq!(stats.reused_tokens, 300);
        assert_eq!(stats.inbound_in_flight, 0);
        assert!(stats.inbound_rate != INITIAL_MEMORY_RATE);
        assert!(stats.outbound_rate != INITIAL_MEMORY_RATE);

        // A failed window reports the failure once every window has replied.
        let hit = core.lookup(&full, 0, u64::MAX).unwrap();
        assert_eq!(hit.pages, 6);
        core.fetch_chain(&hit.chain, ticket(6, 9)).unwrap();
        submitted.clear();
        core.pump(&mut |job| {
            submitted.push(job);
            Ok(())
        });
        events.clear();
        core.absorb(reply(&submitted[0], Err(invalid("copy engine fault"))));
        core.settle(&mut events);
        match events.as_slice() {
            [StoreEvent::Fetched { key, result }] => {
                assert_eq!(*key, child.key);
                assert!(result.is_err());
            }
            other => panic!("unexpected events {other:?}"),
        }
        assert!(!core.index.node(&root.key).unwrap().pinned());
        assert_eq!(core.stats().fetch_failed, 1);
        assert_eq!(core.stats().fetched, 1);

        // Abandoning drops transfers in progress without events.
        core.fetch_chain(&hit.chain, ticket(6, 9)).unwrap();
        let late = published(&full, 700, Some(400), 0, 3);
        assert!(core.store(&late).unwrap());
        core.pump(&mut |_| Ok(()));
        core.abandon();
        assert!(core.inbound.is_empty());
        assert!(core.outbound.is_empty());
        assert!(!core.index.contains(&late.key));
        assert!(!core.index.node(&child.key).unwrap().pinned());
        assert_eq!(core.pool.free_slots(), core.pool.intake_slots() + 28);
    }

    #[test]
    fn a_deferred_publication_that_cannot_start_releases_those_waiting_for_it() {
        // Five pages and one row: the non-durable root holds four pages and
        // the row, so nothing can be allocated while it stays resident.
        let mut core = store_core(5, 1, false);
        let full = history(1200, 10);
        let root = published(&full, 256, None, 0, 1);
        let child = published(&full, 320, Some(256), 0, 2);
        let grandchild = published(&full, 384, Some(320), 0, 3);
        assert!(
            core.store_record(&root, None, &root.chain_pages, false)
                .unwrap()
        );
        assert!(core.store(&child).unwrap());
        assert!(core.store(&grandchild).unwrap());
        assert_eq!(core.deferred.len(), 2);
        assert_eq!(core.stats().outbound_in_flight, 3);

        // Both blocked publications release their GPU pins and become retries.
        let events = finish(&mut core);
        assert!(
            matches!(&events[0], StoreEvent::Stored { key, result: Ok(_), .. } if *key == root.key)
        );
        assert!(
            matches!(&events[1], StoreEvent::Deferred { checkpoint, reason: StoreReason::Slabs } if *checkpoint == child.id)
        );
        assert!(
            matches!(&events[2], StoreEvent::Deferred { checkpoint, reason: StoreReason::Slabs } if *checkpoint == grandchild.id)
        );
        assert!(core.deferred.is_empty());
        assert!(core.outbound.is_empty());
        assert!(!core.known(&child.key));
        assert!(!core.known(&grandchild.key));
        let stats = core.stats();
        assert_eq!(stats.outbound_in_flight, 0);
        assert_eq!(stats.stored, 1);
        assert_eq!(stats.store_failed, 0);
        assert_eq!(stats.store_skipped, 0);
        assert_eq!(core.pool.free_slots(), core.pool.intake_slots() + 1);
        let node = core.index.node(&root.key).unwrap();
        assert!(node.ready);
        assert!(!node.pinned());
        assert_eq!(node.children(), 0);

        // Neither failed key is deduped afterwards: once the root is gone the
        // child stores as a root holding its whole chain.
        core.remove_record(&root.key).unwrap();
        assert!(core.store(&child).unwrap());
        let node = core.index.node(&child.key).unwrap();
        assert_eq!(node.parent, None);
        assert_eq!(node.location.pages.len(), 5);
        assert_eq!(
            stored(&finish(&mut core)),
            [(child.key, Some(5 * PAGE + ROW))]
        );
    }

    #[test]
    fn allocating_a_child_never_evicts_the_parent_it_extends() {
        let mut core = store_core(9, 3, false);
        let full = history(1200, 11);
        let other = history(300, 12);
        let root = published(&full, 200, None, 0, 1);
        let child = published(&full, 400, Some(200), 0, 2);
        let stranger = published(&other, 200, None, 20, 3);
        for checkpoint in [&root, &child, &stranger] {
            assert!(core.store(checkpoint).unwrap());
            finish(&mut core);
        }
        assert_eq!(core.pool.free_slots(), core.pool.intake_slots());

        // The child is the least recently used leaf, but it is the parent the
        // grandchild extends: the stranger is evicted instead.
        let grandchild = published(&full, 600, Some(400), 0, 4);
        assert!(core.store(&grandchild).unwrap());
        assert!(core.index.contains(&root.key));
        assert!(core.index.contains(&child.key));
        assert!(!core.index.contains(&stranger.key));
        assert_eq!(
            core.index.node(&grandchild.key).unwrap().parent,
            Some(child.key)
        );
        let parent = core.index.node(&child.key).unwrap();
        assert!(!parent.pinned());
        assert_eq!(parent.children(), 1);
        // Admission preserves the root row and the parent being extended.
        assert!(core.record(&root.key).unwrap().row.is_some());
        assert!(core.record(&child.key).unwrap().row.is_some());
        assert_eq!(core.pool.free_slots(), core.pool.intake_slots());
        assert_eq!(
            stored(&finish(&mut core)),
            [(grandchild.key, Some(3 * PAGE + ROW))]
        );
        // Commit frees the former tip's row and retains its pages.
        assert_eq!(core.record(&child.key).unwrap().pages.len(), 3);
        assert!(core.record(&child.key).unwrap().row.is_none());
        assert!(core.record(&grandchild.key).unwrap().row.is_some());
        assert_eq!(core.pool.free_slots(), core.pool.intake_slots() + 1);

        // With nothing else evictable the publication is skipped rather than
        // stored at its parent's expense, and the parent's pin is released.
        let great = published(&full, 800, Some(600), 0, 5);
        assert!(!core.store(&great).unwrap());
        assert_eq!(core.stats().store_skipped, 1);
        assert_eq!(core.stats().store_failed, 0);
        assert!(!core.index.contains(&great.key));
        assert!(core.index.contains(&grandchild.key));
        assert!(!core.index.node(&grandchild.key).unwrap().pinned());
        assert_eq!(core.index.len(), 3);
        assert_eq!(core.pool.free_slots(), core.pool.intake_slots() + 1);
        assert_clean_slots(&core);
    }

    #[test]
    fn a_refusal_after_accepted_windows_keeps_them_counted_in_flight() {
        let mut core = store_core(256, 2, false);
        let long = history(200 * PT + 1, 13);
        let first = published(&long, 200 * PT + 1, None, 0, 1);
        assert!(core.store(&first).unwrap());
        let mut accepted = Vec::new();
        core.pump(&mut |job| {
            if accepted.is_empty() {
                accepted.push(job);
                Ok(())
            } else {
                Err(invalid("offload queue for rank 0 holds 16 jobs"))
            }
        });
        assert_eq!(accepted.len(), 1);
        assert_eq!(core.in_flight_jobs(), 1);
        {
            let pending = &core.outbound.values().next().unwrap().pending;
            assert_eq!(pending.in_flight, 1);
            assert_eq!(pending.queued.len(), 3);
            assert_eq!(pending.queued[0].window, 1);
            assert!(pending.error.is_none());
        }

        // A record refused while that window is outstanding waits for its reply.
        let short = history(200, 14);
        let second = published(&short, 200, None, 220, 2);
        assert!(core.store(&second).unwrap());
        core.pump(&mut |_| Err(invalid("offload queue for rank 0 holds 16 jobs")));
        assert!(
            core.outbound
                .values()
                .all(|outbound| outbound.pending.error.is_none())
        );
        assert_eq!(core.stats().store_failed, 0);

        let mut events = Vec::new();
        core.absorb(reply(&accepted[0], Ok(())));
        core.settle(&mut events);
        assert!(events.is_empty());
        assert_eq!(core.in_flight_jobs(), 0);
        let mut submitted = Vec::new();
        pump_into(&mut core, &mut submitted);
        assert_eq!(
            submitted
                .iter()
                .map(|job| (job.id, job.window))
                .collect::<Vec<_>>(),
            [(JobId(1), 1), (JobId(1), 2), (JobId(2), 0)]
        );
        assert_eq!(core.in_flight_jobs(), 3);
        for job in &submitted {
            core.absorb(reply(job, Ok(())));
        }
        core.settle(&mut events);
        assert_eq!(stored(&events), [(second.key, Some(3 * PAGE + ROW))]);
        assert_eq!(
            stored(&finish(&mut core)),
            [(first.key, Some(200 * PAGE + ROW))]
        );
        assert_eq!(core.stats().stored, 2);
    }

    #[test]
    fn restores_are_submitted_before_copy_outs() {
        let mut core = store_core(32, 4, false);
        let full = history(1200, 15);
        let root = published(&full, 200, None, 0, 1);
        assert!(core.store(&root).unwrap());
        finish(&mut core);
        let child = published(&full, 400, Some(200), 0, 2);
        assert!(core.store(&child).unwrap());
        let hit = core.lookup(&full, 0, u64::MAX).unwrap();
        assert_eq!(hit.key, root.key);
        let ticket = InboundTicket {
            key: root.key,
            pages: (100..103).map(PageId).collect(),
            slot: StateSlotId(7),
        };
        core.fetch_chain(&hit.chain, ticket).unwrap();
        let mut submitted = Vec::new();
        pump_into(&mut core, &mut submitted);
        assert_eq!(
            submitted
                .iter()
                .map(|job| job.direction)
                .collect::<Vec<_>>(),
            [Direction::In, Direction::Out]
        );
    }

    /// Marks every resident record as announced, as the hasher would have.
    fn announce_all(core: &mut Core) {
        let keys: Vec<_> = core.index.nodes().map(|node| node.key).collect();
        for key in keys {
            core.pin_record(&key).unwrap();
            core.announced.insert(key);
            core.unpin_record(&key).unwrap();
        }
    }

    fn announced_store(
        slots: usize,
        intake: usize,
        pass_through: bool,
    ) -> (MemoryStore, crate::testing::GpuMemory) {
        use crate::store::TierStore;
        let geometry = [geometry(PT, &[("kv", PAGE)], ROW)];
        let (copier, gpu) = crate::testing::SimulatedGpu::shared_mapped(&geometry).unwrap();
        let pool = SlabPool::new(PAGE, slots, intake).unwrap();
        let mut store = MemoryStore::open(IDENTITY, pool, copier, false, pass_through).unwrap();
        store.announce_to(Announcer::new(Arc::new(tokio::sync::Notify::new())));
        (store, gpu)
    }

    fn store_and_announce(store: &mut MemoryStore, checkpoints: &[&PublishedCheckpoint]) {
        let deadline = Instant::now() + Duration::from_secs(5);
        for cp in checkpoints {
            assert_eq!(store.store(cp).unwrap(), StoreOutcome::Queued);
            while !store.core.announced.contains(&cp.key) {
                assert!(
                    Instant::now() < deadline,
                    "checkpoint {:?} was not announced",
                    cp.key
                );
                store.poll(&mut Vec::new()).unwrap();
                std::thread::yield_now();
            }
        }
    }

    fn offered_path(core: &Core, tip: PrefixKey) -> Vec<Retiring> {
        let mut path = Vec::new();
        let mut cursor = Some(tip);
        while let Some(key) = cursor {
            if let Some(record) = core.retirement_record(key) {
                path.push(record);
            }
            cursor = core.index.node(&key).and_then(|node| node.parent);
        }
        path.reverse();
        path
    }

    fn retire_path_moved(core: &mut Core, tip: &PrefixKey) {
        let path = offered_path(core, *tip);
        core.retired(tip, Retirement::Moved, &path);
    }

    fn assert_clean_slots(core: &Core) {
        core.assert_clean_slots_invariant();
        let held: usize = core
            .index
            .nodes()
            .filter(|node| {
                node.pinned()
                    || !node.ready
                    || !node.location.durable
                    || (core.spill
                        && core.announced.contains(&node.key)
                        && !core.persisted_in_pool.contains_key(&node.key)
                        && core.can_persist_in_pool(node)
                        && core.spill_eligible_pool_node(node))
            })
            .map(|node| {
                core.layout
                    .record_slots(node.location.pages.len(), node.location.row.is_some())
            })
            .sum();
        assert_eq!(
            core.pool.slot_count() - core.pool.free_slots() - core.clean_slots,
            held
        );
        let reclaimable = core.reclaimable_clean_slots();
        for slots in [0, core.pool.free_slots(), core.pool.slot_count()] {
            assert_eq!(
                core.reserve(slots),
                slots.saturating_sub(core.pool.free_slots() + reclaimable)
            );
        }
    }

    #[test]
    fn clean_slot_counter_matches_a_scan_after_random_transitions() {
        for flat in [false, true] {
            for seed in 1..=8u64 {
                let layout = Layout::new(&[geometry(PT, &[("kv", 4096)], 12288)]).unwrap();
                let pool = SlabPool::new(
                    layout.page_record_bytes,
                    48 + crate::offload::intake_slots(&layout, 1),
                    crate::offload::intake_slots(&layout, 1),
                )
                .unwrap();
                let mut core = Core::new(IDENTITY, pool, layout, flat);
                let mut random = seed;
                for serial in 1..=2000u64 {
                    random = random.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let choice = (random >> 32) as usize;
                    let key = core
                        .index
                        .nodes()
                        .nth(choice % core.index.len().max(1))
                        .map(|node| node.key);
                    match choice % 14 {
                        0..=2 => {
                            let parent = key.filter(|key| !flat && core.index[key].ready);
                            if let Some(parent) = parent {
                                core.pin_record(&parent).unwrap();
                            }
                            let pages = 1 + (choice / 14) % 4;
                            let mut digest = [0; 16];
                            digest[..8].copy_from_slice(&serial.to_le_bytes());
                            let key = PrefixKey {
                                consumed_tokens: parent.map_or(1, |key| key.consumed_tokens)
                                    + pages as u64 * PT,
                                digest,
                            };
                            core.allocate(key, parent, [0; 16], pages, true, choice & 16 != 0)
                                .unwrap();
                            if let Some(parent) = parent {
                                core.unpin_record(&parent).unwrap();
                            }
                        }
                        3 => {
                            if let Some(key) = key
                                .filter(|key| !core.index[key].ready && core.index[key].pins() == 1)
                            {
                                core.complete_record(&key, choice & 16 != 0).unwrap();
                            }
                        }
                        4 => {
                            if let Some(key) = key.filter(|key| core.index[key].ready) {
                                core.pin_record(&key).unwrap();
                            }
                        }
                        5 => {
                            if let Some(key) = key.filter(|key| core.index[key].ready) {
                                let _ = core.unpin_record(&key);
                            }
                        }
                        6 => {
                            if let Some(key) = key {
                                core.mark_durable(&key).unwrap();
                            }
                        }
                        7 => {
                            if let Some(key) = key {
                                let _ = core.remove_record(&key);
                            }
                        }
                        8 => core.set_spill(choice & 16 != 0),
                        9 => {
                            if let Some(key) = key.filter(|key| core.index[key].ready) {
                                core.pin_record(&key).unwrap();
                                core.announced.insert(key);
                                core.unpin_record(&key).unwrap();
                            }
                        }
                        10 => {
                            if !flat && core.spill {
                                core.retire_for(1 + (choice / 14) % 8);
                                for offered in std::mem::take(&mut core.retiring) {
                                    let how = match (choice / 32) % 4 {
                                        0 => Retirement::Moved,
                                        1 => Retirement::MovedLeaf,
                                        2 => Retirement::Dropped,
                                        _ => Retirement::Failed,
                                    };
                                    let path = if how == Retirement::Moved {
                                        offered_path(&core, offered.key)
                                    } else {
                                        Vec::new()
                                    };
                                    core.retired(&offered.key, how, &path);
                                }
                            }
                        }
                        11 => {
                            if let Some(key) = key {
                                let role = if choice & 16 != 0 {
                                    crate::CaptureRole::Anchor
                                } else {
                                    crate::CaptureRole::Message
                                };
                                core.promote_role(&key, role);
                            }
                        }
                        12 => {
                            if let Some(key) = key {
                                core.drop_row(&key);
                            }
                        }
                        _ => {
                            core.finish_retired();
                        }
                    }
                    assert_clean_slots(&core);
                    let stats = core.stats();
                    assert_eq!(stats.slots_total, core.pool.slot_count());
                    assert_eq!(stats.intake_slots, core.pool.intake_slots());
                    assert_eq!(
                        stats.slots_used,
                        core.index
                            .nodes()
                            .map(|node| {
                                node.location.pages.len()
                                    + node.location.row.as_ref().map_or(0, Vec::len)
                            })
                            .sum::<usize>()
                    );
                }
            }
        }
    }

    #[test]
    fn gone_notices_remove_announced_records_from_the_clean_set() {
        use crate::store::TierStore;
        let geometry = [geometry(PT, &[("kv", PAGE)], ROW)];
        let (copier, _) = crate::testing::SimulatedGpu::shared_mapped(&geometry).unwrap();
        let mut store = MemoryStore::new(IDENTITY, host_pool(2), copier).unwrap();
        store.announce_to(Announcer::new(Arc::new(tokio::sync::Notify::new())));
        let checkpoint = published(&history(64, 1), 64, None, 0, 1);
        assert_eq!(store.store(&checkpoint).unwrap(), StoreOutcome::Queued);
        let deadline = Instant::now() + Duration::from_secs(5);
        while !store.core.announced.contains(&checkpoint.key) {
            assert!(Instant::now() < deadline, "record was not announced");
            store.poll(&mut Vec::new()).unwrap();
            std::thread::yield_now();
        }
        store.core.set_spill(true);
        assert_clean_slots(&store.core);
        store.core.remove_record(&checkpoint.key).unwrap();
        store.flush_announcements(&|_, parent| parent, &|_| None);
        assert!(!store.core.announced.contains(&checkpoint.key));
        assert_clean_slots(&store.core);
        store.close().unwrap();
    }

    #[test]
    fn allocation_preserves_intake_by_evicting_only_cold_clean_records() {
        let mut core = store_core(8, 4, true);
        assert_eq!(
            core.pool.intake_slots(),
            2 * (WINDOW_PAGES + core.layout.row_slots())
        );
        let mut records = Vec::new();
        for salt in 1..=4 {
            let h = history(600, salt);
            let key = h.key_at(128).unwrap();
            core.allocate(key, None, h.bucket_at(128).unwrap(), 2, true, salt != 1)
                .unwrap()
                .unwrap();
            core.complete_record(&key, true).unwrap();
            records.push(key);
        }
        // The dirty oldest record and a pinned clean record cannot be evicted.
        core.pin_record(&records[1]).unwrap();
        let h = history(600, 5);
        let next = h.key_at(128).unwrap();
        core.allocate(next, None, h.bucket_at(128).unwrap(), 2, true, false)
            .unwrap()
            .unwrap();
        assert!(core.index.contains(&records[0]));
        assert!(core.index.contains(&records[1]));
        assert!(!core.index.contains(&records[2]));
        assert!(core.index.contains(&records[3]));
        assert!(core.pool.free_slots() >= core.pool.intake_slots());
    }

    #[test]
    fn one_tib_fill_patterns_bound_clean_slack_to_two_intakes_plus_one_record() {
        // Only slot counts affect reserve decisions. This models writes; the real
        // spill path and its cap are covered by progress_spills_only_enough_to_cover_the_clean_floor.
        fn write_cold(core: &mut Core, target: usize) -> usize {
            let mut written = 0;
            while core.reserve(target) != 0 {
                let node = core
                    .index
                    .ordered()
                    .find(|node| !node.location.durable)
                    .unwrap();
                let key = node.key;
                written += core
                    .layout
                    .record_slots(node.location.pages.len(), node.location.row.is_some());
                core.mark_durable(&key).unwrap();
            }
            written
        }
        const WARM: usize = 1 << 16;
        for seed in 1..=8u64 {
            let geometry = [geometry(PT, &[("kv", 4096)], 23 * 4096)];
            let layout = Layout::new(&geometry).unwrap();
            let intake = crate::offload::intake_slots(&layout, 32);
            let pool = SlabPool::new(4096, WARM + intake, intake).unwrap();
            let mut core = Core::new(IDENTITY, pool, layout, true);
            let (mut random, mut arrived, mut written, mut largest) = (seed, 0, 0, 0);
            for serial in 1..=200u64 {
                random = random.wrapping_mul(6364136223846793005).wrapping_add(1);
                let pages = 1 + (random >> 32) as usize % 1024;
                let slots = core.layout.record_slots(pages, true);
                let mut digest = [0; 16];
                digest[..8].copy_from_slice(&serial.to_le_bytes());
                let key = PrefixKey {
                    consumed_tokens: pages as u64 * PT,
                    digest,
                };
                written += write_cold(&mut core, slots + intake);
                assert!(
                    core.allocate(key, None, [0; 16], pages, true, false)
                        .unwrap()
                        .is_some()
                );
                core.complete_record(&key, true).unwrap();
                arrived += slots;
                largest = largest.max(slots);
                written += write_cold(&mut core, 2 * intake);
                assert!(core.pool.free_slots() >= intake);
                assert!(written <= arrived.saturating_sub(WARM) + 2 * intake + largest);
                assert!(core.clean_slots <= 2 * intake + largest);
                if arrived <= WARM - intake {
                    assert_eq!(written, 0);
                }
            }
        }
    }

    #[test]
    fn recapture_refills_only_the_row_of_an_interior_key() {
        let mut core = store_core(32, 8, false);
        let h = history(512, 1);
        let mut middle = published(&h, 128, Some(64), 0, 2);
        for cp in [
            published(&h, 64, None, 0, 1),
            middle.clone(),
            published(&h, 192, Some(128), 0, 3),
        ] {
            assert!(core.store(&cp).unwrap());
            finish(&mut core);
        }
        core.drop_row(&middle.key);
        assert!(!core.index[&middle.key].row);
        let pages = core.index[&middle.key].location.pages.clone();
        middle.capture_role = crate::CaptureRole::Message;
        core.index[&middle.key].location.capture_role = middle.capture_role;
        assert_eq!(core.refill_row(&middle).unwrap(), StoreOutcome::Queued);
        finish(&mut core);
        let node = &core.index[&middle.key];
        assert!(node.ready && node.row);
        assert_eq!(node.location.pages, pages);
        assert_eq!(node.children(), 1);
        assert_eq!(core.stats.row_refills, 1);
    }

    #[test]
    fn a_refused_leaf_preserves_its_unconfirmed_ancestors() {
        let mut core = store_core(32, 8, false);
        let full = history(192, 1);
        let parent = published(&full, 128, Some(64), 0, 2);
        let leaf = published(&full, 192, Some(128), 0, 3);
        for cp in [
            published(&full, 64, None, 0, 1),
            parent.clone(),
            leaf.clone(),
        ] {
            assert!(core.store(&cp).unwrap());
            finish(&mut core);
        }
        announce_all(&mut core);
        core.set_spill(true);
        assert!(core.retire_for(1));
        let tip = core.retiring.pop().unwrap().key;
        assert_eq!(tip, leaf.key);
        core.retired(&tip, Retirement::Dropped, &[]);
        assert!(!core.index.contains(&tip));
        assert_eq!(core.lookup(&full, 0, u64::MAX).unwrap().key, parent.key);
    }

    #[test]
    fn a_failed_handoff_and_a_racing_claim_preserve_the_shared_fork() {
        for pass_through in [false, true] {
            let mut core = store_core(32, 8, false);
            core.pass_through = pass_through;
            let history = history(512, 1);
            let root = published(&history, 64, None, 0, 1);
            let fork = published(&history, 128, Some(64), 0, 2);
            let left = published(&history, 192, Some(128), 0, 3);
            let right = published(&history, 193, Some(128), 0, 4);
            for cp in [&root, &fork, &left, &right] {
                assert!(core.store(cp).unwrap());
                finish(&mut core);
                if cp.key == fork.key {
                    core.pin_record(&fork.key).unwrap();
                }
            }
            core.unpin_record(&fork.key).unwrap();
            core.settle(&mut Vec::new());
            announce_all(&mut core);
            core.set_spill(true);
            assert!(core.retire_for(1));
            let tip = core.retiring.pop().unwrap().key;
            core.retired(&tip, Retirement::Failed, &[]);
            assert_eq!(core.index.len(), 4);
            assert!(core.retire_for(1));
            let tip = core.retiring.pop().unwrap().key;
            core.pin_record(&tip).unwrap();
            retire_path_moved(&mut core, &tip);
            assert!(core.index.contains(&tip));
            core.unpin_record(&tip).unwrap();
            core.finish_retired();
            if pass_through {
                assert!(!core.index.contains(&tip));
                assert_eq!(core.index.len(), 3);
                assert!(core.index[&fork.key].row);
                assert_eq!(core.index[&fork.key].children(), 1);
            } else {
                assert!(core.index.contains(&tip));
                assert!(core.persisted_in_pool.contains_key(&tip));
                assert!(core.persisted_in_pool.contains_key(&fork.key));
                assert_eq!(core.index.len(), 4);
                assert!(core.index[&fork.key].row);
                assert_eq!(core.index[&fork.key].children(), 2);
            }
            assert_clean_slots(&core);
        }
    }

    #[test]
    fn retirement_counts_slots_including_rows() {
        let mut core = store_core(100, 4, false);
        for salt in 1..=3 {
            let h = history(600, salt);
            assert!(core.store(&published(&h, 128, None, 0, salt)).unwrap());
            finish(&mut core);
        }
        announce_all(&mut core);
        core.set_spill(true);
        assert!(core.retire_for(2 * core.layout.record_slots(2, true)));
        assert_eq!(core.held.len(), 2);
    }

    #[test]
    fn pass_through_retires_each_leaf_once_across_poll_batches() {
        use crate::store::TierStore;

        for pass_through in [false, true] {
            let intake = crate::offload::intake_slots(&layout(), 1);
            let reserve = if pass_through { 0 } else { intake };
            let (mut store, _) = announced_store(3 * intake, reserve, pass_through);
            let mut leaves = HashSet::new();
            for salt in 1..=7 {
                let h = history(2 * PT, salt);
                let root = published(&h, PT, None, 0, salt);
                if salt == 7 {
                    let child = published(&h, 2 * PT, Some(PT), 0, 8);
                    store_and_announce(&mut store, &[&root, &child]);
                    leaves.insert(child.key);
                } else {
                    store_and_announce(&mut store, &[&root]);
                    leaves.insert(root.key);
                }
            }
            store.set_spill(true);
            for count in [4, 3] {
                store.poll(&mut Vec::new()).unwrap();
                let offers = store.take_retiring();
                assert_eq!(offers.len(), if pass_through { count } else { 0 });
                store.poll(&mut Vec::new()).unwrap();
                assert!(store.take_retiring().is_empty());
                for offer in offers {
                    assert!(leaves.remove(&offer.key));
                    let path = offered_path(&store.core, offer.key);
                    store.retired(offer.key, PoolTier::Dram, Retirement::Moved, &path);
                }
            }
            assert_eq!(store.index().len(), if pass_through { 0 } else { 8 });
            store.close().unwrap();
        }
    }

    #[test]
    fn full_capture_buffer_retries_without_ownership_except_for_a_copying_parent() {
        let geometry = [geometry(PT, &[("kv", PAGE)], ROW)];
        let (copier, _) = crate::testing::SimulatedGpu::shared_mapped(&geometry).unwrap();
        let pool = SlabPool::new(PAGE, 3, 0).unwrap();
        let mut store = MemoryStore::open(IDENTITY, pool, copier, false, true).unwrap();
        let h = history(3 * PT, 1);
        let root = published(&h, 2 * PT, None, 0, 1);
        let other = published(&history(PT, 2), PT, None, 0, 2);
        let mut child = published(&h, 2 * PT + 1, Some(2 * PT), 0, 3);
        child.capture_role = crate::CaptureRole::Anchor;
        assert_eq!(store.store(&root).unwrap(), StoreOutcome::Queued);
        assert_eq!(store.pool().free_slots(), 0);
        assert_eq!(store.store(&other).unwrap(), StoreOutcome::Retry(StoreReason::Slabs));
        assert_eq!(store.stats().store_skipped, 1);
        assert_eq!(store.stats().outbound_in_flight, 1);
        assert_eq!(store.store(&child).unwrap(), StoreOutcome::Queued);
        assert_eq!(store.stats().outbound_in_flight, 2);
        let mut events = Vec::new();
        store.poll(&mut events).unwrap();
        assert!(matches!(events.as_slice(), [
            StoreEvent::Stored { checkpoint, result: Ok(_), .. },
            StoreEvent::Deferred { checkpoint: deferred, reason: StoreReason::Slabs },
        ] if *checkpoint == root.id && *deferred == child.id));
        assert_eq!(store.stats().outbound_in_flight, 0);
        store.close().unwrap();
    }

    #[test]
    fn progress_retires_only_below_the_clean_floor() {
        use crate::store::TierStore;

        let intake = crate::offload::intake_slots(&layout(), 1);
        // 100 warm retention slots plus `intake` non-borrowable streaming reserve.
        // Maintenance targets `intake + capture_headroom(100) = intake + 5`, NOT `2 * intake`.
        let (mut store, _) = announced_store(100 + intake, intake, false);
        let target = store.maintenance_target();
        assert_eq!(target, intake + 5);
        for salt in 1..=4 {
            let h = history(22 * PT, salt);
            let checkpoint = published(&h, 22 * PT, None, 0, salt);
            store_and_announce(&mut store, &[&checkpoint]);
        }
        // 92 / 100 warm slots used => 8 free warm slots >= capture_headroom (5): nothing retires.
        assert_eq!(store.pool().free_slots(), intake + 8);
        store.set_spill(true);
        assert_eq!(store.reserve(target), 0);
        store.poll(&mut Vec::new()).unwrap();
        assert!(store.take_retiring().is_empty());

        // One more 5-slot record drops free warm slots to 3 (< 5), retiring only one cold record.
        let extra_h = history(4 * PT, 99);
        let extra = published(&extra_h, 4 * PT, None, 0, 99);
        store_and_announce(&mut store, &[&extra]);
        let retiring = store.take_retiring();
        assert_eq!(retiring.len(), 1);
        assert_eq!(retiring[0].tail_pages, 22);
        let retired_key = retiring[0].key;
        store.retired(retired_key, PoolTier::Dram, Retirement::Moved, &retiring);
        // Retained cleanly in L1 DRAM: `clean_slots` satisfies maintenance without re-offering.
        assert!(store.index().contains(&retired_key));
        assert_eq!(store.reserve(target), 0);
        store.poll(&mut Vec::new()).unwrap();
        assert!(store.take_retiring().is_empty());
        // A 23-slot record evicts the clean L1 copy in place without another pool put.
        let h = history(22 * PT, 5);
        let next = published(&h, 22 * PT, None, 0, 5);
        assert_eq!(store.store(&next).unwrap(), StoreOutcome::Queued);
        assert!(!store.index().contains(&retired_key));
        assert!(store.take_retiring().is_empty());
        assert_clean_slots(&store.core);
        store.close().unwrap();
    }

    #[test]
    fn a_spilling_store_holds_the_coldest_announced_leaf_until_its_move_ends() {
        let mut core = store_core(4, 4, false);
        let (one, two, three) = (history(600, 1), history(600, 2), history(600, 3));
        let cold = published(&one, 128, None, 0, 1);
        let warm = published(&two, 128, None, 10, 2);
        for checkpoint in [&cold, &warm] {
            assert!(core.store(checkpoint).unwrap());
            finish(&mut core);
        }
        announce_all(&mut core);
        core.set_spill(true);
        let wanted = published(&three, 128, None, 20, 3);

        // The pool is full: the coldest leaf is held, and nothing is evicted.
        assert!(!core.store(&wanted).unwrap());
        assert_eq!(core.held.len(), 1);
        let retiring = std::mem::take(&mut core.retiring);
        assert_eq!(retiring.len(), 1);
        assert_eq!(
            (retiring[0].key, retiring[0].tier, retiring[0].tail_pages),
            (cold.key, PoolTier::Dram, 2)
        );
        assert!(core.index.contains(&cold.key));

        // A second attempt finds the held leaf covers it: nothing more is chosen.
        assert!(!core.store(&wanted).unwrap());
        assert!(core.retiring.is_empty());

        // A failed move releases the leaf, which is offered again.
        core.retired(&cold.key, Retirement::Failed, &[]);
        assert!(core.index.contains(&cold.key) && core.held.is_empty());
        assert!(!core.store(&wanted).unwrap());
        assert_eq!(core.retiring.len(), 1);
        core.retiring.clear();

        // Once moved, `cold` stays resident as a clean L1 copy until `wanted` evicts it.
        retire_path_moved(&mut core, &cold.key);
        assert!(core.index.contains(&cold.key));
        assert!(core.persisted_in_pool.contains_key(&cold.key));
        assert_eq!(core.clean_slots, core.layout.record_slots(2, true));
        assert!(core.index.contains(&warm.key));
        assert!(core.store(&wanted).unwrap());
        assert!(!core.index.contains(&cold.key));
        assert!(core.index.contains(&warm.key));
        assert!(core.retiring.is_empty());
        assert_clean_slots(&core);
    }

    #[test]
    fn unavailable_manager_uses_durable_dram_lru() {
        let mut core = store_core(4, 4, false);
        let (one, two, three) = (history(600, 1), history(600, 2), history(600, 3));
        let cold = published(&one, 128, None, 0, 1);
        let warm = published(&two, 128, None, 10, 2);
        for r in [&cold, &warm] {
            assert!(core.store(r).unwrap());
            finish(&mut core);
        }
        announce_all(&mut core);
        core.set_spill(true);
        assert!(core.retire_for(core.layout.record_slots(2, true)));
        for r in std::mem::take(&mut core.retiring) {
            core.retired(&r.key, Retirement::Failed, &[]);
        }
        core.set_spill(false);
        assert!(core.index.contains(&cold.key));
        assert!(core.store(&published(&three, 128, None, 20, 3)).unwrap());
        assert!(!core.index.contains(&cold.key));
        assert!(core.index.contains(&warm.key));
        assert_eq!(core.stats().dropped[0], 1);
        assert_eq!(core.stats().held[0], 1);
    }

    #[test]
    fn records_not_yet_announced_are_evicted_in_place_as_before() {
        let mut core = store_core(4, 4, false);
        let (one, two, three) = (history(600, 1), history(600, 2), history(600, 3));
        let cold = published(&one, 128, None, 0, 1);
        let warm = published(&two, 128, None, 10, 2);
        for checkpoint in [&cold, &warm] {
            assert!(core.store(checkpoint).unwrap());
            finish(&mut core);
        }
        core.set_spill(true);
        // Nothing was announced, so nothing can be handed on.
        assert!(core.store(&published(&three, 128, None, 20, 3)).unwrap());
        assert!(core.retiring.is_empty() && core.held.is_empty());
        assert!(!core.index.contains(&cold.key));
    }

    #[test]
    fn a_moved_record_stays_until_its_export_pin_is_released() {
        for pass_through in [false, true] {
            let mut core = store_core(4, 4, false);
            core.pass_through = pass_through;
            let (one, two, three) = (history(600, 1), history(600, 2), history(600, 3));
            let cold = published(&one, 128, None, 0, 1);
            let warm = published(&two, 128, None, 10, 2);
            let wanted = published(&three, 128, None, 20, 3);
            for checkpoint in [&cold, &warm] {
                assert!(core.store(checkpoint).unwrap());
                finish(&mut core);
            }
            announce_all(&mut core);
            core.set_spill(true);
            assert!(!core.store(&wanted).unwrap());
            assert!(core.held.contains_key(&cold.key));
            // An export reads the slots.
            core.pin_record(&cold.key).unwrap();
            retire_path_moved(&mut core, &cold.key);
            assert!(core.index.contains(&cold.key));
            assert_eq!(core.clean_slots, 0);
            core.unpin_record(&cold.key).unwrap();
            core.finish_retired();
            if pass_through {
                assert!(!core.index.contains(&cold.key));
            } else {
                assert!(core.index.contains(&cold.key));
                assert_eq!(core.clean_slots, core.layout.record_slots(2, true));
                // Once unpinned, pressure evicts the clean L1 copy cleanly.
                assert!(core.store(&wanted).unwrap());
                assert!(!core.index.contains(&cold.key));
            }
            assert_clean_slots(&core);
        }
    }
    #[test]
    fn expired_memory_records_release_their_slabs() {
        let geometry = [crate::testing::geometry(64, &[("kv", PAGE)], ROW)];
        let (copier, _) = crate::testing::SimulatedGpu::shared_mapped(&geometry).unwrap();
        let mut store = MemoryStore::new(IDENTITY, host_pool(4), copier).unwrap();
        assert_eq!(store.stats().intake_slots, store.pool().intake_slots());
        store.index_mut().max_age = std::time::Duration::from_secs(7200);
        let checkpoint = published(&history(64, 1), 64, None, 0, 1);
        store.store(&checkpoint).unwrap();
        assert_eq!(
            (store.stats().slots_used, store.stats().slots_total),
            (2, store.pool().slot_count())
        );
        store
            .index_mut()
            .node_mut(&checkpoint.key)
            .unwrap()
            .last_used = std::time::SystemTime::UNIX_EPOCH;
        store.poll(&mut Vec::new()).unwrap();
        assert_eq!(store.stats().expired, [1, 0]);
        assert_eq!(
            (store.stats().slots_used, store.stats().slots_total),
            (0, store.pool().slot_count())
        );
        assert_eq!(store.pool().free_slots(), store.pool().slot_count());
        store.close().unwrap();
    }
    #[test]
    fn identical_shares_pack_slots_and_restore_every_rank_while_pool_records_stay_per_rank() {
        use crate::testing::SimulatedGpu;
        for pooled in [false, true] {
            for mode in 0..3 {
                for same_row in [false, true] {
                    let geometry = vec![geometry(PT, &[("kv", PAGE)], 3 * PAGE); 4];
                    let layout = Layout::new(&geometry).unwrap();
                    let (copier, gpu) = SimulatedGpu::shared_mapped(&geometry).unwrap();
                    let pool = SlabPool::new(layout.page_record_bytes, 32, 0).unwrap();
                    let mut store = MemoryStore::new(IDENTITY, pool.clone(), copier).unwrap();
                    if pooled {
                        store
                            .announce_records(Announcer::new(Arc::new(tokio::sync::Notify::new())))
                            .unwrap();
                    }
                    let h = history(6 * PT + 3, 1);
                    let checkpoint = published(&h, 6 * PT + 3, None, 0, 1);
                    let flags: Vec<_> = (0..6)
                        .map(|page| mode == 0 || (mode == 2 && page % 3 != 1))
                        .collect();
                    let pages: Vec<Vec<u8>> = flags
                        .iter()
                        .enumerate()
                        .map(|(page, same)| {
                            let mut bytes = vec![0; layout.page_record_bytes as usize];
                            for (rank, part) in layout.ranks.iter().enumerate() {
                                let start = part.page_offset as usize;
                                bytes[start..start + PAGE as usize]
                                    .fill((page + if *same { 0 } else { rank } + 1) as u8);
                            }
                            bytes
                        })
                        .collect();
                    let mut row = vec![0; layout.row_record_bytes as usize];
                    for (rank, part) in layout.ranks.iter().enumerate() {
                        let start = part.row_offset as usize;
                        row[start..start + 3 * PAGE as usize].fill(if same_row {
                            9
                        } else {
                            rank as u8 + 9
                        });
                    }
                    for (page, bytes) in pages.iter().enumerate() {
                        gpu.pages.lock().unwrap().insert(page as u32, bytes.clone());
                    }
                    gpu.rows.lock().unwrap().insert(1, row.clone());
                    assert_eq!(store.store(&checkpoint).unwrap(), StoreOutcome::Queued);
                    let deadline = Instant::now() + Duration::from_secs(5);
                    poll_until(&mut store, deadline, |e| {
                        matches!(e, StoreEvent::Stored { result: Ok(_), .. })
                    });
                    let record = store.record(&checkpoint.key).unwrap();
                    let expected = !pooled && flags.iter().all(|same| *same);
                    assert_eq!(record.replication.pages, expected);
                    assert_eq!(record.replication.row, same_row && !pooled);
                    let page_slots = if expected { 2 } else { 6 };
                    let row_slots = if same_row && !pooled { 1 } else { 3 };
                    let packed = expected || (same_row && !pooled);
                    assert_eq!(store.stats().packed_records, [u64::from(packed), 0]);
                    assert_eq!(store.stats().per_rank_records, [u64::from(!packed), 0]);
                    assert_eq!(record.slots(), page_slots + row_slots);
                    assert_eq!(pool.free_slots(), 32 - record.slots());
                    if !pooled {
                        assert_eq!(store.core.clean_slots, record.slots());
                    }
                    if !pooled && packed {
                        assert!(
                            store
                                .announce_records(Announcer::new(Arc::new(
                                    tokio::sync::Notify::new()
                                )))
                                .is_err()
                        );
                    }
                    if pooled {
                        let mut events = Vec::new();
                        while store.announced_sums(&checkpoint.key).is_none() {
                            assert!(Instant::now() < deadline);
                            store.poll(&mut events).unwrap();
                            std::thread::yield_now();
                        }
                        let sums = store.announced_sums(&checkpoint.key).unwrap();
                        assert_eq!(
                            sums.pages,
                            pages
                                .iter()
                                .map(|p| crate::record::checksum(p))
                                .collect::<Vec<_>>()
                        );
                        assert_eq!(sums.row, Some(crate::record::checksum(&row)));
                    }
                    let hit = store.lookup(&h, 0, u64::MAX).unwrap();
                    store
                        .fetch(
                            hit,
                            InboundTicket {
                                key: checkpoint.key,
                                pages: (100..106).map(PageId).collect(),
                                slot: StateSlotId(7),
                            },
                        )
                        .unwrap();
                    poll_until(&mut store, deadline, |e| {
                        matches!(e, StoreEvent::Fetched { result: Ok(_), .. })
                    });
                    for (page, bytes) in pages.iter().enumerate() {
                        assert_eq!(&gpu.pages.lock().unwrap()[&(100 + page as u32)], bytes);
                    }
                    assert_eq!(gpu.rows.lock().unwrap()[&7], row);
                    store.remove_record(&checkpoint.key).unwrap();
                    assert_eq!(pool.free_slots(), 32);
                    store.close().unwrap();
                }
            }
        }
    }
    #[test]
    fn reused_slots_compare_live_units_without_padding() {
        let geometry = vec![geometry(PT, &[("k", 5003), ("v", 777)], 43001); 4];
        let layout = Layout::new(&geometry).unwrap();
        let (copier, gpu) = crate::testing::SimulatedGpu::shared_mapped(&geometry).unwrap();
        let pool =
            SlabPool::new(layout.page_record_bytes, layout.record_slots(6, true), 0).unwrap();
        let mut store = MemoryStore::new(IDENTITY, pool.clone(), copier).unwrap();
        let h = history(6 * PT + 3, 1);
        let checkpoint = published(&h, 6 * PT + 3, None, 0, 1);
        let mut previous = HashSet::new();
        for cycle in 0..3 {
            let record = store
                .allocate_record(checkpoint.key, checkpoint.bucket, 6, true)
                .unwrap()
                .unwrap();
            let slots: HashSet<_> = record
                .pages
                .iter()
                .chain(record.row.iter().flatten())
                .copied()
                .collect();
            if cycle > 0 {
                assert_eq!(slots, previous);
            }
            previous = slots;
            for address in record.page_addresses(&pool, &layout, 0) {
                for (r, rank) in layout.ranks.iter().enumerate() {
                    // SAFETY: This unpublished record owns the complete rank share.
                    unsafe {
                        std::slice::from_raw_parts_mut(
                            (address + rank.page_offset as usize) as *mut u8,
                            layout.page_share(r) as usize,
                        )
                    }
                    .fill(r as u8);
                    for (offset, bytes) in rank.plane_offsets.iter().zip(&rank.plane_bytes) {
                        // SAFETY: This unpublished record exclusively owns these unit ranges.
                        unsafe {
                            std::slice::from_raw_parts_mut(
                                (address + (rank.page_offset + offset) as usize) as *mut u8,
                                *bytes as usize,
                            )
                        }
                        .fill(7);
                    }
                }
            }
            let addresses = pool.addresses(record.row.as_ref().unwrap());
            for (address, offset, length) in crate::slab::row_pieces(&layout, &addresses) {
                let rank = layout.ranks.partition_point(|r| r.row_offset <= offset) - 1;
                let local = (offset - layout.ranks[rank].row_offset) as usize;
                // SAFETY: This unpublished record owns the complete row piece.
                unsafe { std::slice::from_raw_parts_mut(address as *mut u8, length) }
                    .fill(rank as u8);
                let length = length.min((43001usize).saturating_sub(local));
                // SAFETY: Row pieces are disjoint and retained until completion.
                for (i, byte) in
                    unsafe { std::slice::from_raw_parts_mut(address as *mut u8, length) }
                        .iter_mut()
                        .enumerate()
                {
                    *byte = ((local + i) / 4096 * 37 + (local + i) * 11) as u8;
                }
            }
            store.complete_record(&checkpoint.key, true).unwrap();
            let packed = store.record(&checkpoint.key).unwrap();
            assert!(packed.replication.pages && packed.replication.row);
            assert_eq!(packed.slots(), 3); // Two page slots and one row slot.
            assert_eq!(store.stats().packed_records[0], cycle + 1);
            assert_eq!(store.stats().per_rank_records, [0, 0]);
            let hit = store.lookup(&h, 0, u64::MAX).unwrap();
            store
                .fetch(
                    hit,
                    InboundTicket {
                        key: checkpoint.key,
                        pages: (100..106).map(PageId).collect(),
                        slot: StateSlotId(9),
                    },
                )
                .unwrap();
            let mut events = Vec::new();
            store.poll(&mut events).unwrap();
            assert!(matches!(
                &events[..],
                [StoreEvent::Fetched { result: Ok(_), .. }]
            ));
            for rank in &layout.ranks {
                for (offset, bytes) in rank.plane_offsets.iter().zip(&rank.plane_bytes) {
                    let start = (rank.page_offset + offset) as usize;
                    assert_eq!(
                        &gpu.pages.lock().unwrap()[&100][start..start + *bytes as usize],
                        vec![7; *bytes as usize]
                    );
                }
                let rows = gpu.rows.lock().unwrap();
                let start = rank.row_offset as usize;
                for (i, byte) in rows[&9][start..start + 43001].iter().enumerate() {
                    assert_eq!(*byte, (i / 4096 * 37 + i * 11) as u8);
                }
            }
            store.remove_record(&checkpoint.key).unwrap();
            assert_eq!(pool.free_slots(), pool.slot_count());
        }
        store.close().unwrap();
    }
    #[test]
    fn restore_chain_keeps_record_replication_decisions_independent() {
        let geometry = vec![geometry(PT, &[("kv", PAGE)], PAGE); 2];
        let layout = Layout::new(&geometry).unwrap();
        let (copier, gpu) = crate::testing::SimulatedGpu::shared_mapped(&geometry).unwrap();
        let pool = SlabPool::new(layout.page_record_bytes, 8, 0).unwrap();
        let mut store = MemoryStore::new(IDENTITY, pool, copier).unwrap();
        let h = history(2 * PT + 3, 1);
        let a = published(&h, PT + 3, None, 0, 1);
        let b = published(&h, 2 * PT + 3, Some(PT + 3), 0, 2);
        let first = vec![7; layout.page_record_bytes as usize];
        let mut second = first.clone();
        second[PAGE as usize..].fill(8);
        gpu.pages.lock().unwrap().insert(0, first.clone());
        gpu.pages.lock().unwrap().insert(1, second.clone());
        let row = vec![9; layout.row_record_bytes as usize];
        gpu.rows.lock().unwrap().insert(1, row.clone());
        gpu.rows.lock().unwrap().insert(2, row.clone());
        for c in [&a, &b] {
            assert_eq!(store.store(c).unwrap(), StoreOutcome::Queued);
            let mut events = Vec::new();
            store.poll(&mut events).unwrap();
            assert!(matches!(
                &events[..],
                [StoreEvent::Stored { result: Ok(_), .. }]
            ));
        }
        assert!(store.record(&a.key).unwrap().replication.pages);
        assert!(!store.record(&b.key).unwrap().replication.pages);
        let hit = store.lookup(&h, 0, u64::MAX).unwrap();
        store
            .fetch(
                hit,
                InboundTicket {
                    key: b.key,
                    pages: vec![PageId(100), PageId(101)],
                    slot: StateSlotId(9),
                },
            )
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        poll_until(&mut store, deadline, |e| {
            matches!(e, StoreEvent::Fetched { result: Ok(_), .. })
        });
        assert_eq!(gpu.pages.lock().unwrap()[&100], first);
        assert_eq!(gpu.pages.lock().unwrap()[&101], second);
        assert_eq!(gpu.rows.lock().unwrap()[&9], row);
        store.close().unwrap();
    }

    #[cfg(feature = "codec")]
    #[test]
    fn packed_memory_capture_releases_trailing_slabs_and_restores_exact_bytes() {
        use crate::shared::codec::Plan;

        let geometry = vec![geometry(PT, &[("kv", PAGE)], PAGE)];
        let layout = Layout::new(&geometry).unwrap();
        let gpu = crate::testing::GpuMemory::default();
        let plan = Arc::new(Plan::new(PAGE as usize, &[]).unwrap());
        let copier = crate::testing::CodecCopier::new(
            layout.clone(),
            [7; 32],
            plan.clone(),
            plan,
            gpu.clone(),
        )
        .shared();
        let pool = SlabPool::new(layout.page_record_bytes, 16, 0).unwrap();
        let mut store = MemoryStore::new(IDENTITY, pool.clone(), copier).unwrap();
        let h = history(6 * PT + 3, 1);
        let checkpoint = published(&h, 6 * PT + 3, None, 0, 1);
        let expected_pages: Vec<Vec<u8>> = (0..6u32)
            .map(|p| {
                (0..PAGE as usize)
                    .map(|j| ((j / 16 + p as usize) % 4) as u8)
                    .collect()
            })
            .collect();
        for (p, data) in expected_pages.iter().enumerate() {
            gpu.pages.lock().unwrap().insert(p as u32, data.clone());
        }
        let expected_row: Vec<u8> = (0..PAGE as usize).map(|j| ((j / 32) % 3) as u8).collect();
        gpu.rows.lock().unwrap().insert(1, expected_row.clone());

        assert_eq!(store.store(&checkpoint).unwrap(), StoreOutcome::Queued);
        let deadline = Instant::now() + Duration::from_secs(5);
        poll_until(&mut store, deadline, |e| {
            matches!(e, StoreEvent::Stored { result: Ok(_), .. })
        });
        let record = store.record(&checkpoint.key).unwrap();
        assert!(record.packed.is_some());
        // 6 compressible pages + 1 compressible row compact well below 7 raw slabs.
        assert!(
            record.slots() < 7,
            "expected trailing slabs to be released, got {} slots",
            record.slots()
        );
        assert_eq!(store.stats().slots_used, record.slots());

        let hit = store.lookup(&h, 0, u64::MAX).unwrap();
        store
            .fetch(
                hit,
                InboundTicket {
                    key: checkpoint.key,
                    pages: (100..106).map(PageId).collect(),
                    slot: StateSlotId(9),
                },
            )
            .unwrap();
        poll_until(&mut store, deadline, |e| {
            matches!(e, StoreEvent::Fetched { result: Ok(_), .. })
        });
        for (p, expected) in expected_pages.iter().enumerate() {
            assert_eq!(&gpu.pages.lock().unwrap()[&(100 + p as u32)], expected);
        }
        assert_eq!(gpu.rows.lock().unwrap()[&9], expected_row);

        store.remove_record(&checkpoint.key).unwrap();
        assert_eq!(pool.free_slots(), pool.slot_count());
        store.close().unwrap();
    }

    #[cfg(feature = "codec")]
    #[test]
    fn packed_memory_cascades_without_announcing_raw_host_export() {
        use crate::pool::HostWindow;
        use crate::shared::codec::Plan;
        use crate::store::TierStore;
        use crate::testing::{CodecCopier, GpuMemory};

        let geometry = vec![geometry(PT, &[("kv", PAGE)], PAGE)];
        let layout = Layout::new(&geometry).unwrap();
        let gpu = GpuMemory::default();
        let plan = Arc::new(Plan::new(PAGE as usize, &[]).unwrap());
        let copier = CodecCopier::new(layout.clone(), [7; 32], plan.clone(), plan, gpu.clone()).shared();
        let pool = SlabPool::new(layout.page_record_bytes, 6, 0).unwrap();
        let mut store = MemoryStore::new(IDENTITY, pool, copier).unwrap();

        let announcer = Announcer::new(Arc::new(tokio::sync::Notify::new()));
        store.announce_to(announcer);
        store.set_spill(true);

        let h1 = history(2 * PT + 3, 1);
        let c1 = published(&h1, 2 * PT + 3, None, 0, 1);
        for p in 0..2u32 {
            gpu.pages
                .lock()
                .unwrap()
                .insert(p, vec![(p + 1) as u8; PAGE as usize]);
        }
        gpu.rows
            .lock()
            .unwrap()
            .insert(1, vec![9u8; PAGE as usize]);

        assert_eq!(store.store(&c1).unwrap(), StoreOutcome::Queued);
        let deadline = Instant::now() + Duration::from_secs(5);
        poll_until(&mut store, deadline, |e| {
            matches!(e, StoreEvent::Stored { result: Ok(_), .. })
        });
        assert_clean_slots(&store.core);
        assert!(store.core.announced.contains(&c1.key));
        // Packed DRAM records are announced with packed metadata and required profiles so
        // codec-compatible peers can claim them directly while raw-only peers skip them.
        assert!(store.announce.as_ref().unwrap().view.contains(&c1.key));

        // Pinning for Cascade succeeds with a packed offer, and raw `read` refuses cleanly.
        let mut pin = store
            .pin_export(PoolTier::Dram, c1.key, 0, true)
            .expect("cascade must be able to pin packed DRAM record");
        assert!(pin.packed_offer().is_some());
        let mut raw_buf = vec![0u8; PAGE as usize];
        assert!(
            pin.read(
                &HostWindow {
                    record: 0,
                    first_page: 0,
                    page_count: 1,
                    row: false,
                },
                &mut raw_buf,
            )
            .is_err()
        );
        drop(pin);

        let mut events = Vec::new();
        store.poll(&mut events).unwrap();
        assert_clean_slots(&store.core);

        // Pressure on DRAM must retire the packed record via Cascade (not drop it in place).
        assert!(store.core.retire_for(1));
        let retiring = store.take_retiring();
        assert_eq!(retiring.len(), 1);
        assert_eq!(retiring[0].key, c1.key);
        store.retired(c1.key, PoolTier::Dram, Retirement::Moved, &retiring);
        store.poll(&mut events).unwrap();
        assert_clean_slots(&store.core);
        store.close().unwrap();
    }

    #[cfg(feature = "codec")]
    #[test]
    fn async_host_codec_encodes_off_transfer_thread_and_cascades_packed() {
        use crate::shared::codec::Plan;
        use crate::store::TierStore;
        use crate::testing::{CodecCopier, GpuMemory};

        let geometry = vec![geometry(PT, &[("kv", PAGE)], PAGE)];
        let layout = Layout::new(&geometry).unwrap();
        let gpu = GpuMemory::default();
        let plan = Arc::new(Plan::new(PAGE as usize, &[]).unwrap());
        let copier = CodecCopier::new(layout.clone(), [9; 32], plan.clone(), plan, gpu.clone())
            .with_async_host_codec(true)
            .shared();
        let pool = SlabPool::new(layout.page_record_bytes, 16, 0).unwrap();
        let mut store = MemoryStore::new(IDENTITY, pool, copier).unwrap();

        let announcer = Announcer::new(Arc::new(tokio::sync::Notify::new()));
        store.announce_to(announcer);
        store.set_spill(true);

        let h = history(6 * PT + 3, 1);
        let c = published(&h, 6 * PT + 3, None, 0, 1);
        let expected_pages: Vec<Vec<u8>> = (0..6u32)
            .map(|p| {
                (0..PAGE as usize)
                    .map(|j| ((j / 16 + p as usize) % 4) as u8)
                    .collect()
            })
            .collect();
        for (p, data) in expected_pages.iter().enumerate() {
            gpu.pages.lock().unwrap().insert(p as u32, data.clone());
        }
        let expected_row: Vec<u8> = (0..PAGE as usize).map(|j| ((j / 32) % 3) as u8).collect();
        gpu.rows.lock().unwrap().insert(1, expected_row.clone());

        assert_eq!(store.store(&c).unwrap(), StoreOutcome::Queued);
        let deadline = Instant::now() + Duration::from_secs(5);
        poll_until(&mut store, deadline, |e| {
            matches!(e, StoreEvent::Stored { result: Ok(_), .. })
        });
        assert_eq!(store.stats().stored, 1);
        assert_eq!(store.stats().per_rank_records[0], 1);
        let rec = store.record(&c.key).unwrap();
        assert!(rec.packed.is_some());
        assert!(rec.slots() < 7, "expected compacted slabs, got {}", rec.slots());
        assert_clean_slots(&store.core);
        assert!(store.core.announced.contains(&c.key));
        assert!(store.announce.as_ref().unwrap().view.contains(&c.key));

        // Packed DRAM record restores bit-identically and cascades cleanly.
        let hit = store.lookup(&h, 0, u64::MAX).unwrap();
        store
            .fetch(
                hit,
                InboundTicket {
                    key: c.key,
                    pages: (100..106).map(PageId).collect(),
                    slot: StateSlotId(9),
                },
            )
            .unwrap();
        poll_until(&mut store, deadline, |e| {
            matches!(e, StoreEvent::Fetched { result: Ok(_), .. })
        });
        for (p, expected) in expected_pages.iter().enumerate() {
            assert_eq!(&gpu.pages.lock().unwrap()[&(100 + p as u32)], expected);
        }
        assert_eq!(gpu.rows.lock().unwrap()[&9], expected_row);

        assert!(store.core.retire_for(1));
        let retiring = store.take_retiring();
        assert_eq!(retiring.len(), 1);
        assert_eq!(retiring[0].key, c.key);
        let pin = store.pin_export(PoolTier::Dram, c.key, 0, true).unwrap();
        assert!(pin.packed_offer().is_some());
        drop(pin);
        store.retired(c.key, PoolTier::Dram, Retirement::Moved, &retiring);
        store.poll(&mut Vec::new()).unwrap();
        assert_clean_slots(&store.core);
        store.close().unwrap();
    }

    #[cfg(feature = "codec")]
    #[test]
    fn async_host_codec_failure_reports_stored_error_without_publishing() {
        use crate::shared::codec::Plan;
        use crate::testing::{CodecCopier, GpuMemory};

        let geometry = vec![geometry(PT, &[("kv", PAGE)], PAGE)];
        let layout = Layout::new(&geometry).unwrap();
        // Deliberately mismatched original_bytes so encode_capture returns Err.
        let bad_plan = Arc::new(Plan::new((PAGE / 2) as usize, &[]).unwrap());
        let copier = CodecCopier::new(
            layout.clone(),
            [9; 32],
            bad_plan.clone(),
            bad_plan,
            GpuMemory::default(),
        )
        .with_async_host_codec(true)
        .with_raw_out_noop(true)
        .shared();
        let pool = SlabPool::new(layout.page_record_bytes, 8, 0).unwrap();
        let mut store = MemoryStore::new(IDENTITY, pool, copier).unwrap();

        let h = history(2 * PT + 3, 1);
        let c = published(&h, 2 * PT + 3, None, 0, 1);
        assert_eq!(store.store(&c).unwrap(), StoreOutcome::Queued);
        let deadline = Instant::now() + Duration::from_secs(5);
        poll_until(&mut store, deadline, |e| {
            matches!(
                e,
                StoreEvent::Stored {
                    checkpoint,
                    key,
                    result: Err(_),
                } if *checkpoint == c.id && *key == c.key
            )
        });
        assert!(store.record(&c.key).is_none());
        assert_eq!(store.stats().stored, 0);
        assert_eq!(store.stats().store_failed, 1);
        assert_clean_slots(&store.core);
        store.close().unwrap();
    }

    #[cfg(feature = "codec")]
    #[test]
    fn async_host_codec_multi_wave_endpoint_with_incompressible_row_releases_idle_scratch() {
        use crate::shared::codec::Plan;
        use crate::testing::{CodecCopier, GpuMemory};

        const PAGES: usize = 40; // Exceeds max 32-page wave so compression spans 2 waves.
        let geometry = vec![geometry(PT, &[("kv", PAGE)], PAGE)];
        let layout = Layout::new(&geometry).unwrap();
        let gpu = GpuMemory::default();
        let plan = Arc::new(Plan::new(PAGE as usize, &[]).unwrap());
        let copier = CodecCopier::new(layout.clone(), [9; 32], plan.clone(), plan, gpu.clone())
            .with_async_host_codec(true)
            .shared();
        let pool = SlabPool::new(layout.page_record_bytes, PAGES + 8, 0).unwrap();
        let mut store = MemoryStore::new(IDENTITY, pool, copier).unwrap();

        let h = history(PAGES as u64 * PT + 3, 1);
        let c = published(&h, PAGES as u64 * PT + 3, None, 0, 1);
        let mut rng = 0x1234_5678_9abc_def0u64;
        let mut next_byte = || -> u8 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng as u8
        };
        let expected_pages: Vec<Vec<u8>> = (0..PAGES)
            .map(|p| {
                if p % 5 == 0 {
                    // Incompressible literal page interleaved with compressible pages.
                    (0..PAGE as usize).map(|_| next_byte()).collect()
                } else {
                    (0..PAGE as usize)
                        .map(|j| ((j / 16 + p) % 4) as u8)
                        .collect()
                }
            })
            .collect();
        for (p, data) in expected_pages.iter().enumerate() {
            gpu.pages.lock().unwrap().insert(p as u32, data.clone());
        }
        // Incompressible pseudo-random row exercises literal row fallback after page waves.
        let expected_row: Vec<u8> = (0..PAGE as usize).map(|_| next_byte()).collect();
        gpu.rows.lock().unwrap().insert(1, expected_row.clone());

        assert_eq!(store.store(&c).unwrap(), StoreOutcome::Queued);
        let deadline = Instant::now() + Duration::from_secs(10);
        poll_until(&mut store, deadline, |e| {
            matches!(e, StoreEvent::Stored { result: Ok(_), .. })
        });
        // Once the queue drains, idle scratch holds 0 bytes.
        let scratch = store
            .compressor
            .as_ref()
            .unwrap()
            .scratch
            .as_ref()
            .unwrap();
        assert_eq!(scratch.page_out.capacity(), 0);
        assert_clean_slots(&store.core);

        let hit = store.lookup(&h, 0, u64::MAX).unwrap();
        store
            .fetch(
                hit,
                InboundTicket {
                    key: c.key,
                    pages: (200..200 + PAGES as u32).map(PageId).collect(),
                    slot: StateSlotId(12),
                },
            )
            .unwrap();
        poll_until(&mut store, deadline, |e| {
            matches!(e, StoreEvent::Fetched { result: Ok(_), .. })
        });
        for (p, expected) in expected_pages.iter().enumerate() {
            assert_eq!(&gpu.pages.lock().unwrap()[&(200 + p as u32)], expected);
        }
        assert_eq!(gpu.rows.lock().unwrap()[&12], expected_row);
        store.close().unwrap();
    }

    #[cfg(feature = "codec")]
    #[test]
    fn async_cpu_codec_refill_wakes_deferred_child() {
        use crate::shared::codec::Plan;
        use crate::testing::{CodecCopier, GpuMemory};

        let geometry = vec![geometry(PT, &[("kv", PAGE)], PAGE)];
        let layout = Layout::new(&geometry).unwrap();
        let gpu = GpuMemory::default();
        let plan = Arc::new(Plan::new(PAGE as usize, &[]).unwrap());
        let copier = CodecCopier::new(layout.clone(), [12; 32], plan.clone(), plan, gpu.clone())
            .with_async_host_codec(true)
            .shared();
        let pool = SlabPool::new(layout.page_record_bytes, 32, 0).unwrap();
        let mut store = MemoryStore::new(IDENTITY, pool, copier).unwrap();

        let h = history(4 * PT + 2, 1);
        for p in 0..4u32 {
            let data: Vec<u8> = (0..PAGE as usize)
                .map(|j| ((j / 16 + p as usize) % 4) as u8)
                .collect();
            gpu.pages.lock().unwrap().insert(p, data);
        }
        let row_bytes: Vec<u8> = (0..PAGE as usize).map(|j| ((j / 32) % 3) as u8).collect();
        gpu.rows.lock().unwrap().insert(1, row_bytes.clone());
        gpu.rows.lock().unwrap().insert(2, row_bytes);

        // Store packed parent c1 and drop its row so a recapture triggers row refill.
        let mut parent = published(&h, 2 * PT + 1, None, 0, 1);
        let deadline = Instant::now() + Duration::from_secs(5);
        assert_eq!(store.store(&parent).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, deadline, |e| {
            matches!(e, StoreEvent::Stored { key, result: Ok(_), .. } if *key == parent.key)
        });
        assert!(store.record(&parent.key).unwrap().packed.is_some());
        store.core.drop_row(&parent.key);
        assert!(!store.core.index[&parent.key].row);

        // Start async CPU-codec row refill on parent, then queue child while parent is unready.
        parent.capture_role = crate::CaptureRole::Message;
        store.core.index[&parent.key].location.capture_role = parent.capture_role;
        assert_eq!(store.store(&parent).unwrap(), StoreOutcome::Queued);
        assert!(!store.core.index[&parent.key].ready);

        let child = published(&h, 4 * PT + 2, Some(2 * PT + 1), 0, 2);
        assert_eq!(store.store(&child).unwrap(), StoreOutcome::Queued);
        assert_eq!(
            store.core.deferred.len(),
            1,
            "child must defer while parent's row refill is in progress"
        );

        let mut events = Vec::new();
        let mut parent_done = false;
        let mut child_done = false;
        while !(parent_done && child_done) {
            assert!(
                Instant::now() < deadline,
                "deferred child must wake after async CPU-codec row refill (deferred={})",
                store.core.deferred.len()
            );
            store.poll(&mut events).unwrap();
            for event in events.drain(..) {
                if let StoreEvent::Stored { key, result, .. } = event {
                    result.unwrap();
                    if key == parent.key {
                        parent_done = true;
                    } else if key == child.key {
                        child_done = true;
                    }
                }
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(store.core.deferred.is_empty());
        assert!(store.core.index[&parent.key].row);
        assert!(store.record(&child.key).is_some());
        assert_clean_slots(&store.core);
        store.close().unwrap();
    }

    #[test]
    fn zero_intake_spill_uses_bounded_headroom_and_retains_warm_dram() {
        use crate::store::TierStore;

        let layout = layout();
        let record_slots = layout.record_slots(1, true);
        let total_slots = 100 * record_slots;
        let (mut store, _) = announced_store(total_slots, 0, false);

        // Fill 80% of warm DRAM: above bounded headroom (5% of total_slots), so poll
        // retains every warm record without retiring anything.
        for salt in 1..=80u32 {
            let h = history(PT, salt);
            let root = published(&h, PT, None, 0, salt);
            store_and_announce(&mut store, &[&root]);
        }
        store.set_spill(true);
        store.poll(&mut Vec::new()).unwrap();
        assert!(
            store.take_retiring().is_empty(),
            "zero-intake spill must retain warm DRAM while free slots exceed bounded headroom"
        );
        assert_eq!(store.index().len(), 80);

        // Fill up to 98% of warm DRAM (free slots drop below bounded headroom): poll
        // proactively retires only enough cold leaves to restore headroom.
        store.set_spill(false);
        for salt in 81..=98u32 {
            let h = history(PT, salt);
            let root = published(&h, PT, None, 0, salt);
            store_and_announce(&mut store, &[&root]);
        }
        store.set_spill(true);
        store.poll(&mut Vec::new()).unwrap();
        let offers = store.take_retiring();
        let target_headroom = crate::store::headroom(
            total_slots as u64,
            layout.row_slots().max(1) as u64,
        ) as usize;
        let expected_offers = target_headroom
            .saturating_sub(2 * record_slots)
            .div_ceil(record_slots);
        assert_eq!(offers.len(), expected_offers);
        assert!(offers.len() > 0 && offers.len() <= 10);
        for offer in &offers {
            store.retired(
                offer.key,
                PoolTier::Dram,
                Retirement::Moved,
                std::slice::from_ref(offer),
            );
        }
        assert_eq!(store.index().len(), 98);
        store.poll(&mut Vec::new()).unwrap();
        assert!(
            store.take_retiring().is_empty(),
            "persisted clean L1 records must not be re-offered in a loop"
        );
        assert_clean_slots(&store.core);
        store.close().unwrap();
    }

    #[test]
    fn retained_clean_l1_copy_serves_local_lookup_fetch_and_child_ancestor_without_full_root_copy()
    {
        use crate::store::TierStore;

        let (mut store, gpu) = announced_store(16, 0, false);

        let h = history(4 * PT, 1);
        for page in 0..4u32 {
            gpu.pages
                .lock()
                .unwrap()
                .insert(page, vec![(page + 11) as u8; PAGE as usize]);
        }
        gpu.rows.lock().unwrap().insert(1, vec![0x41; ROW as usize]);
        gpu.rows.lock().unwrap().insert(2, vec![0x42; ROW as usize]);

        let root = published(&h, 2 * PT, None, 0, 1);
        store_and_announce(&mut store, &[&root]);
        let deadline = Instant::now() + Duration::from_secs(5);
        store.set_spill(true);
        assert!(store.core.retire_for(1));
        let offers = store.take_retiring();
        assert_eq!(offers.len(), 1);
        assert_eq!(offers[0].key, root.key);
        store.retired(root.key, PoolTier::Dram, Retirement::Moved, &offers);

        // `root` stays resident in L1 as a clean copy and is not re-offered on poll.
        assert!(store.index().contains(&root.key));
        assert!(store.core.persisted_in_pool.contains_key(&root.key));
        assert_eq!(store.core.clean_slots, store.layout().record_slots(2, true));
        store.poll(&mut Vec::new()).unwrap();
        assert!(store.take_retiring().is_empty());

        // Subsequent lookup and fetch hit local DRAM directly with exact bytes.
        let hit = store.lookup(&h, 0, u64::MAX).expect("retained L1 hit");
        assert_eq!((hit.key, hit.tier, hit.pages), (root.key, Tier::Dram, 2));
        store
            .fetch(
                hit,
                InboundTicket {
                    key: root.key,
                    pages: vec![PageId(50), PageId(51)],
                    slot: StateSlotId(9),
                },
            )
            .unwrap();
        poll_until(&mut store, deadline, |e| {
            matches!(e, StoreEvent::Fetched { key, result: Ok(_) } if *key == root.key)
        });
        assert_eq!(gpu.pages.lock().unwrap()[&50], vec![11u8; PAGE as usize]);
        assert_eq!(gpu.pages.lock().unwrap()[&51], vec![12u8; PAGE as usize]);
        assert_eq!(gpu.rows.lock().unwrap()[&9], vec![0x41u8; ROW as usize]);

        // Publishing a child links under retained `root` and copies only its 2-page tail.
        let child = published(&h, 4 * PT, Some(2 * PT), 0, 2);
        assert_eq!(store.store(&child).unwrap(), StoreOutcome::Queued);
        poll_until(&mut store, deadline, |e| {
            matches!(e, StoreEvent::Stored { key, result: Ok(_) , .. } if *key == child.key)
        });
        assert_eq!(store.index()[&child.key].parent, Some(root.key));
        assert_eq!(store.index()[&child.key].tail_pages, 2);
        assert_eq!(
            store.stats().root_records[0][crate::RootReason::NoHeldAncestor as usize],
            0
        );
        assert_clean_slots(&store.core);
        store.close().unwrap();
    }

    #[test]
    fn clean_slots_and_handover_invalidation_across_pin_promote_fork_thin_and_blocked_ancestor() {
        let mut core = store_core(16, 8, false);
        let h = history(4 * PT, 1);
        let root = published(&h, PT, None, 0, 1);
        let parent = published(&h, 2 * PT, Some(PT), 0, 2);
        let covered_child = published(&h, 2 * PT + 1, Some(2 * PT), 0, 3);
        for cp in [&root, &parent, &covered_child] {
            assert!(core.store(cp).unwrap());
            finish(&mut core);
        }
        // `covered_child` is a same-page Endpoint covered by `parent`, so it stored no row.
        assert!(!core.index[&covered_child.key].row);
        announce_all(&mut core);
        core.set_spill(true);

        // Hand off the full chain `root -> parent -> covered_child`.
        assert!(core.retire_for(1));
        assert_eq!(core.retiring.pop().unwrap().key, covered_child.key);
        retire_path_moved(&mut core, &covered_child.key);
        assert_eq!(core.persisted_in_pool.len(), 3);
        assert_clean_slots(&core);
        let total_clean = core.clean_slots;
        assert_eq!(
            total_clean,
            core.index[&root.key].location.slots()
                + core.index[&parent.key].location.slots()
                + core.index[&covered_child.key].location.slots()
        );
        assert_eq!(core.index[&covered_child.key].location.slots(), 0);
        assert_eq!(
            core.reclaimable_clean_slots(),
            total_clean,
            "evictable zero-slot covered child must not block reclaiming its ancestors"
        );
        // A pinned zero-slot leaf still blocks its ancestors until unpinned.
        core.pin_record(&covered_child.key).unwrap();
        assert_eq!(core.reclaimable_clean_slots(), 0);
        core.unpin_record(&covered_child.key).unwrap();
        assert_eq!(core.reclaimable_clean_slots(), total_clean);

        // 1. Pinning/unpinning updates `clean_slots` accurately.
        core.pin_record(&parent.key).unwrap();
        assert_eq!(
            core.clean_slots,
            total_clean - core.index[&parent.key].location.slots()
        );
        assert_clean_slots(&core);
        core.unpin_record(&parent.key).unwrap();
        assert_eq!(core.clean_slots, total_clean);
        assert_clean_slots(&core);

        // 2. Role promotion (`Endpoint -> Message`) invalidates handover and drops `clean_slots`.
        core.promote_role(&parent.key, crate::CaptureRole::Message);
        assert!(!core.persisted_in_pool.contains_key(&parent.key));
        assert_eq!(
            core.clean_slots,
            total_clean - core.index[&parent.key].location.slots()
        );
        assert_clean_slots(&core);

        // Re-handover with `Message` restores clean status.
        assert!(core.retire_for(1));
        assert_eq!(core.retiring.pop().unwrap().key, covered_child.key);
        retire_path_moved(&mut core, &covered_child.key);
        assert!(core.persisted_in_pool.contains_key(&parent.key));
        assert_eq!(core.clean_slots, total_clean);
        assert_clean_slots(&core);

        // 3. Forking a non-fork persisted parent (`children` 1 -> 2) invalidates parent's handover.
        let branch = published(&h, 3 * PT, Some(2 * PT), 0, 4);
        assert!(core.store(&branch).unwrap());
        finish(&mut core);
        assert!(!core.persisted_in_pool.contains_key(&parent.key));
        assert_clean_slots(&core);

        // 4. Clean ancestor blocked behind an unpersisted leaf is excluded from reclaimable slots.
        announce_all(&mut core);
        assert!(core.persisted_in_pool.contains_key(&root.key));
        assert!(!core.persisted_in_pool.contains_key(&branch.key));
        assert!(
            core.reclaimable_clean_slots() < core.clean_slots,
            "root blocked behind unpersisted branch must not count as immediately reclaimable"
        );

        // 5. Same-page covered child with a local row loses clean status if its parent's row drops.
        let h2 = history(3 * PT, 2);
        let p2_root = published(&h2, PT, None, 10, 10);
        let p2 = published(&h2, 2 * PT, Some(PT), 10, 11);
        let mut c2 = published(&h2, 2 * PT + 1, Some(2 * PT), 10, 12);
        // Insert c2 with a row locally while covered by p2 (e.g. from earlier capture).
        assert!(core.store(&p2_root).unwrap());
        finish(&mut core);
        assert!(core.store(&p2).unwrap());
        finish(&mut core);
        assert!(
            core.allocate(c2.key, Some(p2.key), c2.bucket, 0, true, true)
                .unwrap()
                .is_some()
        );
        core.complete_record(&c2.key, true).unwrap();
        assert!(core.index[&c2.key].row && !core.offers_row(&core.index[&c2.key]));
        announce_all(&mut core);
        assert!(core.retire_for(100));
        for offered in std::mem::take(&mut core.retiring) {
            if offered.key == c2.key {
                retire_path_moved(&mut core, &c2.key);
            } else {
                core.retired(&offered.key, Retirement::Failed, &[]);
            }
        }
        assert!(core.persisted_in_pool.contains_key(&c2.key));
        assert!(!core.persisted_in_pool[&c2.key].row);
        assert!(core.drop_row(&p2.key));
        assert!(
            !core.persisted_in_pool.contains_key(&c2.key),
            "dropping same-page parent row must invalidate covered child's row-less handover"
        );
        assert_clean_slots(&core);
        c2.capture_role = crate::CaptureRole::Anchor;
        core.promote_role(&c2.key, c2.capture_role);
        assert_clean_slots(&core);
    }

    #[test]
    fn shutdown_drain_skips_persisted_clean_l1_and_flushes_dirty_and_promoted_ancestors() {
        use crate::store::TierStore;

        let (mut store, _) = announced_store(32, 0, false);

        let h = history(2 * PT, 1);
        let parent = published(&h, PT, None, 0, 1);
        let child = published(&h, 2 * PT, Some(PT), 0, 2);
        store_and_announce(&mut store, &[&parent, &child]);
        store.set_spill(true);
        assert_eq!(store.pending_pool_drain(), 2);

        // Hand off `parent -> child`: both stay resident in L1 and drain count drops to 0.
        assert!(store.core.retire_for(1));
        let offers = store.take_retiring();
        assert_eq!(offers.len(), 1);
        assert_eq!(offers[0].key, child.key);
        let path = offered_path(&store.core, child.key);
        store.retired(child.key, PoolTier::Dram, Retirement::Moved, &path);
        assert_eq!(store.index().len(), 2);
        assert_eq!(store.pending_pool_drain(), 0);
        assert_eq!(store.begin_pool_drain(), Some((0, 0)));
        store.poll(&mut Vec::new()).unwrap();
        assert!(store.take_retiring().is_empty());

        // Promote `parent` to Anchor while `child` remains clean: drain must flush `parent`
        // via its clean leaf `child` and finish once re-acknowledged.
        let mut promoted = parent.clone();
        promoted.capture_role = crate::CaptureRole::Anchor;
        assert_eq!(store.store(&promoted).unwrap(), StoreOutcome::Present);
        assert_eq!(store.pending_pool_drain(), 1);
        store.poll(&mut Vec::new()).unwrap();
        let drain_offers = store.take_retiring();
        assert_eq!(drain_offers.len(), 1);
        assert_eq!(drain_offers[0].key, child.key);
        let updated_path = offered_path(&store.core, child.key);
        assert_eq!(updated_path[0].capture_role, crate::CaptureRole::Anchor);
        store.retired(child.key, PoolTier::Dram, Retirement::Moved, &updated_path);
        assert_eq!(store.pending_pool_drain(), 0);
        assert_eq!(store.index().len(), 2);
        assert_clean_slots(&store.core);
        store.close().unwrap();
    }

    #[test]
    fn local_child_eviction_invalidates_descendant_row_handover_and_reoffers_tip_on_shutdown() {
        use crate::store::TierStore;

        let layout = layout();
        let record_slots = layout.record_slots(1, true);
        // Leave > 2 * row_slots free during setup so `thin_rows()` preserves `parent`'s row,
        // while a 4-page incoming record still needs to evict `child` under pressure.
        let extra_free = layout.row_slots() * 2 + 1;
        let (mut store, _) = announced_store(3 * record_slots + extra_free, 0, false);

        let h = history(3 * PT, 1);
        let root = published(&h, PT, None, 0, 1);
        let parent = published(&h, 2 * PT, Some(PT), 0, 2);
        let child = published(&h, 3 * PT, Some(2 * PT), 0, 3);
        store_and_announce(&mut store, &[&root, &parent, &child]);
        store.set_spill(true);
        assert_eq!(store.pending_pool_drain(), 3);

        // Hand off `root -> parent -> child`: `parent` is an interior cross-page Endpoint
        // whose `offered.descendant_row == true` lets the manager omit `parent`'s row.
        assert!(store.core.retire_for(1));
        let offers = store.take_retiring();
        assert_eq!(offers.len(), 1);
        assert_eq!(offers[0].key, child.key);
        let path = offered_path(&store.core, child.key);
        assert!(path[0].row && path[0].descendant_row);
        assert!(path[1].row && path[1].descendant_row);
        assert!(path[2].row && !path[2].descendant_row);
        store.retired(child.key, PoolTier::Dram, Retirement::Moved, &path);
        assert_eq!(store.pending_pool_drain(), 0);
        assert!(store.core.persisted_in_pool[&parent.key].descendant_row);
        assert_clean_slots(&store.core);

        // Pin `parent` (e.g. active local reader/export) so pressure evicts clean `child`
        // rather than thinning `parent`'s row, exposing `parent` as a tip with its own row.
        store.pin_record(&parent.key).unwrap();
        let incoming_pages = (extra_free + record_slots - layout.row_slots()) as u64;
        let incoming = published(
            &history(incoming_pages * PT, 99),
            incoming_pages * PT,
            None,
            10,
            4,
        );
        assert_eq!(store.store(&incoming).unwrap(), StoreOutcome::Queued);
        assert!(!store.index().contains(&child.key));
        assert!(store.index().contains(&parent.key));
        assert_eq!(store.index()[&parent.key].children(), 0);
        assert!(store.index()[&parent.key].row);
        assert!(
            !store.core.persisted_in_pool.contains_key(&parent.key),
            "evicting the only descendant must invalidate a descendant-row handover"
        );
        assert!(
            store.core.persisted_in_pool.contains_key(&root.key),
            "root still has ready child `parent` offering a row"
        );
        assert_clean_slots(&store.core);
        assert!(store.pending_pool_drain() > 0);

        // Finish announcing and handing off `incoming` while `parent` stays pinned,
        // then unpin `parent` so only `parent` remains pending shutdown drain.
        let deadline = Instant::now() + Duration::from_secs(5);
        while !store.core.announced.contains(&incoming.key) {
            assert!(Instant::now() < deadline);
            store.poll(&mut Vec::new()).unwrap();
            std::thread::yield_now();
        }
        let mut inc_offers = store.take_retiring();
        if inc_offers.is_empty() {
            assert!(store.core.retire_for(1));
            inc_offers = store.take_retiring();
        }
        assert_eq!(inc_offers.len(), 1);
        assert_eq!(inc_offers[0].key, incoming.key);
        store.retired(incoming.key, PoolTier::Dram, Retirement::Moved, &inc_offers);
        store.unpin_record(&parent.key).unwrap();
        assert!(!store.core.persisted_in_pool.contains_key(&parent.key));
        assert_eq!(
            store.core.clean_slots,
            store.index()[&root.key].location.slots()
                + store.index()[&incoming.key].location.slots()
        );
        assert_clean_slots(&store.core);
        assert_eq!(store.pending_pool_drain(), 1);

        // Shutdown drain must re-offer `parent`'s newly exposed tip row (`descendant_row == false`).
        assert!(matches!(store.begin_pool_drain(), Some((1, bytes)) if bytes > 0));
        store.poll(&mut Vec::new()).unwrap();
        let drain_offers = store.take_retiring();
        assert_eq!(drain_offers.len(), 1);
        assert_eq!(drain_offers[0].key, parent.key);
        assert!(drain_offers[0].row);
        assert!(!drain_offers[0].descendant_row);
        let tip_path = offered_path(&store.core, parent.key);
        store.retired(parent.key, PoolTier::Dram, Retirement::Moved, &tip_path);
        assert!(!store.core.persisted_in_pool[&parent.key].descendant_row);
        assert_eq!(store.pending_pool_drain(), 0);
        assert_clean_slots(&store.core);

        // Explicit `remove_record` of `parent` also invalidates `root`'s descendant-row handover.
        store.remove_record(&parent.key).unwrap();
        assert!(!store.core.persisted_in_pool.contains_key(&root.key));
        assert_eq!(store.pending_pool_drain(), 1);
        assert_clean_slots(&store.core);
        store.close().unwrap();
    }

    #[test]
    fn row_only_inbound_restore_does_not_train_bulk_inbound_rate() {
        let mut core = store_core(16, 4, false);
        let full = history(3 * PT, 7);
        let cp = published(&full, 2 * PT + 5, None, 0, 1);
        assert!(core.store(&cp).unwrap());
        finish(&mut core);

        // Lookup from `2 * PT` requires 0 KV pages (row-only restore).
        let hit = core.lookup(&full, 2 * PT, u64::MAX).unwrap();
        assert_eq!(hit.pages, 0);
        assert_eq!(hit.key, cp.key);
        let ticket = InboundTicket {
            key: cp.key,
            pages: Vec::new(),
            slot: StateSlotId(7),
        };
        core.fetch_chain(&hit.chain, ticket).unwrap();
        let mut submitted = Vec::new();
        core.pump(&mut |job| {
            submitted.push(job);
            Ok(())
        });
        assert_eq!(submitted.len(), 1);
        assert!(submitted[0].pages.is_empty() && submitted[0].row.is_some());
        core.absorb(Reply {
            id: submitted[0].id,
            window: submitted[0].window,
            direction: Direction::In,
            result: Ok(()),
            bytes: ROW,
            elapsed: Duration::from_millis(50),
            active_elapsed: Some(Duration::from_millis(1)),
        });
        let mut events = Vec::new();
        core.settle(&mut events);
        assert!(matches!(
            events.as_slice(),
            [StoreEvent::Fetched { key, result: Ok(bytes) }] if *key == cp.key && *bytes == ROW
        ));
        assert_eq!(
            core.stats().inbound_rate,
            INITIAL_MEMORY_RATE,
            "row-only restore must not train bulk DRAM inbound_rate"
        );
        assert_eq!(
            core.active_inbound_rate.get(),
            INITIAL_MEMORY_RATE,
            "row-only restore must not train bulk DRAM active_inbound_rate"
        );

        // A bulk restore (`pages > 0`) still trains `inbound_rate`.
        let bulk_hit = core.lookup(&full, 0, u64::MAX).unwrap();
        assert_eq!(bulk_hit.pages, 2);
        let bulk_ticket = InboundTicket {
            key: cp.key,
            pages: vec![PageId(10), PageId(11)],
            slot: StateSlotId(8),
        };
        core.fetch_chain(&bulk_hit.chain, bulk_ticket).unwrap();
        submitted.clear();
        core.pump(&mut |job| {
            submitted.push(job);
            Ok(())
        });
        assert_eq!(submitted.len(), 1);
        core.absorb(Reply {
            id: submitted[0].id,
            window: submitted[0].window,
            direction: Direction::In,
            result: Ok(()),
            bytes: 2 * PAGE + ROW,
            elapsed: Duration::from_millis(50),
            active_elapsed: Some(Duration::from_micros(50)),
        });
        events.clear();
        core.settle(&mut events);
        let wall_rate = core.stats().inbound_rate;
        let active_rate = core.active_inbound_rate.get();
        assert!(wall_rate != INITIAL_MEMORY_RATE);
        assert!(
            active_rate > wall_rate * 100.0,
            "active_inbound_rate ({active_rate}) should track active_elapsed independently of wall inbound_rate ({wall_rate})"
        );
        // Online hit pricing still uses wall-clock inbound_rate (not active_inbound_rate).
        let priced_hit = core.lookup(&full, 0, u64::MAX).unwrap();
        let expected_wall_seconds = priced_hit.bytes as f64 / wall_rate.max(1.0);
        let active_seconds = priced_hit.bytes as f64 / active_rate.max(1.0);
        assert!(
            priced_hit.estimated_seconds >= expected_wall_seconds * 0.95
                && priced_hit.estimated_seconds <= expected_wall_seconds * 1.01
                && priced_hit.estimated_seconds > active_seconds * 100.0,
            "MemoryStore::lookup must keep wall-clock inbound_rate pricing: estimated={}, expected_wall={}, active={}",
            priced_hit.estimated_seconds,
            expected_wall_seconds,
            active_seconds
        );
    }

    #[test]
    fn pool_spill_profitability_evicts_unprofitable_leaf_locally_and_skips_shutdown_drain() {
        use crate::store::TierStore;

        // Retention holds 2 slots (1 page + 1 row = 2 slots): fits one 1-page record.
        let (mut store, _) = announced_store(2, 0, false);
        store.set_spill(true);
        store.set_pool_spill_policy(Some(crate::PoolSpillPolicy {
            level: crate::levels::Level::HostNvme,
            rate_bytes_per_sec: crate::INITIAL_STAGED_DISK_RATE,
        }));

        // 1 page (8 KiB) + 1 row (4 KiB) = 12 KiB -> ~4 us at 3 GB/s.
        // With prefill_saved_ns = 5_000 ns (half = 2.5 us), pool spill is unprofitable.
        let h1 = history(2 * PT, 1);
        let mut short = published(&h1, PT, None, 0, 1);
        short.prefill_saved_ns = 5_000;
        store_and_announce(&mut store, &[&short]);

        assert!(!store.spill_eligible_pool(short.key));
        assert!(store.core.evictable(&store.index()[&short.key]));
        assert_eq!(store.pending_pool_drain(), 0);
        assert!(!store.core.retire_for(10));
        assert!(store.take_retiring().is_empty());

        // Storing a second record evicts `short` locally without sending a Put to the pool.
        let h2 = history(2 * PT, 2);
        let mut next = published(&h2, PT, None, 1, 2);
        next.prefill_saved_ns = 5_000;
        assert_eq!(store.store(&next).unwrap(), StoreOutcome::Queued);
        assert!(!store.index().contains(&short.key));
        assert!(store.take_retiring().is_empty());
        let stats = store.stats();
        assert_eq!(stats.spill_skipped_unprofitable, [0, 1]);
        assert_eq!(stats.spill_skipped_unprofitable_bytes, [0, PAGE + ROW]);

        // Finish `next` and verify shutdown drain skips it cleanly.
        let deadline = Instant::now() + Duration::from_secs(5);
        while !store.core.announced.contains(&next.key) {
            assert!(Instant::now() < deadline, "checkpoint {:?} was not announced", next.key);
            store.poll(&mut Vec::new()).unwrap();
            std::thread::yield_now();
        }
        assert_eq!(store.pending_pool_drain(), 0);
        assert_eq!(store.begin_pool_drain(), Some((0, 0)));
        assert_eq!(store.stats().spill_skipped_unprofitable, [0, 2]);
        assert_clean_slots(&store.core);
        store.close().unwrap();
    }

    #[test]
    fn pool_spill_profitability_promotes_shared_ancestor_on_fork_dedup() {
        use crate::store::TierStore;

        let (mut store, _) = announced_store(32, 0, false);
        store.set_spill(true);
        // Slow remote pool rate makes standalone 1-page record unprofitable.
        store.set_pool_spill_policy(Some(crate::PoolSpillPolicy {
            level: crate::levels::Level::RemoteNvme,
            rate_bytes_per_sec: 1_000_000.0,
        }));

        // In test geometry: PAGE = 8192, ROW = 4096.
        // For 1-page shared prefix A: fork_dedup_profitable(1, 1, 8192, 4096) == false,
        // fork_dedup_profitable(1, 2, 8192, 4096) == true (8192 > 4096).
        let h1 = history(3 * PT, 1);
        let mut h2 = PrefixHistory::new(IDENTITY);
        let mut toks: Vec<u32> = (0..PT as u32)
            .map(|t| t.wrapping_mul(2654435761).wrapping_add(1))
            .collect();
        toks.extend((0..PT as u32).map(|t| t + 99_999));
        h2.append(&toks, &[]).unwrap();

        let mut shared = published(&h1, PT, None, 0, 1);
        shared.prefill_saved_ns = 1_000_000; // 1 ms, transfer ~12 ms -> unprofitable
        let mut c1 = published(&h1, 2 * PT, Some(PT), 0, 2);
        c1.prefill_saved_ns = 1_000_000_000; // 1 s -> profitable
        store_and_announce(&mut store, &[&shared, &c1]);

        assert!(!store.spill_eligible_pool(shared.key));
        assert!(store.spill_eligible_pool(c1.key));
        assert_eq!(store.pending_pool_drain(), 1);
        // Persisting only `c1` (root Put carrying `shared`'s page) leaves `has_unpersisted_ancestor`
        // false while `shared` has only 1 child.
        let c1_offer = store.core.retirement_record(c1.key).unwrap();
        store.core.mark_persisted_in_pool(&c1_offer);
        assert!(!store.core.has_unpersisted_ancestor(&c1.key));
        assert_eq!(store.pending_pool_drain(), 0);
        assert_clean_slots(&store.core);

        // Adding a second branch under `shared` crosses `fork_dedup_profitable` and promotes it.
        let mut c2 = published(&h2, 2 * PT, Some(PT), 10, 3);
        c2.prefill_saved_ns = 1_000_000_000;
        store_and_announce(&mut store, &[&c2]);
        assert!(store.spill_eligible_pool(shared.key));
        assert!(store.core.has_unpersisted_ancestor(&c1.key));
        assert_eq!(store.pending_pool_drain(), 2); // `shared` + `c2`
        assert_clean_slots(&store.core);
        store.close().unwrap();
    }

    #[test]
    fn pool_shutdown_drain_evicts_unprofitable_child_to_retire_profitable_parent() {
        use crate::store::TierStore;

        let (mut store, _) = announced_store(32, 0, false);
        store.set_spill(true);
        store.set_pool_spill_policy(Some(crate::PoolSpillPolicy {
            level: crate::levels::Level::RemoteNvme,
            rate_bytes_per_sec: 1_000_000.0,
        }));

        let h = history(3 * PT, 7);
        let mut parent = published(&h, PT, None, 0, 1);
        parent.prefill_saved_ns = 1_000_000_000; // 1 s -> profitable
        let mut child = published(&h, 2 * PT, Some(PT), 0, 2);
        child.prefill_saved_ns = 1_000_000; // 1 ms, transfer ~20 ms -> unprofitable
        store_and_announce(&mut store, &[&parent, &child]);

        assert!(store.spill_eligible_pool(parent.key));
        assert!(!store.spill_eligible_pool(child.key));
        assert_eq!(store.pending_pool_drain(), 1);
        assert_eq!(store.begin_pool_drain(), Some((1, PAGE + ROW)));

        // During drain, `retire_for` evicts the unprofitable child leaf and immediately selects
        // the profitable parent instead of stalling until the shutdown deadline.
        store.poll(&mut Vec::new()).unwrap();
        assert!(!store.index().contains(&child.key));
        let retiring = store.take_retiring();
        assert_eq!(retiring.len(), 1);
        assert_eq!(retiring[0].key, parent.key);
        store.retired(parent.key, PoolTier::Dram, Retirement::Moved, &retiring);
        assert_eq!(store.pending_pool_drain(), 0);
        assert_clean_slots(&store.core);
        store.close().unwrap();
    }

    #[test]
    fn pool_spill_estimate_excludes_row_bytes_for_raw_rowless_node() {
        let mut core = store_core(16, 4, false);
        // At 1 MB/s (1000 ns/byte):
        // - 2 raw pages + row = 20_480 B -> 20.480 ms (> 18 ms half of 36 ms -> unprofitable)
        // - 2 raw pages only  = 16_384 B -> 16.384 ms (< 18 ms half of 36 ms -> profitable)
        // Root carries a row so the rowless child remains anchorable on a cold manager.
        core.set_pool_spill_policy(Some(crate::PoolSpillPolicy {
            level: crate::levels::Level::RemoteNvme,
            rate_bytes_per_sec: 1_000_000.0,
        }));

        let full = history(2 * PT, 11);
        let mut root = published(&full, PT, None, 0, 1);
        root.prefill_saved_ns = 1_000_000;
        assert!(core.store(&root).unwrap());
        finish(&mut core);

        let mut cp = published(&full, 2 * PT, Some(PT), 1, 2);
        cp.prefill_saved_ns = 36_000_000;
        assert!(core.store(&cp).unwrap());
        finish(&mut core);

        assert_eq!(core.pool_chain_bytes(&cp.key), 2 * PAGE + ROW);
        assert!(!core.spill_eligible_pool(cp.key));

        assert!(core.drop_row(&cp.key));
        assert!(!core.index[&cp.key].row);
        assert_eq!(core.pool_chain_bytes(&cp.key), 2 * PAGE);
        assert!(core.spill_eligible_pool(cp.key));
        assert_clean_slots(&core);
    }

    #[test]
    fn pool_shutdown_drain_preserves_profitable_rowless_parent_when_pruning_unprofitable_leaf() {
        use crate::store::TierStore;

        let (mut store, _) = announced_store(32, 0, false);
        store.set_spill(true);
        store.set_pool_spill_policy(Some(crate::PoolSpillPolicy {
            level: crate::levels::Level::RemoteNvme,
            rate_bytes_per_sec: 1_000_000.0,
        }));

        // Chain: grandparent (root, row=true, profitable) -> parent (non-root, row thinned,
        // profitable) -> child (leaf, row=true, unprofitable).
        let h = history(4 * PT, 13);
        let mut grandparent = published(&h, PT, None, 0, 1);
        grandparent.prefill_saved_ns = 1_000_000_000;
        let mut parent = published(&h, 2 * PT, Some(PT), 0, 2);
        parent.prefill_saved_ns = 1_000_000_000;
        let mut child = published(&h, 3 * PT, Some(2 * PT), 0, 3);
        child.prefill_saved_ns = 1_000_000; // 1 ms, transfer ~28 ms -> unprofitable
        store_and_announce(&mut store, &[&grandparent, &parent, &child]);

        assert!(store.drop_row(&parent.key));
        assert!(!store.index()[&parent.key].row);
        assert!(store.spill_eligible_pool(parent.key));
        assert!(!store.spill_eligible_pool(child.key));
        assert_eq!(store.pending_pool_drain(), 2); // grandparent + parent
        assert!(store.begin_pool_drain().is_some());

        // Pruning the unprofitable leaf must remove ONLY `child`, leaving the profitable
        // rowless non-root `parent` intact to be retired to the pool.
        store.poll(&mut Vec::new()).unwrap();
        assert!(!store.index().contains(&child.key));
        assert!(store.index().contains(&parent.key));
        let retiring = store.take_retiring();
        assert_eq!(retiring.len(), 1);
        assert_eq!(retiring[0].key, parent.key);
        let offered = offered_path(&store.core, parent.key);
        store.retired(parent.key, PoolTier::Dram, Retirement::Moved, &offered);
        assert_eq!(store.pending_pool_drain(), 0);
        assert_clean_slots(&store.core);
        store.close().unwrap();
    }

    #[test]
    fn announced_unpersisted_rowless_root_counts_as_clean_and_evictable() {
        use crate::store::TierStore;

        let (mut store, _) = announced_store(16, 0, false);
        store.set_spill(true);
        store.set_pool_spill_policy(Some(crate::PoolSpillPolicy {
            level: crate::levels::Level::RemoteNvme,
            rate_bytes_per_sec: 1_000_000.0,
        }));

        let h = history(2 * PT, 17);
        let mut root = published(&h, PT, None, 0, 1);
        root.prefill_saved_ns = 1_000_000_000; // profitable by price
        store_and_announce(&mut store, &[&root]);
        assert!(store.spill_eligible_pool(root.key));
        assert!(!store.core.evictable(&store.index()[&root.key]));
        assert_eq!(store.core.clean_slots, 0);

        // Once the root loses its row, it cannot persist to the pool (`!can_persist_in_pool`),
        // so eligibility, clean-slot accounting, `evictable`, `pending_pool_drain`, and
        // `retire_for` all agree.
        assert!(store.drop_row(&root.key));
        assert!(!store.core.can_persist_in_pool(&store.index()[&root.key]));
        assert!(!store.spill_eligible_pool(root.key));
        assert!(store.core.evictable(&store.index()[&root.key]));
        assert_eq!(
            store.core.clean_slots,
            store.index()[&root.key].location.slots()
        );
        assert_eq!(store.pending_pool_drain(), 0);
        assert!(!store.core.retire_for(10));
        assert!(store.take_retiring().is_empty());
        assert_clean_slots(&store.core);
        store.close().unwrap();
    }

    #[test]
    fn memory_packed_record_pool_profitability_uses_logical_bytes() {
        use crate::shared::wire::{
            PackedUnit,
            packed_unit::{Kind, Representation},
        };

        let mut core = store_core(16, 4, false);
        // Logical size is PAGE + ROW = 12_288 B -> 12.288 ms at 1 MB/s logical pool rate.
        // Compressed stored_bytes is 128 B -> would falsely estimate 0.128 ms and pass!
        core.set_pool_spill_policy(Some(crate::PoolSpillPolicy {
            level: crate::levels::Level::RemoteNvme,
            rate_bytes_per_sec: 1_000_000.0,
        }));

        let full = history(2 * PT, 19);
        let mut cp = published(&full, PT, None, 0, 1);
        cp.prefill_saved_ns = 10_000_000; // half = 5 ms < 12.288 ms logical restore
        assert!(core.store(&cp).unwrap());
        finish(&mut core);

        let node = core.index.node_mut(&cp.key).unwrap();
        node.location.packed = Some(Arc::new(PackedMemory {
            first_page: 0,
            page_count: 1,
            pages: vec![(
                PackedUnit {
                    kind: Kind::Page as i32,
                    logical_index: 0,
                    stored_rank: 0,
                    representation: Representation::Packet as i32,
                    profile: vec![1u8; 32],
                    original_length: PAGE,
                    stored_length: 64,
                    stored_crc: 1,
                    original_crc: 2,
                    raw_xxh3: 0,
                    replicas: Vec::new(),
                },
                0,
            )],
            row: Some(vec![(
                PackedUnit {
                    kind: Kind::Row as i32,
                    logical_index: 0,
                    stored_rank: 0,
                    representation: Representation::Packet as i32,
                    profile: vec![1u8; 32],
                    original_length: ROW,
                    stored_length: 64,
                    stored_crc: 3,
                    original_crc: 4,
                    raw_xxh3: 0,
                    replicas: Vec::new(),
                },
                0,
            )]),
        }));
        assert_eq!(core.pool_chain_bytes(&cp.key), PAGE + ROW);
        assert!(!core.spill_eligible_pool(cp.key));
        assert_clean_slots(&core);
    }

    #[test]
    fn shutdown_drain_counts_both_initial_and_exposed_unprofitable_nodes_once() {
        use crate::store::TierStore;

        // (a) Unprofitable chain A -> B pruned immediately at `begin_pool_drain`; subsequent
        // polling must not double-count.
        {
            let (mut store, _) = announced_store(32, 0, false);
            store.set_spill(true);
            store.set_pool_spill_policy(Some(crate::PoolSpillPolicy {
                level: crate::levels::Level::RemoteNvme,
                rate_bytes_per_sec: 1_000_000.0,
            }));

            let h = history(3 * PT, 21);
            let mut a = published(&h, PT, None, 0, 1);
            a.prefill_saved_ns = 1_000_000; // 1 ms -> unprofitable
            let mut b = published(&h, 2 * PT, Some(PT), 0, 2);
            b.prefill_saved_ns = 1_000_000; // 1 ms -> unprofitable
            store_and_announce(&mut store, &[&a, &b]);

            assert_eq!(store.begin_pool_drain(), Some((0, 0)));
            store.poll(&mut Vec::new()).unwrap();

            assert!(!store.index().contains(&a.key));
            assert!(!store.index().contains(&b.key));
            let stats = store.stats();
            assert_eq!(stats.spill_skipped_unprofitable, [0, 2]);
            assert_eq!(
                stats.spill_skipped_unprofitable_bytes,
                [0, 2 * (PAGE + ROW)]
            );
            assert_clean_slots(&store.core);
            store.close().unwrap();
        }

        // (b) Production shutdown drain lifecycle: unprofitable A -> unprofitable B ->
        // profitable C keeps `pending_pool_drain() == 1` until C retires via `retire_for` and
        // `finish_retired`, which exposes B and A and prunes/counts each once without any
        // post-drain unpin.
        {
            let (mut store, _) = announced_store(32, 0, false);
            store.set_spill(true);
            store.set_pool_spill_policy(Some(crate::PoolSpillPolicy {
                level: crate::levels::Level::RemoteNvme,
                rate_bytes_per_sec: 1_000_000.0,
            }));

            let h = history(4 * PT, 23);
            let mut a = published(&h, PT, None, 0, 1);
            a.prefill_saved_ns = 1_000_000; // 1 ms -> unprofitable
            let mut b = published(&h, 2 * PT, Some(PT), 0, 2);
            b.prefill_saved_ns = 1_000_000; // 1 ms -> unprofitable
            let mut c = published(&h, 3 * PT, Some(2 * PT), 0, 3);
            c.prefill_saved_ns = 1_000_000_000; // 1 s -> profitable
            store_and_announce(&mut store, &[&a, &b, &c]);

            assert_eq!(store.begin_pool_drain(), Some((1, PAGE + ROW)));
            assert_eq!(store.pending_pool_drain(), 1);
            assert_eq!(
                store.stats().spill_skipped_unprofitable,
                [0, 0],
                "interior ancestors A and B must not be counted before pending descendant C retires"
            );

            // Drain loop polls while `pending_pool_drain() > 0`: selects profitable child C.
            store.poll(&mut Vec::new()).unwrap();
            let retiring = store.take_retiring();
            assert_eq!(retiring.len(), 1);
            assert_eq!(retiring[0].key, c.key);

            // Retiring C removes C and immediately prunes newly-exposed unprofitable B and A
            // without double-counting them.
            store.retired(c.key, PoolTier::Dram, Retirement::MovedLeaf, &[]);
            assert_eq!(store.pending_pool_drain(), 0);
            store.poll(&mut Vec::new()).unwrap();

            assert!(!store.index().contains(&a.key));
            assert!(!store.index().contains(&b.key));
            assert!(!store.index().contains(&c.key));
            let stats = store.stats();
            assert_eq!(
                stats.spill_skipped_unprofitable,
                [0, 2],
                "newly-exposed unprofitable B and A must be counted once each during shutdown drain"
            );
            assert_eq!(
                stats.spill_skipped_unprofitable_bytes,
                [0, 2 * (PAGE + ROW)]
            );
            assert_clean_slots(&store.core);
            store.close().unwrap();
        }

        // (c) Externally pinned unprofitable leaf: cannot be pruned at `begin_pool_drain()`,
        // leaves `pending_pool_drain() == 0` so shutdown drain exits immediately while the pin is
        // still held, yet MUST be counted immediately at `begin_pool_drain()` and NOT
        // double-counted if later unpinned and pruned.
        {
            let (mut store, _) = announced_store(32, 0, false);
            store.set_spill(true);
            store.set_pool_spill_policy(Some(crate::PoolSpillPolicy {
                level: crate::levels::Level::RemoteNvme,
                rate_bytes_per_sec: 1_000_000.0,
            }));

            let h = history(2 * PT, 29);
            let mut leaf = published(&h, PT, None, 0, 1);
            leaf.prefill_saved_ns = 1_000_000; // 1 ms -> unprofitable
            store_and_announce(&mut store, &[&leaf]);
            store.pin_record(&leaf.key).unwrap();

            assert_eq!(store.begin_pool_drain(), Some((0, 0)));
            assert_eq!(store.pending_pool_drain(), 0);
            assert!(store.index().contains(&leaf.key));
            assert_eq!(store.stats().spill_skipped_unprofitable, [0, 1]);
            assert_eq!(
                store.stats().spill_skipped_unprofitable_bytes,
                [0, PAGE + ROW]
            );

            // Unpinning and polling later prunes `leaf` without double-counting it.
            store.unpin_record(&leaf.key).unwrap();
            store.poll(&mut Vec::new()).unwrap();
            assert!(!store.index().contains(&leaf.key));
            assert_eq!(store.stats().spill_skipped_unprofitable, [0, 1]);
            assert_eq!(
                store.stats().spill_skipped_unprofitable_bytes,
                [0, PAGE + ROW]
            );
            assert_clean_slots(&store.core);
            store.close().unwrap();
        }
    }

    #[test]
    fn pool_fork_promotion_credits_only_marginal_pages_above_held_ancestor() {
        use crate::store::TierStore;

        // Geometry with PAGE = 8 KiB, ROW = 32 KiB (4 * PAGE):
        // - 1 marginal page with 2 children: (2 - 1) * 8 KiB = 8 KiB <= 32 KiB -> false
        // - 101 total pages with 2 children: (2 - 1) * 101 * 8 KiB > 32 KiB -> true
        const BIG_ROW: u64 = 32 * 1024;
        let big_layout = Layout::new(&[geometry(PT, &[("k", 4096), ("v", 4096)], BIG_ROW)]).unwrap();
        let make_store = || {
            let intake = crate::offload::intake_slots(&big_layout, 1);
            let warm = 256;
            let pool = SlabPool::new(PAGE, warm + intake, intake).unwrap();
            let (copier, _) = crate::testing::SimulatedGpu::shared_mapped(&[geometry(
                PT,
                &[("k", 4096), ("v", 4096)],
                BIG_ROW,
            )])
            .unwrap();
            let mut store = MemoryStore::new(IDENTITY, pool, copier).unwrap();
            store.announce_to(Announcer::new(Arc::new(tokio::sync::Notify::new())));
            store.set_spill(true);
            // At 1 MB/s: 100 pages + 32 KiB row = 851_968 B -> ~852 ms transfer.
            store.set_pool_spill_policy(Some(crate::PoolSpillPolicy {
                level: crate::levels::Level::RemoteNvme,
                rate_bytes_per_sec: 1_000_000.0,
            }));
            store
        };

        let base_toks: Vec<u32> = (0..(101 * PT) as u32)
            .map(|t| t.wrapping_mul(2654435761).wrapping_add(41))
            .collect();
        let mut h1 = PrefixHistory::new(IDENTITY);
        let mut t1 = base_toks.clone();
        t1.extend((0..PT as u32).map(|t| t + 100_000));
        h1.append(&t1, &[]).unwrap();

        let mut h2 = PrefixHistory::new(IDENTITY);
        let mut t2 = base_toks;
        t2.extend((0..PT as u32).map(|t| t + 200_000));
        h2.append(&t2, &[]).unwrap();

        // (a) Standalone-profitable 100-page ancestor P with 1-marginal-page unprofitable fork A
        // (2 children) must NOT promote A by crediting all 101 pages.
        {
            let mut store = make_store();
            let mut p = published(&h1, 100 * PT, None, 0, 1);
            p.prefill_saved_ns = 10_000_000_000; // 10 s -> standalone profitable
            let mut a = published(&h1, 101 * PT, Some(100 * PT), 0, 2);
            a.prefill_saved_ns = 1_000_000; // 1 ms -> standalone unprofitable
            let mut c1 = published(&h1, 102 * PT, Some(101 * PT), 0, 3);
            c1.prefill_saved_ns = 10_000_000_000;
            let mut c2 = published(&h2, 102 * PT, Some(101 * PT), 0, 4);
            c2.prefill_saved_ns = 10_000_000_000;
            store_and_announce(&mut store, &[&p, &a, &c1, &c2]);

            assert!(store.spill_eligible_pool(p.key));
            assert_eq!(store.index()[&a.key].children(), 2);
            assert!(
                !store.spill_eligible_pool(a.key),
                "fork child A with 1 marginal page above standalone-profitable P must not be promoted"
            );
            assert_clean_slots(&store.core);
            store.close().unwrap();
        }

        // (b) When P is NOT standalone-profitable: A is promoted while P is unpersisted (101
        // marginal pages), then flips to ineligible once P is marked persisted in the pool
        // (1 marginal page), keeping clean-slot invariants intact.
        {
            let mut store = make_store();
            let mut p = published(&h1, 100 * PT, None, 0, 1);
            p.prefill_saved_ns = 1_000_000; // 1 ms -> standalone unprofitable
            let mut a = published(&h1, 101 * PT, Some(100 * PT), 0, 2);
            a.prefill_saved_ns = 1_000_000; // 1 ms -> standalone unprofitable
            let mut c1 = published(&h1, 102 * PT, Some(101 * PT), 0, 3);
            c1.prefill_saved_ns = 10_000_000_000;
            let mut c2 = published(&h2, 102 * PT, Some(101 * PT), 0, 4);
            c2.prefill_saved_ns = 10_000_000_000;
            store_and_announce(&mut store, &[&p, &a, &c1, &c2]);

            assert!(!store.spill_eligible_pool(p.key));
            assert!(
                store.spill_eligible_pool(a.key),
                "without any held/profitable ancestor, A's 101 marginal pages justify fork promotion"
            );

            let p_offer = store.core.retirement_record(p.key).unwrap();
            store.core.mark_persisted_in_pool(&p_offer);
            assert!(store.core.persisted_in_pool.contains_key(&p.key));
            assert!(
                !store.spill_eligible_pool(a.key),
                "once ancestor P is persisted in pool, A has only 1 marginal page and must not be promoted"
            );
            assert_clean_slots(&store.core);
            store.close().unwrap();
        }
    }

    #[test]
    fn refilling_ancestor_row_updates_descendant_fork_clean_slots() {
        use crate::store::TierStore;

        // Geometry with PAGE = 8 KiB, ROW = 32 KiB (4 * PAGE):
        // At 1 MB/s:
        // - P (100 pages, row=false) = 819_200 B -> 819.2 ms
        // - P (100 pages, row=true)  = 851_968 B -> 851.968 ms
        // With `prefill_saved_ns = 1_660_000_000` (half = 830 ms):
        // P is standalone-profitable WITHOUT its row and standalone-unprofitable WITH its row.
        const BIG_ROW: u64 = 32 * 1024;
        let big_layout = Layout::new(&[geometry(PT, &[("k", 4096), ("v", 4096)], BIG_ROW)]).unwrap();
        let make_store = || {
            let intake = crate::offload::intake_slots(&big_layout, 1);
            let warm = 256;
            let pool = SlabPool::new(PAGE, warm + intake, intake).unwrap();
            let (copier, _) = crate::testing::SimulatedGpu::shared_mapped(&[geometry(
                PT,
                &[("k", 4096), ("v", 4096)],
                BIG_ROW,
            )])
            .unwrap();
            let mut store = MemoryStore::new(IDENTITY, pool, copier).unwrap();
            store.announce_to(Announcer::new(Arc::new(tokio::sync::Notify::new())));
            store.set_spill(true);
            store.set_pool_spill_policy(Some(crate::PoolSpillPolicy {
                level: crate::levels::Level::RemoteNvme,
                rate_bytes_per_sec: 1_000_000.0,
            }));
            store
        };

        let base_toks: Vec<u32> = (0..(101 * PT) as u32)
            .map(|t| t.wrapping_mul(2654435761).wrapping_add(73))
            .collect();
        let mut h1 = PrefixHistory::new(IDENTITY);
        let mut t1 = base_toks.clone();
        t1.extend((0..PT as u32).map(|t| t + 100_000));
        h1.append(&t1, &[]).unwrap();

        let mut h2 = PrefixHistory::new(IDENTITY);
        let mut t2 = base_toks;
        t2.extend((0..PT as u32).map(|t| t + 200_000));
        h2.append(&t2, &[]).unwrap();

        // (a) An unpersisted rowless root cannot start a put on a cold manager, so dropping
        // the root's row must NOT cover descendant fork A (A keeps full 101-page dedup credit).
        {
            let mut store = make_store();
            let mut p = published(&h1, 100 * PT, None, 0, 1);
            p.prefill_saved_ns = 1_660_000_000;
            let mut a = published(&h1, 101 * PT, Some(100 * PT), 0, 2);
            a.prefill_saved_ns = 1_000_000;
            let mut c1 = published(&h1, 102 * PT, Some(101 * PT), 0, 3);
            c1.prefill_saved_ns = 10_000_000_000;
            let mut c2 = published(&h2, 102 * PT, Some(101 * PT), 0, 4);
            c2.prefill_saved_ns = 10_000_000_000;
            store_and_announce(&mut store, &[&p, &a, &c1, &c2]);

            assert!(store.drop_row(&p.key));
            assert!(!store.spill_eligible_pool(p.key));
            assert!(
                store.spill_eligible_pool(a.key),
                "rowless unpersisted root P must not cover descendant fork A"
            );
            assert!(!store.core.locally_evictable(&store.index()[&a.key]));
            assert_clean_slots(&store.core);
            store.close().unwrap();
        }

        // (b) Synchronous row refill path below a row-bearing root R.
        {
            let mut store = make_store();
            let mut r = published(&h1, PT, None, 0, 1);
            r.prefill_saved_ns = 1_000_000;
            let mut p = published(&h1, 100 * PT, Some(PT), 0, 2);
            p.prefill_saved_ns = 1_660_000_000;
            let mut a = published(&h1, 101 * PT, Some(100 * PT), 0, 3);
            a.prefill_saved_ns = 1_000_000;
            let mut c1 = published(&h1, 102 * PT, Some(101 * PT), 0, 4);
            c1.prefill_saved_ns = 10_000_000_000;
            let mut c2 = published(&h2, 102 * PT, Some(101 * PT), 0, 5);
            c2.prefill_saved_ns = 10_000_000_000;
            store_and_announce(&mut store, &[&r, &p, &a, &c1, &c2]);
            assert!(store.index()[&r.key].row);

            // Drop P's row: R keeps a row-bearing anchor above P, so P flips to
            // standalone-profitable and covers 100 pages, making descendant fork A
            // ineligible (cleanly evictable).
            assert!(store.drop_row(&p.key));
            assert!(store.spill_eligible_pool(p.key));
            assert!(!store.spill_eligible_pool(a.key));
            assert!(store.core.locally_evictable(&store.index()[&a.key]));
            assert_clean_slots(&store.core);

            // Refill P's row synchronously: P becomes standalone-unprofitable again, flipping A
            // back to fork-eligible (requiring spill) without corrupting clean-slot accounting.
            p.capture_role = crate::CaptureRole::Message;
            assert_eq!(store.store(&p).unwrap(), StoreOutcome::Queued);
            while !store.index()[&p.key].ready || !store.index()[&p.key].row {
                store.poll(&mut Vec::new()).unwrap();
                std::thread::yield_now();
            }
            assert!(!store.spill_eligible_pool(p.key));
            assert!(store.spill_eligible_pool(a.key));
            assert!(!store.core.locally_evictable(&store.index()[&a.key]));
            assert_clean_slots(&store.core);
            store.close().unwrap();
        }

        // (c) Asynchronous row refill path (`apply_compressed` with `refill = true`).
        #[cfg(feature = "codec")]
        {
            let mut store = make_store();
            let mut r = published(&h1, PT, None, 0, 1);
            r.prefill_saved_ns = 1_000_000;
            let mut p = published(&h1, 100 * PT, Some(PT), 0, 2);
            p.prefill_saved_ns = 1_660_000_000;
            let mut a = published(&h1, 101 * PT, Some(100 * PT), 0, 3);
            a.prefill_saved_ns = 1_000_000;
            let mut c1 = published(&h1, 102 * PT, Some(101 * PT), 0, 4);
            c1.prefill_saved_ns = 10_000_000_000;
            let mut c2 = published(&h2, 102 * PT, Some(101 * PT), 0, 5);
            c2.prefill_saved_ns = 10_000_000_000;
            store_and_announce(&mut store, &[&r, &p, &a, &c1, &c2]);
            assert!(store.index()[&r.key].row);

            assert!(store.drop_row(&p.key));
            assert!(store.spill_eligible_pool(p.key));
            assert!(!store.spill_eligible_pool(a.key));
            assert_clean_slots(&store.core);

            // Put P into the exact state right before async refill compression completes.
            store.core.pin_record(&p.key).unwrap();
            let row_slots = store
                .core
                .pool
                .allocate(store.core.layout.row_slots())
                .unwrap();
            store.core.index.set_ready(&p.key, false).unwrap();
            store.core.index[&p.key].location.row = Some(row_slots);
            store.core.compressing.insert(p.key);

            let mut events = Vec::new();
            store.apply_compressed(
                CompressedRecord {
                    checkpoint: p.id,
                    key: p.key,
                    refill: true,
                    raw_bytes: BIG_ROW,
                    first_page: 0,
                    tail_pages: 0,
                    scratch: CompressScratch::default(),
                    result: Ok(PackedDirs {
                        page_dir: Vec::new(),
                        page_keep: 0,
                        row_dir: None,
                    }),
                },
                &mut events,
            );
            assert!(store.index()[&p.key].row);
            assert!(!store.spill_eligible_pool(p.key));
            assert!(store.spill_eligible_pool(a.key));
            assert!(!store.core.locally_evictable(&store.index()[&a.key]));
            assert_clean_slots(&store.core);
            store.close().unwrap();
        }
    }

    #[test]
    fn nested_pool_forks_do_not_double_count_and_rate_rebuild_stays_consistent() {
        use crate::store::TierStore;

        // Geometry with PAGE = 8 KiB, ROW = 32 KiB (4 * PAGE):
        // - P (100 pages, 2 children): 100 * 8 KiB > 32 KiB -> fork-eligible
        // - A (101 pages, 2 children, under P): only 1 marginal page above P (8 KiB <= 32 KiB) -> ineligible
        const BIG_ROW: u64 = 32 * 1024;
        let big_layout = Layout::new(&[geometry(PT, &[("k", 4096), ("v", 4096)], BIG_ROW)]).unwrap();
        let make_store = |warm: usize| {
            let intake = crate::offload::intake_slots(&big_layout, 1);
            let pool = SlabPool::new(PAGE, warm + intake, intake).unwrap();
            let (copier, _) = crate::testing::SimulatedGpu::shared_mapped(&[geometry(
                PT,
                &[("k", 4096), ("v", 4096)],
                BIG_ROW,
            )])
            .unwrap();
            let mut store = MemoryStore::new(IDENTITY, pool, copier).unwrap();
            store.announce_to(Announcer::new(Arc::new(tokio::sync::Notify::new())));
            store.set_spill(true);
            store.set_pool_spill_policy(Some(crate::PoolSpillPolicy {
                level: crate::levels::Level::RemoteNvme,
                rate_bytes_per_sec: 1_000_000.0,
            }));
            store
        };

        // (a) Nested forks P (100 pages) -> A (101 pages), neither standalone-profitable.
        {
            let mut store = make_store(256);
            let base_toks: Vec<u32> = (0..(101 * PT) as u32)
                .map(|t| t.wrapping_mul(2654435761).wrapping_add(89))
                .collect();
            let mut h1 = PrefixHistory::new(IDENTITY);
            let mut t1 = base_toks.clone();
            t1.extend((0..PT as u32).map(|t| t + 100_000));
            h1.append(&t1, &[]).unwrap();

            let mut h2 = PrefixHistory::new(IDENTITY);
            let mut t2 = base_toks.clone();
            t2.extend((0..PT as u32).map(|t| t + 200_000));
            h2.append(&t2, &[]).unwrap();

            let mut hp_side = PrefixHistory::new(IDENTITY);
            let mut tp_side = base_toks[..(100 * PT) as usize].to_vec();
            tp_side.extend((0..PT as u32).map(|t| t + 300_000));
            hp_side.append(&tp_side, &[]).unwrap();

            let mut p = published(&h1, 100 * PT, None, 0, 1);
            p.prefill_saved_ns = 1_000_000; // standalone unprofitable
            let mut a = published(&h1, 101 * PT, Some(100 * PT), 0, 2);
            a.prefill_saved_ns = 1_000_000; // standalone unprofitable
            let mut c1 = published(&h1, 102 * PT, Some(101 * PT), 0, 3);
            c1.prefill_saved_ns = 10_000_000_000;
            let mut c2 = published(&h2, 102 * PT, Some(101 * PT), 0, 4);
            c2.prefill_saved_ns = 10_000_000_000;
            store_and_announce(&mut store, &[&p, &a, &c1, &c2]);

            // Before P forks, P has 1 child (ineligible) so A gets 101 marginal pages (eligible).
            assert!(!store.spill_eligible_pool(p.key));
            assert!(store.spill_eligible_pool(a.key));
            assert_clean_slots(&store.core);

            // Adding a second child under P promotes P via fork deduplication (100 pages) and
            // simultaneously flips nested child fork A to ineligible (1 marginal page above P).
            let mut p_side = published(&hp_side, 101 * PT, Some(100 * PT), 0, 5);
            p_side.prefill_saved_ns = 1_000_000; // standalone unprofitable leaf
            store_and_announce(&mut store, &[&p_side]);
            assert!(store.spill_eligible_pool(p.key));
            assert!(
                !store.spill_eligible_pool(a.key),
                "nested fork A must not double-count fork-eligible ancestor P's 100 pages"
            );
            assert_clean_slots(&store.core);

            // Removing P's side branch drops P back to 1 child (ineligible) and restores A's
            // 101 marginal pages (eligible), keeping clean-slot accounting exact.
            store.core.remove_single_record(&p_side.key).unwrap();
            assert!(!store.spill_eligible_pool(p.key));
            assert!(store.spill_eligible_pool(a.key));
            assert_clean_slots(&store.core);
            store.close().unwrap();
        }

        // (b) Deep side-branch chain rebuild via `set_pool_spill_policy` runs in a single
        // top-down pass and preserves exact coverage and clean-slot invariants.
        {
            const DEPTH: usize = 256;
            let mut store = make_store(DEPTH * 16);
            let spine_toks: Vec<u32> = (0..((DEPTH + 1) as u64 * PT) as u32)
                .map(|t| t.wrapping_mul(1_664_525).wrapping_add(1_013_904_223))
                .collect();
            let mut h_spine = PrefixHistory::new(IDENTITY);
            h_spine.append(&spine_toks, &[]).unwrap();

            let mut next_slot = 1u32;
            let mut parent_tokens = None;
            let mut spine_keys = Vec::with_capacity(DEPTH);
            for level in 1..=DEPTH {
                let end = level as u64 * PT;
                let mut cp = published(&h_spine, end, parent_tokens, 0, next_slot);
                next_slot += 1;
                cp.prefill_saved_ns = 1_000; // standalone unprofitable
                store_and_announce(&mut store, &[&cp]);
                spine_keys.push(cp.key);
                parent_tokens = Some(end);
            }
            for level in 1..DEPTH {
                let parent_end = level as u64 * PT;
                let mut h_side = PrefixHistory::new(IDENTITY);
                let mut toks = spine_toks[..(parent_end as usize)].to_vec();
                toks.extend((0..PT as u32).map(|t| t + 500_000 + level as u32 * 1_000));
                h_side.append(&toks, &[]).unwrap();
                let mut side = published(&h_side, parent_end + PT, Some(parent_end), 0, next_slot);
                next_slot += 1;
                side.prefill_saved_ns = 1_000;
                store_and_announce(&mut store, &[&side]);
            }

            // Trigger synchronous pool-rate rebuild across the entire 256-level fork chain.
            store.set_pool_spill_policy(Some(crate::PoolSpillPolicy {
                level: crate::levels::Level::RemoteNvme,
                rate_bytes_per_sec: 2_000_000.0,
            }));
            // With ROW = 4 * PAGE and 2 children per fork, every 5th spine level (5, 10, 15, ...)
            // exceeds `4 * PAGE` marginal savings above the previous selected fork; levels 1..=4
            // and levels 6..=9 are NOT eligible.
            assert!(!store.spill_eligible_pool(spine_keys[3])); // 4 pages <= 4
            assert!(store.spill_eligible_pool(spine_keys[4])); // 5 pages > 4 -> selected
            assert!(!store.spill_eligible_pool(spine_keys[5])); // 1 marginal page above level 5
            assert!(!store.spill_eligible_pool(spine_keys[8])); // 4 marginal pages above level 5
            assert!(store.spill_eligible_pool(spine_keys[9])); // 5 marginal pages above level 5
            assert_clean_slots(&store.core);
            store.close().unwrap();
        }
    }

    #[cfg(feature = "codec")]
    #[test]
    fn packed_multi_rank_mla_capture_deduplicates_slabs_stats_and_pool_export() {
        use crate::shared::{
            codec::{Encoding, Field, Plan},
            packed::Layout as PackedLayout,
            record::RankSizes,
            wire::{
                PackedUnit,
                packed_unit::{Kind, Representation},
            },
        };
        use crate::store::TierStore;

        const RANKS: usize = 4;
        const RANK_PAGE: u64 = 16_384;
        const RANK_ROW: u64 = 16_384;
        let geometry: Vec<_> = (0..RANKS)
            .map(|_| geometry(PT, &[("kv", RANK_PAGE)], RANK_ROW))
            .collect();
        let layout = Layout::new(&geometry).unwrap();
        let page_plan = Arc::new(
            Plan::new(
                RANK_PAGE as usize,
                &[Field {
                    offset: 0,
                    length: RANK_PAGE as usize,
                    encoding: Encoding::Bfloat16,
                }],
            )
            .unwrap(),
        );
        let row_plan = Arc::new(
            Plan::new(
                RANK_ROW as usize,
                &[Field {
                    offset: 0,
                    length: RANK_ROW as usize,
                    encoding: Encoding::Bfloat16,
                }],
            )
            .unwrap(),
        );
        let profile = [0x44u8; 32];

        // Multi-rank direct slab capture (matching `--lossless-kv-compression gpu`) pushing
        // identical MLA packets across all 4 ranks must deduplicate 4:1, release excess DRAM
        // slabs, increment `packed_records`, keep `replication` clear for pool announcements,
        // and emit a valid 4-rank PackedOffer.
        struct DirectMultiRankCopier {
            layout: Layout,
            profile: [u8; 32],
            page_plan: Arc<Plan>,
            row_plan: Arc<Plan>,
            replies: Vec<Reply>,
        }
        impl crate::copier::PageCopier for DirectMultiRankCopier {
            fn layout(&self) -> &Layout {
                &self.layout
            }
            fn codec_profile(&self) -> Option<[u8; 32]> {
                Some(self.profile)
            }
            fn submit(&mut self, job: Job) -> Result<()> {
                let win = job.codec.as_ref().expect("packed direct capture window");
                let cap = win.capture.as_ref().expect("direct capture target");
                let mut buf = vec![0u8; self.page_plan.max_packet().max(self.row_plan.max_packet())];
                let mut bytes = 0u64;
                for (i, _) in job.pages.iter().enumerate() {
                    let raw: Vec<u8> = (0..RANK_PAGE as usize)
                        .map(|b| ((i * 13 + (b % 37)) & 0xff) as u8)
                        .collect();
                    for rank in 0..RANKS as u32 {
                        let base = PackedUnit {
                            kind: Kind::Page as i32,
                            logical_index: win.first + i as u64,
                            stored_rank: rank,
                            original_length: RANK_PAGE,
                            ..Default::default()
                        };
                        let (unit, n) = self
                            .page_plan
                            .encode_capture(base, &self.profile, &raw, &mut buf, None)
                            .unwrap();
                        assert_eq!(unit.representation, Representation::Packet as i32);
                        cap.push_slice(unit, &buf[..n]);
                        bytes += n as u64;
                    }
                }
                if job.row.is_some() {
                    let raw = vec![0x3Cu8; RANK_ROW as usize];
                    for rank in 0..RANKS as u32 {
                        let base = PackedUnit {
                            kind: Kind::Row as i32,
                            logical_index: 0,
                            stored_rank: rank,
                            original_length: RANK_ROW,
                            ..Default::default()
                        };
                        let (unit, n) = self
                            .row_plan
                            .encode_capture(base, &self.profile, &raw, &mut buf, None)
                            .unwrap();
                        cap.push_slice(unit, &buf[..n]);
                        bytes += n as u64;
                    }
                }
                self.replies.push(Reply {
                    id: job.id,
                    window: job.window,
                    direction: job.direction,
                    result: Ok(()),
                    bytes,
                    elapsed: Duration::from_micros(1),
                    active_elapsed: None,
                });
                Ok(())
            }
            fn poll(&mut self, out: &mut Vec<Reply>) {
                out.append(&mut self.replies);
            }
            fn in_flight(&self) -> usize {
                self.replies.len()
            }
            fn close(&mut self) -> Result<()> {
                Ok(())
            }
        }

        let copier: SharedCopier = Arc::new(std::sync::Mutex::new(DirectMultiRankCopier {
            layout: layout.clone(),
            profile,
            page_plan: page_plan.clone(),
            row_plan: row_plan.clone(),
            replies: Vec::new(),
        }));
        let pool = SlabPool::new(layout.page_record_bytes, 32, 0).unwrap();
        let mut store = MemoryStore::new(IDENTITY, pool, copier).unwrap();
        store.announce_to(Announcer::new(Arc::new(tokio::sync::Notify::new())));
        let h = history(PT * 8, 99);
        let cp = published(&h, PT * 8, None, 0, 1);
        assert_eq!(store.store(&cp).unwrap(), StoreOutcome::Queued);
        let deadline = Instant::now() + Duration::from_secs(5);
        poll_until(&mut store, deadline, |e| {
            matches!(e, StoreEvent::Stored { result: Ok(_), .. })
        });
        let rec = store.record(&cp.key).unwrap();
        let packed = rec.packed.as_ref().expect("packed direct capture");
        assert_eq!(packed.page_count, 8);
        assert_eq!(packed.pages.len(), 8, "4 identical ranks must collapse to 1 unit/page");
        for (u, _) in &packed.pages {
            assert_eq!(u.stored_rank, 0);
            assert_eq!(u.replicas, vec![1, 2, 3]);
        }
        let row_units = packed.row.as_ref().expect("packed row");
        assert_eq!(row_units.len(), 1);
        assert_eq!(row_units[0].0.stored_rank, 0);
        assert_eq!(row_units[0].0.replicas, vec![1, 2, 3]);
        assert!(
            rec.pages.len() <= 2,
            "deduplicated packed pages should release excess slabs, kept {}",
            rec.pages.len()
        );
        assert_eq!(rec.replication, Default::default());
        assert_eq!(store.stats().packed_records, [1, 0]);
        assert_eq!(store.stats().per_rank_records, [0, 0]);

        let pin = store.pin_export(PoolTier::Dram, cp.key, 0, true).unwrap();
        let offer = pin.packed_offer().expect("pool export packed offer");
        assert_eq!(offer.units.len(), 9);
        let rank_sizes = vec![
            RankSizes {
                planes: vec![RANK_PAGE],
                row_bytes: RANK_ROW,
            };
            RANKS
        ];
        PackedLayout::new(offer, &rank_sizes, 0, 8).unwrap();
        drop(pin);
        assert_clean_slots(&store.core);
        store.close().unwrap();
    }

    #[test]
    fn dram_inbound_rate_floor_prevents_sub_floor_cost_rejection() {
        let mut core = store_core(16, 4, false);
        core.dram_min_rate = configured_dram_min_rate_bytes_per_sec();
        assert!(
            core.dram_min_rate >= DEFAULT_DRAM_MIN_RATE_BYTES_PER_SEC
                || std::env::var_os("FLARE_SELENE_DRAM_MIN_RATE_GBS").is_some()
        );
        core.dram_min_rate = DEFAULT_DRAM_MIN_RATE_BYTES_PER_SEC;
        // Simulate 3 severely stalled 65 MB/s samples (e.g. CopyEngineGate contention).
        for _ in 0..3 {
            core.inbound_rate
                .observe(436_207_616, Duration::from_millis(6_700));
        }
        assert!(
            core.inbound_rate.get() < 1.0e8,
            "raw median should reflect the 65 MB/s stall"
        );
        // Effective DRAM inbound rate must stay clamped at >= DEFAULT_DRAM_MIN_RATE_BYTES_PER_SEC (4 GB/s)
        // so a 3.55 GB (65k-tok) local DRAM restore is estimated at <= 0.9 s vs ~25.7 s cold prefill.
        assert!(
            core.stats().inbound_rate >= DEFAULT_DRAM_MIN_RATE_BYTES_PER_SEC,
            "effective DRAM inbound_rate ({}) fell below floor",
            core.stats().inbound_rate
        );
        let est_65k = 3_547_070_464.0 / core.stats().inbound_rate;
        assert!(
            crate::store::worth_restore(est_65k, 25.7),
            "65k DRAM hit ({est_65k:.3}s) must clear worth_restore vs 25.7s cold prefill"
        );
    }

    #[test]
    fn concurrent_multi_window_restores_drain_fifo_before_interleaving_next_request() {
        let mut core = store_core(1024, 16, false);
        // Publish two disjoint 256-page (= 4-window) checkpoints into DRAM.
        let consumed = 256 * PT;
        let h1 = history(consumed, 11);
        let pub1 = published(&h1, consumed, None, 0, 1);
        assert!(core.store(&pub1).unwrap());
        finish(&mut core);

        let h2 = history(consumed, 22);
        let pub2 = published(&h2, consumed, None, 256, 2);
        assert!(core.store(&pub2).unwrap());
        finish(&mut core);

        let hit1 = core.lookup(&h1, 0, u64::MAX).unwrap();
        let hit2 = core.lookup(&h2, 0, u64::MAX).unwrap();
        core.fetch_chain(
            &hit1.chain,
            InboundTicket {
                key: hit1.key,
                pages: (600..856).map(PageId).collect(),
                slot: StateSlotId(3),
            },
        )
        .unwrap();
        core.fetch_chain(
            &hit2.chain,
            InboundTicket {
                key: hit2.key,
                pages: (900..1156).map(PageId).collect(),
                slot: StateSlotId(4),
            },
        )
        .unwrap();

        let mut order: Vec<JobId> = Vec::new();
        let mut in_flight: std::collections::VecDeque<Job> = std::collections::VecDeque::new();

        // First pump submits only restore #1's first IN_FLIGHT_WINDOWS (2), NOT restore #2.
        core.pump(&mut |job| {
            order.push(job.id);
            in_flight.push_back(job);
            Ok(())
        });
        assert_eq!(order.len(), 2);
        let id1 = order[0];
        assert_eq!(order, vec![id1, id1]);

        // Drain step-by-step: all 4 windows of restore #1 must be submitted before restore #2 starts.
        while let Some(job) = in_flight.pop_front() {
            core.absorb(reply(&job, Ok(())));
            let mut events = Vec::new();
            core.settle(&mut events);
            core.pump(&mut |next| {
                order.push(next.id);
                in_flight.push_back(next);
                Ok(())
            });
        }

        assert_eq!(order.len(), 8);
        let id2 = order[4];
        assert_ne!(id1, id2);
        assert_eq!(
            order,
            vec![id1, id1, id1, id1, id2, id2, id2, id2],
            "all 4 windows of restore #1 must submit FIFO before restore #2 starts"
        );
    }
}
