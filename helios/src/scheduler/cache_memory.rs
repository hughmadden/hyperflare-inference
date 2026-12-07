/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Mutually exclusive ownership of snapshot aliases and KV page ids.

use std::collections::HashSet;

use super::*;

#[cfg(test)]
thread_local! {
    pub(super) static STORAGE_SIMULATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Reusable scratch buffers for read-only backing and snapshot-fit projections.
/// Buffers grow on demand to pool capacity and stay resident across calls to avoid
/// per-call heap churn.
#[derive(Default)]
pub(super) struct ProjectionScratch {
    available: Vec<bool>,
    retiring_diff: Vec<i32>,
    retiring_snapshots: Vec<SnapshotId>,
    free_prefix: Vec<u32>,
    blocked_prefix: Vec<u32>,
}

// Counts snapshots == 1 prefix-sum fallbacks; read only by projection tests.
#[cfg(test)]
thread_local! {
    static PROJECTION_PREFIX_FALLBACKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn fill_projection_prefixes(
    available: &[bool],
    page_snapshot_refs: &[u32],
    free_prefix: &mut Vec<u32>,
    blocked_prefix: &mut Vec<u32>,
) {
    debug_assert_eq!(
        available.len(),
        page_snapshot_refs.len(),
        "projection available and page_snapshot_refs lengths must match"
    );
    let num_pages = available.len();
    free_prefix.clear();
    free_prefix.reserve_exact(num_pages + 1);
    blocked_prefix.clear();
    blocked_prefix.reserve_exact(num_pages + 1);
    free_prefix.push(0);
    blocked_prefix.push(0);
    let mut free_acc = 0u32;
    let mut blocked_acc = 0u32;
    for (&is_free, &total_refs) in available.iter().zip(page_snapshot_refs) {
        free_acc += u32::from(is_free);
        blocked_acc += u32::from(!is_free && total_refs == 0);
        free_prefix.push(free_acc);
        blocked_prefix.push(blocked_acc);
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct SnapshotQuote {
    pub(super) snapshots: Vec<SnapshotId>,
    victims: Vec<CheckpointId>,
    planned_rows: usize,
    witness: Vec<SnapshotId>,
    keep_pages: usize,
    rank: crate::cache::RetentionRank,
    protected_token_budget: Option<u64>,
}

// Counts pages visited by select_snapshots; read only by the work-bound test.
#[cfg(test)]
thread_local! {
    static SNAPSHOT_PAGE_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Minimizes free-page backing for one or two aliases, with lowest-id ties.
/// Larger selections retain the greedy feasible witness used for future captures.
fn select_snapshots(
    backing: &[bool],
    protected_refs: &[u32],
    ranges: &[std::ops::Range<u32>],
    candidates: &BTreeSet<SnapshotId>,
    keep_pages: usize,
    count: usize,
) -> Option<Vec<SnapshotId>> {
    let available = backing.iter().filter(|free| **free).count();
    if available < keep_pages {
        return None;
    }
    if count == 0 {
        return Some(Vec::new());
    }
    if candidates.len() < count {
        return None;
    }
    let budget = available - keep_pages;
    let mut free = vec![0u32; backing.len() + 1];
    let mut blocked = vec![0u32; backing.len() + 1];
    // Aliases are contiguous ranges. Prefix sums count free pages and detect pages
    // occupied by KV rather than protected snapshot backing in constant time per range.
    for page in 0..backing.len() {
        #[cfg(test)]
        SNAPSHOT_PAGE_VISITS.set(SNAPSHOT_PAGE_VISITS.get() + 1);
        free[page + 1] = free[page] + u32::from(backing[page]);
        blocked[page + 1] = blocked[page] + u32::from(!backing[page] && protected_refs[page] == 0);
    }
    let span = |sum: &[u32], r: &std::ops::Range<u32>| {
        (sum[r.end as usize] - sum[r.start as usize]) as usize
    };
    let candidates: Vec<(SnapshotId, std::ops::Range<u32>, usize)> = candidates
        .iter()
        .filter_map(|&id| {
            let range = ranges.get(id.0 as usize).cloned().unwrap_or(0..0);
            (span(&blocked, &range) == 0).then(|| {
                let cost = span(&free, &range);
                (id, range, cost)
            })
        })
        .collect();
    if candidates.len() < count {
        return None;
    }
    if count == 1 {
        let mut best: Option<(usize, SnapshotId)> = None;
        for &(id, _, cost) in &candidates {
            if best.is_some_and(|(best_cost, _)| cost >= best_cost) || cost > budget {
                continue;
            }
            best = Some((cost, id));
            if cost == 0 {
                break;
            }
        }
        return best.map(|(_, id)| vec![id]);
    }
    if count > 2 {
        let mut selected = BTreeSet::<SnapshotId>::new();
        let mut excluded = vec![false; backing.len()];
        let mut excluded_pages = 0usize;
        let mut open = free.clone();
        for _ in 0..count {
            let (id, range, _) = candidates
                .iter()
                .filter(|(id, _, _)| !selected.contains(id))
                .min_by_key(|(id, range, _)| (span(&open, range), *id))?;
            for page in range.clone() {
                #[cfg(test)]
                SNAPSHOT_PAGE_VISITS.set(SNAPSHOT_PAGE_VISITS.get() + 1);
                if backing[page as usize] && !excluded[page as usize] {
                    excluded[page as usize] = true;
                    excluded_pages += 1;
                }
            }
            if excluded_pages > budget {
                return None;
            }
            selected.insert(*id);
            for page in 0..backing.len() {
                #[cfg(test)]
                SNAPSHOT_PAGE_VISITS.set(SNAPSHOT_PAGE_VISITS.get() + 1);
                open[page + 1] = open[page] + u32::from(backing[page] && !excluded[page]);
            }
        }
        return Some(selected.into_iter().collect());
    }
    // The union costs |A| + |B| - |A ∩ B|; the intersection is another range.
    // Any pair with empty intersection costs |A| + |B| and cannot beat the two
    // lowest-(cost, id) candidates, so only that baseline and overlapping
    // intervals need evaluation.
    let pair_cost = |a: usize, b: usize| {
        let (_, range_a, cost_a) = &candidates[a];
        let (_, range_b, cost_b) = &candidates[b];
        let (lo, hi) = (
            range_a.start.max(range_b.start),
            range_a.end.min(range_b.end),
        );
        let shared = if lo < hi {
            (free[hi as usize] - free[lo as usize]) as usize
        } else {
            0
        };
        cost_a + cost_b - shared
    };
    let mut best: Option<(usize, usize, usize)> = None;
    let consider = |u: usize, v: usize, best: &mut Option<(usize, usize, usize)>| {
        let (a, b) = (u.min(v), u.max(v));
        let union = pair_cost(a, b);
        if union <= budget && best.is_none_or(|(cost, ba, bb)| (union, a, b) < (cost, ba, bb)) {
            *best = Some((union, a, b));
        }
    };
    let (mut first, mut second) = (0usize, 1usize);
    if (candidates[1].2, 1usize) < (candidates[0].2, 0usize) {
        std::mem::swap(&mut first, &mut second);
    }
    for idx in 2..candidates.len() {
        let key = (candidates[idx].2, idx);
        if key < (candidates[first].2, first) {
            second = first;
            first = idx;
        } else if key < (candidates[second].2, second) {
            second = idx;
        }
    }
    consider(first, second, &mut best);
    if best.is_some_and(|(cost, _, _)| cost == 0) {
        return best.map(|(_, a, b)| vec![candidates[a].0, candidates[b].0]);
    }
    let mut by_start: Vec<usize> = (0..candidates.len())
        .filter(|&idx| candidates[idx].1.start < candidates[idx].1.end)
        .collect();
    by_start.sort_by_key(|&idx| (candidates[idx].1.start, idx));
    for (pos, &u) in by_start.iter().enumerate() {
        let (_, range_u, cost_u) = &candidates[u];
        if *cost_u > budget
            || best.is_some_and(|(cost, ba, bb)| {
                *cost_u > cost || (*cost_u == cost && (ba, bb) == (0, 1))
            })
        {
            continue;
        }
        for &v in &by_start[pos + 1..] {
            let (_, range_v, cost_v) = &candidates[v];
            if range_v.start >= range_u.end {
                break;
            }
            let (a, b) = (u.min(v), u.max(v));
            let lower = (*cost_u).max(*cost_v);
            if lower > budget
                || best.is_some_and(|(cost, ba, bb)| (lower, a, b) >= (cost, ba, bb))
            {
                continue;
            }
            consider(a, b, &mut best);
        }
        if best.is_some_and(|(cost, _, _)| cost == 0) {
            break;
        }
    }
    best.map(|(_, a, b)| vec![candidates[a].0, candidates[b].0])
}

/// Populates `scratch` with a prefix sum of pages having zero non-evictable (blocked)
/// snapshot owners so `page_pressure_victim_priority` tests any candidate's snapshot span
/// in O(1) without allocating per victim or cloning `page_snapshot_refs`. Returns `false`
/// when every owned snapshot is either evictable or already retiring (zero pages are
/// blocked anywhere in the pool).
fn fill_freeable_page_prefix(
    scratch: &mut Vec<i32>,
    snapshot_pages: &[std::ops::Range<u32>],
    page_snapshot_refs: &[u32],
    total_owned_snapshots: usize,
    evictable_count: usize,
    evictable_snapshots: impl IntoIterator<Item = SnapshotId>,
    retiring_count: usize,
    retiring_snapshots: impl IntoIterator<Item = SnapshotId>,
) -> bool {
    if evictable_count.saturating_add(retiring_count) >= total_owned_snapshots {
        return false;
    }
    let num_pages = page_snapshot_refs.len();
    scratch.clear();
    scratch.resize(num_pages + 1, 0);
    for snapshot in evictable_snapshots.into_iter().chain(retiring_snapshots) {
        if let Some(range) = snapshot_pages.get(snapshot.0 as usize)
            && range.start < range.end
        {
            scratch[range.start as usize] += 1;
            scratch[range.end as usize] -= 1;
        }
    }
    let mut unblocked_refs = 0i32;
    let mut freeable_count = 0i32;
    for (page, &total_refs) in page_snapshot_refs.iter().enumerate() {
        unblocked_refs += scratch[page];
        scratch[page] = freeable_count;
        if total_refs as i32 <= unblocked_refs {
            freeable_count += 1;
        }
    }
    scratch[num_pages] = freeable_count;
    true
}

/// Under page pressure, prefer victims that can release at least one usable KV page
/// (leaf tail pages, or snapshot-backing pages not held by any non-evictable owner)
/// over rows whose entire backing span is blocked by non-evictable owners. Among
/// candidates with equal page-release potential, preserve reuse protection and demand
/// recency (`use_epoch`), and within the same protection tier and epoch prefer
/// role-preserving single-child compactions that retain all KV pages.
fn page_pressure_victim_priority(
    snapshot_pages: &[std::ops::Range<u32>],
    freeable_prefix: Option<&[i32]>,
    prefer_unaliased: bool,
    node: &crate::cache::Checkpoint,
    role_preserving_compaction: bool,
) -> (bool, bool, bool, u64, bool) {
    let releases_unaliased = prefer_unaliased
        && snapshot_pages
            .get(node.snapshot().0 as usize)
            .is_some_and(|range| range.start >= range.end);
    let can_free_page = (node.child_count() == 0 && !node.tail_pages().is_empty())
        || snapshot_pages
            .get(node.snapshot().0 as usize)
            .is_some_and(|range| {
                range.start < range.end
                    && freeable_prefix.is_none_or(|prefix| {
                        prefix[range.end as usize] - prefix[range.start as usize] > 0
                    })
            });
    (
        !releases_unaliased,
        !can_free_page,
        node.is_protected(),
        node.retention_rank().use_epoch,
        !role_preserving_compaction,
    )
}

impl RequestScheduler {
    pub fn share_snapshot_pages(&mut self, ranges: &[std::ops::Range<u32>]) -> Result<()> {
        self.share_snapshot_pages_with_dedicated(ranges, 0)
    }

    pub fn share_snapshot_pages_with_dedicated(
        &mut self,
        ranges: &[std::ops::Range<u32>],
        dedicated: usize,
    ) -> Result<()> {
        if self.submitted != Fence(0)
            || self.slots.iter().any(|s| s.request.is_some())
            || ranges.len() != self.limits.snapshots as usize
            || dedicated > ranges.len()
            || ranges[..dedicated].iter().any(|r| r.start < r.end)
            || ranges
                .iter()
                .any(|r| r.start > r.end || r.end > self.limits.pages)
        {
            return Err(
                "snapshot aliases must cover valid KV ids and be configured before admission"
                    .into(),
            );
        }
        self.snapshot_pages = ranges.to_vec();
        self.dedicated_snapshots = dedicated;
        Ok(())
    }

    pub(super) fn available_snapshot(&self, keep_pages: usize) -> Option<SnapshotId> {
        let backing = self.free_backing();
        select_snapshots(
            &backing,
            &self.page_snapshot_refs,
            &self.snapshot_pages,
            &self.free_snapshots,
            keep_pages,
            1,
        )
        .and_then(|ids| ids.first().copied())
    }

    fn reserve_snapshot_id(&mut self, id: SnapshotId) {
        assert!(self.free_snapshots.remove(&id));
        if let Some(range) = self.snapshot_pages.get(id.0 as usize) {
            for page in range.clone() {
                self.free_pages.remove(&PageId(page));
                if self.page_snapshot_refs[page as usize] == 0 {
                    self.stats.snapshot_backing_pages += 1;
                }
                self.page_snapshot_refs[page as usize] += 1;
            }
        }
    }

    pub(super) fn reserve_snapshot(&mut self, keep_pages: usize) -> Option<SnapshotId> {
        let id = self.available_snapshot(keep_pages)?;
        self.reserve_snapshot_id(id);
        Some(id)
    }

    pub(super) fn quote_snapshots(
        &self,
        rows: usize,
        keep_pages: usize,
        rank: crate::cache::RetentionRank,
    ) -> Option<SnapshotQuote> {
        self.quote_snapshots_with_budget(rows, keep_pages, rank, None)
    }

    pub(super) fn quote_snapshots_with_budget(
        &self,
        rows: usize,
        keep_pages: usize,
        rank: crate::cache::RetentionRank,
        protected_token_budget: Option<u64>,
    ) -> Option<SnapshotQuote> {
        self.quote_snapshots_preserving_with_budget(
            rows,
            rows,
            keep_pages,
            rank,
            protected_token_budget,
        )
    }

    #[cfg(test)]
    pub(super) fn quote_snapshots_preserving(
        &self,
        rows: usize,
        planned_rows: usize,
        keep_pages: usize,
        rank: crate::cache::RetentionRank,
    ) -> Option<SnapshotQuote> {
        self.quote_snapshots_preserving_with_budget(rows, planned_rows, keep_pages, rank, None)
    }

    pub(super) fn quote_snapshots_preserving_with_budget(
        &self,
        rows: usize,
        planned_rows: usize,
        keep_pages: usize,
        rank: crate::cache::RetentionRank,
        protected_token_budget: Option<u64>,
    ) -> Option<SnapshotQuote> {
        if rows > planned_rows {
            return None;
        }
        if rows == planned_rows {
            return self.simulate_snapshot_quote(
                rows,
                keep_pages,
                rank,
                protected_token_budget,
                None,
            );
        }
        let future = self.simulate_snapshot_quote(
            planned_rows,
            keep_pages,
            rank,
            protected_token_budget,
            None,
        )?;
        let candidates = future.snapshots.iter().copied().collect();
        let mut current = self.simulate_snapshot_quote(
            rows,
            keep_pages,
            rank,
            protected_token_budget,
            Some(&candidates),
        )?;
        current.planned_rows = planned_rows;
        current.witness = future.snapshots;
        Some(current)
    }

    fn simulate_snapshot_quote(
        &self,
        rows: usize,
        keep_pages: usize,
        rank: crate::cache::RetentionRank,
        protected_token_budget: Option<u64>,
        allowed: Option<&BTreeSet<SnapshotId>>,
    ) -> Option<SnapshotQuote> {
        #[cfg(test)]
        STORAGE_SIMULATIONS.set(STORAGE_SIMULATIONS.get() + 1);
        let hard_keep = keep_pages;
        let soft_keep = hard_keep.max(self.decode_growth_pages());
        let has_dedicated = self.dedicated_snapshots > 0 && !self.snapshot_pages.is_empty();
        let zero_cost_fallback = soft_keep > hard_keep && has_dedicated;
        let mut cache = self.cache.clone();
        let mut backing = self.free_backing();
        let mut available_pages = self.free_pages.len();
        let mut free_snapshots = self.free_snapshots.clone();
        let mut refs = self.page_snapshot_refs.clone();
        let mut victims = Vec::new();
        let mut remaining_budget = protected_token_budget;
        let mut scratch = self.freeable_prefix_scratch.borrow_mut();
        let mut prefix_state: Option<bool> = None;
        loop {
            let candidates =
                allowed.map(|allowed| free_snapshots.intersection(allowed).copied().collect());
            let active_candidates = candidates.as_ref().unwrap_or(&free_snapshots);
            let selected = if available_pages >= soft_keep && active_candidates.len() >= rows {
                select_snapshots(
                    &backing,
                    &refs,
                    &self.snapshot_pages,
                    active_candidates,
                    soft_keep,
                    rows,
                )
            } else {
                None
            }
            .or_else(|| {
                // Dedicated unaliased staging snapshot rows (`0..dedicated_snapshots`) consume
                // zero KV pages, so they cannot starve `decode_growth_pages()` even when
                // `available_pages < soft_keep` (e.g. `free_pages == 0` at a saturated knee).
                if zero_cost_fallback
                    && available_pages >= hard_keep
                    && active_candidates.len() >= rows
                {
                    let unaliased: BTreeSet<SnapshotId> = active_candidates
                        .iter()
                        .copied()
                        .filter(|id| {
                            (id.0 as usize) < self.dedicated_snapshots
                                && self
                                    .snapshot_pages
                                    .get(id.0 as usize)
                                    .is_some_and(|range| range.start >= range.end)
                        })
                        .collect();
                    if unaliased.len() >= rows {
                        select_snapshots(
                            &backing,
                            &refs,
                            &self.snapshot_pages,
                            &unaliased,
                            hard_keep,
                            rows,
                        )
                    } else {
                        None
                    }
                } else {
                    None
                }
            });
            if let Some(snapshots) = selected {
                return Some(SnapshotQuote {
                    witness: snapshots.clone(),
                    snapshots,
                    victims,
                    planned_rows: rows,
                    keep_pages: hard_keep,
                    rank,
                    protected_token_budget,
                });
            }
            // Also enter priority-guided eviction whenever dedicated rows exist and normal
            // selection failed (e.g. base KV is 100% occupied blocking all shared rows while
            // elastic KV still has free pages): evicting an unpinned dedicated row frees a
            // guaranteed-usable zero-cost row in 1 step instead of thrashing blocked aliased rows.
            let page_pressure = !self.snapshot_pages.is_empty()
                && (available_pages < soft_keep || has_dedicated);
            let (id, spent) = if page_pressure {
                let has_prefix = match prefix_state {
                    Some(has_prefix) => has_prefix,
                    None => {
                        let evictable_count = cache
                            .evictable_snapshots(Some(rank), true, remaining_budget)
                            .count();
                        if evictable_count == 0 {
                            return None;
                        }
                        let total_owned =
                            (self.limits.snapshots as usize).saturating_sub(free_snapshots.len());
                        let built = fill_freeable_page_prefix(
                            &mut scratch,
                            &self.snapshot_pages,
                            &refs,
                            total_owned,
                            evictable_count,
                            cache.evictable_snapshots(Some(rank), true, remaining_budget),
                            0,
                            std::iter::empty(),
                        );
                        prefix_state = Some(built);
                        built
                    }
                };
                let freeable_prefix = has_prefix.then_some(scratch.as_slice());
                let prefer_unaliased = has_dedicated;
                cache.eviction_candidate_with_priority(
                    Some(rank),
                    true,
                    remaining_budget,
                    |node, role_preserving| {
                        page_pressure_victim_priority(
                            &self.snapshot_pages,
                            freeable_prefix,
                            prefer_unaliased,
                            node,
                            role_preserving,
                        )
                    },
                )?
            } else {
                cache.eviction_candidate_within_budget(Some(rank), true, remaining_budget)?
            };
            let (evicted_snapshot, invalidates_prefix) = {
                let node = cache.checkpoint(id).ok()?;
                let parent_count = node
                    .parent()
                    .and_then(|parent| cache.checkpoint(parent).ok())
                    .map_or(0, |parent| parent.child_count());
                let child_evictable = node
                    .only_child()
                    .and_then(|child| cache.checkpoint(child).ok())
                    .is_some_and(|child| child.pin_count() == 0 && child.ready());
                // Retiring an already-evictable victim never changes blocked snapshot refs
                // unless another checkpoint enters or leaves the evictable set:
                // - Leaf retirement lowering a parent's child_count from 2 -> 1 can make
                //   the parent newly evictable.
                // - Under a protected-token budget, spending budget, turning a 1-child
                //   parent into a leaf, or compacting into an already-evictable child
                //   can alter other checkpoints' budget eligibility (compacting above a
                //   pinned/unready child leaves that child non-evictable).
                let invalidates = (node.child_count() == 0 && parent_count == 2)
                    || (remaining_budget.is_some()
                        && (spent > 0
                            || (node.child_count() != 0 && child_evictable)
                            || (node.child_count() == 0 && parent_count == 1)));
                (node.snapshot(), invalidates)
            };
            if invalidates_prefix {
                prefix_state = None;
            }
            if let Some(budget) = remaining_budget.as_mut() {
                *budget = budget.saturating_sub(spent);
            }
            cache.evict_checkpoint(id).ok()?;
            victims.push(id);
            let update = cache.advance_completed(self.completed).ok()?;
            if !update.published.is_empty()
                || update.reusable.snapshots.len() != 1
                || update.reusable.snapshots[0] != evicted_snapshot
            {
                prefix_state = None;
            }
            let reusable = update.reusable;
            // Eviction only ever returns pages, so the array and free count stay exact
            // and no per-round rescan of `backing` is needed.
            for page in reusable.pages {
                if self.page_elastic_refs.get(page.0 as usize).copied().unwrap_or(0) == 0
                    && let Some(slot) = backing.get_mut(page.0 as usize)
                    && !*slot
                {
                    *slot = true;
                    available_pages += 1;
                }
            }
            for snapshot in reusable.snapshots {
                free_snapshots.insert(snapshot);
                if let Some(range) = self.snapshot_pages.get(snapshot.0 as usize) {
                    for page in range.clone() {
                        refs[page as usize] -= 1;
                        if refs[page as usize] == 0
                            && self.page_elastic_refs[page as usize] == 0
                            && let Some(slot) = backing.get_mut(page as usize)
                            && !*slot
                        {
                            *slot = true;
                            available_pages += 1;
                        }
                    }
                }
            }
        }
    }

    /// `backing[page]` is true exactly where the free set holds that id. Filling from the
    /// set takes one pass over the free pages; asking the set about every id takes a tree
    /// search per page, which grows with the pool.
    fn free_backing(&self) -> Vec<bool> {
        let mut backing = vec![false; self.limits.pages as usize];
        for page in &self.free_pages {
            if let Some(slot) = backing.get_mut(page.0 as usize) {
                *slot = true;
            }
        }
        backing
    }

    pub(super) fn apply_snapshot_quote(
        &mut self,
        quote: &SnapshotQuote,
    ) -> Result<Option<Vec<SnapshotId>>> {
        if self
            .quote_snapshots_preserving_with_budget(
                quote.snapshots.len(),
                quote.planned_rows,
                quote.keep_pages,
                quote.rank,
                quote.protected_token_budget,
            )
            .as_ref()
            != Some(quote)
        {
            return Ok(None);
        }
        let mut report = EvictionReport::default();
        for id in &quote.victims {
            let retired = self.cache.evict_checkpoint(*id)?;
            report.pages_scheduled += retired.pages.len();
            report.snapshots_scheduled += 1;
            report.retired.push(retired);
        }
        self.record_evictions(&report);
        self.stats.snapshot_evictions += report.retired.len() as u64;
        let update = self.cache.advance_completed(self.completed)?;
        self.apply_completion(update);
        for id in &quote.snapshots {
            self.reserve_snapshot_id(*id);
        }
        Ok(Some(quote.snapshots.clone()))
    }

    /// Atomically reserve an immediately usable snapshot row for early finish or
    /// preemption. Evictions use `immediate = true` and enforce the caller's
    /// retention rank and protected-anchor budget on a simulated cache clone so
    /// in-flight checkpoints and aliased KV backing never trigger fruitless evictions.
    pub(super) fn retain_snapshot(
        &mut self,
        rank: crate::cache::RetentionRank,
        protected_token_budget: Option<u64>,
    ) -> Result<Option<SnapshotId>> {
        if self.snapshot_pages.is_empty() {
            if let Some(id) = self.reserve_snapshot(0) {
                return Ok(Some(id));
            }
        }
        let Some(quote) = self.quote_snapshots_with_budget(1, 0, rank, protected_token_budget)
        else {
            return Ok(None);
        };
        Ok(self
            .apply_snapshot_quote(&quote)?
            .and_then(|rows| rows.first().copied()))
    }

    /// Populate `scratch` with pages free now or once every retired owner and `extra`
    /// reaches its fence, together with the snapshots those owners release. Returns the
    /// exact count of `true` entries in `scratch.available`.
    fn fill_pending_backing(&self, extra: &Reclaimable, scratch: &mut ProjectionScratch) -> usize {
        let num_pages = self.limits.pages as usize;
        scratch.available.clear();
        scratch.available.reserve_exact(num_pages);
        scratch.available.resize(num_pages, false);
        scratch.retiring_snapshots.clear();
        scratch
            .retiring_snapshots
            .extend_from_slice(&extra.snapshots);

        for &page in &self.free_pages {
            scratch.available[page.0 as usize] = true;
        }
        let mut available_pages = self.free_pages.len();
        for &page in &extra.pages {
            let idx = page.0 as usize;
            if self.page_elastic_refs.get(idx).copied().unwrap_or(0) == 0 {
                let slot = &mut scratch.available[idx];
                if !*slot {
                    *slot = true;
                    available_pages += 1;
                }
            }
        }
        for retirement in self.cache.pending_retirement() {
            for &page in &retirement.pages {
                let idx = page.0 as usize;
                if self.page_elastic_refs.get(idx).copied().unwrap_or(0) == 0 {
                    let slot = &mut scratch.available[idx];
                    if !*slot {
                        *slot = true;
                        available_pages += 1;
                    }
                }
            }
            scratch.retiring_snapshots.push(retirement.snapshot);
        }
        for retirement in &self.retired {
            for &page in &retirement.pages {
                let idx = page.0 as usize;
                if self.page_elastic_refs.get(idx).copied().unwrap_or(0) == 0 {
                    let slot = &mut scratch.available[idx];
                    if !*slot {
                        *slot = true;
                        available_pages += 1;
                    }
                }
            }
            scratch
                .retiring_snapshots
                .extend(retirement.snapshots.iter().flatten().copied());
        }

        // Deduplicate retiring snapshots so duplicate ids in caller-supplied Reclaimable
        // inputs can never double-count retiring_refs or inflate candidate counts.
        // Precondition: every retiring snapshot id is currently reserved (disjoint from
        // self.free_snapshots and counted once in self.page_snapshot_refs).
        if scratch.retiring_snapshots.len() > 1 {
            scratch.retiring_snapshots.sort_unstable();
            scratch.retiring_snapshots.dedup();
        }
        debug_assert!(
            scratch
                .retiring_snapshots
                .iter()
                .all(|id| !self.free_snapshots.contains(id)),
            "retiring snapshot id must not also be in free_snapshots"
        );

        if !self.snapshot_pages.is_empty() && !scratch.retiring_snapshots.is_empty() {
            scratch.retiring_diff.clear();
            scratch.retiring_diff.reserve_exact(num_pages + 1);
            scratch.retiring_diff.resize(num_pages + 1, 0);
            for &snapshot in &scratch.retiring_snapshots {
                if let Some(range) = self.snapshot_pages.get(snapshot.0 as usize)
                    && !range.is_empty()
                {
                    scratch.retiring_diff[range.start as usize] += 1;
                    scratch.retiring_diff[range.end as usize] -= 1;
                }
            }
            let mut retiring_refs = 0i32;
            for (page_idx, ((&diff, &total_refs), slot)) in scratch.retiring_diff[..num_pages]
                .iter()
                .zip(&self.page_snapshot_refs)
                .zip(&mut scratch.available)
                .enumerate()
            {
                retiring_refs += diff;
                debug_assert!(
                    retiring_refs >= 0 && retiring_refs as u32 <= total_refs,
                    "retiring_refs ({retiring_refs}) must stay within page_snapshot_refs ({total_refs})"
                );
                if retiring_refs > 0
                    && retiring_refs as u32 == total_refs
                    && self.page_elastic_refs[page_idx] == 0
                    && !*slot
                {
                    *slot = true;
                    available_pages += 1;
                }
            }
        }

        available_pages
    }

    /// Project free backing after every already-retired owner reaches its fence.
    pub(super) fn pending_page_count(&self) -> usize {
        if self.cache.pending_retirement().is_empty() && self.retired.is_empty() {
            return self.free_pages.len();
        }
        let mut scratch = self.projection_scratch.borrow_mut();
        self.fill_pending_backing(&Reclaimable::default(), &mut scratch)
    }

    /// Zero-allocation `(available_pages, available_snapshots)` headroom projection over
    /// `ProjectionScratch` after every retired owner and `extra` reaches its fence,
    /// honouring elastic band locks and deduplicated retiring snapshot ids.
    pub(super) fn pending_headroom(&self, extra: &Reclaimable) -> (usize, usize) {
        let mut scratch = self.projection_scratch.borrow_mut();
        let available_pages = self.fill_pending_backing(extra, &mut scratch);
        let available_snapshots = self.free_snapshots.len() + scratch.retiring_snapshots.len();
        (available_pages, available_snapshots)
    }

    pub(super) fn pending_resources(&self, pages: usize, snapshots: usize) -> bool {
        if self.cache.pending_retirement().is_empty() && self.retired.is_empty() {
            return false;
        }
        self.projected_fits_after(&Reclaimable::default(), pages, snapshots)
    }

    /// Whether `pages` pages and `snapshots` snapshot ids are obtainable once every
    /// retired owner and `extra` reaches its fence, honouring snapshot aliases without
    /// cloning `page_snapshot_refs` or `free_snapshots` on the common paths.
    pub(super) fn projected_fits_after(
        &self,
        extra: &Reclaimable,
        pages: usize,
        snapshots: usize,
    ) -> bool {
        if snapshots == 0 && self.free_pages.len() >= pages {
            return true;
        }
        if extra.pages.is_empty()
            && extra.snapshots.is_empty()
            && self.cache.pending_retirement().is_empty()
            && self.retired.is_empty()
        {
            if self.free_pages.len() < pages {
                return false;
            }
            if self.snapshot_pages.is_empty() {
                return self.free_snapshots.len() >= snapshots;
            }
        }
        let mut scratch = self.projection_scratch.borrow_mut();
        let available_pages = self.fill_pending_backing(extra, &mut scratch);
        self.projected_fits_from_scratch(&mut scratch, available_pages, pages, snapshots)
    }

    fn projected_fits_from_scratch(
        &self,
        scratch: &mut ProjectionScratch,
        available_pages: usize,
        pages: usize,
        snapshots: usize,
    ) -> bool {
        if available_pages < pages {
            return false;
        }
        if snapshots == 0 {
            return true;
        }
        if self.free_snapshots.len() + scratch.retiring_snapshots.len() < snapshots {
            return false;
        }
        if self.snapshot_pages.is_empty() {
            // retiring_snapshots is deduplicated and disjoint from free_snapshots, so
            // free_snapshots.len() + retiring_snapshots.len() >= snapshots is exact.
            return true;
        }

        // Because retiring_snapshots is deduplicated and every retiring id is currently
        // reserved (0 <= retiring_refs[p] <= page_snapshot_refs[p]), fill_pending_backing
        // already marks scratch.available[p] = true whenever
        // retiring_refs[p] == page_snapshot_refs[p] > 0. For every remaining page where
        // !scratch.available[p], (page_snapshot_refs[p] - retiring_refs[p] == 0) is
        // identical to (page_snapshot_refs[p] == 0), so blocked-page tests can read
        // self.page_snapshot_refs directly without cloning or decrementing retiring ranges.
        if snapshots == 1 {
            let budget = available_pages - pages;
            let mut candidates = self
                .free_snapshots
                .iter()
                .copied()
                .chain(scratch.retiring_snapshots.iter().copied());
            let mut direct_budget = scratch.available.len();
            let mut deferred: Option<SnapshotId> = None;
            for id in candidates.by_ref() {
                let range = self
                    .snapshot_pages
                    .get(id.0 as usize)
                    .cloned()
                    .unwrap_or(0..0);
                if range.is_empty() {
                    return true;
                }
                let start = range.start as usize;
                let end = range.end as usize;
                let len = end - start;
                if len > direct_budget {
                    deferred = Some(id);
                    break;
                }
                let mut free_in_range = 0usize;
                let mut rejected = false;
                for page in start..end {
                    direct_budget -= 1;
                    if scratch.available[page] {
                        free_in_range += 1;
                        if free_in_range > budget {
                            rejected = true;
                            break;
                        }
                    } else if self.page_snapshot_refs[page] == 0 {
                        rejected = true;
                        break;
                    }
                }
                if !rejected {
                    return true;
                }
            }
            let Some(first_deferred) = deferred else {
                return false;
            };
            #[cfg(test)]
            PROJECTION_PREFIX_FALLBACKS.set(PROJECTION_PREFIX_FALLBACKS.get() + 1);
            fill_projection_prefixes(
                &scratch.available,
                &self.page_snapshot_refs,
                &mut scratch.free_prefix,
                &mut scratch.blocked_prefix,
            );
            for id in std::iter::once(first_deferred).chain(candidates) {
                let range = self
                    .snapshot_pages
                    .get(id.0 as usize)
                    .cloned()
                    .unwrap_or(0..0);
                if range.is_empty() {
                    return true;
                }
                let start = range.start as usize;
                let end = range.end as usize;
                let blocked = scratch.blocked_prefix[end] - scratch.blocked_prefix[start];
                let cost = (scratch.free_prefix[end] - scratch.free_prefix[start]) as usize;
                if blocked == 0 && cost <= budget {
                    return true;
                }
            }
            return false;
        }

        // select_snapshots reads protected_refs only in `!backing[p] && protected_refs[p] == 0`,
        // so the same blocked-page equivalence holds for snapshots >= 2 as well.
        let mut candidates = self.free_snapshots.clone();
        candidates.extend(scratch.retiring_snapshots.iter().copied());
        select_snapshots(
            &scratch.available,
            &self.page_snapshot_refs,
            &self.snapshot_pages,
            &candidates,
            pages,
            snapshots,
        )
        .is_some()
    }

    /// Retire cache entries for mandatory execution resources, preferring victims that
    /// can release usable KV pages under page pressure (`need_pages > 0`) while preserving
    /// reuse protection, demand recency, direct vs inherited pins, retirement fences, and
    /// heir notices.
    #[cfg(test)]
    pub(super) fn evict_for_pressure(
        &mut self,
        need_pages: usize,
        need_snapshots: usize,
        backing_pressure: bool,
    ) -> EvictionReport {
        let mut prefix_state = None;
        self.evict_for_pressure_cached(
            need_pages,
            need_snapshots,
            backing_pressure,
            &mut prefix_state,
        )
    }

    /// Single-victim variant of `evict_for_pressure` that reuses `self.freeable_prefix_scratch`
    /// and caches whether the prefix sum remains valid across iterations of a caller's
    /// eviction loop (`None` = rebuild, `Some(false)` = zero blocked snapshots,
    /// `Some(true)` = `self.freeable_prefix_scratch` holds the current prefix).
    pub(super) fn evict_for_pressure_cached(
        &mut self,
        need_pages: usize,
        need_snapshots: usize,
        backing_pressure: bool,
        prefix_state: &mut Option<bool>,
    ) -> EvictionReport {
        let page_pressure = !self.snapshot_pages.is_empty() && need_pages > 0 && backing_pressure;
        if !page_pressure {
            *prefix_state = None;
            return self.evict(EvictionTarget {
                pages: need_pages,
                snapshots: need_snapshots,
            });
        }
        let has_prefix = match *prefix_state {
            Some(has_prefix) => has_prefix,
            None => {
                let evictable_count = self.cache.evictable_snapshots(None, false, None).count();
                if evictable_count == 0 {
                    return EvictionReport::default();
                }
                let retiring: BTreeSet<SnapshotId> =
                    if self.cache.pending_retirement().is_empty() && self.retired.is_empty() {
                        BTreeSet::new()
                    } else {
                        self.cache
                            .pending_retirement()
                            .iter()
                            .map(|retirement| retirement.snapshot)
                            .chain(self.retired.iter().flat_map(|retirement| {
                                retirement.snapshots.iter().flatten().copied()
                            }))
                            .collect()
                    };
                let total_owned =
                    (self.limits.snapshots as usize).saturating_sub(self.free_snapshots.len());
                let scratch = self.freeable_prefix_scratch.get_mut();
                let built = fill_freeable_page_prefix(
                    scratch,
                    &self.snapshot_pages,
                    &self.page_snapshot_refs,
                    total_owned,
                    evictable_count,
                    self.cache.evictable_snapshots(None, false, None),
                    retiring.len(),
                    retiring.iter().copied(),
                );
                *prefix_state = Some(built);
                built
            }
        };
        let freeable_prefix =
            has_prefix.then_some(self.freeable_prefix_scratch.get_mut().as_slice());
        let Some((id, _)) = self.cache.eviction_candidate_with_priority(
            None,
            false,
            None,
            |node, role_preserving| {
                page_pressure_victim_priority(
                    &self.snapshot_pages,
                    freeable_prefix,
                    false,
                    node,
                    role_preserving,
                )
            },
        ) else {
            return EvictionReport::default();
        };
        // Retiring a leaf whose parent drops from 2 -> 1 children can make the parent newly
        // evictable, shrinking the set of blocked snapshot owners.
        if self.cache.checkpoint(id).is_ok_and(|node| {
            node.child_count() == 0
                && node
                    .parent()
                    .and_then(|parent| self.cache.checkpoint(parent).ok())
                    .is_some_and(|parent| parent.child_count() == 2)
        }) {
            *prefix_state = None;
        }
        let retired = self.cache.evict_checkpoint(id).unwrap();
        let mut report = EvictionReport::default();
        report.pages_scheduled += retired.pages.len();
        report.snapshots_scheduled += 1;
        report.retired.push(retired);
        self.record_evictions(&report);
        report
    }

    pub(super) fn release_page(&mut self, page: PageId) {
        let idx = page.0 as usize;
        if self.page_snapshot_refs.get(idx).copied().unwrap_or(0) == 0
            && self.page_elastic_refs.get(idx).copied().unwrap_or(0) == 0
        {
            self.free_pages.insert(page);
        }
    }

    pub(super) fn release_pages(&mut self, pages: impl IntoIterator<Item = PageId>) {
        for page in pages {
            self.release_page(page);
        }
    }

    pub(super) fn release_snapshot(&mut self, id: SnapshotId) {
        assert!(self.free_snapshots.insert(id), "snapshot released twice");
        if let Some(range) = self.snapshot_pages.get(id.0 as usize) {
            for page in range.clone() {
                let count = &mut self.page_snapshot_refs[page as usize];
                *count = count.checked_sub(1).expect("snapshot alias ownership");
                if *count == 0 {
                    self.stats.snapshot_backing_pages -= 1;
                    if self.page_elastic_refs[page as usize] == 0 {
                        assert!(self.free_pages.insert(PageId(page)));
                    }
                }
            }
        }
    }

    /// Configure static double-mapped elastic expert-cache bands before admission begins.
    ///
    /// Every band with `slot_end <= initial_active_slots` starts in [`elastic::BandState::ExpertsOwned`]
    /// and has its aliased KV page range refcounted and removed from `free_pages`.
    pub fn configure_elastic_bands(
        &mut self,
        bands: &[crate::execution::ElasticBandSpec],
        initial_active_slots: u32,
    ) -> Result<()> {
        if self.submitted != Fence(0)
            || self.slots.iter().any(|s| s.request.is_some())
            || !self.elastic_bands.is_empty()
        {
            return Err("elastic bands must be configured once before admission".into());
        }
        for band in bands {
            if band.slot_start >= band.slot_end
                || band.kv_pages.start > band.kv_pages.end
                || band.kv_pages.end > self.limits.pages
            {
                return Err("elastic band has invalid slot or KV page range".into());
            }
            for snap in &self.snapshot_pages {
                if !snap.is_empty()
                    && !band.kv_pages.is_empty()
                    && snap.start < band.kv_pages.end
                    && band.kv_pages.start < snap.end
                {
                    return Err("elastic band KV pages must not overlap snapshot alias pages".into());
                }
            }
        }
        let mut runtime = Vec::with_capacity(bands.len());
        for band in bands {
            let state = if band.slot_end <= initial_active_slots {
                elastic::BandState::ExpertsOwned
            } else {
                elastic::BandState::KvOwned
            };
            if state == elastic::BandState::ExpertsOwned {
                for page in band.kv_pages.clone() {
                    self.page_elastic_refs[page as usize] += 1;
                    self.free_pages.remove(&PageId(page));
                }
            }
            runtime.push(elastic::ElasticBandRuntime {
                band_id: band.band_id,
                slot_start: band.slot_start,
                slot_end: band.slot_end,
                kv_pages: band.kv_pages.clone(),
                state,
                draining_since_ns: None,
            });
        }
        self.elastic_bands = runtime;
        Ok(())
    }

    pub fn elastic_bands(&self) -> &[elastic::ElasticBandRuntime] {
        &self.elastic_bands
    }

    /// Flip an `ExpertsOwned` band to `KvOwned`, decrementing elastic refcounts and inserting
    /// newly-unreferenced pages into `free_pages`.
    pub fn unlock_elastic_band(&mut self, band_idx: usize) {
        let Some(band) = self.elastic_bands.get_mut(band_idx) else {
            return;
        };
        if band.state != elastic::BandState::ExpertsOwned {
            return;
        }
        let range = band.kv_pages.clone();
        band.state = elastic::BandState::KvOwned;
        band.draining_since_ns = None;
        for page in range {
            let refs = &mut self.page_elastic_refs[page as usize];
            *refs = refs.checked_sub(1).expect("elastic band refcount underflow");
            if *refs == 0 && self.page_snapshot_refs[page as usize] == 0 {
                self.free_pages.insert(PageId(page));
            }
        }
    }

    /// Begin draining a `KvOwned` band so it can be reclaimed for expert weights.
    /// Locks all pages in the band out of `free_pages` while preserving warm cached prefixes
    /// so the runtime can relocate them via GPU-to-GPU DtoD copy before falling back to eviction.
    pub fn begin_drain_elastic_band(&mut self, band_idx: usize, now_ns: u64) -> Result<()> {
        let Some(band) = self.elastic_bands.get_mut(band_idx) else {
            return Ok(());
        };
        if band.state != elastic::BandState::KvOwned {
            return Ok(());
        }
        let range = band.kv_pages.clone();
        band.state = elastic::BandState::DrainingForExperts;
        band.draining_since_ns = Some(now_ns);
        for page in range {
            self.page_elastic_refs[page as usize] += 1;
            self.free_pages.remove(&PageId(page));
        }
        Ok(())
    }

    /// Abort draining a `DrainingForExperts` band back to `KvOwned`, restoring ONLY pages that
    /// are no longer refcounted and not owned by any live request, checkpoint, ticket, or retirement.
    pub fn cancel_drain_elastic_band(&mut self, band_idx: usize) {
        let Some(band) = self.elastic_bands.get(band_idx) else {
            return;
        };
        if band.state != elastic::BandState::DrainingForExperts {
            return;
        }
        let range = band.kv_pages.clone();
        let occupied = self.band_occupied_bitmap(&range);
        let band = &mut self.elastic_bands[band_idx];
        band.state = elastic::BandState::KvOwned;
        band.draining_since_ns = None;
        for (offset, page) in range.clone().enumerate() {
            let refs = &mut self.page_elastic_refs[page as usize];
            *refs = refs.checked_sub(1).expect("elastic band refcount underflow");
            if *refs == 0 && self.page_snapshot_refs[page as usize] == 0 && !occupied[offset] {
                self.free_pages.insert(PageId(page));
            }
        }
    }

    /// Complete draining a `DrainingForExperts` band once all KV pages in it have drained and fenced.
    pub fn finish_drain_elastic_band(&mut self, band_idx: usize) -> Result<()> {
        let Some(band) = self.elastic_bands.get(band_idx) else {
            return Err("elastic band index out of range".into());
        };
        if band.state != elastic::BandState::DrainingForExperts {
            return Err("elastic band is not draining".into());
        }
        if self.band_occupied_pages(band_idx) != 0 {
            return Err("cannot finalize elastic band while KV pages remain occupied".into());
        }
        let band = &mut self.elastic_bands[band_idx];
        band.state = elastic::BandState::ExpertsOwned;
        band.draining_since_ns = None;
        Ok(())
    }

    /// True if any free page strictly below `page_limit` is currently available.
    pub fn has_free_page_below(&self, page_limit: u32) -> bool {
        self.free_pages
            .first()
            .is_some_and(|page| page.0 < page_limit)
    }

    /// True if `band_idx` is draining, has at least one lower free page available, and has
    /// at least one relocatable page held by an active request with in-flight GPU work
    /// (`pending != 0`). Used to briefly pause new submissions under 2-deep pipelining so
    /// in-flight steps drain and relocation can proceed without starvation.
    pub fn band_has_inflight_relocatable(&self, band_idx: usize) -> bool {
        let Some(band) = self.elastic_bands.get(band_idx) else {
            return false;
        };
        if band.state != elastic::BandState::DrainingForExperts || band.kv_pages.is_empty() {
            return false;
        }
        let range = band.kv_pages.clone();
        if !self.has_free_page_below(range.start) {
            return false;
        }
        let mut has_inflight_shared = false;
        for slot in &self.slots {
            let Some(request) = &slot.request else {
                continue;
            };
            if request.pending == 0 {
                continue;
            }
            if request
                .reserved_pages
                .iter()
                .chain(&request.private_pages)
                .any(|page| range.contains(&page.0))
            {
                return true;
            }
            if request.shared_pages.iter().any(|page| range.contains(&page.0)) {
                has_inflight_shared = true;
            }
        }
        if !has_inflight_shared {
            return false;
        }
        let relocatable_cache: HashSet<PageId> = self
            .cache
            .relocatable_pages_in_range(range)
            .into_iter()
            .collect();
        if relocatable_cache.is_empty() {
            return false;
        }
        self.slots.iter().any(|slot| {
            slot.request.as_ref().is_some_and(|request| {
                request.pending != 0
                    && request
                        .shared_pages
                        .iter()
                        .any(|page| relocatable_cache.contains(page))
            })
        })
    }

    /// Plan GPU-to-GPU KV page relocations and unwritten reserved-page swaps out of a
    /// `DrainingForExperts` band into lower free pages (`< band.kv_pages.start`).
    ///
    /// Priority order:
    /// 1. Active requests' unwritten `reserved_pages` (zero GPU copy).
    /// 2. Active requests' written `private_pages` (preserves live sessions with zero preemption).
    /// 3. Relocatable cached prefix pages (preserves both warm prefixes and active `shared_pages`).
    pub fn plan_relocate_elastic_band(
        &self,
        band_idx: usize,
    ) -> Result<elastic::ElasticRelocationPlan> {
        let Some(band) = self.elastic_bands.get(band_idx) else {
            return Ok(elastic::ElasticRelocationPlan::empty(band_idx));
        };
        if band.state != elastic::BandState::DrainingForExperts || band.kv_pages.is_empty() {
            return Ok(elastic::ElasticRelocationPlan::empty(band_idx));
        }
        let range = band.kv_pages.clone();
        // Lowest free pages first; every page in `free_pages` has zero elastic/snapshot refs
        // and no live request, cache, ticket, or pending-retirement owner.
        let mut lower_free = self
            .free_pages
            .iter()
            .copied()
            .take_while(|page| page.0 < range.start);

        let mut blocked_pages: HashSet<PageId> = HashSet::new();
        for retired in &self.retired {
            blocked_pages.extend(retired.pages.iter().copied());
        }
        for ticket in self.tickets.values() {
            blocked_pages.extend(ticket.pages.iter().copied());
        }
        for retired in self.cache.pending_retirement() {
            blocked_pages.extend(retired.pages.iter().copied());
        }
        for slot in &self.slots {
            if let Some(request) = &slot.request
                && request.pending != 0
            {
                blocked_pages.extend(
                    request
                        .shared_pages
                        .iter()
                        .chain(&request.private_pages)
                        .chain(&request.reserved_pages)
                        .copied(),
                );
            }
        }

        let mut plan = elastic::ElasticRelocationPlan::empty(band_idx);
        let mut seen_copy_src: HashSet<PageId> = HashSet::new();

        // Priority 1: Active requests' unwritten `reserved_pages` (free, zero DtoD copy).
        for (slot_idx, slot) in self.slots.iter().enumerate() {
            let Some(request) = &slot.request else {
                continue;
            };
            if request.pending != 0 {
                continue;
            }
            let mut swaps = Vec::new();
            for (vec_idx, &src) in request.reserved_pages.iter().enumerate() {
                if !range.contains(&src.0) || blocked_pages.contains(&src) {
                    continue;
                }
                let Some(dst) = lower_free.next() else {
                    break;
                };
                swaps.push((vec_idx, src, dst));
            }
            if !swaps.is_empty() {
                plan.reserved_swaps.push((slot_idx, swaps));
            }
        }

        // Priority 2: Active requests' written `private_pages` (zero preemption).
        for (slot_idx, slot) in self.slots.iter().enumerate() {
            let Some(request) = &slot.request else {
                continue;
            };
            if request.pending != 0 {
                continue;
            }
            let mut remaps = Vec::new();
            for (vec_idx, &src) in request.private_pages.iter().enumerate() {
                if !range.contains(&src.0) || blocked_pages.contains(&src) {
                    continue;
                }
                if !seen_copy_src.insert(src) {
                    continue;
                }
                let Some(dst) = lower_free.next() else {
                    seen_copy_src.remove(&src);
                    break;
                };
                plan.copies.push((src.0, dst.0));
                remaps.push((vec_idx, src, dst));
            }
            if !remaps.is_empty() {
                plan.private_remaps.push((slot_idx, remaps));
            }
        }

        // Priority 3: Cached prefix pages (warm prefixes and active requests' `shared_pages`).
        for src in self.cache.relocatable_pages_in_range(range.clone()) {
            if blocked_pages.contains(&src) || !seen_copy_src.insert(src) {
                continue;
            }
            let Some(dst) = lower_free.next() else {
                seen_copy_src.remove(&src);
                break;
            };
            plan.copies.push((src.0, dst.0));
            plan.cache_remap.insert(src, dst);
        }

        Ok(plan)
    }

    /// Atomically commit a planned elastic KV relocation after GPU DtoD copies synchronize.
    ///
    /// Returns the deduplicated list of active request slot indices whose page-table rows
    /// must be invalidated for full re-upload on their next step.
    pub fn commit_relocate_elastic_band(
        &mut self,
        plan: elastic::ElasticRelocationPlan,
    ) -> Result<Vec<usize>> {
        if plan.is_empty() {
            return Ok(Vec::new());
        }
        let Some(band) = self.elastic_bands.get(plan.band_idx) else {
            return Err("elastic relocation band index out of range".into());
        };
        if band.state != elastic::BandState::DrainingForExperts {
            return Err("cannot commit relocation for an elastic band that is not draining".into());
        }
        let range = band.kv_pages.clone();

        let mut dst_pages: Vec<PageId> =
            Vec::with_capacity(plan.copies.len() + plan.reserved_swaps.len());
        let mut seen_dst: HashSet<PageId> = HashSet::new();
        for &(_, dst) in &plan.copies {
            let page = PageId(dst);
            if dst >= range.start || !seen_dst.insert(page) || !self.free_pages.contains(&page) {
                return Err(
                    "relocation destination page is no longer free below the draining band".into(),
                );
            }
            dst_pages.push(page);
        }
        for (slot_idx, swaps) in &plan.reserved_swaps {
            let Some(request) = self.slots.get(*slot_idx).and_then(|s| s.request.as_ref()) else {
                return Err("relocation target request slot is no longer active".into());
            };
            if request.pending != 0 {
                return Err("cannot commit relocation for a request with in-flight GPU work".into());
            }
            for &(vec_idx, src, dst) in swaps {
                if request.reserved_pages.get(vec_idx).copied() != Some(src) {
                    return Err("relocation reserved page changed before commit".into());
                }
                if dst.0 >= range.start
                    || !seen_dst.insert(dst)
                    || !self.free_pages.contains(&dst)
                {
                    return Err("relocation swap destination page is no longer free".into());
                }
                dst_pages.push(dst);
            }
        }
        for (slot_idx, remaps) in &plan.private_remaps {
            let Some(request) = self.slots.get(*slot_idx).and_then(|s| s.request.as_ref()) else {
                return Err("relocation target request slot is no longer active".into());
            };
            if request.pending != 0 {
                return Err("cannot commit relocation for a request with in-flight GPU work".into());
            }
            for &(vec_idx, src, _dst) in remaps {
                if request.private_pages.get(vec_idx).copied() != Some(src) {
                    return Err("relocation private page changed before commit".into());
                }
            }
        }

        if !plan.cache_remap.is_empty() {
            self.cache.remap_pages(&plan.cache_remap)?;
        }

        // Remove chosen lower destination pages from `free_pages`. Vacated `src` pages remain
        // excluded because `band` is in `DrainingForExperts` (`page_elastic_refs >= 1`).
        for dst in dst_pages {
            let removed = self.free_pages.remove(&dst);
            debug_assert!(removed, "validated destination page must remain in free_pages");
        }

        let mut affected = BTreeSet::new();
        if !plan.cache_remap.is_empty() {
            for (slot_idx, slot) in self.slots.iter_mut().enumerate() {
                let Some(request) = slot.request.as_mut() else {
                    continue;
                };
                let mut touched = false;
                for page in &mut request.shared_pages {
                    if let Some(&dst) = plan.cache_remap.get(page) {
                        *page = dst;
                        touched = true;
                    }
                }
                if touched {
                    affected.insert(slot_idx);
                }
            }
        }
        for (slot_idx, remaps) in plan.private_remaps {
            let request = self.slots[slot_idx]
                .request
                .as_mut()
                .expect("validated active slot");
            for (vec_idx, _src, dst) in remaps {
                request.private_pages[vec_idx] = dst;
            }
            affected.insert(slot_idx);
        }
        for (slot_idx, swaps) in plan.reserved_swaps {
            let request = self.slots[slot_idx]
                .request
                .as_mut()
                .expect("validated active slot");
            for (vec_idx, _src, dst) in swaps {
                request.reserved_pages[vec_idx] = dst;
            }
            affected.insert(slot_idx);
        }

        Ok(affected.into_iter().collect())
    }

    /// Evict unpinned cached checkpoints overlapping `band_idx` and rebind any unwritten
    /// `reserved_pages` of idle active requests out of the draining band into lower free pages.
    /// Returns `(evicted_checkpoints, affected_slots_for_page_table_invalidation)`.
    pub fn evict_band_cache_pages(&mut self, band_idx: usize) -> Result<(usize, Vec<usize>)> {
        let Some(band) = self.elastic_bands.get(band_idx) else {
            return Ok((0, Vec::new()));
        };
        let range = band.kv_pages.clone();
        let report = self.cache.evict_overlapping_pages(range.clone());
        let evicted = report.retired.len();
        if evicted != 0 {
            self.record_evictions(&report);
            self.stats.snapshot_evictions += evicted as u64;
            let update = self.cache.advance_completed(self.completed)?;
            self.apply_completion(update);
        }
        // Swap unwritten reserved_pages out of the draining band into lower free pages (zero preemption!).
        let mut swapped_slots = Vec::new();
        for (slot_idx, slot) in self.slots.iter_mut().enumerate() {
            let Some(request) = slot.request.as_mut() else {
                continue;
            };
            if request.pending != 0 {
                continue;
            }
            let mut touched = false;
            for page in &mut request.reserved_pages {
                if range.contains(&page.0) {
                    if let Some(&lower) = self.free_pages.first()
                        && lower.0 < range.start
                    {
                        let lower = self.free_pages.pop_first().unwrap();
                        *page = lower;
                        touched = true;
                    } else {
                        break;
                    }
                }
            }
            if touched {
                swapped_slots.push(slot_idx);
            }
        }
        Ok((evicted, swapped_slots))
    }

    fn band_occupied_bitmap(&self, range: &std::ops::Range<u32>) -> Vec<bool> {
        let len = range.len();
        let mut occupied = vec![false; len];
        if len == 0 {
            return occupied;
        }
        let start = range.start;
        let mark = |occupied: &mut [bool], page: PageId| {
            if range.contains(&page.0) {
                occupied[(page.0 - start) as usize] = true;
            }
        };
        for page in self.cache.owned_pages_in_range(range.clone()) {
            mark(&mut occupied, page);
        }
        for slot in &self.slots {
            if let Some(request) = &slot.request {
                for &page in request
                    .shared_pages
                    .iter()
                    .chain(&request.private_pages)
                    .chain(&request.reserved_pages)
                {
                    mark(&mut occupied, page);
                }
            }
        }
        for retired in &self.retired {
            for &page in &retired.pages {
                mark(&mut occupied, page);
            }
        }
        for ticket in self.tickets.values() {
            for &page in &ticket.pages {
                mark(&mut occupied, page);
            }
        }
        for (offset, page) in range.clone().enumerate() {
            if self.page_snapshot_refs[page as usize] != 0 {
                occupied[offset] = true;
            }
        }
        occupied
    }

    /// Count distinct KV pages in `band_idx` still held by active requests, checkpoints,
    /// pending retirements, inbound tickets, or snapshot aliases.
    pub fn band_occupied_pages(&self, band_idx: usize) -> usize {
        let Some(band) = self.elastic_bands.get(band_idx) else {
            return 0;
        };
        self.band_occupied_bitmap(&band.kv_pages)
            .into_iter()
            .filter(|&used| used)
            .count()
    }

    pub fn band_total_pages(&self, band_idx: usize) -> usize {
        self.elastic_bands
            .get(band_idx)
            .map_or(0, |band| band.kv_pages.len())
    }

    /// Preempt straggler decode requests holding written KV pages inside a draining band so the
    /// runtime can park and readmit them onto lower free pages (skipping terminal GPU snapshot
    /// capture inside the draining band).
    pub fn evict_straggler_requests_in_band(&mut self, band_idx: usize) -> Result<usize> {
        let Some(band) = self.elastic_bands.get(band_idx) else {
            return Ok(0);
        };
        if band.state != elastic::BandState::DrainingForExperts {
            return Ok(0);
        }
        let range = band.kv_pages.clone();
        let victims: Vec<RequestHandle> = self
            .slots
            .iter()
            .filter_map(|slot| slot.request.as_ref())
            .filter(|request| {
                request.phase == RequestPhase::Decode
                    && request.growable_output
                    && !request.preempted
                    && request.pending == 0
                    && request
                        .private_pages
                        .iter()
                        .chain(&request.shared_pages)
                        .chain(&request.reserved_pages)
                        .any(|page| range.contains(&page.0))
            })
            .map(|request| request.handle)
            .collect();
        let mut evicted = 0usize;
        for handle in victims {
            let request = self.request_mut(handle)?;
            request.preempted = true;
            request.phase = RequestPhase::Finishing;
            let unused = std::mem::take(&mut request.reserved_pages);
            self.release_pages(unused);
            self.stats.preemptions += 1;
            evicted += 1;
        }
        Ok(evicted)
    }

    /// Snapshot active requests' KV and waiting-prefill demand for [`elastic::ElasticGoodputController`].
    pub fn active_kv_demand(&self) -> (usize, u64, u64, u64) {
        let page_tokens = self.capabilities.page_tokens as u64;
        let mut active_count = 0usize;
        let mut total_kv_tokens = 0u64;
        let mut max_request_kv_tokens = 0u64;
        let mut waiting_prefill_tokens = 0u64;
        for slot in &self.slots {
            let Some(request) = &slot.request else {
                continue;
            };
            active_count += 1;
            let req_pages =
                (request.shared_pages.len() + request.private_pages.len() + request.reserved_pages.len())
                    as u64;
            let req_kv = req_pages
                .saturating_mul(page_tokens)
                .max(request.prompt_tokens as u64 + u64::from(request.generated_tokens));
            total_kv_tokens = total_kv_tokens.saturating_add(req_kv);
            max_request_kv_tokens = max_request_kv_tokens.max(req_kv);
            let remaining_prefill = (request.prompt_tokens as u64).saturating_sub(request.consumed_tokens);
            waiting_prefill_tokens = waiting_prefill_tokens.saturating_add(remaining_prefill);
        }
        (
            active_count,
            total_kv_tokens,
            max_request_kv_tokens,
            waiting_prefill_tokens,
        )
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    fn capture_rank() -> crate::cache::RetentionRank {
        crate::cache::RetentionRank { use_epoch: 2, role: crate::cache::RetentionRole::Message, consumed_tokens: 2 }
    }

    #[test]
    fn snapshot_selection_minimizes_newly_excluded_pages_before_id() {
        let mut s = super::super::tests::scheduler(1, 4, 2);
        s.share_snapshot_pages(&[0..3, 2..3]).unwrap();
        assert_eq!(s.reserve_snapshot(1), Some(SnapshotId(1)));
        assert_eq!(s.free_page_count(), 3);
    }

    #[test]
    fn joint_snapshot_quote_checks_union_cost_without_evicting_impossible_pairs() {
        let mut s = super::super::tests::scheduler(1, 4, 2);
        s.share_snapshot_pages(&[0..3, 1..4]).unwrap();
        assert!(s.projected_fits_after(&Reclaimable::default(), 1, 1));
        assert!(!s.projected_fits_after(&Reclaimable::default(), 1, 2));
        assert!(s.quote_snapshots(2, 1, capture_rank()).is_none());
        assert_eq!(s.free_page_count(), 4);
        assert_eq!(s.free_snapshot_count(), 2);
    }

    #[test]
    fn impossible_quote_preserves_removable_checkpoints_and_aliases() {
        let mut s = super::super::tests::scheduler(1, 4, 2);
        s.share_snapshot_pages(&[0..2, 2..4]).unwrap();
        let a = s.reserve_snapshot(0).unwrap();
        let b = s.reserve_snapshot(0).unwrap();
        let mut history = PrefixHistory::new([9; 32]);
        history.append(&[1, 2], &[]).unwrap();
        let mut parent = None;
        for (endpoint, snapshot) in [(1, a), (2, b)] {
            parent = Some(s.cache.publish(&history, &Publication {
                parent, consumed_tokens: endpoint, tail_pages: Vec::new(),
                snapshot: StateSnapshot { id: snapshot, consumed_tokens: endpoint }, ready_after: Fence(0),
            }).unwrap().id());
        }
        assert!(s.quote_snapshots(2, 1, capture_rank()).is_none());
        assert_eq!(s.cache.stats().published_checkpoints, 2);
        assert_eq!(s.free_page_count(), 0);
        assert_eq!(s.stats().snapshot_backing_pages, 4);
    }

    #[test]
    fn large_future_capture_witness_reserves_only_the_immediate_pair() {
        let mut s = super::super::tests::scheduler(1, 64, 64);
        s.share_snapshot_pages(&(0..64).map(|page| page..page + 1).collect::<Vec<_>>()).unwrap();
        let quote = s.quote_snapshots_preserving(2, 20, 44, capture_rank()).unwrap();
        assert_eq!(quote.snapshots, [SnapshotId(0), SnapshotId(1)]);
        assert_eq!(quote.witness.len(), 20);
        assert_eq!(s.apply_snapshot_quote(&quote).unwrap(), Some(vec![SnapshotId(0), SnapshotId(1)]));
        assert_eq!(s.free_page_count(), 62);
        assert_eq!(s.free_snapshot_count(), 62);
    }

    #[test]
    fn future_capture_witness_does_not_evict_checkpoints_needed_only_by_future_rows() {
        let mut s = super::super::tests::scheduler(1, 4, 3);
        let snapshot = SnapshotId(2);
        s.reserve_snapshot_id(snapshot);
        let mut history = PrefixHistory::new([9; 32]);
        history.append(&[1], &[]).unwrap();
        let id = s.cache.publish(&history, &Publication {
            parent: None, consumed_tokens: 1, tail_pages: Vec::new(),
            snapshot: StateSnapshot { id: snapshot, consumed_tokens: 1 }, ready_after: Fence(0),
        }).unwrap().id();
        let quote = s.quote_snapshots_preserving(2, 3, 4, capture_rank()).unwrap();
        assert_eq!(quote.snapshots, [SnapshotId(0), SnapshotId(1)]);
        assert!(quote.victims.is_empty());
        s.apply_snapshot_quote(&quote).unwrap().unwrap();
        assert!(s.cache.checkpoint(id).is_ok());
        assert_eq!(s.stats().snapshot_evictions, 0);
    }

    #[test]
    fn future_capture_witness_is_revalidated_before_any_current_eviction() {
        let mut s = super::super::tests::scheduler(1, 4, 3);
        let snapshot = SnapshotId(2);
        s.reserve_snapshot_id(snapshot);
        let mut history = PrefixHistory::new([9; 32]);
        history.append(&[1], &[]).unwrap();
        let id = s.cache.publish(&history, &Publication {
            parent: None, consumed_tokens: 1, tail_pages: Vec::new(),
            snapshot: StateSnapshot { id: snapshot, consumed_tokens: 1 }, ready_after: Fence(0),
        }).unwrap().id();
        let quote = s.quote_snapshots_preserving(1, 3, 4, capture_rank()).unwrap();
        s.cache.pin(id).unwrap();
        assert!(s.apply_snapshot_quote(&quote).unwrap().is_none());
        assert_eq!(s.free_snapshot_count(), 2);
        assert!(s.cache.checkpoint(id).is_ok());
    }

    #[test]
    fn optional_quote_revalidates_live_decode_headroom_before_reserving_aliases() {
        let mut s = super::super::tests::scheduler(1, 4, 1);
        s.share_snapshot_pages(&[3..4]).unwrap();
        let mut admission = super::super::tests::spec(60, 400);
        admission.growable_output = true;
        let handle = s.admit(admission).unwrap();
        let quote = s.quote_snapshots(1, 0, capture_rank()).unwrap();
        let request = s.request_mut(handle).unwrap();
        request.phase = RequestPhase::Decode;
        request.scheduled_consumed = 191;
        assert!(s.apply_snapshot_quote(&quote).unwrap().is_none());
        assert_eq!(s.free_page_count(), 2);
        assert_eq!(s.free_snapshot_count(), 1);
        assert_eq!(s.stats().snapshot_backing_pages, 0);
    }

    #[test]
    fn joint_quote_reserves_overlapping_rows_and_rejects_stale_ownership() {
        let mut s = super::super::tests::scheduler(1, 4, 3);
        s.share_snapshot_pages(&[0..3, 2..3, 2..3]).unwrap();
        let quote = s.quote_snapshots(2, 3, capture_rank()).unwrap();
        assert_eq!(quote.snapshots, [SnapshotId(1), SnapshotId(2)]);
        assert_eq!(s.apply_snapshot_quote(&quote).unwrap().unwrap(), quote.snapshots);
        assert_eq!(s.free_page_count(), 3);
        assert!(s.apply_snapshot_quote(&quote).unwrap().is_none());
        s.release_snapshot(SnapshotId(1));
        assert_eq!(s.free_page_count(), 3);
        s.release_snapshot(SnapshotId(2));
        assert_eq!(s.free_page_count(), 4);
    }

    #[test]
    fn optional_quote_cannot_wait_for_gpu_reads_or_replace_higher_demand_rank() {
        for (use_epoch, fence) in [(1, Fence(3)), (3, Fence(0)), (1, Fence(0))] {
            let mut s = super::super::tests::scheduler(1, 4, 1);
            let snapshot = s.reserve_snapshot(0).unwrap();
            let mut history = PrefixHistory::new([9; 32]);
            history.append(&[1], &[]).unwrap();
            let id = s.cache.publish_with_retention(&history, &Publication {
                parent: None, consumed_tokens: 1, tail_pages: Vec::new(),
                snapshot: StateSnapshot { id: snapshot, consumed_tokens: 1 }, ready_after: Fence(0),
            }, crate::cache::RetentionRole::Endpoint, use_epoch).unwrap().id();
            s.cache.mark_used(id, fence).unwrap();
            let quote = s.quote_snapshots(1, 4, capture_rank());
            if use_epoch == 1 && fence == Fence(0) {
                let quote = quote.unwrap();
                assert!(s.cache.checkpoint(id).is_ok());
                s.cache.pin(id).unwrap();
                assert!(s.apply_snapshot_quote(&quote).unwrap().is_none());
                assert!(s.cache.checkpoint(id).is_ok());
                s.cache.unpin(id).unwrap();
                assert_eq!(s.apply_snapshot_quote(&quote).unwrap(), Some(vec![snapshot]));
                assert!(s.cache.checkpoint(id).is_err());
            } else {
                assert!(quote.is_none());
                assert!(s.cache.checkpoint(id).is_ok());
            }
        }
    }

    #[test]
    fn all_two_snapshot_alias_layouts_preserve_page_ownership_and_reservation_budget() {
        fn check(s: &RequestScheduler, ranges: &[std::ops::Range<u32>; 2], live: &[bool; 2]) {
            let refs: Vec<_> = (0..4)
                .map(|page| (0..2).filter(|&id| live[id] && ranges[id].contains(&page)).count())
                .collect();
            for (page, &count) in refs.iter().enumerate() {
                assert_eq!(s.page_snapshot_refs[page] as usize, count);
                assert_eq!(s.free_pages.contains(&PageId(page as u32)), count == 0);
            }
            assert_eq!(s.stats().snapshot_backing_pages as usize,
                refs.iter().filter(|&&count| count != 0).count());
            for (id, &allocated) in live.iter().enumerate() {
                assert_eq!(s.free_snapshots.contains(&SnapshotId(id as u32)), !allocated);
            }
        }

        fn reserve(s: &mut RequestScheduler, ranges: &[std::ops::Range<u32>; 2],
                   live: &mut [bool; 2], keep: usize) {
            let eligible: Vec<_> = (0..2).filter(|&id| {
                !live[id] && (0..4).filter(|page| {
                    !ranges[id].contains(page)
                        && !(0..2).any(|owner| live[owner] && ranges[owner].contains(page))
                }).count() >= keep
            }).collect();
            match s.reserve_snapshot(keep) {
                Some(id) => {
                    assert!(eligible.contains(&(id.0 as usize)));
                    live[id.0 as usize] = true;
                    assert!(s.free_page_count() >= keep);
                }
                None => assert!(eligible.is_empty()),
            }
            check(s, ranges, live);
        }

        let ranges: Vec<_> = (0..=4).flat_map(|start| (start..=4).map(move |end| start..end)).collect();
        for a in &ranges {
            for b in &ranges {
                let aliases = [a.clone(), b.clone()];
                for first_keep in 0..=5 {
                    for second_keep in 0..=5 {
                        for release_first in 0..2 {
                            let mut s = super::super::tests::scheduler(1, 4, 2);
                            s.share_snapshot_pages(&aliases).unwrap();
                            let mut live = [false; 2];
                            reserve(&mut s, &aliases, &mut live, first_keep);
                            reserve(&mut s, &aliases, &mut live, second_keep);
                            if live[release_first] {
                                s.release_snapshot(SnapshotId(release_first as u32));
                                live[release_first] = false;
                                check(&s, &aliases, &live);
                            }
                            reserve(&mut s, &aliases, &mut live, first_keep);
                            for id in [1 - release_first, release_first] {
                                if live[id] {
                                    s.release_snapshot(SnapshotId(id as u32));
                                    live[id] = false;
                                    check(&s, &aliases, &live);
                                }
                            }
                            assert_eq!(s.free_page_count(), 4);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn snapshots_in_execution_alignment_padding_do_not_exclude_pages() {
        let mut s = super::super::tests::scheduler(1, 16, 1);
        s.share_snapshot_pages(&[0..0]).unwrap();
        let snapshot = s.reserve_snapshot(16).unwrap();
        assert_eq!(s.free_page_count(), 16);
        assert_eq!(s.stats().snapshot_backing_pages, 0);
        s.release_snapshot(snapshot);
        assert_eq!(s.free_page_count(), 16);
    }

    #[test]
    fn overlapping_snapshot_aliases_release_pages_only_after_the_last_owner() {
        let mut s = super::super::tests::scheduler(2, 16, 2);
        s.share_snapshot_pages(&[8..12, 10..14]).unwrap();
        let a = s.reserve_snapshot(0).unwrap();
        let b = s.reserve_snapshot(0).unwrap();
        assert_eq!(s.free_page_count(), 10);
        assert_eq!(s.stats().snapshot_backing_pages, 6);
        s.release_snapshot(a);
        assert_eq!(s.free_page_count(), 12);
        assert_eq!(s.stats().snapshot_backing_pages, 4);
        assert!(!s.free_pages.contains(&PageId(10)));
        s.release_snapshot(b);
        assert_eq!(s.free_page_count(), 16);
        assert_eq!(s.stats().snapshot_backing_pages, 0);
    }

    #[test]
    fn request_page_reservations_exclude_snapshot_aliases() {
        let mut s = super::super::tests::scheduler(2, 16, 2);
        s.share_snapshot_pages(&[0..8, 8..16]).unwrap();
        let handle = s.admit(super::super::tests::spec(64 * 12, 1)).unwrap();
        assert_eq!(s.free_snapshot_count(), 2);
        assert!(s.reserve_snapshot(0).is_none());
        s.cancel(handle).unwrap();
        assert!(s.reserve_snapshot(8).is_some());
        assert!(s.reserve_snapshot(1).is_none());
    }

    #[test]
    fn cancellation_keeps_snapshot_backing_until_the_last_gpu_fence() {
        let mut s = super::super::tests::scheduler(1, 16, 1);
        s.share_snapshot_pages(&[8..16]).unwrap();
        let handle = s.admit(super::super::tests::spec(64, 1)).unwrap();
        let snapshot = s.reserve_snapshot(0).unwrap();
        s.request_mut(handle).unwrap().terminal_snapshot = Some(snapshot);
        let step = s.plan().unwrap();
        s.commit(&step, Fence(1)).unwrap();
        s.cancel(handle).unwrap();
        assert_eq!(s.stats().snapshot_backing_pages, 8);
        assert!(s.reserve_snapshot(0).is_none());
        s.complete(
            Fence(1),
            &vec![CompletionRecord::default(); REQUEST_LANES],
            Default::default(),
        )
        .unwrap();
        assert_eq!(s.stats().snapshot_backing_pages, 0);
        assert_eq!(s.free_page_count(), 16);
        assert_eq!(s.free_snapshot_count(), 1);
    }
    #[test]
    fn page_pressure_compacts_aliases_with_free_snapshot_ids_and_preserves_fences() {
        for delayed in [false, true] {
            let mut s = super::super::tests::scheduler(2, 16, 4);
            s.share_snapshot_pages(&[8..12, 10..14, 0..0, 0..0])
                .unwrap();
            let mut history = PrefixHistory::new([9; 32]);
            history.append(&(0..128).collect::<Vec<_>>(), &[]).unwrap();
            let (a, b) = (SnapshotId(0), SnapshotId(1));
            s.reserve_snapshot_id(a);
            s.reserve_snapshot_id(b);
            let mut parent = None;
            for (endpoint, page, snapshot) in [(64, 0, a), (128, 1, b)] {
                s.free_pages.remove(&PageId(page));
                parent = Some(
                    s.cache
                        .publish(
                            &history,
                            &Publication {
                                parent,
                                consumed_tokens: endpoint,
                                tail_pages: vec![PageId(page)],
                                snapshot: StateSnapshot {
                                    id: snapshot,
                                    consumed_tokens: endpoint,
                                },
                                ready_after: Fence(0),
                            },
                        )
                        .unwrap()
                        .id(),
                );
            }
            let child = parent.unwrap();
            s.cache.pin(child).unwrap();
            if delayed {
                s.cache.mark_used(child, Fence(7)).unwrap();
            }
            let held = std::mem::take(&mut s.free_pages);
            assert_eq!(s.free_snapshot_count(), 2);
            let mut admission = super::super::tests::spec(64, 1);
            admission.prompt.fill(99);
            let result = s.admit(admission);
            if delayed {
                assert!(result.is_err());
                assert_eq!(s.free_page_count(), 0);
                assert_eq!(s.pending_page_count(), 2);
                assert_eq!(s.stats().snapshot_backing_pages, 6);
                let update = s.cache.advance_completed(Fence(7)).unwrap();
                s.apply_completion(update);
            } else {
                s.cancel(result.unwrap()).unwrap();
            }
            assert_eq!(s.free_page_count(), 2);
            assert_eq!(s.stats().snapshot_backing_pages, 4);
            assert_eq!(s.page_snapshot_refs[10], 1);
            assert_eq!(s.cache.page_chain(child).unwrap(), [PageId(0), PageId(1)]);
            s.free_pages.extend(held);
        }
    }

    #[test]
    fn decoder_growth_waits_for_pending_alias_reclamation() {
        let mut s = super::super::tests::scheduler(1, 16, 4);
        s.share_snapshot_pages(&[8..12, 10..14, 0..0, 0..0])
            .unwrap();
        let mut spec = super::super::tests::spec(60, 400);
        spec.growable_output = true;
        let handle = s.admit(spec).unwrap();
        let request = s.request_mut(handle).unwrap();
        request.phase = RequestPhase::Decode;
        request.scheduled_consumed = 127;
        let mut history = PrefixHistory::new([9; 32]);
        history.append(&vec![7; 128], &[]).unwrap();
        let (a, b) = (SnapshotId(0), SnapshotId(1));
        s.reserve_snapshot_id(a);
        s.reserve_snapshot_id(b);
        let mut parent = None;
        for (endpoint, page, snapshot) in [(64, 2, a), (128, 3, b)] {
            s.free_pages.remove(&PageId(page));
            parent = Some(
                s.cache
                    .publish(
                        &history,
                        &Publication {
                            parent,
                            consumed_tokens: endpoint,
                            tail_pages: vec![PageId(page)],
                            snapshot: StateSnapshot {
                                id: snapshot,
                                consumed_tokens: endpoint,
                            },
                            ready_after: Fence(0),
                        },
                    )
                    .unwrap()
                    .id(),
            );
        }
        let child = parent.unwrap();
        s.cache.pin(child).unwrap();
        s.cache.mark_used(child, Fence(7)).unwrap();
        let held = std::mem::take(&mut s.free_pages);
        s.refill_reservations().unwrap();
        assert_eq!(s.stats().preemptions, 0);
        assert!(!s.fits_next_rounds(s.request(handle).unwrap()));
        assert_eq!(s.free_page_count(), 0);
        assert_eq!(s.pending_page_count(), 2);
        let update = s.cache.advance_completed(Fence(7)).unwrap();
        s.apply_completion(update);
        s.refill_reservations().unwrap();
        assert!(s.fits_next_rounds(s.request(handle).unwrap()));
        assert_eq!(s.stats().preemptions, 0);
        s.free_pages.extend(held);
    }

    // ------------------------------------------------------------ quote parity
    //
    // Independent implementations of the selection and quote rules, written in the direct
    // form: clone the free-page set, ask it about every page id, and enumerate candidate
    // subsets. The tests below compare the scheduler's results against these, because
    // `apply_snapshot_quote` re-quotes a stored quote and compares it, so agreement with
    // the selection rule is a runtime contract, not only a test convenience.

    fn reference_select(
        backing: &[bool],
        protected_refs: &[u32],
        ranges: &[std::ops::Range<u32>],
        candidates: &BTreeSet<SnapshotId>,
        keep_pages: usize,
        count: usize,
    ) -> Option<Vec<SnapshotId>> {
        let available = backing.iter().filter(|free| **free).count();
        if available < keep_pages {
            return None;
        }
        if count == 0 {
            return Some(Vec::new());
        }
        let candidates: Vec<_> = candidates
            .iter()
            .copied()
            .filter_map(|id| {
                let mut cost = Vec::new();
                if let Some(range) = ranges.get(id.0 as usize) {
                    for page in range.clone() {
                        if backing[page as usize] {
                            cost.push(page as usize);
                        } else if protected_refs[page as usize] == 0 {
                            return None;
                        }
                    }
                }
                Some((id, cost))
            })
            .collect();
        if count > 2 {
            let mut selected = BTreeSet::<SnapshotId>::new();
            let mut excluded = BTreeSet::<usize>::new();
            for _ in 0..count {
                let (id, pages) = candidates
                    .iter()
                    .filter(|(id, _)| !selected.contains(id))
                    .min_by_key(|(id, pages)| {
                        (
                            pages
                                .iter()
                                .filter(|page| !excluded.contains(*page))
                                .count(),
                            *id,
                        )
                    })?;
                excluded.extend(pages);
                if excluded.len() > available - keep_pages {
                    return None;
                }
                selected.insert(*id);
            }
            return Some(selected.into_iter().collect());
        }
        fn choose(
            candidates: &[(SnapshotId, Vec<usize>)],
            start: usize,
            count: usize,
            selected: &mut Vec<SnapshotId>,
            excluded: &BTreeSet<usize>,
            budget: usize,
            best: &mut Option<(usize, Vec<SnapshotId>)>,
        ) {
            if excluded.len() > budget {
                return;
            }
            if best.as_ref().is_some_and(|best| best.0 == 0) {
                return;
            }
            if count == 0 {
                let candidate = (excluded.len(), selected.clone());
                if best.as_ref().is_none_or(|best| candidate < *best) {
                    *best = Some(candidate);
                }
                return;
            }
            if candidates.len().saturating_sub(start) < count {
                return;
            }
            for index in start..=candidates.len() - count {
                let (id, pages) = &candidates[index];
                let mut union = excluded.clone();
                union.extend(pages);
                if best.as_ref().is_some_and(|best| union.len() > best.0) {
                    continue;
                }
                selected.push(*id);
                choose(
                    candidates,
                    index + 1,
                    count - 1,
                    selected,
                    &union,
                    budget,
                    best,
                );
                selected.pop();
            }
        }
        let mut best = None;
        choose(
            &candidates,
            0,
            count,
            &mut Vec::new(),
            &BTreeSet::new(),
            available - keep_pages,
            &mut best,
        );
        best.map(|(_, selected)| selected)
    }

    fn reference_simulate(
        s: &RequestScheduler,
        rows: usize,
        keep_pages: usize,
        rank: crate::cache::RetentionRank,
        allowed: Option<&BTreeSet<SnapshotId>>,
    ) -> Option<SnapshotQuote> {
        let keep_pages = keep_pages.max(s.decode_growth_pages());
        let mut cache = s.cache.clone();
        let mut free_pages = s.free_pages.clone();
        let mut free_snapshots = s.free_snapshots.clone();
        let mut refs = s.page_snapshot_refs.clone();
        let mut victims = Vec::new();
        loop {
            let backing: Vec<_> = (0..s.limits.pages)
                .map(|page| free_pages.contains(&PageId(page)))
                .collect();
            let candidates =
                allowed.map(|allowed| free_snapshots.intersection(allowed).copied().collect());
            let active_candidates = candidates.as_ref().unwrap_or(&free_snapshots);
            if let Some(snapshots) = reference_select(
                &backing,
                &refs,
                &s.snapshot_pages,
                active_candidates,
                keep_pages,
                rows,
            ) {
                return Some(SnapshotQuote {
                    witness: snapshots.clone(),
                    snapshots,
                    victims,
                    planned_rows: rows,
                    keep_pages,
                    rank,
                    protected_token_budget: None,
                });
            }
            let page_pressure = !s.snapshot_pages.is_empty() && free_pages.len() < keep_pages;
            let id = if page_pressure {
                let evictable: BTreeSet<SnapshotId> = cache
                    .evictable_snapshots(Some(rank), true, None)
                    .collect();
                if evictable.is_empty() {
                    return None;
                }
                // Count non-evictable (blocked) snapshot owners directly per page
                // without calling production prefix or victim-priority helpers.
                let mut blocked_owners = vec![0usize; s.limits.pages as usize];
                for snap_idx in 0..s.limits.snapshots {
                    let snap = SnapshotId(snap_idx);
                    if free_snapshots.contains(&snap) || evictable.contains(&snap) {
                        continue;
                    }
                    if let Some(range) = s.snapshot_pages.get(snap_idx as usize) {
                        for page in range.clone() {
                            blocked_owners[page as usize] += 1;
                        }
                    }
                }
                cache
                    .eviction_candidate_with_priority(
                        Some(rank),
                        true,
                        None,
                        |node, role_preserving| {
                            let can_free_page = (node.child_count() == 0
                                && !node.tail_pages().is_empty())
                                || s.snapshot_pages
                                    .get(node.snapshot().0 as usize)
                                    .is_some_and(|range| {
                                        (range.start..range.end)
                                            .any(|page| blocked_owners[page as usize] == 0)
                                    });
                            (
                                !can_free_page,
                                node.is_protected(),
                                node.retention_rank().use_epoch,
                                !role_preserving,
                            )
                        },
                    )?
                    .0
            } else {
                cache.eviction_candidate(Some(rank), true)?
            };
            cache.evict_checkpoint(id).ok()?;
            victims.push(id);
            let reusable = cache.advance_completed(s.completed).ok()?.reusable;
            free_pages.extend(reusable.pages);
            for snapshot in reusable.snapshots {
                free_snapshots.insert(snapshot);
                if let Some(range) = s.snapshot_pages.get(snapshot.0 as usize) {
                    for page in range.clone() {
                        refs[page as usize] -= 1;
                        if refs[page as usize] == 0 {
                            free_pages.insert(PageId(page));
                        }
                    }
                }
            }
        }
    }

    fn reference_quote_preserving(
        s: &RequestScheduler,
        rows: usize,
        planned_rows: usize,
        keep_pages: usize,
        rank: crate::cache::RetentionRank,
    ) -> Option<SnapshotQuote> {
        if rows > planned_rows {
            return None;
        }
        if rows == planned_rows {
            return reference_simulate(s, rows, keep_pages, rank, None);
        }
        let future = reference_simulate(s, planned_rows, keep_pages, rank, None)?;
        let candidates = future.snapshots.iter().copied().collect();
        let mut current = reference_simulate(s, rows, keep_pages, rank, Some(&candidates))?;
        current.planned_rows = planned_rows;
        current.witness = future.snapshots;
        Some(current)
    }

    fn lcg(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *state >> 33
    }

    /// Every quote must match the reference implementation, including states with an empty
    /// free set, a full cache, and fragmented free pages, and including quotes that evict.
    #[test]
    fn snapshot_quote_matches_reference() {
        let rng = &mut 0x5eed_1234_9abc_def0u64;
        let (mut quoted, mut evicted, mut compared) = (0u32, 0u32, 0u32);
        for case in 0..120 {
            let pages = if case % 3 == 0 { 4_096u32 } else { 256 };
            let snapshots = if case % 3 == 0 { 32u32 } else { 6 };
            let mut s = super::super::tests::scheduler(1, pages, snapshots);
            let aliases: Vec<_> = (0..snapshots)
                .map(|_| {
                    let start = (lcg(rng) % u64::from(pages)) as u32;
                    let width = (lcg(rng) % 40) as u32;
                    start..(start + width).min(pages)
                })
                .collect();
            s.share_snapshot_pages(&aliases).unwrap();
            let mut history = PrefixHistory::new([9; 32]);
            history
                .append(&(0..512u32).collect::<Vec<_>>(), &[])
                .unwrap();
            let mut parent = None;
            for step in 0..(lcg(rng) % 4) {
                let free: Vec<_> = s.free_snapshots.iter().copied().collect();
                if free.is_empty() {
                    break;
                }
                let pick = free[(lcg(rng) as usize) % free.len()];
                s.reserve_snapshot_id(pick);
                let endpoint = (step + 1) * 64;
                parent = Some(
                    s.cache
                        .publish(
                            &history,
                            &Publication {
                                parent,
                                consumed_tokens: endpoint,
                                tail_pages: vec![PageId(step as u32 % pages)],
                                snapshot: StateSnapshot {
                                    id: pick,
                                    consumed_tokens: endpoint,
                                },
                                ready_after: Fence(0),
                            },
                        )
                        .unwrap()
                        .id(),
                );
            }
            let taken: Vec<PageId> = s
                .free_pages
                .iter()
                .copied()
                .filter(|_| lcg(rng) % 7 == 0)
                .collect();
            for page in &taken {
                s.free_pages.remove(page);
            }
            for _ in 0..(lcg(rng) % 8) {
                let page = PageId((lcg(rng) % u64::from(pages)) as u32);
                s.free_pages.insert(page);
            }
            if case % 11 == 0 {
                s.free_pages.clear();
            }
            if case % 13 == 0 {
                s.free_snapshots.clear();
                s.free_pages.clear();
            }
            for rows in 0..=4usize {
                for planned in [rows, rows + 1] {
                    for keep in [0usize, 1, 4] {
                        let rank = crate::cache::RetentionRank {
                            use_epoch: 3,
                            role: crate::cache::RetentionRole::Message,
                            consumed_tokens: 64,
                        };
                        let actual = s.quote_snapshots_preserving(rows, planned, keep, rank);
                        let reference = reference_quote_preserving(&s, rows, planned, keep, rank);
                        assert_eq!(
                            actual, reference,
                            "case {case} rows {rows} planned {planned} keep {keep}"
                        );
                        compared += 1;
                        if let Some(quote) = &actual {
                            quoted += 1;
                            evicted += u32::from(!quote.victims.is_empty());
                        }
                    }
                }
            }
        }
        println!(
            "SNAPSHOT_QUOTE_PARITY compared={compared} quoted={quoted} with_victims={evicted}"
        );
        assert!(
            quoted > compared / 10,
            "too few successful quotes to prove equality"
        );
        assert!(evicted > 0, "no state exercised the eviction path");
    }

    /// The selection paths alone, on random pools, against the enumerating reference.
    #[test]
    fn snapshot_selection_matches_reference() {
        let rng = &mut 0xfeed_0bad_c0de_0001u64;
        let (mut compared, mut picked) = (0u32, 0u32);
        for case in 0..300 {
            let pages = 1 + (lcg(rng) % 300) as usize;
            let snapshots = 1 + (lcg(rng) % 12) as usize;
            let backing: Vec<bool> = (0..pages).map(|_| lcg(rng) % 3 != 0).collect();
            let refs: Vec<u32> = (0..pages).map(|_| (lcg(rng) % 3) as u32).collect();
            let ranges: Vec<std::ops::Range<u32>> = (0..snapshots)
                .map(|_| {
                    let start = (lcg(rng) % pages as u64) as u32;
                    start..(start + (lcg(rng) % 40) as u32).min(pages as u32)
                })
                .collect();
            let candidates: BTreeSet<SnapshotId> = (0..snapshots)
                .filter(|_| lcg(rng) % 4 != 0)
                .map(|id| SnapshotId(id as u32))
                .collect();
            for count in 0..=4usize {
                for keep in [0usize, 1, 7, pages] {
                    let actual =
                        select_snapshots(&backing, &refs, &ranges, &candidates, keep, count);
                    let reference =
                        reference_select(&backing, &refs, &ranges, &candidates, keep, count);
                    assert_eq!(actual, reference, "case {case} count {count} keep {keep}");
                    compared += 1;
                    picked += u32::from(actual.as_ref().is_some_and(|ids| !ids.is_empty()));
                }
            }
        }
        println!("SNAPSHOT_SELECT_PARITY compared={compared} picked={picked}");
        assert!(picked > compared / 20);
    }

    /// Two rows on pools where candidates' alias windows overlap heavily.
    #[test]
    fn two_row_selection_matches_reference() {
        let rng = &mut 0x00d2_c0de_1234_5678u64;
        let (mut compared, mut picked) = (0u32, 0u32);
        for case in 0..30 {
            let pages = 200 + (lcg(rng) % 800) as usize;
            let snapshots = 40 + (lcg(rng) % 160) as usize;
            let backing: Vec<bool> = (0..pages).map(|_| lcg(rng) % 4 != 0).collect();
            let refs: Vec<u32> = (0..pages).map(|_| (lcg(rng) % 2) as u32).collect();
            let stride = 1 + (lcg(rng) % 12) as u32;
            let ranges: Vec<std::ops::Range<u32>> = (0..snapshots)
                .map(|row| {
                    let start = (row as u32 * stride) % pages as u32;
                    start..(start + 8 + (lcg(rng) % 24) as u32).min(pages as u32)
                })
                .collect();
            let candidates: BTreeSet<SnapshotId> = (0..snapshots)
                .filter(|_| lcg(rng) % 5 != 0)
                .map(|id| SnapshotId(id as u32))
                .collect();
            for keep in [0usize, 1, 40, 200, pages] {
                let actual = select_snapshots(&backing, &refs, &ranges, &candidates, keep, 2);
                let reference = reference_select(&backing, &refs, &ranges, &candidates, keep, 2);
                assert_eq!(actual, reference, "case {case} keep {keep}");
                compared += 1;
                picked += u32::from(actual.is_some());
            }
        }
        println!("SNAPSHOT_TWO_ROW_PARITY compared={compared} picked={picked}");
        assert!(
            picked > compared / 4,
            "too few two-row selections to prove equality"
        );
    }

    #[test]
    fn overlapping_snapshot_selection_matches_reference() {
        let rng = &mut 0x51ec_7100_abc0_1234u64;
        let mut compared = 0;
        for case in 0..500 {
            let pages = (lcg(rng) % 25) as usize;
            let snapshots = (lcg(rng) % 10) as usize;
            let backing: Vec<bool> = (0..pages)
                .map(|_| lcg(rng) % 3 != 0 || case % 3 == 0)
                .collect();
            let refs: Vec<u32> = (0..pages).map(|_| (lcg(rng) % 3) as u32).collect();
            let ranges: Vec<_> = (0..snapshots)
                .map(|_| {
                    let start = (lcg(rng) % (pages + 1) as u64) as u32;
                    let end = (lcg(rng) % (pages + 1) as u64) as u32;
                    start.min(end)..start.max(end)
                })
                .collect();
            // Missing ranges represent rows with no shared page backing.
            let candidates: BTreeSet<_> = (0..snapshots + case % 3)
                .filter(|_| lcg(rng) % 4 != 0)
                .map(|id| SnapshotId(id as u32))
                .collect();
            for count in 0..=5 {
                for keep in 0..=pages + 1 {
                    assert_eq!(
                        select_snapshots(&backing, &refs, &ranges, &candidates, keep, count),
                        reference_select(&backing, &refs, &ranges, &candidates, keep, count),
                        "case {case} count {count} keep {keep}"
                    );
                    compared += 1;
                }
            }
        }
        println!("OVERLAPPING_SNAPSHOT_PARITY compared={compared}");
    }

    #[test]
    fn nested_snapshot_selection_bounds_page_visits() {
        const PAGES: usize = 256;
        const ALIASES: usize = 128;
        let backing = vec![true; PAGES];
        let refs = vec![0; PAGES];
        let ranges: Vec<_> = (0..ALIASES).map(|id| id as u32..PAGES as u32).collect();
        let candidates = (0..ALIASES).map(|id| SnapshotId(id as u32)).collect();
        for count in [2, 4] {
            SNAPSHOT_PAGE_VISITS.set(0);
            let selected = select_snapshots(&backing, &refs, &ranges, &candidates, 0, count);
            let visits = SNAPSHOT_PAGE_VISITS.get();
            let expected = (ALIASES - count..ALIASES)
                .map(|id| SnapshotId(id as u32))
                .collect();
            assert_eq!(selected, Some(expected));
            // One prefix scan, then at most one selected range and one pool scan per
            // greedy row. Page work must not grow with the sum of pairwise overlaps.
            let bound = PAGES * (1 + 2 * count);
            println!("NESTED_SNAPSHOT_WORK count={count} visits={visits} bound={bound}");
            assert!(
                visits <= bound,
                "count {count}: {visits} page visits exceed {bound}"
            );
        }
    }

    #[test]
    fn large_overlapping_alias_pool_selects_lowest_ids() {
        const ALIASES: u32 = 65_537;
        const PAGES: u32 = 65_536;
        let backing = vec![true; PAGES as usize];
        let refs = vec![0; PAGES as usize];
        let ranges = vec![0..PAGES; ALIASES as usize];
        let candidates = (0..ALIASES).map(SnapshotId).collect();
        assert!(u64::from(ALIASES) * u64::from(PAGES) > u64::from(u32::MAX));
        assert_eq!(
            select_snapshots(&backing, &refs, &ranges, &candidates, 0, 2),
            Some(vec![SnapshotId(0), SnapshotId(1)])
        );
    }

    #[test]
    fn two_row_selection_scales_to_large_snapshot_pools() {
        const SNAPSHOTS: u32 = 250_000;
        const PAGES: u32 = SNAPSHOTS * 8;
        let backing = vec![true; PAGES as usize];
        let refs = vec![0u32; PAGES as usize];
        let ranges: Vec<_> = (0..SNAPSHOTS)
            .map(|row| {
                let start = row * 8;
                start..(start + 12).min(PAGES)
            })
            .collect();
        let candidates: BTreeSet<_> = (0..SNAPSHOTS).map(SnapshotId).collect();
        let selected = select_snapshots(&backing, &refs, &ranges, &candidates, 0, 2);
        // The tail pair (249_998, 249_999) spans 16 pages (249_998*8..250_000*8),
        // beating every interior 12-page adjacent pair (union 20).
        assert_eq!(
            selected,
            Some(vec![SnapshotId(SNAPSHOTS - 2), SnapshotId(SNAPSHOTS - 1)])
        );
    }

    #[test]
    fn two_row_selection_matches_exhaustive_pair_search_on_large_pool() {
        const SNAPSHOTS: usize = 1_024;
        const PAGES: usize = 8_192;
        let rng = &mut 0x9e37_79b9_7f4a_7c15u64;
        for case in 0..4 {
            let backing: Vec<bool> = (0..PAGES).map(|_| lcg(rng) % 5 != 0).collect();
            let refs: Vec<u32> = (0..PAGES).map(|_| (lcg(rng) % 2) as u32).collect();
            let ranges: Vec<std::ops::Range<u32>> = (0..SNAPSHOTS)
                .map(|row| {
                    if case == 1 && row == 512 {
                        // Single empty (padding-backed) alias alongside non-empty intervals.
                        return 0..0;
                    }
                    let start = (row as u32 * 8) % PAGES as u32;
                    let width = match case {
                        // Disjoint equal-stride intervals with cost ties.
                        0 => 4,
                        // Mixed widths with partial neighbor overlaps.
                        1 => 4 + (lcg(rng) % 16) as u32,
                        // Scattered intervals that create non-adjacent overlaps.
                        _ => 2 + (lcg(rng) % 24) as u32,
                    };
                    let base = if case >= 2 {
                        (lcg(rng) % PAGES as u64) as u32
                    } else {
                        start
                    };
                    base..(base + width).min(PAGES as u32)
                })
                .collect();
            let candidates: BTreeSet<SnapshotId> = (0..SNAPSHOTS)
                .filter(|_| lcg(rng) % 10 != 0)
                .map(|id| SnapshotId(id as u32))
                .collect();
            let available = backing.iter().filter(|free| **free).count();
            let mut free = vec![0u32; PAGES + 1];
            let mut blocked = vec![0u32; PAGES + 1];
            for page in 0..PAGES {
                free[page + 1] = free[page] + u32::from(backing[page]);
                blocked[page + 1] =
                    blocked[page] + u32::from(!backing[page] && refs[page] == 0);
            }
            let eligible: Vec<(SnapshotId, std::ops::Range<u32>, usize)> = candidates
                .iter()
                .filter_map(|&id| {
                    let r = ranges[id.0 as usize].clone();
                    let blk = blocked[r.end as usize] - blocked[r.start as usize];
                    (blk == 0).then(|| {
                        let cost = (free[r.end as usize] - free[r.start as usize]) as usize;
                        (id, r, cost)
                    })
                })
                .collect();
            for keep in [0usize, available.saturating_sub(12), available] {
                let budget = available.saturating_sub(keep);
                let mut expected: Option<(usize, SnapshotId, SnapshotId)> = None;
                for a in 0..eligible.len() {
                    let (id_a, range_a, cost_a) = &eligible[a];
                    for b in a + 1..eligible.len() {
                        let (id_b, range_b, cost_b) = &eligible[b];
                        let (lo, hi) = (
                            range_a.start.max(range_b.start),
                            range_a.end.min(range_b.end),
                        );
                        let shared = if lo < hi {
                            (free[hi as usize] - free[lo as usize]) as usize
                        } else {
                            0
                        };
                        let union = cost_a + cost_b - shared;
                        if union <= budget
                            && expected.is_none_or(|best| (union, *id_a, *id_b) < best)
                        {
                            expected = Some((union, *id_a, *id_b));
                        }
                    }
                }
                let expected = expected.map(|(_, a, b)| vec![a, b]);
                let actual = select_snapshots(&backing, &refs, &ranges, &candidates, keep, 2);
                assert_eq!(actual, expected, "case {case} keep {keep}");
            }
        }
    }

    /// Cache benchmark fixture: 202,183 pages of 128 KV tokens and 2,457 snapshot rows.
    /// Aliases use contiguous windows with a 32-page overlap between neighbours,
    /// matching the layout shape constructed by `Layout`.
    const FIXTURE_PAGES: u32 = 202_183;
    const FIXTURE_SNAPSHOTS: u32 = 2_457;

    fn fixture_scheduler() -> RequestScheduler {
        let mut scheduler = RequestScheduler::new(
            [7; 32],
            SchedulerLimits {
                request_slots: 16,
                max_active: 1,
                max_sequence_tokens: 1_048_576,
                prefill_chunk_size: 8192,
                pages: FIXTURE_PAGES,
                snapshots: FIXTURE_SNAPSHOTS,
            },
            SchedulerCapabilities {
                completion_token_capacity: 16,
                vocabulary: 248_320,
                page_tokens: 128,
                vision: crate::model::VisionCapabilities {
                    feature_slots: 4,
                    features_per_request: 16384,
                    max_images: 4,
                    patches_per_feature: 4,
                    patch_capacities: vec![256, 1024, 4096, 16384],
                },
                draft_pages_per_request: 1,
                completion_inputs: vec![],
                speculative_allocations: vec![],
                state_rows_per_request: None,
                core_parameters: vec![],
            },
        )
        .unwrap();
        scheduler
            .measured_graph_durations(&super::super::tests::duration_graphs(1))
            .unwrap();
        let stride = FIXTURE_PAGES / FIXTURE_SNAPSHOTS;
        let aliases: Vec<_> = (0..FIXTURE_SNAPSHOTS)
            .map(|row| {
                let start = row * stride;
                start..(start + stride + 32).min(FIXTURE_PAGES)
            })
            .collect();
        scheduler.share_snapshot_pages(&aliases).unwrap();
        scheduler
    }

    /// Time quote and admission operations at the 202,183-page, 2,457-row fixture.
    /// Report medians of five optimized samples and one timed reference call per operation.
    /// Run explicitly in release mode with output enabled:
    /// `cargo test -p flare-helios --release --lib -- --ignored --nocapture snapshot_quote_cost`
    #[test]
    #[ignore = "measures cost; run explicitly in release"]
    fn snapshot_quote_cost_at_production_geometry() {
        let mut scheduler = fixture_scheduler();
        scheduler.reserve_snapshot(0).expect("anchor snapshot");
        assert_eq!(scheduler.free_page_count() + 114, FIXTURE_PAGES as usize);
        let rank = crate::cache::RetentionRank {
            use_epoch: 3,
            role: crate::cache::RetentionRole::Anchor,
            consumed_tokens: 16_213,
        };
        let rounds = 5;
        let median = |mut samples: Vec<std::time::Duration>| {
            samples.sort_unstable();
            samples[samples.len() / 2]
        };
        let mut clones = Vec::new();
        let mut scans = Vec::new();
        let mut single = Vec::new();
        let mut pair = Vec::new();
        let mut triple = Vec::new();
        let mut available = Vec::new();
        for _ in 0..rounds {
            let start = std::time::Instant::now();
            let copy = scheduler.free_pages.clone();
            clones.push(start.elapsed());
            std::hint::black_box(copy);

            let start = std::time::Instant::now();
            let backing: Vec<_> = (0..scheduler.limits.pages)
                .map(|page| scheduler.free_pages.contains(&PageId(page)))
                .collect();
            scans.push(start.elapsed());
            std::hint::black_box(backing);

            let start = std::time::Instant::now();
            let quote = scheduler.quote_snapshots_preserving(1, 1, 0, rank);
            single.push(start.elapsed());
            assert!(quote.is_some());

            let start = std::time::Instant::now();
            let quote = scheduler.quote_snapshots_preserving(1, 2, 0, rank);
            pair.push(start.elapsed());
            assert!(quote.is_some());

            let start = std::time::Instant::now();
            let quote = scheduler.quote_snapshots_preserving(1, 3, 0, rank);
            triple.push(start.elapsed());
            assert!(quote.is_some());

            let start = std::time::Instant::now();
            let id = scheduler.available_snapshot(0);
            available.push(start.elapsed());
            assert!(id.is_some());
        }
        let us = |duration: std::time::Duration| duration.as_secs_f64() * 1e6;
        println!(
            "SNAPSHOT_QUOTE_COST pages={} snapshots={} free_pages={}\n\
             free_pages.clone   median {:9.1} us\n\
             full backing scan  median {:9.1} us\n\
             quote rows=1/1     median {:9.1} us\n\
             quote rows=1/2     median {:9.1} us\n\
             quote rows=1/3     median {:9.1} us\n\
             available_snapshot median {:9.1} us",
            scheduler.limits.pages,
            scheduler.limits.snapshots,
            scheduler.free_page_count(),
            us(median(clones)),
            us(median(scans)),
            us(median(single)),
            us(median(pair)),
            us(median(triple)),
            us(median(available)),
        );

        // The same calls through the reference implementation, once each, for comparison.
        // Its two-row search takes seconds at this geometry.
        let start = std::time::Instant::now();
        assert!(reference_quote_preserving(&scheduler, 1, 1, 0, rank).is_some());
        let reference_single = start.elapsed();
        let start = std::time::Instant::now();
        assert!(reference_quote_preserving(&scheduler, 1, 2, 0, rank).is_some());
        let reference_pair = start.elapsed();
        let start = std::time::Instant::now();
        assert!(reference_quote_preserving(&scheduler, 1, 3, 0, rank).is_some());
        let reference_triple = start.elapsed();
        let start = std::time::Instant::now();
        let backing: Vec<_> = (0..scheduler.limits.pages)
            .map(|page| scheduler.free_pages.contains(&PageId(page)))
            .collect();
        let id = reference_select(
            &backing,
            &scheduler.page_snapshot_refs,
            &scheduler.snapshot_pages,
            &scheduler.free_snapshots,
            0,
            1,
        );
        let reference_available = start.elapsed();
        assert!(id.is_some());
        println!(
            "SNAPSHOT_QUOTE_REFERENCE quote rows=1/1 {:9.1} us\n\
             quote rows=1/2     {:9.1} us\n\
             quote rows=1/3     {:9.1} us\n\
             available_snapshot {:9.1} us",
            us(reference_single),
            us(reference_pair),
            us(reference_triple),
            us(reference_available),
        );
    }

    /// The quoted results themselves at production geometry, against the reference
    /// implementation. Ignored because the reference pair search takes seconds here.
    #[test]
    #[ignore = "reference search takes seconds at production geometry"]
    fn production_geometry_quote_matches_reference() {
        let mut scheduler = fixture_scheduler();
        scheduler.reserve_snapshot(0).expect("anchor snapshot");
        let rank = crate::cache::RetentionRank {
            use_epoch: 3,
            role: crate::cache::RetentionRole::Anchor,
            consumed_tokens: 16_213,
        };
        for (rows, planned) in [(1usize, 1usize), (1, 2), (1, 3)] {
            assert_eq!(
                scheduler.quote_snapshots_preserving(rows, planned, 0, rank),
                reference_quote_preserving(&scheduler, rows, planned, 0, rank),
                "rows {rows} planned {planned}"
            );
        }
        let backing = scheduler.free_backing();
        assert_eq!(
            scheduler.available_snapshot(0),
            reference_select(
                &backing,
                &scheduler.page_snapshot_refs,
                &scheduler.snapshot_pages,
                &scheduler.free_snapshots,
                0,
                1,
            )
            .and_then(|ids| ids.first().copied())
        );
    }

    fn publish_at(
        s: &mut RequestScheduler,
        history: &PrefixHistory,
        parent: Option<CheckpointId>,
        consumed_tokens: u64,
        tail_pages: Vec<PageId>,
        snapshot: SnapshotId,
        role: crate::cache::RetentionRole,
        epoch: u64,
    ) -> CheckpointId {
        s.cache
            .publish_with_retention(
                history,
                &Publication {
                    parent,
                    consumed_tokens,
                    tail_pages,
                    snapshot: StateSnapshot {
                        id: snapshot,
                        consumed_tokens,
                    },
                    ready_after: Fence(0),
                },
                role,
                epoch,
            )
            .unwrap()
            .id()
    }

    #[test]
    fn admission_recomputes_a_prefix_when_its_snapshot_displaces_the_prompt() {
        use crate::cache::RetentionRole;
        use super::super::tests::{scheduler, spec};

        let mut s = scheduler(1, 16, 1);
        s.share_snapshot_pages(&[8..16]).unwrap();
        let request = spec(640, 1);
        let history = s.plan_admission(&request).unwrap().history;
        s.reserve_snapshot_id(SnapshotId(0));
        publish_at(&mut s, &history, None, 13, Vec::new(), SnapshotId(0),
                   RetentionRole::Message, 1);
        assert_eq!(s.plan_admission(&request).unwrap().resident_tokens(), 13);

        let handle = s.admit(request).unwrap();
        assert_eq!(s.request(handle).unwrap().consumed_tokens, 0);
        assert_eq!(s.stats().snapshot_backing_pages, 0);
    }

    fn history_fill(token: u32, len: usize) -> PrefixHistory {
        let mut history = PrefixHistory::new([9; 32]);
        history.append(&vec![token; len], &[]).unwrap();
        history
    }

    /// Two pinned two-node chains sharing snapshots 0..4 and pages 0..4:
    /// - Chain A (epoch 1): `anc_a` (s0, p0) -> pinned `child_a` (s1, p1)
    /// - Chain B (epoch 2): `anc_b` (s2, p2) -> pinned `child_b` (s3, p3)
    fn two_overlapping_chains(
        aliases: &[std::ops::Range<u32>],
    ) -> (RequestScheduler, CheckpointId, CheckpointId, CheckpointId) {
        let mut s = super::super::tests::scheduler(2, 16, aliases.len() as u32);
        s.share_snapshot_pages(aliases).unwrap();
        for snap in 0..4u32 {
            s.reserve_snapshot_id(SnapshotId(snap));
            assert!(s.free_pages.remove(&PageId(snap)));
        }
        let hist_a = history_fill(1, 128);
        let anc_a = publish_at(
            &mut s,
            &hist_a,
            None,
            64,
            vec![PageId(0)],
            SnapshotId(0),
            crate::cache::RetentionRole::Endpoint,
            1,
        );
        let child_a = publish_at(
            &mut s,
            &hist_a,
            Some(anc_a),
            128,
            vec![PageId(1)],
            SnapshotId(1),
            crate::cache::RetentionRole::Endpoint,
            1,
        );
        s.cache.pin(child_a).unwrap();

        let hist_b = history_fill(2, 128);
        let anc_b = publish_at(
            &mut s,
            &hist_b,
            None,
            64,
            vec![PageId(2)],
            SnapshotId(2),
            crate::cache::RetentionRole::Endpoint,
            2,
        );
        let child_b = publish_at(
            &mut s,
            &hist_b,
            Some(anc_b),
            128,
            vec![PageId(3)],
            SnapshotId(3),
            crate::cache::RetentionRole::Endpoint,
            2,
        );
        s.cache.pin(child_b).unwrap();
        (s, anc_a, anc_b, child_b)
    }

    #[test]
    fn retain_snapshot_preserves_in_flight_and_protected_checkpoints_on_early_finish_and_preempt() {
        for preempted in [false, true] {
            let mut s = super::super::tests::scheduler(2, 16, 3);
            s.enable_evictions();
            let mut ids = Vec::new();
            for (index, fill) in [(0usize, 10u32), (1, 20), (2, 30)] {
                let history = history_fill(fill, 128);
                let pages = vec![
                    s.free_pages.pop_first().unwrap(),
                    s.free_pages.pop_first().unwrap(),
                ];
                let snapshot = s.reserve_snapshot(0).unwrap();
                let epoch = s.cache.new_use_epoch().unwrap();
                let id = publish_at(
                    &mut s,
                    &history,
                    None,
                    128,
                    pages,
                    snapshot,
                    crate::cache::RetentionRole::Anchor,
                    epoch,
                );
                // Mark the two unpinned checkpoints as still in flight past completed Fence(0).
                if index < 2 {
                    s.cache.mark_used(id, Fence(1)).unwrap();
                }
                ids.push(id);
            }
            let mut spec = super::super::tests::spec(128, 128);
            spec.prompt.fill(30);
            spec.growable_output = true;
            let handle = s.admit(spec).unwrap();
            assert_eq!(s.request(handle).unwrap().prefix, Some(ids[2]));
            let req = s.request_mut(handle).unwrap();
            req.phase = RequestPhase::Decode;
            req.consumed_tokens = 128 + 64;
            req.scheduled_consumed = 128 + 64;
            let page = req.reserved_pages.pop().unwrap();
            req.private_pages.push(page);

            if preempted {
                s.preempt_newest().unwrap();
            } else {
                s.finish_early(handle, false).unwrap();
            }
            assert!(
                s.request(handle).unwrap().terminal_snapshot.is_none(),
                "in-flight checkpoints must not be evicted to retain a terminal snapshot"
            );
            assert_eq!(s.request(handle).unwrap().phase, RequestPhase::Finishing);
            assert_eq!(s.stats().checkpoint_skip_storage, 1);
            assert!(
                s.take_evictions().is_empty(),
                "in-flight checkpoints must not be evicted to retain a terminal snapshot"
            );
            assert!(s.cache.pending_retirement().is_empty());
            for id in &ids {
                assert!(
                    s.cache.checkpoint(*id).is_ok(),
                    "in-flight prefix checkpoint {id:?} must survive retain_snapshot"
                );
            }
        }
    }

    #[test]
    fn retain_snapshot_skips_in_flight_older_victim_and_evicts_only_reclaimable_row() {
        let mut s = super::super::tests::scheduler(2, 16, 3);
        s.enable_evictions();
        let mut ids = Vec::new();
        for (index, fill) in [(0usize, 11u32), (1, 22), (2, 33)] {
            let history = history_fill(fill, 128);
            let pages = vec![
                s.free_pages.pop_first().unwrap(),
                s.free_pages.pop_first().unwrap(),
            ];
            let snapshot = s.reserve_snapshot(0).unwrap();
            let epoch = s.cache.new_use_epoch().unwrap();
            let id = publish_at(
                &mut s,
                &history,
                None,
                128,
                pages,
                snapshot,
                crate::cache::RetentionRole::Anchor,
                epoch,
            );
            if index == 0 {
                s.cache.mark_used(id, Fence(1)).unwrap();
            }
            ids.push(id);
        }
        let mut spec = super::super::tests::spec(128, 128);
        spec.prompt.fill(33);
        let handle = s.admit(spec).unwrap();
        let req = s.request_mut(handle).unwrap();
        req.phase = RequestPhase::Decode;
        req.consumed_tokens = 128 + 64;
        req.scheduled_consumed = 128 + 64;

        s.finish_early(handle, false).unwrap();
        assert_eq!(s.request(handle).unwrap().terminal_snapshot, Some(SnapshotId(1)));
        assert!(s.cache.checkpoint(ids[0]).is_ok());
        assert!(s.cache.checkpoint(ids[1]).is_err());
        assert!(s.cache.checkpoint(ids[2]).is_ok());
        assert!(s.cache.pending_retirement().is_empty());
        assert_eq!(s.take_evictions().len(), 1);
    }

    #[test]
    fn retain_snapshot_preserves_checkpoints_when_aliased_pages_are_held_by_live_kv() {
        let mut s = super::super::tests::scheduler(2, 6, 2);
        s.enable_evictions();
        // Row 0 aliases pages 0..2; row 1 aliases pages 4..6.
        s.share_snapshot_pages(&[0..2, 4..6]).unwrap();
        let row1 = s.reserve_snapshot(0).unwrap();
        assert_eq!(row1, SnapshotId(0));
        let history = history_fill(7, 64);
        let tail_page = s.free_pages.pop_first().unwrap();
        let cached = publish_at(
            &mut s,
            &history,
            None,
            64,
            vec![tail_page],
            row1,
            crate::cache::RetentionRole::Anchor,
            1,
        );
        // Move the admitted pages into live private KV so finish_early cannot free them
        // into row 1's alias range, and mark row 0's cached checkpoint in flight so neither
        // row is immediately usable.
        let mut spec = super::super::tests::spec(128, 1);
        spec.prompt.fill(8);
        let handle = s.admit(spec).unwrap();
        s.cache.mark_used(cached, Fence(1)).unwrap();
        let req = s.request_mut(handle).unwrap();
        let live_pages = std::mem::take(&mut req.reserved_pages);
        req.private_pages.extend(live_pages);
        req.phase = RequestPhase::Decode;
        req.consumed_tokens = 192;
        req.scheduled_consumed = 192;

        s.finish_early(handle, false).unwrap();
        assert!(s.request(handle).unwrap().terminal_snapshot.is_none());
        assert_eq!(s.stats().checkpoint_skip_storage, 1);
        assert!(s.take_evictions().is_empty());
        assert!(s.cache.checkpoint(cached).is_ok());
    }

    #[test]
    fn page_pressure_skips_zero_release_overlapping_ancestor_for_page_releasing_victim() {
        // Snapshots 0 and 1 share exact pages 8..12 (overlapping row releases 0 pages while
        // the partner is pinned); snapshot 2 uniquely holds 12..16; snapshot 3 is unconflicted.
        let (mut s, anc_a, anc_b, child_b) = two_overlapping_chains(&[8..12, 8..12, 12..16, 0..0]);
        s.enable_evictions();

        // Drain remaining free pages and trigger page-pressure eviction.
        let held = std::mem::take(&mut s.free_pages);
        let evicted = s.evict_for_pressure(2, 0, true);
        assert_eq!(evicted.retired.len(), 1);
        assert_eq!(
            evicted.retired[0].checkpoint, anc_b,
            "must compact anc_b (releases 4 unique pages) rather than overlapping anc_a (releases 0 pages)"
        );
        assert_eq!(evicted.retired[0].heir, Some(child_b));
        assert!(s.cache.checkpoint(anc_a).is_ok());
        let update = s.cache.advance_completed(s.completed).unwrap();
        s.apply_completion(update);
        assert_eq!(s.free_page_count(), 4);
        assert_eq!(s.cache.page_chain(child_b).unwrap(), [PageId(2), PageId(3)]);
        assert_eq!(s.take_evictions().len(), 1);
        s.free_pages.extend(held);
    }

    #[test]
    fn page_pressure_preserves_recency_and_prefers_role_preserving_compaction_within_epoch() {
        use crate::cache::RetentionRole;
        let mut s = super::super::tests::scheduler(2, 16, 4);
        s.share_snapshot_pages(&[8..10, 10..12, 12..14, 0..0])
            .unwrap();
        for snap in 0..4u32 {
            s.reserve_snapshot_id(SnapshotId(snap));
            s.free_pages.remove(&PageId(snap));
        }

        // Older epoch 1 leaf (s0, releases 2 backing pages + 1 tail page) vs newer epoch 2
        // role-preserving compaction (s1, releases 2 backing pages): completion recency MUST win.
        let hist_old = history_fill(1, 64);
        let old_leaf = publish_at(
            &mut s,
            &hist_old,
            None,
            64,
            vec![PageId(0)],
            SnapshotId(0),
            RetentionRole::Endpoint,
            1,
        );

        let hist_new = history_fill(2, 128);
        let new_parent = publish_at(
            &mut s,
            &hist_new,
            None,
            64,
            vec![PageId(1)],
            SnapshotId(1),
            RetentionRole::Message,
            2,
        );
        let new_child = publish_at(
            &mut s,
            &hist_new,
            Some(new_parent),
            128,
            vec![PageId(2)],
            SnapshotId(3),
            RetentionRole::Anchor,
            2,
        );
        s.cache.pin(new_child).unwrap();

        // Same-epoch (epoch 2) Endpoint leaf (s2, releases 2 backing pages + 1 tail page).
        let hist_same = history_fill(3, 64);
        let same_epoch_leaf = publish_at(
            &mut s,
            &hist_same,
            None,
            64,
            vec![PageId(3)],
            SnapshotId(2),
            RetentionRole::Endpoint,
            2,
        );

        let held = std::mem::take(&mut s.free_pages);
        // Step 1: older epoch 1 leaf must be evicted before epoch 2 entries (recency preserved).
        let first = s.evict_for_pressure(1, 0, true);
        assert_eq!(first.retired[0].checkpoint, old_leaf);
        let update = s.cache.advance_completed(s.completed).unwrap();
        s.apply_completion(update);

        // Step 2: within epoch 2, role-preserving compaction (Message -> Anchor) releasing
        // unique backing pages is preferred over destroying same_epoch_leaf's KV pages.
        let second = s.evict_for_pressure(1, 0, true);
        assert_eq!(second.retired[0].checkpoint, new_parent);
        assert_eq!(second.retired[0].heir, Some(new_child));
        assert!(s.cache.checkpoint(same_epoch_leaf).is_ok());
        assert_eq!(
            s.cache.page_chain(new_child).unwrap(),
            [PageId(1), PageId(2)]
        );
        s.free_pages.extend(held);
    }

    #[test]
    fn page_pressure_still_makes_progress_when_only_overlapping_pair_remains() {
        let mut s = super::super::tests::scheduler(2, 16, 2);
        // Both snapshots share exact pages 8..12 so each individually releases 0 backing pages.
        s.share_snapshot_pages(&[8..12, 8..12]).unwrap();
        for (fill, snap, epoch) in [(1, SnapshotId(0), 1), (2, SnapshotId(1), 2)] {
            s.reserve_snapshot_id(snap);
            let hist = history_fill(fill, 32);
            publish_at(
                &mut s,
                &hist,
                None,
                32,
                Vec::new(),
                snap,
                crate::cache::RetentionRole::Endpoint,
                epoch,
            );
        }
        let held = std::mem::take(&mut s.free_pages);
        // First eviction reduces refcount 2 -> 1 (0 pages freed yet); second frees all 4 pages.
        for expected_free in [0, 4] {
            let report = s.evict_for_pressure(4, 0, true);
            assert_eq!(report.retired.len(), 1);
            let update = s.cache.advance_completed(s.completed).unwrap();
            s.apply_completion(update);
            assert_eq!(s.free_page_count(), expected_free);
        }
        s.free_pages.extend(held);
    }

    #[test]
    fn page_pressure_evicts_cold_unpinned_overlapping_pair_before_hot_anchor() {
        use crate::cache::RetentionRole;
        let mut s = super::super::tests::scheduler(2, 16, 3);
        // Two cold unpinned checkpoints share backing band 8..12 with no pinned owner;
        // a hot Anchor leaf holds its own tail page and backing band 12..14.
        s.share_snapshot_pages(&[8..12, 8..12, 12..14]).unwrap();
        for snap in 0..3u32 {
            s.reserve_snapshot_id(SnapshotId(snap));
        }
        assert!(s.free_pages.remove(&PageId(0)));
        let cold1 = publish_at(
            &mut s,
            &history_fill(1, 32),
            None,
            32,
            Vec::new(),
            SnapshotId(0),
            RetentionRole::Endpoint,
            1,
        );
        let cold2 = publish_at(
            &mut s,
            &history_fill(2, 32),
            None,
            32,
            Vec::new(),
            SnapshotId(1),
            RetentionRole::Endpoint,
            2,
        );
        let hot_anchor = publish_at(
            &mut s,
            &history_fill(3, 64),
            None,
            64,
            vec![PageId(0)],
            SnapshotId(2),
            RetentionRole::Anchor,
            10_000,
        );
        let held = std::mem::take(&mut s.free_pages);

        // First eviction retires cold1 (epoch 1); second retires cold2 (epoch 2) and frees
        // the entire 4-page band 8..12 without ever touching the hot Anchor leaf.
        let first = s.evict_for_pressure(4, 0, true);
        assert_eq!(first.retired.len(), 1);
        assert_eq!(first.retired[0].checkpoint, cold1);
        let update = s.cache.advance_completed(s.completed).unwrap();
        s.apply_completion(update);
        assert_eq!(s.free_page_count(), 0);
        assert!(s.cache.checkpoint(hot_anchor).is_ok());

        let second = s.evict_for_pressure(4, 0, true);
        assert_eq!(second.retired.len(), 1);
        assert_eq!(second.retired[0].checkpoint, cold2);
        let update = s.cache.advance_completed(s.completed).unwrap();
        s.apply_completion(update);
        assert_eq!(s.free_page_count(), 4);
        assert!(
            s.cache.checkpoint(hot_anchor).is_ok(),
            "hot Anchor leaf must survive eviction of colder unpinned overlapping checkpoints"
        );
        s.free_pages.extend(held);
    }

    #[test]
    fn page_pressure_preserves_reuse_protection_before_recency() {
        use crate::cache::RetentionRole;
        let mut s = super::super::tests::scheduler(2, 16, 2);
        s.share_snapshot_pages(&[8..10, 10..12]).unwrap();
        for snap in 0..2u32 {
            s.reserve_snapshot_id(SnapshotId(snap));
            assert!(s.free_pages.remove(&PageId(snap)));
        }
        // Older reused/protected Anchor (epoch 10) vs newer un-reused Endpoint (epoch 20).
        let protected_anchor = publish_at(
            &mut s,
            &history_fill(1, 64),
            None,
            64,
            vec![PageId(0)],
            SnapshotId(0),
            RetentionRole::Anchor,
            10,
        );
        s.cache.touch_hit(protected_anchor, 10).unwrap();
        let newer_endpoint = publish_at(
            &mut s,
            &history_fill(2, 64),
            None,
            64,
            vec![PageId(1)],
            SnapshotId(1),
            RetentionRole::Endpoint,
            20,
        );
        let held = std::mem::take(&mut s.free_pages);

        let report = s.evict_for_pressure(2, 0, true);
        assert_eq!(report.retired.len(), 1);
        assert_eq!(
            report.retired[0].checkpoint, newer_endpoint,
            "page-pressure eviction must retire un-reused endpoint before older protected anchor"
        );
        assert!(s.cache.checkpoint(protected_anchor).is_ok());
        s.free_pages.extend(held);
    }

    #[test]
    fn backing_conflict_with_sufficient_free_pages_preserves_hot_leaf_and_reclaims_cold_snapshot() {
        use crate::cache::RetentionRole;
        // s0 & s1 overlap on 8..12 (s1 is pinned). s2 is a hot Anchor leaf on 12..16.
        // s3 is free and aliases 4..8 (all 4 currently free pages).
        let mut s = super::super::tests::scheduler(2, 16, 4);
        s.share_snapshot_pages(&[8..12, 8..12, 12..16, 4..8])
            .unwrap();
        for snap in 0..3u32 {
            s.reserve_snapshot_id(SnapshotId(snap));
            assert!(s.free_pages.remove(&PageId(snap)));
        }
        assert!(s.free_pages.remove(&PageId(3)));
        let hist_cold = history_fill(1, 128);
        let cold_anc = publish_at(
            &mut s,
            &hist_cold,
            None,
            64,
            vec![PageId(0)],
            SnapshotId(0),
            RetentionRole::Endpoint,
            1,
        );
        let pinned_child = publish_at(
            &mut s,
            &hist_cold,
            Some(cold_anc),
            128,
            vec![PageId(1)],
            SnapshotId(1),
            RetentionRole::Endpoint,
            1,
        );
        s.cache.pin(pinned_child).unwrap();
        let hot_leaf = publish_at(
            &mut s,
            &history_fill(2, 128),
            None,
            128,
            vec![PageId(2), PageId(3)],
            SnapshotId(2),
            RetentionRole::Anchor,
            10_000,
        );

        // Four free pages (4..8) >= 2 requested (`need_pages == 0`) and one free snapshot
        // (`s3`), yet `available_snapshot(2)` fails because `s3` aliases all 4 free pages.
        assert_eq!(s.free_page_count(), 4);
        assert_eq!(s.free_snapshot_count(), 1);
        assert!(s.available_snapshot(2).is_none());

        s.ensure_resources(2, 1).unwrap();
        assert!(
            s.cache.checkpoint(cold_anc).is_err(),
            "need_pages == 0 backing conflict should reclaim coldest snapshot in normal order"
        );
        assert!(
            s.cache.checkpoint(hot_leaf).is_ok(),
            "unrelated hot Anchor leaf must not be evicted when free KV pages already suffice"
        );
        assert_eq!(s.free_page_count(), 4);
        assert_eq!(s.available_snapshot(2), Some(SnapshotId(0)));
    }

    #[test]
    fn backing_conflict_with_page_shortfall_skips_pinned_blocked_ancestor() {
        // s0 & s1 overlap on 8..12 (s1 is pinned, blocking page release for s0).
        // s2 uniquely holds 12..16 (evicting s2 frees 4 backing pages).
        // s4 is free and aliases 4..7 (all 3 currently free pages after holding page 7).
        let (mut s, anc_a, anc_b, child_b) =
            two_overlapping_chains(&[8..12, 8..12, 12..16, 0..0, 4..7]);
        // Hold page 7 (outside s4's alias range) so free_pages = 3 < 4 requested (`need_pages == 1 > 0`).
        assert!(s.free_pages.remove(&PageId(7)));
        assert_eq!(s.free_page_count(), 3);
        assert_eq!(s.free_snapshot_count(), 1);
        assert!(s.available_snapshot(4).is_none());

        s.ensure_resources(4, 1).unwrap();
        assert!(
            s.cache.checkpoint(anc_a).is_ok(),
            "pinned-blocked overlapping ancestor must be skipped when need_pages > 0"
        );
        assert!(
            s.cache.checkpoint(anc_b).is_err(),
            "unique-backing ancestor must be compacted to satisfy need_pages > 0"
        );
        assert_eq!(s.free_page_count(), 7);
        assert_eq!(s.available_snapshot(4), Some(SnapshotId(4)));
        assert_eq!(
            s.cache.page_chain(child_b).unwrap(),
            [PageId(2), PageId(3)]
        );
    }

    #[test]
    fn simultaneous_page_and_snapshot_exhaustion_skips_pinned_blocked_ancestor() {
        use crate::cache::RetentionRole;
        // 16 pages, 3 snapshots, all 3 owned (`free_snapshot_count() == 0`):
        // - s0 (older epoch 1 ancestor) and s1 (pinned child) share alias 8..12 so evicting
        //   s0 frees zero pages.
        // - s2 (newer epoch 2 leaf) holds tail PageId(2) and alias 12..14 so evicting s2
        //   supplies both a snapshot row and usable KV pages in a single eviction.
        let mut s = super::super::tests::scheduler(2, 16, 3);
        s.share_snapshot_pages(&[8..12, 8..12, 12..14]).unwrap();
        for snap in 0..3u32 {
            s.reserve_snapshot_id(SnapshotId(snap));
            assert!(s.free_pages.remove(&PageId(snap)));
        }
        let hist_a = history_fill(1, 128);
        let anc_a = publish_at(
            &mut s,
            &hist_a,
            None,
            64,
            vec![PageId(0)],
            SnapshotId(0),
            RetentionRole::Endpoint,
            1,
        );
        let pinned_child = publish_at(
            &mut s,
            &hist_a,
            Some(anc_a),
            128,
            vec![PageId(1)],
            SnapshotId(1),
            RetentionRole::Endpoint,
            1,
        );
        s.cache.pin(pinned_child).unwrap();
        let leaf_b = publish_at(
            &mut s,
            &history_fill(2, 64),
            None,
            64,
            vec![PageId(2)],
            SnapshotId(2),
            RetentionRole::Endpoint,
            2,
        );

        // Leave exactly 3 free pages (4, 5, 6) and 0 free snapshots so ensure_resources(4, 1)
        // hits simultaneous page + snapshot exhaustion (`need_pages == 1`, `need_snapshots == 1`,
        // `free_snapshots == 0`).
        for page in [3u32, 7, 14, 15] {
            assert!(s.free_pages.remove(&PageId(page)));
        }
        assert_eq!(s.free_page_count(), 3);
        assert_eq!(s.free_snapshot_count(), 0);
        assert!(s.available_snapshot(4).is_none());

        s.ensure_resources(4, 1).unwrap();
        assert_eq!(
            s.stats().snapshot_evictions,
            1,
            "single eviction of leaf_b must satisfy both page and snapshot exhaustion"
        );
        assert!(
            s.cache.checkpoint(anc_a).is_ok(),
            "older pinned-blocked ancestor must be skipped when need_pages > 0 even with 0 free snapshots"
        );
        assert!(s.cache.checkpoint(leaf_b).is_err());
        assert_eq!(s.free_snapshot_count(), 1);
        assert_eq!(s.free_page_count(), 6);
        assert_eq!(s.available_snapshot(4), Some(SnapshotId(2)));
    }

    #[test]
    fn page_pressure_reuses_prefix_scratch_and_invalidates_on_parent_unblock() {
        use crate::cache::RetentionRole;
        // 16 pages, 5 snapshots:
        // - s0 (epoch 5): 2-child root (initially non-evictable), aliases 8..10.
        // - s1 (epoch 2): leaf child A of s0, aliases 0..0, tail PageId(1).
        // - s2 (epoch 6): leaf child B of s0 (pinned), aliases 0..0, tail PageId(2).
        // - s3 (epoch 1): older leaf sharing 8..10 with s0, no tail pages.
        // - s4 (epoch 10): newer leaf with tail PageId(4) and unique alias 12..14.
        // While s0 has 2 children, s0 blocks 8..10 so s3 frees 0 pages and s1 (epoch 2) is
        // evicted first. Retiring s1 lowers s0's child_count from 2 -> 1 so s0 becomes newly
        // evictable, unblocking 8..10: the next victim must then be s3 (epoch 1) ahead of s4!
        let mut s = super::super::tests::scheduler(2, 16, 5);
        s.share_snapshot_pages(&[8..10, 0..0, 0..0, 8..10, 12..14])
            .unwrap();
        for snap in 0..5u32 {
            s.reserve_snapshot_id(SnapshotId(snap));
        }
        for page in [0u32, 1, 2, 4] {
            assert!(s.free_pages.remove(&PageId(page)));
        }
        let mut h1 = PrefixHistory::new([9; 32]);
        h1.append(&[1; 64], &[]).unwrap();
        let mut h2 = h1.clone();
        h1.append(&[2; 64], &[]).unwrap();
        h2.append(&[3; 64], &[]).unwrap();
        let root = publish_at(
            &mut s,
            &h1,
            None,
            64,
            vec![PageId(0)],
            SnapshotId(0),
            RetentionRole::Endpoint,
            5,
        );
        let child_a = publish_at(
            &mut s,
            &h1,
            Some(root),
            128,
            vec![PageId(1)],
            SnapshotId(1),
            RetentionRole::Endpoint,
            2,
        );
        let child_b = publish_at(
            &mut s,
            &h2,
            Some(root),
            128,
            vec![PageId(2)],
            SnapshotId(2),
            RetentionRole::Endpoint,
            6,
        );
        s.cache.pin(child_b).unwrap();
        let older_shared = publish_at(
            &mut s,
            &history_fill(4, 32),
            None,
            32,
            Vec::new(),
            SnapshotId(3),
            RetentionRole::Endpoint,
            1,
        );
        let newer_leaf = publish_at(
            &mut s,
            &history_fill(5, 64),
            None,
            64,
            vec![PageId(4)],
            SnapshotId(4),
            RetentionRole::Endpoint,
            10,
        );

        let held = std::mem::take(&mut s.free_pages);
        // Prime scratch once and record its backing allocation pointer & capacity.
        let mut prefix_state = None;
        let first = s.evict_for_pressure_cached(4, 0, true, &mut prefix_state);
        assert_eq!(first.retired[0].checkpoint, child_a);
        assert!(
            prefix_state.is_none(),
            "retiring a leaf whose parent drops 2 -> 1 children must invalidate cached prefix"
        );
        let (ptr_after_first, cap_after_first) = {
            let scratch = s.freeable_prefix_scratch.borrow();
            (scratch.as_ptr(), scratch.capacity())
        };
        assert!(cap_after_first >= s.limits.pages as usize + 1);
        let update = s.cache.advance_completed(s.completed).unwrap();
        s.apply_completion(update);

        // Next eviction must observe s0 is now evictable (8..10 unblocked), so older_shared
        // (epoch 1) is chosen before newer_leaf (epoch 10) while reusing the exact same scratch.
        let second = s.evict_for_pressure_cached(4, 0, true, &mut prefix_state);
        assert_eq!(second.retired[0].checkpoint, older_shared);
        assert_eq!(
            prefix_state,
            Some(true),
            "retiring a root leaf must keep the cached prefix valid for the next victim"
        );
        let update = s.cache.advance_completed(s.completed).unwrap();
        s.apply_completion(update);

        // Third eviction hits the cached prefix directly and compacts root (epoch 5, freeing
        // 8..10) ahead of newer_leaf (epoch 10), still reusing the exact same scratch buffer.
        let third = s.evict_for_pressure_cached(4, 0, true, &mut prefix_state);
        assert_eq!(third.retired[0].checkpoint, root);
        assert!(s.cache.checkpoint(newer_leaf).is_ok());
        {
            let scratch = s.freeable_prefix_scratch.borrow();
            assert_eq!(
                scratch.as_ptr(),
                ptr_after_first,
                "prefix scratch buffer must be reused in place without heap reallocation"
            );
            assert_eq!(scratch.capacity(), cap_after_first);
        }
        s.free_pages.extend(held);
    }

    fn reference_pending_backing(
        s: &RequestScheduler,
        extra: &Reclaimable,
    ) -> (Vec<bool>, Vec<SnapshotId>) {
        let mut available = vec![false; s.limits.pages as usize];
        let mut retiring_refs = vec![0u32; available.len()];
        let mut snapshots = extra.snapshots.clone();
        for page in s.free_pages.iter().chain(&extra.pages) {
            available[page.0 as usize] = true;
        }
        for retirement in s.cache.pending_retirement() {
            for page in &retirement.pages {
                available[page.0 as usize] = true;
            }
            snapshots.push(retirement.snapshot);
        }
        for retirement in &s.retired {
            for page in &retirement.pages {
                available[page.0 as usize] = true;
            }
            snapshots.extend(retirement.snapshots.iter().flatten().copied());
        }
        for snapshot in &snapshots {
            if let Some(range) = s.snapshot_pages.get(snapshot.0 as usize) {
                for page in range.clone() {
                    retiring_refs[page as usize] += 1;
                }
            }
        }
        for (page, refs) in retiring_refs.into_iter().enumerate() {
            if refs > 0 && refs == s.page_snapshot_refs[page] {
                available[page] = true;
            }
        }
        (available, snapshots)
    }

    fn reference_projected_fits(
        s: &RequestScheduler,
        backing: &[bool],
        retiring: &[SnapshotId],
        pages: usize,
        snapshots: usize,
    ) -> bool {
        let mut candidates = s.free_snapshots.clone();
        let mut refs = s.page_snapshot_refs.clone();
        let retiring: BTreeSet<_> = retiring.iter().copied().collect();
        for snapshot in retiring {
            candidates.insert(snapshot);
            if let Some(range) = s.snapshot_pages.get(snapshot.0 as usize) {
                for page in range.clone() {
                    refs[page as usize] -= 1;
                }
            }
        }
        select_snapshots(
            backing,
            &refs,
            &s.snapshot_pages,
            &candidates,
            pages,
            snapshots,
        )
        .is_some()
    }

    /// Production-equivalent single-snapshot check for the previous cloning path without
    /// the test-only `SNAPSHOT_PAGE_VISITS` thread-local increment inside `select_snapshots`,
    /// so release microbenchmark comparisons are free of test-instrumentation bias.
    fn reference_projected_fits_uninstrumented(
        s: &RequestScheduler,
        backing: &[bool],
        retiring: &[SnapshotId],
        pages: usize,
        snapshots: usize,
    ) -> bool {
        let mut candidates = s.free_snapshots.clone();
        let mut refs = s.page_snapshot_refs.clone();
        let retiring: BTreeSet<_> = retiring.iter().copied().collect();
        for snapshot in retiring {
            candidates.insert(snapshot);
            if let Some(range) = s.snapshot_pages.get(snapshot.0 as usize) {
                for page in range.clone() {
                    refs[page as usize] -= 1;
                }
            }
        }
        let available = backing.iter().filter(|free| **free).count();
        if available < pages {
            return false;
        }
        if snapshots == 0 {
            return true;
        }
        if candidates.len() < snapshots {
            return false;
        }
        debug_assert_eq!(snapshots, 1);
        let budget = available - pages;
        let mut free = vec![0u32; backing.len() + 1];
        let mut blocked = vec![0u32; backing.len() + 1];
        for page in 0..backing.len() {
            free[page + 1] = free[page] + u32::from(backing[page]);
            blocked[page + 1] = blocked[page] + u32::from(!backing[page] && refs[page] == 0);
        }
        let span = |sum: &[u32], r: &std::ops::Range<u32>| {
            (sum[r.end as usize] - sum[r.start as usize]) as usize
        };
        let eligible: Vec<(SnapshotId, std::ops::Range<u32>, usize)> = candidates
            .iter()
            .filter_map(|&id| {
                let range = s.snapshot_pages.get(id.0 as usize).cloned().unwrap_or(0..0);
                (span(&blocked, &range) == 0).then(|| {
                    let cost = span(&free, &range);
                    (id, range, cost)
                })
            })
            .collect();
        eligible.iter().any(|&(_, _, cost)| cost <= budget)
    }

    #[test]
    fn projected_fits_after_matches_reference_across_alias_and_retirement_states() {
        let rng = &mut 0x7030_cace_0001_5eed_u64;
        let mut compared = 0usize;
        let mut fit_true = 0usize;
        let mut fit_false = 0usize;
        let mut multi_true = 0usize;
        let mut multi_false = 0usize;
        let mut empty_alias_cases = 0usize;
        let mut empty_alias_multi_dedup = 0usize;
        let mut retirement_cases = 0usize;
        let mut non_empty_extra_snapshots = 0usize;
        let mut non_empty_extra_pages = 0usize;
        let mut no_retirement_alias_fallthrough = 0usize;
        let mut zero_len_alias_cases = 0usize;
        PROJECTION_PREFIX_FALLBACKS.set(0);

        for case in 0..96usize {
            let num_pages = 8 + (lcg(rng) % 40) as u32;
            let num_snapshots = 2 + (lcg(rng) % 10) as u32;
            let mut s = super::super::tests::scheduler(2, num_pages, num_snapshots);
            let with_aliases = !case.is_multiple_of(4);
            let mut has_zero_len_alias = false;
            if with_aliases {
                let long_overlap = case % 6 == 1;
                let aliases: Vec<_> = (0..num_snapshots)
                    .map(|idx| {
                        if idx % 5 == 4 && case.is_multiple_of(2) {
                            has_zero_len_alias = true;
                            0..0
                        } else if long_overlap {
                            let start = (lcg(rng) % 3) as u32;
                            start..num_pages
                        } else {
                            let start = (lcg(rng) % (num_pages as u64 + 1)) as u32;
                            let span = (lcg(rng) % 14) as u32;
                            start..(start + span).min(num_pages)
                        }
                    })
                    .collect();
                s.share_snapshot_pages(&aliases).unwrap();
            } else {
                empty_alias_cases += 1;
            }
            if has_zero_len_alias {
                zero_len_alias_cases += 1;
            }

            // Reserve a subset of snapshots as live cache entries, pending cache
            // retirements, and retired requests, leaving some snapshots free and
            // some pages occupied by live KV (not backed by any snapshot).
            let page_tokens = s.capabilities.page_tokens;
            let mut live_checkpoints = Vec::new();
            let mut retired_checkpoints = Vec::new();
            let mut held_kv_pages = Vec::new();
            let mut history_seed = 1u32;
            let skip_retirements = case % 12 == 5;
            let reserve_count = if skip_retirements {
                0
            } else {
                1 + (lcg(rng) % num_snapshots as u64) as usize
            };
            let mut parent: Option<CheckpointId> = None;
            let mut consumed = 0usize;
            for step in 0..reserve_count {
                let Some(snap) = s.available_snapshot(0) else {
                    break;
                };
                s.reserve_snapshot_id(snap);
                let want_pages = ((lcg(rng) % 3) as usize).min(s.free_pages.len());
                match step % 4 {
                    0 | 1 => {
                        let start_new_branch = parent.is_none()
                            || lcg(rng).is_multiple_of(3)
                            || (want_pages == 0 && (consumed % page_tokens) + 1 >= page_tokens);
                        if start_new_branch {
                            parent = None;
                            consumed = 0;
                            history_seed = history_seed.wrapping_add(1);
                        }
                        let tail: Vec<PageId> = (0..want_pages)
                            .filter_map(|_| s.free_pages.pop_first())
                            .collect();
                        consumed += if want_pages == 0 {
                            1
                        } else {
                            want_pages * page_tokens
                        };
                        let history = history_fill(history_seed, consumed);
                        let id = publish_at(
                            &mut s,
                            &history,
                            parent,
                            consumed as u64,
                            tail,
                            snap,
                            crate::cache::RetentionRole::Endpoint,
                            (step as u64) + 1,
                        );
                        if lcg(rng).is_multiple_of(4) {
                            s.cache.pin(id).unwrap();
                        }
                        if lcg(rng).is_multiple_of(3) {
                            s.cache.mark_used(id, Fence(2)).unwrap();
                        }
                        parent = Some(id);
                        live_checkpoints.push(id);
                    }
                    2 => {
                        // Publish and immediately retire behind a future fence so
                        // cache.pending_retirement() is populated.
                        let retired_seed = 10_000u32 + (case as u32) * 32 + (step as u32);
                        let tail: Vec<PageId> = (0..want_pages)
                            .filter_map(|_| s.free_pages.pop_first())
                            .collect();
                        let tokens = if want_pages == 0 {
                            1
                        } else {
                            want_pages * page_tokens
                        };
                        let history = history_fill(retired_seed, tokens);
                        let id = publish_at(
                            &mut s,
                            &history,
                            None,
                            tokens as u64,
                            tail,
                            snap,
                            crate::cache::RetentionRole::Endpoint,
                            1,
                        );
                        s.cache.mark_used(id, Fence(3)).unwrap();
                        s.cache.evict_checkpoint(id).unwrap();
                        retired_checkpoints.push(id);
                    }
                    _ => {
                        // Populate self.retired with both snapshot and tail pages.
                        let tail: Vec<PageId> = (0..want_pages)
                            .filter_map(|_| s.free_pages.pop_first())
                            .collect();
                        s.retired.push(RetiredRequest {
                            image_slot: None,
                            pages: tail,
                            snapshots: [Some(snap), None, None, None, None],
                            slot: 0,
                            through: Fence(4),
                        });
                    }
                }
            }
            // Hold a few pages as live non-snapshot KV pages so blocked pages occur.
            for _ in 0..(lcg(rng) % 5) {
                if let Some(page) = s.free_pages.pop_first() {
                    held_kv_pages.push(page);
                }
            }
            if !s.cache.pending_retirement().is_empty() || !s.retired.is_empty() {
                retirement_cases += 1;
            }

            // Compare pending_page_count against reference_pending_backing.
            let (ref_backing, ref_retiring) =
                reference_pending_backing(&s, &Reclaimable::default());
            let ref_pending_pages = ref_backing.iter().filter(|&&free| free).count();
            assert_eq!(s.pending_page_count(), ref_pending_pages, "case {case}");

            // Verify checkpoint(id).is_ok() == reclaimable_if_pinned(id).is_ok() across
            // live (pinned/unpinned/mark_used), evicted-pending-retirement, and unknown ids.
            for &id in live_checkpoints
                .iter()
                .chain(&retired_checkpoints)
                .chain(std::iter::once(&CheckpointId::new(999_999)))
            {
                assert_eq!(
                    s.cache.checkpoint(id).is_ok(),
                    s.cache.reclaimable_if_pinned(id).is_ok(),
                    "case {case} checkpoint vs reclaimable_if_pinned mismatch for {id:?}"
                );
            }

            // Build candidate Reclaimable inputs: empty + one per live checkpoint.
            let mut extras = vec![Reclaimable::default()];
            for &id in &live_checkpoints {
                let reclaimable = s.cache.reclaimable_if_pinned(id).unwrap();
                if !reclaimable.snapshots.is_empty() {
                    non_empty_extra_snapshots += 1;
                }
                if !reclaimable.pages.is_empty() {
                    non_empty_extra_pages += 1;
                }
                extras.push(reclaimable);
            }

            for (extra_idx, extra) in extras.iter().enumerate() {
                let (backing, retiring) = reference_pending_backing(&s, extra);
                let avail = backing.iter().filter(|&&free| free).count();
                let mut page_budgets = vec![
                    0usize,
                    1,
                    avail.saturating_sub(2),
                    avail.saturating_sub(1),
                    avail,
                    avail + 1,
                ];
                page_budgets.sort_unstable();
                page_budgets.dedup();
                for &pages in &page_budgets {
                    for snapshots in 0..=4usize {
                        if !with_aliases
                            && snapshots >= 2
                            && s.free_snapshots.len() < snapshots
                            && s.free_snapshots.len() + retiring.len() >= snapshots
                            && avail >= pages
                        {
                            empty_alias_multi_dedup += 1;
                        }
                        if with_aliases
                            && extra.pages.is_empty()
                            && extra.snapshots.is_empty()
                            && s.cache.pending_retirement().is_empty()
                            && s.retired.is_empty()
                            && snapshots >= 1
                            && s.free_pages.len() >= pages
                        {
                            no_retirement_alias_fallthrough += 1;
                        }
                        let actual = s.projected_fits_after(extra, pages, snapshots);
                        let expected =
                            reference_projected_fits(&s, &backing, &retiring, pages, snapshots);
                        assert_eq!(
                            actual, expected,
                            "case {case} extra {extra_idx} pages {pages} snapshots {snapshots} with_aliases {with_aliases}"
                        );
                        compared += 1;
                        if actual {
                            fit_true += 1;
                            if snapshots >= 2 {
                                multi_true += 1;
                            }
                        } else {
                            fit_false += 1;
                            if snapshots >= 2 {
                                multi_false += 1;
                            }
                        }
                    }
                }
            }

            // Also verify pending_resources matches reference for default Reclaimable.
            let has_pending = !s.cache.pending_retirement().is_empty() || !s.retired.is_empty();
            for pages in [0usize, 1, ref_pending_pages, ref_pending_pages + 1] {
                for snapshots in 0..=3usize {
                    let expected = has_pending
                        && reference_projected_fits(
                            &s,
                            &ref_backing,
                            &ref_retiring,
                            pages,
                            snapshots,
                        );
                    assert_eq!(
                        s.pending_resources(pages, snapshots),
                        expected,
                        "pending_resources case {case} pages {pages} snapshots {snapshots}"
                    );
                }
            }

            // Restore held pages before dropping the fixture.
            s.free_pages.extend(held_kv_pages);
        }

        assert!(compared > 2_000, "too few comparisons: {compared}");
        assert!(fit_true > 200 && fit_false > 200);
        assert!(multi_true > 50 && multi_false > 50);
        assert!(empty_alias_cases >= 10);
        assert!(empty_alias_multi_dedup > 0);
        assert!(retirement_cases >= 40);
        assert!(non_empty_extra_snapshots > 0);
        assert!(non_empty_extra_pages > 0);
        assert!(no_retirement_alias_fallthrough > 0);
        assert!(zero_len_alias_cases > 0);
        assert!(PROJECTION_PREFIX_FALLBACKS.get() > 0);
    }

    #[test]
    fn projected_fits_after_and_export_fits_short_circuit_when_zero_snapshots_already_fit() {
        let mut s = super::super::tests::scheduler(1, 8, 3);
        s.share_snapshot_pages(&[0..4, 4..6, 6..8]).unwrap();
        let snap0 = SnapshotId(0);
        let snap1 = SnapshotId(1);
        s.reserve_snapshot_id(snap0);
        s.reserve_snapshot_id(snap1);
        let history0 = history_fill(11, 8);
        let cp = publish_at(
            &mut s,
            &history0,
            None,
            8,
            Vec::new(),
            snap0,
            crate::cache::RetentionRole::Endpoint,
            1,
        );
        // Publish a second checkpoint and evict it behind a future fence so it sits
        // in cache.pending_retirement().
        let history1 = history_fill(12, 8);
        let retired_cp = publish_at(
            &mut s,
            &history1,
            None,
            8,
            Vec::new(),
            snap1,
            crate::cache::RetentionRole::Endpoint,
            1,
        );
        s.cache.mark_used(retired_cp, Fence(5)).unwrap();
        s.cache.evict_checkpoint(retired_cp).unwrap();
        assert!(!s.cache.pending_retirement().is_empty());

        let non_empty_extra = Reclaimable {
            pages: Vec::new(),
            snapshots: vec![snap0],
        };

        // Even with non-empty extra snapshots and pending retirements, (pages = 0,
        // snapshots = 0) and any snapshots == 0 query satisfied by current free_pages (2)
        // return true without allocating or populating ProjectionScratch.
        super::sharing::EXPORT_FITS_FAST_PATH_HITS.set(0);
        assert!(s.projected_fits_after(&non_empty_extra, 0, 0));
        assert!(s.projected_fits_after(&non_empty_extra, 2, 0));
        assert!(s.export_fits(cp, None));
        assert!(!s.export_fits(retired_cp, None));
        assert!(!s.export_fits(CheckpointId::new(999), None));
        assert_eq!(
            super::sharing::EXPORT_FITS_FAST_PATH_HITS.get(),
            3,
            "export_fits(..., None) must take the O(1) fast path for live, pending-retirement, and unknown ids"
        );
        {
            let sc = s.projection_scratch.borrow();
            assert_eq!(sc.available.capacity(), 0);
            assert_eq!(sc.retiring_diff.capacity(), 0);
            assert_eq!(sc.retiring_snapshots.capacity(), 0);
            assert_eq!(sc.free_prefix.capacity(), 0);
            assert_eq!(sc.blocked_prefix.capacity(), 0);
        }

        // Asking for more pages than currently free (3 > 2) enters fill_pending_backing
        // and succeeds once snap0 (0..4) and pending-retirement snap1 (4..6) are projected free.
        assert!(s.projected_fits_after(&non_empty_extra, 8, 0));
        assert!(!s.projected_fits_after(&non_empty_extra, 9, 0));
        assert!(s.projection_scratch.borrow().available.capacity() >= 8);
    }

    #[test]
    fn projected_fits_after_deduplicates_retiring_snapshots_and_overlapping_extra_pages() {
        // Two overlapping aliases over page 0..2: snapshot 0 covers 0..2, snapshot 1
        // covers 0..2. Reserve both so page_snapshot_refs[0..2] == 2.
        let mut s = super::super::tests::scheduler(1, 4, 2);
        s.share_snapshot_pages(&[0..2, 0..2]).unwrap();
        s.reserve_snapshot_id(SnapshotId(0));
        s.reserve_snapshot_id(SnapshotId(1));

        // If snapshot 0 is mistakenly listed twice in extra.snapshots while snapshot 1
        // stays live, deduplication must count snapshot 0 once (retiring_refs == 1 < 2),
        // keeping pages 0..2 protected rather than falsely marking them free, and must
        // not double-count snapshot 0 toward snapshots == 2.
        let dup_one_owner = Reclaimable {
            pages: vec![PageId(2), PageId(2)], // overlaps free_pages
            snapshots: vec![SnapshotId(0), SnapshotId(0)],
        };
        let unique_one_owner = Reclaimable {
            pages: Vec::new(),
            snapshots: vec![SnapshotId(0)],
        };
        for pages in 0..=4 {
            for snapshots in 0..=2 {
                assert_eq!(
                    s.projected_fits_after(&dup_one_owner, pages, snapshots),
                    s.projected_fits_after(&unique_one_owner, pages, snapshots),
                    "dup vs unique mismatch pages={pages} snapshots={snapshots}"
                );
            }
        }
        assert!(s.projected_fits_after(&dup_one_owner, 2, 0));
        assert!(!s.projected_fits_after(&dup_one_owner, 3, 0));
        assert!(!s.projected_fits_after(&dup_one_owner, 0, 2));

        // Single-owner duplicate case: release snapshot 1 so page_snapshot_refs[0..2] == 1,
        // then list snapshot 0 twice. Deduplication marks 0..2 available (retiring_refs == 1)
        // identically to listing snapshot 0 once (all 4 pages become available).
        s.release_snapshot(SnapshotId(1));
        assert!(s.projected_fits_after(&dup_one_owner, 4, 0));
        assert!(!s.projected_fits_after(&dup_one_owner, 5, 0));
        for pages in 0..=4 {
            for snapshots in 0..=2 {
                assert_eq!(
                    s.projected_fits_after(&dup_one_owner, pages, snapshots),
                    s.projected_fits_after(&unique_one_owner, pages, snapshots),
                    "single-owner dup mismatch pages={pages} snapshots={snapshots}"
                );
            }
        }
    }

    #[test]
    fn projected_fits_after_prefix_fallback_and_scratch_reuse() {
        // 64 pages, 12 snapshots with long overlapping ranges so direct_budget (64)
        // is exhausted before reaching later candidates, forcing the prefix-sum
        // fallback path for snapshots == 1.
        let mut s = super::super::tests::scheduler(1, 64, 12);
        let mut aliases: Vec<std::ops::Range<u32>> = (0..10).map(|_| 0..64).collect();
        // Candidate 10 avoids page 63; candidate 11 covers only 0..4.
        aliases.push(0..63);
        aliases.push(0..4);
        s.share_snapshot_pages(&aliases).unwrap();

        // Reserve snapshot 11 into a pending-retirement cache checkpoint, and hold
        // page 63 as a live non-snapshot KV page. Because candidates 0..10 are free
        // (not reserved), page_snapshot_refs[63] == 0, so page 63 is blocked
        // (!available[63] && page_snapshot_refs[63] == 0).
        // - At keep == 0 (budget 63), candidate 0 scans pages 0..63 (63 free pages <= 63)
        //   and hits blocked page 63 on iteration 64, exhausting direct_budget (0 left)
        //   so candidates 1..=11 run via the prefix fallback where blocked_prefix rejects
        //   candidates 1..=9 on blocked > 0 and candidate 10 (0..63) fits.
        // - At keep == 59 (budget 4), candidate 0 stops at its 5th free page (leaving
        //   direct_budget == 59 < 64), deferring candidates 1..11 to the prefix fallback
        //   where candidate 11 (0..4, retiring) fits and candidates 1..10 are rejected.
        let snap11 = SnapshotId(11);
        s.reserve_snapshot_id(snap11);
        let history = history_fill(7, 8);
        let cp = publish_at(
            &mut s,
            &history,
            None,
            8,
            Vec::new(),
            snap11,
            crate::cache::RetentionRole::Endpoint,
            1,
        );
        s.cache.mark_used(cp, Fence(5)).unwrap();
        s.cache.evict_checkpoint(cp).unwrap();
        assert!(s.free_pages.remove(&PageId(63)));
        assert_eq!(s.page_snapshot_refs[63], 0);

        PROJECTION_PREFIX_FALLBACKS.set(0);
        let (ref_backing, ref_retiring) = reference_pending_backing(&s, &Reclaimable::default());
        for keep in [0usize, 58, 59, 60, 63, 64] {
            let actual = s.projected_fits_after(&Reclaimable::default(), keep, 1);
            let expected = reference_projected_fits(&s, &ref_backing, &ref_retiring, keep, 1);
            assert_eq!(actual, expected, "keep={keep}");
        }
        assert!(s.projected_fits_after(&Reclaimable::default(), 0, 1));
        assert!(s.projected_fits_after(&Reclaimable::default(), 59, 1));
        assert!(!s.projected_fits_after(&Reclaimable::default(), 60, 1));
        assert!(
            PROJECTION_PREFIX_FALLBACKS.get() >= 3,
            "prefix fallback must execute across both blocked-page and budget-exhaustion cases"
        );
        // Confirm blocked_prefix actually recorded page 63 as blocked (not all zero).
        {
            let sc = s.projection_scratch.borrow();
            assert_eq!(sc.blocked_prefix[63], 0);
            assert_eq!(sc.blocked_prefix[64], 1);
        }

        // Record pointers and capacities of all five scratch buffers after priming.
        let snapshot_ptrs = |s: &RequestScheduler| {
            let sc = s.projection_scratch.borrow();
            (
                (sc.available.as_ptr(), sc.available.capacity()),
                (sc.retiring_diff.as_ptr(), sc.retiring_diff.capacity()),
                (
                    sc.retiring_snapshots.as_ptr(),
                    sc.retiring_snapshots.capacity(),
                ),
                (sc.free_prefix.as_ptr(), sc.free_prefix.capacity()),
                (sc.blocked_prefix.as_ptr(), sc.blocked_prefix.capacity()),
            )
        };
        let initial = snapshot_ptrs(&s);
        assert!(initial.0.1 >= 64);
        assert!(initial.1.1 >= 65);
        assert!(initial.2.1 >= 1);
        assert!(initial.3.1 >= 65);
        assert!(initial.4.1 >= 65);

        // Repeated calls across snapshots 0, 1 (feasible & infeasible), 2, and
        // pending_page_count must reuse every buffer in place without reallocation.
        for _ in 0..8 {
            assert!(s.projected_fits_after(&Reclaimable::default(), 63, 0));
            assert!(s.projected_fits_after(&Reclaimable::default(), 0, 1));
            assert!(s.projected_fits_after(&Reclaimable::default(), 59, 1));
            assert!(!s.projected_fits_after(&Reclaimable::default(), 60, 1));
            assert!(s.projected_fits_after(&Reclaimable::default(), 0, 2));
            assert_eq!(s.pending_page_count(), 63);
        }
        assert_eq!(
            snapshot_ptrs(&s),
            initial,
            "projection scratch buffers must be reused in place without heap reallocation"
        );
        s.free_pages.insert(PageId(63));
    }

    /// Measure projected_fits_after vs the previous cloning implementation (without
    /// test-only TLS visit counters) at the issue #703 pool geometry (154,510 KV pages,
    /// 1,871 snapshots, 1,779 reserved snapshot ids with 1,778 in a synthetic Reclaimable,
    /// 92 free snapshots, 7 free pages).
    /// Run explicitly in release mode with output enabled:
    /// `cargo test --locked --release --manifest-path helios/Cargo.toml --features runtime-core,server --lib -- --ignored --nocapture projected_fits_cost_at_production_geometry`
    #[test]
    #[ignore = "measures cost; run explicitly in release"]
    fn projected_fits_cost_at_production_geometry() {
        const PAGES: u32 = 154_510;
        const SNAPSHOTS: u32 = 1_871;
        const RESERVED: u32 = 1_779;

        let mut s = super::super::tests::scheduler(1, PAGES, SNAPSHOTS);
        let stride = PAGES / SNAPSHOTS;
        let aliases: Vec<_> = (0..SNAPSHOTS)
            .map(|row| {
                let start = row * stride;
                start..(start + stride + 32).min(PAGES)
            })
            .collect();
        s.share_snapshot_pages(&aliases).unwrap();

        let mut reclaimable = Reclaimable::default();
        for row in 0..RESERVED {
            let id = SnapshotId(row);
            s.reserve_snapshot_id(id);
            if row > 0 {
                reclaimable.snapshots.push(id);
            }
        }
        // Leave 7 free pages matching the #703 snapshot while keeping 92 free snapshots.
        let mut held = Vec::new();
        while s.free_pages.len() > 7 {
            held.push(s.free_pages.pop_last().unwrap());
        }
        assert_eq!(s.free_snapshots.len(), (SNAPSHOTS - RESERVED) as usize);

        // Verify parity across both instrumented and uninstrumented reference functions.
        let (ref_backing, ref_retiring) = reference_pending_backing(&s, &reclaimable);
        let avail = ref_backing.iter().filter(|&&free| free).count();
        let feasible_keep = avail - 1024;
        let infeasible_keep = avail - 8;
        for (keep, snaps, want) in [
            (feasible_keep, 0, true),
            (feasible_keep, 1, true),
            (infeasible_keep, 1, false),
        ] {
            assert_eq!(s.projected_fits_after(&reclaimable, keep, snaps), want);
            assert_eq!(
                reference_projected_fits(&s, &ref_backing, &ref_retiring, keep, snaps),
                want
            );
            assert_eq!(
                reference_projected_fits_uninstrumented(
                    &s,
                    &ref_backing,
                    &ref_retiring,
                    keep,
                    snaps,
                ),
                want
            );
        }

        // Warm up both old and new paths before timing so neither pays one-time setup.
        for _ in 0..3 {
            let (b, r) = reference_pending_backing(&s, &reclaimable);
            assert!(reference_projected_fits_uninstrumented(
                &s,
                &b,
                &r,
                feasible_keep,
                1
            ));
            assert!(s.projected_fits_after(&reclaimable, feasible_keep, 1));
        }

        let rounds = 15usize;
        let median_us = |mut samples: Vec<std::time::Duration>| {
            samples.sort_unstable();
            samples[samples.len() / 2].as_secs_f64() * 1e6
        };

        let mut old_s0 = Vec::with_capacity(rounds);
        let mut new_s0 = Vec::with_capacity(rounds);
        let mut old_s1_fit = Vec::with_capacity(rounds);
        let mut new_s1_fit = Vec::with_capacity(rounds);
        let mut old_s1_no = Vec::with_capacity(rounds);
        let mut new_s1_no = Vec::with_capacity(rounds);

        // Alternate old/new execution order each round to avoid cache-warming order bias.
        for round in 0..rounds {
            if round.is_multiple_of(2) {
                let t = std::time::Instant::now();
                let (b, r) = reference_pending_backing(&s, &reclaimable);
                assert!(reference_projected_fits_uninstrumented(&s, &b, &r, feasible_keep, 0));
                old_s0.push(t.elapsed());

                let t = std::time::Instant::now();
                assert!(s.projected_fits_after(&reclaimable, feasible_keep, 0));
                new_s0.push(t.elapsed());

                let t = std::time::Instant::now();
                let (b, r) = reference_pending_backing(&s, &reclaimable);
                assert!(reference_projected_fits_uninstrumented(&s, &b, &r, feasible_keep, 1));
                old_s1_fit.push(t.elapsed());

                let t = std::time::Instant::now();
                assert!(s.projected_fits_after(&reclaimable, feasible_keep, 1));
                new_s1_fit.push(t.elapsed());

                let t = std::time::Instant::now();
                let (b, r) = reference_pending_backing(&s, &reclaimable);
                assert!(!reference_projected_fits_uninstrumented(&s, &b, &r, infeasible_keep, 1));
                old_s1_no.push(t.elapsed());

                let t = std::time::Instant::now();
                assert!(!s.projected_fits_after(&reclaimable, infeasible_keep, 1));
                new_s1_no.push(t.elapsed());
            } else {
                let t = std::time::Instant::now();
                assert!(s.projected_fits_after(&reclaimable, feasible_keep, 0));
                new_s0.push(t.elapsed());

                let t = std::time::Instant::now();
                let (b, r) = reference_pending_backing(&s, &reclaimable);
                assert!(reference_projected_fits_uninstrumented(&s, &b, &r, feasible_keep, 0));
                old_s0.push(t.elapsed());

                let t = std::time::Instant::now();
                assert!(s.projected_fits_after(&reclaimable, feasible_keep, 1));
                new_s1_fit.push(t.elapsed());

                let t = std::time::Instant::now();
                let (b, r) = reference_pending_backing(&s, &reclaimable);
                assert!(reference_projected_fits_uninstrumented(&s, &b, &r, feasible_keep, 1));
                old_s1_fit.push(t.elapsed());

                let t = std::time::Instant::now();
                assert!(!s.projected_fits_after(&reclaimable, infeasible_keep, 1));
                new_s1_no.push(t.elapsed());

                let t = std::time::Instant::now();
                let (b, r) = reference_pending_backing(&s, &reclaimable);
                assert!(!reference_projected_fits_uninstrumented(&s, &b, &r, infeasible_keep, 1));
                old_s1_no.push(t.elapsed());
            }
        }

        let (o0, n0) = (median_us(old_s0), median_us(new_s0));
        let (of, nf) = (median_us(old_s1_fit), median_us(new_s1_fit));
        let (on, nn) = (median_us(old_s1_no), median_us(new_s1_no));
        println!(
            "PROJECTED_FITS_COST pages={PAGES} snapshots={SNAPSHOTS} reserved={RESERVED} free_snapshots={} avail={avail}
             snapshots=0          before {:8.1} us  after {:8.1} us  speedup {:5.2}x
             snapshots=1 fit      before {:8.1} us  after {:8.1} us  speedup {:5.2}x
             snapshots=1 no-fit   before {:8.1} us  after {:8.1} us  speedup {:5.2}x",
            s.free_snapshots.len(),
            o0,
            n0,
            o0 / n0,
            of,
            nf,
            of / nf,
            on,
            nn,
            on / nn,
        );
        s.free_pages.extend(held);
    }

    #[test]
    fn elastic_band_refcounting_protects_straddling_boundary_and_drains_cleanly() {
        let mut s = super::super::tests::scheduler(2, 24, 4);
        // Snapshots alias strictly inside base pages [0..8).
        s.share_snapshot_pages(&[0..4, 4..8, 0..0, 0..0]).unwrap();
        // Band 1 ([8..17)) and Band 0 ([16..24)) share straddling boundary page 16!
        let bands = [
            crate::execution::ElasticBandSpec {
                band_id: 1,
                slot_start: 256,
                slot_end: 352,
                kv_pages: 8..17,
            },
            crate::execution::ElasticBandSpec {
                band_id: 0,
                slot_start: 176,
                slot_end: 256,
                kv_pages: 16..24,
            },
        ];
        s.configure_elastic_bands(&bands, 352).unwrap();
        // All 16 elastic pages [8..24) are locked out of free_pages; only base [0..8) remain.
        assert_eq!(s.free_page_count(), 8);
        assert_eq!(s.page_elastic_refs[16], 2);

        // Unlock Band 1 (352 -> 256): pages [8..16) enter free_pages, while straddling page 16
        // stays protected (refcount 2 -> 1) because Band 0 is still ExpertsOwned!
        s.unlock_elastic_band(0);
        assert_eq!(s.free_page_count(), 16);
        assert!(!s.free_pages.contains(&PageId(16)));
        assert_eq!(s.page_elastic_refs[16], 1);

        // Unlock Band 0 (256 -> 176): straddling page 16 and [17..24) now enter free_pages.
        s.unlock_elastic_band(1);
        assert_eq!(s.free_page_count(), 24);
        assert!(s.free_pages.contains(&PageId(16)));
        assert_eq!(s.page_elastic_refs[16], 0);

        // Begin drain on Band 0: pages [16..24) leave free_pages immediately.
        s.begin_drain_elastic_band(1, 100).unwrap();
        assert_eq!(s.free_page_count(), 16);
        assert_eq!(s.band_occupied_pages(1), 0);

        // Cancel drain returns unused pages cleanly.
        s.cancel_drain_elastic_band(1);
        assert_eq!(s.free_page_count(), 24);

        // Re-drain and finalize to ExpertsOwned.
        s.begin_drain_elastic_band(1, 200).unwrap();
        s.finish_drain_elastic_band(1).unwrap();
        assert_eq!(s.elastic_bands()[1].state, elastic::BandState::ExpertsOwned);
        assert_eq!(s.free_page_count(), 16);
    }

    #[test]
    fn configure_elastic_bands_rejects_snapshot_overlap() {
        let mut s = super::super::tests::scheduler(1, 16, 2);
        s.share_snapshot_pages(&[0..8, 4..10]).unwrap();
        let bands = [crate::execution::ElasticBandSpec {
            band_id: 0,
            slot_start: 176,
            slot_end: 352,
            kv_pages: 8..16,
        }];
        assert!(s.configure_elastic_bands(&bands, 352).is_err());
    }

    #[test]
    fn elastic_relocation_preserves_warm_cached_prefixes_and_finishes_drain() {
        let mut s = super::super::tests::scheduler(2, 16, 4);
        let bands = [crate::execution::ElasticBandSpec {
            band_id: 0,
            slot_start: 176,
            slot_end: 352,
            kv_pages: 8..16,
        }];
        s.configure_elastic_bands(&bands, 176).unwrap();

        let mut history = PrefixHistory::new([9; 32]);
        history.append(&(0..128u32).collect::<Vec<_>>(), &[]).unwrap();
        let snap0 = s.reserve_snapshot(0).unwrap();
        let snap1 = s.reserve_snapshot(0).unwrap();
        s.free_pages.remove(&PageId(8));
        s.free_pages.remove(&PageId(9));
        let root = s
            .cache
            .publish(
                &history,
                &Publication {
                    parent: None,
                    consumed_tokens: 64,
                    tail_pages: vec![PageId(8)],
                    snapshot: StateSnapshot {
                        id: snap0,
                        consumed_tokens: 64,
                    },
                    ready_after: Fence(0),
                },
            )
            .unwrap()
            .id();
        let _child = s
            .cache
            .publish(
                &history,
                &Publication {
                    parent: Some(root),
                    consumed_tokens: 128,
                    tail_pages: vec![PageId(9)],
                    snapshot: StateSnapshot {
                        id: snap1,
                        consumed_tokens: 128,
                    },
                    ready_after: Fence(0),
                },
            )
            .unwrap()
            .id();

        // begin_drain must NOT eagerly evict warm cached checkpoints.
        s.begin_drain_elastic_band(0, 100).unwrap();
        assert_eq!(s.band_occupied_pages(0), 2);
        assert_eq!(
            s.cache.lookup(&history).unwrap().pages,
            vec![PageId(8), PageId(9)]
        );

        let plan = s.plan_relocate_elastic_band(0).unwrap();
        assert_eq!(plan.relocated_pages(), 2);
        assert_eq!(plan.copies, vec![(8, 0), (9, 1)]);
        assert!(plan.private_remaps.is_empty());
        assert!(plan.reserved_swaps.is_empty());

        let affected = s.commit_relocate_elastic_band(plan).unwrap();
        assert!(affected.is_empty());
        assert_eq!(s.band_occupied_pages(0), 0);
        assert_eq!(
            s.cache.lookup(&history).unwrap().pages,
            vec![PageId(0), PageId(1)]
        );
        assert_eq!(s.free_page_count(), 6);
        s.finish_drain_elastic_band(0).unwrap();
        assert_eq!(s.elastic_bands()[0].state, elastic::BandState::ExpertsOwned);
    }

    #[test]
    fn elastic_relocation_moves_active_request_shared_private_and_reserved_pages_without_preemption()
    {
        let mut s = super::super::tests::scheduler(2, 16, 4);
        let bands = [crate::execution::ElasticBandSpec {
            band_id: 0,
            slot_start: 176,
            slot_end: 352,
            kv_pages: 8..16,
        }];
        s.configure_elastic_bands(&bands, 176).unwrap();

        // Seed a warm 1-page cached prefix on page 8 inside the elastic band.
        let mut history = PrefixHistory::new([9; 32]);
        history.append(&(0..64u32).collect::<Vec<_>>(), &[]).unwrap();
        let snap0 = s.reserve_snapshot(0).unwrap();
        s.free_pages.remove(&PageId(8));
        let _prefix = s
            .cache
            .publish(
                &history,
                &Publication {
                    parent: None,
                    consumed_tokens: 64,
                    tail_pages: vec![PageId(8)],
                    snapshot: StateSnapshot {
                        id: snap0,
                        consumed_tokens: 64,
                    },
                    ready_after: Fence(0),
                },
            )
            .unwrap()
            .id();

        // Temporarily hold lower pages [0..8) so the admitted request's pages land in [9..16).
        let held_lower: Vec<PageId> = (0..8).map(PageId).collect();
        for p in &held_lower {
            assert!(s.free_pages.remove(p));
        }

        // Request matches the 64-token cached prefix (`shared_pages = [8]`), and reserves
        // 2 more pages `[9, 10]` for tokens 64..128 + output inside band [8..16).
        let handle = s.admit(super::super::tests::spec(128, 16)).unwrap();
        // Move one reserved page into `private_pages` to model an active decode/prefill request
        // holding all 3 categories (`shared_pages`, `private_pages`, `reserved_pages`) in the band.
        {
            let req = s.request_mut(handle).unwrap();
            let written = req.reserved_pages.pop().unwrap();
            req.private_pages.push(written);
            assert_eq!(req.shared_pages, vec![PageId(8)]);
            assert_eq!(req.private_pages.len(), 1);
            assert!(!req.reserved_pages.is_empty());
            assert!(req.private_pages.iter().all(|p| (8..16).contains(&p.0)));
            assert!(req.reserved_pages.iter().all(|p| (8..16).contains(&p.0)));
        }

        // Return lower pages [0..8) to `free_pages` and drain band [8..16).
        s.free_pages.extend(held_lower);
        s.begin_drain_elastic_band(0, 100).unwrap();
        let occupied_before = s.band_occupied_pages(0);
        assert_eq!(occupied_before, 3);

        let plan = s.plan_relocate_elastic_band(0).unwrap();
        assert_eq!(plan.reserved_swaps.len(), 1);
        assert_eq!(plan.private_remaps.len(), 1);
        assert_eq!(plan.cache_remap.len(), 1);
        // Only written pages (`private` + `cache`) require GPU DtoD copies; `reserved` is free.
        assert_eq!(plan.relocated_pages(), 2);

        let affected = s.commit_relocate_elastic_band(plan).unwrap();
        assert_eq!(affected, vec![handle.slot as usize]);
        assert_eq!(s.band_occupied_pages(0), 0);
        assert_eq!(s.stats().preemptions, 0);
        {
            let req = s.request(handle).unwrap();
            assert!(req.shared_pages.iter().all(|p| p.0 < 8));
            assert!(req.private_pages.iter().all(|p| p.0 < 8));
            assert!(req.reserved_pages.iter().all(|p| p.0 < 8));
        }
        s.finish_drain_elastic_band(0).unwrap();
        assert_eq!(s.elastic_bands()[0].state, elastic::BandState::ExpertsOwned);
    }

    #[test]
    fn elastic_relocation_skips_non_request_pinned_checkpoint_until_unpin() {
        let mut s = super::super::tests::scheduler(1, 16, 4);
        let bands = [crate::execution::ElasticBandSpec {
            band_id: 0,
            slot_start: 176,
            slot_end: 352,
            kv_pages: 8..16,
        }];
        s.configure_elastic_bands(&bands, 176).unwrap();

        let mut history = PrefixHistory::new([9; 32]);
        history.append(&(0..64u32).collect::<Vec<_>>(), &[]).unwrap();
        let snap = s.reserve_snapshot(0).unwrap();
        s.free_pages.remove(&PageId(8));
        let id = s
            .cache
            .publish(
                &history,
                &Publication {
                    parent: None,
                    consumed_tokens: 64,
                    tail_pages: vec![PageId(8)],
                    snapshot: StateSnapshot {
                        id: snap,
                        consumed_tokens: 64,
                    },
                    ready_after: Fence(0),
                },
            )
            .unwrap()
            .id();

        // Simulate Selene outbound copy-out holding a non-request pin (`pins > request_pins`).
        s.cache.pin(id).unwrap();
        s.begin_drain_elastic_band(0, 100).unwrap();

        let blocked_plan = s.plan_relocate_elastic_band(0).unwrap();
        assert!(blocked_plan.is_empty());
        assert_eq!(s.band_occupied_pages(0), 1);

        // Once Selene copy-out completes (`unpin`), relocation proceeds cleanly.
        s.cache.unpin(id).unwrap();
        let plan = s.plan_relocate_elastic_band(0).unwrap();
        assert_eq!(plan.copies, vec![(8, 0)]);
        s.commit_relocate_elastic_band(plan).unwrap();
        assert_eq!(s.band_occupied_pages(0), 0);
        assert_eq!(s.cache.lookup(&history).unwrap().pages, vec![PageId(0)]);
        s.finish_drain_elastic_band(0).unwrap();
    }

    #[test]
    fn elastic_relocation_partial_lower_free_space_relocates_what_fits_then_allows_fallback_eviction()
    {
        let mut s = super::super::tests::scheduler(2, 16, 4);
        let bands = [crate::execution::ElasticBandSpec {
            band_id: 0,
            slot_start: 176,
            slot_end: 352,
            kv_pages: 8..16,
        }];
        s.configure_elastic_bands(&bands, 176).unwrap();

        // Two independent warm 2-page checkpoints inside band [8..16): A=[8, 9], B=[10, 11].
        let mut hist_a = PrefixHistory::new([9; 32]);
        hist_a.append(&(0..128u32).collect::<Vec<_>>(), &[]).unwrap();
        let mut hist_b = PrefixHistory::new([9; 32]);
        hist_b
            .append(&(1000..1128u32).collect::<Vec<_>>(), &[])
            .unwrap();
        let snap_a = s.reserve_snapshot(0).unwrap();
        let snap_b = s.reserve_snapshot(0).unwrap();
        for p in [8u32, 9, 10, 11] {
            s.free_pages.remove(&PageId(p));
        }
        s.cache
            .publish(
                &hist_a,
                &Publication {
                    parent: None,
                    consumed_tokens: 128,
                    tail_pages: vec![PageId(8), PageId(9)],
                    snapshot: StateSnapshot {
                        id: snap_a,
                        consumed_tokens: 128,
                    },
                    ready_after: Fence(0),
                },
            )
            .unwrap();
        s.cache
            .publish(
                &hist_b,
                &Publication {
                    parent: None,
                    consumed_tokens: 128,
                    tail_pages: vec![PageId(10), PageId(11)],
                    snapshot: StateSnapshot {
                        id: snap_b,
                        consumed_tokens: 128,
                    },
                    ready_after: Fence(0),
                },
            )
            .unwrap();

        // Leave only 2 lower free pages `[0, 1]` by occupying `[2..8)`.
        let held: Vec<PageId> = (2..8).map(PageId).collect();
        for p in &held {
            s.free_pages.remove(p);
        }

        s.begin_drain_elastic_band(0, 100).unwrap();
        assert_eq!(s.free_page_count(), 2);
        assert_eq!(s.band_occupied_pages(0), 4);

        // Relocate what fits (pages 8, 9 -> 0, 1), preserving checkpoint A completely.
        let plan = s.plan_relocate_elastic_band(0).unwrap();
        assert_eq!(plan.copies, vec![(8, 0), (9, 1)]);
        s.commit_relocate_elastic_band(plan).unwrap();
        assert_eq!(s.free_page_count(), 0);
        assert_eq!(s.band_occupied_pages(0), 2);
        assert_eq!(
            s.cache.lookup(&hist_a).unwrap().pages,
            vec![PageId(0), PageId(1)]
        );

        // Fallback eviction clears ONLY checkpoint B (`[10, 11]`), leaving relocated A intact!
        let (evicted, swapped) = s.evict_band_cache_pages(0).unwrap();
        assert_eq!(evicted, 1);
        assert!(swapped.is_empty());
        assert_eq!(s.band_occupied_pages(0), 0);
        assert_eq!(
            s.cache.lookup(&hist_a).unwrap().pages,
            vec![PageId(0), PageId(1)]
        );
        assert_eq!(s.cache.lookup(&hist_b).unwrap().checkpoint, None);
        s.finish_drain_elastic_band(0).unwrap();

    }

    #[test]
    fn dedicated_unaliased_snapshot_rows_capture_and_recycle_at_zero_free_pages() {
        let mut s = super::super::tests::scheduler(8, 16, 6);
        // Snapshots 0..2 are dedicated unaliased staging rows (0..0);
        // Snapshots 2..6 alias all 16 KV pages (4 pages each).
        s.share_snapshot_pages_with_dedicated(&[0..0, 0..0, 0..4, 4..8, 8..12, 12..16], 2)
            .unwrap();
        // Saturate 100% of GPU KV (free_pages == 0, active growable decode -> decode_growth_pages() >= 1).
        let mut active_req = super::super::tests::spec(64, 256);
        active_req.growable_output = true;
        let mut live = Vec::new();
        for i in 0..8u32 {
            let mut r = active_req.clone();
            r.prompt = vec![100 + i; 64];
            let h = s.admit(r).unwrap();
            live.push(h);
        }
        let spare: Vec<_> = s.free_pages.iter().copied().collect();
        for pg in spare {
            s.free_pages.remove(&pg);
        }
        assert_eq!(s.free_pages.len(), 0);
        {
            let r = s.request_mut(live[0]).unwrap();
            let used = std::mem::take(&mut r.reserved_pages);
            r.private_pages.extend(used);
            r.phase = RequestPhase::Decode;
            let boundary = (r.private_pages.len() as u64) * 64;
            r.consumed_tokens = boundary;
            r.scheduled_consumed = boundary;
        }
        assert!(s.decode_growth_pages() >= 1);

        // Captures #1 and #2 allocate dedicated staging rows 0 and 1 even with free_pages == 0.
        for k in 1..=2u64 {
            let rank = crate::cache::RetentionRank {
                use_epoch: k,
                role: crate::cache::RetentionRole::Endpoint,
                consumed_tokens: 32,
            };
            let snap = s
                .retain_snapshot(rank, Some(32))
                .unwrap()
                .expect("dedicated staging row must allocate at free_pages == 0");
            assert!(snap.0 < 2, "expected dedicated row 0..2, got {:?}", snap);
            let h = history_fill(10 + k as u32, 32);
            let _id = publish_at(
                &mut s,
                &h,
                None,
                32,
                Vec::new(),
                snap,
                crate::cache::RetentionRole::Endpoint,
                k,
            );
            s.completed = Fence(k);
            let upd = s.cache.advance_completed(s.completed).unwrap();
            s.apply_completion(upd);
        }
        assert_eq!(s.stats().checkpoint_skip_storage, 0);

        // Captures #3, #4, #5 arrive while free_pages == 0 and BOTH dedicated rows 0..2 are occupied:
        // must evict & recycle the oldest unpinned dedicated row cleanly instead of failing!
        for k in 3..=5u64 {
            let rank = crate::cache::RetentionRank {
                use_epoch: k,
                role: crate::cache::RetentionRole::Endpoint,
                consumed_tokens: 32,
            };
            let snap = s
                .retain_snapshot(rank, Some(32))
                .unwrap()
                .expect("must evict & recycle an occupied dedicated staging row");
            assert!(snap.0 < 2, "expected recycled dedicated row 0..2, got {:?}", snap);
            let h = history_fill(10 + k as u32, 32);
            let _id = publish_at(
                &mut s,
                &h,
                None,
                32,
                Vec::new(),
                snap,
                crate::cache::RetentionRole::Endpoint,
                k,
            );
            s.completed = Fence(k);
            let upd = s.cache.advance_completed(s.completed).unwrap();
            s.apply_completion(upd);
        }
        assert_eq!(s.stats().checkpoint_skip_storage, 0);
    }

    #[test]
    fn elastic_saturated_base_kv_with_free_elastic_pages_uses_and_recycles_dedicated_rows() {
        // Reproduces 8x RTX 4090 D SM89 S=92/88/84: base_kv [0..128) is 100% occupied by live requests so
        // ALL 64 shared snapshot rows (64..128) are blocked, while 256 elastic KV pages
        // [128..384) remain free (available_pages = 256 >> soft_keep!).
        let dedicated = 64usize;
        let total_snaps = 128u32;
        let base_pages = 128u32;
        let total_pages = 384u32;
        let mut s = super::super::tests::scheduler(16, total_pages, total_snaps);
        let mut aliases = Vec::with_capacity(total_snaps as usize);
        for _ in 0..dedicated {
            aliases.push(0..0);
        }
        for i in 0..(total_snaps as usize - dedicated) {
            if i == 0 {
                aliases.push(0..4);
            } else {
                let start = 4 + (((i - 1) * 2) as u32) % (base_pages - 8);
                aliases.push(start..(start + 4));
            }
        }
        s.share_snapshot_pages_with_dedicated(&aliases, dedicated)
            .unwrap();

        // Park an older (use_epoch=0) aliased checkpoint in shared row 64 (aliases 0..4), then
        // occupy all remaining base_kv pages [0..128) as live request KV (leaving 256 free elastic
        // pages [128..384) -> available_pages = 256 >= soft_keep!). Also take page 4..128 so all
        // shared rows 65..128 are blocked, and add an overlapping live-held page in row 64's range
        // by occupying pages 0..4 as well after publishing (Wait: row 64 owns 0..4, so let row 65
        // alias 2..6 and keep pages 4..128 occupied by live KV -> evicting row 64 frees only 0..4
        // while keeping row 64's range usable only if 0..4 are free, whereas holding another live ref
        // blocks it — even better, park row 64 with a single live-owned page by removing pages 4..128
        // and pinning a second overlapping checkpoint or keeping row 64 strictly older!).
        s.reserve_snapshot_id(SnapshotId(dedicated as u32));
        let h_old = history_fill(77, 32);
        let old_aliased = publish_at(
            &mut s,
            &h_old,
            None,
            32,
            Vec::new(),
            SnapshotId(dedicated as u32),
            crate::cache::RetentionRole::Endpoint,
            0,
        );
        // Occupy all remaining base_kv pages [4..128) as live KV so shared rows 65..128 are blocked.
        for pg in 4..base_pages {
            assert!(s.free_pages.remove(&PageId(pg)));
        }
        assert_eq!(s.free_pages.len(), 256);

        // 1. Seed 8 older S0..S7 Anchor checkpoints in dedicated rows 0..8 (like t1/t2),
        //    plus 14 concurrent active requests each holding 2 simultaneous rows (anchor_guard
        //    + ArmedCapture = 28 pinned rows, reproducing C14 auto_knee_v2_P1!).
        let mut held_active = Vec::new();
        for k in 1..=8u64 {
            let rank = crate::cache::RetentionRank {
                use_epoch: k,
                role: crate::cache::RetentionRole::Anchor,
                consumed_tokens: 32,
            };
            let snap = s
                .retain_snapshot(rank, None)
                .unwrap()
                .expect("S0..S7 anchor must allocate dedicated row");
            assert!((snap.0 as usize) < dedicated);
            let h = history_fill(100 + k as u32, 32);
            let _ = publish_at(
                &mut s,
                &h,
                None,
                32,
                Vec::new(),
                snap,
                crate::cache::RetentionRole::Anchor,
                k,
            );
            s.completed = Fence(k);
            let upd = s.cache.advance_completed(s.completed).unwrap();
            s.apply_completion(upd);
        }
        for req_idx in 0..14u64 {
            let rank = crate::cache::RetentionRank {
                use_epoch: 10 + req_idx,
                role: crate::cache::RetentionRole::Message,
                consumed_tokens: 32,
            };
            // Each of the 14 concurrent requests holds 2 rows at once (anchor_guard + Message cut).
            let q = s
                .quote_snapshots_preserving_with_budget(2, 3, 0, rank, None)
                .expect("C14 concurrent 2-row capture must succeed with 64 dedicated rows");
            let rows = s.apply_snapshot_quote(&q).unwrap().unwrap();
            assert_eq!(rows.len(), 2);
            assert!(rows.iter().all(|id| (id.0 as usize) < dedicated));
            held_active.extend(rows);
        }
        // Release the 28 active-capture rows and also park an older aliased checkpoint in row 64
        // (simulating an earlier S=96 aliased checkpoint whose base_kv is now occupied) so we
        // prove eviction prioritizes dedicated rows over blocked aliased rows even when
        // available_pages (256) >= soft_keep!
        for snap in held_active {
            s.release_snapshot(snap);
        }

        // 2. Fill all remaining dedicated rows 8..64 with unpinned published checkpoints, then
        //    run 16 more captures (#65..#80) while available_pages == 256 >= soft_keep and ALL
        //    64 shared rows (64..128) remain blocked by base_kv [0..128): every single capture
        //    must recycle an unpinned dedicated row in 1 eviction with 0 storage skips!
        for k in 9..=80u64 {
            let rank = crate::cache::RetentionRank {
                use_epoch: 100 + k,
                role: crate::cache::RetentionRole::Message,
                consumed_tokens: 32,
            };
            let q = s
                .quote_snapshots_preserving_with_budget(1, 2, 0, rank, None)
                .expect("must allocate or 1-step recycle dedicated row when base_kv is full");
            if k > dedicated as u64 {
                assert_eq!(
                    q.victims.len(),
                    1,
                    "capture #{k} must recycle an unpinned dedicated row in 1 eviction"
                );
                assert_ne!(
                    q.victims[0], old_aliased,
                    "capture #{k} must recycle an unpinned dedicated row before evicting older aliased row 64"
                );
            }
            let rows = s.apply_snapshot_quote(&q).unwrap().unwrap();
            let snap = rows[0];
            assert!(
                (snap.0 as usize) < dedicated,
                "expected dedicated row 0..{dedicated}, got {:?}",
                snap
            );
            let h = history_fill(200 + k as u32, 32);
            let _ = publish_at(
                &mut s,
                &h,
                None,
                32,
                Vec::new(),
                snap,
                crate::cache::RetentionRole::Message,
                100 + k,
            );
            s.completed = Fence(100 + k);
            let upd = s.cache.advance_completed(s.completed).unwrap();
            s.apply_completion(upd);
        }
        assert_eq!(s.stats().checkpoint_skip_storage, 0);
    }

    #[test]
    fn elastic_kv_allocation_prefers_lowest_active_band_keeping_base_kv_and_top_band_clean() {
        // Geometry: base_kv [0..8) with shared snapshot aliases, Band k=0 [8..16) (slots 88..96,
        // drained LAST on grow), Band k=1 [16..24) (slots 80..88, drained FIRST on grow).
        let mut s = super::super::tests::scheduler(4, 24, 6);
        let aliases = vec![0..0, 0..0, 0..2, 2..4, 4..6, 6..8];
        s.share_snapshot_pages_with_dedicated(&aliases, 2).unwrap();
        let bands = [
            crate::execution::ElasticBandSpec {
                band_id: 1,
                slot_start: 88,
                slot_end: 96,
                kv_pages: 8..16,
            },
            crate::execution::ElasticBandSpec {
                band_id: 0,
                slot_start: 80,
                slot_end: 88,
                kv_pages: 16..24,
            },
        ];
        // Both bands start KvOwned (shrunk to S=80).
        s.configure_elastic_bands(&bands, 80).unwrap();

        // Admit a 4-page request: pages MUST come from lowest active elastic band k=0 [8..16),
        // keeping base_kv [0..8) unpinned (shared aliased snapshots free!) AND keeping top band
        // k=1 [16..24) completely empty (0 DtoD relocations when growing 80 -> 88!).
        let h1 = s.admit(super::super::tests::spec(192, 64)).unwrap();
        let pages1 = s.request(h1).unwrap().reserved_pages.clone();
        assert!(!pages1.is_empty());
        assert!(
            pages1.iter().all(|p| (8..16).contains(&p.0)),
            "expected allocation strictly in lowest active elastic band [8..16), got {pages1:?}"
        );
        // All 8 base_kv pages [0..8) remain free, so shared aliased snapshots stay immediately usable.
        for p in 0..8u32 {
            assert!(
                s.free_pages.contains(&PageId(p)),
                "base_kv page {p} should remain free while elastic band k=0 has space"
            );
        }
        // Top band k=1 [16..24) drains with ZERO occupied pages and ZERO GPU DtoD relocations!
        s.begin_drain_elastic_band(1, 100).unwrap();
        assert_eq!(
            s.band_occupied_pages(1),
            0,
            "top band k=1 must stay empty while k=0 absorbs allocations (0 DtoD relocations)"
        );
        let plan = s.plan_relocate_elastic_band(1).unwrap();
        assert_eq!(plan.relocated_pages(), 0);
        s.finish_drain_elastic_band(1).unwrap();

        // Fill remaining pages of band k=0 [8..16) and verify seamless fallback into base_kv [0..8).
        let h2 = s.admit(super::super::tests::spec(320, 64)).unwrap();
        let pages2 = s.request(h2).unwrap().reserved_pages.clone();
        assert!(
            pages2.iter().any(|p| p.0 < 8),
            "expected fallback into base_kv [0..8) once active elastic bands fill, got {pages2:?}"
        );
    }

    #[test]
    fn ergo_exl3_ep8_17_band_quantum_1_straddling_shrink_and_grow() {
        // Exact Mia-AiLab EXL3 EP8 topology: 32 local experts, S in [12..29], 17 bands x 1 slot,
        // unequal w13(8 MiB)+w2(12 MiB)=20 MiB/slot/L -> 1,260 MiB/band -> straddling KV pages
        // (1,260 MiB / 851,968 B = 1,550.77 pages/band) plus dedicated staging snapshot rows.
        // Scaled down to 17 bands of 4.5-like straddling ranges (overlap by 1 page on every boundary)
        // with base_kv = [0..16), 4 dedicated snapshots + 2 aliased snapshots in [0..8).
        let base_pages = 16u32;
        let mut bands = Vec::with_capacity(17);
        let mut cursor = base_pages;
        for k in 0..17u32 {
            let band_id = 16 - k;
            let lo = cursor;
            let hi = cursor + 5; // 5 pages span; next band starts at hi - 1 (straddling boundary!)
            bands.push(crate::execution::ElasticBandSpec {
                band_id,
                slot_start: 12 + band_id,
                slot_end: 12 + band_id + 1,
                kv_pages: lo..hi,
            });
            cursor = hi - 1;
        }
        let total_pages = bands.last().unwrap().kv_pages.end;
        let mut s = super::super::tests::scheduler(8, total_pages, 6);
        let aliases = vec![0..0, 0..0, 0..0, 0..0, 0..4, 4..8];
        s.share_snapshot_pages_with_dedicated(&aliases, 4).unwrap();
        // Start at S = 29 (all 17 bands ExpertsOwned -> only base_kv [0..16) free).
        s.configure_elastic_bands(&bands, 29).unwrap();
        assert_eq!(s.free_pages.len(), base_pages as usize);
        // Every straddling page shared by band k and k+1 has refcount == 2.
        for pair in bands.windows(2) {
            let straddle = pair[1].kv_pages.start;
            assert_eq!(pair[0].kv_pages.end, straddle + 1);
            assert_eq!(s.page_elastic_refs[straddle as usize], 2);
        }

        // Shrink 29 -> 28 (unlock band 0 = band_id 16): straddling upper page stays locked (refcount 2->1)!
        s.unlock_elastic_band(0);
        let first_straddle = bands[1].kv_pages.start;
        assert_eq!(s.page_elastic_refs[first_straddle as usize], 1);
        assert!(!s.free_pages.contains(&PageId(first_straddle)));
        assert_eq!(s.free_pages.len(), (base_pages + 4) as usize);

        // Shrink all remaining 16 bands (28 -> 12): every single page becomes free (0 leaks).
        for idx in 1..17 {
            s.unlock_elastic_band(idx);
        }
        assert_eq!(s.free_pages.len(), total_pages as usize);
        assert!(s.page_elastic_refs.iter().all(|&r| r == 0));

        // Grow all 17 bands back in reverse order (12 -> 29): cleanly restores base_kv-only free set.
        for idx in (0..17).rev() {
            s.begin_drain_elastic_band(idx, 100 + idx as u64).unwrap();
            assert_eq!(s.band_occupied_pages(idx), 0);
            s.finish_drain_elastic_band(idx).unwrap();
        }
        assert_eq!(s.free_pages.len(), base_pages as usize);
    }

    #[test]
    fn projection_scratch_filters_elastic_bands_and_accepts_dedicated_snapshots() {
        // Integration Seam #2 (#791 ProjectionScratch + dedicated_snapshots + Elastic VMM):
        // Base KV [0..8), elastic band 0 [8..16), 2 dedicated unaliased staging rows [0..2)
        // plus 2 aliased snapshot rows [0..4), [4..8).
        let mut s = super::super::tests::scheduler(4, 16, 4);
        s.share_snapshot_pages_with_dedicated(&[0..0, 0..0, 0..4, 4..8], 2)
            .unwrap();
        let bands = [crate::execution::ElasticBandSpec {
            band_id: 0,
            slot_start: 60,
            slot_end: 64,
            kv_pages: 8..16,
        }];
        // Start with band 0 unlocked (KvOwned) -> all 16 pages free.
        s.configure_elastic_bands(&bands, 60).unwrap();
        assert_eq!(s.free_page_count(), 16);
        assert_eq!(s.active_kv_page_capacity(), 16);

        // Publish a checkpoint whose tail pages sit inside elastic band 0 [8..12) using
        // dedicated snapshot row 0 (range 0..0), and keep another checkpoint on aliased row 2.
        let snap0 = s.reserve_snapshot(0).unwrap();
        assert_eq!(snap0, SnapshotId(0));
        for p in 8..12u32 {
            assert!(s.free_pages.remove(&PageId(p)));
        }
        let h1 = history_fill(1, 256);
        let cp1 = publish_at(
            &mut s,
            &h1,
            None,
            256,
            (8..12).map(PageId).collect(),
            snap0,
            crate::cache::RetentionRole::Endpoint,
            1,
        );

        // Begin draining band 0 (`page_elastic_refs[8..16] = 1`): pages 8..16 must NEVER
        // count as available in ProjectionScratch even if `extra.pages`, `pending_retirement`,
        // or `self.retired` reference pages in 8..16!
        s.begin_drain_elastic_band(0, 100).unwrap();
        assert_eq!(s.free_page_count(), 8); // only base_kv [0..8)
        assert_eq!(s.active_kv_page_capacity(), 8);

        // 1. Reclaimable `extra.pages` from cp1 (pages 8..12) must be filtered out completely!
        let reclaimable = s.cache.reclaimable_all();
        assert_eq!(reclaimable.pages.len(), 4);
        let (avail_pages, avail_snaps) = s.pending_headroom(&reclaimable);
        assert_eq!(
            avail_pages, 8,
            "draining elastic pages in extra.pages must not inflate available_pages"
        );
        assert_eq!(avail_snaps, 4); // 3 free + 1 retiring (snap0)
        assert!(s.projected_fits_after(&reclaimable, 8, 1));
        assert!(!s.projected_fits_after(&reclaimable, 9, 0));

        // 2. Evicting cp1 while fenced in `pending_retirement` must also keep pending_page_count == 8.
        s.cache.mark_used(cp1, Fence(5)).unwrap();
        let report = s.cache.evict_overlapping_pages(8..16);
        assert_eq!(report.retired.len(), 1);
        assert_eq!(s.pending_page_count(), 8);
        assert!(s.projected_fits_after(&Reclaimable::default(), 8, 1));
        assert!(!s.projected_fits_after(&Reclaimable::default(), 9, 1));

        // 3. Dedicated unaliased snapshot rows (range 0..0) allow `projected_fits_after(..., 8, 1)`
        //    to succeed even when all 8 base_kv pages are required (`budget = 0`), whereas aliased
        //    rows [0..4) and [4..8) would consume 4 pages each and fail at `pages = 8`!
        let snap1 = s.reserve_snapshot(0).unwrap();
        assert_eq!(snap1, SnapshotId(1)); // now both dedicated rows 0 (retiring) & 1 (reserved) used
        // With snap0 retiring (unaliased), snapshots=1 still fits with pages=8!
        assert!(s.projected_fits_after(&Reclaimable::default(), 8, 1));
        // Advance fence -> snap0 becomes free, cp1 pages 8..12 stay locked (not returned to free_pages!).
        s.completed = Fence(5);
        let upd = s.cache.advance_completed(Fence(5)).unwrap();
        s.apply_completion(upd);
        assert_eq!(s.free_page_count(), 8);
        assert_eq!(s.band_occupied_pages(0), 0);
        // Reserve snap0 too -> now ONLY aliased rows 2 ([0..4)) and 3 ([4..8)) are free,
        // so pages=8, snapshots=1 MUST be false while pages=4, snapshots=1 is true!
        let snap0_again = s.reserve_snapshot(0).unwrap();
        assert_eq!(snap0_again, SnapshotId(0));
        assert!(!s.projected_fits_after(&Reclaimable::default(), 8, 1));
        assert!(s.projected_fits_after(&Reclaimable::default(), 4, 1));

        // 4. Finish draining band 0 cleanly -> zero leaks.
        s.finish_drain_elastic_band(0).unwrap();
        s.release_snapshot(snap0_again);
        s.release_snapshot(snap1);
        assert_eq!(s.free_page_count(), 8);
        assert_eq!(s.free_snapshot_count(), 4);
    }
}
