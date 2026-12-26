/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;
use crate::cache::{PrefixHistory, Publication, RetentionRole, StateSnapshot};
use std::collections::{BTreeSet, VecDeque};

type Projection = [u64; 17];
type Action = [u64; 3];

const PAGES: u32 = 8;
const DEVICE_PAGES: u32 = 2;
const COLD_HOST_PAGE: PageId = PageId(2);
const ALIASED_PAGE: PageId = PageId(4);
const COMPACT_ALIAS_PAGE: PageId = PageId(5);
const COMPACT_ANC_PAGE: PageId = PageId(6);
const COMPACT_CHILD_PAGE: PageId = PageId(7);
const MAX_DEPTH: usize = 16;

struct Fixture {
    scheduler: RequestScheduler,
    cp: CheckpointId,
    cold_cp: CheckpointId,
    anc_cp: CheckpointId,
    anc_child: CheckpointId,
    fence_origin: u64,
    reader_pin: bool,
    cold_alive: bool,
    cold_pinned: bool,
    anc_alive: bool,
    anc_pinned: bool,
    in_flight: Option<(u64, KvPageMigrationPlan)>,
    leaked: BTreeSet<PageId>,
}

impl Fixture {
    fn publish_raw(
        s: &mut RequestScheduler,
        history: &PrefixHistory,
        parent: Option<CheckpointId>,
        pages: Vec<PageId>,
        snapshot: SnapshotId,
        epoch: u64,
    ) -> CheckpointId {
        for &p in &pages {
            assert!(s.remove_free_page(p));
        }
        s.reserve_snapshot_id(snapshot);
        s.cache
            .publish_with_retention(
                history,
                &Publication {
                    parent,
                    consumed_tokens: history.token_count(),
                    tail_pages: pages,
                    snapshot: StateSnapshot {
                        id: snapshot,
                        consumed_tokens: history.token_count(),
                    },
                    ready_after: Fence(0),
                },
                RetentionRole::Endpoint,
                epoch,
            )
            .unwrap()
            .id()
    }

    fn new() -> Self {
        let mut s = tests::scheduler(2, PAGES, 4);
        s.set_device_pages(DEVICE_PAGES);
        // Snapshots 0 (cold_cp), 1 (cp), and 3 (anc_child) share host page 4 so page 4
        // remains aliased throughout; snapshot 2 (anc_cp) uniquely aliases host page 5 so
        // compacting anc_cp releases page 5 without freeing tail pages {6, 7}.
        s.share_snapshot_pages(&[4..5, 4..5, 5..6, 4..5]).unwrap();

        let mut cold_hist = PrefixHistory::new([9; 32]);
        cold_hist.append(&vec![101u32; 64], &[]).unwrap();
        let cold_cp =
            Self::publish_raw(&mut s, &cold_hist, None, vec![COLD_HOST_PAGE], SnapshotId(0), 10);

        let mut cp_hist = PrefixHistory::new([9; 32]);
        cp_hist.append(&vec![202u32; 64], &[]).unwrap();
        let cp = Self::publish_raw(&mut s, &cp_hist, None, vec![PageId(0)], SnapshotId(1), 20);

        let mut anc_hist = PrefixHistory::new([9; 32]);
        anc_hist.append(&vec![303u32; 64], &[]).unwrap();
        let anc_cp = Self::publish_raw(
            &mut s,
            &anc_hist,
            None,
            vec![COMPACT_ANC_PAGE],
            SnapshotId(2),
            30,
        );
        let mut child_hist = anc_hist.clone();
        child_hist.append(&vec![304u32; 64], &[]).unwrap();
        let anc_child = Self::publish_raw(
            &mut s,
            &child_hist,
            Some(anc_cp),
            vec![COMPACT_CHILD_PAGE],
            SnapshotId(3),
            40,
        );

        assert_eq!(s.cache.checkpoint(cold_cp).unwrap().tail_pages(), &[COLD_HOST_PAGE]);
        assert_eq!(s.cache.checkpoint(cp).unwrap().tail_pages(), &[PageId(0)]);
        assert_eq!(s.cache.checkpoint(anc_cp).unwrap().tail_pages(), &[COMPACT_ANC_PAGE]);
        assert_eq!(
            s.cache.checkpoint(anc_child).unwrap().tail_pages(),
            &[COMPACT_CHILD_PAGE]
        );
        assert_eq!(s.page_snapshot_refs[ALIASED_PAGE.0 as usize], 3);
        assert_eq!(s.page_snapshot_refs[COMPACT_ALIAS_PAGE.0 as usize], 1);
        let fence_origin = s.completed().0;
        Self {
            scheduler: s,
            cp,
            cold_cp,
            anc_cp,
            anc_child,
            fence_origin,
            reader_pin: false,
            cold_alive: true,
            cold_pinned: false,
            anc_alive: true,
            anc_pinned: false,
            in_flight: None,
            leaked: BTreeSet::new(),
        }
    }

    fn logical_fence(&self, fence: Fence) -> u64 {
        fence.0.saturating_sub(self.fence_origin)
    }

    fn cp_page(&self) -> PageId {
        let tail = self.scheduler.cache.checkpoint(self.cp).unwrap().tail_pages();
        assert_eq!(tail.len(), 1);
        tail[0]
    }

    fn cold_last_use(&self) -> u64 {
        if !self.cold_alive {
            return 0;
        }
        let cold = self.scheduler.cache.checkpoint(self.cold_cp).unwrap();
        self.logical_fence(cold.last_use_fence())
    }

    fn anc_last_use(&self) -> u64 {
        if !self.anc_alive {
            return 0;
        }
        let anc = self.scheduler.cache.checkpoint(self.anc_cp).unwrap();
        self.logical_fence(anc.last_write_fence())
    }

    fn mask(pages: impl IntoIterator<Item = PageId>) -> u64 {
        pages.into_iter().map(|p| 1u64 << p.0).sum()
    }

    fn is_aliased_host_page(&self, page: PageId) -> bool {
        page == ALIASED_PAGE || (self.anc_alive && page == COMPACT_ALIAS_PAGE)
    }

    fn projection(&self) -> Projection {
        let cp = self.scheduler.cache.checkpoint(self.cp).unwrap();
        let (mig_dir, mig_src, mig_dst) = match &self.in_flight {
            Some((dir, plan)) => {
                assert_eq!(plan.pairs.len(), 1);
                (*dir, plan.pairs[0].0.0 as u64, plan.pairs[0].1.0 as u64)
            }
            None => (0, 0, 0),
        };
        [
            self.logical_fence(self.scheduler.cache.completed()),
            self.logical_fence(cp.last_use_fence()),
            self.cp_page().0 as u64,
            cp.pin_count(),
            u64::from(self.reader_pin),
            mig_dir,
            mig_src,
            mig_dst,
            Self::mask(self.scheduler.free_pages.iter().copied()),
            Self::mask(self.leaked.iter().copied()),
            0,
            u64::from(self.cold_alive),
            u64::from(self.cold_pinned),
            self.cold_last_use(),
            u64::from(self.anc_alive),
            u64::from(self.anc_pinned),
            self.anc_last_use(),
        ]
    }

    fn assert_invariants_and_rejections(&self) {
        assert_eq!(
            self.scheduler.free_device_page_count(),
            self.scheduler
                .free_pages
                .range(..PageId(self.scheduler.device_page_capacity()))
                .count(),
            "incremental free_device_pages counter drifted from free_pages"
        );
        let cp_page = self.cp_page();
        let cp = self.scheduler.cache.checkpoint(self.cp).unwrap();
        let done = self.scheduler.cache.completed();
        let last_use = cp.last_use_fence();
        let free: BTreeSet<PageId> = self.scheduler.free_pages.iter().copied().collect();
        let reserved: BTreeSet<PageId> = self
            .in_flight
            .iter()
            .flat_map(|(_, plan)| plan.pairs.iter().map(|&(_, dst)| dst))
            .collect();

        // Partition check: every physical page belongs to exactly one owner set.
        assert!(!free.contains(&ALIASED_PAGE), "snapshot-aliased page returned to free_pages");
        assert!(!free.contains(&cp_page), "checkpoint page also in free_pages");
        assert!(!reserved.contains(&cp_page), "checkpoint page also reserved");
        assert!(!self.leaked.contains(&cp_page), "checkpoint page also leaked");
        assert!(free.is_disjoint(&reserved), "reserved destination still in free_pages");
        assert!(free.is_disjoint(&self.leaked), "leaked destination returned to free_pages");
        assert!(reserved.is_disjoint(&self.leaked), "reserved destination overlaps leaked");

        let mut union = BTreeSet::new();
        union.insert(cp_page);
        if self.cold_alive {
            let cold = self.scheduler.cache.checkpoint(self.cold_cp).unwrap();
            assert_eq!(cold.tail_pages(), &[COLD_HOST_PAGE]);
            assert_eq!(cold.pin_count(), u64::from(self.cold_pinned));
            assert_ne!(cp_page, COLD_HOST_PAGE);
            assert!(!free.contains(&COLD_HOST_PAGE));
            assert!(!reserved.contains(&COLD_HOST_PAGE));
            assert!(!self.leaked.contains(&COLD_HOST_PAGE));
            union.insert(COLD_HOST_PAGE);
        } else {
            assert!(self.scheduler.cache.checkpoint(self.cold_cp).is_err());
        }
        let anc_child = self.scheduler.cache.checkpoint(self.anc_child).unwrap();
        assert_eq!(anc_child.pin_count(), u64::from(self.anc_pinned));
        if self.anc_alive {
            let anc = self.scheduler.cache.checkpoint(self.anc_cp).unwrap();
            assert_eq!(anc.tail_pages(), &[COMPACT_ANC_PAGE]);
            assert_eq!(anc.pin_count(), u64::from(self.anc_pinned));
            assert_eq!(anc_child.tail_pages(), &[COMPACT_CHILD_PAGE]);
            assert_eq!(self.scheduler.page_snapshot_refs[COMPACT_ALIAS_PAGE.0 as usize], 1);
            assert!(!free.contains(&COMPACT_ALIAS_PAGE));
            assert!(!reserved.contains(&COMPACT_ALIAS_PAGE));
            assert!(!self.leaked.contains(&COMPACT_ALIAS_PAGE));
            assert_ne!(cp_page, COMPACT_ALIAS_PAGE);
            union.insert(COMPACT_ALIAS_PAGE);
        } else {
            assert!(self.scheduler.cache.checkpoint(self.anc_cp).is_err());
            assert_eq!(
                anc_child.tail_pages(),
                &[COMPACT_ANC_PAGE, COMPACT_CHILD_PAGE],
                "compaction must preserve ancestor KV pages in its heir"
            );
            assert_eq!(self.scheduler.page_snapshot_refs[COMPACT_ALIAS_PAGE.0 as usize], 0);
        }
        for chain_page in [COMPACT_ANC_PAGE, COMPACT_CHILD_PAGE] {
            assert_ne!(cp_page, chain_page);
            assert!(!free.contains(&chain_page), "compacted ancestor KV page freed");
            assert!(!reserved.contains(&chain_page));
            assert!(!self.leaked.contains(&chain_page));
            union.insert(chain_page);
        }
        union.insert(ALIASED_PAGE);
        union.extend(&free);
        union.extend(&reserved);
        union.extend(&self.leaked);
        let expected_all: BTreeSet<PageId> = (0..PAGES).map(PageId).collect();
        assert_eq!(union, expected_all, "page conservation violated");

        // Snapshot-aliased page 4 must never hold migrated checkpoint data or be leaked.
        let expected_alias_refs = if self.cold_alive { 3 } else { 2 };
        assert_eq!(
            self.scheduler.page_snapshot_refs[ALIASED_PAGE.0 as usize],
            expected_alias_refs
        );
        assert_ne!(cp_page, ALIASED_PAGE, "checkpoint remapped onto aliased page");
        assert!(!reserved.contains(&ALIASED_PAGE), "aliased page reserved as migration destination");
        assert!(!self.leaked.contains(&ALIASED_PAGE), "aliased page leaked");

        // Check direct cache.remap_tail_pages rejections transactionally.
        let mut cloned_cache = self.scheduler.cache.clone();
        assert!(cloned_cache.remap_tail_pages(self.cp, &[(cp_page, cp_page)]).is_err());
        assert!(cloned_cache.remap_tail_pages(self.cp, &[(cp_page, PageId(PAGES))]).is_err());
        if cp.pin_count() > 0 || last_use > done {
            if let Some(&dst) = free.iter().find(|&&p| !self.is_aliased_host_page(p)) {
                assert!(
                    cloned_cache.remap_tail_pages(self.cp, &[(cp_page, dst)]).is_err(),
                    "remap_tail_pages accepted pinned or non-quiescent checkpoint"
                );
            }
        }
        assert_eq!(
            cloned_cache.checkpoint(self.cp).unwrap().tail_pages(),
            cp.tail_pages(),
            "rejected remap_tail_pages mutated checkpoint"
        );

        // Verify begin_device_demotion/promotion never return a plan when pinned, active, or
        // when no unaliased free host page, compactable quiescent host-snapshot ancestor, or
        // unpinned quiescent colder host checkpoint is available.
        let has_host_free = free
            .iter()
            .any(|&p| p.0 >= DEVICE_PAGES && !self.is_aliased_host_page(p));
        let anc_compactable = self.anc_alive
            && !self.anc_pinned
            && self.anc_last_use() <= self.logical_fence(done);
        let cold_evictable = self.cold_alive
            && !self.cold_pinned
            && self.cold_last_use() <= self.logical_fence(done);
        let mut probe_demote = Self::replay_probe(self);
        if cp.pin_count() > 0
            || last_use > done
            || cp_page.0 >= DEVICE_PAGES
            || (!has_host_free && !anc_compactable && !cold_evictable)
        {
            assert!(
                probe_demote.scheduler.begin_device_demotion(1).unwrap().is_none(),
                "begin_device_demotion illegally offered a plan (aliased/pinned/non-quiescent)"
            );
            if self.anc_alive {
                assert!(
                    probe_demote.scheduler.cache.checkpoint(self.anc_cp).is_ok(),
                    "blocked demotion must not compact pinned or non-quiescent host-snapshot ancestor"
                );
            }
            if self.cold_alive {
                assert!(
                    probe_demote.scheduler.cache.checkpoint(self.cold_cp).is_ok(),
                    "blocked demotion must not evict pinned or non-quiescent cold host checkpoint"
                );
            }
        } else if !has_host_free && !anc_compactable && self.anc_alive && cold_evictable {
            // Compaction is blocked by pin/quiescence while cold leaf eviction is eligible:
            // demotion must leave anc_cp untouched and evict cold_cp.
            let plan = probe_demote
                .scheduler
                .begin_device_demotion(1)
                .unwrap()
                .expect("blocked compaction should fall back to colder host leaf eviction");
            assert!(
                probe_demote.scheduler.cache.checkpoint(self.anc_cp).is_ok(),
                "pinned or non-quiescent host-snapshot ancestor must not be compacted"
            );
            assert_eq!(plan.pairs, vec![(cp_page, COLD_HOST_PAGE)]);
        }
        let mut probe_promote = Self::replay_probe(self);
        if cp.pin_count() > 0
            || last_use > done
            || cp_page.0 < DEVICE_PAGES
            || !free.iter().any(|&p| p.0 < DEVICE_PAGES && !self.is_aliased_host_page(p))
        {
            assert!(
                probe_promote.scheduler.begin_device_promotion(self.cp, 1).unwrap().is_none(),
                "begin_device_promotion illegally offered a plan"
            );
        }
    }

    fn clone_state(&self) -> Self {
        let mut s = tests::scheduler(2, PAGES, 4);
        s.set_device_pages(DEVICE_PAGES);
        s.share_snapshot_pages(&[4..5, 4..5, 5..6, 4..5]).unwrap();
        s.cache = self.scheduler.cache.clone();
        s.completed = self.scheduler.completed;
        s.free_pages = self.scheduler.free_pages.clone();
        s.free_device_pages = self.scheduler.free_device_pages;
        s.free_snapshots = self.scheduler.free_snapshots.clone();
        s.page_snapshot_refs = self.scheduler.page_snapshot_refs.clone();
        s.stats = self.scheduler.stats;
        Self {
            scheduler: s,
            cp: self.cp,
            cold_cp: self.cold_cp,
            anc_cp: self.anc_cp,
            anc_child: self.anc_child,
            fence_origin: self.fence_origin,
            reader_pin: self.reader_pin,
            cold_alive: self.cold_alive,
            cold_pinned: self.cold_pinned,
            anc_alive: self.anc_alive,
            anc_pinned: self.anc_pinned,
            in_flight: self.in_flight.clone(),
            leaked: self.leaked.clone(),
        }
    }

    fn replay_probe(other: &Self) -> Self {
        other.clone_state()
    }

    fn actions(&self) -> Vec<Action> {
        let mut out = Vec::new();
        let cp = self.scheduler.cache.checkpoint(self.cp).unwrap();
        let done = self.logical_fence(self.scheduler.cache.completed());
        let last_use = self.logical_fence(cp.last_use_fence());
        assert_eq!(
            self.scheduler.free_device_page_count(),
            self.scheduler
                .free_pages
                .range(..PageId(self.scheduler.device_page_capacity()))
                .count(),
            "incremental free_device_pages counter drifted from free_pages"
        );
        let cp_page = self.cp_page();
        let has_host_free = self
            .scheduler
            .free_pages
            .iter()
            .any(|&p| p.0 >= DEVICE_PAGES && !self.is_aliased_host_page(p));
        let has_device_free = self
            .scheduler
            .free_pages
            .iter()
            .any(|&p| p.0 < DEVICE_PAGES && !self.is_aliased_host_page(p));
        let anc_compactable = self.anc_alive && !self.anc_pinned && self.anc_last_use() <= done;

        match &self.in_flight {
            None => {
                if cp.pin_count() == 0 && last_use <= done {
                    if cp_page.0 < DEVICE_PAGES {
                        if has_host_free {
                            out.push([1, 0, 0]);
                        } else if anc_compactable {
                            out.push([16, 0, 0]);
                        } else if self.cold_alive
                            && !self.cold_pinned
                            && self.cold_last_use() <= done
                        {
                            out.push([12, 0, 0]);
                        }
                    }
                    if cp_page.0 >= DEVICE_PAGES && has_device_free {
                        out.push([3, 0, 0]);
                    }
                }
            }
            Some((1, _)) => {
                out.push([2, 0, 0]);
                out.push([5, 0, 0]);
                out.push([6, 0, 0]);
            }
            Some((2, _)) => {
                out.push([4, 0, 0]);
                out.push([5, 0, 0]);
                out.push([6, 0, 0]);
            }
            _ => unreachable!(),
        }
        if !self.reader_pin {
            out.push([7, 0, 0]);
        }
        if self.reader_pin {
            for fence in (last_use + 1)..=2 {
                out.push([8, 0, fence]);
            }
            out.push([9, 0, 0]);
        }
        if self.cold_alive {
            if !self.cold_pinned {
                out.push([13, 0, 0]);
            } else {
                for fence in (self.cold_last_use() + 1)..=2 {
                    out.push([14, 0, fence]);
                }
                out.push([15, 0, 0]);
            }
        }
        if self.anc_alive {
            if !self.anc_pinned {
                out.push([17, 0, 0]);
            } else {
                if self.anc_last_use() == 0 && done == 0 {
                    out.push([18, 0, 1]);
                }
                out.push([19, 0, 0]);
            }
        }
        for fence in (done + 1)..=2 {
            out.push([10, 0, fence]);
        }
        out
    }

    fn apply(&mut self, action: Action) {
        match action[0] {
            1 => {
                let plan = self
                    .scheduler
                    .begin_device_demotion(1)
                    .unwrap()
                    .expect("expected demotion plan");
                assert_eq!(plan.checkpoint, self.cp);
                assert_eq!(plan.pairs.len(), 1);
                assert!(!self.is_aliased_host_page(plan.pairs[0].1));
                if self.anc_alive {
                    assert!(
                        self.scheduler.cache.checkpoint(self.anc_cp).is_ok(),
                        "demotion must not compact host-snapshot ancestor while a free host page exists"
                    );
                }
                if self.cold_alive {
                    assert!(
                        self.scheduler.cache.checkpoint(self.cold_cp).is_ok(),
                        "demotion must not evict cold host checkpoint while a free host page exists"
                    );
                }
                self.in_flight = Some((1, plan));
            }
            16 => {
                assert!(self.anc_alive && !self.anc_pinned);
                let plan = self
                    .scheduler
                    .begin_device_demotion(1)
                    .unwrap()
                    .expect("expected host-full demotion plan compacting host-snapshot ancestor");
                assert_eq!(plan.checkpoint, self.cp);
                assert_eq!(plan.pairs.len(), 1);
                assert_eq!(plan.pairs[0].1, COMPACT_ALIAS_PAGE);
                assert!(
                    self.scheduler.cache.checkpoint(self.anc_cp).is_err(),
                    "host-full demotion must have compacted host-snapshot ancestor"
                );
                if self.cold_alive {
                    assert!(
                        self.scheduler.cache.checkpoint(self.cold_cp).is_ok(),
                        "lossless host-snapshot compaction must precede cold host leaf eviction"
                    );
                }
                self.anc_alive = false;
                self.anc_pinned = false;
                self.in_flight = Some((1, plan));
            }
            12 => {
                assert!(self.cold_alive && !self.cold_pinned);
                let plan = self
                    .scheduler
                    .begin_device_demotion(1)
                    .unwrap()
                    .expect("expected host-full demotion plan evicting colder host checkpoint");
                assert_eq!(plan.checkpoint, self.cp);
                assert_eq!(plan.pairs.len(), 1);
                assert_eq!(plan.pairs[0].1, COLD_HOST_PAGE);
                assert!(
                    self.scheduler.cache.checkpoint(self.cold_cp).is_err(),
                    "host-full demotion must have evicted colder host checkpoint"
                );
                if self.anc_alive {
                    assert!(
                        self.scheduler.cache.checkpoint(self.anc_cp).is_ok(),
                        "blocked host-snapshot ancestor must remain intact during leaf eviction fallback"
                    );
                }
                self.cold_alive = false;
                self.cold_pinned = false;
                self.in_flight = Some((1, plan));
            }
            2 => {
                let (dir, plan) = self.in_flight.take().unwrap();
                assert_eq!(dir, 1);
                let cp = self.scheduler.cache.checkpoint(self.cp).unwrap();
                let quiescent = !self.reader_pin
                    && self.logical_fence(cp.last_use_fence())
                        <= self.logical_fence(self.scheduler.cache.completed());
                let batch = KvPageMigrationBatch {
                    pairs: plan.pairs.clone(),
                    required_fence: plan.required_fence,
                    plans: vec![plan],
                };
                let moved = self
                    .scheduler
                    .commit_device_demotion_batch_lenient(batch)
                    .unwrap();
                assert_eq!(moved, usize::from(quiescent));
            }
            3 => {
                let batch = self
                    .scheduler
                    .begin_device_promotion(self.cp, 1)
                    .unwrap()
                    .expect("expected promotion plan");
                assert_eq!(batch.plans.len(), 1);
                assert_eq!(batch.pairs, batch.plans[0].pairs);
                let plan = batch.plans.into_iter().next().unwrap();
                assert_eq!(plan.checkpoint, self.cp);
                assert_eq!(plan.pairs.len(), 1);
                assert!(!self.is_aliased_host_page(plan.pairs[0].1));
                self.in_flight = Some((2, plan));
            }
            4 => {
                let (dir, plan) = self.in_flight.take().unwrap();
                assert_eq!(dir, 2);
                let cp = self.scheduler.cache.checkpoint(self.cp).unwrap();
                let quiescent = !self.reader_pin
                    && self.logical_fence(cp.last_use_fence())
                        <= self.logical_fence(self.scheduler.cache.completed());
                let batch = KvPageMigrationBatch {
                    pairs: plan.pairs.clone(),
                    required_fence: plan.required_fence,
                    plans: vec![plan],
                };
                let moved = self
                    .scheduler
                    .commit_device_promotion_lenient(batch)
                    .unwrap();
                assert_eq!(moved, usize::from(quiescent));
            }
            5 => {
                let (_, plan) = self.in_flight.take().unwrap();
                let dst = plan.pairs[0].1;
                self.scheduler.abort_kv_migration(plan, true).unwrap();
                assert!(
                    self.scheduler.free_pages.contains(&dst),
                    "confirmed-drain abort must return destination page to free_pages"
                );
            }
            6 => {
                let (_, plan) = self.in_flight.take().unwrap();
                let dst = plan.pairs[0].1;
                self.scheduler.abort_kv_migration(plan, false).unwrap();
                assert!(
                    !self.scheduler.free_pages.contains(&dst),
                    "unconfirmed-drain abort must not return destination page to free_pages"
                );
                self.leaked.insert(dst);
            }
            7 => {
                assert!(!self.reader_pin);
                self.scheduler.cache.pin(self.cp).unwrap();
                self.reader_pin = true;
            }
            8 => {
                assert!(self.reader_pin);
                self.scheduler
                    .cache
                    .mark_used(self.cp, Fence(self.fence_origin + action[2]))
                    .unwrap();
            }
            9 => {
                assert!(self.reader_pin);
                self.scheduler.cache.unpin(self.cp).unwrap();
                self.reader_pin = false;
            }
            10 => {
                let _ = self
                    .scheduler
                    .cache
                    .advance_completed(Fence(self.fence_origin + action[2]))
                    .unwrap();
            }
            13 => {
                assert!(self.cold_alive && !self.cold_pinned);
                self.scheduler.cache.pin(self.cold_cp).unwrap();
                self.cold_pinned = true;
            }
            14 => {
                assert!(self.cold_alive && self.cold_pinned);
                self.scheduler
                    .cache
                    .mark_used(self.cold_cp, Fence(self.fence_origin + action[2]))
                    .unwrap();
            }
            15 => {
                assert!(self.cold_alive && self.cold_pinned);
                self.scheduler.cache.unpin(self.cold_cp).unwrap();
                self.cold_pinned = false;
            }
            17 => {
                assert!(self.anc_alive && !self.anc_pinned);
                // Pin via the child so ancestor.pins == 1 while ancestor.direct_pins == 0,
                // proving compaction checks total pins rather than direct_pins.
                self.scheduler.cache.pin(self.anc_child).unwrap();
                self.anc_pinned = true;
            }
            18 => {
                assert!(self.anc_alive && self.anc_pinned);
                self.scheduler
                    .cache
                    .mark_used(self.anc_child, Fence(self.fence_origin + action[2]))
                    .unwrap();
            }
            19 => {
                assert!(self.anc_alive && self.anc_pinned);
                self.scheduler.cache.unpin(self.anc_child).unwrap();
                self.anc_pinned = false;
            }
            _ => unreachable!(),
        }
    }
}

#[test]
fn kv_migration_matches_model() {
    let initial = Fixture::new();
    initial.assert_invariants_and_rejections();
    let initial_proj = initial.projection();
    let mut queue = VecDeque::from([(initial, 0usize)]);
    let mut visited = BTreeSet::from([initial_proj]);
    let mut edges = BTreeSet::new();
    let mut demotions = 0usize;
    let mut host_snapshot_compactions = 0usize;
    let mut host_snapshot_blocked_states = 0usize;
    let mut cold_host_evictions = 0usize;
    let mut cold_host_blocked_states = 0usize;
    let mut promotions = 0usize;
    let mut drained_aborts = 0usize;
    let mut unconfirmed_aborts = 0usize;
    let mut aliased_exhaustion_states = 0usize;

    while let Some((fixture, depth)) = queue.pop_front() {
        let before = fixture.projection();
        edges.insert((before, [11, 0, 0], before));
        let done = fixture.logical_fence(fixture.scheduler.cache.completed());
        let has_host_free = fixture
            .scheduler
            .free_pages
            .iter()
            .any(|&p| p.0 >= DEVICE_PAGES && !fixture.is_aliased_host_page(p));
        if fixture.in_flight.is_none() && fixture.cp_page().0 < DEVICE_PAGES && !has_host_free {
            if fixture.anc_alive && (fixture.anc_pinned || fixture.anc_last_use() > done) {
                host_snapshot_blocked_states += 1;
            }
            if !fixture.anc_alive && !fixture.cold_alive {
                aliased_exhaustion_states += 1;
            } else if fixture.cold_alive
                && (fixture.cold_pinned || fixture.cold_last_use() > done)
                && (!fixture.anc_alive || fixture.anc_pinned || fixture.anc_last_use() > done)
            {
                cold_host_blocked_states += 1;
            }
        }
        if depth == MAX_DEPTH {
            continue;
        }
        for action in fixture.actions() {
            let mut next = fixture.clone_state();
            next.apply(action);
            let after = next.projection();
            match action[0] {
                2 => demotions += 1,
                4 => promotions += 1,
                5 => drained_aborts += 1,
                6 => unconfirmed_aborts += 1,
                12 => cold_host_evictions += 1,
                16 => host_snapshot_compactions += 1,
                _ => {}
            }
            edges.insert((before, action, after));
            if visited.insert(after) {
                next.assert_invariants_and_rejections();
                queue.push_back((next, depth + 1));
            }
        }
    }

    assert!(demotions > 0, "no demotion commits observed");
    assert!(
        host_snapshot_compactions > 0,
        "no host-full snapshot-ancestor compactions observed"
    );
    assert!(
        host_snapshot_blocked_states > 0,
        "never reached state where host-snapshot compaction was blocked by pin or non-quiescent fence"
    );
    assert!(cold_host_evictions > 0, "no host-full cold-checkpoint evictions observed");
    assert!(
        cold_host_blocked_states > 0,
        "never reached state where host-full demotion was blocked by pinned/non-quiescent cold host checkpoint"
    );
    assert!(promotions > 0, "no promotion commits observed");
    assert!(drained_aborts > 0, "no drained aborts observed");
    assert!(unconfirmed_aborts > 0, "no unconfirmed-drain aborts observed");
    assert!(
        aliased_exhaustion_states > 0,
        "never reached state where only aliased host page remained free"
    );

    for (before, action, after) in &edges {
        println!(
            "KV_MIGRATION_EDGE [{:?},{:?},{:?}]",
            before.as_slice(),
            action.as_slice(),
            after.as_slice()
        );
    }
    println!(
        "KV_MIGRATION_COVERAGE states={} edges={} demotions={} host_snapshot_compactions={} host_snapshot_blocked_states={} cold_host_evictions={} cold_host_blocked_states={} promotions={} drained_aborts={} unconfirmed_aborts={} aliased_exhaustion_states={}",
        visited.len(),
        edges.len(),
        demotions,
        host_snapshot_compactions,
        host_snapshot_blocked_states,
        cold_host_evictions,
        cold_host_blocked_states,
        promotions,
        drained_aborts,
        unconfirmed_aborts,
        aliased_exhaustion_states
    );
}
