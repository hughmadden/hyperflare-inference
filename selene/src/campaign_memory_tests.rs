/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;
use std::sync::Arc;
use std::time::{Duration, Instant};

#[cfg(feature = "codec")]
#[test]
fn t019_async_host_codec_counts_outbound_records_until_stored() {
    use crate::shared::codec::Plan;
    use crate::testing::{CodecCopier, GpuMemory};

    let layout = Layout::new(&[geometry(PT, &[("kv", PAGE)], PAGE)]).unwrap();
    let gpu = GpuMemory::default();
    let plan = Arc::new(Plan::new(PAGE as usize, &[]).unwrap());
    let copier = CodecCopier::new(layout, [9; 32], plan.clone(), plan, gpu.clone())
        .with_async_host_codec(true)
        .shared();
    let pool = SlabPool::new(PAGE, 4, 0).unwrap();
    let mut store = MemoryStore::new(IDENTITY, pool, copier).unwrap();
    for id in 1..=2u32 {
        gpu.pages
            .lock()
            .unwrap()
            .insert(id, vec![1; PAGE as usize]);
        gpu.rows
            .lock()
            .unwrap()
            .insert(id, vec![2; PAGE as usize]);
        let checkpoint = published(&history(PT, id), PT, None, id, id);
        assert_eq!(store.store(&checkpoint).unwrap(), StoreOutcome::Queued);
    }

    let deadline = Instant::now() + Duration::from_secs(5);
    let mut events = Vec::new();
    while events.len() < 2 {
        assert!(Instant::now() < deadline, "{events:?}");
        store.poll(&mut events).unwrap();
        assert_eq!(store.stats().outbound_in_flight + events.len(), 2);
        std::thread::yield_now();
    }
    for event in events {
        assert!(matches!(
            event,
            StoreEvent::Stored { result: Ok(_), .. }
        ));
    }
    store.close().unwrap();
}

#[test]
fn t021_saturated_warm_l1_retirement_evicts_cold_leaves_and_makes_progress() {
    let geom = [geometry(PT, &[("kv", PAGE)], ROW)];
    // Three chained records (1 page + 1 row = 2 slots each) fill all 6 warm slots.
    // The downstream cascade is stalled: all records are announced and eligible
    // for pool retirement, but no transfer ever completes.
    let mut core = Core::new(IDENTITY, host_pool(6), Layout::new(&geom).unwrap(), false);
    core.set_spill(true);
    let chain = history(3 * PT, 100);
    let root = published(&chain, PT, None, 0, 1);
    let mid = published(&chain, 2 * PT, Some(PT), 0, 2);
    let leaf = published(&chain, 3 * PT, Some(2 * PT), 0, 3);
    for cp in [&root, &mid, &leaf] {
        assert!(core.store(cp).unwrap());
        finish(&mut core);
    }
    announce_all(&mut core);
    assert_eq!(core.reclaimable_clean_slots(), 0);

    // A single held tip pins its entire 3-record ancestor chain (all 6 slots,
    // 100% of retention), which must be recognized as saturating even with
    // held.len() == 1.
    assert!(core.retire_for(3));
    assert_eq!(core.held.len(), 1, "one long chain hold must saturate");
    assert!(
        core.retirement_saturated(),
        "one chain hold pinning >=80% of retention must count as saturated"
    );

    // Needs 3 warm slots (2 pages + row) while every local warm slot is pinned
    // by the stalled retirement. Saturated fallback must evict cold local leaves
    // and make progress instead of returning Retry(Slabs).
    let incoming_h = history(2 * PT, 999);
    let incoming = published(&incoming_h, 2 * PT, None, 200, 200);
    assert!(
        core.store(&incoming).unwrap(),
        "saturated warm-L1 retirement pinned all local DRAM and returned Retry(Slabs); cold local leaves must still evict to make progress"
    );
}


#[test]
fn t021_retry_predicate_accounts_chained_fallback_eviction() {
    let geom = [geometry(PT, &[("kv", PAGE)], ROW)];
    // Three chained records fill all six warm slots (1 page + 1 row each).
    let mut core = Core::new(IDENTITY, host_pool(6), Layout::new(&geom).unwrap(), false);
    core.set_spill(true);
    let chain = history(3 * PT, 610);
    let root = published(&chain, PT, None, 0, 1);
    let mid = published(&chain, 2 * PT, Some(PT), 0, 2);
    let leaf = published(&chain, 3 * PT, Some(2 * PT), 0, 3);
    for cp in [&root, &mid, &leaf] {
        assert!(core.store(cp).unwrap());
        finish(&mut core);
    }
    announce_all(&mut core);
    assert!(core.retire_for(3));
    assert_eq!(core.held.len(), 1);
    assert!(core.retirement_saturated());

    // Needs 4 slots (3 pages + row). The old predicate counted only the
    // currently exposed held leaf (2 slots) and refused the retry even though
    // successive fallback evictions expose mid then root (6 slots total).
    let incoming_h = history(3 * PT, 611);
    let incoming = published(&incoming_h, 3 * PT, None, 200, 200);
    let needed = core.layout.record_slots(3, true);
    assert_eq!(needed, 4);
    assert!(core.can_retry_slabs(&incoming));
    assert!(
        core.store(&incoming).unwrap(),
        "retry predicate and allocation must agree on chained fallback capacity"
    );
    assert!(!core.index.contains(&leaf.key), "leaf must be evicted first");
    assert!(!core.index.contains(&mid.key), "evicting leaf must expose mid");
    assert!(core.index.contains(&root.key), "root remains after four slots were freed");
}

#[test]
fn t021_real_cascade_handoff_with_completion_withheld_reclaims_held_chain() {
    use crate::pool::cascade::Cascade;
    use crate::pool::{
        Announcer, HostPin, IndexEntry, LookupTicket, PoolEvent, PoolFetch, PoolPort, PutRequest,
        Tier,
    };
    use crate::{ExportChain, ExportId, ExportRefusal};
    use crate::testing::SimulatedGpu;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct WithholdingPool {
        next_id: u64,
        requests: Vec<(u64, PutRequest)>,
        cancelled: Vec<u64>,
        peeks: Arc<AtomicUsize>,
    }
    impl PoolPort for WithholdingPool {
        fn begin_lookup(&self, _: &dyn crate::History, _: u64) -> LookupTicket {
            unreachable!()
        }
        fn fetch(&mut self, _: PoolFetch) -> Result<u64> {
            unreachable!()
        }
        fn poll(&mut self, _: &mut Vec<PoolEvent>) -> Result<()> {
            Ok(())
        }
        fn saved(&self, _: IndexEntry) {}
        fn evicted(&self, _: PrefixKey, _: Tier, _: Option<IndexEntry>) {}
        fn evictions_lost(&self) {}
        fn put(&mut self, request: PutRequest) -> Result<u64> {
            self.next_id += 1;
            let id = self.next_id;
            self.requests.push((id, request));
            self.peeks.fetch_add(1, Ordering::SeqCst);
            Ok(id)
        }
        fn cancel_put(&mut self, id: u64) {
            self.cancelled.push(id);
        }
        fn announcer(&self) -> Announcer {
            unreachable!()
        }
        fn host_pinned(&mut self, _: ExportId, _: Box<dyn HostPin>) {}
        fn export_pinned(&mut self, _: ExportId, _: ExportChain) {}
        fn export_refused(&mut self, _: ExportId, _: ExportRefusal) {}
        fn close(&mut self) -> Result<()> {
            Ok(())
        }
        fn ready(&self) -> bool {
            true
        }
    }

    let geom = [geometry(PT, &[("kv", PAGE)], ROW)];
    let layout = Layout::new(&geom).unwrap();
    let intake = crate::offload::intake_slots(&layout, 1);
    let pool = crate::slab::SlabPool::new(PAGE, 6 + intake, intake).unwrap();
    let (transfers, gpu) = SimulatedGpu::shared_mapped(&geom).unwrap();
    let mut store = MemoryStore::new(IDENTITY, pool, transfers).unwrap();
    let announcer = Announcer::new(Arc::new(tokio::sync::Notify::new()));
    store.announce_records(announcer).unwrap();
    store.core.set_spill(true);

    for page in 0..3u32 {
        gpu.pages.lock().unwrap().insert(page, vec![page as u8 + 1; PAGE as usize]);
        gpu.rows.lock().unwrap().insert(page + 1, vec![page as u8 + 2; ROW as usize]);
    }
    let chain = history(3 * PT, 620);
    let root = published(&chain, PT, None, 0, 1);
    let mid = published(&chain, 2 * PT, Some(PT), 0, 2);
    let leaf = published(&chain, 3 * PT, Some(2 * PT), 0, 3);
    let deadline = Instant::now() + Duration::from_secs(5);
    for cp in [&root, &mid, &leaf] {
        assert_eq!(store.store(cp).unwrap(), StoreOutcome::Queued);
        while store.announced_sums(&cp.key).is_none() {
            assert!(Instant::now() < deadline, "record was not announced");
            store.poll(&mut Vec::new()).unwrap();
            std::thread::yield_now();
        }
    }
    assert!(store.core.retire_for(3));
    assert_eq!(store.core.retiring.len(), 1);

    let mut cascade = Cascade::new(&layout);
    let mut manager = WithholdingPool {
        next_id: 0,
        requests: Vec::new(),
        cancelled: Vec::new(),
        peeks: Arc::new(AtomicUsize::new(0)),
    };
    cascade.pump(&mut store, &mut manager);
    assert!(
        store.core.retiring.is_empty(),
        "cascade consumed the retirement queue"
    );
    assert!(store.core.handed_off.contains(&leaf.key));
    assert_eq!(manager.requests.len(), 1, "root put started and completion withheld");
    assert_eq!(manager.peeks.load(Ordering::SeqCst), 1);

    // The cascade never completes the root put. Local saturated fallback must
    // still revoke the handed-off leaf hold and evict the chain levels it can.
    let incoming_h = history(3 * PT, 621);
    let incoming = published(&incoming_h, 3 * PT, None, 200, 200);
    assert!(
        store.can_retry_slabs(&incoming),
        "handed-off saturation must remain retryable after the cascade consumed the queue"
    );
    assert_eq!(
        store.store(&incoming).unwrap(),
        StoreOutcome::Queued,
        "local fallback must reclaim handed-off chain slots with completion withheld"
    );
    assert!(!store.index().contains(&leaf.key));
    assert!(!store.index().contains(&mid.key));
    assert!(
        store.core.held.is_empty(),
        "abandoned handed-off hold must no longer pin the local tier"
    );
    cascade.pump(&mut store, &mut manager);
    assert!(
        manager.peeks.load(Ordering::SeqCst) == 1,
        "holding the put must not be reported as progress to the cascade"
    );
    drop(manager);
    let _ = store.poll(&mut Vec::new());
    let _ = store.close();
}


#[test]
fn t021_handoff_tracks_active_export_pin_and_requests_put_cancellation() {
    use crate::pool::cascade::Cascade;
    use crate::pool::{
        Announcer, HostPin, IndexEntry, LookupTicket, PoolEvent, PoolFetch, PoolPort, PutOutcome,
        PutRequest, Tier,
    };
    use crate::testing::SimulatedGpu;
    use crate::{ExportChain, ExportId, ExportRefusal};
    use std::collections::HashMap;

    struct CancelPool {
        next_id: u64,
        pending: HashMap<u64, PutRequest>,
        cancelled: Vec<u64>,
        outcome: Option<(u64, PutOutcome)>,
    }
    impl PoolPort for CancelPool {
        fn begin_lookup(&self, _: &dyn crate::History, _: u64) -> LookupTicket {
            unreachable!()
        }
        fn fetch(&mut self, _: PoolFetch) -> Result<u64> {
            unreachable!()
        }
        fn poll(&mut self, _: &mut Vec<PoolEvent>) -> Result<()> {
            Ok(())
        }
        fn saved(&self, _: IndexEntry) {}
        fn evicted(&self, _: PrefixKey, _: Tier, _: Option<IndexEntry>) {}
        fn evictions_lost(&self) {}
        fn put(&mut self, request: PutRequest) -> Result<u64> {
            self.next_id += 1;
            let id = self.next_id;
            self.pending.insert(id, request);
            Ok(id)
        }
        fn cancel_put(&mut self, id: u64) {
            self.cancelled.push(id);
            // Simulates a fenced transport dropping its copy and source pin.
            if self.pending.remove(&id).is_some() {
                self.outcome = Some((id, PutOutcome::Cancelled));
            }
        }
        fn announcer(&self) -> Announcer {
            unreachable!()
        }
        fn host_pinned(&mut self, _: ExportId, _: Box<dyn HostPin>) {}
        fn export_pinned(&mut self, _: ExportId, _: ExportChain) {}
        fn export_refused(&mut self, _: ExportId, _: ExportRefusal) {}
        fn close(&mut self) -> Result<()> {
            Ok(())
        }
        fn ready(&self) -> bool {
            true
        }
    }

    let geom = [geometry(PT, &[("kv", PAGE)], ROW)];
    let layout = Layout::new(&geom).unwrap();
    let intake = crate::offload::intake_slots(&layout, 1);
    let pool = crate::slab::SlabPool::new(PAGE, 2 + intake, intake).unwrap();
    let (transfers, gpu) = SimulatedGpu::shared_mapped(&geom).unwrap();
    let mut store = MemoryStore::new(IDENTITY, pool, transfers).unwrap();
    let announcer = Announcer::new(Arc::new(tokio::sync::Notify::new()));
    store.announce_records(announcer).unwrap();
    store.core.set_spill(true);
    gpu.pages.lock().unwrap().insert(0, vec![7; PAGE as usize]);
    gpu.rows.lock().unwrap().insert(1, vec![8; ROW as usize]);

    let cp = published(&history(PT, 700), PT, None, 0, 1);
    assert_eq!(store.store(&cp).unwrap(), StoreOutcome::Queued);
    let deadline = Instant::now() + Duration::from_secs(5);
    while store.announced_sums(&cp.key).is_none() {
        assert!(Instant::now() < deadline);
        store.poll(&mut Vec::new()).unwrap();
        std::thread::yield_now();
    }
    assert!(store.core.retire_for(1));
    let mut cascade = Cascade::new(&layout);
    let mut manager = CancelPool {
        next_id: 0,
        pending: HashMap::new(),
        cancelled: Vec::new(),
        outcome: None,
    };
    cascade.pump(&mut store, &mut manager);
    let put_id = *manager.pending.keys().next().expect("active put submitted");
    assert!(store.core.handed_off.contains(&cp.key));
    assert_eq!(store.index()[&cp.key].pins(), 2, "hold plus active export pin");
    assert_eq!(
        store.core.fallback_removable_slots(),
        0,
        "a handed-off hold with an extra export pin is not immediately removable"
    );

    let incoming = published(&history(PT, 701), PT, None, 10, 2);
    assert!(store.can_retry_slabs(&incoming));
    assert_eq!(store.store(&incoming).unwrap(), StoreOutcome::Retry(StoreReason::Slabs));
    cascade.pump(&mut store, &mut manager);
    assert_eq!(manager.cancelled, vec![put_id], "cascade must cancel active put");
    let (id, outcome) = manager.outcome.take().unwrap();
    assert_eq!(id, put_id);
    assert!(cascade.ended(&mut store, id, &outcome));
    let _ = store.poll(&mut Vec::new());
    assert_eq!(store.index()[&cp.key].pins(), 0);
    assert!(store.core.held.is_empty());
    assert!(store.core.handed_off.is_empty());
    assert_eq!(store.store(&incoming).unwrap(), StoreOutcome::Queued);
    let _ = store.poll(&mut Vec::new());
    let _ = store.close();
}


#[test]
fn t021_active_predecessor_put_in_flight_with_wedged_descendant_requests_cancellation() {
    use crate::pool::cascade::Cascade;
    use crate::pool::{
        Announcer, HostPin, IndexEntry, LookupTicket, PoolEvent, PoolFetch, PoolPort, PutOutcome,
        PutRequest, Tier,
    };
    use crate::testing::SimulatedGpu;
    use crate::{ExportChain, ExportId, ExportRefusal};
    use std::collections::HashMap;

    struct PredecessorPool {
        next_id: u64,
        pending: HashMap<u64, PutRequest>,
        submitted: Vec<(u64, PrefixKey)>,
        cancelled: Vec<u64>,
        outcomes: HashMap<u64, PutOutcome>,
    }
    impl PoolPort for PredecessorPool {
        fn begin_lookup(&self, _: &dyn crate::History, _: u64) -> LookupTicket {
            unreachable!()
        }
        fn fetch(&mut self, _: PoolFetch) -> Result<u64> {
            unreachable!()
        }
        fn poll(&mut self, _: &mut Vec<PoolEvent>) -> Result<()> {
            Ok(())
        }
        fn saved(&self, _: IndexEntry) {}
        fn evicted(&self, _: PrefixKey, _: Tier, _: Option<IndexEntry>) {}
        fn evictions_lost(&self) {}
        fn put(&mut self, request: PutRequest) -> Result<u64> {
            self.next_id += 1;
            let id = self.next_id;
            self.submitted.push((id, request.key));
            self.pending.insert(id, request);
            Ok(id)
        }
        fn cancel_put(&mut self, id: u64) {
            self.cancelled.push(id);
            // Dropping the queued request releases its export pin, matching a
            // fenced transport that answers with `Cancelled`.
            if self.pending.remove(&id).is_some() {
                self.outcomes.insert(id, PutOutcome::Cancelled);
            }
        }
        fn announcer(&self) -> Announcer {
            unreachable!()
        }
        fn host_pinned(&mut self, _: ExportId, _: Box<dyn HostPin>) {}
        fn export_pinned(&mut self, _: ExportId, _: ExportChain) {}
        fn export_refused(&mut self, _: ExportId, _: ExportRefusal) {}
        fn close(&mut self) -> Result<()> {
            Ok(())
        }
        fn ready(&self) -> bool {
            true
        }
    }

    let geom = [geometry(PT, &[("kv", PAGE)], ROW)];
    let layout = Layout::new(&geom).unwrap();
    let intake = crate::offload::intake_slots(&layout, 1);
    let pool = crate::slab::SlabPool::new(PAGE, 6 + intake, intake).unwrap();
    let (transfers, gpu) = SimulatedGpu::shared_mapped(&geom).unwrap();
    let mut store = MemoryStore::new(IDENTITY, pool, transfers).unwrap();
    let announcer = Announcer::new(Arc::new(tokio::sync::Notify::new()));
    store.announce_records(announcer).unwrap();
    store.core.set_spill(true);
    for page in 0..3u32 {
        gpu.pages.lock().unwrap().insert(page, vec![page as u8 + 1; PAGE as usize]);
        gpu.rows.lock().unwrap().insert(page + 1, vec![page as u8 + 2; ROW as usize]);
    }
    let chain = history(3 * PT, 720);
    let root = published(&chain, PT, None, 0, 1);
    let mid = published(&chain, 2 * PT, Some(PT), 0, 2);
    let leaf = published(&chain, 3 * PT, Some(2 * PT), 0, 3);
    let deadline = Instant::now() + Duration::from_secs(5);
    for cp in [&root, &mid, &leaf] {
        assert_eq!(store.store(cp).unwrap(), StoreOutcome::Queued);
        while store.announced_sums(&cp.key).is_none() {
            assert!(Instant::now() < deadline, "record was not announced");
            store.poll(&mut Vec::new()).unwrap();
            std::thread::yield_now();
        }
    }
    assert!(store.core.retire_for(3));
    let mut cascade = Cascade::new(&layout);
    let mut manager = PredecessorPool {
        next_id: 0,
        pending: HashMap::new(),
        submitted: Vec::new(),
        cancelled: Vec::new(),
        outcomes: HashMap::new(),
    };
    cascade.pump(&mut store, &mut manager);
    let (put_id, put_key) = *manager
        .submitted
        .first()
        .expect("predecessor put submitted");
    assert_eq!(
        put_key, root.key,
        "the active put targets the predecessor chain root, not the descended leaf"
    );
    assert_eq!(store.index()[&root.key].pins(), 1, "predecessor export pin");
    assert_eq!(
        store.index()[&leaf.key].pins(),
        1,
        "leaf carries only its local retirement hold; the active put pins ancestors"
    );

    // The descendant move waits behind the predecessor put. Local saturated
    // fallback revokes the leaf hold locally and abandons the handoff; the
    // cascade must cancel the still-active predecessor put so its ancestor pin
    // cannot retain the chain forever.
    let incoming = published(&history(3 * PT, 721), 3 * PT, None, 200, 200);
    assert!(store.can_retry_slabs(&incoming));
    assert_eq!(store.store(&incoming).unwrap(), StoreOutcome::Queued);
    assert!(!store.index().contains(&leaf.key));
    assert!(!store.index().contains(&mid.key));
    assert!(store.index().contains(&root.key));
    assert_eq!(
        store.index()[&root.key].pins(),
        1,
        "predecessor export pin still holds the root before cancellation is pumped"
    );

    cascade.pump(&mut store, &mut manager);
    assert_eq!(
        manager.cancelled,
        vec![put_id],
        "abandoned handoff must request cancellation of the active predecessor put"
    );
    assert!(manager.pending.is_empty());
    assert!(store.core.handed_off.is_empty());
    // Prevent poll maintenance from starting a fresh local retirement of the
    // now-unpinned root before inspecting the released export pin.
    store.core.set_spill(false);
    let _ = store.poll(&mut Vec::new());
    assert_eq!(
        store.index()[&root.key].pins(),
        0,
        "fenced cancellation released the predecessor chain export pin"
    );
    assert_eq!(
        cascade.in_progress(),
        1,
        "discarded move metadata waits for the terminal cancellation event"
    );

    // The late `Cancelled` completion is consumed without reviving the move or
    // notifying a second local retirement.
    let outcome = manager.outcomes.remove(&put_id).unwrap();
    assert!(cascade.ended(&mut store, put_id, &outcome));
    assert_eq!(cascade.in_progress(), 0);
    assert_eq!(store.index()[&root.key].pins(), 0);
    assert!(store.core.held.is_empty());
    let _ = store.poll(&mut Vec::new());
    let _ = store.close();
}

#[test]
fn t021_predecessor_cancellation_delayed_ack_frees_root_for_full_capacity_restore() {
    use crate::pool::cascade::Cascade;
    use crate::pool::{
        Announcer, HostPin, IndexEntry, LookupTicket, PoolEvent, PoolFetch, PoolPort, PutOutcome,
        PutRequest, Tier,
    };
    use crate::testing::SimulatedGpu;
    use crate::{ExportChain, ExportId, ExportRefusal};
    use std::collections::HashMap;

    struct DelayedPredecessorPool {
        next_id: u64,
        pending: HashMap<u64, PutRequest>,
        submitted: Vec<(u64, PrefixKey)>,
        cancelled: Vec<u64>,
    }
    impl PoolPort for DelayedPredecessorPool {
        fn begin_lookup(&self, _: &dyn crate::History, _: u64) -> LookupTicket {
            unreachable!()
        }
        fn fetch(&mut self, _: PoolFetch) -> Result<u64> {
            unreachable!()
        }
        fn poll(&mut self, _: &mut Vec<PoolEvent>) -> Result<()> {
            Ok(())
        }
        fn saved(&self, _: IndexEntry) {}
        fn evicted(&self, _: PrefixKey, _: Tier, _: Option<IndexEntry>) {}
        fn evictions_lost(&self) {}
        fn put(&mut self, request: PutRequest) -> Result<u64> {
            self.next_id += 1;
            let id = self.next_id;
            self.submitted.push((id, request.key));
            self.pending.insert(id, request);
            Ok(id)
        }
        fn cancel_put(&mut self, id: u64) {
            // Delayed acknowledgement: cancellation is requested but the put
            // keeps its export pin until the terminal outcome is delivered.
            self.cancelled.push(id);
        }
        fn announcer(&self) -> Announcer {
            unreachable!()
        }
        fn host_pinned(&mut self, _: ExportId, _: Box<dyn HostPin>) {}
        fn export_pinned(&mut self, _: ExportId, _: ExportChain) {}
        fn export_refused(&mut self, _: ExportId, _: ExportRefusal) {}
        fn close(&mut self) -> Result<()> {
            Ok(())
        }
        fn ready(&self) -> bool {
            true
        }
    }

    let geom = [geometry(PT, &[("kv", PAGE)], ROW)];
    let layout = Layout::new(&geom).unwrap();
    let intake = crate::offload::intake_slots(&layout, 1);
    let pool = crate::slab::SlabPool::new(PAGE, 6 + intake, intake).unwrap();
    let (transfers, gpu) = SimulatedGpu::shared_mapped(&geom).unwrap();
    let mut store = MemoryStore::new(IDENTITY, pool, transfers).unwrap();
    let announcer = Announcer::new(Arc::new(tokio::sync::Notify::new()));
    store.announce_records(announcer).unwrap();
    store.core.set_spill(true);
    for page in 0..3u32 {
        gpu.pages.lock().unwrap().insert(page, vec![page as u8 + 1; PAGE as usize]);
        gpu.rows.lock().unwrap().insert(page + 1, vec![page as u8 + 2; ROW as usize]);
    }
    let chain = history(3 * PT, 730);
    let root = published(&chain, PT, None, 0, 1);
    let mid = published(&chain, 2 * PT, Some(PT), 0, 2);
    let leaf = published(&chain, 3 * PT, Some(2 * PT), 0, 3);
    let deadline = Instant::now() + Duration::from_secs(5);
    for cp in [&root, &mid, &leaf] {
        assert_eq!(store.store(cp).unwrap(), StoreOutcome::Queued);
        while store.announced_sums(&cp.key).is_none() {
            assert!(Instant::now() < deadline, "record was not announced");
            store.poll(&mut Vec::new()).unwrap();
            std::thread::yield_now();
        }
    }
    assert!(store.core.retire_for(3));
    let mut cascade = Cascade::new(&layout);
    let mut manager = DelayedPredecessorPool {
        next_id: 0,
        pending: HashMap::new(),
        submitted: Vec::new(),
        cancelled: Vec::new(),
    };
    cascade.pump(&mut store, &mut manager);
    let (put_id, put_key) = *manager.submitted.first().expect("predecessor put submitted");
    assert_eq!(put_key, root.key);
    assert_eq!(store.index()[&root.key].pins(), 1);

    // Demand the full six retention slots (five pages plus the row) so the
    // root itself must become reclaimable, not just the descendant records.
    let incoming_h = history(5 * PT, 731);
    let incoming = published(&incoming_h, 5 * PT, None, 200, 200);
    assert_eq!(layout.record_slots(5, true), 6);
    assert!(
        store.can_retry_slabs(&incoming),
        "scheduler predicate must accept the deferred publication before the first cancellation"
    );
    assert_eq!(store.store(&incoming).unwrap(), StoreOutcome::Retry(StoreReason::Slabs));
    assert!(store.index().contains(&root.key));
    assert_eq!(
        store.index()[&root.key].pins(),
        1,
        "active predecessor export pin still holds the root before cancellation"
    );
    cascade.pump(&mut store, &mut manager);
    assert_eq!(manager.cancelled, vec![put_id]);
    assert!(manager.pending.contains_key(&put_id), "cancel acknowledgement delayed");
    assert_eq!(
        store.index()[&root.key].pins(),
        1,
        "delayed cancellation acknowledgement keeps the root export pin live"
    );
    assert_eq!(
        store.store(&incoming).unwrap(),
        StoreOutcome::Retry(StoreReason::Slabs),
        "root capacity is unavailable until the delayed cancellation pin is released"
    );
    assert!(store.index().contains(&root.key));

    // Deliver the delayed terminal cancellation; its discard is keyed by put
    // identity and the root pin is released. Descendants were already
    // reclaimed while the predecessor stalled, leaving the root as the only
    // resident record.
    let request = manager.pending.remove(&put_id).unwrap();
    drop(request);
    assert!(cascade.ended(&mut store, put_id, &PutOutcome::Cancelled));
    assert_eq!(cascade.in_progress(), 0);
    let _ = store.poll(&mut Vec::new());
    assert_eq!(store.index()[&root.key].pins(), 0);
    assert!(store.core.held.is_empty());
    assert!(store.core.spill, "spilling must stay enabled through admission");
    assert!(store.index().contains(&root.key));
    assert!(!store.index().contains(&mid.key));
    assert!(!store.index().contains(&leaf.key));

    // The unpinned root is announced, unpersisted and spill-eligible, so the
    // normal cascade pump can retire it again while the downstream manager
    // stalls. The renewed hold pins all occupied local retention (2 of 6
    // slots, below 80% of total capacity), which must still count as saturated.
    assert!(store.core.retire_for(2), "root must be eligible for renewed retirement");
    assert_eq!(store.core.held.len(), 1);
    cascade.pump(&mut store, &mut manager);
    let (renewed_id, renewed_key) = *manager
        .submitted
        .last()
        .expect("renewed predecessor put submitted");
    assert_ne!(renewed_id, put_id);
    assert_eq!(renewed_key, root.key);
    assert!(manager.pending.contains_key(&renewed_id), "renewed downstream stall");
    assert!(store.core.handed_off.contains(&root.key));
    assert_eq!(
        store.index()[&root.key].pins(),
        2,
        "renewed hold plus active export pin"
    );
    assert!(
        store.can_retry_slabs(&incoming),
        "scheduler retry predicate must stay live across the renewed stall"
    );

    // Retrying admission must reach fallback/cancellation and request
    // cancellation of the renewed put instead of exiting before the fallback.
    assert_eq!(
        store.store(&incoming).unwrap(),
        StoreOutcome::Retry(StoreReason::Slabs)
    );
    cascade.pump(&mut store, &mut manager);
    assert_eq!(manager.cancelled, vec![put_id, renewed_id]);
    assert!(
        store.core.retirement_saturated(),
        "a hold pinning all occupied retention must count as saturated even below 80% of capacity"
    );
    assert!(manager.pending.contains_key(&renewed_id), "renewed cancel acknowledgement delayed");
    assert_eq!(
        store.index()[&root.key].pins(),
        2,
        "delayed renewed cancellation keeps the root export pin live"
    );
    assert_eq!(
        store.store(&incoming).unwrap(),
        StoreOutcome::Retry(StoreReason::Slabs),
        "root capacity stays unavailable until the renewed delayed ack arrives"
    );

    // Deliver the delayed renewed cancellation acknowledgement. The failed put
    // releases its hold and export pin and backs spilling off until the cascade
    // pump marks the manager ready again.
    let renewed_request = manager.pending.remove(&renewed_id).unwrap();
    drop(renewed_request);
    assert!(cascade.ended(&mut store, renewed_id, &PutOutcome::Cancelled));
    assert_eq!(cascade.in_progress(), 0);
    let _ = store.poll(&mut Vec::new());
    assert_eq!(store.index()[&root.key].pins(), 0);
    assert!(store.core.held.is_empty());
    assert!(store.core.handed_off.is_empty());
    assert!(!store.core.spill, "failed put backoff disables spill until the cascade is ready");

    // Advance the cascade clock past its retry backoff and pump normally so
    // spilling is enabled again for the six-slot publication.
    cascade.now = Some(Instant::now() + Duration::from_millis(100));
    cascade.pump(&mut store, &mut manager);
    assert!(store.core.spill, "cascade pump must re-enable spilling when ready");
    assert!(store.can_retry_slabs(&incoming));
    assert_eq!(
        store.store(&incoming).unwrap(),
        StoreOutcome::Queued,
        "six-slot publication must queue with spilling enabled after renewed retirement"
    );
    assert!(store.core.spill, "spilling remains enabled on the queued success path");
    assert!(store.index().contains(&incoming.key));
    assert!(!store.index().contains(&root.key), "root must be evicted under full demand");
    assert!(!store.index().contains(&mid.key));
    assert!(!store.index().contains(&leaf.key));
    let _ = store.poll(&mut Vec::new());
    let _ = store.close();
}

#[test]
fn t021_deferred_full_capacity_publication_retries_single_pin_descendant_handoff() {
    use crate::pool::cascade::Cascade;
    use crate::pool::{
        Announcer, HostPin, IndexEntry, LookupTicket, PoolEvent, PoolFetch, PoolPort, PutOutcome,
        PutRequest, Tier,
    };
    use crate::testing::SimulatedGpu;
    use crate::{ExportChain, ExportId, ExportRefusal};
    use std::collections::HashMap;

    struct DelayedPredecessorPool {
        next_id: u64,
        pending: HashMap<u64, PutRequest>,
        submitted: Vec<(u64, PrefixKey)>,
        cancelled: Vec<u64>,
    }
    impl PoolPort for DelayedPredecessorPool {
        fn begin_lookup(&self, _: &dyn crate::History, _: u64) -> LookupTicket {
            unreachable!()
        }
        fn fetch(&mut self, _: PoolFetch) -> Result<u64> {
            unreachable!()
        }
        fn poll(&mut self, _: &mut Vec<PoolEvent>) -> Result<()> {
            Ok(())
        }
        fn saved(&self, _: IndexEntry) {}
        fn evicted(&self, _: PrefixKey, _: Tier, _: Option<IndexEntry>) {}
        fn evictions_lost(&self) {}
        fn put(&mut self, request: PutRequest) -> Result<u64> {
            self.next_id += 1;
            let id = self.next_id;
            self.submitted.push((id, request.key));
            self.pending.insert(id, request);
            Ok(id)
        }
        fn cancel_put(&mut self, id: u64) {
            // Delayed acknowledgement: cancellation is requested but the put
            // keeps its export pin until the terminal outcome is delivered.
            self.cancelled.push(id);
        }
        fn announcer(&self) -> Announcer {
            unreachable!()
        }
        fn host_pinned(&mut self, _: ExportId, _: Box<dyn HostPin>) {}
        fn export_pinned(&mut self, _: ExportId, _: ExportChain) {}
        fn export_refused(&mut self, _: ExportId, _: ExportRefusal) {}
        fn close(&mut self) -> Result<()> {
            Ok(())
        }
        fn ready(&self) -> bool {
            true
        }
    }

    let geom = [geometry(PT, &[("kv", PAGE)], ROW)];
    let layout = Layout::new(&geom).unwrap();
    let intake = crate::offload::intake_slots(&layout, 1);
    let pool = crate::slab::SlabPool::new(PAGE, 6 + intake, intake).unwrap();
    let (transfers, gpu) = SimulatedGpu::shared_mapped(&geom).unwrap();
    let mut store = MemoryStore::new(IDENTITY, pool, transfers).unwrap();
    let announcer = Announcer::new(Arc::new(tokio::sync::Notify::new()));
    store.announce_records(announcer).unwrap();
    store.core.set_spill(true);
    for page in 0..4u32 {
        gpu.pages.lock().unwrap().insert(page, vec![page as u8 + 1; PAGE as usize]);
        gpu.rows.lock().unwrap().insert(page + 1, vec![page as u8 + 2; ROW as usize]);
    }
    let chain = history(4 * PT, 740);
    let root = published(&chain, PT, None, 0, 1);
    let child = published(&chain, 4 * PT, Some(PT), 0, 2);
    let deadline = Instant::now() + Duration::from_secs(5);
    for cp in [&root, &child] {
        assert_eq!(store.store(cp).unwrap(), StoreOutcome::Queued);
        while store.announced_sums(&cp.key).is_none() {
            assert!(Instant::now() < deadline, "record was not announced");
            store.poll(&mut Vec::new()).unwrap();
            std::thread::yield_now();
        }
    }
    assert_eq!(layout.record_slots(1, true), 2);
    assert_eq!(layout.record_slots(3, true), 4);
    assert_eq!(store.index()[&root.key].location.slots(), 2);
    assert_eq!(store.index()[&child.key].location.slots(), 4);

    // The full-capacity publication was already deferred by an earlier
    // admission attempt. Both resident records are temporarily pinned so the
    // deferral does not evict them before the handoff arrangement forms.
    let incoming_h = history(5 * PT, 741);
    let incoming = published(&incoming_h, 5 * PT, None, 200, 200);
    assert_eq!(layout.record_slots(5, true), 6);
    store.core.pin_record(&root.key).unwrap();
    store.core.pin_record(&child.key).unwrap();
    assert_eq!(store.store(&incoming).unwrap(), StoreOutcome::Retry(StoreReason::Slabs));
    store.core.unpin_record(&root.key).unwrap();
    store.core.unpin_record(&child.key).unwrap();
    assert_eq!(store.index()[&root.key].pins(), 0);
    assert_eq!(store.index()[&child.key].pins(), 0);

    // The child retirement holds the four-slot child once while the cascade
    // exports the two-slot predecessor root, leaving both records at one pin.
    assert!(store.core.retire_for(1));
    assert_eq!(store.core.held.len(), 1);
    assert_eq!(store.index()[&child.key].pins(), 1);
    let mut cascade = Cascade::new(&layout);
    let mut manager = DelayedPredecessorPool {
        next_id: 0,
        pending: HashMap::new(),
        submitted: Vec::new(),
        cancelled: Vec::new(),
    };
    cascade.pump(&mut store, &mut manager);
    let (put_id, put_key) = *manager.submitted.first().expect("predecessor put submitted");
    assert_eq!(put_key, root.key);
    assert!(store.core.handed_off.contains(&child.key));
    assert_eq!(
        store.index()[&root.key].pins(),
        1,
        "predecessor export pin is independent of the child hold"
    );
    assert_eq!(
        store.index()[&child.key].pins(),
        1,
        "the handed-off child carries only its local retirement hold"
    );
    assert_eq!(
        store.core.fallback_removable_slots(),
        4,
        "the export-pinned predecessor root is excluded from local removable slots"
    );

    // The six-slot publication is already deferred, so the scheduler must
    // accept its retry before the first cancellation can be initiated.
    assert!(
        store.can_retry_slabs(&incoming),
        "revoking the single-pin child handoff can cancel the independently pinned predecessor"
    );
    assert_eq!(store.store(&incoming).unwrap(), StoreOutcome::Retry(StoreReason::Slabs));
    assert!(store.index().contains(&root.key));
    assert_eq!(
        store.index()[&root.key].pins(),
        1,
        "active predecessor export pin still holds the root before cancellation"
    );
    assert!(!store.index().contains(&child.key), "abandoned child hold is locally evictable");
    cascade.pump(&mut store, &mut manager);
    assert_eq!(manager.cancelled, vec![put_id]);
    assert!(manager.pending.contains_key(&put_id), "cancel acknowledgement delayed");
    assert_eq!(
        store.index()[&root.key].pins(),
        1,
        "delayed cancellation acknowledgement keeps the root export pin live"
    );
    assert_eq!(
        store.store(&incoming).unwrap(),
        StoreOutcome::Retry(StoreReason::Slabs),
        "root capacity is unavailable until the delayed cancellation pin is released"
    );
    assert!(store.index().contains(&root.key));

    // Deliver the delayed terminal cancellation; its discard is keyed by put
    // identity and the root pin is released. The child was already reclaimed
    // when its locally revocable hold was abandoned, leaving the root alone.
    let request = manager.pending.remove(&put_id).unwrap();
    drop(request);
    assert!(cascade.ended(&mut store, put_id, &PutOutcome::Cancelled));
    assert_eq!(cascade.in_progress(), 0);
    let _ = store.poll(&mut Vec::new());
    assert_eq!(store.index()[&root.key].pins(), 0);
    assert!(store.core.held.is_empty());
    assert!(store.core.spill, "spilling must stay enabled through admission");
    assert!(store.index().contains(&root.key));
    assert!(!store.index().contains(&child.key));

    // The unpinned root is announced, unpersisted and spill-eligible, so the
    // normal cascade pump can retire it again while the downstream manager
    // stalls. The renewed hold pins all occupied local retention (2 of 6
    // slots, below 80% of total capacity), which must still count as saturated.
    assert!(store.core.retire_for(2), "root must be eligible for renewed retirement");
    assert_eq!(store.core.held.len(), 1);
    cascade.pump(&mut store, &mut manager);
    let (renewed_id, renewed_key) = *manager
        .submitted
        .last()
        .expect("renewed predecessor put submitted");
    assert_ne!(renewed_id, put_id);
    assert_eq!(renewed_key, root.key);
    assert!(manager.pending.contains_key(&renewed_id), "renewed downstream stall");
    assert!(store.core.handed_off.contains(&root.key));
    assert_eq!(
        store.index()[&root.key].pins(),
        2,
        "renewed hold plus active export pin"
    );
    assert!(
        store.can_retry_slabs(&incoming),
        "scheduler retry predicate must stay live across the renewed stall"
    );
    assert_eq!(
        store.store(&incoming).unwrap(),
        StoreOutcome::Retry(StoreReason::Slabs)
    );
    cascade.pump(&mut store, &mut manager);
    assert_eq!(manager.cancelled, vec![put_id, renewed_id]);
    assert!(manager.pending.contains_key(&renewed_id), "renewed cancel delayed");
    assert_eq!(
        store.index()[&root.key].pins(),
        2,
        "delayed renewed cancellation keeps the root export pin live"
    );
    assert_eq!(
        store.store(&incoming).unwrap(),
        StoreOutcome::Retry(StoreReason::Slabs),
        "root capacity stays unavailable until the renewed delayed ack arrives"
    );

    // Deliver the delayed renewed cancellation acknowledgement. The failed put
    // releases its hold and export pin and backs spilling off until the cascade
    // pump marks the manager ready again.
    let renewed_request = manager.pending.remove(&renewed_id).unwrap();
    drop(renewed_request);
    assert!(cascade.ended(&mut store, renewed_id, &PutOutcome::Cancelled));
    assert_eq!(cascade.in_progress(), 0);
    let _ = store.poll(&mut Vec::new());
    assert_eq!(store.index()[&root.key].pins(), 0);
    assert!(store.core.held.is_empty());
    assert!(store.core.handed_off.is_empty());
    assert!(!store.core.spill, "failed put backoff disables spill until the cascade is ready");

    cascade.now = Some(Instant::now() + Duration::from_millis(100));
    cascade.pump(&mut store, &mut manager);
    assert!(store.core.spill, "cascade pump must re-enable spilling when ready");
    assert!(store.can_retry_slabs(&incoming));
    assert_eq!(
        store.store(&incoming).unwrap(),
        StoreOutcome::Queued,
        "six-slot publication must queue with spilling enabled after renewed retirement"
    );
    assert!(store.core.spill, "spilling remains enabled on the queued success path");
    assert!(store.index().contains(&incoming.key));
    assert!(!store.index().contains(&root.key), "root must be evicted under full demand");
    assert!(!store.index().contains(&child.key));
    let _ = store.poll(&mut Vec::new());
    let _ = store.close();
}
