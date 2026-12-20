/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;
use crate::disk_store::{DiskTransport, FetchCancel, FetchSegment};
use crate::testing::HeldUploadCopier;
use std::sync::{Arc, Mutex};

#[test]
fn t020_composite_child_defers_while_parent_copy_in_flight_then_links_delta() {
    let Some(directory) = test_directory("composite", "campaign-parent-inflight") else {
        return;
    };
    let mut store = composite(&directory, 64, 8, 1 << 30);
    let full = history(2000);
    let mut ids = Ids::new();
    let parent = checkpoint(
        &mut ids,
        &full,
        640,
        None,
        pages(0..10),
        10,
        StateSlotId(1),
    );
    let child = checkpoint(
        &mut ids,
        &full,
        704,
        Some(640),
        pages(0..11),
        1,
        StateSlotId(2),
    );
    let (_, parent_bytes) = copy_landed(&mut store, &parent, None, 1);
    assert!(store.outbound.contains_key(&parent.key));

    assert_eq!(
        store.store(&child).unwrap(),
        StoreOutcome::Retry(StoreReason::Inflight),
        "child published while parent GPU-to-DRAM copy is in flight must defer, not duplicate ancestor pages"
    );
    assert!(!store.outbound.contains_key(&child.key));
    assert!(!store.memory.index().contains(&child.key));
    assert!(!store.disk.index().contains(&child.key));

    let mut events = Vec::new();
    store.memory_stored(parent.id, parent.key, Ok(parent_bytes), &mut events);
    assert!(matches!(
        events.as_slice(),
        [StoreEvent::Stored { result: Ok(_), .. }]
    ));
    assert!(store.disk.index().contains(&parent.key));

    assert_eq!(store.store(&child).unwrap(), StoreOutcome::Queued);
    assert_eq!(store.outbound[&child.key].parent, Some(parent.key));
    assert_eq!(
        store.outbound[&child.key].tail_pages, 1,
        "child must link under the completed parent with only its marginal tail"
    );

    store.close().unwrap();
    drop(store);
    fs::remove_dir_all(directory).unwrap();
}

#[test]
fn t029_dram_only_parent_links_delta_child_instead_of_full_chain_root() {
    let Some(directory) = test_directory("composite", "campaign-dram-only-delta") else {
        return;
    };
    let mut store = composite(&directory, 32, 8, 1 << 30);
    let (copier, _) = crate::testing::SimulatedGpu::shared_mapped(&geometry()).unwrap();
    store.memory = MemoryStore::new_flat(IDENTITY, store.memory.pool().clone(), copier).unwrap();
    let full = history(512);
    let mut ids = Ids::new();
    let mut events = Vec::new();

    let mut parent = checkpoint(&mut ids, &full, 256, None, pages(0..4), 4, StateSlotId(1));
    parent.prefill_saved_ns = 20_000;
    assert_eq!(store.store(&parent).unwrap(), StoreOutcome::Queued);
    poll_until(&mut store, &mut events, |s| s.dram_only.contains(&parent.key));

    let mut child = checkpoint(
        &mut ids,
        &full,
        320,
        Some(256),
        pages(0..5),
        1,
        StateSlotId(2),
    );
    child.prefill_saved_ns = 50_000_000;
    assert_eq!(store.store(&child).unwrap(), StoreOutcome::Queued);
    poll_until(&mut store, &mut events, |s| {
        s.parked.contains_key(&child.key) || s.disk.index().contains(&child.key)
    });
    let node = store
        .disk
        .index()
        .node(&child.key)
        .expect("child should reach the disk index");
    assert_eq!(
        node.parent,
        Some(parent.key),
        "child delta must chain under the DRAM-only parent instead of planning a full-chain root"
    );
    assert_eq!(node.tail_pages, 1);

    store.close().unwrap();
    drop(store);
    fs::remove_dir_all(directory).unwrap();
}

#[test]
fn t020_can_retry_slabs_uses_same_dram_only_plan_as_store() {
    let Some(directory) = test_directory("composite", "campaign-dram-only-retry-plan") else {
        return;
    };
    // Retention capacity starts with exactly the parent's 4 pages + row plus one
    // spare slot, so the child's marginal delta must fit under the DRAM-only parent.
    let mut store = composite(&directory, 5, 1, 1 << 30);
    let (copier, _) = crate::testing::SimulatedGpu::shared_mapped(&geometry()).unwrap();
    store.memory = MemoryStore::new_flat(IDENTITY, store.memory.pool().clone(), copier).unwrap();
    let full = history(512);
    let mut ids = Ids::new();
    let mut events = Vec::new();

    let mut parent = checkpoint(&mut ids, &full, 256, None, pages(0..4), 4, StateSlotId(1));
    parent.prefill_saved_ns = 20_000;
    assert_eq!(store.store(&parent).unwrap(), StoreOutcome::Queued);
    poll_until(&mut store, &mut events, |s| s.dram_only.contains(&parent.key));

    // Unprofitable child: `store` keeps its delta under the resident DRAM-only
    // parent. The retry predicate must use the same delta plan, not always
    // exclude the parent and require a full-chain root.
    let mut child = checkpoint(
        &mut ids,
        &full,
        320,
        Some(256),
        pages(0..5),
        1,
        StateSlotId(2),
    );
    child.prefill_saved_ns = 1;
    assert!(
        !store.excludes_dram_only_ancestors(&child),
        "unprofitable child must include the DRAM-only parent in delta planning"
    );
    assert!(
        store.can_retry_slabs(&child),
        "retry predicate must plan the same marginal delta as store"
    );
    assert_eq!(store.store(&child).unwrap(), StoreOutcome::Queued);
    assert_eq!(
        store.outbound[&child.key].parent,
        Some(parent.key),
        "store must plan the child delta under the DRAM-only parent"
    );
    assert_eq!(store.outbound[&child.key].tail_pages, 1);
    poll_until(&mut store, &mut events, |s| {
        s.disk.index().node(&child.key).is_some()
    });
    assert_eq!(
        store.disk.index().node(&child.key).map(|n| n.parent),
        Some(Some(parent.key))
    );

    store.close().unwrap();
    drop(store);
    fs::remove_dir_all(directory).unwrap();
}


struct CompositeGatedTransport {
    inner: Staged,
    gate: Arc<Mutex<bool>>,
}

impl DiskTransport for CompositeGatedTransport {
    fn store(
        &mut self,
        id: JobId,
        header: Header,
        temporary: std::path::PathBuf,
        path: std::path::PathBuf,
        checkpoint: &PublishedCheckpoint,
        detect: bool,
    ) -> Result<()> {
        self.inner
            .store(id, header, temporary, path, checkpoint, detect)
    }
    fn store_empty(
        &mut self,
        id: JobId,
        header: Header,
        temporary: std::path::PathBuf,
        path: std::path::PathBuf,
    ) -> Result<()> {
        self.inner.store_empty(id, header, temporary, path)
    }
    fn fetch(&mut self, id: JobId, plan: Vec<FetchSegment>, ticket: &InboundTicket) -> Result<()> {
        self.inner.fetch(id, plan, ticket)
    }
    fn cancel_fetch(&mut self, id: JobId) -> Result<FetchCancel> {
        self.inner.cancel_fetch(id)
    }
    fn truncate(&mut self, id: JobId, path: std::path::PathBuf, length: u64) -> Result<()> {
        self.inner.truncate(id, path, length)
    }
    fn unlink(&mut self, id: JobId, path: std::path::PathBuf) -> Result<()> {
        self.inner.unlink(id, path)
    }
    fn poll(&mut self, events: &mut Vec<TransportEvent>) -> Result<()> {
        if *self.gate.lock().unwrap() {
            self.inner.poll(events)
        } else {
            Ok(())
        }
    }
    fn close(&mut self) -> Result<()> {
        self.inner.close()
    }
    fn staged(&self) -> Option<&Staged> {
        Some(&self.inner)
    }
    fn staged_mut(&mut self) -> Option<&mut Staged> {
        Some(&mut self.inner)
    }
    fn codec_receive_profiles(&self) -> Vec<[u8; 32]> {
        self.inner.codec_receive_profiles()
    }
    fn decode_counters(&self) -> Option<crate::codec_copy::DecodeCounters> {
        self.inner.decode_counters()
    }
    fn take_shard_packed(&mut self, id: JobId) -> Option<crate::shared::packed::ShardPacked> {
        self.inner.take_shard_packed(id)
    }
}

#[test]
fn t023_composite_delegated_restore_applies_deadline_and_cancels_before_upload() {
    let Some(directory) = test_directory("composite", "campaign-t023-deadline") else {
        return;
    };
    // Write one durable record through the normal composite memory->disk path.
    let mut writer = composite(&directory, 8, 2, 1 << 30);
    let full = history(128);
    let mut ids = Ids::new();
    let cp = checkpoint(
        &mut ids,
        &full,
        128,
        None,
        pages(0..2),
        2,
        StateSlotId(1),
    );
    let _ = written(&mut writer, &cp, None, 1);
    writer.close().unwrap();
    drop(writer);

    // Reopen with zero warm retention so the chain delegates to DiskStore.fetch.
    let geometry = geometry();
    let layout = Layout::new(&geometry).unwrap();
    let intake = crate::offload::intake_slots(&layout, 1);
    let pool = SlabPool::new(PAGE_RECORD, intake, intake).unwrap();
    let (inner, _gpu) = crate::testing::SimulatedGpu::shared_mapped(&geometry).unwrap();
    let held = HeldUploadCopier::wrap(inner, &geometry);
    let gate = Arc::new(Mutex::new(false));
    let staged = Staged::new(
        Some(pool.clone()),
        held.copier.clone(),
        crate::disk::DiskThread::start("campaign-t023-composite").unwrap(),
    );
    let transport = CompositeGatedTransport {
        inner: staged,
        gate: gate.clone(),
    };
    let directory_lock = crate::testing::directory_lock(&directory).unwrap();
    let scanned = crate::record::scan(
        &directory_lock,
        &IDENTITY,
        &FINGERPRINT,
        geometry[0].page_tokens,
        &crate::record::rank_sizes(&geometry),
    )
    .unwrap();
    let mut disk = DiskStore::new(
        directory_lock,
        IDENTITY,
        FINGERPRINT,
        1 << 30,
        geometry.clone(),
        scanned,
        Box::new(transport),
    )
    .unwrap();
    disk.set_restore_timeout(Duration::from_nanos(1));
    let memory = MemoryStore::new_flat(
        IDENTITY,
        pool,
        StoppedCopier::shared(&geometry).unwrap(),
    )
    .unwrap();
    let mut store = CompositeStore::new(memory, disk).unwrap();

    let hit = store.lookup(&full, 0, u64::MAX).unwrap();
    assert!(
        !store.retains_chain(&hit.chain),
        "zero warm retention must delegate the restore to DiskStore.fetch"
    );
    store
        .fetch(
            hit.clone(),
            InboundTicket {
                key: hit.key,
                pages: pages(200..200 + hit.pages as u32),
                slot: StateSlotId(3),
            },
        )
        .unwrap();
    let mut events = Vec::new();
    store.poll(&mut events).unwrap();
    assert!(
        matches!(
            events.as_slice(),
            [StoreEvent::Fetched { key, result: Err(_) }] if *key == hit.key
        ),
        "composite delegated restore must hit the disk deadline: {events:?}"
    );
    assert!(
        held.submissions.lock().unwrap().is_empty(),
        "composite timeout must cancel before any GPU upload is submitted"
    );

    *gate.lock().unwrap() = true;
    let deadline = Instant::now() + Duration::from_secs(5);
    while store.disk.index().node(&hit.key).is_some_and(|n| n.pins() != 0) {
        assert!(Instant::now() < deadline);
        let mut drain = Vec::new();
        store.poll(&mut drain).unwrap();
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(
        held.submissions.lock().unwrap().is_empty(),
        "composite cancelled restore submitted a late GPU upload: {:?}",
        *held.submissions.lock().unwrap()
    );
    assert_eq!(
        held.executed.load(std::sync::atomic::Ordering::SeqCst),
        0
    );

    store.close().unwrap();
    drop(store);
    let _ = fs::remove_dir_all(directory);
}


#[test]
fn t020_can_retry_slabs_old_exclusion_predicate_fails_new_shared_plan_succeeds() {
    let Some(directory) = test_directory("composite", "campaign-dram-only-retry-differential")
    else {
        return;
    };
    let geom = geometry();
    let layout = Layout::new(&geom).unwrap();
    let row_slots = layout.row_slots();
    let delta_slots = layout.record_slots(1, true);
    let parent_slots = layout.record_slots(4, true);
    let parked_each = layout.record_slots(1, true);
    let retention = parent_slots + 2 * parked_each + delta_slots;
    let page_slots = retention - row_slots; // composite(page_slots, 1) retention = page_slots + row_slots
    let mut store = composite(&directory, page_slots, 1, 1 << 30);
    let (copier, _) = crate::testing::SimulatedGpu::shared_mapped(&geom).unwrap();
    store.memory = MemoryStore::new_flat(IDENTITY, store.memory.pool().clone(), copier).unwrap();
    let full = history(512);
    let mut ids = Ids::new();
    let mut events = Vec::new();

    let mut parent = checkpoint(
        &mut ids,
        &full,
        256,
        None,
        pages(0..4),
        4,
        StateSlotId(1),
    );
    parent.prefill_saved_ns = 20_000;
    assert_eq!(store.store(&parent).unwrap(), StoreOutcome::Queued);
    poll_until(&mut store, &mut events, |s| s.dram_only.contains(&parent.key));

    // A parked pair with the root write in flight: spillable capacity exists
    // (8 slots) but nothing is startable because the child is blocked behind
    // the uncommitted root. This prevents the old predicate's insufficient
    // spill capacity fallback from masking the DRAM-only planning mismatch.
    let (parked_root, parked_child) = parked_pair(&mut store, &mut ids, 77);
    assert_eq!(store.memory.free_retention_slots(), delta_slots);
    // Pin the DRAM-only parent so only the parked spill capacity can cover a
    // full-chain root plan; otherwise evicting the parent masks the mismatch.
    store.memory.pin_record(&parent.key).unwrap();
    assert_eq!(store.memory.free_retention_slots(), delta_slots);
    assert_eq!(store.spill(parked_root.key), Some(parked_root.key));
    assert!(store.parked.get(&parked_root.key).unwrap().writing);
    assert!(!store.parked.get(&parked_child.key).unwrap().writing);
    assert!(!store.has_startable_spill());

    let mut child = checkpoint(
        &mut ids,
        &full,
        320,
        Some(256),
        pages(0..5),
        1,
        StateSlotId(2),
    );
    child.prefill_saved_ns = 1;
    assert!(!store.excludes_dram_only_ancestors(&child));

    let (_, old_tail) = store
        .disk
        .plan_record_meta_excluding(&child, Some(&store.dram_only));
    let (_, new_tail) = store
        .disk
        .plan_record_meta_excluding(&child, None);
    assert_eq!(old_tail, 5);
    assert_eq!(new_tail, 1);
    let old_needed = layout.record_slots(old_tail, true);
    let new_needed = layout.record_slots(new_tail, true);
    let old_short = store.memory.shortfall(old_needed);
    let new_short = store.memory.shortfall(new_needed);
    assert_eq!(new_short, 0);
    assert!(old_short > 0);
    assert!(store.memory.fits(old_needed));
    assert_eq!(store.thinning.len(), 0);
    assert!(store.has_spillable_slots(old_short));
    assert!(store.writing_spills().1 >= old_short);
    assert!(
        !store.can_retry_slabs_decided(&child, true),
        "old forced-exclusion predicate must return false in this non-masked state"
    );
    assert!(
        store.can_retry_slabs_decided(&child, false),
        "shared DRAM-only delta plan must be retryable"
    );
    assert!(store.can_retry_slabs(&child));

    assert_eq!(store.store(&child).unwrap(), StoreOutcome::Queued);
    assert_eq!(store.outbound[&child.key].parent, Some(parent.key));
    assert_eq!(store.outbound[&child.key].tail_pages, 1);
    store.memory.unpin_record(&parent.key).unwrap();

    store.close().unwrap();
    drop(store);
    fs::remove_dir_all(directory).unwrap();
}

struct RamFittingRig {
    directory: std::path::PathBuf,
    store: CompositeStore,
    hit: HostHit,
    gate: Arc<Mutex<bool>>,
    uploads: crate::testing::HeldUploadHandles,
}

fn t023_ram_fitting_rig(tag: &str) -> Option<RamFittingRig> {
    let directory = test_directory("composite", tag)?;
    let mut writer = composite(&directory, 8, 2, 1 << 30);
    let full = history(128);
    let mut ids = Ids::new();
    let cp = checkpoint(
        &mut ids,
        &full,
        128,
        None,
        pages(0..2),
        2,
        StateSlotId(1),
    );
    let _ = written(&mut writer, &cp, None, 1);
    writer.close().unwrap();
    drop(writer);

    let geom = geometry();
    let layout = Layout::new(&geom).unwrap();
    let intake = crate::offload::intake_slots(&layout, 1);
    let record_slots = layout.record_slots(2, true);
    let pool = SlabPool::new(PAGE_RECORD, record_slots + intake + 4, intake).unwrap();
    let (memory_inner, _gpu) = crate::testing::SimulatedGpu::shared_mapped(&geom).unwrap();
    let uploads = HeldUploadCopier::wrap(memory_inner, &geom);
    let memory = MemoryStore::new_flat(
        IDENTITY,
        pool.clone(),
        uploads.copier.clone(),
    )
    .unwrap();
    let gate = Arc::new(Mutex::new(false));
    let staged = Staged::new(
        Some(pool),
        StoppedCopier::shared(&geom).unwrap(),
        crate::disk::DiskThread::start(tag).unwrap(),
    );
    let transport = CompositeGatedTransport {
        inner: staged,
        gate: gate.clone(),
    };
    let directory_lock = crate::testing::directory_lock(&directory).unwrap();
    let scanned = crate::record::scan(
        &directory_lock,
        &IDENTITY,
        &FINGERPRINT,
        geom[0].page_tokens,
        &crate::record::rank_sizes(&geom),
    )
    .unwrap();
    let disk = DiskStore::new(
        directory_lock,
        IDENTITY,
        FINGERPRINT,
        1 << 30,
        geom,
        scanned,
        Box::new(transport),
    )
    .unwrap();
    let mut store = CompositeStore::new(memory, disk).unwrap();
    store.set_restore_timeout(Duration::from_secs(30));
    let hit = store.lookup(&full, 0, u64::MAX).unwrap();
    assert!(
        store.retains_chain(&hit.chain),
        "RAM-fitting chain must use the composite NVMe-to-RAM path"
    );
    Some(RamFittingRig {
        directory,
        store,
        hit,
        gate,
        uploads,
    })
}

#[test]
fn t023_composite_ram_fitting_nvme_restore_applies_deadline_and_releases_pins() {
    let Some(RamFittingRig {
        directory,
        mut store,
        hit,
        gate,
        uploads,
    }) = t023_ram_fitting_rig("campaign-t023-ram-fitting")
    else {
        return;
    };
    store
        .fetch(
            hit.clone(),
            InboundTicket {
                key: hit.key,
                pages: pages(200..200 + hit.pages as u32),
                slot: StateSlotId(3),
            },
        )
        .unwrap();
    assert_eq!(store.inbound_records(), 1);
    let mut events = Vec::new();
    store.poll(&mut events).unwrap();
    assert!(events.is_empty());
    assert_eq!(store.disk.index().node(&hit.key).unwrap().pins(), 1);

    store.set_restore_timeout(Duration::from_nanos(1));
    store.poll(&mut events).unwrap();
    assert!(
        matches!(
            events.as_slice(),
            [StoreEvent::Fetched { key, result: Err(error) }]
                if *key == hit.key && error.to_string().contains("timed out")
        ),
        "RAM-fitting NVMe restore must deliver one deadline MISS without waiting for the hung host read: {events:?}"
    );
    assert_eq!(store.inbound_records(), 0);
    assert_eq!(store.stats().inbound_in_flight, 0);
    assert_eq!(store.stats().fetch_failed, 1);
    assert_eq!(store.disk.index().node(&hit.key).unwrap().pins(), 1);

    // Repeated polls while the host-read gate remains closed must neither emit
    // a second MISS nor release the quarantined ownership.
    let mut extra = Vec::new();
    for _ in 0..4 {
        store.poll(&mut extra).unwrap();
        assert!(extra.is_empty(), "duplicate timeout MISS: {extra:?}");
    }
    assert_eq!(store.stats().fetch_failed, 1);
    assert_eq!(store.disk.index().node(&hit.key).unwrap().pins(), 1);
    assert!(
        uploads.submissions.lock().unwrap().is_empty(),
        "timed-out RAM read must not submit a GPU upload: {:?}",
        *uploads.submissions.lock().unwrap()
    );

    *gate.lock().unwrap() = true;
    let deadline = Instant::now() + Duration::from_secs(5);
    while store.disk_jobs() != 0 || store.disk.index().node(&hit.key).unwrap().pins() != 0 {
        assert!(Instant::now() < deadline, "timed-out RAM restore did not settle");
        let mut drain = Vec::new();
        store.poll(&mut drain).unwrap();
        events.extend(drain);
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(
        events.len(),
        1,
        "late host-read completion must not emit a duplicate failure: {events:?}"
    );
    assert_eq!(store.stats().fetch_failed, 1);
    assert_eq!(store.disk.index().node(&hit.key).unwrap().pins(), 0);
    assert!(!store.memory.index().contains(&hit.key));
    assert!(
        uploads.submissions.lock().unwrap().is_empty(),
        "timed-out RAM read must not submit a GPU upload on late completion: {:?}",
        *uploads.submissions.lock().unwrap()
    );
    assert_eq!(
        uploads.executed.load(std::sync::atomic::Ordering::SeqCst),
        0
    );

    store.close().unwrap();
    drop(store);
    let _ = fs::remove_dir_all(directory);
}

#[test]
fn t023_composite_permanently_closed_gate_timeout_miss_precedes_safe_late_completion() {
    let Some(RamFittingRig {
        directory,
        mut store,
        hit,
        gate,
        uploads,
    }) = t023_ram_fitting_rig("campaign-t023-closed-gate")
    else {
        return;
    };
    store
        .fetch(
            hit.clone(),
            InboundTicket {
                key: hit.key,
                pages: pages(300..300 + hit.pages as u32),
                slot: StateSlotId(5),
            },
        )
        .unwrap();
    let mut events = Vec::new();
    store.poll(&mut events).unwrap();
    assert!(events.is_empty());

    // The transport gate is held closed across the deadline: the scheduler
    // must still observe exactly one timeout MISS while the host read is hung.
    *gate.lock().unwrap() = false;
    store.set_restore_timeout(Duration::from_nanos(1));
    store.poll(&mut events).unwrap();
    assert!(
        matches!(
            events.as_slice(),
            [StoreEvent::Fetched { key, result: Err(error) }]
                if *key == hit.key && error.to_string().contains("timed out")
        ),
        "closed-gate restore must deliver one timeout MISS: {events:?}"
    );
    assert_eq!(store.inbound_records(), 0);
    assert_eq!(store.disk.index().node(&hit.key).unwrap().pins(), 1);
    let mut extra = Vec::new();
    for _ in 0..8 {
        store.poll(&mut extra).unwrap();
        assert!(extra.is_empty(), "closed gate emitted extra events: {extra:?}");
    }
    assert_eq!(store.stats().fetch_failed, 1);

    // Late completion after the closed gate opens releases quarantined host
    // slots and disk pins without emitting a second MISS or starting uploads.
    *gate.lock().unwrap() = true;
    let deadline = Instant::now() + Duration::from_secs(5);
    while store.disk_jobs() != 0 || store.disk.index().node(&hit.key).unwrap().pins() != 0 {
        assert!(Instant::now() < deadline, "late completion did not drain");
        let mut drain = Vec::new();
        store.poll(&mut drain).unwrap();
        events.extend(drain);
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(events.len(), 1, "late completion emitted duplicate events: {events:?}");
    assert_eq!(store.stats().fetch_failed, 1);
    assert_eq!(store.disk.index().node(&hit.key).unwrap().pins(), 0);
    assert!(!store.memory.index().contains(&hit.key));
    assert!(uploads.submissions.lock().unwrap().is_empty());
    assert_eq!(uploads.executed.load(std::sync::atomic::Ordering::SeqCst), 0);

    store.close().unwrap();
    drop(store);
    let _ = fs::remove_dir_all(directory);
}

#[test]
fn t023_composite_timeout_preserves_fencing_for_inflight_gpu_upload() {
    let Some(RamFittingRig {
        directory,
        mut store,
        hit,
        gate,
        uploads,
    }) = t023_ram_fitting_rig("campaign-t023-upload-fence")
    else {
        return;
    };
    store
        .fetch(
            hit.clone(),
            InboundTicket {
                key: hit.key,
                pages: pages(400..400 + hit.pages as u32),
                slot: StateSlotId(7),
            },
        )
        .unwrap();
    // Let disk reads finish and start the memory-store GPU upload, which the
    // held upload copier keeps in flight.
    *gate.lock().unwrap() = true;
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut events = Vec::new();
    while uploads.submissions.lock().unwrap().is_empty() {
        assert!(Instant::now() < deadline, "GPU upload was not submitted");
        store.poll(&mut events).unwrap();
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(events.is_empty());
    assert_eq!(store.stats().inbound_in_flight, 1);

    store.set_restore_timeout(Duration::from_nanos(1));
    store.poll(&mut events).unwrap();
    assert!(
        events.is_empty(),
        "timeout must not release GPU ticket ids while an upload is in flight: {events:?}"
    );
    assert_eq!(store.stats().inbound_in_flight, 1);
    assert_eq!(store.stats().fetch_failed, 0);
    assert_eq!(store.disk.index().node(&hit.key).unwrap().pins(), 1);

    *uploads.gate_open.lock().unwrap() = true;
    let deadline = Instant::now() + Duration::from_secs(5);
    while events.is_empty() {
        assert!(Instant::now() < deadline, "fenced upload did not complete");
        store.poll(&mut events).unwrap();
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(
        matches!(
            events.as_slice(),
            [StoreEvent::Fetched { key, result: Err(error) }]
                if *key == hit.key && error.to_string().contains("timed out")
        ),
        "upload fence release must emit one timeout MISS: {events:?}"
    );
    assert_eq!(uploads.executed.load(std::sync::atomic::Ordering::SeqCst), 1);
    assert_eq!(store.stats().inbound_in_flight, 0);
    assert_eq!(store.stats().fetch_failed, 1);
    assert_eq!(store.disk.index().node(&hit.key).unwrap().pins(), 0);

    store.close().unwrap();
    drop(store);
    let _ = fs::remove_dir_all(directory);
}


#[test]
fn t023_composite_delayed_successful_dram_only_upload_ignores_nvme_deadline() {
    let Some(RamFittingRig {
        directory,
        mut store,
        hit,
        gate,
        uploads,
    }) = t023_ram_fitting_rig("campaign-t023-dram-only-upload")
    else {
        return;
    };
    // A first successful restore leaves the chain entirely resident in DRAM.
    *gate.lock().unwrap() = true;
    *uploads.gate_open.lock().unwrap() = true;
    store
        .fetch(
            hit.clone(),
            InboundTicket {
                key: hit.key,
                pages: pages(900..900 + hit.pages as u32),
                slot: StateSlotId(17),
            },
        )
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut events = Vec::new();
    while events.is_empty() {
        assert!(Instant::now() < deadline, "initial DRAM restore did not complete");
        store.poll(&mut events).unwrap();
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(
        matches!(
            events.as_slice(),
            [StoreEvent::Fetched { key, result: Ok(_) }] if *key == hit.key
        ),
        "initial restore must populate DRAM: {events:?}"
    );
    events.clear();

    // Delay a subsequent restore whose chain is fully resident: no disk reads
    // start, used_disk stays false, and only the GPU upload is in flight.
    *uploads.gate_open.lock().unwrap() = false;
    store.set_restore_timeout(Duration::from_secs(30));
    store
        .fetch(
            hit.clone(),
            InboundTicket {
                key: hit.key,
                pages: pages(910..910 + hit.pages as u32),
                slot: StateSlotId(18),
            },
        )
        .unwrap();
    assert_eq!(store.inbound_records(), 1);
    let inbound = &store.inbound[&hit.key];
    assert!(!inbound.used_disk);
    assert!(inbound.uploading);
    assert!(
        inbound
            .nodes
            .iter()
            .all(|node| matches!(node.state, NodeState::Resident)),
        "all chain nodes must be DRAM resident before the delayed upload"
    );

    // Expire the NVMe restore deadline while the upload is still delayed: a
    // pure DRAM upload must not receive a timeout error or release its ticket.
    store.set_restore_timeout(Duration::from_nanos(1));
    let mut extra = Vec::new();
    for _ in 0..4 {
        store.poll(&mut extra).unwrap();
        assert!(
            extra.is_empty(),
            "pure DRAM upload must not emit an NVMe timeout MISS: {extra:?}"
        );
    }
    assert_eq!(store.inbound_records(), 1);
    assert_eq!(store.stats().fetch_failed, 0);
    assert_eq!(store.stats().inbound_in_flight, 1);
    assert!(store.inbound[&hit.key].uploading);

    // Releasing the delayed upload must complete successfully rather than
    // substituting the expired NVMe deadline.
    *uploads.gate_open.lock().unwrap() = true;
    while events.is_empty() {
        assert!(
            Instant::now() < deadline,
            "delayed DRAM-only upload did not complete after release"
        );
        store.poll(&mut events).unwrap();
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(
        matches!(
            events.as_slice(),
            [StoreEvent::Fetched { key, result: Ok(_) }] if *key == hit.key
        ),
        "delayed successful DRAM-only upload must not become a timeout failure: {events:?}"
    );
    assert_eq!(store.stats().fetch_failed, 0);
    assert_eq!(store.inbound_records(), 0);

    store.close().unwrap();
    drop(store);
    let _ = fs::remove_dir_all(directory);
}

#[test]
fn t023_composite_late_reply_cannot_corrupt_subsequent_same_key_restore() {
    let Some(RamFittingRig {
        directory,
        mut store,
        hit,
        gate,
        uploads,
    }) = t023_ram_fitting_rig("campaign-t023-same-key-retry")
    else {
        return;
    };
    store
        .fetch(
            hit.clone(),
            InboundTicket {
                key: hit.key,
                pages: pages(500..500 + hit.pages as u32),
                slot: StateSlotId(9),
            },
        )
        .unwrap();
    let mut events = Vec::new();
    store.poll(&mut events).unwrap();
    assert!(events.is_empty());

    store.set_restore_timeout(Duration::from_nanos(1));
    store.poll(&mut events).unwrap();
    assert!(
        matches!(
            events.as_slice(),
            [StoreEvent::Fetched { key, result: Err(error) }]
                if *key == hit.key && error.to_string().contains("timed out")
        ),
        "first restore must emit one timeout MISS: {events:?}"
    );
    assert_eq!(store.quarantined.len(), 1);
    assert_eq!(store.disk.index().node(&hit.key).unwrap().pins(), 1);
    events.clear();

    // A replacement restore for the same endpoint key is accepted while the
    // timed-out generation still owns the hung host read and disk pin.
    store.set_restore_timeout(Duration::from_secs(30));
    store
        .fetch(
            hit.clone(),
            InboundTicket {
                key: hit.key,
                pages: pages(600..600 + hit.pages as u32),
                slot: StateSlotId(11),
            },
        )
        .unwrap();
    assert_eq!(store.inbound_records(), 1);
    assert_eq!(store.quarantined.len(), 1);
    assert!(store.inbound.contains_key(&hit.key));

    // Let the old hung reply arrive while the replacement restore is active,
    // and let the replacement complete its own fresh read and GPU upload.
    *uploads.gate_open.lock().unwrap() = true;
    *gate.lock().unwrap() = true;
    let deadline = Instant::now() + Duration::from_secs(5);
    while store.disk_jobs() != 0
        || store.inbound_records() != 0
        || !store.quarantined.is_empty()
        || store.disk.index().node(&hit.key).unwrap().pins() != 0
    {
        assert!(
            Instant::now() < deadline,
            "replacement restore did not settle (jobs {}, inbound {}, quarantined {}, pins {})",
            store.disk_jobs(),
            store.inbound_records(),
            store.quarantined.len(),
            store.disk.index().node(&hit.key).unwrap().pins()
        );
        let mut drain = Vec::new();
        store.poll(&mut drain).unwrap();
        events.extend(drain);
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(
        matches!(
            events.as_slice(),
            [StoreEvent::Fetched { key, result: Ok(_) }] if *key == hit.key
        ),
        "late old reply must not fail or duplicate the replacement restore: {events:?}"
    );
    assert_eq!(store.stats().fetch_failed, 1, "only the first restore failed");
    assert_eq!(uploads.submissions.lock().unwrap().len(), 1);
    assert_eq!(uploads.executed.load(std::sync::atomic::Ordering::SeqCst), 1);
    assert_eq!(store.quarantined.len(), 0);
    assert_eq!(store.disk.index().node(&hit.key).unwrap().pins(), 0);

    store.close().unwrap();
    drop(store);
    let _ = fs::remove_dir_all(directory);
}

#[test]
fn t023_composite_waiting_restore_without_own_disk_read_emits_timeout_miss() {
    let Some(RamFittingRig {
        directory,
        mut store,
        hit,
        gate,
        ..
    }) = t023_ram_fitting_rig("campaign-t023-waiting-deadline")
    else {
        return;
    };
    store
        .fetch(
            hit.clone(),
            InboundTicket {
                key: hit.key,
                pages: pages(700..700 + hit.pages as u32),
                slot: StateSlotId(13),
            },
        )
        .unwrap();
    let mut events = Vec::new();
    store.poll(&mut events).unwrap();
    assert!(events.is_empty());
    // Keep the first restore's host read hung after it times out.
    store.set_restore_timeout(Duration::from_nanos(1));
    store.poll(&mut events).unwrap();
    assert!(
        matches!(
            events.as_slice(),
            [StoreEvent::Fetched { key, result: Err(error) }]
                if *key == hit.key && error.to_string().contains("timed out")
        ),
        "first restore must deliver timeout MISS: {events:?}"
    );
    events.clear();

    // The replacement same-key restore waits on the old incomplete memory
    // record and has not started its own disk read (used_disk == false), yet
    // its deadline must still be enforced.
    store
        .fetch(
            hit.clone(),
            InboundTicket {
                key: hit.key,
                pages: pages(800..800 + hit.pages as u32),
                slot: StateSlotId(15),
            },
        )
        .unwrap();
    assert_eq!(store.inbound_records(), 1);
    assert!(!store.inbound[&hit.key].used_disk);
    assert!(!gate.lock().unwrap().clone());
    store.poll(&mut events).unwrap();
    assert!(
        matches!(
            events.as_slice(),
            [StoreEvent::Fetched { key, result: Err(error) }]
                if *key == hit.key && error.to_string().contains("timed out")
        ),
        "waiting restore must deliver timeout MISS without starting its own read: {events:?}"
    );
    assert_eq!(store.inbound_records(), 0);
    assert_eq!(store.stats().fetch_failed, 2);
    // Old generation still owns its quarantined disk pin; the timed-out waiting
    // restore released its own extra pin.
    assert_eq!(store.disk.index().node(&hit.key).unwrap().pins(), 1);

    // Release the old hung read so close can unwind cleanly.
    *gate.lock().unwrap() = true;
    let deadline = Instant::now() + Duration::from_secs(5);
    while store.disk_jobs() != 0
        || !store.quarantined.is_empty()
        || store.disk.index().node(&hit.key).unwrap().pins() != 0
    {
        assert!(Instant::now() < deadline);
        let mut drain = Vec::new();
        store.poll(&mut drain).unwrap();
        assert!(drain.is_empty(), "quarantine cleanup emitted extra events: {drain:?}");
        std::thread::sleep(Duration::from_millis(1));
    }
    store.close().unwrap();
    drop(store);
    let _ = fs::remove_dir_all(directory);
}

#[test]
fn t023_composite_distinct_endpoint_waiting_on_shared_ancestor_times_out_cleanly() {
    let Some(directory) = test_directory("composite", "campaign-t023-shared-ancestor")
    else {
        return;
    };
    const TOKENS: u32 = 192;
    const SHARED_TOKENS: u32 = 128;
    let mut shared_tokens = PrefixHistory::new(IDENTITY);
    let mut branch_tokens = PrefixHistory::new(IDENTITY);
    let tokens_for = |branch: Option<u32>| -> Vec<u32> {
        (0..TOKENS)
            .map(|token| {
                let base = token.wrapping_mul(2654435761);
                match branch {
                    Some(marker) if token >= SHARED_TOKENS => base ^ marker.wrapping_mul(0x9e37_79b9),
                    _ => base,
                }
            })
            .collect()
    };
    shared_tokens.append(&tokens_for(None), &[]).unwrap();
    branch_tokens.append(&tokens_for(Some(17)), &[]).unwrap();
    assert_eq!(
        shared_tokens.key_at(u64::from(SHARED_TOKENS)),
        branch_tokens.key_at(u64::from(SHARED_TOKENS)),
        "branches must share the ancestor prefix key"
    );

    let mut ids = Ids::new();
    let root_cp = checkpoint(
        &mut ids,
        &shared_tokens,
        u64::from(SHARED_TOKENS),
        None,
        pages(0..2),
        2,
        StateSlotId(1),
    );
    let leaf_a = checkpoint(
        &mut ids,
        &shared_tokens,
        u64::from(TOKENS),
        Some(u64::from(SHARED_TOKENS)),
        pages(0..3),
        1,
        StateSlotId(2),
    );
    let leaf_b = checkpoint(
        &mut ids,
        &branch_tokens,
        u64::from(TOKENS),
        Some(u64::from(SHARED_TOKENS)),
        pages(0..3),
        1,
        StateSlotId(3),
    );
    assert_ne!(leaf_a.key, leaf_b.key);
    assert_eq!(leaf_a.parent(), Some(root_cp.key));
    assert_eq!(leaf_b.parent(), Some(root_cp.key));

    let mut writer = composite(&directory, 32, 8, 1 << 30);
    let _ = written(&mut writer, &root_cp, None, 1);
    let _ = written(&mut writer, &leaf_a, Some(root_cp.key), 2);
    let _ = written(&mut writer, &leaf_b, Some(root_cp.key), 3);
    writer.close().unwrap();
    drop(writer);

    let geom = geometry();
    let layout = Layout::new(&geom).unwrap();
    let intake = crate::offload::intake_slots(&layout, 1);
    let record_slots = layout.record_slots(2, true);
    let pool = SlabPool::new(PAGE_RECORD, 4 * record_slots + intake + 8, intake).unwrap();
    let (memory_inner, _gpu) = crate::testing::SimulatedGpu::shared_mapped(&geom).unwrap();
    let uploads = HeldUploadCopier::wrap(memory_inner, &geom);
    let memory = MemoryStore::new_flat(IDENTITY, pool.clone(), uploads.copier.clone()).unwrap();
    let gate = Arc::new(Mutex::new(false));
    let staged = Staged::new(
        Some(pool),
        StoppedCopier::shared(&geom).unwrap(),
        crate::disk::DiskThread::start("campaign-t023-shared-ancestor").unwrap(),
    );
    let transport = CompositeGatedTransport {
        inner: staged,
        gate: gate.clone(),
    };
    let directory_lock = crate::testing::directory_lock(&directory).unwrap();
    let scanned = crate::record::scan(
        &directory_lock,
        &IDENTITY,
        &FINGERPRINT,
        geom[0].page_tokens,
        &crate::record::rank_sizes(&geom),
    )
    .unwrap();
    let disk = DiskStore::new(
        directory_lock,
        IDENTITY,
        FINGERPRINT,
        1 << 30,
        geom,
        scanned,
        Box::new(transport),
    )
    .unwrap();
    let mut store = CompositeStore::new(memory, disk).unwrap();
    store.set_restore_timeout(Duration::from_secs(30));

    // Preload the other endpoint's leaf so the distinct restore only waits on
    // the shared ancestor being filled by the first restore.
    super::landed(&mut store, leaf_b.key, leaf_b.bucket, leaf_b.tail_pages, 77);
    assert!(store.memory.record(&leaf_b.key).is_some());

    let hit_a = store.lookup(&shared_tokens, 0, u64::MAX).unwrap();
    let hit_b = store.lookup(&branch_tokens, 0, u64::MAX).unwrap();
    assert_eq!(hit_a.chain.nodes, vec![root_cp.key, leaf_a.key]);
    assert_eq!(hit_b.chain.nodes, vec![root_cp.key, leaf_b.key]);
    assert!(
        store.retains_chain(&hit_b.chain),
        "preloaded leaf must make the second chain eligible for composite restore"
    );

    // First restore starts hanging disk reads for the shared ancestor and its
    // own leaf, then expires into the generation-keyed quarantine.
    store
        .fetch(
            hit_a.clone(),
            InboundTicket {
                key: hit_a.key,
                pages: pages(200..200 + hit_a.pages as u32),
                slot: StateSlotId(5),
            },
        )
        .unwrap();
    let mut events = Vec::new();
    store.poll(&mut events).unwrap();
    assert!(events.is_empty());
    store.set_restore_timeout(Duration::from_nanos(1));
    store.poll(&mut events).unwrap();
    assert!(
        matches!(
            events.as_slice(),
            [StoreEvent::Fetched { key, result: Err(error) }]
                if *key == hit_a.key && error.to_string().contains("timed out")
        ),
        "first distinct restore must deliver its timeout MISS: {events:?}"
    );
    events.clear();
    assert_eq!(store.quarantined.len(), 1);
    assert_eq!(store.inbound_records(), 0);

    // The distinct endpoint restore attaches its resident leaf and waits on
    // the shared ancestor's incomplete memory record without starting a disk
    // read of its own (used_disk == false).
    store
        .fetch(
            hit_b.clone(),
            InboundTicket {
                key: hit_b.key,
                pages: pages(300..300 + hit_b.pages as u32),
                slot: StateSlotId(7),
            },
        )
        .unwrap();
    assert_eq!(store.inbound_records(), 1);
    {
        let inbound = &store.inbound[&hit_b.key];
        assert!(!inbound.used_disk);
        assert_eq!(inbound.reads, 0);
        assert!(!inbound.uploading);
        assert_eq!(
            inbound
                .nodes
                .iter()
                .find(|node| node.key == root_cp.key)
                .map(|node| matches!(node.state, NodeState::Waiting)),
            Some(true),
            "shared ancestor must be waiting on the first restore's incomplete copy"
        );
        assert!(
            inbound
                .nodes
                .iter()
                .find(|node| node.key == leaf_b.key)
                .is_some_and(|node| matches!(node.state, NodeState::Resident))
        );
    }

    // Even with no own disk read, awaiting the shared ancestor is disk-dependent
    // work and the distinct endpoint's deadline must emit its own MISS.
    store.poll(&mut events).unwrap();
    assert!(
        matches!(
            events.as_slice(),
            [StoreEvent::Fetched { key, result: Err(error) }]
                if *key == hit_b.key && error.to_string().contains("timed out")
        ),
        "distinct endpoint waiting on the shared ancestor must deliver one timeout MISS: {events:?}"
    );
    assert_eq!(store.inbound_records(), 0);
    assert_eq!(store.quarantined.len(), 1, "first generation stays quarantined");
    assert_eq!(store.stats().fetch_failed, 2);
    assert_eq!(store.disk.index().node(&root_cp.key).unwrap().pins(), 1);
    assert_eq!(store.disk.index().node(&leaf_a.key).unwrap().pins(), 1);
    assert_eq!(store.disk.index().node(&leaf_b.key).unwrap().pins(), 0);
    assert_eq!(store.memory.index().node(&leaf_b.key).unwrap().pins(), 0);
    assert!(store.memory.record(&leaf_b.key).is_some());
    assert!(uploads.submissions.lock().unwrap().is_empty());

    // Let the old hung reads finish: the quarantined generation releases its
    // host slots and disk pins without emitting or uploading anything.
    events.clear();
    *gate.lock().unwrap() = true;
    let deadline = Instant::now() + Duration::from_secs(5);
    while store.disk_jobs() != 0
        || !store.quarantined.is_empty()
        || store.disk.index().node(&root_cp.key).unwrap().pins() != 0
        || store.disk.index().node(&leaf_a.key).unwrap().pins() != 0
    {
        assert!(Instant::now() < deadline, "shared-ancestor quarantine did not drain");
        let mut drain = Vec::new();
        store.poll(&mut drain).unwrap();
        assert!(drain.is_empty(), "quarantine drain emitted extra events: {drain:?}");
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(events.is_empty());
    assert!(uploads.submissions.lock().unwrap().is_empty());
    assert_eq!(uploads.executed.load(std::sync::atomic::Ordering::SeqCst), 0);

    store.close().unwrap();
    drop(store);
    let _ = fs::remove_dir_all(directory);
}

struct CompositeFaultTransport {
    inner: Staged,
    faults: Arc<Mutex<CompositeFaults>>,
}

#[derive(Default)]
struct CompositeFaults {
    fail: Option<JobId>,
    hold: Option<JobId>,
    held_events: Vec<crate::disk_store::TransportEvent>,
    release_held: bool,
}

impl DiskTransport for CompositeFaultTransport {
    fn store(
        &mut self,
        id: JobId,
        header: Header,
        temporary: std::path::PathBuf,
        path: std::path::PathBuf,
        checkpoint: &PublishedCheckpoint,
        detect: bool,
    ) -> Result<()> {
        self.inner
            .store(id, header, temporary, path, checkpoint, detect)
    }
    fn store_empty(
        &mut self,
        id: JobId,
        header: Header,
        temporary: std::path::PathBuf,
        path: std::path::PathBuf,
    ) -> Result<()> {
        self.inner.store_empty(id, header, temporary, path)
    }
    fn fetch(&mut self, id: JobId, plan: Vec<FetchSegment>, ticket: &InboundTicket) -> Result<()> {
        self.inner.fetch(id, plan, ticket)
    }
    fn cancel_fetch(&mut self, id: JobId) -> Result<FetchCancel> {
        if self.faults.lock().unwrap().hold == Some(id) {
            return Ok(FetchCancel::Pending);
        }
        self.inner.cancel_fetch(id)
    }
    fn truncate(&mut self, id: JobId, path: std::path::PathBuf, length: u64) -> Result<()> {
        self.inner.truncate(id, path, length)
    }
    fn unlink(&mut self, id: JobId, path: std::path::PathBuf) -> Result<()> {
        self.inner.unlink(id, path)
    }
    fn poll(&mut self, events: &mut Vec<crate::disk_store::TransportEvent>) -> Result<()> {
        let mut inner_events = Vec::new();
        self.inner.poll(&mut inner_events)?;
        let mut faults = self.faults.lock().unwrap();
        for event in inner_events {
            match &event {
                crate::disk_store::TransportEvent::Fetched { id, .. }
                    if faults.fail == Some(*id) =>
                {
                    faults.fail = None;
                    events.push(crate::disk_store::TransportEvent::Fetched {
                        id: *id,
                        result: Err(Error::new("injected restore read failure")),
                        excluded_wait: Duration::ZERO,
                    });
                }
                crate::disk_store::TransportEvent::Fetched { id, .. }
                    if faults.hold == Some(*id) =>
                {
                    faults.held_events.push(event);
                }
                _ => events.push(event),
            }
        }
        if faults.release_held {
            faults.release_held = false;
            events.append(&mut faults.held_events);
        }
        Ok(())
    }
    fn close(&mut self) -> Result<()> {
        self.inner.close()
    }
    fn staged(&self) -> Option<&Staged> {
        Some(&self.inner)
    }
    fn staged_mut(&mut self) -> Option<&mut Staged> {
        Some(&mut self.inner)
    }
    fn codec_receive_profiles(&self) -> Vec<[u8; 32]> {
        self.inner.codec_receive_profiles()
    }
    fn decode_counters(&self) -> Option<crate::codec_copy::DecodeCounters> {
        self.inner.decode_counters()
    }
    fn take_shard_packed(&mut self, id: JobId) -> Option<crate::shared::packed::ShardPacked> {
        self.inner.take_shard_packed(id)
    }
}

#[test]
fn t023_composite_errored_multi_read_restore_with_hung_read_emits_timeout_miss() {
    let Some(directory) = test_directory("composite", "campaign-t023-errored-multi-read") else {
        return;
    };
    let geom = geometry();
    let layout = Layout::new(&geom).unwrap();
    let full = history(256);
    let mut ids = Ids::new();
    let root_cp = checkpoint(
        &mut ids,
        &full,
        128,
        None,
        pages(0..2),
        2,
        StateSlotId(1),
    );
    let child_cp = checkpoint(
        &mut ids,
        &full,
        192,
        Some(128),
        pages(0..3),
        1,
        StateSlotId(2),
    );
    let mut writer = composite(&directory, 12, 4, 1 << 30);
    let _ = written(&mut writer, &root_cp, None, 1);
    let _ = written(&mut writer, &child_cp, Some(root_cp.key), 2);
    writer.close().unwrap();
    drop(writer);

    let intake = crate::offload::intake_slots(&layout, 1);
    let record_slots = layout.record_slots(2, true);
    let pool = SlabPool::new(PAGE_RECORD, 2 * record_slots + intake + 4, intake).unwrap();
    let (inner, _gpu) = crate::testing::SimulatedGpu::shared_mapped(&geom).unwrap();
    let uploads = HeldUploadCopier::wrap(inner, &geom);
    let faults = Arc::new(Mutex::new(CompositeFaults::default()));
    let staged = Staged::new(
        Some(pool.clone()),
        StoppedCopier::shared(&geom).unwrap(),
        crate::disk::DiskThread::start("campaign-t023-errored-multi-read").unwrap(),
    );
    let transport = CompositeFaultTransport {
        inner: staged,
        faults: faults.clone(),
    };
    let directory_lock = crate::testing::directory_lock(&directory).unwrap();
    let scanned = crate::record::scan(
        &directory_lock,
        &IDENTITY,
        &FINGERPRINT,
        geom[0].page_tokens,
        &crate::record::rank_sizes(&geom),
    )
    .unwrap();
    let disk = DiskStore::new(
        directory_lock,
        IDENTITY,
        FINGERPRINT,
        1 << 30,
        geom,
        scanned,
        Box::new(transport),
    )
    .unwrap();
    let memory = MemoryStore::new_flat(IDENTITY, pool, uploads.copier.clone()).unwrap();
    let mut store = CompositeStore::new(memory, disk).unwrap();
    store.set_restore_timeout(Duration::from_secs(30));

    let hit = store.lookup(&full, 0, u64::MAX).unwrap();
    assert_eq!(hit.chain.nodes.len(), 2, "restore must read two disk records");
    assert!(store.retains_chain(&hit.chain));
    store
        .fetch(
            hit.clone(),
            InboundTicket {
                key: hit.key,
                pages: pages(900..900 + hit.pages as u32),
                slot: StateSlotId(17),
            },
        )
        .unwrap();
    let mut reads: Vec<(JobId, PrefixKey)> = store
        .jobs
        .iter()
        .filter_map(|(&id, job)| match job {
            DiskJob::Read { node, .. } => Some((id, *node)),
            _ => None,
        })
        .collect();
    assert_eq!(reads.len(), 2, "two disk read jobs must be in flight");
    reads.sort_by_key(|&(_, key)| key.consumed_tokens);
    let (fail_id, _) = reads[0];
    let (hold_id, _) = reads[1];
    {
        let mut state = faults.lock().unwrap();
        state.fail = Some(fail_id);
        state.hold = Some(hold_id);
    }

    // Let the first read fail while the second remains permanently hung.
    let mut events = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(5);
    while store.inbound[&hit.key].error.is_none() {
        assert!(Instant::now() < deadline, "injected read failure did not arrive");
        store.poll(&mut events).unwrap();
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(events.is_empty(), "errored restore must wait for its hung read");
    assert_eq!(store.inbound[&hit.key].reads, 1);

    // The deadline must still fire for an inbound that already carries an error
    // while another read hangs.
    store.set_restore_timeout(Duration::from_nanos(1));
    store.poll(&mut events).unwrap();
    assert!(
        matches!(
            events.as_slice(),
            [StoreEvent::Fetched { key, result: Err(error) }]
                if *key == hit.key && error.to_string().contains("timed out")
        ),
        "errored multi-read restore must deliver a timeout MISS: {events:?}"
    );
    assert_eq!(store.inbound_records(), 0);
    assert_eq!(store.stats().fetch_failed, 1);
    assert!(uploads.submissions.lock().unwrap().is_empty());

    // Release the held late Fetched event; quarantine cleanup must not emit
    // another failure or submit a late GPU upload.
    events.clear();
    faults.lock().unwrap().release_held = true;
    let deadline = Instant::now() + Duration::from_secs(5);
    while store.disk_jobs() != 0
        || !store.quarantined.is_empty()
        || store.disk.index().node(&root_cp.key).unwrap().pins() != 0
        || store.disk.index().node(&child_cp.key).unwrap().pins() != 0
    {
        assert!(Instant::now() < deadline, "held read did not settle");
        let mut drain = Vec::new();
        store.poll(&mut drain).unwrap();
        events.extend(drain);
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(events.is_empty(), "late held read emitted duplicate event: {events:?}");
    assert!(uploads.submissions.lock().unwrap().is_empty());
    assert_eq!(uploads.executed.load(std::sync::atomic::Ordering::SeqCst), 0);
    assert_eq!(store.stats().fetch_failed, 1);

    store.close().unwrap();
    drop(store);
    let _ = fs::remove_dir_all(directory);
}
