/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;
use crate::disk_store::{DiskTransport, FetchCancel, FetchSegment};
use crate::testing::HeldUploadCopier;
use std::sync::{Arc, Mutex};

#[test]
fn t025_enospc_backoff_blocks_fresh_capture_without_evicting_committed_record() {
    let geom = geometry();
    let full = history(512);
    let existing_h = header(&geom, &full, 64, None);
    let existing = scanned(&directory(), existing_h.clone(), 0, true);
    let existing_key = existing.header.key;
    let existing_bytes = existing.bytes;
    assert_eq!(existing_bytes, existing_h.length_with_row());

    let first_hist = history(64);
    let first_h = header(&geom, &first_hist, 64, None);
    let first_len = first_h.length_with_row();
    let limit = existing_bytes + first_len;
    let (mut store, _log) = store_with(vec![existing], limit);
    assert!(store.index().contains(&existing_key));

    let first = checkpoint(
        &mut Ids::new(),
        &first_hist,
        64,
        None,
        vec![PageId(0)],
        1,
        StateSlotId(0),
    );
    assert_eq!(store.store(&first).unwrap(), StoreOutcome::Queued);
    let id = *store.outbound.keys().next().unwrap();
    let mut events = Vec::new();
    store.apply(
        TransportEvent::Stored {
            header: None,
            id,
            result: Err(Error::caused_by(
                "disk full",
                std::io::Error::from(std::io::ErrorKind::StorageFull),
            )),
        },
        &mut events,
    );
    assert!(
        matches!(
            events.as_slice(),
            [StoreEvent::Deferred {
                reason: StoreReason::Budget,
                ..
            }]
        ),
        "{events:?}"
    );
    assert!(store.index().contains(&existing_key));

    // A fresh two-page capture no longer fits beside the committed record. While
    // the ENOSPC backoff is active it must return Retry(Budget) without evicting
    // the committed record or sliding the shared retry timer.
    let second_hist = history(128);
    let second = checkpoint(
        &mut Ids::new(),
        &second_hist,
        128,
        None,
        vec![PageId(0), PageId(1)],
        2,
        StateSlotId(1),
    );
    let outcome = store.store(&second).unwrap();
    assert!(
        store.index().contains(&existing_key),
        "ENOSPC backoff must not evict committed record {existing_key:?} (outcome {outcome:?})"
    );
    assert_eq!(
        outcome,
        StoreOutcome::Retry(StoreReason::Budget),
        "fresh capture during disk write backoff must return Retry(Budget)"
    );
    assert_eq!(store.stats().disk_records, 1);
}

#[test]
fn t023_hung_nvme_restore_times_out_releases_pins_and_reports_failure() {
    let geometry = geometry();
    let directory = directory();
    let full = history(128);
    let root = header(&geometry, &full, 64, None);
    let records = vec![scanned(&directory, root.clone(), 0, true)];
    let (mut store, log) = store_with(records, 1 << 30);
    store.set_restore_timeout(Duration::from_millis(20));

    let hit = store.lookup(&full, 0, u64::MAX).unwrap();
    let ticket = InboundTicket {
        key: hit.key,
        pages: (10..10 + hit.pages as u32).map(PageId).collect(),
        slot: StateSlotId(1),
    };
    store.fetch(hit.clone(), ticket).unwrap();
    assert_eq!(store.stats().inbound_in_flight, 1);
    assert_eq!(store.index().node(&root.key).unwrap().pins(), 1);

    let mut events = Vec::new();
    store.poll(&mut events).unwrap();
    assert!(events.is_empty(), "restore must remain pending before deadline");

    std::thread::sleep(Duration::from_millis(30));
    store.poll(&mut events).unwrap();
    assert!(
        matches!(
            events.as_slice(),
            [StoreEvent::Fetched { key, result: Err(_) }] if *key == hit.key
        ),
        "hung restore must fail with Fetched(Err) after deadline: {events:?}"
    );
    assert_eq!(store.stats().inbound_in_flight, 0);
    assert_eq!(store.index().node(&root.key).unwrap().pins(), 0);
    assert_eq!(store.stats().fetch_failed, 1);

    // A late reply for the quarantined disk job must be ignored without
    // double-failing, unpinning another restore, or emitting a duplicate event.
    log.borrow_mut().events.push(TransportEvent::Fetched {
        id: JobId(1),
        result: Ok(hit.bytes),
        excluded_wait: Duration::ZERO,
    });
    events.clear();
    store.poll(&mut events).unwrap();
    assert!(events.is_empty());
    assert_eq!(store.stats().inbound_in_flight, 0);
    assert_eq!(store.index().node(&root.key).unwrap().pins(), 0);
}


/// Test transport wrapper that suppresses inner poll/completions until the gate
/// opens, so timeouts can be exercised while disk I/O is still pending.
struct GatedTransport {
    inner: Staged,
    gate: Arc<Mutex<bool>>,
}

impl DiskTransport for GatedTransport {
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

fn t023_real_store(
    directory: &std::path::Path,
    geometry: &[CacheGeometry],
    transport: Box<dyn DiskTransport>,
    scanned: Vec<Scanned>,
) -> DiskStore {
    DiskStore::new(
        crate::testing::directory_lock(directory).unwrap(),
        IDENTITY,
        FINGERPRINT,
        1 << 30,
        geometry.to_vec(),
        scanned,
        transport,
    )
    .unwrap()
}

#[test]
fn t023_timeout_fences_inflight_gpu_upload_before_failure_and_prevents_late_overwrite() {
    let geometry = geometry();
    let Some(directory) = crate::testing::test_directory("disk", "campaign-t023-inflight") else {
        return;
    };
    let full = history(128);
    let mut root = header(&geometry, &full, 64, None);
    let root_key = root.key;
    write_record(&directory, &mut root, 1);
    let records = vec![scanned(&directory, root, 0, true)];
    let layout = crate::Layout::new(&geometry).unwrap();
    let intake = crate::offload::intake_slots(&layout, 1);
    let pool = crate::slab::SlabPool::new(
        layout.page_record_bytes,
        layout.record_slots(2, true) + intake + 8,
        intake,
    )
    .unwrap();
    let (inner, gpu) = crate::testing::SimulatedGpu::shared_mapped(&geometry).unwrap();
    let held = HeldUploadCopier::wrap(inner, &geometry);
    let staged = Staged::new(
        Some(pool),
        held.copier.clone(),
        crate::disk::DiskThread::start("campaign-t023-inflight").unwrap(),
    );
    let mut store = t023_real_store(&directory, &geometry, Box::new(staged), records);
    store.set_restore_timeout(Duration::from_secs(30));

    let hit = store.lookup(&full, 0, u64::MAX).unwrap();
    let ticket_pages = pages(100..100 + hit.pages as u32);
    store
        .fetch(
            hit.clone(),
            InboundTicket {
                key: hit.key,
                pages: ticket_pages.clone(),
                slot: StateSlotId(7),
            },
        )
        .unwrap();

    // Wait until the transport submitted the GPU upload, then hold it.
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    let mut events = Vec::new();
    while held.submissions.lock().unwrap().is_empty() {
        assert!(std::time::Instant::now() < deadline);
        store.poll(&mut events).unwrap();
        std::thread::sleep(Duration::from_millis(1));
    }
    let (job_id, submitted_pages, submitted_slot) =
        held.submissions.lock().unwrap()[0].clone();
    assert_eq!(submitted_pages, ticket_pages);
    assert_eq!(submitted_slot, Some(StateSlotId(7)));
    assert_eq!(
        held.executed.load(std::sync::atomic::Ordering::SeqCst),
        0,
        "upload must still be held before timeout"
    );

    // Expire the restore while its GPU upload is still in flight. The store must
    // retain GPU/index ownership and emit no failure until the transport fences.
    store.set_restore_timeout(Duration::from_nanos(1));
    events.clear();
    store.poll(&mut events).unwrap();
    assert!(
        events.is_empty(),
        "timed-out upload must not emit failure while DMA can still target freed ids: {events:?}"
    );
    assert_eq!(store.stats().inbound_in_flight, 1);
    assert_eq!(store.index().node(&root_key).unwrap().pins(), 1);

    // Release the held upload; it executes against the still-owned ticket ids.
    *held.gate_open.lock().unwrap() = true;
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while !events
        .iter()
        .any(|event| matches!(event, StoreEvent::Fetched { key, result: Err(_) } if *key == hit.key))
    {
        assert!(std::time::Instant::now() < deadline, "{events:?}");
        store.poll(&mut events).unwrap();
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(
        held.executed.load(std::sync::atomic::Ordering::SeqCst),
        1,
        "the in-flight upload must complete before the timeout failure frees ids"
    );
    assert_eq!(store.stats().fetch_failed, 1);
    assert_eq!(store.stats().inbound_in_flight, 0);
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while store.index().node(&root_key).unwrap().pins() != 0 {
        assert!(std::time::Instant::now() < deadline);
        let mut drain = Vec::new();
        store.poll(&mut drain).unwrap();
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(held.submissions.lock().unwrap().len(), 1);
    assert_eq!(
        held.executed.load(std::sync::atomic::Ordering::SeqCst),
        1
    );
    assert_eq!(job_id, held.submissions.lock().unwrap()[0].0);

    // Simulate the scheduler handing the released page/slot to a new request.
    let page_sentinel = vec![0xAAu8; layout.page_record_bytes as usize];
    let row_sentinel = vec![0xBBu8; layout.row_record_bytes as usize];
    gpu.pages.lock().unwrap().insert(100, page_sentinel.clone());
    gpu.rows.lock().unwrap().insert(7, row_sentinel.clone());
    for _ in 0..20 {
        let mut drain = Vec::new();
        store.poll(&mut drain).unwrap();
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(
        gpu.pages.lock().unwrap().get(&100),
        Some(&page_sentinel),
        "late upload overwrote a reused GPU page"
    );
    assert_eq!(
        gpu.rows.lock().unwrap().get(&7),
        Some(&row_sentinel),
        "late upload overwrote a reused GPU state slot"
    );
    assert_eq!(held.submissions.lock().unwrap().len(), 1);
    assert_eq!(
        held.executed.load(std::sync::atomic::Ordering::SeqCst),
        1
    );

    store.close().unwrap();
    drop(store);
    let _ = fs::remove_dir_all(directory);
}

#[test]
fn t023_timeout_cancels_pending_disk_fetch_before_any_late_upload_is_submitted() {
    let geometry = geometry();
    let Some(directory) = crate::testing::test_directory("disk", "campaign-t023-pending") else {
        return;
    };
    let full = history(128);
    let mut root = header(&geometry, &full, 64, None);
    let root_key = root.key;
    write_record(&directory, &mut root, 2);
    let records = vec![scanned(&directory, root, 0, true)];
    let layout = crate::Layout::new(&geometry).unwrap();
    let intake = crate::offload::intake_slots(&layout, 1);
    let pool = crate::slab::SlabPool::new(
        layout.page_record_bytes,
        layout.record_slots(2, true) + intake + 8,
        intake,
    )
    .unwrap();
    let (inner, _gpu) = crate::testing::SimulatedGpu::shared_mapped(&geometry).unwrap();
    let held = HeldUploadCopier::wrap(inner, &geometry);
    let gate = Arc::new(Mutex::new(false));
    let staged = Staged::new(
        Some(pool),
        held.copier.clone(),
        crate::disk::DiskThread::start("campaign-t023-pending").unwrap(),
    );
    let transport = GatedTransport {
        inner: staged,
        gate: gate.clone(),
    };
    let mut store = t023_real_store(&directory, &geometry, Box::new(transport), records);
    store.set_restore_timeout(Duration::from_nanos(1));

    let hit = store.lookup(&full, 0, u64::MAX).unwrap();
    store
        .fetch(
            hit.clone(),
            InboundTicket {
                key: hit.key,
                pages: pages(300..300 + hit.pages as u32),
                slot: StateSlotId(9),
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
        "pending disk restore must time out with Fetched(Err): {events:?}"
    );
    assert!(
        held.submissions.lock().unwrap().is_empty(),
        "cancelled restore must not submit an upload after failure"
    );
    assert_eq!(
        store.index().node(&root_key).unwrap().pins(),
        1,
        "staged disk I/O still owns a quarantined index pin"
    );

    // Let the disk thread settle its cancelled reads and close its segment. The
    // transport must unwind without ever submitting a GPU upload, then release
    // the quarantined index pin via its Fetched event.
    *gate.lock().unwrap() = true;
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while store.index().node(&root_key).unwrap().pins() != 0 {
        assert!(std::time::Instant::now() < deadline);
        events.clear();
        store.poll(&mut events).unwrap();
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(
        held.submissions.lock().unwrap().is_empty(),
        "timed-out disk fetch submitted a late GPU upload after cancellation: {:?}",
        *held.submissions.lock().unwrap()
    );
    assert_eq!(
        held.executed.load(std::sync::atomic::Ordering::SeqCst),
        0,
        "no GPU upload may execute for a cancelled restore"
    );
    assert!(
        events.is_empty(),
        "quarantine settlement must not emit a duplicate failure event: {events:?}"
    );

    store.close().unwrap();
    drop(store);
    let _ = fs::remove_dir_all(directory);
}


#[test]
fn t023_default_cancel_fetch_is_pending_and_holds_ticket_resources() {
    // A wrapper that inherits DiskTransport's default cancel_fetch must never
    // report Cancelled: the default is Pending, so timeout keeps GPU ticket
    // resources and disk index pins owned instead of allowing a late overwrite.
    struct HangingTransport;
    impl DiskTransport for HangingTransport {
        fn store(
            &mut self,
            _: JobId,
            _: Header,
            _: std::path::PathBuf,
            _: std::path::PathBuf,
            _: &PublishedCheckpoint,
            _: bool,
        ) -> Result<()> {
            Ok(())
        }
        fn fetch(
            &mut self,
            _: JobId,
            _: Vec<FetchSegment>,
            _: &InboundTicket,
        ) -> Result<()> {
            Ok(())
        }
        fn truncate(&mut self, _: JobId, _: std::path::PathBuf, _: u64) -> Result<()> {
            Ok(())
        }
        fn unlink(&mut self, _: JobId, _: std::path::PathBuf) -> Result<()> {
            Ok(())
        }
        fn poll(&mut self, _: &mut Vec<TransportEvent>) -> Result<()> {
            Ok(())
        }
        fn close(&mut self) -> Result<()> {
            Ok(())
        }
    }

    let geometry = geometry();
    let Some(directory) = crate::testing::test_directory("disk", "t023-default-cancel") else {
        return;
    };
    let full = history(128);
    let root = header(&geometry, &full, 64, None);
    let root_key = root.key;
    let records = vec![scanned(&directory, root, 0, true)];
    let mut store = DiskStore::new(
        crate::testing::directory_lock(&directory).unwrap(),
        IDENTITY,
        FINGERPRINT,
        1 << 30,
        geometry,
        records,
        Box::new(HangingTransport),
    )
    .unwrap();
    store.set_restore_timeout(Duration::from_nanos(1));

    let hit = store.lookup(&full, 0, u64::MAX).unwrap();
    store
        .fetch(
            hit.clone(),
            InboundTicket {
                key: hit.key,
                pages: (10..10 + hit.pages as u32).map(PageId).collect(),
                slot: StateSlotId(1),
            },
        )
        .unwrap();
    let mut events = Vec::new();
    store.poll(&mut events).unwrap();
    assert!(
        events.is_empty(),
        "default Pending cancellation must not release ticket resources: {events:?}"
    );
    assert_eq!(store.stats().inbound_in_flight, 1);
    assert_eq!(store.index().node(&root_key).unwrap().pins(), 1);
    assert_eq!(
        DiskTransport::cancel_fetch(&mut HangingTransport, JobId(1)).unwrap(),
        FetchCancel::Pending
    );

    store.close().unwrap();
    drop(store);
    let _ = fs::remove_dir_all(directory);
}
