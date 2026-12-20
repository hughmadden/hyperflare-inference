/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;
use flare_selene::{
    JobId, Layout, PublishedCheckpoint,
    disk::{DiskThread, Faults},
    disk_store::{
        DiskStore, DiskTransport, FetchSegment, RECORDS_IN_FLIGHT, Staged, TransportEvent,
    },
    record::Header,
    slab::SlabPool,
    testing,
};
use std::{
    cell::RefCell,
    path::PathBuf,
    rc::Rc,
    time::{Duration, Instant},
};

// Delay only delivery of real disk write completions. Reads, writes, queue admission,
// checkpoint pins and inbound tickets use their ordinary implementations.
#[derive(Default)]
struct Acks {
    submitted: Vec<(crate::cache::CheckpointId, JobId)>,
    held: Vec<TransportEvent>,
    release: Option<JobId>,
    drain: bool,
}
struct Paced(Staged, Rc<RefCell<Acks>>);
impl DiskTransport for Paced {
    fn store(
        &mut self,
        id: JobId,
        header: Header,
        tmp: PathBuf,
        path: PathBuf,
        p: &PublishedCheckpoint,
        detect: bool,
    ) -> flare_selene::Result<()> {
        self.0.store(id, header, tmp, path, p, detect)?;
        self.1.borrow_mut().submitted.push((p.id, id));
        Ok(())
    }
    fn fetch(
        &mut self,
        id: JobId,
        plan: Vec<FetchSegment>,
        ticket: &flare_selene::InboundTicket,
    ) -> flare_selene::Result<()> {
        self.0.fetch(id, plan, ticket)
    }
    fn truncate(&mut self, id: JobId, path: PathBuf, length: u64) -> flare_selene::Result<()> {
        self.0.truncate(id, path, length)
    }
    fn unlink(&mut self, id: JobId, path: PathBuf) -> flare_selene::Result<()> {
        self.0.unlink(id, path)
    }
    fn poll(&mut self, out: &mut Vec<TransportEvent>) -> flare_selene::Result<()> {
        let mut a = self.1.borrow_mut();
        self.0.poll(&mut a.held)?;
        let release = a.release.take();
        let drain = a.drain;
        for event in a.held.extract_if(.., |e| match e {
            TransportEvent::Stored { id, .. } => drain || Some(*id) == release,
            TransportEvent::StoreInvalidated { id, .. } => drain || Some(*id) == release,
            _ => true,
        }) {
            out.push(event);
        }
        Ok(())
    }
    fn close(&mut self) -> flare_selene::Result<()> {
        self.1.borrow_mut().drain = true;
        self.0.close()
    }
    fn staged(&self) -> Option<&Staged> {
        Some(&self.0)
    }
    fn staged_mut(&mut self) -> Option<&mut Staged> {
        Some(&mut self.0)
    }
}

fn pump(worker: &mut Worker<'_>, done: impl Fn(&Worker<'_>) -> bool) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while !done(worker) {
        assert!(
            Instant::now() < deadline,
            "disk capture/restore did not settle"
        );
        worker.service_store().unwrap();
        std::thread::yield_now();
    }
}

#[test]
fn contested_disk_record_slots_recover_a_deep_prefix_without_pinning_waiters() {
    let Some(dir) = testing::test_directory("disk", "capture-pressure") else {
        return;
    };
    let mut fixture = Fixture::new();
    fixture.config.limits.pages = 128;
    fixture.config.limits.snapshots = 64;
    fixture.config.limits.max_sequence_tokens = 256;
    fixture.config.prepared_sequence_tokens = 256;
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    // Use measured graph timings of ten seconds per graph so every
    // publication's saved-prefill estimate dwarfs any measured transfer time:
    // the disk queue, not the spill cost gate, binds on every host. One
    // millisecond timings leave the gate's verdict host-dependent because the
    // restore phase's wall-clocked inbound rate sample can price a one-page
    // record out of profitability.
    let mut graphs = crate::model::testing::manifest(&fixture.config).graphs;
    for graph in &mut graphs {
        graph.estimated_duration_ns = 10_000_000_000;
    }
    worker.scheduler.measured_graph_durations(&graphs).unwrap();
    let geom = vec![testing::geometry(64, &[("kv", 4096)], 4096)];
    let layout = Layout::new(&geom).unwrap();
    let slots = flare_selene::offload::intake_slots(&layout, 1);
    let pool = SlabPool::new(layout.page_record_bytes, slots, slots).unwrap();
    let (copier, memory) = testing::SimulatedGpu::shared_mapped(&geom).unwrap();
    let fault = dir.join("fail-directory-sync");
    let disk = DiskThread::start_with_faults(
        "pressure-records",
        Faults {
            fail_dir_sync: Some(fault.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    let acks = Rc::new(RefCell::new(Acks::default()));
    let store = DiskStore::new(
        testing::directory_lock(&dir).unwrap(),
        fixture.config.identity,
        flare_selene::geometry::fingerprint(&geom),
        1 << 26,
        geom,
        vec![],
        Box::new(Paced(Staged::new(Some(pool), copier, disk), acks.clone())),
    )
    .unwrap();
    worker.attach_store(Some(Box::new(store)));
    let fillers: Vec<_> = (0..RECORDS_IN_FLIGHT)
        .map(|i| unpinned_checkpoint(&mut worker, 10 + i as u32, 64))
        .collect();
    let short = unpinned_checkpoint(&mut worker, 2, 64);
    let long = unpinned_checkpoint(&mut worker, 1, 192);
    let publication = worker.scheduler.publication(long).unwrap();
    for (i, p) in publication.chain_pages.iter().enumerate() {
        memory
            .pages
            .lock()
            .unwrap()
            .insert(p.0, vec![31 + i as u8; layout.page_record_bytes as usize]);
    }
    worker.service_store().unwrap();
    assert_eq!(
        worker.store.as_ref().unwrap().stats().outbound_in_flight,
        RECORDS_IN_FLIGHT
    );
    assert!(fillers.iter().all(|&id| pins(&worker, id) == 1));
    assert_eq!((pins(&worker, short), pins(&worker, long)), (0, 0));
    assert_eq!(
        worker.deferred_stores,
        [
            (short, flare_selene::StoreReason::Queue),
            (long, flare_selene::StoreReason::Queue)
        ]
    );
    let release = |worker: &mut Worker<'_>, index: usize| {
        let job = acks.borrow().submitted[index].1;
        pump(worker, |_| {
            acks.borrow()
                .held
                .iter()
                .any(|e| matches!(e, TransportEvent::Stored {id, result: Ok(_), ..} if *id == job))
        });
        acks.borrow_mut().release = Some(job);
    };
    release(&mut worker, 0);
    let fresh = unpinned_checkpoint(&mut worker, 20, 64);
    worker.service_store().unwrap();
    let first = acks.borrow().submitted[RECORDS_IN_FLIGHT].0;
    release(&mut worker, 1);
    let fresh2 = unpinned_checkpoint(&mut worker, 21, 64);
    worker.service_store().unwrap();
    let second = acks.borrow().submitted[RECORDS_IN_FLIGHT + 1].0;
    assert_eq!(second, fresh2, "fresh publication lost the ordinary slot");
    release(&mut worker, RECORDS_IN_FLIGHT);
    let _fresh3 = unpinned_checkpoint(&mut worker, 22, 64);
    worker.service_store().unwrap();
    let third = acks.borrow().submitted[RECORDS_IN_FLIGHT + 2].0;
    assert_eq!(
        third, short,
        "re-armed promotion should pick the oldest equal-depth retry (true FIFO across passes)"
    );
    assert_eq!(
        worker.store.as_ref().unwrap().stats().outbound_in_flight,
        RECORDS_IN_FLIGHT
    );
    // Force a real eviction of every checkpoint not held by an outstanding copy.
    assert_eq!(
        worker
            .scheduler
            .reset_prefix_cache()
            .unwrap()
            .remaining_checkpoints,
        RECORDS_IN_FLIGHT
    );
    for p in &publication.chain_pages {
        memory.pages.lock().unwrap().remove(&p.0);
    }
    let (incoming, generation) = fixture.incoming(vec![1; 193], 1);
    worker.pending.push_back(incoming);
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let handle = worker.active.iter().flatten().next().unwrap().request;
    if worker.scheduler.request(handle).unwrap().phase == RequestPhase::Inbound {
        pump(&mut worker, |w| {
            w.scheduler.request(handle).unwrap().phase == RequestPhase::Restore
        });
    }
    let live = worker.scheduler.request(handle).unwrap();
    eprintln!(
        "record_slots={} first_was_long={} first_was_fresh={} second_was_fresh={} reused_tokens={}",
        RECORDS_IN_FLIGHT,
        first == long,
        first == fresh,
        second == fresh2,
        live.reused_prompt_tokens()
    );
    assert_eq!(first, long);
    assert_eq!(live.reused_prompt_tokens(), 192);
    assert_eq!(live.phase, RequestPhase::Restore);
    let pages = live.pages().take(3).collect::<Vec<_>>();
    assert_eq!(pages.len(), 3);
    for (i, p) in pages.iter().enumerate() {
        assert_eq!(memory.pages.lock().unwrap()[&p.0], vec![31 + i as u8; 4096]);
    }
    assert_eq!(
        worker.store.as_ref().unwrap().stats().outbound_in_flight,
        RECORDS_IN_FLIGHT
    );
    generation.cancel();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    acks.borrow_mut().drain = true;
    pump(&mut worker, |w| {
        w.store.as_ref().unwrap().stats().outbound_in_flight == 0
    });
    // Force a real record publication failure, not a scripted StoreOutcome.
    // Hold completions so the failed publication's completion cannot reach the
    // scheduler before its copy pin is observed; the directory-sync fault only
    // fires asynchronously in the disk thread at publish finalization.
    acks.borrow_mut().drain = false;
    std::fs::write(&fault, []).unwrap();
    let aborted = unpinned_checkpoint(&mut worker, 23, 64);
    worker.service_store().unwrap();
    let abort_job = acks
        .borrow()
        .submitted
        .iter()
        .find(|(id, _)| *id == aborted)
        .map(|(_, job)| *job)
        .expect("abort publication did not queue");
    assert_eq!(pins(&worker, aborted), 1);
    // The injected failure materializes at publish finalization and is reported
    // as StoreInvalidated (the post-rename failure removes the destination):
    // wait for that completion to land in the held set, then deliver exactly it
    // and require the one copy pin to be released once.
    pump(&mut worker, |_| {
        acks.borrow()
            .held
            .iter()
            .any(|e| matches!(e, TransportEvent::StoreInvalidated { id, .. } if *id == abort_job))
    });
    acks.borrow_mut().release = Some(abort_job);
    pump(&mut worker, |w| pins(w, aborted) == 0);
    assert_eq!(
        fixture.metrics.host_retry_abandoned[5].load(Ordering::Relaxed),
        1
    );
    assert_eq!(
        worker
            .scheduler
            .reset_prefix_cache()
            .unwrap()
            .remaining_checkpoints,
        0
    );
    std::fs::remove_file(&fault).unwrap();
    let closing: Vec<_> = (0..=RECORDS_IN_FLIGHT)
        .map(|i| unpinned_checkpoint(&mut worker, 40 + i as u32, 64))
        .collect();
    worker.service_store().unwrap();
    assert!(
        closing[..RECORDS_IN_FLIGHT]
            .iter()
            .all(|&id| pins(&worker, id) == 1)
    );
    let waiter = closing[RECORDS_IN_FLIGHT];
    assert_eq!(pins(&worker, waiter), 0);
    let mut shutdown = Shutdown {
        drained: true,
        error: None,
    };
    worker.close_store(&mut shutdown);
    assert!(shutdown.drained && shutdown.error.is_none() && worker.store.is_none());
    assert_eq!(pins(&worker, waiter), 0);
    let pins_after_close: u64 = closing.iter().map(|&id| pins(&worker, id)).sum();
    eprintln!(
        "abort_pins=0 shutdown_waiter_pins=0 closing_copy_pins_before={} closing_copy_pins_after={} drained={}",
        RECORDS_IN_FLIGHT, pins_after_close, shutdown.drained
    );
    // close_store drains DiskStore without mutating scheduler pins, verifying clean
    // drain with an unpinned waiter still resident.
    assert_eq!(pins_after_close, RECORDS_IN_FLIGHT as u64);
    drop(worker);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn disk_write_backoff_suppresses_budget_and_queue_store_retries() {
    use flare_selene::{StoreOutcome::*, StoreReason};

    for reason in [StoreReason::Budget, StoreReason::Queue] {
        let mut fixture = Fixture::new();
        fixture.config.limits.pages = 32;
        let (_sender, receiver) = mpsc::channel();
        let mut worker = fixture.worker(receiver);
        let mut store = FakeStore::new(None);
        store.disk_write_backoff = true;
        store.store_outcomes.push_back(Retry(reason));
        worker.attach_store(Some(Box::new(store)));

        let id = unpinned_checkpoint(&mut worker, 9, 64);
        worker.service_store().unwrap();
        assert_eq!(worker.deferred_stores, [(id, reason)]);
        assert_eq!(pins(&worker, id), 0);
        assert_eq!(fake_store(&mut worker).stored.len(), 1);

        // Unrelated store progress during ENOSPC backoff must not re-claim a
        // Budget/Queue deferral and burn another store attempt.
        fake_store(&mut worker).progress += 1;
        fake_store(&mut worker).store_outcomes.push_back(Queued);
        worker.service_store().unwrap();
        assert_eq!(fake_store(&mut worker).stored.len(), 1);
        assert_eq!(worker.deferred_stores, [(id, reason)]);
        assert_eq!(pins(&worker, id), 0);

        // The single backoff-expiry progress edge retries once and queues.
        fake_store(&mut worker).disk_write_backoff = false;
        fake_store(&mut worker).progress += 1;
        worker.service_store().unwrap();
        assert_eq!(fake_store(&mut worker).stored.len(), 2);
        assert!(worker.deferred_stores.is_empty());
        assert_eq!(pins(&worker, id), 1);
    }
}
