/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;
use std::collections::VecDeque;
use std::ops::ControlFlow;
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

#[test]
fn t016_shutdown_copyout_flush_respects_drain_deadline_while_events_arrive() {
    struct EventSpewingStore {
        started: Instant,
        store_calls: Arc<std::sync::atomic::AtomicUsize>,
    }
    impl flare_selene::HostStore for EventSpewingStore {
        fn lookup(
            &mut self,
            _: &dyn flare_selene::History,
            _: u64,
            _: u64,
        ) -> Option<flare_selene::HostHit> {
            None
        }
        fn store(
            &mut self,
            _: &flare_selene::PublishedCheckpoint,
        ) -> flare_selene::Result<flare_selene::StoreOutcome> {
            self.store_calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(flare_selene::StoreOutcome::Retry(
                flare_selene::StoreReason::Queue,
            ))
        }
        fn fetch(
            &mut self,
            _: flare_selene::HostHit,
            _: flare_selene::InboundTicket,
        ) -> flare_selene::Result<()> {
            Err("unused".into())
        }
        fn poll(
            &mut self,
            events: &mut Vec<flare_selene::StoreEvent>,
        ) -> flare_selene::Result<()> {
            if self.started.elapsed() < Duration::from_millis(250) {
                events.push(flare_selene::StoreEvent::Stored {
                    checkpoint: crate::cache::CheckpointId::new(1),
                    key: flare_selene::PrefixKey {
                        consumed_tokens: 64,
                        digest: [0; 16],
                    },
                    result: Ok(0),
                });
            }
            Ok(())
        }
        fn stats(&self) -> flare_selene::StoreStats {
            flare_selene::StoreStats {
                outbound_in_flight: 1,
                ..Default::default()
            }
        }
        fn close(&mut self) -> flare_selene::Result<()> {
            Ok(())
        }
    }

    let fixture = Fixture::new();
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    worker.drain_store_timeout = Duration::from_millis(20);
    let store_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    worker.attach_store(Some(Box::new(EventSpewingStore {
        started: Instant::now(),
        store_calls: store_calls.clone(),
    })));
    let checkpoint = super::unpinned_checkpoint(&mut worker, 7, 64);
    assert!(
        worker.scheduler.publication(checkpoint).is_some(),
        "test requires a pending publication"
    );
    let started = Instant::now();
    worker.flush_deferred_active_copyouts_for_shutdown();
    let elapsed = started.elapsed();
    assert!(
        store_calls.load(std::sync::atomic::Ordering::Relaxed) > 0,
        "flush did not reach the publication"
    );
    assert!(
        elapsed < Duration::from_millis(120),
        "shutdown copyout flush ignored drain_store_timeout while store events kept arriving (elapsed {elapsed:?})"
    );
}

#[test]
fn t022_cache_reset_drains_outbound_pin_and_vram_fitting_admission_stays_in_device() {
    struct HoldingOutboundStore {
        store_ids: Arc<Mutex<Vec<crate::cache::CheckpointId>>>,
        events: VecDeque<flare_selene::StoreEvent>,
    }
    impl flare_selene::HostStore for HoldingOutboundStore {
        fn lookup(
            &mut self,
            _: &dyn flare_selene::History,
            _: u64,
            _: u64,
        ) -> Option<flare_selene::HostHit> {
            None
        }
        fn store(
            &mut self,
            checkpoint: &flare_selene::PublishedCheckpoint,
        ) -> flare_selene::Result<flare_selene::StoreOutcome> {
            self.store_ids.lock().unwrap().push(checkpoint.id);
            self.events.push_back(flare_selene::StoreEvent::Stored {
                checkpoint: checkpoint.id,
                key: checkpoint.key,
                result: Ok(4096),
            });
            Ok(flare_selene::StoreOutcome::Queued)
        }
        fn fetch(
            &mut self,
            _: flare_selene::HostHit,
            _: flare_selene::InboundTicket,
        ) -> flare_selene::Result<()> {
            Err("unused".into())
        }
        fn poll(
            &mut self,
            events: &mut Vec<flare_selene::StoreEvent>,
        ) -> flare_selene::Result<()> {
            events.extend(self.events.drain(..));
            Ok(())
        }
        fn stats(&self) -> flare_selene::StoreStats {
            flare_selene::StoreStats {
                outbound_in_flight: self.events.len(),
                ..Default::default()
            }
        }
        fn close(&mut self) -> flare_selene::Result<()> {
            Ok(())
        }
    }

    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::channel();
    let mut worker = super::prompt_capture_worker(&fixture, receiver);
    worker.scheduler.set_device_pages(2);
    let store_ids = Arc::new(Mutex::new(Vec::new()));
    worker.attach_store(Some(Box::new(HoldingOutboundStore {
        store_ids: store_ids.clone(),
        events: VecDeque::new(),
    })));

    let _first = super::capture_store_prompt(&fixture, &mut worker, &sender, 3, 1, 1);
    assert!(worker.service_store().unwrap());
    let checkpoint = {
        let ids = store_ids.lock().unwrap();
        assert_eq!(ids.len(), 1, "publication was not submitted");
        ids[0]
    };
    assert!(worker.publish().unwrap());
    assert_eq!(
        worker.scheduler.active_request_count(),
        0,
        "first request must retire to make its checkpoint idle"
    );
    assert_eq!(
        super::pins(&worker, checkpoint),
        1,
        "outbound publication must pin its checkpoint"
    );

    let (reply_tx, reply_rx) = mpsc::sync_channel(1);
    let mut executor = super::TimingStubExecutor::new(&fixture.config);
    worker
        .handle_admin_command(
            &mut executor,
            super::super::AdminCommand::CacheReset(reply_tx),
        )
        .unwrap();
    let report = reply_rx.recv().unwrap().unwrap();
    let remaining = report.remaining_checkpoints;
    let cache_empty = worker.scheduler.prefix_cache_empty();
    let pins_after = worker
        .scheduler
        .cache()
        .checkpoint(checkpoint)
        .ok()
        .map_or(0, |checkpoint| checkpoint.pin_count());

    let (incoming, _generation) = fixture.incoming(vec![4; 64], 1);
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let handle = worker
        .active
        .iter()
        .flatten()
        .next()
        .expect("second request admitted")
        .request;
    let live = worker.scheduler.request(handle).unwrap();
    let pages: Vec<_> = live
        .pages()
        .chain(live.campaign_reserved_pages().iter().copied())
        .collect();
    let spilled: Vec<_> = pages.iter().filter(|page| page.0 >= 2).collect();
    worker.scheduler.cancel(handle).unwrap();

    assert_eq!(
        remaining, 0,
        "cache reset left {remaining} outbound-pinned checkpoint(s)"
    );
    assert!(
        cache_empty,
        "prefix cache was not empty after cache reset drained idle outbound transfers"
    );
    assert_eq!(
        pins_after, 0,
        "outbound GPU pin survived cache reset"
    );
    assert!(
        spilled.is_empty(),
        "a request fitting 2-page device VRAM spilled to host VMM pages {spilled:?}"
    );
}

#[test]
fn t020_shutdown_flush_retries_inflight_child_and_descendants_until_parent_lands() {
    use flare_selene::{PrefixKey, StoreOutcome, StoreReason};

    #[derive(Default)]
    struct State {
        parent: Option<PrefixKey>,
        child: Option<PrefixKey>,
        grandchild: Option<PrefixKey>,
        parent_outbound: bool,
        calls: Vec<(PrefixKey, StoreOutcome)>,
    }
    struct InflightChainStore {
        state: Arc<Mutex<State>>,
        events: VecDeque<flare_selene::StoreEvent>,
    }
    impl flare_selene::HostStore for InflightChainStore {
        fn lookup(
            &mut self,
            _: &dyn flare_selene::History,
            _: u64,
            _: u64,
        ) -> Option<flare_selene::HostHit> {
            None
        }
        fn store(
            &mut self,
            checkpoint: &flare_selene::PublishedCheckpoint,
        ) -> flare_selene::Result<StoreOutcome> {
            let mut state = self.state.lock().unwrap();
            let outcome = if Some(checkpoint.key) == state.parent {
                if !state.parent_outbound {
                    state.parent_outbound = true;
                    self.events.push_back(flare_selene::StoreEvent::Stored {
                        checkpoint: checkpoint.id,
                        key: checkpoint.key,
                        result: Ok(4096),
                    });
                }
                StoreOutcome::Queued
            } else if Some(checkpoint.key) == state.child || Some(checkpoint.key) == state.grandchild {
                if state.parent_outbound {
                    StoreOutcome::Retry(StoreReason::Inflight)
                } else {
                    StoreOutcome::Queued
                }
            } else {
                StoreOutcome::Queued
            };
            state.calls.push((checkpoint.key, outcome));
            Ok(outcome)
        }
        fn fetch(
            &mut self,
            _: flare_selene::HostHit,
            _: flare_selene::InboundTicket,
        ) -> flare_selene::Result<()> {
            Err("unused".into())
        }
        fn poll(
            &mut self,
            events: &mut Vec<flare_selene::StoreEvent>,
        ) -> flare_selene::Result<()> {
            while let Some(event) = self.events.pop_front() {
                if let flare_selene::StoreEvent::Stored { .. } = &event {
                    self.state.lock().unwrap().parent_outbound = false;
                }
                events.push(event);
            }
            Ok(())
        }
        fn stats(&self) -> flare_selene::StoreStats {
            flare_selene::StoreStats {
                outbound_in_flight: usize::from(self.state.lock().unwrap().parent_outbound),
                ..Default::default()
            }
        }
        fn close(&mut self) -> flare_selene::Result<()> {
            Ok(())
        }
    }

    let mut fixture = Fixture::new();
    fixture.config.prepared_sequence_tokens = 1024;
    fixture.config.limits.max_sequence_tokens = 1024;
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    worker.drain_store_timeout = Duration::from_secs(1);
    let state = Arc::new(Mutex::new(State::default()));
    worker.attach_store(Some(Box::new(InflightChainStore {
        state: state.clone(),
        events: VecDeque::new(),
    })));

    let parent = super::unpinned_checkpoint(&mut worker, 42, 64);
    let child = super::unpinned_checkpoint(&mut worker, 42, 128);
    let grandchild = super::unpinned_checkpoint(&mut worker, 42, 192);
    let parent_pub = worker.scheduler.publication(parent).unwrap();
    let child_pub = worker.scheduler.publication(child).unwrap();
    let grandchild_pub = worker.scheduler.publication(grandchild).unwrap();
    assert!(
        child_pub.ancestors.contains(&parent_pub.key),
        "child must chain under parent"
    );
    assert!(
        grandchild_pub.ancestors.contains(&child_pub.key),
        "grandchild must chain under child"
    );
    {
        let mut state = state.lock().unwrap();
        state.parent = Some(parent_pub.key);
        state.child = Some(child_pub.key);
        state.grandchild = Some(grandchild_pub.key);
    }

    let started = Instant::now();
    worker.flush_deferred_active_copyouts_for_shutdown();
    assert!(
        started.elapsed() < Duration::from_millis(500),
        "shutdown flush did not finish promptly"
    );

    let state = state.lock().unwrap();
    let outcomes = |key: PrefixKey| -> Vec<StoreOutcome> {
        state
            .calls
            .iter()
            .filter(|(called, _)| *called == key)
            .map(|(_, outcome)| *outcome)
            .collect()
    };
    assert!(
        outcomes(parent_pub.key).contains(&StoreOutcome::Queued),
        "parent must be queued"
    );
    let child_calls = outcomes(child_pub.key);
    assert!(
        child_calls.contains(&StoreOutcome::Retry(StoreReason::Inflight)),
        "child must initially defer for in-flight parent: {child_calls:?}"
    );
    for (name, key) in [("child", child_pub.key), ("grandchild", grandchild_pub.key)] {
        let calls = outcomes(key);
        assert!(
            calls.contains(&StoreOutcome::Queued),
            "shutdown must retry/defer {name} until parent lands instead of abandoning it: {calls:?}"
        );
    }
}

/// Drive a non-blocking cache reset to completion the way the worker run loop
/// does: poll the store, advance the pending reset, and yield between passes.
fn drive_cache_reset(
    worker: &mut Worker<'_>,
    reply_rx: &mpsc::Receiver<Result<crate::execution::CacheResetReport>>,
) -> Result<crate::execution::CacheResetReport> {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if let Ok(reply) = reply_rx.try_recv() {
            return reply;
        }
        assert!(Instant::now() < deadline, "cache reset did not complete");
        worker.service_store().unwrap();
        worker.advance_cache_reset().unwrap();
        std::thread::sleep(Duration::from_millis(1));
    }
}

struct DelayedOutboundStore {
    store_ids: Arc<Mutex<Vec<crate::cache::CheckpointId>>>,
    injected: Arc<Mutex<VecDeque<flare_selene::StoreEvent>>>,
    pending: VecDeque<(Instant, flare_selene::StoreEvent)>,
    delay: Duration,
    never: bool,
    in_flight: usize,
}

impl DelayedOutboundStore {
    fn new(
        store_ids: Arc<Mutex<Vec<crate::cache::CheckpointId>>>,
        delay: Duration,
        never: bool,
    ) -> Self {
        Self::new_with_injected(
            store_ids,
            delay,
            never,
            Arc::new(Mutex::new(VecDeque::new())),
        )
    }

    fn new_with_injected(
        store_ids: Arc<Mutex<Vec<crate::cache::CheckpointId>>>,
        delay: Duration,
        never: bool,
        injected: Arc<Mutex<VecDeque<flare_selene::StoreEvent>>>,
    ) -> Self {
        Self {
            store_ids,
            injected,
            pending: VecDeque::new(),
            delay,
            never,
            in_flight: 0,
        }
    }
}

impl flare_selene::HostStore for DelayedOutboundStore {
    fn lookup(
        &mut self,
        _: &dyn flare_selene::History,
        _: u64,
        _: u64,
    ) -> Option<flare_selene::HostHit> {
        None
    }
    fn store(
        &mut self,
        checkpoint: &flare_selene::PublishedCheckpoint,
    ) -> flare_selene::Result<flare_selene::StoreOutcome> {
        self.store_ids.lock().unwrap().push(checkpoint.id);
        self.in_flight += 1;
        if !self.never {
            self.pending.push_back((
                Instant::now() + self.delay,
                flare_selene::StoreEvent::Stored {
                    checkpoint: checkpoint.id,
                    key: checkpoint.key,
                    result: Ok(4096),
                },
            ));
        }
        Ok(flare_selene::StoreOutcome::Queued)
    }
    fn fetch(
        &mut self,
        _: flare_selene::HostHit,
        _: flare_selene::InboundTicket,
    ) -> flare_selene::Result<()> {
        Err("unused".into())
    }
    fn poll(
        &mut self,
        events: &mut Vec<flare_selene::StoreEvent>,
    ) -> flare_selene::Result<()> {
        if let Ok(mut injected) = self.injected.lock() {
            events.extend(injected.drain(..));
        }
        let now = Instant::now();
        while self.pending.front().is_some_and(|(ready, _)| now >= *ready) {
            events.push(self.pending.pop_front().unwrap().1);
            self.in_flight = self.in_flight.saturating_sub(1);
        }
        Ok(())
    }
    fn stats(&self) -> flare_selene::StoreStats {
        flare_selene::StoreStats {
            outbound_in_flight: self.in_flight,
            ..Default::default()
        }
    }
    fn close(&mut self) -> flare_selene::Result<()> {
        Ok(())
    }
}

#[test]
fn t022_cache_reset_bounded_drains_delayed_outbound_completion_before_reset() {
    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::channel();
    let mut worker = super::prompt_capture_worker(&fixture, receiver);
    worker.scheduler.set_device_pages(2);
    worker.cache_reset_drain_timeout = Duration::from_millis(500);
    let store_ids = Arc::new(Mutex::new(Vec::new()));
    worker.attach_store(Some(Box::new(DelayedOutboundStore::new(
        store_ids.clone(),
        Duration::from_millis(30),
        false,
    ))));

    let _first = super::capture_store_prompt(&fixture, &mut worker, &sender, 3, 1, 1);
    assert!(worker.service_store().unwrap());
    let checkpoint = {
        let ids = store_ids.lock().unwrap();
        assert_eq!(ids.len(), 1, "publication was not submitted");
        ids[0]
    };
    assert!(worker.publish().unwrap());
    assert_eq!(
        worker.scheduler.active_request_count(),
        0,
        "first request must retire to make its checkpoint idle"
    );
    assert_eq!(
        super::pins(&worker, checkpoint),
        1,
        "delayed outbound publication must pin its checkpoint"
    );

    let (reply_tx, reply_rx) = mpsc::sync_channel(1);
    let mut executor = super::TimingStubExecutor::new(&fixture.config);
    let started = Instant::now();
    worker
        .handle_admin_command(
            &mut executor,
            super::super::AdminCommand::CacheReset(reply_tx),
        )
        .unwrap();
    let report = drive_cache_reset(&mut worker, &reply_rx).unwrap();
    let elapsed = started.elapsed();
    assert!(
        elapsed >= Duration::from_millis(20),
        "reset should wait for the delayed outbound completion (elapsed {elapsed:?})"
    );
    assert_eq!(
        report.remaining_checkpoints, 0,
        "reset left checkpoints resident after bounded drain"
    );
    assert!(
        worker.scheduler.prefix_cache_empty(),
        "prefix cache was not empty after draining the delayed outbound transfer"
    );
    let pins_after = worker
        .scheduler
        .cache()
        .checkpoint(checkpoint)
        .ok()
        .map_or(0, |checkpoint| checkpoint.pin_count());
    assert_eq!(pins_after, 0, "delayed outbound GPU pin survived reset drain");
}

#[test]
fn t022_cache_reset_reports_timeout_honestly_when_outbound_pin_never_drains() {
    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::channel();
    let mut worker = super::prompt_capture_worker(&fixture, receiver);
    worker.scheduler.set_device_pages(2);
    worker.cache_reset_drain_timeout = Duration::from_millis(25);
    let store_ids = Arc::new(Mutex::new(Vec::new()));
    worker.attach_store(Some(Box::new(DelayedOutboundStore::new(
        store_ids.clone(),
        Duration::ZERO,
        true,
    ))));

    let _first = super::capture_store_prompt(&fixture, &mut worker, &sender, 3, 1, 1);
    assert!(worker.service_store().unwrap());
    let checkpoint = store_ids.lock().unwrap()[0];
    assert!(worker.publish().unwrap());
    assert_eq!(super::pins(&worker, checkpoint), 1);

    let (reply_tx, reply_rx) = mpsc::sync_channel(1);
    let mut executor = super::TimingStubExecutor::new(&fixture.config);
    let started = Instant::now();
    worker
        .handle_admin_command(
            &mut executor,
            super::super::AdminCommand::CacheReset(reply_tx),
        )
        .unwrap();
    let error = drive_cache_reset(&mut worker, &reply_rx)
        .expect_err("a reset that cannot drain pinned outbound work must not report success");
    assert!(
        error.to_string().contains("could not drain host-cache outbound pins"),
        "unexpected timeout error: {error}"
    );
    assert!(
        started.elapsed() >= Duration::from_millis(20),
        "reset timeout did not wait for its configured drain bound"
    );
    assert_eq!(
        super::pins(&worker, checkpoint),
        1,
        "timed-out reset must leave pinned checkpoint and its owner intact"
    );
}

#[test]
fn t022_admission_briefly_defers_while_outbound_pin_holds_device_pages() {
    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::channel();
    let mut worker = super::prompt_capture_worker(&fixture, receiver);
    worker.scheduler.set_device_pages(2);
    worker.outbound_pin_admission_wait = Duration::from_millis(500);
    let store_ids = Arc::new(Mutex::new(Vec::new()));
    worker.attach_store(Some(Box::new(DelayedOutboundStore::new(
        store_ids.clone(),
        Duration::from_millis(80),
        false,
    ))));

    let _first = super::capture_store_prompt(&fixture, &mut worker, &sender, 3, 1, 1);
    assert!(worker.service_store().unwrap());
    let checkpoint = store_ids.lock().unwrap()[0];
    assert!(worker.publish().unwrap());
    assert_eq!(
        super::pins(&worker, checkpoint),
        1,
        "outbound publication must pin its checkpoint"
    );

    let (incoming, _generation) = fixture.incoming(vec![4; 64], 1);
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    let _ = worker.admit().unwrap();
    assert_eq!(
        worker.scheduler.active_request_count(),
        0,
        "VRAM-fitting admission must defer briefly while outbound pins hold device pages"
    );

    std::thread::sleep(Duration::from_millis(110));
    assert!(worker.service_store().unwrap());
    assert_eq!(super::pins(&worker, checkpoint), 0);

    // Evict the now-unpinned resident checkpoint so its device pages are free
    // for the deferred request (production admission can also demote it to host
    // VMM through an executor migration, which this stub does not implement).
    let (reply_tx, reply_rx) = mpsc::sync_channel(1);
    let mut executor = super::TimingStubExecutor::new(&fixture.config);
    worker
        .handle_admin_command(
            &mut executor,
            super::super::AdminCommand::CacheReset(reply_tx),
        )
        .unwrap();
    reply_rx.recv().unwrap().unwrap();

    let _ = worker.admit().unwrap();
    assert_eq!(
        worker.scheduler.active_request_count(),
        1,
        "deferred request must be admitted once the outbound pin drains"
    );
    let handle = worker
        .active
        .iter()
        .flatten()
        .next()
        .expect("second request admitted")
        .request;
    let live = worker.scheduler.request(handle).unwrap();
    let pages: Vec<_> = live
        .pages()
        .chain(live.campaign_reserved_pages().iter().copied())
        .collect();
    let spilled: Vec<_> = pages.iter().filter(|page| page.0 >= 2).collect();
    worker.scheduler.cancel(handle).unwrap();
    assert!(
        spilled.is_empty(),
        "deferred VRAM-fitting request spilled to host VMM pages {spilled:?}"
    );
}

#[test]
fn t022_sleep_drain_preserves_queued_publications() {
    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::channel();
    let mut worker = super::prompt_capture_worker(&fixture, receiver);
    let store_ids = Arc::new(Mutex::new(Vec::new()));
    worker.attach_store(Some(Box::new(DelayedOutboundStore::new(
        store_ids.clone(),
        Duration::from_millis(1),
        false,
    ))));
    let _first = super::capture_store_prompt(&fixture, &mut worker, &sender, 5, 1, 1);
    worker.draining_for_sleep = true;
    worker.service_store().unwrap();
    assert!(
        store_ids.lock().unwrap().is_empty(),
        "sleep drain must not submit queued publications"
    );
    worker.draining_for_sleep = false;
    worker.service_store().unwrap();
    assert_eq!(
        store_ids.lock().unwrap().len(),
        1,
        "sleep drain must not discard queued publications; they should submit after drain"
    );
}


#[test]
fn t022_cache_reset_does_not_block_concurrent_request_progress() {
    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::channel();
    let mut worker = super::prompt_capture_worker(&fixture, receiver);
    worker.cache_reset_drain_timeout = Duration::from_millis(500);
    let store_ids = Arc::new(Mutex::new(Vec::new()));
    worker.attach_store(Some(Box::new(DelayedOutboundStore::new(
        store_ids.clone(),
        Duration::from_millis(120),
        false,
    ))));

    let _first = super::capture_store_prompt(&fixture, &mut worker, &sender, 3, 1, 1);
    assert!(worker.service_store().unwrap());
    let checkpoint = store_ids.lock().unwrap()[0];
    assert!(worker.publish().unwrap());
    assert_eq!(super::pins(&worker, checkpoint), 1);

    let (reply_tx, reply_rx) = mpsc::sync_channel(1);
    let mut executor = super::TimingStubExecutor::new(&fixture.config);
    let started = Instant::now();
    worker
        .handle_admin_command(
            &mut executor,
            super::super::AdminCommand::CacheReset(reply_tx),
        )
        .unwrap();
    assert!(
        started.elapsed() < Duration::from_millis(50),
        "cache reset handler blocked the worker loop for {:?}",
        started.elapsed()
    );
    assert!(
        reply_rx.try_recv().is_err(),
        "reset must remain pending while the delayed outbound transfer is draining"
    );

    // While the reset drains, the worker loop can still admit and run another
    // request instead of stalling executor polling.
    let (incoming, _generation) = fixture.incoming(vec![5; 64], 1);
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    assert_eq!(
        worker.scheduler.active_request_count(),
        1,
        "concurrent request must be admitted while cache reset drains"
    );
    let handle = worker.active.iter().flatten().next().unwrap().request;
    worker.scheduler.cancel(handle).unwrap();

    let report = drive_cache_reset(&mut worker, &reply_rx).unwrap();
    assert_eq!(report.remaining_checkpoints, 0);
    assert!(worker.scheduler.prefix_cache_empty());
    let pins_after = worker
        .scheduler
        .cache()
        .checkpoint(checkpoint)
        .ok()
        .map_or(0, |cp| cp.pin_count());
    assert_eq!(pins_after, 0);
}

#[test]
fn t022_outbound_pin_admission_deadline_expires_instead_of_restarting_forever() {
    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::channel();
    let mut worker = super::prompt_capture_worker(&fixture, receiver);
    worker.scheduler.set_device_pages(2);
    worker.outbound_pin_admission_wait = Duration::from_millis(15);
    let store_ids = Arc::new(Mutex::new(Vec::new()));
    worker.attach_store(Some(Box::new(DelayedOutboundStore::new(
        store_ids.clone(),
        Duration::ZERO,
        true, // completion never arrives: the pin stays for the whole test
    ))));

    let _first = super::capture_store_prompt(&fixture, &mut worker, &sender, 3, 1, 1);
    assert!(worker.service_store().unwrap());
    let checkpoint = store_ids.lock().unwrap()[0];
    assert!(worker.publish().unwrap());
    assert_eq!(super::pins(&worker, checkpoint), 1);

    let (incoming, _generation) = fixture.incoming(vec![4; 64], 1);
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    let _ = worker.admit().unwrap();
    assert_eq!(
        worker.scheduler.active_request_count(),
        0,
        "first pass defers briefly while outbound pins hold device pages"
    );
    assert!(
        !worker.pending.is_empty(),
        "deferred request remains queued behind its admission deadline"
    );
    assert!(worker.pending[0].restore_wait.outbound_pin_retry_at.is_some());
    std::thread::sleep(Duration::from_millis(25));
    let _ = worker.admit().unwrap();
    assert_eq!(
        worker.scheduler.active_request_count(),
        1,
        "expired admission deadline must admit the request instead of granting a fresh wait"
    );
    let handle = worker.active.iter().flatten().next().unwrap().request;
    worker.scheduler.cancel(handle).unwrap();
}

#[test]
fn t022_outbound_pin_admission_recovers_after_outbound_completion() {
    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::channel();
    let mut worker = super::prompt_capture_worker(&fixture, receiver);
    worker.scheduler.set_device_pages(2);
    worker.outbound_pin_admission_wait = Duration::from_millis(500);
    let store_ids = Arc::new(Mutex::new(Vec::new()));
    worker.attach_store(Some(Box::new(DelayedOutboundStore::new(
        store_ids.clone(),
        Duration::from_millis(40),
        false,
    ))));

    let _first = super::capture_store_prompt(&fixture, &mut worker, &sender, 3, 1, 1);
    assert!(worker.service_store().unwrap());
    let checkpoint = store_ids.lock().unwrap()[0];
    assert!(worker.publish().unwrap());
    assert_eq!(super::pins(&worker, checkpoint), 1);

    let (incoming, _generation) = fixture.incoming(vec![4; 64], 1);
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    let _ = worker.admit().unwrap();
    assert_eq!(worker.scheduler.active_request_count(), 0);
    assert!(!worker.pending.is_empty());
    assert!(worker.pending[0].restore_wait.outbound_pin_retry_at.is_some());

    std::thread::sleep(Duration::from_millis(60));
    assert!(worker.service_store().unwrap());
    assert_eq!(super::pins(&worker, checkpoint), 0);
    let _ = worker.admit().unwrap();
    assert!(
        worker.pending.is_empty(),
        "completed outbound transfer must clear deferral and admit the waiting request"
    );
    assert_eq!(worker.scheduler.active_request_count(), 1);
    let handle = worker.active.iter().flatten().next().unwrap().request;
    worker.scheduler.cancel(handle).unwrap();
}

#[test]
fn t022_async_compression_outbound_in_flight_blocks_reset_until_stored() {
    struct AsyncCompressionStore {
        pending: Option<(crate::cache::CheckpointId, flare_selene::PrefixKey)>,
        compressing: bool,
        release: Arc<std::sync::atomic::AtomicBool>,
        stored: Arc<Mutex<Vec<crate::cache::CheckpointId>>>,
    }
    impl flare_selene::HostStore for AsyncCompressionStore {
        fn lookup(
            &mut self,
            _: &dyn flare_selene::History,
            _: u64,
            _: u64,
        ) -> Option<flare_selene::HostHit> {
            None
        }
        fn store(
            &mut self,
            checkpoint: &flare_selene::PublishedCheckpoint,
        ) -> flare_selene::Result<flare_selene::StoreOutcome> {
            self.stored.lock().unwrap().push(checkpoint.id);
            self.pending = Some((checkpoint.id, checkpoint.key));
            self.compressing = true;
            Ok(flare_selene::StoreOutcome::Queued)
        }
        fn fetch(
            &mut self,
            _: flare_selene::HostHit,
            _: flare_selene::InboundTicket,
        ) -> flare_selene::Result<()> {
            Err("unused".into())
        }
        fn poll(
            &mut self,
            events: &mut Vec<flare_selene::StoreEvent>,
        ) -> flare_selene::Result<()> {
            if self.release.load(std::sync::atomic::Ordering::SeqCst)
                && let Some((checkpoint, key)) = self.pending.take()
            {
                self.compressing = false;
                events.push(flare_selene::StoreEvent::Stored {
                    checkpoint,
                    key,
                    result: Ok(4096),
                });
            }
            Ok(())
        }
        fn stats(&self) -> flare_selene::StoreStats {
            flare_selene::StoreStats {
                // Async compression awaiting its Stored event counts as outbound.
                outbound_in_flight: usize::from(self.compressing),
                ..Default::default()
            }
        }
        fn close(&mut self) -> flare_selene::Result<()> {
            Ok(())
        }
    }

    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::channel();
    let mut worker = super::prompt_capture_worker(&fixture, receiver);
    worker.cache_reset_drain_timeout = Duration::from_millis(500);
    let stored = Arc::new(Mutex::new(Vec::new()));
    let release = Arc::new(std::sync::atomic::AtomicBool::new(false));
    worker.attach_store(Some(Box::new(AsyncCompressionStore {
        pending: None,
        compressing: false,
        release: release.clone(),
        stored: stored.clone(),
    })));

    let _first = super::capture_store_prompt(&fixture, &mut worker, &sender, 3, 1, 1);
    assert!(worker.service_store().unwrap());
    let checkpoint = {
        assert!(worker.publish().unwrap());
        let _ = worker.service_store().unwrap();
        stored.lock().unwrap()[0]
    };
    assert_eq!(super::pins(&worker, checkpoint), 1);

    let (reply_tx, reply_rx) = mpsc::sync_channel(1);
    let mut executor = super::TimingStubExecutor::new(&fixture.config);
    worker
        .handle_admin_command(
            &mut executor,
            super::super::AdminCommand::CacheReset(reply_tx),
        )
        .unwrap();
    assert!(reply_rx.try_recv().is_err());
    worker.service_store().unwrap();
    worker.advance_cache_reset().unwrap();
    assert!(
        reply_rx.try_recv().is_err(),
        "reset must wait while async compression is awaiting Stored"
    );
    assert_eq!(super::pins(&worker, checkpoint), 1);

    release.store(true, std::sync::atomic::Ordering::SeqCst);
    let report = drive_cache_reset(&mut worker, &reply_rx).unwrap();
    assert_eq!(report.remaining_checkpoints, 0);
    assert!(worker.scheduler.prefix_cache_empty());
    let pins_after = worker
        .scheduler
        .cache()
        .checkpoint(checkpoint)
        .ok()
        .map_or(0, |cp| cp.pin_count());
    assert_eq!(pins_after, 0);
}


fn t022_prompt_key(fixture: &Fixture, token: u32) -> crate::cache::PrefixKey {
    let mut history = crate::cache::PrefixHistory::new(fixture.config.identity);
    history.append(&[token; 64], &[]).unwrap();
    history.key_at(64).unwrap()
}

fn t022_export_request(key: crate::cache::PrefixKey, export: u64) -> flare_selene::StoreEvent {
    flare_selene::StoreEvent::ExportRequested {
        export: flare_selene::ExportId(export),
        key,
        begin_tokens: 0,
        want_row: true,
        reserved_bytes: 1 << 20,
    }
}

fn t022_export_ended(export: u64) -> flare_selene::StoreEvent {
    flare_selene::StoreEvent::ExportEnded {
        export: flare_selene::ExportId(export),
    }
}

fn t022_step_with_executor(
    worker: &mut Worker<'_>,
    executor: &mut super::TimingStubExecutor,
    kind: GraphKind,
    token: Option<u32>,
) -> u64 {
    let (step, _) = worker.plan().unwrap();
    let step = step.expect("planned step");
    assert_eq!(step.kind, kind);
    let fence = executor.next_fence().unwrap().0;
    assert!(worker.submit(executor, &step).unwrap());
    let frame = super::completion(worker, &step, fence, token);
    worker.complete(kind, frame).unwrap();
    fence
}

#[test]
fn t022_export_pin_blocks_reset_completeness_and_defers_admission_until_export_ends() {
    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::channel();
    let mut worker = super::prompt_capture_worker(&fixture, receiver);
    worker.scheduler.set_device_pages(2);
    worker.cache_reset_drain_timeout = Duration::from_millis(1000);
    worker.outbound_pin_admission_wait = Duration::from_millis(500);
    let store_ids = Arc::new(Mutex::new(Vec::new()));
    let injected = Arc::new(Mutex::new(VecDeque::new()));
    worker.attach_store(Some(Box::new(DelayedOutboundStore::new_with_injected(
        store_ids.clone(),
        Duration::from_millis(1),
        false,
        injected.clone(),
    ))));

    let _first = super::capture_store_prompt(&fixture, &mut worker, &sender, 3, 1, 1);
    assert!(worker.service_store().unwrap());
    let checkpoint = store_ids.lock().unwrap()[0];
    assert!(worker.publish().unwrap());
    assert_eq!(super::pins(&worker, checkpoint), 1);
    std::thread::sleep(Duration::from_millis(10));
    assert!(worker.service_store().unwrap());
    assert_eq!(
        super::pins(&worker, checkpoint),
        0,
        "outbound publication pin must drain before the export pin is established"
    );

    let key = t022_prompt_key(&fixture, 3);
    injected
        .lock()
        .unwrap()
        .push_back(t022_export_request(key, 7));
    assert!(worker.service_store().unwrap());
    assert_eq!(worker.exports.len(), 1);
    assert_eq!(super::pins(&worker, checkpoint), 1, "export pin holds checkpoint");
    assert_eq!(
        worker.store.as_ref().unwrap().stats().outbound_in_flight,
        0,
        "store outbound count alone is zero; the export pin is tracked separately"
    );

    // Reset must not report success while an independently tracked GPU export
    // still pins a checkpoint, even though the store reports no outbound work.
    let (reply_tx, reply_rx) = mpsc::sync_channel(1);
    let mut executor = super::TimingStubExecutor::new(&fixture.config);
    worker
        .handle_admin_command(
            &mut executor,
            super::super::AdminCommand::CacheReset(reply_tx),
        )
        .unwrap();
    assert!(
        reply_rx.try_recv().is_err(),
        "cache reset reported success while a GPU export pin survived"
    );
    assert!(worker.pending_cache_reset.is_some());

    // A VRAM-fitting request must defer rather than spill to host VMM pages
    // while that export pin holds device pages.
    let (incoming, _generation) = fixture.incoming(vec![4; 64], 1);
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    assert_eq!(
        worker.scheduler.active_request_count(),
        0,
        "export-pinned admission must defer instead of spilling immediately"
    );
    assert!(!worker.pending.is_empty());
    assert!(matches!(
        worker.pending[0].blocked,
        Some(AdmissionBlock::OutboundPins)
    ));
    assert!(worker.pending[0].restore_wait.outbound_pin_retry_at.is_some());

    for _ in 0..4 {
        let _ = worker.service_store().unwrap();
        worker.advance_cache_reset().unwrap();
        assert!(
            reply_rx.try_recv().is_err(),
            "reset completed before the export pin ended"
        );
    }

    injected.lock().unwrap().push_back(t022_export_ended(7));
    assert!(worker.service_store().unwrap());
    assert!(worker.exports.is_empty());
    assert_eq!(super::pins(&worker, checkpoint), 0);

    let report = drive_cache_reset(&mut worker, &reply_rx).unwrap();
    assert_eq!(report.remaining_checkpoints, 0);
    assert!(worker.scheduler.prefix_cache_empty());

    let _ = worker.admit().unwrap();
    assert_eq!(worker.scheduler.active_request_count(), 1);
    let handle = worker.active.iter().flatten().next().unwrap().request;
    let live = worker.scheduler.request(handle).unwrap();
    let pages: Vec<_> = live
        .pages()
        .chain(live.campaign_reserved_pages().iter().copied())
        .collect();
    let spilled: Vec<_> = pages.iter().filter(|page| page.0 >= 2).collect();
    worker.scheduler.cancel(handle).unwrap();
    assert!(
        spilled.is_empty(),
        "deferred VRAM-fitting request spilled to host VMM pages {spilled:?}"
    );
}

#[test]
fn t022_cache_reset_pending_under_export_pin_allows_continuous_decode_progress() {
    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::channel();
    let mut worker = super::prompt_capture_worker(&fixture, receiver);
    worker.scheduler.set_device_pages(2);
    worker.cache_reset_drain_timeout = Duration::from_millis(1000);
    worker.outbound_pin_admission_wait = Duration::from_millis(15);
    let store_ids = Arc::new(Mutex::new(Vec::new()));
    let injected = Arc::new(Mutex::new(VecDeque::new()));
    worker.attach_store(Some(Box::new(DelayedOutboundStore::new_with_injected(
        store_ids.clone(),
        Duration::from_millis(1),
        false,
        injected.clone(),
    ))));

    let _first = super::capture_store_prompt(&fixture, &mut worker, &sender, 3, 1, 1);
    assert!(worker.service_store().unwrap());
    let checkpoint = store_ids.lock().unwrap()[0];
    assert!(worker.publish().unwrap());
    std::thread::sleep(Duration::from_millis(10));
    assert!(worker.service_store().unwrap());
    assert_eq!(super::pins(&worker, checkpoint), 0);

    let key = t022_prompt_key(&fixture, 3);
    injected
        .lock()
        .unwrap()
        .push_back(t022_export_request(key, 11));
    assert!(worker.service_store().unwrap());
    assert_eq!(super::pins(&worker, checkpoint), 1);

    let (reply_tx, reply_rx) = mpsc::sync_channel(1);
    let mut executor = super::TimingStubExecutor::new(&fixture.config);
    executor.next_fence = 4;
    worker
        .handle_admin_command(
            &mut executor,
            super::super::AdminCommand::CacheReset(reply_tx),
        )
        .unwrap();
    assert!(
        reply_rx.try_recv().is_err(),
        "reset must await the export pin rather than completing immediately"
    );

    // The concurrent request first defers on the export pin, then admits when
    // its bounded wait expires while the export and reset remain pending.
    let (incoming, _generation) = fixture.incoming(vec![5; 64], 8);
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    assert_eq!(worker.scheduler.active_request_count(), 0);
    std::thread::sleep(Duration::from_millis(25));
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    assert_eq!(
        worker.scheduler.active_request_count(),
        1,
        "expired admission deferral must admit alongside the pinned export"
    );
    assert!(worker.pending_cache_reset.is_some());
    assert!(reply_rx.try_recv().is_err());
    let handle = worker.active.iter().flatten().next().unwrap().request;

    // Continuous executor-driven decode progress while the reset drains behind
    // the export pin: every step is submitted and completed through the worker.
    let fences = [
        t022_step_with_executor(&mut worker, &mut executor, GraphKind::Init, None),
        t022_step_with_executor(&mut worker, &mut executor, GraphKind::Prefill, Some(1)),
        t022_step_with_executor(&mut worker, &mut executor, GraphKind::Snapshot, None),
    ];
    let mut last_fence = *fences.last().unwrap();
    for token in 2..=5u32 {
        let fence = t022_step_with_executor(
            &mut worker,
            &mut executor,
            GraphKind::Decode,
            Some(token),
        );
        assert!(fence > last_fence);
        last_fence = fence;
        assert_eq!(
            worker.scheduler.request(handle).unwrap().generated_tokens,
            token,
            "decode token progress must continue during pending reset"
        );
        let _ = worker.service_store().unwrap();
        worker.advance_cache_reset().unwrap();
        assert!(reply_rx.try_recv().is_err());
        assert_eq!(super::pins(&worker, checkpoint), 1);
    }
    assert_eq!(executor.next_fence.wrapping_sub(1), last_fence);
    worker.scheduler.cancel(handle).unwrap();

    injected.lock().unwrap().push_back(t022_export_ended(11));
    assert!(worker.service_store().unwrap());
    assert!(worker.exports.is_empty());
    assert_eq!(super::pins(&worker, checkpoint), 0);
    let report = drive_cache_reset(&mut worker, &reply_rx).unwrap();
    assert_eq!(report.remaining_checkpoints, 0);
    assert!(worker.scheduler.prefix_cache_empty());
}