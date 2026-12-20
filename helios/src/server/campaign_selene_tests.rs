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

struct DelayedOutboundStore {
    store_ids: Arc<Mutex<Vec<crate::cache::CheckpointId>>>,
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
        Self {
            store_ids,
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
    let elapsed = started.elapsed();
    let report = reply_rx.recv().unwrap().unwrap();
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
    let error = reply_rx
        .recv()
        .unwrap()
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
