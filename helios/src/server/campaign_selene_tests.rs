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
    let checkpoint = super::unpinned_checkpoint(&mut worker, 7, 64);
    assert!(
        worker.scheduler.publication(checkpoint).is_some(),
        "test requires a pending publication"
    );
    let store_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    worker.attach_store(Some(Box::new(EventSpewingStore {
        started: Instant::now(),
        store_calls: store_calls.clone(),
    })));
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
