/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;
use flare_selene::testing::{Ids, TestHistory, checkpoint};

#[derive(Default)]
struct Queue {
    keys: Vec<PrefixKey>,
    writes: Vec<PublishedCheckpoint>,
    reads: Vec<InboundTicket>,
    completed: Vec<StoreEvent>,
    present: bool,
    busy: bool,
    disk: bool,
    snapshot: StoreStats,
}

type State = Rc<RefCell<Queue>>;
struct Fake(State);

impl HostStore for Fake {
    fn lookup(&mut self, history: &dyn History, resident: u64, before: u64) -> Option<HostHit> {
        let queue = self.0.borrow();
        let key = *queue
            .keys
            .iter()
            .filter(|key| {
                key.consumed_tokens < before
                    && key.consumed_tokens > resident
                    && history.key_at(key.consumed_tokens).as_ref() == Some(*key)
            })
            .max_by_key(|key| key.consumed_tokens)?;
        let consumed_tokens = key.consumed_tokens;
        let pages = (consumed_tokens / 64 - resident / 64) as usize;
        Some(HostHit {
            key,
            consumed_tokens,
            resident_tokens: resident,
            pages,
            bytes: 10,
            pooled: false,
            tier: if queue.disk { Tier::Nvme } else { Tier::Dram },
            estimated_seconds: if queue.disk { 2.0 } else { 0.5 },
            chain: flare_selene::index::Match {
                key,
                consumed_tokens,
                resident_tokens: resident,
                nodes: vec![key],
                skip_pages: 0,
                pages,
            },
        })
    }
    fn store(&mut self, checkpoint: &PublishedCheckpoint) -> Result<StoreOutcome> {
        let mut queue = self.0.borrow_mut();
        if queue.present {
            return Ok(StoreOutcome::Present);
        }
        if queue.busy {
            return Ok(StoreOutcome::Retry(StoreReason::Queue));
        }
        queue.writes.push(checkpoint.clone());
        Ok(StoreOutcome::Queued)
    }
    fn fetch(&mut self, _: HostHit, ticket: InboundTicket) -> Result<()> {
        self.0.borrow_mut().reads.push(ticket);
        Ok(())
    }
    fn poll(&mut self, events: &mut Vec<StoreEvent>) -> Result<()> {
        events.append(&mut self.0.borrow_mut().completed);
        Ok(())
    }
    fn stats(&self) -> StoreStats {
        self.0.borrow().snapshot
    }
    fn close(&mut self) -> Result<()> {
        Ok(())
    }
}

fn setup() -> (Pair, State, State, TestHistory, PublishedCheckpoint) {
    let mut history = TestHistory::new([4; 32]);
    history.append(&[9; 256], &[]).unwrap();
    let point = checkpoint(
        &mut Ids::new(),
        &history,
        131,
        Some(64),
        vec![PageId(3), PageId(4)],
        1,
        StateSlotId(2),
    );
    let local = State::default();
    let peer = State::default();
    let mut service = Service {
        store: Box::new(Fake(peer.clone())),
        pages: 8,
        slots: 8,
    };
    let rpc = Box::new(move |req: Request| {
        let bytes = serde_json::to_vec(&req).unwrap();
        let reply = service
            .handle(&bytes)
            .map_err(|e| Error::new(e.to_string()))?;
        Ok(serde_json::from_slice(&reply).unwrap())
    });
    (
        Pair::new(Box::new(Fake(local.clone())), rpc, PeerStoreSample::default()),
        local,
        peer,
        history,
        point,
    )
}

fn poll(pair: &mut Pair) -> Vec<StoreEvent> {
    let mut events = vec![];
    pair.next_poll = Instant::now();
    pair.poll(&mut events).unwrap();
    events
}

fn stored(c: &PublishedCheckpoint) -> StoreEvent {
    StoreEvent::Stored {
        checkpoint: c.id,
        key: c.key,
        result: Ok(39),
    }
}

#[test]
fn either_writer_can_be_slow_and_both_must_acknowledge_the_pin() {
    for swap in [false, true] {
        let (mut pair, local, peer, _, c) = setup();
        assert_eq!(pair.store(&c).unwrap(), StoreOutcome::Queued);
        assert_eq!(local.borrow().writes, peer.borrow().writes);
        assert_eq!(peer.borrow().writes, [c.clone()]);
        let (a, b) = if swap { (peer, local) } else { (local, peer) };
        a.borrow_mut().completed.push(stored(&c));
        assert!(poll(&mut pair).is_empty());
        b.borrow_mut().completed.push(stored(&c));
        assert!(matches!(
            poll(&mut pair).as_slice(),
            [StoreEvent::Stored { result: Ok(39), .. }]
        ));
        assert!(pair.jobs.is_empty());
    }
}

#[test]
fn present_and_deferred_halves_still_wait_for_the_other_writer() {
    let (mut pair, local, peer, _, c) = setup();
    local.borrow_mut().present = true;
    assert_eq!(pair.store(&c).unwrap(), StoreOutcome::Queued);
    assert!(poll(&mut pair).is_empty());
    peer.borrow_mut().completed.push(stored(&c));
    assert!(matches!(
        poll(&mut pair).as_slice(),
        [StoreEvent::Stored { .. }]
    ));
    local.borrow_mut().present = false;
    peer.borrow_mut().busy = true;
    assert_eq!(pair.store(&c).unwrap(), StoreOutcome::Queued);
    assert!(poll(&mut pair).is_empty());
    local.borrow_mut().completed.push(stored(&c));
    assert!(matches!(
        poll(&mut pair).as_slice(),
        [StoreEvent::Deferred { .. }]
    ));
}

#[test]
fn only_a_common_endpoint_and_the_slower_tier_can_win() {
    let (mut pair, local, peer, history, c) = setup();
    let shared = history.key_at(64).unwrap();
    local.borrow_mut().keys = vec![shared, c.key];
    assert!(pair.lookup(&history, 0, 256).is_none());
    peer.borrow_mut().keys.push(shared);
    peer.borrow_mut().disk = true;
    let hit = pair.lookup(&history, 0, 256).unwrap();
    assert_eq!(hit.key, shared);
    assert_eq!(hit.tier, Tier::Nvme);
    assert_eq!(hit.estimated_seconds, 2.0);
    assert!(pair.lookup(&history, 64, 256).is_none());
}

#[test]
fn restore_rechecks_the_digest_and_never_exposes_one_half() {
    for evict in [false, true] {
        let (mut pair, local, peer, history, c) = setup();
        local.borrow_mut().keys.push(c.key);
        peer.borrow_mut().keys.push(c.key);
        let hit = pair.lookup(&history, 64, 256).unwrap();
        let ticket = InboundTicket {
            key: c.key,
            pages: vec![PageId(6)],
            slot: StateSlotId(3),
        };
        if evict {
            peer.borrow_mut().keys.clear();
        }
        pair.fetch(hit, ticket.clone()).unwrap();
        assert_eq!(pair.inbound_in_flight(), 1);
        assert!(poll(&mut pair).is_empty());
        let done = || StoreEvent::Fetched {
            key: c.key,
            result: Ok(55),
        };
        if !evict {
            assert_eq!(peer.borrow().reads, [ticket]);
            peer.borrow_mut().completed.push(done());
            assert!(poll(&mut pair).is_empty());
        }
        local.borrow_mut().completed.push(done());
        let events = poll(&mut pair);
        assert!(
            matches!(events.as_slice(), [StoreEvent::Fetched { result, .. }] if result.is_err() == evict)
        );
        assert_eq!(pair.inbound_in_flight(), 0);
    }
}

#[test]
fn failed_rpc_or_invalid_destination_stops_poll_before_unpinning() {
    for invalid in [0, 1, 2, 3] {
        let (mut pair, local, _, _, mut c) = setup();
        match invalid {
            0 => c.slot = StateSlotId(0),
            1 => c.chain_pages[0] = PageId(8),
            2 => c.chain_pages[0] = PageId(4),
            _ => pair.rpc = Box::new(|_| Err(Error::new("channel lost"))),
        }
        assert_eq!(pair.store(&c).unwrap(), StoreOutcome::Queued);
        local.borrow_mut().completed.push(stored(&c));
        let mut events = vec![];
        assert!(pair.poll(&mut events).is_err());
        assert!(events.is_empty());
        assert_eq!(pair.jobs.len(), 1);
    }
}


#[test]
fn upstream_prefix_metrics_survive_empty_polls_without_changing_local_counts() {
    let (mut pair, local, remote, _, _) = setup();
    local.borrow_mut().snapshot.bytes_in = 11;
    let upstream = StoreStats {
        stored: 9,
        store_failed: 1,
        fetched: 4,
        fetch_failed: 2,
        restores_by_tier: [0, 3, 1],
        memory_records: 6,
        disk_records: 3,
        bytes_out: 1200,
        bytes_in: 400,
        memory_bytes: 800,
        disk_bytes: 400,
        ..Default::default()
    };
    remote.borrow_mut().snapshot = upstream;
    assert!(pair.peer_stats.lock().unwrap().is_none());
    assert!(poll(&mut pair).is_empty());
    assert_eq!(*pair.peer_stats.lock().unwrap(), Some(upstream.into()));
    assert_eq!(pair.stats().bytes_in, 11);
    remote.borrow_mut().snapshot.disk_bytes = 777;
    assert!(poll(&mut pair).is_empty());
    assert_eq!(pair.peer_stats.lock().unwrap().unwrap().disk_bytes, 777);
}
