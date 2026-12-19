/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;

#[test]
fn t027a_pool_restore_local_fallback_counts_inbound_once() {
    use crate::{memory::MemoryStore, slab::SlabPool, testing::SimulatedGpu};

    let rig = rig();
    let (copier, _) = SimulatedGpu::shared_mapped(&[geometry(PT, &[("k", 4096)], 4096)]).unwrap();
    let slots = SlabPool::new(4096, 8, 0).unwrap();
    let memory = MemoryStore::new(identity().model, slots, copier).unwrap();
    let mut store = PooledStore::new(memory, rig.store.pool.clone(), identity(), &layout());
    let mut checkpoint = rig.publication(PT);
    checkpoint.bucket = rig.history.bucket_at(PT).unwrap();
    assert_eq!(store.store(&checkpoint).unwrap(), StoreOutcome::Queued);
    let mut events = Vec::new();
    store.poll(&mut events).unwrap();

    // Prefer a neighbouring GPU over the local DRAM copy of the same endpoint.
    let mut candidate = rig.candidate(Level::NeighbourGpu, 1, 0, 0, &[PT], 0);
    candidate.tier = Tier::Gpu;
    let refused = (candidate.source.clone(), candidate.tier);
    rig.answer(vec![candidate]);
    let lookup = store.begin_lookup(&rig.history, 0);
    let hit = store
        .lookup_for(lookup.as_ref(), &rig.history, 0, u64::MAX)
        .unwrap();
    assert!(hit.pooled);
    let ticket = rig.ticket(&hit);
    store.fetch(hit, ticket).unwrap();
    let counts = |s: &dyn HostStore| (s.stats().inbound_in_flight, s.inbound_in_flight());
    let pooled = counts(&store);

    rig.pool.lock().unwrap().events.push(PoolEvent::Fetched {
        id: 1,
        result: Err(failure(refused, true)),
        excluded_wait: Duration::ZERO,
    });
    store.poll(&mut events).unwrap();
    assert!(fetched(&events).is_empty());
    let local = counts(&store);
    store.poll(&mut events).unwrap();
    assert_eq!(fetched(&events), [(checkpoint.key, true)]);
    assert_eq!(
        [pooled, local, counts(&store)],
        [(1, 1), (1, 1), (0, 0)],
        "inbound counts must stay equal and count one local fallback once"
    );
    store.close().unwrap();
}
