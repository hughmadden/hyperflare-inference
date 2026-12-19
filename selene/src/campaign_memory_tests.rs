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
    let mut core = Core::new(IDENTITY, host_pool(4), Layout::new(&geom).unwrap(), false);
    core.set_spill(true);
    for i in 0..2u32 {
        let h = history(PT, 100 + i);
        let cp = published(&h, PT, None, i, 1 + i);
        assert!(core.store(&cp).unwrap());
        finish(&mut core);
    }
    announce_all(&mut core);
    assert_eq!(core.reclaimable_clean_slots(), 0);

    // Needs 3 warm slots (2 pages + row) while all 4 local warm slots are
    // announced and held for pool retirement whose downstream never drains.
    let incoming_h = history(2 * PT, 999);
    let incoming = published(&incoming_h, 2 * PT, None, 200, 200);
    assert!(
        core.store(&incoming).unwrap(),
        "saturated warm-L1 retirement pinned all local DRAM and returned Retry(Slabs); cold local leaves must still evict to make progress"
    );
}
