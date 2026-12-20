/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;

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
