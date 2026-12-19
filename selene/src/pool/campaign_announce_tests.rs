/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;

fn chain_entry(n: u64, parent: Option<u64>, tier: Tier) -> IndexEntry {
    let mut item = entry(n, tier, 1);
    item.parent = parent.map(key);
    item
}

fn sorted_slots(snapshot: &Snapshot) -> Vec<(PrefixKey, Tier)> {
    let mut slots: Vec<_> = snapshot.entries.iter().map(|e| (e.key, e.tier)).collect();
    slots.sort_by_key(|&(key, tier)| (tier, key));
    slots
}

#[test]
fn t027b_announcer_shrink_bounds_existing_hints_and_keeps_closer_ancestors() {
    let a = announcer();
    a.saved(chain_entry(1, None, Tier::Gpu));
    a.saved(chain_entry(1, None, Tier::Dram));
    a.saved(chain_entry(2, Some(1), Tier::Dram));
    a.saved(chain_entry(3, Some(2), Tier::Dram));
    a.saved(chain_entry(1, None, Tier::Nvme));
    assert_eq!(a.begin_session().entries.len(), 5);
    a.end_session();

    a.set_max_entries(3);
    let snapshot = a.begin_session();
    let expected_three = vec![
        (key(1), Tier::Gpu),
        (key(1), Tier::Dram),
        (key(2), Tier::Dram),
    ];
    assert_eq!(
        sorted_slots(&snapshot),
        expected_three,
        "shrinking max_entries must drop Nvme first and deepest Dram descendants while keeping ancestors"
    );
    assert_eq!(sorted_slots(&a.snapshot()), expected_three);
    a.end_session();

    a.set_max_entries(2);
    assert_eq!(
        sorted_slots(&a.begin_session()),
        vec![(key(1), Tier::Gpu), (key(1), Tier::Dram)]
    );
    a.end_session();

    a.set_max_entries(1);
    let snapshot = a.begin_session();
    assert_eq!(sorted_slots(&snapshot), vec![(key(1), Tier::Gpu)]);
    assert_eq!(sorted_slots(&a.snapshot()), vec![(key(1), Tier::Gpu)]);
    assert_eq!(a.len(), 1);
    a.end_session();

    // Mid-session shrinkage trims the live index and requests a snapshot resync.
    let b = announcer();
    b.begin_session();
    b.saved(chain_entry(1, None, Tier::Dram));
    b.saved(chain_entry(2, Some(1), Tier::Dram));
    b.saved(chain_entry(1, None, Tier::Nvme));
    assert!(!b.overflowed());
    b.set_max_entries(3);
    assert!(!b.overflowed());
    b.set_max_entries(1);
    assert!(b.overflowed());
    assert!(b.take_batch(10).is_none());
    let snapshot = b.snapshot();
    assert!(!b.overflowed());
    assert_eq!(sorted_slots(&snapshot), vec![(key(1), Tier::Dram)]);
}
