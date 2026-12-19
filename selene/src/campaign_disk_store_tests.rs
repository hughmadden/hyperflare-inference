/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;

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
