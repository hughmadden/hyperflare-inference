/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;

fn seed_empty_inputs(dir: &Path, count: usize) {
    let empty = PreparedInputRecord {
        metadata: Arc::from([]),
        payload: None,
    };
    for index in 0..count {
        let mut key = [0u8; 32];
        key[..8].copy_from_slice(&(index as u64).to_le_bytes());
        fs::write(dir.join(file_name(&key)), header(key, &empty)).unwrap();
    }
}

#[test]
fn t026_oversized_input_preserves_disk_records_even_at_the_index_limit() {
    let dir = Directory::new();
    seed_empty_inputs(&dir.0, MAX_DISK_RECORDS - 1);
    let limit = 1 << 20;
    let budget = DiskBudget::new(limit, 0);
    let store = InputStore::start(0, Some(dir.0.clone()), budget.clone()).unwrap();
    let oversized = Arc::new(PreparedInputRecord {
        metadata: Arc::from([]),
        payload: Some(Arc::new(vec![7; limit as usize])),
    });
    let check_skip = |count| {
        let skipped = store.stats().skipped;
        let available = budget.checkpoint_limit();
        store.insert([2; 32], oversized.clone());
        wait(&store, |s| s.queued == 0 && s.skipped > skipped);
        std::thread::sleep(Duration::from_millis(5));
        assert!(store.get_blocking([2; 32], true).is_none());
        assert_eq!(store.stats().disk_records, count);
        assert_eq!(budget.checkpoint_limit(), available);
    };
    check_skip(MAX_DISK_RECORDS - 1);
    let sample = record(true);
    store.insert([1; 32], sample.clone());
    wait(&store, |s| s.stored == 1 && s.queued == 0);
    let saved = store.get_blocking([1; 32], true).unwrap();
    assert_eq!(saved.payload, sample.payload);
    check_skip(MAX_DISK_RECORDS);
    assert!(
        store.get_blocking([1; 32], true).is_some(),
        "oversized input must not evict a valid cached record at the cap"
    );
}
