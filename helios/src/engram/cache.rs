/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Fixed-capacity two-choice row storage with a shared reserve of unused ways.

use crate::Result;

const WAYS: usize = 4;
const PINNED: u64 = 1 << 63;
const BORROWED: u64 = 1 << 62;
const CLOCK_MASK: u64 = !(PINNED | BORROWED);

#[derive(Clone, Copy)]
struct Entry {
    id: i64,
    accessed: u64,
}

pub(super) struct RowCache {
    entries: Vec<Entry>,
    payload: Vec<u8>,
    row_bytes: usize,
    clock: u64,
    frequency: Frequency,
    overflow: Vec<Overflow>,
    next_free: usize,
    overflow_entries: usize,
}

// One head per hash bucket and one link per physical way. Only rows outside both
// candidate sets need links. A slot never becomes empty again, even on eviction.
const END: u32 = u32::MAX;
#[derive(Clone, Copy)]
struct Overflow {
    head: u32,
    next: [u32; WAYS],
}

/// Bounded approximate usage counts, including requests that miss the row cache.
struct Frequency {
    counters: Vec<u8>,
    samples: usize,
}

#[inline]
fn row_hash(id: i64) -> u64 {
    twox_hash::XxHash3_64::oneshot(&id.to_le_bytes())
}

impl Frequency {
    #[inline]
    fn indices_from_hash(&self, hash: u64) -> [usize; 4] {
        let width = self.counters.len() / 4;
        std::array::from_fn(|i| {
            i * width + (hash.rotate_right(i as u32 * 16) as usize & (width - 1))
        })
    }

    #[inline]
    fn estimate_hash(&self, hash: u64) -> u8 {
        self.indices_from_hash(hash)
            .map(|i| self.counters[i])
            .into_iter()
            .min()
            .unwrap()
    }

    #[inline]
    fn estimate(&self, id: i64) -> u8 {
        self.estimate_hash(row_hash(id))
    }

    #[inline]
    fn observe_hash(&mut self, hash: u64) {
        self.samples += 1;
        if self.samples >= self.counters.len() * 10 {
            for value in &mut self.counters {
                *value /= 2;
            }
            self.samples = 0;
        }
        for index in self.indices_from_hash(hash) {
            self.counters[index] = self.counters[index].saturating_add(1);
        }
    }

    #[cfg(test)]
    fn observe(&mut self, id: i64) {
        self.observe_hash(row_hash(id));
    }
}

pub(super) struct Insertion {
    pub added: bool,
    pub evicted: bool,
}

impl RowCache {
    pub fn new(budget: usize, rows: usize, row_bytes: usize) -> Result<Self> {
        let history_bytes = (budget / 64).clamp(16, 1 << 20).next_power_of_two();
        let payload_budget = budget
            .checked_sub(history_bytes)
            .ok_or("embedding row cache budget cannot hold usage counters")?;
        let set_bytes = row_bytes
            .checked_add(size_of::<Entry>())
            .and_then(|n| n.checked_mul(WAYS))
            .ok_or("embedding row cache size overflow")?;
        // With one or two sets every row already probes the whole cache.
        let limit = rows.div_ceil(WAYS).min(END as usize / WAYS);
        let with_overflow = payload_budget / set_bytes.saturating_add(size_of::<Overflow>());
        let sets = if with_overflow > 2 {
            with_overflow
        } else {
            (payload_budget / set_bytes).min(2)
        }
        .min(limit);
        if sets == 0 {
            return Err("embedding row cache budget cannot hold one four-row set".into());
        }
        let capacity = sets * WAYS;
        let mut overflow = Vec::new();
        if sets > 2 {
            overflow
                .try_reserve_exact(sets)
                .map_err(|e| format!("embedding row cache overflow index: {e}"))?;
            overflow.resize(
                sets,
                Overflow {
                    head: END,
                    next: [END; WAYS],
                },
            );
        }
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(capacity)
            .map_err(|e| format!("embedding row cache index: {e}"))?;
        entries.resize(
            capacity,
            Entry {
                id: -1,
                accessed: 0,
            },
        );
        let mut payload = Vec::new();
        payload
            .try_reserve_exact(capacity * row_bytes)
            .map_err(|e| format!("embedding row cache payload: {e}"))?;
        payload.resize(capacity * row_bytes, 0);
        // Commit every host page before the integrated GPU's KV budget reads
        // MemAvailable. A lazily zeroed allocation would leave that budget too large.
        for page in payload.chunks_mut(4096) {
            unsafe { page.as_mut_ptr().write_volatile(0) };
        }
        let mut counters = Vec::new();
        counters
            .try_reserve_exact(history_bytes)
            .map_err(|e| format!("embedding row cache usage counters: {e}"))?;
        counters.resize(history_bytes, 0);
        for page in counters.chunks_mut(4096) {
            unsafe { page.as_mut_ptr().write_volatile(0) };
        }
        Ok(Self {
            entries,
            payload,
            row_bytes,
            overflow,
            next_free: 0,
            overflow_entries: 0,
            clock: 0,
            frequency: Frequency {
                counters,
                samples: 0,
            },
        })
    }

    pub fn capacity(&self) -> usize {
        self.entries.len()
    }

    pub fn bytes(&self) -> usize {
        self.entries.capacity() * size_of::<Entry>()
            + self.payload.capacity()
            + self.frequency.counters.capacity()
            + self.overflow.capacity() * size_of::<Overflow>()
    }

    /// Primary and optional distinct secondary four-way candidate sets for `id`.
    /// When the cache holds only one set, `secondary` is `None`.
    #[inline]
    fn candidate_sets_from_hash(
        &self,
        hash: u64,
    ) -> (std::ops::Range<usize>, Option<std::ops::Range<usize>>) {
        let sets = self.entries.len() / WAYS;
        let primary_set = hash as usize % sets;
        let primary_start = primary_set * WAYS;
        let secondary = (sets > 1).then(|| {
            let step = ((hash >> 32) as usize % (sets - 1)) + 1;
            let secondary_start = ((primary_set + step) % sets) * WAYS;
            secondary_start..secondary_start + WAYS
        });
        (primary_start..primary_start + WAYS, secondary)
    }

    #[cfg(test)]
    fn candidate_sets(&self, id: i64) -> (std::ops::Range<usize>, Option<std::ops::Range<usize>>) {
        self.candidate_sets_from_hash(row_hash(id))
    }

    #[inline]
    fn find_slot_with_hash(&self, id: i64, hash: u64) -> Option<usize> {
        let (primary, secondary) = self.candidate_sets_from_hash(hash);
        if let Some(slot) = primary.clone().find(|&slot| self.entries[slot].id == id) {
            return Some(slot);
        }
        secondary
            .and_then(|mut set| set.find(|&slot| self.entries[slot].id == id))
            .or_else(|| self.find_overflow(id, hash))
    }

    fn bucket(&self, hash: u64) -> usize {
        hash.rotate_left(23) as usize % self.overflow.len()
    }

    fn find_overflow(&self, id: i64, hash: u64) -> Option<usize> {
        if self.overflow_entries == 0 {
            return None;
        }
        let mut slot = self.overflow[self.bucket(hash)].head as usize;
        while slot != END as usize {
            if self.entries[slot].id == id {
                return Some(slot);
            }
            slot = self.overflow[slot / WAYS].next[slot % WAYS] as usize;
        }
        None
    }

    fn install(&mut self, slot: usize, id: i64, accessed: u64, borrowed: bool) {
        let old_entry = self.entries[slot];
        let old = old_entry.id;
        if old >= 0 && old != id && (old_entry.accessed & BORROWED) != 0 {
            // Replacing a borrowed way must also remove its overflow link.
            let bucket = self.bucket(row_hash(old));
            let mut link = self.overflow[bucket].head;
            let mut last: Option<usize> = None;
            while link != END {
                let i = link as usize;
                let next = self.overflow[i / WAYS].next[i % WAYS];
                if i == slot {
                    if let Some(prev) = last {
                        self.overflow[prev / WAYS].next[prev % WAYS] = next;
                    } else {
                        self.overflow[bucket].head = next;
                    }
                    self.overflow[i / WAYS].next[i % WAYS] = END;
                    self.overflow_entries -= 1;
                    break;
                }
                last = Some(i);
                link = next;
            }
        }
        let borrowed_flag = if borrowed { BORROWED } else { 0 };
        self.entries[slot] = Entry {
            id,
            accessed: accessed | borrowed_flag,
        };
    }

    fn tick(&mut self) -> u64 {
        self.clock = self.clock.saturating_add(1) & CLOCK_MASK;
        self.clock
    }

    fn is_pinned(&self, entry: Entry) -> bool {
        entry.id >= 0
            && (entry.accessed & PINNED) != 0
            && self.clock.saturating_sub(entry.accessed & CLOCK_MASK) < self.entries.len() as u64
    }

    pub fn get(&mut self, id: i64) -> Option<&[u8]> {
        let hash = row_hash(id);
        self.frequency.observe_hash(hash);
        let slot = self.find_slot_with_hash(id, hash)?;
        let now = self.tick();
        let borrowed = self.entries[slot].accessed & BORROWED;
        // Consuming a row clears any advisory pin so normal frequency/recency rules manage it,
        // while preserving BORROWED if the row resides in an overflow-linked borrowed way.
        self.entries[slot].accessed = now | borrowed;
        Some(&self.payload[slot * self.row_bytes..(slot + 1) * self.row_bytes])
    }

    /// Protect an already-resident row against eviction until consumed or one cache turnover passes.
    pub fn pin_if_present(&mut self, id: i64) -> bool {
        let hash = row_hash(id);
        let Some(slot) = self.find_slot_with_hash(id, hash) else {
            return false;
        };
        let now = self.tick();
        let borrowed = self.entries[slot].accessed & BORROWED;
        self.entries[slot].accessed = now | PINNED | borrowed;
        true
    }

    pub fn insert(&mut self, id: i64, weights: &[u8], scales: &[u8]) -> Insertion {
        debug_assert!(id >= 0);
        debug_assert_eq!(weights.len() + scales.len(), self.row_bytes);
        let hash = row_hash(id);
        let now = self.tick();
        let Some((slot, borrowed)) = self.admit(id, hash, now) else {
            return Insertion {
                added: false,
                evicted: false,
            };
        };
        let previous = self.entries[slot].id;
        self.install(slot, id, now, borrowed);
        self.fill(slot, weights, scales);
        Insertion {
            added: previous == -1,
            evicted: previous >= 0 && previous != id,
        }
    }

    /// Admit an advisory-prefetched row without requiring prior frequency, pinning it until
    /// consumed or aged out. Only a full cache can decline admission due to pinned ways.
    pub fn insert_advisory(&mut self, id: i64, weights: &[u8], scales: &[u8]) -> Insertion {
        debug_assert!(id >= 0);
        debug_assert_eq!(weights.len() + scales.len(), self.row_bytes);
        let hash = row_hash(id);
        let (slot, borrowed) = self.victim(id, hash);
        let previous = self.entries[slot];
        if previous.id >= 0 && previous.id != id && self.is_pinned(previous) {
            return Insertion {
                added: false,
                evicted: false,
            };
        }
        let now = self.tick();
        self.install(slot, id, now | PINNED, borrowed);
        self.fill(slot, weights, scales);
        Insertion {
            added: previous.id == -1,
            evicted: previous.id >= 0 && previous.id != id,
        }
    }

    fn victim(&mut self, id: i64, hash: u64) -> (usize, bool) {
        let (primary, secondary) = self.candidate_sets_from_hash(hash);
        // 1. Update in place if already resident in either candidate set.
        if let Some(slot) = primary.clone().find(|&slot| self.entries[slot].id == id) {
            return (slot, false);
        }
        if let Some(ref sec) = secondary
            && let Some(slot) = sec.clone().find(|&slot| self.entries[slot].id == id)
        {
            return (slot, false);
        }
        // 2. Power-of-two-choices placement: pick an empty way in the less-occupied
        //    candidate set (breaking ties toward primary to maximize first-probe hits).
        let mut free_primary = None;
        let mut occ_primary = 0usize;
        for slot in primary.clone() {
            if self.entries[slot].id < 0 {
                free_primary.get_or_insert(slot);
            } else {
                occ_primary += 1;
            }
        }
        let mut free_secondary = None;
        let mut occ_secondary = usize::MAX;
        if let Some(ref sec) = secondary {
            occ_secondary = 0;
            for slot in sec.clone() {
                if self.entries[slot].id < 0 {
                    free_secondary.get_or_insert(slot);
                } else {
                    occ_secondary += 1;
                }
            }
        }
        match (free_primary, free_secondary) {
            (Some(s1), Some(s2)) => {
                return (if occ_secondary < occ_primary { s2 } else { s1 }, false);
            }
            (Some(s1), None) => return (s1, false),
            (None, Some(s2)) => return (s2, false),
            (None, None) => {}
        }
        // A borrowed way is only needed once both home sets fill. Neither can
        // subsequently become empty. Scan each physical slot at most once.
        if !self.overflow.is_empty() {
            if let Some(slot) = self.find_overflow(id, hash) {
                return (slot, true);
            }
            while self.next_free < self.entries.len() {
                let slot = self.next_free;
                self.next_free += 1;
                if self.entries[slot].id < 0 {
                    // Both insertion paths unconditionally admit an empty way.
                    let bucket = self.bucket(hash);
                    self.overflow[slot / WAYS].next[slot % WAYS] = self.overflow[bucket].head;
                    self.overflow[bucket].head = slot as u32;
                    self.overflow_entries += 1;
                    return (slot, true);
                }
            }
        }
        // Only a full cache needs frequency admission and victim selection.
        let key_of = |slot: usize| {
            let entry = self.entries[slot];
            (
                self.is_pinned(entry),
                self.frequency.estimate(entry.id),
                entry.accessed & CLOCK_MASK,
            )
        };
        let mut best_slot = primary.start;
        let mut best_key = key_of(best_slot);
        for slot in (primary.start + 1)..primary.end {
            let key = key_of(slot);
            if key < best_key {
                best_key = key;
                best_slot = slot;
            }
        }
        if let Some(sec) = secondary {
            for slot in sec {
                let key = key_of(slot);
                if key < best_key {
                    best_key = key;
                    best_slot = slot;
                }
            }
        }
        (best_slot, false)
    }

    fn admit(&mut self, id: i64, hash: u64, accessed: u64) -> Option<(usize, bool)> {
        let (slot, borrowed) = self.victim(id, hash);
        let previous = self.entries[slot];
        if previous.id < 0 || previous.id == id {
            return Some((slot, borrowed));
        }
        (!self.is_pinned(previous)
            && (self.frequency.estimate_hash(hash), accessed)
                >= (
                    self.frequency.estimate(previous.id),
                    previous.accessed & CLOCK_MASK,
                ))
            .then_some((slot, borrowed))
    }

    #[inline]
    fn fill(&mut self, slot: usize, weights: &[u8], scales: &[u8]) {
        let row = &mut self.payload[slot * self.row_bytes..(slot + 1) * self.row_bytes];
        row[..weights.len()].copy_from_slice(weights);
        row[weights.len()..].copy_from_slice(scales);
    }

    #[cfg(test)]
    pub(super) fn truncate_payload_for_test(&mut self) {
        self.payload.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collisions_evict_the_least_recent_row_and_keep_both_planes() {
        let mut cache = RowCache::new(16 + 4 * (size_of::<Entry>() + 3), 100, 3).unwrap();
        for id in 0..4 {
            let result = cache.insert(id, &[id as u8, 17], &[42]);
            assert!(result.added && !result.evicted);
        }
        // Admission compares usage before recency. Give the incoming row the
        // same frequency as an untouched resident to exercise the recency tie.
        assert!(cache.get(4).is_none());
        assert_eq!(cache.get(0), Some(&[0, 17, 42][..]));
        let result = cache.insert(4, &[4, 18], &[43]);
        assert!(!result.added && result.evicted);
        assert!(cache.get(1).is_none());
        assert_eq!(cache.get(0), Some(&[0, 17, 42][..]));
        assert_eq!(cache.get(4), Some(&[4, 18, 43][..]));
        let result = cache.insert(4, &[9, 19], &[44]);
        assert!(!result.added && !result.evicted);
        assert_eq!(cache.get(4), Some(&[9, 19, 44][..]));
    }

    #[test]
    fn payload_and_index_stay_within_the_budget() {
        for budget in [1024, 4096, 65536] {
            let cache = RowCache::new(budget, 100000, 90).unwrap();
            assert!(cache.bytes() <= budget);
            assert_eq!(cache.capacity() % WAYS, 0);
            assert!(cache.bytes() >= cache.capacity() * 106);
        }
        assert!(RowCache::new(423, 100, 90).is_err());
    }

    #[test]
    fn frequently_used_rows_survive_scans_and_repeated_misses_gain_admission() {
        // Four resident rows compete for one set, with enough history counters
        // to distinguish a scan from repeated use despite hash approximation.
        let mut cache = RowCache::new(16384, 1000, 2048).unwrap();
        let payload = [0; 2048];
        assert_eq!(cache.capacity(), 4);
        for id in 0..4 {
            cache.get(id);
            cache.insert(id, &payload, &[]);
        }
        for _ in 0..20 {
            for id in 0..4 {
                assert!(cache.get(id).is_some());
            }
        }
        for id in 4..12 {
            assert!(cache.get(id).is_none());
            assert!(!cache.insert(id, &payload, &[]).evicted);
        }
        for id in 0..4 {
            assert!(cache.get(id).is_some());
        }
        for _ in 0..100 {
            if cache.get(12).is_some() {
                break;
            }
            cache.insert(12, &payload, &[]);
        }
        assert!(cache.get(12).is_some());
    }

    #[test]
    fn usage_counts_age_as_requests_shift() {
        let mut frequency = Frequency {
            counters: vec![0; 1024],
            samples: 0,
        };
        for _ in 0..100 {
            frequency.observe(7);
        }
        let before = frequency.estimate(7);
        for _ in 0..frequency.counters.len() * 20 {
            frequency.observe(99);
        }
        assert!(frequency.estimate(7) < before);
    }

    #[test]
    fn advisory_insert_admits_into_full_cache_pins_until_consumed_and_ages_out() {
        let mut cache = RowCache::new(16384, 1000, 2048).unwrap();
        let payload = [7u8; 2048];
        let warm_payload = [42u8; 2048];
        assert_eq!(cache.capacity(), 4);
        // Fill all four ways with hot entries so normal frequency admission rejects cold rows.
        for id in 0..4 {
            cache.get(id);
            cache.insert(id, &payload, &[]);
        }
        for _ in 0..10 {
            for id in 0..4 {
                assert!(cache.get(id).is_some());
            }
        }
        // Advisory insert admits row 100 despite zero prior frequency and protects it from
        // immediate non-advisory eviction.
        let ins = cache.insert_advisory(100, &warm_payload, &[]);
        assert!(ins.evicted);
        assert!(cache.pin_if_present(100));
        // Consuming row 100 returns its exact bytes and clears the pin.
        assert_eq!(cache.get(100), Some(&warm_payload[..]));
        // An unconsumed advisory pin ages out once one full cache turnover of ticks passes.
        // Row 101 evicts row 100 (whose pin cleared on get above), while hot row 1 stays resident.
        let ins101 = cache.insert_advisory(101, &warm_payload, &[]);
        assert!(ins101.evicted);
        assert!(cache.get(100).is_none());
        for _ in 0..cache.capacity() {
            assert!(cache.get(1).is_some());
        }
        let slot = cache.find_slot_with_hash(101, row_hash(101)).unwrap();
        assert!(!cache.is_pinned(cache.entries[slot]));
    }

    #[test]
    fn advisory_insert_does_not_evict_unconsumed_pinned_rows_when_both_candidate_sets_are_full() {
        // Use a multi-set cache (capacity >= WAYS * 8) so pins do not age out during setup.
        let mut cache = RowCache::new(131072, 2000, 2048).unwrap();
        assert!(cache.capacity() >= WAYS * 8);
        let target: i64 = 7;
        let (primary, secondary) = cache.candidate_sets(target);
        let secondary = secondary.expect("multi-set cache must have a distinct secondary set");
        assert_ne!(primary, secondary);

        // Collect 2 * WAYS rows sharing the exact same candidate set pair as `target`.
        let same_pair: Vec<i64> = (100i64..10000)
            .filter(|&id| {
                let (p, s) = cache.candidate_sets(id);
                let s = s.unwrap();
                (p == primary && s == secondary) || (p == secondary && s == primary)
            })
            .take(WAYS * 2)
            .collect();
        assert_eq!(same_pair.len(), WAYS * 2);

        let payloads: Vec<[u8; 2048]> = (0..WAYS * 2).map(|i| [(i + 1) as u8; 2048]).collect();
        for (&id, payload) in same_pair.iter().zip(&payloads) {
            let ins = cache.insert_advisory(id, payload, &[]);
            assert!(ins.added && !ins.evicted);
        }
        assert!(primary.clone().all(|s| cache.is_pinned(cache.entries[s])));
        assert!(secondary.clone().all(|s| cache.is_pinned(cache.entries[s])));

        // All local ways are pinned, but an unused way elsewhere can hold this row.
        let target_payload = [0xAAu8; 2048];
        let overflow = cache.insert_advisory(target, &target_payload, &[]);
        assert!(overflow.added && !overflow.evicted);
        assert!(cache.pin_if_present(target));
        assert_eq!(cache.get(target), Some(&target_payload[..]));
        let updated = cache.insert(target, &[42; 2048], &[]);
        assert!(!updated.added && !updated.evicted);
        assert_eq!(cache.get(target), Some(&[42; 2048][..]));
        for (&id, payload) in same_pair.iter().zip(&payloads) {
            let slot = cache.find_slot_with_hash(id, row_hash(id)).unwrap();
            assert!(cache.is_pinned(cache.entries[slot]));
            assert_eq!(cache.get(id), Some(&payload[..]));
        }
    }

    #[test]
    fn single_set_cache_degrades_cleanly_without_secondary_set() {
        // Capacity == WAYS (1 set): secondary must be None across lookups, eviction, and pinning.
        let mut cache = RowCache::new(16384, 16, 2048).unwrap();
        assert_eq!(cache.capacity(), WAYS);
        let (primary, secondary) = cache.candidate_sets(42);
        assert_eq!(primary, 0..WAYS);
        assert!(secondary.is_none());

        for id in 0..WAYS as i64 {
            let payload = [(id + 1) as u8; 2048];
            let ins = cache.insert(id, &payload, &[]);
            assert!(ins.added && !ins.evicted);
        }
        // Warm every resident row (freq >= 2) so an unseen cold row is refused admission
        // (deterministic for the XxHash3_64 Frequency sketch).
        for _ in 0..2 {
            for id in 0..WAYS as i64 {
                assert_eq!(cache.get(id), Some(&[(id + 1) as u8; 2048][..]));
            }
        }
        let cold_refused = cache.insert(11, &[0x11u8; 2048], &[]);
        assert!(!cold_refused.added && !cold_refused.evicted);
        // Observe row 11 enough times to exceed all resident rows, then admit via eviction.
        for _ in 0..4 {
            assert_eq!(cache.get(11), None);
        }
        let evicted = cache.insert(11, &[0x11u8; 2048], &[]);
        assert!(!evicted.added && evicted.evicted);
        assert_eq!(cache.get(11), Some(&[0x11u8; 2048][..]));

        // Pin all 4 ways via advisory inserts (small clock delta < capacity so all 4 stay pinned
        // when checked immediately before aging, using a fresh 1-set cache).
        let mut pin_cache = RowCache::new(16384, 16, 2048).unwrap();
        for id in 0..WAYS as i64 {
            let ins = pin_cache.insert_advisory(id, &[(id + 1) as u8; 2048], &[]);
            assert!(ins.added && !ins.evicted);
        }
        // All 4 ways are pinned (clock == 4, oldest entry at tick 1 -> delta 3 < capacity 4):
        assert!(pin_cache.entries.iter().all(|e| pin_cache.is_pinned(*e)));
        let declined_adv = pin_cache.insert_advisory(99, &[0x99u8; 2048], &[]);
        assert!(!declined_adv.added && !declined_adv.evicted);
        // A regular insert advances clock to 5 (delta 4 == capacity), aging out the oldest pin.
        let aged_evict = pin_cache.insert(99, &[0x99u8; 2048], &[]);
        assert!(!aged_evict.added && aged_evict.evicted);
        assert_eq!(pin_cache.get(99), Some(&[0x99u8; 2048][..]));
    }

    #[test]
    fn two_set_cache_uses_distinct_secondary_set_and_evicts_across_both() {
        // Capacity == 2 * WAYS (sets == 2): exercises `% (sets - 1) == % 1` distinct-set path.
        let mut cache = RowCache::new(32768, WAYS * 2, 2048).unwrap();
        assert_eq!(cache.capacity(), WAYS * 2);
        for id in 0i64..64 {
            let (p, s) = cache.candidate_sets(id);
            let s = s.expect("two-set cache must have a secondary set");
            assert_ne!(p, s);
            assert!(
                (p == (0..WAYS) && s == (WAYS..WAYS * 2))
                    || (p == (WAYS..WAYS * 2) && s == (0..WAYS))
            );
        }

        // Fill all 8 ways with pinned advisory rows without any eviction or duplicates.
        let payloads: Vec<[u8; 2048]> = (0..WAYS * 2).map(|i| [(i + 10) as u8; 2048]).collect();
        for (i, payload) in payloads.iter().enumerate() {
            let ins = cache.insert_advisory(i as i64, payload, &[]);
            assert!(ins.added && !ins.evicted);
        }
        assert!(cache.entries.iter().all(|e| cache.is_pinned(*e)));
        let unique: std::collections::HashSet<i64> = cache.entries.iter().map(|e| e.id).collect();
        assert_eq!(unique.len(), WAYS * 2);

        // insert_advisory checks is_pinned() before calling tick(): with clock == 8 and pins at
        // ticks 1..=8 (delta <= 7 < capacity 8), all 8 ways across both sets are pinned and
        // advisory admission declines without advancing the clock.
        let blocked_adv = cache.insert_advisory(100, &[0xAAu8; 2048], &[]);
        assert!(!blocked_adv.added && !blocked_adv.evicted);

        // Verify secondary-set lookup, re-pinning, and consume-to-unpin (row 0 landed in its
        // primary set since both sets started empty, so sec_id != 0).
        let sec_id = (0..WAYS * 2)
            .map(|i| i as i64)
            .find(|&id| {
                let (p, _) = cache.candidate_sets(id);
                let slot = cache.find_slot_with_hash(id, row_hash(id)).unwrap();
                !p.contains(&slot)
            })
            .expect("filling 8 rows across 2 sets places rows in both sets under XxHash3_64");
        assert_ne!(sec_id, 0);
        assert_eq!(cache.get(sec_id), Some(&payloads[sec_id as usize][..]));
        assert!(cache.pin_if_present(sec_id));
        let sec_slot = cache.find_slot_with_hash(sec_id, row_hash(sec_id)).unwrap();
        assert!(cache.is_pinned(cache.entries[sec_slot]));
        assert_eq!(cache.get(sec_id), Some(&payloads[sec_id as usize][..]));
        assert!(!cache.is_pinned(cache.entries[sec_slot]));

        // Advancing clock to 12 via those hits plus insert() ages out the oldest unconsumed pin
        // (row 0, tick 1, freq 0), so row 100 evicts row 0 while hotter sec_id survives.
        for _ in 0..3 {
            assert_eq!(cache.get(100), None);
        }
        let admitted = cache.insert(100, &[0xAAu8; 2048], &[]);
        assert!(!admitted.added && admitted.evicted);
        assert_eq!(cache.get(0), None);
        assert_eq!(cache.get(sec_id), Some(&payloads[sec_id as usize][..]));
        assert_eq!(cache.get(100), Some(&[0xAAu8; 2048][..]));
        let unique_after: std::collections::HashSet<i64> =
            cache.entries.iter().map(|e| e.id).collect();
        assert_eq!(unique_after.len(), WAYS * 2);
    }

    #[test]
    fn skewed_rows_fill_the_cache_before_any_eviction_and_keep_both_planes() {
        let budget = 8192 + 1024 * (WAYS * (64 + size_of::<Entry>()) + size_of::<Overflow>());
        let mut cache = RowCache::new(budget, 100_000, 64).unwrap();
        assert!(cache.bytes() <= budget);
        let ids: Vec<_> = (0..100_000)
            .filter(|&id| row_hash(id) & 7 == 0)
            .take(cache.capacity())
            .collect();
        assert_eq!(ids.len(), cache.capacity());
        for &id in &ids {
            assert!(cache.get(id).is_none());
            let ins = cache.insert(id, &[id as u8; 56], &id.to_le_bytes());
            assert!(ins.added && !ins.evicted);
        }
        for &id in &ids {
            let row = cache.get(id).unwrap();
            assert_eq!(row[0], id as u8);
            assert_eq!(row[56..], id.to_le_bytes());
        }
        assert!(cache.overflow_entries > 0);
        // Evict borrowed ways, then verify full occupancy, exact byte integrity, and clean chains.
        for id in 100_000_i64..140_000 {
            cache.insert_advisory(id, &[0; 56], &id.to_le_bytes());
        }
        let mut hits = 0usize;
        for id in ids.into_iter().chain(100_000..140_000) {
            if let Some(bytes) = cache.get(id) {
                assert_eq!(bytes[56..], id.to_le_bytes());
                hits += 1;
            }
        }
        assert_eq!(hits, cache.capacity());
        let mut linked = 0usize;
        for (bucket, node) in cache.overflow.iter().enumerate() {
            let mut cursor = node.head;
            while cursor != END {
                let slot = cursor as usize;
                let id = cache.entries[slot].id;
                assert!(id >= 0);
                assert_eq!(cache.bucket(row_hash(id)), bucket);
                linked += 1;
                assert!(linked <= cache.capacity());
                cursor = cache.overflow[slot / WAYS].next[slot % WAYS];
            }
        }
        assert_eq!(linked, cache.overflow_entries);
    }

    #[test]
    fn overflow_enabled_full_cache_declines_pinned_ways_until_consumed() {
        let row_bytes = 2048;
        let sets = 8;
        let budget = 8192 + sets * (WAYS * (row_bytes + size_of::<Entry>()) + size_of::<Overflow>());
        let mut cache = RowCache::new(budget, 100_000, row_bytes).unwrap();
        assert_eq!(cache.capacity(), sets * WAYS);
        assert!(!cache.overflow.is_empty());

        let pair_of = |c: &RowCache, id: i64| {
            let (p, s) = c.candidate_sets_from_hash(row_hash(id));
            (p.start, s.unwrap().start)
        };
        let target = 0i64;
        let target_pair = pair_of(&cache, target);
        let same_pair: Vec<i64> = (1i64..100_000)
            .filter(|&id| pair_of(&cache, id) == target_pair)
            .take(WAYS * 2)
            .collect();
        assert_eq!(same_pair.len(), WAYS * 2);

        // Fill every physical way in the cache first, then freshly pin all 8 ways of
        // `target_pair` so none of the 8 pins age out (age < capacity = 32) before testing refusal.
        let mut next_id = 100_000i64;
        while cache.entries.iter().any(|entry| entry.id < 0) {
            cache.insert(next_id, &[0x55; 2048], &[]);
            next_id += 1;
        }
        for (idx, &id) in same_pair.iter().enumerate() {
            let payload = [idx as u8 + 1; 2048];
            let ins = cache.insert_advisory(id, &payload, &[]);
            assert!(ins.evicted);
        }
        // Advance `next_free` to capacity via a miss on full candidate sets, or verify full refusal.
        let target_payload = [0xAA; 2048];
        let advisory = cache.insert_advisory(target, &target_payload, &[]);
        assert!(!advisory.added && !advisory.evicted);
        assert_eq!(cache.next_free, cache.capacity());
        let regular = cache.insert(target, &target_payload, &[]);
        assert!(!regular.added && !regular.evicted);
        assert!(cache.get(target).is_none());

        // Consuming one pinned row in the secondary set clears its pin and lets `target` evict it.
        let (_, secondary) = cache.candidate_sets_from_hash(row_hash(target));
        let secondary = secondary.unwrap();
        let consumed_id = same_pair
            .iter()
            .copied()
            .find(|&id| {
                let slot = cache.find_slot_with_hash(id, row_hash(id)).unwrap();
                secondary.contains(&slot)
            })
            .expect("secondary set must hold pinned rows");
        assert!(cache.get(consumed_id).is_some());
        cache.get(target);
        let admitted = cache.insert(target, &target_payload, &[]);
        assert!(!admitted.added && admitted.evicted);
        assert_eq!(cache.get(target), Some(&target_payload[..]));
        for &id in &same_pair {
            if id != consumed_id {
                let slot = cache.find_slot_with_hash(id, row_hash(id)).unwrap();
                assert!(cache.is_pinned(cache.entries[slot]));
            }
        }
    }

    #[test]
    fn partial_overflow_bucket_eviction_preserves_siblings_and_drains_cleanly() {
        let sets = 16;
        let budget = 8192 + sets * (WAYS * (64 + size_of::<Entry>()) + size_of::<Overflow>());
        let mut cache = RowCache::new(budget, sets * WAYS, 64).unwrap();
        assert_eq!(cache.capacity(), sets * WAYS);

        let pair_of = |c: &RowCache, id: i64| {
            let (p, s) = c.candidate_sets_from_hash(row_hash(id));
            (p.start, s.unwrap().start)
        };
        let home_pair = pair_of(&cache, 0);
        let fillers: Vec<i64> = (0i64..200_000)
            .filter(|&id| pair_of(&cache, id) == home_pair)
            .take(WAYS * 2)
            .collect();
        for &id in &fillers {
            let ins = cache.insert(id, &[id as u8; 56], &id.to_le_bytes());
            assert!(ins.added && !ins.evicted);
        }

        // Collect 3 distinct rows that share `home_pair` (so all 3 borrow empty ways)
        // AND land in the same overflow bucket (forming a 3-node chain: head -> mid -> tail).
        let target_bucket = 3usize;
        let borrowed: Vec<i64> = (fillers[WAYS * 2 - 1] + 1..200_000)
            .filter(|&id| pair_of(&cache, id) == home_pair && cache.bucket(row_hash(id)) == target_bucket)
            .take(3)
            .collect();
        assert_eq!(borrowed.len(), 3);
        let (b_tail, b_mid, b_head) = (borrowed[0], borrowed[1], borrowed[2]);
        for &id in &borrowed {
            let ins = cache.insert(id, &[id as u8; 56], &id.to_le_bytes());
            assert!(ins.added && !ins.evicted);
        }
        assert_eq!(cache.overflow_entries, 3);
        let slot_mid = cache.find_slot_with_hash(b_mid, row_hash(b_mid)).unwrap();
        let slot_head = cache.find_slot_with_hash(b_head, row_hash(b_head)).unwrap();
        let slot_tail = cache.find_slot_with_hash(b_tail, row_hash(b_tail)).unwrap();
        assert_eq!(cache.overflow[target_bucket].head, slot_head as u32);
        assert_eq!(cache.overflow[slot_head / WAYS].next[slot_head % WAYS], slot_mid as u32);
        assert_eq!(cache.overflow[slot_mid / WAYS].next[slot_mid % WAYS], slot_tail as u32);
        assert_eq!(cache.overflow[slot_tail / WAYS].next[slot_tail % WAYS], END);

        // Fill all remaining empty slots so subsequent inserts evict in-set rather than borrowing.
        let mut cursor_id = 300_000i64;
        while cache.entries.iter().any(|entry| entry.id < 0) {
            cache.insert(cursor_id, &[0x11; 56], &cursor_id.to_le_bytes());
            cursor_id += 1;
        }
        let bucket_nodes = |c: &RowCache, b: usize| -> Vec<usize> {
            let mut out = Vec::new();
            let mut link = c.overflow[b].head;
            while link != END {
                let s = link as usize;
                out.push(s);
                link = c.overflow[s / WAYS].next[s % WAYS];
            }
            out
        };
        let total_linked = |c: &RowCache| -> usize {
            (0..c.overflow.len()).map(|b| bucket_nodes(c, b).len()).sum()
        };
        assert_eq!(bucket_nodes(&cache, target_bucket), vec![slot_head, slot_mid, slot_tail]);
        assert_eq!(total_linked(&cache), cache.overflow_entries);

        let evict_slot = |cache: &mut RowCache, target_slot: usize, start_id: &mut i64| {
            let target_set_start = (target_slot / WAYS) * WAYS;
            let old_id = cache.entries[target_slot].id;
            while cache.entries[target_slot].id == old_id {
                let mut cand = *start_id;
                loop {
                    cand += 1;
                    let (p, _) = cache.candidate_sets_from_hash(row_hash(cand));
                    if p.start == target_set_start {
                        break;
                    }
                }
                *start_id = cand;
                cache.insert_advisory(cand, &[0x22; 56], &cand.to_le_bytes());
                // Clear advisory pin on the newly admitted filler so subsequent steps stay unblocked.
                cache.get(cand);
            }
        };

        // 1. Unlink middle node while pinning head & tail siblings so only `b_mid` is evicted.
        let mut evict_id = 500_000i64;
        assert!(cache.pin_if_present(b_head));
        assert!(cache.pin_if_present(b_tail));
        evict_slot(&mut cache, slot_mid, &mut evict_id);
        assert!(cache.get(b_mid).is_none());
        assert_eq!(bucket_nodes(&cache, target_bucket), vec![slot_head, slot_tail]);
        assert_eq!(total_linked(&cache), cache.overflow_entries);
        assert_eq!(&cache.get(b_head).unwrap()[56..], &b_head.to_le_bytes());
        assert_eq!(&cache.get(b_tail).unwrap()[56..], &b_tail.to_le_bytes());

        // 2. Unlink head node while pinning tail sibling.
        assert!(cache.pin_if_present(b_tail));
        evict_slot(&mut cache, slot_head, &mut evict_id);
        assert!(cache.get(b_head).is_none());
        assert_eq!(bucket_nodes(&cache, target_bucket), vec![slot_tail]);
        assert_eq!(total_linked(&cache), cache.overflow_entries);
        assert_eq!(&cache.get(b_tail).unwrap()[56..], &b_tail.to_le_bytes());

        // 3. Unlink tail node: target bucket head must return to END.
        evict_slot(&mut cache, slot_tail, &mut evict_id);
        assert!(cache.get(b_tail).is_none());
        assert!(bucket_nodes(&cache, target_bucket).is_empty());
        assert_eq!(cache.overflow[target_bucket].head, END);
        assert_eq!(total_linked(&cache), cache.overflow_entries);

        // 4. Drain every remaining borrowed entry and verify overflow_entries returns to 0.
        let remaining_borrowed: Vec<usize> = (0..cache.overflow.len())
            .flat_map(|b| bucket_nodes(&cache, b))
            .collect();
        for slot in remaining_borrowed {
            evict_slot(&mut cache, slot, &mut evict_id);
        }
        assert_eq!(cache.overflow_entries, 0);
        assert!(cache.overflow.iter().all(|o| o.head == END));
    }

    #[test]
    fn borrowed_flag_preserved_across_get_pin_and_inplace_update_and_cleared_on_eviction() {
        let row_bytes = 64usize;
        let sets = 8usize;
        let budget = 8192 + sets * (WAYS * (size_of::<Entry>() + row_bytes) + size_of::<Overflow>());
        let mut cache = RowCache::new(budget, sets * WAYS, row_bytes).unwrap();
        assert_eq!(cache.capacity(), sets * WAYS);

        // Fill set 0's two candidate sets so the next colliding key borrows a way.
        let mut borrowed_id = None;
        let mut borrowed_slot = None;
        let mut home_id = None;
        let mut next_id = 0i64;
        while borrowed_id.is_none() {
            let id = next_id;
            next_id += 1;
            if row_hash(id) as usize % sets != 0 {
                continue;
            }
            let payload = [id as u8; 64];
            let before_ov = cache.overflow_entries;
            let ins = cache.insert(id, &payload, &[]);
            assert!(ins.added && !ins.evicted);
            let slot = cache.find_slot_with_hash(id, row_hash(id)).unwrap();
            if cache.overflow_entries > before_ov {
                borrowed_id = Some(id);
                borrowed_slot = Some(slot);
            } else if home_id.is_none() {
                home_id = Some(id);
            }
        }
        let bid = borrowed_id.unwrap();
        let bslot = borrowed_slot.unwrap();
        let hid = home_id.unwrap();
        let hslot = cache.find_slot_with_hash(hid, row_hash(hid)).unwrap();

        assert_ne!(cache.entries[bslot].accessed & BORROWED, 0);
        assert_eq!(cache.entries[hslot].accessed & BORROWED, 0);

        // get(), pin_if_present(), in-place insert(), and in-place insert_advisory()
        // must all preserve BORROWED on a borrowed way and keep BORROWED clear on a home way.
        assert!(cache.get(bid).is_some());
        assert_ne!(cache.entries[bslot].accessed & BORROWED, 0);
        assert!(cache.pin_if_present(bid));
        assert_ne!(cache.entries[bslot].accessed & BORROWED, 0);
        assert!(cache.is_pinned(cache.entries[bslot]));
        assert!(cache.get(bid).is_some());
        assert!(!cache.is_pinned(cache.entries[bslot]));
        assert_ne!(cache.entries[bslot].accessed & BORROWED, 0);

        let updated = [0xEEu8; 64];
        let ins_upd = cache.insert(bid, &updated, &[]);
        assert!(!ins_upd.added && !ins_upd.evicted);
        assert_ne!(cache.entries[bslot].accessed & BORROWED, 0);
        let ins_adv = cache.insert_advisory(bid, &updated, &[]);
        assert!(!ins_adv.added && !ins_adv.evicted);
        assert_ne!(cache.entries[bslot].accessed & BORROWED, 0);
        assert!(cache.get(bid).is_some());

        // Fill remaining slots so cache is full, then evict a home-set way: BORROWED stays 0
        // and overflow_entries is unchanged.
        while cache.entries.iter().any(|e| e.id < 0) {
            let id = next_id;
            next_id += 1;
            let _ = cache.insert(id, &[0x11; 64], &[]);
        }
        let ov_before_home_evict = cache.overflow_entries;
        assert!(ov_before_home_evict > 0);
        // Find a new key targeting hslot's set whose frequency beats hslot, and force-admit.
        let hset = hslot / WAYS;
        let replacement_home = (next_id..next_id + 100_000)
            .find(|&id| row_hash(id) as usize % sets == hset)
            .unwrap();
        next_id = replacement_home + 1;
        // Make hslot the coldest way in hset by touching its siblings.
        for s in (hset * WAYS)..((hset + 1) * WAYS) {
            if s != hslot {
                let sid = cache.entries[s].id;
                let _ = cache.get(sid);
                let _ = cache.get(sid);
                let _ = cache.get(sid);
            }
        }
        let old_hid = cache.entries[hslot].id;
        assert_eq!(cache.entries[hslot].accessed & BORROWED, 0);
        let _ = cache.insert_advisory(replacement_home, &[0x22; 64], &[]);
        if cache.entries[hslot].id == replacement_home {
            assert_ne!(cache.entries[hslot].id, old_hid);
            assert_eq!(cache.entries[hslot].accessed & BORROWED, 0);
            assert_eq!(cache.overflow_entries, ov_before_home_evict);
        }

        // Now evict bslot directly via its physical set's owner: BORROWED must clear and
        // overflow_entries must decrement by 1.
        let bset = bslot / WAYS;
        for s in (bset * WAYS)..((bset + 1) * WAYS) {
            if s != bslot {
                let sid = cache.entries[s].id;
                let _ = cache.pin_if_present(sid);
            }
        }
        let ov_before_borrow_evict = cache.overflow_entries;
        let mut evicted_borrowed = false;
        for cand in next_id..next_id + 100_000 {
            let (p, sec) = cache.candidate_sets(cand);
            let hits_bset = p.start / WAYS == bset || sec.as_ref().is_some_and(|r| r.start / WAYS == bset);
            if !hits_bset {
                continue;
            }
            // Pin all ways in the other candidate set too so bslot is the sole unpinned victim.
            let other = if p.start / WAYS == bset { sec } else { Some(p) };
            if let Some(r) = other {
                for s in r {
                    let sid = cache.entries[s].id;
                    let _ = cache.pin_if_present(sid);
                }
            }
            let ins = cache.insert_advisory(cand, &[0x33; 64], &[]);
            assert!(ins.evicted);
            assert_eq!(cache.entries[bslot].id, cand);
            assert_eq!(cache.entries[bslot].accessed & BORROWED, 0);
            assert_eq!(cache.overflow_entries, ov_before_borrow_evict - 1);
            assert!(cache.get(bid).is_none());
            evicted_borrowed = true;
            break;
        }
        assert!(evicted_borrowed, "must evict borrowed slot and clear BORROWED flag");
    }

    #[test]
    #[ignore = "manual equal-budget CPU benchmark comparing baseline two-choice vs budgeted overflow"]
    fn equal_budget_row_cache_benchmark() {
        use std::time::Instant;

        // Reconstructs `main`'s exact two-choice 4-way RowCache WITH identical 4 KiB
        // write_volatile page-commit loops so neither arm suffers minor page faults inside
        // timed windows.
        let new_baseline = |budget: usize, rows: usize, row_bytes: usize| -> RowCache {
            let history_bytes = (budget / 64).clamp(16, 1 << 20).next_power_of_two();
            let payload_budget = budget.saturating_sub(history_bytes);
            let set_bytes = (row_bytes + size_of::<Entry>()) * WAYS;
            let sets = (payload_budget / set_bytes).min(rows.div_ceil(WAYS));
            let capacity = sets * WAYS;
            let mut payload = vec![0u8; capacity * row_bytes];
            for page in payload.chunks_mut(4096) {
                unsafe { page.as_mut_ptr().write_volatile(0) };
            }
            let mut counters = vec![0u8; history_bytes];
            for page in counters.chunks_mut(4096) {
                unsafe { page.as_mut_ptr().write_volatile(0) };
            }
            RowCache {
                entries: vec![Entry { id: -1, accessed: 0 }; capacity],
                payload,
                row_bytes,
                overflow: Vec::new(),
                next_free: 0,
                overflow_entries: 0,
                clock: 0,
                frequency: Frequency {
                    counters,
                    samples: 0,
                },
            }
        };

        let run_stream = |cache: &mut RowCache,
                          ids: &[i64],
                          payload: &[u8]|
         -> (usize, usize, f64) {
            let t0 = Instant::now();
            let mut hits = 0usize;
            let mut misses = 0usize;
            for &id in ids {
                if cache.get(id).is_some() {
                    hits += 1;
                } else {
                    misses += 1;
                    cache.insert(id, payload, &[]);
                }
            }
            let ns_per_op = t0.elapsed().as_nanos() as f64 / ids.len() as f64;
            (hits, misses, ns_per_op)
        };

        // 1. Small/medium equal-budget cases (64, 288, 360, 2048 B rows, 1,024 overflow sets).
        for row_bytes in [64usize, 288, 360, 2048] {
            let budget =
                8192 + 1024 * (WAYS * (row_bytes + size_of::<Entry>()) + size_of::<Overflow>());
            let pr_sample = RowCache::new(budget, 1_000_000, row_bytes).unwrap();
            let base_sample = new_baseline(budget, 1_000_000, row_bytes);
            let payload = vec![0xABu8; row_bytes];

            // Uniform distinct-ID fill (n = pr_sample.capacity(), natural XxHash3_64)
            let n_fill = pr_sample.capacity();
            let mut base_u = new_baseline(budget, 1_000_000, row_bytes);
            let mut pr_u = RowCache::new(budget, 1_000_000, row_bytes).unwrap();
            let (mut base_ev_u, mut pr_ev_u) = (0usize, 0usize);
            for id in 0..n_fill as i64 {
                if base_u.insert(id, &payload, &[]).evicted {
                    base_ev_u += 1;
                }
                if pr_u.insert(id, &payload, &[]).evicted {
                    pr_ev_u += 1;
                }
            }
            let base_hits_u = (0..n_fill as i64)
                .filter(|&id| base_u.get(id).is_some())
                .count();
            let pr_hits_u = (0..n_fill as i64)
                .filter(|&id| pr_u.get(id).is_some())
                .count();

            // Skewed-hash fill (row_hash(id) & 7 == 0, n = pr_sample.capacity())
            let skewed: Vec<i64> = (0i64..200_000)
                .filter(|&id| row_hash(id) & 7 == 0)
                .take(n_fill)
                .collect();
            let mut base_s = new_baseline(budget, 1_000_000, row_bytes);
            let mut pr_s = RowCache::new(budget, 1_000_000, row_bytes).unwrap();
            let (mut base_ev_s, mut pr_ev_s) = (0usize, 0usize);
            for &id in &skewed {
                if base_s.insert(id, &payload, &[]).evicted {
                    base_ev_s += 1;
                }
                if pr_s.insert(id, &payload, &[]).evicted {
                    pr_ev_s += 1;
                }
            }
            let base_hits_s = skewed.iter().filter(|&&id| base_s.get(id).is_some()).count();
            let pr_hits_s = skewed.iter().filter(|&&id| pr_s.get(id).is_some()).count();

            // Warmed steady-state 80/20 hot/cold stream over 4.75 * base_cap distinct IDs
            // (0.75 * base_cap hot IDs + 4.0 * base_cap cold IDs): 30,000-op warm-up followed
            // by 4 alternating ABBA steady-state passes of 60,000 ops each (median ns/op).
            let hot_n = (base_sample.capacity() * 3) / 4;
            let cold_n = base_sample.capacity() * 4;
            let make_ops = |seed: u64, count: usize| -> Vec<i64> {
                let mut state = seed;
                let mut ops = Vec::with_capacity(count);
                for _ in 0..count {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let r = state >> 33;
                    let id = if (r % 100) < 80 {
                        (r as usize % hot_n) as i64
                    } else {
                        (hot_n + (r as usize % cold_n)) as i64
                    };
                    ops.push(id);
                }
                ops
            };
            let warm_ops = make_ops(0xDEAD_BEEF_CAFE_BABEu64, 30_000);
            let steady_ops: Vec<Vec<i64>> = (0u64..4)
                .map(|r| make_ops(0x1234_5678_9ABC_DEF0u64.wrapping_add(r), 60_000))
                .collect();

            let mut base_z = new_baseline(budget, 1_000_000, row_bytes);
            let mut pr_z = RowCache::new(budget, 1_000_000, row_bytes).unwrap();
            let _ = run_stream(&mut base_z, &warm_ops, &payload);
            let _ = run_stream(&mut pr_z, &warm_ops, &payload);

            let mut base_times = Vec::with_capacity(4);
            let mut pr_times = Vec::with_capacity(4);
            let mut base_hits_last = 0usize;
            let mut pr_hits_last = 0usize;
            // Alternating ABBA order across 4 steady-state passes
            for (pass, ops) in steady_ops.iter().enumerate() {
                if pass % 2 == 0 {
                    let (bh, _, bt) = run_stream(&mut base_z, ops, &payload);
                    let (ph, _, pt) = run_stream(&mut pr_z, ops, &payload);
                    base_times.push(bt);
                    pr_times.push(pt);
                    base_hits_last = bh;
                    pr_hits_last = ph;
                } else {
                    let (ph, _, pt) = run_stream(&mut pr_z, ops, &payload);
                    let (bh, _, bt) = run_stream(&mut base_z, ops, &payload);
                    base_times.push(bt);
                    pr_times.push(pt);
                    base_hits_last = bh;
                    pr_hits_last = ph;
                }
            }
            base_times.sort_by(|a, b| a.total_cmp(b));
            pr_times.sort_by(|a, b| a.total_cmp(b));
            let base_med = (base_times[1] + base_times[2]) / 2.0;
            let pr_med = (pr_times[1] + pr_times[2]) / 2.0;

            println!(
                "row_bytes={row_bytes:4} budget={budget:9} base_cap={} pr_cap={} | uniform_fill(n={n_fill}): base={base_hits_u}(ev={base_ev_u}) pr={pr_hits_u}(ev={pr_ev_u}) | skewed_fill: base={base_hits_s}(ev={base_ev_s}) pr={pr_hits_s}(ev={pr_ev_s}) | steady_80_20_60k_ABBA: base_hits={base_hits_last}({base_med:.1}ns/op) pr_hits={pr_hits_last}({pr_med:.1}ns/op, ov_rem={})",
                base_sample.capacity(),
                pr_sample.capacity(),
                pr_z.overflow_entries
            );
        }

        // 2. Large DRAM-resident equal-budget case (288 B rows, 512 MiB budget -> total
        //    working set ~512 MiB >> 105 MiB L3, measuring real DRAM miss/probe latency
        //    with non-zero steady-state `ov_rem > 0` across 4 alternating ABBA passes).
        let dram_row_bytes = 288usize;
        let dram_budget = 512usize << 20;
        let dram_payload = vec![0xCDu8; dram_row_bytes];
        let mut base_d = new_baseline(dram_budget, 10_000_000, dram_row_bytes);
        let mut pr_d = RowCache::new(dram_budget, 10_000_000, dram_row_bytes).unwrap();
        let dram_cap = pr_d.capacity();
        // Warm both caches past full capacity so `pr_d` holds steady-state borrowed entries.
        let mut warm_dram = Vec::with_capacity(dram_cap + 200_000);
        for id in 0..dram_cap as i64 {
            warm_dram.push(id);
        }
        let hot_d = (base_d.capacity() * 3) / 4;
        let cold_d = base_d.capacity() * 4;
        let mut state = 0x55AA_33CC_11EE_7799u64;
        for _ in 0..200_000 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let r = state >> 33;
            let id = if (r % 100) < 80 {
                (r as usize % hot_d) as i64
            } else {
                (hot_d + (r as usize % cold_d)) as i64
            };
            warm_dram.push(id);
        }
        let _ = run_stream(&mut base_d, &warm_dram, &dram_payload);
        let _ = run_stream(&mut pr_d, &warm_dram, &dram_payload);

        // 4 alternating ABBA steady-state passes of 100,000 ops (80/20 hot/cold) AND
        // 4 alternating ABBA cold-miss-only passes of 100,000 ops (worst-case find_overflow
        // DRAM probe cost when ov_rem > 0).
        let mut base_mix = Vec::with_capacity(4);
        let mut pr_mix = Vec::with_capacity(4);
        let mut base_miss = Vec::with_capacity(4);
        let mut pr_miss = Vec::with_capacity(4);
        let mut base_mix_hits = 0usize;
        let mut pr_mix_hits = 0usize;
        for pass in 0u64..4 {
            let mut mix_ops = Vec::with_capacity(100_000);
            let mut s1 = 0x9999_AAAA_BBBB_0000u64.wrapping_add(pass);
            for _ in 0..100_000 {
                s1 = s1
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let r = s1 >> 33;
                let id = if (r % 100) < 80 {
                    (r as usize % hot_d) as i64
                } else {
                    (hot_d + (r as usize % cold_d)) as i64
                };
                mix_ops.push(id);
            }
            let miss_base = 100_000_000i64 + (pass as i64) * 200_000;
            let miss_ops: Vec<i64> = (miss_base..miss_base + 100_000).collect();

            if pass % 2 == 0 {
                let (bh, _, bt) = run_stream(&mut base_d, &mix_ops, &dram_payload);
                let (ph, _, pt) = run_stream(&mut pr_d, &mix_ops, &dram_payload);
                base_mix.push(bt);
                pr_mix.push(pt);
                base_mix_hits = bh;
                pr_mix_hits = ph;

                let (_, _, bmt) = run_stream(&mut base_d, &miss_ops, &dram_payload);
                let (_, _, pmt) = run_stream(&mut pr_d, &miss_ops, &dram_payload);
                base_miss.push(bmt);
                pr_miss.push(pmt);
            } else {
                let (ph, _, pt) = run_stream(&mut pr_d, &mix_ops, &dram_payload);
                let (bh, _, bt) = run_stream(&mut base_d, &mix_ops, &dram_payload);
                base_mix.push(bt);
                pr_mix.push(pt);
                base_mix_hits = bh;
                pr_mix_hits = ph;

                let (_, _, pmt) = run_stream(&mut pr_d, &miss_ops, &dram_payload);
                let (_, _, bmt) = run_stream(&mut base_d, &miss_ops, &dram_payload);
                base_miss.push(bmt);
                pr_miss.push(pmt);
            }
        }
        for v in [&mut base_mix, &mut pr_mix, &mut base_miss, &mut pr_miss] {
            v.sort_by(|a, b| a.total_cmp(b));
        }
        let med = |v: &[f64]| (v[1] + v[2]) / 2.0;
        println!(
            "DRAM_512MiB row_bytes={dram_row_bytes} budget={dram_budget} base_cap={} pr_cap={} overflow_bytes={} | steady_80_20_100k_ABBA: base_hits={base_mix_hits}({:.1}ns/op) pr_hits={pr_mix_hits}({:.1}ns/op, ov_rem={}) | miss_only_100k_ABBA: base={:.1}ns/op pr={:.1}ns/op",
            base_d.capacity(),
            pr_d.capacity(),
            pr_d.overflow.len() * size_of::<Overflow>(),
            med(&base_mix),
            med(&pr_mix),
            pr_d.overflow_entries,
            med(&base_miss),
            med(&pr_miss),
        );
    }

    #[test]
    fn two_choice_sets_balance_load_without_duplicates_and_preserve_high_reread_hit_rate() {
        // Sized to hold exactly 4,096 slots (1,024 four-way sets) with row_bytes = 64;
        // RowCache::new reserves history_bytes = (budget / 64).clamp(16, 1<<20).next_power_of_two().
        let row_bytes = 64;
        let sets = 1024;
        let capacity = sets * WAYS;
        let payload_bytes = capacity * (size_of::<Entry>() + row_bytes);
        let budget = 8192 + payload_bytes + sets * size_of::<Overflow>();
        let mut cache = RowCache::new(budget, capacity * 4, row_bytes).unwrap();
        let cap = cache.capacity();
        assert_eq!(cap, capacity);

        // #269-shaped 75% load working set: A (25%), A', B (75%), B', A''.
        let n_a = (cap * 75) / 400;
        let n_b = (cap * 75 * 3) / 400;
        let mut payload = [0u8; 64];
        let mut access = |cache: &mut RowCache, id: i64| -> bool {
            if let Some(bytes) = cache.get(id) {
                assert_eq!(bytes[0], (id & 0xFF) as u8);
                assert_eq!(bytes[63], ((id >> 8) & 0xFF) as u8);
                return true;
            }
            payload[0] = (id & 0xFF) as u8;
            payload[63] = ((id >> 8) & 0xFF) as u8;
            cache.insert(id, &payload, &[]);
            false
        };

        for id in 0..n_a as i64 {
            access(&mut cache, id);
        }
        for id in 0..n_a as i64 {
            access(&mut cache, id);
        }
        for id in n_a as i64..(n_a + n_b) as i64 {
            access(&mut cache, id);
        }

        let mut b2_hits = 0usize;
        for id in n_a as i64..(n_a + n_b) as i64 {
            if access(&mut cache, id) {
                b2_hits += 1;
            }
        }
        let mut a3_hits = 0usize;
        for id in 0..n_a as i64 {
            if access(&mut cache, id) {
                a3_hits += 1;
            }
        }

        let b2_rate = b2_hits as f64 / n_b as f64;
        let a3_rate = a3_hits as f64 / n_a as f64;
        // Thresholds are deterministic for XxHash3_64 (~98.4%+ vs ~84% for single-set 4-way).
        assert!(
            b2_rate >= 0.98,
            "expected >=98.0% B re-read hit rate at 75% load, got {:.2}%",
            b2_rate * 100.0
        );
        assert!(
            a3_rate >= 0.98,
            "expected >=98.0% A re-read hit rate at 75% load, got {:.2}%",
            a3_rate * 100.0
        );

        // Verify zero duplicate row IDs across the entire cache and update-in-place works
        // even when a row lives in its secondary candidate set.
        let mut seen = std::collections::HashSet::new();
        let mut in_secondary = None;
        for (slot, entry) in cache.entries.iter().enumerate() {
            if entry.id >= 0 {
                assert!(seen.insert(entry.id), "duplicate resident row {}", entry.id);
                let (p, _) = cache.candidate_sets(entry.id);
                if !(p.start..p.end).contains(&slot) {
                    in_secondary.get_or_insert(entry.id);
                }
            }
        }
        let sec_id = in_secondary.expect("some rows must reside in their secondary set");
        assert!(cache.pin_if_present(sec_id));
        let sec_slot = cache.find_slot_with_hash(sec_id, row_hash(sec_id)).unwrap();
        assert!(cache.is_pinned(cache.entries[sec_slot]));
        let updated = [0x5Au8; 64];
        let ins = cache.insert(sec_id, &updated, &[]);
        assert!(!ins.added && !ins.evicted);
        assert_eq!(cache.get(sec_id), Some(&updated[..]));
        // Still zero duplicates after in-place update of a secondary-set entry.
        let occurrences = cache.entries.iter().filter(|e| e.id == sec_id).count();
        assert_eq!(occurrences, 1);
    }
}
