/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use blake2::digest::consts::U16;
use blake2::{Blake2b, Digest};

use crate::Result;

pub use flare_selene::{HASH_BLOCK_TOKENS, PrefixKey};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConditioningEvent {
    pub position: u64,
    pub identity: [u8; 32],
}

/// Incremental token and conditioning identity for a single model/recipe.
/// Hash blocks contain 64 tokens independently of physical cache page geometry.
///
/// Events belong to token positions in the appended segment. Events at the same
/// position retain caller order. A boundary at N contains positions less than N;
/// appending conditioning at N cannot change that boundary's digest.
#[derive(Clone, Debug)]
pub struct PrefixHistory {
    identity: [u8; 32],
    boundaries: Vec<PrefixKey>,
    tail: Vec<u32>,
    tail_events: Vec<ConditioningEvent>,
    tokens: Vec<u32>,
    events: Vec<ConditioningEvent>,
}

impl PrefixHistory {
    pub fn new(identity: [u8; 32]) -> Self {
        Self::with_core_parameters(identity, std::iter::empty::<(&str, f32)>())
    }

    pub fn with_core_parameters<'a>(
        identity: [u8; 32],
        parameters: impl IntoIterator<Item = (&'a str, f32)>,
    ) -> Self {
        Self::with_variant_core_parameters_and_salt(identity, "", parameters, None)
    }

    pub fn with_variant_and_core_parameters<'a>(
        identity: [u8; 32],
        graph_variant: &str,
        parameters: impl IntoIterator<Item = (&'a str, f32)>,
    ) -> Self {
        Self::with_variant_core_parameters_and_salt(identity, graph_variant, parameters, None)
    }

    /// Builds a prefix history salted by declared core parameters and an optional
    /// runtime-overlay content digest (SHA-256) for the default graph variant.
    pub fn with_core_parameters_and_salt<'a>(
        identity: [u8; 32],
        parameters: impl IntoIterator<Item = (&'a str, f32)>,
        overlay_digest: Option<[u8; 32]>,
    ) -> Self {
        Self::with_variant_core_parameters_and_salt(identity, "", parameters, overlay_digest)
    }

    /// Builds a prefix history domain-separated by `graph_variant`, declared core
    /// parameters, and an optional runtime-overlay file digest (SHA-256).
    ///
    /// When `graph_variant.is_empty()` and `overlay_digest.is_none()`, the root digest is
    /// bit-identical to legacy v1 [`Self::with_core_parameters`]. When `overlay_digest` is
    /// `Some(digest)`, `"overlay_slot"` is stripped and superseded by the immutable content
    /// digest so distinct overlays are strictly isolated while swapping `--overlay` CLI slot
    /// order across restarts preserves Selene RAM/Disk prefix cache hits.
    pub fn with_variant_core_parameters_and_salt<'a>(
        identity: [u8; 32],
        graph_variant: &str,
        parameters: impl IntoIterator<Item = (&'a str, f32)>,
        overlay_digest: Option<[u8; 32]>,
    ) -> Self {
        let mut hash = Blake2b::<U16>::new();
        if graph_variant.is_empty() {
            hash.update(b"flare-prefix-root-v1\0");
            hash.update(identity);
        } else {
            hash.update(b"flare-prefix-root-variant-v1\0");
            hash.update(identity);
            hash.update((graph_variant.len() as u64).to_le_bytes());
            hash.update(graph_variant.as_bytes());
        }
        for (name, value) in parameters {
            if overlay_digest.is_some() && name == crate::overlay::OVERLAY_SLOT_PARAMETER {
                continue;
            }
            let value = crate::model::contract::canonical_core_parameter(value);
            hash.update((name.len() as u64).to_le_bytes());
            hash.update(name.as_bytes());
            hash.update(value.to_bits().to_le_bytes());
        }
        if let Some(digest) = overlay_digest {
            hash.update(u64::MAX.to_le_bytes());
            hash.update(b"flare-overlay-sha256-v1\0");
            hash.update(digest);
        }
        Self {
            identity,
            boundaries: vec![PrefixKey {
                consumed_tokens: 0,
                digest: hash.finalize().into(),
            }],
            tail: Vec::with_capacity(HASH_BLOCK_TOKENS),
            tail_events: Vec::new(),
            tokens: Vec::new(),
            events: Vec::new(),
        }
    }

    pub fn identity(&self) -> [u8; 32] {
        self.identity
    }

    pub fn token_count(&self) -> u64 {
        self.boundaries.last().unwrap().consumed_tokens + self.tail.len() as u64
    }

    pub fn key_at(&self, consumed_tokens: u64) -> Option<PrefixKey> {
        let end = usize::try_from(consumed_tokens).ok()?;
        if end > self.tokens.len() {
            return None;
        }
        let index = end / HASH_BLOCK_TOKENS;
        let parent = *self.boundaries.get(index)?;
        if end.is_multiple_of(HASH_BLOCK_TOKENS) {
            return Some(parent);
        }
        let start = index * HASH_BLOCK_TOKENS;
        let mut hash = Blake2b::<U16>::new();
        hash.update(b"flare-prefix-tail-v1\0");
        hash.update(self.identity);
        hash.update(parent.digest);
        hash.update(consumed_tokens.to_le_bytes());
        for token in &self.tokens[start..end] {
            hash.update(token.to_le_bytes());
        }
        let first = self.events.partition_point(|e| e.position < start as u64);
        let last = self
            .events
            .partition_point(|e| e.position < consumed_tokens);
        hash.update(((last - first) as u64).to_le_bytes());
        for event in &self.events[first..last] {
            hash.update(event.position.to_le_bytes());
            hash.update(event.identity);
        }
        Some(PrefixKey {
            consumed_tokens,
            digest: hash.finalize().into(),
        })
    }

    pub fn aligned_boundaries(&self) -> &[PrefixKey] {
        &self.boundaries[1..]
    }

    /// Digest of the aligned boundary at or below `consumed_tokens`, which keys
    /// every endpoint inside that hash block in host-store buckets.
    pub fn bucket_at(&self, consumed_tokens: u64) -> Option<[u8; 16]> {
        let aligned = consumed_tokens - consumed_tokens % HASH_BLOCK_TOKENS as u64;
        self.key_at(aligned).map(|key| key.digest)
    }

    pub fn append(&mut self, tokens: &[u32], events: &[ConditioningEvent]) -> Result<()> {
        let start = self.token_count();
        let end = start
            .checked_add(tokens.len() as u64)
            .ok_or("token length overflow")?;
        let mut last_position = start;
        for event in events {
            if event.position < last_position || event.position >= end {
                return Err(
                    "conditioning events must be ordered within the appended token segment".into(),
                );
            }
            last_position = event.position;
        }
        self.tokens.extend_from_slice(tokens);
        self.events.extend_from_slice(events);
        let mut event_index = 0;
        for (index, token) in tokens.iter().enumerate() {
            let position = start + index as u64;
            while event_index < events.len() && events[event_index].position == position {
                self.tail_events.push(events[event_index]);
                event_index += 1;
            }
            self.tail.push(*token);
            if self.tail.len() == HASH_BLOCK_TOKENS {
                let parent = *self.boundaries.last().unwrap();
                let consumed_tokens = parent.consumed_tokens + HASH_BLOCK_TOKENS as u64;
                let mut hash = Blake2b::<U16>::new();
                hash.update(b"flare-prefix-block-v1\0");
                hash.update(self.identity);
                hash.update(parent.digest);
                hash.update(consumed_tokens.to_le_bytes());
                for token in &self.tail {
                    hash.update(token.to_le_bytes());
                }
                hash.update((self.tail_events.len() as u64).to_le_bytes());
                for event in &self.tail_events {
                    hash.update(event.position.to_le_bytes());
                    hash.update(event.identity);
                }
                self.boundaries.push(PrefixKey {
                    consumed_tokens,
                    digest: hash.finalize().into(),
                });
                self.tail.clear();
                self.tail_events.clear();
            }
        }
        Ok(())
    }
}

impl flare_selene::History for PrefixHistory {
    fn token_count(&self) -> u64 {
        PrefixHistory::token_count(self)
    }

    fn key_at(&self, consumed_tokens: u64) -> Option<PrefixKey> {
        PrefixHistory::key_at(self, consumed_tokens)
    }

    fn aligned_boundaries(&self) -> &[PrefixKey] {
        PrefixHistory::aligned_boundaries(self)
    }
}

#[cfg(test)]
mod variant_hash_tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn empty_variant_matches_legacy_root_and_variants_never_collide() {
        let id = [0x5Au8; 32];
        let prompt: Vec<u32> = (1..=160).collect();

        let mut legacy = PrefixHistory::with_core_parameters(id, [("loop_cd_omega", 0.0)]);
        legacy.append(&prompt, &[]).unwrap();

        let mut t1 = PrefixHistory::with_variant_and_core_parameters(id, "", [("loop_cd_omega", 0.0)]);
        t1.append(&prompt, &[]).unwrap();
        assert_eq!(t1.key_at(0), legacy.key_at(0));
        assert_eq!(t1.key_at(64), legacy.key_at(64));
        assert_eq!(t1.key_at(128), legacy.key_at(128));
        assert_eq!(t1.key_at(160), legacy.key_at(160));

        let configs = [
            ("", 0.0f32),
            ("t2", 0.0),
            ("t2", 0.20),
            ("t3", 0.0),
            ("t3", 0.15),
        ];
        let mut histories = Vec::new();
        for (variant, omega) in configs {
            let mut h = PrefixHistory::with_variant_and_core_parameters(
                id,
                variant,
                [("loop_cd_omega", omega)],
            );
            h.append(&prompt, &[]).unwrap();
            histories.push(h);
        }

        for pos in [0u64, 64, 128, 160] {
            let keys: HashSet<[u8; 16]> = histories
                .iter()
                .map(|h| h.key_at(pos).unwrap().digest)
                .collect();
            assert_eq!(
                keys.len(),
                configs.len(),
                "prefix keys collided across variants/core_parameters at pos={pos}"
            );
        }

        // Canonical zero (-0.0 vs +0.0) stays identical within the same variant.
        let mut neg_zero =
            PrefixHistory::with_variant_and_core_parameters(id, "t3", [("loop_cd_omega", -0.0)]);
        neg_zero.append(&prompt, &[]).unwrap();
        assert_eq!(neg_zero.key_at(128), histories[3].key_at(128));
    }

    #[test]
    fn unified_variant_and_overlay_salt_isolates_all_four_endpoints_and_survives_slot_swap() {
        let id = [0x42u8; 32];
        let digest_a = [0x11u8; 32];
        let digest_b = [0x22u8; 32];
        let tokens: Vec<u32> = (10..=170).collect();

        // Legacy v1 root hash stays bit-identical when graph_variant="" and overlay_digest=None.
        let mut legacy = PrefixHistory::with_core_parameters(
            id,
            [("overlay_slot", 0.0), ("loop_cd_omega", 0.0)],
        );
        let mut official = PrefixHistory::with_variant_core_parameters_and_salt(
            id,
            "",
            [("overlay_slot", 0.0), ("loop_cd_omega", 0.0)],
            None,
        );
        legacy.append(&tokens, &[]).unwrap();
        official.append(&tokens, &[]).unwrap();
        assert_eq!(legacy.key_at(0), official.key_at(0));
        assert_eq!(legacy.key_at(128), official.key_at(128));

        // 4 endpoints + loop_cd_omega override on Uncensored-Looped must all be disjoint.
        let mut uncensored_slot1 = PrefixHistory::with_variant_core_parameters_and_salt(
            id,
            "",
            [("overlay_slot", 1.0), ("loop_cd_omega", 0.0)],
            Some(digest_a),
        );
        let mut official_looped = PrefixHistory::with_variant_core_parameters_and_salt(
            id,
            "loop_t3",
            [("overlay_slot", 0.0), ("loop_cd_omega", 0.3)],
            None,
        );
        let mut uncensored_looped_slot1 = PrefixHistory::with_variant_core_parameters_and_salt(
            id,
            "loop_t3",
            [("overlay_slot", 1.0), ("loop_cd_omega", 0.3)],
            Some(digest_a),
        );
        let mut uncensored_looped_omega0 = PrefixHistory::with_variant_core_parameters_and_salt(
            id,
            "loop_t3",
            [("overlay_slot", 1.0), ("loop_cd_omega", 0.0)],
            Some(digest_a),
        );
        let mut overlay_b_base_slot2 = PrefixHistory::with_variant_core_parameters_and_salt(
            id,
            "",
            [("overlay_slot", 2.0), ("loop_cd_omega", 0.0)],
            Some(digest_b),
        );
        let mut overlay_b_looped_slot2 = PrefixHistory::with_variant_core_parameters_and_salt(
            id,
            "loop_t3",
            [("overlay_slot", 2.0), ("loop_cd_omega", 0.3)],
            Some(digest_b),
        );
        for h in [
            &mut uncensored_slot1,
            &mut official_looped,
            &mut uncensored_looped_slot1,
            &mut uncensored_looped_omega0,
            &mut overlay_b_base_slot2,
            &mut overlay_b_looped_slot2,
        ] {
            h.append(&tokens, &[]).unwrap();
        }

        let distinct = [
            &official,
            &uncensored_slot1,
            &official_looped,
            &uncensored_looped_slot1,
            &uncensored_looped_omega0,
            &overlay_b_base_slot2,
            &overlay_b_looped_slot2,
        ];
        for pos in [0u64, 64, 128, 160] {
            let keys: HashSet<[u8; 16]> = distinct
                .iter()
                .map(|h| h.key_at(pos).unwrap().digest)
                .collect();
            assert_eq!(
                keys.len(),
                distinct.len(),
                "prefix key collision across endpoints at pos={pos}"
            );
        }

        // Swapping overlay CLI order (A=slot2, B=slot1) preserves 100% identical keys
        // for BOTH base and looped variants!
        let mut uncensored_slot2 = PrefixHistory::with_variant_core_parameters_and_salt(
            id,
            "",
            [("overlay_slot", 2.0), ("loop_cd_omega", 0.0)],
            Some(digest_a),
        );
        let mut uncensored_looped_slot2 = PrefixHistory::with_variant_core_parameters_and_salt(
            id,
            "loop_t3",
            [("overlay_slot", 2.0), ("loop_cd_omega", 0.3)],
            Some(digest_a),
        );
        let mut overlay_b_base_slot1 = PrefixHistory::with_variant_core_parameters_and_salt(
            id,
            "",
            [("overlay_slot", 1.0), ("loop_cd_omega", 0.0)],
            Some(digest_b),
        );
        let mut overlay_b_looped_slot1 = PrefixHistory::with_variant_core_parameters_and_salt(
            id,
            "loop_t3",
            [("overlay_slot", 1.0), ("loop_cd_omega", 0.3)],
            Some(digest_b),
        );
        for h in [
            &mut uncensored_slot2,
            &mut uncensored_looped_slot2,
            &mut overlay_b_base_slot1,
            &mut overlay_b_looped_slot1,
        ] {
            h.append(&tokens, &[]).unwrap();
        }
        for pos in [0u64, 64, 128, 160] {
            assert_eq!(uncensored_slot1.key_at(pos), uncensored_slot2.key_at(pos));
            assert_eq!(
                uncensored_looped_slot1.key_at(pos),
                uncensored_looped_slot2.key_at(pos)
            );
            assert_eq!(
                overlay_b_base_slot2.key_at(pos),
                overlay_b_base_slot1.key_at(pos)
            );
            assert_eq!(
                overlay_b_looped_slot2.key_at(pos),
                overlay_b_looped_slot1.key_at(pos)
            );
        }
    }
}
