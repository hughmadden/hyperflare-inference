/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use std::sync::LazyLock;

use blake2::digest::consts::{U16, U32};
use blake2::{Blake2b, Digest};

use crate::Result;

pub use flare_selene::{HASH_BLOCK_TOKENS, PrefixKey};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConditioningEvent {
    pub position: u64,
    pub identity: [u8; 32],
}

/// Active weight-overlay and lab-control digests mixed into a request's [`PrefixHistory`]
/// root hash.
///
/// When all fields are `None`, no overlay bytes are mixed in and the root hash remains
/// bit-identical to stock prefix histories.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct OverlayDigest {
    /// Digest of the LoRA adapter loaded in the request's resolved `lora_slot` when
    /// `lora_slot >= 0` and `lora_scale != 0.0`.
    pub lora_slot_digest: Option<[u8; 32]>,
    /// Digest of the active dynamic 4-stream steering/ablation profile (`None` when disabled).
    pub dynamic_steering_digest: Option<[u8; 32]>,
    /// Digest of the LoRA adapter loaded in the request's resolved `span_lora_slot` when
    /// `span_lora_slot >= 0` and `span_lora_scale != 0.0`.
    pub span_lora_slot_digest: Option<[u8; 32]>,
    /// Canonical FP32 bit pattern of `span_lora_scale` when `span_lora_slot` is active.
    pub span_lora_scale_bits: Option<u32>,
    /// SHA-256 digest of the request's canonicalized `untrusted_spans` (`None` when empty).
    ///
    /// Preserved for observability traces (`X-Flare-Trace`) and fanout grouping; prefix-cache
    /// hashing encodes `untrusted_spans` via exact causal toggle [`ConditioningEvent`]s
    /// (`untrusted_span_conditioning_events`) rather than mixing it into the token-0 root hash.
    pub untrusted_spans_digest: Option<[u8; 32]>,
    /// SHA-256 digest of the request's active MoE router logit-bias profile (`None` when disabled).
    pub router_bias_digest: Option<[u8; 32]>,
    /// SHA-256 digest of the active CPU shadow/delta Engram overlay (`None` when disabled).
    pub engram_overlay_digest: Option<[u8; 32]>,
}

impl OverlayDigest {
    pub fn is_empty(self) -> bool {
        self.lora_slot_digest.is_none()
            && self.dynamic_steering_digest.is_none()
            && !self.has_lab_fields()
    }

    pub fn has_lab_fields(self) -> bool {
        self.span_lora_slot_digest.is_some()
            || self.span_lora_scale_bits.is_some()
            || self.untrusted_spans_digest.is_some()
            || self.router_bias_digest.is_some()
            || self.engram_overlay_digest.is_some()
    }

    /// Lab overlay fields that apply request-wide and belong in the token-0 prefix root hash.
    ///
    /// Excludes `untrusted_spans_digest`, which is encoded via exact causal toggle
    /// [`ConditioningEvent`]s (`ENTER@start`, `EXIT@end`) so multi-turn `200k-500k` agentic
    /// prefixes stay cached when new untrusted tool outputs are appended.
    pub fn has_root_lab_fields(self) -> bool {
        self.span_lora_slot_digest.is_some()
            || self.span_lora_scale_bits.is_some()
            || self.router_bias_digest.is_some()
            || self.engram_overlay_digest.is_some()
    }

    pub fn is_empty_for_prefix_root(self) -> bool {
        self.lora_slot_digest.is_none()
            && self.dynamic_steering_digest.is_none()
            && !self.has_root_lab_fields()
    }
}

const PREFIX_BLOCK_DOMAIN: &[u8; 22] = b"flare-prefix-block-v1\0";
const PREFIX_OVERLAY_DOMAIN: &[u8; 24] = b"flare-prefix-overlay-v1\0";
const PREFIX_OVERLAY_V3_DOMAIN: &[u8; 24] = b"flare-prefix-overlay-v3\0";
const UNTRUSTED_SPAN_ENTER_DOMAIN: &[u8; 25] = b"flare-untrusted-enter-v1\0";
const UNTRUSTED_SPAN_EXIT_DOMAIN: &[u8; 24] = b"flare-untrusted-exit-v1\0";

static UNTRUSTED_SPAN_ENTER_IDENTITY: LazyLock<[u8; 32]> = LazyLock::new(|| {
    let mut hash = Blake2b::<U32>::new();
    hash.update(UNTRUSTED_SPAN_ENTER_DOMAIN);
    hash.finalize().into()
});

static UNTRUSTED_SPAN_EXIT_IDENTITY: LazyLock<[u8; 32]> = LazyLock::new(|| {
    let mut hash = Blake2b::<U32>::new();
    hash.update(UNTRUSTED_SPAN_EXIT_DOMAIN);
    hash.finalize().into()
});

#[inline]
fn untrusted_span_enter_identity() -> [u8; 32] {
    *UNTRUSTED_SPAN_ENTER_IDENTITY
}

#[inline]
fn untrusted_span_exit_identity() -> [u8; 32] {
    *UNTRUSTED_SPAN_EXIT_IDENTITY
}

/// Convert `[start, end)` untrusted token intervals into exact causal toggle
/// [`ConditioningEvent`]s (`ENTER` at `start`, `EXIT` at `end` whenever `end < prompt_len`).
///
/// Exact causal bijection across EVERY prefix `[0, k)` for all `0 <= k <= prompt_len`
/// (aligned or non-64-aligned!):
/// - `0` events when `spans` is empty (bit-identical to stock `PrefixHistory`),
/// - `O(|spans|)` events (at most `2` per span, never rounded down to a 64-tok block start,
///   so a new turn's untrusted span starting inside the same 64-tok block as the prior turn's
///   checkpoint preserves `100%` of the prior turn's KV checkpoint!),
/// - Paired with [`PrefixHistory::append_trusted_decode_token`], if a span ends at
///   `end == prompt_len`, an `EXIT` event is automatically emitted on the first decoded token
///   so decode KV can never collide with an extended untrusted span at the same position.
pub fn untrusted_span_conditioning_events(
    spans: &[[u32; 2]],
    prompt_len: usize,
) -> Vec<ConditioningEvent> {
    if spans.is_empty() || prompt_len == 0 {
        return Vec::new();
    }
    let prompt_end = u32::try_from(prompt_len).unwrap_or(u32::MAX);
    let already_canonical = spans
        .first()
        .is_none_or(|&[s, e]| s < e && e <= prompt_end)
        && spans.windows(2).all(|w| {
            w[0][0] < w[0][1] && w[0][1] < w[1][0] && w[1][0] < w[1][1] && w[1][1] <= prompt_end
        });
    let owned;
    let canonical: &[[u32; 2]] = if already_canonical {
        spans
    } else {
        let mut tmp: Vec<[u32; 2]> = spans
            .iter()
            .filter_map(|&[s, e]| {
                let end = e.min(prompt_end);
                (s < end).then_some([s, end])
            })
            .collect();
        tmp.sort_unstable_by_key(|&[s, e]| (s, e));
        let mut merged: Vec<[u32; 2]> = Vec::with_capacity(tmp.len());
        for [s, e] in tmp {
            if let Some(last) = merged.last_mut()
                && s <= last[1]
            {
                last[1] = last[1].max(e);
            } else {
                merged.push([s, e]);
            }
        }
        owned = merged;
        &owned
    };
    if canonical.is_empty() {
        return Vec::new();
    }

    let enter_id = untrusted_span_enter_identity();
    let exit_id = untrusted_span_exit_identity();
    let mut events = Vec::with_capacity(canonical.len() * 2);
    for &[s, e] in canonical {
        events.push(ConditioningEvent {
            position: u64::from(s),
            identity: enter_id,
        });
        if (e as usize) < prompt_len {
            events.push(ConditioningEvent {
                position: u64::from(e),
                identity: exit_id,
            });
        }
    }
    events
}

/// Stably merge sorted base conditioning events (e.g., Vision image patches) with
/// exact causal `untrusted_spans` toggle events in ascending `position` order.
/// Base events precede untrusted toggle events on equal `position`.
pub fn merge_untrusted_span_conditioning(
    base: &[ConditioningEvent],
    spans: &[[u32; 2]],
    prompt_len: usize,
) -> Vec<ConditioningEvent> {
    if spans.is_empty() || prompt_len == 0 {
        return base.to_vec();
    }
    let span_events = untrusted_span_conditioning_events(spans, prompt_len);
    if base.is_empty() {
        return span_events;
    }
    let mut out = Vec::with_capacity(base.len() + span_events.len());
    let (mut i, mut j) = (0usize, 0usize);
    while i < base.len() && j < span_events.len() {
        if base[i].position <= span_events[j].position {
            out.push(base[i]);
            i += 1;
        } else {
            out.push(span_events[j]);
            j += 1;
        }
    }
    out.extend_from_slice(&base[i..]);
    out.extend_from_slice(&span_events[j..]);
    out
}

#[inline]
fn update_tokens_le(hash: &mut Blake2b<U16>, tokens: &[u32]) {
    let mut buf = [0u8; HASH_BLOCK_TOKENS * 4];
    for chunk in tokens.chunks(HASH_BLOCK_TOKENS) {
        for (dst, &token) in buf.chunks_exact_mut(4).zip(chunk) {
            dst.copy_from_slice(&token.to_le_bytes());
        }
        hash.update(&buf[..chunk.len() * 4]);
    }
}

#[inline]
fn prefix_block_base_hasher(identity: [u8; 32]) -> Blake2b<U16> {
    let mut hash = Blake2b::<U16>::new();
    hash.update(PREFIX_BLOCK_DOMAIN);
    hash.update(identity);
    hash
}

#[inline]
fn finalize_prefix_block(
    base_hash: &Blake2b<U16>,
    parent: PrefixKey,
    tokens: &[u32],
    events: &[ConditioningEvent],
) -> PrefixKey {
    debug_assert_eq!(tokens.len(), HASH_BLOCK_TOKENS);
    let consumed_tokens = parent.consumed_tokens + HASH_BLOCK_TOKENS as u64;
    let mut hash = base_hash.clone();
    let mut header = [0u8; 24];
    header[..16].copy_from_slice(&parent.digest);
    header[16..24].copy_from_slice(&consumed_tokens.to_le_bytes());
    hash.update(header);
    update_tokens_le(&mut hash, tokens);
    if events.is_empty() {
        hash.update([0u8; 8]);
    } else {
        hash.update((events.len() as u64).to_le_bytes());
        for event in events {
            hash.update(event.position.to_le_bytes());
            hash.update(event.identity);
        }
    }
    PrefixKey {
        consumed_tokens,
        digest: hash.finalize().into(),
    }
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
    tokens: Vec<u32>,
    events: Vec<ConditioningEvent>,
    in_untrusted_span: bool,
}

impl PrefixHistory {
    pub fn new(identity: [u8; 32]) -> Self {
        Self::with_core_parameters(identity, std::iter::empty::<(&str, f32)>())
    }

    pub fn with_core_parameters<'a>(
        identity: [u8; 32],
        parameters: impl IntoIterator<Item = (&'a str, f32)>,
    ) -> Self {
        Self::with_core_parameters_and_salt(identity, parameters, None)
    }

    pub fn with_core_parameters_and_salt<'a>(
        identity: [u8; 32],
        parameters: impl IntoIterator<Item = (&'a str, f32)>,
        cache_salt: Option<&str>,
    ) -> Self {
        Self::with_core_parameters_salt_and_overlay(identity, parameters, cache_salt, None)
    }

    pub fn with_core_parameters_salt_and_overlay<'a>(
        identity: [u8; 32],
        parameters: impl IntoIterator<Item = (&'a str, f32)>,
        cache_salt: Option<&str>,
        overlay: Option<OverlayDigest>,
    ) -> Self {
        let mut hash = Blake2b::<U16>::new();
        hash.update(b"flare-prefix-root-v1\0");
        hash.update(identity);
        let params: Vec<(&str, f32)> = parameters.into_iter().collect();
        let canonicalize_lora_slot = overlay
            .as_ref()
            .is_some_and(|digest| digest.lora_slot_digest.is_some())
            || params.iter().any(|&(name, value)| {
                name == "lora_scale"
                    && crate::model::contract::canonical_core_parameter(value) == 0.0_f32
            });
        let canonicalize_span_lora_slot = overlay
            .as_ref()
            .is_some_and(|digest| digest.span_lora_slot_digest.is_some())
            || params.iter().any(|&(name, value)| {
                name == "span_lora_scale"
                    && crate::model::contract::canonical_core_parameter(value) == 0.0_f32
            });
        for (name, value) in params {
            let value = if (canonicalize_lora_slot && name == "lora_slot")
                || (canonicalize_span_lora_slot && name == "span_lora_slot")
            {
                -1.0_f32
            } else {
                value
            };
            let value = crate::model::contract::canonical_core_parameter(value);
            hash.update((name.len() as u64).to_le_bytes());
            hash.update(name.as_bytes());
            hash.update(value.to_bits().to_le_bytes());
        }
        if let Some(salt) = cache_salt.filter(|s| !s.is_empty()) {
            hash.update(b"flare-prefix-salt-v1\0");
            hash.update((salt.len() as u64).to_le_bytes());
            hash.update(salt.as_bytes());
        }
        if let Some(overlay) = overlay.filter(|digest| !digest.is_empty_for_prefix_root()) {
            hash.update(PREFIX_OVERLAY_DOMAIN);
            match overlay.lora_slot_digest {
                Some(digest) => {
                    hash.update([1u8]);
                    hash.update(digest);
                }
                None => hash.update([0u8]),
            }
            match overlay.dynamic_steering_digest {
                Some(digest) => {
                    hash.update([1u8]);
                    hash.update(digest);
                }
                None => hash.update([0u8]),
            }
            if overlay.has_root_lab_fields() {
                hash.update(PREFIX_OVERLAY_V3_DOMAIN);
                match overlay.span_lora_slot_digest {
                    Some(digest) => {
                        hash.update([1u8]);
                        hash.update(digest);
                    }
                    None => hash.update([0u8]),
                }
                match overlay.span_lora_scale_bits {
                    Some(bits) => {
                        hash.update([1u8]);
                        hash.update(bits.to_le_bytes());
                    }
                    None => hash.update([0u8]),
                }
                match overlay.router_bias_digest {
                    Some(digest) => {
                        hash.update([1u8]);
                        hash.update(digest);
                    }
                    None => hash.update([0u8]),
                }
                match overlay.engram_overlay_digest {
                    Some(digest) => {
                        hash.update([1u8]);
                        hash.update(digest);
                    }
                    None => hash.update([0u8]),
                }
            }
        }
        Self {
            identity,
            boundaries: vec![PrefixKey {
                consumed_tokens: 0,
                digest: hash.finalize().into(),
            }],
            tokens: Vec::new(),
            events: Vec::new(),
            in_untrusted_span: false,
        }
    }

    pub fn identity(&self) -> [u8; 32] {
        self.identity
    }

    pub fn token_count(&self) -> u64 {
        self.tokens.len() as u64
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
        update_tokens_le(&mut hash, &self.tokens[start..end]);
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

    /// Whether the most recent untrusted-span toggle event in this history is `ENTER`
    /// (meaning an untrusted span extended up to the current end of `self.tokens`).
    /// Tracked incrementally in O(1) so decode loops never hash or scan Vision events.
    #[inline]
    pub fn ends_in_untrusted_span(&self) -> bool {
        self.in_untrusted_span
    }

    /// Append a single trusted decode token, closing any open prompt-end untrusted span
    /// with an `EXIT` event at `position = self.token_count()` so decode KV can never
    /// collide with an extended untrusted span covering the same position.
    pub fn append_trusted_decode_token(&mut self, token: u32) -> Result<()> {
        if self.in_untrusted_span {
            let exit = ConditioningEvent {
                position: self.token_count(),
                identity: untrusted_span_exit_identity(),
            };
            self.append(&[token], &[exit])
        } else {
            self.append(&[token], &[])
        }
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
        if !events.is_empty() {
            let enter_id = untrusted_span_enter_identity();
            let exit_id = untrusted_span_exit_identity();
            for event in events {
                if event.identity == enter_id {
                    self.in_untrusted_span = true;
                } else if event.identity == exit_id {
                    self.in_untrusted_span = false;
                }
            }
        }
        self.tokens.extend_from_slice(tokens);
        self.events.extend_from_slice(events);
        let already_hashed = self.boundaries.len() - 1;
        let target_blocks = self.tokens.len() / HASH_BLOCK_TOKENS;
        if target_blocks > already_hashed {
            self.boundaries.reserve(target_blocks - already_hashed);
            let base_hash = prefix_block_base_hasher(self.identity);
            let mut parent = *self.boundaries.last().unwrap();
            let mut event_index = if self.events.is_empty() || already_hashed == 0 {
                0
            } else {
                let start_pos = (already_hashed * HASH_BLOCK_TOKENS) as u64;
                self.events.partition_point(|e| e.position < start_pos)
            };
            for block_idx in already_hashed..target_blocks {
                let tok_start = block_idx * HASH_BLOCK_TOKENS;
                let block_end_pos = ((block_idx + 1) * HASH_BLOCK_TOKENS) as u64;
                let ev_start = event_index;
                while event_index < self.events.len()
                    && self.events[event_index].position < block_end_pos
                {
                    event_index += 1;
                }
                let boundary = finalize_prefix_block(
                    &base_hash,
                    parent,
                    &self.tokens[tok_start..tok_start + HASH_BLOCK_TOKENS],
                    &self.events[ev_start..event_index],
                );
                self.boundaries.push(boundary);
                parent = boundary;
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
mod tests {
    use super::*;

    #[test]
    fn prefix_history_cache_salt_isolates_root_and_blocks() {
        let identity = [7u8; 32];
        let tokens: Vec<u32> = (1..=(HASH_BLOCK_TOKENS as u32 * 2)).collect();

        let mut unsalted = PrefixHistory::with_core_parameters(identity, []);
        unsalted.append(&tokens, &[]).unwrap();

        let mut none_salt = PrefixHistory::with_core_parameters_and_salt(identity, [], None);
        none_salt.append(&tokens, &[]).unwrap();

        let mut empty_salt = PrefixHistory::with_core_parameters_and_salt(identity, [], Some(""));
        empty_salt.append(&tokens, &[]).unwrap();

        let mut salt_a1 = PrefixHistory::with_core_parameters_and_salt(identity, [], Some("cold-1"));
        salt_a1.append(&tokens, &[]).unwrap();

        let mut salt_a2 = PrefixHistory::with_core_parameters_and_salt(identity, [], Some("cold-1"));
        salt_a2.append(&tokens, &[]).unwrap();

        let mut salt_b = PrefixHistory::with_core_parameters_and_salt(identity, [], Some("cold-2"));
        salt_b.append(&tokens, &[]).unwrap();

        assert_eq!(unsalted.aligned_boundaries(), none_salt.aligned_boundaries());
        assert_eq!(unsalted.aligned_boundaries(), empty_salt.aligned_boundaries());
        assert_eq!(salt_a1.aligned_boundaries(), salt_a2.aligned_boundaries());
        assert_ne!(unsalted.aligned_boundaries()[0], salt_a1.aligned_boundaries()[0]);
        assert_ne!(salt_a1.aligned_boundaries()[0], salt_b.aligned_boundaries()[0]);
        assert_ne!(
            salt_a1.key_at(HASH_BLOCK_TOKENS as u64),
            salt_b.key_at(HASH_BLOCK_TOKENS as u64)
        );
        assert_ne!(
            unsalted.key_at(HASH_BLOCK_TOKENS as u64),
            salt_a1.key_at(HASH_BLOCK_TOKENS as u64)
        );
    }

    fn reference_prefix_block(
        identity: [u8; 32],
        parent: PrefixKey,
        tokens: &[u32],
        events: &[ConditioningEvent],
    ) -> PrefixKey {
        assert_eq!(tokens.len(), HASH_BLOCK_TOKENS);
        let consumed_tokens = parent.consumed_tokens + HASH_BLOCK_TOKENS as u64;
        let mut hash = Blake2b::<U16>::new();
        hash.update(b"flare-prefix-block-v1\0");
        hash.update(identity);
        hash.update(parent.digest);
        hash.update(consumed_tokens.to_le_bytes());
        for token in tokens {
            hash.update(token.to_le_bytes());
        }
        hash.update((events.len() as u64).to_le_bytes());
        for event in events {
            hash.update(event.position.to_le_bytes());
            hash.update(event.identity);
        }
        PrefixKey {
            consumed_tokens,
            digest: hash.finalize().into(),
        }
    }

    fn reference_prefix_tail(
        identity: [u8; 32],
        parent: PrefixKey,
        consumed_tokens: u64,
        tokens: &[u32],
        events: &[ConditioningEvent],
    ) -> PrefixKey {
        let mut hash = Blake2b::<U16>::new();
        hash.update(b"flare-prefix-tail-v1\0");
        hash.update(identity);
        hash.update(parent.digest);
        hash.update(consumed_tokens.to_le_bytes());
        for token in tokens {
            hash.update(token.to_le_bytes());
        }
        hash.update((events.len() as u64).to_le_bytes());
        for event in events {
            hash.update(event.position.to_le_bytes());
            hash.update(event.identity);
        }
        PrefixKey {
            consumed_tokens,
            digest: hash.finalize().into(),
        }
    }

    #[test]
    fn preseeded_hasher_and_batched_tokens_bit_exact_with_reference() {
        let identity: [u8; 32] =
            std::array::from_fn(|i| (i as u8).wrapping_mul(37).wrapping_add(11));
        let num_blocks = 2048;
        let total_tokens = num_blocks * HASH_BLOCK_TOKENS + 19;
        let tokens: Vec<u32> = (0..total_tokens)
            .map(|i| ((i as u32).wrapping_mul(2654435761)) ^ 0xA5A5_5A5A)
            .collect();

        let mut history = PrefixHistory::new(identity);
        history.append(&tokens, &[]).unwrap();

        let mut parent = history.key_at(0).unwrap();
        let aligned = history.aligned_boundaries();
        assert_eq!(aligned.len(), num_blocks);
        for (block_idx, &actual) in aligned.iter().enumerate() {
            let start = block_idx * HASH_BLOCK_TOKENS;
            let expected = reference_prefix_block(
                identity,
                parent,
                &tokens[start..start + HASH_BLOCK_TOKENS],
                &[],
            );
            assert_eq!(
                actual, expected,
                "block {block_idx} digest diverged from reference Blake2b<U16>"
            );
            parent = expected;
        }
        let expected_tail = reference_prefix_tail(
            identity,
            parent,
            total_tokens as u64,
            &tokens[num_blocks * HASH_BLOCK_TOKENS..],
            &[],
        );
        assert_eq!(history.key_at(total_tokens as u64), Some(expected_tail));

        let events = vec![
            ConditioningEvent {
                position: 0,
                identity: [0x11; 32],
            },
            ConditioningEvent {
                position: 64,
                identity: [0x22; 32],
            },
            ConditioningEvent {
                position: 64,
                identity: [0x23; 32],
            },
            ConditioningEvent {
                position: 191,
                identity: [0x33; 32],
            },
            ConditioningEvent {
                position: 325,
                identity: [0x44; 32],
            },
        ];
        let mut whole = PrefixHistory::new(identity);
        whole.append(&tokens[..330], &events).unwrap();

        let mut piecewise = PrefixHistory::new(identity);
        piecewise.append(&tokens[..17], &events[..1]).unwrap();
        piecewise.append(&tokens[17..135], &events[1..3]).unwrap();
        piecewise.append(&tokens[135..200], &events[3..4]).unwrap();
        piecewise.append(&tokens[200..330], &events[4..]).unwrap();
        assert_eq!(piecewise.aligned_boundaries(), whole.aligned_boundaries());
        assert_eq!(piecewise.key_at(320), whole.key_at(320));
        assert_eq!(piecewise.key_at(330), whole.key_at(330));
    }

    #[test]
    fn prefix_history_overlay_digest_preserves_stock_and_isolates_adapters_scales_and_steering() {
        let identity = [13u8; 32];
        let tokens: Vec<u32> = (1..=(HASH_BLOCK_TOKENS as u32 * 2)).collect();
        let stock_params = [("lora_slot", -1.0_f32), ("lora_scale", 0.0_f32)];

        let mut stock_baseline =
            PrefixHistory::with_core_parameters_and_salt(identity, stock_params, None);
        stock_baseline.append(&tokens, &[]).unwrap();

        let mut stock_none_overlay = PrefixHistory::with_core_parameters_salt_and_overlay(
            identity,
            stock_params,
            None,
            None,
        );
        stock_none_overlay.append(&tokens, &[]).unwrap();

        let mut stock_empty_overlay = PrefixHistory::with_core_parameters_salt_and_overlay(
            identity,
            stock_params,
            None,
            Some(OverlayDigest::default()),
        );
        stock_empty_overlay.append(&tokens, &[]).unwrap();

        // Stock hashes are 100% bit-identical when no overlay or dynamic steering is active.
        assert_eq!(
            stock_baseline.aligned_boundaries(),
            stock_none_overlay.aligned_boundaries()
        );
        assert_eq!(
            stock_baseline.aligned_boundaries(),
            stock_empty_overlay.aligned_boundaries()
        );
        assert_eq!(stock_baseline.key_at(0), stock_empty_overlay.key_at(0));

        // Recycled slot 0 with two distinct adapters (A vs B) at the same scale produces distinct keys.
        let slot0_scale1 = [("lora_slot", 0.0_f32), ("lora_scale", 1.0_f32)];
        let mut adapter_a = PrefixHistory::with_core_parameters_salt_and_overlay(
            identity,
            slot0_scale1,
            None,
            Some(OverlayDigest {
                lora_slot_digest: Some([0xAA; 32]),
                ..Default::default()
            }),
        );
        adapter_a.append(&tokens, &[]).unwrap();

        let mut adapter_b = PrefixHistory::with_core_parameters_salt_and_overlay(
            identity,
            slot0_scale1,
            None,
            Some(OverlayDigest {
                lora_slot_digest: Some([0xBB; 32]),
                ..Default::default()
            }),
        );
        adapter_b.append(&tokens, &[]).unwrap();

        assert_ne!(adapter_a.key_at(0), adapter_b.key_at(0));
        assert_ne!(adapter_a.aligned_boundaries(), adapter_b.aligned_boundaries());
        assert_ne!(adapter_a.aligned_boundaries(), stock_baseline.aligned_boundaries());

        // Same adapter digest loaded into a different GPU slot (slot 1 vs slot 0) at the same scale
        // produces the EXACT same prefix keys (content-addressed, slot-independent KV & NVMe reuse).
        let mut adapter_a_slot1 = PrefixHistory::with_core_parameters_salt_and_overlay(
            identity,
            [("lora_slot", 1.0_f32), ("lora_scale", 1.0_f32)],
            None,
            Some(OverlayDigest {
                lora_slot_digest: Some([0xAA; 32]),
                ..Default::default()
            }),
        );
        adapter_a_slot1.append(&tokens, &[]).unwrap();
        assert_eq!(adapter_a.key_at(0), adapter_a_slot1.key_at(0));
        assert_eq!(adapter_a.aligned_boundaries(), adapter_a_slot1.aligned_boundaries());

        // Zero-scale LoRA requests (scale == 0.0 / -0.0, lora_slot_digest = None) share Stock's
        // prefix keys regardless of physical slot index (0-ULP Stock parity).
        for slot in [0.0_f32, 1.0_f32] {
            for scale in [0.0_f32, -0.0_f32] {
                let mut zero_scale = PrefixHistory::with_core_parameters_salt_and_overlay(
                    identity,
                    [("lora_slot", slot), ("lora_scale", scale)],
                    None,
                    Some(OverlayDigest::default()),
                );
                zero_scale.append(&tokens, &[]).unwrap();
                assert_eq!(stock_baseline.key_at(0), zero_scale.key_at(0));
                assert_eq!(stock_baseline.aligned_boundaries(), zero_scale.aligned_boundaries());
            }
        }

        // Different lora_scale on the same adapter produces distinct keys.
        let mut adapter_a_half = PrefixHistory::with_core_parameters_salt_and_overlay(
            identity,
            [("lora_slot", 0.0_f32), ("lora_scale", 0.5_f32)],
            None,
            Some(OverlayDigest {
                lora_slot_digest: Some([0xAA; 32]),
                ..Default::default()
            }),
        );
        adapter_a_half.append(&tokens, &[]).unwrap();
        assert_ne!(adapter_a.aligned_boundaries(), adapter_a_half.aligned_boundaries());

        // Dynamic steering isolates both Stock and LoRA requests and differs by steering config.
        let mut stock_steered_1 = PrefixHistory::with_core_parameters_salt_and_overlay(
            identity,
            stock_params,
            None,
            Some(OverlayDigest {
                dynamic_steering_digest: Some([0x11; 32]),
                ..Default::default()
            }),
        );
        stock_steered_1.append(&tokens, &[]).unwrap();

        let mut stock_steered_2 = PrefixHistory::with_core_parameters_salt_and_overlay(
            identity,
            stock_params,
            None,
            Some(OverlayDigest {
                dynamic_steering_digest: Some([0x22; 32]),
                ..Default::default()
            }),
        );
        stock_steered_2.append(&tokens, &[]).unwrap();

        assert_ne!(stock_baseline.aligned_boundaries(), stock_steered_1.aligned_boundaries());
        assert_ne!(stock_steered_1.aligned_boundaries(), stock_steered_2.aligned_boundaries());

        let mut lora_plus_steer = PrefixHistory::with_core_parameters_salt_and_overlay(
            identity,
            slot0_scale1,
            None,
            Some(OverlayDigest {
                lora_slot_digest: Some([0xAA; 32]),
                dynamic_steering_digest: Some([0x11; 32]),
                ..Default::default()
            }),
        );
        lora_plus_steer.append(&tokens, &[]).unwrap();
        assert_ne!(adapter_a.aligned_boundaries(), lora_plus_steer.aligned_boundaries());
        assert_ne!(stock_steered_1.aligned_boundaries(), lora_plus_steer.aligned_boundaries());
    }

    #[test]
    fn prefix_history_lab_overlay_fields_isolate_every_dimension_with_stock_parity() {
        let identity = [19u8; 32];
        let tokens: Vec<u32> = (1..=(HASH_BLOCK_TOKENS as u32 * 2)).collect();
        let make = |overlay: OverlayDigest, spans: &[[u32; 2]]| {
            let mut h = PrefixHistory::with_core_parameters_salt_and_overlay(
                identity,
                [],
                None,
                Some(overlay),
            );
            let ev = untrusted_span_conditioning_events(spans, tokens.len());
            h.append(&tokens, &ev).unwrap();
            h.aligned_boundaries().to_vec()
        };

        let mut baseline = PrefixHistory::with_core_parameters_and_salt(identity, [], None);
        baseline.append(&tokens, &[]).unwrap();
        let stock = make(OverlayDigest::default(), &[]);
        assert_eq!(stock, baseline.aligned_boundaries());

        // `untrusted_spans_digest` alone does NOT alter token-0 root hash when no spans are
        // present in the prefix; position-scoped ConditioningEvents isolate each span layout.
        assert_eq!(
            make(
                OverlayDigest {
                    untrusted_spans_digest: Some([0x33; 32]),
                    ..Default::default()
                },
                &[]
            ),
            stock
        );

        let variants = [
            stock,
            make(
                OverlayDigest {
                    span_lora_slot_digest: Some([0x11; 32]),
                    span_lora_scale_bits: Some(1.0_f32.to_bits()),
                    ..Default::default()
                },
                &[],
            ),
            make(
                OverlayDigest {
                    span_lora_slot_digest: Some([0x11; 32]),
                    span_lora_scale_bits: Some(0.5_f32.to_bits()),
                    ..Default::default()
                },
                &[],
            ),
            make(
                OverlayDigest {
                    span_lora_slot_digest: Some([0x22; 32]),
                    span_lora_scale_bits: Some(1.0_f32.to_bits()),
                    ..Default::default()
                },
                &[],
            ),
            make(
                OverlayDigest {
                    untrusted_spans_digest: Some([0x33; 32]),
                    ..Default::default()
                },
                &[[10, 30]],
            ),
            make(
                OverlayDigest {
                    untrusted_spans_digest: Some([0x34; 32]),
                    ..Default::default()
                },
                &[[10, 31]],
            ),
            make(
                OverlayDigest {
                    router_bias_digest: Some([0x44; 32]),
                    ..Default::default()
                },
                &[],
            ),
            make(
                OverlayDigest {
                    router_bias_digest: Some([0x45; 32]),
                    ..Default::default()
                },
                &[],
            ),
            make(
                OverlayDigest {
                    engram_overlay_digest: Some([0x55; 32]),
                    ..Default::default()
                },
                &[],
            ),
            make(
                OverlayDigest {
                    engram_overlay_digest: Some([0x56; 32]),
                    ..Default::default()
                },
                &[],
            ),
            make(
                OverlayDigest {
                    span_lora_slot_digest: Some([0x11; 32]),
                    span_lora_scale_bits: Some(1.0_f32.to_bits()),
                    untrusted_spans_digest: Some([0x33; 32]),
                    router_bias_digest: Some([0x44; 32]),
                    engram_overlay_digest: Some([0x55; 32]),
                    ..Default::default()
                },
                &[[10, 30]],
            ),
        ];
        for i in 0..variants.len() {
            for j in (i + 1)..variants.len() {
                assert_ne!(
                    variants[i], variants[j],
                    "overlay variants {i} and {j} must not collide in PrefixHistory"
                );
            }
        }
    }

    #[test]
    fn prefix_history_span_lora_slot_independence_and_zero_scale_stock_parity() {
        let identity = [23u8; 32];
        let tokens: Vec<u32> = (1..=(HASH_BLOCK_TOKENS as u32 * 2)).collect();
        let stock_params = [
            ("lora_slot", -1.0_f32),
            ("lora_scale", 0.0_f32),
            ("span_lora_slot", -1.0_f32),
            ("span_lora_scale", 0.0_f32),
        ];

        let mut stock_baseline =
            PrefixHistory::with_core_parameters_and_salt(identity, stock_params, None);
        stock_baseline.append(&tokens, &[]).unwrap();

        // Zero-scale span LoRA requests share Stock prefix keys regardless of physical slot index.
        for slot in [0.0_f32, 1.0_f32, 3.0_f32] {
            for scale in [0.0_f32, -0.0_f32] {
                let mut zero_span = PrefixHistory::with_core_parameters_salt_and_overlay(
                    identity,
                    [
                        ("lora_slot", -1.0_f32),
                        ("lora_scale", 0.0_f32),
                        ("span_lora_slot", slot),
                        ("span_lora_scale", scale),
                    ],
                    None,
                    Some(OverlayDigest::default()),
                );
                zero_span.append(&tokens, &[]).unwrap();
                assert_eq!(stock_baseline.key_at(0), zero_span.key_at(0));
                assert_eq!(
                    stock_baseline.aligned_boundaries(),
                    zero_span.aligned_boundaries()
                );
            }
        }

        // Same span adapter digest across physical slots (0 vs 1 vs 3) at identical scale
        // produces identical content-addressed prefix keys.
        let make_span = |slot: f32, scale: f32, digest: [u8; 32]| {
            let mut h = PrefixHistory::with_core_parameters_salt_and_overlay(
                identity,
                [
                    ("lora_slot", -1.0_f32),
                    ("lora_scale", 0.0_f32),
                    ("span_lora_slot", slot),
                    ("span_lora_scale", scale),
                ],
                None,
                Some(OverlayDigest {
                    span_lora_slot_digest: Some(digest),
                    span_lora_scale_bits: Some(
                        crate::model::contract::canonical_core_parameter(scale).to_bits(),
                    ),
                    untrusted_spans_digest: Some([0x33; 32]),
                    ..Default::default()
                }),
            );
            h.append(&tokens, &[]).unwrap();
            h
        };

        let span_a_slot0 = make_span(0.0, 1.0, [0xAA; 32]);
        let span_a_slot1 = make_span(1.0, 1.0, [0xAA; 32]);
        let span_a_slot3 = make_span(3.0, 1.0, [0xAA; 32]);
        assert_eq!(span_a_slot0.key_at(0), span_a_slot1.key_at(0));
        assert_eq!(span_a_slot0.aligned_boundaries(), span_a_slot1.aligned_boundaries());
        assert_eq!(span_a_slot0.aligned_boundaries(), span_a_slot3.aligned_boundaries());
        assert_ne!(
            span_a_slot0.aligned_boundaries(),
            stock_baseline.aligned_boundaries()
        );

        // Recycled slot with a different span adapter digest or different scale stays isolated.
        let span_b_slot0 = make_span(0.0, 1.0, [0xBB; 32]);
        let span_a_half = make_span(0.0, 0.5, [0xAA; 32]);
        assert_ne!(span_a_slot0.aligned_boundaries(), span_b_slot0.aligned_boundaries());
        assert_ne!(span_a_slot0.aligned_boundaries(), span_a_half.aligned_boundaries());

        // Joint lora_slot + span_lora_slot move across slots preserves exact prefix keys while
        // swapping which adapter binds to which role remains isolated.
        let make_joint = |l_slot: f32, s_slot: f32, l_dig: [u8; 32], s_dig: [u8; 32]| {
            let mut h = PrefixHistory::with_core_parameters_salt_and_overlay(
                identity,
                [
                    ("lora_slot", l_slot),
                    ("lora_scale", 1.0_f32),
                    ("span_lora_slot", s_slot),
                    ("span_lora_scale", 0.75_f32),
                ],
                None,
                Some(OverlayDigest {
                    lora_slot_digest: Some(l_dig),
                    span_lora_slot_digest: Some(s_dig),
                    span_lora_scale_bits: Some(0.75_f32.to_bits()),
                    untrusted_spans_digest: Some([0x33; 32]),
                    ..Default::default()
                }),
            );
            h.append(&tokens, &[]).unwrap();
            h
        };
        let joint_0_1 = make_joint(0.0, 1.0, [0xAA; 32], [0xBB; 32]);
        let joint_2_3 = make_joint(2.0, 3.0, [0xAA; 32], [0xBB; 32]);
        let joint_swapped = make_joint(0.0, 1.0, [0xBB; 32], [0xAA; 32]);
        assert_eq!(joint_0_1.key_at(0), joint_2_3.key_at(0));
        assert_eq!(joint_0_1.aligned_boundaries(), joint_2_3.aligned_boundaries());
        assert_ne!(joint_0_1.aligned_boundaries(), joint_swapped.aligned_boundaries());
    }

    #[test]
    fn untrusted_span_conditioning_preserves_multiturn_prefixes_and_isolates_trust_flips() {
        let identity = [29u8; 32];
        let total_blocks = 8usize;
        let tokens: Vec<u32> = (100..(100 + (total_blocks * HASH_BLOCK_TOKENS) as u32)).collect();
        let params = [("span_lora_slot", 1.0_f32), ("span_lora_scale", 1.0_f32)];
        let make_overlay = |tag: Option<u8>| OverlayDigest {
            span_lora_slot_digest: Some([0xAB; 32]),
            span_lora_scale_bits: Some(1.0_f32.to_bits()),
            untrusted_spans_digest: tag.map(|b| [b; 32]),
            ..Default::default()
        };

        // Turn 1: non-64-aligned checkpoint at 198 tokens (inside block 3 = [192, 256)), zero spans!
        let mut t1 = PrefixHistory::with_core_parameters_salt_and_overlay(
            identity,
            params,
            None,
            Some(make_overlay(None)),
        );
        t1.append(&tokens[..198], &[]).unwrap();

        // Turn 2: same 198-tok prefix + new untrusted tool output starting INSIDE THE SAME
        // 64-tok block 3 at [210, 270) (simulating real non-aligned multi-turn chat checkpoints!).
        let t2_spans = [[210u32, 270u32]];
        let mut t2 = PrefixHistory::with_core_parameters_salt_and_overlay(
            identity,
            params,
            None,
            Some(make_overlay(Some(0x22))),
        );
        t2.append(&tokens[..320], &untrusted_span_conditioning_events(&t2_spans, 320))
            .unwrap();

        // Turn 3: same Turn 2 prefix (non-aligned checkpoint at 310 inside block 4) + second
        // untrusted tool output starting INSIDE THE SAME block 4 at [316, 460)!
        let t3_spans = [[210u32, 270u32], [316u32, 460u32]];
        let mut t3 = PrefixHistory::with_core_parameters_salt_and_overlay(
            identity,
            params,
            None,
            Some(make_overlay(Some(0x33))),
        );
        t3.append(&tokens[..512], &untrusted_span_conditioning_events(&t3_spans, 512))
            .unwrap();

        // 1. Exact non-aligned Turn 1 checkpoint (198) hits 100% in Turn 2 and Turn 3!
        assert_eq!(t1.aligned_boundaries(), &t2.aligned_boundaries()[..3]);
        assert_eq!(t1.key_at(198), t2.key_at(198));
        assert_eq!(t1.key_at(198), t3.key_at(198));
        // 2. Exact non-aligned Turn 2 checkpoint (310) hits 100% in Turn 3 even when Turn 3's
        // new untrusted span starts 6 tokens later inside the exact same 64-tok block!
        assert_eq!(t2.aligned_boundaries()[..4], t3.aligned_boundaries()[..4]);
        assert_eq!(t2.key_at(310), t3.key_at(310));

        // 3. Trusted continuation at [198..320) MUST NOT collide with Turn 2's untrusted [210..270)!
        let mut t2_trusted = PrefixHistory::with_core_parameters_salt_and_overlay(
            identity,
            params,
            None,
            Some(make_overlay(None)),
        );
        t2_trusted.append(&tokens[..320], &[]).unwrap();
        assert_eq!(t2_trusted.key_at(198), t2.key_at(198));
        assert_ne!(t2_trusted.aligned_boundaries()[3], t2.aligned_boundaries()[3]);
        assert_ne!(t2_trusted.aligned_boundaries()[4], t2.aligned_boundaries()[4]);

        // 4. Single-token span boundary flip ([210, 270) vs [210, 271)) shares blocks 0..3 and
        // diverges immediately at block 4 (tokens 256..320).
        let mut t2_flip = PrefixHistory::with_core_parameters_salt_and_overlay(
            identity,
            params,
            None,
            Some(make_overlay(Some(0x23))),
        );
        t2_flip
            .append(&tokens[..320], &untrusted_span_conditioning_events(&[[210, 271]], 320))
            .unwrap();
        assert_eq!(t2.aligned_boundaries()[..4], t2_flip.aligned_boundaries()[..4]);
        assert_ne!(t2.aligned_boundaries()[4], t2_flip.aligned_boundaries()[4]);

        // 5. Decode-after-prompt-end-span zero-collision:
        // Req A: prompt_len=100, span=[64, 100], then decodes tokens 100..128 via append_trusted_decode_token.
        // Req B: prompt_len=128, span=[64, 120] (untrusted extends into 100..120) -> MUST NOT collide past 100!
        // Req C: prompt_len=128, span=[64, 100] (Turn 2 replay of Req A+decode) -> MUST hit 100% at 128!
        let mut req_a = PrefixHistory::with_core_parameters_salt_and_overlay(
            identity,
            params,
            None,
            Some(make_overlay(Some(0xA1))),
        );
        req_a
            .append(&tokens[..100], &untrusted_span_conditioning_events(&[[64, 100]], 100))
            .unwrap();
        assert!(req_a.ends_in_untrusted_span());
        for &tok in &tokens[100..128] {
            req_a.append_trusted_decode_token(tok).unwrap();
        }
        assert!(!req_a.ends_in_untrusted_span());

        let mut req_b = PrefixHistory::with_core_parameters_salt_and_overlay(
            identity,
            params,
            None,
            Some(make_overlay(Some(0xB1))),
        );
        req_b
            .append(&tokens[..128], &untrusted_span_conditioning_events(&[[64, 120]], 128))
            .unwrap();

        let mut req_c = PrefixHistory::with_core_parameters_salt_and_overlay(
            identity,
            params,
            None,
            Some(make_overlay(Some(0xC1))),
        );
        req_c
            .append(&tokens[..128], &untrusted_span_conditioning_events(&[[64, 100]], 128))
            .unwrap();

        assert_eq!(req_a.key_at(100), req_b.key_at(100));
        assert_ne!(req_a.key_at(101), req_b.key_at(101));
        assert_ne!(req_a.aligned_boundaries()[1], req_b.aligned_boundaries()[1]);
        assert_eq!(req_a.aligned_boundaries(), req_c.aligned_boundaries());
        assert_eq!(req_a.key_at(100), req_c.key_at(100));

        // 6. Vision image ConditioningEvent + untrusted span at identical position (pos=64)
        // merges monotonically and isolates untrusted image from clean image.
        let vision_ev = vec![ConditioningEvent {
            position: 64,
            identity: [0xEE; 32],
        }];
        let merged_img_untrusted = merge_untrusted_span_conditioning(&vision_ev, &[[64, 110]], 128);
        assert_eq!(merged_img_untrusted.len(), 3);
        assert_eq!(merged_img_untrusted[0].position, 64);
        assert_eq!(merged_img_untrusted[0].identity, [0xEE; 32]);
        assert_eq!(merged_img_untrusted[1].position, 64);
        assert_eq!(merged_img_untrusted[2].position, 110);
        let mut h_img_clean = PrefixHistory::with_core_parameters_salt_and_overlay(
            identity,
            params,
            None,
            Some(make_overlay(None)),
        );
        h_img_clean.append(&tokens[..128], &vision_ev).unwrap();
        let mut h_img_untrusted = PrefixHistory::with_core_parameters_salt_and_overlay(
            identity,
            params,
            None,
            Some(make_overlay(Some(0x77))),
        );
        h_img_untrusted
            .append(&tokens[..128], &merged_img_untrusted)
            .unwrap();
        assert_eq!(
            h_img_clean.aligned_boundaries()[0],
            h_img_untrusted.aligned_boundaries()[0]
        );
        assert_ne!(
            h_img_clean.aligned_boundaries()[1],
            h_img_untrusted.aligned_boundaries()[1]
        );

        // 7. Defensive normalization: unsorted/adjacent/overlapping spans equal canonical spans.
        assert_eq!(
            untrusted_span_conditioning_events(&[[130, 150], [64, 80], [80, 100], [70, 90]], 200),
            untrusted_span_conditioning_events(&[[64, 100], [130, 150]], 200)
        );
    }
}
