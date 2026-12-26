/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Reusable rendered-prompt prefix handles for incremental multi-turn tokenization.

use serde_json::Value as Json;
use std::ops::Range;

/// Cached rendered prompt prefix enabling delta-only tokenization on chained turns.
#[derive(Clone, Debug)]
pub struct RenderedPrefix {
    pub(super) kind: PrefixKind,
}

#[derive(Clone, Debug)]
pub(super) struct TextCut {
    pub byte_end: usize,
    pub token_end: usize,
    pub last_token_id: u32,
    pub last_token_span: (usize, usize),
    pub after_closing_token: bool,
}

#[derive(Clone, Debug)]
pub(super) enum PrefixKind {
    JinjaText {
        text: String,
        token_ids: Vec<u32>,
        ordinary: Vec<Range<usize>>,
        cuts: Vec<TextCut>,
        /// Sorted `(byte_pos, Option<token_end>)` for every template mark in `text`.
        mark_ends: Vec<(usize, Option<usize>)>,
        has_images: bool,
    },
    JinjaSegments {
        text: String,
        token_ids: Vec<u32>,
        /// Per-segment `(byte_end, token_end, allow_special)`.
        segments: Vec<(usize, usize, bool)>,
        mark_ends: Vec<(usize, Option<usize>)>,
    },
    Deepseek {
        text: String,
        token_ids: Vec<u32>,
        /// Per-special-token `(byte_start, byte_end, token_end_after_special, is_image)`.
        special_cuts: Vec<(usize, usize, usize, bool)>,
        mark_ends: Vec<(usize, Option<usize>)>,
        /// Sorted `((byte_start, byte_end), [tok_start, tok_end])` for pre-expansion
        /// untrusted text spans recorded on this prefix.
        untrusted_span_cache: Vec<((usize, usize), [u32; 2])>,
    },
    Tml {
        preamble_key: String,
        messages: Vec<Json>,
        /// Cumulative `(text_byte_end, token_end, image_count, boundary_count)` after each message.
        message_ends: Vec<(usize, usize, usize, usize)>,
        /// `(message_index, call_id, tool_name)` bindings accumulated while rendering.
        call_bindings: Vec<(usize, String, String)>,
        text: String,
        token_ids: Vec<u32>,
        boundaries: Vec<usize>,
        image_sources: Vec<String>,
        first_turn: usize,
    },
}

impl RenderedPrefix {
    /// Approximate heap bytes retained by this prefix handle.
    pub fn estimated_bytes(&self) -> usize {
        let base = std::mem::size_of::<Self>();
        match &self.kind {
            PrefixKind::JinjaText {
                text,
                token_ids,
                ordinary,
                cuts,
                mark_ends,
                ..
            } => {
                base + text.len()
                    + token_ids.len() * std::mem::size_of::<u32>()
                    + ordinary.len() * std::mem::size_of::<Range<usize>>()
                    + cuts.len() * std::mem::size_of::<TextCut>()
                    + mark_ends.len() * std::mem::size_of::<(usize, Option<usize>)>()
            }
            PrefixKind::JinjaSegments {
                text,
                token_ids,
                segments,
                mark_ends,
            } => {
                base + text.len()
                    + token_ids.len() * std::mem::size_of::<u32>()
                    + segments.len() * std::mem::size_of::<(usize, usize, bool)>()
                    + mark_ends.len() * std::mem::size_of::<(usize, Option<usize>)>()
            }
            PrefixKind::Deepseek {
                text,
                token_ids,
                special_cuts,
                mark_ends,
                untrusted_span_cache,
            } => {
                base + text.len()
                    + token_ids.len() * std::mem::size_of::<u32>()
                    + special_cuts.len() * std::mem::size_of::<(usize, usize, usize, bool)>()
                    + mark_ends.len() * std::mem::size_of::<(usize, Option<usize>)>()
                    + untrusted_span_cache.len()
                        * std::mem::size_of::<((usize, usize), [u32; 2])>()
            }
            PrefixKind::Tml {
                preamble_key,
                messages,
                message_ends,
                call_bindings,
                text,
                token_ids,
                boundaries,
                image_sources,
                ..
            } => {
                let messages_bytes: usize = messages.iter().map(estimate_json_bytes).sum();
                let bindings_bytes: usize = call_bindings
                    .iter()
                    .map(|(_, id, name)| {
                        std::mem::size_of::<(usize, String, String)>() + id.len() + name.len()
                    })
                    .sum();
                let image_bytes: usize = image_sources
                    .iter()
                    .map(|s| std::mem::size_of::<String>() + s.len())
                    .sum();
                base + preamble_key.len()
                    + messages_bytes
                    + message_ends.len() * std::mem::size_of::<(usize, usize, usize, usize)>()
                    + bindings_bytes
                    + text.len()
                    + token_ids.len() * std::mem::size_of::<u32>()
                    + boundaries.len() * std::mem::size_of::<usize>()
                    + image_bytes
            }
        }
    }

    /// Returns the exclusive token end of the final rendered message prior to any
    /// image-placeholder expansion, when that boundary aligns to a token end.
    pub(crate) fn last_message_token_end(&self) -> Option<usize> {
        match &self.kind {
            PrefixKind::JinjaText { mark_ends, .. }
            | PrefixKind::JinjaSegments { mark_ends, .. }
            | PrefixKind::Deepseek { mark_ends, .. } => mark_ends.last().and_then(|&(_, tok)| tok),
            PrefixKind::Tml { message_ends, .. } => message_ends.last().map(|&(_, tok, _, _)| tok),
        }
    }

    /// Returns whether `next` extends this conversation with strictly more message
    /// boundaries while diverging inside this prefix's final message (between its
    /// penultimate and last message boundaries). `min_prev_boundaries` prevents
    /// two-message system-prompt-only overlaps from matching.
    pub(crate) fn trailing_message_mutated(
        &self,
        next: &Self,
        min_prev_boundaries: usize,
    ) -> bool {
        let min_prev = min_prev_boundaries.max(2);
        match (&self.kind, &next.kind) {
            (
                PrefixKind::JinjaText {
                    text: prev_text,
                    mark_ends: prev_marks,
                    ..
                },
                PrefixKind::JinjaText {
                    text: next_text,
                    mark_ends: next_marks,
                    ..
                },
            )
            | (
                PrefixKind::JinjaSegments {
                    text: prev_text,
                    mark_ends: prev_marks,
                    ..
                },
                PrefixKind::JinjaSegments {
                    text: next_text,
                    mark_ends: next_marks,
                    ..
                },
            )
            | (
                PrefixKind::Deepseek {
                    text: prev_text,
                    mark_ends: prev_marks,
                    ..
                },
                PrefixKind::Deepseek {
                    text: next_text,
                    mark_ends: next_marks,
                    ..
                },
            ) => {
                if prev_marks.len() < min_prev || next_marks.len() <= prev_marks.len() {
                    return false;
                }
                let penultimate = prev_marks[prev_marks.len() - 2].0;
                let last = prev_marks[prev_marks.len() - 1].0;
                if penultimate >= last {
                    return false;
                }
                let lcp = longest_common_prefix(next_text.as_bytes(), prev_text.as_bytes());
                lcp >= penultimate && lcp < last
            }
            (
                PrefixKind::Tml {
                    text: prev_text,
                    message_ends: prev_ends,
                    ..
                },
                PrefixKind::Tml {
                    text: next_text,
                    message_ends: next_ends,
                    ..
                },
            ) => {
                if prev_ends.len() < min_prev || next_ends.len() <= prev_ends.len() {
                    return false;
                }
                let penultimate = prev_ends[prev_ends.len() - 2].0;
                let last = prev_ends[prev_ends.len() - 1].0;
                if penultimate >= last {
                    return false;
                }
                let lcp = longest_common_prefix(next_text.as_bytes(), prev_text.as_bytes());
                lcp >= penultimate && lcp < last
            }
            _ => false,
        }
    }
}

pub(super) fn estimate_json_bytes(value: &Json) -> usize {
    match value {
        Json::Null | Json::Bool(_) => 8,
        Json::Number(_) => 16,
        Json::String(s) => std::mem::size_of::<String>() + s.len(),
        Json::Array(items) => {
            std::mem::size_of::<Vec<Json>>() + items.iter().map(estimate_json_bytes).sum::<usize>()
        }
        Json::Object(map) => {
            std::mem::size_of::<serde_json::Map<String, Json>>()
                + map
                    .iter()
                    .map(|(k, v)| std::mem::size_of::<String>() + k.len() + estimate_json_bytes(v))
                    .sum::<usize>()
        }
    }
}

/// Computes `(byte, Option<token_end>)` for every byte mark in `bytes`, including
/// marks at `text_len` that can become interior boundaries when a later turn appends text.
pub(super) fn record_mark_ends(
    bytes: &[usize],
    offsets: &[(usize, usize)],
    text_len: usize,
) -> Vec<(usize, Option<usize>)> {
    if bytes.is_empty() {
        return Vec::new();
    }
    let mut suffix_start = vec![text_len; offsets.len() + 1];
    for i in (0..offsets.len()).rev() {
        suffix_start[i] = suffix_start[i + 1].min(offsets[i].0);
    }
    let mut out = Vec::with_capacity(bytes.len());
    let mut tokens = 0;
    let mut prefix_end = 0;
    for &raw_byte in bytes {
        let byte = raw_byte.min(text_len);
        while tokens < offsets.len() && prefix_end.max(offsets[tokens].1) <= byte {
            prefix_end = prefix_end.max(offsets[tokens].1);
            tokens += 1;
        }
        let end = (tokens > 0 && suffix_start[tokens] >= byte).then_some(tokens);
        if out.last().is_none_or(|(prev, _)| *prev != byte) {
            out.push((byte, end));
        }
    }
    out
}

/// Checks whether `left` and `right` (both sorted, disjoint byte ranges) match identically
/// when clipped to `0..limit`.
pub(super) fn ordinary_prefix_matches(
    left: &[Range<usize>],
    right: &[Range<usize>],
    limit: usize,
) -> bool {
    let left_iter = left
        .iter()
        .take_while(|r| r.start < limit)
        .map(|r| r.start..r.end.min(limit));
    let right_iter = right
        .iter()
        .take_while(|r| r.start < limit)
        .map(|r| r.start..r.end.min(limit));
    left_iter.eq(right_iter)
}

/// Clips and shifts `ordinary` to the suffix starting at `offset`.
pub(super) fn shift_ordinary_suffix(ordinary: &[Range<usize>], offset: usize) -> Vec<Range<usize>> {
    let first = ordinary.partition_point(|r| r.end <= offset);
    ordinary[first..]
        .iter()
        .map(|r| r.start.saturating_sub(offset)..r.end.saturating_sub(offset))
        .collect()
}

/// Returns the length of the longest common byte prefix of `left` and `right`.
pub(super) fn longest_common_prefix(left: &[u8], right: &[u8]) -> usize {
    left.iter()
        .zip(right.iter())
        .position(|(a, b)| a != b)
        .unwrap_or(left.len().min(right.len()))
}

/// Compares two JSON values while requiring identical object key insertion order
/// (relevant when encoders serialize nested tool-call arguments in input key order).
pub(super) fn json_eq_ordered(left: &Json, right: &Json) -> bool {
    match (left, right) {
        (Json::Null, Json::Null) => true,
        (Json::Bool(a), Json::Bool(b)) => a == b,
        (Json::Number(a), Json::Number(b)) => a == b,
        (Json::String(a), Json::String(b)) => a == b,
        (Json::Array(a), Json::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| json_eq_ordered(x, y))
        }
        (Json::Object(a), Json::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .zip(b.iter())
                    .all(|((ak, av), (bk, bv))| ak == bk && json_eq_ordered(av, bv))
        }
        _ => false,
    }
}

/// Appends non-closing template mark boundaries whose containing region had no spelled controls.
pub(super) fn add_clean_mark_cuts(
    cuts: &mut Vec<TextCut>,
    mark_ends: &[(usize, Option<usize>)],
    token_ids: &[u32],
    offsets: &[(usize, usize)],
    dirty_ranges: &[Range<usize>],
) {
    let mut added = false;
    for &(byte, tok) in mark_ends {
        let Some(tok) = tok else { continue };
        if byte == 0 || tok == 0 || tok > token_ids.len() {
            continue;
        }
        if dirty_ranges.iter().any(|r| r.contains(&(tok - 1))) {
            continue;
        }
        if cuts.iter().any(|c| c.byte_end == byte) {
            continue;
        }
        cuts.push(TextCut {
            byte_end: byte,
            token_end: tok,
            last_token_id: token_ids[tok - 1],
            last_token_span: offsets[tok - 1],
            after_closing_token: false,
        });
        added = true;
    }
    if added {
        cuts.sort_by_key(|c| c.byte_end);
    }
}

/// Resolves prefix `byte_boundaries` (`< cut_byte`) from `mark_ends`. Returns `None` if a
/// requested byte mark inside the prefix was not recorded in `mark_ends`.
pub(super) fn resolve_prefix_marks(
    byte_boundaries: &[usize],
    cut_byte: usize,
    cut_tok: usize,
    total_tokens: usize,
    mark_ends: &[(usize, Option<usize>)],
) -> Option<(Vec<usize>, Vec<usize>)> {
    let mut prefix_tokens = Vec::new();
    let mut suffix_bytes = Vec::new();
    for &byte in byte_boundaries {
        if byte < cut_byte {
            let idx = mark_ends.binary_search_by_key(&byte, |(b, _)| *b).ok()?;
            if let Some(tok) = mark_ends[idx].1
                && tok > 0
                && tok < total_tokens
                && prefix_tokens.last() != Some(&tok)
            {
                prefix_tokens.push(tok);
            }
        } else if byte == cut_byte {
            if cut_tok > 0 && cut_tok < total_tokens && prefix_tokens.last() != Some(&cut_tok) {
                prefix_tokens.push(cut_tok);
            }
        } else {
            suffix_bytes.push(byte - cut_byte);
        }
    }
    Some((prefix_tokens, suffix_bytes))
}

/// Maps sorted, disjoint UTF-8 byte spans (relative to `global_byte_base`) to conservative
/// half-open token spans `[tok_start, tok_end)` using exact tokenizer byte offsets.
///
/// A token `t` with offset `(ts, te)` overlaps `(bs, be)` iff `te > ts && te > bs && ts < be`.
/// Handles non-monotonic / shared byte offsets (e.g. byte-level BPE multi-byte characters)
/// via prefix-max-end / suffix-min-start bounds in `O(M + K log M)` time, with `O(1)` fast path
/// when `byte_spans` is empty.
pub(super) fn map_byte_spans_to_token_spans(
    byte_spans: &[(usize, usize)],
    global_byte_base: usize,
    offsets: &[(usize, usize)],
    token_base: usize,
) -> crate::Result<Vec<((usize, usize), [u32; 2])>> {
    if byte_spans.is_empty() {
        return Ok(Vec::new());
    }
    let mut prefix_max_end = Vec::with_capacity(offsets.len() + 1);
    prefix_max_end.push(0usize);
    let mut running_max = 0usize;
    for &(_, te) in offsets {
        running_max = running_max.max(te);
        prefix_max_end.push(running_max);
    }
    let mut suffix_min_start = vec![usize::MAX; offsets.len() + 1];
    for i in (0..offsets.len()).rev() {
        suffix_min_start[i] = suffix_min_start[i + 1].min(offsets[i].0);
    }
    let mut mapped = Vec::with_capacity(byte_spans.len());
    for &(bs, be) in byte_spans {
        let first = prefix_max_end[1..].partition_point(|&m| m <= bs);
        let last = suffix_min_start[..offsets.len()].partition_point(|&m| m < be);
        let mut min_tok: Option<usize> = None;
        let mut max_tok: usize = 0;
        for (t, &(ts, te)) in offsets.get(first..last).unwrap_or(&[]).iter().enumerate() {
            if te > ts && te > bs && ts < be {
                let idx = first + t;
                if min_tok.is_none() {
                    min_tok = Some(idx);
                }
                max_tok = idx;
            }
        }
        if let Some(min_t) = min_tok {
            let tok_start = u32::try_from(token_base + min_t)
                .map_err(|_| super::deepseek::invalid("untrusted token span start exceeds u32"))?;
            let tok_end = u32::try_from(token_base + max_tok + 1)
                .map_err(|_| super::deepseek::invalid("untrusted token span end exceeds u32"))?;
            mapped.push(((global_byte_base + bs, global_byte_base + be), [tok_start, tok_end]));
        }
    }
    Ok(mapped)
}

/// Sorts and merges overlapping or adjacent pre-expansion token spans.
pub(super) fn merge_mapped_token_spans(entries: &[((usize, usize), [u32; 2])]) -> Vec<[u32; 2]> {
    if entries.is_empty() {
        return Vec::new();
    }
    let mut spans: Vec<[u32; 2]> = entries.iter().map(|&(_, span)| span).collect();
    spans.sort_unstable_by_key(|&[s, e]| (s, e));
    let mut merged: Vec<[u32; 2]> = Vec::with_capacity(spans.len());
    for [start, end] in spans {
        if let Some(last) = merged.last_mut()
            && start <= last[1]
        {
            last[1] = last[1].max(end);
        } else {
            merged.push([start, end]);
        }
    }
    merged
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn w1_map_byte_spans_defensive_slice_bound() {
        // Inverted offset `(5, 2)` yields `first = 1 > last = 0` for byte span `(3, 4)`;
        // defensive `offsets.get(first..last).unwrap_or(&[])` must return empty without panicking.
        let inverted = map_byte_spans_to_token_spans(&[(3, 4)], 0, &[(5, 2)], 0).unwrap();
        assert!(inverted.is_empty());

        // Gap between non-contiguous token offsets maps to empty, while overlapping token maps cleanly.
        let offsets = [(0, 2), (6, 9), (9, 12)];
        let mapped = map_byte_spans_to_token_spans(&[(3, 5), (7, 10)], 10, &offsets, 4).unwrap();
        assert_eq!(mapped, vec![((17, 20), [5, 7])]);
    }
}
