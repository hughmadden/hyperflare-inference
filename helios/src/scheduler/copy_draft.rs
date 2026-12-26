/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Deterministic host-side 4-gram copy drafting over prompt and prediction tokens.

pub type GraphGeometry = super::GraphGeometry;

pub const COPY_GRAM: usize = 4;
pub const COPY_CHAIN_LIMIT: usize = 256;
pub const COPY_TAIL_CAPACITY: usize = 64;
pub const COPY_TAIL_COMPACT_LIMIT: usize = 4096;
pub const COPY_DEFAULT_MIN_MATCH: usize = 8;
pub const COPY_DEFAULT_WIDE_MIN_MATCH: usize = 16;
pub const COPY_DEFAULT_INITIAL_WIDTH: usize = 15;
pub const COPY_MIN_HASH_BUCKETS: usize = 1024;
pub const COPY_MAX_HASH_BUCKETS: usize = 1 << 22;
pub const COPY_MAX_INDEX_TOKENS: usize = 1 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CopyGraphSpec {
    pub geometry: GraphGeometry,
    pub copy_only: bool,
    pub stochastic_copy_exact: bool,
    pub max_copy_drafts: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CopyProposal {
    pub tokens: Vec<i32>,
    pub expected_consumed: u64,
    pub generation: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CopyStats {
    pub steps: u64,
    pub offered_drafts: u64,
    pub accepted_drafts: u64,
    pub full_accepts: u64,
    pub copy_only_rounds: u64,
    pub hybrid_rounds: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CopyConfig {
    pub min_match: usize,
    pub wide_min_match: usize,
    pub initial_width: usize,
    pub backoff: bool,
}

impl Default for CopyConfig {
    fn default() -> Self {
        Self {
            min_match: COPY_DEFAULT_MIN_MATCH,
            wide_min_match: COPY_DEFAULT_WIDE_MIN_MATCH,
            initial_width: COPY_DEFAULT_INITIAL_WIDTH,
            backoff: true,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CopySource {
    Prompt = 0,
    Prediction = 1,
}

fn hash_gram(g: &[i32; COPY_GRAM]) -> u32 {
    let mut h: u32 = 2_166_136_261;
    for &tok in g {
        h = (h ^ (tok as u32)).wrapping_mul(16_777_619);
        h ^= h >> 15;
    }
    h
}

pub struct CopyIndex {
    head: Vec<i32>,
    prev: Vec<i32>,
    indexed: usize,
}

impl CopyIndex {
    pub fn new() -> Self {
        Self {
            head: Vec::new(),
            prev: Vec::new(),
            indexed: 0,
        }
    }

    pub fn extend(&mut self, corpus: &[i32]) {
        if corpus.len() <= self.indexed || corpus.len() < COPY_GRAM {
            return;
        }
        if corpus.len().saturating_mul(2) > self.head.len()
            && self.head.len() < COPY_MAX_HASH_BUCKETS
        {
            let target = corpus
                .len()
                .saturating_mul(3)
                .max(COPY_MIN_HASH_BUCKETS)
                .min(COPY_MAX_HASH_BUCKETS);
            let buckets = target.next_power_of_two().min(COPY_MAX_HASH_BUCKETS);
            self.head = vec![-1; buckets];
            self.indexed = 0;
        }
        if self.prev.len() < corpus.len() {
            self.prev.reserve_exact(corpus.len() - self.prev.len());
        }
        self.prev.resize(corpus.len(), -1);
        let mask = self.head.len() - 1;
        for e in self.indexed.max(COPY_GRAM - 1)..corpus.len() {
            let g = [
                corpus[e + 1 - COPY_GRAM],
                corpus[e + 2 - COPY_GRAM],
                corpus[e + 3 - COPY_GRAM],
                corpus[e],
            ];
            if (g[0] | g[1] | g[2] | g[3]) < 0 {
                continue;
            }
            let bucket = hash_gram(&g) as usize & mask;
            self.prev[e] = self.head[bucket];
            self.head[bucket] = e as i32;
        }
        self.indexed = corpus.len();
    }

    pub fn find(
        &self,
        corpus: &[i32],
        tail: &[i32],
        below: usize,
        near: Option<usize>,
    ) -> Option<(usize, usize)> {
        if tail.len() < COPY_GRAM || self.head.is_empty() {
            return None;
        }
        let g = [
            tail[tail.len() - COPY_GRAM],
            tail[tail.len() + 1 - COPY_GRAM],
            tail[tail.len() + 2 - COPY_GRAM],
            tail[tail.len() - 1],
        ];
        if (g[0] | g[1] | g[2] | g[3]) < 0 {
            return None;
        }
        let mask = self.head.len() - 1;
        let mut e = self.head[hash_gram(&g) as usize & mask];
        let mut walk = 0usize;
        let mut best_pos = None;
        let mut best_len = 0usize;
        while e >= 0 && walk < COPY_CHAIN_LIMIT {
            walk += 1;
            let eu = e as usize;
            if eu >= self.prev.len() {
                break;
            }
            let next = self.prev[eu];
            if eu + 1 >= self.indexed
                || eu >= below
                || eu < COPY_GRAM - 1
                || eu >= corpus.len()
            {
                e = next;
                continue;
            }
            if corpus[eu + 1 - COPY_GRAM] != g[0]
                || corpus[eu + 2 - COPY_GRAM] != g[1]
                || corpus[eu + 3 - COPY_GRAM] != g[2]
                || corpus[eu] != g[3]
            {
                e = next;
                continue;
            }
            let mut l = COPY_GRAM;
            while l < tail.len()
                && l < COPY_TAIL_CAPACITY
                && eu >= l
                && corpus[eu - l] == tail[tail.len() - 1 - l]
                && corpus[eu - l] >= 0
            {
                l += 1;
            }
            if l > best_len || (l == best_len && near.is_some_and(|n| eu + 1 >= n)) {
                best_pos = Some(eu + 1);
                best_len = l;
            }
            e = next;
        }
        best_pos.map(|pos| (pos, best_len))
    }

    pub fn estimated_bytes(&self) -> usize {
        (self.head.capacity() + self.prev.capacity()) * std::mem::size_of::<i32>()
    }
}

impl Default for CopyIndex {
    fn default() -> Self {
        Self::new()
    }
}

pub struct CopyCorpus {
    tokens: Vec<i32>,
    index: CopyIndex,
}

impl CopyCorpus {
    pub fn from_masked_tokens(
        tokens: &[u32],
        vision_token_indices: &[i32],
        vocabulary: usize,
    ) -> Self {
        let original_len = tokens.len();
        let (tokens, vision) = if original_len > COPY_MAX_INDEX_TOKENS {
            let start = original_len - COPY_MAX_INDEX_TOKENS;
            (
                &tokens[start..],
                if vision_token_indices.len() == original_len {
                    &vision_token_indices[start..]
                } else {
                    vision_token_indices
                },
            )
        } else {
            (tokens, vision_token_indices)
        };
        let masked: Vec<i32> = tokens
            .iter()
            .enumerate()
            .map(|(i, &tok)| {
                if vision.get(i).copied().unwrap_or(-1) >= 0
                    || (tok as usize) >= vocabulary
                    || i32::try_from(tok).is_err()
                {
                    -1
                } else {
                    tok as i32
                }
            })
            .collect();
        let mut index = CopyIndex::new();
        index.extend(&masked);
        Self {
            tokens: masked,
            index,
        }
    }

    pub fn from_prediction(tokens: &[u32], vocabulary: usize) -> Self {
        Self::from_masked_tokens(tokens, &[], vocabulary)
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn estimated_bytes(&self) -> usize {
        self.index.estimated_bytes() + self.tokens.capacity() * std::mem::size_of::<i32>()
    }
}

pub struct CopyState {
    config: CopyConfig,
    prompt: CopyCorpus,
    prediction: CopyCorpus,
    tail: Vec<i32>,
    source: Option<CopySource>,
    sp: Option<usize>,
    match_len: usize,
    near: [Option<usize>; 2],
    width: usize,
    fails: u32,
    stats: CopyStats,
    /// Bayesian acceptance counts accumulated over causally tested prefix positions.
    bayes_accepted: u64,
    bayes_tested: u64,
}

impl CopyState {
    pub fn new(
        prompt_tokens: &[u32],
        vision_token_indices: &[i32],
        prediction_tokens: &[u32],
        vocabulary: usize,
        config: CopyConfig,
    ) -> Self {
        let prompt = CopyCorpus::from_masked_tokens(
            prompt_tokens,
            vision_token_indices,
            vocabulary,
        );
        let prediction = CopyCorpus::from_prediction(prediction_tokens, vocabulary);
        let start = prompt.tokens.len().saturating_sub(COPY_TAIL_CAPACITY);
        let tail = prompt.tokens[start..].to_vec();
        Self {
            config,
            prompt,
            prediction,
            tail,
            source: None,
            sp: None,
            match_len: 0,
            near: [None, None],
            width: config.initial_width.max(1),
            fails: 0,
            stats: CopyStats::default(),
            bayes_accepted: 0,
            bayes_tested: 0,
        }
    }

    pub fn set_prediction(&mut self, prediction_tokens: &[u32], vocabulary: usize) {
        if prediction_tokens.is_empty() && self.prediction.is_empty() {
            return;
        }
        self.prediction = CopyCorpus::from_prediction(prediction_tokens, vocabulary);
        if self.source == Some(CopySource::Prediction) {
            self.source = None;
            self.sp = None;
            self.match_len = 0;
        }
        self.near[CopySource::Prediction as usize] = None;
    }

    fn corpus(&self, source: CopySource) -> &CopyCorpus {
        match source {
            CopySource::Prompt => &self.prompt,
            CopySource::Prediction => &self.prediction,
        }
    }

    pub fn feed(&mut self, token: i32) {
        self.tail.push(token);
        if self.tail.len() > COPY_TAIL_COMPACT_LIMIT {
            let start = self.tail.len() - COPY_TAIL_CAPACITY;
            self.tail.drain(..start);
        }
        if let (Some(src), Some(pos)) = (self.source, self.sp) {
            let c = self.corpus(src);
            if token >= 0 && pos < c.tokens.len() && c.tokens[pos] == token {
                let next = pos + 1;
                let continues = next < c.tokens.len() && c.tokens[next] >= 0;
                self.sp = Some(next);
                self.match_len += 1;
                if continues {
                    return;
                }
            }
        }
        if let (Some(src), Some(pos)) = (self.source, self.sp) {
            self.near[src as usize] = Some(pos);
        }
        self.source = None;
        self.sp = None;
        self.match_len = 0;
        let a = self.prompt.index.find(
            &self.prompt.tokens,
            &self.tail,
            self.prompt.tokens.len(),
            self.near[0],
        );
        let b = if !self.prediction.is_empty() {
            self.prediction.index.find(
                &self.prediction.tokens,
                &self.tail,
                self.prediction.tokens.len(),
                self.near[1],
            )
        } else {
            None
        };
        if let Some((pos_b, len_b)) = b
            && a.is_none_or(|(_, len_a)| len_b >= len_a)
        {
            self.source = Some(CopySource::Prediction);
            self.sp = Some(pos_b);
            self.match_len = len_b;
        } else if let Some((pos_a, len_a)) = a {
            self.source = Some(CopySource::Prompt);
            self.sp = Some(pos_a);
            self.match_len = len_a;
        }
    }

    pub fn required_match(&self) -> usize {
        if self.config.backoff {
            self.config
                .min_match
                .saturating_mul(1usize << self.fails.min(3))
        } else {
            self.config.min_match
        }
    }

    pub fn ready(&self) -> bool {
        self.sp.is_some() && self.match_len >= self.required_match()
    }

    pub fn required_wide_match(&self) -> usize {
        if self.config.backoff {
            self.config
                .wide_min_match
                .saturating_mul(1usize << self.fails.min(3))
        } else {
            self.config.wide_min_match
        }
    }

    pub fn ready_for_wide(&self) -> bool {
        self.sp.is_some() && self.match_len >= self.required_wide_match()
    }

    pub fn ready_for(&self, wide: bool) -> bool {
        if wide { self.ready_for_wide() } else { self.ready() }
    }

    pub fn source(&self) -> Option<CopySource> {
        self.source
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn window_len(&self, cap: usize) -> usize {
        self.window_len_for(cap, false)
    }

    pub fn window_len_for(&self, cap: usize, wide: bool) -> usize {
        if !self.ready_for(wide) || cap == 0 {
            return 0;
        }
        let (Some(src), Some(pos)) = (self.source, self.sp) else {
            return 0;
        };
        let corpus = self.corpus(src);
        let limit = cap.min(self.width);
        let mut count = 0usize;
        while count < limit {
            let Some(&token) = corpus.tokens.get(pos + count) else {
                break;
            };
            if token < 0 {
                break;
            }
            count += 1;
        }
        count
    }

    pub fn window(&self, cap: usize) -> Vec<i32> {
        self.window_for(cap, false)
    }

    pub fn window_for(&self, cap: usize, wide: bool) -> Vec<i32> {
        if !self.ready_for(wide) || cap == 0 {
            return Vec::new();
        }
        let (Some(src), Some(pos)) = (self.source, self.sp) else {
            return Vec::new();
        };
        let corpus = self.corpus(src);
        let limit = cap.min(self.width);
        let mut tokens = Vec::new();
        while tokens.len() < limit {
            let Some(&token) = corpus.tokens.get(pos + tokens.len()) else {
                break;
            };
            if token < 0 {
                break;
            }
            tokens.push(token);
        }
        tokens
    }

    pub fn copied(&mut self, offered: usize, accepted: usize, max_width: usize) {
        if offered == 0 {
            return;
        }
        let accepted = accepted.min(offered);
        let max_w = max_width.max(1);
        self.stats.steps += 1;
        self.stats.offered_drafts += offered as u64;
        self.stats.accepted_drafts += accepted as u64;
        // Sequential verification stops at the first mismatch, so positions beyond
        // `accepted + 1` were never causally tested. Count only the tested prefix in the
        // Bayesian denominator so a wide offer rejected mid-block is not over-penalized.
        self.bayes_accepted += accepted as u64;
        self.bayes_tested += (accepted + 1).min(offered) as u64;
        if accepted >= offered {
            self.stats.full_accepts += 1;
            self.fails = 0;
            self.width = self.width.saturating_mul(2).saturating_add(1).min(max_w);
        } else {
            self.fails = self.fails.saturating_add(1);
            self.width = self.config.initial_width.min(max_w).max(1);
        }
        self.width = self.width.clamp(1, max_w);
    }

    fn acceptance_probability(&self) -> f64 {
        let p = ((self.bayes_accepted as f64) + 15.0)
            / ((self.bayes_tested as f64) + 16.0);
        p.clamp(0.5, 0.99)
    }

    pub fn expected_tokens(&self, drafts: usize) -> f64 {
        let p = self.acceptance_probability();
        if drafts == 0 {
            1.0
        } else {
            let d = drafts.min(i32::MAX as usize) as i32;
            1.0 + p * (1.0 - p.powi(d)) / (1.0 - p)
        }
    }

    pub fn stats(&self) -> CopyStats {
        self.stats
    }

    pub fn estimated_bytes(&self) -> usize {
        self.prompt.estimated_bytes()
            + self.prediction.estimated_bytes()
            + self.tail.capacity() * std::mem::size_of::<i32>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state(prompt: &[u32], prediction: &[u32], config: CopyConfig) -> CopyState {
        CopyState::new(prompt, &[], prediction, 1000, config)
    }

    #[test]
    fn four_gram_lookup_extends_backward_to_tail_capacity() {
        let corpus: Vec<i32> = (0..200).collect();
        let mut index = CopyIndex::new();
        index.extend(&corpus);
        let tail: Vec<i32> = corpus[20..=120].to_vec();
        assert_eq!(index.find(&corpus, &tail, corpus.len(), None), Some((121, 64)));
        let short: Vec<i32> = corpus[10..=43].to_vec();
        assert_eq!(index.find(&corpus, &short, corpus.len(), None), Some((44, 34)));
        assert_eq!(index.find(&corpus, &short, 43, None), None);
        assert_eq!(index.find(&corpus, &[0, 1, 2], corpus.len(), None), None);
    }

    #[test]
    fn repeated_pattern_prefers_progress_after_near_position() {
        let block = [1, 2, 3, 4, 5, 6, 7, 8];
        let mut corpus = vec![0, 0];
        for _ in 0..3 {
            corpus.extend_from_slice(&block);
            corpus.push(9);
            corpus.extend_from_slice(&[9, 9]);
        }
        let mut index = CopyIndex::new();
        index.extend(&corpus);
        let tail = block.to_vec();
        assert_eq!(index.find(&corpus, &tail, corpus.len(), None), Some((32, 8)));
        assert_eq!(
            index.find(&corpus, &tail, corpus.len(), Some(21)),
            Some((21, 8))
        );
        assert_eq!(
            index.find(&corpus, &tail, corpus.len(), Some(26)),
            Some((32, 8))
        );
    }

    #[test]
    fn prediction_wins_equal_length_ties_over_prompt() {
        let prompt = [
            1u32, 2, 3, 4, 5, 6, 7, 8, 20, 21, 22, 23, 1, 2, 3, 4, 5, 6, 7,
        ];
        let prediction = [1u32, 2, 3, 4, 5, 6, 7, 8, 13, 14, 15, 16];
        let mut copy = state(&prompt, &prediction, CopyConfig::default());
        copy.feed(8);
        assert_eq!(copy.source, Some(CopySource::Prediction));
        assert_eq!(copy.window(4), vec![13, 14, 15, 16]);
    }

    #[test]
    fn image_and_out_of_vocabulary_tokens_never_index_or_match() {
        let tokens = [1u32, 2, 3, 4, 7, 8, 9, 10, 20, 21];
        let vision = [-1, -1, -1, 0, -1, -1, -1, -1, -1, -1];
        let corpus = CopyCorpus::from_masked_tokens(&tokens, &vision, 16);
        assert_eq!(
            corpus.tokens,
            vec![1, 2, 3, -1, 7, 8, 9, 10, -1, -1]
        );
        let tail = vec![1, 2, 3, 4];
        assert_eq!(corpus.index.find(&corpus.tokens, &tail, corpus.len(), None), None);
        let mut copy = CopyState::new(
            &tokens,
            &vision,
            &[],
            16,
            CopyConfig::default(),
        );
        for token in [1u32, 2, 3, 4, 7, 8, 9, 10] {
            copy.feed(token as i32);
        }
        assert!(!copy.ready());
        assert_eq!(copy.window(4), Vec::<i32>::new());
        assert!(copy.sp.is_none() || copy.match_len == COPY_GRAM);
        let prediction = CopyCorpus::from_prediction(&[1, 2, 3, 4, 20, 21], 16);
        assert_eq!(prediction.tokens, vec![1, 2, 3, 4, -1, -1]);
    }

    #[test]
    fn window_stops_before_an_image_sentinel() {
        let prompt: Vec<u32> = [1u32, 2, 3, 4, 5, 6, 7, 8, 10, 11, 99, 13, 14, 9, 1, 2, 3, 4, 5, 6, 7]
            .to_vec();
        let mut vision = vec![-1i32; prompt.len()];
        vision[10] = 0;
        let mut copy = CopyState::new(
            &prompt,
            &vision,
            &[],
            100,
            CopyConfig::default(),
        );
        copy.feed(8);
        assert_eq!(copy.source, Some(CopySource::Prompt));
        assert!(copy.ready());
        assert_eq!(copy.window(8), vec![10, 11]);
        assert_eq!(copy.window_len(8), 2);
    }

    #[test]
    fn adaptive_width_doubles_on_full_accept_and_resets_on_partial() {
        for n0 in [7usize, 15] {
            let config = CopyConfig {
                min_match: 8,
                wide_min_match: COPY_DEFAULT_WIDE_MIN_MATCH,
                initial_width: n0,
                backoff: true,
            };
            let mut copy = state(&[1, 2, 3, 4], &[], config);
            assert_eq!(copy.width(), n0);
            copy.copied(n0, n0, 31);
            assert_eq!(copy.width(), (2 * n0 + 1).min(31));
            copy.copied(0, 0, 31);
            assert_eq!(copy.stats().steps, 1);
            let offered = copy.width().min(31);
            copy.copied(offered, offered.saturating_sub(1), 31);
            assert_eq!(copy.width(), n0);
            assert_eq!(copy.stats().steps, 2);
            assert_eq!(copy.stats().offered_drafts, (n0 + offered) as u64);
            assert_eq!(copy.stats().accepted_drafts, (n0 + offered - 1) as u64);
            assert_eq!(copy.stats().full_accepts, 1);
        }
        let config = CopyConfig {
            min_match: 8,
            wide_min_match: COPY_DEFAULT_WIDE_MIN_MATCH,
            initial_width: 7,
            backoff: true,
        };
        let mut capped = state(&[1, 2, 3, 4], &[], config);
        capped.copied(7, 7, 16);
        assert_eq!(capped.width(), 15);
        capped.copied(15, 15, 16);
        assert_eq!(capped.width(), 16);
        capped.copied(16, 16, 16);
        assert_eq!(capped.width(), 16);
    }

    #[test]
    fn partial_rejections_back_off_up_to_eight_times_and_full_accept_resets() {
        let mut copy = state(
            &[1, 2, 3, 4],
            &[],
            CopyConfig {
                min_match: 8,
                wide_min_match: COPY_DEFAULT_WIDE_MIN_MATCH,
                initial_width: 15,
                backoff: true,
            },
        );
        assert_eq!(copy.required_match(), 8);
        copy.copied(4, 0, 64);
        assert_eq!(copy.required_match(), 16);
        copy.copied(4, 0, 64);
        assert_eq!(copy.required_match(), 32);
        copy.copied(4, 0, 64);
        assert_eq!(copy.required_match(), 64);
        copy.copied(4, 0, 64);
        assert_eq!(copy.required_match(), 64);
        copy.copied(4, 4, 64);
        assert_eq!(copy.required_match(), 8);
        assert_eq!(copy.stats().full_accepts, 1);

        let mut no_backoff = state(
            &[1, 2, 3, 4],
            &[],
            CopyConfig {
                min_match: 8,
                wide_min_match: COPY_DEFAULT_WIDE_MIN_MATCH,
                initial_width: 15,
                backoff: false,
            },
        );
        no_backoff.copied(4, 0, 64);
        assert_eq!(no_backoff.required_match(), 8);
        assert_eq!(no_backoff.expected_tokens(0), 1.0);
        let expected = no_backoff.expected_tokens(15);
        assert!(expected > 1.0 && expected < 16.0);
    }

    #[test]
    fn wide_copy_match_threshold_and_backoff_follow_copy_only_contract() {
        let state_with_match = |length: usize| {
            let prefix_len = length - 1;
            let prompt: Vec<u32> = (10..10 + prefix_len as u32).collect();
            let mut prediction: Vec<u32> = (10..10 + length as u32).collect();
            prediction.extend(std::iter::repeat_n(1u32, 32));
            let mut copy =
                CopyState::new(&prompt, &[], &prediction, 1000, CopyConfig::default());
            copy.feed((10 + prefix_len) as i32);
            assert_eq!(copy.match_len, length);
            copy
        };
        for (length, ready, ready_for_wide) in [
            (7usize, false, false),
            (8, true, false),
            (15, true, false),
            (16, true, true),
        ] {
            let copy = state_with_match(length);
            assert_eq!(copy.ready(), ready, "ready at match length {length}");
            assert_eq!(
                copy.ready_for_wide(),
                ready_for_wide,
                "ready_for_wide at match length {length}"
            );
            assert_eq!(copy.ready_for(true), ready_for_wide);
        }

        let mut copy = state_with_match(16);
        assert_eq!(copy.required_wide_match(), 16);
        assert!(copy.ready_for_wide());
        for expected in [32usize, 64, 128, 128] {
            copy.copied(4, 0, 64);
            assert_eq!(copy.required_wide_match(), expected);
        }
        assert!(!copy.ready_for_wide());
        copy.copied(4, 4, 64);
        assert_eq!(copy.required_wide_match(), 16);
        assert!(copy.ready_for_wide());
    }

    #[test]
    fn incremental_feed_compacts_tail_past_the_limit() {
        let mut copy = CopyState::new(&[], &[], &[], 1000, CopyConfig::default());
        assert_eq!(copy.tail.len(), 0);
        for token in 0..(COPY_TAIL_COMPACT_LIMIT as i32 + 1) {
            copy.feed(token);
        }
        assert_eq!(copy.tail.len(), COPY_TAIL_CAPACITY);
        let last = COPY_TAIL_COMPACT_LIMIT as i32;
        assert_eq!(copy.tail[0], last - COPY_TAIL_CAPACITY as i32 + 1);
        assert_eq!(*copy.tail.last().unwrap(), last);
        copy.feed(last + 1);
        assert_eq!(copy.tail.len(), COPY_TAIL_CAPACITY + 1);
        assert_eq!(*copy.tail.last().unwrap(), last + 1);
    }

    #[test]
    fn causal_acceptance_denominator_counts_only_tested_prefix_positions() {
        let config = CopyConfig::default();
        // Full accept: all offered positions were causally verified.
        let mut full = state(&[1, 2, 3, 4], &[], config);
        full.copied(15, 15, 64);
        assert_eq!(full.bayes_accepted, 15);
        assert_eq!(full.bayes_tested, 15);
        assert_eq!(full.acceptance_probability(), 30.0 / 31.0);
        assert_eq!(full.expected_tokens(1), 1.0 + 30.0 / 31.0);
        assert_eq!(full.stats().offered_drafts, 15);
        assert_eq!(full.stats().accepted_drafts, 15);

        // Partial accept: accepted drafts plus the first rejected position were tested.
        let mut partial = state(&[1, 2, 3, 4], &[], config);
        partial.copied(63, 10, 64);
        assert_eq!(partial.bayes_accepted, 10);
        assert_eq!(partial.bayes_tested, 11);
        assert_eq!(partial.acceptance_probability(), 25.0 / 27.0);
        assert_eq!(partial.expected_tokens(1), 1.0 + 25.0 / 27.0);
        assert_eq!(partial.stats().offered_drafts, 63);
        assert_eq!(partial.stats().accepted_drafts, 10);

        // Zero accept: only the first offered position was causally tested.
        let mut zero = state(&[1, 2, 3, 4], &[], config);
        zero.copied(63, 0, 64);
        assert_eq!(zero.bayes_accepted, 0);
        assert_eq!(zero.bayes_tested, 1);
        assert_eq!(zero.acceptance_probability(), 15.0 / 17.0);
        assert_eq!(zero.expected_tokens(1), 1.0 + 15.0 / 17.0);

        // A single-offer rejection also tests exactly that one position.
        let mut single = state(&[1, 2, 3, 4], &[], config);
        single.copied(1, 0, 64);
        assert_eq!(single.bayes_accepted, 0);
        assert_eq!(single.bayes_tested, 1);
        assert_eq!(single.expected_tokens(1), 1.0 + 15.0 / 17.0);

        // Offsets accumulate across rounds without charging rejected suffix positions.
        partial.copied(15, 15, 64);
        assert_eq!(partial.bayes_accepted, 25);
        assert_eq!(partial.bayes_tested, 26);
        assert_eq!(partial.acceptance_probability(), 40.0 / 42.0);
    }

    #[test]
    fn index_memory_is_bounded_for_long_prompts() {
        let prompt: Vec<u32> = (0..1_200_000u32).collect();
        let copy = CopyState::new(
            &prompt,
            &[],
            &[],
            2_000_000,
            CopyConfig::default(),
        );
        assert_eq!(copy.prompt.len(), COPY_MAX_INDEX_TOKENS);
        assert_eq!(
            copy.prompt.tokens[0],
            (1_200_000 - COPY_MAX_INDEX_TOKENS) as i32
        );
        assert!(copy.estimated_bytes() <= 32 * COPY_MAX_INDEX_TOKENS);
        assert!(copy.estimated_bytes() <= 25 * 1024 * 1024);
    }
}
