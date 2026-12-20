/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Retained duration estimates; zero denotes an unmeasured graph cost.

use super::ScheduledStep;
use crate::{
    Result,
    execution::{ExecutionTiming, GraphDescriptor, GraphKind},
};

#[cfg(test)]
thread_local! {
    /// Cost-table lookups on this thread, for tests that bound planning work.
    pub(super) static ENTRY_LOOKUPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(crate) fn observed_duration_ns(timing: ExecutionTiming) -> Option<u64> {
    timing
        .gpu_ns
        .into_iter()
        .flatten()
        .max()
        .filter(|ns| *ns > 0)
        .map(|ns| if timing.queued { ns } else { ns.max(timing.wall_ns) })
}

pub(super) fn gpu_sample_ns(timing: ExecutionTiming) -> Option<u64> {
    timing
        .gpu_ns
        .into_iter()
        .flatten()
        .max()
        .filter(|n| *n > 0)
        .map(|raw| raw.saturating_sub(timing.readiness.map_or(0, |intervals| intervals.wait_ns())))
        .filter(|&s| s > 0)
}

/// Prefers the shortest positive measured duration, yielding `0` only when every
/// aggregated shape is unmeasured.
pub(super) fn min_measured_duration(current: Option<u64>, nanos: u64) -> Option<u64> {
    Some(match current {
        None | Some(0) => nanos,
        Some(old) if nanos == 0 => old,
        Some(old) => old.min(nanos),
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Key {
    pub drafts: usize,
    pub kind: GraphKind,
    pub batch: usize,
    pub tokens: usize,
    pub prefill: usize,
    pub packed: usize,
}

impl Key {
    pub fn from_step(step: &ScheduledStep) -> Self {
        Self { drafts: step.draft_tokens, kind: step.kind, batch: step.batch_capacity, tokens: step.token_capacity,
            prefill: step.prefill_capacity(), packed: step.packed_token_capacity }
    }
}

pub(super) struct PackedRoundShape {
    pub batch: usize,
    pub drafts: usize,
    pub width: usize,
    pub tokens: usize,
    pub nanos: u64,
    /// Fresh, non-invalidated per-stratum medians eligible for interpolation and clamping.
    medians: [Option<u64>; DECODE_CTX_STRATA],
    /// Retained per-stratum ranking medians including invalidated exact-stratum costs.
    retained: [Option<u64>; DECODE_CTX_STRATA],
    /// Strata explicitly invalidated/contradicted: retained values remain exact-only ranking.
    invalidated: [bool; DECODE_CTX_STRATA],
}

impl PackedRoundShape {
    pub(super) fn duration_for(&self, total_kv: u64) -> u64 {
        if self.nanos == 0 {
            return 0;
        }
        let s = DecodeCostModel::stratum(total_kv);
        if self.invalidated[s] {
            // Invalidated exact strata preserve their retained ranking cost and stay
            // excluded from fresh interpolation/clamping.
            return self.retained[s].unwrap_or(self.nanos);
        }
        if self.medians.iter().any(Option::is_some) {
            return DecodeCostModel::predict_from_stratum(&self.medians, s)
                .unwrap_or(self.nanos);
        }
        DecodeCostModel::predict_from_stratum(&self.retained, s).unwrap_or(self.nanos)
    }
}

/// Number of total active KV-token strata for `Decode` and `Speculative` shapes.
/// Ceilings separate short prompts (<8k), 16k C=1 (8k..32k), 16k C=2..4 (32k..96k),
/// 128k C=1 / 16k C=8 (96k..256k), 300k C=1..2 / 64k C=4..8 (256k..768k),
/// 64k C=16 / 128k C=8 (768k..1.5M), 128k C=16 / 300k C=8 (1.5M..3M), and >=3M (128k C=32+).
const DECODE_CTX_STRATA: usize = 8;
const DECODE_KV_STRATUM_LIMITS: [u64; DECODE_CTX_STRATA - 1] = [
    8_192,
    32_768,
    98_304,
    262_144,
    786_432,
    1_572_864,
    3_145_728,
];

/// Enforce non-decreasing latency across KV strata within one shape: if a lower stratum has a
/// higher median than a populated higher stratum, clamp the lower stratum down to that ceiling.
fn enforce_non_decreasing_medians(medians: &mut [Option<u64>; DECODE_CTX_STRATA]) {
    let mut min_above = u64::MAX;
    for slot in medians.iter_mut().rev() {
        if let Some(value) = *slot {
            let clamped = value.min(min_above);
            *slot = Some(clamped);
            min_above = clamped;
        }
    }
}

#[derive(Clone, Default)]
struct DecodeStratum {
    replays: ReplayTimes,
    /// Retained ranking median for this KV stratum, including invalidated measurements.
    median: Option<u64>,
    observed_at_ns: u64,
    /// Contradicted or held-spike stratum: retained median remains exact ranking-only and
    /// excluded from fresh interpolation/clamping.
    invalidated: bool,
    /// This stratum's isolated spike awaits an independent follow-up replay.
    pending_spike: bool,
    /// Confirmed by repeated observations, a pending-spike confirmation, or a refresh after
    /// invalidation. Sibling contradiction initiation requires the warm stratum to be confirmed.
    confirmed: bool,
}

#[derive(Clone, Default)]
struct DecodeCostModel {
    strata: [DecodeStratum; DECODE_CTX_STRATA],
}

impl DecodeCostModel {
    fn new() -> Self {
        Self::default()
    }

    #[cfg(test)]
    fn reset_constant(&mut self, nanos: u64, now_ns: u64) {
        self.strata = Default::default();
        if nanos == 0 {
            return;
        }
        for s in 0..DECODE_CTX_STRATA {
            self.strata[s].replays.observe(nanos, false);
            self.strata[s].median = Some(nanos);
            self.strata[s].observed_at_ns = now_ns;
            self.strata[s].confirmed = true;
        }
        self.assert_invariants();
    }

    fn stratum(total_kv: u64) -> usize {
        DECODE_KV_STRATUM_LIMITS
            .iter()
            .position(|&limit| total_kv < limit)
            .unwrap_or(DECODE_CTX_STRATA - 1)
    }

    /// Ordinary decode observation: refresh a contradicted stratum by replacement, otherwise
    /// update the stratum's replay window with the existing post-TTL damping rule.
    fn observe(&mut self, nanos: u64, total_kv: u64, now_ns: u64, ttl_ns: u64) {
        let s = Self::stratum(total_kv);
        if self.strata[s].invalidated {
            self.reset_stratum(s, nanos, now_ns, true);
            self.assert_invariants();
            return;
        }
        let st = &mut self.strata[s];
        let stratum_fresh =
            st.median.is_some() && now_ns.saturating_sub(st.observed_at_ns) < ttl_ns;
        let med = match (stratum_fresh, st.median) {
            (false, Some(prev)) if prev > 0 && nanos > prev => {
                st.replays.observe_damped_reset(prev, nanos)
            }
            _ => st.replays.observe(nanos, stratum_fresh),
        };
        st.median = Some(med);
        st.observed_at_ns = now_ns;
        st.invalidated = false;
        st.pending_spike = false;
        st.confirmed = true;
        self.assert_invariants();
    }

    /// Replace one stratum's replay history with a single retained sample. This never touches
    /// another stratum's retained median, invalidation, or pending-spike obligation.
    fn reset_stratum(&mut self, s: usize, nanos: u64, now_ns: u64, confirmed: bool) {
        let st = &mut self.strata[s];
        st.replays = ReplayTimes::default();
        st.replays.observe(nanos, false);
        st.median = Some(nanos);
        st.observed_at_ns = now_ns;
        st.invalidated = false;
        st.pending_spike = false;
        st.confirmed = confirmed;
    }

    /// Apply one speculative replay for the observed KV stratum and return how the caller
    /// should update the scalar replay summary:
    /// - a pending spike is confirmed only by a replay in its own stratum;
    /// - a contradicted stratum is refreshed by replacement;
    /// - an isolated slow spike is held pending without mutating any retained ranking median;
    /// - an unconfirmed substantially faster replay discards a cold-start single sample.
    fn observe_speculative(
        &mut self,
        sample: u64,
        total_kv: u64,
        now_ns: u64,
        ttl_ns: u64,
        fresh: bool,
    ) -> ObservationUpdate {
        let s = Self::stratum(total_kv);
        if self.strata[s].pending_spike {
            // Independent confirmation of this stratum's pending spike. Other strata and
            // their pending obligations remain untouched.
            self.reset_stratum(s, sample, now_ns, true);
            self.assert_invariants();
            return ObservationUpdate::Reset;
        }
        if self.strata[s].invalidated {
            // Direct refresh of a contradicted stratum replaces only that stratum.
            self.reset_stratum(s, sample, now_ns, true);
            self.assert_invariants();
            return ObservationUpdate::Reset;
        }
        let graph_confirmed_before = self
            .strata
            .iter()
            .any(|st| st.median.is_some() && st.confirmed && !st.invalidated);
        let had_median = self.strata[s].median.is_some();
        let median_before = self.strata[s].median;
        let confirmed_before = self.strata[s].confirmed;
        // Slow-spike classification requires a confirmed observation epoch; a cold-start
        // single sample remains eligible only for the faster-follow-up discard rule.
        let slow_spike = confirmed_before
            && median_before.is_some_and(|baseline| {
                baseline > 0 && u128::from(sample) * 5 > u128::from(baseline) * 6
            });
        if !fresh {
            if slow_spike {
                self.mark_pending_spike(total_kv);
                self.assert_invariants();
                return ObservationUpdate::Hold;
            }
            self.reset_stratum(s, sample, now_ns, false);
            self.assert_invariants();
            return ObservationUpdate::Reset;
        }
        if !confirmed_before
            && let Some(prev) = median_before
            && prev > 0
            && u128::from(sample) * 4 < u128::from(prev) * 3
        {
            // Discard an unconfirmed cold-start single sample when the follow-up is
            // substantially faster so the spike does not bias the retained median.
            self.reset_stratum(s, sample, now_ns, true);
            self.assert_invariants();
            return ObservationUpdate::Reset;
        }
        if slow_spike {
            // Hold an isolated >20% slowdown at the prior ranking median until an independent
            // follow-up replay confirms the sustained shift.
            self.mark_pending_spike(total_kv);
            self.assert_invariants();
            return ObservationUpdate::Hold;
        }
        let st = &mut self.strata[s];
        let stratum_fresh =
            had_median && now_ns.saturating_sub(st.observed_at_ns) < ttl_ns;
        let med = st.replays.observe(sample, stratum_fresh);
        st.median = Some(med);
        st.observed_at_ns = now_ns;
        st.invalidated = false;
        st.pending_spike = false;
        // Repeated observations confirm a stratum; a first sample in a new stratum is also
        // confirmed when another stratum of the graph already has a confirmed epoch.
        st.confirmed = had_median || graph_confirmed_before;
        self.assert_invariants();
        ObservationUpdate::Keep
    }

    /// Marks one KV stratum invalid without touching independently measured siblings or their
    /// pending-spike confirmation obligations.
    fn invalidate_stratum(&mut self, total_kv: u64) {
        let s = Self::stratum(total_kv);
        if self.strata[s].median.is_some() {
            self.strata[s].invalidated = true;
        }
        self.assert_invariants();
    }

    /// Marks every populated stratum of a contradicted sibling graph invalid while preserving
    /// each stratum's pending-spike flag. Unrelated graphs are not touched.
    fn invalidate_sibling_strata(&mut self) {
        for st in &mut self.strata {
            if st.median.is_some() {
                st.invalidated = true;
            }
            // pending_spike is a per-stratum confirmation obligation and intentionally survives
            // sibling invalidation so a later replay in that stratum confirms instead of
            // restarting as an initial spike.
        }
        self.assert_invariants();
    }

    /// Marks one KV stratum as awaiting independent confirmation of a detected slowdown spike.
    fn mark_pending_spike(&mut self, total_kv: u64) {
        let s = Self::stratum(total_kv);
        debug_assert!(
            self.strata[s].median.is_some(),
            "pending spike requires a retained stratum median"
        );
        if self.strata[s].median.is_some() {
            self.strata[s].pending_spike = true;
            self.invalidate_stratum(total_kv);
        }
        self.assert_invariants();
    }

    /// Retained median for an exact KV stratum, including invalidated ranking costs.
    fn stratum_median(&self, total_kv: u64) -> Option<u64> {
        self.strata[Self::stratum(total_kv)].median
    }

    fn medians_array(&self) -> [Option<u64>; DECODE_CTX_STRATA] {
        std::array::from_fn(|i| self.strata[i].median)
    }

    fn invalidated_array(&self) -> [bool; DECODE_CTX_STRATA] {
        std::array::from_fn(|i| self.strata[i].invalidated)
    }

    /// Exact KV-stratum measurement eligible for sibling contradiction comparison:
    /// measured, not invalidated, in TTL, with its per-stratum confirmation state.
    fn contradiction_measurement(
        &self,
        total_kv: u64,
        now_ns: u64,
        ttl_ns: u64,
    ) -> Option<(u64, ObservationState)> {
        let st = &self.strata[Self::stratum(total_kv)];
        let median = st.median?;
        if st.invalidated || now_ns.saturating_sub(st.observed_at_ns) >= ttl_ns {
            return None;
        }
        let state = if st.confirmed {
            ObservationState::Confirmed
        } else {
            ObservationState::SingleSample
        };
        Some((median, state))
    }

    /// Warm observation eligibility for initiating sibling contradiction: the observed KV
    /// stratum must have a confirmed fresh measurement independent of graph-level summary
    /// state. A pending spike in another stratum does not block initiation.
    fn warm_contradiction_measurement(
        &self,
        total_kv: u64,
        now_ns: u64,
        ttl_ns: u64,
    ) -> Option<u64> {
        match self.contradiction_measurement(total_kv, now_ns, ttl_ns)? {
            (value, ObservationState::Confirmed) => Some(value),
            _ => None,
        }
    }

    /// Derive the graph-level summary state from per-stratum truth:
    /// - any pending or invalidated stratum keeps the summary StaleSingleSample;
    /// - otherwise any confirmed stratum reports Confirmed;
    /// - otherwise a measured single-sample graph reports SingleSample.
    fn summary_state(&self) -> ObservationState {
        let mut any_measured = false;
        let mut any_confirmed = false;
        for st in &self.strata {
            if st.median.is_none() {
                continue;
            }
            any_measured = true;
            if st.pending_spike || st.invalidated {
                return ObservationState::StaleSingleSample;
            }
            if st.confirmed {
                any_confirmed = true;
            }
        }
        if !any_measured {
            ObservationState::Unmeasured
        } else if any_confirmed {
            ObservationState::Confirmed
        } else {
            ObservationState::SingleSample
        }
    }

    fn is_stratum_fresh(&self, total_kv: u64, now_ns: u64, ttl_ns: u64) -> bool {
        let s = Self::stratum(total_kv);
        let st = &self.strata[s];
        if st.median.is_some() {
            return !st.invalidated && now_ns.saturating_sub(st.observed_at_ns) < ttl_ns;
        }
        // An unmeasured stratum interpolates from populated sibling strata; treat it as
        // fresh whenever a non-invalidated sibling stratum is fresh so KV stratum crossings
        // stay pipelined.
        self.strata.iter().any(|sibling| {
            sibling.median.is_some()
                && !sibling.invalidated
                && now_ns.saturating_sub(sibling.observed_at_ns) < ttl_ns
        })
    }

    fn used_observed_at(
        medians: &[Option<u64>; DECODE_CTX_STRATA],
        observed_at_ns: &[u64; DECODE_CTX_STRATA],
        s: usize,
    ) -> Option<u64> {
        if medians[s].is_some() {
            return Some(observed_at_ns[s]);
        }
        let lower = (0..s).rev().find_map(|i| medians[i].map(|_| observed_at_ns[i]));
        let higher = ((s + 1)..DECODE_CTX_STRATA)
            .find_map(|i| medians[i].map(|_| observed_at_ns[i]));
        match (lower, higher) {
            (Some(lo), Some(hi)) => Some(lo.max(hi)),
            (Some(lo), None) => Some(lo),
            (None, Some(hi)) => Some(hi),
            (None, None) => None,
        }
    }

    fn stratum_observed_at_ns(
        &self,
        total_kv: u64,
        now_ns: u64,
        ttl_ns: u64,
    ) -> Option<u64> {
        let s = Self::stratum(total_kv);
        if self.strata[s].median.is_some() {
            return Some(self.strata[s].observed_at_ns);
        }
        let observed_at_ns: [u64; DECODE_CTX_STRATA] =
            std::array::from_fn(|i| self.strata[i].observed_at_ns);
        let fresh = self.fresh_medians_array(now_ns, ttl_ns);
        if fresh.iter().any(Option::is_some) {
            return Self::used_observed_at(&fresh, &observed_at_ns, s);
        }
        Self::used_observed_at(&self.medians_array(), &observed_at_ns, s)
    }

    fn predict_from_stratum(medians: &[Option<u64>; DECODE_CTX_STRATA], s: usize) -> Option<u64> {
        if let Some(exact) = medians[s] {
            return Some(exact);
        }
        let lower = (0..s).rev().find_map(|i| medians[i]);
        let higher = ((s + 1)..DECODE_CTX_STRATA).find_map(|i| medians[i]);
        match (lower, higher) {
            (Some(lo), Some(hi)) => Some(((u128::from(lo) + u128::from(hi) + 1) / 2) as u64),
            (Some(lo), None) => Some(lo),
            // Preserve the invariant that a measured graph never reverts to 0 ns (unknown).
            (None, Some(hi)) => Some(hi),
            (None, None) => None,
        }
    }

    fn predict_from_medians(medians: &[Option<u64>; DECODE_CTX_STRATA], total_kv: u64) -> Option<u64> {
        Self::predict_from_stratum(medians, Self::stratum(total_kv))
    }

    /// Fresh non-invalidated medians clamped only among themselves.
    fn fresh_medians_array(
        &self,
        now_ns: u64,
        ttl_ns: u64,
    ) -> [Option<u64>; DECODE_CTX_STRATA] {
        let mut fresh = [None; DECODE_CTX_STRATA];
        for i in 0..DECODE_CTX_STRATA {
            let st = &self.strata[i];
            if !st.invalidated
                && st.median.is_some()
                && now_ns.saturating_sub(st.observed_at_ns) < ttl_ns
            {
                fresh[i] = st.median;
            }
        }
        enforce_non_decreasing_medians(&mut fresh);
        fresh
    }

    /// Fresh non-invalidated medians clamped only among themselves. Returns `None` when
    /// no fresh measurements are available.
    fn fresh_medians_if_any(
        &self,
        now_ns: u64,
        ttl_ns: u64,
    ) -> Option<[Option<u64>; DECODE_CTX_STRATA]> {
        let fresh = self.fresh_medians_array(now_ns, ttl_ns);
        fresh.iter().any(Option::is_some).then_some(fresh)
    }

    fn predict_at(&self, total_kv: u64, now_ns: u64, ttl_ns: u64) -> Option<u64> {
        let s = Self::stratum(total_kv);
        if self.strata[s].invalidated {
            // Invalidated exact strata preserve their retained ranking cost but must not
            // participate in fresh interpolation or clamping of other strata.
            return self.strata[s].median;
        }
        if let Some(fresh) = self.fresh_medians_if_any(now_ns, ttl_ns) {
            return Self::predict_from_stratum(&fresh, s);
        }
        Self::predict_from_stratum(&self.medians_array(), s)
    }

    #[cfg(any(debug_assertions, test))]
    fn assert_invariants(&self) {
        let mut any_measured = false;
        let mut any_blocking = false;
        let mut any_confirmed = false;
        for st in &self.strata {
            if st.median.is_none() {
                assert!(!st.invalidated, "unmeasured stratum cannot be invalidated");
                assert!(!st.pending_spike, "unmeasured stratum cannot have a pending spike");
                assert!(!st.confirmed, "unmeasured stratum cannot be confirmed");
                continue;
            }
            any_measured = true;
            if st.pending_spike {
                assert!(st.invalidated, "pending spike stratum must be invalidated");
            }
            if st.invalidated {
                any_blocking = true;
            }
            if st.confirmed && !st.invalidated {
                any_confirmed = true;
            }
        }
        let expected = if !any_measured {
            ObservationState::Unmeasured
        } else if any_blocking {
            ObservationState::StaleSingleSample
        } else if any_confirmed {
            ObservationState::Confirmed
        } else {
            ObservationState::SingleSample
        };
        assert_eq!(self.summary_state(), expected, "per-stratum summary mismatch");
    }

    #[cfg(not(any(debug_assertions, test)))]
    fn assert_invariants(&self) {}
}

fn clamp_packed_round_shapes(shapes: &mut [PackedRoundShape]) {
    struct Snapshot {
        nanos: u64,
        medians: [Option<u64>; DECODE_CTX_STRATA],
        retained: [Option<u64>; DECODE_CTX_STRATA],
        invalidated: [bool; DECODE_CTX_STRATA],
    }
    let snapshot: Vec<Snapshot> = shapes
        .iter()
        .map(|shape| {
            let mut medians = shape.medians;
            for s in 0..DECODE_CTX_STRATA {
                if shape.invalidated[s] {
                    medians[s] = None;
                }
            }
            enforce_non_decreasing_medians(&mut medians);
            Snapshot {
                nanos: shape.nanos,
                medians,
                retained: shape.retained,
                invalidated: shape.invalidated,
            }
        })
        .collect();
    for (i, orig) in snapshot.iter().enumerate() {
        if orig.nanos == 0 {
            continue;
        }
        let mut clamped_nanos = orig.nanos;
        let mut base_retained = orig.retained;
        let mut base_medians = orig.medians;
        for (j, other) in snapshot.iter().enumerate() {
            if i == j || other.nanos == 0 {
                continue;
            }
            // Only clamp downward within the exact same (batch, drafts, width) packed ladder
            // so narrower packed capacities cannot exceed wider capacities in the same graph
            // family, without cross-clamping drafts=0 or unenabled width shapes. Invalidated
            // retained ranking measurements never alter another shape's fresh medians.
            if shapes[i].batch == shapes[j].batch
                && shapes[i].drafts == shapes[j].drafts
                && shapes[i].width == shapes[j].width
                && shapes[i].tokens <= shapes[j].tokens
            {
                clamped_nanos = clamped_nanos.min(other.nanos);
                for s in 0..DECODE_CTX_STRATA {
                    if orig.invalidated[s] || other.invalidated[s] {
                        continue;
                    }
                    if let (Some(a), Some(b)) = (base_retained[s], other.retained[s]) {
                        base_retained[s] = Some(a.min(b));
                    }
                }
                for (dst, &other_median) in base_medians.iter_mut().zip(&other.medians) {
                    if let (Some(a), Some(b)) = (*dst, other_median) {
                        *dst = Some(a.min(b));
                    }
                }
            }
        }
        // Cross-stratum anti-discount: when a dominated shape `i` lacks a fresh measurement at
        // stratum `s` while a dominating shape `j` has fresh measurements at both `s` (`j_hi`)
        // and a lower stratum (`j_lo < j_hi`), scale `i`'s nearest lower fresh median
        // proportionally so a 0k-only narrow shape cannot undercut a wider shape measured at
        // deep KV. Retained or invalidated medians are never eligible to influence other shapes.
        let mut clamped_medians = base_medians;
        for s in 0..DECODE_CTX_STRATA {
            if orig.invalidated[s] || base_medians[s].is_some() {
                continue;
            }
            let Some((s_i, i_lo)) = (0..s).rev().find_map(|k| base_medians[k].map(|v| (k, v)))
            else {
                continue;
            };
            let mut lifted: Option<u64> = None;
            let mut cap_at_s: Option<u64> = None;
            for (j, other) in snapshot.iter().enumerate() {
                if i == j || other.nanos == 0 || other.invalidated[s] {
                    continue;
                }
                if shapes[i].batch == shapes[j].batch
                    && shapes[i].tokens <= shapes[j].tokens
                    && shapes[i].drafts <= shapes[j].drafts
                    && shapes[i].width <= shapes[j].width
                {
                    let Some(j_hi) = other.medians[s] else {
                        continue;
                    };
                    cap_at_s = Some(cap_at_s.map_or(j_hi, |c| c.min(j_hi)));
                    let j_lo = other.medians[s_i]
                        .or_else(|| ((s_i + 1)..s).find_map(|k| other.medians[k]))
                        .or_else(|| (0..s_i).rev().find_map(|k| other.medians[k]));
                    if let Some(j_lo) = j_lo
                        && j_lo > 0
                        && j_hi > j_lo
                    {
                        let scaled = ((u128::from(i_lo) * u128::from(j_hi)) / u128::from(j_lo))
                            .min(u128::from(u64::MAX)) as u64;
                        let floored = scaled.max(i_lo).min(j_hi);
                        lifted = Some(lifted.map_or(floored, |cur| cur.max(floored)));
                    }
                }
            }
            if let Some(val) = lifted {
                let val = cap_at_s.map_or(val, |c| val.min(c));
                let predicted_without = DecodeCostModel::predict_from_stratum(&base_medians, s);
                if predicted_without.is_none_or(|pred| pred < val) {
                    clamped_medians[s] = Some(val);
                }
            }
        }
        enforce_non_decreasing_medians(&mut clamped_medians);
        shapes[i].nanos = clamped_nanos;
        shapes[i].medians = clamped_medians;
        shapes[i].retained = base_retained;
    }
}

#[cfg(test)]
impl DecodeCostModel {
    fn predict(&self, total_kv: u64) -> Option<u64> {
        Self::predict_from_medians(&self.medians_array(), total_kv)
    }
}

const PREFILL_FILL_STRATA: usize = 4;
const PREFILL_NEAR_FULL_MIN_FILL: f64 = 0.85;
const PREFILL_CTX_STRATA: usize = 3;
const PREFILL_STRATA: usize = PREFILL_FILL_STRATA * PREFILL_CTX_STRATA;
const PREFILL_CTX_SCALE: f64 = 4096.0;
const PREFILL_MAX_UPWARD_EXTRAPOLATION: f64 = 4.0;

#[derive(Clone, Copy, Debug)]
pub(super) struct FullChunkAffine {
    pub exact_constant_ns: Option<u64>,
    pub intercept_ns: f64,
    pub slope_per_pos_ns: f64,
}

fn clamp_nanos(value: f64) -> u64 {
    if !value.is_finite() || value <= 1.0 {
        1
    } else if value >= u64::MAX as f64 {
        u64::MAX
    } else {
        value.round() as u64
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct PrefillPredictor {
    capacity: usize,
    constant_nanos: Option<u64>,
    theta: [f64; 3],
    pos_u_min: f64,
    pos_u_max: f64,
    t_at_umin: f64,
    pos_t_at_umax: f64,
    pos_h_at_umax: f64,
    full_cap_nanos: u64,
    has_zero_fill: bool,
    has_deep_context: bool,
}

impl PrefillPredictor {
    pub fn constant(capacity: usize, nanos: u64) -> Self {
        let nanos_f = nanos as f64;
        Self {
            capacity: capacity.max(1),
            constant_nanos: Some(nanos),
            theta: [nanos_f, 0.0, 0.0],
            pos_u_min: 1.0,
            pos_u_max: 1.0,
            t_at_umin: nanos_f,
            pos_t_at_umax: nanos_f,
            pos_h_at_umax: 0.0,
            full_cap_nanos: 0,
            has_zero_fill: false,
            has_deep_context: false,
        }
    }

    pub fn is_constant(&self) -> bool {
        self.constant_nanos.is_some()
    }

    #[cfg(test)]
    pub fn constant_ns(&self) -> Option<u64> {
        self.constant_nanos
    }

    pub fn has_positive_fill(&self) -> bool {
        self.pos_u_max > 0.0
    }

    pub fn has_deep_context(&self) -> bool {
        self.has_deep_context
    }

    pub fn context_slope_per_token(self) -> Option<f64> {
        (self.has_deep_context && self.theta[2] > 0.0 && self.theta[2].is_finite())
            .then_some(self.theta[2] / self.capacity.max(1) as f64)
    }

    pub fn with_borrowed_context_slope(mut self, theta2: f64) -> Self {
        if !self.has_deep_context && self.pos_u_max > 0.0 && theta2 > 0.0 && theta2.is_finite() {
            // Preserve the fitted duration at the deepest observed nonzero-context point while
            // moving the slope into theta_2, so start_position = 0 is de-biased by removing the
            // borrowed context term instead of leaving theta_0 at the context-inflated fit.
            let delta = theta2 - self.theta[2];
            if self.has_zero_fill && self.theta[0] > 0.0 {
                // A measured zero-fill (decode-only) observation anchors theta_0. Borrowing a
                // context slope must not move that intercept (which would corrupt Mixed
                // decode-only pricing). Absorb the borrowed term in the fill slope theta_1
                // instead, preserving both the zero-fill anchor and the observed point at
                // (pos_u_max, pos_h_at_umax); borrow only as much slope as theta_1 can absorb.
                if delta > 0.0 {
                    let needed_fill = delta * self.pos_h_at_umax / self.pos_u_max;
                    if needed_fill <= self.theta[1] {
                        self.theta[1] -= needed_fill;
                        self.theta[2] = theta2;
                    } else {
                        self.theta[2] += self.theta[1] * self.pos_u_max / self.pos_h_at_umax;
                        self.theta[1] = 0.0;
                    }
                } else if delta < 0.0 {
                    self.theta[1] -= delta * self.pos_h_at_umax / self.pos_u_max;
                    self.theta[2] = theta2;
                }
            } else {
                self.theta[0] = (self.theta[0] - delta * self.pos_h_at_umax).max(0.0);
                self.theta[2] = theta2;
            }
            self.constant_nanos = None;
        }
        self
    }

    /// Returns whether positive-fill observations reach the near-full stratum
    /// (`pos_u_max > PREFILL_NEAR_FULL_MIN_FILL`), anchoring full-chunk duration without
    /// long-range upward extrapolation.
    fn has_near_full_observation(&self) -> bool {
        self.pos_u_max > PREFILL_NEAR_FULL_MIN_FILL
    }

    fn upward_extrapolation_floor(&self, u: f64) -> f64 {
        if self.pos_u_max > 0.0
            && (self.pos_u_max - self.pos_u_min) < 0.15
            && u > self.pos_u_max
        {
            self.pos_t_at_umax * (u / self.pos_u_max).min(PREFILL_MAX_UPWARD_EXTRAPOLATION)
        } else {
            0.0
        }
    }

    fn extrapolation_cap(&self, u: f64) -> Option<f64> {
        if self.full_cap_nanos == 0 || self.has_near_full_observation() || u <= self.pos_u_max {
            return None;
        }
        // Fixed graph overhead makes zero-intercept or low-fill secant scaling overestimate
        // full-chunk duration. Hold extrapolation at `full_cap_nanos` while `pos_t_at_umax`
        // stays within it, and extend continuously above `full_cap_nanos` on genuine slowdowns.
        let cap = self.full_cap_nanos as f64;
        let bound = if self.pos_t_at_umax <= cap {
            cap
        } else {
            let scale = (u / self.pos_u_max).min(PREFILL_MAX_UPWARD_EXTRAPOLATION);
            cap + (self.pos_t_at_umax - cap) * scale
        };
        Some(bound.max(self.theta[0] + self.theta[1] * self.pos_u_max))
    }

    fn base_cost(&self, u: f64) -> f64 {
        let mut base = (self.theta[0] + self.theta[1] * u).max(self.upward_extrapolation_floor(u));
        if let Some(cap) = self.extrapolation_cap(u) {
            base = base.min(cap);
        }
        base
    }

    /// Affine representation of full-chunk (`work == capacity`) duration as a function of
    /// `start_position`: `intercept_ns + slope_per_pos_ns * start_position`.
    pub fn full_chunk_affine(&self) -> FullChunkAffine {
        if let Some(nanos) = self.constant_nanos {
            return FullChunkAffine {
                exact_constant_ns: Some(nanos),
                intercept_ns: nanos as f64,
                slope_per_pos_ns: 0.0,
            };
        }
        if self.pos_u_max <= 0.0 {
            return FullChunkAffine {
                exact_constant_ns: Some(0),
                intercept_ns: 0.0,
                slope_per_pos_ns: 0.0,
            };
        }
        let intercept = self.base_cost(1.0);
        let slope = self.theta[2] / PREFILL_CTX_SCALE;
        if slope == 0.0 {
            let nanos = self.predict(self.capacity, 0);
            FullChunkAffine {
                exact_constant_ns: Some(nanos),
                intercept_ns: nanos as f64,
                slope_per_pos_ns: 0.0,
            }
        } else {
            FullChunkAffine {
                exact_constant_ns: None,
                intercept_ns: intercept,
                slope_per_pos_ns: slope,
            }
        }
    }

    pub fn predict(&self, work: usize, start_position: u64) -> u64 {
        if let Some(nanos) = self.constant_nanos {
            return nanos;
        }
        if work == 0 {
            // Only trust NNLS intercept `theta[0]` when an actual zero-fill sample anchors it;
            // barely sub-linear positive-fill pairs can otherwise fit a tiny positive intercept
            // and collapse decode-only pricing toward 1 ns.
            let base = if self.has_zero_fill && self.theta[0] > 0.0 && self.theta[0].is_finite() {
                self.theta[0]
            } else {
                self.t_at_umin
            };
            return clamp_nanos(base);
        }
        if self.pos_u_max <= 0.0 {
            // Only zero-fill (decode-only) samples have been observed; positive-fill duration
            // remains unmeasured (0 ns) until a positive-fill step executes.
            return 0;
        }
        let cap = self.capacity.max(1);
        let u = work.clamp(1, cap) as f64 / cap as f64;
        let h = u * (start_position as f64 / PREFILL_CTX_SCALE);
        // Bounded constant-throughput upward guard when only a narrow positive-fill regime has
        // been observed (`pos_u_max - pos_u_min < 0.15`), capped at the retained near-full
        // baseline until a near-full observation exists, preventing partial fills from discounting
        // full-chunk cost while avoiding uncapped post-TTL lockout on large capacities.
        let base = self.base_cost(u);
        clamp_nanos(base + self.theta[2] * h)
    }
}

#[derive(Clone, Copy)]
struct Ring9<T> {
    samples: [T; 9],
    len: usize,
    next: usize,
}

impl<T: Copy + Default> Default for Ring9<T> {
    fn default() -> Self {
        Self {
            samples: [T::default(); 9],
            len: 0,
            next: 0,
        }
    }
}

impl<T: Copy + Default> Ring9<T> {
    fn push(&mut self, value: T) {
        self.samples[self.next] = value;
        self.next = (self.next + 1) % self.samples.len();
        self.len = (self.len + 1).min(self.samples.len());
    }

    fn reset(&mut self) {
        *self = Self::default();
    }

    fn sorted_by(&self, mut cmp: impl FnMut(&T, &T) -> std::cmp::Ordering) -> ([T; 9], usize) {
        let mut ordered = self.samples;
        ordered[..self.len].sort_unstable_by(&mut cmp);
        (ordered, self.len)
    }
}

#[derive(Clone, Copy, Default)]
struct PrefillSample {
    nanos: u64,
    u: f64,
    h: f64,
}

#[derive(Clone, Copy, Default)]
struct PrefillBucket {
    ring: Ring9<PrefillSample>,
}

impl PrefillBucket {
    fn observe(&mut self, sample: PrefillSample) {
        self.ring.push(sample);
    }

    fn median(&self) -> Option<(f64, f64, f64)> {
        let (ordered, len) = self.ring.sorted_by(|a, b| {
            a.nanos
                .cmp(&b.nanos)
                .then_with(|| a.u.total_cmp(&b.u))
                .then_with(|| a.h.total_cmp(&b.h))
        });
        if len == 0 {
            return None;
        }
        let mid = len / 2;
        if len % 2 == 0 {
            let lo = ordered[mid - 1];
            let hi = ordered[mid];
            let nanos = ((u128::from(lo.nanos) + u128::from(hi.nanos) + 1) / 2) as f64;
            Some((nanos, 0.5 * (lo.u + hi.u), 0.5 * (lo.h + hi.h)))
        } else {
            let s = ordered[mid];
            Some((s.nanos as f64, s.u, s.h))
        }
    }
}

#[derive(Clone)]
struct PrefillCostModel {
    capacity: usize,
    zero_fill: PrefillBucket,
    strata: [PrefillBucket; PREFILL_STRATA],
    predictor: Option<PrefillPredictor>,
    /// Most recent near-full (`pos_u_max > PREFILL_NEAR_FULL_MIN_FILL`) zero-context full-chunk
    /// duration, de-biased with a borrowed peer context slope when observed in a single context
    /// stratum at nonzero position.
    last_measured_full_nanos: u64,
}

impl PrefillCostModel {
    fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            zero_fill: PrefillBucket::default(),
            strata: [PrefillBucket::default(); PREFILL_STRATA],
            predictor: None,
            last_measured_full_nanos: 0,
        }
    }

    #[cfg(test)]
    fn reset_with_full(&mut self, nanos: u64) {
        self.zero_fill = PrefillBucket::default();
        self.strata = [PrefillBucket::default(); PREFILL_STRATA];
        self.last_measured_full_nanos = nanos;
        if nanos == 0 {
            self.predictor = None;
            return;
        }
        self.strata[(PREFILL_FILL_STRATA - 1) * PREFILL_CTX_STRATA]
            .observe(PrefillSample { nanos, u: 1.0, h: 0.0 });
        self.predictor = Some(PrefillPredictor::constant(self.capacity, nanos));
    }

    /// Records a prefill or mixed-graph replay sample and returns the fitted full-fill,
    /// zero-context prediction (`predict(capacity, 0)`), which `Estimate::nanos` and
    /// telemetry (`SubmittedTiming.retained_ns`) retain as the graph's baseline duration.
    fn observe(&mut self, nanos: u64, work: usize, start_position: u64, fresh: bool) -> u64 {
        if !fresh {
            self.zero_fill = PrefillBucket::default();
            self.strata = [PrefillBucket::default(); PREFILL_STRATA];
        }
        if work == 0 {
            self.zero_fill
                .observe(PrefillSample { nanos, u: 0.0, h: 0.0 });
        } else {
            let cap = self.capacity.max(1);
            let u = work.clamp(1, cap) as f64 / cap as f64;
            let h = u * (start_position as f64 / PREFILL_CTX_SCALE);
            let fill_bin = if u <= 0.0625 {
                0
            } else if u <= 0.45 {
                1
            } else if u <= PREFILL_NEAR_FULL_MIN_FILL {
                2
            } else {
                3
            };
            let ctx_bin = if start_position < 4096 {
                0
            } else if start_position < 32768 {
                1
            } else {
                2
            };
            self.strata[fill_bin * PREFILL_CTX_STRATA + ctx_bin]
                .observe(PrefillSample { nanos, u, h });
        }
        let predictor = self.fit();
        self.predictor = Some(predictor);
        if predictor.has_positive_fill() {
            let full = predictor.predict(self.capacity, 0);
            if predictor.has_near_full_observation() {
                self.last_measured_full_nanos = full;
            }
            full
        } else {
            predictor.predict(0, 0)
        }
    }

    fn fit(&self) -> PrefillPredictor {
        let mut pts = [(0.0f64, 0.0f64, 0.0f64); PREFILL_STRATA + 1];
        let mut n = 0usize;
        let mut u_min = f64::INFINITY;
        let mut t_at_umin = 0.0f64;
        let mut h_at_umin = f64::INFINITY;
        let mut pos_u_min = f64::INFINITY;
        let mut pos_u_max = 0.0f64;
        let mut pos_t_at_umax = 0.0f64;
        let mut pos_h_at_umax = f64::INFINITY;
        let mut has_zero_fill = false;
        let mut has_deep_context = false;
        let mut record_point = |t: f64, u: f64, h: f64| {
            pts[n] = (t, u, h);
            n += 1;
            if u < u_min - 1e-12 || ((u - u_min).abs() <= 1e-12 && h < h_at_umin) {
                u_min = u;
                t_at_umin = t;
                h_at_umin = h;
            }
            if u > 0.0 {
                if u < pos_u_min - 1e-12 {
                    pos_u_min = u;
                }
                if u > pos_u_max + 1e-12 || ((u - pos_u_max).abs() <= 1e-12 && h < pos_h_at_umax) {
                    pos_u_max = u;
                    pos_t_at_umax = t;
                    pos_h_at_umax = h;
                }
            }
        };
        if let Some((t, u, h)) = self.zero_fill.median()
            && t > 0.0
            && t.is_finite()
        {
            has_zero_fill = true;
            record_point(t, u, h);
        }
        for (stratum_idx, bucket) in self.strata.iter().enumerate() {
            let Some((t, u, h)) = bucket.median() else {
                continue;
            };
            if t <= 0.0 || !t.is_finite() {
                continue;
            }
            if stratum_idx % PREFILL_CTX_STRATA > 0 {
                has_deep_context = true;
            }
            record_point(t, u, h);
        }
        if n == 0 {
            return PrefillPredictor::constant(self.capacity, 1);
        }
        let pts = &pts[..n];
        // Normal equations for relative-error weighted NNLS:
        // minimize sum_s ((theta_0 + theta_1*u_s + theta_2*h_s - t_s) / t_s)^2, theta >= 0.
        let mut ata = [[0.0f64; 3]; 3];
        let mut atb = [0.0f64; 3];
        for &(t, u, h) in pts {
            let inv = 1.0 / t;
            let row = [inv, u * inv, h * inv];
            for i in 0..3 {
                atb[i] += row[i];
                for j in 0..3 {
                    ata[i][j] += row[i] * row[j];
                }
            }
        }
        let fallback_t = if pos_u_max > 0.0 { pos_t_at_umax } else { t_at_umin };
        let mut best_theta = [fallback_t, 0.0, 0.0];
        let mut best_sse = f64::INFINITY;
        let mut best_params = usize::MAX;
        for mask in 1u8..8u8 {
            let mut idx = [0usize; 3];
            let mut k = 0usize;
            for j in 0..3 {
                if mask & (1 << j) != 0 {
                    idx[k] = j;
                    k += 1;
                }
            }
            let Some(sol) = solve_small_spd(&ata, &atb, &idx[..k]) else {
                continue;
            };
            if sol[..k].iter().any(|&v| !v.is_finite() || v < -1e-9) {
                continue;
            }
            let mut theta = [0.0f64; 3];
            for pos in 0..k {
                theta[idx[pos]] = sol[pos].max(0.0);
            }
            let sse: f64 = pts
                .iter()
                .map(|&(t, u, h)| {
                    let err = (theta[0] + theta[1] * u + theta[2] * h - t) / t;
                    err * err
                })
                .sum();
            let better = sse + 1e-12 < best_sse
                || ((sse - best_sse).abs() <= 1e-12 && k < best_params);
            if better {
                best_sse = sse;
                best_theta = theta;
                best_params = k;
            }
        }
        let wide_or_full_positive =
            pos_u_max > 0.0 && (pos_u_max >= 1.0 - 1e-9 || (pos_u_max - pos_u_min) >= 0.15);
        let constant_nanos = (best_theta[1] == 0.0
            && best_theta[2] == 0.0
            && wide_or_full_positive)
            .then_some(clamp_nanos(best_theta[0]));
        PrefillPredictor {
            capacity: self.capacity,
            constant_nanos,
            theta: best_theta,
            pos_u_min: if pos_u_max > 0.0 { pos_u_min } else { 0.0 },
            pos_u_max,
            t_at_umin,
            pos_t_at_umax,
            pos_h_at_umax: if pos_h_at_umax.is_finite() { pos_h_at_umax } else { 0.0 },
            full_cap_nanos: self.last_measured_full_nanos,
            has_zero_fill,
            has_deep_context,
        }
    }
}

fn solve_small_spd(a: &[[f64; 3]; 3], b: &[f64; 3], idx: &[usize]) -> Option<[f64; 3]> {
    let mut out = [0.0f64; 3];
    match idx.len() {
        1 => {
            let i = idx[0];
            if a[i][i] <= 1e-30 {
                return None;
            }
            out[0] = b[i] / a[i][i];
            Some(out)
        }
        2 => {
            let (i, j) = (idx[0], idx[1]);
            let (a00, a01, a11) = (a[i][i], a[i][j], a[j][j]);
            let det = a00 * a11 - a01 * a01;
            if det <= 1e-18 * (a00 * a11).max(1e-30) {
                return None;
            }
            out[0] = (b[i] * a11 - b[j] * a01) / det;
            out[1] = (a00 * b[j] - a01 * b[i]) / det;
            Some(out)
        }
        3 => {
            let mut m = [[0.0f64; 4]; 3];
            for r in 0..3 {
                for c in 0..3 {
                    m[r][c] = a[idx[r]][idx[c]];
                }
                m[r][3] = b[idx[r]];
            }
            let scale = (m[0][0] * m[1][1] * m[2][2]).max(1e-30);
            let mut det = 1.0;
            for col in 0..3 {
                let mut pivot = col;
                for r in (col + 1)..3 {
                    if m[r][col].abs() > m[pivot][col].abs() {
                        pivot = r;
                    }
                }
                if pivot != col {
                    m.swap(col, pivot);
                }
                let diag = m[col][col];
                if diag.abs() <= 1e-30 {
                    return None;
                }
                det *= diag.abs();
                for r in (col + 1)..3 {
                    let factor = m[r][col] / diag;
                    for c in col..4 {
                        m[r][c] -= factor * m[col][c];
                    }
                }
            }
            if det <= 1e-18 * scale {
                return None;
            }
            for r in (0..3).rev() {
                let mut rhs = m[r][3];
                for c in (r + 1)..3 {
                    rhs -= m[r][c] * out[c];
                }
                out[r] = rhs / m[r][r];
            }
            Some(out)
        }
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum ObservationState {
    /// No valid observation in the current freshness epoch.
    #[default]
    Unmeasured,
    /// One observation in the current freshness epoch; eligible for early staleness if a
    /// confirmed warm sibling in the same batch is substantially faster.
    SingleSample,
    /// Single-sample or isolated-spike observation marked stale after a warm sibling
    /// contradicted it or a post-TTL spike needs confirmation, keeping its measured cost
    /// for ranking until a follow-up observation confirms it.
    StaleSingleSample,
    /// Confirmed by repeated fresh observations, a completed recheck, or test setup.
    Confirmed,
}

/// How a speculative replay updates its retained replay window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ObservationUpdate {
    /// Insert the sample into the existing replay window.
    Keep,
    /// Replace the replay window with the sample.
    Reset,
    /// Keep the pre-spike replay window and medians unchanged while the spike awaits a
    /// confirming replay.
    Hold,
}

struct Estimate {
    nanos: u64,
    replays: ReplayTimes,
    prefill: Option<PrefillCostModel>,
    decode: Option<DecodeCostModel>,
    observed_at_ns: u64,
    last_attempt_ns: u64,
    state: ObservationState,
}

#[derive(Clone, Default)]
struct ReplayTimes {
    ring: Ring9<u64>,
    post_ttl_slow_streak: u8,
}

impl ReplayTimes {
    fn median(&self) -> u64 {
        let (ordered, len) = self.ring.sorted_by(u64::cmp);
        let middle = len / 2;
        if len % 2 == 0 {
            ((u128::from(ordered[middle - 1]) + u128::from(ordered[middle]) + 1) / 2) as u64
        } else {
            ordered[middle]
        }
    }

    fn observe(&mut self, sample: u64, fresh: bool) -> u64 {
        self.post_ttl_slow_streak = 0;
        if !fresh {
            self.ring.reset();
        }
        self.ring.push(sample);
        self.median()
    }

    /// Post-TTL reset that anchors two copies of the prior warm median alongside a slower
    /// sample so a single transient stall cannot displace a warm median, while a 2nd
    /// consecutive slow sample (whether in-TTL or separated by `> ttl_ns` under periodic
    /// `RefreshStart` probing) adopts the sustained shift cleanly.
    fn observe_damped_reset(&mut self, prev: u64, sample: u64) -> u64 {
        self.ring.reset();
        if self.post_ttl_slow_streak == 0 {
            self.post_ttl_slow_streak = 1;
            self.ring.push(prev);
            self.ring.push(prev);
            self.ring.push(sample);
        } else {
            self.post_ttl_slow_streak = 0;
            self.ring.push(sample);
        }
        self.median()
    }
}

impl Estimate {
    fn fresh(&self, now_ns: u64, ttl_ns: u64) -> bool {
        self.nanos != 0
            && self.state != ObservationState::StaleSingleSample
            && now_ns.saturating_sub(self.observed_at_ns) < ttl_ns
    }

    fn fresh_for_kv(&self, now_ns: u64, ttl_ns: u64, total_kv: u64) -> bool {
        if self.nanos == 0 {
            return false;
        }
        if let Some(model) = self.decode.as_ref() {
            model.is_stratum_fresh(total_kv, now_ns, ttl_ns)
        } else {
            self.fresh(now_ns, ttl_ns)
        }
    }

    /// Exact KV-stratum measurement eligible for sibling contradiction comparison, with its
    /// per-stratum confirmation state. A pending spike in another stratum keeps the graph-level
    /// summary StaleSingleSample but does not shield an independently measured fresh stratum.
    fn contradiction_measurement(
        &self,
        now_ns: u64,
        ttl_ns: u64,
        total_kv: u64,
    ) -> Option<(u64, ObservationState)> {
        if self.nanos == 0 {
            return None;
        }
        if let Some(model) = self.decode.as_ref() {
            model.contradiction_measurement(total_kv, now_ns, ttl_ns)
        } else {
            self.fresh(now_ns, ttl_ns)
                .then_some((self.nanos, self.state))
        }
    }

    /// Warm measurement eligible to initiate contradiction for its observed KV stratum.
    fn warm_contradiction_measurement(
        &self,
        now_ns: u64,
        ttl_ns: u64,
        total_kv: u64,
    ) -> Option<u64> {
        if self.nanos == 0 {
            return None;
        }
        if let Some(model) = self.decode.as_ref() {
            model.warm_contradiction_measurement(total_kv, now_ns, ttl_ns)
        } else {
            (self.state == ObservationState::Confirmed && self.fresh(now_ns, ttl_ns))
                .then_some(self.nanos)
        }
    }
}

struct FixedEstimate {
    nanos: u64,
    replays: ReplayTimes,
    observed_at_ns: u64,
    last_attempt_ns: u64,
}

impl FixedEstimate {
    fn fresh(&self, now_ns: u64, ttl_ns: u64) -> bool {
        self.nanos != 0 && now_ns.saturating_sub(self.observed_at_ns) < ttl_ns
    }
}

pub(super) struct FixedCostTable<K: Copy + Eq + std::hash::Hash> {
    entries: Vec<(K, FixedEstimate)>,
    index: std::collections::HashMap<K, usize>,
    now_ns: u64,
    ttl_ns: u64,
}

impl<K: Copy + Eq + std::hash::Hash> FixedCostTable<K> {
    pub fn new(keys: impl IntoIterator<Item = K>, ttl_ns: u64) -> Result<Self> {
        let mut entries = Vec::new();
        let mut index = std::collections::HashMap::new();
        for key in keys {
            if index.insert(key, entries.len()).is_some() {
                return Err("prepared graphs require unique shapes".into());
            }
            entries.push((
                key,
                FixedEstimate {
                    nanos: 0,
                    replays: ReplayTimes::default(),
                    observed_at_ns: 0,
                    last_attempt_ns: 0,
                },
            ));
        }
        Ok(Self {
            entries,
            index,
            now_ns: 0,
            ttl_ns,
        })
    }

    pub fn advance_to(&mut self, now_ns: u64, ttl_ns: u64) {
        self.now_ns = now_ns;
        self.ttl_ns = ttl_ns;
    }

    pub fn duration(&self, key: K) -> Option<u64> {
        self.entry(key).map(|estimate| estimate.nanos)
    }

    pub fn is_fresh(&self, key: K) -> bool {
        self.is_fresh_at(key, self.now_ns)
    }

    pub fn is_fresh_at(&self, key: K, now_ns: u64) -> bool {
        let now_ns = self.now_ns.max(now_ns);
        self.entry(key)
            .is_some_and(|estimate| estimate.fresh(now_ns, self.ttl_ns))
    }

    pub fn stale_keys(&self) -> impl Iterator<Item = K> + '_ {
        self.stale_keys_at(self.now_ns)
    }

    pub fn stale_keys_at(&self, now_ns: u64) -> impl Iterator<Item = K> + '_ {
        let now_ns = self.now_ns.max(now_ns);
        self.entries
            .iter()
            .filter(move |(_, estimate)| estimate.nanos != 0 && !estimate.fresh(now_ns, self.ttl_ns))
            .map(|(key, _)| *key)
    }

    pub fn refresh_order(&self, key: K) -> u64 {
        self.entry(key)
            .map_or(0, |estimate| estimate.observed_at_ns.max(estimate.last_attempt_ns))
    }

    pub fn record_attempt(&mut self, key: K) {
        if let Some(&index) = self.index.get(&key) {
            self.entries[index].1.last_attempt_ns = self.now_ns;
        }
    }

    pub fn observation(&self, key: K) -> Option<(u64, Option<u64>, bool)> {
        self.entry(key).map(|estimate| {
            (
                estimate.nanos,
                (estimate.nanos != 0).then_some(estimate.observed_at_ns),
                estimate.fresh(self.now_ns, self.ttl_ns),
            )
        })
    }

    pub fn observe(&mut self, key: K, timing: ExecutionTiming) -> Option<u64> {
        let sample = gpu_sample_ns(timing)?;
        let &index = self.index.get(&key)?;
        let estimate = &mut self.entries[index].1;
        let fresh = estimate.fresh(self.now_ns, self.ttl_ns);
        estimate.nanos = estimate.replays.observe(sample, fresh);
        estimate.observed_at_ns = self.now_ns;
        Some(estimate.nanos)
    }

    #[cfg(test)]
    pub fn set_measured(&mut self, key: K, nanos: u64) {
        if let Some(&index) = self.index.get(&key) {
            let estimate = &mut self.entries[index].1;
            estimate.nanos = nanos;
            if nanos > 0 {
                estimate.replays.observe(nanos, false);
                estimate.observed_at_ns = self.now_ns;
            }
        }
    }

    fn entry(&self, key: K) -> Option<&FixedEstimate> {
        self.index.get(&key).map(|&index| &self.entries[index].1)
    }
}

fn kind_index(kind: GraphKind) -> Option<usize> {
    match kind {
        GraphKind::Init => Some(0),
        GraphKind::Restore => Some(1),
        GraphKind::Snapshot => Some(2),
        GraphKind::Prefill => Some(3),
        GraphKind::TerminalPrefill => Some(4),
        GraphKind::ScoredPrefill => Some(5),
        GraphKind::Decode => Some(6),
        GraphKind::Speculative => Some(7),
        GraphKind::Mixed => Some(8),
        GraphKind::Resume => Some(9),
        GraphKind::Vision => Some(10),
        GraphKind::DiffusionEncode
        | GraphKind::DiffusionDenoise
        | GraphKind::DiffusionDecode => None,
    }
}

fn prefill_kind_slot(kind: GraphKind) -> Option<usize> {
    match kind {
        GraphKind::Prefill => Some(0),
        GraphKind::TerminalPrefill => Some(1),
        GraphKind::ScoredPrefill => Some(2),
        _ => None,
    }
}

#[derive(Clone, Copy)]
struct MixedContextSlope {
    batch: usize,
    width: usize,
    prefill: usize,
    slope: f64,
    observed_at_ns: u64,
}

/// Maximum consecutive active-age cold-seed completions without a usable GPU
/// timing sample before cold discovery falls back to natural fit (after
/// yielding once more to any eligible age-priced service lane).
const MAX_COLD_SEED_MISSES: u8 = 2;

#[derive(Clone, Copy, Default)]
struct ColdSeedState {
    backed_off: bool,
    consecutive_misses: u8,
}

impl ColdSeedState {
    fn arm(&mut self) {
        self.backed_off = true;
        self.consecutive_misses = self.consecutive_misses.saturating_add(1);
    }

    fn reset(&mut self) {
        self.backed_off = false;
        self.consecutive_misses = 0;
    }

    fn exhausted(self) -> bool {
        self.consecutive_misses >= MAX_COLD_SEED_MISSES
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct PrefillDiscoveryAvailability {
    pub has_measured_decode: bool,
    pub has_measured_ordinary_prefill: bool,
    pub has_measured_scored_prefill: bool,
    pub ordinary_cold_seed_backed_off: bool,
    pub scored_cold_seed_backed_off: bool,
    pub ordinary_cold_seed_exhausted: bool,
    pub scored_cold_seed_exhausted: bool,
    pub yield_backed_off_cold_seed: bool,
}

impl PrefillDiscoveryAvailability {
    pub fn has_measured_prefill_peer(self, kind: GraphKind) -> bool {
        match kind {
            GraphKind::Prefill | GraphKind::TerminalPrefill => self.has_measured_ordinary_prefill,
            GraphKind::ScoredPrefill => self.has_measured_scored_prefill,
            _ => false,
        }
    }

    pub fn cold_seed_backed_off(self, kind: GraphKind) -> bool {
        match kind {
            GraphKind::Prefill | GraphKind::TerminalPrefill => self.ordinary_cold_seed_backed_off,
            GraphKind::ScoredPrefill => self.scored_cold_seed_backed_off,
            _ => false,
        }
    }

    pub fn cold_seed_exhausted(self, kind: GraphKind) -> bool {
        match kind {
            GraphKind::Prefill | GraphKind::TerminalPrefill => self.ordinary_cold_seed_exhausted,
            GraphKind::ScoredPrefill => self.scored_cold_seed_exhausted,
            _ => false,
        }
    }
}

#[derive(Default)]
pub(super) struct ActionCosts {
    entries: Vec<(Key, Estimate)>,
    index: std::collections::HashMap<Key, usize>,
    batches: [Vec<usize>; 11],
    packed_round_durations: Vec<Vec<Option<u64>>>,
    /// Per prefill kind, measured `(capacity, theta_2 / capacity, observed_at_ns)` peers
    /// sorted descending by `capacity` so unmeasured-at-deep-context smaller capacities can
    /// borrow KV-attention scaling from strictly larger fresh peers without extra lookups.
    prefill_context_slopes: [Vec<(usize, f64, u64)>; 3],
    /// Measured peers for `GraphKind::Mixed`, sorted descending by `prefill`.
    mixed_context_slopes: Vec<MixedContextSlope>,
    measured_decode_count: usize,
    measured_ordinary_prefill_count: usize,
    measured_scored_prefill_count: usize,
    ordinary_cold_seed: ColdSeedState,
    scored_cold_seed: ColdSeedState,
    now_ns: u64,
    ttl_ns: u64,
}

impl ActionCosts {
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(test)]
    pub fn set_measured(&mut self, step: &ScheduledStep, nanos: u64) {
        let key = Key {
            drafts: step.draft_tokens,
            kind: step.kind,
            batch: step.batch_capacity,
            tokens: step.token_capacity,
            prefill: step.prefill_capacity(),
            packed: step.packed_token_capacity,
        };
        let was_measured = {
            let estimate = &mut self.entries[self.index[&key]].1;
            let was = estimate.nanos > 0;
            estimate.nanos = nanos;
            estimate.replays.observe(nanos, false);
            if let Some(model) = estimate.prefill.as_mut() {
                model.reset_with_full(nanos);
            }
            if let Some(model) = estimate.decode.as_mut() {
                model.reset_constant(nanos, self.now_ns);
            }
            estimate.observed_at_ns = self.now_ns;
            estimate.state = ObservationState::Confirmed;
            was
        };
        let is_measured = nanos > 0;
        self.update_measured_counts(key, was_measured, is_measured);
        if is_measured {
            self.reset_cold_seed_for(key);
        }
        self.refresh_packed_durations();
        if (key.kind.is_prefill() && key.batch == 1) || key.kind == GraphKind::Mixed {
            self.refresh_prefill_context_slopes();
        }
    }

    pub fn prepared(graphs: &[GraphDescriptor], token_capacity: usize) -> Result<Self> {
        let mut entries = Vec::with_capacity(graphs.len());
        let mut index = std::collections::HashMap::with_capacity(graphs.len());
        for graph in graphs {
            if graph.kind.is_diffusion() {
                continue;
            }
            let key = Key {
                drafts: graph.draft_tokens,
                kind: graph.kind,
                batch: graph.batch_capacity,
                tokens: graph.token_capacity,
                prefill: graph.prefill_capacity,
                packed: graph.packed_token_capacity,
            };
            if index.insert(key, entries.len()).is_some() {
                return Err("prepared graphs require unique shapes".into());
            }
            entries.push((
                key,
                Estimate {
                    nanos: 0,
                    replays: ReplayTimes::default(),
                    prefill: if key.kind.is_prefill() && key.batch == 1 {
                        Some(PrefillCostModel::new(key.tokens))
                    } else if key.kind == GraphKind::Mixed && key.prefill > 0 {
                        Some(PrefillCostModel::new(key.prefill))
                    } else {
                        None
                    },
                    decode: matches!(key.kind, GraphKind::Decode | GraphKind::Speculative)
                        .then(DecodeCostModel::new),
                    observed_at_ns: 0,
                    last_attempt_ns: 0,
                    state: ObservationState::Unmeasured,
                },
            ));
        }
        let index = entries.iter().enumerate().map(|(index, (key, _))| (*key, index)).collect();
        let mut batches: [Vec<usize>; 11] = Default::default();
        for (key, _) in &entries {
            if let Some(slot) = kind_index(key.kind) {
                batches[slot].push(key.batch);
            }
        }
        for list in &mut batches {
            list.sort_unstable();
            list.dedup();
        }
        let mut costs = Self { entries, index, batches,
            packed_round_durations: (0..=super::REQUEST_LANES)
                .map(|_| vec![None; token_capacity + 1])
                .collect(),
            ttl_ns: super::PolicyConfig::default().estimate_ttl_ns, ..Default::default() };
        costs.refresh_packed_durations();
        Ok(costs)
    }

    pub fn batches(&self, kind: GraphKind) -> &[usize] {
        kind_index(kind).map_or(&[], |slot| &self.batches[slot])
    }

    pub fn advance_to(&mut self, now_ns: u64, ttl_ns: u64) {
        self.now_ns = now_ns;
        self.ttl_ns = ttl_ns;
    }

    pub fn duration(&self, kind: GraphKind, batch: usize, tokens: usize) -> Option<u64> {
        self.shape_duration(kind, batch, tokens, 0)
    }

    pub fn packed_prefill_duration(
        &self,
        kind: GraphKind,
        batch: usize,
        width: usize,
        packed: usize,
    ) -> Option<u64> {
        self.duration_key(Key {
            drafts: 0,
            kind,
            batch,
            tokens: width,
            prefill: 0,
            packed,
        })
    }

    pub fn prefill_duration(
        &self,
        kind: GraphKind,
        capacity: usize,
        work: usize,
        start_position: u64,
    ) -> Option<u64> {
        self.prefill_entry(kind, capacity)
            .map(|predictor| predictor.map_or(0, |p| p.predict(work, start_position)))
    }

    pub fn prefill_entry(
        &self,
        kind: GraphKind,
        capacity: usize,
    ) -> Option<Option<PrefillPredictor>> {
        let key = Key {
            drafts: 0,
            kind,
            batch: 1,
            tokens: capacity,
            prefill: 0,
            packed: 0,
        };
        let estimate = self.entry(key)?;
        if estimate.nanos == 0 {
            return Some(None);
        }
        let mut predictor = estimate
            .prefill
            .as_ref()
            .and_then(|model| model.predictor)
            .unwrap_or_else(|| PrefillPredictor::constant(capacity, estimate.nanos));
        if !predictor.has_deep_context()
            && let Some(theta2) = self.borrowed_prefill_context_slope(kind, capacity)
        {
            predictor = predictor.with_borrowed_context_slope(theta2);
        }
        Some(Some(predictor))
    }

    pub fn prefill_predictor(&self, kind: GraphKind, capacity: usize) -> Option<PrefillPredictor> {
        self.prefill_entry(kind, capacity).flatten()
    }

    pub fn mixed_entry(
        &self,
        batch: usize,
        width: usize,
        prefill: usize,
    ) -> Option<Option<PrefillPredictor>> {
        let key = Key {
            drafts: 0,
            kind: GraphKind::Mixed,
            batch,
            tokens: width,
            prefill,
            packed: 0,
        };
        let estimate = self.entry(key)?;
        if estimate.nanos == 0 {
            return Some(None);
        }
        let mut predictor = estimate
            .prefill
            .as_ref()
            .and_then(|model| model.predictor)
            .unwrap_or_else(|| PrefillPredictor::constant(prefill.max(1), estimate.nanos));
        if !predictor.has_deep_context()
            && let Some(theta2) = self.borrowed_mixed_context_slope(batch, width, prefill)
        {
            predictor = predictor.with_borrowed_context_slope(theta2);
        }
        Some(Some(predictor))
    }

    pub fn mixed_duration(
        &self,
        batch: usize,
        width: usize,
        prefill: usize,
        work: usize,
        start_position: u64,
    ) -> Option<u64> {
        self.mixed_entry(batch, width, prefill)
            .map(|predictor| predictor.map_or(0, |p| p.predict(work, start_position)))
    }

    fn update_measured_counts(&mut self, key: Key, was_measured: bool, is_measured: bool) {
        if was_measured == is_measured {
            return;
        }
        let counter = match key.kind {
            GraphKind::Decode | GraphKind::Speculative => &mut self.measured_decode_count,
            GraphKind::Prefill | GraphKind::TerminalPrefill => {
                &mut self.measured_ordinary_prefill_count
            }
            GraphKind::ScoredPrefill if key.batch == 1 => &mut self.measured_scored_prefill_count,
            _ => return,
        };
        if is_measured {
            *counter += 1;
        } else {
            *counter = counter.saturating_sub(1);
        }
    }

    fn reset_cold_seed_for(&mut self, key: Key) {
        match key.kind {
            GraphKind::Prefill | GraphKind::TerminalPrefill => {
                self.ordinary_cold_seed.reset();
            }
            GraphKind::ScoredPrefill if key.batch == 1 => {
                self.scored_cold_seed.reset();
            }
            _ => {}
        }
    }

    /// Return decode and per-family pure-prefill measurement availability in
    /// O(1) time from incrementally maintained counts.
    pub fn prefill_discovery_availability(&self) -> PrefillDiscoveryAvailability {
        PrefillDiscoveryAvailability {
            has_measured_decode: self.measured_decode_count > 0,
            has_measured_ordinary_prefill: self.measured_ordinary_prefill_count > 0,
            has_measured_scored_prefill: self.measured_scored_prefill_count > 0,
            ordinary_cold_seed_backed_off: self.ordinary_cold_seed.backed_off,
            scored_cold_seed_backed_off: self.scored_cold_seed.backed_off,
            ordinary_cold_seed_exhausted: self.ordinary_cold_seed.exhausted(),
            scored_cold_seed_exhausted: self.scored_cold_seed.exhausted(),
            yield_backed_off_cold_seed: false,
        }
    }

    /// Arm cold-seed backoff for the family of `kind` after an active-age cold-seed
    /// prefill completes without producing a positive GPU timing sample.
    pub fn arm_cold_seed_backoff(&mut self, kind: GraphKind) {
        match kind {
            GraphKind::Prefill | GraphKind::TerminalPrefill => {
                self.ordinary_cold_seed.arm();
            }
            GraphKind::ScoredPrefill => {
                self.scored_cold_seed.arm();
            }
            _ => {}
        }
    }

    /// Clear any pending cold-seed backoff after a waiting age-priced lane
    /// (decode, speculative, resume, mixed with decode/speculative/resume, or
    /// terminal cleanup) completes. Preserves `consecutive_misses` until a
    /// positive prefill sample arrives so persistently missing timings escalate.
    pub fn clear_cold_seed_backoff(&mut self) {
        self.ordinary_cold_seed.backed_off = false;
        self.scored_cold_seed.backed_off = false;
    }

    /// Whether any full forward-pass decode graph (`Decode` or `Speculative`,
    /// excluding LM-head-only `Resume`) has a positive measured duration.
    #[cfg(test)]
    pub fn has_measured_decode(&self) -> bool {
        self.prefill_discovery_availability().has_measured_decode
    }

    /// Whether any pure-prefill peer of `kind` (`Prefill` / `TerminalPrefill`
    /// share solo and packed siblings; `ScoredPrefill` is isolated) has a
    /// positive measured duration.
    pub fn has_measured_prefill_peer(&self, kind: GraphKind) -> bool {
        self.prefill_discovery_availability().has_measured_prefill_peer(kind)
    }

    /// Positive duration estimate for an unmeasured solo pure-prefill capacity
    /// derived strictly from already-measured GPU durations: first a measured
    /// solo sibling (`Prefill` <-> `TerminalPrefill`) at the same capacity, else
    /// a measured equal-capacity peer, else linear interpolation between the
    /// nearest measured smaller peer (or the fastest measured decode step as a
    /// forward-pass floor) and the nearest measured strictly larger peer, else
    /// upward secant extrapolation from two smaller measured anchors (the two
    /// largest smaller peers, or the decode floor and the largest smaller peer)
    /// whenever the larger anchor is strictly slower. Returns `None` when no
    /// valid measured match, bracket, or upward secant exists.
    pub fn interpolated_prefill_duration(
        &self,
        kind: GraphKind,
        capacity: usize,
        work: usize,
        start_position: u64,
    ) -> Option<u64> {
        let sibling = match kind {
            GraphKind::Prefill => Some(GraphKind::TerminalPrefill),
            GraphKind::TerminalPrefill => Some(GraphKind::Prefill),
            GraphKind::ScoredPrefill => None,
            _ => return None,
        };
        if let Some(sib) = sibling
            && let Some(pred) = self.prefill_predictor(sib, capacity)
        {
            return Some(pred.predict(work, start_position).max(1));
        }
        self.interpolated_prefill_duration_impl(kind, sibling, capacity, start_position, false)
    }

    /// Positive duration estimate for an unmeasured packed multi-request
    /// prefill shape (`B >= 2`) with aggregate token capacity `packed`, derived
    /// from already-measured solo and packed pure-prefill peers (preferring
    /// packed peers on equal capacity ties) and the measured decode floor.
    pub fn interpolated_packed_prefill_duration(
        &self,
        kind: GraphKind,
        packed: usize,
        start_position: u64,
    ) -> Option<u64> {
        let sibling = match kind {
            GraphKind::Prefill => Some(GraphKind::TerminalPrefill),
            GraphKind::TerminalPrefill => Some(GraphKind::Prefill),
            _ => return None,
        };
        self.interpolated_prefill_duration_impl(kind, sibling, packed, start_position, true)
    }

    fn interpolated_prefill_duration_impl(
        &self,
        kind: GraphKind,
        sibling: Option<GraphKind>,
        capacity: usize,
        start_position: u64,
        target_packed: bool,
    ) -> Option<u64> {
        // Tie-break at equal token capacity prefers matching batch class (solo vs packed),
        // then matching GraphKind, then smaller full-capacity duration so results stay
        // independent of graph registration order.
        type Anchor = (usize, (bool, bool), u64);
        let better_rank = |rank: (bool, bool), ns: u64, cur_rank: (bool, bool), cur_ns: u64| {
            rank > cur_rank || (rank == cur_rank && ns < cur_ns)
        };
        let mut exact: Option<((bool, bool), u64)> = None;
        let mut lo: Option<Anchor> = None;
        let mut lo_prev: Option<Anchor> = None;
        let mut hi: Option<Anchor> = None;
        let mut decode_floor: Option<u64> = None;
        for (key, estimate) in &self.entries {
            if estimate.nanos == 0 {
                continue;
            }
            if matches!(key.kind, GraphKind::Decode | GraphKind::Speculative) {
                decode_floor = Some(decode_floor.map_or(estimate.nanos, |f| f.min(estimate.nanos)));
                continue;
            }
            if key.kind != kind && Some(key.kind) != sibling {
                continue;
            }
            let (peer_cap, peer_packed) = if key.batch == 1 {
                (key.tokens, false)
            } else if key.batch >= 2
                && matches!(key.kind, GraphKind::Prefill | GraphKind::TerminalPrefill)
                && key.packed > 0
            {
                (key.packed, true)
            } else {
                continue;
            };
            let rank = (peer_packed == target_packed, key.kind == kind);
            if peer_cap == capacity {
                if exact.is_some_and(|(cur_rank, _)| cur_rank > rank) {
                    continue;
                }
            } else if peer_cap > capacity {
                if hi.is_some_and(|(c, cur_rank, _)| {
                    c < peer_cap || (peer_cap == c && cur_rank > rank)
                }) {
                    continue;
                }
            } else if let Some((lc, l_rank, _)) = lo {
                if (peer_cap == lc && l_rank > rank)
                    || (peer_cap < lc
                        && lo_prev.is_some_and(|(pc, p_rank, _)| {
                            peer_cap < pc || (peer_cap == pc && p_rank > rank)
                        }))
                {
                    continue;
                }
            }
            let full_ns = if peer_packed {
                estimate.nanos
            } else {
                let mut pred = estimate
                    .prefill
                    .as_ref()
                    .and_then(|model| model.predictor)
                    .unwrap_or_else(|| PrefillPredictor::constant(key.tokens, estimate.nanos));
                if !pred.has_deep_context()
                    && let Some(theta2) = self.borrowed_prefill_context_slope(key.kind, key.tokens)
                {
                    pred = pred.with_borrowed_context_slope(theta2);
                }
                pred.predict(key.tokens, start_position)
            };
            if full_ns == 0 {
                continue;
            }
            if peer_cap == capacity {
                if exact.is_none_or(|(cur_rank, cur_ns)| better_rank(rank, full_ns, cur_rank, cur_ns))
                {
                    exact = Some((rank, full_ns));
                }
            } else if peer_cap > capacity {
                if hi.is_none_or(|(c, cur_rank, cur_ns)| {
                    peer_cap < c || (peer_cap == c && better_rank(rank, full_ns, cur_rank, cur_ns))
                }) {
                    hi = Some((peer_cap, rank, full_ns));
                }
            } else {
                match lo {
                    None => lo = Some((peer_cap, rank, full_ns)),
                    Some((lc, _, _)) if peer_cap > lc => {
                        lo_prev = lo;
                        lo = Some((peer_cap, rank, full_ns));
                    }
                    Some((lc, l_rank, l_ns)) if peer_cap == lc => {
                        if better_rank(rank, full_ns, l_rank, l_ns) {
                            lo = Some((peer_cap, rank, full_ns));
                        }
                    }
                    Some(_) => {
                        if lo_prev.is_none_or(|(pc, p_rank, p_ns)| {
                            peer_cap > pc
                                || (peer_cap == pc && better_rank(rank, full_ns, p_rank, p_ns))
                        }) {
                            lo_prev = Some((peer_cap, rank, full_ns));
                        }
                    }
                }
            }
        }
        if let Some((_, t_exact)) = exact {
            return Some(t_exact.max(1));
        }
        if let Some((c_hi, _, t_hi)) = hi {
            let (c_lo, t_lo) = match lo {
                Some((c, _, t)) => (c, t),
                None => (0, decode_floor?.min(t_hi)),
            };
            if t_hi <= t_lo {
                return Some(t_hi.max(1));
            }
            let span = (c_hi - c_lo) as u128;
            let offset = (capacity - c_lo) as u128;
            let interp = u128::from(t_lo) + (u128::from(t_hi - t_lo) * offset) / span;
            return Some((interp.min(u128::from(u64::MAX)) as u64).max(1));
        }
        let (c_lo, _, t_lo) = lo?;
        let (c_0, t_0) = match lo_prev {
            Some((c_prev, _, t_prev)) if t_lo > t_prev => (c_prev, t_prev),
            _ => {
                let floor = decode_floor?;
                if t_lo <= floor {
                    return None;
                }
                (0, floor)
            }
        };
        let span = (c_lo - c_0) as u128;
        let offset = (capacity - c_lo) as u128;
        let extrap = u128::from(t_lo) + (u128::from(t_lo - t_0) * offset) / span;
        Some((extrap.min(u128::from(u64::MAX)) as u64).max(1))
    }

    fn borrowed_prefill_context_slope(&self, kind: GraphKind, capacity: usize) -> Option<f64> {
        let slot = prefill_kind_slot(kind)?;
        self.prefill_context_slopes[slot]
            .iter()
            .find(|&&(peer_cap, slope, observed_at_ns)| {
                peer_cap > capacity
                    && slope > 0.0
                    && self.now_ns.saturating_sub(observed_at_ns) < self.ttl_ns
            })
            .map(|&(_, slope, _)| slope * capacity.max(1) as f64)
    }

    fn borrowed_mixed_context_slope(
        &self,
        batch: usize,
        width: usize,
        prefill: usize,
    ) -> Option<f64> {
        self.mixed_context_slopes
            .iter()
            .find(|peer| {
                peer.batch == batch
                    && peer.width == width
                    && peer.prefill > prefill
                    && peer.slope > 0.0
                    && self.now_ns.saturating_sub(peer.observed_at_ns) < self.ttl_ns
            })
            .map(|peer| peer.slope * prefill.max(1) as f64)
    }

    fn refresh_prefill_context_slopes(&mut self) {
        for list in &mut self.prefill_context_slopes {
            list.clear();
        }
        self.mixed_context_slopes.clear();
        for (key, estimate) in &self.entries {
            if estimate.nanos == 0 {
                continue;
            }
            let Some(slope) = estimate
                .prefill
                .as_ref()
                .and_then(|model| model.predictor)
                .and_then(PrefillPredictor::context_slope_per_token)
            else {
                continue;
            };
            if key.batch == 1
                && let Some(slot) = prefill_kind_slot(key.kind)
            {
                self.prefill_context_slopes[slot].push((key.tokens, slope, estimate.observed_at_ns));
            } else if key.kind == GraphKind::Mixed && key.prefill > 0 {
                self.mixed_context_slopes.push(MixedContextSlope {
                    batch: key.batch,
                    width: key.tokens,
                    prefill: key.prefill,
                    slope,
                    observed_at_ns: estimate.observed_at_ns,
                });
            }
        }
        for list in &mut self.prefill_context_slopes {
            list.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        }
        self.mixed_context_slopes
            .sort_unstable_by(|a, b| b.prefill.cmp(&a.prefill));
    }

    fn refresh_packed_durations(&mut self) {
        for row in &mut self.packed_round_durations { row.fill(None); }
        for (key, estimate) in &self.entries {
            if key.kind != GraphKind::Speculative || key.packed == 0 { continue; }
            let Some(row) = self.packed_round_durations.get_mut(key.batch) else { continue; };
            let maximum = (key.drafts + 1).min(key.tokens).min(key.packed);
            let nanos = estimate.nanos;
            for duration in row.iter_mut().take(maximum + 1).skip(1) {
                *duration = min_measured_duration(*duration, nanos);
            }
        }
    }

    pub fn packed_round_duration(&self, batch: usize, width: usize) -> Option<u64> {
        self.packed_round_durations.get(batch)?.get(width).copied().flatten()
    }

    pub fn decode_duration_key(&self, key: Key, total_kv: u64) -> Option<u64> {
        let estimate = self.entry(key)?;
        if estimate.nanos == 0 {
            return Some(0);
        }
        Some(
            estimate
                .decode
                .as_ref()
                .and_then(|m| m.predict_at(total_kv, self.now_ns, self.ttl_ns))
                .unwrap_or(estimate.nanos),
        )
    }

    pub fn packed_round_shapes(&self) -> impl Iterator<Item = PackedRoundShape> + '_ {
        let mut shapes: Vec<PackedRoundShape> = self
            .entries
            .iter()
            .filter(|(key, _)| key.kind == GraphKind::Speculative && key.packed != 0)
            .map(|(key, estimate)| {
                let (medians, retained, invalidated): (
                    [Option<u64>; DECODE_CTX_STRATA],
                    [Option<u64>; DECODE_CTX_STRATA],
                    [bool; DECODE_CTX_STRATA],
                ) = estimate.decode.as_ref().map_or(
                    (
                        [None; DECODE_CTX_STRATA],
                        [None; DECODE_CTX_STRATA],
                        [false; DECODE_CTX_STRATA],
                    ),
                    |m| {
                        (
                            m.fresh_medians_array(self.now_ns, self.ttl_ns),
                            m.medians_array(),
                            m.invalidated_array(),
                        )
                    },
                );
                PackedRoundShape {
                    batch: key.batch,
                    drafts: key.drafts,
                    width: key.tokens,
                    tokens: key.packed,
                    nanos: estimate.nanos,
                    medians,
                    retained,
                    invalidated,
                }
            })
            .collect();
        clamp_packed_round_shapes(&mut shapes);
        shapes.into_iter()
    }

    pub fn shape_duration(
        &self,
        kind: GraphKind,
        batch: usize,
        tokens: usize,
        prefill: usize,
    ) -> Option<u64> {
        self.exact_duration(kind, batch, tokens, prefill, 0)
    }

    fn exact_duration(&self, kind: GraphKind, batch: usize, tokens: usize, prefill: usize, packed: usize) -> Option<u64> {
        self.entry(Key {
            drafts: if kind == GraphKind::Speculative { tokens - 1 } else { 0 },
            kind,
            batch,
            tokens,
            prefill,
            packed: if kind == GraphKind::Speculative { batch * tokens } else { packed },
        })
        .map(|estimate| estimate.nanos)
    }

    pub fn duration_key(&self, key: Key) -> Option<u64> {
        self.entry(key).map(|estimate| estimate.nanos)
    }

    pub fn is_fresh(&self, key: Key) -> bool {
        self.entry(key).is_some_and(|estimate| estimate.fresh(self.now_ns, self.ttl_ns))
    }

    pub fn is_fresh_for_kv(&self, key: Key, total_kv: u64) -> bool {
        self.entry(key)
            .is_some_and(|estimate| estimate.fresh_for_kv(self.now_ns, self.ttl_ns, total_kv))
    }

    /// Returns the smallest declared batch with a positive measured duration,
    /// retaining measured estimates after `ttl_ns` expiry just like prefill costs.
    pub fn measured_duration(&self, kind: GraphKind, tokens: usize) -> Option<u64> {
        self.batches(kind).iter().find_map(|&batch| {
            let key = Key { drafts: 0, kind, batch, tokens, prefill: 0, packed: 0 };
            self.entry(key)
                .map(|estimate| estimate.nanos)
                .filter(|&nanos| nanos != 0)
        })
    }

    #[cfg(test)]
    pub fn stale_keys(&self) -> impl Iterator<Item = Key> + '_ {
        self.entries.iter().filter(|(_, estimate)| estimate.nanos != 0
            && !estimate.fresh(self.now_ns, self.ttl_ns)).map(|(key, _)| *key)
    }

    #[cfg(test)]
    pub fn stale_keys_for_kv(&self, total_kv: u64) -> impl Iterator<Item = Key> + '_ {
        self.entries
            .iter()
            .filter(move |(_, estimate)| {
                estimate.nanos != 0
                    && !estimate.fresh_for_kv(self.now_ns, self.ttl_ns, total_kv)
            })
            .map(|(key, _)| *key)
    }

    pub fn refresh_order(&self, key: Key) -> u64 {
        self.entry(key).map_or(0, |estimate| estimate.observed_at_ns.max(estimate.last_attempt_ns))
    }

    pub fn refresh_order_for_kv(&self, key: Key, total_kv: u64) -> u64 {
        self.entry(key).map_or(0, |estimate| {
            let observed = estimate
                .decode
                .as_ref()
                .map_or(estimate.observed_at_ns, |model| {
                    model
                        .stratum_observed_at_ns(total_kv, self.now_ns, self.ttl_ns)
                        .unwrap_or(0)
                });
            observed.max(estimate.last_attempt_ns)
        })
    }

    pub fn record_attempt(&mut self, key: Key) {
        if let Some(&index) = self.index.get(&key) {
            let estimate = &mut self.entries[index].1;
            estimate.last_attempt_ns = self.now_ns;
        }
    }

    pub fn observation(&self, key: Key) -> Option<(u64, Option<u64>, bool)> {
        self.entry(key).map(|estimate| (estimate.nanos,
            (estimate.nanos != 0).then_some(estimate.observed_at_ns),
            estimate.fresh(self.now_ns, self.ttl_ns)))
    }

    pub fn observation_for_kv(&self, key: Key, total_kv: u64) -> Option<(u64, Option<u64>, bool)> {
        let estimate = self.entry(key)?;
        if estimate.nanos == 0 {
            return Some((0, None, false));
        }
        if let Some(model) = estimate.decode.as_ref() {
            let nanos = model
                .predict_at(total_kv, self.now_ns, self.ttl_ns)
                .unwrap_or(estimate.nanos);
            let observed_at_ns =
                model.stratum_observed_at_ns(total_kv, self.now_ns, self.ttl_ns);
            let fresh = estimate.fresh_for_kv(self.now_ns, self.ttl_ns, total_kv);
            return Some((nanos, observed_at_ns, fresh));
        }
        Some((
            estimate.nanos,
            Some(estimate.observed_at_ns),
            estimate.fresh(self.now_ns, self.ttl_ns),
        ))
    }

    fn entry(&self, key: Key) -> Option<&Estimate> {
        #[cfg(test)]
        ENTRY_LOOKUPS.set(ENTRY_LOOKUPS.get() + 1);
        self.index.get(&key).map(|&index| &self.entries[index].1)
    }

    pub fn get(&self, step: &ScheduledStep) -> Option<u64> {
        if step.kind.is_prefill() && step.batch_capacity == 1 {
            if let Some(lane) = step.lanes.first() {
                return self.prefill_duration(
                    step.kind,
                    step.token_capacity,
                    lane.tokens,
                    lane.start_position,
                );
            }
        }
        if step.kind == GraphKind::Mixed {
            let (work, start_position) = step
                .mixed
                .as_ref()
                .and_then(|m| m.prefill_row)
                .and_then(|row| step.lanes.get(row))
                .map_or((0, 0), |lane| (lane.tokens, lane.start_position));
            return self.mixed_duration(
                step.batch_capacity,
                step.token_capacity,
                step.prefill_capacity(),
                work,
                start_position,
            );
        }
        let key = Key::from_step(step);
        if matches!(step.kind, GraphKind::Decode | GraphKind::Speculative) {
            let total_kv: u64 = step.lanes.iter().map(|lane| lane.start_position).sum();
            return self.decode_duration_key(key, total_kv);
        }
        self.duration_key(key)
    }

    pub fn observe(&mut self, step: &ScheduledStep, timing: ExecutionTiming) {
        let sample = gpu_sample_ns(timing);
        let serviced_age_priced = match step.kind {
            GraphKind::Decode | GraphKind::Speculative | GraphKind::Resume => true,
            GraphKind::Mixed => (0..step.lanes.len()).any(|row| {
                matches!(
                    step.lane_kind(row),
                    GraphKind::Decode | GraphKind::Speculative | GraphKind::Resume
                )
            }),
            _ => false,
        };
        if serviced_age_priced {
            self.clear_cold_seed_backoff();
        }
        let Some(sample) = sample else {
            return;
        };
        let key = Key {
            drafts: step.draft_tokens,
            kind: step.kind,
            batch: step.batch_capacity,
            tokens: step.token_capacity,
            prefill: step.prefill_capacity(),
            packed: step.packed_token_capacity,
        };
        if let Some(&index) = self.index.get(&key) {
            let total_kv: u64 = step.lanes.iter().map(|lane| lane.start_position).sum();
            let (was_measured, is_measured) = {
                let estimate = &mut self.entries[index].1;
                let was = estimate.nanos > 0;
                let fresh = if estimate.decode.is_some()
                    && matches!(key.kind, GraphKind::Decode | GraphKind::Speculative)
                {
                    estimate.fresh_for_kv(self.now_ns, self.ttl_ns, total_kv)
                } else {
                    estimate.fresh(self.now_ns, self.ttl_ns)
                };
                if let Some(model) = estimate.prefill.as_mut() {
                    let (work, start_position) = if step.kind == GraphKind::Mixed {
                        if step.lanes.is_empty() {
                            (step.prefill_capacity(), 0)
                        } else {
                            step.mixed
                                .as_ref()
                                .and_then(|m| m.prefill_row)
                                .and_then(|row| step.lanes.get(row))
                                .map_or((0, 0), |lane| (lane.tokens, lane.start_position))
                        }
                    } else {
                        step.lanes
                            .first()
                            .map_or((step.token_capacity, 0), |lane| (lane.tokens, lane.start_position))
                    };
                    estimate.nanos = model.observe(sample, work, start_position, fresh);
                    estimate.state = ObservationState::Confirmed;
                } else if key.kind == GraphKind::Speculative {
                    let update = if let Some(model) = estimate.decode.as_mut() {
                        model.observe_speculative(
                            sample,
                            total_kv,
                            self.now_ns,
                            self.ttl_ns,
                            fresh,
                        )
                    } else {
                        let prev = estimate.nanos;
                        let slow_spike =
                            prev > 0 && u128::from(sample) * 5 > u128::from(prev) * 6;
                        if !fresh {
                            if slow_spike {
                                ObservationUpdate::Hold
                            } else {
                                ObservationUpdate::Reset
                            }
                        } else if estimate.state == ObservationState::SingleSample
                            && u128::from(sample) * 4 < u128::from(prev) * 3
                        {
                            ObservationUpdate::Reset
                        } else if slow_spike {
                            ObservationUpdate::Hold
                        } else {
                            ObservationUpdate::Keep
                        }
                    };
                    match update {
                        ObservationUpdate::Keep => {
                            estimate.nanos = estimate.replays.observe(sample, true);
                        }
                        ObservationUpdate::Reset => {
                            estimate.nanos = estimate.replays.observe(sample, false);
                        }
                        ObservationUpdate::Hold => {}
                    }
                    estimate.state = if let Some(model) = estimate.decode.as_ref() {
                        model.summary_state()
                    } else if update == ObservationUpdate::Hold {
                        ObservationState::StaleSingleSample
                    } else if !fresh {
                        ObservationState::SingleSample
                    } else {
                        ObservationState::Confirmed
                    };
                } else {
                    let prev_nanos = estimate.nanos;
                    estimate.nanos = if !fresh
                        && prev_nanos > 0
                        && sample > prev_nanos
                        && estimate.decode.is_some()
                    {
                        estimate.replays.observe_damped_reset(prev_nanos, sample)
                    } else {
                        estimate.replays.observe(sample, fresh)
                    };
                    if let Some(model) = estimate.decode.as_mut() {
                        model.observe(sample, total_kv, self.now_ns, self.ttl_ns);
                        estimate.state = model.summary_state();
                    } else {
                        estimate.state = ObservationState::Confirmed;
                    }
                }
                estimate.observed_at_ns = self.now_ns;
                (was, estimate.nanos > 0)
            };
            let warm_eligible = key.kind == GraphKind::Speculative
                && self.entries[index]
                    .1
                    .warm_contradiction_measurement(self.now_ns, self.ttl_ns, total_kv)
                    .is_some();
            if warm_eligible {
                self.mark_cold_siblings_stale(key, total_kv);
            }
            self.update_measured_counts(key, was_measured, is_measured);
            if is_measured {
                self.reset_cold_seed_for(key);
            }
            self.refresh_packed_durations();
            if (key.kind.is_prefill() && key.batch == 1) || key.kind == GraphKind::Mixed {
                self.refresh_prefill_context_slopes();
                self.debias_last_measured_full_nanos(index, key);
            }
        }
    }

    /// Like the fresh-peer lookup, but suitable for de-biasing a retained near-full baseline
    /// after TTL expiry: falls back to the largest measured strictly larger peer even when stale.
    fn borrowed_prefill_context_slope_for_baseline(&self, kind: GraphKind, capacity: usize) -> Option<f64> {
        if let Some(theta2) = self.borrowed_prefill_context_slope(kind, capacity) {
            return Some(theta2);
        }
        let slot = prefill_kind_slot(kind)?;
        if let Some(theta2) = self.prefill_context_slopes[slot]
            .iter()
            .find(|&&(peer_cap, slope, _)| peer_cap > capacity && slope > 0.0)
            .map(|&(_, slope, _)| slope * capacity.max(1) as f64)
        {
            return Some(theta2);
        }
        if kind == GraphKind::TerminalPrefill {
            return self.prefill_context_slopes[prefill_kind_slot(GraphKind::Prefill)?]
                .iter()
                .find(|&&(peer_cap, slope, _)| peer_cap > capacity && slope > 0.0)
                .map(|&(_, slope, _)| slope * capacity.max(1) as f64);
        }
        None
    }

    fn borrowed_mixed_context_slope_for_baseline(
        &self,
        batch: usize,
        width: usize,
        prefill: usize,
    ) -> Option<f64> {
        self.borrowed_mixed_context_slope(batch, width, prefill).or_else(|| {
            self.mixed_context_slopes
                .iter()
                .find(|peer| {
                    peer.batch == batch
                        && peer.width == width
                        && peer.prefill > prefill
                        && peer.slope > 0.0
                })
                .map(|peer| peer.slope * prefill.max(1) as f64)
        })
    }

    fn borrowed_context_slope_for_baseline(&self, key: Key) -> Option<f64> {
        if key.kind == GraphKind::Mixed {
            self.borrowed_mixed_context_slope_for_baseline(key.batch, key.tokens, key.prefill)
        } else if key.kind.is_prefill() && key.batch == 1 {
            self.borrowed_prefill_context_slope_for_baseline(key.kind, key.tokens)
        } else {
            None
        }
    }

    fn debias_last_measured_full_nanos(&mut self, index: usize, key: Key) {
        let Some(predictor) = self.entries[index]
            .1
            .prefill
            .as_ref()
            .and_then(|model| model.predictor)
        else {
            return;
        };
        if !predictor.has_near_full_observation()
            || predictor.has_deep_context()
            || predictor.pos_h_at_umax <= 0.0
        {
            return;
        }
        let Some(theta2) = self.borrowed_context_slope_for_baseline(key) else {
            return;
        };
        let capacity = if key.kind == GraphKind::Mixed {
            key.prefill
        } else {
            key.tokens
        };
        let debiased = predictor.with_borrowed_context_slope(theta2).predict(capacity, 0);
        if let Some(model) = self.entries[index].1.prefill.as_mut() {
            model.last_measured_full_nanos = debiased;
            if let Some(stored) = model.predictor.as_mut() {
                stored.full_cap_nanos = debiased;
            }
        }
    }

    /// Marks unconfirmed single-sample speculative siblings in the same batch stale when a
    /// confirmed warm sibling is substantially faster, and also invalidates confirmed strictly
    /// narrower siblings that are >10% slower than a confirmed wider sibling in the same batch
    /// (e.g., after switching from a heavier routing domain), allowing funded refresh to
    /// re-measure them without waiting for the full freshness TTL.
    fn mark_cold_siblings_stale(&mut self, warm_key: Key, warm_total_kv: u64) {
        let now_ns = self.now_ns;
        let ttl_ns = self.ttl_ns;
        let Some(warm_value) = self
            .entry(warm_key)
            .and_then(|estimate| {
                estimate.warm_contradiction_measurement(now_ns, ttl_ns, warm_total_kv)
            })
        else {
            return;
        };
        for (other_key, other) in &mut self.entries {
            if *other_key == warm_key
                || other_key.kind != GraphKind::Speculative
                || other_key.batch != warm_key.batch
            {
                continue;
            }
            let Some((other_value, other_state)) =
                other.contradiction_measurement(now_ns, ttl_ns, warm_total_kv)
            else {
                continue;
            };
            let strictly_narrower = other_key.tokens <= warm_key.tokens
                && other_key.packed <= warm_key.packed
                && (other_key.tokens < warm_key.tokens || other_key.packed < warm_key.packed);
            let anomalous = match other_state {
                ObservationState::SingleSample => {
                    if other_key.tokens <= warm_key.tokens && other_key.packed <= warm_key.packed {
                        other_value > warm_value
                    } else {
                        u128::from(other_value) * 4 > u128::from(warm_value) * 5
                    }
                }
                ObservationState::Confirmed if strictly_narrower => {
                    u128::from(other_value) * 10 > u128::from(warm_value) * 11
                }
                _ => false,
            };
            if anomalous {
                other.state = ObservationState::StaleSingleSample;
                if let Some(model) = other.decode.as_mut() {
                    // Target the contradicted sibling graph's populated strata while preserving
                    // every per-stratum pending-spike confirmation obligation.
                    model.invalidate_sibling_strata();
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{ActionCosts, ReplayTimes, ScheduledStep};
    use crate::execution::{GraphDescriptor, GraphKind, SamplingMode};

    #[test]
    fn isolated_slow_replay_does_not_displace_the_steady_cost() {
        let mut replays = ReplayTimes::default();
        for _ in 0..9 {
            assert_eq!(replays.observe(8_000_000, true), 8_000_000);
        }
        assert_eq!(replays.observe(16_000_000, true), 8_000_000);
        for _ in 0..9 {
            assert_eq!(replays.observe(8_000_000, true), 8_000_000);
        }
    }

    #[test]
    fn sustained_cost_changes_replace_the_window_and_staleness_resets_it() {
        let mut replays = ReplayTimes::default();
        for _ in 0..9 {
            replays.observe(8, true);
        }
        for _ in 0..4 {
            assert_eq!(replays.observe(16, true), 8);
        }
        assert_eq!(replays.observe(16, true), 16);
        assert_eq!(replays.observe(32, false), 32);
        assert_eq!(replays.observe(16, true), 24);
    }

    #[test]
    fn even_sample_median_does_not_overflow() {
        let mut replays = ReplayTimes::default();
        assert_eq!(replays.observe(u64::MAX, true), u64::MAX);
        assert_eq!(replays.observe(u64::MAX - 1, true), u64::MAX);
    }

    #[test]
    fn unmeasured_packed_sibling_does_not_zero_measured_round_duration() {
        let make = |name: &str, drafts, width, packed| GraphDescriptor { output_bindings: vec![],
            name: name.into(),
            kind: GraphKind::Speculative,
            sampling_mode: SamplingMode::General,
            confidence_width: drafts,
            draft_tokens: drafts,
            handle: 1,
            batch_capacity: 16,
            token_capacity: width,
            packed_token_capacity: packed,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        };
        let step_for = |drafts, width, packed| ScheduledStep {
            draft_tokens: drafts,
            kind: GraphKind::Speculative,
            batch_capacity: 16,
            token_capacity: width,
            packed_token_capacity: packed,
            mixed: None,
            lanes: vec![],
            requires_feedback: false,
        };
        let graphs = vec![
            make("b16w4p64", 3, 4, 64),
            make("b16w6p39", 5, 6, 39),
        ];
        let mut costs = ActionCosts::prepared(&graphs, 8).unwrap();
        assert_eq!(costs.packed_round_duration(16, 4), Some(0));
        // Measured first entry must not be zeroed by trailing unmeasured sibling.
        costs.set_measured(&step_for(3, 4, 64), 24_000_000);
        assert_eq!(costs.packed_round_duration(16, 4), Some(24_000_000));
        assert_eq!(costs.packed_round_duration(16, 6), Some(0));
        // Measuring a faster second sibling replaces the positive minimum.
        costs.set_measured(&step_for(5, 6, 39), 18_000_000);
        assert_eq!(costs.packed_round_duration(16, 4), Some(18_000_000));
        assert_eq!(costs.packed_round_duration(16, 6), Some(18_000_000));

        // Reverse order: unmeasured first entry must not block a measured sibling.
        let mut reversed = ActionCosts::prepared(&graphs, 8).unwrap();
        reversed.set_measured(&step_for(5, 6, 39), 18_000_000);
        assert_eq!(reversed.packed_round_duration(16, 4), Some(18_000_000));
        assert_eq!(reversed.packed_round_duration(16, 6), Some(18_000_000));
    }

    fn snapshot_fixture(batches: &[usize]) -> ActionCosts {
        let graphs: Vec<_> = batches
            .iter()
            .map(|&batch| GraphDescriptor { output_bindings: vec![],
                name: format!("snapshot-b{batch}"),
                kind: GraphKind::Snapshot,
                sampling_mode: SamplingMode::General,
                confidence_width: 0,
                draft_tokens: 0,
                handle: 1,
                batch_capacity: batch,
                token_capacity: 1,
                packed_token_capacity: 0,
                prefill_capacity: 0,
                estimated_duration_ns: 0,
                input_bindings: vec![],
                tuned_bindings: vec![],
            })
            .collect();
        ActionCosts::prepared(&graphs, 1).unwrap()
    }

    fn snapshot_step(batch: usize) -> ScheduledStep {
        ScheduledStep {
            draft_tokens: 0,
            kind: GraphKind::Snapshot,
            batch_capacity: batch,
            token_capacity: 1,
            packed_token_capacity: 0,
            mixed: None,
            lanes: vec![],
            requires_feedback: false,
        }
    }

    #[test]
    fn measured_duration_uses_smallest_measured_batch_and_retains_after_ttl() {
        use crate::execution::ExecutionTiming;

        // Absent batch 1 falls back to batch 2.
        let mut b2_only = snapshot_fixture(&[2]);
        let step_b2 = snapshot_step(2);
        assert_eq!(b2_only.measured_duration(GraphKind::Snapshot, 1), None);
        b2_only.set_measured(&step_b2, 750_000);
        assert_eq!(
            b2_only.measured_duration(GraphKind::Snapshot, 1),
            Some(750_000)
        );

        // Multi-batch catalog falls back to a measured wider batch when batch 1 is
        // still unmeasured, prefers batch 1 once observed, retains after ttl expiry,
        // and resets its rolling window on the next observation after expiry.
        let mut costs = snapshot_fixture(&[1, 4]);
        let ttl = 30_000_000_000u64;
        costs.advance_to(0, ttl);
        assert_eq!(costs.measured_duration(GraphKind::Snapshot, 1), None);

        let step_b1 = snapshot_step(1);
        let step_b4 = snapshot_step(4);
        costs.set_measured(&step_b4, 900_000);
        assert_eq!(
            costs.measured_duration(GraphKind::Snapshot, 1),
            Some(900_000)
        );

        costs.set_measured(&step_b1, 400_000);
        assert_eq!(
            costs.measured_duration(GraphKind::Snapshot, 1),
            Some(400_000)
        );

        costs.advance_to(ttl, ttl);
        assert_eq!(
            costs.measured_duration(GraphKind::Snapshot, 1),
            Some(400_000)
        );

        let mut gpu_ns = [None; 16];
        gpu_ns[0] = Some(550_000);
        costs.observe(
            &step_b1,
            ExecutionTiming { gpu_ns, wall_ns: 550_000, queued: false, readiness: None },
        );
        assert_eq!(
            costs.measured_duration(GraphKind::Snapshot, 1),
            Some(550_000)
        );
    }

    #[test]
    fn prefill_cost_model_prevents_tail_poisoning_and_tracks_fill_and_context() {
        use crate::execution::ExecutionTiming;
        use crate::scheduler::{RequestHandle, ScheduledLane};

        let make_prefill = |name: &str, cap: usize| GraphDescriptor { output_bindings: vec![],
            name: name.into(),
            kind: GraphKind::Prefill,
            sampling_mode: SamplingMode::General,
            confidence_width: 0,
            draft_tokens: 0,
            handle: 1,
            batch_capacity: 1,
            token_capacity: cap,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        };
        let step_for = |cap: usize, tokens: usize, start_position: u64| ScheduledStep {
            draft_tokens: 0,
            kind: GraphKind::Prefill,
            batch_capacity: 1,
            token_capacity: cap,
            packed_token_capacity: 0,
            mixed: None,
            lanes: vec![ScheduledLane {
                request: RequestHandle { slot: 0, generation: 1 },
                start_position,
                tokens,
            }],
            requires_feedback: true,
        };
        let timing = |ns: u64| {
            let mut gpu_ns = [None; 16];
            gpu_ns[0] = Some(ns);
            ExecutionTiming {
                gpu_ns,
                wall_ns: ns,
                queued: false,
                readiness: None,
            }
        };

        let graphs = vec![make_prefill("p3584", 3584), make_prefill("p4096", 4096)];
        let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
        let ttl = 30_000_000_000u64;
        costs.advance_to(1_000_000_000, ttl);

        // Kimi K3.1 #485 scenario: 3584 full chunk takes 7.81 s, 4096 full chunk takes 1.76 s.
        costs.observe(&step_for(3584, 3584, 0), timing(7_810_000_000));
        costs.observe(&step_for(4096, 4096, 0), timing(1_760_000_000));

        // 100 consecutive 128-token tails at 1.51 s must NOT evict or poison the full-chunk cost.
        for _ in 0..100 {
            costs.observe(&step_for(3584, 128, 0), timing(1_510_000_000));
        }
        let tail_3584 = costs.prefill_duration(GraphKind::Prefill, 3584, 128, 0).unwrap();
        let mid_3584 = costs.prefill_duration(GraphKind::Prefill, 3584, 1792, 0).unwrap();
        let full_3584 = costs.prefill_duration(GraphKind::Prefill, 3584, 3584, 0).unwrap();
        let full_4096 = costs.prefill_duration(GraphKind::Prefill, 4096, 4096, 0).unwrap();
        assert!((tail_3584 as i64 - 1_510_000_000).abs() < 50_000_000, "tail={tail_3584}");
        assert!((mid_3584 as i64 - 4_547_000_000).abs() < 100_000_000, "mid={mid_3584}");
        assert!((full_3584 as i64 - 7_810_000_000).abs() < 50_000_000, "full={full_3584}");
        assert!(full_4096 < full_3584 / 4, "4096 ({full_4096}) must beat 3584 ({full_3584})");

        // Post-TTL reset with ONLY a single 128-token tail at 1.51 s: bounded upward
        // extrapolation must prevent 3584 full-chunk from looking cheaper than 4096 at 1.76 s
        // without exploding to an uncapped 28x (42.28 s) lockout cost.
        costs.advance_to(1_000_000_000 + ttl + 1, ttl);
        costs.observe(&step_for(3584, 128, 0), timing(1_510_000_000));
        assert_eq!(costs.prefill_duration(GraphKind::Prefill, 3584, 128, 0), Some(1_510_000_000));
        let guarded_full_3584 = costs.prefill_duration(GraphKind::Prefill, 3584, 3584, 0).unwrap();
        let expected_capped = 1_510_000_000 * 4;
        assert!(
            guarded_full_3584 >= expected_capped - 10_000_000
                && guarded_full_3584 <= expected_capped + 10_000_000,
            "single tail must be bounded at 4x upward extrapolation: guarded={guarded_full_3584}"
        );
        assert!(
            guarded_full_3584 > 1_760_000_000 * 3,
            "guarded 3584 ({guarded_full_3584}) must still not undercut 4096 at 1.76 s"
        );

        // Deep KV context scaling: 4096 full chunk at start=0 (100 ms) vs start=32768 (260 ms).
        costs.advance_to(1_000_000_000 + 2 * ttl + 2, ttl);
        costs.observe(&step_for(4096, 4096, 0), timing(100_000_000));
        costs.observe(&step_for(4096, 4096, 32768), timing(260_000_000));
        let shallow = costs.prefill_duration(GraphKind::Prefill, 4096, 4096, 0).unwrap();
        let mid_ctx = costs.prefill_duration(GraphKind::Prefill, 4096, 4096, 16384).unwrap();
        let deep = costs.prefill_duration(GraphKind::Prefill, 4096, 4096, 32768).unwrap();
        assert!((shallow as i64 - 100_000_000).abs() < 2_000_000, "shallow={shallow}");
        assert!((mid_ctx as i64 - 180_000_000).abs() < 2_000_000, "mid_ctx={mid_ctx}");
        assert!((deep as i64 - 260_000_000).abs() < 2_000_000, "deep={deep}");

        // Flat unmasked graph: partial and full chunks have identical runtime -> constant predictor.
        costs.advance_to(1_000_000_000 + 3 * ttl + 3, ttl);
        costs.observe(&step_for(4096, 4096, 0), timing(50_000_000));
        costs.observe(&step_for(4096, 128, 0), timing(50_000_000));
        let pred = costs.prefill_predictor(GraphKind::Prefill, 4096).unwrap();
        assert!(pred.is_constant());
        assert_eq!(pred.constant_ns(), Some(50_000_000));
    }

    #[test]
    fn smaller_prefill_borrows_larger_peer_context_slope_to_prevent_run1_ladder_drift() {
        use crate::execution::ExecutionTiming;
        use crate::scheduler::{RequestHandle, ScheduledLane};

        let make_prefill = |name: &str, cap: usize| GraphDescriptor { output_bindings: vec![],
            name: name.into(),
            kind: GraphKind::Prefill,
            sampling_mode: SamplingMode::General,
            confidence_width: 0,
            draft_tokens: 0,
            handle: 1,
            batch_capacity: 1,
            token_capacity: cap,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        };
        let step_for = |cap: usize, tokens: usize, start_position: u64| ScheduledStep {
            draft_tokens: 0,
            kind: GraphKind::Prefill,
            batch_capacity: 1,
            token_capacity: cap,
            packed_token_capacity: 0,
            mixed: None,
            lanes: vec![ScheduledLane {
                request: RequestHandle { slot: 0, generation: 1 },
                start_position,
                tokens,
            }],
            requires_feedback: true,
        };
        let timing = |ns: u64| {
            let mut gpu_ns = [None; 16];
            gpu_ns[0] = Some(ns);
            ExecutionTiming {
                gpu_ns,
                wall_ns: ns,
                queued: false,
                readiness: None,
            }
        };

        let graphs = vec![
            make_prefill("p4096", 4096),
            make_prefill("p7168", 7168),
            make_prefill("p8192", 8192),
        ];
        let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
        let ttl = 30_000_000_000u64;
        costs.advance_to(1_000_000_000, ttl);

        // At start_position = 0, larger capacities are cheaper per token (24.4 vs 25.1 vs 26.9 ns/tok).
        costs.observe(&step_for(4096, 4096, 0), timing(110_000_000));
        costs.observe(&step_for(7168, 7168, 0), timing(180_000_000));
        costs.observe(&step_for(8192, 8192, 0), timing(200_000_000));

        // On Run 1 at 64k context, 8192 slows down by +80 ms (10 ms per 8k history).
        // 4096 and 7168 have never run at deep context yet.
        costs.observe(&step_for(8192, 8192, 65_536), timing(280_000_000));

        // At start_position = 0, borrowing must leave shallow costs untouched.
        assert_eq!(costs.prefill_duration(GraphKind::Prefill, 4096, 4096, 0), Some(110_000_000));
        assert_eq!(costs.prefill_duration(GraphKind::Prefill, 7168, 7168, 0), Some(180_000_000));

        // At start_position = 98304, 4096 and 7168 borrow 8192's per-token KV slope, so
        // 8192 stays strictly cheaper per token (no Run-1 ladder drift onto stale 0k smaller shapes).
        let ns_8192 = costs.prefill_duration(GraphKind::Prefill, 8192, 8192, 98_304).unwrap();
        let ns_7168 = costs.prefill_duration(GraphKind::Prefill, 7168, 7168, 98_304).unwrap();
        let ns_4096 = costs.prefill_duration(GraphKind::Prefill, 4096, 4096, 98_304).unwrap();
        assert!(
            u128::from(ns_8192) * 7168 < u128::from(ns_7168) * 8192,
            "8192 ({ns_8192}) must beat 7168 ({ns_7168}) per token at 96k"
        );
        assert!(
            u128::from(ns_8192) * 4096 < u128::from(ns_4096) * 8192,
            "8192 ({ns_8192}) must beat 4096 ({ns_4096}) per token at 96k"
        );

        // Once 4096 observes its own deep-context runtime, it uses its own fit rather than borrowing.
        costs.observe(&step_for(4096, 4096, 65_536), timing(120_000_000));
        let own_4096 = costs.prefill_duration(GraphKind::Prefill, 4096, 4096, 65_536).unwrap();
        assert!((own_4096 as i64 - 120_000_000).abs() < 2_000_000, "own_4096={own_4096}");
    }

    fn make_test_graph(name: &str, kind: GraphKind, batch: usize, cap: usize) -> GraphDescriptor {
        GraphDescriptor { output_bindings: vec![],
            name: name.into(),
            kind,
            sampling_mode: SamplingMode::General,
            confidence_width: 0,
            draft_tokens: 0,
            handle: 1,
            batch_capacity: batch,
            token_capacity: cap,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        }
    }

    fn make_test_step(kind: GraphKind, batch: usize, cap: usize, tokens: usize) -> ScheduledStep {
        use crate::scheduler::{RequestHandle, ScheduledLane};

        ScheduledStep {
            draft_tokens: 0,
            kind,
            batch_capacity: batch,
            token_capacity: cap,
            packed_token_capacity: 0,
            mixed: None,
            lanes: vec![ScheduledLane {
                request: RequestHandle { slot: 0, generation: 1 },
                start_position: 0,
                tokens,
            }],
            requires_feedback: true,
        }
    }

    fn make_test_timing(ns: u64) -> crate::execution::ExecutionTiming {
        let mut gpu_ns = [None; 16];
        gpu_ns[0] = Some(ns);
        crate::execution::ExecutionTiming { gpu_ns, wall_ns: ns, queued: false, readiness: None }
    }

    #[test]
    fn interpolated_prefill_duration_uses_sibling_or_measured_peers() {

        let graphs = vec![
            make_test_graph("p2048", GraphKind::Prefill, 1, 2048),
            make_test_graph("p4096", GraphKind::Prefill, 1, 4096),
            make_test_graph("p16384", GraphKind::Prefill, 1, 16384),
            make_test_graph("t2048", GraphKind::TerminalPrefill, 1, 2048),
            make_test_graph("d1", GraphKind::Decode, 1, 1),
        ];
        let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
        costs.advance_to(1_000_000_000, 30_000_000_000);

        // No measured peer or decode floor yet -> None.
        assert_eq!(costs.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0), None);

        // Measure 16384 (1302 ms) and decode floor (18 ms).
        costs.observe(&make_test_step(GraphKind::Prefill, 1, 16384, 16384), make_test_timing(1_302_000_000));
        assert_eq!(costs.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0), None);
        costs.observe(&make_test_step(GraphKind::Decode, 1, 1, 1), make_test_timing(18_000_000));
        let est_4k = costs.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0).unwrap();
        let expected_4k = 18_000_000 + (1_302_000_000 - 18_000_000) / 4;
        assert_eq!(est_4k, expected_4k);
        // Strictly lower throughput than 16384 so solo zero-age prefill still prefers 16384.
        assert!(u128::from(est_4k) * 16384 > u128::from(1_302_000_000u64) * 4096);

        // Measuring sibling TerminalPrefill(2048) (240 ms) supplies both direct sibling fallback
        // for Prefill(2048) and a tighter lower peer for Prefill(4096).
        costs.observe(&make_test_step(GraphKind::TerminalPrefill, 1, 2048, 2048), make_test_timing(240_000_000));
        assert_eq!(
            costs.interpolated_prefill_duration(GraphKind::Prefill, 2048, 2048, 0),
            Some(240_000_000)
        );
        let est_4k_peer = costs.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0).unwrap();
        let expected_4k_peer = 240_000_000 + (1_302_000_000 - 240_000_000) * 2048 / 14336;
        assert_eq!(est_4k_peer, expected_4k_peer);
    }

    #[test]
    fn interpolated_prefill_duration_is_order_independent_for_same_kind_and_sibling() {
        let build = |prefill_first: bool, with_lo: bool| -> ActionCosts {
            let mut graphs = vec![
                make_test_graph("p4096", GraphKind::Prefill, 1, 4096),
                make_test_graph("t4096", GraphKind::TerminalPrefill, 1, 4096),
                make_test_graph("d1", GraphKind::Decode, 1, 1),
            ];
            if prefill_first {
                graphs.push(make_test_graph("p2048", GraphKind::Prefill, 1, 2048));
                graphs.push(make_test_graph("t2048", GraphKind::TerminalPrefill, 1, 2048));
                graphs.push(make_test_graph("p16384", GraphKind::Prefill, 1, 16384));
                graphs.push(make_test_graph("t16384", GraphKind::TerminalPrefill, 1, 16384));
            } else {
                graphs.push(make_test_graph("t2048", GraphKind::TerminalPrefill, 1, 2048));
                graphs.push(make_test_graph("p2048", GraphKind::Prefill, 1, 2048));
                graphs.push(make_test_graph("t16384", GraphKind::TerminalPrefill, 1, 16384));
                graphs.push(make_test_graph("p16384", GraphKind::Prefill, 1, 16384));
            }
            let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
            costs.advance_to(1_000_000_000, 30_000_000_000);
            costs.observe(&make_test_step(GraphKind::Decode, 1, 1, 1), make_test_timing(18_000_000));
            costs.observe(&make_test_step(GraphKind::Prefill, 1, 16384, 16384), make_test_timing(1_312_000_000));
            costs.observe(
                &make_test_step(GraphKind::TerminalPrefill, 1, 16384, 16384),
                make_test_timing(1_200_000_000),
            );
            if with_lo {
                costs.observe(&make_test_step(GraphKind::Prefill, 1, 2048, 2048), make_test_timing(250_000_000));
                costs.observe(
                    &make_test_step(GraphKind::TerminalPrefill, 1, 2048, 2048),
                    make_test_timing(210_000_000),
                );
            }
            costs
        };

        // Upper peer only (decode floor): same-kind must strictly beat faster sibling regardless
        // of GraphDescriptor registration order.
        let pf_no_lo = build(true, false);
        let tf_no_lo = build(false, false);
        assert_eq!(
            pf_no_lo.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0),
            Some(341_500_000)
        );
        assert_eq!(
            pf_no_lo.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0),
            tf_no_lo.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0)
        );
        assert_eq!(
            pf_no_lo.interpolated_prefill_duration(GraphKind::TerminalPrefill, 4096, 4096, 0),
            Some(313_500_000)
        );
        assert_eq!(
            pf_no_lo.interpolated_prefill_duration(GraphKind::TerminalPrefill, 4096, 4096, 0),
            tf_no_lo.interpolated_prefill_duration(GraphKind::TerminalPrefill, 4096, 4096, 0)
        );

        // Both lower and upper peers present with faster siblings at both boundaries.
        let pf_with_lo = build(true, true);
        let tf_with_lo = build(false, true);
        let expected_p = 250_000_000 + (1_312_000_000 - 250_000_000) * 2048 / 14336;
        let expected_t = 210_000_000 + (1_200_000_000 - 210_000_000) * 2048 / 14336;
        assert_eq!(
            pf_with_lo.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0),
            Some(expected_p)
        );
        assert_eq!(
            pf_with_lo.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0),
            tf_with_lo.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0)
        );
        assert_eq!(
            pf_with_lo.interpolated_prefill_duration(GraphKind::TerminalPrefill, 4096, 4096, 0),
            Some(expected_t)
        );
        assert_eq!(
            pf_with_lo.interpolated_prefill_duration(GraphKind::TerminalPrefill, 4096, 4096, 0),
            tf_with_lo.interpolated_prefill_duration(GraphKind::TerminalPrefill, 4096, 4096, 0)
        );
    }

    #[test]
    fn interpolated_prefill_duration_isolates_scored_prefill_and_clamps_non_monotonic_timings() {
        // ScoredPrefill must never borrow same-capacity or peer timings from Prefill/TerminalPrefill.
        let scored_graphs = vec![
            make_test_graph("p2048", GraphKind::Prefill, 1, 2048),
            make_test_graph("t2048", GraphKind::TerminalPrefill, 1, 2048),
            make_test_graph("p16384", GraphKind::Prefill, 1, 16384),
            make_test_graph("t16384", GraphKind::TerminalPrefill, 1, 16384),
            make_test_graph("s2048", GraphKind::ScoredPrefill, 1, 2048),
            make_test_graph("s4096", GraphKind::ScoredPrefill, 1, 4096),
            make_test_graph("s16384", GraphKind::ScoredPrefill, 1, 16384),
            make_test_graph("d1", GraphKind::Decode, 1, 1),
        ];
        let mut costs = ActionCosts::prepared(&scored_graphs, 1).unwrap();
        costs.advance_to(1_000_000_000, 30_000_000_000);
        costs.observe(&make_test_step(GraphKind::Decode, 1, 1, 1), make_test_timing(18_000_000));
        costs.observe(&make_test_step(GraphKind::Prefill, 1, 2048, 2048), make_test_timing(200_000_000));
        costs.observe(&make_test_step(GraphKind::TerminalPrefill, 1, 2048, 2048), make_test_timing(210_000_000));
        costs.observe(&make_test_step(GraphKind::Prefill, 1, 16384, 16384), make_test_timing(1_300_000_000));
        costs.observe(&make_test_step(GraphKind::TerminalPrefill, 1, 16384, 16384), make_test_timing(1_310_000_000));
        assert_eq!(costs.interpolated_prefill_duration(GraphKind::ScoredPrefill, 2048, 2048, 0), None);
        assert_eq!(costs.interpolated_prefill_duration(GraphKind::ScoredPrefill, 4096, 4096, 0), None);

        // Once ScoredPrefill(16384) is measured, ScoredPrefill(4096) interpolates from Decode floor
        // to ScoredPrefill(16384) without borrowing Prefill(2048) as a lower peer.
        costs.observe(&make_test_step(GraphKind::ScoredPrefill, 1, 16384, 16384), make_test_timing(1_600_000_000));
        let expected_scored = 18_000_000 + (1_600_000_000 - 18_000_000) * 4096 / 16384;
        assert_eq!(
            costs.interpolated_prefill_duration(GraphKind::ScoredPrefill, 4096, 4096, 0),
            Some(expected_scored)
        );

        // Non-monotonic peer timings (t_hi < t_lo and t_hi == t_lo) clamp safely to t_hi.
        let mono_graphs = vec![
            make_test_graph("p2048", GraphKind::Prefill, 1, 2048),
            make_test_graph("p4096", GraphKind::Prefill, 1, 4096),
            make_test_graph("p16384", GraphKind::Prefill, 1, 16384),
            make_test_graph("d1", GraphKind::Decode, 1, 1),
        ];
        let mut inverted = ActionCosts::prepared(&mono_graphs, 1).unwrap();
        inverted.advance_to(1_000_000_000, 30_000_000_000);
        inverted.observe(&make_test_step(GraphKind::Prefill, 1, 2048, 2048), make_test_timing(500_000_000));
        inverted.observe(&make_test_step(GraphKind::Prefill, 1, 16384, 16384), make_test_timing(300_000_000));
        assert_eq!(
            inverted.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0),
            Some(300_000_000)
        );

        let mut equal_peers = ActionCosts::prepared(&mono_graphs, 1).unwrap();
        equal_peers.advance_to(1_000_000_000, 30_000_000_000);
        equal_peers.observe(&make_test_step(GraphKind::Prefill, 1, 2048, 2048), make_test_timing(300_000_000));
        equal_peers.observe(&make_test_step(GraphKind::Prefill, 1, 16384, 16384), make_test_timing(300_000_000));
        assert_eq!(
            equal_peers.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0),
            Some(300_000_000)
        );

        // Decode floor exceeding t_hi clamps cleanly to t_hi without underflow.
        let mut high_floor = ActionCosts::prepared(&mono_graphs, 1).unwrap();
        high_floor.advance_to(1_000_000_000, 30_000_000_000);
        high_floor.observe(&make_test_step(GraphKind::Decode, 1, 1, 1), make_test_timing(400_000_000));
        high_floor.observe(&make_test_step(GraphKind::Prefill, 1, 16384, 16384), make_test_timing(250_000_000));
        assert_eq!(
            high_floor.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0),
            Some(250_000_000)
        );
    }

    #[test]
    fn interpolated_prefill_duration_excludes_resume_from_decode_floor() {
        let graphs = vec![
            make_test_graph("p128", GraphKind::Prefill, 1, 128),
            make_test_graph("p16384", GraphKind::Prefill, 1, 16384),
            make_test_graph("r1", GraphKind::Resume, 1, 1),
            make_test_graph("d1", GraphKind::Decode, 1, 1),
            make_test_graph("s1", GraphKind::Speculative, 1, 2),
        ];
        let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
        costs.advance_to(1_000_000_000, 30_000_000_000);
        costs.observe(&make_test_step(GraphKind::Prefill, 1, 16384, 16384), make_test_timing(225_000_000));
        costs.observe(&make_test_step(GraphKind::Resume, 1, 1, 1), make_test_timing(500_000));

        // Resume runs only vocabulary projection and sampling; it must not supply a forward-pass floor.
        assert_eq!(costs.interpolated_prefill_duration(GraphKind::Prefill, 128, 128, 0), None);

        // Once Decode is measured, interpolation uses the Decode floor rather than Resume.
        costs.observe(&make_test_step(GraphKind::Decode, 1, 1, 1), make_test_timing(18_000_000));
        let expected_decode = 18_000_000 + (225_000_000 - 18_000_000) * 128 / 16384;
        assert_eq!(
            costs.interpolated_prefill_duration(GraphKind::Prefill, 128, 128, 0),
            Some(expected_decode)
        );

        // Speculative steps also represent full forward passes and participate in the floor.
        costs.observe(&make_test_step(GraphKind::Speculative, 1, 2, 2), make_test_timing(15_000_000));
        let expected_spec = 15_000_000 + (225_000_000 - 15_000_000) * 128 / 16384;
        assert_eq!(
            costs.interpolated_prefill_duration(GraphKind::Prefill, 128, 128, 0),
            Some(expected_spec)
        );
    }

    #[test]
    fn mixed_cost_model_tracks_zero_fill_partial_fill_deep_context_and_peer_slope() {
        use crate::scheduler::{MixedStep, RequestHandle, ScheduledLane};

        let make_mixed = |name: &str, batch: usize, width: usize, prefill: usize| GraphDescriptor { output_bindings: vec![],
            name: name.into(),
            kind: GraphKind::Mixed,
            sampling_mode: SamplingMode::General,
            confidence_width: 0,
            draft_tokens: 0,
            handle: 1,
            batch_capacity: batch,
            token_capacity: width,
            packed_token_capacity: 0,
            prefill_capacity: prefill,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        };
        let mixed_step = |batch: usize,
                          width: usize,
                          prefill: usize,
                          prompt: Option<(usize, u64)>| ScheduledStep {
            draft_tokens: 0,
            kind: GraphKind::Mixed,
            batch_capacity: batch,
            token_capacity: width,
            packed_token_capacity: 0,
            mixed: Some(MixedStep {
                prefill_capacity: prefill,
                prefill_row: prompt.map(|_| 0),
                speculative: width > 1,
            }),
            lanes: match prompt {
                Some((tokens, start_position)) => vec![
                    ScheduledLane {
                        request: RequestHandle { slot: 0, generation: 1 },
                        start_position,
                        tokens,
                    },
                    ScheduledLane {
                        request: RequestHandle { slot: 1, generation: 1 },
                        start_position: 128,
                        tokens: width,
                    },
                ],
                None => vec![ScheduledLane {
                    request: RequestHandle { slot: 1, generation: 1 },
                    start_position: 128,
                    tokens: width,
                }],
            },
            requires_feedback: true,
        };

        let graphs = vec![
            make_mixed("m4-1-512", 4, 1, 512),
            make_mixed("m4-1-2048", 4, 1, 2048),
            make_mixed("m2-1-512", 2, 1, 512),
        ];
        let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
        let ttl = 30_000_000_000u64;
        costs.advance_to(1_000_000_000, ttl);

        // Observe decode-only (work=0, 15 ms), full shallow prefill (2048 @ 0, 95 ms),
        // and deep-context full prefill (2048 @ 32768, 175 ms).
        costs.observe(&mixed_step(4, 1, 2048, None), make_test_timing(15_000_000));
        costs.observe(&mixed_step(4, 1, 2048, Some((2048, 0))), make_test_timing(95_000_000));
        costs.observe(&mixed_step(4, 1, 2048, Some((2048, 32_768))), make_test_timing(175_000_000));

        // 50 consecutive decode-only or short-tail steps must not poison full-chunk predictions.
        for _ in 0..50 {
            costs.observe(&mixed_step(4, 1, 2048, None), make_test_timing(15_000_000));
            costs.observe(&mixed_step(4, 1, 2048, Some((256, 0))), make_test_timing(25_000_000));
        }
        let decode_only = costs.mixed_duration(4, 1, 2048, 0, 0).unwrap();
        let quarter_fill = costs.mixed_duration(4, 1, 2048, 512, 0).unwrap();
        let full_shallow = costs.mixed_duration(4, 1, 2048, 2048, 0).unwrap();
        let full_mid_ctx = costs.mixed_duration(4, 1, 2048, 2048, 16_384).unwrap();
        let full_deep = costs.mixed_duration(4, 1, 2048, 2048, 32_768).unwrap();
        assert!((decode_only as i64 - 15_000_000).abs() < 2_000_000, "decode_only={decode_only}");
        assert!((quarter_fill as i64 - 35_000_000).abs() < 3_000_000, "quarter={quarter_fill}");
        assert!((full_shallow as i64 - 95_000_000).abs() < 3_000_000, "shallow={full_shallow}");
        assert!((full_mid_ctx as i64 - 135_000_000).abs() < 3_000_000, "mid={full_mid_ctx}");
        assert!((full_deep as i64 - 175_000_000).abs() < 3_000_000, "deep={full_deep}");

        // ActionCosts::get routes Mixed steps through (work, start_position).
        assert_eq!(costs.get(&mixed_step(4, 1, 2048, None)), Some(decode_only));
        assert_eq!(costs.get(&mixed_step(4, 1, 2048, Some((2048, 32_768)))), Some(full_deep));

        // Smaller same-(batch, width) Mixed peer borrows per-token KV-context slope from 2048,
        // while a different-batch peer (batch=2) does not cross-borrow.
        costs.observe(&mixed_step(4, 1, 512, Some((512, 0))), make_test_timing(35_000_000));
        costs.observe(&mixed_step(2, 1, 512, Some((512, 0))), make_test_timing(30_000_000));
        let borrowed_512 = costs.mixed_duration(4, 1, 512, 512, 32_768).unwrap();
        let isolated_b2 = costs.mixed_duration(2, 1, 512, 512, 32_768).unwrap();
        assert!(
            (borrowed_512 as i64 - 55_000_000).abs() < 3_000_000,
            "same-(B,W) peer must borrow 20ms KV slope at 32k: {borrowed_512}"
        );
        assert_eq!(isolated_b2, 30_000_000, "different batch must not borrow slope");

        // Super-linear fill without a work==0 sample (NNLS clamps theta_0 = 0) must fall back
        // to t_at_umin for work==0 instead of returning 1 ns.
        costs.advance_to(1_000_000_000 + ttl + 1, ttl);
        costs.observe(&mixed_step(2, 1, 512, Some((128, 0))), make_test_timing(20_000_000));
        costs.observe(&mixed_step(2, 1, 512, Some((512, 0))), make_test_timing(90_000_000));
        let safe_zero = costs.mixed_duration(2, 1, 512, 0, 0).unwrap();
        assert!(
            safe_zero >= 20_000_000,
            "zero-intercept fit must not extrapolate work==0 below t_at_umin: {safe_zero}"
        );

        // Barely sub-linear positive-fill observations without a zero_fill sample fit a tiny
        // positive theta[0]; predict(0, 0) must still return t_at_umin rather than collapsing to 1 ns.
        costs.advance_to(1_000_000_000 + 2 * ttl + 2, ttl);
        costs.observe(&mixed_step(2, 1, 512, Some((128, 0))), make_test_timing(20_000_000));
        costs.observe(&mixed_step(2, 1, 512, Some((512, 0))), make_test_timing(79_999_999));
        let guarded_zero = costs.mixed_duration(2, 1, 512, 0, 0).unwrap();
        assert_eq!(
            guarded_zero, 20_000_000,
            "barely sub-linear positive-fill points without zero_fill must not collapse work==0"
        );

        // Post-TTL zero_fill-only observations must price decode-only (work==0) accurately while
        // leaving positive-fill queries unmeasured (0 ns, non-constant) until a positive-fill step
        // executes, so full-chunk prefills are never under-priced at decode_ns.
        costs.advance_to(1_000_000_000 + 3 * ttl + 3, ttl);
        costs.observe(&mixed_step(4, 1, 2048, None), make_test_timing(15_000_000));
        let zero_only_pred = costs.mixed_entry(4, 1, 2048).flatten().unwrap();
        assert_eq!(zero_only_pred.constant_ns(), None);
        assert!(!zero_only_pred.has_positive_fill());
        assert_eq!(costs.mixed_duration(4, 1, 2048, 0, 0), Some(15_000_000));
        assert_eq!(costs.mixed_duration(4, 1, 2048, 2048, 0), Some(0));
        assert_eq!(costs.mixed_duration(4, 1, 2048, 2048, 32_768), Some(0));

        // Adding a single narrow positive tail (u=0.0625) on top of zero_fill must still apply
        // the bounded 4x upward floor over positive-fill strata (64 ms vs 31 ms raw NNLS).
        costs.observe(&mixed_step(4, 1, 2048, Some((128, 0))), make_test_timing(16_000_000));
        let guarded_with_zero = costs.mixed_duration(4, 1, 2048, 2048, 0).unwrap();
        assert_eq!(guarded_with_zero, 64_000_000);

        // Post-TTL single narrow positive tail (no zero_fill) applies bounded 4x upward floor.
        costs.advance_to(1_000_000_000 + 4 * ttl + 4, ttl);
        costs.observe(&mixed_step(4, 1, 2048, Some((128, 0))), make_test_timing(20_000_000));
        let guarded = costs.mixed_duration(4, 1, 2048, 2048, 0).unwrap();
        assert_eq!(guarded, 80_000_000);
    }

    #[test]
    fn mixed_borrowed_context_slope_preserves_measured_zero_fill_decode_cost() {
        use crate::scheduler::{MixedStep, RequestHandle, ScheduledLane};

        let make_mixed = |name: &str, batch: usize, width: usize, prefill: usize| GraphDescriptor {
            output_bindings: vec![],
            tuned_bindings: vec![],
            confidence_width: 0,
            draft_tokens: 0,
            packed_token_capacity: 0,
            name: name.into(),
            kind: GraphKind::Mixed,
            sampling_mode: SamplingMode::General,
            handle: 1,
            batch_capacity: batch,
            token_capacity: width,
            prefill_capacity: prefill,
            estimated_duration_ns: 0,
            input_bindings: vec![],
        };
        let mixed_step = |batch: usize,
                          width: usize,
                          prefill: usize,
                          prompt: Option<(usize, u64)>| ScheduledStep {
            draft_tokens: 0,
            kind: GraphKind::Mixed,
            batch_capacity: batch,
            token_capacity: width,
            packed_token_capacity: 0,
            mixed: Some(MixedStep {
                prefill_capacity: prefill,
                prefill_row: prompt.map(|_| 0),
                speculative: width > 1,
            }),
            lanes: match prompt {
                Some((tokens, start_position)) => vec![
                    ScheduledLane {
                        request: RequestHandle { slot: 0, generation: 1 },
                        start_position,
                        tokens,
                    },
                    ScheduledLane {
                        request: RequestHandle { slot: 1, generation: 1 },
                        start_position: 128,
                        tokens: width,
                    },
                ],
                None => vec![ScheduledLane {
                    request: RequestHandle { slot: 1, generation: 1 },
                    start_position: 128,
                    tokens: width,
                }],
            },
            requires_feedback: true,
        };

        // Larger same-(batch,width) peer measures decode-only 15 ms, full shallow 100 ms,
        // and full deep-context 180 ms at pos 32768 (h=8), giving a 10 ms-per-h slope
        // (5 ms borrowed by the 512-token Mixed graph).
        let graphs = vec![
            make_mixed("m4-1-1024", 4, 1, 1024),
            make_mixed("m4-1-512", 4, 1, 512),
        ];
        let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
        let ttl = 30_000_000_000u64;
        costs.advance_to(1_000_000, ttl);
        costs.observe(&mixed_step(4, 1, 1024, None), make_test_timing(15_000_000));
        costs.observe(&mixed_step(4, 1, 1024, Some((1024, 0))), make_test_timing(100_000_000));
        costs.observe(
            &mixed_step(4, 1, 1024, Some((1024, 32_768))),
            make_test_timing(180_000_000),
        );

        // Smaller Mixed graph has a real zero-fill (decode-only) observation at 10 ms and a
        // nonzero-context full observation at h=0.5 (pos 2048) of 60 ms.
        costs.observe(&mixed_step(4, 1, 512, None), make_test_timing(10_000_000));
        costs.observe(
            &mixed_step(4, 1, 512, Some((512, 2048))),
            make_test_timing(60_000_000),
        );

        // Borrowed context slope must not move the measured zero-fill decode-only cost.
        assert_eq!(
            costs.mixed_duration(4, 1, 512, 0, 0),
            Some(10_000_000),
            "borrowed context slope corrupted measured decode-only Mixed pricing"
        );
        // The observed nonzero-context point remains anchored at 60 ms, while pos 0 is
        // de-biased to 57.5 ms (10 ms zero-fill + 47.5 ms fill; 5 ms borrowed slope * h=0.5).
        assert_eq!(
            costs.mixed_duration(4, 1, 512, 512, 2048),
            Some(60_000_000)
        );
        let pos0 = costs.mixed_duration(4, 1, 512, 512, 0).unwrap();
        assert!(
            (57_000_000..=58_000_000).contains(&pos0),
            "expected de-biased pos0 ~57.5 ms, got {pos0}"
        );
        let affine = costs.mixed_entry(4, 1, 512).flatten().unwrap().full_chunk_affine();
        assert!((affine.intercept_ns - 57_500_000.0).abs() < 1_000.0, "{affine:?}");
        assert!((affine.slope_per_pos_ns - 5_000_000.0 / 4096.0).abs() < 10.0, "{affine:?}");
    }

    #[test]
    fn interpolated_prefill_duration_extrapolates_upward_from_smaller_peers_or_decode_floor() {
        const MS: u64 = 1_000_000;
        let graphs = vec![
            make_test_graph("d2", GraphKind::Decode, 2, 1),
            make_test_graph("r1", GraphKind::Resume, 1, 1),
            make_test_graph("p128", GraphKind::Prefill, 1, 128),
            make_test_graph("p256", GraphKind::Prefill, 1, 256),
            make_test_graph("p512", GraphKind::Prefill, 1, 512),
            make_test_graph("p4096", GraphKind::Prefill, 1, 4096),
            make_test_graph("t4096", GraphKind::TerminalPrefill, 1, 4096),
            make_test_graph("s256", GraphKind::ScoredPrefill, 1, 256),
            make_test_graph("s4096", GraphKind::ScoredPrefill, 1, 4096),
        ];
        let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
        costs.advance_to(1_000_000_000, 30_000_000_000);
        costs.observe(&make_test_step(GraphKind::Decode, 2, 1, 1), make_test_timing(45 * MS));
        costs.observe(&make_test_step(GraphKind::Resume, 1, 1, 1), make_test_timing(500_000));
        costs.observe(&make_test_step(GraphKind::Prefill, 1, 256, 256), make_test_timing(145 * MS));

        assert!(costs.has_measured_decode());
        assert!(costs.has_measured_prefill_peer(GraphKind::Prefill));
        assert!(costs.has_measured_prefill_peer(GraphKind::TerminalPrefill));
        assert!(!costs.has_measured_prefill_peer(GraphKind::ScoredPrefill));

        // Upward secant from (0, decode_floor=45ms) through (256, 145ms):
        // slope = 100ms / 256 tok -> 512 => 245ms, 4096 => 1645ms (including TerminalPrefill sibling).
        assert_eq!(
            costs.interpolated_prefill_duration(GraphKind::Prefill, 512, 512, 0),
            Some(245 * MS)
        );
        assert_eq!(
            costs.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0),
            Some(1645 * MS)
        );
        assert_eq!(
            costs.interpolated_prefill_duration(GraphKind::TerminalPrefill, 4096, 4096, 0),
            Some(1645 * MS)
        );
        // ScoredPrefill remains isolated from Prefill/TerminalPrefill peers.
        assert_eq!(
            costs.interpolated_prefill_duration(GraphKind::ScoredPrefill, 4096, 4096, 0),
            None
        );

        // Two smaller measured peers (lo_prev=128 @ 95ms, lo=256 @ 155ms) take precedence over decode_floor:
        // slope = 60ms / 128 tok -> 512 => 155 + 60 * 2 = 275ms.
        let mut two_peers = ActionCosts::prepared(&graphs, 1).unwrap();
        two_peers.advance_to(1_000_000_000, 30_000_000_000);
        two_peers.observe(&make_test_step(GraphKind::Decode, 2, 1, 1), make_test_timing(45 * MS));
        two_peers.observe(&make_test_step(GraphKind::Prefill, 1, 128, 128), make_test_timing(95 * MS));
        two_peers.observe(&make_test_step(GraphKind::Prefill, 1, 256, 256), make_test_timing(155 * MS));
        assert_eq!(
            two_peers.interpolated_prefill_duration(GraphKind::Prefill, 512, 512, 0),
            Some(275 * MS)
        );

        // Non-monotonic smaller peers (t_lo <= t_prev) fall back to decode_floor when t_lo > decode_floor.
        let mut non_mono = ActionCosts::prepared(&graphs, 1).unwrap();
        non_mono.advance_to(1_000_000_000, 30_000_000_000);
        non_mono.observe(&make_test_step(GraphKind::Decode, 2, 1, 1), make_test_timing(45 * MS));
        non_mono.observe(&make_test_step(GraphKind::Prefill, 1, 128, 128), make_test_timing(200 * MS));
        non_mono.observe(&make_test_step(GraphKind::Prefill, 1, 256, 256), make_test_timing(145 * MS));
        assert_eq!(
            non_mono.interpolated_prefill_duration(GraphKind::Prefill, 512, 512, 0),
            Some(245 * MS)
        );

        // When t_lo <= decode_floor and no strictly increasing smaller peer exists, return None
        // so fast/synthetic catalogs are never trapped on a tiny bucket.
        let below_graphs = vec![
            make_test_graph("d1", GraphKind::Decode, 1, 1),
            make_test_graph("p64", GraphKind::Prefill, 1, 64),
            make_test_graph("p4096", GraphKind::Prefill, 1, 4096),
        ];
        let mut below_floor = ActionCosts::prepared(&below_graphs, 1).unwrap();
        below_floor.advance_to(1_000_000_000, 30_000_000_000);
        below_floor.observe(&make_test_step(GraphKind::Decode, 1, 1, 1), make_test_timing(15 * MS));
        below_floor.observe(&make_test_step(GraphKind::Prefill, 1, 64, 64), make_test_timing(3 * MS));
        assert_eq!(
            below_floor.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0),
            None
        );

        // Resume-only does not satisfy has_measured_decode or provide an upward floor.
        let resume_graphs = vec![
            make_test_graph("r1", GraphKind::Resume, 1, 1),
            make_test_graph("p256", GraphKind::Prefill, 1, 256),
            make_test_graph("p4096", GraphKind::Prefill, 1, 4096),
        ];
        let mut resume_only = ActionCosts::prepared(&resume_graphs, 1).unwrap();
        resume_only.advance_to(1_000_000_000, 30_000_000_000);
        resume_only.observe(&make_test_step(GraphKind::Resume, 1, 1, 1), make_test_timing(500_000));
        resume_only.observe(&make_test_step(GraphKind::Prefill, 1, 256, 256), make_test_timing(145 * MS));
        assert!(!resume_only.has_measured_decode());
        assert_eq!(
            resume_only.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0),
            None
        );

        // Extreme durations clamp cleanly to u64::MAX without overflow.
        let mut extreme = ActionCosts::prepared(&below_graphs, 1).unwrap();
        extreme.advance_to(1_000_000_000, 30_000_000_000);
        extreme.observe(&make_test_step(GraphKind::Decode, 1, 1, 1), make_test_timing(1));
        extreme.observe(&make_test_step(GraphKind::Prefill, 1, 64, 64), make_test_timing(u64::MAX / 2));
        assert_eq!(
            extreme.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0),
            Some(u64::MAX)
        );
    }

    #[test]
    fn interpolated_prefill_duration_upward_extrapolation_is_order_independent() {
        const MS: u64 = 1_000_000;
        let specs = [
            ("d1", GraphKind::Decode, 1usize, 1usize, Some(20 * MS)),
            ("p128", GraphKind::Prefill, 1, 128, Some(60 * MS)),
            ("p256", GraphKind::Prefill, 1, 256, Some(110 * MS)),
            ("t256", GraphKind::TerminalPrefill, 1, 256, Some(125 * MS)),
            ("p512", GraphKind::Prefill, 1, 512, Some(230 * MS)),
            ("t512", GraphKind::TerminalPrefill, 1, 512, Some(245 * MS)),
            ("p4096", GraphKind::Prefill, 1, 4096, None),
            ("t4096", GraphKind::TerminalPrefill, 1, 4096, None),
        ];
        let orderings: [[usize; 8]; 4] = [
            [0, 1, 2, 3, 4, 5, 6, 7],
            [7, 6, 5, 4, 3, 2, 1, 0],
            [5, 3, 1, 4, 2, 0, 6, 7],
            [2, 5, 1, 3, 4, 0, 7, 6],
        ];
        for perm in orderings {
            let graphs: Vec<_> = perm
                .iter()
                .map(|&i| {
                    let (name, kind, b, tok, _) = specs[i];
                    make_test_graph(name, kind, b, tok)
                })
                .collect();
            let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
            costs.advance_to(1_000_000_000, 30_000_000_000);
            for &i in &perm {
                let (_, kind, b, tok, dur) = specs[i];
                if let Some(ns) = dur {
                    costs.observe(&make_test_step(kind, b, tok, tok), make_test_timing(ns));
                }
            }
            assert_eq!(
                costs.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0),
                Some(1910 * MS),
                "Prefill(4096) upward extrapolation depended on registration order {perm:?}"
            );
            assert_eq!(
                costs.interpolated_prefill_duration(GraphKind::TerminalPrefill, 4096, 4096, 0),
                Some(1925 * MS),
                "TerminalPrefill(4096) upward extrapolation depended on registration order {perm:?}"
            );
        }
    }

    #[test]
    fn interpolated_packed_prefill_duration_interpolates_extrapolates_and_prefers_packed_peers() {
        const MS: u64 = 1_000_000;
        let make_packed = |name: &str, kind: GraphKind, batch: usize, width: usize, packed: usize| {
            let mut g = make_test_graph(name, kind, batch, width);
            g.packed_token_capacity = packed;
            g
        };
        let make_packed_step = |kind: GraphKind, batch: usize, width: usize, packed: usize| {
            let mut step = make_test_step(kind, batch, width, packed);
            step.packed_token_capacity = packed;
            step
        };
        let graphs = vec![
            make_test_graph("d2", GraphKind::Decode, 2, 1),
            make_test_graph("p256", GraphKind::Prefill, 1, 256),
            make_test_graph("p1024", GraphKind::Prefill, 1, 1024),
            make_packed("tp-b4-w128-p512", GraphKind::TerminalPrefill, 4, 128, 512),
            make_packed("tp-b8-w128-p1024", GraphKind::TerminalPrefill, 8, 128, 1024),
            make_packed("tp-b16-w128-p1024", GraphKind::TerminalPrefill, 16, 128, 1024),
            make_packed("tp-b16-w128-p2048", GraphKind::TerminalPrefill, 16, 128, 2048),
        ];
        let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
        costs.advance_to(1_000_000_000, 30_000_000_000);
        costs.observe(&make_test_step(GraphKind::Decode, 2, 1, 1), make_test_timing(45 * MS));
        costs.observe(&make_test_step(GraphKind::Prefill, 1, 256, 256), make_test_timing(145 * MS));

        // Upward secant from (0, decode=45ms) through solo Prefill(256)=145ms:
        // slope = 100ms / 256 tok -> packed 512 => 245ms, packed 2048 => 845ms.
        assert_eq!(
            costs.interpolated_packed_prefill_duration(GraphKind::TerminalPrefill, 512, 0),
            Some(245 * MS)
        );
        assert_eq!(
            costs.interpolated_packed_prefill_duration(GraphKind::TerminalPrefill, 2048, 0),
            Some(845 * MS)
        );

        // Once packed (4, 128, 512) is measured at 265ms and solo Prefill(1024) at 465ms:
        // - packed 1024 matches exact capacity solo Prefill(1024) = 465ms.
        // - once packed (8, 128, 1024) is measured at 485ms, packed 1024 prefers the packed peer
        //   over solo Prefill(1024), and packed 2048 extrapolates from packed 512 (265ms) and
        //   packed 1024 (485ms) -> 485 + 220 * 2 = 925ms.
        costs.observe(
            &make_packed_step(GraphKind::TerminalPrefill, 4, 128, 512),
            make_test_timing(265 * MS),
        );
        costs.observe(&make_test_step(GraphKind::Prefill, 1, 1024, 1024), make_test_timing(465 * MS));
        assert_eq!(
            costs.interpolated_packed_prefill_duration(GraphKind::TerminalPrefill, 1024, 0),
            Some(465 * MS)
        );
        costs.observe(
            &make_packed_step(GraphKind::TerminalPrefill, 8, 128, 1024),
            make_test_timing(485 * MS),
        );
        assert_eq!(
            costs.interpolated_packed_prefill_duration(GraphKind::TerminalPrefill, 1024, 0),
            Some(485 * MS)
        );
        assert_eq!(
            costs.interpolated_packed_prefill_duration(GraphKind::TerminalPrefill, 2048, 0),
            Some(925 * MS)
        );
        // Solo query at 2048 still prefers solo Prefill(1024) (465ms) over packed (485ms) on equal capacity.
        assert_eq!(
            costs.interpolated_prefill_duration(GraphKind::Prefill, 2048, 2048, 0),
            Some(865 * MS)
        );
    }

    #[test]
    fn prefill_discovery_availability_tracks_measured_counts_across_transitions() {
        let mut packed_graph = make_test_graph("packed_512", GraphKind::TerminalPrefill, 4, 128);
        packed_graph.packed_token_capacity = 512;
        let graphs = vec![
            make_test_graph("decode_b1", GraphKind::Decode, 1, 1),
            make_test_graph("spec_b1", GraphKind::Speculative, 1, 4),
            make_test_graph("resume_b1", GraphKind::Resume, 1, 1),
            make_test_graph("prefill_256", GraphKind::Prefill, 1, 256),
            make_test_graph("tprefill_256", GraphKind::TerminalPrefill, 1, 256),
            make_test_graph("scored_256", GraphKind::ScoredPrefill, 1, 256),
            packed_graph,
        ];
        let mut costs = ActionCosts::prepared(&graphs, 256).unwrap();
        let dec = make_test_step(GraphKind::Decode, 1, 1, 1);
        let spec = make_test_step(GraphKind::Speculative, 1, 4, 4);
        let res = make_test_step(GraphKind::Resume, 1, 1, 1);
        let pref = make_test_step(GraphKind::Prefill, 1, 256, 256);
        let tpref = make_test_step(GraphKind::TerminalPrefill, 1, 256, 256);
        let scored = make_test_step(GraphKind::ScoredPrefill, 1, 256, 256);
        let mut packed_step = make_test_step(GraphKind::TerminalPrefill, 4, 128, 512);
        packed_step.packed_token_capacity = 512;

        let a0 = costs.prefill_discovery_availability();
        assert!(!a0.has_measured_decode);
        assert!(!a0.has_measured_ordinary_prefill);
        assert!(!a0.has_measured_scored_prefill);

        // Resume never counts toward decode availability.
        costs.set_measured(&res, 1_000_000);
        assert!(!costs.prefill_discovery_availability().has_measured_decode);

        // 0 -> >0 -> >0 must not double-count; clearing one of two keeps decode true until both clear.
        costs.set_measured(&dec, 2_000_000);
        costs.set_measured(&dec, 3_000_000);
        costs.set_measured(&spec, 4_000_000);
        assert!(costs.prefill_discovery_availability().has_measured_decode);
        costs.set_measured(&dec, 0);
        assert!(costs.prefill_discovery_availability().has_measured_decode);
        costs.set_measured(&spec, 0);
        assert!(!costs.prefill_discovery_availability().has_measured_decode);

        // Ordinary prefill (solo and packed Prefill | TerminalPrefill) stays isolated from ScoredPrefill.
        costs.set_measured(&pref, 5_000_000);
        costs.set_measured(&tpref, 6_000_000);
        costs.set_measured(&packed_step, 8_000_000);
        let a1 = costs.prefill_discovery_availability();
        assert!(a1.has_measured_ordinary_prefill);
        assert!(!a1.has_measured_scored_prefill);
        costs.set_measured(&pref, 0);
        costs.set_measured(&tpref, 0);
        assert!(costs.prefill_discovery_availability().has_measured_ordinary_prefill);
        costs.set_measured(&packed_step, 0);
        assert!(!costs.prefill_discovery_availability().has_measured_ordinary_prefill);

        costs.set_measured(&scored, 7_000_000);
        let a2 = costs.prefill_discovery_availability();
        assert!(!a2.has_measured_ordinary_prefill);
        assert!(a2.has_measured_scored_prefill);
        costs.set_measured(&scored, 0);
        assert!(!costs.prefill_discovery_availability().has_measured_scored_prefill);
    }

    #[test]
    fn prepared_skips_multi_aspect_ratio_diffusion_graphs_on_omni_cores() {
        let mut decode_landscape =
            make_test_graph("decode_b1_1024x512", GraphKind::DiffusionDecode, 1, 2048);
        decode_landscape.output_bindings = vec![crate::execution::OutputReadback {
            buffer_name: "rgb_landscape".into(),
            rank_zero_only: true,
        }];
        let mut decode_portrait =
            make_test_graph("decode_b1_512x1024", GraphKind::DiffusionDecode, 1, 2048);
        decode_portrait.output_bindings = vec![crate::execution::OutputReadback {
            buffer_name: "rgb_portrait".into(),
            rank_zero_only: true,
        }];
        let graphs = vec![
            make_test_graph("decode_b1", GraphKind::Decode, 1, 1),
            make_test_graph("prefill_256", GraphKind::Prefill, 1, 256),
            make_test_graph("encode_b1", GraphKind::DiffusionEncode, 1, 128),
            make_test_graph("denoise_b1_2048", GraphKind::DiffusionDenoise, 1, 2048),
            decode_landscape,
            decode_portrait,
        ];
        let costs = ActionCosts::prepared(&graphs, 256).unwrap();
        assert_eq!(costs.len(), 2);
        assert_eq!(costs.batches(GraphKind::Decode), &[1]);
        assert_eq!(costs.batches(GraphKind::Prefill), &[1]);
        assert!(costs.batches(GraphKind::DiffusionEncode).is_empty());
        assert!(costs.batches(GraphKind::DiffusionDenoise).is_empty());
        assert!(costs.batches(GraphKind::DiffusionDecode).is_empty());

        // Duplicate text graph shapes are still rejected.
        let duplicate_text = vec![
            make_test_graph("decode_b1_a", GraphKind::Decode, 1, 1),
            make_test_graph("decode_b1_b", GraphKind::Decode, 1, 1),
        ];
        assert!(ActionCosts::prepared(&duplicate_text, 256).is_err());
    }

    #[test]
    fn fixed_cost_table_tracks_medians_staleness_and_refresh_order() {
        use super::FixedCostTable;
        use crate::execution::ExecutionTiming;

        assert!(FixedCostTable::new([1u32, 1u32], 1_000).is_err());

        let mut table = FixedCostTable::new([1u32, 2u32], 100).unwrap();
        assert_eq!(table.duration(1), Some(0));
        assert_eq!(table.duration(99), None);
        assert!(!table.is_fresh(1));
        assert_eq!(table.observation(1), Some((0, None, false)));

        let timing = |ns: u64| {
            let mut gpu_ns = [None; 16];
            gpu_ns[0] = Some(ns);
            ExecutionTiming {
                gpu_ns,
                wall_ns: ns,
                queued: false,
                readiness: None,
            }
        };

        table.advance_to(10, 100);
        assert_eq!(table.observe(1, timing(50)), Some(50));
        assert!(table.is_fresh(1));
        assert_eq!(table.observation(1), Some((50, Some(10), true)));
        assert_eq!(table.stale_keys().collect::<Vec<_>>(), Vec::<u32>::new());

        table.advance_to(20, 100);
        assert_eq!(table.observe(2, timing(80)), Some(80));
        assert_eq!(table.refresh_order(1), 10);
        assert_eq!(table.refresh_order(2), 20);

        table.advance_to(125, 100);
        assert!(!table.is_fresh(1));
        assert!(!table.is_fresh(2));
        assert_eq!(table.stale_keys().collect::<Vec<_>>(), vec![1, 2]);
        table.record_attempt(1);
        assert_eq!(table.refresh_order(1), 125);
        assert_eq!(table.refresh_order(2), 20);

        // Stale observation resets the rolling window instead of blending old samples.
        assert_eq!(table.observe(1, timing(200)), Some(200));
        assert!(table.is_fresh(1));
        assert_eq!(table.duration(1), Some(200));
    }

    #[test]
    fn decode_cost_model_stratifies_short_and_deep_kv_with_per_stratum_ttl() {
        let mut model = super::DecodeCostModel::new();
        let ttl = 30_000_000_000u64;
        for _ in 0..5 {
            model.observe(127_000_000, 4_096, 1_000, ttl);
        }
        for _ in 0..9 {
            model.observe(192_000_000, 32_768, 2_000, ttl);
        }
        assert_eq!(model.predict(4_096), Some(127_000_000));
        assert_eq!(model.predict(32_768), Some(192_000_000));
        assert_eq!(model.predict(12_000), Some(159_500_000));
        // Expiring stratum 0 resets only stratum 0 while preserving fresh stratum 2.
        model.observe(110_000_000, 2_048, 1_000 + ttl + 1, ttl);
        assert_eq!(model.predict(4_096), Some(110_000_000));
        assert_eq!(model.predict(32_768), Some(192_000_000));
    }

    #[test]
    fn decode_cost_model_deep_only_never_fabricates_zero_ns() {
        let mut model = super::DecodeCostModel::new();
        let ttl = 30_000_000_000u64;
        for _ in 0..5 {
            model.observe(192_000_000, 32_768, 1_000, ttl);
        }
        // Measured shapes never revert to 0 ns (unknown) on unpopulated shorter strata.
        assert_eq!(model.predict(4_096), Some(192_000_000));
        assert_eq!(model.predict(32_768), Some(192_000_000));
    }

    #[test]
    fn decode_cost_model_isolates_300k_concurrency_from_16k_and_128k() {
        let mut model = super::DecodeCostModel::new();
        let ttl = 30_000_000_000u64;
        for _ in 0..5 {
            model.observe(11_000_000, 16_384, 1_000, ttl);     // 16k C=1 -> stratum 1
            model.observe(14_000_000, 65_536, 1_000, ttl);     // 16k C=4 -> stratum 2
            model.observe(16_000_000, 131_072, 1_000, ttl);    // 128k C=1 -> stratum 3
            model.observe(19_000_000, 300_000, 1_000, ttl);    // 300k C=1 -> stratum 4
            model.observe(28_000_000, 2_400_000, 1_000, ttl);  // 300k C=8 -> stratum 6
        }
        assert_eq!(model.predict(16_384), Some(11_000_000));
        assert_eq!(model.predict(65_536), Some(14_000_000));
        assert_eq!(model.predict(131_072), Some(16_000_000));
        assert_eq!(model.predict(300_000), Some(19_000_000));
        // Stratum 5 (786k..1.57M) is separated from stratum 6 (1.57M..3.15M) and interpolates
        // cleanly between stratum 4 and stratum 6 until directly observed.
        assert_eq!(model.predict(1_200_000), Some(23_500_000));
        assert_eq!(model.predict(2_400_000), Some(28_000_000));
    }

    #[test]
    fn action_costs_get_and_packed_shapes_match_on_short_and_deep_kv() {
        let make = |name: &str, batch: usize| GraphDescriptor {
            output_bindings: vec![],
            name: name.into(),
            kind: GraphKind::Speculative,
            sampling_mode: SamplingMode::General,
            confidence_width: 7,
            draft_tokens: 7,
            handle: 1,
            batch_capacity: batch,
            token_capacity: 8,
            packed_token_capacity: batch * 8,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        };
        let graphs = vec![make("spec_b2_w8", 2), make("spec_b4_w8", 4)];
        let mut costs = ActionCosts::prepared(&graphs, 8).unwrap();
        let make_step = |batch: usize, ctx_per_lane: u64| ScheduledStep {
            draft_tokens: 7,
            kind: GraphKind::Speculative,
            batch_capacity: batch,
            token_capacity: 8,
            packed_token_capacity: batch * 8,
            mixed: None,
            lanes: (0..batch)
                .map(|slot| crate::scheduler::ScheduledLane {
                    request: crate::scheduler::RequestHandle { slot: slot as u32, generation: 1 },
                    start_position: ctx_per_lane,
                    tokens: 8,
                })
                .collect(),
            requires_feedback: false,
        };
        let timing = |gpu_ns: u64| {
            let mut t = crate::execution::ExecutionTiming {
                wall_ns: gpu_ns,
                queued: true,
                ..Default::default()
            };
            t.gpu_ns[0] = Some(gpu_ns);
            t
        };
        let b2_short = make_step(2, 1_024);
        let b4_short = make_step(4, 1_024);
        let b4_deep = make_step(4, 8_192);
        for _ in 0..5 {
            costs.observe(&b2_short, timing(96_000_000));
            costs.observe(&b4_short, timing(127_000_000));
        }
        for _ in 0..9 {
            costs.observe(&b4_deep, timing(192_000_000));
        }
        assert_eq!(costs.get(&b2_short), Some(96_000_000));
        assert_eq!(costs.get(&b4_short), Some(127_000_000));
        assert_eq!(costs.get(&b4_deep), Some(192_000_000));
        let b2_ns = costs.packed_round_shapes().find(|s| s.batch == 2).unwrap().duration_for(2_048);
        let b4_short_ns = costs.packed_round_shapes().find(|s| s.batch == 4).unwrap().duration_for(4_096);
        let b4_deep_ns = costs.packed_round_shapes().find(|s| s.batch == 4).unwrap().duration_for(32_768);
        assert_eq!(b2_ns, 96_000_000);
        assert_eq!(b4_short_ns, 127_000_000);
        assert_eq!(b4_deep_ns, 192_000_000);
        assert!(4.0 / (b4_short_ns as f64) > 2.0 / (b2_ns as f64));
    }

    #[test]
    fn decode_cost_model_expires_stale_strata_with_all_stale_fallback() {
        let mut model = super::DecodeCostModel::new();
        let ttl_ns = 10_000;
        assert_eq!(model.predict_at(4_096, 1_000, ttl_ns), None);
        model.observe(500_000_000, 4_096, 1_000, ttl_ns);
        model.observe(15_000_000, 65_536, 12_000, ttl_ns);
        assert_eq!(model.predict_at(4_096, 15_000, ttl_ns), Some(15_000_000));
        assert_eq!(model.predict_at(65_536, 15_000, ttl_ns), Some(15_000_000));
        assert_eq!(model.predict_at(4_096, 30_000, ttl_ns), Some(500_000_000));
        assert_eq!(model.predict_at(65_536, 30_000, ttl_ns), Some(15_000_000));
    }

    #[test]
    fn packed_round_shapes_clamps_dominated_narrow_shapes_within_batch() {
        let medians_at_4 = |ns: u64| {
            let mut m = [None; super::DECODE_CTX_STRATA];
            m[4] = Some(ns);
            m
        };
        let mut shapes = vec![
            super::PackedRoundShape {
                batch: 16,
                drafts: 7,
                width: 8,
                tokens: 32,
                nanos: 40_000_000,
                medians: medians_at_4(45_000_000),
                retained: medians_at_4(45_000_000),
                invalidated: [false; super::DECODE_CTX_STRATA],
            },
            super::PackedRoundShape {
                batch: 16,
                drafts: 7,
                width: 8,
                tokens: 64,
                nanos: 22_000_000,
                medians: medians_at_4(24_000_000),
                retained: medians_at_4(24_000_000),
                invalidated: [false; super::DECODE_CTX_STRATA],
            },
            super::PackedRoundShape {
                batch: 16,
                drafts: 0,
                width: 1,
                tokens: 16,
                nanos: 35_000_000,
                medians: medians_at_4(36_000_000),
                retained: medians_at_4(36_000_000),
                invalidated: [false; super::DECODE_CTX_STRATA],
            },
            super::PackedRoundShape {
                batch: 8,
                drafts: 7,
                width: 8,
                tokens: 64,
                nanos: 12_000_000,
                medians: medians_at_4(12_000_000),
                retained: medians_at_4(12_000_000),
                invalidated: [false; super::DECODE_CTX_STRATA],
            },
            super::PackedRoundShape {
                batch: 16,
                drafts: 7,
                width: 8,
                tokens: 128,
                nanos: 0,
                medians: [None; super::DECODE_CTX_STRATA],
                retained: [None; super::DECODE_CTX_STRATA],
                invalidated: [false; super::DECODE_CTX_STRATA],
            },
        ];
        super::clamp_packed_round_shapes(&mut shapes);
        // Same (batch=16, drafts=7, width=8) ladder: tokens=32 clamps down to tokens=64.
        assert_eq!(shapes[0].nanos, 22_000_000);
        assert_eq!(shapes[0].duration_for(300_000), 24_000_000);
        assert_eq!(shapes[1].nanos, 22_000_000);
        assert_eq!(shapes[1].duration_for(300_000), 24_000_000);
        // Different (drafts=0, width=1) family is NOT cross-clamped downward to drafts=7.
        assert_eq!(shapes[2].nanos, 35_000_000);
        assert_eq!(shapes[2].duration_for(300_000), 36_000_000);
        assert_eq!(shapes[3].nanos, 12_000_000);
        assert_eq!(shapes[3].duration_for(300_000), 12_000_000);
        assert_eq!(shapes[4].nanos, 0);
        assert_eq!(shapes[4].medians, [None; super::DECODE_CTX_STRATA]);
    }

    #[test]
    fn decode_cost_model_separates_eight_kv_strata_across_high_concurrency() {
        let mut model = super::DecodeCostModel::new();
        let ttl = 30_000_000_000u64;
        // 64k C=16 (~1.05M -> stratum 5), 128k C=16 (~2.1M -> stratum 6), 128k C=32 (~4.2M -> stratum 7).
        assert_eq!(super::DecodeCostModel::stratum(1_048_576), 5);
        assert_eq!(super::DecodeCostModel::stratum(2_097_152), 6);
        assert_eq!(super::DecodeCostModel::stratum(2_400_000), 6);
        assert_eq!(super::DecodeCostModel::stratum(4_194_304), 7);

        model.observe(21_000_000, 1_048_576, 1_000, ttl);
        model.observe(26_000_000, 2_097_152, 1_000, ttl);
        model.observe(39_000_000, 4_194_304, 1_000, ttl);
        assert_eq!(model.predict_at(1_048_576, 2_000, ttl), Some(21_000_000));
        assert_eq!(model.predict_at(2_097_152, 2_000, ttl), Some(26_000_000));
        assert_eq!(model.predict_at(4_194_304, 2_000, ttl), Some(39_000_000));
    }

    #[test]
    fn decode_cost_model_enforces_non_decreasing_fresh_medians_across_strata() {
        let mut model = super::DecodeCostModel::new();
        let ttl = 30_000_000_000u64;
        // Lower stratum observed with transient elevated latency while higher stratum is faster.
        model.observe(30_000_000, 4_096, 1_000, ttl);
        model.observe(24_000_000, 1_048_576, 2_000, ttl);
        model.observe(28_000_000, 2_097_152, 3_000, ttl);
        assert_eq!(model.predict_at(4_096, 4_000, ttl), Some(24_000_000));
        assert_eq!(model.predict_at(1_048_576, 4_000, ttl), Some(24_000_000));
        assert_eq!(model.predict_at(2_097_152, 4_000, ttl), Some(28_000_000));
    }

    #[test]
    fn decode_cost_model_prediction_timestamp_reports_only_used_neighbours() {
        let mut model = super::DecodeCostModel::new();
        let ttl = 30_000_000_000u64;
        // Target 50k (stratum 2) interpolates from shallow stratum 0 and deep stratum 3;
        // the newer observation in stratum 6 is not used for the prediction.
        model.observe(20_000_000, 4_096, 1_000, ttl);
        model.observe(28_000_000, 131_072, 2_000, ttl);
        model.observe(80_000_000, 2_097_152, 9_000, ttl);
        assert_eq!(model.predict_at(50_000, 10_000, ttl), Some(24_000_000));
        assert_eq!(model.stratum_observed_at_ns(50_000, 10_000, ttl), Some(2_000));
    }

    #[test]
    fn packed_round_shapes_anti_discounts_0k_narrow_shape_and_preserves_c1_behavior() {
        // C=16 scenario: speculative16x1 (drafts=0, width=1, tokens=16) measured only at 0k (13.5 ms)
        // vs P=48 (drafts=2, width=3, tokens=48) measured at 0k (16 ms) and 128k C=16 (~2.1M, 26 ms).
        let mut m_narrow = [None; super::DECODE_CTX_STRATA];
        m_narrow[0] = Some(13_500_000);
        let mut m_wide = [None; super::DECODE_CTX_STRATA];
        m_wide[0] = Some(16_000_000);
        m_wide[6] = Some(26_000_000);

        // C=1 scenario: 1x1 and 1x8 both measured at 0k and 128k (stratum 3) remain untouched.
        let mut m_c1_narrow = [None; super::DECODE_CTX_STRATA];
        m_c1_narrow[0] = Some(10_000_000);
        m_c1_narrow[3] = Some(14_000_000);
        let mut m_c1_wide = [None; super::DECODE_CTX_STRATA];
        m_c1_wide[0] = Some(12_000_000);
        m_c1_wide[3] = Some(18_000_000);

        let mut shapes = vec![
            super::PackedRoundShape {
                batch: 16,
                drafts: 0,
                width: 1,
                tokens: 16,
                nanos: 13_500_000,
                medians: m_narrow,
                retained: m_narrow,
                invalidated: [false; super::DECODE_CTX_STRATA],
            },
            super::PackedRoundShape {
                batch: 16,
                drafts: 2,
                width: 3,
                tokens: 48,
                nanos: 26_000_000,
                medians: m_wide,
                retained: m_wide,
                invalidated: [false; super::DECODE_CTX_STRATA],
            },
            super::PackedRoundShape {
                batch: 1,
                drafts: 0,
                width: 1,
                tokens: 1,
                nanos: 14_000_000,
                medians: m_c1_narrow,
                retained: m_c1_narrow,
                invalidated: [false; super::DECODE_CTX_STRATA],
            },
            super::PackedRoundShape {
                batch: 1,
                drafts: 7,
                width: 8,
                tokens: 8,
                nanos: 18_000_000,
                medians: m_c1_wide,
                retained: m_c1_wide,
                invalidated: [false; super::DECODE_CTX_STRATA],
            },
        ];
        super::clamp_packed_round_shapes(&mut shapes);

        // At 0k, 16x1 preserves its measured 13.5 ms.
        assert_eq!(shapes[0].duration_for(4_096), 13_500_000);
        // At 128k C=16 (~2.1M, stratum 6), 16x1 is scaled by 26/16 -> 21.9375 ms (<= 26 ms),
        // eliminating the artificial 0k discount.
        assert_eq!(shapes[0].duration_for(2_097_152), 21_937_500);
        assert!(shapes[0].duration_for(2_097_152) <= shapes[1].duration_for(2_097_152));
        assert_eq!(shapes[1].duration_for(2_097_152), 26_000_000);

        // C=1 shapes measured at both strata keep their exact medians with zero regression.
        assert_eq!(shapes[2].duration_for(4_096), 10_000_000);
        assert_eq!(shapes[2].duration_for(131_072), 14_000_000);
        assert_eq!(shapes[3].duration_for(4_096), 12_000_000);
        assert_eq!(shapes[3].duration_for(131_072), 18_000_000);
    }

    #[test]
    fn decode_cost_model_damps_single_post_ttl_spike_without_blocking_sustained_shift() {
        let mut model = super::DecodeCostModel::new();
        let ttl = 30_000_000_000u64;
        for i in 0..5u64 {
            model.observe(20_000_000, 2_097_152, 1_000 + i, ttl);
        }
        assert_eq!(model.predict_at(2_097_152, 2_000, ttl), Some(20_000_000));

        // Single 5x transient stall right after TTL expiry must not displace the warm median.
        let t_exp = 1_000 + ttl + 10;
        model.observe(100_000_000, 2_097_152, t_exp, ttl);
        assert_eq!(model.predict_at(2_097_152, t_exp + 1, ttl), Some(20_000_000));
        // Returning to normal keeps the warm median steady.
        model.observe(20_000_000, 2_097_152, t_exp + 2, ttl);
        assert_eq!(model.predict_at(2_097_152, t_exp + 3, ttl), Some(20_000_000));

        // Sustained 2x shift after the next TTL expiry confirms on the 2nd/3rd samples.
        let t_exp2 = t_exp + ttl + 10;
        model.observe(40_000_000, 2_097_152, t_exp2, ttl);
        assert_eq!(model.predict_at(2_097_152, t_exp2 + 1, ttl), Some(20_000_000));
        model.observe(40_000_000, 2_097_152, t_exp2 + 2, ttl);
        assert_eq!(model.predict_at(2_097_152, t_exp2 + 3, ttl), Some(30_000_000));
        model.observe(40_000_000, 2_097_152, t_exp2 + 4, ttl);
        assert_eq!(model.predict_at(2_097_152, t_exp2 + 5, ttl), Some(40_000_000));

        // Post-TTL speedup still adopts immediately without damping.
        let t_exp3 = t_exp2 + ttl + 10;
        model.observe(18_000_000, 2_097_152, t_exp3, ttl);
        assert_eq!(model.predict_at(2_097_152, t_exp3 + 1, ttl), Some(18_000_000));
    }

    #[test]
    fn action_costs_per_stratum_staleness_marks_expired_active_stratum_refreshable() {
        let make = |name: &str, drafts: usize, width: usize, packed: usize| GraphDescriptor {
            output_bindings: vec![],
            name: name.into(),
            kind: GraphKind::Speculative,
            sampling_mode: SamplingMode::General,
            confidence_width: drafts,
            draft_tokens: drafts,
            handle: 1,
            batch_capacity: 16,
            token_capacity: width,
            packed_token_capacity: packed,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        };
        let graphs = vec![
            make("spec16x1", 0, 1, 16),
            make("spec16x3_p48", 2, 3, 48),
        ];
        let mut costs = ActionCosts::prepared(&graphs, 4).unwrap();
        let ttl = 30_000_000_000u64;
        let step_for = |drafts: usize, width: usize, packed: usize, ctx_per_lane: u64| ScheduledStep {
            draft_tokens: drafts,
            kind: GraphKind::Speculative,
            batch_capacity: 16,
            token_capacity: width,
            packed_token_capacity: packed,
            mixed: None,
            lanes: (0..16)
                .map(|slot| crate::scheduler::ScheduledLane {
                    request: crate::scheduler::RequestHandle { slot, generation: 1 },
                    start_position: ctx_per_lane,
                    tokens: width,
                })
                .collect(),
            requires_feedback: false,
        };

        let s16_0k = step_for(0, 1, 16, 256);
        let s48_0k = step_for(2, 3, 48, 256);
        let s48_128k = step_for(2, 3, 48, 131_072);
        let key_16 = super::Key::from_step(&s16_0k);
        let key_48 = super::Key::from_step(&s48_0k);

        costs.advance_to(1_000, ttl);
        costs.observe(&s48_128k, make_test_timing(26_000_000));
        costs.observe(&s16_0k, make_test_timing(13_500_000));
        // Advance past TTL for the 128k stratum, then observe P=48 at 0k only.
        costs.advance_to(1_000 + ttl + 100, ttl);
        costs.observe(&s48_0k, make_test_timing(16_000_000));

        // Globally P=48 looks fresh (from the 0k sample), but at 128k C=16 (~2.1M) it is stale
        // and eligible for refresh.
        assert!(costs.is_fresh(key_48));
        assert!(costs.is_fresh_for_kv(key_48, 4_096));
        assert!(!costs.is_fresh_for_kv(key_48, 2_097_152));
        let stale_deep: Vec<_> = costs.stale_keys_for_kv(2_097_152).collect();
        assert!(stale_deep.contains(&key_48));
        assert!(stale_deep.contains(&key_16));
        assert_eq!(costs.refresh_order_for_kv(key_48, 2_097_152), 1_000);
    }

    #[test]
    fn periodic_post_ttl_slow_probes_adopt_upward_shift_on_second_consecutive_probe() {
        let mut model = super::DecodeCostModel::new();
        let ttl = 30_000_000_000u64;
        model.observe(20_000_000, 2_097_152, 1_000, ttl);
        assert_eq!(model.predict_at(2_097_152, 2_000, ttl), Some(20_000_000));

        // 1st post-TTL RefreshStart probe (40 ms) stays damped at 20 ms.
        let t1 = 1_000 + ttl + 10;
        model.observe(40_000_000, 2_097_152, t1, ttl);
        assert_eq!(model.predict_at(2_097_152, t1 + 1, ttl), Some(20_000_000));

        // 2nd consecutive post-TTL RefreshStart probe (> ttl_ns later, 40 ms) must advance
        // above 20 ms instead of staying pinned forever.
        let t2 = 1_000 + 2 * ttl + 20;
        model.observe(40_000_000, 2_097_152, t2, ttl);
        let adopted = model.predict_at(2_097_152, t2 + 1, ttl).unwrap();
        assert!(
            adopted > 20_000_000,
            "second consecutive post-TTL slow probe must advance median above 20 ms, got {adopted}"
        );
        assert_eq!(adopted, 40_000_000);

        // A non-slow post-TTL observation resets the streak so a subsequent single transient spike
        // is damped again.
        let t3 = t2 + ttl + 10;
        model.observe(20_000_000, 2_097_152, t3, ttl);
        assert_eq!(model.predict_at(2_097_152, t3 + 1, ttl), Some(20_000_000));
        let t4 = t3 + ttl + 10;
        model.observe(100_000_000, 2_097_152, t4, ttl);
        assert_eq!(model.predict_at(2_097_152, t4 + 1, ttl), Some(20_000_000));
    }

    #[test]
    fn decode_cost_model_ttl_expiry_uses_fresh_neighbors_then_all_stale_fallback() {
        let mut model = super::DecodeCostModel::new();
        let ttl = 10_000u64;
        model.observe(12_000_000, 10_000, 1_000, ttl);
        model.observe(9_000_000, 1_000, 2_000, ttl);
        // At exact TTL equality for the deeper observation, fresh shallow data prices
        // lookups while the exact stratum timestamp remains its observation time.
        let deep_expiry = 1_000 + ttl;
        assert_eq!(model.predict_at(10_000, deep_expiry, ttl), Some(9_000_000));
        assert_eq!(model.predict_at(1_000, deep_expiry, ttl), Some(9_000_000));
        assert_eq!(model.predict_at(40_000, deep_expiry, ttl), Some(9_000_000));
        assert_eq!(model.stratum_observed_at_ns(10_000, deep_expiry, ttl), Some(1_000));
        assert_eq!(model.stratum_observed_at_ns(40_000, deep_expiry, ttl), Some(2_000));

        // Once every stratum is stale, retained medians are the all-stale fallback while
        // unmeasured timestamps report the retained neighbour actually used.
        let shallow_expiry = 2_000 + ttl;
        assert_eq!(model.predict_at(10_000, shallow_expiry, ttl), Some(12_000_000));
        assert_eq!(model.predict_at(1_000, shallow_expiry, ttl), Some(9_000_000));
        assert_eq!(model.predict_at(40_000, shallow_expiry, ttl), Some(12_000_000));
        assert_eq!(model.stratum_observed_at_ns(40_000, shallow_expiry, ttl), Some(1_000));
        model.assert_invariants();
    }

    #[test]
    fn decode_cost_model_isolated_spike_hold_keeps_ranking_and_pending_obligation() {
        let mut model = super::DecodeCostModel::new();
        let ttl = 30_000_000_000u64;
        let ms = 1_000_000u64;
        let short = 1_000u64;
        let deep = 10_000u64;
        let s_short = super::DecodeCostModel::stratum(short);
        let s_deep = super::DecodeCostModel::stratum(deep);

        model.observe_speculative(12 * ms, short, 10 * ms, ttl, false);
        model.observe_speculative(12 * ms, short, 20 * ms, ttl, true);
        model.observe_speculative(14 * ms, deep, 30 * ms, ttl, true);
        let update = model.observe_speculative(28 * ms, deep, 40 * ms, ttl, true);
        assert_eq!(update, super::ObservationUpdate::Hold);
        assert_eq!(model.stratum_median(deep), Some(14 * ms));
        assert!(model.strata[s_deep].pending_spike);
        assert_eq!(model.summary_state(), super::ObservationState::StaleSingleSample);

        model.invalidate_sibling_strata();
        assert!(model.strata[s_short].invalidated);
        assert!(model.strata[s_deep].pending_spike);
        assert_eq!(model.summary_state(), super::ObservationState::StaleSingleSample);

        assert_eq!(
            model.observe_speculative(9 * ms, short, 50 * ms, ttl, false),
            super::ObservationUpdate::Reset
        );
        assert_eq!(model.stratum_median(short), Some(9 * ms));
        assert!(model.strata[s_short].confirmed);
        assert!(!model.strata[s_short].invalidated);
        assert!(model.strata[s_deep].pending_spike);
        assert_eq!(model.stratum_median(deep), Some(14 * ms));

        assert_eq!(
            model.observe_speculative(28 * ms, deep, 60 * ms, ttl, false),
            super::ObservationUpdate::Reset
        );
        assert_eq!(model.stratum_median(deep), Some(28 * ms));
        assert!(model.strata[s_deep].confirmed);
        assert!(!model.strata[s_deep].pending_spike);
        assert!(!model.strata[s_deep].invalidated);
        assert_eq!(model.summary_state(), super::ObservationState::Confirmed);
        model.assert_invariants();
    }

    #[test]
    fn decode_cost_model_invariants_hold_over_exhaustive_two_stratum_sequences() {
        let ttl = 30_000_000_000u64;
        let ms = 1_000_000u64;
        let kvs = [1_000u64, 10_000u64];
        let samples = [9 * ms, 10 * ms, 15 * ms];
        let choices: Vec<(usize, u64)> = (0..kvs.len())
            .flat_map(|stratum| samples.into_iter().map(move |sample| (stratum, sample)))
            .collect();
        let sequence_count = choices.len().pow(4);
        for code in 0..sequence_count {
            let mut remaining = code;
            let mut sequence = [(0usize, 0u64); 4];
            for slot in &mut sequence {
                *slot = choices[remaining % choices.len()];
                remaining /= choices.len();
            }
            let mut model = super::DecodeCostModel::new();
            for (step, &(stratum_index, sample)) in sequence.iter().enumerate() {
                let total_kv = kvs[stratum_index];
                let s = super::DecodeCostModel::stratum(total_kv);
                let now = (step as u64 + 1) * ms;
                let before_medians = model.medians_array();
                let before: Vec<_> = model
                    .strata
                    .iter()
                    .map(|st| {
                        (
                            st.median,
                            st.observed_at_ns,
                            st.invalidated,
                            st.pending_spike,
                            st.confirmed,
                        )
                    })
                    .collect();
                let graph_confirmed_before = model.strata.iter().any(|st| {
                    st.median.is_some() && st.confirmed && !st.invalidated
                });
                let fresh = model.is_stratum_fresh(total_kv, now, ttl);
                let update =
                    model.observe_speculative(sample, total_kv, now, ttl, fresh);
                model.assert_invariants();

                // Every transition targets only the observed stratum; unrelated retained
                // medians, invalidation, and pending obligations remain intact.
                for (other_s, st) in model.strata.iter().enumerate() {
                    if other_s != s {
                        assert_eq!(
                            (
                                st.median,
                                st.observed_at_ns,
                                st.invalidated,
                                st.pending_spike,
                                st.confirmed,
                            ),
                            before[other_s],
                            "sequence {sequence:?} step {step} mutated unrelated stratum {other_s}"
                        );
                    }
                }

                match update {
                    super::ObservationUpdate::Hold => {
                        assert_eq!(
                            model.medians_array(),
                            before_medians,
                            "sequence {sequence:?} step {step}: Hold mutated retained medians"
                        );
                        assert!(model.strata[s].pending_spike);
                        assert!(model.strata[s].invalidated);
                    }
                    super::ObservationUpdate::Reset => {
                        if before[s].3 || before[s].2 {
                            assert!(!model.strata[s].pending_spike);
                            assert!(!model.strata[s].invalidated);
                            assert!(model.strata[s].confirmed);
                        }
                        assert_eq!(model.stratum_median(total_kv), Some(sample));
                    }
                    super::ObservationUpdate::Keep => {
                        assert!(!model.strata[s].pending_spike);
                        assert!(!model.strata[s].invalidated);
                        assert!(model.strata[s].median.is_some());
                        assert_eq!(
                            model.strata[s].confirmed,
                            before_medians[s].is_some() || graph_confirmed_before,
                            "sequence {sequence:?} step {step}: unexpected confirmation state"
                        );
                    }
                }
            }
        }
    }
}
