/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Request-local speculative acceptance metadata.

use crate::Result;

pub fn graph_catalog(
    batches: &[usize],
    widths: &[usize],
    fixed: Option<usize>,
    capacity: usize,
) -> Vec<(usize, Vec<usize>)> {
    if widths.is_empty() {
        return Vec::new();
    }
    batches
        .iter()
        .copied()
        .filter(|&batch| batch >= 1 && batch <= capacity)
        .map(|batch| {
            (
                batch,
                fixed.map_or_else(|| widths.to_vec(), |width| vec![width]),
            )
        })
        .collect()
}

pub fn validate_widths(widths: &[usize]) -> Result<()> {
    if !widths.is_empty()
        && (widths[0] != 1
            || widths.windows(2).any(|w| w[0] >= w[1])
            || widths.iter().any(|w| *w == 0))
    {
        return Err(
            "speculative widths must be sorted unique positive integers including 1".into(),
        );
    }
    Ok(())
}

const PREFIX_ESTIMATE_HALF_LIFE: f64 = 32.0;
const PREFIX_ESTIMATE_MAX_WEIGHT: f64 = 40.0;

/// A bounded observation mean whose information ages as the request advances.
#[derive(Clone, Copy, Debug)]
pub(super) struct PrefixEstimate {
    mean: f64,
    weight: f64,
    observed_at: u32,
}
impl PrefixEstimate {
    pub fn new(mean: f64, generated: u32) -> Self {
        Self { mean, weight: 2.0, observed_at: generated }
    }

    pub fn weight_at(&self, generated: u32) -> f64 {
        self.weight
            * (-f64::from(generated.saturating_sub(self.observed_at)) / PREFIX_ESTIMATE_HALF_LIFE)
                .exp2()
    }

    pub fn mean(&self) -> f64 { self.mean }

    pub fn upper(&self, generated: u32) -> f64 {
        (self.mean + (20.0f64.ln() / (2.0 * self.weight_at(generated))).sqrt()).min(1.0)
    }

    pub fn observe(&mut self, value: f64, generated: u32) {
        self.observe_weighted(value, 1.0, generated);
    }

    pub fn observe_weighted(&mut self, value: f64, sample_weight: f64, generated: u32) {
        debug_assert!(value.is_finite() && (0.0..=1.0).contains(&value));
        debug_assert!(sample_weight.is_finite() && (0.0..=1.0).contains(&sample_weight));
        if sample_weight <= 1e-6 {
            return;
        }
        self.weight = (self.weight_at(generated) + sample_weight).min(PREFIX_ESTIMATE_MAX_WEIGHT);
        self.mean += sample_weight * (value - self.mean) / self.weight;
        self.observed_at = generated;
    }
}

/// Conditional per-step acceptance of the learned proposal program.
/// Prefix survival at depth `d` is the cumulative product of step probabilities `0..=d`,
/// keeping unobserved deeper prefixes proportional to observed shallower acceptance.
#[derive(Clone)]
pub struct AcceptanceProfile {
    steps: Vec<PrefixEstimate>,
    rounds: u64,
}

impl Default for AcceptanceProfile {
    fn default() -> Self {
        Self::new(8)
    }
}

impl AcceptanceProfile {
    pub fn new(token_capacity: usize) -> Self {
        Self {
            steps: (0..token_capacity.saturating_sub(1))
                .map(|_| PrefixEstimate::new(0.5, 0))
                .collect(),
            rounds: 0,
        }
    }

    /// Starts the acceptance estimates from the cumulative prefix survival that earlier requests observed.
    pub(super) fn seeded(token_capacity: usize, population: &[f32]) -> Self {
        debug_assert_eq!(population.len(), token_capacity - 1);
        let mut profile = Self::new(token_capacity);
        let mut prev = 1.0f64;
        for (estimate, &mean) in profile.steps.iter_mut().zip(population) {
            let target = f64::from(mean).clamp(0.0, prev);
            let conditional = if prev > 1e-6 { (target / prev).clamp(0.0, 1.0) } else { 0.0 };
            *estimate = PrefixEstimate::new(conditional, 0);
            prev = target;
        }
        profile
    }

    /// Depth zero is the first draft after the pending target token.
    pub fn prefix_probability(&self, depth: usize) -> Option<f64> {
        self.steps
            .get(depth)
            .map(|_| self.curve(0, false)[depth])
    }

    pub(super) fn curve(&self, generated: u32, optimistic: bool) -> Vec<f64> {
        if !optimistic {
            let mut survival = 1.0f64;
            return self.steps.iter().map(|step| {
                survival *= step.mean().clamp(0.0, 1.0);
                survival
            }).collect();
        }
        // The optimistic conditional acceptance must be non-increasing with depth. The posterior
        // conditional means can increase when seeded from a non-log-concave population, so fit
        // their non-increasing envelope in log space (pool adjacent violations) before combining
        // it with the running minimum raw UCB. Both envelopes are non-increasing, so their max is
        // non-increasing and dominates cumulative mean survival without lifting deeper
        // conditionals above shallower caps.
        //
        // Calibration trade-off (K3r B003): the pooled log-space envelope can exceed the raw
        // shallow UCB materially when deeper conditional means are much higher than depth 0. On
        // the 7-step mixture fixture `[0.30, 0.90, ...]` the raw depth-0 UCB is ~0.49351 while
        // the pooled optimistic conditional is ~0.76928, accepting +0.27576 of exploration
        // inflation in exchange for non-increasing optimistic conditionals and preserved
        // cumulative mean dominance. This contract is pinned by unit tests and campaign T003.
        let mut blocks: Vec<(f64, usize)> = Vec::with_capacity(self.steps.len());
        for step in &self.steps {
            let mean = step.mean().clamp(0.0, 1.0);
            blocks.push(((if mean > 0.0 { mean.ln() } else { f64::NEG_INFINITY }), 1));
            while blocks.len() >= 2 {
                let last = blocks[blocks.len() - 1];
                let previous = blocks[blocks.len() - 2];
                if previous.0 / previous.1 as f64 >= last.0 / last.1 as f64 {
                    break;
                }
                blocks.pop();
                blocks.pop();
                blocks.push((previous.0 + last.0, previous.1 + last.1));
            }
        }
        let mean_envelope: Vec<f64> = blocks
            .iter()
            .flat_map(|&(sum_log, len)| {
                let value = if sum_log == f64::NEG_INFINITY {
                    0.0
                } else {
                    (sum_log / len as f64).exp().clamp(0.0, 1.0)
                };
                std::iter::repeat(value).take(len)
            })
            .collect();
        let mut survival = 1.0f64;
        let mut cond_cap = 1.0f64;
        self.steps.iter().zip(mean_envelope).map(|(step, mean_floor)| {
            cond_cap = cond_cap.min(step.upper(generated));
            survival *= cond_cap.max(mean_floor);
            survival
        }).collect()
    }

    pub fn expected_tokens(&self, width: usize) -> f64 {
        f64::from(width != 0) + self.curve(0, false)[..width.saturating_sub(1).min(self.steps.len())].iter().sum::<f64>()
    }

    pub fn rounds(&self) -> u64 {
        self.rounds
    }

    pub(super) fn information(&self, depth: usize, generated: u32) -> f64 {
        self.steps[depth].weight_at(generated)
    }

    pub(super) fn observe(
        &mut self,
        generated: u32,
        offered: usize,
        accepted: usize,
        rejected: bool,
        survival: Option<&[f32]>,
    ) {
        debug_assert!(accepted <= offered && offered <= self.steps.len());
        if offered == 0 {
            return;
        }
        let mut prev = 1.0f64;
        for (depth, value) in observed_prefixes(offered, accepted, rejected, survival) {
            let sample_weight = prev.clamp(0.0, 1.0);
            if sample_weight > 1e-6 {
                let conditional = (value / sample_weight).clamp(0.0, 1.0);
                self.steps[depth].observe_weighted(conditional, sample_weight, generated);
            }
            prev = value.clamp(0.0, prev);
        }
        self.rounds = self.rounds.saturating_add(1);
    }
}

/// Offered prefix depths whose survival a round determined, with the observed value.
/// Rejection falsifies every longer offered prefix; termination censors its suffix.
pub(super) fn observed_prefixes(offered: usize, accepted: usize, rejected: bool,
    survival: Option<&[f32]>) -> impl Iterator<Item = (usize, f64)> + '_ {
    let observed = if rejected { offered } else { accepted };
    (0..observed).map(move |depth| (depth, survival.map_or(f64::from(depth < accepted), |p| f64::from(p[depth]))))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_ages_information_without_changing_the_mean() {
        let mut estimate = PrefixEstimate::new(0.5, 0);
        for _ in 0..256 { estimate.observe(0.0, 0); }
        let mean = estimate.mean();
        let upper = estimate.upper(0);
        assert!(upper < 0.2);
        assert_eq!(estimate.mean(), mean);
        assert!(estimate.upper(128) > upper);
        assert_eq!(estimate.upper(u32::MAX), 1.0);
        estimate.observe(1.0, 4096);
        assert!(estimate.mean() > 0.99);
    }

    #[test]
    fn shallow_rounds_do_not_refresh_unobserved_suffixes() {
        let mut profile = AcceptanceProfile::default();
        // Depth 0 succeeds and depth 1 rejects 256 times so depth 1 accumulates high-weight rejection evidence.
        for _ in 0..256 { profile.observe(0, 7, 1, true, None); }
        let before = profile.curve(0, true);
        for generated in 1..=1024 {
            profile.observe(generated, 1, 1, true, None);
        }
        let means = profile.curve(1024, false);
        let upper = profile.curve(1024, true);
        assert!(means[0] > 0.99);
        assert!(means[1] < 0.01);
        assert!(upper[1] > before[1] + 0.5);
        assert!(upper.windows(2).all(|p| p[0] >= p[1]));
    }

    #[test]
    fn seeded_profile_replaces_the_geometric_prior() {
        let population = [0.9f32, 0.5, 0.25, 0.0625, 0.03125, 0.015625, 0.0078125];
        let seeded = AcceptanceProfile::seeded(8, &population);
        let fresh = AcceptanceProfile::new(8);
        for depth in 0..7 {
            assert!((seeded.prefix_probability(depth).unwrap() - f64::from(population[depth])).abs() < 1e-12,
                "depth {depth}");
        }
        assert_eq!(seeded.rounds(), 0);
        let geometric: Vec<f32> = (0..7).map(|i| 0.5f32.powi(i + 1)).collect();
        let unchanged = AcceptanceProfile::seeded(8, &geometric);
        assert_eq!(unchanged.curve(0, true), fresh.curve(0, true));
        assert_eq!(unchanged.curve(0, false), fresh.curve(0, false));
    }

    #[test]
    fn pooled_optimistic_envelope_may_exceed_raw_shallow_ucb_for_conditionals() {
        let mut population = Vec::with_capacity(7);
        let mut prev = 0.30f32;
        population.push(prev);
        for _ in 1..7 {
            prev *= 0.90;
            population.push(prev);
        }
        let mut profile = AcceptanceProfile::seeded(8, &population);
        let survival_depth0 = [0.30f32];
        for _ in 0..256 {
            profile.observe(0, 1, 0, true, Some(&survival_depth0));
        }
        let raw_shallow_ucb = profile.steps[0].upper(0);
        let optimistic = profile.curve(0, true);
        let mean = profile.curve(0, false);
        assert!(
            (raw_shallow_ucb - 0.49351137801024747).abs() < 1e-6,
            "raw shallow UCB {raw_shallow_ucb}"
        );
        assert!(
            (optimistic[0] - 0.769276259916437).abs() < 1e-6,
            "pooled optimistic conditional {}",
            optimistic[0]
        );
        assert!(
            optimistic[0] > raw_shallow_ucb + 0.27,
            "documented pooled-envelope inflation contract changed: raw {raw_shallow_ucb} pooled {}",
            optimistic[0]
        );
        for depth in 0..optimistic.len() {
            assert!(optimistic[depth] + 1e-12 >= mean[depth], "depth {depth}");
        }
        let mut previous = 1.0f64;
        let conditionals: Vec<f64> = optimistic
            .iter()
            .map(|&survival| {
                let conditional = survival / previous;
                previous = survival;
                conditional
            })
            .collect();
        assert!(conditionals.windows(2).all(|w| w[0] + 1e-9 >= w[1]));
    }

    #[test]
    fn observed_prefixes_cover_offered_depths_only() {
        let depths = |offered, accepted, rejected, survival: Option<&[f32]>|
            observed_prefixes(offered, accepted, rejected, survival).collect::<Vec<_>>();
        assert_eq!(depths(3, 1, true, None), [(0, 1.0), (1, 0.0), (2, 0.0)]);
        assert_eq!(depths(3, 1, false, None), [(0, 1.0)]);
        assert_eq!(depths(0, 0, true, None), []);
        assert_eq!(depths(2, 0, true, Some(&[0.5, 0.25])), [(0, 0.5), (1, 0.25)]);
    }

    #[test]
    fn probability_feedback_replaces_the_binary_sample_and_respects_censoring() {
        let mut profile = AcceptanceProfile::default();
        let survival = [0.8, 0.4, 0.2, 0.1, 0.05, 0.025, 0.01, -1., -1., -1., -1., -1., -1., -1., -1.];
        profile.observe(0, 7, 0, true, Some(&survival));
        let mut prev = 1.0f64;
        let mut expected_prefix = 1.0f64;
        for depth in 0..7 {
            let s = f64::from(survival[depth]);
            let cond = s / prev;
            let expected_step = (2.0 * 0.5 + prev * cond) / (2.0 + prev);
            expected_prefix *= expected_step;
            assert!((profile.prefix_probability(depth).unwrap() - expected_prefix).abs() < 1e-12,
                "depth {depth}");
            prev = s;
        }
        // Censoring after depth 0 updates step 0 while preserving conditional ratios at deeper depths.
        let before = profile.curve(0, false);
        profile.observe(0, 7, 1, false, Some(&survival));
        let after = profile.curve(0, false);
        assert!(after[0] > before[0]);
        for depth in 1..7 {
            let ratio_before = before[depth] / before[depth - 1];
            let ratio_after = after[depth] / after[depth - 1];
            assert!((ratio_after - ratio_before).abs() < 1e-12, "depth {depth}");
        }
    }
}

#[cfg(test)]
#[test]
fn arbitrary_width_catalog_preserves_declared_values() {
    validate_widths(&[1, 8, 13, 16, 32]).unwrap();
    assert!(validate_widths(&[1, 0]).is_err());
    assert_eq!(graph_catalog(&[1, 2], &[1, 8, 13, 16, 32], None, 1), vec![(1, vec![1, 8, 13, 16, 32])]);
    assert_eq!(graph_catalog(&[1, 2], &[1, 8, 32], Some(32), 1), vec![(1, vec![32])]);
    assert_eq!(graph_catalog(&[1, 2], &[1, 8, 32], None, 1).len(), 1);
}

#[cfg(test)]
#[test]
fn acceptance_profiles_follow_core_capacity() {
    for capacity in [1, 8, 13, 16, 32, 257] {
        let mut profile = AcceptanceProfile::new(capacity);
        assert_eq!(profile.curve(0, false).len(), capacity - 1);
        profile.observe(0, capacity - 1, capacity - 1, false, None);
        assert_eq!(profile.rounds(), u64::from(capacity > 1));
        assert!(profile.prefix_probability(capacity - 1).is_none());
    }
}
