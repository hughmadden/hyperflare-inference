/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Request-local speculative acceptance metadata.

use crate::Result;

/// Default policy for optimistic full-width drafting at low active decode concurrency.
pub const DEFAULT_LOW_C_FULL_DRAFT: bool = true;
/// Maximum concurrent active decode streams per replica that hold full speculative width.
pub const DEFAULT_LOW_C_MAX_ACTIVE: usize = 2;
/// Minimum observed speculative rounds per request before low-concurrency full-draft
/// (`C <= 2`) may step down from full `W=8` to `W=4` (`3` drafts) on low-tau Prose.
pub const LOW_C_WARMUP_ROUNDS: u64 = 8;
/// Prefix depth checked after warmup (`depth = 2` = 3rd draft token, which remains
/// observed even at `W=4` so mid-stream Prose->Code transitions auto-recover to `W=8`).
pub const LOW_C_STEP_DOWN_DEPTH: usize = 2;
/// Cumulative prefix probability threshold at `LOW_C_STEP_DOWN_DEPTH` below which
/// low-concurrency full-draft relaxes its floor from full `W=8` to `W=4` (`3` drafts).
pub const LOW_C_STEP_DOWN_PREFIX_PROB: f64 = 0.22;
/// Relaxed draft width floor (`3` drafts + `1` target token) for post-warmup low-tau streams.
pub const LOW_C_STEP_DOWN_WIDTH: usize = 4;
/// Floor on cross-request seeded per-step conditional probability so a low-acceptance
/// workload (e.g. a Prose burst) never poisons a newly admitted request below neutral.
pub(super) const SEEDED_NEUTRAL_CONDITIONAL_FLOOR: f64 = 0.5;
/// Lightweight initial evidence weight for cross-request population seeds so the
/// request's own first 1-2 observed rounds rapidly override any prior workload shift.
pub(super) const SEEDED_PRIOR_WEIGHT: f64 = 0.5;

/// Whether low-concurrency full-width drafting should hold full speculative width
/// for `active_decode` concurrent decoding requests on this replica.
pub fn use_low_c_full_draft(
    enabled: bool,
    max_active: usize,
    active_decode: usize,
    fixed_width: Option<usize>,
) -> bool {
    enabled && fixed_width.is_none() && active_decode >= 1 && active_decode <= max_active
}

/// Target speculative width floor for a request while low-concurrency full-draft is active.
///
/// Wave 4 F-06a: holds full `max_width` (e.g. `W=8`) unconditionally during warmup
/// (`profile.rounds() < 8`) and whenever `profile.prefix_probability(2) >= 0.22`
/// (preserving 100% of Code C=1 at `W=8`). After warmup, when `prefix_probability(2) < 0.22`
/// (low-tau Prose), relaxes the floor to `W=4` (`3` drafts) so the scheduler can step down
/// and avoid +7.8% `M=8` verification overhead while keeping depth 2 observed for automatic
/// mid-stream recovery back to `W=8`.
pub fn low_c_target_width(profile: &AcceptanceProfile, max_width: usize) -> usize {
    if max_width <= LOW_C_STEP_DOWN_WIDTH || profile.rounds() < LOW_C_WARMUP_ROUNDS {
        return max_width;
    }
    match profile.prefix_probability(LOW_C_STEP_DOWN_DEPTH) {
        Some(p) if p < LOW_C_STEP_DOWN_PREFIX_PROB => LOW_C_STEP_DOWN_WIDTH,
        _ => max_width,
    }
}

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

/// A bounded observation mean whose information ages as the request advances.
#[derive(Clone, Copy, Debug)]
pub(super) struct PrefixEstimate {
    mean: f64,
    weight: f64,
    observed_at: u32,
}
impl PrefixEstimate {
    pub fn new(mean: f64, generated: u32) -> Self {
        Self::with_weight(mean, 2.0, generated)
    }

    pub fn with_weight(mean: f64, weight: f64, generated: u32) -> Self {
        debug_assert!(mean.is_finite() && (0.0..=1.0).contains(&mean));
        debug_assert!(weight.is_finite() && weight > 0.0);
        Self { mean, weight, observed_at: generated }
    }

    pub fn weight_at(&self, generated: u32) -> f64 {
        self.weight * (-f64::from(generated.saturating_sub(self.observed_at)) / 128.0).exp2()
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
        self.weight = (self.weight_at(generated) + sample_weight).min(128.0);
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
    #[cfg(test)]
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

    /// Seeds a newly admitted request from the population curve without allowing a prior
    /// low-acceptance workload (such as a Prose sweep) to poison its conditional steps below
    /// the neutral geometric baseline, and uses a lightweight prior weight (`SEEDED_PRIOR_WEIGHT`)
    /// so the request's own early rounds adapt immediately.
    pub(super) fn seeded_for_request(token_capacity: usize, population: &[f32]) -> Self {
        debug_assert_eq!(population.len(), token_capacity - 1);
        let mut profile = Self::new(token_capacity);
        let mut prev = 1.0f64;
        for (estimate, &mean) in profile.steps.iter_mut().zip(population) {
            let target = f64::from(mean).clamp(0.0, prev);
            let raw_conditional = if prev > 1e-6 { (target / prev).clamp(0.0, 1.0) } else { 0.0 };
            let conditional = raw_conditional.max(SEEDED_NEUTRAL_CONDITIONAL_FLOOR);
            *estimate = PrefixEstimate::with_weight(conditional, SEEDED_PRIOR_WEIGHT, 0);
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
        let mut survival = 1.0f64;
        self.steps.iter().map(|step| {
            let conditional = if optimistic { step.upper(generated) } else { step.mean() };
            survival *= conditional.clamp(0.0, 1.0);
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

#[cfg(test)]
mod low_c_and_poisoning_tests {
    use super::*;
    use crate::execution::{
        ExecutionTiming, GraphDescriptor, PrefixAllocation, SamplingMode, TokenVector,
    };
    use crate::scheduler::{
        CompletionRecord, Fence, GraphKind, PolicyConfig, RequestHandle, RequestScheduler,
        RequestSpec, SchedulerCapabilities, SchedulerLimits,
    };

    const MS: u64 = 1_000_000;

    fn gpu_time(ns: u64) -> ExecutionTiming {
        let mut gpu_ns = [None; 16];
        gpu_ns[0] = Some(ns);
        ExecutionTiming { gpu_ns, wall_ns: ns, ..Default::default() }
    }

    fn build_scheduler(max_active: usize, gpu_confidence: bool) -> RequestScheduler {
        let slots = max_active.next_power_of_two();
        let mut s = RequestScheduler::new(
            [9; 32],
            SchedulerLimits {
                max_active,
                request_slots: slots,
                max_sequence_tokens: 8192,
                prefill_chunk_size: 512,
                pages: (max_active * 16).max(256) as u32,
                snapshots: (max_active * 4).max(32) as u32,
            },
            SchedulerCapabilities {
                completion_token_capacity: 8,
                vocabulary: 1024,
                page_tokens: 64,
                vision: crate::model::VisionCapabilities::disabled(),
                draft_pages_per_request: 0,
                completion_inputs: vec![],
                speculative_allocations: vec![],
                state_rows_per_request: None,
                core_parameters: vec![],
            },
        )
        .unwrap();
        s.configure_policy(PolicyConfig::default().with_low_c_full_draft(true))
            .unwrap();
        let widths: Vec<usize> = (1..=8).collect();
        s.enable_speculation(&widths).unwrap();

        let mut graphs = Vec::new();
        let mut handle = 1usize;
        let mut batches = vec![1usize];
        let mut b = 2usize;
        while b <= slots {
            batches.push(b);
            b *= 2;
        }
        for &batch in &batches {
            for kind in [
                GraphKind::Init,
                GraphKind::Restore,
                GraphKind::Snapshot,
                GraphKind::Resume,
                GraphKind::Decode,
            ] {
                graphs.push(GraphDescriptor {
                    variant: String::new(),
                    name: format!("{kind:?}-b{batch}"),
                    kind,
                    sampling_mode: SamplingMode::General,
                    confidence_width: 0,
                    draft_tokens: 0,
                    handle,
                    batch_capacity: batch,
                    token_capacity: 1,
                    packed_token_capacity: 0,
                    prefill_capacity: 0,
                    estimated_duration_ns: if kind == GraphKind::Decode { 7 * MS } else { MS / 10 },
                    input_bindings: vec![],
                    tuned_bindings: vec![],
                });
                handle += 1;
            }
        }
        for cap in [64usize, 128, 256, 512] {
            graphs.push(GraphDescriptor {
                variant: String::new(),
                name: format!("prefill-{cap}"),
                kind: GraphKind::Prefill,
                sampling_mode: SamplingMode::General,
                confidence_width: 0,
                draft_tokens: 0,
                handle,
                batch_capacity: 1,
                token_capacity: cap,
                packed_token_capacity: 0,
                prefill_capacity: 0,
                estimated_duration_ns: MS,
                input_bindings: vec![],
                tuned_bindings: vec![],
            });
            handle += 1;
        }

        // Realistic SM89 2x/8x 4090 D Qwen4 HX6/HX8 speculative round timings:
        // B=1: 6.8 ms (W=1) .. 9.6 ms (W=8); higher batches scale with active rows so
        // at C=16..64 adaptive verification cleanly prefers W=1..2 on low acceptance.
        let mut allocs = Vec::new();
        for &batch in &batches {
            for &width in &widths {
                let ns = match batch {
                    1 => 6_800_000 + (width as u64 - 1) * 400_000,
                    2 => 7_400_000 + (width as u64 - 1) * 550_000,
                    4 => 8_500_000 + (width as u64 - 1) * 900_000,
                    8 => 10_000_000 + (width as u64 - 1) * 1_600_000,
                    16 => 12_000_000 + (width as u64 - 1) * 3_200_000,
                    32 => 16_000_000 + (width as u64 - 1) * 6_000_000,
                    _ => 22_000_000 + (width as u64 - 1) * 11_000_000,
                };
                let drafts = width - 1;
                let packed = batch * width;
                let conf_w = if gpu_confidence && drafts > 0 { drafts } else { 0 };
                graphs.push(GraphDescriptor {
                    variant: String::new(),
                    name: format!("spec-b{batch}-w{width}"),
                    kind: GraphKind::Speculative,
                    sampling_mode: SamplingMode::General,
                    confidence_width: conf_w,
                    draft_tokens: drafts,
                    handle,
                    batch_capacity: batch,
                    token_capacity: width,
                    packed_token_capacity: packed,
                    prefill_capacity: 0,
                    estimated_duration_ns: ns,
                    input_bindings: vec![],
                    tuned_bindings: vec![],
                });
                handle += 1;
                if drafts > 0 {
                    allocs.push((
                        batch,
                        drafts,
                        width,
                        packed,
                        if gpu_confidence {
                            PrefixAllocation::Gpu
                        } else {
                            PrefixAllocation::Host
                        },
                    ));
                }
            }
        }
        s.measured_graph_durations(&graphs).unwrap();
        s.capabilities.speculative_allocations = allocs;
        s
    }

    fn admit_ready(s: &mut RequestScheduler, id: u32, max_new_tokens: u32) -> RequestHandle {
        let h = s
            .admit(RequestSpec {
                prompt: vec![id; 64],
                message_boundaries: vec![],
                conditioning: vec![],
                max_new_tokens,
                grammar_constrained: false,
                prompt_logprobs: false,
                growable_output: false,
                preserve_message_anchor: false,
            })
            .unwrap();
        let req = s.request_mut(h).unwrap();
        req.phase = crate::scheduler::RequestPhase::Decode;
        req.consumed_tokens = 64;
        req.scheduled_consumed = 64;
        req.generated_tokens = 1;
        h
    }

    fn run_spec_round(
        s: &mut RequestScheduler,
        p_step: f64,
        gpu_confidence: bool,
    ) -> (usize, usize) {
        let plan = s.plan().unwrap();
        assert_eq!(plan.kind, GraphKind::Speculative);
        let fence = Fence(s.submitted.0 + 1);
        s.commit(&plan, fence).unwrap();
        let dur = plan.estimated_duration_ns();
        s.advance_to(s.now_ns + dur).unwrap();

        let slots = s.limits.request_capacity();
        let mut records = vec![CompletionRecord::default(); slots];
        let mut survival = vec![vec![-1.0f32; 7]; slots];
        let mut confidence = vec![vec![0.0f32; 7]; plan.batch_capacity];

        let mut total_width = 0usize;
        let lane_count = plan.lanes.len();
        for (row, lane) in plan.lanes.iter().enumerate() {
            let req = s.request(lane.request).unwrap();
            let offered = lane.tokens.saturating_sub(1);
            total_width += lane.tokens;

            let mut expected_acc = 0.0f64;
            let mut surv = 1.0f64;
            for d in 0..offered {
                surv *= p_step;
                expected_acc += surv;
                survival[lane.request.slot as usize][d] = surv as f32;
                confidence[row][d] = p_step as f32;
            }
            let remaining_budget = (req.max_new_tokens - req.generated_tokens) as usize;
            let accepted = (expected_acc.round() as usize)
                .min(offered)
                .min(remaining_budget.saturating_sub(1));
            let rejected = accepted < offered && (accepted + 1) <= remaining_budget;
            let emitted = (accepted + usize::from(rejected || accepted == offered))
                .min(remaining_budget)
                .max(1);
            let new_generated = req.generated_tokens as i64 + emitted as i64;
            let finished = new_generated >= req.max_new_tokens as i64;

            let mut tokens = vec![-1i64; 8];
            for item in tokens.iter_mut().take(emitted) {
                *item = 42;
            }
            records[lane.request.slot as usize] = CompletionRecord {
                generation: lane.request.generation as i64,
                submission_sequence: fence.0 as i64,
                consumed_tokens: req.consumed_tokens as i64 + emitted as i64,
                generated_tokens: new_generated,
                token_id: tokens[0],
                status: if finished { 2 } else { 1 },
                error_code: 0,
                vector: Some(TokenVector {
                    verification_width: lane.tokens as i64,
                    offered_drafts: offered as i64,
                    accepted_drafts: accepted as i64,
                    emitted_count: emitted as i64,
                    draft_cache_consumed: -1,
                    tokens,
                    ..Default::default()
                }),
                ..Default::default()
            };
        }

        let output = if gpu_confidence && plan.draft_tokens > 0 {
            s.complete_packed_round_with_survival(
                fence,
                &records,
                gpu_time(dur),
                &confidence,
                Some(&survival),
            )
            .unwrap()
        } else {
            s.complete_with_survival(fence, &records, gpu_time(dur), Some(&survival))
                .unwrap()
        };
        for tok in output {
            let _ = s.published_output(tok.request, fence);
        }
        (plan.token_capacity, total_width / lane_count.max(1))
    }

    #[test]
    fn seeded_for_request_blocks_prose_poisoning_and_adapts_quickly() {
        let prose_pop = [0.42f32, 0.15, 0.05, 0.015, 0.004, 0.001, 0.0003];
        let mut profile = AcceptanceProfile::seeded_for_request(8, &prose_pop);
        for depth in 0..7 {
            let neutral = 0.5f64.powi(depth as i32 + 1);
            assert!(
                (profile.prefix_probability(depth).unwrap() - neutral).abs() < 1e-12,
                "depth {depth}: poisoned below neutral"
            );
        }
        let mut legacy_poisoned = AcceptanceProfile::seeded(8, &prose_pop);
        let code_survival: [f32; 7] = std::array::from_fn(|d| 0.85f32.powi(d as i32 + 1));
        for r in 1..=2u32 {
            profile.observe(r * 6, 7, 5, true, Some(&code_survival));
            legacy_poisoned.observe(r * 6, 7, 5, true, Some(&code_survival));
        }
        assert!(
            profile.expected_tokens(8) > 3.7
                && profile.expected_tokens(8) > legacy_poisoned.expected_tokens(8) + 0.9,
            "expected fast convergence to Code acceptance (>3.7 and >+0.9 vs poisoned {}), got {}",
            legacy_poisoned.expected_tokens(8),
            profile.expected_tokens(8)
        );
        for r in 3..=4u32 {
            profile.observe(r * 6, 7, 5, true, Some(&code_survival));
        }
        assert!(
            profile.expected_tokens(8) > 4.2,
            "expected >4.2 after 4 Code rounds, got {}",
            profile.expected_tokens(8)
        );

        let high_pop: [f32; 7] = std::array::from_fn(|d| 0.90f32.powi(d as i32 + 1));
        let warm = AcceptanceProfile::seeded_for_request(8, &high_pop);
        for depth in 0..7 {
            assert!(
                (warm.prefix_probability(depth).unwrap() - f64::from(high_pop[depth])).abs() < 1e-6,
                "depth {depth}: high warm prior should be preserved"
            );
        }
    }

    #[test]
    fn prose_sweep_followed_by_code_c1_starts_full_w8_and_achieves_high_w_eff() {
        for gpu_confidence in [false, true] {
            let mut s = build_scheduler(16, gpu_confidence);
            let prose_handles: Vec<_> = (0..16).map(|i| admit_ready(&mut s, i + 1, 256)).collect();
            for _ in 0..24 {
                run_spec_round(&mut s, 0.42, gpu_confidence);
            }
            for h in prose_handles {
                s.cancel(h).unwrap();
            }

            let code = admit_ready(&mut s, 100, 256);
            let mut widths = Vec::new();
            while s.request(code).is_ok_and(|r| r.phase == crate::scheduler::RequestPhase::Decode) {
                let (w_cap, w_lane) = run_spec_round(&mut s, 0.85, gpu_confidence);
                widths.push((w_cap, w_lane));
                if widths.len() > 100 {
                    break;
                }
            }
            assert!(!widths.is_empty());
            assert_eq!(
                widths[0].0, 8,
                "gpu_confidence={gpu_confidence}: Code C=1 round 1 must start at full W=8, got {}",
                widths[0].0
            );
            let mean_w_eff =
                widths.iter().map(|&(_, wl)| wl as f64).sum::<f64>() / widths.len() as f64;
            assert!(
                mean_w_eff >= 7.0,
                "gpu_confidence={gpu_confidence}: Code C=1 W_eff must be >= 7.0, got {mean_w_eff:.2}"
            );
            let _ = s.cancel(code);

            let c2_a = admit_ready(&mut s, 201, 256);
            let c2_b = admit_ready(&mut s, 202, 256);
            let plan = s.plan().unwrap();
            assert_eq!(plan.kind, GraphKind::Speculative);
            assert_eq!(
                (plan.batch_capacity, plan.token_capacity, plan.lanes.len()),
                (2, 8, 2),
                "gpu_confidence={gpu_confidence}: per-replica C=2 warmup must hold full W=8"
            );
            assert!(plan.lanes.iter().all(|l| l.tokens == 8));
            s.cancel(c2_a).unwrap();
            s.cancel(c2_b).unwrap();
        }
    }

    #[test]
    fn low_c_holds_w8_during_warmup_then_steps_down_to_w4_on_low_tau_prose_and_recovers() {
        // Wave 4 F-06a:
        // 1. Unit check on `low_c_target_width`: rounds < 8 always holds full W=8 even when
        //    prefix_probability(2) < 0.22; at rounds >= 8, p(2) < 0.22 relaxes floor to W=4
        //    (3 drafts), while p(2) >= 0.22 preserves full W=8.
        let mut prof = AcceptanceProfile::new(8);
        let low_surv: [f32; 7] = std::array::from_fn(|d| 0.42f32.powi(d as i32 + 1));
        for r in 0..LOW_C_WARMUP_ROUNDS {
            assert_eq!(
                low_c_target_width(&prof, 8),
                8,
                "warmup round {r} must unconditionally hold W=8"
            );
            prof.observe((r as u32 + 1) * 2, 7, 1, true, Some(&low_surv));
        }
        assert_eq!(prof.rounds(), LOW_C_WARMUP_ROUNDS);
        assert!(prof.prefix_probability(LOW_C_STEP_DOWN_DEPTH).unwrap() < LOW_C_STEP_DOWN_PREFIX_PROB);
        assert_eq!(
            low_c_target_width(&prof, 8),
            LOW_C_STEP_DOWN_WIDTH,
            "post-warmup low-tau Prose (p(2) < 0.22) must allow step-down to W=4 (3 drafts)"
        );

        // 2. End-to-end scheduler check on both host-estimate and GPU-confidence modes:
        //    - Rounds 0..8 (warmup) of low-tau Prose (p_step = 0.42 -> p(2) = 0.074 < 0.22)
        //      MUST hold W=8 unconditionally.
        //    - Post-warmup (round >= 8), when W=8 carries latency tax over W=4 (9.6ms vs 8.0ms),
        //      scheduler steps down to W=4 (3 drafts) rather than staying stuck on W=8.
        //    - Mid-stream switch from Prose -> Code (p_step = 0.85 -> p(2) = 0.614 >= 0.22)
        //      keeps depth 2 observed during W=4 rounds and automatically recovers to W=8!
        for gpu_confidence in [false, true] {
            let mut s = build_scheduler(4, gpu_confidence);
            let h = admit_ready(&mut s, 77, 1024);

            for r in 0..LOW_C_WARMUP_ROUNDS {
                let (w_cap, w_lane) = run_spec_round(&mut s, 0.42, gpu_confidence);
                assert_eq!(
                    (w_cap, w_lane),
                    (8, 8),
                    "gpu_confidence={gpu_confidence}: warmup round {r} must hold full W=8"
                );
            }

            // Round >= 8: low-tau Prose steps down to W=4 (3 drafts), avoiding M=8 tax.
            let (stepdown_cap, stepdown_lane) = run_spec_round(&mut s, 0.42, gpu_confidence);
            assert_eq!(
                (stepdown_cap, stepdown_lane),
                (4, 4),
                "gpu_confidence={gpu_confidence}: post-warmup low-tau Prose must step down to W=4 (3 drafts), got ({stepdown_cap}, {stepdown_lane})"
            );

            // Mid-stream transition to Code while running at W=4 (3 drafts observes depths 0..2):
            // once p(2) crosses >= 0.22, scheduler must automatically recover back to W=8.
            let mut recovered_w8 = false;
            for _ in 0..20 {
                let (w_cap, _) = run_spec_round(&mut s, 0.85, gpu_confidence);
                if w_cap == 8 {
                    recovered_w8 = true;
                    break;
                }
            }
            assert!(
                recovered_w8,
                "gpu_confidence={gpu_confidence}: Prose->Code mid-stream shift must recover from W=4 back to W=8"
            );
            s.cancel(h).unwrap();

            // Pure Code C=1 (p_step = 0.85) stays 100% on W=8 across both warmup and post-warmup.
            let code = admit_ready(&mut s, 88, 1024);
            for r in 0..16 {
                let (w_cap, w_lane) = run_spec_round(&mut s, 0.85, gpu_confidence);
                assert_eq!(
                    (w_cap, w_lane),
                    (8, 8),
                    "gpu_confidence={gpu_confidence}: Code C=1 round {r} must hold 100% W=8"
                );
            }
            s.cancel(code).unwrap();
        }
    }

    #[test]
    fn high_concurrency_c16_to_c64_adapts_cleanly_without_low_c_override() {
        for concurrency in [16usize, 64usize] {
            let mut s = build_scheduler(concurrency, false);
            let handles: Vec<_> = (0..concurrency)
                .map(|i| admit_ready(&mut s, i as u32 + 1, 256))
                .collect();

            assert!(!s.low_c_full_draft_active());

            for _ in 0..8 {
                run_spec_round(&mut s, 0.25, false);
            }
            let low_plan = s.plan().unwrap();
            assert_eq!(low_plan.kind, GraphKind::Speculative);
            assert!(
                low_plan.token_capacity <= 2,
                "C={concurrency}: low-acceptance high-C should adapt down to W<=2, got W={}",
                low_plan.token_capacity
            );

            for &h in &handles {
                let surv: [f32; 7] = std::array::from_fn(|d| 0.92f32.powi(d as i32 + 1));
                for _ in 0..16 {
                    s.request_mut(h)
                        .unwrap()
                        .acceptance
                        .observe(64, 7, 6, true, Some(&surv));
                }
            }
            let high_plan = s.plan().unwrap();
            assert_eq!(high_plan.kind, GraphKind::Speculative);
            assert!(
                high_plan.token_capacity > low_plan.token_capacity,
                "C={concurrency}: high-acceptance high-C must scale width above low-acceptance ({} vs {})",
                high_plan.token_capacity,
                low_plan.token_capacity
            );
        }
    }
}
