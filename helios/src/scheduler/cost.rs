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
}

const PREFILL_FILL_STRATA: usize = 2;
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

    pub fn has_deep_context(&self) -> bool {
        self.has_deep_context
    }

    pub fn context_slope_per_token(self) -> Option<f64> {
        (self.has_deep_context && self.theta[2] > 0.0 && self.theta[2].is_finite())
            .then_some(self.theta[2] / self.capacity.max(1) as f64)
    }

    pub fn with_borrowed_context_slope(mut self, theta2: f64) -> Self {
        if !self.has_deep_context && theta2 > 0.0 && theta2.is_finite() {
            self.theta[2] = theta2;
            self.constant_nanos = None;
        }
        self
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
        let intercept = (self.theta[0] + self.theta[1]).max(self.upward_extrapolation_floor(1.0));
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
        let cap = self.capacity.max(1);
        let u = work.clamp(1, cap) as f64 / cap as f64;
        let h = u * (start_position as f64 / PREFILL_CTX_SCALE);
        // Bounded constant-throughput upward guard when only a narrow positive-fill regime has
        // been observed (`pos_u_max - pos_u_min < 0.15`), preventing partial fills from discounting
        // full-chunk cost while avoiding uncapped post-TTL lockout on large capacities.
        let base = (self.theta[0] + self.theta[1] * u).max(self.upward_extrapolation_floor(u));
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
}

impl PrefillCostModel {
    fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            zero_fill: PrefillBucket::default(),
            strata: [PrefillBucket::default(); PREFILL_STRATA],
            predictor: None,
        }
    }

    #[cfg(test)]
    fn reset_with_full(&mut self, nanos: u64) {
        self.zero_fill = PrefillBucket::default();
        self.strata = [PrefillBucket::default(); PREFILL_STRATA];
        if nanos == 0 {
            self.predictor = None;
            return;
        }
        self.strata[3].observe(PrefillSample { nanos, u: 1.0, h: 0.0 });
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
            let fill_bin = usize::from(u > 0.5);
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
        predictor.predict(self.capacity, 0)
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
            pos_u_max == 0.0 || pos_u_max >= 1.0 - 1e-9 || (pos_u_max - pos_u_min) >= 0.15;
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
    /// Single-sample observation marked stale after a warm sibling contradicted it,
    /// keeping its measured cost for ranking until funded refresh re-measures it.
    StaleSingleSample,
    /// Confirmed by repeated fresh observations, a completed recheck, or test setup.
    Confirmed,
}

struct Estimate {
    nanos: u64,
    replays: ReplayTimes,
    prefill: Option<PrefillCostModel>,
    observed_at_ns: u64,
    last_attempt_ns: u64,
    state: ObservationState,
}

#[derive(Default)]
struct ReplayTimes {
    ring: Ring9<u64>,
}

impl ReplayTimes {
    fn observe(&mut self, sample: u64, fresh: bool) -> u64 {
        if !fresh {
            self.ring.reset();
        }
        self.ring.push(sample);
        let (ordered, len) = self.ring.sorted_by(u64::cmp);
        let middle = len / 2;
        if len % 2 == 0 {
            ((u128::from(ordered[middle - 1]) + u128::from(ordered[middle]) + 1) / 2) as u64
        } else {
            ordered[middle]
        }
    }
}

impl Estimate {
    fn fresh(&self, now_ns: u64, ttl_ns: u64) -> bool {
        self.nanos != 0
            && self.state != ObservationState::StaleSingleSample
            && now_ns.saturating_sub(self.observed_at_ns) < ttl_ns
    }
}

fn kind_index(kind: GraphKind) -> usize {
    match kind {
        GraphKind::Init => 0,
        GraphKind::Restore => 1,
        GraphKind::Snapshot => 2,
        GraphKind::Prefill => 3,
        GraphKind::TerminalPrefill => 4,
        GraphKind::ScoredPrefill => 5,
        GraphKind::Decode => 6,
        GraphKind::Speculative => 7,
        GraphKind::Mixed => 8,
        GraphKind::Resume => 9,
        GraphKind::Vision => 10,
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
    now_ns: u64,
    ttl_ns: u64,
    warmup_steps_remaining: usize,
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
        let estimate = &mut self.entries[self.index[&key]].1;
        estimate.nanos = nanos;
        estimate.replays.observe(nanos, false);
        if let Some(model) = estimate.prefill.as_mut() {
            model.reset_with_full(nanos);
        }
        estimate.observed_at_ns = self.now_ns;
        estimate.state = ObservationState::Confirmed;
        self.refresh_packed_durations();
        if key.kind.is_prefill() || key.kind == GraphKind::Mixed {
            self.refresh_prefill_context_slopes();
        }
    }

    pub fn prepared(graphs: &[GraphDescriptor], token_capacity: usize) -> Result<Self> {
        let mut entries = Vec::with_capacity(graphs.len());
        let mut index = std::collections::HashMap::with_capacity(graphs.len());
        for graph in graphs {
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
                    prefill: if key.kind.is_prefill() {
                        Some(PrefillCostModel::new(key.tokens))
                    } else if key.kind == GraphKind::Mixed && key.prefill > 0 {
                        Some(PrefillCostModel::new(key.prefill))
                    } else {
                        None
                    },
                    observed_at_ns: 0,
                    last_attempt_ns: 0,
                    state: ObservationState::Unmeasured,
                },
            ));
        }
        let index = entries.iter().enumerate().map(|(index, (key, _))| (*key, index)).collect();
        let mut batches: [Vec<usize>; 11] = Default::default();
        for (key, _) in &entries {
            batches[kind_index(key.kind)].push(key.batch);
        }
        for list in &mut batches {
            list.sort_unstable();
            list.dedup();
        }
        let warmup_steps_remaining = std::env::var("FLARE_COST_WARMUP_STEPS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(0);
        let mut costs = Self { entries, index, batches,
            packed_round_durations: (0..=super::REQUEST_LANES)
                .map(|_| vec![None; token_capacity + 1])
                .collect(),
            ttl_ns: super::PolicyConfig::default().estimate_ttl_ns,
            warmup_steps_remaining, ..Default::default() };
        costs.refresh_packed_durations();
        Ok(costs)
    }

    pub fn batches(&self, kind: GraphKind) -> &[usize] {
        &self.batches[kind_index(kind)]
    }

    pub fn advance_to(&mut self, now_ns: u64, ttl_ns: u64) {
        self.now_ns = now_ns;
        self.ttl_ns = ttl_ns;
    }

    pub fn duration(&self, kind: GraphKind, batch: usize, tokens: usize) -> Option<u64> {
        self.shape_duration(kind, batch, tokens, 0)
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

    /// Positive duration estimate for an unmeasured pure-prefill capacity derived
    /// strictly from already-measured GPU durations: first a measured sibling
    /// (`Prefill` <-> `TerminalPrefill`) at the same capacity, else linear
    /// interpolation between the nearest measured smaller peer (or the fastest
    /// measured decode step as a forward-pass floor) and the nearest measured
    /// strictly larger peer. Returns `None` when no larger measured peer or
    /// positive floor exists.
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
        let mut lo: Option<(usize, bool, u64)> = None;
        let mut hi: Option<(usize, bool, u64)> = None;
        let mut decode_floor: Option<u64> = None;
        for (key, estimate) in &self.entries {
            if estimate.nanos == 0 {
                continue;
            }
            if matches!(key.kind, GraphKind::Decode | GraphKind::Speculative) {
                decode_floor = Some(decode_floor.map_or(estimate.nanos, |f| f.min(estimate.nanos)));
                continue;
            }
            if key.batch != 1 || key.tokens == capacity {
                continue;
            }
            if key.kind != kind && Some(key.kind) != sibling {
                continue;
            }
            let same_kind = key.kind == kind;
            let upper = key.tokens > capacity;
            let closer = |a: usize, b: usize| if upper { a < b } else { a > b };
            let target = if upper { &mut hi } else { &mut lo };
            if (*target).is_some_and(|(c, cur_same, _)| {
                closer(c, key.tokens) || (key.tokens == c && cur_same && !same_kind)
            }) {
                continue;
            }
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
            let full_ns = pred.predict(key.tokens, start_position);
            if full_ns == 0 {
                continue;
            }
            if (*target).is_none_or(|(c, cur_same, cur_ns)| {
                closer(key.tokens, c)
                    || (key.tokens == c
                        && ((same_kind && !cur_same) || (same_kind == cur_same && full_ns < cur_ns)))
            }) {
                *target = Some((key.tokens, same_kind, full_ns));
            }
        }
        let (c_hi, _, t_hi) = hi?;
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
        Some((interp.min(u128::from(u64::MAX)) as u64).max(1))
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

    pub fn packed_round_shapes(&self) -> impl Iterator<Item = PackedRoundShape> + '_ {
        self.entries.iter().filter(|(key, _)| key.kind == GraphKind::Speculative && key.packed != 0)
            .map(|(key, estimate)| PackedRoundShape {
                batch: key.batch, drafts: key.drafts, width: key.tokens, tokens: key.packed,
                nanos: estimate.nanos,
            })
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

    pub fn stale_keys(&self) -> impl Iterator<Item = Key> + '_ {
        self.entries.iter().filter(|(_, estimate)| estimate.nanos != 0
            && !estimate.fresh(self.now_ns, self.ttl_ns)).map(|(key, _)| *key)
    }

    pub fn refresh_order(&self, key: Key) -> u64 {
        self.entry(key).map_or(0, |estimate| estimate.observed_at_ns.max(estimate.last_attempt_ns))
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
        self.duration_key(Key::from_step(step))
    }

    pub fn observe(&mut self, step: &ScheduledStep, timing: ExecutionTiming) {
        if self.warmup_steps_remaining > 0
            && matches!(step.kind, GraphKind::Speculative | GraphKind::Decode)
        {
            self.warmup_steps_remaining -= 1;
            return;
        }
        let Some(raw_sample) = timing.gpu_ns.into_iter().flatten().max().filter(|n| *n > 0) else {
            return;
        };
        let sample = raw_sample.saturating_sub(timing.readiness.map_or(0, |intervals| intervals.wait_ns()));
        if sample == 0 {
            return;
        }
        let key = Key {
            drafts: step.draft_tokens,
            kind: step.kind,
            batch: step.batch_capacity,
            tokens: step.token_capacity,
            prefill: step.prefill_capacity(),
            packed: step.packed_token_capacity,
        };
        if let Some(&index) = self.index.get(&key) {
            let estimate = &mut self.entries[index].1;
            let fresh = estimate.fresh(self.now_ns, self.ttl_ns);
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
                let (keep_window, next_state) = if estimate.state == ObservationState::StaleSingleSample {
                    (false, ObservationState::Confirmed)
                } else if !fresh {
                    (false, ObservationState::SingleSample)
                } else if estimate.state == ObservationState::SingleSample
                    && u128::from(sample) * 4 < u128::from(estimate.nanos) * 3
                {
                    // Discard an unconfirmed cold-start first replay when the follow-up replay
                    // is substantially faster so the spike does not bias the two-sample median.
                    (false, ObservationState::Confirmed)
                } else {
                    (true, ObservationState::Confirmed)
                };
                estimate.nanos = estimate.replays.observe(sample, keep_window);
                estimate.state = next_state;
            } else {
                estimate.nanos = estimate.replays.observe(sample, fresh);
                estimate.state = ObservationState::Confirmed;
            }
            estimate.observed_at_ns = self.now_ns;
            let warm_nanos = estimate.nanos;
            if estimate.state == ObservationState::Confirmed && key.kind == GraphKind::Speculative {
                self.mark_cold_siblings_stale(key, warm_nanos);
            }
            self.refresh_packed_durations();
            if key.kind.is_prefill() || key.kind == GraphKind::Mixed {
                self.refresh_prefill_context_slopes();
            }
        }
    }

    /// Marks unconfirmed single-sample speculative siblings in the same batch stale when a
    /// confirmed warm sibling is substantially faster, and also invalidates confirmed strictly
    /// narrower siblings that are >10% slower than a confirmed wider sibling in the same batch
    /// (e.g., after switching from a heavier routing domain), allowing funded refresh to
    /// re-measure them without waiting for the full freshness TTL.
    fn mark_cold_siblings_stale(&mut self, warm_key: Key, warm_nanos: u64) {
        let now_ns = self.now_ns;
        let ttl_ns = self.ttl_ns;
        for (other_key, other) in &mut self.entries {
            if *other_key == warm_key
                || other_key.kind != GraphKind::Speculative
                || other_key.batch != warm_key.batch
                || !other.fresh(now_ns, ttl_ns)
            {
                continue;
            }
            let strictly_narrower = other_key.tokens <= warm_key.tokens
                && other_key.packed <= warm_key.packed
                && (other_key.tokens < warm_key.tokens || other_key.packed < warm_key.packed);
            let anomalous = match other.state {
                ObservationState::SingleSample => {
                    if other_key.tokens <= warm_key.tokens && other_key.packed <= warm_key.packed {
                        other.nanos > warm_nanos
                    } else {
                        u128::from(other.nanos) * 4 > u128::from(warm_nanos) * 5
                    }
                }
                ObservationState::Confirmed if strictly_narrower => {
                    u128::from(other.nanos) * 10 > u128::from(warm_nanos) * 11
                }
                _ => false,
            };
            if anomalous {
                other.state = ObservationState::StaleSingleSample;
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
        let make = |name: &str, drafts, width, packed| GraphDescriptor {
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
            .map(|&batch| GraphDescriptor {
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

        let make_prefill = |name: &str, cap: usize| GraphDescriptor {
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

        let make_prefill = |name: &str, cap: usize| GraphDescriptor {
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
        GraphDescriptor {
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

    fn speculative_graph(width: usize) -> GraphDescriptor {
        GraphDescriptor {
            name: format!("b1w{width}"),
            kind: GraphKind::Speculative,
            sampling_mode: SamplingMode::General,
            confidence_width: width - 1,
            draft_tokens: width - 1,
            handle: width,
            batch_capacity: 1,
            token_capacity: width,
            packed_token_capacity: width,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        }
    }

    fn speculative_step(width: usize) -> ScheduledStep {
        ScheduledStep {
            draft_tokens: width - 1,
            kind: GraphKind::Speculative,
            batch_capacity: 1,
            token_capacity: width,
            packed_token_capacity: width,
            mixed: None,
            lanes: vec![],
            requires_feedback: false,
        }
    }

    fn gpu_timing(ns: u64) -> crate::execution::ExecutionTiming {
        let mut gpu_ns = [None; 16];
        gpu_ns[0] = Some(ns);
        crate::execution::ExecutionTiming { gpu_ns, ..Default::default() }
    }

    #[test]
    fn warmup_steps_skip_cold_decode_outliers_before_recording() {
        let mut costs = ActionCosts::prepared(&[speculative_graph(4)], 8).unwrap();
        costs.warmup_steps_remaining = 2;
        let step = speculative_step(4);
        costs.observe(&step, gpu_timing(65_000_000));
        assert_eq!(costs.get(&step), Some(0));
        costs.observe(&step, gpu_timing(65_000_000));
        assert_eq!(costs.get(&step), Some(0));
        costs.observe(&step, gpu_timing(17_000_000));
        assert_eq!(costs.get(&step), Some(17_000_000));
    }

    #[test]
    fn cold_start_spike_on_wider_packed_widths_triggers_early_stale_refresh() {
        const MS: u64 = 1_000_000;
        let graphs: Vec<_> = [1, 2, 4, 8].into_iter().map(speculative_graph).collect();
        let mut costs = ActionCosts::prepared(&graphs, 8).unwrap();
        let ttl = super::super::PolicyConfig::default().estimate_ttl_ns;
        let key = |w| super::Key::from_step(&speculative_step(w));

        costs.advance_to(85 * MS, ttl);
        costs.observe(&speculative_step(8), gpu_timing(85 * MS));
        costs.advance_to(140 * MS, ttl);
        costs.observe(&speculative_step(4), gpu_timing(55 * MS));
        costs.advance_to(175 * MS, ttl);
        costs.observe(&speculative_step(2), gpu_timing(35 * MS));
        costs.advance_to(206 * MS, ttl);
        costs.observe(&speculative_step(1), gpu_timing(31 * MS));

        costs.advance_to(239 * MS, ttl);
        costs.observe(&speculative_step(2), gpu_timing(33 * MS));
        assert_eq!(costs.get(&speculative_step(2)), Some(34 * MS));
        assert_eq!(costs.get(&speculative_step(1)), Some(31 * MS));
        assert_eq!(costs.get(&speculative_step(4)), Some(55 * MS));
        assert_eq!(costs.get(&speculative_step(8)), Some(85 * MS));
        assert!(costs.is_fresh(key(1)));
        assert!(costs.is_fresh(key(2)));
        assert!(!costs.is_fresh(key(4)));
        assert!(!costs.is_fresh(key(8)));
        let stale: Vec<_> = costs.stale_keys().collect();
        assert!(stale.contains(&key(4)) && stale.contains(&key(8)));

        costs.advance_to(276 * MS, ttl);
        costs.observe(&speculative_step(8), gpu_timing(37 * MS));
        costs.advance_to(310 * MS, ttl);
        costs.observe(&speculative_step(4), gpu_timing(34 * MS));
        assert_eq!(costs.get(&speculative_step(8)), Some(37 * MS));
        assert_eq!(costs.get(&speculative_step(4)), Some(34 * MS));
        assert!(costs.is_fresh(key(8)));
        assert!(costs.is_fresh(key(4)));
        assert_eq!(costs.packed_round_duration(1, 8), Some(37 * MS));
        assert_eq!(costs.packed_round_duration(1, 4), Some(34 * MS));

        let mut single = ActionCosts::prepared(&[speculative_graph(8)], 8).unwrap();
        single.advance_to(85 * MS, ttl);
        single.observe(&speculative_step(8), gpu_timing(85 * MS));
        single.advance_to(122 * MS, ttl);
        single.observe(&speculative_step(8), gpu_timing(37 * MS));
        assert_eq!(single.get(&speculative_step(8)), Some(37 * MS));
    }

    #[test]
    fn warm_siblings_and_confirmed_slow_widths_stay_stable_without_rechecking() {
        const MS: u64 = 1_000_000;
        let graphs: Vec<_> = [1, 2, 4, 8].into_iter().map(speculative_graph).collect();
        let ttl = super::super::PolicyConfig::default().estimate_ttl_ns;
        let key = |w| super::Key::from_step(&speculative_step(w));

        let mut warm = ActionCosts::prepared(&graphs, 8).unwrap();
        warm.advance_to(37 * MS, ttl);
        warm.observe(&speculative_step(8), gpu_timing(37 * MS));
        warm.advance_to(71 * MS, ttl);
        warm.observe(&speculative_step(4), gpu_timing(34 * MS));
        warm.advance_to(104 * MS, ttl);
        warm.observe(&speculative_step(2), gpu_timing(33 * MS));
        warm.advance_to(135 * MS, ttl);
        warm.observe(&speculative_step(1), gpu_timing(31 * MS));
        warm.advance_to(168 * MS, ttl);
        warm.observe(&speculative_step(2), gpu_timing(33 * MS));
        assert!(warm.is_fresh(key(8)));
        assert!(warm.is_fresh(key(4)));
        assert_eq!(warm.get(&speculative_step(8)), Some(37 * MS));
        assert_eq!(warm.get(&speculative_step(4)), Some(34 * MS));

        let mut slow = ActionCosts::prepared(&graphs, 8).unwrap();
        slow.advance_to(85 * MS, ttl);
        slow.observe(&speculative_step(8), gpu_timing(85 * MS));
        slow.advance_to(120 * MS, ttl);
        slow.observe(&speculative_step(2), gpu_timing(35 * MS));
        slow.advance_to(153 * MS, ttl);
        slow.observe(&speculative_step(2), gpu_timing(33 * MS));
        assert!(!slow.is_fresh(key(8)));
        assert_eq!(slow.get(&speculative_step(8)), Some(85 * MS));

        slow.advance_to(238 * MS, ttl);
        slow.observe(&speculative_step(8), gpu_timing(85 * MS));
        assert!(slow.is_fresh(key(8)));
        assert_eq!(slow.get(&speculative_step(8)), Some(85 * MS));
        for i in 1..=20u64 {
            slow.advance_to((238 + i * 33) * MS, ttl);
            slow.observe(&speculative_step(2), gpu_timing(33 * MS));
            assert!(slow.is_fresh(key(8)));
            assert_eq!(slow.get(&speculative_step(8)), Some(85 * MS));
        }
    }

    #[test]
    fn confirmed_narrower_sibling_marked_stale_when_wider_sibling_is_substantially_faster() {
        const MS: u64 = 1_000_000;
        let graphs: Vec<_> = [1, 2, 4, 8].into_iter().map(speculative_graph).collect();
        let ttl = super::super::PolicyConfig::default().estimate_ttl_ns;
        let key = |w| super::Key::from_step(&speculative_step(w));

        let mut costs = ActionCosts::prepared(&graphs, 8).unwrap();
        costs.advance_to(30 * MS, ttl);
        costs.observe(&speculative_step(2), gpu_timing(30 * MS));
        costs.advance_to(60 * MS, ttl);
        costs.observe(&speculative_step(2), gpu_timing(30 * MS));
        assert!(costs.is_fresh(key(2)));
        assert_eq!(costs.get(&speculative_step(2)), Some(30 * MS));

        costs.advance_to(85 * MS, ttl);
        costs.observe(&speculative_step(4), gpu_timing(25 * MS));
        costs.advance_to(110 * MS, ttl);
        costs.observe(&speculative_step(4), gpu_timing(25 * MS));
        assert!(!costs.is_fresh(key(2)));
        assert_eq!(costs.get(&speculative_step(2)), Some(30 * MS));

        costs.advance_to(131 * MS, ttl);
        costs.observe(&speculative_step(2), gpu_timing(21 * MS));
        assert!(costs.is_fresh(key(2)));
        assert_eq!(costs.get(&speculative_step(2)), Some(21 * MS));
    }

    #[test]
    fn mixed_cost_model_tracks_zero_fill_partial_fill_deep_context_and_peer_slope() {
        use crate::scheduler::{MixedStep, RequestHandle, ScheduledLane};

        let make_mixed = |name: &str, batch: usize, width: usize, prefill: usize| GraphDescriptor {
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

        // Post-TTL zero_fill plus a single narrow positive tail (u=0.0625) must still apply
        // the bounded 4x upward floor over positive-fill strata (64 ms vs 31 ms raw NNLS).
        costs.advance_to(1_000_000_000 + 3 * ttl + 3, ttl);
        costs.observe(&mixed_step(4, 1, 2048, None), make_test_timing(15_000_000));
        costs.observe(&mixed_step(4, 1, 2048, Some((128, 0))), make_test_timing(16_000_000));
        let guarded_with_zero = costs.mixed_duration(4, 1, 2048, 2048, 0).unwrap();
        assert_eq!(guarded_with_zero, 64_000_000);

        // Post-TTL single narrow positive tail (no zero_fill) applies bounded 4x upward floor.
        costs.advance_to(1_000_000_000 + 4 * ttl + 4, ttl);
        costs.observe(&mixed_step(4, 1, 2048, Some((128, 0))), make_test_timing(20_000_000));
        let guarded = costs.mixed_duration(4, 1, 2048, 2048, 0).unwrap();
        assert_eq!(guarded, 80_000_000);
    }
}
