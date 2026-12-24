/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Pure mathematical and statistical reducers for server-side observatory evaluation:
//! - Teacher-forced logprob divergence (`KL`, reverse `KL`, `JSD`, truncated entropy,
//!   exact rank / top-1 / top-5 accuracy & flip rates, worst-KL positions).
//! - Online per-layer activation statistics, cross-arm drift/cosine, and bounded
//!   covariance / sketched Gram matrices (`P H^T H P^T`).
//! - Deterministic `SplitMix64` Box-Muller orthogonal random directions and knockout
//!   causal-ratio / z-score summaries.
//!
//! This module contains only pure domain logic on plain values and has no HTTP or
//! runtime dependencies.

use std::collections::{BTreeMap, BTreeSet};

use serde::Serialize;

use crate::execution::PromptLogprobs;

// ---------------------------------------------------------------------------
// 1. Teacher-forced evaluation math
// ---------------------------------------------------------------------------

/// Default maximum `top_k` retained per position for teacher-forced evaluation.
pub(super) const MAX_TEACHER_FORCED_TOP_K: usize = crate::execution::MAX_TOP_LOGPROBS;
/// Maximum `worst_k` positions returned by `POST /admin/observatory/teacher_forced_eval`.
pub(super) const MAX_TEACHER_FORCED_WORST_K: usize = 100;

/// Extract up to `top_k` `(token_id, logprob)` pairs from a `PromptLogprobs` entry,
/// falling back to the scored target `(token, logprob)` if `value.top` is empty.
pub(super) fn effective_top(val: &PromptLogprobs, top_k: usize) -> Vec<(u32, f32)> {
    let k = top_k.clamp(1, MAX_TEACHER_FORCED_TOP_K);
    if val.value.top.is_empty() {
        vec![(val.value.token, val.value.logprob)]
    } else {
        val.value.top.iter().take(k).copied().collect()
    }
}

/// Build normalized `(p_prob, q_prob, log_p, log_q)` arrays over `union(p_top, q_top)`
/// with dynamic tail floor `min(min(p_top), min(q_top)) - 1.0`.
///
/// Using a dynamic floor strictly below every observed logprob guarantees Gibbs
/// non-negativity (`KL >= 0`) and finite log-sum-exp normalization on the shared support.
fn union_normalized_distributions(
    p_top: &[(u32, f32)],
    q_top: &[(u32, f32)],
) -> Option<Vec<(f64, f64, f64, f64)>> {
    if p_top.is_empty() || q_top.is_empty() {
        return None;
    }
    let mut p_map = BTreeMap::new();
    let mut q_map = BTreeMap::new();
    let mut min_obs = f64::INFINITY;
    for &(tok, lp) in p_top {
        let v = f64::from(lp);
        if !v.is_finite() {
            return None;
        }
        if v < min_obs {
            min_obs = v;
        }
        p_map.insert(tok, v);
    }
    for &(tok, lp) in q_top {
        let v = f64::from(lp);
        if !v.is_finite() {
            return None;
        }
        if v < min_obs {
            min_obs = v;
        }
        q_map.insert(tok, v);
    }
    let floor = min_obs - 1.0;

    let mut union_keys = BTreeSet::new();
    union_keys.extend(p_map.keys().copied());
    union_keys.extend(q_map.keys().copied());

    let mut p_raw = Vec::with_capacity(union_keys.len());
    let mut q_raw = Vec::with_capacity(union_keys.len());
    let mut pm = f64::NEG_INFINITY;
    let mut qm = f64::NEG_INFINITY;
    for tok in union_keys {
        let pv = p_map.get(&tok).copied().unwrap_or(floor);
        let qv = q_map.get(&tok).copied().unwrap_or(floor);
        if pv > pm {
            pm = pv;
        }
        if qv > qm {
            qm = qv;
        }
        p_raw.push(pv);
        q_raw.push(qv);
    }

    let pz = p_raw.iter().map(|&v| (v - pm).exp()).sum::<f64>().ln() + pm;
    let qz = q_raw.iter().map(|&v| (v - qm).exp()).sum::<f64>().ln() + qm;

    let mut out = Vec::with_capacity(p_raw.len());
    for (pv, qv) in p_raw.into_iter().zip(q_raw) {
        let log_p = pv - pz;
        let log_q = qv - qz;
        out.push((log_p.exp(), log_q.exp(), log_p, log_q));
    }
    Some(out)
}

/// Exact Gibbs-nonnegative `KL(P || Q)` over `union(p_top, q_top)` with dynamic floor
/// `min(min(p_top), min(q_top)) - 1.0`.
pub(super) fn kl_div_top_k(p_top: &[(u32, f32)], q_top: &[(u32, f32)]) -> f64 {
    let Some(dist) = union_normalized_distributions(p_top, q_top) else {
        return f64::NAN;
    };
    let kl: f64 = dist
        .iter()
        .map(|&(p, _, log_p, log_q)| p * (log_p - log_q))
        .sum();
    if kl.is_finite() { kl.max(0.0) } else { kl }
}

/// Exact symmetric Jensen-Shannon divergence `JSD(P, Q)` (in nats) over the same
/// union-support dynamic-floor distributions as [`kl_div_top_k`].
pub(super) fn jsd_top_k(p_top: &[(u32, f32)], q_top: &[(u32, f32)]) -> f64 {
    let Some(dist) = union_normalized_distributions(p_top, q_top) else {
        return f64::NAN;
    };
    let jsd: f64 = dist
        .iter()
        .map(|&(p, q, log_p, log_q)| {
            if log_p == log_q {
                return 0.0;
            }
            let m = 0.5 * (p + q);
            if m <= 0.0 {
                0.0
            } else {
                let log_m = m.ln();
                let term_p = if p > 0.0 { p * (log_p - log_m) } else { 0.0 };
                let term_q = if q > 0.0 { q * (log_q - log_m) } else { 0.0 };
                0.5 * (term_p + term_q)
            }
        })
        .sum();
    if jsd.is_finite() { jsd.max(0.0) } else { jsd }
}

/// Truncated Shannon entropy `H(p_t)` (in nats) over observed top-k probabilities plus
/// a clamped tail probability bucket `tail = max(0, 1 - sum_i p_i)`.
pub(super) fn truncated_entropy(top: &[(u32, f32)]) -> f64 {
    if top.is_empty() {
        return 0.0;
    }
    let mut probs: Vec<f64> = Vec::with_capacity(top.len());
    let mut sum = 0.0_f64;
    for &(_, lp) in top {
        let p = f64::from(lp).exp().clamp(0.0, 1.0);
        sum += p;
        probs.push(p);
    }
    let tail = if sum > 1.0 {
        for p in &mut probs {
            *p /= sum;
        }
        0.0
    } else {
        (1.0 - sum).clamp(0.0, 1.0)
    };
    let mut h = 0.0_f64;
    for p in probs {
        if p > 0.0 {
            h -= p * p.ln();
        }
    }
    if tail > 0.0 {
        h -= tail * tail.ln();
    }
    h.max(0.0)
}

/// Resolve and validate sorted unique scored prompt positions (`>= 1`) from `start_pos`
/// and optional half-open `[start, end)` `score_ranges`.
pub(super) fn resolve_score_positions(
    seq_len: usize,
    start_pos: usize,
    score_ranges: Option<&[[usize; 2]]>,
) -> Result<Vec<usize>, String> {
    if seq_len < 2 {
        return Err("teacher_forced_eval requires at least 2 tokens".to_owned());
    }
    match score_ranges {
        None => {
            let eff_start = start_pos.max(1);
            if eff_start >= seq_len {
                return Err(format!(
                    "start_pos {start_pos} must be less than token_ids length {seq_len}"
                ));
            }
            Ok((eff_start..seq_len).collect())
        }
        Some(ranges) => {
            if ranges.is_empty() {
                return Err("score_ranges must be non-empty when provided".to_owned());
            }
            let mut positions = BTreeSet::new();
            for (idx, &[start, end]) in ranges.iter().enumerate() {
                if start >= end || end > seq_len {
                    return Err(format!(
                        "score_ranges[{idx}] = [{start}, {end}] is invalid for token_ids length {seq_len}"
                    ));
                }
                for pos in start.max(1)..end {
                    positions.insert(pos);
                }
            }
            if positions.is_empty() {
                return Err(
                    "score_ranges selects zero scorable positions (position 0 has no predecessor)"
                        .to_owned(),
                );
            }
            Ok(positions.into_iter().collect())
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub(super) struct TeacherForcedTokenRecord {
    pub pos: usize,
    pub token_id: u32,
    pub logprob: f64,
    pub nll: f64,
    pub rank: u32,
    pub top1_token: u32,
    pub entropy: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cand_logprob: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cand_rank: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cand_top1_token: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cand_entropy: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kl_fwd: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kl_rev: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub jsd: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub delta_nll: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top1_flipped: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top5_flipped: Option<bool>,
}

#[derive(Clone, Debug, Serialize)]
pub(super) struct TeacherForcedWorstPos {
    pub pos: usize,
    pub token_id: u32,
    pub kl_fwd: f64,
    pub kl_rev: f64,
    pub jsd: f64,
    pub delta_nll: f64,
    pub base_rank: u32,
    pub cand_rank: u32,
    pub base_top1: u32,
    pub cand_top1: u32,
}

#[derive(Clone, Debug, Serialize)]
pub(super) struct TeacherForcedCompareSummary {
    pub cand_mean_nll: f64,
    pub delta_nll: f64,
    pub cand_mean_entropy: f64,
    pub cand_mean_rank: f64,
    pub cand_top1_acc: f64,
    pub cand_top5_acc: f64,
    pub mean_kl_fwd: f64,
    pub mean_kl_rev: f64,
    pub mean_jsd: f64,
    pub max_kl_fwd: f64,
    pub top1_flip_count: usize,
    pub top1_flip_rate: f64,
    pub top5_flip_count: usize,
    pub top5_flip_rate: f64,
    pub worst_positions: Vec<TeacherForcedWorstPos>,
}

#[derive(Clone, Debug, Serialize)]
pub(super) struct TeacherForcedEvalSummary {
    pub scored_tokens: usize,
    pub top_k: usize,
    pub mean_nll: f64,
    pub mean_entropy: f64,
    pub mean_rank: f64,
    pub top1_acc: f64,
    pub top5_acc: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compare: Option<TeacherForcedCompareSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub per_token: Option<Vec<TeacherForcedTokenRecord>>,
}

#[inline]
fn is_top1(val: &PromptLogprobs) -> bool {
    if val.rank > 0 {
        val.rank == 1
    } else {
        val.value.top.first().is_some_and(|&(t, _)| t == val.value.token)
    }
}

#[inline]
fn is_top5(val: &PromptLogprobs) -> bool {
    if val.rank > 0 {
        val.rank <= 5
    } else {
        val.value.top.iter().take(5).any(|&(t, _)| t == val.value.token)
    }
}

#[inline]
fn top1_token(val: &PromptLogprobs) -> u32 {
    val.value.top.first().map_or(val.value.token, |&(t, _)| t)
}

/// Pure teacher-forced summary reducer over scored `PromptLogprobs` maps keyed by prompt position.
pub(super) fn evaluate_teacher_forced(
    positions: &[usize],
    base_by_pos: &BTreeMap<usize, PromptLogprobs>,
    cand_by_pos: Option<&BTreeMap<usize, PromptLogprobs>>,
    top_k: usize,
    include_per_token: bool,
    worst_k: usize,
) -> Result<TeacherForcedEvalSummary, String> {
    let eff_top_k = top_k.clamp(1, MAX_TEACHER_FORCED_TOP_K);
    let eff_worst_k = worst_k.min(MAX_TEACHER_FORCED_WORST_K);

    let mut nll_sum = 0.0_f64;
    let mut ent_sum = 0.0_f64;
    let mut rank_sum = 0.0_f64;
    let mut top1_hits = 0usize;
    let mut top5_hits = 0usize;

    let mut cand_nll_sum = 0.0_f64;
    let mut cand_ent_sum = 0.0_f64;
    let mut cand_rank_sum = 0.0_f64;
    let mut cand_top1_hits = 0usize;
    let mut cand_top5_hits = 0usize;
    let mut kl_fwd_sum = 0.0_f64;
    let mut kl_rev_sum = 0.0_f64;
    let mut jsd_sum = 0.0_f64;
    let mut max_kl_fwd = 0.0_f64;
    let mut top1_flips = 0usize;
    let mut top5_flips = 0usize;

    let mut scored_tokens = 0usize;
    let mut per_token = include_per_token.then(|| Vec::with_capacity(positions.len()));
    let mut worst_candidates: Vec<TeacherForcedWorstPos> =
        if cand_by_pos.is_some() {
            Vec::with_capacity(positions.len())
        } else {
            Vec::new()
        };

    for &pos in positions {
        let Some(base) = base_by_pos.get(&pos) else {
            continue;
        };
        let base_top = effective_top(base, eff_top_k);
        let base_lp = f64::from(base.value.logprob);
        let base_nll = -base_lp;
        let base_ent = truncated_entropy(&base_top);
        let base_t1 = top1_token(base);
        let base_hit1 = is_top1(base);
        let base_hit5 = is_top5(base);

        nll_sum += base_nll;
        ent_sum += base_ent;
        rank_sum += f64::from(base.rank);
        top1_hits += usize::from(base_hit1);
        top5_hits += usize::from(base_hit5);
        scored_tokens += 1;

        if let Some(cand_map) = cand_by_pos {
            let cand = cand_map.get(&pos).ok_or_else(|| {
                format!("compare_arm missing scored logprob at position {pos}")
            })?;
            let cand_top = effective_top(cand, eff_top_k);
            let cand_lp = f64::from(cand.value.logprob);
            let cand_nll = -cand_lp;
            let cand_ent = truncated_entropy(&cand_top);
            let cand_t1 = top1_token(cand);
            let cand_hit1 = is_top1(cand);
            let cand_hit5 = is_top5(cand);

            let kl_fwd = kl_div_top_k(&base_top, &cand_top);
            let kl_rev = kl_div_top_k(&cand_top, &base_top);
            let jsd = jsd_top_k(&base_top, &cand_top);
            if !kl_fwd.is_finite() || !kl_rev.is_finite() || !jsd.is_finite() {
                return Err(format!("non-finite divergence at position {pos}"));
            }
            let delta_nll = cand_nll - base_nll;
            let t1_flip = base_t1 != cand_t1;
            let t5_flip = base_hit5 != cand_hit5;

            cand_nll_sum += cand_nll;
            cand_ent_sum += cand_ent;
            cand_rank_sum += f64::from(cand.rank);
            cand_top1_hits += usize::from(cand_hit1);
            cand_top5_hits += usize::from(cand_hit5);
            kl_fwd_sum += kl_fwd;
            kl_rev_sum += kl_rev;
            jsd_sum += jsd;
            if kl_fwd > max_kl_fwd {
                max_kl_fwd = kl_fwd;
            }
            top1_flips += usize::from(t1_flip);
            top5_flips += usize::from(t5_flip);

            worst_candidates.push(TeacherForcedWorstPos {
                pos,
                token_id: base.value.token,
                kl_fwd,
                kl_rev,
                jsd,
                delta_nll,
                base_rank: base.rank,
                cand_rank: cand.rank,
                base_top1: base_t1,
                cand_top1: cand_t1,
            });

            if let Some(list) = per_token.as_mut() {
                list.push(TeacherForcedTokenRecord {
                    pos,
                    token_id: base.value.token,
                    logprob: base_lp,
                    nll: base_nll,
                    rank: base.rank,
                    top1_token: base_t1,
                    entropy: base_ent,
                    cand_logprob: Some(cand_lp),
                    cand_rank: Some(cand.rank),
                    cand_top1_token: Some(cand_t1),
                    cand_entropy: Some(cand_ent),
                    kl_fwd: Some(kl_fwd),
                    kl_rev: Some(kl_rev),
                    jsd: Some(jsd),
                    delta_nll: Some(delta_nll),
                    top1_flipped: Some(t1_flip),
                    top5_flipped: Some(t5_flip),
                });
            }
        } else if let Some(list) = per_token.as_mut() {
            list.push(TeacherForcedTokenRecord {
                pos,
                token_id: base.value.token,
                logprob: base_lp,
                nll: base_nll,
                rank: base.rank,
                top1_token: base_t1,
                entropy: base_ent,
                cand_logprob: None,
                cand_rank: None,
                cand_top1_token: None,
                cand_entropy: None,
                kl_fwd: None,
                kl_rev: None,
                jsd: None,
                delta_nll: None,
                top1_flipped: None,
                top5_flipped: None,
            });
        }
    }

    if scored_tokens == 0 {
        return Err("teacher_forced_eval scored zero prompt tokens".to_owned());
    }
    let denom = scored_tokens as f64;
    let mean_nll = nll_sum / denom;

    let compare = if cand_by_pos.is_some() {
        worst_candidates.sort_by(|a, b| {
            b.kl_fwd
                .total_cmp(&a.kl_fwd)
                .then_with(|| a.pos.cmp(&b.pos))
        });
        worst_candidates.truncate(eff_worst_k);
        let cand_mean_nll = cand_nll_sum / denom;
        Some(TeacherForcedCompareSummary {
            cand_mean_nll,
            delta_nll: cand_mean_nll - mean_nll,
            cand_mean_entropy: cand_ent_sum / denom,
            cand_mean_rank: cand_rank_sum / denom,
            cand_top1_acc: (cand_top1_hits as f64) / denom,
            cand_top5_acc: (cand_top5_hits as f64) / denom,
            mean_kl_fwd: kl_fwd_sum / denom,
            mean_kl_rev: kl_rev_sum / denom,
            mean_jsd: jsd_sum / denom,
            max_kl_fwd,
            top1_flip_count: top1_flips,
            top1_flip_rate: (top1_flips as f64) / denom,
            top5_flip_count: top5_flips,
            top5_flip_rate: (top5_flips as f64) / denom,
            worst_positions: worst_candidates,
        })
    } else {
        None
    };

    Ok(TeacherForcedEvalSummary {
        scored_tokens,
        top_k: eff_top_k,
        mean_nll,
        mean_entropy: ent_sum / denom,
        mean_rank: rank_sum / denom,
        top1_acc: (top1_hits as f64) / denom,
        top5_acc: (top5_hits as f64) / denom,
        compare,
        per_token,
    })
}

// ---------------------------------------------------------------------------
// 2. Online per-layer activation statistics & bounded covariance / Gram
// ---------------------------------------------------------------------------

/// Maximum row count `K` accepted for `covariance_proj` (`[K, D]`).
pub(super) const MAX_COVARIANCE_PROJ_K: usize = 128;
/// Maximum `hidden_dim` for returning an unprojected full `[D, D]` Gram matrix.
pub(super) const MAX_FULL_GRAM_DIM: usize = 256;

#[derive(Clone, Debug, Serialize)]
pub(super) struct LayerCompareMetrics {
    pub cand_l2_norm_mean: f64,
    pub cand_rms_mean: f64,
    pub cand_mean_norm: f64,
    pub rel_l2_drift: f64,
    pub cosine_similarity: f64,
    pub rms_ratio: f64,
    pub max_token_rel_l2: f64,
}

#[derive(Clone, Debug, Serialize)]
pub(super) struct LayerCovarianceSummary {
    pub diag_variance: Vec<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub projected_mean: Option<Vec<f64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gram: Option<Vec<Vec<f64>>>,
    pub gram_dim: Option<usize>,
    pub token_count: usize,
}

#[derive(Clone, Debug, Serialize)]
pub(super) struct LayerStatSummary {
    pub layer: usize,
    pub l2_norm_mean: f64,
    pub rms_mean: f64,
    pub mean_norm: f64,
    pub token_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compare: Option<LayerCompareMetrics>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub covariance: Option<LayerCovarianceSummary>,
}

/// Online per-layer reducer accumulating exact FP64 norms, means, cross-arm drift/cosine,
/// diagonal variance, and bounded Gram matrices without retaining full `[T, L, D]` tensors.
pub(super) struct LayerStatsAccumulator {
    layer: usize,
    hidden_dim: usize,
    token_count: usize,
    l2_norm_sum: f64,
    rms_sum: f64,
    mean_sum: Vec<f64>,
    // Cross-arm compare accumulators (allocated only when comparing two arms).
    compare_enabled: bool,
    cand_l2_norm_sum: f64,
    cand_rms_sum: f64,
    cand_mean_sum: Vec<f64>,
    diff_sq_sum: f64,
    base_sq_sum: f64,
    cosine_sum: f64,
    max_token_rel_l2: f64,
    // Covariance / Gram accumulators (allocated only for requested covariance layers).
    cov_enabled: bool,
    sq_sum: Vec<f64>,
    gram_dim: Option<usize>,
    gram_flat: Vec<f64>,
    proj_mean_sum: Vec<f64>,
}

impl LayerStatsAccumulator {
    pub(super) fn new(
        layer: usize,
        hidden_dim: usize,
        compare_enabled: bool,
        cov_enabled: bool,
        proj_k: Option<usize>,
    ) -> Self {
        let gram_dim = if cov_enabled {
            match proj_k {
                Some(k) => Some(k),
                None if hidden_dim <= MAX_FULL_GRAM_DIM => Some(hidden_dim),
                None => None,
            }
        } else {
            None
        };
        let gram_flat = match gram_dim {
            Some(k) => vec![0.0_f64; k * k],
            None => Vec::new(),
        };
        let proj_mean_sum = match (cov_enabled, proj_k) {
            (true, Some(k)) => vec![0.0_f64; k],
            _ => Vec::new(),
        };
        Self {
            layer,
            hidden_dim,
            token_count: 0,
            l2_norm_sum: 0.0,
            rms_sum: 0.0,
            mean_sum: vec![0.0_f64; hidden_dim],
            compare_enabled,
            cand_l2_norm_sum: 0.0,
            cand_rms_sum: 0.0,
            cand_mean_sum: if compare_enabled {
                vec![0.0_f64; hidden_dim]
            } else {
                Vec::new()
            },
            diff_sq_sum: 0.0,
            base_sq_sum: 0.0,
            cosine_sum: 0.0,
            max_token_rel_l2: 0.0,
            cov_enabled,
            sq_sum: if cov_enabled {
                vec![0.0_f64; hidden_dim]
            } else {
                Vec::new()
            },
            gram_dim,
            gram_flat,
            proj_mean_sum,
        }
    }

    /// Observe one token's `[hidden_dim]` hidden state (and optional candidate arm vector).
    /// `cov_proj` is flattened row-major `[K, hidden_dim]` when a projection basis is active.
    pub(super) fn push_token(
        &mut self,
        base: &[f32],
        cand: Option<&[f32]>,
        cov_proj: Option<&[f32]>,
    ) {
        debug_assert_eq!(base.len(), self.hidden_dim);
        let d = self.hidden_dim as f64;
        let mut base_sq = 0.0_f64;
        for (idx, &v) in base.iter().enumerate() {
            let vf = f64::from(v);
            base_sq += vf * vf;
            self.mean_sum[idx] += vf;
            if self.cov_enabled {
                self.sq_sum[idx] += vf * vf;
            }
        }
        let base_norm = base_sq.sqrt();
        self.l2_norm_sum += base_norm;
        self.rms_sum += (base_sq / d).sqrt();
        self.token_count += 1;

        if self.compare_enabled
            && let Some(c) = cand
        {
            debug_assert_eq!(c.len(), self.hidden_dim);
            let mut cand_sq = 0.0_f64;
            let mut diff_sq = 0.0_f64;
            let mut dot = 0.0_f64;
            for (idx, (&bv, &cv)) in base.iter().zip(c.iter()).enumerate() {
                let bf = f64::from(bv);
                let cf = f64::from(cv);
                let diff = cf - bf;
                cand_sq += cf * cf;
                diff_sq += diff * diff;
                dot += bf * cf;
                self.cand_mean_sum[idx] += cf;
            }
            let cand_norm = cand_sq.sqrt();
            self.cand_l2_norm_sum += cand_norm;
            self.cand_rms_sum += (cand_sq / d).sqrt();
            self.diff_sq_sum += diff_sq;
            self.base_sq_sum += base_sq;

            let cos = if base_norm > 1e-12 && cand_norm > 1e-12 {
                (dot / (base_norm * cand_norm)).clamp(-1.0, 1.0)
            } else if base_norm <= 1e-12 && cand_norm <= 1e-12 {
                1.0
            } else {
                0.0
            };
            self.cosine_sum += cos;

            let tok_rel = diff_sq.sqrt() / (base_norm + 1e-8);
            if tok_rel > self.max_token_rel_l2 {
                self.max_token_rel_l2 = tok_rel;
            }
        }

        if let Some(k) = self.gram_dim {
            if let Some(proj) = cov_proj {
                let mut z = vec![0.0_f64; k];
                for (row_idx, zi) in z.iter_mut().enumerate() {
                    let row = &proj[row_idx * self.hidden_dim..(row_idx + 1) * self.hidden_dim];
                    let mut acc = 0.0_f64;
                    for (&p, &h) in row.iter().zip(base.iter()) {
                        acc += f64::from(p) * f64::from(h);
                    }
                    *zi = acc;
                    self.proj_mean_sum[row_idx] += acc;
                }
                for i in 0..k {
                    let zi = z[i];
                    let base_off = i * k;
                    for j in i..k {
                        self.gram_flat[base_off + j] += zi * z[j];
                    }
                }
            } else {
                for i in 0..k {
                    let hi = f64::from(base[i]);
                    let base_off = i * k;
                    for j in i..k {
                        self.gram_flat[base_off + j] += hi * f64::from(base[j]);
                    }
                }
            }
        }
    }

    pub(super) fn finish(mut self) -> LayerStatSummary {
        let count = self.token_count;
        let denom = count.max(1) as f64;
        let l2_norm_mean = self.l2_norm_sum / denom;
        let rms_mean = self.rms_sum / denom;
        let mean_vec: Vec<f64> = self.mean_sum.iter().map(|&s| s / denom).collect();
        let mean_norm = mean_vec.iter().map(|&v| v * v).sum::<f64>().sqrt();

        let compare = if self.compare_enabled {
            let cand_l2_norm_mean = self.cand_l2_norm_sum / denom;
            let cand_rms_mean = self.cand_rms_sum / denom;
            let cand_mean_norm = self
                .cand_mean_sum
                .iter()
                .map(|&s| {
                    let m = s / denom;
                    m * m
                })
                .sum::<f64>()
                .sqrt();
            let rel_l2_drift = self.diff_sq_sum.sqrt() / (self.base_sq_sum.sqrt() + 1e-8);
            let cosine_similarity = self.cosine_sum / denom;
            let rms_ratio = if rms_mean > 1e-12 {
                cand_rms_mean / rms_mean
            } else if cand_rms_mean <= 1e-12 {
                1.0
            } else {
                cand_rms_mean / (rms_mean + 1e-8)
            };
            Some(LayerCompareMetrics {
                cand_l2_norm_mean,
                cand_rms_mean,
                cand_mean_norm,
                rel_l2_drift,
                cosine_similarity,
                rms_ratio,
                max_token_rel_l2: self.max_token_rel_l2,
            })
        } else {
            None
        };

        let covariance = if self.cov_enabled {
            let diag_variance: Vec<f64> = self
                .sq_sum
                .iter()
                .zip(mean_vec.iter())
                .map(|(&sq, &m)| ((sq / denom) - m * m).max(0.0))
                .collect();
            let projected_mean = if self.proj_mean_sum.is_empty() {
                None
            } else {
                Some(self.proj_mean_sum.iter().map(|&s| s / denom).collect())
            };
            let gram = self.gram_dim.map(|k| {
                // Mirror upper triangle to lower triangle for exact bit-for-bit symmetry.
                for i in 0..k {
                    for j in (i + 1)..k {
                        self.gram_flat[j * k + i] = self.gram_flat[i * k + j];
                    }
                }
                (0..k)
                    .map(|i| self.gram_flat[i * k..(i + 1) * k].to_vec())
                    .collect::<Vec<Vec<f64>>>()
            });
            Some(LayerCovarianceSummary {
                diag_variance,
                projected_mean,
                gram,
                gram_dim: self.gram_dim,
                token_count: count,
            })
        } else {
            None
        };

        LayerStatSummary {
            layer: self.layer,
            l2_norm_mean,
            rms_mean,
            mean_norm,
            token_count: count,
            compare,
            covariance,
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Deterministic knockout direction sampling & summary math
// ---------------------------------------------------------------------------

/// Maximum random orthogonal control directions per `knockout_eval` request.
pub(super) const MAX_KNOCKOUT_RANDOM: usize = 32;

/// Deterministic 64-bit SplitMix64 PRNG (zero external dependencies, exact portability).
#[derive(Clone, Copy, Debug)]
pub(super) struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub(super) fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub(super) fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform sample strictly inside `(0.0, 1.0)` so `ln(u)` is always finite.
    fn next_f64_open01(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Independent standard normal pair `(z0, z1) ~ N(0, 1)^2` via Box-Muller transform.
    fn next_normal_pair(&mut self) -> (f64, f64) {
        let u1 = self.next_f64_open01();
        let u2 = self.next_f64_open01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        (r * theta.cos(), r * theta.sin())
    }
}

/// Normalize `vec` to unit L2 norm in FP64, rejecting non-finite or near-zero inputs.
pub(super) fn normalize_unit_l2(vec: &[f32]) -> Result<Vec<f32>, String> {
    if vec.is_empty() {
        return Err("direction vector must be non-empty".to_owned());
    }
    let mut sq_sum = 0.0_f64;
    for &v in vec {
        if !v.is_finite() {
            return Err("direction vector contains non-finite value".to_owned());
        }
        let vf = f64::from(v);
        sq_sum += vf * vf;
    }
    let norm = sq_sum.sqrt();
    if !norm.is_finite() || norm <= 1e-12 {
        return Err("direction vector must have non-zero L2 norm".to_owned());
    }
    Ok(vec.iter().map(|&v| (f64::from(v) / norm) as f32).collect())
}

/// Sample `n_random` deterministically seeded (`SplitMix64` Box-Muller) unit vectors
/// Gram-Schmidt orthogonalized against unit direction `unit_dir`.
pub(super) fn sample_orthogonal_unit_directions(
    unit_dir: &[f32],
    n_random: usize,
    seed: u64,
) -> Result<Vec<Vec<f32>>, String> {
    let dim = unit_dir.len();
    if dim < 2 {
        return Err(format!(
            "cannot sample orthogonal random directions for hidden_dim {dim} < 2"
        ));
    }
    if !(1..=MAX_KNOCKOUT_RANDOM).contains(&n_random) {
        return Err(format!(
            "n_random {n_random} must be in 1..={MAX_KNOCKOUT_RANDOM}"
        ));
    }
    let u: Vec<f64> = unit_dir.iter().map(|&v| f64::from(v)).collect();
    let u_sq: f64 = u.iter().map(|&v| v * v).sum();
    if !u_sq.is_finite() || u_sq <= 1e-12 {
        return Err("unit_dir must have non-zero norm".to_owned());
    }
    let u_norm = u_sq.sqrt();
    let u_unit: Vec<f64> = u.into_iter().map(|v| v / u_norm).collect();

    let mut rng = SplitMix64::new(seed);
    let mut out = Vec::with_capacity(n_random);
    let mut z = vec![0.0_f64; dim];

    for _ in 0..n_random {
        loop {
            let mut idx = 0usize;
            while idx < dim {
                let (n0, n1) = rng.next_normal_pair();
                z[idx] = n0;
                if idx + 1 < dim {
                    z[idx + 1] = n1;
                }
                idx += 2;
            }
            // Two-pass classical Gram-Schmidt in FP64 eliminates cancellation drift.
            for _ in 0..2 {
                let dot: f64 = z.iter().zip(u_unit.iter()).map(|(&zi, &ui)| zi * ui).sum();
                for (zi, &ui) in z.iter_mut().zip(u_unit.iter()) {
                    *zi -= dot * ui;
                }
            }
            let norm = z.iter().map(|&v| v * v).sum::<f64>().sqrt();
            if norm.is_finite() && norm > 1e-12 {
                let vec_f32: Vec<f32> = z.iter().map(|&v| (v / norm) as f32).collect();
                out.push(vec_f32);
                break;
            }
        }
    }
    Ok(out)
}

#[derive(Clone, Debug, Serialize)]
pub(super) struct KnockoutSummary {
    pub baseline_nll: f64,
    pub target_nll: f64,
    pub target_delta_nll: f64,
    pub random_delta_nlls: Vec<f64>,
    pub random_mean: f64,
    pub random_std: f64,
    pub causal_ratio: f64,
    pub z_score: f64,
}

/// Compute exact knockout causal selectivity metrics from baseline, target, and random NLLs.
pub(super) fn summarize_knockout(
    baseline_nll: f64,
    target_nll: f64,
    random_nlls: &[f64],
) -> KnockoutSummary {
    let target_delta_nll = target_nll - baseline_nll;
    let random_delta_nlls: Vec<f64> = random_nlls.iter().map(|&nll| nll - baseline_nll).collect();
    let count = random_delta_nlls.len().max(1) as f64;
    let random_mean = random_delta_nlls.iter().sum::<f64>() / count;
    let variance = random_delta_nlls
        .iter()
        .map(|&d| {
            let diff = d - random_mean;
            diff * diff
        })
        .sum::<f64>()
        / count;
    let random_std = variance.max(0.0).sqrt();
    let causal_ratio = target_delta_nll / random_mean.max(1e-9);
    let z_score = (target_delta_nll - random_mean) / random_std.max(1e-9);
    KnockoutSummary {
        baseline_nll,
        target_nll,
        target_delta_nll,
        random_delta_nlls,
        random_mean,
        random_std,
        causal_ratio,
        z_score,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::TokenLogprobs;

    fn make_plp(token: u32, logprob: f32, rank: u32, top: Vec<(u32, f32)>) -> PromptLogprobs {
        PromptLogprobs {
            value: TokenLogprobs {
                token,
                logprob,
                top,
            },
            rank,
        }
    }

    #[test]
    fn kl_div_satisfies_gibbs_inequality_zero_identity_and_dynamic_floor() {
        let p = vec![(1, -0.2_f32), (2, -2.0), (3, -4.0)];
        let q = vec![(1, -0.5_f32), (2, -1.2), (4, -3.0)];
        assert_eq!(kl_div_top_k(&p, &p), 0.0);
        assert_eq!(kl_div_top_k(&q, &q), 0.0);

        let kl_pq = kl_div_top_k(&p, &q);
        let kl_qp = kl_div_top_k(&q, &p);
        assert!(kl_pq > 0.0 && kl_pq.is_finite(), "kl_pq={kl_pq}");
        assert!(kl_qp > 0.0 && kl_qp.is_finite(), "kl_qp={kl_qp}");
        assert!((kl_pq - kl_qp).abs() > 1e-6, "KL should be asymmetric");

        // Exact hand-verified dynamic floor = min(-4.0, -3.0) - 1.0 = -5.0.
        let p_raw = [f64::from(-0.2_f32), f64::from(-2.0_f32), f64::from(-4.0_f32), -5.0_f64];
        let q_raw = [f64::from(-0.5_f32), f64::from(-1.2_f32), -5.0_f64, f64::from(-3.0_f32)];
        let pz = p_raw.iter().map(|v| v.exp()).sum::<f64>().ln();
        let qz = q_raw.iter().map(|v| v.exp()).sum::<f64>().ln();
        let expected: f64 = p_raw
            .iter()
            .zip(q_raw.iter())
            .map(|(&pv, &qv)| (pv - pz).exp() * ((pv - pz) - (qv - qz)))
            .sum();
        assert!((kl_pq - expected).abs() < 1e-12);
    }

    #[test]
    fn jsd_is_exact_symmetric_zero_on_identical_and_bounded_by_ln2() {
        let p = vec![(10, -0.1_f32), (11, -3.0)];
        let q = vec![(10, -2.5_f32), (12, -0.2)];
        assert_eq!(jsd_top_k(&p, &p), 0.0);
        let j_pq = jsd_top_k(&p, &q);
        let j_qp = jsd_top_k(&q, &p);
        assert_eq!(j_pq, j_qp, "JSD must be bit-for-bit symmetric");
        assert!(j_pq > 0.0 && j_pq <= std::f64::consts::LN_2 + 1e-12);
    }

    #[test]
    fn truncated_entropy_handles_delta_uniform_and_tail_clamping() {
        let delta = vec![(1, 0.0_f32)];
        assert!(truncated_entropy(&delta).abs() < 1e-12);

        let lp = -(4.0_f64.ln()) as f32;
        let uniform4 = vec![(1, lp), (2, lp), (3, lp), (4, lp)];
        assert!((truncated_entropy(&uniform4) - 4.0_f64.ln()).abs() < 1e-5);

        // Two tokens of prob 0.25 each => tail mass 0.5 => H = -2*(0.25 ln 0.25) - 0.5 ln 0.5.
        let half_lp = (0.25_f64.ln()) as f32;
        let partial = vec![(1, half_lp), (2, half_lp)];
        let expected = -2.0 * 0.25 * 0.25_f64.ln() - 0.5 * 0.5_f64.ln();
        assert!((truncated_entropy(&partial) - expected).abs() < 1e-5);
    }

    #[test]
    fn evaluate_teacher_forced_tracks_ranks_flips_and_worst_k_ordering() {
        let mut base = BTreeMap::new();
        let mut cand = BTreeMap::new();

        // Pos 1: identical distribution -> KL=0, no flips, base rank 1.
        let t1 = vec![(10, -0.2_f32), (11, -2.0)];
        base.insert(1, make_plp(10, -0.2, 1, t1.clone()));
        cand.insert(1, make_plp(10, -0.2, 1, t1));

        // Pos 2: moderate shift -> top1 flips (10 -> 11), target stays in top5.
        base.insert(2, make_plp(10, -0.4, 1, vec![(10, -0.4), (11, -1.2)]));
        cand.insert(2, make_plp(10, -1.2, 2, vec![(11, -0.4), (10, -1.2)]));

        // Pos 3: large shift -> largest KL, top1 flips AND target drops out of top5 (rank 2 -> 9).
        base.insert(3, make_plp(20, -0.8, 2, vec![(21, -0.3), (20, -0.8)]));
        cand.insert(3, make_plp(20, -5.0, 9, vec![(22, -0.1), (23, -2.5)]));

        let positions = vec![1, 2, 3];
        let same = evaluate_teacher_forced(&positions, &base, Some(&base), 20, false, 2).unwrap();
        assert!(same.per_token.is_none());
        let same_cmp = same.compare.as_ref().unwrap();
        assert_eq!(same_cmp.mean_kl_fwd, 0.0);
        assert_eq!(same_cmp.mean_kl_rev, 0.0);
        assert_eq!(same_cmp.mean_jsd, 0.0);
        assert_eq!(same_cmp.delta_nll, 0.0);
        assert_eq!(same_cmp.top1_flip_count, 0);
        assert_eq!(same_cmp.top5_flip_count, 0);

        let diff = evaluate_teacher_forced(&positions, &base, Some(&cand), 20, true, 2).unwrap();
        assert_eq!(diff.scored_tokens, 3);
        assert_eq!(diff.per_token.as_ref().unwrap().len(), 3);
        assert!((diff.top1_acc - 2.0 / 3.0).abs() < 1e-12);
        assert!((diff.top5_acc - 1.0).abs() < 1e-12);
        let cmp = diff.compare.as_ref().unwrap();
        assert_eq!(cmp.top1_flip_count, 2);
        assert_eq!(cmp.top5_flip_count, 1);
        assert_eq!(cmp.worst_positions.len(), 2);
        assert_eq!(cmp.worst_positions[0].pos, 3);
        assert_eq!(cmp.worst_positions[1].pos, 2);
        assert!(cmp.worst_positions[0].kl_fwd > cmp.worst_positions[1].kl_fwd);
    }

    #[test]
    fn layer_stats_accumulator_computes_exact_drift_cosine_and_psd_gram() {
        // Identical arms -> rel_l2_drift == 0, cosine == 1, rms_ratio == 1.
        let rows = vec![vec![3.0_f32, 4.0, 0.0, 0.0], vec![0.0, 0.0, 6.0, 8.0]];
        let mut acc_same = LayerStatsAccumulator::new(2, 4, true, true, None);
        for row in &rows {
            acc_same.push_token(row, Some(row), None);
        }
        let s_same = acc_same.finish();
        assert_eq!(s_same.token_count, 2);
        assert!((s_same.l2_norm_mean - 7.5).abs() < 1e-12);
        let cmp_same = s_same.compare.as_ref().unwrap();
        assert_eq!(cmp_same.rel_l2_drift, 0.0);
        assert!((cmp_same.cosine_similarity - 1.0).abs() < 1e-12);
        assert!((cmp_same.rms_ratio - 1.0).abs() < 1e-12);
        assert_eq!(cmp_same.max_token_rel_l2, 0.0);

        // Known orthogonal candidate + projected [K=2, D=4] Gram matrix P H^T H P^T.
        let cand_rows = vec![vec![-4.0_f32, 3.0, 0.0, 0.0], vec![0.0, 0.0, -8.0, 6.0]];
        let proj = vec![
            1.0_f32, 0.0, 1.0, 0.0, // row 0: h0 + h2
            0.0, 1.0, 0.0, -1.0, // row 1: h1 - h3
        ];
        let mut acc = LayerStatsAccumulator::new(5, 4, true, true, Some(2));
        for (b, c) in rows.iter().zip(cand_rows.iter()) {
            acc.push_token(b, Some(c), Some(&proj));
        }
        let summary = acc.finish();
        let cmp = summary.compare.as_ref().unwrap();
        assert!(cmp.cosine_similarity.abs() < 1e-12, "orthogonal vectors have cosine 0");
        // ||c - b|| = sqrt(2) * ||b|| for equal-norm orthogonal vectors.
        assert!((cmp.rel_l2_drift - std::f64::consts::SQRT_2).abs() < 1e-6);
        assert!((cmp.rms_ratio - 1.0).abs() < 1e-12);

        let cov = summary.covariance.as_ref().unwrap();
        assert_eq!(cov.gram_dim, Some(2));
        let gram = cov.gram.as_ref().unwrap();
        // z_0 = [3, 4], z_1 = [6, -8] => G = [[9+36, 12-48], [12-48, 16+64]] = [[45, -36], [-36, 80]].
        assert_eq!(gram[0][1], gram[1][0], "Gram matrix must be symmetric");
        assert!((gram[0][0] - 45.0).abs() < 1e-12);
        assert!((gram[0][1] - (-36.0)).abs() < 1e-12);
        assert!((gram[1][1] - 80.0).abs() < 1e-12);
        // PSD check across arbitrary vectors v: v^T G v >= 0.
        for &(v0, v1) in &[(1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, -2.0), (0.8, 0.6)] {
            let quad = v0 * v0 * gram[0][0] + 2.0 * v0 * v1 * gram[0][1] + v1 * v1 * gram[1][1];
            assert!(quad >= -1e-12, "Gram matrix must be PSD: {quad}");
        }

        // High-dim without projection omits full Gram and retains compact diagonal variance.
        let mut acc_hi = LayerStatsAccumulator::new(0, 300, false, true, None);
        let h_a = vec![1.0_f32; 300];
        let h_b = vec![3.0_f32; 300];
        acc_hi.push_token(&h_a, None, None);
        acc_hi.push_token(&h_b, None, None);
        let cov_hi = acc_hi.finish().covariance.unwrap();
        assert!(cov_hi.gram.is_none());
        assert_eq!(cov_hi.diag_variance.len(), 300);
        assert!((cov_hi.diag_variance[0] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn knockout_random_directions_are_deterministic_orthogonal_unit_and_summary_exact() {
        let dir = normalize_unit_l2(&[3.0, -4.0, 2.0, 1.0, -5.0, 0.5, 2.5, -1.5]).unwrap();
        let norm_u = dir.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt();
        assert!((norm_u - 1.0).abs() < 1e-6);

        let a = sample_orthogonal_unit_directions(&dir, 8, 42).unwrap();
        let b = sample_orthogonal_unit_directions(&dir, 8, 42).unwrap();
        let c = sample_orthogonal_unit_directions(&dir, 8, 99).unwrap();
        assert_eq!(a, b, "same seed must produce identical directions");
        assert_ne!(a, c, "distinct seeds must produce distinct directions");

        for (i, r) in a.iter().enumerate() {
            assert_eq!(r.len(), dir.len());
            let norm = r.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt();
            let dot: f64 = r.iter().zip(dir.iter()).map(|(&x, &y)| f64::from(x) * f64::from(y)).sum();
            assert!((norm - 1.0).abs() < 1e-6, "r[{i}] norm={norm}");
            assert!(dot.abs() < 1e-6, "r[{i}] dot u={dot}");
        }

        let summary = summarize_knockout(2.0, 3.0, &[2.1, 2.3, 2.2, 2.2]);
        assert!((summary.target_delta_nll - 1.0).abs() < 1e-12);
        assert!((summary.random_mean - 0.2).abs() < 1e-12);
        let expected_std = (0.005_f64).sqrt();
        assert!((summary.random_std - expected_std).abs() < 1e-12);
        assert!((summary.causal_ratio - 5.0).abs() < 1e-9);
        assert!((summary.z_score - (0.8 / expected_std)).abs() < 1e-9);
    }
}
