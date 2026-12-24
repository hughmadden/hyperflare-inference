/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Pure mathematical and statistical reducers for server-side observatory evaluation:
//! - Teacher-forced logprob divergence (`KL`, reverse `KL`, `JSD`, Schur-concave
//!   truncated entropy, exact rank / top-1 / top-5 accuracy & flip rates, worst-KL
//!   positions with top-5 candidate summaries).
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
/// Lower clamp for finite NLL calculation when a target token has `-INFINITY` logprob.
pub(super) const MIN_CLAMPED_TARGET_LOGPROB: f64 = -100.0;
/// Probability floor applied to each union + tail bucket in `kl_div_top_k` / `jsd_top_k`.
const DIST_PROB_FLOOR: f64 = 1e-15;

/// Validate and clamp a target token logprob so `NaN` fails closed while `-INFINITY`
/// clamps cleanly to [`MIN_CLAMPED_TARGET_LOGPROB`] (never serializing JSON `null`).
pub(super) fn sanitize_target_logprob(lp: f32) -> Result<f64, String> {
    if lp.is_nan() {
        return Err("target logprob is NaN".to_owned());
    }
    Ok(f64::from(lp).clamp(MIN_CLAMPED_TARGET_LOGPROB, 0.0))
}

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

/// Convert one side's observed top-K logprobs into an explicit `|U| + 1` probability
/// vector preserving residual tail mass outside the observed support:
/// - Rejects `NaN`; allows `-INFINITY` (`p_obs = 0.0`).
/// - Renormalizes observed probabilities only when `obs_sum > 1.0`.
/// - Assigns `p_miss = min(min_obs_p * exp(-1), rem / (n_miss + 1))` to union keys
///   absent from this side and places `tail_mass = max(0, rem - n_miss * p_miss)` into
///   the explicit residual tail bucket.
/// - Floors every bucket at `1e-15` and normalizes to sum `1.0`.
fn build_side_distribution(
    top: &[(u32, f32)],
    union_keys: &[u32],
) -> Option<Vec<f64>> {
    let mut map = BTreeMap::new();
    let mut obs_sum = 0.0_f64;
    for &(tok, lp) in top {
        if lp.is_nan() {
            return None;
        }
        let p = f64::from(lp).min(0.0).exp();
        map.insert(tok, p);
    }
    for &p in map.values() {
        obs_sum += p;
    }
    if obs_sum > 1.0 {
        for p in map.values_mut() {
            *p /= obs_sum;
        }
        obs_sum = 1.0;
    }
    let rem = (1.0 - obs_sum).max(0.0);
    let min_obs_p = map
        .values()
        .copied()
        .filter(|&p| p > 0.0)
        .fold(f64::INFINITY, f64::min);
    let min_obs_p = if min_obs_p.is_finite() { min_obs_p } else { 0.0 };

    let n_miss = union_keys.iter().filter(|k| !map.contains_key(k)).count();
    let p_miss = (min_obs_p * (-1.0_f64).exp()).min(rem / ((n_miss + 1) as f64));
    let tail_mass = (rem - (n_miss as f64) * p_miss).max(0.0);

    let mut probs = Vec::with_capacity(union_keys.len() + 1);
    let mut total = 0.0_f64;
    for tok in union_keys {
        let raw = map.get(tok).copied().unwrap_or(p_miss);
        let floored = raw.max(DIST_PROB_FLOOR);
        total += floored;
        probs.push(floored);
    }
    let tail_floored = tail_mass.max(DIST_PROB_FLOOR);
    total += tail_floored;
    probs.push(tail_floored);

    for p in &mut probs {
        *p /= total;
    }
    Some(probs)
}

fn union_tail_distributions(
    p_top: &[(u32, f32)],
    q_top: &[(u32, f32)],
) -> Option<(Vec<f64>, Vec<f64>)> {
    if p_top.is_empty() || q_top.is_empty() {
        return None;
    }
    let mut keys = BTreeSet::new();
    for &(tok, lp) in p_top {
        if lp.is_nan() {
            return None;
        }
        keys.insert(tok);
    }
    for &(tok, lp) in q_top {
        if lp.is_nan() {
            return None;
        }
        keys.insert(tok);
    }
    let union_keys: Vec<u32> = keys.into_iter().collect();
    let p_dist = build_side_distribution(p_top, &union_keys)?;
    let q_dist = build_side_distribution(q_top, &union_keys)?;
    Some((p_dist, q_dist))
}

/// Exact Gibbs-nonnegative `KL(P || Q)` over `union(p_top, q_top)` plus explicit
/// residual tail mass (`|U| + 1` support).
pub(super) fn kl_div_top_k(p_top: &[(u32, f32)], q_top: &[(u32, f32)]) -> f64 {
    let Some((p_dist, q_dist)) = union_tail_distributions(p_top, q_top) else {
        return f64::NAN;
    };
    let kl: f64 = p_dist
        .iter()
        .zip(q_dist.iter())
        .map(|(&p, &q)| {
            if p == q {
                0.0
            } else {
                p * (p.ln() - q.ln())
            }
        })
        .sum();
    if kl.is_finite() { kl.max(0.0) } else { kl }
}

/// Exact symmetric Jensen-Shannon divergence `JSD(P, Q)` (in nats) over the same
/// residual-tail-preserving `|U| + 1` support as [`kl_div_top_k`].
pub(super) fn jsd_top_k(p_top: &[(u32, f32)], q_top: &[(u32, f32)]) -> f64 {
    let Some((p_dist, q_dist)) = union_tail_distributions(p_top, q_top) else {
        return f64::NAN;
    };
    let jsd: f64 = p_dist
        .iter()
        .zip(q_dist.iter())
        .map(|(&p, &q)| {
            if p == q {
                0.0
            } else {
                let m = 0.5 * (p + q);
                let log_m = m.ln();
                0.5 * (p * (p.ln() - log_m) + q * (q.ln() - log_m))
            }
        })
        .sum();
    if jsd.is_finite() { jsd.max(0.0) } else { jsd }
}

/// Monotone Schur-concave lower bound on Shannon entropy `H(p_t)` (in nats) over
/// observed top-K probabilities, splitting residual tail mass into chunks of size
/// `p_min = min positive observed p_i` so uniform high-vocabulary distributions retain
/// accurate entropy instead of collapsing tail mass into a single atom.
pub(super) fn truncated_entropy(top: &[(u32, f32)]) -> f64 {
    if top.is_empty() {
        return 0.0;
    }
    let mut probs: Vec<f64> = Vec::with_capacity(top.len());
    let mut obs_sum = 0.0_f64;
    for &(_, lp) in top {
        if lp.is_nan() {
            return f64::NAN;
        }
        let p = f64::from(lp).min(0.0).exp();
        obs_sum += p;
        probs.push(p);
    }
    let tail = if obs_sum > 1.0 {
        for p in &mut probs {
            *p /= obs_sum;
        }
        0.0
    } else {
        (1.0 - obs_sum).max(0.0)
    };
    let mut h = 0.0_f64;
    let mut p_min = f64::INFINITY;
    for &p in &probs {
        if p > 0.0 {
            h -= p * p.ln();
            if p > DIST_PROB_FLOOR && p < p_min {
                p_min = p;
            }
        }
    }
    if tail > DIST_PROB_FLOOR {
        if p_min.is_finite() && p_min > DIST_PROB_FLOOR {
            let full = (tail / p_min).floor();
            let rem = (tail - full * p_min).max(0.0);
            if full > 0.0 {
                h -= full * p_min * p_min.ln();
            }
            if rem > DIST_PROB_FLOOR {
                h -= rem * rem.ln();
            }
        } else {
            h -= tail * tail.ln();
        }
    }
    h.max(0.0)
}

/// Linearly interpolated quantile (`q in [0.0, 1.0]`) over finite values (matches NumPy).
fn quantile_linear(values: &[f64], q: f64) -> f64 {
    let mut sorted: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if sorted.is_empty() {
        return 0.0;
    }
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let idx = q.clamp(0.0, 1.0) * ((n - 1) as f64);
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let frac = idx - (lo as f64);
    sorted[lo] + frac * (sorted[hi] - sorted[lo])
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
pub(super) struct TopTokenProb {
    pub token: String,
    pub prob: f64,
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
    pub position: usize,
    pub token_id: u32,
    pub kl_fwd: f64,
    pub kl_rev: f64,
    pub jsd: f64,
    pub base_top5: Vec<TopTokenProb>,
    pub cand_top5: Vec<TopTokenProb>,
}

#[derive(Clone, Debug, Serialize)]
pub(super) struct TeacherForcedCompareSummary {
    pub kl_fwd_mean: f64,
    pub kl_rev_mean: f64,
    pub jsd_mean: f64,
    pub kl_fwd_p95: f64,
    pub rank_shift_mean: f64,
    pub delta_nll: f64,
    pub top1_flip_rate: f64,
    pub top5_flip_rate: f64,
    pub top1_flips: usize,
    pub top5_flips: usize,
    pub worst_positions: Vec<TeacherForcedWorstPos>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub per_token_kl_fwd: Option<Vec<f64>>,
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
    pub comparison: Option<TeacherForcedCompareSummary>,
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

fn format_top5(
    top: &[(u32, f32)],
    decode_token: &mut impl FnMut(u32) -> String,
) -> Vec<TopTokenProb> {
    let mut entries: Vec<(u32, f64)> = top
        .iter()
        .filter(|&&(_, lp)| !lp.is_nan())
        .map(|&(tok, lp)| (tok, f64::from(lp).min(0.0).exp()))
        .collect();
    entries.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    entries.truncate(5);
    entries
        .into_iter()
        .map(|(tok, prob)| TopTokenProb {
            token: decode_token(tok),
            prob,
        })
        .collect()
}

/// Pure teacher-forced summary reducer over scored `PromptLogprobs` maps keyed by prompt position.
pub(super) fn evaluate_teacher_forced(
    positions: &[usize],
    base_by_pos: &BTreeMap<usize, PromptLogprobs>,
    cand_by_pos: Option<&BTreeMap<usize, PromptLogprobs>>,
    top_k: usize,
    include_per_token: bool,
    worst_k: usize,
    mut decode_token: impl FnMut(u32) -> String,
) -> Result<TeacherForcedEvalSummary, String> {
    let eff_top_k = top_k.clamp(1, MAX_TEACHER_FORCED_TOP_K);
    let eff_worst_k = worst_k.min(MAX_TEACHER_FORCED_WORST_K);

    let mut nll_sum = 0.0_f64;
    let mut ent_sum = 0.0_f64;
    let mut rank_sum = 0.0_f64;
    let mut top1_hits = 0usize;
    let mut top5_hits = 0usize;

    let mut cand_nll_sum = 0.0_f64;
    let mut kl_fwd_sum = 0.0_f64;
    let mut kl_rev_sum = 0.0_f64;
    let mut jsd_sum = 0.0_f64;
    let mut rank_shift_sum = 0.0_f64;
    let mut top1_flips = 0usize;
    let mut top5_flips = 0usize;

    let mut scored_tokens = 0usize;
    let mut per_token = include_per_token.then(|| Vec::with_capacity(positions.len()));
    let mut all_kl_fwd = if cand_by_pos.is_some() {
        Vec::with_capacity(positions.len())
    } else {
        Vec::new()
    };
    struct WorstCandidate {
        position: usize,
        token_id: u32,
        kl_fwd: f64,
        kl_rev: f64,
        jsd: f64,
        base_top: Vec<(u32, f32)>,
        cand_top: Vec<(u32, f32)>,
    }
    let mut worst_candidates: Vec<WorstCandidate> = if cand_by_pos.is_some() {
        Vec::with_capacity(positions.len())
    } else {
        Vec::new()
    };

    for &pos in positions {
        let Some(base) = base_by_pos.get(&pos) else {
            continue;
        };
        let base_top = effective_top(base, eff_top_k);
        let base_lp = sanitize_target_logprob(base.value.logprob)
            .map_err(|e| format!("base arm at position {pos}: {e}"))?;
        let base_nll = -base_lp;
        let base_ent = truncated_entropy(&base_top);
        if !base_ent.is_finite() {
            return Err(format!("non-finite base entropy at position {pos}"));
        }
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
            let cand_lp = sanitize_target_logprob(cand.value.logprob)
                .map_err(|e| format!("compare_arm at position {pos}: {e}"))?;
            let cand_nll = -cand_lp;
            let cand_ent = truncated_entropy(&cand_top);
            if !cand_ent.is_finite() {
                return Err(format!("non-finite compare_arm entropy at position {pos}"));
            }
            let cand_t1 = top1_token(cand);
            let cand_hit5 = is_top5(cand);

            let kl_fwd = kl_div_top_k(&base_top, &cand_top);
            let kl_rev = kl_div_top_k(&cand_top, &base_top);
            let jsd = jsd_top_k(&base_top, &cand_top);
            if !kl_fwd.is_finite() || !kl_rev.is_finite() || !jsd.is_finite() {
                return Err(format!("non-finite divergence at position {pos}"));
            }
            let delta_nll = cand_nll - base_nll;
            let rank_shift = (i64::from(cand.rank) - i64::from(base.rank)).unsigned_abs() as f64;
            let t1_flip = base_t1 != cand_t1;
            let t5_flip = base_hit5 != cand_hit5;

            cand_nll_sum += cand_nll;
            kl_fwd_sum += kl_fwd;
            kl_rev_sum += kl_rev;
            jsd_sum += jsd;
            rank_shift_sum += rank_shift;
            all_kl_fwd.push(kl_fwd);
            top1_flips += usize::from(t1_flip);
            top5_flips += usize::from(t5_flip);

            worst_candidates.push(WorstCandidate {
                position: pos,
                token_id: base.value.token,
                kl_fwd,
                kl_rev,
                jsd,
                base_top,
                cand_top,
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

    let comparison = if cand_by_pos.is_some() {
        worst_candidates.sort_by(|a, b| {
            b.kl_fwd
                .total_cmp(&a.kl_fwd)
                .then_with(|| a.position.cmp(&b.position))
        });
        worst_candidates.truncate(eff_worst_k);
        let worst_positions: Vec<TeacherForcedWorstPos> = worst_candidates
            .into_iter()
            .map(|c| TeacherForcedWorstPos {
                position: c.position,
                token_id: c.token_id,
                kl_fwd: c.kl_fwd,
                kl_rev: c.kl_rev,
                jsd: c.jsd,
                base_top5: format_top5(&c.base_top, &mut decode_token),
                cand_top5: format_top5(&c.cand_top, &mut decode_token),
            })
            .collect();
        let cand_mean_nll = cand_nll_sum / denom;
        let kl_fwd_p95 = quantile_linear(&all_kl_fwd, 0.95);
        Some(TeacherForcedCompareSummary {
            kl_fwd_mean: kl_fwd_sum / denom,
            kl_rev_mean: kl_rev_sum / denom,
            jsd_mean: jsd_sum / denom,
            kl_fwd_p95,
            rank_shift_mean: rank_shift_sum / denom,
            delta_nll: cand_mean_nll - mean_nll,
            top1_flip_rate: (top1_flips as f64) / denom,
            top5_flip_rate: (top5_flips as f64) / denom,
            top1_flips,
            top5_flips,
            worst_positions,
            per_token_kl_fwd: include_per_token.then_some(all_kl_fwd),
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
        comparison,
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

/// Compute exact knockout causal selectivity metrics using Bessel-corrected sample
/// standard deviation (`n - 1` denominator for `n > 1`) and magnitude-safe `causal_ratio`.
pub(super) fn summarize_knockout(
    baseline_nll: f64,
    target_nll: f64,
    random_nlls: &[f64],
) -> KnockoutSummary {
    let target_delta_nll = target_nll - baseline_nll;
    let random_delta_nlls: Vec<f64> = random_nlls.iter().map(|&nll| nll - baseline_nll).collect();
    let count = random_delta_nlls.len().max(1) as f64;
    let random_mean = random_delta_nlls.iter().sum::<f64>() / count;
    let var_denom = if random_delta_nlls.len() > 1 {
        (random_delta_nlls.len() - 1) as f64
    } else {
        1.0
    };
    let variance = random_delta_nlls
        .iter()
        .map(|&d| {
            let diff = d - random_mean;
            diff * diff
        })
        .sum::<f64>()
        / var_denom;
    let random_std = variance.max(0.0).sqrt();
    let causal_ratio = target_delta_nll / random_mean.abs().max(1e-9);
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
    fn kl_div_preserves_residual_tail_mass_gibbs_inequality_and_neg_inf() {
        let p = vec![(1, -0.2_f32), (2, -2.0), (3, -4.0)];
        let q = vec![(1, -0.5_f32), (2, -1.2), (4, -3.0)];
        assert_eq!(kl_div_top_k(&p, &p), 0.0);
        assert_eq!(kl_div_top_k(&q, &q), 0.0);

        let kl_pq = kl_div_top_k(&p, &q);
        let kl_qp = kl_div_top_k(&q, &p);
        assert!(kl_pq > 0.0 && kl_pq.is_finite(), "kl_pq={kl_pq}");
        assert!(kl_qp > 0.0 && kl_qp.is_finite(), "kl_qp={kl_qp}");
        assert!((kl_pq - kl_qp).abs() > 1e-6, "KL should be asymmetric");

        // [P1-1] Residual tail mass test: single-token support with huge tail mass shift.
        let p_tail = vec![(1, -2.302585_f32)]; // p_1 ~= 0.1, tail ~= 0.9
        let q_tail = vec![(1, -0.01005_f32)]; // q_1 ~= 0.99, tail ~= 0.01
        let kl_tail = kl_div_top_k(&p_tail, &q_tail);
        assert!(
            kl_tail > 1.0 && kl_tail.is_finite(),
            "residual tail mass divergence must exceed 1.0 nats, got {kl_tail}"
        );

        // [P1-1] -INFINITY entries in observed top-k must never fail or return NaN.
        let p_inf = vec![(1, -0.2_f32), (2, f32::NEG_INFINITY)];
        let q_inf = vec![(1, -0.5_f32), (2, -3.0)];
        let kl_inf = kl_div_top_k(&p_inf, &q_inf);
        let jsd_inf = jsd_top_k(&p_inf, &q_inf);
        assert!(kl_inf.is_finite() && kl_inf >= 0.0, "kl_inf={kl_inf}");
        assert!(jsd_inf.is_finite() && jsd_inf >= 0.0, "jsd_inf={jsd_inf}");

        // NaN still fails closed as NaN.
        assert!(kl_div_top_k(&[(1, f32::NAN)], &q).is_nan());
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
    fn truncated_entropy_schur_concave_bound_handles_uniform_128k_and_nan() {
        let delta = vec![(1, 0.0_f32)];
        assert!(truncated_entropy(&delta).abs() < 1e-12);

        let lp4 = -(4.0_f64.ln()) as f32;
        let uniform4 = vec![(1, lp4), (2, lp4), (3, lp4), (4, lp4)];
        assert!((truncated_entropy(&uniform4) - 4.0_f64.ln()).abs() < 1e-5);

        // [P1-2] Uniform 128k distribution observed at top-20 recovers exact ln(128000)!
        let vocab = 128_000.0_f64;
        let lp_u = -(vocab.ln()) as f32;
        let top20: Vec<(u32, f32)> = (0..20).map(|i| (i, lp_u)).collect();
        let h_u = truncated_entropy(&top20);
        assert!(
            (h_u - vocab.ln()).abs() < 1e-3,
            "expected Schur-concave entropy ~= ln(128000)={}, got {h_u}",
            vocab.ln()
        );

        // NaN guarded cleanly.
        assert!(truncated_entropy(&[(1, f32::NAN)]).is_nan());
        // -inf treated as zero probability.
        assert!(truncated_entropy(&[(1, 0.0), (2, f32::NEG_INFINITY)]).abs() < 1e-12);
    }

    #[test]
    fn evaluate_teacher_forced_matches_flare_lab_contract_and_clamps_neg_inf() {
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
        cand.insert(3, make_plp(20, f32::NEG_INFINITY, 9, vec![(22, -0.1), (23, -2.5)]));

        let positions = vec![1, 2, 3];
        let decode = |id: u32| format!("tok_{id}");

        let same =
            evaluate_teacher_forced(&positions, &base, Some(&base), 20, false, 2, decode).unwrap();
        assert!(same.per_token.is_none());
        let same_cmp = same.comparison.as_ref().unwrap();
        assert!(same_cmp.per_token_kl_fwd.is_none());
        assert_eq!(same_cmp.kl_fwd_mean, 0.0);
        assert_eq!(same_cmp.kl_rev_mean, 0.0);
        assert_eq!(same_cmp.jsd_mean, 0.0);
        assert_eq!(same_cmp.kl_fwd_p95, 0.0);
        assert_eq!(same_cmp.rank_shift_mean, 0.0);
        assert_eq!(same_cmp.delta_nll, 0.0);
        assert_eq!(same_cmp.top1_flips, 0);
        assert_eq!(same_cmp.top5_flips, 0);

        let diff =
            evaluate_teacher_forced(&positions, &base, Some(&cand), 20, true, 2, decode).unwrap();
        assert_eq!(diff.scored_tokens, 3);
        assert_eq!(diff.per_token.as_ref().unwrap().len(), 3);
        assert!((diff.top1_acc - 2.0 / 3.0).abs() < 1e-12);
        assert!((diff.top5_acc - 1.0).abs() < 1e-12);
        let cmp = diff.comparison.as_ref().unwrap();
        assert!(cmp.delta_nll.is_finite(), "neg-inf target logprob must clamp cleanly");
        assert_eq!(cmp.top1_flips, 2);
        assert_eq!(cmp.top5_flips, 1);
        assert!((cmp.rank_shift_mean - (0.0 + 1.0 + 7.0) / 3.0).abs() < 1e-12);
        assert_eq!(cmp.per_token_kl_fwd.as_ref().unwrap().len(), 3);
        assert_eq!(cmp.worst_positions.len(), 2);
        assert_eq!(cmp.worst_positions[0].position, 3);
        assert_eq!(cmp.worst_positions[1].position, 2);
        assert_eq!(cmp.worst_positions[0].base_top5[0].token, "tok_21");
        assert_eq!(cmp.worst_positions[0].cand_top5[0].token, "tok_22");
        assert!(cmp.worst_positions[0].kl_fwd > cmp.worst_positions[1].kl_fwd);
        assert!(cmp.kl_fwd_p95 >= cmp.worst_positions[1].kl_fwd);
        assert!(cmp.kl_fwd_p95 <= cmp.worst_positions[0].kl_fwd + 1e-12);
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
        assert!((cmp.rel_l2_drift - std::f64::consts::SQRT_2).abs() < 1e-6);
        assert!((cmp.rms_ratio - 1.0).abs() < 1e-12);

        let cov = summary.covariance.as_ref().unwrap();
        assert_eq!(cov.gram_dim, Some(2));
        let gram = cov.gram.as_ref().unwrap();
        assert_eq!(gram[0][1], gram[1][0], "Gram matrix must be symmetric");
        assert!((gram[0][0] - 45.0).abs() < 1e-12);
        assert!((gram[0][1] - (-36.0)).abs() < 1e-12);
        assert!((gram[1][1] - 80.0).abs() < 1e-12);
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
    fn knockout_random_directions_are_deterministic_orthogonal_unit_and_bessel_summary_exact() {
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

        // [P1-4] Bessel-corrected sample std (n-1 = 3) and abs(random_mean) causal_ratio.
        let summary = summarize_knockout(2.0, 3.0, &[2.1, 2.3, 2.2, 2.2]);
        assert!((summary.target_delta_nll - 1.0).abs() < 1e-12);
        assert!((summary.random_mean - 0.2).abs() < 1e-12);
        let expected_std = (0.02_f64 / 3.0).sqrt();
        assert!((summary.random_std - expected_std).abs() < 1e-12);
        assert!((summary.causal_ratio - 5.0).abs() < 1e-9);
        assert!((summary.z_score - (0.8 / expected_std)).abs() < 1e-9);

        // Negative random_mean uses abs() rather than clamping to 1e-9.
        let neg_summary = summarize_knockout(2.0, 3.0, &[1.8, 1.8]);
        assert!((neg_summary.random_mean - (-0.2)).abs() < 1e-12);
        assert!((neg_summary.causal_ratio - 5.0).abs() < 1e-9);
    }
}
