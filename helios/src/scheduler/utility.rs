/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Useful-work rates, proportional-fair service prices, and decode-age value.

/// Marginal service price divided by its fairness coefficient, in log form.
#[derive(Clone, Copy, Debug)]
pub(super) struct ServicePrice {
    log_inverse_rate: f64,
}

impl ServicePrice {
    pub fn initial(rate: f64) -> Self {
        assert!(rate.is_finite() && rate > 0.0);
        Self {
            log_inverse_rate: -rate.ln(),
        }
    }

    pub fn log_price(&self, coefficient: f64) -> f64 {
        debug_assert!(coefficient >= 0.0);
        coefficient.ln() + self.log_inverse_rate
    }

    /// Rescales a stored physical price when a request's feasible rate changes
    /// across prefill chunks, preserving its normalized GPU-time share `p * m`.
    pub fn rebase(&mut self, previous_rate: f64, current_rate: f64) {
        debug_assert!(previous_rate.is_finite() && previous_rate > 0.0);
        debug_assert!(current_rate.is_finite() && current_rate > 0.0);
        if current_rate != previous_rate {
            self.log_inverse_rate += (previous_rate / current_rate).ln();
        }
    }

    /// Caps a stored physical price when feasible rate increases across a phase
    /// boundary (such as a short padded prefill tail entering decode), preventing
    /// normalized GPU-time share `p * m` from inflating above its pre-transition value.
    pub fn rebase_upward(&mut self, previous_rate: f64, current_rate: f64) {
        debug_assert!(previous_rate.is_finite() && previous_rate > 0.0);
        debug_assert!(current_rate.is_finite() && current_rate > 0.0);
        if current_rate > previous_rate {
            self.log_inverse_rate += (previous_rate / current_rate).ln();
        }
    }

    /// Integrate dp/dt = (f - p*y)/(m*tau) for physical service rate y.
    /// An unserved request's price grows linearly with occupied elapsed time.
    pub fn observe(
        &mut self,
        duration_ms: f64,
        delivered: f64,
        maximum_rate: f64,
        adaptation_ms: f64,
    ) {
        debug_assert!(duration_ms.is_finite() && duration_ms > 0.0);
        debug_assert!(delivered.is_finite() && delivered >= 0.0);
        debug_assert!(maximum_rate.is_finite() && maximum_rate > 0.0);
        debug_assert!(adaptation_ms.is_finite() && adaptation_ms > 0.0);
        let mut previous = self.log_inverse_rate;
        let incoming = if delivered > 0.0 {
            let normalized = delivered / maximum_rate;
            let decay = normalized / adaptation_ms;
            previous -= decay;
            (-(-decay).exp_m1()).ln() + duration_ms.ln() - delivered.ln()
        } else {
            duration_ms.ln() - adaptation_ms.ln() - maximum_rate.ln()
        };
        let maximum = previous.max(incoming);
        self.log_inverse_rate =
            maximum + ((previous - maximum).exp() + (incoming - maximum).exp()).ln();
    }
}

/// Values share one positive scaling factor across all candidates in a plan.
/// `delivery` is a served-time fairness price (value per served millisecond);
/// `reference_delivery_ms` is the expected excluded wait per served round `sigma_i`.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct LaneValue {
    pub prefill_token: f64,
    pub output_token: f64,
    pub delivery: f64,
    pub terminal: f64,
    pub age_price: f64,
    pub age_ms: f64,
    pub reference_delivery_ms: f64,
    /// Scaled first-output waiting credit for a prompt competing against active decoders:
    /// `unit * decode_age_price * (b_served * T_dec) * age_ms`.
    pub first_output_value: f64,
}

impl LaneValue {
    pub fn rescale(&mut self, factor: f64) {
        self.prefill_token *= factor;
        self.output_token *= factor;
        self.delivery *= factor;
        self.terminal *= factor;
        self.age_price *= factor;
        self.first_output_value *= factor;
    }

    pub fn prefill_within(&self, consumed: usize, initial_prefill: usize, first_output: bool) -> f64 {
        let mut value =
            self.prefill_token * consumed as f64 + self.output_token * f64::from(first_output);
        if self.first_output_value > 0.0 && (consumed > 0 || first_output) {
            let fraction = if first_output {
                1.0
            } else {
                consumed as f64 / initial_prefill.max(consumed).max(1) as f64
            };
            value += self.first_output_value * fraction;
        }
        value
    }

    pub fn decode(&self, expected_output: f64, duration_ms: f64) -> f64 {
        self.decode_within(expected_output, 0.0, duration_ms)
    }

    /// Decode value when the lane waits during `[0, preceding_ms]` and is served
    /// during `[preceding_ms, horizon_ms]`.
    pub fn decode_within(
        &self,
        expected_output: f64,
        preceding_ms: f64,
        horizon_ms: f64,
    ) -> f64 {
        debug_assert!(horizon_ms == 0.0 || preceding_ms <= horizon_ms);
        let service_ms = (horizon_ms - preceding_ms).max(0.0);
        let mut value = self.output_token * expected_output
            + self.delivery * service_ms
            + self.age_price * self.reference_delivery_ms * (self.age_ms + horizon_ms);
        if service_ms > 0.0 {
            // Only excluded lanes pay waiting age; serving removes waiting during service_ms.
            value += self.age_price
                * service_ms
                * (self.age_ms + (horizon_ms + preceding_ms) / 2.0);
        }
        value
    }

    pub fn finish(&self, completion_ms: f64, horizon_ms: f64) -> f64 {
        debug_assert!(horizon_ms == 0.0 || completion_ms <= horizon_ms);
        let mut value = self.terminal
            + self.age_price * self.reference_delivery_ms * (self.age_ms + horizon_ms);
        if horizon_ms > 0.0 {
            // A selected terminal row is being retired and then absent, so it is never excluded.
            value += self.age_price * horizon_ms * (self.age_ms + horizon_ms / 2.0);
        }
        value
    }
}

/// Expected net value per time, up to terms common to every candidate.
/// Zero duration marks an optimistic exploration candidate, not a divisor.
#[derive(Clone, Copy, Debug)]
pub struct ValueRate {
    pub duration_ns: u64,
    pub score: f64,
}

impl ValueRate {
    pub fn new(duration_ns: u64, expected_value: f64, decode_age_price: f64) -> Self {
        let duration_ms = duration_ns as f64 / 1e6;
        Self {
            duration_ns,
            score: if duration_ns == 0 {
                expected_value
            } else {
                expected_value / duration_ms - decode_age_price * duration_ms / 2.0
            },
        }
    }

    /// Rate of a measured launch that starts a longer sequence: the value and duration of the
    /// whole sequence. Only the launch itself delays other lanes, because planning runs again
    /// after it completes.
    pub fn sequence(
        duration_ns: u64,
        sequence_ns: u64,
        sequence_value: f64,
        decode_age_price: f64,
    ) -> Self {
        debug_assert!(duration_ns != 0 && sequence_ns >= duration_ns);
        Self {
            duration_ns,
            score: sequence_value / (sequence_ns as f64 / 1e6)
                - decode_age_price * (duration_ns as f64 / 1e6) / 2.0,
        }
    }

    pub fn compare(self, other: Self) -> std::cmp::Ordering {
        (self.duration_ns == 0)
            .cmp(&(other.duration_ns == 0))
            .then_with(|| self.score.total_cmp(&other.score))
            .then_with(|| other.duration_ns.cmp(&self.duration_ns))
    }
}

/// Retain the largest nonnegative lane values for a fixed physical graph.
/// All excluded-lane waiting costs are common to cohorts of that graph.
pub(super) fn best_cohort<const N: usize>(offers: &[(usize, f64)], capacity: usize) -> u64 {
    debug_assert!(offers.len() <= N && capacity > 0);
    let mut selected = [(0usize, f64::NEG_INFINITY); N];
    let limit = capacity.min(N);
    let mut count = 0;
    for &(slot, value) in offers {
        debug_assert!(slot < 64 && value.is_finite() && value >= 0.0);
        let insertion = selected[..count]
            .iter()
            .position(|&(existing, score)| value > score || (value == score && slot < existing))
            .unwrap_or(count);
        if insertion < limit {
            let last = count.min(limit - 1);
            selected.copy_within(insertion..last, insertion + 1);
            selected[insertion] = (slot, value);
            count = (count + 1).min(limit);
        }
    }
    selected[..count]
        .iter()
        .fold(0, |mask, (slot, _)| mask | (1 << slot))
}

/// Per-slot cohort priority masks: promoted non-VIP liveness lanes outrank VIP lanes,
/// which outrank ordinary backfill lanes. Both masks are zero when no runnable VIP is active.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct CohortPriority {
    pub(super) promoted: u64,
    pub(super) vip: u64,
}

impl CohortPriority {
    pub(super) const NONE: Self = Self { promoted: 0, vip: 0 };

    pub(super) fn is_empty(self) -> bool {
        self.promoted == 0 && self.vip == 0
    }

    pub(super) fn tier(self, slot: usize) -> u8 {
        let bit = 1u64 << slot;
        if (self.promoted & bit) != 0 {
            2
        } else if (self.vip & bit) != 0 {
            1
        } else {
            0
        }
    }

    pub(super) fn counts(self, mask: u64) -> (u32, u32) {
        ((mask & self.promoted).count_ones(), (mask & self.vip).count_ones())
    }
}

/// Prefer promoted liveness slots, then runnable VIP slots, before backfilling remaining
/// capacity with ordinary offers.
pub(super) fn best_cohort_vip<const N: usize>(
    offers: &[(usize, f64)],
    capacity: usize,
    priority: CohortPriority,
) -> u64 {
    if offers.is_empty() || capacity == 0 {
        return 0;
    }
    if priority.is_empty() {
        return best_cohort::<N>(offers, capacity);
    }
    let mut promoted = [(0usize, 0.0); N];
    let mut vip = [(0usize, 0.0); N];
    let mut ordinary = [(0usize, 0.0); N];
    let (mut promoted_count, mut vip_count, mut ordinary_count) = (0, 0, 0);
    for &offer in offers {
        match priority.tier(offer.0) {
            2 => {
                promoted[promoted_count] = offer;
                promoted_count += 1;
            }
            1 => {
                vip[vip_count] = offer;
                vip_count += 1;
            }
            _ => {
                ordinary[ordinary_count] = offer;
                ordinary_count += 1;
            }
        }
    }
    if promoted_count == 0 && vip_count == 0 {
        return best_cohort::<N>(offers, capacity);
    }
    let mut selected = if promoted_count > 0 {
        best_cohort::<N>(&promoted[..promoted_count], capacity)
    } else {
        0
    };
    let mut remaining = capacity.saturating_sub(selected.count_ones() as usize);
    if remaining > 0 && vip_count > 0 {
        selected |= best_cohort::<N>(&vip[..vip_count], remaining);
        remaining = capacity.saturating_sub(selected.count_ones() as usize);
    }
    if remaining > 0 && ordinary_count > 0 {
        selected |= best_cohort::<N>(&ordinary[..ordinary_count], remaining);
    }
    selected
}

/// Maximize additive value across two fixed graph capacities. Preparing rows
/// deliver in the second graph; finishing rows deliver in the first graph.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn best_two_stage_cohort<const N: usize>(
    preparing: &[(usize, f64)],
    ready: &[(usize, f64)],
    finishing: &[(usize, f64)],
    preparation_capacity: usize,
    execution_capacity: usize,
    minimum_preparing: usize,
) -> Option<(u64, u64, f64)> {
    best_two_stage_cohort_vip::<N>(
        preparing,
        ready,
        finishing,
        preparation_capacity,
        execution_capacity,
        minimum_preparing,
        CohortPriority::NONE,
    )
}

/// Like [`best_two_stage_cohort`], preferring promoted liveness slots then runnable VIP
/// slots before backfilling remaining capacity with ordinary offers.
pub(super) fn best_two_stage_cohort_vip<const N: usize>(
    preparing: &[(usize, f64)],
    ready: &[(usize, f64)],
    finishing: &[(usize, f64)],
    preparation_capacity: usize,
    execution_capacity: usize,
    minimum_preparing: usize,
    priority: CohortPriority,
) -> Option<(u64, u64, f64)> {
    fn prefixes<const N: usize>(
        offers: &[(usize, f64)],
        priority: CohortPriority,
    ) -> [(u64, f64); N] {
        debug_assert!(offers.len() <= N);
        let mut rows = [(0, 0.0); N];
        rows[..offers.len()].copy_from_slice(offers);
        rows[..offers.len()].sort_unstable_by(|a, b| {
            priority
                .tier(b.0)
                .cmp(&priority.tier(a.0))
                .then_with(|| b.1.total_cmp(&a.1))
                .then(a.0.cmp(&b.0))
        });
        let mut prefixes = [(0, 0.0); N];
        let mut prefix = (0, 0.0);
        for (i, &(slot, value)) in rows[..offers.len()].iter().enumerate() {
            debug_assert!(slot < 64 && value.is_finite() && value >= 0.0);
            prefix.0 |= 1 << slot;
            prefix.1 += value;
            prefixes[i] = prefix;
        }
        prefixes
    }
    let prepared = prefixes::<N>(preparing, priority);
    let runnable = prefixes::<N>(ready, priority);
    let terminal = prefixes::<N>(finishing, priority);
    let prefix =
        |rows: &[(u64, f64); N], count: usize| count.checked_sub(1).map_or((0, 0.0), |i| rows[i]);
    let mut best: Option<(u64, u64, f64)> = None;
    for count in minimum_preparing
        ..=preparing
            .len()
            .min(preparation_capacity)
            .min(execution_capacity)
    {
        let (unlocked, a) = prefix(&prepared, count);
        let (ready, b) = prefix(&runnable, ready.len().min(execution_capacity - count));
        let (finished, c) = prefix(&terminal, finishing.len().min(preparation_capacity - count));
        let candidate = (unlocked | finished, unlocked | ready, a + b + c);
        if best.is_none_or(|old| {
            let cand_counts = priority.counts(candidate.0 | candidate.1);
            let old_counts = priority.counts(old.0 | old.1);
            cand_counts > old_counts
                || (cand_counts == old_counts
                    && (candidate.2.total_cmp(&old.2).is_gt()
                        || (candidate.2 == old.2
                            && candidate.0.count_ones() > old.0.count_ones())))
        }) {
            best = Some(candidate);
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn observed_service_integrates_the_entropy_dual_flow() {
        let mut rate = ServicePrice::initial(5.0);
        rate.observe(20.0, 60.0, 10.0, 100.0);
        let expected = (-0.06f64).exp() / 5.0 + -(-0.06f64).exp_m1() / 3.0;
        assert!((rate.log_inverse_rate.exp() - expected).abs() < 1e-12);
        let before = rate.log_price(3.0).exp();
        rate.observe(200.0, 0.0, 10.0, 100.0);
        assert!((rate.log_price(3.0).exp() - before - 0.6).abs() < 1e-12);
    }

    #[test]
    fn equal_rate_intervals_compose_without_launch_count_bias() {
        let mut whole = ServicePrice::initial(10.0 / 3.0);
        let mut pieces = whole;
        whole.observe(60.0, 120.0, 10.0, 100.0);
        for dt in [3.0, 7.0, 19.0, 31.0] {
            pieces.observe(dt, 2.0 * dt, 10.0, 100.0);
        }
        assert!((whole.log_inverse_rate - pieces.log_inverse_rate).abs() < 1e-12);
    }

    #[test]
    fn long_stalls_do_not_underflow_the_rate_history() {
        let mut rate = ServicePrice::initial(5.0);
        rate.observe(100_000.0, 0.0, 10.0, 100.0);
        assert!(rate.log_price(4.0).is_finite());
        rate.observe(30.0, 8.0, 10.0, 100.0);
        assert!(rate.log_inverse_rate.is_finite());
        assert!(rate.log_price(4.0) < 10.0);
    }

    #[test]
    fn rebase_and_rebase_upward_preserve_and_cap_normalized_price() {
        let mut price = ServicePrice::initial(50.0);
        let normalized_before = price.log_price(2.0).exp() * 50.0;
        price.rebase(50.0, 2.5);
        assert!((price.log_price(2.0).exp() * 2.5 - normalized_before).abs() < 1e-12);
        price.rebase(2.5, 10.0);
        assert!((price.log_price(2.0).exp() * 10.0 - normalized_before).abs() < 1e-12);

        let unchanged = price.log_inverse_rate;
        price.rebase(10.0, 10.0);
        assert_eq!(price.log_inverse_rate, unchanged);

        // rebase_upward caps upward rate jumps without inflating normalized share,
        // and leaves equal or downward rate transitions unchanged.
        price.rebase_upward(10.0, 40.0);
        assert!((price.log_price(2.0).exp() * 40.0 - normalized_before).abs() < 1e-12);
        let after_cap = price.log_inverse_rate;
        price.rebase_upward(40.0, 40.0);
        assert_eq!(price.log_inverse_rate, after_cap);
        price.rebase_upward(40.0, 5.0);
        assert_eq!(price.log_inverse_rate, after_cap);
    }

    #[test]
    fn efficient_long_graphs_remain_candidates() {
        let narrow = ValueRate::new(17_300_000, 3.0 * 64.0, 0.0);
        let wide = ValueRate::new(30_000_000, 8.0 * 64.0, 0.0);
        assert!(wide.compare(narrow).is_gt());
    }

    #[test]
    fn unknown_costs_compete_by_useful_value() {
        let known = ValueRate::new(1, 100.0, 0.0);
        let unknown_small = ValueRate::new(0, 64.0, 0.0);
        let unknown_large = ValueRate::new(0, 4096.0, 0.0);
        assert!(unknown_small.compare(known).is_gt());
        assert!(unknown_large.compare(unknown_small).is_gt());
    }

    #[test]
    fn pure_prefill_and_decode_wait_use_the_same_value_rate() {
        let small = |price| ValueRate::new(8_000_000, 512.0, price);
        let large = |price| ValueRate::new(62_000_000, 4096.0, price);
        assert!(large(0.0).compare(small(0.0)).is_gt());
        assert!(small(4.0 * 0.04).compare(large(4.0 * 0.04)).is_gt());
    }

    #[test]
    fn age_value_counts_a_delivery_once_per_burst() {
        let value = LaneValue {
            output_token: 64.0,
            delivery: 2.0,
            age_price: 0.1,
            age_ms: 500.0,
            reference_delivery_ms: 30.0,
            ..Default::default()
        };
        assert_eq!(
            value.decode(8.0, 30.0) - value.decode(1.0, 30.0),
            7.0 * 64.0
        );
    }

    #[test]
    fn completion_inside_a_sequence_matches_integrated_age_and_continuation() {
        let terminal = LaneValue {
            terminal: 256.0,
            age_price: 0.2,
            age_ms: 13.0,
            reference_delivery_ms: 41.0,
            ..Default::default()
        };
        let continuing = LaneValue {
            output_token: 64.0,
            delivery: 6.0,
            age_price: 0.3,
            age_ms: 29.0,
            reference_delivery_ms: 27.0,
            ..Default::default()
        };
        let excluded = LaneValue {
            age_price: 0.4,
            age_ms: 17.0,
            reference_delivery_ms: 19.0,
            ..Default::default()
        };
        let total = 6.0;
        let total_age_price = terminal.age_price + continuing.age_price + excluded.age_price;
        for finish in [0.0, 1.0, 3.0, 6.0] {
            let value =
                terminal.finish(finish, total) + continuing.decode_within(8.0, finish, total);
            let selected = ValueRate::new(6_000_000, value, total_age_price).score;
            let mut reward = 256.0 + 6.0 * (total - finish) + 8.0 * 64.0;
            let mut potential = 0.0;
            // Selected terminal lane is never excluded; continuing lane waits only during [0, finish].
            potential += terminal.age_price * terminal.reference_delivery_ms * terminal.age_ms;
            reward -= continuing.age_price * (continuing.age_ms * finish + finish * finish / 2.0);
            potential +=
                continuing.age_price * continuing.reference_delivery_ms * continuing.age_ms;
            // Excluded lane waits for the full horizon and advances its continuation age by total.
            reward -= excluded.age_price * (excluded.age_ms * total + total * total / 2.0);
            potential -= excluded.age_price * excluded.reference_delivery_ms * total;
            let common: f64 = [terminal, continuing, excluded]
                .into_iter()
                .map(|lane| lane.age_price * (lane.age_ms + lane.reference_delivery_ms))
                .sum();
            assert!((selected - (reward + potential) / total - common).abs() < 1e-12);
        }
    }

    #[test]
    fn prefill_tail_counts_consumed_tokens_and_one_first_output() {
        let value = LaneValue {
            prefill_token: 1.0,
            output_token: 64.0,
            ..Default::default()
        };
        assert_eq!(value.prefill_within(64, 64, true), 128.0);
        let small = ValueRate::new(3_000_000, value.prefill_within(64, 64, true), 0.0);
        let padded = ValueRate::new(66_000_000, value.prefill_within(64, 64, true), 0.0);
        assert!(small.compare(padded).is_gt());
    }

    #[test]
    fn sequence_rate_spreads_the_value_over_the_whole_sequence() {
        let alone = ValueRate::new(4_000_000, 96.0, 0.5);
        let same = ValueRate::sequence(4_000_000, 4_000_000, 96.0, 0.5);
        assert_eq!((alone.duration_ns, alone.score), (same.duration_ns, same.score));
        let first = ValueRate::sequence(4_000_000, 12_000_000, 96.0, 0.5);
        assert_eq!(
            (first.duration_ns, first.score),
            (4_000_000, 96.0 / 12.0 - 0.5 * 4.0 / 2.0)
        );
    }

    #[test]
    fn cohort_matches_exhaustive_subsets_for_sixteen_requests() {
        let offers: [_; 16] = std::array::from_fn(|i| (i, ((i * 7 + 3) % 17) as f64));
        for capacity in [1, 2, 4, 8, 16] {
            let score = |mask: u64| {
                offers
                    .iter()
                    .filter(|(i, _)| mask & (1 << i) != 0)
                    .map(|(_, v)| v)
                    .sum::<f64>()
            };
            let selected = best_cohort::<16>(&offers, capacity);
            let exhaustive = (1u64..1 << 16)
                .filter(|mask| mask.count_ones() as usize <= capacity)
                .map(score)
                .fold(0.0, f64::max);
            assert_eq!(score(selected), exhaustive);
        }
    }

    #[test]
    fn physical_padding_adds_neither_lanes_nor_work() {
        assert_eq!(
            best_cohort::<16>(&[(7, 9.0), (2, 1.0)], 16),
            (1 << 7) | (1 << 2)
        );
        assert_eq!(best_cohort::<16>(&[(7, 9.0), (2, 9.0)], 1), 1 << 2);
        assert_eq!(best_cohort::<16>(&[], 1), 0);
    }

    #[test]
    fn two_stage_cohorts_match_exhaustive_preparation_and_execution_subsets() {
        for minimum in [0, 1] {
            for seed in 0..16 {
                let offers: [_; 7] =
                    std::array::from_fn(|i| (i, ((i * 17 + seed * 11) % 23) as f64));
                for preparation_capacity in 1..=4 {
                    for execution_capacity in 1..=6 {
                        let (first, second, value) = best_two_stage_cohort::<16>(
                            &offers[..3],
                            &offers[3..6],
                            &offers[6..],
                            preparation_capacity,
                            execution_capacity,
                            minimum,
                        )
                        .unwrap();
                        assert!(first.count_ones() as usize <= preparation_capacity);
                        assert!(second.count_ones() as usize <= execution_capacity);
                        assert_eq!(second & 7 & !first, 0);
                        assert!((second & 7).count_ones() as usize >= minimum);
                        let mut exhaustive = 0.0f64;
                        for subset in 0u64..16 {
                            let prepared = subset & 7 | (subset & 8) << 3;
                            if prepared.count_ones() as usize > preparation_capacity {
                                continue;
                            }
                            for executed in 0u64..64 {
                                if executed.count_ones() as usize > execution_capacity
                                    || ((executed & 7).count_ones() as usize) < minimum
                                    || executed & 7 & !prepared != 0
                                {
                                    continue;
                                }
                                let selected = executed | (prepared & 64);
                                let score = offers
                                    .iter()
                                    .filter(|(s, _)| selected & (1 << s) != 0)
                                    .map(|(_, v)| v)
                                    .sum::<f64>();
                                exhaustive = exhaustive.max(score);
                            }
                        }
                        assert_eq!(value, exhaustive);
                    }
                }
            }
        }
        assert!(best_two_stage_cohort::<16>(&[], &[(0, 1.0)], &[], 1, 1, 1).is_none());
    }
}
