/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

use super::{Fence, ScheduledStep, cost};
use crate::{Result, execution::ExecutionTiming};

pub(super) const CREDIT_CAP_NS: f64 = 5_000_000.0;
const INCOME_RATE: f64 = 0.002 / 0.998;
const ACCEPTANCE_INCOME_RATE: f64 = 0.01 / 0.99;
/// Default maximum exponential backoff shift (`2^5 = 32x` slower credit accrual)
/// once `SURPLUS_HISTORY_CAPACITY` (256) is full with stable acceptance estimates.
/// Override via `FLARE_ACCEPTANCE_BACKOFF_MAX_SHIFT` (`0` disables backoff).
const DEFAULT_ACCEPTANCE_BACKOFF_MAX_SHIFT: u32 = 5;
const ACCEPTANCE_STABLE_POPULATION_DELTA: f64 = 0.02;
const ACCEPTANCE_RESET_POPULATION_DELTA: f64 = 0.05;

fn configured_acceptance_backoff_max_shift() -> u32 {
    std::env::var("FLARE_ACCEPTANCE_BACKOFF_MAX_SHIFT")
        .ok()
        .and_then(|raw| raw.trim().parse::<u32>().ok())
        .map_or(DEFAULT_ACCEPTANCE_BACKOFF_MAX_SHIFT, |v| v.min(10))
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum PlanOrigin {
    #[default]
    Ordinary,
    Discovery,
    RefreshStart(cost::Key),
    /// Funded acceptance probe carrying the displaced ordinary candidate's measured duration (ns).
    AcceptanceStart(u64),
}

impl PlanOrigin {
    pub fn is_probe(self) -> bool {
        !matches!(self, Self::Ordinary | Self::Discovery)
    }

    pub fn is_acceptance(self) -> bool {
        matches!(self, Self::AcceptanceStart(_))
    }
}

#[derive(Default)]
pub(super) struct RefreshState {
    pub credit_ns: f64,
    pub acceptance_credit_ns: f64,
    active: bool,
    /// Exponential backoff shift (`0..=max_shift`) applied to `ACCEPTANCE_INCOME_RATE`
    /// once surplus history is saturated and consecutive acceptance probes confirm stability.
    acceptance_backoff_shift: u32,
}

impl RefreshState {
    #[cfg(test)]
    pub(super) fn active(&self) -> bool { self.active }

    pub fn ready(&self) -> bool {
        !self.active && self.credit_ns >= CREDIT_CAP_NS
    }

    pub fn acceptance_ready(&self) -> bool {
        !self.active && self.acceptance_credit_ns >= CREDIT_CAP_NS
    }

    pub fn validate(&self, origin: PlanOrigin) -> Result<()> {
        match origin {
            PlanOrigin::RefreshStart(_) if !self.ready() => Err("refresh requires full credit and no active episode".into()),
            PlanOrigin::AcceptanceStart(_) if !self.acceptance_ready() => Err("acceptance learning requires full credit and no active episode".into()),
            _ => Ok(()),
        }
    }

    pub fn commit(&mut self, origin: PlanOrigin, _fence: Fence, _step: &ScheduledStep) {
        if origin.is_probe() { self.active = true; }
    }

    pub fn validate_completion(&self, origin: PlanOrigin, timing: ExecutionTiming) -> Result<()> {
        if origin.is_probe()
            && (timing.queued || (cost::observed_duration_ns(timing).is_none() && timing.wall_ns == 0)) {
            return Err("probe completion requires an isolated measured interval".into());
        }
        Ok(())
    }

    pub fn complete(&mut self, origin: PlanOrigin, timing: ExecutionTiming) {
        match origin {
            PlanOrigin::Ordinary => {
                if let Some(duration) = cost::observed_duration_ns(timing) {
                    self.credit_ns = CREDIT_CAP_NS.min(self.credit_ns + INCOME_RATE * duration as f64);
                    let scale = 1.0 / (1u64 << self.acceptance_backoff_shift.min(10)) as f64;
                    self.acceptance_credit_ns = CREDIT_CAP_NS.min(
                        self.acceptance_credit_ns + (ACCEPTANCE_INCOME_RATE * scale) * duration as f64,
                    );
                }
            }
            PlanOrigin::Discovery => {}
            PlanOrigin::AcceptanceStart(baseline_ns) => {
                let duration = cost::observed_duration_ns(timing).unwrap_or(timing.wall_ns);
                // Charge incremental probe overhead beyond the displaced ordinary choice,
                // floored at min(duration, CREDIT_CAP_NS) so a noisy baseline never makes probes free.
                let floor = duration.min(CREDIT_CAP_NS as u64);
                let charge = duration.saturating_sub(baseline_ns).max(floor);
                self.acceptance_credit_ns -= charge as f64;
                self.active = false;
            }
            PlanOrigin::RefreshStart(_) => {
                let duration = cost::observed_duration_ns(timing).unwrap_or(timing.wall_ns);
                self.credit_ns -= duration as f64;
                self.active = false;
            }
        }
    }

    pub fn abort(&mut self) {
        self.active = false;
        self.credit_ns = self.credit_ns.min(0.0);
        self.acceptance_credit_ns = self.acceptance_credit_ns.min(0.0);
        self.acceptance_backoff_shift = 0;
    }

    /// Update steady-state acceptance probe backoff after observing a completed step's
    /// population acceptance shift.
    ///
    /// - Before `SURPLUS_HISTORY_CAPACITY` (256) is saturated, keeps `shift == 0`
    ///   (full 1% `ACCEPTANCE_INCOME_RATE` exploration).
    /// - Once history is saturated and an acceptance probe confirms stable population
    ///   estimates (`max_population_delta <= 0.02`), doubles the inter-probe interval
    ///   up to `2^max_shift` (`32x` by default).
    /// - On any material acceptance regime shift (`max_population_delta > 0.05`),
    ///   immediately resets `shift = 0` to restore fast exploration.
    pub fn observe_acceptance_stability(
        &mut self,
        origin: PlanOrigin,
        history_full: bool,
        max_population_delta: f64,
    ) {
        self.observe_acceptance_stability_with_cap(
            origin,
            history_full,
            max_population_delta,
            configured_acceptance_backoff_max_shift(),
        );
    }

    fn observe_acceptance_stability_with_cap(
        &mut self,
        origin: PlanOrigin,
        history_full: bool,
        max_population_delta: f64,
        max_shift: u32,
    ) {
        if !history_full || max_shift == 0 {
            self.acceptance_backoff_shift = 0;
            return;
        }
        if !max_population_delta.is_finite()
            || max_population_delta > ACCEPTANCE_RESET_POPULATION_DELTA
        {
            self.acceptance_backoff_shift = 0;
            return;
        }
        if origin.is_acceptance() && max_population_delta <= ACCEPTANCE_STABLE_POPULATION_DELTA {
            self.acceptance_backoff_shift =
                self.acceptance_backoff_shift.saturating_add(1).min(max_shift);
        }
    }

    #[cfg(test)]
    pub(super) fn acceptance_backoff_shift(&self) -> u32 {
        self.acceptance_backoff_shift
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn measured_ns(ns: u64) -> ExecutionTiming {
        let mut timing = ExecutionTiming::default();
        timing.gpu_ns[0] = Some(ns);
        timing.wall_ns = ns;
        timing
    }

    #[test]
    fn acceptance_backoff_scales_exponentially_when_history_full_and_resets_on_shift() {
        let mut state = RefreshState::default();
        let probe = PlanOrigin::AcceptanceStart(20_000_000);

        // Before SURPLUS_HISTORY_CAPACITY is full, backoff stays 0 and accrual is full 1%.
        state.observe_acceptance_stability_with_cap(probe, false, 0.0, 5);
        assert_eq!(state.acceptance_backoff_shift(), 0);
        state.complete(PlanOrigin::Ordinary, measured_ns(100_000_000));
        let full_earn = 100_000_000.0 * ACCEPTANCE_INCOME_RATE;
        assert!((state.acceptance_credit_ns - full_earn).abs() < 1e-6);

        // Once history is full, 6 stable probes advance shift 1 -> 2 -> 3 -> 4 -> 5 -> 5 (capped at 32x).
        for expected_shift in [1u32, 2, 3, 4, 5, 5] {
            state.observe_acceptance_stability_with_cap(probe, true, 0.005, 5);
            assert_eq!(state.acceptance_backoff_shift(), expected_shift);
        }
        state.acceptance_credit_ns = 0.0;
        state.complete(PlanOrigin::Ordinary, measured_ns(100_000_000));
        let backed_off_earn = full_earn / 32.0;
        assert!(
            (state.acceptance_credit_ns - backed_off_earn).abs() < 1e-6,
            "expected 32x backed-off accrual {backed_off_earn}, got {}",
            state.acceptance_credit_ns
        );

        // A genuine workload shift (> 0.05 population delta) immediately snaps shift back to 0.
        state.observe_acceptance_stability_with_cap(PlanOrigin::Ordinary, true, 0.08, 5);
        assert_eq!(state.acceptance_backoff_shift(), 0);
    }
}
