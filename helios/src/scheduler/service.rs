/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Completion-timed service accounting for prepared graph submissions.

use super::{utility::ServicePrice, *};
use crate::execution::ExecutionTiming;

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct ServiceAccounting {
    pub tokens: Option<ServicePrice>,
    pub deliveries: Option<ServicePrice>,
    pub prefill_rate: Option<f64>,
    pending_delivery: Option<DeliveryObservation>,
}

#[derive(Clone, Copy, Debug)]
struct DeliveryObservation {
    fence: Fence,
    before: ServicePrice,
    duration_ms: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct DeliveryReference {
    /// Expected excluded wait per served round under the batch-feasible reference: `(K - b) * T / b`.
    pub excluded_wait_ms: f64,
    /// Fraction of wall time served under the batch-feasible reference: `b / K`.
    pub served_share: f64,
}

#[derive(Clone, Copy)]
pub(super) struct ServiceParticipant {
    handle: RequestHandle,
    token_rate: Option<f64>,
    delivery_rate: Option<f64>,
}

impl ServiceAccounting {
    pub fn publish(&mut self, fence: Fence, adaptation_ms: f64) {
        if let Some(observation) = self.pending_delivery.take() {
            debug_assert_eq!(observation.fence, fence);
            let mut price = observation.before;
            price.observe(
                observation.duration_ms,
                observation.duration_ms,
                1.0,
                adaptation_ms,
            );
            self.deliveries = Some(price);
        }
    }
}

impl RequestScheduler {
    pub(super) fn delivery_references(
        &self,
        rates: &[Option<f64>; REQUEST_LANES],
    ) -> [Option<DeliveryReference>; REQUEST_LANES] {
        self.delivery_references_and_decode_batch(rates).0
    }

    /// Computes batch-feasible delivery references for all delivery-eligible slots
    /// together with the incumbent decode cohort's fastest round work-time
    /// `b_served * T_dec` (in stream-ms, or `0.0` when no measured decoder is active).
    pub(super) fn delivery_references_and_decode_batch(
        &self,
        rates: &[Option<f64>; REQUEST_LANES],
    ) -> ([Option<DeliveryReference>; REQUEST_LANES], f64) {
        let count = rates.iter().flatten().count() as f64;
        let mut references = rates.map(|r| {
            r.map(|r| DeliveryReference {
                excluded_wait_ms: (count - 1.0).max(0.0) / r,
                served_share: (1.0 / count).min(1.0),
            })
        });
        let mut best_decode = (f64::INFINITY, 0.0f64, 0u64);
        let family = |r: &LiveRequest| match r.phase {
            RequestPhase::Decode if !self.variant_speculative(r.variant) => Some(GraphKind::Decode),
            RequestPhase::Decode => Some(GraphKind::Speculative),
            RequestPhase::Resume => Some(GraphKind::Resume),
            RequestPhase::Snapshot if policy::terminal_cleanup(r) => Some(GraphKind::Snapshot),
            _ => None,
        };
        for kind in [
            GraphKind::Decode,
            GraphKind::Speculative,
            GraphKind::Resume,
            GraphKind::Snapshot,
        ] {
            let variants: Vec<Option<u16>> = if self.is_kind_variant_scoped(kind) {
                (0..self.graph_variant_count() as u16).map(Some).collect()
            } else {
                vec![None]
            };
            for step_variant in variants {
            let v_idx = step_variant.unwrap_or(0);
            let mask = self
                .slots
                .iter()
                .enumerate()
                .filter_map(|(slot, entry)| {
                    entry
                        .request
                        .as_ref()
                        .filter(|r| {
                            rates[slot].is_some()
                                && family(r) == Some(kind)
                                && step_variant.is_none_or(|v| r.variant == v)
                        })
                        .map(|_| 1u64 << slot)
                })
                .fold(0, |a, b| a | b);
            let streams = mask.count_ones() as usize;
            if streams == 0 {
                continue;
            }
            let mut best = [(f64::INFINITY, 0.0f64); REQUEST_LANES];
            let update_slot = |best: &mut [(f64, f64); REQUEST_LANES],
                               slot: usize,
                               nanos: u64,
                               served: usize| {
                if nanos == 0 || served == 0 {
                    return;
                }
                let served = served as f64;
                let cost = nanos as f64 / 1e6 / served;
                if cost < best[slot].0 || (cost == best[slot].0 && served > best[slot].1) {
                    best[slot] = (cost, served);
                }
            };
            let mut consider_decode = |nanos: u64, served: usize| {
                if !matches!(kind, GraphKind::Decode | GraphKind::Speculative)
                    || nanos == 0
                    || served == 0
                {
                    return;
                }
                let served = served as f64;
                let cost = nanos as f64 / 1e6 / served;
                if cost < best_decode.0 || (cost == best_decode.0 && served > best_decode.1) {
                    best_decode = (cost, served, nanos);
                }
            };
            let consider = |best: &mut [(f64, f64); REQUEST_LANES],
                            nanos: u64,
                            batch: usize,
                            eligible: u64| {
                let served = batch.min(eligible.count_ones() as usize);
                if nanos == 0 || served == 0 {
                    return;
                }
                for slot in policy::bits(eligible) {
                    update_slot(best, slot, nanos, served);
                }
            };
            if matches!(kind, GraphKind::Speculative) {
                if self.speculative_fixed_width.is_some() {
                    let mut eligible_lanes = [(0usize, 0usize); REQUEST_LANES];
                    let mut sorted_lengths = [0usize; REQUEST_LANES];
                    for shape in self.costs.packed_round_shapes() {
                        if shape.nanos == 0 || shape.variant != step_variant {
                            continue;
                        }
                        let ns = shape.nanos;
                        let mut n = 0usize;
                        let mut total_tokens = 0usize;
                        for slot in policy::bits(mask) {
                            let length = self.speculative_tokens(
                                self.slots[slot].request.as_ref().unwrap(),
                                shape.width,
                            );
                            if shape.drafts + 1 >= length && shape.tokens >= length {
                                eligible_lanes[n] = (slot, length);
                                sorted_lengths[n] = length;
                                total_tokens += length;
                                n += 1;
                            }
                        }
                        if n == 0 {
                            continue;
                        }
                        if total_tokens <= shape.tokens {
                            let served = shape.batch.min(n);
                            consider_decode(ns, served);
                            for &(slot, _) in &eligible_lanes[..n] {
                                update_slot(&mut best, slot, ns, served);
                            }
                        } else {
                            let lengths = &mut sorted_lengths[..n];
                            lengths.sort_unstable();
                            let (mut max_served, mut used) = (0usize, 0usize);
                            for &length in lengths.iter() {
                                if max_served < shape.batch && used + length <= shape.tokens {
                                    used += length;
                                    max_served += 1;
                                } else {
                                    break;
                                }
                            }
                            consider_decode(ns, max_served);
                            for &(slot, lane_len) in &eligible_lanes[..n] {
                                let (mut served, mut used, mut skipped_self) =
                                    (1usize, lane_len, false);
                                for &length in lengths.iter() {
                                    if !skipped_self && length == lane_len {
                                        skipped_self = true;
                                        continue;
                                    }
                                    if served < shape.batch && used + length <= shape.tokens {
                                        used += length;
                                        served += 1;
                                    } else {
                                        break;
                                    }
                                }
                                update_slot(&mut best, slot, ns, served);
                            }
                        }
                    }
                } else {
                    for &(batch, ref widths) in self.speculative_catalog_for(v_idx) {
                        for &width in widths {
                            if let Some(ns) = self.costs.packed_round_duration(step_variant, batch, width) {
                                consider(&mut best, ns, batch, mask);
                                consider_decode(ns, batch.min(streams));
                            }
                        }
                    }
                }
            } else {
                for &batch in self.costs.batches(step_variant, kind) {
                    if let Some(ns) = self.costs.duration(step_variant, kind, batch, 1) {
                        consider(&mut best, ns, batch, mask);
                        consider_decode(ns, batch.min(streams));
                    }
                }
            }
            if matches!(kind, GraphKind::Decode | GraphKind::Speculative) {
                let mixed_variant = self.step_variant_for(GraphKind::Mixed, v_idx);
                for &(batch, width, prefill) in self.mixed_catalog_for(v_idx) {
                    if let Some(ns) = self
                        .costs
                        .mixed_duration(mixed_variant, batch, width, prefill, 0, 0)
                        .filter(|ns| *ns > 0)
                    {
                        consider(&mut best, ns, batch, mask);
                    }
                }
            }
            for (slot, reference) in references.iter_mut().enumerate() {
                let (per_delivery_ms, served) = best[slot];
                if mask & (1 << slot) != 0 && per_delivery_ms.is_finite() {
                    *reference = Some(DeliveryReference {
                        excluded_wait_ms: (count - served).max(0.0) * per_delivery_ms,
                        served_share: (served / count).min(1.0),
                    });
                }
            }
            }
        }
        let incumbent_decode_batch_ms = if best_decode.0.is_finite() {
            best_decode.1 * (best_decode.2 as f64 / 1e6)
        } else {
            0.0
        };
        (references, incumbent_decode_batch_ms)
    }

    /// Individually feasible service rates, in tokens and deliveries per millisecond.
    /// Unknown or expired graph times contribute no normalization evidence.
    pub(super) fn service_rates(&self, request: &LiveRequest) -> (Option<f64>, Option<f64>) {
        let mut token_rate = 0.0f64;
        let mut delivery_rate = 0.0f64;
        let prefill = request.consumed_tokens < request.prompt_tokens as u64;
        // A prefill stops at the same estimated cut whatever capacity is tried, so it is
        // selected once here rather than once per capacity and mixed shape.
        let cut = if prefill {
            self.estimated_checkpoint_cut(request)
        } else {
            None
        };
        let mut consider = |kind, batch, capacity, tokens: f64, delivery: bool| {
            let ns = if kind == GraphKind::Speculative {
                self.speculative_duration(request, batch, capacity)
            } else {
                self.costs
                    .duration(self.step_variant_for(kind, request.variant), kind, batch, capacity)
            };
            if let Some(ns) = ns.filter(|n| *n > 0)
            {
                let per_ms = 1e6 / ns as f64;
                token_rate = token_rate.max(tokens * per_ms);
                if delivery {
                    delivery_rate = delivery_rate.max(per_ms);
                }
            }
        };
        if policy::terminal_cleanup(request) {
            let snap_variant = self.step_variant_for(GraphKind::Snapshot, request.variant);
            for &batch in self.costs.batches(snap_variant, GraphKind::Snapshot) {
                consider(GraphKind::Snapshot, batch, 1, 0.0, true);
            }
        } else if prefill {
            let start = request.consumed_tokens as usize;
            let catalog = self.prefill_catalog_for(
                request.variant,
                if request.prompt_logprobs {
                    GraphKind::ScoredPrefill
                } else {
                    GraphKind::Prefill
                },
            );
            let terminal_only = if self.has_active_age_priced_stream() {
                self.prefill_must_complete_terminally_from(request, start, cut)
            } else {
                self.prefill_requires_terminal_completion_from(request, start, cut)
            };
            for &capacity in catalog {
                let work = self.prefill_work_from(request, start, capacity, cut);
                if work == 0 {
                    continue;
                }
                let first_output = start + work == request.prompt_tokens;
                let kind = self.resolve_prefill_kind_from(request, start, capacity, work, cut);
                if terminal_only && kind == GraphKind::Prefill {
                    continue;
                }
                if let Some(ns) = self
                    .costs
                    .prefill_duration(
                        self.step_variant_for(kind, request.variant),
                        kind,
                        capacity,
                        work,
                        request.consumed_tokens,
                    )
                    .filter(|n| *n > 0)
                {
                    let per_ms = 1e6 / ns as f64;
                    token_rate = token_rate.max((work as f64 + f64::from(first_output)) * per_ms);
                }
            }
        } else {
            let mut curve = None;
            if request.generated_tokens == 0 {
                let resume_variant = self.step_variant_for(GraphKind::Resume, request.variant);
                for &batch in self.costs.batches(resume_variant, GraphKind::Resume) {
                    consider(GraphKind::Resume, batch, 1, 1.0, true);
                }
            } else if request.generated_tokens < request.max_new_tokens {
                if !self.variant_speculative(request.variant) {
                    let dec_variant = self.step_variant_for(GraphKind::Decode, request.variant);
                    for &batch in self.costs.batches(dec_variant, GraphKind::Decode) {
                        consider(GraphKind::Decode, batch, 1, 1.0, true);
                    }
                } else {
                    for &(batch, ref widths) in self.speculative_catalog_for(request.variant) {
                        for &width in widths {
                            let tokens = self.speculative_tokens(request, width);
                            if tokens > 0 {
                                let curve = curve.get_or_insert_with(|| self.powered_curve(request, false));
                                consider(
                                    GraphKind::Speculative,
                                    batch,
                                    width,
                                    super::rounds::forecast_tokens(curve, tokens),
                                    true,
                                );
                            }
                        }
                    }
                }
            }
        }
        if !policy::terminal_cleanup(request) {
            let mut mixed_curve = None;
            let mixed_variant = self.step_variant_for(GraphKind::Mixed, request.variant);
            let v_spec = self.variant_speculative(request.variant);
            for &(batch, width, capacity) in self.mixed_catalog_for(request.variant) {
                let Some(predictor) = self
                    .costs
                    .mixed_entry(mixed_variant, batch, width, capacity)
                    .flatten()
                else {
                    continue;
                };
                if prefill
                    && !request.prompt_logprobs
                    && !request.deferred_prefill
                    && !self.prefill_requires_terminal_completion_from(
                        request,
                        request.consumed_tokens as usize,
                        cut,
                    )
                {
                    let start = request.consumed_tokens as usize;
                    let work = self.prefill_work_from(request, start, capacity, cut);
                    if work > 0 {
                        let ns = predictor.predict(work, request.consumed_tokens);
                        if ns > 0 {
                            let per_ms = 1e6 / ns as f64;
                            let first = start + work == request.prompt_tokens;
                            token_rate = token_rate.max((work as f64 + f64::from(first)) * per_ms);
                        }
                    }
                } else if !prefill
                    && request.generated_tokens > 0
                    && request.generated_tokens < request.max_new_tokens
                {
                    let ns = predictor.predict(0, 0);
                    let tokens = self.speculative_tokens(request, width);
                    if tokens > 0 && ns > 0 {
                        let per_ms = 1e6 / ns as f64;
                        let expected = if !v_spec {
                            1.0
                        } else {
                            let curve = mixed_curve
                                .get_or_insert_with(|| self.powered_curve(request, false));
                            super::rounds::forecast_tokens(curve, tokens)
                        };
                        token_rate = token_rate.max(expected * per_ms);
                        delivery_rate = delivery_rate.max(per_ms);
                    }
                }
            }
        }
        (
            (token_rate > 0.0).then_some(token_rate),
            (delivery_rate > 0.0).then_some(delivery_rate),
        )
    }

    pub(super) fn projected_service(&self, request: &LiveRequest) -> ServiceAccounting {
        let mut service = request.accounting.service;
        for submission in self.submissions.values() {
            let Some(participant) = submission.participants[request.handle.slot as usize]
                .filter(|p| p.handle == request.handle)
            else {
                continue;
            };
            let dt = submission.estimated_duration_ns as f64 / 1e6;
            if dt <= 0.0 {
                continue;
            }
            let lane = submission
                .lanes
                .iter()
                .find(|l| l.request == request.handle);
            let (tokens, delivery) = match (submission.kind, lane) {
                (GraphKind::Prefill | GraphKind::TerminalPrefill | GraphKind::ScoredPrefill, Some(l)) => (l.tokens as f64, 0.0),
                (GraphKind::Decode | GraphKind::Speculative, Some(_)) =>
                    (submission.expected_tokens[request.handle.slot as usize], dt),
                _ => (0.0, 0.0),
            };
            if let (Some(price), Some(rate)) = (&mut service.tokens, participant.token_rate) {
                price.observe(dt, tokens, rate, self.policy.adaptation_ms);
            }
            if let (Some(price), Some(_)) = (&mut service.deliveries, participant.delivery_rate)
            {
                price.observe(dt, delivery, 1.0, self.policy.adaptation_ms);
            }
        }
        service
    }

    pub(super) fn service_participants(&mut self) -> [Option<ServiceParticipant>; REQUEST_LANES] {
        let mut participants = [None; REQUEST_LANES];
        let mut count = 0;
        for (slot, entry) in self.slots.iter().enumerate() {
            let Some(request) = entry
                .request
                .as_ref()
                .filter(|r| !matches!(r.phase, RequestPhase::Inbound | RequestPhase::Finishing))
            else {
                continue;
            };
            count += 1;
            let (token_rate, delivery_rate) = self.service_rates(request);
            participants[slot] = Some(ServiceParticipant {
                handle: request.handle,
                token_rate,
                delivery_rate,
            });
        }
        let references = self
            .delivery_references(&participants.map(|p| p.and_then(|p| p.delivery_rate)));
        for (slot, participant) in participants
            .iter()
            .enumerate()
            .filter_map(|(s, p)| p.map(|p| (s, p)))
        {
            let request = self.slots[participant.handle.slot as usize]
                .request
                .as_mut()
                .unwrap();
            let prefill = request.consumed_tokens < request.prompt_tokens as u64;
            let service = &mut request.accounting.service;
            if let Some(rate) = participant.token_rate {
                let price = service
                    .tokens
                    .get_or_insert_with(|| ServicePrice::initial(rate / count as f64));
                if prefill {
                    if let Some(previous) = service.prefill_rate {
                        price.rebase(previous, rate);
                    }
                    service.prefill_rate = Some(rate);
                } else if let Some(previous) = service.prefill_rate.take() {
                    price.rebase_upward(previous, rate);
                }
            } else if !prefill {
                service.prefill_rate = None;
            }
            if let Some(reference) = references[slot] {
                service
                    .deliveries
                    .get_or_insert_with(|| ServicePrice::initial(reference.served_share));
            }
        }
        participants
    }

    pub(super) fn observe_service(
        &mut self,
        fence: Fence,
        participants: &[Option<ServiceParticipant>; REQUEST_LANES],
        useful_tokens: &[u64; REQUEST_LANES],
        timing: ExecutionTiming,
    ) {
        for request in self.slots.iter_mut().filter_map(|s| s.request.as_mut()) {
            request.accounting.service.pending_delivery = None;
        }
        let Some(ns) = cost::observed_duration_ns(timing) else {
            return;
        };
        let duration_ms = ns as f64 / 1e6;
        let adaptation_ms = self.policy.adaptation_ms;
        for participant in participants.iter().flatten() {
            let Some(request) = self.slots[participant.handle.slot as usize]
                .request
                .as_mut()
                .filter(|r| r.handle == participant.handle)
            else {
                continue;
            };
            let output = request.accounting.pending_publication_fence == Some(fence)
                && useful_tokens[participant.handle.slot as usize] > 0;
            let service = &mut request.accounting.service;
            if let (Some(price), Some(rate)) = (&mut service.tokens, participant.token_rate) {
                price.observe(
                    duration_ms,
                    useful_tokens[participant.handle.slot as usize] as f64,
                    rate,
                    adaptation_ms,
                );
            }
            if let (Some(price), Some(_)) = (&mut service.deliveries, participant.delivery_rate)
            {
                if output {
                    service.pending_delivery = Some(DeliveryObservation {
                        fence,
                        before: *price,
                        duration_ms,
                    });
                }
                price.observe(duration_ms, 0.0, 1.0, adaptation_ms);
            } else if output && service.deliveries.is_none() {
                service.pending_delivery = Some(DeliveryObservation {
                    fence,
                    before: ServicePrice::initial(1.0),
                    duration_ms,
                });
            }
        }
    }
}
