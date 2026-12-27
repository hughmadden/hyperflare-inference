/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Rank-zero worker execution helpers for signed Inference QoS v1 grants.
//!
//! Coordinates priority-ordered admission, VIP headroom, bounded GPU-resource
//! backfill, post-stop-trim accepted-token pacing, retiring slot/flight
//! tracking, and timed idle wakeups without adding QoS metadata to prompts,
//! admissions, or GPU buffers.

use std::{
    collections::{HashMap, VecDeque},
    sync::Arc,
    time::{Duration, Instant},
};

use crate::{
    Error, ExecutionError, Failure, Result,
    cache::Fence,
    execution::{CompletionRecord, GraphKind, TokenLogprobs},
    grammar::RequestGrammar,
    output::{
        OutputPipeline, Piece, Termination,
        tml::{TmlFrameGuard, TmlGuardDecision},
    },
    qos::{
        Grant, Scope, Table,
        signed::{InTransitScopeGuard, InTransitScopes},
    },
    scheduler::{LiveRequest, RequestHandle, RequestScheduler, ScheduledStep},
};

use super::super::{
    output::Decoder,
    stops::{TextStops, TokenStops},
};

/// Maximum number of consecutive GPU-capacity-blocked QoS-eligible heads that
/// admission may inspect or bypass before waiting for resources to free.
///
/// This search limit applies only to allocator capacity failures and is
/// distinct from per-scope concurrency caps, pacing debt, and VIP slot
/// reservation (which never count as resource misses and never head-of-line
/// block unrelated eligible scopes).
pub(super) const MAX_QOS_RESOURCE_BACKFILL: usize = 8;

/// Maximum consecutive terminal-prefill-first steps a paced scope may take
/// ahead of seated decoding siblings before unlocking the full co-batch.
/// Prevents speculative decode cohorts from starving arriving siblings' TTFT
/// while bounding continuous 1-token arrival streams from starving Decode.
pub(super) const MAX_PACED_PREFILL_STREAK: u8 = 4;

/// Verified scheduling annotation carried solely on [`super::Incoming`].
#[derive(Clone, Debug)]
pub(super) struct QosRequest {
    pub(super) grant: Grant,
    pub(super) vip_slots: usize,
    pub(super) enqueued_at: Option<Instant>,
    pub(super) enqueue_seq: u64,
    /// Number of smaller followers that have bypassed this request while it
    /// was blocked on GPU allocator capacity in the current admission episode.
    pub(super) capacity_bypasses: usize,
    /// Held between `Gate::verify_tracked` and `Worker::enqueue_at` so idle
    /// scope eviction never drops a scope with a verified grant in transit.
    pub(super) in_transit_guard: Option<Arc<InTransitScopeGuard>>,
    pub(super) in_transit_tracker: Option<InTransitScopes>,
}

impl QosRequest {
    #[cfg(test)]
    pub(super) fn new(grant: Grant, vip_slots: usize) -> Self {
        Self {
            grant,
            vip_slots,
            enqueued_at: None,
            enqueue_seq: 0,
            capacity_bypasses: 0,
            in_transit_guard: None,
            in_transit_tracker: None,
        }
    }

    pub(super) fn with_in_transit(
        grant: Grant,
        vip_slots: usize,
        in_transit_guard: Arc<InTransitScopeGuard>,
        in_transit_tracker: InTransitScopes,
    ) -> Self {
        Self {
            grant,
            vip_slots,
            enqueued_at: None,
            enqueue_seq: 0,
            capacity_bypasses: 0,
            in_transit_guard: Some(in_transit_guard),
            in_transit_tracker: Some(in_transit_tracker),
        }
    }

    #[cfg(test)]
    pub(super) fn with_enqueued_at(grant: Grant, vip_slots: usize, enqueued_at: Instant) -> Self {
        Self {
            grant,
            vip_slots,
            enqueued_at: Some(enqueued_at),
            enqueue_seq: 0,
            capacity_bypasses: 0,
            in_transit_guard: None,
            in_transit_tracker: None,
        }
    }
}

/// Output events produced by feeding one token or terminal flush through
/// `TokenStops` or `TextStops`.
pub(super) enum StopEmit {
    None,
    Protocol(Vec<Piece>),
    Tokens(Vec<(u32, Option<TokenLogprobs>)>),
}

/// One-shot mask transition disposition shared between live completion and
/// post-cancel drain accounting.
pub(super) enum OneShotTransitionAction {
    ToggleInPlace,
    CheckpointPark,
    Rollback,
}

pub(super) fn decide_one_shot_clear_core(
    skipped: u32,
    has_pending: bool,
    has_error: bool,
    can_toggle_in_place: bool,
    can_toggle_phase: bool,
    deferred_prefill: bool,
) -> OneShotTransitionAction {
    let can_toggle_live = skipped == 0
        && !has_pending
        && !has_error
        && can_toggle_in_place
        && can_toggle_phase;
    if can_toggle_live {
        OneShotTransitionAction::ToggleInPlace
    } else if skipped == 0 && !has_pending && !has_error && !deferred_prefill {
        OneShotTransitionAction::CheckpointPark
    } else {
        OneShotTransitionAction::Rollback
    }
}

/// Feed one accepted or injected token through `text_stops` (if present) or
/// `stops`, returning `(emit, matched, accepted_billable)`.
pub(super) fn push_stops_billable(
    stops: &mut TokenStops,
    text_stops: Option<&mut TextStops<'_>>,
    held_logprobs: Option<&mut VecDeque<Option<TokenLogprobs>>>,
    token: u32,
    eos: &[u32],
    logprob: Option<TokenLogprobs>,
    billable: bool,
) -> Result<(StopEmit, bool, usize)> {
    if let Some(text_stops) = text_stops {
        let silent = eos.contains(&token);
        let (pieces, matched, charged) = if let Some(value) = logprob {
            text_stops.push_logprob_billable(token, value, silent, billable)?
        } else if silent {
            if !billable {
                return Ok((StopEmit::None, false, 0));
            }
            text_stops.push_silent_billable(token, true)?
        } else {
            text_stops.push_billable(token, billable)?
        };
        let emit = if pieces.is_empty() {
            StopEmit::None
        } else {
            StopEmit::Protocol(pieces)
        };
        Ok((emit, matched, charged))
    } else {
        let mut held = held_logprobs;
        if let Some(queue) = held.as_deref_mut() {
            queue.push_back(logprob);
        }
        let (visible, matched, charged) = stops.push_billable(token, billable);
        let emitted: Vec<(u32, Option<TokenLogprobs>)> = visible
            .into_iter()
            .map(|tok| {
                let value = held
                    .as_deref_mut()
                    .and_then(|queue| queue.pop_front().flatten());
                (tok, value)
            })
            .collect();
        if matched
            && let Some(queue) = held.as_deref_mut()
        {
            queue.clear();
        }
        let emit = if emitted.is_empty() {
            StopEmit::None
        } else {
            StopEmit::Tokens(emitted)
        };
        Ok((emit, matched, charged))
    }
}

/// Flush any unfinished held stop prefixes on natural stream termination or
/// guard termination, returning `(emit, user_stop, accepted_billable)`.
pub(super) fn flush_stops_billable(
    stops: &mut TokenStops,
    text_stops: Option<&mut TextStops<'_>>,
    held_logprobs: Option<&mut VecDeque<Option<TokenLogprobs>>>,
    eos: Option<u32>,
) -> Result<(StopEmit, bool, usize)> {
    if let Some(text_stops) = text_stops {
        let (pieces, matched, flushed) = text_stops.finish_billable(eos)?;
        let _ = stops.finish_billable();
        if let Some(queue) = held_logprobs {
            queue.clear();
        }
        let emit = if pieces.is_empty() {
            StopEmit::None
        } else {
            StopEmit::Protocol(pieces)
        };
        Ok((emit, matched, flushed))
    } else {
        let mut held = held_logprobs;
        let (visible, flushed) = stops.finish_billable();
        let emitted: Vec<(u32, Option<TokenLogprobs>)> = visible
            .into_iter()
            .map(|tok| {
                let value = held
                    .as_deref_mut()
                    .and_then(|queue| queue.pop_front().flatten());
                (tok, value)
            })
            .collect();
        let emit = if emitted.is_empty() {
            StopEmit::None
        } else {
            StopEmit::Tokens(emitted)
        };
        Ok((emit, false, flushed))
    }
}

/// Mutable references to the per-request protocol, grammar, reasoning, and stop
/// state shared by live completion and post-cancel drain.
pub(super) struct AcceptanceRefs<'a, 'b> {
    pub(super) tml_guard: Option<&'b mut TmlFrameGuard>,
    pub(super) grammar: Option<&'b mut RequestGrammar>,
    pub(super) reasoning: &'b mut Option<Decoder<'a, OutputPipeline>>,
    /// When `true`, `reasoning` was instantiated solely for `thinking_loop_guard` (not a hard
    /// `thinking_token_budget`), so a `Decoder::push` error disarms the guard decoder instead of
    /// failing the request.
    pub(super) reasoning_is_guard_only: bool,
    pub(super) stops: &'b mut TokenStops,
    pub(super) text_stops: Option<&'b mut TextStops<'a>>,
    pub(super) held_logprobs: Option<&'b mut VecDeque<Option<TokenLogprobs>>>,
}

/// Immutable per-token burst geometry used identically by live completion and
/// post-cancel drain.
#[derive(Clone, Copy)]
pub(super) struct TokenContext<'a> {
    pub(super) token: u32,
    pub(super) eos: &'a [u32],
    pub(super) ignore_eos: bool,
    pub(super) emitted_before: u32,
    pub(super) max_new_tokens: u32,
    pub(super) prompt_tokens: usize,
    pub(super) max_sequence_tokens: usize,
    pub(super) reasoning_cut_after: Option<u32>,
}

/// Single post-TML, post-grammar, post-reasoning, post-stop acceptance outcome
/// consumed by both live `Worker::complete_at` and disconnected
/// `RetiringQos::consume_drained_tokens`.
pub(super) enum TokenAcceptance {
    Accepted {
        emit: StopEmit,
        stop_matched: bool,
        accepted_billable: usize,
        terminating_eos: bool,
        grammar_mask_updated: bool,
    },
    TmlInjected {
        injected: u32,
        emit: StopEmit,
        stop_matched: bool,
        accepted_billable: usize,
        emitted: u32,
        next_remaining: u32,
        exact_len: usize,
        budget_after: u32,
    },
    TmlMaskRollback {
        mask: Vec<i32>,
        emitted: u32,
        remaining: u32,
        exact_len: usize,
    },
    TmlFinished {
        emit: StopEmit,
        user_stop: bool,
        accepted_billable: usize,
        emitted: u32,
        default_reason: &'static str,
        default_termination: Termination,
    },
    Failed {
        error: Error,
        observed: Option<u32>,
    },
}

/// Evaluates one candidate generated token through TML guard, grammar,
/// reasoning parser, optional logprob validation, and stop trimming.
pub(super) fn evaluate_generated_token(
    state: AcceptanceRefs<'_, '_>,
    ctx: TokenContext<'_>,
    resolve_logprob: impl FnOnce(bool) -> Result<Option<TokenLogprobs>>,
) -> TokenAcceptance {
    let AcceptanceRefs {
        mut tml_guard,
        mut grammar,
        reasoning,
        reasoning_is_guard_only,
        stops,
        mut text_stops,
        mut held_logprobs,
    } = state;

    let emitted = ctx.emitted_before;
    let remaining = ctx.max_new_tokens.saturating_sub(emitted);
    let exact_len = ctx.prompt_tokens + emitted as usize;

    if let Some(decision) = tml_guard.as_mut().map(|guard| guard.check(ctx.token)) {
        match decision {
            TmlGuardDecision::Allow => {}
            TmlGuardDecision::InjectToken(injected) => {
                let budget_after = if remaining == 1 {
                    ctx.reasoning_cut_after.unwrap_or(0)
                } else {
                    0
                };
                let next_remaining = remaining.saturating_sub(1).saturating_add(budget_after);
                if remaining > 0
                    && next_remaining > 0
                    && exact_len + 1 < ctx.max_sequence_tokens
                {
                    if let Some(guard) = tml_guard.as_mut() {
                        guard.advance_injected(injected);
                    }
                    if let Some(dec) = reasoning.as_mut()
                        && let Err(error) = dec.push(injected)
                    {
                        if reasoning_is_guard_only {
                            *reasoning = None;
                        } else {
                            return TokenAcceptance::Failed {
                                error,
                                observed: Some(injected),
                            };
                        }
                    }
                    // Forced control tokens are never billed, though pushing them
                    // into stops may release previously held billable tokens.
                    let (emit, stop_matched, accepted_billable) = match push_stops_billable(
                        stops,
                        text_stops.as_deref_mut(),
                        held_logprobs.as_deref_mut(),
                        injected,
                        ctx.eos,
                        None,
                        false,
                    ) {
                        Ok(result) => result,
                        Err(error) => {
                            return TokenAcceptance::Failed {
                                error,
                                observed: Some(injected),
                            };
                        }
                    };
                    return TokenAcceptance::TmlInjected {
                        injected,
                        emit,
                        stop_matched,
                        accepted_billable,
                        emitted,
                        next_remaining,
                        exact_len,
                        budget_after,
                    };
                }
                return match flush_stops_billable(
                    stops,
                    text_stops.as_deref_mut(),
                    held_logprobs.as_deref_mut(),
                    None,
                ) {
                    Ok((emit, user_stop, accepted_billable)) => TokenAcceptance::TmlFinished {
                        emit,
                        user_stop,
                        accepted_billable,
                        emitted,
                        default_reason: "length",
                        default_termination: Termination::OutputLimit,
                    },
                    Err(error) => TokenAcceptance::Failed {
                        error,
                        observed: None,
                    },
                };
            }
            TmlGuardDecision::MaskSingleStep(mask) => {
                if remaining > 0 && exact_len < ctx.max_sequence_tokens {
                    return TokenAcceptance::TmlMaskRollback {
                        mask,
                        emitted,
                        remaining,
                        exact_len,
                    };
                }
                return match flush_stops_billable(
                    stops,
                    text_stops.as_deref_mut(),
                    held_logprobs.as_deref_mut(),
                    None,
                ) {
                    Ok((emit, user_stop, accepted_billable)) => TokenAcceptance::TmlFinished {
                        emit,
                        user_stop,
                        accepted_billable,
                        emitted,
                        default_reason: "length",
                        default_termination: Termination::OutputLimit,
                    },
                    Err(error) => TokenAcceptance::Failed {
                        error,
                        observed: None,
                    },
                };
            }
            TmlGuardDecision::Terminate => {
                return match flush_stops_billable(
                    stops,
                    text_stops.as_deref_mut(),
                    held_logprobs.as_deref_mut(),
                    None,
                ) {
                    Ok((emit, user_stop, accepted_billable)) => TokenAcceptance::TmlFinished {
                        emit,
                        user_stop,
                        accepted_billable,
                        emitted,
                        default_reason: "stop",
                        default_termination: Termination::ProtocolStop,
                    },
                    Err(error) => TokenAcceptance::Failed {
                        error,
                        observed: None,
                    },
                };
            }
        }
    }

    if let Some(dec) = reasoning.as_mut()
        && let Err(error) = dec.push(ctx.token)
    {
        if reasoning_is_guard_only {
            *reasoning = None;
        } else {
            return TokenAcceptance::Failed {
                error,
                observed: Some(ctx.token),
            };
        }
    }

    let mut grammar_mask_updated = false;
    if let Some(grammar) = grammar.as_mut() {
        if let Err(error) = grammar.advance(ctx.token) {
            return TokenAcceptance::Failed {
                error: ExecutionError::Completion(Failure::caused_by(
                    format!("grammar advancement failed: {error}"),
                    error,
                ))
                .into(),
                observed: Some(ctx.token),
            };
        }
        grammar_mask_updated = true;
    }

    let terminating_eos = !ctx.ignore_eos && ctx.eos.contains(&ctx.token);
    let logprob = match resolve_logprob(terminating_eos) {
        Ok(value) => value,
        Err(error) => {
            return TokenAcceptance::Failed {
                error,
                observed: Some(ctx.token),
            };
        }
    };

    let (emit, stop_matched, accepted_billable) = match push_stops_billable(
        stops,
        text_stops.as_deref_mut(),
        held_logprobs.as_deref_mut(),
        ctx.token,
        ctx.eos,
        logprob,
        !terminating_eos,
    ) {
        Ok(result) => result,
        Err(error) => {
            return TokenAcceptance::Failed {
                error,
                observed: Some(ctx.token),
            };
        }
    };

    TokenAcceptance::Accepted {
        emit,
        stop_matched,
        accepted_billable,
        terminating_eos,
        grammar_mask_updated,
    }
}

/// Extracts and validates the raw device logprob record for `token` at `position`
/// when logprobs are requested and the token is not a terminating EOS.
pub(super) fn take_validated_logprob(
    prompt_logprobs: bool,
    terminating_eos: bool,
    slot_logprobs: Option<&mut [Option<TokenLogprobs>]>,
    position: usize,
    token: u32,
    vocab: usize,
) -> Result<Option<TokenLogprobs>> {
    if !prompt_logprobs || terminating_eos {
        return Ok(None);
    }
    match slot_logprobs.and_then(|values| values.get_mut(position).and_then(Option::take)) {
        Some(value)
            if value.token == token
                && value.top.iter().all(|(id, _)| (*id as usize) < vocab) =>
        {
            Ok(Some(value))
        }
        _ => Err(Error::execution(
            ExecutionError::Completion,
            "generated token is missing its raw logprob record",
        )),
    }
}

/// Flushes surviving held stop prefixes for a cancelled request without emitting
/// to the closed channel, returning the number of accepted billable tokens.
pub(super) fn flush_cancelled_stops(
    stops: &mut TokenStops,
    text_stops: Option<&mut TextStops<'_>>,
) -> usize {
    flush_stops_billable(stops, text_stops, None, None).map_or(0, |(_, _, flushed)| flushed)
}

/// Post-grammar, TML-guard, reasoning, and stop-sequence acceptance state
/// retained across post-cancel GPU drain frames until the retiring slot drains.
pub(super) struct DrainAcceptor<'a> {
    pub(super) tml_guard: Option<TmlFrameGuard>,
    pub(super) grammar: Option<RequestGrammar>,
    pub(super) reasoning: Option<Decoder<'a, OutputPipeline>>,
    pub(super) stops: TokenStops,
    pub(super) text_stops: Option<TextStops<'a>>,
    pub(super) ignore_eos: bool,
    pub(super) logprobs: bool,
    pub(super) one_shot_mask_active: bool,
    pub(super) max_new_tokens: u32,
    pub(super) prompt_tokens: usize,
    pub(super) max_sequence_tokens: usize,
    pub(super) reasoning_cut_after: Option<u32>,
    pub(super) can_toggle_in_place: bool,
}

/// Retiring protected request whose already-submitted GPU step has not drained.
///
/// Retaining this record until `through <= scheduler.completed()` preserves
/// scope concurrency caps and same-scope sampling serialization across
/// cancellation and charges post-acceptance drain tokens when the GPU
/// completion arrives.
pub(super) struct RetiringQos<'a> {
    pub(super) handle: RequestHandle,
    pub(super) grant: Grant,
    pub(super) through: Fence,
    pub(super) sampling_through: Option<Fence>,
    pub(super) accounted_generated_tokens: u32,
    /// True while `(handle.slot, handle.generation)` remains registered in
    /// `grammar_delivery` so in-flight draining GPU frames retain mid-graph
    /// grammar masking until `through` completes (or early error/termination).
    pub(super) async_grammar: bool,
    /// Present only while draining tokens can still be accepted and billed
    /// (absent after stops, park rollbacks, or `pending_one_shot_park`).
    pub(super) acceptor: Option<DrainAcceptor<'a>>,
}

/// Validates terminating-EOS device invariants for an emitted completion burst
/// of length `burst_len` on either a live or retiring lane without allocating.
///
/// When `!ignore_eos`, every configured EOS token ID is uploaded to the device
/// (capped at 8 at model load), so a conforming device clips speculative bursts
/// at the first EOS and reports finished status (`status == 2`) whenever EOS
/// terminates before `max_new_tokens`.
pub(super) fn validate_terminating_eos_burst(
    tokens: impl IntoIterator<Item = u32>,
    burst_len: usize,
    eos: &[u32],
    ignore_eos: bool,
    status: i64,
    generated_tokens: i64,
    max_new_tokens: u32,
) -> Result<()> {
    if ignore_eos || burst_len == 0 {
        return Ok(());
    }
    for (pos, token) in tokens.into_iter().enumerate() {
        if eos.contains(&token) {
            if pos + 1 < burst_len {
                return Err(Error::execution(
                    ExecutionError::Completion,
                    "completion emitted tokens after a terminating EOS within the same burst",
                ));
            }
            if status == 1 && generated_tokens < i64::from(max_new_tokens) {
                return Err(Error::execution(
                    ExecutionError::Completion,
                    "terminating EOS completion reported running status before max_new_tokens",
                ));
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum ValidatedBurst<'a> {
    Empty,
    Scalar(u32),
    Vector(&'a [i64]),
}

impl ValidatedBurst<'_> {
    fn len(self) -> usize {
        match self {
            Self::Empty => 0,
            Self::Scalar(_) => 1,
            Self::Vector(tokens) => tokens.len(),
        }
    }

    fn token(self, position: usize) -> u32 {
        match self {
            Self::Empty => unreachable!("empty burst has no tokens"),
            Self::Scalar(token) => {
                debug_assert_eq!(position, 0);
                token
            }
            Self::Vector(tokens) => tokens[position] as u32,
        }
    }
}

impl RetiringQos<'_> {
    /// Flushes any surviving held billable stop prefixes once the retiring slot's
    /// final fence has completed, covering non-generating final steps such as `Snapshot`.
    pub(super) fn flush_on_retire(&mut self) -> usize {
        let Some(mut acceptor) = self.acceptor.take() else {
            return 0;
        };
        flush_cancelled_stops(&mut acceptor.stops, acceptor.text_stops.as_mut())
    }

    fn validate_drained_tokens<'r>(
        &self,
        record: &'r CompletionRecord,
        eos: &[u32],
        vocab: usize,
    ) -> Result<ValidatedBurst<'r>> {
        let Some(acceptor) = self.acceptor.as_ref() else {
            return Ok(ValidatedBurst::Empty);
        };
        if record.status == 3 {
            return Ok(ValidatedBurst::Empty);
        }
        if !matches!(record.status, 1 | 2) {
            return Err(Error::execution(
                ExecutionError::Completion,
                "retiring completion reported an invalid status",
            ));
        }
        let prev = i64::from(self.accounted_generated_tokens);
        if record.generated_tokens < prev {
            return Err(Error::execution(
                ExecutionError::Completion,
                "retiring completion generated_tokens regressed below accounted tokens",
            ));
        }
        if record.generated_tokens > i64::from(acceptor.max_new_tokens) {
            return Err(Error::execution(
                ExecutionError::Completion,
                "retiring completion generated_tokens exceeded max_new_tokens",
            ));
        }
        let total_generated = usize::try_from(record.generated_tokens).map_err(|_| {
            Error::execution(
                ExecutionError::Completion,
                "retiring completion generated_tokens overflowed sequence bounds",
            )
        })?;
        if acceptor
            .prompt_tokens
            .checked_add(total_generated)
            .is_none_or(|seq_len| seq_len > acceptor.max_sequence_tokens)
        {
            return Err(Error::execution(
                ExecutionError::Completion,
                "retiring completion exceeded max_sequence_tokens",
            ));
        }
        let delta = record.generated_tokens.checked_sub(prev).ok_or_else(|| {
            Error::execution(
                ExecutionError::Completion,
                "retiring completion generated_tokens delta overflowed",
            )
        })?;
        let count = usize::try_from(delta).map_err(|_| {
            Error::execution(
                ExecutionError::Completion,
                "retiring completion generated_tokens delta overflowed",
            )
        })?;
        let burst = if let Some(vector) = record.vector.as_ref() {
            record.validate_vector()?;
            if vector.emitted_count != delta {
                return Err(Error::execution(
                    ExecutionError::Completion,
                    "retiring completion vector emitted_count disagrees with generated_tokens delta",
                ));
            }
            if vector.tokens.len() < count {
                return Err(Error::execution(
                    ExecutionError::Completion,
                    "retiring completion vector has fewer tokens than generated_tokens delta",
                ));
            }
            if count == 0 {
                ValidatedBurst::Empty
            } else {
                let slice = &vector.tokens[..count];
                for &raw in slice {
                    u32::try_from(raw)
                        .ok()
                        .filter(|&id| (id as usize) < vocab)
                        .ok_or_else(|| {
                            Error::execution(
                                ExecutionError::Completion,
                                "retiring completion contains an out-of-vocabulary token ID",
                            )
                        })?;
                }
                ValidatedBurst::Vector(slice)
            }
        } else if count == 0 {
            ValidatedBurst::Empty
        } else if count == 1 {
            let token = u32::try_from(record.token_id)
                .ok()
                .filter(|&id| (id as usize) < vocab)
                .ok_or_else(|| {
                    Error::execution(
                        ExecutionError::Completion,
                        "retiring completion contains an out-of-vocabulary token ID",
                    )
                })?;
            ValidatedBurst::Scalar(token)
        } else {
            return Err(Error::execution(
                ExecutionError::Completion,
                "multi-token retiring completion requires a token vector",
            ));
        };
        match burst {
            ValidatedBurst::Empty => {}
            ValidatedBurst::Scalar(token) => validate_terminating_eos_burst(
                [token],
                1,
                eos,
                acceptor.ignore_eos,
                record.status,
                record.generated_tokens,
                acceptor.max_new_tokens,
            )?,
            ValidatedBurst::Vector(slice) => validate_terminating_eos_burst(
                slice.iter().map(|&raw| raw as u32),
                slice.len(),
                eos,
                acceptor.ignore_eos,
                record.status,
                record.generated_tokens,
                acceptor.max_new_tokens,
            )?,
        }
        Ok(burst)
    }

    /// Validates a retiring lane's completion record against the submitted step
    /// geometry and post-cancel acceptance bounds before `scheduler.complete`
    /// commits the frame or releases fences.
    pub(super) fn validate_drained_step(
        &self,
        step: &ScheduledStep,
        row: usize,
        fence: Fence,
        record: &CompletionRecord,
        eos: &[u32],
        vocab: usize,
    ) -> Result<()> {
        let lane = &step.lanes[row];
        if record.generation != lane.request.generation as i64
            || record.submission_sequence != fence.0 as i64
        {
            return Err(Error::execution(
                ExecutionError::Completion,
                "retiring completion generation or submission sequence disagrees with submitted lane",
            ));
        }
        record.validate_vector()?;
        if !(1..=3).contains(&record.status) {
            return Err(Error::execution(
                ExecutionError::Completion,
                "retiring completion reported an invalid status",
            ));
        }
        if record.status == 3 {
            return Ok(());
        }
        let kind = step.lane_kind(row);
        if !step_lane_can_generate(kind) {
            if self.acceptor.is_some()
                && (record.generated_tokens != i64::from(self.accounted_generated_tokens)
                    || record.token_id != -1
                    || record
                        .vector
                        .as_ref()
                        .is_some_and(|vector| vector.emitted_count != 0))
            {
                return Err(Error::execution(
                    ExecutionError::Completion,
                    "retiring state-transfer completion emitted tokens or altered counters",
                ));
            }
            return Ok(());
        }
        if self.acceptor.is_none() {
            return Ok(());
        }
        let width = if matches!(kind, GraphKind::Speculative) {
            step.token_capacity
        } else {
            1
        };
        let burst = self.validate_drained_tokens(record, eos, vocab)?;
        let count = burst.len();
        if count > width
            || (matches!(kind, GraphKind::Decode | GraphKind::Speculative) && count > lane.tokens)
        {
            return Err(Error::execution(
                ExecutionError::Completion,
                "retiring completion emitted more tokens than the submitted step capacity",
            ));
        }
        if matches!(kind, GraphKind::Speculative) {
            let Some(vector) = record.vector.as_ref() else {
                return Err(Error::execution(
                    ExecutionError::Completion,
                    "retiring speculative completion requires a token vector",
                ));
            };
            if vector.verification_width != width as i64 {
                return Err(Error::execution(
                    ExecutionError::Completion,
                    "retiring speculative token vector does not match submitted step width",
                ));
            }
        }
        if record.status == 1
            && matches!(
                kind,
                GraphKind::Decode | GraphKind::Speculative | GraphKind::Resume
            )
            && count == 0
        {
            return Err(Error::execution(
                ExecutionError::Completion,
                "retiring running completion emitted zero tokens on a sampling lane",
            ));
        }
        Ok(())
    }

    /// Accounts newly produced tokens from a draining completion record after
    /// client cancellation using the same TML-guard, grammar, reasoning,
    /// logprob-validation, and stop-trimming evaluation as live completion.
    #[cfg(test)]
    pub(super) fn consume_drained_tokens(
        &mut self,
        completion_fence: Fence,
        record: &CompletionRecord,
        slot_logprobs: Option<&mut [Option<TokenLogprobs>]>,
        eos: &[u32],
        vocab: usize,
    ) -> Result<usize> {
        self.consume_drained_tokens_with_committed(
            completion_fence,
            record,
            slot_logprobs,
            eos,
            vocab,
            None,
        )
    }

    /// Accounts newly produced tokens from a draining completion record and,
    /// when `committed_out` is provided, records accepted device-committed tokens
    /// so pipelined `async_grammar` frames stay synchronized via `confirm_committed`.
    pub(super) fn consume_drained_tokens_with_committed(
        &mut self,
        completion_fence: Fence,
        record: &CompletionRecord,
        mut slot_logprobs: Option<&mut [Option<TokenLogprobs>]>,
        eos: &[u32],
        vocab: usize,
        mut committed_out: Option<&mut crate::grammar_delivery::CommittedTokens>,
    ) -> Result<usize> {
        if self.acceptor.is_none() {
            return Ok(0);
        }
        if let Err(error) = record.validate_vector() {
            self.acceptor = None;
            return Err(error);
        }
        if record.status == 3 {
            // Device error fails the stream without flushing held stops.
            self.acceptor = None;
            return Ok(0);
        }
        let burst = match self.validate_drained_tokens(record, eos, vocab) {
            Ok(burst) => burst,
            Err(error) => {
                self.acceptor = None;
                return Err(error);
            }
        };
        self.accounted_generated_tokens = record.generated_tokens as u32;
        let has_pending = completion_fence < self.through;
        let mut charged = 0usize;
        let mut clear_acceptor = false;
        let mut flush_and_clear = false;
        if let Some(acceptor) = self.acceptor.as_mut() {
            let burst_len = burst.len();
            let total_generated = record.generated_tokens as u32;
            let mut hit_terminal_eos = false;
            let acceptor_logprobs = acceptor.logprobs;

            for position in 0..burst_len {
                let token = burst.token(position);
                let skipped_before = burst_len.saturating_sub(position) as u32;
                let emitted_before = total_generated.saturating_sub(skipped_before);
                let was_one_shot_mask = std::mem::take(&mut acceptor.one_shot_mask_active);
                let ctx = TokenContext {
                    token,
                    eos,
                    ignore_eos: acceptor.ignore_eos,
                    emitted_before,
                    max_new_tokens: acceptor.max_new_tokens,
                    prompt_tokens: acceptor.prompt_tokens,
                    max_sequence_tokens: acceptor.max_sequence_tokens,
                    reasoning_cut_after: acceptor.reasoning_cut_after,
                };
                let refs = AcceptanceRefs {
                    tml_guard: acceptor.tml_guard.as_mut(),
                    grammar: acceptor.grammar.as_mut(),
                    reasoning: &mut acceptor.reasoning,
                    reasoning_is_guard_only: false,
                    stops: &mut acceptor.stops,
                    text_stops: acceptor.text_stops.as_mut(),
                    held_logprobs: None,
                };
                match evaluate_generated_token(refs, ctx, |terminating_eos| {
                    take_validated_logprob(
                        acceptor_logprobs,
                        terminating_eos,
                        slot_logprobs.as_deref_mut(),
                        position,
                        token,
                        vocab,
                    )
                }) {
                    TokenAcceptance::Accepted {
                        stop_matched,
                        accepted_billable,
                        terminating_eos,
                        ..
                    } => {
                        if let Some(committed) = committed_out.as_deref_mut() {
                            committed.push(token);
                        }
                        charged += accepted_billable;
                        if stop_matched {
                            clear_acceptor = true;
                            break;
                        }
                        let skipped = burst_len.saturating_sub(position + 1) as u32;
                        let emitted_after = total_generated.saturating_sub(skipped);
                        let exact_len_after = acceptor.prompt_tokens + emitted_after as usize;
                        let remaining_after = acceptor.max_new_tokens.saturating_sub(emitted_after);
                        let can_toggle_phase = record.status != 2;

                        if was_one_shot_mask
                            && !terminating_eos
                            && record.status != 2
                            && remaining_after > 0
                            && exact_len_after < acceptor.max_sequence_tokens
                        {
                            match decide_one_shot_clear_core(
                                skipped,
                                has_pending,
                                false,
                                acceptor.can_toggle_in_place,
                                can_toggle_phase,
                                false,
                            ) {
                                OneShotTransitionAction::ToggleInPlace => {}
                                OneShotTransitionAction::CheckpointPark
                                | OneShotTransitionAction::Rollback => {
                                    flush_and_clear = true;
                                    break;
                                }
                            }
                        }

                        if terminating_eos {
                            hit_terminal_eos = true;
                            break;
                        }
                    }
                    TokenAcceptance::TmlInjected {
                        stop_matched,
                        accepted_billable,
                        ..
                    } => {
                        charged += accepted_billable;
                        if stop_matched {
                            clear_acceptor = true;
                        } else {
                            flush_and_clear = true;
                        }
                        break;
                    }
                    TokenAcceptance::TmlFinished {
                        accepted_billable, ..
                    } => {
                        charged += accepted_billable;
                        clear_acceptor = true;
                        break;
                    }
                    TokenAcceptance::TmlMaskRollback { .. } => {
                        flush_and_clear = true;
                        break;
                    }
                    TokenAcceptance::Failed { .. } => {
                        clear_acceptor = true;
                        break;
                    }
                }
            }

            let device_finished = record.status == 2 || hit_terminal_eos;
            if !clear_acceptor && (flush_and_clear || device_finished || !has_pending) {
                charged +=
                    flush_cancelled_stops(&mut acceptor.stops, acceptor.text_stops.as_mut());
                if device_finished && has_pending {
                    // The device has entered finished state while another pipelined frame remains
                    // in flight; prevent double-flushing and reject any post-terminal emission on
                    // the trailing frame.
                    acceptor.text_stops = None;
                    acceptor.max_new_tokens = self.accounted_generated_tokens;
                } else {
                    clear_acceptor = true;
                }
            }
        }
        if clear_acceptor {
            self.acceptor = None;
        }

        Ok(charged)
    }
}

/// Lazily initialized worker-owned QoS state for all protected requests.
pub(super) struct QosState<'a> {
    pub(super) table: Table,
    pub(super) next_enqueue_seq: u64,
    pub(super) retiring: Vec<RetiringQos<'a>>,
    /// `(enqueue_seq, through)` for requests parked while their prior GPU frame
    /// is still draining in `retiring`, avoiding double-counting across `retiring`
    /// and `parked` until `through <= completed`.
    pub(super) retiring_parked: Vec<(u64, Fence)>,
    /// Shared ingress in-transit scope tracker latched from verified grants so
    /// idle scope eviction never drops a scope with a grant still in transit.
    pub(super) in_transit_tracker: Option<InTransitScopes>,
    /// Earliest pacing deadline observed when admission skipped a debt-blocked
    /// waiting request.
    pub(super) admit_blocked_until: Option<Instant>,
    /// Earliest pacing deadline observed when planning gated an active
    /// protected request.
    pub(super) plan_blocked_until: Option<Instant>,
    /// Consecutive terminal-prefill-first commits taken by an active paced
    /// scope while seated decoding siblings were present; reset on any
    /// non-prefill sampling commit and pruned to currently active scopes.
    pub(super) prefill_priority_streak: HashMap<Scope, u8>,
}

impl Default for QosState<'_> {
    fn default() -> Self {
        Self {
            table: Table::default(),
            next_enqueue_seq: 0,
            retiring: Vec::new(),
            retiring_parked: Vec::new(),
            in_transit_tracker: None,
            admit_blocked_until: None,
            plan_blocked_until: None,
            prefill_priority_streak: HashMap::new(),
        }
    }
}

impl QosState<'_> {
    pub(super) fn next_seq(&mut self) -> u64 {
        self.next_enqueue_seq = self.next_enqueue_seq.wrapping_add(1);
        self.next_enqueue_seq
    }

    pub(super) fn prune_retired(
        &mut self,
        completed: Fence,
        grammar_delivery: Option<&Arc<crate::grammar_delivery::Controller>>,
    ) {
        self.retiring.retain_mut(|entry| {
            if entry.through > completed {
                return true;
            }
            if entry.async_grammar {
                if let Some(controller) = grammar_delivery {
                    controller.unregister_slot(entry.handle.slot as usize, entry.handle.generation);
                }
                entry.async_grammar = false;
            }
            false
        });
        self.retiring_parked
            .retain(|&(_, through)| through > completed);
    }

    pub(super) fn retiring_count_for_scope(&self, scope: &Scope, completed: Fence) -> usize {
        self.retiring
            .iter()
            .filter(|entry| entry.through > completed && entry.grant.scope == *scope)
            .count()
    }

    pub(super) fn is_parked_seq_retiring(&self, enqueue_seq: u64, completed: Fence) -> bool {
        self.retiring_parked
            .iter()
            .any(|&(seq, through)| seq == enqueue_seq && through > completed)
    }

    pub(super) fn retiring_sampling_in_flight(&self, scope: &Scope, completed: Fence) -> bool {
        self.retiring.iter().any(|entry| {
            entry.through > completed
                && entry.grant.scope == *scope
                && entry
                    .sampling_through
                    .is_some_and(|fence| fence > completed)
        })
    }
}

/// Accumulate post-trim accepted token charges per scope within one step completion.
pub(super) fn add_scope_charge(
    charges: &mut Vec<(Grant, usize)>,
    grant: &Grant,
    tokens: usize,
) {
    if tokens == 0 {
        return;
    }
    if let Some((_, total)) = charges
        .iter_mut()
        .find(|(existing, _)| existing.scope == grant.scope)
    {
        *total = total.saturating_add(tokens);
    } else {
        charges.push((grant.clone(), tokens));
    }
}

/// Whether `step.lanes[row]` can sample a new token when executed on the device.
///
/// Delegates directly to [`RequestScheduler::lane_samples`] so worker flight
/// tracking and scheduler gating never diverge on intermediate `TerminalPrefill`
/// cuts or `max_new_tokens == 0` prefills.
pub(super) fn step_lane_samples(step: &ScheduledStep, row: usize, live: &LiveRequest) -> bool {
    let lane = &step.lanes[row];
    RequestScheduler::lane_samples(step.lane_kind(row), live, lane.start_position, lane.tokens)
}

/// Whether a graph lane kind can emit generated tokens on completion.
pub(super) fn step_lane_can_generate(kind: GraphKind) -> bool {
    matches!(
        kind,
        GraphKind::Prefill
            | GraphKind::TerminalPrefill
            | GraphKind::ScoredPrefill
            | GraphKind::Decode
            | GraphKind::Speculative
            | GraphKind::Resume
            | GraphKind::Mixed
    )
}

pub(super) fn min_instant(slot: &mut Option<Instant>, candidate: Instant) {
    *slot = Some(match *slot {
        Some(existing) => existing.min(candidate),
        None => candidate,
    });
}

/// Clamp `base` idle sleep duration by an optional QoS wakeup deadline.
pub(super) fn clamp_idle_wait(base: Duration, deadline: Option<Instant>, now: Instant) -> Duration {
    match deadline {
        Some(until) => base.min(until.saturating_duration_since(now)),
        None => base,
    }
}
