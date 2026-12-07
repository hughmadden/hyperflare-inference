/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use std::{
    collections::{HashMap, HashSet, VecDeque, hash_map::Entry},
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
};

use tokio::sync::{mpsc as async_mpsc, oneshot};

use crate::{
    AdmissionError, Error, ExecutionError, Failure, Result, Shutdown,
    cache::ConditioningEvent,
    execution::{ExecutionManifest, GraphKind, RankExecutor, SamplingMode},
    model::{ModelConfig, SamplingParameters},
    scheduler::{
        RequestHandle, RequestPhase, RequestScheduler, RequestSpec, ScheduledPlan, ScheduledStep,
    },
};

pub struct Prompt {
    pub tokens: Vec<u32>,
    /// Sorted token counts of exact rendered message prefixes.
    pub message_boundaries: Vec<usize>,
    pub data: crate::model::PromptData,
    pub conditioned_inputs: Vec<crate::frontend::images::PreparedImageInput>,
    pub conditioning: Vec<ConditioningEvent>,
    pub sampling: SamplingParameters,
    pub core_parameters: crate::model::CoreParameters,
    pub max_new_tokens: u32,
    pub reasoning_cut: Option<ReasoningCut>,
    pub stop_sequences: Vec<Vec<u32>>,
    pub stop_strings: Vec<String>,
    pub grammar: Option<crate::grammar::RequestGrammar>,
    /// Output framing used to track open reasoning while `grammar` is active.
    pub grammar_reasoning: Option<crate::output::OutputConfig>,
    /// Generate through end-of-sequence tokens until the output limit, as vLLM's `ignore_eos`.
    pub ignore_eos: bool,
    pub logprobs: bool,
    pub logprob_token_ids: Vec<u32>,
    pub prompt_logprobs: bool,
    /// Retain the last eligible interior message boundary as the conversation anchor
    /// under nonzero `checkpoint_extra_work_fraction`.
    pub preserve_message_anchor: bool,
}

#[derive(Clone)]
pub struct ReasoningCut {
    /// Forced token sequence emitted when reasoning is still open at the cap
    /// (the contract's close token, optionally followed by silent text-frame
    /// opener control tokens such as TMLv0 `<|message_model|><|content_text|>`).
    pub close: Vec<u32>,
    /// Output tokens available after the budget pass.
    pub after: u32,
    pub output: Option<crate::output::OutputConfig>,
}

impl Prompt {
    fn output_event_capacity(&self, minimum: usize, observed: bool) -> Result<usize> {
        // Each generated token produces at most one presentation event and one
        // optional observation. A reasoning cut's forced tokens are part of `after`.
        // Prompt-score chunks cover disjoint, nonempty ranges of the original prompt.
        let tokens = u64::from(self.max_new_tokens)
            + u64::from(self.reasoning_cut.as_ref().map_or(0, |cut| cut.after));
        let events = usize::try_from(tokens)
            .ok()
            .and_then(|tokens| tokens.checked_mul(if observed { 2 } else { 1 }))
            .and_then(|events| {
                events.checked_add(if self.prompt_logprobs { self.tokens.len() } else { 0 })
            })
            // Text-stop flush, terminal completion, and the first failure.
            .and_then(|events| events.checked_add(3))
            .map(|events| events.max(minimum))
            .filter(|events| *events <= tokio::sync::Semaphore::MAX_PERMITS)
            .ok_or_else(|| {
                Error::admission(AdmissionError::Invalid, "output event budget is too large")
            })?;
        Ok(events)
    }
}

#[derive(Clone, Debug)]
pub enum GenerationEvent {
    Token(u32),
    LogprobToken(crate::execution::TokenLogprobs),
    Protocol(Vec<crate::output::Piece>),
    PromptLogprobs { start: usize, tokens: Vec<u32>, values: Vec<Option<crate::execution::PromptLogprobs>> },
    ObservedToken {
        token: u32,
        timestamp_ns: Option<u64>,
    },
    Finished {
        prompt_tokens: usize,
        generated_tokens: u32,
        reused_prompt_tokens: u64,
        reason: &'static str,
        termination: crate::output::Termination,
        stop_sequence: Option<String>,
    },
    AdmissionRejected(Error),
    Error(Error),
}

const OUTCOME_PENDING: u8 = 0;
const OUTCOME_GENERATED: u8 = 1;
const OUTCOME_READER_DROPPED: u8 = 2;
const OUTCOME_COMPLETED: u8 = 3;
const OUTCOME_CANCELLED: u8 = 4;
const OUTCOME_FAILED: u8 = 5;

/// Atomic outcome state shared between the model worker (`Incoming`) and the
/// response consumer (`Generation`). Each request increments at most one of
/// `completed`, `cancelled`, or `failed` without decrementing counters.
#[derive(Clone)]
struct RequestOutcome {
    state: Arc<AtomicU8>,
    metrics: Arc<super::metrics::Metrics>,
    /// When true, normal worker completion parks in `OUTCOME_GENERATED` until
    /// the response consumer confirms output processing succeeded, rejects
    /// output as failed, or drops the reader.
    defer_completion: bool,
}

impl RequestOutcome {
    fn new(metrics: Arc<super::metrics::Metrics>, defer_completion: bool) -> Self {
        Self {
            state: Arc::new(AtomicU8::new(OUTCOME_PENDING)),
            metrics,
            defer_completion,
        }
    }

    fn transition<'a>(&'a self, next: impl Fn(u8) -> Option<(u8, Option<&'a AtomicU64>)>) {
        let mut current = self.state.load(Ordering::Acquire);
        while let Some((target, counter)) = next(current) {
            match self.state.compare_exchange_weak(
                current,
                target,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    if let Some(counter) = counter {
                        counter.fetch_add(1, Ordering::Relaxed);
                    }
                    return;
                }
                Err(actual) => current = actual,
            }
        }
    }

    fn record_generated(&self) {
        self.transition(|current| match current {
            OUTCOME_PENDING if self.defer_completion => Some((OUTCOME_GENERATED, None)),
            OUTCOME_PENDING => Some((OUTCOME_COMPLETED, Some(&self.metrics.completed))),
            OUTCOME_READER_DROPPED if self.defer_completion => {
                Some((OUTCOME_CANCELLED, Some(&self.metrics.cancelled)))
            }
            OUTCOME_READER_DROPPED => Some((OUTCOME_COMPLETED, Some(&self.metrics.completed))),
            _ => None,
        });
    }

    fn record_completed(&self) {
        self.transition(|current| match current {
            OUTCOME_PENDING | OUTCOME_GENERATED => {
                Some((OUTCOME_COMPLETED, Some(&self.metrics.completed)))
            }
            _ => None,
        });
    }

    fn record_cancelled(&self) {
        self.transition(|current| match current {
            OUTCOME_PENDING | OUTCOME_READER_DROPPED => {
                Some((OUTCOME_CANCELLED, Some(&self.metrics.cancelled)))
            }
            _ => None,
        });
    }

    fn record_failed(&self) {
        self.transition(|current| match current {
            OUTCOME_PENDING | OUTCOME_GENERATED | OUTCOME_READER_DROPPED => {
                Some((OUTCOME_FAILED, Some(&self.metrics.failed)))
            }
            _ => None,
        });
    }

    fn on_reader_drop(&self) {
        self.transition(|current| match current {
            OUTCOME_PENDING => Some((OUTCOME_READER_DROPPED, None)),
            // Deferred consumers explicitly call `complete_output()` on validated
            // delivery; dropping in `OUTCOME_GENERATED` means the response was
            // aborted or disconnected before validation.
            OUTCOME_GENERATED => Some((OUTCOME_CANCELLED, Some(&self.metrics.cancelled))),
            _ => None,
        });
    }
}

pub struct Generation {
    pub events: async_mpsc::Receiver<GenerationEvent>,
    // Finished responses still consume host admission capacity until their reader
    // releases them. GPU request slots and cache pages have a separate lifetime.
    _capacity: Option<Arc<tokio::sync::OwnedSemaphorePermit>>,
    admission: oneshot::Receiver<Result<()>>,
    /// Completes before stop matching or decoding can hide the first token,
    /// carrying the request's finalized reused prompt token count.
    first_token: Option<oneshot::Receiver<Result<u64>>>,
    cancelled: Arc<AtomicBool>,
    failure: Arc<Mutex<Option<Error>>>,
    outcome: RequestOutcome,
    pub(super) enqueue_ns: Option<u64>,
}

/// A buffered group starts consuming output after one choice is admitted;
/// other choices may still be waiting for model capacity.
pub(super) async fn await_admission(generations: &mut [Generation]) -> Result<()> {
    use std::{future::Future, pin::Pin, task::Poll};
    std::future::poll_fn(|cx| {
        let mut admitted = generations.is_empty();
        for generation in generations.iter_mut() {
            if let Some(error) = generation
                .failure
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone()
            {
                return Poll::Ready(Err(error));
            }
            match Pin::new(&mut generation.admission).poll(cx) {
                Poll::Ready(Ok(Ok(()))) => admitted = true,
                Poll::Ready(Ok(Err(error))) => return Poll::Ready(Err(error)),
                Poll::Ready(Err(_)) => return Poll::Ready(Err(generation.failure())),
                Poll::Pending => {}
            }
        }
        if admitted {
            Poll::Ready(Ok(()))
        } else {
            Poll::Pending
        }
    })
    .await
}

impl Generation {
    pub(super) fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    pub(super) fn complete_output(&self) {
        self.outcome.record_completed();
    }

    pub(super) fn fail_output(&self) {
        // Record failure before signalling cancellation so the worker cannot
        // classify the aborted request as cancelled.
        self.outcome.record_failed();
        self.cancel();
    }

    pub(super) async fn wait_for_first_token(&mut self) -> Result<u64> {
        match self.first_token.take() {
            Some(receiver) => receiver.await.unwrap_or_else(|_| Err(self.failure())),
            None => Ok(0),
        }
    }

    pub(super) fn has_pending_first_token(&self) -> bool {
        self.first_token.is_some()
    }

    pub(super) fn take_reused_prompt_tokens(&mut self) -> Option<u64> {
        let receiver = self.first_token.as_mut()?;
        match receiver.try_recv() {
            Ok(Ok(reused)) => {
                self.first_token = None;
                Some(reused)
            }
            Ok(Err(_)) | Err(oneshot::error::TryRecvError::Closed) => {
                self.first_token = None;
                None
            }
            Err(oneshot::error::TryRecvError::Empty) => None,
        }
    }

    pub fn failure(&self) -> Error {
        self.failure
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .unwrap_or_else(|| {
                Error::execution(
                    ExecutionError::Worker,
                    "model worker closed without a terminal completion",
                )
            })
    }
}
impl Drop for Generation {
    fn drop(&mut self) {
        self.outcome.on_reader_drop();
        self.cancel();
    }
}

struct Incoming {
    _capacity: Option<Arc<tokio::sync::OwnedSemaphorePermit>>,
    arrival_ns: u64,
    publications: std::cell::Cell<u64>,
    prompt: Prompt,
    events: async_mpsc::Sender<GenerationEvent>,
    admission: Mutex<Option<oneshot::Sender<Result<()>>>>,
    first_token: std::cell::Cell<Option<oneshot::Sender<Result<u64>>>>,
    cancelled: Arc<AtomicBool>,
    failure: Arc<Mutex<Option<Error>>>,
    outcome: RequestOutcome,
    metrics: Arc<super::metrics::Metrics>,
    observation: Option<bool>,
    /// Consult the host prefix store at admission; cleared after a failed restore.
    host_lookup: bool,
    /// Admitted once already, so the admission counter is not advanced again.
    readmitted: bool,
    prompt_score_end: usize,
    prompt_scored: usize,
    /// Retry capacity admission only after the scheduler's resources change.
    blocked: Option<(crate::cache::Fence, usize, usize, usize)>,
    /// Pool lookup started on arrival. A ticket that will never be answered is
    /// replaced when next selected for admission; pending tickets survive until
    /// prefill submission.
    /// Cancellation drops the ticket with the `Incoming`.
    pool_lookup: Option<flare_selene::pool::LookupTicket>,
    /// Start of the pending ticket's admission grace period; reset on replacement.
    pool_lookup_started: Option<std::time::Instant>,
    /// Bounds stale-ticket refreshes after GPU prefix eviction to one per admission episode.
    pool_lookup_reissued: bool,
    /// Replaced on readmission and counted once when this request ends.
    host_lookup_outcome: Option<crate::offload::LookupOutcome>,
    pool_plan: Option<crate::scheduler::AdmissionPlan>,
    restore_wait: RestoreWait,
    /// Device grammar-enforcement mode when `prompt.grammar` is present.
    /// `None` derives the initial mode from `prompt.grammar_reasoning`;
    /// `Some(true)` validates reasoning tokens on the host so speculation and
    /// two-frame pipelining stay enabled; `Some(false)` enforces masks on GPU.
    grammar_reasoning_mode: Option<bool>,
}

/// Capacity waiting is charged once per admission episode. Expiry wakes a blocked request
/// once; a failed recompute admission still waits for resources instead of polling lookups.
#[derive(Default)]
struct RestoreWait {
    started: Option<std::time::Instant>,
    retry_at: Option<std::time::Instant>,
}

impl RestoreWait {
    fn defer(&mut self, transfer_seconds: f64, prefill_saved_seconds: f64) -> bool {
        let now = std::time::Instant::now();
        let started = *self.started.get_or_insert(now);
        let waited = now.duration_since(started).as_secs_f64();
        let budget = 0.5 * prefill_saved_seconds - transfer_seconds;
        self.retry_at = None;
        if flare_selene::worth_restore(transfer_seconds + waited, prefill_saved_seconds)
            && let Ok(remaining) = std::time::Duration::try_from_secs_f64(budget - waited)
        {
            self.retry_at = now.checked_add(remaining);
        }
        self.retry_at.is_some()
    }
}

/// Source class for row-only host restores so slow remote or NVMe claims cannot
/// raise the admission floor for fast local DRAM hits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct RowRestoreSource {
    pooled: bool,
    tier: flare_selene::Tier,
}

fn row_restore_source(hit: &flare_selene::HostHit) -> RowRestoreSource {
    RowRestoreSource {
        pooled: hit.pooled,
        tier: hit.tier,
    }
}

#[derive(Default)]
struct RowRestoreBucket {
    in_flight: usize,
    samples: [f64; 3],
    count: usize,
    next: usize,
    last_median: Option<(f64, std::time::Instant)>,
}

/// Observed end-to-end setup and transfer latency for row-only host restores
/// (`pages == 0`), tracked per source tier and separately from bulk page transfer
/// bandwidth so tiny row-only fetches neither distort bulk bandwidth medians nor
/// let slow remote/NVMe claims raise the admission floor for fast local DRAM hits.
#[derive(Default)]
struct RowRestoreLatency {
    in_flight: HashMap<crate::cache::PrefixKey, (RowRestoreSource, std::time::Instant)>,
    buckets: HashMap<RowRestoreSource, RowRestoreBucket>,
}

impl RowRestoreLatency {
    const RECOVERY_SECONDS: f64 = 10.0;

    fn start(&mut self, key: crate::cache::PrefixKey, source: RowRestoreSource) {
        let now = std::time::Instant::now();
        if let Some((previous, _)) = self.in_flight.insert(key, (source, now))
            && let Some(bucket) = self.buckets.get_mut(&previous)
        {
            bucket.in_flight = bucket.in_flight.saturating_sub(1);
        }
        let bucket = self.buckets.entry(source).or_default();
        bucket.in_flight += 1;
    }

    fn finish(&mut self, key: &crate::cache::PrefixKey, ok: bool) {
        let Some((source, started)) = self.in_flight.remove(key) else {
            return;
        };
        if let Some(bucket) = self.buckets.get_mut(&source) {
            bucket.in_flight = bucket.in_flight.saturating_sub(1);
        }
        if !ok {
            return;
        }
        self.observe(source, started.elapsed().as_secs_f64());
    }

    fn observe(&mut self, source: RowRestoreSource, seconds: f64) {
        if !seconds.is_finite() || seconds <= 0.0 {
            return;
        }
        let bucket = self.buckets.entry(source).or_default();
        bucket.samples[bucket.next] = seconds;
        bucket.next = (bucket.next + 1) % bucket.samples.len();
        bucket.count = (bucket.count + 1).min(bucket.samples.len());
        let mut ordered = bucket.samples;
        ordered[..bucket.count].sort_by(f64::total_cmp);
        // Lower median on even sample counts (symmetric with Rate's upper median for
        // throughput) so a single slow spike clears on the first fast recovery probe.
        bucket.last_median = Some((ordered[(bucket.count - 1) / 2], std::time::Instant::now()));
    }

    fn estimate_seconds(&self, source: RowRestoreSource) -> f64 {
        let Some(bucket) = self.buckets.get(&source) else {
            return 0.0;
        };
        let Some((median, last)) = bucket.last_median else {
            return 0.0;
        };
        if bucket.in_flight > 0 {
            return median;
        }
        median * 0.5f64.powf(last.elapsed().as_secs_f64() / Self::RECOVERY_SECONDS)
    }
}
impl Drop for Incoming {
    fn drop(&mut self) {
        if let Some(outcome) = self.host_lookup_outcome {
            self.metrics.host_lookup_outcome(outcome);
        }
    }
}

impl Incoming {
    fn speculative_grammar_reasoning(&self) -> bool {
        self.prompt.grammar.is_some()
            && self.grammar_reasoning_mode.unwrap_or_else(|| {
                self.prompt.grammar_reasoning.as_ref().is_some_and(|out| {
                    out.content.start == crate::output::tagged::OutputStart::Reasoning
                })
            })
    }

    fn allow_reasoning_reentry(&self) -> bool {
        self.prompt.grammar.is_some()
            && self.prompt.grammar_reasoning.as_ref().is_some_and(|out| {
                matches!(
                    out.syntax.tools.as_ref().map(|t| t.kind),
                    Some(
                        crate::model::contract::ToolParserKind::Atem
                            | crate::model::contract::ToolParserKind::TmlJson
                    )
                )
            })
    }

    fn spec(&self, speculative: bool) -> RequestSpec {
        RequestSpec {
            message_boundaries: self.prompt.message_boundaries.clone(),
            prompt: self.prompt.tokens.clone(),
            conditioning: self.prompt.conditioning.clone(),
            max_new_tokens: self.prompt.max_new_tokens,
            // Non-speculative models gain no multi-token verification from unmasked
            // reasoning; disabling two-frame pipelining avoids in-flight overshoot at
            // `</think>` and lets the grammar mask toggle in place without parking.
            grammar_constrained: self.prompt.grammar.is_some()
                && (!speculative || !self.speculative_grammar_reasoning()),
            prompt_logprobs: self.prompt_scored < self.prompt_score_end,
            growable_output: true,
            preserve_message_anchor: self.prompt.preserve_message_anchor,
        }
    }

    fn clear_pool_lookup(&mut self) {
        self.pool_lookup = None;
        self.pool_lookup_started = None;
        self.pool_lookup_reissued = false;
        self.pool_plan = None;
    }

    fn poll_pool_lookup(&mut self) {
        if self.pool_lookup_started.is_some()
            && self.pool_lookup.as_ref().is_some_and(|ticket| {
                !matches!(ticket.state(), flare_selene::pool::LookupState::Pending)
            })
        {
            self.pool_lookup_started = None;
            self.blocked = None;
        }
    }

    fn poll_restore_wait(&mut self, now: std::time::Instant) {
        if self.restore_wait.retry_at.is_some_and(|deadline| now >= deadline) {
            self.restore_wait.retry_at = None;
            self.blocked = None;
        }
    }

    fn awaits_pool(&self, now: std::time::Instant) -> bool {
        self.pool_lookup.as_ref().is_some_and(|ticket| {
            matches!(ticket.state(), flare_selene::pool::LookupState::Pending)
                && self
                    .pool_lookup_started
                    .is_some_and(|started| now.saturating_duration_since(started) < ticket.grace())
        })
    }

    fn prompt_score_range(&self, start: usize, tokens: usize) -> std::ops::Range<usize> {
        let first = (if start == 0 { 0 } else { start + 1 }).max(self.prompt_scored);
        first..(start + tokens + 1).min(self.prompt_score_end)
    }

    fn finish_cancelled(&self, carried: Carried) {
        self.outcome.record_cancelled();
        self.emit(GenerationEvent::Finished {
            prompt_tokens: carried.prompt_tokens.unwrap_or(self.prompt.tokens.len()),
            generated_tokens: carried.generated_tokens,
            reused_prompt_tokens: carried.reused_prompt_tokens.unwrap_or(0),
            reason: "stop",
            termination: crate::output::Termination::Cancelled,
            stop_sequence: None,
        });
    }

    fn notify_admission(&self, result: Result<()>) {
        if let Some(sender) = self
            .admission
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            let _ = sender.send(result);
        }
    }
    fn fail(&self, error: Error) {
        self.finish_error(error, GenerationEvent::Error);
    }
    fn reject_admission(&self, error: Error) {
        self.finish_error(error, GenerationEvent::AdmissionRejected);
    }
    fn record_cancelled(&self) {
        self.outcome.record_cancelled();
    }
    fn emit_finished(&self, event: GenerationEvent) {
        if self
            .failure
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
        {
            return;
        }
        match self.events.try_reserve() {
            Ok(permit) => {
                // Record worker completion after reserving the channel slot so
                // an event-budget overflow fails instead of marking completed,
                // and before sending so the consumer observes the settled state.
                self.outcome.record_generated();
                permit.send(event);
            }
            Err(async_mpsc::error::TrySendError::Closed(())) => {
                self.cancelled.store(true, Ordering::Release);
                // Settles `READER_DROPPED -> CANCELLED` when `defer_completion` is true
                // and preserves `READER_DROPPED -> COMPLETED` for direct `generate`/`generate_many` callers.
                self.outcome.record_generated();
            }
            Err(async_mpsc::error::TrySendError::Full(())) => {
                self.event_budget_exceeded();
            }
        }
    }
    fn event_budget_exceeded(&self) {
        // Admission budgets the complete response, so a full queue is a
        // producer invariant violation, not a slow or disconnected reader.
        self.fail(Error::execution(
            ExecutionError::Completion,
            "generation exceeded its output event budget",
        ));
        self.cancelled.store(true, Ordering::Release);
    }
    fn finish_error(&self, error: Error, event: fn(Error) -> GenerationEvent) {
        let mut failure = self.failure.lock().unwrap_or_else(|e| e.into_inner());
        if failure.is_some() {
            return;
        }
        *failure = Some(error.clone());
        self.outcome.record_failed();
        self.notify_admission(Err(error.clone()));
        if let Some(sender) = self.first_token.take() {
            let _ = sender.send(Err(error.clone()));
        }
        let _ = self.events.try_send(event(error));
    }
    #[cfg(test)]
    fn emit_token(&self, token: u32) {
        self.emit(GenerationEvent::Token(token));
    }
    fn observe_token(&self, token: u32, reused_prompt_tokens: u64) {
        let _ = self.observe_token_with(token, || Ok(reused_prompt_tokens));
    }
    fn observe_token_with(
        &self,
        token: u32,
        reused_prompt_tokens: impl FnOnce() -> Result<u64>,
    ) -> Result<()> {
        if let Some(sender) = self.first_token.take() {
            let _ = sender.send(Ok(reused_prompt_tokens()?));
        }
        if let Some(timestamps) = self.observation {
            let timestamp_ns = timestamps.then(super::observation::monotonic_ns);
            self.emit(GenerationEvent::ObservedToken {
                token,
                timestamp_ns,
            });
        }
        Ok(())
    }
    fn emit(&self, event: GenerationEvent) {
        let publishes = matches!(
            &event,
            GenerationEvent::Token(_) | GenerationEvent::LogprobToken(_) | GenerationEvent::Protocol(_)
        );
        match self.events.try_send(event) {
            Ok(()) if publishes => {
                self.publications
                    .set(self.publications.get().saturating_add(1));
            }
            Ok(()) => {}
            Err(async_mpsc::error::TrySendError::Closed(_)) => {
                self.cancelled.store(true, Ordering::Release);
            }
            Err(async_mpsc::error::TrySendError::Full(_)) => {
                self.event_budget_exceeded();
            }
        }
    }
}

struct GrammarPark {
    exact_len: usize,
    emitted: u32,
    remaining: u32,
    speculative_reasoning: bool,
    drop_reasoning: bool,
}

enum GrammarTransitionAction {
    ToggleInPlace,
    CheckpointPark { pause_for_drain: bool },
    Rollback,
}

fn decide_grammar_transition(
    live: &crate::scheduler::LiveRequest,
    skipped: u32,
    extra: u32,
    can_toggle_in_place: bool,
) -> GrammarTransitionAction {
    let can_toggle_live = skipped == 0
        && live.pending() == 0
        && extra == 0
        && live.error_code.is_none()
        && can_toggle_in_place
        && !matches!(live.phase, RequestPhase::Inbound | RequestPhase::Finishing)
        && !(live.phase == RequestPhase::Snapshot && live.terminal_snapshot.is_some());
    if can_toggle_live {
        GrammarTransitionAction::ToggleInPlace
    } else if skipped == 0 && live.error_code.is_none() && !live.deferred_prefill() {
        GrammarTransitionAction::CheckpointPark {
            pause_for_drain: live.pending() > 0,
        }
    } else {
        GrammarTransitionAction::Rollback
    }
}

fn sampling_graphs_bind_grammar_enabled(config: &ModelConfig) -> bool {
    use crate::model::contract::{GraphOperation, ValueSource};

    let mut saw_sampling = false;
    for graph in &config.contract.graphs {
        if matches!(
            graph.kind,
            GraphOperation::Prefill
                | GraphOperation::TerminalPrefill
                | GraphOperation::ScoredPrefill
                | GraphOperation::Decode
                | GraphOperation::Speculative
                | GraphOperation::Mixed
                | GraphOperation::Resume
        ) {
            saw_sampling = true;
            if !graph
                .inputs
                .iter()
                .any(|binding| binding.source == ValueSource::GrammarEnabled)
            {
                return false;
            }
        }
    }
    saw_sampling
}

struct Active<'a> {
    request: RequestHandle,
    incoming: Incoming,
    last_token: Option<u32>,
    next_image: usize,
    selected_images: Vec<crate::frontend::images::PreparedImageInput>,
    prepared_image: Option<crate::frontend::images::ProcessedImages>,
    stops: super::stops::TokenStops,
    text_stops: Option<super::stops::TextStops<'a>>,
    carried: Carried,
    checkpoint_accounting: crate::scheduler::CheckpointAccounting,
    held_logprobs: VecDeque<Option<crate::execution::TokenLogprobs>>,
    // The client decoder runs on another thread; the worker needs reasoning state at the cut.
    reasoning: Option<super::output::Decoder<'a, crate::output::OutputPipeline>>,
    pending_grammar_park: Option<GrammarPark>,
}

/// Output accounting retained across admissions.
#[derive(Clone, Copy, Default)]
struct Carried {
    prompt_tokens: Option<usize>,
    reused_prompt_tokens: Option<u64>,
    generated_tokens: u32,
    /// The request's own sampling seed, from which each continuation's seed derives.
    seed: Option<u64>,
    /// Most recent output publication time carried across preemption/readmission so
    /// readmitted streams do not inherit stale pre-generation arrival age.
    last_output_ns: Option<u64>,
}

/// The sampling seed of a preempted request's continuation after `generated` tokens.
/// Readmission restarts the device's random streams, so the continuation draws from
/// a stream that depends on the seed and the preemption point instead of repeating
/// the first one; the same preemption point gives the same continuation.
fn continuation_seed(seed: u64, generated: u32) -> u64 {
    // SplitMix64 over the seed and the generated-token count.
    let mut value = seed ^ u64::from(generated).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

/// Drops trailing generated tokens (at indices `>= prompt_tokens`) that form an
/// incomplete multi-byte UTF-8 suffix (`Utf8Error::error_len().is_none()`).
/// Valid characters—including a legitimately generated literal U+FFFD—are preserved.
fn trim_incomplete_utf8_tail(
    frontend: &crate::frontend::Frontend,
    tokens: &mut Vec<u32>,
    prompt_tokens: usize,
) {
    if tokens.len() <= prompt_tokens {
        return;
    }
    // A UTF-8 character is at most 4 bytes, so an incomplete suffix spans at most 3 bytes.
    let window_start = tokens.len().saturating_sub(8).max(prompt_tokens);
    let mut raw = Vec::new();
    let mut token_ends = Vec::with_capacity(tokens.len() - window_start);
    for &token in &tokens[window_start..] {
        let Ok(bytes) = frontend.token_bytes(token) else {
            return;
        };
        raw.extend_from_slice(bytes);
        token_ends.push(raw.len());
    }
    let mut pos = 0;
    let mut incomplete_start = None;
    while pos < raw.len() {
        match std::str::from_utf8(&raw[pos..]) {
            Ok(_) => break,
            Err(error) => {
                pos += error.valid_up_to();
                match error.error_len() {
                    Some(len) => pos += len,
                    None => {
                        incomplete_start = Some(pos);
                        break;
                    }
                }
            }
        }
    }
    if let Some(start) = incomplete_start
        && let Some(offset) = token_ends.iter().position(|&end| end > start)
    {
        tokens.truncate(window_start + offset);
    }
}

/// The output state of a preempted request whose history waits for readmission.
struct Parked<'a> {
    last_token: Option<u32>,
    stops: super::stops::TokenStops,
    text_stops: Option<super::stops::TextStops<'a>>,
    carried: Carried,
    checkpoint_accounting: crate::scheduler::CheckpointAccounting,
    held_logprobs: VecDeque<Option<crate::execution::TokenLogprobs>>,
    reasoning: Option<super::output::Decoder<'a, crate::output::OutputPipeline>>,
}

impl Active<'_> {
    fn close_reasoning(
        &mut self,
        close: u32,
        eos: &[u32],
        reused_prompt_tokens: u64,
    ) -> Result<bool> {
        if let Some(grammar) = &mut self.incoming.prompt.grammar {
            grammar.advance(close).map_err(|error| {
                Error::from(ExecutionError::Completion(Failure::caused_by(
                    format!("thinking_token_budget grammar advancement failed: {error}"),
                    error,
                )))
            })?;
        }
        self.incoming.observe_token(close, reused_prompt_tokens);
        self.last_token = Some(close);
        self.carried.generated_tokens += 1;
        self.emit_output(close, eos, None)
    }

    fn emit_output(
        &mut self,
        token: u32,
        eos: &[u32],
        logprob: Option<crate::execution::TokenLogprobs>,
    ) -> Result<bool> {
        if let Some(stops) = &mut self.text_stops {
            let silent = eos.contains(&token);
            let (pieces, matched) = if let Some(value) = logprob {
                stops.push_logprob(token, value, silent)?
            } else {
                if silent {
                    return Ok(false);
                }
                stops.push(token)?
            };
            if !pieces.is_empty() {
                self.incoming.emit(GenerationEvent::Protocol(pieces));
            }
            Ok(matched)
        } else {
            if self.incoming.prompt.logprobs {
                self.held_logprobs.push_back(logprob);
            }
            let (visible, matched) = self.stops.push(token);
            for token in visible {
                let value = self.held_logprobs.pop_front().flatten();
                self.incoming.emit(match value {
                    Some(value) => GenerationEvent::LogprobToken(value),
                    None => GenerationEvent::Token(token),
                });
            }
            Ok(matched)
        }
    }
}

/// Maximum idle intake coalescing window when `Worker` wakes from idle with a
/// request while sibling HTTP requests are still finishing tokenization/prep.
/// Ensures concurrent cold + warm arrivals enter `plan()` together so warm-tail
/// SJF schedules short warm tails ahead of multi-second cold chunks, while solo
/// requests exit in 0 ns (`frontend_preparing == 0`).
const IDLE_INTAKE_COALESCE: std::time::Duration = std::time::Duration::from_millis(5);

/// Bounded polling slice inside [`IDLE_INTAKE_COALESCE`] so an aborted sibling
/// preparation exits early without waiting the full 5 ms budget.
const IDLE_INTAKE_POLL_SLICE: std::time::Duration = std::time::Duration::from_micros(250);

/// RAII guard tracking an HTTP request currently in frontend decode/tokenization
/// before submitting to [`ModelRuntime`].
pub(super) struct FrontendPrepareGuard {
    inflight: Arc<AtomicUsize>,
}

impl Drop for FrontendPrepareGuard {
    fn drop(&mut self) {
        self.inflight.fetch_sub(1, Ordering::Release);
    }
}

fn coalesce_idle_intake<T>(
    receiver: &mpsc::Receiver<T>,
    frontend_preparing: &AtomicUsize,
    budget: std::time::Duration,
    mut on_item: impl FnMut(T),
) {
    if budget.is_zero() || frontend_preparing.load(Ordering::Acquire) == 0 {
        return;
    }
    let deadline = std::time::Instant::now() + budget;
    while frontend_preparing.load(Ordering::Acquire) > 0 {
        while let Ok(more) = receiver.try_recv() {
            on_item(more);
        }
        if frontend_preparing.load(Ordering::Acquire) == 0 {
            break;
        }
        let remaining = deadline.saturating_duration_since(std::time::Instant::now());
        if remaining.is_zero() {
            break;
        }
        match receiver.recv_timeout(remaining.min(IDLE_INTAKE_POLL_SLICE)) {
            Ok(more) => {
                on_item(more);
                while let Ok(extra) = receiver.try_recv() {
                    on_item(extra);
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    while let Ok(more) = receiver.try_recv() {
        on_item(more);
    }
}

pub struct ModelRuntime {
    sender: mpsc::SyncSender<Vec<Incoming>>,
    stop: Arc<AtomicBool>,
    healthy: Arc<AtomicBool>,
    frontend_preparing: Arc<AtomicUsize>,
    config: Arc<ModelConfig>,
    event_capacity: usize,
    capacity: Arc<tokio::sync::Semaphore>,
    thread: Mutex<Option<JoinHandle<Shutdown>>>,
    shutdown: Mutex<Option<Shutdown>>,
    finished: Arc<(Mutex<bool>, Condvar)>,
    metrics: Arc<super::metrics::Metrics>,
    input_store: Option<flare_selene::input::InputStore>,
}

fn validate_rank_process_offload(
    peers: Option<&crate::execution::RankPeers>,
    offload: Option<&crate::offload::Binding>,
) -> Result<()> {
    if let Some(crate::execution::RankPeers::Processes(streams)) = peers
        && offload.is_some_and(|binding| !binding.supports_rank_processes(streams.len()))
    {
        return Err(Error::execution(
            ExecutionError::Manifest,
            "the host prefix store requires every rank in one process",
        ));
    }
    Ok(())
}

impl ModelRuntime {
    /// # Safety
    /// The caller retains every prepared graph/context/allocation until close
    /// confirms drain, and grants this runtime exclusive graph mutation access.
    /// Startup errors do not confirm drain; retain owners conservatively on error,
    /// or use `start_retaining_drain` to inspect explicit startup drain status.
    pub unsafe fn start(
        manifest: ExecutionManifest,
        config: ModelConfig,
        queue_capacity: usize,
        event_capacity: usize,
        frontend: Arc<crate::frontend::Frontend>,
        peers: Option<crate::execution::RankPeers>,
        policy: crate::scheduler::PolicyConfig,
    ) -> Result<Self> {
        unsafe { Self::start_retaining_drain(manifest, config, queue_capacity, event_capacity, frontend, peers, policy, true) }
            .map_err(|failure| failure.message)
    }

    /// # Safety
    /// Prepared resources remain exclusive and retained until confirmed drain,
    /// including when startup returns a failure with `drained` set to false.
    pub unsafe fn start_retaining_drain(
        manifest: ExecutionManifest,
        config: ModelConfig,
        queue_capacity: usize,
        event_capacity: usize,
        frontend: Arc<crate::frontend::Frontend>,
        peers: Option<crate::execution::RankPeers>,
        policy: crate::scheduler::PolicyConfig,
        log_to_stderr: bool,
    ) -> std::result::Result<Self, super::StartFailure> {
        crate::model::catalog::validate(&config, &manifest)?;
        super::observation::initialize_clock();
        if queue_capacity == 0 || queue_capacity > 1024 || !(2..=4096).contains(&event_capacity) {
            return Err("invalid native request/event queue capacity".into());
        }
        let capacity = Arc::new(tokio::sync::Semaphore::new(
            queue_capacity + config.limits.max_active,
        ));
        let input_store = manifest
            .offload
            .as_ref()
            .and_then(|binding| binding.inputs());
        let worker_input_store = input_store.clone();
        let config = Arc::new(config);
        let (sender, receiver) = mpsc::sync_channel(queue_capacity);
        let (ready_tx, ready_rx) = mpsc::sync_channel(1);
        let stop = Arc::new(AtomicBool::new(false));
        let healthy = Arc::new(AtomicBool::new(false));
        let frontend_preparing = Arc::new(AtomicUsize::new(0));
        let worker_stop = stop.clone();
        let worker_health = healthy.clone();
        let worker_frontend_preparing = frontend_preparing.clone();
        let worker_config = config.clone();
        let finished = Arc::new((Mutex::new(false), Condvar::new()));
        let worker_finished = finished.clone();
        let mut metrics =
            super::metrics::Metrics::new(
                config.limits.pages,
                config.contract.cache.page_tokens,
                config.decode_weight_bytes,
                config.completion_token_capacity,
            );
        metrics.engram = manifest
            .engram
            .as_ref()
            .map(|binding| binding.shared.stats());
        metrics.persistent_worker = manifest
            .persistent_workers
            .first()
            .and_then(crate::execution::PersistentWorkerDescriptor::reader);
        let metrics = Arc::new(metrics);
        metrics.scheduler_trace.configure(&manifest.graphs);
        let worker_metrics = metrics.clone();
        let thread = thread::Builder::new()
            .name("flare-model".into())
            .spawn(move || {
                if let Err(error) =
                    validate_rank_process_offload(peers.as_ref(), manifest.offload.as_ref())
                {
                    let _ = ready_tx.send(Err(error.clone()));
                    return Shutdown {
                        drained: true,
                        error: Some(error),
                    };
                }
                let world_size = match &peers {
                    Some(crate::execution::RankPeers::Threads(ranks)) => ranks.len() + 1,
                    Some(crate::execution::RankPeers::Processes(peers)) => peers.len() + 1,
                    None => 1,
                };
                // Open the host prefix store before RankExecutor::new starts any
                // persistent worker graph: GPU codec initialization calls
                // cuModuleLoadData, which can deadlock in the CUDA driver while
                // a persistent worker kernel is resident.
                let worker_copy_gate = manifest
                    .offload
                    .as_ref()
                    .and_then(|binding| binding.copy_gate());
                let store = match manifest
                    .offload
                    .as_ref()
                    .and_then(|binding| {
                        let copy_gate = binding.copy_gate();
                        binding
                            .take()
                            .map(|(prepared, gpu_cubins)| (prepared, gpu_cubins, copy_gate))
                    })
                    .map(|(prepared, gpu_cubins, copy_gate)| {
                        if let Some(rank) = prepared.geometry.first() {
                            worker_metrics.codec_placement(rank.placement);
                        }
                        if let Some(warning) = prepared.intake_warning() {
                            if log_to_stderr {
                                eprintln!("warning: {warning}");
                            }
                        }
                        crate::offload::open(prepared, gpu_cubins, copy_gate)
                    })
                    .transpose()
                {
                    Ok(store) => store,
                    Err(error) => {
                        let _ = ready_tx.send(Err(error.clone()));
                        return Shutdown {
                            drained: true,
                            error: Some(error),
                        };
                    }
                };
                // SAFETY: start's caller retains all prepared resources through
                // confirmed drain. This thread exclusively owns the executor;
                // construction binds both streams to the manifest's context.
                let mut executor = match unsafe { RankExecutor::new(manifest, peers) } {
                    Ok(executor) => executor,
                    Err(error) => {
                        let mut shutdown = Shutdown {
                            drained: true,
                            error: Some(error.clone()),
                        };
                        close_store(store, &mut shutdown);
                        let _ = ready_tx.send(Err(error));
                        return shutdown;
                    }
                };
                let mut scheduler = match crate::model::scheduler_capabilities_with_manifest(
                    &worker_config, executor.manifest(),
                ).and_then(|capabilities| RequestScheduler::new(
                    worker_config.identity, worker_config.limits, capabilities,
                )) {
                    Ok(scheduler) => scheduler,
                    Err(error) => {
                        let mut shutdown = executor.close();
                        close_store(store, &mut shutdown);
                        shutdown.error.get_or_insert(error.clone());
                        let _ = ready_tx.send(Err(error));
                        return shutdown;
                    }
                };
                if let Err(error) = scheduler
                    .graph_durations(&executor.manifest().graphs)
                    .and_then(|()| scheduler.configure_policy(policy))
                    .and_then(|()| match &executor.manifest().cache {
                        Some(cache) if !cache.snapshot_pages.is_empty() => {
                            let dedicated = cache
                                .snapshot_pages
                                .iter()
                                .take_while(|r| r.start >= r.end)
                                .count();
                            scheduler.share_snapshot_pages_with_dedicated(
                                &cache.snapshot_pages,
                                dedicated,
                            )
                        }
                        _ => Ok(()),
                    })
                    .and_then(|()| match &executor.manifest().elastic {
                        Some(elastic) => scheduler.configure_elastic_bands(
                            &elastic.bands,
                            elastic.initial_active_slots,
                        ),
                        None => Ok(()),
                    })
                    .and_then(|()| scheduler.enable_speculation(&worker_config.speculative_widths))
                    .and_then(|()| {
                        scheduler.fixed_speculative_width(worker_config.speculative_fixed_width)
                    })
                    .and_then(|()| {
                        scheduler.mixed_graphs(
                            &executor
                                .manifest()
                                .graphs
                                .iter()
                                .filter(|g| g.kind == GraphKind::Mixed)
                                .map(|g| (g.batch_capacity, g.token_capacity, g.prefill_capacity))
                                .collect::<Vec<_>>(),
                        )
                    })
                    .and_then(|()| {
                        scheduler.scored_prefill_graphs(&executor.manifest().graphs.iter()
                            .filter(|g| g.kind == GraphKind::ScoredPrefill).map(|g| g.token_capacity).collect::<Vec<_>>())?;
                        scheduler.terminal_prefill_graphs(&executor.manifest().graphs.iter()
                            .filter(|g| g.kind == GraphKind::TerminalPrefill).map(|g| g.token_capacity).collect::<Vec<_>>())?;
                        scheduler.prefill_graphs(
                            &executor
                                .manifest()
                                .graphs
                                .iter()
                                .filter(|graph| graph.kind == crate::execution::GraphKind::Prefill)
                                .map(|graph| graph.token_capacity)
                                .collect::<Vec<_>>(),
                        )
                    })
                    .and_then(|()| {
                        scheduler.speculative_graphs(
                            &executor
                                .manifest()
                                .graphs
                                .iter()
                                .filter(|graph| {
                                    matches!(
                                        graph.kind,
                                        GraphKind::Speculative
                                    )
                                })
                                .map(|graph| (graph.batch_capacity, graph.token_capacity))
                                .collect::<std::collections::BTreeSet<_>>()
                                .into_iter().collect::<Vec<_>>(),
                        )
                    })
                {
                    let mut shutdown = executor.close();
                    close_store(store, &mut shutdown);
                    shutdown.error.get_or_insert(error.clone());
                    let _ = ready_tx.send(Err(error));
                    return shutdown;
                }
                let mut worker = Worker::new(
                    &worker_config,
                    &frontend,
                    &worker_stop,
                    &worker_frontend_preparing,
                    &worker_metrics,
                    scheduler,
                    receiver,
                    queue_capacity,
                );
                worker.attach_store(store);
                worker.set_copy_gate(worker_copy_gate.clone());
                worker.attach_elastic(
                    executor.manifest().elastic.as_ref(),
                    world_size,
                    worker_copy_gate,
                );
                if worker.config.contract.vision.enabled() {
                    worker.image_preparation = Some(ImagePreparation::new(worker_input_store));
                }
                worker_metrics.scheduler(worker.scheduler.stats());
                worker_health.store(true, Ordering::Release);
                let _ = ready_tx.send(Ok(()));
                let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    worker.run(&mut executor)
                }));
                worker_health.store(false, Ordering::Release);
                let error = match run {
                    Ok(Ok(())) => None,
                    Ok(Err(error)) => Some(error),
                    Err(_) => Some(Error::execution(
                        ExecutionError::Worker,
                        "native model worker panicked",
                    )),
                };
                let final_error = error.clone().unwrap_or_else(|| {
                    Error::execution(ExecutionError::Closed, "model runtime stopped")
                });
                worker.fail_all(&final_error);
                let mut shutdown = executor.close();
                worker.close_store(&mut shutdown);
                if shutdown.drained {
                    let _ = worker.scheduler.release_after_shutdown(&shutdown);
                    worker_metrics.scheduler(worker.scheduler.stats());
                }
                worker_metrics.pending.store(0, Ordering::Relaxed);
                if shutdown.error.is_none() {
                    shutdown.error = error;
                }
                *worker_finished.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
                worker_finished.1.notify_all();
                shutdown
            })
            .map_err(|error| {
                Error::Execution(ExecutionError::Worker(Failure::caused_by(
                    format!("cannot start native model thread: {error}"),
                    error,
                )))
            })?;
        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                sender,
                stop,
                healthy,
                frontend_preparing,
                config,
                event_capacity,
                input_store,
                capacity,
                thread: Mutex::new(Some(thread)),
                shutdown: Mutex::new(None),
                finished,
                metrics,
            }),
            result => {
                let shutdown = thread.join().unwrap_or_else(|_| Shutdown {
                    drained: false,
                    error: Some(Error::execution(ExecutionError::Worker, "model thread panicked before readiness")),
                });
                let message = match result {
                    Ok(Err(error)) => error,
                    Err(disconnected) => super::readiness_failure(
                        "model worker exited before readiness",
                        disconnected,
                        shutdown.error,
                    ),
                    Ok(Ok(())) => unreachable!("ready success handled above"),
                };
                Err(super::StartFailure { message, drained: shutdown.drained })
            }
        }
    }

    pub(super) fn input_store(&self) -> Option<&flare_selene::input::InputStore> {
        self.input_store.as_ref()
    }

    pub(super) fn begin_frontend_prepare(&self) -> FrontendPrepareGuard {
        self.frontend_preparing.fetch_add(1, Ordering::Release);
        FrontendPrepareGuard {
            inflight: Arc::clone(&self.frontend_preparing),
        }
    }

    #[cfg(test)]
    pub(super) fn frontend_preparing_counter(&self) -> &AtomicUsize {
        &self.frontend_preparing
    }

    pub fn healthy(&self) -> bool {
        self.healthy.load(Ordering::Acquire) && !self.stop.load(Ordering::Acquire)
    }
    pub(super) fn request_stop(&self) {
        self.stop.store(true, Ordering::Release);
    }
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }
    pub(super) fn metrics(&self) -> &super::metrics::Metrics {
        &self.metrics
    }
    pub(super) fn metrics_handle(&self) -> Arc<super::metrics::Metrics> {
        self.metrics.clone()
    }
    pub fn persistent_worker_snapshot(&self) -> Option<crate::execution::PersistentWorkerSnapshot> {
        self.metrics.persistent_worker_snapshot()
    }
    #[cfg(feature = "runtime-core")]
    pub fn attach_async_transfers(
        &self,
        channels: Vec<Arc<crate::async_transfer::AsyncTransferRuntime>>,
    ) {
        if !channels.is_empty() {
            let _ = self.metrics.async_transfers.set(channels);
        }
    }
    pub fn wait(&self, timeout: std::time::Duration) -> bool {
        let finished = self.finished.0.lock().unwrap_or_else(|e| e.into_inner());
        let _ = self
            .finished
            .1
            .wait_timeout_while(finished, timeout, |finished| !*finished);
        self.healthy()
    }
    pub fn generate(&self, prompt: Prompt) -> Result<Generation> {
        self.enqueue(prompt, None)
    }

    #[cfg(test)]
    pub(super) fn generate_observed(&self, prompt: Prompt, timestamps: bool) -> Result<Generation> {
        self.enqueue(prompt, Some(timestamps))
    }

    fn enqueue(&self, prompt: Prompt, observation: Option<bool>) -> Result<Generation> {
        self.enqueue_many(vec![prompt], observation, false)
            .map(|mut group| group.remove(0))
    }

    pub fn generate_many(&self, prompts: Vec<Prompt>) -> Result<Vec<Generation>> {
        self.enqueue_many(prompts, None, false)
    }

    pub(super) fn generate_for_output(
        &self,
        prompts: Vec<Prompt>,
        observation: Option<bool>,
    ) -> Result<Vec<Generation>> {
        self.enqueue_many(prompts, observation, true)
    }

    fn enqueue_many(
        &self,
        prompts: Vec<Prompt>,
        observation: Option<bool>,
        defer_completion: bool,
    ) -> Result<Vec<Generation>> {
        if !self.healthy() {
            return Err(Error::admission(
                AdmissionError::Unavailable,
                "prepared model runtime is unavailable",
            ));
        }
        let count = u32::try_from(prompts.len())
            .ok()
            .filter(|n| *n > 0)
            .ok_or("generation group must be nonempty and bounded")?;
        let capacity = Arc::new(
            self.capacity
                .clone()
                .try_acquire_many_owned(count)
                .map_err(|_| {
                    Error::admission(
                        AdmissionError::Capacity,
                        "native generation capacity is full",
                    )
                })?,
        );
        let mut incoming_group = Vec::with_capacity(prompts.len());
        let mut generations = Vec::with_capacity(prompts.len());
        for prompt in prompts {
            prompt
                .sampling
                .validate()
                .map_err(|error| error.admission_context(AdmissionError::Invalid))?;
            super::stops::TokenStops::new(
                prompt.stop_sequences.clone(),
                self.config.contract.vocabulary,
            )?;
            super::stops::validate_strings(
                &prompt.stop_strings,
                !prompt.stop_sequences.is_empty(),
            )?;
            crate::model::admission::validate_prompt(&self.config, &prompt)
                .map_err(|error| error.admission_context(AdmissionError::Invalid))?;
            // Tokio allocates queue blocks as events arrive, not at this capacity.
            let event_capacity =
                prompt.output_event_capacity(self.event_capacity, observation.is_some())?;
            let (events, receiver) = async_mpsc::channel(event_capacity);
            let (admission, admitted) = oneshot::channel();
            let (first_token, first_token_ready) = oneshot::channel();
            let cancelled = Arc::new(AtomicBool::new(false));
            let failure = Arc::new(Mutex::new(None));
            let outcome = RequestOutcome::new(self.metrics.clone(), defer_completion);
            let incoming = Incoming {
                _capacity: Some(capacity.clone()),
                arrival_ns: super::observation::monotonic_ns(),
                publications: Default::default(),
                prompt_score_end: if prompt.prompt_logprobs { prompt.tokens.len() } else { 0 },
                prompt_scored: 0,
                prompt,
                events,
                admission: Mutex::new(Some(admission)),
                first_token: std::cell::Cell::new(Some(first_token)),
                cancelled: cancelled.clone(),
                failure: failure.clone(),
                outcome: outcome.clone(),
                metrics: self.metrics.clone(),
                observation,
                host_lookup: true,
                readmitted: false,
                blocked: None,
                pool_lookup: None,
                pool_lookup_started: None,
                pool_lookup_reissued: false,
                host_lookup_outcome: None,
                pool_plan: None,
                restore_wait: RestoreWait::default(),
                grammar_reasoning_mode: None,
            };
            let enqueue_ns = observation
                .filter(|timestamps| *timestamps)
                .map(|_| super::observation::monotonic_ns());
            incoming_group.push(incoming);
            generations.push(Generation {
                events: receiver,
                _capacity: Some(capacity.clone()),
                admission: admitted,
                first_token: Some(first_token_ready),
                cancelled,
                failure,
                outcome,
                enqueue_ns,
            });
        }
        self.sender
            .try_send(incoming_group)
            .map_err(|error| match error {
                mpsc::TrySendError::Full(_) => {
                    Error::admission(AdmissionError::Capacity, "native request queue is full")
                }
                mpsc::TrySendError::Disconnected(_) => Error::admission(
                    AdmissionError::Unavailable,
                    "native model worker disconnected",
                ),
            })?;
        Ok(generations)
    }
    pub fn close(&self) -> Shutdown {
        // Join serialization precedes the cached result lock; request callbacks never use either.
        let mut thread = self.thread.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(shutdown) = self
            .shutdown
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
        {
            return shutdown;
        }
        self.stop.store(true, Ordering::Release);
        let shutdown = thread
            .take()
            .map(|thread| {
                thread.join().unwrap_or_else(|_| Shutdown {
                    drained: false,
                    error: Some(Error::execution(
                        ExecutionError::Worker,
                        "model thread panicked outside its drain boundary",
                    )),
                })
            })
            .unwrap_or(Shutdown {
                drained: false,
                error: Some(Error::execution(
                    ExecutionError::Closed,
                    "missing model worker shutdown state",
                )),
            });
        *self.shutdown.lock().unwrap_or_else(|e| e.into_inner()) = Some(shutdown.clone());
        shutdown
    }
}
impl Drop for ModelRuntime {
    fn drop(&mut self) {
        self.close();
    }
}

type ImagePreparationJob = (
    RequestHandle,
    crate::frontend::images::PreparedImageInput,
    Arc<AtomicBool>,
);
type ImagePreparationResult = (
    RequestHandle,
    Result<Option<crate::frontend::images::ProcessedImages>>,
);

struct ImagePreparation {
    sender: Option<mpsc::SyncSender<ImagePreparationJob>>,
    receiver: Option<mpsc::Receiver<ImagePreparationResult>>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl ImagePreparation {
    fn new(store: Option<flare_selene::input::InputStore>) -> Self {
        let (sender, jobs) = mpsc::sync_channel::<ImagePreparationJob>(1);
        let (results, receiver) = mpsc::sync_channel(1);
        let stop = Arc::new(AtomicBool::new(false));
        let worker_stop = stop.clone();
        let thread = thread::spawn(move || {
            while let Ok((handle, image, cancelled)) = jobs.recv() {
                if worker_stop.load(Ordering::Acquire) {
                    break;
                }
                let prepared = if cancelled.load(Ordering::Acquire) {
                    Ok(None)
                } else {
                    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        image.materialize_cached(store.as_ref()).map(Some)
                    })) {
                        Ok(result) => result,
                        Err(_) => Err(Error::execution(
                            ExecutionError::Worker,
                            "image preparation panicked",
                        )),
                    }
                };
                if results.send((handle, prepared)).is_err() {
                    break;
                }
            }
        });
        Self {
            sender: Some(sender),
            receiver: Some(receiver),
            stop,
            thread: Some(thread),
        }
    }
}

impl Drop for ImagePreparation {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        self.sender.take();
        self.receiver.take();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct CopyoutResources {
    completed: crate::cache::Fence,
    scheduler: crate::scheduler::SchedulerStats,
    exports: usize,
    next: Option<(usize, u32, bool)>,
}

/// Resolve maximum expert slots to refill per `execute_elastic_grow` tick when
/// active or inflight requests are present (`FLARE_ELASTIC_MAX_GROW_SLOTS_PER_TICK`).
/// Defaults to `band_quantum.max(1)` (`1` slot = <=75 ms pause on single-slot bands).
fn resolve_elastic_max_grow_slots_per_tick(band_quantum: u32) -> u32 {
    let min_step = band_quantum.max(1);
    std::env::var("FLARE_ELASTIC_MAX_GROW_SLOTS_PER_TICK")
        .ok()
        .and_then(|raw| raw.trim().parse::<u32>().ok())
        .filter(|&v| v >= 1)
        .map_or(min_step, |v| v.max(min_step))
}

/// Resolve maximum expert slots to refill per `execute_elastic_grow` tick while idle
/// (`FLARE_ELASTIC_MAX_IDLE_GROW_SLOTS_PER_TICK`).
/// Defaults to `2 * band_quantum.max(1)` (`2` bands = ~422 ms background burst on shared
/// Gen4 uplinks instead of an 8+ second full-table lockup) so arriving requests interleave
/// cleanly after at most one short burst while idle ticks smoothly refill back to `max_slots`.
fn resolve_elastic_max_idle_grow_slots_per_tick(band_quantum: u32) -> u32 {
    let min_step = band_quantum.max(1);
    let default_step = min_step.saturating_mul(2);
    std::env::var("FLARE_ELASTIC_MAX_IDLE_GROW_SLOTS_PER_TICK")
        .ok()
        .and_then(|raw| raw.trim().parse::<u32>().ok())
        .filter(|&v| v >= 1)
        .map_or(default_step, |v| v.max(min_step))
}

/// Bound contiguous drained band grow target per tick.
///
/// Caps each grow tick to `min(ready_slots, current_slots + step_cap)` (always admitting at
/// least the first drained band for forward progress):
/// - Under active or inflight traffic (`is_busy`): `step_cap = max_grow_slots_per_tick`
///   (default `1` band/tick) so decode/intake steps interleave between single-band refills.
/// - While idle (`!is_busy`): `step_cap = max_idle_grow_slots_per_tick` (default `2` bands/tick)
///   so eager H2D seeding avoids multi-second full-table lockups when a new request arrives
///   mid-grow, while still refilling smoothly back to `max_slots` across consecutive ticks.
fn bounded_elastic_grow_slots(
    current_slots: u32,
    drained_band_ends: &[u32],
    max_grow_slots_per_tick: u32,
    max_idle_grow_slots_per_tick: u32,
    is_busy: bool,
) -> u32 {
    if drained_band_ends.is_empty() {
        return current_slots;
    }
    let step_budget = if is_busy {
        max_grow_slots_per_tick.max(1)
    } else {
        max_idle_grow_slots_per_tick.max(1)
    };
    let cap = current_slots.saturating_add(step_budget);
    let mut chosen = drained_band_ends[0];
    for &end in drained_band_ends.iter().skip(1) {
        if end <= cap {
            chosen = end;
        } else {
            break;
        }
    }
    chosen
}

/// Whether `CopyEngineGate` should bound Selene offload turns to single windows so
/// host-memory KV transfers do not starve concurrent zero-copy `W_host` cold-expert reads.
///
/// Active whenever any local expert is cold (`current_slots < num_experts`) and at least
/// one request is active — regardless of `waiting_prefill_tokens`, so mixed prefill+decode
/// workloads stay protected.
fn should_enable_elastic_cold_decode_pacing(
    current_slots: u32,
    num_experts: u32,
    active_count: usize,
) -> bool {
    current_slots < num_experts && active_count > 0
}

struct ElasticRuntime {
    controller: crate::scheduler::elastic::ElasticGoodputController,
    world_size: usize,
    num_experts: u32,
    max_grow_slots_per_tick: u32,
    max_idle_grow_slots_per_tick: u32,
    copy_gate: Option<Arc<crate::offload::CopyEngineGate>>,
    /// Pending GPU slot adjustment waiting for `executor.outstanding() == 0`: `(is_shrink, target_slots)`.
    pending_transition: Option<(bool, u32)>,
    last_eval_ns: u64,
    last_store_bytes_in: u64,
}

struct Worker<'a> {
    config: &'a ModelConfig,
    frontend: &'a crate::frontend::Frontend,
    stop: &'a AtomicBool,
    frontend_preparing: &'a AtomicUsize,
    metrics: &'a super::metrics::Metrics,
    receiver: mpsc::Receiver<Vec<Incoming>>,
    scheduler: RequestScheduler,
    pending: VecDeque<Incoming>,
    /// Preempted requests, readmitted before new ones.
    parked: VecDeque<(Incoming, Parked<'a>)>,
    active: Vec<Option<Active<'a>>>,
    admissions: Vec<Option<crate::model::Admission>>,
    inputs: Option<crate::model::Inputs>,
    queue_capacity: usize,
    store: Option<Box<dyn flare_selene::HostStore>>,
    store_uses_copy_gate: bool,
    copy_gate: Option<Arc<crate::offload::CopyEngineGate>>,
    deferred_stores: Vec<(crate::cache::CheckpointId, flare_selene::StoreReason)>,
    store_progress: u64,
    deferred_copyouts: Vec<crate::cache::CheckpointId>,
    deferred_idle_stores: Vec<crate::cache::CheckpointId>,
    idle_since: Option<std::time::Instant>,
    idle_quiescence: std::time::Duration,
    copyout_resources: Option<CopyoutResources>,
    /// The checkpoint each served export pins, until its `ExportEnded`: the only
    /// place an export's pin is released.
    exports: HashMap<flare_selene::ExportId, crate::cache::CheckpointId>,
    /// Cold fallback prefill tokens per second used only when the scheduler's
    /// prepared prefill graph timings are not yet measured.
    prefill_rate: f64,
    /// Separate latency tracker for row-only host restores (`pages == 0`).
    row_restore_latency: RowRestoreLatency,
    image_preparation: Option<ImagePreparation>,
    preparing_image: Option<RequestHandle>,
    image_preparation_cursor: usize,
    elastic: Option<ElasticRuntime>,
    can_toggle_grammar_in_place: bool,
}

fn close_store(store: Option<Box<dyn flare_selene::HostStore>>, shutdown: &mut Shutdown) {
    let Some(store) = store else {
        return;
    };
    // Retain registered slabs if either drain fails, including an unwind
    // inside the store's close operation.
    let mut store = std::mem::ManuallyDrop::new(store);
    if !shutdown.drained {
        return;
    }
    shutdown.drained = false;
    match store.close() {
        Ok(()) => {
            shutdown.drained = true;
            drop(std::mem::ManuallyDrop::into_inner(store));
        }
        Err(error) => {
            shutdown.error.get_or_insert(error.into());
        }
    }
}

impl<'a> Worker<'a> {
    fn new(
        config: &'a ModelConfig,
        frontend: &'a crate::frontend::Frontend,
        stop: &'a AtomicBool,
        frontend_preparing: &'a AtomicUsize,
        metrics: &'a super::metrics::Metrics,
        scheduler: RequestScheduler,
        receiver: mpsc::Receiver<Vec<Incoming>>,
        queue_capacity: usize,
    ) -> Self {
        Self {
            config,
            frontend,
            stop,
            frontend_preparing,
            metrics,
            scheduler,
            receiver,
            queue_capacity,
            store: None,
            store_uses_copy_gate: false,
            copy_gate: None,
            deferred_stores: Vec::new(),
            store_progress: 0,
            deferred_copyouts: Vec::new(),
            deferred_idle_stores: Vec::new(),
            idle_since: None,
            idle_quiescence: IDLE_COPYOUT_QUIESCENCE,
            copyout_resources: None,
            exports: HashMap::new(),
            pending: VecDeque::with_capacity(queue_capacity),
            parked: VecDeque::new(),
            active: (0..config.limits.max_active).map(|_| None).collect(),
            admissions: (0..config.limits.max_active).map(|_| None).collect(),
            inputs: None,
            prefill_rate: flare_selene::INITIAL_PREFILL_RATE,
            row_restore_latency: RowRestoreLatency::default(),
            image_preparation: None,
            preparing_image: None,
            image_preparation_cursor: 0,
            elastic: None,
            can_toggle_grammar_in_place: config.speculative_widths.is_empty()
                || sampling_graphs_bind_grammar_enabled(config),
        }
    }

    fn run(&mut self, executor: &mut RankExecutor) -> Result<()> {
        // Input construction stays inside the worker's unwind and drain boundary.
        self.inputs = Some(crate::model::Inputs::new(self.config, executor.manifest())?);
        while !self.stop.load(Ordering::Acquire) {
            let std::ops::ControlFlow::Continue(mut progress) = self.admit()? else {
                return Ok(());
            };
            if let Some(completion) = executor.poll()? {
                let kind = executor.manifest().graphs[completion.graph_index].kind;
                self.complete(kind, completion)?;
                progress = true;
            }
            progress |= self.publish()?;
            progress |= self.service_store()?;
            let (elastic_progress, pause_plan) = self.service_elastic(executor)?;
            progress |= elastic_progress;
            if !pause_plan {
                let (step, planned) = self.plan()?;
                progress |= planned;
                if let Some(step) = step {
                    progress |= self.submit(executor, &step)?;
                }
            }
            if progress {
                self.metrics.scheduler(self.scheduler.stats());
                self.metrics
                    .pending
                    .store(self.pending.len() as u64, Ordering::Relaxed);
            }
            self.metrics.scheduler_trace.details(|| {
                use super::metrics::scheduler::{RequestDetail, SchedulerDetail};
                SchedulerDetail {
                    at_ns: super::observation::monotonic_ns(),
                    outstanding: executor.outstanding(),
                    requests: std::array::from_fn(|slot| {
                        let active = self.active.get(slot)?.as_ref()?;
                        let live = self.scheduler.request(active.request).ok()?;
                        let accounting = live.accounting();
                        Some(RequestDetail {
                            handle: live.handle,
                            phase: live.phase,
                            consumed: live.consumed_tokens,
                            prompt: live.prompt_tokens,
                            generated: live.generated_tokens,
                            last_progress_ns: accounting.last_progress_ns,
                            last_output_ns: accounting.last_output_ns,
                            published_deliveries: accounting.published_deliveries,
                        })
                    }),
                }
            });
            if !progress {
                if executor.outstanding() > 0 {
                    // A park is bounded; the yield keeps the old loop's cooperative handoff.
                    if !executor.park() {
                        std::hint::spin_loop();
                    }
                    thread::yield_now();
                } else {
                    self.scheduler.assert_idle()?;
                    let wait = self.idle_wait();
                    match self.receiver.recv_timeout(wait) {
                        Ok(request) => {
                            let idle_before = self.active.iter().all(Option::is_none)
                                && self.parked.is_empty();
                            self.enqueue(request);
                            if idle_before {
                                let mut coalesced = Vec::new();
                                coalesce_idle_intake(
                                    &self.receiver,
                                    self.frontend_preparing,
                                    IDLE_INTAKE_COALESCE,
                                    |more| coalesced.push(more),
                                );
                                for more in coalesced {
                                    self.enqueue(more);
                                }
                            }
                        }
                        Err(mpsc::RecvTimeoutError::Timeout) => {}
                        Err(mpsc::RecvTimeoutError::Disconnected) => return Ok(()),
                    }
                }
            }
        }
        Ok(())
    }

    fn idle_wait(&self) -> std::time::Duration {
        if self
            .store
            .as_ref()
            .is_some_and(|store| store.stats().inbound_in_flight > 0)
            || self.scheduler.stats().inbound_waiting > 0
        {
            return std::time::Duration::from_micros(50);
        }
        let now = std::time::Instant::now();
        if self
            .pending
            .iter()
            .any(|incoming| incoming.awaits_pool(now))
            || self
                .parked
                .iter()
                .any(|(incoming, _)| incoming.awaits_pool(now))
        {
            std::time::Duration::from_micros(100)
        } else {
            std::time::Duration::from_millis(2)
        }
    }

    fn attach_store(&mut self, store: Option<Box<dyn flare_selene::HostStore>>) {
        if store.is_some() {
            self.scheduler.enable_publications();
            self.scheduler.enable_evictions();
        }
        self.store = store;
    }

    fn set_copy_gate(&mut self, gate: Option<Arc<crate::offload::CopyEngineGate>>) {
        self.store_uses_copy_gate = gate.is_some();
        self.copy_gate = gate;
    }

    #[cfg(test)]
    fn set_store_uses_copy_gate(&mut self, gated: bool) {
        self.store_uses_copy_gate = gated;
        if !gated {
            if let Some(gate) = &self.copy_gate {
                gate.set_outbound_paused(false);
            }
            self.copy_gate = None;
        }
    }

    fn flush_deferred_idle_stores_for_shutdown(&mut self) -> Vec<crate::cache::CheckpointId> {
        let Some(store) = self.store.as_mut() else {
            self.deferred_idle_stores.clear();
            return Vec::new();
        };
        let mut pinned = Vec::new();
        let mut seen = HashSet::new();
        let mut to_flush = Vec::new();
        for publication in self.scheduler.take_publications() {
            if seen.insert(publication.id) {
                to_flush.push(publication);
            }
        }
        for id in std::mem::take(&mut self.deferred_idle_stores) {
            if seen.insert(id)
                && let Some(publication) = self.scheduler.publication(id)
            {
                to_flush.push(publication);
            }
        }
        for mut publication in to_flush {
            let c = publication.key.consumed_tokens;
            publication.prefill_saved_ns = estimated_prefill_saved_ns(
                &self.scheduler,
                c as usize,
                0,
                c,
                false,
                &[],
                &[],
                self.prefill_rate,
            );
            for evicted in self.scheduler.compacted_ancestors(publication.id) {
                store.compacted(evicted, publication.key);
            }
            if self.scheduler.pin_checkpoint(publication.id).is_err() {
                continue;
            }
            match store.store(&publication) {
                Ok(outcome) => {
                    self.metrics.host_store_outcome(outcome);
                    if outcome == flare_selene::StoreOutcome::Queued {
                        pinned.push(publication.id);
                    } else {
                        let _ = self.scheduler.unpin_checkpoint(publication.id);
                    }
                }
                Err(_) => {
                    let _ = self.scheduler.unpin_checkpoint(publication.id);
                }
            }
        }
        self.metrics.store(store.stats());
        pinned
    }

    fn attach_elastic(
        &mut self,
        manifest: Option<&crate::execution::ElasticManifest>,
        world_size: usize,
        copy_gate: Option<Arc<crate::offload::CopyEngineGate>>,
    ) {
        let Some(manifest) = manifest else {
            return;
        };
        let config = crate::scheduler::elastic::ElasticConfig::from_env();
        let controller =
            crate::scheduler::elastic::ElasticGoodputController::new(manifest, config);
        let active = controller.current_slots();
        let kv_bands = controller.kv_bands_active_for(active);
        let target = controller.last_goodput_target_slots();
        let band_quantum = manifest
            .bands
            .iter()
            .map(|b| b.slot_end.saturating_sub(b.slot_start))
            .filter(|&w| w > 0)
            .min()
            .unwrap_or(1);
        let max_grow_slots_per_tick = resolve_elastic_max_grow_slots_per_tick(band_quantum);
        let max_idle_grow_slots_per_tick =
            resolve_elastic_max_idle_grow_slots_per_tick(band_quantum);
        self.metrics.elastic_state(active, kv_bands, target);
        self.elastic = Some(ElasticRuntime {
            controller,
            world_size: world_size.max(1),
            num_experts: manifest.num_experts,
            max_grow_slots_per_tick,
            max_idle_grow_slots_per_tick,
            copy_gate,
            pending_transition: None,
            last_eval_ns: 0,
            last_store_bytes_in: 0,
        });
    }

    fn clear_blocked_incoming(&mut self) {
        for incoming in self.pending.iter_mut() {
            incoming.blocked = None;
        }
        for (incoming, _) in self.parked.iter_mut() {
            incoming.blocked = None;
        }
    }

    fn execute_elastic_shrink(
        &mut self,
        executor: &mut RankExecutor,
        elastic: &mut ElasticRuntime,
        target_slots: u32,
    ) -> Result<bool> {
        let current = elastic.controller.current_slots();
        if target_slots >= current {
            return Ok(false);
        }
        executor.shrink_expert_slots(target_slots)?;
        let band_count = self.scheduler.elastic_bands().len();
        for idx in 0..band_count {
            let band = &self.scheduler.elastic_bands()[idx];
            if band.slot_start >= target_slots {
                match band.state {
                    crate::scheduler::elastic::BandState::ExpertsOwned => {
                        self.scheduler.unlock_elastic_band(idx);
                    }
                    crate::scheduler::elastic::BandState::DrainingForExperts => {
                        self.scheduler.cancel_drain_elastic_band(idx);
                    }
                    crate::scheduler::elastic::BandState::KvOwned => {}
                }
            }
        }
        elastic.controller.set_current_slots(target_slots);
        self.clear_blocked_incoming();
        let kv_bands = elastic.controller.kv_bands_active_for(target_slots);
        self.metrics.elastic_transition(true);
        if let Some(gate) = elastic.copy_gate.as_deref() {
            let active_count = self.scheduler.active_kv_demand().0;
            gate.set_elastic_cold_decode_pacing(should_enable_elastic_cold_decode_pacing(
                target_slots,
                elastic.num_experts,
                active_count,
            ));
        }
        self.metrics.elastic_state(
            target_slots,
            kv_bands,
            elastic.controller.last_goodput_target_slots(),
        );
        Ok(true)
    }

    fn execute_elastic_grow(
        &mut self,
        executor: &mut RankExecutor,
        elastic: &mut ElasticRuntime,
        target_slots: u32,
    ) -> Result<bool> {
        let current = elastic.controller.current_slots();
        if target_slots <= current {
            return Ok(false);
        }
        // Re-verify maximal contiguous prefix of completely drained bands starting at `current`.
        let mut ready_slots = current;
        let mut ready_indices = Vec::new();
        loop {
            let next = self
                .scheduler
                .elastic_bands()
                .iter()
                .enumerate()
                .find(|(_, band)| {
                    band.slot_start == ready_slots
                        && band.slot_end <= target_slots
                        && band.state == crate::scheduler::elastic::BandState::DrainingForExperts
                })
                .map(|(idx, band)| (idx, band.slot_end));
            let Some((idx, slot_end)) = next else {
                break;
            };
            if self.scheduler.band_occupied_pages(idx) != 0 {
                break;
            }
            ready_indices.push(idx);
            ready_slots = slot_end;
        }
        if ready_slots <= current {
            return Ok(false);
        }
        for idx in ready_indices {
            self.scheduler.finish_drain_elastic_band(idx)?;
        }
        executor.grow_expert_slots(ready_slots)?;
        elastic.controller.set_current_slots(ready_slots);
        let kv_bands = elastic.controller.kv_bands_active_for(ready_slots);
        self.metrics.elastic_transition(false);
        if let Some(gate) = elastic.copy_gate.as_deref() {
            let active_count = self.scheduler.active_kv_demand().0;
            gate.set_elastic_cold_decode_pacing(should_enable_elastic_cold_decode_pacing(
                ready_slots,
                elastic.num_experts,
                active_count,
            ));
        }
        self.metrics.elastic_state(
            ready_slots,
            kv_bands,
            elastic.controller.last_goodput_target_slots(),
        );
        Ok(true)
    }

    /// Service the online goodput crossover controller and elastic VMM band state machine.
    /// Returns `(made_progress, pause_new_submissions)`.
    fn service_elastic(&mut self, executor: &mut RankExecutor) -> Result<(bool, bool)> {
        let Some(mut elastic) = self.elastic.take() else {
            return Ok((false, false));
        };
        let outcome = self.service_elastic_inner(executor, &mut elastic);
        self.elastic = Some(elastic);
        outcome
    }

    fn service_elastic_inner(
        &mut self,
        executor: &mut RankExecutor,
        elastic: &mut ElasticRuntime,
    ) -> Result<(bool, bool)> {
        use crate::scheduler::elastic::{BandState, ElasticDecision, ElasticDemand};

        // 1. Complete any pending GPU slot transition once in-flight steps drain.
        if let Some((is_shrink, target_slots)) = elastic.pending_transition {
            if executor.outstanding() > 0 {
                return Ok((false, true));
            }
            elastic.pending_transition = None;
            let moved = if is_shrink {
                self.execute_elastic_shrink(executor, elastic, target_slots)?
            } else {
                self.execute_elastic_grow(executor, elastic, target_slots)?
            };
            return Ok((moved, false));
        }

        let now_ns = super::observation::monotonic_ns();
        let has_blocked = self.pending.iter().any(|inc| inc.blocked.is_some())
            || self.parked.iter().any(|(inc, _)| inc.blocked.is_some());
        let any_draining = self
            .scheduler
            .elastic_bands()
            .iter()
            .any(|band| band.state == BandState::DrainingForExperts);
        const EVAL_INTERVAL_NS: u64 = 250_000_000; // 250 ms normal cadence; instant when blocked
        if !has_blocked
            && !any_draining
            && elastic.last_eval_ns != 0
            && now_ns.saturating_sub(elastic.last_eval_ns) < EVAL_INTERVAL_NS
        {
            return Ok((false, false));
        }
        elastic.last_eval_ns = now_ns;

        // 2. Refresh live Selene per-GPU KV bandwidth when real transfers have completed.
        if let Some(store) = self.store.as_ref() {
            let stats = store.stats();
            if stats.bytes_in > elastic.last_store_bytes_in {
                elastic.last_store_bytes_in = stats.bytes_in;
                elastic
                    .controller
                    .observe_selene_bandwidth(stats.inbound_rate / elastic.world_size as f64);
            }
        }

        // 3. Build instantaneous demand snapshot across active + queued requests.
        let (active_count, mut total_kv_tokens, mut max_request_kv_tokens, mut waiting_prefill_tokens) =
            self.scheduler.active_kv_demand();
        let mut total_concurrency = active_count;
        let page_tokens = self.config.contract.cache.page_tokens as u64;
        let max_seq = self.config.limits.max_sequence_tokens as u64;
        for incoming in self
            .pending
            .iter()
            .chain(self.parked.iter().map(|(inc, _)| inc))
        {
            total_concurrency += 1;
            let prompt_len = incoming.prompt.tokens.len() as u64;
            let req_kv = prompt_len.saturating_add(page_tokens).min(max_seq);
            total_kv_tokens = total_kv_tokens.saturating_add(req_kv);
            max_request_kv_tokens = max_request_kv_tokens.max(req_kv);
            waiting_prefill_tokens = waiting_prefill_tokens.saturating_add(prompt_len);
        }
        let decode_width = self.config.speculative_widths.last().copied().unwrap_or(1) as u64;
        let demand = ElasticDemand {
            total_concurrency,
            active_concurrency: active_count,
            max_concurrency: self.config.limits.max_active,
            total_kv_tokens,
            max_request_kv_tokens,
            waiting_prefill_tokens,
            active_decode_budget_tokens: (active_count as u64).saturating_mul(decode_width),
            mean_output_tokens_override: None,
        };

        let mut progress = false;
        let current_slots = elastic.controller.current_slots();
        if let Some(gate) = elastic.copy_gate.as_deref() {
            let cold_decode_pacing = should_enable_elastic_cold_decode_pacing(
                current_slots,
                elastic.num_experts,
                active_count,
            );
            gate.set_elastic_cold_decode_pacing(cold_decode_pacing);
        }
        let decision = elastic.controller.evaluate(&demand, now_ns);
        let goodput_target = match decision {
            ElasticDecision::Hold { goodput_target_slots }
            | ElasticDecision::Shrink { goodput_target_slots, .. }
            | ElasticDecision::Grow { goodput_target_slots, .. } => goodput_target_slots,
        };
        self.metrics.elastic_state(
            current_slots,
            elastic.controller.kv_bands_active_for(current_slots),
            goodput_target,
        );

        match decision {
            ElasticDecision::Shrink { target_slots, .. } => {
                // Cancel any active drains first so those KV pages return immediately.
                let band_count = self.scheduler.elastic_bands().len();
                for idx in 0..band_count {
                    if self.scheduler.elastic_bands()[idx].state == BandState::DrainingForExperts {
                        self.scheduler.cancel_drain_elastic_band(idx);
                        progress = true;
                    }
                }
                if progress {
                    self.clear_blocked_incoming();
                }
                if executor.outstanding() == 0 {
                    progress |= self.execute_elastic_shrink(executor, elastic, target_slots)?;
                    return Ok((progress, false));
                }
                elastic.pending_transition = Some((true, target_slots));
                return Ok((progress, true));
            }
            ElasticDecision::Grow { target_slots, .. } => {
                let band_count = self.scheduler.elastic_bands().len();
                for idx in 0..band_count {
                    let (slot_start, slot_end, state) = {
                        let b = &self.scheduler.elastic_bands()[idx];
                        (b.slot_start, b.slot_end, b.state)
                    };
                    if slot_start >= current_slots && slot_end <= target_slots {
                        if state == BandState::KvOwned {
                            self.scheduler.begin_drain_elastic_band(idx, now_ns)?;
                            progress = true;
                        }
                    } else if slot_end > target_slots && state == BandState::DrainingForExperts {
                        self.scheduler.cancel_drain_elastic_band(idx);
                        self.clear_blocked_incoming();
                        progress = true;
                    }
                }
            }
            ElasticDecision::Hold { goodput_target_slots } => {
                // If demand rose above a draining band, abort its drain immediately so KV stays responsive.
                let band_count = self.scheduler.elastic_bands().len();
                for idx in 0..band_count {
                    let (slot_end, state) = {
                        let b = &self.scheduler.elastic_bands()[idx];
                        (b.slot_end, b.state)
                    };
                    if state == BandState::DrainingForExperts && slot_end > goodput_target_slots {
                        self.scheduler.cancel_drain_elastic_band(idx);
                        self.clear_blocked_incoming();
                        progress = true;
                    }
                }
            }
        }

        // 4. Advance any active band drains in contiguous reclaim order (lowest `slot_start` /
        // highest `kv_pages` first): relocate warm cached + active KV pages via GPU DtoD copy
        // before falling back to cache eviction or straggler preemption.
        let band_count = self.scheduler.elastic_bands().len();
        for idx in (0..band_count).rev() {
            if self.scheduler.elastic_bands()[idx].state != BandState::DrainingForExperts {
                continue;
            }
            let plan = self.scheduler.plan_relocate_elastic_band(idx)?;
            if !plan.is_empty() {
                if executor.outstanding() > 0 {
                    // Pause new submissions so in-flight GPU steps drain (~15 ms) before DtoD copy.
                    return Ok((progress, true));
                }
                if !plan.copies.is_empty() {
                    executor.relocate_kv_pages(&plan.copies)?;
                }
                let copied = plan.relocated_pages() as u64;
                let affected_slots = self.scheduler.commit_relocate_elastic_band(plan)?;
                if let Some(inputs) = self.inputs.as_mut() {
                    for slot in affected_slots {
                        inputs.invalidate_page_table_slot(slot);
                    }
                }
                if copied > 0 {
                    self.metrics.elastic_relocated_kv_pages(copied);
                }
                progress = true;
            } else if executor.outstanding() > 0
                && self.scheduler.band_has_inflight_relocatable(idx)
            {
                // Under 2-deep pipelining an actively decoding request may always have `pending > 0`;
                // briefly pause new submissions so its in-flight frames finish and its pages can
                // relocate without preemption.
                return Ok((progress, true));
            }
            // Fall back to evicting unpinned cached checkpoints ONLY when the band still holds
            // pages AND lower free pages are exhausted (cannot relocate without freeing space).
            let band_start = self.scheduler.elastic_bands()[idx].kv_pages.start;
            if self.scheduler.band_occupied_pages(idx) > 0
                && !self.scheduler.has_free_page_below(band_start)
            {
                let (evicted, swapped_slots) = self.scheduler.evict_band_cache_pages(idx)?;
                if let Some(inputs) = self.inputs.as_mut() {
                    for slot in swapped_slots {
                        inputs.invalidate_page_table_slot(slot);
                    }
                }
                if evicted > 0 {
                    progress = true;
                }
            }
        }
        // Reclaim contiguously upward starting from `current_slots` (Band 0 -> Band 1 -> ...).
        let mut scan_slots = current_slots;
        let mut drained_band_ends = Vec::new();
        let mut blocking_band: Option<(usize, usize)> = None;
        loop {
            let next = self
                .scheduler
                .elastic_bands()
                .iter()
                .enumerate()
                .find(|(_, band)| {
                    band.slot_start == scan_slots
                        && band.state == BandState::DrainingForExperts
                })
                .map(|(idx, band)| (idx, band.slot_end));
            let Some((idx, slot_end)) = next else {
                break;
            };
            let occupied = self.scheduler.band_occupied_pages(idx);
            if occupied == 0 {
                drained_band_ends.push(slot_end);
                scan_slots = slot_end;
            } else {
                blocking_band = Some((idx, occupied));
                break;
            }
        }
        let is_busy = active_count > 0
            || !self.pending.is_empty()
            || !self.parked.is_empty()
            || self.frontend_preparing.load(Ordering::Acquire) > 0;
        let ready_slots = bounded_elastic_grow_slots(
            current_slots,
            &drained_band_ends,
            elastic.max_grow_slots_per_tick,
            elastic.max_idle_grow_slots_per_tick,
            is_busy,
        );
        if ready_slots > current_slots {
            if executor.outstanding() == 0 {
                progress |= self.execute_elastic_grow(executor, elastic, ready_slots)?;
                return Ok((progress, false));
            }
            elastic.pending_transition = Some((false, ready_slots));
            return Ok((progress, true));
        }
        if let Some((idx, occupied)) = blocking_band {
            let total = self.scheduler.band_total_pages(idx);
            let draining_since = self.scheduler.elastic_bands()[idx]
                .draining_since_ns
                .unwrap_or(now_ns);
            let lower_free = self.scheduler.free_page_count();
            if total > 0
                && occupied.saturating_mul(20) < total
                && lower_free >= occupied
                && now_ns.saturating_sub(draining_since) >= elastic.controller.straggler_hold_ns()
                && self.scheduler.evict_straggler_requests_in_band(idx)? > 0
            {
                progress = true;
            }
        }
        Ok((progress, false))
    }

    /// Queue arriving requests, starting each one's pool lookup so its answer is
    /// ready by admission.
    fn enqueue(&mut self, mut requests: Vec<Incoming>) {
        self.begin_pool_lookups(&mut requests);
        self.pending.extend(requests);
    }

    /// Starts a pool lookup for each request that will consult the store. Nothing
    /// is built unless the store shares prefixes.
    fn begin_pool_lookups(&mut self, requests: &mut [Incoming]) {
        let Some(store) = self.store.as_mut().filter(|store| store.pooled()) else {
            return;
        };
        for incoming in requests {
            begin_pool_lookup(&mut self.scheduler, store.as_mut(), incoming);
        }
    }

    fn close_store(&mut self, shutdown: &mut Shutdown) {
        if let Some(gate) = &self.copy_gate {
            gate.set_outbound_paused(false);
        }
        let shutdown_pinned = if shutdown.drained && !self.deferred_idle_stores.is_empty() {
            self.flush_deferred_idle_stores_for_shutdown()
        } else {
            Vec::new()
        };
        close_store(self.store.take(), shutdown);
        if shutdown.drained {
            for id in shutdown_pinned {
                let _ = self.scheduler.unpin_checkpoint(id);
            }
        }
    }

    fn clear_active_slot(&mut self, slot: usize) -> Option<Active<'a>> {
        clear_active_entry(
            &mut self.active,
            &mut self.admissions,
            &mut self.preparing_image,
            slot,
        )
    }

    fn complete_image_preparation(&mut self) -> Result<bool> {
        let mut progress = false;
        loop {
            let Some(worker) = self.image_preparation.as_ref() else {
                break;
            };
            let result = match worker.receiver.as_ref().unwrap().try_recv() {
                Ok(result) => result,
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    return Err("image preparation worker disconnected".into());
                }
            };
            let (handle, prepared) = result;
            let slot = handle.slot as usize;
            let Some(active) = self.active[slot]
                .as_mut()
                .filter(|active| active.request == handle)
            else {
                if self.preparing_image == Some(handle) {
                    self.preparing_image = None;
                }
                continue;
            };
            match prepared {
                Ok(Some(images)) => {
                    active.prepared_image = Some(images);
                    self.scheduler.conditioned_inputs_ready(handle, true)?;
                }
                Ok(None) => {
                    self.preparing_image = None;
                }
                Err(error) => {
                    self.preparing_image = None;
                    self.scheduler.cancel(handle)?;
                    let active = self.clear_active_slot(slot).unwrap();
                    active.incoming.fail(error);
                }
            }
            progress = true;
        }
        Ok(progress)
    }

    fn admit(&mut self) -> Result<std::ops::ControlFlow<(), bool>> {
        self.scheduler
            .advance_to(super::observation::monotonic_ns())?;
        let mut progress = self.complete_image_preparation()?;
        self.pending.retain(|request| {
            let cancelled = request.cancelled.load(Ordering::Acquire);
            if cancelled {
                request.record_cancelled();
                progress = true;
            }
            !cancelled
        });
        while self.pending.len() < self.queue_capacity {
            match self.receiver.try_recv() {
                Ok(request) => {
                    self.enqueue(request);
                    progress = true;
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    return Ok(std::ops::ControlFlow::Break(()));
                }
            }
        }
        self.parked.retain(|(incoming, parked)| {
            let cancelled = incoming.cancelled.load(Ordering::Acquire);
            if cancelled {
                incoming.finish_cancelled(parked.carried);
                progress = true;
            }
            !cancelled
        });
        for slot in 0..self.active.len() {
            if self.active[slot]
                .as_ref()
                .is_some_and(|a| a.incoming.cancelled.load(Ordering::Acquire))
            {
                let active = self.clear_active_slot(slot).unwrap();
                let live = self.scheduler.request(active.request)?;
                let generated = active
                    .pending_grammar_park
                    .as_ref()
                    .map_or(live.generated_tokens, |park| park.emitted);
                active.incoming.finish_cancelled(Carried {
                    prompt_tokens: Some(active.carried.prompt_tokens.unwrap_or(live.prompt_tokens)),
                    generated_tokens: active.carried.generated_tokens + generated,
                    reused_prompt_tokens: Some(active.carried.reused_prompt_tokens.unwrap_or(live.reused_prompt_tokens())),
                    ..active.carried
                });
                self.scheduler.cancel(active.request)?;
                progress = true;
            }
        }
        while self.scheduler.has_available_slot() {
            let now = std::time::Instant::now();
            for incoming in self.pending.iter_mut().chain(self.parked.iter_mut().map(|(incoming, _)| incoming)) {
                if incoming.pool_plan.is_none()
                    && let Some(store) = self.store.as_mut().filter(|store| store.pooled())
                {
                    begin_pool_lookup(&mut self.scheduler, store.as_mut(), incoming);
                }
                incoming.poll_pool_lookup();
                incoming.poll_restore_wait(now);
            }
            // Full scheduler stats would scan every cached checkpoint on each pass.
            let resources = (
                self.scheduler.completed(),
                self.scheduler.free_page_count(),
                self.scheduler.free_snapshot_count(),
                self.scheduler.free_slot_count(),
            );
            let now = std::time::Instant::now();
            let eligible = |incoming: &Incoming| {
                incoming.blocked != Some(resources) && !incoming.awaits_pool(now)
            };
            let parked = self
                .parked
                .iter()
                .position(|(incoming, _)| eligible(incoming));
            let (mut incoming, parked, position) = match parked {
                Some(index) => {
                    let (incoming, parked) = self.parked.remove(index).unwrap();
                    (incoming, Some(parked), index)
                }
                None => {
                    let Some(index) = self.pending.iter().position(eligible) else {
                        break;
                    };
                    (self.pending.remove(index).unwrap(), None, index)
                }
            };
            if incoming.cancelled.load(Ordering::Acquire) {
                if let Some(parked) = &parked {
                    incoming.finish_cancelled(parked.carried);
                } else {
                    incoming.record_cancelled();
                }
                continue;
            }
            if incoming.prompt.logprobs && self.config.max_top_logprobs == 0 {
                incoming.reject_admission("logprobs are not available in this model core".into());
                continue;
            }
            let plan_refreshed = if let Some(store) =
                self.store.as_mut().filter(|store| store.pooled())
            {
                begin_pool_lookup(&mut self.scheduler, store.as_mut(), &mut incoming)
            } else {
                false
            };
            if incoming.awaits_pool(std::time::Instant::now()) {
                match parked {
                    Some(parked) => self.parked.insert(position, (incoming, parked)),
                    None => self.pending.insert(position, incoming),
                }
                continue;
            }
            let pending_pool_answer = incoming.pool_lookup.as_ref().is_some_and(|ticket| {
                matches!(ticket.state(), flare_selene::pool::LookupState::Pending)
            });
            let checkpoint_accounting = parked.as_ref().map(|parked| parked.checkpoint_accounting.clone());
            let speculative = !self.config.speculative_widths.is_empty();
            let spec = incoming.spec(speculative);
            let unmasked_reasoning = incoming.speculative_grammar_reasoning();
            let grammar_mask_active = incoming.prompt.grammar.is_some() && !unmasked_reasoning;
            // Non-speculative cores do not gate verification width on `grammar_enabled`, so
            // initializing `grammar_enabled = 1` with a cached all-ones mask allows in-place
            // mask toggling at `</think>` and reasoning re-entry without re-running `Restore`.
            let device_grammar_enabled =
                incoming.prompt.grammar.is_some() && (!unmasked_reasoning || !speculative);
            self.scheduler
                .advance_to(super::observation::monotonic_ns())?;
            let admission = if let Some(store) =
                self.store.as_mut().filter(|_| incoming.host_lookup && !spec.prompt_logprobs)
            {
                admit_with_host_store(
                    &mut self.scheduler,
                    store.as_mut(),
                    HostAdmissionProbe {
                        spec,
                        prefill_spans: &incoming.prompt.data.spans,
                        conditioned_images: &incoming.prompt.conditioned_inputs,
                        core_parameters: &incoming.prompt.core_parameters,
                        pool_lookup: incoming.pool_lookup.as_ref(),
                        queued_plan: incoming.pool_plan.as_ref(),
                        plan_refreshed,
                        accounting: checkpoint_accounting,
                    },
                    self.prefill_rate,
                    &mut self.row_restore_latency,
                    self.metrics,
                    &mut incoming.restore_wait,
                )
                .map(|(handle, outcome)| {
                    if outcome.is_some() {
                        incoming.host_lookup_outcome = outcome;
                    }
                    handle
                })
            } else {
                admit_with_checkpoint_accounting(
                    &mut self.scheduler,
                    spec,
                    &incoming.prompt.core_parameters,
                    checkpoint_accounting,
                )
            };
            let handle = match admission {
                Ok(handle) => handle,
                // Pages are short: wait for running requests to finish or yield theirs.
                Err(Error::Admission(AdmissionError::Capacity(_))) => {
                    incoming.blocked = Some(resources);
                    match parked {
                        Some(parked) => self.parked.insert(position, (incoming, parked)),
                        None => self.pending.insert(position, incoming),
                    }
                    continue;
                }
                Err(error) => {
                    incoming.reject_admission(error);
                    continue;
                }
            };
            incoming.blocked = None;
            self.scheduler.set_arrival(
                handle,
                incoming.arrival_ns,
                parked.as_ref().and_then(|parked| parked.carried.last_output_ns),
            )?;
            let slot = handle.slot as usize;
            if let Err(error) = self
                .scheduler
                .set_prefill_spans(handle, &incoming.prompt.data.spans)
            {
                self.scheduler.cancel(handle)?;
                incoming.fail(error);
                continue;
            }
            let consumed = self.scheduler.request(handle)?.consumed_tokens as usize;
            for image in incoming
                .prompt
                .conditioned_inputs
                .iter()
                .filter(|image| image.token_span.end <= consumed)
            {
                image.release_decoded();
            }
            let selected_images: Vec<_> = incoming
                .prompt
                .conditioned_inputs
                .iter()
                .filter(|input| input.token_span.end > consumed)
                .cloned()
                .collect();
            let inputs = conditioned_inputs_from_images(&selected_images);
            if let Err(error) = self.scheduler.set_conditioned_inputs(handle, &inputs) {
                self.scheduler.cancel(handle)?;
                if matches!(error, Error::Admission(AdmissionError::Capacity(_))) {
                    incoming.blocked = Some(resources);
                    match parked {
                        Some(parked) => self.parked.insert(position, (incoming, parked)),
                        None => self.pending.insert(position, incoming),
                    }
                } else {
                    incoming.fail(error);
                }
                continue;
            }
            let initial_prompt_tokens = parked
                .as_ref()
                .and_then(|parked| parked.carried.prompt_tokens)
                .unwrap_or(incoming.prompt.tokens.len());
            let request_admission = match crate::model::Admission::from_continuation(
                self.config,
                handle,
                &incoming.prompt,
                initial_prompt_tokens,
                incoming.prompt.ignore_eos,
                grammar_mask_active,
                device_grammar_enabled,
            ) {
                Ok(admission) => admission,
                Err(error) => {
                    self.scheduler.cancel(handle)?;
                    incoming.fail(error);
                    progress = true;
                    continue;
                }
            };
            let parked = match parked {
                Some(parked) => parked,
                None => {
                    let stops = match super::stops::TokenStops::new(
                        incoming.prompt.stop_sequences.clone(),
                        self.config.contract.vocabulary,
                    ) {
                        Ok(stops) => stops,
                        Err(error) => {
                            self.scheduler.cancel(handle)?;
                            incoming.fail(error);
                            progress = true;
                            continue;
                        }
                    };
                    let text_stops = if incoming.prompt.stop_strings.is_empty() {
                        None
                    } else {
                        match super::stops::TextStops::new(
                            self.frontend,
                            incoming.prompt.stop_strings.clone(),
                        ) {
                            Ok(mut stops) => {
                                if incoming.prompt.logprobs {
                                    stops.track(self.frontend);
                                }
                                Some(stops)
                            }
                            Err(error) => {
                                self.scheduler.cancel(handle)?;
                                incoming.fail(error);
                                progress = true;
                                continue;
                            }
                        }
                    };
                    Parked {
                        stops,
                        text_stops,
                        last_token: None,
                        carried: Carried::default(),
                        checkpoint_accounting: Default::default(),
                        reasoning: incoming
                            .prompt
                            .reasoning_cut
                            .as_mut()
                            .map(|cut| {
                                super::output::Decoder::new(
                                    self.frontend,
                                    &self.config.eos_token_ids,
                                    cut.output
                                        .take()
                                        .or_else(|| incoming.prompt.grammar_reasoning.clone()),
                                )
                            })
                            .or_else(|| {
                                incoming.prompt.grammar_reasoning.as_ref().map(|output| {
                                    super::output::Decoder::new(
                                        self.frontend,
                                        &self.config.eos_token_ids,
                                        Some(output.clone()),
                                    )
                                })
                            }),
                        held_logprobs: VecDeque::new(),
                    }
                }
            };
            self.admissions[slot] = Some(request_admission);
            if !incoming.readmitted {
                self.metrics.admitted.fetch_add(1, Ordering::Relaxed);
            }
            if !pending_pool_answer {
                incoming.clear_pool_lookup();
            }
            incoming.restore_wait = RestoreWait::default();
            incoming.notify_admission(Ok(()));
            self.active[slot] = Some(Active {
                request: handle,
                stops: parked.stops,
                text_stops: parked.text_stops,
                incoming,
                last_token: parked.last_token,
                next_image: 0,
                selected_images,
                prepared_image: None,
                carried: parked.carried,
                checkpoint_accounting: self.scheduler.request(handle)?.checkpoint_accounting(),
                held_logprobs: parked.held_logprobs,
                reasoning: parked.reasoning,
                pending_grammar_park: None,
            });
            progress = true;
        }
        if self.preparing_image.is_none() {
            if let Some(preparation) = &self.image_preparation {
                for offset in 0..self.active.len() {
                    let slot = (self.image_preparation_cursor + offset) % self.active.len();
                    let Some(active) = &self.active[slot] else {
                        continue;
                    };
                    if self.scheduler.request(active.request)?.phase == RequestPhase::Inbound {
                        continue;
                    }
                    if active.next_image
                        >= self
                            .scheduler
                            .request(active.request)?
                            .conditioned_input_end()
                    {
                        continue;
                    }
                    let Some(image) = active.selected_images.get(active.next_image) else {
                        continue;
                    };
                    let job = (
                        active.request,
                        image.clone(),
                        active.incoming.cancelled.clone(),
                    );
                    match preparation.sender.as_ref().unwrap().try_send(job) {
                        Ok(()) => {
                            self.preparing_image = Some(active.request);
                            self.image_preparation_cursor = (slot + 1) % self.active.len();
                            progress = true;
                            break;
                        }
                        Err(mpsc::TrySendError::Full(_)) => break,
                        Err(mpsc::TrySendError::Disconnected(_)) => {
                            return Err("image preparation worker disconnected".into());
                        }
                    }
                }
            }
        }
        Ok(std::ops::ControlFlow::Continue(progress))
    }

    fn complete(
        &mut self,
        kind: GraphKind,
        mut completion: crate::execution::FrameCompletion,
    ) -> Result<()> {
        let completed_at_ns = super::observation::monotonic_ns();
        self.scheduler.advance_to(completed_at_ns)?;
        let measured_step = self.scheduler.submitted_step(completion.fence)?.clone();
        let selection = self.scheduler.submitted_timing(completion.fence)?;
        if measured_step.kind != kind {
            return Err("completion graph kind differs from submitted step".into());
        }
        for (row, lane) in measured_step.lanes.iter().enumerate() {
            let record = &completion.records[lane.request.slot as usize];
            if record.status != 0 {
                crate::model::validate_completion(
                    self.config,
                    self.inputs
                        .as_ref()
                        .unwrap()
                        .completion_contract(&measured_step)?,
                    measured_step.lane_kind(row),
                    record,
                )?;
            }
        }
        let mut prefill = 0;
        let mut accepted = 0;
        let mut draft_rounds = 0;
        let mut verification_drafts = 0;
        let mut verification_rounds = 0;
        if matches!(
            kind,
            GraphKind::Prefill
                | GraphKind::TerminalPrefill
                | GraphKind::ScoredPrefill
                | GraphKind::Decode
                | GraphKind::Speculative
                | GraphKind::Mixed
        ) {
            let step = self.scheduler.submitted_step(completion.fence)?;
            for (row, lane) in step.lanes.iter().enumerate() {
                let kind = step.lane_kind(row);
                let Ok(live) = self.scheduler.request(lane.request) else {
                    continue;
                };
                let record = &completion.records[lane.request.slot as usize];
                if !matches!(record.status, 1 | 2) {
                    continue;
                }
                if kind.is_prefill() {
                    prefill += (record.consumed_tokens.max(0) as u64)
                        .saturating_sub(live.consumed_tokens)
                        .min(lane.tokens as u64);
                } else if record.generated_tokens > live.generated_tokens as i64 {
                    verification_rounds += 1;
                    if let Some(vector) = record.vector.as_ref() {
                        let offered =
                            (vector.offered_drafts as usize).min(lane.tokens.saturating_sub(1));
                        verification_drafts += offered as u64;
                        if offered > 0 {
                            accepted += (vector.accepted_drafts as usize).min(offered) as u64;
                            draft_rounds += 1;
                        }
                    }
                }
            }
        }
        let generated = if let Some(confidence) = completion.proposal_confidence.as_ref() {
            self.scheduler.complete_packed_round_with_survival(
                completion.fence, &completion.records, completion.timing,
                &confidence[..measured_step.batch_capacity],
                completion.speculative_survival.as_ref().map(|rows| rows.as_slice()),
            )?
        } else {
            self.scheduler.complete_with_survival(
                completion.fence, &completion.records, completion.timing,
                completion.speculative_survival.as_ref().map(|rows| rows.as_slice()),
            )?
        };
        self.metrics
            .progress(prefill, generated.len(), accepted, draft_rounds,
                verification_drafts, verification_rounds);
        if let Some(elastic) = self.elastic.as_mut()
            && let Some(step_ns) = crate::scheduler::observed_duration_ns(completion.timing)
            && step_ns > 0
        {
            let secs = step_ns as f64 * 1e-9;
            let active_slots = elastic.controller.current_slots();
            if prefill > 0 && generated.is_empty() {
                elastic
                    .controller
                    .observe_prefill(active_slots, prefill as f64 / secs);
            } else if !generated.is_empty() && prefill == 0 {
                elastic.controller.observe_decode(
                    active_slots,
                    measured_step.lanes.len(),
                    generated.len() as f64 / secs,
                );
            }
        }
        self.metrics.replay_completed(completed_at_ns, completion.timing, prefill);
        if prefill > 0 && self.store.is_some() {
            self.observe_prefill_rate(&measured_step, prefill, completion.timing);
        }
        self.metrics.scheduler_trace.completed(
            super::observation::monotonic_ns(),
            completion.fence,
            completion.graph_index,
            &measured_step,
            completion.timing,
            selection,
            if matches!(selection.origin, crate::scheduler::TimingOrigin::Acceptance) {
                self.scheduler.acceptance_credit_ns()
            } else { self.scheduler.refresh_credit_ns() },
        );
        if kind == GraphKind::Speculative {
            self.metrics.speculative_completed(
                measured_step.batch_capacity, measured_step.token_capacity,
                measured_step.draft_tokens,
                completion.timing.gpu_ns.into_iter().flatten().max().unwrap_or(0),
                &completion.records,
            );
        }
        if kind == GraphKind::ScoredPrefill {
            let lane = &measured_step.lanes[0];
            let slot = lane.request.slot as usize;
            if completion.records[slot].status != 3
                && let Some(request) = self.active[slot].as_mut().filter(|r| r.request == lane.request)
            {
                let prompt = &request.incoming.prompt;
                let range = request.incoming.prompt_score_range(lane.start_position as usize, lane.tokens);
                let (first, end) = (range.start, range.end);
                let payload = completion.prompt_logprobs.as_ref().ok_or("scored prefill lacks results")?;
                let values = (first..end).map(|position| {
                    if position == 0 || prompt.data.is_image_position(position) {
                        return Ok(None);
                    }
                    let value = payload.get(position - lane.start_position as usize - 1)
                        .and_then(Option::as_ref).ok_or("scored prefill omitted a prompt token")?;
                    if value.value.token != prompt.tokens[position] || value.rank as usize > self.config.contract.vocabulary
                        || value.value.top.iter().any(|(t, _)| *t as usize >= self.config.contract.vocabulary) {
                        return Err(crate::Error::from("scored prefill returned an invalid token or rank"));
                    }
                    Ok(Some(value.clone()))
                }).collect::<Result<Vec<_>>>()?;
                if first < end {
                    request.incoming.prompt_scored = end;
                    request.incoming.emit(GenerationEvent::PromptLogprobs {
                        start: first, tokens: prompt.tokens[first..end].to_vec(), values,
                    });
                }
            }
        }
        let mut burst_counts = [0u32; crate::execution::REQUEST_LANES];
        for token in &generated {
            burst_counts[token.request.slot as usize] += 1;
        }
        let mut stopped = Vec::new();
        let mut transitions: Vec<(usize, RequestHandle, GrammarPark)> = Vec::new();
        let mut checkpoint_parks: Vec<(usize, RequestHandle, GrammarPark, bool)> = Vec::new();
        let speculative = !self.config.speculative_widths.is_empty();
        let can_toggle_in_place = self.can_toggle_grammar_in_place;
        let mut positions = [0usize; crate::execution::REQUEST_LANES];
        for token in generated {
            let slot = token.request.slot as usize;
            let position = positions[slot];
            positions[slot] += 1;
            if stopped.contains(&token.request)
                || transitions.iter().any(|(_, h, _)| *h == token.request)
                || checkpoint_parks.iter().any(|(_, h, _, _)| *h == token.request)
            {
                continue;
            }
            if let Some(request) = self.active[slot]
                .as_mut()
                .filter(|a| a.request == token.request)
            {
                if request.pending_grammar_park.is_some() {
                    continue;
                }
                let speculative_grammar = request.incoming.speculative_grammar_reasoning();
                if speculative_grammar {
                    let allowed = match request
                        .incoming
                        .prompt
                        .grammar
                        .as_mut()
                        .unwrap()
                        .try_advance_unmasked(token.token)
                    {
                        Ok(allowed) => allowed,
                        Err(error) => {
                            request.incoming.fail(
                                ExecutionError::Completion(Failure::caused_by(
                                    format!("grammar advancement failed: {error}"),
                                    error,
                                ))
                                .into(),
                            );
                            stopped.push(token.request);
                            continue;
                        }
                    };
                    if !allowed {
                        if let Err(error) = request
                            .incoming
                            .prompt
                            .grammar
                            .as_mut()
                            .unwrap()
                            .sync_mask()
                        {
                            request.incoming.fail(
                                ExecutionError::Completion(Failure::caused_by(
                                    format!("grammar advancement failed: {error}"),
                                    error,
                                ))
                                .into(),
                            );
                            stopped.push(token.request);
                            continue;
                        }
                        let live = self.scheduler.request(token.request)?;
                        let skipped = burst_counts[slot].saturating_sub(position as u32);
                        let emitted = live.generated_tokens.saturating_sub(skipped);
                        let remaining = request.incoming.prompt.max_new_tokens.saturating_sub(emitted);
                        let exact_len = live.prompt_tokens + emitted as usize;
                        if remaining > 0 && exact_len < self.config.limits.max_sequence_tokens {
                            transitions.push((
                                slot,
                                token.request,
                                GrammarPark {
                                    exact_len,
                                    emitted,
                                    remaining,
                                    speculative_reasoning: false,
                                    drop_reasoning: false,
                                },
                            ));
                        } else {
                            request.incoming.fail(Error::execution(
                                ExecutionError::Completion,
                                "grammar rejected token with no remaining output capacity",
                            ));
                            stopped.push(token.request);
                        }
                        continue;
                    }
                }
                request.incoming.observe_token_with(token.token, || {
                    Ok(match request.carried.reused_prompt_tokens {
                        Some(reused) => reused,
                        None => self.scheduler.request(token.request)?.reused_prompt_tokens(),
                    })
                })?;
                request.last_token = Some(token.token);
                let was_open = request
                    .reasoning
                    .as_ref()
                    .is_some_and(|reasoning| reasoning.reasoning_open());
                if let Some(reasoning) = &mut request.reasoning {
                    if let Err(error) = reasoning.push(token.token) {
                        // The budget tracker surfaces errors the client decoder would also report.
                        request.incoming.fail(error);
                        stopped.push(token.request);
                        continue;
                    }
                }
                let is_open = request
                    .reasoning
                    .as_ref()
                    .is_some_and(|reasoning| reasoning.reasoning_open());
                if !speculative_grammar
                    && let Some(grammar) = &mut request.incoming.prompt.grammar
                {
                    if let Err(error) = grammar.advance(token.token) {
                        request.incoming.fail(
                            ExecutionError::Completion(Failure::caused_by(
                                format!("grammar advancement failed: {error}"),
                                error,
                            ))
                            .into(),
                        );
                        stopped.push(token.request);
                        continue;
                    }
                    self.admissions[slot]
                        .as_mut()
                        .unwrap()
                        .grammar_updated(grammar.mask());
                }
                let before = request.incoming.publications.get();
                let terminating_eos = !request.incoming.prompt.ignore_eos
                    && self.config.eos_token_ids.contains(&token.token);
                let logprob = if request.incoming.prompt.logprobs && !terminating_eos {
                    match completion.logprobs.as_mut().and_then(|v| v[slot][position].take()) {
                        Some(value) if value.token == token.token
                            && value.top.iter().all(|(id, _)| (*id as usize) < self.config.contract.vocabulary) => Some(value),
                        _ => {
                            request.incoming.fail(Error::execution(
                                ExecutionError::Completion,
                                "generated token is missing its raw logprob record",
                            ));
                            stopped.push(token.request);
                            continue;
                        }
                    }
                } else {
                    None
                };
                let stop = match request.emit_output(token.token, &self.config.eos_token_ids, logprob) {
                    Ok(matched) => matched,
                    Err(error) => {
                        request.incoming.fail(error);
                        stopped.push(token.request);
                        continue;
                    }
                };
                if request.incoming.publications.get() != before {
                    self.scheduler
                        .advance_to(super::observation::monotonic_ns())?;
                    self.scheduler
                        .published_output(token.request, completion.fence)?;
                }
                if stop {
                    let live = self.scheduler.request(token.request)?;
                    let skipped = burst_counts[slot].saturating_sub(positions[slot] as u32);
                    let finished_generated = request.carried.generated_tokens
                        + live.generated_tokens.saturating_sub(skipped);
                    if let Some(elastic) = self.elastic.as_mut() {
                        elastic.controller.observe_output_tokens(finished_generated);
                    }
                    request
                        .incoming
                        .emit_finished(GenerationEvent::Finished {
                            prompt_tokens: request
                                .carried
                                .prompt_tokens
                                .unwrap_or(live.prompt_tokens),
                            generated_tokens: finished_generated,
                            reused_prompt_tokens: request
                                .carried
                                .reused_prompt_tokens
                                .unwrap_or(live.reused_prompt_tokens()),
                            reason: "stop",
                            termination: crate::output::Termination::UserStop,
                            stop_sequence: request
                                .text_stops
                                .as_ref()
                                .and_then(|s| s.matched().map(str::to_owned)),
                        });
                    stopped.push(token.request);
                } else if speculative_grammar && !is_open {
                    let grammar_stopped = request
                        .incoming
                        .prompt
                        .grammar
                        .as_ref()
                        .is_some_and(|grammar| grammar.is_stopped());
                    let live = self.scheduler.request(token.request)?;
                    let skipped = burst_counts[slot].saturating_sub(positions[slot] as u32);
                    let emitted = live.generated_tokens.saturating_sub(skipped);
                    let exact_len = live.prompt_tokens + emitted as usize;
                    // If reasoning closed on the final token of a thinking-budget pass
                    // with no overshoot, let `publish()` publish the terminal checkpoint
                    // and transition with KV reuse.
                    let let_publish_cut = skipped == 0
                        && emitted == request.incoming.prompt.max_new_tokens
                        && request.incoming.prompt.reasoning_cut.is_some();
                    if !terminating_eos && !grammar_stopped && !let_publish_cut {
                        let extra = request
                            .incoming
                            .prompt
                            .reasoning_cut
                            .as_ref()
                            .map_or(0, |cut| cut.after);
                        let remaining = request
                            .incoming
                            .prompt
                            .max_new_tokens
                            .saturating_sub(emitted)
                            .saturating_add(extra);
                        if remaining > 0 && exact_len < self.config.limits.max_sequence_tokens {
                            if let Err(error) = request
                                .incoming
                                .prompt
                                .grammar
                                .as_mut()
                                .unwrap()
                                .sync_mask()
                            {
                                request.incoming.fail(
                                    ExecutionError::Completion(Failure::caused_by(
                                        format!("grammar advancement failed: {error}"),
                                        error,
                                    ))
                                    .into(),
                                );
                                stopped.push(token.request);
                                continue;
                            }
                            request.incoming.prompt.reasoning_cut = None;
                            let drop_reasoning = !request.incoming.allow_reasoning_reentry();
                            match decide_grammar_transition(
                                live,
                                skipped,
                                extra,
                                can_toggle_in_place,
                            ) {
                                GrammarTransitionAction::ToggleInPlace => {
                                    let mask = request
                                        .incoming
                                        .prompt
                                        .grammar
                                        .as_ref()
                                        .unwrap()
                                        .mask()
                                        .to_vec();
                                    self.scheduler
                                        .set_grammar_constrained(token.request, true)?;
                                    request.incoming.grammar_reasoning_mode = Some(false);
                                    if drop_reasoning {
                                        request.reasoning = None;
                                    }
                                    self.admissions[slot]
                                        .as_mut()
                                        .unwrap()
                                        .set_grammar(crate::model::AdmissionGrammar::Masked(mask));
                                }
                                GrammarTransitionAction::CheckpointPark { pause_for_drain } => {
                                    checkpoint_parks.push((
                                        slot,
                                        token.request,
                                        GrammarPark {
                                            exact_len,
                                            emitted,
                                            remaining,
                                            speculative_reasoning: false,
                                            drop_reasoning,
                                        },
                                        pause_for_drain,
                                    ));
                                }
                                GrammarTransitionAction::Rollback => {
                                    transitions.push((
                                        slot,
                                        token.request,
                                        GrammarPark {
                                            exact_len,
                                            emitted,
                                            remaining,
                                            speculative_reasoning: false,
                                            drop_reasoning,
                                        },
                                    ));
                                }
                            }
                        }
                    }
                } else if !speculative_grammar
                    && request.incoming.allow_reasoning_reentry()
                    && !was_open
                    && is_open
                {
                    let grammar_ready = request
                        .incoming
                        .prompt
                        .grammar
                        .as_ref()
                        .is_some_and(|grammar| !grammar.is_stopped() && !grammar.is_accepting());
                    let live = self.scheduler.request(token.request)?;
                    let skipped = burst_counts[slot].saturating_sub(positions[slot] as u32);
                    let emitted = live.generated_tokens.saturating_sub(skipped);
                    let remaining = request.incoming.prompt.max_new_tokens.saturating_sub(emitted);
                    let exact_len = live.prompt_tokens + emitted as usize;
                    if !terminating_eos
                        && grammar_ready
                        && remaining > 1
                        && exact_len + 1 < self.config.limits.max_sequence_tokens
                    {
                        match decide_grammar_transition(live, skipped, 0, can_toggle_in_place) {
                            GrammarTransitionAction::ToggleInPlace => {
                                if speculative {
                                    self.scheduler
                                        .set_grammar_constrained(token.request, false)?;
                                    self.admissions[slot].as_mut().unwrap().set_grammar(
                                        crate::model::AdmissionGrammar::Disabled,
                                    );
                                } else {
                                    self.admissions[slot].as_mut().unwrap().set_grammar(
                                        crate::model::AdmissionGrammar::UnmaskedEnabled,
                                    );
                                }
                                request.incoming.grammar_reasoning_mode = Some(true);
                            }
                            GrammarTransitionAction::CheckpointPark { pause_for_drain } => {
                                checkpoint_parks.push((
                                    slot,
                                    token.request,
                                    GrammarPark {
                                        exact_len,
                                        emitted,
                                        remaining,
                                        speculative_reasoning: true,
                                        drop_reasoning: false,
                                    },
                                    pause_for_drain,
                                ));
                            }
                            GrammarTransitionAction::Rollback => {
                                transitions.push((
                                    slot,
                                    token.request,
                                    GrammarPark {
                                        exact_len,
                                        emitted,
                                        remaining,
                                        speculative_reasoning: true,
                                        drop_reasoning: false,
                                    },
                                ));
                            }
                        }
                    }
                }
            }
        }
        self.retire(&stopped)?;
        for lane in &measured_step.lanes {
            let slot = lane.request.slot as usize;
            let Some(active) = self.active[slot].as_ref() else {
                continue;
            };
            if active.request != lane.request || active.pending_grammar_park.is_none() {
                continue;
            }
            let live = self.scheduler.request(lane.request)?;
            if !live.paused_for_park() || live.pending() != 0 {
                continue;
            }
            let exact_len = active.pending_grammar_park.as_ref().unwrap().exact_len;
            if live.error_code.is_some() {
                self.active[slot].as_mut().unwrap().pending_grammar_park = None;
                self.scheduler.finish_for_park(lane.request)?;
            } else if live.consumed_tokens <= exact_len as u64 && !live.deferred_prefill() {
                self.scheduler.finish_for_park(lane.request)?;
            } else {
                let park = self.active[slot]
                    .as_mut()
                    .unwrap()
                    .pending_grammar_park
                    .take()
                    .unwrap();
                transitions.push((slot, lane.request, park));
            }
        }
        for (slot, handle, park, pause_for_drain) in checkpoint_parks {
            if pause_for_drain {
                self.scheduler.pause_for_park(handle)?;
            } else {
                self.scheduler.finish_for_park(handle)?;
            }
            self.active[slot].as_mut().unwrap().pending_grammar_park = Some(park);
        }
        for (slot, _, park) in transitions {
            self.park_grammar_transition(slot, &park)?;
        }
        Ok(())
    }

    fn publish(&mut self) -> Result<bool> {
        self.scheduler
            .advance_to(super::observation::monotonic_ns())?;
        let mut progress = false;
        for slot in 0..self.active.len() {
            if let Some(active) = &mut self.active[slot] {
                if self
                    .scheduler
                    .request(active.request)?
                    .conditioned_window_ready()
                {
                    active.request = self.scheduler.resume_conditioned_window(active.request)?;
                    self.admissions[slot]
                        .as_mut()
                        .ok_or("conditioned window lacks admission")?
                        .handle = active.request;
                    progress = true;
                }
            }
            if let Some(request) = &mut self.active[slot] {
                let live = self.scheduler.request(request.request)?;
                if live.phase == RequestPhase::Finishing
                    && live.last_use() <= self.scheduler.completed()
                    && !live.paused_for_park()
                    && let Some(park) = request.pending_grammar_park.take()
                {
                    if let Some(error) = live.error_code {
                        let handle = request.request;
                        request
                            .incoming
                            .fail(ExecutionError::Device { code: error }.into());
                        self.scheduler.finish(handle)?;
                        self.clear_active_slot(slot);
                    } else {
                        let tokens = live.tokens()[..park.exact_len].to_vec();
                        self.park_with_tokens(
                            slot,
                            tokens,
                            park.emitted,
                            park.remaining,
                            true,
                            Some(park.speculative_reasoning),
                            park.drop_reasoning,
                        )?;
                    }
                    progress = true;
                    continue;
                }
            }
            if self.park_if_preempted(slot)? {
                progress = true;
                continue;
            }
            if let Some(request) = &mut self.active[slot] {
                let live = self.scheduler.request(request.request)?;
                if live.phase == RequestPhase::Finishing
                    && live.last_use() <= self.scheduler.completed()
                {
                    let (generated, prompt_tokens, reused) = (
                        live.generated_tokens,
                        live.prompt_tokens,
                        live.reused_prompt_tokens(),
                    );
                    if let Some(error) = live.error_code {
                        request
                            .incoming
                            .fail(ExecutionError::Device { code: error }.into());
                    } else {
                        let mut budget_stop = false;
                        if request.incoming.prompt.reasoning_cut.is_some()
                            && generated == request.incoming.prompt.max_new_tokens
                            && !request.incoming.cancelled.load(Ordering::Acquire)
                            && (request.incoming.prompt.ignore_eos
                                || !request.last_token.is_some_and(|token| {
                                    self.config.eos_token_ids.contains(&token)
                                }))
                        {
                            let cut = request.incoming.prompt.reasoning_cut.take().unwrap();
                            if let Some(grammar) = &mut request.incoming.prompt.grammar {
                                if let Err(error) = grammar.sync_mask() {
                                    let handle = request.request;
                                    request.incoming.fail(
                                        ExecutionError::Completion(Failure::caused_by(
                                            format!(
                                                "thinking_token_budget grammar advancement failed: {error}"
                                            ),
                                            error,
                                        ))
                                        .into(),
                                    );
                                    self.scheduler.cancel(handle)?;
                                    self.clear_active_slot(slot);
                                    progress = true;
                                    continue;
                                }
                            }
                            let close_allowed = !cut.close.is_empty()
                                && request.incoming.prompt.grammar.as_ref().is_none_or(
                                    |grammar| cut.close.len() == 1 && grammar.allows(cut.close[0]),
                                );
                            let forced =
                                request.reasoning.take().unwrap().reasoning_open() && close_allowed;
                            let publications_before = request.incoming.publications.get();
                            let mut injected = Vec::new();
                            let mut abandon = false;
                            if forced {
                                let reused_prompt_tokens =
                                    request.carried.reused_prompt_tokens.unwrap_or(reused);
                                for token in cut.close {
                                    match request.close_reasoning(
                                        token,
                                        &self.config.eos_token_ids,
                                        reused_prompt_tokens,
                                    )
                                    {
                                        Ok(stopped) => {
                                            injected.push(token);
                                            if stopped {
                                                budget_stop = true;
                                                break;
                                            }
                                        }
                                        Err(error) => {
                                            request.incoming.fail(error);
                                            abandon = true;
                                            break;
                                        }
                                    }
                                }
                            }
                            if forced && !abandon {
                                if request.incoming.publications.get() != publications_before {
                                    let published_ns = super::observation::monotonic_ns();
                                    self.scheduler.advance_to(published_ns)?;
                                    request.carried.last_output_ns = Some(
                                        request
                                            .carried
                                            .last_output_ns
                                            .map_or(published_ns, |prev| prev.max(published_ns)),
                                    );
                                }
                                self.metrics
                                    .reasoning_budget_cuts
                                    .fetch_add(1, Ordering::Relaxed);
                                self.metrics.progress(0, injected.len(), 0, 0, 0, 0);
                            }
                            if !abandon && request.incoming.cancelled.load(Ordering::Acquire) {
                                continue;
                            }
                            if abandon {
                                let handle = request.request;
                                self.scheduler.cancel(handle)?;
                                self.clear_active_slot(slot);
                                progress = true;
                                continue;
                            }
                            let remaining = cut.after.saturating_sub(injected.len() as u32);
                            if remaining > 0 && !budget_stop {
                                if request.incoming.prompt.grammar.is_some() {
                                    request.incoming.grammar_reasoning_mode = Some(false);
                                }
                                let appended: &[u32] = if forced { &injected } else { &[] };
                                self.park(slot, appended, remaining)?;
                                progress = true;
                                continue;
                            }
                        }
                        let user_stop = if let Some(stops) = &mut request.text_stops {
                            let eos = request
                                .last_token
                                .filter(|token| !request.incoming.prompt.ignore_eos && self.config.eos_token_ids.contains(token));
                            match stops.finish(eos) {
                                Ok((pieces, matched)) => {
                                    if !pieces.is_empty() {
                                        request.incoming.emit(GenerationEvent::Protocol(pieces));
                                    }
                                    matched
                                }
                                Err(error) => {
                                    let handle = request.request;
                                    request.incoming.fail(error);
                                    self.scheduler.cancel(handle)?;
                                    self.clear_active_slot(slot);
                                    progress = true;
                                    continue;
                                }
                            }
                        } else {
                            false
                        } || budget_stop;
                        for token in request.stops.finish() {
                            request
                                .incoming
                                .emit(match request.held_logprobs.pop_front().flatten() {
                                    Some(value) => GenerationEvent::LogprobToken(value),
                                    None => GenerationEvent::Token(token),
                                });
                        }
                        let eos = !request.incoming.prompt.ignore_eos
                            && request
                                .last_token
                                .is_some_and(|token| self.config.eos_token_ids.contains(&token));
                        let reason = if user_stop || eos { "stop" } else { "length" };
                        if let Some(elastic) = self.elastic.as_mut() {
                            elastic
                                .controller
                                .observe_output_tokens(request.carried.generated_tokens + generated);
                        }
                        request
                            .incoming
                            .emit_finished(GenerationEvent::Finished {
                                prompt_tokens: request
                                    .carried
                                    .prompt_tokens
                                    .unwrap_or(prompt_tokens),
                                generated_tokens: request.carried.generated_tokens + generated,
                                reused_prompt_tokens: request
                                    .carried
                                    .reused_prompt_tokens
                                    .unwrap_or(reused),
                                reason,
                                stop_sequence: request
                                    .text_stops
                                    .as_ref()
                                    .and_then(|s| s.matched().map(str::to_owned)),
                                termination: if user_stop {
                                    crate::output::Termination::UserStop
                                } else if reason == "stop" {
                                    crate::output::Termination::Eos
                                } else {
                                    crate::output::Termination::OutputLimit
                                },
                            });
                        if user_stop {
                            let handle = request.request;
                            self.scheduler.cancel(handle)?;
                            self.clear_active_slot(slot);
                            progress = true;
                            continue;
                        }
                    }
                    let handle = request.request;
                    self.scheduler.finish(handle)?;
                    self.clear_active_slot(slot);
                    progress = true;
                }
            }
        }
        Ok(progress)
    }

    /// Parks a preempted request once its terminal checkpoint is published: its history
    /// becomes the prompt, its output limit drops by what it generated, and its output
    /// state and counters carry over to the next admission.
    fn park_if_preempted(&mut self, slot: usize) -> Result<bool> {
        let Some(active) = self.active[slot].as_ref() else {
            return Ok(false);
        };
        if active.pending_grammar_park.is_some() {
            return Ok(false);
        }
        let handle = active.request;
        let live = self.scheduler.request(handle)?;
        if !live.preempted()
            || live.phase != RequestPhase::Finishing
            || live.error_code.is_some()
            || live.last_use() > self.scheduler.completed()
        {
            return Ok(false);
        }
        let remaining = self.active[slot]
            .as_ref()
            .unwrap()
            .incoming
            .prompt
            .max_new_tokens
            - live.generated_tokens;
        self.park(slot, &[], remaining)?;
        Ok(true)
    }

    fn park(&mut self, slot: usize, appended: &[u32], remaining: u32) -> Result<()> {
        let handle = self.active[slot].as_ref().unwrap().request;
        let live = self.scheduler.request(handle)?;
        let mut tokens = live.tokens().to_vec();
        if !appended.is_empty() {
            trim_incomplete_utf8_tail(&self.frontend, &mut tokens, live.prompt_tokens);
        }
        tokens.extend_from_slice(appended);
        let generated = live.generated_tokens;
        self.park_with_tokens(slot, tokens, generated, remaining, true, None, false)
    }

    fn park_grammar_transition(&mut self, slot: usize, park: &GrammarPark) -> Result<()> {
        let handle = self.active[slot].as_ref().unwrap().request;
        let live = self.scheduler.request(handle)?;
        let tokens = live.tokens()[..park.exact_len].to_vec();
        self.park_with_tokens(
            slot,
            tokens,
            park.emitted,
            park.remaining,
            false,
            Some(park.speculative_reasoning),
            park.drop_reasoning,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn park_with_tokens(
        &mut self,
        slot: usize,
        tokens: Vec<u32>,
        generated: u32,
        remaining: u32,
        publish_terminal: bool,
        grammar_reasoning_mode: Option<bool>,
        drop_reasoning: bool,
    ) -> Result<()> {
        let handle = self.active[slot].as_ref().unwrap().request;
        let live = self.scheduler.request(handle)?;
        let (prompt_tokens, reused) = (live.prompt_tokens, live.reused_prompt_tokens());
        let checkpoint_accounting = live.checkpoint_accounting();
        let live_last_output_ns = live.accounting().last_output_ns;
        if publish_terminal {
            self.scheduler.finish(handle)?;
        } else {
            self.scheduler.cancel(handle)?;
        }
        let mut active = self.clear_active_slot(slot).unwrap();
        let last_output_ns = live_last_output_ns
            .into_iter()
            .chain(active.carried.last_output_ns)
            .max();
        if drop_reasoning {
            active.reasoning = None;
        }
        let mut incoming = active.incoming;
        crate::model::prompt_metadata(&mut incoming.prompt.data)
            .extend_text(incoming.prompt.tokens.len(), tokens.len())?;
        incoming.prompt.tokens = tokens;
        incoming.prompt.max_new_tokens = remaining;
        if let Some(mode) = grammar_reasoning_mode {
            incoming.grammar_reasoning_mode = Some(mode);
        }
        incoming.readmitted = true;
        incoming.blocked = None;
        incoming.clear_pool_lookup();
        incoming.restore_wait = RestoreWait::default();
        self.begin_pool_lookups(std::slice::from_mut(&mut incoming));
        let seed = active.carried.seed.unwrap_or(incoming.prompt.sampling.seed);
        let generated_tokens = active.carried.generated_tokens + generated;
        incoming.prompt.sampling.seed = continuation_seed(seed, generated_tokens);
        let parked = Parked {
            checkpoint_accounting,
            last_token: active.last_token,
            stops: active.stops,
            text_stops: active.text_stops,
            held_logprobs: active.held_logprobs,
            reasoning: active.reasoning,
            carried: Carried {
                prompt_tokens: Some(active.carried.prompt_tokens.unwrap_or(prompt_tokens)),
                reused_prompt_tokens: Some(active.carried.reused_prompt_tokens.unwrap_or(reused)),
                generated_tokens,
                seed: Some(seed),
                last_output_ns,
            },
        };
        self.parked.push_back((incoming, parked));
        Ok(())
    }

    fn retire(&mut self, stopped: &[RequestHandle]) -> Result<()> {
        cancel_stopped(
            stopped,
            &mut self.scheduler,
            &mut self.active,
            &mut self.admissions,
            &mut self.preparing_image,
        )
    }

    fn plan(&mut self) -> Result<(Option<ScheduledPlan>, bool)> {
        if self.retry_late_pool_answers()? {
            return Ok((None, true));
        }
        self.scheduler
            .advance_to(super::observation::monotonic_ns())?;
        Ok((self.scheduler.plan(), false))
    }

    fn reserve_and_pack(&mut self, step: &ScheduledPlan, fence: crate::cache::Fence) -> Result<()> {
        self.scheduler.commit(step, fence)?;
        let inputs = self
            .inputs
            .as_mut()
            .expect("worker inputs initialized before submission");
        if step.kind == GraphKind::Vision {
            let request = self.active[step.lanes[0].request.slot as usize]
                .as_mut()
                .ok_or("missing active vision request")?;
            inputs.pack_vision(
                step,
                self.config,
                request.request,
                self.scheduler.request(request.request)?.image_slot
                    .ok_or("vision request lacks an image feature slot")?,
                request
                    .prepared_image
                    .as_ref()
                    .ok_or("missing selected vision inputs")?,
                0,
                usize::try_from(
                    self.scheduler.request(request.request)?.feature_index(
                        i32::try_from(
                            request.selected_images[request.next_image]
                                .feature_range
                                .start,
                        )
                        .map_err(|_| "conditioned feature index exceeds integer range")?,
                    )?,
                )
                .map_err(|_| "conditioned feature destination is negative")?,
            )?;
            request.prepared_image = None;
            request.next_image += 1;
            self.preparing_image = None;
            self.scheduler
                .conditioned_inputs_ready(request.request, false)?;
        } else {
            crate::model::pack_inputs(
                inputs,
                self.config,
                &self.scheduler,
                step,
                &self.admissions,
            )?;
        }
        Ok(())
    }

    fn submit(&mut self, executor: &mut RankExecutor, step: &ScheduledPlan) -> Result<bool> {
        self.scheduler
            .advance_to(super::observation::monotonic_ns())?;
        if !executor.can_submit(self.scheduler.plan_requires_feedback(step))
            || !self
                .scheduler
                .submission_window_available(step.estimated_duration_ns())
        {
            return Ok(false);
        }
        validate_sampling_admissions(step, &self.admissions)?;
        let graph = crate::model::catalog::select_shape_with_drafts(
            self.config,
            executor.manifest(),
            step.kind,
            step.batch_capacity,
            step.token_capacity,
            step.prefill_capacity(),
            step.packed_token_capacity,
            step.draft_tokens,
            SamplingMode::General,
        )?;
        let fence = executor.next_fence()?;
        self.reserve_and_pack(step, fence)?;
        let feedback = self.scheduler.submitted_step(fence)?.requires_feedback;
        let mut flags = [0u8; crate::execution::REQUEST_LANES * size_of::<i32>()];
        let mut counts = [0u8; crate::execution::REQUEST_LANES * size_of::<i32>()];
        let mut selections = Vec::new();
        for lane in &step.lanes {
            let slot = lane.request.slot as usize;
            if let Some(active) = &self.active[slot] {
                let start = slot * size_of::<i32>();
                let end = start + size_of::<i32>();
                if active.incoming.prompt.logprobs {
                    flags[start..end].copy_from_slice(&1i32.to_ne_bytes());
                }
                let ids = &active.incoming.prompt.logprob_token_ids;
                counts[start..end].copy_from_slice(&(ids.len() as i32).to_ne_bytes());
                if !ids.is_empty() {
                    selections.push((
                        slot,
                        ids.iter()
                            .flat_map(|id| id.to_ne_bytes())
                            .collect::<Vec<_>>(),
                    ));
                }
            }
        }
        let mut uploads = crate::model::Inputs::uploads(
            self.inputs
                .as_ref()
                .expect("worker inputs initialized before submission"),
        );
        if self.config.max_top_logprobs != 0 {
            uploads.push(crate::execution::Upload {
                buffer: "logprob_requested",
                offset: 0,
                bytes: &flags[..self.config.limits.request_capacity() * size_of::<i32>()],
            });
        }
        if self.config.logprob_token_id_capacity != 0 {
            uploads.push(crate::execution::Upload {
                buffer: "logprob_token_id_counts",
                offset: 0,
                bytes: &counts[..self.config.limits.request_capacity() * size_of::<i32>()],
            });
            for (slot, bytes) in &selections {
                uploads.push(crate::execution::Upload {
                    buffer: "logprob_token_ids",
                    offset: slot * crate::execution::MAX_LOGPROB_TOKEN_IDS * size_of::<i32>(),
                    bytes,
                });
            }
        }
        if executor.submit(
            graph,
            &uploads,
            feedback,
        )? != Some(fence)
        {
            return Err("executor refused a reserved scheduler submission".into());
        }
        observe_submission(self.metrics, &self.scheduler, step, executor.outstanding())?;
        self.metrics
            .scheduler_trace
            .submitted(super::observation::monotonic_ns(), graph, step, feedback);
        Ok(true)
    }

    /// Copy newly ready checkpoints out and apply finished host transfers.
    /// Re-admit the waiters of a failed restore without the host store.
    fn service_store(&mut self) -> Result<bool> {
        self.scheduler
            .advance_to(super::observation::monotonic_ns())?;
        let Some(store) = self.store.as_mut() else {
            return Ok(false);
        };
        use flare_selene::{PublishedCheckpoint, StoreEvent, StoreOutcome, StoreReason};
        let mut events = Vec::new();
        store.poll(&mut events)?;
        let mut progress = !events.is_empty();
        let mut requeued = Vec::new();
        let mut released = false;
        for event in events {
            match event {
                StoreEvent::Stored {
                    checkpoint, result, ..
                } => {
                    if let Err(error) = &result {
                        eprintln!(
                            "HOST_CACHE_STORE_ERROR checkpoint={} error={error}",
                            checkpoint.value()
                        );
                    }
                    self.metrics.host_retry_abandoned[5]
                        .fetch_add(u64::from(result.is_err()), Ordering::Relaxed);
                    self.scheduler.unpin_checkpoint(checkpoint)?;
                    released = true;
                }
                StoreEvent::Deferred { checkpoint, reason } => {
                    self.scheduler.unpin_checkpoint(checkpoint)?;
                    released = true;
                    if !self.deferred_stores.iter().any(|(id, _)| *id == checkpoint) {
                        self.deferred_stores.push((checkpoint, reason));
                    }
                }
                StoreEvent::Fetched { key, result } => {
                    self.row_restore_latency.finish(&key, result.is_ok());
                    requeued.extend(self.scheduler.finish_inbound(key, result.is_ok())?);
                    // A ticket without waiters can become an evictable checkpoint without
                    // changing free counts. Its completion must still wake admissions.
                    released = true;
                }
                StoreEvent::ExportRequested {
                    export,
                    key,
                    begin_tokens,
                    want_row,
                    ..
                } => {
                    let next = next_admission(&self.scheduler, &self.parked, &self.pending);
                    serve_export(
                        &mut self.scheduler,
                        store.as_mut(),
                        &mut self.exports,
                        next,
                        export,
                        (key, begin_tokens, want_row),
                    )?;
                }
                StoreEvent::ExportEnded { export } => {
                    // A second end for the same export finds nothing: one unpin.
                    if let Some(id) = self.exports.remove(&export) {
                        self.scheduler.unpin_checkpoint(id)?;
                        released = true;
                    }
                }
            }
        }
        // Eviction notices precede the next `store`, so a pool never learns of a
        // replacement before the removal it replaces.
        for evicted in self.scheduler.take_evictions() {
            store.evicted(evicted.key, evicted.heir.as_ref());
        }
        if self.scheduler.take_evictions_lost() {
            store.evictions_lost();
        }
        for key in self.scheduler.take_reused() {
            store.reused(key);
        }
        if released {
            for incoming in self
                .pending
                .iter_mut()
                .chain(self.parked.iter_mut().map(|(incoming, _)| incoming))
            {
                incoming.blocked = None;
            }
        }
        struct PendingStore {
            publication: PublishedCheckpoint,
            prior_retry: Option<StoreReason>,
            fresh: bool,
        }
        struct Pending {
            list: Vec<PendingStore>,
            at: HashMap<crate::cache::CheckpointId, usize>,
        }
        impl Pending {
            fn new() -> Self {
                Self {
                    list: Vec::new(),
                    at: HashMap::new(),
                }
            }

            fn claim(
                &mut self,
                publication: PublishedCheckpoint,
                prior_retry: Option<StoreReason>,
                fresh: bool,
            ) {
                match self.at.entry(publication.id) {
                    Entry::Vacant(entry) => {
                        entry.insert(self.list.len());
                        self.list.push(PendingStore {
                            publication,
                            prior_retry,
                            fresh,
                        });
                    }
                    Entry::Occupied(entry) => {
                        let pending = &mut self.list[*entry.get()];
                        pending.publication = publication;
                        pending.fresh |= fresh;
                        if prior_retry.is_some() {
                            pending.prior_retry = prior_retry;
                        }
                    }
                }
            }
        }

        let current_progress = store.stats().progress;
        let retry = current_progress != self.store_progress;
        self.store_progress = current_progress;
        let mut pending = Pending::new();
        for publication in self.scheduler.take_publications() {
            pending.claim(publication, None, true);
        }
        let mut waiting = Vec::new();
        let mut seen_waiting = HashSet::new();
        for (id, reason) in self.deferred_stores.drain(..) {
            if let Some(&idx) = pending.at.get(&id) {
                pending.list[idx].prior_retry = Some(reason);
                continue;
            }
            if let Some(publication) = self.scheduler.publication(id) {
                if retry {
                    pending.claim(publication, Some(reason), false);
                } else if seen_waiting.insert(id) {
                    waiting.push((id, reason));
                }
            } else {
                self.metrics
                    .host_retry_abandoned[reason as usize]
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
        let next_for_idle = next_admission(&self.scheduler, &self.parked, &self.pending);
        let resources = CopyoutResources {
            completed: self.scheduler.completed(),
            scheduler: self.scheduler.stats(),
            exports: self.exports.len(),
            next: next_for_idle
                .map(|next| (next.prompt_tokens, next.max_new_tokens, next.growable)),
        };
        let retry_copyouts = retry || progress || self.copyout_resources != Some(resources);
        self.copyout_resources = Some(resources);
        let deferred_copyouts = std::mem::take(&mut self.deferred_copyouts);
        let prev_deferred_copyouts: HashSet<crate::cache::CheckpointId> =
            deferred_copyouts.iter().copied().collect();
        let mut seen_copyouts = HashSet::new();
        for id in deferred_copyouts {
            if !pending.at.contains_key(&id)
                && !seen_waiting.contains(&id)
                && let Some(publication) = self.scheduler.publication(id)
            {
                if retry_copyouts {
                    pending.claim(publication, None, false);
                } else if seen_copyouts.insert(id) {
                    self.deferred_copyouts.push(id);
                }
            }
        }
        let store_stats_now = store.stats();
        let active_requests = resources.scheduler.active_requests;
        if active_requests > 0 {
            self.idle_since = None;
        }
        let mode = if !self.store_uses_copy_gate {
            CopyoutDeferral::FlushAll
        } else if pending.list.is_empty()
            && self.deferred_idle_stores.is_empty()
            && store_stats_now.outbound_in_flight == 0
        {
            self.idle_since = None;
            CopyoutDeferral::Defer
        } else {
            let mut protected = Vec::with_capacity(
                self.deferred_idle_stores
                    .len()
                    .saturating_add(pending.list.len()),
            );
            protected.extend_from_slice(&self.deferred_idle_stores);
            for item in &pending.list {
                if !protected.contains(&item.publication.id) {
                    protected.push(item.publication.id);
                }
            }
            copyout_deferral_mode(
                &self.scheduler,
                self.scheduler.active_kv_page_capacity(),
                self.config.limits.snapshots as usize,
                &self.parked,
                &self.pending,
                next_for_idle,
                &protected,
                &mut self.idle_since,
                self.idle_quiescence,
            )
        };
        let pause_outbound = mode == CopyoutDeferral::Defer
            && active_requests > 0
            && store_stats_now.inbound_in_flight == 0
            && resources.scheduler.inbound_waiting == 0;
        if let Some(gate) = &self.copy_gate {
            gate.set_outbound_paused(pause_outbound);
        }
        match mode {
            CopyoutDeferral::FlushAll => {
                for id in std::mem::take(&mut self.deferred_idle_stores) {
                    if !pending.at.contains_key(&id)
                        && !seen_waiting.contains(&id)
                        && let Some(publication) = self.scheduler.publication(id)
                    {
                        pending.claim(publication, None, true);
                    }
                }
            }
            CopyoutDeferral::Defer => {
                self.deferred_idle_stores
                    .retain(|id| self.scheduler.publication(*id).is_some());
                for item in pending.list.drain(..) {
                    if !self.deferred_idle_stores.contains(&item.publication.id) {
                        self.deferred_idle_stores.push(item.publication.id);
                    }
                }
                pending.at.clear();
            }
            CopyoutDeferral::DripIdleOne => {
                self.deferred_idle_stores
                    .retain(|id| self.scheduler.publication(*id).is_some());
                for item in pending.list.drain(..) {
                    if !self.deferred_idle_stores.contains(&item.publication.id) {
                        self.deferred_idle_stores.push(item.publication.id);
                    }
                }
                pending.at.clear();
                if store_stats_now.outbound_in_flight == 0 {
                    while !self.deferred_idle_stores.is_empty() {
                        let id = self.deferred_idle_stores.remove(0);
                        if seen_waiting.contains(&id) {
                            continue;
                        }
                        if let Some(publication) = self.scheduler.publication(id) {
                            pending.claim(publication, None, true);
                            break;
                        }
                    }
                }
            }
        }
        for PendingStore {
            mut publication,
            prior_retry,
            fresh,
        } in pending.list
        {
            if !fresh
                && prior_retry == Some(StoreReason::Slabs)
                && !store.can_retry_slabs(&publication)
            {
                if seen_waiting.insert(publication.id) {
                    waiting.push((publication.id, StoreReason::Slabs));
                }
                continue;
            }
            let next = next_admission(&self.scheduler, &self.parked, &self.pending);
            if !self.scheduler.export_allowed_for_offload(publication.id, next) {
                if !prev_deferred_copyouts.contains(&publication.id) {
                    self.metrics
                        .copyout_headroom_deferrals
                        .fetch_add(1, Ordering::Relaxed);
                    progress = true;
                }
                if seen_copyouts.insert(publication.id) {
                    self.deferred_copyouts.push(publication.id);
                }
                continue;
            }
            let c = publication.key.consumed_tokens;
            publication.prefill_saved_ns = estimated_prefill_saved_ns(
                &self.scheduler,
                c as usize,
                0,
                c,
                false,
                &[],
                &[],
                self.prefill_rate,
            );
            for evicted in self.scheduler.compacted_ancestors(publication.id) {
                store.compacted(evicted, publication.key);
            }
            self.scheduler.pin_checkpoint(publication.id)?;
            let outcome = store.store(&publication);
            if self.scheduler.submitted_reoffer(
                publication.id,
                matches!(outcome, Ok(StoreOutcome::Retry(_))),
            ) {
                self.metrics
                    .host_reoffer_calls
                    .fetch_add(1, Ordering::Relaxed);
                if matches!(outcome, Ok(StoreOutcome::Present)) {
                    self.metrics
                        .host_reoffer_present
                        .fetch_add(1, Ordering::Relaxed);
                }
            }
            if !matches!(outcome, Ok(StoreOutcome::Queued)) {
                self.scheduler.unpin_checkpoint(publication.id)?;
            }
            if let Err(error) = &outcome {
                eprintln!(
                    "HOST_CACHE_STORE_SUBMIT_ERROR checkpoint={} error={error}",
                    publication.id.value()
                );
            }
            if let Ok(outcome) = outcome {
                self.metrics.host_store_outcome(outcome);
                match outcome {
                    StoreOutcome::Queued
                    | StoreOutcome::Present
                    | StoreOutcome::Oversize
                    | StoreOutcome::Unprofitable => {
                        progress = true;
                    }
                    StoreOutcome::Retry(reason) => {
                        if prior_retry != Some(reason) {
                            progress = true;
                        }
                        if seen_waiting.insert(publication.id) {
                            waiting.push((publication.id, reason));
                        }
                        continue;
                    }
                }
                if outcome == StoreOutcome::Oversize {
                    self.metrics.host_retry_abandoned[4].fetch_add(1, Ordering::Relaxed);
                } else if outcome != StoreOutcome::Unprofitable && prior_retry.is_some() {
                    self.metrics
                        .host_retry_success
                        .fetch_add(1, Ordering::Relaxed);
                }
            } else {
                progress = true;
                self.metrics.host_retry_abandoned[5].fetch_add(1, Ordering::Relaxed);
            }
        }
        self.deferred_stores = waiting;
        // Store gauges change without events, so they are refreshed every pass.
        self.metrics.store(store.stats());
        for handle in requeued {
            self.requeue(handle, false);
        }
        Ok(progress)
    }

    /// Reuse the ordinary admission path when an answer beats the first prefill.
    fn retry_late_pool_answers(&mut self) -> Result<bool> {
        use flare_selene::pool::LookupState;
        let mut progress = false;
        for slot in 0..self.active.len() {
            let Some(active) = self.active[slot].as_mut() else {
                continue;
            };
            let Some(ticket) = active.incoming.pool_lookup.as_ref() else {
                continue;
            };
            let live = self.scheduler.request(active.request)?;
            let eligible = matches!(
                live.phase,
                RequestPhase::Initialize | RequestPhase::Restore | RequestPhase::Prefill
            ) && live.consumed_tokens == live.reused_prompt_tokens()
                && live.generated_tokens == 0
                && !(live.phase == RequestPhase::Prefill
                    && live.last_use() > self.scheduler.completed())
                && active.incoming.prompt.conditioned_inputs.is_empty();
            let state = ticket.state();
            if !eligible || matches!(state, LookupState::None) {
                active.incoming.clear_pool_lookup();
                continue;
            }
            let LookupState::Ready(answer) = state else {
                continue;
            };
            if !answer
                .candidates
                .iter()
                .any(|candidate| candidate.plan.key.consumed_tokens > live.reused_prompt_tokens())
            {
                active.incoming.clear_pool_lookup();
                continue;
            }
            // Initialization or restoration may still own the slot.
            if live.last_use() > self.scheduler.completed() {
                continue;
            }
            let handle = active.request;
            active.checkpoint_accounting = live.checkpoint_accounting();
            self.scheduler.cancel(handle)?;
            self.requeue(handle, true);
            progress = true;
        }
        Ok(progress)
    }

    /// Return a retired request to the front of the queue for another admission.
    fn requeue(&mut self, handle: RequestHandle, host_lookup: bool) {
        let slot = handle.slot as usize;
        if !self.active[slot]
            .as_ref()
            .is_some_and(|active| active.request == handle)
        {
            return;
        }
        let active = self.clear_active_slot(slot).unwrap();
        let mut incoming = active.incoming;
        incoming.host_lookup = host_lookup;
        if !host_lookup {
            incoming.clear_pool_lookup();
        }
        incoming.readmitted = true;
        self.parked.push_front((
            incoming,
            Parked {
                checkpoint_accounting: active.checkpoint_accounting,
                last_token: active.last_token,
                stops: active.stops,
                text_stops: active.text_stops,
                carried: active.carried,
                held_logprobs: active.held_logprobs,
                reasoning: active.reasoning,
            },
        ));
    }

    fn observe_prefill_rate(
        &mut self,
        step: &ScheduledStep,
        tokens: u64,
        timing: crate::execution::ExecutionTiming,
    ) {
        let capacity = step.token_capacity as u64;
        if !step.kind.is_prefill()
            || step.lanes.len() != 1
            || capacity == 0
            || (step.lanes[0].tokens as u64).saturating_mul(2) < capacity
        {
            return;
        }
        let Some(duration_ns) = crate::scheduler::observed_duration_ns(timing)
            .or((timing.wall_ns > 0).then_some(timing.wall_ns))
        else {
            return;
        };
        let seconds = duration_ns as f64 * 1e-9;
        if tokens > 0 && seconds > 0.0 {
            self.prefill_rate = 0.8 * self.prefill_rate + 0.2 * (tokens as f64 / seconds);
        }
    }

    fn fail_all(&self, error: &Error) {
        for request in self.active.iter().flatten() {
            request.incoming.fail(error.clone());
        }
        for (request, _) in &self.parked {
            request.fail(error.clone());
        }
        for request in &self.pending {
            request.fail(error.clone());
        }
        while let Ok(group) = self.receiver.try_recv() {
            for request in group {
                request.fail(error.clone());
            }
        }
    }
}

impl Drop for Worker<'_> {
    fn drop(&mut self) {
        if let Some(gate) = &self.copy_gate {
            gate.set_outbound_paused(false);
        }
    }
}

/// Minimum continuous idle duration (`active_requests == 0`) on a copy-gated PCIe
/// host before deferred checkpoints begin dripping out to host DRAM/Optane.
/// Avoids dumping multi-GiB `Direction::Out` bursts across 1–20 ms inter-request
/// gaps while still draining cleanly during idle windows and settle waits.
const IDLE_COPYOUT_QUIESCENCE: std::time::Duration = std::time::Duration::from_millis(250);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CopyoutDeferral {
    /// Submit all pending and deferred checkpoints immediately (non-copy-gated
    /// host, real VRAM/snapshot pressure, or blocked/preempted admission).
    FlushAll,
    /// Defer `Direction::Out` write-through while VRAM/snapshot headroom stays
    /// comfortable (`> 25%` free+exported-reclaimable) during active execution
    /// or brief `< IDLE_COPYOUT_QUIESCENCE` idle gaps.
    Defer,
    /// Idle quiescence elapsed with comfortable headroom: drip at most 1 deferred
    /// checkpoint at a time while `outbound_in_flight == 0`.
    DripIdleOne,
}

/// Decides whether a copy-gated PCIe host should defer eager `Direction::Out`
/// write-through, drip a single checkpoint during an idle window, or flush all
/// deferred checkpoints immediately under genuine VRAM/snapshot pressure.
#[allow(clippy::too_many_arguments)]
fn copyout_deferral_mode(
    scheduler: &RequestScheduler,
    total_pages: usize,
    total_snapshots: usize,
    parked: &VecDeque<(Incoming, Parked<'_>)>,
    pending: &VecDeque<Incoming>,
    next: Option<crate::scheduler::NextAdmission>,
    protected: &[crate::cache::CheckpointId],
    idle_since: &mut Option<std::time::Instant>,
    idle_quiescence: std::time::Duration,
) -> CopyoutDeferral {
    if !parked.is_empty() || pending.iter().any(|incoming| incoming.blocked.is_some()) {
        *idle_since = None;
        return CopyoutDeferral::FlushAll;
    }
    let (available_pages, available_snapshots) =
        scheduler.available_headroom_protecting(protected);
    let decode_growth = scheduler.decode_growth_pages();
    let next_pages = next.map_or(0, |n| scheduler.next_admission_pages(n));
    let next_snapshots = usize::from(next.is_some());
    let pages_after = available_pages.saturating_sub(decode_growth.saturating_add(next_pages));
    let snapshots_after = available_snapshots.saturating_sub(next_snapshots);
    if pages_after.saturating_mul(4) <= total_pages
        || (total_snapshots > 0 && snapshots_after.saturating_mul(4) <= total_snapshots)
    {
        *idle_since = None;
        return CopyoutDeferral::FlushAll;
    }
    if scheduler.stats().active_requests > 0 {
        *idle_since = None;
        return CopyoutDeferral::Defer;
    }
    let started = *idle_since.get_or_insert_with(std::time::Instant::now);
    if started.elapsed() < idle_quiescence {
        CopyoutDeferral::Defer
    } else {
        CopyoutDeferral::DripIdleOne
    }
}

/// The request admission would take next, as the export headroom check sees it:
/// the first eligible one, parked before pending, as the admission loop picks.
fn next_admission(
    scheduler: &RequestScheduler,
    parked: &VecDeque<(Incoming, Parked<'_>)>,
    pending: &VecDeque<Incoming>,
) -> Option<crate::scheduler::NextAdmission> {
    let resources = (
        scheduler.completed(),
        scheduler.free_page_count(),
        scheduler.free_snapshot_count(),
        scheduler.free_slot_count(),
    );
    parked
        .iter()
        .map(|(incoming, _)| incoming)
        .chain(pending)
        .find(|incoming| incoming.blocked != Some(resources))
        .map(|incoming| crate::scheduler::NextAdmission {
            prompt_tokens: incoming.prompt.tokens.len(),
            max_new_tokens: incoming.prompt.max_new_tokens,
            growable: true,
        })
}

/// Answers one export request in the iteration it arrived: validate, check
/// headroom, pin, then describe the chain to the store. Nothing is pinned after
/// a refusal, and the pin is recorded before the store hears of the export.
fn serve_export(
    scheduler: &mut RequestScheduler,
    store: &mut dyn flare_selene::HostStore,
    exports: &mut HashMap<flare_selene::ExportId, crate::cache::CheckpointId>,
    next: Option<crate::scheduler::NextAdmission>,
    export: flare_selene::ExportId,
    (key, begin_tokens, want_row): (crate::cache::PrefixKey, u64, bool),
) -> Result<()> {
    use flare_selene::ExportRefusal;
    let refuse = |store: &mut dyn flare_selene::HostStore, reason| {
        store.export_refused(export, reason);
        Ok(())
    };
    if exports.contains_key(&export) {
        return refuse(store, ExportRefusal::Busy);
    }
    let id = match scheduler.checkpoint_by_key(&key) {
        Ok(id) => id,
        Err(reason) => return refuse(store, reason),
    };
    let Some(chain) = scheduler.export_chain(id, begin_tokens, want_row) else {
        return refuse(store, ExportRefusal::ChainGap);
    };
    if !scheduler.export_fits(id, next) {
        return refuse(store, ExportRefusal::NoHeadroom);
    }
    scheduler.pin_checkpoint(id)?;
    exports.insert(export, id);
    if store.export_pinned(export, chain).is_err() {
        // The store will not serve it and sends no end: release the pin here.
        exports.remove(&export);
        scheduler.unpin_checkpoint(id)?;
    }
    Ok(())
}

fn issue_pool_lookup(incoming: &mut Incoming, store: &mut dyn flare_selene::HostStore) {
    // Drop any previous ticket before requesting a replacement so a full lookup
    // registry releases its slot before admitting the replacement lookup.
    drop(incoming.pool_lookup.take());
    let plan = incoming.pool_plan.as_ref().unwrap();
    incoming.pool_lookup = store.begin_lookup(plan.history(), plan.resident_tokens());
    incoming.pool_lookup_started = incoming.pool_lookup.as_ref().and_then(|ticket| {
        matches!(ticket.state(), flare_selene::pool::LookupState::Pending)
            .then(std::time::Instant::now)
    });
}

fn begin_pool_lookup(
    scheduler: &mut RequestScheduler,
    store: &mut dyn flare_selene::HostStore,
    incoming: &mut Incoming,
) -> bool {
    if !incoming.host_lookup || incoming.prompt_scored < incoming.prompt_score_end {
        return false;
    }
    let retry = incoming.pool_lookup.as_ref().is_some_and(|ticket| {
        matches!(ticket.state(), flare_selene::pool::LookupState::None)
    });
    if incoming.pool_plan.is_some() && !retry {
        let Some(ticket_resident) = incoming
            .pool_lookup
            .as_ref()
            .map(flare_selene::pool::LookupTicket::resident)
        else {
            // Arrived as a full GPU hit (or dropped a twice-shrunk ticket): refresh the
            // queued plan and issue a pool lookup if the GPU prefix was evicted while
            // waiting, unless a replacement lookup was already spent.
            if incoming.pool_lookup_reissued {
                return false;
            }
            let needs_lookup = {
                let plan = incoming.pool_plan.as_mut().unwrap();
                if scheduler.refresh_admission_plan_in_place(plan).is_err() {
                    return false;
                }
                plan.resident_tokens() < plan.history().token_count()
            };
            if needs_lookup {
                issue_pool_lookup(incoming, store);
            }
            return true;
        };
        if ticket_resident == 0 {
            return false;
        }
        let plan = incoming.pool_plan.as_mut().unwrap();
        if scheduler.refresh_admission_plan_in_place(plan).is_err() {
            return false;
        }
        if ticket_resident > plan.resident_tokens() {
            if !incoming.pool_lookup_reissued {
                incoming.pool_lookup_reissued = true;
                issue_pool_lookup(incoming, store);
            } else {
                drop(incoming.pool_lookup.take());
                incoming.pool_lookup_started = None;
            }
        }
        return true;
    }
    if let Some(plan) = incoming.pool_plan.as_mut() {
        if scheduler.refresh_admission_plan_in_place(plan).is_err() {
            return false;
        }
    } else {
        let Ok(plan) = scheduler.plan_admission_with_core_parameters(
            &incoming.spec(false),
            &incoming.prompt.core_parameters,
        ) else {
            return false;
        };
        incoming.pool_plan = Some(plan);
    }
    if incoming.pool_plan.as_ref().unwrap().resident_tokens() < incoming.prompt.tokens.len() as u64
    {
        issue_pool_lookup(incoming, store);
    }
    true
}

fn admit_with_checkpoint_accounting(
    scheduler: &mut RequestScheduler,
    spec: RequestSpec,
    core_parameters: &crate::model::CoreParameters,
    accounting: Option<crate::scheduler::CheckpointAccounting>,
) -> Result<RequestHandle> {
    let plan = scheduler.plan_admission_with_core_parameters(&spec, core_parameters)?;
    Ok(scheduler.admit_planned_with_checkpoint_accounting(spec, plan, None, accounting)?.handle)
}

/// Estimated GPU prefill nanoseconds saved by starting at `candidate_tokens` instead of
/// `resident_tokens`. Uses the scheduler's read-only graph-timing model when measured,
/// falling back to `gained / fallback_prefill_rate` only while prefill costs are cold.
#[allow(clippy::too_many_arguments)]
fn estimated_prefill_saved_ns(
    scheduler: &RequestScheduler,
    prompt_len: usize,
    resident_tokens: u64,
    candidate_tokens: u64,
    prompt_logprobs: bool,
    prefill_spans: &[std::ops::Range<usize>],
    conditioned_inputs: &[crate::scheduler::ConditionedInput],
    fallback_prefill_rate: f64,
) -> u64 {
    scheduler
        .estimate_prefill_delta_ns(
            prompt_len,
            resident_tokens as usize,
            candidate_tokens as usize,
            prompt_logprobs,
            prefill_spans,
            conditioned_inputs,
        )
        .unwrap_or_else(|| {
            let gained = candidate_tokens.saturating_sub(resident_tokens);
            ((gained as f64 / fallback_prefill_rate.max(1.0)) * 1e9) as u64
        })
}

/// Estimated GPU prefill seconds saved by starting at `candidate_tokens` instead of
/// `resident_tokens`.
fn estimated_prefill_saved_seconds(
    scheduler: &RequestScheduler,
    spec: &RequestSpec,
    prefill_spans: &[std::ops::Range<usize>],
    conditioned_inputs: &[crate::scheduler::ConditionedInput],
    resident_tokens: u64,
    candidate_tokens: u64,
    fallback_prefill_rate: f64,
) -> f64 {
    estimated_prefill_saved_ns(
        scheduler,
        spec.prompt.len(),
        resident_tokens,
        candidate_tokens,
        spec.prompt_logprobs,
        prefill_spans,
        conditioned_inputs,
        fallback_prefill_rate,
    ) as f64
        * 1e-9
}

fn conditioned_inputs_from_images(
    images: &[crate::frontend::images::PreparedImageInput],
) -> Vec<crate::scheduler::ConditionedInput> {
    images
        .iter()
        .map(crate::frontend::images::PreparedImageInput::conditioned_input)
        .collect()
}

struct HostAdmissionProbe<'a> {
    spec: RequestSpec,
    prefill_spans: &'a [std::ops::Range<usize>],
    conditioned_images: &'a [crate::frontend::images::PreparedImageInput],
    core_parameters: &'a crate::model::CoreParameters,
    pool_lookup: Option<&'a flare_selene::pool::LookupTicket>,
    queued_plan: Option<&'a crate::scheduler::AdmissionPlan>,
    plan_refreshed: bool,
    accounting: Option<crate::scheduler::CheckpointAccounting>,
}

/// Plan the admission, look the history up in the host store above the GPU
/// checkpoint, and start a restore when the transfer beats recomputation.
fn admit_with_host_store(
    scheduler: &mut RequestScheduler,
    store: &mut dyn flare_selene::HostStore,
    probe: HostAdmissionProbe<'_>,
    prefill_rate: f64,
    row_restore_latency: &mut RowRestoreLatency,
    metrics: &super::metrics::Metrics,
    restore_wait: &mut RestoreWait,
) -> Result<(RequestHandle, Option<crate::offload::LookupOutcome>)> {
    let HostAdmissionProbe {
        spec,
        prefill_spans,
        conditioned_images,
        core_parameters,
        pool_lookup,
        queued_plan,
        plan_refreshed,
        accounting,
    } = probe;
    let plan = match (queued_plan, plan_refreshed) {
        (Some(plan), true) => plan.clone(),
        (Some(plan), false) => {
            let mut plan = plan.clone();
            scheduler.refresh_admission_plan_in_place(&mut plan)?;
            plan
        }
        (None, _) => scheduler.plan_admission_with_core_parameters(&spec, core_parameters)?,
    };
    let reused = (plan.resident_tokens() != 0)
        .then(|| plan.history().key_at(plan.resident_tokens()))
        .flatten();
    let result = (|| {
        use crate::offload::LookupOutcome;
        if plan.resident_tokens() == plan.history().token_count() {
            return Ok((scheduler.admit_planned_with_checkpoint_accounting(spec, plan, None, accounting.clone())?.handle, None));
        }
        let conditioned_inputs = conditioned_inputs_from_images(conditioned_images);
        let mut outcome = LookupOutcome::NoMatch;
        let mut before = u64::MAX;
        let selected = loop {
            let Some(hit) =
                store.lookup_for(pool_lookup, plan.history(), plan.resident_tokens(), before)
            else {
                break None;
            };
            let missing_tokens = hit.consumed_tokens.saturating_sub(plan.resident_tokens());
            let prefill_saved_seconds = estimated_prefill_saved_seconds(
                scheduler,
                &spec,
                prefill_spans,
                &conditioned_inputs,
                plan.resident_tokens(),
                hit.consumed_tokens,
                prefill_rate,
            );
            let source = row_restore_source(&hit);
            let transfer_seconds = if hit.pages == 0 {
                hit.estimated_seconds
                    .max(row_restore_latency.estimate_seconds(source))
            } else {
                hit.estimated_seconds
            };
            metrics.host_lookup_cost(missing_tokens, transfer_seconds, prefill_saved_seconds);
            if flare_selene::worth_restore(transfer_seconds, prefill_saved_seconds) {
                break Some((hit, source, transfer_seconds, prefill_saved_seconds));
            }
            // A slow pooled row-only source can be ranked ahead of an affordable local copy
            // at the same endpoint. Check the local store before shrinking `before` past it.
            if hit.pooled
                && hit.pages == 0
                && let Some(local_hit) =
                    store.lookup(plan.history(), plan.resident_tokens(), before)
                && !local_hit.pooled
                && local_hit.consumed_tokens == hit.consumed_tokens
            {
                let local_source = row_restore_source(&local_hit);
                let local_transfer_seconds = if local_hit.pages == 0 {
                    local_hit
                        .estimated_seconds
                        .max(row_restore_latency.estimate_seconds(local_source))
                } else {
                    local_hit.estimated_seconds
                };
                metrics.host_lookup_cost(
                    missing_tokens,
                    local_transfer_seconds,
                    prefill_saved_seconds,
                );
                if flare_selene::worth_restore(local_transfer_seconds, prefill_saved_seconds) {
                    break Some((
                        local_hit,
                        local_source,
                        local_transfer_seconds,
                        prefill_saved_seconds,
                    ));
                }
            }
            outcome = LookupOutcome::CostRejected;
            before = hit.consumed_tokens;
        };
        let Some((hit, source, transfer_seconds, prefill_saved_seconds)) = selected else {
            let handle = scheduler.admit_planned_with_checkpoint_accounting(spec, plan, None, accounting.clone())?.handle;
            // Lookups count once per admitted request, not per attempt of a waiting one.
            scheduler.record_host_lookup();
            return Ok((handle, Some(outcome)));
        };
        let inbound = crate::scheduler::InboundRequest {
            key: hit.key,
            consumed_tokens: hit.consumed_tokens,
            pages: hit.pages,
        };
        let admitted = match scheduler.admit_planned_with_checkpoint_accounting(spec.clone(), plan, Some(inbound), accounting.clone()) {
            Ok(admitted) => admitted,
            Err(Error::Admission(AdmissionError::Capacity(failure))) => {
                // Resource holders may release snapshot backing without another admission.
                // Bound that wait by the same restore advantage used for fetch gating.
                if scheduler.resources_in_flight()
                    && restore_wait.defer(transfer_seconds, prefill_saved_seconds)
                {
                    return Err(Error::Admission(AdmissionError::Capacity(failure)));
                }
                restore_wait.retry_at = None;
                let handle = admit_with_checkpoint_accounting(
                    scheduler,
                    spec,
                    core_parameters,
                    accounting.clone(),
                )?;
                scheduler.record_host_lookup();
                return Ok((handle, Some(LookupOutcome::CapacityRejected)));
            }
            Err(error) => return Err(error),
        };
        scheduler.record_host_lookup();
        let Some(ticket) = admitted.ticket else {
            return Ok((admitted.handle, Some(LookupOutcome::Admitted)));
        };
        let key = ticket.key;
        let row_only = hit.pages == 0;
        let admitted_accounting = scheduler.request(admitted.handle)?.checkpoint_accounting();
        if row_only {
            row_restore_latency.start(key, source);
        }
        if store.fetch(hit, ticket).is_err() {
            if row_only {
                row_restore_latency.finish(&key, false);
            }
            // No event follows a rejected fetch; this request is the ticket's only
            // waiter, so retire it and admit the request again without the store.
            scheduler.finish_inbound(key, false)?;
            return admit_with_checkpoint_accounting(
                scheduler,
                spec,
                core_parameters,
                Some(admitted_accounting),
            )
            .map(|handle| (handle, Some(LookupOutcome::EnqueueRejected)));
        }
        Ok((admitted.handle, Some(LookupOutcome::Admitted)))
    })();
    if result.is_ok() && let Some(key) = reused {
        store.reused(key);
    }
    result
}

fn clear_active_entry<'a>(
    active: &mut [Option<Active<'a>>],
    admissions: &mut [Option<crate::model::Admission>],
    preparing_image: &mut Option<RequestHandle>,
    slot: usize,
) -> Option<Active<'a>> {
    admissions[slot] = None;
    let removed = active[slot].take()?;
    // When the worker already delivered `prepared_image`, no reply remains in flight to
    // clear `preparing_image`, so releasing the slot must release the global preparation slot.
    // When `prepared_image` is `None`, any in-flight worker reply clears `preparing_image`
    // once drained by `complete_image_preparation`.
    if removed.prepared_image.is_some() {
        *preparing_image = None;
    }
    Some(removed)
}

fn cancel_stopped(
    stopped: &[RequestHandle],
    scheduler: &mut RequestScheduler,
    active: &mut [Option<Active<'_>>],
    admissions: &mut [Option<crate::model::Admission>],
    preparing_image: &mut Option<RequestHandle>,
) -> Result<()> {
    for (index, &handle) in stopped.iter().enumerate() {
        // Several tokens from one completion can encounter the same poisoned grammar.
        if stopped[..index].contains(&handle) {
            continue;
        }
        scheduler.cancel(handle)?;
        clear_active_entry(active, admissions, preparing_image, handle.slot as usize);
    }
    Ok(())
}

fn validate_sampling_admissions(
    step: &ScheduledStep,
    admissions: &[Option<crate::model::Admission>],
) -> Result<()> {
    if !step.kind.samples() {
        return Ok(());
    }
    if step.lanes.is_empty() {
        return Err("sampling submission has no request lanes".into());
    }
    for lane in &step.lanes {
        admissions
            .get(lane.request.slot as usize)
            .and_then(Option::as_ref)
            .filter(|admission| admission.handle == lane.request)
            .ok_or("sampling submission lacks its matching admission")?;
    }
    Ok(())
}

fn observe_submission(
    metrics: &super::metrics::Metrics,
    scheduler: &RequestScheduler,
    step: &ScheduledStep,
    outstanding: usize,
) -> Result<()> {
    metrics.launched(step.kind);
    let (mut constrained, mut unconstrained) = (false, false);
    for lane in &step.lanes {
        if scheduler.request(lane.request)?.grammar_constrained {
            constrained = true;
        } else {
            unconstrained = true;
        }
    }
    if constrained {
        metrics.constrained_submission(
            outstanding,
            matches!(step.kind, GraphKind::Decode | GraphKind::Speculative) && unconstrained,
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Admission, PromptData};
    use crate::scheduler::SchedulerCapabilities;

    #[test]
    fn general_sampler_handles_mixed_positive_temperatures_with_matching_epochs() {
        use crate::scheduler::ScheduledLane;

        let mut admissions: [Option<Admission>; 4] = std::array::from_fn(|slot| {
            Some(Admission {
                handle: RequestHandle {
                    slot: slot as u32,
                    generation: 17 + slot as u64,
                },
                sampling: SamplingParameters {
                    temperature: if slot == 0 { 1. } else { 0.5 },
                    top_k: 1,
                    ..Default::default()
                },
                core_parameters: Default::default(),
                max_new_tokens: 16,
                prompt: vec![7],
                data: PromptData {
                    positions: vec![[0; 3]],
                    vision_token_indices: vec![-1],
                    ..Default::default()
                },
                grammar: crate::model::AdmissionGrammar::Disabled,
                ignore_eos: false,
                prompt_logprobs: false,
            })
        });
        let lane = |slot: usize| ScheduledLane {
            request: RequestHandle {
                slot: slot as u32,
                generation: 17 + slot as u64,
            },
            start_position: 64,
            tokens: 1,
        };
        for kind in [
            GraphKind::Prefill,
            GraphKind::Decode,
            GraphKind::Resume,
            GraphKind::Speculative,
        ] {
            let mut step = ScheduledStep { draft_tokens: 0, packed_token_capacity: 0,
                kind,
                batch_capacity: 4,
                token_capacity: 1,
                mixed: None,
                lanes: vec![lane(3), lane(1)],
                requires_feedback: true,
            };
            validate_sampling_admissions(&step, &admissions).unwrap();
            let before = step.clone();
            step.lanes.push(lane(0));
            validate_sampling_admissions(&step, &admissions).unwrap();
            step.lanes.remove(2);
            assert_eq!(step, before);
            step.lanes.reverse();
            validate_sampling_admissions(&step, &admissions).unwrap();
            step.lanes[0].request.generation += 1;
            assert!(matches!(
                validate_sampling_admissions(&step, &admissions).unwrap_err(),
                Error::Execution(ExecutionError::State(_))
            ));
        }
        let mut step = ScheduledStep { draft_tokens: 0, packed_token_capacity: 0,
            kind: GraphKind::Decode,
            batch_capacity: 1,
            token_capacity: 1,
            mixed: None,
            lanes: vec![lane(0)],
            requires_feedback: false,
        };
        validate_sampling_admissions(&step, &admissions).unwrap();
        admissions[0] = None;
        assert!(validate_sampling_admissions(&step, &admissions).is_err());
        for kind in [
            GraphKind::Init,
            GraphKind::Restore,
            GraphKind::Snapshot,
            GraphKind::Vision,
        ] {
            step.kind = kind;
            validate_sampling_admissions(&step, &admissions).unwrap();
        }
    }

    #[test]
    fn grammar_metrics_count_submitted_lanes_and_ignore_unconstrained_pipeline_depth() {
        use crate::{cache::Fence, execution::CompletionRecord, scheduler::SchedulerLimits};

        fn submit(
            scheduler: &mut RequestScheduler,
            metrics: &super::super::metrics::Metrics,
            sequence: u64,
            outstanding: usize,
            kind: GraphKind,
        ) -> ScheduledPlan {
            let step = scheduler.phase_plan(kind, None);
            let fence = Fence(sequence * 2);
            scheduler.commit(&step, fence).unwrap();
            observe_submission(metrics, scheduler, &step, outstanding).unwrap();
            let mut records = vec![CompletionRecord::default(); 4];
            for lane in &step.lanes {
                let live = scheduler.request(lane.request).unwrap();
                let samples = matches!(step.kind, GraphKind::Prefill | GraphKind::Decode);
                records[lane.request.slot as usize] = CompletionRecord {
                    generation: lane.request.generation as i64,
                    submission_sequence: fence.0 as i64,
                    consumed_tokens: (lane.start_position + lane.tokens as u64) as i64,
                    generated_tokens: live.generated_tokens as i64 + i64::from(samples),
                    token_id: if samples { 17 } else { -1 },
                    status: 1,
                    ..CompletionRecord::default()
                };
            }
            scheduler
                .complete(fence, &records, Default::default())
                .unwrap();
            if step.kind.is_prefill() {
                let capture = scheduler.phase_plan(GraphKind::Snapshot, None);
                assert_eq!(capture.kind, GraphKind::Snapshot);
                let copy_fence = Fence(fence.0 + 1);
                scheduler.commit(&capture, copy_fence).unwrap();
                let mut copies = vec![CompletionRecord::default(); 4];
                for lane in &capture.lanes {
                    let live = scheduler.request(lane.request).unwrap();
                    copies[lane.request.slot as usize] = CompletionRecord {
                        generation: lane.request.generation as i64,
                        submission_sequence: copy_fence.0 as i64,
                        consumed_tokens: live.consumed_tokens as i64,
                        generated_tokens: live.generated_tokens as i64,
                        token_id: -1,
                        status: 1,
                        ..Default::default()
                    };
                }
                scheduler
                    .complete(copy_fence, &copies, Default::default())
                    .unwrap();
            }
            step
        }

        let metrics = super::super::metrics::Metrics::new(0, 0, 0, 16);
        let mut scheduler = RequestScheduler::new(
            [5; 32],
            SchedulerLimits {
                request_slots: 4,
                max_active: 4,
                max_sequence_tokens: 64,
                prefill_chunk_size: 64,
                pages: 4,
                snapshots: 40,
            },
            SchedulerCapabilities {
                completion_token_capacity: 16,
                speculative_allocations: vec![],
                vocabulary: 248320,
                page_tokens: 64,
                vision: crate::model::VisionCapabilities {
                    feature_slots: 4,
                    features_per_request: 16384,
                    max_images: 4,
                    patches_per_feature: 4,
                    patch_capacities: vec![256, 1024, 4096, 16384],
                },

                draft_pages_per_request: 1,
                completion_inputs: vec![],

                state_rows_per_request: None,
                core_parameters: vec![],
            },
        )
        .unwrap();
        scheduler
            .measured_graph_durations(&crate::scheduler::tests::duration_graphs(4))
            .unwrap();
        let spec = |token, grammar_constrained| RequestSpec {
            message_boundaries: vec![],
            prompt: vec![token],
            conditioning: vec![],
            max_new_tokens: 20,
            grammar_constrained,
            prompt_logprobs: false,
            growable_output: false,
            preserve_message_anchor: false,
        };
        let constrained = scheduler.admit(spec(7, true)).unwrap();
        assert_eq!(
            submit(&mut scheduler, &metrics, 1, 1, GraphKind::Init).kind,
            GraphKind::Init
        );
        assert_eq!(
            submit(&mut scheduler, &metrics, 2, 1, GraphKind::Prefill).kind,
            GraphKind::Prefill
        );
        let only_constrained = submit(&mut scheduler, &metrics, 3, 1, GraphKind::Decode);
        assert_eq!(only_constrained.kind, GraphKind::Decode);
        assert_eq!(only_constrained.lanes.len(), 1);
        assert!(
            metrics
                .render()
                .contains("flare_mixed_grammar_decode_steps_total 0\n")
        );

        for token in [8, 9] {
            scheduler.admit(spec(token, false)).unwrap();
        }
        assert_eq!(
            submit(&mut scheduler, &metrics, 4, 1, GraphKind::Init).kind,
            GraphKind::Init
        );
        assert_eq!(
            submit(&mut scheduler, &metrics, 5, 1, GraphKind::Prefill).kind,
            GraphKind::Prefill
        );
        assert_eq!(
            submit(&mut scheduler, &metrics, 6, 1, GraphKind::Prefill).kind,
            GraphKind::Prefill
        );
        let mixed = submit(&mut scheduler, &metrics, 7, 1, GraphKind::Decode);
        assert_eq!(mixed.kind, GraphKind::Decode);
        assert_eq!(mixed.lanes.len(), 3);
        assert!(
            metrics
                .render()
                .contains("flare_mixed_grammar_decode_steps_total 1\n")
        );
        scheduler.cancel(constrained).unwrap();
        let unconstrained = submit(&mut scheduler, &metrics, 8, 2, GraphKind::Decode);
        assert_eq!(unconstrained.kind, GraphKind::Decode);
        assert_eq!(unconstrained.lanes.len(), 2);
        assert!(!unconstrained.requires_feedback);
        let text = metrics.render();
        assert!(text.contains("flare_mixed_grammar_decode_steps_total 1\n"));
        assert!(text.contains("flare_constrained_max_inflight 1\n"));
        assert!(text.contains("flare_graph_launches_total{kind=\"decode\"} 3\n"));
    }

    fn stream(capacity: usize) -> (Incoming, Generation) {
        let (events, receiver) = async_mpsc::channel(capacity);
        let (admission, admitted) = oneshot::channel();
        let (first_token, first_token_ready) = oneshot::channel();
        let cancelled = Arc::new(AtomicBool::new(false));
        let failure = Arc::new(Mutex::new(None));
        let metrics = Arc::new(super::super::metrics::Metrics::new(0, 0, 0, 16));
        let outcome = RequestOutcome::new(metrics.clone(), false);
        let incoming = Incoming {
            _capacity: None,
            arrival_ns: super::super::observation::monotonic_ns(),
            publications: Default::default(),
            prompt: Prompt {
                tokens: vec![7],
                message_boundaries: vec![],
                data: PromptData {
                    positions: vec![[0; 3]],
                    vision_token_indices: vec![-1],
                    ..Default::default()
                },
                conditioned_inputs: vec![],
                conditioning: vec![],
                sampling: SamplingParameters::default(),
                core_parameters: Default::default(),
                max_new_tokens: 10,
                reasoning_cut: None,
                stop_sequences: vec![],
                stop_strings: vec![],
                logprobs: false,
                logprob_token_ids: vec![],
                prompt_logprobs: false,
                ignore_eos: false,
                grammar: None,
                grammar_reasoning: None,
                preserve_message_anchor: false,
            },
            events,
            admission: Mutex::new(Some(admission)),
            first_token: std::cell::Cell::new(Some(first_token)),
            cancelled: cancelled.clone(),
            failure: failure.clone(),
            outcome: outcome.clone(),
            metrics,
            observation: None,
            host_lookup: true,
            readmitted: false,
            prompt_score_end: 0,
            prompt_scored: 0,
            blocked: None,
            pool_lookup: None,
            pool_lookup_started: None,
            pool_lookup_reissued: false,
            host_lookup_outcome: None,
            pool_plan: None,
            restore_wait: RestoreWait::default(),
            grammar_reasoning_mode: None,
        };
        (
            incoming,
            Generation {
                events: receiver,
                _capacity: None,
                admission: admitted,
                first_token: Some(first_token_ready),
                cancelled,
                failure,
                outcome,
                enqueue_ns: None,
            },
        )
    }

    #[test]
    fn response_event_budget_covers_observation_scores_and_reasoning_continuation() {
        let (mut incoming, _generation) = stream(2);
        let prompt = &mut incoming.prompt;
        prompt.max_new_tokens = 1_000_000;
        assert_eq!(prompt.output_event_capacity(128, false).unwrap(), 1_000_003);
        assert_eq!(prompt.output_event_capacity(128, true).unwrap(), 2_000_003);
        prompt.reasoning_cut = Some(ReasoningCut {
            close: vec![8],
            after: 20,
            output: None,
        });
        prompt.prompt_logprobs = true;
        assert_eq!(prompt.output_event_capacity(128, true).unwrap(), 2_000_044);
        prompt.max_new_tokens = 0;
        prompt.reasoning_cut = None;
        assert_eq!(prompt.output_event_capacity(128, false).unwrap(), 128);
        assert!(prompt.output_event_capacity(usize::MAX, true).is_err());
    }

    #[test]
    fn readmission_omits_published_scores_and_preserves_the_original_prompt_end() {
        let (mut incoming, _generation) = stream(2);
        incoming.prompt_score_end = 8193;
        assert_eq!(incoming.prompt_score_range(0, 4096), 0..4097);
        incoming.prompt_scored = 4097;
        incoming.readmitted = true;
        assert!(incoming.prompt_score_range(0, 4096).is_empty());
        assert_eq!(incoming.prompt_score_range(4096, 4096), 4097..8193);
        incoming.prompt_scored = 8193;
        assert!(incoming.prompt_score_range(8192, 4096).is_empty());
    }

    #[test]
    fn only_successful_output_events_count_as_publication() {
        let (mut incoming, mut generation) = stream(2);
        incoming.observation = Some(false);
        incoming.observe_token(7, 0);
        assert_eq!(incoming.publications.get(), 0);
        incoming.emit_token(7);
        assert_eq!(incoming.publications.get(), 1);
        incoming.emit_token(8);
        assert_eq!(incoming.publications.get(), 1);
        assert!(incoming.cancelled.load(Ordering::Acquire));
        assert!(matches!(
            generation.events.try_recv(),
            Ok(GenerationEvent::ObservedToken { .. })
        ));
        assert!(matches!(
            generation.events.try_recv(),
            Ok(GenerationEvent::Token(7))
        ));
    }

    #[tokio::test]
    async fn admission_waits_for_one_choice_and_preserves_later_failures() {
        let (first, first_generation) = stream(2);
        let (second, second_generation) = stream(2);
        let mut generations = [first_generation, second_generation];
        let mut admission = Box::pin(await_admission(&mut generations));
        assert!(futures_util::poll!(&mut admission).is_pending());
        first.notify_admission(Ok(()));
        admission.await.unwrap();
        second.reject_admission(Error::admission(AdmissionError::Capacity, "full"));
        assert!(matches!(
            generations[1].events.recv().await,
            Some(GenerationEvent::AdmissionRejected(Error::Admission(
                AdmissionError::Capacity(_)
            )))
        ));
        first.fail(Error::execution(ExecutionError::Worker, "stopped"));
        assert!(matches!(
            generations[0].events.recv().await,
            Some(GenerationEvent::Error(Error::Execution(
                ExecutionError::Worker(_)
            )))
        ));
    }

    #[tokio::test]
    async fn admission_reports_rejection_and_worker_disconnect_before_output() {
        let (incoming, generation) = stream(2);
        incoming.reject_admission(Error::admission(AdmissionError::Context, "too long"));
        assert!(matches!(
            await_admission(&mut [generation]).await,
            Err(Error::Admission(AdmissionError::Context(_)))
        ));
        let (incoming, generation) = stream(2);
        drop(incoming);
        assert!(matches!(
            await_admission(&mut [generation]).await,
            Err(Error::Execution(ExecutionError::Worker(_)))
        ));
        let (incoming, generation) = stream(2);
        incoming.notify_admission(Ok(()));
        incoming.fail(Error::execution(ExecutionError::Worker, "stopped"));
        assert!(matches!(
            await_admission(&mut [generation]).await,
            Err(Error::Execution(ExecutionError::Worker(_)))
        ));
        await_admission(&mut []).await.unwrap();
    }

    fn retirement_scheduler() -> RequestScheduler {
        let mut scheduler = RequestScheduler::new(
            [3; 32],
            crate::scheduler::SchedulerLimits {
                request_slots: 2,
                max_active: 2,
                max_sequence_tokens: 64,
                prefill_chunk_size: 64,
                pages: 4,
                snapshots: 40,
            },
            SchedulerCapabilities {
                completion_token_capacity: 16,
                speculative_allocations: vec![],
                vocabulary: 6,
                page_tokens: 64,
                vision: crate::model::testing::metadata().vision,

                draft_pages_per_request: 0,
                completion_inputs: vec![],

                state_rows_per_request: None,
                core_parameters: vec![],
            },
        )
        .unwrap();
        scheduler
            .measured_graph_durations(&crate::scheduler::tests::duration_graphs(2))
            .unwrap();
        scheduler
    }

    #[test]
    fn continuation_seeds_depend_on_the_seed_and_the_preemption_point() {
        assert_eq!(continuation_seed(7, 100), continuation_seed(7, 100));
        assert_ne!(continuation_seed(7, 100), continuation_seed(7, 101));
        assert_ne!(continuation_seed(7, 100), continuation_seed(8, 100));
        assert_ne!(continuation_seed(7, 100), 7);
    }

    fn retirement_spec(grammar_constrained: bool) -> RequestSpec {
        RequestSpec {
            message_boundaries: vec![],
            prompt: vec![0],
            conditioning: vec![],
            max_new_tokens: 10,
            grammar_constrained,
            prompt_logprobs: false,
            growable_output: false,
            preserve_message_anchor: false,
        }
    }

    #[test]
    fn poisoned_grammar_vector_retires_once_and_preserves_other_request() {
        use crate::{
            cache::Fence,
            execution::{CompletionRecord, TokenVector},
        };

        let vocab: tokenizers::models::bpe::Vocab = ["a", "b", "c", "d", "x"]
            .into_iter()
            .enumerate()
            .map(|(id, token)| (token.to_owned(), id as u32))
            .collect();
        let mut tokenizer = tokenizers::Tokenizer::new(
            tokenizers::models::bpe::BPE::builder()
                .vocab_and_merges(vocab, vec![])
                .build()
                .unwrap(),
        );
        tokenizer.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
        tokenizer
            .add_special_tokens([tokenizers::AddedToken::from("<eos>", true)])
            .unwrap();
        let compiler = crate::grammar::GrammarCompiler::new(&tokenizer, 6, &[5], &[]).unwrap();
        let mut grammar = compiler.compile_lark("start: \"abcd\"").unwrap();
        grammar.advance(0).unwrap();

        let mut scheduler = retirement_scheduler();
        scheduler.enable_speculation(&[1, 4]).unwrap();
        scheduler.fixed_speculative_width(Some(4)).unwrap();
        let failed = scheduler.admit(retirement_spec(false)).unwrap();
        for (sequence, expected) in [
            (1, GraphKind::Init),
            (2, GraphKind::Prefill),
            (3, GraphKind::Snapshot),
        ] {
            let step = scheduler.plan().unwrap();
            assert_eq!(step.kind, expected);
            scheduler.commit(&step, Fence(sequence)).unwrap();
            let sampled = expected != GraphKind::Init;
            let mut records = vec![CompletionRecord::default(); 4];
            records[failed.slot as usize] = CompletionRecord {
                generation: failed.generation as i64,
                submission_sequence: sequence as i64,
                consumed_tokens: i64::from(sampled),
                generated_tokens: i64::from(sampled),
                token_id: if expected == GraphKind::Prefill {
                    0
                } else {
                    -1
                },
                status: 1,
                ..Default::default()
            };
            scheduler
                .complete(Fence(sequence), &records, Default::default())
                .unwrap();
        }
        let step = scheduler.plan().unwrap();
        assert_eq!(
            (step.kind, step.token_capacity),
            (GraphKind::Speculative, 4)
        );
        scheduler.commit(&step, Fence(4)).unwrap();
        let other = scheduler.admit(retirement_spec(false)).unwrap();
        let other_pages = scheduler
            .request(other)
            .unwrap()
            .pages()
            .collect::<Vec<_>>();
        let mut records = vec![CompletionRecord::default(); 4];
        records[failed.slot as usize] = CompletionRecord {
            generation: failed.generation as i64,
            submission_sequence: 4,
            consumed_tokens: 4,
            generated_tokens: 4,
            token_id: 2,
            status: 1,
            vector: Some(TokenVector {
                emitted_count: 3,
                offered_drafts: 3,
                accepted_drafts: 2,
                draft_cache_consumed: 3,
                verification_width: 4,
                tokens: vec![4, 1, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
                ..Default::default()
            }),
            ..Default::default()
        };
        let generated = scheduler
            .complete(Fence(4), &records, Default::default())
            .unwrap();
        assert_eq!(
            generated
                .iter()
                .map(|token| token.token)
                .collect::<Vec<_>>(),
            [4, 1, 2]
        );
        let (mut incoming, mut generation) = stream(16);
        incoming.observation = Some(false);
        incoming.prompt.grammar = Some(grammar);
        let failure_metrics = incoming.metrics.clone();
        let (other_incoming, mut other_generation) = stream(16);
        let make_active = |handle, incoming| Active {
            request: handle,
            incoming,
            last_token: None,
            next_image: 0,
            selected_images: vec![],
            prepared_image: None,
            stops: super::super::stops::TokenStops::new(vec![], 6).unwrap(),
            text_stops: None,
            held_logprobs: VecDeque::new(),
            carried: Carried::default(),
            checkpoint_accounting: Default::default(),
            reasoning: None,
            pending_grammar_park: None,
        };
        let mut active: [Option<Active<'_>>; 4] = std::array::from_fn(|_| None);
        active[failed.slot as usize] = Some(make_active(failed, incoming));
        active[other.slot as usize] = Some(make_active(other, other_incoming));
        let mut admissions: [Option<Admission>; 4] = std::array::from_fn(|_| None);
        for handle in [failed, other] {
            admissions[handle.slot as usize] = Some(Admission {
                handle,
                sampling: SamplingParameters::default(),
                core_parameters: Default::default(),
                max_new_tokens: 10,
                prompt: vec![0],
                data: PromptData {
                    positions: vec![[0; 3]],
                    vision_token_indices: vec![-1],
                    ..Default::default()
                },
                grammar: crate::model::AdmissionGrammar::Disabled,
                ignore_eos: false,
                prompt_logprobs: false,
            });
        }
        let mut stopped = Vec::new();
        for token in generated {
            let request = active[token.request.slot as usize].as_mut().unwrap();
            request.incoming.observe_token(token.token, 0);
            let error = request
                .incoming
                .prompt
                .grammar
                .as_mut()
                .unwrap()
                .advance(token.token)
                .unwrap_err();
            assert_eq!(
                error.to_string(),
                "token 4 is forbidden by the grammar mask"
            );
            request.incoming.fail(
                ExecutionError::Completion(Failure::caused_by(
                    format!("grammar advancement failed: {error}"),
                    error,
                ))
                .into(),
            );
            stopped.push(token.request);
        }
        assert_eq!(stopped, [failed; 3]);
        assert_eq!(failure_metrics.failed.load(Ordering::Relaxed), 1);
        let mut preparing_image = Some(failed);
        active[failed.slot as usize].as_mut().unwrap().prepared_image =
            Some(crate::frontend::images::ProcessedImages::default());
        cancel_stopped(
            &stopped,
            &mut scheduler,
            &mut active,
            &mut admissions,
            &mut preparing_image,
        )
        .unwrap();
        assert_eq!(preparing_image, None);
        assert!(scheduler.request(failed).is_err());
        assert!(active[failed.slot as usize].is_none());
        assert!(admissions[failed.slot as usize].is_none());
        assert_eq!(scheduler.stats().active_requests, 1);
        assert_eq!(
            scheduler
                .request(other)
                .unwrap()
                .pages()
                .collect::<Vec<_>>(),
            other_pages
        );
        assert_eq!(scheduler.request(other).unwrap().generated_tokens, 0);
        assert_eq!(active[other.slot as usize].as_ref().unwrap().request, other);
        assert_eq!(
            admissions[other.slot as usize].as_ref().unwrap().handle,
            other
        );
        assert_eq!(scheduler.plan().unwrap().lanes[0].request, other);
        assert!(matches!(
            other_generation.events.try_recv(),
            Err(async_mpsc::error::TryRecvError::Empty)
        ));
        let mut observed = Vec::new();
        let mut errors = 0;
        while let Ok(event) = generation.events.try_recv() {
            match event {
                GenerationEvent::ObservedToken {
                    token,
                    timestamp_ns: None,
                } => observed.push(token),
                GenerationEvent::Error(Error::Execution(ExecutionError::Completion(_))) => {
                    errors += 1
                }
                other => panic!("unexpected event: {other:?}"),
            }
        }
        assert_eq!(observed, [4, 1, 2]);
        assert_eq!(errors, 1);
    }

    #[test]
    fn duplicate_retirement_keeps_resources_until_pending_fence_completes() {
        use crate::{cache::Fence, execution::CompletionRecord};

        let mut scheduler = retirement_scheduler();
        let handle = scheduler.admit(retirement_spec(false)).unwrap();
        let step = scheduler.plan().unwrap();
        scheduler.commit(&step, Fence(1)).unwrap();
        let free_pages = scheduler.free_page_count();
        let free_snapshots = scheduler.free_snapshot_count();
        let mut active: [Option<Active<'_>>; 4] = std::array::from_fn(|_| None);
        let mut admissions: [_; 4] = std::array::from_fn(|_| None);
        cancel_stopped(
            &[handle, handle],
            &mut scheduler,
            &mut active,
            &mut admissions,
            &mut None,
        )
        .unwrap();
        assert_eq!(scheduler.stats().retiring_slots, 1);
        assert_eq!(scheduler.free_page_count(), free_pages);
        assert_eq!(scheduler.free_snapshot_count(), free_snapshots);
        let mut records = vec![CompletionRecord::default(); 4];
        records[handle.slot as usize] = CompletionRecord {
            generation: handle.generation as i64,
            submission_sequence: 1,
            token_id: -1,
            status: 1,
            ..Default::default()
        };
        assert!(
            scheduler
                .complete(Fence(1), &records, Default::default())
                .unwrap()
                .is_empty()
        );
        assert_eq!(scheduler.stats().retiring_slots, 0);
        assert_eq!(scheduler.free_page_count(), 4);
        assert_eq!(scheduler.free_snapshot_count(), 40);
        let reused = scheduler.admit(retirement_spec(false)).unwrap();
        assert_eq!(reused.slot, handle.slot);
        assert!(reused.generation > handle.generation);
    }

    #[test]
    fn retirement_deduplication_preserves_generation_and_first_occurrence_order() {
        let mut scheduler = retirement_scheduler();
        let first = scheduler.admit(retirement_spec(false)).unwrap();
        let second = scheduler.admit(retirement_spec(false)).unwrap();
        let different_epoch = RequestHandle {
            generation: first.generation + 1,
            ..first
        };
        let mut active: [Option<Active<'_>>; 4] = std::array::from_fn(|_| None);
        let mut admissions: [_; 4] = std::array::from_fn(|_| None);
        let error = cancel_stopped(
            &[first, first, different_epoch, second],
            &mut scheduler,
            &mut active,
            &mut admissions,
            &mut None,
        )
        .unwrap_err();
        assert!(matches!(error, Error::Execution(ExecutionError::State(_))));
        assert!(scheduler.request(first).is_err());
        assert!(scheduler.request(second).is_ok());
    }

    #[test]
    fn worker_string_stop_keeps_raw_final_token_and_suppresses_subtoken_suffix() {
        let frontend = super::super::stops::string_tests::frontend();
        let (mut incoming, mut generation) = stream(16);
        incoming.observation = Some(false);
        incoming.prompt.stop_strings = vec!["END".into()];
        let mut request = Active {
            request: RequestHandle {
                slot: 0,
                generation: 1,
            },
            incoming,
            last_token: None,
            next_image: 0,
            selected_images: vec![],
            prepared_image: None,
            stops: super::super::stops::TokenStops::new(vec![], 248320).unwrap(),
            held_logprobs: VecDeque::new(),
            text_stops: Some(
                super::super::stops::TextStops::new(&frontend, vec!["END".into()]).unwrap(),
            ),
            carried: Carried::default(),
            checkpoint_accounting: Default::default(),
            reasoning: None,
            pending_grammar_park: None,
        };
        request.incoming.observe_token(0, 0);
        assert!(!request.emit_output(0, &[248046], None).unwrap());
        request.incoming.observe_token(1, 0);
        assert!(request.emit_output(1, &[248046], None).unwrap());
        assert!(matches!(
            generation.events.try_recv(),
            Ok(GenerationEvent::ObservedToken {
                token: 0,
                timestamp_ns: None
            })
        ));
        assert!(
            matches!(generation.events.try_recv(), Ok(GenerationEvent::Protocol(pieces)) if pieces == vec![crate::output::Piece::Token(0),crate::output::Piece::Text("before".into())])
        );
        assert!(matches!(
            generation.events.try_recv(),
            Ok(GenerationEvent::ObservedToken {
                token: 1,
                timestamp_ns: None
            })
        ));
        assert!(generation.events.try_recv().is_err());
        assert_eq!(
            request.text_stops.as_mut().unwrap().finish(None).unwrap(),
            (vec![], true)
        );
    }

    #[test]
    fn an_undersized_event_budget_cancels_and_preserves_the_first_failure() {
        let (incoming, mut generation) = stream(2);
        incoming.emit_token(11);
        incoming.emit_token(12);
        assert!(!incoming.cancelled.load(Ordering::Acquire));
        incoming.emit_token(13);
        incoming.emit_token(14);
        incoming.fail("a later shutdown error".into());
        assert!(incoming.cancelled.load(Ordering::Acquire));
        assert_eq!(incoming.metrics.failed.load(Ordering::Relaxed), 1);
        assert_eq!(
            generation.failure().to_string(),
            "generation exceeded its output event budget"
        );
        assert!(matches!(
            generation.events.try_recv(),
            Ok(GenerationEvent::Token(11))
        ));
        assert!(matches!(
            generation.events.try_recv(),
            Ok(GenerationEvent::Token(12))
        ));
        assert!(matches!(
            generation.events.try_recv(),
            Err(async_mpsc::error::TryRecvError::Empty)
        ));
    }

    #[test]
    fn observations_keep_raw_stop_and_eos_ids_without_changing_visible_tokens() {
        let (mut incoming, mut generation) = stream(16);
        incoming.observe_token(9, 0);
        assert!(matches!(
            generation.events.try_recv(),
            Err(async_mpsc::error::TryRecvError::Empty)
        ));
        incoming.observation = Some(false);
        let mut stops =
            super::super::stops::TokenStops::new(vec![vec![10, 248046]], 248320).unwrap();
        for token in [9, 10, 248046] {
            incoming.observe_token(token, 0);
            let (visible, _) = stops.push(token);
            for value in visible {
                incoming.emit_token(value);
            }
        }
        assert!(matches!(
            generation.events.try_recv(),
            Ok(GenerationEvent::ObservedToken {
                token: 9,
                timestamp_ns: None
            })
        ));
        assert!(matches!(
            generation.events.try_recv(),
            Ok(GenerationEvent::Token(9))
        ));
        assert!(matches!(
            generation.events.try_recv(),
            Ok(GenerationEvent::ObservedToken {
                token: 10,
                timestamp_ns: None
            })
        ));
        assert!(matches!(
            generation.events.try_recv(),
            Ok(GenerationEvent::ObservedToken {
                token: 248046,
                timestamp_ns: None
            })
        ));
        assert!(matches!(
            generation.events.try_recv(),
            Err(async_mpsc::error::TryRecvError::Empty)
        ));
        assert!(!incoming.cancelled.load(Ordering::Acquire));
    }

    #[test]
    fn observation_timestamps_are_monotonic_and_count_toward_the_event_budget() {
        let (mut incoming, mut generation) = stream(2);
        incoming.observation = Some(true);
        let start = super::super::observation::monotonic_ns();
        incoming.observe_token(248044, 0);
        incoming.observe_token(17, 0);
        incoming.observe_token(18, 0);
        assert!(incoming.cancelled.load(Ordering::Acquire));
        let mut previous = start;
        for expected in [248044, 17] {
            let GenerationEvent::ObservedToken {
                token,
                timestamp_ns: Some(timestamp),
            } = generation.events.try_recv().unwrap()
            else {
                panic!("missing raw observation")
            };
            assert_eq!(token, expected);
            assert!(timestamp >= previous);
            previous = timestamp;
        }
        assert!(matches!(
            generation.failure(),
            Error::Execution(ExecutionError::Completion(_))
        ));
    }

    #[test]
    fn outcome_terminal_budget_overflow_and_deferred_drop_orderings() {
        let finished_event = || GenerationEvent::Finished {
            prompt_tokens: 1,
            generated_tokens: 2,
            reused_prompt_tokens: 0,
            reason: "stop",
            stop_sequence: None,
            termination: crate::output::Termination::Eos,
        };

        // Event-budget overflow during token emission or terminal `Finished`
        // emission must record `failed` (never `completed` or `cancelled`) for
        // both direct (`defer_completion = false`) and deferred (`true`) streams.
        for defer_completion in [false, true] {
            // Overflow on the terminal `Finished` event itself.
            let (mut incoming, mut generation) = stream(2);
            let outcome = RequestOutcome::new(incoming.metrics.clone(), defer_completion);
            incoming.outcome = outcome.clone();
            generation.outcome = outcome;
            incoming.emit_token(1);
            incoming.emit_token(2);
            incoming.emit_finished(finished_event());
            assert!(incoming.cancelled.load(Ordering::Acquire));
            incoming.record_cancelled();
            assert_eq!(
                generation.failure().to_string(),
                "generation exceeded its output event budget"
            );
            assert_eq!(incoming.metrics.failed.load(Ordering::Relaxed), 1);
            assert_eq!(incoming.metrics.completed.load(Ordering::Relaxed), 0);
            assert_eq!(incoming.metrics.cancelled.load(Ordering::Relaxed), 0);
            // Draining buffered tokens and dropping `generation` must not double-count.
            assert!(matches!(generation.events.try_recv(), Ok(GenerationEvent::Token(1))));
            assert!(matches!(generation.events.try_recv(), Ok(GenerationEvent::Token(2))));
            assert!(generation.events.try_recv().is_err());
            drop(generation);
            assert_eq!(incoming.metrics.failed.load(Ordering::Relaxed), 1);
            assert_eq!(incoming.metrics.completed.load(Ordering::Relaxed), 0);
            assert_eq!(incoming.metrics.cancelled.load(Ordering::Relaxed), 0);

            // Overflow on a trailing stop token just before `emit_finished` must
            // suppress the terminal `Finished` event even if space later opens.
            let (mut incoming, mut generation) = stream(1);
            let outcome = RequestOutcome::new(incoming.metrics.clone(), defer_completion);
            incoming.outcome = outcome.clone();
            generation.outcome = outcome;
            incoming.emit_token(1);
            incoming.emit_token(2);
            assert!(matches!(generation.events.try_recv(), Ok(GenerationEvent::Token(1))));
            incoming.emit_finished(finished_event());
            assert!(generation.events.try_recv().is_err());
            assert_eq!(incoming.metrics.failed.load(Ordering::Relaxed), 1);
            assert_eq!(incoming.metrics.completed.load(Ordering::Relaxed), 0);
            assert_eq!(incoming.metrics.cancelled.load(Ordering::Relaxed), 0);
        }

        // Deferred reader drop without output validation settles as `cancelled`
        // regardless of whether the drop precedes or follows worker completion.
        for drop_first in [false, true] {
            let metrics = Arc::new(super::super::metrics::Metrics::new(0, 0, 0, 16));
            let outcome = RequestOutcome::new(metrics.clone(), true);
            if drop_first {
                outcome.on_reader_drop();
                outcome.record_generated();
            } else {
                outcome.record_generated();
                outcome.on_reader_drop();
            }
            assert_eq!(metrics.cancelled.load(Ordering::Relaxed), 1);
            assert_eq!(metrics.completed.load(Ordering::Relaxed), 0);
            assert_eq!(metrics.failed.load(Ordering::Relaxed), 0);
        }

        // Direct callers (`defer_completion = false`) still count worker
        // completion as `completed` even if the reader dropped concurrently.
        let metrics = Arc::new(super::super::metrics::Metrics::new(0, 0, 0, 16));
        let outcome = RequestOutcome::new(metrics.clone(), false);
        outcome.on_reader_drop();
        outcome.record_generated();
        assert_eq!(metrics.completed.load(Ordering::Relaxed), 1);
        assert_eq!(metrics.cancelled.load(Ordering::Relaxed), 0);
        assert_eq!(metrics.failed.load(Ordering::Relaxed), 0);

        // Output failure settles as `failed` whether it runs before or after worker
        // completion, and blocks any subsequent worker cancellation or completion.
        for generated_first in [false, true] {
            let metrics = Arc::new(super::super::metrics::Metrics::new(0, 0, 0, 16));
            let outcome = RequestOutcome::new(metrics.clone(), true);
            if generated_first {
                outcome.record_generated();
            }
            outcome.record_failed();
            outcome.record_generated();
            outcome.record_cancelled();
            outcome.record_completed();
            outcome.on_reader_drop();
            assert_eq!(metrics.failed.load(Ordering::Relaxed), 1);
            assert_eq!(metrics.completed.load(Ordering::Relaxed), 0);
            assert_eq!(metrics.cancelled.load(Ordering::Relaxed), 0);
        }
    }

    #[test]
    fn outcome_concurrent_worker_and_consumer_transitions_record_exactly_one_metric() {
        use std::sync::Barrier;

        #[derive(Clone, Copy)]
        enum WorkerOp {
            Generated,
            Cancelled,
            Failed,
        }
        #[derive(Clone, Copy)]
        enum ConsumerOp {
            Complete,
            Fail,
            Drop,
        }

        let worker_ops = [WorkerOp::Generated, WorkerOp::Cancelled, WorkerOp::Failed];
        let consumer_ops = [ConsumerOp::Complete, ConsumerOp::Fail, ConsumerOp::Drop];

        for defer_completion in [false, true] {
            for &w_op in &worker_ops {
                for &c_op in &consumer_ops {
                    for _ in 0..128 {
                        let metrics = Arc::new(super::super::metrics::Metrics::new(0, 0, 0, 16));
                        let outcome = RequestOutcome::new(metrics.clone(), defer_completion);
                        let barrier = Barrier::new(2);
                        std::thread::scope(|scope| {
                            let worker_outcome = outcome.clone();
                            let b1 = &barrier;
                            scope.spawn(move || {
                                b1.wait();
                                match w_op {
                                    WorkerOp::Generated => worker_outcome.record_generated(),
                                    WorkerOp::Cancelled => worker_outcome.record_cancelled(),
                                    WorkerOp::Failed => worker_outcome.record_failed(),
                                }
                            });
                            let consumer_outcome = outcome.clone();
                            let b2 = &barrier;
                            scope.spawn(move || {
                                b2.wait();
                                match c_op {
                                    ConsumerOp::Complete => consumer_outcome.record_completed(),
                                    ConsumerOp::Fail => consumer_outcome.record_failed(),
                                    ConsumerOp::Drop => consumer_outcome.on_reader_drop(),
                                }
                            });
                        });
                        let counts = (
                            metrics.completed.load(Ordering::Relaxed),
                            metrics.cancelled.load(Ordering::Relaxed),
                            metrics.failed.load(Ordering::Relaxed),
                        );
                        assert_eq!(
                            counts.0 + counts.1 + counts.2,
                            1,
                            "expected exactly one counter increment for defer={defer_completion}, counts={counts:?}"
                        );
                        if defer_completion {
                            if matches!((w_op, c_op), (WorkerOp::Generated, ConsumerOp::Drop)) {
                                assert_eq!(counts, (0, 1, 0));
                            }
                            if matches!((w_op, c_op), (WorkerOp::Generated, ConsumerOp::Fail)) {
                                assert_eq!(counts, (0, 0, 1));
                            }
                            if matches!((w_op, c_op), (WorkerOp::Generated, ConsumerOp::Complete)) {
                                assert_eq!(counts, (1, 0, 0));
                            }
                        } else if matches!((w_op, c_op), (WorkerOp::Generated, ConsumerOp::Drop)) {
                            assert_eq!(counts, (1, 0, 0));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn disconnected_output_cancels_without_reporting_an_execution_failure() {
        let (incoming, generation) = stream(2);
        let failure = generation.failure.clone();
        drop(generation);
        assert!(incoming.cancelled.load(Ordering::Acquire));
        incoming.emit_token(11);
        assert_eq!(incoming.metrics.failed.load(Ordering::Relaxed), 0);
        assert!(failure.lock().unwrap().is_none());
    }

    #[test]
    fn resource_rejection_is_distinct_from_execution_failure_and_retains_first_error() {
        let mut scheduler = RequestScheduler::new(
            [7; 32],
            crate::scheduler::SchedulerLimits {
                request_slots: 2,
                max_active: 2,
                max_sequence_tokens: 64,
                prefill_chunk_size: 64,
                pages: 1,
                snapshots: 2,
            },
            SchedulerCapabilities {
                completion_token_capacity: 16,
                speculative_allocations: vec![],
                vocabulary: 248320,
                page_tokens: 64,
                vision: crate::model::VisionCapabilities {
                    feature_slots: 4,
                    features_per_request: 16384,
                    max_images: 4,
                    patches_per_feature: 4,
                    patch_capacities: vec![256, 1024, 4096, 16384],
                },

                draft_pages_per_request: 1,
                completion_inputs: vec![],

                state_rows_per_request: None,
                core_parameters: vec![],
            },
        )
        .unwrap();
        let spec = || RequestSpec {
            message_boundaries: vec![],
            prompt: vec![7],
            conditioning: vec![],
            max_new_tokens: 10,
            grammar_constrained: false,
            prompt_logprobs: false,
            growable_output: false,
            preserve_message_anchor: false,
        };
        let active = scheduler.admit(spec()).unwrap();
        let rejected = scheduler.admit(spec()).unwrap_err();
        let (incoming, mut generation) = stream(2);
        incoming.reject_admission(rejected.clone());
        incoming.fail("later runtime error".into());
        assert!(matches!(
            generation.events.try_recv(),
            Ok(GenerationEvent::AdmissionRejected(message)) if matches!(message, Error::Admission(AdmissionError::Capacity(_))) && message.to_string() == rejected.to_string()
        ));
        assert!(matches!(
            generation.events.try_recv(),
            Err(async_mpsc::error::TryRecvError::Empty)
        ));
        assert!(matches!(
            generation.failure(),
            Error::Admission(AdmissionError::Capacity(_))
        ));
        assert_eq!(generation.failure().to_string(), rejected.to_string());
        assert_eq!(incoming.metrics.failed.load(Ordering::Relaxed), 1);
        assert_eq!(scheduler.stats().active_requests, 1);
        assert_eq!(scheduler.free_page_count(), 0);
        assert_eq!(scheduler.free_snapshot_count(), 2);

        let (execution, mut generation) = stream(2);
        execution.fail(rejected.clone());
        assert!(matches!(
            generation.events.try_recv(),
            Ok(GenerationEvent::Error(message)) if matches!(message, Error::Admission(AdmissionError::Capacity(_))) && message.to_string() == rejected.to_string()
        ));
        scheduler.cancel(active).unwrap();
        assert_eq!(scheduler.free_page_count(), 1);
        assert_eq!(scheduler.free_snapshot_count(), 2);
    }

    #[cfg(unix)]
    #[test]
    fn rank_process_offload_gate_accepts_joined_pool_only_and_rejects_single_process() {
        use flare_selene::{
            offload::{self, Binding as SeleneBinding, PrefixCacheOffload, PrepareInputs, Startup},
            pool::{Budget, PoolBuilder, PoolOffer, PoolOptions, pool_peer, pool_rank_zero},
            testing::{IdentityRegistrar, geometry},
        };
        use std::{
            net::{TcpListener, TcpStream},
            sync::Arc,
        };

        let make_stream = || {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let client = TcpStream::connect(addr).unwrap();
            let (server, _) = listener.accept().unwrap();
            (
                crate::execution::RankStream::Tcp(server),
                crate::execution::RankStream::Tcp(client),
            )
        };

        // 1. None offload is always allowed with RankPeers::Processes.
        let (s0, _c0) = make_stream();
        let peers_one = crate::execution::RankPeers::Processes(vec![s0]);
        assert!(validate_rank_process_offload(Some(&peers_one), None).is_ok());

        // 2. Single-process memory store is rejected with RankPeers::Processes,
        //    and allowed when peers is None.
        let geo = geometry(64, &[("kv", 4096)], 4096);
        let mem_layout = flare_selene::Layout::new(std::slice::from_ref(&geo)).unwrap();
        let mem_prep = offload::prepare_with_inputs(
            &PrefixCacheOffload {
                memory_bytes: Some(mem_layout.page_record_bytes * 4),
                compression: offload::KvCompression::Cpu,
                ..Default::default()
            },
            [5; 32],
            vec![geo.clone()],
            vec![(0, 0)],
            PrepareInputs {
                max_active: 1,
                input_staging: 0,
                shard: None,
                integrated: false,
                max_sequence_pages: None,
            },
            &IdentityRegistrar,
        )
        .unwrap();
        let mem_shared = mem_prep.into_shared().unwrap();
        let mem_binding =
            crate::offload::Binding::new(SeleneBinding::new(mem_shared, 0), Vec::new(), None);
        assert!(validate_rank_process_offload(None, Some(&mem_binding)).is_ok());
        let err = validate_rank_process_offload(Some(&peers_one), Some(&mem_binding))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("the host prefix store requires every rank in one process"),
            "{err}"
        );

        // 3. Multi-host pool-only binding: rejected before join_rank_zero,
        //    accepted for exact peer count after join_rank_zero, rejected for mismatched count.
        let mut manager = selene_manager::testing::Manager::new();
        manager.run();
        let pool_opts = PoolOptions {
            address: manager.address(),
            ca: None,
        };
        let fp = flare_selene::geometry::fingerprint(std::slice::from_ref(&geo));
        let offer0 = PoolOffer {
            enabled: true,
            identity: [6; 32],
            layout: fp,
            codec_profile: None,
            rank: 0,
            world: 2,
            gpu_uuid: [1; 16],
        };
        let offer1 = PoolOffer {
            enabled: true,
            identity: [6; 32],
            layout: fp,
            codec_profile: None,
            rank: 1,
            world: 2,
            gpu_uuid: [2; 16],
        };
        let records = vec![offer0.encode(), offer1.encode()];
        let (tx, rx) = std::sync::mpsc::channel::<Vec<u8>>();
        let peer_records = records.clone();
        let peer_peers_handle = std::thread::spawn(move || {
            pool_peer(offer1, &peer_records, || {
                Ok(vec![rx.recv().unwrap(), Vec::new()])
            })
            .unwrap()
            .unwrap()
        });
        let addr: std::net::SocketAddr = "127.0.0.1:1".parse().unwrap();
        let zero_peers = pool_rank_zero(offer0, &records, &[(addr, addr)], |mut offers| {
            tx.send(offers.remove(1)).unwrap();
            Ok(())
        })
        .unwrap()
        .unwrap();
        let peer_peers = peer_peers_handle.join().unwrap();

        let peer_pool_opts = pool_opts.clone();
        let peer_geo = geo.clone();
        let peer_handle = std::thread::spawn(move || {
            let (mut pool, _) = PoolBuilder {
                options: &peer_pool_opts,
                identity: [6; 32],
                geometry: std::slice::from_ref(&peer_geo),
                gpu_uuids: vec![[2; 16]],
                registration_context: 1,
                budget: Budget {
                    host: Ok(u64::MAX),
                    devices: vec![(u64::MAX, false)],
                },
                peers: Some(peer_peers),
                disk: false,
            }
            .start(Arc::new(IdentityRegistrar))
            .unwrap();
            pool.close().unwrap();
        });

        struct NoCopies;
        impl offload::CopierFactory for NoCopies {
            fn mapped(
                &self,
                _: &[(usize, i32)],
                _: Vec<flare_selene::CacheGeometry>,
                _: &flare_selene::slab::SlabPool,
            ) -> flare_selene::Result<flare_selene::SharedCopier> {
                panic!("no mapped copier expected")
            }
            fn unmapped(
                &self,
                _: &[(usize, i32)],
                _: Vec<flare_selene::CacheGeometry>,
            ) -> flare_selene::Result<Box<dyn flare_selene::PageCopier>> {
                panic!("no unmapped copier expected")
            }
        }

        let mut startup = Startup::default();
        startup
            .start_pool(
                PoolBuilder {
                    options: &pool_opts,
                    identity: [6; 32],
                    geometry: std::slice::from_ref(&geo),
                    gpu_uuids: vec![[1; 16]],
                    registration_context: 0,
                    budget: Budget {
                        host: Ok(u64::MAX),
                        devices: vec![(u64::MAX, false)],
                    },
                    peers: Some(zero_peers),
                    disk: false,
                },
                Arc::new(IdentityRegistrar),
                Ok,
            )
            .unwrap();
        let prep = offload::prepare_with_inputs(
            &PrefixCacheOffload {
                memory_bytes: Some(0),
                pool: Some(pool_opts),
                ..Default::default()
            },
            [6; 32],
            vec![geo],
            vec![(0, 0)],
            PrepareInputs {
                max_active: 1,
                input_staging: 0,
                shard: Some((0, 2)),
                integrated: false,
                max_sequence_pages: None,
            },
            &IdentityRegistrar,
        )
        .unwrap();
        startup.attach(prep, &NoCopies).unwrap();
        let pool_binding =
            crate::offload::Binding::new(startup.binding(0).unwrap(), Vec::new(), None);

        // Before join_rank_zero: rejected with the single-process error.
        let pre_join_err = validate_rank_process_offload(Some(&peers_one), Some(&pool_binding))
            .unwrap_err()
            .to_string();
        assert!(
            pre_join_err.contains("the host prefix store requires every rank in one process"),
            "{pre_join_err}"
        );

        // Join rank zero with 1 peer agreeing no disk store.
        let summary = offload::sharded::join_rank_zero(startup.shared(), &[(addr, addr)], |_| {
            Ok(vec![Vec::new(), vec![0]])
        })
        .unwrap();
        assert_eq!(summary.as_deref(), Some("pool only, restores only"));

        // After join_rank_zero: accepted for 1 peer, rejected for 2 peers.
        assert!(validate_rank_process_offload(Some(&peers_one), Some(&pool_binding)).is_ok());
        let (s1, _c1) = make_stream();
        let (s2, _c2) = make_stream();
        let peers_two = crate::execution::RankPeers::Processes(vec![s1, s2]);
        let mismatch_err = validate_rank_process_offload(Some(&peers_two), Some(&pool_binding))
            .unwrap_err()
            .to_string();
        assert!(
            mismatch_err.contains("the host prefix store requires every rank in one process"),
            "{mismatch_err}"
        );

        peer_handle.join().unwrap();
    }

    #[test]
    fn idle_intake_coalescing_zero_wait_solo_and_batches_concurrent_siblings() {
        // 1. Solo request (`frontend_preparing == 0`) exits immediately with ~0 wait.
        let (_tx0, rx0) = mpsc::sync_channel::<u32>(8);
        let inflight0 = AtomicUsize::new(0);
        let t0 = std::time::Instant::now();
        let mut got0 = Vec::new();
        coalesce_idle_intake(&rx0, &inflight0, std::time::Duration::from_millis(50), |v| {
            got0.push(v);
        });
        assert!(got0.is_empty());
        assert!(
            t0.elapsed() < std::time::Duration::from_millis(5),
            "solo request must not wait in idle intake coalescing"
        );

        // 2. Concurrent sibling still preparing (`inflight == 1`) arrives 2 ms later ->
        //    coalesced into the same batch and exits promptly before the 50 ms cap.
        let (tx1, rx1) = mpsc::sync_channel::<u32>(8);
        let inflight1 = Arc::new(AtomicUsize::new(1));
        let inflight1_bg = Arc::clone(&inflight1);
        let sibling = thread::spawn(move || {
            thread::sleep(std::time::Duration::from_millis(2));
            inflight1_bg.fetch_sub(1, Ordering::Release);
            tx1.send(2).unwrap();
        });
        let t1 = std::time::Instant::now();
        let mut got1 = vec![1u32];
        coalesce_idle_intake(&rx1, &inflight1, std::time::Duration::from_millis(400), |v| {
            got1.push(v);
        });
        sibling.join().unwrap();
        assert_eq!(got1, vec![1, 2]);
        assert!(
            t1.elapsed() < std::time::Duration::from_millis(200),
            "coalescing must exit immediately once sibling finishes preparing (took {:?})",
            t1.elapsed()
        );

        // 3. Aborted sibling drops `inflight` to 0 without sending -> exits promptly on poll slice.
        let (_tx2, rx2) = mpsc::sync_channel::<u32>(8);
        let inflight2 = Arc::new(AtomicUsize::new(1));
        let inflight2_bg = Arc::clone(&inflight2);
        let aborted = thread::spawn(move || {
            thread::sleep(std::time::Duration::from_millis(2));
            inflight2_bg.fetch_sub(1, Ordering::Release);
        });
        let t2 = std::time::Instant::now();
        let mut got2 = Vec::new();
        coalesce_idle_intake(&rx2, &inflight2, std::time::Duration::from_millis(400), |v| {
            got2.push(v);
        });
        aborted.join().unwrap();
        assert!(got2.is_empty());
        assert!(
            t2.elapsed() < std::time::Duration::from_millis(200),
            "aborted sibling must wake coalescing early (took {:?})",
            t2.elapsed()
        );

        // 4. Slow sibling exceeding budget is bounded by `budget` (5 ms).
        let (_tx3, rx3) = mpsc::sync_channel::<u32>(8);
        let inflight3 = AtomicUsize::new(1);
        let t3 = std::time::Instant::now();
        coalesce_idle_intake(&rx3, &inflight3, IDLE_INTAKE_COALESCE, |_| {});
        assert!(
            t3.elapsed() >= std::time::Duration::from_millis(4)
                && t3.elapsed() < std::time::Duration::from_millis(150),
            "slow sibling wait must be bounded by IDLE_INTAKE_COALESCE ({:?})",
            t3.elapsed()
        );
    }

    #[test]
    fn bounded_elastic_grow_caps_per_tick_under_load_and_when_idle() {
        let ends: Vec<u32> = (25..=64).collect();
        // Busy defaults to 1 band/tick; idle defaults to 2 bands/tick (never jumping all 40 bands).
        assert_eq!(bounded_elastic_grow_slots(24, &ends, 1, 2, true), 25);
        assert_eq!(bounded_elastic_grow_slots(24, &ends, 2, 4, true), 26);
        assert_eq!(bounded_elastic_grow_slots(24, &ends, 1, 2, false), 26);
        assert_eq!(bounded_elastic_grow_slots(24, &ends, 1, 4, false), 28);
        assert_eq!(bounded_elastic_grow_slots(24, &[], 1, 2, true), 24);
        assert_eq!(bounded_elastic_grow_slots(24, &[], 1, 2, false), 24);

        // Multi-tick idle grow walks smoothly from S=24 to S=64 in 20 bounded 2-band ticks.
        let mut current = 24u32;
        let mut ticks = 0u32;
        while current < 64 {
            let remaining: Vec<u32> = ((current + 1)..=64).collect();
            let next = bounded_elastic_grow_slots(current, &remaining, 1, 2, false);
            assert!(next > current && next - current <= 2);
            current = next;
            ticks += 1;
        }
        assert_eq!(current, 64);
        assert_eq!(ticks, 20);

        // Coarse 16-slot bands: idle default 2 * 16 = 32 slots/tick (2 bands), busy 1 band.
        let coarse_ends = [48, 64, 80, 96];
        assert_eq!(bounded_elastic_grow_slots(32, &coarse_ends, 1, 32, true), 48);
        assert_eq!(bounded_elastic_grow_slots(32, &coarse_ends, 16, 32, true), 48);
        assert_eq!(bounded_elastic_grow_slots(32, &coarse_ends, 32, 32, true), 64);
        assert_eq!(bounded_elastic_grow_slots(32, &coarse_ends, 16, 32, false), 64);
        assert_eq!(bounded_elastic_grow_slots(32, &coarse_ends, 16, 64, false), 96);
    }

    #[test]
    fn elastic_cold_decode_pacing_fires_below_num_experts_including_s_max_and_mixed_prefill() {
        assert!(should_enable_elastic_cold_decode_pacing(60, 64, 1));
        assert!(should_enable_elastic_cold_decode_pacing(48, 64, 4));
        assert!(should_enable_elastic_cold_decode_pacing(24, 64, 8));
        assert!(!should_enable_elastic_cold_decode_pacing(48, 64, 0));
        assert!(!should_enable_elastic_cold_decode_pacing(64, 64, 16));
    }
}

#[cfg(test)]
#[path = "runtime/phase_tests.rs"]
mod phase_tests;

#[cfg(all(test, feature = "runtime-core"))]
mod prompt_tests;
