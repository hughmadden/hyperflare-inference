/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use std::{
    collections::{HashMap, HashSet, VecDeque, hash_map::Entry},
    sync::{
        Arc, Condvar, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU8, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
};

use tokio::sync::{mpsc as async_mpsc, oneshot};

#[cfg(all(feature = "runtime-core", target_os = "linux"))]
mod cost_cache;

use crate::{
    AdmissionError, Error, ExecutionError, Failure, Result, Shutdown,
    cache::{ConditioningEvent, PrefixCacheWritePolicy},
    execution::{ExecutionManifest, GraphKind, RankExecutor, SamplingMode},
    model::{ModelConfig, SamplingParameters},
    scheduler::{
        RequestHandle, RequestPhase, RequestScheduler, RequestSpec, ScheduledPlan, ScheduledStep,
    },
    server::metrics::FinishReason,
};

#[derive(Clone)]
pub struct Prompt {
    pub tokens: Vec<u32>,
    /// Tokenized OpenAI `prediction` content, used only for host copy drafting.
    pub prediction_tokens: Vec<u32>,
    /// Sorted token counts of exact rendered message prefixes.
    pub message_boundaries: Vec<usize>,
    pub data: crate::model::PromptData,
    pub conditioned_inputs: Vec<crate::frontend::images::PreparedImageInput>,
    pub conditioning: Vec<ConditioningEvent>,
    pub sampling: SamplingParameters,
    pub core_parameters: crate::model::CoreParameters,
    pub max_new_tokens: u32,
    pub reasoning_cut: Option<ReasoningCut>,
    pub thinking_loop_guard: super::ThinkingLoopGuardMode,
    pub thinking_loop_close: Vec<u32>,
    /// Output parser configuration cloned for protocol-accurate `reasoning_open()` tracking
    /// when `thinking_loop_guard` is active without a hard `reasoning_cut`.
    pub thinking_loop_output: Option<crate::output::OutputConfig>,
    pub stop_sequences: Vec<Vec<u32>>,
    pub stop_strings: Vec<String>,
    pub grammar: Option<crate::grammar::RequestGrammar>,
    /// Whether generation starts in the reasoning channel. `None` assumes direct
    /// prompts start in reasoning when the frontend declares a reasoning contract.
    pub reasoning_start: Option<bool>,
    /// Implicit reasoning-end markers recognized under the request's active tool
    /// configuration and token identity rules.
    pub(crate) reasoning_end_markers: Vec<crate::server::ReasoningEndMarker>,
    /// Whether an explicit reasoning close marker may match its ordinary text
    /// spelling when no close control token is configured.
    pub(crate) reasoning_close_spelling: bool,
    /// Lazy O(1) TMLv0 frame-protocol guard for unconstrained TMLv0 requests.
    pub(crate) tml_guard: Option<crate::output::tml::TmlFrameGuard>,
    /// Generate through end-of-sequence tokens until the output limit, as vLLM's `ignore_eos`.
    pub ignore_eos: bool,
    /// Optional namespace key isolating prefix-cache reuse between requests, as vLLM's `cache_salt`.
    pub cache_salt: Option<String>,
    /// Per-request prefix-cache write ceiling derived from HTTP `Cache-Control`.
    pub cache_write_policy: PrefixCacheWritePolicy,
    pub logprobs: bool,
    pub logprob_token_ids: Vec<u32>,
    pub prompt_logprobs: bool,
    /// Prefill the prompt and publish a prompt-end `Anchor` checkpoint without
    /// generating output tokens (`max_new_tokens == 0`, zero age price).
    pub prefill_only: bool,
    /// Retain the last eligible interior message boundary as the conversation anchor
    /// under nonzero `checkpoint_extra_work_fraction`.
    pub preserve_message_anchor: bool,
    /// Defer splitting an observed ephemeral-tail anchor on cached continuations when the
    /// split overhead exceeds the newly added prefix's marginal prefill duration.
    pub defer_uneconomical_anchor: bool,
    /// Active weight-overlay digests mixed into this request's prefix-cache root hash.
    pub overlay_digest: crate::cache::OverlayDigest,
    /// RAII slot lease keeping the referenced LoRA slot pinned while this request is live.
    pub(crate) overlay_lease: Option<Arc<super::overlays::OverlaySlotLease>>,
    /// Validated, canonicalized half-open `[start_pos, end_pos)` untrusted token intervals.
    pub untrusted_spans: Vec<[u32; 2]>,
    /// Marks exclusive observatory `ScoredPrefill` probes so concurrent non-probe `ScoredPrefill`
    /// traffic is deferred while probe/patch device buffers are armed.
    pub observatory_probe: bool,
    /// Internal observatory execution controls (exclusive steering fence, 1-token decode lock,
    /// live tap suppression, and forced prompt-end checkpointing).
    pub(crate) observatory_flags: super::observatory::ObservatoryPromptFlags,
    /// Optional per-request BF16 live-tap capture sink (`[steps, num_taps, hidden_dim]`).
    pub(crate) tap_recorder: Option<Arc<Mutex<Vec<u8>>>>,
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

const SPEECH_CACHE_SALT_PREFIX: &str = "flare-speech-v1:";
const RAW_CACHE_SALT_ESCAPE_PREFIX: &str = "flare-raw-v1:";

fn fanout_prompt_hash(incoming: &Incoming) -> u64 {
    use std::hash::{Hash, Hasher};
    let prompt = &incoming.prompt;
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    prompt.tokens.hash(&mut hasher);
    prompt.conditioning.len().hash(&mut hasher);
    for event in &prompt.conditioning {
        event.position.hash(&mut hasher);
        event.identity.hash(&mut hasher);
    }
    prompt.core_parameters.len().hash(&mut hasher);
    for (name, value) in &prompt.core_parameters {
        name.hash(&mut hasher);
        let bits = if *value == 0.0 {
            0.0f32.to_bits()
        } else {
            value.to_bits()
        };
        bits.hash(&mut hasher);
    }
    incoming.effective_cache_salt().hash(&mut hasher);
    prompt.overlay_digest.hash(&mut hasher);
    prompt.untrusted_spans.hash(&mut hasher);
    hasher.finish()
}

/// Escapes a caller-supplied prefix-cache salt when it collides with a reserved
/// internal namespace prefix, matching `Prompt::derive_cache_salt` for text prompts.
pub(crate) fn escape_raw_cache_salt(salt: Option<&str>) -> Option<std::borrow::Cow<'_, str>> {
    let salt = salt.filter(|s| !s.is_empty())?;
    if salt.starts_with(SPEECH_CACHE_SALT_PREFIX) || salt.starts_with(RAW_CACHE_SALT_ESCAPE_PREFIX)
    {
        Some(std::borrow::Cow::Owned(format!(
            "{RAW_CACHE_SALT_ESCAPE_PREFIX}{salt}"
        )))
    } else {
        Some(std::borrow::Cow::Borrowed(salt))
    }
}

impl Prompt {
    pub(crate) fn cache_salt(&self) -> Option<&str> {
        self.cache_salt.as_deref().filter(|s| !s.is_empty())
    }

    /// Precomputes an owned, namespace-separated cache salt when speech
    /// conditioning fields are set or when a raw caller `cache_salt` collides
    /// with a reserved namespace prefix. Returns `None` for ordinary non-speech
    /// prompts so `Incoming::effective_cache_salt` borrows `self.cache_salt`
    /// without allocating.
    pub(crate) fn derive_cache_salt(&self) -> Option<String> {
        if self.data.language_index.is_none() && self.data.audio_reference.is_none() {
            return match escape_raw_cache_salt(self.cache_salt()) {
                Some(std::borrow::Cow::Owned(escaped)) => Some(escaped),
                _ => None,
            };
        }
        use sha2::{Digest, Sha256};
        let mut hasher = Sha256::new();
        hasher.update(b"flare.speech.prefix.v1\0");
        match self.cache_salt() {
            Some(salt) => {
                hasher.update([1u8]);
                hasher.update((salt.len() as u64).to_le_bytes());
                hasher.update(salt.as_bytes());
            }
            None => hasher.update([0u8]),
        }
        match self.data.language_index {
            Some(lang) => {
                hasher.update([1u8]);
                hasher.update(lang.to_le_bytes());
            }
            None => hasher.update([0u8]),
        }
        match &self.data.audio_reference {
            Some(audio) => {
                hasher.update([1u8]);
                hasher.update(audio.sample_rate.to_le_bytes());
                hasher.update([audio.channels]);
                hasher.update((audio.samples_per_channel as u64).to_le_bytes());
                hasher.update((audio.planar.len() as u64).to_le_bytes());
                let mut chunk = [0u8; 4096];
                for samples in audio.planar.chunks(chunk.len() / 4) {
                    let mut offset = 0usize;
                    for &sample in samples {
                        let bits = if sample == 0.0 {
                            0.0f32.to_bits()
                        } else if sample.is_nan() {
                            f32::NAN.to_bits()
                        } else {
                            sample.to_bits()
                        };
                        chunk[offset..offset + 4].copy_from_slice(&bits.to_le_bytes());
                        offset += 4;
                    }
                    hasher.update(&chunk[..offset]);
                }
            }
            None => hasher.update([0u8]),
        }
        let digest = hasher.finalize();
        let mut out = String::with_capacity(SPEECH_CACHE_SALT_PREFIX.len() + 64);
        out.push_str(SPEECH_CACHE_SALT_PREFIX);
        for byte in digest {
            use std::fmt::Write as _;
            let _ = write!(&mut out, "{byte:02x}");
        }
        Some(out)
    }

    #[cfg(test)]
    pub(crate) fn effective_cache_salt(&self) -> Option<std::borrow::Cow<'_, str>> {
        match self.derive_cache_salt() {
            Some(derived) => Some(std::borrow::Cow::Owned(derived)),
            None => self.cache_salt().map(std::borrow::Cow::Borrowed),
        }
    }

    fn output_event_capacity(
        &self,
        minimum: usize,
        observed: bool,
        audio_output: bool,
    ) -> Result<usize> {
        // Each generated token produces at most one presentation event and one
        // optional observation. A reasoning cut's forced tokens are part of `after`.
        // Prompt-score chunks cover disjoint, nonempty ranges of the original prompt.
        // Autoregressive audio cores can additionally emit one `AudioChunk` per
        // audio-producing step (including terminal prefill / resume and every
        // generated token step).
        let tokens = u64::from(self.max_new_tokens)
            + u64::from(self.reasoning_cut.as_ref().map_or(0, |cut| cut.after));
        let token_count = usize::try_from(tokens).ok();
        let audio_events = if audio_output {
            token_count
                .and_then(|t| t.checked_add(self.tokens.len()))
                .and_then(|t| t.checked_add(1))
        } else {
            Some(0)
        };
        let events = token_count
            .and_then(|tokens| tokens.checked_mul(if observed { 2 } else { 1 }))
            .and_then(|events| audio_events.and_then(|audio| events.checked_add(audio)))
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

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RequestTimings {
    pub first_step_ns: Option<u64>,
    pub first_token_ns: Option<u64>,
    pub last_token_ns: Option<u64>,
    pub offered_drafts: u64,
    pub accepted_drafts: u64,
    pub draft_rounds: u64,
    pub verification_graphs: u64,
    pub verification_gpu_ns: u64,
}

#[derive(Clone, Debug)]
pub enum GenerationEvent {
    Token(u32),
    LogprobToken(crate::execution::TokenLogprobs),
    Protocol(Vec<crate::output::Piece>),
    AudioChunk {
        sample_rate: u32,
        channels: u8,
        planar: Vec<f32>,
    },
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

struct StagedCompletion {
    arrival_ns: u64,
    record: super::metrics::RequestRecord,
    completed: super::metrics::CompletedRequest,
}

struct DeliveryState {
    outcome: AtomicU8,
    completion: OnceLock<(RequestTimings, FinishReason)>,
    /// Completion histogram payload staged until the single CAS transition that
    /// increments `metrics.completed`, and dropped on failure or cancellation.
    staged: Mutex<Option<StagedCompletion>>,
}

/// Atomic outcome state shared between the model worker (`Incoming`) and the
/// response consumer (`Generation`). Each request increments at most one of
/// `completed`, `cancelled`, or `failed` without decrementing counters.
#[derive(Clone)]
struct RequestOutcome {
    state: Arc<DeliveryState>,
    metrics: Arc<super::metrics::Metrics>,
    /// When true, normal worker completion parks in `OUTCOME_GENERATED` until
    /// the response consumer confirms output processing succeeded, rejects
    /// output as failed, or drops the reader.
    defer_completion: bool,
}

impl RequestOutcome {
    fn new(metrics: Arc<super::metrics::Metrics>, defer_completion: bool) -> Self {
        Self {
            state: Arc::new(DeliveryState {
                outcome: AtomicU8::new(OUTCOME_PENDING),
                completion: OnceLock::new(),
                staged: Mutex::new(None),
            }),
            metrics,
            defer_completion,
        }
    }

    fn transition(
        &self,
        next: impl Fn(u8) -> Option<(u8, Option<FinishReason>)>,
    ) -> Option<u8> {
        let mut current = self.state.outcome.load(Ordering::Acquire);
        while let Some((target, reason)) = next(current) {
            match self.state.outcome.compare_exchange_weak(
                current,
                target,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    if let Some(reason) = reason {
                        self.metrics.finish_request(reason);
                    }
                    return Some(target);
                }
                Err(actual) => current = actual,
            }
        }
        None
    }

    fn flush_staged(&self) {
        if !self.defer_completion {
            return;
        }
        if let Some(staged) = self
            .state
            .staged
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            self.metrics
                .request_completed(staged.arrival_ns, &staged.record, staged.completed);
        }
    }

    fn drop_staged(&self) {
        if !self.defer_completion {
            return;
        }
        self.state
            .staged
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
    }

    #[cfg(test)]
    fn record_generated(&self, reason: FinishReason) {
        self.record_generated_with(reason, None);
    }

    fn record_generated_with(&self, reason: FinishReason, mut completion: Option<StagedCompletion>) {
        if self.defer_completion {
            *self
                .state
                .staged
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = completion.take();
        }
        match self.transition(|current| match current {
            OUTCOME_PENDING if self.defer_completion => Some((OUTCOME_GENERATED, None)),
            OUTCOME_READER_DROPPED if self.defer_completion => {
                Some((OUTCOME_CANCELLED, Some(FinishReason::Abort)))
            }
            OUTCOME_PENDING | OUTCOME_READER_DROPPED => Some((OUTCOME_COMPLETED, Some(reason))),
            _ => None,
        }) {
            Some(OUTCOME_COMPLETED) => {
                if let Some(staged) = completion {
                    self.metrics.request_completed(
                        staged.arrival_ns,
                        &staged.record,
                        staged.completed,
                    );
                }
            }
            Some(OUTCOME_GENERATED) => {}
            _ => {
                if self.defer_completion {
                    self.drop_staged();
                }
            }
        }
    }

    fn record_completed(&self, reason: FinishReason) {
        if self.transition(|current| match current {
            OUTCOME_PENDING | OUTCOME_GENERATED => Some((OUTCOME_COMPLETED, Some(reason))),
            _ => None,
        }) == Some(OUTCOME_COMPLETED)
        {
            self.flush_staged();
        }
    }

    fn record_cancelled(&self) {
        if self
            .transition(|current| match current {
                OUTCOME_PENDING | OUTCOME_READER_DROPPED => {
                    Some((OUTCOME_CANCELLED, Some(FinishReason::Abort)))
                }
                _ => None,
            })
            .is_some()
        {
            self.drop_staged();
        }
    }

    fn record_failed(&self) {
        if self
            .transition(|current| match current {
                OUTCOME_PENDING | OUTCOME_GENERATED | OUTCOME_READER_DROPPED => {
                    Some((OUTCOME_FAILED, Some(FinishReason::Error)))
                }
                _ => None,
            })
            .is_some()
        {
            self.drop_staged();
        }
    }

    fn on_reader_drop(&self) {
        if self.transition(|current| match current {
            OUTCOME_PENDING => Some((OUTCOME_READER_DROPPED, None)),
            // Deferred consumers confirm validated delivery explicitly;
            // dropping in `OUTCOME_GENERATED` means the response was
            // aborted or disconnected before validation.
            OUTCOME_GENERATED => Some((OUTCOME_CANCELLED, Some(FinishReason::Abort))),
            _ => None,
        }) == Some(OUTCOME_CANCELLED)
        {
            self.drop_staged();
        }
    }
}

pub struct Generation {
    pub events: async_mpsc::Receiver<GenerationEvent>,
    // Finished responses still consume host admission capacity until their reader
    // releases them. GPU request slots and cache pages have a separate lifetime.
    _capacity: Option<Arc<tokio::sync::OwnedSemaphorePermit>>,
    admission: oneshot::Receiver<Result<()>>,
    admission_resolved: bool,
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
            if !generation.admission_resolved {
                match Pin::new(&mut generation.admission).poll(cx) {
                    Poll::Ready(Ok(Ok(()))) => {
                        generation.admission_resolved = true;
                        admitted = true;
                    }
                    Poll::Ready(Ok(Err(error))) => {
                        generation.admission_resolved = true;
                        return Poll::Ready(Err(error));
                    }
                    Poll::Ready(Err(_)) => {
                        generation.admission_resolved = true;
                        return Poll::Ready(Err(generation.failure()));
                    }
                    Poll::Pending => {}
                }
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

    /// Scoring consumers validate the native output without a protocol encoder.
    pub(crate) fn complete_output(&self) {
        let &(_, reason) = self
            .outcome
            .state
            .completion
            .get()
            .expect("validated worker completion");
        self.outcome.record_completed(reason);
    }

    pub(super) fn complete_response(&self, termination: crate::output::Termination, tool_calls: bool) {
        let reason = if tool_calls {
            FinishReason::ToolCalls
        } else {
            termination.into()
        };
        self.outcome.record_completed(reason);
    }

    pub(crate) fn fail_output(&self) {
        // Record failure before signalling cancellation so the worker cannot
        // classify the aborted request as cancelled.
        self.outcome.record_failed();
        self.cancel();
    }

    /// Polls worker admission without consuming output events and without
    /// re-polling a resolved oneshot receiver.
    pub(super) fn poll_admitted(
        &mut self,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<bool> {
        use std::{future::Future, pin::Pin, task::Poll};
        if self.admission_resolved {
            return Poll::Ready(false);
        }
        match Pin::new(&mut self.admission).poll(cx) {
            Poll::Ready(result) => {
                self.admission_resolved = true;
                Poll::Ready(matches!(result, Ok(Ok(()))))
            }
            Poll::Pending => Poll::Pending,
        }
    }

    pub(super) async fn wait_for_first_token_with_admission<F>(
        &mut self,
        mut on_admitted: F,
    ) -> Result<u64>
    where
        F: FnMut(),
    {
        use std::{future::Future, pin::Pin, task::Poll};
        let mut receiver = self.first_token.take();
        std::future::poll_fn(|cx| {
            if matches!(self.poll_admitted(cx), Poll::Ready(true)) {
                on_admitted();
            }
            match receiver.as_mut() {
                Some(rx) => match Pin::new(rx).poll(cx) {
                    Poll::Ready(result) => {
                        receiver = None;
                        if matches!(self.poll_admitted(cx), Poll::Ready(true)) {
                            on_admitted();
                        }
                        Poll::Ready(result.unwrap_or_else(|_| Err(self.failure())))
                    }
                    Poll::Pending => Poll::Pending,
                },
                None => Poll::Ready(Ok(0)),
            }
        })
        .await
    }

    pub(super) fn has_pending_first_token(&self) -> bool {
        self.first_token.is_some()
    }

    pub(super) fn request_timings(&self) -> RequestTimings {
        self.outcome
            .state
            .completion
            .get()
            .map(|c| c.0)
            .unwrap_or_default()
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
    /// Precomputed speech or namespace-escaped prefix-cache salt derived off the
    /// worker thread in `enqueue_many`. `None` falls back to `prompt.cache_salt()`.
    derived_cache_salt: Option<String>,
    events: async_mpsc::Sender<GenerationEvent>,
    admission: Mutex<Option<oneshot::Sender<Result<()>>>>,
    first_token: std::cell::Cell<Option<oneshot::Sender<Result<u64>>>>,
    cancelled: Arc<AtomicBool>,
    failure: Arc<Mutex<Option<Error>>>,
    outcome: RequestOutcome,
    metrics: Arc<super::metrics::Metrics>,
    observation: Option<bool>,
    // The worker owns these counters across requeues. Publish only the final snapshot.
    timings: std::cell::Cell<RequestTimings>,
    /// Values for the completion histograms; preserved when a preempted request is parked.
    record: super::metrics::RequestRecord,
    /// Consult the host prefix store at admission; cleared after a failed restore.
    host_lookup: bool,
    /// Admitted once already, so the admission counter is not advanced again.
    readmitted: bool,
    prompt_score_end: usize,
    prompt_scored: usize,
    /// Retry admission only after the relevant progress event occurs.
    blocked: Option<AdmissionBlock>,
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
    coalesce_wait: PrefixCoalesceWait,
    /// Single-step vocabulary bitmask requested by `prompt.tml_guard` after a
    /// multi-token header/protocol violation. Consumed on the next generated token
    /// so the request immediately returns to unconstrained pipelined decoding.
    one_shot_mask: Option<Vec<i32>>,
    /// Non-empty when this request is the prefill leader for an intra-batch
    /// shared-prompt fan-out group. Cleared once its prompt-end state is ready.
    fanout_leader: Option<u64>,
    /// Verified signed QoS scheduling annotation carried solely on `Incoming`.
    qos: Option<qos::QosRequest>,
}

/// Reason an [`Incoming`] request is parked until admission can make progress.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AdmissionBlock {
    /// Waiting on scheduler GPU capacity; wakes when resource counts or completed fence advance.
    Capacity((crate::cache::Fence, usize, usize, usize, usize, usize)),
    /// Waiting on a host-store inbound restore slot; wakes only on `StoreEvent::Fetched`,
    /// restore-wait deadline expiry, or pool-lookup completion.
    StoreInbound,
    /// Waiting for an intra-batch shared-prompt leader to finish prompt preparation
    /// and publish its prompt-end checkpoint before admitting into `Restore`.
    GroupLeader(u64),
    /// Waiting on an asynchronous two-tier VMM KV migration ticket; wakes when the copy event completes.
    KvMigration,
    /// Waiting briefly for outbound host-cache transfers to release pinned GPU
    /// checkpoints before admitting a VRAM-fitting request.
    OutboundPins,
}

impl AdmissionBlock {
    fn is_blocked(self, resources: (crate::cache::Fence, usize, usize, usize, usize, usize)) -> bool {
        match self {
            Self::Capacity(saved) => saved == resources,
            Self::StoreInbound | Self::GroupLeader(_) | Self::KvMigration | Self::OutboundPins => {
                true
            }
        }
    }

    fn is_resource_pressure(self) -> bool {
        matches!(self, Self::Capacity(_) | Self::StoreInbound | Self::KvMigration)
    }
}

enum AsyncKvMigrationStep {
    Proceed { moved: bool },
    Deferred { moved: bool },
}

enum InFlightKvMigration {
    Demotion {
        batch: crate::scheduler::KvPageMigrationBatch,
        priority: crate::offload::OffloadPriority,
    },
    Promotion {
        batch: crate::scheduler::KvPageMigrationBatch,
        hit_leaf: crate::cache::CheckpointId,
    },
}

enum HostAdmission {
    Admitted(RequestHandle, Option<crate::offload::LookupOutcome>),
    DeferredStoreInbound,
}

/// Bounded once-per-admission wait for an active in-flight prefill leader sharing
/// a deep prefix boundary so concurrent followers attach zero-copy instead of
/// running redundant prefills.
#[derive(Default)]
struct PrefixCoalesceWait {
    leader: Option<crate::scheduler::PrefixLeader>,
    deadline: Option<std::time::Instant>,
    completed: bool,
}

impl PrefixCoalesceWait {
    fn defer(&mut self, leader: crate::scheduler::PrefixLeader, budget: std::time::Duration) {
        self.leader = Some(leader);
        self.deadline = Some(std::time::Instant::now() + budget);
    }

    fn is_waiting(&self) -> bool {
        self.leader.is_some()
    }

    fn finish(&mut self) {
        self.leader = None;
        self.deadline = None;
        self.completed = true;
    }
}

/// Capacity waiting is charged once per admission episode. Expiry wakes a blocked request
/// once; a failed recompute admission still waits for resources instead of polling lookups.
#[derive(Default)]
struct RestoreWait {
    started: Option<std::time::Instant>,
    retry_at: Option<std::time::Instant>,
    /// Deadline for the brief outbound-pin admission deferral; independent of
    /// host-restore cost deferral above.
    outbound_pin_retry_at: Option<std::time::Instant>,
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
    fn record_submission(&self, at_ns: u64) {
        let mut timings = self.timings.get();
        if timings.first_step_ns.is_none() {
            timings.first_step_ns = Some(at_ns);
            self.timings.set(timings);
        }
    }

    fn clear_pre_token_submission(&self) {
        let mut timings = self.timings.get();
        if timings.first_token_ns.is_none() {
            timings.first_step_ns = None;
            self.timings.set(timings);
        }
    }

    fn record_generated(&self, at_ns: u64) {
        let mut timings = self.timings.get();
        timings.first_token_ns.get_or_insert(at_ns);
        timings.last_token_ns = Some(at_ns);
        self.timings.set(timings);
    }

    fn record_drafts(&self, offered: u64, accepted: u64) {
        let mut timings = self.timings.get();
        timings.offered_drafts = timings.offered_drafts.saturating_add(offered);
        timings.accepted_drafts = timings.accepted_drafts.saturating_add(accepted);
        timings.draft_rounds = timings.draft_rounds.saturating_add(1);
        self.timings.set(timings);
    }

    fn record_verification_graph(&self, gpu_ns: u64) {
        let mut timings = self.timings.get();
        timings.verification_graphs = timings.verification_graphs.saturating_add(1);
        timings.verification_gpu_ns = timings.verification_gpu_ns.saturating_add(gpu_ns);
        self.timings.set(timings);
    }

    fn effective_cache_salt(&self) -> Option<&str> {
        self.derived_cache_salt
            .as_deref()
            .or_else(|| self.prompt.cache_salt())
    }

    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    fn is_group_follower(&self) -> bool {
        matches!(self.blocked, Some(AdmissionBlock::GroupLeader(_)))
    }

    fn spec(&self) -> RequestSpec {
        RequestSpec {
            message_boundaries: self.prompt.message_boundaries.clone(),
            prompt: self.prompt.tokens.clone(),
            conditioning: crate::cache::merge_untrusted_span_conditioning(
                &self.prompt.conditioning,
                &self.prompt.untrusted_spans,
                self.prompt.tokens.len(),
            ),
            max_new_tokens: self.prompt.max_new_tokens,
            grammar_constrained: self.one_shot_mask.is_some() || self.prompt.grammar.is_some(),
            prompt_logprobs: self.prompt_scored < self.prompt_score_end,
            prefill_only: self.prompt.prefill_only,
            growable_output: true,
            preserve_message_anchor: self.prompt.preserve_message_anchor,
            cache_write_policy: self.prompt.cache_write_policy,
        }
    }

    fn allows_host_lookup(&self) -> bool {
        self.host_lookup && self.prompt.cache_write_policy.allows_gpu_checkpoints()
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
            if !self.is_group_follower() {
                self.blocked = None;
            }
        }
    }

    fn poll_restore_wait(&mut self, now: std::time::Instant) {
        if self.restore_wait.retry_at.is_some_and(|deadline| now >= deadline) {
            self.restore_wait.retry_at = None;
            if !self.is_group_follower() {
                self.blocked = None;
            }
        }
        if self
            .restore_wait
            .outbound_pin_retry_at
            .is_some_and(|deadline| now >= deadline)
            && matches!(self.blocked, Some(AdmissionBlock::OutboundPins))
        {
            // Wake the request once so deferral can observe the expired deadline
            // and admit instead of granting a fresh wait forever. The deadline
            // itself is cleared only by the deferral decision.
            self.blocked = None;
        }
    }

    fn poll_coalesce_wait(&mut self, scheduler: &RequestScheduler, now: std::time::Instant) {
        let Some(leader) = self.coalesce_wait.leader else {
            return;
        };
        if self
            .coalesce_wait
            .deadline
            .is_none_or(|deadline| now >= deadline)
            || !scheduler.is_prefix_leader_active(leader)
        {
            self.coalesce_wait.finish();
        }
    }

    fn awaits_coalesce(&self) -> bool {
        self.coalesce_wait.is_waiting()
    }

    fn prefix_coalesce_budget(
        &self,
        scheduler: &RequestScheduler,
        resident: u64,
        matched: u64,
        prefill_rate: f64,
    ) -> std::time::Duration {
        let policy = scheduler.policy();
        if policy.prefix_coalesce_max_wait_ms == 0 {
            return std::time::Duration::ZERO;
        }
        let saved = estimated_prefill_saved_ns(
            scheduler,
            self.prompt.tokens.len(),
            resident,
            matched,
            self.prompt_scored < self.prompt_score_end,
            &self.prompt.data.spans,
            &conditioned_inputs_from_images(&self.prompt.conditioned_inputs),
            prefill_rate,
        ) as f64
            * 1e-9;
        let seconds = (policy.prefix_coalesce_wait_fraction * saved).clamp(
            policy.prefix_coalesce_min_wait_ms as f64 / 1000.0,
            policy.prefix_coalesce_max_wait_ms as f64 / 1000.0,
        );
        std::time::Duration::from_secs_f64(seconds)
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
        let _ = self
            .outcome
            .state
            .completion
            .set((self.timings.get(), FinishReason::Abort));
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
    #[cfg(test)]
    fn emit_finished(&self, event: GenerationEvent) {
        self.emit_finished_inner(event, None);
    }
    fn emit_finished_with(
        &mut self,
        event: GenerationEvent,
        completed: super::metrics::CompletedRequest,
    ) {
        let staged = StagedCompletion {
            arrival_ns: self.arrival_ns,
            record: std::mem::take(&mut self.record),
            completed,
        };
        self.emit_finished_inner(event, Some(staged));
    }
    fn emit_finished_inner(
        &self,
        event: GenerationEvent,
        staged: Option<StagedCompletion>,
    ) {
        if self
            .failure
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
        {
            return;
        }
        let GenerationEvent::Finished { termination, .. } = &event else {
            unreachable!("only a terminal completion can finish a generation");
        };
        let reason = FinishReason::from(*termination);
        match self.events.try_reserve() {
            Ok(permit) => {
                // Record worker completion after reserving the channel slot so
                // an event-budget overflow fails instead of marking completed,
                // and before sending so the consumer observes the settled state.
                let _ = self
                    .outcome
                    .state
                    .completion
                    .set((self.timings.get(), reason));
                self.outcome.record_generated_with(reason, staged);
                permit.send(event);
            }
            Err(async_mpsc::error::TrySendError::Closed(())) => {
                self.cancelled.store(true, Ordering::Release);
                // Settles `READER_DROPPED -> CANCELLED` when `defer_completion` is true
                // and preserves `READER_DROPPED -> COMPLETED` for direct `generate`/`generate_many` callers.
                self.outcome.record_generated_with(reason, staged);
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

struct OneShotPark {
    exact_len: usize,
    emitted: u32,
    remaining: u32,
}

fn decide_one_shot_clear(
    live: &crate::scheduler::LiveRequest,
    skipped: u32,
    can_toggle_in_place: bool,
) -> qos::OneShotTransitionAction {
    qos::decide_one_shot_clear_core(
        skipped,
        live.pending() > 0,
        live.error_code.is_some(),
        can_toggle_in_place,
        !matches!(live.phase, RequestPhase::Inbound | RequestPhase::Finishing)
            && !(live.phase == RequestPhase::Snapshot && live.terminal_snapshot.is_some()),
        live.deferred_prefill(),
    )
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
    last_sampling_fence: Option<crate::cache::Fence>,
    // The client decoder runs on another thread; the worker needs reasoning state at the cut.
    reasoning: Option<super::output::Decoder<'a, crate::output::OutputPipeline>>,
    /// True when `reasoning` was instantiated solely for `thinking_loop_guard` (not `reasoning_cut`).
    reasoning_is_guard_only: bool,
    pending_one_shot_park: Option<OneShotPark>,
    /// True when this slot's `RequestGrammar` is owned by the asynchronous `flare-grammar` worker.
    async_grammar: bool,
    /// Tracks whether this request is currently inside a reasoning span for live tap metadata.
    in_thinking: bool,
    /// Optional thinking-channel repetition loop detector, active when configured.
    loop_guard: Option<super::loop_guard::ThinkingLoopDetector>,
    /// Per-token reasoning state tracked inside `complete_with_executor` for `loop_guard`.
    loop_in_thinking: bool,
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

/// Output state retained across readmission, including non-preemptive continuations.
struct Parked<'a> {
    parked: Option<super::metrics::GaugeGuard<'a>>,
    last_token: Option<u32>,
    stops: super::stops::TokenStops,
    text_stops: Option<super::stops::TextStops<'a>>,
    carried: Carried,
    checkpoint_accounting: crate::scheduler::CheckpointAccounting,
    held_logprobs: VecDeque<Option<crate::execution::TokenLogprobs>>,
    reasoning: Option<super::output::Decoder<'a, crate::output::OutputPipeline>>,
    reasoning_is_guard_only: bool,
    in_thinking: bool,
    loop_guard: Option<super::loop_guard::ThinkingLoopDetector>,
    loop_in_thinking: bool,
}

fn emit_stop_output(incoming: &Incoming, emit: qos::StopEmit) {
    match emit {
        qos::StopEmit::None => {}
        qos::StopEmit::Protocol(pieces) => {
            incoming.emit(GenerationEvent::Protocol(pieces));
        }
        qos::StopEmit::Tokens(tokens) => {
            for (token, logprob) in tokens {
                incoming.emit(match logprob {
                    Some(value) => GenerationEvent::LogprobToken(value),
                    None => GenerationEvent::Token(token),
                });
            }
        }
    }
}

impl Active<'_> {
    fn close_reasoning(
        &mut self,
        close: u32,
        eos: &[u32],
        reused_prompt_tokens: u64,
    ) -> Result<(bool, usize)> {
        if let Some(grammar) = &mut self.incoming.prompt.grammar {
            grammar.advance(close).map_err(|error| {
                Error::from(ExecutionError::Completion(Failure::caused_by(
                    format!("thinking_token_budget grammar advancement failed: {error}"),
                    error,
                )))
            })?;
        }
        if let Some(guard) = &mut self.incoming.prompt.tml_guard {
            guard.advance_injected(close);
        }
        self.incoming.observe_token(close, reused_prompt_tokens);
        self.last_token = Some(close);
        self.carried.generated_tokens += 1;
        self.incoming.record.forced_tokens += 1;
        // Forced reasoning close tokens are injected control, never billed as engine output.
        self.emit_output_billable(close, eos, None, false)
    }

    #[cfg(test)]
    fn emit_output(
        &mut self,
        token: u32,
        eos: &[u32],
        logprob: Option<crate::execution::TokenLogprobs>,
    ) -> Result<bool> {
        self.emit_output_billable(token, eos, logprob, true)
            .map(|(matched, _)| matched)
    }

    fn emit_output_billable(
        &mut self,
        token: u32,
        eos: &[u32],
        logprob: Option<crate::execution::TokenLogprobs>,
        billable: bool,
    ) -> Result<(bool, usize)> {
        let (emit, matched, charged) = qos::push_stops_billable(
            &mut self.stops,
            self.text_stops.as_mut(),
            self.incoming.prompt.logprobs.then_some(&mut self.held_logprobs),
            token,
            eos,
            logprob,
            billable,
        )?;
        emit_stop_output(&self.incoming, emit);
        Ok((matched, charged))
    }
}

/// Result of transitioning the runtime into GPU VMM sleep.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SleepReport {
    pub level: u8,
    pub reclaimed_bytes: u64,
    pub kept_mapped_bytes: u64,
    pub host_backup_bytes: u64,
    pub evicted_checkpoints: usize,
    pub evicted_pages: usize,
}

/// Result of waking the runtime from GPU VMM sleep.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WakeReport {
    pub restored_bytes: u64,
}

pub(crate) mod qos;

struct PendingCacheReset {
    reply: mpsc::SyncSender<Result<crate::execution::CacheResetReport>>,
    started: std::time::Instant,
}

enum AdminCommand {
    CacheReset(mpsc::SyncSender<Result<crate::execution::CacheResetReport>>),
    EvictPrefixBranch {
        histories: Vec<crate::cache::PrefixHistory>,
        retain_up_to_tokens: u64,
        reply: Option<mpsc::SyncSender<Result<crate::execution::CacheEvictionReport>>>,
    },
    Sleep {
        level: crate::execution::SleepLevel,
        timeout: std::time::Duration,
        reply: mpsc::SyncSender<Result<SleepReport>>,
    },
    Wake(mpsc::SyncSender<Result<WakeReport>>),
    UploadRankBuffers {
        per_rank: Vec<Vec<crate::execution::OwnedUpload>>,
        reply: mpsc::SyncSender<Result<()>>,
    },
    ReadRank0Buffer {
        buffer: String,
        offset: usize,
        nbytes: usize,
        reply: mpsc::SyncSender<Result<Vec<u8>>>,
    },
    ObservatoryProjectLogits {
        vecs_f32: Vec<f32>,
        reply: mpsc::SyncSender<Result<Vec<f32>>>,
    },
    SetTapEnable {
        enabled: bool,
        reply: mpsc::SyncSender<Result<()>>,
    },
    ArmObservatoryProbe {
        per_rank: Vec<Vec<crate::execution::OwnedUpload>>,
        reply: mpsc::SyncSender<Result<()>>,
    },
    DisarmObservatoryProbe {
        per_rank: Vec<Vec<crate::execution::OwnedUpload>>,
        reply: mpsc::SyncSender<Result<()>>,
    },
    ArmExclusiveSteering {
        per_rank: Vec<Vec<crate::execution::OwnedUpload>>,
        reply: mpsc::SyncSender<Result<()>>,
    },
    DisarmExclusiveSteering {
        per_rank: Vec<Vec<crate::execution::OwnedUpload>>,
        reply: mpsc::SyncSender<Result<()>>,
    },
    SetEngramOverlay {
        state: Option<Arc<crate::engram::EngramOverlayState>>,
        reply: mpsc::SyncSender<Result<()>>,
    },
    PinNamedCheckpoint {
        id: String,
        key: flare_selene::PrefixKey,
        metadata_json: Option<String>,
        reply: mpsc::SyncSender<Result<flare_selene::NamedPinStatus>>,
    },
    UnpinNamedCheckpoint {
        id: String,
        reply: mpsc::SyncSender<Result<bool>>,
    },
    ListNamedCheckpoints(mpsc::SyncSender<Result<Vec<flare_selene::NamedCheckpointPin>>>),
    GetNamedCheckpoint {
        id: String,
        reply: mpsc::SyncSender<Result<Option<flare_selene::NamedCheckpointPin>>>,
    },
    NamedCheckpointDir(mpsc::SyncSender<Result<Option<std::path::PathBuf>>>),
    DrainNamedPinOutcomes(mpsc::SyncSender<Result<Vec<flare_selene::NamedPinOutcome>>>),
}

enum WorkerMessage {
    Text(Vec<Incoming>),
    Diffusion(Vec<super::diffusion_runtime::IncomingDiffusion>),
}

#[cfg(test)]
impl WorkerMessage {
    fn into_text(self) -> Vec<Incoming> {
        match self {
            Self::Text(group) => group,
            Self::Diffusion(_) => panic!("expected text worker message"),
        }
    }
}

struct OmniDiffusion {
    catalog: Arc<crate::scheduler::DiffusionCatalog>,
    inputs: super::diffusion_runtime::DiffusionInputs,
    waiting: VecDeque<super::diffusion_runtime::IncomingDiffusion>,
    active: Vec<Option<super::diffusion_runtime::ActiveDiffusion>>,
}

/// Graph execution surface used by the unified model worker thread.
pub(crate) trait RuntimeExecutor: 'static {
    fn manifest(&self) -> &ExecutionManifest;
    fn can_submit_step(
        &self,
        graph: usize,
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> bool;
    fn next_fence(&self) -> Result<crate::cache::Fence>;
    fn submit_step(
        &mut self,
        graph: usize,
        uploads: &[crate::execution::Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> Result<Option<crate::cache::Fence>>;
    fn submit_step_with_sideband(
        &mut self,
        graph: usize,
        uploads: &[crate::execution::Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
        _sideband: crate::execution::StepSideband,
    ) -> Result<Option<crate::cache::Fence>> {
        self.submit_step(graph, uploads, requires_empty_queue, blocks_following)
    }
    fn set_engram_overlay(
        &mut self,
        _state: Option<&crate::engram::EngramOverlayState>,
    ) -> Result<()> {
        Ok(())
    }
    fn poll(&mut self) -> Result<Option<crate::execution::FrameCompletion>>;
    fn park(&self) -> bool;
    fn outstanding(&self) -> usize;
    fn has_copy_gate(&self) -> bool;
    fn set_offload_background_urgent(&self, urgent: bool);
    fn supports_kv_page_migration(&self) -> bool {
        false
    }
    /// Called only when `supports_kv_page_migration` is true.
    fn start_kv_migration(
        &mut self,
        _pairs: &[(crate::cache::PageId, crate::cache::PageId)],
        _priority: crate::offload::OffloadPriority,
        _required_fence: crate::cache::Fence,
    ) -> Result<crate::execution::kv_migration::KvMigrationStart> {
        Err(crate::Error::execution(
            crate::ExecutionError::State,
            "executor does not support KV page migration",
        ))
    }
    fn poll_kv_migration(
        &mut self,
    ) -> Result<Option<crate::execution::kv_migration::KvMigrationOutcome>> {
        Ok(None)
    }
    fn synchronize_idle(&self) -> Result<()> {
        Ok(())
    }
    fn world_size(&self) -> usize {
        1
    }
    fn upload_rank_buffers(
        &mut self,
        _per_rank: Vec<Vec<crate::execution::OwnedUpload>>,
    ) -> Result<()> {
        Ok(())
    }
    fn read_rank0_buffer(
        &mut self,
        _buffer: &str,
        _offset: usize,
        _nbytes: usize,
    ) -> Result<Vec<u8>> {
        Err(Error::execution(
            ExecutionError::State,
            "executor does not support rank-0 buffer readback",
        ))
    }
    fn validate_peers_sleep(&mut self, _level: crate::execution::SleepLevel) -> Result<()> {
        Ok(())
    }
    fn sleep_peers(
        &mut self,
        _level: crate::execution::SleepLevel,
        _timeout: std::time::Duration,
    ) -> Result<Option<crate::execution::SleepOutcome>> {
        Ok(None)
    }
    fn downgrade_peers(
        &mut self,
        _timeout: std::time::Duration,
    ) -> Result<Option<crate::execution::SleepOutcome>> {
        Ok(None)
    }
    fn wake_peers(
        &mut self,
        _current_level: crate::execution::SleepLevel,
        _timeout: std::time::Duration,
    ) -> Result<Option<crate::execution::WakeOutcome>> {
        Ok(None)
    }
    fn coordinates_wake_tuning(&self) -> bool {
        false
    }
    fn replay_wake_tuning(&mut self, _timeout: std::time::Duration) -> Result<()> {
        Ok(())
    }
    fn close(&mut self) -> Shutdown;
}

impl RuntimeExecutor for RankExecutor {
    fn manifest(&self) -> &ExecutionManifest {
        RankExecutor::manifest(self)
    }
    fn can_submit_step(
        &self,
        graph: usize,
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> bool {
        RankExecutor::can_submit_step(self, graph, requires_empty_queue, blocks_following)
    }
    fn next_fence(&self) -> Result<crate::cache::Fence> {
        RankExecutor::next_fence(self)
    }
    fn submit_step(
        &mut self,
        graph: usize,
        uploads: &[crate::execution::Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> Result<Option<crate::cache::Fence>> {
        RankExecutor::submit_step(self, graph, uploads, requires_empty_queue, blocks_following)
    }
    fn submit_step_with_sideband(
        &mut self,
        graph: usize,
        uploads: &[crate::execution::Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
        sideband: crate::execution::StepSideband,
    ) -> Result<Option<crate::cache::Fence>> {
        RankExecutor::submit_step_with_sideband(
            self,
            graph,
            uploads,
            requires_empty_queue,
            blocks_following,
            sideband,
        )
    }
    fn set_engram_overlay(
        &mut self,
        state: Option<&crate::engram::EngramOverlayState>,
    ) -> Result<()> {
        RankExecutor::set_engram_overlay(self, state)
    }
    fn poll(&mut self) -> Result<Option<crate::execution::FrameCompletion>> {
        RankExecutor::poll(self)
    }
    fn park(&self) -> bool {
        RankExecutor::park(self)
    }
    fn outstanding(&self) -> usize {
        RankExecutor::outstanding(self)
    }
    fn has_copy_gate(&self) -> bool {
        RankExecutor::has_copy_gate(self)
    }
    fn set_offload_background_urgent(&self, urgent: bool) {
        RankExecutor::set_offload_background_urgent(self, urgent)
    }
    fn supports_kv_page_migration(&self) -> bool {
        RankExecutor::supports_kv_page_migration(self)
    }
    fn start_kv_migration(
        &mut self,
        pairs: &[(crate::cache::PageId, crate::cache::PageId)],
        priority: crate::offload::OffloadPriority,
        required_fence: crate::cache::Fence,
    ) -> Result<crate::execution::kv_migration::KvMigrationStart> {
        RankExecutor::start_kv_migration(self, pairs, priority, required_fence)
    }
    fn poll_kv_migration(
        &mut self,
    ) -> Result<Option<crate::execution::kv_migration::KvMigrationOutcome>> {
        RankExecutor::poll_kv_migration(self)
    }
    fn synchronize_idle(&self) -> Result<()> {
        RankExecutor::synchronize_idle(self)
    }
    fn world_size(&self) -> usize {
        RankExecutor::world_size(self)
    }
    fn upload_rank_buffers(
        &mut self,
        per_rank: Vec<Vec<crate::execution::OwnedUpload>>,
    ) -> Result<()> {
        RankExecutor::upload_rank_buffers(self, per_rank)
    }
    fn read_rank0_buffer(
        &mut self,
        buffer: &str,
        offset: usize,
        nbytes: usize,
    ) -> Result<Vec<u8>> {
        RankExecutor::read_rank0_buffer(self, buffer, offset, nbytes)
    }
    fn validate_peers_sleep(&mut self, level: crate::execution::SleepLevel) -> Result<()> {
        RankExecutor::validate_peers_sleep(self, level)
    }
    fn sleep_peers(
        &mut self,
        level: crate::execution::SleepLevel,
        timeout: std::time::Duration,
    ) -> Result<Option<crate::execution::SleepOutcome>> {
        RankExecutor::sleep_peers(self, level, timeout)
    }
    fn downgrade_peers(
        &mut self,
        timeout: std::time::Duration,
    ) -> Result<Option<crate::execution::SleepOutcome>> {
        RankExecutor::downgrade_peers(self, timeout)
    }
    fn wake_peers(
        &mut self,
        current_level: crate::execution::SleepLevel,
        timeout: std::time::Duration,
    ) -> Result<Option<crate::execution::WakeOutcome>> {
        RankExecutor::wake_peers(self, current_level, timeout)
    }
    fn coordinates_wake_tuning(&self) -> bool {
        RankExecutor::coordinates_wake_tuning(self)
    }
    fn replay_wake_tuning(&mut self, timeout: std::time::Duration) -> Result<()> {
        RankExecutor::replay_wake_tuning(self, timeout)
    }
    fn close(&mut self) -> Shutdown {
        RankExecutor::close(self)
    }
}

pub struct ModelRuntime {
    sender: mpsc::SyncSender<WorkerMessage>,
    admin_tx: mpsc::SyncSender<AdminCommand>,
    stop: Arc<AtomicBool>,
    healthy: Arc<AtomicBool>,
    config: Arc<ModelConfig>,
    diffusion_catalog: Option<Arc<crate::scheduler::DiffusionCatalog>>,
    event_capacity: usize,
    capacity: Arc<tokio::sync::Semaphore>,
    thread: Mutex<Option<JoinHandle<Shutdown>>>,
    shutdown: Mutex<Option<Shutdown>>,
    finished: Arc<(Mutex<bool>, Condvar)>,
    metrics: Arc<super::metrics::Metrics>,
    input_store: Option<flare_selene::input::InputStore>,
    has_grammar_delivery: bool,
    sleep_controller: Arc<Mutex<Option<Arc<dyn crate::execution::SleepController>>>>,
    sleep_state: Arc<Mutex<crate::execution::SleepStatus>>,
    sleep_transitioning: Arc<AtomicBool>,
    active_vips: Arc<std::sync::atomic::AtomicUsize>,
    manifest_buffers: Arc<Vec<crate::execution::BufferDescriptor>>,
    world_size: usize,
    max_resume_batch: usize,
    has_scored_prefill: bool,
    tap_hub: Arc<super::observatory::TapHub>,
    engram_overlays: Vec<Arc<crate::engram::EngramOverlayHandle>>,
    engram_tables: Vec<super::overlays::EngramTableSummary>,
    lora_span_decode_skip: bool,
}

/// Collect unique local Engram overlay handles and deduplicated logical table summaries across
/// rank 0, in-process peer ranks (`RankPeers::Threads`), and multi-host peer processes
/// (`RankPeers::Processes`, where `world_size = 1 + peers.len()`).
fn collect_engram_overlays_and_tables(
    manifest: &ExecutionManifest,
    peers: Option<&crate::execution::RankPeers>,
) -> (
    Vec<Arc<crate::engram::EngramOverlayHandle>>,
    Vec<super::overlays::EngramTableSummary>,
) {
    let world_size = match peers {
        Some(crate::execution::RankPeers::Processes(sockets)) => 1 + sockets.len(),
        Some(crate::execution::RankPeers::Threads(ranks)) => 1 + ranks.len(),
        None => 1,
    };
    let is_multi_process = matches!(peers, Some(crate::execution::RankPeers::Processes(_)));
    let mut handles: Vec<Arc<crate::engram::EngramOverlayHandle>> = Vec::new();
    struct TableAcc {
        heads: usize,
        head_dim: usize,
        rows: u64,
        encoding: &'static str,
        partitioned: bool,
        has_exact_layout: bool,
        global_heads: Vec<u16>,
        head_bounds: Vec<(u64, u64)>,
    }
    let mut table_map: std::collections::BTreeMap<u16, TableAcc> =
        std::collections::BTreeMap::new();
    let mut seen_shared: Vec<*const crate::engram::Shared> = Vec::new();
    let mut visit = |binding: &crate::engram::Binding| {
        let ptr = Arc::as_ptr(&binding.shared);
        if seen_shared.contains(&ptr) {
            return;
        }
        seen_shared.push(ptr);
        let handle = binding.shared.overlay();
        if !handles.iter().any(|existing| Arc::ptr_eq(existing, &handle)) {
            handles.push(handle);
        }
        let ranks = binding.shared.ranks().max(1);
        for table in &binding.shared.index.tables {
            let Some(fmt) = crate::engram::EngramRowFormat::from_planes(&table.planes) else {
                continue;
            };
            let layer = table.layer as u16;
            let partitioned = table.partition.is_some();
            let (total_heads, rows, has_exact_layout, global_heads, head_bounds) =
                if let Some(layout) = &table.overlay_layout {
                    (
                        layout.total_heads.max(table.heads),
                        layout.total_rows,
                        true,
                        layout.global_heads.clone(),
                        layout.all_head_bounds.clone(),
                    )
                } else {
                    let effective_world = if is_multi_process {
                        world_size
                    } else {
                        ranks.max(world_size)
                    };
                    let total_heads = if table.per_rank {
                        table.heads.saturating_mul(effective_world)
                    } else {
                        table.heads
                    };
                    let local_rows =
                        (table.planes.weights.nbytes / table.planes.weights.row_bytes.max(1)) as u64;
                    let est_rows = if partitioned && is_multi_process {
                        local_rows.saturating_mul(world_size as u64)
                    } else {
                        local_rows
                    };
                    let g_heads = if table.per_rank {
                        let r = table.partition.unwrap_or(0);
                        (0..table.heads)
                            .map(|slot| {
                                crate::engram::overlay::strided_rank_global_head(
                                    r,
                                    slot,
                                    effective_world,
                                )
                            })
                            .collect()
                    } else {
                        (0..table.heads as u16).collect()
                    };
                    (total_heads, est_rows, false, g_heads, Vec::new())
                };
            table_map
                .entry(layer)
                .and_modify(|entry| {
                    if has_exact_layout {
                        entry.rows = entry.rows.max(rows);
                        entry.has_exact_layout = true;
                        if entry.head_bounds.is_empty() && !head_bounds.is_empty() {
                            entry.head_bounds = head_bounds.clone();
                        }
                    } else if entry.partitioned && !entry.has_exact_layout {
                        entry.rows = entry.rows.saturating_add(rows);
                    } else {
                        entry.rows = entry.rows.max(rows);
                    }
                    entry.heads = entry.heads.max(total_heads);
                    for &h in &global_heads {
                        if !entry.global_heads.contains(&h) {
                            entry.global_heads.push(h);
                        }
                    }
                })
                .or_insert(TableAcc {
                    heads: total_heads,
                    head_dim: fmt.head_dim(),
                    rows,
                    encoding: fmt.name(),
                    partitioned,
                    has_exact_layout,
                    global_heads,
                    head_bounds,
                });
        }
    };
    if let Some(binding) = &manifest.engram {
        visit(binding);
    }
    if let Some(crate::execution::RankPeers::Threads(peer_manifests)) = peers {
        for peer in peer_manifests {
            if let Some(binding) = &peer.engram {
                visit(binding);
            }
        }
    }
    let tables = table_map
        .into_iter()
        .map(|(layer, mut acc)| {
            acc.global_heads.sort_unstable();
            acc.global_heads.dedup();
            super::overlays::EngramTableSummary {
                layer,
                heads: acc.heads,
                head_dim: acc.head_dim,
                rows: acc.rows,
                encoding: acc.encoding,
                global_heads: acc.global_heads,
                head_bounds: acc.head_bounds,
            }
        })
        .collect();
    (handles, tables)
}

/// Collect unique local Engram metric stores across rank 0 and in-process peer ranks.
///
/// Replicated tables share one `engram::Shared` (and one `Stats`) across every participating
/// rank, so deduplicating by pointer identity avoids double-counting while rank-partitioned
/// tables contribute every local rank's independent store. Multi-process peers own separate
/// stores in their own processes, so `RankPeers::Processes` reports only the local rank.
fn collect_engram_stats(
    manifest: &ExecutionManifest,
    peers: Option<&crate::execution::RankPeers>,
) -> Vec<Arc<crate::engram::Stats>> {
    let mut stats: Vec<Arc<crate::engram::Stats>> = Vec::new();
    let mut push_unique = |binding: &crate::engram::Binding| {
        let store = binding.shared.stats();
        if !stats.iter().any(|existing| Arc::ptr_eq(existing, &store)) {
            stats.push(store);
        }
    };
    if let Some(binding) = &manifest.engram {
        push_unique(binding);
    }
    if let Some(crate::execution::RankPeers::Threads(peer_manifests)) = peers {
        for peer in peer_manifests {
            if let Some(binding) = &peer.engram {
                push_unique(binding);
            }
        }
    }
    stats
}

fn collect_async_transfer_health(
    manifest: &ExecutionManifest,
    peers: Option<&crate::execution::RankPeers>,
) -> Vec<crate::execution::AsyncTransferHealth> {
    let mut checks = Vec::new();
    if let Some(health) = &manifest.async_transfers {
        checks.push(health.clone());
    }
    if let Some(crate::execution::RankPeers::Threads(peer_manifests)) = peers {
        for peer in peer_manifests {
            if let Some(health) = &peer.async_transfers {
                checks.push(health.clone());
            }
        }
    }
    checks
}

pub(super) fn apply_image_preparation_shutdown(
    shutdown: &mut Shutdown,
    image_shutdown: Shutdown,
) {
    if !image_shutdown.drained {
        shutdown.drained = false;
    }
    if shutdown.error.is_none() {
        shutdown.error = image_shutdown.error;
    }
}

pub(super) fn apply_sleep_undrained_shutdown(
    shutdown: &mut Shutdown,
    controller: Option<&Arc<dyn crate::execution::SleepController>>,
) {
    if controller.is_some_and(|c| c.has_undrained_work()) {
        shutdown.drained = false;
    }
}

pub(super) fn check_async_transfers_health(metrics: &super::metrics::Metrics) -> Result<()> {
    for health in &metrics.async_transfer_health {
        health.check()?;
    }
    #[cfg(feature = "runtime-core")]
    if let Some(channels) = metrics.async_transfers.get() {
        for channel in channels {
            crate::async_transfer::validate_channel_health(
                channel.name(),
                channel.rank(),
                channel.state(),
                channel.fatal_error(),
            )?;
        }
    }
    Ok(())
}

/// While the runtime is in VMM sleep or a sleep/wake transition, `AsyncTransfer` channels may
/// intentionally be `Draining` or `Idle`. Still fail health immediately if any channel latched
/// a fatal fault or entered `Stopped` / `FailedDrain`.
pub(super) fn check_async_transfers_fatal_only(metrics: &super::metrics::Metrics) -> Result<()> {
    for health in &metrics.async_transfer_health {
        health.check_allowing_paused()?;
    }
    #[cfg(feature = "runtime-core")]
    if let Some(channels) = metrics.async_transfers.get() {
        for channel in channels {
            crate::async_transfer::validate_channel_health_paused(
                channel.name(),
                channel.rank(),
                channel.state(),
                channel.fatal_error(),
            )?;
        }
    }
    Ok(())
}

struct SleepTransitionGuard<'a>(Option<&'a AtomicBool>);

impl<'a> SleepTransitionGuard<'a> {
    fn new(flag: Option<&'a AtomicBool>) -> Self {
        if let Some(flag) = flag {
            flag.store(true, Ordering::Release);
        }
        Self(flag)
    }
}

impl Drop for SleepTransitionGuard<'_> {
    fn drop(&mut self) {
        if let Some(flag) = self.0 {
            flag.store(false, Ordering::Release);
        }
    }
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
        unsafe {
            Self::start_retaining_drain(
                manifest,
                config,
                queue_capacity,
                event_capacity,
                frontend,
                peers,
                policy,
                crate::scheduler::DiffusionPolicyConfig::default(),
                true,
            )
        }
        .map_err(|failure| failure.message)
    }

    /// # Safety
    /// Prepared resources remain exclusive and retained until confirmed drain,
    /// including when startup returns a failure with `drained` set to false.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn start_retaining_drain(
        manifest: ExecutionManifest,
        config: ModelConfig,
        queue_capacity: usize,
        event_capacity: usize,
        frontend: Arc<crate::frontend::Frontend>,
        peers: Option<crate::execution::RankPeers>,
        policy: crate::scheduler::PolicyConfig,
        diffusion_policy: crate::scheduler::DiffusionPolicyConfig,
        log_to_stderr: bool,
    ) -> std::result::Result<Self, super::StartFailure> {
        unsafe {
            Self::start_with_graph_cost_cache(
                manifest,
                config,
                queue_capacity,
                event_capacity,
                frontend,
                peers,
                policy,
                diffusion_policy,
                log_to_stderr,
                None,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn start_with_graph_cost_cache(
        manifest: ExecutionManifest,
        config: ModelConfig,
        queue_capacity: usize,
        event_capacity: usize,
        frontend: Arc<crate::frontend::Frontend>,
        peers: Option<crate::execution::RankPeers>,
        policy: crate::scheduler::PolicyConfig,
        diffusion_policy: crate::scheduler::DiffusionPolicyConfig,
        log_to_stderr: bool,
        graph_cost_cache: Option<super::GraphCostCacheLocation>,
    ) -> std::result::Result<Self, super::StartFailure> {
        unsafe {
            Self::start_with_graph_cost_cache_and_qos(
                manifest,
                config,
                queue_capacity,
                event_capacity,
                frontend,
                peers,
                policy,
                diffusion_policy,
                log_to_stderr,
                graph_cost_cache,
                false,
                true,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn start_with_graph_cost_cache_and_qos(
        manifest: ExecutionManifest,
        config: ModelConfig,
        queue_capacity: usize,
        event_capacity: usize,
        frontend: Arc<crate::frontend::Frontend>,
        peers: Option<crate::execution::RankPeers>,
        policy: crate::scheduler::PolicyConfig,
        diffusion_policy: crate::scheduler::DiffusionPolicyConfig,
        log_to_stderr: bool,
        graph_cost_cache: Option<super::GraphCostCacheLocation>,
        managed_qos: bool,
        lora_span_decode_skip: bool,
    ) -> std::result::Result<Self, super::StartFailure> {
        #[cfg(all(feature = "runtime-core", target_os = "linux"))]
        let graph_cost_cache = match &peers {
            None => graph_cost_cache.map(|location| (location, vec![manifest.device])),
            Some(crate::execution::RankPeers::Threads(ranks)) => {
                let devices: Vec<i32> = std::iter::once(manifest.device)
                    .chain(ranks.iter().map(|r| r.device))
                    .collect();
                graph_cost_cache.map(|location| (location, devices))
            }
            Some(crate::execution::RankPeers::Processes(_)) => None,
        };
        #[cfg(not(all(feature = "runtime-core", target_os = "linux")))]
        let graph_cost_cache: Option<(super::GraphCostCacheLocation, Vec<i32>)> = {
            let _ = graph_cost_cache;
            None
        };
        let engram = collect_engram_stats(&manifest, peers.as_ref());
        let (engram_overlays, engram_tables) =
            collect_engram_overlays_and_tables(&manifest, peers.as_ref());
        let async_transfer_health = collect_async_transfer_health(&manifest, peers.as_ref());
        let persistent_worker = manifest
            .persistent_workers
            .first()
            .and_then(crate::execution::PersistentWorkerDescriptor::reader);
        let input_store = manifest
            .offload
            .as_ref()
            .and_then(|binding| binding.inputs());
        Self::start_with_runtime_executor(
            manifest,
            config,
            queue_capacity,
            event_capacity,
            frontend,
            policy,
            diffusion_policy,
            engram,
            engram_overlays,
            engram_tables,
            async_transfer_health,
            persistent_worker,
            input_store,
            log_to_stderr,
            graph_cost_cache,
            managed_qos,
            lora_span_decode_skip,
            move |manifest, worker_metrics| {
                validate_rank_process_offload(peers.as_ref(), manifest.offload.as_ref())?;
                // Open the host prefix store before RankExecutor::new starts any
                // persistent worker graph: GPU codec initialization calls
                // cuModuleLoadData, which can deadlock in the CUDA driver while
                // a persistent worker kernel is resident.
                let mut drain_store_timeout = std::time::Duration::ZERO;
                let store = manifest
                    .offload
                    .as_ref()
                    .and_then(|binding| {
                        let copy_gate = binding.copy_gate();
                        let gpu_codecs = binding.gpu_codecs();
                        let offload_hub = binding.offload_hub();
                        binding.take().map(|(prepared, gpu_cubins)| {
                            (prepared, gpu_cubins, copy_gate, gpu_codecs, offload_hub)
                        })
                    })
                    .map(|(prepared, gpu_cubins, copy_gate, gpu_codecs, offload_hub)| {
                        drain_store_timeout = prepared.drain_on_shutdown;
                        if let Some(rank) = prepared.geometry.first() {
                            worker_metrics.codec_placement(rank.placement);
                        }
                        if let Some(warning) = prepared.intake_warning() {
                            if log_to_stderr {
                                eprintln!("warning: {warning}");
                            }
                        }
                        crate::offload::open_with_shared_gpu_codecs(
                            prepared,
                            gpu_cubins,
                            copy_gate,
                            gpu_codecs,
                            offload_hub,
                        )
                    })
                    .transpose()?;
                // SAFETY: start's caller retains all prepared resources through
                // confirmed drain. This thread exclusively owns the executor;
                // construction binds both streams to the manifest's context.
                let executor = match unsafe { RankExecutor::new(manifest, peers) } {
                    Ok(executor) => executor,
                    Err(error) => {
                        let mut shutdown = Shutdown {
                            drained: true,
                            error: Some(error.clone()),
                        };
                        close_store(store, &mut shutdown);
                        return Err(error);
                    }
                };
                Ok((executor, store, drain_store_timeout))
            },
        )
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn start_with_executor<E, F>(
        manifest: ExecutionManifest,
        config: ModelConfig,
        queue_capacity: usize,
        event_capacity: usize,
        frontend: Arc<crate::frontend::Frontend>,
        policy: crate::scheduler::PolicyConfig,
        diffusion_policy: crate::scheduler::DiffusionPolicyConfig,
        make_executor: F,
    ) -> std::result::Result<Self, super::StartFailure>
    where
        E: RuntimeExecutor,
        F: FnOnce(ExecutionManifest) -> Result<E> + Send + 'static,
    {
        let (engram_overlays, engram_tables) =
            collect_engram_overlays_and_tables(&manifest, None);
        Self::start_with_runtime_executor(
            manifest,
            config,
            queue_capacity,
            event_capacity,
            frontend,
            policy,
            diffusion_policy,
            Vec::new(),
            engram_overlays,
            engram_tables,
            Vec::new(),
            None,
            None,
            false,
            None,
            false,
            true,
            move |manifest, _| Ok((make_executor(manifest)?, None, std::time::Duration::ZERO)),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn start_with_runtime_executor<E, F>(
        manifest: ExecutionManifest,
        config: ModelConfig,
        queue_capacity: usize,
        event_capacity: usize,
        frontend: Arc<crate::frontend::Frontend>,
        policy: crate::scheduler::PolicyConfig,
        diffusion_policy: crate::scheduler::DiffusionPolicyConfig,
        engram: Vec<Arc<crate::engram::Stats>>,
        engram_overlays: Vec<Arc<crate::engram::EngramOverlayHandle>>,
        engram_tables: Vec<super::overlays::EngramTableSummary>,
        async_transfer_health: Vec<crate::execution::AsyncTransferHealth>,
        persistent_worker: Option<crate::execution::PersistentWorkerReader>,
        input_store: Option<flare_selene::input::InputStore>,
        log_to_stderr: bool,
        graph_cost_cache: Option<(super::GraphCostCacheLocation, Vec<i32>)>,
        managed_qos: bool,
        lora_span_decode_skip: bool,
        make_executor: F,
    ) -> std::result::Result<Self, super::StartFailure>
    where
        E: RuntimeExecutor,
        F: FnOnce(
                ExecutionManifest,
                &super::metrics::Metrics,
            ) -> Result<(E, Option<Box<dyn flare_selene::HostStore>>, std::time::Duration)>
            + Send
            + 'static,
    {
        #[cfg(not(all(feature = "runtime-core", target_os = "linux")))]
        let _ = (log_to_stderr, graph_cost_cache);
        crate::model::catalog::validate(&config, &manifest)?;
        super::observation::initialize_clock();
        let copy_gate_defer_active_pct = copy_gate_defer_active_pct_from_env()?;
        if queue_capacity == 0 || queue_capacity > 1024 || !(2..=4096).contains(&event_capacity) {
            return Err("invalid native request/event queue capacity".into());
        }
        let diffusion_catalog = if config.contract.is_omni() {
            let catalog = crate::scheduler::DiffusionCatalog::from_contract(
                &manifest,
                &config.contract,
            )?
            .with_max_active(config.limits.max_active)?;
            diffusion_policy.validate()?;
            Some(Arc::new(catalog))
        } else {
            None
        };
        // Report in-graph grammar delivery only when the manifest satisfies full standard async
        // grammar coverage and—for speculative cores—covers at least one multi-token speculative
        // or mixed graph so enabling strict grammars does not disable speculative decoding.
        let has_grammar_delivery = async_grammar_coverage(&manifest).0
            && (config.speculative_widths.is_empty()
                || manifest.graphs.iter().any(|g| {
                    matches!(g.kind, GraphKind::Speculative | GraphKind::Mixed)
                        && g.token_capacity > 1
                        && g.grammar_delivery
                }));
        let manifest_buffers = Arc::new(manifest.buffers.clone());
        let max_resume_batch = manifest
            .graphs
            .iter()
            .filter(|g| g.kind == GraphKind::Resume)
            .map(|g| g.batch_capacity)
            .max()
            .unwrap_or(0);
        let has_scored_prefill = manifest
            .graphs
            .iter()
            .any(|g| g.kind == GraphKind::ScoredPrefill);
        let tap_hub = super::observatory::TapHub::new();
        let worker_tap_hub = Arc::clone(&tap_hub);
        let worker_engram_overlays = engram_overlays.clone();
        let worker_diffusion_catalog = diffusion_catalog.clone();
        let request_limit = queue_capacity + config.limits.max_active;
        let capacity = Arc::new(tokio::sync::Semaphore::new(request_limit));
        let worker_input_store = input_store.clone();
        let config = Arc::new(config);
        let channel_limit = if managed_qos {
            request_limit
        } else {
            queue_capacity
        };
        let (sender, receiver) = mpsc::sync_channel(channel_limit);
        let (admin_tx, admin_rx) = mpsc::sync_channel(32);
        let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<usize>>(1);
        let stop = Arc::new(AtomicBool::new(false));
        let healthy = Arc::new(AtomicBool::new(false));
        let sleep_controller: Arc<Mutex<Option<Arc<dyn crate::execution::SleepController>>>> =
            Arc::new(Mutex::new(None));
        let sleep_state = Arc::new(Mutex::new(crate::execution::SleepStatus::default()));
        let sleep_transitioning = Arc::new(AtomicBool::new(false));
        let active_vips = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let worker_stop = stop.clone();
        let worker_health = healthy.clone();
        let worker_config = config.clone();
        let worker_sleep_controller = sleep_controller.clone();
        let worker_sleep_state = sleep_state.clone();
        let worker_sleep_transitioning = sleep_transitioning.clone();
        let worker_active_vips = active_vips.clone();
        let finished = Arc::new((Mutex::new(false), Condvar::new()));
        let worker_finished = finished.clone();
        let mut metrics = super::metrics::Metrics::new(
            config.limits.pages,
            config.contract.cache.page_tokens,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        )
        .with_device_pages(config.device_pages.unwrap_or(config.limits.pages))
        .with_speculation(&config, &manifest.graphs);
        metrics.engram = engram;
        metrics.async_transfer_health = async_transfer_health;
        metrics.persistent_worker = persistent_worker;
        metrics.copy_gate = manifest
            .copy_gate
            .clone()
            .or_else(|| manifest.offload.as_ref().and_then(|b| b.copy_gate()));
        let metrics = Arc::new(metrics);
        metrics.scheduler_trace.configure(&manifest.graphs);
        let worker_metrics = metrics.clone();
        let thread = thread::Builder::new()
            .name("flare-model".into())
            .spawn(move || {
                let (mut executor, store, drain_store_timeout) =
                    match make_executor(manifest, &worker_metrics) {
                        Ok(tuple) => tuple,
                        Err(error) => {
                        let _ = ready_tx.send(Err(error.clone()));
                        return Shutdown {
                            drained: true,
                            error: Some(error),
                        };
                    }
                };
                let mut scheduler = match crate::model::scheduler_capabilities_with_manifest(
                    &worker_config,
                    executor.manifest(),
                )
                .and_then(|capabilities| {
                    let mut scheduler = RequestScheduler::new(
                        worker_config.identity,
                        worker_config.limits,
                        capabilities,
                    )?;
                    if let Some(device_pages) = worker_config.device_pages {
                        scheduler.set_device_pages(device_pages);
                    }
                    let audio_slots = worker_config
                        .contract
                        .audio_input
                        .effective_feature_slots(worker_config.limits.max_active);
                    if audio_slots > 0 {
                        scheduler.set_audio_input_slots(audio_slots);
                    }
                    if executor.manifest().shared_host_kv.is_some() {
                        scheduler.set_shared_host_kv(true);
                    }
                    if let Some(catalog) = &worker_diffusion_catalog {
                        scheduler.with_diffusion((**catalog).clone(), diffusion_policy)
                    } else {
                        Ok(scheduler)
                    }
                }) {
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
                            scheduler.share_snapshot_pages(&cache.snapshot_pages)
                        }
                        _ => Ok(()),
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
                        let mut scored = Vec::new();
                        let mut terminal = Vec::new();
                        let mut prefill = Vec::new();
                        let mut packed = Vec::new();
                        for graph in &executor.manifest().graphs {
                            match (graph.kind, graph.batch_capacity) {
                                (GraphKind::ScoredPrefill, 1) => scored.push(graph.token_capacity),
                                (GraphKind::TerminalPrefill, 1) => {
                                    terminal.push(graph.token_capacity)
                                }
                                (GraphKind::Prefill, 1) => prefill.push(graph.token_capacity),
                                (GraphKind::Prefill | GraphKind::TerminalPrefill, 2..) => packed
                                    .push((
                                        graph.kind,
                                        graph.batch_capacity,
                                        graph.token_capacity,
                                        graph.packed_token_capacity,
                                    )),
                                _ => {}
                            }
                        }
                        scheduler.scored_prefill_graphs(&scored)?;
                        scheduler.terminal_prefill_graphs(&terminal)?;
                        scheduler.prefill_graphs(&prefill)?;
                        scheduler.packed_prefill_graphs(&packed)
                    })
                    .and_then(|()| {
                        scheduler.speculative_graphs(
                            &executor
                                .manifest()
                                .graphs
                                .iter()
                                .filter(|graph| matches!(graph.kind, GraphKind::Speculative))
                                .map(|graph| (graph.batch_capacity, graph.token_capacity))
                                .collect::<std::collections::BTreeSet<_>>()
                                .into_iter()
                                .collect::<Vec<_>>(),
                        )
                    })
                    .and_then(|()| {
                        let copy_graphs = crate::model::copy_graphs_with_manifest(
                            &worker_config,
                            executor.manifest(),
                        )?;
                        scheduler.configure_copy_graphs(copy_graphs)
                    })
                {
                    let mut shutdown = executor.close();
                    close_store(store, &mut shutdown);
                    shutdown.error.get_or_insert(error.clone());
                    let _ = ready_tx.send(Err(error));
                    return shutdown;
                }
                let omni_diffusion = if let Some(catalog) = worker_diffusion_catalog {
                    let inputs = match super::diffusion_runtime::DiffusionInputs::new(
                        &worker_config,
                        executor.manifest(),
                    ) {
                        Ok(inputs) => inputs,
                        Err(error) => {
                            let mut shutdown = executor.close();
                            close_store(store, &mut shutdown);
                            shutdown.error.get_or_insert(error.clone());
                            let _ = ready_tx.send(Err(error));
                            return shutdown;
                        }
                    };
                    let slots = catalog.state_rows;
                    let mut active = Vec::with_capacity(slots);
                    active.resize_with(slots, || None);
                    Some(OmniDiffusion {
                        catalog,
                        inputs,
                        waiting: VecDeque::new(),
                        active,
                    })
                } else {
                    None
                };
                #[cfg(all(feature = "runtime-core", target_os = "linux"))]
                let graph_cost_cache = graph_cost_cache.and_then(|((root, core), rank_devices)| {
                    match cost_cache::Cache::new(
                        root,
                        core,
                        &rank_devices,
                        &worker_config,
                        executor.manifest(),
                    ) {
                        Ok(cache) => {
                            let restored = match cache.load(&mut scheduler) {
                                Ok(n) => {
                                    if n > 0 && log_to_stderr {
                                        eprintln!("Scheduler graph costs restored: {n}");
                                    }
                                    n
                                }
                                Err(error) => {
                                    if log_to_stderr {
                                        eprintln!(
                                            "warning: scheduler graph cost cache: {error}"
                                        );
                                    }
                                    0
                                }
                            };
                            Some((cache, restored))
                        }
                        Err(error) => {
                            if log_to_stderr {
                                eprintln!("warning: scheduler graph cost cache: {error}");
                            }
                            None
                        }
                    }
                });
                let mut worker = Worker::new(
                    &worker_config,
                    &frontend,
                    &worker_stop,
                    &worker_metrics,
                    scheduler,
                    receiver,
                    admin_rx,
                    worker_sleep_controller,
                    worker_sleep_state,
                    queue_capacity,
                );
                worker.omni = omni_diffusion;
                worker.tap_hub = worker_tap_hub;
                worker.engram_overlays = worker_engram_overlays;
                worker.tap_geometry = super::observatory::ObservatoryGeometry::discover(
                    &executor.manifest().buffers,
                    max_resume_batch,
                    has_scored_prefill,
                )
                .ok()
                .and_then(|g| g.tap);
                worker.think_delimiters =
                    super::observatory::resolve_think_token_ids(&frontend, &worker_config);
                worker.lora_span_decode_skip = lora_span_decode_skip;
                if managed_qos {
                    worker.qos = Some(qos::QosState::default());
                    worker.attach_active_vips(&worker_active_vips);
                }
                worker.copy_gate_defer_active_pct = copy_gate_defer_active_pct;
                worker.drain_store_timeout = drain_store_timeout;
                #[cfg(all(feature = "runtime-core", target_os = "linux"))]
                if let Some((cache, _restored)) = graph_cost_cache {
                    worker.attach_cost_cache(cache);
                }
                worker.attach_store(store);
                worker.attach_health(&worker_health);
                worker.attach_sleep_transitioning(&worker_sleep_transitioning);
                if worker.config.contract.vision.enabled() {
                    worker.image_preparation = Some(ImagePreparation::new(worker_input_store));
                }
                // Narrow affinity only after RankExecutor, host offload (including the
                // shared KV-codec and disk threads), and image preparation have started
                // so background workers keep the full process cpuset.
                flare_eos::prefer_high_capacity_cpus();
                worker.update_metrics();
                worker_health.store(true, Ordering::Release);
                let _ = ready_tx.send(Ok(executor.world_size()));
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
                let mut image_shutdown = Shutdown {
                    drained: true,
                    error: None,
                };
                if let Some(mut image_preparation) = worker.image_preparation.take() {
                    image_preparation.close(&mut image_shutdown);
                }
                let mut shutdown = executor.close();
                apply_image_preparation_shutdown(&mut shutdown, image_shutdown);
                apply_sleep_undrained_shutdown(
                    &mut shutdown,
                    worker
                        .sleep_controller
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .as_ref(),
                );
                if error.is_none()
                    && shutdown.drained
                    && !worker.drain_store_timeout.is_zero()
                    && worker.sleeping_level().is_none()
                    && !worker.draining_for_sleep
                {
                    worker.flush_deferred_active_copyouts_for_shutdown();
                }
                worker.close_store(&mut shutdown);
                if shutdown.drained {
                    #[cfg(all(feature = "runtime-core", target_os = "linux"))]
                    if error.is_none()
                        && shutdown.error.is_none()
                        && let Some(cache) = worker.take_cost_cache()
                        && let Err(error) = cache.save(&worker.scheduler)
                        && log_to_stderr
                    {
                        eprintln!("warning: scheduler graph cost cache: {error}");
                    }
                    let _ = worker.scheduler.release_after_shutdown(&shutdown);
                    worker.update_metrics();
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
            Ok(Ok(world_size)) => Ok(Self {
                sender,
                admin_tx,
                stop,
                healthy,
                config,
                diffusion_catalog,
                event_capacity,
                input_store,
                has_grammar_delivery,
                capacity,
                thread: Mutex::new(Some(thread)),
                shutdown: Mutex::new(None),
                finished,
                metrics,
                sleep_controller,
                sleep_state,
                sleep_transitioning,
                active_vips,
                manifest_buffers,
                world_size,
                max_resume_batch,
                has_scored_prefill,
                tap_hub,
                engram_overlays,
                engram_tables,
                lora_span_decode_skip,
            }),
            result => {
                let shutdown = thread.join().unwrap_or_else(|_| Shutdown {
                    drained: false,
                    error: Some(Error::execution(
                        ExecutionError::Worker,
                        "model thread panicked before readiness",
                    )),
                });
                let message = match result {
                    Ok(Err(error)) => error,
                    Err(disconnected) => super::readiness_failure(
                        "model worker exited before readiness",
                        disconnected,
                        shutdown.error,
                    ),
                    Ok(Ok(_)) => unreachable!("ready success handled above"),
                };
                Err(super::StartFailure {
                    message,
                    drained: shutdown.drained,
                })
            }
        }
    }

    pub fn lora_span_decode_skip(&self) -> bool {
        self.lora_span_decode_skip
    }

    pub fn supports_diffusion(&self) -> bool {
        self.diffusion_catalog.is_some()
    }

    pub fn diffusion_catalog(&self) -> Option<&crate::scheduler::DiffusionCatalog> {
        self.diffusion_catalog.as_deref()
    }

    pub fn generate_diffusion(
        &self,
        requests: Vec<super::diffusion_runtime::DiffusionRequest>,
    ) -> Result<Vec<super::diffusion_runtime::DiffusionGeneration>> {
        let Some(catalog) = self.diffusion_catalog.as_ref() else {
            return Err(Error::admission(
                AdmissionError::Feature,
                "image generation is not supported by this model core",
            ));
        };
        if requests.is_empty() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "diffusion request group must be nonempty",
            ));
        }
        if !self.healthy() {
            return Err(Error::admission(
                AdmissionError::Unavailable,
                "prepared model runtime is unavailable",
            ));
        }
        if self.sleep_or_transitioning() {
            return Err(Error::admission(
                AdmissionError::Unavailable,
                "server is sleeping",
            ));
        }
        super::diffusion_runtime::validate_diffusion_requests(catalog, &self.config, &requests)?;

        let mut permits = Vec::with_capacity(requests.len());
        for _ in 0..requests.len() {
            let permit = self.capacity.clone().try_acquire_owned().map_err(|_| {
                Error::admission(
                    AdmissionError::Capacity,
                    "native generation capacity is full",
                )
            })?;
            permits.push(Arc::new(permit));
        }

        let (incoming, generations) = super::diffusion_runtime::build_diffusion_generations(
            requests,
            permits,
            self.event_capacity,
        );
        self.sender
            .try_send(WorkerMessage::Diffusion(incoming))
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

    pub(crate) fn pin_named_checkpoint(
        &self,
        id: String,
        key: flare_selene::PrefixKey,
        metadata_json: Option<String>,
    ) -> Result<flare_selene::NamedPinStatus> {
        self.admin_request(|reply| AdminCommand::PinNamedCheckpoint {
            id,
            key,
            metadata_json,
            reply,
        })
    }

    pub(crate) fn unpin_named_checkpoint(&self, id: String) -> Result<bool> {
        self.admin_request(|reply| AdminCommand::UnpinNamedCheckpoint { id, reply })
    }

    pub(crate) fn list_named_checkpoints(&self) -> Result<Vec<flare_selene::NamedCheckpointPin>> {
        self.admin_request(AdminCommand::ListNamedCheckpoints)
    }

    pub(crate) fn get_named_checkpoint(
        &self,
        id: String,
    ) -> Result<Option<flare_selene::NamedCheckpointPin>> {
        self.admin_request(|reply| AdminCommand::GetNamedCheckpoint { id, reply })
    }

    pub(crate) fn named_checkpoint_dir(&self) -> Result<Option<std::path::PathBuf>> {
        self.admin_request(AdminCommand::NamedCheckpointDir)
    }

    pub(crate) fn drain_named_pin_outcomes(&self) -> Result<Vec<flare_selene::NamedPinOutcome>> {
        self.admin_request(AdminCommand::DrainNamedPinOutcomes)
    }

    pub(crate) fn input_store(&self) -> Option<&flare_selene::input::InputStore> {
        self.input_store.as_ref()
    }

    pub fn has_grammar_delivery(&self) -> bool {
        self.has_grammar_delivery
    }

    pub(super) fn sleep_or_transitioning(&self) -> bool {
        self.sleep_status().is_sleeping || self.sleep_transitioning.load(Ordering::Acquire)
    }

    pub fn healthy(&self) -> bool {
        if !self.healthy.load(Ordering::Acquire) || self.stop.load(Ordering::Acquire) {
            return false;
        }
        if self.sleep_or_transitioning() {
            return check_async_transfers_fatal_only(&self.metrics).is_ok();
        }
        check_async_transfers_health(&self.metrics).is_ok()
    }

    pub(super) fn active_vip_count(&self) -> usize {
        self.active_vips.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub(crate) fn set_active_vip_count_for_test(&self, count: usize) {
        self.active_vips.store(count, Ordering::Release);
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
    /// Attach a VMM sleep/wake controller owned by the model loader.
    pub fn attach_sleep_controller(&self, controller: Arc<dyn crate::execution::SleepController>) {
        *self
            .sleep_controller
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(controller);
    }
    /// Current VMM sleep state sampled without blocking the model worker loop.
    pub fn sleep_status(&self) -> crate::execution::SleepStatus {
        *self.sleep_state.lock().unwrap_or_else(|e| e.into_inner())
    }
    /// Whether a VMM sleep controller is attached to this runtime.
    pub fn has_sleep_controller(&self) -> bool {
        self.sleep_controller
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }
    /// Preferred sleep level for this runtime's hardware topology (`Level2` on integrated GPUs,
    /// `Level1` on discrete GPUs).
    pub fn default_sleep_level(&self) -> crate::execution::SleepLevel {
        self.sleep_controller
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or(crate::execution::SleepLevel::Level1, |c| {
                c.default_sleep_level()
            })
    }
    /// Pre-validate sleep feasibility before pausing HTTP admission.
    pub fn validate_sleep(&self, level: crate::execution::SleepLevel) -> Result<()> {
        if !self.healthy() {
            return Err(Error::admission(
                AdmissionError::Unavailable,
                "prepared model runtime is unavailable",
            ));
        }
        let controller = self
            .sleep_controller
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .ok_or_else(|| {
                Error::admission(
                    AdmissionError::Feature,
                    "VMM GPU sleep is not configured for this runtime",
                )
            })?;
        let current = self.sleep_status();
        if current.is_sleeping
            && current.level == Some(2)
            && level == crate::execution::SleepLevel::Level1
        {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "server is already sleeping at level 2; wake before sleeping at level 1",
            ));
        }
        controller.validate(level)
    }
    fn admin_request<T>(
        &self,
        build: impl FnOnce(mpsc::SyncSender<Result<T>>) -> AdminCommand,
    ) -> Result<T> {
        if !self.healthy() {
            return Err(Error::admission(
                AdmissionError::Unavailable,
                "prepared model runtime is unavailable",
            ));
        }
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.admin_tx.send(build(reply_tx)).map_err(|_| {
            Error::admission(
                AdmissionError::Unavailable,
                "native model worker disconnected",
            )
        })?;
        reply_rx.recv().map_err(|_| {
            Error::admission(
                AdmissionError::Unavailable,
                "native model worker exited before completing admin command",
            )
        })?
    }
    /// Evict all unpinned GPU prefix-cache checkpoints and notify any attached host store.
    pub fn reset_cache(&self) -> Result<crate::execution::CacheResetReport> {
        self.admin_request(AdminCommand::CacheReset)
    }
    /// Eagerly evict unpinned GPU prefix-cache checkpoints along the branch(es) matching
    /// `histories` strictly beyond `retain_up_to_tokens` and notify any attached host store.
    pub fn evict_prefix_branch(
        &self,
        histories: Vec<crate::cache::PrefixHistory>,
        retain_up_to_tokens: u64,
    ) -> Result<crate::execution::CacheEvictionReport> {
        self.admin_request(|reply| AdminCommand::EvictPrefixBranch {
            histories,
            retain_up_to_tokens,
            reply: Some(reply),
        })
    }
    /// Fire-and-forget variant of [`Self::evict_prefix_branch`] used by abort/cancel cleanup paths.
    pub fn evict_prefix_branch_detached(
        &self,
        histories: Vec<crate::cache::PrefixHistory>,
        retain_up_to_tokens: u64,
    ) {
        if !self.healthy() || histories.is_empty() {
            return;
        }
        let _ = self.admin_tx.send(AdminCommand::EvictPrefixBranch {
            histories,
            retain_up_to_tokens,
            reply: None,
        });
    }
    /// Drain native execution and Selene transfers, evict GPU KV, and release VMM physical backing.
    pub fn sleep(
        &self,
        level: crate::execution::SleepLevel,
        timeout: std::time::Duration,
    ) -> Result<SleepReport> {
        self.admin_request(|reply| AdminCommand::Sleep {
            level,
            timeout,
            reply,
        })
    }
    /// Re-create VMM physical backing, restore weights and multi-VA cache aliases, and resume workers.
    pub fn wake_up(&self) -> Result<WakeReport> {
        self.admin_request(AdminCommand::Wake)
    }
    /// Exported manifest buffer descriptors captured at startup for overlay discovery.
    pub fn manifest_buffers(&self) -> &[crate::execution::BufferDescriptor] {
        &self.manifest_buffers
    }
    /// Number of coordinated tensor-parallel ranks serving this runtime.
    pub fn world_size(&self) -> usize {
        self.world_size
    }
    /// Maximum `GraphKind::Resume` batch capacity exported in the manifest (`0` if absent).
    pub(crate) fn max_resume_batch(&self) -> usize {
        self.max_resume_batch
    }
    /// Whether the manifest exports at least one `GraphKind::ScoredPrefill` graph.
    pub(crate) fn has_scored_prefill(&self) -> bool {
        self.has_scored_prefill
    }
    /// Shared pub-sub hub for live `ITAP`/`ITOK` activation tap frames.
    pub(crate) fn tap_hub(&self) -> &Arc<super::observatory::TapHub> {
        &self.tap_hub
    }
    /// Project `[K, hidden_dim]` pre-norm FP32 hidden vectors through `final_norm + lm_head`
    /// using the exported `Resume` graph with `obs_proj_enable = [1]` and `live_rows = [0]`.
    pub fn observatory_project_logits(&self, vecs_f32: &[f32]) -> Result<Vec<f32>> {
        self.admin_request(|reply| AdminCommand::ObservatoryProjectLogits {
            vecs_f32: vecs_f32.to_vec(),
            reply,
        })
    }
    /// Toggle `obs_tap_enable` across all ranks between scheduler frames.
    pub(crate) fn set_tap_enable(&self, enabled: bool) -> Result<()> {
        self.admin_request(|reply| AdminCommand::SetTapEnable { enabled, reply })
    }
    /// Wait for any active non-probe `ScoredPrefill` work to finish, block new non-probe
    /// `ScoredPrefill` admissions, drain in-flight frames, and upload observatory probe/patch
    /// buffers across all ranks.
    pub(crate) fn arm_observatory_probe(
        &self,
        per_rank: Vec<Vec<crate::execution::OwnedUpload>>,
    ) -> Result<()> {
        self.admin_request(|reply| AdminCommand::ArmObservatoryProbe { per_rank, reply })
    }
    /// Drain in-flight frames, reset observatory probe/patch enable buffers across all ranks,
    /// and re-enable non-probe `ScoredPrefill` admissions.
    pub(crate) fn disarm_observatory_probe(
        &self,
        per_rank: Vec<Vec<crate::execution::OwnedUpload>>,
    ) -> Result<()> {
        self.admin_request(|reply| AdminCommand::DisarmObservatoryProbe { per_rank, reply })
    }
    /// Pause non-exclusive user execution once a slot is available, drain in-flight frames,
    /// and upload temporary `obs_steer_*` buffers without mutating live overlay digests.
    pub(crate) fn arm_exclusive_steering(
        &self,
        per_rank: Vec<Vec<crate::execution::OwnedUpload>>,
    ) -> Result<()> {
        self.admin_request(|reply| AdminCommand::ArmExclusiveSteering { per_rank, reply })
    }
    /// Drain in-flight frames, reap cancelled slots, restore base `obs_steer_*` buffers, and
    /// resume normal non-exclusive scheduling.
    pub(crate) fn disarm_exclusive_steering(
        &self,
        per_rank: Vec<Vec<crate::execution::OwnedUpload>>,
    ) -> Result<()> {
        self.admin_request(|reply| AdminCommand::DisarmExclusiveSteering { per_rank, reply })
    }
    pub(crate) fn engram_overlays(&self) -> &[Arc<crate::engram::EngramOverlayHandle>] {
        &self.engram_overlays
    }
    pub(crate) fn engram_tables(&self) -> &[super::overlays::EngramTableSummary] {
        &self.engram_tables
    }
    /// Broadcast a CPU shadow Engram overlay snapshot (or clear `None`) to rank 0 and all
    /// peer ranks (`RankPeers::Processes` included) cleanly between frames.
    pub(crate) fn set_engram_overlay(
        &self,
        state: Option<Arc<crate::engram::EngramOverlayState>>,
    ) -> Result<()> {
        self.admin_request(|reply| AdminCommand::SetEngramOverlay { state, reply })
    }
    /// Upload distinct per-rank persistent buffer payloads between scheduler frames without
    /// dropping or failing active requests.
    pub fn upload_rank_buffers(
        &self,
        per_rank: Vec<Vec<crate::execution::OwnedUpload>>,
    ) -> Result<()> {
        self.admin_request(|reply| AdminCommand::UploadRankBuffers { per_rank, reply })
    }
    /// Read a validated byte slice from a persistent rank-0 device buffer between scheduler frames.
    pub fn read_rank0_buffer(
        &self,
        buffer: String,
        offset: usize,
        nbytes: usize,
    ) -> Result<Vec<u8>> {
        self.admin_request(|reply| AdminCommand::ReadRank0Buffer {
            buffer,
            offset,
            nbytes,
            reply,
        })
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

    /// Prefill `prompt` without decoding tokens (`max_new_tokens = 0`, `prefill_only = true`,
    /// `preserve_message_anchor = true`) so Helios publishes a prompt-end `Anchor` checkpoint.
    pub fn prefill_anchor(&self, mut prompt: Prompt) -> Result<Generation> {
        prompt.max_new_tokens = 0;
        prompt.prefill_only = true;
        prompt.preserve_message_anchor = true;
        prompt.reasoning_cut = None;
        prompt.grammar = None;
        prompt.tml_guard = None;
        prompt.stop_sequences.clear();
        prompt.stop_strings.clear();
        prompt.logprobs = false;
        prompt.logprob_token_ids.clear();
        prompt.prompt_logprobs = false;
        self.generate(prompt)
    }

    #[cfg(test)]
    pub(super) fn generate_observed(&self, prompt: Prompt, timestamps: bool) -> Result<Generation> {
        self.enqueue(prompt, Some(timestamps))
    }

    fn enqueue(&self, prompt: Prompt, observation: Option<bool>) -> Result<Generation> {
        self.enqueue_many(vec![prompt], observation, false, None)
            .map(|mut group| group.remove(0))
    }

    pub fn generate_many(&self, prompts: Vec<Prompt>) -> Result<Vec<Generation>> {
        self.enqueue_many(prompts, None, false, None)
    }

    pub(crate) fn generate_for_output(
        &self,
        prompts: Vec<Prompt>,
        observation: Option<bool>,
    ) -> Result<Vec<Generation>> {
        self.enqueue_many(prompts, observation, true, None)
    }

    #[cfg(test)]
    pub(crate) fn generate_for_output_with_qos(
        &self,
        prompts: Vec<Prompt>,
        observation: Option<bool>,
        qos: Option<(crate::qos::Grant, usize)>,
    ) -> Result<Vec<Generation>> {
        self.enqueue_many(
            prompts,
            observation,
            true,
            qos.map(|(grant, vip_slots)| qos::QosRequest::new(grant, vip_slots)),
        )
    }

    pub(crate) fn generate_for_output_with_tracked_qos(
        &self,
        prompts: Vec<Prompt>,
        observation: Option<bool>,
        grant: crate::qos::Grant,
        vip_slots: usize,
        in_transit_guard: Arc<crate::qos::signed::InTransitScopeGuard>,
        in_transit_tracker: crate::qos::signed::InTransitScopes,
    ) -> Result<Vec<Generation>> {
        self.enqueue_many(
            prompts,
            observation,
            true,
            Some(qos::QosRequest::with_in_transit(
                grant,
                vip_slots,
                in_transit_guard,
                in_transit_tracker,
            )),
        )
    }

    fn enqueue_many(
        &self,
        prompts: Vec<Prompt>,
        observation: Option<bool>,
        defer_completion: bool,
        mut qos: Option<qos::QosRequest>,
    ) -> Result<Vec<Generation>> {
        if !self.healthy() {
            return Err(Error::admission(
                AdmissionError::Unavailable,
                "prepared model runtime is unavailable",
            ));
        }
        if self.sleep_status().is_sleeping || self.sleep_transitioning.load(Ordering::Acquire) {
            return Err(Error::admission(
                AdmissionError::Unavailable,
                "server is sleeping",
            ));
        }
        let count = u32::try_from(prompts.len())
            .ok()
            .filter(|n| *n > 0)
            .ok_or("generation group must be nonempty and bounded")?;
        if let Some(qos_req) = &qos {
            if prompts.len() != 1 {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "signed QoS chat requests require exactly one generation",
                ));
            }
            if qos_req.vip_slots >= self.config.limits.max_active {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "QoS VIP slot reservation must be smaller than max_active",
                ));
            }
        }
        let capacity = Arc::new(
            self.capacity
                .clone()
                .try_acquire_many_owned(count)
                .map_err(|_| {
                    self.metrics
                        .admission_rejected(super::metrics::AdmissionLimit::GenerationCapacity);
                    Error::admission(
                        AdmissionError::Capacity,
                        "native generation capacity is full",
                    )
                })?,
        );
        let mut incoming_group = Vec::with_capacity(prompts.len());
        let mut generations = Vec::with_capacity(prompts.len());
        let has_audio_output = self
            .config
            .contract
            .graphs
            .iter()
            .any(crate::model::contract::GraphContract::has_standalone_ar_audio_output);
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
            let event_capacity = prompt.output_event_capacity(
                self.event_capacity,
                observation.is_some(),
                has_audio_output,
            )?;
            let (events, receiver) = async_mpsc::channel(event_capacity);
            let (admission, admitted) = oneshot::channel();
            let (first_token, first_token_ready) = oneshot::channel();
            let cancelled = Arc::new(AtomicBool::new(false));
            let failure = Arc::new(Mutex::new(None));
            let outcome = RequestOutcome::new(self.metrics.clone(), defer_completion);
            let derived_cache_salt = prompt.derive_cache_salt();
            let host_lookup = prompt.cache_write_policy.allows_gpu_checkpoints();
            let incoming = Incoming {
                _capacity: Some(capacity.clone()),
                arrival_ns: super::observation::monotonic_ns(),
                publications: Default::default(),
                prompt_score_end: if prompt.prompt_logprobs { prompt.tokens.len() } else { 0 },
                prompt_scored: 0,
                prompt,
                derived_cache_salt,
                events,
                admission: Mutex::new(Some(admission)),
                first_token: std::cell::Cell::new(Some(first_token)),
                cancelled: cancelled.clone(),
                failure: failure.clone(),
                outcome: outcome.clone(),
                metrics: self.metrics.clone(),
                observation,
                timings: Default::default(),
                record: Default::default(),
                host_lookup,
                readmitted: false,
                blocked: None,
                pool_lookup: None,
                pool_lookup_started: None,
                pool_lookup_reissued: false,
                host_lookup_outcome: None,
                pool_plan: None,
                restore_wait: RestoreWait::default(),
                coalesce_wait: PrefixCoalesceWait::default(),
                one_shot_mask: None,
                fanout_leader: None,
                qos: qos.take(),
            };
            let enqueue_ns = observation
                .filter(|timestamps| *timestamps)
                .map(|_| super::observation::monotonic_ns());
            incoming_group.push(incoming);
            generations.push(Generation {
                events: receiver,
                _capacity: Some(capacity.clone()),
                admission: admitted,
                admission_resolved: false,
                first_token: Some(first_token_ready),
                cancelled,
                failure,
                outcome,
                enqueue_ns,
            });
        }
        self.sender
            .try_send(WorkerMessage::Text(incoming_group))
            .map_err(|error| match error {
                mpsc::TrySendError::Full(_) => {
                    self.metrics
                        .admission_rejected(super::metrics::AdmissionLimit::RequestQueue);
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

pub(super) fn classify_image_preparation_error(error: Error) -> Error {
    match error {
        Error::Admission(_) => error,
        Error::Execution(ExecutionError::Drain(_)) => {
            error.admission_context(AdmissionError::Unavailable)
        }
        Error::Frontend(crate::FrontendError::ImageDecode(_)) => {
            error.admission_context(AdmissionError::Image)
        }
        other => other,
    }
}

pub(super) type ImagePreparationJob = (
    RequestHandle,
    crate::frontend::images::PreparedImageInput,
    Arc<AtomicBool>,
);
pub(super) type ImagePreparationResult = (
    RequestHandle,
    Result<Option<crate::frontend::images::ProcessedImages>>,
);

pub(super) struct ImagePreparation {
    sender: Option<mpsc::SyncSender<ImagePreparationJob>>,
    receiver: Option<mpsc::Receiver<ImagePreparationResult>>,
    stop: Arc<AtomicBool>,
    undrained: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl ImagePreparation {
    pub(super) fn new(store: Option<flare_selene::input::InputStore>) -> Self {
        let (sender, jobs) = mpsc::sync_channel::<ImagePreparationJob>(1);
        let (results, receiver) = mpsc::sync_channel(1);
        let stop = Arc::new(AtomicBool::new(false));
        let undrained = Arc::new(AtomicBool::new(false));
        let worker_stop = stop.clone();
        let worker_undrained = undrained.clone();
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
                if matches!(prepared, Err(Error::Execution(ExecutionError::Drain(_)))) {
                    worker_undrained.store(true, Ordering::Release);
                }
                if results.send((handle, prepared)).is_err() {
                    break;
                }
            }
        });
        Self {
            sender: Some(sender),
            receiver: Some(receiver),
            stop,
            undrained,
            thread: Some(thread),
        }
    }

    pub(super) fn try_send(
        &self,
        job: ImagePreparationJob,
    ) -> std::result::Result<(), mpsc::TrySendError<ImagePreparationJob>> {
        self.sender.as_ref().unwrap().try_send(job)
    }

    pub(super) fn try_recv(
        &self,
    ) -> std::result::Result<ImagePreparationResult, mpsc::TryRecvError> {
        self.receiver.as_ref().unwrap().try_recv()
    }

    pub(super) fn has_undrained_work(&self) -> bool {
        self.undrained.load(Ordering::Acquire)
    }

    pub(super) fn note_drain_error(&self, error: &Error) {
        if matches!(error, Error::Execution(ExecutionError::Drain(_))) {
            self.undrained.store(true, Ordering::Release);
        }
    }

    pub(super) fn close(&mut self, shutdown: &mut Shutdown) {
        self.stop.store(true, Ordering::Release);
        self.sender.take();
        self.receiver.take();
        if let Some(thread) = self.thread.take()
            && thread.join().is_err()
        {
            self.undrained.store(true, Ordering::Release);
            shutdown.drained = false;
            if shutdown.error.is_none() {
                shutdown.error = Some(Error::execution(
                    ExecutionError::Worker,
                    "image preparation thread panicked during shutdown",
                ));
            }
        }
        if self.undrained.load(Ordering::Acquire) {
            shutdown.drained = false;
            if shutdown.error.is_none() {
                shutdown.error = Some(Error::execution(
                    ExecutionError::Drain,
                    "image preparation left a CUDA stream undrained",
                ));
            }
        }
    }
}

impl Drop for ImagePreparation {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        self.sender.take();
        self.receiver.take();
        if let Some(thread) = self.thread.take()
            && thread.join().is_err()
        {
            self.undrained.store(true, Ordering::Release);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CopyoutResources {
    completed: crate::cache::Fence,
    active_requests: usize,
    free_slots: usize,
    retiring_slots: usize,
    free_pages: usize,
    free_device_pages: usize,
    free_host_pages: usize,
    free_snapshots: usize,
    snapshot_backing_pages: usize,
    cached_checkpoints: usize,
    cached_pages: usize,
    inbound_waiting: usize,
    checkpoint_anchor_guards: usize,
    exports: usize,
    next: Option<(usize, u32, bool)>,
}

impl CopyoutResources {
    fn capture(
        scheduler: &RequestScheduler,
        exports: usize,
        max_active: usize,
        active: &[Option<Active<'_>>],
        parked: &VecDeque<(Incoming, Parked<'_>)>,
        pending: &VecDeque<Incoming>,
        qos: Option<&qos::QosState<'_>>,
    ) -> Self {
        // Project only copy-out-relevant resource fields so observational gauges
        // (such as cached_pages_pinned, request_kv_pages, reserved_kv_pages, or
        // future telemetry fields) never spuriously re-trigger deferred_copyouts.
        let stats = scheduler.stats();
        Self {
            completed: scheduler.completed(),
            active_requests: stats.active_requests,
            free_slots: stats.free_slots,
            retiring_slots: stats.retiring_slots,
            free_pages: stats.free_pages,
            free_device_pages: stats.free_device_pages,
            free_host_pages: stats.free_host_pages,
            free_snapshots: stats.free_snapshots,
            snapshot_backing_pages: stats.snapshot_backing_pages,
            cached_checkpoints: stats.cached_checkpoints,
            cached_pages: stats.cached_pages,
            inbound_waiting: stats.inbound_waiting,
            checkpoint_anchor_guards: stats.checkpoint_anchor_guards,
            exports,
            next: next_admission(scheduler, max_active, active, parked, pending, qos)
                .map(|next| (next.prompt_tokens, next.max_new_tokens, next.growable)),
        }
    }
}

const COPY_GATE_DEFER_ACTIVE_PCT_ENV: &str = "FLARE_COPY_GATE_DEFER_ACTIVE_PCT";
const DEFAULT_COPY_GATE_DEFER_ACTIVE_PCT: u8 = 25;
/// Bound for draining idle outbound host-cache transfers before a cache reset.
const DEFAULT_CACHE_RESET_DRAIN_TIMEOUT: std::time::Duration =
    std::time::Duration::from_secs(30);
/// Brief bounded deferral for a VRAM-fitting admission while outbound
/// host-cache transfers still pin device checkpoints. After this budget the
/// request is admitted normally (possibly using host VMM pages).
const DEFAULT_OUTBOUND_PIN_ADMISSION_WAIT: std::time::Duration =
    std::time::Duration::from_millis(250);

fn parse_copy_gate_defer_active_pct(raw: Option<&std::ffi::OsStr>) -> Result<u8> {
    let Some(raw) = raw else {
        return Ok(DEFAULT_COPY_GATE_DEFER_ACTIVE_PCT);
    };
    let text = raw.to_str().ok_or_else(|| {
        Error::admission(
            AdmissionError::Invalid,
            format!("{COPY_GATE_DEFER_ACTIVE_PCT_ENV} must be a valid UTF-8 integer in 0..=100"),
        )
    })?;
    let trimmed = text.trim();
    let pct = (!trimmed.is_empty() && trimmed.bytes().all(|b| b.is_ascii_digit()))
        .then(|| trimmed.parse::<u8>().ok())
        .flatten()
        .filter(|&v| v <= 100)
        .ok_or_else(|| {
            Error::admission(
                AdmissionError::Invalid,
                format!(
                    "invalid {COPY_GATE_DEFER_ACTIVE_PCT_ENV}={trimmed:?}: expected integer in 0..=100"
                ),
            )
        })?;
    Ok(pct)
}

fn copy_gate_defer_active_pct_from_env() -> Result<u8> {
    parse_copy_gate_defer_active_pct(std::env::var_os(COPY_GATE_DEFER_ACTIVE_PCT_ENV).as_deref())
}

fn copy_gate_vram_has_headroom(
    scheduler: &RequestScheduler,
    config_pages: u32,
    defer_active_pct: u8,
) -> bool {
    if defer_active_pct == 0 {
        return false;
    }
    let device_pages = scheduler.device_page_capacity() as usize;
    let (free_pages, total_pages) = if device_pages > 0 {
        (scheduler.free_device_page_count(), device_pages)
    } else {
        (scheduler.free_page_count(), config_pages as usize)
    };
    total_pages > 0
        && (free_pages as u128) * 100 > (total_pages as u128) * (defer_active_pct as u128)
}

#[allow(clippy::too_many_arguments)]
fn should_defer_active_copyouts(
    has_offload_store: bool,
    defer_active_pct: u8,
    stop: &AtomicBool,
    draining_for_sleep: bool,
    offload_background_urgent: bool,
    scheduler: &RequestScheduler,
    config_pages: u32,
    exports_empty: bool,
    active_requests: usize,
    retiring_slots: usize,
    active: &[Option<Active<'_>>],
    pending_empty: bool,
    parked_empty: bool,
    omni: Option<&OmniDiffusion>,
) -> bool {
    let has_active_work = active_requests > 0
        || retiring_slots > 0
        || active.iter().any(Option::is_some)
        || !pending_empty
        || !parked_empty
        || omni.is_some_and(|omni| {
            !omni.waiting.is_empty() || omni.active.iter().any(Option::is_some)
        })
        || scheduler.diffusion_active_count() > 0
        || scheduler.diffusion_retiring_count() > 0;
    has_offload_store
        && defer_active_pct > 0
        && !stop.load(Ordering::Acquire)
        && !draining_for_sleep
        && !offload_background_urgent
        && !scheduler.has_pinned_eviction_pressure()
        && exports_empty
        && has_active_work
        && copy_gate_vram_has_headroom(scheduler, config_pages, defer_active_pct)
}

fn sort_publications_topologically<T>(
    items: &mut Vec<T>,
    publication: impl Fn(&T) -> &flare_selene::PublishedCheckpoint,
) -> HashMap<flare_selene::PrefixKey, usize> {
    let mut key_to_idx: HashMap<flare_selene::PrefixKey, usize> =
        HashMap::with_capacity(items.len());
    if items.len() <= 1 {
        return key_to_idx;
    }
    for (i, item) in items.iter().enumerate() {
        key_to_idx.entry(publication(item).key).or_insert(i);
    }
    fn visit_ancestors<T>(
        idx: usize,
        list: &[T],
        publication: &impl Fn(&T) -> &flare_selene::PublishedCheckpoint,
        key_to_idx: &HashMap<flare_selene::PrefixKey, usize>,
        visited: &mut [bool],
        order: &mut Vec<usize>,
    ) {
        if visited[idx] {
            return;
        }
        visited[idx] = true;
        // `ancestors` is nearest-first (strictly decreasing consumed_tokens);
        // reverse order visits rootmost pending ancestors first.
        for anc_key in publication(&list[idx]).ancestors.iter().rev() {
            if let Some(&anc_idx) = key_to_idx.get(anc_key)
                && anc_idx != idx
            {
                visit_ancestors(anc_idx, list, publication, key_to_idx, visited, order);
            }
        }
        order.push(idx);
    }
    let mut visited = vec![false; items.len()];
    let mut order = Vec::with_capacity(items.len());
    for i in 0..items.len() {
        visit_ancestors(i, items, &publication, &key_to_idx, &mut visited, &mut order);
    }
    if order.iter().enumerate().any(|(pos, &idx)| pos != idx) {
        let mut slots: Vec<Option<T>> = items.drain(..).map(Some).collect();
        *items = order
            .into_iter()
            .map(|idx| slots[idx].take().unwrap())
            .collect();
        key_to_idx.clear();
        for (i, item) in items.iter().enumerate() {
            key_to_idx.entry(publication(item).key).or_insert(i);
        }
    }
    key_to_idx
}

struct Worker<'a> {
    config: &'a ModelConfig,
    frontend: &'a crate::frontend::Frontend,
    stop: &'a AtomicBool,
    metrics: &'a super::metrics::Metrics,
    receiver: mpsc::Receiver<WorkerMessage>,
    admin_rx: mpsc::Receiver<AdminCommand>,
    sleep_controller: Arc<Mutex<Option<Arc<dyn crate::execution::SleepController>>>>,
    sleep_state: Arc<Mutex<crate::execution::SleepStatus>>,
    worker_health: Option<&'a AtomicBool>,
    sleep_transitioning: Option<&'a AtomicBool>,
    draining_for_sleep: bool,
    scheduler: RequestScheduler,
    omni: Option<OmniDiffusion>,
    admit_diffusion_next: bool,
    pending: VecDeque<Incoming>,
    /// Preempted requests, readmitted before new ones.
    parked: VecDeque<(Incoming, Parked<'a>)>,
    active: Vec<Option<Active<'a>>>,
    admissions: Vec<Option<crate::model::Admission>>,
    inputs: Option<crate::model::Inputs>,
    audio_outputs: Vec<crate::model::AudioOutputVariant>,
    queue_capacity: usize,
    store: Option<Box<dyn flare_selene::HostStore>>,
    store_pooled: bool,
    store_in_flight: bool,
    deferred_stores: Vec<(crate::cache::CheckpointId, flare_selene::StoreReason)>,
    queue_retry_seq: HashMap<crate::cache::CheckpointId, u64>,
    next_queue_retry_seq: u64,
    store_progress: u64,
    yield_capture_priority: bool,
    host_eviction_epoch: u64,
    deferred_copyouts: Vec<crate::cache::CheckpointId>,
    deferred_active_copyouts: Vec<crate::cache::CheckpointId>,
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
    can_toggle_grammar_in_place: bool,
    copy_gate_defer_active_pct: u8,
    drain_store_timeout: std::time::Duration,
    grammar_delivery: Option<Arc<crate::grammar_delivery::Controller>>,
    async_grammar_covers_standard: bool,
    async_grammar_covers_scored: bool,
    cache_reset_drain_timeout: std::time::Duration,
    outbound_pin_admission_wait: std::time::Duration,
    store_outbound_in_flight: usize,
    offload_background_urgent: bool,
    #[cfg(all(feature = "runtime-core", target_os = "linux"))]
    graph_cost_cache: Option<cost_cache::Cache>,
    #[cfg(all(feature = "runtime-core", target_os = "linux"))]
    last_saved_cost_revision: u64,
    #[cfg(all(feature = "runtime-core", target_os = "linux"))]
    idle_since: Option<std::time::Instant>,
    #[cfg(all(feature = "runtime-core", target_os = "linux"))]
    cost_cache_retry_after: Option<std::time::Instant>,
    #[cfg(all(feature = "runtime-core", target_os = "linux"))]
    cost_cache_backoff: std::time::Duration,
    next_fanout_group: u64,
    kv_migration: Option<InFlightKvMigration>,
    /// Shared pub-sub hub for live `ITAP`/`ITOK` activation tap frames.
    tap_hub: Arc<super::observatory::TapHub>,
    /// Exported live tap buffer geometry (`obs_tap_*`), when present in the manifest.
    tap_geometry: Option<super::observatory::TapBufferGeometry>,
    /// Resolved `(think_start, think_end)` token IDs for live tap metadata.
    think_delimiters: (Option<u32>, Option<u32>),
    /// True while observatory probe/patch buffers are armed on GPU, blocking concurrent
    /// non-probe `ScoredPrefill` requests until reset.
    observatory_probe_armed: bool,
    /// True while a temporary steering override is armed on GPU (`branch_steer` or
    /// steering-suppressed `patchscope`), pausing non-exclusive user execution until restored.
    exclusive_steering_armed: bool,
    /// Host-side CPU Engram overlay handles shared with `/admin/engram_overlay` for passing
    /// per-step packed-token `untrusted_spans` provenance masks.
    engram_overlays: Vec<Arc<crate::engram::EngramOverlayHandle>>,
    /// Exported per-row untrusted-span buffer geometry (`obs_untrusted_*`), when present.
    untrusted_span_geometry: Option<super::overlays::UntrustedSpanGeometry>,
    /// Tracks which active slots currently have non-zero spans uploaded on GPU.
    untrusted_slot_active: Vec<bool>,
    /// Tracks slots whose `obs_untrusted_spans` / `obs_untrusted_span_counts` need GPU sync.
    untrusted_slot_dirty: Vec<bool>,
    /// Fast-path flag: `false` on stock traffic so zero sync/drain checks run.
    any_untrusted_dirty: bool,
    /// Mirror of `obs_untrusted_active[0]` on GPU.
    untrusted_global_active: bool,
    /// True when the manifest declares an `int32` `lora_global_active` buffer (>= 4 bytes),
    /// enabling inline per-step LoRA fast-path gating via `StepSideband::persistent_uploads`.
    has_lora_global_active: bool,
    /// Cached value of `lora_global_active[0]` on GPU; `None` forces the next text-forward step
    /// to emit an inline sync upload.
    lora_global_active_gpu: Option<bool>,
    /// Skip global LoRA kernel dispatch on pure decode/speculative steps once all untrusted spans
    /// have been prefilled (default `true`).
    lora_span_decode_skip: bool,
    /// Highest fence submitted while each slot was active; prevents clearing a slot's
    /// `obs_untrusted_span_counts[slot]` before its final in-flight frame finishes.
    slot_last_submitted_fence: Vec<u64>,
    /// Highest fence observed completed by `complete_with_executor`.
    last_completed_fence: u64,
    /// Set when a proactive demotion attempt found no batch to start (every device checkpoint
    /// pinned, in use, or excluded, or no unaliased free host page and no strictly colder
    /// host leaf to evict). Pins, completed fences, free pages, and published checkpoints
    /// change only through worker-loop progress, admin commands, or sleep transitions, which
    /// clear it; while it stays set, the spin-wait on in-flight frames skips rescanning the
    /// prefix tree.
    proactive_demotion_exhausted: bool,
    /// Non-blocking cache-reset drain in progress, advanced each worker pass.
    pending_cache_reset: Option<PendingCacheReset>,
    qos: Option<qos::QosState<'a>>,
    active_vips: Option<&'a std::sync::atomic::AtomicUsize>,
}

fn async_grammar_coverage(manifest: &ExecutionManifest) -> (bool, bool) {
    if manifest.grammar_delivery.is_none() {
        return (false, false);
    }
    let has_paired_terminal_prefill = |prefill: &crate::execution::GraphDescriptor| {
        manifest.graphs.iter().any(|g| {
            g.kind == GraphKind::TerminalPrefill
                && g.batch_capacity == prefill.batch_capacity
                && g.token_capacity == prefill.token_capacity
                && g.packed_token_capacity == prefill.packed_token_capacity
        })
    };
    let has_async_decode = manifest.graphs.iter().any(|g| {
        matches!(g.kind, GraphKind::Decode | GraphKind::Speculative) && g.grammar_delivery
    });
    let standard = has_async_decode
        && manifest
            .graphs
            .iter()
            .filter(|g| {
                matches!(
                    g.kind,
                    GraphKind::TerminalPrefill
                        | GraphKind::Resume
                        | GraphKind::Decode
                        | GraphKind::Speculative
                ) || (g.kind == GraphKind::Prefill && !has_paired_terminal_prefill(g))
            })
            .all(|g| g.grammar_delivery);
    let scored = standard
        && manifest
            .graphs
            .iter()
            .filter(|g| g.kind == GraphKind::ScoredPrefill)
            .all(|g| g.grammar_delivery);
    (standard, scored)
}

fn reclaim_async_grammar(
    controller: Option<&Arc<crate::grammar_delivery::Controller>>,
    slot: usize,
    generation: u64,
) -> Result<crate::grammar::RequestGrammar> {
    let controller = controller.ok_or_else(|| {
        Error::execution(
            ExecutionError::State,
            "async grammar controller missing during slot reclamation",
        )
    })?;
    let Some((evaluator, err)) = controller.take_slot(slot, generation)? else {
        return Err(Error::execution(
            ExecutionError::State,
            "async grammar evaluator missing during slot reclamation",
        ));
    };
    if let Some(error) = err {
        return Err(error);
    }
    let mut grammar = evaluator
        .into_any()
        .downcast::<crate::grammar::RequestGrammar>()
        .map_err(|_| {
            Error::execution(
                ExecutionError::State,
                "async grammar evaluator had unexpected type during reclamation",
            )
        })?;
    grammar.sync_mask()?;
    Ok(*grammar)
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
    #[allow(clippy::too_many_arguments)]
    fn new(
        config: &'a ModelConfig,
        frontend: &'a crate::frontend::Frontend,
        stop: &'a AtomicBool,
        metrics: &'a super::metrics::Metrics,
        scheduler: RequestScheduler,
        receiver: mpsc::Receiver<WorkerMessage>,
        admin_rx: mpsc::Receiver<AdminCommand>,
        sleep_controller: Arc<Mutex<Option<Arc<dyn crate::execution::SleepController>>>>,
        sleep_state: Arc<Mutex<crate::execution::SleepStatus>>,
        queue_capacity: usize,
    ) -> Self {
        Self {
            config,
            frontend,
            stop,
            metrics,
            scheduler,
            omni: None,
            admit_diffusion_next: false,
            receiver,
            admin_rx,
            sleep_controller,
            sleep_state,
            worker_health: None,
            sleep_transitioning: None,
            draining_for_sleep: false,
            queue_capacity,
            store: None,
            store_pooled: false,
            store_in_flight: false,
            deferred_stores: Vec::new(),
            queue_retry_seq: HashMap::new(),
            next_queue_retry_seq: 0,
            store_progress: 0,
            yield_capture_priority: false,
            host_eviction_epoch: 0,
            deferred_copyouts: Vec::new(),
            deferred_active_copyouts: Vec::new(),
            copyout_resources: None,
            exports: HashMap::new(),
            pending: VecDeque::with_capacity(queue_capacity),
            parked: VecDeque::new(),
            active: (0..config.limits.max_active).map(|_| None).collect(),
            admissions: (0..config.limits.max_active).map(|_| None).collect(),
            inputs: None,
            audio_outputs: Vec::new(),
            prefill_rate: flare_selene::INITIAL_PREFILL_RATE,
            row_restore_latency: RowRestoreLatency::default(),
            image_preparation: None,
            preparing_image: None,
            image_preparation_cursor: 0,
            can_toggle_grammar_in_place: config.speculative_widths.is_empty()
                || sampling_graphs_bind_grammar_enabled(config),
            copy_gate_defer_active_pct: DEFAULT_COPY_GATE_DEFER_ACTIVE_PCT,
            drain_store_timeout: std::time::Duration::ZERO,
            grammar_delivery: None,
            async_grammar_covers_standard: false,
            async_grammar_covers_scored: false,
            cache_reset_drain_timeout: DEFAULT_CACHE_RESET_DRAIN_TIMEOUT,
            outbound_pin_admission_wait: DEFAULT_OUTBOUND_PIN_ADMISSION_WAIT,
            store_outbound_in_flight: 0,
            offload_background_urgent: false,
            #[cfg(all(feature = "runtime-core", target_os = "linux"))]
            graph_cost_cache: None,
            #[cfg(all(feature = "runtime-core", target_os = "linux"))]
            last_saved_cost_revision: 0,
            #[cfg(all(feature = "runtime-core", target_os = "linux"))]
            idle_since: None,
            #[cfg(all(feature = "runtime-core", target_os = "linux"))]
            cost_cache_retry_after: None,
            #[cfg(all(feature = "runtime-core", target_os = "linux"))]
            cost_cache_backoff: std::time::Duration::from_secs(10),
            next_fanout_group: 0,
            kv_migration: None,
            tap_hub: super::observatory::TapHub::new(),
            tap_geometry: None,
            think_delimiters: super::observatory::resolve_think_token_ids(frontend, config),
            observatory_probe_armed: false,
            exclusive_steering_armed: false,
            engram_overlays: Vec::new(),
            untrusted_span_geometry: None,
            untrusted_slot_active: vec![false; config.limits.request_capacity()],
            untrusted_slot_dirty: vec![false; config.limits.request_capacity()],
            any_untrusted_dirty: false,
            untrusted_global_active: false,
            has_lora_global_active: false,
            lora_global_active_gpu: None,
            lora_span_decode_skip: true,
            slot_last_submitted_fence: vec![0; config.limits.request_capacity()],
            last_completed_fence: 0,
            proactive_demotion_exhausted: false,
            pending_cache_reset: None,
            qos: None,
            active_vips: None,
        }
    }

    fn attach_active_vips(&mut self, active_vips: &'a std::sync::atomic::AtomicUsize) {
        self.active_vips = Some(active_vips);
    }

    fn sync_active_vips(&self) {
        let Some(counter) = self.active_vips else {
            return;
        };
        let count = self
            .active
            .iter()
            .flatten()
            .filter(|entry| {
                entry
                    .incoming
                    .qos
                    .as_ref()
                    .is_some_and(|q| q.grant.vip())
            })
            .count();
        counter.store(count, Ordering::Release);
    }

    fn should_defer_active_copyouts(
        &self,
        active_requests: usize,
        retiring_slots: usize,
    ) -> bool {
        should_defer_active_copyouts(
            self.store.is_some(),
            self.copy_gate_defer_active_pct,
            self.stop,
            self.draining_for_sleep,
            self.offload_background_urgent,
            &self.scheduler,
            self.config.limits.pages,
            self.exports.is_empty(),
            active_requests,
            retiring_slots,
            &self.active,
            self.pending.is_empty(),
            self.parked.is_empty(),
            self.omni.as_ref(),
        )
    }

    fn flush_deferred_active_copyouts_for_shutdown(&mut self) {
        use flare_selene::{StoreEvent, StoreOutcome};
        let Some(store) = self.store.as_mut() else {
            self.deferred_active_copyouts.clear();
            self.deferred_copyouts.clear();
            self.deferred_stores.clear();
            return;
        };
        let mut seen = HashSet::new();
        let mut pending = Vec::new();
        for id in std::mem::take(&mut self.deferred_active_copyouts) {
            if seen.insert(id)
                && let Some(publication) = self.scheduler.publication(id)
            {
                pending.push(publication);
            }
        }
        for id in std::mem::take(&mut self.deferred_copyouts) {
            if seen.insert(id)
                && let Some(publication) = self.scheduler.publication(id)
            {
                pending.push(publication);
            }
        }
        for (id, _) in std::mem::take(&mut self.deferred_stores) {
            if seen.insert(id)
                && let Some(publication) = self.scheduler.publication(id)
            {
                pending.push(publication);
            }
        }
        for publication in self.scheduler.take_publications() {
            if seen.insert(publication.id) {
                pending.push(publication);
            }
        }
        if pending.is_empty() {
            return;
        }
        let _ = sort_publications_topologically(&mut pending, |p| p);
        let started = std::time::Instant::now();
        let mut events = Vec::new();
        let mut hard_failed_keys = HashSet::new();

        while !pending.is_empty() {
            events.clear();
            let mut polled_any = false;
            if let Ok(()) = store.poll(&mut events) {
                for event in events.drain(..) {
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
                            let _ = self.scheduler.unpin_checkpoint(checkpoint);
                            polled_any = true;
                        }
                        StoreEvent::Deferred { checkpoint, .. } => {
                            let _ = self.scheduler.unpin_checkpoint(checkpoint);
                            polled_any = true;
                        }
                        StoreEvent::Fetched { key, result } => {
                            let _ = self.scheduler.finish_inbound(key, result.is_ok());
                            polled_any = true;
                        }
                        StoreEvent::ExportRequested { export, .. } => {
                            store.export_refused(export, flare_selene::ExportRefusal::Busy);
                            polled_any = true;
                        }
                        StoreEvent::ExportEnded { export } => {
                            if let Some(checkpoint) = self.exports.remove(&export) {
                                let _ = self.scheduler.unpin_checkpoint(checkpoint);
                            }
                            polled_any = true;
                        }
                    }
                }
            }

            let mut retry_keys = HashSet::new();
            let mut next_pending = Vec::new();
            let mut made_progress = polled_any;
            for mut publication in std::mem::take(&mut pending) {
                if publication
                    .ancestors
                    .iter()
                    .any(|key| hard_failed_keys.contains(key))
                {
                    hard_failed_keys.insert(publication.key);
                    continue;
                }
                if publication
                    .ancestors
                    .iter()
                    .any(|key| retry_keys.contains(key))
                {
                    retry_keys.insert(publication.key);
                    next_pending.push(publication);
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
                if self.scheduler.pin_checkpoint(publication.id).is_err() {
                    hard_failed_keys.insert(publication.key);
                    continue;
                }
                let outcome = store.store(&publication);
                if !matches!(outcome, Ok(StoreOutcome::Queued)) {
                    let _ = self.scheduler.unpin_checkpoint(publication.id);
                }
                match outcome {
                    Ok(outcome) => {
                        self.metrics.host_store_outcome(outcome);
                        match outcome {
                            StoreOutcome::Queued => {
                                self.store_outbound_in_flight += 1;
                                made_progress = true;
                            }
                            StoreOutcome::Present
                            | StoreOutcome::Oversize
                            | StoreOutcome::Unprofitable => {
                                made_progress = true;
                            }
                            StoreOutcome::Retry(
                                flare_selene::StoreReason::Queue
                                | flare_selene::StoreReason::Slabs
                                | flare_selene::StoreReason::Inflight,
                            ) => {
                                retry_keys.insert(publication.key);
                                next_pending.push(publication);
                            }
                            StoreOutcome::Retry(_) => {
                                hard_failed_keys.insert(publication.key);
                            }
                        }
                    }
                    Err(error) => {
                        eprintln!(
                            "HOST_CACHE_STORE_SUBMIT_ERROR checkpoint={} error={error}",
                            publication.id.value()
                        );
                        hard_failed_keys.insert(publication.key);
                    }
                }
            }
            pending = next_pending;
            let stats = store.stats();
            self.store_outbound_in_flight = stats.outbound_in_flight;
            self.metrics.store(stats);
            if pending.is_empty() {
                break;
            }
            let elapsed = started.elapsed();
            if elapsed >= self.drain_store_timeout {
                break;
            }
            if !made_progress {
                if stats.outbound_in_flight == 0 {
                    break;
                }
                let remaining = self.drain_store_timeout.saturating_sub(elapsed);
                thread::sleep(remaining.min(std::time::Duration::from_millis(1)));
            }
        }

        // Drain completions that finished during the final submission pass so pins
        // are released cleanly before close_store() drains remaining transfers.
        events.clear();
        if let Ok(()) = store.poll(&mut events) {
            for event in events.drain(..) {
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
                        let _ = self.scheduler.unpin_checkpoint(checkpoint);
                    }
                    StoreEvent::Deferred { checkpoint, .. } => {
                        let _ = self.scheduler.unpin_checkpoint(checkpoint);
                    }
                    StoreEvent::Fetched { key, result } => {
                        let _ = self.scheduler.finish_inbound(key, result.is_ok());
                    }
                    StoreEvent::ExportRequested { export, .. } => {
                        store.export_refused(export, flare_selene::ExportRefusal::Busy);
                    }
                    StoreEvent::ExportEnded { export } => {
                        if let Some(checkpoint) = self.exports.remove(&export) {
                            let _ = self.scheduler.unpin_checkpoint(checkpoint);
                        }
                    }
                }
            }
        }
        let stats = store.stats();
        self.store_outbound_in_flight = stats.outbound_in_flight;
        self.metrics.store(stats);
    }

    fn update_metrics(&self) {
        let stats = self.scheduler.stats();
        self.metrics.copy(self.scheduler.copy_stats());
        let pending = self.pending.len() + self.omni.as_ref().map_or(0, |o| o.waiting.len());
        self.metrics.scheduler(stats);
        self.metrics.pending.store(pending as u64, Ordering::Relaxed);
        self.sync_active_vips();
    }

    fn update_offload_gate_urgency<E: RuntimeExecutor>(&mut self, executor: &E) {
        // Without a host store or migration in flight nothing can sustain urgency, but a latched
        // urgent gate still has to be released below.
        if !executor.has_copy_gate()
            || (self.store.is_none()
                && self.kv_migration.is_none()
                && !self.offload_background_urgent)
        {
            return;
        }
        let bg_kv_mig_active = matches!(
            self.kv_migration,
            Some(InFlightKvMigration::Demotion {
                priority: crate::offload::OffloadPriority::Background,
                ..
            })
        );
        let outbound_active =
            self.store_outbound_in_flight > 0 || !self.exports.is_empty() || bg_kv_mig_active;
        let store_backpressure = self.deferred_stores.iter().any(|(_, reason)| {
            matches!(
                reason,
                flare_selene::StoreReason::Queue
                    | flare_selene::StoreReason::Slabs
                    | flare_selene::StoreReason::Inflight
            )
        });
        let trigger = !self.exports.is_empty()
            || store_backpressure
            || !self.deferred_copyouts.is_empty()
            || self.scheduler.has_pinned_eviction_pressure()
            || self.pending.iter().any(|r| {
                r.blocked.is_some_and(AdmissionBlock::is_resource_pressure)
            })
            || self.parked.iter().any(|(r, _)| {
                r.blocked.is_some_and(AdmissionBlock::is_resource_pressure)
            });
        let sustain = self.offload_background_urgent && self.store_outbound_in_flight > 0;
        let urgent =
            outbound_active && self.scheduler.has_pinned_checkpoints() && (trigger || sustain);
        if urgent != self.offload_background_urgent {
            self.offload_background_urgent = urgent;
            executor.set_offload_background_urgent(urgent);
        }
    }

    fn check_async_transfers(&self) -> Result<()> {
        check_async_transfers_health(self.metrics)
    }

    fn attach_health(&mut self, healthy: &'a AtomicBool) {
        self.worker_health = Some(healthy);
    }

    fn attach_sleep_transitioning(&mut self, transitioning: &'a AtomicBool) {
        self.sleep_transitioning = Some(transitioning);
    }

    fn sleeping_level(&self) -> Option<crate::execution::SleepLevel> {
        let status = *self.sleep_state.lock().unwrap_or_else(|e| e.into_inner());
        if !status.is_sleeping {
            return None;
        }
        status
            .level
            .and_then(|level| crate::execution::SleepLevel::from_u8(level).ok())
    }

    fn set_sleep_status(&self, status: crate::execution::SleepStatus) {
        *self.sleep_state.lock().unwrap_or_else(|e| e.into_inner()) = status;
    }

    fn run<E: RuntimeExecutor>(&mut self, executor: &mut E) -> Result<()> {
        // Input construction stays inside the worker's unwind and drain boundary.
        self.inputs = Some(crate::model::Inputs::new(self.config, executor.manifest())?);
        self.audio_outputs = crate::model::CoreCapabilities::from_contract(
            &self.config.contract,
            executor.manifest(),
        )?
        .audio_outputs;
        self.grammar_delivery = executor
            .manifest()
            .grammar_delivery
            .as_ref()
            .map(|binding| Arc::clone(&binding.controller));
        let (covers_standard, covers_scored) = async_grammar_coverage(executor.manifest());
        self.async_grammar_covers_standard = covers_standard;
        self.async_grammar_covers_scored = covers_scored;
        self.untrusted_span_geometry =
            super::overlays::discover_untrusted_span_geometry(&executor.manifest().buffers)?;
        self.has_lora_global_active = executor.manifest().buffers.iter().any(|b| {
            b.name == "lora_global_active"
                && b.dtype == crate::execution::Dtype::Int32
                && b.nbytes >= size_of::<i32>()
        });
        self.lora_global_active_gpu = None;
        while !self.stop.load(Ordering::Acquire) {
            if self.sleeping_level().is_some() {
                self.proactive_demotion_exhausted = false;
                if self.sleep_step(executor)?.is_break() {
                    return Ok(());
                }
                continue;
            }
            self.check_async_transfers()?;
            if self.poll_admin_command(executor)? {
                self.proactive_demotion_exhausted = false;
                continue;
            }
            let std::ops::ControlFlow::Continue(mut progress) = self.drain_and_reap()? else {
                return Ok(());
            };
            while let Some(completion) = executor.poll()? {
                if self.scheduler.is_diffusion_submission(completion.fence) {
                    self.complete_diffusion(completion)?;
                } else {
                    let kind = executor.manifest().graphs[completion.graph_index].kind;
                    self.complete_with_executor(kind, completion, Some(executor))?;
                }
                progress = true;
            }
            progress |= self.poll_kv_migration(executor)?;
            progress |= self.publish()?;
            let defer_store = self.store.is_some() && !self.store_needs_pre_plan();
            if self.store.is_some() && !defer_store {
                progress |= self.service_store()?;
            }
            progress |= self.advance_cache_reset()?;
            progress |= self.admit_waiting(Some(executor))?;
            if self.any_untrusted_dirty {
                progress |= self.flush_idle_untrusted_spans(executor)?;
            }
            if progress {
                self.proactive_demotion_exhausted = false;
            }
            progress |= self.maybe_start_proactive_demotion(executor)?;
            let (step, planned) = self.plan_unified()?;
            progress |= planned;
            // Planning can evict host-resident checkpoints, freeing host destination pages.
            let mut changed_after_demotion_attempt = planned;
            if progress {
                self.update_offload_gate_urgency(executor);
            }
            if let Some(step) = step {
                let submitted = match step {
                    crate::scheduler::UnifiedPlan::Text(text_plan) => {
                        self.submit(executor, &text_plan)?
                    }
                    crate::scheduler::UnifiedPlan::Diffusion(diff_plan) => {
                        self.submit_diffusion(executor, &diff_plan)?
                    }
                };
                progress |= submitted;
                changed_after_demotion_attempt |= submitted;
            }
            if changed_after_demotion_attempt {
                self.proactive_demotion_exhausted = false;
            }
            if defer_store {
                progress |= self.service_store()?;
            }
            if !self.deferred_active_copyouts.is_empty()
                && !self.draining_for_sleep
                && !self.should_defer_active_copyouts(
                    self.scheduler.active_request_count(),
                    executor.outstanding(),
                )
            {
                let flushed = self.service_store()?;
                progress |= flushed;
                if flushed {
                    self.update_offload_gate_urgency(executor);
                }
            }
            if progress {
                self.update_metrics();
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
            if progress {
                #[cfg(all(feature = "runtime-core", target_os = "linux"))]
                {
                    self.idle_since = None;
                }
            } else {
                if executor.outstanding() > 0 || self.kv_migration.is_some() {
                    #[cfg(all(feature = "runtime-core", target_os = "linux"))]
                    {
                        self.idle_since = None;
                    }
                    if executor.outstanding() > 0 {
                        // A park already yielded to the kernel or hardware wait; only fall back to
                        // cooperative spin-yield when the executor did not park.
                        if !executor.park() {
                            std::hint::spin_loop();
                            thread::yield_now();
                        }
                    } else {
                        // Only a KV migration is in flight; its worker sleeps on a blocking-sync
                        // event, so back off briefly instead of spinning a core on its poll.
                        thread::sleep(std::time::Duration::from_micros(50));
                    }
                } else {
                    self.scheduler.assert_idle()?;
                    let wait = self.idle_wait();
                    match self.receiver.recv_timeout(wait) {
                        Ok(message) => {
                            #[cfg(all(feature = "runtime-core", target_os = "linux"))]
                            {
                                self.idle_since = None;
                            }
                            self.enqueue_message(message);
                        }
                        Err(mpsc::RecvTimeoutError::Timeout) => {
                            #[cfg(all(feature = "runtime-core", target_os = "linux"))]
                            self.maybe_flush_cost_cache_idle();
                        }
                        Err(mpsc::RecvTimeoutError::Disconnected) => return Ok(()),
                    }
                }
            }
        }
        Ok(())
    }

    fn flush_store_evictions(&mut self) {
        let Some(store) = self.store.as_mut() else {
            let _ = self.scheduler.take_evictions();
            let _ = self.scheduler.take_evictions_lost();
            return;
        };
        for evicted in self.scheduler.take_evictions() {
            store.evicted(evicted.key, evicted.heir.as_ref());
        }
        if self.scheduler.take_evictions_lost() {
            store.evictions_lost();
        }
    }

    fn poll_admin_command<E: RuntimeExecutor>(&mut self, executor: &mut E) -> Result<bool> {
        let command = match self.admin_rx.try_recv() {
            Ok(command) => command,
            Err(mpsc::TryRecvError::Empty) | Err(mpsc::TryRecvError::Disconnected) => {
                return Ok(false);
            }
        };
        self.handle_admin_command(executor, command)?;
        Ok(true)
    }

    /// Advance a pending cache reset without blocking the worker loop. The
    /// caller has already polled the host store this pass; when outbound
    /// transfers (including async compression awaiting Stored) and GPU export
    /// pins have drained or the bounded wait expired, reset the cache and
    /// answer the admin request.
    fn advance_cache_reset(&mut self) -> Result<bool> {
        let Some(pending) = self.pending_cache_reset.as_ref() else {
            return Ok(false);
        };
        let outbound = self
            .store
            .as_ref()
            .map_or(0, |store| store.stats().outbound_in_flight);
        let export_pins = self.exports.len();
        let drained = outbound == 0 && export_pins == 0;
        let timed_out = self.stop.load(Ordering::Acquire)
            || pending.started.elapsed() >= self.cache_reset_drain_timeout;
        if !drained && !timed_out {
            return Ok(false);
        }
        let pending = self.pending_cache_reset.take().unwrap();
        self.draining_for_sleep = false;
        let result = self.scheduler.reset_prefix_cache();
        self.flush_store_evictions();
        self.update_metrics();
        match (drained, result) {
            (true, result) => {
                let _ = pending.reply.send(result);
            }
            (false, Ok(report)) => {
                let stats = self.store.as_ref().map(|s| s.stats()).unwrap_or_default();
                let _ = pending.reply.send(Err(Error::admission(
                    AdmissionError::Conflict,
                    format!(
                        "cache reset could not drain host-cache outbound pins within {:?}: {} outbound transfer(s) and {} GPU export pin(s) in flight, {} checkpoint(s) still resident",
                        self.cache_reset_drain_timeout,
                        stats.outbound_in_flight,
                        export_pins,
                        report.remaining_checkpoints,
                    ),
                )));
            }
            (false, Err(error)) => {
                let _ = pending.reply.send(Err(error));
            }
        }
        Ok(true)
    }

    /// True when admitting `incoming` now would spill a VRAM-fitting request to
    /// host VMM pages because outbound host-cache transfers or independently
    /// tracked GPU exports still pin device checkpoints. Defers once for a
    /// bounded wait so completed transfers or ended exports can unpin before
    /// the request is admitted.
    fn defer_admission_for_outbound_pins(&mut self, incoming: &mut Incoming) -> Result<bool> {
        let has_outbound_pins = self.store.is_some()
            && (self.store_outbound_in_flight > 0 || !self.exports.is_empty())
            && self.scheduler.has_pinned_checkpoints()
            && self.scheduler.device_page_capacity() < self.config.limits.pages;
        if !has_outbound_pins {
            incoming.restore_wait.outbound_pin_retry_at = None;
            if matches!(incoming.blocked, Some(AdmissionBlock::OutboundPins)) {
                incoming.blocked = None;
            }
            return Ok(false);
        }
        if self.scheduler.active_request_count() != 0 {
            incoming.restore_wait.outbound_pin_retry_at = None;
            if matches!(incoming.blocked, Some(AdmissionBlock::OutboundPins)) {
                incoming.blocked = None;
            }
            return Ok(false);
        }
        let spec = incoming.spec();
        let Ok(plan) = self
            .scheduler
            .plan_admission_with_core_parameters(&spec, &incoming.prompt.core_parameters)
        else {
            return Ok(false);
        };
        let Some(demand) = self
            .scheduler
            .device_admission_demand_for_plan(&spec, &plan, None)
        else {
            return Ok(false);
        };
        if demand.tail_pages <= self.scheduler.free_device_page_count() {
            incoming.restore_wait.outbound_pin_retry_at = None;
            if matches!(incoming.blocked, Some(AdmissionBlock::OutboundPins)) {
                incoming.blocked = None;
            }
            return Ok(false);
        }
        let now = std::time::Instant::now();
        if let Some(deadline) = incoming.restore_wait.outbound_pin_retry_at {
            if now >= deadline {
                incoming.restore_wait.outbound_pin_retry_at = None;
                if matches!(incoming.blocked, Some(AdmissionBlock::OutboundPins)) {
                    incoming.blocked = None;
                }
                return Ok(false);
            }
        } else {
            incoming.restore_wait.outbound_pin_retry_at =
                Some(now + self.outbound_pin_admission_wait);
        }
        incoming.blocked = Some(AdmissionBlock::OutboundPins);
        Ok(true)
    }

    fn handle_admin_command<E: RuntimeExecutor>(
        &mut self,
        executor: &mut E,
        command: AdminCommand,
    ) -> Result<()> {
        match command {
            AdminCommand::CacheReset(reply) => {
                if self.sleeping_level().is_some() {
                    let _ = reply.send(Ok(crate::execution::CacheResetReport::default()));
                    return Ok(());
                }
                if self.pending_cache_reset.is_some() {
                    let _ = reply.send(Err(Error::admission(
                        AdmissionError::Conflict,
                        "cache reset is already in progress",
                    )));
                    return Ok(());
                }
                if self.store.is_none() {
                    let result = self.scheduler.reset_prefix_cache();
                    self.flush_store_evictions();
                    self.update_metrics();
                    let _ = reply.send(result);
                    return Ok(());
                }
                // Poll host-store completions in bounded drain mode across worker
                // passes (releasing outbound GPU pins and suppressing new
                // submissions) instead of sleeping inside the admin handler and
                // stalling executor polling for concurrent requests.
                self.draining_for_sleep = true;
                self.pending_cache_reset = Some(PendingCacheReset {
                    reply,
                    started: std::time::Instant::now(),
                });
                let _ = self.service_store()?;
                self.advance_cache_reset()?;
                Ok(())
            }
            AdminCommand::EvictPrefixBranch {
                histories,
                retain_up_to_tokens,
                reply,
            } => {
                if self.sleeping_level().is_some() {
                    if let Some(reply) = reply {
                        let _ = reply.send(Ok(crate::execution::CacheEvictionReport::default()));
                    }
                    return Ok(());
                }
                // Reap any recently dropped cancellation flags so cancelled branch
                // requests unpin their checkpoints before branch eviction runs.
                if self.drain_and_reap()?.is_break() {
                    if let Some(reply) = reply {
                        let _ = reply.send(Ok(crate::execution::CacheEvictionReport::default()));
                    }
                    return Ok(());
                }
                let _ = self.poll_kv_migration(executor)?;
                let result = self
                    .scheduler
                    .evict_prefix_branch(&histories, retain_up_to_tokens);
                self.flush_store_evictions();
                self.update_metrics();
                if let Some(reply) = reply {
                    let _ = reply.send(result);
                }
                Ok(())
            }
            AdminCommand::Sleep {
                level,
                timeout,
                reply,
            } => {
                if self.pending_cache_reset.is_some() {
                    let _ = reply.send(Err(Error::admission(
                        AdmissionError::Conflict,
                        "cache reset is in progress",
                    )));
                    return Ok(());
                }
                let result = self.handle_sleep(executor, level, timeout);
                let fatal = result
                    .as_ref()
                    .err()
                    .is_some_and(|error| matches!(error, Error::Execution(_)));
                // Clear worker health BEFORE sending a fatal reply so HTTP handlers never
                // observe stale healthy=true and re-enable admission during unwind.
                if fatal && let Some(health) = self.worker_health {
                    health.store(false, Ordering::Release);
                }
                let _ = reply.send(result.clone());
                if fatal {
                    result.map(|_| ())
                } else {
                    Ok(())
                }
            }
            AdminCommand::PinNamedCheckpoint {
                id,
                key,
                metadata_json,
                reply,
            } => {
                let result = match self.store.as_mut() {
                    Some(store) if store.named_checkpoint_dir().is_some() => store
                        .pin_named_checkpoint(&id, key, metadata_json)
                        .map_err(Error::from),
                    _ => Err(Error::admission(
                        AdmissionError::Unavailable,
                        "durable named checkpoints require --prefix-cache-disk L3 disk store",
                    )),
                };
                let _ = reply.send(result);
                Ok(())
            }
            AdminCommand::UnpinNamedCheckpoint { id, reply } => {
                let result = match self.store.as_mut() {
                    Some(store) if store.named_checkpoint_dir().is_some() => {
                        store.unpin_named_checkpoint(&id).map_err(Error::from)
                    }
                    _ => Err(Error::admission(
                        AdmissionError::Unavailable,
                        "durable named checkpoints require --prefix-cache-disk L3 disk store",
                    )),
                };
                let _ = reply.send(result);
                Ok(())
            }
            AdminCommand::ListNamedCheckpoints(reply) => {
                let result = Ok(self
                    .store
                    .as_ref()
                    .map(|store| store.list_named_checkpoints())
                    .unwrap_or_default());
                let _ = reply.send(result);
                Ok(())
            }
            AdminCommand::GetNamedCheckpoint { id, reply } => {
                let result = Ok(self
                    .store
                    .as_ref()
                    .and_then(|store| store.get_named_checkpoint(&id)));
                let _ = reply.send(result);
                Ok(())
            }
            AdminCommand::NamedCheckpointDir(reply) => {
                let result = Ok(self
                    .store
                    .as_ref()
                    .and_then(|store| store.named_checkpoint_dir()));
                let _ = reply.send(result);
                Ok(())
            }
            AdminCommand::DrainNamedPinOutcomes(reply) => {
                let result = Ok(self
                    .store
                    .as_mut()
                    .map(|store| store.take_named_pin_outcomes())
                    .unwrap_or_default());
                let _ = reply.send(result);
                Ok(())
            }
            AdminCommand::Wake(reply) => {
                if self.pending_cache_reset.is_some() {
                    let _ = reply.send(Err(Error::admission(
                        AdmissionError::Conflict,
                        "cache reset is in progress",
                    )));
                    return Ok(());
                }
                let result = self.handle_wake(executor);
                let fatal = result
                    .as_ref()
                    .err()
                    .is_some_and(|error| matches!(error, Error::Execution(_)));
                if fatal && let Some(health) = self.worker_health {
                    health.store(false, Ordering::Release);
                }
                let _ = reply.send(result.clone());
                if fatal {
                    result.map(|_| ())
                } else {
                    Ok(())
                }
            }
            AdminCommand::UploadRankBuffers { per_rank, reply } => {
                let result = self.handle_upload_rank_buffers(executor, per_rank);
                let fatal = result
                    .as_ref()
                    .err()
                    .is_some_and(|error| matches!(error, Error::Execution(_)));
                if fatal && let Some(health) = self.worker_health {
                    health.store(false, Ordering::Release);
                }
                let _ = reply.send(result.clone());
                if fatal {
                    result
                } else {
                    Ok(())
                }
            }
            AdminCommand::ReadRank0Buffer {
                buffer,
                offset,
                nbytes,
                reply,
            } => {
                let result = self.handle_read_rank0_buffer(executor, &buffer, offset, nbytes);
                let fatal = result
                    .as_ref()
                    .err()
                    .is_some_and(|error| matches!(error, Error::Execution(_)));
                if fatal && let Some(health) = self.worker_health {
                    health.store(false, Ordering::Release);
                }
                let _ = reply.send(result.clone());
                if fatal {
                    result.map(|_| ())
                } else {
                    Ok(())
                }
            }
            AdminCommand::ObservatoryProjectLogits { vecs_f32, reply } => {
                let result = self.handle_observatory_project_logits(executor, &vecs_f32);
                let fatal = result
                    .as_ref()
                    .err()
                    .is_some_and(|error| matches!(error, Error::Execution(_)));
                if fatal && let Some(health) = self.worker_health {
                    health.store(false, Ordering::Release);
                }
                let _ = reply.send(result.clone());
                if fatal {
                    result.map(|_| ())
                } else {
                    Ok(())
                }
            }
            AdminCommand::SetTapEnable { enabled, reply } => {
                let result = self.handle_set_tap_enable(executor, enabled);
                let fatal = result
                    .as_ref()
                    .err()
                    .is_some_and(|error| matches!(error, Error::Execution(_)));
                if fatal && let Some(health) = self.worker_health {
                    health.store(false, Ordering::Release);
                }
                let _ = reply.send(result.clone());
                if fatal {
                    result
                } else {
                    Ok(())
                }
            }
            AdminCommand::ArmObservatoryProbe { per_rank, reply } => {
                let result = self.handle_arm_observatory_probe(executor, per_rank);
                let fatal = result
                    .as_ref()
                    .err()
                    .is_some_and(|error| matches!(error, Error::Execution(_)));
                if fatal && let Some(health) = self.worker_health {
                    health.store(false, Ordering::Release);
                }
                let _ = reply.send(result.clone());
                if fatal {
                    result
                } else {
                    Ok(())
                }
            }
            AdminCommand::DisarmObservatoryProbe { per_rank, reply } => {
                let result = self.handle_disarm_observatory_probe(executor, per_rank);
                let fatal = result
                    .as_ref()
                    .err()
                    .is_some_and(|error| matches!(error, Error::Execution(_)));
                if fatal && let Some(health) = self.worker_health {
                    health.store(false, Ordering::Release);
                }
                let _ = reply.send(result.clone());
                if fatal {
                    result
                } else {
                    Ok(())
                }
            }
            AdminCommand::ArmExclusiveSteering { per_rank, reply } => {
                let result = self.handle_arm_exclusive_steering(executor, per_rank);
                let fatal = result
                    .as_ref()
                    .err()
                    .is_some_and(|error| matches!(error, Error::Execution(_)));
                if fatal && let Some(health) = self.worker_health {
                    health.store(false, Ordering::Release);
                }
                let _ = reply.send(result.clone());
                if fatal {
                    result
                } else {
                    Ok(())
                }
            }
            AdminCommand::DisarmExclusiveSteering { per_rank, reply } => {
                let result = self.handle_disarm_exclusive_steering(executor, per_rank);
                let fatal = result
                    .as_ref()
                    .err()
                    .is_some_and(|error| matches!(error, Error::Execution(_)));
                if fatal && let Some(health) = self.worker_health {
                    health.store(false, Ordering::Release);
                }
                let _ = reply.send(result.clone());
                if fatal {
                    result
                } else {
                    Ok(())
                }
            }
            AdminCommand::SetEngramOverlay { state, reply } => {
                let result = self.handle_set_engram_overlay(executor, state);
                let fatal = result
                    .as_ref()
                    .err()
                    .is_some_and(|error| matches!(error, Error::Execution(_)));
                if fatal && let Some(health) = self.worker_health {
                    health.store(false, Ordering::Release);
                }
                let _ = reply.send(result.clone());
                if fatal {
                    result
                } else {
                    Ok(())
                }
            }
        }
    }

    fn handle_set_engram_overlay<E: RuntimeExecutor>(
        &mut self,
        executor: &mut E,
        state: Option<Arc<crate::engram::EngramOverlayState>>,
    ) -> Result<()> {
        if self.sleeping_level().is_some() {
            return Err(Error::admission(
                AdmissionError::Conflict,
                "cannot update Engram overlay while server is sleeping",
            ));
        }
        self.drain_in_flight_frames(executor)?;
        executor.set_engram_overlay(state.as_deref())?;
        for handle in &self.engram_overlays {
            handle.set(state.clone());
        }
        Ok(())
    }

    /// Drain only currently in-flight GPU frames and KV page migrations while leaving active
    /// requests intact so persistent buffer uploads or readbacks run cleanly between frames.
    fn drain_in_flight_frames<E: RuntimeExecutor>(&mut self, executor: &mut E) -> Result<()> {
        while executor.outstanding() > 0 || self.kv_migration.is_some() {
            if self.stop.load(Ordering::Acquire) {
                return Err(Error::admission(
                    AdmissionError::Unavailable,
                    "native model runtime is stopping",
                ));
            }
            let mut progress = false;
            while let Some(completion) = executor.poll()? {
                if self.scheduler.is_diffusion_submission(completion.fence) {
                    self.complete_diffusion(completion)?;
                } else {
                    let kind = executor.manifest().graphs[completion.graph_index].kind;
                    self.complete_with_executor(kind, completion, Some(executor))?;
                }
                progress = true;
            }
            progress |= self.poll_kv_migration(executor)?;
            if progress {
                self.publish()?;
                self.update_metrics();
            } else if executor.outstanding() > 0 {
                if !executor.park() {
                    std::hint::spin_loop();
                    thread::yield_now();
                }
            } else {
                thread::sleep(std::time::Duration::from_micros(50));
            }
        }
        Ok(())
    }

    fn handle_upload_rank_buffers<E: RuntimeExecutor>(
        &mut self,
        executor: &mut E,
        per_rank: Vec<Vec<crate::execution::OwnedUpload>>,
    ) -> Result<()> {
        if self.sleeping_level().is_some() {
            return Err(Error::admission(
                AdmissionError::Conflict,
                "cannot upload rank buffers while server is sleeping",
            ));
        }
        self.drain_in_flight_frames(executor)?;
        if per_rank
            .iter()
            .flatten()
            .any(|upload| upload.buffer == "lora_global_active")
        {
            self.lora_global_active_gpu = None;
        }
        executor.upload_rank_buffers(per_rank)
    }

    fn handle_read_rank0_buffer<E: RuntimeExecutor>(
        &mut self,
        executor: &mut E,
        buffer: &str,
        offset: usize,
        nbytes: usize,
    ) -> Result<Vec<u8>> {
        if self.sleeping_level().is_some() {
            return Err(Error::admission(
                AdmissionError::Conflict,
                "cannot read rank-0 buffer while server is sleeping",
            ));
        }
        self.drain_in_flight_frames(executor)?;
        executor.read_rank0_buffer(buffer, offset, nbytes)
    }

    fn has_active_user_scored_prefill(&self) -> bool {
        self.active.iter().flatten().any(|active| {
            !active.incoming.prompt.observatory_probe
                && active.incoming.prompt_scored < active.incoming.prompt_score_end
        })
    }

    fn has_active_observatory_probe(&self) -> bool {
        self.active
            .iter()
            .flatten()
            .any(|active| active.incoming.prompt.observatory_probe)
    }

    fn handle_set_tap_enable<E: RuntimeExecutor>(
        &mut self,
        executor: &mut E,
        enabled: bool,
    ) -> Result<()> {
        if self.sleeping_level().is_some() {
            return Err(Error::admission(
                AdmissionError::Conflict,
                "cannot toggle live taps while server is sleeping",
            ));
        }
        if !executor
            .manifest()
            .buffers
            .iter()
            .any(|b| b.name == "obs_tap_enable")
        {
            return Err(Error::admission(
                AdmissionError::Feature,
                "live tap buffers (obs_tap_*) are not exported in this model core",
            ));
        }
        self.drain_in_flight_frames(executor)?;
        let world_size = executor.world_size().max(1);
        let value = i32::from(enabled).to_le_bytes().to_vec();
        let per_rank: Vec<Vec<crate::execution::OwnedUpload>> = (0..world_size)
            .map(|_| {
                vec![crate::execution::OwnedUpload {
                    buffer: "obs_tap_enable".to_owned(),
                    offset: 0,
                    bytes: value.clone(),
                }]
            })
            .collect();
        executor.upload_rank_buffers(per_rank)
    }

    fn handle_arm_observatory_probe<E: RuntimeExecutor>(
        &mut self,
        executor: &mut E,
        per_rank: Vec<Vec<crate::execution::OwnedUpload>>,
    ) -> Result<()> {
        if self.sleeping_level().is_some() {
            return Err(Error::admission(
                AdmissionError::Conflict,
                "cannot arm observatory probe while server is sleeping",
            ));
        }
        let was_armed = self.observatory_probe_armed;
        self.observatory_probe_armed = true;
        let result = (|| -> Result<()> {
            while self.has_active_user_scored_prefill() || self.has_active_observatory_probe() {
                if self.stop.load(Ordering::Acquire) {
                    return Err(Error::admission(
                        AdmissionError::Unavailable,
                        "native model runtime is stopping",
                    ));
                }
                let std::ops::ControlFlow::Continue(mut progress) = self.drain_and_reap()? else {
                    return Err(Error::admission(
                        AdmissionError::Unavailable,
                        "native model runtime is stopping",
                    ));
                };
                while let Some(completion) = executor.poll()? {
                    if self.scheduler.is_diffusion_submission(completion.fence) {
                        self.complete_diffusion(completion)?;
                    } else {
                        let kind = executor.manifest().graphs[completion.graph_index].kind;
                        self.complete_with_executor(kind, completion, Some(executor))?;
                    }
                    progress = true;
                }
                progress |= self.poll_kv_migration(executor)?;
                progress |= self.publish()?;
                progress |= self.service_store()?;
                progress |= self.admit_waiting(Some(executor))?;
                let (step, planned) = self.plan_unified()?;
                progress |= planned;
                if let Some(step) = step {
                    let submitted = match step {
                        crate::scheduler::UnifiedPlan::Text(text_plan) => {
                            self.submit(executor, &text_plan)?
                        }
                        crate::scheduler::UnifiedPlan::Diffusion(diff_plan) => {
                            self.submit_diffusion(executor, &diff_plan)?
                        }
                    };
                    progress |= submitted;
                }
                if progress {
                    self.update_metrics();
                } else if executor.outstanding() > 0 {
                    if !executor.park() {
                        std::hint::spin_loop();
                        thread::yield_now();
                    }
                } else {
                    thread::sleep(std::time::Duration::from_millis(1));
                }
            }
            self.drain_in_flight_frames(executor)?;
            executor.upload_rank_buffers(per_rank)
        })();
        if result.is_err() && !was_armed {
            self.observatory_probe_armed = false;
        }
        result
    }

    fn handle_disarm_observatory_probe<E: RuntimeExecutor>(
        &mut self,
        executor: &mut E,
        per_rank: Vec<Vec<crate::execution::OwnedUpload>>,
    ) -> Result<()> {
        if self.sleeping_level().is_some() {
            self.observatory_probe_armed = false;
            return Err(Error::admission(
                AdmissionError::Conflict,
                "cannot disarm observatory probe while server is sleeping",
            ));
        }
        let drain_res = self.drain_in_flight_frames(executor);
        let reap_res = if drain_res.is_ok() {
            self.drain_and_reap().map(|_| ())
        } else {
            Ok(())
        };
        let upload_res = if drain_res.is_ok() && reap_res.is_ok() {
            executor.upload_rank_buffers(per_rank)
        } else {
            Ok(())
        };
        self.observatory_probe_armed = false;
        drain_res?;
        reap_res?;
        upload_res
    }

    fn handle_arm_exclusive_steering<E: RuntimeExecutor>(
        &mut self,
        executor: &mut E,
        per_rank: Vec<Vec<crate::execution::OwnedUpload>>,
    ) -> Result<()> {
        if self.sleeping_level().is_some() {
            return Err(Error::admission(
                AdmissionError::Conflict,
                "cannot arm exclusive steering while server is sleeping",
            ));
        }
        let was_armed = self.exclusive_steering_armed;
        // Block new non-exclusive admissions immediately, while letting existing active slots
        // make progress if every slot is currently full so the incoming exclusive request can
        // never deadlock waiting for a slot.
        self.exclusive_steering_armed = true;
        let result = (|| -> Result<()> {
            while !self.scheduler.has_available_slot() {
                if self.stop.load(Ordering::Acquire) {
                    return Err(Error::admission(
                        AdmissionError::Unavailable,
                        "native model runtime is stopping",
                    ));
                }
                let std::ops::ControlFlow::Continue(mut progress) = self.drain_and_reap()? else {
                    return Err(Error::admission(
                        AdmissionError::Unavailable,
                        "native model runtime is stopping",
                    ));
                };
                while let Some(completion) = executor.poll()? {
                    if self.scheduler.is_diffusion_submission(completion.fence) {
                        self.complete_diffusion(completion)?;
                    } else {
                        let kind = executor.manifest().graphs[completion.graph_index].kind;
                        self.complete_with_executor(kind, completion, Some(executor))?;
                    }
                    progress = true;
                }
                progress |= self.poll_kv_migration(executor)?;
                progress |= self.publish()?;
                progress |= self.service_store()?;
                let (step, planned) = self.plan_unified()?;
                progress |= planned;
                if let Some(step) = step {
                    let submitted = match step {
                        crate::scheduler::UnifiedPlan::Text(text_plan) => {
                            self.submit(executor, &text_plan)?
                        }
                        crate::scheduler::UnifiedPlan::Diffusion(diff_plan) => {
                            self.submit_diffusion(executor, &diff_plan)?
                        }
                    };
                    progress |= submitted;
                }
                if progress {
                    self.update_metrics();
                } else if executor.outstanding() > 0 {
                    if !executor.park() {
                        std::hint::spin_loop();
                        thread::yield_now();
                    }
                } else {
                    thread::sleep(std::time::Duration::from_millis(1));
                }
            }
            self.scheduler.set_exclusive_steering_mode(true);
            self.drain_in_flight_frames(executor)?;
            executor.upload_rank_buffers(per_rank)
        })();
        if result.is_err() && !was_armed {
            self.exclusive_steering_armed = false;
            self.scheduler.set_exclusive_steering_mode(false);
        }
        result
    }

    fn handle_disarm_exclusive_steering<E: RuntimeExecutor>(
        &mut self,
        executor: &mut E,
        per_rank: Vec<Vec<crate::execution::OwnedUpload>>,
    ) -> Result<()> {
        if self.sleeping_level().is_some() {
            self.exclusive_steering_armed = false;
            self.scheduler.set_exclusive_steering_mode(false);
            return Err(Error::admission(
                AdmissionError::Conflict,
                "cannot disarm exclusive steering while server is sleeping",
            ));
        }
        let drain_res = self.drain_in_flight_frames(executor);
        let reap_res = if drain_res.is_ok() {
            self.drain_and_reap().map(|_| ())
        } else {
            Ok(())
        };
        let upload_res = if drain_res.is_ok() && reap_res.is_ok() {
            executor.upload_rank_buffers(per_rank)
        } else {
            Ok(())
        };
        self.exclusive_steering_armed = false;
        self.scheduler.set_exclusive_steering_mode(false);
        drain_res?;
        reap_res?;
        upload_res
    }

    fn handle_observatory_project_logits<E: RuntimeExecutor>(
        &mut self,
        executor: &mut E,
        vecs_f32: &[f32],
    ) -> Result<Vec<f32>> {
        if self.sleeping_level().is_some() {
            return Err(Error::admission(
                AdmissionError::Conflict,
                "cannot project observatory logits while server is sleeping",
            ));
        }
        let manifest = executor.manifest();
        let enable_buf = manifest
            .buffers
            .iter()
            .find(|b| b.name == "obs_proj_enable")
            .ok_or_else(|| {
                Error::admission(
                    AdmissionError::Feature,
                    "observatory projection buffers (obs_proj_*) are not exported in this model core",
                )
            })?;
        let in_buf = manifest
            .buffers
            .iter()
            .find(|b| b.name == "obs_proj_in")
            .ok_or_else(|| {
                Error::admission(
                    AdmissionError::Feature,
                    "observatory projection buffer obs_proj_in is missing",
                )
            })?;
        let logits_buf = manifest
            .buffers
            .iter()
            .find(|b| b.name == "obs_proj_logits")
            .ok_or_else(|| {
                Error::admission(
                    AdmissionError::Feature,
                    "observatory projection buffer obs_proj_logits is missing",
                )
            })?;
        if enable_buf.dtype != crate::execution::Dtype::Int32
            || in_buf.dtype != crate::execution::Dtype::Float32
            || logits_buf.dtype != crate::execution::Dtype::Float32
            || in_buf.shape.len() != 2
            || logits_buf.shape.len() != 2
        {
            return Err(Error::execution(
                ExecutionError::Manifest,
                "observatory projection buffers have invalid dtype or rank",
            ));
        }
        let buf_cap = in_buf.shape[0];
        let hidden_dim = in_buf.shape[1];
        let vocab_size = logits_buf.shape[1];
        if buf_cap == 0 || hidden_dim == 0 || vocab_size == 0 || logits_buf.shape[0] != buf_cap {
            return Err(Error::execution(
                ExecutionError::Manifest,
                "observatory projection buffer shapes are incompatible",
            ));
        }
        let (resume_idx, resume_batch_cap) = manifest
            .graphs
            .iter()
            .enumerate()
            .filter(|(_, g)| g.kind == GraphKind::Resume)
            .max_by_key(|(_, g)| g.batch_capacity)
            .map(|(i, g)| (i, g.batch_capacity))
            .ok_or_else(|| {
                Error::admission(
                    AdmissionError::Feature,
                    "observatory projection requires at least one exported Resume graph",
                )
            })?;
        let chunk_cap = resume_batch_cap.min(buf_cap);
        if chunk_cap == 0 {
            return Err(Error::admission(
                AdmissionError::Feature,
                "observatory projection Resume batch capacity is zero",
            ));
        }
        if vecs_f32.is_empty() {
            return Ok(Vec::new());
        }
        if vecs_f32.len() % hidden_dim != 0 {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "projection vector length {} is not a multiple of hidden_dim {hidden_dim}",
                    vecs_f32.len()
                ),
            ));
        }
        if vecs_f32.iter().any(|v| !v.is_finite()) {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "projection input vectors must contain finite float32 values",
            ));
        }
        let total_vecs = vecs_f32.len() / hidden_dim;
        // Build valid zero-live-row uploads for every non-reserved binding on the Resume graph.
        let req_cap = manifest.request_capacity();
        let has_lp_token_ids = manifest.logprob_token_id_capacity() != 0;
        let mut resume_owned_uploads = Vec::new();
        for binding in &manifest.graphs[resume_idx].input_bindings {
            if matches!(
                binding.buffer_name.as_str(),
                "frame_index" | "submission_sequence"
            ) || binding.nbytes == 0
            {
                continue;
            }
            let desc = manifest.buffer(&binding.buffer_name)?;
            let bytes = if (binding.buffer_name == "logprob_requested"
                || binding.buffer_name == "logprob_token_id_counts")
                && has_lp_token_ids
            {
                let required = req_cap.checked_mul(4).ok_or_else(|| {
                    Error::execution(ExecutionError::Manifest, "request capacity byte overflow")
                })?;
                if required > binding.nbytes {
                    return Err(Error::execution(
                        ExecutionError::Manifest,
                        format!(
                            "Resume binding {} is shorter than request_capacity * 4",
                            binding.buffer_name
                        ),
                    ));
                }
                vec![0u8; required]
            } else if binding.buffer_name == "row_slot_ids"
                && desc.dtype == crate::execution::Dtype::Int32
            {
                let count = binding.nbytes / 4;
                let mut buf = Vec::with_capacity(binding.nbytes);
                for _ in 0..count {
                    buf.extend_from_slice(&(-1i32).to_ne_bytes());
                }
                buf
            } else if matches!(
                binding.buffer_name.as_str(),
                "request_lora_slot" | "lora_slot" | "lora_slots"
            ) && desc.dtype == crate::execution::Dtype::Float32
            {
                let count = binding.nbytes / 4;
                let mut buf = Vec::with_capacity(binding.nbytes);
                for _ in 0..count {
                    buf.extend_from_slice(&(-1.0f32).to_ne_bytes());
                }
                buf
            } else if matches!(
                binding.buffer_name.as_str(),
                "request_lora_slot" | "lora_slot" | "lora_slots"
            ) && desc.dtype == crate::execution::Dtype::Int32
            {
                let count = binding.nbytes / 4;
                let mut buf = Vec::with_capacity(binding.nbytes);
                for _ in 0..count {
                    buf.extend_from_slice(&(-1i32).to_ne_bytes());
                }
                buf
            } else {
                vec![0u8; binding.nbytes]
            };
            resume_owned_uploads.push(crate::execution::OwnedUpload {
                buffer: binding.buffer_name.clone(),
                offset: 0,
                bytes,
            });
        }

        self.drain_in_flight_frames(executor)?;
        let world_size = executor.world_size().max(1);
        let run_result: Result<Vec<f32>> = (|| {
            let mut out_logits = Vec::with_capacity(total_vecs * vocab_size);
            let mut offset_vecs = 0usize;
            while offset_vecs < total_vecs {
                let chunk_k = (total_vecs - offset_vecs).min(chunk_cap);
                let mut in_bytes = Vec::with_capacity(chunk_k * hidden_dim * 4);
                for &v in &vecs_f32[offset_vecs * hidden_dim..(offset_vecs + chunk_k) * hidden_dim]
                {
                    in_bytes.extend_from_slice(&v.to_le_bytes());
                }
                let per_rank: Vec<Vec<crate::execution::OwnedUpload>> = (0..world_size)
                    .map(|_| {
                        vec![
                            crate::execution::OwnedUpload {
                                buffer: "obs_proj_in".to_owned(),
                                offset: 0,
                                bytes: in_bytes.clone(),
                            },
                            crate::execution::OwnedUpload {
                                buffer: "obs_proj_enable".to_owned(),
                                offset: 0,
                                bytes: 1i32.to_le_bytes().to_vec(),
                            },
                        ]
                    })
                    .collect();
                executor.upload_rank_buffers(per_rank)?;
                let uploads: Vec<crate::execution::Upload<'_>> = resume_owned_uploads
                    .iter()
                    .map(|u| crate::execution::Upload {
                        buffer: u.buffer.as_str(),
                        offset: u.offset,
                        bytes: u.bytes.as_slice(),
                    })
                    .collect();
                let expected_fence = executor.next_fence()?;
                let staged_grammar_hint = if let Some(controller) = &self.grammar_delivery
                    && executor.manifest().graphs[resume_idx].grammar_delivery
                {
                    controller.stage_step_hint(expected_fence.0, 0);
                    true
                } else {
                    false
                };
                let submitted = executor.submit_step(resume_idx, &uploads, true, true);
                if staged_grammar_hint
                    && !matches!(submitted, Ok(Some(returned)) if returned == expected_fence)
                    && let Some(controller) = &self.grammar_delivery
                {
                    controller.clear_step_hint(expected_fence.0);
                }
                let fence = submitted?.ok_or_else(|| {
                    Error::execution(
                        ExecutionError::Worker,
                        "executor refused drained observatory projection Resume submission",
                    )
                })?;
                loop {
                    if let Some(completion) = executor.poll()? {
                        if completion.fence == fence {
                            break;
                        }
                        return Err(Error::execution(
                            ExecutionError::Completion,
                            format!(
                                "unexpected completion fence {} while awaiting observatory projection fence {}",
                                completion.fence.0, fence.0
                            ),
                        ));
                    }
                    if !executor.park() {
                        std::hint::spin_loop();
                        thread::yield_now();
                    }
                }
                let logit_nbytes = chunk_k * vocab_size * 4;
                let raw_logits =
                    executor.read_rank0_buffer("obs_proj_logits", 0, logit_nbytes)?;
                if raw_logits.len() != logit_nbytes {
                    return Err(Error::execution(
                        ExecutionError::Completion,
                        format!(
                            "obs_proj_logits readback returned {} bytes, expected {logit_nbytes}",
                            raw_logits.len()
                        ),
                    ));
                }
                for chunk in raw_logits.chunks_exact(4) {
                    out_logits.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
                offset_vecs += chunk_k;
            }
            Ok(out_logits)
        })();
        // Unconditionally clear obs_proj_enable = [0] on all ranks even if any chunk failed.
        let reset_per_rank: Vec<Vec<crate::execution::OwnedUpload>> = (0..world_size)
            .map(|_| {
                vec![crate::execution::OwnedUpload {
                    buffer: "obs_proj_enable".to_owned(),
                    offset: 0,
                    bytes: 0i32.to_le_bytes().to_vec(),
                }]
            })
            .collect();
        let reset_result = executor.upload_rank_buffers(reset_per_rank);
        match (run_result, reset_result) {
            (Ok(logits), Ok(())) => Ok(logits),
            (Err(err), _) => Err(err),
            (Ok(_), Err(reset_err)) => Err(reset_err),
        }
    }

    fn has_undrained_image_preparation(&self) -> bool {
        self.image_preparation
            .as_ref()
            .is_some_and(ImagePreparation::has_undrained_work)
    }

    fn handle_sleep<E: RuntimeExecutor>(
        &mut self,
        executor: &mut E,
        level: crate::execution::SleepLevel,
        timeout: std::time::Duration,
    ) -> Result<SleepReport> {
        let result = self.handle_sleep_inner(executor, level, timeout);
        if self.sleeping_level().is_none() {
            self.draining_for_sleep = false;
        }
        result
    }

    fn handle_sleep_inner<E: RuntimeExecutor>(
        &mut self,
        executor: &mut E,
        level: crate::execution::SleepLevel,
        timeout: std::time::Duration,
    ) -> Result<SleepReport> {
        if self.observatory_probe_armed || self.exclusive_steering_armed {
            return Err(Error::admission(
                AdmissionError::Conflict,
                "cannot enter GPU sleep while an observatory probe or exclusive steering pass is armed",
            ));
        }
        let controller = self
            .sleep_controller
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .ok_or_else(|| {
                Error::admission(
                    AdmissionError::Feature,
                    "VMM GPU sleep is not configured for this runtime",
                )
            })?;
        if let Some(current) = self.sleeping_level() {
            if current == level {
                let status = *self.sleep_state.lock().unwrap_or_else(|e| e.into_inner());
                return Ok(SleepReport {
                    level: level.as_u8(),
                    reclaimed_bytes: status.reclaimed_bytes,
                    kept_mapped_bytes: status.kept_mapped_bytes,
                    host_backup_bytes: status.host_backup_bytes,
                    evicted_checkpoints: 0,
                    evicted_pages: 0,
                });
            }
            if current == crate::execution::SleepLevel::Level2
                && level == crate::execution::SleepLevel::Level1
            {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "server is already sleeping at level 2; wake before sleeping at level 1",
                ));
            }
            // Level 1 -> Level 2 downgrade while already sleeping.
            if self.has_undrained_image_preparation() {
                return Err(Error::execution(
                    ExecutionError::Drain,
                    "cannot enter VMM GPU sleep after image preparation left a CUDA stream undrained",
                ));
            }
            if controller.defers_wake_tuning() != executor.coordinates_wake_tuning() {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "VMM sleep controller wake-tuning mode disagrees with executor multi-host coordination",
                ));
            }
            controller.validate(level)?;
            executor.validate_peers_sleep(level)?;
            let _transition = SleepTransitionGuard::new(self.sleep_transitioning);
            // Run local downgrade first: rank 0 prepares all tuning slices before mutating, so a
            // recoverable host OOM leaves rank 0 and every peer untouched at level 1.
            let local = controller.sleep(level)?;
            let peer = match executor.downgrade_peers(timeout) {
                Ok(peer) => peer,
                Err(err) => {
                    // Rank 0 already dropped its level-1 host backups; fail closed rather than
                    // leaving rank 0 at level 2 while peers stay at level 1.
                    return Err(Error::execution(
                        ExecutionError::Worker,
                        format!(
                            "multi-rank level-1 -> level-2 downgrade failed on peers after rank 0 committed: {err}"
                        ),
                    ));
                }
            };
            let reclaimed_bytes = local
                .reclaimed_bytes
                .saturating_add(peer.map_or(0, |p| p.reclaimed_bytes));
            let kept_mapped_bytes = local
                .kept_mapped_bytes
                .saturating_add(peer.map_or(0, |p| p.kept_mapped_bytes));
            let host_backup_bytes = local
                .host_backup_bytes
                .saturating_add(peer.map_or(0, |p| p.host_backup_bytes));
            self.set_sleep_status(crate::execution::SleepStatus {
                is_sleeping: true,
                level: Some(level.as_u8()),
                reclaimed_bytes,
                kept_mapped_bytes,
                host_backup_bytes,
            });
            return Ok(SleepReport {
                level: level.as_u8(),
                reclaimed_bytes,
                kept_mapped_bytes,
                host_backup_bytes,
                evicted_checkpoints: 0,
                evicted_pages: 0,
            });
        }
        if controller.defers_wake_tuning() != executor.coordinates_wake_tuning() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "VMM sleep controller wake-tuning mode disagrees with executor multi-host coordination",
            ));
        }
        controller.validate(level)?;
        let started = std::time::Instant::now();
        // Drain any remaining requests or in-flight GPU frames before touching VMM mappings.
        while !self.pending.is_empty()
            || !self.parked.is_empty()
            || self.active.iter().any(Option::is_some)
            || self.omni.as_ref().is_some_and(|omni| {
                !omni.waiting.is_empty() || omni.active.iter().any(Option::is_some)
            })
            || self.scheduler.diffusion_active_count() > 0
            || self.scheduler.diffusion_retiring_count() > 0
            || self.preparing_image.is_some()
            || executor.outstanding() > 0
            || self.kv_migration.is_some()
        {
            if self.stop.load(Ordering::Acquire) {
                return Err(Error::admission(
                    AdmissionError::Unavailable,
                    "native model runtime is stopping",
                ));
            }
            if started.elapsed() >= timeout {
                return Err(Error::admission(
                    AdmissionError::Conflict,
                    "timed out waiting for active requests to drain before sleep",
                ));
            }
            let std::ops::ControlFlow::Continue(mut progress) = self.drain_and_reap()? else {
                return Err(Error::admission(
                    AdmissionError::Unavailable,
                    "native model runtime is stopping",
                ));
            };
            while let Some(completion) = executor.poll()? {
                if self.scheduler.is_diffusion_submission(completion.fence) {
                    self.complete_diffusion(completion)?;
                } else {
                    let kind = executor.manifest().graphs[completion.graph_index].kind;
                    self.complete_with_executor(kind, completion, Some(executor))?;
                }
                progress = true;
            }
            progress |= self.poll_kv_migration(executor)?;
            progress |= self.publish()?;
            progress |= self.service_store()?;
            // Skip tier migration while draining requests right before unmapping the KV cache.
            progress |= self.admit_waiting::<E>(None)?;
            let (step, planned) = self.plan_unified()?;
            progress |= planned;
            if let Some(step) = step {
                let submitted = match step {
                    crate::scheduler::UnifiedPlan::Text(text_plan) => {
                        self.submit(executor, &text_plan)?
                    }
                    crate::scheduler::UnifiedPlan::Diffusion(diff_plan) => {
                        self.submit_diffusion(executor, &diff_plan)?
                    }
                };
                progress |= submitted;
            }
            if !progress {
                if executor.outstanding() > 0 {
                    if !executor.park() {
                        std::hint::spin_loop();
                    }
                    thread::yield_now();
                } else {
                    thread::sleep(std::time::Duration::from_millis(1));
                }
            }
        }
        if self.has_undrained_image_preparation() {
            return Err(Error::execution(
                ExecutionError::Drain,
                "cannot enter VMM GPU sleep after image preparation left a CUDA stream undrained",
            ));
        }
        // Validate peer ranks once idle BEFORE draining Selene / evicting GPU KV cache or
        // unmapping any memory.
        executor.validate_peers_sleep(level)?;
        // Drain any in-flight Selene host prefix-cache copy-outs, restores, and exports while
        // refusing new export pins so GPU KV cache can be evicted completely without UAF.
        if self.store.is_some() {
            // Flush pending scheduler publications, deferred stores/copyouts, and in-flight
            // outbound transfers before entering sleep drain so recently published durable
            // continuations persist to Selene disk prior to VMM physical unmapping.
            let flush_deadline = started + timeout.mul_f64(0.75);
            loop {
                let progress = self.service_store()?;
                let stats = self.store.as_ref().unwrap().stats();
                let has_pending = self.scheduler.has_pending_publications()
                    || !self.deferred_stores.is_empty()
                    || !self.deferred_copyouts.is_empty()
                    || !self.deferred_active_copyouts.is_empty()
                    || stats.outbound_in_flight > 0;
                if !has_pending {
                    break;
                }
                if self.stop.load(Ordering::Acquire) {
                    return Err(Error::admission(
                        AdmissionError::Unavailable,
                        "native model runtime is stopping",
                    ));
                }
                if std::time::Instant::now() >= flush_deadline {
                    break;
                }
                if !progress
                    && stats.outbound_in_flight == 0
                    && !self.scheduler.has_pending_publications()
                    && !stats.disk_write_backoff
                {
                    break;
                }
                thread::sleep(std::time::Duration::from_millis(1));
            }
            self.draining_for_sleep = true;
            // Discard pending/deferred outbound publications before draining so in-flight
            // completions never trigger new outbound store submissions during sleep drain.
            let _ = self.scheduler.take_publications();
            self.deferred_stores.clear();
            self.queue_retry_seq.clear();
            self.deferred_copyouts.clear();
            self.deferred_active_copyouts.clear();
            self.yield_capture_priority = false;
            loop {
                let _ = self.service_store()?;
                let stats = self.store.as_ref().unwrap().stats();
                if stats.outbound_in_flight == 0
                    && stats.inbound_in_flight == 0
                    && self.exports.is_empty()
                {
                    break;
                }
                if self.stop.load(Ordering::Acquire) {
                    return Err(Error::admission(
                        AdmissionError::Unavailable,
                        "native model runtime is stopping",
                    ));
                }
                if started.elapsed() >= timeout {
                    return Err(Error::admission(
                        AdmissionError::Conflict,
                        "timed out waiting for host prefix-cache transfers to drain before sleep",
                    ));
                }
                thread::sleep(std::time::Duration::from_millis(1));
            }
            self.deferred_stores.clear();
            self.queue_retry_seq.clear();
            self.deferred_copyouts.clear();
            self.deferred_active_copyouts.clear();
            self.yield_capture_priority = false;
        }
        let reset = self.scheduler.reset_prefix_cache()?;
        self.flush_store_evictions();
        self.metrics.scheduler(self.scheduler.stats());
        if reset.remaining_checkpoints != 0 || !self.scheduler.prefix_cache_empty() {
            return Err(Error::admission(
                AdmissionError::Conflict,
                format!(
                    "cannot sleep while {} GPU prefix-cache checkpoints remain pinned",
                    reset.remaining_checkpoints
                ),
            ));
        }
        self.scheduler.assert_idle()?;
        executor.synchronize_idle()?;
        let _transition = SleepTransitionGuard::new(self.sleep_transitioning);
        let peer = executor.sleep_peers(level, timeout)?;
        let local = match controller.sleep(level) {
            Ok(local) => local,
            Err(err) => {
                // If peers slept and rank 0 rejected with a recoverable admission/OOM rollback,
                // wake peers back up so the cluster returns cleanly to awake. On multi-host
                // `Execution.async_transfers` cores, peers already unmapped their reloadable
                // `DEVICE_POOL` slabs while rank 0 stayed awake, so fail closed rather than waking
                // peers without a full-cluster tuning replay.
                if peer.is_some() && matches!(err, Error::Admission(_)) {
                    if executor.manifest().async_transfers.is_some() {
                        return Err(Error::execution(
                            ExecutionError::Worker,
                            format!(
                                "sleep failed on rank 0 after peers slept on an Execution.async_transfers core: {err}"
                            ),
                        ));
                    }
                    if let Err(wake_err) =
                        executor.wake_peers(level, std::time::Duration::from_secs(600))
                    {
                        return Err(Error::execution(
                            ExecutionError::Worker,
                            format!(
                                "sleep rollback failed to wake already-sleeping peers after rank 0 rejected ({err}): {wake_err}"
                            ),
                        ));
                    }
                    // Rank 0 stayed awake while peers slept and woke with zeroed GPU buffers.
                    // Keep `untrusted_slot_active` / `untrusted_global_active` intact so the next
                    // step flushes zeroing uploads to rank 0 and peers alike, force a fresh
                    // `lora_global_active` sync, and restore live tap enable on woken peers.
                    for slot in 0..self.untrusted_slot_active.len() {
                        if self.untrusted_slot_active[slot]
                            && slot < self.untrusted_slot_dirty.len()
                        {
                            self.untrusted_slot_dirty[slot] = true;
                            self.any_untrusted_dirty = true;
                        }
                    }
                    self.lora_global_active_gpu = None;
                    let _ = self.restore_tap_enable_if_active(executor);
                }
                return Err(err);
            }
        };
        let reclaimed_bytes = local
            .reclaimed_bytes
            .saturating_add(peer.map_or(0, |p| p.reclaimed_bytes));
        let kept_mapped_bytes = local
            .kept_mapped_bytes
            .saturating_add(peer.map_or(0, |p| p.kept_mapped_bytes));
        let host_backup_bytes = local
            .host_backup_bytes
            .saturating_add(peer.map_or(0, |p| p.host_backup_bytes));
        self.set_sleep_status(crate::execution::SleepStatus {
            is_sleeping: true,
            level: Some(level.as_u8()),
            reclaimed_bytes,
            kept_mapped_bytes,
            host_backup_bytes,
        });
        Ok(SleepReport {
            level: level.as_u8(),
            reclaimed_bytes,
            kept_mapped_bytes,
            host_backup_bytes,
            evicted_checkpoints: reset.evicted_checkpoints,
            evicted_pages: reset.evicted_pages,
        })
    }

    fn restore_tap_enable_if_active<E: RuntimeExecutor>(&self, executor: &mut E) -> Result<()> {
        if self.tap_geometry.is_some()
            && self.tap_hub.is_active()
            && executor
                .manifest()
                .buffers
                .iter()
                .any(|b| b.name == "obs_tap_enable")
        {
            let world_size = executor.world_size().max(1);
            let value = 1i32.to_le_bytes().to_vec();
            let per_rank: Vec<Vec<crate::execution::OwnedUpload>> = (0..world_size)
                .map(|_| {
                    vec![crate::execution::OwnedUpload {
                        buffer: "obs_tap_enable".to_owned(),
                        offset: 0,
                        bytes: value.clone(),
                    }]
                })
                .collect();
            executor.upload_rank_buffers(per_rank)?;
        }
        Ok(())
    }

    fn handle_wake<E: RuntimeExecutor>(&mut self, executor: &mut E) -> Result<WakeReport> {
        let Some(current_level) = self.sleeping_level() else {
            self.draining_for_sleep = false;
            self.restore_tap_enable_if_active(executor)?;
            return Ok(WakeReport { restored_bytes: 0 });
        };
        let controller = self
            .sleep_controller
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .ok_or_else(|| {
                Error::execution(
                    ExecutionError::Worker,
                    "VMM GPU sleep controller missing during wake",
                )
            })?;
        if controller.defers_wake_tuning() != executor.coordinates_wake_tuning() {
            return Err(Error::execution(
                ExecutionError::State,
                "VMM sleep controller wake-tuning mode disagrees with executor multi-host coordination",
            ));
        }
        let wake_timeout = std::time::Duration::from_secs(600);
        let wake_started = std::time::Instant::now();
        let _transition = SleepTransitionGuard::new(self.sleep_transitioning);
        let peer = executor.wake_peers(current_level, wake_timeout)?;
        let local = match controller.wake() {
            Ok(local) => local,
            Err(err) => {
                // If peers woke and rank 0 hit a recoverable CUDA OOM rollback, return peers to
                // sleep so the cluster stays consistently sleeping and retryable.
                if peer.is_some()
                    && matches!(err, Error::Admission(_))
                    && let Err(resleep_err) = executor.sleep_peers(current_level, wake_timeout)
                {
                    return Err(Error::execution(
                        ExecutionError::Worker,
                        format!(
                            "wake rollback failed to re-sleep already-awake peers after rank 0 rejected ({err}): {resleep_err}"
                        ),
                    ));
                }
                return Err(err);
            }
        };
        // Every rank's VMM backing, restored weights, zeroed DEVICE_POOL/device_completions, and
        // restarted async-transfer channels are live. Coordinate concurrent per-graph `TUNE`/`TUNED`
        // replay across multi-host `Execution.async_transfers` ranks within the remaining wake
        // budget before marking the server awake.
        let remaining_wake = wake_timeout.saturating_sub(wake_started.elapsed());
        executor.replay_wake_tuning(remaining_wake)?;
        let restored_bytes = local
            .restored_bytes
            .saturating_add(peer.map_or(0, |p| p.restored_bytes));
        self.draining_for_sleep = false;
        self.set_sleep_status(crate::execution::SleepStatus::default());
        self.untrusted_slot_active.fill(false);
        self.untrusted_global_active = false;
        self.lora_global_active_gpu = None;
        self.restore_tap_enable_if_active(executor)?;
        Ok(WakeReport { restored_bytes })
    }

    fn sleep_step<E: RuntimeExecutor>(
        &mut self,
        executor: &mut E,
    ) -> Result<std::ops::ControlFlow<()>> {
        self.poll_sleep_channels(|worker, command| worker.handle_admin_command(executor, command))
    }

    fn poll_sleep_channels(
        &mut self,
        handle_admin: impl FnOnce(&mut Self, AdminCommand) -> Result<()>,
    ) -> Result<std::ops::ControlFlow<()>> {
        // Reject any stray requests queued concurrently while sleeping.
        loop {
            match self.receiver.try_recv() {
                Ok(WorkerMessage::Text(group)) => {
                    let err = Error::admission(AdmissionError::Unavailable, "server is sleeping");
                    for incoming in group {
                        incoming.reject_admission(err.clone());
                    }
                }
                Ok(WorkerMessage::Diffusion(group)) => {
                    let err = Error::admission(AdmissionError::Unavailable, "server is sleeping");
                    for incoming in group {
                        if !incoming.is_cancelled() {
                            incoming.fail(err.clone());
                            self.metrics.failed.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    return Ok(std::ops::ControlFlow::Break(()));
                }
            }
        }
        if self.store.is_some() {
            let _ = self.service_store()?;
        }
        match self
            .admin_rx
            .recv_timeout(std::time::Duration::from_millis(10))
        {
            Ok(command) => {
                handle_admin(self, command)?;
                Ok(std::ops::ControlFlow::Continue(()))
            }
            Err(mpsc::RecvTimeoutError::Timeout) => Ok(std::ops::ControlFlow::Continue(())),
            Err(mpsc::RecvTimeoutError::Disconnected) => Ok(std::ops::ControlFlow::Break(())),
        }
    }

    fn idle_wait(&self) -> std::time::Duration {
        self.idle_wait_at(std::time::Instant::now())
    }

    fn idle_wait_at(&self, now: std::time::Instant) -> std::time::Duration {
        let mut wait = if self
            .store
            .as_ref()
            .is_some_and(|store| store.stats().inbound_in_flight > 0)
            || self.preparing_image.is_some()
            || self.scheduler.stats().inbound_waiting > 0
            || self.omni.as_ref().is_some_and(|omni| !omni.waiting.is_empty())
            || self.scheduler.diffusion_active_count() > 0
            || self.scheduler.diffusion_retiring_count() > 0
        {
            std::time::Duration::from_micros(50)
        } else {
            let mut base = if self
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
            };
            if let Some(earliest_coalesce) = self
                .pending
                .iter()
                .chain(self.parked.iter().map(|(incoming, _)| incoming))
                .filter_map(|incoming| incoming.coalesce_wait.deadline)
                .min()
            {
                let remaining = earliest_coalesce
                    .saturating_duration_since(now)
                    .max(std::time::Duration::from_micros(50));
                base = base.min(remaining);
            }
            base
        };
        let Some(qos_state) = self.qos.as_ref() else {
            return wait;
        };
        let mut earliest = qos_state.admit_blocked_until;
        if let Some(plan_until) = qos_state.plan_blocked_until {
            qos::min_instant(&mut earliest, plan_until);
        }
        for active in self.active.iter().flatten() {
            if let Some(qos_req) = &active.incoming.qos {
                let next = qos_state.table.next_eligible(&qos_req.grant, now);
                if next > now {
                    qos::min_instant(&mut earliest, next);
                }
            }
        }
        for incoming in self
            .pending
            .iter()
            .chain(self.parked.iter().map(|(incoming, _)| incoming))
        {
            if let Some(qos_req) = &incoming.qos {
                let next = qos_state.table.next_eligible(&qos_req.grant, now);
                if next > now {
                    qos::min_instant(&mut earliest, next);
                }
                if let Some(enqueued) = qos_req.enqueued_at
                    && let Some(deadline) =
                        qos_req.grant.promotion_deadline(enqueued, incoming.readmitted)
                    && deadline > now
                {
                    qos::min_instant(&mut earliest, deadline);
                }
            }
        }
        wait = qos::clamp_idle_wait(wait, earliest, now);
        wait
    }

    fn attach_store(&mut self, store: Option<Box<dyn flare_selene::HostStore>>) {
        self.store_pooled = store.as_ref().is_some_and(|store| store.pooled());
        self.store_in_flight = false;
        if store.is_some() {
            self.scheduler.enable_publications();
            self.scheduler.enable_evictions();
        }
        self.store = store;
    }

    fn enqueue_message(&mut self, message: WorkerMessage) {
        self.enqueue_message_at(message, std::time::Instant::now());
    }

    fn enqueue_message_at(&mut self, message: WorkerMessage, now: std::time::Instant) {
        match message {
            WorkerMessage::Text(requests) => self.enqueue_at(requests, now),
            WorkerMessage::Diffusion(batch) => {
                if let Some(omni) = self.omni.as_mut() {
                    for item in batch {
                        if item.is_cancelled() {
                            self.metrics.cancelled.fetch_add(1, Ordering::Relaxed);
                        } else {
                            omni.waiting.push_back(item);
                        }
                    }
                } else {
                    let error = Error::admission(
                        AdmissionError::Feature,
                        "image generation is not supported by this model core",
                    );
                    for item in batch {
                        if !item.is_cancelled() {
                            item.fail(error.clone());
                            self.metrics.failed.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            }
        }
    }

    /// True iff `service_store()` may pin/unpin checkpoints or wake an inbound request before
    /// `plan()`/`submit()`. When false, `service_store()` can safely run immediately after
    /// `submit()` overlapped behind GPU execution with identical scheduler semantics.
    fn store_needs_pre_plan(&self) -> bool {
        self.store.is_some()
            && (self.store_pooled
                || self.store_in_flight
                || !self.exports.is_empty()
                || !self.deferred_stores.is_empty()
                || !self.deferred_copyouts.is_empty()
                || !self.deferred_active_copyouts.is_empty()
                || self.scheduler.has_pending_publications()
                || self.scheduler.has_inbound_waiting()
                || self.pending_cache_reset.is_some())
    }

    #[cfg(all(feature = "runtime-core", target_os = "linux"))]
    fn attach_cost_cache(&mut self, cache: cost_cache::Cache) {
        self.graph_cost_cache = Some(cache);
        self.last_saved_cost_revision = self.scheduler.graph_cost_revision();
        self.cost_cache_retry_after = None;
        self.cost_cache_backoff = std::time::Duration::from_secs(10);
    }

    #[cfg(all(feature = "runtime-core", target_os = "linux"))]
    fn take_cost_cache(&mut self) -> Option<cost_cache::Cache> {
        self.graph_cost_cache.take()
    }

    /// Atomically persist newly measured graph durations once the server has been
    /// completely idle for 2 seconds, with exponential backoff on `save()` errors so idle
    /// polling never busy-loops at 500 Hz.
    #[cfg(all(feature = "runtime-core", target_os = "linux"))]
    fn maybe_flush_cost_cache_idle(&mut self) {
        const IDLE_FLUSH_GRACE: std::time::Duration = std::time::Duration::from_secs(2);
        const INITIAL_BACKOFF: std::time::Duration = std::time::Duration::from_secs(10);
        const MAX_BACKOFF: std::time::Duration = std::time::Duration::from_secs(300);
        let Some(cache) = self.graph_cost_cache.as_ref() else {
            return;
        };
        if !self.pending.is_empty()
            || !self.parked.is_empty()
            || self.active.iter().any(Option::is_some)
            || self.omni.as_ref().is_some_and(|omni| {
                !omni.waiting.is_empty() || omni.active.iter().any(Option::is_some)
            })
            || self.scheduler.diffusion_active_count() > 0
            || self.scheduler.diffusion_retiring_count() > 0
        {
            self.idle_since = None;
            return;
        }
        let revision = self.scheduler.graph_cost_revision();
        if revision == self.last_saved_cost_revision {
            return;
        }
        let now = std::time::Instant::now();
        if self.cost_cache_retry_after.is_some_and(|retry| now < retry) {
            return;
        }
        let since = *self.idle_since.get_or_insert(now);
        if now.saturating_duration_since(since) < IDLE_FLUSH_GRACE {
            return;
        }
        match cache.save(&self.scheduler) {
            Ok(_) => {
                self.last_saved_cost_revision = revision;
                self.idle_since = None;
                self.cost_cache_retry_after = None;
                self.cost_cache_backoff = INITIAL_BACKOFF;
            }
            Err(_) => {
                let backoff = self.cost_cache_backoff.max(INITIAL_BACKOFF);
                self.cost_cache_retry_after = Some(now + backoff);
                self.cost_cache_backoff = (backoff * 2).min(MAX_BACKOFF);
                self.idle_since = None;
            }
        }
    }

    /// Queue arriving requests, grouping intra-batch shared-prompt siblings behind
    /// their first live request when the scheduler has snapshot capacity, and
    /// starting pool lookups for eligible entries.
    #[cfg(test)]
    fn enqueue(&mut self, requests: Vec<Incoming>) {
        self.enqueue_at(requests, std::time::Instant::now());
    }

    fn enqueue_at(&mut self, requests: Vec<Incoming>, now: std::time::Instant) {
        if requests.iter().all(|incoming| incoming.qos.is_none()) {
            let mut live = Vec::with_capacity(requests.len());
            for incoming in requests {
                if incoming.cancelled.load(Ordering::Acquire) {
                    incoming.record_cancelled();
                    continue;
                }
                live.push(incoming);
            }
            if !live.is_empty() {
                self.group_fanout_batch(&mut live);
                self.begin_pool_lookups(&mut live);
                self.pending.extend(live);
            }
            return;
        }
        let max_active = self.config.limits.max_active;
        let completed = self.scheduler.completed();
        let qos_state = self.qos.get_or_insert_with(qos::QosState::default);
        qos_state.prune_retired(completed, self.grammar_delivery.as_ref());
        let mut accepted: Vec<Incoming> = Vec::with_capacity(requests.len());
        for mut incoming in requests {
            if let Some(qos_req) = incoming.qos.as_mut() {
                if qos_req.vip_slots >= max_active {
                    incoming.reject_admission(Error::admission(
                        AdmissionError::Invalid,
                        "QoS VIP slot reservation must be smaller than max_active",
                    ));
                    continue;
                }
                qos_req.enqueued_at.get_or_insert(now);
                qos_req.enqueue_seq = qos_state.next_seq();
                if let Some(tracker) = qos_req.in_transit_tracker.take()
                    && qos_state.in_transit_tracker.is_none()
                {
                    qos_state.in_transit_tracker = Some(tracker);
                }
                let active = &self.active;
                let parked = &self.parked;
                let pending = &self.pending;
                let retiring = &qos_state.retiring;
                let in_transit_tracker = qos_state.in_transit_tracker.as_ref();
                let accepted_ref = &accepted;
                let mut live_scopes: Option<std::collections::HashSet<crate::qos::Scope>> = None;
                if let Err(error) = qos_state.table.observe_with_live(&qos_req.grant, now, |scope| {
                    let live = live_scopes.get_or_insert_with(|| {
                        let mut set = std::collections::HashSet::new();
                        for entry in active.iter().flatten() {
                            if let Some(q) = &entry.incoming.qos {
                                set.insert(q.grant.scope.clone());
                            }
                        }
                        for (entry, _) in parked.iter() {
                            if let Some(q) = &entry.qos {
                                set.insert(q.grant.scope.clone());
                            }
                        }
                        for entry in pending.iter() {
                            if let Some(q) = &entry.qos {
                                set.insert(q.grant.scope.clone());
                            }
                        }
                        for entry in accepted_ref.iter() {
                            if let Some(q) = &entry.qos {
                                set.insert(q.grant.scope.clone());
                            }
                        }
                        for entry in retiring.iter() {
                            if entry.through > completed {
                                set.insert(entry.grant.scope.clone());
                            }
                        }
                        if let Some(tracker) = in_transit_tracker {
                            let guard = tracker.lock().unwrap_or_else(|e| e.into_inner());
                            for (in_transit_scope, &count) in guard.iter() {
                                if count > 0 {
                                    set.insert(in_transit_scope.clone());
                                }
                            }
                        }
                        set
                    });
                    live.contains(scope)
                }) {
                    incoming.reject_admission(error);
                    continue;
                }
                // Scope is now recorded in `qos_state.table` (and tracked in `accepted`
                // if kept); release the ingress in-transit reference for this request.
                qos_req.in_transit_guard.take();
            }
            // Cancellation withdraws this reader, not the verified limits on its siblings.
            if incoming.cancelled.load(Ordering::Acquire) {
                incoming.record_cancelled();
                continue;
            }
            accepted.push(incoming);
        }
        self.begin_pool_lookups(&mut accepted);
        self.pending.extend(accepted);
    }

    fn apply_qos_gate(&mut self, now: std::time::Instant) -> Result<()> {
        self.apply_qos_gate_with_refill(now, false)
    }

    fn apply_qos_gate_with_refill(
        &mut self,
        now: std::time::Instant,
        force_refill: bool,
    ) -> Result<()> {
        self.refresh_qos_gates(now, force_refill)
    }

    /// Synchronize per-request VIP priority and sampling eligibility with the
    /// QoS pacing table under single-flight-batch-per-scope semantics: when a
    /// throttled scope has no sampling step in flight and no unpaid debt, all
    /// seated siblings in that scope may co-batch into one verification step
    /// and pay their combined accepted-token debt as a unit; once committed,
    /// `sampling_in_flight` blocks overlapping pipelined frames for that scope
    /// until the in-flight batch settles.
    fn refresh_qos_gates(
        &mut self,
        now: std::time::Instant,
        force_refill: bool,
    ) -> Result<()> {
        if self.qos.is_none() {
            return Ok(());
        }
        let completed = self.scheduler.completed();
        self.qos
            .as_mut()
            .unwrap()
            .prune_retired(completed, self.grammar_delivery.as_ref());

        struct ScopeMember {
            handle: RequestHandle,
            vip: bool,
            awaiting_terminal_prefill: bool,
            is_decode_or_resume: bool,
        }

        struct ScopeActive {
            grant: crate::qos::Grant,
            in_flight: bool,
            members: Vec<ScopeMember>,
        }

        let mut scope_groups: Vec<ScopeActive> = Vec::new();
        for active in self.active.iter().flatten() {
            let Some(qos_req) = &active.incoming.qos else {
                continue;
            };
            let in_flight = self.scheduler.sampling_in_flight(active.request)?;
            let live = self.scheduler.request(active.request)?;
            let awaiting_terminal_prefill =
                self.scheduler.awaiting_terminal_prefill_sample(active.request)?;
            let is_decode_or_resume =
                matches!(live.phase, RequestPhase::Decode | RequestPhase::Resume);
            let member = ScopeMember {
                handle: active.request,
                vip: qos_req.grant.vip(),
                awaiting_terminal_prefill,
                is_decode_or_resume,
            };
            if let Some(group) = scope_groups
                .iter_mut()
                .find(|g| g.grant.scope == qos_req.grant.scope)
            {
                group.in_flight |= in_flight;
                group.members.push(member);
            } else {
                scope_groups.push(ScopeActive {
                    grant: qos_req.grant.clone(),
                    in_flight,
                    members: vec![member],
                });
            }
        }

        let mut blocked_until = None;
        let mut gate_updates: Vec<(RequestHandle, bool, bool, bool)> = Vec::new();
        {
            let qos_state = self.qos.as_mut().unwrap();
            qos_state
                .prefill_priority_streak
                .retain(|scope, _| scope_groups.iter().any(|g| g.grant.scope == *scope));
            for group in &scope_groups {
                let other_flight = group.in_flight
                    || qos_state.retiring_sampling_in_flight(&group.grant.scope, completed);
                let scope_can_sample = qos_state.table.can_sample(&group.grant, other_flight, now);
                if !scope_can_sample {
                    let next = qos_state.table.next_eligible(&group.grant, now);
                    if next > now {
                        qos::min_instant(&mut blocked_until, next);
                    }
                    for m in &group.members {
                        gate_updates.push((m.handle, m.vip, false, false));
                    }
                    continue;
                }
                // Under active rate pacing, speculative decode cohorts can outbid
                // single-token terminal prefills for seconds at a time and starve
                // arriving siblings' TTFT and co-batching. Once admitted, Batch and
                // Default share ordinary running priority while VIP sits strictly
                // above both: hold seated Decode/Resume siblings for 1 step (keeping
                // sampling_allowed == true so KV reservations and VIP non-preemption
                // stay intact) only when a top-tier (VIP if any VIP is seated in the
                // scope, else ordinary) terminal prefill is ready and within
                // MAX_PACED_PREFILL_STREAK. Never suppress any Prefill sibling or
                // delay any seated VIP for a lower-priority ordinary prefill.
                let hold_decode_for_prefill = if qos_state.table.is_paced(&group.grant, now) {
                    let any_vip = group.members.iter().any(|m| m.vip);
                    let has_top_prefill = group
                        .members
                        .iter()
                        .any(|m| m.awaiting_terminal_prefill && (!any_vip || m.vip));
                    let has_decode_sibling =
                        group.members.iter().any(|m| m.is_decode_or_resume);
                    let streak = qos_state
                        .prefill_priority_streak
                        .get(&group.grant.scope)
                        .copied()
                        .unwrap_or(0);
                    has_top_prefill
                        && has_decode_sibling
                        && streak < qos::MAX_PACED_PREFILL_STREAK
                } else {
                    false
                };
                for m in &group.members {
                    let hold = hold_decode_for_prefill && m.is_decode_or_resume;
                    gate_updates.push((m.handle, m.vip, true, hold));
                }
            }
            qos_state.plan_blocked_until = blocked_until;
        }

        // Apply all gate changes in one scheduler batch (`!sampling_allowed` + revocable
        // growable Decode reservation release before `sampling_allowed`/VIP) so
        // `refill_reservations` runs at most once after all gates settle.
        self.scheduler
            .set_service_gates(&gate_updates, force_refill)?;
        Ok(())
    }

    fn plan_with_qos<T>(
        &mut self,
        now: std::time::Instant,
        mut plan_fn: impl FnMut(&RequestScheduler) -> Option<T>,
    ) -> Result<Option<T>> {
        self.refresh_qos_gates(now, false)?;
        Ok(plan_fn(&self.scheduler))
    }

    fn record_non_charging_retiring_qos(&mut self, handle: RequestHandle) -> Result<()> {
        let Some(active) = self.active(handle) else {
            return Ok(());
        };
        let Some(qos_req) = active.incoming.qos.as_ref() else {
            return Ok(());
        };
        let completed = self.scheduler.completed();
        let live = self.scheduler.request(handle)?;
        if live.last_use() <= completed {
            return Ok(());
        }
        let last_use = live.last_use();
        let live_generated = live.generated_tokens;
        let grant = qos_req.grant.clone();
        let last_sampling_fence = active.last_sampling_fence;
        let sampling_in_flight = self.scheduler.sampling_in_flight(handle)?;
        let sampling_through = sampling_in_flight
            .then(|| last_sampling_fence.filter(|&f| f > completed).unwrap_or(last_use));
        self.qos
            .get_or_insert_with(qos::QosState::default)
            .retiring
            .push(qos::RetiringQos {
                handle,
                grant,
                through: last_use,
                sampling_through,
                accounted_generated_tokens: live_generated,
                async_grammar: false,
                acceptor: None,
            });
        Ok(())
    }

    fn select_qos_candidate(
        &mut self,
        resources: (crate::cache::Fence, usize, usize, usize, usize, usize),
        now: std::time::Instant,
        poll_now: std::time::Instant,
    ) -> Option<(bool, usize, Vec<u64>)> {
        let completed = self.scheduler.completed();
        self.qos
            .as_mut()?
            .prune_retired(completed, self.grammar_delivery.as_ref());
        let available_slots = self.scheduler.free_slot_count().min(
            self.config
                .limits
                .max_active
                .saturating_sub(self.scheduler.active_request_count()),
        );
        let active_vips = self
            .active
            .iter()
            .flatten()
            .filter(|entry| {
                entry
                    .incoming
                    .qos
                    .as_ref()
                    .is_some_and(|q| q.grant.vip())
            })
            .count();
        let mut candidates: Vec<((u8, std::time::Instant, bool, u64), bool, usize)> =
            Vec::with_capacity(self.parked.len() + self.pending.len());
        for (index, (incoming, _)) in self.parked.iter().enumerate() {
            let key = match &incoming.qos {
                Some(q) => {
                    let enqueued = q.enqueued_at.unwrap_or(now);
                    let (band, ts) = q.grant.queue_key(enqueued, incoming.readmitted, now);
                    (band, ts, false, q.enqueue_seq)
                }
                None => (1, now, false, index as u64),
            };
            candidates.push((key, true, index));
        }
        for (index, incoming) in self.pending.iter().enumerate() {
            let key = match &incoming.qos {
                Some(q) => {
                    let enqueued = q.enqueued_at.unwrap_or(now);
                    let (band, ts) = q.grant.queue_key(enqueued, incoming.readmitted, now);
                    (band, ts, true, q.enqueue_seq)
                }
                None => (1, now, true, index as u64),
            };
            candidates.push((key, false, index));
        }
        candidates.sort_by_key(|&(key, _, _)| key);

        let mut capacity_misses = 0usize;
        let mut bypassed_seqs = Vec::new();
        let mut blocked_until = None;
        let mut selected = None;
        let active_obs_probe = self
            .active
            .iter()
            .flatten()
            .any(|active| active.incoming.prompt.observatory_probe);
        let probe_blocks_user_scored = self.observatory_probe_armed || active_obs_probe;
        let user_scored_active = self.has_active_user_scored_prefill();
        let exclusive_steering = self.exclusive_steering_armed;
        for (_, is_parked, index) in candidates {
            let incoming = if is_parked {
                &self.parked[index].0
            } else {
                &self.pending[index]
            };
            if incoming.cancelled.load(Ordering::Acquire) {
                selected = Some((is_parked, index, Vec::new()));
                break;
            }
            if exclusive_steering && !incoming.prompt.observatory_flags.exclusive_steering {
                continue;
            }
            let needs_scored = incoming.prompt_scored < incoming.prompt_score_end;
            if incoming.prompt.observatory_probe && (active_obs_probe || user_scored_active) {
                continue;
            }
            if needs_scored && !incoming.prompt.observatory_probe && probe_blocks_user_scored {
                continue;
            }
            if let Some(qos_req) = &incoming.qos {
                let vip_reserved = qos_req.vip_slots.saturating_sub(active_vips);
                if !qos_req.grant.vip() && available_slots <= vip_reserved {
                    continue;
                }
                let qos_state = self.qos.as_ref().unwrap();
                let occupancy = scope_occupancy_for_admission(
                    &self.active,
                    &self.parked,
                    qos_state,
                    &qos_req.grant.scope,
                    completed,
                    is_parked,
                );
                if !qos_state.table.can_admit(&qos_req.grant, occupancy, now) {
                    let next = qos_state.table.next_eligible(&qos_req.grant, now);
                    if next > now {
                        qos::min_instant(&mut blocked_until, next);
                    }
                    continue;
                }
            }
            if incoming.awaits_pool(poll_now)
                || incoming.awaits_coalesce()
                || matches!(
                    incoming.blocked,
                    Some(
                        AdmissionBlock::StoreInbound
                            | AdmissionBlock::GroupLeader(_)
                            | AdmissionBlock::KvMigration
                            | AdmissionBlock::OutboundPins
                    )
                )
            {
                continue;
            }
            if matches!(incoming.blocked, Some(AdmissionBlock::Capacity(saved)) if saved == resources)
            {
                if incoming
                    .qos
                    .as_ref()
                    .is_some_and(|q| q.capacity_bypasses >= qos::MAX_QOS_RESOURCE_BACKFILL)
                {
                    break;
                }
                capacity_misses += 1;
                if capacity_misses > qos::MAX_QOS_RESOURCE_BACKFILL {
                    break;
                }
                if let Some(q) = &incoming.qos {
                    bypassed_seqs.push(q.enqueue_seq);
                }
                continue;
            }
            selected = Some((is_parked, index, bypassed_seqs));
            break;
        }
        self.qos.as_mut().unwrap().admit_blocked_until = blocked_until;
        selected
    }

    fn record_qos_capacity_bypasses(&mut self, bypassed_seqs: &[u64]) {
        if bypassed_seqs.is_empty() {
            return;
        }
        for incoming in self
            .pending
            .iter_mut()
            .chain(self.parked.iter_mut().map(|(incoming, _)| incoming))
        {
            if let Some(q) = incoming.qos.as_mut()
                && bypassed_seqs.contains(&q.enqueue_seq)
            {
                q.capacity_bypasses = q.capacity_bypasses.saturating_add(1);
            }
        }
    }

    /// Groups identical multi-token prompts arriving in the same batch so one leader
    /// runs prompt prefill (and publishes its prompt-end checkpoint) before
    /// siblings admit and restore directly into `Restore -> Resume`.
    fn group_fanout_batch(&mut self, requests: &mut [Incoming]) {
        if requests.len() < 2 || self.scheduler.snapshot_capacity() == 0 {
            return;
        }
        let mut leaders: std::collections::HashMap<u64, Vec<(usize, Option<u64>)>> =
            std::collections::HashMap::with_capacity(requests.len());
        for i in 0..requests.len() {
            // A 1-token prompt has no multi-token prefix to amortize over Snapshot + Restore.
            if requests[i].is_cancelled() || requests[i].prompt.tokens.len() < 2 {
                continue;
            }
            let hash = fanout_prompt_hash(&requests[i]);
            let bucket = leaders.entry(hash).or_default();
            if !requests[i].prompt.prompt_logprobs
                && let Some(entry) = bucket.iter_mut().find(|(leader_idx, _)| {
                    let leader = &requests[*leader_idx];
                    leader.prompt.tokens == requests[i].prompt.tokens
                        && leader.prompt.conditioning == requests[i].prompt.conditioning
                        && leader.prompt.core_parameters == requests[i].prompt.core_parameters
                        && leader.prompt.overlay_digest == requests[i].prompt.overlay_digest
                        && leader.prompt.untrusted_spans == requests[i].prompt.untrusted_spans
                        && leader.effective_cache_salt() == requests[i].effective_cache_salt()
                        && leader.prompt.data.language_index
                            == requests[i].prompt.data.language_index
                        && leader.prompt.data.audio_reference.as_ref().map(|a| {
                            (a.sample_rate, a.channels, a.samples_per_channel, a.planar.len())
                        }) == requests[i].prompt.data.audio_reference.as_ref().map(|a| {
                            (a.sample_rate, a.channels, a.samples_per_channel, a.planar.len())
                        })
                })
            {
                let group = *entry.1.get_or_insert_with(|| {
                    self.next_fanout_group += 1;
                    self.next_fanout_group
                });
                requests[entry.0].fanout_leader = Some(group);
                requests[i].blocked = Some(AdmissionBlock::GroupLeader(group));
                continue;
            }
            if requests[i].prompt.cache_write_policy.allows_gpu_checkpoints() {
                bucket.push((i, None));
            }
        }
    }

    /// Releases intra-batch fan-out followers once their leader has finished
    /// prompt preparation and any prompt-end snapshot (or left the pipeline via
    /// cancellation, rejection, or error).
    fn reconcile_fanout_groups(&mut self) {
        if !self.pending.iter().any(Incoming::is_group_follower)
            && !self
                .active
                .iter()
                .flatten()
                .any(|active| active.incoming.fanout_leader.is_some())
        {
            return;
        }
        let mut live_leaders = std::collections::HashSet::new();
        for incoming in &self.pending {
            if let Some(group) = incoming.fanout_leader
                && !incoming.is_cancelled()
            {
                live_leaders.insert(group);
            }
        }
        for (incoming, _) in &self.parked {
            if let Some(group) = incoming.fanout_leader
                && !incoming.is_cancelled()
            {
                live_leaders.insert(group);
            }
        }
        for active in self.active.iter_mut().flatten() {
            let Some(group) = active.incoming.fanout_leader else {
                continue;
            };
            let still_preparing = !active.incoming.is_cancelled()
                && self.scheduler.request(active.request).is_ok_and(|live| {
                    live.error_code.is_none()
                        && live.phase != RequestPhase::Finishing
                        && (live.consumed_tokens < live.prompt_tokens as u64
                            || matches!(live.phase, RequestPhase::Inbound | RequestPhase::Snapshot))
                });
            if still_preparing {
                live_leaders.insert(group);
            } else {
                active.incoming.fanout_leader = None;
            }
        }
        for incoming in &mut self.pending {
            if let Some(AdmissionBlock::GroupLeader(group)) = incoming.blocked
                && (incoming.is_cancelled() || !live_leaders.contains(&group))
            {
                incoming.blocked = None;
            }
        }
    }

    /// Starts a pool lookup for each request that will consult the store. Nothing
    /// is built unless the store shares prefixes.
    fn begin_pool_lookups(&mut self, requests: &mut [Incoming]) {
        let Some(store) = self.store.as_mut().filter(|store| store.pooled()) else {
            return;
        };
        for incoming in requests {
            if incoming.is_group_follower() {
                continue;
            }
            begin_pool_lookup(&mut self.scheduler, store.as_mut(), incoming);
        }
    }

    fn close_store(&mut self, shutdown: &mut Shutdown) {
        close_store(self.store.take(), shutdown);
    }

    /// Build stream-ordered `obs_untrusted_*` persistent buffer uploads for all dirty slots
    /// that are safe to update right now (idle admitted slots and retired completed slots whose
    /// final submitted fence has already completed).
    ///
    /// Never calls `drain_in_flight_frames`:
    /// - Newly admitted span-carrying slots are guaranteed idle by the scheduler, so uploading
    ///   their spans + `obs_untrusted_active = [1]` inline on `resources.model` before launching
    ///   the next frame has zero race with any in-flight frame on other slots.
    /// - Completed/cancelled span-carrying slots defer zeroing `obs_untrusted_span_counts[slot]`
    ///   until `last_completed_fence >= slot_last_submitted_fence[slot]`.
    fn prepare_ready_untrusted_uploads(
        &self,
    ) -> (
        Vec<crate::execution::OwnedUpload>,
        Vec<(usize, bool)>,
        Option<bool>,
        bool,
    ) {
        let Some(geom) = self.untrusted_span_geometry.as_ref() else {
            return (Vec::new(), Vec::new(), None, false);
        };
        let span_row_bytes = geom.max_spans * 2 * size_of::<i32>();
        let mut uploads: Vec<crate::execution::OwnedUpload> = Vec::new();
        let mut transitions: Vec<(usize, bool)> = Vec::new();
        let mut any_still_deferred = false;
        let limit = self.untrusted_slot_dirty.len().min(geom.request_capacity);

        let mut next_active = self.untrusted_slot_active.clone();
        for slot in 0..limit {
            if !self.untrusted_slot_dirty[slot] {
                continue;
            }
            let spans = self
                .active
                .get(slot)
                .and_then(Option::as_ref)
                .map(|a| a.incoming.prompt.untrusted_spans.as_slice())
                .unwrap_or(&[]);
            let slot_in_flight = self
                .slot_last_submitted_fence
                .get(slot)
                .copied()
                .unwrap_or(0)
                > self.last_completed_fence;
            if !spans.is_empty() {
                if slot_in_flight {
                    any_still_deferred = true;
                    continue;
                }
                let count = spans.len().min(geom.max_spans);
                let mut span_bytes = vec![0u8; span_row_bytes];
                for (idx, &[start, end]) in spans.iter().take(count).enumerate() {
                    let off = idx * 8;
                    span_bytes[off..off + 4].copy_from_slice(&(start as i32).to_le_bytes());
                    span_bytes[off + 4..off + 8].copy_from_slice(&(end as i32).to_le_bytes());
                }
                uploads.push(crate::execution::OwnedUpload {
                    buffer: "obs_untrusted_spans".to_owned(),
                    offset: slot * span_row_bytes,
                    bytes: span_bytes,
                });
                uploads.push(crate::execution::OwnedUpload {
                    buffer: "obs_untrusted_span_counts".to_owned(),
                    offset: slot * size_of::<i32>(),
                    bytes: (count as i32).to_le_bytes().to_vec(),
                });
                next_active[slot] = true;
                transitions.push((slot, true));
            } else if !self.untrusted_slot_active[slot] {
                // Slot was cancelled before its spans were ever uploaded; drop the dirty bit
                // without issuing any GPU transfer.
                next_active[slot] = false;
                transitions.push((slot, false));
            } else if slot_in_flight {
                // Do not zero `obs_untrusted_span_counts[slot]` while a frame referencing this
                // slot is still in flight; `complete()` will advance `last_completed_fence`.
                any_still_deferred = true;
            } else {
                uploads.push(crate::execution::OwnedUpload {
                    buffer: "obs_untrusted_span_counts".to_owned(),
                    offset: slot * size_of::<i32>(),
                    bytes: 0i32.to_le_bytes().to_vec(),
                });
                uploads.push(crate::execution::OwnedUpload {
                    buffer: "obs_untrusted_spans".to_owned(),
                    offset: slot * span_row_bytes,
                    bytes: vec![0u8; span_row_bytes],
                });
                next_active[slot] = false;
                transitions.push((slot, false));
            }
        }
        let new_global = next_active.iter().any(|&active| active);
        let next_global_opt = if new_global != self.untrusted_global_active {
            uploads.push(crate::execution::OwnedUpload {
                buffer: "obs_untrusted_active".to_owned(),
                offset: 0,
                bytes: i32::from(new_global).to_le_bytes().to_vec(),
            });
            Some(new_global)
        } else {
            None
        };
        (uploads, transitions, next_global_opt, any_still_deferred)
    }

    fn commit_untrusted_upload_transitions(
        &mut self,
        transitions: &[(usize, bool)],
        next_global: Option<bool>,
        any_still_deferred: bool,
    ) {
        for &(slot, active) in transitions {
            if slot < self.untrusted_slot_active.len() {
                self.untrusted_slot_active[slot] = active;
            }
            if slot < self.untrusted_slot_dirty.len() {
                self.untrusted_slot_dirty[slot] = false;
            }
        }
        if let Some(g) = next_global {
            self.untrusted_global_active = g;
        }
        self.any_untrusted_dirty =
            any_still_deferred || self.untrusted_slot_dirty.iter().any(|&d| d);
    }

    /// Non-draining flush of ready `obs_untrusted_*` clear/admit updates when the executor
    /// queue is ALREADY idle (`outstanding() == 0 && kv_migration.is_none()`). Never stalls
    /// or calls `drain_in_flight_frames`: while frames are in flight, updates piggyback inline
    /// on the next `submit_step_with_sideband` instead.
    fn flush_idle_untrusted_spans<E: RuntimeExecutor>(&mut self, executor: &mut E) -> Result<bool> {
        if !self.any_untrusted_dirty {
            return Ok(false);
        }
        if self.sleeping_level().is_some() || self.stop.load(Ordering::Acquire) {
            return Ok(false);
        }
        if self.untrusted_span_geometry.is_none() {
            self.untrusted_slot_dirty.fill(false);
            self.any_untrusted_dirty = false;
            return Ok(false);
        }
        if executor.outstanding() != 0 || self.kv_migration.is_some() {
            // Never drain in-flight frames! Ready updates will piggyback inline on the next
            // `submit()` or flush immediately once the remaining in-flight frame completes.
            return Ok(false);
        }
        let (base_uploads, transitions, next_global, deferred) =
            self.prepare_ready_untrusted_uploads();
        if !base_uploads.is_empty() {
            let world = executor.world_size().max(1);
            let per_rank = (0..world).map(|_| base_uploads.clone()).collect();
            match executor.upload_rank_buffers(per_rank) {
                Ok(()) => {}
                Err(Error::Admission(AdmissionError::Conflict(_))) => {
                    // Persistent worker rejects out-of-band cuMemcpyHtoD; leave spans dirty so
                    // they piggyback inline on the next `submit_step_with_sideband` instead.
                    return Ok(false);
                }
                Err(err) => return Err(err),
            }
        }
        let progressed = !base_uploads.is_empty() || !transitions.is_empty();
        self.commit_untrusted_upload_transitions(&transitions, next_global, deferred);
        Ok(progressed)
    }

    fn clear_active_slot(&mut self, slot: usize) -> Option<Active<'a>> {
        let removed = clear_active_entry(
            &mut self.active,
            &mut self.admissions,
            &mut self.preparing_image,
            slot,
        )?;
        if removed.async_grammar
            && let Some(controller) = &self.grammar_delivery
        {
            controller.unregister_slot(slot, removed.request.generation);
        }
        if slot < self.untrusted_slot_dirty.len()
            && (self.untrusted_slot_active[slot]
                || !removed.incoming.prompt.untrusted_spans.is_empty())
        {
            self.untrusted_slot_dirty[slot] = true;
            self.any_untrusted_dirty = true;
        }
        self.sync_active_vips();
        Some(removed)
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
            if let Err(ref error) = prepared {
                worker.note_drain_error(error);
            }
            let slot = handle.slot as usize;
            if let Some(active) = self
                .active
                .get_mut(slot)
                .and_then(Option::as_mut)
                .filter(|active| active.request == handle)
            {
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
                        self.record_non_charging_retiring_qos(handle)?;
                        self.scheduler.cancel(handle)?;
                        let active = self.clear_active_slot(slot).unwrap();
                        active
                            .incoming
                            .fail(classify_image_preparation_error(error));
                    }
                }
            } else if let Some(active_diff) = self
                .omni
                .as_mut()
                .and_then(|omni| omni.active.get_mut(slot))
                .and_then(Option::as_mut)
                .filter(|active| active.handle == handle)
            {
                match prepared {
                    Ok(Some(images)) => {
                        active_diff.prepared_image = Some(images);
                        self.scheduler
                            .diffusion_conditioned_inputs_ready(handle, true)?;
                    }
                    Ok(None) => {
                        self.preparing_image = None;
                    }
                    Err(error) => {
                        self.preparing_image = None;
                        let _ = self.scheduler.cancel_diffusion(handle);
                        let removed = self.omni.as_mut().unwrap().active[slot].take().unwrap();
                        removed
                            .incoming
                            .fail(classify_image_preparation_error(error));
                        self.metrics.failed.fetch_add(1, Ordering::Relaxed);
                    }
                }
            } else {
                if self.preparing_image == Some(handle) {
                    self.preparing_image = None;
                    progress = true;
                }
                continue;
            }
            progress = true;
        }
        Ok(progress)
    }

    fn drain_and_reap(&mut self) -> Result<std::ops::ControlFlow<(), bool>> {
        self.drain_and_reap_at(std::time::Instant::now())
    }

    fn drain_and_reap_at(
        &mut self,
        now: std::time::Instant,
    ) -> Result<std::ops::ControlFlow<(), bool>> {
        let now_ns = super::observation::monotonic_ns();
        self.scheduler.advance_to(now_ns)?;
        let mut progress = self.complete_image_preparation()?;
        self.pending.retain(|request| {
            let cancelled = request.cancelled.load(Ordering::Acquire);
            if cancelled {
                request.record_cancelled();
                progress = true;
            }
            !cancelled
        });
        // The first verified arrival can enable priority during this pass. Inspect the
        // whole permit-bounded set before choosing a lane, even if every ordinary
        // waiter is blocked. Cancelled arrivals can recycle permits, so bound polls too.
        let ingress_capacity = self.queue_capacity + self.config.limits.max_active;
        for _ in 0..ingress_capacity {
            let limit = if self.omni.is_some() || self.qos.is_some() {
                ingress_capacity
            } else {
                self.queue_capacity
            };
            if self.pending.len() + self.omni.as_ref().map_or(0, |o| o.waiting.len()) >= limit {
                break;
            }
            match self.receiver.try_recv() {
                Ok(message) => {
                    self.enqueue_message_at(message, now);
                    progress = true;
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    return Ok(std::ops::ControlFlow::Break(()));
                }
            }
        }
        let mut qos_charges: Vec<(crate::qos::Grant, usize)> = Vec::new();
        let mut remaining_parked = VecDeque::with_capacity(self.parked.len());
        while let Some((incoming, mut parked)) = self.parked.pop_front() {
            if incoming.cancelled.load(Ordering::Acquire) {
                if let Some(qos_req) = &incoming.qos {
                    let flushed = qos::flush_cancelled_stops(
                        &mut parked.stops,
                        parked.text_stops.as_mut(),
                    );
                    qos::add_scope_charge(&mut qos_charges, &qos_req.grant, flushed);
                }
                incoming.finish_cancelled(parked.carried);
                progress = true;
            } else {
                remaining_parked.push_back((incoming, parked));
            }
        }
        self.parked = remaining_parked;
        let mut deferred_refill = false;
        for slot in 0..self.active.len() {
            if self.active[slot]
                .as_ref()
                .is_some_and(|a| a.incoming.cancelled.load(Ordering::Acquire))
            {
                let handle = self.active[slot].as_ref().unwrap().request;
                let completed = self.scheduler.completed();
                let (
                    prompt_tokens,
                    live_generated,
                    reused_prompt_tokens,
                    last_use,
                    has_device_error,
                    sampling_in_flight,
                ) = {
                    let live = self.scheduler.request(handle)?;
                    let sampling_in_flight = if self.active[slot]
                        .as_ref()
                        .unwrap()
                        .incoming
                        .qos
                        .is_some()
                        && live.last_use() > completed
                    {
                        self.scheduler.sampling_in_flight(handle)?
                    } else {
                        false
                    };
                    (
                        live.prompt_tokens,
                        live.generated_tokens,
                        live.reused_prompt_tokens(),
                        live.last_use(),
                        live.error_code.is_some(),
                        sampling_in_flight,
                    )
                };
                let keep_retiring_async_grammar = last_use > completed
                    && self.active[slot].as_ref().is_some_and(|a| {
                        a.incoming.qos.is_some()
                            && a.async_grammar
                            && a.pending_one_shot_park.is_none()
                            && !has_device_error
                    });
                if keep_retiring_async_grammar {
                    self.active[slot].as_mut().unwrap().async_grammar = false;
                }
                let mut active = self.clear_active_slot(slot).unwrap();
                let generated = active
                    .pending_one_shot_park
                    .as_ref()
                    .map_or(live_generated, |park| park.emitted);
                active.incoming.finish_cancelled(Carried {
                    prompt_tokens: Some(active.carried.prompt_tokens.unwrap_or(prompt_tokens)),
                    generated_tokens: active.carried.generated_tokens + generated,
                    reused_prompt_tokens: Some(
                        active
                            .carried
                            .reused_prompt_tokens
                            .unwrap_or(reused_prompt_tokens),
                    ),
                    ..active.carried
                });
                if last_use > completed
                    && let Some(qos_req) = active.incoming.qos.take()
                {
                    let sampling_through = sampling_in_flight.then(|| {
                        active
                            .last_sampling_fence
                            .filter(|&fence| fence > completed)
                            .unwrap_or(last_use)
                    });
                    let acceptor = if active.pending_one_shot_park.is_none() && !has_device_error {
                        let one_shot_mask_active = active.incoming.one_shot_mask.is_some();
                        let reasoning_cut_after = active
                            .incoming
                            .prompt
                            .reasoning_cut
                            .as_ref()
                            .map(|cut| cut.after);
                        Some(qos::DrainAcceptor {
                            tml_guard: active.incoming.prompt.tml_guard.take(),
                            grammar: active.incoming.prompt.grammar.take(),
                            reasoning: if active.reasoning_is_guard_only {
                                None
                            } else {
                                active.reasoning.take()
                            },
                            stops: active.stops,
                            text_stops: active.text_stops,
                            ignore_eos: active.incoming.prompt.ignore_eos,
                            logprobs: active.incoming.prompt.logprobs,
                            one_shot_mask_active,
                            max_new_tokens: active.incoming.prompt.max_new_tokens,
                            prompt_tokens,
                            max_sequence_tokens: self.config.limits.max_sequence_tokens,
                            reasoning_cut_after,
                            can_toggle_in_place: self.can_toggle_grammar_in_place,
                        })
                    } else {
                        if !has_device_error {
                            let flushed = qos::flush_cancelled_stops(
                                &mut active.stops,
                                active.text_stops.as_mut(),
                            );
                            qos::add_scope_charge(&mut qos_charges, &qos_req.grant, flushed);
                        }
                        None
                    };
                    self.qos
                        .get_or_insert_with(qos::QosState::default)
                        .retiring
                        .push(qos::RetiringQos {
                            handle,
                            grant: qos_req.grant,
                            through: last_use,
                            sampling_through,
                            accounted_generated_tokens: live_generated,
                            async_grammar: keep_retiring_async_grammar,
                            acceptor,
                        });
                } else if !has_device_error
                    && let Some(qos_req) = &active.incoming.qos
                {
                    let flushed = qos::flush_cancelled_stops(
                        &mut active.stops,
                        active.text_stops.as_mut(),
                    );
                    qos::add_scope_charge(&mut qos_charges, &qos_req.grant, flushed);
                }
                if self.qos.is_some() {
                    self.scheduler.cancel_deferred_refill(handle)?;
                    deferred_refill = true;
                } else {
                    self.scheduler.cancel(handle)?;
                }
                progress = true;
            }
        }
        let charged_qos = !qos_charges.is_empty();
        if charged_qos
            && let Some(qos_state) = self.qos.as_mut()
        {
            for (grant, tokens) in qos_charges {
                qos_state.table.accepted(&grant, tokens, now);
            }
        }
        if (charged_qos || deferred_refill) && self.qos.is_some() {
            self.apply_qos_gate_with_refill(now, deferred_refill)?;
        }
        if let Some(omni) = self.omni.as_mut() {
            progress |= super::diffusion_runtime::reap_cancelled_diffusion(
                &mut self.scheduler,
                &mut omni.waiting,
                &mut omni.active,
                self.metrics,
                Some(&mut self.preparing_image),
            );
        }
        Ok(std::ops::ControlFlow::Continue(progress))
    }

    fn clear_kv_migration_blocks(&mut self) {
        for incoming in &mut self.pending {
            if matches!(incoming.blocked, Some(AdmissionBlock::KvMigration)) {
                incoming.blocked = None;
            }
        }
        for (incoming, _) in &mut self.parked {
            if matches!(incoming.blocked, Some(AdmissionBlock::KvMigration)) {
                incoming.blocked = None;
            }
        }
    }

    /// Non-blockingly poll completion of an in-flight asynchronous KV page migration and
    /// commit or abort its pinned checkpoints without draining the model execution stream.
    fn poll_kv_migration<E: RuntimeExecutor>(&mut self, executor: &mut E) -> Result<bool> {
        if self.kv_migration.is_none() {
            return Ok(false);
        }
        let outcome = match executor.poll_kv_migration() {
            Ok(Some(outcome)) => outcome,
            Ok(None) => return Ok(false),
            Err(error) => {
                if let Some(in_flight) = self.kv_migration.take() {
                    self.clear_kv_migration_blocks();
                    let (InFlightKvMigration::Demotion { batch, .. }
                    | InFlightKvMigration::Promotion { batch, .. }) = in_flight;
                    let _ = self.scheduler.abort_kv_migration_batch(batch, false);
                }
                return Err(error);
            }
        };
        let in_flight = self.kv_migration.take().unwrap();
        self.clear_kv_migration_blocks();
        match outcome.result {
            Ok(()) => {
                match in_flight {
                    InFlightKvMigration::Demotion { batch, .. } => {
                        let _ = self.scheduler.commit_device_demotion_batch_lenient(batch)?;
                    }
                    InFlightKvMigration::Promotion { batch, .. } => {
                        let _ = self.scheduler.commit_device_promotion_lenient(batch)?;
                    }
                }
                Ok(true)
            }
            Err(error) => {
                let (InFlightKvMigration::Demotion { batch, .. }
                | InFlightKvMigration::Promotion { batch, .. }) = in_flight;
                let _ = self
                    .scheduler
                    .abort_kv_migration_batch(batch, outcome.drained);
                Err(error)
            }
        }
    }

    /// Start a proactive low-watermark background demotion when free device VRAM dips below
    /// 10% on a two-tier host-VMM pool while no other migration is in flight. After an attempt
    /// finds no batch, later calls return without scanning until `run` observes progress.
    fn maybe_start_proactive_demotion<E: RuntimeExecutor>(
        &mut self,
        executor: &mut E,
    ) -> Result<bool> {
        if self.kv_migration.is_some()
            || self.proactive_demotion_exhausted
            || self.draining_for_sleep
            || !executor.supports_kv_page_migration()
        {
            return Ok(false);
        }
        let need = self.scheduler.proactive_demotion_pages();
        if need == 0 {
            return Ok(false);
        }
        let Some(batch) = self.scheduler.begin_device_demotion_batch_excluding(need, None)? else {
            self.proactive_demotion_exhausted = true;
            return Ok(false);
        };
        match executor.start_kv_migration(
            &batch.pairs,
            crate::offload::OffloadPriority::Background,
            batch.required_fence,
        ) {
            Ok(crate::execution::kv_migration::KvMigrationStart::Pending) => {
                self.kv_migration = Some(InFlightKvMigration::Demotion {
                    batch,
                    priority: crate::offload::OffloadPriority::Background,
                });
                Ok(true)
            }
            Ok(crate::execution::kv_migration::KvMigrationStart::Completed) => {
                let _ = self.scheduler.commit_device_demotion_batch_lenient(batch)?;
                Ok(true)
            }
            Err(error) => {
                // `start_kv_migration` may have dispatched to a peer or local worker before
                // returning an error; keep destination pages withheld until drain is confirmed.
                let _ = self.scheduler.abort_kv_migration_batch(batch, false);
                Err(error)
            }
        }
    }

    /// Drive non-blocking urgent demotion and prefix-hit promotion for a feasible candidate
    /// admission without draining active decode frames.
    fn prepare_async_kv_migration_for_admission<E: RuntimeExecutor>(
        &mut self,
        executor: &mut E,
        spec: &RequestSpec,
        incoming: &Incoming,
    ) -> Result<AsyncKvMigrationStep> {
        const PROMOTE_BATCH_PAGES: usize = 256;
        let mut moved_any = false;
        loop {
            let Ok(plan) = self
                .scheduler
                .plan_admission_with_core_parameters_salt_and_overlay(
                    spec,
                    &incoming.prompt.core_parameters,
                    incoming.effective_cache_salt(),
                    Some(incoming.prompt.overlay_digest),
                )
            else {
                return Ok(AsyncKvMigrationStep::Proceed { moved: moved_any });
            };
            // Peek candidate Selene inbound restore so `inbound.pages` is budgeted into
            // `demote_need` before `admit_with_host_store` allocates writable pages.
            let inbound_probe = if incoming.allows_host_lookup()
                && !spec.prompt_logprobs
                && plan.resident_tokens() < plan.history().token_count()
                && let Some(store) = self.store.as_mut()
            {
                peek_inbound_for_migration(
                    &self.scheduler,
                    store.as_mut(),
                    spec,
                    &plan,
                    incoming,
                    self.prefill_rate,
                    &self.row_restore_latency,
                )
            } else {
                None
            };
            let Some(demand) = self
                .scheduler
                .device_admission_demand_for_plan(spec, &plan, inbound_probe.as_ref())
            else {
                return Ok(AsyncKvMigrationStep::Proceed { moved: moved_any });
            };
            // Promotion fills only device pages beyond the request's writable reserve, so
            // demotion makes room for the reserve and the promotable prefix together.
            let device_capacity = self.scheduler.device_page_capacity() as usize;
            let promote_goal = demand
                .promotable_host_pages
                .min(device_capacity.saturating_sub(demand.reserve_pages));
            let target_device = if promote_goal == 0 {
                demand.tail_pages
            } else {
                demand.reserve_pages.saturating_add(promote_goal)
            }
            .min(device_capacity);
            let demote_need = target_device.saturating_sub(self.scheduler.free_device_page_count());
            let promote_possible = promote_goal > 0
                && demand.hit_checkpoint.is_some()
                && self.scheduler.free_device_page_count() > demand.reserve_pages;

            if let Some(in_flight) = &self.kv_migration {
                let wait_for_inflight = match in_flight {
                    InFlightKvMigration::Demotion { .. } => demote_need > 0,
                    InFlightKvMigration::Promotion { batch, hit_leaf } => {
                        // Promotion plans lie on one ancestor chain ordered root first, so a
                        // checkpoint descends from some plan exactly when it descends from
                        // the first.
                        debug_assert!(batch.plans.windows(2).all(|pair| {
                            self.scheduler
                                .checkpoint_has_ancestor(pair[1].checkpoint, pair[0].checkpoint)
                        }));
                        demote_need > 0
                            || demand.hit_checkpoint.is_some_and(|leaf| {
                                leaf == *hit_leaf
                                    || batch.plans.first().is_some_and(|root| {
                                        self.scheduler
                                            .checkpoint_has_ancestor(leaf, root.checkpoint)
                                    })
                            })
                    }
                };
                return Ok(if wait_for_inflight {
                    AsyncKvMigrationStep::Deferred { moved: moved_any }
                } else {
                    AsyncKvMigrationStep::Proceed { moved: moved_any }
                });
            }

            if demote_need > 0
                && let Some(batch) = self
                    .scheduler
                    .begin_device_demotion_batch_excluding(demote_need, demand.hit_checkpoint)?
            {
                match executor.start_kv_migration(
                    &batch.pairs,
                    crate::offload::OffloadPriority::Urgent,
                    batch.required_fence,
                ) {
                    Ok(crate::execution::kv_migration::KvMigrationStart::Pending) => {
                        self.kv_migration = Some(InFlightKvMigration::Demotion {
                            batch,
                            priority: crate::offload::OffloadPriority::Urgent,
                        });
                        return Ok(AsyncKvMigrationStep::Deferred { moved: true });
                    }
                    Ok(crate::execution::kv_migration::KvMigrationStart::Completed) => {
                        let _ = self.scheduler.commit_device_demotion_batch_lenient(batch)?;
                        moved_any = true;
                        continue;
                    }
                    Err(error) => {
                        let _ = self.scheduler.abort_kv_migration_batch(batch, false);
                        return Err(error);
                    }
                }
            }

            if promote_possible && let Some(hit_leaf) = demand.hit_checkpoint {
                let budget = self
                    .scheduler
                    .free_device_page_count()
                    .saturating_sub(demand.reserve_pages)
                    .min(promote_goal)
                    .min(PROMOTE_BATCH_PAGES);
                if budget > 0
                    && let Some(batch) = self.scheduler.begin_device_promotion(hit_leaf, budget)?
                {
                    match executor.start_kv_migration(
                        &batch.pairs,
                        crate::offload::OffloadPriority::Urgent,
                        batch.required_fence,
                    ) {
                        Ok(crate::execution::kv_migration::KvMigrationStart::Pending) => {
                            self.kv_migration =
                                Some(InFlightKvMigration::Promotion { batch, hit_leaf });
                            return Ok(AsyncKvMigrationStep::Deferred { moved: true });
                        }
                        Ok(crate::execution::kv_migration::KvMigrationStart::Completed) => {
                            let moved = self.scheduler.commit_device_promotion_lenient(batch)?;
                            if moved == 0 {
                                return Ok(AsyncKvMigrationStep::Proceed { moved: moved_any });
                            }
                            moved_any = true;
                            continue;
                        }
                        Err(error) => {
                            let _ = self.scheduler.abort_kv_migration_batch(batch, false);
                            return Err(error);
                        }
                    }
                }
            }

            return Ok(AsyncKvMigrationStep::Proceed { moved: moved_any });
        }
    }

    fn admit_waiting<E: RuntimeExecutor>(&mut self, executor: Option<&mut E>) -> Result<bool> {
        self.admit_waiting_at(executor, std::time::Instant::now())
    }

    fn admit_waiting_at<E: RuntimeExecutor>(
        &mut self,
        mut executor: Option<&mut E>,
        now: std::time::Instant,
    ) -> Result<bool> {
        let mut progress = false;
        if self.omni.is_none() {
            loop {
                let (admitted, step_progress) =
                    self.try_admit_one_text_at(executor.as_deref_mut(), now)?;
                progress |= step_progress;
                if !admitted {
                    break;
                }
            }
        } else {
            loop {
                let prefer_diffusion = self.admit_diffusion_next;
                let (first_admitted, first_progress) = if prefer_diffusion {
                    let ok = self.try_admit_one_diffusion()?;
                    (ok, ok)
                } else {
                    self.try_admit_one_text_at(executor.as_deref_mut(), now)?
                };
                progress |= first_progress;
                if first_admitted {
                    self.admit_diffusion_next = !prefer_diffusion;
                    continue;
                }
                let (second_admitted, second_progress) = if prefer_diffusion {
                    self.try_admit_one_text_at(executor.as_deref_mut(), now)?
                } else {
                    let ok = self.try_admit_one_diffusion()?;
                    (ok, ok)
                };
                progress |= second_progress;
                if second_admitted {
                    self.admit_diffusion_next = prefer_diffusion;
                    continue;
                }
                break;
            }
        }
        progress |= self.start_image_preparation()?;
        Ok(progress)
    }

    fn try_admit_one_diffusion(&mut self) -> Result<bool> {
        if self.exclusive_steering_armed {
            return Ok(false);
        }
        let Some(omni) = self.omni.as_mut() else {
            return Ok(false);
        };
        let now_ns = super::observation::monotonic_ns();
        super::diffusion_runtime::admit_one_diffusion(
            &mut self.scheduler,
            &mut omni.waiting,
            &mut omni.active,
            self.metrics,
            now_ns,
        )
    }

    #[cfg(test)]
    fn admit(&mut self) -> Result<std::ops::ControlFlow<(), bool>> {
        self.admit_at(std::time::Instant::now())
    }

    #[cfg(test)]
    fn admit_at(&mut self, now: std::time::Instant) -> Result<std::ops::ControlFlow<(), bool>> {
        let std::ops::ControlFlow::Continue(mut progress) = self.drain_and_reap_at(now)? else {
            return Ok(std::ops::ControlFlow::Break(()));
        };
        progress |= self.admit_waiting_at::<RankExecutor>(None, now)?;
        Ok(std::ops::ControlFlow::Continue(progress))
    }

    fn try_admit_one_text_at<E: RuntimeExecutor>(
        &mut self,
        mut executor: Option<&mut E>,
        now: std::time::Instant,
    ) -> Result<(bool, bool)> {
        self.reconcile_fanout_groups();
        let mut progress = false;
        if let Some(qos_state) = self.qos.as_mut() {
            qos_state.admit_blocked_until = None;
        }
        while self.scheduler.has_available_slot() {
            self.reconcile_fanout_groups();
            let poll_now = std::time::Instant::now();
            for incoming in self.pending.iter_mut().chain(self.parked.iter_mut().map(|(incoming, _)| incoming)) {
                if incoming.is_group_follower() {
                    continue;
                }
                if incoming.pool_plan.is_none()
                    && let Some(store) = self.store.as_mut().filter(|store| store.pooled())
                {
                    begin_pool_lookup(&mut self.scheduler, store.as_mut(), incoming);
                }
                incoming.poll_pool_lookup();
                incoming.poll_restore_wait(poll_now);
                incoming.poll_coalesce_wait(&self.scheduler, poll_now);
            }
            // Full scheduler stats would scan every cached checkpoint on each pass.
            let resources = (
                self.scheduler.completed(),
                self.scheduler.free_page_count(),
                self.scheduler.free_writable_page_count(),
                self.scheduler.free_snapshot_count(),
                self.scheduler.free_slot_count(),
                self.scheduler.free_audio_slot_count(),
            );
            let (mut incoming, parked, position, bypassed_seqs) = if self.qos.is_some() {
                let Some((is_parked, index, bypassed_seqs)) =
                    self.select_qos_candidate(resources, now, poll_now)
                else {
                    break;
                };
                if is_parked {
                    let (incoming, parked) = self.parked.remove(index).unwrap();
                    (incoming, Some(parked), index, bypassed_seqs)
                } else {
                    (self.pending.remove(index).unwrap(), None, index, bypassed_seqs)
                }
            } else {
                let active_obs_probe = self
                    .active
                    .iter()
                    .flatten()
                    .any(|active| active.incoming.prompt.observatory_probe);
                let probe_blocks_user_scored = self.observatory_probe_armed || active_obs_probe;
                let user_scored_active = self.has_active_user_scored_prefill();
                let exclusive_steering = self.exclusive_steering_armed;
                let eligible = |incoming: &Incoming| {
                    if exclusive_steering && !incoming.prompt.observatory_flags.exclusive_steering {
                        return false;
                    }
                    let needs_scored = incoming.prompt_scored < incoming.prompt_score_end;
                    if incoming.prompt.observatory_probe && (active_obs_probe || user_scored_active)
                    {
                        return false;
                    }
                    if needs_scored && !incoming.prompt.observatory_probe && probe_blocks_user_scored
                    {
                        return false;
                    }
                    !incoming
                        .blocked
                        .is_some_and(|block| block.is_blocked(resources))
                        && !incoming.awaits_pool(poll_now)
                        && !incoming.awaits_coalesce()
                };
                let parked = self
                    .parked
                    .iter()
                    .position(|(incoming, _)| eligible(incoming));
                match parked {
                    Some(index) => {
                        let (incoming, parked) = self.parked.remove(index).unwrap();
                        (incoming, Some(parked), index, Vec::new())
                    }
                    None => {
                        let Some(index) = self.pending.iter().position(eligible) else {
                            break;
                        };
                        (self.pending.remove(index).unwrap(), None, index, Vec::new())
                    }
                }
            };
            if incoming.cancelled.load(Ordering::Acquire) {
                if let Some(mut parked) = parked {
                    if let Some(qos_req) = &incoming.qos {
                        let flushed = qos::flush_cancelled_stops(
                            &mut parked.stops,
                            parked.text_stops.as_mut(),
                        );
                        if flushed > 0
                            && let Some(qos_state) = self.qos.as_mut()
                        {
                            qos_state.table.accepted(&qos_req.grant, flushed, now);
                        }
                    }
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
            if incoming.prompt.data.audio_reference.is_some()
                && !self.scheduler.has_available_audio_slot()
            {
                incoming.blocked = Some(AdmissionBlock::Capacity(resources));
                match parked {
                    Some(parked) => self.parked.insert(position, (incoming, parked)),
                    None => self.pending.insert(position, incoming),
                }
                continue;
            }
            let mut plan_refreshed = if let Some(store) =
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
            if self.defer_admission_for_outbound_pins(&mut incoming)? {
                match parked {
                    Some(parked) => self.parked.insert(position, (incoming, parked)),
                    None => self.pending.insert(position, incoming),
                }
                progress = true;
                continue;
            }
            let checkpoint_accounting = parked.as_ref().map(|parked| parked.checkpoint_accounting.clone());
            if parked.is_none()
                && incoming.blocked.is_none()
                && incoming.restore_wait.started.is_none()
                && !incoming.coalesce_wait.completed
                && incoming.prompt_scored >= incoming.prompt_score_end
                && self.scheduler.policy().prefix_coalesce_max_wait_ms > 0
                && self.scheduler.has_inflight_prefill_leader()
            {
                let candidate = incoming.spec();
                if let Ok(plan) = self
                    .scheduler
                    .plan_admission_with_core_parameters_and_salt(
                        &candidate,
                        &incoming.prompt.core_parameters,
                        incoming.prompt.cache_salt(),
                    )
                    && let Some(leader) = self.scheduler.inflight_prefix_leader(&plan)
                {
                    let wait = incoming.prefix_coalesce_budget(
                        &self.scheduler,
                        plan.resident_tokens(),
                        leader.matched_tokens,
                        self.prefill_rate,
                    );
                    if !wait.is_zero() {
                        incoming.coalesce_wait.defer(leader, wait);
                        self.pending.insert(position, incoming);
                        continue;
                    }
                }
            }
            let async_grammar_available = if incoming.prompt.prompt_logprobs {
                self.async_grammar_covers_scored
            } else {
                self.async_grammar_covers_standard
            };
            let use_async_grammar = async_grammar_available
                && incoming.prompt.grammar.is_some()
                && incoming.one_shot_mask.is_none();
            let spec = incoming.spec();
            let grammar_mask_active = incoming.prompt.grammar.is_some() && !use_async_grammar;
            self.scheduler
                .advance_to(super::observation::monotonic_ns())?;
            let mut moved_any = false;
            if let Some(exec) = executor
                .as_deref_mut()
                .filter(|e| e.supports_kv_page_migration())
                && self.scheduler.has_host_kv_tier()
            {
                match self.prepare_async_kv_migration_for_admission(
                    exec,
                    &spec,
                    &incoming,
                )? {
                    AsyncKvMigrationStep::Proceed { moved } => {
                        moved_any |= moved;
                        if moved {
                            // An inline migration completion may have replaced checkpoint page IDs
                            // and freed prior host pages; force `admit_with_host_store` to refresh
                            // any cached `incoming.pool_plan`.
                            plan_refreshed = false;
                        }
                    }
                    AsyncKvMigrationStep::Deferred { moved } => {
                        progress |= moved;
                        incoming.blocked = Some(AdmissionBlock::KvMigration);
                        match parked {
                            Some(parked) => self.parked.insert(position, (incoming, parked)),
                            None => self.pending.insert(position, incoming),
                        }
                        continue;
                    }
                }
            }
            let effective_cache_salt = incoming
                .derived_cache_salt
                .as_deref()
                .or_else(|| incoming.prompt.cache_salt());
            let admission = if let Some(store) =
                self.store.as_mut().filter(|_| incoming.allows_host_lookup() && !spec.prompt_logprobs)
            {
                admit_with_host_store(
                    &mut self.scheduler,
                    store.as_mut(),
                    HostAdmissionProbe {
                        spec,
                        prefill_spans: &incoming.prompt.data.spans,
                        conditioned_images: &incoming.prompt.conditioned_inputs,
                        core_parameters: &incoming.prompt.core_parameters,
                        cache_salt: effective_cache_salt,
                        overlay_digest: incoming.prompt.overlay_digest,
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
            } else {
                admit_with_checkpoint_accounting(
                    &mut self.scheduler,
                    spec,
                    &incoming.prompt.core_parameters,
                    effective_cache_salt,
                    incoming.prompt.overlay_digest,
                    checkpoint_accounting,
                )
                .map(|handle| HostAdmission::Admitted(handle, None))
            };
            progress |= moved_any;
            let handle = match admission {
                Ok(HostAdmission::Admitted(handle, outcome)) => {
                    if outcome.is_some() {
                        incoming.host_lookup_outcome = outcome;
                    }
                    handle
                }
                Ok(HostAdmission::DeferredStoreInbound) => {
                    incoming.blocked = Some(AdmissionBlock::StoreInbound);
                    match parked {
                        Some(parked) => self.parked.insert(position, (incoming, parked)),
                        None => self.pending.insert(position, incoming),
                    }
                    continue;
                }
                // Pages are short: wait for running requests to finish or yield theirs.
                Err(Error::Admission(AdmissionError::Capacity(_))) => {
                    incoming.blocked = Some(AdmissionBlock::Capacity(resources));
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
            if self.scheduler.request(handle)?.phase == RequestPhase::Inbound {
                self.store_in_flight = true;
            }
            if incoming.fanout_leader.is_some()
                || incoming.prompt.observatory_flags.capture_prompt_endpoint
            {
                self.scheduler.require_prompt_endpoint_checkpoint(handle)?;
            }
            if incoming.prompt.observatory_flags.disable_speculation {
                self.scheduler.set_disable_speculation(handle, true)?;
            }
            if incoming.prompt.observatory_flags.exclusive_steering {
                self.scheduler.set_observatory_exclusive(handle, true)?;
            }
            if incoming.prompt.defer_uneconomical_anchor {
                self.scheduler.set_defer_uneconomical_anchor(handle)?;
            }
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
            if incoming.prompt.data.audio_reference.is_some() {
                if let Err(error) = self.scheduler.assign_audio_input(handle) {
                    self.scheduler.cancel(handle)?;
                    if matches!(error, Error::Admission(AdmissionError::Capacity(_))) {
                        incoming.blocked = Some(AdmissionBlock::Capacity(resources));
                        match parked {
                            Some(parked) => self.parked.insert(position, (incoming, parked)),
                            None => self.pending.insert(position, incoming),
                        }
                    } else {
                        incoming.fail(error);
                    }
                    continue;
                }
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
                    incoming.blocked = Some(AdmissionBlock::Capacity(resources));
                    match parked {
                        Some(parked) => self.parked.insert(position, (incoming, parked)),
                        None => self.pending.insert(position, incoming),
                    }
                } else {
                    incoming.fail(error);
                }
                continue;
            }
            let copy_disabled = incoming.prompt.logprobs
                || !incoming.prompt.logprob_token_ids.is_empty()
                || incoming.prompt.prompt_logprobs
                || incoming.prompt.observatory_flags.disable_speculation
                || incoming.one_shot_mask.is_some()
                || incoming.prompt.grammar.is_some()
                || incoming.prompt.tml_guard.is_some()
                || parked
                    .as_ref()
                    .and_then(|p| p.loop_guard.as_ref())
                    .is_some_and(super::loop_guard::ThinkingLoopDetector::is_triggered);
            self.scheduler.configure_request_copy(
                handle,
                &incoming.prompt.prediction_tokens,
                &incoming.prompt.data.vision_token_indices,
                copy_disabled,
                incoming.prompt.sampling.is_stochastic(),
            )?;
            let initial_prompt_tokens = parked
                .as_ref()
                .and_then(|parked| parked.carried.prompt_tokens)
                .unwrap_or(incoming.prompt.tokens.len());
            let request_admission = match crate::model::Admission::from_continuation_with_mask(
                self.config,
                handle,
                &incoming.prompt,
                initial_prompt_tokens,
                incoming.prompt.ignore_eos,
                grammar_mask_active,
                incoming.one_shot_mask.clone(),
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
                        let reasoning_scope = match self
                            .config
                            .contract
                            .frontend
                            .reasoning
                            .as_ref()
                        {
                            Some(reasoning) => match crate::model::reasoning_delimiter_tokens(
                                self.frontend,
                                &self.config.contract.frontend,
                            ) {
                                Ok(tokens) => {
                                    let close = reasoning.close.clone();
                                    let close_token = tokens
                                        .into_iter()
                                        .find(|(_, marker)| *marker == close)
                                        .map(|(id, _)| id);
                                    Some((
                                        close,
                                        incoming.prompt.reasoning_start.unwrap_or(true),
                                        close_token,
                                        incoming.prompt.reasoning_end_markers.clone(),
                                        incoming.prompt.reasoning_close_spelling,
                                    ))
                                }
                                Err(error) => {
                                    self.scheduler.cancel(handle)?;
                                    incoming.fail(error);
                                    progress = true;
                                    continue;
                                }
                            },
                            None => None,
                        };
                        match super::stops::TextStops::new(
                            self.frontend,
                            incoming.prompt.stop_strings.clone(),
                        ) {
                            Ok(mut stops) => {
                                if let Some((
                                    close,
                                    open,
                                    close_token,
                                    end_markers,
                                    close_spelling,
                                )) = reasoning_scope
                                {
                                    stops = stops.with_reasoning(
                                        close,
                                        open,
                                        close_token,
                                        end_markers,
                                        close_spelling,
                                    );
                                }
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
                    let initial_in_thinking = super::observatory::compute_in_thinking(
                        &incoming.prompt.tokens[..consumed.min(incoming.prompt.tokens.len())],
                        self.think_delimiters.0,
                        self.think_delimiters.1,
                    );
                    let loop_guard = (incoming.prompt.thinking_loop_guard.is_enabled()
                        && (!incoming.prompt.thinking_loop_guard.greedy_only()
                            || incoming.prompt.sampling.temperature == 0.0))
                        .then(super::loop_guard::ThinkingLoopDetector::new);
                    let (reasoning, reasoning_is_guard_only) =
                        if let Some(cut) = incoming.prompt.reasoning_cut.as_mut() {
                            (
                                Some(super::output::Decoder::new(
                                    self.frontend,
                                    &self.config.eos_token_ids,
                                    cut.output.take(),
                                )),
                                false,
                            )
                        } else if let Some(output) = incoming.prompt.thinking_loop_output.take() {
                            (
                                Some(super::output::Decoder::new(
                                    self.frontend,
                                    &self.config.eos_token_ids,
                                    Some(output),
                                )),
                                true,
                            )
                        } else {
                            (None, false)
                        };
                    let initial_loop_in_thinking = if let Some(dec) = reasoning.as_ref() {
                        dec.reasoning_open()
                    } else {
                        incoming
                            .prompt
                            .reasoning_start
                            .unwrap_or(initial_in_thinking)
                    };
                    Parked {
                        parked: None,
                        stops,
                        text_stops,
                        last_token: None,
                        carried: Carried::default(),
                        checkpoint_accounting: Default::default(),
                        reasoning,
                        reasoning_is_guard_only,
                        held_logprobs: VecDeque::new(),
                        in_thinking: initial_in_thinking,
                        loop_guard,
                        loop_in_thinking: initial_loop_in_thinking,
                    }
                }
            };
            self.admissions[slot] = Some(request_admission);
            if let Err(error) = self.scheduler.set_grammar_async(handle, use_async_grammar) {
                self.admissions[slot] = None;
                self.scheduler.cancel(handle)?;
                incoming.fail(error);
                progress = true;
                continue;
            }
            if use_async_grammar
                && let Some(controller) = &self.grammar_delivery
                && let Some(grammar) = incoming.prompt.grammar.take()
            {
                if let Err(error) =
                    controller.register_slot(slot, handle.generation, Box::new(grammar))
                {
                    self.admissions[slot] = None;
                    self.scheduler.cancel(handle)?;
                    incoming.fail(error);
                    progress = true;
                    continue;
                }
            }
            if !incoming.readmitted {
                self.metrics.admitted.fetch_add(1, Ordering::Relaxed);
                incoming.record.max_tokens = incoming.prompt.max_new_tokens
                    .saturating_add(incoming.prompt.reasoning_cut.as_ref().map_or(0, |cut| cut.after));
                self.metrics.admission_gpu_prefix(
                    self.scheduler.request(handle)?.gpu_lookup_tokens(),
                );
            }
            if !pending_pool_answer {
                incoming.clear_pool_lookup();
            }
            incoming.restore_wait = RestoreWait::default();
            if let Some(q) = incoming.qos.as_mut() {
                q.capacity_bypasses = 0;
            }
            self.record_qos_capacity_bypasses(&bypassed_seqs);
            let admitted_qos = incoming.qos.is_some();
            incoming.notify_admission(Ok(()));
            let needs_untrusted_sync = !incoming.prompt.untrusted_spans.is_empty()
                || self.untrusted_slot_active.get(slot).copied().unwrap_or(false);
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
                last_sampling_fence: None,
                reasoning: parked.reasoning,
                reasoning_is_guard_only: parked.reasoning_is_guard_only,
                pending_one_shot_park: None,
                async_grammar: use_async_grammar,
                in_thinking: parked.in_thinking,
                loop_guard: parked.loop_guard,
                loop_in_thinking: parked.loop_in_thinking,
            });
            if needs_untrusted_sync && slot < self.untrusted_slot_dirty.len() {
                self.untrusted_slot_dirty[slot] = true;
                self.any_untrusted_dirty = true;
            }
            if admitted_qos {
                self.sync_active_vips();
                self.apply_qos_gate(now)?;
            }
            return Ok((true, true));
        }
        Ok((false, progress))
    }

    fn start_image_preparation(&mut self) -> Result<bool> {
        let mut progress = false;
        if self.preparing_image.is_none() {
            if let Some(preparation) = &self.image_preparation {
                let total_slots = self
                    .active
                    .len()
                    .max(self.omni.as_ref().map_or(0, |o| o.active.len()));
                if total_slots == 0 {
                    return Ok(false);
                }
                for offset in 0..total_slots {
                    let slot = (self.image_preparation_cursor + offset) % total_slots;
                    let candidate = if let Some(active) =
                        self.active.get(slot).and_then(Option::as_ref)
                    {
                        if self.scheduler.request(active.request)?.phase == RequestPhase::Inbound {
                            None
                        } else if active.next_image
                            >= self
                                .scheduler
                                .request(active.request)?
                                .conditioned_input_end()
                        {
                            None
                        } else {
                            active.selected_images.get(active.next_image).map(|image| {
                                (
                                    active.request,
                                    image.clone(),
                                    active.incoming.cancelled.clone(),
                                )
                            })
                        }
                    } else if let Some(active_diff) = self
                        .omni
                        .as_ref()
                        .and_then(|omni| omni.active.get(slot))
                        .and_then(Option::as_ref)
                    {
                        if !self.scheduler.diffusion_awaits_vision(active_diff.handle)
                            || active_diff.prepared_image.is_some()
                        {
                            None
                        } else {
                            active_diff
                                .incoming
                                .request
                                .vision_images
                                .get(active_diff.next_image)
                                .map(|image| {
                                    (
                                        active_diff.handle,
                                        image.clone(),
                                        active_diff.incoming.cancelled_handle(),
                                    )
                                })
                        }
                    } else {
                        None
                    };
                    let Some(job) = candidate else {
                        continue;
                    };
                    let handle = job.0;
                    match preparation.sender.as_ref().unwrap().try_send(job) {
                        Ok(()) => {
                            self.preparing_image = Some(handle);
                            self.image_preparation_cursor = (slot + 1) % total_slots;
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
        Ok(progress)
    }

    fn complete_diffusion(&mut self, completion: crate::execution::FrameCompletion) -> Result<()> {
        self.check_async_transfers()?;
        let now_ns = super::observation::monotonic_ns();
        let omni = self
            .omni
            .as_mut()
            .ok_or("diffusion completion received without omni diffusion state")?;
        super::diffusion_runtime::apply_diffusion_completion(
            &mut self.scheduler,
            &mut omni.active,
            self.metrics,
            completion,
            now_ns,
        )
    }

    #[cfg(test)]
    fn complete(
        &mut self,
        kind: GraphKind,
        completion: crate::execution::FrameCompletion,
    ) -> Result<()> {
        self.complete_with_executor_at::<RankExecutor>(
            kind,
            completion,
            None,
            std::time::Instant::now(),
        )
    }

    #[cfg(test)]
    fn complete_at(
        &mut self,
        kind: GraphKind,
        completion: crate::execution::FrameCompletion,
        now: std::time::Instant,
    ) -> Result<()> {
        self.complete_with_executor_at::<RankExecutor>(kind, completion, None, now)
    }

    fn complete_with_executor<E: RuntimeExecutor>(
        &mut self,
        kind: GraphKind,
        completion: crate::execution::FrameCompletion,
        executor: Option<&mut E>,
    ) -> Result<()> {
        self.complete_with_executor_at(kind, completion, executor, std::time::Instant::now())
    }

    fn complete_with_executor_at<E: RuntimeExecutor>(
        &mut self,
        kind: GraphKind,
        mut completion: crate::execution::FrameCompletion,
        executor: Option<&mut E>,
        now: std::time::Instant,
    ) -> Result<()> {
        // Reject completions if an async weight-transfer channel faulted during or before replay
        // so outputs computed over stale or invalidated VRAM weights are never published.
        self.check_async_transfers()?;
        self.last_completed_fence = self.last_completed_fence.max(completion.fence.0);
        for handle in &self.engram_overlays {
            handle.clear_step(completion.fence.0);
        }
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
        for (row, lane) in measured_step.lanes.iter().enumerate() {
            let lane_kind = measured_step.lane_kind(row);
            let slot = lane.request.slot as usize;
            let record = &completion.records[slot];
            if let Ok(live) = self.scheduler.request(lane.request) {
                if !qos::step_lane_can_generate(lane_kind) || !matches!(record.status, 1 | 2) {
                    continue;
                }
                let Some(active) = self.active[slot]
                    .as_ref()
                    .filter(|active| active.request == lane.request)
                else {
                    continue;
                };
                let prev_generated = i64::from(live.generated_tokens);
                let already_terminated =
                    matches!(live.phase, RequestPhase::Finishing | RequestPhase::Snapshot)
                        || active.last_token.is_some_and(|token| {
                            !active.incoming.prompt.ignore_eos
                                && self.config.eos_token_ids.contains(&token)
                        });
                if already_terminated {
                    if record.generated_tokens != prev_generated
                        || record
                            .vector
                            .as_ref()
                            .is_some_and(|vector| vector.emitted_count != 0)
                    {
                        return Err(Error::execution(
                            ExecutionError::Completion,
                            "completion emitted tokens after the request already terminated on device",
                        ));
                    }
                    continue;
                }
                let Some(emitted_delta) = record.generated_tokens.checked_sub(prev_generated)
                else {
                    return Err(Error::execution(
                        ExecutionError::Completion,
                        "completion generated_tokens underflowed committed count",
                    ));
                };
                if emitted_delta <= 0
                    || active.incoming.prompt.ignore_eos
                    || record.generated_tokens > i64::from(active.incoming.prompt.max_new_tokens)
                {
                    continue;
                }
                let width = if matches!(lane_kind, GraphKind::Speculative) {
                    measured_step.token_capacity as i64
                } else {
                    1
                };
                if emitted_delta > width
                    || (matches!(lane_kind, GraphKind::Decode | GraphKind::Speculative)
                        && emitted_delta > lane.tokens as i64)
                {
                    continue;
                }
                let count = emitted_delta as usize;
                if let Some(vector) = record.vector.as_ref() {
                    if vector.emitted_count == emitted_delta
                        && vector.tokens.len() >= count
                        && vector.tokens[..count]
                            .iter()
                            .all(|&raw| u32::try_from(raw).is_ok())
                    {
                        qos::validate_terminating_eos_burst(
                            vector.tokens[..count].iter().map(|&raw| raw as u32),
                            count,
                            &self.config.eos_token_ids,
                            active.incoming.prompt.ignore_eos,
                            record.status,
                            record.generated_tokens,
                            active.incoming.prompt.max_new_tokens,
                        )?;
                    }
                } else if count == 1
                    && let Ok(token) = u32::try_from(record.token_id)
                {
                    qos::validate_terminating_eos_burst(
                        [token],
                        1,
                        &self.config.eos_token_ids,
                        active.incoming.prompt.ignore_eos,
                        record.status,
                        record.generated_tokens,
                        active.incoming.prompt.max_new_tokens,
                    )?;
                }
            } else if let Some(entry) = self.qos.as_ref().and_then(|qos_state| {
                qos_state
                    .retiring
                    .iter()
                    .find(|entry| entry.handle == lane.request)
            }) && ((record.generation == lane.request.generation as i64
                && record.submission_sequence == completion.fence.0 as i64)
                || record.status != 0)
            {
                entry.validate_drained_step(
                    &measured_step,
                    row,
                    completion.fence,
                    record,
                    &self.config.eos_token_ids,
                    self.config.contract.vocabulary,
                )?;
            }
        }
        // Validate completion word 7 and AUDIO_PCM_F32 readback presence/bounds
        // before committing scheduler state so a malformed completion never
        // leaves the scheduler half-committed.
        let audio_variant = self
            .audio_outputs
            .iter()
            .find(|v| v.graph_index == completion.graph_index)
            .cloned();
        let mut pending_audio_chunks: Vec<(usize, RequestHandle, usize, usize)> = Vec::new();
        if let Some(ref variant) = audio_variant {
            let mut active_audio_mask = 0u64;
            let channels = variant.channels as usize;
            let max_samples = variant.max_samples_per_step;
            let lane_elems = channels
                .checked_mul(max_samples)
                .ok_or("audio output geometry overflow")?;
            let readback = completion
                .outputs
                .iter()
                .find(|r| r.buffer_name == variant.buffer);
            for (row, lane) in measured_step.lanes.iter().enumerate() {
                let slot = lane.request.slot as usize;
                let record = &completion.records[slot];
                if !matches!(record.status, 1 | 2) {
                    continue;
                }
                debug_assert!(slot < crate::execution::REQUEST_LANES);
                active_audio_mask |= 1u64 << slot;
                let count = record.validate_audio_output_samples(max_samples)?;
                if count == 0 {
                    continue;
                }
                let rb = readback.ok_or_else(|| {
                    Error::execution(
                        ExecutionError::Completion,
                        format!(
                            "missing AUDIO_PCM_F32 readback buffer {:?}",
                            variant.buffer
                        ),
                    )
                })?;
                let lane_base = row
                    .checked_mul(lane_elems)
                    .ok_or("audio output lane offset overflow")?;
                let count_bytes = count
                    .checked_mul(4)
                    .ok_or("audio output byte count overflow")?;
                for ch in 0..channels {
                    let ch_base = ch
                        .checked_mul(max_samples)
                        .and_then(|offset| lane_base.checked_add(offset))
                        .and_then(|elems| elems.checked_mul(4))
                        .ok_or("audio output channel offset overflow")?;
                    let ch_end = ch_base
                        .checked_add(count_bytes)
                        .ok_or("audio output channel end overflow")?;
                    if ch_end > rb.bytes.len() {
                        return Err(Error::execution(
                            ExecutionError::Completion,
                            "AUDIO_PCM_F32 readback shorter than declared geometry",
                        ));
                    }
                }
                pending_audio_chunks.push((slot, lane.request, row, count));
            }
            debug_assert!(completion.records.len() <= crate::execution::REQUEST_LANES);
            for (slot, record) in completion.records.iter().enumerate() {
                let is_active_audio = (active_audio_mask & (1u64 << slot)) != 0;
                if !is_active_audio && record.reserved != 0 {
                    return Err(Error::execution(
                        ExecutionError::Completion,
                        "inactive or error completion record reserved field must be zero",
                    ));
                }
            }
        } else if completion.records.iter().any(|record| record.reserved != 0) {
            return Err(Error::execution(
                ExecutionError::Completion,
                "non-audio completion record reserved field must be zero",
            ));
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
                if live.error_code.is_some()
                    || record.error_code != 0
                    || !matches!(record.status, 1 | 2)
                {
                    continue;
                }
                if kind.is_prefill() {
                    prefill += (record.consumed_tokens.max(0) as u64)
                        .saturating_sub(live.consumed_tokens)
                        .min(lane.tokens as u64);
                } else if record.generated_tokens > live.generated_tokens as i64 {
                    verification_rounds += 1;
                    if kind == GraphKind::Speculative
                        && let Some(active) = self.active(lane.request)
                    {
                        let step_gpu_ns = completion
                            .timing
                            .gpu_ns
                            .into_iter()
                            .flatten()
                            .max()
                            .unwrap_or(0);
                        active.incoming.record_verification_graph(step_gpu_ns);
                    }
                    if let Some(vector) = record.vector.as_ref() {
                        let offered =
                            (vector.offered_drafts as usize).min(lane.tokens.saturating_sub(1));
                        verification_drafts += offered as u64;
                        if offered > 0 {
                            let accepted_drafts =
                                (vector.accepted_drafts as usize).min(offered) as u64;
                            accepted += accepted_drafts;
                            draft_rounds += 1;
                            if let Some(active) = self.active(lane.request) {
                                active.incoming.record_drafts(offered as u64, accepted_drafts);
                            }
                        }
                    }
                }
            }
        }
        let defer_refill = self.qos.is_some();
        let generated = if let Some(confidence) = completion.proposal_confidence.as_ref() {
            if defer_refill {
                self.scheduler
                    .complete_packed_round_with_survival_deferred_refill(
                        completion.fence,
                        &completion.records,
                        completion.timing,
                        &confidence[..measured_step.batch_capacity],
                        completion
                            .speculative_survival
                            .as_ref()
                            .map(|rows| rows.as_slice()),
                    )?
            } else {
                self.scheduler.complete_packed_round_with_survival(
                    completion.fence,
                    &completion.records,
                    completion.timing,
                    &confidence[..measured_step.batch_capacity],
                    completion
                        .speculative_survival
                        .as_ref()
                        .map(|rows| rows.as_slice()),
                )?
            }
        } else if defer_refill {
            self.scheduler.complete_with_survival_deferred_refill(
                completion.fence,
                &completion.records,
                completion.timing,
                completion
                    .speculative_survival
                    .as_ref()
                    .map(|rows| rows.as_slice()),
            )?
        } else {
            self.scheduler.complete_with_survival(
                completion.fence,
                &completion.records,
                completion.timing,
                completion
                    .speculative_survival
                    .as_ref()
                    .map(|rows| rows.as_slice()),
            )?
        };
        if let Some(audio_variant) = audio_variant
            && !pending_audio_chunks.is_empty()
        {
            let rb = completion
                .outputs
                .iter()
                .find(|r| r.buffer_name == audio_variant.buffer)
                .expect("validated AUDIO_PCM_F32 readback buffer");
            let channels = audio_variant.channels as usize;
            let max_samples = audio_variant.max_samples_per_step;
            let lane_elems = channels * max_samples;
            for (slot, request, row, count) in pending_audio_chunks {
                let lane_base = row * lane_elems;
                let mut planar = Vec::with_capacity(channels * count);
                for ch in 0..channels {
                    let ch_base = (lane_base + ch * max_samples) * 4;
                    let ch_end = ch_base + count * 4;
                    for chunk in rb.bytes[ch_base..ch_end].chunks_exact(4) {
                        planar.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                    }
                }
                if let Some(active) = self
                    .active
                    .get_mut(slot)
                    .and_then(Option::as_mut)
                    .filter(|a| a.request == request)
                {
                    active.incoming.emit(GenerationEvent::AudioChunk {
                        sample_rate: audio_variant.sample_rate,
                        channels: audio_variant.channels,
                        planar,
                    });
                }
            }
        }
        self.metrics
            .progress(prefill, generated.len(), accepted, draft_rounds,
                verification_drafts, verification_rounds);
        if kind.samples() {
            self.metrics.model_step(prefill + generated.len() as u64);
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
        let mut qos_charges: Vec<(crate::qos::Grant, usize)> = Vec::new();
        if let Some(qos_state) = self.qos.as_mut()
            && !qos_state.retiring.is_empty()
        {
            for (row, lane) in measured_step.lanes.iter().enumerate() {
                let Some(entry) = qos_state
                    .retiring
                    .iter_mut()
                    .find(|entry| entry.handle == lane.request)
                else {
                    continue;
                };
                let slot = lane.request.slot as usize;
                let record = &completion.records[slot];
                if record.generation == lane.request.generation as i64
                    && record.submission_sequence == completion.fence.0 as i64
                {
                    if record.status == 3 {
                        entry.acceptor = None;
                        if entry.async_grammar {
                            if let Some(controller) = &self.grammar_delivery {
                                controller.unregister_slot(slot, entry.handle.generation);
                            }
                            entry.async_grammar = false;
                        }
                        continue;
                    }
                    if !qos::step_lane_can_generate(measured_step.lane_kind(row)) {
                        continue;
                    }
                    let slot_logprobs = completion
                        .logprobs
                        .as_mut()
                        .map(|slots| slots[slot].as_mut_slice());
                    let mut drained_committed_tokens =
                        crate::grammar_delivery::CommittedTokens::default();
                    let drained = entry.consume_drained_tokens_with_committed(
                        completion.fence,
                        record,
                        slot_logprobs,
                        &self.config.eos_token_ids,
                        self.config.contract.vocabulary,
                        entry.async_grammar.then_some(&mut drained_committed_tokens),
                    )?;
                    qos::add_scope_charge(&mut qos_charges, &entry.grant, drained);
                    if entry.async_grammar {
                        if entry.acceptor.is_none() {
                            if let Some(controller) = &self.grammar_delivery {
                                controller.unregister_slot(slot, entry.handle.generation);
                            }
                            entry.async_grammar = false;
                        } else if completion.fence < entry.through
                            && !drained_committed_tokens.is_empty()
                            && let Some(controller) = &self.grammar_delivery
                        {
                            let _ = controller.confirm_committed(
                                slot,
                                entry.handle.generation,
                                completion.fence.0,
                                drained_committed_tokens,
                            );
                        }
                    }
                }
            }
        }
        let mut burst_counts = [0u32; crate::execution::REQUEST_LANES];
        for token in &generated {
            burst_counts[token.request.slot as usize] += 1;
        }
        // Keep `active.in_thinking` synchronized on every text-forward step so mid-generation
        // live-tap subscriptions observe accurate reasoning state immediately.
        if kind.is_text_forward()
            && (self.think_delimiters.0.is_some() || self.think_delimiters.1.is_some())
        {
            let (think_start, think_end) = self.think_delimiters;
            for (row, lane) in measured_step.lanes.iter().enumerate() {
                let slot = lane.request.slot as usize;
                let record = &completion.records[slot];
                if !matches!(record.status, 1 | 2) || record.error_code != 0 {
                    continue;
                }
                let Some(active) = self.active[slot]
                    .as_mut()
                    .filter(|a| a.request == lane.request)
                else {
                    continue;
                };
                if measured_step.lane_kind(row).is_prefill() {
                    let start_pos = lane.start_position as usize;
                    let end_pos = (record.consumed_tokens.max(0) as usize)
                        .min(active.incoming.prompt.tokens.len());
                    if end_pos > start_pos {
                        let update_loop_from_prefill = active.reasoning.is_none()
                            && active.incoming.prompt.reasoning_start.is_none();
                        for &tok in &active.incoming.prompt.tokens[start_pos..end_pos] {
                            if think_start == Some(tok) {
                                active.in_thinking = true;
                                if update_loop_from_prefill {
                                    active.loop_in_thinking = true;
                                }
                            } else if think_end == Some(tok) {
                                active.in_thinking = false;
                                if update_loop_from_prefill {
                                    active.loop_in_thinking = false;
                                }
                            }
                        }
                    }
                }
            }
            for token in &generated {
                let slot = token.request.slot as usize;
                if let Some(active) = self.active[slot]
                    .as_mut()
                    .filter(|a| a.request == token.request)
                {
                    if think_start == Some(token.token) {
                        active.in_thinking = true;
                    } else if think_end == Some(token.token) {
                        active.in_thinking = false;
                    }
                }
            }
        }
        // Single relaxed atomic check: zero extra syncs, D2H readbacks, or allocations when
        // no live-tap subscriber is connected.
        let tap_active = kind.is_text_forward()
            && self.tap_geometry.is_some()
            && self.tap_hub.is_active();
        if tap_active
            && let Some(exec) = executor
            && let Some(tap_geom) = self.tap_geometry.clone()
        {
            self.emit_live_taps_for_step(
                exec,
                &tap_geom,
                &measured_step,
                &completion,
                &generated,
            )?;
        }
        enum GuardAction {
            Inject {
                tokens: Vec<u32>,
                trim_utf8_tail: bool,
            },
            Mask(Option<Vec<i32>>),
        }
        struct GuardTransition {
            slot: usize,
            handle: RequestHandle,
            exact_len: usize,
            emitted: u32,
            remaining: u32,
            action: GuardAction,
        }
        let burst_geometry = |live: &crate::scheduler::LiveRequest,
                              slot: usize,
                              kept_in_burst: usize,
                              max_new_tokens: u32| {
            let skipped = burst_counts[slot].saturating_sub(kept_in_burst as u32);
            let emitted = live.generated_tokens.saturating_sub(skipped);
            let remaining = max_new_tokens.saturating_sub(emitted);
            let exact_len = live.prompt_tokens + emitted as usize;
            (skipped, emitted, remaining, exact_len)
        };
        let mut stopped = Vec::new();
        let mut checkpoint_parks: Vec<(usize, RequestHandle, OneShotPark)> = Vec::new();
        let mut guard_transitions: Vec<GuardTransition> = Vec::new();
        let can_toggle_in_place = self.can_toggle_grammar_in_place;
        let mut positions = [0usize; crate::execution::REQUEST_LANES];
        let mut async_committed_gen = [0u64; crate::execution::REQUEST_LANES];
        let mut async_committed_tokens: [crate::grammar_delivery::CommittedTokens;
            crate::execution::REQUEST_LANES] =
            std::array::from_fn(|_| crate::grammar_delivery::CommittedTokens::default());
        let mut async_committed_mask = 0u64;
        let mut guard_parked_mask = 0u64;
        for token in generated {
            let slot = token.request.slot as usize;
            let position = positions[slot];
            positions[slot] += 1;
            if (guard_parked_mask & (1u64 << slot)) != 0
                || stopped.contains(&token.request)
                || checkpoint_parks.iter().any(|(_, h, _)| *h == token.request)
                || guard_transitions.iter().any(|t| t.handle == token.request)
            {
                continue;
            }
            if let Some(request) = self.active[slot]
                .as_mut()
                .filter(|a| a.request == token.request)
            {
                if request.pending_one_shot_park.is_some() {
                    continue;
                }
                if request.async_grammar {
                    let bit = 1u64 << slot;
                    if async_committed_mask & bit == 0
                        || async_committed_gen[slot] != token.request.generation
                    {
                        async_committed_mask |= bit;
                        async_committed_gen[slot] = token.request.generation;
                        async_committed_tokens[slot].clear();
                    }
                    async_committed_tokens[slot].push(token.token);
                }
                let (live_prompt_tokens, live_generated_tokens, live_reused) = {
                    let live = self.scheduler.request(token.request)?;
                    (
                        live.prompt_tokens,
                        live.generated_tokens,
                        live.reused_prompt_tokens(),
                    )
                };
                let skipped_before = burst_counts[slot].saturating_sub(position as u32);
                let emitted_before = live_generated_tokens.saturating_sub(skipped_before);
                let reused = request.carried.reused_prompt_tokens.unwrap_or(live_reused);
                let was_one_shot_mask = request.incoming.one_shot_mask.take().is_some();
                let prompt_logprobs = request.incoming.prompt.logprobs;
                let vocab = self.config.contract.vocabulary;
                let ctx = qos::TokenContext {
                    token: token.token,
                    eos: &self.config.eos_token_ids,
                    ignore_eos: request.incoming.prompt.ignore_eos,
                    emitted_before,
                    max_new_tokens: request.incoming.prompt.max_new_tokens,
                    prompt_tokens: live_prompt_tokens,
                    max_sequence_tokens: self.config.limits.max_sequence_tokens,
                    reasoning_cut_after: request
                        .incoming
                        .prompt
                        .reasoning_cut
                        .as_ref()
                        .map(|cut| cut.after),
                };
                let refs = qos::AcceptanceRefs {
                    tml_guard: request.incoming.prompt.tml_guard.as_mut(),
                    grammar: request.incoming.prompt.grammar.as_mut(),
                    reasoning: &mut request.reasoning,
                    reasoning_is_guard_only: request.reasoning_is_guard_only,
                    stops: &mut request.stops,
                    text_stops: request.text_stops.as_mut(),
                    held_logprobs: prompt_logprobs.then_some(&mut request.held_logprobs),
                };
                let token_id = token.token;
                let slot_logprobs = completion
                    .logprobs
                    .as_mut()
                    .map(|slots| slots[slot].as_mut_slice());
                let acceptance = qos::evaluate_generated_token(refs, ctx, |terminating_eos| {
                    qos::take_validated_logprob(
                        prompt_logprobs,
                        terminating_eos,
                        slot_logprobs,
                        position,
                        token_id,
                        vocab,
                    )
                });
                let (stop, terminating_eos) = match acceptance {
                    qos::TokenAcceptance::TmlInjected {
                        injected,
                        emit,
                        stop_matched,
                        accepted_billable,
                        emitted,
                        next_remaining,
                        exact_len,
                        budget_after,
                    } => {
                        if position == 0 {
                            request.incoming.record.tokens_committed(completed_at_ns);
                        }
                        request.incoming.observe_token(injected, reused);
                        request.last_token = Some(injected);
                        if let Some(dec) = request.reasoning.as_ref() {
                            request.loop_in_thinking = dec.reasoning_open();
                        } else if request.reasoning_is_guard_only {
                            request.reasoning_is_guard_only = false;
                            request.loop_in_thinking = false;
                            request.loop_guard = None;
                        } else if self.think_delimiters.0 == Some(injected) {
                            request.loop_in_thinking = true;
                        } else if self.think_delimiters.1 == Some(injected) {
                            request.loop_in_thinking = false;
                        }
                        let before = request.incoming.publications.get();
                        emit_stop_output(&request.incoming, emit);
                        if let Some(q) = &request.incoming.qos {
                            qos::add_scope_charge(&mut qos_charges, &q.grant, accepted_billable);
                        }
                        request.incoming.record_generated(completed_at_ns);
                        if request.incoming.publications.get() != before {
                            self.scheduler
                                .advance_to(super::observation::monotonic_ns())?;
                            self.scheduler
                                .published_output(token.request, completion.fence)?;
                        }
                        if stop_matched {
                            let prompt_tokens = request
                                .carried
                                .prompt_tokens
                                .unwrap_or(live_prompt_tokens);
                            let generated_tokens = request.carried.generated_tokens + emitted + 1;
                            request.incoming.emit_finished_with(
                                GenerationEvent::Finished {
                                    prompt_tokens,
                                    generated_tokens,
                                    reused_prompt_tokens: reused,
                                    reason: "stop",
                                    termination: crate::output::Termination::UserStop,
                                    stop_sequence: request
                                        .text_stops
                                        .as_ref()
                                        .and_then(|s| s.matched().map(str::to_owned)),
                                },
                                super::metrics::CompletedRequest {
                                    prompt_tokens,
                                    reused_prompt_tokens: reused,
                                    generated_tokens,
                                },
                            );
                            stopped.push(token.request);
                        } else {
                            if budget_after > 0 {
                                request.incoming.prompt.reasoning_cut = None;
                                request.reasoning = None;
                                request.reasoning_is_guard_only = false;
                                request.loop_in_thinking = false;
                                request.loop_guard = None;
                            }
                            guard_transitions.push(GuardTransition {
                                slot,
                                handle: token.request,
                                exact_len,
                                emitted: emitted + 1,
                                remaining: next_remaining,
                                action: GuardAction::Inject {
                                    tokens: vec![injected],
                                    trim_utf8_tail: false,
                                },
                            });
                            guard_parked_mask |= 1u64 << slot;
                        }
                        continue;
                    }
                    qos::TokenAcceptance::TmlMaskRollback {
                        mask,
                        emitted,
                        remaining,
                        exact_len,
                    } => {
                        guard_transitions.push(GuardTransition {
                            slot,
                            handle: token.request,
                            exact_len,
                            emitted,
                            remaining,
                            action: GuardAction::Mask(Some(mask)),
                        });
                        guard_parked_mask |= 1u64 << slot;
                        continue;
                    }
                    qos::TokenAcceptance::TmlFinished {
                        emit,
                        user_stop,
                        accepted_billable,
                        emitted,
                        default_reason,
                        default_termination,
                    } => {
                        emit_stop_output(&request.incoming, emit);
                        if let Some(q) = &request.incoming.qos {
                            qos::add_scope_charge(&mut qos_charges, &q.grant, accepted_billable);
                        }
                        let (reason, termination) = if user_stop {
                            ("stop", crate::output::Termination::UserStop)
                        } else {
                            (default_reason, default_termination)
                        };
                        let prompt_tokens = request
                            .carried
                            .prompt_tokens
                            .unwrap_or(live_prompt_tokens);
                        let generated_tokens = request.carried.generated_tokens + emitted;
                        request.incoming.emit_finished_with(
                            GenerationEvent::Finished {
                                prompt_tokens,
                                generated_tokens,
                                reused_prompt_tokens: reused,
                                reason,
                                termination,
                                stop_sequence: request
                                    .text_stops
                                    .as_ref()
                                    .and_then(|s| s.matched().map(str::to_owned)),
                            },
                            super::metrics::CompletedRequest {
                                prompt_tokens,
                                reused_prompt_tokens: reused,
                                generated_tokens,
                            },
                        );
                        stopped.push(token.request);
                        continue;
                    }
                    qos::TokenAcceptance::Failed { error, observed } => {
                        if let Some(observed_token) = observed {
                            request.incoming.observe_token(observed_token, reused);
                            request.last_token = Some(observed_token);
                        }
                        request.incoming.fail(error);
                        stopped.push(token.request);
                        continue;
                    }
                    qos::TokenAcceptance::Accepted {
                        emit,
                        stop_matched,
                        accepted_billable,
                        terminating_eos,
                        grammar_mask_updated,
                    } => {
                        // A step that commits several tokens for one request, such as a
                        // speculative round, adds one inter-token interval.
                        if position == 0 {
                            request.incoming.record.tokens_committed(completed_at_ns);
                        }
                        request.incoming.observe_token(token.token, reused);
                        request.last_token = Some(token.token);
                        if grammar_mask_updated {
                            self.admissions[slot].as_mut().unwrap().grammar_updated(
                                request.incoming.prompt.grammar.as_ref().unwrap().mask(),
                            );
                        }
                        let before = request.incoming.publications.get();
                        emit_stop_output(&request.incoming, emit);
                        if let Some(q) = &request.incoming.qos {
                            qos::add_scope_charge(&mut qos_charges, &q.grant, accepted_billable);
                        }
                        // Only count a token after reasoning, grammar, logprob, and output checks accept it.
                        request.incoming.record_generated(completed_at_ns);
                        if request.incoming.publications.get() != before {
                            self.scheduler
                                .advance_to(super::observation::monotonic_ns())?;
                            self.scheduler
                                .published_output(token.request, completion.fence)?;
                        }
                        (stop_matched, terminating_eos)
                    }
                };
                let in_thinking = if let Some(dec) = request.reasoning.as_ref() {
                    let open = dec.reasoning_open();
                    request.loop_in_thinking = open;
                    open
                } else if request.reasoning_is_guard_only {
                    request.reasoning_is_guard_only = false;
                    request.loop_in_thinking = false;
                    request.loop_guard = None;
                    false
                } else {
                    if self.think_delimiters.0 == Some(token.token) {
                        request.loop_in_thinking = true;
                    } else if self.think_delimiters.1 == Some(token.token) {
                        request.loop_in_thinking = false;
                    }
                    request.loop_in_thinking
                };
                if !stop
                    && !terminating_eos
                    && request
                        .loop_guard
                        .as_mut()
                        .is_some_and(|g| g.observe(token.token, in_thinking))
                {
                    let _ = self.scheduler.disable_copy_for_request(token.request);
                    let mode = request.incoming.prompt.thinking_loop_guard;
                    let can_close = mode.is_close()
                        && !request.incoming.prompt.thinking_loop_close.is_empty()
                        && !request.async_grammar
                        && request.incoming.prompt.grammar.is_none()
                        && !request.incoming.cancelled.load(Ordering::Acquire);
                    if can_close {
                        let (live_error, _skipped, emitted, remaining_pass, exact_len) = {
                            let live = self.scheduler.request(token.request)?;
                            let (skipped, emitted, remaining_pass, exact_len) = burst_geometry(
                                live,
                                slot,
                                positions[slot],
                                request.incoming.prompt.max_new_tokens,
                            );
                            (live.error_code, skipped, emitted, remaining_pass, exact_len)
                        };
                        let close_tokens = request.incoming.prompt.thinking_loop_close.clone();
                        let budget_after = request
                            .incoming
                            .prompt
                            .reasoning_cut
                            .as_ref()
                            .map_or(0, |cut| cut.after);
                        let total_remaining = remaining_pass.saturating_add(budget_after);
                        if live_error.is_none()
                            && total_remaining > close_tokens.len() as u32
                            && exact_len + close_tokens.len()
                                < self.config.limits.max_sequence_tokens
                        {
                            request.incoming.prompt.reasoning_cut = None;
                            request.reasoning = None;
                            request.reasoning_is_guard_only = false;
                            let publications_before = request.incoming.publications.get();
                            let mut injected = Vec::with_capacity(close_tokens.len());
                            let mut stop_on_close = false;
                            let mut failed_on_close = false;
                            for ct in close_tokens {
                                if let Some(guard) = &mut request.incoming.prompt.tml_guard {
                                    guard.advance_injected(ct);
                                }
                                request.incoming.observe_token(ct, reused);
                                request.last_token = Some(ct);
                                request.incoming.record.forced_tokens += 1;
                                match request.emit_output_billable(
                                    ct,
                                    &self.config.eos_token_ids,
                                    None,
                                    false,
                                ) {
                                    Ok((matched, flushed)) => {
                                        if let Some(q) = &request.incoming.qos {
                                            qos::add_scope_charge(
                                                &mut qos_charges,
                                                &q.grant,
                                                flushed,
                                            );
                                        }
                                        injected.push(ct);
                                        if matched {
                                            stop_on_close = true;
                                            break;
                                        }
                                    }
                                    Err(error) => {
                                        request.incoming.fail(error);
                                        failed_on_close = true;
                                        break;
                                    }
                                }
                            }
                            if failed_on_close {
                                stopped.push(token.request);
                                guard_parked_mask |= 1u64 << slot;
                                continue;
                            }
                            if request.incoming.publications.get() != publications_before {
                                self.scheduler
                                    .advance_to(super::observation::monotonic_ns())?;
                                self.scheduler
                                    .published_output(token.request, completion.fence)?;
                            }
                            if !injected.is_empty() {
                                request.incoming.record_generated(completed_at_ns);
                            }
                            request.in_thinking = false;
                            request.loop_in_thinking = false;
                            self.metrics
                                .thinking_loop_guard_closes
                                .fetch_add(1, Ordering::Relaxed);
                            self.metrics.progress(0, injected.len(), 0, 0, 0, 0);
                            guard_parked_mask |= 1u64 << slot;
                            if stop_on_close {
                                let prompt_tokens = request
                                    .carried
                                    .prompt_tokens
                                    .unwrap_or(live_prompt_tokens);
                                let generated_tokens = request.carried.generated_tokens
                                    + emitted
                                    + injected.len() as u32;
                                request.incoming.emit_finished_with(
                                    GenerationEvent::Finished {
                                        prompt_tokens,
                                        generated_tokens,
                                        reused_prompt_tokens: reused,
                                        reason: "stop",
                                        termination: crate::output::Termination::UserStop,
                                        stop_sequence: request
                                            .text_stops
                                            .as_ref()
                                            .and_then(|s| s.matched().map(str::to_owned)),
                                    },
                                    super::metrics::CompletedRequest {
                                        prompt_tokens,
                                        reused_prompt_tokens: reused,
                                        generated_tokens,
                                    },
                                );
                                stopped.push(token.request);
                            } else {
                                let injected_len = injected.len() as u32;
                                guard_transitions.push(GuardTransition {
                                    slot,
                                    handle: token.request,
                                    exact_len,
                                    emitted: emitted + injected_len,
                                    remaining: total_remaining.saturating_sub(injected_len),
                                    action: GuardAction::Inject {
                                        tokens: injected,
                                        trim_utf8_tail: true,
                                    },
                                });
                            }
                            continue;
                        } else {
                            if request.reasoning_is_guard_only {
                                request.reasoning = None;
                                request.reasoning_is_guard_only = false;
                            }
                            self.metrics
                                .thinking_loop_guard_dampens
                                .fetch_add(1, Ordering::Relaxed);
                        }
                    } else {
                        if request.reasoning_is_guard_only {
                            request.reasoning = None;
                            request.reasoning_is_guard_only = false;
                        }
                        self.metrics
                            .thinking_loop_guard_dampens
                            .fetch_add(1, Ordering::Relaxed);
                    }
                }
                if !stop && was_one_shot_mask && !terminating_eos {
                    let live = self.scheduler.request(token.request)?;
                    let (skipped, emitted, remaining, exact_len) = burst_geometry(
                        live,
                        slot,
                        positions[slot],
                        request.incoming.prompt.max_new_tokens,
                    );
                    let skip_clear = live.error_code.is_some()
                        || live.preempted()
                        || matches!(live.phase, RequestPhase::Finishing);
                    if !skip_clear
                        && remaining > 0
                        && exact_len < self.config.limits.max_sequence_tokens
                    {
                        match decide_one_shot_clear(live, skipped, can_toggle_in_place) {
                            qos::OneShotTransitionAction::ToggleInPlace => {
                                self.scheduler
                                    .set_grammar_constrained(token.request, false)?;
                                self.admissions[slot]
                                    .as_mut()
                                    .unwrap()
                                    .set_grammar(crate::model::AdmissionGrammar::Disabled);
                            }
                            qos::OneShotTransitionAction::CheckpointPark => {
                                checkpoint_parks.push((
                                    slot,
                                    token.request,
                                    OneShotPark {
                                        exact_len,
                                        emitted,
                                        remaining,
                                    },
                                ));
                            }
                            qos::OneShotTransitionAction::Rollback => {
                                guard_transitions.push(GuardTransition {
                                    slot,
                                    handle: token.request,
                                    exact_len,
                                    emitted,
                                    remaining,
                                    action: GuardAction::Mask(None),
                                });
                                guard_parked_mask |= 1u64 << slot;
                            }
                        }
                    }
                }
                if stop {
                    let live = self.scheduler.request(token.request)?;
                    let skipped = burst_counts[slot].saturating_sub(positions[slot] as u32);
                    let prompt_tokens =
                        request.carried.prompt_tokens.unwrap_or(live.prompt_tokens);
                    let generated_tokens = request.carried.generated_tokens
                        + live.generated_tokens.saturating_sub(skipped);
                    let reused_prompt_tokens = request
                        .carried
                        .reused_prompt_tokens
                        .unwrap_or(live.reused_prompt_tokens());
                    request.incoming.emit_finished_with(
                        GenerationEvent::Finished {
                            prompt_tokens,
                            generated_tokens,
                            reused_prompt_tokens,
                            reason: "stop",
                            termination: crate::output::Termination::UserStop,
                            stop_sequence: request
                                .text_stops
                                .as_ref()
                                .and_then(|s| s.matched().map(str::to_owned)),
                        },
                        super::metrics::CompletedRequest {
                            prompt_tokens,
                            reused_prompt_tokens,
                            generated_tokens,
                        },
                    );
                    stopped.push(token.request);
                }
            }
        }
        if let Some(controller) = &self.grammar_delivery {
            let mut mask = async_committed_mask & !guard_parked_mask;
            while mask != 0 {
                let slot = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let generation = async_committed_gen[slot];
                if !stopped
                    .iter()
                    .any(|h| h.slot as usize == slot && h.generation == generation)
                {
                    let tokens = std::mem::take(&mut async_committed_tokens[slot]);
                    let _ =
                        controller.confirm_committed(slot, generation, completion.fence.0, tokens);
                }
            }
        }
        self.retire_with_refill(&stopped, defer_refill)?;
        for (slot, handle, park) in checkpoint_parks {
            self.scheduler.finish_for_park(handle)?;
            self.active[slot].as_mut().unwrap().pending_one_shot_park = Some(park);
        }
        for transition in guard_transitions {
            let live = self.scheduler.request(transition.handle)?;
            let prompt_tokens = live.prompt_tokens;
            let mut tokens = live.tokens()[..transition.exact_len].to_vec();
            let one_shot_mask = match transition.action {
                GuardAction::Inject {
                    tokens: injected_tokens,
                    trim_utf8_tail,
                } => {
                    if trim_utf8_tail && !injected_tokens.is_empty() {
                        trim_incomplete_utf8_tail(&self.frontend, &mut tokens, prompt_tokens);
                    }
                    tokens.extend(injected_tokens);
                    None
                }
                GuardAction::Mask(mask) => mask,
            };
            self.park_with_tokens_and_mask_inner(
                transition.slot,
                tokens,
                transition.emitted,
                transition.remaining,
                false,
                one_shot_mask,
                defer_refill,
            )?;
        }
        if let Some(qos_state) = self.qos.as_mut() {
            let completed = self.scheduler.completed();
            for entry in &mut qos_state.retiring {
                if entry.through <= completed {
                    let flushed = entry.flush_on_retire();
                    qos::add_scope_charge(&mut qos_charges, &entry.grant, flushed);
                }
            }
            for (grant, tokens) in qos_charges {
                qos_state.table.accepted(&grant, tokens, now);
            }
            qos_state.prune_retired(completed, self.grammar_delivery.as_ref());
        }
        if self.qos.is_some() {
            self.apply_qos_gate_with_refill(now, true)?;
        }
        Ok(())
    }

    fn publish(&mut self) -> Result<bool> {
        self.publish_at(std::time::Instant::now())
    }

    fn publish_at(&mut self, now: std::time::Instant) -> Result<bool> {
        self.scheduler
            .advance_to(super::observation::monotonic_ns())?;
        let defer_refill = self.qos.is_some();
        let mut deferred_refill = false;
        let mut progress = false;
        let mut qos_charges: Vec<(crate::qos::Grant, usize)> = Vec::new();
        for slot in 0..self.active.len() {
            if let Some(active) = &mut self.active[slot] {
                if self
                    .scheduler
                    .request(active.request)?
                    .conditioned_window_ready()
                {
                    let old_handle = active.request;
                    let next_handle = self.scheduler.resume_conditioned_window(old_handle)?;
                    active.request = next_handle;
                    active.last_sampling_fence = None;
                    self.admissions[slot]
                        .as_mut()
                        .ok_or("conditioned window lacks admission")?
                        .handle = next_handle;
                    if active.async_grammar {
                        let rekey_result = match &self.grammar_delivery {
                            Some(controller) => controller.rekey_slot(
                                slot,
                                old_handle.generation,
                                next_handle.generation,
                            ),
                            None => Err(Error::execution(
                                ExecutionError::State,
                                "async grammar controller missing during conditioned-window resume",
                            )),
                        };
                        if let Err(error) = rekey_result {
                            active.async_grammar = false;
                            active.incoming.fail(error);
                            if defer_refill {
                                self.scheduler.cancel_deferred_refill(next_handle)?;
                                deferred_refill = true;
                            } else {
                                self.scheduler.cancel(next_handle)?;
                            }
                            self.clear_active_slot(slot);
                            progress = true;
                            continue;
                        }
                    }
                    progress = true;
                }
            }
            if let Some(request) = &mut self.active[slot] {
                let live = self.scheduler.request(request.request)?;
                if live.phase == RequestPhase::Finishing
                    && live.last_use() <= self.scheduler.completed()
                    && let Some(park) = request.pending_one_shot_park.take()
                {
                    if let Some(error) = live.error_code {
                        let handle = request.request;
                        request
                            .incoming
                            .fail(ExecutionError::Device { code: error }.into());
                        if defer_refill {
                            self.scheduler.finish_deferred_refill(handle)?;
                            deferred_refill = true;
                        } else {
                            self.scheduler.finish(handle)?;
                        }
                        self.clear_active_slot(slot);
                    } else {
                        let tokens = live.tokens()[..park.exact_len].to_vec();
                        self.park_with_tokens_with_refill(
                            slot,
                            tokens,
                            park.emitted,
                            park.remaining,
                            true,
                            defer_refill,
                        )?;
                        deferred_refill |= defer_refill;
                    }
                    progress = true;
                    continue;
                }
            }
            if self.park_if_preempted_with_refill(slot, defer_refill)? {
                deferred_refill |= defer_refill;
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
                            if request.async_grammar {
                                request.async_grammar = false;
                                match reclaim_async_grammar(
                                    self.grammar_delivery.as_ref(),
                                    slot,
                                    request.request.generation,
                                ) {
                                    Ok(grammar) => {
                                        request.incoming.prompt.grammar = Some(grammar);
                                    }
                                    Err(error) => {
                                        let handle = request.request;
                                        request.incoming.fail(error);
                                        if defer_refill {
                                            self.scheduler.cancel_deferred_refill(handle)?;
                                            deferred_refill = true;
                                        } else {
                                            self.scheduler.cancel(handle)?;
                                        }
                                        self.clear_active_slot(slot);
                                        progress = true;
                                        continue;
                                    }
                                }
                            }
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
                                    if defer_refill {
                                        self.scheduler.cancel_deferred_refill(handle)?;
                                        deferred_refill = true;
                                    } else {
                                        self.scheduler.cancel(handle)?;
                                    }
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
                            request.reasoning_is_guard_only = false;
                            request.loop_guard = None;
                            request.loop_in_thinking = false;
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
                                    ) {
                                        Ok((stopped, flushed)) => {
                                            if let Some(q) = &request.incoming.qos {
                                                qos::add_scope_charge(
                                                    &mut qos_charges,
                                                    &q.grant,
                                                    flushed,
                                                );
                                            }
                                            injected.push(token);
                                            if self.think_delimiters.0 == Some(token) {
                                                request.in_thinking = true;
                                                request.loop_in_thinking = true;
                                            } else if self.think_delimiters.1 == Some(token) {
                                                request.in_thinking = false;
                                                request.loop_in_thinking = false;
                                            }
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
                                if !injected.is_empty() {
                                    request.incoming.record_generated(
                                        super::observation::monotonic_ns(),
                                    );
                                }
                            }
                            if !abandon && request.incoming.cancelled.load(Ordering::Acquire) {
                                continue;
                            }
                            if abandon {
                                let handle = request.request;
                                if defer_refill {
                                    self.scheduler.cancel_deferred_refill(handle)?;
                                    deferred_refill = true;
                                } else {
                                    self.scheduler.cancel(handle)?;
                                }
                                self.clear_active_slot(slot);
                                progress = true;
                                continue;
                            }
                            let remaining = cut.after.saturating_sub(injected.len() as u32);
                            if remaining > 0 && !budget_stop {
                                let appended: &[u32] = if forced { &injected } else { &[] };
                                self.park_with_refill(slot, appended, remaining, defer_refill)?;
                                deferred_refill |= defer_refill;
                                progress = true;
                                continue;
                            }
                        }
                        let eos_token = request.last_token.filter(|token| {
                            !request.incoming.prompt.ignore_eos
                                && self.config.eos_token_ids.contains(token)
                        });
                        let user_stop = match qos::flush_stops_billable(
                            &mut request.stops,
                            request.text_stops.as_mut(),
                            request
                                .incoming
                                .prompt
                                .logprobs
                                .then_some(&mut request.held_logprobs),
                            eos_token,
                        ) {
                            Ok((emit, matched, flushed)) => {
                                if let Some(q) = &request.incoming.qos {
                                    qos::add_scope_charge(&mut qos_charges, &q.grant, flushed);
                                }
                                emit_stop_output(&request.incoming, emit);
                                matched
                            }
                            Err(error) => {
                                let handle = request.request;
                                request.incoming.fail(error);
                                if defer_refill {
                                    self.scheduler.cancel_deferred_refill(handle)?;
                                    deferred_refill = true;
                                } else {
                                    self.scheduler.cancel(handle)?;
                                }
                                self.clear_active_slot(slot);
                                progress = true;
                                continue;
                            }
                        } || budget_stop;
                        let prompt_tokens =
                            request.carried.prompt_tokens.unwrap_or(prompt_tokens);
                        let generated_tokens = request.carried.generated_tokens + generated;
                        let reused_prompt_tokens =
                            request.carried.reused_prompt_tokens.unwrap_or(reused);
                        let eos = !request.incoming.prompt.ignore_eos
                            && request
                                .last_token
                                .is_some_and(|token| self.config.eos_token_ids.contains(&token));
                        let prefill_only = request.incoming.prompt.prefill_only;
                        let reason = if prefill_only || user_stop || eos {
                            "stop"
                        } else {
                            "length"
                        };
                        request.incoming.emit_finished_with(
                            GenerationEvent::Finished {
                                prompt_tokens,
                                generated_tokens,
                                reused_prompt_tokens,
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
                            },
                            super::metrics::CompletedRequest {
                                prompt_tokens,
                                reused_prompt_tokens,
                                generated_tokens,
                            },
                        );
                        if user_stop {
                            let handle = request.request;
                            let suppress_idle = request.incoming.prompt.observatory_probe
                                || request.incoming.prompt.observatory_flags.suppress_tap_hub_idle;
                            let finished_pos = (prompt_tokens + generated_tokens as usize) as i32;
                            if defer_refill {
                                self.scheduler.cancel_deferred_refill(handle)?;
                                deferred_refill = true;
                            } else {
                                self.scheduler.cancel(handle)?;
                            }
                            self.clear_active_slot(slot);
                            if !suppress_idle {
                                self.maybe_emit_tap_idle(finished_pos);
                            }
                            progress = true;
                            continue;
                        }
                    }
                    let handle = request.request;
                    let suppress_idle = request.incoming.prompt.observatory_probe
                        || request.incoming.prompt.observatory_flags.suppress_tap_hub_idle;
                    let finished_pos = (request.carried.prompt_tokens.unwrap_or(prompt_tokens)
                        + request.carried.generated_tokens as usize
                        + generated as usize) as i32;
                    if defer_refill {
                        self.scheduler.finish_deferred_refill(handle)?;
                        deferred_refill = true;
                    } else {
                        self.scheduler.finish(handle)?;
                    }
                    self.clear_active_slot(slot);
                    if !suppress_idle {
                        self.maybe_emit_tap_idle(finished_pos);
                    }
                    progress = true;
                }
            }
        }
        let mut qos_refresh = progress;
        if let Some(qos_state) = self.qos.as_mut() {
            let completed = self.scheduler.completed();
            let before_retiring = qos_state.retiring.len();
            for entry in &mut qos_state.retiring {
                if entry.through <= completed {
                    let flushed = entry.flush_on_retire();
                    qos::add_scope_charge(&mut qos_charges, &entry.grant, flushed);
                }
            }
            if !qos_charges.is_empty() {
                qos_refresh = true;
            }
            for (grant, tokens) in qos_charges {
                qos_state.table.accepted(&grant, tokens, now);
            }
            qos_state.prune_retired(completed, self.grammar_delivery.as_ref());
            if qos_state.retiring.len() != before_retiring {
                qos_refresh = true;
            }
        }
        if (qos_refresh || deferred_refill) && self.qos.is_some() {
            self.apply_qos_gate_with_refill(now, deferred_refill)?;
        }
        Ok(progress)
    }

    /// Parks a preempted request once its terminal checkpoint is published: its history
    /// becomes the prompt, its output limit drops by what it generated, and its output
    /// state and counters carry over to the next admission.
    fn park_if_preempted_with_refill(&mut self, slot: usize, defer_refill: bool) -> Result<bool> {
        let Some(active) = self.active[slot].as_ref() else {
            return Ok(false);
        };
        if active.pending_one_shot_park.is_some() {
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
        let active = self.active[slot].as_mut().unwrap();
        let remaining = active.incoming.prompt.max_new_tokens - live.generated_tokens;
        active.incoming.record.preemptions += 1;
        self.park_with_refill(slot, &[], remaining, defer_refill)?;
        Ok(true)
    }

    #[cfg(test)]
    fn park(&mut self, slot: usize, appended: &[u32], remaining: u32) -> Result<()> {
        self.park_with_refill(slot, appended, remaining, false)
    }

    fn park_with_refill(
        &mut self,
        slot: usize,
        appended: &[u32],
        remaining: u32,
        defer_refill: bool,
    ) -> Result<()> {
        let handle = self.active[slot].as_ref().unwrap().request;
        let live = self.scheduler.request(handle)?;
        let mut tokens = live.tokens().to_vec();
        if !appended.is_empty() {
            trim_incomplete_utf8_tail(&self.frontend, &mut tokens, live.prompt_tokens);
        }
        tokens.extend_from_slice(appended);
        let generated = live.generated_tokens;
        self.park_with_tokens_with_refill(slot, tokens, generated, remaining, true, defer_refill)
    }

    #[cfg(test)]
    fn park_with_tokens(
        &mut self,
        slot: usize,
        tokens: Vec<u32>,
        generated: u32,
        remaining: u32,
        publish_terminal: bool,
    ) -> Result<()> {
        self.park_with_tokens_with_refill(slot, tokens, generated, remaining, publish_terminal, false)
    }

    fn park_with_tokens_with_refill(
        &mut self,
        slot: usize,
        tokens: Vec<u32>,
        generated: u32,
        remaining: u32,
        publish_terminal: bool,
        defer_refill: bool,
    ) -> Result<()> {
        self.park_with_tokens_and_mask_inner(
            slot,
            tokens,
            generated,
            remaining,
            publish_terminal,
            None,
            defer_refill,
        )
    }

    #[cfg(test)]
    fn park_with_tokens_and_mask(
        &mut self,
        slot: usize,
        tokens: Vec<u32>,
        generated: u32,
        remaining: u32,
        publish_terminal: bool,
        one_shot_mask: Option<Vec<i32>>,
    ) -> Result<()> {
        self.park_with_tokens_and_mask_inner(
            slot,
            tokens,
            generated,
            remaining,
            publish_terminal,
            one_shot_mask,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn park_with_tokens_and_mask_inner(
        &mut self,
        slot: usize,
        tokens: Vec<u32>,
        generated: u32,
        remaining: u32,
        publish_terminal: bool,
        one_shot_mask: Option<Vec<i32>>,
        defer_refill: bool,
    ) -> Result<()> {
        let handle = self.active[slot].as_ref().unwrap().request;
        let live = self.scheduler.request(handle)?;
        let (prompt_tokens, reused) = (live.prompt_tokens, live.reused_prompt_tokens());
        let checkpoint_accounting = live.checkpoint_accounting();
        let live_last_output_ns = live.accounting().last_output_ns;
        let preempted = live.preempted();
        let retiring_entry = if publish_terminal {
            if defer_refill {
                self.scheduler.finish_deferred_refill(handle)?;
            } else {
                self.scheduler.finish(handle)?;
            }
            None
        } else {
            let entry = self.active(handle).and_then(|active| {
                let seq = active.incoming.qos.as_ref()?.enqueue_seq;
                let last_use = self.scheduler.request(handle).ok()?.last_use();
                (last_use > self.scheduler.completed()).then_some((seq, last_use))
            });
            self.record_non_charging_retiring_qos(handle)?;
            if defer_refill {
                self.scheduler.cancel_deferred_refill(handle)?;
            } else {
                self.scheduler.cancel(handle)?;
            }
            entry
        };
        let mut reclaimed_grammar: Option<crate::grammar::RequestGrammar> = None;
        if let Some(active) = self.active[slot].as_mut()
            && active.async_grammar
        {
            active.async_grammar = false;
            match reclaim_async_grammar(
                self.grammar_delivery.as_ref(),
                slot,
                handle.generation,
            ) {
                Ok(grammar) => reclaimed_grammar = Some(grammar),
                Err(error) => {
                    let active = self.clear_active_slot(slot).unwrap();
                    active.incoming.fail(error);
                    return Ok(());
                }
            }
        }
        let active = self.clear_active_slot(slot).unwrap();
        if let Some((seq, through)) = retiring_entry
            && let Some(qos_state) = self.qos.as_mut()
        {
            qos_state.retiring_parked.push((seq, through));
        }
        let last_output_ns = live_last_output_ns
            .into_iter()
            .chain(active.carried.last_output_ns)
            .max();
        let mut incoming = active.incoming;
        if let Some(grammar) = reclaimed_grammar {
            incoming.prompt.grammar = Some(grammar);
        }
        crate::model::prompt_metadata(&mut incoming.prompt.data)
            .extend_text(incoming.prompt.tokens.len(), tokens.len())?;
        incoming.prompt.tokens = tokens;
        incoming.prompt.max_new_tokens = remaining;
        incoming.one_shot_mask = one_shot_mask;
        incoming.readmitted = true;
        // A request parked before committing any token has not started output
        // yet, so its wait through the park and readmission is queue time.
        if incoming.record.times.first_token_ns.is_none() {
            incoming.record.times.first_scheduled_ns = None;
        }
        incoming.blocked = None;
        incoming.fanout_leader = None;
        incoming.clear_pool_lookup();
        incoming.restore_wait = RestoreWait::default();
        self.begin_pool_lookups(std::slice::from_mut(&mut incoming));
        let seed = active.carried.seed.unwrap_or(incoming.prompt.sampling.seed);
        let generated_tokens = active.carried.generated_tokens + generated;
        incoming.prompt.sampling.seed = continuation_seed(seed, generated_tokens);
        // A KV-page preemption marks the parked request in the swapped subset.
        let parked = Parked {
            parked: Some(self.metrics.park_request(preempted)),
            checkpoint_accounting,
            last_token: active.last_token,
            stops: active.stops,
            text_stops: active.text_stops,
            held_logprobs: active.held_logprobs,
            reasoning: active.reasoning,
            reasoning_is_guard_only: active.reasoning_is_guard_only,
            in_thinking: active.in_thinking,
            loop_guard: active.loop_guard,
            loop_in_thinking: active.loop_in_thinking,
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

    fn maybe_emit_tap_idle(&self, finished_pos: i32) {
        if self.tap_hub.is_active()
            && !self
                .active
                .iter()
                .flatten()
                .any(|a| !a.incoming.prompt.observatory_probe)
            && !self
                .parked
                .iter()
                .any(|(inc, _)| !inc.prompt.observatory_probe)
        {
            self.tap_hub.emit_idle(finished_pos);
        }
    }

    fn emit_live_taps_for_step<E: RuntimeExecutor>(
        &mut self,
        executor: &mut E,
        tap_geom: &super::observatory::TapBufferGeometry,
        step: &crate::scheduler::ScheduledStep,
        completion: &crate::execution::FrameCompletion,
        generated: &[crate::scheduler::GeneratedToken],
    ) -> Result<()> {
        let seq_bytes = executor.read_rank0_buffer("obs_tap_written_seq", 0, 8)?;
        let has_valid_tap = seq_bytes.len() == 8
            && i64::from_le_bytes(seq_bytes[0..8].try_into().unwrap())
                == completion.fence.0 as i64;
        let row_bytes = tap_geom.row_bytes();
        for (row, lane) in step.lanes.iter().enumerate() {
            if row >= tap_geom.request_capacity {
                break;
            }
            let slot = lane.request.slot as usize;
            let record = &completion.records[slot];
            if !matches!(record.status, 1 | 2) || record.error_code != 0 {
                continue;
            }
            let Some(active) = self.active[slot]
                .as_ref()
                .filter(|a| a.request == lane.request)
            else {
                continue;
            };
            let is_probe = active.incoming.prompt.observatory_probe;
            let suppress_prefill = active.incoming.prompt.observatory_flags.suppress_tap_hub_prefill;
            let has_recorder = active.incoming.prompt.tap_recorder.is_some();
            if is_probe && !has_recorder {
                continue;
            }
            let bf16 = if has_valid_tap {
                let raw =
                    executor.read_rank0_buffer("obs_tap_buf", row * row_bytes, row_bytes)?;
                (raw.len() == row_bytes).then_some(raw)
            } else {
                None
            };
            let step_tokens: Vec<u32> = generated
                .iter()
                .filter(|t| t.request == lane.request)
                .map(|t| t.token)
                .collect();
            let eff_temp = active.incoming.prompt.sampling.temperature;
            let in_thinking = active.in_thinking;
            let lane_kind = step.lane_kind(row);
            if lane_kind.is_prefill() {
                let start_pos = lane.start_position as usize;
                let end_pos = (record.consumed_tokens.max(0) as usize)
                    .min(active.incoming.prompt.tokens.len());
                if end_pos > start_pos && !is_probe && !suppress_prefill {
                    let chunk_ids: Vec<i32> = active.incoming.prompt.tokens[start_pos..end_pos]
                        .iter()
                        .map(|&t| t as i32)
                        .collect();
                    self.tap_hub.emit_tokens(
                        super::observatory::TapPhase::Prefill,
                        start_pos as i32,
                        &chunk_ids,
                    );
                }
                if step_tokens.is_empty() {
                    if !is_probe
                        && !suppress_prefill
                        && let Some(ref tap_bytes) = bf16
                    {
                        let last_pos = end_pos.saturating_sub(1);
                        let last_tok = active
                            .incoming
                            .prompt
                            .tokens
                            .get(last_pos)
                            .copied()
                            .map_or(-1, |t| t as i32);
                        let reserved = super::observatory::pack_tap_meta(
                            eff_temp,
                            in_thinking,
                            0.0,
                        );
                        self.tap_hub.emit_tap_bf16(
                            super::observatory::TapPhase::Prefill,
                            tap_geom.num_taps as u16,
                            tap_geom.hidden_dim as u16,
                            last_tok,
                            last_pos as i32,
                            0,
                            0,
                            reserved,
                            tap_bytes,
                        );
                    }
                    continue;
                }
            }
            if !step_tokens.is_empty() {
                if let Some(ref tap_bytes) = bf16
                    && let Some(rec) = &active.incoming.prompt.tap_recorder
                {
                    rec.lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .extend_from_slice(tap_bytes);
                }
                if !is_probe {
                    let start_pos = self
                        .scheduler
                        .request(lane.request)
                        .map(|live| {
                            live.prompt_tokens
                                + live
                                    .generated_tokens
                                    .saturating_sub(step_tokens.len() as u32)
                                    as usize
                        })
                        .unwrap_or(0);
                    let end_pos = start_pos + step_tokens.len() - 1;
                    // Emit ITOK before ITAP with `pos = end_pos` so stream consumers compute
                    // exact per-token positions (`end_pos - (num_tokens - 1 - i)`).
                    let tok_i32: Vec<i32> = step_tokens.iter().map(|&t| t as i32).collect();
                    self.tap_hub.emit_tokens(
                        super::observatory::TapPhase::Decode,
                        end_pos as i32,
                        &tok_i32,
                    );
                    if let Some(ref tap_bytes) = bf16 {
                        let (spec_accepted, spec_width) =
                            if matches!(lane_kind, GraphKind::Speculative | GraphKind::Mixed)
                                && lane.tokens > 1
                            {
                                let w = lane
                                    .tokens
                                    .saturating_sub(1)
                                    .min(u16::MAX as usize) as u16;
                                let a = step_tokens
                                    .len()
                                    .saturating_sub(1)
                                    .min(u16::MAX as usize) as u16;
                                (a, w)
                            } else {
                                (0, 0)
                            };
                        let reserved = super::observatory::pack_tap_meta(
                            eff_temp,
                            in_thinking,
                            0.0,
                        );
                        self.tap_hub.emit_tap_bf16(
                            super::observatory::TapPhase::Decode,
                            tap_geom.num_taps as u16,
                            tap_geom.hidden_dim as u16,
                            step_tokens[0] as i32,
                            start_pos as i32,
                            spec_accepted,
                            spec_width,
                            reserved,
                            tap_bytes,
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[cfg(test)]
    fn retire(&mut self, stopped: &[RequestHandle]) -> Result<()> {
        self.retire_with_refill(stopped, false)
    }

    fn retire_with_refill(&mut self, stopped: &[RequestHandle], defer_refill: bool) -> Result<()> {
        let mut any_emit_idle = false;
        let mut last_pos = 0i32;
        for (index, &handle) in stopped.iter().enumerate() {
            if stopped[..index].contains(&handle) {
                continue;
            }
            self.record_non_charging_retiring_qos(handle)?;
            let slot = handle.slot as usize;
            if let Some(active) = self
                .active
                .get(slot)
                .and_then(Option::as_ref)
                .filter(|a| a.request == handle)
            {
                if !active.incoming.prompt.observatory_probe
                    && !active.incoming.prompt.observatory_flags.suppress_tap_hub_idle
                {
                    any_emit_idle = true;
                    last_pos = (active.incoming.prompt.tokens.len()
                        + active.carried.generated_tokens as usize) as i32;
                }
                if slot < self.untrusted_slot_dirty.len()
                    && (self.untrusted_slot_active[slot]
                        || !active.incoming.prompt.untrusted_spans.is_empty())
                {
                    self.untrusted_slot_dirty[slot] = true;
                    self.any_untrusted_dirty = true;
                }
                if active.async_grammar
                    && let Some(controller) = &self.grammar_delivery
                {
                    controller.unregister_slot(slot, handle.generation);
                }
            }
        }
        let result = cancel_stopped_with_refill(
            stopped,
            &mut self.scheduler,
            &mut self.active,
            &mut self.admissions,
            &mut self.preparing_image,
            defer_refill,
        );
        self.sync_active_vips();
        if result.is_ok() && any_emit_idle {
            self.maybe_emit_tap_idle(last_pos);
        }
        result
    }

    #[cfg(test)]
    fn plan(&mut self) -> Result<(Option<ScheduledPlan>, bool)> {
        self.plan_at(std::time::Instant::now())
    }

    #[cfg(test)]
    fn plan_at(&mut self, now: std::time::Instant) -> Result<(Option<ScheduledPlan>, bool)> {
        if self.retry_late_pool_answers()? {
            return Ok((None, true));
        }
        self.scheduler
            .advance_to(super::observation::monotonic_ns())?;
        Ok((self.plan_with_qos(now, |scheduler| scheduler.plan())?, false))
    }

    fn plan_unified(&mut self) -> Result<(Option<crate::scheduler::UnifiedPlan>, bool)> {
        if self.retry_late_pool_answers()? {
            return Ok((None, true));
        }
        let now_ns = super::observation::monotonic_ns();
        self.scheduler.advance_to(now_ns)?;
        let now = std::time::Instant::now();
        Ok((
            self.plan_with_qos(now, |scheduler| scheduler.plan_unified())?,
            false,
        ))
    }

    fn submit_diffusion<E: RuntimeExecutor>(
        &mut self,
        executor: &mut E,
        plan: &crate::scheduler::DiffusionPlan,
    ) -> Result<bool> {
        self.check_async_transfers()?;
        let now_ns = super::observation::monotonic_ns();
        self.scheduler.advance_to(now_ns)?;
        let omni = self
            .omni
            .as_mut()
            .ok_or("omni diffusion submission requires an omni runtime")?;
        if !executor.can_submit_step(
            plan.step.graph_index,
            plan.step.requires_empty_queue,
            plan.step.blocks_following,
        ) {
            return Ok(false);
        }
        let fence = executor.next_fence()?;
        super::diffusion_runtime::submit_diffusion_plan(
            &mut self.scheduler,
            plan,
            fence,
            self.config,
            &omni.catalog,
            &mut omni.active,
            &mut self.preparing_image,
            self.inputs.as_mut(),
            &mut omni.inputs,
            self.metrics,
            |graph, uploads, requires_empty_queue, blocks_following| {
                executor.submit_step(graph, uploads, requires_empty_queue, blocks_following)
            },
        )?;
        Ok(true)
    }

    fn reserve_and_pack(&mut self, step: &ScheduledPlan, fence: crate::cache::Fence) -> Result<()> {
        self.scheduler.commit(step, fence)?;
        if self.qos.is_some() {
            let mut non_prefill_scopes: Vec<crate::qos::Scope> = Vec::new();
            let mut prefill_scopes: Vec<crate::qos::Scope> = Vec::new();
            for (row, lane) in step.lanes.iter().enumerate() {
                if let Some(active) = self.active[lane.request.slot as usize]
                    .as_mut()
                    .filter(|active| active.request == lane.request && active.incoming.qos.is_some())
                {
                    let live = self.scheduler.request(lane.request)?;
                    if qos::step_lane_samples(step, row, live) {
                        active.last_sampling_fence = Some(fence);
                        let scope = active.incoming.qos.as_ref().unwrap().grant.scope.clone();
                        if step.lane_kind(row).is_prefill() {
                            if !prefill_scopes.contains(&scope) {
                                prefill_scopes.push(scope);
                            }
                        } else if !non_prefill_scopes.contains(&scope) {
                            non_prefill_scopes.push(scope);
                        }
                    }
                }
            }
            let mut prefill_with_decode: Vec<crate::qos::Scope> = Vec::new();
            for scope in &prefill_scopes {
                if non_prefill_scopes.contains(scope) {
                    continue;
                }
                let has_decode_sibling = self.active.iter().flatten().any(|entry| {
                    entry
                        .incoming
                        .qos
                        .as_ref()
                        .is_some_and(|q| q.grant.scope == *scope)
                        && self.scheduler.request(entry.request).is_ok_and(|live| {
                            matches!(live.phase, RequestPhase::Decode | RequestPhase::Resume)
                        })
                });
                if has_decode_sibling {
                    prefill_with_decode.push(scope.clone());
                }
            }
            let qos_state = self.qos.as_mut().unwrap();
            for scope in non_prefill_scopes {
                qos_state.prefill_priority_streak.remove(&scope);
            }
            for scope in prefill_with_decode {
                let count = qos_state.prefill_priority_streak.entry(scope).or_insert(0);
                *count = count.saturating_add(1);
            }
        }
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
        } else if step.kind == GraphKind::AudioEncode {
            let slot = step.lanes[0].request.slot as usize;
            let request = self.active[slot]
                .as_ref()
                .ok_or("missing active audio_encode request")?;
            let audio_slot = self
                .scheduler
                .request(request.request)?
                .audio_slot
                .ok_or("audio_encode request lacks an audio feature slot")?;
            let audio = request
                .incoming
                .prompt
                .data
                .audio_reference
                .as_ref()
                .ok_or("audio_encode request lacks reference audio")?;
            inputs.pack_audio_encode(self.config, request.request, audio_slot, audio)?;
        } else {
            crate::model::pack_inputs(
                inputs,
                self.config,
                &self.scheduler,
                step,
                &self.admissions,
            )?;
        }
        // Stamp after packing so the instant marks a step whose inputs were accepted,
        // including requests driven through reserve_and_pack directly. A failed pack
        // leaves first_scheduled_ns unset.
        let scheduled_ns = super::observation::monotonic_ns();
        for lane in &step.lanes {
            if let Some(active) = self.active[lane.request.slot as usize]
                .as_mut()
                .filter(|a| a.request == lane.request)
            {
                active
                    .incoming
                    .record
                    .times
                    .first_scheduled_ns
                    .get_or_insert(scheduled_ns);
            }
        }
        Ok(())
    }

    fn step_needs_lora(&self, step: &ScheduledStep) -> bool {
        step.lanes.iter().enumerate().any(|(row, lane)| {
            let Some(active) = self
                .active
                .get(lane.request.slot as usize)
                .and_then(Option::as_ref)
                .filter(|a| a.request == lane.request)
            else {
                return false;
            };
            let params = &active.incoming.prompt.core_parameters;
            let param_or_default = |name: &str, fallback: f32| {
                params.get(name).copied().unwrap_or_else(|| {
                    self.config
                        .contract
                        .core_parameter(name)
                        .map_or(fallback, |p| p.default_value)
                })
            };
            let lora_slot = param_or_default("lora_slot", -1.0);
            let lora_scale = param_or_default("lora_scale", 0.0);
            if lora_slot.is_finite()
                && lora_slot >= 0.0
                && lora_scale.is_finite()
                && lora_scale != 0.0
            {
                return true;
            }
            let spans = active.incoming.prompt.untrusted_spans.as_slice();
            if spans.is_empty() {
                return false;
            }
            let span_slot = param_or_default("span_lora_slot", -1.0);
            let span_scale = param_or_default("span_lora_scale", 0.0);
            let span_lora_active = span_slot.is_finite()
                && span_slot >= 0.0
                && span_scale.is_finite()
                && span_scale != 0.0;
            if !span_lora_active {
                return false;
            }
            if !self.lora_span_decode_skip {
                return true;
            }
            let max_span_end = spans
                .iter()
                .map(|s| u64::from(s[1]))
                .max()
                .unwrap_or(0);
            let skip_pure_decode = matches!(
                step.lane_kind(row),
                GraphKind::Decode | GraphKind::Speculative
            ) && lane.start_position >= max_span_end
                && self
                    .scheduler
                    .request(lane.request)
                    .is_ok_and(|live| live.consumed_tokens >= max_span_end);
            !skip_pure_decode
        })
    }

    fn submit<E: RuntimeExecutor>(&mut self, executor: &mut E, step: &ScheduledPlan) -> Result<bool> {
        self.check_async_transfers()?;
        self.scheduler
            .advance_to(super::observation::monotonic_ns())?;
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
        let empty_queue = self.scheduler.plan_requires_empty_queue(step);
        let feedback = self.scheduler.plan_requires_feedback(step);
        // When live taps are actively subscribed, serialize text-forward frames so `obs_tap_buf`
        // cannot be overwritten before `complete_with_executor` reads it. Single relaxed load
        // guarantees zero tax when `subscribers == 0`.
        let tap_active = step.kind.is_text_forward()
            && self.tap_geometry.is_some()
            && self.tap_hub.is_active();
        let executor_feedback = feedback || tap_active;
        if !executor.can_submit_step(graph, empty_queue, executor_feedback)
            || !self
                .scheduler
                .submission_window_available(step.estimated_duration_ns())
        {
            return Ok(false);
        }
        validate_sampling_admissions(step, &self.admissions)?;
        let fence = executor.next_fence()?;
        self.reserve_and_pack(step, fence)?;
        debug_assert_eq!(
            self.scheduler
                .submitted_step(fence)
                .ok()
                .map(|submitted| submitted.requires_feedback),
            Some(feedback),
        );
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
        let submitted_ns = super::observation::monotonic_ns();
        let staged_grammar_hint = if let Some(controller) = &self.grammar_delivery
            && executor.manifest().graphs[graph].grammar_delivery
        {
            let constrained_rows: usize = step
                .lanes
                .iter()
                .enumerate()
                .filter(|(_, lane)| {
                    self.active
                        .get(lane.request.slot as usize)
                        .and_then(Option::as_ref)
                        .is_some_and(|a| a.request == lane.request && a.async_grammar)
                })
                .map(|(row, lane)| async_grammar_lane_rows(step.lane_kind(row), lane.tokens))
                .sum();
            controller.stage_step_hint(fence.0, constrained_rows);
            true
        } else {
            false
        };
        let (untrusted_uploads, untrusted_transitions, untrusted_next_global, untrusted_deferred) =
            if self.any_untrusted_dirty && self.untrusted_span_geometry.is_some() {
                self.prepare_ready_untrusted_uploads()
            } else {
                (Vec::new(), Vec::new(), None, false)
            };
        let any_engram_active = step.kind.is_text_forward()
            && !self.engram_overlays.is_empty()
            && self.engram_overlays.iter().any(|h| h.is_active());
        let engram_step_mask: Vec<bool> = if any_engram_active
            && self
                .engram_overlays
                .iter()
                .any(|h| h.needs_step_provenance())
        {
            let any_lane_spans = step.lanes.iter().any(|lane| {
                self.active
                    .get(lane.request.slot as usize)
                    .and_then(Option::as_ref)
                    .is_some_and(|a| {
                        a.request == lane.request && !a.incoming.prompt.untrusted_spans.is_empty()
                    })
            });
            if any_lane_spans {
                let total_tokens: usize = step.lanes.iter().map(|l| l.tokens).sum();
                let mut mask = Vec::with_capacity(total_tokens);
                for lane in &step.lanes {
                    let spans = self
                        .active
                        .get(lane.request.slot as usize)
                        .and_then(Option::as_ref)
                        .filter(|a| a.request == lane.request)
                        .map(|a| a.incoming.prompt.untrusted_spans.as_slice())
                        .unwrap_or(&[]);
                    if spans.is_empty() {
                        mask.resize(mask.len() + lane.tokens, false);
                    } else {
                        for k in 0..lane.tokens {
                            let pos = (lane.start_position + k as u64) as u32;
                            mask.push(super::overlays::spans_contain(spans, pos));
                        }
                    }
                }
                mask
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };
        let mut registered_engram_step = false;
        if any_engram_active {
            let mask_arc: Option<Arc<[bool]>> = (!engram_step_mask.is_empty())
                .then(|| Arc::from(engram_step_mask.as_slice()));
            for handle in &self.engram_overlays {
                if handle.register_step(fence.0, mask_arc.clone()) {
                    registered_engram_step = true;
                }
            }
        }
        let mut persistent_uploads = untrusted_uploads;
        let next_lora_global_active = if step.kind.is_text_forward() && self.has_lora_global_active
        {
            let needed = self.step_needs_lora(step);
            (self.lora_global_active_gpu != Some(needed)).then_some(needed)
        } else {
            None
        };
        if let Some(active) = next_lora_global_active {
            persistent_uploads.push(crate::execution::OwnedUpload {
                buffer: "lora_global_active".to_owned(),
                offset: 0,
                bytes: i32::from(active).to_le_bytes().to_vec(),
            });
        }
        let sideband = crate::execution::StepSideband {
            persistent_uploads,
            engram_step_mask,
        };
        let submitted = if sideband.is_empty() {
            executor.submit_step(graph, &uploads, empty_queue, executor_feedback)
        } else {
            executor.submit_step_with_sideband(
                graph,
                &uploads,
                empty_queue,
                executor_feedback,
                sideband,
            )
        };
        if registered_engram_step
            && !matches!(submitted, Ok(Some(returned)) if returned == fence)
        {
            for handle in &self.engram_overlays {
                handle.clear_step(fence.0);
            }
        }
        if staged_grammar_hint
            && !matches!(submitted, Ok(Some(returned)) if returned == fence)
            && let Some(controller) = &self.grammar_delivery
        {
            controller.clear_step_hint(fence.0);
        }
        if submitted? != Some(fence) {
            return Err("executor refused a reserved scheduler submission".into());
        }
        if let Some(active) = next_lora_global_active {
            self.lora_global_active_gpu = Some(active);
        }
        if !untrusted_transitions.is_empty() || untrusted_next_global.is_some() {
            self.commit_untrusted_upload_transitions(
                &untrusted_transitions,
                untrusted_next_global,
                untrusted_deferred,
            );
        }
        if step.kind.is_text_forward() {
            for lane in &step.lanes {
                let slot = lane.request.slot as usize;
                if slot < self.slot_last_submitted_fence.len() {
                    self.slot_last_submitted_fence[slot] =
                        self.slot_last_submitted_fence[slot].max(fence.0);
                }
            }
        }
        observe_submission(self.metrics, &self.scheduler, step, executor.outstanding())?;
        if step.kind.is_text_forward()
            || matches!(step.kind, GraphKind::Vision | GraphKind::AudioEncode)
        {
            for lane in &step.lanes {
                if let Some(active) = self.active(lane.request) {
                    active.incoming.record_submission(submitted_ns);
                }
            }
        }
        self.metrics
            .scheduler_trace
            .submitted(submitted_ns, graph, step, feedback);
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
        let poll_stats = store.stats();
        let host_evictions = poll_stats
            .dropped
            .iter()
            .copied()
            .sum::<u64>()
            .saturating_add(poll_stats.expired.iter().copied().sum::<u64>());
        if host_evictions != self.host_eviction_epoch {
            self.host_eviction_epoch = host_evictions;
            self.scheduler.clear_host_restore_hints();
        }
        let estimate_restore_ns = |bytes: u64| -> u64 {
            let rate_bps = if poll_stats.active_inbound_rate.is_finite()
                && poll_stats.active_inbound_rate > 0.0
            {
                poll_stats.active_inbound_rate
            } else if poll_stats.slots_total > poll_stats.intake_slots {
                flare_selene::INITIAL_MEMORY_RATE
            } else {
                flare_selene::INITIAL_STAGED_DISK_RATE
            };
            let transfer_ns = ((bytes as f64 / rate_bps) * 1e9).round() as u64;
            2_000_000u64.saturating_add(transfer_ns)
        };
        let mut progress = !events.is_empty();
        let mut requeued = Vec::new();
        let mut released = false;
        let mut fetched = false;
        for event in events {
            match event {
                StoreEvent::Stored {
                    checkpoint, result, ..
                } => {
                    match &result {
                        Ok(bytes) => {
                            self.scheduler.mark_checkpoint_host_resident(
                                checkpoint,
                                Some(estimate_restore_ns(*bytes)),
                            );
                        }
                        Err(error) => {
                            eprintln!(
                                "HOST_CACHE_STORE_ERROR checkpoint={} error={error}",
                                checkpoint.value()
                            );
                        }
                    }
                    self.metrics.host_retry_abandoned[5]
                        .fetch_add(u64::from(result.is_err()), Ordering::Relaxed);
                    self.scheduler.unpin_checkpoint(checkpoint)?;
                    released = true;
                }
                StoreEvent::Deferred { checkpoint, reason } => {
                    self.scheduler.unpin_checkpoint(checkpoint)?;
                    released = true;
                    if let Some((_, existing)) = self
                        .deferred_stores
                        .iter_mut()
                        .find(|(id, _)| *id == checkpoint)
                    {
                        *existing = reason;
                    } else {
                        self.deferred_stores.push((checkpoint, reason));
                    }
                }
                StoreEvent::Fetched { key, result } => {
                    self.row_restore_latency.finish(&key, result.is_ok());
                    let split_fetch = self.scheduler.is_split_inbound(&key);
                    requeued.extend(self.scheduler.finish_inbound(key, result.is_ok())?);
                    if let Ok(bytes) = result
                        && let Some(id) = self.scheduler.cache().ready_by_prefix(&key)
                        && (!split_fetch
                            || self
                                .scheduler
                                .cache()
                                .checkpoint(id)
                                .is_ok_and(|cp| cp.tail_pages().is_empty()))
                    {
                        self.scheduler
                            .mark_checkpoint_host_resident(id, Some(estimate_restore_ns(bytes)));
                    }
                    // A ticket without waiters can become an evictable checkpoint without
                    // changing free counts. Its completion must still wake admissions.
                    released = true;
                    fetched = true;
                }
                StoreEvent::ExportRequested {
                    export,
                    key,
                    begin_tokens,
                    want_row,
                    ..
                } => {
                    let is_sleeping = self
                        .sleep_state
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .is_sleeping;
                    if self.draining_for_sleep || is_sleeping {
                        store.export_refused(export, flare_selene::ExportRefusal::Busy);
                    } else {
                        let next = next_admission(
                            &self.scheduler,
                            self.config.limits.max_active,
                            &self.active,
                            &self.parked,
                            &self.pending,
                            self.qos.as_ref(),
                        );
                        serve_export(
                            &mut self.scheduler,
                            store.as_mut(),
                            &mut self.exports,
                            next,
                            export,
                            (key, begin_tokens, want_row),
                        )?;
                    }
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
        if released || fetched {
            for incoming in self
                .pending
                .iter_mut()
                .chain(self.parked.iter_mut().map(|(incoming, _)| incoming))
            {
                let block = incoming.blocked;
                let clear = match block {
                    Some(AdmissionBlock::Capacity(_)) => released,
                    Some(AdmissionBlock::StoreInbound) => fetched,
                    Some(AdmissionBlock::OutboundPins) => released,
                    Some(AdmissionBlock::GroupLeader(_) | AdmissionBlock::KvMigration) | None => {
                        false
                    }
                };
                if clear {
                    incoming.blocked = None;
                }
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

        let store_stats = store.stats();
        let current_progress = store_stats.progress;
        self.store_outbound_in_flight = store_stats.outbound_in_flight;
        let retry = current_progress != self.store_progress;
        self.store_progress = current_progress;
        if self.draining_for_sleep {
            // Leave queued publications in the scheduler: sleep/reset eviction
            // filters out checkpoints that are gone, while a reset timeout or
            // failed reset keeps them available for a later pass.
            self.metrics.store(store.stats());
            for handle in requeued {
                self.requeue(handle, false);
            }
            return Ok(progress);
        }
        let mut pending = Pending::new();
        for publication in self.scheduler.take_publications() {
            pending.claim(publication, None, true);
        }
        // Track ancestors that remain deferred without reconsideration in this pass
        // (when `retry == false`, `retry_copyouts == false`, or `defer_active == true`),
        // plus ancestors deferred during the submission loop below, so a reoffered child
        // never submits ahead of its deferred parent.
        #[derive(Clone, Copy)]
        enum BlockedAncestor {
            Store(StoreReason),
            Headroom,
            ActiveCopyGate,
        }
        let mut blocked_ancestors: HashMap<flare_selene::PrefixKey, BlockedAncestor> =
            HashMap::new();
        let mut waiting = Vec::new();
        let mut seen_waiting = HashSet::new();
        for (id, reason) in self.deferred_stores.drain(..) {
            if let Some(&idx) = pending.at.get(&id) {
                pending.list[idx].prior_retry = Some(reason);
                continue;
            }
            if let Some(publication) = self.scheduler.publication(id) {
                // Rolling back a streamed write releases its pin, budget, and queue slot,
                // not disk space. Hold Budget and Queue retries until backoff expires.
                if retry
                    && !(matches!(reason, StoreReason::Budget | StoreReason::Queue)
                        && store_stats.disk_write_backoff)
                {
                    pending.claim(publication, Some(reason), false);
                } else {
                    blocked_ancestors.insert(publication.key, BlockedAncestor::Store(reason));
                    if seen_waiting.insert(id) {
                        waiting.push((id, reason));
                    }
                }
            } else {
                self.metrics
                    .host_retry_abandoned[reason as usize]
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
        let resources = CopyoutResources::capture(
            &self.scheduler,
            self.exports.len(),
            self.config.limits.max_active,
            &self.active,
            &self.parked,
            &self.pending,
            self.qos.as_ref(),
        );
        let defer_active = should_defer_active_copyouts(
            true, // has_offload_store: `self.store.as_mut()` is `Some` above
            self.copy_gate_defer_active_pct,
            self.stop,
            self.draining_for_sleep,
            self.offload_background_urgent,
            &self.scheduler,
            self.config.limits.pages,
            self.exports.is_empty(),
            resources.active_requests,
            resources.retiring_slots,
            &self.active,
            self.pending.is_empty(),
            self.parked.is_empty(),
            self.omni.as_ref(),
        );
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
                } else {
                    blocked_ancestors.insert(publication.key, BlockedAncestor::Headroom);
                    if seen_copyouts.insert(id) {
                        self.deferred_copyouts.push(id);
                    }
                }
            }
        }
        let deferred_active_copyouts = std::mem::take(&mut self.deferred_active_copyouts);
        let prev_deferred_active_copyouts: HashSet<crate::cache::CheckpointId> =
            deferred_active_copyouts.iter().copied().collect();
        let mut seen_active_copyouts = HashSet::new();
        for id in deferred_active_copyouts {
            if !pending.at.contains_key(&id)
                && !seen_waiting.contains(&id)
                && !seen_copyouts.contains(&id)
                && let Some(publication) = self.scheduler.publication(id)
            {
                if !defer_active {
                    pending.claim(publication, None, false);
                } else {
                    blocked_ancestors.insert(publication.key, BlockedAncestor::ActiveCopyGate);
                    if seen_active_copyouts.insert(id) {
                        self.deferred_active_copyouts.push(id);
                    }
                }
            }
        }
        // Enforce parent-before-child topological order across the entire pass
        // regardless of promotion state (for example, if a deferred child was
        // reoffered in `take_publications()` ahead of its deferred ancestors),
        // preserving arrival order among unrelated entries.
        let key_to_idx = sort_publications_topologically(&mut pending.list, |p| &p.publication);

        // Give one scarce record slot to the deepest resident Queue retry, resolving
        // to its rootmost pending ancestor (O(ancestors) via `key_to_idx`) so moving
        // that rootmost node to index 0 preserves the full topological order of the
        // pass. Break equal-depth ties by first Queue-deferral sequence number (true
        // FIFO across passes and reoffers). After a promoted copy queues, at least
        // one unpromoted copy must queue before another retry can jump the line.
        // Reordering takes no checkpoint pin.
        let mut promoted = None;
        if !defer_active && retry && !self.yield_capture_priority && pending.list.len() > 1 {
            let resolve_root_ancestor = |mut idx: usize| {
                loop {
                    let current = &pending.list[idx].publication;
                    let parent = current
                        .ancestors
                        .iter()
                        .rev()
                        .find_map(|k| key_to_idx.get(k).copied().filter(|&j| j != idx));
                    match parent {
                        Some(p) => idx = p,
                        None => return idx,
                    }
                }
            };
            let best = pending
                .list
                .iter()
                .enumerate()
                .filter(|(_, p)| p.prior_retry == Some(StoreReason::Queue))
                .filter_map(|(i, p)| {
                    let target = resolve_root_ancestor(i);
                    let candidate = &pending.list[target];
                    let slabs_blocked = !candidate.fresh
                        && candidate.prior_retry == Some(StoreReason::Slabs)
                        && !store.can_retry_slabs(&candidate.publication);
                    if slabs_blocked {
                        return None;
                    }
                    let seq = self
                        .queue_retry_seq
                        .get(&p.publication.id)
                        .copied()
                        .unwrap_or(u64::MAX);
                    Some((
                        target,
                        p.publication.key.consumed_tokens,
                        std::cmp::Reverse(seq),
                        std::cmp::Reverse(i),
                    ))
                })
                .max_by_key(|&(_, tokens, rev_seq, rev_i)| (tokens, rev_seq, rev_i))
                .map(|(target, _, _, _)| target);
            if let Some(i) = best.filter(|&i| i != 0) {
                pending.list[..=i].rotate_right(1);
                promoted = Some(pending.list[0].publication.id);
            }
        }

        for PendingStore {
            mut publication,
            prior_retry,
            fresh,
        } in pending.list
        {
            if let Some(anc_block) = publication
                .ancestors
                .iter()
                .find_map(|k| blocked_ancestors.get(k).copied())
            {
                blocked_ancestors.insert(publication.key, anc_block);
                match anc_block {
                    BlockedAncestor::Store(anc_reason) => {
                        let reason = prior_retry.unwrap_or(anc_reason);
                        if seen_waiting.insert(publication.id) {
                            waiting.push((publication.id, reason));
                        }
                    }
                    BlockedAncestor::Headroom => {
                        if seen_copyouts.insert(publication.id) {
                            self.deferred_copyouts.push(publication.id);
                        }
                    }
                    BlockedAncestor::ActiveCopyGate => {
                        if !prev_deferred_active_copyouts.contains(&publication.id) {
                            progress = true;
                        }
                        if seen_active_copyouts.insert(publication.id) {
                            self.deferred_active_copyouts.push(publication.id);
                        }
                    }
                }
                continue;
            }
            if !fresh
                && prior_retry == Some(StoreReason::Slabs)
                && !store.can_retry_slabs(&publication)
            {
                blocked_ancestors.insert(publication.key, BlockedAncestor::Store(StoreReason::Slabs));
                if seen_waiting.insert(publication.id) {
                    waiting.push((publication.id, StoreReason::Slabs));
                }
                continue;
            }
            if defer_active {
                blocked_ancestors.insert(publication.key, BlockedAncestor::ActiveCopyGate);
                if !prev_deferred_active_copyouts.contains(&publication.id) {
                    progress = true;
                }
                if seen_active_copyouts.insert(publication.id) {
                    self.deferred_active_copyouts.push(publication.id);
                }
                continue;
            }
            let next = next_admission(
                &self.scheduler,
                self.config.limits.max_active,
                &self.active,
                &self.parked,
                &self.pending,
                self.qos.as_ref(),
            );
            if !self.scheduler.export_fits(publication.id, next) {
                blocked_ancestors.insert(publication.key, BlockedAncestor::Headroom);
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
                    StoreOutcome::Queued => {
                        // Arm the yield latch when the promoted line-jumper queues;
                        // any subsequent unpromoted queue clears it (including an
                        // ordinary publication previously bumped into deferred_stores)
                        // so the latch can never stick true.
                        self.yield_capture_priority = promoted == Some(publication.id);
                        self.store_outbound_in_flight += 1;
                        progress = true;
                    }
                    StoreOutcome::Present => {
                        if self
                            .scheduler
                            .cache()
                            .checkpoint(publication.id)
                            .ok()
                            .and_then(|cp| cp.host_restore_ns())
                            .is_none()
                        {
                            let est_bytes = if poll_stats.memory_records > 0 {
                                poll_stats.memory_bytes / poll_stats.memory_records as u64
                            } else if poll_stats.disk_records > 0 {
                                poll_stats.disk_bytes / poll_stats.disk_records as u64
                            } else {
                                0
                            };
                            self.scheduler.mark_checkpoint_host_resident(
                                publication.id,
                                Some(estimate_restore_ns(est_bytes)),
                            );
                        }
                        progress = true;
                    }
                    StoreOutcome::Oversize | StoreOutcome::Unprofitable => {
                        progress = true;
                    }
                    StoreOutcome::Retry(reason) => {
                        blocked_ancestors.insert(publication.key, BlockedAncestor::Store(reason));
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
        let mut active_queue_retries = HashSet::new();
        for &(id, reason) in &waiting {
            if reason == StoreReason::Queue {
                active_queue_retries.insert(id);
                self.queue_retry_seq.entry(id).or_insert_with(|| {
                    self.next_queue_retry_seq = self.next_queue_retry_seq.wrapping_add(1);
                    self.next_queue_retry_seq
                });
            }
        }
        self.queue_retry_seq.retain(|id, _| {
            active_queue_retries.contains(id)
                || seen_copyouts.contains(id)
                || seen_active_copyouts.contains(id)
        });
        self.deferred_stores = waiting;
        // Store gauges change without events, so they are refreshed every pass.
        let stats = store.stats();
        self.store_in_flight = stats.inbound_in_flight > 0 || stats.outbound_in_flight > 0;
        self.metrics.store(stats);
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

    fn active(&self, handle: RequestHandle) -> Option<&Active<'_>> {
        self.active
            .get(handle.slot as usize)
            .and_then(Option::as_ref)
            .filter(|active| active.request == handle)
    }

    /// Return a retired request to the front of the queue for another admission.
    fn requeue(&mut self, handle: RequestHandle, host_lookup: bool) {
        if self.active(handle).is_none() {
            return;
        }
        let slot = handle.slot as usize;
        let mut reclaimed_grammar: Option<crate::grammar::RequestGrammar> = None;
        if let Some(active) = self.active[slot].as_mut()
            && active.async_grammar
        {
            active.async_grammar = false;
            match reclaim_async_grammar(
                self.grammar_delivery.as_ref(),
                slot,
                handle.generation,
            ) {
                Ok(grammar) => reclaimed_grammar = Some(grammar),
                Err(error) => {
                    let active = self.clear_active_slot(slot).unwrap();
                    active.incoming.fail(error);
                    return;
                }
            }
        }
        let active = self.clear_active_slot(slot).unwrap();
        let mut incoming = active.incoming;
        if let Some(grammar) = reclaimed_grammar {
            incoming.prompt.grammar = Some(grammar);
        }
        incoming.host_lookup = host_lookup && incoming.prompt.cache_write_policy.allows_gpu_checkpoints();
        if !incoming.host_lookup {
            incoming.clear_pool_lookup();
        }
        incoming.clear_pre_token_submission();
        incoming.readmitted = true;
        // A request requeued before committing any token has not started output
        // yet, so its wait through the park and readmission is queue time. Once
        // a token has been committed, preserve the original first_scheduled_ns.
        if incoming.record.times.first_token_ns.is_none() {
            incoming.record.times.first_scheduled_ns = None;
        }
        self.parked.push_front((
            incoming,
            Parked {
                parked: Some(self.metrics.park_request(false)),
                checkpoint_accounting: active.checkpoint_accounting,
                last_token: active.last_token,
                stops: active.stops,
                text_stops: active.text_stops,
                carried: active.carried,
                held_logprobs: active.held_logprobs,
                reasoning: active.reasoning,
                reasoning_is_guard_only: active.reasoning_is_guard_only,
                in_thinking: active.in_thinking,
                loop_guard: active.loop_guard,
                loop_in_thinking: active.loop_in_thinking,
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

    fn fail_all(&mut self, error: &Error) {
        if let Some(counter) = self.active_vips {
            counter.store(0, Ordering::Release);
        }
        if let Some(qos_state) = self.qos.as_mut() {
            for entry in &mut qos_state.retiring {
                if entry.async_grammar {
                    if let Some(controller) = &self.grammar_delivery {
                        controller.unregister_slot(
                            entry.handle.slot as usize,
                            entry.handle.generation,
                        );
                    }
                    entry.async_grammar = false;
                }
            }
        }
        for request in self.active.iter().flatten() {
            request.incoming.fail(error.clone());
        }
        for (request, parked) in &mut self.parked {
            parked.parked = None;
            request.fail(error.clone());
        }
        for request in &self.pending {
            request.fail(error.clone());
        }
        if let Some(omni) = self.omni.as_mut() {
            super::diffusion_runtime::fail_diffusion_queues(
                &mut omni.waiting,
                &mut omni.active,
                self.metrics,
                error,
            );
        }
        while let Ok(message) = self.receiver.try_recv() {
            match message {
                WorkerMessage::Text(group) => {
                    for request in group {
                        request.fail(error.clone());
                    }
                }
                WorkerMessage::Diffusion(batch) => {
                    for item in batch {
                        if !item.is_cancelled() {
                            item.fail(error.clone());
                            self.metrics.failed.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            }
        }
    }
}

fn scope_occupancy_for_admission(
    active: &[Option<Active<'_>>],
    parked: &VecDeque<(Incoming, Parked<'_>)>,
    qos_state: &qos::QosState<'_>,
    scope: &crate::qos::Scope,
    completed: crate::cache::Fence,
    is_parked: bool,
) -> usize {
    let active_count = active
        .iter()
        .flatten()
        .filter(|entry| {
            entry
                .incoming
                .qos
                .as_ref()
                .is_some_and(|q| q.grant.scope == *scope)
        })
        .count();
    let retiring_count = qos_state.retiring_count_for_scope(scope, completed);
    let running = active_count + retiring_count;
    if is_parked {
        return running;
    }
    let parked_unretiring = parked
        .iter()
        .filter(|(entry, _)| {
            !entry.cancelled.load(Ordering::Acquire)
                && entry.qos.as_ref().is_some_and(|q| {
                    q.grant.scope == *scope
                        && !qos_state.is_parked_seq_retiring(q.enqueue_seq, completed)
                })
        })
        .count();
    running + parked_unretiring
}

/// The request admission would take next, as the export headroom check sees it:
/// the first eligible one, parked before pending (or priority-ordered when QoS
/// is active), as the admission loop picks.
fn next_admission(
    scheduler: &RequestScheduler,
    max_active: usize,
    active: &[Option<Active<'_>>],
    parked: &VecDeque<(Incoming, Parked<'_>)>,
    pending: &VecDeque<Incoming>,
    qos: Option<&qos::QosState<'_>>,
) -> Option<crate::scheduler::NextAdmission> {
    let resources = (
        scheduler.completed(),
        scheduler.free_page_count(),
        scheduler.free_writable_page_count(),
        scheduler.free_snapshot_count(),
        scheduler.free_slot_count(),
        scheduler.free_audio_slot_count(),
    );
    let selected = if let Some(qos_state) = qos {
        let now = std::time::Instant::now();
        let completed = scheduler.completed();
        let available_slots = scheduler
            .free_slot_count()
            .min(max_active.saturating_sub(scheduler.active_request_count()));
        let active_vips = active
            .iter()
            .flatten()
            .filter(|entry| {
                entry
                    .incoming
                    .qos
                    .as_ref()
                    .is_some_and(|q| q.grant.vip())
            })
            .count();
        let mut candidates: Vec<((u8, std::time::Instant, bool, u64), bool, &Incoming)> =
            Vec::with_capacity(parked.len() + pending.len());
        for (index, (incoming, _)) in parked.iter().enumerate() {
            let key = match &incoming.qos {
                Some(q) => {
                    let enqueued = q.enqueued_at.unwrap_or(now);
                    let (band, ts) = q.grant.queue_key(enqueued, incoming.readmitted, now);
                    (band, ts, false, q.enqueue_seq)
                }
                None => (1, now, false, index as u64),
            };
            candidates.push((key, true, incoming));
        }
        for (index, incoming) in pending.iter().enumerate() {
            let key = match &incoming.qos {
                Some(q) => {
                    let enqueued = q.enqueued_at.unwrap_or(now);
                    let (band, ts) = q.grant.queue_key(enqueued, incoming.readmitted, now);
                    (band, ts, true, q.enqueue_seq)
                }
                None => (1, now, true, index as u64),
            };
            candidates.push((key, false, incoming));
        }
        candidates.sort_by_key(|&(key, _, _)| key);
        let mut capacity_misses = 0usize;
        let mut found = None;
        for (_, is_parked, incoming) in candidates {
            if let Some(qos_req) = &incoming.qos {
                let vip_reserved = qos_req.vip_slots.saturating_sub(active_vips);
                if !qos_req.grant.vip() && available_slots.max(1) <= vip_reserved {
                    continue;
                }
                let occupancy = scope_occupancy_for_admission(
                    active,
                    parked,
                    qos_state,
                    &qos_req.grant.scope,
                    completed,
                    is_parked,
                );
                if !qos_state.table.can_admit(&qos_req.grant, occupancy, now) {
                    continue;
                }
            }
            if incoming.awaits_coalesce()
                || matches!(
                    incoming.blocked,
                    Some(
                        AdmissionBlock::StoreInbound
                            | AdmissionBlock::GroupLeader(_)
                            | AdmissionBlock::KvMigration
                            | AdmissionBlock::OutboundPins
                    )
                )
            {
                continue;
            }
            if matches!(incoming.blocked, Some(AdmissionBlock::Capacity(saved)) if saved == resources)
            {
                if incoming
                    .qos
                    .as_ref()
                    .is_some_and(|q| q.capacity_bypasses >= qos::MAX_QOS_RESOURCE_BACKFILL)
                {
                    break;
                }
                capacity_misses += 1;
                if capacity_misses > qos::MAX_QOS_RESOURCE_BACKFILL {
                    break;
                }
                continue;
            }
            found = Some(incoming);
            break;
        }
        found
    } else {
        parked
            .iter()
            .map(|(incoming, _)| incoming)
            .chain(pending)
            .find(|incoming| {
                !incoming
                    .blocked
                    .is_some_and(|block| block.is_blocked(resources))
            })
    };
    selected.map(|incoming| crate::scheduler::NextAdmission {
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
    if !incoming.allows_host_lookup() || incoming.prompt_scored < incoming.prompt_score_end {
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
        let cache_salt = incoming.effective_cache_salt();
        let Ok(plan) = scheduler.plan_admission_with_core_parameters_salt_and_overlay(
            &incoming.spec(),
            &incoming.prompt.core_parameters,
            cache_salt,
            Some(incoming.prompt.overlay_digest),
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
    cache_salt: Option<&str>,
    overlay_digest: crate::cache::OverlayDigest,
    accounting: Option<crate::scheduler::CheckpointAccounting>,
) -> Result<RequestHandle> {
    let plan = scheduler.plan_admission_with_core_parameters_salt_and_overlay(
        &spec,
        core_parameters,
        cache_salt,
        Some(overlay_digest),
    )?;
    Ok(scheduler
        .admit_planned_with_checkpoint_accounting(spec, plan, None, accounting)?
        .handle)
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
    cache_salt: Option<&'a str>,
    overlay_digest: crate::cache::OverlayDigest,
    pool_lookup: Option<&'a flare_selene::pool::LookupTicket>,
    queued_plan: Option<&'a crate::scheduler::AdmissionPlan>,
    plan_refreshed: bool,
    accounting: Option<crate::scheduler::CheckpointAccounting>,
}

struct HostCandidate {
    hit: flare_selene::HostHit,
    split_child: Option<crate::cache::CheckpointId>,
}

/// Returns the deepest host-store candidate above `resident_tokens` and below
/// `before`, preferring a zero-copy GPU cache split (`pages == 0`, row-only
/// restore onto a compacted ancestor's resident GPU pages) whenever one matches
/// at or above the deepest ordinary host chain.
fn next_host_candidate(
    scheduler: &RequestScheduler,
    store: &mut dyn flare_selene::HostStore,
    pool_lookup: Option<&flare_selene::pool::LookupTicket>,
    history: &crate::cache::PrefixHistory,
    resident_tokens: u64,
    before: u64,
) -> Option<HostCandidate> {
    let normal = store.lookup_for(pool_lookup, history, resident_tokens, before);
    let min_split = normal
        .as_ref()
        .map_or(resident_tokens, |hit| hit.consumed_tokens.saturating_sub(1))
        .max(resident_tokens);
    if let Ok(Some(candidate)) =
        scheduler.find_compacted_ancestor(history, min_split, before, |compacted| {
            store
                .lookup_row_for(pool_lookup, history, compacted.key)
                .map(|hit| HostCandidate {
                    hit,
                    split_child: Some(compacted.child),
                })
        })
    {
        return Some(candidate);
    }
    normal.map(|hit| HostCandidate {
        hit,
        split_child: None,
    })
}

/// Read-only probe returning the first worth-restore `InboundRequest` for `plan`, so
/// two-tier VMM migration budgets `inbound.pages` into `demote_need` before admission.
fn peek_inbound_for_migration(
    scheduler: &RequestScheduler,
    store: &mut dyn flare_selene::HostStore,
    spec: &RequestSpec,
    plan: &crate::scheduler::AdmissionPlan,
    incoming: &Incoming,
    prefill_rate: f64,
    row_restore_latency: &RowRestoreLatency,
) -> Option<crate::scheduler::InboundRequest> {
    let conditioned_inputs =
        conditioned_inputs_from_images(&incoming.prompt.conditioned_inputs);
    let mut before = u64::MAX;
    while let Some(HostCandidate { hit, split_child }) = next_host_candidate(
        scheduler,
        store,
        incoming.pool_lookup.as_ref(),
        plan.history(),
        plan.resident_tokens(),
        before,
    ) {
        let prefill_saved_seconds = estimated_prefill_saved_seconds(
            scheduler,
            spec,
            &incoming.prompt.data.spans,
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
        if flare_selene::worth_restore(transfer_seconds, prefill_saved_seconds) {
            return Some(crate::scheduler::InboundRequest {
                key: hit.key,
                consumed_tokens: hit.consumed_tokens,
                pages: hit.pages,
                split_child,
            });
        }
        before = hit.consumed_tokens;
    }
    None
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
) -> Result<HostAdmission> {
    let HostAdmissionProbe {
        spec,
        prefill_spans,
        conditioned_images,
        core_parameters,
        cache_salt,
        overlay_digest,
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
        (None, _) => scheduler.plan_admission_with_core_parameters_salt_and_overlay(
            &spec,
            core_parameters,
            cache_salt,
            Some(overlay_digest),
        )?,
    };
    let reused = (plan.resident_tokens() != 0)
        .then(|| plan.history().key_at(plan.resident_tokens()))
        .flatten();
    let result = (|| {
        use crate::offload::LookupOutcome;
        if plan.resident_tokens() == plan.history().token_count() {
            return Ok(HostAdmission::Admitted(
                scheduler.admit_planned_with_checkpoint_accounting(
                    spec,
                    plan,
                    None,
                    accounting.clone(),
                )?
                .handle,
                None,
            ));
        }
        let conditioned_inputs = conditioned_inputs_from_images(conditioned_images);
        let mut outcome = LookupOutcome::NoMatch;
        let mut before = u64::MAX;
        let mut cost_samples = Vec::new();
        let selected = loop {
            let Some(HostCandidate { hit, split_child }) = next_host_candidate(
                scheduler,
                store,
                pool_lookup,
                plan.history(),
                plan.resident_tokens(),
                before,
            ) else {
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
            cost_samples.push((missing_tokens, transfer_seconds, prefill_saved_seconds));
            if flare_selene::worth_restore(transfer_seconds, prefill_saved_seconds) {
                break Some((hit, split_child, source, transfer_seconds, prefill_saved_seconds));
            }
            // A slow pooled row-only source can be ranked ahead of an affordable local copy
            // at the same endpoint. Check the local store before shrinking `before` past it.
            if hit.pooled && hit.pages == 0 {
                let local_hit = if split_child.is_some() {
                    store.lookup_row(plan.history(), hit.key)
                } else {
                    store.lookup(plan.history(), plan.resident_tokens(), before)
                };
                if let Some(local_hit) = local_hit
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
                    cost_samples.push((
                        missing_tokens,
                        local_transfer_seconds,
                        prefill_saved_seconds,
                    ));
                    if flare_selene::worth_restore(local_transfer_seconds, prefill_saved_seconds) {
                        break Some((
                            local_hit,
                            split_child,
                            local_source,
                            local_transfer_seconds,
                            prefill_saved_seconds,
                        ));
                    }
                }
            }
            outcome = LookupOutcome::CostRejected;
            before = hit.consumed_tokens;
        };
        let record_cost_samples = |samples: &[(u64, f64, f64)]| {
            for &(missing, transfer, saved) in samples {
                metrics.host_lookup_cost(missing, transfer, saved);
            }
        };
        let Some((hit, split_child, source, transfer_seconds, prefill_saved_seconds)) = selected
        else {
            let handle = scheduler.admit_planned_with_checkpoint_accounting(
                spec,
                plan,
                None,
                accounting.clone(),
            )?
            .handle;
            // Lookups and cost histograms count once per admitted request, not per waiting probe.
            record_cost_samples(&cost_samples);
            scheduler.record_host_lookup();
            return Ok(HostAdmission::Admitted(handle, Some(outcome)));
        };
        if !scheduler.has_inbound_ticket(&hit.key) && !store.can_fetch(&hit) {
            if store.inbound_in_flight() > 0
                && restore_wait.defer(transfer_seconds, prefill_saved_seconds)
            {
                return Ok(HostAdmission::DeferredStoreInbound);
            }
            restore_wait.retry_at = None;
            let handle = scheduler.admit_planned_with_checkpoint_accounting(
                spec,
                plan,
                None,
                accounting.clone(),
            )?
            .handle;
            record_cost_samples(&cost_samples);
            scheduler.record_host_lookup();
            return Ok(HostAdmission::Admitted(
                handle,
                Some(LookupOutcome::EnqueueRejected),
            ));
        }
        let inbound = crate::scheduler::InboundRequest {
            key: hit.key,
            consumed_tokens: hit.consumed_tokens,
            pages: hit.pages,
            split_child,
        };
        let admitted = match scheduler.admit_planned_with_checkpoint_accounting(
            spec.clone(),
            plan,
            Some(inbound),
            accounting.clone(),
        ) {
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
                    cache_salt,
                    overlay_digest,
                    accounting.clone(),
                )?;
                record_cost_samples(&cost_samples);
                scheduler.record_host_lookup();
                return Ok(HostAdmission::Admitted(
                    handle,
                    Some(LookupOutcome::CapacityRejected),
                ));
            }
            Err(error) => return Err(error),
        };
        record_cost_samples(&cost_samples);
        scheduler.record_host_lookup();
        let Some(ticket) = admitted.ticket else {
            return Ok(HostAdmission::Admitted(
                admitted.handle,
                Some(LookupOutcome::Admitted),
            ));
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
                cache_salt,
                overlay_digest,
                Some(admitted_accounting),
            )
            .map(|handle| HostAdmission::Admitted(handle, Some(LookupOutcome::EnqueueRejected)));
        }
        Ok(HostAdmission::Admitted(
            admitted.handle,
            Some(LookupOutcome::Admitted),
        ))
    })();
    if matches!(result, Ok(HostAdmission::Admitted(..))) && let Some(key) = reused {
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

#[cfg(test)]
fn cancel_stopped(
    stopped: &[RequestHandle],
    scheduler: &mut RequestScheduler,
    active: &mut [Option<Active<'_>>],
    admissions: &mut [Option<crate::model::Admission>],
    preparing_image: &mut Option<RequestHandle>,
) -> Result<()> {
    cancel_stopped_with_refill(stopped, scheduler, active, admissions, preparing_image, false)
}

fn cancel_stopped_with_refill(
    stopped: &[RequestHandle],
    scheduler: &mut RequestScheduler,
    active: &mut [Option<Active<'_>>],
    admissions: &mut [Option<crate::model::Admission>],
    preparing_image: &mut Option<RequestHandle>,
    defer_refill: bool,
) -> Result<()> {
    for (index, &handle) in stopped.iter().enumerate() {
        // Several tokens from one completion can encounter the same poisoned grammar.
        if stopped[..index].contains(&handle) {
            continue;
        }
        if defer_refill {
            scheduler.cancel_deferred_refill(handle)?;
        } else {
            scheduler.cancel(handle)?;
        }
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

/// Number of target logit rows evaluated by asynchronous mid-graph grammar delivery for one lane.
fn async_grammar_lane_rows(kind: GraphKind, lane_tokens: usize) -> usize {
    if kind.is_prefill() || kind == GraphKind::Resume {
        1
    } else {
        lane_tokens.max(1)
    }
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
    fn fanout_prompt_hash_ignores_prediction_tokens() {
        let (base, _base_generation) = stream(4);
        let (mut with_a, _a_generation) = stream(4);
        let (mut with_b, _b_generation) = stream(4);
        with_a.prompt.prediction_tokens = vec![1, 2, 3, 4];
        with_b.prompt.prediction_tokens = vec![9, 8, 7, 6, 5];
        assert_eq!(fanout_prompt_hash(&base), fanout_prompt_hash(&with_a));
        assert_eq!(fanout_prompt_hash(&base), fanout_prompt_hash(&with_b));
        assert_eq!(fanout_prompt_hash(&with_a), fanout_prompt_hash(&with_b));
    }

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
                prefill_only: false,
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
                    patch_features: 0,
                },

                draft_pages_per_request: 1,
                completion_inputs: vec![],
                async_grammar_graphs: vec![],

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
            prefill_only: false,
            growable_output: false,
            preserve_message_anchor: false,
            cache_write_policy: Default::default(),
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
                prediction_tokens: vec![],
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
                thinking_loop_guard: super::super::ThinkingLoopGuardMode::Off,
                thinking_loop_close: Vec::new(),
                thinking_loop_output: None,
                stop_sequences: vec![],
                stop_strings: vec![],
                logprobs: false,
                logprob_token_ids: vec![],
                prompt_logprobs: false,
                prefill_only: false,
                ignore_eos: false,
                cache_salt: None,
                grammar: None,
                reasoning_start: None,
                reasoning_end_markers: vec![],
                reasoning_close_spelling: true,
                tml_guard: None,
                preserve_message_anchor: false,
                defer_uneconomical_anchor: false,
                cache_write_policy: Default::default(),
                overlay_digest: Default::default(),
                overlay_lease: None,
                untrusted_spans: Vec::new(),
                observatory_probe: false,
                observatory_flags: Default::default(),
                tap_recorder: None,
            },
            derived_cache_salt: None,
            events,
            admission: Mutex::new(Some(admission)),
            first_token: std::cell::Cell::new(Some(first_token)),
            cancelled: cancelled.clone(),
            failure: failure.clone(),
            outcome: outcome.clone(),
            metrics,
            observation: None,
            timings: Default::default(),
            record: Default::default(),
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
            coalesce_wait: PrefixCoalesceWait::default(),
            one_shot_mask: None,
            fanout_leader: None,
            qos: None,
        };
        (
            incoming,
            Generation {
                events: receiver,
                _capacity: None,
                admission: admitted,
                admission_resolved: false,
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
        assert_eq!(prompt.output_event_capacity(128, false, false).unwrap(), 1_000_003);
        assert_eq!(prompt.output_event_capacity(128, true, false).unwrap(), 2_000_003);
        assert_eq!(prompt.output_event_capacity(128, false, true).unwrap(), 2_000_005);
        prompt.reasoning_cut = Some(ReasoningCut {
            close: vec![8],
            after: 20,
            output: None,
        });
        prompt.prompt_logprobs = true;
        assert_eq!(prompt.output_event_capacity(128, true, false).unwrap(), 2_000_044);
        prompt.max_new_tokens = 0;
        prompt.reasoning_cut = None;
        assert_eq!(prompt.output_event_capacity(128, false, false).unwrap(), 128);
        assert!(prompt.output_event_capacity(usize::MAX, true, false).is_err());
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
                async_grammar_graphs: vec![],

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
            prefill_only: false,
            growable_output: false,
            preserve_message_anchor: false,
            cache_write_policy: Default::default(),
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
            last_sampling_fence: None,
            carried: Carried::default(),
            checkpoint_accounting: Default::default(),
            reasoning: None,
            reasoning_is_guard_only: false,
            pending_one_shot_park: None,
            async_grammar: false,
            in_thinking: false,
            loop_guard: None,
            loop_in_thinking: false,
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
                prefill_only: false,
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
            last_sampling_fence: None,
            text_stops: Some(
                super::super::stops::TextStops::new(&frontend, vec!["END".into()]).unwrap(),
            ),
            carried: Carried::default(),
            checkpoint_accounting: Default::default(),
            reasoning: None,
            reasoning_is_guard_only: false,
            pending_one_shot_park: None,
            async_grammar: false,
            in_thinking: false,
            loop_guard: None,
            loop_in_thinking: false,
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
    fn deferred_completion_histograms_follow_request_outcome_transitions() {
        let finished_event = || GenerationEvent::Finished {
            prompt_tokens: 12,
            generated_tokens: 4,
            reused_prompt_tokens: 0,
            reason: "length",
            stop_sequence: None,
            termination: crate::output::Termination::OutputLimit,
        };
        let completed_req = || super::super::metrics::CompletedRequest {
            prompt_tokens: 12,
            reused_prompt_tokens: 0,
            generated_tokens: 4,
        };
        let make_deferred = |budget: usize| {
            let (mut incoming, mut generation) = stream(budget);
            let outcome = RequestOutcome::new(incoming.metrics.clone(), true);
            incoming.outcome = outcome.clone();
            generation.outcome = outcome;
            incoming.record.max_tokens = 4;
            (incoming, generation)
        };

        // 1. Output validation failure after emit_finished_with must not record histograms.
        let (mut incoming, generation) = make_deferred(4);
        incoming.emit_finished_with(finished_event(), completed_req());
        generation.fail_output();
        let text = incoming.metrics.render();
        assert!(text.contains("\nflare_requests_failed_total 1\n"));
        assert!(text.contains("\nflare_requests_completed_total 0\n"));
        assert!(text.contains("\nflare_request_prompt_tokens_count 0\n"));

        // 2. Dropping generation after emit_finished_with cancels without recording histograms.
        let (mut incoming, generation) = make_deferred(4);
        incoming.emit_finished_with(finished_event(), completed_req());
        drop(generation);
        let text = incoming.metrics.render();
        assert!(text.contains("\nflare_requests_cancelled_total 1\n"));
        assert!(text.contains("\nflare_requests_completed_total 0\n"));
        assert!(text.contains("\nflare_request_prompt_tokens_count 0\n"));

        // 3. Terminal event-budget overflow fails without recording histograms.
        let (mut incoming, _generation) = make_deferred(1);
        incoming.emit_token(1);
        incoming.emit_finished_with(finished_event(), completed_req());
        let text = incoming.metrics.render();
        assert!(text.contains("\nflare_requests_failed_total 1\n"));
        assert!(text.contains("\nflare_requests_completed_total 0\n"));
        assert!(text.contains("\nflare_request_prompt_tokens_count 0\n"));

        // 4. Confirmed complete_output() flushes both completed counter and histograms once.
        let (mut incoming, generation) = make_deferred(4);
        incoming.emit_finished_with(finished_event(), completed_req());
        assert!(incoming.metrics.render().contains("\nflare_request_prompt_tokens_count 0\n"));
        generation.complete_output();
        let text = incoming.metrics.render();
        assert!(text.contains("\nflare_requests_completed_total 1\n"));
        assert!(text.contains("\nflare_request_prompt_tokens_count 1\n"));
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

            let finished = incoming.metrics.finished.each_ref().map(|n| n.load(Ordering::Relaxed));
            assert_eq!(finished[FinishReason::Error as usize], 1);
            assert_eq!(finished.iter().sum::<u64>(), 1);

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
                outcome.record_generated(FinishReason::Stop);
            } else {
                outcome.record_generated(FinishReason::Stop);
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
        outcome.record_generated(FinishReason::Stop);
        assert_eq!(metrics.completed.load(Ordering::Relaxed), 1);
        assert_eq!(metrics.cancelled.load(Ordering::Relaxed), 0);
        assert_eq!(metrics.failed.load(Ordering::Relaxed), 0);

        // Output failure settles as `failed` whether it runs before or after worker
        // completion, and blocks any subsequent worker cancellation or completion.
        for generated_first in [false, true] {
            let metrics = Arc::new(super::super::metrics::Metrics::new(0, 0, 0, 16));
            let outcome = RequestOutcome::new(metrics.clone(), true);
            if generated_first {
                outcome.record_generated(FinishReason::Stop);
            }
            outcome.record_failed();
            outcome.record_generated(FinishReason::Stop);
            outcome.record_cancelled();
            outcome.record_completed(FinishReason::Stop);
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
                                    WorkerOp::Generated => {
                                        worker_outcome.record_generated(FinishReason::Stop)
                                    }
                                    WorkerOp::Cancelled => worker_outcome.record_cancelled(),
                                    WorkerOp::Failed => worker_outcome.record_failed(),
                                }
                            });
                            let consumer_outcome = outcome.clone();
                            let b2 = &barrier;
                            scope.spawn(move || {
                                b2.wait();
                                match c_op {
                                    ConsumerOp::Complete => {
                                        consumer_outcome.record_completed(FinishReason::Stop)
                                    }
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
                        let finished = metrics.finished.each_ref().map(|n| n.load(Ordering::Relaxed));
                        assert_eq!(finished.iter().sum::<u64>(), 1);
                        assert_eq!(finished[FinishReason::Stop as usize], counts.0);
                        assert_eq!(finished[FinishReason::Abort as usize], counts.1);
                        assert_eq!(finished[FinishReason::Error as usize], counts.2);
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
                    patch_features: 0,
                },

                draft_pages_per_request: 1,
                completion_inputs: vec![],
                async_grammar_graphs: vec![],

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
            prefill_only: false,
            growable_output: false,
            preserve_message_anchor: false,
            cache_write_policy: Default::default(),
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
                rank_numa_nodes: None,
            },
            &IdentityRegistrar,
        )
        .unwrap();
        let mem_shared = mem_prep.into_shared().unwrap();
        let mem_binding = crate::offload::Binding::new(
            SeleneBinding::new(mem_shared, 0),
            Vec::new(),
            None,
            crate::offload::GpuCodecSleepHandle::default(),
        );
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
        let pool_opts = PoolOptions::new(manager.address());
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
                rank_numa_nodes: None,
            },
            &IdentityRegistrar,
        )
        .unwrap();
        startup.attach(prep, &NoCopies).unwrap();
        let pool_binding = crate::offload::Binding::new(
            startup.binding(0).unwrap(),
            Vec::new(),
            None,
            crate::offload::GpuCodecSleepHandle::default(),
        );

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
    fn collect_engram_stats_deduplicates_shared_and_aggregates_partitioned_local_ranks() {
        use crate::engram::{Binding, Index, Plane, Planes, Shared, Table};
        use crate::execution::{ExecutionManifest, RankPeers};

        let empty_manifest = |device: i32, engram: Option<Binding>| ExecutionManifest {
            #[cfg(feature = "runtime-core")]
            cluster: None,
            engram,
            grammar_delivery: None,
            collectives: None,
            async_transfers: None,
            cache: None,
            shared_host_kv: None, copy_gate: None, offload: None,
            abi_version: 1,
            completion_token_capacity: 64,
            context: device as usize + 1,
            device,
            max_active: 1,
            input_frame_bytes: 0,
            buffers: Vec::new(),
            graphs: Vec::new(),
            async_transfer_channels: 0,
            queued_upload_module: None,
            peer_copy_graphs: Vec::new(), video_outputs: Vec::new(), audio_output_graphs: Vec::new(),
            tuning_graphs: Vec::new(),
            persistent_workers: Vec::new(),
        };

        let make_shared = |partition: Option<usize>, ranks: usize| {
            Shared::layout_fixture(
                Index {
                    tables: vec![Table {
                        layer: 1,
                        planes: Planes::two(
                            Plane::single(partition.unwrap_or(0), 0, 2560, 256),
                            Plane::single(partition.unwrap_or(0), 2560, 80, 8),
                        ),
                        partition,
                        heads: 8,
                        per_rank: false,
                        weights: "w".into(),
                        scales: Some("s".into()),
                        hashes: "h".into(),
                        event: "ready".into(),
                        request: Some("req".into()),
                        prefetch: Some(("prefetch".into(), 64)),
                        overlay_layout: None,
                    }],
                },
                ranks,
            )
        };

        // 1. No Engram binding -> empty Vec and zero flare_engram_ metrics rendered.
        let none_stats = collect_engram_stats(&empty_manifest(0, None), None);
        assert!(none_stats.is_empty());
        let mut metrics = super::super::metrics::Metrics::new(16, 16, 0, 64);
        metrics.engram = none_stats;
        assert!(!metrics.render().contains("flare_engram_"));

        // 2. Single rank -> 1 store.
        let single = make_shared(None, 1);
        let single_stats = collect_engram_stats(
            &empty_manifest(
                0,
                Some(Binding {
                    shared: single.clone(),
                    rank: 0,
                    events: vec![1],
                }),
            ),
            None,
        );
        assert_eq!(single_stats.len(), 1);
        assert!(Arc::ptr_eq(&single_stats[0], &single.stats()));

        // 3. Replicated/shared 4-rank in-process TP -> deduplicated to 1 (no double-counting).
        let shared4 = make_shared(None, 4);
        shared4.stats().record_for_test(12, 8192, 0, 0);
        let shared_manifests: Vec<_> = (0..4)
            .map(|r| {
                empty_manifest(
                    r as i32,
                    Some(Binding {
                        shared: shared4.clone(),
                        rank: r,
                        events: vec![r + 1],
                    }),
                )
            })
            .collect();
        let peers_shared = RankPeers::Threads(shared_manifests[1..].to_vec());
        let dedup_stats = collect_engram_stats(&shared_manifests[0], Some(&peers_shared));
        assert_eq!(dedup_stats.len(), 1);
        metrics.engram = dedup_stats;
        let rendered_shared = metrics.render();
        assert!(rendered_shared.contains("flare_engram_gathers_total 12\n"));
        assert!(rendered_shared.contains("flare_engram_row_cache_bytes 8192\n"));

        // 4. Rank-partitioned 4-rank in-process TP -> all 4 distinct rank stores collected & summed.
        let partitioned: Vec<_> = (0..4)
            .map(|r| {
                let s = make_shared(Some(r), 1);
                s.stats().record_for_test(
                    (r as u64 + 1) * 5,
                    4096,
                    (r as u64 + 1) * 100,
                    u64::from(r == 3),
                );
                s
            })
            .collect();
        let part_manifests: Vec<_> = partitioned
            .iter()
            .enumerate()
            .map(|(r, shared)| {
                empty_manifest(
                    r as i32,
                    Some(Binding {
                        shared: shared.clone(),
                        rank: 0,
                        events: vec![r + 1],
                    }),
                )
            })
            .collect();
        let peers_part = RankPeers::Threads(part_manifests[1..].to_vec());
        let part_stats = collect_engram_stats(&part_manifests[0], Some(&peers_part));
        assert_eq!(part_stats.len(), 4);
        for (got, expected) in part_stats.iter().zip(&partitioned) {
            assert!(Arc::ptr_eq(got, &expected.stats()));
        }
        metrics.engram = part_stats;
        let rendered_part = metrics.render();
        assert!(rendered_part.contains("flare_engram_gathers_total 50\n"));
        assert!(rendered_part.contains("flare_engram_row_cache_bytes 16384\n"));
        assert!(rendered_part.contains("flare_engram_prefetch_rows_loaded_total 1000\n"));
        assert!(rendered_part.contains("flare_engram_prefetch_errors_total 1\n"));

        // 5. Partial sharing (2 delivery groups across 4 ranks) -> deduplicated to 2 stores.
        let group_a = make_shared(Some(0), 2);
        let group_b = make_shared(Some(1), 2);
        let mixed_manifests = vec![
            empty_manifest(
                0,
                Some(Binding {
                    shared: group_a.clone(),
                    rank: 0,
                    events: vec![1],
                }),
            ),
            empty_manifest(
                1,
                Some(Binding {
                    shared: group_a.clone(),
                    rank: 1,
                    events: vec![2],
                }),
            ),
            empty_manifest(
                2,
                Some(Binding {
                    shared: group_b.clone(),
                    rank: 0,
                    events: vec![3],
                }),
            ),
            empty_manifest(
                3,
                Some(Binding {
                    shared: group_b.clone(),
                    rank: 1,
                    events: vec![4],
                }),
            ),
        ];
        let peers_mixed = RankPeers::Threads(mixed_manifests[1..].to_vec());
        let mixed_stats = collect_engram_stats(&mixed_manifests[0], Some(&peers_mixed));
        assert_eq!(mixed_stats.len(), 2);
        assert!(Arc::ptr_eq(&mixed_stats[0], &group_a.stats()));
        assert!(Arc::ptr_eq(&mixed_stats[1], &group_b.stats()));

        // 6. Multi-process peers -> only rank 0's local store is in-process.
        let (peer_stream, _client) = {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let client = std::net::TcpStream::connect(addr).unwrap();
            let (server, _) = listener.accept().unwrap();
            (crate::execution::RankStream::Tcp(server), client)
        };
        let peers_proc = RankPeers::Processes(vec![peer_stream]);
        let proc_stats = collect_engram_stats(&part_manifests[0], Some(&peers_proc));
        assert_eq!(proc_stats.len(), 1);
        assert!(Arc::ptr_eq(&proc_stats[0], &partitioned[0].stats()));
    }

    #[test]
    fn async_transfer_health_rejects_fatal_fault_or_non_running_channel() {
        use crate::async_transfer::{ChannelState, ErrorCode, validate_channel_health};

        assert!(validate_channel_health("experts", 0, ChannelState::Running, None).is_ok());

        let io_err = validate_channel_health(
            "experts",
            1,
            ChannelState::Running,
            Some(ErrorCode::IoFailure),
        )
        .expect_err("fatal IoFailure must fail step health check");
        assert!(io_err.to_string().contains("IoFailure"));

        let cuda_err = validate_channel_health(
            "experts",
            0,
            ChannelState::Draining,
            Some(ErrorCode::CudaFailure),
        )
        .expect_err("fatal CudaFailure must fail step health check");
        assert!(cuda_err.to_string().contains("CudaFailure"));

        let stopped_err =
            validate_channel_health("experts", 2, ChannelState::Stopped, None)
                .expect_err("unexpectedly stopped channel must fail step health check");
        assert!(stopped_err.to_string().contains("Stopped"));
    }

    #[test]
    fn async_grammar_lane_rows_counts_resume_and_prefill_as_one_target_row() {
        assert_eq!(async_grammar_lane_rows(GraphKind::Resume, 0), 1);
        assert_eq!(async_grammar_lane_rows(GraphKind::Prefill, 256), 1);
        assert_eq!(async_grammar_lane_rows(GraphKind::TerminalPrefill, 4096), 1);
        assert_eq!(async_grammar_lane_rows(GraphKind::ScoredPrefill, 64), 1);
        assert_eq!(async_grammar_lane_rows(GraphKind::Decode, 1), 1);
        assert_eq!(async_grammar_lane_rows(GraphKind::Speculative, 6), 6);
    }
}

#[cfg(test)]
#[path = "runtime/phase_tests.rs"]
mod phase_tests;
#[cfg(test)]
#[path = "runtime/qos_tests.rs"]
mod qos_tests;
#[cfg(test)]
pub(in crate::server) use phase_tests::grpc_alias_test_state;

#[cfg(all(test, feature = "runtime-core"))]
mod prompt_tests;
