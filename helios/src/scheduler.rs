/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Bounded live-request resources and scheduling with CUDA-fenced retirement.

mod cost;
mod checkpoints;
pub use checkpoints::CheckpointAccounting;
mod learning;
mod policy;
mod refresh;
mod service;
mod sharing;
mod utility;
#[cfg(feature = "server")]
pub(crate) use cost::observed_duration_ns;
pub use policy::{ACTIVE_DECODE_PREFILL_CHUNK_CAP, PolicyConfig, RequestAccounting};
use refresh::PlanOrigin;
pub use sharing::{EvictedCheckpoint, NextAdmission};
pub mod speculation;
mod rounds;
#[cfg(test)]
mod valuation;

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::Arc;

use crate::cache::{
    CheckpointId, CompletionUpdate, ConditioningEvent, EvictionReport, EvictionTarget, Fence,
    Lookup, PageId, PrefixCheckpointCache, PrefixHistory, PrefixKey, Publication, PublishResult,
    Reclaimable, SnapshotId, StateSnapshot, RetentionRole, RetentionRank,
};
use crate::execution::{CompletionRecord, GraphKind, REQUEST_LANES};
use flare_selene::{InboundTicket, PublishedCheckpoint};
use crate::{Result, Shutdown};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct RequestHandle {
    pub slot: u32,
    pub generation: u64,
}

pub use flare_selene::StateSlotId;

#[derive(Clone, Copy, Debug)]
pub struct SchedulerLimits {
    pub max_active: usize,
    /// Physical request slots and buffer strides fixed by graph capture.
    pub request_slots: usize,
    pub max_sequence_tokens: usize,
    pub prefill_chunk_size: usize,
    pub pages: u32,
    /// Prefix-cache rows, separate from the fixed execution partition.
    pub snapshots: u32,
}

impl SchedulerLimits {
    pub fn request_capacity(&self) -> usize {
        self.request_slots
    }

    pub(crate) fn validate_prefill(&self) -> Result<()> {
        if self.prefill_chunk_size < 64
            || !self.prefill_chunk_size.is_multiple_of(64)
            || self.prefill_chunk_size > self.max_sequence_tokens
        {
            return Err(crate::Error::execution(
                crate::ExecutionError::Manifest,
                "prefill_chunk_size must be divisible by 64 and within 64..=context",
            ));
        }
        Ok(())
    }
}

/// Required token capacities for a validated, 64-aligned prefill chunk limit.
/// Prepared prefill token capacities: starting at 256, doubling to a step of at least 512 tokens
/// and a quarter of the chunk, then growing by that step, then the chunk size itself. Matches
/// `ignition.components.capacity.prefill_capacities`.
pub fn prefill_capacities(chunk_size: usize) -> impl Iterator<Item = usize> {
    let step = 512.max(chunk_size / 4 / 512 * 512);
    std::iter::successors(Some(256usize), |capacity| capacity.checked_mul(2))
        .take_while(move |capacity| *capacity < chunk_size.min(step))
        .chain(
            std::iter::successors(Some(step), move |capacity| capacity.checked_add(step))
                .take_while(move |capacity| *capacity < chunk_size),
        )
        .chain(std::iter::once(chunk_size))
}

#[derive(Clone, Debug)]
pub struct SchedulerCapabilities {
    pub completion_token_capacity: usize,
    pub vocabulary: usize,
    /// Logical history tokens per appendable page, including compressed or sharded storage.
    /// Recurrent state and sliding windows occupy separately reserved continuation rows.
    pub page_tokens: usize,
    pub vision: crate::model::VisionCapabilities,
    pub draft_pages_per_request: usize,
    /// Host completion inputs keyed by kind, batch, draft depth, width, packed rows and prefill rows.
    /// Graphs requiring these values drain before another generation round.
    pub completion_inputs: Vec<((GraphKind, usize, usize, usize, usize, usize), Vec<String>)>,
    pub speculative_allocations: Vec<(usize, usize, usize, usize, crate::execution::PrefixAllocation)>,
    /// Execution state rows each active request holds; None, the widest speculative graph's width.
    pub state_rows_per_request: Option<usize>,
    /// Core-declared FP32 forward parameters validated and hashed into every admission plan.
    pub core_parameters: Vec<crate::model::contract::CoreParameter>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SchedulerStats {
    pub cache_lookups: u64,
    pub cache_hits: u64,
    pub reused_tokens: u64,
    pub snapshot_publications: u64,
    pub snapshot_evictions: u64,
    pub message_checkpoints: u64,
    pub prompt_checkpoints: u64,
    pub active_requests: usize,
    pub free_slots: usize,
    pub retiring_slots: usize,
    pub free_pages: usize,
    pub free_snapshots: usize,
    pub snapshot_capacity: usize,
    pub snapshot_backing_pages: usize,
    pub cached_checkpoints: usize,
    pub cached_pages: usize,
    pub host_lookups: u64,
    pub host_hits: u64,
    pub host_reused_tokens: u64,
    /// Requests waiting in `Inbound` for a host restore; they count as active.
    pub inbound_waiting: usize,
    /// Growable requests finished early to free KV pages and requeued by the runtime.
    pub preemptions: u64,
    pub checkpoint_anchor_captures: u64,
    pub checkpoint_message_captures: u64,
    pub checkpoint_endpoint_captures: u64,
    pub checkpoint_skip_unknown_cost: u64,
    pub checkpoint_skip_work_budget: u64,
    pub checkpoint_skip_storage: u64,
    pub checkpoint_extra_work_ns: u64,
    pub checkpoint_anchor_guards: usize,
}

#[derive(Clone)]
pub struct RequestSpec {
    pub prompt: Vec<u32>,
    pub message_boundaries: Vec<usize>,
    pub conditioning: Vec<ConditioningEvent>,
    pub max_new_tokens: u32,
    pub grammar_constrained: bool,
    pub prompt_logprobs: bool,
    /// Reserve pages for the prompt and one page of output, then grow them while the
    /// request decodes. When pages run out the scheduler may preempt such a request:
    /// it finishes through its terminal checkpoint and the runtime readmits its history.
    pub growable_output: bool,
    /// Retain the last eligible interior message boundary as the conversation anchor
    /// under nonzero `checkpoint_extra_work_fraction` instead of budgeting its split.
    pub preserve_message_anchor: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RequestPhase {
    Initialize,
    /// Waiting for a host-restored checkpoint; never selected by `plan`.
    Inbound,
    Restore,
    Vision,
    Prefill,
    Resume,
    Decode,
    Snapshot,
    Finishing,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BoundaryKind {
    Message,
    Prompt,
    ConditionedWindow,
}
#[derive(Clone, Copy, Debug)]
struct BoundaryCapture {
    kind: BoundaryKind,
    snapshot: SnapshotId,
    consumed_tokens: u64,
    resume: RequestPhase,
    role: RetentionRole,
}

#[derive(Clone, Debug)]
#[cfg(any(feature = "server", test))]
pub(crate) struct ConditionedInput {
    pub token_span: std::ops::Range<usize>,
    pub feature_range: std::ops::Range<usize>,
    pub patches: usize,
}

#[derive(Clone, Debug)]
struct ConditionedWindow {
    #[cfg(any(feature = "server", test))]
    inputs: std::ops::Range<usize>,
    #[cfg(any(feature = "server", test))]
    token_start: usize,
    prefill_end: usize,
    #[cfg(any(feature = "server", test))]
    features: Vec<std::ops::Range<usize>>,
    patches: VecDeque<usize>,
}

pub struct LiveRequest {
    pub image_slot: Option<usize>,
    conditioned_features: Option<Vec<std::ops::Range<usize>>>,
    conditioned_inputs_ready: bool,
    conditioned_windows: VecDeque<ConditionedWindow>,
    window_snapshot: Option<SnapshotId>,
    window_snapshot_ready: bool,
    window_restore: bool,
    epoch: u64,
    acceptance: speculation::AcceptanceProfile,
    accounting: RequestAccounting,
    pub handle: RequestHandle,
    pub variant: u16,
    pub state_slot: StateSlotId,
    pub terminal_snapshot: Option<SnapshotId>,
    pub phase: RequestPhase,
    pub consumed_tokens: u64,
    pub generated_tokens: u32,
    pub prompt_tokens: usize,
    pub grammar_constrained: bool,
    pub preserve_message_anchor: bool,
    pub error_code: Option<i64>,
    prompt_logprobs: bool,
    execution_limit: u64,
    history: PrefixHistory,
    tokens: Vec<u32>,
    prefix: Option<CheckpointId>,
    prefix_tokens: u64,
    admission_reused_tokens: u64,
    inbound_reused_tokens: u64,
    message_boundaries: Vec<usize>,
    checkpoints: CheckpointAccounting,
    anchor_guard: Option<SnapshotId>,
    checkpoint_capture: Option<checkpoints::ArmedCapture>,
    checkpoint_copy_ns: u64,
    message_snapshot: Option<SnapshotId>,
    prompt_snapshot: Option<SnapshotId>,
    boundary_capture: Option<BoundaryCapture>,
    prefix_snapshot: Option<SnapshotId>,
    shared_pages: Vec<PageId>,
    private_pages: Vec<PageId>,
    reserved_pages: Vec<PageId>,
    max_new_tokens: u32,
    scheduled_consumed: u64,
    /// True after a non-terminal prefill chunk skips trailing continuation layers
    /// on a core with `GraphKind::TerminalPrefill`, until `TerminalPrefill` completes.
    deferred_prefill: bool,
    last_use: Fence,
    pending: usize,
    terminal_snapshot_ready: bool,
    vision_patches: VecDeque<usize>,
    prefill_spans: Vec<std::ops::Range<usize>>,
    growable_output: bool,
    /// Finishing to free its pages; the runtime readmits its history instead of completing it.
    preempted: bool,
    /// Waiting for an in-flight frame to drain before transitioning to a checkpoint-preserving park.
    paused_for_park: bool,
    admission_order: u64,
    core_parameters: crate::model::CoreParameters,
    core_parameters_hash: u64,
}

impl LiveRequest {
    pub fn core_parameters(&self) -> &crate::model::CoreParameters {
        &self.core_parameters
    }

    pub(in crate::scheduler) fn forecast_key(&self) -> ForecastKey {
        (self.variant, self.core_parameters_hash)
    }

    pub fn pending(&self) -> usize {
        self.pending
    }

    pub fn deferred_prefill(&self) -> bool {
        self.deferred_prefill
    }

    pub fn paused_for_park(&self) -> bool {
        self.paused_for_park
    }

    pub fn checkpoint_accounting(&self) -> CheckpointAccounting {
        self.checkpoints.clone()
    }

    fn prefill_kind(&self) -> GraphKind {
        if self.prompt_logprobs { GraphKind::ScoredPrefill } else { GraphKind::Prefill }
    }

    pub(crate) fn feature_index(&self, canonical: i32) -> Result<i64> {
        if canonical < 0 {
            return Ok(i64::from(canonical));
        }
        let Some(ranges) = &self.conditioned_features else {
            return Ok(i64::from(canonical));
        };
        let mut destination = 0usize;
        for range in ranges {
            if range.contains(&(canonical as usize)) {
                return i64::try_from(destination + canonical as usize - range.start)
                    .map_err(|_| "image feature index exceeds integer range".into());
            }
            destination += range.len();
        }
        Err("prefill references an image feature omitted from execution".into())
    }

    pub fn accounting(&self) -> &RequestAccounting {
        &self.accounting
    }

    pub fn acceptance(&self) -> &speculation::AcceptanceProfile {
        &self.acceptance
    }

    pub fn prefix(&self) -> Option<CheckpointId> {
        self.prefix
    }
    pub fn prefix_snapshot(&self) -> Option<SnapshotId> {
        if self.window_restore {
            self.window_snapshot
        } else {
            self.prefix_snapshot
        }
    }
    #[cfg(feature = "server")]
    pub(crate) fn conditioned_input_end(&self) -> usize {
        self.conditioned_windows
            .front()
            .map_or(usize::MAX, |window| window.inputs.end)
    }
    #[cfg(any(feature = "server", test))]
    pub(crate) fn conditioned_window_ready(&self) -> bool {
        self.window_snapshot_ready
    }
    fn following_conditioned_window(&self) -> Option<&ConditionedWindow> {
        let window = self.conditioned_windows.front()?;
        (self.vision_patches.is_empty() && self.consumed_tokens as usize == window.prefill_end)
            .then(|| self.conditioned_windows.get(1))
            .flatten()
    }
    fn prefill_limit(&self) -> usize {
        if let Some(window) = self.following_conditioned_window() {
            return window.prefill_end;
        }
        self.conditioned_windows
            .front()
            .map_or(self.prompt_tokens, |window| window.prefill_end)
    }
    fn prompt_phase(&self) -> RequestPhase {
        if !self.vision_patches.is_empty() {
            RequestPhase::Vision
        } else if self.consumed_tokens == self.prompt_tokens as u64 {
            RequestPhase::Resume
        } else {
            RequestPhase::Prefill
        }
    }
    pub fn reused_prompt_tokens(&self) -> u64 {
        self.admission_reused_tokens
    }
    pub fn gpu_reused_prompt_tokens(&self) -> u64 {
        self.admission_reused_tokens
            .saturating_sub(self.inbound_reused_tokens)
    }
    pub fn inbound_reused_tokens(&self) -> u64 {
        self.inbound_reused_tokens
    }
    pub(super) fn initial_prefill_tokens(&self) -> usize {
        self.prompt_tokens
            .saturating_sub(self.admission_reused_tokens as usize)
            .max(1)
    }
    pub fn snapshot_destination(&self) -> SnapshotId {
        self.boundary_capture
            .map(|c| c.snapshot)
            .or(self.terminal_snapshot)
            .expect("scheduled snapshot owns a destination")
    }
    pub fn snapshot_consumed(&self) -> u64 {
        self.boundary_capture
            .map_or(self.consumed_tokens, |c| c.consumed_tokens)
    }
    pub fn last_use(&self) -> Fence {
        self.last_use
    }
    pub fn preempted(&self) -> bool {
        self.preempted
    }
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }
    pub fn pages(&self) -> impl Iterator<Item = PageId> + '_ {
        self.shared_pages.iter().chain(&self.private_pages).copied()
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ScheduledLane {
    pub request: RequestHandle,
    /// Upper bound on the committed start, not a queued GPU position.
    pub start_position: u64,
    pub tokens: usize,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MixedStep {
    pub prefill_capacity: usize,
    /// Index in the active lane list; absent when only decode rows are populated.
    pub prefill_row: Option<usize>,
    pub speculative: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ScheduledStep {
    pub variant: Option<u16>,
    pub draft_tokens: usize,
    pub kind: GraphKind,
    pub batch_capacity: usize,
    pub token_capacity: usize,
    pub packed_token_capacity: usize,
    pub mixed: Option<MixedStep>,
    pub lanes: Vec<ScheduledLane>,
    /// Completion feedback must be processed before another action is submitted.
    pub requires_feedback: bool,
}

impl ScheduledStep {
    fn lane_advance_ceiling(&self, lane: &ScheduledLane) -> usize {
        if self.kind == GraphKind::Speculative {
            lane.tokens.min(self.packed_token_capacity)
        } else {
            lane.tokens
        }
    }

    pub fn validate_mixed(&self) -> Result<()> {
        if self.kind == GraphKind::Speculative {
            if self.draft_tokens == usize::MAX || self.token_capacity == 0
                || (self.token_capacity == 1 && self.draft_tokens != 0)
                || self.packed_token_capacity < self.batch_capacity
                || !(1..=REQUEST_LANES).contains(&self.batch_capacity)
                || self.lanes.is_empty() || self.lanes.len() > self.batch_capacity
                || self.lanes.iter().any(|lane| !(1..=self.token_capacity.min(self.draft_tokens + 1)).contains(&lane.tokens))
                || self.lanes.iter().enumerate().any(|(i, lane)| self.lanes[..i].iter().any(|other| other.request.slot == lane.request.slot)) {
                return Err("speculative lanes exceed their captured geometry".into());
            }
        } else if self.draft_tokens != 0 {
            return Err("proposal depth belongs only to speculative steps".into());
        }
        if matches!(self.kind, GraphKind::Prefill | GraphKind::TerminalPrefill)
            && self.batch_capacity >= 2
        {
            if !crate::execution::valid_packed_prefill_geometry(
                self.batch_capacity,
                self.token_capacity,
                self.packed_token_capacity,
                REQUEST_LANES,
                None,
            ) || self.lanes.is_empty()
                || self.lanes.len() > self.batch_capacity
                || self
                    .lanes
                    .iter()
                    .any(|lane| lane.tokens == 0 || lane.tokens > self.token_capacity)
                || self
                    .lanes
                    .iter()
                    .try_fold(0usize, |sum, lane| sum.checked_add(lane.tokens))
                    .is_none_or(|sum| sum > self.packed_token_capacity)
                || self.lanes.iter().enumerate().any(|(i, lane)| {
                    self.lanes[..i]
                        .iter()
                        .any(|other| other.request.slot == lane.request.slot)
                })
            {
                return Err("packed prefill lanes exceed their captured geometry".into());
            }
        } else if self.packed_token_capacity != 0
            && (self.kind != GraphKind::Speculative
                || self.packed_token_capacity < self.batch_capacity
                || self.packed_token_capacity
                    > self.batch_capacity.saturating_mul(self.token_capacity))
        {
            return Err("speculative physical token capacity is invalid".into());
        }
        match &self.mixed {
            None if self.kind != GraphKind::Mixed => Ok(()),
            Some(m)
                if self.kind == GraphKind::Mixed
                    && (2..=REQUEST_LANES).contains(&self.batch_capacity)
                    && !self.lanes.is_empty()
                    && self.lanes.len() <= self.batch_capacity
                    && m.prefill_capacity >= 64
                    && m.prefill_capacity.is_multiple_of(64)
                    && m.prefill_row.is_none_or(|row| row < self.lanes.len())
                    && self.token_capacity > 0
                    && (m.speculative || self.token_capacity == 1)
                    && self.lanes.iter().enumerate().all(|(row, lane)| {
                        lane.tokens > 0
                            && lane.tokens
                                <= if m.prefill_row == Some(row) {
                                    m.prefill_capacity
                                } else {
                                    self.token_capacity
                                }
                    }) =>
            {
                Ok(())
            }
            _ => Err("mixed step roles do not match its graph or lane capacities".into()),
        }
    }

    pub fn prefill_capacity(&self) -> usize {
        self.mixed.as_ref().map_or(0, |m| m.prefill_capacity)
    }

    pub fn lane_kind(&self, row: usize) -> GraphKind {
        match &self.mixed {
            Some(m) if m.prefill_row == Some(row) => GraphKind::Prefill,
            Some(m) if m.speculative => GraphKind::Speculative,
            Some(_) => GraphKind::Decode,
            None => self.kind,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CostFreshness {
    #[default]
    Unknown,
    Fresh,
    Stale,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TimingOrigin {
    #[default]
    Discovery,
    Ordinary,
    Refresh,
    Acceptance,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SubmittedTiming {
    pub retained_ns: u64,
    pub observed_at_ns: Option<u64>,
    pub freshness: CostFreshness,
    pub origin: TimingOrigin,
    pub credit_ns: f64,
    pub commit_ns: u64,
    pub selected_at_ns: u64,
    pub refresh_episode: Option<u64>,
}

#[derive(Clone, Copy, Debug, Default)]
struct SelectedCost {
    retained_ns: u64,
    observed_at_ns: Option<u64>,
    freshness: CostFreshness,
    selected_at_ns: u64,
}

/// An immutable selection with frozen estimates. Commit rechecks request state,
/// feedback barriers, and refresh eligibility without rerunning selection.
#[derive(Clone, Debug)]
pub struct ScheduledPlan {
    owner: Arc<()>,
    step: ScheduledStep,
    epochs: Vec<u64>,
    estimated_duration_ns: u64,
    selection_value_rate: f64,
    selection_log_scale: f64,
    origin: PlanOrigin,
    selected_cost: SelectedCost,
    checkpoint_plans: Vec<checkpoints::CapturePlan>,
    cold_seed_prefill: bool,
}

impl ScheduledPlan {
    pub fn estimated_duration_ns(&self) -> u64 {
        self.estimated_duration_ns
    }
    pub fn selection_value_rate(&self) -> f64 {
        self.selection_value_rate
    }
    pub fn selection_log_scale(&self) -> f64 {
        self.selection_log_scale
    }
}

struct Submission {
    step: ScheduledStep,
    expected_finish_ns: u64,
    estimated_duration_ns: u64,
    participants: [Option<service::ServiceParticipant>; REQUEST_LANES],
    expected_tokens: [f64; REQUEST_LANES],
    origin: PlanOrigin,
    timing: SubmittedTiming,
    cold_seed_prefill: bool,
}
impl std::ops::Deref for Submission {
    type Target = ScheduledStep;
    fn deref(&self) -> &Self::Target {
        &self.step
    }
}

impl std::ops::Deref for ScheduledPlan {
    type Target = ScheduledStep;

    fn deref(&self) -> &Self::Target {
        &self.step
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GeneratedToken {
    pub request: RequestHandle,
    pub token: u32,
    pub finished: bool,
}

struct RetiredRequest {
    image_slot: Option<usize>,
    pages: Vec<PageId>,
    snapshots: [Option<SnapshotId>; 5],
    slot: usize,
    through: Fence,
}
struct Slot {
    generation: u64,
    request: Option<LiveRequest>,
    retiring: bool,
}

/// Key for independent speculative forecast state (`DepthCalibration`, `population`,
/// `SurplusHistory`), pairing `(graph_variant_index, bound_core_parameters_hash)` so
/// variants sharing a graph variant (e.g. `Official` `steering_scale=0.0` vs `WARMIND`
/// `steering_scale=1.0`) calibrate and learn independently.
pub(in crate::scheduler) type ForecastKey = (u16, u64);

const MAX_EXTRA_FORECAST_BUCKETS: usize = 64;

/// Deterministic 64-bit hash over sorted bound `(name, f32)` core parameter pairs.
/// Returns `0` when empty (mapping single-model / parameter-free requests to `(variant, 0)`),
/// canonicalizes `-0.0` to `+0.0`, and guarantees a non-zero hash for non-empty sets.
pub(in crate::scheduler) fn core_parameters_hash<'a>(
    parameters: impl IntoIterator<Item = (&'a str, f32)>,
) -> u64 {
    let mut pairs: Vec<(&'a str, u32)> = parameters
        .into_iter()
        .map(|(name, value)| {
            let bits = if value == 0.0 {
                0.0f32.to_bits()
            } else {
                value.to_bits()
            };
            (name, bits)
        })
        .collect();
    if pairs.is_empty() {
        return 0;
    }
    pairs.sort_unstable_by(|a, b| a.0.cmp(b.0));
    let mut hash = 0xcbf29ce484222325u64;
    for (name, bits) in pairs {
        for &byte in name.as_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x100000001b3);
        }
        hash ^= 0xff;
        hash = hash.wrapping_mul(0x100000001b3);
        for byte in bits.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x100000001b3);
        }
    }
    if hash == 0 { 1 } else { hash }
}

/// A validated request with its prefix history and GPU cache lookup, before any
/// reservation. The worker consults the host store between `plan_admission` and
/// `admit_planned`.
#[derive(Clone)]
pub struct AdmissionPlan {
    history: PrefixHistory,
    lookup: Lookup,
    core_parameters: crate::model::CoreParameters,
    core_parameters_hash: u64,
    variant: u16,
}

impl AdmissionPlan {
    pub fn history(&self) -> &PrefixHistory {
        &self.history
    }
    /// Consumed count of the GPU checkpoint the lookup matched; zero on a miss.
    pub fn resident_tokens(&self) -> u64 {
        self.lookup.consumed_tokens
    }
    pub fn variant(&self) -> u16 {
        self.variant
    }
}

/// A host record chain the worker chose to restore above the plan's GPU hit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InboundRequest {
    pub key: PrefixKey,
    pub consumed_tokens: u64,
    /// Complete pages at `consumed_tokens` minus complete pages at the plan's
    /// resident count.
    pub pages: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Admitted {
    pub handle: RequestHandle,
    /// Destination ids of the restore this admission started; `None` when the
    /// request joined a restore already in flight or needs none.
    pub ticket: Option<InboundTicket>,
}

/// Scheduler-owned destination of one host-to-GPU restore. Its pages, snapshot,
/// and pin on the GPU ancestor outlive the requests waiting for it.
struct Ticket {
    parent: Option<CheckpointId>,
    pages: Vec<PageId>,
    snapshot: SnapshotId,
    history: PrefixHistory,
    waiters: Vec<(RequestHandle, bool)>,
    demand_epoch: u64,
    role: RetentionRole,
    variant: u16,
}

#[derive(Clone, Default)]
struct VariantCatalog {
    speculative_catalog: Vec<(usize, Vec<usize>)>,
    prefill_catalog: Vec<usize>,
    terminal_prefill_catalog: Vec<usize>,
    terminal_prefill_window: usize,
    scored_prefill_catalog: Vec<usize>,
    packed_prefill_catalog: Vec<(GraphKind, usize, usize, usize)>,
    mixed_catalog: Vec<(usize, usize, usize)>,
}

pub struct RequestScheduler {
    plan_owner: Arc<()>,
    limits: SchedulerLimits,
    capabilities: SchedulerCapabilities,
    identity: [u8; 32],
    graph_variants: Vec<String>,
    variant_scoped_kinds: [bool; 11],
    variant_core_parameters: BTreeMap<String, BTreeSet<String>>,
    extra_variant_catalogs: Vec<VariantCatalog>,
    extra_forecasts: HashMap<ForecastKey, rounds::Forecasts>,
    neutral_forecasts: rounds::Forecasts,
    cache: PrefixCheckpointCache,
    slots: Vec<Slot>,
    free_pages: BTreeSet<PageId>,
    free_image_slots: BTreeSet<usize>,
    free_snapshots: BTreeSet<SnapshotId>,
    snapshot_pages: Vec<std::ops::Range<u32>>,
    page_snapshot_refs: Vec<u32>,
    freeable_prefix_scratch: std::cell::RefCell<Vec<i32>>,
    projection_scratch: std::cell::RefCell<cache_memory::ProjectionScratch>,
    retired: Vec<RetiredRequest>,
    submissions: BTreeMap<Fence, Submission>,
    completed: Fence,
    submitted: Fence,
    now_ns: u64,
    policy: PolicyConfig,
    candidates: std::cell::RefCell<Vec<policy::Candidate>>,
    checkpoint_selections: std::cell::RefCell<Option<checkpoints::SelectionCache>>,
    stats: SchedulerStats,
    speculative_widths: Vec<usize>,
    speculative_fixed_width: Option<usize>,
    speculative_catalog: Vec<(usize, Vec<usize>)>,
    prefill_catalog: Vec<usize>,
    terminal_prefill_catalog: Vec<usize>,
    terminal_prefill_window: usize,
    scored_prefill_catalog: Vec<usize>,
    packed_prefill_catalog: Vec<(GraphKind, usize, usize, usize)>,
    mixed_catalog: Vec<(usize, usize, usize)>,
    forecasts: rounds::Forecasts,
    costs: cost::ActionCosts,
    snapshot_discovery: Option<RequestHandle>,
    refresh: refresh::RefreshState,
    tickets: HashMap<PrefixKey, Ticket>,
    track_publications: bool,
    publications: Vec<CheckpointId>,
    offered_publications: BTreeSet<CheckpointId>,
    pending_reoffers: BTreeSet<CheckpointId>,
    /// Completion refreshes in retirement order, including repeated keys.
    /// The worker drains them on each host-store service pass.
    reused: Vec<PrefixKey>,
    track_evictions: bool,
    evictions: Vec<EvictedCheckpoint>,
    evictions_lost: bool,
    /// Offered ancestors compacted into each surviving live checkpoint, kept
    /// until the checkpoint leaves the cache so unready or deferred heirs carry
    /// compaction lineage to host stores on later publication.
    compacted_ancestors: HashMap<CheckpointId, Vec<PrefixKey>>,
    admissions: u64,
}

fn validate_state_slot_extent(limits: &SchedulerLimits, rows: usize) -> Result<()> {
    let extent = limits.max_active.checked_mul(rows)
        .and_then(|live| live.checked_add(1))
        .and_then(|live| live.checked_add(limits.snapshots as usize));
    if rows == 0 || extent.is_none_or(|extent| extent - 1 > u32::MAX as usize) {
        return Err("execution and snapshot state rows exceed state-slot identifiers".into());
    }
    Ok(())
}

impl RequestScheduler {
    pub fn new(
        identity: [u8; 32],
        limits: SchedulerLimits,
        capabilities: SchedulerCapabilities,
    ) -> Result<Self> {
        limits.validate_prefill()?;
        capabilities.vision.validate()?;
        crate::model::contract::validate_core_parameter_declarations(&capabilities.core_parameters)?;
        if capabilities.completion_token_capacity == 0
            || capabilities.draft_pages_per_request > limits.pages as usize
            || capabilities.vocabulary == 0
            || capabilities.vocabulary > i32::MAX as usize
        {
            return Err("invalid model scheduling capabilities".into());
        }

        if !(1..=REQUEST_LANES).contains(&limits.request_slots)
            || limits.max_active > limits.request_slots
            || !(1..=REQUEST_LANES).contains(&limits.max_active)
            || limits.max_sequence_tokens == 0
            || limits.pages == 0
            || limits.max_sequence_tokens > i64::MAX as usize
        {
            return Err("invalid live request capacities".into());
        }
        validate_state_slot_extent(&limits, capabilities.state_rows_per_request.unwrap_or(1))?;
        let cache = PrefixCheckpointCache::new(
            identity,
            limits.pages,
            limits.snapshots,
            capabilities.page_tokens,
        )?;
        let forecasts = rounds::Forecasts::new(capabilities.completion_token_capacity);
        let neutral_forecasts = rounds::Forecasts::new(capabilities.completion_token_capacity);
        Ok(Self {
            plan_owner: Arc::new(()),
            limits,
            free_image_slots: (0..capabilities.vision.feature_slots).collect(),
            capabilities,
            identity,
            graph_variants: vec![String::new()],
            variant_scoped_kinds: [false; 11],
            variant_core_parameters: BTreeMap::new(),
            extra_variant_catalogs: Vec::new(),
            extra_forecasts: HashMap::new(),
            neutral_forecasts,
            cache,
            slots: (0..limits.max_active)
                .map(|_| Slot {
                    generation: 0,
                    request: None,
                    retiring: false,
                })
                .collect(),
            free_pages: (0..limits.pages).map(PageId).collect(),
            free_snapshots: (0..limits.snapshots).map(SnapshotId).collect(),
            snapshot_pages: Vec::new(),
            page_snapshot_refs: vec![0; limits.pages as usize],
            freeable_prefix_scratch: std::cell::RefCell::new(Vec::new()),
            projection_scratch: std::cell::RefCell::new(
                cache_memory::ProjectionScratch::default(),
            ),
            retired: Vec::new(),
            submissions: BTreeMap::new(),
            completed: Fence(0),
            submitted: Fence(0),
            now_ns: 0,
            policy: PolicyConfig::default(),
            candidates: policy::scratch(),
            checkpoint_selections: Default::default(),
            stats: SchedulerStats::default(),
            speculative_widths: Vec::new(),
            speculative_fixed_width: None,
            speculative_catalog: Default::default(),
            prefill_catalog: prefill_capacities(limits.prefill_chunk_size).collect(),
            terminal_prefill_catalog: Vec::new(),
            terminal_prefill_window: 0,
            scored_prefill_catalog: Vec::new(),
            packed_prefill_catalog: Vec::new(),
            mixed_catalog: Vec::new(),
            forecasts,
            costs: cost::ActionCosts::default(),
            snapshot_discovery: None,
            refresh: refresh::RefreshState::default(),
            tickets: HashMap::new(),
            track_publications: false,
            publications: Vec::new(),
            offered_publications: BTreeSet::new(),
            pending_reoffers: BTreeSet::new(),
            reused: Vec::new(),
            track_evictions: false,
            evictions: Vec::new(),
            evictions_lost: false,
            compacted_ancestors: HashMap::new(),
            admissions: 0,
        })
    }

    pub(super) fn graph_variant_count(&self) -> usize {
        self.graph_variants.len()
    }

    pub(super) fn is_kind_variant_scoped(&self, kind: GraphKind) -> bool {
        self.variant_scoped_kinds[cost::kind_index(kind)]
    }

    pub(super) fn step_variant_for(&self, kind: GraphKind, variant: u16) -> Option<u16> {
        self.is_kind_variant_scoped(kind).then_some(variant)
    }

    /// Configures per-graph-variant bound core parameters so prefix-cache keys ignore
    /// core parameters that no text-forward graph of a given variant consumes.
    pub fn configure_variant_core_parameters(
        &mut self,
        bindings: BTreeMap<String, BTreeSet<String>>,
    ) -> Result<()> {
        if self.submitted != Fence(0) || self.slots.iter().any(|s| s.request.is_some()) {
            return Err("variant core parameters must be configured before admission".into());
        }
        self.variant_core_parameters = bindings;
        Ok(())
    }

    pub(in crate::scheduler) fn forecasts_for_key(&self, key: ForecastKey) -> &rounds::Forecasts {
        if key == (0, 0) {
            &self.forecasts
        } else {
            self.extra_forecasts
                .get(&key)
                .unwrap_or(&self.neutral_forecasts)
        }
    }

    pub(in crate::scheduler) fn forecasts_for_key_mut(
        &mut self,
        key: ForecastKey,
    ) -> &mut rounds::Forecasts {
        if key == (0, 0) {
            return &mut self.forecasts;
        }
        if !self.extra_forecasts.contains_key(&key)
            && self.extra_forecasts.len() >= MAX_EXTRA_FORECAST_BUCKETS
        {
            let active_keys: BTreeSet<ForecastKey> = self
                .slots
                .iter()
                .filter_map(|slot| slot.request.as_ref().map(LiveRequest::forecast_key))
                .collect();
            if let Some(&evict_key) = self
                .extra_forecasts
                .keys()
                .find(|k| !active_keys.contains(k))
            {
                self.extra_forecasts.remove(&evict_key);
            }
        }
        let cap = self.capabilities.completion_token_capacity;
        self.extra_forecasts
            .entry(key)
            .or_insert_with(|| rounds::Forecasts::new(cap))
    }

    pub(super) fn prefill_catalog_for(&self, variant: u16, kind: GraphKind) -> &[usize] {
        if variant == 0 {
            match kind {
                GraphKind::ScoredPrefill => &self.scored_prefill_catalog,
                GraphKind::TerminalPrefill => &self.terminal_prefill_catalog,
                _ => &self.prefill_catalog,
            }
        } else if let Some(catalog) = self.extra_variant_catalogs.get(variant as usize - 1) {
            match kind {
                GraphKind::ScoredPrefill => &catalog.scored_prefill_catalog,
                GraphKind::TerminalPrefill => &catalog.terminal_prefill_catalog,
                _ => &catalog.prefill_catalog,
            }
        } else {
            &[]
        }
    }

    pub(super) fn mixed_catalog_for(&self, variant: u16) -> &[(usize, usize, usize)] {
        if variant == 0 {
            &self.mixed_catalog
        } else {
            self.extra_variant_catalogs
                .get(variant as usize - 1)
                .map_or(&[], |c| c.mixed_catalog.as_slice())
        }
    }

    pub(super) fn packed_prefill_catalog_for(&self, variant: u16) -> &[(GraphKind, usize, usize, usize)] {
        if variant == 0 {
            &self.packed_prefill_catalog
        } else {
            self.extra_variant_catalogs
                .get(variant as usize - 1)
                .map_or(&[], |c| c.packed_prefill_catalog.as_slice())
        }
    }

    pub(super) fn speculative_catalog_for(&self, variant: u16) -> &[(usize, Vec<usize>)] {
        if variant == 0 {
            &self.speculative_catalog
        } else {
            self.extra_variant_catalogs
                .get(variant as usize - 1)
                .map_or(&[], |c| c.speculative_catalog.as_slice())
        }
    }

    pub(crate) fn variant_speculative(&self, variant: u16) -> bool {
        if self.speculative_widths.is_empty() {
            return false;
        }
        if self.extra_variant_catalogs.is_empty() && !self.is_kind_variant_scoped(GraphKind::Speculative) {
            return true;
        }
        !self.speculative_catalog_for(variant).is_empty()
    }

    pub(super) fn speculative_widths_for_variant(&self, variant: u16, batch: usize) -> &[usize] {
        let catalog = self.speculative_catalog_for(variant);
        catalog
            .binary_search_by_key(&batch, |&(b, _)| b)
            .map_or(&[], |index| catalog[index].1.as_slice())
    }

    pub(super) fn terminal_prefill_window_for(&self, variant: u16) -> usize {
        if variant == 0 {
            self.terminal_prefill_window
        } else {
            self.extra_variant_catalogs
                .get(variant as usize - 1)
                .map_or(0, |c| c.terminal_prefill_window)
        }
    }

    pub fn execution_width(&self) -> usize {
        self.speculative_catalog
            .iter()
            .flat_map(|(_, widths)| widths)
            .copied()
            .chain(self.mixed_catalog.iter().map(|(_, width, _)| *width))
            .chain(self.extra_variant_catalogs.iter().flat_map(|c| {
                c.speculative_catalog
                    .iter()
                    .flat_map(|(_, widths)| widths)
                    .copied()
                    .chain(c.mixed_catalog.iter().map(|(_, width, _)| *width))
            }))
            .max()
            .unwrap_or(1)
    }

    /// Execution state rows each active request holds, from its first state slot on.
    pub fn execution_rows(&self) -> usize {
        self.capabilities
            .state_rows_per_request
            .unwrap_or_else(|| self.execution_width())
    }

    pub fn prefill_graphs(&mut self, capacities: &[usize]) -> Result<()> {
        if self.submitted != Fence(0) || self.slots.iter().any(|s| s.request.is_some()) {
            return Err("prefill graphs must be selected before admission".into());
        }
        let mut catalog = capacities.to_vec();
        catalog.sort_unstable();
        if catalog.last() != Some(&self.limits.prefill_chunk_size)
            || catalog.iter().any(|n| *n == 0 || !n.is_multiple_of(64))
            || catalog.windows(2).any(|pair| pair[0] == pair[1])
        {
            return Err(
                "prefill graphs must be distinct aligned capacities covering the chunk size".into(),
            );
        }
        self.prefill_catalog = catalog;
        self.recompute_terminal_prefill_window();
        Ok(())
    }

    pub fn scored_prefill_graphs(&mut self, capacities: &[usize]) -> Result<()> {
        if self.submitted != Fence(0) || self.slots.iter().any(|s| s.request.is_some()) {
            return Err("scored prefill graphs must be selected before admission".into());
        }
        let mut catalog = capacities.to_vec();
        catalog.sort_unstable();
        if !catalog.is_empty() && (catalog.last() != Some(&self.limits.prefill_chunk_size)
            || catalog.iter().any(|n| *n == 0 || !n.is_multiple_of(64))
            || catalog.windows(2).any(|p| p[0] == p[1])) {
            return Err("scored prefill capacities must cover the chunk size".into());
        }
        self.scored_prefill_catalog = catalog;
        Ok(())
    }

    pub fn terminal_prefill_graphs(&mut self, capacities: &[usize]) -> Result<()> {
        if self.submitted != Fence(0) || self.slots.iter().any(|s| s.request.is_some()) {
            return Err("terminal prefill graphs must be selected before admission".into());
        }
        let mut catalog = capacities.to_vec();
        catalog.sort_unstable();
        if catalog.iter().any(|n| {
            *n == 0 || !n.is_multiple_of(64) || *n > self.limits.prefill_chunk_size
        }) || catalog.windows(2).any(|p| p[0] == p[1])
        {
            return Err(
                "terminal prefill capacities must be distinct aligned capacities within the chunk size"
                    .into(),
            );
        }
        self.terminal_prefill_catalog = catalog;
        self.recompute_terminal_prefill_window();
        Ok(())
    }

    pub fn packed_prefill_graphs(
        &mut self,
        shapes: &[(GraphKind, usize, usize, usize)],
    ) -> Result<()> {
        if self.submitted != Fence(0) || self.slots.iter().any(|s| s.request.is_some()) {
            return Err("packed prefill graphs must be selected before admission".into());
        }
        let mut catalog = shapes.to_vec();
        catalog.sort_unstable_by_key(|&(kind, batch, width, packed)| {
            (kind as u8, batch, width, packed)
        });
        if catalog.iter().any(|&(kind, batch, width, packed)| {
            !matches!(kind, GraphKind::Prefill | GraphKind::TerminalPrefill)
                || !crate::execution::valid_packed_prefill_geometry(
                    batch,
                    width,
                    packed,
                    self.limits.request_slots,
                    Some(self.limits.prefill_chunk_size),
                )
        }) || catalog.windows(2).any(|pair| pair[0] == pair[1])
        {
            return Err(
                "packed prefill shapes must be distinct aligned multi-request capacities within the chunk size"
                    .into(),
            );
        }
        self.packed_prefill_catalog = catalog;
        Ok(())
    }

    fn recompute_terminal_prefill_window(&mut self) {
        self.terminal_prefill_window = if self.terminal_prefill_catalog.is_empty() {
            0
        } else {
            self.prefill_catalog
                .iter()
                .copied()
                .filter(|capacity| self.terminal_prefill_catalog.binary_search(capacity).is_err())
                .max()
                .unwrap_or(0)
        };
    }

    pub(super) fn is_non_terminal_prefill_for(&self, variant: u16, kind: GraphKind, capacity: usize) -> bool {
        kind == GraphKind::Prefill
            && self
                .prefill_catalog_for(variant, GraphKind::TerminalPrefill)
                .binary_search(&capacity)
                .is_ok()
    }

    pub(super) fn is_non_terminal_prefill_step_for(
        &self,
        variant: u16,
        kind: GraphKind,
        batch: usize,
        capacity: usize,
        packed: usize,
    ) -> bool {
        if batch <= 1 {
            self.is_non_terminal_prefill_for(variant, kind, capacity)
        } else {
            kind == GraphKind::Prefill
                && self
                    .packed_prefill_catalog_for(variant)
                    .binary_search_by_key(
                        &(GraphKind::TerminalPrefill as u8, batch, capacity, packed),
                        |&(k, b, w, p)| (k as u8, b, w, p),
                    )
                    .is_ok()
        }
    }

    pub(super) fn prefill_cursor(request: &LiveRequest) -> usize {
        request.scheduled_consumed.max(request.consumed_tokens) as usize
    }

    pub(super) fn resolve_prefill_kind(
        &self,
        request: &LiveRequest,
        capacity: usize,
        work: usize,
        cut: Option<usize>,
    ) -> GraphKind {
        self.resolve_prefill_kind_from(request, Self::prefill_cursor(request), capacity, work, cut)
    }

    pub(super) fn resolve_prefill_kind_from(
        &self,
        request: &LiveRequest,
        start: usize,
        capacity: usize,
        work: usize,
        cut: Option<usize>,
    ) -> GraphKind {
        if request.prompt_logprobs {
            return GraphKind::ScoredPrefill;
        }
        let next_stop = cut
            .unwrap_or(request.prompt_tokens)
            .min(request.prefill_limit())
            .min(request.prompt_tokens);
        let end = start.saturating_add(work);
        let window = self.terminal_prefill_window_for(request.variant);
        let needs_terminal =
            end >= next_stop || (window > 0 && next_stop.saturating_sub(end) <= window);
        let terminal_catalog = self.prefill_catalog_for(request.variant, GraphKind::TerminalPrefill);
        if terminal_catalog.binary_search(&capacity).is_err() {
            return if request.deferred_prefill {
                GraphKind::TerminalPrefill
            } else {
                GraphKind::Prefill
            };
        }
        if needs_terminal {
            GraphKind::TerminalPrefill
        } else {
            GraphKind::Prefill
        }
    }

    pub(super) fn prefill_requires_terminal_completion(
        &self,
        request: &LiveRequest,
        cut: Option<usize>,
    ) -> bool {
        self.prefill_requires_terminal_completion_from(request, Self::prefill_cursor(request), cut)
    }

    pub(super) fn prefill_requires_terminal_completion_from(
        &self,
        request: &LiveRequest,
        start: usize,
        cut: Option<usize>,
    ) -> bool {
        let terminal_catalog = self.prefill_catalog_for(request.variant, GraphKind::TerminalPrefill);
        let prefill_catalog = self.prefill_catalog_for(request.variant, GraphKind::Prefill);
        if request.prompt_logprobs || terminal_catalog.is_empty() {
            return false;
        }
        let next_stop = cut
            .unwrap_or(request.prompt_tokens)
            .min(request.prefill_limit())
            .min(request.prompt_tokens);
        let remaining = next_stop.saturating_sub(start);
        if remaining == 0 {
            return false;
        }
        if request.deferred_prefill {
            let Some(&max_terminal) = terminal_catalog.last() else {
                return false;
            };
            return self.prefill_work_from(request, start, max_terminal, cut) >= remaining;
        }
        let Some(&max_capacity) = prefill_catalog.last() else {
            return false;
        };
        if self.prefill_work_from(request, start, max_capacity, cut) < remaining {
            return false;
        }
        let Some(&smallest_fit) = prefill_catalog.iter().find(|&&cap| cap >= remaining) else {
            return false;
        };
        terminal_catalog
            .binary_search(&smallest_fit)
            .is_ok()
    }

    /// Whether no legal non-terminal `Prefill` capacity can advance `request` from `start`.
    /// Terminal-capable `Prefill` shapes absent from `terminal_prefill_catalog` remain legal
    /// when `!request.deferred_prefill`, alongside terminal-catalog chunks that stop before
    /// the tail-protection window and `next_stop`.
    pub(super) fn prefill_must_complete_terminally_from(
        &self,
        request: &LiveRequest,
        start: usize,
        cut: Option<usize>,
    ) -> bool {
        if !self.prefill_requires_terminal_completion_from(request, start, cut) {
            return false;
        }
        let catalog = if request.deferred_prefill {
            self.prefill_catalog_for(request.variant, GraphKind::TerminalPrefill)
        } else {
            self.prefill_catalog_for(request.variant, GraphKind::Prefill)
        };
        let limit = if request.deferred_prefill {
            0
        } else {
            self.terminal_prefill_window_for(request.variant)
        };
        for &capacity in catalog {
            let work = self.prefill_work_from(request, start, capacity, cut);
            if work == 0 {
                continue;
            }
            if self.resolve_prefill_kind_from(request, start, capacity, work, cut)
                == GraphKind::Prefill
            {
                return false;
            }
            if capacity >= limit {
                return true;
            }
        }
        true
    }

    pub(super) fn has_active_age_priced_stream(&self) -> bool {
        self.slots.iter().filter_map(|s| s.request.as_ref()).any(|r| {
            if policy::terminal_cleanup(r) {
                self.policy.terminal_age_price > 0.0
            } else {
                self.policy.decode_age_price > 0.0
                    && matches!(r.phase, RequestPhase::Decode | RequestPhase::Resume)
            }
        })
    }

    /// True when at least one active, non-preempted decode/resume stream is running
    /// under an interactive age-priced policy (`decode_age_price > 0.0`).
    pub(super) fn has_active_decode_stream(&self) -> bool {
        self.policy.decode_age_price > 0.0
            && self.slots.iter().filter_map(|s| s.request.as_ref()).any(|r| {
                !r.preempted && matches!(r.phase, RequestPhase::Decode | RequestPhase::Resume)
            })
    }

    /// Dynamic standalone prefill chunk token cap while an active decode stream is
    /// running, choosing the largest available catalog capacity `<= cap`. Returns
    /// `None` when `active_decode_prefill_chunk_cap` is disabled, when no active decode
    /// stream is present, when throughput-only policy disables decode age pricing, or
    /// when the catalog has no capacity `<= cap`.
    pub(super) fn decode_capped_prefill_limit(
        &self,
        variant: u16,
        kind: GraphKind,
    ) -> Option<usize> {
        let cap = self.policy.active_decode_prefill_chunk_cap?;
        if !self.has_active_decode_stream() {
            return None;
        }
        self.prefill_catalog_for(variant, kind)
            .iter()
            .copied()
            .filter(|&c| c <= cap)
            .max()
    }

    pub(super) fn prefill_requires_terminal_completion_for_age(
        &self,
        request: &LiveRequest,
        cut: Option<usize>,
        age_price: f64,
    ) -> bool {
        if age_price > 0.0 {
            self.prefill_must_complete_terminally_from(
                request,
                Self::prefill_cursor(request),
                cut,
            )
        } else {
            self.prefill_requires_terminal_completion(request, cut)
        }
    }

    pub fn snapshot_slot(&self, snapshot: SnapshotId) -> StateSlotId {
        StateSlotId((1 + self.limits.max_active * self.execution_rows()) as u32 + snapshot.0)
    }

    /// Each shape supplies (physical rows, decode width, prompt capacity).
    pub fn mixed_graphs(&mut self, shapes: &[(usize, usize, usize)]) -> Result<()> {
        if self.submitted != Fence(0) || self.slots.iter().any(|s| s.request.is_some()) {
            return Err("mixed graphs must be selected before admission".into());
        }
        let mut catalog = shapes.to_vec();
        catalog.sort_unstable();
        if catalog.windows(2).any(|s| s[0] == s[1])
            || catalog.iter().any(|&(batch, width, prefill)| {
                !(2..=self.limits.request_slots).contains(&batch)
                    || prefill == 0
                    || !prefill.is_multiple_of(64)
                    || prefill > self.limits.prefill_chunk_size
                    || prefill.saturating_add(batch.saturating_sub(1).saturating_mul(width))
                        > i32::MAX as usize
                    || if self.speculative_widths.is_empty() {
                        width != 1
                    } else {
                        !self.speculative_widths.contains(&width)
                            || self.speculative_fixed_width.is_some_and(|w| w != width && width != 1)
                    }
            })
        {
            return Err("mixed graph shape is duplicated or outside runtime limits".into());
        }
        if let Some(fixed) = self.speculative_fixed_width {
            catalog.retain(|&(batch, width, _)| width == fixed
                || !shapes.iter().any(|&(b, w, _)| b == batch && w == fixed));
        }
        self.mixed_catalog = catalog;
        Ok(())
    }

    pub fn enable_speculation(&mut self, widths: &[usize]) -> Result<()> {
        speculation::validate_widths(widths)?;
        if widths.iter().any(|&width| width > self.capabilities.completion_token_capacity) {
            return Err("speculative widths exceed completion capacity".into());
        }
        if self.slots.iter().any(|s| s.request.is_some())
            || self.submitted != Fence(0)
            || !self.mixed_catalog.is_empty()
        {
            return Err("speculation must be configured before mixed graphs and admission".into());
        }
        validate_state_slot_extent(&self.limits, self.capabilities.state_rows_per_request
            .unwrap_or_else(|| widths.last().copied().unwrap_or(1)))?;
        self.speculative_widths = widths.to_vec();
        self.refresh_speculative_catalog();
        Ok(())
    }
    pub fn fixed_speculative_width(&mut self, width: Option<usize>) -> Result<()> {
        if self.submitted != Fence(0)
            || !self.mixed_catalog.is_empty()
            || self.slots.iter().any(|s| s.request.is_some())
            || width.is_some_and(|w| !self.speculative_widths.contains(&w))
        {
            return Err(
                "fixed speculative width must be prepared and configured before admission".into(),
            );
        }
        self.speculative_fixed_width = width;
        self.refresh_speculative_catalog();
        Ok(())
    }
    fn refresh_speculative_catalog(&mut self) {
        let variant = self.step_variant_for(GraphKind::Speculative, 0);
        self.speculative_catalog = speculation::graph_catalog(
            self.costs.batches(variant, GraphKind::Speculative),
            &self.speculative_widths,
            self.speculative_fixed_width,
            self.limits.request_slots,
        );
    }
    /// Restricts scheduling to graph shapes present in the loaded execution manifest.
    pub fn speculative_graphs(&mut self, shapes: &[(usize, usize)]) -> Result<()> {
        if self.submitted != Fence(0) || self.slots.iter().any(|s| s.request.is_some()) {
            return Err("speculative graphs must be selected before admission".into());
        }
        let mut catalog: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
        for &(batch, width) in shapes {
            if !(1..=self.limits.request_slots).contains(&batch)
                || !self.speculative_widths.contains(&width)
                || self
                    .speculative_fixed_width
                    .is_some_and(|fixed| fixed != width && width != 1)
            {
                return Err("loaded speculative shape is outside runtime limits".into());
            }
            let widths = catalog.entry(batch).or_default();
            if widths.contains(&width) {
                return Err("duplicate speculative graph shape".into());
            }
            widths.push(width);
        }
        for widths in catalog.values_mut() {
            widths.sort_unstable();
            if let Some(fixed) = self.speculative_fixed_width.filter(|fixed| widths.contains(fixed)) {
                widths.retain(|w| *w == fixed);
            }
        }
        if !self.speculative_widths.is_empty() && catalog.is_empty() {
            return Err("missing speculative graph for a runtime batch capacity".into());
        }
        self.speculative_catalog = catalog.into_iter().collect();
        Ok(())
    }

    pub fn graph_durations(&mut self, graphs: &[crate::execution::GraphDescriptor]) -> Result<()> {
        if self.submitted != Fence(0) || self.slots.iter().any(|s| s.request.is_some()) {
            return Err("graph durations must be configured before admission".into());
        }
        self.costs = cost::ActionCosts::prepared_with_variants(
            &self.graph_variants,
            &self.variant_scoped_kinds,
            graphs,
            self.capabilities.completion_token_capacity,
        )?;
        self.costs
            .advance_to(self.now_ns, self.policy.estimate_ttl_ns);
        // Each graph contributes at most one candidate per request slot.
        self.candidates = std::cell::RefCell::new(Vec::with_capacity(self.costs.len() * REQUEST_LANES));
        if !self.speculative_widths.is_empty() && self.speculative_catalog.is_empty() {
            self.refresh_speculative_catalog();
        }
        Ok(())
    }

    /// Configures ordered graph variants, per-variant catalogs, independent timing tables,
    /// and independent speculative forecasts from a prepared manifest's graphs.
    pub fn configure_variants(
        &mut self,
        variants: &[&str],
        graphs: &[crate::execution::GraphDescriptor],
    ) -> Result<()> {
        if self.submitted != Fence(0) || self.slots.iter().any(|s| s.request.is_some()) {
            return Err("model variants must be configured before admission".into());
        }
        let mut ordered = Vec::new();
        for &v in variants {
            if v.trim() != v {
                return Err("model variant must not contain surrounding whitespace".into());
            }
            if !ordered.iter().any(|existing: &String| existing == v) {
                ordered.push(v.to_owned());
            }
        }
        if ordered.is_empty() {
            ordered.push(String::new());
        }
        if ordered.len() > u16::MAX as usize {
            return Err("too many model variants".into());
        }
        let mut scoped = [false; 11];
        for graph in graphs {
            if !ordered.iter().any(|v| v == &graph.variant) {
                return Err(format!(
                    "graph {:?} references undeclared variant {:?}",
                    graph.name, graph.variant
                )
                .into());
            }
            if !graph.variant.is_empty() {
                scoped[cost::kind_index(graph.kind)] = true;
            }
        }
        self.graph_variants = ordered;
        self.variant_scoped_kinds = scoped;
        self.extra_forecasts.clear();
        self.costs = cost::ActionCosts::prepared_with_variants(
            &self.graph_variants,
            &self.variant_scoped_kinds,
            graphs,
            self.capabilities.completion_token_capacity,
        )?;
        self.costs
            .advance_to(self.now_ns, self.policy.estimate_ttl_ns);
        self.candidates =
            std::cell::RefCell::new(Vec::with_capacity(self.costs.len() * REQUEST_LANES));

        let build_catalog = |variant_name: &str| -> Result<VariantCatalog> {
            let match_variant = |kind: GraphKind, g_variant: &str| -> bool {
                if scoped[cost::kind_index(kind)] {
                    g_variant == variant_name
                } else {
                    g_variant.is_empty()
                }
            };
            let mut prefill: Vec<usize> = graphs
                .iter()
                .filter(|g| {
                    g.kind == GraphKind::Prefill
                        && g.batch_capacity == 1
                        && match_variant(g.kind, &g.variant)
                })
                .map(|g| g.token_capacity)
                .collect();
            prefill.sort_unstable();
            if prefill.last() != Some(&self.limits.prefill_chunk_size)
                || prefill.iter().any(|n| *n == 0 || !n.is_multiple_of(64))
                || prefill.windows(2).any(|p| p[0] == p[1])
            {
                return Err(
                    "prefill graphs must be distinct aligned capacities covering the chunk size"
                        .into(),
                );
            }
            let mut scored: Vec<usize> = graphs
                .iter()
                .filter(|g| g.kind == GraphKind::ScoredPrefill && match_variant(g.kind, &g.variant))
                .map(|g| g.token_capacity)
                .collect();
            scored.sort_unstable();
            if !scored.is_empty()
                && (scored.last() != Some(&self.limits.prefill_chunk_size)
                    || scored.iter().any(|n| *n == 0 || !n.is_multiple_of(64))
                    || scored.windows(2).any(|p| p[0] == p[1]))
            {
                return Err("scored prefill capacities must cover the chunk size".into());
            }
            let mut terminal: Vec<usize> = graphs
                .iter()
                .filter(|g| {
                    g.kind == GraphKind::TerminalPrefill
                        && g.batch_capacity == 1
                        && match_variant(g.kind, &g.variant)
                })
                .map(|g| g.token_capacity)
                .collect();
            terminal.sort_unstable();
            if terminal
                .iter()
                .any(|n| *n == 0 || !n.is_multiple_of(64) || *n > self.limits.prefill_chunk_size)
                || terminal.windows(2).any(|p| p[0] == p[1])
            {
                return Err(
                    "terminal prefill capacities must be distinct aligned capacities within the chunk size"
                        .into(),
                );
            }
            let mut packed_prefill: Vec<(GraphKind, usize, usize, usize)> = graphs
                .iter()
                .filter(|g| {
                    matches!(g.kind, GraphKind::Prefill | GraphKind::TerminalPrefill)
                        && g.batch_capacity >= 2
                        && match_variant(g.kind, &g.variant)
                })
                .map(|g| (g.kind, g.batch_capacity, g.token_capacity, g.packed_token_capacity))
                .collect();
            packed_prefill.sort_unstable_by_key(|&(kind, batch, width, packed)| {
                (kind as u8, batch, width, packed)
            });
            if packed_prefill.iter().any(|&(_kind, batch, width, packed)| {
                !crate::execution::valid_packed_prefill_geometry(
                    batch,
                    width,
                    packed,
                    self.limits.request_slots,
                    Some(self.limits.prefill_chunk_size),
                )
            }) || packed_prefill.windows(2).any(|pair| pair[0] == pair[1])
            {
                return Err(
                    "packed prefill shapes must be distinct aligned multi-request capacities within the chunk size"
                        .into(),
                );
            }
            let terminal_window = if terminal.is_empty() {
                0
            } else {
                prefill
                    .iter()
                    .copied()
                    .filter(|cap| terminal.binary_search(cap).is_err())
                    .max()
                    .unwrap_or(0)
            };
            let mut spec_map: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
            for g in graphs.iter().filter(|g| {
                g.kind == GraphKind::Speculative && match_variant(g.kind, &g.variant)
            }) {
                if !(1..=self.limits.request_slots).contains(&g.batch_capacity)
                    || !self.speculative_widths.contains(&g.token_capacity)
                    || self
                        .speculative_fixed_width
                        .is_some_and(|fixed| fixed != g.token_capacity && g.token_capacity != 1)
                {
                    return Err("loaded speculative shape is outside runtime limits".into());
                }
                let widths = spec_map.entry(g.batch_capacity).or_default();
                if !widths.contains(&g.token_capacity) {
                    widths.push(g.token_capacity);
                }
            }
            for widths in spec_map.values_mut() {
                widths.sort_unstable();
                if let Some(fixed) = self
                    .speculative_fixed_width
                    .filter(|fixed| widths.contains(fixed))
                {
                    widths.retain(|w| *w == fixed);
                }
            }
            let speculative_catalog: Vec<(usize, Vec<usize>)> = spec_map.into_iter().collect();
            let v_spec = !self.speculative_widths.is_empty() && !speculative_catalog.is_empty();
            let mut mixed: Vec<(usize, usize, usize)> = graphs
                .iter()
                .filter(|g| g.kind == GraphKind::Mixed && match_variant(g.kind, &g.variant))
                .map(|g| (g.batch_capacity, g.token_capacity, g.prefill_capacity))
                .collect();
            mixed.sort_unstable();
            if mixed.windows(2).any(|s| s[0] == s[1])
                || mixed.iter().any(|&(batch, width, prefill_cap)| {
                    !(2..=self.limits.request_slots).contains(&batch)
                        || prefill_cap == 0
                        || !prefill_cap.is_multiple_of(64)
                        || prefill_cap > self.limits.prefill_chunk_size
                        || prefill_cap
                            .saturating_add(batch.saturating_sub(1).saturating_mul(width))
                            > i32::MAX as usize
                        || if !v_spec {
                            width != 1
                        } else {
                            !self.speculative_widths.contains(&width)
                                || self
                                    .speculative_fixed_width
                                    .is_some_and(|w| w != width && width != 1)
                        }
                })
            {
                return Err("mixed graph shape is duplicated or outside runtime limits".into());
            }
            if v_spec
                && let Some(fixed) = self.speculative_fixed_width
            {
                let orig = mixed.clone();
                mixed.retain(|&(batch, width, _)| {
                    width == fixed || !orig.iter().any(|&(b, w, _)| b == batch && w == fixed)
                });
            }
            Ok(VariantCatalog {
                speculative_catalog,
                prefill_catalog: prefill,
                terminal_prefill_catalog: terminal,
                terminal_prefill_window: terminal_window,
                scored_prefill_catalog: scored,
                packed_prefill_catalog: packed_prefill,
                mixed_catalog: mixed,
            })
        };

        let mut all_catalogs = Vec::with_capacity(self.graph_variants.len());
        for name in &self.graph_variants {
            all_catalogs.push(build_catalog(name)?);
        }
        let primary = all_catalogs.remove(0);
        self.prefill_catalog = primary.prefill_catalog;
        self.scored_prefill_catalog = primary.scored_prefill_catalog;
        self.terminal_prefill_catalog = primary.terminal_prefill_catalog;
        self.terminal_prefill_window = primary.terminal_prefill_window;
        self.packed_prefill_catalog = primary.packed_prefill_catalog;
        self.mixed_catalog = primary.mixed_catalog;
        self.speculative_catalog = primary.speculative_catalog;
        self.extra_variant_catalogs = all_catalogs;
        if !self.speculative_widths.is_empty()
            && self.speculative_catalog.is_empty()
            && self
                .extra_variant_catalogs
                .iter()
                .all(|catalog| catalog.speculative_catalog.is_empty())
        {
            return Err("missing speculative graph for a runtime batch capacity".into());
        }
        Ok(())
    }

    pub fn estimated_duration_ns(&self, step: &ScheduledStep) -> Option<u64> {
        self.costs.get(step)
    }

    pub fn observe_execution(
        &mut self,
        step: &ScheduledStep,
        timing: crate::execution::ExecutionTiming,
    ) {
        self.costs.observe(step, timing);
    }

    pub fn submitted_timing(&self, fence: Fence) -> Result<SubmittedTiming> {
        self.submissions.get(&fence).map(|submission| submission.timing)
            .ok_or_else(|| "unknown scheduled submission".into())
    }

    pub fn acceptance_credit_ns(&self) -> f64 {
        self.refresh.acceptance_credit_ns
    }

    pub fn refresh_credit_ns(&self) -> f64 {
        self.refresh.credit_ns
    }

    /// Verifies that no scheduled execution remains in flight when entering idle.
    pub fn assert_idle(&self) -> Result<()> {
        if !self.submissions.is_empty() {
            return Err("idle requires no submitted execution".into());
        }
        Ok(())
    }

    fn prefill_step_requires_feedback(&self, plan: &ScheduledPlan) -> bool {
        if self.has_active_age_priced_stream() {
            return true;
        }
        if plan
            .checkpoint_plans
            .iter()
            .any(checkpoints::CapturePlan::requires_feedback)
        {
            return true;
        }
        plan.lanes.iter().any(|lane| {
            let Ok(request) = self.request(lane.request) else {
                return true;
            };
            let end = lane.start_position.saturating_add(lane.tokens as u64);
            request.prompt_logprobs
                || request.checkpoint_capture.is_some()
                || end >= request.prompt_tokens as u64
                || end >= request.prefill_limit() as u64
        })
    }

    pub fn plan_requires_feedback(&self, plan: &ScheduledPlan) -> bool {
        let geometry = (plan.kind, plan.batch_capacity, plan.draft_tokens, plan.token_capacity,
            plan.packed_token_capacity, plan.prefill_capacity());
        let kind_requires_feedback = match plan.kind {
            GraphKind::Prefill => self.prefill_step_requires_feedback(plan),
            kind => !kind.pipelines(),
        };
        plan.requires_feedback
            || kind_requires_feedback
            || self.capabilities.completion_inputs.iter().any(|(key, inputs)| *key == geometry && !inputs.is_empty())
            || plan.lanes.iter().any(|lane| self.request(lane.request).is_ok_and(|request|
                request.grammar_constrained))
            || !self.costs.is_fresh(cost::Key::from_step(plan))
            || plan.origin.is_probe()
    }

    /// Whether `plan` must wait for the in-flight execution queue to drain empty before
    /// submission.
    ///
    /// `TerminalPrefill` and sampling `Prefill` tail chunks still set `requires_feedback = true`
    /// so nothing can follow them until completion, but may overlap H2D/Engram preparation
    /// behind a preceding non-feedback `Prefill` chunk when no age-priced stream, grammar,
    /// checkpoint capture, logprob, completion input, probe, or stale cost barrier is active.
    pub fn plan_requires_empty_queue(&self, plan: &ScheduledPlan) -> bool {
        let geometry = (
            plan.kind,
            plan.batch_capacity,
            plan.draft_tokens,
            plan.token_capacity,
            plan.packed_token_capacity,
            plan.prefill_capacity(),
        );
        match plan.kind {
            GraphKind::TerminalPrefill | GraphKind::Prefill if self.plan_requires_feedback(plan) => {
                !self
                    .submissions
                    .values()
                    .all(|step| step.kind == GraphKind::Prefill && !step.requires_feedback)
                    || self.has_active_age_priced_stream()
                    || self
                        .capabilities
                        .completion_inputs
                        .iter()
                        .any(|(key, inputs)| *key == geometry && !inputs.is_empty())
                    || plan.lanes.iter().any(|lane| {
                        self.request(lane.request).map_or(true, |request| {
                            request.grammar_constrained
                                || request.prompt_logprobs
                                || request.checkpoint_capture.is_some()
                        })
                    })
                    || !self.costs.is_fresh(cost::Key::from_step(plan))
                    || plan.origin.is_probe()
            }
            _ => self.plan_requires_feedback(plan),
        }
    }

    fn selected_cost(&self, key: cost::Key) -> SelectedCost {
        let (retained_ns, observed_at_ns, fresh) = self.costs.observation(key).unwrap_or((0, None, false));
        SelectedCost { retained_ns, observed_at_ns, selected_at_ns: self.now_ns,
            freshness: if observed_at_ns.is_none() { CostFreshness::Unknown }
                else if fresh { CostFreshness::Fresh } else { CostFreshness::Stale } }
    }

    fn refresh_ready(&self) -> bool {
        self.refresh.ready()
    }

    pub fn submitted_step(&self, fence: Fence) -> Result<&ScheduledStep> {
        self.submissions
            .get(&fence)
            .map(|submission| &submission.step)
            .ok_or_else(|| "unknown scheduled submission".into())
    }
    pub fn cache(&self) -> &PrefixCheckpointCache {
        &self.cache
    }
    pub fn stats(&self) -> SchedulerStats {
        let cache = self.cache.stats();
        SchedulerStats {
            active_requests: self
                .slots
                .iter()
                .filter(|slot| slot.request.is_some())
                .count(),
            free_slots: self.free_slot_count(),
            retiring_slots: self.slots.iter().filter(|slot| slot.retiring).count(),
            free_pages: self.free_pages.len(),
            free_snapshots: self.free_snapshots.len(),
            checkpoint_anchor_guards: self.slots.iter().filter_map(|slot| slot.request.as_ref()).filter(|request| request.anchor_guard.is_some()).count(),
            snapshot_capacity: self.limits.snapshots as usize,
            cached_checkpoints: cache.published_checkpoints,
            cached_pages: cache.cached_pages,
            inbound_waiting: if self.tickets.is_empty() {
                0
            } else {
                self.slots
                    .iter()
                    .filter(|slot| {
                        slot.request
                            .as_ref()
                            .is_some_and(|request| request.phase == RequestPhase::Inbound)
                    })
                    .count()
            },
            ..self.stats
        }
    }
    pub fn completed(&self) -> Fence {
        self.completed
    }
    pub fn free_page_count(&self) -> usize {
        self.free_pages.len()
    }
    pub fn free_snapshot_count(&self) -> usize {
        self.free_snapshots.len()
    }
    /// Slots a new request can take: empty, not retiring, with a generation left.
    pub fn free_slot_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|slot| {
                slot.request.is_none() && !slot.retiring && slot.generation < i64::MAX as u64
            })
            .count()
    }
    /// Whether requests, transfers, or retirement fences may release admission resources.
    pub(crate) fn resources_in_flight(&self) -> bool {
        self.slots.iter().any(|slot| slot.request.is_some() || slot.retiring)
            || !self.cache.pending_retirement().is_empty()
            || !self.retired.is_empty()
            || !self.tickets.is_empty()
            || self.cache.has_pins()
    }
    /// Whether an inbound restore ticket for `key` is already in flight.
    pub(crate) fn has_inbound_ticket(&self, key: &PrefixKey) -> bool {
        self.tickets.contains_key(key)
    }
    pub fn has_available_slot(&self) -> bool {
        self.slots.iter().any(|slot| {
            slot.request.is_none() && !slot.retiring && slot.generation < i64::MAX as u64
        })
    }
    pub fn has_available_image_slot(&self) -> bool {
        !self.free_image_slots.is_empty()
    }
    pub fn request(&self, handle: RequestHandle) -> Result<&LiveRequest> {
        self.slots
            .get(handle.slot as usize)
            .and_then(|slot| slot.request.as_ref())
            .filter(|request| request.handle == handle)
            .ok_or_else(|| "stale or retired request handle".into())
    }
    fn request_mut(&mut self, handle: RequestHandle) -> Result<&mut LiveRequest> {
        let request = self
            .slots
            .get_mut(handle.slot as usize)
            .and_then(|slot| slot.request.as_mut())
            .filter(|request| request.handle == handle)
            .ok_or("stale or retired request handle")?;
        request.epoch = request
            .epoch
            .checked_add(1)
            .ok_or("request epoch exhausted")?;
        Ok(request)
    }

    fn ensure_resources(&mut self, pages: usize, snapshots: usize) -> Result<()> {
        let mut prefix_state: Option<bool> = None;
        loop {
            let need_pages = pages.saturating_sub(self.free_pages.len());
            let missing_snapshots = snapshots.saturating_sub(self.free_snapshots.len());
            let snapshot_unavailable = snapshots > 0 && self.available_snapshot(pages).is_none();
            let backing_conflict = snapshot_unavailable && !self.free_snapshots.is_empty();
            let need_snapshots = missing_snapshots.max(usize::from(snapshot_unavailable));
            if need_pages == 0 && need_snapshots == 0 {
                return Ok(());
            }
            if self.revoke_unused_anchor_guards() {
                prefix_state = None;
                continue;
            }
            // Defer admission while enough backing is already fenced for reclamation.
            if self.pending_resources(pages, snapshots) {
                return Err(crate::Error::admission(
                    crate::AdmissionError::Capacity,
                    "request resources are awaiting GPU retirement",
                ));
            }
            let evicted = self.evict_for_pressure_cached(
                need_pages,
                need_snapshots,
                need_pages > 0 || backing_conflict,
                &mut prefix_state,
            );
            self.stats.snapshot_evictions += evicted.retired.len() as u64;
            let update = self.cache.advance_completed(self.completed)?;
            if !update.published.is_empty() {
                prefix_state = None;
            }
            self.apply_completion(update);
            if evicted.retired.is_empty() {
                return Err(crate::Error::admission(
                    crate::AdmissionError::Capacity,
                    "live request resources are exhausted or awaiting GPU retirement",
                ));
            }
        }
    }

    fn draft_pages(&self) -> usize {
        if !self.speculative_widths.is_empty() {
            self.capabilities.draft_pages_per_request
        } else {
            0
        }
    }

    /// Pages beyond its private ones that `request` needs to commit work ending at `through`.
    fn pages_through(&self, request: &LiveRequest, through: u64) -> usize {
        (through.min(request.execution_limit) as usize)
            .div_ceil(self.capabilities.page_tokens)
            .saturating_sub(request.prefix_tokens as usize / self.capabilities.page_tokens)
            .saturating_add(self.draft_pages())
            .saturating_sub(request.private_pages.len())
    }

    /// Tokens a decoding request may consume before its next completion: two rounds
    /// at the widest verification, as two submissions may be in flight.
    fn decode_horizon(&self) -> u64 {
        2 * self.speculative_widths.last().copied().unwrap_or(1) as u64
    }

    /// Whether a request's reservation covers its next decode rounds; reservations of
    /// requests that are not growable always cover their whole output.
    pub(super) fn fits_next_rounds(&self, request: &LiveRequest) -> bool {
        !request.growable_output
            || self.pages_through(request, request.scheduled_consumed + self.decode_horizon())
                <= request.reserved_pages.len()
    }

    fn has_starved_request(&self) -> bool {
        self.slots
            .iter()
            .filter_map(|slot| slot.request.as_ref())
            .any(|request| {
                request.phase == RequestPhase::Decode
                    && !request.preempted
                    && !request.paused_for_park
                    && !self.fits_next_rounds(request)
            })
    }

    /// Grows each decoding growable reservation a page beyond its next rounds, evicting
    /// unpinned prefix pages when the free list is short. If a request still cannot run,
    /// the newest growable decoder without work in flight is preempted.
    fn refill_reservations(&mut self) -> Result<()> {
        let ahead = self.decode_horizon() + self.capabilities.page_tokens as u64;
        let mut starved = false;
        for slot in 0..self.slots.len() {
            let want = match self.slots[slot].request.as_ref() {
                Some(request)
                    if request.growable_output
                        && !request.preempted
                        && !request.paused_for_park
                        && request.phase == RequestPhase::Decode =>
                {
                    self.pages_through(request, request.scheduled_consumed + ahead)
                        .saturating_sub(request.reserved_pages.len())
                }
                _ => continue,
            };
            if want == 0 {
                continue;
            }
            let mut prefix_state: Option<bool> = None;
            while self.free_pages.len() < want {
                if self.revoke_unused_anchor_guards() {
                    prefix_state = None;
                    continue;
                }
                if self.pending_page_count() >= want {
                    break;
                }
                let evicted = self.evict_for_pressure_cached(
                    want - self.free_pages.len(),
                    0,
                    true,
                    &mut prefix_state,
                );
                self.stats.snapshot_evictions += evicted.retired.len() as u64;
                let update = self.cache.advance_completed(self.completed)?;
                if !update.published.is_empty() {
                    prefix_state = None;
                }
                self.apply_completion(update);
                if evicted.retired.is_empty() {
                    break;
                }
            }
            let take = want.min(self.free_pages.len());
            // Reserved pages are taken from the back, so new pages go behind the remaining ones.
            let mut pages: Vec<_> = (0..take)
                .map(|_| self.free_pages.pop_first().unwrap())
                .rev()
                .collect();
            let request = self.slots[slot].request.as_mut().unwrap();
            pages.append(&mut request.reserved_pages);
            request.reserved_pages = pages;
            let request = self.slots[slot].request.as_ref().unwrap();
            if self.fits_next_rounds(request) {
                continue;
            }
            let held = request.shared_pages.len()
                + request.private_pages.len()
                + request.reserved_pages.len();
            let missing = self
                .pages_through(request, request.scheduled_consumed + self.decode_horizon())
                - request.reserved_pages.len();
            if held + missing <= self.limits.pages as usize {
                if self.pending_page_count() < missing {
                    starved = true;
                }
            } else if request.pending == 0 {
                // No other request's pages would let it continue: finish it at this length.
                let handle = request.handle;
                self.finish_early(handle, false)?;
            }
        }
        if starved {
            self.preempt_newest()?;
        }
        Ok(())
    }

    /// Finishes the newest growable decoder without work in flight through its terminal
    /// checkpoint, when backing allows one, so its pages return to the cache or the free
    /// list. The runtime readmits the request's history instead of completing it.
    fn preempt_newest(&mut self) -> Result<()> {
        let victim = self
            .slots
            .iter()
            .filter_map(|slot| slot.request.as_ref())
            .filter(|request| {
                request.growable_output
                    && !request.preempted
                    && !request.paused_for_park
                    && request.phase == RequestPhase::Decode
                    && request.pending == 0
            })
            .max_by_key(|request| request.admission_order)
            .map(|request| request.handle);
        let Some(handle) = victim else {
            return Ok(());
        };
        self.stats.preemptions += 1;
        self.finish_early(handle, true)
    }

    /// Ends a decoding request before its output limit. As a finished request does, it
    /// returns its unused reservation and retains its state in a terminal checkpoint when
    /// KV backing allows; a preempted request is readmitted by the runtime.
    fn finish_early(&mut self, handle: RequestHandle, preempted: bool) -> Result<()> {
        let now_ns = self.now_ns;
        let request = self.request_mut(handle)?;
        request.preempted = preempted;
        request.phase = RequestPhase::Finishing;
        if request.consumed_tokens <= request.prefix_tokens
            || request.error_code.is_some()
            || request.deferred_prefill
        {
            return Ok(());
        }
        let rank = RetentionRank {
            use_epoch: request.checkpoints.demand_epoch,
            role: RetentionRole::Endpoint,
            consumed_tokens: request.consumed_tokens,
        };
        let gain_tokens = request.consumed_tokens.saturating_sub(request.prefix_tokens);
        let unused = std::mem::take(&mut request.reserved_pages);
        self.free_pages.extend(unused);
        if let Some(snapshot) = self.retain_snapshot(rank, Some(gain_tokens))? {
            let request = self.request_mut(handle)?;
            request.terminal_snapshot = Some(snapshot);
            request.phase = RequestPhase::Snapshot;
            request.accounting.terminal_since_ns.get_or_insert(now_ns);
        } else {
            self.stats.checkpoint_skip_storage += 1;
        }
        Ok(())
    }

    /// Tokens a request may consume, including the widest speculative verification.
    fn execution_limit(&self, prompt_tokens: usize, max_new_tokens: u32) -> usize {
        let extra = self.speculative_widths.last().copied().unwrap_or(1) - 1;
        (prompt_tokens + max_new_tokens as usize)
            .saturating_add(extra)
            .min(self.limits.max_sequence_tokens)
    }

    /// Pages a request reserves at admission when the destination already holds
    /// `consumed_tokens`: a growable request reserves its prompt and one page of
    /// output, and decoding grows it.
    fn admission_pages(
        &self,
        prompt_tokens: usize,
        max_new_tokens: u32,
        growable: bool,
        consumed_tokens: u64,
    ) -> usize {
        let page_tokens = self.capabilities.page_tokens;
        let execution_limit = self.execution_limit(prompt_tokens, max_new_tokens);
        let limit = if growable {
            execution_limit.min(prompt_tokens + page_tokens)
        } else {
            execution_limit
        };
        limit.div_ceil(page_tokens) - (consumed_tokens / page_tokens as u64) as usize
            + self.draft_pages()
    }

    /// Admits a request with no inbound host restore. Rejects cores that
    /// declare `core_parameters`.
    pub fn admit(&mut self, spec: RequestSpec) -> Result<RequestHandle> {
        let plan = self.plan_admission(&spec)?;
        Ok(self.admit_planned(spec, plan, None)?.handle)
    }

    /// Validates the request, builds its prefix history, and looks up the GPU
    /// cache without reserving anything. Rejects cores that declare core parameters.
    pub fn plan_admission(&mut self, spec: &RequestSpec) -> Result<AdmissionPlan> {
        self.plan_admission_with_core_parameters(spec, &Default::default())
    }

    /// Validates the request and its resolved core parameters against the
    /// scheduler's declared core parameters, builds its salted prefix history,
    /// and looks up the GPU cache without reserving anything.
    pub fn plan_admission_with_core_parameters(
        &mut self,
        spec: &RequestSpec,
        core_parameters: &crate::model::CoreParameters,
    ) -> Result<AdmissionPlan> {
        self.plan_admission_with_variant_and_core_parameters(spec, 0, core_parameters)
    }

    /// Validates the request, variant index, and resolved core parameters against the
    /// scheduler's declared core parameters, builds its variant- and parameter-salted
    /// prefix history, and looks up the GPU cache without reserving anything.
    pub fn plan_admission_with_variant_and_core_parameters(
        &mut self,
        spec: &RequestSpec,
        variant: u16,
        core_parameters: &crate::model::CoreParameters,
    ) -> Result<AdmissionPlan> {
        let parameters = &self.capabilities.core_parameters;
        let Some(graph_variant) = self.graph_variants.get(variant as usize) else {
            return Err(crate::Error::admission(
                crate::AdmissionError::Invalid,
                "unknown model graph variant",
            ));
        };
        if spec.prompt.is_empty()
            || spec.message_boundaries.first() == Some(&0)
            || spec.message_boundaries.last().is_some_and(|n| *n > spec.prompt.len())
            || spec.message_boundaries.windows(2).any(|pair| pair[0] >= pair[1])
            || (spec.max_new_tokens == 0 && !spec.prompt_logprobs)
            || spec
                .prompt
                .len()
                .checked_add(spec.max_new_tokens as usize)
                .is_none_or(|count| count > self.limits.max_sequence_tokens)
            || crate::model::contract::validate_resolved_core_parameters(
                parameters,
                core_parameters,
            )
            .is_err()
        {
            return Err(crate::Error::admission(
                crate::AdmissionError::Invalid,
                "request requires a nonempty prompt, positive output limit, bounded total tokens, and resolved core parameters",
            ));
        }
        self.free_slot()?;
        let bound_parameters = self.variant_core_parameters.get(graph_variant.as_str());
        let parameter_values: Vec<(&str, f32)> = parameters
            .iter()
            .filter(|parameter| {
                bound_parameters.is_none_or(|names| names.contains(parameter.name.as_str()))
            })
            .map(|parameter| {
                (
                    parameter.name.as_str(),
                    core_parameters[parameter.name.as_str()],
                )
            })
            .collect();
        let params_hash = core_parameters_hash(parameter_values.iter().copied());
        let mut history = PrefixHistory::with_variant_and_core_parameters(
            self.identity,
            graph_variant,
            parameter_values,
        );
        history.append(&spec.prompt, &spec.conditioning)?;
        if spec.prompt_logprobs
            && self
                .prefill_catalog_for(variant, GraphKind::ScoredPrefill)
                .is_empty()
        {
            return Err(crate::Error::admission(crate::AdmissionError::Invalid,
                "prompt logprobs are not available in this model core"));
        }
        let lookup = if spec.prompt_logprobs {
            Lookup::default()
        } else { self.cache.lookup(&history)? };
        Ok(AdmissionPlan {
            history,
            lookup,
            core_parameters: core_parameters.clone(),
            core_parameters_hash: params_hash,
            variant,
        })
    }

    /// Recheck GPU residency in place without cloning the queued history or core parameters.
    #[cfg(feature = "server")]
    pub(crate) fn refresh_admission_plan_in_place(&mut self, plan: &mut AdmissionPlan) -> Result<()> {
        plan.lookup = self.cache.lookup(&plan.history)?;
        Ok(())
    }

    fn free_slot(&self) -> Result<usize> {
        self.slots
            .iter()
            .position(|slot| {
                slot.request.is_none() && !slot.retiring && slot.generation < i64::MAX as u64
            })
            .ok_or_else(|| {
                crate::Error::admission(
                    crate::AdmissionError::Capacity,
                    "all request slots are active, retired, or generation-exhausted",
                )
            })
    }

    /// Reserves resources and creates the request described by `plan`.
    ///
    /// Without `inbound` the plan's GPU lookup becomes the request's prefix. With
    /// `inbound` at consumed count `c`, the request reserves as if it had hit a
    /// GPU prefix of depth `c`, starts in `Inbound`, and waits for the restore of
    /// `inbound.key`. A new restore takes `inbound.pages` page ids and one
    /// snapshot from the free lists, pins the plan's GPU checkpoint until
    /// `finish_inbound`, and is returned as the ticket for the worker to fill; a
    /// restore already in flight gains this request as a waiter and `ticket` is
    /// `None`. A failure leaves no reservation, ticket, or request behind.
    pub fn admit_planned(
        &mut self,
        spec: RequestSpec,
        plan: AdmissionPlan,
        inbound: Option<InboundRequest>,
    ) -> Result<Admitted> {
        self.admit_planned_with_checkpoint_accounting(spec, plan, inbound, None)
    }

    pub fn admit_planned_with_checkpoint_accounting(
        &mut self,
        spec: RequestSpec,
        plan: AdmissionPlan,
        inbound: Option<InboundRequest>,
        accounting: Option<CheckpointAccounting>,
    ) -> Result<Admitted> {
        let AdmissionPlan {
            history,
            lookup,
            core_parameters,
            core_parameters_hash,
            variant,
        } = plan;
        // Lookups count once per admitted request, not per attempt of a waiting one.
        let (hit, reused) = (lookup.checkpoint.is_some(), lookup.consumed_tokens);
        let page_tokens = self.capabilities.page_tokens as u64;
        if let Some(inbound) = &inbound {
            let consumed = inbound.consumed_tokens;
            if inbound.key.consumed_tokens != consumed
                || consumed <= lookup.consumed_tokens
                || history.key_at(consumed) != Some(inbound.key)
                || inbound.pages as u64
                    != consumed / page_tokens - lookup.consumed_tokens / page_tokens
            {
                return Err(
                    "inbound checkpoint does not extend the admission plan's prefix history".into(),
                );
            }
        }
        let slot = self.free_slot()?;
        let consumed = inbound
            .as_ref()
            .map_or(lookup.consumed_tokens, |inbound| inbound.consumed_tokens);
        let creating = inbound
            .as_ref()
            .is_some_and(|inbound| !self.tickets.contains_key(&inbound.key));
        // The request pins its own prefix; a new ticket pins the ancestor instead.
        let pinned = if inbound.is_none() || creating {
            lookup.checkpoint
        } else {
            None
        };
        if let Some(id) = pinned {
            self.cache.pin(id)?;
        }
        let execution_limit = self.execution_limit(spec.prompt.len(), spec.max_new_tokens);
        let reserved_count = self.admission_pages(
            spec.prompt.len(),
            spec.max_new_tokens,
            spec.growable_output,
            consumed,
        );
        if reserved_count + (consumed / page_tokens) as usize > self.limits.pages as usize {
            if let Some(id) = pinned {
                self.cache.unpin(id)?;
            }
            return Err(crate::Error::admission(
                crate::AdmissionError::Context,
                "request needs more KV pages than this server holds",
            ));
        }
        let (ticket_pages, ticket_snapshots) = match &inbound {
            Some(inbound) if creating => (inbound.pages, 1),
            _ => (0, 0),
        };
        let execution_rows = self.execution_rows();
        let starving = spec.growable_output && self.has_starved_request();
        if let Err(error) = if starving {
            Err(crate::Error::admission(
                crate::AdmissionError::Capacity,
                "running requests are waiting for KV pages",
            ))
        } else {
            self.ensure_resources(reserved_count + ticket_pages, ticket_snapshots)
        } {
            if let Some(id) = pinned {
                self.cache.unpin(id)?;
                // A short prefix can pin more shared KV storage than it saves.
                // When no other work can release storage, try a cold reservation.
                if inbound.is_none()
                    && matches!(error, crate::Error::Admission(crate::AdmissionError::Capacity(_)))
                    && !self.resources_in_flight()
                {
                    let cold = AdmissionPlan { variant, history, lookup: Lookup::default(), core_parameters, core_parameters_hash };
                    return self.admit_planned_with_checkpoint_accounting(spec, cold, None, accounting);
                }
            }
            return Err(error);
        }
        let generation = self.slots[slot].generation + 1;
        let handle = RequestHandle {
            slot: slot as u32,
            generation,
        };
        let fresh_admission = accounting.is_none();
        let mut ticket = None;
        if let Some(inbound) = &inbound {
            if creating {
                let snapshot = self
                    .reserve_snapshot(reserved_count + ticket_pages)
                    .unwrap();
                let pages: Vec<_> = (0..inbound.pages)
                    .map(|_| self.free_pages.pop_first().unwrap())
                    .collect();
                self.tickets.insert(
                    inbound.key,
                    Ticket {
                        parent: lookup.checkpoint,
                        pages: pages.clone(),
                        snapshot,
                        history: history.clone(),
                        waiters: vec![(handle, fresh_admission)],
                        demand_epoch: 0,
                        role: RetentionRole::Endpoint,
                        variant,
                    },
                );
                ticket = Some(InboundTicket {
                    key: inbound.key,
                    pages,
                    slot: self.snapshot_slot(snapshot),
                });
            } else {
                self.tickets
                    .get_mut(&inbound.key)
                    .unwrap()
                    .waiters
                    .push((handle, fresh_admission));
            }
        }
        let mut reserved_pages: Vec<_> = (0..reserved_count)
            .map(|_| self.free_pages.pop_first().unwrap())
            .collect();
        reserved_pages.reverse();
        let (phase, prefix, prefix_snapshot, shared_pages) = if inbound.is_some() {
            (RequestPhase::Inbound, None, None, Vec::new())
        } else if lookup.checkpoint.is_some() {
            (
                RequestPhase::Restore,
                lookup.checkpoint,
                lookup.snapshot,
                lookup.pages,
            )
        } else {
            (RequestPhase::Initialize, None, None, Vec::new())
        };
        let mut checkpoints = match accounting {
            Some(accounting) => accounting,
            None => CheckpointAccounting::for_epoch(self.cache.new_use_epoch()?, consumed as usize, spec.prompt.len()),
        };
        checkpoints.clear_reservations();
        let demand_epoch = checkpoints.demand_epoch;
        if let Some(id) = lookup.checkpoint {
            if fresh_admission {
                self.cache.touch_hit(id, demand_epoch)?;
            } else {
                self.cache.touch(id, demand_epoch)?;
            }
        }
        let message_boundaries = spec.message_boundaries;
        self.slots[slot].generation = generation;
        self.slots[slot].request = Some(LiveRequest {
            image_slot: None,
            conditioned_features: None,
            conditioned_inputs_ready: true,
            conditioned_windows: VecDeque::new(),
            window_snapshot: None,
            window_snapshot_ready: false,
            window_restore: false,
            epoch: 0,
            acceptance: if self.gpu_confidence()
                || !self
                    .forecasts_for_key((variant, core_parameters_hash))
                    .has_observed_population()
            {
                speculation::AcceptanceProfile::new(self.capabilities.completion_token_capacity)
            } else {
                speculation::AcceptanceProfile::seeded_for_request(
                    self.capabilities.completion_token_capacity,
                    &self.forecasts_for_key((variant, core_parameters_hash)).population,
                )
            },
            accounting: self.accounting(),
            handle,
            variant,
            state_slot: StateSlotId((1 + slot * execution_rows) as u32),
            terminal_snapshot: None,
            phase,
            consumed_tokens: consumed,
            generated_tokens: 0,
            prompt_tokens: spec.prompt.len(),
            grammar_constrained: spec.grammar_constrained,
            preserve_message_anchor: spec.preserve_message_anchor,
            prompt_logprobs: spec.prompt_logprobs,
            execution_limit: execution_limit as u64,
            error_code: None,
            history,
            tokens: spec.prompt,
            prefix,
            prefix_tokens: consumed,
            admission_reused_tokens: consumed,
            inbound_reused_tokens: consumed - lookup.consumed_tokens,
            message_boundaries,
            checkpoints,
            anchor_guard: None,
            checkpoint_capture: None,
            checkpoint_copy_ns: 0,
            message_snapshot: None,
            prompt_snapshot: None,
            boundary_capture: None,
            prefix_snapshot,
            shared_pages,
            private_pages: Vec::new(),
            reserved_pages,
            max_new_tokens: spec.max_new_tokens,
            scheduled_consumed: consumed,
            deferred_prefill: false,
            last_use: Fence(0),
            pending: 0,
            terminal_snapshot_ready: false,
            vision_patches: VecDeque::new(),
            prefill_spans: Vec::new(),
            growable_output: spec.growable_output,
            preempted: false,
            paused_for_park: false,
            admission_order: self.admissions,
            core_parameters,
            core_parameters_hash,
        });
        self.admissions += 1;
        if let Some(inbound) = &inbound {
            let request = self.request(handle)?;
            let role = if self.is_request_anchor_endpoint(request, inbound.consumed_tokens) {
                RetentionRole::Anchor
            } else if request
                .message_boundaries
                .binary_search(&(inbound.consumed_tokens as usize))
                .is_ok()
            {
                RetentionRole::Message
            } else {
                RetentionRole::Endpoint
            };
            let ticket = self.tickets.get_mut(&inbound.key).unwrap();
            ticket.demand_epoch = ticket.demand_epoch.max(demand_epoch);
            ticket.role = ticket.role.max(role);
        }
        self.stats.cache_lookups += u64::from(!spec.prompt_logprobs);
        self.stats.cache_hits += u64::from(hit);
        self.stats.reused_tokens += reused;
        if inbound.is_none()
            && let Some(id) = lookup.checkpoint
        {
            self.record_publication(id);
        }
        Ok(Admitted { handle, ticket })
    }

    /// Completes the restore for `key`.
    ///
    /// On success the ticket's pages and snapshot become a GPU checkpoint under
    /// the ticket's ancestor, ready at the completed fence, or return to the free
    /// lists when the cache already holds that key; every waiter is pinned to the
    /// resulting checkpoint and proceeds through `Restore` as a GPU prefix hit,
    /// and the returned list is empty. On failure the ticket's resources return
    /// to the free lists and every waiter is retired immediately, as a cancelled
    /// request that never executed; the returned handles identify them so the
    /// caller can admit them again.
    pub fn finish_inbound(&mut self, key: PrefixKey, success: bool) -> Result<Vec<RequestHandle>> {
        let ticket = self
            .tickets
            .remove(&key)
            .ok_or("no inbound restore is in flight for the supplied prefix key")?;
        if !success {
            return self.fail_ticket(ticket);
        }
        let proposal = Publication {
            parent: ticket.parent,
            consumed_tokens: key.consumed_tokens,
            tail_pages: ticket.pages.clone(),
            snapshot: StateSnapshot {
                id: ticket.snapshot,
                consumed_tokens: key.consumed_tokens,
            },
            ready_after: self.completed,
        };
        let has_fresh_waiter = ticket.waiters.iter().any(|&(_, fresh)| fresh);
        let result = match self.cache.publish_with_retention_for_variant(
            &ticket.history,
            &proposal,
            ticket.role,
            ticket.demand_epoch,
            has_fresh_waiter,
            ticket.variant,
        ) {
            Ok(result) => result,
            Err(error) => {
                self.fail_ticket(ticket)?;
                return Err(error);
            }
        };
        let (id, ready) = match result {
            PublishResult::Created { id, ready } => (id, ready),
            PublishResult::Existing { id, ready } => {
                self.free_pages.extend(ticket.pages.iter().copied());
                self.release_snapshot(ticket.snapshot);
                (id, ready)
            }
        };
        if let Some(parent) = ticket.parent {
            self.cache.unpin(parent)?;
        }
        if !ready {
            // The checkpoint becomes ready at a later fence; the waiters are
            // re-admitted rather than left waiting without a ticket.
            for &(handle, _) in &ticket.waiters {
                self.retire(handle, false)?;
            }
            return Ok(ticket.waiters.into_iter().map(|(handle, _)| handle).collect());
        }
        if matches!(result, PublishResult::Created { .. }) {
            self.stats.snapshot_publications += 1;
            if has_fresh_waiter {
                self.cache.touch_hit(id, ticket.demand_epoch)?;
            } else {
                self.cache.touch(id, ticket.demand_epoch)?;
            }
        }
        self.record_publication(id);
        let snapshot = self.cache.checkpoint(id)?.snapshot();
        let shared_pages = self.cache.page_chain(id)?;
        for (handle, _) in ticket.waiters {
            self.request(handle)?;
            self.cache.pin(id)?;
            let request = self.request_mut(handle)?;
            request.prefix = Some(id);
            request.prefix_tokens = key.consumed_tokens;
            request.prefix_snapshot = Some(snapshot);
            request.shared_pages = shared_pages.clone();
            request.phase = RequestPhase::Restore;
            let reused = request.inbound_reused_tokens;
            self.stats.host_hits += 1;
            self.stats.host_reused_tokens += reused;
        }
        Ok(Vec::new())
    }

    fn fail_ticket(&mut self, ticket: Ticket) -> Result<Vec<RequestHandle>> {
        self.free_pages.extend(ticket.pages);
        self.release_snapshot(ticket.snapshot);
        if let Some(parent) = ticket.parent {
            self.cache.unpin(parent)?;
        }
        for &(handle, _) in &ticket.waiters {
            self.retire(handle, false)?;
        }
        Ok(ticket.waiters.into_iter().map(|(handle, _)| handle).collect())
    }

    /// Queue GPU-ready checkpoint notifications for an attached host store.
    pub fn enable_publications(&mut self) {
        self.track_publications = true;
    }

    /// GPU-ready checkpoints offered since the previous call, each once and
    /// omitting retired checkpoints. Deferred checkpoints are offered on reuse.
    pub fn take_publications(&mut self) -> Vec<PublishedCheckpoint> {
        std::mem::take(&mut self.publications)
            .into_iter()
            .filter_map(|id| self.publication(id))
            .collect()
    }

    /// Takes all completion refreshes since the previous drain, in retirement order.
    pub fn take_reused(&mut self) -> Vec<PrefixKey> {
        std::mem::take(&mut self.reused)
    }

    pub(crate) fn checkpoint_variant(&self, id: CheckpointId) -> u16 {
        self.cache.checkpoint(id).ok().map_or(0, |cp| cp.variant())
    }

    pub(crate) fn publication(&self, id: CheckpointId) -> Option<PublishedCheckpoint> {
        let checkpoint = self.cache.checkpoint(id).ok()?;
        let ancestors =
            self.offered_ancestors(checkpoint.parent(), checkpoint.prefix().consumed_tokens)?;
        let parent = ancestors.first().copied();
        let page_tokens = self.capabilities.page_tokens as u64;
        Some(PublishedCheckpoint {
            capture_role: match checkpoint.retention_rank().role {
                RetentionRole::Endpoint => flare_selene::CaptureRole::Endpoint,
                RetentionRole::Message => flare_selene::CaptureRole::Message,
                RetentionRole::Anchor => flare_selene::CaptureRole::Anchor,
            },
            id,
            key: checkpoint.prefix(),
            ancestors,
            bucket: checkpoint.bucket(),
            chain_pages: self.cache.page_chain(id).ok()?,
            tail_pages: (checkpoint.prefix().consumed_tokens / page_tokens
                - parent.map_or(0, |key| key.consumed_tokens / page_tokens))
                as usize,
            slot: self.snapshot_slot(checkpoint.snapshot()),
            prefill_saved_ns: 0,
        })
    }

    fn offered_ancestors(
        &self,
        mut ancestor: Option<CheckpointId>,
        mut below: u64,
    ) -> Option<Vec<PrefixKey>> {
        let mut ancestors = Vec::new();
        while let Some(ancestor_id) = ancestor {
            let node = match self.cache.checkpoint(ancestor_id) {
                Ok(node) => node,
                // Keep a publication that the nearest readable ancestor already permits.
                Err(_) if !ancestors.is_empty() => break,
                Err(_) => return None,
            };
            let key = node.prefix();
            if self.offered_publications.contains(&ancestor_id) && key.consumed_tokens < below {
                below = key.consumed_tokens;
                ancestors.push(key);
                if ancestors.len() == flare_selene::MAX_PUBLISHED_ANCESTORS {
                    break;
                }
            }
            ancestor = node.parent();
        }
        Some(ancestors)
    }

    pub(crate) fn reoffer_publication(&mut self, id: CheckpointId) {
        if !self.publications.contains(&id) {
            if self.offered_publications.remove(&id) {
                self.pending_reoffers.insert(id);
            }
            self.record_publication(id);
        }
    }

    pub(crate) fn submitted_reoffer(&mut self, id: CheckpointId, retry: bool) -> bool {
        if retry {
            self.pending_reoffers.contains(&id)
        } else {
            self.pending_reoffers.remove(&id)
        }
    }

    fn record_publication(&mut self, id: CheckpointId) {
        if !self.track_publications || !self.offered_publications.insert(id) {
            return;
        }
        // Bound queued notifications when the store delays draining them.
        if self.publications.len() >= 2 * self.limits.snapshots as usize {
            self.publications
                .retain(|id| self.cache.checkpoint(*id).is_ok());
        }
        self.publications.push(id);
    }

    fn apply_completion(&mut self, update: CompletionUpdate) {
        self.stats.snapshot_publications += update.published.len() as u64;
        // Boundary and terminal captures publish already ready, so deferral is decided there.
        for id in update.published {
            self.record_publication(id);
        }
        self.free_pages.extend(update.reusable.pages);
        for snapshot in update.reusable.snapshots {
            self.release_snapshot(snapshot);
        }
    }

    /// Pins a GPU-ready checkpoint for the worker's copy-out; eviction and
    /// compaction skip it until `unpin_checkpoint`.
    pub fn pin_checkpoint(&mut self, id: CheckpointId) -> Result<()> {
        self.cache.pin(id)
    }

    pub fn unpin_checkpoint(&mut self, id: CheckpointId) -> Result<()> {
        self.cache.unpin(id)
    }

    pub fn record_host_lookup(&mut self) {
        self.stats.host_lookups += 1;
    }

    /// Keep model-declared bidirectional spans inside one prefill submission.
    pub fn set_prefill_spans(
        &mut self,
        handle: RequestHandle,
        spans: &[std::ops::Range<usize>],
    ) -> Result<()> {
        let capacity = self.limits.prefill_chunk_size;
        let request = self.request_mut(handle)?;
        if request.last_use != Fence(0)
            || !request.prefill_spans.is_empty()
            || spans.windows(2).any(|p| p[0].end > p[1].start)
            || spans.iter().any(|s| {
                s.start >= s.end
                    || s.end > request.prompt_tokens
                    || s.end - s.start > capacity
                    || (s.start < request.consumed_tokens as usize
                        && (request.consumed_tokens as usize) < s.end)

            })
        {
            return Err("invalid atomic prefill spans or prefix boundary".into());
        }
        request.prefill_spans.extend_from_slice(spans);
        Ok(())
    }

    #[cfg(any(feature = "server", test))]
    pub(crate) fn conditioned_inputs_ready(
        &mut self,
        handle: RequestHandle,
        ready: bool,
    ) -> Result<()> {
        let request = self.request_mut(handle)?;
        request.conditioned_inputs_ready = ready;
        request.epoch += 1;
        Ok(())
    }

    /// Maps immutable prompt feature indices into the compact execution arena.
    #[cfg(test)]
    pub(crate) fn set_conditioned_features(
        &mut self,
        handle: RequestHandle,
        ranges: &[std::ops::Range<usize>],
    ) -> Result<()> {
        let request = self.request_mut(handle)?;
        if request.last_use != Fence(0)
            || request.conditioned_features.is_some()
            || ranges.iter().any(|range| range.is_empty())
            || ranges.windows(2).any(|pair| pair[0].end > pair[1].start)
        {
            return Err("invalid conditioned feature execution ranges".into());
        }
        request.conditioned_features = Some(ranges.to_vec());
        Ok(())
    }

    /// Partitions ordered `(index, input)` pairs into contiguous `inputs` index ranges
    /// whose total feature count fits within `capacity`, paired with each window's
    /// `prefill_end` (`next_window.token_span.start`, or `prompt_tokens` for the last).
    #[cfg(any(feature = "server", test))]
    fn partition_conditioned_windows<'a>(
        inputs: impl IntoIterator<Item = (usize, &'a ConditionedInput)>,
        capacity: usize,
        prompt_tokens: usize,
    ) -> Vec<(std::ops::Range<usize>, usize)> {
        if capacity == 0 {
            return Vec::new();
        }
        let mut windows: Vec<(std::ops::Range<usize>, usize)> = Vec::new();
        let mut features = 0usize;
        for (index, input) in inputs {
            if windows.is_empty() || features + input.feature_range.len() > capacity {
                if let Some(previous) = windows.last_mut() {
                    previous.1 = input.token_span.start;
                }
                windows.push((index..index, prompt_tokens));
                features = 0;
            }
            windows.last_mut().unwrap().0.end = index + 1;
            features += input.feature_range.len();
        }
        windows
    }

    /// Prefill window boundaries enforced by `set_conditioned_inputs` for a prompt of
    /// `prompt_tokens` starting at `consumed` tokens.
    #[cfg(any(feature = "server", test))]
    pub(crate) fn conditioned_window_ends(
        &self,
        prompt_tokens: usize,
        consumed: usize,
        inputs: &[ConditionedInput],
    ) -> Vec<usize> {
        let mut ends: Vec<usize> = Self::partition_conditioned_windows(
            inputs
                .iter()
                .enumerate()
                .filter(|(_, input)| input.token_span.end > consumed),
            self.capabilities.vision.features_per_request,
            prompt_tokens,
        )
        .into_iter()
        .map(|(_, prefill_end)| prefill_end)
        .collect();
        ends.sort_unstable();
        ends.dedup();
        ends
    }

    #[cfg(any(feature = "server", test))]
    pub(crate) fn set_conditioned_inputs(
        &mut self,
        handle: RequestHandle,
        inputs: &[ConditionedInput],
    ) -> Result<()> {
        let maximum = self
            .capabilities
            .vision
            .patch_capacities
            .last()
            .copied()
            .unwrap_or(0);
        let capacity = self.capabilities.vision.features_per_request;
        let merge = self.capabilities.vision.patches_per_feature;
        let request = self.request(handle)?;
        if request.last_use != Fence(0)
            || request.conditioned_features.is_some()
            || inputs.windows(2).any(|pair| {
                pair[0].token_span.end > pair[1].token_span.start
                    || pair[0].feature_range.end > pair[1].feature_range.start
            })
            || inputs.iter().any(|input| {
                input.token_span.is_empty()
                    || input.token_span.end > request.prompt_tokens
                    || input.token_span.end <= request.consumed_tokens as usize
                    || input.feature_range.is_empty()
                    || input.feature_range.len() > capacity
                    || input.patches == 0
                    || input.patches > maximum
                    || merge == 0
                    || input.patches % merge != 0
                    || input.feature_range.len() != input.patches / merge
            })
        {
            return Err("conditioned inputs violate prompt or prepared vision geometry".into());
        }
        let windows: VecDeque<ConditionedWindow> = Self::partition_conditioned_windows(
            inputs.iter().enumerate(),
            capacity,
            request.prompt_tokens,
        )
        .into_iter()
        .map(|(range, prefill_end)| ConditionedWindow {
            token_start: inputs[range.start].token_span.start,
            prefill_end,
            features: inputs[range.clone()]
                .iter()
                .map(|input| input.feature_range.clone())
                .collect(),
            patches: inputs[range.clone()]
                .iter()
                .map(|input| input.patches)
                .collect(),
            inputs: range,
        })
        .collect();
        if windows.iter().any(|window| request.prefill_spans.iter().any(|span| {
            (span.start < window.token_start && window.token_start < span.end)
                || (span.start < window.prefill_end && window.prefill_end < span.end)
        })) {
            return Err("conditioned input windows cannot split atomic prefill spans".into());
        }
        if handle
            .generation
            .checked_add(windows.len().saturating_sub(1) as u64)
            .is_none_or(|generation| generation > i64::MAX as u64)
        {
            return Err("request generation cannot cover its conditioned input windows".into());
        }
        if let Some(window) = windows.front() {
            self.set_vision_images(handle, &window.patches.iter().copied().collect::<Vec<_>>())?;
        }
        if windows.len() > 1 {
            // Unsubmitted page reservations may be rebound around the snapshot's backing pages.
            let pages = std::mem::take(&mut self.request_mut(handle)?.reserved_pages);
            let count = pages.len();
            self.free_pages.extend(pages);
            let resources = self.ensure_resources(count, 1);
            let snapshot = if resources.is_ok() {
                self.reserve_snapshot(count)
            } else {
                None
            };
            let mut reserved: Vec<_> = (0..count)
                .map(|_| self.free_pages.pop_first().unwrap())
                .collect();
            reserved.reverse();
            self.request_mut(handle)?.reserved_pages = reserved;
            if let Err(error) = resources {
                let cache = self.cache.stats();
                let mut prefix = self.request(handle)?.prefix;
                let mut own_checkpoints = 0;
                let mut exclusive_prefix = true;
                while let Some(id) = prefix {
                    let checkpoint = self.cache.checkpoint(id)?;
                    exclusive_prefix &= checkpoint.pin_count() == 1;
                    own_checkpoints += 1;
                    prefix = checkpoint.parent();
                }
                let quiescent = exclusive_prefix
                    && cache.published_checkpoints == own_checkpoints
                    && cache.pending_checkpoints == 0
                    && cache.retired_pages == 0
                    && cache.retired_snapshots == 0
                    && self.slots.iter().filter(|slot| slot.request.is_some()).count() == 1
                    && self.tickets.is_empty()
                    && self.submissions.is_empty()
                    && self.retired.is_empty();
                if quiescent {
                    return Err(crate::Error::admission(
                        crate::AdmissionError::Context,
                        "request pages and a conditioned input checkpoint exceed prepared storage",
                    ));
                }
                return Err(error);
            }
            self.request_mut(handle)?.window_snapshot =
                Some(snapshot.ok_or("conditioned input window lacks reserved snapshot storage")?);
        }
        let request = self.request_mut(handle)?;
        request.conditioned_features = Some(
            windows
                .front()
                .map_or_else(Vec::new, |window| window.features.clone()),
        );
        request.conditioned_inputs_ready = inputs.is_empty();
        request.checkpoints.retain_window_ends(windows.iter().map(|window| window.prefill_end));
        request.conditioned_windows = windows;
        Ok(())
    }

    #[cfg(any(feature = "server", test))]
    pub(crate) fn resume_conditioned_window(
        &mut self,
        handle: RequestHandle,
    ) -> Result<RequestHandle> {
        let request = self.request(handle)?;
        if !request.window_snapshot_ready
            || request.window_snapshot.is_none()
            || request.pending != 0
            || request.last_use > self.completed
            || request.generated_tokens != 0
            || request.conditioned_windows.len() < 2
            || request.boundary_capture.is_some()
        {
            return Err("conditioned window restore requires a completed private checkpoint before generation".into());
        }
        let generation = handle
            .generation
            .checked_add(1)
            .filter(|generation| *generation <= i64::MAX as u64)
            .ok_or("request generation exhausted")?;
        self.slots[handle.slot as usize].generation = generation;
        let next_handle = RequestHandle {
            slot: handle.slot,
            generation,
        };
        let request = self.request_mut(handle)?;
        request.handle = next_handle;
        request.conditioned_windows.pop_front();
        let window = request.conditioned_windows.front().unwrap();
        request.conditioned_features = Some(window.features.clone());
        request.vision_patches = window.patches.clone();
        request.conditioned_inputs_ready = false;
        request.window_snapshot_ready = false;
        request.window_restore = true;
        request.phase = RequestPhase::Restore;
        Ok(next_handle)
    }

    pub fn set_vision_images(&mut self, handle: RequestHandle, patches: &[usize]) -> Result<()> {
        let vision = &self.capabilities.vision;
        let maximum = *vision
            .patch_capacities
            .last()
            .ok_or("vision is unsupported")?;
        let maximum_features = vision.features_per_request;
        let merge = vision.patches_per_feature;
        if patches.iter().try_fold(0usize, |total, count| total.checked_add(count / merge))
            .is_none_or(|total| total > maximum_features)
        {
            return Err("images exceed prepared feature storage".into());
        }
        let request = self.request_mut(handle)?;
        if request.last_use != Fence(0)
            || !request.vision_patches.is_empty()
            || request.image_slot.is_some()
            || patches.is_empty()
            || patches
                .iter()
                .any(|count| *count == 0 || *count > maximum || *count % merge != 0)
        {
            return Err("vision images must be assigned once before request initialization".into());
        }
        let slot = self.free_image_slots.pop_first().ok_or_else(|| crate::Error::admission(
            crate::AdmissionError::Capacity, "image feature slots are occupied or awaiting GPU retirement"))?;
        let request = self.request_mut(handle)?;
        request.image_slot = Some(slot);
        request.vision_patches.extend(patches.iter().copied());
        Ok(())
    }

    /// Plans one operation without submitting GPU work or reserving new pages.
    pub fn plan(&self) -> Option<ScheduledPlan> {
        self.select_plan()
    }

    fn speculative_tokens(&self, request: &LiveRequest, width: usize) -> usize {
        let context = self.limits.max_sequence_tokens - request.scheduled_consumed as usize;
        let output = (request.max_new_tokens - request.generated_tokens) as usize;
        let output = output.saturating_sub(self.pending_ceiling(request));
        let proposal = if request.grammar_constrained { 1 } else { width };
        width.min(context).min(output).min(proposal)
    }

    /// Records resource use before enqueueing the matching GPU operation.
    /// A CUDA submission failure requires stream drain before retirement can advance.
    pub fn commit(&mut self, plan: &ScheduledPlan, fence: Fence) -> Result<()> {
        if !Arc::ptr_eq(&plan.owner, &self.plan_owner) {
            return Err("execution plan belongs to another scheduler".into());
        }
        let step = &plan.step;
        step.validate_mixed()?;
        if fence <= self.submitted || fence.0 > i64::MAX as u64 {
            return Err("submission fences must increase within int64 range".into());
        }
        let key = cost::Key::from_step(step);
        let observed_at_ns = self.costs.observation(key).and_then(|(_, observed, _)| observed);
        let origin = match plan.origin {
            PlanOrigin::Ordinary if observed_at_ns.is_none() => PlanOrigin::Discovery,
            origin => origin,
        };
        self.refresh.validate(origin)?;
        if origin.is_acceptance()
            && (self.speculative_fixed_width.is_some() || step.token_capacity <= 1
                || !matches!(step.kind, GraphKind::Speculative | GraphKind::Mixed)) {
            return Err("acceptance learning requires an adaptive speculative choice".into());
        }
        if let PlanOrigin::RefreshStart(target) = origin {
            if self.costs.duration_key(target).is_none_or(|duration| duration == 0) || self.costs.is_fresh(target) {
                return Err("refresh target must have a stale measured cost".into());
            }
            if target != key {
                return Err("refresh must execute its physical target".into());
            }
        }
        let feedback = self.plan_requires_feedback(plan);
        let empty_queue = self.plan_requires_empty_queue(plan);
        if self.submissions.len() >= 2
            || (empty_queue && !self.submissions.is_empty())
            || self.submissions.values().any(|step| step.requires_feedback)
        {
            return Err("submission window or feedback barrier is full".into());
        }
        if !self.submission_window_available(plan.estimated_duration_ns) {
            return Err("in-flight execution requires completion feedback".into());
        }
        for (lane, epoch) in step.lanes.iter().zip(&plan.epochs) {
            let request = self.request(lane.request)?;
            if request.epoch != *epoch {
                return Err("execution plan has stale request state".into());
            }
            if let Some(expected_variant) = step.variant
                && request.variant != expected_variant
            {
                return Err("variant-scoped execution plan mixes requests from different variants".into());
            }
        }
        if step.lanes.len() > step.batch_capacity {
            return Err("scheduled step exceeds batch capacity".into());
        }
        let mut needed = Vec::new();
        for lane in &step.lanes {
            let request = self.request(lane.request)?;
            let through = lane
                .start_position
                .checked_add(lane.tokens as u64)
                .ok_or("consumed token overflow")?;
            if through > self.limits.max_sequence_tokens as u64 {
                return Err("scheduled request exceeds sequence capacity".into());
            }
            let pages = self.pages_through(request, through);
            if pages > request.reserved_pages.len() {
                return Err("scheduled step exceeds the request's reserved page budget".into());
            }
            let next_consumed_ceiling = lane.start_position
                .checked_add(step.lane_advance_ceiling(lane) as u64)
                .ok_or("consumed token overflow")?;
            needed.push((lane.request, pages, next_consumed_ceiling));
        }
        let expected_lengths = (step.kind == GraphKind::Speculative && self.gpu_prefix_allocation(step.batch_capacity,
            step.draft_tokens, step.token_capacity, step.packed_token_capacity)).then(|| {
            let mask = step.lanes.iter().fold(0, |mask, lane| mask | 1 << lane.request.slot);
            self.estimated_round_lengths(mask, step.batch_capacity, step.draft_tokens, step.token_capacity, step.packed_token_capacity, false)
        });
        let expected_tokens = std::array::from_fn(|slot| step.lanes.iter().enumerate()
            .find(|(_, lane)| lane.request.slot as usize == slot).map_or(0.0, |(row, lane)| {
                if step.lane_kind(row) == GraphKind::Speculative {
                    self.expected_speculative_tokens(self.request(lane.request).unwrap(), expected_lengths.as_ref().map_or(lane.tokens, |lengths| lengths[slot]))
                } else if matches!(step.lane_kind(row), GraphKind::Decode | GraphKind::Resume) { 1.0 }
                else if step.lane_kind(row).is_prefill() { lane.tokens as f64 } else { 0.0 }
            }));
        let participants = self.service_participants();
        let submitted_timing = SubmittedTiming {
            retained_ns: plan.selected_cost.retained_ns,
            observed_at_ns: plan.selected_cost.observed_at_ns,
            freshness: plan.selected_cost.freshness,
            origin: match origin {
                PlanOrigin::Ordinary => TimingOrigin::Ordinary,
                PlanOrigin::Discovery => TimingOrigin::Discovery,
                PlanOrigin::AcceptanceStart(_) => TimingOrigin::Acceptance,
                _ => TimingOrigin::Refresh,
            },
            credit_ns: if origin.is_acceptance() { self.refresh.acceptance_credit_ns } else { self.refresh.credit_ns }, commit_ns: self.now_ns,
            selected_at_ns: plan.selected_cost.selected_at_ns,
            refresh_episode: match origin {
                PlanOrigin::RefreshStart(_) | PlanOrigin::AcceptanceStart(_) => Some(fence.0),
                _ => None,
            },
        };
        for lane in &step.lanes { self.promote_request_anchor(lane.request)?; }
        self.commit_checkpoint_plans(&plan.checkpoint_plans, fence)?;
        self.commit_checkpoint_copies(step)?;
        let non_terminal_prefill = self.is_non_terminal_prefill_step_for(
            step.variant.unwrap_or(0),
            step.kind,
            step.batch_capacity,
            step.token_capacity,
            step.packed_token_capacity,
        );
        for (handle, pages, next_consumed_ceiling) in needed {
            let request = self.request_mut(handle)?;
            let allocated: Vec<_> = (0..pages)
                .map(|_| request.reserved_pages.pop().unwrap())
                .collect();
            request.private_pages.extend(allocated);
            request.scheduled_consumed = next_consumed_ceiling;
            if non_terminal_prefill {
                request.deferred_prefill = true;
            }
            request.last_use = fence;
            request.pending += 1;
            if let Some(prefix) = request.prefix {
                self.cache.mark_used(prefix, fence)?;
            }
        }
        self.submitted = fence;
        self.refresh.commit(origin, fence, step);
        self.costs.record_attempt(key);
        if let PlanOrigin::RefreshStart(target) = origin {
            self.costs.record_attempt(target);
        }
        let cold_seed_prefill = plan.cold_seed_prefill;
        let expected_finish_ns = self
            .now_ns
            .saturating_add(self.window_remaining().unwrap_or(0))
            .saturating_add(plan.estimated_duration_ns);
        self.submissions.insert(
            fence,
            Submission {
                step: ScheduledStep { requires_feedback: feedback, ..step.clone() },
                expected_finish_ns,
                estimated_duration_ns: plan.estimated_duration_ns,
                participants,
                expected_tokens,
                origin,
                timing: submitted_timing,
                cold_seed_prefill,
            },
        );
        Ok(())
    }

    pub fn complete(
        &mut self,
        fence: Fence,
        records: &[CompletionRecord],
        timing: crate::execution::ExecutionTiming,
    ) -> Result<Vec<GeneratedToken>> {
        self.complete_with_survival(fence, records, timing, None)
    }

    pub fn complete_with_survival(
        &mut self,
        fence: Fence,
        records: &[CompletionRecord],
        timing: crate::execution::ExecutionTiming,
        survival: Option<&[Vec<f32>]>,
    ) -> Result<Vec<GeneratedToken>> {
        if self.submissions.get(&fence).is_some_and(|s| s.kind == GraphKind::Speculative && s.draft_tokens > 0
            && self.gpu_prefix_allocation(s.batch_capacity, s.draft_tokens, s.token_capacity, s.packed_token_capacity)) {
            return Err("speculative round completion requires its terminal confidence sidecar".into());
        }
        self.complete_inner(fence, records, timing, survival, None)
    }

    pub fn complete_packed_round(
        &mut self,
        fence: Fence,
        records: &[CompletionRecord],
        timing: crate::execution::ExecutionTiming,
        confidence: &[Vec<f32>],
    ) -> Result<Vec<GeneratedToken>> {
        self.complete_packed_round_with_survival(fence, records, timing, confidence, None)
    }

    pub fn complete_packed_round_with_survival(
        &mut self,
        fence: Fence,
        records: &[CompletionRecord],
        timing: crate::execution::ExecutionTiming,
        confidence: &[Vec<f32>],
        survival: Option<&[Vec<f32>]>,
    ) -> Result<Vec<GeneratedToken>> {
        let step = self.submissions.get(&fence)
            .ok_or("speculative round completion has no submission")?.step.clone();
        if step.kind != GraphKind::Speculative || step.packed_token_capacity == 0 || confidence.len() < step.batch_capacity
            || confidence.iter().any(|row| row.len() != self.capabilities.completion_token_capacity - 1)
            || step.lanes.iter().enumerate().any(|(row, _)| confidence[row][..step.draft_tokens]
                .iter().any(|p| !p.is_finite() || !(0.0..=1.0).contains(p))) {
            return Err("invalid speculative round confidence sidecar".into());
        }
        self.complete_inner(fence, records, timing, survival, Some(confidence))
    }

    fn complete_inner(
        &mut self,
        fence: Fence,
        records: &[CompletionRecord],
        timing: crate::execution::ExecutionTiming,
        survival: Option<&[Vec<f32>]>,
        confidence: Option<&[Vec<f32>]>,
    ) -> Result<Vec<GeneratedToken>> {
        if records.len() < self.limits.request_capacity() || records.len() > REQUEST_LANES {
            return Err("completion does not cover the prepared request capacity".into());
        }
        if let Some(survival) = survival {
            crate::execution::validate_speculative_survival(survival, records)?;
        }
        if self.submissions.first_key_value().map(|(next, _)| *next) != Some(fence) {
            return Err("completion fence must match the oldest submitted step".into());
        }
        let step = self.submissions.get(&fence).unwrap();
        if records.iter().enumerate().any(|(slot, record)| {
            record.status != 0
                && !step
                    .lanes
                    .iter()
                    .any(|lane| lane.request.slot as usize == slot)
        }) {
            return Err(
                "completion contains an active physical slot outside the submitted lanes".into(),
            );
        }
        // Validate every live lane before committing any completion state.
        if step.kind == GraphKind::Speculative && step.packed_token_capacity != 0 {
            let mut physical = 0usize;
            for lane in &step.lanes {
                let record = &records[lane.request.slot as usize];
                record.validate_vector()?;
                let vector = record.vector.as_ref().ok_or("speculative round completion requires a token vector")?;
                if record.status != 0 && record.status != 3 {
                    let offered = usize::try_from(vector.offered_drafts)
                        .map_err(|_| "negative speculative prefix offer")?;
                    if offered >= lane.tokens || vector.verification_width != step.token_capacity as i64 {
                        return Err("speculative round completion exceeds its frozen lane ceiling".into());
                    }
                    if record.status == 2 && vector.emitted_count == 0 {
                        if offered != 0 {
                            return Err("finished speculative no-op cannot offer draft positions".into());
                        }
                    } else {
                        physical = physical.checked_add(offered + 1).ok_or("speculative row count overflow")?;
                    }
                }
            }
            if physical > step.packed_token_capacity {
                return Err("speculative round completion exceeds its physical row budget".into());
            }
        }
        for (row, lane) in step.lanes.iter().enumerate() {
            let kind = step.lane_kind(row);
            records[lane.request.slot as usize].validate_vector()?;
            let Ok(request) = self.request(lane.request) else {
                continue;
            };
            if matches!(
                kind,
                GraphKind::Init
                    | GraphKind::Restore
                    | GraphKind::Snapshot
                    | GraphKind::Vision
            ) {
                let record = &records[lane.request.slot as usize];
                if !(1..=3).contains(&record.status)
                    || record.generation != lane.request.generation as i64
                    || record.submission_sequence != fence.0 as i64
                    || (record.status != 3
                        && (record.consumed_tokens != request.consumed_tokens as i64
                            || record.generated_tokens != request.generated_tokens as i64
                            || record.token_id != -1
                            || record.vector.as_ref().is_some_and(|v| v.emitted_count != 0)))
                {
                    return Err(
                        "state-transfer completion is inactive or has mismatched generation, sequence or counters".into(),
                    );
                }
                continue;
            }
            let record = &records[lane.request.slot as usize];
            if let Some(survival) = survival {
                let observed = if matches!(kind, GraphKind::Speculative) && record.status != 3 {
                    let vector = record.vector.as_ref().ok_or("speculative survival requires a completion vector")?;
                    let offered = vector.offered_drafts as usize;
                    if vector.emitted_count > vector.accepted_drafts { offered }
                    else { vector.accepted_drafts as usize }
                } else { 0 };
                if survival[lane.request.slot as usize].iter().enumerate()
                    .any(|(depth, p)| (*p != -1.0) != (depth < observed)) {
                    return Err("speculative survival does not match the observed logical prefix".into());
                }
            }
            let emitted = record.generated_tokens - request.generated_tokens as i64;
            let width = if matches!(kind, GraphKind::Speculative) {
                step.token_capacity as i64
            } else {
                1
            };
            if let Some(vector) = record.vector.as_ref() {
                if vector.emitted_count != emitted
                    || (matches!(kind, GraphKind::Speculative)
                        && (vector.verification_width != width
                            || record.consumed_tokens - request.consumed_tokens as i64 != emitted))
                {
                    return Err("token vector does not match committed request progress".into());
                }
            } else if matches!(kind, GraphKind::Speculative) {
                return Err("speculative completion requires a token vector".into());
            }
            if record.generation != lane.request.generation as i64
                || record.submission_sequence != fence.0 as i64
                || !(1..=3).contains(&record.status)
                || record.consumed_tokens < request.consumed_tokens as i64
                || record.consumed_tokens as u64 > lane.start_position + lane.tokens as u64
                || record.generated_tokens < request.generated_tokens as i64
                || record.generated_tokens > request.generated_tokens as i64 + width
                || (kind == GraphKind::Decode && record.status != 3
                    && record.consumed_tokens - request.consumed_tokens as i64 != emitted)
                || (matches!(kind, GraphKind::Decode | GraphKind::Speculative)
                    && (record.consumed_tokens - request.consumed_tokens as i64 > lane.tokens as i64
                        || record.generated_tokens - request.generated_tokens as i64 > lane.tokens as i64))
                || record.generated_tokens > request.max_new_tokens as i64
                || (record.status == 1
                    && !matches!(kind, GraphKind::Speculative)
                    && record.consumed_tokens as u64 != lane.start_position + lane.tokens as u64)
                || (record.status == 1
                    && matches!(
                        kind,
                        GraphKind::Decode
                            | GraphKind::Speculative
                            | GraphKind::Resume
                    )
                    && record.generated_tokens == request.generated_tokens as i64)
                || (record.status == 1
                    && matches!(
                        request.phase,
                        RequestPhase::Finishing | RequestPhase::Snapshot
                    ))
                || (record.generated_tokens > request.generated_tokens as i64
                    && u32::try_from(record.token_id).is_err())
            {
                return Err(
                    "completion counters, generation or token do not match the live request".into(),
                );
            }
        }
        self.refresh.validate_completion(step.origin, timing)?;
        let submission = self.submissions.remove(&fence).unwrap();
        self.refresh.complete(submission.origin, timing);
        self.observe_execution(&submission.step, timing);
        if submission.cold_seed_prefill
            && !self.costs.has_measured_prefill_peer(submission.step.kind)
        {
            self.costs.arm_cold_seed_backoff(submission.step.kind);
        }
        let step = submission.step;
        let now_ns = self.now_ns;
        // One population update per round: this path for host estimates, `observe_packed_forecasts` for GPU confidence.
        let gpu_confidence = self.gpu_confidence();
        let host_population = !gpu_confidence;
        let collect_calibration = confidence.is_some() && gpu_confidence;
        let mut population = Vec::new();
        let mut calibration = Vec::new();
        let mut useful_tokens = [0u64; REQUEST_LANES];
        let mut generated = Vec::new();
        let mut boundaries = Vec::new();
        let mut captures = Vec::new();
        let mut window_snapshots = Vec::new();
        for (row, lane) in step.lanes.iter().enumerate() {
            let kind = step.lane_kind(row);
            let record = &records[lane.request.slot as usize];
            if matches!(
                kind,
                GraphKind::Init
                    | GraphKind::Restore
                    | GraphKind::Snapshot
                    | GraphKind::Vision
            ) {
                let Ok(request) = self.request_mut(lane.request) else {
                    continue;
                };
                let was_terminal_cleanup =
                    kind == GraphKind::Snapshot && policy::terminal_cleanup(request);
                request.pending -= 1;
                if record.status == 3 {
                    request.error_code = Some(record.error_code);
                    request.terminal_snapshot_ready = false;
                    request.phase = RequestPhase::Finishing;
                    if self.snapshot_discovery == Some(lane.request) {
                        self.snapshot_discovery = None;
                    }
                } else if kind == GraphKind::Snapshot {
                    if request.boundary_capture.is_some() {
                        boundaries.push(lane.request);
                    } else {
                        request.terminal_snapshot_ready = true;
                        request.phase = RequestPhase::Finishing;
                        self.stats.checkpoint_endpoint_captures += 1;
                        if self.snapshot_discovery == Some(lane.request) {
                            self.snapshot_discovery = None;
                        }
                    }
                } else {
                    if kind == GraphKind::Vision {
                        request.vision_patches.pop_front();
                    }
                    if kind == GraphKind::Restore && request.window_restore {
                        request.window_restore = false;
                        if request.conditioned_windows.len() == 1 {
                            window_snapshots.extend(request.window_snapshot.take());
                        }
                    }
                    request.phase = request.prompt_phase();
                }
                if was_terminal_cleanup {
                    self.costs.clear_cold_seed_backoff();
                }
                continue;
            }
            let (finished, prefill, output, preserve_first_output_wait) =
                match self.request(lane.request) {
                    Ok(request) => {
                        let finished = record.status == 3
                            || ((record.status >= 2
                                || record.generated_tokens == request.max_new_tokens as i64)
                                && record.consumed_tokens >= request.prompt_tokens as i64);
                        let prefill = if kind.is_prefill() {
                            record.consumed_tokens as u64 - request.consumed_tokens
                        } else {
                            0
                        };
                        let output =
                            (record.generated_tokens - request.generated_tokens as i64) as u32;
                        let preserve = self.preserves_first_output_wait(
                            kind, request, record, finished, prefill, output,
                        );
                        (finished, prefill, output, preserve)
                    }
                    Err(_) => continue,
                };
            let request = self.request_mut(lane.request).unwrap();
            request.pending -= 1;
            if matches!(kind, GraphKind::Speculative)
                && record.status != 3
            {
                let vector = record.vector.as_ref().unwrap();
                let offered = vector.offered_drafts as usize;
                let survival = survival.map(|rows| rows[lane.request.slot as usize].as_slice());
                request.acceptance.observe(
                    record.generated_tokens as u32,
                    offered,
                    vector.accepted_drafts as usize,
                    vector.emitted_count > vector.accepted_drafts,
                    survival,
                );
                // The population and GPU confidence calibration learn from the exact
                // offered, determined prefix outcomes that update the request's profile.
                if host_population || collect_calibration {
                    let mut row_population = Vec::new();
                    for (depth, realized) in speculation::observed_prefixes(
                        offered,
                        vector.accepted_drafts as usize,
                        vector.emitted_count > vector.accepted_drafts,
                        survival,
                    ) {
                        if host_population {
                            row_population.push((depth, realized));
                        }
                        if collect_calibration {
                            calibration.push((row, depth, realized));
                        }
                    }
                    if !row_population.is_empty() {
                        population.push((request.forecast_key(), row_population));
                    }
                }
            }
            if record.status == 3 {
                request.error_code = Some(record.error_code);
            }
            if record.status != 3 {
                request
                    .accounting
                    .credit(prefill, output, now_ns, preserve_first_output_wait);
                useful_tokens[lane.request.slot as usize] = prefill + u64::from(output);
            }
            if kind == GraphKind::TerminalPrefill && record.status != 3 {
                request.deferred_prefill = false;
            }
            request.consumed_tokens = record.consumed_tokens as u64;
            if record.generated_tokens > request.generated_tokens as i64 {
                request.accounting.pending_publication_fence = Some(fence);
                let count = (record.generated_tokens - request.generated_tokens as i64) as usize;
                for index in 0..count {
                    let token = record.vector.as_ref().map_or(record.token_id, |v| v.tokens[index]) as u32;
                    request.history.append(&[token], &[])?;
                    request.tokens.push(token);
                    request.generated_tokens += 1;
                    generated.push(GeneratedToken {
                        request: lane.request,
                        token,
                        finished: finished && index + 1 == count,
                    });
                }
            }
            request.phase = if finished {
                if request.consumed_tokens > request.prefix_tokens
                    && request.error_code.is_none()
                    && !request.deferred_prefill
                {
                    RequestPhase::Snapshot
                } else {
                    RequestPhase::Finishing
                }
            } else if request.consumed_tokens < request.prompt_tokens as u64 {
                RequestPhase::Prefill
            } else if request.generated_tokens == 0 {
                RequestPhase::Resume
            } else {
                RequestPhase::Decode
            };
            if request.phase == RequestPhase::Snapshot {
                request.accounting.terminal_since_ns.get_or_insert(now_ns);
            }
            if kind.is_prefill() && request.error_code.is_none() {
                let endpoint = request.consumed_tokens;
                if !finished
                    && request.conditioned_windows.len() > 1
                    && request.vision_patches.is_empty()
                    && request.conditioned_windows.front().is_some_and(|window| endpoint as usize == window.prefill_end)
                {
                    captures.push((
                        lane.request,
                        Some(BoundaryKind::ConditionedWindow),
                        endpoint,
                        RequestPhase::Restore,
                    ));
                    continue;
                }
                if !finished && request.consumed_tokens < request.prompt_tokens as u64 {
                    request.phase = request.prompt_phase();
                }
                if !request.deferred_prefill
                    && let Some(capture) = request.checkpoint_capture
                    && capture.fence == fence
                    && capture.endpoint == endpoint
                {
                    let kind = if endpoint == request.prompt_tokens as u64 { BoundaryKind::Prompt } else { BoundaryKind::Message };
                    captures.push((lane.request, Some(kind), endpoint, request.phase));
                }
            }
            if request.phase == RequestPhase::Snapshot
                && request.pending == 0
                && request.terminal_snapshot.is_none()
                && captures.last().is_none_or(|c| c.0 != lane.request)
            {
                captures.push((lane.request, None, request.consumed_tokens, RequestPhase::Finishing));
            }
            if request.pending == 0 {
                request.scheduled_consumed = request.consumed_tokens;
            }
        }
        for (forecast_key, row_population) in population {
            self.forecasts_for_key_mut(forecast_key)
                .observe_population_row(&row_population);
        }
        if let Some(confidence) = confidence {
            self.observe_packed_forecasts(&step, records, confidence, &calibration);
        }
        for lane in &step.lanes {
            let pending = self.pending_token_ceiling(lane.request) as u64;
            if let Ok(request) = self.request_mut(lane.request) {
                request.scheduled_consumed = request.consumed_tokens.saturating_add(pending);
            }
        }
        self.advance_retirement(fence)?;
        for snapshot in window_snapshots {
            self.release_snapshot(snapshot);
        }
        for handle in boundaries {
            self.publish_boundary(handle)?;
        }
        self.credit_checkpoint_decode(&step, &useful_tokens, &generated, timing);
        for (handle, kind, endpoint, resume) in captures {
            if matches!(resume, RequestPhase::Snapshot | RequestPhase::Finishing) {
                let request = self.request_mut(handle)?;
                if request.pending == 0 {
                    let unused = std::mem::take(&mut request.reserved_pages);
                    self.free_pages.extend(unused);
                }
            }
            let armed = if matches!(kind, Some(BoundaryKind::ConditionedWindow)) { None }
                else { self.request_mut(handle)?.checkpoint_capture.take() };
            let snapshot = if matches!(kind, Some(BoundaryKind::ConditionedWindow)) {
                self.request(handle)?.window_snapshot
            } else if let Some(capture) = armed {
                if self.checkpoint_copy_allowed(handle, capture)? {
                    self.request_mut(handle)?.checkpoint_copy_ns = capture.copy_ns;
                    Some(capture.snapshot)
                } else {
                    self.request_mut(handle)?.checkpoints.refund_copy(capture.copy_ns);
                    self.release_snapshot(capture.snapshot);
                    None
                }
            } else if kind.is_none() { self.allocate_terminal_capture(handle)? } else { None };
            let request = self.request_mut(handle)?;
            if let Some(snapshot) = snapshot {
                if let Some(kind) = kind {
                    match kind {
                        BoundaryKind::Message => request.message_snapshot = Some(snapshot),
                        BoundaryKind::Prompt => request.prompt_snapshot = Some(snapshot),
                        BoundaryKind::ConditionedWindow => {}
                    }
                    request.boundary_capture = Some(BoundaryCapture {
                        kind,
                        snapshot,
                        consumed_tokens: endpoint,
                        resume,
                        role: armed.map_or(RetentionRole::Endpoint, |capture| capture.role),
                    });
                } else {
                    request.terminal_snapshot = Some(snapshot);
                }
                request.phase = RequestPhase::Snapshot;
                // A capture whose resume retires the request starts terminal retirement; mid-request
                // boundary captures resume generation and must leave the start time at EOS.
                if matches!(resume, RequestPhase::Snapshot | RequestPhase::Finishing) {
                    request.accounting.terminal_since_ns.get_or_insert(now_ns);
                }
            } else if request.phase == RequestPhase::Snapshot {
                request.phase = RequestPhase::Finishing;
            }
        }
        for lane in &step.lanes {
            let release = self.request_mut(lane.request).ok().and_then(|request| {
                let capture = request.checkpoint_capture?;
                if capture.fence > fence {
                    return None;
                }
                request.checkpoint_capture = None;
                request.checkpoints.refund_copy(capture.copy_ns);
                Some(capture)
            });
            if let Some(capture) = release { self.release_snapshot(capture.snapshot); }
        }
        self.observe_service(fence, &submission.participants, &useful_tokens, timing);
        self.refill_reservations()?;
        Ok(generated)
    }

    fn publish_boundary(&mut self, handle: RequestHandle) -> Result<()> {
        let request = self.request(handle)?;
        let capture = request.boundary_capture.ok_or("missing boundary capture")?;
        if matches!(capture.kind, BoundaryKind::ConditionedWindow) {
            let request = self.request_mut(handle)?;
            request.boundary_capture = None;
            request.window_snapshot_ready = true;
            request.phase = RequestPhase::Restore;
            return Ok(());
        }
        let pages = capture.consumed_tokens as usize / self.capabilities.page_tokens
            - request.prefix_tokens as usize / self.capabilities.page_tokens;
        let proposal = Publication {
            parent: request.prefix,
            consumed_tokens: capture.consumed_tokens,
            tail_pages: request.private_pages[..pages].to_vec(),
            snapshot: StateSnapshot {
                id: capture.snapshot,
                consumed_tokens: capture.consumed_tokens,
            },
            ready_after: request.last_use,
        };
        let history = request.history.clone();
        let variant = request.variant;
        let result = self.cache.publish_with_retention_for_variant(
            &history,
            &proposal,
            capture.role,
            request.checkpoints.demand_epoch,
            true,
            variant,
        )?;
        if let PublishResult::Created { id, ready } = result {
            if !ready {
                return Err("completed boundary copy was not GPU-ready".into());
            }
            self.record_publication(id);
            self.cache.pin(id)?;
            if let Some(parent) = self.request(handle)?.prefix {
                self.cache.unpin(parent)?;
            }
            let request = self.request_mut(handle)?;
            request
                .shared_pages
                .extend(request.private_pages.drain(..pages));
            request.prefix = Some(id);
            request.prefix_tokens = capture.consumed_tokens;
            request.prefix_snapshot = Some(capture.snapshot);
            self.stats.snapshot_publications += 1;
        } else {
            if let PublishResult::Existing { id, ready: true } = result {
                self.reoffer_publication(id);
            }
            self.release_snapshot(capture.snapshot);
            if let PublishResult::Existing { id, ready: true } = result
                && matches!(capture.resume, RequestPhase::Snapshot | RequestPhase::Finishing)
            {
                self.cache.pin(id)?;
                if let Some(parent) = self.request(handle)?.prefix { self.cache.unpin(parent)?; }
                let snapshot = self.cache.checkpoint(id)?.snapshot();
                let shared_pages = self.cache.page_chain(id)?;
                let request = self.request_mut(handle)?;
                request.prefix = Some(id);
                request.prefix_tokens = capture.consumed_tokens;
                request.prefix_snapshot = Some(snapshot);
                request.shared_pages = shared_pages;
            }
        }
        match capture.role {
            RetentionRole::Anchor => self.stats.checkpoint_anchor_captures += 1,
            RetentionRole::Message => self.stats.checkpoint_message_captures += 1,
            RetentionRole::Endpoint => self.stats.checkpoint_endpoint_captures += 1,
        }
        match capture.kind {
            BoundaryKind::Message => self.stats.message_checkpoints += 1,
            BoundaryKind::Prompt => self.stats.prompt_checkpoints += 1,
            BoundaryKind::ConditionedWindow => unreachable!(),
        }
        let request = self.request_mut(handle)?;
        match capture.kind {
            BoundaryKind::Message => request.message_snapshot = None,
            BoundaryKind::Prompt => request.prompt_snapshot = None,
            BoundaryKind::ConditionedWindow => unreachable!(),
        }
        request.boundary_capture = None;
        request.phase = if capture.resume == RequestPhase::Snapshot {
            RequestPhase::Finishing
        } else {
            capture.resume
        };
        Ok(())
    }

    fn advance_retirement(&mut self, fence: Fence) -> Result<()> {
        let update = self.cache.advance_completed(fence)?;
        self.apply_completion(update);
        self.completed = fence;
        let mut waiting = Vec::new();
        for retired in std::mem::take(&mut self.retired) {
            if retired.through <= fence {
                if let Some(slot) = retired.image_slot {
                    self.free_image_slots.insert(slot);
                }
                self.free_pages.extend(retired.pages);
                for snapshot in retired.snapshots.into_iter().flatten() {
                    self.release_snapshot(snapshot);
                }
                self.slots[retired.slot].retiring = false;
            } else {
                waiting.push(retired);
            }
        }
        self.retired = waiting;
        Ok(())
    }

    /// Toggles device-side grammar enforcement for an active request with no pending GPU work.
    pub fn set_grammar_constrained(
        &mut self,
        handle: RequestHandle,
        constrained: bool,
    ) -> Result<()> {
        let request = self.request(handle)?;
        if request.pending != 0
            || matches!(request.phase, RequestPhase::Inbound | RequestPhase::Finishing)
            || (request.phase == RequestPhase::Snapshot && request.boundary_capture.is_none())
        {
            return Err(
                "grammar constraint mode requires a live request with no pending GPU work".into(),
            );
        }
        self.request_mut(handle)?.grammar_constrained = constrained;
        Ok(())
    }

    /// Pauses a request with pending GPU work from receiving additional steps while its
    /// in-flight frame drains for a checkpoint-preserving park.
    pub fn pause_for_park(&mut self, handle: RequestHandle) -> Result<()> {
        let request = self.request(handle)?;
        if request.pending == 0
            || matches!(request.phase, RequestPhase::Inbound | RequestPhase::Finishing)
        {
            return Err("pausing for park requires an active request with pending GPU work".into());
        }
        self.request_mut(handle)?.paused_for_park = true;
        Ok(())
    }

    /// Transitions a live request with no pending GPU work to terminal checkpoint publication
    /// so the runtime can park and readmit it without discarding KV or recurrent state.
    pub fn finish_for_park(&mut self, handle: RequestHandle) -> Result<()> {
        let request = self.request(handle)?;
        if request.pending != 0 || request.phase == RequestPhase::Inbound {
            return Err(
                "finishing for park requires a live request with no pending GPU work".into(),
            );
        }
        if let Some(capture) = request.boundary_capture
            && matches!(capture.kind, BoundaryKind::ConditionedWindow)
        {
            return Err("cannot park during a conditioned-window boundary capture".into());
        }
        let now_ns = self.now_ns;
        let phase = request.phase;
        let has_boundary = request.boundary_capture.is_some();
        let has_terminal = request.terminal_snapshot.is_some();
        self.request_mut(handle)?.paused_for_park = false;
        match phase {
            RequestPhase::Finishing => Ok(()),
            RequestPhase::Snapshot if has_boundary => {
                let request = self.request_mut(handle)?;
                request.boundary_capture.as_mut().unwrap().resume = RequestPhase::Finishing;
                request.accounting.terminal_since_ns.get_or_insert(now_ns);
                Ok(())
            }
            RequestPhase::Snapshot if has_terminal => Ok(()),
            _ => self.finish_early(handle, false),
        }
    }

    /// Cancels scheduling immediately; resources remain reserved through last GPU use.
    pub fn cancel(&mut self, handle: RequestHandle) -> Result<()> {
        self.retire(handle, false).map(|_| ())
    }

    /// Publishes an immutable terminal snapshot after all writes have completed.
    pub fn finish(&mut self, handle: RequestHandle) -> Result<Option<CheckpointId>> {
        let request = self.request(handle)?;
        if request.phase != RequestPhase::Finishing || request.last_use > self.completed {
            return Err("terminal checkpoint publication requires a finished request and completed GPU writes".into());
        }
        self.retire(handle, true)
    }

    /// Releases live ownership after the executor confirms both streams drained.
    /// Unconfirmed shutdown leaves every live resource and pending fence intact.
    /// Inbound tickets are dropped with their resources; the host store has
    /// drained its transfers before this point.
    pub fn release_after_shutdown(&mut self, shutdown: &Shutdown) -> Result<()> {
        if !shutdown.drained {
            return Err("cannot release request resources before confirmed CUDA drain".into());
        }
        for ticket in std::mem::take(&mut self.tickets).into_values() {
            self.fail_ticket(ticket)?;
        }
        let handles: Vec<_> = self
            .slots
            .iter()
            .filter_map(|slot| slot.request.as_ref().map(|request| request.handle))
            .collect();
        for handle in handles {
            self.cancel(handle)?;
        }
        self.submissions.clear();
        self.refresh.abort();
        self.advance_retirement(self.submitted)
    }

    fn retire(&mut self, handle: RequestHandle, publish: bool) -> Result<Option<CheckpointId>> {
        if self.snapshot_discovery == Some(handle) {
            self.snapshot_discovery = None;
        }
        if self.request(handle)?.phase == RequestPhase::Inbound {
            for ticket in self.tickets.values_mut() {
                ticket.waiters.retain(|(waiter, _)| *waiter != handle);
            }
        }
        let request = self.request(handle)?;
        let publication = (publish && request.terminal_snapshot_ready).then(|| Publication {
            parent: request.prefix,
            consumed_tokens: request.consumed_tokens,
            tail_pages: request.private_pages[..(request.consumed_tokens as usize
                / self.capabilities.page_tokens
                - request.prefix_tokens as usize / self.capabilities.page_tokens)]
                .to_vec(),
            snapshot: StateSnapshot {
                id: request
                    .terminal_snapshot
                    .expect("completed terminal snapshot owns a destination"),
                consumed_tokens: request.consumed_tokens,
            },
            ready_after: request.last_use,
        });
        let refresh_recency = !request.preempted
            && request.error_code.is_none()
            && (publish || request.consumed_tokens > request.admission_reused_tokens
                || request.generated_tokens > 0);
        let prefix = request.prefix;
        let result = match &publication {
            Some(proposal) => {
                let history = request.history.clone();
                let variant = request.variant;
                Some(self.cache.publish_with_retention_for_variant(
                    &history,
                    proposal,
                    RetentionRole::Endpoint,
                    request.checkpoints.demand_epoch,
                    true,
                    variant,
                )?)
            }
            None => None,
        };
        // Completed work is conversation activity, including a client stop after progress.
        // Preemption and cancellation before inference must not advance cache recency.
        if refresh_recency && let Some(id) = result.map(PublishResult::id).or(prefix) {
            let epoch = self.cache.new_use_epoch()?;
            self.cache.touch(id, epoch)?;
            // Duplicate publication can retain a different parent than the request's prefix.
            let parent = if result.is_some() {
                self.cache.checkpoint(id)?.parent()
            } else {
                None
            };
            if let Some(parent) = parent {
                self.cache.touch(parent, epoch)?;
            }
            if self.track_publications {
                if let Some(parent) = parent {
                    self.reused.push(self.cache.checkpoint(parent)?.prefix());
                }
                self.reused.push(self.cache.checkpoint(id)?.prefix());
            }
        }
        let mut request = self.slots[handle.slot as usize].request.take().unwrap();
        if let Some(guard) = request.anchor_guard.take() { self.release_snapshot(guard); }
        let mut snapshot = request.terminal_snapshot;
        if matches!(result, Some(PublishResult::Created { .. })) {
            if let Some(PublishResult::Created { ready: true, .. }) = result {
                self.stats.snapshot_publications += 1;
            }
            request
                .private_pages
                .drain(..publication.as_ref().unwrap().tail_pages.len());
            snapshot = None;
        }
        if let Some(prefix) = request.prefix {
            if !publish || request.error_code.is_some() {
                self.record_publication(prefix);
            }
            self.cache.unpin(prefix)?;
        }
        if request.preempted
            && let Some(
                PublishResult::Created { id, ready: true }
                | PublishResult::Existing { id, ready: true },
            ) = result
        {
            self.record_publication(id);
        }
        self.slots[handle.slot as usize].retiring = true;
        request.private_pages.extend(request.reserved_pages);
        self.retired.push(RetiredRequest {
            image_slot: request.image_slot,
            pages: request.private_pages,
            snapshots: [
                snapshot,
                request.message_snapshot,
                request.prompt_snapshot,
                request.window_snapshot,
                request.checkpoint_capture.map(|capture| capture.snapshot),
            ],
            slot: handle.slot as usize,
            through: request.last_use,
        });
        self.advance_retirement(self.completed)?;
        self.refill_reservations()?;
        Ok(result.map(PublishResult::id).or(request.prefix))
    }
}

mod cache_memory;

#[cfg(test)]
mod boundary_tests;
#[cfg(test)]
mod checkpoint_lifecycle_tests;
#[cfg(test)]
pub(crate) mod tests;

#[cfg(test)]
mod policy_tests;

#[cfg(test)]
mod vision_window_tests;

#[cfg(test)]
mod lifecycle_tests;

#[cfg(test)]
mod speculative_lifecycle_tests;
#[cfg(test)]
mod variant_tests;
