/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Single-lock continuous stream state machine, speculative commit guard,
//! priority delivery queue, atomic zero-unfed fork/checkpoint, and telemetry.

use std::{
    collections::{HashMap, HashSet, VecDeque},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicU64, Ordering},
    },
    time::{SystemTime, UNIX_EPOCH},
};

use ring::digest::{SHA256, digest};
use tokio::sync::broadcast;

use crate::{
    output::tagged::OutputStart,
    server::runtime::qos::{OneShotTransitionAction, decide_one_shot_clear_core},
    stream::{
        safety::{DsmlStreamEvent, StreamDsmlParser, StreamUtf8Decoder},
        types::{
            Channel, ChannelSampling, CheckpointRecord, CheckpointSaveRequest, CommitParityMode,
            CompletedToolCall, Delivery, ForkRequest, StreamConfig, StreamFragment,
            StreamInputRequest, StreamPhase, StreamSnapshot, StreamSummary, TelemetryEvent,
            TelemetryEventKind, UnfedCounts, validate_opaque_id, validate_stream_id,
        },
    },
};

/// Default broadcast channel buffer size for per-stream telemetry taps.
pub const TELEMETRY_CHANNEL_CAPACITY: usize = 256;
/// Bounded resource caps protecting host memory across concurrent callers.
pub const MAX_STREAMS_PER_OWNER: usize = 64;
pub const MAX_TOTAL_STREAMS: usize = 512;
pub const MAX_INBOX_PER_STREAM: usize = 128;
pub const MAX_SNAPSHOTS_PER_STREAM: usize = 32;
pub const MAX_CHECKPOINTS_PER_OWNER: usize = 64;

/// Deterministic ASCII pin ID uniquely scoping `(owner_id, checkpoint_id)` in Selene L3.
pub fn namespaced_pin_id(owner_id: &str, checkpoint_id: &str) -> String {
    let owner_hash = sha256_hex(owner_id.as_bytes());
    let cp_hash = sha256_hex(checkpoint_id.as_bytes());
    format!("o{}-{}", &owner_hash[..16], &cp_hash[..24])
}

/// Typed errors emitted by `StreamState` and `StreamManager`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StreamError {
    InvalidArgument(String),
    NotFound(String),
    Conflict(String),
    Forbidden(String),
    UnfedInputPending(UnfedCounts),
    MissingImageBuffer(String),
    Internal(String),
}

impl std::fmt::Display for StreamError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidArgument(msg) => write!(f, "{msg}"),
            Self::NotFound(msg) => write!(f, "{msg}"),
            Self::Conflict(msg) => write!(f, "{msg}"),
            Self::Forbidden(msg) => write!(f, "{msg}"),
            Self::UnfedInputPending(counts) => write!(
                f,
                "cannot fork or checkpoint with unfed input pending (inbox={}, feeding={}, held_tools={}, parked_images={}, prefill_fences={})",
                counts.inbox,
                counts.feeding,
                counts.held_tools,
                counts.parked_images,
                counts.prefill_fences
            ),
            Self::MissingImageBuffer(img) => {
                write!(f, "parked image buffer {img:?} missing during recovery")
            }
            Self::Internal(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for StreamError {}

/// Outcome of enqueueing one stream input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnqueueOutcome {
    /// Added to the priority inbox (`Now` placed ahead of `Boundary`/`Pause`).
    Queued { seq: u64, preempted: bool },
    /// Acknowledged immediately and held until the active DSML tool group closes.
    HeldForToolGroup { seq: u64 },
}

/// Disposition returned by [`decide_stream_commit`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpeculativeCommitAction {
    /// All proposed tokens accepted with zero pending state; safe to park in place.
    CheckpointPark,
    /// Stage 1a safe rollback to the last accepted token boundary.
    Rollback {
        keep_tokens: usize,
        discard_tokens: usize,
    },
    /// Stage 1b pre-commit stop cap preventing truncated tokens from mutating state.
    PreCommitCap { keep_tokens: usize },
}

/// Determine the safe speculative commit transition mirroring `decide_one_shot_clear_core`.
pub fn decide_stream_commit(
    mode: CommitParityMode,
    proposed_tokens: usize,
    accepted_tokens: usize,
    has_pending: bool,
    has_error: bool,
    deferred_prefill: bool,
) -> SpeculativeCommitAction {
    let accepted = accepted_tokens.min(proposed_tokens);
    match mode {
        CommitParityMode::WidthOneParity => {
            let keep = accepted.min(1);
            let discard = proposed_tokens.saturating_sub(keep);
            if discard == 0 && !has_pending && !has_error && !deferred_prefill {
                SpeculativeCommitAction::CheckpointPark
            } else {
                SpeculativeCommitAction::Rollback {
                    keep_tokens: keep,
                    discard_tokens: discard,
                }
            }
        }
        CommitParityMode::PreCommitCap => {
            if accepted < proposed_tokens {
                SpeculativeCommitAction::PreCommitCap {
                    keep_tokens: accepted,
                }
            } else if !has_pending && !has_error && !deferred_prefill {
                SpeculativeCommitAction::CheckpointPark
            } else {
                SpeculativeCommitAction::Rollback {
                    keep_tokens: accepted,
                    discard_tokens: 0,
                }
            }
        }
        CommitParityMode::Rollback => {
            let skipped = proposed_tokens.saturating_sub(accepted) as u32;
            match decide_one_shot_clear_core(
                skipped,
                has_pending,
                has_error,
                false,
                false,
                deferred_prefill,
            ) {
                OneShotTransitionAction::CheckpointPark | OneShotTransitionAction::ToggleInPlace => {
                    SpeculativeCommitAction::CheckpointPark
                }
                OneShotTransitionAction::Rollback => SpeculativeCommitAction::Rollback {
                    keep_tokens: accepted,
                    discard_tokens: proposed_tokens.saturating_sub(accepted),
                },
            }
        }
    }
}

/// Immutable system prompt header encoded once at stream open so mode toggles
/// never invalidate a cached prefix digest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImmutableSystemPrefix {
    pub thinking_mode: bool,
    pub system_prompt: String,
    pub system_tokens: Vec<u32>,
    pub prefix_sha256: String,
}

impl ImmutableSystemPrefix {
    pub fn new(system_prompt: String, system_tokens: Vec<u32>) -> Self {
        let mut payload = Vec::with_capacity(system_prompt.len() + system_tokens.len() * 4 + 16);
        payload.extend_from_slice(b"flare.stream.sys.v1\0");
        payload.push(1); // thinking_mode = true always encoded once at open
        payload.extend_from_slice(&(system_prompt.len() as u64).to_le_bytes());
        payload.extend_from_slice(system_prompt.as_bytes());
        payload.extend_from_slice(&(system_tokens.len() as u64).to_le_bytes());
        for &tok in &system_tokens {
            payload.extend_from_slice(&tok.to_le_bytes());
        }
        let prefix_sha256 = sha256_hex(&payload);
        Self {
            thinking_mode: true,
            system_prompt,
            system_tokens,
            prefix_sha256,
        }
    }
}

/// Append-only turn delta recorded after [`ImmutableSystemPrefix`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TurnDelta {
    pub seq: u64,
    pub role: String,
    pub text: String,
    pub delivery: Delivery,
    pub tool_call_id: Option<String>,
    pub images: Vec<String>,
    pub absorb: bool,
}

/// Queued item awaiting delivery in `StreamState::inbox`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QueuedInput {
    pub seq: u64,
    pub role: String,
    pub text: String,
    pub delivery: Delivery,
    pub tool_call_id: Option<String>,
    pub images: Vec<String>,
    pub allow_channels: Option<Vec<Channel>>,
    pub absorb: bool,
}

/// Delayed image reference parked until its associated pause input drains.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParkedImage {
    pub input_seq: u64,
    pub image_ref: String,
    pub data_present: bool,
}

/// Outcome of accepting one speculative token block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpeculativeAcceptOutcome {
    pub action: SpeculativeCommitAction,
    pub accepted_tokens: usize,
    pub committed_text_delta: String,
    pub fragments: Vec<StreamFragment>,
    pub active_channel: Channel,
    pub boundary_hit: Option<String>,
    pub disallowed_channel_hit: bool,
    pub completed_calls: Vec<CompletedToolCall>,
    pub tool_group_closed: bool,
    pub released_tools: usize,
}

struct StoredSnapshot {
    meta: StreamSnapshot,
    committed_tokens: Vec<u32>,
    committed_text: String,
    turn_deltas: Vec<TurnDelta>,
    active_channel: Channel,
    allow_channels: Option<HashSet<Channel>>,
    utf8_decoder: StreamUtf8Decoder,
    marker_tail: String,
    dsml_parser: StreamDsmlParser,
}

/// Mutable per-stream state protected by a single mutex lock so zero-unfed
/// checks, fork, and checkpoint creation remain atomic.
pub struct StreamState {
    pub id: String,
    pub owner_id: String,
    pub generation: u64,
    pub config: StreamConfig,
    pub phase: StreamPhase,
    pub immutable_system_prefix: ImmutableSystemPrefix,
    pub committed_tokens: Vec<u32>,
    pub committed_text: String,
    pub turn_deltas: Vec<TurnDelta>,
    pub active_channel: Channel,
    pub allow_channels: Option<HashSet<Channel>>,
    pub utf8_decoder: StreamUtf8Decoder,
    pub dsml_parser: StreamDsmlParser,
    pub inbox: VecDeque<QueuedInput>,
    pub feeding: Option<u64>,
    pub held_tools: Vec<QueuedInput>,
    pub parked_images: VecDeque<ParkedImage>,
    pub prefill_fences: Vec<u64>,
    pub barge_in_pending: bool,
    pub pending_tool_results: Vec<QueuedInput>,
    pub checkpoint_id: Option<String>,
    next_input_seq: u64,
    next_telemetry_seq: u64,
    next_lease_id: u64,
    snapshots: HashMap<String, StoredSnapshot>,
    telemetry_tx: broadcast::Sender<TelemetryEvent>,
    /// Tracks decoded tail while checking channel open/close markers.
    marker_tail: String,
}

impl StreamState {
    pub fn new(
        id: String,
        owner_id: String,
        generation: u64,
        config: StreamConfig,
        system_tokens: Vec<u32>,
    ) -> Self {
        let immutable_system_prefix =
            ImmutableSystemPrefix::new(config.system_prompt.clone(), system_tokens);
        let dsml_parser = StreamDsmlParser::new(
            config.dsml_spaced,
            config.tools.clone(),
            OutputStart::Content,
            Vec::new(),
        );
        let (telemetry_tx, _) = broadcast::channel(TELEMETRY_CHANNEL_CAPACITY);
        let checkpoint_id = config.checkpoint_id.clone();
        Self {
            id,
            owner_id,
            generation,
            config,
            phase: StreamPhase::Idle,
            immutable_system_prefix,
            committed_tokens: Vec::new(),
            committed_text: String::new(),
            turn_deltas: Vec::new(),
            active_channel: Channel(0),
            allow_channels: None,
            utf8_decoder: StreamUtf8Decoder::new(),
            dsml_parser,
            inbox: VecDeque::new(),
            feeding: None,
            held_tools: Vec::new(),
            parked_images: VecDeque::new(),
            prefill_fences: Vec::new(),
            barge_in_pending: false,
            pending_tool_results: Vec::new(),
            checkpoint_id,
            next_input_seq: 1,
            next_telemetry_seq: 1,
            next_lease_id: 1,
            snapshots: HashMap::new(),
            telemetry_tx,
            marker_tail: String::new(),
        }
    }

    /// Allocate a monotonically increasing per-stream lease identifier (never reused across overlapping resumes).
    pub fn allocate_lease_id(&mut self) -> u64 {
        let id = self.next_lease_id;
        self.next_lease_id = self.next_lease_id.checked_add(1).expect("lease id overflow");
        id
    }

    /// Snapshot all five unfed-input counters under the caller's single lock.
    pub fn unfed_counts(&self) -> UnfedCounts {
        UnfedCounts {
            inbox: self.inbox.len(),
            feeding: usize::from(self.feeding.is_some()),
            held_tools: self.held_tools.len(),
            parked_images: self.parked_images.len(),
            prefill_fences: self.prefill_fences.len(),
        }
    }

    /// Fail closed if any of the five unfed-input sources is non-empty.
    pub fn ensure_zero_unfed(&self) -> std::result::Result<(), StreamError> {
        let counts = self.unfed_counts();
        if counts.is_zero() {
            Ok(())
        } else {
            Err(StreamError::UnfedInputPending(counts))
        }
    }

    /// Full summary view of this stream (with optional transcript and raw token IDs).
    pub fn summary(&self) -> StreamSummary {
        self.summary_with_transcript(false)
    }

    pub fn summary_with_transcript(&self, include_transcript: bool) -> StreamSummary {
        let mut snapshots: Vec<String> = self.snapshots.keys().cloned().collect();
        snapshots.sort();
        StreamSummary {
            stream_id: self.id.clone(),
            generation: self.generation,
            class: self.config.class,
            phase: self.phase,
            active_channel: self.active_channel,
            prefix_sha256: self.immutable_system_prefix.prefix_sha256.clone(),
            committed_tokens: self.committed_tokens.len(),
            unfed: self.unfed_counts(),
            barge_in_pending: self.barge_in_pending,
            open_tool_group: self.dsml_parser.in_tool_group(),
            snapshots,
            checkpoint_id: self.checkpoint_id.clone(),
            committed_token_ids: include_transcript.then(|| {
                let mut all = self.immutable_system_prefix.system_tokens.clone();
                all.extend_from_slice(&self.committed_tokens);
                all
            }),
            transcript: include_transcript.then(|| self.committed_text.clone()),
        }
    }

    /// Active channel's configured sampling override, if any.
    pub fn active_channel_sampling(&self) -> Option<&ChannelSampling> {
        self.config
            .channels
            .iter()
            .find(|c| c.channel == self.active_channel)
            .and_then(|c| c.sampling.as_ref())
    }

    /// Validate generation BEFORE subscribing to the broadcast channel.
    pub fn subscribe_telemetry_for_generation(
        &self,
        requested_generation: Option<u64>,
    ) -> std::result::Result<(broadcast::Receiver<TelemetryEvent>, u64), StreamError> {
        if self.phase == StreamPhase::Closed {
            return Err(StreamError::NotFound(format!("stream {:?} is closed", self.id)));
        }
        let target_gen = requested_generation.unwrap_or(self.generation);
        if target_gen != self.generation {
            return Err(StreamError::Conflict(format!(
                "requested telemetry generation {target_gen} does not match active generation {}",
                self.generation
            )));
        }
        Ok((self.telemetry_tx.subscribe(), target_gen))
    }

    /// Close all existing telemetry subscribers by replacing the sender.
    pub fn close_telemetry(&mut self) {
        let (tx, _) = broadcast::channel(1);
        self.telemetry_tx = tx;
    }

    /// Subscribe to this stream's producer-filtered telemetry broadcast channel.
    pub fn subscribe_telemetry(&self) -> broadcast::Receiver<TelemetryEvent> {
        self.telemetry_tx.subscribe()
    }

    /// Emit one telemetry event (suppressed completely for `Class::Batch`).
    pub fn emit_telemetry(&mut self, kind: TelemetryEventKind) {
        if self.config.class.is_batch() {
            return;
        }
        let seq = self.next_telemetry_seq;
        self.next_telemetry_seq = self.next_telemetry_seq.wrapping_add(1);
        let event = TelemetryEvent {
            stream_id: self.id.clone(),
            generation: self.generation,
            seq,
            timestamp_ms: now_unix_ms(),
            kind,
        };
        let _ = self.telemetry_tx.send(event);
    }

    fn insert_priority_input(&mut self, item: QueuedInput) -> bool {
        if item.delivery == Delivery::Now {
            let insert_at = self
                .inbox
                .iter()
                .position(|existing| existing.delivery != Delivery::Now)
                .unwrap_or(self.inbox.len());
            let preempted = insert_at < self.inbox.len();
            self.inbox.insert(insert_at, item);
            if self.feeding.is_some() {
                self.barge_in_pending = true;
            }
            preempted
        } else {
            self.inbox.push_back(item);
            false
        }
    }

    /// Enqueue one caller input honoring priority delivery, barge-in latching,
    /// non-blocking parallel tool-result hold, inbox bounds, and FIFO parked images.
    pub fn enqueue_input(
        &mut self,
        req: StreamInputRequest,
    ) -> std::result::Result<EnqueueOutcome, StreamError> {
        if self.phase == StreamPhase::Closed {
            return Err(StreamError::Conflict(format!("stream {:?} is closed", self.id)));
        }
        if !matches!(req.role.as_str(), "user" | "tool" | "system_delta") {
            return Err(StreamError::InvalidArgument(format!(
                "unsupported input role {:?}",
                req.role
            )));
        }
        if self.inbox.len() + self.held_tools.len() >= MAX_INBOX_PER_STREAM {
            return Err(StreamError::Conflict(format!(
                "stream {:?} inbox limit ({MAX_INBOX_PER_STREAM}) reached",
                self.id
            )));
        }
        let seq = self.next_input_seq;
        self.next_input_seq = self.next_input_seq.wrapping_add(1);
        let item = QueuedInput {
            seq,
            role: req.role,
            text: req.text,
            delivery: req.delivery,
            tool_call_id: req.tool_call_id,
            images: req.images,
            allow_channels: req.allow_channels,
            absorb: req.absorb,
        };

        // Non-blocking tool delivery: acknowledge immediately and hold while a
        // parallel DSML tool group remains open so tool 1 completing early never deadlocks.
        if item.role == "tool" && self.dsml_parser.in_tool_group() {
            self.held_tools.push(item);
            return Ok(EnqueueOutcome::HeldForToolGroup { seq });
        }

        if item.delivery == Delivery::Pause && !item.images.is_empty() {
            for image_ref in &item.images {
                self.parked_images.push_back(ParkedImage {
                    input_seq: seq,
                    image_ref: image_ref.clone(),
                    data_present: true,
                });
            }
        }

        let preempted = self.insert_priority_input(item);
        Ok(EnqueueOutcome::Queued { seq, preempted })
    }

    /// Verify every parked image buffer is present during recovery; fails closed otherwise.
    pub fn recover_parked_images(&mut self) -> std::result::Result<Vec<ParkedImage>, StreamError> {
        for img in &self.parked_images {
            if !img.data_present {
                return Err(StreamError::MissingImageBuffer(img.image_ref.clone()));
            }
        }
        let mut ordered = Vec::with_capacity(self.parked_images.len());
        while let Some(img) = self.parked_images.pop_front() {
            ordered.push(img);
        }
        Ok(ordered)
    }

    /// Non-mutating snapshot of inbox inputs eligible for delivery at the current phase.
    pub fn peek_eligible_inputs(&self, allow_pause: bool) -> Vec<QueuedInput> {
        self.inbox
            .iter()
            .filter(|item| match item.delivery {
                Delivery::Now | Delivery::Boundary => true,
                Delivery::Pause => allow_pause,
            })
            .cloned()
            .collect()
    }

    /// Transactionally commit previously staged delivered inputs and their rendered tokens
    /// into canonical stream history strictly AFTER worker execution succeeded.
    pub fn commit_delivered_inputs(
        &mut self,
        seqs: &[u64],
        rendered_input_tokens: &[u32],
    ) -> std::result::Result<(), StreamError> {
        if seqs.is_empty() {
            return Ok(());
        }
        let mut seq_set: HashSet<u64> = HashSet::with_capacity(seqs.len());
        for seq in seqs {
            if !seq_set.insert(*seq) {
                return Err(StreamError::Conflict(format!(
                    "duplicate staged input sequence {seq}"
                )));
            }
        }
        let found_count = self
            .inbox
            .iter()
            .filter(|item| seq_set.contains(&item.seq))
            .count();
        if found_count != seq_set.len() {
            return Err(StreamError::Conflict(
                "staged input sequence missing or already committed".into(),
            ));
        }
        let mut remaining = VecDeque::with_capacity(self.inbox.len());
        let mut delivered = Vec::new();
        while let Some(item) = self.inbox.pop_front() {
            if seq_set.contains(&item.seq) {
                delivered.push(item);
            } else {
                remaining.push_back(item);
            }
        }
        self.inbox = remaining;
        for item in delivered {
            if let Some(allowed) = item.allow_channels {
                self.allow_channels = Some(allowed.into_iter().collect());
            }
            let seq = item.seq;
            let delivery = item.delivery;
            if delivery == Delivery::Pause && !item.images.is_empty() {
                self.parked_images.retain(|img| img.input_seq != seq);
            }
            let formatted_turn = match (item.role.as_str(), item.tool_call_id.as_deref()) {
                ("tool", Some(call_id)) => format!("\n[{}:{call_id}]\n{}\n", item.role, item.text),
                _ => format!("\n[{}]\n{}\n", item.role, item.text),
            };
            // Append to authoritative transcript strictly WITHOUT touching `marker_tail`
            // or `dsml_parser` so untrusted inputs cannot forge channel markers or tool calls.
            self.committed_text.push_str(&formatted_turn);
            self.turn_deltas.push(TurnDelta {
                seq,
                role: item.role,
                text: item.text,
                delivery,
                tool_call_id: item.tool_call_id,
                images: item.images,
                absorb: item.absorb,
            });
            self.emit_telemetry(TelemetryEventKind::InputDelivered {
                input_seq: seq,
                delivery,
            });
        }
        self.committed_tokens.extend_from_slice(rendered_input_tokens);
        self.barge_in_pending = false;
        Ok(())
    }

    /// Drain all queued inputs ready to feed in strict priority order while leaving
    /// `immutable_system_prefix` completely untouched.
    pub fn drain_inbox_to_deltas(&mut self) -> Vec<TurnDelta> {
        let mut delivered = Vec::new();
        while let Some(item) = self.inbox.pop_front() {
            if let Some(allowed) = item.allow_channels {
                self.allow_channels = Some(allowed.into_iter().collect());
            }
            let seq = item.seq;
            let delivery = item.delivery;
            // Remove matching parked images in FIFO order once their input is fed.
            if delivery == Delivery::Pause && !item.images.is_empty() {
                self.parked_images.retain(|img| img.input_seq != seq);
            }
            let delta = TurnDelta {
                seq,
                role: item.role,
                text: item.text,
                delivery,
                tool_call_id: item.tool_call_id,
                images: item.images,
                absorb: item.absorb,
            };
            self.turn_deltas.push(delta.clone());
            delivered.push(delta);
            self.emit_telemetry(TelemetryEventKind::InputDelivered {
                input_seq: seq,
                delivery,
            });
        }
        self.barge_in_pending = false;
        delivered
    }

    /// Accept one proposed speculative token block:
    /// 1. Materialize text via the persistent incremental UTF-8 decoder FIRST.
    /// 2. Scan incrementally within and across token pieces for channel markers,
    ///    `allow_channels` masks, boundary delimiters, and mid-burst barge-in.
    /// 3. Apply [`decide_stream_commit`] (Stage 1a `Rollback` / `WidthOneParity` / Stage 1b).
    /// 4. Parse accepted text via DSML FIRST (before mutating committed history/telemetry),
    ///    releasing `held_tools` through the priority queue on `GroupClose`.
    /// 5. Emit `ChannelChanged` and `TokenCommitted` interleaved in exact committed order.
    pub fn accept_speculative_block(
        &mut self,
        proposed: &[(u32, Vec<u8>)],
        has_pending: bool,
        has_error: bool,
        deferred_prefill: bool,
    ) -> std::result::Result<SpeculativeAcceptOutcome, StreamError> {
        self.accept_speculative_block_with_inputs(
            &[],
            &[],
            proposed,
            has_pending,
            has_error,
            deferred_prefill,
        )
    }

    /// Transactionally accept a speculative block together with staged inputs.
    ///
    /// Runs all trial decoding, marker/channel guards, `decide_stream_commit`, and
    /// DSML parsing before mutating any state, then commits staged inputs (`U`) BEFORE
    /// accepted model output (`A`) so `committed_tokens` and `committed_text` stay in
    /// exact chronological `S + U + A` order.
    pub fn accept_speculative_block_with_inputs(
        &mut self,
        staged_seqs: &[u64],
        staged_input_tokens: &[u32],
        proposed: &[(u32, Vec<u8>)],
        has_pending: bool,
        has_error: bool,
        deferred_prefill: bool,
    ) -> std::result::Result<SpeculativeAcceptOutcome, StreamError> {
        let proposed_len = proposed.len();
        let mut accepted = 0usize;
        let mut committed_text_delta = String::new();
        // Track `(token_id, text_piece, channel_after, transitions_on_this_token)`.
        let mut accepted_entries: Vec<(u32, String, Channel, Vec<(Channel, Channel)>)> =
            Vec::new();
        let mut boundary_hit: Option<String> = None;
        let mut disallowed_channel_hit = false;

        let mut trial_decoder = self.utf8_decoder.clone();
        let mut trial_channel = self.active_channel;
        let mut trial_tail = self.marker_tail.clone();
        let mut trial_tail_after_boundary = self.marker_tail.clone();

        for (idx, (token_id, raw_bytes)) in proposed.iter().enumerate() {
            if self.config.commit_mode == CommitParityMode::WidthOneParity && idx >= 1 {
                break;
            }
            if self.barge_in_pending && accepted > 0 {
                break;
            }
            let text_piece = trial_decoder.push_bytes(raw_bytes);
            let mut token_transitions: Vec<(Channel, Channel)> = Vec::new();
            let mut blocked_in_piece = false;

            if !text_piece.is_empty() {
                // Evaluate markers char-by-char so a single token piece like `<ch1>secret`
                // cannot bypass a disallowed channel mask.
                for ch in text_piece.chars() {
                    trial_tail.push(ch);
                    let mut next_channel = trial_channel;
                    for cfg in &self.config.channels {
                        if !cfg.open_marker.is_empty() && trial_tail.ends_with(&cfg.open_marker) {
                            next_channel = cfg.channel;
                            break;
                        }
                        if !cfg.close_marker.is_empty()
                            && trial_channel == cfg.channel
                            && trial_tail.ends_with(&cfg.close_marker)
                        {
                            next_channel = Channel(0);
                            break;
                        }
                    }
                    if next_channel != trial_channel {
                        if self
                            .allow_channels
                            .as_ref()
                            .is_some_and(|allowed| !allowed.contains(&next_channel))
                        {
                            blocked_in_piece = true;
                            break;
                        }
                        token_transitions.push((trial_channel, next_channel));
                        trial_channel = next_channel;
                    }
                }
                if trial_tail.len() > 256 {
                    let mut trim = trial_tail.len() - 256;
                    while !trial_tail.is_char_boundary(trim) {
                        trim += 1;
                    }
                    trial_tail.drain(..trim);
                }
                trial_tail_after_boundary.push_str(&text_piece);
            }

            if blocked_in_piece
                || self
                    .allow_channels
                    .as_ref()
                    .is_some_and(|allowed| !allowed.contains(&trial_channel))
            {
                disallowed_channel_hit = true;
                break;
            }

            accepted += 1;
            committed_text_delta.push_str(&text_piece);
            accepted_entries.push((*token_id, text_piece.clone(), trial_channel, token_transitions));

            if !text_piece.is_empty() {
                // Check multi-char boundary delimiters across token boundaries via trial_tail_after_boundary.
                for delim in &self.config.boundary_delimiters {
                    if !delim.is_empty() && trial_tail_after_boundary.ends_with(delim)
                        || (!delim.is_empty() && text_piece.contains(delim))
                    {
                        boundary_hit = Some(delim.clone());
                        break;
                    }
                }
                if trial_tail_after_boundary.len() > 256 {
                    let mut trim = trial_tail_after_boundary.len() - 256;
                    while !trial_tail_after_boundary.is_char_boundary(trim) {
                        trim += 1;
                    }
                    trial_tail_after_boundary.drain(..trim);
                }
                if boundary_hit.is_some() {
                    break;
                }
            }
        }

        let action = decide_stream_commit(
            self.config.commit_mode,
            proposed_len,
            accepted,
            has_pending,
            has_error,
            deferred_prefill,
        );

        let keep = match action {
            SpeculativeCommitAction::CheckpointPark => proposed_len,
            SpeculativeCommitAction::Rollback { keep_tokens, .. }
            | SpeculativeCommitAction::PreCommitCap { keep_tokens } => keep_tokens,
        };
        if keep < accepted {
            accepted_entries.truncate(keep);
            accepted = keep;
            committed_text_delta = accepted_entries
                .iter()
                .map(|(_, s, _, _)| s.as_str())
                .collect();
        }

        // Run DSML parsing on a cloned parser FIRST so parser failure leaves state untouched.
        let mut trial_dsml = self.dsml_parser.clone();
        let dsml_events = if !committed_text_delta.is_empty() {
            trial_dsml
                .push_text(&committed_text_delta)
                .map_err(|err| StreamError::Internal(err.to_string()))?
        } else {
            Vec::new()
        };

        // Commit staged inputs FIRST (failing closed before mutating model state),
        // then accepted model tokens/text in exact chronological order.
        self.commit_delivered_inputs(staged_seqs, staged_input_tokens)?;
        let mut final_text = String::new();
        for (token_id, raw_bytes) in &proposed[..accepted] {
            self.committed_tokens.push(*token_id);
            final_text.push_str(&self.utf8_decoder.push_bytes(raw_bytes));
        }
        if final_text.len() >= committed_text_delta.len() {
            committed_text_delta = final_text;
        }
        self.committed_text.push_str(&committed_text_delta);
        self.marker_tail.push_str(&committed_text_delta);
        if self.marker_tail.len() > 256 {
            let mut trim = self.marker_tail.len() - 256;
            while !self.marker_tail.is_char_boundary(trim) {
                trim += 1;
            }
            self.marker_tail.drain(..trim);
        }

        let mut fragments: Vec<StreamFragment> = Vec::new();
        for (token_id, text, channel, transitions) in accepted_entries {
            for (from, to) in transitions {
                if self.active_channel != to {
                    self.active_channel = to;
                    self.emit_telemetry(TelemetryEventKind::ChannelChanged { from, to });
                }
            }
            if !text.is_empty() {
                if let Some(last) = fragments.last_mut()
                    && last.channel == channel
                {
                    last.text.push_str(&text);
                } else {
                    fragments.push(StreamFragment {
                        channel,
                        text: text.clone(),
                    });
                }
            }
            self.emit_telemetry(TelemetryEventKind::TokenCommitted {
                token_id,
                text,
                channel,
            });
        }

        if let SpeculativeCommitAction::Rollback {
            keep_tokens,
            discard_tokens,
        } = action
            && discard_tokens > 0
        {
            self.emit_telemetry(TelemetryEventKind::SpeculativeRollback {
                keep_tokens,
                discard_tokens,
            });
        }

        if let Some(delim) = &boundary_hit {
            self.emit_telemetry(TelemetryEventKind::BoundaryReached {
                delimiter: delim.clone(),
            });
        }

        // Install validated DSML parser state and release held tool results through priority queue.
        self.dsml_parser = trial_dsml;
        let mut completed_calls = Vec::new();
        let mut tool_group_closed = false;
        let mut released_tools = 0usize;
        for ev in dsml_events {
            match ev {
                DsmlStreamEvent::GroupOpen => {
                    self.emit_telemetry(TelemetryEventKind::ToolGroupOpen);
                }
                DsmlStreamEvent::CallOpen { index, name } => {
                    self.emit_telemetry(TelemetryEventKind::ToolCallOpen { index, name });
                }
                DsmlStreamEvent::CallClose {
                    index,
                    name,
                    arguments,
                } => {
                    let call_id = format!("call_{index}");
                    self.emit_telemetry(TelemetryEventKind::ToolCallClose {
                        index,
                        name: name.clone(),
                        arguments: arguments.clone(),
                    });
                    completed_calls.push(CompletedToolCall {
                        index,
                        id: call_id,
                        name,
                        arguments,
                    });
                }
                DsmlStreamEvent::GroupClose { call_count } => {
                    tool_group_closed = true;
                    self.emit_telemetry(TelemetryEventKind::ToolGroupClose { call_count });
                    let held = std::mem::take(&mut self.held_tools);
                    released_tools = held.len();
                    for tool_item in held {
                        self.insert_priority_input(tool_item);
                    }
                }
                DsmlStreamEvent::Reasoning(_)
                | DsmlStreamEvent::Content(_)
                | DsmlStreamEvent::CallArguments { .. } => {}
            }
        }

        Ok(SpeculativeAcceptOutcome {
            action,
            accepted_tokens: accepted,
            committed_text_delta,
            fragments,
            active_channel: self.active_channel,
            boundary_hit,
            disallowed_channel_hit,
            completed_calls,
            tool_group_closed,
            released_tools,
        })
    }

    /// Save an in-memory snapshot of complete committed state (including decoder, marker, and DSML state).
    pub fn save_snapshot(&mut self, snapshot_id: String) -> std::result::Result<StreamSnapshot, StreamError> {
        validate_opaque_id(&snapshot_id, "snapshot").map_err(StreamError::InvalidArgument)?;
        if self.feeding.is_some() {
            return Err(StreamError::Conflict("cannot snapshot while stream is actively generating".into()));
        }
        if !self.snapshots.contains_key(&snapshot_id) && self.snapshots.len() >= MAX_SNAPSHOTS_PER_STREAM {
            return Err(StreamError::Conflict(format!(
                "stream {:?} snapshot limit ({MAX_SNAPSHOTS_PER_STREAM}) reached",
                self.id
            )));
        }
        let meta = StreamSnapshot {
            snapshot_id: snapshot_id.clone(),
            stream_id: self.id.clone(),
            generation: self.generation,
            committed_tokens: self.committed_tokens.len(),
            prefix_sha256: self.immutable_system_prefix.prefix_sha256.clone(),
            active_channel: self.active_channel,
            created_unix_ms: now_unix_ms(),
        };
        self.snapshots.insert(
            snapshot_id,
            StoredSnapshot {
                meta: meta.clone(),
                committed_tokens: self.committed_tokens.clone(),
                committed_text: self.committed_text.clone(),
                turn_deltas: self.turn_deltas.clone(),
                active_channel: self.active_channel,
                allow_channels: self.allow_channels.clone(),
                utf8_decoder: self.utf8_decoder.clone(),
                marker_tail: self.marker_tail.clone(),
                dsml_parser: self.dsml_parser.clone(),
            },
        );
        Ok(meta)
    }

    /// Restore complete committed state (decoder, marker, and DSML parser) from a snapshot.
    pub fn restore_snapshot(&mut self, snapshot_id: &str) -> std::result::Result<StreamSnapshot, StreamError> {
        if self.feeding.is_some() {
            return Err(StreamError::Conflict("cannot restore snapshot while stream is actively generating".into()));
        }
        let Some(snap) = self.snapshots.get(snapshot_id) else {
            return Err(StreamError::NotFound(format!(
                "snapshot {snapshot_id:?} not found"
            )));
        };
        self.committed_tokens = snap.committed_tokens.clone();
        self.committed_text = snap.committed_text.clone();
        self.turn_deltas = snap.turn_deltas.clone();
        self.active_channel = snap.active_channel;
        self.allow_channels = snap.allow_channels.clone();
        self.utf8_decoder = snap.utf8_decoder.clone();
        self.marker_tail = snap.marker_tail.clone();
        self.dsml_parser = snap.dsml_parser.clone();
        self.barge_in_pending = false;
        Ok(snap.meta.clone())
    }

    /// Compute the canonical SHA-256 digest of `immutable_system_prefix + committed_tokens`.
    pub fn state_digest(&self) -> [u8; 16] {
        let mut buf = Vec::with_capacity(self.immutable_system_prefix.prefix_sha256.len() + self.committed_tokens.len() * 4);
        buf.extend_from_slice(self.immutable_system_prefix.prefix_sha256.as_bytes());
        for &tok in &self.committed_tokens {
            buf.extend_from_slice(&tok.to_le_bytes());
        }
        let d = digest(&SHA256, &buf);
        let mut out = [0u8; 16];
        out.copy_from_slice(&d.as_ref()[..16]);
        out
    }
}

struct StoredCheckpoint {
    owner_id: String,
    pin_id: String,
    committed_tokens: Vec<u32>,
    committed_text: String,
    record: CheckpointRecord,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct CheckpointKey {
    owner_id: String,
    checkpoint_id: String,
}

/// Thread-safe registry of generic streams and owner-namespaced durable L3 checkpoints.
pub struct StreamManager {
    streams: RwLock<HashMap<String, Arc<Mutex<StreamState>>>>,
    checkpoints: RwLock<HashMap<CheckpointKey, StoredCheckpoint>>,
    pending_pin_outcomes:
        Mutex<HashMap<String, std::result::Result<flare_selene::NamedCheckpointPin, String>>>,
    next_id: AtomicU64,
    next_generation: AtomicU64,
    checkpoint_dir: Option<PathBuf>,
}

impl Default for StreamManager {
    fn default() -> Self {
        Self::new(None)
    }
}

impl StreamManager {
    /// Construct a `StreamManager` backed by Selene's `--prefix-cache-disk` directory when enabled.
    pub fn new(checkpoint_dir: Option<PathBuf>) -> Self {
        let mut checkpoints = HashMap::new();
        if let Some(dir) = checkpoint_dir.as_deref()
            && let Ok(pins) = flare_selene::named_pins::scan_pin_manifests(dir)
        {
            for pin in pins {
                let meta: Option<serde_json::Value> = pin
                    .metadata_json
                    .as_deref()
                    .and_then(|s| serde_json::from_str(s).ok());
                let Some(owner_id) = meta
                    .as_ref()
                    .and_then(|m| m.get("owner_id"))
                    .and_then(serde_json::Value::as_str)
                    .map(ToOwned::to_owned)
                else {
                    continue;
                };
                let checkpoint_id = meta
                    .as_ref()
                    .and_then(|m| m.get("checkpoint_id"))
                    .and_then(serde_json::Value::as_str)
                    .map(ToOwned::to_owned)
                    .unwrap_or_else(|| pin.id.clone());
                let prefix_sha256 = meta
                    .as_ref()
                    .and_then(|m| m.get("prefix_sha256"))
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or_default()
                    .to_owned();
                let model_id = meta
                    .as_ref()
                    .and_then(|m| m.get("model_id"))
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or_default()
                    .to_owned();
                let template_sha256 = meta
                    .as_ref()
                    .and_then(|m| m.get("template_sha256"))
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or_default()
                    .to_owned();
                let system_prompt_len = meta
                    .as_ref()
                    .and_then(|m| m.get("system_prompt_len"))
                    .and_then(serde_json::Value::as_u64)
                    .unwrap_or(0) as usize;
                let committed_tokens: Vec<u32> = meta
                    .as_ref()
                    .and_then(|m| m.get("committed_tokens"))
                    .and_then(serde_json::Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|v| v.as_u64().and_then(|n| u32::try_from(n).ok()))
                            .collect()
                    })
                    .unwrap_or_default();
                let committed_text = meta
                    .as_ref()
                    .and_then(|m| m.get("committed_text"))
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or_default()
                    .to_owned();
                let caller_meta = meta.as_ref().and_then(|m| m.get("metadata")).cloned();
                let key = CheckpointKey {
                    owner_id: owner_id.clone(),
                    checkpoint_id: checkpoint_id.clone(),
                };
                checkpoints.insert(
                    key,
                    StoredCheckpoint {
                        owner_id,
                        pin_id: pin.id,
                        committed_tokens,
                        committed_text,
                        record: CheckpointRecord {
                            checkpoint_id,
                            prefix_sha256,
                            consumed_tokens: pin.key.consumed_tokens,
                            digest_hex: hex_lower(&pin.key.digest),
                            model_id,
                            template_sha256,
                            system_prompt_len,
                            created_unix_ms: pin.created_unix_ms,
                            persisted_on_disk: true,
                            metadata: caller_meta,
                        },
                    },
                );
            }
        }
        Self {
            streams: RwLock::new(HashMap::new()),
            checkpoints: RwLock::new(checkpoints),
            pending_pin_outcomes: Mutex::new(HashMap::new()),
            next_id: AtomicU64::new(1),
            next_generation: AtomicU64::new(1),
            checkpoint_dir,
        }
    }

    /// Take a previously buffered named-pin outcome for `pin_id` without draining other callers' results.
    pub fn take_buffered_pin_outcome(
        &self,
        pin_id: &str,
    ) -> Option<std::result::Result<flare_selene::NamedCheckpointPin, String>> {
        self.pending_pin_outcomes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(pin_id)
    }

    /// Buffer every drained Selene named-pin outcome, then remove and return only `target_pin_id`.
    pub fn ingest_and_take_pin_outcome(
        &self,
        target_pin_id: &str,
        drained: Vec<flare_selene::NamedPinOutcome>,
    ) -> Option<std::result::Result<flare_selene::NamedCheckpointPin, String>> {
        let mut pending = self
            .pending_pin_outcomes
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for outcome in drained {
            pending.insert(outcome.id, outcome.result.map_err(|err| err.to_string()));
        }
        pending.remove(target_pin_id)
    }

    pub fn checkpoint_dir(&self) -> Option<&Path> {
        self.checkpoint_dir.as_deref()
    }

    /// Returns `true` when any non-`Batch` stream is actively running or has queued input.
    pub fn has_priority_work(&self) -> bool {
        let streams = self.streams.read().unwrap_or_else(|e| e.into_inner());
        streams.values().any(|arc| {
            let st = arc.lock().unwrap_or_else(|e| e.into_inner());
            !st.config.class.is_batch()
                && (st.phase == StreamPhase::Running || !st.unfed_counts().is_zero())
        })
    }

    pub fn create_stream(
        &self,
        owner_id: String,
        requested_id: Option<String>,
        config: StreamConfig,
        system_tokens: Vec<u32>,
    ) -> std::result::Result<StreamSummary, StreamError> {
        self.create_stream_with_expected(owner_id, requested_id, config, system_tokens, None, None)
    }

    pub fn create_stream_with_expected(
        &self,
        owner_id: String,
        requested_id: Option<String>,
        config: StreamConfig,
        system_tokens: Vec<u32>,
        expected_model_id: Option<&str>,
        expected_template_sha256: Option<&str>,
    ) -> std::result::Result<StreamSummary, StreamError> {
        let restored = if let Some(cp_id) = config.checkpoint_id.as_deref() {
            validate_opaque_id(cp_id, "checkpoint").map_err(StreamError::InvalidArgument)?;
            let key = CheckpointKey {
                owner_id: owner_id.clone(),
                checkpoint_id: cp_id.to_owned(),
            };
            let checkpoints = self.checkpoints.read().unwrap_or_else(|e| e.into_inner());
            let entry = checkpoints.get(&key).ok_or_else(|| {
                StreamError::NotFound(format!("checkpoint {cp_id:?} not found"))
            })?;
            if let Some(model) = expected_model_id
                && !entry.record.model_id.is_empty()
                && entry.record.model_id != model
            {
                return Err(StreamError::Conflict(format!(
                    "checkpoint {cp_id:?} targets model {:?}, not {model:?}",
                    entry.record.model_id
                )));
            }
            if let Some(tpl) = expected_template_sha256
                && !entry.record.template_sha256.is_empty()
                && entry.record.template_sha256 != tpl
            {
                return Err(StreamError::Conflict(format!(
                    "checkpoint {cp_id:?} template fingerprint mismatch"
                )));
            }
            Some((
                entry.committed_tokens.clone(),
                entry.committed_text.clone(),
            ))
        } else {
            None
        };
        let id = match requested_id {
            Some(id) => {
                validate_stream_id(&id).map_err(StreamError::InvalidArgument)?;
                id
            }
            None => format!("strm-{}", self.next_id.fetch_add(1, Ordering::Relaxed)),
        };
        let mut streams = self.streams.write().unwrap_or_else(|e| e.into_inner());
        if streams.contains_key(&id) {
            return Err(StreamError::Conflict(format!("stream {id:?} already exists")));
        }
        if streams.len() >= MAX_TOTAL_STREAMS {
            return Err(StreamError::Conflict(format!(
                "global stream limit ({MAX_TOTAL_STREAMS}) reached"
            )));
        }
        let owner_count = streams
            .values()
            .filter(|arc| arc.lock().unwrap_or_else(|e| e.into_inner()).owner_id == owner_id)
            .count();
        if owner_count >= MAX_STREAMS_PER_OWNER {
            return Err(StreamError::Conflict(format!(
                "per-owner stream limit ({MAX_STREAMS_PER_OWNER}) reached"
            )));
        }
        let generation = self.next_generation.fetch_add(1, Ordering::Relaxed);
        let mut state = StreamState::new(id.clone(), owner_id, generation, config, system_tokens);
        if let Some((tokens, text)) = restored {
            state.committed_tokens = tokens;
            state.committed_text = text;
        }
        let summary = state.summary();
        streams.insert(id, Arc::new(Mutex::new(state)));
        Ok(summary)
    }

    pub fn get_stream_handle(
        &self,
        id: &str,
        owner_id: &str,
    ) -> std::result::Result<Arc<Mutex<StreamState>>, StreamError> {
        validate_stream_id(id).map_err(StreamError::InvalidArgument)?;
        let arc = self
            .streams
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(id)
            .cloned()
            .ok_or_else(|| StreamError::NotFound(format!("stream {id:?} not found")))?;
        let st = arc.lock().unwrap_or_else(|e| e.into_inner());
        if st.owner_id != owner_id {
            return Err(StreamError::Forbidden(format!(
                "stream {id:?} is owned by another caller"
            )));
        }
        drop(st);
        Ok(arc)
    }

    pub fn list_streams(&self, owner_id: &str) -> Vec<StreamSummary> {
        let handles: Vec<_> = self
            .streams
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .cloned()
            .collect();
        let mut out = Vec::new();
        for arc in handles {
            let st = arc.lock().unwrap_or_else(|e| e.into_inner());
            if st.owner_id == owner_id {
                out.push(st.summary());
            }
        }
        out.sort_by(|a, b| a.stream_id.cmp(&b.stream_id));
        out
    }

    /// Atomically authorize ownership, mark closed, retire telemetry, and remove the stream
    /// under one write lock so concurrent delete/recreate cannot drop another owner's stream.
    pub fn delete_stream(&self, id: &str, owner_id: &str) -> std::result::Result<(), StreamError> {
        validate_stream_id(id).map_err(StreamError::InvalidArgument)?;
        let mut streams = self.streams.write().unwrap_or_else(|e| e.into_inner());
        let Some(arc) = streams.get(id).cloned() else {
            return Err(StreamError::NotFound(format!("stream {id:?} not found")));
        };
        let mut st = arc.lock().unwrap_or_else(|e| e.into_inner());
        if st.owner_id != owner_id {
            return Err(StreamError::Forbidden(format!(
                "stream {id:?} is owned by another caller"
            )));
        }
        st.phase = StreamPhase::Closed;
        st.close_telemetry();
        drop(st);
        streams.remove(id);
        Ok(())
    }

    /// Atomically fork a stream strictly when all five unfed-input counters are zero
    /// under one lock. Preserves `immutable_system_prefix`, decoder, marker, and DSML state.
    pub fn fork_stream(
        &self,
        parent_id: &str,
        owner_id: &str,
        req: ForkRequest,
    ) -> std::result::Result<StreamSummary, StreamError> {
        let parent_arc = self.get_stream_handle(parent_id, owner_id)?;
        let child_id = match req.stream_id {
            Some(id) => {
                validate_stream_id(&id).map_err(StreamError::InvalidArgument)?;
                id
            }
            None => format!("strm-{}", self.next_id.fetch_add(1, Ordering::Relaxed)),
        };

        let mut streams = self.streams.write().unwrap_or_else(|e| e.into_inner());
        if streams.contains_key(&child_id) {
            return Err(StreamError::Conflict(format!(
                "stream {child_id:?} already exists"
            )));
        }
        if streams.len() >= MAX_TOTAL_STREAMS {
            return Err(StreamError::Conflict(format!(
                "global stream limit ({MAX_TOTAL_STREAMS}) reached"
            )));
        }
        let owner_count = streams
            .values()
            .filter(|arc| arc.lock().unwrap_or_else(|e| e.into_inner()).owner_id == owner_id)
            .count();
        if owner_count >= MAX_STREAMS_PER_OWNER {
            return Err(StreamError::Conflict(format!(
                "per-owner stream limit ({MAX_STREAMS_PER_OWNER}) reached"
            )));
        }

        let mut parent = parent_arc.lock().unwrap_or_else(|e| e.into_inner());
        parent.ensure_zero_unfed()?;

        let mut child_cfg = parent.config.clone();
        if let Some(class) = req.class {
            child_cfg.class = class;
        }
        if req.cache_salt.is_some() {
            child_cfg.cache_salt = req.cache_salt;
        }
        let child_gen = self.next_generation.fetch_add(1, Ordering::Relaxed);
        let mut child = StreamState::new(
            child_id.clone(),
            owner_id.to_owned(),
            child_gen,
            child_cfg,
            parent.immutable_system_prefix.system_tokens.clone(),
        );
        child.immutable_system_prefix = parent.immutable_system_prefix.clone();
        child.committed_tokens = parent.committed_tokens.clone();
        child.committed_text = parent.committed_text.clone();
        child.turn_deltas = parent.turn_deltas.clone();
        child.active_channel = parent.active_channel;
        child.allow_channels = parent.allow_channels.clone();
        child.utf8_decoder = parent.utf8_decoder.clone();
        child.marker_tail = parent.marker_tail.clone();
        child.dsml_parser = parent.dsml_parser.clone();
        child.checkpoint_id = parent.checkpoint_id.clone();

        parent.emit_telemetry(TelemetryEventKind::Forked {
            child_stream_id: child_id.clone(),
        });
        let summary = child.summary();
        streams.insert(child_id, Arc::new(Mutex::new(child)));
        Ok(summary)
    }

    /// Build the owner-namespaced Selene manifest envelope JSON and validate size BEFORE mutating state.
    pub fn build_checkpoint_envelope(
        &self,
        stream_id: &str,
        owner_id: &str,
        req: &CheckpointSaveRequest,
        model_id: &str,
        template_sha256: &str,
    ) -> std::result::Result<
        (
            String,
            CheckpointRecord,
            Vec<u32>,
            String,
            u64,
            String,
            flare_selene::PrefixKey,
        ),
        StreamError,
    > {
        validate_opaque_id(&req.checkpoint_id, "checkpoint")
            .map_err(StreamError::InvalidArgument)?;
        {
            let ckpts = self.checkpoints.read().unwrap_or_else(|e| e.into_inner());
            let ck_key = CheckpointKey {
                owner_id: owner_id.to_owned(),
                checkpoint_id: req.checkpoint_id.clone(),
            };
            if !ckpts.contains_key(&ck_key)
                && ckpts.keys().filter(|k| k.owner_id == owner_id).count() >= MAX_CHECKPOINTS_PER_OWNER
            {
                return Err(StreamError::Conflict(format!(
                    "per-owner checkpoint limit ({MAX_CHECKPOINTS_PER_OWNER}) reached"
                )));
            }
        }
        let handle = self.get_stream_handle(stream_id, owner_id)?;
        let (
            prefix_sha256,
            consumed_tokens,
            digest,
            system_prompt_len,
            committed_tokens,
            committed_text,
            stream_generation,
            created_unix_ms,
        ) = {
            let st = handle.lock().unwrap_or_else(|e| e.into_inner());
            st.ensure_zero_unfed()?;
            let consumed = (st.immutable_system_prefix.system_tokens.len()
                + st.committed_tokens.len()) as u64;
            let record_digest = st.state_digest();
            (
                st.immutable_system_prefix.prefix_sha256.clone(),
                consumed,
                record_digest,
                st.immutable_system_prefix.system_prompt.len(),
                st.committed_tokens.clone(),
                st.committed_text.clone(),
                st.generation,
                now_unix_ms(),
            )
        };
        let envelope = serde_json::json!({
            "owner_id": owner_id,
            "checkpoint_id": req.checkpoint_id,
            "prefix_sha256": prefix_sha256,
            "model_id": model_id,
            "template_sha256": template_sha256,
            "system_prompt_len": system_prompt_len,
            "committed_tokens": committed_tokens,
            "committed_text": committed_text,
            "metadata": req.metadata,
        })
        .to_string();
        flare_selene::named_pins::validate_metadata_json(Some(&envelope))
            .map_err(|err| StreamError::InvalidArgument(err.to_string()))?;
        let record = CheckpointRecord {
            checkpoint_id: req.checkpoint_id.clone(),
            prefix_sha256,
            consumed_tokens,
            digest_hex: hex_lower(&digest),
            model_id: model_id.to_owned(),
            template_sha256: template_sha256.to_owned(),
            system_prompt_len,
            created_unix_ms,
            persisted_on_disk: true,
            metadata: req.metadata.clone(),
        };
        let pin_id = namespaced_pin_id(owner_id, &req.checkpoint_id);
        let key = flare_selene::PrefixKey {
            consumed_tokens,
            digest,
        };
        Ok((
            pin_id,
            record,
            committed_tokens,
            committed_text,
            stream_generation,
            envelope,
            key,
        ))
    }

    /// Commit checkpoint metadata and telemetry strictly AFTER durable L3 persistence succeeds.
    pub fn record_persisted_checkpoint(
        &self,
        stream_id: &str,
        owner_id: &str,
        expected_generation: u64,
        pin_id: String,
        record: CheckpointRecord,
        committed_tokens: Vec<u32>,
        committed_text: String,
    ) -> std::result::Result<(), StreamError> {
        let handle = self.get_stream_handle(stream_id, owner_id)?;
        {
            let mut st = handle.lock().unwrap_or_else(|e| e.into_inner());
            if st.generation != expected_generation || st.phase == StreamPhase::Closed {
                return Err(StreamError::Conflict(
                    "stream generation changed or stream closed before checkpoint commit".into(),
                ));
            }
            let key = CheckpointKey {
                owner_id: owner_id.to_owned(),
                checkpoint_id: record.checkpoint_id.clone(),
            };
            self.checkpoints
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .insert(
                    key,
                    StoredCheckpoint {
                        owner_id: owner_id.to_owned(),
                        pin_id,
                        committed_tokens,
                        committed_text,
                        record: record.clone(),
                    },
                );
            st.checkpoint_id = Some(record.checkpoint_id.clone());
            st.emit_telemetry(TelemetryEventKind::CheckpointSaved {
                checkpoint_id: record.checkpoint_id,
            });
        }
        Ok(())
    }

    /// Save a durable named checkpoint manifest strictly when all five unfed-input
    /// counters are zero and metadata validates BEFORE any state or telemetry mutation.
    pub fn save_checkpoint(
        &self,
        stream_id: &str,
        owner_id: &str,
        req: CheckpointSaveRequest,
        model_id: &str,
        template_sha256: &str,
    ) -> std::result::Result<CheckpointRecord, StreamError> {
        let (pin_id, mut record, committed_tokens, committed_text, stream_generation, envelope, key) =
            self.build_checkpoint_envelope(stream_id, owner_id, &req, model_id, template_sha256)?;
        if let Some(dir) = self.checkpoint_dir.as_deref() {
            let pin = flare_selene::NamedCheckpointPin {
                version: flare_selene::named_pins::NAMED_PIN_SCHEMA_VERSION,
                id: pin_id.clone(),
                key,
                ancestors: Vec::new(),
                created_unix_ms: record.created_unix_ms,
                metadata_json: Some(envelope),
            };
            flare_selene::named_pins::write_pin_manifest(dir, &pin)
                .map_err(|err| StreamError::Internal(err.to_string()))?;
            record.persisted_on_disk = true;
        } else {
            record.persisted_on_disk = false;
        }
        self.record_persisted_checkpoint(
            stream_id,
            owner_id,
            stream_generation,
            pin_id,
            record.clone(),
            committed_tokens,
            committed_text,
        )?;
        Ok(record)
    }

    /// Retrieve one owner-scoped checkpoint record and verify model/template compatibility.
    pub fn get_checkpoint(
        &self,
        owner_id: &str,
        checkpoint_id: &str,
        expected_model_id: Option<&str>,
    ) -> std::result::Result<CheckpointRecord, StreamError> {
        self.get_checkpoint_with_template(owner_id, checkpoint_id, expected_model_id, None)
    }

    pub fn get_checkpoint_with_template(
        &self,
        owner_id: &str,
        checkpoint_id: &str,
        expected_model_id: Option<&str>,
        expected_template_sha256: Option<&str>,
    ) -> std::result::Result<CheckpointRecord, StreamError> {
        validate_opaque_id(checkpoint_id, "checkpoint").map_err(StreamError::InvalidArgument)?;
        let key = CheckpointKey {
            owner_id: owner_id.to_owned(),
            checkpoint_id: checkpoint_id.to_owned(),
        };
        let record = self
            .checkpoints
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
            .map(|entry| entry.record.clone())
            .ok_or_else(|| {
                StreamError::NotFound(format!("checkpoint {checkpoint_id:?} not found"))
            })?;
        if let Some(expected) = expected_model_id
            && !record.model_id.is_empty()
            && record.model_id != expected
        {
            return Err(StreamError::Conflict(format!(
                "checkpoint {checkpoint_id:?} targets model {:?}, not {:?}",
                record.model_id, expected
            )));
        }
        if let Some(expected_tpl) = expected_template_sha256
            && !record.template_sha256.is_empty()
            && record.template_sha256 != expected_tpl
        {
            return Err(StreamError::Conflict(format!(
                "checkpoint {checkpoint_id:?} template fingerprint mismatch"
            )));
        }
        Ok(record)
    }

    pub fn list_checkpoints(&self, owner_id: &str) -> Vec<CheckpointRecord> {
        let mut records: Vec<_> = self
            .checkpoints
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .filter(|entry| entry.owner_id == owner_id)
            .map(|entry| entry.record.clone())
            .collect();
        records.sort_by(|a, b| a.checkpoint_id.cmp(&b.checkpoint_id));
        records
    }

    pub fn checkpoint_pin_id(&self, owner_id: &str, checkpoint_id: &str) -> Option<String> {
        let key = CheckpointKey {
            owner_id: owner_id.to_owned(),
            checkpoint_id: checkpoint_id.to_owned(),
        };
        self.checkpoints
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
            .map(|e| e.pin_id.clone())
    }

    /// Remove checkpoint entry from memory strictly AFTER disk unlink succeeds.
    pub fn remove_checkpoint_record(
        &self,
        owner_id: &str,
        checkpoint_id: &str,
    ) -> std::result::Result<(), StreamError> {
        let key = CheckpointKey {
            owner_id: owner_id.to_owned(),
            checkpoint_id: checkpoint_id.to_owned(),
        };
        self.checkpoints
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&key);
        Ok(())
    }

    pub fn delete_checkpoint(
        &self,
        owner_id: &str,
        checkpoint_id: &str,
    ) -> std::result::Result<(), StreamError> {
        validate_opaque_id(checkpoint_id, "checkpoint").map_err(StreamError::InvalidArgument)?;
        let key = CheckpointKey {
            owner_id: owner_id.to_owned(),
            checkpoint_id: checkpoint_id.to_owned(),
        };
        let pin_id = self
            .checkpoints
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
            .map(|e| e.pin_id.clone())
            .ok_or_else(|| {
                StreamError::NotFound(format!("checkpoint {checkpoint_id:?} not found"))
            })?;
        if let Some(dir) = self.checkpoint_dir.as_deref() {
            let _ = flare_selene::named_pins::remove_pin_manifest(dir, &pin_id)
                .map_err(|err| StreamError::Internal(err.to_string()))?;
        }
        self.checkpoints
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&key);
        Ok(())
    }
}

pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    hex_lower(digest(&SHA256, bytes).as_ref())
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
        .min(u128::from(u64::MAX)) as u64
}
