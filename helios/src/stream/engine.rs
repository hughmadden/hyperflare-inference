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
            Channel, CheckpointRecord, CheckpointSaveRequest, CommitParityMode,
            CompletedToolCall, Delivery, ForkRequest, StreamConfig, StreamInputRequest,
            StreamPhase, StreamSnapshot, StreamSummary, TelemetryEvent, TelemetryEventKind,
            UnfedCounts, validate_opaque_id, validate_stream_id,
        },
    },
};

/// Default broadcast channel buffer size for per-stream telemetry taps.
pub const TELEMETRY_CHANNEL_CAPACITY: usize = 256;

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
            snapshots: HashMap::new(),
            telemetry_tx,
            marker_tail: String::new(),
        }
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

    /// Full summary view of this stream.
    pub fn summary(&self) -> StreamSummary {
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
        }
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

    /// Enqueue one caller input honoring priority delivery, barge-in latching,
    /// non-blocking parallel tool-result hold, and FIFO parked images.
    pub fn enqueue_input(
        &mut self,
        req: StreamInputRequest,
    ) -> std::result::Result<EnqueueOutcome, StreamError> {
        if !matches!(req.role.as_str(), "user" | "tool" | "system_delta") {
            return Err(StreamError::InvalidArgument(format!(
                "unsupported input role {:?}",
                req.role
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

        let mut preempted = false;
        if item.delivery == Delivery::Now {
            // Insert after existing `Now` items and strictly ahead of `Boundary`/`Pause`.
            let insert_at = self
                .inbox
                .iter()
                .position(|existing| existing.delivery != Delivery::Now)
                .unwrap_or(self.inbox.len());
            preempted = insert_at < self.inbox.len();
            self.inbox.insert(insert_at, item);
            if self.feeding.is_some() {
                self.barge_in_pending = true;
            }
        } else {
            self.inbox.push_back(item);
        }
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
    /// 2. Evaluate channel marker switches, `allow_channels` mask, boundary delimiters,
    ///    and `barge_in_pending` on materialized text BEFORE committing tokens.
    /// 3. Apply [`decide_stream_commit`] (Stage 1a `Rollback` / `WidthOneParity` / Stage 1b).
    /// 4. Feed only accepted text into [`StreamDsmlParser`], flushing `held_tools` on `GroupClose`.
    /// 5. Emit telemetry strictly for accepted tokens (never unaccepted speculative tokens).
    pub fn accept_speculative_block(
        &mut self,
        proposed: &[(u32, Vec<u8>)],
        has_pending: bool,
        has_error: bool,
        deferred_prefill: bool,
    ) -> std::result::Result<SpeculativeAcceptOutcome, StreamError> {
        let proposed_len = proposed.len();
        let mut accepted = 0usize;
        let mut committed_text_delta = String::new();
        let mut accepted_entries: Vec<(u32, String, Channel)> = Vec::new();
        let mut boundary_hit: Option<String> = None;
        let mut disallowed_channel_hit = false;

        let mut trial_decoder = self.utf8_decoder.clone();
        let mut trial_channel = self.active_channel;
        let mut trial_tail = self.marker_tail.clone();
        let mut channel_transitions: Vec<(Channel, Channel)> = Vec::new();

        for (idx, (token_id, raw_bytes)) in proposed.iter().enumerate() {
            if self.config.commit_mode == CommitParityMode::WidthOneParity && idx >= 1 {
                break;
            }
            if self.barge_in_pending {
                break;
            }
            let text_piece = trial_decoder.push_bytes(raw_bytes);
            if !text_piece.is_empty() {
                trial_tail.push_str(&text_piece);
                // Detect caller-configured channel marker transitions before committing this token.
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
                        disallowed_channel_hit = true;
                        break;
                    }
                    channel_transitions.push((trial_channel, next_channel));
                    trial_channel = next_channel;
                }
                if trial_tail.len() > 256 {
                    let mut trim = trial_tail.len() - 256;
                    while !trial_tail.is_char_boundary(trim) {
                        trim += 1;
                    }
                    trial_tail.drain(..trim);
                }
            }

            if self
                .allow_channels
                .as_ref()
                .is_some_and(|allowed| !allowed.contains(&trial_channel))
            {
                disallowed_channel_hit = true;
                break;
            }

            accepted += 1;
            committed_text_delta.push_str(&text_piece);
            accepted_entries.push((*token_id, text_piece.clone(), trial_channel));

            if !text_piece.is_empty() {
                for delim in &self.config.boundary_delimiters {
                    if !delim.is_empty() && text_piece.contains(delim) {
                        boundary_hit = Some(delim.clone());
                        break;
                    }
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
            committed_text_delta = accepted_entries.iter().map(|(_, s, _)| s.as_str()).collect();
        }

        // Advance persistent UTF-8 decoder strictly on accepted bytes (never rolled-back tokens).
        let mut final_text = String::new();
        for (token_id, _) in &proposed[..accepted] {
            self.committed_tokens.push(*token_id);
        }
        for (_, raw_bytes) in &proposed[..accepted] {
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

        for (from, to) in channel_transitions {
            if self.active_channel != to {
                self.active_channel = to;
                self.emit_telemetry(TelemetryEventKind::ChannelChanged { from, to });
            }
        }

        // Emit token-committed telemetry strictly for accepted tokens.
        for (token_id, text, channel) in accepted_entries {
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

        // Parse accepted text through DSML and release held parallel tool results on GroupClose.
        let mut completed_calls = Vec::new();
        let mut tool_group_closed = false;
        let mut released_tools = 0usize;
        if !committed_text_delta.is_empty() {
            let dsml_events = self
                .dsml_parser
                .push_text(&committed_text_delta)
                .map_err(|err| StreamError::Internal(err.to_string()))?;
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
                        self.emit_telemetry(TelemetryEventKind::ToolCallClose {
                            index,
                            name: name.clone(),
                            arguments: arguments.clone(),
                        });
                        completed_calls.push(CompletedToolCall {
                            index,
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
                            self.inbox.push_back(tool_item);
                        }
                    }
                    DsmlStreamEvent::Reasoning(_)
                    | DsmlStreamEvent::Content(_)
                    | DsmlStreamEvent::CallArguments { .. } => {}
                }
            }
        }

        Ok(SpeculativeAcceptOutcome {
            action,
            accepted_tokens: accepted,
            committed_text_delta,
            active_channel: self.active_channel,
            boundary_hit,
            disallowed_channel_hit,
            completed_calls,
            tool_group_closed,
            released_tools,
        })
    }

    /// Save an in-memory snapshot of committed state.
    pub fn save_snapshot(&mut self, snapshot_id: String) -> std::result::Result<StreamSnapshot, StreamError> {
        validate_opaque_id(&snapshot_id, "snapshot").map_err(StreamError::InvalidArgument)?;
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
            },
        );
        Ok(meta)
    }

    /// Restore committed state from a previously created in-memory snapshot.
    pub fn restore_snapshot(&mut self, snapshot_id: &str) -> std::result::Result<StreamSnapshot, StreamError> {
        let Some(snap) = self.snapshots.get(snapshot_id) else {
            return Err(StreamError::NotFound(format!(
                "snapshot {snapshot_id:?} not found"
            )));
        };
        self.committed_tokens = snap.committed_tokens.clone();
        self.committed_text = snap.committed_text.clone();
        self.turn_deltas = snap.turn_deltas.clone();
        self.active_channel = snap.active_channel;
        self.utf8_decoder = StreamUtf8Decoder::new();
        self.marker_tail.clear();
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

/// Thread-safe registry of generic streams and durable named L3 checkpoint manifests.
pub struct StreamManager {
    streams: RwLock<HashMap<String, Arc<Mutex<StreamState>>>>,
    checkpoints: RwLock<HashMap<String, CheckpointRecord>>,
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
    /// Construct a `StreamManager`. When `checkpoint_dir` is `Some(path)`, durable
    /// named checkpoint manifests are persisted under `<path>/named_pins/` reusing
    /// Selene's existing `--prefix-cache-disk` directory.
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
                let caller_meta = meta
                    .as_ref()
                    .and_then(|m| m.get("metadata"))
                    .cloned();
                checkpoints.insert(
                    pin.id.clone(),
                    CheckpointRecord {
                        checkpoint_id: pin.id,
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
                );
            }
        }
        Self {
            streams: RwLock::new(HashMap::new()),
            checkpoints: RwLock::new(checkpoints),
            next_id: AtomicU64::new(1),
            next_generation: AtomicU64::new(1),
            checkpoint_dir,
        }
    }

    pub fn checkpoint_dir(&self) -> Option<&Path> {
        self.checkpoint_dir.as_deref()
    }

    /// Returns `true` when any non-`Batch` stream is actively running or has queued input.
    /// `Class::Batch` streams are explicitly excluded so background batch work never
    /// reports as foreground priority work.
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
        if let Some(cp_id) = config.checkpoint_id.as_deref() {
            validate_opaque_id(cp_id, "checkpoint").map_err(StreamError::InvalidArgument)?;
            let checkpoints = self.checkpoints.read().unwrap_or_else(|e| e.into_inner());
            if !checkpoints.contains_key(cp_id) {
                return Err(StreamError::NotFound(format!(
                    "checkpoint {cp_id:?} not found"
                )));
            }
        }
        let id = match requested_id {
            Some(id) => {
                validate_stream_id(&id).map_err(StreamError::InvalidArgument)?;
                id
            }
            None => format!("strm-{}", self.next_id.fetch_add(1, Ordering::Relaxed)),
        };
        let generation = self.next_generation.fetch_add(1, Ordering::Relaxed);
        let state = StreamState::new(id.clone(), owner_id, generation, config, system_tokens);
        let summary = state.summary();
        let mut streams = self.streams.write().unwrap_or_else(|e| e.into_inner());
        if streams.contains_key(&id) {
            return Err(StreamError::Conflict(format!("stream {id:?} already exists")));
        }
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

    pub fn delete_stream(&self, id: &str, owner_id: &str) -> std::result::Result<(), StreamError> {
        let handle = self.get_stream_handle(id, owner_id)?;
        {
            let mut st = handle.lock().unwrap_or_else(|e| e.into_inner());
            st.phase = StreamPhase::Closed;
        }
        self.streams
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(id);
        Ok(())
    }

    /// Atomically fork a stream strictly when all five unfed-input counters are zero
    /// under one lock. Preserves `immutable_system_prefix` and increments `generation`.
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
        child.checkpoint_id = parent.checkpoint_id.clone();

        parent.emit_telemetry(TelemetryEventKind::Forked {
            child_stream_id: child_id.clone(),
        });
        let summary = child.summary();
        streams.insert(child_id, Arc::new(Mutex::new(child)));
        Ok(summary)
    }

    /// Save a durable named checkpoint manifest strictly when all five unfed-input
    /// counters are zero under one lock.
    pub fn save_checkpoint(
        &self,
        stream_id: &str,
        owner_id: &str,
        req: CheckpointSaveRequest,
        model_id: &str,
        template_sha256: &str,
    ) -> std::result::Result<CheckpointRecord, StreamError> {
        validate_opaque_id(&req.checkpoint_id, "checkpoint")
            .map_err(StreamError::InvalidArgument)?;
        let handle = self.get_stream_handle(stream_id, owner_id)?;
        let (prefix_sha256, consumed_tokens, digest, system_prompt_len, created_unix_ms) = {
            let mut st = handle.lock().unwrap_or_else(|e| e.into_inner());
            st.ensure_zero_unfed()?;
            let consumed = (st.immutable_system_prefix.system_tokens.len()
                + st.committed_tokens.len()) as u64;
            let record_digest = st.state_digest();
            let prefix_sha = st.immutable_system_prefix.prefix_sha256.clone();
            let sys_len = st.immutable_system_prefix.system_prompt.len();
            let ts = now_unix_ms();
            st.checkpoint_id = Some(req.checkpoint_id.clone());
            st.emit_telemetry(TelemetryEventKind::CheckpointSaved {
                checkpoint_id: req.checkpoint_id.clone(),
            });
            (prefix_sha, consumed, record_digest, sys_len, ts)
        };

        let mut persisted_on_disk = false;
        if let Some(dir) = self.checkpoint_dir.as_deref() {
            let envelope = serde_json::json!({
                "prefix_sha256": prefix_sha256,
                "model_id": model_id,
                "template_sha256": template_sha256,
                "system_prompt_len": system_prompt_len,
                "metadata": req.metadata,
            });
            let pin = flare_selene::NamedCheckpointPin {
                version: flare_selene::named_pins::NAMED_PIN_SCHEMA_VERSION,
                id: req.checkpoint_id.clone(),
                key: flare_selene::PrefixKey {
                    consumed_tokens,
                    digest,
                },
                ancestors: Vec::new(),
                created_unix_ms,
                metadata_json: Some(envelope.to_string()),
            };
            flare_selene::named_pins::write_pin_manifest(dir, &pin)
                .map_err(|err| StreamError::Internal(err.to_string()))?;
            persisted_on_disk = true;
        }

        let record = CheckpointRecord {
            checkpoint_id: req.checkpoint_id.clone(),
            prefix_sha256,
            consumed_tokens,
            digest_hex: hex_lower(&digest),
            model_id: model_id.to_owned(),
            template_sha256: template_sha256.to_owned(),
            system_prompt_len,
            created_unix_ms,
            persisted_on_disk,
            metadata: req.metadata,
        };
        self.checkpoints
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(req.checkpoint_id, record.clone());
        Ok(record)
    }

    /// Retrieve one checkpoint record and verify compatibility against the active model/template.
    pub fn get_checkpoint(
        &self,
        checkpoint_id: &str,
        expected_model_id: Option<&str>,
    ) -> std::result::Result<CheckpointRecord, StreamError> {
        validate_opaque_id(checkpoint_id, "checkpoint").map_err(StreamError::InvalidArgument)?;
        let record = self
            .checkpoints
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(checkpoint_id)
            .cloned()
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
        Ok(record)
    }

    pub fn list_checkpoints(&self) -> Vec<CheckpointRecord> {
        let mut records: Vec<_> = self
            .checkpoints
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .cloned()
            .collect();
        records.sort_by(|a, b| a.checkpoint_id.cmp(&b.checkpoint_id));
        records
    }

    pub fn delete_checkpoint(&self, checkpoint_id: &str) -> std::result::Result<(), StreamError> {
        validate_opaque_id(checkpoint_id, "checkpoint").map_err(StreamError::InvalidArgument)?;
        let removed = self
            .checkpoints
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(checkpoint_id);
        if let Some(dir) = self.checkpoint_dir.as_deref() {
            let file_removed = flare_selene::named_pins::remove_pin_manifest(dir, checkpoint_id)
                .map_err(|err| StreamError::Internal(err.to_string()))?;
            if removed.is_none() && !file_removed {
                return Err(StreamError::NotFound(format!(
                    "checkpoint {checkpoint_id:?} not found"
                )));
            }
            return Ok(());
        }
        if removed.is_none() {
            return Err(StreamError::NotFound(format!(
                "checkpoint {checkpoint_id:?} not found"
            )));
        }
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
