/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Domain-agnostic wire types for `helios::stream`.

use serde::{Deserialize, Serialize};

/// Generic scheduling and telemetry priority class for a stream.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Class {
    /// Highest-priority short evaluation or scoring work.
    Eval,
    /// Latency-sensitive foreground interactive session.
    #[default]
    Interactive,
    /// Background continuation work that yields to interactive sessions.
    Background,
    /// Deterministic replay or offline verification workload.
    Replay,
    /// Offline batch traffic; excluded from live telemetry and priority-work indicators.
    Batch,
}

impl Class {
    /// Higher rank indicates higher scheduling priority.
    pub const fn priority_rank(self) -> u8 {
        match self {
            Self::Eval => 4,
            Self::Interactive => 3,
            Self::Background => 2,
            Self::Replay => 1,
            Self::Batch => 0,
        }
    }

    /// Returns `true` when this stream belongs to offline batch traffic.
    pub const fn is_batch(self) -> bool {
        matches!(self, Self::Batch)
    }
}

/// Caller-defined output channel identifier.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Channel(pub u8);

/// Per-channel seeded sampling parameters supplied by the caller.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ChannelSampling {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<i32>,
    pub seed: Option<u64>,
    pub max_tokens: Option<u32>,
}

/// Caller-supplied delimiter table binding a numeric channel to open/close markers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChannelMarkerConfig {
    pub channel: Channel,
    pub open_marker: String,
    pub close_marker: String,
    #[serde(default)]
    pub sampling: Option<ChannelSampling>,
}

/// Delivery scheduling semantics for queued stream inputs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Delivery {
    /// Preempt queued `Boundary` and `Pause` items; latches barge-in when feeding.
    Now,
    /// Deliver at the next decoded text boundary delimiter.
    #[default]
    Boundary,
    /// Deliver only when the stream reaches an idle pause point.
    Pause,
}

/// Speculative commit safety mode for stream acceptance boundaries.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CommitParityMode {
    /// Stage 1a safe default: roll back whenever accepted < proposed or state is pending.
    #[default]
    Rollback,
    /// Deterministic width-1 parity mode for reference verification.
    WidthOneParity,
    /// Stage 1b hook: cap acceptance before state mutation.
    PreCommitCap,
}

/// Lifecycle phase of a managed stream.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamPhase {
    #[default]
    Idle,
    Running,
    Paused,
    WaitingToolResults,
    Closed,
}

fn default_boundary_delimiters() -> Vec<String> {
    vec!["\n".into(), ".".into(), "!".into(), "?".into()]
}

fn default_max_run_tokens() -> u32 {
    512
}

fn default_burst_tokens() -> u32 {
    64
}

fn default_true() -> bool {
    true
}

/// Caller configuration submitted to `POST /v1/streams`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StreamConfig {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub class: Class,
    #[serde(default)]
    pub system_prompt: String,
    #[serde(default)]
    pub tools: Vec<serde_json::Value>,
    #[serde(default)]
    pub channels: Vec<ChannelMarkerConfig>,
    #[serde(default = "default_boundary_delimiters")]
    pub boundary_delimiters: Vec<String>,
    #[serde(default)]
    pub commit_mode: CommitParityMode,
    #[serde(default = "default_max_run_tokens")]
    pub max_run_tokens: u32,
    #[serde(default = "default_burst_tokens")]
    pub burst_tokens: u32,
    #[serde(default)]
    pub cache_salt: Option<String>,
    #[serde(default = "default_true")]
    pub dsml_spaced: bool,
    #[serde(default)]
    pub checkpoint_id: Option<String>,
    #[serde(default)]
    pub metadata: Option<serde_json::Value>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
}

impl Default for StreamConfig {
    fn default() -> Self {
        Self {
            model: None,
            class: Class::Interactive,
            system_prompt: String::new(),
            tools: Vec::new(),
            channels: Vec::new(),
            boundary_delimiters: default_boundary_delimiters(),
            commit_mode: CommitParityMode::Rollback,
            max_run_tokens: default_max_run_tokens(),
            burst_tokens: default_burst_tokens(),
            cache_salt: None,
            dsml_spaced: true,
            checkpoint_id: None,
            metadata: None,
            reasoning_effort: None,
        }
    }
}

/// Breakdown of all five unfed-input sources checked under a single lock before
/// `fork` or durable named checkpoint save.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnfedCounts {
    pub inbox: usize,
    pub feeding: usize,
    pub held_tools: usize,
    pub parked_images: usize,
    pub prefill_fences: usize,
}

impl UnfedCounts {
    pub const fn total(self) -> usize {
        self.inbox + self.feeding + self.held_tools + self.parked_images + self.prefill_fences
    }

    pub const fn is_zero(self) -> bool {
        self.total() == 0
    }
}

/// Request payload for `POST /v1/streams/{id}/inputs`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StreamInputRequest {
    pub role: String,
    pub text: String,
    #[serde(default)]
    pub delivery: Delivery,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub images: Vec<String>,
    #[serde(default)]
    pub allow_channels: Option<Vec<Channel>>,
    #[serde(default)]
    pub absorb: bool,
}

/// Request payload for `POST /v1/streams/{id}/resume`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ResumeRequest {
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub allow_channels: Option<Vec<Channel>>,
    #[serde(default)]
    pub absorb: bool,
}

/// Per-channel committed text slice returned by `POST /v1/streams/{id}/resume`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamFragment {
    pub channel: Channel,
    pub text: String,
}

/// One delivered input sequence entry and how many tokens it waited in queue.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeliveredSeq {
    pub seq: u64,
    pub waited_tokens: usize,
}

/// Completed turn summary returned by `POST /v1/streams/{id}/resume`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResumeResponse {
    pub stream_id: String,
    pub generation: u64,
    pub phase: StreamPhase,
    pub stop_reason: String,
    pub committed_text: String,
    pub fragments: Vec<StreamFragment>,
    pub committed_tokens: usize,
    pub pre_input_tokens: usize,
    pub consumed_tokens: usize,
    pub active_channel: Channel,
    pub delivered_inputs: usize,
    pub delivered_seqs: Vec<DeliveredSeq>,
    pub tool_calls: Vec<CompletedToolCall>,
    pub rolled_back_tokens: usize,
    pub barge_in_pending: bool,
    pub unfed: UnfedCounts,
}

/// One completed tool call observed in a resumed step.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompletedToolCall {
    pub index: usize,
    #[serde(default)]
    pub id: String,
    pub name: String,
    pub arguments: String,
}

/// Request payload for `POST /v1/streams/{id}/fork`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ForkRequest {
    #[serde(default)]
    pub stream_id: Option<String>,
    #[serde(default)]
    pub class: Option<Class>,
    #[serde(default)]
    pub cache_salt: Option<String>,
}

/// In-memory snapshot metadata returned by `POST /v1/streams/{id}/snapshots`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamSnapshot {
    pub snapshot_id: String,
    pub stream_id: String,
    pub generation: u64,
    pub committed_tokens: usize,
    pub prefix_sha256: String,
    pub active_channel: Channel,
    pub created_unix_ms: u64,
}

/// Request payload for `POST /v1/streams/{id}/checkpoints`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointSaveRequest {
    pub checkpoint_id: String,
    #[serde(default)]
    pub metadata: Option<serde_json::Value>,
}

/// Durable named checkpoint record returned by `/v1/streams/checkpoints`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointRecord {
    pub checkpoint_id: String,
    pub prefix_sha256: String,
    pub consumed_tokens: u64,
    pub digest_hex: String,
    pub model_id: String,
    pub template_sha256: String,
    pub system_prompt_len: usize,
    pub created_unix_ms: u64,
    pub persisted_on_disk: bool,
    #[serde(default)]
    pub metadata: Option<serde_json::Value>,
}

/// Request payload for non-mutating prefix branch evaluation (`POST /v1/streams/{id}/evaluate`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvaluateRequest {
    #[serde(default)]
    pub prompt_suffix: Option<String>,
    pub options: Vec<String>,
    #[serde(default)]
    pub max_options: Option<usize>,
}

/// Response payload for `POST /v1/streams/{id}/evaluate`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum EvaluateResponse {
    Evaluated {
        stream_id: String,
        generation: u64,
        logprobs: Vec<f64>,
        probabilities: Vec<f64>,
        winner: usize,
        mass: f64,
        prefix_tokens: usize,
    },
    Refused {
        reason: String,
    },
}

/// Public summary view of a stream returned by `GET /v1/streams` and `GET /v1/streams/{id}`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamSummary {
    pub stream_id: String,
    pub generation: u64,
    pub class: Class,
    pub phase: StreamPhase,
    pub active_channel: Channel,
    pub prefix_sha256: String,
    pub committed_tokens: usize,
    pub unfed: UnfedCounts,
    pub barge_in_pending: bool,
    pub open_tool_group: bool,
    pub snapshots: Vec<String>,
    pub checkpoint_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub committed_token_ids: Option<Vec<u32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transcript: Option<String>,
}

/// Producer-filtered telemetry envelope emitted by `GET /v1/streams/{id}/telemetry`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TelemetryEvent {
    pub stream_id: String,
    pub generation: u64,
    pub seq: u64,
    pub timestamp_ms: u64,
    pub kind: TelemetryEventKind,
}

/// Individual telemetry event kinds. Only accepted tokens and durable events are emitted.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum TelemetryEventKind {
    TokenCommitted {
        token_id: u32,
        text: String,
        channel: Channel,
    },
    ChannelChanged {
        from: Channel,
        to: Channel,
    },
    BoundaryReached {
        delimiter: String,
    },
    ToolGroupOpen,
    ToolCallOpen {
        index: usize,
        name: String,
    },
    ToolCallClose {
        index: usize,
        name: String,
        arguments: String,
    },
    ToolGroupClose {
        call_count: usize,
    },
    InputDelivered {
        input_seq: u64,
        delivery: Delivery,
    },
    SpeculativeRollback {
        keep_tokens: usize,
        discard_tokens: usize,
    },
    CheckpointSaved {
        checkpoint_id: String,
    },
    Forked {
        child_stream_id: String,
    },
    Lagged {
        skipped: u64,
    },
}

/// Validate an opaque stream, snapshot, or checkpoint identifier.
/// Rejects `"checkpoints"` as a stream ID to keep `/v1/streams/checkpoints` unambiguous.
pub fn validate_stream_id(id: &str) -> std::result::Result<(), String> {
    if id.is_empty()
        || id.len() > 128
        || !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(format!("invalid stream identifier {id:?}"));
    }
    if id == "checkpoints" {
        return Err("stream identifier \"checkpoints\" is reserved".into());
    }
    Ok(())
}

/// Validate an opaque snapshot or checkpoint identifier.
pub fn validate_opaque_id(id: &str, label: &str) -> std::result::Result<(), String> {
    if id.is_empty()
        || id.len() > 128
        || !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(format!("invalid {label} identifier {id:?}"));
    }
    Ok(())
}
