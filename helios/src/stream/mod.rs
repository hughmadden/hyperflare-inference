/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Generic continuous streaming execution and opaque KV-context management hooks.
//!
//! This module provides domain-agnostic session, channel, delivery-priority,
//! rollback-safe speculative commit, fork, durable named checkpoint, non-mutating
//! prefix branch evaluation, and producer-filtered telemetry primitives. Memory
//! policies, prompts, consolidation, and application semantics remain strictly
//! client-side.

pub mod engine;
pub mod http;
pub mod safety;
pub mod types;

pub use engine::{
    EnqueueOutcome, ImmutableSystemPrefix, SpeculativeAcceptOutcome, SpeculativeCommitAction,
    StreamError, StreamManager, StreamState, decide_stream_commit, namespaced_pin_id,
};
pub use safety::{
    DsmlStreamEvent, IMAGE_PLACEHOLDER_TOKEN_ID, StreamDsmlParser, StreamUtf8Decoder,
    collect_forbidden_control_tokens, encode_untrusted_text, frontend_uses_dsml,
    validate_untrusted_text_lexical, validate_untrusted_tokens,
};
pub use types::{
    Channel, ChannelMarkerConfig, ChannelSampling, CheckpointRecord, CheckpointSaveRequest, Class,
    CommitParityMode, DeliveredSeq, Delivery, EvaluateRequest, EvaluateResponse, ForkRequest,
    ResumeRequest, ResumeResponse, StreamConfig, StreamFragment, StreamInputRequest, StreamPhase,
    StreamSnapshot, StreamSummary, TelemetryEvent, TelemetryEventKind, UnfedCounts,
    validate_stream_id,
};

#[cfg(test)]
mod tests;
