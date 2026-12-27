/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Native HTTP/2 gRPC `ContinuationService` mounted on the Flare listener.

pub mod proto {
    tonic::include_proto!("flare.continuations.v1");
}

use super::{
    HttpState, ServingRuntime, admit_generation_with_wake,
    continuations::{ContinuationError, ContinuationRecord, NewContinuation},
    inference, output, request, runtime,
};
use crate::{
    AdmissionError, Error,
    frontend::RenderedPrefix,
    model::contract::ToolParserKind,
    output::{Event as OutputEvent, OutputPipeline, Termination},
};
use axum::http::StatusCode;
use futures_util::StreamExt;
use proto::{
    AnswerConstraint, AppendRequest, AppendResponse, CapabilitiesResponse, ConversationMessage,
    CoreParameterSpec, CreateContinuationRequest, DeleteContinuationRequest,
    DeleteContinuationResponse, GetCapabilitiesRequest, GetContinuationRequest, ReasoningDelta,
    SamplingConfig, SessionClientEvent, SessionError, SessionServerEvent, StartTurn, TextDelta,
    ToolCallDelta, ToolChoice, ToolChoiceMode, ToolDefinition, TurnCompleted, TurnStarted,
    append_request,
    continuation_service_server::{ContinuationService, ContinuationServiceServer},
    message_part, session_client_event, session_server_event,
};
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    pin::Pin,
    sync::{Arc, atomic::Ordering},
    time::Instant,
};
use tokio::sync::mpsc;
use tonic::{Request, Response, Status, Streaming};

const SESSION_EVENT_BUFFER: usize = 256;
const MIN_GRPC_MESSAGE_BYTES: usize = 16 * 1024 * 1024;
const MODEL_ALIAS_GRPC_DISABLED: &str =
    "--model-alias requires HTTP endpoints; gRPC ContinuationService is disabled while model aliases are configured";

pub(super) struct ContinuationsGrpc {
    state: Arc<HttpState>,
}

impl ContinuationsGrpc {
    fn ensure_enabled(&self) -> std::result::Result<(), Status> {
        if self
            .state
            .aliases
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .is_configured()
        {
            Err(Status::permission_denied(MODEL_ALIAS_GRPC_DISABLED))
        } else {
            Ok(())
        }
    }
}

pub(super) fn service(state: Arc<HttpState>) -> ContinuationServiceServer<ContinuationsGrpc> {
    let limit = state.max_body_bytes.max(MIN_GRPC_MESSAGE_BYTES);
    ContinuationServiceServer::new(ContinuationsGrpc { state })
        .max_decoding_message_size(limit)
        .max_encoding_message_size(limit)
}

fn tool_parser_kind_name(kind: ToolParserKind) -> &'static str {
    match kind {
        ToolParserKind::QwenCoder => "qwen_coder",
        ToolParserKind::GlmArgumentTags => "glm_argument_tags",
        ToolParserKind::Dsml => "dsml",
        ToolParserKind::Xtml => "xtml",
        ToolParserKind::MiniMaxXml => "minimax_xml",
        ToolParserKind::GemmaCall => "gemma_call",
        ToolParserKind::Atem => "atem",
        ToolParserKind::TmlJson => "tml_json",
        ToolParserKind::TaggedJson => "tagged_json",
        ToolParserKind::DelimitedArgsJson => "delimited_args_json",
    }
}

fn supports_strict_tools_dialect(kind: ToolParserKind) -> bool {
    matches!(
        kind,
        ToolParserKind::TmlJson
            | ToolParserKind::DelimitedArgsJson
            | ToolParserKind::Dsml
            | ToolParserKind::QwenCoder
            | ToolParserKind::GlmArgumentTags
    )
}

fn map_error_to_status(err: &Error) -> Status {
    match err {
        Error::Admission(
            AdmissionError::Invalid(_) | AdmissionError::Grammar(_) | AdmissionError::Image(_),
        ) => Status::invalid_argument(err.to_string()),
        Error::Admission(AdmissionError::Context(_)) => Status::invalid_argument(err.to_string()),
        Error::Admission(AdmissionError::Feature(_)) => {
            Status::failed_precondition(err.to_string())
        }
        Error::Admission(AdmissionError::Capacity(_)) => {
            Status::resource_exhausted(err.to_string())
        }
        Error::Admission(AdmissionError::Unavailable(_)) => Status::unavailable(err.to_string()),
        Error::Admission(AdmissionError::Conflict(_)) => Status::aborted(err.to_string()),
        _ => Status::internal(err.to_string()),
    }
}

fn map_error_to_session_code(err: &Error) -> &'static str {
    match err {
        Error::Admission(
            AdmissionError::Invalid(_) | AdmissionError::Grammar(_) | AdmissionError::Image(_),
        ) => "invalid_argument",
        Error::Admission(AdmissionError::Context(_)) => "context_length_exceeded",
        Error::Admission(AdmissionError::Feature(_)) => "failed_precondition",
        Error::Admission(AdmissionError::Capacity(_)) => "resource_exhausted",
        Error::Admission(AdmissionError::Unavailable(_)) => "unavailable",
        Error::Admission(AdmissionError::Conflict(_)) => "aborted",
        _ => "internal",
    }
}

fn map_http_admit_error_to_status((code, message): (StatusCode, String)) -> Status {
    match code {
        StatusCode::TOO_MANY_REQUESTS => Status::resource_exhausted(message),
        StatusCode::SERVICE_UNAVAILABLE => Status::unavailable(message),
        StatusCode::CONFLICT => Status::aborted(message),
        StatusCode::BAD_REQUEST => Status::invalid_argument(message),
        _ => Status::internal(message),
    }
}

fn map_http_admit_error_to_session_code(code: StatusCode) -> &'static str {
    match code {
        StatusCode::TOO_MANY_REQUESTS => "resource_exhausted",
        StatusCode::SERVICE_UNAVAILABLE => "unavailable",
        StatusCode::CONFLICT => "aborted",
        StatusCode::BAD_REQUEST => "invalid_argument",
        _ => "internal",
    }
}

fn map_continuation_error_to_status(err: ContinuationError) -> Status {
    match err {
        ContinuationError::InvalidId(_) => Status::invalid_argument(err.to_string()),
        ContinuationError::TooLarge { .. } => Status::resource_exhausted(err.to_string()),
    }
}

fn map_continuation_error_to_session_code(err: &ContinuationError) -> &'static str {
    match err {
        ContinuationError::InvalidId(_) => "invalid_argument",
        ContinuationError::TooLarge { .. } => "resource_exhausted",
    }
}

fn continuation_info(record: &ContinuationRecord) -> proto::ContinuationInfo {
    proto::ContinuationInfo {
        continuation_id: record.continuation_id.clone(),
        parent_continuation_id: record.parent_continuation_id.clone().unwrap_or_default(),
        consumed_tokens: record.consumed_tokens,
        message_count: record.messages.len().min(u32::MAX as usize) as u32,
        created_unix_ms: record.created_unix_ms,
        model_id: record.model_id.clone(),
    }
}

fn convert_role(raw: i32) -> std::result::Result<inference::Role, Status> {
    match proto::Role::try_from(raw) {
        Ok(proto::Role::System) => Ok(inference::Role::System),
        Ok(proto::Role::Developer) => Ok(inference::Role::Developer),
        Ok(proto::Role::User) => Ok(inference::Role::User),
        Ok(proto::Role::Assistant) => Ok(inference::Role::Assistant),
        Ok(proto::Role::Tool) => Ok(inference::Role::Tool),
        _ => Err(Status::invalid_argument("message role must be specified")),
    }
}

fn convert_message(msg: ConversationMessage) -> std::result::Result<inference::Message, Status> {
    let role = convert_role(msg.role)?;
    let mut parts = Vec::with_capacity(msg.parts.len());
    for part in msg.parts {
        let Some(inner) = part.part else {
            return Err(Status::invalid_argument("message part must be populated"));
        };
        match inner {
            message_part::Part::Text(text) => parts.push(inference::Part::Text(text)),
            message_part::Part::Reasoning(text) => parts.push(inference::Part::Reasoning(text)),
            message_part::Part::ToolCall(tc) => {
                if tc.name.is_empty() {
                    return Err(Status::invalid_argument("tool_call name must be nonempty"));
                }
                let (arguments, arguments_source) = if tc.arguments_json.is_empty() {
                    (json!({}), None)
                } else {
                    crate::security::validate_json_safety(
                        tc.arguments_json.as_bytes(),
                        crate::security::MAX_JSON_NESTING_DEPTH,
                    )
                    .map_err(|(_, msg)| Status::invalid_argument(msg))?;
                    let parsed: Value = serde_json::from_str(&tc.arguments_json).map_err(|e| {
                        Status::invalid_argument(format!(
                            "invalid tool_call arguments_json for {:?}: {e}",
                            tc.name
                        ))
                    })?;
                    if !parsed.is_object() {
                        return Err(Status::invalid_argument(format!(
                            "tool_call arguments_json for {:?} must be a JSON object",
                            tc.name
                        )));
                    }
                    (parsed, Some(tc.arguments_json))
                };
                parts.push(inference::Part::ToolCall {
                    id: (!tc.id.is_empty()).then_some(tc.id),
                    name: tc.name,
                    arguments,
                    arguments_source,
                });
            }
            message_part::Part::ToolResult(tr) => {
                let mut content = Vec::with_capacity(1 + tr.image_urls.len());
                if !tr.content.is_empty() || tr.image_urls.is_empty() {
                    content.push(inference::Part::Text(tr.content));
                }
                for url in tr.image_urls {
                    if url.is_empty() {
                        return Err(Status::invalid_argument(
                            "tool_result image_url must be nonempty",
                        ));
                    }
                    content.push(inference::Part::Image(url));
                }
                parts.push(inference::Part::ToolResult {
                    id: (!tr.id.is_empty()).then_some(tr.id),
                    name: (!tr.name.is_empty()).then_some(tr.name),
                    content,
                    is_error: tr.is_error,
                });
            }
            message_part::Part::ImageUrl(url) => {
                if url.is_empty() {
                    return Err(Status::invalid_argument("image_url must be nonempty"));
                }
                parts.push(inference::Part::Image(url));
            }
        }
    }
    Ok(inference::Message {
        role,
        parts,
        phase: (!msg.phase.is_empty()).then_some(msg.phase),
    })
}

fn convert_tools(defs: Vec<ToolDefinition>) -> std::result::Result<Vec<inference::Tool>, Status> {
    let mut tools = Vec::with_capacity(defs.len());
    for def in defs {
        if def.name.is_empty() {
            return Err(Status::invalid_argument("tool name must be nonempty"));
        }
        let (parameters, raw_parameters, declared_parameters) = if def.parameters_json.is_empty() {
            (json!({"type":"object","properties":{}}), None, false)
        } else {
            crate::security::validate_json_safety(
                def.parameters_json.as_bytes(),
                crate::security::MAX_JSON_NESTING_DEPTH,
            )
            .map_err(|(_, msg)| Status::invalid_argument(msg))?;
            let parsed: Value = serde_json::from_str(&def.parameters_json).map_err(|e| {
                Status::invalid_argument(format!(
                    "invalid parameters_json for tool {:?}: {e}",
                    def.name
                ))
            })?;
            if !parsed.is_object() {
                return Err(Status::invalid_argument(format!(
                    "parameters_json for tool {:?} must be a JSON object",
                    def.name
                )));
            }
            (parsed, Some(def.parameters_json), true)
        };
        tools.push(inference::Tool {
            name: def.name,
            namespace: None,
            namespace_description: None,
            description: def.description,
            parameters,
            raw_parameters,
            declared_parameters,
            defer_loading: false,
            strict: def.strict,
            custom: false,
            grammar: None,
        });
    }
    Ok(tools)
}

fn convert_tool_choice(
    choice: Option<ToolChoice>,
) -> std::result::Result<inference::ToolChoice, Status> {
    let Some(choice) = choice else {
        return Ok(inference::ToolChoice::Auto);
    };
    match ToolChoiceMode::try_from(choice.mode) {
        Ok(ToolChoiceMode::ToolChoiceAuto) => Ok(inference::ToolChoice::Auto),
        Ok(ToolChoiceMode::ToolChoiceNone) => Ok(inference::ToolChoice::None),
        Ok(ToolChoiceMode::ToolChoiceRequired) => Ok(inference::ToolChoice::Required),
        Ok(ToolChoiceMode::ToolChoiceNamed) => {
            if choice.named_tool.is_empty() {
                return Err(Status::invalid_argument(
                    "TOOL_CHOICE_NAMED requires a nonempty named_tool",
                ));
            }
            Ok(inference::ToolChoice::Named(choice.named_tool))
        }
        Ok(ToolChoiceMode::ToolChoiceAllowed) => {
            let mut seen = std::collections::HashSet::new();
            let mut allowed = Vec::with_capacity(choice.allowed_tools.len());
            for name in choice.allowed_tools {
                if name.is_empty() {
                    return Err(Status::invalid_argument(
                        "TOOL_CHOICE_ALLOWED entries must be nonempty tool names",
                    ));
                }
                if seen.insert(name.clone()) {
                    allowed.push(name);
                }
            }
            if choice.require_tool_call && allowed.is_empty() {
                return Err(Status::invalid_argument(
                    "TOOL_CHOICE_ALLOWED with require_tool_call requires at least one allowed tool",
                ));
            }
            Ok(inference::ToolChoice::Allowed {
                tools: allowed,
                required: choice.require_tool_call,
            })
        }
        Err(_) => Err(Status::invalid_argument("unknown tool_choice mode")),
    }
}

fn convert_answer_constraint(
    constraint: Option<AnswerConstraint>,
) -> std::result::Result<Option<inference::Constraint>, Status> {
    let Some(constraint) = constraint.and_then(|c| c.constraint) else {
        return Ok(None);
    };
    match constraint {
        proto::answer_constraint::Constraint::JsonObject(true) => {
            Ok(Some(inference::Constraint::JsonObject))
        }
        proto::answer_constraint::Constraint::JsonObject(false) => Ok(None),
        proto::answer_constraint::Constraint::JsonSchema(raw) => {
            crate::security::validate_json_safety(
                raw.as_bytes(),
                crate::security::MAX_JSON_NESTING_DEPTH,
            )
            .map_err(|(_, msg)| Status::invalid_argument(msg))?;
            let parsed: Value = serde_json::from_str(&raw).map_err(|e| {
                Status::invalid_argument(format!("invalid answer_constraint json_schema: {e}"))
            })?;
            if !parsed.is_object() {
                return Err(Status::invalid_argument(
                    "answer_constraint json_schema must be a JSON object",
                ));
            }
            Ok(Some(inference::Constraint::Json(parsed)))
        }
        proto::answer_constraint::Constraint::Lark(source) => {
            Ok(Some(inference::Constraint::Lark(source)))
        }
    }
}

fn convert_sampling(sampling: Option<SamplingConfig>) -> inference::Sampling {
    let Some(s) = sampling else {
        return inference::Sampling::default();
    };
    inference::Sampling {
        seed: s.seed,
        temperature: s.temperature,
        top_p: s.top_p,
        min_p: s.min_p,
        top_k: s.top_k.map(serde_json::Number::from),
        repetition_penalty: s.repetition_penalty,
        presence_penalty: s.presence_penalty,
        frequency_penalty: s.frequency_penalty,
    }
}

fn convert_core_parameters(
    map: std::collections::HashMap<String, f32>,
) -> crate::model::CoreParameters {
    map.into_iter().collect()
}

fn next_continuation_id(_state: &HttpState) -> String {
    crate::security::random_id("cont-")
}

struct ActivityGuard<'a>(&'a HttpState);
impl Drop for ActivityGuard<'_> {
    fn drop(&mut self) {
        self.0.touch_activity();
    }
}

struct PrefillAnchorOutcome {
    prompt_tokens: Arc<Vec<u32>>,
    conditioning: Arc<Vec<crate::cache::ConditioningEvent>>,
    prefix_boundary_tokens: usize,
    reused_tokens: u64,
    prefix: Option<Arc<RenderedPrefix>>,
    overlay_digest: crate::cache::OverlayDigest,
}

struct BranchAbortCleanup {
    armed: bool,
    model: Arc<runtime::ModelRuntime>,
    histories: Vec<crate::cache::PrefixHistory>,
    generated_tokens: Vec<u32>,
    retain_up_to_tokens: u64,
}

impl BranchAbortCleanup {
    fn new(model: Arc<runtime::ModelRuntime>, retain_up_to_tokens: u64) -> Self {
        Self {
            armed: true,
            model,
            histories: Vec::new(),
            generated_tokens: Vec::new(),
            retain_up_to_tokens,
        }
    }

    fn is_armed(&self) -> bool {
        self.armed
    }

    fn push_history(&mut self, history: crate::cache::PrefixHistory) {
        self.histories.push(history);
    }

    fn push_generated_token(&mut self, token: u32) {
        self.generated_tokens.push(token);
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for BranchAbortCleanup {
    fn drop(&mut self) {
        if !self.armed || self.histories.is_empty() {
            return;
        }
        let model = Arc::clone(&self.model);
        let mut histories = std::mem::take(&mut self.histories);
        let generated_tokens = std::mem::take(&mut self.generated_tokens);
        if !generated_tokens.is_empty()
            && let Some(history) = histories.first_mut()
        {
            let _ = history.append(&generated_tokens, &[]);
        }
        let retain_up_to_tokens = self.retain_up_to_tokens;
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn_blocking(move || {
                model.evict_prefix_branch_detached(histories, retain_up_to_tokens);
            });
        } else {
            model.evict_prefix_branch_detached(histories, retain_up_to_tokens);
        }
    }
}

/// Pairs an active generation with optional ephemeral branch-abort cleanup so
/// dropping the guard on early return, error, or cancellation cancels the
/// generation and drains any already-buffered generated tokens before queuing
/// detached branch eviction.
struct GenerationAbortGuard {
    generation: runtime::Generation,
    cleanup: Option<BranchAbortCleanup>,
}

impl Drop for GenerationAbortGuard {
    fn drop(&mut self) {
        self.generation.cancel();
        if let Some(cleanup) = self.cleanup.as_mut().filter(|c| c.is_armed()) {
            while let Ok(event) = self.generation.events.try_recv() {
                match event {
                    runtime::GenerationEvent::Token(token) => {
                        cleanup.push_generated_token(token);
                    }
                    runtime::GenerationEvent::LogprobToken(token) => {
                        cleanup.push_generated_token(token.token);
                    }
                    runtime::GenerationEvent::Protocol(pieces) => {
                        for piece in pieces {
                            if let crate::output::Piece::Token(token) = piece {
                                cleanup.push_generated_token(token);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
}

fn build_continuation_prefix_history(
    model: &runtime::ModelRuntime,
    core_parameters: &crate::model::CoreParameters,
    cache_salt: Option<&str>,
    overlay_digest: crate::cache::OverlayDigest,
    prompt_tokens: &[u32],
    generated_tokens: &[u32],
    conditioning: &[crate::cache::ConditioningEvent],
) -> crate::Result<crate::cache::PrefixHistory> {
    let resolved = model
        .config()
        .contract
        .resolve_core_parameters(core_parameters)?;
    let parameter_values = model
        .config()
        .contract
        .core_parameters
        .iter()
        .map(|parameter| (parameter.name.as_str(), resolved[parameter.name.as_str()]));
    let effective_salt = runtime::escape_raw_cache_salt(cache_salt);
    let mut history = crate::cache::PrefixHistory::with_core_parameters_salt_and_overlay(
        model.config().identity,
        parameter_values,
        effective_salt.as_deref(),
        (!overlay_digest.is_empty()).then_some(overlay_digest),
    );
    history.append(prompt_tokens, conditioning)?;
    if !generated_tokens.is_empty() {
        history.append(generated_tokens, &[])?;
    }
    Ok(history)
}

fn record_tokens(
    record: &super::continuations::ContinuationRecord,
) -> impl Iterator<Item = &u32> {
    record
        .prompt_tokens
        .iter()
        .chain(record.generated_tokens.iter())
}

fn closed_prefix_boundary(prefix: Option<&RenderedPrefix>, prompt_len: usize) -> usize {
    prefix
        .and_then(RenderedPrefix::last_message_token_end)
        .filter(|&end| end <= prompt_len)
        .unwrap_or(prompt_len)
}

fn common_prefix_len<'a>(
    a: impl IntoIterator<Item = &'a u32>,
    b: impl IntoIterator<Item = &'a u32>,
) -> usize {
    a.into_iter()
        .zip(b)
        .take_while(|(lhs, rhs)| lhs == rhs)
        .count()
}

/// Shared prefix length across both token IDs and ordered multimodal
/// `ConditioningEvent` digests. Because `PrefixHistory` hashes conditioning
/// events with `position < N` into boundary `N`, any differing event at
/// position `p` caps the shared prefix at `p`.
fn common_conditioned_prefix_len<'a>(
    tokens_a: impl IntoIterator<Item = &'a u32>,
    cond_a: &[crate::cache::ConditioningEvent],
    tokens_b: impl IntoIterator<Item = &'a u32>,
    cond_b: &[crate::cache::ConditioningEvent],
) -> u64 {
    let mut shared = common_prefix_len(tokens_a, tokens_b) as u64;
    let mut ia = cond_a.iter().take_while(|e| e.position < shared);
    let mut ib = cond_b.iter().take_while(|e| e.position < shared);
    loop {
        match (ia.next(), ib.next()) {
            (Some(a), Some(b)) if a == b => continue,
            (Some(a), Some(b)) => {
                shared = shared.min(a.position.min(b.position));
                break;
            }
            (Some(a), None) => {
                shared = shared.min(a.position);
                break;
            }
            (None, Some(b)) => {
                shared = shared.min(b.position);
                break;
            }
            (None, None) => break,
        }
    }
    shared
}

fn parent_has_assistant_reasoning(parent: &super::continuations::ContinuationRecord) -> bool {
    parent.messages.last().is_some_and(|msg| {
        msg.role == inference::Role::Assistant
            && msg
                .parts
                .iter()
                .any(|p| matches!(p, inference::Part::Reasoning(text) if !text.is_empty()))
    })
}

fn required_parent_prefix_len(
    parent: &super::continuations::ContinuationRecord,
    delta_messages_empty: bool,
) -> usize {
    if delta_messages_empty {
        return parent.prompt_tokens.len();
    }
    if !parent.generated_tokens.is_empty() {
        // After a completed assistant turn, all tokens up through the opening of that assistant
        // turn remain invariant whenever reasoning is present or the prompt had no stripped open
        // reasoning header; otherwise the closed-message boundary prior to that header stays exact.
        if parent_has_assistant_reasoning(parent)
            || parent.prefix_boundary_tokens == parent.prompt_tokens.len()
        {
            return parent.prompt_tokens.len();
        }
        return parent.prefix_boundary_tokens;
    }
    parent.prefix_boundary_tokens
}

fn validate_inherited_header(
    parent: &super::continuations::ContinuationRecord,
    req_tools: Vec<ToolDefinition>,
    req_core_params: std::collections::HashMap<String, f32>,
    req_cache_salt: String,
) -> std::result::Result<
    (
        Vec<inference::Tool>,
        crate::model::CoreParameters,
        Option<String>,
    ),
    (&'static str, String),
> {
    if !req_tools.is_empty() {
        let converted =
            convert_tools(req_tools).map_err(|s| ("invalid_argument", s.message().to_owned()))?;
        if converted != parent.tools {
            return Err((
                "failed_precondition",
                "cannot change declared tools when continuing from parent continuation; use TOOL_CHOICE_ALLOWED to restrict callable tools without invalidating the KV prefix"
                    .to_owned(),
            ));
        }
    }
    if !req_core_params.is_empty() {
        let converted = convert_core_parameters(req_core_params);
        if converted != parent.core_parameters {
            return Err((
                "failed_precondition",
                "cannot change core_parameters when continuing from parent continuation".to_owned(),
            ));
        }
    }
    if !req_cache_salt.is_empty() && Some(req_cache_salt.as_str()) != parent.cache_salt.as_deref() {
        return Err((
            "failed_precondition",
            "cannot change cache_salt when continuing from parent continuation".to_owned(),
        ));
    }
    Ok((
        parent.tools.clone(),
        parent.core_parameters.clone(),
        parent.cache_salt.clone(),
    ))
}

#[allow(clippy::too_many_arguments)]
async fn run_prefill_anchor(
    state: &Arc<HttpState>,
    messages: Vec<inference::Message>,
    tools: Vec<inference::Tool>,
    core_parameters: crate::model::CoreParameters,
    cache_salt: Option<String>,
    template_options: serde_json::Map<String, Value>,
    previous_prefix: Option<Arc<RenderedPrefix>>,
    cache_write_policy: crate::cache::PrefixCacheWritePolicy,
    parent: Option<&super::continuations::ContinuationRecord>,
    mut abort_cleanup: Option<&mut BranchAbortCleanup>,
) -> std::result::Result<PrefillAnchorOutcome, Status> {
    if messages.is_empty() {
        return Err(Status::invalid_argument(
            "prefill requires at least one message",
        ));
    }
    let (model, grammar) = state.text_runtime().map_err(|e| map_error_to_status(&e))?;
    let model = model.clone();
    let grammar = grammar.clone();
    let _ingress = admit_generation_with_wake(state)
        .await
        .map_err(map_http_admit_error_to_status)?;
    let _activity = ActivityGuard(state);
    let frontend_permit = state
        .frontend_slots
        .clone()
        .acquire_owned()
        .await
        .map_err(|_| Status::unavailable("server is shutting down"))?;

    let inf_request = inference::Request {
        input: inference::Input::Conversation(messages),
        checkpoint_hints: Vec::new(),
        options: inference::Options {
            core_parameters: core_parameters.clone(),
            cache_salt: cache_salt.clone(),
            template: template_options,
            ..Default::default()
        },
        tools,
        tool_choice: inference::ToolChoice::Auto,
        parallel_tool_calls: true,
        choices: 1,
    };
    inf_request
        .validate()
        .map_err(|e| map_error_to_status(&e))?;

    let prep_state = state.clone();
    let prep_model = model.clone();
    let prep_grammar = grammar.clone();
    let mut prepared = tokio::task::spawn_blocking(move || {
        let _permit = frontend_permit;
        request::compile_strict_validators_requiring_raw(&prep_grammar, &inf_request)?;
        request::prepare_validated_inference_with_prefix(
            &prep_state.frontend,
            prep_state.images.as_deref(),
            &prep_grammar,
            prep_model.config(),
            &inf_request,
            0,
            true,
            prep_model.input_store(),
            previous_prefix.as_deref(),
            true,
        )
    })
    .await
    .map_err(|e| Status::internal(format!("frontend task failed: {e}")))?
    .map_err(|e| map_error_to_status(&e))?;

    prepared.prompt.cache_write_policy = cache_write_policy;
    let (overlay_digest, overlay_lease) = state
        .overlays
        .acquire_request_binding(
            model.config(),
            &prepared.prompt.core_parameters,
            &prepared.prompt.untrusted_spans,
        )
        .map_err(|e| map_error_to_status(&e))?;
    prepared.prompt.overlay_digest = overlay_digest;
    prepared.prompt.overlay_lease = overlay_lease;
    let next_prefix = prepared.prefix.map(Arc::new);
    let rendered_tokens = Arc::new(prepared.prompt.tokens.clone());
    let conditioning = Arc::new(prepared.prompt.conditioning.clone());
    let prefix_boundary_tokens =
        closed_prefix_boundary(next_prefix.as_deref(), rendered_tokens.len());
    if let Some(cleanup) = abort_cleanup.as_mut() {
        if let Some(parent_rec) = parent {
            let shared = common_conditioned_prefix_len(
                rendered_tokens.as_slice(),
                &conditioning,
                record_tokens(parent_rec),
                &parent_rec.conditioning,
            );
            cleanup.retain_up_to_tokens = cleanup.retain_up_to_tokens.min(shared);
        }
        if let Ok(history) = build_continuation_prefix_history(
            &model,
            &core_parameters,
            cache_salt.as_deref(),
            overlay_digest,
            &rendered_tokens,
            &[],
            &conditioning,
        ) {
            cleanup.push_history(history);
        }
    }
    let mut generation = model
        .prefill_anchor(prepared.prompt)
        .map_err(|e| map_error_to_status(&e))?;

    while let Some(event) = generation.events.recv().await {
        match event {
            runtime::GenerationEvent::Finished {
                reused_prompt_tokens,
                ..
            } => {
                return Ok(PrefillAnchorOutcome {
                    prompt_tokens: rendered_tokens,
                    conditioning,
                    prefix_boundary_tokens,
                    reused_tokens: reused_prompt_tokens,
                    prefix: next_prefix,
                    overlay_digest,
                });
            }
            runtime::GenerationEvent::Error(err)
            | runtime::GenerationEvent::AdmissionRejected(err) => {
                return Err(map_error_to_status(&err));
            }
            _ => {}
        }
    }
    Err(map_error_to_status(&generation.failure()))
}

#[tonic::async_trait]
impl ContinuationService for ContinuationsGrpc {
    async fn get_capabilities(
        &self,
        _request: Request<GetCapabilitiesRequest>,
    ) -> std::result::Result<Response<CapabilitiesResponse>, Status> {
        self.ensure_enabled()?;
        let config = self.state.runtime.config();
        let (text_model, has_grammar) = match &self.state.runtime {
            ServingRuntime::Text { model, grammar } => (Some(model), grammar.is_some()),
            ServingRuntime::Diffusion(_) => (None, false),
        };
        let tool_kind = config.contract.frontend.tools.as_ref().map(|t| t.kind);
        let strict_tools = has_grammar && tool_kind.is_some_and(supports_strict_tools_dialect);
        let sleep = self.state.runtime.sleep_status();
        let mut served_names = Vec::new();
        for name in std::iter::once(config.model_id.as_str())
            .chain(self.state.served_names.iter().map(String::as_str))
        {
            if !name.is_empty() && !served_names.iter().any(|existing| existing == name) {
                served_names.push(name.to_owned());
            }
        }
        let core_parameters = config
            .contract
            .core_parameters
            .iter()
            .map(|p| CoreParameterSpec {
                name: p.name.clone(),
                default_value: p.default_value,
                min_value: p.range.map_or(p.default_value, |r| r.min),
                max_value: p.range.map_or(p.default_value, |r| r.max),
            })
            .collect();
        let efforts = self.state.frontend.reasoning_effort_vocabulary();

        Ok(Response::new(CapabilitiesResponse {
            model_id: config.model_id.clone(),
            served_names,
            max_model_len: config.limits.max_sequence_tokens as u32,
            vocab_size: config.contract.vocabulary as u32,
            max_concurrency: config.limits.max_active as u32,
            strict_tools,
            speculative_grammar_delivery: text_model
                .is_some_and(|model| model.has_grammar_delivery()),
            tool_parser_kind: tool_kind
                .map(tool_parser_kind_name)
                .unwrap_or_default()
                .to_owned(),
            allow_logprobs: config.logprob_token_id_capacity > 0,
            core_parameters,
            default_max_tokens: config.max_new_tokens,
            prefill_chunk_size: config.limits.prefill_chunk_size as u32,
            is_sleeping: sleep.is_sleeping,
            sleep_level: u32::from(sleep.level.unwrap_or(0)),
            supports_vision: self.state.images.is_some(),
            max_image_bytes: self
                .state
                .images
                .as_ref()
                .map_or(0, |p| p.max_encoded_bytes() as u64),
            max_images_per_prompt: self
                .state
                .images
                .as_ref()
                .map_or(0, |p| p.limits().max_images.min(u32::MAX as usize) as u32),
            reasoning_efforts: efforts.values,
            default_reasoning_effort: efforts.default_value,
        }))
    }

    async fn create_continuation(
        &self,
        request: Request<CreateContinuationRequest>,
    ) -> std::result::Result<Response<proto::ContinuationInfo>, Status> {
        self.ensure_enabled()?;
        let admin_authorized = super::overlays::is_admin_authorized_grpc(
            &self.state,
            request.extensions(),
            request.metadata(),
        );
        let req = request.into_inner();
        let (model, _) = self
            .state
            .text_runtime()
            .map_err(|e| map_error_to_status(&e))?;
        let messages: Vec<inference::Message> = req
            .messages
            .into_iter()
            .map(convert_message)
            .collect::<std::result::Result<_, _>>()?;
        let tools = convert_tools(req.tools)?;
        let core_parameters = convert_core_parameters(req.core_parameters);
        super::overlays::validate_client_lab_controls(admin_authorized, false, &core_parameters)
            .map_err(|(_, msg)| Status::permission_denied(msg))?;
        let cache_salt = (!req.cache_salt.is_empty()).then_some(req.cache_salt);

        model
            .config()
            .contract
            .resolve_core_parameters(&core_parameters)
            .map_err(|e| map_error_to_status(&e))?;

        let mut template_options = serde_json::Map::new();
        set_turn_reasoning_effort(
            &self.state.frontend,
            &mut template_options,
            req.reasoning_effort.as_deref(),
        )
        .map_err(|e| Status::invalid_argument(e.to_string()))?;

        let (
            consumed_tokens,
            prefix,
            prompt_tokens,
            conditioning,
            prefix_boundary_tokens,
            overlay_digest,
        ) = if req.prefill {
            let outcome = run_prefill_anchor(
                &self.state,
                messages.clone(),
                tools.clone(),
                core_parameters.clone(),
                cache_salt.clone(),
                template_options.clone(),
                None,
                crate::cache::PrefixCacheWritePolicy::Default,
                None,
                None,
            )
            .await?;
            let count = outcome.prompt_tokens.len() as u64;
            (
                count,
                outcome.prefix,
                outcome.prompt_tokens,
                outcome.conditioning,
                outcome.prefix_boundary_tokens,
                outcome.overlay_digest,
            )
        } else {
            let validation_req = inference::Request {
                input: inference::Input::Conversation(messages.clone()),
                checkpoint_hints: Vec::new(),
                options: inference::Options {
                    core_parameters: core_parameters.clone(),
                    cache_salt: cache_salt.clone(),
                    template: template_options.clone(),
                    ..Default::default()
                },
                tools: tools.clone(),
                tool_choice: inference::ToolChoice::Auto,
                parallel_tool_calls: true,
                choices: 1,
            };
            validation_req
                .validate()
                .map_err(|e| map_error_to_status(&e))?;
            (
                0,
                None,
                Arc::new(Vec::new()),
                Arc::new(Vec::new()),
                0,
                Default::default(),
            )
        };

        let continuation_id = next_continuation_id(&self.state);
        let saved = self
            .state
            .continuations
            .put(NewContinuation {
                continuation_id,
                parent_continuation_id: None,
                messages,
                tools,
                core_parameters,
                cache_salt,
                overlay_digest,
                template_options,
                consumed_tokens,
                model_id: model.config().model_id.clone(),
                prefix,
                prompt_tokens,
                generated_tokens: Arc::new(Vec::new()),
                conditioning,
                prefix_boundary_tokens,
            })
            .map_err(map_continuation_error_to_status)?;

        Ok(Response::new(continuation_info(&saved)))
    }

    async fn get_continuation(
        &self,
        request: Request<GetContinuationRequest>,
    ) -> std::result::Result<Response<proto::ContinuationInfo>, Status> {
        self.ensure_enabled()?;
        let id = request.into_inner().continuation_id;
        let record = self
            .state
            .continuations
            .get(&id)
            .ok_or_else(|| Status::not_found(format!("continuation {id:?} not found")))?;
        Ok(Response::new(continuation_info(&record)))
    }

    async fn delete_continuation(
        &self,
        request: Request<DeleteContinuationRequest>,
    ) -> std::result::Result<Response<DeleteContinuationResponse>, Status> {
        self.ensure_enabled()?;
        let req = request.into_inner();
        let Some(removed) = self.state.continuations.delete(&req.continuation_id) else {
            return Err(Status::not_found(format!(
                "continuation {:?} not found",
                req.continuation_id
            )));
        };
        let mut evicted_checkpoints = 0u64;
        let mut evicted_pages = 0u64;
        if req.evict_prefix_cache
            && let Ok((model, _)) = self.state.text_runtime()
        {
            let retain_up_to_tokens = if !req.evict_stop_continuation_id.is_empty() {
                self.state
                    .continuations
                    .get(&req.evict_stop_continuation_id)
                    .map(|stop| {
                        common_conditioned_prefix_len(
                            record_tokens(&removed),
                            &removed.conditioning,
                            record_tokens(&stop),
                            &stop.conditioning,
                        )
                    })
            } else if let Some(parent_id) = removed.parent_continuation_id.as_deref() {
                self.state.continuations.get(parent_id).map(|stop| {
                    common_conditioned_prefix_len(
                        record_tokens(&removed),
                        &removed.conditioning,
                        record_tokens(&stop),
                        &stop.conditioning,
                    )
                })
            } else {
                Some(0)
            };
            if let Some(retain_up_to) = retain_up_to_tokens
                && let Ok(history) = build_continuation_prefix_history(
                    model,
                    &removed.core_parameters,
                    removed.cache_salt.as_deref(),
                    removed.overlay_digest,
                    &removed.prompt_tokens,
                    &removed.generated_tokens,
                    &removed.conditioning,
                )
                && history.token_count() > retain_up_to
            {
                let model = Arc::clone(model);
                if let Ok(Ok(report)) = tokio::task::spawn_blocking(move || {
                    model.evict_prefix_branch(vec![history], retain_up_to)
                })
                .await
                {
                    evicted_checkpoints = report.evicted_checkpoints as u64;
                    evicted_pages = report.evicted_pages as u64;
                }
            }
        }
        Ok(Response::new(DeleteContinuationResponse {
            deleted: true,
            evicted_checkpoints,
            evicted_pages,
        }))
    }

    async fn append(
        &self,
        request: Request<Streaming<AppendRequest>>,
    ) -> std::result::Result<Response<AppendResponse>, Status> {
        self.ensure_enabled()?;
        let admin_authorized = super::overlays::is_admin_authorized_grpc(
            &self.state,
            request.extensions(),
            request.metadata(),
        );
        let started = Instant::now();
        let (model, _) = self
            .state
            .text_runtime()
            .map_err(|e| map_error_to_status(&e))?;
        let model_id = model.config().model_id.clone();

        let mut stream = request.into_inner();
        let first = stream
            .next()
            .await
            .ok_or_else(|| Status::invalid_argument("Append stream ended before AppendHeader"))??;
        let header = match first.payload {
            Some(append_request::Payload::Header(header)) => header,
            _ => {
                return Err(Status::invalid_argument(
                    "first Append message must be AppendHeader",
                ));
            }
        };

        let role = convert_role(header.role)?;
        let parent = if header.parent_continuation_id.is_empty() {
            None
        } else {
            let found = self
                .state
                .continuations
                .get(&header.parent_continuation_id)
                .ok_or_else(|| {
                    Status::not_found(format!(
                        "parent continuation {:?} not found",
                        header.parent_continuation_id
                    ))
                })?;
            Some(found)
        };

        let base_messages = parent
            .as_ref()
            .map_or_else(Vec::new, |p| p.messages.clone());
        let (tools, core_parameters, cache_salt) = if let Some(parent_rec) = parent.as_ref() {
            validate_inherited_header(
                parent_rec,
                header.tools,
                header.core_parameters,
                header.cache_salt,
            )
            .map_err(|(code, msg)| match code {
                "invalid_argument" => Status::invalid_argument(msg),
                _ => Status::failed_precondition(msg),
            })?
        } else {
            (
                convert_tools(header.tools)?,
                convert_core_parameters(header.core_parameters),
                (!header.cache_salt.is_empty()).then_some(header.cache_salt),
            )
        };
        super::overlays::validate_client_lab_controls(admin_authorized, false, &core_parameters)
            .map_err(|(_, msg)| Status::permission_denied(msg))?;
        model
            .config()
            .contract
            .resolve_core_parameters(&core_parameters)
            .map_err(|e| map_error_to_status(&e))?;

        let tool_call_id = (!header.tool_call_id.is_empty()).then_some(header.tool_call_id);
        let tool_name = (!header.tool_name.is_empty()).then_some(header.tool_name);
        let is_error = header.is_error;
        let parent_prefix = parent.as_ref().and_then(|p| p.prefix.clone());
        let template_options = if let Some(parent_rec) = parent.as_ref() {
            parent_rec.template_options.clone()
        } else {
            let mut options = serde_json::Map::new();
            request::insert_default_reasoning_effort(&self.state.frontend, &mut options);
            options
        };

        let build_messages = |text: &str| {
            let mut msgs = base_messages.clone();
            let appended = if role == inference::Role::Tool {
                inference::Message {
                    role,
                    parts: vec![inference::Part::ToolResult {
                        id: tool_call_id.clone(),
                        name: tool_name.clone(),
                        content: vec![inference::Part::Text(text.to_owned())],
                        is_error,
                    }],
                    phase: None,
                }
            } else {
                inference::Message {
                    role,
                    parts: vec![inference::Part::Text(text.to_owned())],
                    phase: None,
                }
            };
            msgs.push(appended);
            msgs
        };

        let mut accumulated = String::new();
        let mut last_prompt_tokens: Arc<Vec<u32>> = Arc::new(Vec::new());
        let mut last_conditioning: Arc<Vec<crate::cache::ConditioningEvent>> =
            Arc::new(Vec::new());
        let mut last_prefix_boundary: usize = 0;
        let mut last_reused_tokens: u64 = 0;
        let mut last_prefix = parent_prefix;
        let mut last_overlay_digest = crate::cache::OverlayDigest::default();
        let mut prefilled_once = false;
        let mut dirty = false;
        let append_cache_policy = if header.ephemeral_prefix_cache {
            crate::cache::PrefixCacheWritePolicy::GpuOnly
        } else {
            crate::cache::PrefixCacheWritePolicy::Default
        };
        let append_retain_up_to = parent.as_ref().map_or(0u64, |p| {
            p.prompt_tokens
                .len()
                .saturating_add(p.generated_tokens.len()) as u64
        });
        let mut abort_cleanup = header
            .ephemeral_prefix_cache
            .then(|| BranchAbortCleanup::new(Arc::clone(model), append_retain_up_to));
        let evict_superseded_flush = |prev_tokens: &[u32],
                                      prev_conditioning: &[crate::cache::ConditioningEvent],
                                      prev_overlay_digest: crate::cache::OverlayDigest,
                                      next_tokens: &[u32]| {
            let shared = common_prefix_len(prev_tokens, next_tokens) as u64;
            if let Ok(history) = build_continuation_prefix_history(
                model,
                &core_parameters,
                cache_salt.as_deref(),
                prev_overlay_digest,
                prev_tokens,
                &[],
                prev_conditioning,
            ) && history.token_count() > shared
            {
                let model = Arc::clone(model);
                tokio::task::spawn_blocking(move || {
                    model.evict_prefix_branch_detached(vec![history], shared);
                });
            }
        };

        while let Some(item) = stream.next().await {
            let item = item?;
            match item.payload {
                Some(append_request::Payload::Chunk(chunk)) => {
                    if accumulated.len().saturating_add(chunk.text.len())
                        > self.state.max_body_bytes
                    {
                        return Err(Status::invalid_argument(format!(
                            "Append text exceeds maximum body size ({} bytes)",
                            self.state.max_body_bytes
                        )));
                    }
                    accumulated.push_str(&chunk.text);
                    dirty = true;
                    if chunk.flush_prefill {
                        let msgs = build_messages(&accumulated);
                        let outcome = run_prefill_anchor(
                            &self.state,
                            msgs,
                            tools.clone(),
                            core_parameters.clone(),
                            cache_salt.clone(),
                            template_options.clone(),
                            last_prefix.clone(),
                            append_cache_policy,
                            parent.as_deref(),
                            abort_cleanup.as_mut(),
                        )
                        .await?;
                        if header.ephemeral_prefix_cache && prefilled_once {
                            evict_superseded_flush(
                                &last_prompt_tokens,
                                &last_conditioning,
                                last_overlay_digest,
                                &outcome.prompt_tokens,
                            );
                        }
                        last_prompt_tokens = outcome.prompt_tokens;
                        last_conditioning = outcome.conditioning;
                        last_prefix_boundary = outcome.prefix_boundary_tokens;
                        last_reused_tokens = outcome.reused_tokens;
                        last_overlay_digest = outcome.overlay_digest;
                        if outcome.prefix.is_some() {
                            last_prefix = outcome.prefix;
                        }
                        prefilled_once = true;
                        dirty = false;
                    }
                }
                Some(append_request::Payload::Header(_)) => {
                    return Err(Status::invalid_argument(
                        "duplicate AppendHeader in Append stream",
                    ));
                }
                None => {
                    return Err(Status::invalid_argument("empty AppendRequest payload"));
                }
            }
        }

        let final_messages = build_messages(&accumulated);
        if dirty || !prefilled_once {
            let outcome = run_prefill_anchor(
                &self.state,
                final_messages.clone(),
                tools.clone(),
                core_parameters.clone(),
                cache_salt.clone(),
                template_options.clone(),
                last_prefix.clone(),
                append_cache_policy,
                parent.as_deref(),
                abort_cleanup.as_mut(),
            )
            .await?;
            if header.ephemeral_prefix_cache && prefilled_once {
                evict_superseded_flush(
                    &last_prompt_tokens,
                    &last_conditioning,
                    last_overlay_digest,
                    &outcome.prompt_tokens,
                );
            }
            last_prompt_tokens = outcome.prompt_tokens;
            last_conditioning = outcome.conditioning;
            last_prefix_boundary = outcome.prefix_boundary_tokens;
            last_reused_tokens = outcome.reused_tokens;
            last_overlay_digest = outcome.overlay_digest;
            if outcome.prefix.is_some() {
                last_prefix = outcome.prefix;
            }
        }

        let continuation_id = next_continuation_id(&self.state);
        let parent_id = (!header.parent_continuation_id.is_empty())
            .then_some(header.parent_continuation_id);
        let consumed_tokens = last_prompt_tokens.len() as u64;
        let saved = self
            .state
            .continuations
            .put(NewContinuation {
                continuation_id,
                parent_continuation_id: parent_id,
                messages: final_messages,
                tools,
                core_parameters,
                cache_salt,
                overlay_digest: last_overlay_digest,
                template_options,
                consumed_tokens,
                model_id,
                prefix: last_prefix,
                prompt_tokens: last_prompt_tokens,
                generated_tokens: Arc::new(Vec::new()),
                conditioning: last_conditioning,
                prefix_boundary_tokens: last_prefix_boundary,
            })
            .map_err(map_continuation_error_to_status)?;
        if let Some(cleanup) = abort_cleanup.as_mut() {
            cleanup.disarm();
        }

        Ok(Response::new(AppendResponse {
            continuation: Some(continuation_info(&saved)),
            prompt_tokens: consumed_tokens,
            reused_tokens: last_reused_tokens,
            elapsed_ms: started.elapsed().as_millis().min(u128::from(u64::MAX)) as u64,
        }))
    }

    type SessionStream = Pin<
        Box<
            dyn futures_util::Stream<Item = std::result::Result<SessionServerEvent, Status>>
                + Send
                + 'static,
        >,
    >;

    async fn session(
        &self,
        request: Request<Streaming<SessionClientEvent>>,
    ) -> std::result::Result<Response<Self::SessionStream>, Status> {
        self.ensure_enabled()?;
        let _ = self
            .state
            .text_runtime()
            .map_err(|e| map_error_to_status(&e))?;
        let admin_authorized = super::overlays::is_admin_authorized_grpc(
            &self.state,
            request.extensions(),
            request.metadata(),
        );

        let inbound = request.into_inner();
        let state = self.state.clone();
        let (out_tx, out_rx) = mpsc::channel::<std::result::Result<SessionServerEvent, Status>>(
            SESSION_EVENT_BUFFER,
        );

        tokio::spawn(async move {
            run_session_loop(state, admin_authorized, inbound, out_tx).await;
        });

        let stream = async_stream::stream! {
            let mut rx = out_rx;
            while let Some(item) = rx.recv().await {
                yield item;
            }
        };
        Ok(Response::new(Box::pin(stream)))
    }
}

struct TurnOutput {
    event: session_server_event::Event,
    terminal: bool,
}

struct ActiveTurnTask {
    handle: tokio::task::JoinHandle<()>,
    rx: mpsc::Receiver<TurnOutput>,
}

impl ActiveTurnTask {
    async fn cancel(self) {
        self.handle.abort();
        let _ = self.handle.await;
    }

    fn abort(self) {
        self.handle.abort();
    }
}

async fn send_session_event(
    tx: &mpsc::Sender<std::result::Result<SessionServerEvent, Status>>,
    sequence: &mut u64,
    event: session_server_event::Event,
) -> bool {
    *sequence += 1;
    tx.send(Ok(SessionServerEvent {
        sequence: *sequence,
        event: Some(event),
    }))
    .await
    .is_ok()
}

fn make_session_error(
    code: impl Into<String>,
    message: impl Into<String>,
) -> session_server_event::Event {
    session_server_event::Event::Error(SessionError {
        code: code.into(),
        message: message.into(),
    })
}

async fn run_session_loop(
    state: Arc<HttpState>,
    admin_authorized: bool,
    mut inbound: Streaming<SessionClientEvent>,
    out_tx: mpsc::Sender<std::result::Result<SessionServerEvent, Status>>,
) {
    let mut shutdown = state.shutdown_tx.subscribe();
    let mut sequence: u64 = 0;
    let mut active_turn: Option<ActiveTurnTask> = None;

    loop {
        if *shutdown.borrow() {
            if let Some(turn) = active_turn.take() {
                turn.abort();
            }
            break;
        }

        if let Some(turn) = active_turn.as_mut() {
            tokio::select! {
                _ = out_tx.closed() => {
                    if let Some(turn) = active_turn.take() {
                        turn.abort();
                    }
                    break;
                }
                _ = shutdown.changed() => {
                    if *shutdown.borrow() {
                        if let Some(turn) = active_turn.take() {
                            turn.abort();
                        }
                        break;
                    }
                }
                maybe_event = turn.rx.recv() => {
                    match maybe_event {
                        Some(output) => {
                            let terminal = output.terminal;
                            let mut pending_event = Some(output.event);
                            let mut keep_running = true;
                            while let Some(event) = pending_event.take() {
                                tokio::select! {
                                    biased;
                                    _ = shutdown.changed() => {
                                        if *shutdown.borrow() {
                                            if let Some(turn) = active_turn.take() {
                                                turn.abort();
                                            }
                                            keep_running = false;
                                        } else {
                                            pending_event = Some(event);
                                        }
                                    }
                                    maybe_client = inbound.next() => {
                                        match maybe_client {
                                            Some(Ok(msg)) => {
                                                if matches!(
                                                    msg.event,
                                                    Some(session_client_event::Event::Cancel(_))
                                                ) {
                                                    if let Some(turn) = active_turn.take() {
                                                        turn.cancel().await;
                                                    }
                                                    // Drop the backpressured event from the cancelled turn.
                                                    break;
                                                }
                                                if !handle_session_client_event(
                                                    &state,
                                                    admin_authorized,
                                                    msg,
                                                    &out_tx,
                                                    &mut sequence,
                                                    &mut active_turn,
                                                ).await {
                                                    if let Some(turn) = active_turn.take() {
                                                        turn.abort();
                                                    }
                                                    keep_running = false;
                                                    break;
                                                }
                                                pending_event = Some(event);
                                            }
                                            Some(Err(_)) | None => {
                                                if let Some(turn) = active_turn.take() {
                                                    turn.abort();
                                                }
                                                keep_running = false;
                                            }
                                        }
                                    }
                                    permit = out_tx.reserve() => {
                                        match permit {
                                            Ok(permit) => {
                                                sequence = sequence.saturating_add(1);
                                                permit.send(Ok(SessionServerEvent {
                                                    sequence,
                                                    event: Some(event),
                                                }));
                                            }
                                            Err(_) => {
                                                if let Some(turn) = active_turn.take() {
                                                    turn.abort();
                                                }
                                                keep_running = false;
                                            }
                                        }
                                    }
                                }
                            }
                            if !keep_running {
                                break;
                            }
                            if terminal {
                                active_turn = None;
                            }
                        }
                        None => {
                            active_turn = None;
                        }
                    }
                }
                maybe_client = inbound.next() => {
                    match maybe_client {
                        Some(Ok(msg)) => {
                            if !handle_session_client_event(
                                &state,
                                admin_authorized,
                                msg,
                                &out_tx,
                                &mut sequence,
                                &mut active_turn,
                            ).await {
                                if let Some(turn) = active_turn.take() {
                                    turn.abort();
                                }
                                break;
                            }
                        }
                        Some(Err(_)) | None => {
                            if let Some(turn) = active_turn.take() {
                                turn.abort();
                            }
                            break;
                        }
                    }
                }
            }
        } else {
            tokio::select! {
                _ = out_tx.closed() => break,
                _ = shutdown.changed() => {
                    if *shutdown.borrow() {
                        break;
                    }
                }
                maybe_client = inbound.next() => {
                    match maybe_client {
                        Some(Ok(msg)) => {
                            if !handle_session_client_event(
                                &state,
                                admin_authorized,
                                msg,
                                &out_tx,
                                &mut sequence,
                                &mut active_turn,
                            ).await {
                                if let Some(turn) = active_turn.take() {
                                    turn.abort();
                                }
                                break;
                            }
                        }
                        Some(Err(_)) | None => break,
                    }
                }
            }
        }
    }
}

async fn handle_session_client_event(
    state: &Arc<HttpState>,
    admin_authorized: bool,
    msg: SessionClientEvent,
    out_tx: &mpsc::Sender<std::result::Result<SessionServerEvent, Status>>,
    sequence: &mut u64,
    active_turn: &mut Option<ActiveTurnTask>,
) -> bool {
    match msg.event {
        Some(session_client_event::Event::Cancel(_)) => {
            if let Some(turn) = active_turn.take() {
                // Aborting and awaiting the turn task drops the active `Generation` handle and
                // releases its ingress permit before returning control to the session loop.
                turn.cancel().await;
            }
            true
        }
        Some(session_client_event::Event::Start(start)) => {
            if active_turn.is_some() {
                return send_session_event(
                    out_tx,
                    sequence,
                    make_session_error(
                        "failed_precondition",
                        "a turn is already in progress in this session",
                    ),
                )
                .await;
            }
            let (turn_tx, turn_rx) = mpsc::channel(SESSION_EVENT_BUFFER);
            let turn_state = state.clone();
            let handle = tokio::spawn(async move {
                run_session_turn(turn_state, admin_authorized, start, turn_tx).await;
            });
            *active_turn = Some(ActiveTurnTask {
                handle,
                rx: turn_rx,
            });
            true
        }
        None => {
            send_session_event(
                out_tx,
                sequence,
                make_session_error("invalid_argument", "empty SessionClientEvent"),
            )
            .await
        }
    }
}

async fn emit_turn(
    tx: &mpsc::Sender<TurnOutput>,
    event: session_server_event::Event,
    terminal: bool,
) -> bool {
    tx.send(TurnOutput { event, terminal }).await.is_ok()
}

async fn emit_turn_error(
    tx: &mpsc::Sender<TurnOutput>,
    code: impl Into<String>,
    message: impl Into<String>,
    terminal: bool,
) -> bool {
    emit_turn(tx, make_session_error(code, message), terminal).await
}

fn merge_assistant_continuation(
    messages: &mut Vec<inference::Message>,
    assistant: inference::Message,
    continue_final_message: &str,
) {
    if !continue_final_message.is_empty()
        && let Some(last) = messages.last_mut()
        && last.role == inference::Role::Assistant
    {
        for part in assistant.parts {
            match (last.parts.last_mut(), part) {
                (Some(inference::Part::Text(existing)), inference::Part::Text(suffix)) => {
                    existing.push_str(&suffix);
                }
                (
                    Some(inference::Part::Reasoning(existing)),
                    inference::Part::Reasoning(suffix),
                ) => {
                    existing.push_str(&suffix);
                }
                (_, other) => last.parts.push(other),
            }
        }
        return;
    }
    messages.push(assistant);
}

fn assistant_message_from_output(blocks: &[output::Block]) -> Option<inference::Message> {
    let mut parts = Vec::new();
    for block in blocks {
        match block {
            output::Block::Text(text) => parts.push(inference::Part::Text(text.clone())),
            output::Block::Reasoning(text) => parts.push(inference::Part::Reasoning(text.clone())),
            output::Block::Tool {
                id,
                name,
                arguments,
                ..
            } => {
                let parsed = serde_json::from_str::<Value>(arguments)
                    .ok()
                    .filter(Value::is_object)
                    .unwrap_or_else(|| json!({}));
                parts.push(inference::Part::ToolCall {
                    id: Some(id.clone()),
                    name: name.clone(),
                    arguments: parsed,
                    arguments_source: Some(arguments.clone()),
                });
            }
        }
    }
    (!parts.is_empty()).then_some(inference::Message {
        role: inference::Role::Assistant,
        parts,
        phase: None,
    })
}

async fn apply_parsed_events(
    tx: &mpsc::Sender<TurnOutput>,
    turn_id: &str,
    turn_started: Instant,
    tool_choice: &inference::ToolChoice,
    strict_validators: &HashMap<String, crate::grammar::TextGrammar>,
    events: Vec<OutputEvent>,
    response_output: &mut output::ResponseOutput,
    ttft_ms: &mut Option<u64>,
) -> std::result::Result<bool, Error> {
    for event in events {
        let changes = response_output.apply(event, turn_id)?;
        for change in changes {
            match change {
                output::Change::Start(idx) => {
                    if let output::Block::Tool {
                        index, id, name, ..
                    } = &response_output.blocks[idx]
                    {
                        match tool_choice {
                            inference::ToolChoice::None => {
                                return Err(format!(
                                    "model emitted tool {name:?}, but tool_choice is none"
                                )
                                .into());
                            }
                            inference::ToolChoice::Named(selected) if name != selected => {
                                return Err(format!(
                                    "model emitted tool {name:?}, but tool_choice selects {selected:?}"
                                )
                                .into());
                            }
                            inference::ToolChoice::Allowed { tools, .. }
                                if !tools.iter().any(|allowed| allowed == name) =>
                            {
                                return Err(format!(
                                    "model emitted tool {name:?}, which is outside allowed_tools"
                                )
                                .into());
                            }
                            _ => {}
                        }
                        ttft_ms.get_or_insert_with(|| {
                            turn_started.elapsed().as_millis().min(u128::from(u64::MAX)) as u64
                        });
                        if !emit_turn(
                            tx,
                            session_server_event::Event::ToolCallDelta(ToolCallDelta {
                                call_index: *index as u32,
                                id: id.clone(),
                                name: name.clone(),
                                arguments_delta: String::new(),
                                completed: false,
                                arguments_json: String::new(),
                            }),
                            false,
                        )
                        .await
                        {
                            return Ok(false);
                        }
                    }
                }
                output::Change::Delta(idx, delta) => {
                    ttft_ms.get_or_insert_with(|| {
                        turn_started.elapsed().as_millis().min(u128::from(u64::MAX)) as u64
                    });
                    let ev = match &response_output.blocks[idx] {
                        output::Block::Text(_) => {
                            session_server_event::Event::TextDelta(TextDelta { text: delta })
                        }
                        output::Block::Reasoning(_) => {
                            session_server_event::Event::ReasoningDelta(ReasoningDelta {
                                text: delta,
                            })
                        }
                        output::Block::Tool {
                            index, id, name, ..
                        } => session_server_event::Event::ToolCallDelta(ToolCallDelta {
                            call_index: *index as u32,
                            id: id.clone(),
                            name: name.clone(),
                            arguments_delta: delta,
                            completed: false,
                            arguments_json: String::new(),
                        }),
                    };
                    if !emit_turn(tx, ev, false).await {
                        return Ok(false);
                    }
                }
                output::Change::End(idx) => {
                    if response_output.is_abandoned(idx) {
                        response_output.discard_abandoned();
                        continue;
                    }
                    if let output::Block::Tool {
                        index,
                        id,
                        name,
                        arguments,
                        ..
                    } = &response_output.blocks[idx]
                    {
                        if let Some(validator) = strict_validators.get(name) {
                            validator.validate(arguments)?;
                        }
                        if !emit_turn(
                            tx,
                            session_server_event::Event::ToolCallDelta(ToolCallDelta {
                                call_index: *index as u32,
                                id: id.clone(),
                                name: name.clone(),
                                arguments_delta: String::new(),
                                completed: true,
                                arguments_json: arguments.clone(),
                            }),
                            false,
                        )
                        .await
                        {
                            return Ok(false);
                        }
                    }
                }
            }
        }
    }
    Ok(true)
}

/// Sets the template options a turn's `reasoning_effort` resolves to.
///
/// A requested value replaces the core-declared default; the result must satisfy the declared
/// vocabulary when the core carries one.
pub(super) fn set_turn_reasoning_effort(
    frontend: &crate::frontend::Frontend,
    template: &mut serde_json::Map<String, Value>,
    requested: Option<&str>,
) -> crate::Result<()> {
    match requested.filter(|value| !value.is_empty()) {
        Some(requested) => request::apply_reasoning_effort(frontend, template, requested)?,
        None => request::insert_default_reasoning_effort(frontend, template),
    }
    frontend.check_reasoning_effort(template)
}

async fn run_session_turn(
    state: Arc<HttpState>,
    admin_authorized: bool,
    start: StartTurn,
    tx: mpsc::Sender<TurnOutput>,
) {
    let turn_started = Instant::now();
    let (model, grammar) = match state.text_runtime() {
        Ok((model, grammar)) => (model.clone(), grammar.clone()),
        Err(err) => {
            let _ =
                emit_turn_error(&tx, map_error_to_session_code(&err), err.to_string(), true).await;
            return;
        }
    };

    let parent = if start.parent_continuation_id.is_empty() {
        None
    } else {
        match state.continuations.get(&start.parent_continuation_id) {
            Some(found) => Some(found),
            None => {
                let _ = emit_turn_error(
                    &tx,
                    "not_found",
                    format!(
                        "parent continuation {:?} not found",
                        start.parent_continuation_id
                    ),
                    true,
                )
                .await;
                return;
            }
        }
    };

    if start.require_exact_prefix && parent.is_none() {
        let _ = emit_turn_error(
            &tx,
            "invalid_argument",
            "require_exact_prefix requires a parent_continuation_id",
            true,
        )
        .await;
        return;
    }

    let delta_messages_empty = start.delta_messages.is_empty();
    let mut messages = parent
        .as_ref()
        .map_or_else(Vec::new, |p| p.messages.clone());
    for delta in start.delta_messages {
        match convert_message(delta) {
            Ok(msg) => messages.push(msg),
            Err(status) => {
                let _ = emit_turn_error(&tx, "invalid_argument", status.message(), true).await;
                return;
            }
        }
    }
    if messages.is_empty() {
        let _ = emit_turn_error(
            &tx,
            "invalid_argument",
            "StartTurn requires at least one message (via parent continuation or delta_messages)",
            true,
        )
        .await;
        return;
    }

    let tool_choice = match convert_tool_choice(start.tool_choice) {
        Ok(tc) => tc,
        Err(status) => {
            let _ = emit_turn_error(&tx, "invalid_argument", status.message(), true).await;
            return;
        }
    };
    let (tools, core_parameters, cache_salt) = if let Some(parent_rec) = parent.as_ref() {
        match validate_inherited_header(
            parent_rec,
            start.tools,
            start.core_parameters,
            start.cache_salt,
        ) {
            Ok(inherited) => inherited,
            Err((code, msg)) => {
                let _ = emit_turn_error(&tx, code, msg, true).await;
                return;
            }
        }
    } else {
        let tools = match convert_tools(start.tools) {
            Ok(tools) => tools,
            Err(status) => {
                let _ = emit_turn_error(&tx, "invalid_argument", status.message(), true).await;
                return;
            }
        };
        let core_parameters = convert_core_parameters(start.core_parameters);
        if let Err((_, msg)) = super::overlays::validate_client_lab_controls(
            admin_authorized,
            false,
            &core_parameters,
        ) {
            let _ = emit_turn_error(&tx, "permission_denied", msg, true).await;
            return;
        }
        let cache_salt = (!start.cache_salt.is_empty()).then_some(start.cache_salt);
        (tools, core_parameters, cache_salt)
    };
    let stored_tools = tools.clone();

    let constraint = match convert_answer_constraint(start.answer_constraint) {
        Ok(c) => c,
        Err(status) => {
            let _ = emit_turn_error(&tx, "invalid_argument", status.message(), true).await;
            return;
        }
    };

    let mut template = serde_json::Map::new();
    match start.continue_final_message.as_str() {
        "" => {}
        "true" => {
            template.insert("continue_final_message".into(), Value::Bool(true));
        }
        "content" | "reasoning_content" => {
            template.insert(
                "continue_final_message".into(),
                Value::String(start.continue_final_message.clone()),
            );
        }
        other => {
            let _ = emit_turn_error(
                &tx,
                "invalid_argument",
                format!("invalid continue_final_message value {other:?}"),
                true,
            )
            .await;
            return;
        }
    }

    let mut effort_template = serde_json::Map::new();
    if let Err(err) = set_turn_reasoning_effort(
        &state.frontend,
        &mut effort_template,
        start.reasoning_effort.as_deref(),
    ) {
        let _ = emit_turn_error(&tx, "invalid_argument", err.to_string(), true).await;
        return;
    }
    for (key, value) in &effort_template {
        template.insert(key.clone(), value.clone());
    }

    let thinking_budget = match start.thinking_token_budget {
        Some(0) => {
            let _ = emit_turn_error(
                &tx,
                "invalid_argument",
                "thinking_token_budget must be positive",
                true,
            )
            .await;
            return;
        }
        Some(n) => Some(inference::ThinkingBudget::Required(u64::from(n))),
        None => state
            .thinking_token_budget
            .map(|n| inference::ThinkingBudget::Advisory(u64::from(n))),
    };

    let inf_request = inference::Request {
        input: inference::Input::Conversation(messages.clone()),
        checkpoint_hints: Vec::new(),
        options: inference::Options {
            sampling: convert_sampling(start.sampling),
            core_parameters: core_parameters.clone(),
            output_limit: start.max_output_tokens.map(u64::from),
            thinking_budget,
            thinking_loop_guard: Some(state.thinking_loop_guard),
            constraint,
            cache_salt: cache_salt.clone(),
            template,
            ..Default::default()
        },
        tools,
        tool_choice: tool_choice.clone(),
        parallel_tool_calls: start.parallel_tool_calls,
        choices: 1,
    };
    if let Err(err) = inf_request.validate() {
        let _ = emit_turn_error(&tx, map_error_to_session_code(&err), err.to_string(), true).await;
        return;
    }

    let _ingress = match admit_generation_with_wake(&state).await {
        Ok(permit) => permit,
        Err((code, message)) => {
            let _ = emit_turn_error(&tx, map_http_admit_error_to_session_code(code), message, true)
                .await;
            return;
        }
    };
    let _activity = ActivityGuard(&state);

    let frontend_permit = match state.frontend_slots.clone().acquire_owned().await {
        Ok(permit) => permit,
        Err(_) => {
            let _ = emit_turn_error(&tx, "unavailable", "server is shutting down", true).await;
            return;
        }
    };

    let parent_prefix = parent.as_ref().and_then(|p| p.prefix.clone());
    let prep_state = state.clone();
    let prep_model = model.clone();
    let prep_grammar = grammar.clone();
    let prep_result = tokio::task::spawn_blocking(move || {
        let _permit = frontend_permit;
        let strict_validators =
            request::compile_strict_validators_requiring_raw(&prep_grammar, &inf_request)?;
        let prepared = request::prepare_validated_inference_with_prefix(
            &prep_state.frontend,
            prep_state.images.as_deref(),
            &prep_grammar,
            prep_model.config(),
            &inf_request,
            0,
            false,
            prep_model.input_store(),
            parent_prefix.as_deref(),
            true,
        )?;
        Ok::<_, Error>((prepared, strict_validators))
    })
    .await;

    let (mut prepared, strict_validators) = match prep_result {
        Ok(Ok(tuple)) => tuple,
        Ok(Err(err)) => {
            let _ =
                emit_turn_error(&tx, map_error_to_session_code(&err), err.to_string(), true).await;
            return;
        }
        Err(err) => {
            let _ = emit_turn_error(&tx, "internal", format!("frontend task failed: {err}"), true)
                .await;
            return;
        }
    };
    if start.ephemeral_prefix_cache {
        prepared.prompt.cache_write_policy = crate::cache::PrefixCacheWritePolicy::GpuOnly;
    }

    let prompt_tokens = prepared.prompt.tokens.len();
    let parent_prefix_tokens = parent
        .as_ref()
        .map_or(0usize, |p| common_prefix_len(&prepared.prompt.tokens, record_tokens(p)));
    if start.require_exact_prefix {
        let Some(parent_rec) = parent.as_ref() else {
            let _ = emit_turn_error(
                &tx,
                "invalid_argument",
                "require_exact_prefix requires a parent_continuation_id",
                true,
            )
            .await;
            return;
        };
        if parent_rec.prompt_tokens.is_empty() {
            let _ = emit_turn_error(
                &tx,
                "failed_precondition",
                "parent continuation has no anchored token prefix (create with prefill=true or fork from a completed turn)",
                true,
            )
            .await;
            return;
        }
        let required_len = required_parent_prefix_len(parent_rec, delta_messages_empty);
        if parent_prefix_tokens < required_len {
            let _ = emit_turn_error(
                &tx,
                "failed_precondition",
                format!(
                    "exact continuation prefix violated: matched {parent_prefix_tokens} of {required_len} required parent tokens (prompt_tokens={prompt_tokens})"
                ),
                true,
            )
            .await;
            return;
        }
    }

    let turn_prompt_tokens = Arc::new(prepared.prompt.tokens.clone());
    let turn_conditioning = Arc::new(prepared.prompt.conditioning.clone());
    let speculative_grammar_active =
        prepared.prompt.grammar.is_some() && model.has_grammar_delivery();
    let next_prefix = prepared.prefix.map(Arc::new);
    let prefix_boundary_tokens = closed_prefix_boundary(next_prefix.as_deref(), prompt_tokens);
    let output_config = prepared.output;
    let sampling_clamps = prepared.sampling_clamps;
    let turn_id = format!(
        "turn-{:016x}-{}",
        state.run,
        state.ids.fetch_add(1, Ordering::Relaxed)
    );

    let (overlay_digest, overlay_lease) = match state
        .overlays
        .acquire_request_binding(
            model.config(),
            &prepared.prompt.core_parameters,
            &prepared.prompt.untrusted_spans,
        )
    {
        Ok(binding) => binding,
        Err(err) => {
            let _ =
                emit_turn_error(&tx, map_error_to_session_code(&err), err.to_string(), true).await;
            return;
        }
    };
    prepared.prompt.overlay_digest = overlay_digest;
    prepared.prompt.overlay_lease = overlay_lease;

    let mut abort_cleanup = if start.ephemeral_prefix_cache {
        let mut cleanup = BranchAbortCleanup::new(Arc::clone(&model), parent_prefix_tokens as u64);
        if let Ok(history) = build_continuation_prefix_history(
            &model,
            &core_parameters,
            cache_salt.as_deref(),
            overlay_digest,
            &turn_prompt_tokens,
            &[],
            &turn_conditioning,
        ) {
            cleanup.push_history(history);
        }
        Some(cleanup)
    } else {
        None
    };

    let generation = match model.generate(prepared.prompt) {
        Ok(generation) => generation,
        Err(err) => {
            if let Some(cleanup) = abort_cleanup.as_mut() {
                cleanup.disarm();
            }
            let _ =
                emit_turn_error(&tx, map_error_to_session_code(&err), err.to_string(), true).await;
            return;
        }
    };
    let mut turn_guard = GenerationAbortGuard {
        generation,
        cleanup: abort_cleanup,
    };

    if let Err(err) =
        runtime::await_admission(std::slice::from_mut(&mut turn_guard.generation)).await
    {
        let _ = emit_turn_error(&tx, map_error_to_session_code(&err), err.to_string(), true).await;
        return;
    }
    if !sampling_clamps.is_empty() {
        model.metrics().sampling_clamps.record(sampling_clamps);
    }

    let mut decoder = output::Decoder::<OutputPipeline>::new(
        &state.frontend,
        &model.config().eos_token_ids,
        output_config,
    );
    let mut response_output = output::ResponseOutput::default();
    let mut generated_token_ids: Vec<u32> = Vec::new();
    let mut started_emitted = false;
    let mut ttft_ms: Option<u64> = None;

    while let Some(event) = turn_guard.generation.events.recv().await {
        match event {
            runtime::GenerationEvent::Token(token) => {
                generated_token_ids.push(token);
                if let Some(cleanup) = turn_guard.cleanup.as_mut() {
                    cleanup.push_generated_token(token);
                }
                if !started_emitted {
                    started_emitted = true;
                    let reused = turn_guard.generation.take_reused_prompt_tokens().unwrap_or(0);
                    if !emit_turn(
                        &tx,
                        session_server_event::Event::Started(TurnStarted {
                            turn_id: turn_id.clone(),
                            prompt_tokens: prompt_tokens as u64,
                            reused_tokens: reused,
                            speculative_grammar_active,
                            parent_prefix_tokens: parent_prefix_tokens as u64,
                        }),
                        false,
                    )
                    .await
                    {
                        return;
                    }
                }
                match decoder.push(token) {
                    Ok(parsed) => match apply_parsed_events(
                        &tx,
                        &turn_id,
                        turn_started,
                        &tool_choice,
                        &strict_validators,
                        parsed,
                        &mut response_output,
                        &mut ttft_ms,
                    )
                    .await
                    {
                        Ok(true) => {}
                        Ok(false) => return,
                        Err(err) => {
                            let _ = emit_turn_error(
                                &tx,
                                map_error_to_session_code(&err),
                                err.to_string(),
                                true,
                            )
                            .await;
                            return;
                        }
                    },
                    Err(err) => {
                        let _ = emit_turn_error(
                            &tx,
                            map_error_to_session_code(&err),
                            err.to_string(),
                            true,
                        )
                        .await;
                        return;
                    }
                }
            }
            runtime::GenerationEvent::Protocol(pieces) => {
                for piece in &pieces {
                    if let crate::output::Piece::Token(token) = piece {
                        generated_token_ids.push(*token);
                        if let Some(cleanup) = turn_guard.cleanup.as_mut() {
                            cleanup.push_generated_token(*token);
                        }
                    }
                }
                if !started_emitted {
                    started_emitted = true;
                    let reused = turn_guard.generation.take_reused_prompt_tokens().unwrap_or(0);
                    if !emit_turn(
                        &tx,
                        session_server_event::Event::Started(TurnStarted {
                            turn_id: turn_id.clone(),
                            prompt_tokens: prompt_tokens as u64,
                            reused_tokens: reused,
                            speculative_grammar_active,
                            parent_prefix_tokens: parent_prefix_tokens as u64,
                        }),
                        false,
                    )
                    .await
                    {
                        return;
                    }
                }
                match decoder.push_protocol(pieces) {
                    Ok(parsed) => match apply_parsed_events(
                        &tx,
                        &turn_id,
                        turn_started,
                        &tool_choice,
                        &strict_validators,
                        parsed,
                        &mut response_output,
                        &mut ttft_ms,
                    )
                    .await
                    {
                        Ok(true) => {}
                        Ok(false) => return,
                        Err(err) => {
                            let _ = emit_turn_error(
                                &tx,
                                map_error_to_session_code(&err),
                                err.to_string(),
                                true,
                            )
                            .await;
                            return;
                        }
                    },
                    Err(err) => {
                        let _ = emit_turn_error(
                            &tx,
                            map_error_to_session_code(&err),
                            err.to_string(),
                            true,
                        )
                        .await;
                        return;
                    }
                }
            }
            runtime::GenerationEvent::Finished {
                prompt_tokens: final_prompt_tokens,
                generated_tokens,
                reused_prompt_tokens,
                reason,
                termination,
                ..
            } => {
                if !started_emitted
                    && !emit_turn(
                        &tx,
                        session_server_event::Event::Started(TurnStarted {
                            turn_id: turn_id.clone(),
                            prompt_tokens: final_prompt_tokens as u64,
                            reused_tokens: reused_prompt_tokens,
                            speculative_grammar_active,
                            parent_prefix_tokens: parent_prefix_tokens as u64,
                        }),
                        false,
                    )
                    .await
                {
                    return;
                }
                let tail = match decoder.finish(termination) {
                    Ok(events) => events,
                    Err(err) => {
                        let _ = emit_turn_error(
                            &tx,
                            map_error_to_session_code(&err),
                            err.to_string(),
                            true,
                        )
                        .await;
                        return;
                    }
                };
                match apply_parsed_events(
                    &tx,
                    &turn_id,
                    turn_started,
                    &tool_choice,
                    &strict_validators,
                    tail,
                    &mut response_output,
                    &mut ttft_ms,
                )
                .await
                {
                    Ok(true) => {}
                    Ok(false) => return,
                    Err(err) => {
                        let _ = emit_turn_error(
                            &tx,
                            map_error_to_session_code(&err),
                            err.to_string(),
                            true,
                        )
                        .await;
                        return;
                    }
                }
                match response_output.finish(termination) {
                    Ok(changes) => {
                        for change in changes {
                            if let output::Change::End(idx) = change
                                && response_output.is_abandoned(idx)
                            {
                                response_output.discard_abandoned();
                            }
                        }
                    }
                    Err(err) => {
                        let _ = emit_turn_error(
                            &tx,
                            map_error_to_session_code(&err),
                            err.to_string(),
                            true,
                        )
                        .await;
                        return;
                    }
                }
                if termination == Termination::Eos
                    && matches!(
                        tool_choice,
                        inference::ToolChoice::Required
                            | inference::ToolChoice::Named(_)
                            | inference::ToolChoice::Allowed { required: true, .. }
                    )
                    && !response_output.has_tools()
                {
                    let _ = emit_turn_error(
                        &tx,
                        "invalid_argument",
                        "required tool choice was not satisfied: the model did not produce a completed tool call",
                        true,
                    )
                    .await;
                    return;
                }

                let finish_reason = if response_output.has_tools() && termination == Termination::Eos
                {
                    "tool_calls".to_owned()
                } else {
                    reason.to_owned()
                };

                if let Some(assistant) = assistant_message_from_output(&response_output.blocks) {
                    merge_assistant_continuation(
                        &mut messages,
                        assistant,
                        &start.continue_final_message,
                    );
                }

                let continuation_id = next_continuation_id(&state);
                let parent_id = (!start.parent_continuation_id.is_empty())
                    .then_some(start.parent_continuation_id);
                let saved = match state.continuations.put(NewContinuation {
                    continuation_id,
                    parent_continuation_id: parent_id,
                    messages,
                    tools: stored_tools,
                    core_parameters,
                    cache_salt,
                    overlay_digest,
                    template_options: effort_template,
                    consumed_tokens: final_prompt_tokens as u64 + u64::from(generated_tokens),
                    model_id: model.config().model_id.clone(),
                    prefix: next_prefix,
                    prompt_tokens: turn_prompt_tokens,
                    generated_tokens: Arc::new(generated_token_ids),
                    conditioning: turn_conditioning,
                    prefix_boundary_tokens,
                }) {
                    Ok(rec) => rec,
                    Err(err) => {
                        let _ = emit_turn_error(
                            &tx,
                            map_continuation_error_to_session_code(&err),
                            err.to_string(),
                            true,
                        )
                        .await;
                        return;
                    }
                };
                if let Some(cleanup) = turn_guard.cleanup.as_mut() {
                    cleanup.disarm();
                }
                let info = continuation_info(&saved);
                let elapsed_ms =
                    turn_started.elapsed().as_millis().min(u128::from(u64::MAX)) as u64;
                let resolved_ttft_ms = ttft_ms.unwrap_or(elapsed_ms);

                let _ = emit_turn(
                    &tx,
                    session_server_event::Event::Completed(TurnCompleted {
                        continuation: Some(info),
                        finish_reason,
                        prompt_tokens: final_prompt_tokens as u64,
                        reused_tokens: reused_prompt_tokens,
                        output_tokens: u64::from(generated_tokens),
                        ttft_ms: resolved_ttft_ms,
                        elapsed_ms,
                    }),
                    true,
                )
                .await;
                return;
            }
            runtime::GenerationEvent::Error(err)
            | runtime::GenerationEvent::AdmissionRejected(err) => {
                let _ = emit_turn_error(
                    &tx,
                    map_error_to_session_code(&err),
                    err.to_string(),
                    true,
                )
                .await;
                return;
            }
            _ => {}
        }
    }

    let err = turn_guard.generation.failure();
    let _ = emit_turn_error(&tx, map_error_to_session_code(&err), err.to_string(), true).await;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn convert_message_maps_user_and_tool_result_images() {
        let user_msg = ConversationMessage {
            role: proto::Role::User as i32,
            parts: vec![
                proto::MessagePart {
                    part: Some(message_part::Part::Text("Inspect this".into())),
                },
                proto::MessagePart {
                    part: Some(message_part::Part::ImageUrl(
                        "data:image/png;base64,AAAA".into(),
                    )),
                },
            ],
            phase: String::new(),
        };
        let converted_user = convert_message(user_msg).expect("valid user image message");
        assert_eq!(converted_user.role, inference::Role::User);
        assert_eq!(converted_user.parts.len(), 2);
        assert!(matches!(
            &converted_user.parts[1],
            inference::Part::Image(url) if url == "data:image/png;base64,AAAA"
        ));

        let tool_msg = ConversationMessage {
            role: proto::Role::Tool as i32,
            parts: vec![proto::MessagePart {
                part: Some(message_part::Part::ToolResult(proto::ToolResultPart {
                    id: "call-1".into(),
                    name: "explore".into(),
                    content: "Summary: header overlaps".into(),
                    is_error: false,
                    image_urls: vec![
                        "data:image/png;base64,BBBB".into(),
                        "data:image/jpeg;base64,CCCC".into(),
                    ],
                })),
            }],
            phase: String::new(),
        };
        let converted_tool = convert_message(tool_msg).expect("valid tool result with images");
        assert_eq!(converted_tool.role, inference::Role::Tool);
        match &converted_tool.parts[0] {
            inference::Part::ToolResult {
                id,
                name,
                content,
                is_error,
            } => {
                assert_eq!(id.as_deref(), Some("call-1"));
                assert_eq!(name.as_deref(), Some("explore"));
                assert!(!is_error);
                assert_eq!(content.len(), 3);
                assert!(matches!(&content[0], inference::Part::Text(t) if t == "Summary: header overlaps"));
                assert!(matches!(&content[1], inference::Part::Image(u) if u == "data:image/png;base64,BBBB"));
                assert!(matches!(&content[2], inference::Part::Image(u) if u == "data:image/jpeg;base64,CCCC"));
            }
            other => panic!("expected ToolResult part, got {other:?}"),
        }

        // Empty image URLs must be rejected as invalid_argument.
        let bad_tool = ConversationMessage {
            role: proto::Role::Tool as i32,
            parts: vec![proto::MessagePart {
                part: Some(message_part::Part::ToolResult(proto::ToolResultPart {
                    id: "call-2".into(),
                    name: "view_image".into(),
                    content: "ok".into(),
                    is_error: false,
                    image_urls: vec![String::new()],
                })),
            }],
            phase: String::new(),
        };
        assert_eq!(
            convert_message(bad_tool).unwrap_err().code(),
            tonic::Code::InvalidArgument
        );
    }

    #[test]
    fn merge_assistant_continuation_merges_into_trailing_assistant_message() {
        let mut messages = vec![
            inference::Message {
                role: inference::Role::User,
                parts: vec![inference::Part::Text("solve".into())],
                phase: None,
            },
            inference::Message {
                role: inference::Role::Assistant,
                parts: vec![inference::Part::Reasoning("clean plan".into())],
                phase: None,
            },
        ];
        merge_assistant_continuation(
            &mut messages,
            inference::Message {
                role: inference::Role::Assistant,
                parts: vec![inference::Part::Text("answer".into())],
                phase: None,
            },
            "content",
        );
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[1].role, inference::Role::Assistant);
        assert_eq!(messages[1].parts.len(), 2);
        assert!(matches!(&messages[1].parts[0], inference::Part::Reasoning(r) if r == "clean plan"));
        assert!(matches!(&messages[1].parts[1], inference::Part::Text(t) if t == "answer"));

        // Continuing text concatenates directly into the trailing Text part.
        merge_assistant_continuation(
            &mut messages,
            inference::Message {
                role: inference::Role::Assistant,
                parts: vec![inference::Part::Text(" suffix".into())],
                phase: None,
            },
            "true",
        );
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[1].parts.len(), 2);
        assert!(matches!(&messages[1].parts[1], inference::Part::Text(t) if t == "answer suffix"));

        // Empty continue_final_message keeps normal append semantics.
        merge_assistant_continuation(
            &mut messages,
            inference::Message {
                role: inference::Role::Assistant,
                parts: vec![inference::Part::Text("next".into())],
                phase: None,
            },
            "",
        );
        assert_eq!(messages.len(), 3);
    }

    #[test]
    fn common_conditioned_prefix_len_caps_at_first_differing_conditioning_event() {
        use crate::cache::ConditioningEvent;

        let tokens = [1u32, 2, 3, 4, 5, 6, 7, 8];
        let img_a = ConditioningEvent {
            position: 3,
            identity: [0xAA; 32],
        };
        let img_b = ConditioningEvent {
            position: 3,
            identity: [0xBB; 32],
        };
        let img_late = ConditioningEvent {
            position: 6,
            identity: [0xCC; 32],
        };

        // Identical tokens and events keep full shared length.
        assert_eq!(
            common_conditioned_prefix_len(&tokens, &[img_a], &tokens, &[img_a]),
            8
        );
        // Different conditioning digest at identical token position caps at that position.
        assert_eq!(
            common_conditioned_prefix_len(&tokens, &[img_a], &tokens, &[img_b]),
            3
        );
        // Missing/extra conditioning event at position p caps at p.
        assert_eq!(
            common_conditioned_prefix_len(&tokens, &[img_a, img_late], &tokens, &[img_a]),
            6
        );
        assert_eq!(
            common_conditioned_prefix_len(&tokens, &[img_a], &tokens, &[img_a, img_late]),
            6
        );
        // Events at or beyond token divergence do not further shrink the prefix.
        let tokens_short = [1u32, 2, 3, 4, 5, 99];
        assert_eq!(
            common_conditioned_prefix_len(&tokens, &[img_a, img_late], &tokens_short, &[img_a]),
            5
        );
    }

    async fn spawn_grpc_test_server(
        state: Arc<HttpState>,
    ) -> (std::net::SocketAddr, tokio::task::JoinHandle<()>) {
        let app = crate::server::router(state, &[], 1024 * 1024);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (addr, server)
    }

    async fn grpc_client(
        addr: std::net::SocketAddr,
    ) -> proto::continuation_service_client::ContinuationServiceClient<
        tonic::transport::Channel,
    > {
        let channel = tonic::transport::Endpoint::from_shared(format!("http://{addr}"))
            .unwrap()
            .connect()
            .await
            .unwrap();
        proto::continuation_service_client::ContinuationServiceClient::new(channel)
    }

    fn assert_model_alias_grpc_disabled(err: Status) {
        assert_eq!(err.code(), tonic::Code::PermissionDenied);
        assert_eq!(err.message(), MODEL_ALIAS_GRPC_DISABLED);
    }

    #[tokio::test]
    async fn model_aliases_fail_closed_on_all_grpc_continuation_rpcs() {
        let aliases = vec![
            crate::server::parse_model_alias("stock-only=steering_scale=0.0").unwrap(),
        ];
        let state = crate::server::runtime::grpc_alias_test_state(&aliases);
        assert!(state.aliases.read().unwrap().is_configured());
        let (addr, server) = spawn_grpc_test_server(state).await;
        let mut client = grpc_client(addr).await;

        assert_model_alias_grpc_disabled(
            client
                .get_capabilities(GetCapabilitiesRequest {})
                .await
                .unwrap_err(),
        );
        assert_model_alias_grpc_disabled(
            client
                .create_continuation(CreateContinuationRequest {
                    messages: Vec::new(),
                    tools: Vec::new(),
                    core_parameters: std::collections::HashMap::new(),
                    cache_salt: String::new(),
                    prefill: true,
                    reasoning_effort: None,
                })
                .await
                .unwrap_err(),
        );
        assert_model_alias_grpc_disabled(
            client
                .get_continuation(GetContinuationRequest {
                    continuation_id: "missing".into(),
                })
                .await
                .unwrap_err(),
        );
        assert_model_alias_grpc_disabled(
            client
                .delete_continuation(DeleteContinuationRequest {
                    continuation_id: "missing".into(),
                    evict_prefix_cache: false,
                    evict_stop_continuation_id: String::new(),
                })
                .await
                .unwrap_err(),
        );
        assert_model_alias_grpc_disabled(
            client
                .append(futures_util::stream::empty::<AppendRequest>())
                .await
                .unwrap_err(),
        );
        assert_model_alias_grpc_disabled(
            client
                .session(futures_util::stream::empty::<SessionClientEvent>())
                .await
                .unwrap_err(),
        );

        drop(client);
        server.abort();
        let _ = server.await;
    }

    #[tokio::test]
    async fn grpc_capabilities_report_core_parameters_without_model_aliases() {
        let state = crate::server::runtime::grpc_alias_test_state(&[]);
        assert!(!state.aliases.read().unwrap().is_configured());
        let (addr, server) = spawn_grpc_test_server(state).await;
        let mut client = grpc_client(addr).await;

        let caps = client
            .get_capabilities(GetCapabilitiesRequest {})
            .await
            .unwrap()
            .into_inner();
        assert_eq!(caps.model_id, "qwen-worker-phases");
        assert!(caps.served_names.contains(&"qwen-worker-phases".to_owned()));
        assert_eq!(caps.max_model_len, 128);
        assert_eq!(caps.max_concurrency, 4);
        assert_eq!(caps.core_parameters.len(), 1);
        let steering = &caps.core_parameters[0];
        assert_eq!(steering.name, "steering_scale");
        assert_eq!(steering.default_value, 0.0);
        assert_eq!(steering.min_value, 0.0);
        assert_eq!(steering.max_value, 2.0);

        drop(client);
        server.abort();
        let _ = server.await;
    }
}
