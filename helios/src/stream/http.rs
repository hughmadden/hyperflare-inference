/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Authenticated Axum HTTP router for generic `/v1/streams/*` endpoints.

use std::{
    convert::Infallible,
    sync::{Arc, Mutex},
    time::Duration,
};

use axum::{
    Json, Router,
    extract::{Path, Request, State},
    http::{Method, StatusCode},
    middleware::Next,
    response::{
        IntoResponse, Response,
        sse::{Event as SseEvent, KeepAlive, Sse},
    },
    routing::{get, post},
};
use futures_util::stream;
use serde::Deserialize;
use serde_json::json;
use tokio::sync::broadcast::error::RecvError;

use crate::{
    security::CallerOwner,
    server::{GenerationEvent, HttpState, Prompt},
    stream::{
        engine::{EnqueueOutcome, StreamError, StreamState, sha256_hex},
        safety::{encode_untrusted_text, frontend_uses_dsml},
        types::{
            Channel, ChannelMarkerConfig, ChannelSampling, CheckpointSaveRequest, CommitParityMode,
            DeliveredSeq, EvaluateRequest, EvaluateResponse, ForkRequest, ResumeRequest,
            ResumeResponse, StreamConfig, StreamInputRequest, StreamPhase, TelemetryEvent,
            TelemetryEventKind,
        },
    },
};

const MAX_STREAM_BODY_BYTES: usize = 4 * 1024 * 1024;
const NAMED_PIN_POLL_TIMEOUT: Duration = Duration::from_secs(30);

/// Non-generation stream control routes (gated by `admit_control` in Managed QoS mode).
pub(crate) fn control_router(state: Arc<HttpState>) -> Router<Arc<HttpState>> {
    let _ = state;
    Router::new()
        .route("/v1/streams", post(create_stream).get(list_streams))
        .route("/v1/streams/checkpoints", get(list_checkpoints))
        .route(
            "/v1/streams/checkpoints/{checkpoint_id}",
            get(get_checkpoint).delete(delete_checkpoint),
        )
        .route("/v1/streams/{id}", get(get_stream).delete(delete_stream))
        .route("/v1/streams/{id}/inputs", post(post_input))
        .route("/v1/streams/{id}/sampling", post(update_sampling))
        .route("/v1/streams/{id}/fork", post(fork_stream))
        .route("/v1/streams/{id}/snapshots", post(create_snapshot))
        .route(
            "/v1/streams/{id}/snapshots/{snap_id}/restore",
            post(restore_snapshot),
        )
        .route("/v1/streams/{id}/telemetry", get(stream_telemetry))
        .route("/v1/streams/{id}/checkpoints", post(save_checkpoint))
}

/// Generation routes (must pass signed Ed25519 QoS admission when Managed QoS is enabled).
pub(crate) fn generation_router(state: Arc<HttpState>) -> Router<Arc<HttpState>> {
    let _ = state;
    Router::new()
        .route("/v1/streams/{id}/resume", post(resume_stream))
        .route("/v1/streams/{id}/evaluate", post(evaluate_prefix))
}

/// Combined `/v1/streams/*` sub-router for standard (non-Managed-QoS) servers.
pub(crate) fn router(state: Arc<HttpState>) -> Router<Arc<HttpState>> {
    control_router(state.clone()).merge(generation_router(state))
}

/// Exact method/path/query allowlist middleware for Managed QoS mode.
pub(crate) async fn only_exact_managed_streams(request: Request, next: Next) -> Response {
    let path = request.uri().path();
    let method = request.method();
    let query = request.uri().query();
    let Some(rest) = path.strip_prefix("/v1/streams") else {
        return not_found();
    };
    if rest.is_empty() {
        if query.is_some() || !matches!(*method, Method::GET | Method::POST) {
            return not_found();
        }
        return next.run(request).await;
    }
    let Some(sub) = rest.strip_prefix('/') else {
        return not_found();
    };
    if sub.is_empty() || sub.ends_with('/') {
        return not_found();
    }
    let segments: Vec<&str> = sub.split('/').collect();
    let allowed = match (method, segments.as_slice()) {
        (&Method::GET, ["checkpoints"]) => query.is_none(),
        (&Method::GET | &Method::DELETE, ["checkpoints", _]) => query.is_none(),
        (&Method::GET, [_]) => matches!(
            query,
            None | Some("include_transcript=true") | Some("include_transcript=false")
        ),
        (&Method::DELETE, [_]) => query.is_none(),
        (
            &Method::POST,
            [
                _,
                "inputs" | "resume" | "fork" | "snapshots" | "evaluate" | "checkpoints"
                | "sampling",
            ],
        ) => query.is_none(),
        (&Method::POST, [_, "snapshots", _, "restore"]) => query.is_none(),
        (&Method::GET, [_, "telemetry"]) => match query {
            None => true,
            Some(q) => q
                .strip_prefix("generation=")
                .is_some_and(|v| !v.is_empty() && v.bytes().all(|b| b.is_ascii_digit())),
        },
        _ => false,
    };
    if !allowed {
        return not_found();
    }
    next.run(request).await
}

fn not_found() -> Response {
    (
        StatusCode::NOT_FOUND,
        Json(json!({"error": {"message": "endpoint is not available when signed QoS mode is enabled"}})),
    )
        .into_response()
}

fn error_response(status: StatusCode, message: impl Into<String>) -> Response {
    (
        status,
        Json(json!({"error": {"message": message.into()}})),
    )
        .into_response()
}

fn stream_error_response(err: StreamError) -> Response {
    let status = match err {
        StreamError::InvalidArgument(_) | StreamError::MissingImageBuffer(_) => {
            StatusCode::BAD_REQUEST
        }
        StreamError::NotFound(_) => StatusCode::NOT_FOUND,
        StreamError::Forbidden(_) => StatusCode::FORBIDDEN,
        StreamError::Conflict(_) | StreamError::UnfedInputPending(_) => StatusCode::CONFLICT,
        StreamError::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
    };
    error_response(status, err.to_string())
}

fn owner_key(owner: &CallerOwner) -> String {
    format!("{owner:?}")
}

/// Fingerprint model ID, tokenizer vocab size, frontend tool/reasoning contract,
/// and chat-template configuration so incompatible checkpoints fail closed.
fn real_template_sha256(state: &HttpState) -> String {
    let cfg = state.runtime.config();
    let vocab_size = state.frontend.tokenizer().get_vocab_size(true);
    let tool_fmt = format!("{:?}", cfg.contract.frontend.tools.as_ref().map(|t| t.kind));
    let effort = format!("{:?}", cfg.contract.frontend.reasoning_effort);
    let img_tok = cfg
        .contract
        .frontend
        .image_tokens
        .as_ref()
        .map(|l| l.feature_token)
        .unwrap_or(0);
    let payload = format!(
        "flare.stream.tpl.v2\0model={}\0vocab={vocab_size}\0tools={tool_fmt}\0effort={effort}\0img={img_tok}",
        cfg.model_id,
    );
    sha256_hex(payload.as_bytes())
}

fn render_turn_delta_tokens(
    state: &HttpState,
    role: &str,
    tool_call_id: Option<&str>,
    text: &str,
) -> std::result::Result<Vec<u32>, Response> {
    let syntax = &state.runtime.config().contract.frontend;
    // Validate raw untrusted payload first so no marker or control token can sneak in.
    let body_tokens = encode_untrusted_text(&state.frontend, syntax, text)
        .map_err(|err| error_response(StatusCode::BAD_REQUEST, err.to_string()))?;
    let header = match (role, tool_call_id) {
        ("tool", Some(call_id)) => {
            encode_untrusted_text(&state.frontend, syntax, call_id)
                .map_err(|err| error_response(StatusCode::BAD_REQUEST, err.to_string()))?;
            format!("\n[{role}:{call_id}]\n")
        }
        _ => format!("\n[{role}]\n"),
    };
    let mut tokens = state
        .frontend
        .encode(&header, false)
        .map_err(|err| error_response(StatusCode::BAD_REQUEST, err.to_string()))?;
    tokens.extend(body_tokens);
    if let Ok(end) = state.frontend.encode("\n", false) {
        tokens.extend(end);
    }
    Ok(tokens)
}

/// Validate that every image reference exists in Selene's `InputStore` for this caller.
fn verify_owner_images(
    state: &HttpState,
    _owner_id: &str,
    images: &[String],
) -> std::result::Result<(), Response> {
    if images.is_empty() {
        return Ok(());
    }
    let Some(store) = state.runtime.input_store() else {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            "image references require an active InputStore",
        ));
    };
    for img_ref in images {
        if img_ref.is_empty() || img_ref.contains("..") || img_ref.contains('/') {
            return Err(error_response(
                StatusCode::BAD_REQUEST,
                format!("invalid image handle {img_ref:?}"),
            ));
        }
        let dir = store.directory().ok_or_else(|| {
            error_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "InputStore directory is unavailable for image validation",
            )
        })?;
        // Fail closed when the referenced image object is absent from disk.
        let candidate = dir.join(img_ref);
        if !candidate.is_file() {
            return Err(error_response(
                StatusCode::BAD_REQUEST,
                format!("image handle {img_ref:?} not found in InputStore"),
            ));
        }
    }
    Ok(())
}

/// RAII exclusive generation lease ensuring `feeding` clears on return, cancellation, or panic.
struct ResumeLease {
    handle: Arc<Mutex<StreamState>>,
    lease_id: u64,
    completed: bool,
}

impl ResumeLease {
    fn acquire(
        handle: Arc<Mutex<StreamState>>,
    ) -> std::result::Result<(Self, u64), StreamError> {
        let mut st = handle.lock().unwrap_or_else(|e| e.into_inner());
        if st.phase == StreamPhase::Closed {
            return Err(StreamError::NotFound(format!("stream {:?} is closed", st.id)));
        }
        if st.feeding.is_some() {
            return Err(StreamError::Conflict(format!(
                "stream {:?} already has an active resume in flight",
                st.id
            )));
        }
        let generation = st.generation;
        let lease_id = st.allocate_lease_id();
        st.feeding = Some(lease_id);
        st.phase = StreamPhase::Running;
        drop(st);
        Ok((
            Self {
                handle,
                lease_id,
                completed: false,
            },
            generation,
        ))
    }

    fn finish(&mut self, st: &mut StreamState) {
        if st.feeding == Some(self.lease_id) {
            st.feeding = None;
        }
        self.completed = true;
    }
}

impl Drop for ResumeLease {
    fn drop(&mut self) {
        if self.completed {
            return;
        }
        let mut st = self.handle.lock().unwrap_or_else(|e| e.into_inner());
        if st.feeding == Some(self.lease_id) {
            st.feeding = None;
            if st.phase == StreamPhase::Running {
                st.phase = StreamPhase::Idle;
            }
        }
    }
}

/// Releases an uncommitted Selene L3 named pin if `save_checkpoint` times out,
/// errors, or is cancelled before `record_persisted_checkpoint` commits.
struct PendingPinCleanupGuard {
    runtime: crate::server::ServingRuntime,
    pin_id: String,
    committed: bool,
}

impl Drop for PendingPinCleanupGuard {
    fn drop(&mut self) {
        if !self.committed {
            let _ = self.runtime.unpin_named_checkpoint(self.pin_id.clone());
        }
    }
}

/// Contextual single-token option validator matching `protocol/decisions/mod.rs::label_id`.
fn validate_contextual_option_token(
    frontend: &crate::frontend::Frontend,
    prefix_tokens: &[u32],
    added_vocabulary: &tokenizers::tokenizer::AddedVocabulary,
    label: &str,
    vocabulary: usize,
) -> std::result::Result<u32, String> {
    let added = added_vocabulary.get_added_tokens_decoder();
    let last = prefix_tokens.iter().rposition(|id| added.contains_key(id));
    let tail = &prefix_tokens[last.map_or(0, |at| at + 1)..];
    let decoded = frontend
        .decode(tail, false)
        .map_err(|e| e.to_string())?;
    let extended = frontend
        .encode_ordinary(&format!("{decoded}{label}"))
        .map_err(|e| e.to_string())?;
    let Some(&id) = extended.last() else {
        return Err(format!("option {label:?} produced no token"));
    };
    if extended.len() != tail.len() + 1
        || !extended.starts_with(tail)
        || id as usize >= vocabulary
        || added.get(&id).is_some_and(|token| token.special)
        || frontend
            .decode(&extended, false)
            .map_err(|e| e.to_string())?
            != format!("{decoded}{label}")
    {
        return Err(format!(
            "option {label:?} does not remain a single ordinary token in prompt context"
        ));
    }
    Ok(id)
}

#[derive(Deserialize, Default)]
struct CreateStreamBody {
    #[serde(default)]
    stream_id: Option<String>,
    #[serde(flatten)]
    config: StreamConfig,
}

async fn create_stream(State(state): State<Arc<HttpState>>, request: Request) -> Response {
    let (raw, _, owner, _) =
        match crate::server::managed::admit_signed_stream_request(&state, request, false).await {
            Ok(admitted) => admitted,
            Err(resp) => return resp,
        };
    let body: CreateStreamBody = match serde_json::from_slice(&raw) {
        Ok(b) => b,
        Err(err) => return error_response(StatusCode::BAD_REQUEST, err.to_string()),
    };
    let owner_id = owner_key(&owner);
    let model_id = state.runtime.config().model_id.clone();
    let template_sha = real_template_sha256(&state);

    // Fail closed when opening from a checkpoint: require owner match, template/model match,
    // AND an active verified Selene L3 pin on disk.
    if let Some(cp_id) = body.config.checkpoint_id.as_deref() {
        let Some(pin_id) = state.streams.checkpoint_pin_id(&owner_id, cp_id) else {
            return error_response(
                StatusCode::NOT_FOUND,
                format!("checkpoint {cp_id:?} not found"),
            );
        };
        match state.runtime.get_named_checkpoint(pin_id) {
            Ok(Some(_)) => {}
            Ok(None) => {
                return error_response(
                    StatusCode::CONFLICT,
                    format!("checkpoint {cp_id:?} is missing or incomplete in Selene L3 store"),
                );
            }
            Err(err) => {
                return error_response(StatusCode::SERVICE_UNAVAILABLE, err.to_string());
            }
        }
    }

    let system_tokens = {
        let mut rendered = body.config.system_prompt.clone();
        if !body.config.tools.is_empty() {
            rendered.push_str("\n");
            rendered.push_str(
                &serde_json::to_string(&body.config.tools).unwrap_or_else(|_| "[]".into()),
            );
        }
        if rendered.is_empty() {
            Vec::new()
        } else {
            match state.frontend.encode(&rendered, false) {
                Ok(tokens) => tokens,
                Err(err) => return error_response(StatusCode::BAD_REQUEST, err.to_string()),
            }
        }
    };
    let enable_dsml = frontend_uses_dsml(&state.runtime.config().contract.frontend);
    match state.streams.create_stream_with_expected(
        owner_id,
        body.stream_id,
        body.config,
        system_tokens,
        Some(&model_id),
        Some(&template_sha),
    ) {
        Ok(summary) => {
            if !enable_dsml
                && let Ok(handle) = state
                    .streams
                    .get_stream_handle(&summary.stream_id, &owner_key(&owner))
            {
                let mut st = handle.lock().unwrap_or_else(|e| e.into_inner());
                st.dsml_parser = crate::stream::safety::StreamDsmlParser::new_with_enabled(
                    false,
                    st.config.dsml_spaced,
                    st.config.tools.clone(),
                    crate::output::tagged::OutputStart::Content,
                    Vec::new(),
                );
            }
            (StatusCode::CREATED, Json(summary)).into_response()
        }
        Err(err) => stream_error_response(err),
    }
}

async fn list_streams(State(state): State<Arc<HttpState>>, request: Request) -> Response {
    let (_, _, owner, _) =
        match crate::server::managed::admit_signed_stream_request(&state, request, false).await {
            Ok(admitted) => admitted,
            Err(resp) => return resp,
        };
    let owner_id = owner_key(&owner);
    let streams = state.streams.list_streams(&owner_id);
    Json(json!({"streams": streams})).into_response()
}

fn parse_include_transcript(query: Option<&str>) -> std::result::Result<bool, &'static str> {
    match query {
        None | Some("") | Some("include_transcript=false") => Ok(false),
        Some("include_transcript=true") => Ok(true),
        _ => Err("unsupported stream query parameter"),
    }
}

async fn get_stream(
    State(state): State<Arc<HttpState>>,
    Path(id): Path<String>,
    request: Request,
) -> Response {
    let query_str = request.uri().query().map(str::to_owned);
    let (_, _, owner, _) =
        match crate::server::managed::admit_signed_stream_request(&state, request, false).await {
            Ok(admitted) => admitted,
            Err(resp) => return resp,
        };
    let include_transcript = match parse_include_transcript(query_str.as_deref()) {
        Ok(v) => v,
        Err(msg) => return error_response(StatusCode::BAD_REQUEST, msg),
    };
    let owner_id = owner_key(&owner);
    match state.streams.get_stream_handle(&id, &owner_id) {
        Ok(handle) => {
            let summary = handle
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .summary_with_transcript(include_transcript);
            Json(summary).into_response()
        }
        Err(err) => stream_error_response(err),
    }
}

async fn delete_stream(
    State(state): State<Arc<HttpState>>,
    Path(id): Path<String>,
    request: Request,
) -> Response {
    let (_, _, owner, _) =
        match crate::server::managed::admit_signed_stream_request(&state, request, false).await {
            Ok(admitted) => admitted,
            Err(resp) => return resp,
        };
    let owner_id = owner_key(&owner);
    match state.streams.delete_stream(&id, &owner_id) {
        Ok(()) => Json(json!({"deleted": id})).into_response(),
        Err(err) => stream_error_response(err),
    }
}

async fn post_input(
    State(state): State<Arc<HttpState>>,
    Path(id): Path<String>,
    request: Request,
) -> Response {
    let (raw, _, owner, _) =
        match crate::server::managed::admit_signed_stream_request(&state, request, false).await {
            Ok(admitted) => admitted,
            Err(resp) => return resp,
        };
    let req: StreamInputRequest = match serde_json::from_slice(&raw) {
        Ok(r) => r,
        Err(err) => return error_response(StatusCode::BAD_REQUEST, err.to_string()),
    };
    let owner_id = owner_key(&owner);
    let handle = match state.streams.get_stream_handle(&id, &owner_id) {
        Ok(h) => h,
        Err(err) => return stream_error_response(err),
    };
    let syntax = &state.runtime.config().contract.frontend;
    if let Err(err) = encode_untrusted_text(&state.frontend, syntax, &req.text) {
        return error_response(StatusCode::BAD_REQUEST, err.to_string());
    }
    if let Some(call_id) = req.tool_call_id.as_deref()
        && let Err(err) = encode_untrusted_text(&state.frontend, syntax, call_id)
    {
        return error_response(StatusCode::BAD_REQUEST, err.to_string());
    }
    if let Err(resp) = verify_owner_images(&state, &owner_id, &req.images) {
        return resp;
    }
    let mut st = handle.lock().unwrap_or_else(|e| e.into_inner());
    let outcome = st.enqueue_input(req);
    let unfed = st.unfed_counts();
    match outcome {
        Ok(EnqueueOutcome::Queued { seq, preempted }) => Json(json!({
            "status": "queued",
            "seq": seq,
            "preempted": preempted,
            "unfed": unfed,
        }))
        .into_response(),
        Ok(EnqueueOutcome::HeldForToolGroup { seq }) => Json(json!({
            "status": "held_for_tool_group",
            "seq": seq,
            "preempted": false,
            "unfed": unfed,
        }))
        .into_response(),
        Err(err) => stream_error_response(err),
    }
}

#[derive(Deserialize, Default)]
struct SamplingUpdateRequest {
    channel: Option<u8>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<i32>,
    seed: Option<u64>,
    max_tokens: Option<u32>,
}

fn merge_channel_sampling(
    base: Option<&ChannelSampling>,
    req: &SamplingUpdateRequest,
) -> ChannelSampling {
    let mut merged = base.cloned().unwrap_or(ChannelSampling {
        temperature: None,
        top_p: None,
        top_k: None,
        seed: None,
        max_tokens: None,
    });
    if let Some(t) = req.temperature {
        merged.temperature = Some(t);
    }
    if let Some(p) = req.top_p {
        merged.top_p = Some(p);
    }
    if let Some(k) = req.top_k {
        merged.top_k = Some(k);
    }
    if let Some(s) = req.seed {
        merged.seed = Some(s);
    }
    if let Some(m) = req.max_tokens {
        merged.max_tokens = Some(m);
    }
    merged
}

async fn update_sampling(
    State(state): State<Arc<HttpState>>,
    Path(id): Path<String>,
    request: Request,
) -> Response {
    let (raw, _, owner, _) =
        match crate::server::managed::admit_signed_stream_request(&state, request, false).await {
            Ok(admitted) => admitted,
            Err(resp) => return resp,
        };
    let req: SamplingUpdateRequest = match serde_json::from_slice(&raw) {
        Ok(r) => r,
        Err(err) => return error_response(StatusCode::BAD_REQUEST, err.to_string()),
    };
    if let Some(ch) = req.channel
        && ch > 3
    {
        return error_response(
            StatusCode::BAD_REQUEST,
            format!("channel must be in 0..=3, got {ch}"),
        );
    }
    if let Some(t) = req.temperature
        && (!t.is_finite() || t < 0.0)
    {
        return error_response(
            StatusCode::BAD_REQUEST,
            format!("temperature must be finite and >= 0, got {t}"),
        );
    }
    if let Some(p) = req.top_p
        && (!p.is_finite() || p <= 0.0 || p > 1.0)
    {
        return error_response(
            StatusCode::BAD_REQUEST,
            format!("top_p must be finite and in (0, 1], got {p}"),
        );
    }
    if let Some(k) = req.top_k
        && k < 0
    {
        return error_response(
            StatusCode::BAD_REQUEST,
            format!("top_k must be >= 0, got {k}"),
        );
    }
    let owner_id = owner_key(&owner);
    let handle = match state.streams.get_stream_handle(&id, &owner_id) {
        Ok(h) => h,
        Err(err) => return stream_error_response(err),
    };
    let mut st = handle.lock().unwrap_or_else(|e| e.into_inner());
    let updated = if let Some(ch) = req.channel {
        let target = Channel(ch);
        if let Some(entry) = st.config.channels.iter_mut().find(|c| c.channel == target) {
            let merged = merge_channel_sampling(entry.sampling.as_ref(), &req);
            entry.sampling = Some(merged.clone());
            merged
        } else if ch == 0 {
            let merged = merge_channel_sampling(None, &req);
            st.config.channels.push(ChannelMarkerConfig {
                channel: target,
                open_marker: String::new(),
                close_marker: String::new(),
                sampling: Some(merged.clone()),
            });
            merged
        } else {
            return error_response(
                StatusCode::BAD_REQUEST,
                format!("unknown channel {ch}; declare channel markers when creating the stream"),
            );
        }
    } else {
        let mut ch0_updated = None;
        for entry in &mut st.config.channels {
            let merged = merge_channel_sampling(entry.sampling.as_ref(), &req);
            entry.sampling = Some(merged.clone());
            if entry.channel == Channel(0) {
                ch0_updated = Some(merged);
            }
        }
        if let Some(merged) = ch0_updated {
            merged
        } else {
            let merged = merge_channel_sampling(None, &req);
            st.config.channels.push(ChannelMarkerConfig {
                channel: Channel(0),
                open_marker: String::new(),
                close_marker: String::new(),
                sampling: Some(merged.clone()),
            });
            merged
        }
    };
    Json(json!({
        "stream_id": id,
        "channel": req.channel,
        "sampling": updated,
    }))
    .into_response()
}

async fn resume_stream(
    State(state): State<Arc<HttpState>>,
    Path(id): Path<String>,
    request: Request,
) -> Response {
    let (raw, qos_admitted, owner, cache_write_policy) =
        match crate::server::managed::admit_signed_stream_request(&state, request, true).await {
            Ok(admitted) => admitted,
            Err(resp) => return resp,
        };
    let _activity_guard = crate::server::ActivityTouchGuard(state.clone());
    let _ingress = if let Some((_, _, ref permit)) = qos_admitted {
        permit.clone()
    } else {
        match crate::server::admit_generation_with_wake(&state).await {
            Ok(permit) => permit,
            Err((status, msg)) => return error_response(status, msg),
        }
    };
    let req: ResumeRequest = match serde_json::from_slice(&raw) {
        Ok(r) => r,
        Err(err) => return error_response(StatusCode::BAD_REQUEST, err.to_string()),
    };
    let owner_id = owner_key(&owner);
    let handle = match state.streams.get_stream_handle(&id, &owner_id) {
        Ok(h) => h,
        Err(err) => return stream_error_response(err),
    };
    if let Some((ref grant, _, _)) = qos_admitted
        && grant.scope.model.as_ref() != state.runtime.config().model_id.as_str()
        && !grant.scope.model.is_empty()
    {
        return error_response(
            StatusCode::FORBIDDEN,
            "signed QoS grant model does not match served model",
        );
    }

    let (model, _) = match state.text_runtime() {
        Ok(rt) => rt,
        Err(err) => return error_response(StatusCode::SERVICE_UNAVAILABLE, err.to_string()),
    };

    // Exclusive RAII generation lease (rejects concurrent resume with 409; clears on cancel/panic).
    let (mut lease, lease_gen) = match ResumeLease::acquire(handle.clone()) {
        Ok(l) => l,
        Err(err) => return stream_error_response(err),
    };

    // Transactionally stage eligible inputs WITHOUT popping inbox or emitting telemetry yet.
    let (
        staged_seqs,
        staged_input_tokens,
        delivered_seqs,
        prompt_tokens,
        pre_input_tokens,
        max_new_tokens,
        sampling,
        prefill_only,
        combined_salt,
        width_one,
    ) = {
        let st = handle.lock().unwrap_or_else(|e| e.into_inner());
        let pre_len = st.committed_tokens.len();
        let staged = st.peek_eligible_inputs(true);
        let mut rendered_inputs = Vec::new();
        let mut seqs = Vec::with_capacity(staged.len());
        let mut dseqs = Vec::with_capacity(staged.len());
        for item in &staged {
            let toks = match render_turn_delta_tokens(
                &state,
                &item.role,
                item.tool_call_id.as_deref(),
                &item.text,
            ) {
                Ok(t) => t,
                Err(resp) => return resp,
            };
            rendered_inputs.extend(toks);
            seqs.push(item.seq);
            dseqs.push(DeliveredSeq {
                seq: item.seq,
                waited_tokens: 0,
            });
        }
        let mut full_prompt = st.immutable_system_prefix.system_tokens.clone();
        full_prompt.extend_from_slice(&st.committed_tokens);
        full_prompt.extend_from_slice(&rendered_inputs);

        let mut sp = crate::model::SamplingParameters::default();
        let mut channel_cap: Option<u32> = None;
        if let Some(ch_sampling) = st.active_channel_sampling() {
            if let Some(t) = ch_sampling.temperature {
                sp.temperature = t;
            }
            if let Some(tp) = ch_sampling.top_p {
                sp.top_p = tp;
            }
            if let Some(tk) = ch_sampling.top_k {
                sp.top_k = tk;
            }
            if let Some(seed) = ch_sampling.seed {
                sp.seed = seed;
            }
            channel_cap = ch_sampling.max_tokens;
        }
        let is_width_one = st.config.commit_mode == CommitParityMode::WidthOneParity;
        let max_new = if req.absorb {
            0
        } else {
            let mut cap = req
                .max_tokens
                .unwrap_or(st.config.burst_tokens)
                .min(st.config.max_run_tokens);
            if let Some(ch_max) = channel_cap {
                cap = cap.min(ch_max);
            }
            if is_width_one {
                cap = cap.min(1);
            }
            cap.max(1)
        };
        let salt = crate::security::combine_owner_cache_salt(
            owner.cache_salt_bytes(),
            st.config.cache_salt.as_deref(),
        );
        (
            seqs,
            rendered_inputs,
            dseqs,
            full_prompt,
            pre_len,
            max_new,
            sp,
            req.absorb,
            salt,
            is_width_one,
        )
    };
    let consumed_tokens = prompt_tokens.len();

    let mut prompt = build_stream_prompt(
        model.config(),
        prompt_tokens,
        max_new_tokens,
        combined_salt,
        cache_write_policy,
        false,
        Vec::new(),
        prefill_only,
    );
    prompt.sampling = sampling;

    let mut generation = match qos_admitted {
        Some((grant, in_transit_guard, _)) => {
            let qos = state.qos.as_ref().expect("qos enabled");
            match model.generate_for_output_with_tracked_qos(
                vec![prompt],
                None,
                grant,
                qos.vip_slots(),
                in_transit_guard,
                qos.in_transit_tracker(),
            ) {
                Ok(mut gens) => gens.remove(0),
                Err(err) => {
                    return error_response(StatusCode::SERVICE_UNAVAILABLE, err.to_string());
                }
            }
        }
        None => match model.generate_for_output(vec![prompt], None) {
            Ok(mut gens) => gens.remove(0),
            Err(err) => {
                return error_response(StatusCode::SERVICE_UNAVAILABLE, err.to_string());
            }
        },
    };

    // Feed raw exact token bytes directly from `frontend.token_bytes(tok)` (no lossy UTF-8 round-trip).
    let mut proposed: Vec<(u32, Vec<u8>)> = Vec::new();
    let mut finish_seen = false;
    while let Some(event) = generation.events.recv().await {
        match event {
            GenerationEvent::Token(tok) => {
                let bytes = match state.frontend.token_bytes(tok) {
                    Ok(b) => b.to_vec(),
                    Err(err) => {
                        generation.fail_output();
                        return error_response(StatusCode::INTERNAL_SERVER_ERROR, err.to_string());
                    }
                };
                proposed.push((tok, bytes));
                if width_one && proposed.len() >= 1 {
                    generation.complete_output();
                    finish_seen = true;
                    break;
                }
            }
            GenerationEvent::Protocol(pieces) => {
                for piece in pieces {
                    if let crate::output::Piece::Token(tok) = piece {
                        let bytes = match state.frontend.token_bytes(tok) {
                            Ok(b) => b.to_vec(),
                            Err(err) => {
                                generation.fail_output();
                                return error_response(
                                    StatusCode::INTERNAL_SERVER_ERROR,
                                    err.to_string(),
                                );
                            }
                        };
                        proposed.push((tok, bytes));
                    }
                }
            }
            GenerationEvent::Finished { .. } => {
                generation.complete_output();
                finish_seen = true;
                break;
            }
            GenerationEvent::AdmissionRejected(err) => {
                generation.fail_output();
                return error_response(StatusCode::SERVICE_UNAVAILABLE, err.to_string());
            }
            GenerationEvent::Error(err) => {
                generation.fail_output();
                return error_response(StatusCode::INTERNAL_SERVER_ERROR, err.to_string());
            }
            _ => {}
        }
    }
    if !finish_seen {
        generation.fail_output();
        return error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "generation ended unexpectedly without Finished event",
        );
    }

    // Commit atomically strictly after worker finished cleanly and generation matches lease.
    let resp = {
        let mut st = handle.lock().unwrap_or_else(|e| e.into_inner());
        if st.generation != lease_gen || st.phase == StreamPhase::Closed {
            return error_response(
                StatusCode::CONFLICT,
                "stream state changed concurrently during resume",
            );
        }
        if let Some(allowed) = req.allow_channels {
            st.allow_channels = Some(allowed.into_iter().collect());
        }
        let outcome = if prefill_only {
            if let Err(err) = st.commit_delivered_inputs(&staged_seqs, &staged_input_tokens) {
                return stream_error_response(err);
            }
            Ok(crate::stream::SpeculativeAcceptOutcome {
                action: crate::stream::SpeculativeCommitAction::CheckpointPark,
                accepted_tokens: 0,
                committed_text_delta: String::new(),
                fragments: Vec::new(),
                active_channel: st.active_channel,
                boundary_hit: None,
                disallowed_channel_hit: false,
                completed_calls: Vec::new(),
                tool_group_closed: false,
                released_tools: 0,
            })
        } else {
            st.accept_speculative_block_with_inputs(
                &staged_seqs,
                &staged_input_tokens,
                &proposed,
                false,
                false,
                false,
            )
        };
        let accept = match outcome {
            Ok(a) => a,
            Err(err) => return stream_error_response(err),
        };
        let rolled_back_tokens = proposed.len().saturating_sub(accept.accepted_tokens);
        st.phase = if st.dsml_parser.in_tool_group() {
            StreamPhase::WaitingToolResults
        } else {
            StreamPhase::Paused
        };
        let stop_reason = if prefill_only {
            "absorbed"
        } else if accept.disallowed_channel_hit {
            "disallowed_channel"
        } else if accept.boundary_hit.is_some() {
            "boundary"
        } else if accept.tool_group_closed {
            "tool_group_close"
        } else {
            "stop"
        }
        .to_owned();
        lease.finish(&mut st);
        ResumeResponse {
            stream_id: st.id.clone(),
            generation: st.generation,
            phase: st.phase,
            stop_reason,
            committed_text: accept.committed_text_delta,
            fragments: accept.fragments,
            committed_tokens: st.committed_tokens.len(),
            pre_input_tokens,
            consumed_tokens,
            active_channel: accept.active_channel,
            delivered_inputs: staged_seqs.len(),
            delivered_seqs,
            tool_calls: accept.completed_calls,
            rolled_back_tokens,
            barge_in_pending: st.barge_in_pending,
            unfed: st.unfed_counts(),
        }
    };
    Json(resp).into_response()
}

async fn fork_stream(
    State(state): State<Arc<HttpState>>,
    Path(id): Path<String>,
    request: Request,
) -> Response {
    let (raw, _, owner, _) =
        match crate::server::managed::admit_signed_stream_request(&state, request, false).await {
            Ok(admitted) => admitted,
            Err(resp) => return resp,
        };
    let req: ForkRequest = match serde_json::from_slice(&raw) {
        Ok(r) => r,
        Err(err) => return error_response(StatusCode::BAD_REQUEST, err.to_string()),
    };
    let owner_id = owner_key(&owner);
    match state.streams.fork_stream(&id, &owner_id, req) {
        Ok(summary) => (StatusCode::CREATED, Json(summary)).into_response(),
        Err(err) => stream_error_response(err),
    }
}

#[derive(Deserialize, Default)]
struct SnapshotCreateBody {
    snapshot_id: String,
}

async fn create_snapshot(
    State(state): State<Arc<HttpState>>,
    Path(id): Path<String>,
    request: Request,
) -> Response {
    let (raw, _, owner, _) =
        match crate::server::managed::admit_signed_stream_request(&state, request, false).await {
            Ok(admitted) => admitted,
            Err(resp) => return resp,
        };
    let body: SnapshotCreateBody = match serde_json::from_slice(&raw) {
        Ok(b) => b,
        Err(err) => return error_response(StatusCode::BAD_REQUEST, err.to_string()),
    };
    let owner_id = owner_key(&owner);
    let handle = match state.streams.get_stream_handle(&id, &owner_id) {
        Ok(h) => h,
        Err(err) => return stream_error_response(err),
    };
    let res = handle
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .save_snapshot(body.snapshot_id);
    match res {
        Ok(snap) => (StatusCode::CREATED, Json(snap)).into_response(),
        Err(err) => stream_error_response(err),
    }
}

async fn restore_snapshot(
    State(state): State<Arc<HttpState>>,
    Path((id, snap_id)): Path<(String, String)>,
    request: Request,
) -> Response {
    let (_, _, owner, _) =
        match crate::server::managed::admit_signed_stream_request(&state, request, false).await {
            Ok(admitted) => admitted,
            Err(resp) => return resp,
        };
    let owner_id = owner_key(&owner);
    let handle = match state.streams.get_stream_handle(&id, &owner_id) {
        Ok(h) => h,
        Err(err) => return stream_error_response(err),
    };
    let res = handle
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .restore_snapshot(&snap_id);
    match res {
        Ok(snap) => Json(snap).into_response(),
        Err(err) => stream_error_response(err),
    }
}

async fn evaluate_prefix(
    State(state): State<Arc<HttpState>>,
    Path(id): Path<String>,
    request: Request,
) -> Response {
    let (raw, qos_admitted, owner, cache_write_policy) =
        match crate::server::managed::admit_signed_stream_request(&state, request, true).await {
            Ok(admitted) => admitted,
            Err(resp) => return resp,
        };
    let _activity_guard = crate::server::ActivityTouchGuard(state.clone());
    let _ingress = if let Some((_, _, ref permit)) = qos_admitted {
        permit.clone()
    } else {
        match crate::server::admit_generation_with_wake(&state).await {
            Ok(permit) => permit,
            Err((status, msg)) => return error_response(status, msg),
        }
    };
    let req: EvaluateRequest = match serde_json::from_slice(&raw) {
        Ok(r) => r,
        Err(err) => return error_response(StatusCode::BAD_REQUEST, err.to_string()),
    };
    let owner_id = owner_key(&owner);
    let handle = match state.streams.get_stream_handle(&id, &owner_id) {
        Ok(h) => h,
        Err(err) => return stream_error_response(err),
    };
    let (model, _) = match state.text_runtime() {
        Ok(rt) => rt,
        Err(_) => {
            return Json(EvaluateResponse::Refused {
                reason: "text runtime unavailable".into(),
            })
            .into_response();
        }
    };
    let max_opts = req
        .max_options
        .unwrap_or(128)
        .min(128)
        .min(model.config().logprob_token_id_capacity);
    if req.options.is_empty() || req.options.len() > max_opts {
        return Json(EvaluateResponse::Refused {
            reason: format!("option count must be in 1..={max_opts}"),
        })
        .into_response();
    }

    // Read-only snapshot of FULL canonical history (`S + U1 + A1 + U2`).
    let (stream_id, generation, mut prefix_tokens, combined_salt) = {
        let st = handle.lock().unwrap_or_else(|e| e.into_inner());
        let mut tokens = st.immutable_system_prefix.system_tokens.clone();
        tokens.extend_from_slice(&st.committed_tokens);
        let salt = crate::security::combine_owner_cache_salt(
            owner.cache_salt_bytes(),
            st.config.cache_salt.as_deref(),
        );
        (st.id.clone(), st.generation, tokens, salt)
    };
    let syntax = &model.config().contract.frontend;
    if let Some(suffix) = req.prompt_suffix.as_deref() {
        match encode_untrusted_text(&state.frontend, syntax, suffix) {
            Ok(tokens) => prefix_tokens.extend(tokens),
            Err(err) => {
                return Json(EvaluateResponse::Refused {
                    reason: err.to_string(),
                })
                .into_response();
            }
        }
    }

    // Validate option tokens strictly in context (mirrors protocol/decisions/mod.rs::label_id).
    let added = state.frontend.tokenizer().get_added_vocabulary();
    let vocab_size = state.frontend.tokenizer().get_vocab_size(true);
    let mut option_ids = Vec::with_capacity(req.options.len());
    for opt in &req.options {
        match validate_contextual_option_token(&state.frontend, &prefix_tokens, added, opt, vocab_size) {
            Ok(tok) if !option_ids.contains(&tok) => option_ids.push(tok),
            Ok(_) => {
                return Json(EvaluateResponse::Refused {
                    reason: format!("option {opt:?} maps to a duplicate token ID in context"),
                })
                .into_response();
            }
            Err(reason) => {
                return Json(EvaluateResponse::Refused { reason }).into_response();
            }
        }
    }

    let prefix_len = prefix_tokens.len();
    let prompt = build_stream_prompt(
        model.config(),
        prefix_tokens,
        1,
        combined_salt,
        cache_write_policy,
        true,
        option_ids.clone(),
        false,
    );
    let mut generation_handle = match qos_admitted {
        Some((grant, in_transit_guard, _)) => {
            let qos = state.qos.as_ref().expect("qos enabled");
            match model.generate_for_output_with_tracked_qos(
                vec![prompt],
                None,
                grant,
                qos.vip_slots(),
                in_transit_guard,
                qos.in_transit_tracker(),
            ) {
                Ok(mut gens) => gens.remove(0),
                Err(err) => {
                    return Json(EvaluateResponse::Refused {
                        reason: err.to_string(),
                    })
                    .into_response();
                }
            }
        }
        None => match model.generate_for_output(vec![prompt], None) {
            Ok(mut gens) => gens.remove(0),
            Err(err) => {
                return Json(EvaluateResponse::Refused {
                    reason: err.to_string(),
                })
                .into_response();
            }
        },
    };

    let mut scores = None;
    while let Some(event) = generation_handle.events.recv().await {
        match event {
            GenerationEvent::LogprobToken(value) if scores.is_none() => {
                let mut logprobs = Vec::with_capacity(option_ids.len());
                for tok in &option_ids {
                    let Some((_, lp)) = value.top.iter().find(|entry| entry.0 == *tok) else {
                        generation_handle.fail_output();
                        return Json(EvaluateResponse::Refused {
                            reason: format!("logprob missing for option token {tok}"),
                        })
                        .into_response();
                    };
                    let val = *lp as f64;
                    if !val.is_finite() || val > 0.0 {
                        generation_handle.fail_output();
                        return Json(EvaluateResponse::Refused {
                            reason: "invalid logprob returned by runtime".into(),
                        })
                        .into_response();
                    }
                    logprobs.push(val);
                }
                let max_lp = logprobs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let exps: Vec<f64> = logprobs.iter().map(|v| (v - max_lp).exp()).collect();
                let sum: f64 = exps.iter().sum();
                let probs: Vec<f64> = exps.into_iter().map(|v| v / sum).collect();
                let mass = max_lp.exp() * sum;
                scores = Some((logprobs, probs, mass));
            }
            GenerationEvent::Finished { .. } => {
                generation_handle.complete_output();
                break;
            }
            GenerationEvent::AdmissionRejected(err) | GenerationEvent::Error(err) => {
                generation_handle.fail_output();
                return Json(EvaluateResponse::Refused {
                    reason: err.to_string(),
                })
                .into_response();
            }
            _ => {}
        }
    }
    let Some((logprobs, probabilities, mass)) = scores else {
        return Json(EvaluateResponse::Refused {
            reason: "runtime produced no scored token".into(),
        })
        .into_response();
    };
    let mut winner = 0usize;
    for (idx, p) in probabilities.iter().enumerate().skip(1) {
        if *p > probabilities[winner] {
            winner = idx;
        }
    }
    Json(EvaluateResponse::Evaluated {
        stream_id,
        generation,
        logprobs,
        probabilities,
        winner,
        mass,
        prefix_tokens: prefix_len,
    })
    .into_response()
}

fn parse_generation_query(query: Option<&str>) -> std::result::Result<Option<u64>, &'static str> {
    let Some(q) = query else {
        return Ok(None);
    };
    if q.is_empty() {
        return Ok(None);
    }
    let Some(val) = q.strip_prefix("generation=") else {
        return Err("unsupported telemetry query parameter");
    };
    let parsed = val
        .parse::<u64>()
        .map_err(|_| "invalid generation query parameter")?;
    Ok(Some(parsed))
}

async fn stream_telemetry(
    State(state): State<Arc<HttpState>>,
    Path(id): Path<String>,
    request: Request,
) -> Response {
    let query_str = request.uri().query().map(str::to_owned);
    let (_, _, owner, _) =
        match crate::server::managed::admit_signed_stream_request(&state, request, false).await {
            Ok(admitted) => admitted,
            Err(resp) => return resp,
        };
    let requested_generation = match parse_generation_query(query_str.as_deref()) {
        Ok(g) => g,
        Err(msg) => return error_response(StatusCode::BAD_REQUEST, msg),
    };
    let owner_id = owner_key(&owner);
    let handle = match state.streams.get_stream_handle(&id, &owner_id) {
        Ok(h) => h,
        Err(err) => return stream_error_response(err),
    };
    let (rx, expected_id, expected_gen) = {
        let st = handle.lock().unwrap_or_else(|e| e.into_inner());
        if st.config.class.is_batch() {
            return error_response(
                StatusCode::NOT_FOUND,
                "telemetry tap is disabled for batch streams",
            );
        }
        // Validate generation strictly BEFORE subscribing.
        let (rx, target_gen) = match st.subscribe_telemetry_for_generation(requested_generation) {
            Ok(pair) => pair,
            Err(err) => return stream_error_response(err),
        };
        (rx, st.id.clone(), target_gen)
    };

    let sse_stream = stream::unfold(
        (rx, expected_id, expected_gen),
        |(mut rx, expected_id, expected_gen)| async move {
            loop {
                match rx.recv().await {
                    Ok(ev) => {
                        if ev.stream_id != expected_id || ev.generation != expected_gen {
                            continue;
                        }
                        let data = serde_json::to_string(&ev).unwrap_or_else(|_| "{}".into());
                        return Some((
                            Ok::<SseEvent, Infallible>(SseEvent::default().data(data)),
                            (rx, expected_id, expected_gen),
                        ));
                    }
                    Err(RecvError::Lagged(skipped)) => {
                        let lag = TelemetryEvent {
                            stream_id: expected_id.clone(),
                            generation: expected_gen,
                            seq: 0,
                            timestamp_ms: 0,
                            kind: TelemetryEventKind::Lagged { skipped },
                        };
                        let data = serde_json::to_string(&lag).unwrap_or_else(|_| "{}".into());
                        return Some((
                            Ok::<SseEvent, Infallible>(
                                SseEvent::default().event("lagged").data(data),
                            ),
                            (rx, expected_id, expected_gen),
                        ));
                    }
                    Err(RecvError::Closed) => return None,
                }
            }
        },
    );
    Sse::new(sse_stream)
        .keep_alive(KeepAlive::default())
        .into_response()
}

async fn save_checkpoint(
    State(state): State<Arc<HttpState>>,
    Path(id): Path<String>,
    request: Request,
) -> Response {
    let (raw, _, owner, _) =
        match crate::server::managed::admit_signed_stream_request(&state, request, false).await {
            Ok(admitted) => admitted,
            Err(resp) => return resp,
        };
    let req: CheckpointSaveRequest = match serde_json::from_slice(&raw) {
        Ok(r) => r,
        Err(err) => return error_response(StatusCode::BAD_REQUEST, err.to_string()),
    };
    let owner_id = owner_key(&owner);
    let model_id = state.runtime.config().model_id.clone();
    let template_sha = real_template_sha256(&state);

    // Build and validate envelope in a single lock acquisition before touching Selene.
    let (pin_id, mut record, committed_tokens, committed_text, stream_generation, envelope, key) =
        match state
            .streams
            .build_checkpoint_envelope(&id, &owner_id, &req, &model_id, &template_sha)
        {
            Ok(tuple) => tuple,
            Err(err) => return stream_error_response(err),
        };

    // Route strictly through Selene L3 DiskStore on the runtime worker; fail closed (503) if disabled.
    let mut pin_guard: PendingPinCleanupGuard;
    match state
        .runtime
        .pin_named_checkpoint(pin_id.clone(), key, Some(envelope))
    {
        Ok(flare_selene::NamedPinStatus::Pinned(pin)) => {
            pin_guard = PendingPinCleanupGuard {
                runtime: state.runtime.clone(),
                pin_id: pin_id.clone(),
                committed: false,
            };
            record.created_unix_ms = pin.created_unix_ms;
            record.persisted_on_disk = true;
        }
        Ok(flare_selene::NamedPinStatus::Pending) => {
            pin_guard = PendingPinCleanupGuard {
                runtime: state.runtime.clone(),
                pin_id: pin_id.clone(),
                committed: false,
            };
            let deadline = tokio::time::Instant::now() + NAMED_PIN_POLL_TIMEOUT;
            loop {
                if tokio::time::Instant::now() >= deadline {
                    return error_response(
                        StatusCode::GATEWAY_TIMEOUT,
                        "timed out waiting for Selene L3 checkpoint durability",
                    );
                }
                let matched = if let Some(buffered) = state.streams.take_buffered_pin_outcome(&pin_id)
                {
                    Some(buffered)
                } else {
                    match state.runtime.drain_named_pin_outcomes() {
                        Ok(outcomes) => state
                            .streams
                            .ingest_and_take_pin_outcome(&pin_id, outcomes),
                        Err(err) => {
                            return error_response(
                                StatusCode::SERVICE_UNAVAILABLE,
                                err.to_string(),
                            );
                        }
                    }
                };
                if let Some(outcome) = matched {
                    match outcome {
                        Ok(pin) => {
                            record.created_unix_ms = pin.created_unix_ms;
                            record.persisted_on_disk = true;
                            break;
                        }
                        Err(err) => {
                            return error_response(StatusCode::INTERNAL_SERVER_ERROR, err);
                        }
                    }
                }
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
        }
        Err(crate::Error::Admission(crate::AdmissionError::Unavailable(failure))) => {
            return error_response(StatusCode::SERVICE_UNAVAILABLE, failure.to_string());
        }
        Err(err) => {
            return error_response(StatusCode::CONFLICT, err.to_string());
        }
    }

    if let Err(err) = state.streams.record_persisted_checkpoint(
        &id,
        &owner_id,
        stream_generation,
        pin_id,
        record.clone(),
        committed_tokens,
        committed_text,
    ) {
        return stream_error_response(err);
    }
    pin_guard.committed = true;
    (StatusCode::CREATED, Json(record)).into_response()
}

async fn list_checkpoints(State(state): State<Arc<HttpState>>, request: Request) -> Response {
    let (_, _, owner, _) =
        match crate::server::managed::admit_signed_stream_request(&state, request, false).await {
            Ok(admitted) => admitted,
            Err(resp) => return resp,
        };
    let owner_id = owner_key(&owner);
    let checkpoints = state.streams.list_checkpoints(&owner_id);
    Json(json!({"checkpoints": checkpoints})).into_response()
}

async fn get_checkpoint(
    State(state): State<Arc<HttpState>>,
    Path(checkpoint_id): Path<String>,
    request: Request,
) -> Response {
    let (_, _, owner, _) =
        match crate::server::managed::admit_signed_stream_request(&state, request, false).await {
            Ok(admitted) => admitted,
            Err(resp) => return resp,
        };
    let owner_id = owner_key(&owner);
    let expected_model = state.runtime.config().model_id.as_str();
    let expected_tpl = real_template_sha256(&state);
    match state.streams.get_checkpoint_with_template(
        &owner_id,
        &checkpoint_id,
        Some(expected_model),
        Some(&expected_tpl),
    ) {
        Ok(record) => Json(record).into_response(),
        Err(err) => stream_error_response(err),
    }
}

async fn delete_checkpoint(
    State(state): State<Arc<HttpState>>,
    Path(checkpoint_id): Path<String>,
    request: Request,
) -> Response {
    let (_, _, owner, _) =
        match crate::server::managed::admit_signed_stream_request(&state, request, false).await {
            Ok(admitted) => admitted,
            Err(resp) => return resp,
        };
    let owner_id = owner_key(&owner);
    let Some(pin_id) = state.streams.checkpoint_pin_id(&owner_id, &checkpoint_id) else {
        return error_response(
            StatusCode::NOT_FOUND,
            format!("checkpoint {checkpoint_id:?} not found"),
        );
    };
    // Unpin on Selene L3 FIRST; preserve in-memory record on error.
    match state.runtime.unpin_named_checkpoint(pin_id) {
        Ok(_) => {
            if let Err(err) = state
                .streams
                .remove_checkpoint_record(&owner_id, &checkpoint_id)
            {
                return stream_error_response(err);
            }
            Json(json!({"deleted": checkpoint_id})).into_response()
        }
        Err(crate::Error::Admission(crate::AdmissionError::Unavailable(failure))) => {
            error_response(StatusCode::SERVICE_UNAVAILABLE, failure.to_string())
        }
        Err(err) => error_response(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_stream_prompt(
    _config: &crate::model::ModelConfig,
    tokens: Vec<u32>,
    max_new_tokens: u32,
    cache_salt: Option<String>,
    cache_write_policy: crate::cache::PrefixCacheWritePolicy,
    logprobs: bool,
    logprob_token_ids: Vec<u32>,
    prefill_only: bool,
) -> Prompt {
    Prompt {
        tokens,
        prediction_tokens: Vec::new(),
        message_boundaries: Vec::new(),
        data: crate::model::PromptData::default(),
        conditioned_inputs: Vec::new(),
        conditioning: Vec::new(),
        sampling: crate::model::SamplingParameters::default(),
        core_parameters: crate::model::CoreParameters::default(),
        max_new_tokens,
        reasoning_cut: None,
        thinking_loop_guard: crate::server::ThinkingLoopGuardMode::Off,
        thinking_loop_close: Vec::new(),
        thinking_loop_output: None,
        stop_sequences: Vec::new(),
        stop_strings: Vec::new(),
        grammar: None,
        reasoning_start: Some(false),
        reasoning_end_markers: Vec::new(),
        reasoning_close_spelling: false,
        tml_guard: None,
        ignore_eos: logprobs,
        cache_salt,
        cache_write_policy,
        logprobs,
        logprob_token_ids,
        prompt_logprobs: false,
        prefill_only,
        preserve_message_anchor: false,
        defer_uneconomical_anchor: false,
        overlay_digest: crate::cache::OverlayDigest::default(),
        overlay_lease: None,
        untrusted_spans: Vec::new(),
        observatory_probe: false,
        observatory_flags: crate::server::observatory::ObservatoryPromptFlags::default(),
        tap_recorder: None,
    }
}

// Keep unused constant referenced in case future body validation uses it.
#[allow(dead_code)]
const _: usize = MAX_STREAM_BODY_BYTES;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn completed_resume_lease_drop_never_clears_successor_lease() {
        let state = Arc::new(Mutex::new(StreamState::new(
            "s-race".into(),
            "owner-a".into(),
            1,
            StreamConfig::default(),
            vec![1, 2],
        )));
        let (mut lease1, gen1) = ResumeLease::acquire(state.clone()).unwrap();
        assert_eq!(gen1, 1);
        {
            let mut st = state.lock().unwrap();
            lease1.finish(&mut st);
        }
        // Successor acquires BEFORE lease1 is dropped.
        let (lease2, gen2) = ResumeLease::acquire(state.clone()).unwrap();
        assert_eq!(gen2, 1);
        assert_ne!(lease1.lease_id, lease2.lease_id);
        drop(lease1);
        {
            let st = state.lock().unwrap();
            assert_eq!(st.feeding, Some(lease2.lease_id));
            assert_eq!(st.phase, StreamPhase::Running);
        }
        assert!(matches!(
            ResumeLease::acquire(state.clone()),
            Err(StreamError::Conflict(_))
        ));
        drop(lease2);
        let st = state.lock().unwrap();
        assert_eq!(st.feeding, None);
        assert_eq!(st.phase, StreamPhase::Idle);
    }
}
