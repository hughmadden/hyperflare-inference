/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Authenticated Axum HTTP router for generic `/v1/streams/*` endpoints.

use std::{convert::Infallible, sync::Arc};

use axum::{
    Json, Router,
    extract::{Path, Request, State},
    http::{HeaderMap, Method, StatusCode, Uri},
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
        engine::{EnqueueOutcome, StreamError, sha256_hex},
        safety::encode_untrusted_text,
        types::{
            CheckpointSaveRequest, EvaluateRequest, EvaluateResponse, ForkRequest, ResumeRequest,
            ResumeResponse, StreamConfig, StreamInputRequest, StreamPhase, TelemetryEvent,
            TelemetryEventKind,
        },
    },
};

/// Build the `/v1/streams/*` sub-router (caller applies auth & body limits).
pub(crate) fn router(state: Arc<HttpState>) -> Router<Arc<HttpState>> {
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
        .route("/v1/streams/{id}/resume", post(resume_stream))
        .route("/v1/streams/{id}/fork", post(fork_stream))
        .route("/v1/streams/{id}/snapshots", post(create_snapshot))
        .route(
            "/v1/streams/{id}/snapshots/{snap_id}/restore",
            post(restore_snapshot),
        )
        .route("/v1/streams/{id}/evaluate", post(evaluate_prefix))
        .route("/v1/streams/{id}/telemetry", get(stream_telemetry))
        .route("/v1/streams/{id}/checkpoints", post(save_checkpoint))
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
        (&Method::GET | &Method::DELETE, [_]) => query.is_none(),
        (
            &Method::POST,
            [_, "inputs" | "resume" | "fork" | "snapshots" | "evaluate" | "checkpoints"],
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
    (
        status,
        Json(json!({"error": {"message": err.to_string()}})),
    )
        .into_response()
}

fn caller_owner_id(state: &HttpState, headers: &HeaderMap) -> String {
    let owner = CallerOwner::from_headers(headers, state.owner_header.as_ref());
    format!("{owner:?}")
}

#[derive(Deserialize, Default)]
struct CreateStreamBody {
    #[serde(default)]
    stream_id: Option<String>,
    #[serde(flatten)]
    config: StreamConfig,
}

async fn create_stream(
    State(state): State<Arc<HttpState>>,
    headers: HeaderMap,
    Json(body): Json<CreateStreamBody>,
) -> Response {
    let owner_id = caller_owner_id(&state, &headers);
    let system_tokens = if body.config.system_prompt.is_empty() {
        Vec::new()
    } else {
        match state.frontend.encode(&body.config.system_prompt, false) {
            Ok(tokens) => tokens,
            Err(err) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({"error": {"message": err.to_string()}})),
                )
                    .into_response();
            }
        }
    };
    match state
        .streams
        .create_stream(owner_id, body.stream_id, body.config, system_tokens)
    {
        Ok(summary) => (StatusCode::CREATED, Json(summary)).into_response(),
        Err(err) => stream_error_response(err),
    }
}

async fn list_streams(State(state): State<Arc<HttpState>>, headers: HeaderMap) -> Response {
    let owner_id = caller_owner_id(&state, &headers);
    let streams = state.streams.list_streams(&owner_id);
    Json(json!({"streams": streams})).into_response()
}

async fn get_stream(
    State(state): State<Arc<HttpState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    let owner_id = caller_owner_id(&state, &headers);
    match state.streams.get_stream_handle(&id, &owner_id) {
        Ok(handle) => {
            let summary = handle.lock().unwrap_or_else(|e| e.into_inner()).summary();
            Json(summary).into_response()
        }
        Err(err) => stream_error_response(err),
    }
}

async fn delete_stream(
    State(state): State<Arc<HttpState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    let owner_id = caller_owner_id(&state, &headers);
    match state.streams.delete_stream(&id, &owner_id) {
        Ok(()) => Json(json!({"deleted": id})).into_response(),
        Err(err) => stream_error_response(err),
    }
}

async fn post_input(
    State(state): State<Arc<HttpState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Json(req): Json<StreamInputRequest>,
) -> Response {
    let owner_id = caller_owner_id(&state, &headers);
    let handle = match state.streams.get_stream_handle(&id, &owner_id) {
        Ok(h) => h,
        Err(err) => return stream_error_response(err),
    };
    let syntax = &state.runtime.config().contract.frontend;
    if let Err(err) = encode_untrusted_text(&state.frontend, syntax, &req.text) {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": {"message": err.to_string()}})),
        )
            .into_response();
    }
    let outcome = handle
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .enqueue_input(req);
    match outcome {
        Ok(EnqueueOutcome::Queued { seq, preempted }) => Json(json!({
            "status": "queued",
            "seq": seq,
            "preempted": preempted,
        }))
        .into_response(),
        Ok(EnqueueOutcome::HeldForToolGroup { seq }) => Json(json!({
            "status": "held_for_tool_group",
            "seq": seq,
        }))
        .into_response(),
        Err(err) => stream_error_response(err),
    }
}

async fn resume_stream(
    State(state): State<Arc<HttpState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Json(req): Json<ResumeRequest>,
) -> Response {
    let owner_id = caller_owner_id(&state, &headers);
    let handle = match state.streams.get_stream_handle(&id, &owner_id) {
        Ok(h) => h,
        Err(err) => return stream_error_response(err),
    };
    let (model, _) = match state.text_runtime() {
        Ok(rt) => rt,
        Err(err) => {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({"error": {"message": err.to_string()}})),
            )
                .into_response();
        }
    };
    let (prompt_tokens, delivered_inputs, max_new_tokens, cache_salt) = {
        let mut st = handle.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(allowed) = req.allow_channels {
            st.allow_channels = Some(allowed.into_iter().collect());
        }
        let deltas = st.drain_inbox_to_deltas();
        let mut tokens = st.immutable_system_prefix.system_tokens.clone();
        tokens.extend_from_slice(&st.committed_tokens);
        for d in &deltas {
            if let Ok(encoded) = state.frontend.encode(&d.text, false) {
                tokens.extend(encoded);
            }
        }
        let max_new = req
            .max_tokens
            .unwrap_or(st.config.burst_tokens)
            .min(st.config.max_run_tokens)
            .max(1);
        st.phase = StreamPhase::Running;
        st.feeding = Some(st.generation);
        (tokens, deltas.len(), max_new, st.config.cache_salt.clone())
    };

    let prompt = build_stream_prompt(model.config(), prompt_tokens, max_new_tokens, cache_salt, false, Vec::new());
    let mut generation = match model.generate_for_output(vec![prompt], None) {
        Ok(mut gens) => gens.remove(0),
        Err(err) => {
            let mut st = handle.lock().unwrap_or_else(|e| e.into_inner());
            st.feeding = None;
            st.phase = StreamPhase::Idle;
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({"error": {"message": err.to_string()}})),
            )
                .into_response();
        }
    };

    let mut proposed: Vec<(u32, Vec<u8>)> = Vec::new();
    let mut has_error = false;
    while let Some(event) = generation.events.recv().await {
        match event {
            GenerationEvent::Token(tok) => {
                let bytes = state
                    .frontend
                    .decode(&[tok], false)
                    .map(|s| s.into_bytes())
                    .unwrap_or_default();
                proposed.push((tok, bytes));
            }
            GenerationEvent::Protocol(pieces) => {
                for piece in pieces {
                    match piece {
                        crate::output::Piece::Token(tok) => {
                            let bytes = state
                                .frontend
                                .decode(&[tok], false)
                                .map(|s| s.into_bytes())
                                .unwrap_or_default();
                            proposed.push((tok, bytes));
                        }
                        crate::output::Piece::Text(text) => {
                            proposed.push((0, text.into_bytes()));
                        }
                        crate::output::Piece::Logprob(_) => {}
                    }
                }
            }
            GenerationEvent::Finished { .. } => {
                generation.complete_output();
                break;
            }
            GenerationEvent::AdmissionRejected(_) | GenerationEvent::Error(_) => {
                generation.fail_output();
                has_error = true;
                break;
            }
            _ => {}
        }
    }

    let resp = {
        let mut st = handle.lock().unwrap_or_else(|e| e.into_inner());
        let outcome = st.accept_speculative_block(&proposed, false, has_error, false);
        st.feeding = None;
        let accept = match outcome {
            Ok(a) => a,
            Err(err) => {
                st.phase = StreamPhase::Idle;
                return stream_error_response(err);
            }
        };
        let rolled_back_tokens = proposed.len().saturating_sub(accept.accepted_tokens);
        st.phase = if st.dsml_parser.in_tool_group() {
            StreamPhase::WaitingToolResults
        } else {
            StreamPhase::Paused
        };
        ResumeResponse {
            stream_id: st.id.clone(),
            generation: st.generation,
            phase: st.phase,
            committed_text: accept.committed_text_delta,
            committed_tokens: st.committed_tokens.len(),
            active_channel: accept.active_channel,
            delivered_inputs,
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
    headers: HeaderMap,
    Path(id): Path<String>,
    Json(req): Json<ForkRequest>,
) -> Response {
    let owner_id = caller_owner_id(&state, &headers);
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
    headers: HeaderMap,
    Path(id): Path<String>,
    Json(body): Json<SnapshotCreateBody>,
) -> Response {
    let owner_id = caller_owner_id(&state, &headers);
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
    headers: HeaderMap,
    Path((id, snap_id)): Path<(String, String)>,
) -> Response {
    let owner_id = caller_owner_id(&state, &headers);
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
    headers: HeaderMap,
    Path(id): Path<String>,
    Json(req): Json<EvaluateRequest>,
) -> Response {
    let owner_id = caller_owner_id(&state, &headers);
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

    let syntax = &model.config().contract.frontend;
    let mut option_ids = Vec::with_capacity(req.options.len());
    for opt in &req.options {
        match state.frontend.encode(opt, false) {
            Ok(ids) if ids.len() == 1 && !option_ids.contains(&ids[0]) => {
                option_ids.push(ids[0]);
            }
            _ => {
                return Json(EvaluateResponse::Refused {
                    reason: format!("option {opt:?} does not map to a unique single token ID"),
                })
                .into_response();
            }
        }
    }

    // Read-only snapshot of the stream prefix; never mutates `StreamState`.
    let (stream_id, generation, mut prefix_tokens, cache_salt) = {
        let st = handle.lock().unwrap_or_else(|e| e.into_inner());
        let mut tokens = st.immutable_system_prefix.system_tokens.clone();
        tokens.extend_from_slice(&st.committed_tokens);
        (
            st.id.clone(),
            st.generation,
            tokens,
            st.config.cache_salt.clone(),
        )
    };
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
    let prefix_len = prefix_tokens.len();
    let prompt = build_stream_prompt(
        model.config(),
        prefix_tokens,
        1,
        cache_salt,
        true,
        option_ids.clone(),
    );
    let mut generation_handle = match model.generate_for_output(vec![prompt], None) {
        Ok(mut gens) => gens.remove(0),
        Err(err) => {
            return Json(EvaluateResponse::Refused {
                reason: err.to_string(),
            })
            .into_response();
        }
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
                scores = Some((probs, mass));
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
    let Some((probabilities, mass)) = scores else {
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
    headers: HeaderMap,
    Path(id): Path<String>,
    uri: Uri,
) -> Response {
    let requested_generation = match parse_generation_query(uri.query()) {
        Ok(g) => g,
        Err(msg) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": {"message": msg}})),
            )
                .into_response();
        }
    };
    let owner_id = caller_owner_id(&state, &headers);
    let handle = match state.streams.get_stream_handle(&id, &owner_id) {
        Ok(h) => h,
        Err(err) => return stream_error_response(err),
    };
    let (rx, expected_id, expected_gen, is_batch) = {
        let st = handle.lock().unwrap_or_else(|e| e.into_inner());
        (
            st.subscribe_telemetry(),
            st.id.clone(),
            requested_generation.unwrap_or(st.generation),
            st.config.class.is_batch(),
        )
    };
    if is_batch {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({"error": {"message": "telemetry tap is disabled for batch streams"}})),
        )
            .into_response();
    }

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
    Sse::new(sse_stream).keep_alive(KeepAlive::default()).into_response()
}

async fn save_checkpoint(
    State(state): State<Arc<HttpState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Json(req): Json<CheckpointSaveRequest>,
) -> Response {
    let owner_id = caller_owner_id(&state, &headers);
    let model_id = state.runtime.config().model_id.clone();
    let template_sha256 = sha256_hex(state.runtime.config().model_id.as_bytes());
    match state
        .streams
        .save_checkpoint(&id, &owner_id, req, &model_id, &template_sha256)
    {
        Ok(record) => (StatusCode::CREATED, Json(record)).into_response(),
        Err(err) => stream_error_response(err),
    }
}

async fn list_checkpoints(State(state): State<Arc<HttpState>>) -> Response {
    let checkpoints = state.streams.list_checkpoints();
    Json(json!({"checkpoints": checkpoints})).into_response()
}

async fn get_checkpoint(
    State(state): State<Arc<HttpState>>,
    Path(checkpoint_id): Path<String>,
) -> Response {
    let expected_model = state.runtime.config().model_id.as_str();
    match state.streams.get_checkpoint(&checkpoint_id, Some(expected_model)) {
        Ok(record) => Json(record).into_response(),
        Err(err) => stream_error_response(err),
    }
}

async fn delete_checkpoint(
    State(state): State<Arc<HttpState>>,
    Path(checkpoint_id): Path<String>,
) -> Response {
    match state.streams.delete_checkpoint(&checkpoint_id) {
        Ok(()) => Json(json!({"deleted": checkpoint_id})).into_response(),
        Err(err) => stream_error_response(err),
    }
}

fn build_stream_prompt(
    _config: &crate::model::ModelConfig,
    tokens: Vec<u32>,
    max_new_tokens: u32,
    cache_salt: Option<String>,
    logprobs: bool,
    logprob_token_ids: Vec<u32>,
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
        cache_write_policy: crate::cache::PrefixCacheWritePolicy::default(),
        logprobs,
        logprob_token_ids,
        prompt_logprobs: false,
        prefill_only: false,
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
