/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Persistent WebSocket transport for `GET /v1/responses` with connection-local
//! continuation state (`previous_response_id`) dropped on disconnect.

use super::{
    HttpState, admit_generation_with_wake, http, protocol::Protocol, responses::CachedResponse,
};
use crate::security::CallerOwner;
use axum::{
    extract::{
        State,
        ws::{Message, WebSocket, WebSocketUpgrade, rejection::WebSocketUpgradeRejection},
    },
    http::StatusCode,
    response::{IntoResponse, Response},
};
use futures_util::StreamExt;
use serde_json::{Value, json};
use std::{
    sync::{Arc, atomic::Ordering},
    time::{Duration, Instant},
};
use tokio::sync::{OwnedSemaphorePermit, watch};

/// Maximum memory retained in a single WebSocket connection's 1-entry cache for
/// `store: false` responses.
const WEBSOCKET_LOCAL_MAX_BYTES: usize = 64 * 1024 * 1024;
/// Global cap across all active WebSocket connections' `store: false` local caches (256 MiB).
const WEBSOCKET_GLOBAL_LOCAL_CACHE_BYTES: usize = 256 * 1024 * 1024;
/// Bound per-frame and per-message tungstenite allocations (Item 9).
const WEBSOCKET_MAX_FRAME_BYTES: usize = 1024 * 1024;
const WEBSOCKET_MAX_MESSAGE_BYTES: usize = 4 * 1024 * 1024;
const WEBSOCKET_READ_BUFFER_BYTES: usize = 8 * 1024;
/// Close idle WebSocket connections after 60 s ping / 30 s pong.
const WEBSOCKET_IDLE_PING_TIMEOUT: Duration = Duration::from_secs(60);
const WEBSOCKET_PONG_TIMEOUT: Duration = Duration::from_secs(30);

struct LocalCacheReservation {
    global: Arc<std::sync::atomic::AtomicUsize>,
    bytes: usize,
    entry: Arc<CachedResponse>,
}

impl Drop for LocalCacheReservation {
    fn drop(&mut self) {
        self.global.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}

impl LocalCacheReservation {
    fn try_new(
        global: Arc<std::sync::atomic::AtomicUsize>,
        entry: Arc<CachedResponse>,
        local_max_bytes: usize,
    ) -> Option<Self> {
        let bytes = entry.estimated_bytes;
        if bytes > local_max_bytes {
            return None;
        }
        let mut cur = global.load(Ordering::Acquire);
        loop {
            let next = cur.checked_add(bytes)?;
            if next > WEBSOCKET_GLOBAL_LOCAL_CACHE_BYTES {
                return None;
            }
            match global.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return Some(Self { global, bytes, entry }),
                Err(actual) => cur = actual,
            }
        }
    }
}

pub(super) fn non_websocket_error() -> Response {
    http::error(
        Protocol::Responses,
        StatusCode::BAD_REQUEST,
        "GET /v1/responses requires a WebSocket upgrade; use POST /v1/responses for HTTP JSON or SSE",
    )
}

pub(super) async fn responses_websocket(
    State(state): State<Arc<HttpState>>,
    headers: axum::http::HeaderMap,
    extensions: axum::http::Extensions,
    upgrade: std::result::Result<WebSocketUpgrade, WebSocketUpgradeRejection>,
) -> Response {
    let admin_authorized =
        super::overlays::is_admin_authorized_headers(&state, &extensions, &headers);
    responses_websocket_inner(
        state,
        headers,
        admin_authorized,
        upgrade,
        WEBSOCKET_LOCAL_MAX_BYTES,
    )
    .await
}

#[cfg(test)]
pub(super) async fn responses_websocket_with_cache_limit(
    state: Arc<HttpState>,
    headers: axum::http::HeaderMap,
    upgrade: std::result::Result<WebSocketUpgrade, WebSocketUpgradeRejection>,
    local_max_bytes: usize,
) -> Response {
    responses_websocket_inner(state, headers, false, upgrade, local_max_bytes).await
}

async fn responses_websocket_inner(
    state: Arc<HttpState>,
    headers: axum::http::HeaderMap,
    admin_authorized: bool,
    upgrade: std::result::Result<WebSocketUpgrade, WebSocketUpgradeRejection>,
    local_max_bytes: usize,
) -> Response {
    let Ok(ws) = upgrade else {
        return non_websocket_error();
    };
    let cache_write_policy = http::parse_cache_control_write_policy(&headers);
    let owner = CallerOwner::from_headers(&headers, state.owner_header.as_ref());
    if let Err(failure) = state.text_runtime() {
        let (status, body) = http::failure_body(&state, Protocol::Responses, failure);
        return (status, axum::Json(body)).into_response();
    }
    if !state.runtime.healthy() {
        return http::error(
            Protocol::Responses,
            StatusCode::SERVICE_UNAVAILABLE,
            "prepared model runtime is unavailable",
        );
    }
    let Ok(ws_permit) = state.ws_slots.clone().try_acquire_owned() else {
        return http::error(
            Protocol::Responses,
            StatusCode::TOO_MANY_REQUESTS,
            "too many active WebSocket connections",
        );
    };
    let msg_limit = state.max_body_bytes.min(WEBSOCKET_MAX_MESSAGE_BYTES);
    let frame_limit = msg_limit.min(WEBSOCKET_MAX_FRAME_BYTES);
    ws.max_message_size(msg_limit)
        .max_frame_size(frame_limit)
        .read_buffer_size(WEBSOCKET_READ_BUFFER_BYTES)
        .on_upgrade(move |socket| {
            serve_socket(
                state,
                socket,
                ws_permit,
                local_max_bytes,
                cache_write_policy,
                admin_authorized,
                owner,
            )
        })
}

fn ws_error_event(status: StatusCode, mut body: Value) -> Value {
    let error = body
        .as_object_mut()
        .and_then(|map| map.remove("error"))
        .unwrap_or(body);
    json!({
        "type": "error",
        "status": status.as_u16(),
        "error": error,
    })
}

async fn send_ws_error(socket: &mut WebSocket, status: StatusCode, body: Value) -> bool {
    let text = ws_error_event(status, body).to_string();
    socket.send(Message::Text(text.into())).await.is_ok()
}

async fn serve_socket(
    state: Arc<HttpState>,
    mut socket: WebSocket,
    _ws_permit: OwnedSemaphorePermit,
    local_max_bytes: usize,
    cache_write_policy: crate::cache::PrefixCacheWritePolicy,
    admin_authorized: bool,
    owner: CallerOwner,
) {
    let mut shutdown = state.shutdown_tx.subscribe();
    let mut local_cache: Option<LocalCacheReservation> = None;
    let mut awaiting_pong = false;
    loop {
        if *shutdown.borrow() {
            let _ = socket.send(Message::Close(None)).await;
            break;
        }
        let idle_wait = if awaiting_pong {
            WEBSOCKET_PONG_TIMEOUT
        } else {
            WEBSOCKET_IDLE_PING_TIMEOUT
        };
        let next = tokio::select! {
            _ = shutdown.changed() => {
                let _ = socket.send(Message::Close(None)).await;
                break;
            }
            _ = tokio::time::sleep(idle_wait) => {
                if awaiting_pong {
                    let _ = socket.send(Message::Close(None)).await;
                    break;
                }
                if socket.send(Message::Ping(Vec::new().into())).await.is_err() {
                    break;
                }
                awaiting_pong = true;
                continue;
            }
            message = socket.recv() => message,
        };
        let Some(Ok(message)) = next else {
            break;
        };
        awaiting_pong = false;
        match message {
            Message::Text(text) => {
                if !handle_text_frame(
                    &state,
                    &mut socket,
                    &mut shutdown,
                    &mut local_cache,
                    local_max_bytes,
                    cache_write_policy,
                    admin_authorized,
                    &owner,
                    text.into(),
                )
                .await
                {
                    break;
                }
            }
            Message::Binary(_) => {
                if !send_ws_error(
                    &mut socket,
                    StatusCode::BAD_REQUEST,
                    Protocol::Responses.error(
                        StatusCode::BAD_REQUEST,
                        "WebSocket frames must be UTF-8 JSON text",
                    ),
                )
                .await
                {
                    break;
                }
            }
            Message::Ping(payload) => {
                if socket.send(Message::Pong(payload)).await.is_err() {
                    break;
                }
            }
            Message::Pong(_) => {}
            Message::Close(_) => break,
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn handle_text_frame(
    state: &Arc<HttpState>,
    socket: &mut WebSocket,
    shutdown: &mut watch::Receiver<bool>,
    local_cache: &mut Option<LocalCacheReservation>,
    local_max_bytes: usize,
    cache_write_policy: crate::cache::PrefixCacheWritePolicy,
    admin_authorized: bool,
    owner: &CallerOwner,
    raw_bytes: axum::body::Bytes,
) -> bool {
    // Admit BEFORE parsing the JSON frame and parse off the HTTP runtime threads (Item 8).
    let ingress = match admit_generation_with_wake(state).await {
        Ok(permit) => permit,
        Err((status, message)) => {
            return send_ws_error(socket, status, Protocol::Responses.error(status, message)).await;
        }
    };
    let parse_bytes = raw_bytes.clone();
    let parsed_result = tokio::task::spawn_blocking(move || {
        crate::security::validate_json_safety(
            &parse_bytes,
            crate::security::MAX_JSON_NESTING_DEPTH,
        )?;
        let parsed: Value = serde_json::from_slice(&parse_bytes).map_err(|error| {
            (
                StatusCode::BAD_REQUEST,
                format!("invalid JSON WebSocket frame: {error}"),
            )
        })?;
        Ok::<Value, (StatusCode, String)>(parsed)
    })
    .await;
    let parsed = match parsed_result {
        Ok(Ok(value)) => value,
        Ok(Err((status, message))) => {
            return send_ws_error(socket, status, Protocol::Responses.error(status, message)).await;
        }
        Err(error) => {
            return send_ws_error(
                socket,
                StatusCode::INTERNAL_SERVER_ERROR,
                Protocol::Responses.error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("WebSocket JSON parse task failed: {error}"),
                ),
            )
            .await;
        }
    };
    let Some(object) = parsed.as_object() else {
        return send_ws_error(
            socket,
            StatusCode::BAD_REQUEST,
            Protocol::Responses.error(
                StatusCode::BAD_REQUEST,
                "WebSocket event must be a JSON object",
            ),
        )
        .await;
    };
    match object.get("type").and_then(Value::as_str) {
        Some("response.create") => {}
        Some("response.cancel") => {
            return send_ws_error(
                socket,
                StatusCode::BAD_REQUEST,
                Protocol::Responses.error(
                    StatusCode::BAD_REQUEST,
                    "no response is currently in progress",
                ),
            )
            .await;
        }
        _ => {
            return send_ws_error(
                socket,
                StatusCode::BAD_REQUEST,
                Protocol::Responses.error(
                    StatusCode::BAD_REQUEST,
                    "unsupported WebSocket event type; expected response.create",
                ),
            )
            .await;
        }
    }
    if object.get("stream") == Some(&Value::Bool(false)) {
        return send_ws_error(
            socket,
            StatusCode::BAD_REQUEST,
            Protocol::Responses.error(
                StatusCode::BAD_REQUEST,
                "stream=false is not supported over WebSocket; WebSocket responses always stream events",
            ),
        )
        .await;
    }
    struct TouchActivityOnDrop<'a>(&'a HttpState);
    impl Drop for TouchActivityOnDrop<'_> {
        fn drop(&mut self) {
            self.0.touch_activity();
        }
    }
    let _activity_guard = TouchActivityOnDrop(state);
    state.runtime.metrics().http_requests[Protocol::Responses.request_metric(false)]
        .fetch_add(1, Ordering::Relaxed);
    let admitted_at = Instant::now();
    let mut first_response = state
        .first_response
        .observe(admitted_at, state.runtime.metrics_handle());
    let ingress_ns = super::observation::monotonic_ns();
    let started = match http::start_generation(
        state.clone(),
        Protocol::Responses,
        http::StartMode::WebSocket,
        http::GenerationIngress {
            bytes: raw_bytes,
            encoding: "identity".into(),
            cache_write_policy,
            admin_authorized,
            owner: owner.clone(),
            trace_enabled: false,
            ingress,
            ws_local_cache: local_cache.as_ref().map(|r| r.entry.clone()),
            admitted_at,
            ingress_ns,
        },
    )
    .await
    {
        http::StartGenerationResult::Started(started) => started,
        http::StartGenerationResult::Error { status, body, .. } => {
            return send_ws_error(socket, status, body).await;
        }
        http::StartGenerationResult::Count(_) => unreachable!(),
    };
    let http::StartedGeneration {
        id,
        mut delivery,
        ..
    } = started;
    // Stage connection-local cache updates until the terminal completion frame
    // has been written to the socket so mid-finish cancellation cannot publish
    // a cancelled response and the loop exits before polling socket.recv() again.
    let mut pending_cache: Option<Arc<CachedResponse>> = None;
    let mut next_sequence: u64 = 0;
    loop {
        tokio::select! {
            _ = shutdown.changed() => {
                drop(delivery);
                let _ = socket.send(Message::Close(None)).await;
                return false;
            }
            event = delivery.next() => {
                match event {
                    Some(http::Delivery::Cached(cached)) => {
                        pending_cache = Some(cached);
                    }
                    Some(http::Delivery::Frame(frame)) => {
                        if super::latency::stream_text(&frame.data) {
                            first_response.output();
                        }
                        if let Some(seq) = frame.data.get("sequence_number").and_then(Value::as_u64) {
                            next_sequence = seq.saturating_add(1);
                        }
                        let terminal = matches!(
                            frame.data.get("type").and_then(Value::as_str),
                            Some("response.completed" | "response.incomplete")
                        );
                        if terminal
                            && let Some(cached) = pending_cache.as_ref()
                            && cached.response.is_some()
                        {
                            state.responses.insert(cached.clone());
                        }
                        if socket
                            .send(Message::Text(frame.data.to_string().into()))
                            .await
                            .is_err()
                        {
                            return false;
                        }
                        if terminal {
                            if let Some(cached) = pending_cache.take() {
                                // `store: true` entries belong exclusively to `state.responses` so
                                // deletion, expiration, and eviction invalidate chaining on this
                                // socket; clear any prior connection-local `store: false` entry.
                                // Drop any prior reservation before reserving the replacement so
                                // global memory accounting stays exact.
                                *local_cache = None;
                                if cached.response.is_none() {
                                    *local_cache = LocalCacheReservation::try_new(
                                        state.ws_local_cache_bytes.clone(),
                                        cached,
                                        local_max_bytes,
                                    );
                                }
                            }
                            while !matches!(
                                delivery.next().await,
                                Some(http::Delivery::Complete(_)) | None
                            ) {}
                            drop(delivery);
                            return true;
                        }
                    }
                    Some(http::Delivery::Failed(error, frame)) => {
                        if state.log_to_stderr {
                            http::log_failure(&id, "websocket", &error);
                        }
                        drop(delivery);
                        return socket
                            .send(Message::Text(frame.data.to_string().into()))
                            .await
                            .is_ok();
                    }
                    Some(http::Delivery::Complete(_)) | None => {
                        return true;
                    }
                }
            }
            incoming = socket.recv() => {
                match incoming {
                    None | Some(Err(_)) | Some(Ok(Message::Close(_))) => {
                        return false;
                    }
                    Some(Ok(Message::Ping(payload))) => {
                        if socket.send(Message::Pong(payload)).await.is_err() {
                            return false;
                        }
                    }
                    Some(Ok(Message::Pong(_))) => {}
                    Some(Ok(Message::Binary(_))) => {
                        if !send_ws_error(
                            socket,
                            StatusCode::BAD_REQUEST,
                            Protocol::Responses.error(
                                StatusCode::BAD_REQUEST,
                                "WebSocket frames must be UTF-8 JSON text",
                            ),
                        )
                        .await
                        {
                            return false;
                        }
                    }
                    Some(Ok(Message::Text(mid_text))) => {
                        let is_cancel = mid_text.len() <= 4096
                            && crate::security::validate_json_safety(mid_text.as_bytes(), 8).is_ok()
                            && serde_json::from_str::<Value>(mid_text.as_str())
                                .ok()
                                .and_then(|v| v.get("type").and_then(Value::as_str).map(|t| t == "response.cancel"))
                                .unwrap_or(false);
                        if is_cancel {
                            drop(delivery);
                            let cancelled = json!({
                                "type": "response.cancelled",
                                "sequence_number": next_sequence,
                                "response": {
                                    "id": id,
                                    "object": "response",
                                    "status": "cancelled",
                                }
                            });
                            return socket
                                .send(Message::Text(cancelled.to_string().into()))
                                .await
                                .is_ok();
                        }
                        if !send_ws_error(
                            socket,
                            StatusCode::BAD_REQUEST,
                            Protocol::Responses.error(
                                StatusCode::BAD_REQUEST,
                                "a response is already in progress on this WebSocket connection",
                            ),
                        )
                        .await
                        {
                            return false;
                        }
                    }
                }
            }
        }
    }
}
