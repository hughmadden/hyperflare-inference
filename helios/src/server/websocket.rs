/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Persistent WebSocket transport for `GET /v1/responses` with connection-local
//! continuation state (`previous_response_id`) dropped on disconnect.

use super::{
    HttpState, admit_generation_with_wake, check_browser_origin_headers, http, protocol::Protocol,
    responses::CachedResponse,
};
use crate::security::CallerOwner;
use axum::{
    extract::{
        State,
        ws::{Message, WebSocket, WebSocketUpgrade, rejection::WebSocketUpgradeRejection},
    },
    http::{HeaderMap, StatusCode, Uri},
    response::{IntoResponse, Response},
};
use futures_util::StreamExt;
use serde_json::{Value, json};
use std::{
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, watch};

/// Maximum memory retained in a single WebSocket connection's 1-entry cache for
/// `store: false` responses.
const WEBSOCKET_LOCAL_MAX_BYTES: usize = 64 * 1024 * 1024;
/// Maximum combined memory retained across all active WebSocket connection-local caches.
pub(super) const WEBSOCKET_GLOBAL_MAX_BYTES: usize = 256 * 1024 * 1024;
const WEBSOCKET_MIN_CONNECTIONS: usize = 16;
const WEBSOCKET_MAX_CONNECTIONS: usize = 256;
pub(super) const WEBSOCKET_IDLE_TIMEOUT: Duration = Duration::from_secs(60);
pub(super) const WEBSOCKET_PING_TIMEOUT: Duration = Duration::from_secs(30);
/// Bound per-frame and per-message tungstenite allocations (Item 9).
const WEBSOCKET_MAX_FRAME_BYTES: usize = 1024 * 1024;
const WEBSOCKET_MAX_MESSAGE_BYTES: usize = 4 * 1024 * 1024;
const WEBSOCKET_READ_BUFFER_BYTES: usize = 8 * 1024;

/// Concurrency and connection-local cache byte budgets shared across WebSocket sessions.
pub(super) struct WebSocketLimits {
    slots: Arc<Semaphore>,
    #[cfg(test)]
    max_connections: usize,
    global_cache_bytes: AtomicUsize,
    global_cache_max_bytes: usize,
}

impl Default for WebSocketLimits {
    fn default() -> Self {
        Self::new(WEBSOCKET_MAX_CONNECTIONS, WEBSOCKET_GLOBAL_MAX_BYTES)
    }
}

impl WebSocketLimits {
    pub(super) fn new(max_connections: usize, global_cache_max_bytes: usize) -> Self {
        let max_connections = max_connections.max(1);
        Self {
            slots: Arc::new(Semaphore::new(max_connections)),
            #[cfg(test)]
            max_connections,
            global_cache_bytes: AtomicUsize::new(0),
            global_cache_max_bytes,
        }
    }

    pub(super) fn for_http_connections(max_http_connections: usize) -> Self {
        let max_websockets = (max_http_connections / 2)
            .clamp(WEBSOCKET_MIN_CONNECTIONS, WEBSOCKET_MAX_CONNECTIONS);
        Self::new(max_websockets, WEBSOCKET_GLOBAL_MAX_BYTES)
    }

    fn try_acquire(&self) -> std::result::Result<OwnedSemaphorePermit, ()> {
        self.slots.clone().try_acquire_owned().map_err(|_| ())
    }

    fn try_reserve_cache(&self, bytes: usize) -> bool {
        self.global_cache_bytes
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |used| {
                used.checked_add(bytes)
                    .filter(|total| *total <= self.global_cache_max_bytes)
            })
            .is_ok()
    }

    fn release_cache(&self, bytes: usize) {
        if bytes > 0 {
            self.global_cache_bytes.fetch_sub(bytes, Ordering::Release);
        }
    }

    #[cfg(test)]
    pub(super) fn active_connections(&self) -> usize {
        self.max_connections
            .saturating_sub(self.slots.available_permits())
    }

    #[cfg(test)]
    pub(super) fn cached_bytes(&self) -> usize {
        self.global_cache_bytes.load(Ordering::Acquire)
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct WebSocketTimeouts {
    pub(super) idle_timeout: Duration,
    pub(super) ping_timeout: Duration,
}

impl Default for WebSocketTimeouts {
    fn default() -> Self {
        Self {
            idle_timeout: WEBSOCKET_IDLE_TIMEOUT,
            ping_timeout: WEBSOCKET_PING_TIMEOUT,
        }
    }
}

/// Holds one WebSocket connection's `store: false` continuation entry and accounts its
/// bytes against the server-wide WebSocket cache budget until cleared or dropped.
struct LocalCacheSlot {
    limits: Arc<WebSocketLimits>,
    entry: Option<Arc<CachedResponse>>,
    reserved_bytes: usize,
    local_max_bytes: usize,
}

impl LocalCacheSlot {
    fn new(limits: Arc<WebSocketLimits>, local_max_bytes: usize) -> Self {
        Self {
            limits,
            entry: None,
            reserved_bytes: 0,
            local_max_bytes,
        }
    }

    fn get(&self) -> Option<Arc<CachedResponse>> {
        self.entry.clone()
    }

    fn clear(&mut self) {
        let released = std::mem::take(&mut self.reserved_bytes);
        self.entry = None;
        self.limits.release_cache(released);
    }

    fn replace(&mut self, cached: Arc<CachedResponse>) {
        // Release the prior entry before checking the global budget so replacing
        // a connection's entry cannot double-count its memory.
        self.clear();
        // `store: true` entries belong exclusively to `state.responses` so deletion,
        // expiration, and eviction invalidate chaining on this socket.
        if cached.response.is_some() || cached.estimated_bytes > self.local_max_bytes {
            return;
        }
        let bytes = cached.estimated_bytes;
        if self.limits.try_reserve_cache(bytes) {
            self.reserved_bytes = bytes;
            self.entry = Some(cached);
        }
    }
}

impl Drop for LocalCacheSlot {
    fn drop(&mut self) {
        self.clear();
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
    headers: HeaderMap,
    uri: Uri,
    extensions: axum::http::Extensions,
    upgrade: std::result::Result<WebSocketUpgrade, WebSocketUpgradeRejection>,
) -> Response {
    let uri_authority = uri.authority().map(axum::http::uri::Authority::as_str);
    let admin_authorized = super::overlays::is_admin_authorized_headers(
        &state,
        &extensions,
        &headers,
        uri_authority,
    );
    responses_websocket_inner(
        state,
        &headers,
        uri_authority,
        admin_authorized,
        upgrade,
        WEBSOCKET_LOCAL_MAX_BYTES,
        WebSocketTimeouts::default(),
    )
    .await
}

#[cfg(test)]
pub(super) async fn responses_websocket_with_limits(
    state: Arc<HttpState>,
    headers: &HeaderMap,
    uri_authority: Option<&str>,
    upgrade: std::result::Result<WebSocketUpgrade, WebSocketUpgradeRejection>,
    local_max_bytes: usize,
    timeouts: WebSocketTimeouts,
) -> Response {
    responses_websocket_inner(
        state,
        headers,
        uri_authority,
        false,
        upgrade,
        local_max_bytes,
        timeouts,
    )
    .await
}

async fn responses_websocket_inner(
    state: Arc<HttpState>,
    headers: &HeaderMap,
    uri_authority: Option<&str>,
    admin_authorized: bool,
    upgrade: std::result::Result<WebSocketUpgrade, WebSocketUpgradeRejection>,
    local_max_bytes: usize,
    timeouts: WebSocketTimeouts,
) -> Response {
    if state.qos.is_some() {
        return super::managed::unsupported_route().await;
    }
    // Reject cross-origin browser upgrades before completing the handshake
    // regardless of API key configuration.
    if check_browser_origin_headers(headers, uri_authority, &state.allowed_origins).is_err() {
        return http::error(
            Protocol::Responses,
            StatusCode::FORBIDDEN,
            "cross-origin WebSocket upgrade rejected; configure --allow-origin",
        );
    }
    let Ok(ws) = upgrade else {
        return non_websocket_error();
    };
    let cache_write_policy = http::parse_cache_control_write_policy(headers);
    let owner = CallerOwner::from_headers(headers, state.owner_header.as_ref());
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
    let Ok(ws_permit) = state.websockets.try_acquire() else {
        return http::error(
            Protocol::Responses,
            StatusCode::TOO_MANY_REQUESTS,
            "maximum concurrent WebSocket connections reached",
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
                timeouts,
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

async fn close_socket(socket: &mut WebSocket) {
    let _ = tokio::time::timeout(Duration::from_secs(1), socket.send(Message::Close(None))).await;
}

async fn serve_socket(
    state: Arc<HttpState>,
    mut socket: WebSocket,
    _ws_permit: OwnedSemaphorePermit,
    local_max_bytes: usize,
    timeouts: WebSocketTimeouts,
    cache_write_policy: crate::cache::PrefixCacheWritePolicy,
    admin_authorized: bool,
    owner: CallerOwner,
) {
    let mut shutdown = state.shutdown_tx.subscribe();
    let mut local_cache = LocalCacheSlot::new(state.websockets.clone(), local_max_bytes);
    let mut awaiting_pong = false;
    let mut deadline = tokio::time::Instant::now() + timeouts.idle_timeout;
    loop {
        if *shutdown.borrow() {
            close_socket(&mut socket).await;
            break;
        }
        let next = tokio::select! {
            _ = shutdown.changed() => {
                close_socket(&mut socket).await;
                break;
            }
            _ = tokio::time::sleep_until(deadline) => {
                if !awaiting_pong {
                    match tokio::time::timeout(
                        timeouts.ping_timeout,
                        socket.send(Message::Ping(axum::body::Bytes::new())),
                    )
                    .await
                    {
                        Ok(Ok(())) => {}
                        Ok(Err(_)) | Err(_) => break,
                    }
                    awaiting_pong = true;
                    deadline = tokio::time::Instant::now() + timeouts.ping_timeout;
                    continue;
                }
                close_socket(&mut socket).await;
                break;
            }
            message = socket.recv() => message,
        };
        let Some(Ok(message)) = next else {
            break;
        };
        awaiting_pong = false;
        deadline = tokio::time::Instant::now() + timeouts.idle_timeout;
        match message {
            Message::Text(text) => {
                if !handle_text_frame(
                    &state,
                    &mut socket,
                    &mut shutdown,
                    &mut local_cache,
                    cache_write_policy,
                    admin_authorized,
                    &owner,
                    text.into(),
                )
                .await
                {
                    break;
                }
                awaiting_pong = false;
                deadline = tokio::time::Instant::now() + timeouts.idle_timeout;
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
    local_cache: &mut LocalCacheSlot,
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
            ws_local_cache: local_cache.get(),
            admitted_at,
            ingress_ns,
            qos: None,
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
                close_socket(socket).await;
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
                                local_cache.replace(cached);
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
