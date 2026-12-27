/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Signed Inference QoS v1 HTTP ingress, route lockdown, fail-closed admin separation,
//! and bounded streaming uploads.

#[cfg(test)]
mod tests;

use super::{
    ActivityTouchGuard, HttpState, ServerConfig, admin_authorize, admit_control, admit_telemetry,
    admit_verified_signed_generation, authorize, cache_reset_handler,
    check_signed_ingress_available, health, http, metrics, models, observation, observatory,
    overlays, protocol::Protocol, sleep_handler, sleep_status_handler, traces, wake_up_handler,
};
use crate::{
    AdmissionError, Error, Result,
    model::{CoreCapabilities, Modality, ModelConfig},
    qos::signed::{
        Denial, Gate, InTransitScopeGuard, InTransitScopes, MAX_BODY_BYTES, MAX_HEADER_BYTES,
        VerifierConfig,
    },
};
use axum::{
    Router,
    extract::{DefaultBodyLimit, Request, State},
    http::{HeaderMap, HeaderValue, Method, StatusCode, header},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use futures_util::StreamExt;
use std::{
    collections::HashSet,
    fmt,
    net::SocketAddr,
    sync::{Arc, atomic::Ordering},
    time::{Duration, Instant},
};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

/// Request header carrying a per-attempt signed QoS v1 grant (`<payload>.<signature>`).
pub(super) const PROOF_HEADER: &str = "x-inference-qos";
/// Response header advertising this listener boot's random audience on successful `GET /health`.
pub(super) const AUDIENCE_HEADER: &str = "x-inference-qos-audience";
/// Raw request body threshold above which an upload requires a large-upload permit and runs
/// SHA-256, Ed25519, and strict JSON verification off the async event loop.
pub(super) const SMALL_BODY_BYTES: usize = 256 * 1024;
/// Maximum simultaneous request-body uploads buffered for verification on one listener.
pub(super) const MAX_UPLOADS: usize = 64;
/// Maximum simultaneous request-body uploads larger than [`SMALL_BODY_BYTES`].
pub(super) const MAX_LARGE_UPLOADS: usize = 2;
/// Maximum duration allowed to receive the complete signed request body.
pub(super) const BODY_READ_TIMEOUT: Duration = Duration::from_secs(60);

const MAX_CONTENT_LENGTH_DIGITS: usize = 20;
const INITIAL_BUFFER_CAP: usize = 64 * 1024;

/// True when two socket addresses refer to the same canonical IP and non-zero port
/// (including IPv4-mapped IPv6 addresses such as `[::ffff:127.0.0.1]`).
///
/// Ephemeral `:0` binds never collide pre-bind because the OS assigns distinct ports;
/// post-bind collision is enforced by [`validate_post_bind_admin_port`].
pub(super) fn same_canonical_socket(a: SocketAddr, b: SocketAddr) -> bool {
    a.port() != 0
        && (a == b || (a.ip().to_canonical() == b.ip().to_canonical() && a.port() == b.port()))
}

/// Post-bind collision check ensuring that even with `:0` ephemeral binds or distinct
/// loopback IPs (`127.0.0.1` vs `127.0.0.2`), a separated Signed QoS admin listener
/// never shares a port with the main QoS listener.
pub(super) fn validate_post_bind_admin_port(
    address: SocketAddr,
    admin_addr: SocketAddr,
) -> Result<()> {
    if admin_addr == address || admin_addr.port() == address.port() {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!(
                "signed QoS admin listener ({admin_addr}) must not share port with main listener ({address})"
            ),
        ));
    }
    Ok(())
}

/// Two-tier upload concurrency limiter enforcing bounded raw input buffering before JSON
/// parsing, prompt preparation, or worker admission.
///
/// With defaults (`64` total, `2` large up to `64 MiB`, remaining `62` up to `256 KiB`),
/// aggregate raw upload memory is bounded at `143.5 MiB` per listener.
pub(super) struct UploadLimiter {
    total: Arc<Semaphore>,
    large: Arc<Semaphore>,
    small_body_bytes: usize,
    max_body_bytes: usize,
    read_timeout: Duration,
}

impl UploadLimiter {
    pub(super) fn new(max_body_bytes: usize) -> Self {
        Self::with_limits(
            MAX_UPLOADS,
            MAX_LARGE_UPLOADS,
            SMALL_BODY_BYTES,
            max_body_bytes.min(MAX_BODY_BYTES),
            BODY_READ_TIMEOUT,
        )
    }

    fn with_limits(
        max_uploads: usize,
        max_large_uploads: usize,
        small_body_bytes: usize,
        max_body_bytes: usize,
        read_timeout: Duration,
    ) -> Self {
        Self {
            total: Arc::new(Semaphore::new(max_uploads)),
            large: Arc::new(Semaphore::new(max_large_uploads)),
            small_body_bytes,
            max_body_bytes: max_body_bytes.min(MAX_BODY_BYTES),
            read_timeout,
        }
    }

    pub(super) fn max_body_bytes(&self) -> usize {
        self.max_body_bytes
    }

    pub(super) fn small_body_bytes(&self) -> usize {
        self.small_body_bytes
    }

    fn try_acquire(&self) -> std::result::Result<UploadReservation, UploadError> {
        let total = self
            .total
            .clone()
            .try_acquire_owned()
            .map_err(|_| UploadError::Unavailable("too many concurrent signed QoS uploads"))?;
        Ok(UploadReservation {
            _total: total,
            large: None,
        })
    }

    #[cfg(test)]
    fn available_total(&self) -> usize {
        self.total.available_permits()
    }

    #[cfg(test)]
    fn available_large(&self) -> usize {
        self.large.available_permits()
    }
}

/// RAII upload slot reservation released when body verification completes, fails, times out,
/// or is cancelled.
struct UploadReservation {
    _total: OwnedSemaphorePermit,
    large: Option<OwnedSemaphorePermit>,
}

impl UploadReservation {
    fn promote_large(&mut self, limiter: &UploadLimiter) -> std::result::Result<(), UploadError> {
        if self.large.is_some() {
            return Ok(());
        }
        let permit = limiter
            .large
            .clone()
            .try_acquire_owned()
            .map_err(|_| UploadError::Unavailable("too many concurrent large signed QoS uploads"))?;
        self.large = Some(permit);
        Ok(())
    }
}

/// Verified signed QoS ingress payload carried from `managed::chat_completions`
/// through HTTP preparation and worker enqueue.
pub(super) struct SignedQosIngress {
    pub(super) grant: crate::qos::Grant,
    pub(super) vip_slots: usize,
    pub(super) in_transit_guard: Arc<InTransitScopeGuard>,
    pub(super) in_transit_tracker: InTransitScopes,
}

/// Per-listener signed QoS ingress state owned by [`HttpState`].
pub(crate) struct ManagedQos {
    gate: Arc<Gate>,
    vip_slots: usize,
    allowed_targets: Arc<HashSet<String>>,
    uploads: UploadLimiter,
    #[cfg(test)]
    before_blocking_verify: Option<Arc<dyn Fn() + Send + Sync>>,
}

impl fmt::Debug for ManagedQos {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ManagedQos")
            .field("gate", &self.gate)
            .field("vip_slots", &self.vip_slots)
            .field("allowed_targets", &self.allowed_targets.len())
            .field("max_body_bytes", &self.uploads.max_body_bytes)
            .finish()
    }
}

impl ManagedQos {
    /// Validates protected startup invariants and mints a fresh listener audience.
    pub(super) fn from_config(
        verifier: &VerifierConfig,
        config: &ServerConfig,
        model: &ModelConfig,
        capabilities: &CoreCapabilities,
        aliases: &models::ModelAliases,
    ) -> Result<Self> {
        validate_startup(verifier, config, model, capabilities, aliases)?;
        let gate = Arc::new(Gate::new(verifier)?);
        let allowed_targets = Arc::new(verifier.targets().keys().cloned().collect());
        let uploads = UploadLimiter::new(config.max_body_bytes.min(MAX_BODY_BYTES));
        Ok(Self {
            gate,
            vip_slots: verifier.vip_slots(),
            allowed_targets,
            uploads,
            #[cfg(test)]
            before_blocking_verify: None,
        })
    }

    pub(super) fn audience(&self) -> &str {
        self.gate.audience()
    }

    pub(crate) fn vip_slots(&self) -> usize {
        self.vip_slots
    }

    pub(crate) fn in_transit_tracker(&self) -> crate::qos::signed::InTransitScopes {
        self.gate.in_transit_tracker()
    }

    pub(super) fn allowed_targets(&self) -> &HashSet<String> {
        &self.allowed_targets
    }

    pub(super) fn max_body_bytes(&self) -> usize {
        self.uploads.max_body_bytes()
    }

    #[cfg(test)]
    fn for_test(verifier: &VerifierConfig, uploads: UploadLimiter) -> Self {
        Self {
            gate: Arc::new(Gate::new(verifier).unwrap()),
            vip_slots: verifier.vip_slots(),
            allowed_targets: Arc::new(verifier.targets().keys().cloned().collect()),
            uploads,
            before_blocking_verify: None,
        }
    }
}

/// Validates pre-runtime protected startup invariants that do not depend on startup
/// `--lora-overlay` aliases: canonical loopback binding, fail-closed `--admin-bind`
/// separation, text-only output modality, VIP slot headroom, and non-empty verifier targets.
pub(super) fn validate_startup_pre_runtime(
    verifier: &VerifierConfig,
    config: &ServerConfig,
    model: &ModelConfig,
    capabilities: &CoreCapabilities,
) -> Result<()> {
    if !config.bind.ip().to_canonical().is_loopback() {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!(
                "signed QoS mode requires a loopback bind address, got {}",
                config.bind
            ),
        ));
    }
    if let Some(admin_bind) = config.admin_bind {
        if !admin_bind.ip().to_canonical().is_loopback() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "signed QoS admin_bind must use a loopback IP address, got {admin_bind}"
                ),
            ));
        }
        if same_canonical_socket(admin_bind, config.bind) {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "signed QoS listener ({}) cannot share a socket with --admin-bind ({admin_bind})",
                    config.bind
                ),
            ));
        }
        if config.admin_api_key.as_deref().is_none_or(str::is_empty) {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "signed QoS with --admin-bind requires --admin-api-key-file",
            ));
        }
    }
    if !model.contract.has_text()
        || model.contract.has_diffusion()
        || !capabilities.produces(Modality::Text)
    {
        return Err(Error::admission(
            AdmissionError::Feature,
            "signed QoS mode supports text-output cores only",
        ));
    }
    if verifier.vip_slots() >= model.limits.max_active {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!(
                "signed QoS vip_slots ({}) must be less than model max_active ({})",
                verifier.vip_slots(),
                model.limits.max_active
            ),
        ));
    }
    if verifier.targets().is_empty() {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "signed QoS verifier targets must not be empty",
        ));
    }
    Ok(())
}

/// Validates canonical loopback binding, fail-closed `--admin-bind` separation, text-only
/// output modality, VIP slot headroom, and verifier target aliases against the real model
/// and alias names (including dynamic `--lora-overlay` startup aliases) served by this instance.
pub(super) fn validate_startup(
    verifier: &VerifierConfig,
    config: &ServerConfig,
    model: &ModelConfig,
    capabilities: &CoreCapabilities,
    aliases: &models::ModelAliases,
) -> Result<()> {
    validate_startup_pre_runtime(verifier, config, model, capabilities)?;
    let allowed_aliases: HashSet<&str> = if aliases.is_configured() {
        aliases
            .aliases()
            .iter()
            .map(|alias| alias.name.as_str())
            .filter(|name| !name.is_empty())
            .collect()
    } else {
        std::iter::once(model.model_id.as_str())
            .chain(config.served_names.iter().map(String::as_str))
            .chain(aliases.aliases().iter().map(|alias| alias.name.as_str()))
            .filter(|name| !name.is_empty())
            .collect()
    };
    for alias in verifier.targets().keys() {
        if !allowed_aliases.contains(alias.as_str()) {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "signed QoS verifier target alias {alias:?} does not match any served model or alias name"
                ),
            ));
        }
    }
    Ok(())
}

/// Builds the locked-down HTTP router for signed QoS mode.
///
/// Only exact `GET /health`, `GET /metrics`, `GET /v1/models` (filtered strictly to
/// `VerifierConfig::targets`), signed `POST /v1/chat/completions`, and authenticated
/// exact `/v1/streams/*` routes are exposed.
/// All other paths (including `/admin/*`, `/v1/sleep`, `/v1/wake_up`, `/v1/cache/reset`,
/// `/v1/worker`, `/v1/responses`, `/v1/messages`, `/v1/completions`, `/v1/images/*`,
/// gRPC), methods, trailing slashes, WebSocket upgrades, model POST aliases, and
/// unallowlisted query strings fail closed with HTTP 404 before authentication,
/// wake, or ingress admission.
pub(super) fn router(
    state: Arc<HttpState>,
    served_names: &[String],
    max_body_bytes: usize,
) -> Router {
    if !served_names.is_empty() {
        state
            .aliases
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .sync_served_names(served_names);
    }

    let models_only = Router::new()
        .route("/v1/models", get(models_list))
        .route_layer(middleware::from_fn_with_state(state.clone(), admit_control))
        .route_layer(middleware::from_fn_with_state(state.clone(), authorize))
        .route_layer(middleware::from_fn(only_exact_get_models));

    let chat_only = Router::new()
        .route("/v1/chat/completions", post(chat_completions))
        .route_layer(middleware::from_fn_with_state(state.clone(), authorize))
        .route_layer(middleware::from_fn(only_exact_post_chat));

    let health_only = Router::new()
        .route("/health", get(health))
        .route_layer(middleware::from_fn(only_exact_get_health));

    let metrics_only = Router::new()
        .route("/metrics", get(metrics))
        .route_layer(middleware::from_fn_with_state(
            state.clone(),
            admit_telemetry,
        ))
        .route_layer(middleware::from_fn(only_exact_get_metrics));

    let streams_control = crate::stream::http::control_router(state.clone())
        .route_layer(middleware::from_fn_with_state(state.clone(), admit_control))
        .route_layer(middleware::from_fn_with_state(state.clone(), authorize))
        .route_layer(middleware::from_fn(
            crate::stream::http::only_exact_managed_streams,
        ));
    // Generation routes enforce signed Ed25519 QoS admission inside their handlers
    // instead of the control semaphore, matching POST /v1/chat/completions.
    let streams_generation = crate::stream::http::generation_router(state.clone())
        .route_layer(middleware::from_fn_with_state(state.clone(), authorize))
        .route_layer(middleware::from_fn(
            crate::stream::http::only_exact_managed_streams,
        ));

    Router::new()
        .merge(models_only)
        .merge(chat_only)
        .merge(streams_control)
        .merge(streams_generation)
        .merge(health_only)
        .merge(metrics_only)
        .method_not_allowed_fallback(unsupported_route)
        .fallback(unsupported_route)
        .layer(DefaultBodyLimit::max(max_body_bytes.min(MAX_BODY_BYTES)))
        .with_state(state)
}

/// Builds the separated admin-only HTTP router mounted exclusively on a distinct
/// loopback `--admin-bind` socket when Signed QoS mode is enabled.
///
/// Mounts ONLY `/admin/*` overlay/observatory/trace routes, `/v1/sleep`, `/v1/wake_up`,
/// `/v1/cache/reset` (all behind `require_loopback_peer` + `admin_authorize` + `admit_control`),
/// and read-only `GET /health` + `GET /metrics`. Never mounts `/v1/chat/completions` or any
/// other serving route, preventing any QoS bypass via the admin listener.
pub(super) fn admin_only_router(state: Arc<HttpState>) -> Router {
    let control = Router::new()
        .route("/v1/sleep", get(sleep_status_handler).post(sleep_handler))
        .route("/v1/wake_up", post(wake_up_handler))
        .route("/v1/cache/reset", post(cache_reset_handler))
        .with_state(state.clone())
        .route_layer(middleware::from_fn_with_state(state.clone(), admit_control))
        .route_layer(middleware::from_fn_with_state(state.clone(), admin_authorize))
        .route_layer(middleware::from_fn(overlays::require_loopback_peer));

    let telemetry = Router::new()
        .route("/metrics", get(metrics))
        .with_state(state.clone())
        .route_layer(middleware::from_fn_with_state(
            state.clone(),
            admit_telemetry,
        ))
        .route_layer(middleware::from_fn(overlays::require_loopback_peer))
        .route_layer(middleware::from_fn(only_exact_get_metrics));

    let health_only = Router::new()
        .route("/health", get(health))
        .with_state(state.clone())
        .route_layer(middleware::from_fn(overlays::require_loopback_peer))
        .route_layer(middleware::from_fn(only_exact_get_health));

    Router::new()
        .merge(overlays::admin_router(state.clone()))
        .merge(observatory::admin_router(state.clone()))
        .merge(traces::admin_router(state))
        .merge(control)
        .merge(telemetry)
        .merge(health_only)
        .method_not_allowed_fallback(unsupported_route)
        .fallback(unsupported_route)
}

async fn models_list(State(state): State<Arc<HttpState>>) -> Response {
    let Some(qos) = state.qos.as_ref() else {
        return unsupported_route().await;
    };
    let catalog = state
        .aliases
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .catalog();
    catalog.list_filtered(qos.allowed_targets()).into_response()
}

pub(super) async fn unsupported_route() -> Response {
    http::error(
        Protocol::Chat,
        StatusCode::NOT_FOUND,
        "endpoint is not available when signed QoS mode is enabled",
    )
}

/// Inserts `X-Inference-QoS-Audience` on a healthy `GET /health` response when managed QoS is active.
pub(super) fn attach_audience_header(state: &HttpState, response: &mut Response) {
    if let Some(qos) = &state.qos
        && let Ok(value) = HeaderValue::from_str(qos.audience())
    {
        response.headers_mut().insert(AUDIENCE_HEADER, value);
    }
}

async fn only_exact_get_models(request: Request, next: Next) -> Response {
    if request.method() != Method::GET
        || request.uri().path() != "/v1/models"
        || request.uri().query().is_some()
    {
        return unsupported_route().await;
    }
    next.run(request).await
}

async fn only_exact_post_chat(request: Request, next: Next) -> Response {
    if request.method() != Method::POST
        || request.uri().path() != "/v1/chat/completions"
        || request.uri().query().is_some()
    {
        return unsupported_route().await;
    }
    next.run(request).await
}

async fn only_exact_get_health(request: Request, next: Next) -> Response {
    if request.method() != Method::GET
        || request.uri().path() != "/health"
        || request.uri().query().is_some()
    {
        return unsupported_route().await;
    }
    next.run(request).await
}

async fn only_exact_get_metrics(request: Request, next: Next) -> Response {
    if request.method() != Method::GET || request.uri().path() != "/metrics" {
        return unsupported_route().await;
    }
    next.run(request).await
}

enum UploadError {
    BadRequest(&'static str),
    TooLarge(&'static str),
    Timeout(&'static str),
    Unavailable(&'static str),
}

impl UploadError {
    fn into_response(self) -> Response {
        let (status, message) = match self {
            Self::BadRequest(msg) => (StatusCode::BAD_REQUEST, msg),
            Self::TooLarge(msg) => (StatusCode::PAYLOAD_TOO_LARGE, msg),
            Self::Timeout(msg) => (StatusCode::REQUEST_TIMEOUT, msg),
            Self::Unavailable(msg) => (StatusCode::SERVICE_UNAVAILABLE, msg),
        };
        http::error(Protocol::Chat, status, message)
    }
}

pub(crate) fn extract_proof_header(headers: &HeaderMap) -> std::result::Result<Vec<u8>, Response> {
    let mut values = headers.get_all(PROOF_HEADER).iter();
    let Some(first) = values.next() else {
        return Err(http::error(
            Protocol::Chat,
            StatusCode::FORBIDDEN,
            "missing X-Inference-QoS header",
        ));
    };
    if values.next().is_some() {
        return Err(http::error(
            Protocol::Chat,
            StatusCode::FORBIDDEN,
            "duplicate X-Inference-QoS header",
        ));
    }
    let bytes = first.as_bytes();
    if bytes.is_empty() || bytes.len() > MAX_HEADER_BYTES {
        return Err(http::error(
            Protocol::Chat,
            StatusCode::FORBIDDEN,
            "invalid X-Inference-QoS header length",
        ));
    }
    Ok(bytes.to_vec())
}

pub(crate) fn validate_managed_headers(
    headers: &HeaderMap,
    has_backend_api_key: bool,
) -> std::result::Result<Option<u64>, Response> {
    if headers.get_all(header::CONTENT_ENCODING).iter().next().is_some() {
        return Err(http::error(
            Protocol::Chat,
            StatusCode::BAD_REQUEST,
            "Content-Encoding is not permitted for signed QoS requests",
        ));
    }
    let auth_count = headers.get_all(header::AUTHORIZATION).iter().count();
    if headers.get_all("x-api-key").iter().next().is_some()
        || headers
            .get_all(header::PROXY_AUTHORIZATION)
            .iter()
            .next()
            .is_some()
        || auth_count > usize::from(has_backend_api_key)
    {
        return Err(http::error(
            Protocol::Chat,
            StatusCode::BAD_REQUEST,
            "client credential headers are not permitted for signed QoS requests",
        ));
    }
    parse_content_length(headers).map_err(UploadError::into_response)
}

fn parse_content_length(headers: &HeaderMap) -> std::result::Result<Option<u64>, UploadError> {
    let mut declared: Option<u64> = None;
    for value in headers.get_all(header::CONTENT_LENGTH) {
        let bytes = value.as_bytes();
        if bytes.is_empty()
            || bytes.len() > MAX_CONTENT_LENGTH_DIGITS
            || !bytes.iter().all(u8::is_ascii_digit)
        {
            return Err(UploadError::BadRequest("invalid Content-Length header"));
        }
        let parsed = std::str::from_utf8(bytes)
            .ok()
            .and_then(|text| text.parse::<u64>().ok())
            .ok_or(UploadError::BadRequest("invalid Content-Length header"))?;
        if let Some(prev) = declared
            && prev != parsed
        {
            return Err(UploadError::BadRequest("conflicting Content-Length headers"));
        }
        declared = Some(parsed);
    }
    Ok(declared)
}

async fn read_bounded_body(
    body: axum::body::Body,
    declared_len: Option<u64>,
    limiter: &UploadLimiter,
    reservation: &mut UploadReservation,
) -> std::result::Result<Vec<u8>, UploadError> {
    let max_bytes = limiter.max_body_bytes as u64;
    let small_bytes = limiter.small_body_bytes as u64;

    if let Some(len) = declared_len {
        if len > max_bytes {
            return Err(UploadError::TooLarge(
                "signed QoS request body exceeds maximum size",
            ));
        }
        if len > small_bytes {
            reservation.promote_large(limiter)?;
        }
    }

    let hint_lower = http_body_size_hint_lower(&body);
    if hint_lower > max_bytes {
        return Err(UploadError::TooLarge(
            "signed QoS request body exceeds maximum size",
        ));
    }
    if hint_lower > small_bytes {
        reservation.promote_large(limiter)?;
    }

    let initial_cap = declared_len
        .map(|len| (len as usize).min(INITIAL_BUFFER_CAP))
        .unwrap_or(0);
    let mut raw = Vec::with_capacity(initial_cap);
    let read_result = tokio::time::timeout(limiter.read_timeout, async {
        let mut stream = body.into_data_stream();
        while let Some(frame) = stream.next().await {
            let chunk = frame.map_err(|_| UploadError::BadRequest("failed to read request body"))?;
            let next_len = raw
                .len()
                .checked_add(chunk.len())
                .ok_or(UploadError::TooLarge(
                    "signed QoS request body exceeds maximum size",
                ))?;
            if next_len > limiter.max_body_bytes {
                return Err(UploadError::TooLarge(
                    "signed QoS request body exceeds maximum size",
                ));
            }
            if next_len > limiter.small_body_bytes {
                reservation.promote_large(limiter)?;
            }
            raw.extend_from_slice(&chunk);
        }
        Ok(())
    })
    .await;

    match read_result {
        Ok(Ok(())) => {}
        Ok(Err(err)) => return Err(err),
        Err(_) => return Err(UploadError::Timeout("request body read timed out")),
    }

    if let Some(expected) = declared_len
        && raw.len() as u64 != expected
    {
        return Err(UploadError::BadRequest(
            "request body length does not match Content-Length",
        ));
    }

    Ok(raw)
}

fn http_body_size_hint_lower(body: &axum::body::Body) -> u64 {
    axum::body::HttpBody::size_hint(body).lower()
}

fn denial_response(denial: Denial) -> Response {
    let status = match denial {
        Denial::Forbidden => StatusCode::FORBIDDEN,
        Denial::BadRequest => StatusCode::BAD_REQUEST,
        Denial::TooLarge => StatusCode::PAYLOAD_TOO_LARGE,
        Denial::Unavailable => StatusCode::SERVICE_UNAVAILABLE,
    };
    http::error(Protocol::Chat, status, denial)
}

pub(crate) async fn admit_signed_stream_request(
    state: &Arc<HttpState>,
    request: Request,
    need_generation: bool,
) -> std::result::Result<
    (
        Vec<u8>,
        Option<(
            crate::qos::Grant,
            Arc<InTransitScopeGuard>,
            Arc<tokio::sync::OwnedSemaphorePermit>,
        )>,
        crate::security::CallerOwner,
        crate::cache::PrefixCacheWritePolicy,
    ),
    Response,
> {
    let cache_write_policy = http::parse_cache_control_write_policy(request.headers());
    let Some(qos) = state.qos.as_ref() else {
        let owner = crate::security::CallerOwner::from_headers(
            request.headers(),
            state.owner_header.as_ref(),
        );
        let bytes = axum::body::to_bytes(request.into_body(), MAX_BODY_BYTES)
            .await
            .map_err(|_| {
                http::error(
                    Protocol::Chat,
                    StatusCode::PAYLOAD_TOO_LARGE,
                    "request body exceeds limit",
                )
            })?;
        return Ok((bytes.to_vec(), None, owner, cache_write_policy));
    };

    let proof = extract_proof_header(request.headers())?;
    if let Err(denial) = qos.gate.preflight_header(&proof) {
        return Err(denial_response(denial));
    }
    let declared_len = validate_managed_headers(request.headers(), state.api_key.is_some())?;
    if need_generation
        && let Err((status, message)) = check_signed_ingress_available(state)
    {
        return Err(http::error(Protocol::Chat, status, message));
    }
    let mut reservation = qos
        .uploads
        .try_acquire()
        .map_err(UploadError::into_response)?;
    let raw = read_bounded_body(
        request.into_body(),
        declared_len,
        &qos.uploads,
        &mut reservation,
    )
    .await
    .map_err(UploadError::into_response)?;
    if need_generation
        && let Err((status, message)) = check_signed_ingress_available(state)
    {
        drop(reservation);
        return Err(http::error(Protocol::Chat, status, message));
    }
    let (grant, in_transit_guard, raw) = verify_body(qos, proof, raw, reservation).await?;
    let owner = crate::security::CallerOwner::from_signed_subject(&grant.scope.subject);
    if !need_generation {
        return Ok((raw, None, owner, cache_write_policy));
    }
    let permit = admit_verified_signed_generation(state, grant.vip())
        .await
        .map_err(|(status, message)| http::error(Protocol::Chat, status, message))?;
    Ok((
        raw,
        Some((grant, in_transit_guard, permit)),
        owner,
        cache_write_policy,
    ))
}

async fn verify_body(
    qos: &ManagedQos,
    proof: Vec<u8>,
    raw: Vec<u8>,
    reservation: UploadReservation,
) -> std::result::Result<(crate::qos::Grant, Arc<InTransitScopeGuard>, Vec<u8>), Response> {
    if raw.len() > qos.uploads.small_body_bytes() {
        let gate = qos.gate.clone();
        #[cfg(test)]
        let hook = qos.before_blocking_verify.clone();
        // Move the upload reservation into the blocking worker so upload permits release
        // on task exit before wake, ingress admission, prompt preparation, or streaming.
        let outcome = tokio::task::spawn_blocking(move || {
            let _reservation = reservation;
            #[cfg(test)]
            if let Some(hook) = hook {
                hook();
            }
            let verified = gate.verify_tracked(&proof, &raw);
            (verified, raw)
        })
        .await;
        match outcome {
            Ok((Ok((grant, guard)), raw)) => Ok((grant, Arc::new(guard), raw)),
            Ok((Err(denial), _)) => Err(denial_response(denial)),
            Err(_) => Err(http::error(
                Protocol::Chat,
                StatusCode::INTERNAL_SERVER_ERROR,
                "QoS verification task failed",
            )),
        }
    } else {
        let verified = qos.gate.verify_tracked(&proof, &raw);
        drop(reservation);
        match verified {
            Ok((grant, guard)) => Ok((grant, Arc::new(guard), raw)),
            Err(denial) => Err(denial_response(denial)),
        }
    }
}

/// Protected `POST /v1/chat/completions` handler.
///
/// Enforces exact method/path/query checks, non-consuming proof-header preflight,
/// header constraints, pre-upload admission pause checks, bounded streaming upload slots,
/// linearized cryptographic Ed25519 verification before waking a sleeping runtime,
/// taking an ingress slot, or running prompt preparation, and cryptographic
/// `CallerOwner::from_signed_subject` tenant cache isolation.
pub(super) async fn chat_completions(
    State(state): State<Arc<HttpState>>,
    request: Request,
) -> Response {
    let Some(qos) = state.qos.as_ref() else {
        return unsupported_route().await;
    };
    if request.method() != Method::POST
        || request.uri().path() != "/v1/chat/completions"
        || request.uri().query().is_some()
    {
        return unsupported_route().await;
    }

    let proof = match extract_proof_header(request.headers()) {
        Ok(proof) => proof,
        Err(response) => return response,
    };
    if let Err(denial) = qos.gate.preflight_header(&proof) {
        return denial_response(denial);
    }
    let declared_len = match validate_managed_headers(request.headers(), state.api_key.is_some()) {
        Ok(len) => len,
        Err(response) => return response,
    };
    let cache_write_policy = http::parse_cache_control_write_policy(request.headers());
    if let Err((status, message)) = check_signed_ingress_available(&state) {
        return http::error(Protocol::Chat, status, message);
    }

    let mut reservation = match qos.uploads.try_acquire() {
        Ok(reservation) => reservation,
        Err(err) => return err.into_response(),
    };
    let raw = match read_bounded_body(
        request.into_body(),
        declared_len,
        &qos.uploads,
        &mut reservation,
    )
    .await
    {
        Ok(raw) => raw,
        Err(err) => return err.into_response(),
    };

    if let Err((status, message)) = check_signed_ingress_available(&state) {
        drop(reservation);
        return http::error(Protocol::Chat, status, message);
    }

    // Upload permits are released inside `verify_body` before wake, ingress admission,
    // prompt preparation, worker queueing, or SSE streaming.
    let (grant, in_transit_guard, raw) = match verify_body(qos, proof, raw, reservation).await {
        Ok(verified) => verified,
        Err(response) => return response,
    };

    let ingress = match admit_verified_signed_generation(&state, grant.vip()).await {
        Ok(permit) => permit,
        Err((status, message)) => return http::error(Protocol::Chat, status, message),
    };
    let _activity_guard = ActivityTouchGuard(state.clone());
    let admitted_at = Instant::now();
    let ingress_ns = observation::monotonic_ns();
    let owner = crate::security::CallerOwner::from_signed_subject(&grant.scope.subject);
    state.runtime.metrics().http_requests[Protocol::Chat.request_metric(false)]
        .fetch_add(1, Ordering::Relaxed);
    http::execute_http_generation(
        state.clone(),
        Protocol::Chat,
        false,
        http::GenerationIngress {
            bytes: axum::body::Bytes::from(raw),
            encoding: "identity".into(),
            cache_write_policy,
            admin_authorized: false,
            owner,
            trace_enabled: false,
            ingress,
            ws_local_cache: None,
            admitted_at,
            ingress_ns,
            qos: Some(SignedQosIngress {
                grant,
                vip_slots: qos.vip_slots(),
                in_transit_guard,
                in_transit_tracker: qos.gate.in_transit_tracker(),
            }),
        },
    )
    .await
}
