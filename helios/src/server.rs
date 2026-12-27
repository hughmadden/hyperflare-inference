/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Native HTTP admission, bounded generation streams and direct graph scheduling.

mod config;
pub(crate) mod continuations;
mod dashboard;
pub(crate) mod diffusion_runtime;
pub mod grpc;
mod http;
mod images;
mod inference;
mod listener;
mod latency;
mod loop_guard;
pub(crate) mod managed;
pub use crate::qos::signed::VerifierConfig as QosVerifierConfig;
pub use latency::FirstResponseSnapshot;
pub use loop_guard::{ThinkingLoopGuardMode, parse_alias_thinking_loop_guard};
mod metrics;
mod models;
mod observation;
pub mod observatory;
mod observatory_math;
pub mod overlays;
mod process;
pub(crate) mod output;
mod logprobs;
mod protocol;
mod request;
pub use request::{PreparedRequest, prepare as prepare_request};
mod responses;
pub(crate) mod runtime;
mod stops;
mod audio;
mod tokenize;
mod traces;
mod videos;
mod websocket;
#[cfg(feature = "runtime-core")]
mod session;
#[cfg(feature = "runtime-core")]
pub use session::{LoadedSession, ServingSession};
pub(crate) mod token_spans;
pub use config::Bootstrap;
#[cfg(feature = "runtime-core")]
pub(crate) use config::{PreloadedFrontend, preload_frontend};
pub use dashboard::view;
pub use diffusion_runtime::{
    DecodedAudio, DecodedImage, DecodedVideo, DiffusionEvent, DiffusionGeneration,
    DiffusionRequest, DiffusionRuntime,
};
pub use videos::{VideoJobError, VideoJobRecord, VideoJobStatus};
pub use metrics::Snapshot;
pub use models::{ModelAlias, parse_model_alias, validate_model_aliases_against_declarations};
pub use overlays::{StartupLoraOverlay, parse_lora_overlay};
pub use runtime::{Generation, GenerationEvent, ModelRuntime, Prompt, SleepReport, WakeReport};

/// An implicit reasoning-end marker that the prepared output parser recognizes
/// under the request's active tool configuration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ReasoningEndMarker {
    pub(crate) text: String,
    pub(crate) kind: ReasoningEndMarkerKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReasoningEndMarkerKind {
    /// A tagged tool opener that ends reasoning only when the selected dialect
    /// recognizes it as starting a call.
    TaggedTool(crate::model::contract::ToolParserKind),
    /// A segmented DSML opener (`<` followed by the DSML special token). A
    /// configured control token must cover the special-token segment. When the
    /// output parser has no control tokens it matches by spelling only
    /// (`text_only`); `control_token: None` with `text_only: false` follows
    /// `PlainTokens` semantics and never matches an ordinary spelling.
    Dsml {
        control_token: Option<u32>,
        text_only: bool,
    },
}

impl ReasoningEndMarker {
    pub(crate) fn text(&self) -> &str {
        &self.text
    }
}
pub use crate::execution::{
    CacheEvictionReport, CacheResetReport, IdleSleepLevel, PersistentWorkerSnapshot,
    SleepController, SleepLevel, SleepOutcome, SleepStatus, WakeOutcome, WorkerState,
};

/// Read-only JSON payload served by `GET /v1/worker`.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct WorkerTelemetryResponse {
    pub name: String,
    pub worker_sm_count: u32,
    pub state: WorkerState,
    pub counters: Vec<u64>,
    pub uptime_secs: f64,
    pub timestamp_ms: u64,
}

impl WorkerTelemetryResponse {
    pub fn from_snapshot(
        snapshot: PersistentWorkerSnapshot,
        uptime: Duration,
        now: SystemTime,
    ) -> Self {
        let timestamp_ms = now
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis()
            .min(u128::from(u64::MAX)) as u64;
        Self {
            name: snapshot.name,
            worker_sm_count: snapshot.worker_sm_count,
            state: snapshot.state,
            counters: snapshot.counters,
            uptime_secs: uptime.as_secs_f64(),
            timestamp_ms,
        }
    }

    pub fn snapshot(&self) -> PersistentWorkerSnapshot {
        PersistentWorkerSnapshot {
            name: self.name.clone(),
            worker_sm_count: self.worker_sm_count,
            state: self.state,
            counters: self.counters.clone(),
        }
    }
}

pub fn restore_terminal_for_exit() {
    dashboard::restore_for_exit();
}

use crate::{
    AdmissionError, Error, ExecutionError, Failure, Result, Shutdown,
    execution::ExecutionManifest,
    frontend::{Frontend, images::ImageProcessor},
    model::ModelConfig,
};
use axum::{
    Extension, Json, RequestExt, Router,
    extract::{DefaultBodyLimit, Request, State},
    handler::Handler,
    http::{HeaderMap, StatusCode, Uri, header},
    middleware::{self, Next},
    response::{IntoResponse, Response, Sse, sse::KeepAlive},
    routing::{MethodRouter, delete, get, post},
};
use serde_json::{Value, json};
use std::{
    collections::VecDeque,
    convert::Infallible,
    net::SocketAddr,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, oneshot, watch};

#[cfg_attr(not(feature = "runtime-core"), allow(dead_code))]
type GraphCostCacheLocation = (std::path::PathBuf, [u8; 32]);

pub struct ServerConfig {
    /// Write operational diagnostics to stderr for command-line callers.
    pub log_to_stderr: bool,
    pub bind: SocketAddr,
    pub queue_capacity: usize,
    /// Minimum event capacity; each response also reserves its complete output budget.
    pub event_capacity: usize,
    pub frontend_workers: usize,
    pub max_body_bytes: usize,
    /// Serving key; Messages also accepts `x-api-key`. `/health` and `/metrics`
    /// are unauthenticated.
    pub api_key: Option<String>,
    /// Exact browser origins (`http://host[:port]` or `https://host[:port]`) allowed
    /// for cross-origin WebSocket upgrades and unauthenticated state-changing HTTP requests.
    /// Wildcards, paths, queries, fragments, userinfo, and `"null"` are rejected.
    pub allowed_origins: Vec<String>,
    /// Dedicated admin key required for `/v1/sleep`, `/v1/wake_up`, and `/v1/cache/reset`
    /// (Item 1). Regular serving keys are never accepted on admin routes.
    pub admin_api_key: Option<String>,
    /// Explicitly allow unauthenticated access to admin routes when `admin_api_key` is
    /// unset (default `false` — fail closed with HTTP 403).
    pub allow_unauthenticated_admin: bool,
    /// Optional trusted proxy header name (e.g. `X-Flare-Owner`) used to derive per-caller
    /// ownership for stored responses/videos/voices (N1) and prefix/image cache isolation (Item 2).
    pub owner_header: Option<String>,
    /// Mount the HTTP/2 gRPC `ContinuationService` router (default `false` — N6).
    pub enable_grpc_continuations: bool,
    /// Names requests may use for the model in addition to its identifier.
    pub served_names: Vec<String>,
    /// Server-side model aliases binding each advertised model name to locked `core_parameters`.
    pub model_aliases: Vec<ModelAlias>,
    /// Default reasoning-token cap for conversational requests without a budget.
    pub thinking_token_budget: Option<u32>,
    /// Default thinking-channel repetition loop guard mode for conversational requests.
    pub thinking_loop_guard: ThinkingLoopGuardMode,
    /// Per-alias thinking-channel loop guard overrides (`alias_name -> mode`).
    pub alias_thinking_loop_guards: std::collections::BTreeMap<String, ThinkingLoopGuardMode>,
    /// Setting that raises the per-request context, appended to context rejections.
    pub context_hint: String,
    /// Setting that raises request or page capacity, appended to capacity rejections.
    pub capacity_hint: String,
    /// Directory storing `/v1/videos` job records and completed MP4 clips.
    /// Defaults to a per-process temporary directory when unset by the caller.
    pub video_dir: Option<std::path::PathBuf>,
    /// Directory storing `/v1/audio/voices` uploaded reference audio and metadata.
    /// Defaults to a per-process temporary directory when unset by the caller.
    pub audio_voices_dir: Option<std::path::PathBuf>,
    pub scheduling_policy: crate::scheduler::PolicyConfig,
    pub diffusion_scheduling_policy: crate::scheduler::DiffusionPolicyConfig,
    /// Put the server to sleep automatically after this idle duration with no active requests.
    pub sleep_on_idle: Option<Duration>,
    /// Sleep level used by automatic idle sleep (`Auto` selects level 2 on integrated GPUs and
    /// level 1 on discrete GPUs).
    pub sleep_on_idle_level: IdleSleepLevel,
    /// Automatically wake a sleeping server when an inference HTTP request arrives.
    pub wake_on_request: bool,
    /// Validated signed QoS v1 verifier configuration supplied out of band by the CLI.
    pub qos_verifier: Option<QosVerifierConfig>,
    /// Optional dedicated loopback bind address for `/admin/*` overlay endpoints.
    ///
    /// Must be a loopback IP (`127.0.0.1` / `::1`). When unset, `/admin/*` endpoints are
    /// mounted only when `bind` itself is loopback; non-loopback `bind` without `admin_bind`
    /// leaves `/admin/*` disabled.
    pub admin_bind: Option<SocketAddr>,
    /// Optional canonicalized root directory allowlisted for path-based `POST /admin/loras`.
    pub lora_dir: Option<std::path::PathBuf>,
    /// LoRA overlays pre-loaded before opening the HTTP listener (`--lora-overlay`).
    pub lora_overlays: Vec<StartupLoraOverlay>,
    /// Skip global LoRA kernel dispatch on pure decode/speculative steps once all untrusted spans
    /// have been prefilled (default `true`).
    pub lora_span_decode_skip: bool,
}
impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            log_to_stderr: true,
            bind: "127.0.0.1:8000".parse().unwrap(),
            queue_capacity: 16,
            event_capacity: 128,
            frontend_workers: 2,
            max_body_bytes: 32 * 1024 * 1024,
            api_key: None,
            allowed_origins: Vec::new(),
            admin_api_key: None,
            allow_unauthenticated_admin: false,
            owner_header: None,
            enable_grpc_continuations: false,
            served_names: Vec::new(),
            model_aliases: Vec::new(),
            thinking_token_budget: None,
            thinking_loop_guard: ThinkingLoopGuardMode::Off,
            alias_thinking_loop_guards: std::collections::BTreeMap::new(),
            context_hint: String::new(),
            capacity_hint: String::new(),
            video_dir: None,
            audio_voices_dir: None,
            scheduling_policy: crate::scheduler::PolicyConfig::default(),
            diffusion_scheduling_policy: crate::scheduler::DiffusionPolicyConfig::default(),
            sleep_on_idle: None,
            sleep_on_idle_level: IdleSleepLevel::Auto,
            wake_on_request: false,
            qos_verifier: None,
            admin_bind: None,
            lora_dir: None,
            lora_overlays: Vec::new(),
            lora_span_decode_skip: true,
        }
    }
}
#[derive(Clone)]
pub(crate) enum ServingRuntime {
    Text {
        model: Arc<ModelRuntime>,
        grammar: Option<Arc<crate::grammar::GrammarCompiler>>,
    },
    Diffusion(Arc<DiffusionRuntime>),
}

impl ServingRuntime {
    #[cfg(test)]
    pub(crate) fn as_text(&self) -> Option<&Arc<ModelRuntime>> {
        match self {
            Self::Text { model, .. } => Some(model),
            Self::Diffusion(_) => None,
        }
    }

    pub(crate) fn config(&self) -> &ModelConfig {
        match self {
            Self::Text { model, .. } => model.config(),
            Self::Diffusion(diffusion) => diffusion.config(),
        }
    }

    fn healthy(&self) -> bool {
        match self {
            Self::Text { model, .. } => model.healthy(),
            Self::Diffusion(diffusion) => diffusion.healthy(),
        }
    }

    fn active_vip_count(&self) -> usize {
        match self {
            Self::Text { model, .. } => model.active_vip_count(),
            Self::Diffusion(_) => 0,
        }
    }

    fn metrics(&self) -> &metrics::Metrics {
        match self {
            Self::Text { model, .. } => model.metrics(),
            Self::Diffusion(diffusion) => diffusion.metrics(),
        }
    }

    fn metrics_handle(&self) -> Arc<metrics::Metrics> {
        match self {
            Self::Text { model, .. } => model.metrics_handle(),
            Self::Diffusion(diffusion) => diffusion.metrics_handle(),
        }
    }

    fn persistent_worker_snapshot(&self) -> Option<PersistentWorkerSnapshot> {
        match self {
            Self::Text { model, .. } => model.persistent_worker_snapshot(),
            Self::Diffusion(diffusion) => diffusion.persistent_worker_snapshot(),
        }
    }

    #[cfg(feature = "runtime-core")]
    fn attach_async_transfers(
        &self,
        channels: Vec<Arc<crate::async_transfer::AsyncTransferRuntime>>,
    ) {
        match self {
            Self::Text { model, .. } => model.attach_async_transfers(channels),
            Self::Diffusion(diffusion) => diffusion.attach_async_transfers(channels),
        }
    }

    pub(crate) fn input_store(&self) -> Option<&flare_selene::input::InputStore> {
        match self {
            Self::Text { model, .. } => model.input_store(),
            Self::Diffusion(_) => None,
        }
    }

    pub(crate) fn pin_named_checkpoint(
        &self,
        id: String,
        key: flare_selene::PrefixKey,
        metadata_json: Option<String>,
    ) -> Result<flare_selene::NamedPinStatus> {
        match self {
            Self::Text { model, .. } => model.pin_named_checkpoint(id, key, metadata_json),
            Self::Diffusion(_) => Err(Error::admission(
                AdmissionError::Unavailable,
                "durable named checkpoints require a text runtime with --prefix-cache-disk",
            )),
        }
    }

    pub(crate) fn unpin_named_checkpoint(&self, id: String) -> Result<bool> {
        match self {
            Self::Text { model, .. } => model.unpin_named_checkpoint(id),
            Self::Diffusion(_) => Err(Error::admission(
                AdmissionError::Unavailable,
                "durable named checkpoints require a text runtime with --prefix-cache-disk",
            )),
        }
    }

    #[allow(dead_code)]
    pub(crate) fn list_named_checkpoints(&self) -> Result<Vec<flare_selene::NamedCheckpointPin>> {
        match self {
            Self::Text { model, .. } => model.list_named_checkpoints(),
            Self::Diffusion(_) => Ok(Vec::new()),
        }
    }

    pub(crate) fn get_named_checkpoint(
        &self,
        id: String,
    ) -> Result<Option<flare_selene::NamedCheckpointPin>> {
        match self {
            Self::Text { model, .. } => model.get_named_checkpoint(id),
            Self::Diffusion(_) => Ok(None),
        }
    }

    pub(crate) fn named_checkpoint_dir(&self) -> Result<Option<std::path::PathBuf>> {
        match self {
            Self::Text { model, .. } => model.named_checkpoint_dir(),
            Self::Diffusion(_) => Ok(None),
        }
    }

    pub(crate) fn drain_named_pin_outcomes(&self) -> Result<Vec<flare_selene::NamedPinOutcome>> {
        match self {
            Self::Text { model, .. } => model.drain_named_pin_outcomes(),
            Self::Diffusion(_) => Ok(Vec::new()),
        }
    }

    fn diffusion_catalog(&self) -> Option<&crate::scheduler::DiffusionCatalog> {
        match self {
            Self::Text { model, .. } => model.diffusion_catalog(),
            Self::Diffusion(diffusion) => Some(diffusion.catalog()),
        }
    }

    fn request_stop(&self) {
        match self {
            Self::Text { model, .. } => model.request_stop(),
            Self::Diffusion(diffusion) => diffusion.request_stop(),
        }
    }

    fn wait(&self, timeout: Duration) -> bool {
        match self {
            Self::Text { model, .. } => model.wait(timeout),
            Self::Diffusion(diffusion) => diffusion.wait(timeout),
        }
    }

    fn close(&self) -> Shutdown {
        match self {
            Self::Text { model, .. } => model.close(),
            Self::Diffusion(diffusion) => diffusion.close(),
        }
    }

    fn attach_sleep_controller(&self, controller: Arc<dyn SleepController>) {
        match self {
            Self::Text { model, .. } => model.attach_sleep_controller(controller),
            Self::Diffusion(diffusion) => diffusion.attach_sleep_controller(controller),
        }
    }

    fn sleep_status(&self) -> SleepStatus {
        match self {
            Self::Text { model, .. } => model.sleep_status(),
            Self::Diffusion(diffusion) => diffusion.sleep_status(),
        }
    }

    fn sleep_or_transitioning(&self) -> bool {
        match self {
            Self::Text { model, .. } => model.sleep_or_transitioning(),
            Self::Diffusion(diffusion) => diffusion.sleep_or_transitioning(),
        }
    }

    fn has_sleep_controller(&self) -> bool {
        match self {
            Self::Text { model, .. } => model.has_sleep_controller(),
            Self::Diffusion(diffusion) => diffusion.has_sleep_controller(),
        }
    }

    fn default_sleep_level(&self) -> SleepLevel {
        match self {
            Self::Text { model, .. } => model.default_sleep_level(),
            Self::Diffusion(diffusion) => diffusion.default_sleep_level(),
        }
    }

    fn validate_sleep(&self, level: SleepLevel) -> Result<()> {
        match self {
            Self::Text { model, .. } => model.validate_sleep(level),
            Self::Diffusion(diffusion) => diffusion.validate_sleep(level),
        }
    }

    fn sleep(&self, level: SleepLevel, timeout: Duration) -> Result<SleepReport> {
        match self {
            Self::Text { model, .. } => model.sleep(level, timeout),
            Self::Diffusion(diffusion) => diffusion.sleep(level, timeout),
        }
    }

    fn validate_wake(&self) -> Result<()> {
        match self {
            Self::Text { model, .. } => {
                if !model.healthy() {
                    return Err(Error::admission(
                        AdmissionError::Unavailable,
                        "prepared model runtime is unavailable",
                    ));
                }
                Ok(())
            }
            Self::Diffusion(diffusion) => diffusion.validate_wake(),
        }
    }

    fn wake_up(&self) -> Result<WakeReport> {
        match self {
            Self::Text { model, .. } => model.wake_up(),
            Self::Diffusion(diffusion) => diffusion.wake_up(),
        }
    }

    fn reset_cache(&self) -> Result<CacheResetReport> {
        match self {
            Self::Text { model, .. } => model.reset_cache(),
            Self::Diffusion(_) => Err(Error::admission(
                AdmissionError::Feature,
                "prefix cache reset is not supported for diffusion-only runtimes",
            )),
        }
    }
}

/// Request extension indicating whether the receiving listener authorizes loopback admin
/// lab controls (matching the exact `admin_bind` / loopback gate used for `/admin/*`).
#[derive(Clone, Copy, Debug)]
pub(super) struct AdminListenerEnabled(pub bool);

const GENERATED_WINDOW: Duration = Duration::from_secs(60);
const GENERATED_SAMPLE_PERIOD: Duration = Duration::from_secs(5);
pub(crate) struct HttpState {
    first_response: Arc<latency::FirstResponseSamples>,
    log_to_stderr: bool,
    pub(crate) runtime: ServingRuntime,
    capabilities: Arc<crate::model::CoreCapabilities>,
    pub(crate) frontend: Arc<Frontend>,
    images: Option<Arc<ImageProcessor>>,
    frontend_slots: Arc<Semaphore>,
    ingress_slots: Arc<Semaphore>,
    websockets: Arc<websocket::WebSocketLimits>,
    control_slots: Arc<Semaphore>,
    telemetry_slots: Arc<Semaphore>,
    max_body_bytes: usize,
    frontend_capacity: usize,
    ingress_capacity: usize,
    /// Keeps request and tool-call IDs unique across restarts and hosts.
    run: u64,
    ids: AtomicU64,
    api_key: Option<String>,
    allowed_origins: Vec<String>,
    admin_api_key: Option<String>,
    allow_unauthenticated_admin: bool,
    pub(crate) owner_header: Option<axum::http::header::HeaderName>,
    enable_grpc_continuations: bool,
    videos: Option<Arc<videos::VideoStore>>,
    voice_store: Option<Arc<audio::VoiceStore>>,
    responses: Arc<responses::ResponseStore>,
    pub(crate) continuations: Arc<continuations::ContinuationStore>,
    pub(crate) served_names: Vec<String>,
    thinking_token_budget: Option<u32>,
    thinking_loop_guard: ThinkingLoopGuardMode,
    alias_thinking_loop_guards: std::collections::BTreeMap<String, ThinkingLoopGuardMode>,
    context_hint: String,
    capacity_hint: String,
    response_model: String,
    aliases: Arc<std::sync::RwLock<models::ModelAliases>>,
    overlays: Arc<overlays::OverlayManager>,
    observatory: Arc<observatory::ObservatoryState>,
    started: Instant,
    generated: Mutex<VecDeque<(Instant, u64)>>,
    accepting: Mutex<bool>,
    /// True only when `sleep_handler` or idle auto-sleep paused admission, so `wake_up_handler`
    /// and wake-on-request never override an explicit operator `Server::pause_admission()`.
    sleep_paused_admission: AtomicBool,
    sleep_on_idle: Option<Duration>,
    sleep_on_idle_level: IdleSleepLevel,
    wake_on_request: bool,
    /// Monotonic milliseconds since `started` of the most recent request activity or wake.
    last_activity_ms: AtomicU64,
    shutdown_tx: watch::Sender<bool>,
    admin_lock: Arc<tokio::sync::Mutex<()>>,
    /// Shared in-flight auto-wake handle so concurrent callers coalesce onto one
    /// detached wake task and cancelling any caller never drops admission restoration.
    in_flight_wake: Mutex<Option<AutoWakeReceiver>>,
    chat_prefixes: Mutex<http::ChatPrefixCache>,
    traces: Arc<traces::TraceStore>,
    /// Generic continuous streaming sessions and opaque durable named checkpoints.
    pub(crate) streams: Arc<crate::stream::StreamManager>,
    /// Signed QoS v1 ingress gate, VIP seat reservation, and upload concurrency limiter.
    pub(crate) qos: Option<managed::ManagedQos>,
}

type AutoWakeResult = std::result::Result<(), (StatusCode, String)>;
type AutoWakeReceiver = watch::Receiver<Option<AutoWakeResult>>;
/// Distinguishes one server start from another; the standard hasher's keys are random.
fn run_id() -> u64 {
    use std::hash::BuildHasher;
    std::collections::hash_map::RandomState::new().hash_one(0u8)
}

/// Generates a 128-bit cryptographically random lowercase hexadecimal identifier.
#[cfg(test)]
pub(super) fn random_id_hex() -> std::result::Result<String, &'static str> {
    crate::security::try_random_id("")
}

fn default_port_for_scheme(scheme: &str) -> u16 {
    if scheme == "https" { 443 } else { 80 }
}

fn parse_port(raw: &str) -> std::result::Result<u16, String> {
    if raw.is_empty()
        || raw.len() > 5
        || raw.starts_with('0')
        || !raw.bytes().all(|b| b.is_ascii_digit())
    {
        return Err(format!("invalid port {raw:?} in origin"));
    }
    raw.parse::<u16>()
        .map_err(|_| format!("invalid port {raw:?} in origin"))
}

fn parse_host_authority(authority: &str) -> std::result::Result<(String, Option<u16>), String> {
    if authority.is_empty() {
        return Err("origin host must not be empty".into());
    }
    if authority
        .bytes()
        .any(|b| b <= b' ' || b == 0x7f || matches!(b, b'/' | b'?' | b'#' | b'@' | b'\\'))
    {
        return Err(format!("invalid authority {authority:?} in origin"));
    }
    if let Some(rest) = authority.strip_prefix('[') {
        let Some((addr_str, after)) = rest.split_once(']') else {
            return Err(format!("unclosed IPv6 literal in origin {authority:?}"));
        };
        let addr = addr_str
            .parse::<std::net::Ipv6Addr>()
            .map_err(|_| format!("invalid IPv6 address {addr_str:?} in origin"))?;
        let port = if after.is_empty() {
            None
        } else if let Some(port_str) = after.strip_prefix(':') {
            Some(parse_port(port_str)?)
        } else {
            return Err(format!("invalid suffix {after:?} after IPv6 literal in origin"));
        };
        return Ok((format!("[{addr}]"), port));
    }
    let (host, port) = match authority.split_once(':') {
        Some((h, p)) => {
            if p.contains(':') {
                return Err(format!("IPv6 literal must be bracketed in origin {authority:?}"));
            }
            (h, Some(parse_port(p)?))
        }
        None => (authority, None),
    };
    if host.is_empty()
        || host.starts_with('.')
        || host.ends_with('.')
        || host.contains("..")
        || !host
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
    {
        return Err(format!("invalid host {host:?} in origin"));
    }
    Ok((host.to_ascii_lowercase(), port))
}

fn parse_browser_origin(raw: &str) -> std::result::Result<(String, String, Option<u16>), String> {
    if raw.is_empty() {
        return Err("origin must not be empty".into());
    }
    if raw.bytes().any(|b| b <= b' ' || b == 0x7f) {
        return Err(format!("origin {raw:?} must not contain whitespace or control characters"));
    }
    if raw.eq_ignore_ascii_case("null") {
        return Err("origin \"null\" is not allowed".into());
    }
    if raw.contains('*') {
        return Err("wildcard origins are not allowed".into());
    }
    let Some((raw_scheme, authority)) = raw.split_once("://") else {
        return Err(format!("origin {raw:?} must use http:// or https://"));
    };
    let scheme = raw_scheme.to_ascii_lowercase();
    if scheme != "http" && scheme != "https" {
        return Err(format!("origin scheme {raw_scheme:?} must be http or https"));
    }
    let (host, port) = parse_host_authority(authority)?;
    let normalized_port = port.filter(|&p| p != default_port_for_scheme(&scheme));
    Ok((scheme, host, normalized_port))
}

fn format_normalized_origin(scheme: &str, host: &str, port: Option<u16>) -> String {
    match port {
        Some(port) => format!("{scheme}://{host}:{port}"),
        None => format!("{scheme}://{host}"),
    }
}

/// Validates and canonicalizes an exact browser origin (`http://host[:port]` or
/// `https://host[:port]`), omitting the scheme's default port.
///
/// Wildcards, `"null"`, userinfo, paths, queries, fragments, whitespace, and
/// control characters are rejected.
pub fn normalize_browser_origin(raw: &str) -> std::result::Result<String, String> {
    let (scheme, host, port) = parse_browser_origin(raw)?;
    Ok(format_normalized_origin(&scheme, &host, port))
}

pub(super) fn normalize_allowed_origins(
    origins: &[String],
) -> std::result::Result<Vec<String>, String> {
    let mut normalized = Vec::with_capacity(origins.len());
    for origin in origins {
        let canonical = normalize_browser_origin(origin)?;
        if !normalized.contains(&canonical) {
            normalized.push(canonical);
        }
    }
    Ok(normalized)
}

/// Matches `(host, effective_port)` across `http` and `https` because the HTTP
/// listener has no scheme signal behind TLS-terminating reverse proxies. Modern
/// browsers report cross-scheme requests via `Sec-Fetch-Site: cross-site`, which
/// `is_same_origin_fetch_metadata` rejects unless the `Origin` is explicitly allowlisted.
fn is_same_origin(
    origin_scheme: &str,
    origin_host: &str,
    origin_port: Option<u16>,
    host_header: Option<&str>,
) -> bool {
    let Some(host_header) = host_header else {
        return false;
    };
    let Ok((req_host, req_port)) = parse_host_authority(host_header) else {
        return false;
    };
    let req_effective_port = req_port.filter(|&p| p != default_port_for_scheme(origin_scheme));
    origin_host == req_host && origin_port == req_effective_port
}

fn single_utf8_header<'a>(
    headers: &'a HeaderMap,
    name: axum::http::HeaderName,
) -> std::result::Result<Option<&'a str>, ()> {
    let mut values = headers.get_all(name).iter();
    let Some(first) = values.next() else {
        return Ok(None);
    };
    if values.next().is_some() {
        return Err(());
    }
    first.to_str().map(Some).map_err(|_| ())
}

fn is_same_origin_fetch_metadata_value(value: Option<&str>) -> bool {
    let Some(value) = value else {
        return true;
    };
    let trimmed = value.trim();
    trimmed.eq_ignore_ascii_case("same-origin") || trimmed.eq_ignore_ascii_case("none")
}

/// Checks `Origin` and `Sec-Fetch-Site` headers for cross-origin browser requests.
///
/// Duplicate, coalesced, or non-UTF-8 `Origin` or `Sec-Fetch-Site` headers are
/// rejected unconditionally. When the HTTP/1.1 `Host` header is absent (such as
/// HTTP/2 requests carrying `:authority`), `uri_authority` supplies the target
/// authority; duplicate or non-UTF-8 `Host` headers fail closed without falling
/// back. A request whose `Sec-Fetch-Site` value is anything other than
/// `same-origin` or `none` (including `same-site`, `cross-site`, or unknown
/// tokens) is allowed only when its single `Origin` header matches an explicit
/// entry in `allowed_origins`.
pub(super) fn check_browser_origin_headers(
    headers: &HeaderMap,
    uri_authority: Option<&str>,
    allowed_origins: &[String],
) -> std::result::Result<(), ()> {
    let origin = single_utf8_header(headers, header::ORIGIN)?;
    let sec_fetch_site = single_utf8_header(
        headers,
        axum::http::HeaderName::from_static("sec-fetch-site"),
    )?;
    if sec_fetch_site.is_some_and(|value| value.contains(',')) {
        return Err(());
    }
    let host_header = match single_utf8_header(headers, header::HOST) {
        Ok(Some(host)) => Some(host),
        Ok(None) => uri_authority,
        Err(()) => None,
    };
    let mut explicitly_allowlisted = false;
    if let Some(origin) = origin {
        let Ok((scheme, host, port)) = parse_browser_origin(origin) else {
            return Err(());
        };
        let normalized = format_normalized_origin(&scheme, &host, port);
        explicitly_allowlisted = allowed_origins.iter().any(|allowed| allowed == &normalized);
        if !explicitly_allowlisted && !is_same_origin(&scheme, &host, port, host_header) {
            return Err(());
        }
    }
    if !explicitly_allowlisted && !is_same_origin_fetch_metadata_value(sec_fetch_site) {
        return Err(());
    }
    Ok(())
}

impl HttpState {
    fn touch_activity(&self) {
        let now_ms = self.started.elapsed().as_millis().min(u64::MAX as u128) as u64;
        self.last_activity_ms.fetch_max(now_ms, Ordering::AcqRel);
    }

    fn idle_elapsed(&self) -> Duration {
        let now_ms = self.started.elapsed().as_millis().min(u64::MAX as u128) as u64;
        let last_ms = self.last_activity_ms.load(Ordering::Acquire);
        Duration::from_millis(now_ms.saturating_sub(last_ms))
    }

    fn overlay_runtime(&self) -> std::result::Result<&Arc<ModelRuntime>, Error> {
        match &self.runtime {
            ServingRuntime::Text { model, .. } => Ok(model),
            ServingRuntime::Diffusion(_) => Err(Error::admission(
                AdmissionError::Feature,
                "runtime overlays are not supported by diffusion-only model cores",
            )),
        }
    }

    pub(crate) fn text_runtime(
        &self,
    ) -> std::result::Result<(&Arc<ModelRuntime>, &Arc<crate::grammar::GrammarCompiler>), Error> {
        if !self.capabilities.produces(crate::model::Modality::Text) {
            return Err(Error::admission(
                AdmissionError::Feature,
                "text generation is not supported by this model core",
            ));
        }
        match &self.runtime {
            ServingRuntime::Text {
                model,
                grammar: Some(grammar),
            } => Ok((model, grammar)),
            ServingRuntime::Text { grammar: None, .. } | ServingRuntime::Diffusion(_) => {
                Err(Error::admission(
                    AdmissionError::Feature,
                    "text generation is not supported by this model core",
                ))
            }
        }
    }

    fn supports_diffusion(&self) -> std::result::Result<(), Error> {
        if !self.capabilities.produces(crate::model::Modality::Image) {
            return Err(Error::admission(
                AdmissionError::Feature,
                "image generation is not supported by this model core",
            ));
        }
        match &self.runtime {
            ServingRuntime::Diffusion(_) => Ok(()),
            ServingRuntime::Text { model, .. } if model.supports_diffusion() => Ok(()),
            ServingRuntime::Text { .. } => Err(Error::admission(
                AdmissionError::Feature,
                "image generation is not supported by this model core",
            )),
        }
    }

    fn supports_image_editing(&self) -> std::result::Result<&Arc<ImageProcessor>, Error> {
        if !self.capabilities.image_editing {
            return Err(Error::admission(
                AdmissionError::Feature,
                "image editing is not supported by this model core",
            ));
        }
        self.supports_diffusion()?;
        self.images.as_ref().ok_or_else(|| {
            Error::admission(
                AdmissionError::Feature,
                "image editing is not supported by this model core",
            )
        })
    }

    fn generate_diffusion(
        &self,
        requests: Vec<DiffusionRequest>,
    ) -> std::result::Result<Vec<DiffusionGeneration>, Error> {
        self.supports_diffusion()?;
        match &self.runtime {
            ServingRuntime::Diffusion(diffusion) => diffusion.generate(requests),
            ServingRuntime::Text { model, .. } => model.generate_diffusion(requests),
        }
    }

    fn supports_video_diffusion(&self) -> std::result::Result<(), Error> {
        if !self.capabilities.serves_video() {
            return Err(Error::admission(
                AdmissionError::Feature,
                "video generation is not supported by this model core",
            ));
        }
        match &self.runtime {
            ServingRuntime::Diffusion(_) => Ok(()),
            ServingRuntime::Text { model, .. } if model.supports_diffusion() => Ok(()),
            ServingRuntime::Text { .. } => Err(Error::admission(
                AdmissionError::Feature,
                "video generation is not supported by this model core",
            )),
        }
    }

    fn generate_video_diffusion(
        &self,
        request: DiffusionRequest,
    ) -> std::result::Result<DiffusionGeneration, Error> {
        self.supports_video_diffusion()?;
        let mut gens = match &self.runtime {
            ServingRuntime::Diffusion(diffusion) => diffusion.generate(vec![request])?,
            ServingRuntime::Text { model, .. } => model.generate_diffusion(vec![request])?,
        };
        gens.pop().ok_or_else(|| {
            Error::execution(
                ExecutionError::Worker,
                "diffusion runtime returned no generation handle for video request",
            )
        })
    }

    fn effective_max_body_bytes(&self) -> usize {
        match &self.qos {
            Some(qos) => qos.max_body_bytes(),
            None => self.max_body_bytes,
        }
    }

    /// Records the generated-token counter, retaining one sample at or before the window start.
    fn sample_generated(&self) {
        let now = Instant::now();
        let tokens = self.runtime.metrics().snapshot(false).generated_tokens;
        let mut samples = self.generated.lock().unwrap_or_else(|e| e.into_inner());
        samples.push_back((now, tokens));
        while samples.len() > 2 && now.duration_since(samples[1].0) >= GENERATED_WINDOW {
            samples.pop_front();
        }
    }

    fn generated_last_minute(&self) -> u64 {
        let samples = self.generated.lock().unwrap_or_else(|e| e.into_inner());
        match (samples.front(), samples.back()) {
            (Some(first), Some(last)) => last.1.saturating_sub(first.1),
            _ => 0,
        }
    }
}

pub struct Server {
    address: SocketAddr,
    admin_address: Option<SocketAddr>,
    runtime: ServingRuntime,
    control: Mutex<HttpControl>,
    shutdown: Mutex<Option<Shutdown>>,
    dashboard: Mutex<Option<dashboard::Dashboard>>,
    state: Arc<HttpState>,
    http_alive: Arc<AtomicBool>,
}

/// Serving state and bounded HTTP metrics sampled without querying the GPU.
#[derive(Clone, Debug)]
pub struct ServerSnapshot {
    pub first_response: FirstResponseSnapshot,
    pub session_id: u64,
    pub sampled_at_ns: u64,
    pub uptime: Duration,
    pub healthy: bool,
    pub ready: bool,
    pub accepting: bool,
    pub ingress_active: usize,
    pub ingress_capacity: usize,
    pub frontend_active: usize,
    pub frontend_capacity: usize,
    pub model: Snapshot,
}
struct HttpControl {
    stop: Option<oneshot::Sender<()>>,
    thread: Option<JoinHandle<Result<()>>>,
}

/// Readiness must disappear before HTTP runtime cleanup can wait on other work.
struct HttpLifetime(Arc<AtomicBool>);
impl Drop for HttpLifetime {
    fn drop(&mut self) { self.0.store(false, Ordering::Release); }
}

/// Attach an NVDEC decoder on `cuda_context` when `capabilities` declares video input, or fail
/// closed by stripping `Modality::Video` from `capabilities` when probing fails or no CUDA context
/// is available.
fn probe_video_input_capabilities<F>(
    capabilities: &mut crate::model::CoreCapabilities,
    mut images: Option<ImageProcessor>,
    cuda_context: usize,
    log_to_stderr: bool,
    probe: F,
) -> Option<ImageProcessor>
where
    F: FnOnce(usize) -> Result<Arc<dyn crate::frontend::images::video::VideoDecoder>>,
{
    if !capabilities.accepts(crate::model::Modality::Video) {
        return images;
    }
    let disable_video = |caps: &mut crate::model::CoreCapabilities| {
        caps.input_modalities
            .retain(|m| *m != crate::model::Modality::Video);
    };
    let Some(processor) = images.take() else {
        disable_video(capabilities);
        return None;
    };
    if processor.has_video_decoder() {
        return Some(processor);
    }
    if cuda_context == 0 {
        if log_to_stderr {
            eprintln!("warning: disabling video input (no live CUDA context available for NVDEC)");
        }
        disable_video(capabilities);
        return Some(processor);
    }
    match probe(cuda_context) {
        Ok(decoder) => Some(processor.with_video_decoder(decoder)),
        Err(error) => {
            if log_to_stderr {
                eprintln!("warning: disabling video input (NVDEC probe failed: {error})");
            }
            disable_video(capabilities);
            Some(processor)
        }
    }
}

/// Propagate an unconfirmed NVDEC CUDA stream drain into `Server::close()`'s `Shutdown` verdict
/// and retain `ImageProcessor` (owning `NvdecVideoDecoder` / `libnvcuvid`) until process exit so
/// callers cannot destroy the CUDA context or unload the decoder library while work may remain live.
fn finalize_video_decoder_shutdown(
    shutdown: &mut Shutdown,
    images: Option<&Arc<ImageProcessor>>,
) {
    if let Some(images) = images
        && images.is_video_decoder_undrained()
    {
        shutdown.drained = false;
        if shutdown.error.is_none() {
            shutdown.error = Some(Error::execution(
                ExecutionError::Drain,
                "NVDEC video decoder left a CUDA stream undrained",
            ));
        }
        std::mem::forget(Arc::clone(images));
    }
}

#[derive(Debug)]
pub struct StartFailure {
    pub message: Error,
    pub drained: bool,
}
impl From<Error> for StartFailure {
    fn from(message: Error) -> Self {
        Self {
            message,
            drained: true,
        }
    }
}
impl From<&str> for StartFailure {
    fn from(message: &str) -> Self {
        Error::from(message).into()
    }
}
impl Server {
    /// # Safety
    /// The caller owns stable, exclusive prepared resources until close confirms
    /// both CUDA streams drained. No Python code runs on either native worker.
    pub unsafe fn start(
        manifest: ExecutionManifest,
        model: ModelConfig,
        frontend: Frontend,
        images: Option<ImageProcessor>,
        config: ServerConfig,
        peers: Option<crate::execution::RankPeers>,
    ) -> std::result::Result<Self, StartFailure> {
        unsafe {
            Self::start_with_graph_cost_cache(manifest, model, frontend, images, config, peers, None)
        }
    }

    /// The same exclusive resource and drain contract as `start` applies.
    #[cfg_attr(not(feature = "runtime-core"), allow(dead_code))]
    unsafe fn start_with_graph_cost_cache(
        manifest: ExecutionManifest,
        model: ModelConfig,
        frontend: Frontend,
        mut images: Option<ImageProcessor>,
        config: ServerConfig,
        peers: Option<crate::execution::RankPeers>,
        graph_cost_cache: Option<GraphCostCacheLocation>,
    ) -> std::result::Result<Self, StartFailure> {
        if model.contract.vision.enabled() != images.is_some() {
            return Err("image processor must match prepared vision capabilities".into());
        }
        if let Some(processor) = images.as_mut() {
            crate::server::config::validate_loaded_image_processor(
                &model,
                processor,
                Some(&frontend),
            )?;
        }
        if !(1..=64).contains(&config.frontend_workers)
            || config.max_body_bytes == 0
            || config.max_body_bytes > 256 * 1024 * 1024
        {
            return Err("invalid HTTP admission limits".into());
        }
        let manifest_has_diffusion = manifest.graphs.iter().any(|g| g.kind.is_diffusion());
        let manifest_has_text = manifest.graphs.iter().any(|g| g.kind.is_text_forward());
        let has_diffusion = model.contract.has_diffusion();
        let has_text = model.contract.has_text();
        if manifest_has_diffusion != has_diffusion || manifest_has_text != has_text {
            return Err(
                "execution manifest graph families must match prepared contract modalities".into(),
            );
        }
        let diffusion_only = has_diffusion && !has_text;
        let mut capabilities =
            crate::model::CoreCapabilities::from_contract(&model.contract, &manifest)?;
        let images = probe_video_input_capabilities(
            &mut capabilities,
            images,
            manifest.context,
            config.log_to_stderr,
            |ctx| {
                // SAFETY: `manifest.context` is a live rank-0 CUDA context owned by the caller
                // through confirmed drain of this server.
                let decoder = unsafe {
                    crate::frontend::images::video::NvdecVideoDecoder::probe(
                        ctx as *mut std::ffi::c_void,
                    )
                }?;
                Ok(Arc::new(decoder))
            },
        );
        let capabilities = Arc::new(capabilities);
        for variant in &capabilities.video_outputs {
            if !manifest.is_video_output(variant.graph_index, &variant.buffer) {
                return Err(Error::execution(
                    ExecutionError::Manifest,
                    format!(
                        "VIDEO_NV12_U8 output {:?} in graph {} is not bound in ExecutionManifest",
                        variant.buffer, variant.graph_name
                    ),
                )
                .into());
            }
        }
        for variant in &capabilities.audio_outputs {
            if variant.streaming && !manifest.allows_audio_output_samples(variant.graph_index) {
                return Err(Error::execution(
                    ExecutionError::Manifest,
                    format!(
                        "AUDIO_PCM_F32 output {:?} in graph {} is not bound in ExecutionManifest",
                        variant.buffer, variant.graph_name
                    ),
                )
                .into());
            }
        }
        let allowed_origins = normalize_allowed_origins(&config.allowed_origins)
            .map_err(|message| Error::admission(AdmissionError::Invalid, message))?;
        let run = run_id();
        let video_store = if capabilities.serves_video() {
            let dir = config.video_dir.clone().unwrap_or_else(|| {
                std::env::temp_dir().join(format!("flare-videos-{}-{run:x}", std::process::id()))
            });
            Some(Arc::new(videos::VideoStore::open(dir)?))
        } else {
            None
        };
        let voice_store = if capabilities.speech.as_ref().is_some_and(|s| s.voice_cloning) {
            let dir = config.audio_voices_dir.clone().unwrap_or_else(|| {
                std::env::temp_dir().join(format!("flare-voices-{}-{run:x}", std::process::id()))
            });
            Some(Arc::new(audio::VoiceStore::new(dir)?))
        } else {
            None
        };
        if let Some(admin_bind) = config.admin_bind
            && !admin_bind.ip().to_canonical().is_loopback()
        {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!("admin_bind {admin_bind} must use a loopback IP address"),
            )
            .into());
        }
        config.validate_thinking_budget(&frontend, &model)?;
        let resolved_aliases =
            models::validate_and_resolve_aliases(&model.contract, &config.model_aliases)?;
        let aliases = Arc::new(std::sync::RwLock::new(models::ModelAliases::new(
            model.clone(),
            capabilities.clone(),
            config.served_names.clone(),
            resolved_aliases,
            config.thinking_token_budget,
        )));
        if let Some(verifier) = &config.qos_verifier {
            managed::validate_startup_pre_runtime(verifier, &config, &model, &capabilities)?;
        }
        let ingress_capacity = config
            .queue_capacity
            .checked_add(model.limits.max_active)
            .ok_or("HTTP request capacity overflows")?;
        let max_encode_threads = config
            .frontend_workers
            .min(frontend.max_encode_threads());
        let frontend = Arc::new(frontend.with_max_encode_threads(max_encode_threads));
        // SAFETY: The caller grants exclusive graph/storage access and retains
        // their owners until drain. This server propagates that obligation to the
        // native worker and reports uncertain drain through StartFailure or close.
        let runtime = if diffusion_only {
            let _ = graph_cost_cache;
            ServingRuntime::Diffusion(Arc::new(unsafe {
                DiffusionRuntime::start_retaining_drain(
                    manifest,
                    model,
                    config.queue_capacity,
                    config.event_capacity,
                    peers,
                    config.diffusion_scheduling_policy,
                )?
            }))
        } else {
            let grammar = if capabilities.produces(crate::model::Modality::Text) {
                let delimiters =
                    crate::model::reasoning_delimiter_tokens(&frontend, &model.contract.frontend)?;
                Some(Arc::new(crate::grammar::GrammarCompiler::new(
                    frontend.tokenizer(),
                    model.contract.vocabulary,
                    &model.eos_token_ids,
                    &delimiters,
                )?))
            } else {
                None
            };
            let runtime = Arc::new(unsafe {
                ModelRuntime::start_with_graph_cost_cache_and_qos(
                    manifest,
                    model,
                    config.queue_capacity,
                    config.event_capacity,
                    frontend.clone(),
                    peers,
                    config.scheduling_policy.clone(),
                    config.diffusion_scheduling_policy,
                    config.log_to_stderr,
                    graph_cost_cache,
                    config.qos_verifier.is_some(),
                    config.lora_span_decode_skip,
                )?
            });
            ServingRuntime::Text {
                model: runtime,
                grammar,
            }
        };
        // Discover exported overlay geometry and pre-load any configured startup LoRA overlays
        // before binding the HTTP listener.
        let overlays = match &runtime {
            ServingRuntime::Text { model: text_runtime, .. } => {
                let mut geometry = match overlays::OverlayGeometry::discover(
                    text_runtime.manifest_buffers(),
                    text_runtime.world_size(),
                    text_runtime.config().contract.vocabulary,
                ) {
                    Ok(g) => g,
                    Err(error) => {
                        let shutdown = runtime.close();
                        return Err(StartFailure {
                            message: error,
                            drained: shutdown.drained,
                        });
                    }
                };
                if !text_runtime.engram_tables().is_empty() {
                    geometry.engram = Some(overlays::EngramOverlayGeometry {
                        tables: text_runtime.engram_tables().to_vec(),
                    });
                }
                let manager = match overlays::OverlayManager::new_with_engram(
                    geometry,
                    config.lora_dir.clone(),
                    text_runtime.engram_overlays().to_vec(),
                    || {
                        let raw = match text_runtime
                            .read_rank0_buffer("lora_layer_range".to_owned(), 0, 8)
                        {
                            Ok(raw) => raw,
                            Err(Error::Admission(
                                AdmissionError::Invalid(_) | AdmissionError::Conflict(_),
                            )) => return Ok(None),
                            Err(err) => return Err(err),
                        };
                        let start = i32::from_le_bytes(raw[0..4].try_into().unwrap());
                        let end = i32::from_le_bytes(raw[4..8].try_into().unwrap());
                        if start < 0 || end < start {
                            return Err(Error::execution(
                                ExecutionError::Manifest,
                                format!("invalid lora_layer_range [{start}, {end}]"),
                            ));
                        }
                        Ok(Some((start as usize, end as usize)))
                    },
                ) {
                    Ok(m) => Arc::new(m),
                    Err(error) => {
                        let shutdown = runtime.close();
                        return Err(StartFailure {
                            message: error,
                            drained: shutdown.drained,
                        });
                    }
                };
                if let Err(error) = manager.load_startup_overlays(
                    &config.lora_overlays,
                    text_runtime.config(),
                    &aliases,
                    &|per_rank| text_runtime.upload_rank_buffers(per_rank),
                ) {
                    let shutdown = runtime.close();
                    return Err(StartFailure {
                        message: error,
                        drained: shutdown.drained,
                    });
                }
                manager
            }
            ServingRuntime::Diffusion(_) => {
                if !config.lora_overlays.is_empty() {
                    let shutdown = runtime.close();
                    return Err(StartFailure {
                        message: Error::admission(
                            AdmissionError::Feature,
                            "--lora-overlay is not supported on diffusion-only cores",
                        ),
                        drained: shutdown.drained,
                    });
                }
                Arc::new(
                    overlays::OverlayManager::new(
                        overlays::OverlayGeometry::default(),
                        config.lora_dir.clone(),
                        || Ok(None),
                    )
                    .expect("empty overlay geometry is valid"),
                )
            }
        };
        let managed_qos = match &config.qos_verifier {
            Some(verifier) => {
                let alias_guard = aliases.read().unwrap_or_else(|e| e.into_inner());
                match managed::ManagedQos::from_config(
                    verifier,
                    &config,
                    runtime.config(),
                    &capabilities,
                    &alias_guard,
                ) {
                    Ok(qos) => Some(qos),
                    Err(error) => {
                        drop(alias_guard);
                        let shutdown = runtime.close();
                        return Err(StartFailure {
                            message: error,
                            drained: shutdown.drained,
                        });
                    }
                }
            }
            None => None,
        };
        let observatory = match &runtime {
            ServingRuntime::Text {
                model: text_runtime,
                ..
            } => {
                let obs_geom = match observatory::ObservatoryGeometry::discover(
                    text_runtime.manifest_buffers(),
                    text_runtime.max_resume_batch(),
                    text_runtime.has_scored_prefill(),
                ) {
                    Ok(g) => g,
                    Err(error) => {
                        let shutdown = runtime.close();
                        return Err(StartFailure {
                            message: error,
                            drained: shutdown.drained,
                        });
                    }
                };
                observatory::ObservatoryState::new(obs_geom, Arc::clone(text_runtime.tap_hub()))
            }
            ServingRuntime::Diffusion(_) => observatory::ObservatoryState::new(
                observatory::ObservatoryGeometry::default(),
                observatory::TapHub::new(),
            ),
        };
        // Return temporary glibc heap arenas allocated during runtime and grammar
        // startup before binding the HTTP listener and accepting traffic.
        flare_eos::trim_host_heap();
        let (shutdown_watch_tx, _) = watch::channel(false);
        let continuations = Arc::new(continuations::ContinuationStore::default());
        let response_model = {
            let guard = aliases.read().unwrap_or_else(|e| e.into_inner());
            if guard.is_configured() {
                guard
                    .aliases()
                    .first()
                    .map(|alias| alias.name.clone())
                    .unwrap_or_else(|| {
                        models::response_name(runtime.config(), &config.served_names).to_owned()
                    })
            } else {
                models::response_name(runtime.config(), &config.served_names).to_owned()
            }
        };
        let owner_header = match config
            .owner_header
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(name) => Some(
                axum::http::header::HeaderName::from_bytes(name.as_bytes()).map_err(|err| {
                    StartFailure::from(Error::admission(
                        AdmissionError::Invalid,
                        format!("invalid owner_header {name:?}: {err}"),
                    ))
                })?,
            ),
            None => None,
        };
        let max_connections = ingress_capacity.max(64).saturating_mul(4).min(4096);
        let control_capacity = (max_connections / 2).clamp(16, 128);
        let telemetry_capacity = control_capacity.min(32);
        let state = Arc::new(HttpState {
            first_response: Arc::new(latency::FirstResponseSamples::default()),
            log_to_stderr: config.log_to_stderr,
            runtime: runtime.clone(),
            capabilities,
            frontend,
            images: images.map(Arc::new),
            frontend_slots: Arc::new(Semaphore::new(config.frontend_workers)),
            ingress_slots: Arc::new(Semaphore::new(ingress_capacity)),
            websockets: Arc::new(websocket::WebSocketLimits::for_http_connections(
                max_connections,
            )),
            control_slots: Arc::new(Semaphore::new(control_capacity)),
            telemetry_slots: Arc::new(Semaphore::new(telemetry_capacity)),
            max_body_bytes: config.max_body_bytes,
            frontend_capacity: config.frontend_workers,
            ingress_capacity,
            run,
            ids: AtomicU64::new(1),
            api_key: config.api_key.clone().filter(|k| !k.is_empty()),
            allowed_origins,
            admin_api_key: config.admin_api_key.clone().filter(|k| !k.is_empty()),
            allow_unauthenticated_admin: config.allow_unauthenticated_admin,
            owner_header,
            enable_grpc_continuations: config.enable_grpc_continuations,
            videos: video_store,
            voice_store,
            responses: Arc::new(responses::ResponseStore::default()),
            continuations,
            served_names: config.served_names.clone(),
            thinking_token_budget: config.thinking_token_budget,
            thinking_loop_guard: config.thinking_loop_guard,
            alias_thinking_loop_guards: config.alias_thinking_loop_guards.clone(),
            context_hint: config.context_hint.clone(),
            capacity_hint: config.capacity_hint.clone(),
            response_model,
            aliases,
            overlays,
            observatory,
            started: Instant::now(),
            generated: Mutex::new(VecDeque::new()),
            accepting: Mutex::new(true),
            sleep_paused_admission: AtomicBool::new(false),
            sleep_on_idle: config.sleep_on_idle,
            sleep_on_idle_level: config.sleep_on_idle_level,
            wake_on_request: config.wake_on_request,
            last_activity_ms: AtomicU64::new(0),
            shutdown_tx: shutdown_watch_tx,
            admin_lock: Arc::new(tokio::sync::Mutex::new(())),
            in_flight_wake: Mutex::new(None),
            chat_prefixes: Mutex::new(http::ChatPrefixCache::default()),
            traces: Arc::new(traces::TraceStore::default()),
            streams: Arc::new(crate::stream::StreamManager::new(
                runtime.named_checkpoint_dir().ok().flatten(),
            )),
            qos: managed_qos,
        });
        Self::spawn_http_server(
            state,
            runtime,
            config.bind,
            config.admin_bind,
            config.log_to_stderr,
            config.served_names,
            config.max_body_bytes,
            max_connections,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn_http_server(
        state: Arc<HttpState>,
        runtime: ServingRuntime,
        bind: SocketAddr,
        admin_bind_cfg: Option<SocketAddr>,
        log_to_stderr: bool,
        served_names: Vec<String>,
        max_body_bytes: usize,
        max_connections: usize,
    ) -> std::result::Result<Self, StartFailure> {
        let server_state = state.clone();
        let (ready_tx, ready_rx) =
            std::sync::mpsc::sync_channel::<Result<(SocketAddr, Option<SocketAddr>)>>(1);
        let (shutdown_tx, shutdown_rx) = oneshot::channel();
        let runtime_model = runtime.clone();
        let http_alive = Arc::new(AtomicBool::new(false));
        let worker_alive = http_alive.clone();
        let thread = match thread::Builder::new()
            .name("flare-http".into())
            .spawn(move || {
                let runtime = tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(2)
                    .enable_all()
                    .build()
                    .map_err(|error| Error::Execution(ExecutionError::Worker(Failure::caused_by(format!("cannot create HTTP runtime: {error}"), error))))?;
                runtime.block_on(async move {
                    let _lifetime = HttpLifetime(worker_alive.clone());
                    let shutdown_state = state.clone();
                    let sampler = state.clone();
                    tokio::spawn(async move {
                        let mut ticks = tokio::time::interval(GENERATED_SAMPLE_PERIOD);
                        loop {
                            ticks.tick().await;
                            sampler.sample_generated();
                        }
                    });
                    if let Some(idle_timeout) = state.sleep_on_idle {
                        let idle_state = state.clone();
                        tokio::spawn(async move {
                            idle_sleep_loop(idle_state, idle_timeout).await;
                        });
                    }
                    let listener = match tokio::net::TcpListener::bind(bind).await {
                        Ok(listener) => listener,
                        Err(error) => {
                            let error = Error::Execution(ExecutionError::Worker(Failure::caused_by(format!("cannot bind HTTP listener: {error}"), error)));
                            let _ = ready_tx.send(Err(error.clone()));
                            return Err(error);
                        }
                    };
                    let address = listener.local_addr().map_err(|error| Error::Execution(ExecutionError::Worker(Failure::caused_by(error.to_string(), error))))?;
                    let mount_admin_on_main = if state.qos.is_some() {
                        false
                    } else {
                        match admin_bind_cfg {
                            Some(admin_bind) => {
                                admin_bind.port() != 0
                                    && managed::same_canonical_socket(admin_bind, address)
                            }
                            None => address.ip().to_canonical().is_loopback(),
                        }
                    };
                    let dedicated_admin_listener = match admin_bind_cfg {
                        Some(admin_bind) if !mount_admin_on_main => {
                            let tcp = match tokio::net::TcpListener::bind(admin_bind).await {
                                Ok(tcp) => tcp,
                                Err(error) => {
                                    let error = Error::Execution(ExecutionError::Worker(
                                        Failure::caused_by(
                                            format!("cannot bind admin HTTP listener on {admin_bind}: {error}"),
                                            error,
                                        ),
                                    ));
                                    let _ = ready_tx.send(Err(error.clone()));
                                    return Err(error);
                                }
                            };
                            let admin_addr = tcp.local_addr().map_err(|error| {
                                Error::Execution(ExecutionError::Worker(Failure::caused_by(
                                    error.to_string(),
                                    error,
                                )))
                            })?;
                            if state.qos.is_some()
                                && let Err(error) =
                                    managed::validate_post_bind_admin_port(address, admin_addr)
                            {
                                let _ = ready_tx.send(Err(error.clone()));
                                return Err(error);
                            }
                            Some((
                                admin_addr,
                                listener::HttpListener::with_limits(
                                    tcp,
                                    log_to_stderr,
                                    64,
                                ),
                            ))
                        }
                        _ => None,
                    };
                    let admin_address = if mount_admin_on_main {
                        Some(address)
                    } else {
                        dedicated_admin_listener.as_ref().map(|(addr, _)| *addr)
                    };
                    let mount_admin_control_on_main = should_mount_admin_control_on_main(
                        state.qos.is_some(),
                        dedicated_admin_listener.is_some(),
                        mount_admin_on_main,
                        state.admin_api_key.is_some(),
                    );
                    let mut main_router = router_with_admin_control(
                        state.clone(),
                        &served_names,
                        max_body_bytes,
                        mount_admin_control_on_main,
                    );
                    if mount_admin_on_main {
                        main_router = main_router
                            .merge(overlays::admin_router(state.clone()))
                            .merge(observatory::admin_router(state.clone()))
                            .merge(traces::admin_router(state.clone()));
                    }
                    main_router = main_router.layer(Extension(AdminListenerEnabled(mount_admin_on_main)));
                    let listener = listener::HttpListener::with_limits(
                        listener,
                        log_to_stderr,
                        max_connections,
                    );
                    worker_alive.store(true, Ordering::Release);
                    let _ = ready_tx.send(Ok((address, admin_address)));
                    let (drain_tx, drain_rx) = oneshot::channel();
                    let (admin_drain_tx, admin_drain_rx) = oneshot::channel();
                    let mut serving = tokio::spawn(async move {
                        listener::serve_http(listener, main_router, async {
                            let _ = drain_rx.await;
                        })
                        .await
                    });
                    let admin_served_names = served_names.clone();
                    let admin_max_body_bytes = max_body_bytes;
                    let admin_serving = dedicated_admin_listener.map(|(_, admin_listener)| {
                        let admin_router = if state.qos.is_some() {
                            managed::admin_only_router(state.clone())
                                .layer(Extension(AdminListenerEnabled(true)))
                        } else {
                            router_with_admin_control(
                                state.clone(),
                                &admin_served_names,
                                admin_max_body_bytes,
                                true,
                            )
                            .route_layer(middleware::from_fn(overlays::require_loopback_peer))
                            .merge(overlays::admin_router(state.clone()))
                            .merge(observatory::admin_router(state.clone()))
                            .merge(traces::admin_router(state.clone()))
                            .layer(Extension(AdminListenerEnabled(true)))
                        };
                        tokio::spawn(async move {
                            listener::serve_http(admin_listener, admin_router, async {
                                let _ = admin_drain_rx.await;
                            })
                            .await
                        })
                    });
                    tokio::select! {
                        result = &mut serving => {
                            let _ = admin_drain_tx.send(());
                            if let Some(handle) = admin_serving {
                                handle.abort();
                                let _ = handle.await;
                            }
                            runtime_model.request_stop();
                            return result.map_err(|error| Error::Execution(ExecutionError::Worker(Failure::caused_by(error.to_string(), error))))?.map_err(|error| Error::Execution(ExecutionError::Worker(Failure::caused_by(error.to_string(), error))));
                        }
                        _ = shutdown_rx => {}
                    }
                    shutdown_state.frontend_slots.close();
                    shutdown_state.ingress_slots.close();
                    let _ = shutdown_state.shutdown_tx.send(true);
                    let _ = drain_tx.send(());
                    let _ = admin_drain_tx.send(());
                    if let Some(mut handle) = admin_serving {
                        if tokio::time::timeout(Duration::from_secs(5), &mut handle)
                            .await
                            .is_err()
                        {
                            handle.abort();
                            let _ = handle.await;
                        }
                    }
                    match tokio::time::timeout(Duration::from_secs(5), &mut serving).await {
                        Ok(result) => result
                            .map_err(|error| Error::Execution(ExecutionError::Worker(Failure::caused_by(error.to_string(), error))))?
                            .map_err(|error| Error::Execution(ExecutionError::Worker(Failure::caused_by(error.to_string(), error)))),
                        Err(_) => {
                            serving.abort();
                            let _ = serving.await;
                            Ok(())
                        }
                    }
                })
            }) {
            Ok(thread) => thread,
            Err(error) => {
                let shutdown = runtime.close();
                return Err(StartFailure {
                    message: Error::Execution(ExecutionError::Worker(Failure::caused_by(format!("cannot start HTTP thread: {error}"), error))),
                    drained: shutdown.drained,
                });
            }
        };
        match ready_rx.recv() {
            Ok(Ok((address, admin_address))) => Ok(Self {
                address,
                admin_address,
                runtime,
                control: Mutex::new(HttpControl {
                    stop: Some(shutdown_tx),
                    thread: Some(thread),
                }),
                shutdown: Mutex::new(None),
                dashboard: Mutex::new(None),
                state: server_state,
                http_alive,
            }),
            result => {
                let returned = thread.join().ok().and_then(Result::err);
                let shutdown = runtime.close();
                Err(StartFailure {
                    message: match result {
                        Ok(Err(error)) => error,
                        Err(disconnected) => readiness_failure(
                            "HTTP thread exited before readiness",
                            disconnected,
                            returned,
                        ),
                        Ok(Ok(_)) => unreachable!("ready success handled above"),
                    },
                    drained: shutdown.drained,
                })
            }
        }
    }
    pub fn address(&self) -> SocketAddr {
        self.address
    }
    /// Loopback socket address serving `/admin/*` overlay endpoints, if enabled.
    pub fn admin_address(&self) -> Option<SocketAddr> {
        self.admin_address
    }
    /// Whether the authenticated routes require the serving key.
    pub fn requires_api_key(&self) -> bool {
        self.state.api_key.is_some()
    }
    /// Structural input/output capabilities derived from the loaded model core.
    pub fn capabilities(&self) -> &crate::model::CoreCapabilities {
        &self.state.capabilities
    }
    /// Both the HTTP serving loop and the native model worker remain live.
    pub fn healthy(&self) -> bool {
        self.http_alive.load(Ordering::Acquire) && self.runtime.healthy()
    }
    /// Lock-free telemetry snapshot from the core's persistent worker, when present.
    pub fn persistent_worker_snapshot(&self) -> Option<PersistentWorkerSnapshot> {
        self.runtime.persistent_worker_snapshot()
    }
    /// Attach lock-free `AsyncTransfer` channel handles for Prometheus telemetry reporting.
    #[cfg(feature = "runtime-core")]
    pub fn attach_async_transfers(
        &self,
        channels: Vec<Arc<crate::async_transfer::AsyncTransferRuntime>>,
    ) {
        self.runtime.attach_async_transfers(channels);
    }
    /// Attach a VMM sleep/wake controller owned by the loaded model.
    pub fn attach_sleep_controller(&self, controller: Arc<dyn SleepController>) {
        self.runtime.attach_sleep_controller(controller);
    }
    /// Current VMM sleep state.
    pub fn sleep_status(&self) -> SleepStatus {
        self.runtime.sleep_status()
    }
    /// Evict all unpinned GPU prefix-cache checkpoints and notify any attached host store.
    pub fn reset_cache(&self) -> Result<CacheResetReport> {
        self.runtime.reset_cache()
    }
    pub fn snapshot(&self) -> ServerSnapshot {
        let accepting = *self.state.accepting.lock().unwrap_or_else(|e| e.into_inner());
        let healthy = self.healthy();
        ServerSnapshot {
            first_response: self.state.first_response.snapshot(),
            session_id: self.state.run,
            sampled_at_ns: observation::monotonic_ns(),
            uptime: self.state.started.elapsed(),
            healthy,
            ready: healthy && accepting && !self.state.ingress_slots.is_closed(),
            accepting,
            ingress_active: self.state.ingress_capacity.saturating_sub(self.state.ingress_slots.available_permits()),
            ingress_capacity: self.state.ingress_capacity,
            frontend_active: self.state.frontend_capacity.saturating_sub(self.state.frontend_slots.available_permits()),
            frontend_capacity: self.state.frontend_capacity,
            model: self.runtime.metrics().snapshot(self.runtime.config().has_learned_drafts()),
        }
    }
    /// Rejects subsequent HTTP generation requests while admitted responses finish.
    pub fn pause_admission(&self) {
        let mut accepting = self.state.accepting.lock().unwrap_or_else(|e| e.into_inner());
        self.state
            .sleep_paused_admission
            .store(false, Ordering::Release);
        *accepting = false;
    }
    pub fn resume_admission(&self) {
        let mut accepting = self.state.accepting.lock().unwrap_or_else(|e| e.into_inner());
        if !self.healthy() || self.state.ingress_slots.is_closed() {
            self.state
                .sleep_paused_admission
                .store(false, Ordering::Release);
            return;
        }
        if self.runtime.sleep_or_transitioning() {
            // Defer reopening HTTP admission until the sleep lifecycle returns to awake.
            self.state
                .sleep_paused_admission
                .store(true, Ordering::Release);
            return;
        }
        self.state
            .sleep_paused_admission
            .store(false, Ordering::Release);
        *accepting = true;
    }
    /// Waits for HTTP preparation and response owners after admission is paused.
    /// A timed-out wait leaves the server paused and permits resuming admission.
    pub fn wait_for_requests(&self, timeout: Duration) -> bool {
        let started = Instant::now();
        loop {
            match ingress_drain_poll(&self.state) {
                Some(true) => return true,
                None => return false,
                Some(false) => {}
            }
            if !self.healthy() || started.elapsed() >= timeout {
                return false;
            }
            thread::sleep(Duration::from_millis(10).min(timeout.saturating_sub(started.elapsed())));
        }
    }
    pub fn wait(&self, timeout: Duration) -> bool {
        self.runtime.wait(timeout) && self.healthy()
    }
    pub fn start_dashboard(&self) -> std::io::Result<bool> {
        let _control = self.control.lock().unwrap_or_else(|e| e.into_inner());
        let mut dashboard = self.dashboard.lock().unwrap_or_else(|e| e.into_inner());
        if dashboard.is_none() && self.healthy() {
            *dashboard = dashboard::Dashboard::start(
                self.runtime.metrics_handle(),
                format!("{} · {}", self.runtime.config().model_id, self.address),
                self.runtime.config().has_learned_drafts(),
            )?;
        }
        Ok(dashboard.is_some())
    }
    pub fn stop_dashboard(&self) {
        self.dashboard
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
    }
    pub fn close(&self) -> Shutdown {
        let mut control = self.control.lock().unwrap_or_else(|e| e.into_inner());
        self.stop_dashboard();
        if let Some(shutdown) = self
            .shutdown
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
        {
            return shutdown;
        }
        {
            let mut accepting = self.state.accepting.lock().unwrap_or_else(|e| e.into_inner());
            *accepting = false;
            // Closing retains admitted permits but permanently prevents resume,
            // before the HTTP worker can observe its shutdown signal.
            self.state.ingress_slots.close();
            let _ = self.state.shutdown_tx.send(true);
        }
        if let Some(stop) = control.stop.take() {
            let _ = stop.send(());
        }
        let mut http_error = None;
        if let Some(thread) = control.thread.take() {
            match thread.join() {
                Ok(Ok(())) => {}
                Ok(Err(error)) => {
                    http_error = Some(error);
                }
                Err(_) => {
                    http_error = Some(Error::execution(
                        ExecutionError::Worker,
                        "HTTP thread panicked",
                    ));
                }
            }
        }
        let mut shutdown = self.runtime.close();
        finalize_video_decoder_shutdown(&mut shutdown, self.state.images.as_ref());
        if shutdown.error.is_none() { shutdown.error = http_error; }
        *self.shutdown.lock().unwrap_or_else(|e| e.into_inner()) = Some(shutdown.clone());
        shutdown
    }
}
impl Drop for Server {
    fn drop(&mut self) {
        self.close();
    }
}

/// Admin control routes (`/v1/sleep`, `/v1/wake_up`, `/v1/cache/reset`), mounted exclusively on
/// `--admin-bind` when separated from the serving port.
/// Return whether `/v1/{sleep,wake_up,cache/reset}` should mount on the main serving router.
///
/// Always `false` under Managed QoS (`state.qos.is_some()`) or when a dedicated `--admin-bind`
/// listener is active. Otherwise `true` on loopback admin-enabled hosts, and also `true` on
/// non-loopback unmanaged hosts when `--admin-api-key-file` is configured (preserving CLI/Orbit
/// `--host 0.0.0.0 --admin-api-key-file` without `--admin-bind` while keeping unauthenticated
/// non-loopback listeners fail-closed `404`).
pub(in crate::server) fn should_mount_admin_control_on_main(
    has_qos: bool,
    has_dedicated_admin: bool,
    mount_admin_on_main: bool,
    has_admin_api_key: bool,
) -> bool {
    !has_qos && !has_dedicated_admin && (mount_admin_on_main || has_admin_api_key)
}

fn admin_control_router(state: Arc<HttpState>) -> Router {
    Router::new()
        .route("/v1/sleep", get(sleep_status_handler).post(sleep_handler))
        .route("/v1/wake_up", post(wake_up_handler))
        .route("/v1/cache/reset", post(cache_reset_handler))
        .with_state(state.clone())
        .route_layer(middleware::from_fn_with_state(state.clone(), admit_control))
        .route_layer(middleware::from_fn_with_state(state, admin_authorize))
}

/// Routes generation and model discovery behind API-key authentication; health
/// and metrics expose no request content and stay unauthenticated.
#[cfg(test)]
pub(crate) fn router(state: Arc<HttpState>, served_names: &[String], max_body_bytes: usize) -> Router {
    router_with_admin_control(state, served_names, max_body_bytes, true)
}

pub(in crate::server) fn router_with_admin_control(
    state: Arc<HttpState>,
    served_names: &[String],
    max_body_bytes: usize,
    include_admin_control: bool,
) -> Router {
    if state.qos.is_some() {
        return managed::router(state, served_names, max_body_bytes);
    }
    if !served_names.is_empty() {
        state
            .aliases
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .sync_served_names(served_names);
    }
    let mut authed = Router::new()
        .merge(
            models::router_with_dynamic_aliases(state.aliases.clone())
                .layer(middleware::from_fn_with_state(state.clone(), admit_control)),
        )
        .route("/v1/images/generations", post(images::generate))
        .route("/v1/images/edits", post(images::edit))
        .route("/tokenize", post(tokenize::handle))
        .route(
            "/v1/videos",
            MethodRouter::new()
                .post(videos::create)
                .get(videos::list.layer(middleware::from_fn_with_state(state.clone(), admit_control))),
        )
        .route(
            "/v1/videos/{id}",
            get(videos::retrieve)
                .delete(videos::delete)
                .layer(middleware::from_fn_with_state(state.clone(), admit_control)),
        )
        .route(
            "/v1/videos/{id}/content",
            get(videos::content).layer(middleware::from_fn_with_state(state.clone(), admit_control)),
        )
        .route("/v1/audio/speech", post(audio::create_speech))
        .route(
            "/v1/audio/voices",
            MethodRouter::new()
                .get(audio::list_voices.layer(middleware::from_fn_with_state(state.clone(), admit_control)))
                .post(audio::create_voice),
        )
        .route(
            "/v1/audio/voices/{voice_id}",
            delete(audio::delete_voice)
                .layer(middleware::from_fn_with_state(state.clone(), admit_control)),
        )
        .route("/v1/chat/completions", post(http::generate))
        .route("/v1/completions", post(http::generate))
        .route("/v1/messages", post(http::generate))
        .route("/v1/messages/count_tokens", post(http::generate))
        .route(
            "/v1/responses",
            MethodRouter::new()
                .post(http::generate)
                .get(websocket::responses_websocket),
        )
        .route(
            "/v1/responses/{id}",
            get(responses::retrieve)
                .delete(responses::delete)
                .layer(middleware::from_fn_with_state(state.clone(), admit_control)),
        )
        .route("/v1/systemone", post(protocol::decisions::generate))
        .route("/v1/decisions", post(protocol::decisions::generate))
        .merge(crate::stream::http::router(state.clone()))
        .with_state(state.clone());
    if state.enable_grpc_continuations {
        authed = authed
            .merge(tonic::service::Routes::new(grpc::service(state.clone())).into_axum_router());
    }
    let authed = authed.route_layer(middleware::from_fn_with_state(state.clone(), authorize));
    let telemetry = Router::new()
        .route("/metrics", get(metrics))
        .route("/v1/worker", get(worker_telemetry))
        .with_state(state.clone())
        .route_layer(middleware::from_fn_with_state(state.clone(), admit_telemetry));
    let public = Router::new()
        .route("/health", get(health))
        .with_state(state.clone());
    let mut app = authed.merge(telemetry).merge(public);
    if include_admin_control {
        app = app.merge(admin_control_router(state));
    }
    app.layer(DefaultBodyLimit::max(max_body_bytes))
}

async fn health(State(state): State<Arc<HttpState>>) -> Response {
    if !state.runtime.healthy() {
        return error(
            StatusCode::SERVICE_UNAVAILABLE,
            "prepared model runtime is unavailable",
        );
    }
    let sleep = state.runtime.sleep_status();
    let mut response = if sleep.is_sleeping {
        Json(json!({"status": "sleeping", "level": sleep.level})).into_response()
    } else {
        Json(json!({"status": "ok"})).into_response()
    };
    managed::attach_audience_header(&state, &mut response);
    response
}

const DEFAULT_SLEEP_TIMEOUT_SECS: u64 = 30;
const MAX_SLEEP_TIMEOUT_SECS: u64 = 3600;
pub(super) const CONTROL_MAX_BODY_BYTES: usize = 64 * 1024;
pub(super) const CONTROL_BODY_READ_TIMEOUT: Duration = Duration::from_secs(15);

pub(super) async fn read_bounded_body(
    body: axum::body::Body,
    limit: usize,
    timeout: Duration,
) -> std::result::Result<axum::body::Bytes, (StatusCode, String)> {
    match tokio::time::timeout(timeout, axum::body::to_bytes(body, limit)).await {
        Ok(Ok(bytes)) => Ok(bytes),
        Ok(Err(err)) => {
            let mut too_large = err.to_string().contains("length limit exceeded");
            let mut source = std::error::Error::source(&err);
            while !too_large
                && let Some(cause) = source
            {
                if cause.to_string().contains("length limit exceeded") {
                    too_large = true;
                }
                source = cause.source();
            }
            if too_large {
                Err((
                    StatusCode::PAYLOAD_TOO_LARGE,
                    "request body exceeds limit".into(),
                ))
            } else {
                Err((
                    StatusCode::BAD_REQUEST,
                    format!("failed to read request body: {err}"),
                ))
            }
        }
        Err(_) => Err((
            StatusCode::REQUEST_TIMEOUT,
            "request body read timed out".into(),
        )),
    }
}

#[derive(serde::Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct SleepRequestBody {
    level: Option<u8>,
    timeout_seconds: Option<u64>,
}

fn parse_sleep_params(
    query: Option<&str>,
    body: &[u8],
) -> std::result::Result<(SleepLevel, Duration), String> {
    let mut query_level: Option<u8> = None;
    let mut query_timeout: Option<u64> = None;
    if let Some(query) = query {
        for pair in query.split('&').filter(|s| !s.is_empty()) {
            let (key, val) = pair
                .split_once('=')
                .ok_or_else(|| format!("malformed query parameter {pair:?}"))?;
            match key {
                "level" => {
                    let parsed = val
                        .parse::<u8>()
                        .map_err(|_| format!("invalid sleep level {val:?}"))?;
                    query_level = Some(parsed);
                }
                "timeout_seconds" => {
                    let parsed = val
                        .parse::<u64>()
                        .map_err(|_| format!("invalid timeout_seconds {val:?}"))?;
                    query_timeout = Some(parsed);
                }
                other => return Err(format!("unknown query parameter {other:?}")),
            }
        }
    }
    if body.len() > 64 * 1024 {
        return Err("sleep request body exceeds 64 KiB limit".to_owned());
    }
    let body_req: SleepRequestBody = if body.iter().all(u8::is_ascii_whitespace) {
        SleepRequestBody::default()
    } else {
        crate::security::validate_json_safety(body, crate::security::MAX_JSON_NESTING_DEPTH)
            .map_err(|(_, msg)| msg)?;
        serde_json::from_slice(body).map_err(|e| format!("invalid JSON body: {e}"))?
    };
    if let (Some(q), Some(b)) = (query_level, body_req.level)
        && q != b
    {
        return Err(format!(
            "conflicting sleep level between query ({q}) and body ({b})"
        ));
    }
    if let (Some(q), Some(b)) = (query_timeout, body_req.timeout_seconds)
        && q != b
    {
        return Err(format!(
            "conflicting timeout_seconds between query ({q}) and body ({b})"
        ));
    }
    let raw_level = query_level.or(body_req.level).unwrap_or(1);
    let level = SleepLevel::from_u8(raw_level).map_err(|e| e.to_string())?;
    let timeout_secs = query_timeout
        .or(body_req.timeout_seconds)
        .unwrap_or(DEFAULT_SLEEP_TIMEOUT_SECS);
    if !(1..=MAX_SLEEP_TIMEOUT_SECS).contains(&timeout_secs) {
        return Err(format!(
            "timeout_seconds must be between 1 and {MAX_SLEEP_TIMEOUT_SECS}"
        ));
    }
    Ok((level, Duration::from_secs(timeout_secs)))
}

/// Poll whether paused HTTP ingress has drained:
/// - `None`: admission was resumed while waiting (abort drain).
/// - `Some(true)`: all ingress permits are free.
/// - `Some(false)`: at least one HTTP generation request is still active.
fn ingress_drain_poll(state: &HttpState) -> Option<bool> {
    let accepting = state.accepting.lock().unwrap_or_else(|e| e.into_inner());
    if *accepting {
        return None;
    }
    Some(state.ingress_slots.available_permits() == state.ingress_capacity)
}

async fn wait_for_ingress_drain(state: &HttpState, timeout: Duration) -> bool {
    let started = Instant::now();
    loop {
        match ingress_drain_poll(state) {
            Some(true) => return true,
            None => return false,
            Some(false) => {}
        }
        if !state.runtime.healthy() || started.elapsed() >= timeout {
            return false;
        }
        let remaining = timeout.saturating_sub(started.elapsed());
        tokio::time::sleep(Duration::from_millis(10).min(remaining)).await;
    }
}

fn restore_sleep_paused_admission(state: &HttpState) {
    let mut accepting = state.accepting.lock().unwrap_or_else(|e| e.into_inner());
    if state.runtime.sleep_or_transitioning() || state.overlays.is_wake_restore_pending() {
        return;
    }
    if state
        .sleep_paused_admission
        .swap(false, Ordering::AcqRel)
        && state.runtime.healthy()
        && !state.ingress_slots.is_closed()
    {
        *accepting = true;
    }
}

struct RestoreAdmissionOnDrop {
    state: Arc<HttpState>,
    armed: bool,
}

impl Drop for RestoreAdmissionOnDrop {
    fn drop(&mut self) {
        if self.armed {
            restore_sleep_paused_admission(&self.state);
        }
    }
}

async fn execute_wake_locked(
    state: &Arc<HttpState>,
) -> std::result::Result<WakeReport, (StatusCode, String)> {
    let had_pending_overlays = {
        let _overlay_guard = state.overlays.mutation_lock().lock().await;
        let non_empty = !state.overlays.wake_restore_uploads().is_empty();
        if non_empty {
            state.overlays.set_wake_restore_pending(true);
        }
        non_empty
    };
    let runtime = state.runtime.clone();
    let report = match tokio::task::spawn_blocking(move || runtime.wake_up()).await {
        Ok(Ok(report)) => report,
        Ok(Err(err)) => {
            if had_pending_overlays && state.runtime.sleep_or_transitioning() {
                state.overlays.set_wake_restore_pending(false);
            }
            return Err((status(&err), err.to_string()));
        }
        Err(_) => {
            if had_pending_overlays && state.runtime.sleep_or_transitioning() {
                state.overlays.set_wake_restore_pending(false);
            }
            return Err((
                StatusCode::INTERNAL_SERVER_ERROR,
                "wake task panicked before completion".to_owned(),
            ));
        }
    };
    let _overlay_guard = state.overlays.mutation_lock().lock().await;
    let restore_uploads = state.overlays.wake_restore_uploads();
    if !restore_uploads.is_empty() {
        let text_runtime = match state.overlay_runtime() {
            Ok(rt) => rt,
            Err(err) => return Err((status(&err), err.to_string())),
        };
        state.overlays.set_wake_restore_pending(true);
        let rt = Arc::clone(text_runtime);
        match tokio::task::spawn_blocking(move || rt.upload_rank_buffers(restore_uploads)).await {
            Ok(Ok(())) => {
                state.overlays.set_wake_restore_pending(false);
            }
            Ok(Err(err)) => return Err((status(&err), err.to_string())),
            Err(_) => {
                return Err((
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "overlay wake-restore task panicked before completion".to_owned(),
                ));
            }
        }
    } else {
        state.overlays.set_wake_restore_pending(false);
    }
    drop(_overlay_guard);
    state.touch_activity();
    restore_sleep_paused_admission(state);
    Ok(report)
}

async fn sleep_status_handler(State(state): State<Arc<HttpState>>) -> Response {
    if !state.runtime.healthy() {
        return error(
            StatusCode::SERVICE_UNAVAILABLE,
            "prepared model runtime is unavailable",
        );
    }
    Json(state.runtime.sleep_status()).into_response()
}

async fn sleep_handler(
    State(state): State<Arc<HttpState>>,
    request: Request,
) -> Response {
    let uri = request.uri().clone();
    let body = match read_bounded_body(
        request.into_limited_body(),
        CONTROL_MAX_BODY_BYTES,
        CONTROL_BODY_READ_TIMEOUT,
    )
    .await
    {
        Ok(bytes) => bytes,
        Err((code, message)) => return error(code, message),
    };
    let (level, timeout) = match parse_sleep_params(uri.query(), &body) {
        Ok(parsed) => parsed,
        Err(message) => return error(StatusCode::BAD_REQUEST, message),
    };
    let admin = state.admin_lock.clone().lock_owned().await;
    if *state.shutdown_tx.borrow() || !state.runtime.healthy() {
        return error(
            StatusCode::SERVICE_UNAVAILABLE,
            "prepared model runtime is unavailable",
        );
    }
    if let Err(err) = state.runtime.validate_sleep(level) {
        return error(status(&err), err);
    }
    let started = Instant::now();
    let already_sleeping = state.runtime.sleep_status().is_sleeping;
    let mut rollback_on_cancel = RestoreAdmissionOnDrop {
        state: state.clone(),
        armed: false,
    };
    if !already_sleeping {
        let mut accepting = state.accepting.lock().unwrap_or_else(|e| e.into_inner());
        if *accepting {
            *accepting = false;
            state.sleep_paused_admission.store(true, Ordering::Release);
            rollback_on_cancel.armed = true;
        }
    }
    if !already_sleeping && !wait_for_ingress_drain(&state, timeout).await {
        return error(
            StatusCode::CONFLICT,
            "timed out waiting for active requests to finish before sleep",
        );
    }
    // Native sleep is now starting and cannot be cancelled; transfer admin_lock
    // and failure-rollback ownership into a detached task so client disconnect
    // cannot drop admin_lock early or wedge admission on failure.
    rollback_on_cancel.armed = false;
    let remaining = timeout.saturating_sub(started.elapsed()).max(Duration::from_secs(1));
    let sleep_state = state.clone();
    let result = tokio::spawn(async move {
        let _admin = admin;
        let runtime = sleep_state.runtime.clone();
        match tokio::task::spawn_blocking(move || runtime.sleep(level, remaining)).await {
            Ok(Ok(report)) => Ok(report),
            Ok(Err(err)) => {
                restore_sleep_paused_admission(&sleep_state);
                Err((status(&err), err.to_string()))
            }
            Err(_) => {
                restore_sleep_paused_admission(&sleep_state);
                Err((
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "sleep task panicked before completion".to_owned(),
                ))
            }
        }
    })
    .await;
    match result {
        Ok(Ok(report)) => Json(json!({
            "is_sleeping": true,
            "level": report.level,
            "reclaimed_bytes": report.reclaimed_bytes,
            "kept_mapped_bytes": report.kept_mapped_bytes,
            "host_backup_bytes": report.host_backup_bytes,
            "evicted_checkpoints": report.evicted_checkpoints,
            "evicted_pages": report.evicted_pages,
            "elapsed_ms": started.elapsed().as_millis() as u64,
        }))
        .into_response(),
        Ok(Err((code, message))) => error(code, message),
        Err(_) => error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "sleep task panicked before completion",
        ),
    }
}

async fn wake_up_handler(
    State(state): State<Arc<HttpState>>,
    request: Request,
) -> Response {
    let body = match read_bounded_body(
        request.into_limited_body(),
        CONTROL_MAX_BODY_BYTES,
        CONTROL_BODY_READ_TIMEOUT,
    )
    .await
    {
        Ok(bytes) => bytes,
        Err((code, message)) => return error(code, message),
    };
    if !body.iter().all(u8::is_ascii_whitespace) {
        if let Err((code, msg)) =
            crate::security::validate_json_safety(&body, crate::security::MAX_JSON_NESTING_DEPTH)
        {
            return error(code, msg);
        }
        let parsed: std::result::Result<serde_json::Map<String, Value>, _> =
            serde_json::from_slice(&body);
        if let Err(err) = parsed {
            return error(StatusCode::BAD_REQUEST, format!("invalid JSON body: {err}"));
        }
    }
    let wake_state = state.clone();
    let result = tokio::spawn(async move {
        let _admin = wake_state.admin_lock.clone().lock_owned().await;
        if *wake_state.shutdown_tx.borrow() {
            return Err((
                StatusCode::SERVICE_UNAVAILABLE,
                "prepared model runtime is unavailable".to_owned(),
            ));
        }
        if let Err(err) = wake_state.runtime.validate_wake() {
            return Err((status(&err), err.to_string()));
        }
        let started = Instant::now();
        execute_wake_locked(&wake_state)
            .await
            .map(|report| (report, started.elapsed()))
    })
    .await;
    match result {
        Ok(Ok((report, elapsed))) => Json(json!({
            "is_sleeping": false,
            "level": Value::Null,
            "restored_bytes": report.restored_bytes,
            "elapsed_ms": elapsed.as_millis() as u64,
        }))
        .into_response(),
        Ok(Err((code, message))) => error(code, message),
        Err(_) => error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "wake task panicked before completion",
        ),
    }
}

pub(crate) async fn idle_sleep_loop(state: Arc<HttpState>, idle_timeout: Duration) {
    let mut shutdown_rx = state.shutdown_tx.subscribe();
    let poll = (idle_timeout / 4)
        .max(Duration::from_millis(25))
        .min(Duration::from_secs(1));
    loop {
        tokio::select! {
            _ = tokio::time::sleep(poll) => {}
            _ = shutdown_rx.changed() => {
                if *shutdown_rx.borrow() {
                    return;
                }
            }
        }
        if *shutdown_rx.borrow() || !state.runtime.healthy() {
            return;
        }
        // Any active HTTP request (including long-lived SSE streams) keeps the idle clock reset.
        if state.ingress_slots.available_permits() < state.ingress_capacity {
            state.touch_activity();
            continue;
        }
        if !state.runtime.has_sleep_controller()
            || state.runtime.sleep_or_transitioning()
            || state.idle_elapsed() < idle_timeout
        {
            continue;
        }
        let _admin = tokio::select! {
            guard = state.admin_lock.lock() => guard,
            _ = shutdown_rx.changed() => {
                if *shutdown_rx.borrow() {
                    return;
                }
                continue;
            }
        };
        if !state.runtime.healthy()
            || !state.runtime.has_sleep_controller()
            || state.runtime.sleep_or_transitioning()
        {
            continue;
        }
        if state.ingress_slots.available_permits() < state.ingress_capacity
            || state.idle_elapsed() < idle_timeout
        {
            continue;
        }
        let level = state
            .sleep_on_idle_level
            .resolve(state.runtime.default_sleep_level());
        if let Err(err) = state.runtime.validate_sleep(level) {
            if state.log_to_stderr {
                eprintln!("warning: idle sleep (level {}) skipped: {err}", level.as_u8());
            }
            if matches!(err, Error::Admission(AdmissionError::Feature(_))) {
                return;
            }
            state.touch_activity();
            continue;
        }
        {
            let mut accepting = state.accepting.lock().unwrap_or_else(|e| e.into_inner());
            if !*accepting {
                // Respect explicit operator admission pause instead of overriding it.
                continue;
            }
            if state.ingress_slots.available_permits() < state.ingress_capacity {
                state.touch_activity();
                continue;
            }
            if state.idle_elapsed() < idle_timeout {
                continue;
            }
            *accepting = false;
            state.sleep_paused_admission.store(true, Ordering::Release);
        }
        let drain_timeout = Duration::from_secs(DEFAULT_SLEEP_TIMEOUT_SECS);
        if !wait_for_ingress_drain(&state, drain_timeout).await {
            restore_sleep_paused_admission(&state);
            state.touch_activity();
            continue;
        }
        let runtime = state.runtime.clone();
        let result = tokio::task::spawn_blocking(move || runtime.sleep(level, drain_timeout)).await;
        match result {
            Ok(Ok(_report)) => {}
            Ok(Err(err)) => {
                if !state.runtime.sleep_status().is_sleeping {
                    restore_sleep_paused_admission(&state);
                }
                if state.log_to_stderr {
                    eprintln!("warning: idle sleep (level {}) failed: {err}", level.as_u8());
                }
                if matches!(err, Error::Admission(AdmissionError::Feature(_))) {
                    return;
                }
                state.touch_activity();
            }
            Err(_) => {
                if !state.runtime.sleep_status().is_sleeping {
                    restore_sleep_paused_admission(&state);
                }
                state.touch_activity();
            }
        }
    }
}

struct ClearInFlightWake {
    state: Arc<HttpState>,
    cleared: bool,
}

impl ClearInFlightWake {
    fn clear(&mut self) {
        if !self.cleared {
            self.cleared = true;
            *self
                .state
                .in_flight_wake
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = None;
        }
    }
}

impl Drop for ClearInFlightWake {
    fn drop(&mut self) {
        self.clear();
    }
}

async fn run_detached_auto_wake(
    state: &Arc<HttpState>,
    clear_guard: &mut ClearInFlightWake,
) -> AutoWakeResult {
    let mut shutdown_rx = state.shutdown_tx.subscribe();
    let admin = loop {
        if *shutdown_rx.borrow() {
            return Err((
                StatusCode::SERVICE_UNAVAILABLE,
                "prepared model runtime is unavailable".into(),
            ));
        }
        tokio::select! {
            guard = state.admin_lock.clone().lock_owned() => break guard,
            changed = shutdown_rx.changed() => {
                if changed.is_err() || *shutdown_rx.borrow() {
                    return Err((
                        StatusCode::SERVICE_UNAVAILABLE,
                        "prepared model runtime is unavailable".into(),
                    ));
                }
            }
        }
    };
    let outcome = if *shutdown_rx.borrow() || !state.runtime.healthy() {
        Err((
            StatusCode::SERVICE_UNAVAILABLE,
            "prepared model runtime is unavailable".into(),
        ))
    } else if !state.runtime.sleep_or_transitioning() && !state.overlays.is_wake_restore_pending() {
        restore_sleep_paused_admission(state);
        Ok(())
    } else if !state.sleep_paused_admission.load(Ordering::Acquire) {
        Err((
            StatusCode::SERVICE_UNAVAILABLE,
            "HTTP admission is paused".into(),
        ))
    } else {
        execute_wake_locked(state).await.map(|_| ())
    };
    // Clear the singleflight slot before releasing admin_lock so awakened waiters
    // observe restored admission and an uncontended lock, while post-failure
    // arrivals can initiate a fresh wake attempt.
    clear_guard.clear();
    drop(admin);
    outcome
}

fn start_or_join_auto_wake(state: &Arc<HttpState>) -> AutoWakeReceiver {
    let mut slot = state
        .in_flight_wake
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if let Some(rx) = slot.as_ref() {
        return rx.clone();
    }
    let (tx, rx) = watch::channel(None);
    *slot = Some(rx.clone());
    drop(slot);

    let wake_state = state.clone();
    tokio::spawn(async move {
        let mut clear_guard = ClearInFlightWake {
            state: wake_state.clone(),
            cleared: false,
        };
        let outcome = run_detached_auto_wake(&wake_state, &mut clear_guard).await;
        clear_guard.clear();
        let _ = tx.send(Some(outcome));
    });

    rx
}

async fn wake_for_request(state: &Arc<HttpState>) -> AutoWakeResult {
    let mut shutdown_rx = state.shutdown_tx.subscribe();
    if *shutdown_rx.borrow() {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            "prepared model runtime is unavailable".into(),
        ));
    }
    let mut rx = start_or_join_auto_wake(state);
    loop {
        if let Some(outcome) = rx.borrow_and_update().clone() {
            return outcome;
        }
        tokio::select! {
            changed = rx.changed() => {
                if let Some(outcome) = rx.borrow_and_update().clone() {
                    return outcome;
                }
                if changed.is_err() {
                    return Err((
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "wake task exited before completion".into(),
                    ));
                }
            }
            changed = shutdown_rx.changed() => {
                if changed.is_err() || *shutdown_rx.borrow() {
                    return Err((
                        StatusCode::SERVICE_UNAVAILABLE,
                        "prepared model runtime is unavailable".into(),
                    ));
                }
            }
        }
    }
}

async fn cache_reset_handler(
    State(state): State<Arc<HttpState>>,
    request: Request,
) -> Response {
    let body = match read_bounded_body(
        request.into_limited_body(),
        CONTROL_MAX_BODY_BYTES,
        CONTROL_BODY_READ_TIMEOUT,
    )
    .await
    {
        Ok(bytes) => bytes,
        Err((code, message)) => return error(code, message),
    };
    if !body.iter().all(u8::is_ascii_whitespace) {
        if let Err((status, msg)) = crate::security::validate_json_safety(
            &body,
            crate::security::MAX_JSON_NESTING_DEPTH,
        ) {
            return error(status, msg);
        }
        let parsed: std::result::Result<serde_json::Map<String, Value>, _> =
            serde_json::from_slice(&body);
        if let Err(err) = parsed {
            return error(StatusCode::BAD_REQUEST, format!("invalid JSON body: {err}"));
        }
    }
    let _admin = state.admin_lock.lock().await;
    if !state.runtime.healthy() {
        return error(
            StatusCode::SERVICE_UNAVAILABLE,
            "prepared model runtime is unavailable",
        );
    }
    let runtime = state.runtime.clone();
    match tokio::task::spawn_blocking(move || runtime.reset_cache()).await {
        Ok(Ok(report)) => Json(json!({
            "reset": true,
            "evicted_checkpoints": report.evicted_checkpoints,
            "evicted_pages": report.evicted_pages,
            "evicted_snapshots": report.evicted_snapshots,
            "remaining_checkpoints": report.remaining_checkpoints,
        }))
        .into_response(),
        Ok(Err(err)) => error(status(&err), err),
        Err(_) => error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "cache reset task panicked before completion",
        ),
    }
}
async fn worker_telemetry(State(state): State<Arc<HttpState>>) -> Response {
    worker_telemetry_response(
        state.runtime.persistent_worker_snapshot(),
        state.started.elapsed(),
        SystemTime::now(),
    )
}
fn worker_telemetry_response(
    snapshot: Option<PersistentWorkerSnapshot>,
    uptime: Duration,
    now: SystemTime,
) -> Response {
    match snapshot {
        Some(snapshot) => {
            Json(WorkerTelemetryResponse::from_snapshot(snapshot, uptime, now)).into_response()
        }
        None => (
            StatusCode::NOT_FOUND,
            Json(json!({
                "error": {
                    "message": "no persistent worker is configured for this model",
                    "type": "not_found_error"
                }
            })),
        )
            .into_response(),
    }
}
async fn metrics(State(state): State<Arc<HttpState>>, uri: Uri, headers: HeaderMap) -> Response {
    let first_response = state.first_response.snapshot();
    let accept = headers.get(header::ACCEPT).and_then(|value| value.to_str().ok());
    let format = match metrics::Format::negotiate(uri.query(), accept) {
        Ok(format) => format,
        Err(message) => return error(StatusCode::BAD_REQUEST, message),
    };
    let input_metrics = metrics::input_metrics(
        state.runtime.input_store().map(|store| store.stats()).unwrap_or_default(),
        state.images.as_ref().map(|processor| processor.preparation_counts()).unwrap_or_default(),
    );
    if format == metrics::Format::Json {
        let learned_drafter = state.runtime.config().has_learned_drafts();
        let snapshot = state.runtime.metrics().snapshot(learned_drafter);
        let mut value = snapshot.json(learned_drafter);
        if let Some(object) = value.as_object_mut() {
            object.insert("first_response".into(), serde_json::to_value(first_response).unwrap());
            for (name, _, _, count) in input_metrics {
                object.insert(name.into(), count.into());
            }
            if let Some(worker) = state.runtime.persistent_worker_snapshot() {
                object.insert("persistent_worker".into(), serde_json::to_value(worker).unwrap());
            }
            let sleep = state.runtime.sleep_status();
            object.insert(
                "sleep".into(),
                json!({
                    "is_sleeping": sleep.is_sleeping,
                    "level": sleep.level,
                }),
            );
        }
        return ([(header::VARY, "accept")], Json(value)).into_response();
    }
    let mut text = state.runtime.metrics().render();
    process::append(&mut text).await;
    for (name, help, value) in [
        ("first_response_samples", "Retained eligible server-side first-response samples in the rolling window.", first_response.samples),
        ("first_response_window_seconds", "Retention window for first-response observations.", first_response.window_seconds),
        ("first_response_capacity", "Maximum retained first-response observations.", first_response.capacity as u64),
        ("first_response_truncated", "Eligible observations were evicted before their window expired.", u64::from(first_response.truncated)),
    ] { metrics::metric(&mut text, name, "gauge", help, value); }
    if let Some(median) = first_response.median_seconds {
        use std::fmt::Write;
        let _ = writeln!(text, "# HELP flare_first_response_median_seconds Server-side HTTP admission to first offered answer or reasoning text.\n# TYPE flare_first_response_median_seconds gauge\nflare_first_response_median_seconds {median}");
    }
    for (name, kind, help, value) in input_metrics {
        metrics::metric(&mut text, name, kind, help, value);
    }
    for (name, help, value) in [
        (
            "http_inflight_requests",
            "Reserved HTTP admission slots; a batch holds one slot per generation.",
            state.ingress_capacity - state.ingress_slots.available_permits(),
        ),
        (
            "http_request_capacity",
            "Maximum simultaneous reserved HTTP generation slots.",
            state.ingress_capacity,
        ),
        (
            "frontend_active_workers",
            "CPU workers preparing tokenizer, image and grammar inputs.",
            state.frontend_capacity - state.frontend_slots.available_permits(),
        ),
        (
            "frontend_worker_capacity",
            "Maximum simultaneous CPU preparation workers.",
            state.frontend_capacity,
        ),
        (
            "uptime_seconds",
            "Seconds since the HTTP listener started.",
            state.started.elapsed().as_secs() as usize,
        ),
        (
            "generated_tokens_last_minute",
            "Committed generated tokens during the most recent minute, sampled every five seconds.",
            state.generated_last_minute() as usize,
        ),
        (
            "sleeping",
            "Whether GPU VMM physical backing is currently released for sleep (1=sleeping, 0=awake).",
            usize::from(state.runtime.sleep_status().is_sleeping),
        ),
    ] {
        metrics::metric(&mut text, name, "gauge", help, value as u64);
    }
    (
        [
            (header::CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8"),
            (header::VARY, "accept"),
        ],
        text,
    )
        .into_response()
}
fn readiness_failure(
    message: &'static str,
    disconnected: std::sync::mpsc::RecvError,
    returned: Option<Error>,
) -> Error {
    let cause = match returned {
        Some(error) => Failure::caused_by(message, error),
        None => Failure::caused_by(message, disconnected),
    };
    ExecutionError::Worker(cause).into()
}

fn status(failure: &Error) -> StatusCode {
    match failure {
        Error::Admission(AdmissionError::Capacity(_) | AdmissionError::Unavailable(_)) => {
            StatusCode::SERVICE_UNAVAILABLE
        }
        Error::Admission(AdmissionError::Conflict(_)) => StatusCode::CONFLICT,
        Error::Admission(_) => StatusCode::BAD_REQUEST,
        _ => StatusCode::INTERNAL_SERVER_ERROR,
    }
}

fn error_code(failure: &Error) -> &'static str {
    match failure {
        Error::Admission(AdmissionError::Capacity(_)) => "capacity_exhausted",
        Error::Admission(AdmissionError::Unavailable(_)) => "server_unavailable",
        Error::Admission(AdmissionError::Conflict(_)) => "conflict",
        Error::Admission(AdmissionError::Context(_)) => "context_length_exceeded",
        Error::Admission(AdmissionError::Feature(_)) => "unsupported_feature",
        Error::Admission(AdmissionError::Grammar(_)) => "invalid_grammar",
        Error::Admission(AdmissionError::Image(_)) => "invalid_image",
        Error::Admission(AdmissionError::Invalid(_)) => "invalid_request",
        Error::Execution(ExecutionError::Capacity(_)) => "execution_capacity_exceeded",
        _ => "server_error",
    }
}

pub(super) fn constant_time_eq(left: &[u8], right: &[u8]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .fold(0u8, |difference, (a, b)| difference | (a ^ b))
            == 0
}

/// Dedicated authorization layer for admin routes (`/v1/sleep`, `/v1/wake_up`,
/// `/v1/cache/reset`) — Item 1. Regular serving keys are never accepted here.
async fn admin_authorize(
    State(state): State<Arc<HttpState>>,
    request: Request,
    next: Next,
) -> Response {
    if let Some(admin_key) = &state.admin_api_key {
        let mut auth_values = request
            .headers()
            .get_all(axum::http::header::AUTHORIZATION)
            .iter();
        let authorization = auth_values.next();
        let duplicate_authorization = auth_values.next().is_some();
        let bearer = authorization.and_then(|value| value.as_bytes().strip_prefix(b"Bearer "));
        if duplicate_authorization
            || !bearer.is_some_and(|v| constant_time_eq(v, admin_key.as_bytes()))
        {
            return error(StatusCode::UNAUTHORIZED, "missing or invalid admin API key");
        }
        return next.run(request).await;
    }
    if state.qos.is_none() && state.allow_unauthenticated_admin {
        if !matches!(
            *request.method(),
            axum::http::Method::GET | axum::http::Method::HEAD | axum::http::Method::OPTIONS
        ) && check_browser_origin_headers(
            request.headers(),
            request
                .uri()
                .authority()
                .map(axum::http::uri::Authority::as_str),
            &state.allowed_origins,
        )
        .is_err()
        {
            return error(
                StatusCode::FORBIDDEN,
                "cross-origin request rejected; configure --allow-origin or --admin-api-key-file",
            );
        }
        return next.run(request).await;
    }
    error(
        StatusCode::FORBIDDEN,
        "admin routes are disabled unless --admin-api-key-file is configured",
    )
}

/// Bounded concurrency guard for non-generation HTTP routes (`N3`), preventing
/// HTTP/2 stream multiplexing from building unbounded in-memory responses while
/// generation slots are saturated.
async fn admit_control(
    State(state): State<Arc<HttpState>>,
    request: Request,
    next: Next,
) -> Response {
    let Ok(_permit) = state.control_slots.clone().try_acquire_owned() else {
        return error(
            StatusCode::TOO_MANY_REQUESTS,
            "control route concurrency limit reached",
        );
    };
    next.run(request).await
}

async fn authorize(State(state): State<Arc<HttpState>>, request: Request, next: Next) -> Response {
    let protocol = protocol::Protocol::from_path(request.uri().path());
    if let Some(key) = &state.api_key {
        let mut auth_values = request
            .headers()
            .get_all(axum::http::header::AUTHORIZATION)
            .iter();
        let authorization = auth_values.next();
        let duplicate_authorization = auth_values.next().is_some();
        let bearer = authorization.and_then(|value| value.as_bytes().strip_prefix(b"Bearer "));
        let anthropic = (protocol == protocol::Protocol::Messages)
            .then(|| request.headers().get("x-api-key"))
            .flatten()
            .map(|v| v.as_bytes());
        let valid = !duplicate_authorization
            && (authorization.is_none() || bearer.is_some())
            && bearer
                .or(anthropic)
                .is_some_and(|v| constant_time_eq(v, key.as_bytes()))
            && bearer
                .into_iter()
                .chain(anthropic)
                .all(|v| constant_time_eq(v, key.as_bytes()));
        let admin_fallback = state.admin_api_key.is_some()
            && overlays::is_admin_authorized_request(&state, &request);
        if !valid && !admin_fallback {
            if request
                .headers()
                .get(header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok())
                .is_some_and(|ct| ct.starts_with("application/grpc"))
            {
                return tonic::Status::unauthenticated("missing or invalid API key")
                    .into_http::<axum::body::Body>();
            }
            return http::error(
                protocol,
                StatusCode::UNAUTHORIZED,
                "missing or invalid API key",
            );
        }
    } else if !matches!(
        *request.method(),
        axum::http::Method::GET | axum::http::Method::HEAD | axum::http::Method::OPTIONS
    ) && check_browser_origin_headers(
        request.headers(),
        request
            .uri()
            .authority()
            .map(axum::http::uri::Authority::as_str),
        &state.allowed_origins,
    )
    .is_err()
    {
        return http::error(
            protocol,
            StatusCode::FORBIDDEN,
            "cross-origin request rejected; configure --allow-origin or server.api_key",
        );
    }
    next.run(request).await
}

fn error(status: StatusCode, message: impl std::fmt::Display) -> Response {
    (
        status,
        Json(json!({"error":{"message":message.to_string(),"type":"invalid_request_error"}})),
    )
        .into_response()
}

enum AdmitOutcome {
    Admitted(Arc<OwnedSemaphorePermit>),
    SleepPaused((StatusCode, String)),
    Rejected((StatusCode, String)),
}

fn acquire_ingress_slot_for_lane(
    state: &HttpState,
    lane_is_vip: Option<bool>,
) -> std::result::Result<Arc<OwnedSemaphorePermit>, (StatusCode, String)> {
    if state.ingress_slots.is_closed() {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            "prepared model runtime is unavailable".into(),
        ));
    }
    let effective_limit = state.ingress_capacity;
    let in_use = effective_limit.saturating_sub(state.ingress_slots.available_permits());
    // Discount only VIPs actually seated in `Worker.active`, matching
    // `Worker::select_qos_candidate` so queued/preparing VIPs cannot let
    // ordinary traffic consume reserved VIP permits and strand idle GPU seats.
    let vip_headroom = match (&state.qos, lane_is_vip) {
        (Some(qos), Some(false)) => qos
            .vip_slots()
            .saturating_sub(state.runtime.active_vip_count())
            .min(effective_limit.saturating_sub(1)),
        _ => 0,
    };
    let lane_limit = effective_limit.saturating_sub(vip_headroom);
    if in_use >= lane_limit {
        if state.ingress_slots.is_closed() {
            return Err((
                StatusCode::SERVICE_UNAVAILABLE,
                "prepared model runtime is unavailable".into(),
            ));
        }
        state
            .runtime
            .metrics()
            .admission_rejected(metrics::AdmissionLimit::HttpSlots);
        let mut message = if vip_headroom > 0 && in_use < effective_limit {
            format!(
                "native HTTP admission is full for ordinary traffic: {} of {} slots in use ({vip_headroom} reserved for VIP)",
                in_use, effective_limit
            )
        } else {
            format!(
                "native HTTP admission is full: {} requests are active or queued",
                effective_limit
            )
        };
        if !state.capacity_hint.is_empty() {
            message = format!("{message}; {}", state.capacity_hint);
        }
        return Err((StatusCode::TOO_MANY_REQUESTS, message));
    }
    state
        .ingress_slots
        .clone()
        .try_acquire_owned()
        .map(Arc::new)
        .map_err(|err| match err {
            tokio::sync::TryAcquireError::Closed => (
                StatusCode::SERVICE_UNAVAILABLE,
                "prepared model runtime is unavailable".into(),
            ),
            tokio::sync::TryAcquireError::NoPermits => {
                state
                    .runtime
                    .metrics()
                    .admission_rejected(metrics::AdmissionLimit::HttpSlots);
                let mut message = format!(
                    "native HTTP admission is full: {} requests are active or queued",
                    effective_limit
                );
                if !state.capacity_hint.is_empty() {
                    message = format!("{message}; {}", state.capacity_hint);
                }
                (StatusCode::TOO_MANY_REQUESTS, message)
            }
        })
}

fn try_admit_generation_for_lane(state: &HttpState, lane_is_vip: Option<bool>) -> AdmitOutcome {
    let accepting = state.accepting.lock().unwrap_or_else(|e| e.into_inner());
    if !state.runtime.healthy() || state.ingress_slots.is_closed() {
        return AdmitOutcome::Rejected((
            StatusCode::SERVICE_UNAVAILABLE,
            "prepared model runtime is unavailable".into(),
        ));
    }
    if !*accepting {
        let sleep_paused = state.sleep_paused_admission.load(Ordering::Acquire);
        let message = if state.runtime.sleep_status().is_sleeping {
            "server is sleeping"
        } else {
            "HTTP admission is paused"
        };
        let err = (StatusCode::SERVICE_UNAVAILABLE, message.into());
        return if sleep_paused {
            AdmitOutcome::SleepPaused(err)
        } else {
            AdmitOutcome::Rejected(err)
        };
    }
    match acquire_ingress_slot_for_lane(state, lane_is_vip) {
        Ok(permit) => AdmitOutcome::Admitted(permit),
        Err(err) => AdmitOutcome::Rejected(err),
    }
}

pub(crate) fn check_signed_ingress_available(
    state: &HttpState,
) -> std::result::Result<(), (StatusCode, String)> {
    let accepting = state.accepting.lock().unwrap_or_else(|e| e.into_inner());
    if !state.runtime.healthy() || state.ingress_slots.is_closed() {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            "prepared model runtime is unavailable".into(),
        ));
    }
    if *accepting {
        return Ok(());
    }
    let sleep_paused = state.sleep_paused_admission.load(Ordering::Acquire);
    if sleep_paused && state.wake_on_request && state.runtime.healthy() {
        return Ok(());
    }
    let message = if state.runtime.sleep_status().is_sleeping {
        "server is sleeping"
    } else {
        "HTTP admission is paused"
    };
    Err((StatusCode::SERVICE_UNAVAILABLE, message.into()))
}

#[cfg(test)]
fn admit_generation(
    state: &HttpState,
) -> std::result::Result<Arc<OwnedSemaphorePermit>, (StatusCode, String)> {
    admit_generation_for_lane(state, None)
}

fn admit_generation_for_lane(
    state: &HttpState,
    lane_is_vip: Option<bool>,
) -> std::result::Result<Arc<OwnedSemaphorePermit>, (StatusCode, String)> {
    match try_admit_generation_for_lane(state, lane_is_vip) {
        AdmitOutcome::Admitted(permit) => Ok(permit),
        AdmitOutcome::SleepPaused(err) | AdmitOutcome::Rejected(err) => Err(err),
    }
}

/// Bounded concurrency guard for public telemetry routes (`/metrics`, `/v1/worker`)
/// so HTTP/2 floods cannot saturate host CPU while keeping `/health` unthrottled (N3 / P2-1).
async fn admit_telemetry(
    State(state): State<Arc<HttpState>>,
    request: Request,
    next: Next,
) -> Response {
    let Ok(_permit) = state.telemetry_slots.clone().try_acquire_owned() else {
        return error(
            StatusCode::TOO_MANY_REQUESTS,
            "telemetry route concurrency limit reached",
        );
    };
    next.run(request).await
}

/// Drop guard that records request completion time for idle auto-sleep tracking.
pub(crate) struct ActivityTouchGuard(pub(crate) Arc<HttpState>);

impl Drop for ActivityTouchGuard {
    fn drop(&mut self) {
        self.0.touch_activity();
    }
}

pub(crate) async fn admit_generation_with_wake(
    state: &Arc<HttpState>,
) -> std::result::Result<Arc<OwnedSemaphorePermit>, (StatusCode, String)> {
    admit_generation_for_lane_with_wake(state, None).await
}

pub(crate) async fn admit_verified_signed_generation(
    state: &Arc<HttpState>,
    lane_is_vip: bool,
) -> std::result::Result<Arc<OwnedSemaphorePermit>, (StatusCode, String)> {
    admit_generation_for_lane_with_wake(state, Some(lane_is_vip)).await
}

async fn admit_generation_for_lane_with_wake(
    state: &Arc<HttpState>,
    lane_is_vip: Option<bool>,
) -> std::result::Result<Arc<OwnedSemaphorePermit>, (StatusCode, String)> {
    let permit = match try_admit_generation_for_lane(state, lane_is_vip) {
        AdmitOutcome::Admitted(permit) => permit,
        AdmitOutcome::SleepPaused(_) if state.wake_on_request && state.runtime.healthy() => {
            wake_for_request(state).await?;
            admit_generation_for_lane(state, lane_is_vip)?
        }
        AdmitOutcome::SleepPaused(err) | AdmitOutcome::Rejected(err) => return Err(err),
    };
    state.touch_activity();
    Ok(permit)
}

#[cfg(test)]
enum IngressRejection { Paused, Full }

#[cfg(test)]
fn acquire_ingress_checked(
    accepting: &Mutex<bool>,
    sleep_paused_admission: &AtomicBool,
    slots: &Arc<Semaphore>,
) -> std::result::Result<OwnedSemaphorePermit, (IngressRejection, bool)> {
    let accepting = accepting.lock().unwrap_or_else(|e| e.into_inner());
    if !*accepting {
        return Err((
            IngressRejection::Paused,
            sleep_paused_admission.load(Ordering::Acquire),
        ));
    }
    slots
        .clone()
        .try_acquire_owned()
        .map_err(|_| (IngressRejection::Full, false))
}

#[cfg(test)]
fn acquire_ingress(
    accepting: &Mutex<bool>,
    slots: &Arc<Semaphore>,
) -> std::result::Result<OwnedSemaphorePermit, IngressRejection> {
    acquire_ingress_checked(accepting, &AtomicBool::new(false), slots).map_err(|(err, _)| err)
}

#[cfg(test)]
pub(crate) fn test_pure_diffusion_http_state(
    runtime: Arc<DiffusionRuntime>,
    capabilities: Arc<crate::model::CoreCapabilities>,
    response_model: String,
    sleep_on_idle: Option<Duration>,
    sleep_on_idle_level: IdleSleepLevel,
    wake_on_request: bool,
    shutdown_tx: watch::Sender<bool>,
) -> HttpState {
    let aliases = models::ModelAliases::empty_for_test(runtime.config(), capabilities.clone(), &[]);
    HttpState {
        first_response: Arc::new(latency::FirstResponseSamples::default()),
        log_to_stderr: false,
        runtime: ServingRuntime::Diffusion(runtime),
        capabilities,
        frontend: Arc::new(images::tests::raw_text_frontend()),
        images: None,
        frontend_slots: Arc::new(Semaphore::new(2)),
        ingress_slots: Arc::new(Semaphore::new(8)),
        websockets: Arc::default(),
        control_slots: Arc::new(Semaphore::new(16)),
        telemetry_slots: Arc::new(Semaphore::new(16)),
        max_body_bytes: 1024 * 1024,
        frontend_capacity: 2,
        ingress_capacity: 8,
        run: run_id(),
        ids: AtomicU64::new(1),
        api_key: None,
        allowed_origins: Vec::new(),
        admin_api_key: None,
        allow_unauthenticated_admin: true,
        owner_header: None,
        enable_grpc_continuations: false,
        videos: None,
        voice_store: None,
        responses: Arc::new(responses::ResponseStore::default()),
        continuations: Arc::new(continuations::ContinuationStore::default()),
        served_names: Vec::new(),
        thinking_token_budget: None,
        thinking_loop_guard: ThinkingLoopGuardMode::Off,
        alias_thinking_loop_guards: std::collections::BTreeMap::new(),
        context_hint: String::new(),
        capacity_hint: String::new(),
        response_model,
        started: Instant::now(),
        generated: Mutex::new(VecDeque::new()),
        accepting: Mutex::new(true),
        sleep_paused_admission: AtomicBool::new(false),
        sleep_on_idle,
        sleep_on_idle_level,
        wake_on_request,
        last_activity_ms: AtomicU64::new(0),
        shutdown_tx,
        admin_lock: Arc::new(tokio::sync::Mutex::new(())),
        in_flight_wake: Mutex::new(None),
        chat_prefixes: Mutex::new(http::ChatPrefixCache::default()),
        traces: Arc::new(traces::TraceStore::default()),
        streams: Arc::new(crate::stream::StreamManager::default()),
        aliases,
        overlays: overlays::OverlayManager::empty(),
        observatory: observatory::ObservatoryState::empty(),
        qos: None,
    }
}

#[cfg(test)]
mod admission_tests {
    use super::*;

    #[test]
    fn pausing_preserves_admitted_permits_and_resuming_reopens_capacity() {
        let accepting = Mutex::new(true);
        let slots = Arc::new(Semaphore::new(2));
        let admitted = acquire_ingress(&accepting, &slots).unwrap_or_else(|_| panic!("initial admission failed"));
        *accepting.lock().unwrap() = false;
        assert!(matches!(acquire_ingress(&accepting, &slots), Err(IngressRejection::Paused)));
        assert_eq!(slots.available_permits(), 1);
        drop(admitted);
        assert_eq!(slots.available_permits(), 2);
        *accepting.lock().unwrap() = true;
        assert!(acquire_ingress(&accepting, &slots).is_ok());
    }

    #[test]
    fn pause_barrier_prevents_concurrent_admissions_until_resume() {
        let accepting = Arc::new(Mutex::new(true));
        let slots = Arc::new(Semaphore::new(128));
        let begin = Arc::new(std::sync::Barrier::new(2));
        let worker_accepting = accepting.clone();
        let worker_slots = slots.clone();
        let worker_begin = begin.clone();
        let worker = thread::spawn(move || {
            worker_begin.wait();
            for _ in 0..10_000 {
                assert!(matches!(acquire_ingress(&worker_accepting, &worker_slots), Err(IngressRejection::Paused)));
            }
        });
        *accepting.lock().unwrap() = false;
        begin.wait();
        worker.join().unwrap();
        assert_eq!(slots.available_permits(), 128);
        *accepting.lock().unwrap() = true;
        assert!(acquire_ingress(&accepting, &slots).is_ok());
    }
}

#[cfg(test)]
fn chunk(
    id: &str,
    created: u64,
    model: &str,
    delta: Value,
    finish: Value,
    include_usage: bool,
) -> Value {
    chunk_for_index(id, created, model, 0, delta, finish, include_usage)
}

fn chunk_for_index(
    id: &str,
    created: u64,
    model: &str,
    index: usize,
    delta: Value,
    finish: Value,
    include_usage: bool,
) -> Value {
    let mut value = json!({"id":id,"object":"chat.completion.chunk","created":created,"model":model,"choices":[{"index":index,"delta":delta,"finish_reason":finish}]});
    if include_usage {
        value["usage"] = Value::Null;
    }
    value
}

fn observed_chunk(
    id: &str,
    created: u64,
    model: &str,
    index: usize,
    token: u32,
    timestamp_ns: Option<u64>,
    include_usage: bool,
) -> Value {
    let mut value = chunk_for_index(id, created, model, index, json!({}), Value::Null, include_usage);
    value["choices"][0]["token_ids"] = json!([token]);
    if let Some(timestamp) = timestamp_ns {
        value["choices"][0]["token_timestamps_ns"] = json!([timestamp]);
    }
    value
}

#[cfg(test)]
mod observation_tests {
    use super::*;

    #[test]
    fn readiness_failure_keeps_worker_cause_with_unchanged_fallback_message() {
        use std::error::Error as _;
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let joined = std::thread::spawn(move || -> Result<()> {
            drop(tx);
            Err(ExecutionError::Worker(Failure::caused_by(
                "cannot create HTTP runtime: denied",
                std::io::Error::from_raw_os_error(13),
            ))
            .into())
        });
        let disconnected = rx.recv().unwrap_err();
        let returned = joined.join().unwrap().err();
        let error = readiness_failure(
            "HTTP thread exited before readiness",
            disconnected,
            returned,
        );
        assert!(matches!(error, Error::Execution(ExecutionError::Worker(_))));
        assert_eq!(error.to_string(), "HTTP thread exited before readiness");
        let worker = error.source().unwrap().downcast_ref::<Error>().unwrap();
        assert_eq!(
            worker
                .source()
                .unwrap()
                .downcast_ref::<std::io::Error>()
                .unwrap()
                .raw_os_error(),
            Some(13)
        );
    }

    #[tokio::test]
    async fn typed_status_and_wire_messages_preserve_admission_and_execution_boundaries() {
        let cases = [
            (
                Error::admission(AdmissionError::Invalid, "invalid sampling parameters"),
                StatusCode::BAD_REQUEST,
            ),
            (
                Error::admission(
                    AdmissionError::Feature,
                    "parallel_tool_calls=false is not implemented",
                ),
                StatusCode::BAD_REQUEST,
            ),
            (
                Error::admission(AdmissionError::Grammar, "invalid grammar"),
                StatusCode::BAD_REQUEST,
            ),
            (
                Error::admission(AdmissionError::Image, "invalid image base64"),
                StatusCode::BAD_REQUEST,
            ),
            (
                Error::admission(AdmissionError::Capacity, "native request queue is full"),
                StatusCode::SERVICE_UNAVAILABLE,
            ),
            (
                Error::admission(AdmissionError::Context, "prompt exceeds the context"),
                StatusCode::BAD_REQUEST,
            ),
            (
                Error::admission(
                    AdmissionError::Unavailable,
                    "prepared model runtime is unavailable",
                ),
                StatusCode::SERVICE_UNAVAILABLE,
            ),
            (
                Error::execution(ExecutionError::Poisoned, "executor failed"),
                StatusCode::INTERNAL_SERVER_ERROR,
            ),
        ];
        for (failure, status) in cases {
            let message = failure.to_string();
            let response = error(super::status(&failure), failure);
            assert_eq!(response.status(), status);
            let bytes = axum::body::to_bytes(response.into_body(), 4096)
                .await
                .unwrap();
            let body: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(body["error"]["message"], message);
        }
    }

    #[test]
    fn raw_metadata_chunks_never_duplicate_text_or_hide_eos() {
        let ordinary = chunk(
            "x",
            1,
            "model",
            json!({"content":"answer"}),
            Value::Null,
            false,
        );
        assert!(ordinary.get("usage").is_none());
        assert!(ordinary["choices"][0].get("token_ids").is_none());
        let observed = observed_chunk("x", 1, "model", 2, 248046, Some(42), true);
        assert_eq!(observed["choices"][0]["index"], 2);
        assert_eq!(observed["choices"][0]["delta"], json!({}));
        assert_eq!(observed["choices"][0]["token_ids"], json!([248046]));
        assert_eq!(observed["choices"][0]["token_timestamps_ns"], json!([42]));
        assert!(observed["choices"][0]["finish_reason"].is_null());
        assert!(observed["usage"].is_null());
        let ids_only = observed_chunk("x", 1, "model", 0, 7, None, false);
        assert_eq!(ids_only["choices"][0]["index"], 0);
        assert!(ids_only["choices"][0].get("token_timestamps_ns").is_none());
    }

    #[tokio::test]
    async fn worker_telemetry_endpoint_serializes_snapshot_and_returns_not_found_when_absent() {
        let missing = worker_telemetry_response(None, Duration::from_secs(5), UNIX_EPOCH);
        assert_eq!(missing.status(), StatusCode::NOT_FOUND);
        let missing_bytes = axum::body::to_bytes(missing.into_body(), 4096)
            .await
            .unwrap();
        let missing_json: Value = serde_json::from_slice(&missing_bytes).unwrap();
        assert_eq!(missing_json["error"]["type"], "not_found_error");

        let snapshot = PersistentWorkerSnapshot {
            name: "sm103_expert_mover".into(),
            worker_sm_count: 8,
            state: WorkerState::Running,
            counters: vec![42, 8_000_000_000, 2, 10, (9u64 << 32) | 123, 980, 20, 55],
        };
        let now = UNIX_EPOCH + Duration::from_millis(1_700_000_000_123);
        let present = worker_telemetry_response(
            Some(snapshot.clone()),
            Duration::from_millis(12_500),
            now,
        );
        assert_eq!(present.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(present.into_body(), 4096)
            .await
            .unwrap();
        let parsed: WorkerTelemetryResponse = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(parsed.snapshot(), snapshot);
        assert_eq!(parsed.state, WorkerState::Running);
        assert_eq!(parsed.timestamp_ms, 1_700_000_000_123);
        assert!((parsed.uptime_secs - 12.5).abs() < 1e-6);

        let raw: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(raw["name"], "sm103_expert_mover");
        assert_eq!(raw["worker_sm_count"], 8);
        assert_eq!(raw["state"], "running");
        assert_eq!(raw["counters"].as_array().unwrap().len(), 8);
    }

    #[test]
    fn parse_sleep_params_rejects_conflicting_level_and_timeout_seconds() {
        let err = parse_sleep_params(Some("level=1"), br#"{"level":2}"#).unwrap_err();
        assert!(err.contains("conflicting sleep level"), "{err}");

        let err = parse_sleep_params(Some("timeout_seconds=10"), br#"{"timeout_seconds":20}"#)
            .unwrap_err();
        assert!(err.contains("conflicting timeout_seconds"), "{err}");

        let (level, timeout) = parse_sleep_params(
            Some("level=2&timeout_seconds=45"),
            br#"{"level":2,"timeout_seconds":45}"#,
        )
        .unwrap();
        assert_eq!(level, SleepLevel::Level2);
        assert_eq!(timeout, Duration::from_secs(45));
    }

    #[test]
    fn server_start_fails_closed_without_nvdec_context_and_close_retains_undrained_decoder() {
        use crate::{
            frontend::images::{
                ImageLimits, ImageProcessor, ImageSettings, QwenImageSettings, RgbImage,
                video::{
                    VideoConfig, VideoDecoder, VideoFramingKind, VideoInputSettings, VideoSeekPlan,
                    VideoTrackProbe,
                },
            },
            model::{
                CoreCapabilities, Modality, VisionCapabilities,
                contract::{ImageLayoutKind, ImagePreparationKind, ImageTokenLayout},
            },
        };

        struct DrainTestDecoder {
            undrained: Arc<AtomicBool>,
            dropped: Arc<AtomicBool>,
        }
        impl Drop for DrainTestDecoder {
            fn drop(&mut self) {
                self.dropped.store(true, Ordering::Release);
            }
        }
        impl VideoDecoder for DrainTestDecoder {
            fn probe_mp4(
                &self,
                _: &[u8],
                _: &VideoConfig,
                _: ImageLimits,
                _: crate::frontend::images::video::ChunkTimestampMode,
            ) -> Result<VideoTrackProbe> {
                unreachable!()
            }
            fn decode_mp4_window(
                &self,
                _: &[u8],
                _: &VideoConfig,
                _: ImageLimits,
                _: &VideoSeekPlan,
                _: usize,
                _: usize,
                _: usize,
                _: usize,
                _: usize,
                _: usize,
                _: usize,
            ) -> Result<Vec<Arc<RgbImage>>> {
                unreachable!()
            }
            fn is_undrained(&self) -> bool {
                self.undrained.load(Ordering::Acquire)
            }
        }

        let make_caps_and_processor = || {
            let mut model =
                crate::frontend::test_support::model_config(crate::model::testing::metadata());
            model.contract.frontend.image_layout = Some(ImageLayoutKind::Qwen);
            model.contract.frontend.image_preparation = Some(ImagePreparationKind::Qwen);
            model.contract.frontend.position_dimensions = 3;
            model.contract.frontend.image_tokens = Some(ImageTokenLayout {
                feature_token: 248_056,
                video_feature_token: Some(248_057),
                span: None,
            });
            model.contract.vision = VisionCapabilities {
                feature_slots: 1,
                features_per_request: 256,
                max_images: 4,
                patches_per_feature: 4,
                patch_capacities: vec![256, 1024],
                patch_features: 0,
            };
            let manifest = crate::model::testing::manifest(&model);
            let caps = CoreCapabilities::from_contract(&model.contract, &manifest).unwrap();
            let qwen = QwenImageSettings {
                min_pixels: 4096,
                max_pixels: 65_536,
                position_side: 48,
                image_token_id: 248_056,
                video_token_id: 248_057,
            };
            let video = VideoInputSettings {
                fps: 2.0,
                min_frames: 4,
                max_frames: 768,
                min_pixels: 4096,
                max_pixels: 65_536,
                temporal_patch_size: 2,
                chunk_frames: 2,
                framing: VideoFramingKind::TimestampedBracketed,
            };
            let limits =
                ImageLimits::for_vision(&model.contract.vision, model.limits.max_sequence_tokens)
                    .unwrap();
            let proc = ImageProcessor::load(ImageSettings::Qwen(qwen), limits)
                .unwrap()
                .with_video_settings(Some(video))
                .unwrap();
            (caps, proc)
        };

        // 1. Fail-closed degradation when `cuda_context == 0`: strips Modality::Video, keeps Image.
        let (mut caps, proc) = make_caps_and_processor();
        assert!(caps.accepts(Modality::Video));
        let proc = probe_video_input_capabilities(&mut caps, Some(proc), 0, false, |_| {
            panic!("probe must not run when cuda_context == 0");
        })
        .unwrap();
        assert!(caps.accepts(Modality::Image));
        assert!(!caps.accepts(Modality::Video));
        assert!(!proc.has_video_decoder());

        // 2. Fail-closed degradation when NVDEC probe returns an error.
        let (mut caps, proc) = make_caps_and_processor();
        let proc = probe_video_input_capabilities(&mut caps, Some(proc), 0x1000, false, |_| {
            Err("libnvcuvid unavailable".into())
        })
        .unwrap();
        assert!(caps.accepts(Modality::Image));
        assert!(!caps.accepts(Modality::Video));
        assert!(!proc.has_video_decoder());

        // 3. Successful NVDEC probe attaches decoder and preserves Modality::Video.
        let (mut caps, proc) = make_caps_and_processor();
        let undrained_ok = Arc::new(AtomicBool::new(false));
        let dropped_ok = Arc::new(AtomicBool::new(false));
        let proc = probe_video_input_capabilities(&mut caps, Some(proc), 0x1000, false, |_| {
            Ok(Arc::new(DrainTestDecoder {
                undrained: undrained_ok.clone(),
                dropped: dropped_ok.clone(),
            }))
        })
        .unwrap();
        assert!(caps.accepts(Modality::Video));
        assert!(proc.has_video_decoder());

        // 4. Drained shutdown leaves `Shutdown { drained: true, error: None }` and drops decoder.
        let proc_arc = Arc::new(proc);
        let mut shutdown = Shutdown {
            drained: true,
            error: None,
        };
        finalize_video_decoder_shutdown(&mut shutdown, Some(&proc_arc));
        assert!(shutdown.drained);
        assert!(shutdown.error.is_none());
        drop(proc_arc);
        assert!(
            dropped_ok.load(Ordering::Acquire),
            "drained video decoder must drop normally on shutdown"
        );

        // 5. Undrained shutdown forces `Shutdown { drained: false, error: Some(_) }` and retains
        // the decoder until process exit rather than unloading libnvcuvid while stream may be live.
        let (mut caps, proc) = make_caps_and_processor();
        let undrained_flag = Arc::new(AtomicBool::new(true));
        let dropped_flag = Arc::new(AtomicBool::new(false));
        let proc = probe_video_input_capabilities(&mut caps, Some(proc), 0x1000, false, |_| {
            Ok(Arc::new(DrainTestDecoder {
                undrained: undrained_flag.clone(),
                dropped: dropped_flag.clone(),
            }))
        })
        .unwrap();
        let proc_arc = Arc::new(proc);
        let mut shutdown = Shutdown {
            drained: true,
            error: None,
        };
        finalize_video_decoder_shutdown(&mut shutdown, Some(&proc_arc));
        assert!(!shutdown.drained);
        assert!(
            shutdown
                .error
                .as_ref()
                .is_some_and(|e| e.to_string().contains("undrained")),
            "expected undrained shutdown error, got {:?}",
            shutdown.error
        );
        drop(proc_arc);
        assert!(
            !dropped_flag.load(Ordering::Acquire),
            "undrained video decoder must be retained until process exit"
        );
    }

    #[tokio::test]
    async fn read_bounded_body_times_out_and_enforces_size_limit() {
        use axum::body::Body;
        use futures_util::stream;

        let stalled = Body::from_stream(stream::pending::<std::result::Result<axum::body::Bytes, std::io::Error>>());
        let (code, message) =
            read_bounded_body(stalled, CONTROL_MAX_BODY_BYTES, Duration::from_millis(40))
                .await
                .unwrap_err();
        assert_eq!(code, StatusCode::REQUEST_TIMEOUT);
        assert!(message.contains("timed out"), "{message}");

        let oversized = Body::from(vec![b'a'; CONTROL_MAX_BODY_BYTES + 1]);
        let (code, message) =
            read_bounded_body(oversized, CONTROL_MAX_BODY_BYTES, Duration::from_secs(5))
                .await
                .unwrap_err();
        assert_eq!(code, StatusCode::PAYLOAD_TOO_LARGE);
        assert!(message.contains("exceeds limit"), "{message}");
    }

    #[test]
    fn browser_origin_normalization_and_validation_enforces_exact_origins() {
        assert_eq!(
            normalize_browser_origin("HTTP://LOCALHOST:80").unwrap(),
            "http://localhost"
        );
        assert_eq!(
            normalize_browser_origin("HTTPS://Example.COM:443").unwrap(),
            "https://example.com"
        );
        assert_eq!(
            normalize_browser_origin("http://[::1]:8000").unwrap(),
            "http://[::1]:8000"
        );
        assert_eq!(
            normalize_browser_origin("http://[0:0:0:0:0:0:0:1]:8000").unwrap(),
            "http://[::1]:8000"
        );
        assert_eq!(
            normalize_browser_origin("http://[::1]").unwrap(),
            "http://[::1]"
        );
        assert_eq!(
            normalize_browser_origin("https://[2001:db8::1]:443").unwrap(),
            "https://[2001:db8::1]"
        );
        assert_eq!(
            normalize_browser_origin("http://flare_server:8000").unwrap(),
            "http://flare_server:8000"
        );
        assert_eq!(
            normalize_browser_origin("HTTPS://Open_WebUI:443").unwrap(),
            "https://open_webui"
        );
        assert_eq!(
            normalize_allowed_origins(&[
                "HTTP://localhost:3000".into(),
                "http://localhost:3000".into(),
                "https://ui.example:443".into(),
            ])
            .unwrap(),
            vec!["http://localhost:3000", "https://ui.example"]
        );

        for invalid in [
            "",
            "null",
            "NULL",
            "*",
            "http://*",
            "http://*.example.com",
            "ftp://example.com",
            "ws://127.0.0.1:8000",
            "http://user:pass@127.0.0.1:8000",
            "http://evil.com\\@127.0.0.1:8000",
            "http://127.0.0.1:8000/path",
            "http://127.0.0.1:8000/",
            "http://127.0.0.1:8000?a=1",
            "http://127.0.0.1:8000#frag",
            "http://127.0.0.1:0",
            "http://127.0.0.1:00080",
            "http://127.0.0.1:+8000",
            "http://127.0.0.1:-8000",
            "http://127.0.0.1:99999",
            "http://127.0.0.1:",
            "http://::1:8000",
            "http://127.0.0.1:8000 ",
            " http://127.0.0.1:8000",
            "http://127.0.0.1:8000\r\n",
            "http://.example.com",
            "http://example..com",
            "http://example.com.",
        ] {
            assert!(
                normalize_browser_origin(invalid).is_err(),
                "expected invalid origin to be rejected: {invalid:?}"
            );
        }
    }

    #[test]
    fn browser_origin_allowlist_and_same_origin_matching() {
        use axum::http::HeaderValue;
        let allowlist = vec!["http://localhost:3000".to_owned()];
        let check = |origin: &str, host: Option<&str>, authority: Option<&str>, allowed: &[String]| {
            let mut headers = HeaderMap::new();
            headers.insert(header::ORIGIN, HeaderValue::from_str(origin).unwrap());
            if let Some(host) = host {
                headers.insert(header::HOST, HeaderValue::from_str(host).unwrap());
            }
            check_browser_origin_headers(&headers, authority, allowed).is_ok()
        };

        // Same-origin matches across case differences, IPv4, IPv6, and default ports.
        assert!(check("http://127.0.0.1:8000", Some("127.0.0.1:8000"), None, &[]));
        assert!(check("HTTP://LOCALHOST:8000", Some("localhost:8000"), None, &[]));
        assert!(check("http://127.0.0.1", Some("127.0.0.1:80"), None, &[]));
        assert!(check("http://127.0.0.1:80", Some("127.0.0.1"), None, &[]));
        assert!(check("https://example.com", Some("example.com:443"), None, &[]));
        assert!(check("http://[::1]:8000", Some("[::1]:8000"), None, &[]));
        assert!(check("http://flare_server:8000", Some("flare_server:8000"), None, &[]));
        assert!(check(
            "http://open_webui:3000",
            Some("flare_server:8000"),
            None,
            &["http://open_webui:3000".to_owned()],
        ));

        // HTTP/2 requests with :authority and no Host header match same-origin via authority fallback.
        assert!(check("http://127.0.0.1:8000", None, Some("127.0.0.1:8000"), &[]));
        assert!(check("https://example.com", None, Some("example.com:443"), &[]));
        assert!(!check("http://evil.example", None, Some("127.0.0.1:8000"), &[]));

        // Explicit allowlist matches cross-origin entries.
        assert!(check("http://localhost:3000", Some("127.0.0.1:8000"), None, &allowlist));

        // Cross-origin, mismatched hostnames/ports, missing Host+authority, "null", and malformed origins fail.
        assert!(!check("http://evil.example", Some("127.0.0.1:8000"), None, &allowlist));
        assert!(!check("http://localhost:8000", Some("127.0.0.1:8000"), None, &[]));
        assert!(!check("http://127.0.0.1:3000", Some("127.0.0.1:8000"), None, &[]));
        assert!(!check("https://127.0.0.1", Some("127.0.0.1:80"), None, &[]));
        assert!(!check("http://127.0.0.1", Some("127.0.0.1:443"), None, &[]));
        assert!(!check("http://127.0.0.1:8000", None, None, &[]));
        assert!(!check("null", Some("127.0.0.1:8000"), None, &allowlist));
        assert!(!check("http://user@127.0.0.1:8000", Some("127.0.0.1:8000"), None, &[]));
        assert!(!check("http://127.0.0.1:8000/path", Some("127.0.0.1:8000"), None, &[]));
    }

    #[test]
    fn browser_origin_header_checks_handle_duplicates_non_utf8_and_fetch_metadata() {
        use axum::http::HeaderValue;
        let allowlist = vec!["http://localhost:3000".to_owned()];

        let empty = HeaderMap::new();
        assert!(check_browser_origin_headers(&empty, None, &[]).is_ok());

        let mut dup = HeaderMap::new();
        dup.append(
            header::ORIGIN,
            HeaderValue::from_static("http://127.0.0.1:8000"),
        );
        dup.append(
            header::ORIGIN,
            HeaderValue::from_static("http://127.0.0.1:8000"),
        );
        dup.insert(header::HOST, HeaderValue::from_static("127.0.0.1:8000"));
        assert!(check_browser_origin_headers(&dup, None, &[]).is_err());

        // Duplicate or non-UTF-8 Host headers fail closed without falling back to :authority.
        let mut dup_host = HeaderMap::new();
        dup_host.insert(
            header::ORIGIN,
            HeaderValue::from_static("http://127.0.0.1:8000"),
        );
        dup_host.append(header::HOST, HeaderValue::from_static("127.0.0.1:8000"));
        dup_host.append(header::HOST, HeaderValue::from_static("127.0.0.1:8000"));
        assert!(check_browser_origin_headers(&dup_host, Some("127.0.0.1:8000"), &[]).is_err());

        let mut non_utf8_host = HeaderMap::new();
        non_utf8_host.insert(
            header::ORIGIN,
            HeaderValue::from_static("http://127.0.0.1:8000"),
        );
        non_utf8_host.insert(header::HOST, HeaderValue::from_bytes(b"127.0.0.1:\xff").unwrap());
        assert!(check_browser_origin_headers(&non_utf8_host, Some("127.0.0.1:8000"), &[]).is_err());

        let mut non_utf8 = HeaderMap::new();
        non_utf8.insert(header::ORIGIN, HeaderValue::from_bytes(b"http://\xff").unwrap());
        non_utf8.insert(header::HOST, HeaderValue::from_static("127.0.0.1:8000"));
        assert!(check_browser_origin_headers(&non_utf8, None, &[]).is_err());

        let mut cross_site_no_origin = HeaderMap::new();
        cross_site_no_origin.insert("sec-fetch-site", HeaderValue::from_static("cross-site"));
        assert!(check_browser_origin_headers(&cross_site_no_origin, None, &allowlist).is_err());

        let mut cross_site_same_host = HeaderMap::new();
        cross_site_same_host.insert(
            header::ORIGIN,
            HeaderValue::from_static("http://127.0.0.1:8000"),
        );
        cross_site_same_host.insert(header::HOST, HeaderValue::from_static("127.0.0.1:8000"));
        cross_site_same_host.insert("sec-fetch-site", HeaderValue::from_static("Cross-Site"));
        assert!(check_browser_origin_headers(&cross_site_same_host, None, &allowlist).is_err());

        let mut cross_scheme_fetch = HeaderMap::new();
        cross_scheme_fetch.insert(
            header::ORIGIN,
            HeaderValue::from_static("https://127.0.0.1:8000"),
        );
        cross_scheme_fetch.insert(header::HOST, HeaderValue::from_static("127.0.0.1:8000"));
        cross_scheme_fetch.insert("sec-fetch-site", HeaderValue::from_static("cross-site"));
        assert!(check_browser_origin_headers(&cross_scheme_fetch, None, &allowlist).is_err());

        let mut same_site_no_origin = HeaderMap::new();
        same_site_no_origin.insert("sec-fetch-site", HeaderValue::from_static("same-site"));
        assert!(check_browser_origin_headers(&same_site_no_origin, None, &allowlist).is_err());

        let mut same_site_same_host = HeaderMap::new();
        same_site_same_host.insert(
            header::ORIGIN,
            HeaderValue::from_static("http://127.0.0.1:8000"),
        );
        same_site_same_host.insert(header::HOST, HeaderValue::from_static("127.0.0.1:8000"));
        same_site_same_host.insert("sec-fetch-site", HeaderValue::from_static("same-site"));
        assert!(check_browser_origin_headers(&same_site_same_host, None, &allowlist).is_err());

        let mut same_site_allowlisted = HeaderMap::new();
        same_site_allowlisted.insert(
            header::ORIGIN,
            HeaderValue::from_static("http://localhost:3000"),
        );
        same_site_allowlisted.insert(header::HOST, HeaderValue::from_static("127.0.0.1:8000"));
        same_site_allowlisted.insert("sec-fetch-site", HeaderValue::from_static("same-site"));
        assert!(check_browser_origin_headers(&same_site_allowlisted, None, &allowlist).is_ok());

        let mut dup_fetch_site = HeaderMap::new();
        dup_fetch_site.append("sec-fetch-site", HeaderValue::from_static("same-origin"));
        dup_fetch_site.append("sec-fetch-site", HeaderValue::from_static("same-origin"));
        assert!(check_browser_origin_headers(&dup_fetch_site, None, &[]).is_err());

        let mut coalesced_fetch_site = HeaderMap::new();
        coalesced_fetch_site.insert(
            "sec-fetch-site",
            HeaderValue::from_static("same-origin, cross-site"),
        );
        assert!(check_browser_origin_headers(&coalesced_fetch_site, None, &[]).is_err());

        let mut non_utf8_fetch_site = HeaderMap::new();
        non_utf8_fetch_site.insert("sec-fetch-site", HeaderValue::from_bytes(b"\xff").unwrap());
        assert!(check_browser_origin_headers(&non_utf8_fetch_site, None, &[]).is_err());

        let mut unknown_fetch_site = HeaderMap::new();
        unknown_fetch_site.insert("sec-fetch-site", HeaderValue::from_static("unknown"));
        assert!(check_browser_origin_headers(&unknown_fetch_site, None, &[]).is_err());

        let mut none_fetch_site = HeaderMap::new();
        none_fetch_site.insert("sec-fetch-site", HeaderValue::from_static("None"));
        assert!(check_browser_origin_headers(&none_fetch_site, None, &[]).is_ok());

        let mut cross_site_allowlisted = HeaderMap::new();
        cross_site_allowlisted.insert(
            header::ORIGIN,
            HeaderValue::from_static("http://localhost:3000"),
        );
        cross_site_allowlisted.insert(header::HOST, HeaderValue::from_static("127.0.0.1:8000"));
        cross_site_allowlisted.insert("sec-fetch-site", HeaderValue::from_static("cross-site"));
        assert!(check_browser_origin_headers(&cross_site_allowlisted, None, &allowlist).is_ok());

        // Duplicate, coalesced, or non-UTF-8 Sec-Fetch-Site fails closed even for allowlisted Origin.
        let mut allowlisted_dup_fetch_site = HeaderMap::new();
        allowlisted_dup_fetch_site.insert(
            header::ORIGIN,
            HeaderValue::from_static("http://localhost:3000"),
        );
        allowlisted_dup_fetch_site.append("sec-fetch-site", HeaderValue::from_static("cross-site"));
        allowlisted_dup_fetch_site.append("sec-fetch-site", HeaderValue::from_static("cross-site"));
        assert!(check_browser_origin_headers(&allowlisted_dup_fetch_site, None, &allowlist).is_err());

        let mut allowlisted_coalesced_fetch_site = HeaderMap::new();
        allowlisted_coalesced_fetch_site.insert(
            header::ORIGIN,
            HeaderValue::from_static("http://localhost:3000"),
        );
        allowlisted_coalesced_fetch_site.insert(
            "sec-fetch-site",
            HeaderValue::from_static("cross-site, same-origin"),
        );
        assert!(
            check_browser_origin_headers(&allowlisted_coalesced_fetch_site, None, &allowlist)
                .is_err()
        );

        let mut allowlisted_non_utf8_fetch_site = HeaderMap::new();
        allowlisted_non_utf8_fetch_site.insert(
            header::ORIGIN,
            HeaderValue::from_static("http://localhost:3000"),
        );
        allowlisted_non_utf8_fetch_site.insert(
            "sec-fetch-site",
            HeaderValue::from_bytes(b"\xff").unwrap(),
        );
        assert!(
            check_browser_origin_headers(&allowlisted_non_utf8_fetch_site, None, &allowlist)
                .is_err()
        );

        let mut same_origin_fetch = HeaderMap::new();
        same_origin_fetch.insert(
            header::ORIGIN,
            HeaderValue::from_static("http://127.0.0.1:8000"),
        );
        same_origin_fetch.insert(header::HOST, HeaderValue::from_static("127.0.0.1:8000"));
        same_origin_fetch.insert("sec-fetch-site", HeaderValue::from_static("same-origin"));
        assert!(check_browser_origin_headers(&same_origin_fetch, None, &[]).is_ok());
    }

    #[test]
    fn random_id_hex_produces_distinct_128_bit_lowercase_hex_identifiers() {
        let mut seen = std::collections::HashSet::new();
        for _ in 0..64 {
            let id = random_id_hex().unwrap();
            assert_eq!(id.len(), 32);
            assert!(
                id.bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
                "unexpected characters in random id: {id}"
            );
            assert!(seen.insert(id), "duplicate random id generated");
        }
    }
}
