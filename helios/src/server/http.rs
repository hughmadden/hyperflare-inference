/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::protocol::{Encoder, Frame, PromptUsage, Protocol};
use super::responses::CachedResponse;
use super::*;
use futures_util::{Stream, StreamExt};
use std::{borrow::Cow, io::Read, pin::Pin, task::Poll};

pub(super) fn error(
    protocol: Protocol,
    status: StatusCode,
    message: impl std::fmt::Display,
) -> Response {
    (status, Json(protocol.error(status, message))).into_response()
}
pub(super) fn previous_response_not_found_body(id: &str) -> Value {
    json!({
        "error": {
            "type": "invalid_request_error",
            "message": format!("Previous response with id '{id}' not found."),
            "param": "previous_response_id",
            "code": "previous_response_not_found",
        }
    })
}
pub(super) fn failure_body(state: &HttpState, protocol: Protocol, failure: Error) -> (StatusCode, Value) {
    let mut body = protocol.failure(&failure);
    let (status, message) = rejection_details(state, failure);
    body["error"]["message"] = message.into();
    (status, body)
}
fn failure_response(state: &HttpState, protocol: Protocol, failure: Error) -> Response {
    let (status, body) = failure_body(state, protocol, failure);
    (status, Json(body)).into_response()
}
fn rejection(
    state: &HttpState,
    protocol: Protocol,
    id: &str,
    stage: &str,
    failure: Error,
) -> Response {
    if state.log_to_stderr { log_failure(id, stage, &failure); }
    with_request_id(failure_response(state, protocol, failure), id)
}
fn with_request_id(mut response: Response, id: &str) -> Response {
    response
        .headers_mut()
        .insert("x-request-id", id.parse().unwrap());
    response
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct UntrustedSpansReceipt {
    pub count: usize,
    pub coalesced_gaps: usize,
}

fn contains_untrusted_fence(text: &str) -> bool {
    const TAG: &[u8] = b"untrusted_data";
    let mut rest = text;
    while let Some(pos) = rest.find(['<', '\u{ff1c}']) {
        let open_len = rest[pos..].chars().next().map_or(1, char::len_utf8);
        let after_open = &rest[pos + open_len..];
        let trimmed = after_open.trim_start_matches(|c: char| c.is_ascii_whitespace());
        let bytes = trimmed.as_bytes();
        if bytes.len() > TAG.len() && bytes[..TAG.len()].eq_ignore_ascii_case(TAG) {
            let after_tag = &trimmed[TAG.len()..];
            if let Some(next_ch) = after_tag.chars().next()
                && (next_ch.is_ascii_whitespace() || matches!(next_ch, '>' | '\u{ff1e}' | '/'))
            {
                return true;
            }
        }
        rest = after_open;
    }
    false
}

fn parts_contain_orphaned_fence(parts: &[inference::Part]) -> bool {
    parts.iter().any(|part| match part {
        inference::Part::Text {
            text,
            provenance_declared,
            ..
        } => !*provenance_declared && contains_untrusted_fence(text),
        inference::Part::ToolResult { content, .. } => parts_contain_orphaned_fence(content),
        _ => false,
    })
}

fn has_orphaned_untrusted_fence(input: &inference::Input) -> bool {
    let inference::Input::Conversation(messages) = input else {
        return false;
    };
    messages.iter().any(|msg| {
        matches!(msg.role, inference::Role::User | inference::Role::Tool)
            && parts_contain_orphaned_fence(&msg.parts)
    })
}

fn append_expose_headers(headers: &mut axum::http::HeaderMap, exposed: &[&str]) {
    let existing = headers
        .get(axum::http::header::ACCESS_CONTROL_EXPOSE_HEADERS)
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    let mut names: Vec<String> = existing
        .as_deref()
        .map(|s| {
            s.split(',')
                .map(str::trim)
                .filter(|item| !item.is_empty())
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();
    for &name in exposed {
        if !names.iter().any(|item| item.eq_ignore_ascii_case(name)) {
            names.push(name.to_owned());
        }
    }
    if let Ok(value) = names.join(", ").parse() {
        headers.insert(axum::http::header::ACCESS_CONTROL_EXPOSE_HEADERS, value);
    }
}

fn with_chat_response_headers(
    mut response: Response,
    id: &str,
    trace_enabled: bool,
    untrusted_spans_receipt: Option<UntrustedSpansReceipt>,
) -> Response {
    response = with_trace_request_id(response, id, trace_enabled);
    if let Some(receipt) = untrusted_spans_receipt {
        let headers = response.headers_mut();
        headers.insert(
            "x-flare-untrusted-spans",
            receipt.count.to_string().parse().unwrap(),
        );
        if receipt.coalesced_gaps > 0 {
            headers.insert(
                "x-flare-untrusted-spans-coalesced",
                receipt.coalesced_gaps.to_string().parse().unwrap(),
            );
        }
        append_expose_headers(
            headers,
            &[
                "X-Flare-Untrusted-Spans",
                "X-Flare-Untrusted-Spans-Coalesced",
            ],
        );
    }
    response
}

fn with_trace_request_id(mut response: Response, id: &str, trace_enabled: bool) -> Response {
    response = with_request_id(response, id);
    if trace_enabled {
        response
            .headers_mut()
            .insert("x-flare-request-id", id.parse().unwrap());
    }
    response
}

struct PendingTrace {
    overlay_digest_hex: String,
    lora_slot: Option<i32>,
    lora_scale: Option<f32>,
    span_lora_slot: Option<i32>,
    steer_profile: Option<i32>,
    router_profile: Option<i32>,
    first_token_at: Option<Instant>,
}

fn opt_i32_param(params: &crate::model::CoreParameters, key: &str) -> Option<i32> {
    params.get(key).map(|&v| v.round() as i32)
}

fn commit_request_trace(
    state: &HttpState,
    id: &str,
    model: &str,
    admitted_at: Instant,
    encoder: &Encoder,
    pending: PendingTrace,
) {
    let (prompt_tokens, cached_tokens, generated_tokens, reasoning_tokens, finish_reason) =
        encoder.trace_counts();
    let answer_tokens = generated_tokens.saturating_sub(reasoning_tokens);
    let total_ms = admitted_at.elapsed().as_secs_f64() * 1000.0;
    let ttft_ms = pending
        .first_token_at
        .map(|t| t.saturating_duration_since(admitted_at).as_secs_f64() * 1000.0);
    let spec_delta = encoder.trace_speculative_stats();
    let timestamp_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
        .min(u128::from(u64::MAX)) as u64;
    state.traces.record(super::traces::RequestTraceRecord {
        request_id: id.to_owned(),
        model: model.to_owned(),
        timestamp_ms,
        overlay_digest_hex: pending.overlay_digest_hex,
        lora_slot: pending.lora_slot,
        lora_scale: pending.lora_scale,
        span_lora_slot: pending.span_lora_slot,
        steer_profile: pending.steer_profile,
        router_profile: pending.router_profile,
        prompt_tokens,
        cached_tokens,
        generated_tokens,
        reasoning_tokens,
        answer_tokens,
        ttft_ms,
        total_ms,
        finish_reason,
        verification_graphs_delta: spec_delta.verification_graphs_delta,
        accepted_draft_tokens_delta: spec_delta.accepted_draft_tokens_delta,
        draft_request_rounds_delta: spec_delta.draft_request_rounds_delta,
        verification_gpu_ns_delta: spec_delta.verification_gpu_ns_delta,
        mean_accept_len: spec_delta.mean_accept_len,
    });
}
pub(super) fn log_failure(id: &str, stage: &str, failure: &Error) {
    eprintln!("{}", failure_log(SystemTime::now(), id, stage, failure));
}
fn failure_log(at: SystemTime, id: &str, stage: &str, failure: &Error) -> String {
    format!(
        "[{}] request_id={id} stage={stage} code={} message={:?}",
        httpdate::fmt_http_date(at),
        error_code(failure),
        failure.to_string(),
    )
}

fn rejection_details(state: &HttpState, failure: Error) -> (StatusCode, String) {
    let hint = match &failure {
        Error::Admission(AdmissionError::Context(_)) => &state.context_hint,
        Error::Admission(AdmissionError::Capacity(_)) => &state.capacity_hint,
        _ => "",
    };
    let message = if hint.is_empty() {
        failure.to_string()
    } else {
        format!("{failure}; {hint}")
    };
    (status(&failure), message)
}
pub(super) type DecodedJsonBody<'a> = std::result::Result<(Value, Cow<'a, [u8]>), (StatusCode, String)>;

pub(super) async fn read_bounded_body(
    body: axum::body::Body,
    limit: usize,
    timeout: std::time::Duration,
) -> std::result::Result<axum::body::Bytes, (StatusCode, String)> {
    match tokio::time::timeout(timeout, axum::body::to_bytes(body, limit)).await {
        Ok(Ok(bytes)) => Ok(bytes),
        Ok(Err(e)) => Err((StatusCode::PAYLOAD_TOO_LARGE, e.to_string())),
        Err(_) => Err((
            StatusCode::REQUEST_TIMEOUT,
            "request body read timed out".into(),
        )),
    }
}

pub(super) fn decode_json_body<'a>(bytes: &'a [u8], encoding: &str, limit: usize) -> DecodedJsonBody<'a> {
    let invalid = |e: std::io::Error| {
        (
            StatusCode::BAD_REQUEST,
            format!("invalid compressed request: {e}"),
        )
    };
    let too_large = || {
        (
            StatusCode::PAYLOAD_TOO_LARGE,
            "decoded request exceeds body limit".into(),
        )
    };
    let deadline = std::time::Duration::from_secs(3);
    let reader: Option<Box<dyn Read + '_>> = match encoding {
        name if name.is_empty() || name.eq_ignore_ascii_case("identity") => None,
        name if name.eq_ignore_ascii_case("gzip") => {
            let bounded = crate::security::DeadlineSliceReader::new(bytes, deadline);
            Some(Box::new(flate2::read::MultiGzDecoder::new(bounded)))
        }
        name if name.eq_ignore_ascii_case("deflate") => {
            let bounded = crate::security::DeadlineSliceReader::new(bytes, deadline);
            Some(Box::new(flate2::read::ZlibDecoder::new(bounded)))
        }
        name if name.eq_ignore_ascii_case("zstd") => {
            let bounded = crate::security::DeadlineSliceReader::new(bytes, deadline);
            let mut reader = zstd::stream::read::Decoder::new(bounded).map_err(invalid)?;
            reader.window_log_max(25).map_err(invalid)?;
            Some(Box::new(reader))
        }
        _ => {
            return Err((
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "unsupported Content-Encoding".into(),
            ));
        }
    };
    let decoded = match reader {
        None => {
            if bytes.len() > limit {
                return Err(too_large());
            }
            Cow::Borrowed(bytes)
        }
        Some(reader) => {
            let buf = crate::security::read_decompressed_bounded(reader, limit, deadline)?;
            Cow::Owned(buf)
        }
    };
    crate::security::validate_json_safety(&decoded, crate::security::MAX_JSON_NESTING_DEPTH)?;
    let body = serde_json::from_slice(&decoded).map_err(|e| {
        (
            StatusCode::BAD_REQUEST,
            format!("invalid JSON request: {e}"),
        )
    })?;
    Ok((body, decoded))
}

pub(super) fn decode_body(
    bytes: &[u8],
    encoding: &str,
    limit: usize,
) -> std::result::Result<Value, (StatusCode, String)> {
    decode_json_body(bytes, encoding, limit).map(|(body, _)| body)
}

fn decode_request(
    protocol: Protocol,
    bytes: &[u8],
    encoding: &str,
    limit: usize,
    count: bool,
) -> std::result::Result<protocol::Decoded, PreparationError> {
    let (body, decoded_bytes) = decode_json_body(bytes, encoding, limit)
        .map_err(|(status, message)| PreparationError::Http(status, message))?;
    let mut decoded = protocol::decode(protocol, body, count).map_err(preparation_error)?;
    if decoded.request.tools.iter().any(|tool| tool.strict) {
        protocol::attach_raw_strict_tool_parameters(
            protocol,
            &decoded_bytes,
            &mut decoded.request.tools,
        )
        .map_err(preparation_error)?;
    }
    Ok(decoded)
}
pub(super) enum PreparationError {
    Http(StatusCode, String),
    Failure(Error),
    PreviousResponseNotFound(String),
    Alias(super::models::AliasRejection),
}

impl PreparationError {
    pub(super) fn into_http_parts(self, state: &HttpState, protocol: Protocol) -> (StatusCode, Value) {
        match self {
            Self::Http(status, message) => (status, protocol.error(status, message)),
            Self::Failure(failure) => failure_body(state, protocol, failure),
            Self::PreviousResponseNotFound(id) => {
                (StatusCode::BAD_REQUEST, previous_response_not_found_body(&id))
            }
            Self::Alias(rejection) => rejection.into_http_parts(protocol),
        }
    }
}

pub(super) fn preparation_error(error: Error) -> PreparationError {
    match error {
        Error::Admission(AdmissionError::Invalid(_)) => {
            PreparationError::Http(StatusCode::BAD_REQUEST, error.to_string())
        }
        Error::Admission(_) => PreparationError::Failure(error),
        other => PreparationError::Http(StatusCode::BAD_REQUEST, other.to_string()),
    }
}

pub(super) enum Delivery {
    Frame(Frame),
    Cached(Arc<CachedResponse>),
    Complete(Value),
    Failed(Error, Frame),
}

pub(super) enum StartGenerationResult {
    Count(usize),
    Started(StartedGeneration),
    Error {
        status: StatusCode,
        body: Value,
        request_id: Option<String>,
    },
}

pub(super) struct StartedGeneration {
    pub id: String,
    pub streaming: bool,
    pub untrusted_spans_receipt: Option<UntrustedSpansReceipt>,
    pub delivery: Pin<Box<dyn Stream<Item = Delivery> + Send>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum StartMode {
    Http,
    CountTokens,
    WebSocket,
}

impl StartMode {
    fn is_count(self) -> bool {
        self == Self::CountTokens
    }

    fn is_websocket(self) -> bool {
        self == Self::WebSocket
    }
}

fn push_or_merge_message(messages: &mut Vec<inference::Message>, message: inference::Message) {
    if message.role == inference::Role::Assistant
        && messages
            .last()
            .is_some_and(|m| m.role == inference::Role::Assistant)
    {
        messages.last_mut().unwrap().parts.extend(message.parts);
    } else {
        messages.push(message);
    }
}

fn splice_responses_conversation(
    instructions: Option<&str>,
    previous: &[inference::Message],
    delta: Vec<inference::Message>,
) -> (Vec<inference::Message>, Vec<inference::Message>) {
    let mut canonical = previous.to_vec();
    for message in delta {
        push_or_merge_message(&mut canonical, message);
    }
    let mut with_instructions =
        Vec::with_capacity(canonical.len() + usize::from(instructions.is_some()));
    if let Some(text) = instructions {
        with_instructions.push(inference::Message {
            role: inference::Role::System,
            parts: vec![inference::Part::text(text)],
            phase: None,
        });
    }
    with_instructions.extend(canonical.iter().cloned());
    (canonical, with_instructions)
}

fn finalize_cached_response(
    id: &str,
    model: &str,
    owner: crate::security::CallerOwner,
    capture_state: bool,
    store_response: bool,
    encoder: &Encoder,
    canonical_conversation: &mut Vec<inference::Message>,
    prefix: Option<Arc<crate::frontend::RenderedPrefix>>,
) -> Option<Arc<CachedResponse>> {
    if !capture_state {
        return None;
    }
    if let Some(assistant) = encoder.assistant_message() {
        push_or_merge_message(canonical_conversation, assistant);
    }
    let response = store_response.then(|| encoder.response());
    Some(Arc::new(CachedResponse::new_with_owner(
        id.to_owned(),
        model.to_owned(),
        owner,
        std::mem::take(canonical_conversation),
        prefix,
        response,
    )))
}

fn abort_choices(
    decoders: &mut [output::Decoder<'_, crate::output::OutputPipeline>],
    generations: &[Option<Generation>],
    failed_index: usize,
) {
    for (i, decoder) in decoders.iter_mut().enumerate() {
        decoder.abort(crate::output::Termination::ExecutionError);
        if let Some(generation) = &generations[i] {
            if i == failed_index {
                generation.fail_output();
            } else {
                generation.cancel();
            }
        }
    }
}

/// Parse RFC 9111 `Cache-Control` request headers (§5.2.1 / §5.2.3) into a
/// per-request prefix-cache write policy.
///
/// Recognizes the standard argument-less `no-store` directive (case-insensitive,
/// quote/escape-aware over raw header bytes, combining multiple header values).
/// Non-ASCII `obs-text` bytes and other directives (including `no-cache`,
/// `max-age`, argument-bearing forms such as `no-store=false`, and unknown
/// extension tokens) are ignored so reverse proxies do not reject requests or
/// disable prefix-cache reads. If a header contains an unterminated quoted
/// string, the trailing slice after the opening quote is re-scanned for comma-
/// separated `no-store` tokens so malformed quoting cannot silently suppress
/// `no-store`.
pub(super) fn parse_cache_control_write_policy(
    headers: &axum::http::HeaderMap,
) -> crate::cache::PrefixCacheWritePolicy {
    use crate::cache::PrefixCacheWritePolicy;
    for value in headers.get_all(axum::http::header::CACHE_CONTROL) {
        let bytes = value.as_bytes();
        let mut start = 0usize;
        let mut in_quotes = false;
        let mut quote_open = 0usize;
        let mut escaped = false;
        for i in 0..=bytes.len() {
            let at_end = i == bytes.len();
            if !at_end {
                let b = bytes[i];
                if in_quotes {
                    if escaped {
                        escaped = false;
                    } else if b == b'\\' {
                        escaped = true;
                    } else if b == b'"' {
                        in_quotes = false;
                    }
                    continue;
                }
                if b == b'"' {
                    in_quotes = true;
                    quote_open = i;
                    continue;
                }
                if b != b',' {
                    continue;
                }
            }
            let part = bytes[start..i].trim_ascii();
            start = i + 1;
            if part.eq_ignore_ascii_case(b"no-store") {
                return PrefixCacheWritePolicy::NoStore;
            }
        }
        // Fail-safe on unterminated quoted-string: scan trailing comma-separated
        // tokens after the unmatched quote so a malformed quote cannot hide `no-store`.
        if in_quotes {
            for part in bytes[quote_open + 1..].split(|&b| b == b',') {
                if part.trim_ascii().eq_ignore_ascii_case(b"no-store") {
                    return PrefixCacheWritePolicy::NoStore;
                }
            }
        }
    }
    PrefixCacheWritePolicy::Default
}

pub(super) struct GenerationIngress {
    pub(super) bytes: axum::body::Bytes,
    pub(super) encoding: String,
    pub(super) cache_write_policy: crate::cache::PrefixCacheWritePolicy,
    pub(super) admin_authorized: bool,
    pub(super) owner: crate::security::CallerOwner,
    pub(super) trace_enabled: bool,
    pub(super) ingress: Arc<OwnedSemaphorePermit>,
    pub(super) ws_local_cache: Option<Arc<CachedResponse>>,
    pub(super) admitted_at: Instant,
    pub(super) ingress_ns: u64,
}

pub(super) async fn start_generation(
    state: Arc<HttpState>,
    protocol: Protocol,
    mode: StartMode,
    request_ingress: GenerationIngress,
) -> StartGenerationResult {
    let GenerationIngress {
        bytes,
        encoding,
        cache_write_policy,
        admin_authorized,
        owner,
        trace_enabled,
        ingress,
        ws_local_cache,
        admitted_at,
        ingress_ns,
    } = request_ingress;
    let count = mode.is_count();
    let is_websocket = mode.is_websocket();
    let permit = match state.frontend_slots.clone().acquire_owned().await {
        Ok(p) => p,
        Err(_) => {
            return StartGenerationResult::Error {
                status: StatusCode::SERVICE_UNAVAILABLE,
                body: protocol.error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "native frontend is shutting down",
                ),
                request_id: None,
            };
        }
    };
    let prepare_state = state.clone();
    let preparation_ingress = ingress.clone();
    let prepare_owner = owner.clone();
    let preparation = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let _ingress = preparation_ingress;
        let mut decoded =
            decode_request(protocol, &bytes, &encoding, prepare_state.max_body_bytes, count)?;
        // Raw token-indexed `untrusted_spans` and privileged lab `core_parameters` remain
        // strictly 403 Forbidden for non-admin callers regardless of alias.
        super::overlays::validate_client_lab_controls(
            admin_authorized,
            decoded.untrusted_spans_supplied,
            &decoded.request.options.core_parameters,
        )
        .map_err(|(status, message)| PreparationError::Http(status, message))?;
        let (response_model, locked_core_parameters, resolved_alias) = prepare_state
            .aliases
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .resolve_request_with_alias(
                decoded.model.as_deref(),
                decoded.core_parameters_supplied,
                &decoded.request.options.core_parameters,
                &prepare_state.response_model,
                admin_authorized,
            )
            .map_err(PreparationError::Alias)?;
        let span_defense = prepare_state.overlays.evaluate_alias_span_defense(
            prepare_state.runtime.config(),
            resolved_alias.as_ref(),
        );
        let require_span_defense = !admin_authorized
            && (decoded.w1_provenance_supplied || decoded.untrusted_image_indices_supplied);
        let admin_overrode_steer = admin_authorized
            && decoded
                .request
                .options
                .core_parameters
                .contains_key("steer_profile");
        let locked_steer_profile = if admin_overrode_steer {
            None
        } else {
            super::overlays::alias_locked_steer_profile(
                prepare_state.runtime.config(),
                resolved_alias.as_ref(),
            )
        };
        if require_span_defense {
            match &span_defense {
                super::overlays::LockedSpanDefenseStatus::Active => {}
                super::overlays::LockedSpanDefenseStatus::None => {
                    return Err(PreparationError::Http(
                        StatusCode::FORBIDDEN,
                        "W1 untrusted provenance and untrusted_image_indices require a server-locked span-defense model alias or loopback admin authorization"
                            .to_owned(),
                    ));
                }
                super::overlays::LockedSpanDefenseStatus::Conflict(reason) => {
                    return Err(PreparationError::Http(StatusCode::CONFLICT, reason.clone()));
                }
                super::overlays::LockedSpanDefenseStatus::CoreUnsupported => {
                    return Err(PreparationError::Http(
                        StatusCode::BAD_REQUEST,
                        "untrusted_spans requires exported obs_untrusted_* buffers in this model core"
                            .to_owned(),
                    ));
                }
            }
        }
        // Fail-closed per-part orphaned-fence sentinel: detect proxy stripping of W1 metadata
        // on any undeclared User/Tool text part, even when other parts/turns carry provenance.
        if matches!(span_defense, super::overlays::LockedSpanDefenseStatus::Active)
            && !decoded.untrusted_spans_supplied
            && has_orphaned_untrusted_fence(&decoded.request.input)
        {
            return Err(PreparationError::Http(
                StatusCode::BAD_REQUEST,
                "orphaned <untrusted_data> fence without W1 provenance — check for proxy field stripping"
                    .to_owned(),
            ));
        }
        if let Some(locked) = locked_core_parameters {
            decoded.request.options.core_parameters = locked;
        }
        decoded.request.options.cache_write_policy = cache_write_policy;
        decoded.request.options.cache_salt = crate::security::combine_owner_cache_salt(
            prepare_owner.cache_salt_bytes(),
            decoded.request.options.cache_salt.as_deref(),
        );
        if is_websocket {
            decoded.stream = true;
        }
        let mut canonical_conversation = Vec::new();
        let mut previous_prefix = None;
        let capture_state = protocol == Protocol::Responses && (is_websocket || decoded.store);
        if protocol == Protocol::Responses {
            if let Some(prev_id) = decoded.previous_response_id.as_deref() {
                let found = ws_local_cache
                    .as_ref()
                    .filter(|entry| entry.id == prev_id && prepare_owner.owns(&entry.owner))
                    .cloned()
                    .or_else(|| prepare_state.responses.get_for_owner(prev_id, &prepare_owner))
                    .ok_or_else(|| PreparationError::PreviousResponseNotFound(prev_id.to_owned()))?;
                let delta = match std::mem::replace(
                    &mut decoded.request.input,
                    inference::Input::Conversation(Vec::new()),
                ) {
                    inference::Input::Conversation(messages) => messages,
                    inference::Input::Raw(_) => unreachable!(),
                };
                let (canonical, full) = splice_responses_conversation(
                    decoded.instructions.as_deref(),
                    &found.conversation,
                    delta,
                );
                canonical_conversation = canonical;
                decoded.request.input = inference::Input::Conversation(full);
                if found.model == response_model {
                    previous_prefix = found.prefix.clone();
                }
            } else if capture_state {
                if let inference::Input::Conversation(messages) = &decoded.request.input {
                    let skip = usize::from(decoded.instructions.is_some());
                    canonical_conversation = messages.get(skip..).unwrap_or(&[]).to_vec();
                }
            }
        }
        if protocol != Protocol::Completions {
            decoded.request.options.thinking_budget =
                decoded.request.options.thinking_budget.or(prepare_state
                    .thinking_token_budget
                    .map(|tokens| super::inference::ThinkingBudget::Required(u64::from(tokens))));
        }
        let (model, grammar) = prepare_state.text_runtime().map_err(PreparationError::Failure)?;
        let tool_grammars = decoded
            .request
            .tools
            .iter()
            .filter_map(|tool| {
                tool.grammar.as_ref().map(|tool_grammar| {
                    grammar
                        .compile_text(&tool_grammar.syntax, &tool_grammar.source)
                        .map(|compiled| (tool.native_name(), compiled))
                        .map_err(preparation_error)
                })
            })
            .collect::<std::result::Result<std::collections::HashMap<_, _>, _>>()?;
        let size = decoded
            .request
            .generation_count()
            .map_err(preparation_error)?;
        if size > prepare_state.ingress_capacity {
            return Err(PreparationError::Http(
                StatusCode::BAD_REQUEST,
                format!(
                    "generation group of {size} exceeds capacity {}",
                    prepare_state.ingress_capacity
                ),
            ));
        }
        let extra = if size > 1 {
            Some(
                prepare_state
                    .ingress_slots
                    .clone()
                    .try_acquire_many_owned((size - 1) as u32)
                    .map_err(|_| {
                        prepare_state
                            .runtime
                            .metrics()
                            .admission_rejected(super::metrics::AdmissionLimit::HttpSlots);
                        PreparationError::Http(
                            StatusCode::TOO_MANY_REQUESTS,
                            "native generation admission is full".into(),
                        )
                    })?,
            )
        } else {
            None
        };
        let strict_validators = request::compile_strict_validators_requiring_raw(
            grammar,
            &decoded.request,
        )
        .map_err(preparation_error)?;
        let capture_prefix = capture_state;
        let chat_prefix_keys = (protocol == Protocol::Chat && !count)
            .then(|| chat_prefix_cache_keys(&decoded.request, &response_model))
            .flatten();
        if previous_prefix.is_none()
            && let Some((full_key, head_key)) = chat_prefix_keys
            && let Ok(mut cache) = prepare_state.chat_prefixes.lock()
        {
            previous_prefix = cache.lookup(full_key, head_key);
        }
        let warmup_only = protocol == Protocol::Responses && !decoded.generate;
        let choices = decoded.request.choices;
        let prompt_count = size / choices;
        let mut prepared = Vec::with_capacity(size);
        let max_spans = prepare_state.overlays.max_untrusted_spans();
        for prompt_index in 0..prompt_count {
            let base_index = prompt_index * choices;
            let mut first = request::prepare_validated_inference_with_prefix_and_span_cap(
                &prepare_state.frontend,
                prepare_state.images.as_deref(),
                grammar,
                model.config(),
                &decoded.request,
                base_index,
                count || warmup_only,
                model.input_store(),
                if base_index == 0 {
                    previous_prefix.as_deref()
                } else {
                    None
                },
                (capture_prefix
                    || (chat_prefix_keys.is_some()
                        && cache_write_policy.allows_gpu_checkpoints()))
                    && base_index == 0,
                max_spans,
            )
            .map_err(preparation_error)?;
            if !capture_prefix
                && cache_write_policy.allows_gpu_checkpoints()
                && base_index == 0
                && let Some((full_key, head_key)) = chat_prefix_keys
                && let Some(prefix) = first.prefix.take()
                && let Ok(mut cache) = prepare_state.chat_prefixes.lock()
            {
                cache.store(full_key, head_key, Arc::new(prefix));
            }
            if !count {
                let (overlay_digest, overlay_lease) = prepare_state
                    .overlays
                    .acquire_request_binding(
                        model.config(),
                        &first.prompt.core_parameters,
                        &first.prompt.untrusted_spans,
                        locked_steer_profile,
                        require_span_defense,
                    )
                    .map_err(PreparationError::Failure)?;
                first.prompt.overlay_digest = overlay_digest;
                first.prompt.overlay_lease = overlay_lease;
            }
            let base_seed = first.prompt.sampling.seed;
            let clones: Vec<_> = (1..choices)
                .map(|choice_offset| {
                    first.clone_for_choice(
                        base_seed.wrapping_add(choice_offset as u64),
                        protocol == Protocol::Chat,
                    )
                })
                .collect();
            prepared.push(first);
            prepared.extend(clones);
        }
        Ok((
            response_model,
            decoded,
            prepared,
            extra,
            tool_grammars,
            strict_validators,
            canonical_conversation,
            capture_prefix,
        ))
    })
    .await;
    let (
        response_model,
        decoded,
        mut prepared,
        extra,
        tool_grammars,
        strict_validators,
        mut canonical_conversation,
        capture_state,
    ) = match preparation {
        Ok(Ok(v)) => v,
        Ok(Err(err)) => {
            let (status, body) = err.into_http_parts(&state, protocol);
            return StartGenerationResult::Error {
                status,
                body,
                request_id: None,
            };
        }
        Err(e) => {
            return StartGenerationResult::Error {
                status: StatusCode::INTERNAL_SERVER_ERROR,
                body: protocol.error(StatusCode::INTERNAL_SERVER_ERROR, e),
                request_id: None,
            };
        }
    };
    if count {
        return StartGenerationResult::Count(prepared[0].prompt.tokens.len());
    }
    let captured_prefix = prepared
        .first_mut()
        .and_then(|p| p.prefix.take())
        .map(Arc::new);
    let prompt_usage = prepared
        .iter()
        .step_by(decoded.request.choices)
        .map(|p| PromptUsage {
            tokens: p.prompt.tokens.len(),
            image_tokens: p
                .prompt
                .conditioned_inputs
                .iter()
                .map(|input| input.geometry.tokens)
                .sum(),
        })
        .collect();
    let observation = decoded.observation;
    let continuous_usage = decoded.stream
        && observation.continuous_usage
        && matches!(protocol, Protocol::Chat | Protocol::Completions);
    let ingress_ns = observation.timestamps.then_some(ingress_ns);
    let prompt_ids = observation
        .token_ids
        .then(|| prepared[0].prompt.tokens.clone());
    let size = prepared.len();
    let mut configs = vec![];
    let mut echoes = vec![];
    let mut prompts = vec![];
    let mut zero = vec![];
    let mut echo_chars = vec![];
    let warmup_only = protocol == Protocol::Responses && !decoded.generate;
    let sampling_clamps = prepared
        .first()
        .map(|p| p.sampling_clamps)
        .unwrap_or_default();
    let untrusted_spans_receipt = if protocol == Protocol::Chat
        && let Some(first) = prepared.first()
        && (!first.prompt.untrusted_spans.is_empty()
            || decoded.w1_provenance_supplied
            || decoded.untrusted_spans_supplied
            || decoded.untrusted_image_indices_supplied)
    {
        Some(UntrustedSpansReceipt {
            count: first.prompt.untrusted_spans.len(),
            coalesced_gaps: first.untrusted_spans_coalesced,
        })
    } else {
        None
    };
    let trace_ctx = if trace_enabled {
        let first_prompt = &prepared[0].prompt;
        Some(PendingTrace {
            overlay_digest_hex: super::traces::overlay_digest_hex(first_prompt.overlay_digest),
            lora_slot: opt_i32_param(&first_prompt.core_parameters, "lora_slot"),
            lora_scale: first_prompt.core_parameters.get("lora_scale").copied(),
            span_lora_slot: opt_i32_param(&first_prompt.core_parameters, "span_lora_slot"),
            steer_profile: opt_i32_param(&first_prompt.core_parameters, "steer_profile"),
            router_profile: opt_i32_param(&first_prompt.core_parameters, "router_profile"),
            first_token_at: None,
        })
    } else {
        None
    };
    for (i, p) in prepared.into_iter().enumerate() {
        configs.push(p.output);
        if decoded.request.options.prompt_logprobs.is_some() {
            echo_chars.push(if decoded.echo {
                p.echo.chars().count()
            } else {
                0
            });
        }
        echoes.push(p.echo);
        if warmup_only || (p.prompt.max_new_tokens == 0 && !p.prompt.prompt_logprobs) {
            zero.push(i);
        } else {
            prompts.push(p.prompt);
        }
    }
    let prefix = match protocol {
        Protocol::Chat => "chatcmpl",
        Protocol::Completions => "cmpl",
        Protocol::Messages => "msg",
        Protocol::Responses => "resp",
    };
    let id = crate::security::random_id(&format!("{prefix}-"));
    let (model, _) = match state.text_runtime() {
        Ok(pair) => pair,
        Err(e) => {
            if state.log_to_stderr {
                log_failure(&id, "admission", &e);
            }
            let (status, body) = failure_body(&state, protocol, e);
            return StartGenerationResult::Error {
                status,
                body,
                request_id: Some(id),
            };
        }
    };
    let submitted = if prompts.is_empty() {
        Ok(vec![])
    } else {
        let observation = (continuous_usage || (observation.token_ids && protocol == Protocol::Chat))
            .then_some(observation.timestamps);
        model.generate_for_output(prompts, observation)
    };
    let mut generation = match submitted {
        Ok(g) => g,
        Err(e) => {
            if state.log_to_stderr {
                log_failure(&id, "admission", &e);
            }
            let (status, body) = failure_body(&state, protocol, e);
            return StartGenerationResult::Error {
                status,
                body,
                request_id: Some(id),
            };
        }
    };
    let mut pending_clamps = if !decoded.stream {
        if let Err(e) = runtime::await_admission(&mut generation).await {
            if state.log_to_stderr {
                log_failure(&id, "admission", &e);
            }
            let (status, body) = failure_body(&state, protocol, e);
            return StartGenerationResult::Error {
                status,
                body,
                request_id: Some(id),
            };
        }
        if !sampling_clamps.is_empty() {
            model.metrics().sampling_clamps.record(sampling_clamps);
        }
        request::clamps::SamplingClamps::default()
    } else {
        sampling_clamps
    };
    let enqueue_ns = generation.first().and_then(|g| g.enqueue_ns);
    let mut iter = generation.into_iter();
    let mut generations: Vec<Option<Generation>> = (0..size)
        .map(|i| if zero.contains(&i) { None } else { iter.next() })
        .collect();
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let mut encoder = Encoder::new(
        protocol,
        id.clone(),
        response_model.clone(),
        created,
        decoded.request.choices,
        prompt_usage,
        decoded.request.tools,
        decoded.request.tool_choice,
        decoded.request.parallel_tool_calls,
        observation.include_usage,
        decoded.metadata,
    );
    let store_response = protocol == Protocol::Responses && decoded.store;
    encoder.set_previous_response_id(decoded.previous_response_id);
    encoder.set_store(store_response);
    encoder.set_text_format(decoded.text_format);
    encoder.set_logprobs(
        decoded.request.options.logprobs.clone(),
        state.frontend.clone(),
        decoded.stream,
    );
    if decoded.request.options.prompt_logprobs.is_some() {
        encoder.set_prompt_logprobs(
            decoded.request.options.prompt_logprobs,
            state.frontend.clone(),
            decoded.echo && decoded.request.options.logprobs.is_some(),
            echo_chars,
        );
    }
    encoder.set_tool_grammars(tool_grammars);
    encoder.set_strict_validators(strict_validators);
    encoder.set_continuous_usage(continuous_usage);
    let streaming = decoded.stream;
    let stream_state = state.clone();
    let stream_id = id.clone();
    let delivery = async_stream::stream! {
        let id = stream_id;
        let state = stream_state;
        let _ingress = ingress;
        let _extra = extra;
        let mut trace_ctx = trace_ctx;
        let mut captured_prefix = captured_prefix;
        let mut decoders: Vec<_> = configs
            .into_iter()
            .map(|config| {
                let mut decoder = output::Decoder::<crate::output::OutputPipeline>::new(
                    &state.frontend, &state.runtime.config().eos_token_ids, config);
                if decoded.request.options.logprobs.is_some() { decoder.track_logprobs(&state.frontend, protocol == Protocol::Responses); }
                decoder
            })
            .collect();
        let mut raw_tokens = vec![Vec::new(); size];
        let mut timestamps = vec![Vec::new(); size];
        let mut role_emitted = vec![false; size];
        // Prompt cached usage reads each prompt's first choice (`step_by(choices)`).
        // Track only representative first choices whose `first_token` is still pending.
        let mut pending_cached: Vec<usize> = if continuous_usage {
            (0..size)
                .step_by(decoded.request.choices)
                .filter(|&i| generations[i].is_some())
                .collect()
        } else {
            Vec::new()
        };
        if streaming && protocol == Protocol::Chat {
            // Chat rejects streamed prompt logprobs, so no output queue needs
            // draining before choice 0's first raw token is ready.
            if let Some(generation) = generations[0].as_mut() {
                let first_token = generation
                    .wait_for_first_token_with_admission(|| {
                        if !pending_clamps.is_empty() {
                            state.runtime.metrics().sampling_clamps.record(pending_clamps);
                            pending_clamps = request::clamps::SamplingClamps::default();
                        }
                    })
                    .await;
                match first_token {
                    Ok(reused_prompt_tokens) => {
                        encoder.report_cached_tokens(0, reused_prompt_tokens);
                        pending_cached.clear();
                    }
                    Err(error) => {
                        abort_choices(&mut decoders, &generations, 0);
                        let frame = encoder.failure(&error);
                        yield Delivery::Failed(error, frame);
                        return;
                    }
                }
            }
        }
        for mut frame in encoder.start() {
            if let Some(ids) = &prompt_ids {
                frame.data["prompt_token_ids"] = json!(ids);
            }
            yield Delivery::Frame(frame);
        }
        if streaming && protocol == Protocol::Chat && !role_emitted.is_empty() {
            role_emitted[0] = true;
        }
        for (i, echo) in echoes.into_iter().enumerate() {
            if decoded.echo && !echo.is_empty() {
                match encoder.apply(i, vec![crate::output::Event::Content(echo)]) {
                    Ok(frames) => {
                        for frame in frames {
                            yield Delivery::Frame(frame)
                        }
                    }
                    Err(e) => {
                        abort_choices(&mut decoders, &generations, i);
                        let frame = encoder.failure(&e);
                        yield Delivery::Failed(e, frame);
                        return;
                    }
                }
            }
        }
        for i in zero {
            if streaming && protocol == Protocol::Chat && !role_emitted[i] {
                role_emitted[i] = true;
                yield Delivery::Frame(encoder.start_choice(i));
            }
            let frames = if warmup_only {
                Ok(encoder.finish_warmup())
            } else {
                encoder.finish(i, crate::output::Termination::OutputLimit, 0, 0, None)
            };
            match frames {
                Ok(frames) => {
                    if protocol == Protocol::Responses
                        && let Some(cached) = finalize_cached_response(
                            &id,
                            &response_model,
                            owner.clone(),
                            capture_state,
                            store_response,
                            &encoder,
                            &mut canonical_conversation,
                            captured_prefix.take(),
                        )
                    {
                        yield Delivery::Cached(cached);
                    }
                    for frame in frames {
                        yield Delivery::Frame(frame)
                    }
                }
                Err(e) => {
                    decoders[i].abort(crate::output::Termination::ExecutionError);
                    let frame = encoder.failure(&e);
                    yield Delivery::Failed(e, frame);
                    return;
                }
            }
        }
        let mut cursor = 0;
        while generations.iter().any(Option::is_some) {
            let (index, event) = std::future::poll_fn(|cx| {
                if !pending_clamps.is_empty() {
                    for generation in generations.iter_mut().flatten() {
                        if matches!(generation.poll_admitted(cx), Poll::Ready(true)) {
                            state.runtime.metrics().sampling_clamps.record(pending_clamps);
                            pending_clamps = request::clamps::SamplingClamps::default();
                            break;
                        }
                    }
                }
                for offset in 0..size {
                    let i = (cursor + offset) % size;
                    if let Some(generation) = &mut generations[i] {
                        match generation.events.poll_recv(cx) {
                            Poll::Ready(Some(event)) => {
                                if !pending_clamps.is_empty()
                                    && matches!(generation.poll_admitted(cx), Poll::Ready(true))
                                {
                                    state.runtime.metrics().sampling_clamps.record(pending_clamps);
                                    pending_clamps = request::clamps::SamplingClamps::default();
                                }
                                cursor = (i + 1) % size;
                                return Poll::Ready((i, event));
                            }
                            Poll::Ready(None) => {
                                return Poll::Ready((i, GenerationEvent::Error(generation.failure())));
                            }
                            Poll::Pending => {}
                        }
                    }
                }
                Poll::Pending
            })
            .await;
            if encoder.tool_limit_reached(index)
                && !matches!(&event, GenerationEvent::Finished { .. }
                    | GenerationEvent::AdmissionRejected(_) | GenerationEvent::Error(_))
            {
                continue;
            }
            let mut cached_ready = None;
            let result = match event {
                GenerationEvent::PromptLogprobs { start, tokens, values } => encoder.prompt_logprobs(index, start, &tokens, &values),
                GenerationEvent::LogprobToken(value) => {
                    if let Some(ctx) = trace_ctx.as_mut()
                        && ctx.first_token_at.is_none()
                    {
                        ctx.first_token_at = Some(Instant::now());
                    }
                    decoders[index]
                        .push_logprob(value)
                        .and_then(|events| encoder.apply(index, events))
                }
                GenerationEvent::Token(token) => {
                    if let Some(ctx) = trace_ctx.as_mut()
                        && ctx.first_token_at.is_none()
                    {
                        ctx.first_token_at = Some(Instant::now());
                    }
                    decoders[index]
                        .push(token)
                        .and_then(|events| encoder.apply(index, events))
                }
                GenerationEvent::Protocol(pieces) => {
                    if let Some(ctx) = trace_ctx.as_mut()
                        && ctx.first_token_at.is_none()
                    {
                        ctx.first_token_at = Some(Instant::now());
                    }
                    decoders[index]
                        .push_protocol(pieces)
                        .and_then(|events| encoder.apply(index, events))
                }
                GenerationEvent::ObservedToken {
                    token,
                    timestamp_ns,
                } => {
                    if continuous_usage {
                        if !pending_cached.is_empty() {
                            pending_cached.retain(|&i| {
                                let Some(generation) = generations[i].as_mut() else {
                                    return false;
                                };
                                match generation.take_reused_prompt_tokens() {
                                    Some(reused) => {
                                        encoder.report_cached_tokens(i, reused);
                                        false
                                    }
                                    None => generation.has_pending_first_token(),
                                }
                            });
                        }
                        encoder.observe_generated_token(index);
                        encoder.report_reasoning_tokens(index, decoders[index].reasoning_tokens());
                    }
                    if observation.token_ids {
                        raw_tokens[index].push(token);
                        if let Some(timestamp) = timestamp_ns {
                            timestamps[index].push(timestamp);
                        }
                    }
                    if protocol == Protocol::Chat && observation.token_ids {
                        if streaming && !role_emitted[index] {
                            role_emitted[index] = true;
                            yield Delivery::Frame(encoder.start_choice(index));
                        }
                        let mut data = super::observed_chunk(
                            &id, created, &response_model,
                            index, token, timestamp_ns, observation.include_usage);
                        if continuous_usage {
                            data["usage"] = encoder.usage_value();
                        }
                        yield Delivery::Frame(Frame {
                            event: None,
                            data,
                            done: false,
                        });
                    }
                    Ok(vec![])
                }
                GenerationEvent::Finished {
                    generated_tokens,
                    reused_prompt_tokens,
                    termination,
                    stop_sequence,
                    ..
                } => {
                    let result = decoders[index]
                        .finish(if encoder.tool_limit_reached(index) { crate::output::Termination::Cancelled } else { termination })
                        .and_then(|events| encoder.apply(index, events))
                        .and_then(|mut frames| {
                            if let Some(generation) = &generations[index] {
                                encoder.report_timings(index, generation.request_timings());
                            }
                            encoder.report_reasoning_tokens(
                                index,
                                decoders[index].reasoning_tokens(),
                            );
                            let mut final_frames = encoder.finish(
                                index,
                                termination,
                                generated_tokens,
                                reused_prompt_tokens,
                                stop_sequence,
                            )?;
                            if protocol == Protocol::Chat
                                && final_frames.iter().any(|frame| frame.done)
                            {
                                let cached = encoder.cached_tokens();
                                for frame in &mut final_frames {
                                    if !frame.done
                                        && frame.data["choices"][0]["finish_reason"].is_string()
                                    {
                                        observation.finish(
                                            &mut frame.data,
                                            &encoder.usage_value(),
                                            cached,
                                            (ingress_ns, enqueue_ns),
                                            true,
                                        );
                                    }
                                }
                            }
                            frames.extend(final_frames);
                            Ok(frames)
                        });
                    if let Some(generation) = generations[index].take() {
                        match &result {
                            Ok(_) => generation.complete_response(
                                termination,
                                encoder.finished_with_tool_calls(index),
                            ),
                            Err(_) => generation.fail_output(),
                        }
                    }
                    if result.is_ok() && protocol == Protocol::Responses {
                        cached_ready = finalize_cached_response(
                            &id,
                            &response_model,
                            owner.clone(),
                            capture_state,
                            store_response,
                            &encoder,
                            &mut canonical_conversation,
                            captured_prefix.take(),
                        );
                    }
                    if result.is_ok()
                        && !generations.iter().any(Option::is_some)
                        && let Some(pending) = trace_ctx.take()
                    {
                        commit_request_trace(
                            &state,
                            &id,
                            &response_model,
                            admitted_at,
                            &encoder,
                            pending,
                        );
                    }
                    result
                }
                GenerationEvent::AudioChunk { .. } => Ok(Vec::new()),
                GenerationEvent::AdmissionRejected(e) | GenerationEvent::Error(e) => Err(e),
            };
            if encoder.tool_limit_reached(index) {
                if let Some(generation) = &generations[index] {
                    generation.cancel();
                }
            }
            match result {
                Ok(frames) => {
                    if let Some(cached) = cached_ready {
                        yield Delivery::Cached(cached);
                    }
                    if streaming
                        && protocol == Protocol::Chat
                        && !frames.is_empty()
                        && !role_emitted[index]
                    {
                        role_emitted[index] = true;
                        yield Delivery::Frame(encoder.start_choice(index));
                    }
                    for frame in frames {
                        yield Delivery::Frame(frame)
                    }
                }
                Err(e) => {
                    abort_choices(&mut decoders, &generations, index);
                    let frame = encoder.failure(&e);
                    yield Delivery::Failed(e, frame);
                    return;
                }
            }
        }
        let mut response = encoder.complete_response();
        if protocol == Protocol::Chat {
            if let Some(ids) = prompt_ids {
                response["prompt_token_ids"] = json!(ids);
                for (i, tokens) in raw_tokens.into_iter().enumerate() {
                    response["choices"][i]["token_ids"] = json!(tokens);
                }
            }
            if observation.timestamps {
                for (i, stamps) in timestamps.into_iter().enumerate() {
                    response["choices"][i]["token_timestamps_ns"] = json!(stamps);
                }
            }
            observation.finish(
                &mut response,
                &encoder.usage_value(),
                encoder.cached_tokens(),
                (ingress_ns, enqueue_ns),
                false,
            );
        }
        // Choices the runtime cancelled when a choice reaches the parallel-tool-call
        // limit are counted as cancelled there, so they enter no response histogram.
        // Warmup requests (`generate: false`) run no generation.
        if !warmup_only {
            state.runtime.metrics().response_completed(
                admitted_at.elapsed().as_nanos() as u64,
                decoded.request.choices,
                &encoder.choice_generated_tokens(),
            );
        }
        if let Some(pending) = trace_ctx.take() {
            commit_request_trace(
                &state,
                &id,
                &response_model,
                admitted_at,
                &encoder,
                pending,
            );
        }
        yield Delivery::Complete(response);
    };
    StartGenerationResult::Started(StartedGeneration {
        id,
        streaming,
        untrusted_spans_receipt,
        delivery: Box::pin(delivery),
    })
}

pub(super) async fn generate(
    State(state): State<Arc<HttpState>>,
    request: Request,
) -> Response {
    let ingress_ns = observation::monotonic_ns();
    let protocol = Protocol::from_path(request.uri().path());
    let count = request.uri().path() == "/v1/messages/count_tokens";
    state.runtime.metrics().http_requests[protocol.request_metric(count)]
        .fetch_add(1, Ordering::Relaxed);
    if let Err(failure) = state.text_runtime() {
        let id = crate::security::random_id("err-");
        return rejection(&state, protocol, &id, "admission", failure);
    }

    let anthropic_version_ok = protocol != Protocol::Messages
        || request
            .headers()
            .get("anthropic-version")
            .and_then(|v| v.to_str().ok())
            == Some("2023-06-01");
    let admin_authorized = super::overlays::is_admin_authorized_request(&state, &request);
    let trace_enabled = admin_authorized
        && !count
        && matches!(protocol, Protocol::Chat | Protocol::Completions)
        && super::traces::wants_trace(request.headers());
    let encoding = request
        .headers()
        .get("content-encoding")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("identity")
        .to_owned();
    let cache_write_policy = if count {
        crate::cache::PrefixCacheWritePolicy::Default
    } else {
        parse_cache_control_write_policy(request.headers())
    };
    let owner = crate::security::CallerOwner::from_headers(
        request.headers(),
        state.owner_header.as_ref(),
    );
    // Read and size-bound the body BEFORE taking a generation admission permit (Item 7).
    let bytes = match read_bounded_body(
        request.into_body(),
        state.max_body_bytes,
        std::time::Duration::from_secs(30),
    )
    .await
    {
        Ok(bytes) => bytes,
        Err((status, message)) => return error(protocol, status, message),
    };
    let ingress = match super::admit_generation_with_wake(&state).await {
        Ok(permit) => permit,
        Err((status, message)) => return error(protocol, status, message),
    };
    let _activity_guard = super::ActivityTouchGuard(state.clone());
    if !anthropic_version_ok {
        return error(
            protocol,
            StatusCode::BAD_REQUEST,
            "anthropic-version must be 2023-06-01",
        );
    }
    let admitted_at = Instant::now();
    let mut first_response = state
        .first_response
        .observe(admitted_at, state.runtime.metrics_handle());
    let StartedGeneration {
        id,
        streaming,
        untrusted_spans_receipt,
        mut delivery,
    } = match start_generation(
        state.clone(),
        protocol,
        if count {
            StartMode::CountTokens
        } else {
            StartMode::Http
        },
        GenerationIngress {
            bytes,
            encoding,
            cache_write_policy,
            admin_authorized,
            owner,
            trace_enabled,
            ingress,
            ws_local_cache: None,
            admitted_at,
            ingress_ns,
        },
    )
    .await
    {
        StartGenerationResult::Count(tokens) => {
            return Json(json!({"input_tokens": tokens})).into_response();
        }
        StartGenerationResult::Error {
            status,
            body,
            request_id,
        } => {
            let response = (status, Json(body)).into_response();
            return match request_id {
                Some(id) => with_request_id(response, &id),
                None => response,
            };
        }
        StartGenerationResult::Started(started) => started,
    };
    if streaming {
        let request_id = id.clone();
        let log_to_stderr = state.log_to_stderr;
        let responses = state.responses.clone();
        let mut pending_cache: Option<Arc<CachedResponse>> = None;
        let events = delivery.filter_map(move |event| {
            let event = match event {
                Delivery::Cached(cached) => {
                    pending_cache = Some(cached);
                    None
                }
                Delivery::Frame(frame) => {
                    if super::latency::stream_text(&frame.data) { first_response.output(); }
                    if matches!(
                        frame.data.get("type").and_then(Value::as_str),
                        Some("response.completed" | "response.incomplete")
                    ) && let Some(cached) = pending_cache.take()
                        && cached.response.is_some()
                    {
                        responses.insert(cached);
                    }
                    Some(Ok::<_, Infallible>(frame.sse()))
                }
                Delivery::Failed(error, frame) => {
                    pending_cache = None;
                    if log_to_stderr { log_failure(&request_id, "stream", &error); }
                    Some(Ok::<_, Infallible>(frame.sse()))
                }
                Delivery::Complete(_) => None,
            };
            std::future::ready(event)
        });
        with_chat_response_headers(
            Sse::new(events)
                .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
                .into_response(),
            &id,
            trace_enabled,
            untrusted_spans_receipt,
        )
    } else {
        let mut pending_cache: Option<Arc<CachedResponse>> = None;
        while let Some(event) = delivery.next().await {
            match event {
                Delivery::Cached(cached) => {
                    pending_cache = Some(cached);
                }
                Delivery::Complete(body) => {
                    if let Some(cached) = pending_cache.take()
                        && cached.response.is_some()
                    {
                        state.responses.insert(cached);
                    }
                    let visible = super::latency::response_text(&body);
                    let response = with_chat_response_headers(
                        Json(body).into_response(),
                        &id,
                        trace_enabled,
                        untrusted_spans_receipt,
                    );
                    if !visible { return response; }
                    let (parts, body) = response.into_parts();
                    let body = body.into_data_stream().map(move |chunk| {
                        if chunk.as_ref().is_ok_and(|bytes| !bytes.is_empty()) { first_response.output(); }
                        chunk
                    });
                    return Response::from_parts(parts, axum::body::Body::from_stream(body));
                }
                Delivery::Failed(e, _) => return rejection(&state, protocol, &id, "generation", e),
                Delivery::Frame(_) => {}
            }
        }
        error(
            protocol,
            StatusCode::INTERNAL_SERVER_ERROR,
            "generation ended without a response",
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    #[test]
    fn failure_logs_include_utc_time_request_stage_and_typed_code() {
        let error = Error::admission(AdmissionError::Capacity, "full\nretry");
        assert_eq!(
            failure_log(UNIX_EPOCH, "chatcmpl-1-2", "admission", &error),
            "[Thu, 01 Jan 1970 00:00:00 GMT] request_id=chatcmpl-1-2 stage=admission code=capacity_exhausted message=\"full\\nretry\"",
        );
    }
    #[test]
    fn compressed_bodies_share_json_and_decoded_size_limits() {
        let body = br#"{"input":"xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"}"#;
        let mut gzip = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        gzip.write_all(body).unwrap();
        let mut deflate =
            flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        deflate.write_all(body).unwrap();
        for (encodings, data) in [
            (["gzip", "GZip"], gzip.finish().unwrap()),
            (["deflate", "Deflate"], deflate.finish().unwrap()),
            (
                ["zstd", "Zstd"],
                zstd::stream::encode_all(&body[..], 1).unwrap(),
            ),
            (["identity", "Identity"], body.to_vec()),
        ] {
            for encoding in encodings {
                assert_eq!(
                    decode_body(&data, encoding, 100),
                    Ok(json!({"input":"xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"})),
                    "Content-Encoding: {encoding}"
                );
                assert_eq!(
                    decode_body(&data, encoding, 10).unwrap_err().0,
                    StatusCode::PAYLOAD_TOO_LARGE
                );
            }
        }
        for rejected in ["br", "BR", "unknown"] {
            assert_eq!(
                decode_body(b"{}", rejected, 100).unwrap_err().0,
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "Content-Encoding: {rejected} must be rejected"
            );
        }
        assert_eq!(
            decode_body(b"not gzip", "gzip", 100).unwrap_err().0,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            decode_body(b"{", "identity", 100).unwrap_err().0,
            StatusCode::BAD_REQUEST
        );
    }

    #[test]
    fn identity_decode_json_body_is_zero_copy_and_preserves_limits() {
        let body = br#"{"input":"zero-copy-payload"}"#;
        for encoding in ["", "identity", "Identity"] {
            let (parsed, decoded) = decode_json_body(body, encoding, body.len()).unwrap();
            assert_eq!(parsed, json!({"input":"zero-copy-payload"}));
            assert!(matches!(decoded, Cow::Borrowed(_)));
            assert_eq!(decoded.as_ptr(), body.as_ptr());
            assert_eq!(
                decode_json_body(body, encoding, body.len() - 1)
                    .unwrap_err()
                    .0,
                StatusCode::PAYLOAD_TOO_LARGE
            );
        }

        let mut gzip = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        gzip.write_all(body).unwrap();
        let gzipped = gzip.finish().unwrap();
        let (parsed, decoded) = decode_json_body(&gzipped, "gzip", body.len()).unwrap();
        assert_eq!(parsed, json!({"input":"zero-copy-payload"}));
        assert!(matches!(decoded, Cow::Owned(_)));
        assert_eq!(
            decode_json_body(&gzipped, "gzip", body.len() - 1)
                .unwrap_err()
                .0,
            StatusCode::PAYLOAD_TOO_LARGE
        );
    }

    #[tokio::test]
    async fn non_websocket_get_responses_returns_bad_request_with_guidance() {
        let response = super::websocket::non_websocket_error();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let bytes = axum::body::to_bytes(response.into_body(), 4096).await.unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            body,
            json!({
                "error": {
                    "type": "invalid_request_error",
                    "message": "GET /v1/responses requires a WebSocket upgrade; use POST /v1/responses for HTTP JSON or SSE",
                    "param": null,
                    "code": "invalid_request_error"
                }
            })
        );
    }

    #[test]
    fn preparation_error_preserves_typed_admission_errors_and_keeps_untyped_bad_requests() {
        for (input, expected_code, expected_status) in [
            (
                Error::admission(AdmissionError::Context, "prompt too long"),
                "context_length_exceeded",
                StatusCode::BAD_REQUEST,
            ),
            (
                Error::admission(AdmissionError::Feature, "unsupported"),
                "unsupported_feature",
                StatusCode::BAD_REQUEST,
            ),
            (
                Error::admission(AdmissionError::Grammar, "bad grammar"),
                "invalid_grammar",
                StatusCode::BAD_REQUEST,
            ),
            (
                Error::admission(AdmissionError::Image, "bad image"),
                "invalid_image",
                StatusCode::BAD_REQUEST,
            ),
            (
                Error::admission(AdmissionError::Capacity, "capacity full"),
                "capacity_exhausted",
                StatusCode::SERVICE_UNAVAILABLE,
            ),
            (
                Error::admission(AdmissionError::Unavailable, "runtime paused"),
                "server_unavailable",
                StatusCode::SERVICE_UNAVAILABLE,
            ),
        ] {
            match preparation_error(input) {
                PreparationError::Failure(failure) => {
                    assert_eq!(error_code(&failure), expected_code);
                    assert_eq!(status(&failure), expected_status);
                }
                PreparationError::Http(status, message) => {
                    panic!(
                        "expected typed failure for {expected_code}, got HTTP {status}: {message}"
                    );
                }
                PreparationError::PreviousResponseNotFound(id) => {
                    panic!("unexpected previous_response_not_found: {id}");
                }
                PreparationError::Alias(rejection) => {
                    panic!("unexpected alias rejection: {rejection:?}");
                }
            }
        }
        for (input, expected_message) in [
            (
                Error::admission(AdmissionError::Invalid, "bad stop"),
                "bad stop",
            ),
            (
                Error::from("messages must be an array"),
                "messages must be an array",
            ),
        ] {
            match preparation_error(input) {
                PreparationError::Http(status, message) => {
                    assert_eq!(status, StatusCode::BAD_REQUEST);
                    assert_eq!(message, expected_message);
                    let body = Protocol::Chat.error(status, &message);
                    assert_eq!(body["error"]["code"], "invalid_request_error");
                }
                PreparationError::Failure(failure) => {
                    panic!("expected HTTP 400 invalid_request_error, got typed failure: {failure}");
                }
                PreparationError::PreviousResponseNotFound(id) => {
                    panic!("unexpected previous_response_not_found: {id}");
                }
                PreparationError::Alias(rejection) => {
                    panic!("unexpected alias rejection: {rejection:?}");
                }
            }
        }
    }
    #[test]
    fn strict_raw_decimal_bounds_fail_with_http_400_on_chat_and_responses() {
        let compiler = crate::grammar::GrammarCompiler::new(
            &crate::grammar::tests::byte_tokenizer(),
            320,
            &[256, 257],
            &[],
        )
        .unwrap();

        let admit = |protocol: Protocol,
                     raw_body: &str|
         -> std::result::Result<_, PreparationError> {
            let decoded = decode_request(protocol, raw_body.as_bytes(), "identity", 65_536, false)?;
            request::compile_strict_validators_requiring_raw(&compiler, &decoded.request)
                .map_err(preparation_error)
        };

        let chat_bad = r#"{
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [
                {"type": "function", "function": {"name": "ping"}},
                {
                    "type": "function",
                    "function": {
                        "name": "quote",
                        "strict": true,
                        "parameters": {
                            "type": "object",
                            "additionalProperties": false,
                            "required": ["price"],
                            "properties": {"price": {"type": "number", "minimum": 0.30000000000000001}}
                        }
                    }
                }
            ]
        }"#;
        let responses_bad = r#"{
            "input": "hi",
            "tools": [
                {"type": "custom", "name": "notes", "format": {"type": "text"}},
                {
                    "type": "function",
                    "name": "quote",
                    "strict": true,
                    "parameters": {
                        "type": "object",
                        "additionalProperties": false,
                        "required": ["count"],
                        "properties": {"count": {"type": "integer", "minimum": 9007199254740992.5}}
                    }
                }
            ]
        }"#;
        let responses_ns_bad = r#"{
            "input": "hi",
            "tools": [{
                "type": "namespace",
                "name": "math",
                "tools": [
                    {"type": "function", "name": "noop"},
                    {
                        "type": "function",
                        "name": "quote",
                        "strict": true,
                        "parameters": {
                            "type": "object",
                            "additionalProperties": false,
                            "required": ["price"],
                            "properties": {"price": {"type": "number", "maximum": -0.30000000000000001}}
                        }
                    }
                ]
            }]
        }"#;

        for (protocol, raw_body) in [
            (Protocol::Chat, chat_bad),
            (Protocol::Responses, responses_bad),
            (Protocol::Responses, responses_ns_bad),
        ] {
            match admit(protocol, raw_body) {
                Err(PreparationError::Failure(failure)) => {
                    assert_eq!(status(&failure), StatusCode::BAD_REQUEST);
                    assert_eq!(error_code(&failure), "invalid_grammar");
                }
                Err(PreparationError::Http(code, msg)) => {
                    panic!("expected typed invalid_grammar failure, got HTTP {code}: {msg}");
                }
                Err(PreparationError::PreviousResponseNotFound(id)) => {
                    panic!("unexpected previous_response_not_found: {id}");
                }
                Err(PreparationError::Alias(rejection)) => {
                    panic!("unexpected alias rejection: {rejection:?}");
                }
                Ok(_) => panic!("unrepresentable raw decimal bound must be rejected"),
            }
        }

        // Mixed strict + non-strict + custom tools with exact bounds succeed.
        let chat_ok = r#"{
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [
                {"type": "function", "function": {"name": "ping"}},
                {
                    "type": "function",
                    "function": {
                        "name": "quote",
                        "strict": true,
                        "parameters": {
                            "type": "object",
                            "additionalProperties": false,
                            "required": ["price"],
                            "properties": {"price": {"type": "number", "minimum": 0.30}}
                        }
                    }
                }
            ]
        }"#;
        let validators = admit(Protocol::Chat, chat_ok)
            .ok()
            .expect("exact raw decimal bound must admit");
        let grammar = validators.get("quote").unwrap();
        grammar.validate(r#"{"price":0.3}"#).unwrap();
        assert!(
            grammar
                .validate(r#"{"price":0.29999999999999999}"#)
                .is_err()
        );

        // Missing raw_parameters on the HTTP compilation path fails closed with HTTP 400.
        let mut missing_raw = decode_request(
            Protocol::Chat,
            chat_ok.as_bytes(),
            "identity",
            65_536,
            false,
        )
        .ok()
        .expect("valid chat request must decode");
        missing_raw.request.tools[1].raw_parameters = None;
        let err = request::compile_strict_validators_requiring_raw(&compiler, &missing_raw.request)
            .err()
            .expect("missing raw_parameters must fail closed");
        match preparation_error(err) {
            PreparationError::Failure(failure) => {
                assert_eq!(status(&failure), StatusCode::BAD_REQUEST);
                assert_eq!(error_code(&failure), "invalid_grammar");
            }
            PreparationError::Http(code, msg) => {
                panic!("expected typed invalid_grammar failure, got HTTP {code}: {msg}");
            }
            PreparationError::PreviousResponseNotFound(id) => {
                panic!("unexpected previous_response_not_found: {id}");
            }
            PreparationError::Alias(rejection) => {
                panic!("unexpected alias rejection: {rejection:?}");
            }
        }
    }

    #[test]
    fn parse_cache_control_write_policy_handles_rfc9111_directives_and_precedence() {
        use crate::cache::PrefixCacheWritePolicy;
        use axum::http::{HeaderMap, HeaderValue, header::CACHE_CONTROL};

        let parse = |values: &[&[u8]]| {
            let mut headers = HeaderMap::new();
            for value in values {
                headers.append(CACHE_CONTROL, HeaderValue::from_bytes(value).unwrap());
            }
            parse_cache_control_write_policy(&headers)
        };

        assert_eq!(parse(&[]), PrefixCacheWritePolicy::Default);
        assert_eq!(
            parse(&[b"no-cache, max-age=0, private, must-revalidate"]),
            PrefixCacheWritePolicy::Default
        );
        assert_eq!(
            parse(&[b"extension=\"no-store\", foo=\"a\\\"b, no-store\""]),
            PrefixCacheWritePolicy::Default
        );
        // Non-standard extension directives and argument-bearing `no-store=...` are ignored.
        assert_eq!(parse(&[b"vram-only"]), PrefixCacheWritePolicy::Default);
        assert_eq!(parse(&[b"no-store=false"]), PrefixCacheWritePolicy::Default);
        assert_eq!(parse(&[b"no-store=0"]), PrefixCacheWritePolicy::Default);
        assert_eq!(parse(&[b"no-store"]), PrefixCacheWritePolicy::NoStore);
        assert_eq!(
            parse(&[b"no-cache, NO-STORE, max-age=60"]),
            PrefixCacheWritePolicy::NoStore
        );
        assert_eq!(
            parse(&[b"no-cache", b"no-store"]),
            PrefixCacheWritePolicy::NoStore
        );
        assert_eq!(
            parse(&[b"no-store", b"no-cache"]),
            PrefixCacheWritePolicy::NoStore
        );
        // Unterminated quoted string fails safe instead of swallowing `, no-store`.
        assert_eq!(
            parse(&[b"x=\"foo, no-store"]),
            PrefixCacheWritePolicy::NoStore
        );
        assert_eq!(parse(&[b"x=\"foo, bar"]), PrefixCacheWritePolicy::Default);
        // RFC 9110 obs-text in unrelated extension values must not fail the request.
        assert_eq!(
            parse(&[b"no-cache, note=\"caf\xc3\xa9\", no-store"]),
            PrefixCacheWritePolicy::NoStore
        );
        assert_eq!(parse(&[b"\xff"]), PrefixCacheWritePolicy::Default);
    }
}

/// Bounded LRU cache of verified [`RenderedPrefix`] handles for multi-turn HTTP
/// `/v1/chat/completions` tokenization reuse.
#[derive(Default)]
pub(super) struct ChatPrefixCache {
    entries: std::collections::VecDeque<ChatPrefixEntry>,
    total_bytes: usize,
}

struct ChatPrefixEntry {
    full_key: u64,
    head_key: u64,
    bytes: usize,
    prefix: Arc<crate::frontend::RenderedPrefix>,
}

const CHAT_PREFIX_CACHE_CAPACITY: usize = 16;
const CHAT_PREFIX_CACHE_MAX_BYTES: usize = 32 * 1024 * 1024;

impl ChatPrefixCache {
    pub(super) fn lookup(&mut self, full_key: u64, head_key: u64) -> Option<Arc<crate::frontend::RenderedPrefix>> {
        let pos = self
            .entries
            .iter()
            .rposition(|e| e.full_key == full_key)
            .or_else(|| self.entries.iter().rposition(|e| e.head_key == head_key))?;
        let entry = self.entries.remove(pos)?;
        let prefix = Arc::clone(&entry.prefix);
        self.entries.push_back(entry);
        Some(prefix)
    }

    pub(super) fn store(&mut self, full_key: u64, head_key: u64, prefix: Arc<crate::frontend::RenderedPrefix>) {
        let bytes = prefix.estimated_bytes();
        if bytes > CHAT_PREFIX_CACHE_MAX_BYTES {
            return;
        }
        if let Some(pos) = self.entries.iter().position(|e| e.full_key == full_key)
            && let Some(old) = self.entries.remove(pos)
        {
            self.total_bytes = self.total_bytes.saturating_sub(old.bytes);
        }
        while self.entries.len() >= CHAT_PREFIX_CACHE_CAPACITY
            || self.total_bytes.saturating_add(bytes) > CHAT_PREFIX_CACHE_MAX_BYTES
        {
            let Some(evicted) = self.entries.pop_front() else {
                break;
            };
            self.total_bytes = self.total_bytes.saturating_sub(evicted.bytes);
        }
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        self.entries.push_back(ChatPrefixEntry {
            full_key,
            head_key,
            bytes,
            prefix,
        });
    }
}

fn hash_part_for_prefix(hasher: &mut impl std::hash::Hasher, part: &inference::Part) {
    use std::hash::Hash;
    match part {
        inference::Part::Text {
            text: t,
            untrusted_bytes,
            provenance_declared: _,
        } => {
            0u8.hash(hasher);
            t.hash(hasher);
            untrusted_bytes.hash(hasher);
        }
        inference::Part::Image { url: u, untrusted } => {
            1u8.hash(hasher);
            u.hash(hasher);
            untrusted.hash(hasher);
        }
        inference::Part::Reasoning(r) => {
            2u8.hash(hasher);
            r.hash(hasher);
        }
        inference::Part::ToolCall {
            id,
            name,
            arguments,
            arguments_source,
        } => {
            3u8.hash(hasher);
            id.hash(hasher);
            name.hash(hasher);
            match arguments_source {
                Some(raw) => {
                    1u8.hash(hasher);
                    raw.hash(hasher);
                }
                None => {
                    0u8.hash(hasher);
                    arguments.to_string().hash(hasher);
                }
            }
        }
        inference::Part::ToolResult {
            id,
            name,
            is_error,
            content,
        } => {
            4u8.hash(hasher);
            id.hash(hasher);
            name.hash(hasher);
            is_error.hash(hasher);
            content.len().hash(hasher);
            for nested in content {
                hash_part_for_prefix(hasher, nested);
            }
        }
    }
}

fn hash_message_for_prefix(hasher: &mut impl std::hash::Hasher, message: &inference::Message) {
    use std::hash::Hash;
    (message.role as u8).hash(hasher);
    message.phase.hash(hasher);
    message.parts.len().hash(hasher);
    for part in &message.parts {
        hash_part_for_prefix(hasher, part);
    }
}

fn hash_json_for_prefix(hasher: &mut impl std::hash::Hasher, value: &serde_json::Value) {
    use std::hash::Hash;
    match value {
        serde_json::Value::Null => 0u8.hash(hasher),
        serde_json::Value::Bool(b) => {
            1u8.hash(hasher);
            b.hash(hasher);
        }
        serde_json::Value::Number(n) => {
            2u8.hash(hasher);
            n.hash(hasher);
        }
        serde_json::Value::String(s) => {
            3u8.hash(hasher);
            s.hash(hasher);
        }
        serde_json::Value::Array(items) => {
            4u8.hash(hasher);
            items.len().hash(hasher);
            for item in items {
                hash_json_for_prefix(hasher, item);
            }
        }
        serde_json::Value::Object(map) => {
            5u8.hash(hasher);
            map.len().hash(hasher);
            for (k, v) in map {
                k.hash(hasher);
                hash_json_for_prefix(hasher, v);
            }
        }
    }
}

fn chat_prefix_cache_keys(
    request: &inference::Request,
    response_model: &str,
) -> Option<(u64, u64)> {
    use std::hash::{Hash, Hasher};
    let inference::Input::Conversation(messages) = &request.input else {
        return None;
    };
    let first = messages.first()?;
    let mut head = std::collections::hash_map::DefaultHasher::new();
    response_model.hash(&mut head);
    request.options.core_parameters.len().hash(&mut head);
    for (k, &v) in &request.options.core_parameters {
        k.hash(&mut head);
        crate::model::contract::canonical_core_parameter(v)
            .to_bits()
            .hash(&mut head);
    }
    request.options.cache_salt.hash(&mut head);
    request.options.template.len().hash(&mut head);
    if !request.options.template.is_empty() {
        let mut entries: Vec<_> = request.options.template.iter().collect();
        entries.sort_unstable_by_key(|(k, _)| k.as_str());
        for (k, v) in entries {
            k.hash(&mut head);
            hash_json_for_prefix(&mut head, v);
        }
    }
    match &request.tool_choice {
        inference::ToolChoice::Auto => 0u8.hash(&mut head),
        inference::ToolChoice::None => 1u8.hash(&mut head),
        inference::ToolChoice::Required => 2u8.hash(&mut head),
        inference::ToolChoice::Named(name) => {
            3u8.hash(&mut head);
            name.hash(&mut head);
        }
        inference::ToolChoice::Allowed { .. } => 0u8.hash(&mut head),
    }
    request.tools.len().hash(&mut head);
    for tool in &request.tools {
        tool.name.hash(&mut head);
        tool.namespace.hash(&mut head);
        tool.description.hash(&mut head);
        tool.strict.hash(&mut head);
        match &tool.raw_parameters {
            Some(raw) => {
                1u8.hash(&mut head);
                raw.hash(&mut head);
            }
            None => {
                0u8.hash(&mut head);
                hash_json_for_prefix(&mut head, &tool.parameters);
            }
        }
    }
    hash_message_for_prefix(&mut head, first);
    let head_key = head.finish();
    let mut full = head;
    if let Some(second) = messages.get(1) {
        hash_message_for_prefix(&mut full, second);
    }
    Some((full.finish(), head_key))
}

#[cfg(test)]
mod chat_prefix_cache_tests {
    use super::*;

    fn sample_request(salt: Option<&str>, message: inference::Message) -> inference::Request {
        inference::Request {
            input: inference::Input::Conversation(vec![message]),
            checkpoint_hints: Vec::new(),
            options: inference::Options {
                cache_salt: salt.map(str::to_owned),
                ..Default::default()
            },
            tools: Vec::new(),
            tool_choice: inference::ToolChoice::Auto,
            parallel_tool_calls: true,
            choices: 1,
        }
    }

    #[test]
    fn chat_prefix_cache_keys_isolate_cache_salt_and_hash_tool_payloads() {
        let user_msg = inference::Message {
            role: inference::Role::User,
            parts: vec![inference::Part::text("hello")],
            phase: None,
        };
        let k_none =
            chat_prefix_cache_keys(&sample_request(None, user_msg.clone()), "model").unwrap();
        let k_a =
            chat_prefix_cache_keys(&sample_request(Some("a"), user_msg.clone()), "model").unwrap();
        let k_b = chat_prefix_cache_keys(&sample_request(Some("b"), user_msg), "model").unwrap();
        assert_ne!(k_none.1, k_a.1);
        assert_ne!(k_a.1, k_b.1);
        assert_ne!(k_a.0, k_b.0);

        let tr1 = inference::Message {
            role: inference::Role::Tool,
            parts: vec![inference::Part::ToolResult {
                id: Some("1".into()),
                name: Some("f".into()),
                is_error: false,
                content: vec![inference::Part::text("alpha")],
            }],
            phase: None,
        };
        let tr2 = inference::Message {
            role: inference::Role::Tool,
            parts: vec![inference::Part::ToolResult {
                id: Some("1".into()),
                name: Some("f".into()),
                is_error: false,
                content: vec![inference::Part::text("beta")],
            }],
            phase: None,
        };
        assert_ne!(
            chat_prefix_cache_keys(&sample_request(None, tr1), "model").unwrap(),
            chat_prefix_cache_keys(&sample_request(None, tr2), "model").unwrap()
        );

        let tc1 = inference::Message {
            role: inference::Role::Assistant,
            parts: vec![inference::Part::ToolCall {
                id: Some("1".into()),
                name: "f".into(),
                arguments: serde_json::json!({"x": 1}),
                arguments_source: None,
            }],
            phase: None,
        };
        let tc2 = inference::Message {
            role: inference::Role::Assistant,
            parts: vec![inference::Part::ToolCall {
                id: Some("1".into()),
                name: "f".into(),
                arguments: serde_json::json!({"x": 2}),
                arguments_source: None,
            }],
            phase: None,
        };
        assert_ne!(
            chat_prefix_cache_keys(&sample_request(None, tc1), "model").unwrap(),
            chat_prefix_cache_keys(&sample_request(None, tc2), "model").unwrap()
        );

        let base_msg = inference::Message {
            role: inference::Role::User,
            parts: vec![inference::Part::text("hello")],
            phase: None,
        };
        let mut tool_a = sample_request(None, base_msg.clone());
        tool_a.tools.push(inference::Tool {
            name: "f".into(),
            namespace: None,
            namespace_description: None,
            description: "desc".into(),
            parameters: serde_json::json!({"type": "object", "properties": {"a": {"type": "string"}}}),
            raw_parameters: None,
            declared_parameters: true,
            strict: false,
            custom: false,
            grammar: None,
        });
        let mut tool_b = tool_a.clone();
        tool_b.tools[0].parameters =
            serde_json::json!({"type": "object", "properties": {"b": {"type": "integer"}}});
        assert_ne!(
            chat_prefix_cache_keys(&tool_a, "model").unwrap(),
            chat_prefix_cache_keys(&tool_b, "model").unwrap()
        );
        let mut tool_strict = tool_a.clone();
        tool_strict.tools[0].strict = true;
        assert_ne!(
            chat_prefix_cache_keys(&tool_a, "model").unwrap(),
            chat_prefix_cache_keys(&tool_strict, "model").unwrap()
        );
        let mut choice_req = tool_a.clone();
        choice_req.tool_choice = inference::ToolChoice::Required;
        assert_ne!(
            chat_prefix_cache_keys(&tool_a, "model").unwrap(),
            chat_prefix_cache_keys(&choice_req, "model").unwrap()
        );
        let mut tmpl_a = sample_request(None, base_msg.clone());
        tmpl_a
            .options
            .template
            .insert("reasoning_effort".into(), serde_json::json!("high"));
        tmpl_a
            .options
            .template
            .insert("clear_thinking".into(), serde_json::json!(true));
        let mut tmpl_reordered = sample_request(None, base_msg.clone());
        tmpl_reordered
            .options
            .template
            .insert("clear_thinking".into(), serde_json::json!(true));
        tmpl_reordered
            .options
            .template
            .insert("reasoning_effort".into(), serde_json::json!("high"));
        assert_eq!(
            chat_prefix_cache_keys(&tmpl_a, "model").unwrap(),
            chat_prefix_cache_keys(&tmpl_reordered, "model").unwrap()
        );
        let mut tmpl_diff = sample_request(None, base_msg.clone());
        tmpl_diff
            .options
            .template
            .insert("reasoning_effort".into(), serde_json::json!("low"));
        assert_ne!(
            chat_prefix_cache_keys(&tmpl_a, "model").unwrap(),
            chat_prefix_cache_keys(&tmpl_diff, "model").unwrap()
        );

        // Model alias and core_parameters (e.g., steering_scale=0.0 vs 1.0) MUST NOT share a key.
        let mut steered_off = sample_request(None, base_msg.clone());
        steered_off
            .options
            .core_parameters
            .insert("steering_scale".into(), 0.0);
        let mut steered_on = sample_request(None, base_msg.clone());
        steered_on
            .options
            .core_parameters
            .insert("steering_scale".into(), 1.0);
        let k_off = chat_prefix_cache_keys(&steered_off, "alias-stock").unwrap();
        let k_on = chat_prefix_cache_keys(&steered_on, "alias-uncensored").unwrap();
        let k_same_model_diff_param = chat_prefix_cache_keys(&steered_on, "alias-stock").unwrap();
        let k_diff_model_same_param =
            chat_prefix_cache_keys(&steered_off, "alias-uncensored").unwrap();
        assert_ne!(k_off, k_on);
        assert_ne!(k_off.1, k_on.1);
        assert_ne!(k_off, k_same_model_diff_param);
        assert_ne!(k_off, k_diff_model_same_param);

        // Allowlisted per-alias core parameters must also isolate chat prefix keys.
        let mut tool_0 = sample_request(None, base_msg.clone());
        tool_0.options.core_parameters.insert("atlas_stir_tool".into(), 0.0);
        tool_0.options.core_parameters.insert("atlas_stir_scale".into(), 0.0);
        let mut tool_1 = tool_0.clone();
        tool_1.options.core_parameters.insert("atlas_stir_tool".into(), 1.0);
        let mut scale_1 = tool_0.clone();
        scale_1.options.core_parameters.insert("atlas_stir_scale".into(), 1.0);
        let k_tool0 = chat_prefix_cache_keys(&tool_0, "alias-dsh").unwrap();
        let k_tool1 = chat_prefix_cache_keys(&tool_1, "alias-dsh").unwrap();
        let k_scale1 = chat_prefix_cache_keys(&scale_1, "alias-dsh").unwrap();
        assert_ne!(k_tool0, k_tool1);
        assert_ne!(k_tool0, k_scale1);
        assert_ne!(k_tool1, k_scale1);
    }

    #[test]
    fn chat_prefix_cache_keys_ignore_prediction() {
        let message = inference::Message {
            role: inference::Role::User,
            parts: vec![inference::Part::text("hello")],
            phase: None,
        };
        let base = sample_request(None, message);
        let mut with_a = base.clone();
        with_a.options.prediction = Some("alpha".into());
        let mut with_b = base.clone();
        with_b.options.prediction = Some("beta".into());
        let mut parts = base.clone();
        parts.options.prediction = Some("ignored".into());
        assert_eq!(
            chat_prefix_cache_keys(&base, "model").unwrap(),
            chat_prefix_cache_keys(&with_a, "model").unwrap()
        );
        assert_eq!(
            chat_prefix_cache_keys(&base, "model").unwrap(),
            chat_prefix_cache_keys(&with_b, "model").unwrap()
        );
        assert_eq!(
            chat_prefix_cache_keys(&with_a, "model").unwrap(),
            chat_prefix_cache_keys(&with_b, "model").unwrap()
        );
        assert_eq!(
            chat_prefix_cache_keys(&base, "model").unwrap(),
            chat_prefix_cache_keys(&parts, "model").unwrap()
        );
    }

    #[test]
    fn w1_contains_untrusted_fence_and_prefix_key_ignores_provenance_declared() {
        for matching in [
            "<untrusted_data nonce=\"abc\">",
            "<UNTRUSTED_DATA nonce='x'>",
            "<untrusted_data\nnonce=\"x\">",
            "< \tuntrusted_data>",
            "<untrusted_data/>",
            "prefix \u{ff1c}untrusted_data\u{ff1e} suffix",
            "\u{ff1c} UNTRUSTED_DATA nonce=\"1\">",
            "<<untrusted_data>",
        ] {
            assert!(
                contains_untrusted_fence(matching),
                "expected fence match for {matching:?}"
            );
        }
        for non_matching in [
            "plain text",
            "untrusted_data without angle bracket",
            "<untrusted_database>",
            "<untrusted_data_v2>",
            "<other_tag>",
        ] {
            assert!(
                !contains_untrusted_fence(non_matching),
                "unexpected fence match for {non_matching:?}"
            );
        }

        // Prefix cache keys must NOT depend on `provenance_declared` so KV/prefix cache reuse
        // is unaffected when explicit `"trust": "trusted"` matches undeclared text.
        let undeclared = sample_request(
            None,
            inference::Message {
                role: inference::Role::User,
                parts: vec![inference::Part::Text {
                    text: "hello".into(),
                    untrusted_bytes: Vec::new(),
                    provenance_declared: false,
                }],
                phase: None,
            },
        );
        let declared = sample_request(
            None,
            inference::Message {
                role: inference::Role::User,
                parts: vec![inference::Part::Text {
                    text: "hello".into(),
                    untrusted_bytes: Vec::new(),
                    provenance_declared: true,
                }],
                phase: None,
            },
        );
        assert_eq!(
            chat_prefix_cache_keys(&undeclared, "model").unwrap(),
            chat_prefix_cache_keys(&declared, "model").unwrap()
        );
    }
}
