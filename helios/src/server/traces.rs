/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Opt-in per-request trace recording (`X-Flare-Trace: 1`) and loopback admin retrieval
//! (`GET /admin/traces`, `GET /admin/traces/{request_id}`).
//!
//! When the `X-Flare-Trace` header is absent or not `"1"` / `"true"`, request handling
//! performs zero trace allocations, zero counter reads, and zero lock acquisitions.

use std::{
    collections::VecDeque,
    sync::{Arc, Mutex},
};

use axum::{
    Json, Router,
    extract::{Path as AxumPath, State},
    http::{HeaderMap, StatusCode, Uri},
    middleware,
    response::{IntoResponse, Response},
    routing::get,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};

use crate::cache::OverlayDigest;

use super::{
    HttpState,
    overlays::{admin_error, hex_32, require_loopback_peer},
};

/// Bounded ring capacity for opt-in request trace records.
pub(super) const DEFAULT_TRACE_CAPACITY: usize = 1024;
const DEFAULT_TRACE_LIST_LIMIT: usize = 50;

/// Returns `true` only when the caller explicitly opts in with `X-Flare-Trace: 1` or `true`.
#[inline]
pub(super) fn wants_trace(headers: &HeaderMap) -> bool {
    headers
        .get("x-flare-trace")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| {
            let trimmed = v.trim();
            trimmed == "1" || trimmed.eq_ignore_ascii_case("true")
        })
}

/// Canonical 64-char hex digest of active request overlays (`""` when stock/none).
pub(super) fn overlay_digest_hex(digest: OverlayDigest) -> String {
    if digest.is_empty() {
        return String::new();
    }
    let mut hasher = Sha256::new();
    hasher.update(b"flare-trace-overlay-digest-v1\0");
    fn feed_opt_32(hasher: &mut Sha256, tag: u8, opt: Option<[u8; 32]>) {
        hasher.update([tag, u8::from(opt.is_some())]);
        if let Some(bytes) = opt {
            hasher.update(bytes);
        }
    }
    feed_opt_32(&mut hasher, 1, digest.lora_slot_digest);
    feed_opt_32(&mut hasher, 2, digest.dynamic_steering_digest);
    feed_opt_32(&mut hasher, 3, digest.span_lora_slot_digest);
    hasher.update([4, u8::from(digest.span_lora_scale_bits.is_some())]);
    if let Some(bits) = digest.span_lora_scale_bits {
        hasher.update(bits.to_le_bytes());
    }
    feed_opt_32(&mut hasher, 5, digest.untrusted_spans_digest);
    feed_opt_32(&mut hasher, 6, digest.router_bias_digest);
    feed_opt_32(&mut hasher, 7, digest.engram_overlay_digest);
    let out: [u8; 32] = hasher.finalize().into();
    hex_32(&out)
}

/// Point-in-time snapshot of runtime speculative counters captured at request start/end
/// when `X-Flare-Trace: 1` is set.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct SpeculativeCounterSnapshot {
    pub verification_graphs: u64,
    pub accepted_draft_tokens: u64,
    pub draft_request_rounds: u64,
    pub verification_gpu_ns: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct SpeculativeDelta {
    pub verification_graphs_delta: u64,
    pub accepted_draft_tokens_delta: u64,
    pub draft_request_rounds_delta: u64,
    pub verification_gpu_ns_delta: u64,
    pub mean_accept_len: f64,
}

impl SpeculativeCounterSnapshot {
    pub(super) fn delta_since(self, before: Self) -> SpeculativeDelta {
        let verification_graphs_delta = self
            .verification_graphs
            .saturating_sub(before.verification_graphs);
        let accepted_draft_tokens_delta = self
            .accepted_draft_tokens
            .saturating_sub(before.accepted_draft_tokens);
        let draft_request_rounds_delta = self
            .draft_request_rounds
            .saturating_sub(before.draft_request_rounds);
        let verification_gpu_ns_delta = self
            .verification_gpu_ns
            .saturating_sub(before.verification_gpu_ns);
        let mean_accept_len = if draft_request_rounds_delta > 0 {
            (accepted_draft_tokens_delta as f64) / (draft_request_rounds_delta as f64)
        } else {
            0.0
        };
        SpeculativeDelta {
            verification_graphs_delta,
            accepted_draft_tokens_delta,
            draft_request_rounds_delta,
            verification_gpu_ns_delta,
            mean_accept_len,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub(super) struct RequestTraceRecord {
    pub request_id: String,
    pub model: String,
    pub timestamp_ms: u64,
    pub overlay_digest_hex: String,
    pub lora_slot: Option<i32>,
    pub lora_scale: Option<f32>,
    pub span_lora_slot: Option<i32>,
    pub steer_profile: Option<i32>,
    pub router_profile: Option<i32>,
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
    pub generated_tokens: u64,
    pub reasoning_tokens: u64,
    pub answer_tokens: u64,
    pub ttft_ms: Option<f64>,
    pub total_ms: f64,
    pub finish_reason: Option<String>,
    pub verification_graphs_delta: u64,
    pub accepted_draft_tokens_delta: u64,
    pub draft_request_rounds_delta: u64,
    pub verification_gpu_ns_delta: u64,
    pub mean_accept_len: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub(super) struct RequestTraceSummary {
    pub request_id: String,
    pub model: String,
    pub timestamp_ms: u64,
    pub overlay_digest_hex: String,
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
    pub generated_tokens: u64,
    pub reasoning_tokens: u64,
    pub answer_tokens: u64,
    pub ttft_ms: Option<f64>,
    pub total_ms: f64,
    pub finish_reason: Option<String>,
    pub mean_accept_len: f64,
}

impl From<&RequestTraceRecord> for RequestTraceSummary {
    fn from(r: &RequestTraceRecord) -> Self {
        Self {
            request_id: r.request_id.clone(),
            model: r.model.clone(),
            timestamp_ms: r.timestamp_ms,
            overlay_digest_hex: r.overlay_digest_hex.clone(),
            prompt_tokens: r.prompt_tokens,
            cached_tokens: r.cached_tokens,
            generated_tokens: r.generated_tokens,
            reasoning_tokens: r.reasoning_tokens,
            answer_tokens: r.answer_tokens,
            ttft_ms: r.ttft_ms,
            total_ms: r.total_ms,
            finish_reason: r.finish_reason.clone(),
            mean_accept_len: r.mean_accept_len,
        }
    }
}

/// Bounded FIFO ring buffer of opt-in per-request trace records.
pub(super) struct TraceStore {
    capacity: usize,
    records: Mutex<VecDeque<RequestTraceRecord>>,
}

impl Default for TraceStore {
    fn default() -> Self {
        Self::with_capacity(DEFAULT_TRACE_CAPACITY)
    }
}

impl TraceStore {
    pub(super) fn with_capacity(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            capacity: cap,
            records: Mutex::new(VecDeque::with_capacity(cap.min(64))),
        }
    }

    pub(super) fn capacity(&self) -> usize {
        self.capacity
    }

    pub(super) fn record(&self, entry: RequestTraceRecord) {
        let mut guard = self.records.lock().unwrap_or_else(|e| e.into_inner());
        if guard.len() >= self.capacity {
            guard.pop_front();
        }
        guard.push_back(entry);
    }

    pub(super) fn list_summaries(&self, limit: usize) -> Vec<RequestTraceSummary> {
        let guard = self.records.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .iter()
            .rev()
            .take(limit.clamp(1, self.capacity))
            .map(RequestTraceSummary::from)
            .collect()
    }

    pub(super) fn get(&self, request_id: &str) -> Option<RequestTraceRecord> {
        let guard = self.records.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .iter()
            .rev()
            .find(|entry| entry.request_id == request_id)
            .cloned()
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.records.lock().unwrap_or_else(|e| e.into_inner()).len()
    }
}

fn parse_limit_query(uri: &Uri, max_cap: usize) -> Result<usize, String> {
    let Some(query) = uri.query() else {
        return Ok(DEFAULT_TRACE_LIST_LIMIT.min(max_cap));
    };
    for pair in query.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (key, value) = pair.split_once('=').unwrap_or((pair, ""));
        if key == "limit" {
            let parsed = value
                .parse::<usize>()
                .map_err(|_| format!("invalid limit query parameter {value:?}"))?;
            if parsed == 0 {
                return Err("limit must be >= 1".to_owned());
            }
            return Ok(parsed.min(max_cap));
        }
    }
    Ok(DEFAULT_TRACE_LIST_LIMIT.min(max_cap))
}

/// Loopback admin router mounting `GET /admin/traces` and `GET /admin/traces/{request_id}`
/// behind `require_loopback_peer` + `admin_authorize` + `admit_control`.
pub(super) fn admin_router(state: Arc<HttpState>) -> Router {
    Router::new()
        .route("/admin/traces", get(list_traces))
        .route("/admin/traces/{request_id}", get(get_trace))
        .with_state(state.clone())
        .route_layer(middleware::from_fn_with_state(state.clone(), super::admit_control))
        .route_layer(middleware::from_fn_with_state(state, super::admin_authorize))
        .route_layer(middleware::from_fn(require_loopback_peer))
}

async fn list_traces(State(state): State<Arc<HttpState>>, uri: Uri) -> Response {
    let limit = match parse_limit_query(&uri, state.traces.capacity()) {
        Ok(n) => n,
        Err(msg) => return admin_error(StatusCode::BAD_REQUEST, msg),
    };
    let traces = state.traces.list_summaries(limit);
    let count = traces.len();
    Json(json!({
        "traces": traces,
        "count": count,
        "capacity": state.traces.capacity(),
    }))
    .into_response()
}

async fn get_trace(
    State(state): State<Arc<HttpState>>,
    AxumPath(request_id): AxumPath<String>,
) -> Response {
    match state.traces.get(&request_id) {
        Some(record) => Json(record).into_response(),
        None => admin_error(
            StatusCode::NOT_FOUND,
            format!("trace {request_id:?} not found"),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;

    fn sample_record(id: &str) -> RequestTraceRecord {
        RequestTraceRecord {
            request_id: id.to_owned(),
            model: "test-model".to_owned(),
            timestamp_ms: 1_700_000_000_000,
            overlay_digest_hex: String::new(),
            lora_slot: Some(1),
            lora_scale: Some(1.0),
            span_lora_slot: None,
            steer_profile: Some(0),
            router_profile: None,
            prompt_tokens: 16,
            cached_tokens: 8,
            generated_tokens: 10,
            reasoning_tokens: 4,
            answer_tokens: 6,
            ttft_ms: Some(12.5),
            total_ms: 42.0,
            finish_reason: Some("stop".to_owned()),
            verification_graphs_delta: 3,
            accepted_draft_tokens_delta: 6,
            draft_request_rounds_delta: 3,
            verification_gpu_ns_delta: 1_500_000,
            mean_accept_len: 2.0,
        }
    }

    #[test]
    fn wants_trace_only_activates_on_explicit_opt_in() {
        let mut headers = HeaderMap::new();
        assert!(!wants_trace(&headers));

        for disabled in ["0", "false", "", "yes"] {
            headers.insert("x-flare-trace", HeaderValue::from_str(disabled).unwrap());
            assert!(!wants_trace(&headers), "header {disabled:?} must not opt in");
        }
        for enabled in ["1", "true", "TRUE", " 1 "] {
            headers.insert("x-flare-trace", HeaderValue::from_str(enabled).unwrap());
            assert!(wants_trace(&headers), "header {enabled:?} must opt in");
        }
    }

    #[test]
    fn trace_store_evicts_oldest_at_capacity_1024_and_lists_newest_first() {
        let store = TraceStore::default();
        assert_eq!(store.capacity(), 1024);
        for i in 0..1030 {
            store.record(sample_record(&format!("req-{i}")));
        }
        assert_eq!(store.len(), 1024);
        assert!(store.get("req-0").is_none());
        assert!(store.get("req-5").is_none());
        assert!(store.get("req-6").is_some());
        assert!(store.get("req-1029").is_some());

        let summaries = store.list_summaries(3);
        assert_eq!(summaries.len(), 3);
        assert_eq!(summaries[0].request_id, "req-1029");
        assert_eq!(summaries[1].request_id, "req-1028");
        assert_eq!(summaries[2].request_id, "req-1027");
    }

    #[test]
    fn speculative_counter_delta_computes_exact_mean_accept_len() {
        let before = SpeculativeCounterSnapshot {
            verification_graphs: 10,
            accepted_draft_tokens: 20,
            draft_request_rounds: 8,
            verification_gpu_ns: 1_000_000,
        };
        let after = SpeculativeCounterSnapshot {
            verification_graphs: 14,
            accepted_draft_tokens: 29,
            draft_request_rounds: 11,
            verification_gpu_ns: 2_250_000,
        };
        let delta = after.delta_since(before);
        assert_eq!(delta.verification_graphs_delta, 4);
        assert_eq!(delta.accepted_draft_tokens_delta, 9);
        assert_eq!(delta.draft_request_rounds_delta, 3);
        assert_eq!(delta.verification_gpu_ns_delta, 1_250_000);
        assert!((delta.mean_accept_len - 3.0).abs() < 1e-12);

        let zero_delta = before.delta_since(before);
        assert_eq!(zero_delta.mean_accept_len, 0.0);
    }
}
