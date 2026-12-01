/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use std::{
    fmt::Write,
    sync::atomic::{AtomicBool, AtomicU64, Ordering},
};

pub(super) mod scheduler;

pub(super) fn input_metrics(
    stats: flare_selene::input::InputStats,
    preparation: crate::frontend::images::ImagePreparationCounts,
) -> Vec<(&'static str, &'static str, &'static str, u64)> {
    vec![
        ("input_decoded_images_total", "counter", "Images decoded from encoded request sources.", preparation.decoded_images),
        ("input_prepared_images_total", "counter", "Images resized and converted into vision input tensors.", preparation.prepared_images),
        ("input_decoded_source_bytes", "gauge", "Decoded source bytes retained for one-use image preparation.", preparation.decoded_source_bytes),
        ("input_decoded_source_capacity", "gauge", "Maximum decoded source bytes retained across requests.", preparation.decoded_source_capacity),
        ("input_cache_metadata_hits_total", "counter", "Coalesced source-description lookups served by host retention.", stats.metadata_hits),
        ("input_cache_metadata_misses_total", "counter", "Coalesced source-description lookups requiring decoding.", stats.metadata_misses),
        ("input_cache_payload_hits_total", "counter", "Coalesced prepared-input lookups served by host retention.", stats.payload_hits),
        ("input_cache_payload_misses_total", "counter", "Coalesced prepared-input lookups requiring preprocessing.", stats.payload_misses),
        ("input_cache_memory_hits_total", "counter", "Prepared-input records read from host memory.", stats.memory_hits),
        ("input_cache_disk_hits_total", "counter", "Prepared-input records read from disk.", stats.disk_hits),
        ("input_cache_failures_total", "counter", "Failed prepared-input reads or writes.", stats.failures),
        ("input_cache_stored_total", "counter", "Prepared-input records committed to disk.", stats.stored),
        ("input_cache_skipped_total", "counter", "Prepared-input jobs skipped because a resource bound was reached.", stats.skipped),
        ("input_cache_queued", "gauge", "Outstanding prepared-input retention jobs.", stats.queued as u64),
        ("input_cache_pending_writes", "gauge", "Prepared-input writes waiting for shared disk capacity.", stats.pending_writes as u64),
        ("input_cache_staging_bytes", "gauge", "Prepared-input bytes held by queued writes and disk-read leases.", stats.staging_bytes),
        ("input_cache_staging_limit", "gauge", "Prepared-input serialization and disk-read window capacity.", stats.staging_limit),
        ("input_cache_index_bytes", "gauge", "Host bytes charged to the prepared-input disk index.", stats.index_bytes),
        ("input_cache_memory_limit", "gauge", "Host memory capacity reserved for prepared-input retention.", stats.memory_limit),
        ("input_cache_memory_records", "gauge", "Prepared-input records retained in host memory.", stats.memory_records as u64),
        ("input_cache_memory_bytes", "gauge", "Host bytes charged to prepared-input retention and active leases.", stats.memory_bytes),
        ("input_cache_disk_records", "gauge", "Prepared-input records retained on disk.", stats.disk_records as u64),
        ("input_cache_disk_bytes", "gauge", "Prepared-input record bytes retained on disk.", stats.disk_bytes),
    ]
}

use serde::{Deserialize, Serialize};
use flare_selene::StoreStats;

use crate::{
    execution::{CompletionRecord, GraphKind},
    scheduler::SchedulerStats,
};

#[derive(Default)]
struct RoundMetrics {
    rounds: AtomicU64,
    gpu_ns: AtomicU64,
    emitted: AtomicU64,
    offered: AtomicU64,
    accepted: AtomicU64,
}

/// Point-in-time serving counters and gauges for dashboards.
///
/// `GET /metrics?format=json` serializes this structure with its field names as
/// keys. Totals count from server start; `active`, `pending`, the page fields,
/// and the host record fields are instantaneous gauges. Fields absent from a
/// serialized snapshot deserialize as zero.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Snapshot {
    /// Prompt tokens consumed by completed prefill work, excluding padding and prefix reuse.
    pub prefill_tokens: u64,
    /// Committed generated tokens, including EOS and tokens withheld by text stops.
    pub generated_tokens: u64,
    /// Draft positions run by the learned drafter; zero for models without one.
    pub draft_steps: u64,
    /// Completed speculative generation graphs, including terminal no-op rounds.
    pub verify_steps: u64,
    /// Draft positions allocated for progressing request rounds, including rejected drafts.
    pub verification_drafts: u64,
    /// Progressing decode or verification request rounds, including zero-draft rounds.
    pub verification_rounds: u64,
    /// Accepted draft tokens from progressing request rounds, excluding the bonus token.
    pub accepted_drafts: u64,
    /// Progressing request rounds that offered at least one draft.
    pub draft_rounds: u64,
    /// Physical model slots with a live request.
    pub active: u64,
    /// Requests waiting inside the model scheduler for their first admission, excluding its ingress channel.
    pub pending: u64,
    /// Requests whose generation completed successfully.
    pub completed: u64,
    /// Requests whose reasoning was closed by their hard token budget.
    pub reasoning_budget_cuts: u64,
    /// Requests failed by admission, execution, grammar, or output processing.
    pub failed: u64,
    /// Sum of maximum rank-local CUDA intervals of completed graphs, including readiness waits.
    pub replay_gpu_ns: u64,
    /// Sum of exposed embedding readiness delay measured by instrumented graphs.
    pub replay_readiness_wait_ns: u64,
    /// Completed graphs with prepared readiness timing outputs.
    pub replay_readiness_samples: u64,
    /// Tokens covered by checkpoints returned from GPU prefix lookups.
    pub reused_tokens: u64,
    /// KV pages owned by immutable checkpoints.
    pub cached_pages: u64,
    /// KV pages reusable after completed GPU fences.
    pub free_pages: u64,
    /// Pages in the per-rank KV pool.
    pub total_pages: u64,
    /// Logical history tokens per KV page.
    pub page_tokens: u64,
    /// Requests attached to a successfully restored host prefix.
    pub host_hits: u64,
    /// Successfully restored tokens beyond each request's admission GPU prefix.
    pub host_reused_tokens: u64,
    /// Checkpoint records resident in the host store's registered memory.
    pub host_memory_records: u64,
    /// Checkpoint records in the host store's record directory.
    pub host_disk_records: u64,
    /// Bytes copied from GPU checkpoints to the host store.
    pub host_bytes_out: u64,
    /// Bytes copied from the host store into GPU pages and rows.
    pub host_bytes_in: u64,
    /// Bytes of weights one decode step reads for one request, as the core declares; zero
    /// when it declares none. Times verification steps per second, the weight bandwidth consumed.
    #[serde(default)]
    pub decode_weight_bytes: u64,
}

impl Snapshot {
    /// JSON object of every field plus `learned_drafter`, which reports whether
    /// the model has a learned drafter; `draft_steps` is zero without one.
    pub(super) fn json(&self, learned_drafter: bool) -> serde_json::Value {
        let mut value = serde_json::to_value(self).unwrap_or_default();
        if let Some(fields) = value.as_object_mut() {
            fields.insert("learned_drafter".into(), learned_drafter.into());
        }
        value
    }
}

/// Response body formats of `GET /metrics`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Format {
    /// Prometheus text exposition format 0.0.4 of every Helios counter and gauge.
    Prometheus,
    /// The [`Snapshot`] fields as one JSON object.
    Json,
}

impl Format {
    /// Selects the format from the `format` query parameter (`json` or
    /// `prometheus`), else from whichever of `application/json` and
    /// `text/plain` the `Accept` header ranks higher, else Prometheus text.
    /// Equal quality values keep the earlier media range.
    pub(super) fn negotiate(query: Option<&str>, accept: Option<&str>) -> Result<Self, String> {
        if let Some(format) = query
            .into_iter()
            .flat_map(|query| query.split('&'))
            .find_map(|pair| pair.strip_prefix("format="))
        {
            return match format {
                "json" => Ok(Self::Json),
                "prometheus" => Ok(Self::Prometheus),
                _ => Err(format!(
                    "unsupported metrics format {format:?}; use json or prometheus"
                )),
            };
        }
        let mut selected = (0.0, Self::Prometheus);
        for range in accept.unwrap_or_default().split(',') {
            let mut parameters = range.split(';');
            let media = parameters.next().unwrap_or_default().trim();
            let format = if media.eq_ignore_ascii_case("application/json") {
                Self::Json
            } else if media.eq_ignore_ascii_case("text/plain") {
                Self::Prometheus
            } else {
                continue;
            };
            let quality = parameters
                .find_map(|parameter| {
                    let (name, value) = parameter.split_once('=')?;
                    name.trim()
                        .eq_ignore_ascii_case("q")
                        .then(|| value.trim().parse::<f32>().ok())
                        .flatten()
                })
                .unwrap_or(1.0);
            if quality > selected.0 {
                selected = (quality, format);
            }
        }
        Ok(selected.1)
    }
}

const HOST_TIME_BUCKETS: [u64; 8] = [
    100_000,
    1_000_000,
    10_000_000,
    100_000_000,
    1_000_000_000,
    10_000_000_000,
    100_000_000_000,
    u64::MAX,
];
const HOST_TOKEN_BUCKETS: [u64; 8] = [64, 256, 1024, 4096, 16384, 65536, 262144, u64::MAX];

/// Upper bucket bounds of a Prometheus histogram in its exposed unit, ending at
/// `f64::INFINITY`. Observations are integers of `1 / scale` exposed units.
pub(super) struct Buckets<const N: usize> {
    bounds: [f64; N],
    scale: f64,
}

pub(super) const REQUEST_SECONDS: Buckets<21> = Buckets {
    bounds: [
        0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 40.0, 80.0,
        160.0, 320.0, 640.0, 1280.0, 2560.0, f64::INFINITY,
    ],
    scale: 1e9,
};

pub(super) const TOKEN_SECONDS: Buckets<19> = Buckets {
    bounds: [
        0.001, 0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.075, 0.1, 0.15, 0.2,
        0.3, 0.5, 1.0, 2.5, f64::INFINITY,
    ],
    scale: 1e9,
};

pub(super) const TOKEN_COUNTS: Buckets<21> = Buckets {
    bounds: [
        1.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0, 2048.0, 4096.0, 8192.0, 16384.0,
        32768.0, 65536.0, 131072.0, 262144.0, 524288.0, 1048576.0, 2097152.0, f64::INFINITY,
    ],
    scale: 1.0,
};

/// vLLM's preemption-count bounds with a leading zero bound, so never-preempted
/// requests stay separate from requests preempted once.
pub(super) const PREEMPTION_COUNTS: Buckets<9> = Buckets {
    bounds: [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 20.0, f64::INFINITY],
    scale: 1.0,
};

/// vLLM's bounds for the `n` request parameter.
pub(super) const CHOICE_COUNTS: Buckets<6> = Buckets {
    bounds: [1.0, 2.0, 5.0, 10.0, 20.0, f64::INFINITY],
    scale: 1.0,
};

/// Fixed-bucket Prometheus histogram: per-bucket observations and the sum of the
/// observed values, both on the exposed unit's integer grid.
pub(super) struct Histogram<const N: usize> {
    counts: [AtomicU64; N],
    sum: AtomicU64,
}

impl<const N: usize> Default for Histogram<N> {
    fn default() -> Self {
        Self {
            counts: std::array::from_fn(|_| AtomicU64::new(0)),
            sum: AtomicU64::new(0),
        }
    }
}

impl<const N: usize> Histogram<N> {
    pub(super) fn observe(&self, buckets: &Buckets<N>, value: u64) {
        // Division is correctly rounded, so an integer grid point lands exactly on
        // a bound written as the same decimal.
        let exposed = value as f64 / buckets.scale;
        let index = buckets
            .bounds
            .iter()
            .position(|bound| exposed <= *bound)
            .unwrap_or(N - 1);
        self.counts[index].fetch_add(1, Ordering::Relaxed);
        self.sum.fetch_add(value, Ordering::Relaxed);
    }

    /// Adds the observations of `other`, which shares this histogram's buckets.
    fn absorb(&self, other: &Self) {
        for (count, added) in self.counts.iter().zip(&other.counts) {
            let added = added.load(Ordering::Relaxed);
            if added != 0 {
                count.fetch_add(added, Ordering::Relaxed);
            }
        }
        self.sum
            .fetch_add(other.sum.load(Ordering::Relaxed), Ordering::Relaxed);
    }

    pub(super) fn render(&self, text: &mut String, name: &str, help: &str, buckets: &Buckets<N>) {
        let _ = writeln!(
            text,
            "# HELP flare_{name} {help}\n# TYPE flare_{name} histogram"
        );
        let mut cumulative = 0;
        for (index, bound) in buckets.bounds.iter().enumerate() {
            cumulative += self.counts[index].load(Ordering::Relaxed);
            let bound = if bound.is_infinite() {
                "+Inf".to_string()
            } else {
                format!("{bound}")
            };
            let _ = writeln!(
                text,
                "flare_{name}_bucket{{le=\"{bound}\"}} {cumulative}"
            );
        }
        let _ = writeln!(
            text,
            "flare_{name}_sum {}",
            self.sum.load(Ordering::Relaxed) as f64 / buckets.scale
        );
        let _ = writeln!(text, "flare_{name}_count {cumulative}");
    }
}

/// Request lifecycle instants on the `observation::monotonic_ns` clock, kept across preemption.
#[derive(Clone, Copy, Debug, Default)]
pub struct RequestTimes {
    pub first_scheduled_ns: Option<u64>,
    pub first_token_ns: Option<u64>,
    pub last_token_ns: u64,
}

/// Values a request accumulates for the completion histograms. The record moves
/// with the request through preemption and readmission and is observed once, by
/// [`Metrics::request_completed`], only if the request completes successfully.
#[derive(Default)]
pub(super) struct RequestRecord {
    pub times: RequestTimes,
    /// Output token limit at first admission, including tokens allowed after a
    /// reasoning budget.
    pub max_tokens: u32,
    /// Times the request was preempted and parked for readmission.
    pub preemptions: u32,
    /// Intervals between successive model steps that committed generated tokens
    /// for the request, merged into the server histogram on completion.
    inter_token: Histogram<19>,
}

impl RequestRecord {
    /// Records a model step that committed at least one generated token for the
    /// request at `now_ns`: the first stamps the first token, each later one adds
    /// one inter-token interval, however many tokens the step committed.
    pub(super) fn tokens_committed(&mut self, now_ns: u64) {
        if self.times.first_token_ns.is_some() {
            self.inter_token.observe(
                &TOKEN_SECONDS,
                now_ns.saturating_sub(self.times.last_token_ns),
            );
        } else {
            self.times.first_token_ns = Some(now_ns);
        }
        self.times.last_token_ns = now_ns;
    }
}

/// Token counts and termination of one successfully completed request.
pub(super) struct CompletedRequest {
    pub prompt_tokens: usize,
    /// Prompt tokens supplied by GPU or host prefix reuse at first admission.
    pub reused_prompt_tokens: u64,
    pub generated_tokens: u32,
    /// The request ended at its output token limit, not at EOS or a stop.
    pub output_limit: bool,
}

/// Queue limits that reject a generation request before the model scheduler
/// holds it; each is one `reason` of `flare_admission_rejections_total`.
#[derive(Clone, Copy)]
pub(super) enum AdmissionLimit {
    /// HTTP admission slots, one per generated choice, are all reserved.
    HttpSlots,
    /// Runtime generation capacity is fully reserved.
    GenerationCapacity,
    /// The channel into the model worker is full.
    RequestQueue,
}

#[derive(Default)]
pub(super) struct Metrics {
    pub scheduler_trace: scheduler::SchedulerMetrics,
    pub prefill_plot: std::sync::OnceLock<Box<super::dashboard::PrefillPlot>>,
    pub history_drafts: bool,
    total_pages: u64,
    page_tokens: u64,
    decode_weight_bytes: u64,
    pub engram: Option<std::sync::Arc<crate::engram::Stats>>,
    pub persistent_worker: Option<crate::execution::PersistentWorkerReader>,
    prefill_tokens: AtomicU64,
    generated_tokens: AtomicU64,
    accepted_drafts: AtomicU64,
    draft_rounds: AtomicU64,
    verification_drafts: AtomicU64,
    verification_rounds: AtomicU64,
    pub admitted: AtomicU64,
    pub http_requests: [AtomicU64; 5],
    pub completed: AtomicU64,
    request_e2e: Histogram<21>,
    request_choices: Histogram<6>,
    request_max_choice_generated_tokens: Histogram<21>,
    request_queue: Histogram<21>,
    request_prefill: Histogram<21>,
    request_decode: Histogram<21>,
    request_inference: Histogram<21>,
    time_to_first_token: Histogram<21>,
    time_per_output_token: Histogram<19>,
    inter_token_latency: Histogram<19>,
    request_prompt_tokens: Histogram<21>,
    request_prefill_computed_tokens: Histogram<21>,
    request_generated_tokens: Histogram<21>,
    request_max_tokens: Histogram<21>,
    request_preemptions: Histogram<9>,
    model_step_tokens: Histogram<21>,
    output_limited: AtomicU64,
    admission_rejections: [AtomicU64; 3],
    pub reasoning_budget_cuts: AtomicU64,
    pub cancelled: AtomicU64,
    pub failed: AtomicU64,
    replay_gpu_ns: AtomicU64,
    replay_readiness_wait_ns: AtomicU64,
    replay_readiness_samples: AtomicU64,
    launches: [AtomicU64; 9],
    sampling_launches: [AtomicU64; 5],
    speculative: [Vec<RoundMetrics>; crate::execution::BATCH_CAPACITIES.len()],
    draft_sources: Vec<[[AtomicU64; 2]; 2]>,
    mixed_grammar_decode_steps: AtomicU64,
    constrained_max_inflight: AtomicU64,
    cache_lookups: AtomicU64,
    cache_hits: AtomicU64,
    cache_lookup_tokens: AtomicU64,
    cache_misses: AtomicU64,
    reused_tokens: AtomicU64,
    snapshot_publications: AtomicU64,
    snapshot_evictions: AtomicU64,
    preemptions: AtomicU64,
    message_checkpoints: AtomicU64,
    prompt_checkpoints: AtomicU64,
    checkpoint_captures: [AtomicU64; 3],
    checkpoint_skips: [AtomicU64; 3],
    checkpoint_extra_work_ns: AtomicU64,
    checkpoint_anchor_guards: AtomicU64,
    pub(super) copyout_headroom_deferrals: AtomicU64,
    active_requests: AtomicU64,
    free_slots: AtomicU64,
    retiring_slots: AtomicU64,
    free_pages: AtomicU64,
    free_snapshots: AtomicU64,
    snapshot_capacity: AtomicU64,
    snapshot_backing_pages: AtomicU64,
    cached_checkpoints: AtomicU64,
    cached_pages: AtomicU64,
    request_pages: AtomicU64,
    reserved_pages: AtomicU64,
    pub pending: AtomicU64,
    pub parked: AtomicU64,
    host_lookups: AtomicU64,
    host_hits: AtomicU64,
    host_reused_tokens: AtomicU64,
    host_stored: AtomicU64,
    host_row_refills: AtomicU64,
    host_retirement: [AtomicU64; 4],
    host_retirement_buckets: [AtomicU64; 8],
    host_retirement_pinned: AtomicU64,
    host_restores_by_tier: [AtomicU64; 3],
    host_lookup_outcomes: [AtomicU64; 5],
    host_store_reasons: [AtomicU64; 6],
    pub(super) host_retry_success: AtomicU64,
    pub(super) host_retry_abandoned: [AtomicU64; 6],
    host_cost_sums: [AtomicU64; 3],
    host_missing_tokens: [AtomicU64; 8],
    host_transfer_ns: [AtomicU64; 8],
    host_prefill_ns: [AtomicU64; 8],
    host_store_skipped: AtomicU64,
    host_store_failed: AtomicU64,
    host_held: [AtomicU64; 2],
    host_expired: [AtomicU64; 2],
    host_rows_thinned: [AtomicU64; 2],
    host_packed_records: [AtomicU64; 2],
    host_per_rank_records: [AtomicU64; 2],
    host_abandoned_stores: AtomicU64,
    host_root_records: [[AtomicU64; flare_selene::RootReason::COUNT]; 2],
    host_root_pages: [[AtomicU64; flare_selene::RootReason::COUNT]; 2],
    host_deeper_link_records: [AtomicU64; 2],
    host_deeper_link_pages: [AtomicU64; 2],
    host_slots: [AtomicU64; 3],
    host_dropped: [AtomicU64; 8],
    decode: std::sync::Mutex<flare_selene::codec_copy::DecodeStats>,
    codec_state: std::sync::OnceLock<crate::offload::KvCompression>,
    host_refusal_drops: [AtomicU64; 5],
    pub(super) host_reoffer_calls: AtomicU64,
    pub(super) host_reoffer_present: AtomicU64,
    host_parked: AtomicU64,
    host_fetched: AtomicU64,
    host_fetch_failed: AtomicU64,
    host_bytes_out: AtomicU64,
    host_bytes_in: AtomicU64,
    host_outbound_in_flight: AtomicU64,
    host_inbound_in_flight: AtomicU64,
    host_memory_records: AtomicU64,
    host_memory_bytes: AtomicU64,
    host_disk_records: AtomicU64,
    host_disk_bytes: AtomicU64,
    host_outbound_rate: AtomicU64,
    host_inbound_rate: AtomicU64,
    host_inbound_waiting: AtomicU64,
    learned_draft_steps: AtomicU64,
    elastic_enabled: AtomicBool,
    elastic_expert_slots: AtomicU64,
    elastic_kv_bands_active: AtomicU64,
    elastic_transitions: [AtomicU64; 2],
    elastic_goodput_target_slots: AtomicU64,
    elastic_relocated_kv_pages: AtomicU64,
}

impl Metrics {
    pub fn new(total_pages: u32, page_tokens: usize, decode_weight_bytes: u64, token_capacity: usize) -> Self {
        Self {
            total_pages: total_pages as u64,
            page_tokens: page_tokens as u64,
            decode_weight_bytes,
            speculative: std::array::from_fn(|_| (0..token_capacity).map(|_| RoundMetrics::default()).collect()),
            draft_sources: (0..token_capacity.saturating_sub(1)).map(|_| Default::default()).collect(),
            ..Self::default()
        }
    }

    pub(super) fn elastic_state(
        &self,
        active_slots: u32,
        kv_bands_active: usize,
        goodput_target_slots: u32,
    ) {
        self.elastic_enabled.store(true, Ordering::Relaxed);
        self.elastic_expert_slots
            .store(u64::from(active_slots), Ordering::Relaxed);
        self.elastic_kv_bands_active
            .store(kv_bands_active as u64, Ordering::Relaxed);
        self.elastic_goodput_target_slots
            .store(u64::from(goodput_target_slots), Ordering::Relaxed);
    }

    pub(super) fn elastic_transition(&self, shrink: bool) {
        self.elastic_enabled.store(true, Ordering::Relaxed);
        self.elastic_transitions[usize::from(!shrink)].fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn elastic_relocated_kv_pages(&self, count: u64) {
        if count != 0 {
            self.elastic_enabled.store(true, Ordering::Relaxed);
            self.elastic_relocated_kv_pages
                .fetch_add(count, Ordering::Relaxed);
        }
    }

    pub fn progress(&self, prefill: u64, generated: usize, accepted: u64, rounds: u64,
        verification_drafts: u64, verification_rounds: u64) {
        for (counter, value) in [
            (&self.prefill_tokens, prefill),
            (&self.generated_tokens, generated as u64),
            (&self.accepted_drafts, accepted),
            (&self.draft_rounds, rounds),
            (&self.verification_drafts, verification_drafts),
            (&self.verification_rounds, verification_rounds),
        ] {
            if value != 0 {
                counter.fetch_add(value, Ordering::Relaxed);
            }
        }
    }

    /// Records one successfully completed generation in the completion counter and
    /// the per-request histograms, so the two cannot diverge.
    pub(super) fn request_completed(
        &self,
        arrival_ns: u64,
        record: &RequestRecord,
        completed: CompletedRequest,
    ) {
        let CompletedRequest {
            prompt_tokens,
            reused_prompt_tokens,
            generated_tokens,
            output_limit,
        } = completed;
        let times = record.times;
        self.completed.fetch_add(1, Ordering::Relaxed);
        if output_limit {
            self.output_limited.fetch_add(1, Ordering::Relaxed);
        }
        self.request_prompt_tokens
            .observe(&TOKEN_COUNTS, prompt_tokens as u64);
        self.request_prefill_computed_tokens.observe(
            &TOKEN_COUNTS,
            (prompt_tokens as u64).saturating_sub(reused_prompt_tokens),
        );
        self.request_generated_tokens
            .observe(&TOKEN_COUNTS, u64::from(generated_tokens));
        if record.max_tokens > 0 {
            self.request_max_tokens
                .observe(&TOKEN_COUNTS, u64::from(record.max_tokens));
        }
        self.request_preemptions
            .observe(&PREEMPTION_COUNTS, u64::from(record.preemptions));
        self.inter_token_latency.absorb(&record.inter_token);
        if let Some(first) = times.first_token_ns {
            self.time_to_first_token
                .observe(&REQUEST_SECONDS, first.saturating_sub(arrival_ns));
        }
        if let Some(scheduled) = times.first_scheduled_ns {
            self.request_queue
                .observe(&REQUEST_SECONDS, scheduled.saturating_sub(arrival_ns));
            if let Some(first) = times.first_token_ns {
                self.request_prefill
                    .observe(&REQUEST_SECONDS, first.saturating_sub(scheduled));
                self.request_inference.observe(
                    &REQUEST_SECONDS,
                    times.last_token_ns.saturating_sub(scheduled),
                );
            }
        }
        if let Some(first) = times.first_token_ns
            && generated_tokens > 1
        {
            let decode = times.last_token_ns.saturating_sub(first);
            self.request_decode.observe(&REQUEST_SECONDS, decode);
            self.time_per_output_token.observe(
                &TOKEN_SECONDS,
                decode / u64::from(generated_tokens - 1),
            );
        }
    }

    /// Records one successful HTTP generation response delivered `elapsed_ns`
    /// after admission. `generated` holds each choice's generated-token count in
    /// response order, `choices` consecutive choices per prompt.
    pub(super) fn response_completed(&self, elapsed_ns: u64, choices: usize, generated: &[u32]) {
        self.request_e2e.observe(&REQUEST_SECONDS, elapsed_ns);
        for prompt in generated.chunks(choices) {
            self.request_choices
                .observe(&CHOICE_COUNTS, choices as u64);
            self.request_max_choice_generated_tokens.observe(
                &TOKEN_COUNTS,
                u64::from(prompt.iter().copied().max().unwrap_or(0)),
            );
        }
    }

    pub fn persistent_worker_snapshot(&self) -> Option<crate::execution::PersistentWorkerSnapshot> {
        self.persistent_worker
            .as_ref()
            .map(crate::execution::PersistentWorkerReader::snapshot)
    }

    pub fn snapshot(&self, learned_drafter: bool) -> Snapshot {
        let mut snapshot = Snapshot {
            draft_steps: if learned_drafter { self.learned_draft_steps.load(Ordering::Relaxed) } else { 0 },
            prefill_tokens: self.prefill_tokens.load(Ordering::Relaxed),
            generated_tokens: self.generated_tokens.load(Ordering::Relaxed),
            accepted_drafts: self.accepted_drafts.load(Ordering::Relaxed),
            draft_rounds: self.draft_rounds.load(Ordering::Relaxed),
            verification_drafts: self.verification_drafts.load(Ordering::Relaxed),
            verification_rounds: self.verification_rounds.load(Ordering::Relaxed),
            active: self.active_requests.load(Ordering::Relaxed),
            pending: self.pending.load(Ordering::Relaxed),
            completed: self.completed.load(Ordering::Relaxed),
            reasoning_budget_cuts: self.reasoning_budget_cuts.load(Ordering::Relaxed),
            failed: self.failed.load(Ordering::Relaxed),
            replay_gpu_ns: self.replay_gpu_ns.load(Ordering::Relaxed),
            replay_readiness_wait_ns: self.replay_readiness_wait_ns.load(Ordering::Relaxed),
            replay_readiness_samples: self.replay_readiness_samples.load(Ordering::Relaxed),
            reused_tokens: self.reused_tokens.load(Ordering::Relaxed),
            cached_pages: self.cached_pages.load(Ordering::Relaxed),
            free_pages: self.free_pages.load(Ordering::Relaxed),
            total_pages: self.total_pages,
            page_tokens: self.page_tokens,
            host_hits: self.host_hits.load(Ordering::Relaxed),
            host_reused_tokens: self.host_reused_tokens.load(Ordering::Relaxed),
            host_memory_records: self.host_memory_records.load(Ordering::Relaxed),
            host_disk_records: self.host_disk_records.load(Ordering::Relaxed),
            host_bytes_out: self.host_bytes_out.load(Ordering::Relaxed),
            host_bytes_in: self.host_bytes_in.load(Ordering::Relaxed),
            decode_weight_bytes: self.decode_weight_bytes,
            ..Snapshot::default()
        };
        for widths in &self.speculative {
            for counts in widths {
                let rounds = counts.rounds.load(Ordering::Relaxed);
                snapshot.verify_steps += rounds;
            }
        }
        snapshot
    }

    pub fn replay_completed(&self, completed_at_ns: u64, timing: crate::execution::ExecutionTiming, prefill: u64) {
        let raw = timing.gpu_ns.into_iter().flatten().max().unwrap_or(0);
        self.replay_gpu_ns.fetch_add(raw, Ordering::Relaxed);
        if prefill > 0 && self.scheduler_trace.is_enabled() && let Some(plot) = self.prefill_plot.get() {
            plot.record(completed_at_ns, raw, prefill);
        }
        if let Some(intervals) = timing.readiness {
            self.replay_readiness_wait_ns.fetch_add(intervals.wait_ns(), Ordering::Relaxed);
            self.replay_readiness_samples.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Records one completed text-model step that computed `tokens` prompt tokens
    /// and committed generated tokens in total.
    pub(super) fn model_step(&self, tokens: u64) {
        self.model_step_tokens.observe(&TOKEN_COUNTS, tokens);
    }

    pub(super) fn admission_rejected(&self, limit: AdmissionLimit) {
        self.admission_rejections[limit as usize].fetch_add(1, Ordering::Relaxed);
    }

    pub fn launched(&self, kind: GraphKind) {
        let index = match kind {
            GraphKind::Init => 0,
            GraphKind::Restore => 1,
            GraphKind::Resume => 2,
            GraphKind::Prefill | GraphKind::TerminalPrefill | GraphKind::ScoredPrefill => 3,
            GraphKind::Decode => 4,
            GraphKind::Vision => 5,
            GraphKind::Snapshot => 6,
            GraphKind::Speculative => 7,
            GraphKind::Mixed => 8,
        };
        self.launches[index].fetch_add(1, Ordering::Relaxed);
        let sampling_index = match kind {
            GraphKind::Prefill | GraphKind::TerminalPrefill | GraphKind::ScoredPrefill => 0,
            GraphKind::Decode => 1,
            GraphKind::Resume => 2,
            GraphKind::Speculative => 3,
            GraphKind::Mixed => 4,
            _ => return,
        };
        self.sampling_launches[sampling_index].fetch_add(1, Ordering::Relaxed);
    }

    pub fn speculative_completed(
        &self,
        batch: usize,
        width: usize,
        drafts: usize,
        elapsed_ns: u64,
        records: &[CompletionRecord],
    ) {
        self.learned_draft_steps.fetch_add(drafts as u64, Ordering::Relaxed);
        let Some(index) = crate::execution::batch_capacity_index(batch) else { return; };
        let counters = &self.speculative[index][width - 1];
        counters.rounds.fetch_add(1, Ordering::Relaxed);
        counters.gpu_ns.fetch_add(elapsed_ns, Ordering::Relaxed);
        for record in records.iter().filter(|r| r.status != 0) {
            let Some(v) = record.vector.as_ref() else {
                continue;
            };
            counters
                .emitted
                .fetch_add(v.emitted_count as u64, Ordering::Relaxed);
            counters
                .offered
                .fetch_add(v.offered_drafts as u64, Ordering::Relaxed);
            counters
                .accepted
                .fetch_add(v.accepted_drafts as u64, Ordering::Relaxed);
            for depth in 0..v.offered_drafts as usize {
                let source = usize::from(depth < crate::scheduler::speculation::COPY_DRAFT_CAPACITY
                    && v.copy_offered_mask & (1i64 << depth) != 0);
                self.draft_sources[depth][source][0].fetch_add(1, Ordering::Relaxed);
                if depth < v.accepted_drafts as usize {
                    self.draft_sources[depth][source][1].fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    }

    pub fn constrained_submission(&self, outstanding: usize, mixed_decode: bool) {
        self.constrained_max_inflight
            .fetch_max(outstanding as u64, Ordering::Relaxed);
        if mixed_decode {
            self.mixed_grammar_decode_steps
                .fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn scheduler(&self, stats: SchedulerStats) {
        if stats.host_lookups != 0 || stats.host_hits != 0 {
            for (target, value) in [
                (&self.host_lookups, stats.host_lookups),
                (&self.host_hits, stats.host_hits),
                (&self.host_reused_tokens, stats.host_reused_tokens),
                (&self.host_inbound_waiting, stats.inbound_waiting as u64),
            ] {
                target.store(value, Ordering::Relaxed);
            }
        }
        for (target, value) in [
            (&self.cache_lookups, stats.cache_lookups),
            (&self.cache_hits, stats.cache_hits),
            (&self.cache_lookup_tokens, stats.cache_lookup_tokens),
            (&self.cache_misses, stats.cache_lookups - stats.cache_hits),
            (&self.reused_tokens, stats.reused_tokens),
            (&self.snapshot_publications, stats.snapshot_publications),
            (&self.snapshot_evictions, stats.snapshot_evictions),
            (&self.preemptions, stats.preemptions),
            (&self.message_checkpoints, stats.message_checkpoints),
            (&self.prompt_checkpoints, stats.prompt_checkpoints),
            (&self.checkpoint_captures[0], stats.checkpoint_anchor_captures),
            (&self.checkpoint_captures[1], stats.checkpoint_message_captures),
            (&self.checkpoint_captures[2], stats.checkpoint_endpoint_captures),
            (&self.checkpoint_skips[0], stats.checkpoint_skip_unknown_cost),
            (&self.checkpoint_skips[1], stats.checkpoint_skip_work_budget),
            (&self.checkpoint_skips[2], stats.checkpoint_skip_storage),
            (&self.checkpoint_extra_work_ns, stats.checkpoint_extra_work_ns),
            (&self.checkpoint_anchor_guards, stats.checkpoint_anchor_guards as u64),
            (&self.active_requests, stats.active_requests as u64),
            (&self.free_slots, stats.free_slots as u64),
            (&self.retiring_slots, stats.retiring_slots as u64),
            (&self.free_pages, stats.free_pages as u64),
            (&self.free_snapshots, stats.free_snapshots as u64),
            (&self.snapshot_capacity, stats.snapshot_capacity as u64),
            (
                &self.snapshot_backing_pages,
                stats.snapshot_backing_pages as u64,
            ),
            (&self.cached_checkpoints, stats.cached_checkpoints as u64),
            (&self.cached_pages, stats.cached_pages as u64),
            (&self.request_pages, stats.request_pages as u64),
            (&self.reserved_pages, stats.reserved_pages as u64),
        ] {
            target.store(value, Ordering::Relaxed);
        }
    }

    pub(super) fn host_lookup_outcome(&self, outcome: crate::offload::LookupOutcome) {
        self.host_lookup_outcomes[outcome as usize].fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn host_store_outcome(&self, outcome: flare_selene::StoreOutcome) {
        use flare_selene::StoreOutcome;
        let reason = match outcome {
            StoreOutcome::Queued => return,
            StoreOutcome::Present => 0,
            StoreOutcome::Retry(reason) => reason as usize + 1,
            StoreOutcome::Oversize => 5,
        };
        self.host_store_reasons[reason].fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn host_lookup_cost(&self, hit: &flare_selene::HostHit, rate: f64) {
        let missing = hit.consumed_tokens - hit.resident_tokens;
        for (index, (buckets, value, limits)) in [
            (&self.host_missing_tokens, missing, HOST_TOKEN_BUCKETS),
            (
                &self.host_transfer_ns,
                (hit.estimated_seconds * 1e9) as u64,
                HOST_TIME_BUCKETS,
            ),
            (
                &self.host_prefill_ns,
                (missing as f64 / rate.max(1.0) * 1e9) as u64,
                HOST_TIME_BUCKETS,
            ),
        ]
        .into_iter()
        .enumerate()
        {
            self.host_cost_sums[index].fetch_add(value, Ordering::Relaxed);
            let bucket = limits.iter().position(|limit| value <= *limit).unwrap();
            buckets[bucket].fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(super) fn codec_placement(&self, placement: crate::offload::KvCompression) {
        let _ = self.codec_state.set(placement);
    }

    /// Host prefix store counters and gauges, written from the model thread.
    /// Lookups, hits, and reused tokens come from the scheduler, which applies
    /// the fetch policy.
    pub fn store(&self, stats: StoreStats) {
        if self.codec_state.get().is_some_and(|placement| *placement != crate::offload::KvCompression::Off) {
            *self.decode.lock().unwrap() = stats.decode;
        }
        for (gauge, value) in self
            .host_retirement_buckets
            .iter()
            .zip(stats.retirement_latency_buckets)
        {
            gauge.store(value, Ordering::Relaxed);
        }
        self.host_retirement_pinned
            .store(stats.retirement_pinned_bytes, Ordering::Relaxed);
        for (gauge, count) in self
            .host_restores_by_tier
            .iter()
            .zip(stats.restores_by_tier)
        {
            gauge.store(count, Ordering::Relaxed);
        }
        for (gauge, value) in self.host_retirement.iter().zip([
            stats.retirement_paths,
            stats.retirement_max_depth,
            stats.retirement_ns,
            stats.retirement_max_ns,
        ]) {
            gauge.store(value, Ordering::Relaxed);
        }
        for (counter, value) in self
            .host_held
            .iter()
            .chain(&self.host_refusal_drops)
            .chain(&self.host_dropped)
            .chain(&self.host_expired)
            .chain(&self.host_rows_thinned)
            .chain(&self.host_packed_records)
            .chain(&self.host_per_rank_records)
            .zip(
                stats
                    .held
                    .into_iter()
                    .chain(stats.refusal_drops)
                    .chain(stats.dropped)
                    .chain(stats.expired)
                    .chain(stats.rows_thinned)
                    .chain(stats.packed_records)
                    .chain(stats.per_rank_records),
            )
        {
            counter.store(value, Ordering::Relaxed);
        }
        for tier in 0..stats.root_records.len() {
            self.host_deeper_link_records[tier]
                .store(stats.deeper_link_records[tier], Ordering::Relaxed);
            self.host_deeper_link_pages[tier]
                .store(stats.deeper_link_pages[tier], Ordering::Relaxed);
            for reason in 0..flare_selene::RootReason::COUNT {
                self.host_root_records[tier][reason]
                    .store(stats.root_records[tier][reason], Ordering::Relaxed);
                self.host_root_pages[tier][reason]
                    .store(stats.root_pages[tier][reason], Ordering::Relaxed);
            }
        }
        for (target, value) in [
            (&self.host_stored, stats.stored),
            (&self.host_abandoned_stores, stats.abandoned_stores),
            (&self.host_row_refills, stats.row_refills),
            (&self.host_store_skipped, stats.store_skipped),
            (&self.host_store_failed, stats.store_failed),
            (&self.host_parked, stats.parked_records as u64),
            (&self.host_fetched, stats.fetched),
            (&self.host_fetch_failed, stats.fetch_failed),
            (&self.host_bytes_out, stats.bytes_out),
            (&self.host_bytes_in, stats.bytes_in),
            (
                &self.host_outbound_in_flight,
                stats.outbound_in_flight as u64,
            ),
            (&self.host_inbound_in_flight, stats.inbound_in_flight as u64),
            (&self.host_memory_records, stats.memory_records as u64),
            (&self.host_slots[0], stats.slots_used as u64),
            (&self.host_slots[1], stats.slots_total as u64),
            (&self.host_slots[2], stats.intake_slots as u64),
            (&self.host_memory_bytes, stats.memory_bytes),
            (&self.host_disk_records, stats.disk_records as u64),
            (&self.host_disk_bytes, stats.disk_bytes),
            (
                &self.host_outbound_rate,
                stats.outbound_rate.max(0.0) as u64,
            ),
            (&self.host_inbound_rate, stats.inbound_rate.max(0.0) as u64),
        ] {
            target.store(value, Ordering::Relaxed);
        }
    }

    pub fn render(&self) -> String {
        let mut text = String::with_capacity(4096);
        use crate::offload::KvCompression;
        let placement = self.codec_state.get().copied().unwrap_or_default();
        if placement != KvCompression::Off {
            let _ = writeln!(text, "# HELP flare_kv_codec_active Active lossless KV checkpoint codec placement.");
            let _ = writeln!(text, "# TYPE flare_kv_codec_active gauge");
            let _ = writeln!(text, "flare_kv_codec_active{{placement=\"{placement}\"}} 1");
            let stats = *self.decode.lock().unwrap();
            for (name, help, value) in [
                (
                    "original_bytes_total",
                    "Logical uncompressed KV checkpoint bytes processed by the codec.",
                    stats.original_bytes,
                ),
                (
                    "stored_bytes_total",
                    "Compressed or literal stored KV checkpoint bytes processed by the codec.",
                    stats.stored_bytes,
                ),
                (
                    "failed_windows_total",
                    "KV checkpoint codec windows that failed encode or decode.",
                    stats.failed_windows,
                ),
                (
                    "transform_nanoseconds_total",
                    "Cumulative time spent in KV checkpoint codec transforms and coding.",
                    stats.transform_ns,
                ),
            ] {
                let _ = writeln!(text, "# HELP flare_kv_codec_{name} {help}");
                let _ = writeln!(text, "# TYPE flare_kv_codec_{name} counter");
                let _ = writeln!(text, "flare_kv_codec_{name}{{placement=\"{placement}\"}} {value}");
            }
            let _ = writeln!(
                text,
                "# HELP flare_kv_codec_verification_failures_total CRC-32/IEEE verification failures during KV checkpoint decode."
            );
            let _ = writeln!(text, "# TYPE flare_kv_codec_verification_failures_total counter");
            for (stage, value) in [("stored", stats.stored_failures), ("original", stats.original_failures)] {
                let _ = writeln!(text, "flare_kv_codec_verification_failures_total{{stage=\"{stage}\"}} {value}");
            }
        }
        for (tier, count) in ["gpu", "dram", "nvme"]
            .iter()
            .zip(&self.host_restores_by_tier)
        {
            let _ = writeln!(
                text,
                "flare_host_cache_restores_total{{tier=\"{tier}\"}} {}",
                count.load(Ordering::Relaxed)
            );
        }
        let _ = writeln!(text, "# TYPE flare_host_cache_retirement_seconds histogram");
        for (ms, count) in flare_selene::RETIREMENT_LATENCY_MS
            .iter()
            .zip(&self.host_retirement_buckets)
        {
            let _ = writeln!(
                text,
                "flare_host_cache_retirement_seconds_bucket{{le=\"{}\"}} {}",
                *ms as f64 / 1000.0,
                count.load(Ordering::Relaxed)
            );
        }
        let [paths, max_depth, elapsed_ns, max_ns] = self
            .host_retirement
            .each_ref()
            .map(|value| value.load(Ordering::Relaxed));
        let _ = writeln!(
            text,
            "flare_host_cache_retirement_seconds_bucket{{le=\"+Inf\"}} {paths}"
        );
        let _ = writeln!(text, "flare_host_cache_retirement_seconds_count {paths}");
        let _ = writeln!(
            text,
            "flare_host_cache_retirement_seconds_sum {}",
            elapsed_ns as f64 / 1e9
        );
        let _ = writeln!(
            text,
            "flare_host_cache_retirement_pinned_bytes {}",
            self.host_retirement_pinned.load(Ordering::Relaxed)
        );
        for (name, value) in [
            ("paths_total", paths),
            ("max_depth", max_depth),
            ("nanoseconds_total", elapsed_ns),
            ("max_nanoseconds", max_ns),
        ] {
            let _ = writeln!(text, "flare_host_cache_retirement_{name} {value}");
        }
        text.push_str("# HELP flare_host_cache_held_total Records held because the next tier could not accept them.\n# TYPE flare_host_cache_held_total counter\n# HELP flare_host_cache_dropped_total Host records dropped at the local end, through oversize or I/O errors, or by a refused pool put.\n# TYPE flare_host_cache_dropped_total counter\n");
        text.push_str("# TYPE flare_host_cache_pool_refusal_drops_total counter\n");
        for (reason, count) in ["invalid", "unlinked", "oversize", "budget", "inflight"]
            .iter()
            .zip(&self.host_refusal_drops)
        {
            let _ = writeln!(
                text,
                "flare_host_cache_pool_refusal_drops_total{{reason=\"{reason}\"}} {}",
                count.load(Ordering::Relaxed)
            );
        }
        text.push_str("# TYPE flare_host_cache_expired_total counter\n");
        text.push_str("# HELP flare_host_cache_rows_thinned_total Rows eagerly dropped after a child commits.\n# TYPE flare_host_cache_rows_thinned_total counter\n");
        text.push_str("# HELP flare_host_cache_packed_records_total Records stored with identical rank bytes packed once.\n# TYPE flare_host_cache_packed_records_total counter\n# HELP flare_host_cache_per_rank_records_total Records stored with separate rank bytes.\n# TYPE flare_host_cache_per_rank_records_total counter\n# HELP flare_host_cache_abandoned_stores_total Stores abandoned after later rank bytes differed.\n# TYPE flare_host_cache_abandoned_stores_total counter\n");
        let _ = writeln!(
            text,
            "flare_host_cache_abandoned_stores_total {}",
            self.host_abandoned_stores.load(Ordering::Relaxed)
        );
        text.push_str("# HELP flare_host_cache_root_records_total Records copied as roots.\n# TYPE flare_host_cache_root_records_total counter\n");
        text.push_str("# HELP flare_host_cache_root_pages_total Pages copied in root records.\n# TYPE flare_host_cache_root_pages_total counter\n");
        text.push_str("# HELP flare_host_cache_deeper_link_records_total Records linked under a later offered ancestor.\n# TYPE flare_host_cache_deeper_link_records_total counter\n");
        text.push_str("# HELP flare_host_cache_deeper_link_pages_total Pages copied in records linked under a later offered ancestor.\n# TYPE flare_host_cache_deeper_link_pages_total counter\n");
        for (tier, name) in ["dram", "pool"].into_iter().enumerate() {
            for (metric, counters) in [
                ("deeper_link_records", &self.host_deeper_link_records),
                ("deeper_link_pages", &self.host_deeper_link_pages),
            ] {
                let _ = writeln!(
                    text,
                    "flare_host_cache_{metric}_total{{tier=\"{name}\"}} {}",
                    counters[tier].load(Ordering::Relaxed)
                );
            }
            for (reason, label) in ["first", "no_held_ancestor"].into_iter().enumerate() {
                let _ = writeln!(
                    text,
                    "flare_host_cache_root_records_total{{tier=\"{name}\",reason=\"{label}\"}} {}",
                    self.host_root_records[tier][reason].load(Ordering::Relaxed)
                );
                let _ = writeln!(
                    text,
                    "flare_host_cache_root_pages_total{{tier=\"{name}\",reason=\"{label}\"}} {}",
                    self.host_root_pages[tier][reason].load(Ordering::Relaxed)
                );
            }
        }
        for (i, tier) in ["dram", "nvme"].into_iter().enumerate() {
            for (name, counters) in [
                ("packed_records", &self.host_packed_records),
                ("per_rank_records", &self.host_per_rank_records),
            ] {
                let _ = writeln!(
                    text,
                    "flare_host_cache_{name}_total{{tier=\"{tier}\"}} {}",
                    counters[i].load(Ordering::Relaxed)
                );
            }
            let _ = writeln!(
                text,
                "flare_host_cache_rows_thinned_total{{tier=\"{tier}\"}} {}",
                self.host_rows_thinned[i].load(Ordering::Relaxed)
            );
            let _ = writeln!(
                text,
                "flare_host_cache_expired_total{{tier=\"{tier}\"}} {}",
                self.host_expired[i].load(Ordering::Relaxed)
            );
            let _ = writeln!(
                text,
                "flare_host_cache_held_total{{tier=\"{tier}\"}} {}",
                self.host_held[i].load(Ordering::Relaxed)
            );
            for (reason, index) in [
                ("end_of_chain", i * 3),
                ("oversize", i * 3 + 1),
                ("io_error", i * 3 + 2),
                ("pool_refused", 6 + i),
            ]
            {
                let _ = writeln!(
                    text,
                    "flare_host_cache_dropped_total{{tier=\"{tier}\",reason=\"{reason}\"}} {}",
                    self.host_dropped[index].load(Ordering::Relaxed)
                );
            }
        }
        for (name, label, names, counters) in [
            ("checkpoint_captures_total", "role", &["anchor", "message", "endpoint"][..], &self.checkpoint_captures[..]),
            ("checkpoint_skips_total", "reason", &["unknown_cost", "work_budget", "storage"][..], &self.checkpoint_skips[..]),
        ] {
            let _ = writeln!(text, "# TYPE flare_{name} counter");
            for (value, counter) in names.iter().zip(counters) {
                let _ = writeln!(text, "flare_{name}{{{label}=\"{value}\"}} {}", counter.load(Ordering::Relaxed));
            }
        }
        for (name, kind, counter) in [
            ("checkpoint_extra_work_nanoseconds_total", "counter", &self.checkpoint_extra_work_ns),
            ("checkpoint_anchor_reservations", "gauge", &self.checkpoint_anchor_guards),
            ("host_cache_copyout_headroom_deferrals_total", "counter", &self.copyout_headroom_deferrals),
        ] {
            let _ = writeln!(text, "# TYPE flare_{name} {kind}\nflare_{name} {}", counter.load(Ordering::Relaxed));
        }
        for (name, labels, counters) in [
            (
                "host_cache_retry_abandoned_total",
                &[
                    "inflight", "slabs", "queue", "budget", "oversize", "io_error",
                ][..],
                &self.host_retry_abandoned[..],
            ),
            (
                "host_cache_lookup_outcomes_total",
                &[
                    "no_match",
                    "cost_rejected",
                    "capacity_rejected",
                    "enqueue_rejected",
                    "admitted",
                ][..],
                &self.host_lookup_outcomes[..],
            ),
            (
                "host_cache_store_reasons_total",
                &[
                    "present", "inflight", "slabs", "queue", "budget", "oversize",
                ][..],
                &self.host_store_reasons[..],
            ),
        ] {
            text.push_str(&format!("# TYPE flare_{name} counter\n"));
            for (label, counter) in labels.iter().zip(counters) {
                text.push_str(&format!(
                    "flare_{name}{{reason=\"{label}\"}} {}\n",
                    counter.load(Ordering::Relaxed)
                ));
            }
        }
        for (index, (name, counters, limits)) in [
            (
                "host_cache_missing_tokens",
                &self.host_missing_tokens,
                HOST_TOKEN_BUCKETS,
            ),
            (
                "host_cache_estimated_transfer_ns",
                &self.host_transfer_ns,
                HOST_TIME_BUCKETS,
            ),
            (
                "host_cache_estimated_prefill_ns",
                &self.host_prefill_ns,
                HOST_TIME_BUCKETS,
            ),
        ]
        .into_iter()
        .enumerate()
        {
            text.push_str(&format!("# TYPE flare_{name} histogram\n"));
            let mut count = 0;
            for (counter, limit) in counters.iter().zip(limits) {
                count += counter.load(Ordering::Relaxed);
                let bound = if limit == u64::MAX {
                    "+Inf".to_owned()
                } else {
                    limit.to_string()
                };
                text.push_str(&format!("flare_{name}_bucket{{le=\"{bound}\"}} {count}\n"));
            }
            text.push_str(&format!("flare_{name}_count {count}\n"));
            text.push_str(&format!(
                "flare_{name}_sum {}\n",
                self.host_cost_sums[index].load(Ordering::Relaxed)
            ));
        }

        for (name, help, counts) in [
            ("execution_nanoseconds_total", "Raw execution time by scheduler selection reason, including readiness stalls and isolated host handoff.", &self.scheduler_trace.execution_ns),
            ("executions_total", "Completed physical executions by scheduler selection reason; each generation round counts once.", &self.scheduler_trace.executions),
        ] {
            let _ = writeln!(text, "# HELP flare_scheduler_{name} {help}\n# TYPE flare_scheduler_{name} counter");
            for (reason, count) in ["ordinary", "discovery", "timing_refresh", "acceptance_learning"].into_iter().zip(counts) {
                let _ = writeln!(text, "flare_scheduler_{name}{{reason=\"{reason}\"}} {}", count.load(Ordering::Relaxed));
            }
        }
        for (name, help, count) in [
            ("replay_gpu_nanoseconds_total", "Sum of maximum rank-local CUDA durations of completed graphs, including readiness waits.", &self.replay_gpu_ns),
            ("replay_readiness_wait_nanoseconds_total", "Exposed embedding readiness delay measured across ranks; includes RAM and disk delivery.", &self.replay_readiness_wait_ns),
            ("replay_readiness_samples_total", "Completed graphs with prepared readiness timing outputs.", &self.replay_readiness_samples),
        ] {
            let _ = writeln!(text, "# HELP flare_{name} {help}\n# TYPE flare_{name} counter\nflare_{name} {}",
                             count.load(Ordering::Relaxed));
        }
        let _ = writeln!(text,
            "# HELP flare_history_drafts_enabled Shared decoded history augments learned proposals.\n# TYPE flare_history_drafts_enabled gauge\nflare_history_drafts_enabled {}",
            u8::from(self.history_drafts));
        text.push_str("# HELP flare_http_requests_total HTTP generation or token-count requests by API, before request validation.\n# TYPE flare_http_requests_total counter\n");
        for (api, count) in [
            "chat",
            "completions",
            "messages",
            "responses",
            "count_tokens",
        ]
        .into_iter()
        .zip(&self.http_requests)
        {
            let _ = writeln!(
                &mut text,
                "flare_http_requests_total{{api=\"{api}\"}} {}",
                count.load(Ordering::Relaxed)
            );
        }

        if let Some(stats) = &self.engram {
            stats.render(&mut text);
        }
        if let Some(worker) = self.persistent_worker_snapshot() {
            render_persistent_worker_metrics(&mut text, &worker);
        }
        if self.elastic_enabled.load(Ordering::Relaxed) {
            let _ = writeln!(
                text,
                "# HELP flare_elastic_expert_slots Active resident routed expert slots per layer.\n\
                 # TYPE flare_elastic_expert_slots gauge\n\
                 flare_elastic_expert_slots {}\n\
                 # HELP flare_elastic_kv_bands_active Number of elastic VMM bands currently assigned to GPU KV cache.\n\
                 # TYPE flare_elastic_kv_bands_active gauge\n\
                 flare_elastic_kv_bands_active {}\n\
                 # HELP flare_elastic_transitions_total Completed elastic expert-cache transitions by direction.\n\
                 # TYPE flare_elastic_transitions_total counter\n\
                 flare_elastic_transitions_total{{dir=\"shrink\"}} {}\n\
                 flare_elastic_transitions_total{{dir=\"grow\"}} {}\n\
                 # HELP flare_elastic_goodput_target_slots Target active expert slots selected by the online goodput crossover controller.\n\
                 # TYPE flare_elastic_goodput_target_slots gauge\n\
                 flare_elastic_goodput_target_slots {}\n\
                 # HELP flare_elastic_relocated_kv_pages_total GPU KV pages relocated out of draining elastic bands via device-to-device copy without eviction or preemption.\n\
                 # TYPE flare_elastic_relocated_kv_pages_total counter\n\
                 flare_elastic_relocated_kv_pages_total {}",
                self.elastic_expert_slots.load(Ordering::Relaxed),
                self.elastic_kv_bands_active.load(Ordering::Relaxed),
                self.elastic_transitions[0].load(Ordering::Relaxed),
                self.elastic_transitions[1].load(Ordering::Relaxed),
                self.elastic_goodput_target_slots.load(Ordering::Relaxed),
                self.elastic_relocated_kv_pages.load(Ordering::Relaxed),
            );
        }
        text.push_str("# HELP flare_sampling_graph_launches_total Successful native submissions by captured sampler mode; includes consumption-only prefill.\n# TYPE flare_sampling_graph_launches_total counter\n");
        for (kind, count) in ["prefill", "decode", "resume", "speculative", "mixed"]
            .into_iter()
            .zip(&self.sampling_launches)
        {
            let _ = writeln!(
                text,
                "flare_sampling_graph_launches_total{{kind=\"{kind}\",mode=\"general\"}} {}",
                count.load(Ordering::Relaxed)
            );
        }
        for (metric, help) in [
            (
                "rounds_total",
                "Completed speculative generation programs, including terminal no-op rounds.",
            ),
            (
                "gpu_nanoseconds_total",
                "CUDA event duration of complete speculative generation programs, including proposal and verification work; excludes transport.",
            ),
            (
                "emitted_tokens_total",
                "Raw emitted tokens in completed speculative records, including lanes cancelled after submission.",
            ),
            (
                "offered_drafts_total",
                "Drafts offered in completed speculative records.",
            ),
            (
                "accepted_drafts_total",
                "Accepted draft tokens after EOS and output-budget clipping.",
            ),
        ] {
            let _ = writeln!(
                text,
                "# HELP flare_speculative_{metric} {help}\n# TYPE flare_speculative_{metric} counter"
            );
            for (batch, widths) in crate::execution::BATCH_CAPACITIES
                .into_iter()
                .zip(&self.speculative)
            {
                for (width, counts) in (1..).zip(widths) {
                    let value = match metric {
                        "rounds_total" => &counts.rounds,
                        "gpu_nanoseconds_total" => &counts.gpu_ns,
                        "emitted_tokens_total" => &counts.emitted,
                        "offered_drafts_total" => &counts.offered,
                        _ => &counts.accepted,
                    }
                    .load(Ordering::Relaxed);
                    let _ = writeln!(
                        text,
                        "flare_speculative_{metric}{{batch=\"{batch}\",width=\"{width}\"}} {value}"
                    );
                }
            }
        }
        text.push_str("# HELP flare_speculative_drafts_total Draft outcomes by one-based depth and actual proposal source; accepted counts are clipped at EOS/output budget.\n# TYPE flare_speculative_drafts_total counter\n");
        for (index, sources) in self.draft_sources.iter().enumerate() {
            let depth = index + 1;
            for (source, outcomes) in ["mtp", "copy"].into_iter().zip(sources) {
                for (outcome, count) in ["offered", "accepted"].into_iter().zip(outcomes) {
                    let value = count.load(Ordering::Relaxed);
                    let _ = writeln!(
                        text,
                        "flare_speculative_drafts_total{{depth=\"{depth}\",source=\"{source}\",outcome=\"{outcome}\"}} {value}"
                    );
                }
            }
        }
        for (name, help, value) in [
            (
                "prefill_tokens_total",
                "Prompt tokens consumed by successful completed prefill work, excluding padding and prefix reuse.",
                &self.prefill_tokens,
            ),
            (
                "generated_tokens_total",
                "Committed generated tokens, including host-forced tokens, EOS and tokens subsequently withheld by text stops.",
                &self.generated_tokens,
            ),
            (
                "accepted_draft_tokens_total",
                "Accepted draft tokens from progressing live request rounds, excluding the bonus token.",
                &self.accepted_drafts,
            ),
            (
                "draft_request_rounds_total",
                "Progressing live request rounds offering at least one draft; denominator for mean acceptance length.",
                &self.draft_rounds,
            ),
            (
                "verification_draft_tokens_total",
                "Draft positions allocated for progressing live request rounds, including rejected drafts and excluding padding.",
                &self.verification_drafts,
            ),
            (
                "verification_request_rounds_total",
                "Progressing live decode or verification request rounds, including zero-draft rounds; denominator for mean planned verification depth.",
                &self.verification_rounds,
            ),
            (
                "requests_admitted_total",
                "Requests admitted into a physical model slot.",
                &self.admitted,
            ),
            (
                "requests_completed_total",
                "Requests whose model generation completed successfully, including explicit token stops.",
                &self.completed,
            ),
            (
                "reasoning_budget_cuts_total",
                "Requests whose reasoning was closed by their hard token budget.",
                &self.reasoning_budget_cuts,
            ),
            (
                "requests_cancelled_total",
                "Queued or active model requests cancelled before completion.",
                &self.cancelled,
            ),
            (
                "requests_failed_total",
                "Model requests failed by admission, execution, grammar, or output processing.",
                &self.failed,
            ),
            (
                "requests_output_limited_total",
                "Completed requests that stopped at their output token limit; the rest of flare_requests_completed_total stopped at EOS or a stop.",
                &self.output_limited,
            ),
            (
                "mixed_grammar_decode_steps_total",
                "Successful decode submissions containing both grammar-constrained and unconstrained request lanes.",
                &self.mixed_grammar_decode_steps,
            ),
            (
                "cache_lookups_total",
                "Prefix lookups during model admission, including admissions rejected for resource pressure.",
                &self.cache_lookups,
            ),
            (
                "cache_hits_total",
                "Prefix lookups returning a GPU-ready checkpoint.",
                &self.cache_hits,
            ),
            (
                "cache_lookup_tokens_total",
                "Prompt tokens of admitted requests offered to GPU prefix lookups; flare_cache_reused_tokens_total counts the tokens found.",
                &self.cache_lookup_tokens,
            ),
            (
                "cache_reused_tokens_total",
                "Tokens covered by checkpoints returned from prefix lookups.",
                &self.reused_tokens,
            ),
            (
                "snapshot_publications_total",
                "Unique checkpoints made visible after completed GPU writes.",
                &self.snapshot_publications,
            ),
            (
                "message_checkpoints_total",
                "Exact rendered message endpoints retained after completed snapshot copies.",
                &self.message_checkpoints,
            ),
            (
                "prompt_checkpoints_total",
                "Exact prompt endpoints retained after completed snapshot copies.",
                &self.prompt_checkpoints,
            ),
            (
                "snapshot_evictions_total",
                "Checkpoints logically evicted; GPU retirement may still be pending.",
                &self.snapshot_evictions,
            ),
            (
                "preemptions_total",
                "Requests that yielded their KV pages under pressure and were readmitted.",
                &self.preemptions,
            ),
            (
                "host_cache_lookups_total",
                "Host prefix store lookups above the GPU checkpoint during admission.",
                &self.host_lookups,
            ),
            (
                "host_cache_hits_total",
                "Requests attached to a successfully restored host prefix.",
                &self.host_hits,
            ),
            (
                "host_cache_reused_tokens_total",
                "Successfully restored tokens beyond each request's admission GPU prefix.",
                &self.host_reused_tokens,
            ),
            (
                "host_cache_row_refills_total",
                "Compacted endpoints restored by complete record replacement.",
                &self.host_row_refills,
            ),
            (
                "host_cache_reoffer_calls_total",
                "Store calls for reoffered publications.",
                &self.host_reoffer_calls,
            ),
            (
                "host_cache_reoffer_present_total",
                "Reoffered publication calls answered PRESENT.",
                &self.host_reoffer_present,
            ),
            (
                "host_cache_retry_success_total",
                "Deferred publications admitted or found present after resource progress.",
                &self.host_retry_success,
            ),
            (
                "host_cache_stored_total",
                "Published checkpoints whose copy to the host store completed.",
                &self.host_stored,
            ),
            (
                "host_cache_store_skipped_total",
                "Published checkpoints the host store did not copy: already present, in flight, or no free slabs.",
                &self.host_store_skipped,
            ),
            (
                "host_cache_store_failed_total",
                "Host store copy-outs that failed after draining their transfers.",
                &self.host_store_failed,
            ),
            (
                "host_cache_fetched_total",
                "Host store chains restored into GPU pages and rows.",
                &self.host_fetched,
            ),
            (
                "host_cache_fetch_failed_total",
                "Host store restores that failed; their requests were re-admitted without the host store.",
                &self.host_fetch_failed,
            ),
            (
                "host_cache_bytes_out_total",
                "Bytes copied from GPU checkpoints to the host store.",
                &self.host_bytes_out,
            ),
            (
                "host_cache_bytes_in_total",
                "Bytes copied from the host store into GPU pages and rows.",
                &self.host_bytes_in,
            ),
        ] {
            metric(
                &mut text,
                name,
                "counter",
                help,
                value.load(Ordering::Relaxed),
            );
        }
        metric(
            &mut text,
            "cache_misses_total",
            "counter",
            "Prefix lookups without a GPU-ready checkpoint.",
            self.cache_misses.load(Ordering::Relaxed),
        );
        text.push_str("# HELP flare_graph_launches_total Successful native CUDA graph submissions.\n# TYPE flare_graph_launches_total counter\n");
        for (kind, count) in [
            "init",
            "restore",
            "resume",
            "prefill",
            "decode",
            "vision",
            "snapshot",
            "speculative",
            "mixed",
        ]
        .into_iter()
        .zip(&self.launches)
        {
            let _ = writeln!(
                text,
                "flare_graph_launches_total{{kind=\"{kind}\"}} {}",
                count.load(Ordering::Relaxed)
            );
        }
        for (histogram, name, help) in [
            (
                &self.request_e2e,
                "request_e2e_seconds",
                "Server-side HTTP admission to the completed response of a successful generation request.",
            ),
            (
                &self.request_queue,
                "request_queue_seconds",
                "Model-scheduler arrival to the first model step that includes the request, for completed requests.",
            ),
            (
                &self.request_prefill,
                "request_prefill_seconds",
                "First model step that includes the request to its first committed generated token, for completed requests.",
            ),
            (
                &self.request_decode,
                "request_decode_seconds",
                "First to last committed generated token, for completed requests with at least two generated tokens.",
            ),
            (
                &self.request_inference,
                "request_inference_seconds",
                "First model step that includes the request to its last committed generated token, for completed requests.",
            ),
            (
                &self.time_to_first_token,
                "time_to_first_token_seconds",
                "Model-scheduler arrival to the first committed generated token, for completed requests.",
            ),
        ] {
            histogram.render(&mut text, name, help, &REQUEST_SECONDS);
        }
        for (histogram, name, help) in [
            (
                &self.time_per_output_token,
                "time_per_output_token_seconds",
                "Decode time divided by generated tokens after the first, for completed requests with at least two generated tokens.",
            ),
            (
                &self.inter_token_latency,
                "inter_token_latency_seconds",
                "Interval between successive model steps that committed generated tokens for a request, observed once per step after the first, for completed requests.",
            ),
        ] {
            histogram.render(&mut text, name, help, &TOKEN_SECONDS);
        }
        for (histogram, name, help) in [
            (
                &self.request_prompt_tokens,
                "request_prompt_tokens",
                "Prompt tokens per completed request, including tokens reused from the prefix cache.",
            ),
            (
                &self.request_prefill_computed_tokens,
                "request_prefill_computed_tokens",
                "Prompt tokens per completed request minus the tokens GPU or host prefix reuse supplied at its first admission.",
            ),
            (
                &self.request_generated_tokens,
                "request_generated_tokens",
                "Committed generated tokens per completed request, including EOS and tokens withheld by text stops.",
            ),
            (
                &self.request_max_tokens,
                "request_max_tokens",
                "Output token limit of each completed request: the client's limit, else the server default capped by the remaining context.",
            ),
            (
                &self.request_max_choice_generated_tokens,
                "request_max_choice_generated_tokens",
                "Largest generated-token count among the choices of one prompt, for successful HTTP generation responses.",
            ),
        ] {
            histogram.render(&mut text, name, help, &TOKEN_COUNTS);
        }
        self.request_choices.render(
            &mut text,
            "request_choices",
            "Requested choices (the n parameter) per prompt, for successful HTTP generation responses.",
            &CHOICE_COUNTS,
        );
        self.request_preemptions.render(
            &mut text,
            "request_preemptions",
            "Times each completed request was preempted and readmitted.",
            &PREEMPTION_COUNTS,
        );
        self.model_step_tokens.render(
            &mut text,
            "model_step_tokens",
            "Prompt tokens computed plus generated tokens committed by each completed text-model step.",
            &TOKEN_COUNTS,
        );
        let _ = writeln!(
            text,
            "# HELP flare_admission_rejections_total Generation requests rejected because a queue limit was full.\n# TYPE flare_admission_rejections_total counter"
        );
        for (reason, count) in ["http_slots", "generation_capacity", "request_queue"]
            .into_iter()
            .zip(&self.admission_rejections)
        {
            let _ = writeln!(
                text,
                "flare_admission_rejections_total{{reason=\"{reason}\"}} {}",
                count.load(Ordering::Relaxed)
            );
        }
        for (name, help, value) in [
            (
                "constrained_max_inflight",
                "Maximum outstanding executor frames immediately after a successful grammar-constrained graph submission; zero until the first such submission.",
                &self.constrained_max_inflight,
            ),
            (
                "active_requests",
                "Physical model slots with a live request.",
                &self.active_requests,
            ),
            (
                "free_request_slots",
                "Request slots available for admission.",
                &self.free_slots,
            ),
            (
                "retiring_request_slots",
                "Cancelled slots waiting for GPU completion.",
                &self.retiring_slots,
            ),
            (
                "free_kv_pages",
                "KV pages reusable after completed GPU fences.",
                &self.free_pages,
            ),
            (
                "snapshot_capacity",
                "Prepared snapshot slot capacity.",
                &self.snapshot_capacity,
            ),
            (
                "free_snapshots",
                "Unowned snapshot slots; shared backing may be held by KV pages.",
                &self.free_snapshots,
            ),
            (
                "snapshot_backing_pages",
                "KV page ids excluded by owned snapshots, including pending GPU retirement.",
                &self.snapshot_backing_pages,
            ),
            (
                "cached_checkpoints",
                "GPU-ready immutable checkpoints.",
                &self.cached_checkpoints,
            ),
            (
                "cached_kv_pages",
                "Pages owned by immutable checkpoints.",
                &self.cached_pages,
            ),
            (
                "request_kv_pages",
                "Distinct KV pages referenced by active requests: private pages plus pinned prefix-checkpoint pages, each counted once.",
                &self.request_pages,
            ),
            (
                "reserved_kv_pages",
                "KV pages reserved for active requests' growth and not yet written.",
                &self.reserved_pages,
            ),
            (
                "pending_requests",
                "Requests waiting inside the model scheduler for first admission, excluding its ingress channel.",
                &self.pending,
            ),
            (
                "parked_requests",
                "Requests waiting inside the model scheduler for readmission after a preemption, a reasoning budget cut, or a host-store restore that failed or was retried.",
                &self.parked,
            ),
            (
                "host_cache_outbound_in_flight",
                "Host store copy-outs in progress.",
                &self.host_outbound_in_flight,
            ),
            (
                "host_cache_parked_records",
                "Complete DRAM records waiting for a disk write.",
                &self.host_parked,
            ),
            (
                "host_cache_inbound_in_flight",
                "Host store restores in progress.",
                &self.host_inbound_in_flight,
            ),
            (
                "host_cache_inbound_waiting",
                "Admitted requests waiting for a host store restore.",
                &self.host_inbound_waiting,
            ),
            (
                "host_cache_slots_in_use",
                "Allocated host checkpoint and intake slots.",
                &self.host_slots[0],
            ),
            (
                "host_cache_slots_total",
                "Host checkpoint slot capacity, including intake.",
                &self.host_slots[1],
            ),
            (
                "host_cache_intake_slots",
                "Slots reserved for automatic host checkpoint intake.",
                &self.host_slots[2],
            ),
            (
                "host_cache_memory_records",
                "Checkpoint records resident in the host store's registered memory.",
                &self.host_memory_records,
            ),
            (
                "host_cache_memory_bytes",
                "Bytes of records resident in the host store's registered memory.",
                &self.host_memory_bytes,
            ),
            (
                "host_cache_disk_records",
                "Checkpoint records in the host store's record directory.",
                &self.host_disk_records,
            ),
            (
                "host_cache_disk_bytes",
                "Bytes of record files in the host store's record directory.",
                &self.host_disk_bytes,
            ),
            (
                "host_cache_outbound_bytes_per_second",
                "Measured copy-out rate of the host store's most recent transfers.",
                &self.host_outbound_rate,
            ),
            (
                "host_cache_inbound_bytes_per_second",
                "Measured restore rate of the host store's most recent transfers.",
                &self.host_inbound_rate,
            ),
        ] {
            metric(
                &mut text,
                name,
                "gauge",
                help,
                value.load(Ordering::Relaxed),
            );
        }
        for (name, help, value) in [
            (
                "total_kv_pages",
                "Total pages in the per-rank KV pool before checkpoint retention.",
                self.total_pages,
            ),
            (
                "kv_page_tokens",
                "Logical history tokens per KV page, including compressed storage.",
                self.page_tokens,
            ),
            (
                "decode_weight_bytes",
                "Bytes of weights one decode step reads for one request, as the core declares; zero when undeclared.",
                self.decode_weight_bytes,
            ),
            (
                "total_kv_tokens",
                "Logical token capacity of the per-rank KV pool before checkpoint retention.",
                self.total_pages.saturating_mul(self.page_tokens),
            ),
            (
                "free_kv_tokens",
                "Logical token capacity of KV pages reusable after completed GPU fences.",
                self.free_pages
                    .load(Ordering::Relaxed)
                    .saturating_mul(self.page_tokens),
            ),
            (
                "cached_kv_tokens",
                "Logical token capacity of pages owned by immutable checkpoints.",
                self.cached_pages
                    .load(Ordering::Relaxed)
                    .saturating_mul(self.page_tokens),
            ),
        ] {
            metric(&mut text, name, "gauge", help, value);
        }
        text
    }
}

pub(super) fn metric(text: &mut String, name: &str, kind: &str, help: &str, value: u64) {
    let _ = writeln!(
        text,
        "# HELP flare_{name} {help}\n# TYPE flare_{name} {kind}\nflare_{name} {value}"
    );
}

fn escape_prometheus_label(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '\\' => escaped.push_str("\\\\"),
            '"' => escaped.push_str("\\\""),
            '\n' => escaped.push_str("\\n"),
            _ => escaped.push(ch),
        }
    }
    escaped
}

fn render_persistent_worker_metrics(
    text: &mut String,
    worker: &crate::execution::PersistentWorkerSnapshot,
) {
    let label = escape_prometheus_label(&worker.name);
    let active = u8::from(worker.state.is_active());
    let _ = writeln!(
        text,
        "# HELP flare_persistent_worker_active Whether the core's persistent GPU worker is actively running (1) or not (0).\n\
         # TYPE flare_persistent_worker_active gauge\n\
         flare_persistent_worker_active{{worker=\"{label}\"}} {active}\n\
         # HELP flare_persistent_worker_sm_count Streaming multiprocessors partitioned for the persistent GPU worker.\n\
         # TYPE flare_persistent_worker_sm_count gauge\n\
         flare_persistent_worker_sm_count{{worker=\"{label}\"}} {}",
        worker.worker_sm_count
    );
    if !worker.counters.is_empty() {
        text.push_str(
            "# HELP flare_persistent_worker_counter Raw 64-bit counter values reported by the persistent worker in mapped-host memory.\n\
             # TYPE flare_persistent_worker_counter gauge\n",
        );
        for (index, value) in worker.counters.iter().enumerate() {
            let _ = writeln!(
                text,
                "flare_persistent_worker_counter{{worker=\"{label}\",index=\"{index}\"}} {value}"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_histograms_bucket_completed_request_timings() {
        let metrics = Metrics::new(0, 0, 0, 16);
        let mut record = RequestRecord {
            max_tokens: 256,
            preemptions: 1,
            ..Default::default()
        };
        record.times.first_scheduled_ns = Some(1_250_000_000);
        // Three committing steps: the first token, then a step committing several
        // tokens and a final step, which add two inter-token intervals.
        for now_ns in [1_750_000_000, 2_000_000_000, 2_750_000_000] {
            record.tokens_committed(now_ns);
        }
        metrics.request_completed(
            1_000_000_000,
            &record,
            CompletedRequest {
                prompt_tokens: 3000,
                reused_prompt_tokens: 1000,
                generated_tokens: 101,
                output_limit: true,
            },
        );
        let text = metrics.render();
        for expected in [
            "flare_request_queue_seconds_bucket{le=\"0.25\"} 1",
            "flare_request_queue_seconds_bucket{le=\"0.1\"} 0",
            "flare_request_prefill_seconds_bucket{le=\"0.5\"} 1",
            "flare_request_decode_seconds_sum 1",
            "flare_request_inference_seconds_bucket{le=\"2.5\"} 1",
            "flare_request_inference_seconds_bucket{le=\"1\"} 0",
            "flare_request_inference_seconds_sum 1.5",
            "flare_time_to_first_token_seconds_bucket{le=\"1\"} 1",
            "flare_time_to_first_token_seconds_bucket{le=\"0.5\"} 0",
            "flare_time_per_output_token_seconds_bucket{le=\"0.01\"} 1",
            "flare_time_per_output_token_seconds_bucket{le=\"0.0075\"} 0",
            "flare_inter_token_latency_seconds_bucket{le=\"0.3\"} 1",
            "flare_inter_token_latency_seconds_bucket{le=\"1\"} 2",
            "flare_inter_token_latency_seconds_sum 1",
            "flare_inter_token_latency_seconds_count 2",
            "flare_request_prompt_tokens_bucket{le=\"4096\"} 1",
            "flare_request_prompt_tokens_bucket{le=\"2048\"} 0",
            "flare_request_prefill_computed_tokens_bucket{le=\"2048\"} 1",
            "flare_request_prefill_computed_tokens_bucket{le=\"1024\"} 0",
            "flare_request_prefill_computed_tokens_sum 2000",
            "flare_request_generated_tokens_bucket{le=\"128\"} 1",
            "flare_request_generated_tokens_bucket{le=\"64\"} 0",
            "flare_request_max_tokens_sum 256",
            "flare_request_preemptions_bucket{le=\"0\"} 0",
            "flare_request_preemptions_bucket{le=\"1\"} 1",
            "flare_requests_completed_total 1",
        ] {
            assert!(
                text.contains(&format!("\n{expected}\n")),
                "missing {expected}"
            );
        }
        // A zero-token completion reaches no model step and commits no token, so it
        // adds only token-count and preemption observations.
        metrics.request_completed(
            1_000_000_000,
            &RequestRecord::default(),
            CompletedRequest {
                prompt_tokens: 3000,
                reused_prompt_tokens: 0,
                generated_tokens: 0,
                output_limit: false,
            },
        );
        let text = metrics.render();
        for expected in [
            "flare_request_queue_seconds_count 1",
            "flare_request_prefill_seconds_count 1",
            "flare_request_inference_seconds_count 1",
            "flare_time_to_first_token_seconds_count 1",
            "flare_request_decode_seconds_count 1",
            "flare_inter_token_latency_seconds_count 2",
            "flare_request_max_tokens_count 1",
            "flare_request_prompt_tokens_count 2",
            "flare_request_prefill_computed_tokens_sum 5000",
            "flare_request_generated_tokens_bucket{le=\"1\"} 1",
            "flare_request_preemptions_bucket{le=\"0\"} 1",
            "flare_requests_completed_total 2",
            "flare_requests_output_limited_total 1",
        ] {
            assert!(
                text.contains(&format!("\n{expected}\n")),
                "missing {expected}"
            );
        }
    }

    #[test]
    fn response_histograms_count_choices_and_largest_choice_per_prompt() {
        let metrics = Metrics::new(0, 0, 0, 16);
        // Two prompts with two choices each, as a completions batch orders them.
        metrics.response_completed(300_000_000, 2, &[3, 9, 0, 4]);
        metrics.response_completed(300_000_000, 1, &[7]);
        let text = metrics.render();
        for expected in [
            "flare_request_e2e_seconds_count 2",
            "flare_request_choices_bucket{le=\"1\"} 1",
            "flare_request_choices_bucket{le=\"2\"} 3",
            "flare_request_choices_sum 5",
            "flare_request_max_choice_generated_tokens_count 3",
            "flare_request_max_choice_generated_tokens_sum 20",
        ] {
            assert!(
                text.contains(&format!("\n{expected}\n")),
                "missing {expected}"
            );
        }
    }

    #[test]
    fn checkpoint_metrics_report_capture_roles_rejection_reasons_work_and_reservations() {
        let metrics = Metrics::new(0, 0, 0, 16);
        metrics.scheduler(SchedulerStats {
            checkpoint_anchor_captures: 2,
            checkpoint_message_captures: 3,
            checkpoint_endpoint_captures: 4,
            checkpoint_skip_unknown_cost: 5,
            checkpoint_skip_work_budget: 6,
            checkpoint_skip_storage: 7,
            checkpoint_extra_work_ns: 800,
            checkpoint_anchor_guards: 1,
            ..Default::default()
        });
        metrics.copyout_headroom_deferrals.fetch_add(9, Ordering::Relaxed);
        let text = metrics.render();
        for expected in [
            "flare_checkpoint_captures_total{role=\"anchor\"} 2\n",
            "flare_checkpoint_captures_total{role=\"message\"} 3\n",
            "flare_checkpoint_captures_total{role=\"endpoint\"} 4\n",
            "flare_checkpoint_skips_total{reason=\"unknown_cost\"} 5\n",
            "flare_checkpoint_skips_total{reason=\"work_budget\"} 6\n",
            "flare_checkpoint_skips_total{reason=\"storage\"} 7\n",
            "flare_checkpoint_extra_work_nanoseconds_total 800\n",
            "flare_checkpoint_anchor_reservations 1\n",
            "flare_host_cache_copyout_headroom_deferrals_total 9\n",
        ] {
            assert!(text.contains(expected), "missing {expected}");
        }
    }

    #[test]
    fn host_outcomes_and_capacity_have_bounded_labels_and_cost_histograms() {
        use flare_selene::{HostHit, StoreOutcome, StoreReason, Tier};
        use crate::offload::LookupOutcome;
        let metrics = Metrics::new(0, 0, 0, 16);
        for outcome in [
            LookupOutcome::NoMatch,
            LookupOutcome::CostRejected,
            LookupOutcome::CapacityRejected,
            LookupOutcome::EnqueueRejected,
            LookupOutcome::Admitted,
        ] {
            metrics.host_lookup_outcome(outcome);
        }
        for outcome in [
            StoreOutcome::Present,
            StoreOutcome::Retry(StoreReason::Inflight),
            StoreOutcome::Retry(StoreReason::Slabs),
            StoreOutcome::Retry(StoreReason::Queue),
            StoreOutcome::Retry(StoreReason::Budget),
            StoreOutcome::Oversize,
        ] {
            metrics.host_store_outcome(outcome);
        }
        let key = crate::cache::PrefixKey {
            consumed_tokens: 1024,
            digest: [0; 16],
        };
        let chain = flare_selene::index::Match {
            key,
            consumed_tokens: 1024,
            resident_tokens: 0,
            nodes: vec![key],
            skip_pages: 0,
            pages: 16,
        };
        metrics.host_lookup_cost(
            &HostHit {
                key,
                consumed_tokens: 1024,
                resident_tokens: 0,
                pages: 16,
                bytes: 1 << 20,
                tier: Tier::Nvme,
                estimated_seconds: 0.001,
                chain,
            },
            1024.0,
        );
        metrics.scheduler(SchedulerStats {
            snapshot_capacity: 256,
            ..Default::default()
        });
        let text = metrics.render();
        assert!(text.contains("flare_snapshot_capacity 256\n"));
        assert!(text.contains("flare_host_cache_missing_tokens_sum 1024\n"));
        assert!(text.contains("flare_host_cache_estimated_transfer_ns_sum 1000000\n"));
        assert!(text.contains("flare_host_cache_estimated_prefill_ns_sum 1000000000\n"));
        assert_eq!(
            metrics
                .host_lookup_outcomes
                .iter()
                .map(|c| c.load(Ordering::Relaxed))
                .sum::<u64>(),
            5
        );
        assert_eq!(
            metrics
                .host_store_reasons
                .iter()
                .map(|c| c.load(Ordering::Relaxed))
                .sum::<u64>(),
            6
        );
    }

    #[test]
    fn history_metric_reports_the_serving_setting() {
        for history_drafts in [false, true] {
            let metrics = Metrics { history_drafts, ..Default::default() };
            assert!(metrics.render().contains(&format!("flare_history_drafts_enabled {}\n", u8::from(history_drafts))));
        }
    }

    #[test]
    fn readiness_metrics_retain_raw_gpu_time_and_count_only_measured_waits() {
        let metrics = Metrics::new(0, 0, 0, 16);
        let mut timing = crate::execution::ExecutionTiming::default();
        timing.gpu_ns[0] = Some(10_000);
        timing.gpu_ns[1] = Some(9_000);
        metrics.replay_completed(0, timing, 0);
        let bytes = [1000u64, 3000, 3100].into_iter().flat_map(u64::to_ne_bytes).collect::<Vec<_>>();
        timing.readiness = Some(crate::execution::ReadinessIntervals::decode(&bytes).unwrap());
        metrics.replay_completed(0, timing, 0);
        let snapshot = metrics.snapshot(false);
        assert_eq!(snapshot.replay_gpu_ns, 20_000);
        assert_eq!(snapshot.replay_readiness_wait_ns, 2_000);
        assert_eq!(snapshot.replay_readiness_samples, 1);
        let text = metrics.render();
        assert!(text.contains("flare_replay_gpu_nanoseconds_total 20000\n"));
        assert!(text.contains("flare_replay_readiness_wait_nanoseconds_total 2000\n"));
        assert!(text.contains("flare_replay_readiness_samples_total 1\n"));
    }

    #[test]
    fn scheduler_host_gauges_reset_after_inbound_requests_finish() {
        let metrics = Metrics::new(0, 0, 0, 16);
        let mut stats = SchedulerStats::default();
        metrics.scheduler(stats);
        assert_eq!(metrics.host_inbound_waiting.load(Ordering::Relaxed), 0);
        stats.host_lookups = 1;
        stats.host_hits = 1;
        stats.host_reused_tokens = 64;
        stats.inbound_waiting = 1;
        metrics.scheduler(stats);
        assert_eq!(metrics.host_inbound_waiting.load(Ordering::Relaxed), 1);
        stats.inbound_waiting = 0;
        metrics.scheduler(stats);
        assert_eq!(metrics.host_inbound_waiting.load(Ordering::Relaxed), 0);
        assert_eq!(metrics.host_lookups.load(Ordering::Relaxed), 1);
        assert_eq!(metrics.host_hits.load(Ordering::Relaxed), 1);
        assert_eq!(metrics.host_reused_tokens.load(Ordering::Relaxed), 64);
    }

    #[test]
    fn speculative_metrics_preserve_depth_source_and_clipped_progress() {
        let metrics = Metrics::new(0, 0, 0, 16);
        let mut records = vec![CompletionRecord::default(); 4];
        records[2] = CompletionRecord {
            status: 2,
            vector: Some(crate::execution::TokenVector {
                verification_width: 8,
                emitted_count: 2,
                offered_drafts: 7,
                accepted_drafts: 2,
                copy_offered_mask: 0b101,
                ..Default::default()
            }),
            ..Default::default()
        };
        metrics.speculative_completed(1, 8, 7, 1000, &records);
        for learned in [false, true] {
            let snapshot = metrics.snapshot(learned);
            assert_eq!(snapshot.verify_steps, 1);
        }
        let text = metrics.render();
        for line in [
            "flare_speculative_rounds_total{batch=\"1\",width=\"8\"} 1",
            "flare_speculative_gpu_nanoseconds_total{batch=\"1\",width=\"8\"} 1000",
            "flare_speculative_emitted_tokens_total{batch=\"1\",width=\"8\"} 2",
            "flare_speculative_offered_drafts_total{batch=\"1\",width=\"8\"} 7",
            "flare_speculative_drafts_total{depth=\"1\",source=\"copy\",outcome=\"accepted\"} 1",
            "flare_speculative_drafts_total{depth=\"2\",source=\"mtp\",outcome=\"accepted\"} 1",
            "flare_speculative_drafts_total{depth=\"3\",source=\"copy\",outcome=\"offered\"} 1",
            "flare_speculative_drafts_total{depth=\"3\",source=\"copy\",outcome=\"accepted\"} 0",
        ] {
            assert!(text.lines().any(|value| value == line), "{line}");
        }
    }

    #[test]
    fn complete_round_metrics_count_actual_draft_depth_once() {
        let metrics = Metrics::new(0, 0, 0, 16);
        metrics.speculative_completed(2, 8, 5, 300, &[]);
        metrics.speculative_completed(2, 1, 0, 100, &[]);
        let snapshot = metrics.snapshot(true);
        assert_eq!(snapshot.draft_steps, 5);
        assert_eq!(snapshot.verify_steps, 2);
        let text = metrics.render();
        assert!(text.contains("flare_speculative_gpu_nanoseconds_total{batch=\"2\",width=\"8\"} 300"));
    }

    #[test]
    fn snapshot_json_round_trips_beside_the_prometheus_counters() {
        let metrics = Metrics::new(100, 128, 0, 16);
        metrics.progress(40, 3, 2, 1, 5, 2);
        metrics.scheduler(SchedulerStats {
            active_requests: 2,
            free_pages: 10,
            cached_pages: 3,
            ..SchedulerStats::default()
        });
        let snapshot = metrics.snapshot(true);
        let json = snapshot.json(true);
        assert_eq!(json["generated_tokens"], 3);
        assert_eq!(json["verification_drafts"], 5);
        assert_eq!(json["verification_rounds"], 2);
        assert_eq!(json["free_pages"], 10);
        assert_eq!(json["learned_drafter"], true);
        assert_eq!(serde_json::from_value::<Snapshot>(json).unwrap(), snapshot);
        assert_eq!(
            serde_json::from_str::<Snapshot>(r#"{"generated_tokens":5}"#).unwrap(),
            Snapshot {
                generated_tokens: 5,
                ..Snapshot::default()
            }
        );
        let text = metrics.render();
        for line in [
            "flare_generated_tokens_total 3",
            "flare_verification_draft_tokens_total 5",
            "flare_verification_request_rounds_total 2",
            "flare_prefill_tokens_total 40",
            "flare_active_requests 2",
            "flare_free_kv_pages 10",
            "flare_total_kv_pages 100",
        ] {
            assert!(text.lines().any(|value| value == line), "{line}");
        }
    }

    #[test]
    fn metrics_format_follows_query_then_ranked_accept_then_prometheus() {
        for (query, accept, format) in [
            (None, None, Format::Prometheus),
            (None, Some("*/*"), Format::Prometheus),
            (None, Some("application/json"), Format::Json),
            (
                None,
                Some("application/json, text/plain, */*"),
                Format::Json,
            ),
            (
                None,
                Some("text/plain, application/json"),
                Format::Prometheus,
            ),
            (
                None,
                Some("text/plain;q=0.5, Application/JSON; Q=0.9"),
                Format::Json,
            ),
            (None, Some("application/json;q=0"), Format::Prometheus),
            (
                None,
                Some(
                    "application/openmetrics-text;version=1.0.0;q=0.5,text/plain;version=0.0.4;q=0.3,*/*;q=0.2",
                ),
                Format::Prometheus,
            ),
            (Some("format=json"), Some("text/plain"), Format::Json),
            (
                Some("x=1&format=prometheus"),
                Some("application/json"),
                Format::Prometheus,
            ),
        ] {
            assert_eq!(
                Format::negotiate(query, accept),
                Ok(format),
                "{query:?} {accept:?}"
            );
        }
        assert!(Format::negotiate(Some("format=yaml"), None).is_err());
    }

    #[test]
    fn counters_expose_fixed_names_without_request_payloads() {
        let metrics = Metrics::new(100, 128, 0, 16);
        metrics.scheduler(SchedulerStats {
            cache_lookups: 5,
            cache_hits: 2,
            reused_tokens: 192,
            free_pages: 10,
            cached_pages: 3,
            request_pages: 4,
            reserved_pages: 2,
            host_lookups: 4,
            host_hits: 1,
            host_reused_tokens: 640,
            inbound_waiting: 1,
            cache_lookup_tokens: 320,
            ..SchedulerStats::default()
        });
        metrics.launched(GraphKind::Restore);
        metrics.parked.store(2, Ordering::Relaxed);
        metrics.model_step(3);
        metrics.model_step(20);
        for limit in [
            AdmissionLimit::HttpSlots,
            AdmissionLimit::HttpSlots,
            AdmissionLimit::RequestQueue,
        ] {
            metrics.admission_rejected(limit);
        }
        metrics.launched(GraphKind::Decode);
        metrics.launched(GraphKind::Decode);
        metrics.store(StoreStats {
            bytes_out: 1 << 20,
            memory_records: 3,
            parked_records: 2,
            slots_used: 3,
            slots_total: 8,
            intake_slots: 2,
            expired: [7, 9],
            rows_thinned: [5, 6],
            packed_records: [7, 8],
            per_rank_records: [9, 10],
            abandoned_stores: 11,
            held: [3, 4],
            dropped: [1, 2, 3, 4, 5, 6, 7, 8],
            refusal_drops: [1, 2, 3, 4, 5],
            root_records: [[1, 2], [3, 4]],
            deeper_link_records: [5, 6],
            deeper_link_pages: [50, 60],
            root_pages: [[10, 20], [30, 40]],
            retirement_paths: 2,
            retirement_ns: 1_250_000_000,
            retirement_latency_buckets: [0, 0, 0, 1, 2, 2, 2, 2],
            outbound_rate: 2.5e9,
            ..StoreStats::default()
        });
        let text = metrics.render();
        for (name, value) in [
            ("total_kv_pages", 100),
            ("kv_page_tokens", 128),
            ("total_kv_tokens", 12800),
            ("free_kv_pages", 10),
            ("free_kv_tokens", 1280),
            ("cached_kv_pages", 3),
            ("cached_kv_tokens", 384),
            ("request_kv_pages", 4),
            ("reserved_kv_pages", 2),
            ("host_cache_slots_in_use", 3),
            ("host_cache_slots_total", 8),
            ("host_cache_intake_slots", 2),
            ("parked_requests", 2),
        ] {
            assert!(text.contains(&format!("# TYPE flare_{name} gauge\n")));
            assert!(text.contains(&format!("\nflare_{name} {value}\n")));
        }
        assert!(text.contains("flare_host_cache_lookups_total 4\n"));
        assert!(text.contains("flare_host_cache_hits_total 1\n"));
        assert!(text.contains("flare_host_cache_reused_tokens_total 640\n"));
        assert!(text.contains("flare_host_cache_inbound_waiting 1\n"));
        assert!(text.contains("flare_host_cache_bytes_out_total 1048576\n"));
        assert!(text.contains("flare_host_cache_memory_records 3\n"));
        assert!(text.contains("flare_host_cache_expired_total{tier=\"dram\"} 7\n"));
        assert!(text.contains("flare_host_cache_expired_total{tier=\"nvme\"} 9\n"));
        assert!(text.contains("flare_host_cache_packed_records_total{tier=\"dram\"} 7\n"));
        assert!(text.contains("flare_host_cache_packed_records_total{tier=\"nvme\"} 8\n"));
        assert!(text.contains("flare_host_cache_per_rank_records_total{tier=\"dram\"} 9\n"));
        assert!(text.contains("flare_host_cache_per_rank_records_total{tier=\"nvme\"} 10\n"));
        assert!(text.contains("flare_host_cache_abandoned_stores_total 11\n"));
        for (tier, name) in ["dram", "pool"].into_iter().enumerate() {
            for (metric, value) in [
                ("deeper_link_records", 5 + tier),
                ("deeper_link_pages", (5 + tier) * 10),
            ] {
                assert!(text.contains(&format!(
                    "flare_host_cache_{metric}_total{{tier=\"{name}\"}} {value}\n"
                )));
            }
            for (reason, label) in ["first", "no_held_ancestor"].into_iter().enumerate() {
                let records = (tier * flare_selene::RootReason::COUNT + reason + 1) as u64;
                assert!(text.contains(&format!(
                    "flare_host_cache_root_records_total{{tier=\"{name}\",reason=\"{label}\"}} {records}\n"
                )));
                assert!(text.contains(&format!(
                    "flare_host_cache_root_pages_total{{tier=\"{name}\",reason=\"{label}\"}} {}\n",
                    records * 10
                )));
            }
        }
        assert!(text.contains("flare_host_cache_rows_thinned_total{tier=\"dram\"} 5\n"));
        assert!(text.contains("flare_host_cache_rows_thinned_total{tier=\"nvme\"} 6\n"));
        for reason in [
            "inflight", "slabs", "queue", "budget", "oversize", "io_error",
        ] {
            assert!(text.contains(&format!(
                "flare_host_cache_retry_abandoned_total{{reason=\"{reason}\"}} 0\n"
            )));
        }
        assert!(text.contains("# TYPE flare_host_cache_retirement_seconds histogram\n"));
        assert!(text.contains("flare_host_cache_retirement_seconds_bucket{le=\"0.5\"} 1\n"));
        assert!(text.contains("flare_host_cache_retirement_seconds_bucket{le=\"+Inf\"} 2\n"));
        assert!(text.contains("flare_host_cache_retirement_seconds_count 2\n"));
        assert!(text.contains("flare_host_cache_retirement_seconds_sum 1.25\n"));
        assert!(text.contains("flare_host_cache_retirement_paths_total 2\n"));
        assert!(text.contains("flare_host_cache_retirement_nanoseconds_total 1250000000\n"));
        assert!(!text.contains("flare_host_cache_replay_tokens_total"));
        assert!(text.contains("# TYPE flare_host_cache_parked_records gauge\n"));
        assert!(text.contains("flare_host_cache_parked_records 2\n"));
        for (i, reason) in ["invalid", "unlinked", "oversize", "budget", "inflight"].iter().enumerate() {
            assert!(text.contains(&format!("flare_host_cache_pool_refusal_drops_total{{reason=\"{reason}\"}} {}\n", i + 1)));
        }
        for (i, tier) in ["dram", "nvme"].into_iter().enumerate() {
            assert!(text.contains(&format!(
                "flare_host_cache_held_total{{tier=\"{tier}\"}} {}\n",
                i + 3
            )));
            for (reason, value) in [
                ("end_of_chain", i * 3 + 1),
                ("oversize", i * 3 + 2),
                ("io_error", i * 3 + 3),
                ("pool_refused", 7 + i),
            ]
            {
                assert!(text.contains(&format!(
                    "flare_host_cache_dropped_total{{tier=\"{tier}\",reason=\"{reason}\"}} {}\n",
                    value
                )));
            }
        }
        assert!(text.contains("flare_host_cache_outbound_bytes_per_second 2500000000\n"));
        assert!(text.contains("flare_cache_misses_total 3\n"));
        assert!(text.contains("\nflare_cache_lookup_tokens_total 320\n"));
        for line in [
            "flare_model_step_tokens_bucket{le=\"8\"} 1",
            "flare_model_step_tokens_bucket{le=\"32\"} 2",
            "flare_model_step_tokens_sum 23",
            "flare_admission_rejections_total{reason=\"http_slots\"} 2",
            "flare_admission_rejections_total{reason=\"generation_capacity\"} 0",
            "flare_admission_rejections_total{reason=\"request_queue\"} 1",
        ] {
            assert!(text.lines().any(|value| value == line), "{line}");
        }
        assert!(text.contains("flare_cache_reused_tokens_total 192\n"));
        assert!(text.contains("flare_graph_launches_total{kind=\"restore\"} 1\n"));
        assert!(!text.contains("mode=\"greedy\""));
        assert!(
            text.contains(
                "flare_sampling_graph_launches_total{kind=\"decode\",mode=\"general\"} 2\n"
            )
        );
        assert_eq!(
            text.lines()
                .filter(|line| line.starts_with("flare_graph_launches_total{"))
                .count(),
            9
        );
    }
    #[test]
    fn persistent_worker_prometheus_metrics_render_only_when_present() {
        use crate::execution::{PersistentWorkerReader, PersistentWorkerSnapshot, WorkerState};
        use std::sync::{Arc, Mutex};

        let mut metrics = Metrics::new(0, 0, 0, 16);
        let without_worker = metrics.render();
        assert!(!without_worker.contains("flare_persistent_worker_"));

        let state = Arc::new(Mutex::new(PersistentWorkerSnapshot {
            name: "sm103_expert_mover".into(),
            worker_sm_count: 8,
            state: WorkerState::Running,
            counters: vec![12, 4096, 1, 3, (2u64 << 32) | 19, 95, 5, 16],
        }));
        let state_ref = Arc::clone(&state);
        metrics.persistent_worker = Some(PersistentWorkerReader::new(Arc::new(move || {
            state_ref.lock().unwrap().clone()
        })));

        let text = metrics.render();
        for expected in [
            "# TYPE flare_persistent_worker_active gauge\n",
            "flare_persistent_worker_active{worker=\"sm103_expert_mover\"} 1\n",
            "# TYPE flare_persistent_worker_sm_count gauge\n",
            "flare_persistent_worker_sm_count{worker=\"sm103_expert_mover\"} 8\n",
            "# TYPE flare_persistent_worker_counter gauge\n",
            "flare_persistent_worker_counter{worker=\"sm103_expert_mover\",index=\"0\"} 12\n",
            "flare_persistent_worker_counter{worker=\"sm103_expert_mover\",index=\"1\"} 4096\n",
            "flare_persistent_worker_counter{worker=\"sm103_expert_mover\",index=\"7\"} 16\n",
        ] {
            assert!(text.contains(expected), "missing {expected}");
        }

        // Transitioning to Draining/Stopped flips active gauge to 0 and preserves label escaping.
        {
            let mut snap = state.lock().unwrap();
            snap.state = WorkerState::Stopped;
            snap.name = "custom\"worker".into();
            snap.counters.clear();
        }
        let stopped = metrics.render();
        assert!(stopped.contains("flare_persistent_worker_active{worker=\"custom\\\"worker\"} 0\n"));
        assert!(stopped.contains("flare_persistent_worker_sm_count{worker=\"custom\\\"worker\"} 8\n"));
        assert!(!stopped.contains("flare_persistent_worker_counter{"));
    }
}

#[cfg(test)]
#[test]
fn sixteen_width_metrics_include_fifteenth_draft() {
    let metrics = Metrics::new(0, 0, 0, 16);
    let record = CompletionRecord { status: 1,
        vector: Some(crate::execution::TokenVector { verification_width: 16, emitted_count: 16,
            offered_drafts: 15, accepted_drafts: 15, copy_offered_mask: 1 << 14,
            ..Default::default() }), ..Default::default() };
    metrics.speculative_completed(1, 16, 15, 1000, &[record]);
    let text = metrics.render();
    assert!(text.contains("flare_speculative_rounds_total{batch=\"1\",width=\"16\"} 1"));
    assert!(text.contains("flare_speculative_drafts_total{depth=\"15\",source=\"copy\",outcome=\"accepted\"} 1"));
}

#[cfg(test)]
#[test]
fn core_capacity_sizes_metrics_beyond_copy_mask_depth() {
    for capacity in [8, 13, 16, 32, 65] {
        let metrics = Metrics::new(0, 0, 0, capacity);
        let drafts = capacity - 1;
        let record = CompletionRecord { status: 1,
            vector: Some(crate::execution::TokenVector {
                verification_width: capacity as i64, emitted_count: capacity as i64,
                offered_drafts: drafts as i64, accepted_drafts: drafts as i64,
                copy_offered_mask: 0, tokens: vec![7; capacity], ..Default::default()
            }), ..Default::default() };
        metrics.speculative_completed(1, capacity, drafts, 1000, &[record]);
        assert_eq!(metrics.speculative[0].len(), capacity);
        assert_eq!(metrics.draft_sources.len(), drafts);
        assert_eq!(metrics.draft_sources[drafts - 1][0][1].load(Ordering::Relaxed), 1);
        assert_eq!(metrics.draft_sources[drafts - 1][1][1].load(Ordering::Relaxed), 0);
    }
}

#[cfg(test)]
#[test]
fn elastic_expert_cache_metrics_render_only_when_enabled() {
    let metrics = Metrics::new(100, 256, 0, 8);
    assert!(!metrics.render().contains("flare_elastic_expert_slots"));
    metrics.elastic_state(256, 3, 256);
    metrics.elastic_transition(true);
    metrics.elastic_transition(true);
    metrics.elastic_transition(false);
    metrics.elastic_relocated_kv_pages(42);
    let rendered = metrics.render();
    assert!(rendered.contains("flare_elastic_expert_slots 256\n"));
    assert!(rendered.contains("flare_elastic_kv_bands_active 3\n"));
    assert!(rendered.contains("flare_elastic_transitions_total{dir=\"shrink\"} 2\n"));
    assert!(rendered.contains("flare_elastic_transitions_total{dir=\"grow\"} 1\n"));
    assert!(rendered.contains("flare_elastic_goodput_target_slots 256\n"));
    assert!(rendered.contains("flare_elastic_relocated_kv_pages_total 42\n"));
}
