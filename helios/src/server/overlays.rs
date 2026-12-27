/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Hot-loaded PEFT LoRA slots, dynamic 4-stream steering/ablation, and dynamic
//! lexotomy logit bias overlays over persistent device buffers.
//!
//! All overlay weights and control tables live at fixed device addresses declared in
//! `ExecutionManifest.buffers` and captured into prepared CUDA graphs. Mutations run
//! between scheduler frames via multi-rank buffer uploads without restarting or
//! dropping active requests.

use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Component, Path, PathBuf},
    sync::{
        Arc, RwLock,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use axum::{
    Json, Router,
    body::Bytes,
    extract::{
        ConnectInfo, DefaultBodyLimit, FromRequest, Multipart, Path as AxumPath, Request, State,
    },
    handler::Handler as _,
    http::{StatusCode, Uri, header},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, patch, post},
};
use base64::Engine as _;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::sync::Notify;

use crate::{
    AdmissionError, Error, Result,
    cache::OverlayDigest,
    engram::{EngramOverlayHandle, EngramOverlayState, EngramRowKey},
    execution::{BufferDescriptor, Dtype, OwnedUpload},
    model::{CoreParameters, ModelConfig},
};

use super::{HttpState, models};

/// Maximum number of per-request untrusted token spans `[start, end)` accepted per request.
pub const MAX_UNTRUSTED_SPANS: usize = 64;
/// Core parameters restricted to locked server aliases or loopback admin-authorized callers.
pub(crate) const PRIVILEGED_LAB_CORE_PARAMETERS: &[&str] = &[
    "span_lora_slot",
    "span_lora_scale",
    "steer_profile",
    "router_profile",
];

/// Validate, sort, and merge overlapping/adjacent half-open `[start, end)` token intervals.
pub fn canonicalize_untrusted_spans(raw: &[[u32; 2]]) -> Result<Vec<[u32; 2]>> {
    if raw.is_empty() {
        return Ok(Vec::new());
    }
    if raw.len() > MAX_UNTRUSTED_SPANS {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!(
                "untrusted_spans count {} exceeds maximum {MAX_UNTRUSTED_SPANS}",
                raw.len()
            ),
        ));
    }
    let mut sorted = Vec::with_capacity(raw.len());
    for &[start, end] in raw {
        if start >= end {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!("untrusted_spans entry [{start}, {end}] must satisfy start < end"),
            ));
        }
        if i32::try_from(start).is_err() || i32::try_from(end).is_err() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!("untrusted_spans entry [{start}, {end}] exceeds int32 range"),
            ));
        }
        sorted.push([start, end]);
    }
    sorted.sort_unstable_by_key(|&[s, e]| (s, e));
    let mut merged: Vec<[u32; 2]> = Vec::with_capacity(sorted.len());
    for [start, end] in sorted {
        if let Some(last) = merged.last_mut()
            && start <= last[1]
        {
            last[1] = last[1].max(end);
        } else {
            merged.push([start, end]);
        }
    }
    Ok(merged)
}

/// Fail-closed check ensuring all canonicalized `untrusted_spans` lie strictly within
/// the prompt token count (`end <= prompt_tokens`) so spans can never spill onto decode tokens.
pub fn validate_untrusted_spans_within(spans: &[[u32; 2]], prompt_tokens: usize) -> Result<()> {
    if let Some(&[start, end]) = spans.last()
        && (end as usize) > prompt_tokens
    {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!(
                "untrusted_spans entry [{start}, {end}] exceeds prompt token count {prompt_tokens}"
            ),
        ));
    }
    Ok(())
}

/// Canonical SHA-256 digest of a canonicalized `untrusted_spans` slice (`None` when empty).
pub fn untrusted_spans_digest(spans: &[[u32; 2]]) -> Option<[u8; 32]> {
    if spans.is_empty() {
        return None;
    }
    let already_canonical = spans
        .windows(2)
        .all(|w| w[0][0] < w[0][1] && w[0][1] < w[1][0] && w[1][0] < w[1][1])
        && spans.first().is_none_or(|&[s, e]| s < e);
    let owned;
    let canonical: &[[u32; 2]] = if already_canonical {
        spans
    } else {
        owned = canonicalize_untrusted_spans(spans).unwrap_or_else(|_| spans.to_vec());
        &owned
    };
    let mut hasher = Sha256::new();
    hasher.update(b"flare-untrusted-spans-v1\0");
    hasher.update((canonical.len() as u32).to_le_bytes());
    for &[start, end] in canonical {
        hasher.update(start.to_le_bytes());
        hasher.update(end.to_le_bytes());
    }
    Some(hasher.finalize().into())
}

/// Binary-search membership test for `pos` against sorted disjoint `[start, end)` spans.
#[inline]
pub(crate) fn spans_contain(canonical_spans: &[[u32; 2]], pos: u32) -> bool {
    let idx = canonical_spans.partition_point(|&[start, _]| start <= pos);
    idx > 0 && pos < canonical_spans[idx - 1][1]
}

/// Maximum allowed `.safetensors` JSON header size (16 MiB).
pub const MAX_SAFETENSORS_HEADER_BYTES: usize = 16 * 1024 * 1024;
/// Maximum allowed `.safetensors` payload size accepted via admin HTTP or file load (512 MiB).
pub const MAX_SAFETENSORS_FILE_BYTES: usize = 512 * 1024 * 1024;
/// Maximum HTTP request body size on `POST /admin/loras` (allows base64 overhead on large adapters).
pub(super) const MAX_ADMIN_LORA_BODY_BYTES: usize = 700 * 1024 * 1024;
/// Maximum HTTP request body size on admin control endpoints (`/admin/steering`,
/// `/admin/lexotomy`, `/admin/router_bias`, `/admin/engram_overlay`), where multi-layer
/// steering vectors or dense payloads can exceed Axum's 2 MiB default.
pub(super) const MAX_ADMIN_CONTROL_BODY_BYTES: usize = 32 * 1024 * 1024;
/// Default drain wait timeout for `DELETE /admin/loras/{name}` when requests are in flight.
const DEFAULT_DELETE_WAIT_MS: u64 = 5_000;
const MAX_DELETE_WAIT_MS: u64 = 60_000;
/// Number of LoRA projection slots per layer in `lora_active_mask[K, L, 8]`.
pub const LORA_PROJECTION_COUNT: usize = 8;
/// Default allowed range for `lora_scale` when a core does not declare tighter bounds.
const DEFAULT_LORA_SCALE_MIN: f32 = -4.0;
const DEFAULT_LORA_SCALE_MAX: f32 = 4.0;

/// Startup LoRA overlay specification passed via CLI (`--lora-overlay`) or `ServerConfig`.
#[derive(Clone, Debug, PartialEq)]
pub struct StartupLoraOverlay {
    pub name: String,
    pub path: PathBuf,
    pub slot: Option<usize>,
    pub scale: f32,
    pub alias: Option<String>,
    pub uncensored_alias: Option<String>,
    pub allowed_scales: Vec<f32>,
}

impl StartupLoraOverlay {
    /// Format back into a canonical `--lora-overlay` CLI specification.
    pub fn to_cli_spec(&self) -> String {
        let mut spec = format!("{}={}", self.name, self.path.display());
        if let Some(slot) = self.slot {
            spec.push_str(&format!(",slot={slot}"));
        }
        if (self.scale - 1.0).abs() > f32::EPSILON {
            spec.push_str(&format!(
                ",scale={}",
                crate::model::contract::canonical_core_parameter(self.scale)
            ));
        }
        if let Some(alias) = &self.alias {
            spec.push_str(&format!(",alias={alias}"));
        }
        if let Some(uncensored) = &self.uncensored_alias {
            spec.push_str(&format!(",uncensored_alias={uncensored}"));
        }
        if !self.allowed_scales.is_empty() {
            let joined = self
                .allowed_scales
                .iter()
                .map(|v| crate::model::contract::canonical_core_parameter(*v).to_string())
                .collect::<Vec<_>>()
                .join("|");
            spec.push_str(&format!(",allowed_scales={joined}"));
        }
        spec
    }
}

/// Parse a `--lora-overlay` CLI specification:
/// `NAME=PATH[,slot=S][,scale=F][,alias=A][,uncensored_alias=U][,allowed_scales=V1|V2...]`.
pub fn parse_lora_overlay(spec: &str) -> std::result::Result<StartupLoraOverlay, String> {
    let mut parts = spec.split(',');
    let first = parts
        .next()
        .ok_or_else(|| "empty --lora-overlay specification".to_owned())?;
    let (raw_name, raw_path) = first.split_once('=').ok_or_else(|| {
        format!(
            "invalid --lora-overlay {spec:?}: expected NAME=PATH[,slot=S][,scale=F][,alias=A][,uncensored_alias=U][,allowed_scales=V1|V2]"
        )
    })?;
    let name = raw_name.trim();
    validate_adapter_name(name).map_err(|e| e.to_string())?;
    let path_str = raw_path.trim();
    if path_str.is_empty() {
        return Err(format!(
            "invalid --lora-overlay {spec:?}: adapter path must not be empty"
        ));
    }
    let mut slot = None;
    let mut scale = 1.0_f32;
    let mut alias = None;
    let mut uncensored_alias = None;
    let mut allowed_scales = Vec::new();
    for entry in parts {
        let entry = entry.trim();
        if entry.is_empty() {
            continue;
        }
        let (key, value) = entry.split_once('=').ok_or_else(|| {
            format!("invalid option {entry:?} in --lora-overlay {name:?}: expected key=value")
        })?;
        let key = key.trim();
        let value = value.trim();
        match key {
            "slot" => {
                if slot.is_some() {
                    return Err(format!("duplicate slot option in --lora-overlay {name:?}"));
                }
                let parsed = value.parse::<usize>().map_err(|_| {
                    format!("invalid slot {value:?} in --lora-overlay {name:?}: expected non-negative integer")
                })?;
                slot = Some(parsed);
            }
            "scale" => {
                let wide = value.parse::<f64>().map_err(|_| {
                    format!("invalid scale {value:?} in --lora-overlay {name:?}: expected finite number")
                })?;
                let narrowed = crate::model::contract::narrow_core_parameter(wide).ok_or_else(
                    || format!("scale {value:?} in --lora-overlay {name:?} is outside finite FP32 range"),
                )?;
                if !(DEFAULT_LORA_SCALE_MIN..=DEFAULT_LORA_SCALE_MAX).contains(&narrowed) {
                    return Err(format!(
                        "scale {narrowed} in --lora-overlay {name:?} must be within [{DEFAULT_LORA_SCALE_MIN}, {DEFAULT_LORA_SCALE_MAX}]"
                    ));
                }
                scale = narrowed;
            }
            "alias" => {
                if value.is_empty() {
                    return Err(format!("empty alias in --lora-overlay {name:?}"));
                }
                if alias.is_some() {
                    return Err(format!("duplicate alias option in --lora-overlay {name:?}"));
                }
                alias = Some(value.to_owned());
            }
            "uncensored_alias" => {
                if value.is_empty() {
                    return Err(format!("empty uncensored_alias in --lora-overlay {name:?}"));
                }
                if uncensored_alias.is_some() {
                    return Err(format!(
                        "duplicate uncensored_alias option in --lora-overlay {name:?}"
                    ));
                }
                uncensored_alias = Some(value.to_owned());
            }
            "allowed_scales" => {
                if !allowed_scales.is_empty() {
                    return Err(format!(
                        "duplicate allowed_scales option in --lora-overlay {name:?}"
                    ));
                }
                for token in value.split('|') {
                    let token = token.trim();
                    if token.is_empty() {
                        return Err(format!(
                            "empty allowed_scales value in --lora-overlay {name:?}"
                        ));
                    }
                    let wide = token.parse::<f64>().map_err(|_| {
                        format!(
                            "invalid allowed_scales value {token:?} in --lora-overlay {name:?}"
                        )
                    })?;
                    let narrowed =
                        crate::model::contract::narrow_core_parameter(wide).ok_or_else(|| {
                            format!(
                                "allowed_scales value {token:?} in --lora-overlay {name:?} is outside finite FP32 range"
                            )
                        })?;
                    if !(DEFAULT_LORA_SCALE_MIN..=DEFAULT_LORA_SCALE_MAX).contains(&narrowed) {
                        return Err(format!(
                            "allowed_scales value {narrowed} in --lora-overlay {name:?} must be within [{DEFAULT_LORA_SCALE_MIN}, {DEFAULT_LORA_SCALE_MAX}]"
                        ));
                    }
                    if !allowed_scales
                        .iter()
                        .any(|v: &f32| v.to_bits() == narrowed.to_bits())
                    {
                        allowed_scales.push(narrowed);
                    }
                }
                if allowed_scales.is_empty() {
                    return Err(format!(
                        "allowed_scales in --lora-overlay {name:?} must list at least one value"
                    ));
                }
            }
            other => {
                return Err(format!(
                    "unknown option {other:?} in --lora-overlay {name:?}"
                ));
            }
        }
    }
    Ok(StartupLoraOverlay {
        name: name.to_owned(),
        path: PathBuf::from(path_str),
        slot,
        scale,
        alias,
        uncensored_alias,
        allowed_scales,
    })
}

fn validate_adapter_name(name: &str) -> Result<()> {
    if name.is_empty() || name.len() > 128 {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "adapter name must be 1..=128 characters",
        ));
    }
    if name == "." || name == ".." || name.contains("..") {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!("adapter name {name:?} must not contain path traversal segments"),
        ));
    }
    if !name
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!("adapter name {name:?} may only contain ASCII letters, digits, '.', '_', '-'"),
        ));
    }
    Ok(())
}

/// Canonical projection identifier (`0..8`) matching `lora_active_mask[K, L, 8]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(usize)]
pub enum LoraProjection {
    WqA = 0,
    Wkv = 1,
    WqB = 2,
    WoA = 3,
    WoB = 4,
    SharedW1 = 5,
    SharedW3 = 6,
    SharedW2 = 7,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShardingKind {
    Replicated,
    ColumnSharded,
    HeadGroupLocal,
    RowSharded,
}

impl LoraProjection {
    pub const ALL: [Self; LORA_PROJECTION_COUNT] = [
        Self::WqA,
        Self::Wkv,
        Self::WqB,
        Self::WoA,
        Self::WoB,
        Self::SharedW1,
        Self::SharedW3,
        Self::SharedW2,
    ];

    pub const fn id(self) -> usize {
        self as usize
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::WqA => "wq_a",
            Self::Wkv => "wkv",
            Self::WqB => "wq_b",
            Self::WoA => "wo_a",
            Self::WoB => "wo_b",
            Self::SharedW1 => "shared_w1",
            Self::SharedW3 => "shared_w3",
            Self::SharedW2 => "shared_w2",
        }
    }

    pub const fn sharding(self) -> ShardingKind {
        match self {
            Self::WqA | Self::Wkv => ShardingKind::Replicated,
            Self::WqB | Self::SharedW1 | Self::SharedW3 => ShardingKind::ColumnSharded,
            Self::WoA => ShardingKind::HeadGroupLocal,
            Self::WoB | Self::SharedW2 => ShardingKind::RowSharded,
        }
    }

    pub const fn buffer_names(self) -> (&'static str, &'static str) {
        match self {
            Self::WqA => ("lora_wq_a_a", "lora_wq_a_b"),
            Self::Wkv => ("lora_wkv_a", "lora_wkv_b"),
            Self::WqB => ("lora_wq_b_a", "lora_wq_b_b"),
            Self::WoA => ("lora_wo_a_a", "lora_wo_a_b"),
            Self::WoB => ("lora_wo_b_a", "lora_wo_b_b"),
            Self::SharedW1 => ("lora_shared_w1_a", "lora_shared_w1_b"),
            Self::SharedW3 => ("lora_shared_w3_a", "lora_shared_w3_b"),
            Self::SharedW2 => ("lora_shared_w2_a", "lora_shared_w2_b"),
        }
    }

    pub const fn full_buffer_names(self) -> (Option<&'static str>, Option<&'static str>) {
        match self {
            Self::WqB => (None, Some("lora_wq_b_full_b")),
            Self::WoA => (Some("lora_wo_a_full_a"), Some("lora_wo_a_full_b")),
            Self::WoB => (Some("lora_wo_b_full_a"), Some("lora_wo_b_full_b")),
            _ => (None, None),
        }
    }

    pub fn from_peft_suffix(suffix: &str) -> Option<Self> {
        match suffix {
            "attn.linears.wq_a" | "attn.wq_a" | "self_attn.q_a_proj" => Some(Self::WqA),
            "attn.linears.wkv" | "attn.wkv" | "self_attn.kv_a_proj_with_mqa" => Some(Self::Wkv),
            "attn.linears.wq_b" | "attn.wq_b" | "self_attn.q_b_proj" => Some(Self::WqB),
            "attn.linears.wo_a" | "attn.wo_a" | "self_attn.o_a_proj" => Some(Self::WoA),
            "attn.linears.wo_b" | "attn.wo_b" | "self_attn.o_b_proj" | "self_attn.o_proj" => {
                Some(Self::WoB)
            }
            "ffn.shared_experts.w1"
            | "ffn.shared_experts.gate_proj"
            | "mlp.shared_experts.w1"
            | "mlp.shared_experts.gate_proj" => Some(Self::SharedW1),
            "ffn.shared_experts.w3"
            | "ffn.shared_experts.up_proj"
            | "mlp.shared_experts.w3"
            | "mlp.shared_experts.up_proj" => Some(Self::SharedW3),
            "ffn.shared_experts.w2"
            | "ffn.shared_experts.down_proj"
            | "mlp.shared_experts.w2"
            | "mlp.shared_experts.down_proj" => Some(Self::SharedW2),
            _ => None,
        }
    }
}

/// Discovered local/global geometry of one exported LoRA projection buffer pair.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoraProjectionGeometry {
    pub projection: LoraProjection,
    pub in_local: usize,
    pub out_local: usize,
    pub in_global: usize,
    pub out_global: usize,
    pub rsa_layers: usize,
    pub has_full_a: bool,
    pub has_full_b: bool,
}

/// Exported LoRA slot geometry discovered from `ExecutionManifest.buffers`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoraGeometry {
    pub num_slots: usize,
    pub num_layers: usize,
    pub layer_start: usize,
    pub layer_end: usize,
    pub max_rank: usize,
    pub world_size: usize,
    pub has_layer_range_buffer: bool,
    pub projections: [Option<LoraProjectionGeometry>; LORA_PROJECTION_COUNT],
    pub total_vram_bytes: usize,
}

/// Exported dynamic 4-stream steering & ablation buffer geometry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SteeringGeometry {
    pub num_profiles: usize,
    pub has_global_active: bool,
    pub max_ablate: usize,
    pub num_layers: usize,
    pub num_streams: usize,
    pub hidden_size: usize,
    pub total_vram_bytes: usize,
}

/// Exported hot MoE router logit-bias buffer geometry (`obs_router_bias_*`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RouterBiasGeometry {
    pub num_profiles: usize,
    pub num_layers: usize,
    pub num_experts: usize,
    pub total_vram_bytes: usize,
}

/// Exported per-row untrusted-span buffer geometry (`obs_untrusted_*`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UntrustedSpanGeometry {
    pub request_capacity: usize,
    pub max_spans: usize,
    pub total_vram_bytes: usize,
}

/// Summary of one host-side Engram table available for CPU shadow/delta overlays.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct EngramTableSummary {
    pub layer: u16,
    pub heads: usize,
    pub head_dim: usize,
    pub rows: u64,
    pub encoding: &'static str,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub global_heads: Vec<u16>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub head_bounds: Vec<(u64, u64)>,
}

/// Aggregate host-side Engram overlay geometry discovered from loaded Engram bindings.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EngramOverlayGeometry {
    pub tables: Vec<EngramTableSummary>,
}

/// Exported dynamic lexotomy logit-bias buffer geometry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LexotomyGeometry {
    pub max_entries: usize,
    pub vocab_size: usize,
    pub total_vram_bytes: usize,
}

/// Aggregate exported overlay geometry auto-discovered from `ExecutionManifest.buffers`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OverlayGeometry {
    pub world_size: usize,
    pub lora: Option<LoraGeometry>,
    pub steering: Option<SteeringGeometry>,
    pub router_bias: Option<RouterBiasGeometry>,
    pub untrusted_spans: Option<UntrustedSpanGeometry>,
    pub lexotomy: Option<LexotomyGeometry>,
    pub engram: Option<EngramOverlayGeometry>,
}

fn find_buf<'a>(buffers: &'a [BufferDescriptor], name: &str) -> Option<&'a BufferDescriptor> {
    buffers.iter().find(|b| b.name == name)
}

fn expect_buf<'a>(
    buffers: &'a [BufferDescriptor],
    name: &str,
    dtype: Dtype,
    ndim: usize,
) -> Result<&'a BufferDescriptor> {
    let desc = find_buf(buffers, name).ok_or_else(|| {
        Error::execution(
            crate::ExecutionError::Manifest,
            format!("incomplete overlay buffer set: missing required buffer {name:?}"),
        )
    })?;
    if desc.dtype != dtype {
        return Err(Error::execution(
            crate::ExecutionError::Manifest,
            format!(
                "overlay buffer {name:?} expected dtype {dtype:?}, found {:?}",
                desc.dtype
            ),
        ));
    }
    if desc.shape.len() != ndim {
        return Err(Error::execution(
            crate::ExecutionError::Manifest,
            format!(
                "overlay buffer {name:?} expected rank-{ndim} shape, found {:?}",
                desc.shape
            ),
        ));
    }
    Ok(desc)
}

impl OverlayGeometry {
    /// Discover exported LoRA, dynamic steering, router bias, untrusted-span, and lexotomy
    /// overlay geometry from `ExecutionManifest.buffers`.
    pub fn discover(
        buffers: &[BufferDescriptor],
        world_size: usize,
        vocab_size: usize,
    ) -> Result<Self> {
        let world_size = world_size.max(1);
        let lora = discover_lora_geometry(buffers, world_size)?;
        let steering = discover_steering_geometry(buffers)?;
        let router_bias = discover_router_bias_geometry(buffers)?;
        let untrusted_spans = discover_untrusted_span_geometry(buffers)?;
        let lexotomy = discover_lexotomy_geometry(buffers, vocab_size)?;
        Ok(Self {
            world_size,
            lora,
            steering,
            router_bias,
            untrusted_spans,
            lexotomy,
            engram: None,
        })
    }
}

fn discover_lora_geometry(
    buffers: &[BufferDescriptor],
    world_size: usize,
) -> Result<Option<LoraGeometry>> {
    let has_any_control = find_buf(buffers, "lora_global_active").is_some()
        || find_buf(buffers, "lora_active_mask").is_some()
        || find_buf(buffers, "lora_slot_peft_scale").is_some();
    if !has_any_control {
        return Ok(None);
    }
    let global_active = expect_buf(buffers, "lora_global_active", Dtype::Int32, 1)?;
    if global_active.shape != [1] {
        return Err(Error::execution(
            crate::ExecutionError::Manifest,
            format!(
                "lora_global_active expected shape [1], found {:?}",
                global_active.shape
            ),
        ));
    }
    let mask = expect_buf(buffers, "lora_active_mask", Dtype::Int32, 3)?;
    let peft_scale = expect_buf(buffers, "lora_slot_peft_scale", Dtype::Float32, 3)?;
    if mask.shape != peft_scale.shape {
        return Err(Error::execution(
            crate::ExecutionError::Manifest,
            format!(
                "lora_active_mask shape {:?} disagrees with lora_slot_peft_scale shape {:?}",
                mask.shape, peft_scale.shape
            ),
        ));
    }
    let num_slots = mask.shape[0];
    let num_layers = mask.shape[1];
    let num_projs = mask.shape[2];
    if num_slots == 0 || num_layers == 0 || num_projs != LORA_PROJECTION_COUNT {
        return Err(Error::execution(
            crate::ExecutionError::Manifest,
            format!(
                "lora_active_mask shape {:?} must have K>=1, L>=1, P={LORA_PROJECTION_COUNT}",
                mask.shape
            ),
        ));
    }
    let has_layer_range_buffer = match find_buf(buffers, "lora_layer_range") {
        Some(buf) => {
            if buf.dtype != Dtype::Int32 || buf.shape != [2] {
                return Err(Error::execution(
                    crate::ExecutionError::Manifest,
                    format!(
                        "lora_layer_range expected int32[2], found {:?}{:?}",
                        buf.dtype, buf.shape
                    ),
                ));
            }
            true
        }
        None => false,
    };

    let mut total_vram_bytes = global_active
        .nbytes
        .saturating_add(mask.nbytes)
        .saturating_add(peft_scale.nbytes);
    if let Some(range_buf) = find_buf(buffers, "lora_layer_range") {
        total_vram_bytes = total_vram_bytes.saturating_add(range_buf.nbytes);
    }

    let mut max_rank: Option<usize> = None;
    let mut projections: [Option<LoraProjectionGeometry>; LORA_PROJECTION_COUNT] = Default::default();
    for proj in LoraProjection::ALL {
        let (a_name, b_name) = proj.buffer_names();
        let a_opt = find_buf(buffers, a_name);
        let b_opt = find_buf(buffers, b_name);
        match (a_opt, b_opt) {
            (None, None) => continue,
            (Some(_), None) | (None, Some(_)) => {
                return Err(Error::execution(
                    crate::ExecutionError::Manifest,
                    format!(
                        "incomplete LoRA projection pair ({a_name:?}, {b_name:?}): only one buffer is registered"
                    ),
                ));
            }
            (Some(a_buf), Some(b_buf)) => {
                if a_buf.dtype != Dtype::Bfloat16 || b_buf.dtype != Dtype::Bfloat16 {
                    return Err(Error::execution(
                        crate::ExecutionError::Manifest,
                        format!(
                            "LoRA projection {} buffers must be bfloat16",
                            proj.name()
                        ),
                    ));
                }
                if a_buf.shape.len() != 4 || b_buf.shape.len() != 4 {
                    return Err(Error::execution(
                        crate::ExecutionError::Manifest,
                        format!(
                            "LoRA projection {} buffers must be 4D [K, L, *, *]",
                            proj.name()
                        ),
                    ));
                }
                if a_buf.shape[0] != num_slots
                    || a_buf.shape[1] != num_layers
                    || b_buf.shape[0] != num_slots
                    || b_buf.shape[1] != num_layers
                {
                    return Err(Error::execution(
                        crate::ExecutionError::Manifest,
                        format!(
                            "LoRA projection {} slot/layer dimensions disagree with lora_active_mask",
                            proj.name()
                        ),
                    ));
                }
                let r_a = a_buf.shape[3];
                let r_b = b_buf.shape[2];
                if r_a == 0 || r_a != r_b {
                    return Err(Error::execution(
                        crate::ExecutionError::Manifest,
                        format!(
                            "LoRA projection {} has mismatched or zero rank ({r_a} vs {r_b})",
                            proj.name()
                        ),
                    ));
                }
                match max_rank {
                    Some(prev) if prev != r_a => {
                        return Err(Error::execution(
                            crate::ExecutionError::Manifest,
                            format!(
                                "LoRA projection {} max_rank {r_a} disagrees with {prev}",
                                proj.name()
                            ),
                        ));
                    }
                    None => max_rank = Some(r_a),
                    _ => {}
                }
                let in_local = a_buf.shape[2];
                let out_local = b_buf.shape[3];
                if in_local == 0 || out_local == 0 {
                    return Err(Error::execution(
                        crate::ExecutionError::Manifest,
                        format!("LoRA projection {} has zero dimension", proj.name()),
                    ));
                }
                let (full_a_name, full_b_name) = proj.full_buffer_names();
                let mut rsa_layers = 0usize;
                let mut has_full_a = false;
                let mut has_full_b = false;
                let mut full_a_dim: Option<usize> = None;
                let mut full_b_dim: Option<usize> = None;
                if let Some(name) = full_a_name
                    && let Some(full_a) = find_buf(buffers, name)
                {
                    if full_a.dtype != Dtype::Bfloat16
                        || full_a.shape.len() != 4
                        || full_a.shape[0] != num_slots
                        || full_a.shape[2] == 0
                        || full_a.shape[3] != r_a
                        || full_a.shape[1] == 0
                        || full_a.shape[1] > num_layers
                    {
                        return Err(Error::execution(
                            crate::ExecutionError::Manifest,
                            format!(
                                "row-sharded full LoRA buffer {name:?} shape {:?} does not match expected [{num_slots}, 1..={num_layers}, >0, {r_a}]",
                                full_a.shape
                            ),
                        ));
                    }
                    rsa_layers = full_a.shape[1];
                    has_full_a = true;
                    full_a_dim = Some(full_a.shape[2]);
                    total_vram_bytes = total_vram_bytes.saturating_add(full_a.nbytes);
                }
                if let Some(name) = full_b_name
                    && let Some(full_b) = find_buf(buffers, name)
                {
                    if full_b.dtype != Dtype::Bfloat16
                        || full_b.shape.len() != 4
                        || full_b.shape[0] != num_slots
                        || full_b.shape[2] != r_a
                        || full_b.shape[3] == 0
                        || full_b.shape[1] == 0
                        || full_b.shape[1] > num_layers
                    {
                        return Err(Error::execution(
                            crate::ExecutionError::Manifest,
                            format!(
                                "row-sharded full LoRA buffer {name:?} shape {:?} does not match expected [{num_slots}, 1..={num_layers}, {r_a}, >0]",
                                full_b.shape
                            ),
                        ));
                    }
                    if has_full_a && rsa_layers != full_b.shape[1] {
                        return Err(Error::execution(
                            crate::ExecutionError::Manifest,
                            format!(
                                "row-sharded full LoRA A/B layer counts disagree for {}",
                                proj.name()
                            ),
                        ));
                    }
                    rsa_layers = full_b.shape[1];
                    has_full_b = true;
                    full_b_dim = Some(full_b.shape[3]);
                    total_vram_bytes = total_vram_bytes.saturating_add(full_b.nbytes);
                }
                if (full_a_name.is_some() && full_b_name.is_some()) && (has_full_a != has_full_b) {
                    return Err(Error::execution(
                        crate::ExecutionError::Manifest,
                        format!(
                            "incomplete row-sharded full LoRA buffer pair for {}",
                            proj.name()
                        ),
                    ));
                }

                let resolve_sharded_axis =
                    |local: usize, full_dim: Option<usize>, label: &str| -> Result<usize> {
                        let capacity = local.checked_mul(world_size).ok_or_else(|| {
                            Error::execution(
                                crate::ExecutionError::Manifest,
                                format!("LoRA {label} dimension overflow"),
                            )
                        })?;
                        if let Some(full) = full_dim {
                            if full == 0 || full > capacity {
                                return Err(Error::execution(
                                    crate::ExecutionError::Manifest,
                                    format!(
                                        "row-sharded full LoRA {label} dim {full} for {} exceeds TP capacity {capacity} (local={local}, world_size={world_size})",
                                        proj.name()
                                    ),
                                ));
                            }
                            return Ok(full);
                        }
                        // When row-sharded full buffers are absent on non-power-of-two TP
                        // (e.g., TP=3 or TP=6), group-sharded attention projections use
                        // padded_partition(o_groups=8): local = ceil(8 / world_size) * group_width.
                        const CANONICAL_O_GROUPS: usize = 8;
                        if world_size > 1
                            && matches!(
                                proj,
                                LoraProjection::WqB | LoraProjection::WoA | LoraProjection::WoB
                            )
                            && CANONICAL_O_GROUPS % world_size != 0
                        {
                            let groups_per_rank = CANONICAL_O_GROUPS.div_ceil(world_size);
                            if local % groups_per_rank == 0 {
                                let group_width = local / groups_per_rank;
                                return group_width.checked_mul(CANONICAL_O_GROUPS).ok_or_else(
                                    || {
                                        Error::execution(
                                            crate::ExecutionError::Manifest,
                                            format!("LoRA {label} dimension overflow"),
                                        )
                                    },
                                );
                            }
                        }
                        Ok(capacity)
                    };

                let (in_global, out_global) = match proj.sharding() {
                    ShardingKind::Replicated => (in_local, out_local),
                    ShardingKind::ColumnSharded => (
                        in_local,
                        resolve_sharded_axis(out_local, full_b_dim, "column")?,
                    ),
                    ShardingKind::HeadGroupLocal => (
                        resolve_sharded_axis(in_local, full_a_dim, "input")?,
                        resolve_sharded_axis(out_local, full_b_dim, "output")?,
                    ),
                    ShardingKind::RowSharded => {
                        if let Some(full_out) = full_b_dim
                            && full_out != out_local
                        {
                            return Err(Error::execution(
                                crate::ExecutionError::Manifest,
                                format!(
                                    "row-sharded full LoRA output dim {full_out} for {} disagrees with replicated out_local {out_local}",
                                    proj.name()
                                ),
                            ));
                        }
                        (
                            resolve_sharded_axis(in_local, full_a_dim, "row")?,
                            out_local,
                        )
                    }
                };
                total_vram_bytes = total_vram_bytes
                    .saturating_add(a_buf.nbytes)
                    .saturating_add(b_buf.nbytes);

                projections[proj.id()] = Some(LoraProjectionGeometry {
                    projection: proj,
                    in_local,
                    out_local,
                    in_global,
                    out_global,
                    rsa_layers,
                    has_full_a,
                    has_full_b,
                });
            }
        }
    }
    let max_rank = max_rank.ok_or_else(|| {
        Error::execution(
            crate::ExecutionError::Manifest,
            "LoRA control buffers are registered without any projection weight buffers",
        )
    })?;
    Ok(Some(LoraGeometry {
        num_slots,
        num_layers,
        layer_start: 0,
        layer_end: num_layers - 1,
        max_rank,
        world_size,
        has_layer_range_buffer,
        projections,
        total_vram_bytes,
    }))
}

fn discover_steering_geometry(buffers: &[BufferDescriptor]) -> Result<Option<SteeringGeometry>> {
    let names = [
        "obs_steer_global_active",
        "obs_steer_flags",
        "obs_steer_ablate_dirs",
        "obs_steer_ablate_meta",
        "obs_steer_ablate_betas",
        "obs_steer_add_mask",
        "obs_steer_add_plain",
        "obs_steer_add_rms",
    ];
    let present = names.iter().filter(|n| find_buf(buffers, n).is_some()).count();
    if present == 0 {
        return Ok(None);
    }
    let flags = find_buf(buffers, "obs_steer_flags").ok_or_else(|| {
        Error::execution(
            crate::ExecutionError::Manifest,
            "incomplete overlay buffer set: missing required buffer \"obs_steer_flags\"",
        )
    })?;
    if flags.dtype != Dtype::Int32 {
        return Err(Error::execution(
            crate::ExecutionError::Manifest,
            format!(
                "overlay buffer \"obs_steer_flags\" expected dtype Int32, found {:?}",
                flags.dtype
            ),
        ));
    }
    if flags.shape.len() == 1 {
        if flags.shape != [2] {
            return Err(Error::execution(
                crate::ExecutionError::Manifest,
                format!("obs_steer_flags expected int32[2], found {:?}", flags.shape),
            ));
        }
        let has_global_active = match find_buf(buffers, "obs_steer_global_active") {
            Some(buf) => {
                if buf.dtype != Dtype::Int32 || buf.shape != [1] {
                    return Err(Error::execution(
                        crate::ExecutionError::Manifest,
                        format!(
                            "obs_steer_global_active expected int32[1], found {:?}{:?}",
                            buf.dtype, buf.shape
                        ),
                    ));
                }
                true
            }
            None => false,
        };
        let dirs = expect_buf(buffers, "obs_steer_ablate_dirs", Dtype::Float32, 2)?;
        let meta = expect_buf(buffers, "obs_steer_ablate_meta", Dtype::Int32, 2)?;
        let betas = expect_buf(buffers, "obs_steer_ablate_betas", Dtype::Float32, 2)?;
        let add_mask = expect_buf(buffers, "obs_steer_add_mask", Dtype::Int32, 1)?;
        let add_plain = expect_buf(buffers, "obs_steer_add_plain", Dtype::Float32, 3)?;
        let add_rms = expect_buf(buffers, "obs_steer_add_rms", Dtype::Float32, 3)?;

        let max_ablate = dirs.shape[0];
        let hidden_size = dirs.shape[1];
        let num_layers = add_mask.shape[0];
        let num_streams = betas.shape[1];
        if max_ablate == 0
            || hidden_size == 0
            || num_layers == 0
            || num_streams == 0
            || num_streams > 32
            || meta.shape != [max_ablate, 4]
            || betas.shape != [max_ablate, num_streams]
            || add_plain.shape != [num_layers, num_streams, hidden_size]
            || add_rms.shape != [num_layers, num_streams, hidden_size]
        {
            return Err(Error::execution(
                crate::ExecutionError::Manifest,
                "dynamic steering overlay buffer shapes are inconsistent",
            ));
        }
        let mut total_vram_bytes = [flags, dirs, meta, betas, add_mask, add_plain, add_rms]
            .iter()
            .fold(0usize, |acc, b| acc.saturating_add(b.nbytes));
        if let Some(ga) = find_buf(buffers, "obs_steer_global_active") {
            total_vram_bytes = total_vram_bytes.saturating_add(ga.nbytes);
        }
        return Ok(Some(SteeringGeometry {
            num_profiles: 1,
            has_global_active,
            max_ablate,
            num_layers,
            num_streams,
            hidden_size,
            total_vram_bytes,
        }));
    }

    if flags.shape.len() != 2 || flags.shape[0] == 0 || flags.shape[1] != 2 {
        return Err(Error::execution(
            crate::ExecutionError::Manifest,
            format!(
                "obs_steer_flags expected int32[2] or int32[P, 2], found {:?}",
                flags.shape
            ),
        ));
    }
    let num_profiles = flags.shape[0];
    let global_active = expect_buf(buffers, "obs_steer_global_active", Dtype::Int32, 1)?;
    if global_active.shape != [1] {
        return Err(Error::execution(
            crate::ExecutionError::Manifest,
            format!(
                "obs_steer_global_active expected int32[1], found {:?}",
                global_active.shape
            ),
        ));
    }
    let dirs = expect_buf(buffers, "obs_steer_ablate_dirs", Dtype::Float32, 3)?;
    let meta = expect_buf(buffers, "obs_steer_ablate_meta", Dtype::Int32, 3)?;
    let betas = expect_buf(buffers, "obs_steer_ablate_betas", Dtype::Float32, 3)?;
    let add_mask = expect_buf(buffers, "obs_steer_add_mask", Dtype::Int32, 2)?;
    let add_plain = expect_buf(buffers, "obs_steer_add_plain", Dtype::Float32, 4)?;
    let add_rms = expect_buf(buffers, "obs_steer_add_rms", Dtype::Float32, 4)?;

    let max_ablate = dirs.shape[1];
    let hidden_size = dirs.shape[2];
    let num_layers = add_mask.shape[1];
    let num_streams = betas.shape[2];
    if max_ablate == 0
        || hidden_size == 0
        || num_layers == 0
        || num_streams == 0
        || num_streams > 32
        || dirs.shape != [num_profiles, max_ablate, hidden_size]
        || meta.shape != [num_profiles, max_ablate, 4]
        || betas.shape != [num_profiles, max_ablate, num_streams]
        || add_mask.shape != [num_profiles, num_layers]
        || add_plain.shape != [num_profiles, num_layers, num_streams, hidden_size]
        || add_rms.shape != [num_profiles, num_layers, num_streams, hidden_size]
    {
        return Err(Error::execution(
            crate::ExecutionError::Manifest,
            "multi-profile dynamic steering overlay buffer shapes are inconsistent",
        ));
    }
    let total_vram_bytes = [
        global_active,
        flags,
        dirs,
        meta,
        betas,
        add_mask,
        add_plain,
        add_rms,
    ]
    .iter()
    .fold(0usize, |acc, b| acc.saturating_add(b.nbytes));
    Ok(Some(SteeringGeometry {
        num_profiles,
        has_global_active: true,
        max_ablate,
        num_layers,
        num_streams,
        hidden_size,
        total_vram_bytes,
    }))
}

fn discover_router_bias_geometry(buffers: &[BufferDescriptor]) -> Result<Option<RouterBiasGeometry>> {
    let names = [
        "obs_router_bias_enable",
        "obs_router_bias_active",
        "obs_router_bias_table",
    ];
    let present = names.iter().filter(|n| find_buf(buffers, n).is_some()).count();
    if present == 0 {
        return Ok(None);
    }
    let enable = expect_buf(buffers, "obs_router_bias_enable", Dtype::Int32, 1)?;
    if enable.shape != [1] {
        return Err(Error::execution(
            crate::ExecutionError::Manifest,
            format!(
                "obs_router_bias_enable expected int32[1], found {:?}",
                enable.shape
            ),
        ));
    }
    let active = expect_buf(buffers, "obs_router_bias_active", Dtype::Int32, 2)?;
    let table = expect_buf(buffers, "obs_router_bias_table", Dtype::Bfloat16, 3)?;
    let num_profiles = active.shape[0];
    let num_layers = active.shape[1];
    let num_experts = table.shape[2];
    if num_profiles == 0
        || num_layers == 0
        || num_experts == 0
        || table.shape != [num_profiles, num_layers, num_experts]
    {
        return Err(Error::execution(
            crate::ExecutionError::Manifest,
            format!(
                "router bias buffer shapes are inconsistent: active={:?}, table={:?}",
                active.shape, table.shape
            ),
        ));
    }
    let total_vram_bytes = enable
        .nbytes
        .saturating_add(active.nbytes)
        .saturating_add(table.nbytes);
    Ok(Some(RouterBiasGeometry {
        num_profiles,
        num_layers,
        num_experts,
        total_vram_bytes,
    }))
}

pub(crate) fn discover_untrusted_span_geometry(
    buffers: &[BufferDescriptor],
) -> Result<Option<UntrustedSpanGeometry>> {
    let names = [
        "obs_untrusted_active",
        "obs_untrusted_span_counts",
        "obs_untrusted_spans",
    ];
    let present = names.iter().filter(|n| find_buf(buffers, n).is_some()).count();
    if present == 0 {
        return Ok(None);
    }
    let active = expect_buf(buffers, "obs_untrusted_active", Dtype::Int32, 1)?;
    if active.shape != [1] {
        return Err(Error::execution(
            crate::ExecutionError::Manifest,
            format!(
                "obs_untrusted_active expected int32[1], found {:?}",
                active.shape
            ),
        ));
    }
    let counts = expect_buf(buffers, "obs_untrusted_span_counts", Dtype::Int32, 1)?;
    let spans = expect_buf(buffers, "obs_untrusted_spans", Dtype::Int32, 3)?;
    let request_capacity = counts.shape[0];
    let max_spans = spans.shape[1];
    if request_capacity == 0
        || max_spans == 0
        || spans.shape != [request_capacity, max_spans, 2]
    {
        return Err(Error::execution(
            crate::ExecutionError::Manifest,
            format!(
                "untrusted span buffer shapes are inconsistent: counts={:?}, spans={:?}",
                counts.shape, spans.shape
            ),
        ));
    }
    let total_vram_bytes = active
        .nbytes
        .saturating_add(counts.nbytes)
        .saturating_add(spans.nbytes);
    Ok(Some(UntrustedSpanGeometry {
        request_capacity,
        max_spans,
        total_vram_bytes,
    }))
}

fn discover_lexotomy_geometry(
    buffers: &[BufferDescriptor],
    vocab_size: usize,
) -> Result<Option<LexotomyGeometry>> {
    let names = [
        "obs_lexotomy_count",
        "obs_lexotomy_ids",
        "obs_lexotomy_biases",
    ];
    let present = names.iter().filter(|n| find_buf(buffers, n).is_some()).count();
    if present == 0 {
        return Ok(None);
    }
    let count = expect_buf(buffers, "obs_lexotomy_count", Dtype::Int32, 1)?;
    if count.shape != [1] {
        return Err(Error::execution(
            crate::ExecutionError::Manifest,
            format!(
                "obs_lexotomy_count expected int32[1], found {:?}",
                count.shape
            ),
        ));
    }
    let ids = expect_buf(buffers, "obs_lexotomy_ids", Dtype::Int32, 1)?;
    let biases = expect_buf(buffers, "obs_lexotomy_biases", Dtype::Float32, 1)?;
    if ids.shape[0] == 0 || ids.shape != biases.shape {
        return Err(Error::execution(
            crate::ExecutionError::Manifest,
            format!(
                "obs_lexotomy_ids {:?} and obs_lexotomy_biases {:?} must share non-zero length",
                ids.shape, biases.shape
            ),
        ));
    }
    let total_vram_bytes = count
        .nbytes
        .saturating_add(ids.nbytes)
        .saturating_add(biases.nbytes);
    Ok(Some(LexotomyGeometry {
        max_entries: ids.shape[0],
        vocab_size,
        total_vram_bytes,
    }))
}

/// Optional PEFT / native `adapter_config.json` fields affecting LoRA scaling and rank checks.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct AdapterConfig {
    #[serde(default)]
    pub r: Option<usize>,
    #[serde(default)]
    pub rank: Option<usize>,
    #[serde(default)]
    pub lora_alpha: Option<f32>,
    #[serde(default)]
    pub lora_scale: Option<f32>,
    #[serde(default)]
    pub use_rslora: Option<bool>,
    #[serde(default)]
    pub fan_in_fan_out: Option<bool>,
    #[serde(default)]
    pub use_dora: Option<bool>,
    #[serde(default)]
    pub alpha_pattern: BTreeMap<String, f32>,
    #[serde(default)]
    pub rank_pattern: BTreeMap<String, usize>,
}

/// One validated LoRA matrix pair `(A[r, in_global], B[out_global, r])` converted to BF16 bits.
#[derive(Clone, Debug)]
pub struct ParsedLoraMatrixPair {
    pub layer: usize,
    pub projection: LoraProjection,
    pub rank: usize,
    pub peft_scale: f32,
    pub in_global: usize,
    pub out_global: usize,
    /// Row-major `BF16` bits `[rank, in_global]`.
    pub a_bf16: Vec<u16>,
    /// Row-major `BF16` bits `[out_global, rank]`.
    pub b_bf16: Vec<u16>,
}

/// Validated PEFT adapter ready for TP sharding and multi-rank upload.
#[derive(Clone, Debug)]
pub struct ParsedLoraAdapter {
    pub safetensors_sha256: [u8; 32],
    pub effective_digest: [u8; 32],
    pub pairs: Vec<ParsedLoraMatrixPair>,
    pub max_adapter_rank: usize,
    pub active_tensor_bytes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LoraMatrixSide {
    A,
    B,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SafetensorsDtype {
    Bf16,
    F16,
    F32,
}

impl SafetensorsDtype {
    fn parse(raw: &str) -> Result<Self> {
        match raw {
            "BF16" => Ok(Self::Bf16),
            "F16" => Ok(Self::F16),
            "F32" => Ok(Self::F32),
            other => Err(Error::admission(
                AdmissionError::Invalid,
                format!("unsupported safetensors LoRA dtype {other:?} (expected BF16, F16, or F32)"),
            )),
        }
    }

    const fn byte_width(self) -> usize {
        match self {
            Self::Bf16 | Self::F16 => 2,
            Self::F32 => 4,
        }
    }
}

/// Round-to-nearest-even FP32 -> IEEE BF16 conversion, rejecting non-finite values fail-closed.
pub(crate) fn f32_to_bf16_bits(val: f32) -> Result<u16> {
    if !val.is_finite() {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "LoRA weight contains non-finite (NaN/Inf) value",
        ));
    }
    let bits = val.to_bits();
    let rounding_bias = 0x7FFF_u32 + ((bits >> 16) & 1);
    let rounded = (bits.wrapping_add(rounding_bias) >> 16) as u16;
    if (rounded & 0x7F80) == 0x7F80 {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "LoRA weight overflows finite BF16 range",
        ));
    }
    Ok(rounded)
}

/// IEEE 754 binary16 -> FP32 conversion, rejecting non-finite values fail-closed.
pub(crate) fn f16_to_f32(bits: u16) -> Result<f32> {
    let sign = u32::from((bits >> 15) & 1);
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    if exp == 0x1F {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "LoRA F16 weight contains non-finite (NaN/Inf) value",
        ));
    }
    if exp == 0 {
        if mant == 0 {
            return Ok(f32::from_bits(sign << 31));
        }
        // Subnormal F16: (-1)^sign * mant * 2^-24
        let magnitude = (mant as f32) * (1.0_f32 / ((1u32 << 24) as f32));
        return Ok(if sign != 0 { -magnitude } else { magnitude });
    }
    let f32_exp = exp + (127 - 15);
    let f32_mant = mant << 13;
    Ok(f32::from_bits((sign << 31) | (f32_exp << 23) | f32_mant))
}

fn decode_tensor_to_bf16(raw: &[u8], dtype: SafetensorsDtype, count: usize) -> Result<Vec<u16>> {
    let mut out = Vec::with_capacity(count);
    match dtype {
        SafetensorsDtype::Bf16 => {
            for chunk in raw.chunks_exact(2) {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                if (bits & 0x7F80) == 0x7F80 {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        "LoRA BF16 weight contains non-finite (NaN/Inf) value",
                    ));
                }
                out.push(bits);
            }
        }
        SafetensorsDtype::F16 => {
            for chunk in raw.chunks_exact(2) {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                let val = f16_to_f32(bits)?;
                out.push(f32_to_bf16_bits(val)?);
            }
        }
        SafetensorsDtype::F32 => {
            for chunk in raw.chunks_exact(4) {
                let val = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                out.push(f32_to_bf16_bits(val)?);
            }
        }
    }
    Ok(out)
}

/// Parse a PEFT or native-blocks tensor key into
/// `(layer, projection, A/B side, native_matmul_layout, canonical_module_key)`.
///
/// - Standard PEFT (`native_matmul_layout = false`):
///   `[base_model.model.][language_model.][model.]layers.<L>.<proj>.lora_{A,B}[.<adapter>].weight`
///   with shapes `A: [r, in]`, `B: [out, r]`.
/// - Native matmul format (`native_matmul_layout = true`, e.g. native `[in, r]` / `[r, out]` checkpoints):
///   `[base_model.model.][language_model.][model.]blocks.<L>.<proj>.lora_{a,b}`
///   with shapes `A: [in, r]`, `B: [r, out]`.
///
/// Fail-closed: rejects any unrecognized prefix, projection suffix, or trailing segment.
fn parse_peft_tensor_key(
    key: &str,
) -> Result<(usize, LoraProjection, LoraMatrixSide, bool, String)> {
    let after_base = key.strip_prefix("base_model.model.").unwrap_or(key);
    let after_lm = after_base
        .strip_prefix("language_model.")
        .unwrap_or(after_base);
    let (rest, is_blocks_prefix) = if let Some(r) = after_lm.strip_prefix("model.layers.") {
        (r, false)
    } else if let Some(r) = after_lm.strip_prefix("layers.") {
        (r, false)
    } else if let Some(r) = after_lm.strip_prefix("model.blocks.") {
        (r, true)
    } else if let Some(r) = after_lm.strip_prefix("blocks.") {
        (r, true)
    } else {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!("unrecognized LoRA tensor key prefix: {key:?}"),
        ));
    };
    let (layer_str, after_layer) = rest.split_once('.').ok_or_else(|| {
        Error::admission(
            AdmissionError::Invalid,
            format!("malformed LoRA tensor key (missing layer index): {key:?}"),
        )
    })?;
    let layer = layer_str.parse::<usize>().map_err(|_| {
        Error::admission(
            AdmissionError::Invalid,
            format!("invalid layer index {layer_str:?} in LoRA tensor key {key:?}"),
        )
    })?;
    let (proj_suffix, side, native_matmul_layout) =
        if !is_blocks_prefix && let Some(without_weight) = after_layer.strip_suffix(".weight") {
            if let Some(prefix) = without_weight.strip_suffix(".lora_A") {
                (prefix, LoraMatrixSide::A, false)
            } else if let Some(prefix) = without_weight.strip_suffix(".lora_B") {
                (prefix, LoraMatrixSide::B, false)
            } else if let Some((prefix, adapter_name)) = without_weight.rsplit_once(".lora_A.")
                && !adapter_name.is_empty()
                && !adapter_name.contains('.')
            {
                (prefix, LoraMatrixSide::A, false)
            } else if let Some((prefix, adapter_name)) = without_weight.rsplit_once(".lora_B.")
                && !adapter_name.is_empty()
                && !adapter_name.contains('.')
            {
                (prefix, LoraMatrixSide::B, false)
            } else {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    format!("unrecognized LoRA tensor suffix in key {key:?}"),
                ));
            }
        } else if is_blocks_prefix {
            if let Some(prefix) = after_layer.strip_suffix(".lora_a") {
                (prefix, LoraMatrixSide::A, true)
            } else if let Some(prefix) = after_layer.strip_suffix(".lora_b") {
                (prefix, LoraMatrixSide::B, true)
            } else {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    format!("unrecognized LoRA tensor suffix in key {key:?}"),
                ));
            }
        } else {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!("unrecognized LoRA tensor suffix in key {key:?}"),
            ));
        };
    let projection = LoraProjection::from_peft_suffix(proj_suffix).ok_or_else(|| {
        Error::admission(
            AdmissionError::Invalid,
            format!("unsupported LoRA projection suffix {proj_suffix:?} in key {key:?}"),
        )
    })?;
    Ok((
        layer,
        projection,
        side,
        native_matmul_layout,
        format!("layers.{layer}.{proj_suffix}"),
    ))
}

fn transpose_2d_u16(src: &[u16], rows: usize, cols: usize) -> Vec<u16> {
    let mut dst = vec![0u16; rows * cols];
    for r in 0..rows {
        let row_off = r * cols;
        for c in 0..cols {
            dst[c * rows + r] = src[row_off + c];
        }
    }
    dst
}

fn lookup_pattern_value<T: Copy>(
    pattern: &BTreeMap<String, T>,
    module_key: &str,
    projection: LoraProjection,
) -> Option<T> {
    if pattern.is_empty() {
        return None;
    }
    let blocks_alt = module_key
        .strip_prefix("layers.")
        .map(|rest| format!("blocks.{rest}"));
    let keys = [Some(module_key), blocks_alt.as_deref()];
    for key in keys.into_iter().flatten() {
        if let Some(&val) = pattern.get(key) {
            return Some(val);
        }
    }
    // Check suffix match (PEFT `alpha_pattern` / `rank_pattern` matches trailing module names).
    let mut best: Option<(usize, T)> = None;
    for key in keys.into_iter().flatten() {
        for (pat, &val) in pattern {
            if key.ends_with(pat)
                && (key.len() == pat.len()
                    || key
                        .as_bytes()
                        .get(key.len() - pat.len() - 1)
                        .copied()
                        == Some(b'.'))
            {
                if best.is_none_or(|(len, _)| pat.len() > len) {
                    best = Some((pat.len(), val));
                }
            }
        }
    }
    if let Some((_, val)) = best {
        return Some(val);
    }
    pattern.get(projection.name()).copied()
}

/// Strictly parse and validate a `.safetensors` PEFT LoRA adapter against exported `LoraGeometry`.
pub fn parse_and_validate_safetensors(
    bytes: &[u8],
    adapter_config: Option<&AdapterConfig>,
    geometry: &LoraGeometry,
) -> Result<ParsedLoraAdapter> {
    if bytes.len() < 8 {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "safetensors file is shorter than the 8-byte header length prefix",
        ));
    }
    if bytes.len() > MAX_SAFETENSORS_FILE_BYTES {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!(
                "safetensors file size {} exceeds maximum {}",
                bytes.len(),
                MAX_SAFETENSORS_FILE_BYTES
            ),
        ));
    }
    let header_len_u64 = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
    let header_len = usize::try_from(header_len_u64).map_err(|_| {
        Error::admission(AdmissionError::Invalid, "safetensors header length overflow")
    })?;
    if header_len == 0 || header_len > MAX_SAFETENSORS_HEADER_BYTES {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!(
                "safetensors header length {header_len} is outside 1..={MAX_SAFETENSORS_HEADER_BYTES}"
            ),
        ));
    }
    let data_start = 8usize.checked_add(header_len).ok_or_else(|| {
        Error::admission(AdmissionError::Invalid, "safetensors header offset overflow")
    })?;
    if data_start > bytes.len() {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!(
                "safetensors header length {header_len} exceeds file size {}",
                bytes.len()
            ),
        ));
    }
    let _ = std::str::from_utf8(&bytes[8..data_start]).map_err(|_| {
        Error::admission(
            AdmissionError::Invalid,
            "safetensors header is not valid UTF-8",
        )
    })?;
    let header_json: Value =
        parse_admin_json_error(&bytes[8..data_start], "safetensors header JSON")?;
    let header_obj = header_json.as_object().ok_or_else(|| {
        Error::admission(
            AdmissionError::Invalid,
            "safetensors header must be a JSON object",
        )
    })?;
    let data_section = &bytes[data_start..];

    if let Some(cfg) = adapter_config {
        if cfg.fan_in_fan_out == Some(true) {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "fan_in_fan_out LoRA adapters are not supported",
            ));
        }
        if cfg.use_dora == Some(true) {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "use_dora LoRA adapters are not supported",
            ));
        }
    }

    struct SideTensor {
        shape: [usize; 2],
        bf16: Vec<u16>,
        module_key: String,
        native_matmul_layout: bool,
    }

    let mut side_a: BTreeMap<(usize, LoraProjection), SideTensor> = BTreeMap::new();
    let mut side_b: BTreeMap<(usize, LoraProjection), SideTensor> = BTreeMap::new();
    for (key, entry) in header_obj {
        if key == "__metadata__" {
            continue;
        }
        let (layer, projection, side, native_matmul_layout, module_key) =
            parse_peft_tensor_key(key)?;
        if layer < geometry.layer_start || layer > geometry.layer_end {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "LoRA tensor {key:?} targets layer {layer}, outside exported range {}..={}",
                    geometry.layer_start, geometry.layer_end
                ),
            ));
        }
        let proj_geom = geometry.projections[projection.id()].as_ref().ok_or_else(|| {
            Error::admission(
                AdmissionError::Invalid,
                format!(
                    "LoRA tensor {key:?} targets projection {}, which is not exported in this model core",
                    projection.name()
                ),
            )
        })?;
        let obj = entry.as_object().ok_or_else(|| {
            Error::admission(
                AdmissionError::Invalid,
                format!("safetensors entry {key:?} must be a JSON object"),
            )
        })?;
        let dtype_str = obj
            .get("dtype")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                Error::admission(
                    AdmissionError::Invalid,
                    format!("safetensors entry {key:?} missing string dtype"),
                )
            })?;
        let dtype = SafetensorsDtype::parse(dtype_str)?;
        let shape_arr = obj
            .get("shape")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                Error::admission(
                    AdmissionError::Invalid,
                    format!("safetensors entry {key:?} missing shape array"),
                )
            })?;
        if shape_arr.len() != 2 {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!("LoRA tensor {key:?} must be 2D, found shape {shape_arr:?}"),
            ));
        }
        let d0 = shape_arr[0]
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .filter(|&v| v > 0)
            .ok_or_else(|| {
                Error::admission(
                    AdmissionError::Invalid,
                    format!("LoRA tensor {key:?} has invalid dim 0"),
                )
            })?;
        let d1 = shape_arr[1]
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .filter(|&v| v > 0)
            .ok_or_else(|| {
                Error::admission(
                    AdmissionError::Invalid,
                    format!("LoRA tensor {key:?} has invalid dim 1"),
                )
            })?;
        match (side, native_matmul_layout) {
            (LoraMatrixSide::A, false) => {
                if d0 > geometry.max_rank {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        format!(
                            "LoRA tensor {key:?} rank {d0} exceeds exported max_rank {}",
                            geometry.max_rank
                        ),
                    ));
                }
                if d1 != proj_geom.in_global {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        format!(
                            "LoRA tensor {key:?} input dimension {d1} does not match expected {} for {}",
                            proj_geom.in_global,
                            projection.name()
                        ),
                    ));
                }
            }
            (LoraMatrixSide::A, true) => {
                if d0 != proj_geom.in_global {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        format!(
                            "LoRA tensor {key:?} input dimension {d0} does not match expected {} for {}",
                            proj_geom.in_global,
                            projection.name()
                        ),
                    ));
                }
                if d1 > geometry.max_rank {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        format!(
                            "LoRA tensor {key:?} rank {d1} exceeds exported max_rank {}",
                            geometry.max_rank
                        ),
                    ));
                }
            }
            (LoraMatrixSide::B, false) => {
                if d0 != proj_geom.out_global {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        format!(
                            "LoRA tensor {key:?} output dimension {d0} does not match expected {} for {}",
                            proj_geom.out_global,
                            projection.name()
                        ),
                    ));
                }
                if d1 > geometry.max_rank {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        format!(
                            "LoRA tensor {key:?} rank {d1} exceeds exported max_rank {}",
                            geometry.max_rank
                        ),
                    ));
                }
            }
            (LoraMatrixSide::B, true) => {
                if d0 > geometry.max_rank {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        format!(
                            "LoRA tensor {key:?} rank {d0} exceeds exported max_rank {}",
                            geometry.max_rank
                        ),
                    ));
                }
                if d1 != proj_geom.out_global {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        format!(
                            "LoRA tensor {key:?} output dimension {d1} does not match expected {} for {}",
                            proj_geom.out_global,
                            projection.name()
                        ),
                    ));
                }
            }
        }
        let offsets = obj
            .get("data_offsets")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                Error::admission(
                    AdmissionError::Invalid,
                    format!("safetensors entry {key:?} missing data_offsets"),
                )
            })?;
        if offsets.len() != 2 {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!("safetensors entry {key:?} data_offsets must have 2 elements"),
            ));
        }
        let start = offsets[0]
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| {
                Error::admission(
                    AdmissionError::Invalid,
                    format!("safetensors entry {key:?} invalid start offset"),
                )
            })?;
        let end = offsets[1]
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| {
                Error::admission(
                    AdmissionError::Invalid,
                    format!("safetensors entry {key:?} invalid end offset"),
                )
            })?;
        let elem_count = d0.checked_mul(d1).ok_or_else(|| {
            Error::admission(AdmissionError::Invalid, "LoRA tensor element count overflow")
        })?;
        let expected_bytes = elem_count.checked_mul(dtype.byte_width()).ok_or_else(|| {
            Error::admission(AdmissionError::Invalid, "LoRA tensor byte size overflow")
        })?;
        if start > end || end > data_section.len() || (end - start) != expected_bytes {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "safetensors entry {key:?} data_offsets [{start}, {end}] invalid for {expected_bytes} bytes in {}-byte payload",
                    data_section.len()
                ),
            ));
        }
        let raw_bf16 = decode_tensor_to_bf16(&data_section[start..end], dtype, elem_count)?;
        // Normalize native matmul tensors (`A: [in, r]`, `B: [r, out]`) to canonical PEFT
        // layout (`A: [r, in]`, `B: [out, r]`) consumed by `shard_adapter_for_ranks`.
        let (canonical_shape, bf16) = if native_matmul_layout {
            ([d1, d0], transpose_2d_u16(&raw_bf16, d0, d1))
        } else {
            ([d0, d1], raw_bf16)
        };
        let target_map = match side {
            LoraMatrixSide::A => &mut side_a,
            LoraMatrixSide::B => &mut side_b,
        };
        if target_map
            .insert(
                (layer, projection),
                SideTensor {
                    shape: canonical_shape,
                    bf16,
                    module_key,
                    native_matmul_layout,
                },
            )
            .is_some()
        {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "duplicate LoRA tensor for layer {layer} projection {} side {side:?}",
                    projection.name()
                ),
            ));
        }
    }

    if side_a.is_empty() && side_b.is_empty() {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "safetensors file contains no LoRA adapter tensors",
        ));
    }
    if side_a.len() != side_b.len() {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "safetensors file has unpaired lora_A / lora_B tensors",
        ));
    }

    let safetensors_sha256: [u8; 32] = Sha256::digest(bytes).into();
    let use_rslora = adapter_config.and_then(|c| c.use_rslora).unwrap_or(false);
    let mut effective_hasher = Sha256::new();
    effective_hasher.update(b"flare-lora-slot-v1\0");
    effective_hasher.update(safetensors_sha256);

    let mut pairs = Vec::with_capacity(side_a.len());
    let mut max_adapter_rank = 0usize;
    let mut active_tensor_bytes = 0usize;

    for ((layer, projection), a) in side_a {
        let Some(b) = side_b.remove(&(layer, projection)) else {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "missing lora_B tensor for layer {layer} projection {}",
                    projection.name()
                ),
            ));
        };
        if a.native_matmul_layout != b.native_matmul_layout {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "mixed PEFT and native LoRA key formats for layer {layer} projection {}",
                    projection.name()
                ),
            ));
        }
        let rank = a.shape[0];
        if rank != b.shape[1] {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "rank mismatch between lora_A ({rank}) and lora_B ({}) for layer {layer} projection {}",
                    b.shape[1],
                    projection.name()
                ),
            ));
        }
        if let Some(cfg) = adapter_config {
            let expected_rank = lookup_pattern_value(&cfg.rank_pattern, &a.module_key, projection)
                .or(cfg.r)
                .or(cfg.rank);
            if let Some(expected_rank) = expected_rank
                && expected_rank != rank
            {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    format!(
                        "adapter_config.json specifies rank {expected_rank} for {}, but tensor has rank {rank}",
                        a.module_key
                    ),
                ));
            }
        }
        let explicit_alpha = adapter_config.and_then(|cfg| {
            lookup_pattern_value(&cfg.alpha_pattern, &a.module_key, projection).or(cfg.lora_alpha)
        });
        let peft_scale = if let Some(alpha) = explicit_alpha {
            if !alpha.is_finite() {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    format!("non-finite lora_alpha for {}", a.module_key),
                ));
            }
            if use_rslora {
                alpha / (rank as f32).sqrt()
            } else {
                alpha / (rank as f32)
            }
        } else if let Some(direct_scale) = adapter_config.and_then(|cfg| cfg.lora_scale) {
            direct_scale
        } else {
            1.0
        };
        if !peft_scale.is_finite() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!("non-finite PEFT scale for {}", a.module_key),
            ));
        }
        let peft_scale = crate::model::contract::canonical_core_parameter(peft_scale);
        effective_hasher.update((layer as u64).to_le_bytes());
        effective_hasher.update([projection.id() as u8]);
        effective_hasher.update((rank as u64).to_le_bytes());
        effective_hasher.update(peft_scale.to_bits().to_le_bytes());

        max_adapter_rank = max_adapter_rank.max(rank);
        active_tensor_bytes = active_tensor_bytes
            .saturating_add(a.bf16.len().saturating_mul(2))
            .saturating_add(b.bf16.len().saturating_mul(2));
        pairs.push(ParsedLoraMatrixPair {
            layer,
            projection,
            rank,
            peft_scale,
            in_global: a.shape[1],
            out_global: b.shape[0],
            a_bf16: a.bf16,
            b_bf16: b.bf16,
        });
    }
    if !side_b.is_empty() {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "safetensors file has unpaired lora_B tensors",
        ));
    }

    Ok(ParsedLoraAdapter {
        safetensors_sha256,
        effective_digest: effective_hasher.finalize().into(),
        pairs,
        max_adapter_rank,
        active_tensor_bytes,
    })
}

/// Transpose `[r, in_global]` column slice `col_start..col_start+in_local` into zero-padded
/// BF16 LE bytes of shape `[in_local, max_rank]`, zero-padding any tail columns `>= in_global`.
fn pack_a_shard_bf16_le(
    a_bf16: &[u16],
    rank: usize,
    in_global: usize,
    col_start: usize,
    in_local: usize,
    max_rank: usize,
) -> Vec<u8> {
    let mut out = vec![0u8; in_local * max_rank * 2];
    for i in 0..in_local {
        let src_col = col_start + i;
        if src_col >= in_global {
            break;
        }
        let dst_row = i * max_rank;
        for k in 0..rank {
            let bits = a_bf16[k * in_global + src_col];
            let byte_off = (dst_row + k) * 2;
            out[byte_off..byte_off + 2].copy_from_slice(&bits.to_le_bytes());
        }
    }
    out
}

/// Transpose `[out_global, r]` row slice `row_start..row_start+out_local` into zero-padded
/// BF16 LE bytes of shape `[max_rank, out_local]`, zero-padding any tail rows `>= out_global`.
fn pack_b_shard_bf16_le(
    b_bf16: &[u16],
    rank: usize,
    out_global: usize,
    row_start: usize,
    out_local: usize,
    max_rank: usize,
) -> Vec<u8> {
    let mut out = vec![0u8; max_rank * out_local * 2];
    for k in 0..rank {
        let dst_row = k * out_local;
        for o in 0..out_local {
            let src_row = row_start + o;
            if src_row >= out_global {
                break;
            }
            let bits = b_bf16[src_row * rank + k];
            let byte_off = (dst_row + o) * 2;
            out[byte_off..byte_off + 2].copy_from_slice(&bits.to_le_bytes());
        }
    }
    out
}

/// Build per-rank `OwnedUpload` payloads for loading `adapter` into `slot` across all ranks
/// `0..geometry.world_size`.
pub fn shard_adapter_for_ranks(
    adapter: &ParsedLoraAdapter,
    geometry: &LoraGeometry,
    slot: usize,
) -> Result<Vec<Vec<OwnedUpload>>> {
    if slot >= geometry.num_slots {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!(
                "LoRA slot {slot} exceeds exported slot count {}",
                geometry.num_slots
            ),
        ));
    }
    let world_size = geometry.world_size;
    let num_layers = geometry.num_layers;
    let max_rank = geometry.max_rank;
    let mut per_rank: Vec<Vec<OwnedUpload>> = (0..world_size).map(|_| Vec::new()).collect();

    let mut active_mask = vec![0i32; num_layers * LORA_PROJECTION_COUNT];
    let mut peft_scale = vec![0.0_f32; num_layers * LORA_PROJECTION_COUNT];

    for pair in &adapter.pairs {
        let layer_offset = pair
            .layer
            .checked_sub(geometry.layer_start)
            .filter(|&off| off < num_layers)
            .ok_or_else(|| {
                Error::admission(
                    AdmissionError::Invalid,
                    format!("layer {} is outside exported LoRA range", pair.layer),
                )
            })?;
        let proj_geom = geometry.projections[pair.projection.id()]
            .as_ref()
            .ok_or_else(|| {
                Error::admission(
                    AdmissionError::Invalid,
                    format!(
                        "projection {} is not exported in this core",
                        pair.projection.name()
                    ),
                )
            })?;
        let mask_idx = layer_offset * LORA_PROJECTION_COUNT + pair.projection.id();
        active_mask[mask_idx] = i32::try_from(pair.rank).map_err(|_| {
            Error::admission(AdmissionError::Invalid, "LoRA rank exceeds int32 range")
        })?;
        peft_scale[mask_idx] = pair.peft_scale;

        let (a_buf_name, b_buf_name) = pair.projection.buffer_names();
        let a_slice_bytes = proj_geom.in_local * max_rank * 2;
        let b_slice_bytes = max_rank * proj_geom.out_local * 2;
        let a_offset = (slot * num_layers + layer_offset) * a_slice_bytes;
        let b_offset = (slot * num_layers + layer_offset) * b_slice_bytes;

        // Pre-pack replicated tensors once to avoid redundant transposes across ranks.
        let replicated_a = matches!(
            pair.projection.sharding(),
            ShardingKind::Replicated | ShardingKind::ColumnSharded
        )
        .then(|| {
            pack_a_shard_bf16_le(
                &pair.a_bf16,
                pair.rank,
                pair.in_global,
                0,
                proj_geom.in_local,
                max_rank,
            )
        });
        let replicated_b = matches!(
            pair.projection.sharding(),
            ShardingKind::Replicated | ShardingKind::RowSharded
        )
        .then(|| {
            pack_b_shard_bf16_le(
                &pair.b_bf16,
                pair.rank,
                pair.out_global,
                0,
                proj_geom.out_local,
                max_rank,
            )
        });

        let full_a_bytes = (proj_geom.has_full_a && layer_offset < proj_geom.rsa_layers).then(|| {
            pack_a_shard_bf16_le(
                &pair.a_bf16,
                pair.rank,
                pair.in_global,
                0,
                proj_geom.in_global,
                max_rank,
            )
        });
        let full_b_bytes = (proj_geom.has_full_b && layer_offset < proj_geom.rsa_layers).then(|| {
            pack_b_shard_bf16_le(
                &pair.b_bf16,
                pair.rank,
                pair.out_global,
                0,
                proj_geom.out_global,
                max_rank,
            )
        });
        let (full_a_name, full_b_name) = pair.projection.full_buffer_names();

        for (rank, rank_uploads) in per_rank.iter_mut().enumerate() {
            let a_bytes = match &replicated_a {
                Some(bytes) => bytes.clone(),
                None => pack_a_shard_bf16_le(
                    &pair.a_bf16,
                    pair.rank,
                    pair.in_global,
                    rank * proj_geom.in_local,
                    proj_geom.in_local,
                    max_rank,
                ),
            };
            let b_bytes = match &replicated_b {
                Some(bytes) => bytes.clone(),
                None => pack_b_shard_bf16_le(
                    &pair.b_bf16,
                    pair.rank,
                    pair.out_global,
                    rank * proj_geom.out_local,
                    proj_geom.out_local,
                    max_rank,
                ),
            };
            rank_uploads.push(OwnedUpload {
                buffer: a_buf_name.to_owned(),
                offset: a_offset,
                bytes: a_bytes,
            });
            rank_uploads.push(OwnedUpload {
                buffer: b_buf_name.to_owned(),
                offset: b_offset,
                bytes: b_bytes,
            });
            if let (Some(name), Some(bytes)) = (full_a_name, &full_a_bytes) {
                let slice_bytes = proj_geom.in_global * max_rank * 2;
                let offset = (slot * proj_geom.rsa_layers + layer_offset) * slice_bytes;
                rank_uploads.push(OwnedUpload {
                    buffer: name.to_owned(),
                    offset,
                    bytes: bytes.clone(),
                });
            }
            if let (Some(name), Some(bytes)) = (full_b_name, &full_b_bytes) {
                let slice_bytes = max_rank * proj_geom.out_global * 2;
                let offset = (slot * proj_geom.rsa_layers + layer_offset) * slice_bytes;
                rank_uploads.push(OwnedUpload {
                    buffer: name.to_owned(),
                    offset,
                    bytes: bytes.clone(),
                });
            }
        }
    }

    let slot_meta_bytes = num_layers * LORA_PROJECTION_COUNT * 4;
    let slot_meta_offset = slot * slot_meta_bytes;
    let mask_bytes: Vec<u8> = active_mask
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let scale_bytes: Vec<u8> = peft_scale.iter().flat_map(|v| v.to_le_bytes()).collect();
    let global_active_bytes = 1i32.to_le_bytes().to_vec();

    for rank_uploads in &mut per_rank {
        rank_uploads.push(OwnedUpload {
            buffer: "lora_slot_peft_scale".to_owned(),
            offset: slot_meta_offset,
            bytes: scale_bytes.clone(),
        });
        rank_uploads.push(OwnedUpload {
            buffer: "lora_active_mask".to_owned(),
            offset: slot_meta_offset,
            bytes: mask_bytes.clone(),
        });
        rank_uploads.push(OwnedUpload {
            buffer: "lora_global_active".to_owned(),
            offset: 0,
            bytes: global_active_bytes.clone(),
        });
    }
    Ok(per_rank)
}

/// Build per-rank uploads clearing `slot`'s active mask & PEFT scale and updating `lora_global_active`.
fn clear_slot_uploads(
    geometry: &LoraGeometry,
    slot: usize,
    any_other_loaded: bool,
) -> Vec<Vec<OwnedUpload>> {
    let slot_meta_bytes = geometry.num_layers * LORA_PROJECTION_COUNT * 4;
    let slot_meta_offset = slot * slot_meta_bytes;
    let zero_bytes = vec![0u8; slot_meta_bytes];
    let global_active = i32::from(any_other_loaded).to_le_bytes().to_vec();
    (0..geometry.world_size)
        .map(|_| {
            vec![
                OwnedUpload {
                    buffer: "lora_active_mask".to_owned(),
                    offset: slot_meta_offset,
                    bytes: zero_bytes.clone(),
                },
                OwnedUpload {
                    buffer: "lora_slot_peft_scale".to_owned(),
                    offset: slot_meta_offset,
                    bytes: zero_bytes.clone(),
                },
                OwnedUpload {
                    buffer: "lora_global_active".to_owned(),
                    offset: 0,
                    bytes: global_active.clone(),
                },
            ]
        })
        .collect()
}

/// Resolve and strictly verify an adapter file path under `allowed_root` (`--lora-dir`),
/// rejecting `..` components, NUL bytes, and symlink escapes outside the canonicalized root.
pub fn resolve_adapter_path_in_allowlist(
    allowed_root: &Path,
    requested: &str,
) -> Result<(PathBuf, Option<PathBuf>)> {
    if requested.is_empty() || requested.contains('\0') {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "adapter path must be non-empty and contain no NUL bytes",
        ));
    }
    let req_path = Path::new(requested);
    for component in req_path.components() {
        if matches!(component, Component::ParentDir) {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!("adapter path {requested:?} must not contain '..' traversal segments"),
            ));
        }
    }
    let canonical_root = std::fs::canonicalize(allowed_root).map_err(|e| {
        Error::admission(
            AdmissionError::Invalid,
            format!("cannot canonicalize --lora-dir: {e}"),
        )
    })?;
    if !canonical_root.is_dir() {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "--lora-dir must reference an existing directory",
        ));
    }
    let candidate = if req_path.is_absolute() {
        req_path.to_path_buf()
    } else {
        canonical_root.join(req_path)
    };
    let canonical_target = std::fs::canonicalize(&candidate).map_err(|e| {
        Error::admission(
            AdmissionError::Invalid,
            format!("cannot resolve adapter path {requested:?}: {e}"),
        )
    })?;
    if !canonical_target.starts_with(&canonical_root) {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!("adapter path {requested:?} escapes --lora-dir allowlist"),
        ));
    }
    resolve_adapter_files(&canonical_target, Some(&canonical_root))
}

fn resolve_adapter_files(
    target: &Path,
    canonical_root: Option<&Path>,
) -> Result<(PathBuf, Option<PathBuf>)> {
    let canonical_target = std::fs::canonicalize(target).map_err(|e| {
        Error::admission(
            AdmissionError::Invalid,
            format!("cannot resolve adapter path {}: {e}", target.display()),
        )
    })?;
    let check_root = |path: &Path| -> Result<()> {
        if let Some(root) = canonical_root
            && !path.starts_with(root)
        {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "resolved adapter file escapes --lora-dir allowlist",
            ));
        }
        Ok(())
    };
    check_root(&canonical_target)?;
    if canonical_target.is_dir() {
        let weights = std::fs::canonicalize(canonical_target.join("adapter_model.safetensors"))
            .map_err(|e| {
                Error::admission(
                    AdmissionError::Invalid,
                    format!("adapter directory missing adapter_model.safetensors: {e}"),
                )
            })?;
        check_root(&weights)?;
        let config_candidate = canonical_target.join("adapter_config.json");
        let config = if config_candidate.exists() {
            let resolved = std::fs::canonicalize(&config_candidate).map_err(|e| {
                Error::admission(
                    AdmissionError::Invalid,
                    format!("cannot resolve adapter_config.json: {e}"),
                )
            })?;
            check_root(&resolved)?;
            Some(resolved)
        } else {
            None
        };
        Ok((weights, config))
    } else {
        let config = canonical_target
            .parent()
            .map(|dir| dir.join("adapter_config.json"))
            .filter(|p| p.exists())
            .map(|p| {
                let resolved = std::fs::canonicalize(&p).map_err(|e| {
                    Error::admission(
                        AdmissionError::Invalid,
                        format!("cannot resolve sibling adapter_config.json: {e}"),
                    )
                })?;
                check_root(&resolved)?;
                Ok::<_, Error>(resolved)
            })
            .transpose()?;
        Ok((canonical_target, config))
    }
}

fn read_bounded_file(path: &Path, max_bytes: usize, label: &str) -> Result<Vec<u8>> {
    use std::io::Read as _;

    let mut opts = std::fs::OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        opts.custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK);
    }
    let file = opts.open(path).map_err(|e| {
        Error::admission(
            AdmissionError::Invalid,
            format!("cannot open {label}: {e}"),
        )
    })?;
    let meta = file.metadata().map_err(|e| {
        Error::admission(
            AdmissionError::Invalid,
            format!("cannot stat {label}: {e}"),
        )
    })?;
    if !meta.is_file() {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!("{label} is not a regular file"),
        ));
    }
    if meta.len() > max_bytes as u64 {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!("{label} size {} exceeds limit {max_bytes}", meta.len()),
        ));
    }
    let mut out = Vec::with_capacity((meta.len() as usize).min(max_bytes));
    file.take((max_bytes as u64).saturating_add(1))
        .read_to_end(&mut out)
        .map_err(|e| {
            Error::admission(
                AdmissionError::Invalid,
                format!("cannot read {label}: {e}"),
            )
        })?;
    if out.len() > max_bytes {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!("{label} size exceeds limit {max_bytes}"),
        ));
    }
    Ok(out)
}

/// Shared per-slot active request tracker held by [`OverlaySlotLease`] guards.
pub(crate) struct SlotRefTracker {
    active_requests: AtomicUsize,
    zero_notify: Notify,
}

impl SlotRefTracker {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            active_requests: AtomicUsize::new(0),
            zero_notify: Notify::new(),
        })
    }

    fn count(&self) -> usize {
        self.active_requests.load(Ordering::Acquire)
    }
}

/// RAII refcount lease attached to a request's [`super::Prompt`].
///
/// Holds up to four active overlay leases (`lora_slot`, `span_lora_slot`, `steer_profile`,
/// and `router_profile`) with zero heap allocation. While at least one `Arc<OverlaySlotLease>`
/// is alive (from admission until the scheduler worker drops `Incoming` after all GPU frames
/// referencing that request complete), the referenced slot(s)/profile(s) cannot be silently
/// overwritten or recycled (`409 Conflict` unless `?force=true` on steering/router profiles).
pub(crate) struct OverlaySlotLease {
    trackers: [Option<Arc<SlotRefTracker>>; 4],
}

impl Drop for OverlaySlotLease {
    fn drop(&mut self) {
        for tracker in self.trackers.iter().flatten() {
            let prev = tracker.active_requests.fetch_sub(1, Ordering::AcqRel);
            if prev == 1 {
                tracker.zero_notify.notify_waiters();
            }
        }
    }
}

/// Optional Lab Core v1 locked alias bindings attached via `POST /admin/loras`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct ExtraAliasParams {
    span_lora_slot: Option<i32>,
    span_lora_scale: Option<f32>,
    steer_profile: Option<i32>,
    router_profile: Option<i32>,
}

#[derive(Clone)]
struct LoadedLoraSlot {
    name: String,
    slot: usize,
    scale: f32,
    allowed_scales: Vec<f32>,
    alias: Option<String>,
    uncensored_alias: Option<String>,
    extra_alias_params: ExtraAliasParams,
    safetensors_sha256: [u8; 32],
    effective_digest: [u8; 32],
    max_adapter_rank: usize,
    active_tensor_bytes: usize,
    active_layers: Vec<usize>,
    active_projections: Vec<&'static str>,
    /// Retained materialized per-rank uploads for replay after VMM sleep/wake (dropped on unload).
    wake_uploads: Vec<Vec<OwnedUpload>>,
    draining: bool,
    tracker: Arc<SlotRefTracker>,
}

impl LoadedLoraSlot {
    fn aliases(&self) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(a) = &self.alias {
            out.push(a.clone());
        }
        if let Some(u) = &self.uncensored_alias {
            out.push(u.clone());
        }
        out
    }

    fn status_json(&self) -> Value {
        json!({
            "name": self.name,
            "slot": self.slot,
            "scale": crate::model::contract::canonical_core_parameter(self.scale),
            "allowed_scales": self.allowed_scales.iter().map(|v| crate::model::contract::canonical_core_parameter(*v)).collect::<Vec<_>>(),
            "alias": self.alias,
            "uncensored_alias": self.uncensored_alias,
            "sha256": hex_32(&self.safetensors_sha256),
            "effective_digest": hex_32(&self.effective_digest),
            "max_rank": self.max_adapter_rank,
            "active_tensor_bytes": self.active_tensor_bytes,
            "active_layers": self.active_layers,
            "active_projections": self.active_projections,
            "active_requests": self.tracker.count(),
            "draining": self.draining,
        })
    }
}

#[derive(Clone, Debug, Default, Serialize)]
struct SteeringSummary {
    num_ablate: usize,
    any_additive: bool,
    ablations_meta: Vec<AblationMetaSummary>,
    active_additive_layers: Vec<AdditiveLayerSummary>,
}

#[derive(Clone, Debug, Serialize)]
struct AblationMetaSummary {
    layer_start: i32,
    layer_end: i32,
    stream_mask: i32,
    positive_only: bool,
    untrusted_only: bool,
    trusted_only: bool,
    betas: Vec<f32>,
}

#[derive(Clone, Debug, Serialize)]
struct AdditiveLayerSummary {
    layer: usize,
    plain: bool,
    rms_matched: bool,
    plain_untrusted_only: bool,
    rms_untrusted_only: bool,
}

#[derive(Clone)]
struct SteeringProfileState {
    digest: Option<[u8; 32]>,
    summary: SteeringSummary,
    base_spec: SteeringRequest,
    /// Retained materialized per-rank uploads when `digest.is_some()` (dropped on clear).
    wake_uploads: Vec<Vec<OwnedUpload>>,
    tracker: Arc<SlotRefTracker>,
}

impl SteeringProfileState {
    fn empty(profile: usize) -> Self {
        Self {
            digest: None,
            summary: SteeringSummary::default(),
            base_spec: SteeringRequest {
                profile: Some(profile),
                ..SteeringRequest::default()
            },
            wake_uploads: Vec::new(),
            tracker: SlotRefTracker::new(),
        }
    }
}

#[derive(Clone, Debug, Serialize)]
struct RouterBiasLayerSummary {
    layer: usize,
    nonzero_experts: usize,
    min_bias: f32,
    max_bias: f32,
}

#[derive(Clone)]
struct RouterBiasProfileState {
    digest: Option<[u8; 32]>,
    active_layers: Vec<RouterBiasLayerSummary>,
    /// Retained materialized per-rank uploads when `digest.is_some()` (dropped on clear).
    wake_uploads: Vec<Vec<OwnedUpload>>,
    tracker: Arc<SlotRefTracker>,
}

impl Default for RouterBiasProfileState {
    fn default() -> Self {
        Self {
            digest: None,
            active_layers: Vec::new(),
            wake_uploads: Vec::new(),
            tracker: SlotRefTracker::new(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct LexotomyEntry {
    pub token_id: u32,
    pub bias: f32,
}

struct LiveOverlayState {
    slots: Vec<Option<LoadedLoraSlot>>,
    steering_profiles: Vec<SteeringProfileState>,
    router_bias_profiles: Vec<RouterBiasProfileState>,
    lexotomy_entries: Vec<LexotomyEntry>,
    /// Retained materialized per-rank uploads when `lexotomy_entries` is non-empty (dropped on clear).
    lexotomy_wake_uploads: Vec<Vec<OwnedUpload>>,
    engram_overlay: Option<Arc<EngramOverlayState>>,
}

/// Owns hot-loaded LoRA slots, multi-profile dynamic steering, hot MoE router logit bias,
/// dynamic lexotomy, CPU shadow/delta Engram overlays, per-slot active request refcounting,
/// and dynamic model alias synchronization.
pub(crate) struct OverlayManager {
    geometry: OverlayGeometry,
    lora_dir: Option<PathBuf>,
    engram_handles: Vec<Arc<EngramOverlayHandle>>,
    live: RwLock<LiveOverlayState>,
    /// Serializes admin mutations (`POST`/`PATCH`/`DELETE`) so concurrent uploads and slot
    /// allocation never race.
    mutation_lock: Arc<tokio::sync::Mutex<()>>,
    /// True while a post-wake overlay replay has not yet succeeded, keeping HTTP admission
    /// closed until device overlay buffers match `live`.
    wake_restore_pending: AtomicBool,
}

impl OverlayManager {
    pub(crate) fn new(
        geometry: OverlayGeometry,
        lora_dir: Option<PathBuf>,
        read_layer_range: impl FnOnce() -> Result<Option<(usize, usize)>>,
    ) -> Result<Self> {
        Self::new_with_engram(geometry, lora_dir, Vec::new(), read_layer_range)
    }

    pub(crate) fn new_with_engram(
        mut geometry: OverlayGeometry,
        lora_dir: Option<PathBuf>,
        engram_handles: Vec<Arc<EngramOverlayHandle>>,
        read_layer_range: impl FnOnce() -> Result<Option<(usize, usize)>>,
    ) -> Result<Self> {
        if let Some(lora) = geometry.lora.as_mut()
            && lora.has_layer_range_buffer
            && let Some((start, end)) = read_layer_range()?
        {
            if end < start || (end - start + 1) != lora.num_layers {
                return Err(Error::execution(
                    crate::ExecutionError::Manifest,
                    format!(
                        "lora_layer_range [{start}, {end}] disagrees with lora_active_mask layer count {}",
                        lora.num_layers
                    ),
                ));
            }
            lora.layer_start = start;
            lora.layer_end = end;
        }
        let num_slots = geometry.lora.as_ref().map_or(0, |g| g.num_slots);
        let num_steer_profiles = geometry.steering.as_ref().map_or(0, |g| g.num_profiles);
        let num_router_profiles = geometry.router_bias.as_ref().map_or(0, |g| g.num_profiles);
        Ok(Self {
            geometry,
            lora_dir,
            engram_handles,
            live: RwLock::new(LiveOverlayState {
                slots: (0..num_slots).map(|_| None).collect(),
                steering_profiles: (0..num_steer_profiles)
                    .map(SteeringProfileState::empty)
                    .collect(),
                router_bias_profiles: (0..num_router_profiles)
                    .map(|_| RouterBiasProfileState::default())
                    .collect(),
                lexotomy_entries: Vec::new(),
                lexotomy_wake_uploads: Vec::new(),
                engram_overlay: None,
            }),
            mutation_lock: Arc::new(tokio::sync::Mutex::new(())),
            wake_restore_pending: AtomicBool::new(false),
        })
    }

    pub(super) fn is_wake_restore_pending(&self) -> bool {
        self.wake_restore_pending.load(Ordering::Acquire)
    }

    pub(super) fn set_wake_restore_pending(&self, pending: bool) {
        self.wake_restore_pending.store(pending, Ordering::Release);
    }

    /// Collect all retained per-rank uploads needed to restore active GPU-resident overlays
    /// (LoRA slots, dynamic steering profiles, hot MoE router bias profiles, and lexotomy
    /// entries) after a VMM sleep/wake cycle wipes zero-initialized device buffers.
    ///
    /// Returns an empty `Vec` with zero allocation when no overlays are active.
    pub(crate) fn wake_restore_uploads(&self) -> Vec<Vec<OwnedUpload>> {
        let world_size = self.geometry.world_size;
        if world_size == 0 {
            return Vec::new();
        }
        let live = self.live.read().unwrap_or_else(|e| e.into_inner());
        let has_lora = live
            .slots
            .iter()
            .flatten()
            .any(|slot| !slot.draining && !slot.wake_uploads.is_empty());
        let has_steering = live
            .steering_profiles
            .iter()
            .any(|p| p.digest.is_some() && !p.wake_uploads.is_empty());
        let has_router_bias = live
            .router_bias_profiles
            .iter()
            .any(|p| p.digest.is_some() && !p.wake_uploads.is_empty());
        let has_lexotomy =
            !live.lexotomy_entries.is_empty() && !live.lexotomy_wake_uploads.is_empty();
        if !has_lora && !has_steering && !has_router_bias && !has_lexotomy {
            return Vec::new();
        }
        let mut combined: Vec<Vec<OwnedUpload>> =
            (0..world_size).map(|_| Vec::new()).collect();
        let append_per_rank = |dst: &mut [Vec<OwnedUpload>], src: &[Vec<OwnedUpload>]| {
            for (rank_dst, rank_src) in dst.iter_mut().zip(src.iter()) {
                rank_dst.extend(rank_src.iter().cloned());
            }
        };
        for slot in live.slots.iter().flatten() {
            if !slot.draining && !slot.wake_uploads.is_empty() {
                append_per_rank(&mut combined, &slot.wake_uploads);
            }
        }
        for profile in &live.steering_profiles {
            if profile.digest.is_some() && !profile.wake_uploads.is_empty() {
                append_per_rank(&mut combined, &profile.wake_uploads);
            }
        }
        for profile in &live.router_bias_profiles {
            if profile.digest.is_some() && !profile.wake_uploads.is_empty() {
                append_per_rank(&mut combined, &profile.wake_uploads);
            }
        }
        if has_lexotomy {
            append_per_rank(&mut combined, &live.lexotomy_wake_uploads);
        }
        combined
    }

    pub(super) fn steering_geometry(&self) -> Option<&SteeringGeometry> {
        self.geometry.steering.as_ref()
    }

    pub(super) fn snapshot_steering_profile(&self, profile: usize) -> SteeringRequest {
        let live = self.live.read().unwrap_or_else(|e| e.into_inner());
        live.steering_profiles
            .get(profile)
            .map(|p| p.base_spec.clone())
            .unwrap_or_default()
    }

    pub(super) fn mutation_lock(&self) -> &Arc<tokio::sync::Mutex<()>> {
        &self.mutation_lock
    }

    pub(super) fn has_active_steering(&self) -> bool {
        self.live
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .steering_profiles
            .iter()
            .any(|p| p.digest.is_some())
    }

    /// Validate and pack per-rank dynamic steering uploads for `spec.profile.unwrap_or(0)`
    /// without mutating the live steering state used by queued user requests.
    pub(super) fn pack_steering_spec_uploads(
        &self,
        spec: SteeringRequest,
    ) -> Result<Vec<Vec<OwnedUpload>>> {
        let Some(geom) = self.geometry.steering.as_ref() else {
            return Err(Error::admission(
                AdmissionError::Feature,
                "dynamic steering overlay buffers are not exported in this model core",
            ));
        };
        let profile = spec.profile.unwrap_or(0);
        let other_active = {
            let live = self.live.read().unwrap_or_else(|e| e.into_inner());
            live.steering_profiles
                .iter()
                .enumerate()
                .any(|(idx, p)| idx != profile && p.digest.is_some())
        };
        let normalized = if spec.clear {
            SteeringRequest {
                profile: Some(profile),
                ..SteeringRequest::default()
            }
        } else {
            spec
        };
        let (uploads, _, _) = pack_steering_profile_uploads(
            profile,
            normalized,
            geom,
            self.geometry.world_size,
            other_active,
        )?;
        Ok(uploads)
    }

    /// Pack per-rank uploads clearing EVERY steering profile (`0..P`) without mutating live
    /// digests (used by exclusive observatory `patchscope` suppression).
    pub(super) fn pack_clear_all_steering_uploads(&self) -> Result<Vec<Vec<OwnedUpload>>> {
        let Some(geom) = self.geometry.steering.as_ref() else {
            return Err(Error::admission(
                AdmissionError::Feature,
                "dynamic steering overlay buffers are not exported in this model core",
            ));
        };
        Ok(pack_clear_all_steering_uploads(geom, self.geometry.world_size))
    }

    /// Pack per-rank uploads restoring ALL active steering profiles from live state.
    pub(super) fn pack_restore_all_steering_uploads(&self) -> Result<Vec<Vec<OwnedUpload>>> {
        let Some(geom) = self.geometry.steering.as_ref() else {
            return Err(Error::admission(
                AdmissionError::Feature,
                "dynamic steering overlay buffers are not exported in this model core",
            ));
        };
        let specs: Vec<(usize, SteeringRequest)> = {
            let live = self.live.read().unwrap_or_else(|e| e.into_inner());
            live.steering_profiles
                .iter()
                .enumerate()
                .map(|(p, st)| (p, st.base_spec.clone()))
                .collect()
        };
        let mut combined: Vec<Vec<OwnedUpload>> =
            (0..self.geometry.world_size).map(|_| Vec::new()).collect();
        let mut any_active = false;
        for (p, spec) in specs {
            let (per_rank, digest, _) = pack_steering_profile_uploads(
                p,
                spec,
                geom,
                self.geometry.world_size,
                any_active,
            )?;
            if digest.is_some() {
                any_active = true;
            }
            for (dst, src) in combined.iter_mut().zip(per_rank) {
                dst.extend(src);
            }
        }
        if geom.has_global_active {
            let ga_bytes = i32::from(any_active).to_le_bytes().to_vec();
            for dst in &mut combined {
                dst.push(OwnedUpload {
                    buffer: "obs_steer_global_active".to_owned(),
                    offset: 0,
                    bytes: ga_bytes.clone(),
                });
            }
        }
        Ok(combined)
    }

    /// Pack and upload a dynamic steering specification for one profile across all ranks,
    /// updating live digest and stored base specification atomically. Caller must hold
    /// [`Self::mutation_lock`]. Rejects with `409 Conflict` when `force == false` and active
    /// requests hold leases on `profile`.
    pub(super) fn apply_steering_spec_with_force(
        &self,
        spec: SteeringRequest,
        force: bool,
        upload: &dyn Fn(Vec<Vec<OwnedUpload>>) -> Result<()>,
    ) -> Result<Value> {
        let Some(geom) = self.geometry.steering.as_ref() else {
            return Err(Error::admission(
                AdmissionError::Feature,
                "dynamic steering overlay buffers are not exported in this model core",
            ));
        };
        let profile = spec.profile.unwrap_or(0);
        if profile >= geom.num_profiles {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "steering profile {profile} exceeds exported profile count {}",
                    geom.num_profiles
                ),
            ));
        }
        let other_active = {
            let live = self.live.read().unwrap_or_else(|e| e.into_inner());
            let active_reqs = live.steering_profiles[profile].tracker.count();
            if !force && active_reqs > 0 {
                return Err(Error::admission(
                    AdmissionError::Conflict,
                    format!(
                        "steering profile {profile} has {active_reqs} active request(s); retry with ?force=true to overwrite while in flight"
                    ),
                ));
            }
            live.steering_profiles
                .iter()
                .enumerate()
                .any(|(idx, p)| idx != profile && p.digest.is_some())
        };
        let normalized = if spec.clear {
            SteeringRequest {
                profile: Some(profile),
                ..SteeringRequest::default()
            }
        } else {
            let mut s = spec;
            s.profile = Some(profile);
            s
        };
        let (uploads, digest, summary) = pack_steering_profile_uploads(
            profile,
            normalized.clone(),
            geom,
            self.geometry.world_size,
            other_active,
        )?;
        let wake_uploads = if digest.is_some() {
            uploads.clone()
        } else {
            Vec::new()
        };
        upload(uploads)?;
        {
            let mut live = self.live.write().unwrap_or_else(|e| e.into_inner());
            let tracker = Arc::clone(&live.steering_profiles[profile].tracker);
            live.steering_profiles[profile] = SteeringProfileState {
                digest,
                summary,
                base_spec: normalized,
                wake_uploads,
                tracker,
            };
        }
        Ok(self.status_steering_json())
    }

    pub(super) fn clear_steering_profile_with_force(
        &self,
        profile: usize,
        force: bool,
        upload: &dyn Fn(Vec<Vec<OwnedUpload>>) -> Result<()>,
    ) -> Result<Value> {
        self.apply_steering_spec_with_force(
            SteeringRequest {
                profile: Some(profile),
                clear: true,
                ..SteeringRequest::default()
            },
            force,
            upload,
        )
    }

    pub(super) fn clear_all_steering_with_force(
        &self,
        force: bool,
        upload: &dyn Fn(Vec<Vec<OwnedUpload>>) -> Result<()>,
    ) -> Result<Value> {
        let Some(geom) = self.geometry.steering.as_ref() else {
            return Err(Error::admission(
                AdmissionError::Feature,
                "dynamic steering overlay buffers are not exported in this model core",
            ));
        };
        if !force {
            let live = self.live.read().unwrap_or_else(|e| e.into_inner());
            for (profile, st) in live.steering_profiles.iter().enumerate() {
                let active_reqs = st.tracker.count();
                if active_reqs > 0 {
                    return Err(Error::admission(
                        AdmissionError::Conflict,
                        format!(
                            "steering profile {profile} has {active_reqs} active request(s); retry with ?force=true to clear while in flight"
                        ),
                    ));
                }
            }
        }
        let uploads = pack_clear_all_steering_uploads(geom, self.geometry.world_size);
        upload(uploads)?;
        {
            let mut live = self.live.write().unwrap_or_else(|e| e.into_inner());
            for (idx, profile_state) in live.steering_profiles.iter_mut().enumerate() {
                let tracker = Arc::clone(&profile_state.tracker);
                *profile_state = SteeringProfileState {
                    digest: None,
                    summary: SteeringSummary::default(),
                    base_spec: SteeringRequest {
                        profile: Some(idx),
                        ..SteeringRequest::default()
                    },
                    wake_uploads: Vec::new(),
                    tracker,
                };
            }
        }
        Ok(self.status_steering_json())
    }

    /// Pack and upload a hot MoE router logit-bias profile across all ranks.
    /// Rejects with `409 Conflict` when `force == false` and active requests hold leases on `profile`.
    pub(super) fn apply_router_bias_spec_with_force(
        &self,
        spec: RouterBiasRequest,
        force: bool,
        upload: &dyn Fn(Vec<Vec<OwnedUpload>>) -> Result<()>,
    ) -> Result<Value> {
        let Some(geom) = self.geometry.router_bias.as_ref() else {
            return Err(Error::admission(
                AdmissionError::Feature,
                "hot MoE router bias buffers (obs_router_bias_*) are not exported in this model core",
            ));
        };
        let profile = spec.profile.unwrap_or(0);
        if profile >= geom.num_profiles {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "router_bias profile {profile} exceeds exported profile count {}",
                    geom.num_profiles
                ),
            ));
        }
        let other_active = {
            let live = self.live.read().unwrap_or_else(|e| e.into_inner());
            let active_reqs = live.router_bias_profiles[profile].tracker.count();
            if !force && active_reqs > 0 {
                return Err(Error::admission(
                    AdmissionError::Conflict,
                    format!(
                        "router_bias profile {profile} has {active_reqs} active request(s); retry with ?force=true to overwrite while in flight"
                    ),
                ));
            }
            live.router_bias_profiles
                .iter()
                .enumerate()
                .any(|(idx, p)| idx != profile && p.digest.is_some())
        };
        let (uploads, digest, active_layers) = pack_router_bias_profile_uploads(
            profile,
            spec,
            geom,
            self.geometry.world_size,
            other_active,
        )?;
        let wake_uploads = if digest.is_some() {
            uploads.clone()
        } else {
            Vec::new()
        };
        upload(uploads)?;
        {
            let mut live = self.live.write().unwrap_or_else(|e| e.into_inner());
            let tracker = Arc::clone(&live.router_bias_profiles[profile].tracker);
            live.router_bias_profiles[profile] = RouterBiasProfileState {
                digest,
                active_layers,
                wake_uploads,
                tracker,
            };
        }
        Ok(self.status_router_bias_json())
    }

    pub(super) fn clear_router_bias_profile_with_force(
        &self,
        profile: usize,
        force: bool,
        upload: &dyn Fn(Vec<Vec<OwnedUpload>>) -> Result<()>,
    ) -> Result<Value> {
        self.apply_router_bias_spec_with_force(
            RouterBiasRequest {
                profile: Some(profile),
                layers: Vec::new(),
                clear: true,
            },
            force,
            upload,
        )
    }

    pub(super) fn clear_all_router_bias_with_force(
        &self,
        force: bool,
        upload: &dyn Fn(Vec<Vec<OwnedUpload>>) -> Result<()>,
    ) -> Result<Value> {
        let Some(geom) = self.geometry.router_bias.as_ref() else {
            return Err(Error::admission(
                AdmissionError::Feature,
                "hot MoE router bias buffers (obs_router_bias_*) are not exported in this model core",
            ));
        };
        if !force {
            let live = self.live.read().unwrap_or_else(|e| e.into_inner());
            for (profile, st) in live.router_bias_profiles.iter().enumerate() {
                let active_reqs = st.tracker.count();
                if active_reqs > 0 {
                    return Err(Error::admission(
                        AdmissionError::Conflict,
                        format!(
                            "router_bias profile {profile} has {active_reqs} active request(s); retry with ?force=true to clear while in flight"
                        ),
                    ));
                }
            }
        }
        let uploads = pack_clear_all_router_bias_uploads(geom, self.geometry.world_size);
        upload(uploads)?;
        {
            let mut live = self.live.write().unwrap_or_else(|e| e.into_inner());
            for p in &mut live.router_bias_profiles {
                let tracker = Arc::clone(&p.tracker);
                *p = RouterBiasProfileState {
                    digest: None,
                    active_layers: Vec::new(),
                    wake_uploads: Vec::new(),
                    tracker,
                };
            }
        }
        Ok(self.status_router_bias_json())
    }

    pub(super) fn apply_engram_overlay_with_sync(
        &self,
        spec: EngramOverlayRequest,
        sync_peers: &dyn Fn(Option<Arc<EngramOverlayState>>) -> Result<()>,
    ) -> Result<Value> {
        let Some(geom) = self.geometry.engram.as_ref() else {
            return Err(Error::admission(
                AdmissionError::Feature,
                "CPU Engram tables are not loaded in this model core",
            ));
        };
        let next_state = build_engram_overlay_state(spec, geom)?;
        sync_peers(next_state.clone())?;
        for handle in &self.engram_handles {
            handle.set(next_state.clone());
        }
        {
            let mut live = self.live.write().unwrap_or_else(|e| e.into_inner());
            live.engram_overlay = next_state;
        }
        Ok(self.status_engram_overlay_json())
    }

    pub(super) fn clear_engram_overlay_with_sync(
        &self,
        sync_peers: &dyn Fn(Option<Arc<EngramOverlayState>>) -> Result<()>,
    ) -> Result<Value> {
        if self.geometry.engram.is_none() {
            return Err(Error::admission(
                AdmissionError::Feature,
                "CPU Engram tables are not loaded in this model core",
            ));
        }
        sync_peers(None)?;
        for handle in &self.engram_handles {
            handle.set(None);
        }
        {
            let mut live = self.live.write().unwrap_or_else(|e| e.into_inner());
            live.engram_overlay = None;
        }
        Ok(self.status_engram_overlay_json())
    }

    #[cfg(test)]
    pub(crate) fn empty() -> Arc<Self> {
        Arc::new(
            Self::new(OverlayGeometry::default(), None, || Ok(None))
                .expect("empty overlay geometry is valid"),
        )
    }

    /// Resolve a request's active overlay digest (LoRA slot, span LoRA slot + scale,
    /// untrusted spans, dynamic steering profile, router bias profile, CPU Engram overlay)
    /// and acquire RAII refcount leases on every referenced LoRA slot.
    ///
    /// When all overlays and spans are inactive, returns `(OverlayDigest::default(), None)`
    /// with zero allocation, preserving `0-ULP` stock prefix-cache hashes.
    pub(crate) fn acquire_request_binding(
        &self,
        model: &ModelConfig,
        core_parameters: &CoreParameters,
        untrusted_spans: &[[u32; 2]],
    ) -> Result<(OverlayDigest, Option<Arc<OverlaySlotLease>>)> {
        if !untrusted_spans.is_empty() {
            let _ = canonicalize_untrusted_spans(untrusted_spans)?;
            if self.geometry.untrusted_spans.is_none() && self.geometry.engram.is_none() {
                return Err(Error::admission(
                    AdmissionError::Feature,
                    "untrusted_spans requires exported obs_untrusted_* or Engram tables in this model core",
                ));
            }
            if let Some(span_geom) = &self.geometry.untrusted_spans
                && untrusted_spans.len() > span_geom.max_spans
            {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    format!(
                        "untrusted_spans count {} exceeds exported buffer capacity {}",
                        untrusted_spans.len(),
                        span_geom.max_spans
                    ),
                ));
            }
        }
        let resolved_lora = resolve_request_lora_pair(model, core_parameters, "lora_slot", "lora_scale")?;
        let resolved_span_lora =
            resolve_request_lora_pair(model, core_parameters, "span_lora_slot", "span_lora_scale")?;
        let steer_profile = resolve_request_profile_index(
            model,
            core_parameters,
            "steer_profile",
            0.0,
        )?;
        let router_profile = resolve_request_profile_index(
            model,
            core_parameters,
            "router_profile",
            -1.0,
        )?;

        let live = self.live.read().unwrap_or_else(|e| e.into_inner());

        // Dynamic steering digest + lease tracker for the selected profile (`None` when disabled or empty).
        let (dynamic_steering_digest, steer_tracker) = match steer_profile {
            None => (None, None),
            Some(p) => match &self.geometry.steering {
                Some(geom) => {
                    if p >= geom.num_profiles {
                        return Err(Error::admission(
                            AdmissionError::Invalid,
                            format!(
                                "requested steer_profile {p} exceeds exported profile count {}",
                                geom.num_profiles
                            ),
                        ));
                    }
                    let st = &live.steering_profiles[p];
                    let lease_tracker = if st.digest.is_some() || geom.num_profiles > 1 {
                        Some(&st.tracker)
                    } else {
                        None
                    };
                    (st.digest, lease_tracker)
                }
                None => {
                    if core_parameters.contains_key("steer_profile") && p > 0 {
                        return Err(Error::admission(
                            AdmissionError::Feature,
                            "dynamic steering buffers (obs_steer_*) are not exported in this model core",
                        ));
                    }
                    (None, None)
                }
            },
        };

        // Hot MoE router bias digest + lease tracker for the selected profile (`None` when disabled).
        let (router_bias_digest, router_tracker) = match router_profile {
            None => (None, None),
            Some(p) => {
                let Some(geom) = &self.geometry.router_bias else {
                    return Err(Error::admission(
                        AdmissionError::Feature,
                        "hot MoE router bias buffers (obs_router_bias_*) are not exported in this model core",
                    ));
                };
                if p >= geom.num_profiles {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        format!(
                            "requested router_profile {p} exceeds exported profile count {}",
                            geom.num_profiles
                        ),
                    ));
                }
                let st = &live.router_bias_profiles[p];
                (st.digest, Some(&st.tracker))
            }
        };

        let engram_overlay_digest = live.engram_overlay.as_ref().map(|s| s.digest);
        let spans_digest = untrusted_spans_digest(untrusted_spans);

        // Validate both LoRA slots before mutating refcounts so errors never leak a lease.
        let validate_lora_slot = |slot: usize, label: &str| -> Result<&LoadedLoraSlot> {
            let Some(lora_geom) = &self.geometry.lora else {
                return Err(Error::admission(
                    AdmissionError::Feature,
                    "LoRA overlay slots are not exported in this model core",
                ));
            };
            if slot >= lora_geom.num_slots {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    format!(
                        "requested {label} {slot} exceeds exported slot count {}",
                        lora_geom.num_slots
                    ),
                ));
            }
            let Some(entry) = live.slots.get(slot).and_then(Option::as_ref) else {
                return Err(Error::admission(
                    AdmissionError::Conflict,
                    format!("LoRA slot {slot} has no loaded adapter"),
                ));
            };
            if entry.draining {
                return Err(Error::admission(
                    AdmissionError::Conflict,
                    format!("LoRA slot {slot} ({}) is draining for unload", entry.name),
                ));
            }
            Ok(entry)
        };

        let lora_entry = match resolved_lora {
            Some((slot, _)) => Some(validate_lora_slot(slot, "lora_slot")?),
            None => None,
        };
        let span_lora_entry = match resolved_span_lora {
            Some((slot, scale)) => Some((validate_lora_slot(slot, "span_lora_slot")?, scale)),
            None => None,
        };

        let mut trackers: [Option<Arc<SlotRefTracker>>; 4] = [None, None, None, None];
        let lora_slot_digest = lora_entry.map(|entry| {
            entry.tracker.active_requests.fetch_add(1, Ordering::AcqRel);
            trackers[0] = Some(Arc::clone(&entry.tracker));
            entry.effective_digest
        });
        let (span_lora_slot_digest, span_lora_scale_bits) = match span_lora_entry {
            Some((entry, scale)) => {
                entry.tracker.active_requests.fetch_add(1, Ordering::AcqRel);
                trackers[1] = Some(Arc::clone(&entry.tracker));
                (Some(entry.effective_digest), Some(scale.to_bits()))
            }
            None => (None, None),
        };
        if let Some(tracker) = steer_tracker {
            tracker.active_requests.fetch_add(1, Ordering::AcqRel);
            trackers[2] = Some(Arc::clone(tracker));
        }
        if let Some(tracker) = router_tracker {
            tracker.active_requests.fetch_add(1, Ordering::AcqRel);
            trackers[3] = Some(Arc::clone(tracker));
        }
        let lease = if trackers.iter().any(Option::is_some) {
            Some(Arc::new(OverlaySlotLease { trackers }))
        } else {
            None
        };

        Ok((
            OverlayDigest {
                lora_slot_digest,
                dynamic_steering_digest,
                span_lora_slot_digest,
                span_lora_scale_bits,
                untrusted_spans_digest: spans_digest,
                router_bias_digest,
                engram_overlay_digest,
            },
            lease,
        ))
    }

    /// Synchronously load startup `--lora-overlay` entries before opening the HTTP listener.
    pub(super) fn load_startup_overlays(
        &self,
        overlays: &[StartupLoraOverlay],
        model: &ModelConfig,
        aliases: &RwLock<models::ModelAliases>,
        upload: &dyn Fn(Vec<Vec<OwnedUpload>>) -> Result<()>,
    ) -> Result<()> {
        if overlays.is_empty() {
            return Ok(());
        }
        for spec in overlays {
            let (weights_path, config_path) = if let Some(root) = &self.lora_dir {
                let raw = spec.path.to_string_lossy();
                resolve_adapter_path_in_allowlist(root, &raw)?
            } else {
                resolve_adapter_files(&spec.path, None)?
            };
            let safetensors_bytes =
                read_bounded_file(&weights_path, MAX_SAFETENSORS_FILE_BYTES, "adapter safetensors")?;
            let adapter_config = match config_path {
                Some(cfg_path) => {
                    let cfg_bytes =
                        read_bounded_file(&cfg_path, MAX_SAFETENSORS_HEADER_BYTES, "adapter_config.json")?;
                    Some(parse_admin_json_error::<AdapterConfig>(
                        &cfg_bytes,
                        "adapter_config.json",
                    )?)
                }
                None => None,
            };
            let request = LoadLoraRequest {
                name: spec.name.clone(),
                slot: spec.slot,
                scale: spec.scale,
                alias: spec.alias.clone(),
                uncensored_alias: spec.uncensored_alias.clone(),
                allowed_scales: spec.allowed_scales.clone(),
                extra_alias_params: ExtraAliasParams::default(),
                safetensors_bytes: Bytes::from(safetensors_bytes),
                adapter_config,
            };
            self.load_lora_sync(request, model, aliases, upload)?;
        }
        Ok(())
    }

    fn load_lora_sync(
        &self,
        request: LoadLoraRequest,
        model: &ModelConfig,
        aliases: &RwLock<models::ModelAliases>,
        upload: &dyn Fn(Vec<Vec<OwnedUpload>>) -> Result<()>,
    ) -> Result<Value> {
        let LoadLoraRequest {
            name: req_name,
            slot: req_slot,
            scale: req_scale,
            alias: req_alias,
            uncensored_alias: req_uncensored_alias,
            allowed_scales: req_allowed_scales,
            extra_alias_params,
            safetensors_bytes,
            adapter_config,
        } = request;
        let lora_geom = self.geometry.lora.as_ref().ok_or_else(|| {
            Error::admission(
                AdmissionError::Feature,
                "LoRA overlay slots are not exported in this model core",
            )
        })?;
        validate_adapter_name(&req_name)?;
        validate_lora_scale(model, req_scale)?;
        let allowed_scales = canonicalize_allowed_scales(model, &req_allowed_scales)?;
        let prepared_aliases = build_lora_aliases(
            model,
            req_alias.as_deref(),
            req_uncensored_alias.as_deref(),
            0, // placeholder slot checked again after slot selection
            req_scale,
            &allowed_scales,
            extra_alias_params,
        )?;

        // Check slot availability, name uniqueness, and alias collisions before parsing/uploading.
        let chosen_slot = {
            let live = self.live.read().unwrap_or_else(|e| e.into_inner());
            if live
                .slots
                .iter()
                .flatten()
                .any(|entry| entry.name == req_name)
            {
                return Err(Error::admission(
                    AdmissionError::Conflict,
                    format!("LoRA adapter {:?} is already loaded", req_name),
                ));
            }
            match req_slot {
                Some(s) => {
                    if s >= lora_geom.num_slots {
                        return Err(Error::admission(
                            AdmissionError::Invalid,
                            format!(
                                "requested slot {s} exceeds exported slot count {}",
                                lora_geom.num_slots
                            ),
                        ));
                    }
                    if let Some(existing) = &live.slots[s] {
                        return Err(Error::admission(
                            AdmissionError::Conflict,
                            format!(
                                "LoRA slot {s} is already occupied by {:?} (active_requests={})",
                                existing.name,
                                existing.tracker.count()
                            ),
                        ));
                    }
                    s
                }
                None => live
                    .slots
                    .iter()
                    .position(Option::is_none)
                    .ok_or_else(|| {
                        Error::admission(
                            AdmissionError::Conflict,
                            format!("all {} LoRA slots are occupied", lora_geom.num_slots),
                        )
                    })?,
            }
        };

        // Re-build aliases with the chosen slot and pre-validate alias name availability.
        let final_aliases = if prepared_aliases.is_empty() {
            Vec::new()
        } else {
            let built = build_lora_aliases(
                model,
                req_alias.as_deref(),
                req_uncensored_alias.as_deref(),
                chosen_slot,
                req_scale,
                &allowed_scales,
                extra_alias_params,
            )?;
            let alias_guard = aliases.read().unwrap_or_else(|e| e.into_inner());
            alias_guard.check_dynamic_alias_collisions(&built, &[])?;
            built
        };

        let parsed = parse_and_validate_safetensors(
            &safetensors_bytes,
            adapter_config.as_ref(),
            lora_geom,
        )?;
        // Release raw safetensors payload before allocating per-rank shards.
        drop(safetensors_bytes);
        drop(adapter_config);
        let per_rank = shard_adapter_for_ranks(&parsed, lora_geom, chosen_slot)?;
        upload(per_rank.clone())?;

        let active_layers: Vec<usize> = parsed
            .pairs
            .iter()
            .map(|p| p.layer)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let active_projections: Vec<&'static str> = parsed
            .pairs
            .iter()
            .map(|p| p.projection)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .map(LoraProjection::name)
            .collect();

        let entry = LoadedLoraSlot {
            name: req_name,
            slot: chosen_slot,
            scale: crate::model::contract::canonical_core_parameter(req_scale),
            allowed_scales,
            alias: req_alias,
            uncensored_alias: req_uncensored_alias,
            extra_alias_params,
            safetensors_sha256: parsed.safetensors_sha256,
            effective_digest: parsed.effective_digest,
            max_adapter_rank: parsed.max_adapter_rank,
            active_tensor_bytes: parsed.active_tensor_bytes,
            active_layers,
            active_projections,
            wake_uploads: per_rank,
            draining: false,
            tracker: SlotRefTracker::new(),
        };
        let summary = entry.status_json();
        {
            let mut live = self.live.write().unwrap_or_else(|e| e.into_inner());
            live.slots[chosen_slot] = Some(entry);
        }
        if !final_aliases.is_empty() {
            let mut alias_guard = aliases.write().unwrap_or_else(|e| e.into_inner());
            alias_guard.upsert_dynamic_aliases(final_aliases)?;
        }
        Ok(summary)
    }

    pub(crate) fn status_loras_json(&self) -> Value {
        let live = self.live.read().unwrap_or_else(|e| e.into_inner());
        match &self.geometry.lora {
            None => json!({
                "supported": false,
                "num_slots": 0,
                "loras": [],
            }),
            Some(geom) => {
                let loras: Vec<Value> = live
                    .slots
                    .iter()
                    .flatten()
                    .map(LoadedLoraSlot::status_json)
                    .collect();
                let exported_projections: Vec<Value> = geom
                    .projections
                    .iter()
                    .flatten()
                    .map(|p| {
                        json!({
                            "id": p.projection.id(),
                            "name": p.projection.name(),
                            "in_global": p.in_global,
                            "out_global": p.out_global,
                            "in_local": p.in_local,
                            "out_local": p.out_local,
                            "rsa_layers": p.rsa_layers,
                        })
                    })
                    .collect();
                json!({
                    "supported": true,
                    "num_slots": geom.num_slots,
                    "num_layers": geom.num_layers,
                    "layer_start": geom.layer_start,
                    "layer_end": geom.layer_end,
                    "max_rank": geom.max_rank,
                    "world_size": geom.world_size,
                    "vram_bytes": geom.total_vram_bytes,
                    "global_active": !loras.is_empty(),
                    "projections": exported_projections,
                    "loras": loras,
                })
            }
        }
    }

    pub(crate) fn status_steering_json(&self) -> Value {
        let live = self.live.read().unwrap_or_else(|e| e.into_inner());
        match &self.geometry.steering {
            None => json!({
                "supported": false,
                "active": false,
                "global_active": false,
                "num_profiles": 0,
                "profiles": [],
            }),
            Some(geom) => {
                let global_active = live
                    .steering_profiles
                    .iter()
                    .any(|p| p.digest.is_some());
                let p0 = live.steering_profiles.first();
                let profiles: Vec<Value> = live
                    .steering_profiles
                    .iter()
                    .enumerate()
                    .map(|(profile, st)| {
                        json!({
                            "profile": profile,
                            "active": st.digest.is_some(),
                            "active_requests": st.tracker.count(),
                            "digest": st.digest.as_ref().map(hex_32),
                            "num_ablate": st.summary.num_ablate,
                            "any_additive": st.summary.any_additive,
                            "ablations_meta": st.summary.ablations_meta,
                            "active_additive_layers": st.summary.active_additive_layers,
                        })
                    })
                    .collect();
                let profile_digests: Vec<Option<String>> = live
                    .steering_profiles
                    .iter()
                    .map(|st| st.digest.as_ref().map(hex_32))
                    .collect();
                json!({
                    "supported": true,
                    "active": global_active,
                    "global_active": global_active,
                    "num_profiles": geom.num_profiles,
                    "max_ablate": geom.max_ablate,
                    "num_layers": geom.num_layers,
                    "num_streams": geom.num_streams,
                    "hidden_size": geom.hidden_size,
                    "vram_bytes": geom.total_vram_bytes,
                    "digest": p0.and_then(|p| p.digest.as_ref()).map(hex_32),
                    "num_ablate": p0.map_or(0, |p| p.summary.num_ablate),
                    "any_additive": p0.is_some_and(|p| p.summary.any_additive),
                    "ablations_meta": p0.map_or_else(Vec::new, |p| p.summary.ablations_meta.clone()),
                    "active_additive_layers": p0.map_or_else(Vec::new, |p| p.summary.active_additive_layers.clone()),
                    "profile_digests": profile_digests,
                    "profiles": profiles,
                })
            }
        }
    }

    pub(crate) fn status_router_bias_json(&self) -> Value {
        let live = self.live.read().unwrap_or_else(|e| e.into_inner());
        match &self.geometry.router_bias {
            None => json!({
                "supported": false,
                "enabled": false,
                "num_profiles": 0,
                "num_layers": 0,
                "num_experts": 0,
                "profiles": [],
            }),
            Some(geom) => {
                let enabled = live
                    .router_bias_profiles
                    .iter()
                    .any(|p| p.digest.is_some());
                let active_profiles: Vec<usize> = live
                    .router_bias_profiles
                    .iter()
                    .enumerate()
                    .filter(|(_, p)| p.digest.is_some())
                    .map(|(idx, _)| idx)
                    .collect();
                let profiles: Vec<Value> = live
                    .router_bias_profiles
                    .iter()
                    .enumerate()
                    .map(|(profile, st)| {
                        json!({
                            "profile": profile,
                            "active": st.digest.is_some(),
                            "active_requests": st.tracker.count(),
                            "digest": st.digest.as_ref().map(hex_32),
                            "active_layers": st.active_layers,
                        })
                    })
                    .collect();
                json!({
                    "supported": true,
                    "enabled": enabled,
                    "num_profiles": geom.num_profiles,
                    "num_layers": geom.num_layers,
                    "num_experts": geom.num_experts,
                    "vram_bytes": geom.total_vram_bytes,
                    "active_profiles": active_profiles,
                    "profiles": profiles,
                })
            }
        }
    }

    pub(crate) fn status_untrusted_spans_json(&self) -> Value {
        match &self.geometry.untrusted_spans {
            None => json!({
                "supported": false,
                "request_capacity": 0,
                "max_spans": 0,
            }),
            Some(geom) => json!({
                "supported": true,
                "request_capacity": geom.request_capacity,
                "max_spans": geom.max_spans,
                "vram_bytes": geom.total_vram_bytes,
            }),
        }
    }

    pub(crate) fn status_engram_overlay_json(&self) -> Value {
        let live = self.live.read().unwrap_or_else(|e| e.into_inner());
        match &self.geometry.engram {
            None => json!({
                "supported": false,
                "active": false,
                "digest": Value::Null,
                "delta_count": 0,
                "untrusted_scale": 1.0,
                "untrusted_dampen_count": 0,
                "has_untrusted_marker": false,
                "untrusted_layer_marker_layers": [],
                "tables": [],
            }),
            Some(geom) => {
                let (active, digest, delta_count, untrusted_scale, dampen_count, has_marker, mut marker_layers) =
                    match &live.engram_overlay {
                        Some(st) => (
                            true,
                            Some(hex_32(&st.digest)),
                            st.deltas.len(),
                            st.untrusted_scale,
                            st.untrusted_dampen.len(),
                            st.untrusted_marker.is_some(),
                            st.untrusted_layer_markers
                                .keys()
                                .copied()
                                .collect::<Vec<_>>(),
                        ),
                        None => (false, None, 0, 1.0, 0, false, Vec::new()),
                    };
                marker_layers.sort_unstable();
                json!({
                    "supported": true,
                    "active": active,
                    "digest": digest,
                    "delta_count": delta_count,
                    "untrusted_scale": untrusted_scale,
                    "untrusted_dampen_count": dampen_count,
                    "has_untrusted_marker": has_marker,
                    "untrusted_layer_marker_layers": marker_layers,
                    "tables": geom.tables,
                })
            }
        }
    }

    pub(crate) fn status_lexotomy_json(&self) -> Value {
        let live = self.live.read().unwrap_or_else(|e| e.into_inner());
        match &self.geometry.lexotomy {
            None => json!({
                "supported": false,
                "count": 0,
                "entries": [],
            }),
            Some(geom) => json!({
                "supported": true,
                "max_entries": geom.max_entries,
                "vocab_size": geom.vocab_size,
                "vram_bytes": geom.total_vram_bytes,
                "count": live.lexotomy_entries.len(),
                "entries": live.lexotomy_entries,
            }),
        }
    }
}

struct LoadLoraRequest {
    name: String,
    slot: Option<usize>,
    scale: f32,
    alias: Option<String>,
    uncensored_alias: Option<String>,
    allowed_scales: Vec<f32>,
    extra_alias_params: ExtraAliasParams,
    safetensors_bytes: Bytes,
    adapter_config: Option<AdapterConfig>,
}

fn resolve_request_lora_pair(
    model: &ModelConfig,
    core_parameters: &CoreParameters,
    slot_param: &str,
    scale_param: &str,
) -> Result<Option<(usize, f32)>> {
    let slot_val = match core_parameters.get(slot_param).copied() {
        Some(v) => v,
        None => match model.contract.core_parameter(slot_param) {
            Some(decl) => decl.default_value,
            None => return Ok(None),
        },
    };
    let scale_val = core_parameters
        .get(scale_param)
        .copied()
        .unwrap_or_else(|| {
            model
                .contract
                .core_parameter(scale_param)
                .map_or(0.0, |p| p.default_value)
        });
    let scale_val = crate::model::contract::canonical_core_parameter(scale_val);
    if !slot_val.is_finite() || !scale_val.is_finite() {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!("{slot_param} and {scale_param} must be finite numbers"),
        ));
    }
    if slot_val < 0.0 || scale_val == 0.0 {
        return Ok(None);
    }
    let rounded = slot_val.round();
    if (slot_val - rounded).abs() > 1e-6 {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!("{slot_param} must be an integer slot index, got {slot_val}"),
        ));
    }
    Ok(Some((rounded as usize, scale_val)))
}

fn resolve_request_profile_index(
    model: &ModelConfig,
    core_parameters: &CoreParameters,
    param_name: &str,
    fallback_default: f32,
) -> Result<Option<usize>> {
    let val = core_parameters
        .get(param_name)
        .copied()
        .unwrap_or_else(|| {
            model
                .contract
                .core_parameter(param_name)
                .map_or(fallback_default, |p| p.default_value)
        });
    if !val.is_finite() {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!("{param_name} must be a finite number"),
        ));
    }
    if val < 0.0 {
        return Ok(None);
    }
    let rounded = val.round();
    if (val - rounded).abs() > 1e-6 {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!("{param_name} must be an integer profile index, got {val}"),
        ));
    }
    Ok(Some(rounded as usize))
}

fn validate_lora_scale(model: &ModelConfig, scale: f32) -> Result<()> {
    let canonical = crate::model::contract::canonical_core_parameter(scale);
    if !canonical.is_finite() {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "LoRA scale must be a finite number",
        ));
    }
    if let Some(decl) = model.contract.core_parameter("lora_scale") {
        if !decl.validate_value(canonical) {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!("LoRA scale {canonical} is outside the core's declared lora_scale range"),
            ));
        }
    } else if !(DEFAULT_LORA_SCALE_MIN..=DEFAULT_LORA_SCALE_MAX).contains(&canonical) {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!(
                "LoRA scale {canonical} must be within [{DEFAULT_LORA_SCALE_MIN}, {DEFAULT_LORA_SCALE_MAX}]"
            ),
        ));
    }
    Ok(())
}

fn canonicalize_allowed_scales(model: &ModelConfig, raw: &[f32]) -> Result<Vec<f32>> {
    let mut out = Vec::with_capacity(raw.len());
    for &value in raw {
        validate_lora_scale(model, value)?;
        let canonical = crate::model::contract::canonical_core_parameter(value);
        if !out.iter().any(|v: &f32| v.to_bits() == canonical.to_bits()) {
            out.push(canonical);
        }
    }
    Ok(out)
}

fn build_lora_aliases(
    model: &ModelConfig,
    alias: Option<&str>,
    uncensored_alias: Option<&str>,
    slot: usize,
    scale: f32,
    allowed_scales: &[f32],
    extra: ExtraAliasParams,
) -> Result<Vec<models::ModelAlias>> {
    if alias.is_none() && uncensored_alias.is_none() {
        return Ok(Vec::new());
    }
    if model.contract.core_parameter("lora_slot").is_none()
        || model.contract.core_parameter("lora_scale").is_none()
    {
        return Err(Error::admission(
            AdmissionError::Feature,
            "publishing a LoRA model alias requires lora_slot and lora_scale in ModelContract.core_parameters",
        ));
    }
    let has_steering = model.contract.core_parameter("steering_scale").is_some();
    if uncensored_alias.is_some() && !has_steering {
        return Err(Error::admission(
            AdmissionError::Feature,
            "uncensored_alias requires steering_scale in ModelContract.core_parameters",
        ));
    }
    if let (Some(a), Some(u)) = (alias, uncensored_alias)
        && a == u
    {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "alias and uncensored_alias must be distinct model names",
        ));
    }
    let make_one = |name: &str, steering_scale: Option<f32>| -> Result<models::ModelAlias> {
        let name = name.trim();
        if name.is_empty() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "LoRA model alias name must not be empty",
            ));
        }
        let mut locked = CoreParameters::new();
        locked.insert("lora_slot".to_owned(), slot as f32);
        if let Some(steering) = steering_scale {
            locked.insert("steering_scale".to_owned(), steering);
        }
        if let Some(span_slot) = extra.span_lora_slot {
            locked.insert("span_lora_slot".to_owned(), span_slot as f32);
        }
        if let Some(span_scale) = extra.span_lora_scale {
            locked.insert(
                "span_lora_scale".to_owned(),
                crate::model::contract::canonical_core_parameter(span_scale),
            );
        }
        if let Some(sp) = extra.steer_profile {
            locked.insert("steer_profile".to_owned(), sp as f32);
        }
        if let Some(rp) = extra.router_profile {
            locked.insert("router_profile".to_owned(), rp as f32);
        }
        let mut allowed_core_parameters = BTreeMap::new();
        if allowed_scales.is_empty() {
            locked.insert(
                "lora_scale".to_owned(),
                crate::model::contract::canonical_core_parameter(scale),
            );
        } else {
            allowed_core_parameters.insert("lora_scale".to_owned(), allowed_scales.to_vec());
        }
        let locked_keys: BTreeSet<String> = locked.keys().cloned().collect();
        let mut full = model.contract.resolve_core_parameters(&locked)?;
        // Set the default baseline `lora_scale` even when `lora_scale` is allowlisted so requests
        // omitting `core_parameters.lora_scale` execute at the adapter's configured `scale`.
        full.insert(
            "lora_scale".to_owned(),
            crate::model::contract::canonical_core_parameter(scale),
        );
        Ok(models::ModelAlias {
            name: name.to_owned(),
            core_parameters: full,
            locked_keys,
            allowed_core_parameters,
        })
    };

    let mut result = Vec::new();
    if let Some(name) = alias {
        result.push(make_one(name, has_steering.then_some(0.0))?);
    }
    if let Some(name) = uncensored_alias {
        result.push(make_one(name, Some(1.0))?);
    }
    Ok(result)
}

pub(super) fn hex_32(bytes: &[u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

// ---------------------------------------------------------------------------
// Dynamic 4-stream steering and directional ablation packing (`obs_steer_*` buffers)
// ---------------------------------------------------------------------------

#[derive(Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct SteeringRequest {
    #[serde(default)]
    pub(super) profile: Option<usize>,
    #[serde(default)]
    pub(super) ablations: Vec<AblationInput>,
    #[serde(default)]
    pub(super) additives: Vec<AdditiveInput>,
    #[serde(default)]
    pub(super) clear: bool,
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct AblationInput {
    pub(super) direction: Vec<f32>,
    pub(super) layer_start: usize,
    pub(super) layer_end: usize,
    pub(super) stream_mask: u32,
    #[serde(default)]
    pub(super) positive_only: bool,
    #[serde(default)]
    pub(super) untrusted_only: bool,
    #[serde(default)]
    pub(super) trusted_only: bool,
    pub(super) betas: Vec<f32>,
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct AdditiveInput {
    pub(super) layer: usize,
    pub(super) mode: String,
    #[serde(default)]
    pub(super) stream: Option<usize>,
    #[serde(default)]
    pub(super) vector: Option<Vec<f32>>,
    #[serde(default)]
    pub(super) streams: Option<Vec<Vec<f32>>>,
    #[serde(default = "default_one")]
    pub(super) scale: f32,
    #[serde(default)]
    pub(super) untrusted_only: bool,
}

fn default_one() -> f32 {
    1.0
}

fn pack_steering_profile_uploads(
    profile: usize,
    spec: SteeringRequest,
    geom: &SteeringGeometry,
    world_size: usize,
    other_profiles_active: bool,
) -> Result<(Vec<Vec<OwnedUpload>>, Option<[u8; 32]>, SteeringSummary)> {
    if profile >= geom.num_profiles {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!(
                "steering profile {profile} exceeds exported profile count {}",
                geom.num_profiles
            ),
        ));
    }
    let ablations = if spec.clear { Vec::new() } else { spec.ablations };
    let additives = if spec.clear { Vec::new() } else { spec.additives };

    if ablations.len() > geom.max_ablate {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!(
                "steering ablation count {} exceeds maximum {}",
                ablations.len(),
                geom.max_ablate
            ),
        ));
    }

    let max_stream_mask = (1u32 << geom.num_streams) - 1;
    let mut dirs = vec![0.0_f32; geom.max_ablate * geom.hidden_size];
    let mut meta = vec![0i32; geom.max_ablate * 4];
    let mut betas = vec![0.0_f32; geom.max_ablate * geom.num_streams];
    let mut ablations_meta = Vec::with_capacity(ablations.len());

    for (idx, abl) in ablations.iter().enumerate() {
        if abl.untrusted_only && abl.trusted_only {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "ablation[{idx}] cannot set both untrusted_only and trusted_only"
                ),
            ));
        }
        if abl.direction.len() != geom.hidden_size {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "ablation[{idx}].direction length {} does not match hidden_size {}",
                    abl.direction.len(),
                    geom.hidden_size
                ),
            ));
        }
        if abl.direction.iter().any(|v| !v.is_finite()) {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!("ablation[{idx}].direction contains non-finite value"),
            ));
        }
        let norm_sq: f64 = abl
            .direction
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum();
        let norm = norm_sq.sqrt();
        if !norm.is_finite() || norm <= 1e-12 {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!("ablation[{idx}].direction must have non-zero norm"),
            ));
        }
        if abl.layer_start > abl.layer_end || abl.layer_end >= geom.num_layers {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "ablation[{idx}] layer range {}..={} is outside 0..{}",
                    abl.layer_start, abl.layer_end, geom.num_layers
                ),
            ));
        }
        if abl.stream_mask > max_stream_mask {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "ablation[{idx}].stream_mask {} exceeds valid mask {max_stream_mask}",
                    abl.stream_mask
                ),
            ));
        }
        if abl.betas.len() != geom.num_streams || abl.betas.iter().any(|v| !v.is_finite()) {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "ablation[{idx}].betas must contain {} finite floats",
                    geom.num_streams
                ),
            ));
        }
        let dir_dst = &mut dirs[idx * geom.hidden_size..(idx + 1) * geom.hidden_size];
        for (dst, &src) in dir_dst.iter_mut().zip(&abl.direction) {
            let unit = (f64::from(src) / norm) as f32;
            *dst = crate::model::contract::canonical_core_parameter(unit);
        }
        // Flag bits in obs_steer_ablate_meta[..., 3]:
        // bit 0 = positive_only, bit 1 = untrusted_only, bit 2 = trusted_only.
        let flag_bits = i32::from(abl.positive_only)
            | (i32::from(abl.untrusted_only) << 1)
            | (i32::from(abl.trusted_only) << 2);
        meta[idx * 4] = abl.layer_start as i32;
        meta[idx * 4 + 1] = abl.layer_end as i32;
        meta[idx * 4 + 2] = abl.stream_mask as i32;
        meta[idx * 4 + 3] = flag_bits;
        let beta_dst = &mut betas[idx * geom.num_streams..(idx + 1) * geom.num_streams];
        let mut clean_betas = Vec::with_capacity(geom.num_streams);
        for (dst, &src) in beta_dst.iter_mut().zip(&abl.betas) {
            let clean = crate::model::contract::canonical_core_parameter(src);
            *dst = clean;
            clean_betas.push(clean);
        }
        ablations_meta.push(AblationMetaSummary {
            layer_start: abl.layer_start as i32,
            layer_end: abl.layer_end as i32,
            stream_mask: abl.stream_mask as i32,
            positive_only: abl.positive_only,
            untrusted_only: abl.untrusted_only,
            trusted_only: abl.trusted_only,
            betas: clean_betas,
        });
    }

    let mut add_mask = vec![0i32; geom.num_layers];
    let mut plain_scope: Vec<Option<bool>> = vec![None; geom.num_layers];
    let mut rms_scope: Vec<Option<bool>> = vec![None; geom.num_layers];
    let layer_stride = geom.num_streams * geom.hidden_size;
    let mut add_plain = vec![0.0_f32; geom.num_layers * layer_stride];
    let mut add_rms = vec![0.0_f32; geom.num_layers * layer_stride];

    for (idx, add) in additives.iter().enumerate() {
        if add.layer >= geom.num_layers {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "additives[{idx}].layer {} exceeds num_layers {}",
                    add.layer, geom.num_layers
                ),
            ));
        }
        if !add.scale.is_finite() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!("additives[{idx}].scale must be finite"),
            ));
        }
        // Flag bits in obs_steer_add_mask:
        // bit 0 = plain_add, bit 1 = rms_add, bit 2 = plain_untrusted_only, bit 3 = rms_untrusted_only.
        let (mode_bit, untrusted_bit, scope_slot, target_buf) = match add.mode.as_str() {
            "plain" => (1i32, 4i32, &mut plain_scope[add.layer], &mut add_plain),
            "rms_matched" => (2i32, 8i32, &mut rms_scope[add.layer], &mut add_rms),
            other => {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    format!(
                        "additives[{idx}].mode {other:?} must be \"plain\" or \"rms_matched\""
                    ),
                ));
            }
        };
        match *scope_slot {
            Some(prev) if prev != add.untrusted_only => {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    format!(
                        "additives[{idx}] conflicts on untrusted_only for layer {} mode {:?}",
                        add.layer, add.mode
                    ),
                ));
            }
            None => *scope_slot = Some(add.untrusted_only),
            _ => {}
        }
        let layer_base = add.layer * layer_stride;
        match (&add.streams, &add.vector, add.stream) {
            (Some(streams), None, None) => {
                if streams.len() != geom.num_streams {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        format!(
                            "additives[{idx}].streams must have {} stream vectors",
                            geom.num_streams
                        ),
                    ));
                }
                for (s, vec) in streams.iter().enumerate() {
                    if vec.len() != geom.hidden_size || vec.iter().any(|v| !v.is_finite()) {
                        return Err(Error::admission(
                            AdmissionError::Invalid,
                            format!(
                                "additives[{idx}].streams[{s}] must contain {} finite floats",
                                geom.hidden_size
                            ),
                        ));
                    }
                    let dst = &mut target_buf
                        [layer_base + s * geom.hidden_size..layer_base + (s + 1) * geom.hidden_size];
                    for (d, &v) in dst.iter_mut().zip(vec) {
                        let next = *d + v * add.scale;
                        if !next.is_finite() {
                            return Err(Error::admission(
                                AdmissionError::Invalid,
                                format!("additives[{idx}] overflowed finite FP32"),
                            ));
                        }
                        *d = crate::model::contract::canonical_core_parameter(next);
                    }
                }
            }
            (None, Some(vec), stream_opt) => {
                let s = stream_opt.unwrap_or(0);
                if s >= geom.num_streams {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        format!(
                            "additives[{idx}].stream {s} exceeds num_streams {}",
                            geom.num_streams
                        ),
                    ));
                }
                if vec.len() != geom.hidden_size || vec.iter().any(|v| !v.is_finite()) {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        format!(
                            "additives[{idx}].vector must contain {} finite floats",
                            geom.hidden_size
                        ),
                    ));
                }
                let dst = &mut target_buf
                    [layer_base + s * geom.hidden_size..layer_base + (s + 1) * geom.hidden_size];
                for (d, &v) in dst.iter_mut().zip(vec) {
                    let next = *d + v * add.scale;
                    if !next.is_finite() {
                        return Err(Error::admission(
                            AdmissionError::Invalid,
                            format!("additives[{idx}] overflowed finite FP32"),
                        ));
                    }
                    *d = crate::model::contract::canonical_core_parameter(next);
                }
            }
            _ => {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    format!(
                        "additives[{idx}] must supply either `vector` (with optional `stream`) or `streams`, not both"
                    ),
                ));
            }
        }
        // Check if this layer/mode slice is non-zero after accumulation.
        let slice = &target_buf[layer_base..layer_base + layer_stride];
        if slice.iter().any(|&v| v != 0.0) {
            add_mask[add.layer] |= mode_bit;
            if add.untrusted_only {
                add_mask[add.layer] |= untrusted_bit;
            } else {
                add_mask[add.layer] &= !untrusted_bit;
            }
        } else {
            add_mask[add.layer] &= !(mode_bit | untrusted_bit);
        }
    }

    let any_additive = add_mask.iter().any(|&m| m != 0);
    let flags = [ablations.len() as i32, i32::from(any_additive)];
    let active_additive_layers: Vec<AdditiveLayerSummary> = add_mask
        .iter()
        .enumerate()
        .filter(|(_, m)| **m != 0)
        .map(|(layer, &m)| AdditiveLayerSummary {
            layer,
            plain: (m & 1) != 0,
            rms_matched: (m & 2) != 0,
            plain_untrusted_only: (m & 4) != 0,
            rms_untrusted_only: (m & 8) != 0,
        })
        .collect();

    let digest = if flags == [0, 0] {
        None
    } else {
        let mut hasher = Sha256::new();
        hasher.update(b"flare-dyn-steer-v1\0");
        for f in flags {
            hasher.update(f.to_le_bytes());
        }
        for &v in &dirs[..ablations.len() * geom.hidden_size] {
            hasher.update(v.to_bits().to_le_bytes());
        }
        for &v in &meta[..ablations.len() * 4] {
            hasher.update(v.to_le_bytes());
        }
        for &v in &betas[..ablations.len() * geom.num_streams] {
            hasher.update(v.to_bits().to_le_bytes());
        }
        for &m in &add_mask {
            hasher.update(m.to_le_bytes());
        }
        for (layer, &m) in add_mask.iter().enumerate() {
            let base = layer * layer_stride;
            if (m & 1) != 0 {
                for &v in &add_plain[base..base + layer_stride] {
                    hasher.update(v.to_bits().to_le_bytes());
                }
            }
            if (m & 2) != 0 {
                for &v in &add_rms[base..base + layer_stride] {
                    hasher.update(v.to_bits().to_le_bytes());
                }
            }
        }
        Some(hasher.finalize().into())
    };

    let dirs_profile_off = profile * geom.max_ablate * geom.hidden_size * 4;
    let meta_profile_off = profile * geom.max_ablate * 4 * 4;
    let betas_profile_off = profile * geom.max_ablate * geom.num_streams * 4;
    let add_mask_profile_off = profile * geom.num_layers * 4;
    let add_vec_profile_off = profile * geom.num_layers * layer_stride * 4;
    let flags_profile_off = profile * 2 * 4;

    let flags_bytes: Vec<u8> = flags.iter().flat_map(|v| v.to_le_bytes()).collect();
    let add_mask_bytes: Vec<u8> = add_mask.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut base_uploads = Vec::new();
    if !ablations.is_empty() {
        let dir_bytes: Vec<u8> = dirs[..ablations.len() * geom.hidden_size]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let meta_bytes: Vec<u8> = meta[..ablations.len() * 4]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let beta_bytes: Vec<u8> = betas[..ablations.len() * geom.num_streams]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        base_uploads.push(OwnedUpload {
            buffer: "obs_steer_ablate_dirs".to_owned(),
            offset: dirs_profile_off,
            bytes: dir_bytes,
        });
        base_uploads.push(OwnedUpload {
            buffer: "obs_steer_ablate_meta".to_owned(),
            offset: meta_profile_off,
            bytes: meta_bytes,
        });
        base_uploads.push(OwnedUpload {
            buffer: "obs_steer_ablate_betas".to_owned(),
            offset: betas_profile_off,
            bytes: beta_bytes,
        });
    }
    for (layer, &m) in add_mask.iter().enumerate() {
        let base = layer * layer_stride;
        let byte_off = add_vec_profile_off + base * 4;
        if (m & 1) != 0 {
            let bytes: Vec<u8> = add_plain[base..base + layer_stride]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            base_uploads.push(OwnedUpload {
                buffer: "obs_steer_add_plain".to_owned(),
                offset: byte_off,
                bytes,
            });
        }
        if (m & 2) != 0 {
            let bytes: Vec<u8> = add_rms[base..base + layer_stride]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            base_uploads.push(OwnedUpload {
                buffer: "obs_steer_add_rms".to_owned(),
                offset: byte_off,
                bytes,
            });
        }
    }
    base_uploads.push(OwnedUpload {
        buffer: "obs_steer_add_mask".to_owned(),
        offset: add_mask_profile_off,
        bytes: add_mask_bytes,
    });
    base_uploads.push(OwnedUpload {
        buffer: "obs_steer_flags".to_owned(),
        offset: flags_profile_off,
        bytes: flags_bytes,
    });
    if geom.has_global_active {
        let global_active = i32::from(digest.is_some() || other_profiles_active);
        base_uploads.push(OwnedUpload {
            buffer: "obs_steer_global_active".to_owned(),
            offset: 0,
            bytes: global_active.to_le_bytes().to_vec(),
        });
    }

    let per_rank = (0..world_size).map(|_| base_uploads.clone()).collect();
    let summary = SteeringSummary {
        num_ablate: ablations.len(),
        any_additive,
        ablations_meta,
        active_additive_layers,
    };
    Ok((per_rank, digest, summary))
}

fn pack_clear_all_steering_uploads(
    geom: &SteeringGeometry,
    world_size: usize,
) -> Vec<Vec<OwnedUpload>> {
    let mut base_uploads = vec![
        OwnedUpload {
            buffer: "obs_steer_add_mask".to_owned(),
            offset: 0,
            bytes: vec![0u8; geom.num_profiles * geom.num_layers * 4],
        },
        OwnedUpload {
            buffer: "obs_steer_flags".to_owned(),
            offset: 0,
            bytes: vec![0u8; geom.num_profiles * 2 * 4],
        },
    ];
    if geom.has_global_active {
        base_uploads.push(OwnedUpload {
            buffer: "obs_steer_global_active".to_owned(),
            offset: 0,
            bytes: 0i32.to_le_bytes().to_vec(),
        });
    }
    (0..world_size).map(|_| base_uploads.clone()).collect()
}

// ---------------------------------------------------------------------------
// Hot MoE router logit-bias packing (`obs_router_bias_*` buffers)
// ---------------------------------------------------------------------------

#[derive(Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct RouterBiasRequest {
    #[serde(default)]
    pub(super) profile: Option<usize>,
    #[serde(default)]
    pub(super) layers: Vec<RouterBiasLayerInput>,
    #[serde(default)]
    pub(super) clear: bool,
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct RouterBiasLayerInput {
    pub(super) layer: usize,
    pub(super) biases: Value,
}

fn parse_router_bias_layer(
    layer: usize,
    raw: &Value,
    num_experts: usize,
) -> Result<(Vec<u16>, usize, f32, f32)> {
    let arr = raw.as_array().ok_or_else(|| {
        Error::admission(
            AdmissionError::Invalid,
            format!(
                "router_bias layer {layer} biases must be a dense float array or sparse [[expert_id, bias], ...] array"
            ),
        )
    })?;
    let mut bf16_row = vec![0u16; num_experts];
    let mut nonzero = 0usize;
    let mut min_bias = f32::INFINITY;
    let mut max_bias = f32::NEG_INFINITY;
    if arr.is_empty() {
        return Ok((bf16_row, 0, 0.0, 0.0));
    }
    let convert_bias = |raw_val: &Value, context: &str| -> Result<(u16, f32)> {
        let wide = raw_val.as_f64().ok_or_else(|| {
            Error::admission(
                AdmissionError::Invalid,
                format!("router_bias {context} must be a finite number"),
            )
        })?;
        let val = crate::model::contract::narrow_core_parameter(wide).ok_or_else(|| {
            Error::admission(
                AdmissionError::Invalid,
                format!("router_bias {context} is outside finite FP32 range"),
            )
        })?;
        let canonical = crate::model::contract::canonical_core_parameter(val);
        let bits = f32_to_bf16_bits(canonical).map_err(|_| {
            Error::admission(
                AdmissionError::Invalid,
                format!("router_bias {context} overflows finite BF16 range"),
            )
        })?;
        let bits = if (bits & 0x7FFF) == 0 { 0u16 } else { bits };
        let rounded = f32::from_bits(u32::from(bits) << 16);
        Ok((bits, rounded))
    };

    if arr[0].is_array() {
        let mut seen = BTreeSet::new();
        for (idx, item) in arr.iter().enumerate() {
            let pair = item.as_array().filter(|p| p.len() == 2).ok_or_else(|| {
                Error::admission(
                    AdmissionError::Invalid,
                    format!(
                        "router_bias layer {layer} sparse entry[{idx}] must be [expert_id, bias]"
                    ),
                )
            })?;
            let expert_id = pair[0]
                .as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| {
                    Error::admission(
                        AdmissionError::Invalid,
                        format!(
                            "router_bias layer {layer} sparse entry[{idx}] expert_id must be a non-negative integer"
                        ),
                    )
                })?;
            if expert_id >= num_experts {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    format!(
                        "router_bias layer {layer} expert_id {expert_id} exceeds num_experts {num_experts}"
                    ),
                ));
            }
            if !seen.insert(expert_id) {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    format!("router_bias layer {layer} has duplicate expert_id {expert_id}"),
                ));
            }
            let (bits, rounded) = convert_bias(
                &pair[1],
                &format!("layer {layer} expert {expert_id}"),
            )?;
            bf16_row[expert_id] = bits;
            if bits != 0 {
                nonzero += 1;
                min_bias = min_bias.min(rounded);
                max_bias = max_bias.max(rounded);
            }
        }
    } else {
        if arr.len() != num_experts {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "router_bias layer {layer} dense biases length {} does not match num_experts {num_experts}",
                    arr.len()
                ),
            ));
        }
        for (expert_id, item) in arr.iter().enumerate() {
            let (bits, rounded) = convert_bias(
                item,
                &format!("layer {layer} expert {expert_id}"),
            )?;
            bf16_row[expert_id] = bits;
            if bits != 0 {
                nonzero += 1;
                min_bias = min_bias.min(rounded);
                max_bias = max_bias.max(rounded);
            }
        }
    }
    if nonzero == 0 {
        min_bias = 0.0;
        max_bias = 0.0;
    }
    Ok((bf16_row, nonzero, min_bias, max_bias))
}

fn pack_router_bias_profile_uploads(
    profile: usize,
    spec: RouterBiasRequest,
    geom: &RouterBiasGeometry,
    world_size: usize,
    other_profiles_active: bool,
) -> Result<(
    Vec<Vec<OwnedUpload>>,
    Option<[u8; 32]>,
    Vec<RouterBiasLayerSummary>,
)> {
    if profile >= geom.num_profiles {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!(
                "router_bias profile {profile} exceeds exported profile count {}",
                geom.num_profiles
            ),
        ));
    }
    let layers = if spec.clear { Vec::new() } else { spec.layers };
    let mut active = vec![0i32; geom.num_layers];
    let mut layer_tables: Vec<Option<Vec<u16>>> = vec![None; geom.num_layers];
    let mut summaries = Vec::new();
    let mut seen_layers = BTreeSet::new();

    for entry in &layers {
        if entry.layer >= geom.num_layers {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "router_bias layer {} exceeds num_layers {}",
                    entry.layer, geom.num_layers
                ),
            ));
        }
        if !seen_layers.insert(entry.layer) {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!("duplicate router_bias entry for layer {}", entry.layer),
            ));
        }
        let (bf16_row, nonzero, min_bias, max_bias) =
            parse_router_bias_layer(entry.layer, &entry.biases, geom.num_experts)?;
        if nonzero > 0 {
            active[entry.layer] = 1;
            layer_tables[entry.layer] = Some(bf16_row);
            summaries.push(RouterBiasLayerSummary {
                layer: entry.layer,
                nonzero_experts: nonzero,
                min_bias,
                max_bias,
            });
        }
    }
    summaries.sort_by_key(|s| s.layer);

    let profile_active = active.iter().any(|&a| a != 0);
    let digest = if !profile_active {
        None
    } else {
        let mut hasher = Sha256::new();
        hasher.update(b"flare-router-bias-v1\0");
        for (layer, &flag) in active.iter().enumerate() {
            hasher.update(flag.to_le_bytes());
            if flag != 0
                && let Some(row) = &layer_tables[layer]
            {
                for &bits in row {
                    hasher.update(bits.to_le_bytes());
                }
            }
        }
        Some(hasher.finalize().into())
    };

    let mut base_uploads = Vec::new();
    for (layer, row_opt) in layer_tables.into_iter().enumerate() {
        if let Some(row) = row_opt {
            let byte_off = (profile * geom.num_layers + layer) * geom.num_experts * 2;
            let bytes: Vec<u8> = row.iter().flat_map(|b| b.to_le_bytes()).collect();
            base_uploads.push(OwnedUpload {
                buffer: "obs_router_bias_table".to_owned(),
                offset: byte_off,
                bytes,
            });
        }
    }
    let active_off = profile * geom.num_layers * 4;
    let active_bytes: Vec<u8> = active.iter().flat_map(|v| v.to_le_bytes()).collect();
    base_uploads.push(OwnedUpload {
        buffer: "obs_router_bias_active".to_owned(),
        offset: active_off,
        bytes: active_bytes,
    });
    let enable = i32::from(profile_active || other_profiles_active);
    base_uploads.push(OwnedUpload {
        buffer: "obs_router_bias_enable".to_owned(),
        offset: 0,
        bytes: enable.to_le_bytes().to_vec(),
    });

    let per_rank = (0..world_size).map(|_| base_uploads.clone()).collect();
    Ok((per_rank, digest, summaries))
}

fn pack_clear_all_router_bias_uploads(
    geom: &RouterBiasGeometry,
    world_size: usize,
) -> Vec<Vec<OwnedUpload>> {
    let base_uploads = vec![
        OwnedUpload {
            buffer: "obs_router_bias_active".to_owned(),
            offset: 0,
            bytes: vec![0u8; geom.num_profiles * geom.num_layers * 4],
        },
        OwnedUpload {
            buffer: "obs_router_bias_enable".to_owned(),
            offset: 0,
            bytes: 0i32.to_le_bytes().to_vec(),
        },
    ];
    (0..world_size).map(|_| base_uploads.clone()).collect()
}

// ---------------------------------------------------------------------------
// CPU-side Shadow / Delta Engram overlay builder (`/admin/engram_overlay`)
// ---------------------------------------------------------------------------

#[derive(Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct EngramOverlayRequest {
    #[serde(default)]
    pub(super) deltas: Vec<EngramDeltaEntryInput>,
    #[serde(default = "default_one")]
    pub(super) untrusted_scale: f32,
    #[serde(default)]
    pub(super) untrusted_dampen: Vec<EngramDampenEntryInput>,
    #[serde(default)]
    pub(super) untrusted_marker: Option<Vec<f32>>,
    #[serde(default)]
    pub(super) untrusted_layer_markers: Vec<EngramLayerMarkerInput>,
    #[serde(default)]
    pub(super) clear: bool,
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct EngramDeltaEntryInput {
    #[serde(alias = "layer_idx")]
    pub(super) layer: u16,
    #[serde(alias = "head_idx")]
    pub(super) head: u16,
    /// Global checkpoint table row index (`[head_start, head_end)` when head bounds are known).
    #[serde(default, alias = "row_index")]
    pub(super) row: Option<u64>,
    /// Per-head hashed row offset (`0 .. head_rows`), translated to global row `head_start + head_offset`.
    #[serde(default, alias = "local_row")]
    pub(super) head_offset: Option<u64>,
    pub(super) delta: Vec<f32>,
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct EngramDampenEntryInput {
    #[serde(alias = "layer_idx")]
    pub(super) layer: u16,
    #[serde(alias = "head_idx")]
    pub(super) head: u16,
    #[serde(default, alias = "row_index")]
    pub(super) row: Option<u64>,
    #[serde(default, alias = "local_row")]
    pub(super) head_offset: Option<u64>,
    pub(super) scale: f32,
}

fn resolve_engram_entry_global_row(
    table: &EngramTableSummary,
    head: u16,
    row: Option<u64>,
    head_offset: Option<u64>,
    field_label: &str,
) -> Result<u64> {
    if usize::from(head) >= table.heads {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!(
                "{field_label} head {head} exceeds layer {} head count {}",
                table.layer, table.heads
            ),
        ));
    }
    match (row, head_offset) {
        (Some(_), Some(_)) => Err(Error::admission(
            AdmissionError::Invalid,
            format!("{field_label} must specify either `row`/`row_index` or `head_offset`, not both"),
        )),
        (None, None) => Err(Error::admission(
            AdmissionError::Invalid,
            format!("{field_label} must specify either `row`/`row_index` or `head_offset`"),
        )),
        (Some(r), None) => {
            if let Some(&(start, end)) = table.head_bounds.get(usize::from(head)) {
                if r < start || r >= end {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        format!(
                            "{field_label} global row {r} is outside layer {} head {head} range [{start}, {end}); pass `head_offset` for per-head offset 0..{}",
                            table.layer,
                            end.saturating_sub(start)
                        ),
                    ));
                }
                Ok(r)
            } else if r >= table.rows {
                Err(Error::admission(
                    AdmissionError::Invalid,
                    format!(
                        "{field_label} row {r} exceeds layer {} row count {}",
                        table.layer, table.rows
                    ),
                ))
            } else {
                Ok(r)
            }
        }
        (None, Some(offset)) => {
            if let Some(&(start, end)) = table.head_bounds.get(usize::from(head)) {
                let len = end.saturating_sub(start);
                if offset >= len {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        format!(
                            "{field_label} head_offset {offset} exceeds layer {} head {head} size {len}",
                            table.layer
                        ),
                    ));
                }
                Ok(start.saturating_add(offset))
            } else if offset >= table.rows {
                Err(Error::admission(
                    AdmissionError::Invalid,
                    format!(
                        "{field_label} head_offset {offset} exceeds layer {} row count {}",
                        table.layer, table.rows
                    ),
                ))
            } else {
                Ok(offset)
            }
        }
    }
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct EngramLayerMarkerInput {
    #[serde(alias = "layer_idx")]
    pub(super) layer: u16,
    pub(super) marker: Vec<f32>,
}

fn build_engram_overlay_state(
    spec: EngramOverlayRequest,
    geom: &EngramOverlayGeometry,
) -> Result<Option<Arc<EngramOverlayState>>> {
    if spec.clear {
        return Ok(None);
    }
    if !spec.untrusted_scale.is_finite() || spec.untrusted_scale < 0.0 {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "engram_overlay.untrusted_scale must be finite and >= 0.0",
        ));
    }
    let untrusted_scale = crate::model::contract::canonical_core_parameter(spec.untrusted_scale);
    let table_for_layer = |layer: u16| -> Result<&EngramTableSummary> {
        geom.tables
            .iter()
            .find(|t| t.layer == layer)
            .ok_or_else(|| {
                Error::admission(
                    AdmissionError::Invalid,
                    format!("engram_overlay references unknown Engram layer {layer}"),
                )
            })
    };

    let mut deltas = std::collections::HashMap::with_capacity(spec.deltas.len());
    for (idx, entry) in spec.deltas.into_iter().enumerate() {
        let table = table_for_layer(entry.layer)?;
        let label = format!("engram_overlay.deltas[{idx}]");
        let resolved_row =
            resolve_engram_entry_global_row(table, entry.head, entry.row, entry.head_offset, &label)?;
        if entry.delta.len() != table.head_dim || entry.delta.iter().any(|v| !v.is_finite()) {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "engram_overlay.deltas[{idx}] delta must contain {} finite floats",
                    table.head_dim
                ),
            ));
        }
        let clean: Vec<f32> = entry
            .delta
            .into_iter()
            .map(crate::model::contract::canonical_core_parameter)
            .collect();
        let key = EngramRowKey {
            layer_idx: entry.layer,
            head_idx: entry.head,
            row_index: resolved_row,
        };
        if deltas.insert(key, clean).is_some() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "duplicate engram_overlay delta for layer {} head {} row {}",
                    entry.layer, entry.head, resolved_row
                ),
            ));
        }
    }

    let mut untrusted_dampen = std::collections::HashMap::with_capacity(spec.untrusted_dampen.len());
    for (idx, entry) in spec.untrusted_dampen.into_iter().enumerate() {
        let table = table_for_layer(entry.layer)?;
        let label = format!("engram_overlay.untrusted_dampen[{idx}]");
        let resolved_row =
            resolve_engram_entry_global_row(table, entry.head, entry.row, entry.head_offset, &label)?;
        if !entry.scale.is_finite() || entry.scale < 0.0 {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!("engram_overlay.untrusted_dampen[{idx}] scale must be finite and >= 0.0"),
            ));
        }
        let key = EngramRowKey {
            layer_idx: entry.layer,
            head_idx: entry.head,
            row_index: resolved_row,
        };
        let clean = crate::model::contract::canonical_core_parameter(entry.scale);
        if untrusted_dampen.insert(key, clean).is_some() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "duplicate engram_overlay untrusted_dampen for layer {} head {} row {}",
                    entry.layer, entry.head, resolved_row
                ),
            ));
        }
    }

    let untrusted_marker = match spec.untrusted_marker {
        Some(vec) => {
            if geom.tables.is_empty() {
                return Err(Error::admission(
                    AdmissionError::Feature,
                    "no Engram tables available for untrusted_marker",
                ));
            }
            let expected_dim = geom.tables[0].head_dim;
            if geom.tables.iter().any(|t| t.head_dim != expected_dim) {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "tables have differing head_dim; use untrusted_layer_markers instead of untrusted_marker",
                ));
            }
            if vec.len() != expected_dim || vec.iter().any(|v| !v.is_finite()) {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    format!(
                        "engram_overlay.untrusted_marker must contain {expected_dim} finite floats"
                    ),
                ));
            }
            Some(
                vec.into_iter()
                    .map(crate::model::contract::canonical_core_parameter)
                    .collect::<Vec<_>>(),
            )
        }
        None => None,
    };

    let mut untrusted_layer_markers =
        std::collections::HashMap::with_capacity(spec.untrusted_layer_markers.len());
    for (idx, entry) in spec.untrusted_layer_markers.into_iter().enumerate() {
        let table = table_for_layer(entry.layer)?;
        if entry.marker.len() != table.head_dim || entry.marker.iter().any(|v| !v.is_finite()) {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "engram_overlay.untrusted_layer_markers[{idx}] must contain {} finite floats",
                    table.head_dim
                ),
            ));
        }
        let clean: Vec<f32> = entry
            .marker
            .into_iter()
            .map(crate::model::contract::canonical_core_parameter)
            .collect();
        if untrusted_layer_markers.insert(entry.layer, clean).is_some() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "duplicate engram_overlay untrusted_layer_markers entry for layer {}",
                    entry.layer
                ),
            ));
        }
    }

    if deltas.is_empty()
        && untrusted_scale == 1.0
        && untrusted_dampen.is_empty()
        && untrusted_marker.is_none()
        && untrusted_layer_markers.is_empty()
    {
        return Ok(None);
    }

    let mut hasher = Sha256::new();
    hasher.update(b"flare-engram-overlay-v1\0");
    hasher.update(untrusted_scale.to_bits().to_le_bytes());

    let mut delta_keys: Vec<EngramRowKey> = deltas.keys().copied().collect();
    delta_keys.sort_unstable();
    hasher.update((delta_keys.len() as u64).to_le_bytes());
    for key in delta_keys {
        hasher.update(key.layer_idx.to_le_bytes());
        hasher.update(key.head_idx.to_le_bytes());
        hasher.update(key.row_index.to_le_bytes());
        let vec = &deltas[&key];
        hasher.update((vec.len() as u32).to_le_bytes());
        for &v in vec {
            hasher.update(v.to_bits().to_le_bytes());
        }
    }

    let mut dampen_keys: Vec<EngramRowKey> = untrusted_dampen.keys().copied().collect();
    dampen_keys.sort_unstable();
    hasher.update((dampen_keys.len() as u64).to_le_bytes());
    for key in dampen_keys {
        hasher.update(key.layer_idx.to_le_bytes());
        hasher.update(key.head_idx.to_le_bytes());
        hasher.update(key.row_index.to_le_bytes());
        hasher.update(untrusted_dampen[&key].to_bits().to_le_bytes());
    }

    match &untrusted_marker {
        Some(vec) => {
            hasher.update([1u8]);
            hasher.update((vec.len() as u32).to_le_bytes());
            for &v in vec {
                hasher.update(v.to_bits().to_le_bytes());
            }
        }
        None => hasher.update([0u8]),
    }

    let mut marker_layers: Vec<u16> = untrusted_layer_markers.keys().copied().collect();
    marker_layers.sort_unstable();
    hasher.update((marker_layers.len() as u64).to_le_bytes());
    for layer in marker_layers {
        hasher.update(layer.to_le_bytes());
        let vec = &untrusted_layer_markers[&layer];
        hasher.update((vec.len() as u32).to_le_bytes());
        for &v in vec {
            hasher.update(v.to_bits().to_le_bytes());
        }
    }

    let digest: [u8; 32] = hasher.finalize().into();
    Ok(Some(Arc::new(EngramOverlayState::new(
        deltas,
        untrusted_scale,
        untrusted_dampen,
        untrusted_marker,
        untrusted_layer_markers,
        digest,
    ))))
}

// ---------------------------------------------------------------------------
// Dynamic sparse logit-bias packing (`obs_lexotomy_*` buffers)
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LexotomyRequest {
    #[serde(default)]
    entries: Option<Vec<LexotomyEntry>>,
    #[serde(default)]
    biases: Option<BTreeMap<String, f32>>,
    #[serde(default)]
    clear: bool,
}

fn pack_lexotomy_uploads(
    spec: LexotomyRequest,
    geom: &LexotomyGeometry,
    world_size: usize,
) -> Result<(Vec<Vec<OwnedUpload>>, Vec<LexotomyEntry>)> {
    if spec.entries.is_some() && spec.biases.is_some() {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "lexotomy request must supply either `entries` or `biases`, not both",
        ));
    }
    let mut entries = if spec.clear {
        Vec::new()
    } else if let Some(list) = spec.entries {
        list
    } else if let Some(map) = spec.biases {
        let mut list = Vec::with_capacity(map.len());
        for (raw_id, bias) in map {
            let token_id = raw_id.parse::<u32>().map_err(|_| {
                Error::admission(
                    AdmissionError::Invalid,
                    format!("invalid lexotomy token_id key {raw_id:?}"),
                )
            })?;
            list.push(LexotomyEntry { token_id, bias });
        }
        list
    } else {
        Vec::new()
    };

    if entries.len() > geom.max_entries {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!(
                "lexotomy entry count {} exceeds maximum {}",
                entries.len(),
                geom.max_entries
            ),
        ));
    }
    let mut seen = BTreeSet::new();
    for entry in &mut entries {
        if (entry.token_id as usize) >= geom.vocab_size || i32::try_from(entry.token_id).is_err() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "lexotomy token_id {} is outside vocabulary size {}",
                    entry.token_id, geom.vocab_size
                ),
            ));
        }
        if !entry.bias.is_finite() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "lexotomy bias for token_id {} must be finite",
                    entry.token_id
                ),
            ));
        }
        if !seen.insert(entry.token_id) {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!("duplicate lexotomy token_id {}", entry.token_id),
            ));
        }
        entry.bias = crate::model::contract::canonical_core_parameter(entry.bias);
    }
    entries.sort_by_key(|e| e.token_id);

    let count_bytes = (entries.len() as i32).to_le_bytes().to_vec();
    let mut base_uploads = Vec::new();
    if !entries.is_empty() {
        let ids_bytes: Vec<u8> = entries
            .iter()
            .flat_map(|e| (e.token_id as i32).to_le_bytes())
            .collect();
        let biases_bytes: Vec<u8> = entries
            .iter()
            .flat_map(|e| e.bias.to_le_bytes())
            .collect();
        base_uploads.push(OwnedUpload {
            buffer: "obs_lexotomy_ids".to_owned(),
            offset: 0,
            bytes: ids_bytes,
        });
        base_uploads.push(OwnedUpload {
            buffer: "obs_lexotomy_biases".to_owned(),
            offset: 0,
            bytes: biases_bytes,
        });
    }
    base_uploads.push(OwnedUpload {
        buffer: "obs_lexotomy_count".to_owned(),
        offset: 0,
        bytes: count_bytes,
    });
    let per_rank = (0..world_size).map(|_| base_uploads.clone()).collect();
    Ok((per_rank, entries))
}

// ---------------------------------------------------------------------------
// Loopback-gated fail-closed HTTP admin router
// ---------------------------------------------------------------------------

fn peer_is_loopback(extensions: &axum::http::Extensions) -> bool {
    if let Some(ConnectInfo(super::listener::PeerAddr(addr))) =
        extensions.get::<ConnectInfo<super::listener::PeerAddr>>()
    {
        return addr.ip().to_canonical().is_loopback();
    }
    extensions
        .get::<ConnectInfo<std::net::SocketAddr>>()
        .is_some_and(|ConnectInfo(addr)| addr.ip().to_canonical().is_loopback())
}

/// True when `auth_header` satisfies the dedicated admin authentication policy:
/// constant-time `Bearer <admin_api_key>` when configured; or when `admin_api_key` is
/// unset and `allow_unauthenticated_admin` is enabled (outside Signed QoS), requires
/// constant-time `Bearer <api_key>` whenever a serving `api_key` is configured.
pub(super) fn has_valid_admin_auth(state: &HttpState, auth_header: Option<&[u8]>) -> bool {
    if let Some(admin_key) = &state.admin_api_key {
        let bearer = auth_header.and_then(|value| value.strip_prefix(b"Bearer "));
        return bearer.is_some_and(|v| super::constant_time_eq(v, admin_key.as_bytes()));
    }
    if !(state.qos.is_none() && state.allow_unauthenticated_admin) {
        return false;
    }
    if let Some(api_key) = &state.api_key {
        let bearer = auth_header.and_then(|value| value.strip_prefix(b"Bearer "));
        return bearer.is_some_and(|v| super::constant_time_eq(v, api_key.as_bytes()));
    }
    true
}

/// True when request extensions indicate a loopback peer (`127.0.0.1` / `::1`) on a
/// listener that explicitly allows admin controls (`AdminListenerEnabled(true)`) AND
/// the caller presented valid dedicated admin credentials.
pub(super) fn is_admin_authorized_parts(
    state: &HttpState,
    extensions: &axum::http::Extensions,
    auth_header: Option<&[u8]>,
) -> bool {
    let listener_allows = extensions
        .get::<super::AdminListenerEnabled>()
        .is_some_and(|flag| flag.0);
    listener_allows && peer_is_loopback(extensions) && has_valid_admin_auth(state, auth_header)
}

/// True when `request` arrived from a loopback peer (`127.0.0.1` / `::1`) on a listener
/// that allows admin controls AND presented valid dedicated admin credentials.
///
/// When `admin_api_key` is unset (`allow_unauthenticated_admin`), non-`GET/HEAD/OPTIONS`
/// HTTP requests must also satisfy `check_browser_origin_headers` to block cross-origin
/// privilege elevation.
pub(super) fn is_admin_authorized_request(state: &HttpState, request: &Request) -> bool {
    let mut values = request.headers().get_all(header::AUTHORIZATION).iter();
    let first = values.next();
    if values.next().is_some() {
        return false;
    }
    if !is_admin_authorized_parts(state, request.extensions(), first.map(|v| v.as_bytes())) {
        return false;
    }
    if state.admin_api_key.is_none()
        && !matches!(
            *request.method(),
            axum::http::Method::GET | axum::http::Method::HEAD | axum::http::Method::OPTIONS
        )
        && super::check_browser_origin_headers(
            request.headers(),
            request
                .uri()
                .authority()
                .map(axum::http::uri::Authority::as_str),
            &state.allowed_origins,
        )
        .is_err()
    {
        return false;
    }
    true
}

/// Header-map variant of [`is_admin_authorized_request`] for WebSocket upgrade handlers.
pub(super) fn is_admin_authorized_headers(
    state: &HttpState,
    extensions: &axum::http::Extensions,
    headers: &axum::http::HeaderMap,
    uri_authority: Option<&str>,
) -> bool {
    let mut values = headers.get_all(header::AUTHORIZATION).iter();
    let first = values.next();
    if values.next().is_some() {
        return false;
    }
    if !is_admin_authorized_parts(state, extensions, first.map(|v| v.as_bytes())) {
        return false;
    }
    if state.admin_api_key.is_none()
        && super::check_browser_origin_headers(headers, uri_authority, &state.allowed_origins)
            .is_err()
    {
        return false;
    }
    true
}

/// Tonic gRPC variant of [`is_admin_authorized_request`].
pub(super) fn is_admin_authorized_grpc(
    state: &HttpState,
    extensions: &axum::http::Extensions,
    metadata: &tonic::metadata::MetadataMap,
) -> bool {
    let mut values = metadata.as_ref().get_all(header::AUTHORIZATION).iter();
    let first = values.next();
    if values.next().is_some() {
        return false;
    }
    if !is_admin_authorized_parts(state, extensions, first.map(|v| v.as_bytes())) {
        return false;
    }
    if state.admin_api_key.is_none()
        && super::check_browser_origin_headers(metadata.as_ref(), None, &state.allowed_origins)
            .is_err()
    {
        return false;
    }
    true
}

/// Fail-closed gate rejecting client-supplied `untrusted_spans`, `untrusted_image_indices`,
/// or privileged lab core parameters (`span_lora_slot`, `span_lora_scale`, `steer_profile`,
/// `router_profile`) on non-admin connections. Locked server aliases inject those parameters
/// server-side AFTER this check passes.
pub(super) fn validate_client_lab_controls(
    admin_authorized: bool,
    untrusted_spans_supplied: bool,
    client_core_parameters: &CoreParameters,
) -> std::result::Result<(), (StatusCode, String)> {
    validate_client_lab_controls_with_images(
        admin_authorized,
        untrusted_spans_supplied,
        false,
        client_core_parameters,
    )
}

pub(super) fn validate_client_lab_controls_with_images(
    admin_authorized: bool,
    untrusted_spans_supplied: bool,
    untrusted_image_indices_supplied: bool,
    client_core_parameters: &CoreParameters,
) -> std::result::Result<(), (StatusCode, String)> {
    if admin_authorized {
        return Ok(());
    }
    if untrusted_spans_supplied {
        return Err((
            StatusCode::FORBIDDEN,
            "untrusted_spans is restricted to loopback admin-authorized requests".to_owned(),
        ));
    }
    if untrusted_image_indices_supplied {
        return Err((
            StatusCode::FORBIDDEN,
            "untrusted_image_indices is restricted to loopback admin-authorized requests"
                .to_owned(),
        ));
    }
    for &param in PRIVILEGED_LAB_CORE_PARAMETERS {
        if client_core_parameters.contains_key(param) {
            return Err((
                StatusCode::FORBIDDEN,
                format!(
                    "core_parameters.{param} cannot be supplied by untrusted clients; use a locked model alias or loopback admin channel"
                ),
            ));
        }
    }
    Ok(())
}

/// Middleware rejecting any request whose TCP peer address is not loopback (`127.0.0.1` / `::1`).
pub(super) async fn require_loopback_peer(request: Request, next: Next) -> Response {
    if !peer_is_loopback(request.extensions()) {
        return admin_error(
            StatusCode::FORBIDDEN,
            "overlay admin endpoints accept loopback connections only",
        );
    }
    next.run(request).await
}

pub(super) fn parse_admin_json<T: serde::de::DeserializeOwned>(
    body: &[u8],
    context: &str,
) -> std::result::Result<T, Response> {
    if let Err((status, message)) =
        crate::security::validate_json_safety(body, crate::security::MAX_JSON_NESTING_DEPTH)
    {
        return Err(admin_error(status, message));
    }
    serde_json::from_slice(body).map_err(|err| {
        admin_error(StatusCode::BAD_REQUEST, format!("invalid {context}: {err}"))
    })
}

fn parse_admin_json_error<T: serde::de::DeserializeOwned>(body: &[u8], context: &str) -> Result<T> {
    if let Err((_, message)) =
        crate::security::validate_json_safety(body, crate::security::MAX_JSON_NESTING_DEPTH)
    {
        return Err(Error::admission(AdmissionError::Invalid, message));
    }
    serde_json::from_slice(body).map_err(|err| {
        Error::admission(AdmissionError::Invalid, format!("invalid {context}: {err}"))
    })
}

pub(super) fn admin_error(status: StatusCode, message: impl std::fmt::Display) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "message": message.to_string(),
                "type": "admin_error",
            }
        })),
    )
        .into_response()
}

pub(super) fn map_overlay_error(error: Error) -> Response {
    let status = super::status(&error);
    admin_error(status, error)
}

/// Construct the loopback-gated `/admin/*` router for LoRA, steering, router bias,
/// CPU Engram overlay, and lexotomy overlays.
pub(super) fn admin_router(state: Arc<HttpState>) -> Router {
    Router::new()
        .route(
            "/admin/loras",
            get(get_loras).post(
                post_lora.layer(DefaultBodyLimit::max(MAX_ADMIN_LORA_BODY_BYTES)),
            ),
        )
        .route(
            "/admin/loras/{name}",
            patch(patch_lora).delete(delete_lora),
        )
        .route(
            "/admin/steering",
            get(get_steering)
                .post(
                    post_steering.layer(DefaultBodyLimit::max(MAX_ADMIN_CONTROL_BODY_BYTES)),
                )
                .delete(delete_steering_all),
        )
        .route(
            "/admin/steering/{profile}",
            post(
                post_steering_profile
                    .layer(DefaultBodyLimit::max(MAX_ADMIN_CONTROL_BODY_BYTES)),
            )
            .delete(delete_steering_profile),
        )
        .route(
            "/admin/router_bias",
            get(get_router_bias)
                .post(
                    post_router_bias.layer(DefaultBodyLimit::max(MAX_ADMIN_CONTROL_BODY_BYTES)),
                )
                .delete(delete_router_bias_all),
        )
        .route(
            "/admin/router_bias/{profile}",
            post(
                post_router_bias_profile
                    .layer(DefaultBodyLimit::max(MAX_ADMIN_CONTROL_BODY_BYTES)),
            )
            .delete(delete_router_bias_profile),
        )
        .route(
            "/admin/engram_overlay",
            get(get_engram_overlay)
                .post(
                    post_engram_overlay
                        .layer(DefaultBodyLimit::max(MAX_ADMIN_CONTROL_BODY_BYTES)),
                )
                .delete(delete_engram_overlay),
        )
        .route(
            "/admin/lexotomy",
            get(get_lexotomy).post(
                post_lexotomy.layer(DefaultBodyLimit::max(MAX_ADMIN_CONTROL_BODY_BYTES)),
            ),
        )
        .with_state(state.clone())
        .route_layer(middleware::from_fn_with_state(state.clone(), super::admit_control))
        .route_layer(middleware::from_fn_with_state(state, super::admin_authorize))
        .route_layer(middleware::from_fn(require_loopback_peer))
}

async fn get_loras(State(state): State<Arc<HttpState>>) -> Response {
    Json(state.overlays.status_loras_json()).into_response()
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PostLoraJson {
    name: String,
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    safetensors_base64: Option<String>,
    #[serde(default)]
    adapter_config: Option<AdapterConfig>,
    #[serde(default)]
    slot: Option<usize>,
    #[serde(default = "default_one")]
    scale: f32,
    #[serde(default)]
    alias: Option<String>,
    #[serde(default)]
    uncensored_alias: Option<String>,
    #[serde(default)]
    allowed_scales: Vec<f32>,
    #[serde(default)]
    span_lora_slot: Option<i32>,
    #[serde(default)]
    span_lora_scale: Option<f32>,
    #[serde(default)]
    steer_profile: Option<i32>,
    #[serde(default)]
    router_profile: Option<i32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MultipartLoraMetadata {
    name: String,
    #[serde(default)]
    adapter_config: Option<AdapterConfig>,
    #[serde(default)]
    slot: Option<usize>,
    #[serde(default = "default_one")]
    scale: f32,
    #[serde(default)]
    alias: Option<String>,
    #[serde(default)]
    uncensored_alias: Option<String>,
    #[serde(default)]
    allowed_scales: Vec<f32>,
    #[serde(default)]
    span_lora_slot: Option<i32>,
    #[serde(default)]
    span_lora_scale: Option<f32>,
    #[serde(default)]
    steer_profile: Option<i32>,
    #[serde(default)]
    router_profile: Option<i32>,
}

async fn parse_post_lora_request(
    state: &Arc<HttpState>,
    request: Request,
) -> Result<LoadLoraRequest> {
    let content_type = request
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_owned();
    let is_multipart = content_type
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .eq_ignore_ascii_case("multipart/form-data");
    if is_multipart {
        let mut multipart =
            <Multipart as FromRequest<Arc<HttpState>>>::from_request(request, state)
                .await
                .map_err(|e| {
                    Error::admission(
                        AdmissionError::Invalid,
                        format!("invalid multipart LoRA upload: {e}"),
                    )
                })?;
        let mut metadata: Option<MultipartLoraMetadata> = None;
        let mut name_field: Option<String> = None;
        let mut slot_field: Option<usize> = None;
        let mut scale_field: Option<f32> = None;
        let mut alias_field: Option<String> = None;
        let mut uncensored_field: Option<String> = None;
        let mut allowed_scales_field: Option<Vec<f32>> = None;
        let mut adapter_config_field: Option<AdapterConfig> = None;
        let mut safetensors_bytes: Option<Bytes> = None;
        let mut total_field_bytes = 0usize;

        while let Some(mut field) = multipart.next_field().await.map_err(|e| {
            Error::admission(
                AdmissionError::Invalid,
                format!("malformed multipart field: {e}"),
            )
        })? {
            let field_name = field.name().unwrap_or("").to_owned();
            if matches!(
                field_name.as_str(),
                "safetensors" | "file" | "adapter_model"
            ) {
                let data = field.bytes().await.map_err(|e| {
                    Error::admission(
                        AdmissionError::Invalid,
                        format!("failed to read multipart field {field_name:?}: {e}"),
                    )
                })?;
                if data.len() > MAX_SAFETENSORS_FILE_BYTES {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        format!(
                            "safetensors upload size {} exceeds limit {MAX_SAFETENSORS_FILE_BYTES}",
                            data.len()
                        ),
                    ));
                }
                total_field_bytes = total_field_bytes.saturating_add(data.len());
                if total_field_bytes > MAX_ADMIN_LORA_BODY_BYTES {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        format!(
                            "multipart LoRA upload size exceeds limit {MAX_ADMIN_LORA_BODY_BYTES}"
                        ),
                    ));
                }
                safetensors_bytes = Some(data);
                continue;
            }
            // Stream non-file fields with a strict MAX_SAFETENSORS_HEADER_BYTES cap to avoid
            // buffering oversized JSON/text fields before validation.
            let mut data = Vec::new();
            while let Some(chunk) = field.chunk().await.map_err(|e| {
                Error::admission(
                    AdmissionError::Invalid,
                    format!("failed to read multipart field {field_name:?}: {e}"),
                )
            })? {
                if data.len().saturating_add(chunk.len()) > MAX_SAFETENSORS_HEADER_BYTES {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        format!(
                            "multipart field {field_name:?} exceeds maximum size {MAX_SAFETENSORS_HEADER_BYTES}"
                        ),
                    ));
                }
                total_field_bytes = total_field_bytes.saturating_add(chunk.len());
                if total_field_bytes > MAX_ADMIN_LORA_BODY_BYTES {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        format!(
                            "multipart LoRA upload size exceeds limit {MAX_ADMIN_LORA_BODY_BYTES}"
                        ),
                    ));
                }
                data.extend_from_slice(&chunk);
            }
            match field_name.as_str() {
                "metadata" => {
                    metadata = Some(parse_admin_json_error(&data, "multipart metadata JSON")?);
                }
                "adapter_config" => {
                    adapter_config_field =
                        Some(parse_admin_json_error(&data, "adapter_config JSON")?);
                }
                "name" => {
                    name_field = Some(
                        std::str::from_utf8(&data)
                            .map_err(|_| {
                                Error::admission(
                                    AdmissionError::Invalid,
                                    "multipart name field must be UTF-8",
                                )
                            })?
                            .trim()
                            .to_owned(),
                    );
                }
                "slot" => {
                    let s = std::str::from_utf8(&data)
                        .map_err(|_| {
                            Error::admission(
                                AdmissionError::Invalid,
                                "multipart slot field must be UTF-8",
                            )
                        })?
                        .trim()
                        .parse::<usize>()
                        .map_err(|_| {
                            Error::admission(
                                AdmissionError::Invalid,
                                "multipart slot field must be a non-negative integer",
                            )
                        })?;
                    slot_field = Some(s);
                }
                "scale" => {
                    let s = std::str::from_utf8(&data)
                        .map_err(|_| {
                            Error::admission(
                                AdmissionError::Invalid,
                                "multipart scale field must be UTF-8",
                            )
                        })?
                        .trim()
                        .parse::<f32>()
                        .map_err(|_| {
                            Error::admission(
                                AdmissionError::Invalid,
                                "multipart scale field must be a finite number",
                            )
                        })?;
                    scale_field = Some(s);
                }
                "alias" => {
                    let v = std::str::from_utf8(&data)
                        .map_err(|_| {
                            Error::admission(
                                AdmissionError::Invalid,
                                "multipart alias field must be UTF-8",
                            )
                        })?
                        .trim()
                        .to_owned();
                    if !v.is_empty() {
                        alias_field = Some(v);
                    }
                }
                "uncensored_alias" => {
                    let v = std::str::from_utf8(&data)
                        .map_err(|_| {
                            Error::admission(
                                AdmissionError::Invalid,
                                "multipart uncensored_alias field must be UTF-8",
                            )
                        })?
                        .trim()
                        .to_owned();
                    if !v.is_empty() {
                        uncensored_field = Some(v);
                    }
                }
                "allowed_scales" => {
                    allowed_scales_field = Some(parse_admin_json_error(
                        &data,
                        "multipart allowed_scales JSON array",
                    )?);
                }
                other => {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        format!("unexpected multipart field {other:?}"),
                    ));
                }
            }
        }
        let safetensors_bytes = safetensors_bytes.ok_or_else(|| {
            Error::admission(
                AdmissionError::Invalid,
                "multipart LoRA upload requires a `safetensors` file part",
            )
        })?;
        let (name, slot, scale, alias, uncensored_alias, allowed_scales, extra_alias_params, adapter_config) =
            if let Some(meta) = metadata {
                (
                    meta.name,
                    meta.slot,
                    meta.scale,
                    meta.alias,
                    meta.uncensored_alias,
                    meta.allowed_scales,
                    ExtraAliasParams {
                        span_lora_slot: meta.span_lora_slot,
                        span_lora_scale: meta.span_lora_scale,
                        steer_profile: meta.steer_profile,
                        router_profile: meta.router_profile,
                    },
                    adapter_config_field.or(meta.adapter_config),
                )
            } else {
                let name = name_field.ok_or_else(|| {
                    Error::admission(
                        AdmissionError::Invalid,
                        "multipart LoRA upload requires `metadata` or `name`",
                    )
                })?;
                (
                    name,
                    slot_field,
                    scale_field.unwrap_or(1.0),
                    alias_field,
                    uncensored_field,
                    allowed_scales_field.unwrap_or_default(),
                    ExtraAliasParams::default(),
                    adapter_config_field,
                )
            };
        return Ok(LoadLoraRequest {
            name,
            slot,
            scale,
            alias,
            uncensored_alias,
            allowed_scales,
            extra_alias_params,
            safetensors_bytes,
            adapter_config,
        });
    }

    let raw = axum::body::to_bytes(request.into_body(), MAX_ADMIN_LORA_BODY_BYTES)
        .await
        .map_err(|e| {
            Error::admission(
                AdmissionError::Invalid,
                format!("failed to read LoRA JSON body: {e}"),
            )
        })?;
    let payload: PostLoraJson = parse_admin_json_error(&raw, "LoRA JSON payload")?;
    drop(raw);
    let extra_alias_params = ExtraAliasParams {
        span_lora_slot: payload.span_lora_slot,
        span_lora_scale: payload.span_lora_scale,
        steer_profile: payload.steer_profile,
        router_profile: payload.router_profile,
    };
    match (payload.path, payload.safetensors_base64) {
        (Some(req_path), None) => {
            let Some(root) = state.overlays.lora_dir.clone() else {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "path-based LoRA loading is disabled unless --lora-dir is configured",
                ));
            };
            let explicit_config = payload.adapter_config;
            let (safetensors_bytes, adapter_config) = tokio::task::spawn_blocking(move || {
                let (weights_path, cfg_path) = resolve_adapter_path_in_allowlist(&root, &req_path)?;
                let weights = read_bounded_file(
                    &weights_path,
                    MAX_SAFETENSORS_FILE_BYTES,
                    "adapter safetensors",
                )?;
                let config = match (explicit_config, cfg_path) {
                    (Some(cfg), _) => Some(cfg),
                    (None, Some(path)) => {
                        let bytes = read_bounded_file(
                            &path,
                            MAX_SAFETENSORS_HEADER_BYTES,
                            "adapter_config.json",
                        )?;
                        Some(parse_admin_json_error::<AdapterConfig>(
                            &bytes,
                            "adapter_config.json",
                        )?)
                    }
                    (None, None) => None,
                };
                Ok::<_, Error>((Bytes::from(weights), config))
            })
            .await
            .map_err(|e| Error::from(format!("LoRA file load task failed: {e}")))??;
            Ok(LoadLoraRequest {
                name: payload.name,
                slot: payload.slot,
                scale: payload.scale,
                alias: payload.alias,
                uncensored_alias: payload.uncensored_alias,
                allowed_scales: payload.allowed_scales,
                extra_alias_params,
                safetensors_bytes,
                adapter_config,
            })
        }
        (None, Some(b64)) => {
            let decoded = base64::engine::general_purpose::STANDARD
                .decode(b64.as_bytes())
                .map_err(|e| {
                    Error::admission(
                        AdmissionError::Invalid,
                        format!("invalid safetensors_base64 payload: {e}"),
                    )
                })?;
            drop(b64);
            if decoded.len() > MAX_SAFETENSORS_FILE_BYTES {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    format!(
                        "decoded safetensors size {} exceeds limit {MAX_SAFETENSORS_FILE_BYTES}",
                        decoded.len()
                    ),
                ));
            }
            Ok(LoadLoraRequest {
                name: payload.name,
                slot: payload.slot,
                scale: payload.scale,
                alias: payload.alias,
                uncensored_alias: payload.uncensored_alias,
                allowed_scales: payload.allowed_scales,
                extra_alias_params,
                safetensors_bytes: Bytes::from(decoded),
                adapter_config: payload.adapter_config,
            })
        }
        (Some(_), Some(_)) => Err(Error::admission(
            AdmissionError::Invalid,
            "specify either `path` or `safetensors_base64`, not both",
        )),
        (None, None) => Err(Error::admission(
            AdmissionError::Invalid,
            "LoRA load request requires either `path` or `safetensors_base64`",
        )),
    }
}

async fn post_lora(State(state): State<Arc<HttpState>>, request: Request) -> Response {
    let model_runtime = match state.overlay_runtime() {
        Ok(rt) => Arc::clone(rt),
        Err(err) => return map_overlay_error(err),
    };
    let parsed_req = match parse_post_lora_request(&state, request).await {
        Ok(req) => req,
        Err(err) => return map_overlay_error(err),
    };
    let _guard = state.overlays.mutation_lock.lock().await;
    let state_for_blocking = Arc::clone(&state);
    let runtime_for_blocking = Arc::clone(&model_runtime);
    let result = tokio::task::spawn_blocking(move || {
        let model_cfg = runtime_for_blocking.config();
        state_for_blocking.overlays.load_lora_sync(
            parsed_req,
            model_cfg,
            &state_for_blocking.aliases,
            &|per_rank| runtime_for_blocking.upload_rank_buffers(per_rank),
        )
    })
    .await;
    match result {
        Ok(Ok(summary)) => (StatusCode::CREATED, Json(summary)).into_response(),
        Ok(Err(err)) => map_overlay_error(err),
        Err(err) => admin_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("LoRA load task failed: {err}"),
        ),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PatchLoraJson {
    scale: f32,
    #[serde(default)]
    allowed_scales: Option<Vec<f32>>,
}

async fn patch_lora(
    State(state): State<Arc<HttpState>>,
    AxumPath(name): AxumPath<String>,
    body: axum::body::Bytes,
) -> Response {
    let model_runtime = match state.overlay_runtime() {
        Ok(rt) => Arc::clone(rt),
        Err(err) => return map_overlay_error(err),
    };
    let payload: PatchLoraJson = match parse_admin_json(&body, "PATCH /admin/loras payload") {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let model_cfg = model_runtime.config();
    if let Err(err) = validate_lora_scale(model_cfg, payload.scale) {
        return map_overlay_error(err);
    }
    let _guard = state.overlays.mutation_lock.lock().await;
    let new_scale = crate::model::contract::canonical_core_parameter(payload.scale);
    let new_allowed = match &payload.allowed_scales {
        Some(list) => match canonicalize_allowed_scales(model_cfg, list) {
            Ok(v) => Some(v),
            Err(err) => return map_overlay_error(err),
        },
        None => None,
    };

    let mut live = state.overlays.live.write().unwrap_or_else(|e| e.into_inner());
    let Some(entry) = live
        .slots
        .iter_mut()
        .flatten()
        .find(|entry| entry.name == name)
    else {
        return admin_error(
            StatusCode::NOT_FOUND,
            format!("LoRA adapter {name:?} is not loaded"),
        );
    };
    if entry.draining {
        return admin_error(
            StatusCode::CONFLICT,
            format!("LoRA adapter {name:?} is draining for unload"),
        );
    }
    let effective_allowed = new_allowed
        .clone()
        .unwrap_or_else(|| entry.allowed_scales.clone());
    let updated_aliases = match build_lora_aliases(
        model_cfg,
        entry.alias.as_deref(),
        entry.uncensored_alias.as_deref(),
        entry.slot,
        new_scale,
        &effective_allowed,
        entry.extra_alias_params,
    ) {
        Ok(list) => list,
        Err(err) => return map_overlay_error(err),
    };
    entry.scale = new_scale;
    entry.allowed_scales = effective_allowed;
    let summary = entry.status_json();
    drop(live);

    if !updated_aliases.is_empty() {
        let mut alias_guard = state.aliases.write().unwrap_or_else(|e| e.into_inner());
        if let Err(err) = alias_guard.upsert_dynamic_aliases(updated_aliases) {
            return map_overlay_error(err);
        }
    }
    (StatusCode::OK, Json(summary)).into_response()
}

fn parse_wait_ms_query(uri: &Uri) -> Result<Option<u64>> {
    let Some(query) = uri.query() else {
        return Ok(None);
    };
    for pair in query.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (key, value) = pair.split_once('=').unwrap_or((pair, ""));
        if key == "wait_ms" {
            let parsed = value.parse::<u64>().map_err(|_| {
                Error::admission(
                    AdmissionError::Invalid,
                    format!("invalid wait_ms query parameter {value:?}"),
                )
            })?;
            return Ok(Some(parsed));
        }
    }
    Ok(None)
}

async fn delete_lora(
    State(state): State<Arc<HttpState>>,
    AxumPath(name): AxumPath<String>,
    uri: Uri,
) -> Response {
    let model_runtime = match state.overlay_runtime() {
        Ok(rt) => Arc::clone(rt),
        Err(err) => return map_overlay_error(err),
    };
    let Some(lora_geom) = state.overlays.geometry.lora.clone() else {
        return admin_error(
            StatusCode::BAD_REQUEST,
            "LoRA overlay slots are not exported in this model core",
        );
    };
    let wait_ms = match parse_wait_ms_query(&uri) {
        Ok(v) => v.unwrap_or(DEFAULT_DELETE_WAIT_MS).min(MAX_DELETE_WAIT_MS),
        Err(err) => return map_overlay_error(err),
    };
    let _guard = state.overlays.mutation_lock.lock().await;

    let (slot, tracker, retired_aliases) = {
        let mut live = state.overlays.live.write().unwrap_or_else(|e| e.into_inner());
        let Some(entry) = live
            .slots
            .iter_mut()
            .flatten()
            .find(|entry| entry.name == name)
        else {
            return admin_error(
                StatusCode::NOT_FOUND,
                format!("LoRA adapter {name:?} is not loaded"),
            );
        };
        if let Some(locked_alias) = state
            .aliases
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .static_alias_locking_lora_slot(entry.slot)
            .map(str::to_owned)
        {
            return admin_error(
                StatusCode::CONFLICT,
                format!(
                    "cannot unload LoRA adapter {name:?} in slot {}: locked by static --model-alias {locked_alias:?}",
                    entry.slot
                ),
            );
        }
        let active = entry.tracker.count();
        if active > 0 && wait_ms == 0 {
            return admin_error(
                StatusCode::CONFLICT,
                format!(
                    "cannot unload LoRA adapter {name:?} in slot {}: {active} request(s) in flight",
                    entry.slot
                ),
            );
        }
        entry.draining = true;
        (entry.slot, Arc::clone(&entry.tracker), entry.aliases())
    };

    // Wait for in-flight requests on this slot to drop their RAII leases.
    if tracker.count() > 0 {
        let deadline = Instant::now() + Duration::from_millis(wait_ms);
        loop {
            let notified = tracker.zero_notify.notified();
            if tracker.count() == 0 {
                break;
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                let mut live = state.overlays.live.write().unwrap_or_else(|e| e.into_inner());
                if let Some(entry) = live.slots.get_mut(slot).and_then(Option::as_mut) {
                    entry.draining = false;
                }
                return admin_error(
                    StatusCode::CONFLICT,
                    format!(
                        "timed out waiting for LoRA adapter {name:?} in slot {slot} to drain ({} request(s) still active)",
                        tracker.count()
                    ),
                );
            }
            let _ = tokio::time::timeout(remaining, notified).await;
        }
    }

    let any_other_loaded = {
        let live = state.overlays.live.read().unwrap_or_else(|e| e.into_inner());
        live.slots
            .iter()
            .enumerate()
            .any(|(idx, entry)| idx != slot && entry.is_some())
    };
    let uploads = clear_slot_uploads(&lora_geom, slot, any_other_loaded);
    let runtime_for_blocking = Arc::clone(&model_runtime);
    let upload_result =
        tokio::task::spawn_blocking(move || runtime_for_blocking.upload_rank_buffers(uploads))
            .await;
    match upload_result {
        Ok(Ok(())) => {}
        Ok(Err(err)) => {
            let mut live = state.overlays.live.write().unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = live.slots.get_mut(slot).and_then(Option::as_mut) {
                entry.draining = false;
            }
            return map_overlay_error(err);
        }
        Err(err) => {
            let mut live = state.overlays.live.write().unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = live.slots.get_mut(slot).and_then(Option::as_mut) {
                entry.draining = false;
            }
            return admin_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("LoRA unload task failed: {err}"),
            );
        }
    }

    if !retired_aliases.is_empty() {
        let mut alias_guard = state.aliases.write().unwrap_or_else(|e| e.into_inner());
        alias_guard.remove_dynamic_aliases(&retired_aliases);
    }
    {
        let mut live = state.overlays.live.write().unwrap_or_else(|e| e.into_inner());
        live.slots[slot] = None;
    }

    (
        StatusCode::OK,
        Json(json!({
            "deleted": name,
            "slot": slot,
            "global_active": any_other_loaded,
            "retired_aliases": retired_aliases,
        })),
    )
        .into_response()
}

fn parse_force_query(uri: &axum::http::Uri) -> bool {
    uri.query().is_some_and(|q| {
        q.split('&')
            .any(|pair| matches!(pair, "force=true" | "force=1" | "force"))
    })
}

async fn get_steering(State(state): State<Arc<HttpState>>) -> Response {
    Json(state.overlays.status_steering_json()).into_response()
}

async fn post_steering(
    State(state): State<Arc<HttpState>>,
    uri: axum::http::Uri,
    body: axum::body::Bytes,
) -> Response {
    post_steering_inner(state, None, parse_force_query(&uri), body).await
}

async fn post_steering_profile(
    State(state): State<Arc<HttpState>>,
    AxumPath(profile): AxumPath<usize>,
    uri: axum::http::Uri,
    body: axum::body::Bytes,
) -> Response {
    post_steering_inner(state, Some(profile), parse_force_query(&uri), body).await
}

async fn post_steering_inner(
    state: Arc<HttpState>,
    path_profile: Option<usize>,
    force: bool,
    body: axum::body::Bytes,
) -> Response {
    let model_runtime = match state.overlay_runtime() {
        Ok(rt) => Arc::clone(rt),
        Err(err) => return map_overlay_error(err),
    };
    if state.overlays.steering_geometry().is_none() {
        return admin_error(
            StatusCode::BAD_REQUEST,
            "dynamic steering overlay buffers are not exported in this model core",
        );
    }
    let mut spec: SteeringRequest = match parse_admin_json(&body, "POST /admin/steering JSON") {
        Ok(spec) => spec,
        Err(resp) => return resp,
    };
    if let Some(p) = path_profile {
        if let Some(body_p) = spec.profile
            && body_p != p
        {
            return admin_error(
                StatusCode::BAD_REQUEST,
                format!("steering profile mismatch between URL ({p}) and JSON body ({body_p})"),
            );
        }
        spec.profile = Some(p);
    }
    let _guard = state.overlays.mutation_lock.lock().await;
    let state_for_blocking = Arc::clone(&state);
    let runtime_for_blocking = Arc::clone(&model_runtime);
    match tokio::task::spawn_blocking(move || {
        state_for_blocking
            .overlays
            .apply_steering_spec_with_force(spec, force, &|uploads| {
                runtime_for_blocking.upload_rank_buffers(uploads)
            })
    })
    .await
    {
        Ok(Ok(summary)) => (StatusCode::OK, Json(summary)).into_response(),
        Ok(Err(err)) => map_overlay_error(err),
        Err(err) => admin_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("dynamic steering upload task failed: {err}"),
        ),
    }
}

async fn delete_steering_all(
    State(state): State<Arc<HttpState>>,
    uri: axum::http::Uri,
) -> Response {
    let model_runtime = match state.overlay_runtime() {
        Ok(rt) => Arc::clone(rt),
        Err(err) => return map_overlay_error(err),
    };
    let _guard = state.overlays.mutation_lock.lock().await;
    let state_for_blocking = Arc::clone(&state);
    let runtime_for_blocking = Arc::clone(&model_runtime);
    let force = parse_force_query(&uri);
    match tokio::task::spawn_blocking(move || {
        state_for_blocking
            .overlays
            .clear_all_steering_with_force(force, &|uploads| {
                runtime_for_blocking.upload_rank_buffers(uploads)
            })
    })
    .await
    {
        Ok(Ok(summary)) => (StatusCode::OK, Json(summary)).into_response(),
        Ok(Err(err)) => map_overlay_error(err),
        Err(err) => admin_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("dynamic steering clear task failed: {err}"),
        ),
    }
}

async fn delete_steering_profile(
    State(state): State<Arc<HttpState>>,
    AxumPath(profile): AxumPath<usize>,
    uri: axum::http::Uri,
) -> Response {
    let model_runtime = match state.overlay_runtime() {
        Ok(rt) => Arc::clone(rt),
        Err(err) => return map_overlay_error(err),
    };
    let _guard = state.overlays.mutation_lock.lock().await;
    let state_for_blocking = Arc::clone(&state);
    let runtime_for_blocking = Arc::clone(&model_runtime);
    let force = parse_force_query(&uri);
    match tokio::task::spawn_blocking(move || {
        state_for_blocking
            .overlays
            .clear_steering_profile_with_force(profile, force, &|uploads| {
                runtime_for_blocking.upload_rank_buffers(uploads)
            })
    })
    .await
    {
        Ok(Ok(summary)) => (StatusCode::OK, Json(summary)).into_response(),
        Ok(Err(err)) => map_overlay_error(err),
        Err(err) => admin_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("dynamic steering clear task failed: {err}"),
        ),
    }
}

async fn get_router_bias(State(state): State<Arc<HttpState>>) -> Response {
    Json(state.overlays.status_router_bias_json()).into_response()
}

async fn post_router_bias(
    State(state): State<Arc<HttpState>>,
    uri: axum::http::Uri,
    body: axum::body::Bytes,
) -> Response {
    post_router_bias_inner(state, None, parse_force_query(&uri), body).await
}

async fn post_router_bias_profile(
    State(state): State<Arc<HttpState>>,
    AxumPath(profile): AxumPath<usize>,
    uri: axum::http::Uri,
    body: axum::body::Bytes,
) -> Response {
    post_router_bias_inner(state, Some(profile), parse_force_query(&uri), body).await
}

async fn post_router_bias_inner(
    state: Arc<HttpState>,
    path_profile: Option<usize>,
    force: bool,
    body: axum::body::Bytes,
) -> Response {
    let model_runtime = match state.overlay_runtime() {
        Ok(rt) => Arc::clone(rt),
        Err(err) => return map_overlay_error(err),
    };
    if state.overlays.geometry.router_bias.is_none() {
        return admin_error(
            StatusCode::BAD_REQUEST,
            "hot MoE router bias buffers (obs_router_bias_*) are not exported in this model core",
        );
    }
    let mut spec: RouterBiasRequest =
        match parse_admin_json(&body, "POST /admin/router_bias JSON") {
            Ok(spec) => spec,
            Err(resp) => return resp,
        };
    if let Some(p) = path_profile {
        if let Some(body_p) = spec.profile
            && body_p != p
        {
            return admin_error(
                StatusCode::BAD_REQUEST,
                format!("router_bias profile mismatch between URL ({p}) and JSON body ({body_p})"),
            );
        }
        spec.profile = Some(p);
    }
    let _guard = state.overlays.mutation_lock.lock().await;
    let state_for_blocking = Arc::clone(&state);
    let runtime_for_blocking = Arc::clone(&model_runtime);
    match tokio::task::spawn_blocking(move || {
        state_for_blocking
            .overlays
            .apply_router_bias_spec_with_force(spec, force, &|uploads| {
                runtime_for_blocking.upload_rank_buffers(uploads)
            })
    })
    .await
    {
        Ok(Ok(summary)) => (StatusCode::OK, Json(summary)).into_response(),
        Ok(Err(err)) => map_overlay_error(err),
        Err(err) => admin_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("router bias upload task failed: {err}"),
        ),
    }
}

async fn delete_router_bias_all(
    State(state): State<Arc<HttpState>>,
    uri: axum::http::Uri,
) -> Response {
    let model_runtime = match state.overlay_runtime() {
        Ok(rt) => Arc::clone(rt),
        Err(err) => return map_overlay_error(err),
    };
    let _guard = state.overlays.mutation_lock.lock().await;
    let state_for_blocking = Arc::clone(&state);
    let runtime_for_blocking = Arc::clone(&model_runtime);
    let force = parse_force_query(&uri);
    match tokio::task::spawn_blocking(move || {
        state_for_blocking
            .overlays
            .clear_all_router_bias_with_force(force, &|uploads| {
                runtime_for_blocking.upload_rank_buffers(uploads)
            })
    })
    .await
    {
        Ok(Ok(summary)) => (StatusCode::OK, Json(summary)).into_response(),
        Ok(Err(err)) => map_overlay_error(err),
        Err(err) => admin_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("router bias clear task failed: {err}"),
        ),
    }
}

async fn delete_router_bias_profile(
    State(state): State<Arc<HttpState>>,
    AxumPath(profile): AxumPath<usize>,
    uri: axum::http::Uri,
) -> Response {
    let model_runtime = match state.overlay_runtime() {
        Ok(rt) => Arc::clone(rt),
        Err(err) => return map_overlay_error(err),
    };
    let _guard = state.overlays.mutation_lock.lock().await;
    let state_for_blocking = Arc::clone(&state);
    let runtime_for_blocking = Arc::clone(&model_runtime);
    let force = parse_force_query(&uri);
    match tokio::task::spawn_blocking(move || {
        state_for_blocking
            .overlays
            .clear_router_bias_profile_with_force(profile, force, &|uploads| {
                runtime_for_blocking.upload_rank_buffers(uploads)
            })
    })
    .await
    {
        Ok(Ok(summary)) => (StatusCode::OK, Json(summary)).into_response(),
        Ok(Err(err)) => map_overlay_error(err),
        Err(err) => admin_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("router bias clear task failed: {err}"),
        ),
    }
}

async fn get_engram_overlay(State(state): State<Arc<HttpState>>) -> Response {
    Json(state.overlays.status_engram_overlay_json()).into_response()
}

async fn post_engram_overlay(
    State(state): State<Arc<HttpState>>,
    body: axum::body::Bytes,
) -> Response {
    let model_runtime = match state.overlay_runtime() {
        Ok(rt) => Arc::clone(rt),
        Err(err) => return map_overlay_error(err),
    };
    let spec: EngramOverlayRequest =
        match parse_admin_json(&body, "POST /admin/engram_overlay JSON") {
            Ok(spec) => spec,
            Err(resp) => return resp,
        };
    let _guard = state.overlays.mutation_lock.lock().await;
    let state_for_blocking = Arc::clone(&state);
    let runtime_for_blocking = Arc::clone(&model_runtime);
    match tokio::task::spawn_blocking(move || {
        state_for_blocking
            .overlays
            .apply_engram_overlay_with_sync(spec, &|next_state| {
                runtime_for_blocking.set_engram_overlay(next_state)
            })
    })
    .await
    {
        Ok(Ok(summary)) => (StatusCode::OK, Json(summary)).into_response(),
        Ok(Err(err)) => map_overlay_error(err),
        Err(err) => admin_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("engram overlay update task failed: {err}"),
        ),
    }
}

async fn delete_engram_overlay(State(state): State<Arc<HttpState>>) -> Response {
    let model_runtime = match state.overlay_runtime() {
        Ok(rt) => Arc::clone(rt),
        Err(err) => return map_overlay_error(err),
    };
    let _guard = state.overlays.mutation_lock.lock().await;
    let state_for_blocking = Arc::clone(&state);
    let runtime_for_blocking = Arc::clone(&model_runtime);
    match tokio::task::spawn_blocking(move || {
        state_for_blocking
            .overlays
            .clear_engram_overlay_with_sync(&|next_state| {
                runtime_for_blocking.set_engram_overlay(next_state)
            })
    })
    .await
    {
        Ok(Ok(summary)) => (StatusCode::OK, Json(summary)).into_response(),
        Ok(Err(err)) => map_overlay_error(err),
        Err(err) => admin_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("engram overlay clear task failed: {err}"),
        ),
    }
}

async fn get_lexotomy(State(state): State<Arc<HttpState>>) -> Response {
    Json(state.overlays.status_lexotomy_json()).into_response()
}

async fn post_lexotomy(
    State(state): State<Arc<HttpState>>,
    body: axum::body::Bytes,
) -> Response {
    let model_runtime = match state.overlay_runtime() {
        Ok(rt) => Arc::clone(rt),
        Err(err) => return map_overlay_error(err),
    };
    let Some(geom) = state.overlays.geometry.lexotomy.clone() else {
        return admin_error(
            StatusCode::BAD_REQUEST,
            "dynamic lexotomy overlay buffers are not exported in this model core",
        );
    };
    let spec: LexotomyRequest = match parse_admin_json(&body, "POST /admin/lexotomy JSON") {
        Ok(spec) => spec,
        Err(resp) => return resp,
    };
    let (uploads, entries) =
        match pack_lexotomy_uploads(spec, &geom, state.overlays.geometry.world_size) {
            Ok(packed) => packed,
            Err(err) => return map_overlay_error(err),
        };
    let _guard = state.overlays.mutation_lock.lock().await;
    let wake_uploads = if entries.is_empty() {
        Vec::new()
    } else {
        uploads.clone()
    };
    let runtime_for_blocking = Arc::clone(&model_runtime);
    match tokio::task::spawn_blocking(move || runtime_for_blocking.upload_rank_buffers(uploads))
        .await
    {
        Ok(Ok(())) => {}
        Ok(Err(err)) => return map_overlay_error(err),
        Err(err) => {
            return admin_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("dynamic lexotomy upload task failed: {err}"),
            );
        }
    }
    {
        let mut live = state.overlays.live.write().unwrap_or_else(|e| e.into_inner());
        live.lexotomy_entries = entries;
        live.lexotomy_wake_uploads = wake_uploads;
    }
    (StatusCode::OK, Json(state.overlays.status_lexotomy_json())).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{HashMap, VecDeque};
    use std::io::{Read, Write};
    use std::net::{IpAddr, Ipv4Addr, TcpStream};
    use std::sync::Mutex;

    fn make_buffer(name: &str, dtype: Dtype, shape: Vec<usize>, address: usize) -> BufferDescriptor {
        let elems: usize = shape.iter().product();
        let mut strides = vec![1usize; shape.len()];
        for i in (0..shape.len().saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * shape[i + 1];
        }
        BufferDescriptor {
            name: name.to_owned(),
            address,
            nbytes: elems * dtype.size(),
            dtype,
            shape,
            strides,
        }
    }

    /// Build a manifest buffer set containing persistent LoRA, dynamic steering, and lexotomy buffers.
    #[allow(clippy::too_many_arguments)]
    fn build_overlay_buffers(
        slots: usize,
        layers: usize,
        max_rank: usize,
        world_size: usize,
        rsa_layers: usize,
        hidden: usize,
        q_lora: usize,
        kv_lora: usize,
        heads_dim: usize,
        o_mid: usize,
        shared_inter: usize,
    ) -> Vec<BufferDescriptor> {
        let mut addr = 0x10_0000usize;
        let mut next = |name: &str, dtype: Dtype, shape: Vec<usize>| -> BufferDescriptor {
            let buf = make_buffer(name, dtype, shape, addr);
            addr = addr.saturating_add(buf.nbytes.max(64));
            buf
        };
        let mut bufs = vec![
            next("lora_global_active", Dtype::Int32, vec![1]),
            next(
                "lora_active_mask",
                Dtype::Int32,
                vec![slots, layers, LORA_PROJECTION_COUNT],
            ),
            next(
                "lora_slot_peft_scale",
                Dtype::Float32,
                vec![slots, layers, LORA_PROJECTION_COUNT],
            ),
            next("lora_wq_a_a", Dtype::Bfloat16, vec![slots, layers, hidden, max_rank]),
            next("lora_wq_a_b", Dtype::Bfloat16, vec![slots, layers, max_rank, q_lora]),
            next("lora_wkv_a", Dtype::Bfloat16, vec![slots, layers, hidden, max_rank]),
            next("lora_wkv_b", Dtype::Bfloat16, vec![slots, layers, max_rank, kv_lora]),
            next("lora_wq_b_a", Dtype::Bfloat16, vec![slots, layers, q_lora, max_rank]),
            next(
                "lora_wq_b_b",
                Dtype::Bfloat16,
                vec![slots, layers, max_rank, heads_dim / world_size],
            ),
            next(
                "lora_wo_a_a",
                Dtype::Bfloat16,
                vec![slots, layers, heads_dim / world_size, max_rank],
            ),
            next(
                "lora_wo_a_b",
                Dtype::Bfloat16,
                vec![slots, layers, max_rank, o_mid / world_size],
            ),
            next(
                "lora_wo_b_a",
                Dtype::Bfloat16,
                vec![slots, layers, o_mid / world_size, max_rank],
            ),
            next("lora_wo_b_b", Dtype::Bfloat16, vec![slots, layers, max_rank, hidden]),
            next(
                "lora_shared_w1_a",
                Dtype::Bfloat16,
                vec![slots, layers, hidden, max_rank],
            ),
            next(
                "lora_shared_w1_b",
                Dtype::Bfloat16,
                vec![slots, layers, max_rank, shared_inter / world_size],
            ),
            next(
                "lora_shared_w3_a",
                Dtype::Bfloat16,
                vec![slots, layers, hidden, max_rank],
            ),
            next(
                "lora_shared_w3_b",
                Dtype::Bfloat16,
                vec![slots, layers, max_rank, shared_inter / world_size],
            ),
            next(
                "lora_shared_w2_a",
                Dtype::Bfloat16,
                vec![slots, layers, shared_inter / world_size, max_rank],
            ),
            next(
                "lora_shared_w2_b",
                Dtype::Bfloat16,
                vec![slots, layers, max_rank, hidden],
            ),
        ];
        if rsa_layers > 0 {
            bufs.push(next(
                "lora_wq_b_full_b",
                Dtype::Bfloat16,
                vec![slots, rsa_layers, max_rank, heads_dim],
            ));
            bufs.push(next(
                "lora_wo_a_full_a",
                Dtype::Bfloat16,
                vec![slots, rsa_layers, heads_dim, max_rank],
            ));
            bufs.push(next(
                "lora_wo_a_full_b",
                Dtype::Bfloat16,
                vec![slots, rsa_layers, max_rank, o_mid],
            ));
            bufs.push(next(
                "lora_wo_b_full_a",
                Dtype::Bfloat16,
                vec![slots, rsa_layers, o_mid, max_rank],
            ));
            bufs.push(next(
                "lora_wo_b_full_b",
                Dtype::Bfloat16,
                vec![slots, rsa_layers, max_rank, hidden],
            ));
        }
        bufs.extend([
            next("obs_steer_flags", Dtype::Int32, vec![2]),
            next("obs_steer_ablate_dirs", Dtype::Float32, vec![16, hidden]),
            next("obs_steer_ablate_meta", Dtype::Int32, vec![16, 4]),
            next("obs_steer_ablate_betas", Dtype::Float32, vec![16, 4]),
            next("obs_steer_add_mask", Dtype::Int32, vec![layers]),
            next("obs_steer_add_plain", Dtype::Float32, vec![layers, 4, hidden]),
            next("obs_steer_add_rms", Dtype::Float32, vec![layers, 4, hidden]),
            next("obs_lexotomy_count", Dtype::Int32, vec![1]),
            next("obs_lexotomy_ids", Dtype::Int32, vec![1024]),
            next("obs_lexotomy_biases", Dtype::Float32, vec![1024]),
        ]);
        bufs
    }

    fn build_safetensors_bytes(tensors: &[(&str, &str, &[usize], &[u8])]) -> Vec<u8> {
        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        for &(name, dtype, shape, data) in tensors {
            let start = payload.len();
            payload.extend_from_slice(data);
            let end = payload.len();
            header.insert(
                name.to_owned(),
                json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
        let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&payload);
        out
    }

    fn bf16_to_f32(bits: u16) -> f32 {
        f32::from_bits(u32::from(bits) << 16)
    }

    fn bf16_bytes(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|&v| f32_to_bf16_bits(v).unwrap().to_le_bytes())
            .collect()
    }

    #[test]
    fn safetensors_f16_and_f32_conversion_and_subnormals_exact() {
        // Round-to-nearest-even ties in FP32 -> BF16.
        // 1.0 + 0.5 ULP (even LSB -> stays 1.0 = 0x3F80).
        let tie_even = f32::from_bits(0x3F80_8000);
        assert_eq!(f32_to_bf16_bits(tie_even).unwrap(), 0x3F80);
        // 1.0 + 1.5 ULP (odd LSB -> rounds up to 0x3F82).
        let tie_odd = f32::from_bits(0x3F81_8000);
        assert_eq!(f32_to_bf16_bits(tie_odd).unwrap(), 0x3F82);

        // Non-finite FP32 and overflow rejected.
        assert!(f32_to_bf16_bits(f32::NAN).is_err());
        assert!(f32_to_bf16_bits(f32::INFINITY).is_err());
        assert!(f32_to_bf16_bits(f32::NEG_INFINITY).is_err());
        assert!(f32_to_bf16_bits(f32::MAX).is_err());

        // IEEE F16 normals, +/-0, and subnormals.
        assert_eq!(f16_to_f32(0x3C00).unwrap(), 1.0);
        assert_eq!(f16_to_f32(0xBC00).unwrap(), -1.0);
        assert_eq!(f16_to_f32(0x0000).unwrap().to_bits(), 0.0_f32.to_bits());
        assert_eq!(f16_to_f32(0x8000).unwrap().to_bits(), (-0.0_f32).to_bits());
        let sub_pos = f16_to_f32(0x0001).unwrap();
        assert!((sub_pos - 2.0_f32.powi(-24)).abs() < 1e-12);
        let sub_neg = f16_to_f32(0x8001).unwrap();
        assert!((sub_neg + 2.0_f32.powi(-24)).abs() < 1e-12);
        // F16 NaN / +/-Inf rejected.
        assert!(f16_to_f32(0x7C00).is_err());
        assert!(f16_to_f32(0xFC00).is_err());
        assert!(f16_to_f32(0x7E00).is_err());
    }

    #[test]
    fn safetensors_parser_fuzz_malformed_bounds_and_nonfinite_fail_closed() {
        let bufs = build_overlay_buffers(2, 4, 8, 2, 0, 16, 8, 4, 16, 8, 8);
        let geom = OverlayGeometry::discover(&bufs, 2, 1024).unwrap().lora.unwrap();

        let valid_a = bf16_bytes(&vec![0.25_f32; 4 * 16]);
        let valid_b = bf16_bytes(&vec![-0.5_f32; 8 * 4]);
        let valid_file = build_safetensors_bytes(&[
            ("base_model.model.model.layers.0.self_attn.q_a_proj.lora_A.weight", "BF16", &[4, 16], &valid_a),
            ("base_model.model.model.layers.0.self_attn.q_a_proj.lora_B.weight", "BF16", &[8, 4], &valid_b),
        ]);
        let parsed = parse_and_validate_safetensors(&valid_file, None, &geom).unwrap();
        assert_eq!(parsed.pairs.len(), 1);
        assert_eq!(parsed.pairs[0].peft_scale, 1.0);

        // 1. Short file, zero header, oversized header > 16 MiB, header > file len.
        assert!(parse_and_validate_safetensors(&[], None, &geom).is_err());
        assert!(parse_and_validate_safetensors(&[0u8; 7], None, &geom).is_err());
        assert!(parse_and_validate_safetensors(&0u64.to_le_bytes(), None, &geom).is_err());
        let huge_hdr = ((MAX_SAFETENSORS_HEADER_BYTES as u64) + 1).to_le_bytes();
        assert!(parse_and_validate_safetensors(&huge_hdr, None, &geom).is_err());
        let mut trunc = Vec::new();
        trunc.extend_from_slice(&100u64.to_le_bytes());
        trunc.extend_from_slice(b"{}");
        assert!(parse_and_validate_safetensors(&trunc, None, &geom).is_err());

        // 2. Non-UTF8 header, invalid JSON, non-object JSON.
        let mut bad_utf8 = 4u64.to_le_bytes().to_vec();
        bad_utf8.extend_from_slice(&[0xFF, 0xFE, 0xFD, 0xFC]);
        assert!(parse_and_validate_safetensors(&bad_utf8, None, &geom).is_err());
        let mut bad_json = 3u64.to_le_bytes().to_vec();
        bad_json.extend_from_slice(b"{{{");
        assert!(parse_and_validate_safetensors(&bad_json, None, &geom).is_err());
        let mut arr_json = 2u64.to_le_bytes().to_vec();
        arr_json.extend_from_slice(b"[]");
        assert!(parse_and_validate_safetensors(&arr_json, None, &geom).is_err());

        // 3. Unsupported dtype, 1D shape, out-of-bounds offset, unknown key, unpaired A.
        let bad_dtype = build_safetensors_bytes(&[
            ("layers.0.attn.linears.wq_a.lora_A.weight", "I32", &[4, 16], &vec![0u8; 4 * 16 * 4]),
            ("layers.0.attn.linears.wq_a.lora_B.weight", "I32", &[8, 4], &vec![0u8; 8 * 4 * 4]),
        ]);
        assert!(parse_and_validate_safetensors(&bad_dtype, None, &geom).is_err());

        let bad_1d = build_safetensors_bytes(&[
            ("layers.0.attn.linears.wq_a.lora_A.weight", "BF16", &[64], &valid_a),
        ]);
        assert!(parse_and_validate_safetensors(&bad_1d, None, &geom).is_err());

        let unknown_key = build_safetensors_bytes(&[
            ("layers.0.attn.unknown_proj.lora_A.weight", "BF16", &[4, 16], &valid_a),
            ("layers.0.attn.unknown_proj.lora_B.weight", "BF16", &[8, 4], &valid_b),
        ]);
        assert!(parse_and_validate_safetensors(&unknown_key, None, &geom).is_err());

        let unpaired = build_safetensors_bytes(&[
            ("layers.0.attn.linears.wq_a.lora_A.weight", "BF16", &[4, 16], &valid_a),
        ]);
        assert!(parse_and_validate_safetensors(&unpaired, None, &geom).is_err());

        // 4. Rank > max_rank, layer out of range, dim mismatch, A/B rank mismatch.
        let too_high_rank = build_safetensors_bytes(&[
            ("layers.0.attn.linears.wq_a.lora_A.weight", "BF16", &[12, 16], &vec![0u8; 12 * 16 * 2]),
            ("layers.0.attn.linears.wq_a.lora_B.weight", "BF16", &[8, 12], &vec![0u8; 8 * 12 * 2]),
        ]);
        assert!(parse_and_validate_safetensors(&too_high_rank, None, &geom).is_err());

        let oob_layer = build_safetensors_bytes(&[
            ("layers.9.attn.linears.wq_a.lora_A.weight", "BF16", &[4, 16], &valid_a),
            ("layers.9.attn.linears.wq_a.lora_B.weight", "BF16", &[8, 4], &valid_b),
        ]);
        assert!(parse_and_validate_safetensors(&oob_layer, None, &geom).is_err());

        let rank_mismatch = build_safetensors_bytes(&[
            ("layers.0.attn.linears.wq_a.lora_A.weight", "BF16", &[4, 16], &valid_a),
            ("layers.0.attn.linears.wq_a.lora_B.weight", "BF16", &[8, 2], &vec![0u8; 8 * 2 * 2]),
        ]);
        assert!(parse_and_validate_safetensors(&rank_mismatch, None, &geom).is_err());

        let bad_dim = build_safetensors_bytes(&[
            ("layers.0.attn.linears.wq_a.lora_A.weight", "BF16", &[4, 12], &vec![0u8; 4 * 12 * 2]),
            ("layers.0.attn.linears.wq_a.lora_B.weight", "BF16", &[8, 4], &valid_b),
        ]);
        assert!(parse_and_validate_safetensors(&bad_dim, None, &geom).is_err());

        // 5. Non-finite BF16, F16, and F32 payloads rejected.
        let mut nan_bf16 = valid_a.clone();
        nan_bf16[0..2].copy_from_slice(&0x7FC0u16.to_le_bytes());
        let bad_bf16 = build_safetensors_bytes(&[
            ("layers.0.attn.linears.wq_a.lora_A.weight", "BF16", &[4, 16], &nan_bf16),
            ("layers.0.attn.linears.wq_a.lora_B.weight", "BF16", &[8, 4], &valid_b),
        ]);
        assert!(parse_and_validate_safetensors(&bad_bf16, None, &geom).is_err());

        let mut inf_f16 = vec![0u8; 4 * 16 * 2];
        inf_f16[2..4].copy_from_slice(&0x7C00u16.to_le_bytes());
        let bad_f16 = build_safetensors_bytes(&[
            ("layers.0.attn.linears.wq_a.lora_A.weight", "F16", &[4, 16], &inf_f16),
            ("layers.0.attn.linears.wq_a.lora_B.weight", "BF16", &[8, 4], &valid_b),
        ]);
        assert!(parse_and_validate_safetensors(&bad_f16, None, &geom).is_err());

        let mut nan_f32: Vec<u8> = vec![0.0_f32; 4 * 16]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        nan_f32[0..4].copy_from_slice(&f32::NAN.to_le_bytes());
        let bad_f32 = build_safetensors_bytes(&[
            ("layers.0.attn.linears.wq_a.lora_A.weight", "F32", &[4, 16], &nan_f32),
            ("layers.0.attn.linears.wq_a.lora_B.weight", "BF16", &[8, 4], &valid_b),
        ]);
        assert!(parse_and_validate_safetensors(&bad_f32, None, &geom).is_err());

        // 6. Corrupted data_offsets beyond EOF.
        let bad_off_hdr = serde_json::to_vec(&json!({
            "layers.0.attn.linears.wq_a.lora_A.weight": {
                "dtype": "BF16", "shape": [4, 16], "data_offsets": [0, 99999]
            }
        }))
        .unwrap();
        let mut bad_off = (bad_off_hdr.len() as u64).to_le_bytes().to_vec();
        bad_off.extend_from_slice(&bad_off_hdr);
        bad_off.extend_from_slice(&valid_a);
        assert!(parse_and_validate_safetensors(&bad_off, None, &geom).is_err());

        // 7. Deterministic fuzz loop: mutated/truncated inputs never panic.
        let mut seed = 0x5EED_CAFE_1234_5678u64;
        let mut next_u64 = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            seed
        };
        for _ in 0..256 {
            let mut mutated = valid_file.clone();
            let mode = next_u64() % 4;
            match mode {
                0 => {
                    let cut = (next_u64() as usize) % mutated.len();
                    mutated.truncate(cut);
                }
                1 => {
                    let pos = (next_u64() as usize) % mutated.len();
                    mutated[pos] ^= ((next_u64() & 0xFF) as u8).max(1);
                }
                2 => {
                    let len = (next_u64() as usize) % 512;
                    mutated = (0..len).map(|_| (next_u64() & 0xFF) as u8).collect();
                }
                _ => {
                    let bogus = next_u64();
                    mutated[0..8].copy_from_slice(&bogus.to_le_bytes());
                }
            }
            let _ = parse_and_validate_safetensors(&mutated, None, &geom);
        }
    }

    #[test]
    fn lora_dir_allowlist_blocks_traversal_and_symlink_escapes() {
        let base = std::env::temp_dir().join(format!(
            "flare-lora-allowlist-test-{}-{}",
            std::process::id(),
            super::super::run_id()
        ));
        let allowed = base.join("allowed");
        let outside = base.join("outside");
        let valid_dir = allowed.join("adapter_ok");
        let sneak_dir = allowed.join("adapter_sneak");
        std::fs::create_dir_all(&valid_dir).unwrap();
        std::fs::create_dir_all(&sneak_dir).unwrap();
        std::fs::create_dir_all(&outside).unwrap();

        let outside_file = outside.join("secret.safetensors");
        std::fs::write(&outside_file, b"outside").unwrap();
        let ok_file = allowed.join("ok.safetensors");
        std::fs::write(&ok_file, b"inside").unwrap();
        std::fs::write(valid_dir.join("adapter_model.safetensors"), b"inside-dir").unwrap();
        std::fs::write(valid_dir.join("adapter_config.json"), b"{}").unwrap();

        // Reject .., NUL, and absolute outside path.
        assert!(resolve_adapter_path_in_allowlist(&allowed, "../outside/secret.safetensors").is_err());
        assert!(resolve_adapter_path_in_allowlist(&allowed, "sub/../../outside/secret.safetensors").is_err());
        assert!(resolve_adapter_path_in_allowlist(&allowed, "ok\0.safetensors").is_err());
        assert!(
            resolve_adapter_path_in_allowlist(&allowed, outside_file.to_str().unwrap()).is_err()
        );

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let escape_link = allowed.join("escape.safetensors");
            symlink(&outside_file, &escape_link).unwrap();
            assert!(resolve_adapter_path_in_allowlist(&allowed, "escape.safetensors").is_err());

            symlink(&outside_file, sneak_dir.join("adapter_model.safetensors")).unwrap();
            assert!(resolve_adapter_path_in_allowlist(&allowed, "adapter_sneak").is_err());
        }

        // Valid relative file and directory resolve cleanly inside allowlist.
        let (f, cfg) = resolve_adapter_path_in_allowlist(&allowed, "ok.safetensors").unwrap();
        assert_eq!(f, std::fs::canonicalize(&ok_file).unwrap());
        assert!(cfg.is_none());

        let (df, dcfg) = resolve_adapter_path_in_allowlist(&allowed, "adapter_ok").unwrap();
        assert_eq!(
            df,
            std::fs::canonicalize(valid_dir.join("adapter_model.safetensors")).unwrap()
        );
        assert_eq!(
            dcfg.unwrap(),
            std::fs::canonicalize(valid_dir.join("adapter_config.json")).unwrap()
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn tp4_and_tp8_sharding_all_8_projections_and_row_shard_attention_exact() {
        for world_size in [4usize, 8usize] {
            let slots = 2usize;
            let layers = 4usize;
            let rsa_layers = 2usize;
            let max_rank = 8usize;
            let r = 4usize;
            let hidden = 32usize;
            let q_lora = 16usize;
            let kv_lora = 8usize;
            let heads_dim = 64usize;
            let o_mid = 32usize;
            let shared_inter = 32usize;

            let bufs = build_overlay_buffers(
                slots,
                layers,
                max_rank,
                world_size,
                rsa_layers,
                hidden,
                q_lora,
                kv_lora,
                heads_dim,
                o_mid,
                shared_inter,
            );
            let geom = OverlayGeometry::discover(&bufs, world_size, 1024)
                .unwrap()
                .lora
                .unwrap();
            assert_eq!(geom.world_size, world_size);
            assert_eq!(geom.max_rank, max_rank);

            let proj_specs: [(LoraProjection, &str, usize, usize); 8] = [
                (LoraProjection::WqA, "attn.linears.wq_a", hidden, q_lora),
                (LoraProjection::Wkv, "self_attn.kv_a_proj_with_mqa", hidden, kv_lora),
                (LoraProjection::WqB, "self_attn.q_b_proj", q_lora, heads_dim),
                (LoraProjection::WoA, "attn.linears.wo_a", heads_dim, o_mid),
                (LoraProjection::WoB, "self_attn.o_proj", o_mid, hidden),
                (LoraProjection::SharedW1, "mlp.shared_experts.gate_proj", hidden, shared_inter),
                (LoraProjection::SharedW3, "ffn.shared_experts.up_proj", hidden, shared_inter),
                (LoraProjection::SharedW2, "mlp.shared_experts.down_proj", shared_inter, hidden),
            ];

            // Create weights on layer 0 (row_shard_attention active) and layer 3 (decode-only).
            let mut raw_entries: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
            let mut ref_mats: HashMap<(usize, LoraProjection), (Vec<f32>, Vec<f32>)> =
                HashMap::new();
            for layer in [0usize, 3usize] {
                for &(proj, suffix, in_d, out_d) in &proj_specs {
                    let a_vals: Vec<f32> = (0..r * in_d)
                        .map(|idx| (((idx + layer * 7 + proj.id() * 3) % 13) as f32 - 6.0) * 0.125)
                        .collect();
                    let b_vals: Vec<f32> = (0..out_d * r)
                        .map(|idx| (((idx + layer * 5 + proj.id() * 11) % 11) as f32 - 5.0) * 0.125)
                        .collect();
                    // Quantize to BF16 first so reference math matches exact BF16 values.
                    let a_q: Vec<f32> = a_vals
                        .iter()
                        .map(|&v| bf16_to_f32(f32_to_bf16_bits(v).unwrap()))
                        .collect();
                    let b_q: Vec<f32> = b_vals
                        .iter()
                        .map(|&v| bf16_to_f32(f32_to_bf16_bits(v).unwrap()))
                        .collect();
                    ref_mats.insert((layer, proj), (a_q, b_q));
                    raw_entries.push((
                        format!("base_model.model.layers.{layer}.{suffix}.lora_A.weight"),
                        vec![r, in_d],
                        bf16_bytes(&a_vals),
                    ));
                    raw_entries.push((
                        format!("base_model.model.layers.{layer}.{suffix}.lora_B.weight"),
                        vec![out_d, r],
                        bf16_bytes(&b_vals),
                    ));
                }
            }
            let refs: Vec<(&str, &str, &[usize], &[u8])> = raw_entries
                .iter()
                .map(|(k, s, b)| (k.as_str(), "BF16", s.as_slice(), b.as_slice()))
                .collect();
            let st_bytes = build_safetensors_bytes(&refs);
            let cfg = AdapterConfig {
                r: Some(r),
                lora_alpha: Some(8.0),
                use_rslora: Some(false),
                ..Default::default()
            };
            let parsed = parse_and_validate_safetensors(&st_bytes, Some(&cfg), &geom).unwrap();
            let slot = 1usize;
            let per_rank = shard_adapter_for_ranks(&parsed, &geom, slot).unwrap();
            assert_eq!(per_rank.len(), world_size);

            // Helper to look up uploaded BF16 buffer slice for a given (rank, buf_name, offset).
            let find_upload = |rank: usize, name: &str, offset: usize| -> Option<&[u8]> {
                per_rank[rank]
                    .iter()
                    .find(|u| u.buffer == name && u.offset == offset)
                    .map(|u| u.bytes.as_slice())
            };

            // Verify algebraic equivalence (x @ A^T) @ B^T on all 8 projections and zero-padding in r..R!
            for layer in [0usize, 3usize] {
                for &(proj, _, in_d, out_d) in &proj_specs {
                    let pg = geom.projections[proj.id()].as_ref().unwrap();
                    let (a_buf, b_buf) = proj.buffer_names();
                    let a_off = (slot * layers + layer) * pg.in_local * max_rank * 2;
                    let b_off = (slot * layers + layer) * max_rank * pg.out_local * 2;
                    let (a_ref, b_ref) = &ref_mats[&(layer, proj)];
                    let x: Vec<f32> = (0..in_d).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();

                    // Compute exact reference y = (x @ A_ref^T) @ B_ref^T (for wo_a head-group local,
                    // compare per-rank shard against the rank's own local input/output slice).
                    let mut ref_y = vec![0.0_f32; out_d];
                    let mut mid_ref = vec![0.0_f32; r];
                    for k in 0..r {
                        for i in 0..in_d {
                            mid_ref[k] += x[i] * a_ref[k * in_d + i];
                        }
                    }
                    for o in 0..out_d {
                        for k in 0..r {
                            ref_y[o] += mid_ref[k] * b_ref[o * r + k];
                        }
                    }

                    let mut reconstructed = vec![0.0_f32; out_d];
                    for rank in 0..world_size {
                        let a_bytes = find_upload(rank, a_buf, a_off).unwrap();
                        let b_bytes = find_upload(rank, b_buf, b_off).unwrap();
                        let a_u16: Vec<u16> = a_bytes
                            .chunks_exact(2)
                            .map(|c| u16::from_le_bytes([c[0], c[1]]))
                            .collect();
                        let b_u16: Vec<u16> = b_bytes
                            .chunks_exact(2)
                            .map(|c| u16::from_le_bytes([c[0], c[1]]))
                            .collect();
                        // Verify padding columns/rows k in r..max_rank are strictly zero.
                        for i in 0..pg.in_local {
                            for k in r..max_rank {
                                assert_eq!(a_u16[i * max_rank + k], 0);
                            }
                        }
                        for k in r..max_rank {
                            for o in 0..pg.out_local {
                                assert_eq!(b_u16[k * pg.out_local + o], 0);
                            }
                        }

                        // Local rank matmul.
                        let x_local: &[f32] = match proj.sharding() {
                            ShardingKind::Replicated | ShardingKind::ColumnSharded => &x,
                            ShardingKind::RowSharded | ShardingKind::HeadGroupLocal => {
                                &x[rank * pg.in_local..(rank + 1) * pg.in_local]
                            }
                        };
                        let mut h_local = vec![0.0_f32; max_rank];
                        for i in 0..pg.in_local {
                            for k in 0..max_rank {
                                h_local[k] += x_local[i] * bf16_to_f32(a_u16[i * max_rank + k]);
                            }
                        }
                        let mut y_local = vec![0.0_f32; pg.out_local];
                        for k in 0..max_rank {
                            for o in 0..pg.out_local {
                                y_local[o] += h_local[k] * bf16_to_f32(b_u16[k * pg.out_local + o]);
                            }
                        }

                        match proj.sharding() {
                            ShardingKind::Replicated => {
                                for o in 0..out_d {
                                    assert!((y_local[o] - ref_y[o]).abs() < 1e-4);
                                }
                            }
                            ShardingKind::ColumnSharded => {
                                reconstructed[rank * pg.out_local..(rank + 1) * pg.out_local]
                                    .copy_from_slice(&y_local);
                            }
                            ShardingKind::RowSharded => {
                                for o in 0..out_d {
                                    reconstructed[o] += y_local[o];
                                }
                            }
                            ShardingKind::HeadGroupLocal => {
                                // Compare rank's local slice against exact local slice of A_ref/B_ref.
                                let mut local_ref_mid = vec![0.0_f32; r];
                                for k in 0..r {
                                    for i in 0..pg.in_local {
                                        local_ref_mid[k] +=
                                            x_local[i] * a_ref[k * in_d + rank * pg.in_local + i];
                                    }
                                }
                                for o in 0..pg.out_local {
                                    let mut expected = 0.0_f32;
                                    for k in 0..r {
                                        expected += local_ref_mid[k]
                                            * b_ref[(rank * pg.out_local + o) * r + k];
                                    }
                                    assert!((y_local[o] - expected).abs() < 1e-4);
                                }
                            }
                        }
                    }
                    if matches!(
                        proj.sharding(),
                        ShardingKind::ColumnSharded | ShardingKind::RowSharded
                    ) {
                        for o in 0..out_d {
                            assert!(
                                (reconstructed[o] - ref_y[o]).abs() < 1e-4,
                                "TP{world_size} {} layer {layer} elem {o}: got {} expected {}",
                                proj.name(),
                                reconstructed[o],
                                ref_y[o]
                            );
                        }
                    }

                    // Verify row_shard_attention full buffers exist ONLY for layer < rsa_layers.
                    let (full_a, full_b) = proj.full_buffer_names();
                    if let Some(name) = full_a {
                        let off = (slot * rsa_layers + layer) * pg.in_global * max_rank * 2;
                        let present = find_upload(0, name, off).is_some();
                        assert_eq!(present, layer < rsa_layers);
                    }
                    if let Some(name) = full_b {
                        let off = (slot * rsa_layers + layer) * max_rank * pg.out_global * 2;
                        let present = find_upload(0, name, off).is_some();
                        assert_eq!(present, layer < rsa_layers);
                    }
                }
            }
        }
    }

    #[test]
    fn eight_layer_five_projection_r32_tp4_sharding_and_peft_scale() {
        // Full 40-layer TP4 geometry: K=4 slots, L=40 layers, R=64 max_rank.
        let bufs = build_overlay_buffers(4, 40, 64, 4, 12, 5120, 1280, 512, 32768, 8192, 2304);
        let geom = OverlayGeometry::discover(&bufs, 4, 129_280)
            .unwrap()
            .lora
            .unwrap();
        assert_eq!(geom.num_slots, 4);
        assert_eq!(geom.num_layers, 40);
        assert_eq!(geom.max_rank, 64);

        // Sparse upper-layer adapter: L30..=37 (8 layers), 5 attention projections, r=32, alpha=64.
        let r = 32usize;
        let five_projs: [(LoraProjection, &str, usize, usize); 5] = [
            (LoraProjection::WqA, "self_attn.q_a_proj", 5120, 1280),
            (LoraProjection::Wkv, "self_attn.kv_a_proj_with_mqa", 5120, 512),
            (LoraProjection::WqB, "self_attn.q_b_proj", 1280, 32768),
            (LoraProjection::WoA, "self_attn.o_a_proj", 32768, 8192),
            (LoraProjection::WoB, "self_attn.o_b_proj", 8192, 5120),
        ];
        let mut raw_entries: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        for layer in 30..=37 {
            for &(proj, suffix, in_d, out_d) in &five_projs {
                let tag = f32_to_bf16_bits(((layer - 29) as f32) * 0.125 + (proj.id() as f32) * 0.015625)
                    .unwrap()
                    .to_le_bytes();
                let mut a_bytes = vec![0u8; r * in_d * 2];
                let mut b_bytes = vec![0u8; out_d * r * 2];
                // Stamp first and last elements of every rank slice.
                for chunk in a_bytes.chunks_exact_mut(2) {
                    chunk.copy_from_slice(&tag);
                }
                for chunk in b_bytes.chunks_exact_mut(2) {
                    chunk.copy_from_slice(&tag);
                }
                raw_entries.push((
                    format!("base_model.model.model.layers.{layer}.{suffix}.lora_A.weight"),
                    vec![r, in_d],
                    a_bytes,
                ));
                raw_entries.push((
                    format!("base_model.model.model.layers.{layer}.{suffix}.lora_B.weight"),
                    vec![out_d, r],
                    b_bytes,
                ));
            }
        }
        let refs: Vec<(&str, &str, &[usize], &[u8])> = raw_entries
            .iter()
            .map(|(k, s, b)| (k.as_str(), "BF16", s.as_slice(), b.as_slice()))
            .collect();
        let st_bytes = build_safetensors_bytes(&refs);
        let cfg = AdapterConfig {
            r: Some(32),
            lora_alpha: Some(64.0),
            use_rslora: Some(false),
            ..Default::default()
        };
        let parsed = parse_and_validate_safetensors(&st_bytes, Some(&cfg), &geom).unwrap();
        assert_eq!(parsed.pairs.len(), 8 * 5);
        assert_eq!(parsed.max_adapter_rank, 32);

        let per_rank = shard_adapter_for_ranks(&parsed, &geom, 1).unwrap();
        assert_eq!(per_rank.len(), 4);

        // Check lora_active_mask & lora_slot_peft_scale for slot 1 across all 40 layers x 8 projs.
        let mask_upload = per_rank[0]
            .iter()
            .find(|u| u.buffer == "lora_active_mask")
            .unwrap();
        assert_eq!(mask_upload.offset, 40 * 8 * 4);
        let mask_vals: Vec<i32> = mask_upload
            .bytes
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let scale_upload = per_rank[0]
            .iter()
            .find(|u| u.buffer == "lora_slot_peft_scale")
            .unwrap();
        let scale_vals: Vec<f32> = scale_upload
            .bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        for layer in 0..40 {
            for proj in 0..8 {
                let idx = layer * 8 + proj;
                let expected_active = (30..=37).contains(&layer) && proj < 5;
                assert_eq!(mask_vals[idx], if expected_active { 32 } else { 0 });
                assert_eq!(scale_vals[idx], if expected_active { 2.0 } else { 0.0 });
            }
        }
        // None of L30..=37 should emit row_shard_attention full buffers (L_rsa = 12).
        assert!(!per_rank[0].iter().any(|u| u.buffer.contains("_full_")));

        // Verify rsLoRA scaling computes alpha / sqrt(r) cleanly.
        let rslora_cfg = AdapterConfig {
            r: Some(32),
            lora_alpha: Some(64.0),
            use_rslora: Some(true),
            ..Default::default()
        };
        let parsed_rs =
            parse_and_validate_safetensors(&st_bytes, Some(&rslora_cfg), &geom).unwrap();
        let expected_rs = 64.0_f32 / (32.0_f32).sqrt();
        assert!((parsed_rs.pairs[0].peft_scale - expected_rs).abs() < 1e-5);
        assert_ne!(parsed.effective_digest, parsed_rs.effective_digest);
    }

    // -----------------------------------------------------------------------
    // HTTP admin integration tests with mock RuntimeExecutor + real loopback TCP
    // -----------------------------------------------------------------------

    struct MockOverlayExecutor {
        manifest: crate::execution::ExecutionManifest,
        world_size: usize,
        next_fence: u64,
        outstanding: VecDeque<(
            crate::cache::Fence,
            usize,
            Vec<crate::execution::CompletionRecord>,
        )>,
        slot_consumed: Vec<i64>,
        slot_generated: Vec<i64>,
        submitted_frames: Arc<std::sync::atomic::AtomicUsize>,
        hold_frame: Arc<std::sync::atomic::AtomicBool>,
        upload_log: Arc<Mutex<Vec<(usize, Vec<Vec<OwnedUpload>>)>>>,
        rank0_store: Arc<Mutex<HashMap<String, Vec<u8>>>>,
    }

    impl super::super::runtime::RuntimeExecutor for MockOverlayExecutor {
        fn manifest(&self) -> &crate::execution::ExecutionManifest {
            &self.manifest
        }
        fn can_submit_step(
            &self,
            _graph: usize,
            requires_empty_queue: bool,
            _blocks_following: bool,
        ) -> bool {
            self.outstanding.len() < 4 && (!requires_empty_queue || self.outstanding.is_empty())
        }
        fn next_fence(&self) -> Result<crate::cache::Fence> {
            Ok(crate::cache::Fence(self.next_fence))
        }
        fn submit_step(
            &mut self,
            graph: usize,
            uploads: &[crate::execution::Upload<'_>],
            requires_empty_queue: bool,
            _blocks_following: bool,
        ) -> Result<Option<crate::cache::Fence>> {
            if !self.can_submit_step(graph, requires_empty_queue, false) {
                return Ok(None);
            }
            let fence = crate::cache::Fence(self.next_fence);
            self.next_fence += 1;

            let find_i32s = |name: &str| -> Vec<i32> {
                uploads
                    .iter()
                    .find(|u| u.buffer == name)
                    .map(|u| {
                        u.bytes
                            .chunks_exact(4)
                            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                            .collect()
                    })
                    .unwrap_or_default()
            };
            let find_i64s = |name: &str| -> Vec<i64> {
                uploads
                    .iter()
                    .find(|u| u.buffer == name)
                    .map(|u| {
                        u.bytes
                            .chunks_exact(8)
                            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                            .collect()
                    })
                    .unwrap_or_default()
            };

            let seq = find_i64s("submission_sequence")
                .first()
                .copied()
                .unwrap_or(fence.0 as i64);
            let kind = self.manifest.graphs[graph].kind;
            let (row_slots, row_gens) = if matches!(
                kind,
                crate::execution::GraphKind::Init | crate::execution::GraphKind::Restore
            ) {
                (find_i32s("admission_slots"), find_i64s("admission_generations"))
            } else {
                (find_i32s("row_slot_ids"), find_i64s("row_generations"))
            };
            let query_lengths = find_i32s("query_lengths");
            let sample_enabled = find_i32s("sample_enabled");
            let expected_consumed = find_i64s("state_expected_consumed");
            let slots = self.manifest.request_capacity();
            let mut records = vec![crate::execution::CompletionRecord::default(); slots];

            for (row_idx, &slot_i32) in row_slots.iter().enumerate() {
                if slot_i32 < 0 || (slot_i32 as usize) >= slots {
                    continue;
                }
                let s = slot_i32 as usize;
                let generation = row_gens.get(row_idx).copied().unwrap_or(0);
                let mut token_id = -1_i64;
                match kind {
                    crate::execution::GraphKind::Init => {
                        self.slot_consumed[s] = 0;
                        self.slot_generated[s] = 0;
                    }
                    crate::execution::GraphKind::Restore => {
                        self.slot_consumed[s] = expected_consumed.get(row_idx).copied().unwrap_or(0);
                        self.slot_generated[s] = 0;
                    }
                    crate::execution::GraphKind::Snapshot => {}
                    crate::execution::GraphKind::Prefill
                    | crate::execution::GraphKind::TerminalPrefill
                    | crate::execution::GraphKind::ScoredPrefill => {
                        let q = query_lengths.get(row_idx).copied().unwrap_or(0) as i64;
                        self.slot_consumed[s] += q;
                        if sample_enabled.get(row_idx).copied().unwrap_or(0) != 0 {
                            self.slot_generated[s] += 1;
                            token_id = 2; // EOS token
                        }
                    }
                    crate::execution::GraphKind::Decode => {
                        self.slot_consumed[s] += 1;
                        if sample_enabled.get(row_idx).copied().unwrap_or(0) != 0 {
                            self.slot_generated[s] += 1;
                            token_id = 2; // EOS token
                        }
                    }
                    crate::execution::GraphKind::Resume => {
                        self.slot_generated[s] += 1;
                        token_id = 2; // EOS token
                    }
                    _ => {}
                }
                records[s] = crate::execution::CompletionRecord {
                    generation,
                    submission_sequence: seq,
                    consumed_tokens: self.slot_consumed[s],
                    generated_tokens: self.slot_generated[s],
                    token_id,
                    status: 1,
                    error_code: 0,
                    reserved: 0,
                    vector: None,
                };
            }

            self.submitted_frames.fetch_add(1, Ordering::AcqRel);
            self.outstanding.push_back((fence, graph, records));
            Ok(Some(fence))
        }
        fn poll(&mut self) -> Result<Option<crate::execution::FrameCompletion>> {
            if self.hold_frame.load(Ordering::Acquire) {
                return Ok(None);
            }
            let Some((fence, graph_index, records)) = self.outstanding.pop_front() else {
                return Ok(None);
            };
            let mut timing = crate::execution::ExecutionTiming::default();
            timing.gpu_ns[0] = Some(10_000);
            timing.wall_ns = 10_000;
            Ok(Some(crate::execution::FrameCompletion {
                fence,
                graph_index,
                timing,
                records: records.into(),
                logprobs: None,
                prompt_logprobs: None,
                proposal_confidence: None,
                speculative_survival: None,
                outputs: Vec::new(),
                video_outputs: Vec::new(),
            }))
        }
        fn park(&self) -> bool {
            std::thread::sleep(Duration::from_millis(1));
            true
        }
        fn outstanding(&self) -> usize {
            self.outstanding.len()
        }
        fn has_copy_gate(&self) -> bool {
            false
        }
        fn set_offload_background_urgent(&self, _urgent: bool) {}
        fn world_size(&self) -> usize {
            self.world_size
        }
        fn submit_step_with_sideband(
            &mut self,
            graph: usize,
            uploads: &[crate::execution::Upload<'_>],
            requires_empty_queue: bool,
            blocks_following: bool,
            sideband: crate::execution::StepSideband,
        ) -> Result<Option<crate::cache::Fence>> {
            let outstanding_before = self.outstanding.len();
            if !sideband.persistent_uploads.is_empty() {
                {
                    let mut store = self.rank0_store.lock().unwrap();
                    for upload in &sideband.persistent_uploads {
                        let desc = self.manifest.buffer(&upload.buffer)?;
                        let buf = store
                            .entry(upload.buffer.clone())
                            .or_insert_with(|| vec![0u8; desc.nbytes]);
                        buf[upload.offset..upload.offset + upload.bytes.len()]
                            .copy_from_slice(&upload.bytes);
                    }
                }
                let per_rank = (0..self.world_size)
                    .map(|_| sideband.persistent_uploads.clone())
                    .collect();
                self.upload_log
                    .lock()
                    .unwrap()
                    .push((outstanding_before, per_rank));
            }
            self.submit_step(graph, uploads, requires_empty_queue, blocks_following)
        }
        fn upload_rank_buffers(&mut self, per_rank: Vec<Vec<OwnedUpload>>) -> Result<()> {
            assert_eq!(
                self.outstanding.len(),
                0,
                "upload_rank_buffers must run only after in-flight frames drain"
            );
            assert_eq!(per_rank.len(), self.world_size);
            {
                let mut store = self.rank0_store.lock().unwrap();
                for upload in &per_rank[0] {
                    let desc = self.manifest.buffer(&upload.buffer)?;
                    let buf = store
                        .entry(upload.buffer.clone())
                        .or_insert_with(|| vec![0u8; desc.nbytes]);
                    buf[upload.offset..upload.offset + upload.bytes.len()]
                        .copy_from_slice(&upload.bytes);
                }
            }
            self.upload_log
                .lock()
                .unwrap()
                .push((self.outstanding.len(), per_rank));
            Ok(())
        }
        fn read_rank0_buffer(
            &mut self,
            buffer: &str,
            offset: usize,
            nbytes: usize,
        ) -> Result<Vec<u8>> {
            let desc = self.manifest.buffer(buffer)?;
            let store = self.rank0_store.lock().unwrap();
            Ok(store
                .get(buffer)
                .map(|b| b[offset..offset + nbytes].to_vec())
                .unwrap_or_else(|| vec![0u8; desc.nbytes.min(nbytes)]))
        }
        fn close(&mut self) -> crate::Shutdown {
            crate::Shutdown {
                drained: true,
                error: None,
            }
        }
    }

    fn test_overlay_model_and_manifest(
        world_size: usize,
    ) -> (ModelConfig, crate::execution::ExecutionManifest, Arc<crate::frontend::Frontend>) {
        use crate::frontend::{
            Asset, Frontend, FrontendAssets, FrontendSettings, PromptEncoder, TemplateEncoding,
            TokenizerSettings,
        };
        use crate::model::contract::{CoreParameter, CoreParameterRange};
        use crate::model::SamplingParameters;
        use crate::scheduler::SchedulerLimits;
        let mut config = ModelConfig {
            completion_token_capacity: 16,
            max_top_logprobs: 0,
            logprob_token_id_capacity: 0,
            prepared_sequence_tokens: 4096,
            contract: crate::model::PreparedContract {
                vocabulary: 128,
                input_vocabulary: 128,
                ..crate::model::testing::metadata()
            },
            identity: [0; 32],
            model_id: "test-ds41-base".into(),
            limits: SchedulerLimits {
                request_slots: 4,
                max_active: 3,
                max_sequence_tokens: 4096,
                prefill_chunk_size: 64,
                pages: 32,
                snapshots: 8,
            },
            eos_token_ids: vec![2],
            sampling_ranges: Default::default(),
            sampling_defaults: SamplingParameters::default(),
            max_new_tokens: 256,
            speculative_widths: vec![],
            speculative_fixed_width: None,
            speculative_token_capacity: 256,
            decode_weight_bytes: 0,
            device_pages: None,
        };
        config.contract.core_parameters = vec![
            CoreParameter {
                name: "steering_scale".into(),
                default_value: 0.0,
                range: Some(CoreParameterRange { min: 0.0, max: 2.0 }),
            },
            CoreParameter {
                name: "lora_slot".into(),
                default_value: -1.0,
                range: Some(CoreParameterRange { min: -1.0, max: 3.0 }),
            },
            CoreParameter {
                name: "lora_scale".into(),
                default_value: 0.0,
                range: Some(CoreParameterRange { min: -4.0, max: 4.0 }),
            },
        ];
        config
            .contract
            .graphs
            .retain(|g| g.kind != crate::model::contract::GraphOperation::Speculative);
        for graph in &mut config.contract.graphs {
            if matches!(
                graph.kind,
                crate::model::contract::GraphOperation::Prefill
                    | crate::model::contract::GraphOperation::TerminalPrefill
                    | crate::model::contract::GraphOperation::ScoredPrefill
                    | crate::model::contract::GraphOperation::Resume
                    | crate::model::contract::GraphOperation::Decode
                    | crate::model::contract::GraphOperation::Speculative
                    | crate::model::contract::GraphOperation::Mixed
            ) {
                for (buf, param) in [
                    ("request_steering_scale", "steering_scale"),
                    ("request_lora_slot", "lora_slot"),
                    ("request_lora_scale", "lora_scale"),
                ] {
                    let mut binding = crate::model::testing::binding(
                        buf,
                        crate::model::contract::ValueSource::CoreParameter,
                        crate::model::contract::InputIndexing::RequestRow,
                        0,
                        0,
                    );
                    binding.parameter = param.into();
                    graph.inputs.push(binding);
                }
            }
        }
        let mut manifest = crate::model::testing::manifest(&config);
        for (i, graph) in manifest.graphs.iter_mut().enumerate() {
            graph.handle = i + 1;
            graph.estimated_duration_ns = match graph.kind {
                crate::execution::GraphKind::Snapshot | crate::execution::GraphKind::Restore => 10,
                _ => 10_000,
            };
        }
        let mut next_addr = manifest
            .buffers
            .iter()
            .map(|b| b.address + b.nbytes)
            .max()
            .unwrap_or(0x10000)
            .next_multiple_of(4096);
        let mut overlay_bufs = build_overlay_buffers(
            4,
            4,
            16,
            world_size,
            0,
            16,
            8,
            4,
            16,
            8,
            8,
        );
        for buf in &mut overlay_bufs {
            buf.address = next_addr;
            next_addr = (next_addr + buf.nbytes).next_multiple_of(4096);
        }
        manifest.buffers.extend(overlay_bufs);
        static TEST_TOK_SERIAL: AtomicUsize = AtomicUsize::new(0);
        let tok_dir = std::env::temp_dir().join(format!(
            "flare-overlay-test-tok-{}-{}",
            std::process::id(),
            TEST_TOK_SERIAL.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&tok_dir).unwrap();
        let tok_path = tok_dir.join("tokenizer.json");
        let vocab: serde_json::Map<String, Value> = (0u32..128)
            .map(|i| (char::from(i as u8).to_string(), Value::from(i)))
            .collect();
        let tok_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {
                "type": "Split",
                "pattern": { "Regex": "." },
                "behavior": "Isolated",
                "invert": false
            },
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": vocab,
                "unk_token": "?"
            }
        });
        let raw = serde_json::to_vec(&tok_json).unwrap();
        let digest = format!("{:x}", Sha256::digest(&raw));
        std::fs::write(&tok_path, &raw).unwrap();
        let settings = FrontendSettings {
            prompt_encoder: PromptEncoder::RawText,
            image_placeholder_token_id: None,
            tokenizer: TokenizerSettings::default(),
            eos_token_ids: Vec::new(),
            template_encoding: TemplateEncoding::default(),
            image: None,
            video: None,
        };
        let frontend = Arc::new(
            Frontend::load_with_settings(
                FrontendAssets {
                    tokenizer: Asset {
                        path: tok_path,
                        sha256: digest,
                        range: None,
                    },
                    tokens: TokenizerSettings::default(),
                    chat_template: None,
                },
                serde_json::Map::new(),
                &settings,
            )
            .unwrap(),
        );
        let _ = std::fs::remove_dir_all(&tok_dir);
        (config, manifest, frontend)
    }

    const TEST_ADMIN_KEY: &str = "test-admin-secret-key";

    fn http_request_raw_with_auth(
        addr: std::net::SocketAddr,
        method: &str,
        path: &str,
        content_type: Option<&str>,
        auth_header: Option<&str>,
        body: &[u8],
    ) -> (u16, Value) {
        let mut sock = TcpStream::connect(addr).unwrap();
        sock.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let mut req = format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n");
        if let Some(auth) = auth_header {
            req.push_str(&format!("Authorization: {auth}\r\n"));
        }
        if let Some(ct) = content_type {
            req.push_str(&format!("Content-Type: {ct}\r\n"));
        }
        req.push_str(&format!("Content-Length: {}\r\n\r\n", body.len()));
        sock.write_all(req.as_bytes()).unwrap();
        sock.write_all(body).unwrap();
        let mut resp = Vec::new();
        sock.read_to_end(&mut resp).unwrap();
        let text = String::from_utf8(resp).unwrap();
        let (head, rest) = text.split_once("\r\n\r\n").unwrap();
        let status: u16 = head
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        let json: Value = serde_json::from_str(rest).unwrap_or_else(|_| json!({ "raw": rest }));
        (status, json)
    }

    fn http_request_raw(
        addr: std::net::SocketAddr,
        method: &str,
        path: &str,
        content_type: Option<&str>,
        body: &[u8],
    ) -> (u16, Value) {
        let auth = format!("Bearer {TEST_ADMIN_KEY}");
        http_request_raw_with_auth(addr, method, path, content_type, Some(&auth), body)
    }

    #[tokio::test]
    async fn http_admin_lora_lifecycle_refcount_drain_dynamic_models_steering_and_lexotomy() {
        let world_size = 4usize;
        let (config, manifest, frontend) = test_overlay_model_and_manifest(world_size);
        let capabilities = Arc::new(
            crate::model::CoreCapabilities::from_contract(&config.contract, &manifest).unwrap(),
        );
        let upload_log = Arc::new(Mutex::new(Vec::new()));
        let rank0_store = Arc::new(Mutex::new(HashMap::new()));
        let hold_frame = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let submitted_frames = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let log_clone = upload_log.clone();
        let store_clone = rank0_store.clone();
        let hold_clone = hold_frame.clone();
        let submitted_clone = submitted_frames.clone();
        let runtime = Arc::new(
            super::super::ModelRuntime::start_with_executor(
                manifest.clone(),
                config.clone(),
                8,
                64,
                frontend.clone(),
                crate::scheduler::PolicyConfig::default(),
                crate::scheduler::DiffusionPolicyConfig::default(),
                move |m| {
                    let cap = m.request_capacity();
                    Ok(MockOverlayExecutor {
                        manifest: m,
                        world_size,
                        next_fence: 1,
                        outstanding: VecDeque::new(),
                        slot_consumed: vec![0; cap],
                        slot_generated: vec![0; cap],
                        submitted_frames: submitted_clone,
                        hold_frame: hold_clone,
                        upload_log: log_clone,
                        rank0_store: store_clone,
                    })
                },
            )
            .unwrap(),
        );

        // Prepare temp --lora-dir with a real safetensors adapter + adapter_config.json.
        let lora_dir = std::env::temp_dir().join(format!(
            "flare-overlay-http-test-{}-{}",
            std::process::id(),
            super::super::run_id()
        ));
        let adapter_a_dir = lora_dir.join("adapter_a");
        std::fs::create_dir_all(&adapter_a_dir).unwrap();
        let st_a = build_safetensors_bytes(&[
            (
                "layers.0.attn.linears.wq_a.lora_A.weight",
                "BF16",
                &[4, 16],
                &bf16_bytes(&vec![0.25; 4 * 16]),
            ),
            (
                "layers.0.attn.linears.wq_a.lora_B.weight",
                "BF16",
                &[8, 4],
                &bf16_bytes(&vec![0.5; 8 * 4]),
            ),
            (
                "layers.0.attn.linears.wq_b.lora_A.weight",
                "BF16",
                &[4, 8],
                &bf16_bytes(&vec![0.125; 4 * 8]),
            ),
            (
                "layers.0.attn.linears.wq_b.lora_B.weight",
                "BF16",
                &[16, 4],
                &bf16_bytes(&vec![0.25; 16 * 4]),
            ),
        ]);
        std::fs::write(adapter_a_dir.join("adapter_model.safetensors"), &st_a).unwrap();
        std::fs::write(
            adapter_a_dir.join("adapter_config.json"),
            br#"{"r": 4, "lora_alpha": 8.0}"#,
        )
        .unwrap();

        let geometry = OverlayGeometry::discover(
            runtime.manifest_buffers(),
            runtime.world_size(),
            runtime.config().contract.vocabulary,
        )
        .unwrap();
        let overlays = Arc::new(
            OverlayManager::new(geometry, Some(lora_dir.clone()), || Ok(None)).unwrap(),
        );
        let aliases = Arc::new(RwLock::new(models::ModelAliases::new(
            config.clone(),
            capabilities.clone(),
            Vec::new(),
            Vec::new(),
            None,
        )));
        let state = Arc::new(HttpState {
            first_response: Arc::new(super::super::latency::FirstResponseSamples::default()),
            log_to_stderr: false,
            runtime: super::super::ServingRuntime::Text {
                model: runtime.clone(),
                grammar: None,
            },
            capabilities,
            frontend,
            images: None,
            frontend_slots: Arc::new(tokio::sync::Semaphore::new(2)),
            ingress_slots: Arc::new(tokio::sync::Semaphore::new(8)),
            control_slots: Arc::new(tokio::sync::Semaphore::new(16)),
            telemetry_slots: Arc::new(tokio::sync::Semaphore::new(16)),
            websockets: Arc::default(),
            max_body_bytes: 1024 * 1024,
            frontend_capacity: 2,
            ingress_capacity: 8,
            run: super::super::run_id(),
            ids: Default::default(),
            api_key: None,
            allowed_origins: Vec::new(),
            admin_api_key: Some(TEST_ADMIN_KEY.to_owned()),
            allow_unauthenticated_admin: false,
            owner_header: None,
            enable_grpc_continuations: false,
            videos: None,
            voice_store: None,
            responses: Arc::new(super::super::responses::ResponseStore::default()),
            continuations: Arc::new(super::super::continuations::ContinuationStore::default()),
            served_names: Vec::new(),
            thinking_token_budget: None,
            thinking_loop_guard: super::super::ThinkingLoopGuardMode::Off,
            alias_thinking_loop_guards: std::collections::BTreeMap::new(),
            context_hint: String::new(),
            capacity_hint: String::new(),
            response_model: config.model_id.clone(),
            aliases: aliases.clone(),
            overlays: overlays.clone(),
            observatory: super::super::observatory::ObservatoryState::empty(),
            started: Instant::now(),
            generated: Mutex::new(VecDeque::new()),
            accepting: Mutex::new(true),
            sleep_paused_admission: std::sync::atomic::AtomicBool::new(false),
            sleep_on_idle: None,
            sleep_on_idle_level: crate::execution::IdleSleepLevel::Auto,
            wake_on_request: false,
            last_activity_ms: Default::default(),
            shutdown_tx: tokio::sync::watch::channel(false).0,
            admin_lock: Arc::new(tokio::sync::Mutex::new(())),
            in_flight_wake: Mutex::new(None),
            chat_prefixes: Mutex::new(super::super::http::ChatPrefixCache::default()),
            traces: Arc::new(super::super::traces::TraceStore::default()),
            streams: Arc::new(crate::stream::StreamManager::default()),
            qos: None,
        });

        let app = super::super::router(state.clone(), &[], 1024 * 1024)
            .merge(admin_router(state.clone()));
        let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = tcp.local_addr().unwrap();
        let listener = super::super::listener::HttpListener::new(tcp);
        let server_task = tokio::spawn(async move {
            let _ = axum::serve(
                listener,
                app.into_make_service_with_connect_info::<super::super::listener::PeerAddr>(),
            )
            .await;
        });

        // 1. GET /admin/loras reports auto-discovered TP4 geometry.
        let (status, body) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "GET", "/admin/loras", None, b"")
        })
        .await
        .unwrap();
        assert_eq!(status, 200, "{body}");
        assert_eq!(body["supported"], true);
        assert_eq!(body["num_slots"], 4);
        assert_eq!(body["max_rank"], 16);
        assert_eq!(body["world_size"], 4);
        assert_eq!(body["loras"].as_array().unwrap().len(), 0);

        // 2. Path traversal via POST /admin/loras rejected fail-closed.
        let (status, _) = tokio::task::spawn_blocking(move || {
            http_request_raw(
                addr,
                "POST",
                "/admin/loras",
                Some("application/json"),
                br#"{"name":"bad","path":"../escape.safetensors"}"#,
            )
        })
        .await
        .unwrap();
        assert_eq!(status, 400);

        // 3. POST /admin/loras from --lora-dir loads slot 0 and publishes alias + uncensored_alias.
        let post_body = json!({
            "name": "tiny-a",
            "path": "adapter_a",
            "slot": 0,
            "scale": 1.0,
            "alias": "ds41-tiny-a",
            "uncensored_alias": "ds41-tiny-a-uncensored",
            "allowed_scales": [0.0, 0.5, 1.0],
        })
        .to_string();
        let (status, created) = tokio::task::spawn_blocking(move || {
            http_request_raw(
                addr,
                "POST",
                "/admin/loras",
                Some("application/json"),
                post_body.as_bytes(),
            )
        })
        .await
        .unwrap();
        assert_eq!(status, 201, "{created}");
        assert_eq!(created["name"], "tiny-a");
        assert_eq!(created["slot"], 0);
        let digest_a = created["effective_digest"].as_str().unwrap().to_owned();

        // /v1/models immediately exposes base + both dynamic aliases!
        let (status, models_resp) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "GET", "/v1/models", None, b"")
        })
        .await
        .unwrap();
        assert_eq!(status, 200);
        let model_ids: Vec<&str> = models_resp["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["id"].as_str().unwrap())
            .collect();
        assert!(model_ids.contains(&"test-ds41-base"));
        assert!(model_ids.contains(&"ds41-tiny-a"));
        assert!(model_ids.contains(&"ds41-tiny-a-uncensored"));

        // 4. PATCH /admin/loras/tiny-a updates scale live (including instant 0.0 bypass).
        let (status, patched) = tokio::task::spawn_blocking(move || {
            http_request_raw(
                addr,
                "PATCH",
                "/admin/loras/tiny-a",
                Some("application/json"),
                br#"{"scale": 0.5}"#,
            )
        })
        .await
        .unwrap();
        assert_eq!(status, 200, "{patched}");
        assert_eq!(patched["scale"], 0.5);

        // 5. Refcount safety: acquire active lease on slot 0 -> DELETE?wait_ms=0 returns 409 Conflict!
        let mut active_params = CoreParameters::new();
        active_params.insert("lora_slot".into(), 0.0);
        active_params.insert("lora_scale".into(), 0.5);
        let (digest_while_active, lease) = overlays
            .acquire_request_binding(runtime.config(), &active_params, &[])
            .unwrap();
        assert!(digest_while_active.lora_slot_digest.is_some());
        assert!(lease.is_some());

        // Zero-scale request acquires NO lease and has empty lora_slot_digest (exact Stock parity).
        let mut zero_scale_params = CoreParameters::new();
        zero_scale_params.insert("lora_slot".into(), 0.0);
        zero_scale_params.insert("lora_scale".into(), 0.0);
        let (zero_digest, zero_lease) = overlays
            .acquire_request_binding(runtime.config(), &zero_scale_params, &[])
            .unwrap();
        assert!(zero_digest.is_empty());
        assert!(zero_lease.is_none());

        let (status, _) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "DELETE", "/admin/loras/tiny-a?wait_ms=0", None, b"")
        })
        .await
        .unwrap();
        assert_eq!(status, 409, "must reject immediate DELETE while refcount > 0");

        // Attempting to overwrite occupied slot 0 with POST returns 409 Conflict.
        let b64_a = base64::engine::general_purpose::STANDARD.encode(&st_a);
        let overwrite_body = json!({
            "name": "overwrite-attempt",
            "safetensors_base64": b64_a,
            "slot": 0,
        })
        .to_string();
        let (status, _) = tokio::task::spawn_blocking(move || {
            http_request_raw(
                addr,
                "POST",
                "/admin/loras",
                Some("application/json"),
                overwrite_body.as_bytes(),
            )
        })
        .await
        .unwrap();
        assert_eq!(status, 409);

        // Concurrent DELETE with wait_ms=3000 drains cleanly when the active lease drops!
        let del_task = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "DELETE", "/admin/loras/tiny-a?wait_ms=3000", None, b"")
        });
        tokio::time::sleep(Duration::from_millis(40)).await;
        drop(lease);
        let (status, deleted) = del_task.await.unwrap();
        assert_eq!(status, 200, "{deleted}");
        assert_eq!(deleted["deleted"], "tiny-a");
        assert_eq!(deleted["global_active"], false);

        // Aliases were retired from /v1/models.
        let (status, models_after) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "GET", "/v1/models", None, b"")
        })
        .await
        .unwrap();
        assert_eq!(status, 200);
        let ids_after: Vec<&str> = models_after["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["id"].as_str().unwrap())
            .collect();
        assert_eq!(ids_after, vec!["test-ds41-base"]);

        // 6. Recycle slot 0 via multipart/form-data with a different adapter B -> distinct digest!
        let st_b = build_safetensors_bytes(&[
            (
                "layers.0.attn.linears.wq_a.lora_A.weight",
                "BF16",
                &[4, 16],
                &bf16_bytes(&vec![-0.75; 4 * 16]),
            ),
            (
                "layers.0.attn.linears.wq_a.lora_B.weight",
                "BF16",
                &[8, 4],
                &bf16_bytes(&vec![0.25; 8 * 4]),
            ),
        ]);
        let boundary = "----flaretestboundary";
        let mut mp = Vec::new();
        mp.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"metadata\"\r\n\r\n{{\"name\":\"tiny-b\",\"slot\":0,\"alias\":\"ds41-tiny-b\"}}\r\n"
            )
            .as_bytes(),
        );
        mp.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"safetensors\"; filename=\"adapter.safetensors\"\r\nContent-Type: application/octet-stream\r\n\r\n"
            )
            .as_bytes(),
        );
        mp.extend_from_slice(&st_b);
        mp.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
        let ct = format!("multipart/form-data; boundary={boundary}");
        let (status, created_b) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "POST", "/admin/loras", Some(&ct), &mp)
        })
        .await
        .unwrap();
        assert_eq!(status, 201, "{created_b}");
        let digest_b = created_b["effective_digest"].as_str().unwrap().to_owned();
        assert_ne!(digest_a, digest_b);

        // 7. GET/POST /admin/steering round-trip + KV digest isolation + clear back to Stock.
        let steer_body = json!({
            "ablations": [{
                "direction": vec![2.0_f32; 16],
                "layer_start": 0,
                "layer_end": 3,
                "stream_mask": 15,
                "positive_only": true,
                "betas": [1.0, 0.5, 0.5, 1.0],
            }],
            "additives": [
                {"layer": 1, "mode": "plain", "stream": 0, "vector": vec![0.5_f32; 16], "scale": 2.0},
                {"layer": 2, "mode": "rms_matched", "streams": [vec![0.1; 16], vec![0.2; 16], vec![0.3; 16], vec![0.4; 16]]},
            ]
        })
        .to_string();
        let (status, steer_resp) = tokio::task::spawn_blocking(move || {
            http_request_raw(
                addr,
                "POST",
                "/admin/steering",
                Some("application/json"),
                steer_body.as_bytes(),
            )
        })
        .await
        .unwrap();
        assert_eq!(status, 200, "{steer_resp}");
        assert_eq!(steer_resp["active"], true);
        assert_eq!(steer_resp["num_ablate"], 1);
        assert_eq!(steer_resp["any_additive"], true);
        assert!(steer_resp["digest"].as_str().is_some());

        // Steering digest is mixed even for Stock requests!
        let (stock_steered_digest, _) = overlays
            .acquire_request_binding(runtime.config(), &CoreParameters::new(), &[])
            .unwrap();
        assert!(stock_steered_digest.lora_slot_digest.is_none());
        assert!(stock_steered_digest.dynamic_steering_digest.is_some());

        // Clear steering -> flags = [0, 0], digest = null -> Stock returns empty OverlayDigest.
        let (status, cleared_steer) = tokio::task::spawn_blocking(move || {
            http_request_raw(
                addr,
                "POST",
                "/admin/steering",
                Some("application/json"),
                br#"{"clear": true}"#,
            )
        })
        .await
        .unwrap();
        assert_eq!(status, 200, "{cleared_steer}");
        assert_eq!(cleared_steer["active"], false);
        assert!(cleared_steer["digest"].is_null());
        let (stock_clean_digest, _) = overlays
            .acquire_request_binding(runtime.config(), &CoreParameters::new(), &[])
            .unwrap();
        assert!(stock_clean_digest.is_empty());

        // 8. GET/POST /admin/lexotomy round-trip + validation + clear.
        let lex_body = json!({
            "entries": [
                {"token_id": 42, "bias": -100.0},
                {"token_id": 7, "bias": 3.5}
            ]
        })
        .to_string();
        let (status, lex_resp) = tokio::task::spawn_blocking(move || {
            http_request_raw(
                addr,
                "POST",
                "/admin/lexotomy",
                Some("application/json"),
                lex_body.as_bytes(),
            )
        })
        .await
        .unwrap();
        assert_eq!(status, 200, "{lex_resp}");
        assert_eq!(lex_resp["count"], 2);
        assert_eq!(lex_resp["entries"][0]["token_id"], 7);
        assert_eq!(lex_resp["entries"][1]["token_id"], 42);

        // Duplicate or OOB token_id rejected fail-closed.
        let (status, _) = tokio::task::spawn_blocking(move || {
            http_request_raw(
                addr,
                "POST",
                "/admin/lexotomy",
                Some("application/json"),
                br#"{"entries":[{"token_id":7,"bias":1.0},{"token_id":7,"bias":2.0}]}"#,
            )
        })
        .await
        .unwrap();
        assert_eq!(status, 400);

        let (status, lex_cleared) = tokio::task::spawn_blocking(move || {
            http_request_raw(
                addr,
                "POST",
                "/admin/lexotomy",
                Some("application/json"),
                br#"{"entries":[]}"#,
            )
        })
        .await
        .unwrap();
        assert_eq!(status, 200, "{lex_cleared}");
        assert_eq!(lex_cleared["count"], 0);

        // 9. Loopback peer middleware rejects non-loopback remote addresses AND missing PeerAddr
        //    fail-closed (403 Forbidden) over real HTTP connections.
        {
            let non_loopback =
                std::net::SocketAddr::new(IpAddr::V4(Ipv4Addr::new(192, 0, 2, 10)), 44444);
            let spoofed_app = admin_router(state.clone()).layer(middleware::from_fn(
                move |mut req: Request, next: Next| async move {
                    req.extensions_mut()
                        .insert(ConnectInfo(super::super::listener::PeerAddr(non_loopback)));
                    next.run(req).await
                },
            ));
            let spoof_tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let spoof_addr = spoof_tcp.local_addr().unwrap();
            let spoof_task = tokio::spawn(async move {
                let _ = axum::serve(spoof_tcp, spoofed_app).await;
            });
            let (status, _) = tokio::task::spawn_blocking(move || {
                http_request_raw(spoof_addr, "GET", "/admin/loras", None, b"")
            })
            .await
            .unwrap();
            assert_eq!(status, 403);
            spoof_task.abort();
            let _ = spoof_task.await;

            // Missing ConnectInfo also fails closed with 403 Forbidden.
            let missing_tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let missing_addr = missing_tcp.local_addr().unwrap();
            let missing_app = admin_router(state.clone());
            let missing_task = tokio::spawn(async move {
                let _ = axum::serve(missing_tcp, missing_app).await;
            });
            let (status, _) = tokio::task::spawn_blocking(move || {
                http_request_raw(missing_addr, "GET", "/admin/loras", None, b"")
            })
            .await
            .unwrap();
            assert_eq!(status, 403);
            missing_task.abort();
            let _ = missing_task.await;
        }

        // 10. Between-frame drain: upload_rank_buffers waits for an in-flight frame to finish
        //     without dropping or failing the active generation.
        {
            hold_frame.store(true, Ordering::Release);
            let prompt = super::super::Prompt {
                tokens: vec![0, 1],
                prediction_tokens: Vec::new(),
                message_boundaries: Vec::new(),
                data: crate::model::PromptData {
                    positions: vec![[0; 3], [1; 3]],
                    vision_token_indices: vec![-1, -1],
                    ..Default::default()
                },
                conditioned_inputs: Vec::new(),
                conditioning: Vec::new(),
                sampling: crate::model::SamplingParameters::default(),
                core_parameters: config.contract.resolve_core_parameters(&CoreParameters::new()).unwrap(),
                max_new_tokens: 1,
                reasoning_cut: None,
                thinking_loop_guard: super::super::ThinkingLoopGuardMode::Off,
                thinking_loop_close: Vec::new(),
                thinking_loop_output: None,
                stop_sequences: Vec::new(),
                stop_strings: Vec::new(),
                grammar: None,
                reasoning_start: None,
                reasoning_end_markers: Vec::new(),
                reasoning_close_spelling: false,
                tml_guard: None,
                ignore_eos: false,
                cache_salt: None,
                cache_write_policy: Default::default(),
                logprobs: false,
                logprob_token_ids: Vec::new(),
                prompt_logprobs: false,
                prefill_only: false,
                preserve_message_anchor: false,
                defer_uneconomical_anchor: false,
                overlay_digest: OverlayDigest::default(),
                overlay_lease: None,
                untrusted_spans: Vec::new(),
                observatory_probe: false,
                observatory_flags: Default::default(),
                tap_recorder: None,
            };
            let mut generation = runtime.generate(prompt).unwrap();
            // Deterministically wait until the scheduler thread submits a frame while held.
            let wait_start = Instant::now();
            while submitted_frames.load(Ordering::Acquire) == 0 {
                assert!(
                    wait_start.elapsed() < Duration::from_secs(5),
                    "timed out waiting for in-flight frame submission"
                );
                tokio::time::sleep(Duration::from_millis(2)).await;
            }
            let rt_upload = runtime.clone();
            let upload_handle = tokio::task::spawn_blocking(move || {
                let per_rank: Vec<Vec<OwnedUpload>> = (0..world_size)
                    .map(|_| {
                        vec![OwnedUpload {
                            buffer: "obs_lexotomy_count".to_owned(),
                            offset: 0,
                            bytes: 0i32.to_le_bytes().to_vec(),
                        }]
                    })
                    .collect();
                rt_upload.upload_rank_buffers(per_rank)
            });
            // Hold briefly so the admin upload command definitely enters drain_in_flight_frames,
            // then release so drain finishes and active generation completes cleanly.
            tokio::time::sleep(Duration::from_millis(25)).await;
            hold_frame.store(false, Ordering::Release);
            upload_handle.await.unwrap().unwrap();
            // Active generation must NOT fail or drop — verify it runs to Finished cleanly!
            let mut saw_finished = false;
            while let Some(ev) = tokio::time::timeout(Duration::from_secs(5), generation.events.recv())
                .await
                .expect("generation must finish cleanly after between-frame upload")
            {
                match ev {
                    super::super::GenerationEvent::Finished { .. } => {
                        saw_finished = true;
                        break;
                    }
                    super::super::GenerationEvent::Error(e)
                    | super::super::GenerationEvent::AdmissionRejected(e) => {
                        panic!("active generation failed across between-frame upload: {e}");
                    }
                    _ => {}
                }
            }
            assert!(saw_finished, "expected GenerationEvent::Finished");
        }

        // 11. Verify every recorded upload ran with 0 in-flight frames across all 4 ranks.
        let recorded = upload_log.lock().unwrap();
        assert!(recorded.len() >= 7);
        for (in_flight, ranks) in recorded.iter() {
            assert_eq!(*in_flight, 0);
            assert_eq!(ranks.len(), world_size);
        }

        server_task.abort();
        let _ = server_task.await;
        let _ = runtime.close();
        let _ = std::fs::remove_dir_all(&lora_dir);
    }

    #[test]
    fn rsa_full_buffers_use_layer_offset_when_layer_start_nonzero() {
        // Exported layer window L10..=L39 (num_layers = 30), with RSA full buffers covering
        // the first 10 exported layers (L10..=L19 -> rsa_layers = 10).
        let num_slots = 4usize;
        let num_layers = 30usize;
        let rsa_layers = 10usize;
        let max_rank = 8usize;
        let world_size = 4usize;
        let hidden = 16usize;
        let q_lora = 8usize;
        let kv_lora = 4usize;
        let heads_dim = 32usize;
        let o_mid = 16usize;
        let shared_inter = 16usize;

        let mut bufs = build_overlay_buffers(
            num_slots,
            num_layers,
            max_rank,
            world_size,
            rsa_layers,
            hidden,
            q_lora,
            kv_lora,
            heads_dim,
            o_mid,
            shared_inter,
        );
        bufs.push(make_buffer("lora_layer_range", Dtype::Int32, vec![2], 0x9000_0000));
        let mut geom = OverlayGeometry::discover(&bufs, world_size, 128)
            .unwrap()
            .lora
            .unwrap();
        assert!(geom.has_layer_range_buffer);
        geom.layer_start = 10;
        geom.layer_end = 39;

        // Adapter spanning L10..=L25 (L10..=L19 inside RSA window, L20..=L25 outside RSA window).
        let r = 4usize;
        let mut raw_entries: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        for layer in 10..=25 {
            for (suffix, in_d, out_d) in [
                ("attn.linears.wq_b", q_lora, heads_dim),
                ("attn.linears.wo_a", heads_dim, o_mid),
                ("attn.linears.wo_b", o_mid, hidden),
            ] {
                let tag = f32_to_bf16_bits(0.125 * ((layer - 9) as f32)).unwrap();
                let a_vals: Vec<u16> = (0..(r * in_d)).map(|_| tag).collect();
                let b_vals: Vec<u16> = (0..(out_d * r)).map(|_| tag).collect();
                raw_entries.push((
                    format!("layers.{layer}.{suffix}.lora_A.weight"),
                    vec![r, in_d],
                    a_vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
                ));
                raw_entries.push((
                    format!("layers.{layer}.{suffix}.lora_B.weight"),
                    vec![out_d, r],
                    b_vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
                ));
            }
        }
        let st_entries: Vec<(&str, &str, &[usize], &[u8])> = raw_entries
            .iter()
            .map(|(k, s, b)| (k.as_str(), "BF16", s.as_slice(), b.as_slice()))
            .collect();
        let st_bytes = build_safetensors_bytes(&st_entries);
        let parsed = parse_and_validate_safetensors(&st_bytes, None, &geom).unwrap();

        let slot = 2usize;
        let per_rank = shard_adapter_for_ranks(&parsed, &geom, slot).unwrap();
        assert_eq!(per_rank.len(), world_size);

        let full_specs: [(&str, usize); 5] = [
            ("lora_wq_b_full_b", max_rank * heads_dim * 2),
            ("lora_wo_a_full_a", heads_dim * max_rank * 2),
            ("lora_wo_a_full_b", max_rank * o_mid * 2),
            ("lora_wo_b_full_a", o_mid * max_rank * 2),
            ("lora_wo_b_full_b", max_rank * hidden * 2),
        ];
        for rank_uploads in &per_rank {
            for &(buf_name, slice_bytes) in &full_specs {
                let offsets: Vec<usize> = rank_uploads
                    .iter()
                    .filter(|u| u.buffer == buf_name)
                    .map(|u| u.offset)
                    .collect();
                // Exactly 10 RSA layers (L10..=L19 -> layer_offset 0..10); L20..=L25 emit none.
                let expected_offsets: Vec<usize> = (0..rsa_layers)
                    .map(|layer_offset| (slot * rsa_layers + layer_offset) * slice_bytes)
                    .collect();
                assert_eq!(offsets, expected_offsets, "mismatch for {buf_name}");
                // Verify non-zero payload for layer 10 (layer_offset = 0).
                let first = rank_uploads
                    .iter()
                    .find(|u| u.buffer == buf_name && u.offset == expected_offsets[0])
                    .unwrap();
                assert_eq!(first.bytes.len(), slice_bytes);
                assert!(first.bytes.iter().any(|&b| b != 0));
            }
            // Standard sharded buffers cover all 16 layers L10..=L25 (layer_offset 0..16).
            let wq_b_slice = max_rank * (heads_dim / world_size) * 2;
            let sharded_offsets: Vec<usize> = rank_uploads
                .iter()
                .filter(|u| u.buffer == "lora_wq_b_b")
                .map(|u| u.offset)
                .collect();
            let expected_sharded: Vec<usize> = (0..16usize)
                .map(|layer_offset| (slot * num_layers + layer_offset) * wq_b_slice)
                .collect();
            assert_eq!(sharded_offsets, expected_sharded);
        }
    }

    #[test]
    fn tp3_and_tp6_padded_o_groups_discovery_and_zero_padded_tail_sharding() {
        // Canonical o_groups = 8 geometry scaled down cleanly:
        // full_q_out = 8 * 4 = 32, full_o_mid = 8 * 2 = 16, shared_inter = 24 (divisible by 3 and 6).
        let build_padded_bufs = |world_size: usize, rsa_layers: usize| -> Vec<BufferDescriptor> {
            let slots = 2usize;
            let layers = 4usize;
            let max_rank = 4usize;
            let hidden = 16usize;
            let q_lora = 8usize;
            let kv_lora = 4usize;
            let full_q_out = 32usize;
            let full_o_mid = 16usize;
            let shared_inter = 24usize;
            let groups_per_rank = 8usize.div_ceil(world_size);
            let local_q_out = groups_per_rank * (full_q_out / 8);
            let local_o_mid = groups_per_rank * (full_o_mid / 8);
            let local_shared = shared_inter / world_size;

            let mut addr = 0x20_0000usize;
            let mut next = |name: &str, dtype: Dtype, shape: Vec<usize>| -> BufferDescriptor {
                let buf = make_buffer(name, dtype, shape, addr);
                addr = addr.saturating_add(buf.nbytes.max(64));
                buf
            };
            let mut bufs = vec![
                next("lora_global_active", Dtype::Int32, vec![1]),
                next(
                    "lora_active_mask",
                    Dtype::Int32,
                    vec![slots, layers, LORA_PROJECTION_COUNT],
                ),
                next(
                    "lora_slot_peft_scale",
                    Dtype::Float32,
                    vec![slots, layers, LORA_PROJECTION_COUNT],
                ),
                next("lora_wq_a_a", Dtype::Bfloat16, vec![slots, layers, hidden, max_rank]),
                next("lora_wq_a_b", Dtype::Bfloat16, vec![slots, layers, max_rank, q_lora]),
                next("lora_wkv_a", Dtype::Bfloat16, vec![slots, layers, hidden, max_rank]),
                next("lora_wkv_b", Dtype::Bfloat16, vec![slots, layers, max_rank, kv_lora]),
                next("lora_wq_b_a", Dtype::Bfloat16, vec![slots, layers, q_lora, max_rank]),
                next("lora_wq_b_b", Dtype::Bfloat16, vec![slots, layers, max_rank, local_q_out]),
                next("lora_wo_a_a", Dtype::Bfloat16, vec![slots, layers, local_q_out, max_rank]),
                next("lora_wo_a_b", Dtype::Bfloat16, vec![slots, layers, max_rank, local_o_mid]),
                next("lora_wo_b_a", Dtype::Bfloat16, vec![slots, layers, local_o_mid, max_rank]),
                next("lora_wo_b_b", Dtype::Bfloat16, vec![slots, layers, max_rank, hidden]),
                next("lora_shared_w1_a", Dtype::Bfloat16, vec![slots, layers, hidden, max_rank]),
                next("lora_shared_w1_b", Dtype::Bfloat16, vec![slots, layers, max_rank, local_shared]),
                next("lora_shared_w3_a", Dtype::Bfloat16, vec![slots, layers, hidden, max_rank]),
                next("lora_shared_w3_b", Dtype::Bfloat16, vec![slots, layers, max_rank, local_shared]),
                next("lora_shared_w2_a", Dtype::Bfloat16, vec![slots, layers, local_shared, max_rank]),
                next("lora_shared_w2_b", Dtype::Bfloat16, vec![slots, layers, max_rank, hidden]),
            ];
            if rsa_layers > 0 {
                bufs.push(next("lora_wq_b_full_b", Dtype::Bfloat16, vec![slots, rsa_layers, max_rank, full_q_out]));
                bufs.push(next("lora_wo_a_full_a", Dtype::Bfloat16, vec![slots, rsa_layers, full_q_out, max_rank]));
                bufs.push(next("lora_wo_a_full_b", Dtype::Bfloat16, vec![slots, rsa_layers, max_rank, full_o_mid]));
                bufs.push(next("lora_wo_b_full_a", Dtype::Bfloat16, vec![slots, rsa_layers, full_o_mid, max_rank]));
                bufs.push(next("lora_wo_b_full_b", Dtype::Bfloat16, vec![slots, rsa_layers, max_rank, hidden]));
            }
            bufs
        };

        let r = 2usize;
        let q_b_a_vals: Vec<f32> = (0..(r * 8)).map(|i| 0.5 + (i as f32) * 0.015625).collect();
        let q_b_b_vals: Vec<f32> = (0..(32 * r)).map(|i| 1.0 + (i as f32) * 0.015625).collect();
        let o_a_a_vals: Vec<f32> = (0..(r * 32)).map(|i| 2.0 + (i as f32) * 0.015625).collect();
        let o_a_b_vals: Vec<f32> = (0..(16 * r)).map(|i| 3.0 + (i as f32) * 0.015625).collect();
        let o_b_a_vals: Vec<f32> = (0..(r * 16)).map(|i| 4.0 + (i as f32) * 0.015625).collect();
        let o_b_b_vals: Vec<f32> = (0..(16 * r)).map(|i| 5.0 + (i as f32) * 0.015625).collect();
        let st_bytes = build_safetensors_bytes(&[
            ("layers.0.attn.linears.wq_b.lora_A.weight", "BF16", &[r, 8], &bf16_bytes(&q_b_a_vals)),
            ("layers.0.attn.linears.wq_b.lora_B.weight", "BF16", &[32, r], &bf16_bytes(&q_b_b_vals)),
            ("layers.0.attn.linears.wo_a.lora_A.weight", "BF16", &[r, 32], &bf16_bytes(&o_a_a_vals)),
            ("layers.0.attn.linears.wo_a.lora_B.weight", "BF16", &[16, r], &bf16_bytes(&o_a_b_vals)),
            ("layers.0.attn.linears.wo_b.lora_A.weight", "BF16", &[r, 16], &bf16_bytes(&o_b_a_vals)),
            ("layers.0.attn.linears.wo_b.lora_B.weight", "BF16", &[16, r], &bf16_bytes(&o_b_b_vals)),
        ]);

        // TP=3 both with RSA (rsa_layers = 2) and without RSA (rsa_layers = 0):
        for rsa_layers in [2usize, 0usize] {
            let bufs = build_padded_bufs(3, rsa_layers);
            let geom = OverlayGeometry::discover(&bufs, 3, 128)
                .unwrap()
                .lora
                .unwrap();
            let wqb = geom.projections[LoraProjection::WqB.id()].as_ref().unwrap();
            let woa = geom.projections[LoraProjection::WoA.id()].as_ref().unwrap();
            let wob = geom.projections[LoraProjection::WoB.id()].as_ref().unwrap();
            assert_eq!((wqb.in_global, wqb.out_global, wqb.out_local), (8, 32, 12));
            assert_eq!((woa.in_global, woa.out_global, woa.in_local, woa.out_local), (32, 16, 12, 6));
            assert_eq!((wob.in_global, wob.out_global, wob.in_local), (16, 16, 6));

            let parsed = parse_and_validate_safetensors(&st_bytes, None, &geom).unwrap();
            let per_rank = shard_adapter_for_ranks(&parsed, &geom, 0).unwrap();
            assert_eq!(per_rank.len(), 3);

            // On rank 2, groups 6..9 cover global q_out 24..36: indices 0..8 are valid (24..32),
            // and padded tail indices 8..12 (32..36) MUST be exact BF16 zero (0u16).
            let r2_wqb_b = per_rank[2]
                .iter()
                .find(|u| u.buffer == "lora_wq_b_b")
                .unwrap();
            for k in 0..4usize {
                for o in 0..12usize {
                    let off = (k * 12 + o) * 2;
                    let got = u16::from_le_bytes([r2_wqb_b.bytes[off], r2_wqb_b.bytes[off + 1]]);
                    if k < r && 24 + o < 32 {
                        let expected = f32_to_bf16_bits(q_b_b_vals[(24 + o) * r + k]).unwrap();
                        assert_eq!(got, expected);
                    } else {
                        assert_eq!(got, 0, "expected zero padding at k={k}, o={o}");
                    }
                }
            }

            // On rank 2, wo_a_a rows 0..8 are global cols 24..32 and rows 8..12 MUST be 0u16.
            let r2_woa_a = per_rank[2]
                .iter()
                .find(|u| u.buffer == "lora_wo_a_a")
                .unwrap();
            for i in 0..12usize {
                for k in 0..4usize {
                    let off = (i * 4 + k) * 2;
                    let got = u16::from_le_bytes([r2_woa_a.bytes[off], r2_woa_a.bytes[off + 1]]);
                    if k < r && 24 + i < 32 {
                        let expected = f32_to_bf16_bits(o_a_a_vals[k * 32 + 24 + i]).unwrap();
                        assert_eq!(got, expected);
                    } else {
                        assert_eq!(got, 0, "expected zero padding at i={i}, k={k}");
                    }
                }
            }

            // On rank 2, wo_b_a rows 0..4 are global o_mid 12..16 and rows 4..6 MUST be 0u16.
            let r2_wob_a = per_rank[2]
                .iter()
                .find(|u| u.buffer == "lora_wo_b_a")
                .unwrap();
            for i in 0..6usize {
                for k in 0..4usize {
                    let off = (i * 4 + k) * 2;
                    let got = u16::from_le_bytes([r2_wob_a.bytes[off], r2_wob_a.bytes[off + 1]]);
                    if k < r && 12 + i < 16 {
                        let expected = f32_to_bf16_bits(o_b_a_vals[k * 16 + 12 + i]).unwrap();
                        assert_eq!(got, expected);
                    } else {
                        assert_eq!(got, 0, "expected zero padding at i={i}, k={k}");
                    }
                }
            }
        }

        // TP=6 without RSA: groups_per_rank = 2 -> ranks 0..4 own all 8 groups, ranks 4 & 5 are
        // completely beyond o_groups and must pack to all-zero BF16 bytes without panicking.
        let bufs6 = build_padded_bufs(6, 0);
        let geom6 = OverlayGeometry::discover(&bufs6, 6, 128)
            .unwrap()
            .lora
            .unwrap();
        assert_eq!(
            geom6.projections[LoraProjection::WqB.id()].as_ref().unwrap().out_global,
            32
        );
        assert_eq!(
            geom6.projections[LoraProjection::WoB.id()].as_ref().unwrap().in_global,
            16
        );
        let parsed6 = parse_and_validate_safetensors(&st_bytes, None, &geom6).unwrap();
        let per_rank6 = shard_adapter_for_ranks(&parsed6, &geom6, 0).unwrap();
        assert_eq!(per_rank6.len(), 6);
        for pad_rank in [4usize, 5usize] {
            for buf_name in ["lora_wq_b_b", "lora_wo_a_a", "lora_wo_a_b", "lora_wo_b_a"] {
                let up = per_rank6[pad_rank]
                    .iter()
                    .find(|u| u.buffer == buf_name)
                    .unwrap();
                assert!(
                    up.bytes.iter().all(|&b| b == 0),
                    "TP=6 tail rank {pad_rank} {buf_name} must be all-zero padded"
                );
            }
        }

        // Fail-closed check: full_dim exceeding local * world_size is rejected at discovery.
        let mut bad_bufs = build_padded_bufs(3, 2);
        let full_b = bad_bufs
            .iter_mut()
            .find(|b| b.name == "lora_wq_b_full_b")
            .unwrap();
        full_b.shape[3] = 40; // > local_q_out (12) * world_size (3) = 36
        assert!(OverlayGeometry::discover(&bad_bufs, 3, 128).is_err());
    }

    #[test]
    fn peft_key_parser_accepts_language_model_prefix_and_named_adapters() {
        for (key, expected_layer, expected_proj, expected_side) in [
            (
                "base_model.model.language_model.model.layers.3.self_attn.q_a_proj.lora_A.weight",
                3,
                LoraProjection::WqA,
                LoraMatrixSide::A,
            ),
            (
                "base_model.model.language_model.layers.4.attn.linears.wo_b.lora_B.coding.weight",
                4,
                LoraProjection::WoB,
                LoraMatrixSide::B,
            ),
            (
                "language_model.model.layers.5.mlp.shared_experts.up_proj.lora_A.v2_fast-1.weight",
                5,
                LoraProjection::SharedW3,
                LoraMatrixSide::A,
            ),
            (
                "language_model.layers.6.ffn.shared_experts.w2.lora_B.default.weight",
                6,
                LoraProjection::SharedW2,
                LoraMatrixSide::B,
            ),
            (
                "layers.0.self_attn.o_proj.lora_A.my_adapter.weight",
                0,
                LoraProjection::WoB,
                LoraMatrixSide::A,
            ),
        ] {
            let (layer, proj, side, native, _) = parse_peft_tensor_key(key).unwrap();
            assert!(!native);
            assert_eq!((layer, proj, side), (expected_layer, expected_proj, expected_side));
        }

        // Native `blocks.<L>` and `model.blocks.<L>` keys parse with `native_matmul_layout = true`.
        for (key, expected_layer, expected_proj, expected_side) in [
            (
                "blocks.2.attn.linears.wq_a.lora_a",
                2,
                LoraProjection::WqA,
                LoraMatrixSide::A,
            ),
            (
                "model.blocks.3.ffn.shared_experts.w2.lora_b",
                3,
                LoraProjection::SharedW2,
                LoraMatrixSide::B,
            ),
            (
                "base_model.model.language_model.model.blocks.4.attn.wo_b.lora_a",
                4,
                LoraProjection::WoB,
                LoraMatrixSide::A,
            ),
            (
                "language_model.blocks.5.self_attn.kv_a_proj_with_mqa.lora_b",
                5,
                LoraProjection::Wkv,
                LoraMatrixSide::B,
            ),
        ] {
            let (layer, proj, side, native, _) = parse_peft_tensor_key(key).unwrap();
            assert!(native);
            assert_eq!((layer, proj, side), (expected_layer, expected_proj, expected_side));
        }

        // Malformed suffixes, empty/nested adapter names, hybrid blocks+PEFT keys, or unknown prefixes fail closed.
        for bad_key in [
            "layers.0.attn.linears.wq_a.lora_A..weight",
            "layers.0.attn.linears.wq_a.lora_A.a.b.weight",
            "layers.0.attn.linears.wq_a.lora_A.coding.bias",
            "vision_tower.layers.0.attn.linears.wq_a.lora_A.weight",
            "base_model.model.vision.model.layers.0.attn.linears.wq_a.lora_A.weight",
            "blocks.2.attn.linears.wq_a.lora_A.weight",
            "model.blocks.2.attn.linears.wq_a.lora_B.weight",
            "blocks.2.attn.linears.wq_a.lora_A.default.weight",
            "layers.2.attn.linears.wq_a.lora_a",
            "model.layers.2.attn.linears.wq_a.lora_b",
        ] {
            assert!(
                parse_peft_tensor_key(bad_key).is_err(),
                "expected rejection for {bad_key:?}"
            );
        }
    }

    #[tokio::test]
    async fn multipart_rejects_oversized_non_file_json_field_fail_closed() {
        let world_size = 2usize;
        let (config, manifest, frontend) = test_overlay_model_and_manifest(world_size);
        let capabilities = Arc::new(
            crate::model::CoreCapabilities::from_contract(&config.contract, &manifest).unwrap(),
        );
        let runtime = Arc::new(
            super::super::ModelRuntime::start_with_executor(
                manifest.clone(),
                config.clone(),
                8,
                64,
                frontend.clone(),
                crate::scheduler::PolicyConfig::default(),
                crate::scheduler::DiffusionPolicyConfig::default(),
                move |m| {
                    let cap = m.request_capacity();
                    Ok(MockOverlayExecutor {
                        manifest: m,
                        world_size,
                        next_fence: 1,
                        outstanding: VecDeque::new(),
                        slot_consumed: vec![0; cap],
                        slot_generated: vec![0; cap],
                        submitted_frames: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                        hold_frame: Arc::new(std::sync::atomic::AtomicBool::new(false)),
                        upload_log: Arc::new(Mutex::new(Vec::new())),
                        rank0_store: Arc::new(Mutex::new(HashMap::new())),
                    })
                },
            )
            .unwrap(),
        );
        let geometry = OverlayGeometry::discover(
            runtime.manifest_buffers(),
            runtime.world_size(),
            runtime.config().contract.vocabulary,
        )
        .unwrap();
        let overlays = Arc::new(OverlayManager::new(geometry, None, || Ok(None)).unwrap());
        let aliases = Arc::new(RwLock::new(models::ModelAliases::new(
            config.clone(),
            capabilities.clone(),
            Vec::new(),
            Vec::new(),
            None,
        )));
        let (shutdown_tx, _) = tokio::sync::watch::channel(false);
        let state = Arc::new(HttpState {
            first_response: Arc::new(super::super::latency::FirstResponseSamples::default()),
            log_to_stderr: false,
            runtime: super::super::ServingRuntime::Text {
                model: runtime.clone(),
                grammar: None,
            },
            capabilities,
            frontend,
            images: None,
            frontend_slots: Arc::new(tokio::sync::Semaphore::new(2)),
            ingress_slots: Arc::new(tokio::sync::Semaphore::new(8)),
            control_slots: Arc::new(tokio::sync::Semaphore::new(16)),
            telemetry_slots: Arc::new(tokio::sync::Semaphore::new(16)),
            websockets: Arc::default(),
            max_body_bytes: 1024 * 1024,
            frontend_capacity: 2,
            ingress_capacity: 8,
            run: super::super::run_id(),
            ids: Default::default(),
            api_key: None,
            allowed_origins: Vec::new(),
            admin_api_key: Some(TEST_ADMIN_KEY.to_owned()),
            allow_unauthenticated_admin: false,
            owner_header: None,
            enable_grpc_continuations: false,
            videos: None,
            voice_store: None,
            responses: Arc::new(super::super::responses::ResponseStore::default()),
            continuations: Arc::new(super::super::continuations::ContinuationStore::default()),
            served_names: Vec::new(),
            thinking_token_budget: None,
            thinking_loop_guard: super::super::ThinkingLoopGuardMode::Off,
            alias_thinking_loop_guards: std::collections::BTreeMap::new(),
            context_hint: String::new(),
            capacity_hint: String::new(),
            response_model: config.model_id.clone(),
            aliases,
            overlays,
            observatory: super::super::observatory::ObservatoryState::empty(),
            started: Instant::now(),
            generated: Mutex::new(VecDeque::new()),
            accepting: Mutex::new(true),
            sleep_paused_admission: std::sync::atomic::AtomicBool::new(false),
            sleep_on_idle: None,
            sleep_on_idle_level: crate::execution::IdleSleepLevel::Level1,
            wake_on_request: false,
            last_activity_ms: std::sync::atomic::AtomicU64::new(0),
            shutdown_tx,
            admin_lock: Arc::new(tokio::sync::Mutex::new(())),
            in_flight_wake: Mutex::new(None),
            chat_prefixes: Mutex::new(super::super::http::ChatPrefixCache::default()),
            traces: Arc::new(super::super::traces::TraceStore::default()),
            streams: Arc::new(crate::stream::StreamManager::default()),
            qos: None,
        });

        let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = tcp.local_addr().unwrap();
        let listener = super::super::listener::HttpListener::new(tcp);
        let app = admin_router(state).into_make_service_with_connect_info::<super::super::listener::PeerAddr>();
        let server_task = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let boundary = "----flareoversizeboundary";
        let oversized_meta = vec![b' '; MAX_SAFETENSORS_HEADER_BYTES + 1024];
        let mut mp = Vec::with_capacity(oversized_meta.len() + 256);
        mp.extend_from_slice(
            format!("--{boundary}\r\nContent-Disposition: form-data; name=\"metadata\"\r\n\r\n")
                .as_bytes(),
        );
        mp.extend_from_slice(&oversized_meta);
        mp.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
        let ct = format!("multipart/form-data; boundary={boundary}");

        let (status, body) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "POST", "/admin/loras", Some(&ct), &mp)
        })
        .await
        .unwrap();
        assert_eq!(status, 400, "{body}");
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap_or("")
                .contains("exceeds maximum size"),
            "{body}"
        );

        server_task.abort();
        let _ = server_task.await;
        let _ = runtime.close();
    }

    #[tokio::test]
    async fn responses_warmup_and_generate_bind_overlay_lease_and_isolate_recycled_slot() {
        use crate::frontend::{
            Asset, Frontend, FrontendAssets, FrontendSettings, PromptEncoder, TemplateEncoding,
            TokenizerSettings,
        };
        use crate::model::contract::{CoreParameter, CoreParameterRange};
        use crate::model::SamplingParameters;
        use crate::scheduler::SchedulerLimits;

        // ByteLevel tokenizer so GrammarCompiler + /v1/responses + /v1/chat/completions all run
        // through the production HTTP router end to end.
        let tok_dir = std::env::temp_dir().join(format!(
            "flare-overlay-responses-tok-{}-{}",
            std::process::id(),
            super::super::run_id()
        ));
        std::fs::create_dir_all(&tok_dir).unwrap();
        let mut alphabet: Vec<_> = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet()
            .into_iter()
            .collect();
        alphabet.sort_unstable();
        let vocabulary: tokenizers::models::bpe::Vocab = alphabet
            .into_iter()
            .enumerate()
            .map(|(id, ch)| (ch.to_string(), id as u32))
            .collect();
        let mut tokenizer = tokenizers::Tokenizer::new(
            tokenizers::models::bpe::BPE::builder()
                .vocab_and_merges(vocabulary, vec![])
                .build()
                .unwrap(),
        );
        tokenizer.with_pre_tokenizer(Some(
            tokenizers::pre_tokenizers::byte_level::ByteLevel::new(false, true, false),
        ));
        tokenizer.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
        tokenizer
            .add_special_tokens(
                ["<|im_start|>", "<|im_end|>"].map(|s| tokenizers::AddedToken::from(s, true)),
            )
            .unwrap();
        let eos = tokenizer.token_to_id("<|im_end|>").unwrap();
        let vocab_size = tokenizer.get_vocab_size(true);
        let tok_raw = tokenizer.to_string(false).unwrap().into_bytes();
        let tpl_raw = b"{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% mark %}{% endfor %}<|im_start|>assistant\n";
        let tok_path = tok_dir.join("tokenizer.json");
        let tpl_path = tok_dir.join("chat_template.jinja");
        std::fs::write(&tok_path, &tok_raw).unwrap();
        std::fs::write(&tpl_path, tpl_raw).unwrap();
        let frontend = Arc::new(
            Frontend::load_with_settings(
                FrontendAssets {
                    tokenizer: Asset {
                        path: tok_path,
                        sha256: format!("{:x}", Sha256::digest(&tok_raw)),
                        range: None,
                    },
                    tokens: TokenizerSettings::default(),
                    chat_template: Some(Asset {
                        path: tpl_path,
                        sha256: format!("{:x}", Sha256::digest(tpl_raw)),
                        range: None,
                    }),
                },
                serde_json::Map::new(),
                &FrontendSettings {
                    prompt_encoder: PromptEncoder::Jinja,
                    image_placeholder_token_id: None,
                    tokenizer: TokenizerSettings::default(),
                    eos_token_ids: vec![eos],
                    template_encoding: TemplateEncoding::default(),
                    image: None,
                    video: None,
                },
            )
            .unwrap(),
        );
        let _ = std::fs::remove_dir_all(&tok_dir);

        let world_size = 2usize;
        let mut config = ModelConfig {
            completion_token_capacity: 16,
            max_top_logprobs: 0,
            logprob_token_id_capacity: 0,
            prepared_sequence_tokens: 4096,
            contract: crate::model::PreparedContract {
                vocabulary: vocab_size,
                input_vocabulary: vocab_size,
                ..crate::model::testing::metadata()
            },
            identity: [7; 32],
            model_id: "test-ds41-base".into(),
            limits: SchedulerLimits {
                request_slots: 4,
                max_active: 3,
                max_sequence_tokens: 4096,
                prefill_chunk_size: 64,
                pages: 32,
                snapshots: 8,
            },
            eos_token_ids: vec![eos],
            sampling_ranges: Default::default(),
            sampling_defaults: SamplingParameters::default(),
            max_new_tokens: 64,
            speculative_widths: vec![],
            speculative_fixed_width: None,
            speculative_token_capacity: 64,
            decode_weight_bytes: 0,
            device_pages: None,
        };
        config
            .contract
            .graphs
            .retain(|g| g.kind != crate::model::contract::GraphOperation::Speculative);
        config.contract.core_parameters = vec![
            CoreParameter {
                name: "lora_slot".into(),
                default_value: -1.0,
                range: Some(CoreParameterRange { min: -1.0, max: 3.0 }),
            },
            CoreParameter {
                name: "lora_scale".into(),
                default_value: 0.0,
                range: Some(CoreParameterRange { min: -4.0, max: 4.0 }),
            },
        ];
        for graph in &mut config.contract.graphs {
            graph.inputs.retain(|b| {
                !matches!(
                    b.source,
                    crate::model::contract::ValueSource::ImageFeatureIndex
                        | crate::model::contract::ValueSource::ImageFeatureSlot
                )
            });
            if matches!(
                graph.kind,
                crate::model::contract::GraphOperation::Prefill
                    | crate::model::contract::GraphOperation::TerminalPrefill
                    | crate::model::contract::GraphOperation::ScoredPrefill
                    | crate::model::contract::GraphOperation::Resume
                    | crate::model::contract::GraphOperation::Decode
                    | crate::model::contract::GraphOperation::Mixed
            ) {
                for (buf, param) in [
                    ("request_lora_slot", "lora_slot"),
                    ("request_lora_scale", "lora_scale"),
                ] {
                    let mut binding = crate::model::testing::binding(
                        buf,
                        crate::model::contract::ValueSource::CoreParameter,
                        crate::model::contract::InputIndexing::RequestRow,
                        0,
                        0,
                    );
                    binding.parameter = param.into();
                    graph.inputs.push(binding);
                }
            }
        }
        let mut manifest = crate::model::testing::manifest(&config);
        for (i, graph) in manifest.graphs.iter_mut().enumerate() {
            graph.handle = i + 1;
            graph.estimated_duration_ns = match graph.kind {
                crate::execution::GraphKind::Snapshot | crate::execution::GraphKind::Restore => 10,
                _ => 10_000,
            };
        }
        let mut next_addr = manifest
            .buffers
            .iter()
            .map(|b| b.address + b.nbytes)
            .max()
            .unwrap_or(0x10000)
            .next_multiple_of(4096);
        let mut overlay_bufs = build_overlay_buffers(4, 4, 16, world_size, 0, 16, 8, 4, 16, 8, 8);
        for buf in &mut overlay_bufs {
            buf.address = next_addr;
            next_addr = (next_addr + buf.nbytes).next_multiple_of(4096);
        }
        manifest.buffers.extend(overlay_bufs);

        let capabilities = Arc::new(
            crate::model::CoreCapabilities::from_contract(&config.contract, &manifest).unwrap(),
        );
        let grammar = Arc::new(
            crate::grammar::GrammarCompiler::new(
                frontend.tokenizer(),
                vocab_size,
                &config.eos_token_ids,
                &[],
            )
            .unwrap(),
        );
        let eos_i64 = i64::from(eos);
        // Custom mock executor that emits `eos` so real RequestScheduler completes generations
        // and records prefix-cache checkpoints cleanly.
        struct ResponsesMockExec {
            inner: MockOverlayExecutor,
            eos_token: i64,
        }
        impl super::super::runtime::RuntimeExecutor for ResponsesMockExec {
            fn manifest(&self) -> &crate::execution::ExecutionManifest {
                self.inner.manifest()
            }
            fn can_submit_step(&self, g: usize, req_empty: bool, blocks: bool) -> bool {
                self.inner.can_submit_step(g, req_empty, blocks)
            }
            fn next_fence(&self) -> Result<crate::cache::Fence> {
                self.inner.next_fence()
            }
            fn submit_step(
                &mut self,
                graph: usize,
                uploads: &[crate::execution::Upload<'_>],
                req_empty: bool,
                blocks: bool,
            ) -> Result<Option<crate::cache::Fence>> {
                let fence = self.inner.submit_step(graph, uploads, req_empty, blocks)?;
                if fence.is_some()
                    && let Some((_, _, records)) = self.inner.outstanding.back_mut()
                {
                    for rec in records.iter_mut() {
                        if rec.token_id == 2 {
                            rec.token_id = self.eos_token;
                            rec.status = 2;
                        }
                    }
                }
                Ok(fence)
            }
            fn submit_step_with_sideband(
                &mut self,
                graph: usize,
                uploads: &[crate::execution::Upload<'_>],
                req_empty: bool,
                blocks: bool,
                sideband: crate::execution::StepSideband,
            ) -> Result<Option<crate::cache::Fence>> {
                let fence = self.inner.submit_step_with_sideband(
                    graph,
                    uploads,
                    req_empty,
                    blocks,
                    sideband,
                )?;
                if fence.is_some()
                    && let Some((_, _, records)) = self.inner.outstanding.back_mut()
                {
                    for rec in records.iter_mut() {
                        if rec.token_id == 2 {
                            rec.token_id = self.eos_token;
                            rec.status = 2;
                        }
                    }
                }
                Ok(fence)
            }
            fn poll(&mut self) -> Result<Option<crate::execution::FrameCompletion>> {
                self.inner.poll()
            }
            fn park(&self) -> bool {
                self.inner.park()
            }
            fn outstanding(&self) -> usize {
                self.inner.outstanding()
            }
            fn has_copy_gate(&self) -> bool {
                false
            }
            fn set_offload_background_urgent(&self, _: bool) {}
            fn world_size(&self) -> usize {
                self.inner.world_size()
            }
            fn upload_rank_buffers(&mut self, per_rank: Vec<Vec<OwnedUpload>>) -> Result<()> {
                self.inner.upload_rank_buffers(per_rank)
            }
            fn read_rank0_buffer(&mut self, b: &str, o: usize, n: usize) -> Result<Vec<u8>> {
                self.inner.read_rank0_buffer(b, o, n)
            }
            fn close(&mut self) -> crate::Shutdown {
                self.inner.close()
            }
        }

        let runtime = Arc::new(
            super::super::ModelRuntime::start_with_executor(
                manifest.clone(),
                config.clone(),
                8,
                64,
                frontend.clone(),
                crate::scheduler::PolicyConfig {
                    checkpoint_extra_work_fraction: 1.0,
                    ..Default::default()
                },
                crate::scheduler::DiffusionPolicyConfig::default(),
                move |m| {
                    let cap = m.request_capacity();
                    Ok(ResponsesMockExec {
                        inner: MockOverlayExecutor {
                            manifest: m,
                            world_size,
                            next_fence: 1,
                            outstanding: VecDeque::new(),
                            slot_consumed: vec![0; cap],
                            slot_generated: vec![0; cap],
                            submitted_frames: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                            hold_frame: Arc::new(std::sync::atomic::AtomicBool::new(false)),
                            upload_log: Arc::new(Mutex::new(Vec::new())),
                            rank0_store: Arc::new(Mutex::new(HashMap::new())),
                        },
                        eos_token: eos_i64,
                    })
                },
            )
            .unwrap(),
        );

        let geometry = OverlayGeometry::discover(
            runtime.manifest_buffers(),
            runtime.world_size(),
            runtime.config().contract.vocabulary,
        )
        .unwrap();
        let overlays = Arc::new(OverlayManager::new(geometry, None, || Ok(None)).unwrap());
        let aliases = Arc::new(RwLock::new(models::ModelAliases::new(
            config.clone(),
            capabilities.clone(),
            Vec::new(),
            Vec::new(),
            None,
        )));
        let (shutdown_tx, _) = tokio::sync::watch::channel(false);
        let state = Arc::new(HttpState {
            first_response: Arc::new(super::super::latency::FirstResponseSamples::default()),
            log_to_stderr: false,
            runtime: super::super::ServingRuntime::Text {
                model: runtime.clone(),
                grammar: Some(grammar),
            },
            capabilities,
            frontend,
            images: None,
            frontend_slots: Arc::new(tokio::sync::Semaphore::new(2)),
            ingress_slots: Arc::new(tokio::sync::Semaphore::new(8)),
            control_slots: Arc::new(tokio::sync::Semaphore::new(16)),
            telemetry_slots: Arc::new(tokio::sync::Semaphore::new(16)),
            websockets: Arc::default(),
            max_body_bytes: 1024 * 1024,
            frontend_capacity: 2,
            ingress_capacity: 8,
            run: super::super::run_id(),
            ids: Default::default(),
            api_key: None,
            allowed_origins: Vec::new(),
            admin_api_key: Some(TEST_ADMIN_KEY.to_owned()),
            allow_unauthenticated_admin: false,
            owner_header: None,
            enable_grpc_continuations: false,
            videos: None,
            voice_store: None,
            responses: Arc::new(super::super::responses::ResponseStore::default()),
            continuations: Arc::new(super::super::continuations::ContinuationStore::default()),
            served_names: Vec::new(),
            thinking_token_budget: None,
            thinking_loop_guard: super::super::ThinkingLoopGuardMode::Off,
            alias_thinking_loop_guards: std::collections::BTreeMap::new(),
            context_hint: String::new(),
            capacity_hint: String::new(),
            response_model: config.model_id.clone(),
            aliases: aliases.clone(),
            overlays: overlays.clone(),
            observatory: super::super::observatory::ObservatoryState::empty(),
            started: Instant::now(),
            generated: Mutex::new(VecDeque::new()),
            accepting: Mutex::new(true),
            sleep_paused_admission: std::sync::atomic::AtomicBool::new(false),
            sleep_on_idle: None,
            sleep_on_idle_level: crate::execution::IdleSleepLevel::Level1,
            wake_on_request: false,
            last_activity_ms: std::sync::atomic::AtomicU64::new(0),
            shutdown_tx,
            admin_lock: Arc::new(tokio::sync::Mutex::new(())),
            in_flight_wake: Mutex::new(None),
            chat_prefixes: Mutex::new(super::super::http::ChatPrefixCache::default()),
            traces: Arc::new(super::super::traces::TraceStore::default()),
            streams: Arc::new(crate::stream::StreamManager::default()),
            qos: None,
        });

        let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = tcp.local_addr().unwrap();
        let listener = super::super::listener::HttpListener::new(tcp);
        let app = super::super::router(state.clone(), &[], 1024 * 1024)
            .merge(admin_router(state.clone()))
            .into_make_service_with_connect_info::<super::super::listener::PeerAddr>();
        let server_task = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        // 1. POST /v1/responses generate=false referencing unloaded slot 1 must fail closed (409).
        let unloaded_warmup = json!({
            "model": "test-ds41-base",
            "input": "hello warmup",
            "generate": false,
            "core_parameters": {"lora_slot": 1.0, "lora_scale": 1.0}
        })
        .to_string();
        let (status, body) = tokio::task::spawn_blocking(move || {
            http_request_raw(
                addr,
                "POST",
                "/v1/responses",
                Some("application/json"),
                unloaded_warmup.as_bytes(),
            )
        })
        .await
        .unwrap();
        assert_eq!(status, 409, "unloaded warmup must fail closed: {body}");

        // 2. Load Adapter A into slot 0 with dynamic alias "ds41-resp-a".
        let st_a = build_safetensors_bytes(&[
            ("layers.0.attn.linears.wq_a.lora_A.weight", "BF16", &[4, 16], &bf16_bytes(&vec![0.25; 4 * 16])),
            ("layers.0.attn.linears.wq_a.lora_B.weight", "BF16", &[8, 4], &bf16_bytes(&vec![0.5; 8 * 4])),
        ]);
        let post_a = json!({
            "name": "resp-a",
            "slot": 0,
            "scale": 1.0,
            "alias": "ds41-resp-a",
            "safetensors_base64": base64::engine::general_purpose::STANDARD.encode(&st_a),
        })
        .to_string();
        let (status, body) = tokio::task::spawn_blocking(move || {
            http_request_raw(
                addr,
                "POST",
                "/admin/loras",
                Some("application/json"),
                post_a.as_bytes(),
            )
        })
        .await
        .unwrap();
        assert_eq!(status, 201, "{body}");

        // 3. POST /v1/responses generate=false warmup on loaded Adapter A succeeds and releases lease.
        let long_prompt = "The quick brown fox jumps over the lazy dog repeatedly to exceed one sixty-four-token hash block. ".repeat(2);
        let warmup_a = json!({
            "model": "ds41-resp-a",
            "input": long_prompt,
            "generate": false,
            "store": true
        })
        .to_string();
        let (status, warmup_resp) = tokio::task::spawn_blocking(move || {
            http_request_raw(
                addr,
                "POST",
                "/v1/responses",
                Some("application/json"),
                warmup_a.as_bytes(),
            )
        })
        .await
        .unwrap();
        assert_eq!(status, 200, "{warmup_resp}");
        let warmup_id = warmup_resp["id"].as_str().unwrap().to_owned();
        assert_eq!(overlays.status_loras_json()["loras"][0]["active_requests"], 0);

        // 4. First generate=true follow-up populates Adapter A KV prefix checkpoint; second generate=true
        //    on Adapter A reuses the checkpointed prefix (`cached_tokens > 0`).
        let turn1_a = json!({
            "model": "ds41-resp-a",
            "previous_response_id": warmup_id,
            "input": "Continue.",
            "generate": true,
            "max_output_tokens": 1
        })
        .to_string();
        let (status, r1) = tokio::task::spawn_blocking(move || {
            http_request_raw(
                addr,
                "POST",
                "/v1/responses",
                Some("application/json"),
                turn1_a.as_bytes(),
            )
        })
        .await
        .unwrap();
        assert_eq!(status, 200, "{r1}");

        let turn2_a = json!({
            "model": "ds41-resp-a",
            "previous_response_id": warmup_id,
            "input": "Another follow-up.",
            "generate": true,
            "max_output_tokens": 1
        })
        .to_string();
        let (status, r2) = tokio::task::spawn_blocking(move || {
            http_request_raw(
                addr,
                "POST",
                "/v1/responses",
                Some("application/json"),
                turn2_a.as_bytes(),
            )
        })
        .await
        .unwrap();
        assert_eq!(status, 200, "{r2}");
        let cached_a = r2["usage"]["input_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap_or(0);
        assert!(cached_a >= 64, "expected Adapter A KV prefix reuse >= 64 tokens, got {r2}");

        // 5. Delete Adapter A -> retired alias "ds41-resp-a" MUST return 404 on /v1/chat/completions
        //    (never silently falling back to base model).
        let (status, del) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "DELETE", "/admin/loras/resp-a", None, b"")
        })
        .await
        .unwrap();
        assert_eq!(status, 200, "{del}");

        let retired_chat = json!({
            "model": "ds41-resp-a",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 1
        })
        .to_string();
        let (status, retired_resp) = tokio::task::spawn_blocking(move || {
            http_request_raw(
                addr,
                "POST",
                "/v1/chat/completions",
                Some("application/json"),
                retired_chat.as_bytes(),
            )
        })
        .await
        .unwrap();
        assert_eq!(status, 404, "retired dynamic alias must return 404: {retired_resp}");
        assert_eq!(retired_resp["error"]["code"], "model_not_found");

        // 6. Recycle slot 0 with Adapter B -> exact same prompt gets cached_tokens == 0 (KV isolated!).
        let st_b = build_safetensors_bytes(&[
            ("layers.0.attn.linears.wq_a.lora_A.weight", "BF16", &[4, 16], &bf16_bytes(&vec![-0.75; 4 * 16])),
            ("layers.0.attn.linears.wq_a.lora_B.weight", "BF16", &[8, 4], &bf16_bytes(&vec![0.25; 8 * 4])),
        ]);
        let post_b = json!({
            "name": "resp-b",
            "slot": 0,
            "scale": 1.0,
            "alias": "ds41-resp-b",
            "safetensors_base64": base64::engine::general_purpose::STANDARD.encode(&st_b),
        })
        .to_string();
        let (status, body) = tokio::task::spawn_blocking(move || {
            http_request_raw(
                addr,
                "POST",
                "/admin/loras",
                Some("application/json"),
                post_b.as_bytes(),
            )
        })
        .await
        .unwrap();
        assert_eq!(status, 201, "{body}");

        let warmup_b = json!({
            "model": "ds41-resp-b",
            "input": long_prompt,
            "generate": false,
            "store": true
        })
        .to_string();
        let (status, wb) = tokio::task::spawn_blocking(move || {
            http_request_raw(
                addr,
                "POST",
                "/v1/responses",
                Some("application/json"),
                warmup_b.as_bytes(),
            )
        })
        .await
        .unwrap();
        assert_eq!(status, 200, "{wb}");
        let warmup_b_id = wb["id"].as_str().unwrap().to_owned();

        let turn_b = json!({
            "model": "ds41-resp-b",
            "previous_response_id": warmup_b_id,
            "input": "Another follow-up.",
            "generate": true,
            "max_output_tokens": 1
        })
        .to_string();
        let (status, rb) = tokio::task::spawn_blocking(move || {
            http_request_raw(
                addr,
                "POST",
                "/v1/responses",
                Some("application/json"),
                turn_b.as_bytes(),
            )
        })
        .await
        .unwrap();
        assert_eq!(status, 200, "{rb}");
        let cached_b = rb["usage"]["input_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap_or(0);
        assert_eq!(
            cached_b, 0,
            "recycled slot Adapter B must not reuse Adapter A KV checkpoints: {rb}"
        );

        server_task.abort();
        let _ = server_task.await;
        let _ = runtime.close();
    }

    /// Build a full Lab Core v1 test server with multi-profile steering (`P=8`),
    /// hot MoE router bias (`P=8 x L=40 x E=384`), untrusted spans (`request_capacity x 64 x 2`),
    /// all 7 core parameters (`lora_slot`, `lora_scale`, `steering_scale`, `span_lora_slot`,
    /// `span_lora_scale`, `steer_profile`, `router_profile`), and an attached CPU Engram overlay.
    fn build_lab_v1_test_harness(
        world_size: usize,
        num_profiles: usize,
        router_layers: usize,
        router_experts: usize,
    ) -> (
        Arc<HttpState>,
        Arc<super::super::ModelRuntime>,
        Arc<Mutex<HashMap<String, Vec<u8>>>>,
        Arc<Mutex<Vec<(usize, Vec<Vec<OwnedUpload>>)>>>,
        Arc<std::sync::atomic::AtomicBool>,
        Arc<crate::engram::EngramOverlayHandle>,
    ) {
        use crate::frontend::{
            Asset, Frontend, FrontendAssets, FrontendSettings, PromptEncoder, TemplateEncoding,
            TokenizerSettings,
        };
        use crate::model::contract::{CoreParameter, CoreParameterRange};

        let (mut config, mut manifest, _) = test_overlay_model_and_manifest(world_size);

        // ByteLevel tokenizer so GrammarCompiler + /v1/chat/completions run end-to-end.
        let tok_dir = std::env::temp_dir().join(format!(
            "flare-lab-v1-tok-{}-{}-{}",
            std::process::id(),
            super::super::run_id(),
            num_profiles
        ));
        std::fs::create_dir_all(&tok_dir).unwrap();
        let mut alphabet: Vec<_> = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet()
            .into_iter()
            .collect();
        alphabet.sort_unstable();
        let vocabulary: tokenizers::models::bpe::Vocab = alphabet
            .into_iter()
            .enumerate()
            .map(|(id, ch)| (ch.to_string(), id as u32))
            .collect();
        let mut tokenizer = tokenizers::Tokenizer::new(
            tokenizers::models::bpe::BPE::builder()
                .vocab_and_merges(vocabulary, vec![])
                .build()
                .unwrap(),
        );
        tokenizer.with_pre_tokenizer(Some(
            tokenizers::pre_tokenizers::byte_level::ByteLevel::new(false, true, false),
        ));
        tokenizer.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
        tokenizer
            .add_special_tokens(
                ["<|im_start|>", "<|im_end|>"].map(|s| tokenizers::AddedToken::from(s, true)),
            )
            .unwrap();
        let eos = tokenizer.token_to_id("<|im_end|>").unwrap();
        let vocab_size = tokenizer.get_vocab_size(true);
        let tok_raw = tokenizer.to_string(false).unwrap().into_bytes();
        let tpl_raw = b"{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% mark %}{% endfor %}<|im_start|>assistant\n";
        let tok_path = tok_dir.join("tokenizer.json");
        let tpl_path = tok_dir.join("chat_template.jinja");
        std::fs::write(&tok_path, &tok_raw).unwrap();
        std::fs::write(&tpl_path, tpl_raw).unwrap();
        let frontend = Arc::new(
            Frontend::load_with_settings(
                FrontendAssets {
                    tokenizer: Asset {
                        path: tok_path,
                        sha256: format!("{:x}", Sha256::digest(&tok_raw)),
                        range: None,
                    },
                    tokens: TokenizerSettings::default(),
                    chat_template: Some(Asset {
                        path: tpl_path,
                        sha256: format!("{:x}", Sha256::digest(tpl_raw)),
                        range: None,
                    }),
                },
                serde_json::Map::new(),
                &FrontendSettings {
                    prompt_encoder: PromptEncoder::Jinja,
                    image_placeholder_token_id: None,
                    tokenizer: TokenizerSettings::default(),
                    eos_token_ids: vec![eos],
                    template_encoding: TemplateEncoding::default(),
                    image: None,
                    video: None,
                },
            )
            .unwrap(),
        );
        let _ = std::fs::remove_dir_all(&tok_dir);
        config.contract.vocabulary = vocab_size;
        config.contract.input_vocabulary = vocab_size;
        config.eos_token_ids = vec![eos];
        for graph in &mut config.contract.graphs {
            graph.inputs.retain(|b| {
                !matches!(
                    b.source,
                    crate::model::contract::ValueSource::ImageFeatureIndex
                        | crate::model::contract::ValueSource::ImageFeatureSlot
                )
            });
        }
        let extra_params = [
            ("span_lora_slot", -1.0_f32, -1.0_f32, 3.0_f32),
            ("span_lora_scale", 0.0_f32, -4.0_f32, 4.0_f32),
            (
                "steer_profile",
                0.0_f32,
                -1.0_f32,
                (num_profiles.saturating_sub(1)) as f32,
            ),
            (
                "router_profile",
                -1.0_f32,
                -1.0_f32,
                (num_profiles.saturating_sub(1)) as f32,
            ),
        ];
        for (name, def, min, max) in extra_params {
            config.contract.core_parameters.push(CoreParameter {
                name: name.into(),
                default_value: def,
                range: Some(CoreParameterRange { min, max }),
            });
        }
        for graph in &mut config.contract.graphs {
            if matches!(
                graph.kind,
                crate::model::contract::GraphOperation::Prefill
                    | crate::model::contract::GraphOperation::TerminalPrefill
                    | crate::model::contract::GraphOperation::ScoredPrefill
                    | crate::model::contract::GraphOperation::Resume
                    | crate::model::contract::GraphOperation::Decode
                    | crate::model::contract::GraphOperation::Speculative
                    | crate::model::contract::GraphOperation::Mixed
            ) {
                for (buf, param) in [
                    ("request_span_lora_slot", "span_lora_slot"),
                    ("request_span_lora_scale", "span_lora_scale"),
                    ("request_steer_profile", "steer_profile"),
                    ("request_router_profile", "router_profile"),
                ] {
                    let mut binding = crate::model::testing::binding(
                        buf,
                        crate::model::contract::ValueSource::CoreParameter,
                        crate::model::contract::InputIndexing::RequestRow,
                        0,
                        0,
                    );
                    binding.parameter = param.into();
                    graph.inputs.push(binding);
                }
            }
        }
        // Rebuild manifest so the 4 new request_* core-parameter input buffers are registered
        // alongside the existing overlay buffers.
        let preserved_overlay_bufs: Vec<BufferDescriptor> = manifest
            .buffers
            .iter()
            .filter(|b| {
                b.name.starts_with("lora_")
                    || b.name.starts_with("obs_lexotomy_")
            })
            .cloned()
            .collect();
        manifest = crate::model::testing::manifest(&config);
        for (i, graph) in manifest.graphs.iter_mut().enumerate() {
            graph.handle = i + 1;
            graph.estimated_duration_ns = match graph.kind {
                crate::execution::GraphKind::Snapshot | crate::execution::GraphKind::Restore => 10,
                _ => 10_000,
            };
        }
        let hidden = 16usize;
        let steer_layers = 4usize;
        let req_cap = config.limits.request_capacity();
        let mut next_addr = manifest
            .buffers
            .iter()
            .map(|b| b.address + b.nbytes)
            .max()
            .unwrap_or(0x20_0000)
            .next_multiple_of(4096);
        for mut b in preserved_overlay_bufs {
            b.address = next_addr;
            next_addr = (next_addr + b.nbytes.max(64)).next_multiple_of(64);
            manifest.buffers.push(b);
        }
        let mut add_buf = |name: &str, dtype: Dtype, shape: Vec<usize>| {
            let b = make_buffer(name, dtype, shape, next_addr);
            next_addr = (next_addr + b.nbytes.max(64)).next_multiple_of(64);
            manifest.buffers.push(b);
        };
        if num_profiles == 1 {
            add_buf("obs_steer_flags", Dtype::Int32, vec![2]);
            add_buf("obs_steer_ablate_dirs", Dtype::Float32, vec![16, hidden]);
            add_buf("obs_steer_ablate_meta", Dtype::Int32, vec![16, 4]);
            add_buf("obs_steer_ablate_betas", Dtype::Float32, vec![16, 4]);
            add_buf("obs_steer_add_mask", Dtype::Int32, vec![steer_layers]);
            add_buf("obs_steer_add_plain", Dtype::Float32, vec![steer_layers, 4, hidden]);
            add_buf("obs_steer_add_rms", Dtype::Float32, vec![steer_layers, 4, hidden]);
        } else {
            add_buf("obs_steer_global_active", Dtype::Int32, vec![1]);
            add_buf("obs_steer_flags", Dtype::Int32, vec![num_profiles, 2]);
            add_buf(
                "obs_steer_ablate_dirs",
                Dtype::Float32,
                vec![num_profiles, 16, hidden],
            );
            add_buf(
                "obs_steer_ablate_meta",
                Dtype::Int32,
                vec![num_profiles, 16, 4],
            );
            add_buf(
                "obs_steer_ablate_betas",
                Dtype::Float32,
                vec![num_profiles, 16, 4],
            );
            add_buf(
                "obs_steer_add_mask",
                Dtype::Int32,
                vec![num_profiles, steer_layers],
            );
            add_buf(
                "obs_steer_add_plain",
                Dtype::Float32,
                vec![num_profiles, steer_layers, 4, hidden],
            );
            add_buf(
                "obs_steer_add_rms",
                Dtype::Float32,
                vec![num_profiles, steer_layers, 4, hidden],
            );
        }
        add_buf("obs_router_bias_enable", Dtype::Int32, vec![1]);
        add_buf(
            "obs_router_bias_active",
            Dtype::Int32,
            vec![num_profiles, router_layers],
        );
        add_buf(
            "obs_router_bias_table",
            Dtype::Bfloat16,
            vec![num_profiles, router_layers, router_experts],
        );
        add_buf("obs_untrusted_active", Dtype::Int32, vec![1]);
        add_buf("obs_untrusted_span_counts", Dtype::Int32, vec![req_cap]);
        add_buf(
            "obs_untrusted_spans",
            Dtype::Int32,
            vec![req_cap, MAX_UNTRUSTED_SPANS, 2],
        );

        let capabilities = Arc::new(
            crate::model::CoreCapabilities::from_contract(&config.contract, &manifest).unwrap(),
        );
        let submitted_frames = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let hold_frame = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let upload_log = Arc::new(Mutex::new(Vec::new()));
        let rank0_store = Arc::new(Mutex::new(HashMap::new()));
        let exec_submitted = Arc::clone(&submitted_frames);
        let exec_hold = Arc::clone(&hold_frame);
        let exec_uploads = Arc::clone(&upload_log);
        let exec_store = Arc::clone(&rank0_store);
        struct LabMockExec {
            inner: MockOverlayExecutor,
            eos_token: i64,
        }
        impl super::super::runtime::RuntimeExecutor for LabMockExec {
            fn manifest(&self) -> &crate::execution::ExecutionManifest {
                self.inner.manifest()
            }
            fn can_submit_step(&self, g: usize, req_empty: bool, blocks: bool) -> bool {
                self.inner.can_submit_step(g, req_empty, blocks)
            }
            fn next_fence(&self) -> Result<crate::cache::Fence> {
                self.inner.next_fence()
            }
            fn submit_step(
                &mut self,
                graph: usize,
                uploads: &[crate::execution::Upload<'_>],
                req_empty: bool,
                blocks: bool,
            ) -> Result<Option<crate::cache::Fence>> {
                let fence = self.inner.submit_step(graph, uploads, req_empty, blocks)?;
                if fence.is_some()
                    && let Some((_, _, records)) = self.inner.outstanding.back_mut()
                {
                    for rec in records.iter_mut() {
                        if rec.token_id == 2 {
                            rec.token_id = self.eos_token;
                            rec.status = 2;
                        }
                    }
                }
                Ok(fence)
            }
            fn submit_step_with_sideband(
                &mut self,
                graph: usize,
                uploads: &[crate::execution::Upload<'_>],
                req_empty: bool,
                blocks: bool,
                sideband: crate::execution::StepSideband,
            ) -> Result<Option<crate::cache::Fence>> {
                let fence = self.inner.submit_step_with_sideband(
                    graph,
                    uploads,
                    req_empty,
                    blocks,
                    sideband,
                )?;
                if fence.is_some()
                    && let Some((_, _, records)) = self.inner.outstanding.back_mut()
                {
                    for rec in records.iter_mut() {
                        if rec.token_id == 2 {
                            rec.token_id = self.eos_token;
                            rec.status = 2;
                        }
                    }
                }
                Ok(fence)
            }
            fn poll(&mut self) -> Result<Option<crate::execution::FrameCompletion>> {
                self.inner.poll()
            }
            fn park(&self) -> bool {
                self.inner.park()
            }
            fn outstanding(&self) -> usize {
                self.inner.outstanding()
            }
            fn has_copy_gate(&self) -> bool {
                false
            }
            fn set_offload_background_urgent(&self, _: bool) {}
            fn world_size(&self) -> usize {
                self.inner.world_size()
            }
            fn upload_rank_buffers(&mut self, per_rank: Vec<Vec<OwnedUpload>>) -> Result<()> {
                self.inner.upload_rank_buffers(per_rank)
            }
            fn read_rank0_buffer(&mut self, b: &str, o: usize, n: usize) -> Result<Vec<u8>> {
                self.inner.read_rank0_buffer(b, o, n)
            }
            fn close(&mut self) -> crate::Shutdown {
                self.inner.close()
            }
        }

        let eos_i64 = eos as i64;
        let runtime = Arc::new(
            super::super::ModelRuntime::start_with_executor(
                manifest,
                config.clone(),
                16,
                128,
                frontend.clone(),
                crate::scheduler::PolicyConfig {
                    checkpoint_extra_work_fraction: 1.0,
                    ..Default::default()
                },
                crate::scheduler::DiffusionPolicyConfig::default(),
                move |m| {
                    let cap = m.request_capacity();
                    Ok(LabMockExec {
                        inner: MockOverlayExecutor {
                            manifest: m,
                            world_size,
                            next_fence: 1,
                            outstanding: VecDeque::new(),
                            slot_consumed: vec![0; cap],
                            slot_generated: vec![0; cap],
                            submitted_frames: exec_submitted,
                            hold_frame: exec_hold,
                            upload_log: exec_uploads,
                            rank0_store: exec_store,
                        },
                        eos_token: eos_i64,
                    })
                },
            )
            .unwrap(),
        );
        let grammar = Arc::new(
            crate::grammar::GrammarCompiler::new(
                frontend.tokenizer(),
                config.contract.vocabulary,
                &config.eos_token_ids,
                &[],
            )
            .unwrap(),
        );

        let engram_handle = Arc::new(crate::engram::EngramOverlayHandle::new());
        let mut geometry = OverlayGeometry::discover(
            runtime.manifest_buffers(),
            runtime.world_size(),
            runtime.config().contract.vocabulary,
        )
        .unwrap();
        geometry.engram = Some(EngramOverlayGeometry {
            tables: vec![
                EngramTableSummary {
                    layer: 1,
                    heads: 8,
                    head_dim: 16,
                    rows: 1024,
                    encoding: "fp8_e4m3_e8m0",
                    global_heads: Vec::new(),
                    head_bounds: Vec::new(),
                },
                EngramTableSummary {
                    layer: 15,
                    heads: 8,
                    head_dim: 16,
                    rows: 1024,
                    encoding: "bf16",
                    global_heads: Vec::new(),
                    head_bounds: Vec::new(),
                },
            ],
        });
        let overlays = Arc::new(
            OverlayManager::new_with_engram(
                geometry,
                None,
                vec![Arc::clone(&engram_handle)],
                || Ok(None),
            )
            .unwrap(),
        );
        let aliases = Arc::new(RwLock::new(models::ModelAliases::new(
            config.clone(),
            capabilities.clone(),
            Vec::new(),
            Vec::new(),
            None,
        )));
        let (shutdown_tx, _) = tokio::sync::watch::channel(false);
        let state = Arc::new(HttpState {
            first_response: Arc::new(super::super::latency::FirstResponseSamples::default()),
            log_to_stderr: false,
            runtime: super::super::ServingRuntime::Text {
                model: runtime.clone(),
                grammar: Some(grammar),
            },
            capabilities,
            frontend,
            images: None,
            frontend_slots: Arc::new(tokio::sync::Semaphore::new(2)),
            ingress_slots: Arc::new(tokio::sync::Semaphore::new(8)),
            control_slots: Arc::new(tokio::sync::Semaphore::new(16)),
            telemetry_slots: Arc::new(tokio::sync::Semaphore::new(16)),
            websockets: Arc::default(),
            max_body_bytes: 2 * 1024 * 1024,
            frontend_capacity: 2,
            ingress_capacity: 8,
            run: super::super::run_id(),
            ids: Default::default(),
            api_key: None,
            allowed_origins: Vec::new(),
            admin_api_key: Some(TEST_ADMIN_KEY.to_owned()),
            allow_unauthenticated_admin: false,
            owner_header: None,
            enable_grpc_continuations: false,
            videos: None,
            voice_store: None,
            responses: Arc::new(super::super::responses::ResponseStore::default()),
            continuations: Arc::new(super::super::continuations::ContinuationStore::default()),
            served_names: Vec::new(),
            thinking_token_budget: None,
            thinking_loop_guard: super::super::ThinkingLoopGuardMode::Off,
            alias_thinking_loop_guards: std::collections::BTreeMap::new(),
            context_hint: String::new(),
            capacity_hint: String::new(),
            response_model: config.model_id.clone(),
            aliases,
            overlays,
            observatory: super::super::observatory::ObservatoryState::empty(),
            started: Instant::now(),
            generated: Mutex::new(VecDeque::new()),
            accepting: Mutex::new(true),
            sleep_paused_admission: std::sync::atomic::AtomicBool::new(false),
            sleep_on_idle: None,
            sleep_on_idle_level: crate::execution::IdleSleepLevel::Level1,
            wake_on_request: false,
            last_activity_ms: std::sync::atomic::AtomicU64::new(0),
            shutdown_tx,
            admin_lock: Arc::new(tokio::sync::Mutex::new(())),
            in_flight_wake: Mutex::new(None),
            chat_prefixes: Mutex::new(super::super::http::ChatPrefixCache::default()),
            traces: Arc::new(super::super::traces::TraceStore::default()),
            streams: Arc::new(crate::stream::StreamManager::default()),
            qos: None,
        });
        (state, runtime, rank0_store, upload_log, hold_frame, engram_handle)
    }

    fn read_store_i32s(store: &Mutex<HashMap<String, Vec<u8>>>, name: &str) -> Vec<i32> {
        let guard = store.lock().unwrap();
        let Some(bytes) = guard.get(name) else {
            return Vec::new();
        };
        bytes
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    #[tokio::test]
    async fn multi_profile_steering_p1_compat_p8_flags_digests_and_global_active() {
        // --- Part A: P=1 backward compatibility + bitmask encoding ---
        {
            let (state, runtime, rank0_store, _, _, _) = build_lab_v1_test_harness(1, 1, 4, 16);
            let geom = state.overlays.steering_geometry().unwrap();
            assert_eq!(geom.num_profiles, 1);
            assert!(!geom.has_global_active);

            let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = tcp.local_addr().unwrap();
            let listener = super::super::listener::HttpListener::new(tcp);
            let app = admin_router(state.clone())
                .into_make_service_with_connect_info::<super::super::listener::PeerAddr>();
            let task = tokio::spawn(async move {
                let _ = axum::serve(listener, app).await;
            });

            // Legacy payload without `"profile"`, with untrusted_only/trusted_only bits.
            let body = json!({
                "ablations": [
                    {
                        "direction": vec![1.0_f32; 16],
                        "layer_start": 0,
                        "layer_end": 1,
                        "stream_mask": 15,
                        "positive_only": true,
                        "untrusted_only": true,
                        "betas": [1.0, 1.0, 1.0, 1.0],
                    },
                    {
                        "direction": vec![1.0_f32; 16],
                        "layer_start": 2,
                        "layer_end": 3,
                        "stream_mask": 3,
                        "positive_only": false,
                        "trusted_only": true,
                        "betas": [0.5, 0.5, 0.0, 0.0],
                    }
                ],
                "additives": [
                    {"layer": 1, "mode": "plain", "stream": 0, "vector": vec![1.0_f32; 16], "untrusted_only": true},
                    {"layer": 1, "mode": "rms_matched", "stream": 1, "vector": vec![1.0_f32; 16], "untrusted_only": false},
                    {"layer": 2, "mode": "rms_matched", "stream": 0, "vector": vec![1.0_f32; 16], "untrusted_only": true},
                ]
            })
            .to_string();
            let (status, resp) = tokio::task::spawn_blocking(move || {
                http_request_raw(addr, "POST", "/admin/steering", Some("application/json"), body.as_bytes())
            })
            .await
            .unwrap();
            assert_eq!(status, 200, "{resp}");
            assert_eq!(resp["active"], true);
            assert_eq!(resp["num_profiles"], 1);
            assert_eq!(resp["num_ablate"], 2);
            assert_eq!(resp["any_additive"], true);

            let meta = read_store_i32s(&rank0_store, "obs_steer_ablate_meta");
            assert_eq!(meta[3], 0b011, "positive_only|untrusted_only == 3");
            assert_eq!(meta[4 + 3], 0b100, "trusted_only == 4");
            let add_mask = read_store_i32s(&rank0_store, "obs_steer_add_mask");
            assert_eq!(add_mask[0], 0);
            assert_eq!(add_mask[1], 0b0111, "plain + rms + plain_untrusted_only == 7");
            assert_eq!(add_mask[2], 0b1010, "rms + rms_untrusted_only == 10");

            // DELETE /admin/steering resets flags to [0, 0].
            let (status, del) = tokio::task::spawn_blocking(move || {
                http_request_raw(addr, "DELETE", "/admin/steering", None, b"")
            })
            .await
            .unwrap();
            assert_eq!(status, 200, "{del}");
            assert_eq!(del["active"], false);
            assert_eq!(read_store_i32s(&rank0_store, "obs_steer_flags"), vec![0, 0]);

            task.abort();
            let _ = task.await;
            let _ = runtime.close();
        }

        // --- Part B: P=8 multi-profile steering + global active + per-profile digest isolation ---
        let (state, runtime, rank0_store, _, _, _) = build_lab_v1_test_harness(2, 8, 4, 16);
        let geom = state.overlays.steering_geometry().unwrap();
        assert_eq!(geom.num_profiles, 8);
        assert!(geom.has_global_active);

        let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = tcp.local_addr().unwrap();
        let listener = super::super::listener::HttpListener::new(tcp);
        let app = admin_router(state.clone())
            .into_make_service_with_connect_info::<super::super::listener::PeerAddr>();
        let task = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        // Mutual exclusion & conflict checks fail closed with 400.
        let bad_mutex = json!({
            "profile": 2,
            "ablations": [{
                "direction": vec![1.0_f32; 16],
                "layer_start": 0, "layer_end": 1, "stream_mask": 15,
                "untrusted_only": true, "trusted_only": true,
                "betas": [1.0, 1.0, 1.0, 1.0]
            }]
        })
        .to_string();
        let (status, _) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "POST", "/admin/steering", Some("application/json"), bad_mutex.as_bytes())
        })
        .await
        .unwrap();
        assert_eq!(status, 400, "untrusted_only + trusted_only must fail closed");

        let bad_scope_conflict = json!({
            "profile": 2,
            "additives": [
                {"layer": 0, "mode": "plain", "stream": 0, "vector": vec![1.0_f32; 16], "untrusted_only": true},
                {"layer": 0, "mode": "plain", "stream": 1, "vector": vec![1.0_f32; 16], "untrusted_only": false}
            ]
        })
        .to_string();
        let (status, _) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "POST", "/admin/steering", Some("application/json"), bad_scope_conflict.as_bytes())
        })
        .await
        .unwrap();
        assert_eq!(status, 400, "conflicting additive scopes on same layer+mode must fail closed");

        // Program profile 2 via URL `/admin/steering/2` and profile 5 via JSON `"profile": 5`.
        let p2_body = json!({
            "ablations": [{
                "direction": vec![1.0_f32; 16],
                "layer_start": 0, "layer_end": 2, "stream_mask": 15,
                "positive_only": false, "untrusted_only": true,
                "betas": [0.8, 0.8, 0.8, 0.8]
            }],
            "additives": [
                {"layer": 3, "mode": "plain", "stream": 2, "vector": vec![0.5_f32; 16], "untrusted_only": true}
            ]
        })
        .to_string();
        let (status, p2_resp) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "POST", "/admin/steering/2", Some("application/json"), p2_body.as_bytes())
        })
        .await
        .unwrap();
        assert_eq!(status, 200, "{p2_resp}");
        assert_eq!(p2_resp["global_active"], true);
        assert_eq!(read_store_i32s(&rank0_store, "obs_steer_global_active"), vec![1]);

        let p5_body = json!({
            "profile": 5,
            "additives": [
                {"layer": 1, "mode": "rms_matched", "stream": 0, "vector": vec![-1.0_f32; 16], "untrusted_only": false}
            ]
        })
        .to_string();
        let (status, p5_resp) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "POST", "/admin/steering", Some("application/json"), p5_body.as_bytes())
        })
        .await
        .unwrap();
        assert_eq!(status, 200, "{p5_resp}");
        assert_eq!(read_store_i32s(&rank0_store, "obs_steer_global_active"), vec![1]);

        // Verify exact profile offsets in rank0 device buffers without cross-clobbering.
        let flags = read_store_i32s(&rank0_store, "obs_steer_flags");
        assert_eq!(&flags[2 * 2..2 * 2 + 2], &[1, 1], "profile 2 flags");
        assert_eq!(&flags[5 * 2..5 * 2 + 2], &[0, 1], "profile 5 flags");
        assert_eq!(&flags[0..2], &[0, 0], "profile 0 untouched");
        let meta = read_store_i32s(&rank0_store, "obs_steer_ablate_meta");
        assert_eq!(meta[(2 * 16) * 4 + 3], 0b010, "profile 2 ablation[0] untrusted_only bit");
        let add_mask = read_store_i32s(&rank0_store, "obs_steer_add_mask");
        assert_eq!(add_mask[2 * 4 + 3], 0b0101, "profile 2 layer 3 plain + untrusted_only");
        assert_eq!(add_mask[5 * 4 + 1], 0b0010, "profile 5 layer 1 rms_matched");

        // Verify per-profile SHA-256 digest isolation in acquire_request_binding.
        let cfg = runtime.config();
        let bind_profile = |p: f32| {
            let mut cp = CoreParameters::new();
            cp.insert("steer_profile".into(), p);
            let resolved = cfg.contract.resolve_core_parameters(&cp).unwrap();
            state.overlays.acquire_request_binding(cfg, &resolved, &[]).unwrap().0
        };
        let d_off = bind_profile(-1.0);
        let d_p0 = bind_profile(0.0);
        let d_p2 = bind_profile(2.0);
        let d_p5 = bind_profile(5.0);
        assert!(d_off.dynamic_steering_digest.is_none());
        assert!(d_p0.dynamic_steering_digest.is_none());
        assert!(d_p2.dynamic_steering_digest.is_some());
        assert!(d_p5.dynamic_steering_digest.is_some());
        assert_ne!(d_p2.dynamic_steering_digest, d_p5.dynamic_steering_digest);

        // DELETE /admin/steering/2 keeps global_active=1 (profile 5 still active).
        let (status, d2) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "DELETE", "/admin/steering/2", None, b"")
        })
        .await
        .unwrap();
        assert_eq!(status, 200, "{d2}");
        assert_eq!(d2["global_active"], true);
        assert_eq!(read_store_i32s(&rank0_store, "obs_steer_global_active"), vec![1]);
        assert!(bind_profile(2.0).dynamic_steering_digest.is_none());
        assert!(bind_profile(5.0).dynamic_steering_digest.is_some());

        // DELETE /admin/steering/5 resets global_active -> 0!
        let (status, d5) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "DELETE", "/admin/steering/5", None, b"")
        })
        .await
        .unwrap();
        assert_eq!(status, 200, "{d5}");
        assert_eq!(d5["global_active"], false);
        assert_eq!(read_store_i32s(&rank0_store, "obs_steer_global_active"), vec![0]);

        task.abort();
        let _ = task.await;
        let _ = runtime.close();
    }

    #[tokio::test]
    async fn router_bias_p8_l40_e384_bf16_validation_digests_and_clear() {
        let (state, runtime, rank0_store, upload_log, _, _) =
            build_lab_v1_test_harness(2, 8, 40, 384);
        let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = tcp.local_addr().unwrap();
        let listener = super::super::listener::HttpListener::new(tcp);
        let app = admin_router(state.clone())
            .into_make_service_with_connect_info::<super::super::listener::PeerAddr>();
        let task = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        // Initial GET reports full [8, 40, 384] geometry and inactive state.
        let (status, info) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "GET", "/admin/router_bias", None, b"")
        })
        .await
        .unwrap();
        assert_eq!(status, 200, "{info}");
        assert_eq!(info["supported"], true);
        assert_eq!(info["enabled"], false);
        assert_eq!(info["num_profiles"], 8);
        assert_eq!(info["num_layers"], 40);
        assert_eq!(info["num_experts"], 384);

        // Program profile 1: sparse layer 7 + dense layer 39 (incl. round-to-nearest-even BF16).
        let mut dense_l39 = vec![0.0_f64; 384];
        dense_l39[0] = f64::from(f32::from_bits(0x3F80_8000)); // tie-even -> 0x3F80 (1.0)
        dense_l39[1] = f64::from(f32::from_bits(0x3F81_8000)); // tie-odd  -> 0x3F82
        dense_l39[383] = -3.75;
        let p1_body = json!({
            "profile": 1,
            "layers": [
                {"layer": 7, "biases": [[3, 1.5], [383, -2.25]]},
                {"layer": 39, "biases": dense_l39}
            ]
        })
        .to_string();
        let (status, r1) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "POST", "/admin/router_bias", Some("application/json"), p1_body.as_bytes())
        })
        .await
        .unwrap();
        assert_eq!(status, 200, "{r1}");
        assert_eq!(r1["enabled"], true);
        assert_eq!(read_store_i32s(&rank0_store, "obs_router_bias_enable"), vec![1]);

        // Verify multi-rank replication (world_size=2).
        {
            let log = upload_log.lock().unwrap();
            let last = log.last().unwrap();
            assert_eq!(last.1.len(), 2, "must upload to all ranks");
            assert_eq!(last.1[0].len(), last.1[1].len());
        }

        // Verify exact BF16 byte offsets in obs_router_bias_table & active flags.
        let active_arr = read_store_i32s(&rank0_store, "obs_router_bias_active");
        assert_eq!(active_arr[1 * 40 + 7], 1);
        assert_eq!(active_arr[1 * 40 + 39], 1);
        assert_eq!(active_arr[1 * 40 + 0], 0);
        assert_eq!(active_arr[0 * 40 + 7], 0);
        {
            let store = rank0_store.lock().unwrap();
            let tbl = store.get("obs_router_bias_table").unwrap();
            let read_bf16 = |p: usize, l: usize, e: usize| -> u16 {
                let off = ((p * 40 + l) * 384 + e) * 2;
                u16::from_le_bytes([tbl[off], tbl[off + 1]])
            };
            assert_eq!(read_bf16(1, 7, 3), f32_to_bf16_bits(1.5).unwrap());
            assert_eq!(read_bf16(1, 7, 383), f32_to_bf16_bits(-2.25).unwrap());
            assert_eq!(read_bf16(1, 7, 4), 0);
            assert_eq!(read_bf16(1, 39, 0), 0x3F80);
            assert_eq!(read_bf16(1, 39, 1), 0x3F82);
            assert_eq!(read_bf16(1, 39, 383), f32_to_bf16_bits(-3.75).unwrap());
        }

        // Program profile 6 via `/admin/router_bias/6` and verify distinct per-profile digests.
        let p6_body = json!({"layers": [{"layer": 0, "biases": [[0, 0.5]]}]}).to_string();
        let (status, _) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "POST", "/admin/router_bias/6", Some("application/json"), p6_body.as_bytes())
        })
        .await
        .unwrap();
        assert_eq!(status, 200);

        let cfg = runtime.config();
        let bind_rp = |p: f32| {
            let mut cp = CoreParameters::new();
            cp.insert("router_profile".into(), p);
            let resolved = cfg.contract.resolve_core_parameters(&cp).unwrap();
            state.overlays.acquire_request_binding(cfg, &resolved, &[]).unwrap().0
        };
        assert!(bind_rp(-1.0).router_bias_digest.is_none());
        assert!(bind_rp(0.0).router_bias_digest.is_none());
        let d1 = bind_rp(1.0).router_bias_digest.unwrap();
        let d6 = bind_rp(6.0).router_bias_digest.unwrap();
        assert_ne!(d1, d6);

        // Validation rejections: OOB profile, OOB layer, OOB expert, wrong dense length, duplicate expert, overflow/non-finite.
        for bad in [
            json!({"profile": 8, "layers": [{"layer": 0, "biases": [[0, 1.0]]}]}).to_string(),
            json!({"profile": 0, "layers": [{"layer": 40, "biases": [[0, 1.0]]}]}).to_string(),
            json!({"profile": 0, "layers": [{"layer": 0, "biases": [[384, 1.0]]}]}).to_string(),
            json!({"profile": 0, "layers": [{"layer": 0, "biases": vec![0.0_f32; 383]}]}).to_string(),
            json!({"profile": 0, "layers": [{"layer": 0, "biases": [[5, 1.0], [5, 2.0]]}]}).to_string(),
            json!({"profile": 0, "layers": [{"layer": 0, "biases": [[5, 1e39_f64]]}]}).to_string(),
        ] {
            let (status, _) = tokio::task::spawn_blocking(move || {
                http_request_raw(addr, "POST", "/admin/router_bias", Some("application/json"), bad.as_bytes())
            })
            .await
            .unwrap();
            assert_eq!(status, 400, "invalid router_bias payload must be rejected");
        }

        // DELETE /admin/router_bias/1 keeps enable=[1] (profile 6 active); DELETE /6 resets to [0].
        let (status, del1) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "DELETE", "/admin/router_bias/1", None, b"")
        })
        .await
        .unwrap();
        assert_eq!(status, 200, "{del1}");
        assert_eq!(del1["enabled"], true);
        assert_eq!(read_store_i32s(&rank0_store, "obs_router_bias_enable"), vec![1]);
        assert!(bind_rp(1.0).router_bias_digest.is_none());

        let (status, del6) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "DELETE", "/admin/router_bias/6", None, b"")
        })
        .await
        .unwrap();
        assert_eq!(status, 200, "{del6}");
        assert_eq!(del6["enabled"], false);
        assert_eq!(read_store_i32s(&rank0_store, "obs_router_bias_enable"), vec![0]);

        // Re-arm and test DELETE /admin/router_bias (clear all).
        let rearm = json!({"profile": 3, "layers": [{"layer": 2, "biases": [[10, 1.25]]}]}).to_string();
        let (status, _) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "POST", "/admin/router_bias", Some("application/json"), rearm.as_bytes())
        })
        .await
        .unwrap();
        assert_eq!(status, 200);
        assert_eq!(read_store_i32s(&rank0_store, "obs_router_bias_enable"), vec![1]);

        let (status, del_all) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "DELETE", "/admin/router_bias", None, b"")
        })
        .await
        .unwrap();
        assert_eq!(status, 200, "{del_all}");
        assert_eq!(del_all["enabled"], false);
        assert_eq!(read_store_i32s(&rank0_store, "obs_router_bias_enable"), vec![0]);

        task.abort();
        let _ = task.await;
        let _ = runtime.close();
    }

    #[tokio::test]
    async fn untrusted_spans_lifecycle_anti_spoofing_and_prefix_isolation() {
        // 1. Canonicalization & validation rules.
        assert_eq!(
            canonicalize_untrusted_spans(&[[20, 30], [5, 10], [10, 15], [12, 18]]).unwrap(),
            vec![[5, 18], [20, 30]]
        );
        assert_eq!(
            untrusted_spans_digest(&[[20, 30], [5, 10]]),
            untrusted_spans_digest(&[[5, 10], [20, 30]])
        );
        assert!(canonicalize_untrusted_spans(&[[5, 5]]).is_err());
        assert!(canonicalize_untrusted_spans(&[[10, 5]]).is_err());
        let too_many: Vec<[u32; 2]> = (0..65).map(|i| [i * 3, i * 3 + 1]).collect();
        assert!(canonicalize_untrusted_spans(&too_many).is_err());

        // 2. Real ModelRuntime row upload/clear lifecycle + obs_untrusted_active 0->1->0 (normal & abort).
        let (state, runtime, rank0_store, upload_log, hold_frame, _) =
            build_lab_v1_test_harness(1, 8, 4, 16);

        // Stock request with empty spans triggers ZERO obs_untrusted_* uploads (0-ULP zero tax).
        let make_runtime_prompt = |tokens: Vec<u32>, spans: Vec<[u32; 2]>, cp: CoreParameters| {
            let resolved = runtime.config().contract.resolve_core_parameters(&cp).unwrap();
            let (digest, lease) = state
                .overlays
                .acquire_request_binding(runtime.config(), &resolved, &spans)
                .unwrap();
            let n = tokens.len();
            super::super::Prompt {
                tokens,
                prediction_tokens: Vec::new(),
                message_boundaries: Vec::new(),
                data: crate::model::PromptData {
                    positions: (0..n).map(|i| [i as i64; 3]).collect(),
                    vision_token_indices: vec![-1; n],
                    ..Default::default()
                },
                conditioned_inputs: Vec::new(),
                conditioning: Vec::new(),
                sampling: crate::model::SamplingParameters::default(),
                core_parameters: resolved,
                max_new_tokens: 1,
                reasoning_cut: None,
                thinking_loop_guard: super::super::ThinkingLoopGuardMode::Off,
                thinking_loop_close: Vec::new(),
                thinking_loop_output: None,
                stop_sequences: Vec::new(),
                stop_strings: Vec::new(),
                grammar: None,
                reasoning_start: None,
                reasoning_end_markers: Vec::new(),
                reasoning_close_spelling: false,
                tml_guard: None,
                ignore_eos: false,
                cache_salt: None,
                cache_write_policy: Default::default(),
                logprobs: false,
                logprob_token_ids: Vec::new(),
                prompt_logprobs: false,
                prefill_only: false,
                preserve_message_anchor: false,
                defer_uneconomical_anchor: false,
                overlay_digest: digest,
                overlay_lease: lease,
                untrusted_spans: spans,
                observatory_probe: false,
                observatory_flags: Default::default(),
                tap_recorder: None,
            }
        };

        let mut stock_gen = runtime
            .generate(make_runtime_prompt(vec![1, 2, 3], Vec::new(), CoreParameters::new()))
            .unwrap();
        while let Some(ev) = stock_gen.events.recv().await {
            if matches!(ev, super::super::GenerationEvent::Finished { .. }) {
                break;
            }
        }
        {
            let log = upload_log.lock().unwrap();
            let obs_untrusted_uploads: Vec<_> = log
                .iter()
                .flat_map(|(_, ranks)| ranks.iter().flatten())
                .filter(|u| u.buffer.starts_with("obs_untrusted_"))
                .collect();
            assert!(
                obs_untrusted_uploads.is_empty(),
                "stock request without spans must emit zero obs_untrusted_* uploads: {obs_untrusted_uploads:?}"
            );
            let lora_uploads: Vec<_> = log
                .iter()
                .flat_map(|(_, ranks)| ranks.iter().flatten())
                .filter(|u| u.buffer == "lora_global_active")
                .collect();
            assert_eq!(
                lora_uploads.len(),
                1,
                "cold startup syncs lora_global_active once on first stock text-forward step"
            );
            assert_eq!(lora_uploads[0].bytes, 0i32.to_le_bytes());
        }

        // Request with untrusted_spans: hold frame so we can inspect active device buffers live!
        hold_frame.store(true, Ordering::Release);
        let mut span_gen = runtime
            .generate(make_runtime_prompt(
                vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
                vec![[2, 5], [10, 14]],
                CoreParameters::new(),
            ))
            .unwrap();
        let wait_active = Instant::now();
        while read_store_i32s(&rank0_store, "obs_untrusted_active") != vec![1] {
            assert!(
                wait_active.elapsed() < Duration::from_secs(5),
                "timed out waiting for obs_untrusted_active == 1"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let counts = read_store_i32s(&rank0_store, "obs_untrusted_span_counts");
        let active_slot = counts.iter().position(|&c| c == 2).expect("active slot count == 2");
        let spans_flat = read_store_i32s(&rank0_store, "obs_untrusted_spans");
        let slot_base = active_slot * MAX_UNTRUSTED_SPANS * 2;
        assert_eq!(&spans_flat[slot_base..slot_base + 6], &[2, 5, 10, 14, 0, 0]);

        // Cancel mid-flight and release hold -> obs_untrusted_active MUST transition cleanly 1 -> 0!
        span_gen.cancel();
        hold_frame.store(false, Ordering::Release);
        while span_gen.events.recv().await.is_some() {}
        let wait_clear = Instant::now();
        while read_store_i32s(&rank0_store, "obs_untrusted_active") != vec![0] {
            assert!(
                wait_clear.elapsed() < Duration::from_secs(5),
                "timed out waiting for obs_untrusted_active -> 0 after cancel"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert!(
            read_store_i32s(&rank0_store, "obs_untrusted_span_counts")
                .iter()
                .all(|&c| c == 0),
            "all slot span counts must reset to 0 after cancel"
        );

        // 3. Anti-spoofing HTTP gate + locked alias allowance + PrefixHistory KV isolation.
        // Mount TWO listeners: public (`AdminListenerEnabled(false)`) and admin (`AdminListenerEnabled(true)`).
        let pub_tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let pub_addr = pub_tcp.local_addr().unwrap();
        let pub_listener = super::super::listener::HttpListener::new(pub_tcp);
        let pub_app = super::super::router(state.clone(), &[], 1024 * 1024)
            .layer(axum::Extension(super::super::AdminListenerEnabled(false)))
            .into_make_service_with_connect_info::<super::super::listener::PeerAddr>();
        let pub_task = tokio::spawn(async move {
            let _ = axum::serve(pub_listener, pub_app).await;
        });

        let adm_tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let adm_addr = adm_tcp.local_addr().unwrap();
        let adm_listener = super::super::listener::HttpListener::new(adm_tcp);
        let adm_app = super::super::router(state.clone(), &[], 1024 * 1024)
            .merge(admin_router(state.clone()))
            .layer(axum::Extension(super::super::AdminListenerEnabled(true)))
            .into_make_service_with_connect_info::<super::super::listener::PeerAddr>();
        let adm_task = tokio::spawn(async move {
            let _ = axum::serve(adm_listener, adm_app).await;
        });

        // Load a real LoRA adapter in slot 0 with a locked public alias binding span_lora_slot & steer_profile!
        let st_span = build_safetensors_bytes(&[
            ("layers.0.attn.linears.wq_a.lora_A.weight", "BF16", &[4, 16], &bf16_bytes(&vec![0.25; 4 * 16])),
            ("layers.0.attn.linears.wq_a.lora_B.weight", "BF16", &[8, 4], &bf16_bytes(&vec![0.5; 8 * 4])),
        ]);
        let post_lora = json!({
            "name": "span-shield",
            "slot": 0,
            "scale": 0.0,
            "alias": "ds41-shield",
            "span_lora_slot": 0,
            "span_lora_scale": 1.0,
            "steer_profile": 1,
            "router_profile": 2,
            "safetensors_base64": base64::engine::general_purpose::STANDARD.encode(&st_span),
        })
        .to_string();
        let (status, created) = tokio::task::spawn_blocking(move || {
            http_request_raw(adm_addr, "POST", "/admin/loras", Some("application/json"), post_lora.as_bytes())
        })
        .await
        .unwrap();
        assert_eq!(status, 201, "{created}");

        // Public listener (AdminListenerEnabled(false)) MUST reject ALL client-supplied lab spoofing with 403!
        for spoof_payload in [
            json!({
                "model": "test-ds41-base",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 1,
                "untrusted_spans": [[0, 2]]
            }),
            json!({
                "model": "test-ds41-base",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 1,
                "core_parameters": {"span_lora_slot": 0.0, "span_lora_scale": 1.0}
            }),
            json!({
                "model": "test-ds41-base",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 1,
                "core_parameters": {"steer_profile": 1.0}
            }),
            json!({
                "model": "test-ds41-base",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 1,
                "core_parameters": {"router_profile": 2.0}
            }),
        ] {
            let body = spoof_payload.to_string();
            let (status, resp) = tokio::task::spawn_blocking(move || {
                http_request_raw(pub_addr, "POST", "/v1/chat/completions", Some("application/json"), body.as_bytes())
            })
            .await
            .unwrap();
            assert_eq!(status, 403, "public listener must reject lab spoof: {resp}");
        }

        // Public listener ALLOWS the locked server-side alias ("ds41-shield")!
        let alias_req = json!({
            "model": "ds41-shield",
            "messages": [{"role": "user", "content": "hello from locked alias"}],
            "max_tokens": 1
        })
        .to_string();
        let (status, resp) = tokio::task::spawn_blocking(move || {
            http_request_raw(pub_addr, "POST", "/v1/chat/completions", Some("application/json"), alias_req.as_bytes())
        })
        .await
        .unwrap();
        assert_eq!(status, 200, "locked alias must succeed on public listener: {resp}");

        // Non-loopback remote peer on AdminListenerEnabled(true) ALSO fails closed with 403!
        {
            let non_loopback =
                std::net::SocketAddr::new(IpAddr::V4(Ipv4Addr::new(192, 0, 2, 20)), 55555);
            let spoof_app = super::super::router(state.clone(), &[], 1024 * 1024)
                .layer(axum::Extension(super::super::AdminListenerEnabled(true)))
                .layer(middleware::from_fn(move |mut req: Request, next: Next| async move {
                    req.extensions_mut()
                        .insert(ConnectInfo(super::super::listener::PeerAddr(non_loopback)));
                    next.run(req).await
                }));
            let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let s_addr = tcp.local_addr().unwrap();
            let s_task = tokio::spawn(async move {
                let _ = axum::serve(tcp, spoof_app).await;
            });
            let body = json!({
                "model": "test-ds41-base",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 1,
                "untrusted_spans": [[0, 2]]
            })
            .to_string();
            let (status, _) = tokio::task::spawn_blocking(move || {
                http_request_raw(s_addr, "POST", "/v1/chat/completions", Some("application/json"), body.as_bytes())
            })
            .await
            .unwrap();
            assert_eq!(status, 403, "non-loopback peer must be rejected with 403");
            s_task.abort();
            let _ = s_task.await;
        }

        // Admin loopback listener accepts untrusted_spans AND isolates KV prefix cache across spans!
        let long_msg = "Prefix isolation verification prompt text repeated to exceed sixty-four tokens cleanly. ".repeat(2);
        let run_chat = move |spans: Value| {
            let body = json!({
                "model": "test-ds41-base",
                "messages": [{"role": "user", "content": long_msg}],
                "max_tokens": 1,
                "untrusted_spans": spans
            })
            .to_string();
            tokio::task::spawn_blocking(move || {
                http_request_raw(adm_addr, "POST", "/v1/chat/completions", Some("application/json"), body.as_bytes())
            })
        };
        let (s1, r1) = run_chat(json!([[0, 12]])).await.unwrap();
        assert_eq!(s1, 200, "{r1}");
        // Same spans -> KV prefix cache hit (`cached_tokens >= 64`).
        let (s2, r2) = run_chat(json!([[0, 12]])).await.unwrap();
        assert_eq!(s2, 200, "{r2}");
        assert!(
            r2["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap_or(0) >= 64,
            "identical untrusted_spans should reuse KV cache: {r2}"
        );
        // Different spans -> ZERO cross-trust KV prefix reuse (`cached_tokens == 0`)!
        let (s3, r3) = run_chat(json!([[12, 24]])).await.unwrap();
        assert_eq!(s3, 200, "{r3}");
        assert_eq!(
            r3["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap_or(0),
            0,
            "different untrusted_spans must NEVER reuse KV checkpoints: {r3}"
        );
        // Stock (no spans) -> ZERO cross-trust KV prefix reuse!
        let (s4, r4) = run_chat(json!([])).await.unwrap();
        assert_eq!(s4, 200, "{r4}");
        assert_eq!(
            r4["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap_or(0),
            0,
            "stock request must NEVER reuse spanned KV checkpoints: {r4}"
        );

        pub_task.abort();
        adm_task.abort();
        let _ = pub_task.await;
        let _ = adm_task.await;
        let _ = runtime.close();
    }

    #[tokio::test]
    async fn engram_overlay_http_admin_validation_prefix_isolation_and_observatory_info() {
        let (state, runtime, _, _, _, engram_handle) = build_lab_v1_test_harness(1, 8, 4, 16);
        let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = tcp.local_addr().unwrap();
        let listener = super::super::listener::HttpListener::new(tcp);
        let app = admin_router(state.clone())
            .merge(super::super::observatory::admin_router(state.clone()))
            .into_make_service_with_connect_info::<super::super::listener::PeerAddr>();
        let task = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        // 1. Initial state: enabled, inactive, 0-ULP idle handle.
        assert!(engram_handle.load_if_active().is_none());
        let (status, init) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "GET", "/admin/engram_overlay", None, b"")
        })
        .await
        .unwrap();
        assert_eq!(status, 200, "{init}");
        assert_eq!(init["supported"], true);
        assert_eq!(init["active"], false);
        assert!(init["digest"].is_null());

        let stock_before = state
            .overlays
            .acquire_request_binding(runtime.config(), &CoreParameters::new(), &[])
            .unwrap()
            .0;
        assert!(stock_before.is_empty());

        // 2. POST /admin/engram_overlay with delta + untrusted_scale + dampen + marker.
        let body = json!({
            "deltas": [{
                "layer": 1,
                "head": 3,
                "row_index": 42,
                "delta": vec![0.25_f32; 16]
            }],
            "untrusted_scale": 0.5,
            "untrusted_dampen": [{
                "layer": 15,
                "head": 0,
                "row_index": 99,
                "scale": 0.0
            }],
            "untrusted_marker": vec![-0.125_f32; 16]
        })
        .to_string();
        let (status, active_resp) = tokio::task::spawn_blocking(move || {
            http_request_raw(
                addr,
                "POST",
                "/admin/engram_overlay",
                Some("application/json"),
                body.as_bytes(),
            )
        })
        .await
        .unwrap();
        assert_eq!(status, 200, "{active_resp}");
        assert_eq!(active_resp["active"], true);
        assert_eq!(active_resp["delta_count"], 1);
        assert_eq!(active_resp["untrusted_dampen_count"], 1);
        assert_eq!(active_resp["has_untrusted_marker"], true);
        let digest_hex = active_resp["digest"].as_str().unwrap().to_owned();
        assert_eq!(digest_hex.len(), 64);
        assert!(engram_handle.load_if_active().is_some());
        assert!(engram_handle.needs_step_provenance());

        // OverlayDigest mixes engram_overlay_digest into PrefixHistory!
        let active_digest = state
            .overlays
            .acquire_request_binding(runtime.config(), &CoreParameters::new(), &[])
            .unwrap()
            .0;
        assert!(active_digest.engram_overlay_digest.is_some());
        let mut h_stock = crate::cache::PrefixHistory::with_core_parameters_salt_and_overlay(
            [0x42; 32],
            std::iter::empty::<(&str, f32)>(),
            None,
            Some(stock_before),
        );
        let mut h_active = crate::cache::PrefixHistory::with_core_parameters_salt_and_overlay(
            [0x42; 32],
            std::iter::empty::<(&str, f32)>(),
            None,
            Some(active_digest),
        );
        h_stock.append(&[1, 2, 3], &[]).unwrap();
        h_active.append(&[1, 2, 3], &[]).unwrap();
        assert_ne!(h_stock.key_at(3), h_active.key_at(3));

        // GET /admin/observatory/info exposes router_bias, untrusted_spans, and engram_overlay statuses.
        let (status, obs_info) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "GET", "/admin/observatory/info", None, b"")
        })
        .await
        .unwrap();
        assert_eq!(status, 200, "{obs_info}");
        assert_eq!(obs_info["overlays"]["engram_overlay"]["active"], true);
        assert_eq!(obs_info["overlays"]["router_bias"]["num_profiles"], 8);
        assert_eq!(obs_info["overlays"]["untrusted_spans"]["max_spans"], 64);

        // 3. Validation failures rejected cleanly (400) without mutating live overlay.
        for bad in [
            json!({"deltas": [{"layer": 99, "head": 0, "row_index": 1, "delta": vec![0.1_f32; 16]}]}).to_string(),
            json!({"deltas": [{"layer": 1, "head": 8, "row_index": 1, "delta": vec![0.1_f32; 16]}]}).to_string(),
            json!({"deltas": [{"layer": 1, "head": 0, "row_index": 1, "delta": vec![0.1_f32; 15]}]}).to_string(),
            json!({"untrusted_scale": -0.5}).to_string(),
            json!({"untrusted_marker": vec![0.1_f32; 8]}).to_string(),
        ] {
            let (status, _) = tokio::task::spawn_blocking(move || {
                http_request_raw(addr, "POST", "/admin/engram_overlay", Some("application/json"), bad.as_bytes())
            })
            .await
            .unwrap();
            assert_eq!(status, 400, "invalid engram_overlay must fail closed");
        }
        assert!(
            engram_handle.load_if_active().is_some(),
            "failed POST must leave live overlay intact"
        );

        // 4. DELETE /admin/engram_overlay restores 0-ULP idle handle & empty OverlayDigest.
        let (status, cleared) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "DELETE", "/admin/engram_overlay", None, b"")
        })
        .await
        .unwrap();
        assert_eq!(status, 200, "{cleared}");
        assert_eq!(cleared["active"], false);
        assert!(cleared["digest"].is_null());
        assert!(engram_handle.load_if_active().is_none());
        let stock_after = state
            .overlays
            .acquire_request_binding(runtime.config(), &CoreParameters::new(), &[])
            .unwrap()
            .0;
        assert!(stock_after.is_empty());

        task.abort();
        let _ = task.await;
        let _ = runtime.close();
    }

    #[tokio::test]
    async fn untrusted_spans_zero_drain_concurrent_admission_and_deferred_retirement() {
        // [P0-1 / P1-3c] Prove:
        // 1) Admitting a span-carrying request while another request's Decode frame is HELD IN FLIGHT
        //    uploads obs_untrusted_spans[slot], obs_untrusted_span_counts[slot], and
        //    obs_untrusted_active=[1] inline via submit_step_with_sideband with ZERO drains
        //    (a drain_in_flight_frames call would deadlock while hold_frame == true!).
        // 2) Cancelling a span-carrying request while its text-forward Decode frame is still in flight
        //    NEVER zeroes obs_untrusted_span_counts[slot] or obs_untrusted_active prematurely;
        //    retirement happens ONLY after complete() advances past its final submitted fence!
        let (base_state, base_rt, _, _, _, _) = build_lab_v1_test_harness(1, 8, 4, 16);
        let config = base_rt.config().clone();
        let frontend = base_state.frontend.clone();
        let mut manifest = crate::model::testing::manifest(&config);
        for (i, graph) in manifest.graphs.iter_mut().enumerate() {
            graph.handle = i + 1;
            graph.estimated_duration_ns = 500_000_000;
        }
        let mut next_addr = manifest
            .buffers
            .iter()
            .map(|b| b.address + b.nbytes)
            .max()
            .unwrap_or(0x20_0000)
            .next_multiple_of(4096);
        let req_cap = config.limits.request_capacity();
        for (name, dtype, shape) in [
            ("obs_untrusted_active", Dtype::Int32, vec![1]),
            ("obs_untrusted_span_counts", Dtype::Int32, vec![req_cap]),
            (
                "obs_untrusted_spans",
                Dtype::Int32,
                vec![req_cap, MAX_UNTRUSTED_SPANS, 2],
            ),
        ] {
            let b = make_buffer(name, dtype, shape, next_addr);
            next_addr = (next_addr + b.nbytes.max(64)).next_multiple_of(64);
            manifest.buffers.push(b);
        }

        let hold_frame = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let hold_on_next_decode = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let upload_rank_buffers_calls = Arc::new(AtomicUsize::new(0));
        let sideband_inflight_calls = Arc::new(AtomicUsize::new(0));
        let upload_log = Arc::new(Mutex::new(Vec::new()));
        let rank0_store = Arc::new(Mutex::new(HashMap::new()));

        struct ZeroDrainExec {
            inner: MockOverlayExecutor,
            hold_on_next_decode: Arc<std::sync::atomic::AtomicBool>,
            upload_rank_buffers_calls: Arc<AtomicUsize>,
            sideband_inflight_calls: Arc<AtomicUsize>,
        }
        impl super::super::runtime::RuntimeExecutor for ZeroDrainExec {
            fn manifest(&self) -> &crate::execution::ExecutionManifest {
                self.inner.manifest()
            }
            fn can_submit_step(&self, g: usize, req_empty: bool, blocks: bool) -> bool {
                self.inner.can_submit_step(g, req_empty, blocks)
            }
            fn next_fence(&self) -> Result<crate::cache::Fence> {
                self.inner.next_fence()
            }
            fn submit_step(
                &mut self,
                graph: usize,
                uploads: &[crate::execution::Upload<'_>],
                req_empty: bool,
                blocks: bool,
            ) -> Result<Option<crate::cache::Fence>> {
                let kind = self.inner.manifest.graphs[graph].kind;
                let res = self.inner.submit_step(graph, uploads, req_empty, blocks)?;
                if res.is_some()
                    && kind == crate::execution::GraphKind::Decode
                    && self.hold_on_next_decode.swap(false, Ordering::AcqRel)
                {
                    self.inner.hold_frame.store(true, Ordering::Release);
                }
                Ok(res)
            }
            fn submit_step_with_sideband(
                &mut self,
                graph: usize,
                uploads: &[crate::execution::Upload<'_>],
                req_empty: bool,
                blocks: bool,
                sideband: crate::execution::StepSideband,
            ) -> Result<Option<crate::cache::Fence>> {
                let outstanding_before = self.inner.outstanding.len();
                let has_untrusted = sideband
                    .persistent_uploads
                    .iter()
                    .any(|u| u.buffer == "obs_untrusted_spans");
                if outstanding_before >= 1 && has_untrusted {
                    self.sideband_inflight_calls.fetch_add(1, Ordering::AcqRel);
                }
                let kind = self.inner.manifest.graphs[graph].kind;
                let res = self.inner.submit_step_with_sideband(
                    graph,
                    uploads,
                    req_empty,
                    blocks,
                    sideband,
                )?;
                if res.is_some()
                    && kind == crate::execution::GraphKind::Decode
                    && self.hold_on_next_decode.swap(false, Ordering::AcqRel)
                {
                    self.inner.hold_frame.store(true, Ordering::Release);
                }
                Ok(res)
            }
            fn poll(&mut self) -> Result<Option<crate::execution::FrameCompletion>> {
                let mut done = self.inner.poll()?;
                if let Some(ref mut comp) = done {
                    comp.timing.gpu_ns[0] = Some(500_000_000);
                    comp.timing.wall_ns = 500_000_000;
                }
                Ok(done)
            }
            fn park(&self) -> bool {
                self.inner.park()
            }
            fn outstanding(&self) -> usize {
                self.inner.outstanding()
            }
            fn has_copy_gate(&self) -> bool {
                false
            }
            fn set_offload_background_urgent(&self, _: bool) {}
            fn world_size(&self) -> usize {
                self.inner.world_size()
            }
            fn upload_rank_buffers(&mut self, per_rank: Vec<Vec<OwnedUpload>>) -> Result<()> {
                self.upload_rank_buffers_calls.fetch_add(1, Ordering::AcqRel);
                self.inner.upload_rank_buffers(per_rank)
            }
            fn read_rank0_buffer(&mut self, b: &str, o: usize, n: usize) -> Result<Vec<u8>> {
                self.inner.read_rank0_buffer(b, o, n)
            }
            fn close(&mut self) -> crate::Shutdown {
                self.inner.close()
            }
        }

        let exec_hold = Arc::clone(&hold_frame);
        let exec_hold_dec = Arc::clone(&hold_on_next_decode);
        let exec_urb = Arc::clone(&upload_rank_buffers_calls);
        let exec_sb = Arc::clone(&sideband_inflight_calls);
        let exec_uploads = Arc::clone(&upload_log);
        let exec_store = Arc::clone(&rank0_store);
        let runtime = Arc::new(
            super::super::ModelRuntime::start_with_executor(
                manifest,
                config.clone(),
                16,
                128,
                frontend,
                crate::scheduler::PolicyConfig::default(),
                crate::scheduler::DiffusionPolicyConfig::default(),
                move |m| {
                    let cap = m.request_capacity();
                    Ok(ZeroDrainExec {
                        inner: MockOverlayExecutor {
                            manifest: m,
                            world_size: 1,
                            next_fence: 1,
                            outstanding: VecDeque::new(),
                            slot_consumed: vec![0; cap],
                            slot_generated: vec![0; cap],
                            submitted_frames: Arc::new(AtomicUsize::new(0)),
                            hold_frame: exec_hold,
                            upload_log: exec_uploads,
                            rank0_store: exec_store,
                        },
                        hold_on_next_decode: exec_hold_dec,
                        upload_rank_buffers_calls: exec_urb,
                        sideband_inflight_calls: exec_sb,
                    })
                },
            )
            .unwrap(),
        );
        let overlays = Arc::new(
            OverlayManager::new(
                OverlayGeometry::discover(
                    runtime.manifest_buffers(),
                    runtime.world_size(),
                    runtime.config().contract.vocabulary,
                )
                .unwrap(),
                None,
                || Ok(None),
            )
            .unwrap(),
        );

        let make_prompt = |tokens: Vec<u32>, spans: Vec<[u32; 2]>, max_new: u32, ignore_eos: bool| {
            let resolved = runtime
                .config()
                .contract
                .resolve_core_parameters(&CoreParameters::new())
                .unwrap();
            let (digest, lease) = overlays
                .acquire_request_binding(runtime.config(), &resolved, &spans)
                .unwrap();
            let n = tokens.len();
            super::super::Prompt {
                tokens,
                prediction_tokens: Vec::new(),
                message_boundaries: Vec::new(),
                data: crate::model::PromptData {
                    positions: (0..n).map(|i| [i as i64; 3]).collect(),
                    vision_token_indices: vec![-1; n],
                    ..Default::default()
                },
                conditioned_inputs: Vec::new(),
                conditioning: Vec::new(),
                sampling: crate::model::SamplingParameters::default(),
                core_parameters: resolved,
                max_new_tokens: max_new,
                reasoning_cut: None,
                thinking_loop_guard: super::super::ThinkingLoopGuardMode::Off,
                thinking_loop_close: Vec::new(),
                thinking_loop_output: None,
                stop_sequences: Vec::new(),
                stop_strings: Vec::new(),
                grammar: None,
                reasoning_start: None,
                reasoning_end_markers: Vec::new(),
                reasoning_close_spelling: false,
                tml_guard: None,
                ignore_eos,
                cache_salt: None,
                cache_write_policy: Default::default(),
                logprobs: false,
                logprob_token_ids: Vec::new(),
                prompt_logprobs: false,
                prefill_only: false,
                preserve_message_anchor: false,
                defer_uneconomical_anchor: false,
                overlay_digest: digest,
                overlay_lease: lease,
                untrusted_spans: spans,
                observatory_probe: false,
                observatory_flags: Default::default(),
                tap_recorder: None,
            }
        };

        // Warm up Init/Prefill/Decode graph cost measurements with one clean stock request so
        // the scheduler enters steady-state pipelining (500ms synthetic GPU timing window).
        let mut warmup = runtime
            .generate(make_prompt(vec![1, 2, 3], Vec::new(), 2, true))
            .unwrap();
        while let Some(ev) = warmup.events.recv().await {
            if matches!(ev, super::super::GenerationEvent::Finished { .. }) {
                break;
            }
        }
        assert!(upload_log.lock().unwrap().is_empty());
        assert_eq!(upload_rank_buffers_calls.load(Ordering::Acquire), 0);

        // Part 1: Deterministically hold Request A's ONLY remaining Decode frame (`max_new_tokens = 2`,
        // so `submissions.len() == 1`, `blocks_following == false`, `window_remaining ~ 500ms`),
        // then admit span-carrying Request B concurrently while Request A's Decode is in flight!
        hold_on_next_decode.store(true, Ordering::Release);
        let mut req_a = runtime
            .generate(make_prompt(vec![5, 6, 7, 8], Vec::new(), 2, true))
            .unwrap();
        let wait_hold = Instant::now();
        while !hold_frame.load(Ordering::Acquire) {
            assert!(
                wait_hold.elapsed() < Duration::from_secs(5),
                "req_a Decode did not engage hold_frame"
            );
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        assert!(upload_log.lock().unwrap().is_empty());

        let mut req_b = runtime
            .generate(make_prompt(
                vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
                vec![[2, 5], [8, 11]],
                1,
                false,
            ))
            .unwrap();

        // While Request A's Decode frame is STILL HELD (`hold_frame == true`), Request B's
        // disjoint Init MUST pipeline right behind it and upload Request B's spans inline via
        // submit_step_with_sideband (`outstanding_before == 1`, 0 drains)!
        let wait_inline = Instant::now();
        while read_store_i32s(&rank0_store, "obs_untrusted_active") != vec![1] {
            assert!(
                wait_inline.elapsed() < Duration::from_secs(5),
                "span admission stalled or drained while Request A Decode was held in flight"
            );
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        assert_eq!(
            sideband_inflight_calls.load(Ordering::Acquire),
            1,
            "expected inline sideband upload while Request A Decode was in flight"
        );
        assert_eq!(
            upload_rank_buffers_calls.load(Ordering::Acquire),
            0,
            "zero drain / upload_rank_buffers calls permitted during concurrent span admission"
        );
        let counts = read_store_i32s(&rank0_store, "obs_untrusted_span_counts");
        let slot_b = counts.iter().position(|&c| c == 2).expect("slot_b active");
        let spans_flat = read_store_i32s(&rank0_store, "obs_untrusted_spans");
        let base = slot_b * MAX_UNTRUSTED_SPANS * 2;
        assert_eq!(&spans_flat[base..base + 6], &[2, 5, 8, 11, 0, 0]);

        // Release hold_frame -> both A and B complete cleanly and active transitions 1 -> 0!
        hold_frame.store(false, Ordering::Release);
        while let Some(ev) = req_a.events.recv().await {
            if matches!(ev, super::super::GenerationEvent::Finished { .. }) {
                break;
            }
        }
        while let Some(ev) = req_b.events.recv().await {
            if matches!(ev, super::super::GenerationEvent::Finished { .. }) {
                break;
            }
        }
        let wait_idle = Instant::now();
        while read_store_i32s(&rank0_store, "obs_untrusted_active") != vec![0] {
            assert!(
                wait_idle.elapsed() < Duration::from_secs(5),
                "obs_untrusted_active failed to return 1 -> 0 after completion"
            );
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        assert!(
            read_store_i32s(&rank0_store, "obs_untrusted_span_counts")
                .iter()
                .all(|&c| c == 0)
        );

        // Part 2: Deferred retirement — hold Request C's in-flight Decode frame, cancel Request C
        // mid-flight, and verify its slot count & global active stay 1 until `complete()` retires
        // its final Decode fence!
        hold_on_next_decode.store(true, Ordering::Release);
        let mut req_c = runtime
            .generate(make_prompt(vec![10, 11, 12, 13, 14, 15], vec![[1, 4]], 2, true))
            .unwrap();
        let wait_hold_c = Instant::now();
        while !hold_frame.load(Ordering::Acquire) {
            assert!(
                wait_hold_c.elapsed() < Duration::from_secs(5),
                "req_c Decode did not engage hold_frame"
            );
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        let slot_c = read_store_i32s(&rank0_store, "obs_untrusted_span_counts")
            .iter()
            .position(|&c| c == 1)
            .expect("slot_c active");
        req_c.cancel();
        // Wait while Decode is STILL held in flight: slot_c MUST NOT be zeroed early!
        tokio::time::sleep(Duration::from_millis(30)).await;
        assert_eq!(
            read_store_i32s(&rank0_store, "obs_untrusted_span_counts")[slot_c],
            1,
            "obs_untrusted_span_counts[slot] must not zero before in-flight text-forward fence completes"
        );
        assert_eq!(read_store_i32s(&rank0_store, "obs_untrusted_active"), vec![1]);

        // Release hold_frame -> final fence finishes -> slot_c and global active reset cleanly to 0!
        hold_frame.store(false, Ordering::Release);
        while req_c.events.recv().await.is_some() {}
        let wait_c_clear = Instant::now();
        while read_store_i32s(&rank0_store, "obs_untrusted_active") != vec![0] {
            assert!(
                wait_c_clear.elapsed() < Duration::from_secs(5),
                "obs_untrusted_active failed to reset to 0 after deferred retirement"
            );
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        assert!(
            read_store_i32s(&rank0_store, "obs_untrusted_span_counts")
                .iter()
                .all(|&c| c == 0)
        );
        let _ = runtime.close();
        let _ = base_rt.close();
    }

    #[tokio::test]
    async fn steering_and_router_bias_profile_leases_block_mutation_until_force_or_drop() {
        // [P2-2] Per-profile active request leases return 409 Conflict unless ?force=true or idle.
        let (state, runtime, _, _, _, _) = build_lab_v1_test_harness(1, 8, 4, 16);
        let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = tcp.local_addr().unwrap();
        let listener = super::super::listener::HttpListener::new(tcp);
        let app = admin_router(state.clone())
            .into_make_service_with_connect_info::<super::super::listener::PeerAddr>();
        let task = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let steer_payload = json!({
            "additives": [{
                "layer": 0,
                "mode": "plain",
                "vector": vec![0.25_f32; 16],
                "scale": 1.0
            }]
        })
        .to_string();
        let router_payload = json!({
            "layers": [{
                "layer": 0,
                "biases": [[0, 1.0]]
            }]
        })
        .to_string();

        // Populate steering profile 1 and router_bias profile 2 while idle.
        let b1 = steer_payload.clone();
        let (st, _) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "POST", "/admin/steering/1", Some("application/json"), b1.as_bytes())
        })
        .await
        .unwrap();
        assert_eq!(st, 200);
        let r1 = router_payload.clone();
        let (st, _) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "POST", "/admin/router_bias/2", Some("application/json"), r1.as_bytes())
        })
        .await
        .unwrap();
        assert_eq!(st, 200);

        // Acquire an active request lease referencing steer_profile=1 AND router_profile=2.
        let mut cp = CoreParameters::new();
        cp.insert("steer_profile".into(), 1.0);
        cp.insert("router_profile".into(), 2.0);
        let resolved = runtime.config().contract.resolve_core_parameters(&cp).unwrap();
        let (_, lease) = state
            .overlays
            .acquire_request_binding(runtime.config(), &resolved, &[])
            .unwrap();
        assert!(lease.is_some(), "active profile lease must be acquired");

        // Status JSON reports active_requests == 1 on profile 1 / profile 2 and 0 on siblings.
        let (st, st_json) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "GET", "/admin/steering", None, b"")
        })
        .await
        .unwrap();
        assert_eq!(st, 200);
        assert_eq!(st_json["profiles"][1]["active_requests"], 1);
        assert_eq!(st_json["profiles"][0]["active_requests"], 0);
        let (st, rb_json) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "GET", "/admin/router_bias", None, b"")
        })
        .await
        .unwrap();
        assert_eq!(st, 200);
        assert_eq!(rb_json["profiles"][2]["active_requests"], 1);
        assert_eq!(rb_json["profiles"][0]["active_requests"], 0);

        // Busy profile mutations WITHOUT ?force=true MUST return 409 Conflict!
        for (method, path, body) in [
            ("POST", "/admin/steering/1", steer_payload.as_str()),
            ("DELETE", "/admin/steering/1", ""),
            ("DELETE", "/admin/steering", ""),
            ("POST", "/admin/router_bias/2", router_payload.as_str()),
            ("DELETE", "/admin/router_bias/2", ""),
            ("DELETE", "/admin/router_bias", ""),
        ] {
            let m = method.to_owned();
            let p = path.to_owned();
            let b = body.as_bytes().to_vec();
            let ct = (!b.is_empty()).then_some("application/json");
            let (st, resp) = tokio::task::spawn_blocking(move || {
                http_request_raw(addr, &m, &p, ct, &b)
            })
            .await
            .unwrap();
            assert_eq!(st, 409, "{method} {path} must return 409 while leased: {resp}");
        }

        // Idle sibling profiles (steering 3, router_bias 4) remain freely mutable!
        let bs3 = steer_payload.clone();
        let (st, _) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "POST", "/admin/steering/3", Some("application/json"), bs3.as_bytes())
        })
        .await
        .unwrap();
        assert_eq!(st, 200);
        let br4 = router_payload.clone();
        let (st, _) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "POST", "/admin/router_bias/4", Some("application/json"), br4.as_bytes())
        })
        .await
        .unwrap();
        assert_eq!(st, 200);

        // Explicit ?force=true overrides the busy profile lock with 200 OK!
        let bf1 = steer_payload.clone();
        let (st, _) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "POST", "/admin/steering/1?force=true", Some("application/json"), bf1.as_bytes())
        })
        .await
        .unwrap();
        assert_eq!(st, 200);
        let (st, _) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "DELETE", "/admin/steering/1?force=true", None, b"")
        })
        .await
        .unwrap();
        assert_eq!(st, 200);
        let bfr2 = router_payload.clone();
        let (st, _) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "POST", "/admin/router_bias/2?force=true", Some("application/json"), bfr2.as_bytes())
        })
        .await
        .unwrap();
        assert_eq!(st, 200);
        let (st, _) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "DELETE", "/admin/router_bias/2?force=true", None, b"")
        })
        .await
        .unwrap();
        assert_eq!(st, 200);

        // Drop the lease -> unforced mutations succeed cleanly with 200 OK!
        drop(lease);
        let bu1 = steer_payload.clone();
        let (st, _) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "POST", "/admin/steering/1", Some("application/json"), bu1.as_bytes())
        })
        .await
        .unwrap();
        assert_eq!(st, 200);
        let bru2 = router_payload.clone();
        let (st, _) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "POST", "/admin/router_bias/2", Some("application/json"), bru2.as_bytes())
        })
        .await
        .unwrap();
        assert_eq!(st, 200);

        task.abort();
        let _ = task.await;
        let _ = runtime.close();
    }

    #[test]
    fn engram_overlay_four_rank_all_24_heads_global_row_and_head_offset_admin_api() {
        // [P0-3] Verify 4-rank TP4 EngramOverlayGeometry exposes all 24 global heads + head_bounds,
        // accepts ALL heads 0..23 via either global `row_index` OR per-head `head_offset`, rejects
        // conflicting/OOB inputs, and propagates the identical state through `sync_peers` + handles.
        let total_heads = 24usize;
        let primes: Vec<u64> = (0..total_heads).map(|h| 101 + 2 * (h as u64)).collect();
        let mut head_bounds = Vec::with_capacity(total_heads);
        let mut total_rows = 0u64;
        for &p in &primes {
            head_bounds.push((total_rows, total_rows + p));
            total_rows += p;
        }
        let geom = OverlayGeometry {
            world_size: 4,
            engram: Some(EngramOverlayGeometry {
                tables: vec![EngramTableSummary {
                    layer: 1,
                    heads: total_heads,
                    head_dim: 16,
                    rows: total_rows,
                    encoding: "fp8_e4m3_e8m0",
                    global_heads: vec![0, 4, 8, 12, 16, 20],
                    head_bounds: head_bounds.clone(),
                }],
            }),
            ..Default::default()
        };
        let handle = Arc::new(crate::engram::EngramOverlayHandle::new());
        let mgr = OverlayManager::new_with_engram(
            geom,
            None,
            vec![Arc::clone(&handle)],
            || Ok(None),
        )
        .unwrap();

        let status = mgr.status_engram_overlay_json();
        assert_eq!(status["tables"][0]["heads"], 24);
        assert_eq!(status["tables"][0]["rows"], total_rows);

        // Mix global row_index (even heads) and per-head head_offset (odd heads) across ALL 24 heads!
        let mut deltas = Vec::with_capacity(total_heads);
        for gh in 0..total_heads {
            let (start, _) = head_bounds[gh];
            if gh % 2 == 0 {
                deltas.push(json!({
                    "layer": 1,
                    "head": gh,
                    "row_index": start + 5,
                    "delta": vec![(gh + 1) as f32 * 0.25; 16],
                }));
            } else {
                deltas.push(json!({
                    "layer": 1,
                    "head": gh,
                    "head_offset": 5,
                    "delta": vec![(gh + 1) as f32 * 0.25; 16],
                }));
            }
        }
        let spec: EngramOverlayRequest = serde_json::from_value(json!({
            "deltas": deltas,
            "untrusted_scale": 0.5,
            "untrusted_dampen": [
                {"layer": 1, "head": 23, "head_offset": 9, "scale": 0.0}
            ],
        }))
        .unwrap();

        let synced: Mutex<Option<Arc<crate::engram::EngramOverlayState>>> = Mutex::new(None);
        let resp = mgr
            .apply_engram_overlay_with_sync(spec, &|st| {
                *synced.lock().unwrap() = st;
                Ok(())
            })
            .unwrap();
        assert_eq!(resp["active"], true);
        assert_eq!(resp["delta_count"], 24);

        let installed = synced.lock().unwrap().clone().expect("synced state");
        assert_eq!(installed.deltas.len(), 24);
        for gh in 0..total_heads {
            let key = crate::engram::EngramRowKey {
                layer_idx: 1,
                head_idx: gh as u16,
                row_index: head_bounds[gh].0 + 5,
            };
            assert!(
                installed.deltas.contains_key(&key),
                "missing translated global row for head {gh} (row={})",
                key.row_index
            );
        }
        let dampen_key = crate::engram::EngramRowKey {
            layer_idx: 1,
            head_idx: 23,
            row_index: head_bounds[23].0 + 9,
        };
        assert_eq!(installed.untrusted_dampen.get(&dampen_key).copied(), Some(0.0));

        // Reject mutually exclusive row_index + head_offset and OOB head_offset!
        for bad in [
            json!({"deltas": [{"layer": 1, "head": 0, "row_index": 5, "head_offset": 5, "delta": vec![0.1_f32; 16]}]}),
            json!({"deltas": [{"layer": 1, "head": 0, "head_offset": primes[0], "delta": vec![0.1_f32; 16]}]}),
            json!({"deltas": [{"layer": 1, "head": 24, "head_offset": 0, "delta": vec![0.1_f32; 16]}]}),
            json!({"deltas": [{"layer": 1, "head": 0, "delta": vec![0.1_f32; 16]}]}),
        ] {
            let req: EngramOverlayRequest = serde_json::from_value(bad).unwrap();
            assert!(
                mgr.apply_engram_overlay_with_sync(req, &|_| Ok(())).is_err(),
                "invalid head/row spec must fail closed"
            );
        }
    }

    #[tokio::test]
    async fn untrusted_image_indices_admin_gate_moonvit_span_union_and_kv_isolation() {
        // [P1-1] Verify `untrusted_image_indices`:
        // 1) Rejected with 403 Forbidden on public non-admin listener (`AdminListenerEnabled(false)`).
        // 2) On loopback admin listener (`AdminListenerEnabled(true)`), resolves exact MoonViT
        //    image patch token spans, unions them with explicit `untrusted_spans`, rejects OOB
        //    indices with 400, and isolates PrefixHistory KV cache from clean requests!
        use crate::frontend::images::{ImageLimits, ImageProcessor, ImageSettings};
        use crate::frontend::{
            Asset, Frontend, FrontendAssets, FrontendSettings, PromptEncoder, TemplateEncoding,
            TokenizerSettings,
        };
        use crate::model::contract::{ImageLayoutKind, ImageTokenLayout};

        let mut png = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut png, 64, 64);
            encoder.set_color(png::ColorType::Rgb);
            encoder.set_depth(png::BitDepth::Eight);
            encoder
                .write_header()
                .unwrap()
                .write_image_data(&vec![127; 64 * 64 * 3])
                .unwrap();
        }
        let data_url = format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(&png)
        );
        let processor = Arc::new(
            ImageProcessor::load(ImageSettings::Moonvit {}, ImageLimits::default()).unwrap(),
        );
        let geom = processor.geometry(64, 64).unwrap();
        assert!(geom.tokens > 1);

        // Build a MoonViT-enabled Frontend (using the Kimi/MoonViT segmented template).
        let template =
            include_str!("../../tests/fixtures/templates/kimi3/chat_template.jinja");
        let tok_dir = std::env::temp_dir().join(format!(
            "flare-moonvit-img-idx-{}-{}",
            std::process::id(),
            super::super::run_id()
        ));
        std::fs::create_dir_all(&tok_dir).unwrap();
        let mut alphabet: Vec<_> = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet()
            .into_iter()
            .collect();
        alphabet.sort_unstable();
        let vocabulary: tokenizers::models::bpe::Vocab = alphabet
            .into_iter()
            .enumerate()
            .map(|(id, ch)| (ch.to_string(), id as u32))
            .collect();
        let mut tokenizer = tokenizers::Tokenizer::new(
            tokenizers::models::bpe::BPE::builder()
                .vocab_and_merges(vocabulary, vec![])
                .build()
                .unwrap(),
        );
        tokenizer.with_pre_tokenizer(Some(
            tokenizers::pre_tokenizers::byte_level::ByteLevel::new(false, true, false),
        ));
        tokenizer.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
        tokenizer
            .add_special_tokens(
                [
                    "<|im_system|>",
                    "<|im_user|>",
                    "<|im_assistant|>",
                    "<|im_middle|>",
                    "<|im_end|>",
                    "<|media_start|>",
                    "<|media_content|>",
                    "<|media_pad|>",
                    "<|media_end|>",
                    "<think>",
                    "</think>",
                ]
                .map(|s| tokenizers::AddedToken::from(s, true)),
            )
            .unwrap();
        let eos = tokenizer.token_to_id("<|im_end|>").unwrap();
        let media_pad = tokenizer.token_to_id("<|media_pad|>").unwrap();
        let tok_raw = tokenizer.to_string(false).unwrap().into_bytes();
        let tok_path = tok_dir.join("tokenizer.json");
        let tpl_path = tok_dir.join("chat_template.jinja");
        std::fs::write(&tok_path, &tok_raw).unwrap();
        std::fs::write(&tpl_path, template.as_bytes()).unwrap();
        let frontend = Arc::new(
            Frontend::load_with_settings(
                FrontendAssets {
                    tokenizer: Asset {
                        path: tok_path,
                        sha256: format!("{:x}", Sha256::digest(&tok_raw)),
                        range: None,
                    },
                    tokens: TokenizerSettings::default(),
                    chat_template: Some(Asset {
                        path: tpl_path,
                        sha256: format!("{:x}", Sha256::digest(template.as_bytes())),
                        range: None,
                    }),
                },
                serde_json::Map::new(),
                &FrontendSettings {
                    prompt_encoder: PromptEncoder::Jinja,
                    image_placeholder_token_id: Some(media_pad),
                    tokenizer: TokenizerSettings::default(),
                    eos_token_ids: vec![eos],
                    template_encoding: TemplateEncoding::TokenSegments,
                    image: None,
                    video: None,
                },
            )
            .unwrap(),
        );
        let _ = std::fs::remove_dir_all(&tok_dir);

        let mut model_cfg = crate::model::ModelConfig {
            completion_token_capacity: 16,
            max_top_logprobs: 0,
            logprob_token_id_capacity: 0,
            prepared_sequence_tokens: 4096,
            contract: crate::model::PreparedContract {
                vocabulary: frontend.tokenizer().get_vocab_size(true),
                input_vocabulary: frontend.tokenizer().get_vocab_size(true),
                ..crate::model::testing::metadata()
            },
            identity: [0; 32],
            model_id: "test-moonvit".into(),
            limits: crate::scheduler::SchedulerLimits {
                request_slots: 4,
                max_active: 3,
                max_sequence_tokens: 4096,
                prefill_chunk_size: 64,
                pages: 32,
                snapshots: 8,
            },
            eos_token_ids: vec![eos],
            sampling_ranges: Default::default(),
            sampling_defaults: crate::model::SamplingParameters::default(),
            max_new_tokens: 16,
            speculative_widths: vec![],
            speculative_fixed_width: None,
            speculative_token_capacity: 64,
            decode_weight_bytes: 0,
            device_pages: None,
        };
        model_cfg.contract.vision = crate::model::VisionCapabilities {
            feature_slots: 2,
            features_per_request: geom.tokens * 2,
            max_images: 2,
            patches_per_feature: 4,
            patch_capacities: vec![geom.patches],
            patch_features: 0,
        };
        model_cfg.contract.frontend.image_layout = Some(ImageLayoutKind::Moonvit);
        model_cfg.contract.frontend.position_dimensions = 0;
        model_cfg.contract.frontend.image_tokens = Some(ImageTokenLayout {
            feature_token: media_pad,
            video_feature_token: None,
            span: None,
        });
        model_cfg.contract.frontend.rejected_tokens.clear();
        let compiler = crate::grammar::GrammarCompiler::new(
            frontend.tokenizer(),
            model_cfg.contract.vocabulary,
            &model_cfg.eos_token_ids,
            &[],
        )
        .unwrap();

        // 1. Decode `/v1/chat/completions` with `untrusted_image_indices: [0]` + explicit span `[0, 2]`.
        let chat_body = json!({
            "model": "test-moonvit",
            "max_tokens": 2,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": "describe this image"}
                ]
            }],
            "untrusted_spans": [[0, 2]],
            "untrusted_image_indices": [0]
        });
        let decoded = super::super::protocol::decode(
            super::super::protocol::Protocol::Chat,
            chat_body,
            false,
        )
        .unwrap();
        assert_eq!(decoded.request.options.untrusted_image_indices, vec![0]);

        // 2. Anti-spoofing gate rejects `untrusted_image_indices` on public callers (403 Forbidden)!
        let pub_err = validate_client_lab_controls_with_images(
            false,
            false,
            !decoded.request.options.untrusted_image_indices.is_empty(),
            &CoreParameters::new(),
        )
        .unwrap_err();
        assert_eq!(pub_err.0, StatusCode::FORBIDDEN);
        // Loopback admin passes!
        assert!(
            validate_client_lab_controls_with_images(
                true,
                true,
                !decoded.request.options.untrusted_image_indices.is_empty(),
                &CoreParameters::new(),
            )
            .is_ok()
        );

        // 3. `prepare_inference` extracts the exact MoonViT image patch span and unions it
        //    with `untrusted_spans` via `canonicalize_untrusted_spans`!
        let prepared = super::super::request::prepare_inference(
            &frontend,
            Some(&processor),
            &compiler,
            &model_cfg,
            &decoded.request,
            0,
            false,
        )
        .unwrap();
        assert_eq!(prepared.prompt.conditioned_inputs.len(), 1);
        let img_span = &prepared.prompt.conditioned_inputs[0].token_span;
        assert!(img_span.len() >= geom.tokens);
        assert_eq!(
            prepared.prompt.data.vision_token_indices[img_span.clone()]
                .iter()
                .filter(|&&idx| idx >= 0)
                .count(),
            geom.tokens
        );
        assert_eq!(
            prepared.prompt.untrusted_spans,
            vec![[0, 2], [img_span.start as u32, img_span.end as u32]]
        );

        // Out-of-range image index fails closed with AdmissionError::Invalid (400)!
        let mut oob_req = decoded.request.clone();
        oob_req.options.untrusted_image_indices = vec![1];
        let oob_err = super::super::request::prepare_inference(
            &frontend,
            Some(&processor),
            &compiler,
            &model_cfg,
            &oob_req,
            0,
            false,
        )
        .err()
        .expect("OOB untrusted_image_indices must fail closed");
        assert!(matches!(oob_err, Error::Admission(AdmissionError::Invalid(_))));

        // 4. OverlayDigest isolates KV PrefixHistory between untrusted image and clean image!
        let overlay_mgr = OverlayManager::new(
            OverlayGeometry {
                world_size: 1,
                untrusted_spans: Some(UntrustedSpanGeometry {
                    request_capacity: 4,
                    max_spans: MAX_UNTRUSTED_SPANS,
                    total_vram_bytes: 0,
                }),
                ..Default::default()
            },
            None,
            || Ok(None),
        )
        .unwrap();
        let (d_untrusted, _) = overlay_mgr
            .acquire_request_binding(
                &model_cfg,
                &CoreParameters::new(),
                &prepared.prompt.untrusted_spans,
            )
            .unwrap();
        let (d_clean, _) = overlay_mgr
            .acquire_request_binding(&model_cfg, &CoreParameters::new(), &[])
            .unwrap();
        assert!(d_untrusted.untrusted_spans_digest.is_some());
        assert!(d_clean.is_empty());
        assert_ne!(d_untrusted, d_clean);

        // 5. Public HTTP listener returns 403 on `/v1/chat/completions` with `untrusted_image_indices`!
        let (lab_state, lab_rt, _, _, _, _) = build_lab_v1_test_harness(1, 4, 2, 8);
        let pub_tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let pub_addr = pub_tcp.local_addr().unwrap();
        let pub_listener = super::super::listener::HttpListener::new(pub_tcp);
        let pub_app = super::super::router(lab_state.clone(), &[], 1024 * 1024)
            .layer(axum::Extension(super::super::AdminListenerEnabled(false)))
            .into_make_service_with_connect_info::<super::super::listener::PeerAddr>();
        let pub_task = tokio::spawn(async move {
            let _ = axum::serve(pub_listener, pub_app).await;
        });
        let spoof_body = json!({
            "model": "test-ds41-base",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 1,
            "untrusted_image_indices": [0]
        })
        .to_string();
        let (status, resp) = tokio::task::spawn_blocking(move || {
            http_request_raw(
                pub_addr,
                "POST",
                "/v1/chat/completions",
                Some("application/json"),
                spoof_body.as_bytes(),
            )
        })
        .await
        .unwrap();
        assert_eq!(status, 403, "public listener must reject untrusted_image_indices: {resp}");
        pub_task.abort();
        let _ = pub_task.await;
        let _ = lab_rt.close();
    }

    #[test]
    fn parse_and_shard_native_blocks_format_matches_peft_layout() {
        let buffers = build_overlay_buffers(2, 4, 8, 2, 2, 16, 12, 8, 32, 16, 16);
        let geom = OverlayGeometry::discover(&buffers, 2, 1024).unwrap();
        let lora_geom = geom.lora.as_ref().unwrap();
        assert_eq!(
            lora_geom.projections[LoraProjection::WqA.id()]
                .as_ref()
                .unwrap()
                .in_global,
            16
        );
        assert_eq!(
            lora_geom.projections[LoraProjection::SharedW2.id()]
                .as_ref()
                .unwrap()
                .in_global,
            16
        );

        // Build identical logical matrices in PEFT (`[r, in]`, `[out, r]`) vs native (`[in, r]`, `[r, out]`).
        let rank = 4usize;
        let mut a_peft = vec![0.0_f32; rank * 16];
        let mut a_native = vec![0.0_f32; 16 * rank];
        for r in 0..rank {
            for i in 0..16 {
                let v = ((r * 17 + i) as f32) * 0.125 - 1.0;
                a_peft[r * 16 + i] = v;
                a_native[i * rank + r] = v;
            }
        }
        let mut b_peft = vec![0.0_f32; 12 * rank];
        let mut b_native = vec![0.0_f32; rank * 12];
        for o in 0..12 {
            for r in 0..rank {
                let v = ((o * 7 + r) as f32) * 0.0625 - 0.5;
                b_peft[o * rank + r] = v;
                b_native[r * 12 + o] = v;
            }
        }
        let f32_bytes = |vals: &[f32]| -> Vec<u8> {
            vals.iter().flat_map(|v| v.to_le_bytes()).collect()
        };

        let st_peft = build_safetensors_bytes(&[
            ("layers.2.attn.linears.wq_a.lora_A.weight", "F32", &[rank, 16], &f32_bytes(&a_peft)),
            ("layers.2.attn.linears.wq_a.lora_B.weight", "F32", &[12, rank], &f32_bytes(&b_peft)),
        ]);
        let st_native = build_safetensors_bytes(&[
            ("blocks.2.attn.linears.wq_a.lora_a", "F32", &[16, rank], &f32_bytes(&a_native)),
            ("blocks.2.attn.linears.wq_a.lora_b", "F32", &[rank, 12], &f32_bytes(&b_native)),
        ]);
        let st_model_blocks = build_safetensors_bytes(&[
            ("model.blocks.2.attn.linears.wq_a.lora_a", "F32", &[16, rank], &f32_bytes(&a_native)),
            ("model.blocks.2.attn.linears.wq_a.lora_b", "F32", &[rank, 12], &f32_bytes(&b_native)),
        ]);
        let cfg = AdapterConfig {
            r: Some(rank),
            rank: Some(rank),
            lora_alpha: Some(8.0),
            lora_scale: Some(2.0),
            ..Default::default()
        };

        let parsed_peft = parse_and_validate_safetensors(&st_peft, Some(&cfg), lora_geom).unwrap();
        let parsed_native =
            parse_and_validate_safetensors(&st_native, Some(&cfg), lora_geom).unwrap();
        let parsed_model_blocks =
            parse_and_validate_safetensors(&st_model_blocks, Some(&cfg), lora_geom).unwrap();
        assert_eq!(parsed_peft.pairs.len(), 1);
        assert_eq!(parsed_native.pairs.len(), 1);
        assert_eq!(parsed_model_blocks.pairs.len(), 1);
        assert_eq!(parsed_peft.pairs[0].a_bf16, parsed_native.pairs[0].a_bf16);
        assert_eq!(parsed_peft.pairs[0].b_bf16, parsed_native.pairs[0].b_bf16);
        assert_eq!(parsed_peft.pairs[0].a_bf16, parsed_model_blocks.pairs[0].a_bf16);
        assert_eq!(parsed_peft.pairs[0].b_bf16, parsed_model_blocks.pairs[0].b_bf16);
        assert_eq!(parsed_peft.pairs[0].peft_scale, 2.0);
        assert_eq!(parsed_native.pairs[0].peft_scale, 2.0);

        let uploads_peft = shard_adapter_for_ranks(&parsed_peft, lora_geom, 0).unwrap();
        let uploads_native = shard_adapter_for_ranks(&parsed_native, lora_geom, 0).unwrap();
        let uploads_model_blocks =
            shard_adapter_for_ranks(&parsed_model_blocks, lora_geom, 0).unwrap();
        assert_eq!(uploads_peft, uploads_native);
        assert_eq!(uploads_peft, uploads_model_blocks);

        // `blocks.<L>` keys resolve in `alpha_pattern` and `rank_pattern`, and `rank` + direct `lora_scale` work.
        let mut alpha_pat = BTreeMap::new();
        alpha_pat.insert("blocks.2.attn.linears.wq_a".to_owned(), 12.0_f32);
        let mut rank_pat = BTreeMap::new();
        rank_pat.insert("blocks.2.attn.linears.wq_a".to_owned(), rank);
        let blocks_pat_cfg = AdapterConfig {
            alpha_pattern: alpha_pat,
            rank_pattern: rank_pat,
            ..Default::default()
        };
        let parsed_pat =
            parse_and_validate_safetensors(&st_native, Some(&blocks_pat_cfg), lora_geom).unwrap();
        assert_eq!(parsed_pat.pairs[0].peft_scale, 3.0);

        let direct_scale_cfg = AdapterConfig {
            rank: Some(rank),
            lora_scale: Some(1.5),
            ..Default::default()
        };
        let parsed_direct =
            parse_and_validate_safetensors(&st_native, Some(&direct_scale_cfg), lora_geom).unwrap();
        assert_eq!(parsed_direct.pairs[0].peft_scale, 1.5);

        // Unsupported `fan_in_fan_out` and `use_dora` configs fail closed.
        let fifo_cfg = AdapterConfig {
            fan_in_fan_out: Some(true),
            ..Default::default()
        };
        assert!(parse_and_validate_safetensors(&st_native, Some(&fifo_cfg), lora_geom).is_err());
        let dora_cfg = AdapterConfig {
            use_dora: Some(true),
            ..Default::default()
        };
        assert!(parse_and_validate_safetensors(&st_native, Some(&dora_cfg), lora_geom).is_err());

        // Mixed PEFT A + native B on the same projection must fail closed.
        let st_mixed = build_safetensors_bytes(&[
            ("layers.2.attn.linears.wq_a.lora_A.weight", "F32", &[rank, 16], &f32_bytes(&a_peft)),
            ("blocks.2.attn.linears.wq_a.lora_b", "F32", &[rank, 12], &f32_bytes(&b_native)),
        ]);
        assert!(parse_and_validate_safetensors(&st_mixed, Some(&cfg), lora_geom).is_err());

        // Hybrid `blocks.<L>...lora_A.weight` keys must fail closed.
        let st_hybrid = build_safetensors_bytes(&[
            ("blocks.2.attn.linears.wq_a.lora_A.weight", "F32", &[rank, 16], &f32_bytes(&a_peft)),
            ("blocks.2.attn.linears.wq_a.lora_B.weight", "F32", &[12, rank], &f32_bytes(&b_peft)),
        ]);
        assert!(parse_and_validate_safetensors(&st_hybrid, Some(&cfg), lora_geom).is_err());
    }

    #[tokio::test]
    async fn admin_overlay_routes_enforce_admin_authorize_fail_closed_and_json_safety() {
        let (base_state, runtime, _, _, _, _) = build_lab_v1_test_harness(2, 2, 4, 16);

        let build_state_with_keys = |api_key: Option<&str>, admin_key: Option<&str>| {
            Arc::new(HttpState {
                first_response: Arc::clone(&base_state.first_response),
                log_to_stderr: false,
                runtime: base_state.runtime.clone(),
                capabilities: Arc::clone(&base_state.capabilities),
                frontend: Arc::clone(&base_state.frontend),
                images: None,
                frontend_slots: Arc::new(tokio::sync::Semaphore::new(2)),
                ingress_slots: Arc::new(tokio::sync::Semaphore::new(8)),
                control_slots: Arc::new(tokio::sync::Semaphore::new(16)),
                telemetry_slots: Arc::new(tokio::sync::Semaphore::new(16)),
                websockets: Arc::default(),
                max_body_bytes: 2 * 1024 * 1024,
                frontend_capacity: 2,
                ingress_capacity: 8,
                run: super::super::run_id(),
                ids: Default::default(),
                api_key: api_key.map(str::to_owned),
                allowed_origins: Vec::new(),
                admin_api_key: admin_key.map(str::to_owned),
                allow_unauthenticated_admin: false,
                owner_header: None,
                enable_grpc_continuations: false,
                videos: None,
                voice_store: None,
                responses: Arc::new(super::super::responses::ResponseStore::default()),
                continuations: Arc::new(super::super::continuations::ContinuationStore::default()),
                served_names: Vec::new(),
                thinking_token_budget: None,
                thinking_loop_guard: super::super::ThinkingLoopGuardMode::Off,
                alias_thinking_loop_guards: std::collections::BTreeMap::new(),
                context_hint: String::new(),
                capacity_hint: String::new(),
                response_model: base_state.response_model.clone(),
                aliases: Arc::clone(&base_state.aliases),
                overlays: Arc::clone(&base_state.overlays),
                observatory: Arc::clone(&base_state.observatory),
                started: Instant::now(),
                generated: Mutex::new(VecDeque::new()),
                accepting: Mutex::new(true),
                sleep_paused_admission: std::sync::atomic::AtomicBool::new(false),
                sleep_on_idle: None,
                sleep_on_idle_level: crate::execution::IdleSleepLevel::Level1,
                wake_on_request: false,
                last_activity_ms: std::sync::atomic::AtomicU64::new(0),
                shutdown_tx: tokio::sync::watch::channel(false).0,
                admin_lock: Arc::new(tokio::sync::Mutex::new(())),
                in_flight_wake: Mutex::new(None),
                chat_prefixes: Mutex::new(super::super::http::ChatPrefixCache::default()),
            traces: Arc::new(super::super::traces::TraceStore::default()),
            streams: Arc::new(crate::stream::StreamManager::default()),
            qos: None,
            })
        };

        let routes: [(&str, &str, &[u8]); 5] = [
            ("GET", "/admin/loras", b""),
            ("GET", "/admin/steering", b""),
            ("GET", "/admin/router_bias", b""),
            ("GET", "/admin/engram_overlay", b""),
            ("GET", "/admin/lexotomy", b""),
        ];

        // 1) Configured serving key + dedicated admin key: unauth -> 401, serving key -> 401, admin key -> 200.
        let authed_state = build_state_with_keys(Some("serving-key"), Some("dedicated-admin-key"));
        let tcp1 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr1 = tcp1.local_addr().unwrap();
        let listener1 = super::super::listener::HttpListener::new(tcp1);
        let app1 = admin_router(authed_state);
        let task1 = tokio::spawn(super::super::listener::serve_http(
            listener1,
            app1,
            std::future::pending::<()>(),
        ));

        for (method, path, body) in routes {
            let (st_noauth, _) = tokio::task::spawn_blocking(move || {
                http_request_raw_with_auth(addr1, method, path, None, None, body)
            })
            .await
            .unwrap();
            assert_eq!(st_noauth, 401, "expected 401 unauth on {method} {path}");

            let (st_serving, _) = tokio::task::spawn_blocking(move || {
                http_request_raw_with_auth(
                    addr1,
                    method,
                    path,
                    None,
                    Some("Bearer serving-key"),
                    body,
                )
            })
            .await
            .unwrap();
            assert_eq!(
                st_serving, 401,
                "expected 401 serving key rejected on {method} {path}"
            );

            let (st_admin, _) = tokio::task::spawn_blocking(move || {
                http_request_raw_with_auth(
                    addr1,
                    method,
                    path,
                    None,
                    Some("Bearer dedicated-admin-key"),
                    body,
                )
            })
            .await
            .unwrap();
            assert_eq!(st_admin, 200, "expected 200 admin key on {method} {path}");
        }

        // Deeply nested JSON on POST /admin/steering is rejected by validate_json_safety before serde parse.
        let deep_json = format!(
            "{}0{}",
            "[".repeat(crate::security::MAX_JSON_NESTING_DEPTH + 16),
            "]".repeat(crate::security::MAX_JSON_NESTING_DEPTH + 16),
        );
        let (st_deep, body_deep) = tokio::task::spawn_blocking(move || {
            http_request_raw_with_auth(
                addr1,
                "POST",
                "/admin/steering",
                Some("application/json"),
                Some("Bearer dedicated-admin-key"),
                deep_json.as_bytes(),
            )
        })
        .await
        .unwrap();
        assert_eq!(st_deep, 400, "deep JSON must fail closed: {body_deep}");
        task1.abort();

        // 2) No admin key configured + allow_unauthenticated_admin=false -> fail-closed 403 on all routes.
        let unset_state = build_state_with_keys(Some("serving-key"), None);
        let tcp2 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr2 = tcp2.local_addr().unwrap();
        let listener2 = super::super::listener::HttpListener::new(tcp2);
        let app2 = admin_router(unset_state);
        let task2 = tokio::spawn(super::super::listener::serve_http(
            listener2,
            app2,
            std::future::pending::<()>(),
        ));

        for (method, path, body) in routes {
            let (st_unset, _) = tokio::task::spawn_blocking(move || {
                http_request_raw_with_auth(
                    addr2,
                    method,
                    path,
                    None,
                    Some("Bearer serving-key"),
                    body,
                )
            })
            .await
            .unwrap();
            assert_eq!(
                st_unset, 403,
                "expected fail-closed 403 when admin key unset on {method} {path}"
            );
        }
        task2.abort();
        let _ = runtime.close();
    }

    #[tokio::test]
    async fn x_flare_trace_opt_in_recording_and_admin_traces_security_gates() {
        let (base_state, runtime, _, _, _, _) = build_lab_v1_test_harness(1, 2, 4, 16);
        let clone_state = |api_key: Option<&str>, admin_key: Option<&str>| {
            Arc::new(HttpState {
                first_response: Arc::clone(&base_state.first_response),
                log_to_stderr: false,
                runtime: base_state.runtime.clone(),
                capabilities: Arc::clone(&base_state.capabilities),
                frontend: Arc::clone(&base_state.frontend),
                images: None,
                frontend_slots: Arc::new(tokio::sync::Semaphore::new(2)),
                ingress_slots: Arc::new(tokio::sync::Semaphore::new(8)),
                control_slots: Arc::new(tokio::sync::Semaphore::new(16)),
                telemetry_slots: Arc::new(tokio::sync::Semaphore::new(16)),
                websockets: Arc::default(),
                max_body_bytes: 2 * 1024 * 1024,
                frontend_capacity: 2,
                ingress_capacity: 8,
                run: super::super::run_id(),
                ids: Default::default(),
                api_key: api_key.map(str::to_owned),
                allowed_origins: Vec::new(),
                admin_api_key: admin_key.map(str::to_owned),
                allow_unauthenticated_admin: false,
                owner_header: None,
                enable_grpc_continuations: false,
                videos: None,
                voice_store: None,
                responses: Arc::new(super::super::responses::ResponseStore::default()),
                continuations: Arc::new(super::super::continuations::ContinuationStore::default()),
                served_names: Vec::new(),
                thinking_token_budget: None,
                thinking_loop_guard: super::super::ThinkingLoopGuardMode::Off,
                alias_thinking_loop_guards: std::collections::BTreeMap::new(),
                context_hint: String::new(),
                capacity_hint: String::new(),
                response_model: base_state.response_model.clone(),
                aliases: Arc::clone(&base_state.aliases),
                overlays: Arc::clone(&base_state.overlays),
                observatory: Arc::clone(&base_state.observatory),
                started: Instant::now(),
                generated: Mutex::new(VecDeque::new()),
                accepting: Mutex::new(true),
                sleep_paused_admission: std::sync::atomic::AtomicBool::new(false),
                sleep_on_idle: None,
                sleep_on_idle_level: crate::execution::IdleSleepLevel::Level1,
                wake_on_request: false,
                last_activity_ms: std::sync::atomic::AtomicU64::new(0),
                shutdown_tx: tokio::sync::watch::channel(false).0,
                admin_lock: Arc::new(tokio::sync::Mutex::new(())),
                in_flight_wake: Mutex::new(None),
                chat_prefixes: Mutex::new(super::super::http::ChatPrefixCache::default()),
                traces: Arc::clone(&base_state.traces),
                streams: Arc::new(crate::stream::StreamManager::default()),
                qos: None,
            })
        };

        let state = clone_state(Some("serving-key"), Some(TEST_ADMIN_KEY));
        let app = super::super::router(state.clone(), &[], 2 * 1024 * 1024)
            .merge(super::super::traces::admin_router(state.clone()))
            .layer(axum::Extension(super::super::AdminListenerEnabled(true)));
        let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = tcp.local_addr().unwrap();
        let listener = super::super::listener::HttpListener::new(tcp);
        let server_task = tokio::spawn(super::super::listener::serve_http(
            listener,
            app,
            std::future::pending::<()>(),
        ));

        let send_post = |path: &'static str,
                         auth: &'static str,
                         extra_hdr: Option<&'static str>,
                         payload: Vec<u8>| {
            tokio::task::spawn_blocking(move || {
                let mut sock = TcpStream::connect(addr).unwrap();
                sock.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
                let mut req = format!(
                    "POST {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nAuthorization: {auth}\r\nContent-Type: application/json\r\n"
                );
                if let Some(h) = extra_hdr {
                    req.push_str(h);
                    req.push_str("\r\n");
                }
                req.push_str(&format!("Content-Length: {}\r\n\r\n", payload.len()));
                sock.write_all(req.as_bytes()).unwrap();
                sock.write_all(&payload).unwrap();
                let mut resp = Vec::new();
                sock.read_to_end(&mut resp).unwrap();
                let split = resp.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
                let head = std::str::from_utf8(&resp[..split]).unwrap();
                let mut lines = head.lines();
                let status: u16 = lines
                    .next()
                    .unwrap()
                    .split_whitespace()
                    .nth(1)
                    .unwrap()
                    .parse()
                    .unwrap();
                let mut headers = HashMap::new();
                for line in lines {
                    if let Some((k, v)) = line.split_once(':') {
                        headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_owned());
                    }
                }
                (status, headers)
            })
        };

        let admin_auth: &'static str = Box::leak(format!("Bearer {TEST_ADMIN_KEY}").into_boxed_str());

        // 0. [P0-1] Regular serving key on loopback AdminListenerEnabled(true) MUST NOT gain
        //    admin privilege (untrusted_spans rejected with 403), while distinct admin_api_key
        //    passes authorize AND succeeds with 200!
        let spoof_spans = serde_json::to_vec(&json!({
            "model": state.response_model,
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 1,
            "untrusted_spans": [[0, 1]],
            "stream": false
        }))
        .unwrap();
        let (st_serving_spoof, _) = send_post(
            "/v1/chat/completions",
            "Bearer serving-key",
            None,
            spoof_spans.clone(),
        )
        .await
        .unwrap();
        assert_eq!(
            st_serving_spoof, 403,
            "regular serving key on loopback must NOT get admin_authorized=true"
        );
        let (st_admin_ok, _) = send_post(
            "/v1/chat/completions",
            admin_auth,
            None,
            spoof_spans,
        )
        .await
        .unwrap();
        assert_eq!(
            st_admin_ok, 200,
            "dedicated admin_api_key on loopback must pass authorize and allow lab controls"
        );
        assert_eq!(state.traces.len(), 0);

        // 1. [P2-3] Regular serving key with X-Flare-Trace: 1 MUST NOT record traces or return
        //    X-Flare-Request-Id (prevents non-admin callers from churning the admin TraceStore).
        let body_no_trace = serde_json::to_vec(&json!({
            "model": state.response_model,
            "prompt": "hello",
            "max_tokens": 2,
            "stream": false
        }))
        .unwrap();
        let (st_serving_trace, hdrs_serving_trace) = send_post(
            "/v1/completions",
            "Bearer serving-key",
            Some("X-Flare-Trace: 1"),
            body_no_trace.clone(),
        )
        .await
        .unwrap();
        assert_eq!(st_serving_trace, 200);
        assert!(!hdrs_serving_trace.contains_key("x-flare-request-id"));
        assert_eq!(state.traces.len(), 0);

        // Admin key omitting X-Flare-Trace also records 0 entries and omits X-Flare-Request-Id.
        let (st_no, hdrs_no) = send_post("/v1/completions", admin_auth, None, body_no_trace)
            .await
            .unwrap();
        assert_eq!(st_no, 200);
        assert!(!hdrs_no.contains_key("x-flare-request-id"));
        assert_eq!(state.traces.len(), 0);

        // 2. Admin key with X-Flare-Trace: 1 on /v1/completions returns X-Flare-Request-Id and records trace.
        let body_trace = serde_json::to_vec(&json!({
            "model": state.response_model,
            "prompt": "hello",
            "max_tokens": 2,
            "stream": false
        }))
        .unwrap();
        let (st_yes, hdrs_yes) =
            send_post("/v1/completions", admin_auth, Some("X-Flare-Trace: 1"), body_trace)
                .await
                .unwrap();
        assert_eq!(st_yes, 200);
        let trace_id = hdrs_yes
            .get("x-flare-request-id")
            .expect("expected X-Flare-Request-Id header")
            .clone();
        assert!(trace_id.starts_with("cmpl-"));
        assert_eq!(state.traces.len(), 1);

        // 3. Streaming /v1/chat/completions with admin key + X-Flare-Trace: 1 records trace before stream closes.
        let body_chat = serde_json::to_vec(&json!({
            "model": state.response_model,
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 2,
            "stream": true
        }))
        .unwrap();
        let (st_chat, hdrs_chat) = send_post(
            "/v1/chat/completions",
            admin_auth,
            Some("X-Flare-Trace: 1"),
            body_chat,
        )
        .await
        .unwrap();
        assert_eq!(st_chat, 200);
        let chat_trace_id = hdrs_chat
            .get("x-flare-request-id")
            .expect("expected X-Flare-Request-Id header on streaming chat")
            .clone();
        assert!(chat_trace_id.starts_with("chatcmpl-"));
        assert_eq!(state.traces.len(), 2);

        // 4. GET /admin/traces & GET /admin/traces/{id} enforce admin_authorize (401 unauth, 401 serving key, 200 admin key).
        for path in [
            "/admin/traces".to_owned(),
            format!("/admin/traces/{trace_id}"),
        ] {
            let p1 = path.clone();
            let (st_u, _) = tokio::task::spawn_blocking(move || {
                http_request_raw_with_auth(addr, "GET", &p1, None, None, b"")
            })
            .await
            .unwrap();
            assert_eq!(st_u, 401, "expected 401 unauth on {path}");
            let p2 = path.clone();
            let (st_s, _) = tokio::task::spawn_blocking(move || {
                http_request_raw_with_auth(addr, "GET", &p2, None, Some("Bearer serving-key"), b"")
            })
            .await
            .unwrap();
            assert_eq!(st_s, 401, "expected 401 serving key rejected on {path}");
        }

        let (st_list, list_json) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "GET", "/admin/traces?limit=10", None, b"")
        })
        .await
        .unwrap();
        assert_eq!(st_list, 200);
        assert_eq!(list_json["count"], 2);
        assert_eq!(list_json["capacity"], 1024);
        assert_eq!(list_json["traces"][0]["request_id"], chat_trace_id);
        assert_eq!(list_json["traces"][1]["request_id"], trace_id);

        let get_path = format!("/admin/traces/{trace_id}");
        let (st_get, rec) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "GET", &get_path, None, b"")
        })
        .await
        .unwrap();
        assert_eq!(st_get, 200);
        assert_eq!(rec["request_id"], trace_id);
        assert_eq!(rec["model"], state.response_model);
        assert!(rec["prompt_tokens"].as_u64().unwrap() >= 1);
        assert!(rec["total_ms"].as_f64().unwrap() >= 0.0);
        assert!(rec["mean_accept_len"].as_f64().unwrap().is_finite());

        let (st_missing, _) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "GET", "/admin/traces/nonexistent-id", None, b"")
        })
        .await
        .unwrap();
        assert_eq!(st_missing, 404);

        // 5. Fail-closed 403 on /admin/traces when admin_api_key is unset.
        let unset_state = clone_state(Some("serving-key"), None);
        let tcp_unset = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr_unset = tcp_unset.local_addr().unwrap();
        let listener_unset = super::super::listener::HttpListener::new(tcp_unset);
        let unset_task = tokio::spawn(super::super::listener::serve_http(
            listener_unset,
            super::super::traces::admin_router(unset_state),
            std::future::pending::<()>(),
        ));
        let (st_unset, _) = tokio::task::spawn_blocking(move || {
            http_request_raw_with_auth(
                addr_unset,
                "GET",
                "/admin/traces",
                None,
                Some("Bearer serving-key"),
                b"",
            )
        })
        .await
        .unwrap();
        assert_eq!(st_unset, 403);

        unset_task.abort();
        server_task.abort();
        let _ = runtime.close();
    }

    #[test]
    fn safetensors_json_depth_guard_and_steering_num_streams_bounds() {
        // [P2-2] Deeply nested JSON inside a safetensors header fails closed via parse_admin_json_error.
        let bufs = build_overlay_buffers(2, 2, 8, 1, 0, 8, 4, 2, 8, 4, 4);
        let geom = OverlayGeometry::discover(&bufs, 1, 128).unwrap();
        let lora_geom = geom.lora.expect("lora geometry");
        let depth = crate::security::MAX_JSON_NESTING_DEPTH + 16;
        let deep_header = format!("{{\"a\":{}0{}}}", "[".repeat(depth), "]".repeat(depth));
        let mut st_bytes = Vec::with_capacity(8 + deep_header.len());
        st_bytes.extend_from_slice(&(deep_header.len() as u64).to_le_bytes());
        st_bytes.extend_from_slice(deep_header.as_bytes());
        let err = parse_and_validate_safetensors(&st_bytes, None, &lora_geom).unwrap_err();
        assert!(
            matches!(err, Error::Admission(AdmissionError::Invalid(_))),
            "expected AdmissionError::Invalid for deeply nested safetensors header, got {err:?}"
        );

        // [P2-3] discover_steering_geometry rejects num_streams > 32 (single- and multi-profile)
        // and accepts num_streams == 32 cleanly.
        let make_steer_bufs = |profiles: Option<usize>, streams: usize| {
            let mut v = Vec::new();
            match profiles {
                None => {
                    v.push(make_buffer("obs_steer_flags", Dtype::Int32, vec![2], 0x1000));
                    v.push(make_buffer("obs_steer_ablate_dirs", Dtype::Float32, vec![2, 4], 0x2000));
                    v.push(make_buffer("obs_steer_ablate_meta", Dtype::Int32, vec![2, 4], 0x3000));
                    v.push(make_buffer("obs_steer_ablate_betas", Dtype::Float32, vec![2, streams], 0x4000));
                    v.push(make_buffer("obs_steer_add_mask", Dtype::Int32, vec![2], 0x5000));
                    v.push(make_buffer("obs_steer_add_plain", Dtype::Float32, vec![2, streams, 4], 0x6000));
                    v.push(make_buffer("obs_steer_add_rms", Dtype::Float32, vec![2, streams, 4], 0x7000));
                }
                Some(p) => {
                    v.push(make_buffer("obs_steer_global_active", Dtype::Int32, vec![1], 0x0800));
                    v.push(make_buffer("obs_steer_flags", Dtype::Int32, vec![p, 2], 0x1000));
                    v.push(make_buffer("obs_steer_ablate_dirs", Dtype::Float32, vec![p, 2, 4], 0x2000));
                    v.push(make_buffer("obs_steer_ablate_meta", Dtype::Int32, vec![p, 2, 4], 0x3000));
                    v.push(make_buffer("obs_steer_ablate_betas", Dtype::Float32, vec![p, 2, streams], 0x4000));
                    v.push(make_buffer("obs_steer_add_mask", Dtype::Int32, vec![p, 2], 0x5000));
                    v.push(make_buffer("obs_steer_add_plain", Dtype::Float32, vec![p, 2, streams, 4], 0x6000));
                    v.push(make_buffer("obs_steer_add_rms", Dtype::Float32, vec![p, 2, streams, 4], 0x7000));
                }
            }
            v
        };
        assert_eq!(
            discover_steering_geometry(&make_steer_bufs(None, 32))
                .unwrap()
                .unwrap()
                .num_streams,
            32
        );
        assert!(discover_steering_geometry(&make_steer_bufs(None, 33)).is_err());
        assert_eq!(
            discover_steering_geometry(&make_steer_bufs(Some(4), 32))
                .unwrap()
                .unwrap()
                .num_streams,
            32
        );
        assert!(discover_steering_geometry(&make_steer_bufs(Some(4), 33)).is_err());
    }

    #[tokio::test]
    async fn delete_lora_returns_409_conflict_when_static_alias_locks_slot() {
        let world_size = 1usize;
        let (config, manifest, frontend) = test_overlay_model_and_manifest(world_size);
        let capabilities = Arc::new(
            crate::model::CoreCapabilities::from_contract(&config.contract, &manifest).unwrap(),
        );
        let upload_log = Arc::new(Mutex::new(Vec::new()));
        let rank0_store = Arc::new(Mutex::new(HashMap::new()));
        let hold_frame = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let submitted_frames = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let log_clone = upload_log.clone();
        let store_clone = rank0_store.clone();
        let hold_clone = hold_frame.clone();
        let submitted_clone = submitted_frames.clone();
        let runtime = Arc::new(
            super::super::ModelRuntime::start_with_executor(
                manifest,
                config.clone(),
                8,
                64,
                frontend.clone(),
                crate::scheduler::PolicyConfig::default(),
                crate::scheduler::DiffusionPolicyConfig::default(),
                move |m| {
                    let cap = m.request_capacity();
                    Ok(MockOverlayExecutor {
                        manifest: m,
                        world_size,
                        next_fence: 1,
                        outstanding: VecDeque::new(),
                        slot_consumed: vec![0; cap],
                        slot_generated: vec![0; cap],
                        submitted_frames: submitted_clone,
                        hold_frame: hold_clone,
                        upload_log: log_clone,
                        rank0_store: store_clone,
                    })
                },
            )
            .unwrap(),
        );
        let lora_dir = std::env::temp_dir().join(format!(
            "flare-overlay-static-lock-test-{}-{}",
            std::process::id(),
            super::super::run_id()
        ));
        std::fs::create_dir_all(&lora_dir).unwrap();
        let st = build_safetensors_bytes(&[
            (
                "layers.0.attn.linears.wq_a.lora_A.weight",
                "BF16",
                &[4, 16],
                &bf16_bytes(&vec![0.125; 4 * 16]),
            ),
            (
                "layers.0.attn.linears.wq_a.lora_B.weight",
                "BF16",
                &[8, 4],
                &bf16_bytes(&vec![0.25; 8 * 4]),
            ),
        ]);
        for name in ["pinned-slot0", "free-slot1"] {
            let adapter_dir = lora_dir.join(name);
            std::fs::create_dir_all(&adapter_dir).unwrap();
            std::fs::write(adapter_dir.join("adapter_model.safetensors"), &st).unwrap();
            std::fs::write(
                adapter_dir.join("adapter_config.json"),
                br#"{"r": 4, "lora_alpha": 8.0}"#,
            )
            .unwrap();
        }
        let geometry = OverlayGeometry::discover(
            runtime.manifest_buffers(),
            runtime.world_size(),
            runtime.config().contract.vocabulary,
        )
        .unwrap();
        let overlays = Arc::new(
            OverlayManager::new(geometry, Some(lora_dir.clone()), || Ok(None)).unwrap(),
        );
        let static_alias = models::parse_model_alias("locked-slot0=lora_slot=0,lora_scale=1.0")
            .unwrap();
        let resolved_aliases =
            models::validate_and_resolve_aliases(&config.contract, &[static_alias]).unwrap();
        let aliases = Arc::new(RwLock::new(models::ModelAliases::new(
            config.clone(),
            capabilities.clone(),
            Vec::new(),
            resolved_aliases,
            None,
        )));
        let state = Arc::new(HttpState {
            first_response: Arc::new(super::super::latency::FirstResponseSamples::default()),
            log_to_stderr: false,
            runtime: super::super::ServingRuntime::Text {
                model: runtime.clone(),
                grammar: None,
            },
            capabilities,
            frontend,
            images: None,
            frontend_slots: Arc::new(tokio::sync::Semaphore::new(2)),
            ingress_slots: Arc::new(tokio::sync::Semaphore::new(8)),
            control_slots: Arc::new(tokio::sync::Semaphore::new(16)),
            telemetry_slots: Arc::new(tokio::sync::Semaphore::new(16)),
            websockets: Arc::default(),
            max_body_bytes: 1024 * 1024,
            frontend_capacity: 2,
            ingress_capacity: 8,
            run: super::super::run_id(),
            ids: Default::default(),
            api_key: None,
            allowed_origins: Vec::new(),
            admin_api_key: Some(TEST_ADMIN_KEY.to_owned()),
            allow_unauthenticated_admin: false,
            owner_header: None,
            enable_grpc_continuations: false,
            videos: None,
            voice_store: None,
            responses: Arc::new(super::super::responses::ResponseStore::default()),
            continuations: Arc::new(super::super::continuations::ContinuationStore::default()),
            served_names: Vec::new(),
            thinking_token_budget: None,
            thinking_loop_guard: super::super::ThinkingLoopGuardMode::Off,
            alias_thinking_loop_guards: std::collections::BTreeMap::new(),
            context_hint: String::new(),
            capacity_hint: String::new(),
            response_model: config.model_id.clone(),
            aliases: aliases.clone(),
            overlays: overlays.clone(),
            observatory: super::super::observatory::ObservatoryState::empty(),
            started: Instant::now(),
            generated: Mutex::new(VecDeque::new()),
            accepting: Mutex::new(true),
            sleep_paused_admission: std::sync::atomic::AtomicBool::new(false),
            sleep_on_idle: None,
            sleep_on_idle_level: crate::execution::IdleSleepLevel::Auto,
            wake_on_request: false,
            last_activity_ms: Default::default(),
            shutdown_tx: tokio::sync::watch::channel(false).0,
            admin_lock: Arc::new(tokio::sync::Mutex::new(())),
            in_flight_wake: Mutex::new(None),
            chat_prefixes: Mutex::new(super::super::http::ChatPrefixCache::default()),
            traces: Arc::new(super::super::traces::TraceStore::default()),
            streams: Arc::new(crate::stream::StreamManager::default()),
            qos: None,
        });
        let app = super::super::router(state.clone(), &[], 1024 * 1024)
            .merge(admin_router(state.clone()));
        let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = tcp.local_addr().unwrap();
        let listener = super::super::listener::HttpListener::new(tcp);
        let server_task = tokio::spawn(async move {
            let _ = axum::serve(
                listener,
                app.into_make_service_with_connect_info::<super::super::listener::PeerAddr>(),
            )
            .await;
        });

        let post0 = serde_json::to_vec(&json!({
            "name": "pinned-slot0",
            "path": "pinned-slot0",
            "slot": 0
        }))
        .unwrap();
        let (st, body) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "POST", "/admin/loras", Some("application/json"), &post0)
        })
        .await
        .unwrap();
        assert_eq!(st, 201, "{body}");

        let post1 = serde_json::to_vec(&json!({
            "name": "free-slot1",
            "path": "free-slot1",
            "slot": 1
        }))
        .unwrap();
        let (st, body) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "POST", "/admin/loras", Some("application/json"), &post1)
        })
        .await
        .unwrap();
        assert_eq!(st, 201, "{body}");

        // Deleting slot 0 (locked by static --model-alias locked-slot0) MUST fail closed with 409.
        let (st, body) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "DELETE", "/admin/loras/pinned-slot0", None, b"")
        })
        .await
        .unwrap();
        assert_eq!(st, 409, "static-alias locked slot must return 409: {body}");
        assert!(
            body.to_string().contains("locked-slot0"),
            "409 message should name the locking static alias: {body}"
        );

        // Deleting unlocked slot 1 succeeds with 200.
        let (st, body) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "DELETE", "/admin/loras/free-slot1", None, b"")
        })
        .await
        .unwrap();
        assert_eq!(st, 200, "unlocked slot must delete cleanly: {body}");

        server_task.abort();
        let _ = runtime.close();
        let _ = std::fs::remove_dir_all(&lora_dir);
    }

    fn http_request_raw_headers(
        addr: std::net::SocketAddr,
        method: &str,
        path: &str,
        extra_headers: &[(&str, &str)],
        body: &[u8],
    ) -> (u16, Value) {
        let mut sock = TcpStream::connect(addr).unwrap();
        sock.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let mut req = format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n",
            addr.port()
        );
        for &(k, v) in extra_headers {
            req.push_str(&format!("{k}: {v}\r\n"));
        }
        req.push_str(&format!("Content-Length: {}\r\n\r\n", body.len()));
        sock.write_all(req.as_bytes()).unwrap();
        sock.write_all(body).unwrap();
        let mut resp = Vec::new();
        sock.read_to_end(&mut resp).unwrap();
        let text = String::from_utf8(resp).unwrap();
        let (head, rest) = text.split_once("\r\n\r\n").unwrap();
        let status: u16 = head
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        let json: Value = serde_json::from_str(rest).unwrap_or_else(|_| json!({ "raw": rest }));
        (status, json)
    }

    /// `W2C-P0-01`: when `api_key=Some("user-key")`, `admin_api_key=None`, and
    /// `allow_unauthenticated_admin=true`, `/v1/*` MUST NOT bypass API-key auth or
    /// silently escalate cross-origin or unauthenticated callers to `admin_authorized`.
    #[tokio::test]
    async fn authorize_rejects_unauthenticated_and_cross_origin_escalation_when_admin_key_unset() {
        let (base_state, runtime, _, _, _, _) = build_lab_v1_test_harness(1, 2, 4, 16);
        let state = Arc::new(HttpState {
            first_response: Arc::clone(&base_state.first_response),
            log_to_stderr: false,
            runtime: base_state.runtime.clone(),
            capabilities: Arc::clone(&base_state.capabilities),
            frontend: Arc::clone(&base_state.frontend),
            images: None,
            frontend_slots: Arc::new(tokio::sync::Semaphore::new(2)),
            ingress_slots: Arc::new(tokio::sync::Semaphore::new(8)),
            control_slots: Arc::new(tokio::sync::Semaphore::new(16)),
            telemetry_slots: Arc::new(tokio::sync::Semaphore::new(16)),
            websockets: Arc::default(),
            max_body_bytes: 2 * 1024 * 1024,
            frontend_capacity: 2,
            ingress_capacity: 8,
            run: super::super::run_id(),
            ids: Default::default(),
            api_key: Some("user-key".to_owned()),
            allowed_origins: Vec::new(),
            admin_api_key: None,
            allow_unauthenticated_admin: true,
            owner_header: None,
            enable_grpc_continuations: false,
            videos: None,
            voice_store: None,
            responses: Arc::new(super::super::responses::ResponseStore::default()),
            continuations: Arc::new(super::super::continuations::ContinuationStore::default()),
            served_names: Vec::new(),
            thinking_token_budget: None,
            thinking_loop_guard: super::super::ThinkingLoopGuardMode::Off,
            alias_thinking_loop_guards: std::collections::BTreeMap::new(),
            context_hint: String::new(),
            capacity_hint: String::new(),
            response_model: base_state.response_model.clone(),
            aliases: Arc::clone(&base_state.aliases),
            overlays: Arc::clone(&base_state.overlays),
            observatory: Arc::clone(&base_state.observatory),
            started: Instant::now(),
            generated: Mutex::new(VecDeque::new()),
            accepting: Mutex::new(true),
            sleep_paused_admission: std::sync::atomic::AtomicBool::new(false),
            sleep_on_idle: None,
            sleep_on_idle_level: crate::execution::IdleSleepLevel::Level1,
            wake_on_request: false,
            last_activity_ms: std::sync::atomic::AtomicU64::new(0),
            shutdown_tx: tokio::sync::watch::channel(false).0,
            admin_lock: Arc::new(tokio::sync::Mutex::new(())),
            in_flight_wake: Mutex::new(None),
            chat_prefixes: Mutex::new(super::super::http::ChatPrefixCache::default()),
            traces: Arc::clone(&base_state.traces),
            streams: Arc::new(crate::stream::StreamManager::default()),
            qos: None,
        });

        let app = super::super::router(state.clone(), &[], state.max_body_bytes)
            .layer(axum::Extension(super::super::AdminListenerEnabled(true)));
        let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = tcp.local_addr().unwrap();
        let listener = super::super::listener::HttpListener::new(tcp);
        let server_task = tokio::spawn(super::super::listener::serve_http(
            listener,
            app,
            std::future::pending::<()>(),
        ));

        let chat_body = serde_json::to_vec(&json!({
            "model": state.response_model,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 1,
        }))
        .unwrap();

        // 1. Unauthenticated POST /v1/chat/completions -> 401 (no admin_api_key bypass).
        let body1 = chat_body.clone();
        let (st1, resp1) = tokio::task::spawn_blocking(move || {
            http_request_raw_headers(
                addr,
                "POST",
                "/v1/chat/completions",
                &[("Content-Type", "application/json")],
                &body1,
            )
        })
        .await
        .unwrap();
        assert_eq!(st1, 401, "unauthenticated /v1/chat/completions must 401: {resp1}");

        // 2. Cross-origin POST /v1/chat/completions without key -> 401.
        let body2 = chat_body.clone();
        let (st2, resp2) = tokio::task::spawn_blocking(move || {
            http_request_raw_headers(
                addr,
                "POST",
                "/v1/chat/completions",
                &[
                    ("Content-Type", "application/json"),
                    ("Origin", "https://evil.example"),
                ],
                &body2,
            )
        })
        .await
        .unwrap();
        assert_eq!(st2, 401, "cross-origin unauth /v1/chat/completions must 401: {resp2}");

        // 3. Valid Bearer user-key + cross-origin Origin + untrusted_spans -> 403 (non-admin).
        let span_body = serde_json::to_vec(&json!({
            "model": state.response_model,
            "messages": [{"role": "user", "content": "hello world"}],
            "max_tokens": 1,
            "untrusted_spans": [[0, 1]],
        }))
        .unwrap();
        let (st3, resp3) = tokio::task::spawn_blocking(move || {
            http_request_raw_headers(
                addr,
                "POST",
                "/v1/chat/completions",
                &[
                    ("Content-Type", "application/json"),
                    ("Authorization", "Bearer user-key"),
                    ("Origin", "https://evil.example"),
                ],
                &span_body,
            )
        })
        .await
        .unwrap();
        assert_eq!(
            st3, 403,
            "cross-origin Bearer user-key with untrusted_spans must reject elevation with 403: {resp3}"
        );

        // 4. Duplicate Authorization headers fail closed on HTTP, WebSocket headers, and gRPC metadata.
        let mut exts = axum::http::Extensions::new();
        exts.insert(super::super::AdminListenerEnabled(true));
        exts.insert(ConnectInfo(super::super::listener::PeerAddr(
            "127.0.0.1:42000".parse().unwrap(),
        )));

        let mut dup_headers = axum::http::HeaderMap::new();
        dup_headers.append(header::AUTHORIZATION, "Bearer user-key".parse().unwrap());
        dup_headers.append(header::AUTHORIZATION, "Bearer user-key".parse().unwrap());
        assert!(!is_admin_authorized_headers(
            &state,
            &exts,
            &dup_headers,
            None,
        ));

        let mut evil_ws_headers = axum::http::HeaderMap::new();
        evil_ws_headers.insert(header::AUTHORIZATION, "Bearer user-key".parse().unwrap());
        evil_ws_headers.insert(header::ORIGIN, "https://evil.example".parse().unwrap());
        assert!(!is_admin_authorized_headers(
            &state,
            &exts,
            &evil_ws_headers,
            Some("127.0.0.1:8000"),
        ));

        let mut good_ws_headers = axum::http::HeaderMap::new();
        good_ws_headers.insert(header::AUTHORIZATION, "Bearer user-key".parse().unwrap());
        assert!(is_admin_authorized_headers(
            &state,
            &exts,
            &good_ws_headers,
            None,
        ));

        let mut grpc_meta = tonic::metadata::MetadataMap::new();
        assert!(
            !is_admin_authorized_grpc(&state, &exts, &grpc_meta),
            "gRPC without Bearer user-key must not be admin-authorized"
        );
        grpc_meta.insert("authorization", "Bearer user-key".parse().unwrap());
        assert!(is_admin_authorized_grpc(&state, &exts, &grpc_meta));
        grpc_meta.append("authorization", "Bearer user-key".parse().unwrap());
        assert!(
            !is_admin_authorized_grpc(&state, &exts, &grpc_meta),
            "duplicate gRPC authorization metadata must fail closed"
        );

        server_task.abort();
        let _ = runtime.close();
    }

    /// `W2B-P2-02`: `is_admin_authorized_grpc` rejects duplicate `authorization` metadata
    /// (identical valid duplicates, valid+invalid, invalid+valid, and valid+non-ASCII)
    /// under dedicated `admin_api_key` mode.
    #[test]
    fn grpc_admin_auth_rejects_duplicate_authorization_metadata() {
        let (base_state, runtime, _, _, _, _) = build_lab_v1_test_harness(1, 2, 4, 16);
        let state = Arc::new(HttpState {
            first_response: Arc::clone(&base_state.first_response),
            log_to_stderr: false,
            runtime: base_state.runtime.clone(),
            capabilities: Arc::clone(&base_state.capabilities),
            frontend: Arc::clone(&base_state.frontend),
            images: None,
            frontend_slots: Arc::new(tokio::sync::Semaphore::new(2)),
            ingress_slots: Arc::new(tokio::sync::Semaphore::new(8)),
            control_slots: Arc::new(tokio::sync::Semaphore::new(16)),
            telemetry_slots: Arc::new(tokio::sync::Semaphore::new(16)),
            websockets: Arc::default(),
            max_body_bytes: 2 * 1024 * 1024,
            frontend_capacity: 2,
            ingress_capacity: 8,
            run: super::super::run_id(),
            ids: Default::default(),
            api_key: Some("user-key".to_owned()),
            allowed_origins: Vec::new(),
            admin_api_key: Some("admin-secret".to_owned()),
            allow_unauthenticated_admin: false,
            owner_header: None,
            enable_grpc_continuations: false,
            videos: None,
            voice_store: None,
            responses: Arc::new(super::super::responses::ResponseStore::default()),
            continuations: Arc::new(super::super::continuations::ContinuationStore::default()),
            served_names: Vec::new(),
            thinking_token_budget: None,
            thinking_loop_guard: super::super::ThinkingLoopGuardMode::Off,
            alias_thinking_loop_guards: std::collections::BTreeMap::new(),
            context_hint: String::new(),
            capacity_hint: String::new(),
            response_model: base_state.response_model.clone(),
            aliases: Arc::clone(&base_state.aliases),
            overlays: Arc::clone(&base_state.overlays),
            observatory: Arc::clone(&base_state.observatory),
            started: Instant::now(),
            generated: Mutex::new(VecDeque::new()),
            accepting: Mutex::new(true),
            sleep_paused_admission: std::sync::atomic::AtomicBool::new(false),
            sleep_on_idle: None,
            sleep_on_idle_level: crate::execution::IdleSleepLevel::Level1,
            wake_on_request: false,
            last_activity_ms: std::sync::atomic::AtomicU64::new(0),
            shutdown_tx: tokio::sync::watch::channel(false).0,
            admin_lock: Arc::new(tokio::sync::Mutex::new(())),
            in_flight_wake: Mutex::new(None),
            chat_prefixes: Mutex::new(super::super::http::ChatPrefixCache::default()),
            traces: Arc::clone(&base_state.traces),
            streams: Arc::new(crate::stream::StreamManager::default()),
            qos: None,
        });

        let mut exts = axum::http::Extensions::new();
        exts.insert(super::super::AdminListenerEnabled(true));
        exts.insert(ConnectInfo(super::super::listener::PeerAddr(
            "127.0.0.1:42001".parse().unwrap(),
        )));

        // Single valid admin Bearer token succeeds.
        let mut single_ok = tonic::metadata::MetadataMap::new();
        single_ok.insert("authorization", "Bearer admin-secret".parse().unwrap());
        assert!(is_admin_authorized_grpc(&state, &exts, &single_ok));

        // Duplicate identical valid tokens fail closed.
        let mut dup_valid = tonic::metadata::MetadataMap::new();
        dup_valid.append("authorization", "Bearer admin-secret".parse().unwrap());
        dup_valid.append("authorization", "Bearer admin-secret".parse().unwrap());
        assert!(!is_admin_authorized_grpc(&state, &exts, &dup_valid));

        // Valid + invalid and invalid + valid duplicates fail closed.
        let mut valid_then_bad = tonic::metadata::MetadataMap::new();
        valid_then_bad.append("authorization", "Bearer admin-secret".parse().unwrap());
        valid_then_bad.append("authorization", "Bearer wrong".parse().unwrap());
        assert!(!is_admin_authorized_grpc(&state, &exts, &valid_then_bad));

        let mut bad_then_valid = tonic::metadata::MetadataMap::new();
        bad_then_valid.append("authorization", "Bearer wrong".parse().unwrap());
        bad_then_valid.append("authorization", "Bearer admin-secret".parse().unwrap());
        assert!(!is_admin_authorized_grpc(&state, &exts, &bad_then_valid));

        // Valid + non-ASCII raw HTTP/2 HeaderValue duplicate also fails closed.
        let mut raw_headers = axum::http::HeaderMap::new();
        raw_headers.append(header::AUTHORIZATION, "Bearer admin-secret".parse().unwrap());
        raw_headers.append(
            header::AUTHORIZATION,
            axum::http::HeaderValue::from_bytes(b"\x80invalid").unwrap(),
        );
        let mixed_ascii_meta = tonic::metadata::MetadataMap::from_headers(raw_headers);
        assert!(!is_admin_authorized_grpc(&state, &exts, &mixed_ascii_meta));

        let _ = runtime.close();
    }

    /// `W2C-P0-02`: `AdmissionError::Conflict` from an active persistent worker on
    /// `upload_rank_buffers` / `read_rank0_buffer` keeps `ModelRuntime::healthy() == true`
    /// and is tolerated gracefully when probing `lora_layer_range`.
    #[test]
    fn persistent_worker_conflict_keeps_runtime_healthy_and_tolerates_lora_layer_range() {
        let (config, mut manifest, frontend) = test_overlay_model_and_manifest(1);
        let mut next_addr = manifest
            .buffers
            .iter()
            .map(|b| b.address + b.nbytes)
            .max()
            .unwrap_or(0x10_0000)
            .next_multiple_of(4096);
        let req_cap = config.limits.request_capacity();
        for (name, dtype, shape) in [
            ("lora_layer_range", Dtype::Int32, vec![2]),
            ("obs_untrusted_active", Dtype::Int32, vec![1]),
            ("obs_untrusted_span_counts", Dtype::Int32, vec![req_cap]),
            (
                "obs_untrusted_spans",
                Dtype::Int32,
                vec![req_cap, MAX_UNTRUSTED_SPANS, 2],
            ),
        ] {
            let b = make_buffer(name, dtype, shape, next_addr);
            next_addr = (next_addr + b.nbytes.max(64)).next_multiple_of(64);
            manifest.buffers.push(b);
        }

        let conflict_flag = Arc::new(AtomicBool::new(true));
        let conflict_for_exec = Arc::clone(&conflict_flag);
        let sideband_calls = Arc::new(AtomicUsize::new(0));
        let sideband_for_exec = Arc::clone(&sideband_calls);
        let rank0_store = Arc::new(Mutex::new(HashMap::new()));
        let rank0_for_exec = Arc::clone(&rank0_store);
        struct ConflictOverlayExec {
            inner: MockOverlayExecutor,
            conflict: Arc<AtomicBool>,
            sideband_calls: Arc<AtomicUsize>,
        }
        impl super::super::runtime::RuntimeExecutor for ConflictOverlayExec {
            fn manifest(&self) -> &crate::execution::ExecutionManifest {
                self.inner.manifest()
            }
            fn can_submit_step(&self, g: usize, req_empty: bool, blocks: bool) -> bool {
                self.inner.can_submit_step(g, req_empty, blocks)
            }
            fn next_fence(&self) -> Result<crate::cache::Fence> {
                self.inner.next_fence()
            }
            fn submit_step(
                &mut self,
                g: usize,
                u: &[crate::execution::Upload<'_>],
                req_empty: bool,
                blocks: bool,
            ) -> Result<Option<crate::cache::Fence>> {
                self.inner.submit_step(g, u, req_empty, blocks)
            }
            fn submit_step_with_sideband(
                &mut self,
                g: usize,
                u: &[crate::execution::Upload<'_>],
                req_empty: bool,
                blocks: bool,
                sideband: crate::execution::StepSideband,
            ) -> Result<Option<crate::cache::Fence>> {
                if !sideband.persistent_uploads.is_empty() {
                    self.sideband_calls.fetch_add(1, Ordering::AcqRel);
                }
                self.inner
                    .submit_step_with_sideband(g, u, req_empty, blocks, sideband)
            }
            fn poll(&mut self) -> Result<Option<crate::execution::FrameCompletion>> {
                self.inner.poll()
            }
            fn park(&self) -> bool {
                self.inner.park()
            }
            fn outstanding(&self) -> usize {
                self.inner.outstanding()
            }
            fn has_copy_gate(&self) -> bool {
                false
            }
            fn set_offload_background_urgent(&self, _: bool) {}
            fn world_size(&self) -> usize {
                1
            }
            fn upload_rank_buffers(&mut self, per_rank: Vec<Vec<OwnedUpload>>) -> Result<()> {
                if self.conflict.load(Ordering::Acquire) {
                    return Err(Error::admission(
                        AdmissionError::Conflict,
                        "cannot upload persistent buffers while persistent worker is active",
                    ));
                }
                self.inner.upload_rank_buffers(per_rank)
            }
            fn read_rank0_buffer(
                &mut self,
                buffer: &str,
                offset: usize,
                nbytes: usize,
            ) -> Result<Vec<u8>> {
                if self.conflict.load(Ordering::Acquire) {
                    return Err(Error::admission(
                        AdmissionError::Conflict,
                        "cannot read persistent buffers while persistent worker is active",
                    ));
                }
                self.inner.read_rank0_buffer(buffer, offset, nbytes)
            }
            fn close(&mut self) -> crate::Shutdown {
                self.inner.close()
            }
        }

        let runtime = Arc::new(
            super::super::ModelRuntime::start_with_executor(
                manifest,
                config.clone(),
                8,
                64,
                frontend,
                crate::scheduler::PolicyConfig::default(),
                crate::scheduler::DiffusionPolicyConfig::default(),
                move |m| {
                    let cap = m.request_capacity();
                    Ok(ConflictOverlayExec {
                        inner: MockOverlayExecutor {
                            manifest: m,
                            world_size: 1,
                            next_fence: 1,
                            outstanding: VecDeque::new(),
                            slot_consumed: vec![0; cap],
                            slot_generated: vec![0; cap],
                            submitted_frames: Arc::new(AtomicUsize::new(0)),
                            hold_frame: Arc::new(AtomicBool::new(false)),
                            upload_log: Arc::new(Mutex::new(Vec::new())),
                            rank0_store: rank0_for_exec,
                        },
                        conflict: conflict_for_exec,
                        sideband_calls: sideband_for_exec,
                    })
                },
            )
            .unwrap(),
        );

        let upload_err = runtime
            .upload_rank_buffers(vec![vec![OwnedUpload {
                buffer: "lora_global_active".into(),
                offset: 0,
                bytes: 1i32.to_le_bytes().to_vec(),
            }]])
            .unwrap_err();
        assert!(matches!(
            upload_err,
            Error::Admission(AdmissionError::Conflict(_))
        ));
        assert!(
            runtime.healthy(),
            "AdmissionError::Conflict from upload_rank_buffers must keep ModelRuntime healthy"
        );

        let read_err = runtime
            .read_rank0_buffer("lora_layer_range".into(), 0, 8)
            .unwrap_err();
        assert!(matches!(
            read_err,
            Error::Admission(AdmissionError::Conflict(_))
        ));
        assert!(
            runtime.healthy(),
            "AdmissionError::Conflict from read_rank0_buffer must keep ModelRuntime healthy"
        );

        // Matches Server::start's `lora_layer_range` tolerance path: Conflict falls back to Ok(None).
        let geom = OverlayGeometry::discover(
            runtime.manifest_buffers(),
            runtime.world_size(),
            config.contract.vocabulary,
        )
        .unwrap();
        let manager = OverlayManager::new(geom, None, || {
            match runtime.read_rank0_buffer("lora_layer_range".into(), 0, 8) {
                Ok(raw) => {
                    let s = i32::from_le_bytes(raw[0..4].try_into().unwrap()) as usize;
                    let e = i32::from_le_bytes(raw[4..8].try_into().unwrap()) as usize;
                    Ok(Some((s, e)))
                }
                Err(Error::Admission(AdmissionError::Invalid(_) | AdmissionError::Conflict(_))) => {
                    Ok(None)
                }
                Err(err) => Err(err),
            }
        })
        .unwrap();
        assert_eq!(manager.geometry.lora.as_ref().unwrap().layer_start, 0);

        // W3A-P1-01: Submitting an `untrusted_spans` request while persistent worker causes
        // `upload_rank_buffers` to return Conflict MUST keep the runtime healthy: spans upload
        // inline via `submit_step_with_sideband`, idle clear tolerates Conflict without faulting
        // the worker, and the deferred clear piggybacks inline on the next step.
        let make_prompt = |tokens: Vec<u32>, spans: Vec<[u32; 2]>| {
            let n = tokens.len();
            super::super::Prompt {
                tokens,
                prediction_tokens: Vec::new(),
                message_boundaries: Vec::new(),
                data: crate::model::PromptData {
                    positions: (0..n).map(|i| [i as i64; 3]).collect(),
                    vision_token_indices: vec![-1; n],
                    ..Default::default()
                },
                conditioned_inputs: Vec::new(),
                conditioning: Vec::new(),
                sampling: crate::model::SamplingParameters::default(),
                core_parameters: config
                    .contract
                    .resolve_core_parameters(&CoreParameters::new())
                    .unwrap(),
                max_new_tokens: 1,
                reasoning_cut: None,
                thinking_loop_guard: super::super::ThinkingLoopGuardMode::Off,
                thinking_loop_close: Vec::new(),
                thinking_loop_output: None,
                stop_sequences: Vec::new(),
                stop_strings: Vec::new(),
                grammar: None,
                reasoning_start: None,
                reasoning_end_markers: Vec::new(),
                reasoning_close_spelling: false,
                tml_guard: None,
                ignore_eos: false,
                cache_salt: None,
                cache_write_policy: Default::default(),
                logprobs: false,
                logprob_token_ids: Vec::new(),
                prompt_logprobs: false,
                prefill_only: false,
                preserve_message_anchor: false,
                defer_uneconomical_anchor: false,
                overlay_digest: crate::cache::OverlayDigest::default(),
                overlay_lease: None,
                untrusted_spans: spans,
                observatory_probe: false,
                observatory_flags: Default::default(),
                tap_recorder: None,
            }
        };
        let mut span_gen = runtime
            .generate(make_prompt(vec![1, 2, 3, 4, 5, 6], vec![[1, 4]]))
            .unwrap();
        let mut finished = false;
        while let Some(ev) = span_gen.events.blocking_recv() {
            if matches!(ev, super::super::GenerationEvent::Finished { .. }) {
                finished = true;
                break;
            }
        }
        assert!(finished, "untrusted_spans request must finish cleanly under persistent worker Conflict");
        assert!(
            sideband_calls.load(Ordering::Acquire) >= 1,
            "untrusted_spans must upload inline via submit_step_with_sideband"
        );
        // Idle clear hit Conflict and returned Ok(false), leaving obs_untrusted_active == 1 and
        // runtime healthy without faulting the worker loop.
        std::thread::sleep(Duration::from_millis(20));
        assert!(
            runtime.healthy(),
            "idle flush_idle_untrusted_spans hitting Conflict must NOT fault ModelRuntime"
        );
        assert_eq!(read_store_i32s(&rank0_store, "obs_untrusted_active"), vec![1]);

        // A follow-up stock request while Conflict is STILL active piggybacks the dirty clear
        // inline on submit_step_with_sideband, resetting obs_untrusted_active back to 0.
        let mut stock_gen = runtime
            .generate(make_prompt(vec![7, 8, 9, 10], Vec::new()))
            .unwrap();
        let mut stock_finished = false;
        while let Some(ev) = stock_gen.events.blocking_recv() {
            if matches!(ev, super::super::GenerationEvent::Finished { .. }) {
                stock_finished = true;
                break;
            }
        }
        assert!(stock_finished);
        assert!(runtime.healthy());
        assert_eq!(
            read_store_i32s(&rank0_store, "obs_untrusted_active"),
            vec![0],
            "deferred untrusted clear must piggyback inline on the next step under persistent worker Conflict"
        );

        // Once the persistent worker stops, subsequent uploads succeed on the same healthy runtime.
        conflict_flag.store(false, Ordering::Release);
        runtime
            .upload_rank_buffers(vec![vec![OwnedUpload {
                buffer: "lora_global_active".into(),
                offset: 0,
                bytes: 1i32.to_le_bytes().to_vec(),
            }]])
            .unwrap();
        assert!(runtime.healthy());
        let _ = runtime.close();
    }

    /// `W2C-P1-01`: VMM sleep (`Level2` / discard-all) zeroes persistent overlay and tap buffers;
    /// `POST /v1/wake_up` replays retained LoRA + steering + router-bias + lexotomy uploads
    /// BEFORE reopening HTTP admission, fails closed (keeping admission paused) if replay fails,
    /// re-enables `obs_tap_enable` when `tap_hub.is_active()`, and drops retained payloads on clear/delete.
    #[tokio::test]
    async fn sleep_wake_replays_lora_and_steering_wake_restore_before_reopening_admission() {
        use crate::execution::{SleepController, SleepLevel, SleepOutcome, SleepStatus, WakeOutcome};

        struct MockWakeSleepController {
            sleeping: Mutex<Option<SleepLevel>>,
            rank0_store: Arc<Mutex<HashMap<String, Vec<u8>>>>,
        }
        impl SleepController for MockWakeSleepController {
            fn validate(&self, _level: SleepLevel) -> Result<()> {
                Ok(())
            }
            fn status(&self) -> SleepStatus {
                let guard = self.sleeping.lock().unwrap();
                SleepStatus {
                    is_sleeping: guard.is_some(),
                    level: guard.map(SleepLevel::as_u8),
                    reclaimed_bytes: if guard.is_some() { 4096 } else { 0 },
                    kept_mapped_bytes: 0,
                    host_backup_bytes: 0,
                }
            }
            fn sleep(&self, level: SleepLevel) -> Result<SleepOutcome> {
                *self.sleeping.lock().unwrap() = Some(level);
                // Simulate VMM Level2 discard zeroing all zero-initialized overlay & tap buffers.
                self.rank0_store.lock().unwrap().clear();
                Ok(SleepOutcome {
                    level: level.as_u8(),
                    reclaimed_bytes: 4096,
                    kept_mapped_bytes: 0,
                    host_backup_bytes: 0,
                })
            }
            fn wake(&self) -> Result<WakeOutcome> {
                *self.sleeping.lock().unwrap() = None;
                Ok(WakeOutcome {
                    restored_bytes: 4096,
                })
            }
        }

        let (config, mut manifest, frontend) = test_overlay_model_and_manifest(1);
        let mut next_addr = manifest
            .buffers
            .iter()
            .map(|b| b.address + b.nbytes)
            .max()
            .unwrap_or(0x10_0000)
            .next_multiple_of(4096);
        let mut push_buf = |name: &str, dtype: Dtype, shape: Vec<usize>| {
            let buf = make_buffer(name, dtype, shape, next_addr);
            next_addr = (next_addr + buf.nbytes.max(64)).next_multiple_of(64);
            manifest.buffers.push(buf);
        };
        push_buf("obs_router_bias_enable", Dtype::Int32, vec![1]);
        push_buf("obs_router_bias_active", Dtype::Int32, vec![1, 4]);
        push_buf("obs_router_bias_table", Dtype::Bfloat16, vec![1, 4, 8]);
        push_buf("obs_tap_enable", Dtype::Int32, vec![1]);
        push_buf("obs_tap_written_seq", Dtype::Int64, vec![1]);
        push_buf("obs_tap_buf", Dtype::Bfloat16, vec![4, 2, 16]);

        let capabilities = Arc::new(
            crate::model::CoreCapabilities::from_contract(&config.contract, &manifest).unwrap(),
        );
        let rank0_store = Arc::new(Mutex::new(HashMap::<String, Vec<u8>>::new()));
        let upload_log = Arc::new(Mutex::new(Vec::new()));
        let fail_next_upload = Arc::new(AtomicBool::new(false));
        let accepting_observed_during_replay: Arc<Mutex<Vec<bool>>> =
            Arc::new(Mutex::new(Vec::new()));
        let accepting_cell: Arc<Mutex<Option<Arc<HttpState>>>> = Arc::new(Mutex::new(None));

        struct WakeSpyExec {
            inner: MockOverlayExecutor,
            fail_next_upload: Arc<AtomicBool>,
            accepting_observed: Arc<Mutex<Vec<bool>>>,
            state_ref: Arc<Mutex<Option<Arc<HttpState>>>>,
        }
        impl super::super::runtime::RuntimeExecutor for WakeSpyExec {
            fn manifest(&self) -> &crate::execution::ExecutionManifest {
                self.inner.manifest()
            }
            fn can_submit_step(&self, g: usize, req_empty: bool, blocks: bool) -> bool {
                self.inner.can_submit_step(g, req_empty, blocks)
            }
            fn next_fence(&self) -> Result<crate::cache::Fence> {
                self.inner.next_fence()
            }
            fn submit_step(
                &mut self,
                g: usize,
                u: &[crate::execution::Upload<'_>],
                req_empty: bool,
                blocks: bool,
            ) -> Result<Option<crate::cache::Fence>> {
                self.inner.submit_step(g, u, req_empty, blocks)
            }
            fn poll(&mut self) -> Result<Option<crate::execution::FrameCompletion>> {
                self.inner.poll()
            }
            fn park(&self) -> bool {
                self.inner.park()
            }
            fn outstanding(&self) -> usize {
                self.inner.outstanding()
            }
            fn has_copy_gate(&self) -> bool {
                false
            }
            fn set_offload_background_urgent(&self, _: bool) {}
            fn world_size(&self) -> usize {
                1
            }
            fn upload_rank_buffers(&mut self, per_rank: Vec<Vec<OwnedUpload>>) -> Result<()> {
                if self.fail_next_upload.swap(false, Ordering::AcqRel) {
                    return Err(Error::admission(
                        AdmissionError::Conflict,
                        "injected wake replay upload failure",
                    ));
                }
                if let Some(st) = self.state_ref.lock().unwrap().as_ref() {
                    let is_accepting = *st.accepting.lock().unwrap();
                    self.accepting_observed.lock().unwrap().push(is_accepting);
                }
                self.inner.upload_rank_buffers(per_rank)
            }
            fn read_rank0_buffer(
                &mut self,
                buffer: &str,
                offset: usize,
                nbytes: usize,
            ) -> Result<Vec<u8>> {
                self.inner.read_rank0_buffer(buffer, offset, nbytes)
            }
            fn close(&mut self) -> crate::Shutdown {
                self.inner.close()
            }
        }

        let store_for_exec = Arc::clone(&rank0_store);
        let uploads_for_exec = Arc::clone(&upload_log);
        let fail_for_exec = Arc::clone(&fail_next_upload);
        let obs_for_exec = Arc::clone(&accepting_observed_during_replay);
        let state_ref_for_exec = Arc::clone(&accepting_cell);
        let runtime = Arc::new(
            super::super::ModelRuntime::start_with_executor(
                manifest,
                config.clone(),
                8,
                64,
                frontend.clone(),
                crate::scheduler::PolicyConfig::default(),
                crate::scheduler::DiffusionPolicyConfig::default(),
                move |m| {
                    let cap = m.request_capacity();
                    Ok(WakeSpyExec {
                        inner: MockOverlayExecutor {
                            manifest: m,
                            world_size: 1,
                            next_fence: 1,
                            outstanding: VecDeque::new(),
                            slot_consumed: vec![0; cap],
                            slot_generated: vec![0; cap],
                            submitted_frames: Arc::new(AtomicUsize::new(0)),
                            hold_frame: Arc::new(AtomicBool::new(false)),
                            upload_log: uploads_for_exec,
                            rank0_store: store_for_exec,
                        },
                        fail_next_upload: fail_for_exec,
                        accepting_observed: obs_for_exec,
                        state_ref: state_ref_for_exec,
                    })
                },
            )
            .unwrap(),
        );
        runtime.attach_sleep_controller(Arc::new(MockWakeSleepController {
            sleeping: Mutex::new(None),
            rank0_store: Arc::clone(&rank0_store),
        }));

        // Activate a live tap subscriber so `Worker::handle_wake` must re-upload `obs_tap_enable = 1`.
        let tap_sub = runtime
            .tap_hub()
            .subscribe(Arc::clone(&runtime))
            .await
            .unwrap();
        assert!(runtime.tap_hub().is_active());

        let geometry = OverlayGeometry::discover(
            runtime.manifest_buffers(),
            runtime.world_size(),
            config.contract.vocabulary,
        )
        .unwrap();
        let overlays = Arc::new(OverlayManager::new(geometry, None, || Ok(None)).unwrap());
        let aliases = Arc::new(RwLock::new(models::ModelAliases::new(
            config.clone(),
            capabilities.clone(),
            Vec::new(),
            Vec::new(),
            None,
        )));
        let state = Arc::new(HttpState {
            first_response: Arc::new(super::super::latency::FirstResponseSamples::default()),
            log_to_stderr: false,
            runtime: super::super::ServingRuntime::Text {
                model: runtime.clone(),
                grammar: None,
            },
            capabilities,
            frontend,
            images: None,
            frontend_slots: Arc::new(tokio::sync::Semaphore::new(2)),
            ingress_slots: Arc::new(tokio::sync::Semaphore::new(8)),
            control_slots: Arc::new(tokio::sync::Semaphore::new(16)),
            telemetry_slots: Arc::new(tokio::sync::Semaphore::new(16)),
            websockets: Arc::default(),
            max_body_bytes: 2 * 1024 * 1024,
            frontend_capacity: 2,
            ingress_capacity: 8,
            run: super::super::run_id(),
            ids: Default::default(),
            api_key: None,
            allowed_origins: Vec::new(),
            admin_api_key: Some(TEST_ADMIN_KEY.to_owned()),
            allow_unauthenticated_admin: false,
            owner_header: None,
            enable_grpc_continuations: false,
            videos: None,
            voice_store: None,
            responses: Arc::new(super::super::responses::ResponseStore::default()),
            continuations: Arc::new(super::super::continuations::ContinuationStore::default()),
            served_names: Vec::new(),
            thinking_token_budget: None,
            thinking_loop_guard: super::super::ThinkingLoopGuardMode::Off,
            alias_thinking_loop_guards: std::collections::BTreeMap::new(),
            context_hint: String::new(),
            capacity_hint: String::new(),
            response_model: config.model_id.clone(),
            aliases,
            overlays: overlays.clone(),
            observatory: super::super::observatory::ObservatoryState::empty(),
            started: Instant::now(),
            generated: Mutex::new(VecDeque::new()),
            accepting: Mutex::new(true),
            sleep_paused_admission: AtomicBool::new(false),
            sleep_on_idle: None,
            sleep_on_idle_level: crate::execution::IdleSleepLevel::Level2,
            wake_on_request: false,
            last_activity_ms: Default::default(),
            shutdown_tx: tokio::sync::watch::channel(false).0,
            admin_lock: Arc::new(tokio::sync::Mutex::new(())),
            in_flight_wake: Mutex::new(None),
            chat_prefixes: Mutex::new(super::super::http::ChatPrefixCache::default()),
            traces: Arc::new(super::super::traces::TraceStore::default()),
            streams: Arc::new(crate::stream::StreamManager::default()),
            qos: None,
        });
        *accepting_cell.lock().unwrap() = Some(Arc::clone(&state));

        let app = super::super::router(state.clone(), &[], state.max_body_bytes)
            .merge(admin_router(state.clone()))
            .layer(axum::Extension(super::super::AdminListenerEnabled(true)));
        let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = tcp.local_addr().unwrap();
        let listener = super::super::listener::HttpListener::new(tcp);
        let server_task = tokio::spawn(super::super::listener::serve_http(
            listener,
            app,
            std::future::pending::<()>(),
        ));

        // 1. Load a LoRA slot, steering vector, router bias, and lexotomy entry.
        assert!(overlays.wake_restore_uploads().is_empty());
        let st_bytes = build_safetensors_bytes(&[
            (
                "layers.0.attn.linears.wq_a.lora_A.weight",
                "BF16",
                &[4, 16],
                &bf16_bytes(&vec![0.25; 4 * 16]),
            ),
            (
                "layers.0.attn.linears.wq_a.lora_B.weight",
                "BF16",
                &[8, 4],
                &bf16_bytes(&vec![0.5; 8 * 4]),
            ),
        ]);
        let post_lora = serde_json::to_vec(&json!({
            "name": "wake-lora",
            "slot": 0,
            "safetensors_base64": base64::engine::general_purpose::STANDARD.encode(&st_bytes),
            "adapter_config": {"r": 4, "lora_alpha": 8.0},
        }))
        .unwrap();
        let (st, body) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "POST", "/admin/loras", Some("application/json"), &post_lora)
        })
        .await
        .unwrap();
        assert_eq!(st, 201, "{body}");

        let post_steer = serde_json::to_vec(&json!({
            "additives": [{
                "layer": 0,
                "mode": "plain",
                "stream": 0,
                "vector": vec![0.5_f32; 16],
                "scale": 2.0,
            }]
        }))
        .unwrap();
        let (st, body) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "POST", "/admin/steering", Some("application/json"), &post_steer)
        })
        .await
        .unwrap();
        assert_eq!(st, 200, "{body}");

        let post_rb = serde_json::to_vec(&json!({
            "layers": [{"layer": 0, "biases": [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}]
        }))
        .unwrap();
        let (st, body) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "POST", "/admin/router_bias", Some("application/json"), &post_rb)
        })
        .await
        .unwrap();
        assert_eq!(st, 200, "{body}");

        let post_lex = serde_json::to_vec(&json!({
            "entries": [{"token_id": 5, "bias": -2.5}]
        }))
        .unwrap();
        let (st, body) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "POST", "/admin/lexotomy", Some("application/json"), &post_lex)
        })
        .await
        .unwrap();
        assert_eq!(st, 200, "{body}");

        let planned_restore = overlays.wake_restore_uploads();
        assert_eq!(planned_restore.len(), 1);
        assert!(planned_restore[0].iter().any(|u| u.buffer == "lora_global_active"));
        assert!(planned_restore[0].iter().any(|u| u.buffer == "obs_steer_flags"));
        assert!(planned_restore[0].iter().any(|u| u.buffer == "obs_router_bias_enable"));
        assert!(planned_restore[0].iter().any(|u| u.buffer == "obs_lexotomy_count"));

        // 2. Sleep(Level2 / DiscardAll) pauses admission and wipes mock device buffers.
        let (st, body) = tokio::task::spawn_blocking(move || {
            http_request_raw(
                addr,
                "POST",
                "/v1/sleep",
                Some("application/json"),
                br#"{"level":2}"#,
            )
        })
        .await
        .unwrap();
        assert_eq!(st, 200, "{body}");
        assert!(rank0_store.lock().unwrap().is_empty(), "sleep(Level2) must wipe mock GPU buffers");
        assert!(!*state.accepting.lock().unwrap(), "admission must be paused while sleeping");

        // 3. If overlay replay fails during wake, admission MUST stay paused!
        //    Note: Worker::handle_wake re-uploads obs_tap_enable first; succeed that, fail replay?
        //    Drop tap_sub first? No: inject failure AFTER handle_wake succeeds by first waking with
        //    tap active? Better: test tap_enable replay on success AND test replay failure directly!
        //    Let's run the full sleep->wake success first, then sleep again and inject replay failure.
        accepting_observed_during_replay.lock().unwrap().clear();
        let (st, body) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "POST", "/v1/wake_up", Some("application/json"), b"{}")
        })
        .await
        .unwrap();
        assert_eq!(st, 200, "wake_up must succeed: {body}");
        assert!(*state.accepting.lock().unwrap(), "admission must reopen after wake replay");
        assert!(!overlays.is_wake_restore_pending());

        // Every upload performed during wake (obs_tap_enable + overlay replay) MUST have run
        // while `state.accepting == false` (strictly before `restore_sleep_paused_admission`).
        let obs = accepting_observed_during_replay.lock().unwrap().clone();
        assert!(
            obs.len() >= 2 && obs.iter().all(|&acc| !acc),
            "all wake uploads (obs_tap_enable + overlays) must execute before admission reopens: {obs:?}"
        );

        // Verify all 4 overlay families AND obs_tap_enable are restored in mock GPU memory!
        {
            let store = rank0_store.lock().unwrap();
            assert_eq!(store.get("lora_global_active").map(|b| &b[..4]), Some(&1i32.to_le_bytes()[..]));
            assert!(store.contains_key("lora_wq_a_a"));
            assert!(store.contains_key("obs_steer_add_plain"));
            assert_eq!(store.get("obs_router_bias_enable").map(|b| &b[..4]), Some(&1i32.to_le_bytes()[..]));
            assert_eq!(store.get("obs_lexotomy_count").map(|b| &b[..4]), Some(&1i32.to_le_bytes()[..]));
            assert_eq!(store.get("obs_tap_enable").map(|b| &b[..4]), Some(&1i32.to_le_bytes()[..]));
        }

        // 4a. W3A-P2-01: Keep `tap_sub` ACTIVE across sleep -> wake failure so `fail_next_upload`
        //     triggers inside `Worker::handle_wake`'s `obs_tap_enable` upload AFTER GPU wake!
        //     `wake_restore_pending` must already be true (set before `runtime.wake_up()`),
        //     keeping HTTP admission paused, and retrying `/v1/wake_up` while already awake must
        //     restore BOTH `obs_tap_enable` (via `handle_wake`'s retry branch) AND all overlays!
        let (st, body) = tokio::task::spawn_blocking(move || {
            http_request_raw(
                addr,
                "POST",
                "/v1/sleep",
                Some("application/json"),
                br#"{"level":2}"#,
            )
        })
        .await
        .unwrap();
        assert_eq!(st, 200, "{body}");

        fail_next_upload.store(true, Ordering::Release);
        let (st, body) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "POST", "/v1/wake_up", Some("application/json"), b"{}")
        })
        .await
        .unwrap();
        assert_eq!(st, 409, "failed obs_tap_enable upload must fail wake_up: {body}");
        assert!(
            !*state.accepting.lock().unwrap(),
            "failed tap-enable wake upload must keep HTTP admission paused"
        );
        assert!(
            overlays.is_wake_restore_pending(),
            "wake_restore_pending must stay true when handle_wake fails after GPU wake"
        );
        assert!(
            !rank0_store.lock().unwrap().contains_key("obs_tap_enable"),
            "obs_tap_enable upload failed so device buffer must still be cleared"
        );

        // Retrying wake_up while GPU is already awake enters handle_wake's retry branch,
        // restores obs_tap_enable, replays all overlays, clears pending flag, and reopens admission.
        let (st, body) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "POST", "/v1/wake_up", Some("application/json"), b"{}")
        })
        .await
        .unwrap();
        assert_eq!(st, 200, "retry wake_up after tap failure must succeed: {body}");
        assert!(*state.accepting.lock().unwrap());
        assert!(!overlays.is_wake_restore_pending());
        {
            let store = rank0_store.lock().unwrap();
            assert_eq!(
                store.get("obs_tap_enable").map(|b| &b[..4]),
                Some(&1i32.to_le_bytes()[..]),
                "retry branch of handle_wake must re-upload obs_tap_enable = 1"
            );
            assert_eq!(
                store.get("lora_global_active").map(|b| &b[..4]),
                Some(&1i32.to_le_bytes()[..])
            );
        }

        // 4b. Drop tap_sub so next wake only performs overlay replay, sleep again, inject failure on
        //     overlay replay -> wake returns 409 AND admission stays paused until retry succeeds!
        drop(tap_sub);
        let (st, body) = tokio::task::spawn_blocking(move || {
            http_request_raw(
                addr,
                "POST",
                "/v1/sleep",
                Some("application/json"),
                br#"{"level":2}"#,
            )
        })
        .await
        .unwrap();
        assert_eq!(st, 200, "{body}");

        fail_next_upload.store(true, Ordering::Release);
        let (st, body) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "POST", "/v1/wake_up", Some("application/json"), b"{}")
        })
        .await
        .unwrap();
        assert_eq!(st, 409, "failed overlay replay must fail wake_up: {body}");
        assert!(
            !*state.accepting.lock().unwrap(),
            "failed overlay replay must keep HTTP admission paused"
        );
        assert!(overlays.is_wake_restore_pending());

        // Retrying wake_up succeeds, replays overlays, clears pending flag, and reopens admission.
        let (st, body) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "POST", "/v1/wake_up", Some("application/json"), b"{}")
        })
        .await
        .unwrap();
        assert_eq!(st, 200, "retry wake_up must succeed: {body}");
        assert!(*state.accepting.lock().unwrap());
        assert!(!overlays.is_wake_restore_pending());

        // 5. Deleting/clearing all overlays drops all retained wake payloads.
        let (st, _) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "DELETE", "/admin/loras/wake-lora", None, b"")
        })
        .await
        .unwrap();
        assert_eq!(st, 200);
        let (st, _) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "DELETE", "/admin/steering", None, b"")
        })
        .await
        .unwrap();
        assert_eq!(st, 200);
        let (st, _) = tokio::task::spawn_blocking(move || {
            http_request_raw(addr, "DELETE", "/admin/router_bias", None, b"")
        })
        .await
        .unwrap();
        assert_eq!(st, 200);
        let (st, _) = tokio::task::spawn_blocking(move || {
            http_request_raw(
                addr,
                "POST",
                "/admin/lexotomy",
                Some("application/json"),
                br#"{"clear":true}"#,
            )
        })
        .await
        .unwrap();
        assert_eq!(st, 200);
        assert!(
            overlays.wake_restore_uploads().is_empty(),
            "deleting/clearing all overlays must drop all retained wake payloads"
        );

        server_task.abort();
        let _ = runtime.close();
    }

    /// `W2C-P1-02`: non-QoS `bind=127.0.0.1:0` + `admin_bind=Some(127.0.0.1:0)` must bind
    /// two distinct listeners instead of collapsing onto one socket.
    #[test]
    fn non_qos_ephemeral_bind_and_admin_bind_zero_bind_two_distinct_listeners() {
        let (state, runtime, _, _, _, _) = build_lab_v1_test_harness(1, 1, 2, 8);
        let server = super::super::Server::spawn_http_server(
            Arc::clone(&state),
            state.runtime.clone(),
            "127.0.0.1:0".parse().unwrap(),
            Some("127.0.0.1:0".parse().unwrap()),
            false,
            Vec::new(),
            1024 * 1024,
            64,
        )
        .unwrap();
        let main_addr = server.address();
        let admin_addr = server
            .admin_address()
            .expect("dedicated ephemeral admin_bind must expose admin_address");
        assert_ne!(
            main_addr, admin_addr,
            "bind=127.0.0.1:0 and admin_bind=127.0.0.1:0 must bind distinct listeners"
        );
        // Main listener must not mount /admin/loras; dedicated admin listener serves it.
        let (st_main, _) = http_request_raw(main_addr, "GET", "/admin/loras", None, b"");
        assert_eq!(st_main, 404);
        let (st_admin, _) = http_request_raw(admin_addr, "GET", "/admin/loras", None, b"");
        assert_eq!(st_admin, 200);
        assert!(server.close().drained);
        drop(runtime);
    }

    /// `W2C-P2-02`: Unix `read_bounded_file` opens with `O_NOFOLLOW | O_CLOEXEC` and fails
    /// closed on a symlink path.
    #[cfg(unix)]
    #[test]
    fn read_bounded_file_rejects_symlink_with_o_nofollow() {
        let dir = std::env::temp_dir().join(format!(
            "flare-read-bounded-nofollow-{}-{}",
            std::process::id(),
            super::super::run_id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let target = dir.join("real.bin");
        let link = dir.join("link.bin");
        std::fs::write(&target, b"hello-lora").unwrap();
        std::os::unix::fs::symlink(&target, &link).unwrap();

        let ok = read_bounded_file(&target, 64, "regular file").unwrap();
        assert_eq!(ok, b"hello-lora");

        let err = read_bounded_file(&link, 64, "symlink file").unwrap_err();
        assert!(
            matches!(err, Error::Admission(AdmissionError::Invalid(_))),
            "symlink open must fail closed with AdmissionError::Invalid (ELOOP), got {err:?}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `W3A-NIT-01`: Unix `read_bounded_file` opens with `O_NONBLOCK` so pointing it at a
    /// named FIFO with no writer fails closed immediately without blocking the HTTP thread.
    #[cfg(unix)]
    #[test]
    fn read_bounded_file_rejects_fifo_without_blocking() {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt as _;

        let dir = std::env::temp_dir().join(format!(
            "flare-read-bounded-fifo-{}-{}",
            std::process::id(),
            super::super::run_id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let fifo = dir.join("trap.fifo");
        let c_fifo = CString::new(fifo.as_os_str().as_bytes()).unwrap();
        // SAFETY: `c_fifo` is a valid NUL-terminated path with mode 0o600.
        let rc = unsafe { libc::mkfifo(c_fifo.as_ptr(), 0o600) };
        assert_eq!(rc, 0, "mkfifo failed: {}", std::io::Error::last_os_error());

        let started = Instant::now();
        let err = read_bounded_file(&fifo, 64, "fifo path").unwrap_err();
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "read_bounded_file blocked on FIFO open"
        );
        assert!(
            matches!(err, Error::Admission(AdmissionError::Invalid(_))),
            "FIFO must fail closed with AdmissionError::Invalid (not a regular file), got {err:?}"
        );
        assert!(err.to_string().contains("not a regular file"), "{err}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `W4A-P2-03`: Unmanaged servers with separated `--admin-bind` (`mount_admin_on_main = false`)
    /// must NOT mount `/v1/sleep`, `/v1/wake_up`, or `/v1/cache/reset` on the serving port (`404`),
    /// while keeping them exclusively on the separated admin router (`401` unauth / `200` with key).
    /// When `mount_admin_on_main = true` (single loopback listener), main keeps `/v1/sleep` mounted.
    #[tokio::test]
    async fn unmanaged_admin_control_routes_follow_separated_admin_bind() {
        let (config, manifest, frontend) = test_overlay_model_and_manifest(1);
        let capabilities = Arc::new(
            crate::model::CoreCapabilities::from_contract(&config.contract, &manifest).unwrap(),
        );
        let runtime = Arc::new(
            super::super::ModelRuntime::start_with_executor(
                manifest,
                config.clone(),
                8,
                64,
                frontend.clone(),
                crate::scheduler::PolicyConfig::default(),
                crate::scheduler::DiffusionPolicyConfig::default(),
                |m| {
                    let cap = m.request_capacity();
                    Ok(MockOverlayExecutor {
                        manifest: m,
                        world_size: 1,
                        next_fence: 1,
                        outstanding: VecDeque::new(),
                        slot_consumed: vec![0; cap],
                        slot_generated: vec![0; cap],
                        submitted_frames: Arc::new(AtomicUsize::new(0)),
                        hold_frame: Arc::new(AtomicBool::new(false)),
                        upload_log: Arc::new(Mutex::new(Vec::new())),
                        rank0_store: Arc::new(Mutex::new(HashMap::new())),
                    })
                },
            )
            .unwrap(),
        );
        let aliases = Arc::new(RwLock::new(models::ModelAliases::new(
            config.clone(),
            capabilities.clone(),
            Vec::new(),
            Vec::new(),
            None,
        )));
        let state = Arc::new(HttpState {
            first_response: Arc::new(super::super::latency::FirstResponseSamples::default()),
            log_to_stderr: false,
            runtime: super::super::ServingRuntime::Text {
                model: runtime.clone(),
                grammar: None,
            },
            capabilities,
            frontend,
            images: None,
            frontend_slots: Arc::new(tokio::sync::Semaphore::new(2)),
            ingress_slots: Arc::new(tokio::sync::Semaphore::new(8)),
            control_slots: Arc::new(tokio::sync::Semaphore::new(16)),
            telemetry_slots: Arc::new(tokio::sync::Semaphore::new(16)),
            websockets: Arc::default(),
            max_body_bytes: 1024 * 1024,
            frontend_capacity: 2,
            ingress_capacity: 8,
            run: super::super::run_id(),
            ids: Default::default(),
            api_key: Some("serving-key".to_owned()),
            allowed_origins: Vec::new(),
            admin_api_key: Some(TEST_ADMIN_KEY.to_owned()),
            allow_unauthenticated_admin: false,
            owner_header: None,
            enable_grpc_continuations: false,
            videos: None,
            voice_store: None,
            responses: Arc::new(super::super::responses::ResponseStore::default()),
            continuations: Arc::new(super::super::continuations::ContinuationStore::default()),
            served_names: Vec::new(),
            thinking_token_budget: None,
            thinking_loop_guard: super::super::ThinkingLoopGuardMode::Off,
            alias_thinking_loop_guards: std::collections::BTreeMap::new(),
            context_hint: String::new(),
            capacity_hint: String::new(),
            response_model: config.model_id.clone(),
            aliases,
            overlays: OverlayManager::empty(),
            observatory: super::super::observatory::ObservatoryState::empty(),
            started: Instant::now(),
            generated: Mutex::new(VecDeque::new()),
            accepting: Mutex::new(true),
            sleep_paused_admission: AtomicBool::new(false),
            sleep_on_idle: None,
            sleep_on_idle_level: crate::execution::IdleSleepLevel::Level2,
            wake_on_request: false,
            last_activity_ms: Default::default(),
            shutdown_tx: tokio::sync::watch::channel(false).0,
            admin_lock: Arc::new(tokio::sync::Mutex::new(())),
            in_flight_wake: Mutex::new(None),
            chat_prefixes: Mutex::new(super::super::http::ChatPrefixCache::default()),
            traces: Arc::new(super::super::traces::TraceStore::default()),
            streams: Arc::new(crate::stream::StreamManager::default()),
            qos: None,
        });

        // W5-P2-01 decision matrix for mounting `/v1/{sleep,wake_up,cache/reset}` on main:
        assert!(!super::super::should_mount_admin_control_on_main(true, false, false, true));
        assert!(!super::super::should_mount_admin_control_on_main(true, true, false, true));
        assert!(!super::super::should_mount_admin_control_on_main(false, true, false, true));
        assert!(!super::super::should_mount_admin_control_on_main(false, false, false, false));
        assert!(super::super::should_mount_admin_control_on_main(false, false, true, false));
        assert!(super::super::should_mount_admin_control_on_main(false, false, true, true));
        assert!(super::super::should_mount_admin_control_on_main(false, false, false, true));

        let main_sep = super::super::router_with_admin_control(
            state.clone(),
            &[],
            state.max_body_bytes,
            false,
        )
        .layer(axum::Extension(super::super::AdminListenerEnabled(false)));
        let admin_sep = super::super::router_with_admin_control(
            state.clone(),
            &[],
            state.max_body_bytes,
            true,
        )
        .route_layer(axum::middleware::from_fn(require_loopback_peer))
        .merge(admin_router(state.clone()))
        .layer(axum::Extension(super::super::AdminListenerEnabled(true)));
        let main_loopback = super::super::router_with_admin_control(
            state.clone(),
            &[],
            state.max_body_bytes,
            true,
        )
        .layer(axum::Extension(super::super::AdminListenerEnabled(true)));

        let spawn_router = |app: axum::Router| async move {
            let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = tcp.local_addr().unwrap();
            let listener = super::super::listener::HttpListener::new(tcp);
            let task = tokio::spawn(super::super::listener::serve_http(
                listener,
                app,
                std::future::pending(),
            ));
            (addr, task)
        };
        let (main_sep_addr, main_sep_task) = spawn_router(main_sep).await;
        let (admin_sep_addr, admin_sep_task) = spawn_router(admin_sep).await;
        let (main_lb_addr, main_lb_task) = spawn_router(main_loopback).await;

        let admin_bearer = format!("Bearer {TEST_ADMIN_KEY}");
        for (method, path, body) in [
            ("GET", "/v1/sleep", &b""[..]),
            ("POST", "/v1/sleep", br#"{"level":1}"#),
            ("POST", "/v1/wake_up", b"{}"),
            ("POST", "/v1/cache/reset", b"{}"),
        ] {
            let bearer = admin_bearer.clone();
            let (st, _) = tokio::task::spawn_blocking(move || {
                http_request_raw_with_auth(
                    main_sep_addr,
                    method,
                    path,
                    Some("application/json"),
                    Some(&bearer),
                    body,
                )
            })
            .await
            .unwrap();
            assert_eq!(
                st, 404,
                "separated serving port must return 404 for {method} {path}"
            );
        }

        // Separated admin listener keeps /v1/sleep mounted behind admin_authorize.
        let (st, _) = tokio::task::spawn_blocking(move || {
            http_request_raw_with_auth(admin_sep_addr, "GET", "/v1/sleep", None, None, b"")
        })
        .await
        .unwrap();
        assert_eq!(st, 401);
        let (st, body) = tokio::task::spawn_blocking(move || {
            http_request_raw(admin_sep_addr, "GET", "/v1/sleep", None, b"")
        })
        .await
        .unwrap();
        assert_eq!(st, 200, "{body}");

        // Non-separated loopback main listener keeps /v1/sleep mounted behind admin_authorize.
        let (st, _) = tokio::task::spawn_blocking(move || {
            http_request_raw_with_auth(main_lb_addr, "GET", "/v1/sleep", None, None, b"")
        })
        .await
        .unwrap();
        assert_eq!(st, 401);
        let (st, body) = tokio::task::spawn_blocking(move || {
            http_request_raw(main_lb_addr, "GET", "/v1/sleep", None, b"")
        })
        .await
        .unwrap();
        assert_eq!(st, 200, "{body}");

        main_sep_task.abort();
        admin_sep_task.abort();
        main_lb_task.abort();
        let _ = runtime.close();
    }

    /// `W4A-P2-04`: Pure-Rust per-batch `lora_global_active` gating via inline
    /// `StepSideband::persistent_uploads` (zero `.flare` re-export, zero drains):
    /// - (a) Stock-only step with loaded LoRA (`lora_global_active=1`) transitions `1 -> 0`.
    /// - (b) Steady-state Stock step emits `0` `lora_global_active` uploads.
    /// - (c) Ultra (`lora_slot=0, lora_scale=1.0`) and Secure (`span_lora_slot=1,
    ///       span_lora_scale=1.0` + non-empty `untrusted_spans`) transition `0 -> 1`.
    /// - (d) Returning to Stock transitions `1 -> 0`.
    /// - (g) External `upload_rank_buffers` touching `lora_global_active` resets cache to `None`.
    /// - (h) `span_lora_slot=1, span_lora_scale=1.0` with EMPTY `untrusted_spans` stays `0`.
    #[test]
    fn lora_global_active_gates_per_step_inline_via_sideband() {
        use crate::model::contract::{
            CoreParameter, CoreParameterRange, GraphOperation, InputIndexing, ValueSource,
        };

        let (mut config, mut manifest, frontend) = test_overlay_model_and_manifest(1);
        for (name, def, min, max) in [
            ("span_lora_slot", -1.0_f32, -1.0_f32, 3.0_f32),
            ("span_lora_scale", 0.0_f32, -4.0_f32, 4.0_f32),
        ] {
            config.contract.core_parameters.push(CoreParameter {
                name: name.into(),
                default_value: def,
                range: Some(CoreParameterRange { min, max }),
            });
        }
        for graph in &mut config.contract.graphs {
            if matches!(
                graph.kind,
                GraphOperation::Prefill
                    | GraphOperation::TerminalPrefill
                    | GraphOperation::ScoredPrefill
                    | GraphOperation::Resume
                    | GraphOperation::Decode
                    | GraphOperation::Speculative
                    | GraphOperation::Mixed
            ) {
                for (buf, param) in [
                    ("request_span_lora_slot", "span_lora_slot"),
                    ("request_span_lora_scale", "span_lora_scale"),
                ] {
                    let mut binding = crate::model::testing::binding(
                        buf,
                        ValueSource::CoreParameter,
                        InputIndexing::RequestRow,
                        0,
                        0,
                    );
                    binding.parameter = param.into();
                    graph.inputs.push(binding);
                }
            }
        }
        let preserved_lora: Vec<BufferDescriptor> = manifest
            .buffers
            .iter()
            .filter(|b| b.name.starts_with("lora_"))
            .cloned()
            .collect();
        manifest = crate::model::testing::manifest(&config);
        for (i, graph) in manifest.graphs.iter_mut().enumerate() {
            graph.handle = i + 1;
            graph.estimated_duration_ns = match graph.kind {
                crate::execution::GraphKind::Snapshot | crate::execution::GraphKind::Restore => 10,
                _ => 10_000,
            };
        }
        let mut next_addr = manifest
            .buffers
            .iter()
            .map(|b| b.address + b.nbytes)
            .max()
            .unwrap_or(0x10_0000)
            .next_multiple_of(4096);
        for mut buf in preserved_lora {
            buf.address = next_addr;
            next_addr = next_addr.saturating_add(buf.nbytes.max(64)).next_multiple_of(4096);
            manifest.buffers.push(buf);
        }
        let req_cap = config.limits.request_capacity();
        for (name, dtype, shape) in [
            ("obs_untrusted_active", Dtype::Int32, vec![1]),
            ("obs_untrusted_span_counts", Dtype::Int32, vec![req_cap]),
            (
                "obs_untrusted_spans",
                Dtype::Int32,
                vec![req_cap, MAX_UNTRUSTED_SPANS, 2],
            ),
        ] {
            let b = make_buffer(name, dtype, shape, next_addr);
            next_addr = next_addr.saturating_add(b.nbytes.max(64)).next_multiple_of(4096);
            manifest.buffers.push(b);
        }

        let rank0_store = Arc::new(Mutex::new(HashMap::new()));
        let lora_uploads = Arc::new(Mutex::new(Vec::<i32>::new()));
        let upload_rank_calls = Arc::new(AtomicUsize::new(0));

        struct LoraSidebandSpy {
            inner: MockOverlayExecutor,
            lora_uploads: Arc<Mutex<Vec<i32>>>,
            upload_rank_calls: Arc<AtomicUsize>,
        }
        impl crate::server::runtime::RuntimeExecutor for LoraSidebandSpy {
            fn manifest(&self) -> &crate::execution::ExecutionManifest {
                self.inner.manifest()
            }
            fn can_submit_step(&self, g: usize, req_empty: bool, blocks: bool) -> bool {
                self.inner.can_submit_step(g, req_empty, blocks)
            }
            fn next_fence(&self) -> Result<crate::cache::Fence> {
                self.inner.next_fence()
            }
            fn submit_step(
                &mut self,
                g: usize,
                u: &[crate::execution::Upload<'_>],
                req_empty: bool,
                blocks: bool,
            ) -> Result<Option<crate::cache::Fence>> {
                self.inner.submit_step(g, u, req_empty, blocks)
            }
            fn submit_step_with_sideband(
                &mut self,
                g: usize,
                u: &[crate::execution::Upload<'_>],
                req_empty: bool,
                blocks: bool,
                sideband: crate::execution::StepSideband,
            ) -> Result<Option<crate::cache::Fence>> {
                for up in &sideband.persistent_uploads {
                    if up.buffer == "lora_global_active" {
                        let val = i32::from_le_bytes(up.bytes[..4].try_into().unwrap());
                        self.lora_uploads.lock().unwrap().push(val);
                    }
                }
                self.inner
                    .submit_step_with_sideband(g, u, req_empty, blocks, sideband)
            }
            fn poll(&mut self) -> Result<Option<crate::execution::FrameCompletion>> {
                self.inner.poll()
            }
            fn park(&self) -> bool {
                self.inner.park()
            }
            fn outstanding(&self) -> usize {
                self.inner.outstanding()
            }
            fn has_copy_gate(&self) -> bool {
                self.inner.has_copy_gate()
            }
            fn set_offload_background_urgent(&self, urgent: bool) {
                self.inner.set_offload_background_urgent(urgent)
            }
            fn world_size(&self) -> usize {
                self.inner.world_size()
            }
            fn upload_rank_buffers(&mut self, per_rank: Vec<Vec<OwnedUpload>>) -> Result<()> {
                self.upload_rank_calls.fetch_add(1, Ordering::AcqRel);
                self.inner.upload_rank_buffers(per_rank)
            }
            fn read_rank0_buffer(
                &mut self,
                buffer: &str,
                offset: usize,
                nbytes: usize,
            ) -> Result<Vec<u8>> {
                self.inner.read_rank0_buffer(buffer, offset, nbytes)
            }
            fn close(&mut self) -> crate::Shutdown {
                self.inner.close()
            }
        }

        let store_for_exec = Arc::clone(&rank0_store);
        let uploads_for_exec = Arc::clone(&lora_uploads);
        let calls_for_exec = Arc::clone(&upload_rank_calls);
        let runtime = Arc::new(
            super::super::ModelRuntime::start_with_executor(
                manifest,
                config.clone(),
                8,
                64,
                frontend,
                crate::scheduler::PolicyConfig::default(),
                crate::scheduler::DiffusionPolicyConfig::default(),
                move |m| {
                    let cap = m.request_capacity();
                    Ok(LoraSidebandSpy {
                        inner: MockOverlayExecutor {
                            manifest: m,
                            world_size: 1,
                            next_fence: 1,
                            outstanding: VecDeque::new(),
                            slot_consumed: vec![0; cap],
                            slot_generated: vec![0; cap],
                            submitted_frames: Arc::new(AtomicUsize::new(0)),
                            hold_frame: Arc::new(AtomicBool::new(false)),
                            upload_log: Arc::new(Mutex::new(Vec::new())),
                            rank0_store: store_for_exec,
                        },
                        lora_uploads: uploads_for_exec,
                        upload_rank_calls: calls_for_exec,
                    })
                },
            )
            .unwrap(),
        );

        let run_req = |tokens: Vec<u32>,
                       lora_slot: f32,
                       lora_scale: f32,
                       span_slot: f32,
                       span_scale: f32,
                       spans: Vec<[u32; 2]>| {
            let mut raw = CoreParameters::new();
            raw.insert("lora_slot".into(), lora_slot);
            raw.insert("lora_scale".into(), lora_scale);
            raw.insert("span_lora_slot".into(), span_slot);
            raw.insert("span_lora_scale".into(), span_scale);
            let resolved = config.contract.resolve_core_parameters(&raw).unwrap();
            let n = tokens.len();
            let mut stream = runtime
                .generate(super::super::Prompt {
                    tokens,
                    prediction_tokens: Vec::new(),
                    message_boundaries: Vec::new(),
                    data: crate::model::PromptData {
                        positions: (0..n).map(|i| [i as i64; 3]).collect(),
                        vision_token_indices: vec![-1; n],
                        ..Default::default()
                    },
                    conditioned_inputs: Vec::new(),
                    conditioning: Vec::new(),
                    sampling: crate::model::SamplingParameters::default(),
                    core_parameters: resolved,
                    max_new_tokens: 1,
                    reasoning_cut: None,
                    thinking_loop_guard: super::super::ThinkingLoopGuardMode::Off,
                    thinking_loop_close: Vec::new(),
                    thinking_loop_output: None,
                    stop_sequences: Vec::new(),
                    stop_strings: Vec::new(),
                    grammar: None,
                    reasoning_start: None,
                    reasoning_end_markers: Vec::new(),
                    reasoning_close_spelling: false,
                    tml_guard: None,
                    ignore_eos: false,
                    cache_salt: None,
                    cache_write_policy: Default::default(),
                    logprobs: false,
                    logprob_token_ids: Vec::new(),
                    prompt_logprobs: false,
                    prefill_only: false,
                    preserve_message_anchor: false,
                    defer_uneconomical_anchor: false,
                    overlay_digest: crate::cache::OverlayDigest::default(),
                    overlay_lease: None,
                    untrusted_spans: spans,
                    observatory_probe: false,
                    observatory_flags: Default::default(),
                    tap_recorder: None,
                })
                .unwrap();
            let mut finished = false;
            while let Some(ev) = stream.events.blocking_recv() {
                if matches!(ev, super::super::GenerationEvent::Finished { .. }) {
                    finished = true;
                    break;
                }
            }
            assert!(finished, "request failed to finish");
        };

        // Simulate a loaded LoRA setting lora_global_active = 1 on GPU.
        runtime
            .upload_rank_buffers(vec![vec![OwnedUpload {
                buffer: "lora_global_active".into(),
                offset: 0,
                bytes: 1i32.to_le_bytes().to_vec(),
            }]])
            .unwrap();
        assert_eq!(read_store_i32s(&rank0_store, "lora_global_active"), vec![1]);
        upload_rank_calls.store(0, Ordering::Release);

        // (a) Stock-only step transitions lora_global_active 1 -> 0 inline via sideband.
        run_req(vec![1, 2, 3, 4], -1.0, 0.0, -1.0, 0.0, Vec::new());
        assert_eq!(*lora_uploads.lock().unwrap(), vec![0]);
        assert_eq!(read_store_i32s(&rank0_store, "lora_global_active"), vec![0]);
        assert_eq!(upload_rank_calls.load(Ordering::Acquire), 0);

        // (b) Steady-state Stock step emits 0 lora_global_active sideband uploads.
        run_req(vec![5, 6, 7, 8], -1.0, 0.0, -1.0, 0.0, Vec::new());
        assert_eq!(*lora_uploads.lock().unwrap(), vec![0]);
        assert_eq!(upload_rank_calls.load(Ordering::Acquire), 0);

        // (c) Ultra (lora_slot=0, lora_scale=1.0) transitions 0 -> 1; repeat emits 0 uploads.
        run_req(vec![9, 10, 11, 12], 0.0, 1.0, -1.0, 0.0, Vec::new());
        assert_eq!(*lora_uploads.lock().unwrap(), vec![0, 1]);
        assert_eq!(read_store_i32s(&rank0_store, "lora_global_active"), vec![1]);
        run_req(vec![13, 14, 15, 16], 0.0, 1.0, -1.0, 0.0, Vec::new());
        assert_eq!(*lora_uploads.lock().unwrap(), vec![0, 1]);

        // (d) Returning to Stock transitions 1 -> 0.
        run_req(vec![17, 18, 19, 20], -1.0, 0.0, -1.0, 0.0, Vec::new());
        assert_eq!(*lora_uploads.lock().unwrap(), vec![0, 1, 0]);
        assert_eq!(read_store_i32s(&rank0_store, "lora_global_active"), vec![0]);

        // (h) span_lora_slot=1, span_lora_scale=1.0 with EMPTY untrusted_spans stays 0.
        run_req(vec![21, 22, 23, 24], -1.0, 0.0, 1.0, 1.0, Vec::new());
        assert_eq!(*lora_uploads.lock().unwrap(), vec![0, 1, 0]);
        assert_eq!(read_store_i32s(&rank0_store, "lora_global_active"), vec![0]);

        // (c2) Secure (span_lora_slot=1, span_lora_scale=1.0 + non-empty untrusted_spans) -> 1.
        run_req(vec![25, 26, 27, 28], -1.0, 0.0, 1.0, 1.0, vec![[1, 3]]);
        assert_eq!(*lora_uploads.lock().unwrap(), vec![0, 1, 0, 1]);
        assert_eq!(read_store_i32s(&rank0_store, "lora_global_active"), vec![1]);

        // (d2) Returning to Stock transitions 1 -> 0.
        run_req(vec![29, 30, 31, 32], -1.0, 0.0, -1.0, 0.0, Vec::new());
        assert_eq!(*lora_uploads.lock().unwrap(), vec![0, 1, 0, 1, 0]);
        assert_eq!(read_store_i32s(&rank0_store, "lora_global_active"), vec![0]);

        // (g) External upload_rank_buffers touching lora_global_active resets cache to None,
        //     so the next Stock step re-evaluates and emits 1 -> 0 again.
        runtime
            .upload_rank_buffers(vec![vec![OwnedUpload {
                buffer: "lora_global_active".into(),
                offset: 0,
                bytes: 1i32.to_le_bytes().to_vec(),
            }]])
            .unwrap();
        upload_rank_calls.store(0, Ordering::Release);
        run_req(vec![33, 34, 35, 36], -1.0, 0.0, -1.0, 0.0, Vec::new());
        assert_eq!(*lora_uploads.lock().unwrap(), vec![0, 1, 0, 1, 0, 0]);
        assert_eq!(read_store_i32s(&rank0_store, "lora_global_active"), vec![0]);
        assert_eq!(upload_rank_calls.load(Ordering::Acquire), 0);

        let _ = runtime.close();
    }
}
