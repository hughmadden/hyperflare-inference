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
        atomic::{AtomicUsize, Ordering},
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
    routing::{get, patch},
};
use base64::Engine as _;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::sync::Notify;

use crate::{
    AdmissionError, Error, Result,
    cache::OverlayDigest,
    execution::{BufferDescriptor, Dtype, OwnedUpload},
    model::{CoreParameters, ModelConfig},
};

use super::{HttpState, models};

/// Maximum allowed `.safetensors` JSON header size (16 MiB).
pub const MAX_SAFETENSORS_HEADER_BYTES: usize = 16 * 1024 * 1024;
/// Maximum allowed `.safetensors` payload size accepted via admin HTTP or file load (512 MiB).
pub const MAX_SAFETENSORS_FILE_BYTES: usize = 512 * 1024 * 1024;
/// Maximum HTTP request body size on `POST /admin/loras` (allows base64 overhead on large adapters).
pub(super) const MAX_ADMIN_LORA_BODY_BYTES: usize = 700 * 1024 * 1024;
/// Maximum HTTP request body size on `POST /admin/steering` and `POST /admin/lexotomy`
/// (multi-layer 4-stream sculpt locks / steering payloads can exceed Axum's 2 MiB default).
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
    pub max_ablate: usize,
    pub num_layers: usize,
    pub num_streams: usize,
    pub hidden_size: usize,
    pub total_vram_bytes: usize,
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
    pub lexotomy: Option<LexotomyGeometry>,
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
    /// Discover exported LoRA, dynamic steering, and lexotomy overlay geometry from
    /// `ExecutionManifest.buffers`.
    pub fn discover(
        buffers: &[BufferDescriptor],
        world_size: usize,
        vocab_size: usize,
    ) -> Result<Self> {
        let world_size = world_size.max(1);
        let lora = discover_lora_geometry(buffers, world_size)?;
        let steering = discover_steering_geometry(buffers)?;
        let lexotomy = discover_lexotomy_geometry(buffers, vocab_size)?;
        Ok(Self {
            world_size,
            lora,
            steering,
            lexotomy,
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
    let flags = expect_buf(buffers, "obs_steer_flags", Dtype::Int32, 1)?;
    if flags.shape != [2] {
        return Err(Error::execution(
            crate::ExecutionError::Manifest,
            format!("obs_steer_flags expected int32[2], found {:?}", flags.shape),
        ));
    }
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
    let total_vram_bytes = [flags, dirs, meta, betas, add_mask, add_plain, add_rms]
        .iter()
        .fold(0usize, |acc, b| acc.saturating_add(b.nbytes));
    Ok(Some(SteeringGeometry {
        max_ablate,
        num_layers,
        num_streams,
        hidden_size,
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
///   `[base_model.model.][language_model.]blocks.<L>.<proj>.lora_{a,b}`
///   with shapes `A: [in, r]`, `B: [r, out]`.
///
/// Fail-closed: rejects any unrecognized prefix, projection suffix, or trailing segment.
fn parse_peft_tensor_key(key: &str) -> Result<(usize, LoraProjection, LoraMatrixSide, bool, String)> {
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
    let header_str = std::str::from_utf8(&bytes[8..data_start]).map_err(|_| {
        Error::admission(
            AdmissionError::Invalid,
            "safetensors header is not valid UTF-8",
        )
    })?;
    let header_json: Value = serde_json::from_str(header_str).map_err(|e| {
        Error::admission(
            AdmissionError::Invalid,
            format!("safetensors header is not valid JSON: {e}"),
        )
    })?;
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
    let meta = std::fs::metadata(path).map_err(|e| {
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
    std::fs::read(path).map_err(|e| {
        Error::admission(
            AdmissionError::Invalid,
            format!("cannot read {label}: {e}"),
        )
    })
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
/// While at least one `Arc<OverlaySlotLease>` is alive (from admission until the scheduler
/// worker drops `Incoming` after all GPU frames referencing that request complete), the slot
/// cannot be overwritten or recycled.
pub(crate) struct OverlaySlotLease {
    tracker: Arc<SlotRefTracker>,
}

impl Drop for OverlaySlotLease {
    fn drop(&mut self) {
        let prev = self.tracker.active_requests.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            self.tracker.zero_notify.notify_waiters();
        }
    }
}

#[derive(Clone)]
struct LoadedLoraSlot {
    name: String,
    slot: usize,
    scale: f32,
    allowed_scales: Vec<f32>,
    alias: Option<String>,
    uncensored_alias: Option<String>,
    safetensors_sha256: [u8; 32],
    effective_digest: [u8; 32],
    max_adapter_rank: usize,
    active_tensor_bytes: usize,
    active_layers: Vec<usize>,
    active_projections: Vec<&'static str>,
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
    betas: Vec<f32>,
}

#[derive(Clone, Debug, Serialize)]
struct AdditiveLayerSummary {
    layer: usize,
    plain: bool,
    rms_matched: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct LexotomyEntry {
    pub token_id: u32,
    pub bias: f32,
}

struct LiveOverlayState {
    slots: Vec<Option<LoadedLoraSlot>>,
    dynamic_steering_digest: Option<[u8; 32]>,
    steering_summary: SteeringSummary,
    base_steering: SteeringRequest,
    lexotomy_entries: Vec<LexotomyEntry>,
}

/// Owns hot-loaded LoRA slots, dynamic steering, dynamic lexotomy, per-slot active request
/// refcounting, and dynamic model alias synchronization.
pub(crate) struct OverlayManager {
    geometry: OverlayGeometry,
    lora_dir: Option<PathBuf>,
    live: RwLock<LiveOverlayState>,
    /// Serializes admin mutations (`POST`/`PATCH`/`DELETE`) so concurrent uploads and slot
    /// allocation never race.
    mutation_lock: Arc<tokio::sync::Mutex<()>>,
}

impl OverlayManager {
    pub(crate) fn new(
        mut geometry: OverlayGeometry,
        lora_dir: Option<PathBuf>,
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
        Ok(Self {
            geometry,
            lora_dir,
            live: RwLock::new(LiveOverlayState {
                slots: (0..num_slots).map(|_| None).collect(),
                dynamic_steering_digest: None,
                steering_summary: SteeringSummary::default(),
                base_steering: SteeringRequest::default(),
                lexotomy_entries: Vec::new(),
            }),
            mutation_lock: Arc::new(tokio::sync::Mutex::new(())),
        })
    }

    pub(super) fn steering_geometry(&self) -> Option<&SteeringGeometry> {
        self.geometry.steering.as_ref()
    }

    pub(super) fn snapshot_steering(&self) -> SteeringRequest {
        self.live
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .base_steering
            .clone()
    }

    pub(super) fn mutation_lock(&self) -> &Arc<tokio::sync::Mutex<()>> {
        &self.mutation_lock
    }

    pub(super) fn has_active_steering(&self) -> bool {
        self.live
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .dynamic_steering_digest
            .is_some()
    }

    /// Validate and pack per-rank dynamic steering uploads without mutating the live
    /// `dynamic_steering_digest` or `base_steering` state used by queued user requests.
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
        let normalized = if spec.clear {
            SteeringRequest::default()
        } else {
            spec
        };
        let (uploads, _, _) =
            pack_steering_uploads(normalized, geom, self.geometry.world_size)?;
        Ok(uploads)
    }

    /// Pack and upload a dynamic steering specification across all ranks, updating live digest
    /// and stored base specification atomically. Caller must hold [`Self::mutation_lock`].
    pub(super) fn apply_steering_spec(
        &self,
        spec: SteeringRequest,
        upload: &dyn Fn(Vec<Vec<OwnedUpload>>) -> Result<()>,
    ) -> Result<Value> {
        let Some(geom) = self.geometry.steering.as_ref() else {
            return Err(Error::admission(
                AdmissionError::Feature,
                "dynamic steering overlay buffers are not exported in this model core",
            ));
        };
        let normalized = if spec.clear {
            SteeringRequest::default()
        } else {
            spec
        };
        let (uploads, digest, summary) =
            pack_steering_uploads(normalized.clone(), geom, self.geometry.world_size)?;
        upload(uploads)?;
        {
            let mut live = self.live.write().unwrap_or_else(|e| e.into_inner());
            live.dynamic_steering_digest = digest;
            live.steering_summary = summary;
            live.base_steering = normalized;
        }
        Ok(self.status_steering_json())
    }

    #[cfg(test)]
    pub(crate) fn empty() -> Arc<Self> {
        Arc::new(
            Self::new(OverlayGeometry::default(), None, || Ok(None))
                .expect("empty overlay geometry is valid"),
        )
    }

    /// Resolve a request's active overlay digest and acquire a RAII refcount lease on the
    /// referenced LoRA slot (when `lora_slot >= 0` and `lora_scale != 0.0`).
    ///
    /// When `lora_slot < 0` or `lora_scale == 0.0` AND dynamic steering is disabled, returns
    /// `(OverlayDigest::default(), None)` with zero allocation.
    pub(crate) fn acquire_request_binding(
        &self,
        model: &ModelConfig,
        core_parameters: &CoreParameters,
    ) -> Result<(OverlayDigest, Option<Arc<OverlaySlotLease>>)> {
        let resolved_lora = resolve_request_lora(model, core_parameters)?;
        let live = self.live.read().unwrap_or_else(|e| e.into_inner());
        let dynamic_steering_digest = live.dynamic_steering_digest;
        let Some((slot, _scale)) = resolved_lora else {
            return Ok((
                OverlayDigest {
                    lora_slot_digest: None,
                    dynamic_steering_digest,
                },
                None,
            ));
        };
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
                    "requested lora_slot {slot} exceeds exported slot count {}",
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
        entry.tracker.active_requests.fetch_add(1, Ordering::AcqRel);
        let lease = Arc::new(OverlaySlotLease {
            tracker: Arc::clone(&entry.tracker),
        });
        Ok((
            OverlayDigest {
                lora_slot_digest: Some(entry.effective_digest),
                dynamic_steering_digest,
            },
            Some(lease),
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
                    Some(serde_json::from_slice::<AdapterConfig>(&cfg_bytes).map_err(|e| {
                        Error::admission(
                            AdmissionError::Invalid,
                            format!("invalid adapter_config.json: {e}"),
                        )
                    })?)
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
        upload(per_rank)?;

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
            safetensors_sha256: parsed.safetensors_sha256,
            effective_digest: parsed.effective_digest,
            max_adapter_rank: parsed.max_adapter_rank,
            active_tensor_bytes: parsed.active_tensor_bytes,
            active_layers,
            active_projections,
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
            }),
            Some(geom) => json!({
                "supported": true,
                "active": live.dynamic_steering_digest.is_some(),
                "max_ablate": geom.max_ablate,
                "num_layers": geom.num_layers,
                "num_streams": geom.num_streams,
                "hidden_size": geom.hidden_size,
                "vram_bytes": geom.total_vram_bytes,
                "digest": live.dynamic_steering_digest.as_ref().map(hex_32),
                "num_ablate": live.steering_summary.num_ablate,
                "any_additive": live.steering_summary.any_additive,
                "ablations_meta": live.steering_summary.ablations_meta,
                "active_additive_layers": live.steering_summary.active_additive_layers,
            }),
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
    safetensors_bytes: Bytes,
    adapter_config: Option<AdapterConfig>,
}

fn resolve_request_lora(
    model: &ModelConfig,
    core_parameters: &CoreParameters,
) -> Result<Option<(usize, f32)>> {
    let Some(slot_decl) = model.contract.core_parameter("lora_slot") else {
        return Ok(None);
    };
    let slot_val = core_parameters
        .get("lora_slot")
        .copied()
        .unwrap_or(slot_decl.default_value);
    let scale_val = core_parameters
        .get("lora_scale")
        .copied()
        .unwrap_or_else(|| {
            model
                .contract
                .core_parameter("lora_scale")
                .map_or(0.0, |p| p.default_value)
        });
    let scale_val = crate::model::contract::canonical_core_parameter(scale_val);
    if !slot_val.is_finite() || !scale_val.is_finite() {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "lora_slot and lora_scale must be finite numbers",
        ));
    }
    if slot_val < 0.0 || scale_val == 0.0 {
        return Ok(None);
    }
    let rounded = slot_val.round();
    if (slot_val - rounded).abs() > 1e-6 {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!("lora_slot must be an integer slot index, got {slot_val}"),
        ));
    }
    Ok(Some((rounded as usize, scale_val)))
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

fn hex_32(bytes: &[u8; 32]) -> String {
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
}

fn default_one() -> f32 {
    1.0
}

fn pack_steering_uploads(
    spec: SteeringRequest,
    geom: &SteeringGeometry,
    world_size: usize,
) -> Result<(Vec<Vec<OwnedUpload>>, Option<[u8; 32]>, SteeringSummary)> {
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
        meta[idx * 4] = abl.layer_start as i32;
        meta[idx * 4 + 1] = abl.layer_end as i32;
        meta[idx * 4 + 2] = abl.stream_mask as i32;
        meta[idx * 4 + 3] = i32::from(abl.positive_only);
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
            betas: clean_betas,
        });
    }

    let mut add_mask = vec![0i32; geom.num_layers];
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
        let (mode_bit, target_buf) = match add.mode.as_str() {
            "plain" => (1i32, &mut add_plain),
            "rms_matched" => (2i32, &mut add_rms),
            other => {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    format!(
                        "additives[{idx}].mode {other:?} must be \"plain\" or \"rms_matched\""
                    ),
                ));
            }
        };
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
        } else {
            add_mask[add.layer] &= !mode_bit;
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
            offset: 0,
            bytes: dir_bytes,
        });
        base_uploads.push(OwnedUpload {
            buffer: "obs_steer_ablate_meta".to_owned(),
            offset: 0,
            bytes: meta_bytes,
        });
        base_uploads.push(OwnedUpload {
            buffer: "obs_steer_ablate_betas".to_owned(),
            offset: 0,
            bytes: beta_bytes,
        });
    }
    for (layer, &m) in add_mask.iter().enumerate() {
        let base = layer * layer_stride;
        let byte_off = base * 4;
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
        offset: 0,
        bytes: add_mask_bytes,
    });
    base_uploads.push(OwnedUpload {
        buffer: "obs_steer_flags".to_owned(),
        offset: 0,
        bytes: flags_bytes,
    });

    let per_rank = (0..world_size).map(|_| base_uploads.clone()).collect();
    let summary = SteeringSummary {
        num_ablate: ablations.len(),
        any_additive,
        ablations_meta,
        active_additive_layers,
    };
    Ok((per_rank, digest, summary))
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

/// Middleware rejecting any request whose TCP peer address is not loopback (`127.0.0.1` / `::1`).
pub(super) async fn require_loopback_peer(request: Request, next: Next) -> Response {
    let is_loopback = request
        .extensions()
        .get::<ConnectInfo<super::listener::PeerAddr>>()
        .is_some_and(|ConnectInfo(super::listener::PeerAddr(addr))| {
            addr.ip().to_canonical().is_loopback()
        });
    if !is_loopback {
        return admin_error(
            StatusCode::FORBIDDEN,
            "overlay admin endpoints accept loopback connections only",
        );
    }
    next.run(request).await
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

/// Construct the loopback-gated `/admin/*` router for LoRA, steering, and lexotomy overlays.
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
            get(get_steering).post(
                post_steering.layer(DefaultBodyLimit::max(MAX_ADMIN_CONTROL_BODY_BYTES)),
            ),
        )
        .route(
            "/admin/lexotomy",
            get(get_lexotomy).post(
                post_lexotomy.layer(DefaultBodyLimit::max(MAX_ADMIN_CONTROL_BODY_BYTES)),
            ),
        )
        .with_state(state.clone())
        .route_layer(middleware::from_fn_with_state(state, super::authorize))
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
                    metadata = Some(serde_json::from_slice(&data).map_err(|e| {
                        Error::admission(
                            AdmissionError::Invalid,
                            format!("invalid multipart metadata JSON: {e}"),
                        )
                    })?);
                }
                "adapter_config" => {
                    adapter_config_field = Some(serde_json::from_slice(&data).map_err(|e| {
                        Error::admission(
                            AdmissionError::Invalid,
                            format!("invalid adapter_config JSON: {e}"),
                        )
                    })?);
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
                    allowed_scales_field = Some(serde_json::from_slice(&data).map_err(|e| {
                        Error::admission(
                            AdmissionError::Invalid,
                            format!("invalid multipart allowed_scales JSON array: {e}"),
                        )
                    })?);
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
        let (name, slot, scale, alias, uncensored_alias, allowed_scales, adapter_config) =
            if let Some(meta) = metadata {
                (
                    meta.name,
                    meta.slot,
                    meta.scale,
                    meta.alias,
                    meta.uncensored_alias,
                    meta.allowed_scales,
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
    let payload: PostLoraJson = serde_json::from_slice(&raw).map_err(|e| {
        Error::admission(
            AdmissionError::Invalid,
            format!("invalid LoRA JSON payload: {e}"),
        )
    })?;
    drop(raw);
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
                        Some(serde_json::from_slice::<AdapterConfig>(&bytes).map_err(|e| {
                            Error::admission(
                                AdmissionError::Invalid,
                                format!("invalid adapter_config.json: {e}"),
                            )
                        })?)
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
    let payload: PatchLoraJson = match serde_json::from_slice(&body) {
        Ok(p) => p,
        Err(err) => {
            return admin_error(
                StatusCode::BAD_REQUEST,
                format!("invalid PATCH /admin/loras payload: {err}"),
            );
        }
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

async fn get_steering(State(state): State<Arc<HttpState>>) -> Response {
    Json(state.overlays.status_steering_json()).into_response()
}

async fn post_steering(
    State(state): State<Arc<HttpState>>,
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
    let spec: SteeringRequest = match serde_json::from_slice(&body) {
        Ok(spec) => spec,
        Err(err) => {
            return admin_error(
                StatusCode::BAD_REQUEST,
                format!("invalid POST /admin/steering JSON: {err}"),
            );
        }
    };
    let _guard = state.overlays.mutation_lock.lock().await;
    let state_for_blocking = Arc::clone(&state);
    let runtime_for_blocking = Arc::clone(&model_runtime);
    match tokio::task::spawn_blocking(move || {
        state_for_blocking
            .overlays
            .apply_steering_spec(spec, &|uploads| runtime_for_blocking.upload_rank_buffers(uploads))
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
    let spec: LexotomyRequest = match serde_json::from_slice(&body) {
        Ok(spec) => spec,
        Err(err) => {
            return admin_error(
                StatusCode::BAD_REQUEST,
                format!("invalid POST /admin/lexotomy JSON: {err}"),
            );
        }
    };
    let (uploads, entries) =
        match pack_lexotomy_uploads(spec, &geom, state.overlays.geometry.world_size) {
            Ok(packed) => packed,
            Err(err) => return map_overlay_error(err),
        };
    let _guard = state.overlays.mutation_lock.lock().await;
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
            self.outstanding.len() < 2 && (!requires_empty_queue || self.outstanding.is_empty())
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
                    crate::execution::GraphKind::Decode | crate::execution::GraphKind::Resume => {
                        self.slot_consumed[s] += 1;
                        if sample_enabled.get(row_idx).copied().unwrap_or(0) != 0 {
                            self.slot_generated[s] += 1;
                            token_id = 2; // EOS token
                        }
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
            Ok(Some(crate::execution::FrameCompletion {
                fence,
                graph_index,
                timing: crate::execution::ExecutionTiming::default(),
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

    fn http_request_raw(
        addr: std::net::SocketAddr,
        method: &str,
        path: &str,
        content_type: Option<&str>,
        body: &[u8],
    ) -> (u16, Value) {
        let mut sock = TcpStream::connect(addr).unwrap();
        sock.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let mut req = format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n");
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
            max_body_bytes: 1024 * 1024,
            frontend_capacity: 2,
            ingress_capacity: 8,
            run: super::super::run_id(),
            ids: Default::default(),
            api_key: None,
            videos: None,
            voice_store: None,
            responses: Arc::new(super::super::responses::ResponseStore::default()),
            continuations: Arc::new(super::super::continuations::ContinuationStore::default()),
            served_names: Vec::new(),
            thinking_token_budget: None,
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
            .acquire_request_binding(runtime.config(), &active_params)
            .unwrap();
        assert!(digest_while_active.lora_slot_digest.is_some());
        assert!(lease.is_some());

        // Zero-scale request acquires NO lease and has empty lora_slot_digest (exact Stock parity).
        let mut zero_scale_params = CoreParameters::new();
        zero_scale_params.insert("lora_slot".into(), 0.0);
        zero_scale_params.insert("lora_scale".into(), 0.0);
        let (zero_digest, zero_lease) = overlays
            .acquire_request_binding(runtime.config(), &zero_scale_params)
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
            .acquire_request_binding(runtime.config(), &CoreParameters::new())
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
            .acquire_request_binding(runtime.config(), &CoreParameters::new())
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
                stop_sequences: Vec::new(),
                stop_strings: Vec::new(),
                grammar: None,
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

        // Malformed suffixes, empty/nested adapter names, or unknown prefixes fail closed.
        for bad_key in [
            "layers.0.attn.linears.wq_a.lora_A..weight",
            "layers.0.attn.linears.wq_a.lora_A.a.b.weight",
            "layers.0.attn.linears.wq_a.lora_A.coding.bias",
            "vision_tower.layers.0.attn.linears.wq_a.lora_A.weight",
            "base_model.model.vision.model.layers.0.attn.linears.wq_a.lora_A.weight",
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
            max_body_bytes: 1024 * 1024,
            frontend_capacity: 2,
            ingress_capacity: 8,
            run: super::super::run_id(),
            ids: Default::default(),
            api_key: None,
            videos: None,
            voice_store: None,
            responses: Arc::new(super::super::responses::ResponseStore::default()),
            continuations: Arc::new(super::super::continuations::ContinuationStore::default()),
            served_names: Vec::new(),
            thinking_token_budget: None,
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
            max_body_bytes: 1024 * 1024,
            frontend_capacity: 2,
            ingress_capacity: 8,
            run: super::super::run_id(),
            ids: Default::default(),
            api_key: None,
            videos: None,
            voice_store: None,
            responses: Arc::new(super::super::responses::ResponseStore::default()),
            continuations: Arc::new(super::super::continuations::ContinuationStore::default()),
            served_names: Vec::new(),
            thinking_token_budget: None,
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

    #[test]
    fn parse_and_shard_native_blocks_format_matches_peft_layout() {
        let buffers = build_overlay_buffers(2, 4, 8, 2, 2, 16, 12, 8, 32, 16, 16);
        let geom = OverlayGeometry::discover(&buffers, 2, 1024).unwrap();
        let lora_geom = geom.lora.as_ref().unwrap();
        assert_eq!(lora_geom.projections[LoraProjection::WqA.id()].as_ref().unwrap().in_global, 16);
        assert_eq!(lora_geom.projections[LoraProjection::SharedW2.id()].as_ref().unwrap().in_global, 16);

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
        let cfg = AdapterConfig {
            r: Some(rank),
            rank: Some(rank),
            lora_alpha: Some(8.0),
            lora_scale: Some(2.0),
            ..Default::default()
        };

        let parsed_peft = parse_and_validate_safetensors(&st_peft, Some(&cfg), lora_geom).unwrap();
        let parsed_native = parse_and_validate_safetensors(&st_native, Some(&cfg), lora_geom).unwrap();
        assert_eq!(parsed_peft.pairs.len(), 1);
        assert_eq!(parsed_native.pairs.len(), 1);
        assert_eq!(parsed_peft.pairs[0].a_bf16, parsed_native.pairs[0].a_bf16);
        assert_eq!(parsed_peft.pairs[0].b_bf16, parsed_native.pairs[0].b_bf16);
        assert_eq!(parsed_peft.pairs[0].peft_scale, 2.0);
        assert_eq!(parsed_native.pairs[0].peft_scale, 2.0);

        let uploads_peft = shard_adapter_for_ranks(&parsed_peft, lora_geom, 0).unwrap();
        let uploads_native = shard_adapter_for_ranks(&parsed_native, lora_geom, 0).unwrap();
        assert_eq!(uploads_peft, uploads_native);

        // Mixed PEFT A + native B on the same projection must fail closed.
        let st_mixed = build_safetensors_bytes(&[
            ("layers.2.attn.linears.wq_a.lora_A.weight", "F32", &[rank, 16], &f32_bytes(&a_peft)),
            ("blocks.2.attn.linears.wq_a.lora_b", "F32", &[rank, 12], &f32_bytes(&b_native)),
        ]);
        assert!(parse_and_validate_safetensors(&st_mixed, Some(&cfg), lora_geom).is_err());
    }
}
