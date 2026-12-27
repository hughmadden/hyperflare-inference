/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Runtime observatory primitives: manifest buffer discovery, live `ITAP`/`ITOK`
//! activation tap pub-sub (`TapHub`), exclusive `ScoredPrefill` probe coordination,
//! and loopback-gated `/admin/observatory/*` HTTP endpoints.
//!
//! All device hooks use a 1-word persistent enable gate (`obs_*_enable[0] == 0` when
//! idle). When `TapHub` has zero subscribers, scheduler submission and completion check
//! a single relaxed atomic load and perform zero extra synchronization, D2H readbacks,
//! or allocations.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering},
    },
    time::Instant,
};

use axum::{
    Json, Router,
    body::{Body, Bytes},
    extract::{DefaultBodyLimit, Request, State},
    handler::Handler as _,
    http::{HeaderValue, StatusCode, header},
    middleware,
    response::{IntoResponse, Response},
    routing::{get, post},
};
use base64::Engine as _;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use tokio::sync::broadcast;

use crate::{
    AdmissionError, Error, Result,
    cache::{OverlayDigest, PrefixCacheWritePolicy},
    execution::{BufferDescriptor, Dtype, OwnedUpload},
    model::{CoreParameters, ModelConfig, PromptData, SamplingParameters},
};

use super::{
    GenerationEvent, HttpState, ModelRuntime, Prompt,
    observatory_math::{
        LayerStatsAccumulator, MAX_COVARIANCE_PROJ_K, MAX_KNOCKOUT_RANDOM,
        MAX_TEACHER_FORCED_TOP_K, MAX_TEACHER_FORCED_WORST_K, evaluate_teacher_forced,
        normalize_unit_l2, resolve_score_positions, sample_orthogonal_unit_directions,
        sanitize_target_logprob, summarize_knockout,
    },
    overlays::{
        AblationInput, AdditiveInput, OverlaySlotLease, SteeringRequest, admin_error,
        map_overlay_error, parse_admin_json, require_loopback_peer,
    },
};

/// Canonical 7 intermediate live-tap layer indices (slot 7 is the pre-norm final mix).
pub const OBS_LIVE_TAP_LAYERS: [usize; 7] = [4, 9, 14, 19, 24, 29, 34];
/// Canonical labels for the 8 live tap slots (`L4..L34` + `Final`).
pub const OBS_LIVE_TAP_LABELS: [&str; 8] = ["L4", "L9", "L14", "L19", "L24", "L29", "L34", "Final"];

/// Little-endian wire magic for `TapHeaderV1` (`"ITAP"`).
pub const TAP_MAGIC_ITAP: u32 = 0x5041_5449;
/// Little-endian wire magic for `TapTokenHeaderV1` (`"ITOK"`).
pub const TAP_MAGIC_ITOK: u32 = 0x4B4F_5449;
/// Binary header version for both `ITAP` and `ITOK`.
pub const TAP_WIRE_VERSION: u16 = 1;
/// Exact byte length of `TapHeaderV1`.
pub const TAP_HEADER_V1_BYTES: usize = 40;
/// Exact byte length of `TapTokenHeaderV1`.
pub const TAP_TOKEN_HEADER_V1_BYTES: usize = 24;

/// Maximum request body size for binary/vector observatory admin uploads (32 MiB).
const MAX_OBSERVATORY_BODY_BYTES: usize = 32 * 1024 * 1024;
/// Maximum FP32 payload size emitted by `pool: "all_tokens"` multi-window extraction (128 MiB).
const MAX_EXTRACT_OUTPUT_BYTES: usize = 128 * 1024 * 1024;
/// Maximum token IDs packed into a single `ITOK` packet when chunking long prefills.
const MAX_ITOK_TOKENS_PER_PACKET: usize = 4096;
/// Bounded broadcast channel depth for live `ITAP`/`ITOK` frames.
const TAP_BROADCAST_CAPACITY: usize = 512;

/// Per-prompt observatory execution controls carried on [`Prompt`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ObservatoryPromptFlags {
    /// Restrict speculative decode proposal width to 1 token (and disable copy drafting)
    /// so recorded live taps remain 1:1 aligned with emitted tokens.
    pub(crate) disable_speculation: bool,
    /// Allow this prompt to admit and execute while exclusive dynamic steering is armed.
    pub(crate) exclusive_steering: bool,
    /// Suppress `TapPhase::Prefill` (`ITAP` + `ITOK`) broadcasts on `TapHub`.
    pub(crate) suppress_tap_hub_prefill: bool,
    /// Suppress `TapPhase::Idle` broadcasts on `TapHub` when this prompt finishes.
    pub(crate) suppress_tap_hub_idle: bool,
    /// Force prompt-end GPU checkpoint publication even when `checkpoint_extra_work_fraction`
    /// is zero (used to hand off impulse-branch KV at `prefix_ids.len()` cleanly).
    pub(crate) capture_prompt_endpoint: bool,
}

// ---------------------------------------------------------------------------
// Exported Observatory Buffer Geometry Auto-Discovery
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TapBufferGeometry {
    pub request_capacity: usize,
    pub num_taps: usize,
    pub hidden_dim: usize,
    pub vram_bytes: usize,
}

impl TapBufferGeometry {
    pub fn row_bytes(&self) -> usize {
        self.num_taps * self.hidden_dim * 2
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProbeBufferGeometry {
    pub num_layers: usize,
    pub probe_max_tokens: usize,
    pub hidden_dim: usize,
    pub vram_bytes: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PatchBufferGeometry {
    pub hidden_dim: usize,
    pub vram_bytes: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectionBufferGeometry {
    pub buffer_capacity: usize,
    pub proj_batch_capacity: usize,
    pub hidden_dim: usize,
    pub vocab_size: usize,
    pub vram_bytes: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ObservatoryGeometry {
    pub tap: Option<TapBufferGeometry>,
    pub probe: Option<ProbeBufferGeometry>,
    pub patch: Option<PatchBufferGeometry>,
    pub projection: Option<ProjectionBufferGeometry>,
    pub scored_prefill_enabled: bool,
    pub total_vram_bytes: usize,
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
            format!("incomplete observatory buffer set: missing required buffer {name:?}"),
        )
    })?;
    if desc.dtype != dtype {
        return Err(Error::execution(
            crate::ExecutionError::Manifest,
            format!(
                "observatory buffer {name:?} expected dtype {dtype:?}, found {:?}",
                desc.dtype
            ),
        ));
    }
    if desc.shape.len() != ndim {
        return Err(Error::execution(
            crate::ExecutionError::Manifest,
            format!(
                "observatory buffer {name:?} expected {ndim}D shape, found {:?}",
                desc.shape
            ),
        ));
    }
    Ok(desc)
}

fn discover_tap_geometry(buffers: &[BufferDescriptor]) -> Result<Option<TapBufferGeometry>> {
    const NAMES: [&str; 3] = ["obs_tap_enable", "obs_tap_written_seq", "obs_tap_buf"];
    let present = NAMES.iter().filter(|n| find_buf(buffers, n).is_some()).count();
    if present == 0 {
        return Ok(None);
    }
    let enable = expect_buf(buffers, "obs_tap_enable", Dtype::Int32, 1)?;
    if enable.shape[0] != 1 {
        return Err(Error::execution(
            crate::ExecutionError::Manifest,
            format!("obs_tap_enable must have shape [1], found {:?}", enable.shape),
        ));
    }
    let seq = expect_buf(buffers, "obs_tap_written_seq", Dtype::Int64, 1)?;
    if seq.shape[0] != 1 {
        return Err(Error::execution(
            crate::ExecutionError::Manifest,
            format!("obs_tap_written_seq must have shape [1], found {:?}", seq.shape),
        ));
    }
    let buf = expect_buf(buffers, "obs_tap_buf", Dtype::Bfloat16, 3)?;
    let (request_capacity, num_taps, hidden_dim) = (buf.shape[0], buf.shape[1], buf.shape[2]);
    if request_capacity == 0 || num_taps == 0 || hidden_dim == 0 || num_taps > 64 {
        return Err(Error::execution(
            crate::ExecutionError::Manifest,
            format!("invalid obs_tap_buf shape {:?}", buf.shape),
        ));
    }
    let vram_bytes = enable
        .nbytes
        .saturating_add(seq.nbytes)
        .saturating_add(buf.nbytes);
    Ok(Some(TapBufferGeometry {
        request_capacity,
        num_taps,
        hidden_dim,
        vram_bytes,
    }))
}

fn discover_probe_geometry(buffers: &[BufferDescriptor]) -> Result<Option<ProbeBufferGeometry>> {
    const NAMES: [&str; 6] = [
        "obs_probe_enable",
        "obs_probe_pos_start",
        "obs_probe_layer_mask",
        "obs_probe_capture_final",
        "obs_probe_layers",
        "obs_probe_final",
    ];
    let present = NAMES.iter().filter(|n| find_buf(buffers, n).is_some()).count();
    if present == 0 {
        return Ok(None);
    }
    let enable = expect_buf(buffers, "obs_probe_enable", Dtype::Int32, 1)?;
    let pos_start = expect_buf(buffers, "obs_probe_pos_start", Dtype::Int32, 1)?;
    let layer_mask = expect_buf(buffers, "obs_probe_layer_mask", Dtype::Int32, 1)?;
    let cap_final = expect_buf(buffers, "obs_probe_capture_final", Dtype::Int32, 1)?;
    let layers = expect_buf(buffers, "obs_probe_layers", Dtype::Bfloat16, 3)?;
    let final_buf = expect_buf(buffers, "obs_probe_final", Dtype::Bfloat16, 2)?;
    if enable.shape[0] != 1 || pos_start.shape[0] != 1 || cap_final.shape[0] != 1 {
        return Err(Error::execution(
            crate::ExecutionError::Manifest,
            "obs_probe scalar control buffers must have shape [1]",
        ));
    }
    let num_layers = layers.shape[0];
    let probe_max_tokens = layers.shape[1];
    let hidden_dim = layers.shape[2];
    if num_layers == 0
        || probe_max_tokens == 0
        || hidden_dim == 0
        || layer_mask.shape[0] != num_layers
        || final_buf.shape[0] != probe_max_tokens
        || final_buf.shape[1] != hidden_dim
    {
        return Err(Error::execution(
            crate::ExecutionError::Manifest,
            format!(
                "inconsistent obs_probe buffer shapes: mask={:?}, layers={:?}, final={:?}",
                layer_mask.shape, layers.shape, final_buf.shape
            ),
        ));
    }
    let vram_bytes = enable
        .nbytes
        .saturating_add(pos_start.nbytes)
        .saturating_add(layer_mask.nbytes)
        .saturating_add(cap_final.nbytes)
        .saturating_add(layers.nbytes)
        .saturating_add(final_buf.nbytes);
    Ok(Some(ProbeBufferGeometry {
        num_layers,
        probe_max_tokens,
        hidden_dim,
        vram_bytes,
    }))
}

fn discover_patch_geometry(buffers: &[BufferDescriptor]) -> Result<Option<PatchBufferGeometry>> {
    const NAMES: [&str; 4] = [
        "obs_patch_enable",
        "obs_patch_meta",
        "obs_patch_params",
        "obs_patch_vec",
    ];
    let present = NAMES.iter().filter(|n| find_buf(buffers, n).is_some()).count();
    if present == 0 {
        return Ok(None);
    }
    let enable = expect_buf(buffers, "obs_patch_enable", Dtype::Int32, 1)?;
    let meta = expect_buf(buffers, "obs_patch_meta", Dtype::Int32, 1)?;
    let params = expect_buf(buffers, "obs_patch_params", Dtype::Float32, 1)?;
    let vec_buf = expect_buf(buffers, "obs_patch_vec", Dtype::Float32, 1)?;
    if enable.shape[0] != 1 || meta.shape[0] != 5 || params.shape[0] != 2 || vec_buf.shape[0] == 0 {
        return Err(Error::execution(
            crate::ExecutionError::Manifest,
            format!(
                "invalid obs_patch buffer shapes: enable={:?}, meta={:?}, params={:?}, vec={:?}",
                enable.shape, meta.shape, params.shape, vec_buf.shape
            ),
        ));
    }
    let vram_bytes = enable
        .nbytes
        .saturating_add(meta.nbytes)
        .saturating_add(params.nbytes)
        .saturating_add(vec_buf.nbytes);
    Ok(Some(PatchBufferGeometry {
        hidden_dim: vec_buf.shape[0],
        vram_bytes,
    }))
}

fn discover_projection_geometry(
    buffers: &[BufferDescriptor],
    max_resume_batch: usize,
) -> Result<Option<ProjectionBufferGeometry>> {
    const NAMES: [&str; 3] = ["obs_proj_enable", "obs_proj_in", "obs_proj_logits"];
    let present = NAMES.iter().filter(|n| find_buf(buffers, n).is_some()).count();
    if present == 0 {
        return Ok(None);
    }
    let enable = expect_buf(buffers, "obs_proj_enable", Dtype::Int32, 1)?;
    let proj_in = expect_buf(buffers, "obs_proj_in", Dtype::Float32, 2)?;
    let proj_logits = expect_buf(buffers, "obs_proj_logits", Dtype::Float32, 2)?;
    if enable.shape[0] != 1 {
        return Err(Error::execution(
            crate::ExecutionError::Manifest,
            format!("obs_proj_enable must have shape [1], found {:?}", enable.shape),
        ));
    }
    let buffer_capacity = proj_in.shape[0];
    let hidden_dim = proj_in.shape[1];
    let vocab_size = proj_logits.shape[1];
    if buffer_capacity == 0
        || hidden_dim == 0
        || vocab_size == 0
        || proj_logits.shape[0] != buffer_capacity
    {
        return Err(Error::execution(
            crate::ExecutionError::Manifest,
            format!(
                "invalid obs_proj shapes: in={:?}, logits={:?}",
                proj_in.shape, proj_logits.shape
            ),
        ));
    }
    let proj_batch_capacity = buffer_capacity.min(max_resume_batch);
    let vram_bytes = enable
        .nbytes
        .saturating_add(proj_in.nbytes)
        .saturating_add(proj_logits.nbytes);
    Ok(Some(ProjectionBufferGeometry {
        buffer_capacity,
        proj_batch_capacity,
        hidden_dim,
        vocab_size,
        vram_bytes,
    }))
}

impl ObservatoryGeometry {
    pub fn discover(
        buffers: &[BufferDescriptor],
        max_resume_batch: usize,
        scored_prefill_enabled: bool,
    ) -> Result<Self> {
        let tap = discover_tap_geometry(buffers)?;
        let probe = discover_probe_geometry(buffers)?;
        let patch = discover_patch_geometry(buffers)?;
        let projection = discover_projection_geometry(buffers, max_resume_batch)?;
        let dims = [
            tap.as_ref().map(|g| g.hidden_dim),
            probe.as_ref().map(|g| g.hidden_dim),
            patch.as_ref().map(|g| g.hidden_dim),
            projection.as_ref().map(|g| g.hidden_dim),
        ];
        if let Some(expected_h) = dims.into_iter().flatten().next()
            && dims.into_iter().flatten().any(|h| h != expected_h)
        {
            return Err(Error::execution(
                crate::ExecutionError::Manifest,
                format!(
                    "mismatched hidden_dim across observatory buffer groups: {dims:?}"
                ),
            ));
        }
        let total_vram_bytes = tap.as_ref().map_or(0, |g| g.vram_bytes)
            + probe.as_ref().map_or(0, |g| g.vram_bytes)
            + patch.as_ref().map_or(0, |g| g.vram_bytes)
            + projection.as_ref().map_or(0, |g| g.vram_bytes);
        Ok(Self {
            tap,
            probe,
            patch,
            projection,
            scored_prefill_enabled,
            total_vram_bytes,
        })
    }

    pub fn is_enabled(&self) -> bool {
        self.tap.is_some()
            || self.probe.is_some()
            || self.patch.is_some()
            || self.projection.is_some()
    }

    pub fn hidden_dim(&self) -> Option<usize> {
        self.probe
            .as_ref()
            .map(|g| g.hidden_dim)
            .or_else(|| self.tap.as_ref().map(|g| g.hidden_dim))
            .or_else(|| self.projection.as_ref().map(|g| g.hidden_dim))
            .or_else(|| self.patch.as_ref().map(|g| g.hidden_dim))
    }

    pub fn num_layers(&self) -> Option<usize> {
        self.probe.as_ref().map(|g| g.num_layers)
    }
}

// ---------------------------------------------------------------------------
// Live ITAP / ITOK Binary Framing & TapHub
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u16)]
pub enum TapPhase {
    Prefill = 0,
    Decode = 1,
    Idle = 2,
}

/// Bit-pack sampling temperature, thinking flag, and acceptance/boost metadata into the
/// 32-bit `reserved` field of `TapHeaderV1`.
pub fn pack_tap_meta(eff_temp: f32, in_thinking: bool, accept_or_boost: f32) -> u32 {
    let t_u16 = if !eff_temp.is_finite() || eff_temp <= 0.0 {
        0u32
    } else if eff_temp >= 65.0 {
        65_000u32
    } else {
        (eff_temp * 1000.0 + 0.5) as u32
    };
    let a_u8 = if !accept_or_boost.is_finite() || accept_or_boost <= 0.0 {
        0u32
    } else if accept_or_boost >= 255.0 {
        255u32
    } else {
        (accept_or_boost + 0.5) as u32
    };
    0x8000_0000u32
        | if in_thinking { 0x4000_0000u32 } else { 0u32 }
        | ((a_u8 & 0xFF) << 16)
        | (t_u16 & 0xFFFF)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TapHeaderV1 {
    pub phase: TapPhase,
    pub num_taps: u16,
    pub hidden_dim: u16,
    pub seq: u32,
    pub token_id: i32,
    pub pos: i32,
    pub spec_accepted: u16,
    pub spec_width: u16,
    pub reserved: u32,
    pub timestamp_us: u64,
}

impl TapHeaderV1 {
    pub fn encode(&self) -> [u8; TAP_HEADER_V1_BYTES] {
        let mut out = [0u8; TAP_HEADER_V1_BYTES];
        out[0..4].copy_from_slice(&TAP_MAGIC_ITAP.to_le_bytes());
        out[4..6].copy_from_slice(&TAP_WIRE_VERSION.to_le_bytes());
        out[6..8].copy_from_slice(&(self.phase as u16).to_le_bytes());
        out[8..10].copy_from_slice(&self.num_taps.to_le_bytes());
        out[10..12].copy_from_slice(&self.hidden_dim.to_le_bytes());
        out[12..16].copy_from_slice(&self.seq.to_le_bytes());
        out[16..20].copy_from_slice(&self.token_id.to_le_bytes());
        out[20..24].copy_from_slice(&self.pos.to_le_bytes());
        out[24..26].copy_from_slice(&self.spec_accepted.to_le_bytes());
        out[26..28].copy_from_slice(&self.spec_width.to_le_bytes());
        out[28..32].copy_from_slice(&self.reserved.to_le_bytes());
        out[32..40].copy_from_slice(&self.timestamp_us.to_le_bytes());
        out
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TapTokenHeaderV1 {
    pub phase: TapPhase,
    pub num_tokens: u16,
    pub pos: i32,
    pub timestamp_us: u64,
}

impl TapTokenHeaderV1 {
    pub fn encode(&self) -> [u8; TAP_TOKEN_HEADER_V1_BYTES] {
        let mut out = [0u8; TAP_TOKEN_HEADER_V1_BYTES];
        out[0..4].copy_from_slice(&TAP_MAGIC_ITOK.to_le_bytes());
        out[4..6].copy_from_slice(&TAP_WIRE_VERSION.to_le_bytes());
        out[6..8].copy_from_slice(&(self.phase as u16).to_le_bytes());
        out[8..10].copy_from_slice(&self.num_tokens.to_le_bytes());
        out[10..12].copy_from_slice(&0u16.to_le_bytes());
        out[12..16].copy_from_slice(&self.pos.to_le_bytes());
        out[16..24].copy_from_slice(&self.timestamp_us.to_le_bytes());
        out
    }
}

/// Prefix `payload` with a 4-byte little-endian length prefix for the chunked stream.
pub fn frame_tap_packet(payload: &[u8]) -> Arc<Vec<u8>> {
    let mut framed = Vec::with_capacity(4 + payload.len());
    framed.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    framed.extend_from_slice(payload);
    Arc::new(framed)
}

pub fn encode_framed_tap_bf16(header: &TapHeaderV1, bf16_payload: &[u8]) -> Arc<Vec<u8>> {
    let payload_len = TAP_HEADER_V1_BYTES + bf16_payload.len();
    let mut framed = Vec::with_capacity(4 + payload_len);
    framed.extend_from_slice(&(payload_len as u32).to_le_bytes());
    framed.extend_from_slice(&header.encode());
    framed.extend_from_slice(bf16_payload);
    Arc::new(framed)
}

pub fn encode_framed_tap_tokens(header: &TapTokenHeaderV1, token_ids: &[i32]) -> Arc<Vec<u8>> {
    let payload_len = TAP_TOKEN_HEADER_V1_BYTES + token_ids.len() * 4;
    let mut framed = Vec::with_capacity(4 + payload_len);
    framed.extend_from_slice(&(payload_len as u32).to_le_bytes());
    framed.extend_from_slice(&header.encode());
    for &id in token_ids {
        framed.extend_from_slice(&id.to_le_bytes());
    }
    Arc::new(framed)
}

/// Shared pub-sub hub for live `ITAP`/`ITOK` activation tap frames.
///
/// When `subscribers == 0`, [`Self::is_active`] executes a single relaxed atomic load and
/// triggers zero extra synchronization, D2H readbacks, or heap allocations.
pub(crate) struct TapHub {
    subscribers: AtomicUsize,
    tx: broadcast::Sender<Arc<Vec<u8>>>,
    seq: AtomicU32,
    started: Instant,
    toggle_mu: Arc<tokio::sync::Mutex<()>>,
    enabled_on_gpu: AtomicBool,
}

impl TapHub {
    pub(crate) fn new() -> Arc<Self> {
        let (tx, _) = broadcast::channel(TAP_BROADCAST_CAPACITY);
        Arc::new(Self {
            subscribers: AtomicUsize::new(0),
            tx,
            seq: AtomicU32::new(0),
            started: Instant::now(),
            toggle_mu: Arc::new(tokio::sync::Mutex::new(())),
            enabled_on_gpu: AtomicBool::new(false),
        })
    }

    #[inline]
    pub(crate) fn is_active(&self) -> bool {
        self.subscribers.load(Ordering::Relaxed) > 0
    }

    pub(crate) fn subscriber_count(&self) -> usize {
        self.subscribers.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub(crate) fn enabled_on_gpu(&self) -> bool {
        self.enabled_on_gpu.load(Ordering::Acquire)
    }

    pub(crate) fn timestamp_us(&self) -> u64 {
        self.started.elapsed().as_micros().min(u64::MAX as u128) as u64
    }

    /// Subscribe to the live framed `ITAP`/`ITOK` stream, enabling `obs_tap_enable = [1]` on
    /// `0 -> 1`. Dropping the returned [`TapSubscription`] automatically disables GPU taps on
    /// `1 -> 0`.
    ///
    /// Runs toggle acquisition, GPU upload, and `TapSubscription` construction inside an
    /// uncancellable task so dropping the caller's future mid-await immediately drops the
    /// constructed subscription and rolls `obs_tap_enable` back to `[0]`.
    pub(crate) async fn subscribe(
        self: &Arc<Self>,
        runtime: Arc<ModelRuntime>,
    ) -> Result<TapSubscription> {
        let hub = Arc::clone(self);
        let (tx, rx_oneshot) = tokio::sync::oneshot::channel();
        tokio::spawn(async move {
            let res = async {
                let _guard = hub.toggle_mu.lock().await;
                let rx = hub.tx.subscribe();
                if !hub.enabled_on_gpu.load(Ordering::Acquire) {
                    let rt = Arc::clone(&runtime);
                    tokio::task::spawn_blocking(move || rt.set_tap_enable(true))
                        .await
                        .map_err(|e| Error::from(format!("tap enable task failed: {e}")))??;
                    hub.enabled_on_gpu.store(true, Ordering::Release);
                }
                hub.subscribers.fetch_add(1, Ordering::AcqRel);
                Ok::<TapSubscription, Error>(TapSubscription {
                    hub: Arc::clone(&hub),
                    runtime,
                    rx,
                })
            }
            .await;
            let _ = tx.send(res);
        });
        rx_oneshot
            .await
            .map_err(|_| Error::from("tap subscribe task terminated unexpectedly"))?
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_tap_bf16(
        &self,
        phase: TapPhase,
        num_taps: u16,
        hidden_dim: u16,
        token_id: i32,
        pos: i32,
        spec_accepted: u16,
        spec_width: u16,
        reserved: u32,
        bf16_payload: &[u8],
    ) {
        if !self.is_active() {
            return;
        }
        let seq = self.seq.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
        let header = TapHeaderV1 {
            phase,
            num_taps,
            hidden_dim,
            seq,
            token_id,
            pos,
            spec_accepted,
            spec_width,
            reserved,
            timestamp_us: self.timestamp_us(),
        };
        let _ = self.tx.send(encode_framed_tap_bf16(&header, bf16_payload));
    }

    pub(crate) fn emit_idle(&self, pos: i32) {
        if !self.is_active() {
            return;
        }
        let seq = self.seq.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
        let header = TapHeaderV1 {
            phase: TapPhase::Idle,
            num_taps: 0,
            hidden_dim: 0,
            seq,
            token_id: -1,
            pos,
            spec_accepted: 0,
            spec_width: 0,
            reserved: 0,
            timestamp_us: self.timestamp_us(),
        };
        let _ = self.tx.send(encode_framed_tap_bf16(&header, &[]));
    }

    pub(crate) fn emit_tokens(&self, phase: TapPhase, pos: i32, token_ids: &[i32]) {
        if !self.is_active() || token_ids.is_empty() {
            return;
        }
        for (chunk_idx, chunk) in token_ids.chunks(MAX_ITOK_TOKENS_PER_PACKET).enumerate() {
            let chunk_pos = match phase {
                TapPhase::Prefill => {
                    pos.saturating_add((chunk_idx * MAX_ITOK_TOKENS_PER_PACKET) as i32)
                }
                _ => pos,
            };
            let header = TapTokenHeaderV1 {
                phase,
                num_tokens: chunk.len() as u16,
                pos: chunk_pos,
                timestamp_us: self.timestamp_us(),
            };
            let _ = self.tx.send(encode_framed_tap_tokens(&header, chunk));
        }
    }
}

/// RAII live-tap subscription that decrements subscriber refcount and turns off
/// `obs_tap_enable` on GPU when the final subscriber disconnects.
pub(crate) struct TapSubscription {
    hub: Arc<TapHub>,
    runtime: Arc<ModelRuntime>,
    rx: broadcast::Receiver<Arc<Vec<u8>>>,
}

impl TapSubscription {
    pub(crate) async fn recv(&mut self) -> std::result::Result<Arc<Vec<u8>>, broadcast::error::RecvError> {
        self.rx.recv().await
    }
}

impl Drop for TapSubscription {
    fn drop(&mut self) {
        let prev = self.hub.subscribers.fetch_sub(1, Ordering::AcqRel);
        if prev != 1 {
            return;
        }
        let hub = Arc::clone(&self.hub);
        let runtime = Arc::clone(&self.runtime);
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn(async move {
                let _guard = hub.toggle_mu.lock().await;
                if hub.subscribers.load(Ordering::Acquire) == 0
                    && hub.enabled_on_gpu.load(Ordering::Acquire)
                {
                    let rt = Arc::clone(&runtime);
                    if let Ok(Ok(())) =
                        tokio::task::spawn_blocking(move || rt.set_tap_enable(false)).await
                    {
                        hub.enabled_on_gpu.store(false, Ordering::Release);
                    }
                }
            });
        } else if hub.subscribers.load(Ordering::Acquire) == 0
            && hub.enabled_on_gpu.load(Ordering::Acquire)
            && runtime.set_tap_enable(false).is_ok()
        {
            hub.enabled_on_gpu.store(false, Ordering::Release);
        }
    }
}

// ---------------------------------------------------------------------------
// ObservatoryState & RAII Cleanup Guards
// ---------------------------------------------------------------------------

pub(crate) struct ObservatoryState {
    geometry: ObservatoryGeometry,
    tap_hub: Arc<TapHub>,
    /// Serializes exclusive `ScoredPrefill` probe operations (`/extract`, `/patched_forward`,
    /// `/patchscope`, `/branch_steer`, and projection-fallback `/decisions`).
    probe_mu: Arc<tokio::sync::Mutex<()>>,
    salt_counter: AtomicU64,
}

impl ObservatoryState {
    pub(crate) fn new(geometry: ObservatoryGeometry, tap_hub: Arc<TapHub>) -> Arc<Self> {
        Arc::new(Self {
            geometry,
            tap_hub,
            probe_mu: Arc::new(tokio::sync::Mutex::new(())),
            salt_counter: AtomicU64::new(1),
        })
    }

    #[cfg(test)]
    pub(crate) fn empty() -> Arc<Self> {
        Self::new(ObservatoryGeometry::default(), TapHub::new())
    }

    pub(crate) fn geometry(&self) -> &ObservatoryGeometry {
        &self.geometry
    }

    pub(crate) fn tap_hub(&self) -> &Arc<TapHub> {
        &self.tap_hub
    }

    fn next_ephemeral_salt(&self, run_id: u64, tag: &str) -> String {
        let seq = self.salt_counter.fetch_add(1, Ordering::Relaxed);
        format!("flare-obs-{tag}-{run_id:016x}-{seq}")
    }
}

/// RAII cleanup guard that unconditionally clears `obs_probe_enable = [0]`,
/// `obs_patch_enable = [0]`, and `obs_patch_meta = [0; 5]` (when armed) and/or disarms
/// exclusive dynamic steering (restoring base `obs_steer_*` buffers) on drop or explicit reset.
struct ProbeResetGuard {
    runtime: Arc<ModelRuntime>,
    reset_probe: bool,
    reset_patch: bool,
    probe_armed: bool,
    restore_steering: Option<Vec<Vec<OwnedUpload>>>,
    probe_lock: Option<tokio::sync::OwnedMutexGuard<()>>,
    steer_lock: Option<tokio::sync::OwnedMutexGuard<()>>,
}

impl ProbeResetGuard {
    fn new(
        runtime: Arc<ModelRuntime>,
        reset_probe: bool,
        reset_patch: bool,
        probe_lock: tokio::sync::OwnedMutexGuard<()>,
    ) -> Self {
        Self {
            runtime,
            reset_probe,
            reset_patch,
            probe_armed: reset_probe || reset_patch,
            restore_steering: None,
            probe_lock: Some(probe_lock),
            steer_lock: None,
        }
    }

    fn with_exclusive_steering(
        runtime: Arc<ModelRuntime>,
        reset_probe: bool,
        reset_patch: bool,
        restore_steering: Option<Vec<Vec<OwnedUpload>>>,
        probe_lock: tokio::sync::OwnedMutexGuard<()>,
        steer_lock: tokio::sync::OwnedMutexGuard<()>,
    ) -> Self {
        Self {
            runtime,
            reset_probe,
            reset_patch,
            probe_armed: reset_probe || reset_patch,
            restore_steering,
            probe_lock: Some(probe_lock),
            steer_lock: Some(steer_lock),
        }
    }

    fn arm_exclusive_steering_restore(&mut self, base_uploads: Vec<Vec<OwnedUpload>>) {
        self.restore_steering = Some(base_uploads);
    }

    fn build_reset_uploads(&self) -> Vec<Vec<OwnedUpload>> {
        let mut uploads = Vec::new();
        if self.reset_probe {
            uploads.push(OwnedUpload {
                buffer: "obs_probe_enable".to_owned(),
                offset: 0,
                bytes: 0i32.to_le_bytes().to_vec(),
            });
        }
        if self.reset_patch {
            uploads.push(OwnedUpload {
                buffer: "obs_patch_enable".to_owned(),
                offset: 0,
                bytes: 0i32.to_le_bytes().to_vec(),
            });
            uploads.push(OwnedUpload {
                buffer: "obs_patch_meta".to_owned(),
                offset: 0,
                bytes: [0i32; 5]
                    .into_iter()
                    .flat_map(i32::to_le_bytes)
                    .collect(),
            });
        }
        replicated_uploads(self.runtime.world_size(), uploads)
    }

    async fn reset_now(mut self) -> Result<()> {
        let disarm_probe = self.probe_armed;
        self.probe_armed = false;
        let restore_steering = self.restore_steering.take();
        let probe_res = if disarm_probe {
            let per_rank = self.build_reset_uploads();
            let rt = Arc::clone(&self.runtime);
            tokio::task::spawn_blocking(move || rt.disarm_observatory_probe(per_rank))
                .await
                .map_err(|e| Error::from(format!("observatory probe reset task failed: {e}")))?
        } else {
            Ok(())
        };
        let steer_res = if let Some(base_uploads) = restore_steering {
            let rt = Arc::clone(&self.runtime);
            tokio::task::spawn_blocking(move || rt.disarm_exclusive_steering(base_uploads))
                .await
                .map_err(|e| Error::from(format!("exclusive steering restore task failed: {e}")))?
        } else {
            Ok(())
        };
        drop(self.steer_lock.take());
        drop(self.probe_lock.take());
        probe_res?;
        steer_res
    }
}

impl Drop for ProbeResetGuard {
    fn drop(&mut self) {
        let disarm_probe = self.probe_armed;
        self.probe_armed = false;
        let restore_steering = self.restore_steering.take();
        if !disarm_probe && restore_steering.is_none() {
            return;
        }
        let probe_uploads = disarm_probe.then(|| self.build_reset_uploads());
        let rt = Arc::clone(&self.runtime);
        let probe_lock = self.probe_lock.take();
        let steer_lock = self.steer_lock.take();
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn(async move {
                let _probe = probe_lock;
                let _steer = steer_lock;
                let _ = tokio::task::spawn_blocking(move || {
                    if let Some(uploads) = probe_uploads {
                        let _ = rt.disarm_observatory_probe(uploads);
                    }
                    if let Some(base_uploads) = restore_steering {
                        let _ = rt.disarm_exclusive_steering(base_uploads);
                    }
                })
                .await;
            });
        } else {
            let _probe = probe_lock;
            let _steer = steer_lock;
            if let Some(uploads) = probe_uploads {
                let _ = rt.disarm_observatory_probe(uploads);
            }
            if let Some(base_uploads) = restore_steering {
                let _ = rt.disarm_exclusive_steering(base_uploads);
            }
        }
    }
}

fn normalize_unit_rms(vec: &[f32]) -> Vec<f32> {
    let mean_sq: f64 = vec
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        / (vec.len().max(1) as f64);
    let rms = (mean_sq + 1e-8_f64).sqrt();
    vec.iter().map(|&v| (f64::from(v) / rms) as f32).collect()
}

fn replicated_uploads(world_size: usize, uploads: Vec<OwnedUpload>) -> Vec<Vec<OwnedUpload>> {
    (0..world_size.max(1)).map(|_| uploads.clone()).collect()
}

// ---------------------------------------------------------------------------
// Shared Math, Prompt, and Framing Helpers
// ---------------------------------------------------------------------------

#[inline]
fn bf16_le_to_f32(lo: u8, hi: u8) -> f32 {
    let bits = u16::from_le_bytes([lo, hi]);
    f32::from_bits(u32::from(bits) << 16)
}

fn decode_bf16_le_to_f32(raw: &[u8]) -> Vec<f32> {
    raw.chunks_exact(2)
        .map(|c| bf16_le_to_f32(c[0], c[1]))
        .collect()
}

fn encode_f32_le(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn build_framed_binary(header_json: &Value, payload_slices: &[&[u8]]) -> Result<Response> {
    let header_bytes = serde_json::to_vec(header_json)
        .map_err(|e| Error::from(format!("failed to serialize observatory header: {e}")))?;
    let header_len = u32::try_from(header_bytes.len())
        .map_err(|_| Error::from("observatory binary header length overflow"))?;
    let payload_total: usize = payload_slices.iter().map(|s| s.len()).sum();
    let mut out = Vec::with_capacity(4 + header_bytes.len() + payload_total);
    out.extend_from_slice(&header_len.to_le_bytes());
    out.extend_from_slice(&header_bytes);
    for slice in payload_slices {
        out.extend_from_slice(slice);
    }
    let mut resp = (StatusCode::OK, Bytes::from(out)).into_response();
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/octet-stream"),
    );
    Ok(resp)
}

fn logsumexp_f64(values: &[f64]) -> f64 {
    if values.is_empty() {
        return f64::NEG_INFINITY;
    }
    let max_v = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !max_v.is_finite() {
        return max_v;
    }
    let sum: f64 = values.iter().map(|&v| (v - max_v).exp()).sum();
    max_v + sum.ln()
}

pub(crate) fn resolve_think_token_ids(
    frontend: &crate::frontend::Frontend,
    config: &ModelConfig,
) -> (Option<u32>, Option<u32>) {
    if let Some(reasoning) = config.contract.frontend.reasoning.as_ref() {
        let open = frontend
            .encode(&reasoning.open, false)
            .ok()
            .and_then(|ids| if ids.len() == 1 { Some(ids[0]) } else { None });
        let close = frontend
            .encode(&reasoning.close, false)
            .ok()
            .and_then(|ids| if ids.len() == 1 { Some(ids[0]) } else { None });
        if open.is_some() || close.is_some() {
            return (open, close);
        }
    }
    let tok = frontend.tokenizer();
    let open = tok
        .token_to_id("<think>")
        .or_else(|| tok.token_to_id("<｜think｜>"));
    let close = tok
        .token_to_id("</think>")
        .or_else(|| tok.token_to_id("<｜/think｜>"));
    (open, close)
}

fn resolve_bos_token_id(frontend: &crate::frontend::Frontend) -> Option<u32> {
    let tok = frontend.tokenizer();
    for candidate in [
        "<｜begin▁of▁sentence｜>",
        "<|begin_of_text|>",
        "<s>",
        "<bos>",
        "<|bos|>",
    ] {
        if let Some(id) = tok.token_to_id(candidate) {
            return Some(id);
        }
    }
    None
}

pub(crate) fn compute_in_thinking(
    token_ids: &[u32],
    think_start_id: Option<u32>,
    think_end_id: Option<u32>,
) -> bool {
    let mut in_think = false;
    for &id in token_ids {
        if think_start_id == Some(id) {
            in_think = true;
        } else if think_end_id == Some(id) {
            in_think = false;
        }
    }
    in_think
}

struct ObsOverlayOverrides<'a> {
    model: Option<&'a str>,
    steering_scale: Option<f32>,
    core_parameters: Option<&'a std::collections::BTreeMap<String, f32>>,
    lora_slot: Option<i32>,
    lora_scale: Option<f32>,
    span_lora_slot: Option<i32>,
    span_lora_scale: Option<f32>,
    steer_profile: Option<i32>,
    router_profile: Option<i32>,
    untrusted_spans: &'a [[u32; 2]],
    untrusted_image_indices: &'a [usize],
}

fn resolve_obs_core_parameters(
    state: &HttpState,
    model: &ModelConfig,
    overrides: ObsOverlayOverrides<'_>,
) -> Result<(
    CoreParameters,
    OverlayDigest,
    Option<Arc<OverlaySlotLease>>,
    Vec<[u32; 2]>,
)> {
    if !overrides.untrusted_image_indices.is_empty() {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "untrusted_image_indices requires raw multimodal messages; expand image token spans via POST /admin/observatory/render_chat and pass untrusted_spans",
        ));
    }
    let canonical_spans = super::overlays::canonicalize_untrusted_spans(overrides.untrusted_spans)?;
    let mut raw = CoreParameters::new();
    if let Some(alias_name) = overrides.model.filter(|m| !m.is_empty()) {
        let alias_params = state
            .aliases
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .lookup_alias_core_parameters(alias_name)
            .map_err(|rejection| {
                let (_, body) = rejection.into_http_parts(super::protocol::Protocol::Chat);
                let msg = body["error"]["message"]
                    .as_str()
                    .unwrap_or("invalid model alias")
                    .to_owned();
                Error::admission(AdmissionError::Invalid, msg)
            })?;
        if let Some(params) = alias_params {
            raw.extend(params);
        }
    }
    if let Some(extra) = overrides.core_parameters {
        for (key, &value) in extra {
            if !value.is_finite() {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    format!("core_parameters.{key} must be finite"),
                ));
            }
            raw.insert(
                key.clone(),
                crate::model::contract::canonical_core_parameter(value),
            );
        }
    }
    if let Some(scale) = overrides.steering_scale {
        if !scale.is_finite() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "steering_scale must be finite",
            ));
        }
        if model.contract.core_parameter("steering_scale").is_none() {
            if scale != 0.0 {
                return Err(Error::admission(
                    AdmissionError::Feature,
                    "steering_scale core parameter is not declared in this model core",
                ));
            }
        } else {
            raw.insert(
                "steering_scale".to_owned(),
                crate::model::contract::canonical_core_parameter(scale),
            );
        }
    }
    if let Some(slot) = overrides.lora_slot {
        if model.contract.core_parameter("lora_slot").is_none() {
            if slot >= 0 {
                return Err(Error::admission(
                    AdmissionError::Feature,
                    "lora_slot core parameter is not declared in this model core",
                ));
            }
        } else {
            raw.insert("lora_slot".to_owned(), slot as f32);
        }
    }
    if let Some(scale) = overrides.lora_scale {
        if !scale.is_finite() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "lora_scale must be finite",
            ));
        }
        if model.contract.core_parameter("lora_scale").is_none() {
            if scale != 0.0 {
                return Err(Error::admission(
                    AdmissionError::Feature,
                    "lora_scale core parameter is not declared in this model core",
                ));
            }
        } else {
            raw.insert("lora_scale".to_owned(), scale);
        }
    } else if overrides.lora_slot.is_some_and(|s| s >= 0)
        && !raw.contains_key("lora_scale")
        && model.contract.core_parameter("lora_scale").is_some()
    {
        raw.insert("lora_scale".to_owned(), 1.0);
    }
    if let Some(slot) = overrides.span_lora_slot {
        if model.contract.core_parameter("span_lora_slot").is_none() {
            if slot >= 0 {
                return Err(Error::admission(
                    AdmissionError::Feature,
                    "span_lora_slot core parameter is not declared in this model core",
                ));
            }
        } else {
            raw.insert("span_lora_slot".to_owned(), slot as f32);
        }
    }
    if let Some(scale) = overrides.span_lora_scale {
        if !scale.is_finite() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "span_lora_scale must be finite",
            ));
        }
        if model.contract.core_parameter("span_lora_scale").is_none() {
            if scale != 0.0 {
                return Err(Error::admission(
                    AdmissionError::Feature,
                    "span_lora_scale core parameter is not declared in this model core",
                ));
            }
        } else {
            raw.insert("span_lora_scale".to_owned(), scale);
        }
    } else if overrides.span_lora_slot.is_some_and(|s| s >= 0)
        && !raw.contains_key("span_lora_scale")
        && model.contract.core_parameter("span_lora_scale").is_some()
    {
        raw.insert("span_lora_scale".to_owned(), 1.0);
    }
    if let Some(profile) = overrides.steer_profile {
        if model.contract.core_parameter("steer_profile").is_none() {
            if profile != 0 {
                return Err(Error::admission(
                    AdmissionError::Feature,
                    "steer_profile core parameter is not declared in this model core",
                ));
            }
        } else {
            raw.insert("steer_profile".to_owned(), profile as f32);
        }
    }
    if let Some(profile) = overrides.router_profile {
        if model.contract.core_parameter("router_profile").is_none() {
            if profile >= 0 {
                return Err(Error::admission(
                    AdmissionError::Feature,
                    "router_profile core parameter is not declared in this model core",
                ));
            }
        } else {
            raw.insert("router_profile".to_owned(), profile as f32);
        }
    }
    for (name, &value) in &raw {
        let Some(param) = model.contract.core_parameter(name) else {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!("core_parameters.{name} is not declared in this model core"),
            ));
        };
        let canonical = crate::model::contract::canonical_core_parameter(value);
        if !param.validate_value(canonical) {
            let bounds = param
                .range
                .map(|r| format!(" (allowed range [{}..={}])", r.min, r.max))
                .unwrap_or_default();
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!("core_parameters.{name}={value} is out of range{bounds}"),
            ));
        }
    }
    let resolved = model.contract.resolve_core_parameters(&raw)?;
    let (digest, lease) =
        state
            .overlays
            .acquire_request_binding(model, &resolved, &canonical_spans)?;
    Ok((resolved, digest, lease, canonical_spans))
}

fn validate_token_ids(tokens: &[u32], vocab_size: usize, max_seq: usize) -> Result<()> {
    if tokens.is_empty() {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "token_ids must be non-empty",
        ));
    }
    if tokens.len() > max_seq {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!(
                "token_ids length {} exceeds max_sequence_tokens {max_seq}",
                tokens.len()
            ),
        ));
    }
    if let Some(&bad) = tokens.iter().find(|&&id| (id as usize) >= vocab_size) {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!("token id {bad} exceeds vocabulary size {vocab_size}"),
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn build_observatory_prompt(
    model: &ModelConfig,
    tokens: Vec<u32>,
    core_parameters: CoreParameters,
    overlay_digest: OverlayDigest,
    overlay_lease: Option<Arc<OverlaySlotLease>>,
    sampling: SamplingParameters,
    max_new_tokens: u32,
    prompt_logprobs: bool,
    observatory_probe: bool,
    cache_write_policy: PrefixCacheWritePolicy,
    cache_salt: Option<String>,
    ignore_eos: bool,
    stop_sequences: Vec<Vec<u32>>,
    logprobs: bool,
    logprob_token_ids: Vec<u32>,
    message_boundaries: Vec<usize>,
    tap_recorder: Option<Arc<Mutex<Vec<u8>>>>,
) -> Prompt {
    let n = tokens.len();
    let positions = if model.contract.frontend.position_dimensions == 3 {
        (0..n).map(|i| [i as i64; 3]).collect()
    } else {
        Vec::new()
    };
    Prompt {
        tokens,
        prediction_tokens: Vec::new(),
        message_boundaries,
        data: PromptData {
            positions,
            vision_token_indices: vec![-1; n],
            ..PromptData::default()
        },
        conditioned_inputs: Vec::new(),
        conditioning: Vec::new(),
        sampling,
        core_parameters,
        max_new_tokens,
        reasoning_cut: None,
        thinking_loop_guard: crate::server::ThinkingLoopGuardMode::Off,
        thinking_loop_close: Vec::new(),
        thinking_loop_output: None,
        stop_sequences,
        stop_strings: Vec::new(),
        grammar: None,
        reasoning_start: None,
        reasoning_end_markers: Vec::new(),
        reasoning_close_spelling: false,
        tml_guard: None,
        ignore_eos,
        cache_salt,
        cache_write_policy,
        logprobs,
        logprob_token_ids,
        prompt_logprobs,
        prefill_only: false,
        preserve_message_anchor: false,
        defer_uneconomical_anchor: false,
        overlay_digest,
        overlay_lease,
        untrusted_spans: Vec::new(),
        observatory_probe,
        observatory_flags: ObservatoryPromptFlags::default(),
        tap_recorder,
    }
}

fn greedy_sampling(model: &ModelConfig) -> SamplingParameters {
    SamplingParameters {
        temperature: 0.0,
        top_p: 1.0,
        top_k: 1,
        ..model.sampling_defaults
    }
}

/// Run a `ScoredPrefill` probe to completion (ignoring generated tokens if `max_new_tokens == 0`,
/// or collecting generated tokens + optional `PromptLogprobs` values).
async fn run_prompt_to_completion(
    runtime: &ModelRuntime,
    prompt: Prompt,
) -> Result<(
    Vec<u32>,
    Vec<(usize, Vec<Option<crate::execution::PromptLogprobs>>)>,
    Option<crate::execution::TokenLogprobs>,
    u64,
)> {
    let mut generation = runtime.generate(prompt)?;
    let mut generated_tokens = Vec::new();
    let mut prompt_lp_chunks = Vec::new();
    let mut first_logprob = None;
    let mut reused_tokens = 0u64;
    while let Some(ev) = generation.events.recv().await {
        match ev {
            GenerationEvent::Token(id) => generated_tokens.push(id),
            GenerationEvent::LogprobToken(lp) => {
                generated_tokens.push(lp.token);
                if first_logprob.is_none() {
                    first_logprob = Some(lp);
                }
            }
            GenerationEvent::PromptLogprobs { start, values, .. } => {
                prompt_lp_chunks.push((start, values));
            }
            GenerationEvent::Finished {
                reused_prompt_tokens,
                ..
            } => {
                reused_tokens = reused_prompt_tokens;
                break;
            }
            GenerationEvent::AdmissionRejected(err) | GenerationEvent::Error(err) => {
                return Err(err);
            }
            _ => {}
        }
    }
    Ok((generated_tokens, prompt_lp_chunks, first_logprob, reused_tokens))
}

fn feature_unavailable(message: &str) -> Response {
    admin_error(StatusCode::SERVICE_UNAVAILABLE, message)
}

// ---------------------------------------------------------------------------
// Admin HTTP Router (`/admin/observatory/*`)
// ---------------------------------------------------------------------------

pub(super) fn admin_router(state: Arc<HttpState>) -> Router {
    Router::new()
        .route("/admin/observatory/info", get(get_info))
        .route(
            "/admin/observatory/tokenize",
            post(post_tokenize.layer(DefaultBodyLimit::max(MAX_OBSERVATORY_BODY_BYTES))),
        )
        .route(
            "/admin/observatory/detokenize",
            post(post_detokenize.layer(DefaultBodyLimit::max(MAX_OBSERVATORY_BODY_BYTES))),
        )
        .route(
            "/admin/observatory/render_chat",
            post(post_render_chat.layer(DefaultBodyLimit::max(MAX_OBSERVATORY_BODY_BYTES))),
        )
        .route(
            "/admin/observatory/project_logits",
            post(
                post_project_logits
                    .layer(DefaultBodyLimit::max(MAX_OBSERVATORY_BODY_BYTES)),
            ),
        )
        .route(
            "/admin/observatory/extract",
            post(post_extract.layer(DefaultBodyLimit::max(MAX_OBSERVATORY_BODY_BYTES))),
        )
        .route(
            "/admin/observatory/patched_forward",
            post(
                post_patched_forward
                    .layer(DefaultBodyLimit::max(MAX_OBSERVATORY_BODY_BYTES)),
            ),
        )
        .route(
            "/admin/observatory/patchscope",
            post(post_patchscope.layer(DefaultBodyLimit::max(MAX_OBSERVATORY_BODY_BYTES))),
        )
        .route(
            "/admin/observatory/decisions",
            post(post_decisions.layer(DefaultBodyLimit::max(MAX_OBSERVATORY_BODY_BYTES))),
        )
        .route(
            "/admin/observatory/nll",
            post(post_nll.layer(DefaultBodyLimit::max(MAX_OBSERVATORY_BODY_BYTES))),
        )
        .route(
            "/admin/observatory/branch_steer",
            post(
                post_branch_steer.layer(DefaultBodyLimit::max(MAX_OBSERVATORY_BODY_BYTES)),
            ),
        )
        .route(
            "/admin/observatory/teacher_forced_eval",
            post(
                post_teacher_forced_eval
                    .layer(DefaultBodyLimit::max(MAX_OBSERVATORY_BODY_BYTES)),
            ),
        )
        .route(
            "/admin/observatory/layer_stats",
            post(post_layer_stats.layer(DefaultBodyLimit::max(MAX_OBSERVATORY_BODY_BYTES))),
        )
        .route(
            "/admin/observatory/knockout_eval",
            post(
                post_knockout_eval.layer(DefaultBodyLimit::max(MAX_OBSERVATORY_BODY_BYTES)),
            ),
        )
        .route("/admin/observatory/taps/stream", get(get_taps_stream))
        .with_state(state.clone())
        .route_layer(middleware::from_fn_with_state(state.clone(), super::admit_control))
        .route_layer(middleware::from_fn_with_state(state, super::admin_authorize))
        .route_layer(middleware::from_fn(require_loopback_peer))
}

// ---------------------------------------------------------------------------
// 1. GET /admin/observatory/info
// ---------------------------------------------------------------------------

async fn get_info(State(state): State<Arc<HttpState>>) -> Response {
    let model_cfg = state.runtime.config();
    let geom = state.observatory.geometry();
    let (think_start_id, think_end_id) = resolve_think_token_ids(&state.frontend, model_cfg);
    let bos_id = resolve_bos_token_id(&state.frontend);
    let world_size = state
        .overlay_runtime()
        .map(|rt| rt.world_size())
        .unwrap_or(1);

    let snap = state.runtime.metrics().snapshot(model_cfg.has_learned_drafts());
    let page_tokens = model_cfg.contract.cache.page_tokens as u64;
    let kv_max_tokens = (model_cfg.limits.pages as u64).saturating_mul(page_tokens);
    let kv_used_tokens = snap
        .request_kv_pages
        .saturating_add(snap.cached_pages)
        .saturating_mul(page_tokens)
        .min(kv_max_tokens);

    let num_layers = geom.num_layers().unwrap_or(0);
    let num_live_taps = geom.tap.as_ref().map_or(0, |t| t.num_taps);
    let tap_layers: Vec<usize> = if geom.tap.is_some() {
        OBS_LIVE_TAP_LAYERS
            .iter()
            .copied()
            .filter(|&l| num_layers == 0 || l < num_layers)
            .take(num_live_taps.saturating_sub(1))
            .collect()
    } else {
        Vec::new()
    };
    let tap_labels: Vec<String> = if geom.tap.is_some() {
        if num_live_taps == OBS_LIVE_TAP_LABELS.len() && tap_layers.len() == OBS_LIVE_TAP_LAYERS.len() {
            OBS_LIVE_TAP_LABELS.iter().map(|s| (*s).to_owned()).collect()
        } else {
            let mut labels: Vec<String> = tap_layers.iter().map(|l| format!("L{l}")).collect();
            if num_live_taps > labels.len() {
                labels.push("Final".to_owned());
            }
            labels
        }
    } else {
        Vec::new()
    };

    let mut info = json!({
        "model_id": model_cfg.model_id,
        "hidden_dim": geom.hidden_dim(),
        "num_layers": geom.num_layers(),
        "vocab_size": model_cfg.contract.vocabulary,
        "world_size": world_size,
        "tap_layers": tap_layers,
        "tap_labels": tap_labels,
        "num_live_taps": num_live_taps,
        "bos_id": bos_id,
        "eos_ids": model_cfg.eos_token_ids,
        "think_start_id": think_start_id,
        "think_end_id": think_end_id,
        "observatory_enabled": geom.is_enabled(),
        "tap_enabled": geom.tap.is_some(),
        "probe_enabled": geom.probe.is_some(),
        "patch_enabled": geom.patch.is_some(),
        "projection_enabled": geom.projection.as_ref().is_some_and(|p| p.proj_batch_capacity > 0),
        "proj_batch_capacity": geom.projection.as_ref().map_or(0, |p| p.proj_batch_capacity),
        "probe_max_tokens": geom.probe.as_ref().map_or(0, |p| p.probe_max_tokens),
        "logprob_token_id_capacity": model_cfg.logprob_token_id_capacity,
        "scored_prefill_enabled": geom.scored_prefill_enabled,
        "vision_enabled": state
            .capabilities
            .input_modalities
            .contains(&crate::model::Modality::Image),
        "speculative_enabled": !model_cfg.speculative_widths.is_empty(),
        "max_sequence_tokens": model_cfg.limits.max_sequence_tokens,
        "request_capacity": model_cfg.limits.request_capacity(),
        "tap_subscribers": state.observatory.tap_hub().subscriber_count(),
        "vram_bytes": geom.total_vram_bytes,
        "active_requests": snap.active,
        "kv_used_tokens": kv_used_tokens,
        "kv_max_tokens": kv_max_tokens,
        "telemetry": {
            "active_requests": snap.active,
            "kv_used_tokens": kv_used_tokens,
            "kv_max_tokens": kv_max_tokens,
        },
        "overlays": {
            "loras": state.overlays.status_loras_json(),
            "steering": state.overlays.status_steering_json(),
            "router_bias": state.overlays.status_router_bias_json(),
            "untrusted_spans": state.overlays.status_untrusted_spans_json(),
            "engram_overlay": state.overlays.status_engram_overlay_json(),
            "lexotomy": state.overlays.status_lexotomy_json(),
        }
    });
    if let Some(obj) = info.as_object_mut() {
        obj.insert(
            "teacher_forced_eval".to_owned(),
            json!(geom.scored_prefill_enabled),
        );
        obj.insert(
            "layer_stats".to_owned(),
            json!(geom.scored_prefill_enabled && geom.probe.is_some()),
        );
        obj.insert("traces".to_owned(), json!(true));
        obj.insert(
            "knockout_eval".to_owned(),
            json!(
                geom.scored_prefill_enabled
                    && (state.overlays.steering_geometry().is_some() || geom.patch.is_some())
            ),
        );
    }
    Json(info).into_response()
}

// ---------------------------------------------------------------------------
// 2. POST /admin/observatory/tokenize
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TokenizeRequest {
    text: String,
    #[serde(default)]
    add_bos: bool,
    #[serde(default = "default_true")]
    parse_special: bool,
}

fn default_true() -> bool {
    true
}

async fn post_tokenize(State(state): State<Arc<HttpState>>, body: Bytes) -> Response {
    let req: TokenizeRequest = match parse_admin_json(&body, "tokenize payload") {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    let frontend = Arc::clone(&state.frontend);
    let result = tokio::task::spawn_blocking(move || {
        let mut ids = if req.parse_special {
            frontend.encode(&req.text, req.add_bos)?
        } else {
            let mut ids = frontend.encode_ordinary(&req.text)?;
            if req.add_bos
                && let Some(bos) = resolve_bos_token_id(&frontend)
                && ids.first().copied() != Some(bos)
            {
                ids.insert(0, bos);
            }
            ids
        };
        if req.parse_special
            && req.add_bos
            && let Some(bos) = resolve_bos_token_id(&frontend)
            && ids.first().copied() != Some(bos)
        {
            ids.insert(0, bos);
        }
        Ok::<_, Error>(ids)
    })
    .await;
    match result {
        Ok(Ok(token_ids)) => Json(json!({ "token_ids": token_ids })).into_response(),
        Ok(Err(err)) => map_overlay_error(err),
        Err(err) => admin_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("tokenize task failed: {err}"),
        ),
    }
}

// ---------------------------------------------------------------------------
// 3. POST /admin/observatory/detokenize
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DetokenizeRequest {
    token_ids: Vec<u32>,
    #[serde(default)]
    skip_special: bool,
    #[serde(default)]
    per_token: bool,
}

async fn post_detokenize(State(state): State<Arc<HttpState>>, body: Bytes) -> Response {
    let req: DetokenizeRequest = match parse_admin_json(&body, "detokenize payload") {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    let frontend = Arc::clone(&state.frontend);
    let result = tokio::task::spawn_blocking(move || {
        let text = frontend.decode(&req.token_ids, req.skip_special)?;
        let pieces = if req.per_token {
            let mut out = Vec::with_capacity(req.token_ids.len());
            for &id in &req.token_ids {
                out.push(frontend.decode(&[id], req.skip_special)?);
            }
            out
        } else {
            Vec::new()
        };
        Ok::<_, Error>((text, pieces))
    })
    .await;
    match result {
        Ok(Ok((text, pieces))) => Json(json!({ "text": text, "pieces": pieces })).into_response(),
        Ok(Err(err)) => map_overlay_error(err),
        Err(err) => admin_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("detokenize task failed: {err}"),
        ),
    }
}

// ---------------------------------------------------------------------------
// 4. POST /admin/observatory/render_chat
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RenderChatRequest {
    messages: Vec<Value>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    reasoning_effort: Option<Value>,
    #[serde(default = "default_true")]
    add_generation_prompt: bool,
    #[serde(default)]
    untrusted_image_indices: Vec<usize>,
}

async fn post_render_chat(State(state): State<Arc<HttpState>>, body: Bytes) -> Response {
    let req: RenderChatRequest = match parse_admin_json(&body, "render_chat payload") {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    let frontend = Arc::clone(&state.frontend);
    let model_cfg = state.runtime.config().clone();
    let processor = state.images.clone();
    let input_store = state
        .overlay_runtime()
        .ok()
        .and_then(|rt| rt.input_store().cloned());
    let result = tokio::task::spawn_blocking(move || {
        let mut options = Map::new();
        options.insert(
            "add_generation_prompt".to_owned(),
            Value::Bool(req.add_generation_prompt),
        );
        if let Some(tools) = req.tools
            && !tools.is_empty()
        {
            options.insert("tools".to_owned(), Value::Array(tools));
        }
        if let Some(enable_thinking) = req.enable_thinking {
            options.insert(
                "enable_thinking".to_owned(),
                Value::Bool(enable_thinking),
            );
        }
        if let Some(effort) = req.reasoning_effort
            && !effort.is_null()
        {
            options.insert("reasoning_effort".to_owned(), effort);
        }
        let rendered = frontend.render_chat(&req.messages, &options)?;
        let (token_ids, image_token_spans): (Vec<u32>, Vec<[usize; 2]>) =
            if processor.is_some() && !rendered.image_sources.is_empty() {
                let images = super::request::describe_images(
                    &rendered.image_sources,
                    processor.as_deref(),
                    input_store.as_ref(),
                )?;
                let prepared = crate::model::prepare_image_inputs(
                    &model_cfg,
                    &frontend,
                    processor.as_deref(),
                    &rendered,
                    images,
                )?;
                let spans = prepared
                    .conditioned_inputs
                    .iter()
                    .map(|img| [img.token_span.start, img.token_span.end])
                    .collect();
                (prepared.tokens, spans)
            } else {
                (rendered.token_ids, Vec::new())
            };
        let untrusted_image_spans: Vec<[u32; 2]> = if req.untrusted_image_indices.is_empty() {
            Vec::new()
        } else {
            let mut raw = Vec::with_capacity(req.untrusted_image_indices.len());
            for &img_idx in &req.untrusted_image_indices {
                let &[start, end] = image_token_spans.get(img_idx).ok_or_else(|| {
                    Error::admission(
                        AdmissionError::Invalid,
                        format!(
                            "untrusted_image_indices entry {img_idx} exceeds prepared image count {}",
                            image_token_spans.len()
                        ),
                    )
                })?;
                let s = u32::try_from(start).map_err(|_| {
                    Error::admission(AdmissionError::Invalid, "image token span start exceeds u32")
                })?;
                let e = u32::try_from(end).map_err(|_| {
                    Error::admission(AdmissionError::Invalid, "image token span end exceeds u32")
                })?;
                if e > s {
                    raw.push([s, e]);
                }
            }
            super::overlays::canonicalize_untrusted_spans(&raw)?
        };
        let (think_start, think_end) = resolve_think_token_ids(&frontend, &model_cfg);
        let in_thinking = compute_in_thinking(&token_ids, think_start, think_end);
        Ok::<_, Error>((
            token_ids,
            rendered.text,
            in_thinking,
            image_token_spans,
            untrusted_image_spans,
        ))
    })
    .await;
    match result {
        Ok(Ok((token_ids, text, in_thinking, image_token_spans, untrusted_image_spans))) => {
            let mut body = json!({
                "token_ids": token_ids,
                "text": text,
                "in_thinking": in_thinking,
                "image_token_spans": image_token_spans,
            });
            if !untrusted_image_spans.is_empty() {
                body["untrusted_image_spans"] = json!(untrusted_image_spans);
            }
            Json(body).into_response()
        }
        Ok(Err(err)) => map_overlay_error(err),
        Err(err) => admin_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("render_chat task failed: {err}"),
        ),
    }
}

// ---------------------------------------------------------------------------
// 5. POST /admin/observatory/project_logits
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ProjectLogitsJson {
    vectors: Vec<Vec<f32>>,
}

async fn post_project_logits(State(state): State<Arc<HttpState>>, request: Request) -> Response {
    state.touch_activity();
    let _activity_guard = super::ActivityTouchGuard(Arc::clone(&state));
    let runtime = match state.overlay_runtime() {
        Ok(rt) => Arc::clone(rt),
        Err(err) => return map_overlay_error(err),
    };
    let Some(proj_geom) = state.observatory.geometry().projection.clone() else {
        return feature_unavailable(
            "observatory projection buffers (obs_proj_*) are not exported in this model core",
        );
    };
    if proj_geom.proj_batch_capacity == 0 {
        return feature_unavailable(
            "observatory projection requires an exported Resume graph in this model core",
        );
    }

    let is_binary = request
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| {
            ct.split(';')
                .next()
                .unwrap_or("")
                .trim()
                .eq_ignore_ascii_case("application/octet-stream")
        });

    let raw = match axum::body::to_bytes(request.into_body(), MAX_OBSERVATORY_BODY_BYTES).await {
        Ok(b) => b,
        Err(e) => {
            return admin_error(
                StatusCode::BAD_REQUEST,
                format!("failed to read project_logits body: {e}"),
            );
        }
    };

    let hidden_dim = proj_geom.hidden_dim;
    let vecs_f32: Vec<f32> = if is_binary {
        let row_bytes = hidden_dim * 4;
        if raw.is_empty() || raw.len() % row_bytes != 0 {
            return admin_error(
                StatusCode::BAD_REQUEST,
                format!(
                    "binary project_logits body length {} must be a positive multiple of {row_bytes}",
                    raw.len()
                ),
            );
        }
        let mut out = Vec::with_capacity(raw.len() / 4);
        for chunk in raw.chunks_exact(4) {
            let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if !v.is_finite() {
                return admin_error(
                    StatusCode::BAD_REQUEST,
                    "project_logits input contains non-finite FP32 value",
                );
            }
            out.push(v);
        }
        out
    } else {
        let parsed: ProjectLogitsJson = match parse_admin_json(&raw, "project_logits JSON") {
            Ok(p) => p,
            Err(resp) => return resp,
        };
        if parsed.vectors.is_empty() {
            return admin_error(
                StatusCode::BAD_REQUEST,
                "project_logits vectors must be non-empty",
            );
        }
        let mut out = Vec::with_capacity(parsed.vectors.len() * hidden_dim);
        for (idx, row) in parsed.vectors.iter().enumerate() {
            if row.len() != hidden_dim {
                return admin_error(
                    StatusCode::BAD_REQUEST,
                    format!(
                        "project_logits vectors[{idx}] length {} does not match hidden_dim {hidden_dim}",
                        row.len()
                    ),
                );
            }
            for &v in row {
                if !v.is_finite() {
                    return admin_error(
                        StatusCode::BAD_REQUEST,
                        format!("project_logits vectors[{idx}] contains non-finite value"),
                    );
                }
                out.push(v);
            }
        }
        out
    };
    drop(raw);

    let count = vecs_f32.len() / hidden_dim;
    let logits_res =
        tokio::task::spawn_blocking(move || runtime.observatory_project_logits(&vecs_f32)).await;
    let logits = match logits_res {
        Ok(Ok(l)) => l,
        Ok(Err(err)) => return map_overlay_error(err),
        Err(err) => {
            return admin_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("project_logits task failed: {err}"),
            );
        }
    };

    let bytes = encode_f32_le(&logits);
    let mut resp = (StatusCode::OK, Bytes::from(bytes)).into_response();
    let headers = resp.headers_mut();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/octet-stream"),
    );
    if let Ok(v) = HeaderValue::from_str(&count.to_string()) {
        headers.insert("x-obs-count", v);
    }
    if let Ok(v) = HeaderValue::from_str(&proj_geom.vocab_size.to_string()) {
        headers.insert("x-obs-vocab", v);
    }
    resp
}

// ---------------------------------------------------------------------------
// 6. POST /admin/observatory/extract
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ExtractRequest {
    #[serde(default)]
    prompts: Option<Vec<String>>,
    #[serde(default)]
    token_id_lists: Option<Vec<Vec<u32>>>,
    #[serde(default)]
    layers: Vec<usize>,
    #[serde(default = "default_pool")]
    pool: String,
    #[serde(default = "default_readout")]
    readout: String,
    #[serde(default)]
    pos_start: usize,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    steering_scale: Option<f32>,
    #[serde(default)]
    core_parameters: Option<std::collections::BTreeMap<String, f32>>,
    #[serde(default)]
    lora_slot: Option<i32>,
    #[serde(default)]
    lora_scale: Option<f32>,
    #[serde(default)]
    span_lora_slot: Option<i32>,
    #[serde(default)]
    span_lora_scale: Option<f32>,
    #[serde(default)]
    steer_profile: Option<i32>,
    #[serde(default)]
    router_profile: Option<i32>,
    #[serde(default)]
    untrusted_spans: Vec<[u32; 2]>,
    #[serde(default)]
    untrusted_image_indices: Vec<usize>,
    #[serde(default)]
    suppress_steering: bool,
}

fn default_pool() -> String {
    "mean".to_owned()
}

fn default_readout() -> String {
    "final".to_owned()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PoolKind {
    Mean,
    MeanNoBos,
    Last,
    AllTokens,
}

impl PoolKind {
    fn parse(raw: &str) -> Result<Self> {
        match raw {
            "mean" => Ok(Self::Mean),
            "mean_no_bos" => Ok(Self::MeanNoBos),
            "last" => Ok(Self::Last),
            "all_tokens" => Ok(Self::AllTokens),
            _ => Err(Error::admission(
                AdmissionError::Invalid,
                format!("unsupported extract pool {raw:?}; expected mean, mean_no_bos, last, or all_tokens"),
            )),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ReadoutKind {
    Final,
    LayerMix,
}

impl ReadoutKind {
    fn parse(raw: &str) -> Result<Self> {
        match raw {
            "final" => Ok(Self::Final),
            "layer_mix" => Ok(Self::LayerMix),
            _ => Err(Error::admission(
                AdmissionError::Invalid,
                format!("unsupported observatory readout {raw:?}; expected final or layer_mix"),
            )),
        }
    }
}

async fn post_extract(State(state): State<Arc<HttpState>>, body: Bytes) -> Response {
    state.touch_activity();
    let _activity_guard = super::ActivityTouchGuard(Arc::clone(&state));
    let runtime = match state.overlay_runtime() {
        Ok(rt) => Arc::clone(rt),
        Err(err) => return map_overlay_error(err),
    };
    let geom = state.observatory.geometry();
    let Some(probe_geom) = geom.probe.clone() else {
        return feature_unavailable(
            "observatory probe buffers (obs_probe_*) are not exported in this model core",
        );
    };
    if !geom.scored_prefill_enabled {
        return feature_unavailable(
            "ScoredPrefill graphs are not exported in this model core",
        );
    }

    let req: ExtractRequest = match parse_admin_json(&body, "extract payload") {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    let pool = match PoolKind::parse(&req.pool) {
        Ok(p) => p,
        Err(e) => return map_overlay_error(e),
    };
    let readout = match ReadoutKind::parse(&req.readout) {
        Ok(r) => r,
        Err(e) => return map_overlay_error(e),
    };
    if req.suppress_steering && geom.patch.is_none() {
        return feature_unavailable(
            "suppress_steering requires exported obs_patch_* buffers in this model core",
        );
    }
    for &l in &req.layers {
        if l >= probe_geom.num_layers {
            return admin_error(
                StatusCode::BAD_REQUEST,
                format!(
                    "extract layer {l} exceeds exported num_layers {}",
                    probe_geom.num_layers
                ),
            );
        }
    }

    let token_lists: Vec<Vec<u32>> = match (req.prompts, req.token_id_lists) {
        (Some(prompts), None) => {
            if prompts.is_empty() {
                return admin_error(StatusCode::BAD_REQUEST, "prompts must be non-empty");
            }
            let frontend = Arc::clone(&state.frontend);
            match tokio::task::spawn_blocking(move || {
                prompts
                    .into_iter()
                    .map(|p| frontend.encode(&p, true))
                    .collect::<Result<Vec<_>>>()
            })
            .await
            {
                Ok(Ok(lists)) => lists,
                Ok(Err(err)) => return map_overlay_error(err),
                Err(err) => {
                    return admin_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        format!("extract tokenize task failed: {err}"),
                    );
                }
            }
        }
        (None, Some(lists)) => {
            if lists.is_empty() {
                return admin_error(
                    StatusCode::BAD_REQUEST,
                    "token_id_lists must be non-empty",
                );
            }
            lists
        }
        (Some(_), Some(_)) => {
            return admin_error(
                StatusCode::BAD_REQUEST,
                "specify either `prompts` or `token_id_lists`, not both",
            );
        }
        (None, None) => {
            return admin_error(
                StatusCode::BAD_REQUEST,
                "extract requires either `prompts` or `token_id_lists`",
            );
        }
    };

    let model_cfg = runtime.config();
    for (idx, list) in token_lists.iter().enumerate() {
        if let Err(err) = validate_token_ids(
            list,
            model_cfg.contract.vocabulary,
            model_cfg.limits.max_sequence_tokens,
        ) {
            return admin_error(
                StatusCode::BAD_REQUEST,
                format!("prompt[{idx}]: {err}"),
            );
        }
        if req.pos_start >= list.len() {
            return admin_error(
                StatusCode::BAD_REQUEST,
                format!(
                    "prompt[{idx}] length {} is not greater than pos_start {}",
                    list.len(),
                    req.pos_start
                ),
            );
        }
    }

    let effective_layers: Vec<usize> = if req.layers.is_empty() {
        vec![probe_geom.num_layers - 1]
    } else {
        req.layers.clone()
    };
    let hidden_dim = probe_geom.hidden_dim;
    let probe_max = probe_geom.probe_max_tokens;
    if pool == PoolKind::AllTokens {
        let total_items: usize = token_lists
            .iter()
            .map(|list| list.len() - req.pos_start)
            .sum();
        let total_bytes = total_items
            .checked_mul(effective_layers.len())
            .and_then(|n| n.checked_mul(hidden_dim))
            .and_then(|n| n.checked_mul(4))
            .unwrap_or(usize::MAX);
        if total_bytes > MAX_EXTRACT_OUTPUT_BYTES {
            return admin_error(
                StatusCode::PAYLOAD_TOO_LARGE,
                format!(
                    "all_tokens extract output ({total_bytes} bytes) exceeds limit ({MAX_EXTRACT_OUTPUT_BYTES} bytes)"
                ),
            );
        }
    }

    let (core_params, overlay_digest, overlay_lease, canonical_spans) =
        match resolve_obs_core_parameters(
            &state,
            model_cfg,
            ObsOverlayOverrides {
                model: req.model.as_deref(),
                steering_scale: req.steering_scale,
                core_parameters: req.core_parameters.as_ref(),
                lora_slot: req.lora_slot,
                lora_scale: req.lora_scale,
                span_lora_slot: req.span_lora_slot,
                span_lora_scale: req.span_lora_scale,
                steer_profile: req.steer_profile,
                router_profile: req.router_profile,
                untrusted_spans: &req.untrusted_spans,
                untrusted_image_indices: &req.untrusted_image_indices,
            },
        ) {
            Ok(b) => b,
            Err(err) => return map_overlay_error(err),
        };
    if let Some(min_tokens) = token_lists.iter().map(Vec::len).min()
        && let Err(err) =
            super::overlays::validate_untrusted_spans_within(&canonical_spans, min_tokens)
    {
        return map_overlay_error(err);
    }

    let capture_final = readout == ReadoutKind::Final
        && effective_layers
            .iter()
            .any(|&l| l == probe_geom.num_layers - 1);
    let mut layer_mask = vec![0i32; probe_geom.num_layers];
    for &l in &effective_layers {
        if !(readout == ReadoutKind::Final && l == probe_geom.num_layers - 1) {
            layer_mask[l] = 1;
        }
    }

    let probe_lock = Arc::clone(&state.observatory.probe_mu).lock_owned().await;
    let reset_guard =
        ProbeResetGuard::new(Arc::clone(&runtime), true, req.suppress_steering, probe_lock);

    let initial_pos_start = req.pos_start as i32;
    let mut setup_uploads = vec![
        OwnedUpload {
            buffer: "obs_probe_pos_start".to_owned(),
            offset: 0,
            bytes: initial_pos_start.to_le_bytes().to_vec(),
        },
        OwnedUpload {
            buffer: "obs_probe_layer_mask".to_owned(),
            offset: 0,
            bytes: layer_mask.iter().flat_map(|v| v.to_le_bytes()).collect(),
        },
        OwnedUpload {
            buffer: "obs_probe_capture_final".to_owned(),
            offset: 0,
            bytes: i32::from(capture_final).to_le_bytes().to_vec(),
        },
        OwnedUpload {
            buffer: "obs_probe_enable".to_owned(),
            offset: 0,
            bytes: 1i32.to_le_bytes().to_vec(),
        },
    ];
    if req.suppress_steering {
        setup_uploads.push(OwnedUpload {
            buffer: "obs_patch_enable".to_owned(),
            offset: 0,
            bytes: 0i32.to_le_bytes().to_vec(),
        });
        setup_uploads.push(OwnedUpload {
            buffer: "obs_patch_meta".to_owned(),
            offset: 0,
            bytes: [0i32, -1, -1, 0, 1]
                .into_iter()
                .flat_map(i32::to_le_bytes)
                .collect(),
        });
    }
    let per_rank = replicated_uploads(runtime.world_size(), setup_uploads);
    let rt_setup = Arc::clone(&runtime);
    if let Err(err) = tokio::task::spawn_blocking(move || rt_setup.arm_observatory_probe(per_rank))
        .await
        .map_err(|e| Error::from(format!("extract setup task failed: {e}")))
        .and_then(|r| r)
    {
        let _ = reset_guard.reset_now().await;
        return map_overlay_error(err);
    }

    let mut last_pos_start = initial_pos_start;
    let mut out_f32: Vec<f32> = Vec::new();
    let mut token_counts: Vec<usize> = Vec::with_capacity(token_lists.len());
    let mut all_token_ids: Vec<u32> = Vec::new();
    let layer_stride_bytes = probe_max * hidden_dim * 2;
    let num_eff_layers = effective_layers.len();

    for tokens in token_lists {
        let covered_tokens = tokens.len() - req.pos_start;
        token_counts.push(covered_tokens);
        if pool == PoolKind::AllTokens {
            all_token_ids.extend_from_slice(&tokens[req.pos_start..]);
        }

        // Build exact per-prompt capture windows `(win_start, win_len)`.
        let windows: Vec<(usize, usize)> = if pool == PoolKind::Last {
            let win_start = if covered_tokens > probe_max {
                tokens.len() - 1
            } else {
                req.pos_start
            };
            vec![(win_start, tokens.len() - win_start)]
        } else {
            let mut ws = Vec::new();
            let mut cur = req.pos_start;
            while cur < tokens.len() {
                let len = (tokens.len() - cur).min(probe_max);
                ws.push((cur, len));
                cur += len;
            }
            ws
        };

        let mut mean_acc: Vec<Vec<f64>> = if matches!(pool, PoolKind::Mean | PoolKind::MeanNoBos) {
            (0..num_eff_layers)
                .map(|_| vec![0.0_f64; hidden_dim])
                .collect()
        } else {
            Vec::new()
        };
        let mut mean_count = 0usize;
        let skip_bos = pool == PoolKind::MeanNoBos && req.pos_start == 0 && tokens.len() > 1;

        for (win_start, win_len) in windows {
            let desired_start = win_start as i32;
            if desired_start != last_pos_start {
                let per_rank_pos = replicated_uploads(
                    runtime.world_size(),
                    vec![OwnedUpload {
                        buffer: "obs_probe_pos_start".to_owned(),
                        offset: 0,
                        bytes: desired_start.to_le_bytes().to_vec(),
                    }],
                );
                let rt_pos = Arc::clone(&runtime);
                if let Err(err) = tokio::task::spawn_blocking(move || {
                    rt_pos.upload_rank_buffers(per_rank_pos)
                })
                .await
                .map_err(|e| Error::from(format!("extract pos_start update failed: {e}")))
                .and_then(|r| r)
                {
                    let _ = reset_guard.reset_now().await;
                    return map_overlay_error(err);
                }
                last_pos_start = desired_start;
            }

            let salt = state.observatory.next_ephemeral_salt(state.run, "extract");
            let mut prompt = build_observatory_prompt(
                model_cfg,
                tokens.clone(),
                core_params.clone(),
                overlay_digest,
                overlay_lease.clone(),
                greedy_sampling(model_cfg),
                0,
                true,
                true,
                PrefixCacheWritePolicy::NoStore,
                Some(salt),
                true,
                Vec::new(),
                false,
                Vec::new(),
                Vec::new(),
                None,
            );
            prompt.untrusted_spans = canonical_spans.clone();
            if let Err(err) = run_prompt_to_completion(&runtime, prompt).await {
                let _ = reset_guard.reset_now().await;
                return map_overlay_error(err);
            }

            match pool {
                PoolKind::Last => {
                    let row_offset = (win_len - 1) * hidden_dim * 2;
                    let row_bytes = hidden_dim * 2;
                    for &l in &effective_layers {
                        let (buf_name, offset) =
                            if readout == ReadoutKind::Final && l == probe_geom.num_layers - 1 {
                                ("obs_probe_final".to_owned(), row_offset)
                            } else {
                                (
                                    "obs_probe_layers".to_owned(),
                                    l * layer_stride_bytes + row_offset,
                                )
                            };
                        let rt_read = Arc::clone(&runtime);
                        let raw_bf16 = match tokio::task::spawn_blocking(move || {
                            rt_read.read_rank0_buffer(buf_name, offset, row_bytes)
                        })
                        .await
                        {
                            Ok(Ok(b)) => b,
                            Ok(Err(err)) => {
                                let _ = reset_guard.reset_now().await;
                                return map_overlay_error(err);
                            }
                            Err(err) => {
                                let _ = reset_guard.reset_now().await;
                                return admin_error(
                                    StatusCode::INTERNAL_SERVER_ERROR,
                                    format!("extract readback task failed: {err}"),
                                );
                            }
                        };
                        out_f32.reserve(hidden_dim);
                        for chunk in raw_bf16.chunks_exact(2) {
                            out_f32.push(bf16_le_to_f32(chunk[0], chunk[1]));
                        }
                    }
                }
                PoolKind::Mean | PoolKind::MeanNoBos => {
                    let read_bytes = win_len * hidden_dim * 2;
                    let local_start = if skip_bos && win_start == 0 { 1 } else { 0 };
                    mean_count += win_len.saturating_sub(local_start);
                    for (li, &l) in effective_layers.iter().enumerate() {
                        let (buf_name, offset) =
                            if readout == ReadoutKind::Final && l == probe_geom.num_layers - 1 {
                                ("obs_probe_final".to_owned(), 0usize)
                            } else {
                                ("obs_probe_layers".to_owned(), l * layer_stride_bytes)
                            };
                        let rt_read = Arc::clone(&runtime);
                        let raw_bf16 = match tokio::task::spawn_blocking(move || {
                            rt_read.read_rank0_buffer(buf_name, offset, read_bytes)
                        })
                        .await
                        {
                            Ok(Ok(b)) => b,
                            Ok(Err(err)) => {
                                let _ = reset_guard.reset_now().await;
                                return map_overlay_error(err);
                            }
                            Err(err) => {
                                let _ = reset_guard.reset_now().await;
                                return admin_error(
                                    StatusCode::INTERNAL_SERVER_ERROR,
                                    format!("extract readback task failed: {err}"),
                                );
                            }
                        };
                        let acc = &mut mean_acc[li];
                        for t in local_start..win_len {
                            let row = &raw_bf16[t * hidden_dim * 2..(t + 1) * hidden_dim * 2];
                            for (d, chunk) in row.chunks_exact(2).enumerate() {
                                acc[d] += f64::from(bf16_le_to_f32(chunk[0], chunk[1]));
                            }
                        }
                    }
                }
                PoolKind::AllTokens => {
                    // Read all requested layers for this window, then interleave into
                    // token-major `[T, num_layers, hidden_dim]` layout.
                    let read_bytes = win_len * hidden_dim * 2;
                    let mut per_layer_raw: Vec<Vec<u8>> = Vec::with_capacity(num_eff_layers);
                    for &l in &effective_layers {
                        let (buf_name, offset) =
                            if readout == ReadoutKind::Final && l == probe_geom.num_layers - 1 {
                                ("obs_probe_final".to_owned(), 0usize)
                            } else {
                                ("obs_probe_layers".to_owned(), l * layer_stride_bytes)
                            };
                        let rt_read = Arc::clone(&runtime);
                        let raw_bf16 = match tokio::task::spawn_blocking(move || {
                            rt_read.read_rank0_buffer(buf_name, offset, read_bytes)
                        })
                        .await
                        {
                            Ok(Ok(b)) => b,
                            Ok(Err(err)) => {
                                let _ = reset_guard.reset_now().await;
                                return map_overlay_error(err);
                            }
                            Err(err) => {
                                let _ = reset_guard.reset_now().await;
                                return admin_error(
                                    StatusCode::INTERNAL_SERVER_ERROR,
                                    format!("extract readback task failed: {err}"),
                                );
                            }
                        };
                        per_layer_raw.push(raw_bf16);
                    }
                    out_f32.reserve(win_len * num_eff_layers * hidden_dim);
                    for t in 0..win_len {
                        let row_start = t * hidden_dim * 2;
                        let row_end = row_start + hidden_dim * 2;
                        for raw_bf16 in &per_layer_raw {
                            for chunk in raw_bf16[row_start..row_end].chunks_exact(2) {
                                out_f32.push(bf16_le_to_f32(chunk[0], chunk[1]));
                            }
                        }
                    }
                }
            }
        }

        if matches!(pool, PoolKind::Mean | PoolKind::MeanNoBos) {
            let denom = mean_count.max(1) as f64;
            out_f32.reserve(num_eff_layers * hidden_dim);
            for acc in mean_acc {
                for sum in acc {
                    out_f32.push((sum / denom) as f32);
                }
            }
        }
    }

    if let Err(err) = reset_guard.reset_now().await {
        return map_overlay_error(err);
    }

    let token_texts: Option<Vec<String>> = if pool == PoolKind::AllTokens {
        let frontend = Arc::clone(&state.frontend);
        let ids_for_text = all_token_ids.clone();
        match tokio::task::spawn_blocking(move || {
            ids_for_text
                .into_iter()
                .map(|id| frontend.decode(&[id], false))
                .collect::<Result<Vec<_>>>()
        })
        .await
        {
            Ok(Ok(texts)) => Some(texts),
            Ok(Err(err)) => return map_overlay_error(err),
            Err(err) => {
                return admin_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("extract token_texts decode failed: {err}"),
                );
            }
        }
    } else {
        None
    };

    let payload = encode_f32_le(&out_f32);
    let mut header_map = Map::new();
    header_map.insert("num_prompts".to_owned(), json!(token_counts.len()));
    header_map.insert("layers".to_owned(), json!(effective_layers));
    header_map.insert("pool".to_owned(), json!(req.pool));
    header_map.insert("readout".to_owned(), json!(req.readout));
    header_map.insert("hidden_dim".to_owned(), json!(hidden_dim));
    header_map.insert("token_counts".to_owned(), json!(token_counts));
    header_map.insert("f32_count".to_owned(), json!(out_f32.len()));
    if let Some(texts) = token_texts {
        header_map.insert("token_ids".to_owned(), json!(all_token_ids));
        header_map.insert("token_texts".to_owned(), json!(texts));
    }
    let header_json = Value::Object(header_map);
    match build_framed_binary(&header_json, &[&payload]) {
        Ok(resp) => resp,
        Err(err) => map_overlay_error(err),
    }
}

// ---------------------------------------------------------------------------
// 7. POST /admin/observatory/patched_forward
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PatchedForwardRequest {
    token_ids: Vec<u32>,
    #[serde(default = "default_neg_one")]
    patch_layer: i32,
    #[serde(default)]
    patch_layer_end: Option<i32>,
    #[serde(default = "default_neg_one")]
    patch_pos: i32,
    #[serde(default = "default_patch_mode")]
    patch_mode: String,
    #[serde(default)]
    delta_vec: Option<Vec<f32>>,
    #[serde(default = "default_one_f32")]
    scale: f32,
    #[serde(default = "default_one_f32")]
    blend: f32,
    #[serde(default)]
    capture_layers: Vec<usize>,
    #[serde(default = "default_readout")]
    readout: String,
    #[serde(default)]
    return_logits: bool,
    #[serde(default = "default_neg_one")]
    logits_pos: i32,
    #[serde(default = "default_true")]
    suppress_steering: bool,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    steering_scale: Option<f32>,
    #[serde(default)]
    core_parameters: Option<std::collections::BTreeMap<String, f32>>,
    #[serde(default)]
    lora_slot: Option<i32>,
    #[serde(default)]
    lora_scale: Option<f32>,
    #[serde(default)]
    span_lora_slot: Option<i32>,
    #[serde(default)]
    span_lora_scale: Option<f32>,
    #[serde(default)]
    steer_profile: Option<i32>,
    #[serde(default)]
    router_profile: Option<i32>,
    #[serde(default)]
    untrusted_spans: Vec<[u32; 2]>,
    #[serde(default)]
    untrusted_image_indices: Vec<usize>,
}

fn default_neg_one() -> i32 {
    -1
}

fn default_one_f32() -> f32 {
    1.0
}

fn default_patch_mode() -> String {
    "none".to_owned()
}

fn parse_patch_mode(raw: &str) -> Result<i32> {
    match raw {
        "none" => Ok(0),
        "additive" => Ok(1),
        "rms_matched" => Ok(2),
        "directional_ablate" => Ok(3),
        _ => Err(Error::admission(
            AdmissionError::Invalid,
            format!(
                "unsupported patch_mode {raw:?}; expected none, additive, rms_matched, or directional_ablate"
            ),
        )),
    }
}

async fn post_patched_forward(State(state): State<Arc<HttpState>>, body: Bytes) -> Response {
    state.touch_activity();
    let _activity_guard = super::ActivityTouchGuard(Arc::clone(&state));
    let runtime = match state.overlay_runtime() {
        Ok(rt) => Arc::clone(rt),
        Err(err) => return map_overlay_error(err),
    };
    let geom = state.observatory.geometry();
    let Some(probe_geom) = geom.probe.clone() else {
        return feature_unavailable(
            "observatory probe buffers (obs_probe_*) are not exported in this model core",
        );
    };
    let Some(patch_geom) = geom.patch.clone() else {
        return feature_unavailable(
            "observatory patch buffers (obs_patch_*) are not exported in this model core",
        );
    };
    if !geom.scored_prefill_enabled {
        return feature_unavailable(
            "ScoredPrefill graphs are not exported in this model core",
        );
    }

    let req: PatchedForwardRequest = match parse_admin_json(&body, "patched_forward payload") {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    let patch_mode = match parse_patch_mode(&req.patch_mode) {
        Ok(m) => m,
        Err(err) => return map_overlay_error(err),
    };
    let readout = match ReadoutKind::parse(&req.readout) {
        Ok(r) => r,
        Err(err) => return map_overlay_error(err),
    };
    if req.return_logits
        && geom
            .projection
            .as_ref()
            .is_none_or(|p| p.proj_batch_capacity == 0)
    {
        return feature_unavailable(
            "return_logits requires exported obs_proj_* buffers and a Resume graph",
        );
    }
    if !req.scale.is_finite() || !req.blend.is_finite() {
        return admin_error(StatusCode::BAD_REQUEST, "scale and blend must be finite");
    }

    let model_cfg = runtime.config();
    if let Err(err) = validate_token_ids(
        &req.token_ids,
        model_cfg.contract.vocabulary,
        model_cfg.limits.max_sequence_tokens.min(probe_geom.probe_max_tokens),
    ) {
        return map_overlay_error(err);
    }
    let num_tokens = req.token_ids.len();
    let hidden_dim = probe_geom.hidden_dim;
    let vocab_size = model_cfg.contract.vocabulary;

    let logits_pos = if req.logits_pos < 0 {
        num_tokens - 1
    } else if (req.logits_pos as usize) < num_tokens {
        req.logits_pos as usize
    } else {
        return admin_error(
            StatusCode::BAD_REQUEST,
            format!("logits_pos {} out of range 0..{num_tokens}", req.logits_pos),
        );
    };

    let capture_layers: Vec<usize> = if req.capture_layers.is_empty() {
        (0..probe_geom.num_layers).collect()
    } else {
        for &l in &req.capture_layers {
            if l >= probe_geom.num_layers {
                return admin_error(
                    StatusCode::BAD_REQUEST,
                    format!(
                        "capture_layers entry {l} exceeds exported num_layers {}",
                        probe_geom.num_layers
                    ),
                );
            }
        }
        req.capture_layers.clone()
    };

    let (patch_enable, patch_meta, patch_vec_bytes) = if patch_mode != 0 && req.patch_layer >= 0 {
        let l_start = req.patch_layer as usize;
        let l_end = req.patch_layer_end.unwrap_or(req.patch_layer);
        if l_end < req.patch_layer || (l_end as usize) >= probe_geom.num_layers {
            return admin_error(
                StatusCode::BAD_REQUEST,
                format!(
                    "invalid patch layer range [{}..={}] for num_layers {}",
                    req.patch_layer, l_end, probe_geom.num_layers
                ),
            );
        }
        let tok_pos = if req.patch_pos < 0 {
            (num_tokens - 1) as i32
        } else if (req.patch_pos as usize) < num_tokens {
            req.patch_pos
        } else {
            return admin_error(
                StatusCode::BAD_REQUEST,
                format!("patch_pos {} out of range 0..{num_tokens}", req.patch_pos),
            );
        };
        let Some(delta) = req.delta_vec.as_ref() else {
            return admin_error(
                StatusCode::BAD_REQUEST,
                "delta_vec is required when patch_mode != \"none\"",
            );
        };
        if delta.len() != patch_geom.hidden_dim {
            return admin_error(
                StatusCode::BAD_REQUEST,
                format!(
                    "delta_vec length {} does not match hidden_dim {}",
                    delta.len(),
                    patch_geom.hidden_dim
                ),
            );
        }
        if delta.iter().any(|v| !v.is_finite()) {
            return admin_error(
                StatusCode::BAD_REQUEST,
                "delta_vec contains non-finite value",
            );
        }
        let prepared_vec: Vec<f32> = if patch_mode == 2 {
            // RMS-matched patching expects a unit-RMS input vector (`sqrt(mean(v^2) + 1e-8)`).
            normalize_unit_rms(delta)
        } else if patch_mode == 3 {
            // Directional ablation expects a unit-L2 direction.
            let norm: f64 = delta
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                .sqrt();
            if !norm.is_finite() || norm <= 1e-12 {
                return admin_error(
                    StatusCode::BAD_REQUEST,
                    "directional_ablate delta_vec must have non-zero norm",
                );
            }
            delta.iter().map(|&v| (f64::from(v) / norm) as f32).collect()
        } else {
            delta.clone()
        };
        (
            1i32,
            [
                l_start as i32,
                l_end,
                tok_pos,
                patch_mode,
                i32::from(req.suppress_steering),
            ],
            Some(encode_f32_le(&prepared_vec)),
        )
    } else {
        (0i32, [0, -1, -1, 0, i32::from(req.suppress_steering)], None)
    };

    let (core_params, overlay_digest, overlay_lease, canonical_spans) =
        match resolve_obs_core_parameters(
            &state,
            model_cfg,
            ObsOverlayOverrides {
                model: req.model.as_deref(),
                steering_scale: req.steering_scale,
                core_parameters: req.core_parameters.as_ref(),
                lora_slot: req.lora_slot,
                lora_scale: req.lora_scale,
                span_lora_slot: req.span_lora_slot,
                span_lora_scale: req.span_lora_scale,
                steer_profile: req.steer_profile,
                router_profile: req.router_profile,
                untrusted_spans: &req.untrusted_spans,
                untrusted_image_indices: &req.untrusted_image_indices,
            },
        ) {
            Ok(b) => b,
            Err(err) => return map_overlay_error(err),
        };
    if let Err(err) =
        super::overlays::validate_untrusted_spans_within(&canonical_spans, req.token_ids.len())
    {
        return map_overlay_error(err);
    }

    let need_final = req.return_logits
        || (readout == ReadoutKind::Final
            && capture_layers
                .iter()
                .any(|&l| l == probe_geom.num_layers - 1));
    let mut layer_mask = vec![0i32; probe_geom.num_layers];
    for &l in &capture_layers {
        if !(readout == ReadoutKind::Final && l == probe_geom.num_layers - 1) {
            layer_mask[l] = 1;
        }
    }

    let probe_lock = Arc::clone(&state.observatory.probe_mu).lock_owned().await;
    let reset_guard = ProbeResetGuard::new(Arc::clone(&runtime), true, true, probe_lock);

    let mut setup_uploads = vec![
        OwnedUpload {
            buffer: "obs_probe_pos_start".to_owned(),
            offset: 0,
            bytes: 0i32.to_le_bytes().to_vec(),
        },
        OwnedUpload {
            buffer: "obs_probe_layer_mask".to_owned(),
            offset: 0,
            bytes: layer_mask.iter().flat_map(|v| v.to_le_bytes()).collect(),
        },
        OwnedUpload {
            buffer: "obs_probe_capture_final".to_owned(),
            offset: 0,
            bytes: i32::from(need_final).to_le_bytes().to_vec(),
        },
        OwnedUpload {
            buffer: "obs_probe_enable".to_owned(),
            offset: 0,
            bytes: 1i32.to_le_bytes().to_vec(),
        },
        OwnedUpload {
            buffer: "obs_patch_meta".to_owned(),
            offset: 0,
            bytes: patch_meta.into_iter().flat_map(i32::to_le_bytes).collect(),
        },
        OwnedUpload {
            buffer: "obs_patch_params".to_owned(),
            offset: 0,
            bytes: [req.scale, req.blend]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
        },
        OwnedUpload {
            buffer: "obs_patch_enable".to_owned(),
            offset: 0,
            bytes: patch_enable.to_le_bytes().to_vec(),
        },
    ];
    if let Some(vec_bytes) = patch_vec_bytes {
        setup_uploads.push(OwnedUpload {
            buffer: "obs_patch_vec".to_owned(),
            offset: 0,
            bytes: vec_bytes,
        });
    }
    let per_rank = replicated_uploads(runtime.world_size(), setup_uploads);
    let rt_setup = Arc::clone(&runtime);
    if let Err(err) = tokio::task::spawn_blocking(move || rt_setup.arm_observatory_probe(per_rank))
        .await
        .map_err(|e| Error::from(format!("patched_forward setup task failed: {e}")))
        .and_then(|r| r)
    {
        let _ = reset_guard.reset_now().await;
        return map_overlay_error(err);
    }

    let salt = state.observatory.next_ephemeral_salt(state.run, "patchfwd");
    let mut prompt = build_observatory_prompt(
        model_cfg,
        req.token_ids,
        core_params,
        overlay_digest,
        overlay_lease,
        greedy_sampling(model_cfg),
        0,
        true,
        true,
        PrefixCacheWritePolicy::NoStore,
        Some(salt),
        true,
        Vec::new(),
        false,
        Vec::new(),
        Vec::new(),
        None,
    );
    prompt.untrusted_spans = canonical_spans;
    if let Err(err) = run_prompt_to_completion(&runtime, prompt).await {
        let _ = reset_guard.reset_now().await;
        return map_overlay_error(err);
    }

    let read_bytes = num_tokens * hidden_dim * 2;
    let layer_stride_bytes = probe_geom.probe_max_tokens * hidden_dim * 2;

    let final_f32: Option<Vec<f32>> = if need_final {
        let rt_read = Arc::clone(&runtime);
        let raw = match tokio::task::spawn_blocking(move || {
            rt_read.read_rank0_buffer("obs_probe_final".to_owned(), 0, read_bytes)
        })
        .await
        {
            Ok(Ok(b)) => b,
            Ok(Err(err)) => {
                let _ = reset_guard.reset_now().await;
                return map_overlay_error(err);
            }
            Err(err) => {
                let _ = reset_guard.reset_now().await;
                return admin_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("patched_forward final readback failed: {err}"),
                );
            }
        };
        Some(decode_bf16_le_to_f32(&raw))
    } else {
        None
    };

    let mut residuals_f32 = Vec::with_capacity(capture_layers.len() * num_tokens * hidden_dim);
    for &l in &capture_layers {
        if readout == ReadoutKind::Final && l == probe_geom.num_layers - 1 {
            residuals_f32.extend_from_slice(final_f32.as_ref().unwrap());
        } else {
            let offset = l * layer_stride_bytes;
            let rt_read = Arc::clone(&runtime);
            let raw = match tokio::task::spawn_blocking(move || {
                rt_read.read_rank0_buffer("obs_probe_layers".to_owned(), offset, read_bytes)
            })
            .await
            {
                Ok(Ok(b)) => b,
                Ok(Err(err)) => {
                    let _ = reset_guard.reset_now().await;
                    return map_overlay_error(err);
                }
                Err(err) => {
                    let _ = reset_guard.reset_now().await;
                    return admin_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        format!("patched_forward layer {l} readback failed: {err}"),
                    );
                }
            };
            residuals_f32.extend(decode_bf16_le_to_f32(&raw));
        }
    }

    if let Err(err) = reset_guard.reset_now().await {
        return map_overlay_error(err);
    }

    let logits_f32: Vec<f32> = if req.return_logits {
        let final_slice = &final_f32.as_ref().unwrap()
            [logits_pos * hidden_dim..(logits_pos + 1) * hidden_dim];
        let vec_owned = final_slice.to_vec();
        let rt_proj = Arc::clone(&runtime);
        match tokio::task::spawn_blocking(move || rt_proj.observatory_project_logits(&vec_owned))
            .await
        {
            Ok(Ok(l)) => l,
            Ok(Err(err)) => return map_overlay_error(err),
            Err(err) => {
                return admin_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("patched_forward project_logits task failed: {err}"),
                );
            }
        }
    } else {
        Vec::new()
    };

    let residuals_bytes = encode_f32_le(&residuals_f32);
    let logits_bytes = encode_f32_le(&logits_f32);
    let header_json = json!({
        "hidden_dim": hidden_dim,
        "vocab_size": vocab_size,
        "num_tokens": num_tokens,
        "captured_layers": capture_layers,
        "readout": req.readout,
        "return_logits": req.return_logits,
        "logits_pos": logits_pos,
        "residuals_f32_count": residuals_f32.len(),
        "logits_f32_count": logits_f32.len(),
    });
    match build_framed_binary(&header_json, &[&residuals_bytes, &logits_bytes]) {
        Ok(resp) => resp,
        Err(err) => map_overlay_error(err),
    }
}

// ---------------------------------------------------------------------------
// 8. POST /admin/observatory/patchscope (SelfIE)
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PatchscopeRequest {
    prefix_ids: Vec<u32>,
    placeholder_id: u32,
    suffix_ids: Vec<u32>,
    residual: Vec<f32>,
    #[serde(default = "default_inject_layer")]
    inject_layer: usize,
    #[serde(default = "default_patchscope_max_tokens")]
    max_tokens: u32,
    #[serde(default = "default_patch_scale")]
    patch_scale: f32,
    #[serde(default = "default_one_f32")]
    patch_blend: f32,
    #[serde(default)]
    stop_ids: Vec<u32>,
    #[serde(default = "default_true")]
    suppress_steering: bool,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    steering_scale: Option<f32>,
    #[serde(default)]
    core_parameters: Option<std::collections::BTreeMap<String, f32>>,
    #[serde(default)]
    lora_slot: Option<i32>,
    #[serde(default)]
    lora_scale: Option<f32>,
    #[serde(default)]
    span_lora_slot: Option<i32>,
    #[serde(default)]
    span_lora_scale: Option<f32>,
    #[serde(default)]
    steer_profile: Option<i32>,
    #[serde(default)]
    router_profile: Option<i32>,
    #[serde(default)]
    untrusted_spans: Vec<[u32; 2]>,
    #[serde(default)]
    untrusted_image_indices: Vec<usize>,
}

fn default_inject_layer() -> usize {
    3
}

fn default_patchscope_max_tokens() -> u32 {
    8
}

fn default_patch_scale() -> f32 {
    1.4
}

async fn post_patchscope(State(state): State<Arc<HttpState>>, body: Bytes) -> Response {
    state.touch_activity();
    let _activity_guard = super::ActivityTouchGuard(Arc::clone(&state));
    let started = Instant::now();
    let runtime = match state.overlay_runtime() {
        Ok(rt) => Arc::clone(rt),
        Err(err) => return map_overlay_error(err),
    };
    let geom = state.observatory.geometry();
    let Some(patch_geom) = geom.patch.clone() else {
        return feature_unavailable(
            "observatory patch buffers (obs_patch_*) are not exported in this model core",
        );
    };
    if !geom.scored_prefill_enabled {
        return feature_unavailable(
            "ScoredPrefill graphs are not exported in this model core",
        );
    }

    let req: PatchscopeRequest = match parse_admin_json(&body, "patchscope payload") {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    if let Some(num_layers) = geom.num_layers()
        && req.inject_layer >= num_layers
    {
        return admin_error(
            StatusCode::BAD_REQUEST,
            format!("inject_layer {} exceeds num_layers {num_layers}", req.inject_layer),
        );
    }
    if req.residual.len() != patch_geom.hidden_dim {
        return admin_error(
            StatusCode::BAD_REQUEST,
            format!(
                "residual length {} does not match hidden_dim {}",
                req.residual.len(),
                patch_geom.hidden_dim
            ),
        );
    }
    if req.residual.iter().any(|v| !v.is_finite())
        || !req.patch_scale.is_finite()
        || !req.patch_blend.is_finite()
    {
        return admin_error(
            StatusCode::BAD_REQUEST,
            "patchscope residual, patch_scale, and patch_blend must be finite",
        );
    }
    if req.max_tokens == 0 {
        return admin_error(
            StatusCode::BAD_REQUEST,
            "patchscope max_tokens must be >= 1",
        );
    }

    // Exact unit-RMS normalization: rms = sqrt(mean(v^2) + 1e-8).
    let unit_rms_vec = normalize_unit_rms(&req.residual);

    let patch_pos = req.prefix_ids.len();
    let mut tokens = Vec::with_capacity(req.prefix_ids.len() + 1 + req.suffix_ids.len());
    tokens.extend_from_slice(&req.prefix_ids);
    tokens.push(req.placeholder_id);
    tokens.extend_from_slice(&req.suffix_ids);

    let model_cfg = runtime.config();
    if let Err(err) = validate_token_ids(
        &tokens,
        model_cfg.contract.vocabulary,
        model_cfg.limits.max_sequence_tokens,
    ) {
        return map_overlay_error(err);
    }

    let (core_params, overlay_digest, overlay_lease, canonical_spans) =
        match resolve_obs_core_parameters(
            &state,
            model_cfg,
            ObsOverlayOverrides {
                model: req.model.as_deref(),
                steering_scale: req.steering_scale,
                core_parameters: req.core_parameters.as_ref(),
                lora_slot: req.lora_slot,
                lora_scale: req.lora_scale,
                span_lora_slot: req.span_lora_slot,
                span_lora_scale: req.span_lora_scale,
                steer_profile: req.steer_profile,
                router_profile: req.router_profile,
                untrusted_spans: &req.untrusted_spans,
                untrusted_image_indices: &req.untrusted_image_indices,
            },
        ) {
            Ok(b) => b,
            Err(err) => return map_overlay_error(err),
        };
    if let Err(err) =
        super::overlays::validate_untrusted_spans_within(&canonical_spans, tokens.len())
    {
        return map_overlay_error(err);
    }

    let probe_lock = Arc::clone(&state.observatory.probe_mu).lock_owned().await;
    // When live dynamic steering is non-empty and `suppress_steering` is requested, also zero
    // all `obs_steer_*` profiles under an exclusive steering fence so decode steps `1..max_tokens-1`
    // stay steering-free without disturbing concurrent production traffic.
    let (mut reset_guard, exclusive_steer_pair) =
        if req.suppress_steering && state.overlays.has_active_steering() {
            let steer_lock = Arc::clone(state.overlays.mutation_lock()).lock_owned().await;
            if state.overlays.has_active_steering() {
                let base_uploads = match state.overlays.pack_restore_all_steering_uploads() {
                    Ok(u) => u,
                    Err(err) => return map_overlay_error(err),
                };
                let zero_uploads = match state.overlays.pack_clear_all_steering_uploads() {
                    Ok(u) => u,
                    Err(err) => return map_overlay_error(err),
                };
                (
                    ProbeResetGuard::with_exclusive_steering(
                        Arc::clone(&runtime),
                        false,
                        true,
                        None,
                        probe_lock,
                        steer_lock,
                    ),
                    Some((zero_uploads, base_uploads)),
                )
            } else {
                drop(steer_lock);
                (
                    ProbeResetGuard::new(Arc::clone(&runtime), false, true, probe_lock),
                    None,
                )
            }
        } else {
            (
                ProbeResetGuard::new(Arc::clone(&runtime), false, true, probe_lock),
                None,
            )
        };

    let patch_meta = [
        req.inject_layer as i32,
        req.inject_layer as i32,
        patch_pos as i32,
        2i32, // rms_matched
        i32::from(req.suppress_steering),
    ];
    let setup_uploads = vec![
        OwnedUpload {
            buffer: "obs_patch_meta".to_owned(),
            offset: 0,
            bytes: patch_meta.into_iter().flat_map(i32::to_le_bytes).collect(),
        },
        OwnedUpload {
            buffer: "obs_patch_params".to_owned(),
            offset: 0,
            bytes: [req.patch_scale, req.patch_blend]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
        },
        OwnedUpload {
            buffer: "obs_patch_vec".to_owned(),
            offset: 0,
            bytes: encode_f32_le(&unit_rms_vec),
        },
        OwnedUpload {
            buffer: "obs_patch_enable".to_owned(),
            offset: 0,
            bytes: 1i32.to_le_bytes().to_vec(),
        },
    ];
    let per_rank = replicated_uploads(runtime.world_size(), setup_uploads);
    let rt_setup = Arc::clone(&runtime);
    if let Err(err) = tokio::task::spawn_blocking(move || rt_setup.arm_observatory_probe(per_rank))
        .await
        .map_err(|e| Error::from(format!("patchscope setup task failed: {e}")))
        .and_then(|r| r)
    {
        let _ = reset_guard.reset_now().await;
        return map_overlay_error(err);
    }

    let exclusive_steering_active = if let Some((zero_uploads, base_uploads)) = exclusive_steer_pair
    {
        reset_guard.arm_exclusive_steering_restore(base_uploads);
        let rt_steer = Arc::clone(&runtime);
        if let Err(err) =
            tokio::task::spawn_blocking(move || rt_steer.arm_exclusive_steering(zero_uploads))
                .await
                .map_err(|e| Error::from(format!("patchscope steering suppress failed: {e}")))
                .and_then(|r| r)
        {
            let _ = reset_guard.reset_now().await;
            return map_overlay_error(err);
        }
        true
    } else {
        false
    };

    let (think_start_id, _) = resolve_think_token_ids(&state.frontend, model_cfg);
    let mut stop_ids = req.stop_ids;
    if let Some(tid) = think_start_id
        && !stop_ids.contains(&tid)
    {
        stop_ids.push(tid);
    }
    let stop_sequences: Vec<Vec<u32>> = stop_ids.into_iter().map(|id| vec![id]).collect();
    let salt = state.observatory.next_ephemeral_salt(state.run, "patchscope");
    let mut prompt = build_observatory_prompt(
        model_cfg,
        tokens,
        core_params,
        overlay_digest,
        overlay_lease,
        greedy_sampling(model_cfg),
        req.max_tokens,
        true, // ScoredPrefill + greedy Decode
        true,
        PrefixCacheWritePolicy::NoStore,
        Some(salt),
        false,
        stop_sequences,
        false,
        Vec::new(),
        Vec::new(),
        None,
    );
    prompt.untrusted_spans = canonical_spans;
    prompt.observatory_flags.exclusive_steering = exclusive_steering_active;
    let gen_res = run_prompt_to_completion(&runtime, prompt).await;
    if let Err(err) = reset_guard.reset_now().await {
        return map_overlay_error(err);
    }
    let (mut token_ids, _, _, _) = match gen_res {
        Ok(res) => res,
        Err(err) => return map_overlay_error(err),
    };
    while token_ids
        .last()
        .is_some_and(|id| model_cfg.eos_token_ids.contains(id))
    {
        token_ids.pop();
    }

    let frontend = Arc::clone(&state.frontend);
    let ids_for_decode = token_ids.clone();
    let text = match tokio::task::spawn_blocking(move || {
        frontend
            .decode(&ids_for_decode, true)
            .map(|t| t.trim_start_matches('\n').to_owned())
    })
    .await
    {
        Ok(Ok(t)) => t,
        Ok(Err(err)) => return map_overlay_error(err),
        Err(err) => {
            return admin_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("patchscope decode task failed: {err}"),
            );
        }
    };

    Json(json!({
        "token_ids": token_ids,
        "text": text,
        "latency_ms": started.elapsed().as_secs_f64() * 1000.0,
    }))
    .into_response()
}

// ---------------------------------------------------------------------------
// 9. POST /admin/observatory/decisions
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DecisionsRequest {
    #[serde(default)]
    prefix_ids: Vec<u32>,
    questions: Vec<DecisionQuestionInput>,
    #[serde(default = "default_true")]
    reuse_prefix: bool,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    steering_scale: Option<f32>,
    #[serde(default)]
    core_parameters: Option<std::collections::BTreeMap<String, f32>>,
    #[serde(default)]
    lora_slot: Option<i32>,
    #[serde(default)]
    lora_scale: Option<f32>,
    #[serde(default)]
    span_lora_slot: Option<i32>,
    #[serde(default)]
    span_lora_scale: Option<f32>,
    #[serde(default)]
    steer_profile: Option<i32>,
    #[serde(default)]
    router_profile: Option<i32>,
    #[serde(default)]
    untrusted_spans: Vec<[u32; 2]>,
    #[serde(default)]
    untrusted_image_indices: Vec<usize>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DecisionQuestionInput {
    #[serde(default)]
    suffix_ids: Vec<u32>,
    option_token_ids: Vec<Vec<u32>>,
}

async fn post_decisions(State(state): State<Arc<HttpState>>, body: Bytes) -> Response {
    state.touch_activity();
    let _activity_guard = super::ActivityTouchGuard(Arc::clone(&state));
    let started = Instant::now();
    let runtime = match state.overlay_runtime() {
        Ok(rt) => Arc::clone(rt),
        Err(err) => return map_overlay_error(err),
    };
    let req: DecisionsRequest = match parse_admin_json(&body, "decisions payload") {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    if req.questions.is_empty() {
        return admin_error(
            StatusCode::BAD_REQUEST,
            "decisions questions must be non-empty",
        );
    }

    let model_cfg = runtime.config();
    let vocab_size = model_cfg.contract.vocabulary;
    let max_seq = model_cfg.limits.max_sequence_tokens;
    for (qi, q) in req.questions.iter().enumerate() {
        let total_len = req.prefix_ids.len() + q.suffix_ids.len();
        if total_len == 0 || total_len > max_seq {
            return admin_error(
                StatusCode::BAD_REQUEST,
                format!("question[{qi}] token length {total_len} is outside 1..={max_seq}"),
            );
        }
        if q.option_token_ids.is_empty() {
            return admin_error(
                StatusCode::BAD_REQUEST,
                format!("question[{qi}] option_token_ids must be non-empty"),
            );
        }
        for (oi, variants) in q.option_token_ids.iter().enumerate() {
            if variants.is_empty() {
                return admin_error(
                    StatusCode::BAD_REQUEST,
                    format!("question[{qi}].option_token_ids[{oi}] must be non-empty"),
                );
            }
            if let Some(&bad) = variants.iter().find(|&&id| (id as usize) >= vocab_size) {
                return admin_error(
                    StatusCode::BAD_REQUEST,
                    format!(
                        "question[{qi}].option_token_ids[{oi}] token id {bad} exceeds vocab {vocab_size}"
                    ),
                );
            }
        }
        if let Some(&bad) = req
            .prefix_ids
            .iter()
            .chain(&q.suffix_ids)
            .find(|&&id| (id as usize) >= vocab_size)
        {
            return admin_error(
                StatusCode::BAD_REQUEST,
                format!("question[{qi}] prompt token id {bad} exceeds vocab {vocab_size}"),
            );
        }
    }

    let (core_params, overlay_digest, overlay_lease, canonical_spans) =
        match resolve_obs_core_parameters(
            &state,
            model_cfg,
            ObsOverlayOverrides {
                model: req.model.as_deref(),
                steering_scale: req.steering_scale,
                core_parameters: req.core_parameters.as_ref(),
                lora_slot: req.lora_slot,
                lora_scale: req.lora_scale,
                span_lora_slot: req.span_lora_slot,
                span_lora_scale: req.span_lora_scale,
                steer_profile: req.steer_profile,
                router_profile: req.router_profile,
                untrusted_spans: &req.untrusted_spans,
                untrusted_image_indices: &req.untrusted_image_indices,
            },
        ) {
            Ok(b) => b,
            Err(err) => return map_overlay_error(err),
        };
    let max_span_tokens = if req.reuse_prefix && !req.prefix_ids.is_empty() {
        req.prefix_ids.len()
    } else {
        req.questions
            .iter()
            .map(|q| req.prefix_ids.len() + q.suffix_ids.len())
            .min()
            .unwrap_or(req.prefix_ids.len())
    };
    if let Err(err) =
        super::overlays::validate_untrusted_spans_within(&canonical_spans, max_span_tokens)
    {
        return map_overlay_error(err);
    }

    let lp_cap = model_cfg.logprob_token_id_capacity;
    let per_q_unique: Vec<Vec<u32>> = req
        .questions
        .iter()
        .map(|q| {
            let set: BTreeSet<u32> = q
                .option_token_ids
                .iter()
                .flat_map(|v| v.iter().copied())
                .collect();
            set.into_iter().collect()
        })
        .collect();
    let can_use_native_logprobs = lp_cap > 0
        && model_cfg.max_top_logprobs > 0
        && per_q_unique.iter().all(|u| u.len() <= lp_cap);

    let mut question_results = Vec::with_capacity(req.questions.len());
    let mut total_reused_prefix = 0u64;

    if can_use_native_logprobs {
        let cache_policy = if req.reuse_prefix {
            PrefixCacheWritePolicy::Default
        } else {
            PrefixCacheWritePolicy::NoStore
        };
        let batch_salt = (!req.reuse_prefix)
            .then(|| state.observatory.next_ephemeral_salt(state.run, "decisions"));

        // When sharing a non-empty prefix across multiple questions, anchor it once first.
        if req.reuse_prefix && !req.prefix_ids.is_empty() && req.questions.len() > 1 {
            let mut anchor_prompt = build_observatory_prompt(
                model_cfg,
                req.prefix_ids.clone(),
                core_params.clone(),
                overlay_digest,
                overlay_lease.clone(),
                greedy_sampling(model_cfg),
                0,
                false,
                false,
                PrefixCacheWritePolicy::Default,
                None,
                true,
                Vec::new(),
                false,
                Vec::new(),
                Vec::new(),
                None,
            );
            anchor_prompt.untrusted_spans = canonical_spans.clone();
            if let Ok(mut anchor_gen) = runtime.prefill_anchor(anchor_prompt) {
                while let Some(ev) = anchor_gen.events.recv().await {
                    if matches!(
                        ev,
                        GenerationEvent::Finished { .. }
                            | GenerationEvent::Error(_)
                            | GenerationEvent::AdmissionRejected(_)
                    ) {
                        break;
                    }
                }
            }
        }

        for (q, unique_ids) in req.questions.iter().zip(per_q_unique.into_iter()) {
            let mut full_tokens = Vec::with_capacity(req.prefix_ids.len() + q.suffix_ids.len());
            full_tokens.extend_from_slice(&req.prefix_ids);
            full_tokens.extend_from_slice(&q.suffix_ids);
            let boundaries =
                if req.reuse_prefix && !req.prefix_ids.is_empty() && !q.suffix_ids.is_empty() {
                    vec![req.prefix_ids.len()]
                } else {
                    Vec::new()
                };
            let mut prompt = build_observatory_prompt(
                model_cfg,
                full_tokens,
                core_params.clone(),
                overlay_digest,
                overlay_lease.clone(),
                greedy_sampling(model_cfg),
                1,
                false,
                false,
                cache_policy,
                batch_salt.clone(),
                true,
                Vec::new(),
                true,
                unique_ids,
                boundaries,
                None,
            );
            prompt.untrusted_spans = canonical_spans.clone();
            let (_, _, first_lp, reused) = match run_prompt_to_completion(&runtime, prompt).await {
                Ok(res) => res,
                Err(err) => return map_overlay_error(err),
            };
            total_reused_prefix = total_reused_prefix.max(reused);
            let Some(lp) = first_lp else {
                return admin_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "decision scoring did not emit token logprobs",
                );
            };
            let mut score_map: BTreeMap<u32, f64> = BTreeMap::new();
            score_map.insert(lp.token, f64::from(lp.logprob));
            for (tid, val) in &lp.top {
                score_map.insert(*tid, f64::from(*val));
            }
            let mut option_logits = Vec::with_capacity(q.option_token_ids.len());
            for variants in &q.option_token_ids {
                let mut variant_lps = Vec::with_capacity(variants.len());
                for &tid in variants {
                    let Some(&v) = score_map.get(&tid) else {
                        return admin_error(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            format!("missing logprob for requested option token {tid}"),
                        );
                    };
                    variant_lps.push(v);
                }
                option_logits.push(logsumexp_f64(&variant_lps));
            }
            question_results.push(json!({
                "option_logits": option_logits,
                "full_logsumexp": 0.0_f64,
                "suffix_tokens": q.suffix_ids.len(),
            }));
        }
    } else {
        // Fallback when `logprob_token_id_capacity == 0` or unique IDs exceed capacity:
        // capture `obs_probe_final` at the last prompt token via `ScoredPrefill` and project
        // through `observatory_project_logits`.
        let geom = state.observatory.geometry();
        let Some(probe_geom) = geom.probe.clone() else {
            return feature_unavailable(
                "decisions fallback requires exported obs_probe_* buffers when logprob_token_id_capacity is insufficient",
            );
        };
        if !geom.scored_prefill_enabled
            || geom
                .projection
                .as_ref()
                .is_none_or(|p| p.proj_batch_capacity == 0)
        {
            return feature_unavailable(
                "decisions fallback requires ScoredPrefill and obs_proj_* buffers",
            );
        }

        let probe_lock = Arc::clone(&state.observatory.probe_mu).lock_owned().await;
        let reset_guard = ProbeResetGuard::new(Arc::clone(&runtime), true, false, probe_lock);
        let hidden_dim = probe_geom.hidden_dim;
        let zero_mask = vec![0i32; probe_geom.num_layers];

        for q in &req.questions {
            let mut full_tokens = Vec::with_capacity(req.prefix_ids.len() + q.suffix_ids.len());
            full_tokens.extend_from_slice(&req.prefix_ids);
            full_tokens.extend_from_slice(&q.suffix_ids);
            let last_pos = full_tokens.len() - 1;
            let setup_uploads = vec![
                OwnedUpload {
                    buffer: "obs_probe_pos_start".to_owned(),
                    offset: 0,
                    bytes: (last_pos as i32).to_le_bytes().to_vec(),
                },
                OwnedUpload {
                    buffer: "obs_probe_layer_mask".to_owned(),
                    offset: 0,
                    bytes: zero_mask.iter().flat_map(|v| v.to_le_bytes()).collect(),
                },
                OwnedUpload {
                    buffer: "obs_probe_capture_final".to_owned(),
                    offset: 0,
                    bytes: 1i32.to_le_bytes().to_vec(),
                },
                OwnedUpload {
                    buffer: "obs_probe_enable".to_owned(),
                    offset: 0,
                    bytes: 1i32.to_le_bytes().to_vec(),
                },
            ];
            let per_rank = replicated_uploads(runtime.world_size(), setup_uploads);
            let rt_setup = Arc::clone(&runtime);
            if let Err(err) =
                tokio::task::spawn_blocking(move || rt_setup.arm_observatory_probe(per_rank))
                    .await
                    .map_err(|e| Error::from(format!("decisions fallback setup failed: {e}")))
                    .and_then(|r| r)
            {
                let _ = reset_guard.reset_now().await;
                return map_overlay_error(err);
            }
            let salt = state.observatory.next_ephemeral_salt(state.run, "decfb");
            let mut prompt = build_observatory_prompt(
                model_cfg,
                full_tokens,
                core_params.clone(),
                overlay_digest,
                overlay_lease.clone(),
                greedy_sampling(model_cfg),
                0,
                true,
                true,
                PrefixCacheWritePolicy::NoStore,
                Some(salt),
                true,
                Vec::new(),
                false,
                Vec::new(),
                Vec::new(),
                None,
            );
            prompt.untrusted_spans = canonical_spans.clone();
            if let Err(err) = run_prompt_to_completion(&runtime, prompt).await {
                let _ = reset_guard.reset_now().await;
                return map_overlay_error(err);
            }
            let rt_read = Arc::clone(&runtime);
            let raw_bf16 = match tokio::task::spawn_blocking(move || {
                rt_read.read_rank0_buffer("obs_probe_final".to_owned(), 0, hidden_dim * 2)
            })
            .await
            {
                Ok(Ok(b)) => b,
                Ok(Err(err)) => {
                    let _ = reset_guard.reset_now().await;
                    return map_overlay_error(err);
                }
                Err(err) => {
                    let _ = reset_guard.reset_now().await;
                    return admin_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        format!("decisions fallback readback failed: {err}"),
                    );
                }
            };
            let final_vec = decode_bf16_le_to_f32(&raw_bf16);
            let rt_proj = Arc::clone(&runtime);
            let logits = match tokio::task::spawn_blocking(move || {
                rt_proj.observatory_project_logits(&final_vec)
            })
            .await
            {
                Ok(Ok(l)) => l,
                Ok(Err(err)) => {
                    let _ = reset_guard.reset_now().await;
                    return map_overlay_error(err);
                }
                Err(err) => {
                    let _ = reset_guard.reset_now().await;
                    return admin_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        format!("decisions fallback project_logits failed: {err}"),
                    );
                }
            };
            let all_f64: Vec<f64> = logits.iter().map(|&v| f64::from(v)).collect();
            let full_lse = logsumexp_f64(&all_f64);
            let mut option_logits = Vec::with_capacity(q.option_token_ids.len());
            for variants in &q.option_token_ids {
                let v_vals: Vec<f64> = variants.iter().map(|&id| all_f64[id as usize]).collect();
                option_logits.push(logsumexp_f64(&v_vals));
            }
            question_results.push(json!({
                "option_logits": option_logits,
                "full_logsumexp": full_lse,
                "suffix_tokens": q.suffix_ids.len(),
            }));
        }
        if let Err(err) = reset_guard.reset_now().await {
            return map_overlay_error(err);
        }
    }

    Json(json!({
        "questions": question_results,
        "prefix_tokens": req.prefix_ids.len(),
        "reused_prefix_tokens": total_reused_prefix,
        "questions_ms": started.elapsed().as_secs_f64() * 1000.0,
    }))
    .into_response()
}

// ---------------------------------------------------------------------------
// 10. POST /admin/observatory/nll
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NllRequest {
    token_ids: Vec<u32>,
    #[serde(default = "default_one_usize")]
    start_pos: usize,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    steering_scale: Option<f32>,
    #[serde(default)]
    core_parameters: Option<std::collections::BTreeMap<String, f32>>,
    #[serde(default)]
    lora_slot: Option<i32>,
    #[serde(default)]
    lora_scale: Option<f32>,
    #[serde(default)]
    span_lora_slot: Option<i32>,
    #[serde(default)]
    span_lora_scale: Option<f32>,
    #[serde(default)]
    steer_profile: Option<i32>,
    #[serde(default)]
    router_profile: Option<i32>,
    #[serde(default)]
    untrusted_spans: Vec<[u32; 2]>,
    #[serde(default)]
    untrusted_image_indices: Vec<usize>,
}

fn default_one_usize() -> usize {
    1
}

async fn post_nll(State(state): State<Arc<HttpState>>, body: Bytes) -> Response {
    state.touch_activity();
    let _activity_guard = super::ActivityTouchGuard(Arc::clone(&state));
    let runtime = match state.overlay_runtime() {
        Ok(rt) => Arc::clone(rt),
        Err(err) => return map_overlay_error(err),
    };
    if !state.observatory.geometry().scored_prefill_enabled {
        return feature_unavailable(
            "ScoredPrefill graphs are not exported in this model core",
        );
    }
    let req: NllRequest = match parse_admin_json(&body, "nll payload") {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    let model_cfg = runtime.config();
    if let Err(err) = validate_token_ids(
        &req.token_ids,
        model_cfg.contract.vocabulary,
        model_cfg.limits.max_sequence_tokens,
    ) {
        return map_overlay_error(err);
    }
    if req.token_ids.len() < 2 {
        return admin_error(
            StatusCode::BAD_REQUEST,
            "nll requires at least 2 tokens",
        );
    }
    let start_pos = req.start_pos.max(1);
    if start_pos >= req.token_ids.len() {
        return admin_error(
            StatusCode::BAD_REQUEST,
            format!(
                "nll start_pos {} must be less than token_ids length {}",
                req.start_pos,
                req.token_ids.len()
            ),
        );
    }

    let (core_params, overlay_digest, overlay_lease, canonical_spans) =
        match resolve_obs_core_parameters(
            &state,
            model_cfg,
            ObsOverlayOverrides {
                model: req.model.as_deref(),
                steering_scale: req.steering_scale,
                core_parameters: req.core_parameters.as_ref(),
                lora_slot: req.lora_slot,
                lora_scale: req.lora_scale,
                span_lora_slot: req.span_lora_slot,
                span_lora_scale: req.span_lora_scale,
                steer_profile: req.steer_profile,
                router_profile: req.router_profile,
                untrusted_spans: &req.untrusted_spans,
                untrusted_image_indices: &req.untrusted_image_indices,
            },
        ) {
            Ok(b) => b,
            Err(err) => return map_overlay_error(err),
        };
    if let Err(err) =
        super::overlays::validate_untrusted_spans_within(&canonical_spans, req.token_ids.len())
    {
        return map_overlay_error(err);
    }

    let salt = state.observatory.next_ephemeral_salt(state.run, "nll");
    let mut prompt = build_observatory_prompt(
        model_cfg,
        req.token_ids,
        core_params,
        overlay_digest,
        overlay_lease,
        greedy_sampling(model_cfg),
        0,
        true,
        false,
        PrefixCacheWritePolicy::NoStore,
        Some(salt),
        true,
        Vec::new(),
        false,
        Vec::new(),
        Vec::new(),
        None,
    );
    prompt.untrusted_spans = canonical_spans;
    let (_, chunks, _, _) = match run_prompt_to_completion(&runtime, prompt).await {
        Ok(res) => res,
        Err(err) => return map_overlay_error(err),
    };

    let mut nll_sum = 0.0_f64;
    let mut scored_tokens = 0usize;
    for (chunk_start, values) in chunks {
        for (offset, maybe_val) in values.into_iter().enumerate() {
            let pos = chunk_start + offset;
            if pos >= start_pos
                && let Some(val) = maybe_val
            {
                let lp = match sanitize_target_logprob(val.value.logprob) {
                    Ok(lp) => lp,
                    Err(msg) => return admin_error(StatusCode::INTERNAL_SERVER_ERROR, msg),
                };
                nll_sum -= lp;
                scored_tokens += 1;
            }
        }
    }
    if scored_tokens == 0 {
        return admin_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "nll scored zero prompt tokens",
        );
    }
    Json(json!({
        "nll": nll_sum / (scored_tokens as f64),
        "scored_tokens": scored_tokens,
    }))
    .into_response()
}

// ---------------------------------------------------------------------------
// 11. POST /admin/observatory/branch_steer
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BranchSteerPin {
    #[serde(default)]
    kind: Option<String>,
    #[serde(default)]
    layer: Option<usize>,
    #[serde(default)]
    layer_start: Option<usize>,
    #[serde(default)]
    layer_end: Option<usize>,
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    stream: Option<usize>,
    #[serde(default)]
    stream_mask: Option<u32>,
    #[serde(default)]
    positive_only: bool,
    #[serde(default)]
    untrusted_only: bool,
    #[serde(default)]
    trusted_only: bool,
    #[serde(default)]
    betas: Option<Vec<f32>>,
    #[serde(default)]
    direction: Option<Vec<f32>>,
    #[serde(default)]
    vector: Option<Vec<f32>>,
    #[serde(default)]
    streams: Option<Vec<Vec<f32>>>,
    #[serde(default = "default_one_f32")]
    scale: f32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BranchSteerRequest {
    prefix_ids: Vec<u32>,
    #[serde(default)]
    pins: Vec<BranchSteerPin>,
    #[serde(default = "default_branch_mode")]
    mode: String,
    #[serde(default = "default_branch_max_tokens")]
    max_tokens: u32,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<i32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    steering_scale: Option<f32>,
    #[serde(default)]
    core_parameters: Option<std::collections::BTreeMap<String, f32>>,
    #[serde(default)]
    lora_slot: Option<i32>,
    #[serde(default)]
    lora_scale: Option<f32>,
    #[serde(default)]
    span_lora_slot: Option<i32>,
    #[serde(default)]
    span_lora_scale: Option<f32>,
    #[serde(default)]
    steer_profile: Option<i32>,
    #[serde(default)]
    router_profile: Option<i32>,
    #[serde(default)]
    untrusted_spans: Vec<[u32; 2]>,
    #[serde(default)]
    untrusted_image_indices: Vec<usize>,
    #[serde(default)]
    capture_taps: bool,
}

fn default_branch_mode() -> String {
    "sustained".to_owned()
}

fn default_branch_max_tokens() -> u32 {
    256
}

#[inline]
fn all_streams_mask(num_streams: usize) -> u32 {
    let clamped = num_streams.min(32);
    if clamped == 0 {
        0
    } else {
        u32::MAX >> (32 - clamped)
    }
}

fn merge_branch_pins(
    base: &SteeringRequest,
    pins: Vec<BranchSteerPin>,
    num_layers: usize,
    num_streams: usize,
) -> Result<SteeringRequest> {
    let mut merged = base.clone();
    merged.clear = false;
    for (idx, pin) in pins.into_iter().enumerate() {
        let is_ablate = pin.kind.as_deref() == Some("ablate") || pin.betas.is_some();
        if is_ablate {
            let direction = pin
                .direction
                .or(pin.vector)
                .ok_or_else(|| {
                    Error::admission(
                        AdmissionError::Invalid,
                        format!("branch_steer pin[{idx}] ablation requires direction or vector"),
                    )
                })?;
            let l_start = pin.layer_start.or(pin.layer).unwrap_or(0);
            let l_end = pin
                .layer_end
                .or(pin.layer)
                .unwrap_or_else(|| num_layers.saturating_sub(1));
            let betas = pin.betas.unwrap_or_else(|| vec![pin.scale; num_streams]);
            let stream_mask = pin.stream_mask.unwrap_or_else(|| all_streams_mask(num_streams));
            merged.ablations.push(AblationInput {
                direction,
                layer_start: l_start,
                layer_end: l_end,
                stream_mask,
                positive_only: pin.positive_only,
                untrusted_only: pin.untrusted_only,
                trusted_only: pin.trusted_only,
                betas,
            });
        } else {
            let mode = pin.mode.unwrap_or_else(|| "plain".to_owned());
            let l_start = pin.layer_start.or(pin.layer).ok_or_else(|| {
                Error::admission(
                    AdmissionError::Invalid,
                    format!("branch_steer pin[{idx}] requires layer or layer_start"),
                )
            })?;
            let l_end = pin.layer_end.unwrap_or(l_start);
            if l_end < l_start || l_end >= num_layers {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    format!(
                        "branch_steer pin[{idx}] layer range [{l_start}..={l_end}] out of bounds for num_layers {num_layers}"
                    ),
                ));
            }
            let vector = pin.vector.or(pin.direction);
            for layer in l_start..=l_end {
                merged.additives.push(AdditiveInput {
                    layer,
                    mode: mode.clone(),
                    stream: pin.stream,
                    vector: vector.clone(),
                    streams: pin.streams.clone(),
                    scale: pin.scale,
                    untrusted_only: pin.untrusted_only,
                });
            }
        }
    }
    Ok(merged)
}

fn split_reasoning_and_text(
    frontend: &crate::frontend::Frontend,
    token_ids: &[u32],
    think_start_id: Option<u32>,
    think_end_id: Option<u32>,
    start_in_thinking: bool,
) -> Result<(String, String)> {
    let mut reasoning_ids = Vec::new();
    let mut text_ids = Vec::new();
    let mut in_think = start_in_thinking;
    for &id in token_ids {
        if think_start_id == Some(id) {
            in_think = true;
            continue;
        }
        if think_end_id == Some(id) {
            in_think = false;
            continue;
        }
        if in_think {
            reasoning_ids.push(id);
        } else {
            text_ids.push(id);
        }
    }
    let reasoning = if reasoning_ids.is_empty() {
        String::new()
    } else {
        frontend.decode(&reasoning_ids, true)?
    };
    let text = if text_ids.is_empty() {
        String::new()
    } else {
        frontend.decode(&text_ids, true)?
    };
    Ok((reasoning, text))
}

async fn post_branch_steer(State(state): State<Arc<HttpState>>, body: Bytes) -> Response {
    state.touch_activity();
    let _activity_guard = super::ActivityTouchGuard(Arc::clone(&state));
    let runtime = match state.overlay_runtime() {
        Ok(rt) => Arc::clone(rt),
        Err(err) => return map_overlay_error(err),
    };
    let req: BranchSteerRequest = match parse_admin_json(&body, "branch_steer payload") {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    if !matches!(req.mode.as_str(), "sustained" | "impulse") {
        return admin_error(
            StatusCode::BAD_REQUEST,
            format!(
                "unsupported branch_steer mode {:?}; expected sustained or impulse",
                req.mode
            ),
        );
    }
    let Some(steer_geom) = state.overlays.steering_geometry().cloned() else {
        return feature_unavailable(
            "dynamic steering buffers (obs_steer_*) are not exported in this model core",
        );
    };
    let geom = state.observatory.geometry();
    if req.capture_taps && geom.tap.is_none() {
        return feature_unavailable(
            "capture_taps requires exported obs_tap_* buffers in this model core",
        );
    }
    let model_cfg = runtime.config();
    if let Err(err) = validate_token_ids(
        &req.prefix_ids,
        model_cfg.contract.vocabulary,
        model_cfg.limits.max_sequence_tokens,
    ) {
        return map_overlay_error(err);
    }
    if req.max_tokens == 0 {
        return admin_error(StatusCode::BAD_REQUEST, "branch_steer max_tokens must be >= 1");
    }

    let mut sampling = model_cfg.sampling_defaults.clone();
    if let Some(t) = req.temperature {
        sampling.temperature = t;
    }
    if let Some(p) = req.top_p {
        sampling.top_p = p;
    }
    if let Some(k) = req.top_k {
        sampling.top_k = k;
    }
    if let Some(seed) = req.seed {
        sampling.seed = seed;
    }
    if let Err(err) = sampling.validate() {
        return map_overlay_error(err.admission_context(AdmissionError::Invalid));
    }

    let target_profile = match req.steer_profile {
        Some(p) if p < 0 => {
            return admin_error(
                StatusCode::BAD_REQUEST,
                "branch_steer steer_profile must be >= 0",
            );
        }
        Some(p) if (p as usize) >= steer_geom.num_profiles => {
            return admin_error(
                StatusCode::BAD_REQUEST,
                format!(
                    "branch_steer steer_profile {p} exceeds exported num_profiles {}",
                    steer_geom.num_profiles
                ),
            );
        }
        Some(p) => p as usize,
        None => 0,
    };

    let probe_lock = Arc::clone(&state.observatory.probe_mu).lock_owned().await;
    let steer_lock = Arc::clone(state.overlays.mutation_lock()).lock_owned().await;

    let mut base_spec = state.overlays.snapshot_steering_profile(target_profile);
    base_spec.profile = Some(target_profile);
    let mut branch_spec = match merge_branch_pins(
        &base_spec,
        req.pins,
        steer_geom.num_layers,
        steer_geom.num_streams,
    ) {
        Ok(s) => s,
        Err(err) => return map_overlay_error(err),
    };
    branch_spec.profile = Some(target_profile);
    let base_uploads = match state.overlays.pack_steering_spec_uploads(base_spec) {
        Ok(u) => u,
        Err(err) => return map_overlay_error(err),
    };
    let branch_uploads = match state.overlays.pack_steering_spec_uploads(branch_spec) {
        Ok(u) => u,
        Err(err) => return map_overlay_error(err),
    };

    let (core_params, overlay_digest, overlay_lease, canonical_spans) =
        match resolve_obs_core_parameters(
            &state,
            model_cfg,
            ObsOverlayOverrides {
                model: req.model.as_deref(),
                steering_scale: req.steering_scale,
                core_parameters: req.core_parameters.as_ref(),
                lora_slot: req.lora_slot,
                lora_scale: req.lora_scale,
                span_lora_slot: req.span_lora_slot,
                span_lora_scale: req.span_lora_scale,
                steer_profile: req.steer_profile,
                router_profile: req.router_profile,
                untrusted_spans: &req.untrusted_spans,
                untrusted_image_indices: &req.untrusted_image_indices,
            },
        ) {
            Ok(b) => b,
            Err(err) => return map_overlay_error(err),
        };
    if let Err(err) =
        super::overlays::validate_untrusted_spans_within(&canonical_spans, req.prefix_ids.len())
    {
        return map_overlay_error(err);
    }

    let branch_pos = req.prefix_ids.len();
    let branch_salt = state.observatory.next_ephemeral_salt(state.run, "branch");

    // Step 1 (causal prefix anchor under `base_spec`): anchor `[0..N-1]` before arming temporary
    // branch pins so prefix tokens `[0..N-2]` are never perturbed by `branch_spec`, and `p1`
    // prefills only the final token `N-1` (always non-row-sharded).
    if branch_pos > 1 {
        let mut anchor_prompt = build_observatory_prompt(
            model_cfg,
            req.prefix_ids[..branch_pos - 1].to_vec(),
            core_params.clone(),
            overlay_digest,
            overlay_lease.clone(),
            greedy_sampling(model_cfg),
            0,
            false,
            false,
            PrefixCacheWritePolicy::Default,
            Some(branch_salt.clone()),
            true,
            Vec::new(),
            false,
            Vec::new(),
            Vec::new(),
            None,
        );
        anchor_prompt.untrusted_spans = canonical_spans.clone();
        anchor_prompt.observatory_flags = ObservatoryPromptFlags {
            disable_speculation: false,
            exclusive_steering: false,
            suppress_tap_hub_prefill: true,
            suppress_tap_hub_idle: true,
            capture_prompt_endpoint: true,
        };
        let mut anchor_gen = match runtime.prefill_anchor(anchor_prompt) {
            Ok(g) => g,
            Err(err) => return map_overlay_error(err),
        };
        while let Some(ev) = anchor_gen.events.recv().await {
            match ev {
                GenerationEvent::Finished { .. } => break,
                GenerationEvent::AdmissionRejected(err) | GenerationEvent::Error(err) => {
                    return map_overlay_error(err);
                }
                _ => {}
            }
        }
    }

    let tap_sub = if req.capture_taps {
        match state
            .observatory
            .tap_hub()
            .subscribe(Arc::clone(&runtime))
            .await
        {
            Ok(sub) => Some(sub),
            Err(err) => return map_overlay_error(err),
        }
    } else {
        None
    };
    let recorder: Option<Arc<Mutex<Vec<u8>>>> =
        req.capture_taps.then(|| Arc::new(Mutex::new(Vec::new())));

    // Step 2: arm exclusive steering directly on `obs_steer_*` without mutating
    // `OverlayManager.live.dynamic_steering_digest`.
    let restore_guard = ProbeResetGuard::with_exclusive_steering(
        Arc::clone(&runtime),
        false,
        false,
        Some(base_uploads),
        probe_lock,
        steer_lock,
    );
    {
        let rt_apply = Arc::clone(&runtime);
        if let Err(err) =
            tokio::task::spawn_blocking(move || rt_apply.arm_exclusive_steering(branch_uploads))
                .await
                .map_err(|e| Error::from(format!("branch_steer arm task failed: {e}")))
                .and_then(|r| r)
        {
            drop(tap_sub);
            let _ = restore_guard.reset_now().await;
            return map_overlay_error(err);
        }
    }

    let mut generated_tokens: Vec<u32> = if req.mode == "impulse" {
        let p1_boundaries = if branch_pos > 1 {
            vec![branch_pos - 1]
        } else {
            Vec::new()
        };
        let p2_boundaries = if branch_pos > 1 {
            vec![branch_pos - 1, branch_pos]
        } else {
            vec![branch_pos]
        };
        let mut p1 = build_observatory_prompt(
            model_cfg,
            req.prefix_ids.clone(),
            core_params.clone(),
            overlay_digest,
            overlay_lease.clone(),
            sampling.clone(),
            1,
            false,
            false,
            PrefixCacheWritePolicy::Default,
            Some(branch_salt.clone()),
            false,
            Vec::new(),
            false,
            Vec::new(),
            p1_boundaries,
            recorder.clone(),
        );
        p1.untrusted_spans = canonical_spans.clone();
        p1.observatory_flags = ObservatoryPromptFlags {
            disable_speculation: req.capture_taps,
            exclusive_steering: true,
            suppress_tap_hub_prefill: true,
            suppress_tap_hub_idle: req.max_tokens > 1,
            capture_prompt_endpoint: true,
        };
        let first_tokens = match run_prompt_to_completion(&runtime, p1).await {
            Ok((toks, _, _, _)) => toks,
            Err(err) => {
                drop(tap_sub);
                let _ = restore_guard.reset_now().await;
                return map_overlay_error(err);
            }
        };
        // Disarm exclusive steering and restore base `obs_steer_*` before decoding remaining tokens.
        if let Err(err) = restore_guard.reset_now().await {
            drop(tap_sub);
            return map_overlay_error(err);
        }
        let hit_eos = first_tokens
            .last()
            .is_some_and(|t| model_cfg.eos_token_ids.contains(t));
        if first_tokens.is_empty() || hit_eos || req.max_tokens <= 1 {
            first_tokens
        } else {
            let mut cont_ids = req.prefix_ids.clone();
            cont_ids.extend_from_slice(&first_tokens);
            let mut p2 = build_observatory_prompt(
                model_cfg,
                cont_ids,
                core_params,
                overlay_digest,
                overlay_lease,
                sampling,
                req.max_tokens - 1,
                false,
                false,
                PrefixCacheWritePolicy::NoStore,
                Some(branch_salt),
                false,
                Vec::new(),
                false,
                Vec::new(),
                p2_boundaries,
                recorder.clone(),
            );
            p2.untrusted_spans = canonical_spans.clone();
            p2.observatory_flags = ObservatoryPromptFlags {
                disable_speculation: req.capture_taps,
                exclusive_steering: false,
                suppress_tap_hub_prefill: true,
                suppress_tap_hub_idle: false,
                capture_prompt_endpoint: false,
            };
            match run_prompt_to_completion(&runtime, p2).await {
                Ok((mut rest, _, _, _)) => {
                    let mut all = first_tokens;
                    all.append(&mut rest);
                    all
                }
                Err(err) => {
                    drop(tap_sub);
                    return map_overlay_error(err);
                }
            }
        }
    } else {
        let boundaries = if branch_pos > 1 {
            vec![branch_pos - 1]
        } else {
            Vec::new()
        };
        let mut p = build_observatory_prompt(
            model_cfg,
            req.prefix_ids.clone(),
            core_params,
            overlay_digest,
            overlay_lease,
            sampling,
            req.max_tokens,
            false,
            false,
            PrefixCacheWritePolicy::NoStore,
            Some(branch_salt),
            false,
            Vec::new(),
            false,
            Vec::new(),
            boundaries,
            recorder.clone(),
        );
        p.untrusted_spans = canonical_spans;
        p.observatory_flags = ObservatoryPromptFlags {
            disable_speculation: req.capture_taps,
            exclusive_steering: true,
            suppress_tap_hub_prefill: true,
            suppress_tap_hub_idle: false,
            capture_prompt_endpoint: false,
        };
        let res = run_prompt_to_completion(&runtime, p).await;
        if let Err(err) = restore_guard.reset_now().await {
            drop(tap_sub);
            return map_overlay_error(err);
        }
        match res {
            Ok((toks, _, _, _)) => toks,
            Err(err) => {
                drop(tap_sub);
                return map_overlay_error(err);
            }
        }
    };
    drop(tap_sub);

    while generated_tokens
        .last()
        .is_some_and(|id| model_cfg.eos_token_ids.contains(id))
    {
        generated_tokens.pop();
    }

    let (think_start, think_end) = resolve_think_token_ids(&state.frontend, model_cfg);
    let start_in_thinking = compute_in_thinking(&req.prefix_ids, think_start, think_end);
    let frontend = Arc::clone(&state.frontend);
    let ids_for_decode = generated_tokens.clone();
    let (reasoning, text) = match tokio::task::spawn_blocking(move || {
        split_reasoning_and_text(
            &frontend,
            &ids_for_decode,
            think_start,
            think_end,
            start_in_thinking,
        )
    })
    .await
    {
        Ok(Ok(pair)) => pair,
        Ok(Err(err)) => return map_overlay_error(err),
        Err(err) => {
            return admin_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("branch_steer decode failed: {err}"),
            );
        }
    };

    let row_bytes = geom.tap.as_ref().map_or(0, TapBufferGeometry::row_bytes);
    let taps_b64 = recorder.map(|rec| {
        let mut bytes = rec.lock().unwrap_or_else(|e| e.into_inner());
        let expected_len = generated_tokens.len().saturating_mul(row_bytes);
        if bytes.len() > expected_len {
            bytes.truncate(expected_len);
        }
        base64::engine::general_purpose::STANDARD.encode(&*bytes)
    });
    let num_taps = geom.tap.as_ref().map_or(0, |t| t.num_taps);
    let hidden_dim = geom
        .hidden_dim()
        .unwrap_or(steer_geom.hidden_size);

    Json(json!({
        "branch_pos": branch_pos,
        "token_ids": generated_tokens,
        "text": text,
        "reasoning": reasoning,
        "num_taps": num_taps,
        "hidden_dim": hidden_dim,
        "taps_b64": taps_b64,
    }))
    .into_response()
}

// ---------------------------------------------------------------------------
// 12. GET /admin/observatory/taps/stream
// ---------------------------------------------------------------------------

async fn get_taps_stream(State(state): State<Arc<HttpState>>) -> Response {
    state.touch_activity();
    let runtime = match state.overlay_runtime() {
        Ok(rt) => Arc::clone(rt),
        Err(err) => return map_overlay_error(err),
    };
    if state.observatory.geometry().tap.is_none() {
        return feature_unavailable(
            "live tap buffers (obs_tap_*) are not exported in this model core",
        );
    }
    let sub = match state
        .observatory
        .tap_hub()
        .subscribe(Arc::clone(&runtime))
        .await
    {
        Ok(s) => s,
        Err(err) => return map_overlay_error(err),
    };
    let stream_state = Arc::clone(&state);
    let stream = async_stream::stream! {
        let _activity_guard = super::ActivityTouchGuard(Arc::clone(&stream_state));
        let mut sub = sub;
        let keepalive = Bytes::from_static(&[0u8; 4]);
        loop {
            match tokio::time::timeout(std::time::Duration::from_secs(2), sub.recv()).await {
                Ok(Ok(frame)) => {
                    stream_state.touch_activity();
                    yield Ok::<Bytes, std::io::Error>(Bytes::copy_from_slice(&frame));
                }
                Ok(Err(broadcast::error::RecvError::Lagged(_))) => continue,
                Ok(Err(broadcast::error::RecvError::Closed)) => break,
                Err(_) => {
                    // Emit 4-byte zero-length keepalive while idle so half-open SSH tunnels
                    // and proxies surface peer disconnects and release obs_tap_enable -> 0.
                    yield Ok::<Bytes, std::io::Error>(keepalive.clone());
                }
            }
        }
    };
    let mut resp = Response::new(Body::from_stream(stream));
    *resp.status_mut() = StatusCode::OK;
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/octet-stream"),
    );
    resp.headers_mut().insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("no-cache"),
    );
    resp
}

// ---------------------------------------------------------------------------
// Shared overlay arm overrides & ScoredPrefill helper for Wave 2A endpoints
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct OverlayArmOverrides {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    steering_scale: Option<f32>,
    #[serde(default)]
    core_parameters: Option<BTreeMap<String, f32>>,
    #[serde(default)]
    lora_slot: Option<i32>,
    #[serde(default)]
    lora_scale: Option<f32>,
    #[serde(default)]
    span_lora_slot: Option<i32>,
    #[serde(default)]
    span_lora_scale: Option<f32>,
    #[serde(default)]
    steer_profile: Option<i32>,
    #[serde(default)]
    router_profile: Option<i32>,
    #[serde(default)]
    untrusted_spans: Vec<[u32; 2]>,
    #[serde(default)]
    untrusted_image_indices: Vec<usize>,
}

impl OverlayArmOverrides {
    fn as_obs_overrides(&self) -> ObsOverlayOverrides<'_> {
        ObsOverlayOverrides {
            model: self.model.as_deref(),
            steering_scale: self.steering_scale,
            core_parameters: self.core_parameters.as_ref(),
            lora_slot: self.lora_slot,
            lora_scale: self.lora_scale,
            span_lora_slot: self.span_lora_slot,
            span_lora_scale: self.span_lora_scale,
            steer_profile: self.steer_profile,
            router_profile: self.router_profile,
            untrusted_spans: &self.untrusted_spans,
            untrusted_image_indices: &self.untrusted_image_indices,
        }
    }
}

struct ResolvedArm {
    core_params: CoreParameters,
    overlay_digest: OverlayDigest,
    overlay_lease: Option<Arc<OverlaySlotLease>>,
    canonical_spans: Vec<[u32; 2]>,
}

fn resolve_overlay_arm(
    state: &HttpState,
    model_cfg: &ModelConfig,
    overrides: ObsOverlayOverrides<'_>,
    min_tokens: usize,
) -> Result<ResolvedArm> {
    let (core_params, overlay_digest, overlay_lease, canonical_spans) =
        resolve_obs_core_parameters(state, model_cfg, overrides)?;
    super::overlays::validate_untrusted_spans_within(&canonical_spans, min_tokens)?;
    Ok(ResolvedArm {
        core_params,
        overlay_digest,
        overlay_lease,
        canonical_spans,
    })
}

async fn run_scored_prefill_logprobs(
    state: &HttpState,
    runtime: &Arc<ModelRuntime>,
    token_ids: Vec<u32>,
    arm: &ResolvedArm,
    tag: &str,
    exclusive_probe: bool,
    exclusive_steering: bool,
) -> Result<BTreeMap<usize, crate::execution::PromptLogprobs>> {
    let model_cfg = runtime.config();
    let salt = state.observatory.next_ephemeral_salt(state.run, tag);
    let mut prompt = build_observatory_prompt(
        model_cfg,
        token_ids,
        arm.core_params.clone(),
        arm.overlay_digest,
        arm.overlay_lease.clone(),
        greedy_sampling(model_cfg),
        0,
        true,
        exclusive_probe,
        PrefixCacheWritePolicy::NoStore,
        Some(salt),
        true,
        Vec::new(),
        false,
        Vec::new(),
        Vec::new(),
        None,
    );
    prompt.untrusted_spans = arm.canonical_spans.clone();
    if exclusive_steering {
        prompt.observatory_flags.exclusive_steering = true;
    }
    let (_, chunks, _, _) = run_prompt_to_completion(runtime, prompt).await?;
    let mut by_pos = BTreeMap::new();
    for (chunk_start, values) in chunks {
        for (offset, maybe_val) in values.into_iter().enumerate() {
            if let Some(val) = maybe_val {
                by_pos.insert(chunk_start + offset, val);
            }
        }
    }
    Ok(by_pos)
}

fn mean_nll_from_logprobs(
    by_pos: &BTreeMap<usize, crate::execution::PromptLogprobs>,
    start_pos: usize,
) -> std::result::Result<(f64, usize), String> {
    let mut nll_sum = 0.0_f64;
    let mut scored = 0usize;
    for (&pos, val) in by_pos {
        if pos >= start_pos {
            nll_sum -= sanitize_target_logprob(val.value.logprob)?;
            scored += 1;
        }
    }
    if scored == 0 {
        return Err("scored zero prompt tokens".to_owned());
    }
    Ok((nll_sum / (scored as f64), scored))
}

fn default_top_k() -> usize {
    MAX_TEACHER_FORCED_TOP_K
}

fn default_worst_k() -> usize {
    20
}

fn default_knockout_n_random() -> usize {
    8
}

fn default_knockout_seed() -> u64 {
    42
}

// ---------------------------------------------------------------------------
// 13. POST /admin/observatory/teacher_forced_eval
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TeacherForcedEvalRequest {
    token_ids: Vec<u32>,
    #[serde(default = "default_one_usize")]
    start_pos: usize,
    #[serde(default)]
    score_ranges: Option<Vec<[usize; 2]>>,
    #[serde(default = "default_top_k")]
    top_k: usize,
    #[serde(default = "default_true")]
    include_per_token: bool,
    #[serde(default = "default_worst_k")]
    worst_k: usize,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    steering_scale: Option<f32>,
    #[serde(default)]
    core_parameters: Option<BTreeMap<String, f32>>,
    #[serde(default)]
    lora_slot: Option<i32>,
    #[serde(default)]
    lora_scale: Option<f32>,
    #[serde(default)]
    span_lora_slot: Option<i32>,
    #[serde(default)]
    span_lora_scale: Option<f32>,
    #[serde(default)]
    steer_profile: Option<i32>,
    #[serde(default)]
    router_profile: Option<i32>,
    #[serde(default)]
    untrusted_spans: Vec<[u32; 2]>,
    #[serde(default)]
    untrusted_image_indices: Vec<usize>,
    #[serde(default)]
    compare_arm: Option<OverlayArmOverrides>,
}

async fn post_teacher_forced_eval(State(state): State<Arc<HttpState>>, body: Bytes) -> Response {
    state.touch_activity();
    let _activity_guard = super::ActivityTouchGuard(Arc::clone(&state));
    let runtime = match state.overlay_runtime() {
        Ok(rt) => Arc::clone(rt),
        Err(err) => return map_overlay_error(err),
    };
    if !state.observatory.geometry().scored_prefill_enabled {
        return feature_unavailable("ScoredPrefill graphs are not exported in this model core");
    }
    let req: TeacherForcedEvalRequest =
        match parse_admin_json(&body, "teacher_forced_eval payload") {
            Ok(r) => r,
            Err(resp) => return resp,
        };
    let model_cfg = runtime.config();
    if let Err(err) = validate_token_ids(
        &req.token_ids,
        model_cfg.contract.vocabulary,
        model_cfg.limits.max_sequence_tokens,
    ) {
        return map_overlay_error(err);
    }
    let positions = match resolve_score_positions(
        req.token_ids.len(),
        req.start_pos,
        req.score_ranges.as_deref(),
    ) {
        Ok(p) => p,
        Err(msg) => return admin_error(StatusCode::BAD_REQUEST, msg),
    };
    let top_k = req.top_k.clamp(1, MAX_TEACHER_FORCED_TOP_K);
    let worst_k = req.worst_k.min(MAX_TEACHER_FORCED_WORST_K);

    let base_arm = match resolve_overlay_arm(
        &state,
        model_cfg,
        ObsOverlayOverrides {
            model: req.model.as_deref(),
            steering_scale: req.steering_scale,
            core_parameters: req.core_parameters.as_ref(),
            lora_slot: req.lora_slot,
            lora_scale: req.lora_scale,
            span_lora_slot: req.span_lora_slot,
            span_lora_scale: req.span_lora_scale,
            steer_profile: req.steer_profile,
            router_profile: req.router_profile,
            untrusted_spans: &req.untrusted_spans,
            untrusted_image_indices: &req.untrusted_image_indices,
        },
        req.token_ids.len(),
    ) {
        Ok(arm) => arm,
        Err(err) => return map_overlay_error(err),
    };
    let cand_arm = match req.compare_arm.as_ref() {
        Some(cmp) => match resolve_overlay_arm(
            &state,
            model_cfg,
            cmp.as_obs_overrides(),
            req.token_ids.len(),
        ) {
            Ok(arm) => Some(arm),
            Err(err) => return map_overlay_error(err),
        },
        None => None,
    };

    let base_by_pos = match run_scored_prefill_logprobs(
        &state,
        &runtime,
        req.token_ids.clone(),
        &base_arm,
        "tfeval-base",
        false,
        false,
    )
    .await
    {
        Ok(m) => m,
        Err(err) => return map_overlay_error(err),
    };

    let cand_by_pos = match cand_arm.as_ref() {
        Some(arm) => match run_scored_prefill_logprobs(
            &state,
            &runtime,
            req.token_ids,
            arm,
            "tfeval-cand",
            false,
            false,
        )
        .await
        {
            Ok(m) => Some(m),
            Err(err) => return map_overlay_error(err),
        },
        None => None,
    };

    let frontend = Arc::clone(&state.frontend);
    let include_per_token = req.include_per_token;
    match tokio::task::spawn_blocking(move || {
        let mut decoded = std::collections::HashMap::<u32, String>::new();
        evaluate_teacher_forced(
            &positions,
            &base_by_pos,
            cand_by_pos.as_ref(),
            top_k,
            include_per_token,
            worst_k,
            |tok_id| {
                decoded
                    .entry(tok_id)
                    .or_insert_with(|| {
                        frontend
                            .decode(&[tok_id], false)
                            .unwrap_or_else(|_| tok_id.to_string())
                    })
                    .clone()
            },
        )
    })
    .await
    {
        Ok(Ok(summary)) => Json(summary).into_response(),
        Ok(Err(msg)) => admin_error(StatusCode::INTERNAL_SERVER_ERROR, msg),
        Err(err) => admin_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("teacher_forced_eval reduction task failed: {err}"),
        ),
    }
}

// ---------------------------------------------------------------------------
// 14. POST /admin/observatory/layer_stats
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LayerStatsRequest {
    #[serde(default)]
    prompts: Option<Vec<String>>,
    #[serde(default)]
    token_id_lists: Option<Vec<Vec<u32>>>,
    #[serde(default)]
    token_ids: Option<Vec<u32>>,
    #[serde(default)]
    layers: Vec<usize>,
    #[serde(default = "default_readout")]
    readout: String,
    #[serde(default)]
    pos_start: usize,
    #[serde(default)]
    suppress_steering: bool,
    #[serde(default)]
    covariance_layers: Vec<usize>,
    #[serde(default)]
    covariance_proj: Option<Vec<Vec<f32>>>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    steering_scale: Option<f32>,
    #[serde(default)]
    core_parameters: Option<BTreeMap<String, f32>>,
    #[serde(default)]
    lora_slot: Option<i32>,
    #[serde(default)]
    lora_scale: Option<f32>,
    #[serde(default)]
    span_lora_slot: Option<i32>,
    #[serde(default)]
    span_lora_scale: Option<f32>,
    #[serde(default)]
    steer_profile: Option<i32>,
    #[serde(default)]
    router_profile: Option<i32>,
    #[serde(default)]
    untrusted_spans: Vec<[u32; 2]>,
    #[serde(default)]
    untrusted_image_indices: Vec<usize>,
    #[serde(default)]
    compare_arm: Option<OverlayArmOverrides>,
}

async fn read_probe_window_layers_f32(
    runtime: &Arc<ModelRuntime>,
    effective_layers: &[usize],
    readout: ReadoutKind,
    num_layers: usize,
    layer_stride_bytes: usize,
    win_len: usize,
    hidden_dim: usize,
) -> Result<Vec<Vec<f32>>> {
    let read_bytes = win_len * hidden_dim * 2;
    let mut out = Vec::with_capacity(effective_layers.len());
    for &l in effective_layers {
        let (buf_name, offset) = if readout == ReadoutKind::Final && l == num_layers - 1 {
            ("obs_probe_final".to_owned(), 0usize)
        } else {
            ("obs_probe_layers".to_owned(), l * layer_stride_bytes)
        };
        let rt_read = Arc::clone(runtime);
        let raw_bf16 = tokio::task::spawn_blocking(move || {
            rt_read.read_rank0_buffer(buf_name, offset, read_bytes)
        })
        .await
        .map_err(|e| Error::from(format!("layer_stats readback task failed: {e}")))??;
        let mut floats = Vec::with_capacity(win_len * hidden_dim);
        for chunk in raw_bf16.chunks_exact(2) {
            floats.push(bf16_le_to_f32(chunk[0], chunk[1]));
        }
        out.push(floats);
    }
    Ok(out)
}

async fn post_layer_stats(State(state): State<Arc<HttpState>>, body: Bytes) -> Response {
    state.touch_activity();
    let _activity_guard = super::ActivityTouchGuard(Arc::clone(&state));
    let runtime = match state.overlay_runtime() {
        Ok(rt) => Arc::clone(rt),
        Err(err) => return map_overlay_error(err),
    };
    let geom = state.observatory.geometry();
    let Some(probe_geom) = geom.probe.clone() else {
        return feature_unavailable(
            "observatory probe buffers (obs_probe_*) are not exported in this model core",
        );
    };
    if !geom.scored_prefill_enabled {
        return feature_unavailable("ScoredPrefill graphs are not exported in this model core");
    }

    let req: LayerStatsRequest = match parse_admin_json(&body, "layer_stats payload") {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    let readout = match ReadoutKind::parse(&req.readout) {
        Ok(r) => r,
        Err(err) => return map_overlay_error(err),
    };
    if req.suppress_steering && geom.patch.is_none() {
        return feature_unavailable(
            "suppress_steering requires exported obs_patch_* buffers in this model core",
        );
    }

    let hidden_dim = probe_geom.hidden_dim;
    let probe_max = probe_geom.probe_max_tokens;
    for &l in req.layers.iter().chain(req.covariance_layers.iter()) {
        if l >= probe_geom.num_layers {
            return admin_error(
                StatusCode::BAD_REQUEST,
                format!(
                    "layer_stats layer {l} exceeds exported num_layers {}",
                    probe_geom.num_layers
                ),
            );
        }
    }

    let (cov_proj_flat, cov_proj_k): (Option<Vec<f32>>, Option<usize>) =
        match req.covariance_proj.as_ref() {
            None => (None, None),
            Some(rows) => {
                if rows.is_empty() || rows.len() > MAX_COVARIANCE_PROJ_K {
                    return admin_error(
                        StatusCode::BAD_REQUEST,
                        format!(
                            "covariance_proj row count {} must be in 1..={MAX_COVARIANCE_PROJ_K}",
                            rows.len()
                        ),
                    );
                }
                let mut flat = Vec::with_capacity(rows.len() * hidden_dim);
                for (r_idx, row) in rows.iter().enumerate() {
                    if row.len() != hidden_dim {
                        return admin_error(
                            StatusCode::BAD_REQUEST,
                            format!(
                                "covariance_proj[{r_idx}] length {} does not match hidden_dim {hidden_dim}",
                                row.len()
                            ),
                        );
                    }
                    if row.iter().any(|v| !v.is_finite()) {
                        return admin_error(
                            StatusCode::BAD_REQUEST,
                            format!("covariance_proj[{r_idx}] contains non-finite value"),
                        );
                    }
                    flat.extend_from_slice(row);
                }
                (Some(flat), Some(rows.len()))
            }
        };

    let input_variants = usize::from(req.prompts.is_some())
        + usize::from(req.token_id_lists.is_some())
        + usize::from(req.token_ids.is_some());
    if input_variants != 1 {
        return admin_error(
            StatusCode::BAD_REQUEST,
            "layer_stats requires exactly one of `prompts`, `token_id_lists`, or `token_ids`",
        );
    }
    let token_lists: Vec<Vec<u32>> = if let Some(prompts) = req.prompts {
        if prompts.is_empty() {
            return admin_error(StatusCode::BAD_REQUEST, "prompts must be non-empty");
        }
        let frontend = Arc::clone(&state.frontend);
        match tokio::task::spawn_blocking(move || {
            prompts
                .into_iter()
                .map(|p| frontend.encode(&p, true))
                .collect::<Result<Vec<_>>>()
        })
        .await
        {
            Ok(Ok(lists)) => lists,
            Ok(Err(err)) => return map_overlay_error(err),
            Err(err) => {
                return admin_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("layer_stats tokenize task failed: {err}"),
                );
            }
        }
    } else if let Some(lists) = req.token_id_lists {
        if lists.is_empty() {
            return admin_error(StatusCode::BAD_REQUEST, "token_id_lists must be non-empty");
        }
        lists
    } else {
        vec![req.token_ids.unwrap()]
    };

    let model_cfg = runtime.config();
    for (idx, list) in token_lists.iter().enumerate() {
        if let Err(err) = validate_token_ids(
            list,
            model_cfg.contract.vocabulary,
            model_cfg.limits.max_sequence_tokens,
        ) {
            return admin_error(StatusCode::BAD_REQUEST, format!("prompt[{idx}]: {err}"));
        }
        if req.pos_start >= list.len() {
            return admin_error(
                StatusCode::BAD_REQUEST,
                format!(
                    "prompt[{idx}] length {} is not greater than pos_start {}",
                    list.len(),
                    req.pos_start
                ),
            );
        }
    }

    let cov_set: BTreeSet<usize> = req.covariance_layers.iter().copied().collect();
    let effective_layers: Vec<usize> = if req.layers.is_empty() {
        (0..probe_geom.num_layers).collect()
    } else {
        let mut seen = BTreeSet::new();
        let mut out = Vec::new();
        for &l in req.layers.iter().chain(req.covariance_layers.iter()) {
            if seen.insert(l) {
                out.push(l);
            }
        }
        out
    };

    let min_tokens = token_lists.iter().map(Vec::len).min().unwrap_or(0);
    let base_arm = match resolve_overlay_arm(
        &state,
        model_cfg,
        ObsOverlayOverrides {
            model: req.model.as_deref(),
            steering_scale: req.steering_scale,
            core_parameters: req.core_parameters.as_ref(),
            lora_slot: req.lora_slot,
            lora_scale: req.lora_scale,
            span_lora_slot: req.span_lora_slot,
            span_lora_scale: req.span_lora_scale,
            steer_profile: req.steer_profile,
            router_profile: req.router_profile,
            untrusted_spans: &req.untrusted_spans,
            untrusted_image_indices: &req.untrusted_image_indices,
        },
        min_tokens,
    ) {
        Ok(arm) => arm,
        Err(err) => return map_overlay_error(err),
    };
    let cand_arm = match req.compare_arm.as_ref() {
        Some(cmp) => match resolve_overlay_arm(&state, model_cfg, cmp.as_obs_overrides(), min_tokens)
        {
            Ok(arm) => Some(arm),
            Err(err) => return map_overlay_error(err),
        },
        None => None,
    };

    let capture_final = readout == ReadoutKind::Final
        && effective_layers
            .iter()
            .any(|&l| l == probe_geom.num_layers - 1);
    let mut layer_mask = vec![0i32; probe_geom.num_layers];
    for &l in &effective_layers {
        if !(readout == ReadoutKind::Final && l == probe_geom.num_layers - 1) {
            layer_mask[l] = 1;
        }
    }

    let probe_lock = Arc::clone(&state.observatory.probe_mu).lock_owned().await;
    let reset_guard =
        ProbeResetGuard::new(Arc::clone(&runtime), true, req.suppress_steering, probe_lock);

    let initial_pos_start = req.pos_start as i32;
    let mut setup_uploads = vec![
        OwnedUpload {
            buffer: "obs_probe_pos_start".to_owned(),
            offset: 0,
            bytes: initial_pos_start.to_le_bytes().to_vec(),
        },
        OwnedUpload {
            buffer: "obs_probe_layer_mask".to_owned(),
            offset: 0,
            bytes: layer_mask.iter().flat_map(|v| v.to_le_bytes()).collect(),
        },
        OwnedUpload {
            buffer: "obs_probe_capture_final".to_owned(),
            offset: 0,
            bytes: i32::from(capture_final).to_le_bytes().to_vec(),
        },
        OwnedUpload {
            buffer: "obs_probe_enable".to_owned(),
            offset: 0,
            bytes: 1i32.to_le_bytes().to_vec(),
        },
    ];
    if req.suppress_steering {
        setup_uploads.push(OwnedUpload {
            buffer: "obs_patch_enable".to_owned(),
            offset: 0,
            bytes: 0i32.to_le_bytes().to_vec(),
        });
        setup_uploads.push(OwnedUpload {
            buffer: "obs_patch_meta".to_owned(),
            offset: 0,
            bytes: [0i32, -1, -1, 0, 1]
                .into_iter()
                .flat_map(i32::to_le_bytes)
                .collect(),
        });
    }
    let per_rank = replicated_uploads(runtime.world_size(), setup_uploads);
    let rt_setup = Arc::clone(&runtime);
    if let Err(err) = tokio::task::spawn_blocking(move || rt_setup.arm_observatory_probe(per_rank))
        .await
        .map_err(|e| Error::from(format!("layer_stats setup task failed: {e}")))
        .and_then(|r| r)
    {
        let _ = reset_guard.reset_now().await;
        return map_overlay_error(err);
    }

    let mut accs: Vec<LayerStatsAccumulator> = effective_layers
        .iter()
        .map(|&layer| {
            let cov = cov_set.contains(&layer);
            LayerStatsAccumulator::new(layer, hidden_dim, cand_arm.is_some(), cov, cov_proj_k)
        })
        .collect();

    let mut last_pos_start = initial_pos_start;
    let layer_stride_bytes = probe_max * hidden_dim * 2;
    let mut token_counts = Vec::with_capacity(token_lists.len());

    for tokens in token_lists {
        token_counts.push(tokens.len() - req.pos_start);
        let mut cur = req.pos_start;
        while cur < tokens.len() {
            let win_len = (tokens.len() - cur).min(probe_max);
            let desired_start = cur as i32;
            if desired_start != last_pos_start {
                let per_rank_pos = replicated_uploads(
                    runtime.world_size(),
                    vec![OwnedUpload {
                        buffer: "obs_probe_pos_start".to_owned(),
                        offset: 0,
                        bytes: desired_start.to_le_bytes().to_vec(),
                    }],
                );
                let rt_pos = Arc::clone(&runtime);
                if let Err(err) =
                    tokio::task::spawn_blocking(move || rt_pos.upload_rank_buffers(per_rank_pos))
                        .await
                        .map_err(|e| Error::from(format!("layer_stats pos_start update failed: {e}")))
                        .and_then(|r| r)
                {
                    let _ = reset_guard.reset_now().await;
                    return map_overlay_error(err);
                }
                last_pos_start = desired_start;
            }

            if let Err(err) = run_scored_prefill_logprobs(
                &state,
                &runtime,
                tokens.clone(),
                &base_arm,
                "lstats-base",
                true,
                false,
            )
            .await
            {
                let _ = reset_guard.reset_now().await;
                return map_overlay_error(err);
            }
            let base_layers = match read_probe_window_layers_f32(
                &runtime,
                &effective_layers,
                readout,
                probe_geom.num_layers,
                layer_stride_bytes,
                win_len,
                hidden_dim,
            )
            .await
            {
                Ok(v) => v,
                Err(err) => {
                    let _ = reset_guard.reset_now().await;
                    return map_overlay_error(err);
                }
            };

            let cand_layers = if let Some(arm) = cand_arm.as_ref() {
                if let Err(err) = run_scored_prefill_logprobs(
                    &state,
                    &runtime,
                    tokens.clone(),
                    arm,
                    "lstats-cand",
                    true,
                    false,
                )
                .await
                {
                    let _ = reset_guard.reset_now().await;
                    return map_overlay_error(err);
                }
                match read_probe_window_layers_f32(
                    &runtime,
                    &effective_layers,
                    readout,
                    probe_geom.num_layers,
                    layer_stride_bytes,
                    win_len,
                    hidden_dim,
                )
                .await
                {
                    Ok(v) => Some(v),
                    Err(err) => {
                        let _ = reset_guard.reset_now().await;
                        return map_overlay_error(err);
                    }
                }
            } else {
                None
            };

            // Reduce `[win_len, L, D]` immediately in Rust before advancing to the next window.
            for (li, acc) in accs.iter_mut().enumerate() {
                let base_buf = &base_layers[li];
                let cand_buf = cand_layers.as_ref().map(|v| v[li].as_slice());
                for t in 0..win_len {
                    let start = t * hidden_dim;
                    let end = start + hidden_dim;
                    let c_row = cand_buf.map(|buf| &buf[start..end]);
                    acc.push_token(&base_buf[start..end], c_row, cov_proj_flat.as_deref());
                }
            }
            cur += win_len;
        }
    }

    if let Err(err) = reset_guard.reset_now().await {
        return map_overlay_error(err);
    }

    let layers: Vec<_> = accs.into_iter().map(LayerStatsAccumulator::finish).collect();
    let mut payload = json!({
        "num_prompts": token_counts.len(),
        "token_counts": token_counts,
        "hidden_dim": hidden_dim,
        "readout": req.readout,
        "layers": &layers,
    });
    if cand_arm.is_some() {
        let comparison: Vec<Value> = layers
            .iter()
            .filter_map(|s| {
                let c = s.compare.as_ref()?;
                Some(json!({
                    "layer": s.layer,
                    "rel_l2_drift": c.rel_l2_drift,
                    "cosine": c.cosine_similarity,
                    "cosine_similarity": c.cosine_similarity,
                    "rms_ratio": c.rms_ratio,
                    "max_token_rel_l2": c.max_token_rel_l2,
                }))
            })
            .collect();
        if let Some(obj) = payload.as_object_mut() {
            obj.insert("comparison".to_owned(), Value::Array(comparison));
        }
    }
    Json(payload).into_response()
}

// ---------------------------------------------------------------------------
// 15. POST /admin/observatory/knockout_eval
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct KnockoutEvalRequest {
    token_ids: Vec<u32>,
    #[serde(default = "default_one_usize")]
    start_pos: usize,
    layer: usize,
    direction: Vec<f32>,
    #[serde(default = "default_knockout_n_random")]
    n_random: usize,
    #[serde(default = "default_knockout_seed")]
    seed: u64,
    #[serde(default)]
    patch_pos: Option<i32>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    steering_scale: Option<f32>,
    #[serde(default)]
    core_parameters: Option<BTreeMap<String, f32>>,
    #[serde(default)]
    lora_slot: Option<i32>,
    #[serde(default)]
    lora_scale: Option<f32>,
    #[serde(default)]
    span_lora_slot: Option<i32>,
    #[serde(default)]
    span_lora_scale: Option<f32>,
    #[serde(default)]
    steer_profile: Option<i32>,
    #[serde(default)]
    router_profile: Option<i32>,
    #[serde(default)]
    untrusted_spans: Vec<[u32; 2]>,
    #[serde(default)]
    untrusted_image_indices: Vec<usize>,
}

async fn post_knockout_eval(State(state): State<Arc<HttpState>>, body: Bytes) -> Response {
    state.touch_activity();
    let _activity_guard = super::ActivityTouchGuard(Arc::clone(&state));
    let runtime = match state.overlay_runtime() {
        Ok(rt) => Arc::clone(rt),
        Err(err) => return map_overlay_error(err),
    };
    let geom = state.observatory.geometry();
    if !geom.scored_prefill_enabled {
        return feature_unavailable("ScoredPrefill graphs are not exported in this model core");
    }
    let req: KnockoutEvalRequest = match parse_admin_json(&body, "knockout_eval payload") {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    let model_cfg = runtime.config();
    if let Err(err) = validate_token_ids(
        &req.token_ids,
        model_cfg.contract.vocabulary,
        model_cfg.limits.max_sequence_tokens,
    ) {
        return map_overlay_error(err);
    }
    if req.token_ids.len() < 2 {
        return admin_error(
            StatusCode::BAD_REQUEST,
            "knockout_eval requires at least 2 tokens",
        );
    }
    let start_pos = req.start_pos.max(1);
    if start_pos >= req.token_ids.len() {
        return admin_error(
            StatusCode::BAD_REQUEST,
            format!(
                "knockout_eval start_pos {} must be less than token_ids length {}",
                req.start_pos,
                req.token_ids.len()
            ),
        );
    }
    if !(1..=MAX_KNOCKOUT_RANDOM).contains(&req.n_random) {
        return admin_error(
            StatusCode::BAD_REQUEST,
            format!("knockout_eval n_random must be in 1..={MAX_KNOCKOUT_RANDOM}"),
        );
    }

    let use_patch_path = req.patch_pos.is_some() || state.overlays.steering_geometry().is_none();
    let (num_layers, hidden_dim) = if use_patch_path {
        let Some(patch_geom) = geom.patch.as_ref() else {
            return feature_unavailable(
                "knockout_eval requires exported obs_steer_* or obs_patch_* buffers in this model core",
            );
        };
        let n_layers = geom
            .num_layers()
            .or_else(|| state.overlays.steering_geometry().map(|g| g.num_layers))
            .unwrap_or(0);
        (n_layers, patch_geom.hidden_dim)
    } else {
        let steer_geom = state.overlays.steering_geometry().unwrap();
        (steer_geom.num_layers, steer_geom.hidden_size)
    };
    if num_layers == 0 || req.layer >= num_layers {
        return admin_error(
            StatusCode::BAD_REQUEST,
            format!(
                "knockout_eval layer {} out of range for num_layers {num_layers}",
                req.layer
            ),
        );
    }
    if req.direction.len() != hidden_dim {
        return admin_error(
            StatusCode::BAD_REQUEST,
            format!(
                "knockout_eval direction length {} does not match hidden_dim {hidden_dim}",
                req.direction.len()
            ),
        );
    }
    let unit_dir = match normalize_unit_l2(&req.direction) {
        Ok(u) => u,
        Err(msg) => return admin_error(StatusCode::BAD_REQUEST, msg),
    };
    let random_dirs = match sample_orthogonal_unit_directions(&unit_dir, req.n_random, req.seed) {
        Ok(dirs) => dirs,
        Err(msg) => return admin_error(StatusCode::BAD_REQUEST, msg),
    };

    let base_arm = match resolve_overlay_arm(
        &state,
        model_cfg,
        ObsOverlayOverrides {
            model: req.model.as_deref(),
            steering_scale: req.steering_scale,
            core_parameters: req.core_parameters.as_ref(),
            lora_slot: req.lora_slot,
            lora_scale: req.lora_scale,
            span_lora_slot: req.span_lora_slot,
            span_lora_scale: req.span_lora_scale,
            steer_profile: req.steer_profile,
            router_profile: req.router_profile,
            untrusted_spans: &req.untrusted_spans,
            untrusted_image_indices: &req.untrusted_image_indices,
        },
        req.token_ids.len(),
    ) {
        Ok(arm) => arm,
        Err(err) => return map_overlay_error(err),
    };

    let (baseline_nll, scored_tokens, target_nll, random_nlls) = if !use_patch_path {
        let steer_geom = state.overlays.steering_geometry().unwrap().clone();
        let target_profile = match req.steer_profile {
            Some(p) if p < 0 => {
                return admin_error(
                    StatusCode::BAD_REQUEST,
                    "knockout_eval steer_profile must be >= 0",
                );
            }
            Some(p) if (p as usize) >= steer_geom.num_profiles => {
                return admin_error(
                    StatusCode::BAD_REQUEST,
                    format!(
                        "knockout_eval steer_profile {p} exceeds exported num_profiles {}",
                        steer_geom.num_profiles
                    ),
                );
            }
            Some(p) => p as usize,
            None => 0,
        };

        let probe_lock = Arc::clone(&state.observatory.probe_mu).lock_owned().await;
        let steer_lock = Arc::clone(state.overlays.mutation_lock()).lock_owned().await;

        let mut base_spec = state.overlays.snapshot_steering_profile(target_profile);
        base_spec.profile = Some(target_profile);
        if base_spec.ablations.len() >= steer_geom.max_ablate {
            return admin_error(
                StatusCode::BAD_REQUEST,
                format!(
                    "steering profile {target_profile} already holds maximum {} ablations",
                    steer_geom.max_ablate
                ),
            );
        }
        let base_uploads = match state.overlays.pack_steering_spec_uploads(base_spec.clone()) {
            Ok(u) => u,
            Err(err) => return map_overlay_error(err),
        };

        // Pass 0: unperturbed baseline NLL under caller's exact overlay configuration.
        let base_lp = match run_scored_prefill_logprobs(
            &state,
            &runtime,
            req.token_ids.clone(),
            &base_arm,
            "ko-base",
            false,
            false,
        )
        .await
        {
            Ok(m) => m,
            Err(err) => return map_overlay_error(err),
        };
        let (baseline_nll, scored_tokens) = match mean_nll_from_logprobs(&base_lp, start_pos) {
            Ok(v) => v,
            Err(msg) => return admin_error(StatusCode::INTERNAL_SERVER_ERROR, msg),
        };

        // Ensure multi-profile cores select `target_profile` during knockout passes.
        let mut ko_arm = ResolvedArm {
            core_params: base_arm.core_params.clone(),
            overlay_digest: base_arm.overlay_digest,
            overlay_lease: base_arm.overlay_lease.clone(),
            canonical_spans: base_arm.canonical_spans.clone(),
        };
        if model_cfg.contract.core_parameter("steer_profile").is_some() {
            ko_arm
                .core_params
                .insert("steer_profile".to_owned(), target_profile as f32);
        }

        let restore_guard = ProbeResetGuard::with_exclusive_steering(
            Arc::clone(&runtime),
            false,
            false,
            Some(base_uploads),
            probe_lock,
            steer_lock,
        );

        let stream_mask = all_streams_mask(steer_geom.num_streams);
        let betas = vec![1.0_f32; steer_geom.num_streams];
        let mut all_nlls = Vec::with_capacity(1 + random_dirs.len());

        for (pass_idx, dir) in std::iter::once(unit_dir).chain(random_dirs).enumerate() {
            let mut ko_spec = base_spec.clone();
            ko_spec.clear = false;
            ko_spec.profile = Some(target_profile);
            ko_spec.ablations.push(AblationInput {
                direction: dir,
                layer_start: req.layer,
                layer_end: req.layer,
                stream_mask,
                positive_only: false,
                untrusted_only: false,
                trusted_only: false,
                betas: betas.clone(),
            });
            let ko_uploads = match state.overlays.pack_steering_spec_uploads(ko_spec) {
                Ok(u) => u,
                Err(err) => {
                    let _ = restore_guard.reset_now().await;
                    return map_overlay_error(err);
                }
            };
            let rt_up = Arc::clone(&runtime);
            let arm_res = tokio::task::spawn_blocking(move || {
                if pass_idx == 0 {
                    rt_up.arm_exclusive_steering(ko_uploads)
                } else {
                    rt_up.upload_rank_buffers(ko_uploads)
                }
            })
            .await
            .map_err(|e| Error::from(format!("knockout_eval upload task failed: {e}")))
            .and_then(|r| r);
            if let Err(err) = arm_res {
                let _ = restore_guard.reset_now().await;
                return map_overlay_error(err);
            }

            let pass_lp = match run_scored_prefill_logprobs(
                &state,
                &runtime,
                req.token_ids.clone(),
                &ko_arm,
                "ko-pass",
                false,
                true,
            )
            .await
            {
                Ok(m) => m,
                Err(err) => {
                    let _ = restore_guard.reset_now().await;
                    return map_overlay_error(err);
                }
            };
            let (nll, _) = match mean_nll_from_logprobs(&pass_lp, start_pos) {
                Ok(v) => v,
                Err(msg) => {
                    let _ = restore_guard.reset_now().await;
                    return admin_error(StatusCode::INTERNAL_SERVER_ERROR, msg);
                }
            };
            all_nlls.push(nll);
        }

        if let Err(err) = restore_guard.reset_now().await {
            return map_overlay_error(err);
        }
        let target_nll = all_nlls[0];
        let random_nlls = all_nlls[1..].to_vec();
        (baseline_nll, scored_tokens, target_nll, random_nlls)
    } else {
        let max_causal_pos = req.token_ids.len() - 2;
        let tok_pos = match req.patch_pos {
            Some(p) if p < 0 => max_causal_pos as i32,
            Some(p) if (p as usize) <= max_causal_pos => p,
            Some(p) => {
                return admin_error(
                    StatusCode::BAD_REQUEST,
                    format!(
                        "knockout_eval patch_pos {p} must be < token_ids length - 1 ({}) so the patched hidden state causally predicts at least one token",
                        req.token_ids.len() - 1
                    ),
                );
            }
            None => max_causal_pos as i32,
        };
        if start_pos > (tok_pos as usize) + 1 {
            return admin_error(
                StatusCode::BAD_REQUEST,
                format!(
                    "knockout_eval start_pos {start_pos} must be <= patch_pos + 1 ({}) so the patched position's next-token prediction is scored",
                    (tok_pos as usize) + 1
                ),
            );
        }
        let probe_lock = Arc::clone(&state.observatory.probe_mu).lock_owned().await;

        let base_lp = match run_scored_prefill_logprobs(
            &state,
            &runtime,
            req.token_ids.clone(),
            &base_arm,
            "ko-patch-base",
            true,
            false,
        )
        .await
        {
            Ok(m) => m,
            Err(err) => return map_overlay_error(err),
        };
        let (baseline_nll, scored_tokens) = match mean_nll_from_logprobs(&base_lp, start_pos) {
            Ok(v) => v,
            Err(msg) => return admin_error(StatusCode::INTERNAL_SERVER_ERROR, msg),
        };

        let reset_guard = ProbeResetGuard::new(Arc::clone(&runtime), false, true, probe_lock);
        let mut all_nlls = Vec::with_capacity(1 + random_dirs.len());
        let patch_meta = [req.layer as i32, req.layer as i32, tok_pos, 3, 0];

        for (pass_idx, dir) in std::iter::once(unit_dir).chain(random_dirs).enumerate() {
            let uploads = vec![
                OwnedUpload {
                    buffer: "obs_patch_meta".to_owned(),
                    offset: 0,
                    bytes: patch_meta.into_iter().flat_map(i32::to_le_bytes).collect(),
                },
                OwnedUpload {
                    buffer: "obs_patch_params".to_owned(),
                    offset: 0,
                    bytes: [1.0_f32, 1.0_f32]
                        .into_iter()
                        .flat_map(f32::to_le_bytes)
                        .collect(),
                },
                OwnedUpload {
                    buffer: "obs_patch_vec".to_owned(),
                    offset: 0,
                    bytes: encode_f32_le(&dir),
                },
                OwnedUpload {
                    buffer: "obs_patch_enable".to_owned(),
                    offset: 0,
                    bytes: 1i32.to_le_bytes().to_vec(),
                },
            ];
            let per_rank = replicated_uploads(runtime.world_size(), uploads);
            let rt_up = Arc::clone(&runtime);
            let arm_res = tokio::task::spawn_blocking(move || {
                if pass_idx == 0 {
                    rt_up.arm_observatory_probe(per_rank)
                } else {
                    rt_up.upload_rank_buffers(per_rank)
                }
            })
            .await
            .map_err(|e| Error::from(format!("knockout_eval patch upload task failed: {e}")))
            .and_then(|r| r);
            if let Err(err) = arm_res {
                let _ = reset_guard.reset_now().await;
                return map_overlay_error(err);
            }

            let pass_lp = match run_scored_prefill_logprobs(
                &state,
                &runtime,
                req.token_ids.clone(),
                &base_arm,
                "ko-patch-pass",
                true,
                false,
            )
            .await
            {
                Ok(m) => m,
                Err(err) => {
                    let _ = reset_guard.reset_now().await;
                    return map_overlay_error(err);
                }
            };
            let (nll, _) = match mean_nll_from_logprobs(&pass_lp, start_pos) {
                Ok(v) => v,
                Err(msg) => {
                    let _ = reset_guard.reset_now().await;
                    return admin_error(StatusCode::INTERNAL_SERVER_ERROR, msg);
                }
            };
            all_nlls.push(nll);
        }

        if let Err(err) = reset_guard.reset_now().await {
            return map_overlay_error(err);
        }
        let target_nll = all_nlls[0];
        let random_nlls = all_nlls[1..].to_vec();
        (baseline_nll, scored_tokens, target_nll, random_nlls)
    };

    let summary = summarize_knockout(baseline_nll, target_nll, &random_nlls);
    Json(json!({
        "layer": req.layer,
        "scored_tokens": scored_tokens,
        "n_random": req.n_random,
        "seed": req.seed,
        "baseline_nll": summary.baseline_nll,
        "target_nll": summary.target_nll,
        "target_delta_nll": summary.target_delta_nll,
        "random_delta_nlls": summary.random_delta_nlls,
        "random_mean": summary.random_mean,
        "random_std": summary.random_std,
        "causal_ratio": summary.causal_ratio,
        "z_score": summary.z_score,
    }))
    .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{HashMap, VecDeque};
    use std::io::{Read, Write};
    use std::net::TcpStream;
    use std::sync::RwLock;
    use std::time::Duration;

    use crate::cache::Fence;
    use crate::execution::{
        CompletionRecord, ExecutionManifest, ExecutionTiming, FrameCompletion, GraphKind,
        PromptLogprobs, TokenLogprobs, Upload,
    };
    use crate::server::models;
    use crate::server::overlays::{OverlayGeometry, OverlayManager};
    use crate::server::runtime::RuntimeExecutor;
    use sha2::{Digest as _, Sha256};

    fn buf_desc(name: &str, dtype: Dtype, shape: Vec<usize>) -> BufferDescriptor {
        let elems: usize = shape.iter().product();
        let mut strides = vec![1usize; shape.len()];
        for i in (0..shape.len().saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * shape[i + 1];
        }
        BufferDescriptor {
            name: name.to_owned(),
            dtype,
            shape,
            strides,
            address: 0,
            nbytes: elems * dtype.size(),
        }
    }

    fn build_observatory_buffers(
        request_capacity: usize,
        num_layers: usize,
        probe_max_tokens: usize,
        hidden_dim: usize,
        vocab_size: usize,
    ) -> Vec<BufferDescriptor> {
        vec![
            buf_desc("obs_tap_enable", Dtype::Int32, vec![1]),
            buf_desc("obs_tap_written_seq", Dtype::Int64, vec![1]),
            buf_desc(
                "obs_tap_buf",
                Dtype::Bfloat16,
                vec![request_capacity, 8, hidden_dim],
            ),
            buf_desc("obs_probe_enable", Dtype::Int32, vec![1]),
            buf_desc("obs_probe_pos_start", Dtype::Int32, vec![1]),
            buf_desc("obs_probe_layer_mask", Dtype::Int32, vec![num_layers]),
            buf_desc("obs_probe_capture_final", Dtype::Int32, vec![1]),
            buf_desc(
                "obs_probe_layers",
                Dtype::Bfloat16,
                vec![num_layers, probe_max_tokens, hidden_dim],
            ),
            buf_desc(
                "obs_probe_final",
                Dtype::Bfloat16,
                vec![probe_max_tokens, hidden_dim],
            ),
            buf_desc("obs_patch_enable", Dtype::Int32, vec![1]),
            buf_desc("obs_patch_meta", Dtype::Int32, vec![5]),
            buf_desc("obs_patch_params", Dtype::Float32, vec![2]),
            buf_desc("obs_patch_vec", Dtype::Float32, vec![hidden_dim]),
            buf_desc("obs_proj_enable", Dtype::Int32, vec![1]),
            buf_desc(
                "obs_proj_in",
                Dtype::Float32,
                vec![request_capacity, hidden_dim],
            ),
            buf_desc(
                "obs_proj_logits",
                Dtype::Float32,
                vec![request_capacity, vocab_size],
            ),
        ]
    }

    fn build_steering_buffers(
        num_layers: usize,
        num_streams: usize,
        hidden_dim: usize,
    ) -> Vec<BufferDescriptor> {
        vec![
            buf_desc("obs_steer_flags", Dtype::Int32, vec![2]),
            buf_desc("obs_steer_ablate_dirs", Dtype::Float32, vec![8, hidden_dim]),
            buf_desc("obs_steer_ablate_meta", Dtype::Int32, vec![8, 4]),
            buf_desc(
                "obs_steer_ablate_betas",
                Dtype::Float32,
                vec![8, num_streams],
            ),
            buf_desc("obs_steer_add_mask", Dtype::Int32, vec![num_layers]),
            buf_desc(
                "obs_steer_add_plain",
                Dtype::Float32,
                vec![num_layers, num_streams, hidden_dim],
            ),
            buf_desc(
                "obs_steer_add_rms",
                Dtype::Float32,
                vec![num_layers, num_streams, hidden_dim],
            ),
        ]
    }

    fn f32_to_bf16_le(v: f32) -> [u8; 2] {
        let bits = v.to_bits();
        let lsb = (bits >> 16) & 1;
        let rounded = bits.wrapping_add(0x7FFF + lsb);
        ((rounded >> 16) as u16).to_le_bytes()
    }

    fn encode_bf16_vec(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&f32_to_bf16_le(v));
        }
        out
    }

    #[test]
    fn observatory_geometry_discovery_full_absent_and_partial_fail_closed() {
        // Canonical full-size layout matches exact persistent byte budget (224,891,100 B at B=16).
        let full_bufs = build_observatory_buffers(16, 40, 512, 5120, 129_280);
        let geom = ObservatoryGeometry::discover(&full_bufs, 16, true).unwrap();
        assert!(geom.is_enabled());
        assert_eq!(geom.total_vram_bytes, 224_891_100);
        assert_eq!(geom.hidden_dim(), Some(5120));
        assert_eq!(geom.num_layers(), Some(40));
        assert_eq!(geom.tap.as_ref().unwrap().row_bytes(), 8 * 5120 * 2);
        assert_eq!(geom.probe.as_ref().unwrap().probe_max_tokens, 512);
        assert_eq!(geom.patch.as_ref().unwrap().hidden_dim, 5120);
        assert_eq!(geom.projection.as_ref().unwrap().proj_batch_capacity, 16);
        assert_eq!(geom.projection.as_ref().unwrap().vocab_size, 129_280);

        // Absent observatory buffers -> disabled cleanly.
        let empty = ObservatoryGeometry::discover(&[], 4, true).unwrap();
        assert!(!empty.is_enabled());
        assert_eq!(empty.total_vram_bytes, 0);

        // Partial tap/probe/patch/proj sets must fail closed.
        for missing in [
            "obs_tap_written_seq",
            "obs_probe_final",
            "obs_patch_vec",
            "obs_proj_logits",
        ] {
            let partial: Vec<BufferDescriptor> = full_bufs
                .iter()
                .filter(|b| b.name != missing)
                .cloned()
                .collect();
            assert!(
                ObservatoryGeometry::discover(&partial, 16, true).is_err(),
                "partial set missing {missing} must fail closed"
            );
        }

        // Hidden-dimension mismatch across subsystems must fail closed.
        let mut mismatched = full_bufs.clone();
        mismatched
            .iter_mut()
            .find(|b| b.name == "obs_patch_vec")
            .unwrap()
            .shape = vec![2560];
        assert!(ObservatoryGeometry::discover(&mismatched, 16, true).is_err());
    }

    #[test]
    fn tap_wire_v1_headers_and_pack_tap_meta_exact_binary_layout() {
        let meta = pack_tap_meta(0.7, true, 75.0);
        assert_eq!(meta & 0x8000_0000, 0x8000_0000);
        assert_eq!(meta & 0x4000_0000, 0x4000_0000);
        assert_eq!((meta >> 16) & 0xFF, 75);
        assert_eq!(meta & 0xFFFF, 700);

        let meta_clamped = pack_tap_meta(f32::NAN, false, 999.0);
        assert_eq!(meta_clamped & 0x8000_0000, 0x8000_0000);
        assert_eq!(meta_clamped & 0x4000_0000, 0);
        assert_eq!((meta_clamped >> 16) & 0xFF, 255);
        assert_eq!(meta_clamped & 0xFFFF, 0);

        let hdr = TapHeaderV1 {
            phase: TapPhase::Decode,
            num_taps: 8,
            hidden_dim: 5120,
            seq: 42,
            token_id: 1234,
            pos: 99,
            spec_accepted: 3,
            spec_width: 4,
            reserved: meta,
            timestamp_us: 0x0102_0304_0506_0708,
        };
        let raw = hdr.encode();
        assert_eq!(raw.len(), 40);
        assert_eq!(&raw[0..4], b"ITAP");
        assert_eq!(u16::from_le_bytes(raw[4..6].try_into().unwrap()), 1);
        assert_eq!(u16::from_le_bytes(raw[6..8].try_into().unwrap()), 1);
        assert_eq!(u16::from_le_bytes(raw[8..10].try_into().unwrap()), 8);
        assert_eq!(u16::from_le_bytes(raw[10..12].try_into().unwrap()), 5120);
        assert_eq!(u32::from_le_bytes(raw[12..16].try_into().unwrap()), 42);
        assert_eq!(i32::from_le_bytes(raw[16..20].try_into().unwrap()), 1234);
        assert_eq!(i32::from_le_bytes(raw[20..24].try_into().unwrap()), 99);
        assert_eq!(u16::from_le_bytes(raw[24..26].try_into().unwrap()), 3);
        assert_eq!(u16::from_le_bytes(raw[26..28].try_into().unwrap()), 4);
        assert_eq!(u32::from_le_bytes(raw[28..32].try_into().unwrap()), meta);
        assert_eq!(
            u64::from_le_bytes(raw[32..40].try_into().unwrap()),
            0x0102_0304_0506_0708
        );

        let framed = encode_framed_tap_bf16(&hdr, &[0xAA, 0xBB, 0xCC, 0xDD]);
        assert_eq!(u32::from_le_bytes(framed[0..4].try_into().unwrap()), 44);
        assert_eq!(&framed[4..44], &raw);
        assert_eq!(&framed[44..48], &[0xAA, 0xBB, 0xCC, 0xDD]);

        let tok_hdr = TapTokenHeaderV1 {
            phase: TapPhase::Prefill,
            num_tokens: 2,
            pos: 7,
            timestamp_us: 999_001,
        };
        let raw_tok = tok_hdr.encode();
        assert_eq!(raw_tok.len(), 24);
        assert_eq!(&raw_tok[0..4], b"ITOK");
        assert_eq!(u16::from_le_bytes(raw_tok[4..6].try_into().unwrap()), 1);
        assert_eq!(u16::from_le_bytes(raw_tok[6..8].try_into().unwrap()), 0);
        assert_eq!(u16::from_le_bytes(raw_tok[8..10].try_into().unwrap()), 2);
        assert_eq!(u16::from_le_bytes(raw_tok[10..12].try_into().unwrap()), 0);
        assert_eq!(i32::from_le_bytes(raw_tok[12..16].try_into().unwrap()), 7);
        assert_eq!(
            u64::from_le_bytes(raw_tok[16..24].try_into().unwrap()),
            999_001
        );

        let framed_tok = encode_framed_tap_tokens(&tok_hdr, &[10, 20]);
        assert_eq!(u32::from_le_bytes(framed_tok[0..4].try_into().unwrap()), 32);
        assert_eq!(&framed_tok[4..28], &raw_tok);
        assert_eq!(i32::from_le_bytes(framed_tok[28..32].try_into().unwrap()), 10);
        assert_eq!(i32::from_le_bytes(framed_tok[32..36].try_into().unwrap()), 20);
    }

    #[derive(Clone, Debug)]
    struct MockStepObs {
        kind: GraphKind,
        q_len: usize,
        steer_flags: [i32; 2],
        steer_add_mask: Vec<i32>,
        restore_consumed: Vec<i64>,
        steering_scale: Option<f32>,
    }

    #[derive(Default)]
    struct MockObsTelemetry {
        rank0_store: HashMap<String, Vec<u8>>,
        upload_history: Vec<Vec<Vec<OwnedUpload>>>,
        read_counts: HashMap<String, usize>,
        submit_log: Vec<(GraphKind, bool)>,
        step_observations: Vec<MockStepObs>,
        proj_chunks_executed: usize,
        fail_proj_on_chunk: Option<usize>,
        scored_prefills_seen: usize,
        scored_prefill_saw_probe_armed: Vec<bool>,
        last_patch_vec_uploaded: Option<Vec<f32>>,
        last_patch_meta_armed: Option<[i32; 5]>,
        /// Optional scripted decode token sequence (terminated by EOS = 2).
        decode_script: Vec<i64>,
        /// Optional cap on emitted tokens per Speculative step (for testing partial draft acceptance).
        speculative_emit_cap: Option<usize>,
        /// Simulate row-sharded prefill that skips writing `obs_tap_written_seq` on Prefill graphs.
        skip_tap_write_on_prefill: bool,
        /// Deterministically engage `hold_all` right after a completion emits this token ID.
        pause_after_token: Option<i64>,
    }

    struct MockObservatoryExecutor {
        manifest: ExecutionManifest,
        world_size: usize,
        num_layers: usize,
        probe_max_tokens: usize,
        hidden_dim: usize,
        vocab_size: usize,
        next_fence: u64,
        outstanding: VecDeque<FrameCompletion>,
        slot_consumed: Vec<i64>,
        slot_generated: Vec<i64>,
        hold_scored: Arc<AtomicBool>,
        hold_all: Arc<AtomicBool>,
        telemetry: Arc<Mutex<MockObsTelemetry>>,
    }

    impl MockObservatoryExecutor {
        fn read_i32_store(store: &HashMap<String, Vec<u8>>, name: &str, idx: usize) -> i32 {
            store
                .get(name)
                .and_then(|b| b.get(idx * 4..(idx + 1) * 4))
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                .unwrap_or(0)
        }
    }

    impl RuntimeExecutor for MockObservatoryExecutor {
        fn manifest(&self) -> &ExecutionManifest {
            &self.manifest
        }
        fn can_submit_step(
            &self,
            _graph: usize,
            requires_empty_queue: bool,
            _blocks_following: bool,
        ) -> bool {
            if requires_empty_queue && !self.outstanding.is_empty() {
                return false;
            }
            self.outstanding.len() < 4
        }
        fn next_fence(&self) -> Result<Fence> {
            Ok(Fence(self.next_fence))
        }
        fn submit_step(
            &mut self,
            graph: usize,
            uploads: &[Upload<'_>],
            requires_empty_queue: bool,
            blocks_following: bool,
        ) -> Result<Option<Fence>> {
            if !self.can_submit_step(graph, requires_empty_queue, blocks_following) {
                return Ok(None);
            }
            let fence = Fence(self.next_fence);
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

            let kind = self.manifest.graphs[graph].kind;
            let mut tel = self.telemetry.lock().unwrap();
            tel.submit_log.push((kind, blocks_following));
            let obs_steer_flags = [
                Self::read_i32_store(&tel.rank0_store, "obs_steer_flags", 0),
                Self::read_i32_store(&tel.rank0_store, "obs_steer_flags", 1),
            ];
            let obs_steer_add_mask: Vec<i32> = (0..self.num_layers)
                .map(|l| Self::read_i32_store(&tel.rank0_store, "obs_steer_add_mask", l))
                .collect();

            // Observatory Resume projection path (`obs_proj_enable == 1` + `live_rows == [0]`).
            if kind == GraphKind::Resume
                && Self::read_i32_store(&tel.rank0_store, "obs_proj_enable", 0) != 0
            {
                let live_rows = find_i32s("live_rows");
                assert_eq!(
                    live_rows.first().copied().unwrap_or(-1),
                    0,
                    "observatory projection Resume must submit live_rows == [0]"
                );
                if self.manifest.logprob_token_id_capacity() != 0 {
                    let cap = self.manifest.request_capacity();
                    assert!(
                        uploads.iter().any(|u| {
                            u.buffer == "logprob_requested"
                                && u.offset == 0
                                && u.bytes.len() == cap * 4
                        }),
                        "Resume projection must supply full zeroed logprob_requested"
                    );
                    assert!(
                        uploads.iter().any(|u| {
                            u.buffer == "logprob_token_id_counts"
                                && u.offset == 0
                                && u.bytes.len() == cap * 4
                        }),
                        "Resume projection must supply full zeroed logprob_token_id_counts"
                    );
                }
                tel.proj_chunks_executed += 1;
                if tel.fail_proj_on_chunk == Some(tel.proj_chunks_executed) {
                    return Err(Error::execution(
                        crate::ExecutionError::Worker,
                        "injected observatory projection failure",
                    ));
                }
                let proj_cap = self.manifest.graphs[graph].batch_capacity;
                let in_bytes = tel
                    .rank0_store
                    .get("obs_proj_in")
                    .cloned()
                    .unwrap_or_else(|| vec![0u8; proj_cap * self.hidden_dim * 4]);
                let mut logits_bytes = vec![0u8; proj_cap * self.vocab_size * 4];
                for r in 0..proj_cap {
                    for v in 0..self.vocab_size {
                        let d = v % self.hidden_dim;
                        let in_off = (r * self.hidden_dim + d) * 4;
                        let x = f32::from_le_bytes(in_bytes[in_off..in_off + 4].try_into().unwrap());
                        let logit = x * 2.0 + (v as f32) * 0.01;
                        let out_off = (r * self.vocab_size + v) * 4;
                        logits_bytes[out_off..out_off + 4].copy_from_slice(&logit.to_le_bytes());
                    }
                }
                tel.rank0_store
                    .insert("obs_proj_logits".to_owned(), logits_bytes);
                let slots = self.manifest.request_capacity();
                self.outstanding.push_back(FrameCompletion {
                    fence,
                    graph_index: graph,
                    timing: ExecutionTiming::default(),
                    records: vec![CompletionRecord::default(); slots].into(),
                    logprobs: None,
                    prompt_logprobs: None,
                    proposal_confidence: None,
                    speculative_survival: None,
                    outputs: Vec::new(),
                    video_outputs: Vec::new(),
                });
                return Ok(Some(fence));
            }

            let (row_slots, row_gens) = if matches!(kind, GraphKind::Init | GraphKind::Restore) {
                (find_i32s("admission_slots"), find_i64s("admission_generations"))
            } else {
                (find_i32s("row_slot_ids"), find_i64s("row_generations"))
            };
            let query_lengths = find_i32s("query_lengths");
            let sample_enabled = find_i32s("sample_enabled");
            let expected_consumed = find_i64s("state_expected_consumed");
            let lp_req = find_i32s("logprob_requested");
            let lp_counts = find_i32s("logprob_token_id_counts");
            let steering_scale = uploads
                .iter()
                .find(|u| u.buffer == "request_steering_scale")
                .and_then(|u| u.bytes.get(0..4))
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()));
            tel.step_observations.push(MockStepObs {
                kind,
                q_len: query_lengths.first().copied().unwrap_or(0).max(0) as usize,
                steer_flags: obs_steer_flags,
                steer_add_mask: obs_steer_add_mask,
                restore_consumed: if kind == GraphKind::Restore {
                    expected_consumed.clone()
                } else {
                    Vec::new()
                },
                steering_scale,
            });
            let slots = self.manifest.request_capacity();
            let mut records = vec![CompletionRecord::default(); slots];
            let mut comp_logprobs: Option<Vec<Vec<Option<TokenLogprobs>>>> = None;
            let mut comp_prompt_logprobs: Option<Vec<Option<PromptLogprobs>>> = None;

            let mut active_rows = Vec::new();
            for (row_idx, &slot_i32) in row_slots.iter().enumerate() {
                if slot_i32 < 0 || (slot_i32 as usize) >= slots {
                    continue;
                }
                let s = slot_i32 as usize;
                let generation = row_gens.get(row_idx).copied().unwrap_or(0);
                let mut token_id = -1_i64;
                let mut token_vector: Option<crate::execution::TokenVector> = None;
                match kind {
                    GraphKind::Init => {
                        self.slot_consumed[s] = 0;
                        self.slot_generated[s] = 0;
                    }
                    GraphKind::Restore => {
                        self.slot_consumed[s] = expected_consumed.get(row_idx).copied().unwrap_or(0);
                        self.slot_generated[s] = 0;
                    }
                    GraphKind::Snapshot => {}
                    GraphKind::Prefill | GraphKind::TerminalPrefill | GraphKind::ScoredPrefill => {
                        let q = query_lengths.get(row_idx).copied().unwrap_or(0) as i64;
                        self.slot_consumed[s] += q;
                        if sample_enabled.get(row_idx).copied().unwrap_or(0) != 0 {
                            let step_idx = self.slot_generated[s] as usize;
                            self.slot_generated[s] += 1;
                            token_id = tel
                                .decode_script
                                .get(step_idx)
                                .copied()
                                .unwrap_or(2);
                        }
                        active_rows.push((row_idx, s, q as usize));
                    }
                    GraphKind::Decode | GraphKind::Resume => {
                        self.slot_consumed[s] += 1;
                        if sample_enabled.get(row_idx).copied().unwrap_or(0) != 0 {
                            let step_idx = self.slot_generated[s] as usize;
                            self.slot_generated[s] += 1;
                            token_id = tel
                                .decode_script
                                .get(step_idx)
                                .copied()
                                .unwrap_or(2);
                        }
                        active_rows.push((row_idx, s, 1));
                    }
                    GraphKind::Speculative => {
                        let q = query_lengths.get(row_idx).copied().unwrap_or(1).max(1) as usize;
                        if sample_enabled.get(row_idx).copied().unwrap_or(0) != 0 {
                            let emit_cap = tel.speculative_emit_cap.unwrap_or(q).min(q).max(1);
                            let mut emitted = Vec::with_capacity(emit_cap);
                            for _ in 0..emit_cap {
                                let step_idx = self.slot_generated[s] as usize;
                                let tok = tel.decode_script.get(step_idx).copied().unwrap_or(2);
                                self.slot_generated[s] += 1;
                                self.slot_consumed[s] += 1;
                                emitted.push(tok);
                                if tok == 2 {
                                    break;
                                }
                            }
                            token_id = *emitted.last().unwrap();
                            let mut padded = vec![-1_i64; 16];
                            for (i, &t) in emitted.iter().enumerate() {
                                padded[i] = t;
                            }
                            token_vector = Some(crate::execution::TokenVector {
                                emitted_count: emitted.len() as i64,
                                offered_drafts: (q.saturating_sub(1)) as i64,
                                accepted_drafts: (emitted.len().saturating_sub(1)) as i64,
                                draft_cache_consumed: self.slot_consumed[s].saturating_sub(1).max(0),
                                verification_width: self.manifest.graphs[graph].token_capacity as i64,
                                tokens: padded,
                                ..crate::execution::TokenVector::default()
                            });
                        } else {
                            self.slot_consumed[s] += 1;
                        }
                        active_rows.push((row_idx, s, q));
                    }
                    _ => {}
                }
                if token_id >= 0 && lp_req.get(s).copied().unwrap_or(0) != 0 {
                    let count = lp_counts.get(s).copied().unwrap_or(0) as usize;
                    let slot_offset = s * crate::execution::MAX_LOGPROB_TOKEN_IDS * 4;
                    let mut top = Vec::new();
                    if count > 0
                        && let Some(u) = uploads.iter().find(|u| {
                            u.buffer == "logprob_token_ids"
                                && u.offset <= slot_offset
                                && u.offset + u.bytes.len() >= slot_offset + count * 4
                        })
                    {
                        let rel = slot_offset - u.offset;
                        for chunk in u.bytes[rel..rel + count * 4].chunks_exact(4) {
                            let tid = i32::from_le_bytes(chunk.try_into().unwrap()) as u32;
                            top.push((tid, -(tid as f32) * 0.25));
                        }
                    }
                    let chosen_lp = -(token_id as f32) * 0.25;
                    let vec = comp_logprobs.get_or_insert_with(|| vec![Vec::new(); slots]);
                    vec[s] = vec![Some(TokenLogprobs {
                        token: token_id as u32,
                        logprob: chosen_lp,
                        top,
                    })];
                }
                records[s] = CompletionRecord {
                    generation,
                    submission_sequence: fence.0 as i64,
                    consumed_tokens: self.slot_consumed[s],
                    generated_tokens: self.slot_generated[s],
                    token_id,
                    status: if token_id == 2 { 2 } else { 1 },
                    error_code: 0,
                    reserved: 0,
                    vector: token_vector,
                };
            }

            if kind == GraphKind::ScoredPrefill {
                let probe_on = Self::read_i32_store(&tel.rank0_store, "obs_probe_enable", 0) != 0;
                let patch_on = Self::read_i32_store(&tel.rank0_store, "obs_patch_enable", 0) != 0;
                tel.scored_prefills_seen += 1;
                tel.scored_prefill_saw_probe_armed.push(probe_on || patch_on);

                let targets = find_i32s("prompt_target_tokens");
                let steer_shift = steering_scale.unwrap_or(0.0);
                // When exclusive dynamic ablation is armed, compute causal NLL penalty from the
                // active ablation direction's projection onto canonical signal direction e_0 (plus
                // tiny isotropic variance on e_1 so orthogonal controls have non-zero variance).
                let ablate_penalty: f32 = if obs_steer_flags[0] > 0 {
                    let slot_idx = (obs_steer_flags[0] as usize).saturating_sub(1);
                    let row_off = slot_idx * self.hidden_dim * 4;
                    if let Some(dir_bytes) = tel
                        .rank0_store
                        .get("obs_steer_ablate_dirs")
                        .and_then(|b| b.get(row_off..row_off + self.hidden_dim * 4))
                    {
                        let u0 = f32::from_le_bytes(dir_bytes[0..4].try_into().unwrap());
                        let u1 = if self.hidden_dim > 1 {
                            f32::from_le_bytes(dir_bytes[4..8].try_into().unwrap())
                        } else {
                            0.0
                        };
                        1.5 * u0 * u0 + 0.05 * u1 * u1
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                let mut plps = Vec::with_capacity(targets.len());
                for (pos_idx, &t) in targets.iter().enumerate() {
                    if t < 0 {
                        plps.push(None);
                    } else {
                        let tok = t as u32;
                        let base_lp = -0.5_f32 - 0.1_f32 * ((tok % 5) as f32);
                        let alt1 = ((tok + 1) % (self.vocab_size as u32)).max(1);
                        let alt2 = ((tok + 2) % (self.vocab_size as u32)).max(1);
                        let (lp, rank, top) = if steer_shift.abs() > 1e-6 {
                            let scale = steer_shift.abs();
                            let shifted_lp = base_lp - scale * (0.25 + 0.15 * ((pos_idx % 3) as f32));
                            let alt1_lp = -0.25_f32;
                            let alt2_lp = -2.2_f32;
                            if pos_idx % 2 == 0 {
                                let mut pairs = vec![(alt1, alt1_lp), (tok, shifted_lp), (alt2, alt2_lp)];
                                pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                                let r = pairs.iter().position(|&(id, _)| id == tok).unwrap_or(1) as u32 + 1;
                                (shifted_lp, r, pairs)
                            } else {
                                let mut pairs = vec![(tok, shifted_lp), (alt1, shifted_lp - 0.4), (alt2, alt2_lp)];
                                pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                                (shifted_lp, 1, pairs)
                            }
                        } else {
                            let eff_lp = base_lp - ablate_penalty;
                            let alt1_lp = eff_lp - 0.7;
                            let alt2_lp = eff_lp - 1.5;
                            (
                                eff_lp,
                                1,
                                vec![(tok, eff_lp), (alt1, alt1_lp), (alt2, alt2_lp)],
                            )
                        };
                        plps.push(Some(PromptLogprobs {
                            value: TokenLogprobs {
                                token: tok,
                                logprob: lp,
                                top,
                            },
                            rank,
                        }));
                    }
                }
                comp_prompt_logprobs = Some(plps);

                if probe_on {
                    let pos_start = Self::read_i32_store(&tel.rank0_store, "obs_probe_pos_start", 0)
                        .max(0) as usize;
                    let cap_final =
                        Self::read_i32_store(&tel.rank0_store, "obs_probe_capture_final", 0) != 0;
                    let patch_meta = [
                        Self::read_i32_store(&tel.rank0_store, "obs_patch_meta", 0),
                        Self::read_i32_store(&tel.rank0_store, "obs_patch_meta", 1),
                        Self::read_i32_store(&tel.rank0_store, "obs_patch_meta", 2),
                        Self::read_i32_store(&tel.rank0_store, "obs_patch_meta", 3),
                        Self::read_i32_store(&tel.rank0_store, "obs_patch_meta", 4),
                    ];
                    let patch_scale = tel
                        .rank0_store
                        .get("obs_patch_params")
                        .and_then(|b| b.get(0..4))
                        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                        .unwrap_or(0.0);
                    let patch_vec: Vec<f32> = tel
                        .rank0_store
                        .get("obs_patch_vec")
                        .map(|b| {
                            b.chunks_exact(4)
                                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                                .collect()
                        })
                        .unwrap_or_else(|| vec![0.0; self.hidden_dim]);
                    let layer_mask: Vec<i32> = (0..self.num_layers)
                        .map(|l| Self::read_i32_store(&tel.rank0_store, "obs_probe_layer_mask", l))
                        .collect();
                    let q_len = active_rows.first().map_or(0, |(_, _, q)| *q);
                    let total_layer_bytes =
                        self.num_layers * self.probe_max_tokens * self.hidden_dim * 2;
                    let layers_buf = tel
                        .rank0_store
                        .entry("obs_probe_layers".to_owned())
                        .or_insert_with(|| vec![0u8; total_layer_bytes]);
                    for l in 0..self.num_layers {
                        if layer_mask[l] == 0 {
                            continue;
                        }
                        for pos in pos_start..q_len.min(pos_start + self.probe_max_tokens) {
                            let win = pos - pos_start;
                            let mut row_vals = vec![0.0_f32; self.hidden_dim];
                            for (d, slot_val) in row_vals.iter_mut().enumerate() {
                                let mut v = (l as f32) * 0.25
                                    + (pos as f32) * 0.5
                                    + (d as f32) * 0.125
                                    + steer_shift * 0.35;
                                if patch_on
                                    && (l as i32) >= patch_meta[0]
                                    && (l as i32) <= patch_meta[1]
                                    && (pos as i32) == patch_meta[2]
                                {
                                    v += patch_scale * patch_vec[d];
                                }
                                *slot_val = v;
                            }
                            let enc = encode_bf16_vec(&row_vals);
                            let off = (l * self.probe_max_tokens + win) * self.hidden_dim * 2;
                            layers_buf[off..off + enc.len()].copy_from_slice(&enc);
                        }
                    }
                    if cap_final {
                        let final_bytes = self.probe_max_tokens * self.hidden_dim * 2;
                        let final_buf = tel
                            .rank0_store
                            .entry("obs_probe_final".to_owned())
                            .or_insert_with(|| vec![0u8; final_bytes]);
                        for pos in pos_start..q_len.min(pos_start + self.probe_max_tokens) {
                            let win = pos - pos_start;
                            let mut row_vals = vec![0.0_f32; self.hidden_dim];
                            for (d, slot_val) in row_vals.iter_mut().enumerate() {
                                let mut v = 10.0 + (pos as f32) * 0.5 + (d as f32) * 0.25;
                                if patch_on && (pos as i32) == patch_meta[2] {
                                    v += patch_scale * patch_vec[d];
                                }
                                *slot_val = v;
                            }
                            let enc = encode_bf16_vec(&row_vals);
                            let off = win * self.hidden_dim * 2;
                            final_buf[off..off + enc.len()].copy_from_slice(&enc);
                        }
                    }
                }
            }

            // Live tap capture when `obs_tap_enable == 1` on text forward graphs.
            let skip_prefill_tap = tel.skip_tap_write_on_prefill && kind.is_prefill();
            if matches!(
                kind,
                GraphKind::Prefill
                    | GraphKind::TerminalPrefill
                    | GraphKind::ScoredPrefill
                    | GraphKind::Decode
                    | GraphKind::Speculative
                    | GraphKind::Mixed
            ) && !skip_prefill_tap
                && Self::read_i32_store(&tel.rank0_store, "obs_tap_enable", 0) != 0
            {
                tel.rank0_store.insert(
                    "obs_tap_written_seq".to_owned(),
                    (fence.0 as i64).to_le_bytes().to_vec(),
                );
                let row_bytes = 8 * self.hidden_dim * 2;
                let total_bytes = self.manifest.request_capacity() * row_bytes;
                let tap_buf = tel
                    .rank0_store
                    .entry("obs_tap_buf".to_owned())
                    .or_insert_with(|| vec![0u8; total_bytes]);
                for &(row_idx, _, _) in &active_rows {
                    let vals: Vec<f32> = (0..8 * self.hidden_dim)
                        .map(|i| (fence.0 as f32) * 0.25 + (i as f32) * 0.0625)
                        .collect();
                    let enc = encode_bf16_vec(&vals);
                    let off = row_idx * row_bytes;
                    tap_buf[off..off + row_bytes].copy_from_slice(&enc);
                }
            }

            self.outstanding.push_back(FrameCompletion {
                fence,
                graph_index: graph,
                timing: ExecutionTiming::default(),
                records: records.into(),
                logprobs: comp_logprobs,
                prompt_logprobs: comp_prompt_logprobs,
                proposal_confidence: None,
                speculative_survival: None,
                outputs: Vec::new(),
                video_outputs: Vec::new(),
            });
            Ok(Some(fence))
        }
        fn poll(&mut self) -> Result<Option<FrameCompletion>> {
            if self.hold_all.load(Ordering::Acquire) {
                return Ok(None);
            }
            if let Some(front) = self.outstanding.front()
                && self.manifest.graphs[front.graph_index].kind == GraphKind::ScoredPrefill
                && self.hold_scored.load(Ordering::Acquire)
            {
                return Ok(None);
            }
            let comp = self.outstanding.pop_front();
            if let Some(ref c) = comp {
                let mut tel = self.telemetry.lock().unwrap();
                if let Some(target_tok) = tel.pause_after_token
                    && c.records.iter().any(|r| r.token_id == target_tok)
                {
                    tel.pause_after_token = None;
                    self.hold_all.store(true, Ordering::Release);
                }
            }
            Ok(comp)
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
            assert_eq!(self.outstanding.len(), 0);
            assert_eq!(per_rank.len(), self.world_size);
            let mut tel = self.telemetry.lock().unwrap();
            for upload in &per_rank[0] {
                let desc = self.manifest.buffer(&upload.buffer)?;
                let buf = tel
                    .rank0_store
                    .entry(upload.buffer.clone())
                    .or_insert_with(|| vec![0u8; desc.nbytes]);
                buf[upload.offset..upload.offset + upload.bytes.len()]
                    .copy_from_slice(&upload.bytes);
                if upload.buffer == "obs_patch_vec" {
                    let vec: Vec<f32> = upload
                        .bytes
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                        .collect();
                    tel.last_patch_vec_uploaded = Some(vec);
                }
                if upload.buffer == "obs_patch_meta" && upload.bytes.len() == 20 {
                    let meta = [
                        i32::from_le_bytes(upload.bytes[0..4].try_into().unwrap()),
                        i32::from_le_bytes(upload.bytes[4..8].try_into().unwrap()),
                        i32::from_le_bytes(upload.bytes[8..12].try_into().unwrap()),
                        i32::from_le_bytes(upload.bytes[12..16].try_into().unwrap()),
                        i32::from_le_bytes(upload.bytes[16..20].try_into().unwrap()),
                    ];
                    if meta != [0; 5] {
                        tel.last_patch_meta_armed = Some(meta);
                    }
                }
            }
            tel.upload_history.push(per_rank);
            Ok(())
        }
        fn read_rank0_buffer(
            &mut self,
            buffer: &str,
            offset: usize,
            nbytes: usize,
        ) -> Result<Vec<u8>> {
            let desc = self.manifest.buffer(buffer)?;
            let mut tel = self.telemetry.lock().unwrap();
            *tel.read_counts.entry(buffer.to_owned()).or_insert(0) += 1;
            Ok(tel
                .rank0_store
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

    fn test_observatory_fixture(
        world_size: usize,
        with_obs_buffers: bool,
        with_lp_token_ids: bool,
    ) -> (
        Arc<HttpState>,
        Arc<ModelRuntime>,
        Arc<Mutex<MockObsTelemetry>>,
        Arc<AtomicBool>,
    ) {
        let (state, runtime, telemetry, hold_scored, _hold_all) =
            test_observatory_fixture_ext(world_size, with_obs_buffers, with_lp_token_ids, None);
        (state, runtime, telemetry, hold_scored)
    }

    fn test_observatory_fixture_ext(
        world_size: usize,
        with_obs_buffers: bool,
        with_lp_token_ids: bool,
        spec_width: Option<usize>,
    ) -> (
        Arc<HttpState>,
        Arc<ModelRuntime>,
        Arc<Mutex<MockObsTelemetry>>,
        Arc<AtomicBool>,
        Arc<AtomicBool>,
    ) {
        use crate::execution::{
            InputBinding, LOGPROB_FIELDS, MAX_LOGPROB_TOKEN_IDS, MAX_TOP_LOGPROBS, PROMPT_FIELDS,
        };
        use crate::frontend::{
            Asset, Frontend, FrontendAssets, FrontendSettings, PromptEncoder, TemplateEncoding,
            TokenizerSettings,
        };
        use crate::scheduler::SchedulerLimits;

        let num_layers = 4usize;
        let probe_max_tokens = 32usize;
        let hidden_dim = 8usize;
        let vocab_size = 128usize;
        let req_slots = 4usize;
        let chunk_size = 64usize;

        let mut config = ModelConfig {
            completion_token_capacity: 16,
            max_top_logprobs: MAX_TOP_LOGPROBS,
            logprob_token_id_capacity: if with_lp_token_ids {
                MAX_LOGPROB_TOKEN_IDS
            } else {
                0
            },
            prepared_sequence_tokens: 4096,
            contract: crate::model::PreparedContract {
                vocabulary: vocab_size,
                input_vocabulary: vocab_size,
                ..crate::model::testing::metadata()
            },
            identity: [0; 32],
            model_id: "test-observatory-model".into(),
            limits: SchedulerLimits {
                request_slots: req_slots,
                max_active: 3,
                max_sequence_tokens: 4096,
                prefill_chunk_size: chunk_size,
                pages: 32,
                snapshots: 8,
            },
            eos_token_ids: vec![2],
            sampling_ranges: Default::default(),
            sampling_defaults: SamplingParameters::default(),
            max_new_tokens: 64,
            speculative_widths: match spec_width {
                Some(w) => vec![1, w],
                None => vec![],
            },
            speculative_fixed_width: spec_width,
            speculative_token_capacity: 64,
            decode_weight_bytes: 0,
            device_pages: None,
        };
        if let Some(w) = spec_width {
            // Speculative-only decode core: retain width 1 and width `w` Speculative graphs and
            // drop plain Decode so both multi-token speculation and `disable_speculation` (width 1)
            // are exercised through the real scheduler.
            config.contract.graphs.retain(|g| {
                if g.kind == crate::model::contract::GraphOperation::Decode {
                    return false;
                }
                if g.kind == crate::model::contract::GraphOperation::Speculative {
                    let parsed_w = g
                        .graph
                        .rsplit('-')
                        .next()
                        .and_then(|s| s.parse::<usize>().ok());
                    return parsed_w == Some(1) || parsed_w == Some(w);
                }
                true
            });
        } else {
            // Drop Speculative graphs to keep deterministic single-token decode in tests.
            config
                .contract
                .graphs
                .retain(|g| g.kind != crate::model::contract::GraphOperation::Speculative);
        }
        // Add a batch-1 ScoredPrefill graph cloned from Prefill-1-1.
        let mut scored_graph = config
            .contract
            .graphs
            .iter()
            .find(|g| g.graph == "Prefill-1-1")
            .unwrap()
            .clone();
        scored_graph.graph = "ScoredPrefill-1-1".into();
        scored_graph.kind = crate::model::contract::GraphOperation::ScoredPrefill;
        scored_graph.inputs.push(crate::model::testing::binding(
            "prompt_target_tokens",
            crate::model::contract::ValueSource::PromptTargetToken,
            crate::model::contract::InputIndexing::PackedToken,
            0,
            -1,
        ));
        config.contract.graphs.push(scored_graph);

        let mut manifest = crate::model::testing::manifest(&config);
        // Fix prompt_target_tokens dtype/size to Int32 [chunk_size] as required by manifest.validate().
        if let Some(pt) = manifest
            .buffers
            .iter_mut()
            .find(|b| b.name == "prompt_target_tokens")
        {
            pt.dtype = Dtype::Int32;
            pt.shape = vec![chunk_size];
            pt.strides = vec![1];
            pt.nbytes = chunk_size * 4;
        }
        for graph in &mut manifest.graphs {
            if graph.kind == GraphKind::ScoredPrefill {
                graph.token_capacity = chunk_size;
            }
            for b in &mut graph.input_bindings {
                if b.buffer_name == "prompt_target_tokens" {
                    b.nbytes = chunk_size * 4;
                }
            }
        }
        let mut next_addr = manifest
            .buffers
            .iter()
            .map(|b| b.address + b.nbytes)
            .max()
            .unwrap_or(0x10000)
            .next_multiple_of(4096);
        let mut extra_bufs = vec![buf_desc(
            "prompt_logprobs",
            Dtype::Int32,
            vec![2, chunk_size, PROMPT_FIELDS],
        )];
        if with_lp_token_ids {
            if let Some(cl) = manifest
                .buffers
                .iter_mut()
                .find(|b| b.name == "completion_logprobs")
            {
                let widened = buf_desc(
                    "completion_logprobs",
                    Dtype::Int32,
                    vec![2, req_slots, config.completion_token_capacity, LOGPROB_FIELDS],
                );
                cl.shape = widened.shape;
                cl.strides = widened.strides;
                cl.nbytes = widened.nbytes;
                cl.address = next_addr;
                next_addr = (next_addr + cl.nbytes).next_multiple_of(4096);
            }
            let ids_buf = buf_desc(
                "logprob_token_ids",
                Dtype::Int32,
                vec![req_slots, MAX_LOGPROB_TOKEN_IDS],
            );
            let counts_buf = buf_desc("logprob_token_id_counts", Dtype::Int32, vec![req_slots]);
            let ids_host = manifest.input_frame_bytes.next_multiple_of(8);
            let counts_host = (ids_host + ids_buf.nbytes).next_multiple_of(8);
            manifest.input_frame_bytes = (counts_host + counts_buf.nbytes).next_multiple_of(8);
            for graph in &mut manifest.graphs {
                if graph.kind.samples() {
                    graph.input_bindings.push(InputBinding {
                        buffer_name: "logprob_token_ids".into(),
                        host_offset: ids_host,
                        nbytes: ids_buf.nbytes,
                    });
                    graph.input_bindings.push(InputBinding {
                        buffer_name: "logprob_token_id_counts".into(),
                        host_offset: counts_host,
                        nbytes: counts_buf.nbytes,
                    });
                }
            }
            extra_bufs.push(ids_buf);
            extra_bufs.push(counts_buf);
        }
        extra_bufs.extend(build_steering_buffers(num_layers, 4, hidden_dim));
        if with_obs_buffers {
            extra_bufs.extend(build_observatory_buffers(
                req_slots,
                num_layers,
                probe_max_tokens,
                hidden_dim,
                vocab_size,
            ));
        }
        for buf in &mut extra_bufs {
            buf.address = next_addr;
            next_addr = (next_addr + buf.nbytes).next_multiple_of(4096);
        }
        manifest.buffers.extend(extra_bufs);
        for (i, graph) in manifest.graphs.iter_mut().enumerate() {
            graph.handle = i + 1;
            graph.estimated_duration_ns = match graph.kind {
                GraphKind::Snapshot | GraphKind::Restore => 10,
                _ => 10_000,
            };
        }

        static OBS_TOK_SERIAL: AtomicUsize = AtomicUsize::new(0);
        let tok_dir = std::env::temp_dir().join(format!(
            "flare-obs-test-tok-{}-{}",
            std::process::id(),
            OBS_TOK_SERIAL.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&tok_dir).unwrap();
        let tok_path = tok_dir.join("tokenizer.json");
        let mut vocab: serde_json::Map<String, Value> = (0u32..120)
            .map(|i| (char::from(i as u8).to_string(), Value::from(i)))
            .collect();
        vocab.insert("<bos>".into(), Value::from(1u32));
        vocab.insert("<eos>".into(), Value::from(2u32));
        vocab.insert("<think>".into(), Value::from(120u32));
        vocab.insert("</think>".into(), Value::from(121u32));
        let tok_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                { "id": 1, "content": "<bos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
                { "id": 2, "content": "<eos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
                { "id": 120, "content": "<think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
                { "id": 121, "content": "</think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true }
            ],
            "normalizer": null,
            "pre_tokenizer": {
                "type": "Split",
                "pattern": { "Regex": "." },
                "behavior": "Isolated",
                "invert": false
            },
            "post_processor": null,
            "decoder": { "type": "Fuse" },
            "model": {
                "type": "WordLevel",
                "vocab": vocab,
                "unk_token": "?"
            }
        });
        let raw = serde_json::to_vec(&tok_json).unwrap();
        let digest = format!("{:x}", Sha256::digest(&raw));
        std::fs::write(&tok_path, &raw).unwrap();
        let chat_template = "{% for m in messages %}{{ m.role }}:{{ m.content }}\n{% mark %}{% endfor %}{% if add_generation_prompt %}assistant:{% if enable_thinking %}<think>{% endif %}{% endif %}";
        let tpl_path = tok_dir.join("chat_template.jinja");
        let tpl_digest = format!("{:x}", Sha256::digest(chat_template.as_bytes()));
        std::fs::write(&tpl_path, chat_template.as_bytes()).unwrap();
        let mut tokens = TokenizerSettings::default();
        tokens.bos_token = Some("<bos>".into());
        tokens.eos_token = Some("<eos>".into());
        let settings = FrontendSettings {
            prompt_encoder: PromptEncoder::Jinja,
            image_placeholder_token_id: None,
            tokenizer: tokens.clone(),
            eos_token_ids: vec![2],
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
                    tokens,
                    chat_template: Some(Asset {
                        path: tpl_path,
                        sha256: tpl_digest,
                        range: None,
                    }),
                },
                serde_json::Map::new(),
                &settings,
            )
            .unwrap(),
        );
        let _ = std::fs::remove_dir_all(&tok_dir);

        let capabilities = Arc::new(
            crate::model::CoreCapabilities::from_contract(&config.contract, &manifest).unwrap(),
        );
        let telemetry = Arc::new(Mutex::new(MockObsTelemetry::default()));
        let hold_scored = Arc::new(AtomicBool::new(false));
        let hold_all = Arc::new(AtomicBool::new(false));
        let tel_clone = Arc::clone(&telemetry);
        let hold_clone = Arc::clone(&hold_scored);
        let hold_all_clone = Arc::clone(&hold_all);
        let runtime = Arc::new(
            ModelRuntime::start_with_executor(
                manifest.clone(),
                config.clone(),
                16,
                128,
                frontend.clone(),
                crate::scheduler::PolicyConfig::default(),
                crate::scheduler::DiffusionPolicyConfig::default(),
                move |m| {
                    let cap = m.request_capacity();
                    Ok(MockObservatoryExecutor {
                        manifest: m,
                        world_size,
                        num_layers,
                        probe_max_tokens,
                        hidden_dim,
                        vocab_size,
                        next_fence: 1,
                        outstanding: VecDeque::new(),
                        slot_consumed: vec![0; cap],
                        slot_generated: vec![0; cap],
                        hold_scored: hold_clone,
                        hold_all: hold_all_clone,
                        telemetry: tel_clone,
                    })
                },
            )
            .unwrap(),
        );

        let overlay_geom = OverlayGeometry::discover(
            runtime.manifest_buffers(),
            runtime.world_size(),
            runtime.config().contract.vocabulary,
        )
        .unwrap();
        let overlays = Arc::new(OverlayManager::new(overlay_geom, None, || Ok(None)).unwrap());
        let obs_geom = ObservatoryGeometry::discover(
            runtime.manifest_buffers(),
            runtime.max_resume_batch(),
            runtime.has_scored_prefill(),
        )
        .unwrap();
        let observatory = ObservatoryState::new(obs_geom, Arc::clone(runtime.tap_hub()));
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
            ingress_slots: Arc::new(tokio::sync::Semaphore::new(16)),
            control_slots: Arc::new(tokio::sync::Semaphore::new(16)),
            telemetry_slots: Arc::new(tokio::sync::Semaphore::new(16)),
            websockets: Arc::default(),
            max_body_bytes: 1024 * 1024,
            frontend_capacity: 2,
            ingress_capacity: 16,
            run: super::super::run_id(),
            ids: Default::default(),
            api_key: None,
            allowed_origins: Vec::new(),
            admin_api_key: Some(TEST_OBS_ADMIN_KEY.to_owned()),
            allow_unauthenticated_admin: false,
            owner_header: None,
            enable_grpc_continuations: false,
            videos: None,
            voice_store: None,
            responses: Arc::new(super::super::responses::ResponseStore::default()),
            continuations: Arc::new(super::super::continuations::ContinuationStore::default()),
            served_names: Vec::new(),
            thinking_token_budget: None,
            thinking_loop_guard: crate::server::ThinkingLoopGuardMode::Off,
            alias_thinking_loop_guards: std::collections::BTreeMap::new(),
            context_hint: String::new(),
            capacity_hint: String::new(),
            response_model: config.model_id.clone(),
            aliases,
            overlays,
            observatory,
            started: Instant::now(),
            generated: Mutex::new(VecDeque::new()),
            accepting: Mutex::new(true),
            sleep_paused_admission: AtomicBool::new(false),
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
        (state, runtime, telemetry, hold_scored, hold_all)
    }

    const TEST_OBS_ADMIN_KEY: &str = "test-observatory-admin-key";

    fn http_request_bytes_with_auth(
        addr: std::net::SocketAddr,
        method: &str,
        path: &str,
        content_type: Option<&str>,
        auth_header: Option<&str>,
        body: &[u8],
    ) -> (u16, HashMap<String, String>, Vec<u8>) {
        let mut sock = TcpStream::connect(addr).unwrap();
        sock.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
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
        let split = resp
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("HTTP response separator");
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
        let body_bytes = resp[split + 4..].to_vec();
        (status, headers, body_bytes)
    }

    fn http_request_bytes(
        addr: std::net::SocketAddr,
        method: &str,
        path: &str,
        content_type: Option<&str>,
        body: &[u8],
    ) -> (u16, HashMap<String, String>, Vec<u8>) {
        let auth = format!("Bearer {TEST_OBS_ADMIN_KEY}");
        http_request_bytes_with_auth(addr, method, path, content_type, Some(&auth), body)
    }

    async fn http_req_with_auth(
        addr: std::net::SocketAddr,
        method: &str,
        path: &str,
        content_type: Option<&str>,
        auth_header: Option<&str>,
        body: &[u8],
    ) -> (u16, HashMap<String, String>, Vec<u8>) {
        let method = method.to_owned();
        let path = path.to_owned();
        let content_type = content_type.map(str::to_owned);
        let auth_header = auth_header.map(str::to_owned);
        let body = body.to_vec();
        tokio::task::spawn_blocking(move || {
            http_request_bytes_with_auth(
                addr,
                &method,
                &path,
                content_type.as_deref(),
                auth_header.as_deref(),
                &body,
            )
        })
        .await
        .unwrap()
    }

    async fn http_req(
        addr: std::net::SocketAddr,
        method: &str,
        path: &str,
        content_type: Option<&str>,
        body: &[u8],
    ) -> (u16, HashMap<String, String>, Vec<u8>) {
        let method = method.to_owned();
        let path = path.to_owned();
        let content_type = content_type.map(str::to_owned);
        let body = body.to_vec();
        tokio::task::spawn_blocking(move || {
            http_request_bytes(addr, &method, &path, content_type.as_deref(), &body)
        })
        .await
        .unwrap()
    }

    fn parse_framed_binary(raw: &[u8]) -> (Value, Vec<f32>) {
        assert!(raw.len() >= 4, "framed binary too short");
        let hdr_len = u32::from_le_bytes(raw[0..4].try_into().unwrap()) as usize;
        assert!(raw.len() >= 4 + hdr_len);
        let header: Value = serde_json::from_slice(&raw[4..4 + hdr_len]).unwrap();
        let data = &raw[4 + hdr_len..];
        assert_eq!(data.len() % 4, 0);
        let floats: Vec<f32> = data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        (header, floats)
    }

    #[tokio::test]
    async fn observatory_project_logits_multichunk_preserves_scheduler_and_resets_enable_on_error()
    {
        let (_state, runtime, telemetry, _hold) = test_observatory_fixture(2, true, true);

        // 9 vectors over Resume batch_capacity=4 -> 3 chunks (4 + 4 + 1).
        let hidden_dim = 8usize;
        let vocab_size = 128usize;
        let vecs: Vec<f32> = (0..9 * hidden_dim).map(|i| (i as f32) * 0.125).collect();
        let rt = Arc::clone(&runtime);
        let vecs_c = vecs.clone();
        let logits = tokio::task::spawn_blocking(move || rt.observatory_project_logits(&vecs_c))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(logits.len(), 9 * vocab_size);
        for r in 0..9 {
            for v in [0, 7, 15, 127] {
                let expected = vecs[r * hidden_dim + (v % hidden_dim)] * 2.0 + (v as f32) * 0.01;
                assert!(
                    (logits[r * vocab_size + v] - expected).abs() < 1e-5,
                    "mismatch at row {r} vocab {v}"
                );
            }
        }
        {
            let tel = telemetry.lock().unwrap();
            assert_eq!(tel.proj_chunks_executed, 3);
            assert_eq!(
                MockObservatoryExecutor::read_i32_store(&tel.rank0_store, "obs_proj_enable", 0),
                0,
                "obs_proj_enable must be cleared after projection"
            );
        }

        // Subsequent normal generation works with untouched scheduler.
        let prompt = build_observatory_prompt(
            runtime.config(),
            vec![1, 65, 66],
            Default::default(),
            OverlayDigest::default(),
            None,
            greedy_sampling(runtime.config()),
            1,
            false,
            false,
            PrefixCacheWritePolicy::NoStore,
            None,
            false,
            Vec::new(),
            false,
            Vec::new(),
            Vec::new(),
            None,
        );
        let (toks, _, _, _) = run_prompt_to_completion(&runtime, prompt).await.unwrap();
        assert_eq!(toks, vec![2]);

        // Inject failure on chunk 2 and prove obs_proj_enable is still reset to [0].
        {
            let mut tel = telemetry.lock().unwrap();
            tel.proj_chunks_executed = 0;
            tel.fail_proj_on_chunk = Some(2);
        }
        let rt_err = Arc::clone(&runtime);
        let err = tokio::task::spawn_blocking(move || rt_err.observatory_project_logits(&vecs))
            .await
            .unwrap();
        assert!(err.is_err());
        {
            let tel = telemetry.lock().unwrap();
            assert_eq!(
                MockObservatoryExecutor::read_i32_store(&tel.rank0_store, "obs_proj_enable", 0),
                0,
                "obs_proj_enable must unconditionally reset to 0 even after chunk failure"
            );
        }
    }

    #[tokio::test]
    async fn tap_hub_zero_tax_when_idle_toggle_lifecycle_and_live_stream_itap_itok_idle() {
        let (state, runtime, telemetry, _hold) = test_observatory_fixture(2, true, false);
        telemetry.lock().unwrap().decode_script = vec![120, 65, 121, 66, 2];

        // 1) Zero-tax check with 0 subscribers: no obs_tap_written_seq reads and blocks_following stays false.
        let p_idle = build_observatory_prompt(
            runtime.config(),
            vec![1, 65, 66],
            Default::default(),
            OverlayDigest::default(),
            None,
            greedy_sampling(runtime.config()),
            2,
            false,
            false,
            PrefixCacheWritePolicy::NoStore,
            None,
            false,
            Vec::new(),
            false,
            Vec::new(),
            Vec::new(),
            None,
        );
        let _ = run_prompt_to_completion(&runtime, p_idle).await.unwrap();
        {
            let tel = telemetry.lock().unwrap();
            assert_eq!(
                MockObservatoryExecutor::read_i32_store(&tel.rank0_store, "obs_tap_enable", 0),
                0
            );
            assert_eq!(tel.read_counts.get("obs_tap_written_seq").copied().unwrap_or(0), 0);
            assert_eq!(tel.read_counts.get("obs_tap_buf").copied().unwrap_or(0), 0);
        }
        assert!(!state.observatory.tap_hub().enabled_on_gpu());
        assert_eq!(state.observatory.tap_hub().subscriber_count(), 0);

        // 2) Mount loopback server and connect to GET /admin/observatory/taps/stream.
        let app = admin_router(state.clone());
        let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = tcp.local_addr().unwrap();
        let listener = crate::server::listener::HttpListener::with_limits(tcp, false, 16);
        let server_task = tokio::spawn(async move {
            let _ = axum::serve(
                listener,
                app.into_make_service_with_connect_info::<crate::server::listener::PeerAddr>(),
            )
            .await;
        });

        let mut sock = tokio::net::TcpStream::connect(addr).await.unwrap();
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        sock.write_all(
            format!(
                "GET /admin/observatory/taps/stream HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {TEST_OBS_ADMIN_KEY}\r\n\r\n"
            )
            .as_bytes(),
        )
        .await
        .unwrap();

        // Read HTTP response headers (wait until subscription flips obs_tap_enable = 1).
        let mut head_buf = Vec::new();
        let mut tmp = [0u8; 256];
        let body_start = loop {
            let n = tokio::time::timeout(Duration::from_secs(5), sock.read(&mut tmp))
                .await
                .unwrap()
                .unwrap();
            assert!(n > 0);
            head_buf.extend_from_slice(&tmp[..n]);
            if let Some(pos) = head_buf.windows(4).position(|w| w == b"\r\n\r\n") {
                break pos + 4;
            }
        };
        let head_str = std::str::from_utf8(&head_buf[..body_start]).unwrap();
        assert!(head_str.starts_with("HTTP/1.1 200"));
        assert!(state.observatory.tap_hub().enabled_on_gpu());
        assert_eq!(state.observatory.tap_hub().subscriber_count(), 1);
        assert_eq!(
            MockObservatoryExecutor::read_i32_store(
                &telemetry.lock().unwrap().rank0_store,
                "obs_tap_enable",
                0
            ),
            1
        );

        // 3) Run a generation while subscribed and decode chunked frames from the stream.
        let p_live = build_observatory_prompt(
            runtime.config(),
            vec![1, 65, 66],
            Default::default(),
            OverlayDigest::default(),
            None,
            greedy_sampling(runtime.config()),
            5,
            false,
            false,
            PrefixCacheWritePolicy::NoStore,
            None,
            false,
            Vec::new(),
            false,
            Vec::new(),
            Vec::new(),
            None,
        );
        let (toks, _, _, _) = run_prompt_to_completion(&runtime, p_live).await.unwrap();
        assert_eq!(toks, vec![120, 65, 121, 66, 2]);

        // Collect chunked HTTP body bytes until we see TapPhase::Idle.
        let mut raw_stream = head_buf[body_start..].to_vec();
        let mut saw_itap_decode = false;
        let mut saw_itok = false;
        let mut saw_idle = false;
        let mut saw_thinking_bit = false;

        let parse_chunks = |buf: &[u8]| -> Vec<u8> {
            let mut out = Vec::new();
            let mut cur = buf;
            while let Some(pos) = cur.windows(2).position(|w| w == b"\r\n") {
                let len_str = std::str::from_utf8(&cur[..pos]).unwrap_or("");
                let Ok(len) = usize::from_str_radix(len_str.trim(), 16) else {
                    break;
                };
                if len == 0 || cur.len() < pos + 2 + len + 2 {
                    break;
                }
                out.extend_from_slice(&cur[pos + 2..pos + 2 + len]);
                cur = &cur[pos + 2 + len + 2..];
            }
            out
        };

        let deadline = Instant::now() + Duration::from_secs(5);
        while !saw_idle && Instant::now() < deadline {
            if let Ok(Ok(n)) = tokio::time::timeout(Duration::from_millis(200), sock.read(&mut tmp)).await
                && n > 0
            {
                raw_stream.extend_from_slice(&tmp[..n]);
            }
            let decoded_payload = parse_chunks(&raw_stream);
            let mut off = 0usize;
            while off + 4 <= decoded_payload.len() {
                let flen =
                    u32::from_le_bytes(decoded_payload[off..off + 4].try_into().unwrap()) as usize;
                if off + 4 + flen > decoded_payload.len() {
                    break;
                }
                let pkt = &decoded_payload[off + 4..off + 4 + flen];
                if pkt.len() >= 4 {
                    if &pkt[0..4] == b"ITAP" && pkt.len() >= TAP_HEADER_V1_BYTES {
                        let phase = u16::from_le_bytes(pkt[6..8].try_into().unwrap());
                        let reserved = u32::from_le_bytes(pkt[28..32].try_into().unwrap());
                        if phase == TapPhase::Decode as u16 {
                            saw_itap_decode = true;
                            assert_eq!(pkt.len(), TAP_HEADER_V1_BYTES + 8 * 8 * 2);
                            if (reserved & 0x4000_0000) != 0 {
                                saw_thinking_bit = true;
                            }
                        } else if phase == TapPhase::Idle as u16 {
                            saw_idle = true;
                        }
                    } else if &pkt[0..4] == b"ITOK" && pkt.len() >= TAP_TOKEN_HEADER_V1_BYTES {
                        saw_itok = true;
                    }
                }
                off += 4 + flen;
            }
        }
        assert!(saw_itap_decode, "expected Decode ITAP packet");
        assert!(saw_itok, "expected ITOK packet");
        assert!(saw_thinking_bit, "expected thinking flag bit set on <think> token");
        assert!(saw_idle, "expected Idle ITAP packet on finish");

        // 4) Drop the client stream and verify obs_tap_enable resets 1 -> 0 automatically.
        drop(sock);
        let reset_deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < reset_deadline {
            if !state.observatory.tap_hub().enabled_on_gpu()
                && MockObservatoryExecutor::read_i32_store(
                    &telemetry.lock().unwrap().rank0_store,
                    "obs_tap_enable",
                    0,
                ) == 0
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(!state.observatory.tap_hub().enabled_on_gpu());
        assert_eq!(state.observatory.tap_hub().subscriber_count(), 0);
        assert_eq!(
            MockObservatoryExecutor::read_i32_store(
                &telemetry.lock().unwrap().rank0_store,
                "obs_tap_enable",
                0
            ),
            0,
            "disconnecting final tap subscriber must reset obs_tap_enable to 0"
        );
        server_task.abort();
    }

    #[tokio::test]
    async fn exclusive_scored_prefill_isolation_and_nostore_prefix_cache_safety() {
        let (_state, runtime, telemetry, hold_scored) = test_observatory_fixture(1, true, false);

        // Hold ScoredPrefill in flight while arming an observatory probe.
        hold_scored.store(true, Ordering::Release);
        let rt_arm = Arc::clone(&runtime);
        let arm_uploads = replicated_uploads(
            1,
            vec![
                OwnedUpload {
                    buffer: "obs_probe_enable".to_owned(),
                    offset: 0,
                    bytes: 1i32.to_le_bytes().to_vec(),
                },
                OwnedUpload {
                    buffer: "obs_patch_meta".to_owned(),
                    offset: 0,
                    bytes: [0i32, -1, -1, 0, 1]
                        .into_iter()
                        .flat_map(i32::to_le_bytes)
                        .collect(),
                },
            ],
        );
        tokio::task::spawn_blocking(move || rt_arm.arm_observatory_probe(arm_uploads))
            .await
            .unwrap()
            .unwrap();

        // Submit a normal non-scored request AND a non-probe ScoredPrefill while armed.
        // Normal request MUST complete immediately without waiting for disarm; non-probe
        // ScoredPrefill MUST be deferred until disarm!
        let normal_prompt = build_observatory_prompt(
            runtime.config(),
            vec![1, 65, 66, 67],
            Default::default(),
            OverlayDigest::default(),
            None,
            greedy_sampling(runtime.config()),
            1,
            false,
            false,
            PrefixCacheWritePolicy::Default,
            None,
            false,
            Vec::new(),
            false,
            Vec::new(),
            Vec::new(),
            None,
        );
        let user_scored_prompt = build_observatory_prompt(
            runtime.config(),
            vec![1, 65, 66, 67],
            Default::default(),
            OverlayDigest::default(),
            None,
            greedy_sampling(runtime.config()),
            0,
            true,
            false, // non-probe user ScoredPrefill
            PrefixCacheWritePolicy::NoStore,
            None,
            true,
            Vec::new(),
            false,
            Vec::new(),
            Vec::new(),
            None,
        );
        let mut user_scored_gen = runtime.generate(user_scored_prompt).unwrap();
        let (normal_toks, _, _, _) =
            run_prompt_to_completion(&runtime, normal_prompt).await.unwrap();
        assert_eq!(normal_toks, vec![2]);

        // Unhold ScoredPrefill and wait briefly: user ScoredPrefill MUST STILL NOT execute
        // while observatory_probe_armed == true!
        hold_scored.store(false, Ordering::Release);
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert_eq!(
            telemetry.lock().unwrap().scored_prefills_seen,
            0,
            "non-probe ScoredPrefill must not run while probe is armed"
        );

        // Now run an observatory_probe request (with NoStore + ephemeral salt) — it MUST run!
        let obs_probe_prompt = build_observatory_prompt(
            runtime.config(),
            vec![1, 65, 66, 67],
            Default::default(),
            OverlayDigest::default(),
            None,
            greedy_sampling(runtime.config()),
            0,
            true,
            true,
            PrefixCacheWritePolicy::NoStore,
            Some("flare-obs-ephemeral-1".to_owned()),
            true,
            Vec::new(),
            false,
            Vec::new(),
            Vec::new(),
            None,
        );
        let (_, _, _, reused) =
            run_prompt_to_completion(&runtime, obs_probe_prompt).await.unwrap();
        assert_eq!(reused, 0, "ephemeral NoStore probe must not hit shared prefix cache");
        assert_eq!(telemetry.lock().unwrap().scored_prefills_seen, 1);

        // Disarm observatory probe -> queued user ScoredPrefill runs cleanly with probe OFF.
        let rt_disarm = Arc::clone(&runtime);
        let disarm_uploads = replicated_uploads(
            1,
            vec![
                OwnedUpload {
                    buffer: "obs_probe_enable".to_owned(),
                    offset: 0,
                    bytes: 0i32.to_le_bytes().to_vec(),
                },
                OwnedUpload {
                    buffer: "obs_patch_meta".to_owned(),
                    offset: 0,
                    bytes: [0i32; 5]
                        .into_iter()
                        .flat_map(i32::to_le_bytes)
                        .collect(),
                },
            ],
        );
        tokio::task::spawn_blocking(move || rt_disarm.disarm_observatory_probe(disarm_uploads))
            .await
            .unwrap()
            .unwrap();

        let mut user_finished = false;
        while let Some(ev) = tokio::time::timeout(
            Duration::from_secs(5),
            user_scored_gen.events.recv(),
        )
        .await
        .unwrap()
        {
            if matches!(ev, GenerationEvent::Finished { .. }) {
                user_finished = true;
                break;
            }
        }
        assert!(user_finished);
        let tel = telemetry.lock().unwrap();
        assert_eq!(tel.scored_prefills_seen, 2);
        assert_eq!(
            tel.scored_prefill_saw_probe_armed,
            vec![true, false],
            "probe saw armed=true and deferred user ScoredPrefill saw armed=false"
        );
    }

    #[tokio::test]
    async fn http_admin_observatory_all_endpoints_end_to_end_and_security_gates() {
        let (state, _runtime, telemetry, _hold) = test_observatory_fixture(2, true, true);
        let app = admin_router(state.clone());
        let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = tcp.local_addr().unwrap();
        let listener = crate::server::listener::HttpListener::with_limits(tcp, false, 32);
        let server_task = tokio::spawn(async move {
            let _ = axum::serve(
                listener,
                app.into_make_service_with_connect_info::<crate::server::listener::PeerAddr>(),
            )
            .await;
        });

        // 1. GET /admin/observatory/info
        let (status, _, body) = http_req(addr, "GET", "/admin/observatory/info", None, &[]).await;
        assert_eq!(status, 200);
        let info: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(info["observatory_enabled"], true);
        assert_eq!(info["hidden_dim"], 8);
        assert_eq!(info["num_layers"], 4);
        assert_eq!(info["vocab_size"], 128);
        assert_eq!(info["world_size"], 2);
        assert_eq!(info["proj_batch_capacity"], 4);
        assert_eq!(info["probe_max_tokens"], 32);
        assert_eq!(info["logprob_token_id_capacity"], 128);
        assert_eq!(info["scored_prefill_enabled"], true);
        assert_eq!(info["vision_enabled"], false);
        assert_eq!(info["speculative_enabled"], false);
        assert_eq!(info["bos_id"], 1);
        assert_eq!(info["think_start_id"], 120);
        assert_eq!(info["think_end_id"], 121);

        // 2. POST /admin/observatory/tokenize
        let (status, _, body) = http_req(
            addr,
            "POST",
            "/admin/observatory/tokenize",
            Some("application/json"),
            br#"{"text":"AB","add_bos":true,"parse_special":true}"#,
        )
        .await;
        assert_eq!(status, 200);
        let tok: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(tok["token_ids"], json!([1, 65, 66]));

        // 3. POST /admin/observatory/detokenize
        let (status, _, body) = http_req(
            addr,
            "POST",
            "/admin/observatory/detokenize",
            Some("application/json"),
            br#"{"token_ids":[1,65,66],"skip_special":true,"per_token":true}"#,
        )
        .await;
        assert_eq!(status, 200);
        let detok: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(detok["text"], "AB");
        assert_eq!(detok["pieces"].as_array().unwrap().len(), 3);

        // 4. POST /admin/observatory/render_chat
        let (status, _, body) = http_req(
            addr,
            "POST",
            "/admin/observatory/render_chat",
            Some("application/json"),
            br#"{"messages":[{"role":"user","content":"hi"}],"enable_thinking":true}"#,
        )
        .await;
        assert_eq!(status, 200);
        let rendered: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(rendered["in_thinking"], true);
        assert!(rendered["text"].as_str().unwrap().contains("<think>"));
        assert!(!rendered["token_ids"].as_array().unwrap().is_empty());

        // 5. POST /admin/observatory/project_logits (binary + JSON)
        let input_vecs = vec![1.0_f32; 3 * 8];
        let (status, hdrs, body) = http_req(
            addr,
            "POST",
            "/admin/observatory/project_logits",
            Some("application/octet-stream"),
            &encode_f32_le(&input_vecs),
        )
        .await;
        assert_eq!(status, 200);
        assert_eq!(hdrs.get("x-obs-count").map(String::as_str), Some("3"));
        assert_eq!(hdrs.get("x-obs-vocab").map(String::as_str), Some("128"));
        assert_eq!(body.len(), 3 * 128 * 4);
        let l0 = f32::from_le_bytes(body[0..4].try_into().unwrap());
        assert!((l0 - 2.0).abs() < 1e-5);

        let json_proj = serde_json::to_vec(&json!({ "vectors": [vec![0.5_f32; 8]] })).unwrap();
        let (status, hdrs, body) = http_req(
            addr,
            "POST",
            "/admin/observatory/project_logits",
            Some("application/json"),
            &json_proj,
        )
        .await;
        assert_eq!(status, 200);
        assert_eq!(hdrs.get("x-obs-count").map(String::as_str), Some("1"));
        assert_eq!(body.len(), 128 * 4);
        assert!((f32::from_le_bytes(body[0..4].try_into().unwrap()) - 1.0).abs() < 1e-5);

        // 6. POST /admin/observatory/extract (multi-prompt, mean_no_bos, final + layer_mix, suppress_steering)
        let extract_req = serde_json::to_vec(&json!({
            "token_id_lists": [[1, 65, 66, 67], [1, 68, 69]],
            "layers": [1, 3],
            "pool": "mean_no_bos",
            "readout": "final",
            "pos_start": 0,
            "suppress_steering": true
        }))
        .unwrap();
        let (status, _, body) = http_req(
            addr,
            "POST",
            "/admin/observatory/extract",
            Some("application/json"),
            &extract_req,
        )
        .await;
        assert_eq!(status, 200);
        let (hdr, floats) = parse_framed_binary(&body);
        assert_eq!(hdr["num_prompts"], 2);
        assert_eq!(hdr["layers"], json!([1, 3]));
        assert_eq!(hdr["token_counts"], json!([4, 3]));
        assert_eq!(floats.len(), 2 * 2 * 8);
        // Prompt 0 layer 1 positions 1,2,3 (mean_no_bos skips pos 0): d=0 -> 0.25 + mean(0.5, 1.0, 1.5) = 1.25.
        assert!((floats[0] - 1.25).abs() < 0.02);
        // Prompt 0 layer 3 (readout=final -> obs_probe_final): d=0 -> 10.0 + mean(0.5, 1.0, 1.5) = 11.0.
        assert!((floats[8] - 11.0).abs() < 0.05);
        // Verify obs_patch_meta[4] was armed=1 and cleanly reset to [0; 5] afterwards.
        {
            let tel = telemetry.lock().unwrap();
            assert_eq!(tel.last_patch_meta_armed.unwrap()[4], 1);
            for i in 0..5 {
                assert_eq!(
                    MockObservatoryExecutor::read_i32_store(&tel.rank0_store, "obs_patch_meta", i),
                    0
                );
            }
            assert_eq!(
                MockObservatoryExecutor::read_i32_store(&tel.rank0_store, "obs_probe_enable", 0),
                0
            );
        }

        // 7. POST /admin/observatory/patched_forward (rms_matched unit-RMS normalization + return_logits)
        let pf_req = serde_json::to_vec(&json!({
            "token_ids": [1, 65, 66],
            "patch_layer": 1,
            "patch_layer_end": 2,
            "patch_pos": 2,
            "patch_mode": "rms_matched",
            "delta_vec": [4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0],
            "scale": 2.0,
            "blend": 1.0,
            "capture_layers": [1, 3],
            "readout": "final",
            "return_logits": true,
            "logits_pos": 2,
            "suppress_steering": true
        }))
        .unwrap();
        let (status, _, body) = http_req(
            addr,
            "POST",
            "/admin/observatory/patched_forward",
            Some("application/json"),
            &pf_req,
        )
        .await;
        assert_eq!(status, 200);
        let (hdr, floats) = parse_framed_binary(&body);
        assert_eq!(hdr["num_tokens"], 3);
        assert_eq!(hdr["residuals_f32_count"], 2 * 3 * 8);
        assert_eq!(hdr["logits_f32_count"], 128);
        assert_eq!(floats.len(), 2 * 3 * 8 + 128);
        // rms_matched normalizes [4.0; 8] -> [1.0; 8] (unit RMS).
        {
            let tel = telemetry.lock().unwrap();
            let uploaded = tel.last_patch_vec_uploaded.as_ref().unwrap();
            assert!((uploaded[0] - 1.0).abs() < 1e-4);
            assert_eq!(
                MockObservatoryExecutor::read_i32_store(&tel.rank0_store, "obs_patch_enable", 0),
                0
            );
            assert_eq!(
                MockObservatoryExecutor::read_i32_store(&tel.rank0_store, "obs_probe_enable", 0),
                0
            );
        }

        // 7b. POST /admin/observatory/patched_forward (directional_ablate unit-L2 normalization)
        let pf_ablate = serde_json::to_vec(&json!({
            "token_ids": [1, 65, 66],
            "patch_layer": 1,
            "patch_layer_end": 2,
            "patch_pos": 1,
            "patch_mode": "directional_ablate",
            "delta_vec": [3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "scale": 1.0,
            "blend": 1.0,
            "capture_layers": [1],
            "readout": "layer_mix",
            "return_logits": false,
            "suppress_steering": false
        }))
        .unwrap();
        let (status, _, body) = http_req(
            addr,
            "POST",
            "/admin/observatory/patched_forward",
            Some("application/json"),
            &pf_ablate,
        )
        .await;
        assert_eq!(status, 200);
        let (hdr_ab, floats_ab) = parse_framed_binary(&body);
        assert_eq!(hdr_ab["logits_f32_count"], 0);
        assert_eq!(floats_ab.len(), 3 * 8);
        {
            let tel = telemetry.lock().unwrap();
            let uploaded = tel.last_patch_vec_uploaded.as_ref().unwrap();
            assert!((uploaded[0] - 0.6).abs() < 1e-4);
            assert!((uploaded[1] - 0.8).abs() < 1e-4);
            assert_eq!(
                MockObservatoryExecutor::read_i32_store(&tel.rank0_store, "obs_patch_enable", 0),
                0
            );
        }

        // 8. POST /admin/observatory/patchscope (SelfIE unit-RMS + greedy decode)
        telemetry.lock().unwrap().decode_script = vec![65, 66, 2];
        let ps_req = serde_json::to_vec(&json!({
            "prefix_ids": [1, 70],
            "placeholder_id": 71,
            "suffix_ids": [72],
            "residual": [3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0],
            "inject_layer": 2,
            "max_tokens": 4,
            "patch_scale": 1.4,
            "patch_blend": 1.0,
            "suppress_steering": true
        }))
        .unwrap();
        let (status, _, body) = http_req(
            addr,
            "POST",
            "/admin/observatory/patchscope",
            Some("application/json"),
            &ps_req,
        )
        .await;
        assert_eq!(status, 200);
        let ps: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(ps["token_ids"], json!([65, 66]));
        assert_eq!(ps["text"], "AB");
        {
            let tel = telemetry.lock().unwrap();
            let uploaded = tel.last_patch_vec_uploaded.as_ref().unwrap();
            assert!((uploaded[0] - 1.0).abs() < 1e-4);
            assert_eq!(
                MockObservatoryExecutor::read_i32_store(&tel.rank0_store, "obs_patch_enable", 0),
                0
            );
        }

        // 9a. POST /admin/observatory/decisions (native logprob_token_ids path, <= 4 unique IDs)
        telemetry.lock().unwrap().decode_script = vec![10];
        let dec_req = serde_json::to_vec(&json!({
            "prefix_ids": [1, 65, 66, 67, 68, 69, 70, 71, 72],
            "questions": [
                { "suffix_ids": [73], "option_token_ids": [[10, 12], [20]] },
                { "suffix_ids": [74], "option_token_ids": [[10], [20]] }
            ],
            "reuse_prefix": true
        }))
        .unwrap();
        let (status, _, body) = http_req(
            addr,
            "POST",
            "/admin/observatory/decisions",
            Some("application/json"),
            &dec_req,
        )
        .await;
        assert_eq!(status, 200);
        let dec: Value = serde_json::from_slice(&body).unwrap();
        let qs = dec["questions"].as_array().unwrap();
        assert_eq!(qs.len(), 2);
        assert_eq!(qs[0]["full_logsumexp"].as_f64().unwrap(), 0.0);
        let expected_lse = logsumexp_f64(&[-2.5, -3.0]);
        assert!((qs[0]["option_logits"][0].as_f64().unwrap() - expected_lse).abs() < 1e-6);
        assert!((qs[0]["option_logits"][1].as_f64().unwrap() - (-5.0)).abs() < 1e-6);

        // 9b. POST /admin/observatory/decisions (projection fallback when logprob_token_id_capacity == 0)
        {
            let (fb_state, _, _, _) = test_observatory_fixture(1, true, false);
            let fb_app = admin_router(fb_state);
            let fb_tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let fb_addr = fb_tcp.local_addr().unwrap();
            let fb_listener = crate::server::listener::HttpListener::with_limits(fb_tcp, false, 16);
            let fb_task = tokio::spawn(async move {
                let _ = axum::serve(
                    fb_listener,
                    fb_app
                        .into_make_service_with_connect_info::<crate::server::listener::PeerAddr>(),
                )
                .await;
            });
            let dec_fb_req = serde_json::to_vec(&json!({
                "prefix_ids": [1, 65],
                "questions": [
                    { "suffix_ids": [66], "option_token_ids": [[10, 11, 12], [20, 21]] }
                ],
                "reuse_prefix": false
            }))
            .unwrap();
            let (status, _, body) = http_req(
                fb_addr,
                "POST",
                "/admin/observatory/decisions",
                Some("application/json"),
                &dec_fb_req,
            )
            .await;
            assert_eq!(status, 200);
            let dec_fb: Value = serde_json::from_slice(&body).unwrap();
            assert!(dec_fb["questions"][0]["full_logsumexp"].as_f64().unwrap() > 0.0);
            fb_task.abort();
        }

        // 10. POST /admin/observatory/nll
        let nll_req = serde_json::to_vec(&json!({
            "token_ids": [1, 10, 11, 12],
            "start_pos": 1
        }))
        .unwrap();
        let (status, _, body) = http_req(
            addr,
            "POST",
            "/admin/observatory/nll",
            Some("application/json"),
            &nll_req,
        )
        .await;
        assert_eq!(status, 200);
        let nll: Value = serde_json::from_slice(&body).unwrap();
        // tok 10 -> -0.5, tok 11 -> -0.6, tok 12 -> -0.7 => mean NLL = 0.6.
        assert_eq!(nll["scored_tokens"], 3);
        assert!((nll["nll"].as_f64().unwrap() - 0.6).abs() < 1e-5);

        // 11. POST /admin/observatory/branch_steer (sustained + impulse + capture_taps + RAII restore)
        // First verify base steering starts empty (flags = 0).
        telemetry.lock().unwrap().decode_script = vec![120, 65, 121, 66, 2];
        let bs_sustained = serde_json::to_vec(&json!({
            "prefix_ids": [1, 65],
            "pins": [{
                "kind": "additive",
                "layer": 1,
                "mode": "plain",
                "vector": [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                "scale": 1.0
            }],
            "mode": "sustained",
            "max_tokens": 5,
            "temperature": 0.0,
            "capture_taps": true
        }))
        .unwrap();
        let (status, _, body) = http_req(
            addr,
            "POST",
            "/admin/observatory/branch_steer",
            Some("application/json"),
            &bs_sustained,
        )
        .await;
        assert_eq!(status, 200);
        let bs: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(bs["branch_pos"], 2);
        assert_eq!(bs["token_ids"], json!([120, 65, 121, 66]));
        assert_eq!(bs["reasoning"], "A");
        assert_eq!(bs["text"], "B");
        let taps_b64 = bs["taps_b64"].as_str().unwrap();
        let taps_raw = base64::engine::general_purpose::STANDARD
            .decode(taps_b64)
            .unwrap();
        assert_eq!(taps_raw.len(), 4 * 8 * 8 * 2);
        // Base steering must be restored to 0 on layer 1!
        assert_eq!(
            MockObservatoryExecutor::read_i32_store(
                &telemetry.lock().unwrap().rank0_store,
                "obs_steer_add_mask",
                1
            ),
            0,
            "branch_steer must restore base steering after completion"
        );

        // Impulse mode: 1 token with pin, then restore base steering and continue remaining tokens.
        telemetry.lock().unwrap().decode_script = vec![65, 66, 2];
        let bs_impulse = serde_json::to_vec(&json!({
            "prefix_ids": [1, 65],
            "pins": [{
                "kind": "ablate",
                "layer_start": 0,
                "layer_end": 1,
                "direction": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                "scale": 1.0
            }],
            "mode": "impulse",
            "max_tokens": 3,
            "temperature": 0.0,
            "capture_taps": false
        }))
        .unwrap();
        let (status, _, body) = http_req(
            addr,
            "POST",
            "/admin/observatory/branch_steer",
            Some("application/json"),
            &bs_impulse,
        )
        .await;
        assert_eq!(status, 200);
        let bsi: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(bsi["token_ids"].as_array().unwrap().len(), 3);
        assert_eq!(
            MockObservatoryExecutor::read_i32_store(
                &telemetry.lock().unwrap().rank0_store,
                "obs_steer_flags",
                0
            ),
            0,
            "impulse branch_steer must restore base ablation flags"
        );

        server_task.abort();

        // 12. Security gate: non-loopback peer AND missing ConnectInfo must fail closed with 403.
        {
            use axum::extract::ConnectInfo;
            use axum::middleware::Next;
            let non_loopback: std::net::SocketAddr = "198.51.100.10:12345".parse().unwrap();
            let spoofed_app = admin_router(state.clone()).layer(middleware::from_fn(
                move |mut req: Request, next: Next| async move {
                    req.extensions_mut()
                        .insert(ConnectInfo(crate::server::listener::PeerAddr(non_loopback)));
                    next.run(req).await
                },
            ));
            let spoof_tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let spoof_addr = spoof_tcp.local_addr().unwrap();
            let spoof_task = tokio::spawn(async move {
                let _ = axum::serve(spoof_tcp, spoofed_app).await;
            });
            let (status, _, _) =
                http_req(spoof_addr, "GET", "/admin/observatory/info", None, &[]).await;
            assert_eq!(status, 403);
            let (status, _, _) = http_req(
                spoof_addr,
                "POST",
                "/admin/observatory/project_logits",
                Some("application/json"),
                br#"{"vectors":[[0.0]]}"#,
            )
            .await;
            assert_eq!(status, 403);
            spoof_task.abort();
        }

        // 13. Core without observatory buffers returns 503 on GPU-hook endpoints, 200 on /info.
        let (no_obs_state, _, _, _) = test_observatory_fixture(1, false, false);
        let no_obs_app = admin_router(no_obs_state);
        let tcp2 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr2 = tcp2.local_addr().unwrap();
        let listener2 = crate::server::listener::HttpListener::with_limits(tcp2, false, 16);
        let server_task2 = tokio::spawn(async move {
            let _ = axum::serve(
                listener2,
                no_obs_app
                    .into_make_service_with_connect_info::<crate::server::listener::PeerAddr>(),
            )
            .await;
        });

        let (status, _, body) =
            http_req(addr2, "GET", "/admin/observatory/info", None, &[]).await;
        assert_eq!(status, 200);
        let info2: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(info2["observatory_enabled"], false);

        for (method, path, payload) in [
            ("POST", "/admin/observatory/project_logits", &b"{\"vectors\":[[0.0]]}"[..]),
            ("POST", "/admin/observatory/extract", &b"{\"token_id_lists\":[[1,2]]}"[..]),
            ("POST", "/admin/observatory/patched_forward", &b"{\"token_ids\":[1,2]}"[..]),
            ("POST", "/admin/observatory/patchscope", &b"{\"prefix_ids\":[1],\"placeholder_id\":2,\"suffix_ids\":[3],\"residual\":[0.0]}"[..]),
            ("GET", "/admin/observatory/taps/stream", &b""[..]),
        ] {
            let (st, _, _) =
                http_req(addr2, method, path, Some("application/json"), payload).await;
            assert_eq!(
                st, 503,
                "{method} {path} must return 503 when observatory buffers are absent"
            );
        }
        server_task2.abort();
    }

    #[tokio::test]
    async fn speculative_itok_precedes_itap_with_exact_positions_and_zero_reserved_accept_byte() {
        let (state, runtime, telemetry, _hold_scored, _hold_all) =
            test_observatory_fixture_ext(1, true, false, Some(4));
        {
            let mut tel = telemetry.lock().unwrap();
            // Token 0 emitted on prefill (`65`); then speculative width-4 step emits 3 tokens
            // (`66, 67, 68`), then EOS (`2`).
            tel.decode_script = vec![65, 66, 67, 68, 2];
            tel.speculative_emit_cap = Some(3);
        }

        let mut sub = state
            .observatory
            .tap_hub()
            .subscribe(Arc::clone(&runtime))
            .await
            .unwrap();

        let prompt = build_observatory_prompt(
            runtime.config(),
            vec![1, 70, 71],
            Default::default(),
            OverlayDigest::default(),
            None,
            greedy_sampling(runtime.config()),
            6,
            false,
            false,
            PrefixCacheWritePolicy::NoStore,
            None,
            false,
            Vec::new(),
            false,
            Vec::new(),
            Vec::new(),
            None,
        );
        let (toks, _, _, _) = run_prompt_to_completion(&runtime, prompt).await.unwrap();
        assert_eq!(toks, vec![65, 66, 67, 68, 2]);

        // Collect all framed packets until TapPhase::Idle.
        #[derive(Debug)]
        enum Ev {
            Itok { phase: u16, num_tokens: u16, pos: i32, ids: Vec<i32> },
            Itap {
                phase: u16,
                token_id: i32,
                pos: i32,
                spec_accepted: u16,
                spec_width: u16,
                reserved: u32,
            },
        }
        let mut events = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            let Ok(Ok(frame)) = tokio::time::timeout(Duration::from_millis(200), sub.recv()).await
            else {
                break;
            };
            let flen = u32::from_le_bytes(frame[0..4].try_into().unwrap()) as usize;
            let pkt = &frame[4..4 + flen];
            if &pkt[0..4] == b"ITOK" {
                let phase = u16::from_le_bytes(pkt[6..8].try_into().unwrap());
                let num_tokens = u16::from_le_bytes(pkt[8..10].try_into().unwrap());
                let pos = i32::from_le_bytes(pkt[12..16].try_into().unwrap());
                let ids: Vec<i32> = pkt[TAP_TOKEN_HEADER_V1_BYTES..]
                    .chunks_exact(4)
                    .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                events.push(Ev::Itok {
                    phase,
                    num_tokens,
                    pos,
                    ids,
                });
            } else if &pkt[0..4] == b"ITAP" {
                let phase = u16::from_le_bytes(pkt[6..8].try_into().unwrap());
                let token_id = i32::from_le_bytes(pkt[16..20].try_into().unwrap());
                let pos = i32::from_le_bytes(pkt[20..24].try_into().unwrap());
                let spec_accepted = u16::from_le_bytes(pkt[24..26].try_into().unwrap());
                let spec_width = u16::from_le_bytes(pkt[26..28].try_into().unwrap());
                let reserved = u32::from_le_bytes(pkt[28..32].try_into().unwrap());
                let is_idle = phase == TapPhase::Idle as u16;
                events.push(Ev::Itap {
                    phase,
                    token_id,
                    pos,
                    spec_accepted,
                    spec_width,
                    reserved,
                });
                if is_idle {
                    break;
                }
            }
        }
        drop(sub);

        // Locate the speculative 3-token Decode step (`ids == [66, 67, 68]`, start_pos = 4).
        let itok_idx = events
            .iter()
            .position(|ev| {
                matches!(
                    ev,
                    Ev::Itok { phase, num_tokens: 3, ids, .. }
                        if *phase == TapPhase::Decode as u16 && ids == &[66, 67, 68]
                )
            })
            .expect("expected 3-token speculative Decode ITOK");
        let itap_idx = events
            .iter()
            .position(|ev| {
                matches!(
                    ev,
                    Ev::Itap { phase, token_id: 66, .. } if *phase == TapPhase::Decode as u16
                )
            })
            .expect("expected speculative Decode ITAP for first emitted token 66");
        assert!(
            itok_idx < itap_idx,
            "Decode ITOK must be emitted BEFORE ITAP; events={events:?}"
        );
        match &events[itok_idx] {
            Ev::Itok { pos, .. } => assert_eq!(*pos, 6, "ITOK.pos must equal start_pos + 2"),
            _ => unreachable!(),
        }
        match &events[itap_idx] {
            Ev::Itap {
                pos,
                spec_accepted,
                spec_width,
                reserved,
                ..
            } => {
                assert_eq!(*pos, 4, "ITAP.pos must equal start_pos");
                assert_eq!(*spec_accepted, 2, "3 emitted tokens => 2 accepted drafts");
                assert_eq!(*spec_width, 3, "lane.tokens=4 => spec_width=3 drafts");
                assert_eq!(
                    (*reserved >> 16) & 0xFF,
                    0,
                    "reserved bits 16..23 must stay 0 (not acceptance pct)"
                );
            }
            _ => unreachable!(),
        }
    }

    #[tokio::test]
    async fn branch_steer_causal_prefix_impulse_kv_concurrent_user_isolation_and_tap_alignment() {
        // Use a speculative-only width-4 core to simultaneously verify `disable_speculation`
        // keeps `taps_b64` 1:1 aligned with emitted tokens!
        let (state, runtime, telemetry, _hold_scored, _hold_all) =
            test_observatory_fixture_ext(1, true, false, Some(4));

        // Mount both overlays admin routes (/admin/steering) and observatory admin routes.
        let app = super::super::overlays::admin_router(state.clone()).merge(admin_router(state.clone()));
        let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = tcp.local_addr().unwrap();
        let listener = crate::server::listener::HttpListener::with_limits(tcp, false, 32);
        let server_task = tokio::spawn(async move {
            let _ = axum::serve(
                listener,
                app.into_make_service_with_connect_info::<crate::server::listener::PeerAddr>(),
            )
            .await;
        });

        // Verify /info reflects speculative_enabled=true on speculative core.
        let (status, _, body) = http_req(addr, "GET", "/admin/observatory/info", None, &[]).await;
        assert_eq!(status, 200);
        let info: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(info["speculative_enabled"], true);

        // Configure live base steering on layer 0 via POST /admin/steering.
        let base_steer = serde_json::to_vec(&json!({
            "additives": [{
                "layer": 0,
                "mode": "plain",
                "vector": [0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                "scale": 1.0
            }]
        }))
        .unwrap();
        let (status, _, _) = http_req(
            addr,
            "POST",
            "/admin/steering",
            Some("application/json"),
            &base_steer,
        )
        .await;
        assert_eq!(status, 200);
        let base_digest_before = state
            .overlays
            .acquire_request_binding(runtime.config(), &CoreParameters::new(), &[])
            .unwrap()
            .0;
        assert!(base_digest_before.dynamic_steering_digest.is_some());

        // Subscribe an external live TapHub listener to verify branch_steer suppresses Prefill
        // and mid-impulse Idle frames while still emitting Decode taps.
        let mut live_sub = state
            .observatory
            .tap_hub()
            .subscribe(Arc::clone(&runtime))
            .await
            .unwrap();

        {
            let mut tel = telemetry.lock().unwrap();
            tel.step_observations.clear();
            tel.decode_script = vec![65, 66, 67, 2];
        }

        // Run an impulse branch_steer with 4-token prefix (`[1, 70, 71, 72]`, N=4) and pin on layer 1.
        // Concurrently submit a normal user prompt during the call to verify user requests never
        // see the branch pin and never observe a mutated `dynamic_steering_digest`.
        let bs_req = serde_json::to_vec(&json!({
            "prefix_ids": [1, 70, 71, 72],
            "pins": [{
                "kind": "additive",
                "layer": 1,
                "mode": "plain",
                "vector": [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                "scale": 1.0
            }],
            "mode": "impulse",
            "max_tokens": 4,
            "temperature": 0.0,
            "capture_taps": true
        }))
        .unwrap();
        let user_rt = Arc::clone(&runtime);
        let user_prompt = build_observatory_prompt(
            runtime.config(),
            vec![1, 80, 81],
            Default::default(),
            base_digest_before,
            None,
            greedy_sampling(runtime.config()),
            1,
            false,
            false,
            PrefixCacheWritePolicy::NoStore,
            None,
            false,
            Vec::new(),
            false,
            Vec::new(),
            Vec::new(),
            None,
        );
        let (branch_res, user_res) = tokio::join!(
            http_req(
                addr,
                "POST",
                "/admin/observatory/branch_steer",
                Some("application/json"),
                &bs_req
            ),
            run_prompt_to_completion(&user_rt, user_prompt)
        );
        let _ = user_res.unwrap();
        let (status, _, body) = branch_res;
        assert_eq!(status, 200);
        let bs: Value = serde_json::from_slice(&body).unwrap();
        // `p1` generates `65`; `p2` generates `65, 66, 67` (3 tokens, max_tokens=4 => 4 total tokens).
        let tok_ids = bs["token_ids"].as_array().unwrap();
        assert_eq!(tok_ids.len(), 4);
        let taps_raw = base64::engine::general_purpose::STANDARD
            .decode(bs["taps_b64"].as_str().unwrap())
            .unwrap();
        assert_eq!(
            taps_raw.len(),
            tok_ids.len() * 8 * 8 * 2,
            "capture_taps must stay 1:1 aligned with token_ids even on speculative core"
        );

        // Live OverlayManager dynamic_steering_digest MUST remain identical to base steering.
        let base_digest_after = state
            .overlays
            .acquire_request_binding(runtime.config(), &CoreParameters::new(), &[])
            .unwrap()
            .0;
        assert_eq!(base_digest_after, base_digest_before);

        // Verify causal step trace:
        // 1) Prefix anchor [0..3] (q_len=3) ran under base_spec (`add_mask[0]==1, add_mask[1]==0`).
        // 2) `p1` restored 3 tokens, ran q_len=1 (token N-1) under branch_spec (`add_mask[1]==1`).
        // 3) `p2` restored 4 tokens (reusing post-impulse KV at N=4!) and ran under base_spec (`add_mask[1]==0`).
        // 4) NO multi-token request with q_len >= 2 ever ran under `add_mask[1]==1`!
        {
            let tel = telemetry.lock().unwrap();
            assert!(
                tel.step_observations.iter().any(|s| s.kind.is_prefill()
                    && s.q_len == 3
                    && s.steer_add_mask[0] == 1
                    && s.steer_add_mask[1] == 0),
                "prefix [0..N-1] must prefill under base_spec; steps={:?}",
                tel.step_observations
            );
            assert!(
                tel.step_observations
                    .iter()
                    .any(|s| s.kind == GraphKind::Restore && s.restore_consumed.contains(&3)),
                "p1 must restore anchored [0..N-1] (3 tokens); steps={:?}",
                tel.step_observations
            );
            assert!(
                tel.step_observations.iter().any(|s| s.kind.is_prefill()
                    && s.q_len == 1
                    && s.steer_add_mask[0] == 1
                    && s.steer_add_mask[1] == 1),
                "p1 must run token N-1 (q_len=1) under branch_spec; steps={:?}",
                tel.step_observations
            );
            assert!(
                tel.step_observations
                    .iter()
                    .any(|s| s.kind == GraphKind::Restore && s.restore_consumed.contains(&4)),
                "impulse p2 must restore post-impulse KV at N=4; steps={:?}",
                tel.step_observations
            );
            assert!(
                !tel.step_observations.iter().any(|s| s.kind.is_prefill()
                    && s.q_len > 1
                    && s.steer_add_mask[1] == 1),
                "no multi-token prefill (including concurrent user requests) may run under branch_spec; steps={:?}",
                tel.step_observations
            );
            assert_eq!(
                MockObservatoryExecutor::read_i32_store(&tel.rank0_store, "obs_steer_add_mask", 0),
                1,
                "base layer-0 steering must remain intact"
            );
            assert_eq!(
                MockObservatoryExecutor::read_i32_store(&tel.rank0_store, "obs_steer_add_mask", 1),
                0,
                "temporary layer-1 pin must be restored to 0"
            );
        }

        // Verify live TapHub subscriber received NO Prefill packets for the branch and at most 1 Idle
        // after branch completion (no mid-impulse Idle between p1 and p2).
        let mut saw_decode_itap = false;
        let mut idle_count = 0usize;
        while let Ok(Ok(frame)) =
            tokio::time::timeout(Duration::from_millis(50), live_sub.recv()).await
        {
            let flen = u32::from_le_bytes(frame[0..4].try_into().unwrap()) as usize;
            let pkt = &frame[4..4 + flen];
            let phase = u16::from_le_bytes(pkt[6..8].try_into().unwrap());
            if &pkt[0..4] == b"ITAP" {
                if phase == TapPhase::Decode as u16 {
                    saw_decode_itap = true;
                } else if phase == TapPhase::Idle as u16 {
                    idle_count += 1;
                }
            }
        }
        assert!(saw_decode_itap);
        assert!(
            idle_count <= 2,
            "branch_steer must not emit spurious mid-impulse Idle packets (saw {idle_count})"
        );
        drop(live_sub);
        server_task.abort();
    }

    #[tokio::test]
    async fn patchscope_strips_eos_stops_on_think_and_suppresses_steering_across_all_decode_steps()
    {
        let (state, _runtime, telemetry, _hold_scored, _hold_all) =
            test_observatory_fixture_ext(1, true, false, None);
        let app =
            super::super::overlays::admin_router(state.clone()).merge(admin_router(state.clone()));
        let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = tcp.local_addr().unwrap();
        let listener = crate::server::listener::HttpListener::with_limits(tcp, false, 32);
        let server_task = tokio::spawn(async move {
            let _ = axum::serve(
                listener,
                app.into_make_service_with_connect_info::<crate::server::listener::PeerAddr>(),
            )
            .await;
        });

        // Arm live base dynamic steering on layer 0 + ablation.
        let steer_body = serde_json::to_vec(&json!({
            "additives": [{
                "layer": 0,
                "mode": "plain",
                "vector": [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                "scale": 1.0
            }],
            "ablations": [{
                "direction": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                "layer_start": 0,
                "layer_end": 1,
                "stream_mask": 15,
                "betas": [1.0, 1.0, 1.0, 1.0]
            }]
        }))
        .unwrap();
        let (status, _, _) = http_req(
            addr,
            "POST",
            "/admin/steering",
            Some("application/json"),
            &steer_body,
        )
        .await;
        assert_eq!(status, 200);

        // 1) Multi-token patchscope with leading newline (10), "AB" (65, 66), and trailing EOS (2).
        {
            let mut tel = telemetry.lock().unwrap();
            tel.step_observations.clear();
            tel.decode_script = vec![10, 65, 66, 2];
        }
        let ps_req = serde_json::to_vec(&json!({
            "prefix_ids": [1, 70],
            "placeholder_id": 71,
            "suffix_ids": [72],
            "residual": [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0],
            "inject_layer": 1,
            "max_tokens": 6,
            "suppress_steering": true
        }))
        .unwrap();
        let (status, _, body) = http_req(
            addr,
            "POST",
            "/admin/observatory/patchscope",
            Some("application/json"),
            &ps_req,
        )
        .await;
        assert_eq!(status, 200);
        let ps: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(ps["token_ids"], json!([10, 65, 66]));
        assert_eq!(ps["text"], "AB", "leading newline and trailing <eos> must be stripped");
        {
            let tel = telemetry.lock().unwrap();
            let fwd_steps: Vec<&MockStepObs> = tel
                .step_observations
                .iter()
                .filter(|s| matches!(s.kind, GraphKind::ScoredPrefill | GraphKind::Decode))
                .collect();
            assert!(
                fwd_steps.len() >= 3,
                "expected ScoredPrefill + multiple Decode steps; got {fwd_steps:?}"
            );
            for step in &fwd_steps {
                assert_eq!(
                    step.steer_flags, [0, 0],
                    "obs_steer_flags must be [0, 0] across EVERY patchscope step ({step:?})"
                );
            }
            // Base steering must be fully restored after patchscope finishes.
            assert_eq!(
                MockObservatoryExecutor::read_i32_store(&tel.rank0_store, "obs_steer_flags", 0),
                1
            );
            assert_eq!(
                MockObservatoryExecutor::read_i32_store(&tel.rank0_store, "obs_steer_flags", 1),
                1
            );
            assert_eq!(
                MockObservatoryExecutor::read_i32_store(&tel.rank0_store, "obs_steer_add_mask", 0),
                1
            );
            assert_eq!(
                MockObservatoryExecutor::read_i32_store(&tel.rank0_store, "obs_patch_enable", 0),
                0
            );
        }

        // 2) Patchscope automatically stops on `<think>` (token 120).
        {
            let mut tel = telemetry.lock().unwrap();
            tel.decode_script = vec![65, 120, 66, 2];
        }
        let (status, _, body) = http_req(
            addr,
            "POST",
            "/admin/observatory/patchscope",
            Some("application/json"),
            &ps_req,
        )
        .await;
        assert_eq!(status, 200);
        let ps2: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(ps2["token_ids"], json!([65]));
        assert_eq!(ps2["text"], "A");

        server_task.abort();
    }

    #[tokio::test]
    async fn tap_hub_subscribe_async_cancellation_rolls_back_gpu_enable_cleanly() {
        let (state, runtime, telemetry, _hold_scored, hold_all) =
            test_observatory_fixture_ext(1, true, false, None);

        // Hold an in-flight frame so `set_tap_enable(true)` blocks in `drain_in_flight_frames`.
        hold_all.store(true, Ordering::Release);
        let inflight_prompt = build_observatory_prompt(
            runtime.config(),
            vec![1, 65, 66],
            Default::default(),
            OverlayDigest::default(),
            None,
            greedy_sampling(runtime.config()),
            1,
            false,
            false,
            PrefixCacheWritePolicy::NoStore,
            None,
            false,
            Vec::new(),
            false,
            Vec::new(),
            Vec::new(),
            None,
        );
        let mut inflight_gen = runtime.generate(inflight_prompt).unwrap();
        // Give the worker thread a moment to submit the held frame.
        tokio::time::sleep(Duration::from_millis(30)).await;

        let hub = Arc::clone(state.observatory.tap_hub());
        let rt_sub = Arc::clone(&runtime);
        let sub_task = tokio::spawn(async move { hub.subscribe(rt_sub).await });
        tokio::time::sleep(Duration::from_millis(30)).await;
        // Abort the caller mid-await while `set_tap_enable(true)` is still waiting on the frame.
        sub_task.abort();
        let _ = sub_task.await;

        // Release the held frame so the uncancellable subscribe task completes, drops the
        // returned TapSubscription immediately, and rolls `obs_tap_enable` back to 0.
        hold_all.store(false, Ordering::Release);
        while let Some(ev) = inflight_gen.events.recv().await {
            if matches!(ev, GenerationEvent::Finished { .. }) {
                break;
            }
        }

        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            if state.observatory.tap_hub().subscriber_count() == 0
                && !state.observatory.tap_hub().enabled_on_gpu()
                && MockObservatoryExecutor::read_i32_store(
                    &telemetry.lock().unwrap().rank0_store,
                    "obs_tap_enable",
                    0,
                ) == 0
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(state.observatory.tap_hub().subscriber_count(), 0);
        assert!(!state.observatory.tap_hub().enabled_on_gpu());
        assert_eq!(
            MockObservatoryExecutor::read_i32_store(
                &telemetry.lock().unwrap().rank0_store,
                "obs_tap_enable",
                0
            ),
            0,
            "aborted subscribe() must roll obs_tap_enable back to 0"
        );
    }

    #[tokio::test]
    async fn extract_multi_window_above_probe_max_tokens_and_token_major_all_tokens_layout() {
        // Fixture has probe_max_tokens = 32, hidden_dim = 8, num_layers = 4.
        // Build a 48-token prompt (`> 32`) to force 2 capture windows (`0..32`, `32..48`).
        let (state, _runtime, _telemetry, _hold) = test_observatory_fixture(1, true, false);
        let app = admin_router(state.clone());
        let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = tcp.local_addr().unwrap();
        let listener = crate::server::listener::HttpListener::with_limits(tcp, false, 16);
        let server_task = tokio::spawn(async move {
            let _ = axum::serve(
                listener,
                app.into_make_service_with_connect_info::<crate::server::listener::PeerAddr>(),
            )
            .await;
        });

        let mut prompt48 = vec![1u32];
        for i in 1..48u32 {
            prompt48.push(65 + (i % 26));
        }

        // 1) pool = "last" MUST capture token 47 (not clamped token 31!).
        let req_last = serde_json::to_vec(&json!({
            "token_id_lists": [prompt48],
            "layers": [1, 3],
            "pool": "last",
            "readout": "final",
            "pos_start": 0
        }))
        .unwrap();
        let (status, _, body) = http_req(
            addr,
            "POST",
            "/admin/observatory/extract",
            Some("application/json"),
            &req_last,
        )
        .await;
        assert_eq!(status, 200);
        let (hdr, floats) = parse_framed_binary(&body);
        assert_eq!(hdr["token_counts"], json!([48]));
        assert_eq!(floats.len(), 2 * 8);
        // Mock layer 1 at pos=47, d=0: 1*0.25 + 47*0.5 = 23.75.
        assert!((floats[0] - 23.75).abs() < 0.1, "got {}", floats[0]);
        // Mock final (layer 3) at pos=47, d=0: 10.0 + 47*0.5 = 33.5.
        assert!((floats[8] - 33.5).abs() < 0.2, "got {}", floats[8]);

        // 2) pool = "mean_no_bos" MUST average exact positions 1..48 across both windows.
        let req_mean = serde_json::to_vec(&json!({
            "token_id_lists": [prompt48],
            "layers": [1, 3],
            "pool": "mean_no_bos",
            "readout": "final",
            "pos_start": 0
        }))
        .unwrap();
        let (status, _, body) = http_req(
            addr,
            "POST",
            "/admin/observatory/extract",
            Some("application/json"),
            &req_mean,
        )
        .await;
        assert_eq!(status, 200);
        let (hdr, floats) = parse_framed_binary(&body);
        assert_eq!(hdr["token_counts"], json!([48]));
        assert_eq!(floats.len(), 2 * 8);
        // Mean of positions 1..=47 is 24.0 -> layer 1 d=0 = 0.25 + 24.0*0.5 = 12.25; final d=0 = 22.0.
        assert!((floats[0] - 12.25).abs() < 0.1, "got {}", floats[0]);
        assert!((floats[8] - 22.0).abs() < 0.15, "got {}", floats[8]);

        // 3) pool = "all_tokens" MUST emit exact token-major `[48, 2, 8]` + token_ids & token_texts.
        let req_all = serde_json::to_vec(&json!({
            "token_id_lists": [prompt48],
            "layers": [1, 3],
            "pool": "all_tokens",
            "readout": "final",
            "pos_start": 0
        }))
        .unwrap();
        let (status, _, body) = http_req(
            addr,
            "POST",
            "/admin/observatory/extract",
            Some("application/json"),
            &req_all,
        )
        .await;
        assert_eq!(status, 200);
        let (hdr, floats) = parse_framed_binary(&body);
        assert_eq!(hdr["token_counts"], json!([48]));
        assert_eq!(hdr["token_ids"].as_array().unwrap().len(), 48);
        assert_eq!(hdr["token_texts"].as_array().unwrap().len(), 48);
        assert_eq!(floats.len(), 48 * 2 * 8);
        // Check token-major indexing `[t, li, d]`:
        // t=0, li=0 (layer 1), d=0 -> 0.25; t=0, li=1 (final), d=0 -> 10.0.
        assert!((floats[0] - 0.25).abs() < 0.05);
        assert!((floats[8] - 10.0).abs() < 0.05);
        // t=47 (second window!), li=0 (layer 1), d=0 -> 23.75; t=47, li=1 (final), d=0 -> 33.5.
        let t47_base = 47 * 2 * 8;
        assert!((floats[t47_base] - 23.75).abs() < 0.1);
        assert!((floats[t47_base + 8] - 33.5).abs() < 0.2);

        server_task.abort();
    }

    #[tokio::test]
    async fn unconditional_in_thinking_mid_stream_subscribe_and_row_sharded_prefill_itok() {
        let (state, runtime, telemetry, _hold_scored, hold_all) =
            test_observatory_fixture_ext(1, true, false, None);

        // Part A: Row-sharded prefill (no `obs_tap_written_seq` write on Prefill) MUST still emit
        // Prefill ITOK without emitting a stale Prefill ITAP.
        {
            let mut tel = telemetry.lock().unwrap();
            tel.skip_tap_write_on_prefill = true;
            tel.decode_script = vec![65, 2];
        }
        let mut sub = state
            .observatory
            .tap_hub()
            .subscribe(Arc::clone(&runtime))
            .await
            .unwrap();
        let p_prefill = build_observatory_prompt(
            runtime.config(),
            vec![1, 70, 71, 72],
            Default::default(),
            OverlayDigest::default(),
            None,
            greedy_sampling(runtime.config()),
            2,
            false,
            false,
            PrefixCacheWritePolicy::NoStore,
            None,
            false,
            Vec::new(),
            false,
            Vec::new(),
            Vec::new(),
            None,
        );
        let _ = run_prompt_to_completion(&runtime, p_prefill).await.unwrap();

        let mut saw_prefill_itok = false;
        let mut saw_prefill_itap = false;
        let mut saw_decode_itap = false;
        while let Ok(Ok(frame)) = tokio::time::timeout(Duration::from_millis(200), sub.recv()).await
        {
            let flen = u32::from_le_bytes(frame[0..4].try_into().unwrap()) as usize;
            let pkt = &frame[4..4 + flen];
            let phase = u16::from_le_bytes(pkt[6..8].try_into().unwrap());
            if &pkt[0..4] == b"ITOK" && phase == TapPhase::Prefill as u16 {
                saw_prefill_itok = true;
            } else if &pkt[0..4] == b"ITAP" {
                if phase == TapPhase::Prefill as u16 {
                    saw_prefill_itap = true;
                } else if phase == TapPhase::Decode as u16 {
                    saw_decode_itap = true;
                } else if phase == TapPhase::Idle as u16 {
                    break;
                }
            }
        }
        assert!(
            saw_prefill_itok,
            "row-sharded prefill without obs_tap_written_seq must still emit ITOK"
        );
        assert!(
            !saw_prefill_itap,
            "row-sharded prefill without obs_tap_written_seq must NOT emit stale Prefill ITAP"
        );
        assert!(saw_decode_itap, "subsequent Decode step must emit ITAP");
        drop(sub);

        // Wait for subscriber drop cleanup to reset `obs_tap_enable = 0`.
        let deadline = Instant::now() + Duration::from_secs(5);
        while state.observatory.tap_hub().enabled_on_gpu() && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(!state.observatory.tap_hub().enabled_on_gpu());

        // Part B: Mid-generation subscribe after `<think>` (120) was emitted while 0 subscribers
        // were connected MUST immediately report `in_thinking == true` on the very next ITAP.
        {
            let mut tel = telemetry.lock().unwrap();
            tel.skip_tap_write_on_prefill = false;
            tel.pause_after_token = Some(120);
            // Step 0 (prefill) emits `<think>` (120) while 0 subscribers are connected and
            // deterministically engages `hold_all` before Step 1 completes.
            tel.decode_script = vec![120, 65, 66, 67, 2];
        }
        let p_mid = build_observatory_prompt(
            runtime.config(),
            vec![1, 70],
            Default::default(),
            OverlayDigest::default(),
            None,
            greedy_sampling(runtime.config()),
            5,
            false,
            false,
            PrefixCacheWritePolicy::NoStore,
            None,
            false,
            Vec::new(),
            false,
            Vec::new(),
            Vec::new(),
            None,
        );
        let mut stream_gen = runtime.generate(p_mid).unwrap();
        // Wait for `<think>` (120) while 0 subscribers are connected (`hold_all` is already armed).
        let first = stream_gen.events.recv().await.unwrap();
        assert!(matches!(first, GenerationEvent::Token(120)));

        // Subscribe mid-stream (release hold_all after a tiny delay so `set_tap_enable(true)`
        // drains Step 1 and attaches before remaining decode tokens 66, 67, 2 execute).
        let hold_rel = Arc::clone(&hold_all);
        let rel_task = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(20)).await;
            hold_rel.store(false, Ordering::Release);
        });
        let mut sub2 = state
            .observatory
            .tap_hub()
            .subscribe(Arc::clone(&runtime))
            .await
            .unwrap();
        let _ = rel_task.await;

        while let Some(ev) = stream_gen.events.recv().await {
            if matches!(ev, GenerationEvent::Finished { .. }) {
                break;
            }
        }

        let mut saw_thinking_on_decode = false;
        while let Ok(Ok(frame)) =
            tokio::time::timeout(Duration::from_millis(200), sub2.recv()).await
        {
            let flen = u32::from_le_bytes(frame[0..4].try_into().unwrap()) as usize;
            let pkt = &frame[4..4 + flen];
            if &pkt[0..4] == b"ITAP" {
                let phase = u16::from_le_bytes(pkt[6..8].try_into().unwrap());
                let reserved = u32::from_le_bytes(pkt[28..32].try_into().unwrap());
                if phase == TapPhase::Decode as u16 && (reserved & 0x4000_0000) != 0 {
                    saw_thinking_on_decode = true;
                }
                if phase == TapPhase::Idle as u16 {
                    break;
                }
            }
        }
        assert!(
            saw_thinking_on_decode,
            "mid-stream TapHub subscriber must see in_thinking=true from unconditional tracking"
        );
        drop(sub2);
    }

    #[tokio::test]
    async fn render_chat_expands_moonvit_images_and_returns_image_token_spans() {
        // [P1-1] Verify POST /admin/observatory/render_chat runs MoonViT image expansion when
        // `state.images.is_some()` and returns expanded `token_ids`, `image_token_spans`, and
        // `untrusted_image_spans` (and rejects OOB `untrusted_image_indices` with 400).
        use crate::frontend::images::{ImageLimits, ImageProcessor, ImageSettings};
        use crate::frontend::{
            Asset, Frontend, FrontendAssets, FrontendSettings, PromptEncoder, TemplateEncoding,
            TokenizerSettings,
        };
        use crate::model::contract::{ImageLayoutKind, ImageTokenLayout};
        use base64::Engine;

        let mut png = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut png, 64, 64);
            encoder.set_color(png::ColorType::Rgb);
            encoder.set_depth(png::BitDepth::Eight);
            encoder
                .write_header()
                .unwrap()
                .write_image_data(&vec![99; 64 * 64 * 3])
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

        let template =
            include_str!("../../tests/fixtures/templates/kimi3/chat_template.jinja");
        let tok_dir = std::env::temp_dir().join(format!(
            "flare-obs-render-chat-img-{}-{}",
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

        let (base_state, base_rt, _, _) = test_observatory_fixture(1, true, true);
        let mut cfg = base_rt.config().clone();
        cfg.contract.vocabulary = frontend.tokenizer().get_vocab_size(true);
        cfg.contract.input_vocabulary = cfg.contract.vocabulary;
        cfg.eos_token_ids = vec![eos];
        cfg.max_top_logprobs = 0;
        cfg.logprob_token_id_capacity = 0;
        cfg.contract.vision = crate::model::VisionCapabilities {
            feature_slots: 2,
            features_per_request: geom.tokens * 2,
            max_images: 2,
            patches_per_feature: 4,
            patch_capacities: vec![geom.patches],
            patch_features: 0,
        };
        cfg.contract.frontend.image_layout = Some(ImageLayoutKind::Moonvit);
        cfg.contract.frontend.image_preparation =
            Some(crate::model::contract::ImagePreparationKind::Moonvit);
        cfg.contract.frontend.position_dimensions = 0;
        cfg.contract.frontend.image_tokens = Some(ImageTokenLayout {
            feature_token: media_pad,
            video_feature_token: None,
            span: None,
        });
        cfg.contract.frontend.rejected_tokens.clear();
        cfg.contract
            .graphs
            .retain(|g| g.kind != crate::model::contract::GraphOperation::ScoredPrefill);
        for g in &mut cfg.contract.graphs {
            g.inputs
                .retain(|b| b.source != crate::model::contract::ValueSource::PromptPosition);
        }
        let mut manifest = crate::model::testing::manifest(&cfg);
        {
            use crate::execution::{GraphDescriptor, InputBinding, SamplingMode};
            use crate::model::contract::{
                GraphContract, GraphOperation, InputIndexing, ValueBinding, ValueSource,
            };
            let mut addr = manifest
                .buffers
                .iter()
                .map(|b| (b.address + b.nbytes).next_multiple_of(64))
                .max()
                .unwrap_or(0x10_0000);
            let mut host = manifest.input_frame_bytes.next_multiple_of(8);
            let frame_b = manifest.graphs[0].input_bindings[0].clone();
            let seq_b = manifest.graphs[0].input_bindings[1].clone();
            let mut vis_bindings = vec![frame_b, seq_b];
            let mut vis_semantic = Vec::new();
            let p = geom.patches;
            for (name, source, dtype, shape, tensor) in [
                ("vision_slot", ValueSource::RequestSlot, Dtype::Int64, vec![1], ""),
                ("vision_generation", ValueSource::RequestGeneration, Dtype::Int64, vec![1], ""),
                ("vision_enc_slot", ValueSource::ImageFeatureSlot, Dtype::Int32, vec![1], ""),
                ("vision_pixel_values", ValueSource::ImageTensor, Dtype::Float32, vec![p, 588], "vision_pixel_values"),
                ("vision_position_ids", ValueSource::ImageTensor, Dtype::Int64, vec![p, 2], "vision_position_ids"),
                ("vision_cu_seqlens", ValueSource::ImageTensor, Dtype::Int32, vec![2], "vision_cu_seqlens"),
                ("vision_num_patches", ValueSource::ImageTensor, Dtype::Int32, vec![1], "vision_num_patches"),
                ("vision_num_features", ValueSource::ImageTensor, Dtype::Int32, vec![1], "vision_num_features"),
                ("vision_feature_offset", ValueSource::ImageTensor, Dtype::Int32, vec![1], "vision_feature_offset"),
            ] {
                let nbytes = shape.iter().product::<usize>() * dtype.size();
                let mut stride = 1;
                let mut strides: Vec<_> = shape
                    .iter()
                    .rev()
                    .map(|&d| {
                        let s = stride;
                        stride *= d;
                        s
                    })
                    .collect();
                strides.reverse();
                manifest.buffers.push(BufferDescriptor {
                    name: name.into(),
                    dtype,
                    shape,
                    strides,
                    nbytes,
                    address: addr,
                });
                addr = (addr + nbytes).next_multiple_of(64);
                let host_offset = host.next_multiple_of(dtype.size());
                host = (host_offset + nbytes).next_multiple_of(8);
                vis_bindings.push(InputBinding {
                    buffer_name: name.into(),
                    host_offset,
                    nbytes,
                });
                vis_semantic.push(ValueBinding {
                    buffer: name.into(),
                    source,
                    indexing: InputIndexing::Scalar,
                    value_offset: 0,
                    padding: 0,
                    tensor: tensor.into(),
                    parameter: String::new(),
                });
            }
            manifest.input_frame_bytes = host;
            let gname = format!("vision-1-{p}");
            manifest.graphs.push(GraphDescriptor {
                name: gname.clone(),
                kind: GraphKind::Vision,
                sampling_mode: SamplingMode::General,
                handle: manifest.graphs.len() + 1,
                batch_capacity: 1,
                token_capacity: p,
                packed_token_capacity: 0,
                prefill_capacity: 0,
                confidence_width: 0,
                draft_tokens: 0,
                estimated_duration_ns: 1000,
                input_bindings: vis_bindings,
                tuned_bindings: vec![],
                output_bindings: vec![],
                grammar_delivery: false,
            });
            cfg.contract.graphs.push(GraphContract {
                copy_proposals: None,
                graph: gname,
                kind: GraphOperation::Vision,
                state_rows_per_request: 1,
                inputs: vis_semantic,
                state: vec![],
                outputs: vec![],
                pending_token: None,
                draft_cursor: None,
                tuned_bindings: vec![],
                embedding_tables: vec![],
            });
        }
        for (i, graph) in manifest.graphs.iter_mut().enumerate() {
            graph.handle = i + 1;
        }
        let tel = Arc::new(Mutex::new(MockObsTelemetry::default()));
        let rt_img = Arc::new(
            ModelRuntime::start_with_executor(
                manifest.clone(),
                cfg.clone(),
                8,
                64,
                frontend.clone(),
                crate::scheduler::PolicyConfig::default(),
                crate::scheduler::DiffusionPolicyConfig::default(),
                move |m| {
                    let cap = m.request_capacity();
                    Ok(MockObservatoryExecutor {
                        manifest: m,
                        world_size: 1,
                        num_layers: 4,
                        probe_max_tokens: 32,
                        hidden_dim: 8,
                        vocab_size: cfg.contract.vocabulary,
                        next_fence: 1,
                        outstanding: VecDeque::new(),
                        slot_consumed: vec![0; cap],
                        slot_generated: vec![0; cap],
                        hold_scored: Arc::new(AtomicBool::new(false)),
                        hold_all: Arc::new(AtomicBool::new(false)),
                        telemetry: tel,
                    })
                },
            )
            .unwrap(),
        );
        let img_state = Arc::new(HttpState {
            first_response: Arc::new(super::super::latency::FirstResponseSamples::default()),
            log_to_stderr: false,
            runtime: super::super::ServingRuntime::Text {
                model: rt_img.clone(),
                grammar: None,
            },
            capabilities: base_state.capabilities.clone(),
            frontend: frontend.clone(),
            images: Some(processor),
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
            admin_api_key: Some(TEST_OBS_ADMIN_KEY.to_owned()),
            allow_unauthenticated_admin: false,
            owner_header: None,
            enable_grpc_continuations: false,
            videos: None,
            voice_store: None,
            responses: Arc::new(super::super::responses::ResponseStore::default()),
            continuations: Arc::new(super::super::continuations::ContinuationStore::default()),
            served_names: Vec::new(),
            thinking_token_budget: None,
            thinking_loop_guard: crate::server::ThinkingLoopGuardMode::Off,
            alias_thinking_loop_guards: std::collections::BTreeMap::new(),
            context_hint: String::new(),
            capacity_hint: String::new(),
            response_model: rt_img.config().model_id.clone(),
            aliases: base_state.aliases.clone(),
            overlays: base_state.overlays.clone(),
            observatory: base_state.observatory.clone(),
            started: Instant::now(),
            generated: Mutex::new(VecDeque::new()),
            accepting: Mutex::new(true),
            sleep_paused_admission: AtomicBool::new(false),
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

        let app = admin_router(img_state);
        let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = tcp.local_addr().unwrap();
        let listener = crate::server::listener::HttpListener::with_limits(tcp, false, 16);
        let server_task = tokio::spawn(async move {
            let _ = axum::serve(
                listener,
                app.into_make_service_with_connect_info::<crate::server::listener::PeerAddr>(),
            )
            .await;
        });

        let payload = serde_json::to_vec(&json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": "describe"}
                ]
            }],
            "untrusted_image_indices": [0]
        }))
        .unwrap();
        let (status, _, body) = http_req(
            addr,
            "POST",
            "/admin/observatory/render_chat",
            Some("application/json"),
            &payload,
        )
        .await;
        assert_eq!(status, 200, "render_chat failed: {}", String::from_utf8_lossy(&body));
        let parsed: Value = serde_json::from_slice(&body).unwrap();
        let token_ids = parsed["token_ids"].as_array().unwrap();
        let spans = parsed["image_token_spans"].as_array().unwrap();
        assert_eq!(spans.len(), 1);
        let start = spans[0][0].as_u64().unwrap() as usize;
        let end = spans[0][1].as_u64().unwrap() as usize;
        assert!(end - start >= geom.tokens, "expected MoonViT expanded patch span");
        assert!(token_ids.len() > geom.tokens);
        let pad_count = token_ids[start..end]
            .iter()
            .filter(|t| t.as_u64() == Some(media_pad as u64))
            .count();
        assert_eq!(
            pad_count, geom.tokens,
            "expanded image token span must contain all {0} MoonViT media_pad tokens",
            geom.tokens
        );
        assert_eq!(parsed["untrusted_image_spans"], json!([[start, end]]));

        // Out-of-range untrusted_image_indices returns 400.
        let oob_payload = serde_json::to_vec(&json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": "describe"}
                ]
            }],
            "untrusted_image_indices": [1]
        }))
        .unwrap();
        let (status, _, _) = http_req(
            addr,
            "POST",
            "/admin/observatory/render_chat",
            Some("application/json"),
            &oob_payload,
        )
        .await;
        assert_eq!(status, 400);

        server_task.abort();
        let _ = rt_img.close();
        let _ = base_rt.close();
    }

    #[tokio::test]
    async fn observatory_overrides_support_steering_scale_model_alias_and_core_parameters() {
        // [P1-2] Verify ObsOverlayOverrides accepts `steering_scale`, `model` (resolving locked
        // `--model-alias`), and `core_parameters` across `/admin/observatory/decisions` and
        // `/admin/observatory/extract`, propagating exact `request_steering_scale` into GPU inputs
        // and rejecting out-of-range values with 400.
        use crate::model::contract::{CoreParameter, CoreParameterRange, InputIndexing, ValueSource};

        let (base_state, base_rt, _, _) = test_observatory_fixture(1, true, true);
        let mut cfg = base_rt.config().clone();
        cfg.contract.core_parameters.push(CoreParameter {
            name: "steering_scale".into(),
            default_value: 0.0,
            range: Some(CoreParameterRange { min: 0.0, max: 1.0 }),
        });
        for graph in &mut cfg.contract.graphs {
            if matches!(
                graph.kind,
                crate::model::contract::GraphOperation::Prefill
                    | crate::model::contract::GraphOperation::TerminalPrefill
                    | crate::model::contract::GraphOperation::ScoredPrefill
                    | crate::model::contract::GraphOperation::Decode
                    | crate::model::contract::GraphOperation::Resume
            ) {
                let mut binding = crate::model::testing::binding(
                    "request_steering_scale",
                    ValueSource::CoreParameter,
                    InputIndexing::RequestRow,
                    0,
                    0,
                );
                binding.parameter = "steering_scale".into();
                graph.inputs.push(binding);
            }
        }
        let mut manifest = crate::model::testing::manifest(&cfg);
        let chunk_size = cfg.limits.prefill_chunk_size;
        let req_slots = cfg.limits.request_capacity();
        if let Some(pt) = manifest
            .buffers
            .iter_mut()
            .find(|b| b.name == "prompt_target_tokens")
        {
            pt.dtype = Dtype::Int32;
            pt.shape = vec![chunk_size];
            pt.strides = vec![1];
            pt.nbytes = chunk_size * 4;
        }
        for graph in &mut manifest.graphs {
            if graph.kind == GraphKind::ScoredPrefill {
                graph.token_capacity = chunk_size;
            }
            for b in &mut graph.input_bindings {
                if b.buffer_name == "prompt_target_tokens" {
                    b.nbytes = chunk_size * 4;
                }
            }
        }
        let mut next_addr = manifest
            .buffers
            .iter()
            .map(|b| b.address + b.nbytes)
            .max()
            .unwrap_or(0x10000)
            .next_multiple_of(4096);
        let mut extra_bufs = vec![buf_desc(
            "prompt_logprobs",
            Dtype::Int32,
            vec![2, chunk_size, crate::execution::PROMPT_FIELDS],
        )];
        if let Some(cl) = manifest
            .buffers
            .iter_mut()
            .find(|b| b.name == "completion_logprobs")
        {
            let widened = buf_desc(
                "completion_logprobs",
                Dtype::Int32,
                vec![
                    2,
                    req_slots,
                    cfg.completion_token_capacity,
                    crate::execution::LOGPROB_FIELDS,
                ],
            );
            cl.shape = widened.shape;
            cl.strides = widened.strides;
            cl.nbytes = widened.nbytes;
            cl.address = next_addr;
            next_addr = (next_addr + cl.nbytes).next_multiple_of(4096);
        }
        let ids_buf = buf_desc(
            "logprob_token_ids",
            Dtype::Int32,
            vec![req_slots, crate::execution::MAX_LOGPROB_TOKEN_IDS],
        );
        let counts_buf = buf_desc("logprob_token_id_counts", Dtype::Int32, vec![req_slots]);
        let ids_host = manifest.input_frame_bytes.next_multiple_of(8);
        let counts_host = (ids_host + ids_buf.nbytes).next_multiple_of(8);
        manifest.input_frame_bytes = (counts_host + counts_buf.nbytes).next_multiple_of(8);
        for graph in &mut manifest.graphs {
            if graph.kind.samples() {
                graph.input_bindings.push(crate::execution::InputBinding {
                    buffer_name: "logprob_token_ids".into(),
                    host_offset: ids_host,
                    nbytes: ids_buf.nbytes,
                });
                graph.input_bindings.push(crate::execution::InputBinding {
                    buffer_name: "logprob_token_id_counts".into(),
                    host_offset: counts_host,
                    nbytes: counts_buf.nbytes,
                });
            }
        }
        extra_bufs.push(ids_buf);
        extra_bufs.push(counts_buf);
        extra_bufs.extend(build_steering_buffers(4, 4, 8));
        extra_bufs.extend(build_observatory_buffers(req_slots, 4, 32, 8, 128));
        for buf in &mut extra_bufs {
            buf.address = next_addr;
            next_addr = (next_addr + buf.nbytes).next_multiple_of(4096);
        }
        manifest.buffers.extend(extra_bufs);
        for (i, graph) in manifest.graphs.iter_mut().enumerate() {
            graph.handle = i + 1;
            graph.estimated_duration_ns = match graph.kind {
                GraphKind::Snapshot | GraphKind::Restore => 10,
                _ => 10_000,
            };
        }

        let capabilities =
            Arc::new(crate::model::CoreCapabilities::from_contract(&cfg.contract, &manifest).unwrap());
        let raw_aliases = vec![
            models::parse_model_alias("DeepSeek-V4.1-Flash-1214=steering_scale=0.0").unwrap(),
            models::parse_model_alias("DeepSeek-V4.1-Flash-1214-Uncensored=steering_scale=1.0")
                .unwrap(),
        ];
        let resolved_aliases =
            models::validate_and_resolve_aliases(&cfg.contract, &raw_aliases).unwrap();
        let aliases = Arc::new(RwLock::new(models::ModelAliases::new(
            cfg.clone(),
            capabilities.clone(),
            Vec::new(),
            resolved_aliases,
            None,
        )));

        let telemetry = Arc::new(Mutex::new(MockObsTelemetry::default()));
        let tel_clone = Arc::clone(&telemetry);
        let runtime = Arc::new(
            ModelRuntime::start_with_executor(
                manifest.clone(),
                cfg.clone(),
                16,
                128,
                base_state.frontend.clone(),
                crate::scheduler::PolicyConfig::default(),
                crate::scheduler::DiffusionPolicyConfig::default(),
                move |m| {
                    let cap = m.request_capacity();
                    Ok(MockObservatoryExecutor {
                        manifest: m,
                        world_size: 1,
                        num_layers: 4,
                        probe_max_tokens: 32,
                        hidden_dim: 8,
                        vocab_size: 128,
                        next_fence: 1,
                        outstanding: VecDeque::new(),
                        slot_consumed: vec![0; cap],
                        slot_generated: vec![0; cap],
                        hold_scored: Arc::new(AtomicBool::new(false)),
                        hold_all: Arc::new(AtomicBool::new(false)),
                        telemetry: tel_clone,
                    })
                },
            )
            .unwrap(),
        );
        let overlay_geom = OverlayGeometry::discover(
            runtime.manifest_buffers(),
            runtime.world_size(),
            runtime.config().contract.vocabulary,
        )
        .unwrap();
        let overlays = Arc::new(OverlayManager::new(overlay_geom, None, || Ok(None)).unwrap());
        let obs_geom = ObservatoryGeometry::discover(
            runtime.manifest_buffers(),
            runtime.max_resume_batch(),
            runtime.has_scored_prefill(),
        )
        .unwrap();
        let observatory = ObservatoryState::new(obs_geom, Arc::clone(runtime.tap_hub()));
        let state = Arc::new(HttpState {
            first_response: Arc::new(super::super::latency::FirstResponseSamples::default()),
            log_to_stderr: false,
            runtime: super::super::ServingRuntime::Text {
                model: runtime.clone(),
                grammar: None,
            },
            capabilities,
            frontend: base_state.frontend.clone(),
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
            admin_api_key: Some(TEST_OBS_ADMIN_KEY.to_owned()),
            allow_unauthenticated_admin: false,
            owner_header: None,
            enable_grpc_continuations: false,
            videos: None,
            voice_store: None,
            responses: Arc::new(super::super::responses::ResponseStore::default()),
            continuations: Arc::new(super::super::continuations::ContinuationStore::default()),
            served_names: Vec::new(),
            thinking_token_budget: None,
            thinking_loop_guard: crate::server::ThinkingLoopGuardMode::Off,
            alias_thinking_loop_guards: std::collections::BTreeMap::new(),
            context_hint: String::new(),
            capacity_hint: String::new(),
            response_model: cfg.model_id.clone(),
            aliases,
            overlays,
            observatory,
            started: Instant::now(),
            generated: Mutex::new(VecDeque::new()),
            accepting: Mutex::new(true),
            sleep_paused_admission: AtomicBool::new(false),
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

        let app = admin_router(state);
        let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = tcp.local_addr().unwrap();
        let listener = crate::server::listener::HttpListener::with_limits(tcp, false, 16);
        let server_task = tokio::spawn(async move {
            let _ = axum::serve(
                listener,
                app.into_make_service_with_connect_info::<crate::server::listener::PeerAddr>(),
            )
            .await;
        });

        // 1. Direct `steering_scale: 1.0` on `/admin/observatory/decisions`.
        let dec_body = serde_json::to_vec(&json!({
            "prefix_ids": [1, 65, 66],
            "questions": [{
                "suffix_ids": [],
                "option_token_ids": [[65], [66]]
            }],
            "steering_scale": 1.0
        }))
        .unwrap();
        let (status, _, body) = http_req(
            addr,
            "POST",
            "/admin/observatory/decisions",
            Some("application/json"),
            &dec_body,
        )
        .await;
        assert_eq!(status, 200, "decisions with steering_scale=1.0 failed: {}", String::from_utf8_lossy(&body));
        {
            let tel = telemetry.lock().unwrap();
            assert!(
                tel.step_observations
                    .iter()
                    .any(|s| s.kind.is_prefill() && s.steering_scale == Some(1.0)),
                "expected request_steering_scale == 1.0 in decisions step: {:?}",
                tel.step_observations
            );
        }

        // 2. Alias `model: "DeepSeek-V4.1-Flash-1214-Uncensored"` on `/admin/observatory/extract`
        //    automatically selects `steering_scale = 1.0`!
        telemetry.lock().unwrap().step_observations.clear();
        let ext_body = serde_json::to_vec(&json!({
            "token_id_lists": [[1, 65, 66, 67]],
            "layers": [1],
            "pool": "last",
            "model": "DeepSeek-V4.1-Flash-1214-Uncensored"
        }))
        .unwrap();
        let (status, _, body) = http_req(
            addr,
            "POST",
            "/admin/observatory/extract",
            Some("application/json"),
            &ext_body,
        )
        .await;
        assert_eq!(status, 200, "extract with model alias failed: {}", String::from_utf8_lossy(&body));
        {
            let tel = telemetry.lock().unwrap();
            assert!(
                tel.step_observations
                    .iter()
                    .any(|s| s.kind == GraphKind::ScoredPrefill && s.steering_scale == Some(1.0)),
                "expected request_steering_scale == 1.0 via locked alias: {:?}",
                tel.step_observations
            );
        }

        // 3. Explicit `core_parameters` override + out-of-range rejection (`400`).
        let bad_scale = serde_json::to_vec(&json!({
            "prefix_ids": [1, 65],
            "questions": [{
                "suffix_ids": [],
                "option_token_ids": [[65]]
            }],
            "steering_scale": 2.5
        }))
        .unwrap();
        let (status, _, _) = http_req(
            addr,
            "POST",
            "/admin/observatory/decisions",
            Some("application/json"),
            &bad_scale,
        )
        .await;
        assert_eq!(status, 400, "out-of-range steering_scale must be rejected");

        server_task.abort();
        let _ = runtime.close();
        let _ = base_rt.close();
    }

    #[test]
    fn build_observatory_prompt_respects_1d_and_3d_position_geometry() {
        let (_state, runtime, _tel, _hold) = test_observatory_fixture(1, true, false);
        let mut cfg_1d = runtime.config().clone();
        cfg_1d.contract.frontend.position_dimensions = 0;
        cfg_1d.contract.frontend.image_tokens = None;
        let p_1d = build_observatory_prompt(
            &cfg_1d,
            vec![1, 65, 66],
            Default::default(),
            OverlayDigest::default(),
            None,
            greedy_sampling(&cfg_1d),
            0,
            true,
            true,
            PrefixCacheWritePolicy::NoStore,
            None,
            true,
            Vec::new(),
            false,
            Vec::new(),
            Vec::new(),
            None,
        );
        assert!(p_1d.data.positions.is_empty());
        assert_eq!(p_1d.data.vision_token_indices, vec![-1, -1, -1]);
        crate::model::validate_prompt_data(&cfg_1d, &p_1d.tokens, &p_1d.data)
            .expect("1D RoPE (position_dimensions=0) prompt must pass validate_prompt_data");

        let mut cfg_1d_vis = cfg_1d.clone();
        cfg_1d_vis.contract.frontend.image_tokens =
            Some(crate::model::contract::ImageTokenLayout {
                feature_token: 99999,
                video_feature_token: None,
                span: None,
            });
        let p_1d_vis = build_observatory_prompt(
            &cfg_1d_vis,
            vec![1, 65, 66],
            Default::default(),
            OverlayDigest::default(),
            None,
            greedy_sampling(&cfg_1d_vis),
            0,
            true,
            true,
            PrefixCacheWritePolicy::NoStore,
            None,
            true,
            Vec::new(),
            false,
            Vec::new(),
            Vec::new(),
            None,
        );
        assert!(p_1d_vis.data.positions.is_empty());
        assert_eq!(p_1d_vis.data.vision_token_indices, vec![-1, -1, -1]);
        crate::model::validate_prompt_data(&cfg_1d_vis, &p_1d_vis.tokens, &p_1d_vis.data)
            .expect("1D RoPE + vision image_tokens prompt must pass validate_prompt_data");

        let mut cfg_3d = cfg_1d;
        cfg_3d.contract.frontend.position_dimensions = 3;
        let p_3d = build_observatory_prompt(
            &cfg_3d,
            vec![1, 65, 66],
            Default::default(),
            OverlayDigest::default(),
            None,
            greedy_sampling(&cfg_3d),
            0,
            true,
            true,
            PrefixCacheWritePolicy::NoStore,
            None,
            true,
            Vec::new(),
            false,
            Vec::new(),
            Vec::new(),
            None,
        );
        assert_eq!(p_3d.data.positions.len(), 3);
        crate::model::validate_prompt_data(&cfg_3d, &p_3d.tokens, &p_3d.data)
            .expect("3D mRoPE (position_dimensions=3) prompt must pass validate_prompt_data");
    }

    #[tokio::test]
    async fn taps_stream_emits_zero_length_keepalive_when_idle() {
        let (state, runtime, _tel, _hold) = test_observatory_fixture(1, true, false);
        let app = admin_router(state.clone());
        let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = tcp.local_addr().unwrap();
        let listener = crate::server::listener::HttpListener::with_limits(tcp, false, 16);
        let server_task = tokio::spawn(async move {
            let _ = axum::serve(
                listener,
                app.into_make_service_with_connect_info::<crate::server::listener::PeerAddr>(),
            )
            .await;
        });

        let mut sock = tokio::net::TcpStream::connect(addr).await.unwrap();
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        sock.write_all(
            format!(
                "GET /admin/observatory/taps/stream HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {TEST_OBS_ADMIN_KEY}\r\n\r\n"
            )
            .as_bytes(),
        )
        .await
        .unwrap();

        let mut raw = Vec::new();
        let mut tmp = [0u8; 256];
        let body_start = loop {
            let n = tokio::time::timeout(Duration::from_secs(5), sock.read(&mut tmp))
                .await
                .unwrap()
                .unwrap();
            assert!(n > 0);
            raw.extend_from_slice(&tmp[..n]);
            if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                break pos + 4;
            }
        };
        assert!(std::str::from_utf8(&raw[..body_start])
            .unwrap()
            .starts_with("HTTP/1.1 200"));
        assert!(state.observatory.tap_hub().enabled_on_gpu());

        // Wait up to 4s with no inference running: stream must emit a 4-byte `[0, 0, 0, 0]` keepalive chunk.
        let mut body = raw[body_start..].to_vec();
        let deadline = Instant::now() + Duration::from_secs(4);
        let mut saw_keepalive = false;
        while !saw_keepalive && Instant::now() < deadline {
            if let Ok(Ok(n)) = tokio::time::timeout(Duration::from_millis(500), sock.read(&mut tmp)).await
                && n > 0
            {
                body.extend_from_slice(&tmp[..n]);
            }
            if body.windows(8).any(|w| w == b"4\r\n\0\0\0\0\r") {
                saw_keepalive = true;
            }
        }
        assert!(
            saw_keepalive,
            "expected 4-byte zero-length keepalive chunk while idle, got {:?}",
            body
        );

        drop(sock);
        let off_deadline = Instant::now() + Duration::from_secs(4);
        while state.observatory.tap_hub().enabled_on_gpu() && Instant::now() < off_deadline {
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        assert!(
            !state.observatory.tap_hub().enabled_on_gpu(),
            "dropping idle taps stream client must release obs_tap_enable -> 0"
        );
        server_task.abort();
        let _ = runtime.close();
    }

    #[tokio::test]
    async fn observatory_admin_routes_enforce_admin_authorize_fail_closed_and_json_safety() {
        let (base_state, runtime, _tel, _hold) = test_observatory_fixture(1, true, false);
        let clone_with_keys = |api_key: Option<&str>, admin_key: Option<&str>| {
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
                max_body_bytes: 1024 * 1024,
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
                thinking_loop_guard: crate::server::ThinkingLoopGuardMode::Off,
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
                sleep_paused_admission: AtomicBool::new(false),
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
            })
        };

        // 1) Configured serving key + dedicated admin key: unauth -> 401, serving key -> 401, admin key -> 200.
        let authed = clone_with_keys(Some("serving-key"), Some("obs-admin-key"));
        let tcp1 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr1 = tcp1.local_addr().unwrap();
        let listener1 = crate::server::listener::HttpListener::with_limits(tcp1, false, 16);
        let task1 = tokio::spawn(crate::server::listener::serve_http(
            listener1,
            admin_router(authed),
            std::future::pending::<()>(),
        ));

        let (st_unauth, _, _) =
            http_req_with_auth(addr1, "GET", "/admin/observatory/info", None, None, b"").await;
        assert_eq!(st_unauth, 401);

        let (st_serving, _, _) = http_req_with_auth(
            addr1,
            "GET",
            "/admin/observatory/info",
            None,
            Some("Bearer serving-key"),
            b"",
        )
        .await;
        assert_eq!(st_serving, 401);

        let (st_admin, _, _) = http_req_with_auth(
            addr1,
            "GET",
            "/admin/observatory/info",
            None,
            Some("Bearer obs-admin-key"),
            b"",
        )
        .await;
        assert_eq!(st_admin, 200);

        // Pre-parse JSON depth safety on POST /admin/observatory/tokenize.
        let deep_json = format!(
            "{}0{}",
            "[".repeat(crate::security::MAX_JSON_NESTING_DEPTH + 16),
            "]".repeat(crate::security::MAX_JSON_NESTING_DEPTH + 16),
        );
        let (st_deep, _, _) = http_req_with_auth(
            addr1,
            "POST",
            "/admin/observatory/tokenize",
            Some("application/json"),
            Some("Bearer obs-admin-key"),
            deep_json.as_bytes(),
        )
        .await;
        assert_eq!(st_deep, 400);
        task1.abort();

        // 2) No admin key configured -> fail-closed 403.
        let unset = clone_with_keys(Some("serving-key"), None);
        let tcp2 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr2 = tcp2.local_addr().unwrap();
        let listener2 = crate::server::listener::HttpListener::with_limits(tcp2, false, 16);
        let task2 = tokio::spawn(crate::server::listener::serve_http(
            listener2,
            admin_router(unset),
            std::future::pending::<()>(),
        ));
        let (st_unset, _, _) = http_req_with_auth(
            addr2,
            "GET",
            "/admin/observatory/info",
            None,
            Some("Bearer serving-key"),
            b"",
        )
        .await;
        assert_eq!(st_unset, 403);
        task2.abort();
        let _ = runtime.close();
    }

    #[tokio::test]
    async fn wave2a_teacher_forced_eval_layer_stats_and_knockout_eval_end_to_end() {
        use crate::model::contract::{CoreParameter, CoreParameterRange, InputIndexing, ValueSource};

        let (base_state, base_rt, _, _) = test_observatory_fixture(1, true, false);
        let mut cfg = base_rt.config().clone();
        cfg.contract.core_parameters.push(CoreParameter {
            name: "steering_scale".into(),
            default_value: 0.0,
            range: Some(CoreParameterRange { min: 0.0, max: 1.0 }),
        });
        for graph in &mut cfg.contract.graphs {
            if matches!(
                graph.kind,
                crate::model::contract::GraphOperation::Prefill
                    | crate::model::contract::GraphOperation::TerminalPrefill
                    | crate::model::contract::GraphOperation::ScoredPrefill
                    | crate::model::contract::GraphOperation::Decode
                    | crate::model::contract::GraphOperation::Resume
            ) {
                let mut binding = crate::model::testing::binding(
                    "request_steering_scale",
                    ValueSource::CoreParameter,
                    InputIndexing::RequestRow,
                    0,
                    0,
                );
                binding.parameter = "steering_scale".into();
                graph.inputs.push(binding);
            }
        }
        let mut manifest = crate::model::testing::manifest(&cfg);
        let chunk_size = cfg.limits.prefill_chunk_size;
        let req_slots = cfg.limits.request_capacity();
        if let Some(pt) = manifest
            .buffers
            .iter_mut()
            .find(|b| b.name == "prompt_target_tokens")
        {
            pt.dtype = Dtype::Int32;
            pt.shape = vec![chunk_size];
            pt.strides = vec![1];
            pt.nbytes = chunk_size * 4;
        }
        for graph in &mut manifest.graphs {
            if graph.kind == GraphKind::ScoredPrefill {
                graph.token_capacity = chunk_size;
            }
            for b in &mut graph.input_bindings {
                if b.buffer_name == "prompt_target_tokens" {
                    b.nbytes = chunk_size * 4;
                }
            }
        }
        let mut next_addr = manifest
            .buffers
            .iter()
            .map(|b| b.address + b.nbytes)
            .max()
            .unwrap_or(0x10000)
            .next_multiple_of(4096);
        let mut extra_bufs = vec![buf_desc(
            "prompt_logprobs",
            Dtype::Int32,
            vec![2, chunk_size, crate::execution::PROMPT_FIELDS],
        )];
        extra_bufs.extend(build_steering_buffers(4, 4, 8));
        extra_bufs.extend(build_observatory_buffers(req_slots, 4, 32, 8, 128));
        for buf in &mut extra_bufs {
            buf.address = next_addr;
            next_addr = (next_addr + buf.nbytes).next_multiple_of(4096);
        }
        manifest.buffers.extend(extra_bufs);
        for (i, graph) in manifest.graphs.iter_mut().enumerate() {
            graph.handle = i + 1;
            graph.estimated_duration_ns = match graph.kind {
                GraphKind::Snapshot | GraphKind::Restore => 10,
                _ => 10_000,
            };
        }
        let telemetry = Arc::new(Mutex::new(MockObsTelemetry::default()));
        let tel_clone = telemetry.clone();
        let manifest_clone = manifest.clone();
        let runtime = Arc::new(
            ModelRuntime::start_with_executor(
                manifest.clone(),
                cfg.clone(),
                16,
                16,
                base_state.frontend.clone(),
                crate::scheduler::PolicyConfig::default(),
                crate::scheduler::DiffusionPolicyConfig::default(),
                move |_| {
                    Ok(MockObservatoryExecutor {
                        manifest: manifest_clone,
                        world_size: 1,
                        num_layers: 4,
                        probe_max_tokens: 32,
                        hidden_dim: 8,
                        vocab_size: 128,
                        next_fence: 1,
                        outstanding: VecDeque::new(),
                        slot_consumed: vec![0; req_slots],
                        slot_generated: vec![0; req_slots],
                        hold_scored: Arc::new(AtomicBool::new(false)),
                        hold_all: Arc::new(AtomicBool::new(false)),
                        telemetry: tel_clone,
                    })
                },
            )
            .unwrap(),
        );
        let capabilities = Arc::new(
            crate::model::CoreCapabilities::from_contract(&cfg.contract, &manifest).unwrap(),
        );
        let aliases = Arc::new(RwLock::new(models::ModelAliases::new(
            cfg.clone(),
            capabilities.clone(),
            Vec::new(),
            Vec::new(),
            None,
        )));
        let overlay_geom = OverlayGeometry::discover(
            runtime.manifest_buffers(),
            runtime.world_size(),
            cfg.contract.vocabulary,
        )
        .unwrap();
        let overlays = Arc::new(OverlayManager::new(overlay_geom, None, || Ok(None)).unwrap());
        let obs_geom = ObservatoryGeometry::discover(
            runtime.manifest_buffers(),
            runtime.max_resume_batch(),
            runtime.has_scored_prefill(),
        )
        .unwrap();
        let observatory = ObservatoryState::new(obs_geom, Arc::clone(runtime.tap_hub()));
        let state = Arc::new(HttpState {
            first_response: Arc::new(super::super::latency::FirstResponseSamples::default()),
            log_to_stderr: false,
            runtime: super::super::ServingRuntime::Text {
                model: runtime.clone(),
                grammar: None,
            },
            capabilities,
            frontend: base_state.frontend.clone(),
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
            admin_api_key: Some(TEST_OBS_ADMIN_KEY.to_owned()),
            allow_unauthenticated_admin: false,
            owner_header: None,
            enable_grpc_continuations: false,
            videos: None,
            voice_store: None,
            responses: Arc::new(super::super::responses::ResponseStore::default()),
            continuations: Arc::new(super::super::continuations::ContinuationStore::default()),
            served_names: Vec::new(),
            thinking_token_budget: None,
            thinking_loop_guard: crate::server::ThinkingLoopGuardMode::Off,
            alias_thinking_loop_guards: std::collections::BTreeMap::new(),
            context_hint: String::new(),
            capacity_hint: String::new(),
            response_model: cfg.model_id.clone(),
            aliases,
            overlays,
            observatory,
            started: Instant::now(),
            generated: Mutex::new(VecDeque::new()),
            accepting: Mutex::new(true),
            sleep_paused_admission: AtomicBool::new(false),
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
        let _ = base_rt.close();
        let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = tcp.local_addr().unwrap();
        let listener = crate::server::listener::HttpListener::with_limits(tcp, false, 16);
        let server_task = tokio::spawn(crate::server::listener::serve_http(
            listener,
            admin_router(state.clone()),
            std::future::pending::<()>(),
        ));

        // 0. GET /admin/observatory/info exposes all Wave 2A capability flags.
        let (st_info, _, info_body) =
            http_req(addr, "GET", "/admin/observatory/info", None, b"").await;
        assert_eq!(st_info, 200);
        let info: Value = serde_json::from_slice(&info_body).unwrap();
        assert_eq!(info["teacher_forced_eval"], true);
        assert_eq!(info["layer_stats"], true);
        assert_eq!(info["traces"], true);
        assert_eq!(info["knockout_eval"], true);

        // 1. POST /admin/observatory/teacher_forced_eval: identical compare_arm => KL=0, JSD=0, 0 flips.
        let tfe_same_req = serde_json::to_vec(&json!({
            "token_ids": [1, 65, 66, 67, 68],
            "start_pos": 1,
            "top_k": 10,
            "include_per_token": false,
            "worst_k": 3,
            "compare_arm": {}
        }))
        .unwrap();
        let (st_same, _, body_same) = http_req(
            addr,
            "POST",
            "/admin/observatory/teacher_forced_eval",
            Some("application/json"),
            &tfe_same_req,
        )
        .await;
        assert_eq!(st_same, 200, "{}", String::from_utf8_lossy(&body_same));
        let same: Value = serde_json::from_slice(&body_same).unwrap();
        assert_eq!(same["scored_tokens"], 4);
        assert!(same.get("per_token").is_none());
        assert!(same.get("compare").is_none());
        assert_eq!(same["comparison"]["kl_fwd_mean"], 0.0);
        assert_eq!(same["comparison"]["kl_rev_mean"], 0.0);
        assert_eq!(same["comparison"]["jsd_mean"], 0.0);
        assert_eq!(same["comparison"]["kl_fwd_p95"], 0.0);
        assert_eq!(same["comparison"]["rank_shift_mean"], 0.0);
        assert_eq!(same["comparison"]["top1_flips"], 0);
        assert_eq!(same["comparison"]["top5_flips"], 0);
        assert!(same["comparison"].get("per_token_kl_fwd").is_none());

        // 2. teacher_forced_eval with differing compare_arm (steering_scale=1.0) => KL>0, JSD>0, flips, sorted worst_positions.
        let tfe_diff_req = serde_json::to_vec(&json!({
            "token_ids": [1, 65, 66, 67, 68],
            "score_ranges": [[1, 5]],
            "top_k": 10,
            "include_per_token": true,
            "worst_k": 2,
            "compare_arm": { "steering_scale": 1.0 }
        }))
        .unwrap();
        let (st_diff, _, body_diff) = http_req(
            addr,
            "POST",
            "/admin/observatory/teacher_forced_eval",
            Some("application/json"),
            &tfe_diff_req,
        )
        .await;
        assert_eq!(st_diff, 200, "{}", String::from_utf8_lossy(&body_diff));
        let diff: Value = serde_json::from_slice(&body_diff).unwrap();
        assert_eq!(diff["scored_tokens"], 4);
        assert_eq!(diff["per_token"].as_array().unwrap().len(), 4);
        assert!(diff["comparison"]["kl_fwd_mean"].as_f64().unwrap() > 0.0);
        assert!(diff["comparison"]["kl_rev_mean"].as_f64().unwrap() > 0.0);
        assert!(diff["comparison"]["jsd_mean"].as_f64().unwrap() > 0.0);
        assert!(diff["comparison"]["kl_fwd_p95"].as_f64().unwrap() > 0.0);
        assert!(diff["comparison"]["rank_shift_mean"].as_f64().unwrap() >= 0.0);
        assert!(diff["comparison"]["top1_flips"].as_u64().unwrap() >= 1);
        assert_eq!(
            diff["comparison"]["per_token_kl_fwd"]
                .as_array()
                .unwrap()
                .len(),
            4
        );
        let worst = diff["comparison"]["worst_positions"].as_array().unwrap();
        assert_eq!(worst.len(), 2);
        assert!(worst[0]["kl_fwd"].as_f64().unwrap() >= worst[1]["kl_fwd"].as_f64().unwrap());
        assert!(worst[0]["position"].as_u64().unwrap() >= 1);
        assert!(!worst[0]["base_top5"].as_array().unwrap().is_empty());
        assert!(!worst[0]["cand_top5"].as_array().unwrap().is_empty());
        assert!(worst[0]["base_top5"][0]["token"].is_string());
        assert!(worst[0]["base_top5"][0]["prob"].as_f64().unwrap() > 0.0);

        // 3. POST /admin/observatory/layer_stats: identical compare_arm => 0 drift, cosine=1, symmetric PSD projected Gram, top-level comparison array.
        let ls_same_req = serde_json::to_vec(&json!({
            "token_ids": [1, 65, 66, 67, 68, 69],
            "layers": [0, 2],
            "covariance_layers": [2],
            "covariance_proj": [
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            ],
            "compare_arm": {}
        }))
        .unwrap();
        let (st_ls_same, _, body_ls_same) = http_req(
            addr,
            "POST",
            "/admin/observatory/layer_stats",
            Some("application/json"),
            &ls_same_req,
        )
        .await;
        assert_eq!(st_ls_same, 200, "{}", String::from_utf8_lossy(&body_ls_same));
        let ls_same: Value = serde_json::from_slice(&body_ls_same).unwrap();
        let layers_same = ls_same["layers"].as_array().unwrap();
        assert_eq!(layers_same.len(), 2);
        assert_eq!(layers_same[0]["token_count"], 6);
        assert_eq!(layers_same[0]["compare"]["rel_l2_drift"], 0.0);
        assert!((layers_same[0]["compare"]["cosine_similarity"].as_f64().unwrap() - 1.0).abs() < 1e-12);
        let cmp_same = ls_same["comparison"].as_array().unwrap();
        assert_eq!(cmp_same.len(), 2);
        assert_eq!(cmp_same[0]["layer"], 0);
        assert_eq!(cmp_same[1]["layer"], 2);
        assert_eq!(cmp_same[0]["rel_l2_drift"], 0.0);
        assert!((cmp_same[0]["cosine"].as_f64().unwrap() - 1.0).abs() < 1e-12);
        assert!((cmp_same[0]["cosine_similarity"].as_f64().unwrap() - 1.0).abs() < 1e-12);
        let gram = layers_same[1]["covariance"]["gram"].as_array().unwrap();
        assert_eq!(gram.len(), 2);
        let g01 = gram[0][1].as_f64().unwrap();
        let g10 = gram[1][0].as_f64().unwrap();
        assert_eq!(g01, g10);
        assert!(gram[0][0].as_f64().unwrap() > 0.0);

        // 4. POST /admin/observatory/layer_stats with differing compare_arm => positive drift in both layers[] and comparison[].
        let ls_diff_req = serde_json::to_vec(&json!({
            "token_ids": [1, 65, 66, 67],
            "layers": [1],
            "compare_arm": { "steering_scale": 1.0 }
        }))
        .unwrap();
        let (st_ls_diff, _, body_ls_diff) = http_req(
            addr,
            "POST",
            "/admin/observatory/layer_stats",
            Some("application/json"),
            &ls_diff_req,
        )
        .await;
        assert_eq!(st_ls_diff, 200, "{}", String::from_utf8_lossy(&body_ls_diff));
        let ls_diff: Value = serde_json::from_slice(&body_ls_diff).unwrap();
        assert!(ls_diff["layers"][0]["compare"]["rel_l2_drift"].as_f64().unwrap() > 0.0);
        let cmp_diff = ls_diff["comparison"].as_array().unwrap();
        assert_eq!(cmp_diff.len(), 1);
        assert_eq!(cmp_diff[0]["layer"], 1);
        assert!(cmp_diff[0]["rel_l2_drift"].as_f64().unwrap() > 0.0);
        assert_eq!(cmp_diff[0]["cosine"], cmp_diff[0]["cosine_similarity"]);

        // 5. POST /admin/observatory/knockout_eval end-to-end: e_0 target direction yields large positive delta_nll & causal_ratio,
        // orthogonal random controls stay near zero, deterministic across runs, and obs_steer_flags resets cleanly to [0, 0].
        let ko_req = serde_json::to_vec(&json!({
            "token_ids": [1, 65, 66, 67],
            "start_pos": 1,
            "layer": 1,
            "direction": [2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "n_random": 6,
            "seed": 42
        }))
        .unwrap();
        let (st_ko1, _, body_ko1) = http_req(
            addr,
            "POST",
            "/admin/observatory/knockout_eval",
            Some("application/json"),
            &ko_req,
        )
        .await;
        assert_eq!(st_ko1, 200, "{}", String::from_utf8_lossy(&body_ko1));
        let ko1: Value = serde_json::from_slice(&body_ko1).unwrap();
        assert_eq!(ko1["scored_tokens"], 3);
        assert_eq!(ko1["n_random"], 6);
        assert_eq!(ko1["random_delta_nlls"].as_array().unwrap().len(), 6);
        assert!(
            (ko1["target_delta_nll"].as_f64().unwrap() - 1.5).abs() < 1e-4,
            "expected target_delta_nll ~1.5, got {ko1}"
        );
        assert!(ko1["random_mean"].as_f64().unwrap() < 0.06, "got {ko1}");
        assert!(ko1["causal_ratio"].as_f64().unwrap() > 25.0, "got {ko1}");
        assert!(ko1["z_score"].as_f64().unwrap() > 20.0, "got {ko1}");

        // Exact determinism across repeated identical seed calls.
        let (st_ko2, _, body_ko2) = http_req(
            addr,
            "POST",
            "/admin/observatory/knockout_eval",
            Some("application/json"),
            &ko_req,
        )
        .await;
        assert_eq!(st_ko2, 200);
        let ko2: Value = serde_json::from_slice(&body_ko2).unwrap();
        assert_eq!(ko1, ko2);

        // Steering buffers restored cleanly to idle [0, 0] after knockout_eval.
        {
            let tel = telemetry.lock().unwrap();
            assert_eq!(
                MockObservatoryExecutor::read_i32_store(&tel.rank0_store, "obs_steer_flags", 0),
                0
            );
            assert_eq!(
                MockObservatoryExecutor::read_i32_store(&tel.rank0_store, "obs_steer_flags", 1),
                0
            );
        }

        // Negative auth gate on all 3 new endpoints.
        for path in [
            "/admin/observatory/teacher_forced_eval",
            "/admin/observatory/layer_stats",
            "/admin/observatory/knockout_eval",
        ] {
            let (st_unauth, _, _) =
                http_req_with_auth(addr, "POST", path, Some("application/json"), None, b"{}").await;
            assert_eq!(st_unauth, 401, "expected 401 unauth on {path}");
        }

        server_task.abort();
        let _ = runtime.close();
    }

    #[tokio::test]
    async fn observatory_capability_flags_patch_knockout_bounds_and_sleep_conflict_guard() {
        let with_empty_overlays = |base: &Arc<HttpState>| {
            Arc::new(HttpState {
                first_response: Arc::clone(&base.first_response),
                log_to_stderr: false,
                runtime: base.runtime.clone(),
                capabilities: Arc::clone(&base.capabilities),
                frontend: Arc::clone(&base.frontend),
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
                admin_api_key: Some(TEST_OBS_ADMIN_KEY.to_owned()),
                allow_unauthenticated_admin: false,
                owner_header: None,
                enable_grpc_continuations: false,
                videos: None,
                voice_store: None,
                responses: Arc::new(super::super::responses::ResponseStore::default()),
                continuations: Arc::new(super::super::continuations::ContinuationStore::default()),
                served_names: Vec::new(),
                thinking_token_budget: None,
                thinking_loop_guard: crate::server::ThinkingLoopGuardMode::Off,
                alias_thinking_loop_guards: std::collections::BTreeMap::new(),
                context_hint: String::new(),
                capacity_hint: String::new(),
                response_model: base.response_model.clone(),
                aliases: Arc::clone(&base.aliases),
                overlays: Arc::new(
                    OverlayManager::new(OverlayGeometry::default(), None, || Ok(None)).unwrap(),
                ),
                observatory: Arc::clone(&base.observatory),
                started: Instant::now(),
                generated: Mutex::new(VecDeque::new()),
                accepting: Mutex::new(true),
                sleep_paused_admission: AtomicBool::new(false),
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
            })
        };

        // 1a. Core WITHOUT obs_probe_*/obs_patch_* (but WITH obs_steer_*) reports
        //     layer_stats=false and knockout_eval=true.
        let (no_obs_state, no_obs_rt, _, _) = test_observatory_fixture(1, false, false);
        let tcp_no = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr_no = tcp_no.local_addr().unwrap();
        let listener_no = crate::server::listener::HttpListener::with_limits(tcp_no, false, 16);
        let task_no = tokio::spawn(crate::server::listener::serve_http(
            listener_no,
            admin_router(no_obs_state.clone()),
            std::future::pending::<()>(),
        ));
        let (st_no, _, body_no) =
            http_req(addr_no, "GET", "/admin/observatory/info", None, b"").await;
        assert_eq!(st_no, 200);
        let info_no: Value = serde_json::from_slice(&body_no).unwrap();
        assert_eq!(info_no["layer_stats"], false);
        assert_eq!(info_no["knockout_eval"], true);
        task_no.abort();

        // 1b. Core WITHOUT obs_probe_*, obs_patch_*, AND obs_steer_* reports BOTH
        //     layer_stats=false and knockout_eval=false.
        let bare_state = with_empty_overlays(&no_obs_state);
        let tcp_bare = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr_bare = tcp_bare.local_addr().unwrap();
        let listener_bare = crate::server::listener::HttpListener::with_limits(tcp_bare, false, 16);
        let task_bare = tokio::spawn(crate::server::listener::serve_http(
            listener_bare,
            admin_router(bare_state),
            std::future::pending::<()>(),
        ));
        let (st_bare, _, body_bare) =
            http_req(addr_bare, "GET", "/admin/observatory/info", None, b"").await;
        assert_eq!(st_bare, 200);
        let info_bare: Value = serde_json::from_slice(&body_bare).unwrap();
        assert_eq!(info_bare["layer_stats"], false);
        assert_eq!(info_bare["knockout_eval"], false);
        task_bare.abort();
        let _ = no_obs_rt.close();

        // 2. Patch-only core (obs_patch_* present, obs_steer_* absent):
        //    - patch_pos=None defaults to len-2 (causally active state predicting token_ids[len-1])
        //    - patch_pos=len-1 is rejected with 400
        //    - start_pos > patch_pos + 1 is rejected with 400
        let (patch_base, patch_rt, patch_tel, _) = test_observatory_fixture(1, true, false);
        let patch_state = with_empty_overlays(&patch_base);
        let tcp_p = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr_p = tcp_p.local_addr().unwrap();
        let listener_p = crate::server::listener::HttpListener::with_limits(tcp_p, false, 16);
        let task_p = tokio::spawn(crate::server::listener::serve_http(
            listener_p,
            admin_router(patch_state.clone()),
            std::future::pending::<()>(),
        ));

        let ko_default = serde_json::to_vec(&json!({
            "token_ids": [1, 65, 66, 67, 68],
            "start_pos": 1,
            "layer": 1,
            "direction": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "n_random": 2,
            "seed": 7
        }))
        .unwrap();
        let (st_def, _, body_def) = http_req(
            addr_p,
            "POST",
            "/admin/observatory/knockout_eval",
            Some("application/json"),
            &ko_default,
        )
        .await;
        assert_eq!(st_def, 200, "{}", String::from_utf8_lossy(&body_def));
        {
            let tel = patch_tel.lock().unwrap();
            let patched_pos: Vec<i32> = tel
                .upload_history
                .iter()
                .flat_map(|per_rank| per_rank.iter().flatten())
                .filter(|u| u.buffer == "obs_patch_meta" && u.bytes.len() == 20)
                .map(|u| {
                    [
                        i32::from_le_bytes(u.bytes[0..4].try_into().unwrap()),
                        i32::from_le_bytes(u.bytes[4..8].try_into().unwrap()),
                        i32::from_le_bytes(u.bytes[8..12].try_into().unwrap()),
                        i32::from_le_bytes(u.bytes[12..16].try_into().unwrap()),
                        i32::from_le_bytes(u.bytes[16..20].try_into().unwrap()),
                    ]
                })
                .filter(|m| m[3] == 3)
                .map(|m| m[2])
                .collect();
            assert!(!patched_pos.is_empty());
            assert!(
                patched_pos.iter().all(|&p| p == 3),
                "default patch_pos for len=5 must be 3 (len-2), got {patched_pos:?}"
            );
            assert_eq!(tel.last_patch_meta_armed, Some([1, 1, 3, 3, 0]));
        }

        // patch_pos == len - 1 (4) is causally inert -> 400.
        let ko_inert = serde_json::to_vec(&json!({
            "token_ids": [1, 65, 66, 67, 68],
            "start_pos": 1,
            "patch_pos": 4,
            "layer": 1,
            "direction": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "n_random": 1,
            "seed": 7
        }))
        .unwrap();
        let (st_inert, _, _) = http_req(
            addr_p,
            "POST",
            "/admin/observatory/knockout_eval",
            Some("application/json"),
            &ko_inert,
        )
        .await;
        assert_eq!(st_inert, 400);

        // start_pos (2) > patch_pos + 1 (1) -> 400.
        let ko_start = serde_json::to_vec(&json!({
            "token_ids": [1, 65, 66, 67, 68],
            "start_pos": 2,
            "patch_pos": 0,
            "layer": 1,
            "direction": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "n_random": 1,
            "seed": 7
        }))
        .unwrap();
        let (st_start, _, _) = http_req(
            addr_p,
            "POST",
            "/admin/observatory/knockout_eval",
            Some("application/json"),
            &ko_start,
        )
        .await;
        assert_eq!(st_start, 400);

        // 3. GPU sleep must fail closed with AdmissionError::Conflict while observatory_probe_armed
        //    or exclusive_steering_armed is true.
        let rt_sleep = Arc::clone(&patch_rt);
        tokio::task::spawn_blocking(move || {
            rt_sleep.arm_observatory_probe(vec![Vec::new()]).unwrap();
            let err = rt_sleep
                .sleep(
                    crate::execution::SleepLevel::Level1,
                    Duration::from_secs(1),
                )
                .unwrap_err();
            assert!(
                matches!(err, Error::Admission(AdmissionError::Conflict(_))),
                "expected Conflict while observatory_probe_armed, got {err:?}"
            );
            rt_sleep.disarm_observatory_probe(vec![Vec::new()]).unwrap();

            let after_probe = rt_sleep
                .sleep(
                    crate::execution::SleepLevel::Level1,
                    Duration::from_secs(1),
                )
                .unwrap_err();
            assert!(
                !matches!(after_probe, Error::Admission(AdmissionError::Conflict(_))),
                "sleep must not return Conflict after disarming observatory probe, got {after_probe:?}"
            );

            rt_sleep.arm_exclusive_steering(vec![Vec::new()]).unwrap();
            let err_steer = rt_sleep
                .sleep(
                    crate::execution::SleepLevel::Level1,
                    Duration::from_secs(1),
                )
                .unwrap_err();
            assert!(
                matches!(err_steer, Error::Admission(AdmissionError::Conflict(_))),
                "expected Conflict while exclusive_steering_armed, got {err_steer:?}"
            );
            rt_sleep
                .disarm_exclusive_steering(vec![Vec::new()])
                .unwrap();

            let after_steer = rt_sleep
                .sleep(
                    crate::execution::SleepLevel::Level1,
                    Duration::from_secs(1),
                )
                .unwrap_err();
            assert!(
                !matches!(after_steer, Error::Admission(AdmissionError::Conflict(_))),
                "sleep must not return Conflict after disarming exclusive steering, got {after_steer:?}"
            );
        })
        .await
        .unwrap();

        // 4. all_streams_mask handles full 32-stream width without shift overflow.
        assert_eq!(all_streams_mask(0), 0);
        assert_eq!(all_streams_mask(1), 1);
        assert_eq!(all_streams_mask(4), 0b1111);
        assert_eq!(all_streams_mask(32), u32::MAX);
        assert_eq!(all_streams_mask(64), u32::MAX);

        task_p.abort();
        let _ = patch_rt.close();
    }
}
