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
    overlays::{
        AblationInput, AdditiveInput, OverlaySlotLease, SteeringRequest, admin_error,
        map_overlay_error, require_loopback_peer,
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
/// Bounded broadcast channel depth for live `ITAP`/`ITOK` frames.
const TAP_BROADCAST_CAPACITY: usize = 512;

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
    pub(crate) async fn subscribe(
        self: &Arc<Self>,
        runtime: Arc<ModelRuntime>,
    ) -> Result<TapSubscription> {
        let _guard = self.toggle_mu.lock().await;
        let rx = self.tx.subscribe();
        self.subscribers.fetch_add(1, Ordering::AcqRel);
        if !self.enabled_on_gpu.load(Ordering::Acquire) {
            let rt = Arc::clone(&runtime);
            let res = tokio::task::spawn_blocking(move || rt.set_tap_enable(true))
                .await
                .map_err(|e| Error::from(format!("tap enable task failed: {e}")))?;
            if let Err(err) = res {
                self.subscribers.fetch_sub(1, Ordering::AcqRel);
                return Err(err);
            }
            self.enabled_on_gpu.store(true, Ordering::Release);
        }
        Ok(TapSubscription {
            hub: Arc::clone(self),
            runtime,
            rx,
        })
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
        let count = token_ids.len().min(u16::MAX as usize);
        let header = TapTokenHeaderV1 {
            phase,
            num_tokens: count as u16,
            pos,
            timestamp_us: self.timestamp_us(),
        };
        let _ = self
            .tx
            .send(encode_framed_tap_tokens(&header, &token_ids[..count]));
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
/// `obs_patch_enable = [0]`, and `obs_patch_meta = [0; 5]` on drop (including client disconnect).
struct ProbeResetGuard {
    runtime: Arc<ModelRuntime>,
    reset_probe: bool,
    reset_patch: bool,
    armed: bool,
    probe_lock: Option<tokio::sync::OwnedMutexGuard<()>>,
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
            armed: reset_probe || reset_patch,
            probe_lock: Some(probe_lock),
        }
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
        if !self.armed {
            return Ok(());
        }
        self.armed = false;
        let per_rank = self.build_reset_uploads();
        let rt = Arc::clone(&self.runtime);
        let res = tokio::task::spawn_blocking(move || rt.disarm_observatory_probe(per_rank))
            .await
            .map_err(|e| Error::from(format!("observatory probe reset task failed: {e}")))?;
        drop(self.probe_lock.take());
        res
    }
}

impl Drop for ProbeResetGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        self.armed = false;
        let per_rank = self.build_reset_uploads();
        let rt = Arc::clone(&self.runtime);
        let probe_lock = self.probe_lock.take();
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn(async move {
                let _lock = probe_lock;
                let _ =
                    tokio::task::spawn_blocking(move || rt.disarm_observatory_probe(per_rank))
                        .await;
            });
        } else {
            let _lock = probe_lock;
            let _ = rt.disarm_observatory_probe(per_rank);
        }
    }
}

/// RAII restore guard for temporary sculpt-pin dynamic steering overlays in `/branch_steer`.
struct SteeringRestoreGuard {
    state: Arc<HttpState>,
    runtime: Arc<ModelRuntime>,
    base_spec: SteeringRequest,
    armed: bool,
    probe_lock: Option<tokio::sync::OwnedMutexGuard<()>>,
    steer_lock: Option<tokio::sync::OwnedMutexGuard<()>>,
}

impl SteeringRestoreGuard {
    async fn restore_now(mut self) -> Result<()> {
        if !self.armed {
            return Ok(());
        }
        self.armed = false;
        let state = Arc::clone(&self.state);
        let rt = Arc::clone(&self.runtime);
        let base = self.base_spec.clone();
        let res = tokio::task::spawn_blocking(move || {
            state
                .overlays
                .apply_steering_spec(base, &|uploads| rt.upload_rank_buffers(uploads))
                .map(|_| ())
        })
        .await
        .map_err(|e| Error::from(format!("branch_steer restore task failed: {e}")))?;
        drop(self.steer_lock.take());
        drop(self.probe_lock.take());
        res
    }
}

impl Drop for SteeringRestoreGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        self.armed = false;
        let state = Arc::clone(&self.state);
        let rt = Arc::clone(&self.runtime);
        let base = self.base_spec.clone();
        let probe_lock = self.probe_lock.take();
        let steer_lock = self.steer_lock.take();
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn(async move {
                let _probe = probe_lock;
                let _steer = steer_lock;
                let _ = tokio::task::spawn_blocking(move || {
                    let _ = state
                        .overlays
                        .apply_steering_spec(base, &|uploads| rt.upload_rank_buffers(uploads));
                })
                .await;
            });
        } else {
            let _probe = probe_lock;
            let _steer = steer_lock;
            let _ = state
                .overlays
                .apply_steering_spec(base, &|uploads| rt.upload_rank_buffers(uploads));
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

fn resolve_obs_core_parameters(
    state: &HttpState,
    model: &ModelConfig,
    lora_slot: Option<i32>,
    lora_scale: Option<f32>,
) -> Result<(CoreParameters, OverlayDigest, Option<Arc<OverlaySlotLease>>)> {
    let mut raw = CoreParameters::new();
    if let Some(slot) = lora_slot {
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
    if let Some(scale) = lora_scale {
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
    } else if lora_slot.is_some_and(|s| s >= 0)
        && model.contract.core_parameter("lora_scale").is_some()
    {
        raw.insert("lora_scale".to_owned(), 1.0);
    }
    let resolved = model.contract.resolve_core_parameters(&raw)?;
    let (digest, lease) = state.overlays.acquire_request_binding(model, &resolved)?;
    Ok((resolved, digest, lease))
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
    Prompt {
        tokens,
        prediction_tokens: Vec::new(),
        message_boundaries,
        data: PromptData {
            positions: (0..n).map(|i| [i as i64; 3]).collect(),
            vision_token_indices: vec![-1; n],
            ..PromptData::default()
        },
        conditioned_inputs: Vec::new(),
        conditioning: Vec::new(),
        sampling,
        core_parameters,
        max_new_tokens,
        reasoning_cut: None,
        stop_sequences,
        stop_strings: Vec::new(),
        grammar: None,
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
        observatory_probe,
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
        .route("/admin/observatory/tokenize", post(post_tokenize))
        .route("/admin/observatory/detokenize", post(post_detokenize))
        .route("/admin/observatory/render_chat", post(post_render_chat))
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
        .route("/admin/observatory/taps/stream", get(get_taps_stream))
        .with_state(state.clone())
        .route_layer(middleware::from_fn_with_state(state, super::authorize))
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

    Json(json!({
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
            "lexotomy": state.overlays.status_lexotomy_json(),
        }
    }))
    .into_response()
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
    let req: TokenizeRequest = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(e) => {
            return admin_error(
                StatusCode::BAD_REQUEST,
                format!("invalid tokenize payload: {e}"),
            );
        }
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
    let req: DetokenizeRequest = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(e) => {
            return admin_error(
                StatusCode::BAD_REQUEST,
                format!("invalid detokenize payload: {e}"),
            );
        }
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
}

async fn post_render_chat(State(state): State<Arc<HttpState>>, body: Bytes) -> Response {
    let req: RenderChatRequest = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(e) => {
            return admin_error(
                StatusCode::BAD_REQUEST,
                format!("invalid render_chat payload: {e}"),
            );
        }
    };
    let frontend = Arc::clone(&state.frontend);
    let model_cfg = state.runtime.config().clone();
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
        let (think_start, think_end) = resolve_think_token_ids(&frontend, &model_cfg);
        let in_thinking = compute_in_thinking(&rendered.token_ids, think_start, think_end);
        Ok::<_, Error>((rendered.token_ids, rendered.text, in_thinking))
    })
    .await;
    match result {
        Ok(Ok((token_ids, text, in_thinking))) => Json(json!({
            "token_ids": token_ids,
            "text": text,
            "in_thinking": in_thinking,
        }))
        .into_response(),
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
        let parsed: ProjectLogitsJson = match serde_json::from_slice(&raw) {
            Ok(p) => p,
            Err(e) => {
                return admin_error(
                    StatusCode::BAD_REQUEST,
                    format!("invalid project_logits JSON: {e}"),
                );
            }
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
    lora_slot: Option<i32>,
    #[serde(default)]
    lora_scale: Option<f32>,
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

fn pool_bf16_window(
    raw_bf16: &[u8],
    win_len: usize,
    hidden_dim: usize,
    pool: PoolKind,
    pos_start: usize,
    out_f32: &mut Vec<f32>,
) {
    match pool {
        PoolKind::AllTokens => {
            out_f32.reserve(win_len * hidden_dim);
            for chunk in raw_bf16[..win_len * hidden_dim * 2].chunks_exact(2) {
                out_f32.push(bf16_le_to_f32(chunk[0], chunk[1]));
            }
        }
        PoolKind::Last => {
            let base = (win_len - 1) * hidden_dim * 2;
            out_f32.reserve(hidden_dim);
            for chunk in raw_bf16[base..base + hidden_dim * 2].chunks_exact(2) {
                out_f32.push(bf16_le_to_f32(chunk[0], chunk[1]));
            }
        }
        PoolKind::Mean | PoolKind::MeanNoBos => {
            let start = if pool == PoolKind::MeanNoBos && pos_start == 0 && win_len > 1 {
                1
            } else {
                0
            };
            let count = (win_len - start) as f64;
            let mut acc = vec![0.0_f64; hidden_dim];
            for t in start..win_len {
                let row = &raw_bf16[t * hidden_dim * 2..(t + 1) * hidden_dim * 2];
                for (d, chunk) in row.chunks_exact(2).enumerate() {
                    acc[d] += f64::from(bf16_le_to_f32(chunk[0], chunk[1]));
                }
            }
            out_f32.reserve(hidden_dim);
            for sum in acc {
                out_f32.push((sum / count) as f32);
            }
        }
    }
}

async fn post_extract(State(state): State<Arc<HttpState>>, body: Bytes) -> Response {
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

    let req: ExtractRequest = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(e) => {
            return admin_error(
                StatusCode::BAD_REQUEST,
                format!("invalid extract payload: {e}"),
            );
        }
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

    let (core_params, overlay_digest, overlay_lease) = match resolve_obs_core_parameters(
        &state,
        model_cfg,
        req.lora_slot,
        req.lora_scale,
    ) {
        Ok(b) => b,
        Err(err) => return map_overlay_error(err),
    };

    let effective_layers: Vec<usize> = if req.layers.is_empty() {
        vec![probe_geom.num_layers - 1]
    } else {
        req.layers.clone()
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

    let mut setup_uploads = vec![
        OwnedUpload {
            buffer: "obs_probe_pos_start".to_owned(),
            offset: 0,
            bytes: (req.pos_start as i32).to_le_bytes().to_vec(),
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

    let mut out_f32: Vec<f32> = Vec::new();
    let mut token_counts: Vec<usize> = Vec::with_capacity(token_lists.len());
    let hidden_dim = probe_geom.hidden_dim;
    let layer_stride_bytes = probe_geom.probe_max_tokens * hidden_dim * 2;

    for tokens in token_lists {
        let win_len = (tokens.len() - req.pos_start).min(probe_geom.probe_max_tokens);
        token_counts.push(win_len);
        let salt = state.observatory.next_ephemeral_salt(state.run, "extract");
        let prompt = build_observatory_prompt(
            tokens,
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
        if let Err(err) = run_prompt_to_completion(&runtime, prompt).await {
            let _ = reset_guard.reset_now().await;
            return map_overlay_error(err);
        }

        let read_bytes = win_len * hidden_dim * 2;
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
            pool_bf16_window(
                &raw_bf16,
                win_len,
                hidden_dim,
                pool,
                req.pos_start,
                &mut out_f32,
            );
        }
    }

    if let Err(err) = reset_guard.reset_now().await {
        return map_overlay_error(err);
    }

    let payload = encode_f32_le(&out_f32);
    let header_json = json!({
        "num_prompts": token_counts.len(),
        "layers": effective_layers,
        "pool": req.pool,
        "readout": req.readout,
        "hidden_dim": hidden_dim,
        "token_counts": token_counts,
        "f32_count": out_f32.len(),
    });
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
    lora_slot: Option<i32>,
    #[serde(default)]
    lora_scale: Option<f32>,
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

    let req: PatchedForwardRequest = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(e) => {
            return admin_error(
                StatusCode::BAD_REQUEST,
                format!("invalid patched_forward payload: {e}"),
            );
        }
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

    let (core_params, overlay_digest, overlay_lease) = match resolve_obs_core_parameters(
        &state,
        model_cfg,
        req.lora_slot,
        req.lora_scale,
    ) {
        Ok(b) => b,
        Err(err) => return map_overlay_error(err),
    };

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
    let prompt = build_observatory_prompt(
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
    lora_slot: Option<i32>,
    #[serde(default)]
    lora_scale: Option<f32>,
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

    let req: PatchscopeRequest = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(e) => {
            return admin_error(
                StatusCode::BAD_REQUEST,
                format!("invalid patchscope payload: {e}"),
            );
        }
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

    let (core_params, overlay_digest, overlay_lease) = match resolve_obs_core_parameters(
        &state,
        model_cfg,
        req.lora_slot,
        req.lora_scale,
    ) {
        Ok(b) => b,
        Err(err) => return map_overlay_error(err),
    };

    let probe_lock = Arc::clone(&state.observatory.probe_mu).lock_owned().await;
    let reset_guard = ProbeResetGuard::new(Arc::clone(&runtime), false, true, probe_lock);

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

    let stop_sequences: Vec<Vec<u32>> = req.stop_ids.into_iter().map(|id| vec![id]).collect();
    let salt = state.observatory.next_ephemeral_salt(state.run, "patchscope");
    let prompt = build_observatory_prompt(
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
    let gen_res = run_prompt_to_completion(&runtime, prompt).await;
    if let Err(err) = reset_guard.reset_now().await {
        return map_overlay_error(err);
    }
    let (token_ids, _, _, _) = match gen_res {
        Ok(res) => res,
        Err(err) => return map_overlay_error(err),
    };

    let frontend = Arc::clone(&state.frontend);
    let ids_for_decode = token_ids.clone();
    let text = match tokio::task::spawn_blocking(move || frontend.decode(&ids_for_decode, false))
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
    lora_slot: Option<i32>,
    #[serde(default)]
    lora_scale: Option<f32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DecisionQuestionInput {
    #[serde(default)]
    suffix_ids: Vec<u32>,
    option_token_ids: Vec<Vec<u32>>,
}

async fn post_decisions(State(state): State<Arc<HttpState>>, body: Bytes) -> Response {
    let started = Instant::now();
    let runtime = match state.overlay_runtime() {
        Ok(rt) => Arc::clone(rt),
        Err(err) => return map_overlay_error(err),
    };
    let req: DecisionsRequest = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(e) => {
            return admin_error(
                StatusCode::BAD_REQUEST,
                format!("invalid decisions payload: {e}"),
            );
        }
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

    let (core_params, overlay_digest, overlay_lease) = match resolve_obs_core_parameters(
        &state,
        model_cfg,
        req.lora_slot,
        req.lora_scale,
    ) {
        Ok(b) => b,
        Err(err) => return map_overlay_error(err),
    };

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
            let anchor_prompt = build_observatory_prompt(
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
                vec![req.prefix_ids.len()],
                None,
            );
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
            let boundaries = if req.reuse_prefix && !req.prefix_ids.is_empty() {
                vec![req.prefix_ids.len()]
            } else {
                Vec::new()
            };
            let prompt = build_observatory_prompt(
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
            let prompt = build_observatory_prompt(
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
    lora_slot: Option<i32>,
    #[serde(default)]
    lora_scale: Option<f32>,
}

fn default_one_usize() -> usize {
    1
}

async fn post_nll(State(state): State<Arc<HttpState>>, body: Bytes) -> Response {
    let runtime = match state.overlay_runtime() {
        Ok(rt) => Arc::clone(rt),
        Err(err) => return map_overlay_error(err),
    };
    if !state.observatory.geometry().scored_prefill_enabled {
        return feature_unavailable(
            "ScoredPrefill graphs are not exported in this model core",
        );
    }
    let req: NllRequest = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(e) => {
            return admin_error(StatusCode::BAD_REQUEST, format!("invalid nll payload: {e}"));
        }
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

    let (core_params, overlay_digest, overlay_lease) = match resolve_obs_core_parameters(
        &state,
        model_cfg,
        req.lora_slot,
        req.lora_scale,
    ) {
        Ok(b) => b,
        Err(err) => return map_overlay_error(err),
    };

    let salt = state.observatory.next_ephemeral_salt(state.run, "nll");
    let prompt = build_observatory_prompt(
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
                nll_sum -= f64::from(val.value.logprob);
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
    lora_slot: Option<i32>,
    #[serde(default)]
    lora_scale: Option<f32>,
    #[serde(default)]
    capture_taps: bool,
}

fn default_branch_mode() -> String {
    "sustained".to_owned()
}

fn default_branch_max_tokens() -> u32 {
    256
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
            let stream_mask = pin.stream_mask.unwrap_or((1u32 << num_streams) - 1);
            merged.ablations.push(AblationInput {
                direction,
                layer_start: l_start,
                layer_end: l_end,
                stream_mask,
                positive_only: pin.positive_only,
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
        frontend.decode(&reasoning_ids, false)?
    };
    let text = if text_ids.is_empty() {
        String::new()
    } else {
        frontend.decode(&text_ids, false)?
    };
    Ok((reasoning, text))
}

async fn post_branch_steer(State(state): State<Arc<HttpState>>, body: Bytes) -> Response {
    let runtime = match state.overlay_runtime() {
        Ok(rt) => Arc::clone(rt),
        Err(err) => return map_overlay_error(err),
    };
    let req: BranchSteerRequest = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(e) => {
            return admin_error(
                StatusCode::BAD_REQUEST,
                format!("invalid branch_steer payload: {e}"),
            );
        }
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

    let probe_lock = Arc::clone(&state.observatory.probe_mu).lock_owned().await;
    let steer_lock = Arc::clone(state.overlays.mutation_lock()).lock_owned().await;

    let base_spec = state.overlays.snapshot_steering();
    let branch_spec = match merge_branch_pins(
        &base_spec,
        req.pins,
        steer_geom.num_layers,
        steer_geom.num_streams,
    ) {
        Ok(s) => s,
        Err(err) => return map_overlay_error(err),
    };

    let restore_guard = SteeringRestoreGuard {
        state: Arc::clone(&state),
        runtime: Arc::clone(&runtime),
        base_spec: base_spec.clone(),
        armed: true,
        probe_lock: Some(probe_lock),
        steer_lock: Some(steer_lock),
    };

    // Upload base + temporary pins.
    {
        let st_apply = Arc::clone(&state);
        let rt_apply = Arc::clone(&runtime);
        if let Err(err) = tokio::task::spawn_blocking(move || {
            st_apply
                .overlays
                .apply_steering_spec(branch_spec, &|uploads| rt_apply.upload_rank_buffers(uploads))
                .map(|_| ())
        })
        .await
        .map_err(|e| Error::from(format!("branch_steer apply task failed: {e}")))
        .and_then(|r| r)
        {
            let _ = restore_guard.restore_now().await;
            return map_overlay_error(err);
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
            Err(err) => {
                let _ = restore_guard.restore_now().await;
                return map_overlay_error(err);
            }
        }
    } else {
        None
    };
    let recorder: Option<Arc<Mutex<Vec<u8>>>> =
        req.capture_taps.then(|| Arc::new(Mutex::new(Vec::new())));

    let (core_params, overlay_digest, overlay_lease) = match resolve_obs_core_parameters(
        &state,
        model_cfg,
        req.lora_slot,
        req.lora_scale,
    ) {
        Ok(b) => b,
        Err(err) => {
            drop(tap_sub);
            let _ = restore_guard.restore_now().await;
            return map_overlay_error(err);
        }
    };

    let branch_pos = req.prefix_ids.len();
    let generated_tokens: Vec<u32> = if req.mode == "impulse" {
        let salt1 = state
            .observatory
            .next_ephemeral_salt(state.run, "branch-imp1");
        let p1 = build_observatory_prompt(
            req.prefix_ids.clone(),
            core_params.clone(),
            overlay_digest,
            overlay_lease.clone(),
            sampling.clone(),
            1,
            false,
            false,
            PrefixCacheWritePolicy::NoStore,
            Some(salt1),
            false,
            Vec::new(),
            false,
            Vec::new(),
            Vec::new(),
            recorder.clone(),
        );
        let first_tokens = match run_prompt_to_completion(&runtime, p1).await {
            Ok((toks, _, _, _)) => toks,
            Err(err) => {
                drop(tap_sub);
                let _ = restore_guard.restore_now().await;
                return map_overlay_error(err);
            }
        };
        // Restore base steering immediately before decoding remaining tokens.
        if let Err(err) = restore_guard.restore_now().await {
            drop(tap_sub);
            return map_overlay_error(err);
        }
        let hit_eos = first_tokens
            .last()
            .is_some_and(|t| model_cfg.eos_token_ids.contains(t));
        if first_tokens.is_empty() || hit_eos || req.max_tokens <= 1 {
            first_tokens
        } else {
            let (_, base_digest, base_lease) = match resolve_obs_core_parameters(
                &state,
                model_cfg,
                req.lora_slot,
                req.lora_scale,
            ) {
                Ok(b) => b,
                Err(err) => {
                    drop(tap_sub);
                    return map_overlay_error(err);
                }
            };
            let mut cont_ids = req.prefix_ids.clone();
            cont_ids.extend_from_slice(&first_tokens);
            let salt2 = state
                .observatory
                .next_ephemeral_salt(state.run, "branch-imp2");
            let p2 = build_observatory_prompt(
                cont_ids,
                core_params,
                base_digest,
                base_lease,
                sampling,
                req.max_tokens - 1,
                false,
                false,
                PrefixCacheWritePolicy::NoStore,
                Some(salt2),
                false,
                Vec::new(),
                false,
                Vec::new(),
                Vec::new(),
                recorder.clone(),
            );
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
        let salt = state.observatory.next_ephemeral_salt(state.run, "branch");
        let p = build_observatory_prompt(
            req.prefix_ids.clone(),
            core_params,
            overlay_digest,
            overlay_lease,
            sampling,
            req.max_tokens,
            false,
            false,
            PrefixCacheWritePolicy::NoStore,
            Some(salt),
            false,
            Vec::new(),
            false,
            Vec::new(),
            Vec::new(),
            recorder.clone(),
        );
        let res = run_prompt_to_completion(&runtime, p).await;
        if let Err(err) = restore_guard.restore_now().await {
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

    let taps_b64 = recorder.map(|rec| {
        let bytes = rec.lock().unwrap_or_else(|e| e.into_inner());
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
    let stream = async_stream::stream! {
        let mut sub = sub;
        loop {
            match sub.recv().await {
                Ok(frame) => {
                    yield Ok::<Bytes, std::io::Error>(Bytes::copy_from_slice(&frame));
                }
                Err(broadcast::error::RecvError::Lagged(_)) => continue,
                Err(broadcast::error::RecvError::Closed) => break,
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

    #[derive(Default)]
    struct MockObsTelemetry {
        rank0_store: HashMap<String, Vec<u8>>,
        upload_history: Vec<Vec<Vec<OwnedUpload>>>,
        read_counts: HashMap<String, usize>,
        submit_log: Vec<(GraphKind, bool)>,
        proj_chunks_executed: usize,
        fail_proj_on_chunk: Option<usize>,
        scored_prefills_seen: usize,
        scored_prefill_saw_probe_armed: Vec<bool>,
        last_patch_vec_uploaded: Option<Vec<f32>>,
        last_patch_meta_armed: Option<[i32; 5]>,
        /// Optional scripted decode token sequence (terminated by EOS = 2).
        decode_script: Vec<i64>,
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
                    vector: None,
                };
            }

            if kind == GraphKind::ScoredPrefill {
                let probe_on = Self::read_i32_store(&tel.rank0_store, "obs_probe_enable", 0) != 0;
                let patch_on = Self::read_i32_store(&tel.rank0_store, "obs_patch_enable", 0) != 0;
                tel.scored_prefills_seen += 1;
                tel.scored_prefill_saw_probe_armed.push(probe_on || patch_on);

                let targets = find_i32s("prompt_target_tokens");
                let mut plps = Vec::with_capacity(targets.len());
                for &t in &targets {
                    if t < 0 {
                        plps.push(None);
                    } else {
                        let tok = t as u32;
                        let lp = -0.5_f32 - 0.1_f32 * ((tok % 5) as f32);
                        plps.push(Some(PromptLogprobs {
                            value: TokenLogprobs {
                                token: tok,
                                logprob: lp,
                                top: Vec::new(),
                            },
                            rank: 0,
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
                                let mut v = (l as f32) * 0.25 + (pos as f32) * 0.5 + (d as f32) * 0.125;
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
            if matches!(
                kind,
                GraphKind::Prefill
                    | GraphKind::TerminalPrefill
                    | GraphKind::ScoredPrefill
                    | GraphKind::Decode
                    | GraphKind::Speculative
                    | GraphKind::Mixed
            ) && Self::read_i32_store(&tel.rank0_store, "obs_tap_enable", 0) != 0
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
            if let Some(front) = self.outstanding.front()
                && self.manifest.graphs[front.graph_index].kind == GraphKind::ScoredPrefill
                && self.hold_scored.load(Ordering::Acquire)
            {
                return Ok(None);
            }
            Ok(self.outstanding.pop_front())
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
            speculative_widths: vec![],
            speculative_fixed_width: None,
            speculative_token_capacity: 64,
            decode_weight_bytes: 0,
            device_pages: None,
        };
        // Drop Speculative graphs to keep deterministic single-token decode in tests.
        config
            .contract
            .graphs
            .retain(|g| g.kind != crate::model::contract::GraphOperation::Speculative);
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
        let tel_clone = Arc::clone(&telemetry);
        let hold_clone = Arc::clone(&hold_scored);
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
            max_body_bytes: 1024 * 1024,
            frontend_capacity: 2,
            ingress_capacity: 16,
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
        });
        (state, runtime, telemetry, hold_scored)
    }

    fn http_request_bytes(
        addr: std::net::SocketAddr,
        method: &str,
        path: &str,
        content_type: Option<&str>,
        body: &[u8],
    ) -> (u16, HashMap<String, String>, Vec<u8>) {
        let mut sock = TcpStream::connect(addr).unwrap();
        sock.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        let mut req = format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n");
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
            b"GET /admin/observatory/taps/stream HTTP/1.1\r\nHost: localhost\r\n\r\n",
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
        assert_eq!(ps["token_ids"], json!([65, 66, 2]));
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
        assert_eq!(bs["token_ids"], json!([120, 65, 121, 66, 2]));
        assert_eq!(bs["reasoning"], "A");
        assert!(bs["text"].as_str().unwrap().starts_with('B'));
        let taps_b64 = bs["taps_b64"].as_str().unwrap();
        let taps_raw = base64::engine::general_purpose::STANDARD
            .decode(taps_b64)
            .unwrap();
        assert_eq!(taps_raw.len(), 5 * 8 * 8 * 2);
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
}
