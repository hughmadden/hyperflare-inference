/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! CPU-side shadow/delta Engram overlay and untrusted-span provenance gate.
//!
//! When inactive (`active == false`), every gather takes a single atomic load
//! and executes zero extra work, guaranteeing `0-ULP` stock parity. When active,
//! rows are patched in FP32 and re-encoded into the table's native format
//! (`FP8 E4M3FN + UE8M0` block-32 scales or `BF16`) directly in the output
//! staging / mapped-host buffers without mutating the underlying RAM tables or
//! disk row cache.

use std::{
    collections::HashMap,
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use super::Planes;
use crate::Result;

/// Per-local-column head & row mapping translating rank-local mailbox IDs (`HAS_REMAP`)
/// back into global `(global_head, global_checkpoint_row)` coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct EngramHeadRemap {
    /// Global head index (`0 .. total_heads - 1`) owned at this local staged column.
    pub(crate) global_head: u16,
    /// Global checkpoint row range `[source_start, source_end)` before shard remapping.
    pub(crate) source_start: u64,
    pub(crate) source_end: u64,
    /// Sharded global row start (`wire::EngramHash::offsets[global_head]`).
    pub(crate) sharded_start: u64,
    /// Rank-local mailbox destination start (`partition.row_mapping[global_head][2]`).
    pub(crate) local_dst: u64,
}

impl EngramHeadRemap {
    /// Translate a rank-local mailbox row ID (`local_id >= 0`) back to its global
    /// checkpoint row index, or `None` if `local_id` falls outside this head's local span.
    #[inline]
    pub(crate) fn local_to_global_row(self, local_id: u64) -> Option<u64> {
        let head_rows = self.source_end.saturating_sub(self.source_start);
        let offset = local_id.checked_sub(self.local_dst)?;
        if head_rows == 0 || offset < head_rows {
            Some(self.source_start.saturating_add(offset))
        } else {
            None
        }
    }

    /// Translate a global checkpoint row index in `[source_start, source_end)` to its
    /// rank-local mailbox row ID.
    #[inline]
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn global_to_local_row(self, global_row: u64) -> Option<u64> {
        if global_row < self.source_start || global_row >= self.source_end {
            return None;
        }
        Some(self.local_dst.saturating_add(global_row - self.source_start))
    }
}

/// Full logical & rank-local head/row layout carried on [`super::Table`] for CPU shadow
/// Engram overlays across single-rank, multi-thread TP, and multi-host `RankPeers::Processes`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct EngramTableLayout {
    /// Total logical heads across all ranks (e.g., `24` on DeepSeek-V4.1-Flash).
    pub(crate) total_heads: usize,
    /// Total logical table rows across all ranks (`wire::EngramTable::rows`).
    pub(crate) total_rows: u64,
    /// Global head indices owned by this rank in exact GPU staged column order
    /// (empty on rank-independent unpartitioned shared tables so `shares_delivery_with`
    /// remains true across local ranks).
    pub(crate) global_heads: Vec<u16>,
    /// Per-local-column `HAS_REMAP` metadata aligned 1:1 with `global_heads`.
    pub(crate) head_remaps: Vec<EngramHeadRemap>,
    /// Global checkpoint `[source_start, source_end)` bounds for every logical head
    /// `0 .. total_heads - 1` (present on every rank from `wire::EngramHash`).
    pub(crate) all_head_bounds: Vec<(u64, u64)>,
    /// World size used to partition this table.
    pub(crate) world_size: usize,
}

/// Compute strided canonical LCM head indices owned by `rank` in `0..world`, matching
/// `EmbeddingHeadPartition.rank_heads(total_heads, rank, world)` when `lcm_shards == world`.
#[inline]
pub(crate) fn strided_rank_global_head(
    rank: usize,
    local_head_slot: usize,
    world_size: usize,
) -> u16 {
    (rank.saturating_add(local_head_slot.saturating_mul(world_size.max(1)))) as u16
}

/// Native row encoding supported by CPU-side shadow Engram patching.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EngramRowFormat {
    /// OCP MXFP8: `head_dim` E4M3FN weight bytes + `head_dim / 32` UE8M0 block-32 scale bytes.
    Fp8E4m3E8m0 { head_dim: usize },
    /// Single-plane little-endian IEEE BF16 (`head_dim * 2` bytes per row).
    Bf16 { head_dim: usize },
}

impl EngramRowFormat {
    /// Infer the native row format from a table's `(weights, scales)` plane geometry.
    pub(crate) fn from_planes(planes: &Planes) -> Option<Self> {
        let w_bytes = planes.weights.row_bytes;
        match &planes.scales {
            Some(scales) => {
                let s_bytes = scales.row_bytes;
                if s_bytes > 0 && w_bytes == s_bytes.saturating_mul(32) {
                    Some(Self::Fp8E4m3E8m0 { head_dim: w_bytes })
                } else {
                    None
                }
            }
            None => {
                if w_bytes >= 2 && w_bytes % 2 == 0 {
                    Some(Self::Bf16 {
                        head_dim: w_bytes / 2,
                    })
                } else {
                    None
                }
            }
        }
    }

    pub(crate) const fn head_dim(self) -> usize {
        match self {
            Self::Fp8E4m3E8m0 { head_dim } | Self::Bf16 { head_dim } => head_dim,
        }
    }

    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Fp8E4m3E8m0 { .. } => "fp8_e4m3_e8m0",
            Self::Bf16 { .. } => "bf16",
        }
    }
}

/// Key identifying one Engram embedding row `(layer_idx, head_idx, row_index)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct EngramRowKey {
    pub layer_idx: u16,
    pub head_idx: u16,
    pub row_index: u64,
}

/// Immutable snapshot of the active CPU shadow/delta Engram overlay and provenance gate.
#[derive(Clone, Debug)]
#[cfg_attr(not(feature = "server"), allow(dead_code))]
pub(crate) struct EngramOverlayState {
    pub deltas: HashMap<EngramRowKey, Vec<f32>>,
    pub untrusted_scale: f32,
    pub untrusted_dampen: HashMap<EngramRowKey, f32>,
    pub untrusted_marker: Option<Vec<f32>>,
    pub untrusted_layer_markers: HashMap<u16, Vec<f32>>,
    pub has_provenance_rules: bool,
    pub digest: [u8; 32],
}

impl EngramOverlayState {
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(crate) fn new(
        deltas: HashMap<EngramRowKey, Vec<f32>>,
        untrusted_scale: f32,
        untrusted_dampen: HashMap<EngramRowKey, f32>,
        untrusted_marker: Option<Vec<f32>>,
        untrusted_layer_markers: HashMap<u16, Vec<f32>>,
        digest: [u8; 32],
    ) -> Self {
        let has_provenance_rules = untrusted_scale != 1.0
            || !untrusted_dampen.is_empty()
            || untrusted_marker.is_some()
            || !untrusted_layer_markers.is_empty();
        Self {
            deltas,
            untrusted_scale,
            untrusted_dampen,
            untrusted_marker,
            untrusted_layer_markers,
            has_provenance_rules,
            digest,
        }
    }
}

/// Immutable per-step overlay + provenance snapshot captured when a step is submitted so
/// in-flight Engram worker tasks and multi-chunk steps never observe live hot-overwrite drift.
#[derive(Clone)]
struct StepOverlaySnapshot {
    state: Arc<EngramOverlayState>,
    mask: Option<Arc<[bool]>>,
}

/// Shared lock-free-checked handle connecting HTTP `/admin/engram_overlay` and scheduler
/// step submission to Engram CPU gather workers.
pub(crate) struct EngramOverlayHandle {
    active: AtomicBool,
    has_provenance: AtomicBool,
    state: RwLock<Option<Arc<EngramOverlayState>>>,
    step_snapshot_count: AtomicUsize,
    step_snapshots: Mutex<HashMap<u64, StepOverlaySnapshot>>,
    step_masks: Mutex<HashMap<u64, Arc<[bool]>>>,
}

impl Default for EngramOverlayHandle {
    fn default() -> Self {
        Self::new()
    }
}

impl EngramOverlayHandle {
    pub(crate) fn new() -> Self {
        Self {
            active: AtomicBool::new(false),
            has_provenance: AtomicBool::new(false),
            state: RwLock::new(None),
            step_snapshot_count: AtomicUsize::new(0),
            step_snapshots: Mutex::new(HashMap::new()),
            step_masks: Mutex::new(HashMap::new()),
        }
    }

    /// Replace the active overlay state (`None` restores the `0-ULP` stock fast path).
    ///
    /// Existing per-step snapshots in `step_snapshots` remain intact until their owning
    /// steps complete (`clear_step`), ensuring in-flight multi-chunk gathers see an
    /// immutable snapshot.
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(crate) fn set(&self, next: Option<Arc<EngramOverlayState>>) {
        let is_active = next.is_some();
        let has_prov = next.as_ref().is_some_and(|s| s.has_provenance_rules);
        {
            let mut guard = self.state.write().unwrap_or_else(|e| e.into_inner());
            *guard = next;
        }
        self.has_provenance.store(has_prov, Ordering::Release);
        self.active.store(is_active, Ordering::Release);
        if !has_prov {
            self.step_masks
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clear();
        }
    }

    /// Fast lock-free check whether any Engram overlay (delta or provenance) is active.
    #[inline]
    pub(crate) fn is_active(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }

    /// Fast lock-free check used by `Worker::submit` to avoid constructing per-token masks
    /// unless provenance gating is actively configured.
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    #[inline]
    pub(crate) fn needs_step_provenance(&self) -> bool {
        self.active.load(Ordering::Acquire) && self.has_provenance.load(Ordering::Acquire)
    }

    /// Load the active overlay snapshot only when the atomic gate is set.
    #[inline]
    pub(crate) fn load_if_active(&self) -> Option<Arc<EngramOverlayState>> {
        if !self.active.load(Ordering::Acquire) {
            return None;
        }
        self.state
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Snapshot the currently active `Arc<EngramOverlayState>` and optional per-token
    /// untrusted-span mask for execution step `sequence`. Returns `true` if a snapshot
    /// was registered (and must later be cleared via [`Self::clear_step`]).
    pub(crate) fn register_step(&self, sequence: u64, mask: Option<Arc<[bool]>>) -> bool {
        let Some(state) = self.load_if_active() else {
            return false;
        };
        let mut snaps = self
            .step_snapshots
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let inserted = snaps
            .insert(sequence, StepOverlaySnapshot { state, mask })
            .is_none();
        if inserted {
            self.step_snapshot_count.fetch_add(1, Ordering::Release);
        }
        true
    }

    /// Release the per-step overlay snapshot and provenance mask once step `sequence`
    /// completes or is aborted.
    pub(crate) fn clear_step(&self, sequence: u64) {
        if self.step_snapshot_count.load(Ordering::Acquire) != 0 {
            let mut snaps = self
                .step_snapshots
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if snaps.remove(&sequence).is_some() {
                self.step_snapshot_count.fetch_sub(1, Ordering::Release);
            }
        }
        if self.has_provenance.load(Ordering::Acquire) {
            let mut masks = self.step_masks.lock().unwrap_or_else(|e| e.into_inner());
            masks.remove(&sequence);
        }
    }

    /// Load the immutable `(overlay_state, optional_step_mask)` for `sequence`.
    ///
    /// Fast path on stock idle traffic executes two atomic loads with zero locking.
    #[inline]
    pub(crate) fn load_for_step(
        &self,
        sequence: u64,
    ) -> Option<(Arc<EngramOverlayState>, Option<Arc<[bool]>>)> {
        let has_snaps = self.step_snapshot_count.load(Ordering::Acquire) != 0;
        if !has_snaps && !self.active.load(Ordering::Acquire) {
            return None;
        }
        if has_snaps {
            let snaps = self
                .step_snapshots
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(snap) = snaps.get(&sequence) {
                return Some((Arc::clone(&snap.state), snap.mask.clone()));
            }
        }
        let state = self.load_if_active()?;
        let mask = self.step_mask(sequence);
        Some((state, mask))
    }

    /// Register the packed-token untrusted-span mask for execution step `sequence`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn register_step_mask(&self, sequence: u64, mask: Arc<[bool]>) {
        if !self.register_step(sequence, Some(Arc::clone(&mask))) {
            let mut masks = self.step_masks.lock().unwrap_or_else(|e| e.into_inner());
            masks.insert(sequence, mask);
        }
    }

    /// Release the packed-token mask once execution step `sequence` completes or is aborted.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn clear_step_mask(&self, sequence: u64) {
        self.clear_step(sequence);
    }

    /// Look up the packed-token untrusted-span mask for `sequence`, if registered.
    pub(crate) fn step_mask(&self, sequence: u64) -> Option<Arc<[bool]>> {
        if self.step_snapshot_count.load(Ordering::Acquire) != 0 {
            let snaps = self
                .step_snapshots
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(snap) = snaps.get(&sequence) {
                return snap.mask.clone();
            }
        }
        if !self.has_provenance.load(Ordering::Acquire) {
            return None;
        }
        self.step_masks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&sequence)
            .cloned()
    }
}

/// Deterministic binary wire encoding for broadcasting an `Option<&EngramOverlayState>`
/// over `RankStream` (`RankPeers::Processes`) without external serialization crates.
#[cfg_attr(not(feature = "server"), allow(dead_code))]
pub(crate) fn encode_engram_overlay_state(state: Option<&EngramOverlayState>) -> Vec<u8> {
    let Some(state) = state else {
        return vec![0u8];
    };
    let mut out = Vec::with_capacity(64 + state.deltas.len() * 256);
    out.push(1u8);
    out.extend_from_slice(&state.digest);
    out.extend_from_slice(&state.untrusted_scale.to_le_bytes());

    let mut delta_keys: Vec<EngramRowKey> = state.deltas.keys().copied().collect();
    delta_keys.sort_unstable();
    out.extend_from_slice(&(delta_keys.len() as u64).to_le_bytes());
    for key in delta_keys {
        out.extend_from_slice(&key.layer_idx.to_le_bytes());
        out.extend_from_slice(&key.head_idx.to_le_bytes());
        out.extend_from_slice(&key.row_index.to_le_bytes());
        let vec = &state.deltas[&key];
        out.extend_from_slice(&(vec.len() as u32).to_le_bytes());
        for &v in vec {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }

    let mut dampen_keys: Vec<EngramRowKey> = state.untrusted_dampen.keys().copied().collect();
    dampen_keys.sort_unstable();
    out.extend_from_slice(&(dampen_keys.len() as u64).to_le_bytes());
    for key in dampen_keys {
        out.extend_from_slice(&key.layer_idx.to_le_bytes());
        out.extend_from_slice(&key.head_idx.to_le_bytes());
        out.extend_from_slice(&key.row_index.to_le_bytes());
        out.extend_from_slice(&state.untrusted_dampen[&key].to_le_bytes());
    }

    match &state.untrusted_marker {
        Some(vec) => {
            out.push(1u8);
            out.extend_from_slice(&(vec.len() as u32).to_le_bytes());
            for &v in vec {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        None => out.push(0u8),
    }

    let mut marker_layers: Vec<u16> = state.untrusted_layer_markers.keys().copied().collect();
    marker_layers.sort_unstable();
    out.extend_from_slice(&(marker_layers.len() as u64).to_le_bytes());
    for layer in marker_layers {
        out.extend_from_slice(&layer.to_le_bytes());
        let vec = &state.untrusted_layer_markers[&layer];
        out.extend_from_slice(&(vec.len() as u32).to_le_bytes());
        for &v in vec {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

/// Decode a binary `EngramOverlayState` payload broadcast over `RankStream`.
pub(crate) fn decode_engram_overlay_state(bytes: &[u8]) -> Result<Option<Arc<EngramOverlayState>>> {
    let mut pos = 0usize;
    let take = |pos: &mut usize, n: usize| -> Result<&[u8]> {
        let end = pos
            .checked_add(n)
            .filter(|&e| e <= bytes.len())
            .ok_or("truncated EngramOverlayState IPC payload")?;
        let slice = &bytes[*pos..end];
        *pos = end;
        Ok(slice)
    };
    let take_u8 = |pos: &mut usize| -> Result<u8> { Ok(take(pos, 1)?[0]) };
    let take_u16 = |pos: &mut usize| -> Result<u16> {
        Ok(u16::from_le_bytes(take(pos, 2)?.try_into().unwrap()))
    };
    let take_u32 = |pos: &mut usize| -> Result<u32> {
        Ok(u32::from_le_bytes(take(pos, 4)?.try_into().unwrap()))
    };
    let take_u64 = |pos: &mut usize| -> Result<u64> {
        Ok(u64::from_le_bytes(take(pos, 8)?.try_into().unwrap()))
    };
    let take_f32 = |pos: &mut usize| -> Result<f32> {
        let v = f32::from_le_bytes(take(pos, 4)?.try_into().unwrap());
        if !v.is_finite() {
            return Err("non-finite float in EngramOverlayState IPC payload".into());
        }
        Ok(v)
    };
    let take_f32_vec = |pos: &mut usize| -> Result<Vec<f32>> {
        let len = take_u32(pos)? as usize;
        let byte_len = len
            .checked_mul(4)
            .ok_or("EngramOverlayState vector length overflow")?;
        let raw = take(pos, byte_len)?;
        let mut out = Vec::with_capacity(len);
        for chunk in raw.chunks_exact(4) {
            let v = f32::from_le_bytes(chunk.try_into().unwrap());
            if !v.is_finite() {
                return Err("non-finite float in EngramOverlayState vector".into());
            }
            out.push(v);
        }
        Ok(out)
    };

    let present = take_u8(&mut pos)?;
    match present {
        0 => {
            if pos != bytes.len() {
                return Err("trailing bytes in clear EngramOverlayState IPC payload".into());
            }
            return Ok(None);
        }
        1 => {}
        other => {
            return Err(format!("invalid EngramOverlayState IPC presence tag {other}").into());
        }
    }

    let digest: [u8; 32] = take(&mut pos, 32)?.try_into().unwrap();
    let untrusted_scale = take_f32(&mut pos)?;
    if untrusted_scale < 0.0 {
        return Err("negative untrusted_scale in EngramOverlayState IPC payload".into());
    }

    let delta_count = usize::try_from(take_u64(&mut pos)?)
        .map_err(|_| "EngramOverlayState delta count overflow")?;
    if delta_count > bytes.len().saturating_sub(pos) / 16 {
        return Err("invalid EngramOverlayState delta count".into());
    }
    let mut deltas = HashMap::with_capacity(delta_count);
    for _ in 0..delta_count {
        let layer_idx = take_u16(&mut pos)?;
        let head_idx = take_u16(&mut pos)?;
        let row_index = take_u64(&mut pos)?;
        let vec = take_f32_vec(&mut pos)?;
        deltas.insert(
            EngramRowKey {
                layer_idx,
                head_idx,
                row_index,
            },
            vec,
        );
    }

    let dampen_count = usize::try_from(take_u64(&mut pos)?)
        .map_err(|_| "EngramOverlayState dampen count overflow")?;
    if dampen_count > bytes.len().saturating_sub(pos) / 16 {
        return Err("invalid EngramOverlayState dampen count".into());
    }
    let mut untrusted_dampen = HashMap::with_capacity(dampen_count);
    for _ in 0..dampen_count {
        let layer_idx = take_u16(&mut pos)?;
        let head_idx = take_u16(&mut pos)?;
        let row_index = take_u64(&mut pos)?;
        let scale = take_f32(&mut pos)?;
        if scale < 0.0 {
            return Err("negative untrusted_dampen scale in EngramOverlayState IPC payload".into());
        }
        untrusted_dampen.insert(
            EngramRowKey {
                layer_idx,
                head_idx,
                row_index,
            },
            scale,
        );
    }

    let untrusted_marker = match take_u8(&mut pos)? {
        0 => None,
        1 => Some(take_f32_vec(&mut pos)?),
        other => {
            return Err(format!("invalid EngramOverlayState marker tag {other}").into());
        }
    };

    let layer_marker_count = usize::try_from(take_u64(&mut pos)?)
        .map_err(|_| "EngramOverlayState layer marker count overflow")?;
    if layer_marker_count > bytes.len().saturating_sub(pos) / 6 {
        return Err("invalid EngramOverlayState layer marker count".into());
    }
    let mut untrusted_layer_markers = HashMap::with_capacity(layer_marker_count);
    for _ in 0..layer_marker_count {
        let layer = take_u16(&mut pos)?;
        let vec = take_f32_vec(&mut pos)?;
        untrusted_layer_markers.insert(layer, vec);
    }

    if pos != bytes.len() {
        return Err("trailing bytes in EngramOverlayState IPC payload".into());
    }

    Ok(Some(Arc::new(EngramOverlayState::new(
        deltas,
        untrusted_scale,
        untrusted_dampen,
        untrusted_marker,
        untrusted_layer_markers,
        digest,
    ))))
}

/// OCP MXFP8 UE8M0 scale decode: `2^(byte - 127)` for `byte in 0..=254`, `NaN` for `0xFF`.
#[inline]
pub(crate) fn decode_e8m0(byte: u8) -> f32 {
    if byte == 0xFF {
        return f32::NAN;
    }
    if byte == 0 {
        // 2^-127 is represented in IEEE binary32 as subnormal mantissa 1<<22.
        return f32::from_bits(0x0040_0000);
    }
    f32::from_bits(u32::from(byte) << 23)
}

/// OCP FP8 E4M3FN decode (`0x7F` / `0xFF` are NaN; max finite is `448.0`).
#[inline]
pub(crate) fn decode_fp8_e4m3fn(byte: u8) -> f32 {
    if (byte & 0x7F) == 0x7F {
        return f32::NAN;
    }
    let sign = if (byte & 0x80) != 0 { -1.0_f32 } else { 1.0_f32 };
    let exp = ((byte >> 3) & 0x0F) as i32;
    let mant = (byte & 0x07) as f32;
    if exp == 0 {
        if mant == 0.0 {
            return 0.0;
        }
        sign * (mant / 8.0) * (1.0_f32 / 64.0_f32)
    } else {
        sign * (1.0 + mant / 8.0) * 2.0_f32.powi(exp - 7)
    }
}

/// Round-to-nearest-even FP32 -> OCP FP8 E4M3FN encoding (clamped to `[-448.0, 448.0]`).
#[inline]
pub(crate) fn encode_fp8_e4m3fn(val: f32) -> u8 {
    if !val.is_finite() || val == 0.0 {
        return 0x00;
    }
    let sign_bit = if val < 0.0 { 0x80u8 } else { 0x00u8 };
    let a = val.abs();
    if a >= 448.0 {
        return sign_bit | 0x7E;
    }
    // Subnormal region: `[0, 2^-6)` with uniform spacing `2^-9` (`1/512`).
    if a < (1.0_f32 / 64.0_f32) {
        let k = (a * 512.0_f32).round_ties_even() as u8;
        if k == 0 {
            return 0x00;
        }
        // k in 1..=7 -> subnormal 0x01..=0x07; k == 8 -> smallest normal 0x08 (2^-6).
        return sign_bit | k;
    }
    let bits = a.to_bits();
    let f32_exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let f32_mant = bits & 0x007F_FFFF;
    let e4_exp = (f32_exp + 7) as u32;
    let top3 = f32_mant >> 20;
    let rem = f32_mant & 0x000F_FFFF;
    let round_up = rem > 0x0008_0000 || (rem == 0x0008_0000 && (top3 & 1) == 1);
    let raw = ((e4_exp << 3) | top3) + u32::from(round_up);
    let clamped = raw.min(0x7E) as u8;
    sign_bit | clamped
}

#[inline]
fn decode_bf16(bits: u16) -> f32 {
    if (bits & 0x7F80) == 0x7F80 {
        return 0.0;
    }
    f32::from_bits(u32::from(bits) << 16)
}

#[inline]
fn encode_bf16_clamped(val: f32) -> u16 {
    if !val.is_finite() || val == 0.0 {
        return 0x0000;
    }
    let sign = ((val.to_bits() >> 16) & 0x8000) as u16;
    let bits = val.to_bits();
    let rounding_bias = 0x7FFF_u32 + ((bits >> 16) & 1);
    let rounded = (bits.wrapping_add(rounding_bias) >> 16) as u16;
    if (rounded & 0x7F80) == 0x7F80 {
        // Clamp overflow to largest finite BF16 (`0x7F7F` / `0xFF7F`).
        return sign | 0x7F7F;
    }
    rounded
}

/// Decode one MXFP8 (`Fp8E4m3E8m0`) row into `dst[..head_dim]`.
pub(crate) fn decode_mxfp8_row(weights: &[u8], scales: &[u8], dst: &mut [f32]) {
    for (block_idx, &scale_byte) in scales.iter().enumerate() {
        let scale = decode_e8m0(scale_byte);
        let scale = if scale.is_finite() { scale } else { 0.0 };
        let base = block_idx * 32;
        for j in 0..32 {
            let q = decode_fp8_e4m3fn(weights[base + j]);
            let v = if q.is_finite() { q * scale } else { 0.0 };
            dst[base + j] = if v.is_finite() { v } else { 0.0 };
        }
    }
}

/// Re-quantize `src[..head_dim]` into one MXFP8 (`Fp8E4m3E8m0`) row in place.
pub(crate) fn encode_mxfp8_row(src: &[f32], weights: &mut [u8], scales: &mut [u8]) {
    for (block_idx, scale_slot) in scales.iter_mut().enumerate() {
        let base = block_idx * 32;
        let block = &src[base..base + 32];
        let mut max_abs = 0.0_f32;
        for &v in block {
            if v.is_finite() {
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
        }
        if max_abs == 0.0 {
            weights[base..base + 32].fill(0);
            *scale_slot = 0;
            continue;
        }
        let ratio = (f64::from(max_abs) / 448.0_f64).max(f64::MIN_POSITIVE);
        let mut e = ratio.log2().ceil() as i32;
        e = e.clamp(-127, 127);
        while e < 127 && f64::from(max_abs) / f64::from(decode_e8m0((e + 127) as u8)) > 448.0_f64 {
            e += 1;
        }
        let sb = (e + 127) as u8;
        let scale_f64 = f64::from(decode_e8m0(sb));
        *scale_slot = sb;
        for j in 0..32 {
            let v = block[j];
            let scaled = if v.is_finite() {
                (f64::from(v) / scale_f64) as f32
            } else {
                0.0
            };
            weights[base + j] = encode_fp8_e4m3fn(scaled);
        }
    }
}

pub(crate) fn decode_bf16_row(weights: &[u8], dst: &mut [f32]) {
    for (d, chunk) in dst.iter_mut().zip(weights.chunks_exact(2)) {
        *d = decode_bf16(u16::from_le_bytes([chunk[0], chunk[1]]));
    }
}

pub(crate) fn encode_bf16_row(src: &[f32], weights: &mut [u8]) {
    for (&v, chunk) in src.iter().zip(weights.chunks_exact_mut(2)) {
        chunk.copy_from_slice(&encode_bf16_clamped(v).to_le_bytes());
    }
}

/// Apply active delta entries and untrusted-span provenance rules to split
/// `(out_weights, out_scales)` row slices in place. Untouched rows remain `0-ULP`
/// bit-identical.
///
/// Maps each local staged column `local_slot = row_idx % heads` and local mailbox row ID
/// `id` into global `(global_head, global_checkpoint_row)` using:
/// 1. Explicit `head_remaps[local_slot]` when partitioned (`HAS_REMAP`), translating both
///    strided LCM global head IDs (`(r, r+W, ...)`) and local shard row offsets (`rd -> rs`).
/// 2. Strided LCM head assignment `lane + local_slot * world_size` when `per_rank` is true
///    on an unpartitioned multi-lane table.
/// 3. Direct identity `local_slot` / `id` on single-rank or non-compact tables.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_overlay_to_split(
    state: &EngramOverlayState,
    step_mask: Option<&[bool]>,
    format: EngramRowFormat,
    layer_idx: u16,
    heads: usize,
    per_rank: bool,
    world_size: usize,
    lane: usize,
    head_remaps: &[EngramHeadRemap],
    planes: &Planes,
    ids: &[i64],
    out_weights: &mut [u8],
    mut out_scales: Option<&mut [u8]>,
) {
    if heads == 0 || ids.is_empty() {
        return;
    }
    let head_dim = format.head_dim();
    let w_row = planes.weights.row_bytes;
    let s_row = planes.scale_row_bytes();
    let layer_marker = state
        .untrusted_layer_markers
        .get(&layer_idx)
        .or(state.untrusted_marker.as_ref())
        .filter(|m| m.len() == head_dim);
    let mut scratch: Vec<f32> = Vec::new();

    for (row_idx, &id) in ids.iter().enumerate() {
        if id < 0 {
            continue;
        }
        let token_idx = row_idx / heads;
        let local_slot = row_idx % heads;
        let local_id = id as u64;
        let (head_idx, row_index) = if let Some(&remap) = head_remaps.get(local_slot) {
            let Some(global_row) = remap.local_to_global_row(local_id) else {
                continue;
            };
            (remap.global_head, global_row)
        } else if per_rank {
            (strided_rank_global_head(lane, local_slot, world_size), local_id)
        } else {
            (local_slot as u16, local_id)
        };
        let key = EngramRowKey {
            layer_idx,
            head_idx,
            row_index,
        };
        let is_untrusted = step_mask.is_some_and(|m| m.get(token_idx).copied().unwrap_or(false));
        let delta = state.deltas.get(&key).filter(|d| d.len() == head_dim);
        let eff_scale = if is_untrusted {
            state
                .untrusted_dampen
                .get(&key)
                .copied()
                .unwrap_or(state.untrusted_scale)
        } else {
            1.0
        };
        let marker = if is_untrusted { layer_marker } else { None };
        if delta.is_none() && eff_scale == 1.0 && marker.is_none() {
            continue;
        }

        if scratch.len() != head_dim {
            scratch.resize(head_dim, 0.0);
        }
        let w_slice = &mut out_weights[row_idx * w_row..(row_idx + 1) * w_row];
        match format {
            EngramRowFormat::Fp8E4m3E8m0 { .. } => {
                let Some(scales_all) = out_scales.as_deref_mut() else {
                    return;
                };
                let s_slice = &mut scales_all[row_idx * s_row..(row_idx + 1) * s_row];
                if eff_scale == 0.0 {
                    scratch.fill(0.0);
                } else {
                    decode_mxfp8_row(w_slice, s_slice, &mut scratch);
                    if let Some(d) = delta {
                        for (dst, &dv) in scratch.iter_mut().zip(d.iter()) {
                            *dst += dv;
                        }
                    }
                    if eff_scale != 1.0 {
                        for dst in &mut scratch {
                            *dst *= eff_scale;
                        }
                    }
                }
                if let Some(m) = marker {
                    for (dst, &mv) in scratch.iter_mut().zip(m.iter()) {
                        *dst += mv;
                    }
                }
                encode_mxfp8_row(&scratch, w_slice, s_slice);
            }
            EngramRowFormat::Bf16 { .. } => {
                if eff_scale == 0.0 {
                    scratch.fill(0.0);
                } else {
                    decode_bf16_row(w_slice, &mut scratch);
                    if let Some(d) = delta {
                        for (dst, &dv) in scratch.iter_mut().zip(d.iter()) {
                            *dst += dv;
                        }
                    }
                    if eff_scale != 1.0 {
                        for dst in &mut scratch {
                            *dst *= eff_scale;
                        }
                    }
                }
                if let Some(m) = marker {
                    for (dst, &mv) in scratch.iter_mut().zip(m.iter()) {
                        *dst += mv;
                    }
                }
                encode_bf16_row(&scratch, w_slice);
            }
        }
    }
}

/// Apply active overlay directly to a contiguous `(weights_bytes || scales_bytes)` staging buffer.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_overlay_to_staging(
    state: &EngramOverlayState,
    step_mask: Option<&[bool]>,
    format: EngramRowFormat,
    layer_idx: u16,
    heads: usize,
    per_rank: bool,
    world_size: usize,
    lane: usize,
    head_remaps: &[EngramHeadRemap],
    planes: &Planes,
    ids: &[i64],
    staging_output: &mut [u8],
) {
    let weights_bytes = ids.len().saturating_mul(planes.weights.row_bytes);
    let scales_bytes = ids.len().saturating_mul(planes.scale_row_bytes());
    if staging_output.len() < weights_bytes.saturating_add(scales_bytes) {
        return;
    }
    let (w_buf, rest) = staging_output.split_at_mut(weights_bytes);
    let s_buf = planes.scales.as_ref().map(|_| &mut rest[..scales_bytes]);
    apply_overlay_to_split(
        state,
        step_mask,
        format,
        layer_idx,
        heads,
        per_rank,
        world_size,
        lane,
        head_remaps,
        planes,
        ids,
        w_buf,
        s_buf,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engram::Plane;

    #[test]
    fn fp8_e4m3fn_and_e8m0_encode_decode_exhaustive_precision() {
        // Every non-NaN E4M3FN byte round-trips exactly through decode -> encode.
        for byte in 0u8..=255 {
            if (byte & 0x7F) == 0x7F {
                assert!(decode_fp8_e4m3fn(byte).is_nan());
                continue;
            }
            let decoded = decode_fp8_e4m3fn(byte);
            let encoded = encode_fp8_e4m3fn(decoded);
            if byte == 0x80 {
                // -0.0 canonicalizes to +0.0 (`0x00`).
                assert_eq!(encoded, 0x00);
            } else {
                assert_eq!(encoded, byte, "E4M3FN round-trip mismatch for 0x{byte:02x}");
            }
        }
        // Overflow clamps cleanly to +/-448.0 (never emits NaN 0x7F / 0xFF).
        assert_eq!(encode_fp8_e4m3fn(500.0), 0x7E);
        assert_eq!(encode_fp8_e4m3fn(-500.0), 0xFE);
        assert_eq!(encode_fp8_e4m3fn(f32::NAN), 0x00);
        assert_eq!(encode_fp8_e4m3fn(f32::INFINITY), 0x00);

        // UE8M0 key scales.
        assert_eq!(decode_e8m0(127), 1.0);
        assert_eq!(decode_e8m0(128), 2.0);
        assert_eq!(decode_e8m0(126), 0.5);
        assert_eq!(decode_e8m0(0), 2.0_f32.powi(-127));
        assert!(decode_e8m0(255).is_nan());
    }

    #[test]
    fn mxfp8_and_bf16_overlay_delta_provenance_and_untouched_parity() {
        // 1. MXFP8 (32-dim, 1 scale byte per row)
        let planes = Planes::two(Plane::single(0, 0, 1024, 32), Plane::single(0, 0, 32, 1));
        let format = EngramRowFormat::from_planes(&planes).unwrap();
        assert_eq!(format, EngramRowFormat::Fp8E4m3E8m0 { head_dim: 32 });

        // 2 tokens x 2 heads = 4 rows. Encode base row values [1.0; 32], [2.0; 32], [4.0; 32], [8.0; 32].
        let mut staging = vec![0u8; 4 * 32 + 4];
        for r in 0..4 {
            let base_val = (1u32 << r) as f32;
            let src = vec![base_val; 32];
            let (w_all, s_all) = staging.split_at_mut(4 * 32);
            encode_mxfp8_row(&src, &mut w_all[r * 32..(r + 1) * 32], &mut s_all[r..r + 1]);
        }
        let original = staging.clone();

        // Patch token 0 head 0 (row id 10) with +0.5; token 1 is untrusted with scale 0.25 + marker +0.125;
        // row id 30 (token 1 head 1) has targeted untrusted_dampen = 0.0 (suppress base, keep marker).
        let mut deltas = HashMap::new();
        deltas.insert(
            EngramRowKey {
                layer_idx: 1,
                head_idx: 0,
                row_index: 10,
            },
            vec![0.5_f32; 32],
        );
        let mut dampen = HashMap::new();
        dampen.insert(
            EngramRowKey {
                layer_idx: 1,
                head_idx: 1,
                row_index: 30,
            },
            0.0_f32,
        );
        let state = EngramOverlayState::new(
            deltas,
            0.25,
            dampen,
            Some(vec![0.125_f32; 32]),
            HashMap::new(),
            [0xAB; 32],
        );
        let ids = [10i64, 20, 25, 30];
        let mask = [false, true];
        apply_overlay_to_staging(
            &state,
            Some(&mask),
            format,
            1,
            2,
            false,
            1,
            0,
            &[],
            &planes,
            &ids,
            &mut staging,
        );

        let decode_row = |buf: &[u8], r: usize| -> Vec<f32> {
            let mut out = vec![0.0_f32; 32];
            decode_mxfp8_row(&buf[r * 32..(r + 1) * 32], &buf[4 * 32 + r..4 * 32 + r + 1], &mut out);
            out
        };
        // Row 0 (token 0 trusted, delta +0.5): 1.0 + 0.5 = 1.5
        assert!((decode_row(&staging, 0)[0] - 1.5).abs() < 1e-3);
        // Row 1 (token 0 trusted, no delta): 0-ULP bit-identical to original!
        assert_eq!(&staging[32..64], &original[32..64]);
        assert_eq!(staging[4 * 32 + 1], original[4 * 32 + 1]);
        // Row 2 (token 1 untrusted, global scale 0.25 + marker 0.125): 4.0 * 0.25 + 0.125 = 1.125
        assert!((decode_row(&staging, 2)[0] - 1.125).abs() < 1e-2);
        // Row 3 (token 1 untrusted, targeted dampen 0.0 + marker 0.125): 0.0 + 0.125 = 0.125
        assert!((decode_row(&staging, 3)[0] - 0.125).abs() < 1e-3);

        // 2. BF16 single-plane verification
        let bf16_planes = Planes::single(Plane::single(0, 0, 256, 16));
        let bf16_fmt = EngramRowFormat::from_planes(&bf16_planes).unwrap();
        assert_eq!(bf16_fmt, EngramRowFormat::Bf16 { head_dim: 8 });
        let mut bf16_buf = vec![0u8; 2 * 16];
        encode_bf16_row(&[2.0; 8], &mut bf16_buf[0..16]);
        encode_bf16_row(&[4.0; 8], &mut bf16_buf[16..32]);
        let bf16_orig = bf16_buf.clone();
        let mut bf16_deltas = HashMap::new();
        bf16_deltas.insert(
            EngramRowKey {
                layer_idx: 14,
                head_idx: 0,
                row_index: 7,
            },
            vec![1.5; 8],
        );
        let bf16_state = EngramOverlayState::new(
            bf16_deltas,
            1.0,
            HashMap::new(),
            None,
            HashMap::new(),
            [0xCD; 32],
        );
        apply_overlay_to_staging(
            &bf16_state,
            None,
            bf16_fmt,
            14,
            1,
            false,
            1,
            0,
            &[],
            &bf16_planes,
            &[7, 8],
            &mut bf16_buf,
        );
        let mut dec0 = [0.0_f32; 8];
        decode_bf16_row(&bf16_buf[0..16], &mut dec0);
        assert_eq!(dec0[0], 3.5);
        // Untouched row 1 is bit-identical!
        assert_eq!(&bf16_buf[16..32], &bf16_orig[16..32]);
    }

    #[test]
    fn four_rank_strided_lcm_heads_has_remap_and_step_snapshot_isolation() {
        // 4 ranks (`world = 4`), 24 total logical heads, 6 local heads per rank,
        // strided LCM assignment: rank r owns global heads (r, r+4, r+8, r+12, r+16, r+20),
        // with distinct per-head primes and HAS_REMAP local row offsets.
        let world = 4usize;
        let total_heads = 24usize;
        let local_heads = total_heads / world;
        let head_dim = 32usize;
        let primes: Vec<u64> = (0..total_heads).map(|h| 101 + 2 * (h as u64)).collect();
        let mut source_starts = vec![0u64; total_heads];
        let mut cur = 0u64;
        for h in 0..total_heads {
            source_starts[h] = cur;
            cur += primes[h];
        }

        // Build per-rank EngramHeadRemap tables matching DSF-1214 EmbeddingHeadPartition.
        let mut rank_remaps: Vec<Vec<EngramHeadRemap>> = Vec::with_capacity(world);
        let mut rank_first_row = 0u64;
        for rank in 0..world {
            let mut local_dst = 0u64;
            let mut remaps = Vec::with_capacity(local_heads);
            for slot in 0..local_heads {
                let gh = strided_rank_global_head(rank, slot, world) as usize;
                assert_eq!(gh, rank + slot * world);
                let src_start = source_starts[gh];
                let src_end = src_start + primes[gh];
                let remap = EngramHeadRemap {
                    global_head: gh as u16,
                    source_start: src_start,
                    source_end: src_end,
                    sharded_start: rank_first_row + local_dst,
                    local_dst,
                };
                // Verify global_to_local_row <-> local_to_global_row exact bijection!
                let sample_global = src_start + 7;
                let mapped_local = remap.global_to_local_row(sample_global).unwrap();
                assert_eq!(mapped_local, local_dst + 7);
                assert_eq!(remap.local_to_global_row(mapped_local), Some(sample_global));
                assert!(remap.global_to_local_row(src_end).is_none());
                assert!(remap.local_to_global_row(local_dst + primes[gh]).is_none());
                local_dst += primes[gh];
                remaps.push(remap);
            }
            rank_first_row += local_dst;
            rank_remaps.push(remaps);
        }

        // Patch ALL 24 global heads at per-head offset 7 with distinct delta (h + 1) * 0.25,
        // plus untrusted_scale = 0.5 and untrusted_marker = 0.125.
        let mut deltas = HashMap::new();
        for gh in 0..total_heads {
            let global_row = source_starts[gh] + 7;
            deltas.insert(
                EngramRowKey {
                    layer_idx: 1,
                    head_idx: gh as u16,
                    row_index: global_row,
                },
                vec![(gh + 1) as f32 * 0.25; head_dim],
            );
        }
        let state_a = Arc::new(EngramOverlayState::new(
            deltas,
            0.5,
            HashMap::new(),
            Some(vec![0.125_f32; head_dim]),
            HashMap::new(),
            [0x33; 32],
        ));

        // Verify binary wire codec preserves EVERY delta, scale, marker, and digest bit-identically.
        let encoded = encode_engram_overlay_state(Some(state_a.as_ref()));
        let decoded = decode_engram_overlay_state(&encoded).unwrap().unwrap();
        assert_eq!(decoded.digest, state_a.digest);
        assert_eq!(decoded.deltas.len(), total_heads);
        assert_eq!(decoded.untrusted_scale, 0.5);
        assert_eq!(decoded.untrusted_marker.as_deref(), Some(&vec![0.125_f32; head_dim][..]));
        assert!(decode_engram_overlay_state(&encode_engram_overlay_state(None)).unwrap().is_none());

        // Apply across all 4 ranks on 3 tokens:
        //   token 0 (trusted, offset 7 -> patched on every head 0..23)
        //   token 1 (trusted, offset 9 -> untouched, MUST stay 0-ULP bit-identical!)
        //   token 2 (untrusted, offset 7 -> (base + delta) * 0.5 + 0.125 on every head 0..23)
        let planes = Planes::two(Plane::single(0, 0, 1024, head_dim), Plane::single(0, 0, 32, 1));
        let fmt = EngramRowFormat::from_planes(&planes).unwrap();
        let step_mask = [false, false, true];
        let mut patched_heads = vec![false; total_heads];

        for rank in 0..world {
            let remaps = &rank_remaps[rank];
            let n_rows = 3 * local_heads;
            let mut ids = Vec::with_capacity(n_rows);
            for (tok_idx, offset) in [(0usize, 7u64), (1, 9), (2, 7)] {
                let _ = tok_idx;
                for remap in remaps {
                    ids.push(remap.global_to_local_row(remap.source_start + offset).unwrap() as i64);
                }
            }
            let mut staging = vec![0u8; n_rows * head_dim + n_rows];
            for r in 0..n_rows {
                let (w_all, s_all) = staging.split_at_mut(n_rows * head_dim);
                encode_mxfp8_row(
                    &vec![2.0_f32; head_dim],
                    &mut w_all[r * head_dim..(r + 1) * head_dim],
                    &mut s_all[r..r + 1],
                );
            }
            let original = staging.clone();
            apply_overlay_to_staging(
                &decoded,
                Some(&step_mask),
                fmt,
                1,
                local_heads,
                true,
                world,
                rank,
                remaps,
                &planes,
                &ids,
                &mut staging,
            );

            let decode_row = |buf: &[u8], r: usize| -> f32 {
                let mut out = vec![0.0_f32; head_dim];
                decode_mxfp8_row(
                    &buf[r * head_dim..(r + 1) * head_dim],
                    &buf[n_rows * head_dim + r..n_rows * head_dim + r + 1],
                    &mut out,
                );
                out[0]
            };
            for (slot, remap) in remaps.iter().enumerate() {
                let gh = remap.global_head as usize;
                assert!(!patched_heads[gh], "head {gh} owned by multiple ranks");
                patched_heads[gh] = true;
                let expected_delta = (gh + 1) as f32 * 0.25;

                // Token 0 (trusted, offset 7): 2.0 + expected_delta
                let got_tok0 = decode_row(&staging, slot);
                let exp_tok0 = 2.0 + expected_delta;
                assert!(
                    (got_tok0 - exp_tok0).abs() <= exp_tok0.abs() * 0.08 + 1e-3,
                    "rank {rank} head {gh} tok0: got {got_tok0} expected {exp_tok0}"
                );

                // Token 1 (trusted, offset 9): 0-ULP bit-identical!
                let r1 = local_heads + slot;
                assert_eq!(
                    &staging[r1 * head_dim..(r1 + 1) * head_dim],
                    &original[r1 * head_dim..(r1 + 1) * head_dim],
                    "rank {rank} head {gh} untouched row weights mutated"
                );
                assert_eq!(
                    staging[n_rows * head_dim + r1],
                    original[n_rows * head_dim + r1],
                    "rank {rank} head {gh} untouched row scale mutated"
                );

                // Token 2 (untrusted, offset 7): (2.0 + expected_delta) * 0.5 + 0.125
                let r2 = 2 * local_heads + slot;
                let got_tok2 = decode_row(&staging, r2);
                let exp_tok2 = (2.0 + expected_delta) * 0.5 + 0.125;
                assert!(
                    (got_tok2 - exp_tok2).abs() <= exp_tok2.abs() * 0.08 + 1e-3,
                    "rank {rank} head {gh} tok2 untrusted: got {got_tok2} expected {exp_tok2}"
                );
            }
        }
        assert!(
            patched_heads.iter().all(|&seen| seen),
            "every global head 0..23 must be patched by exactly one rank"
        );

        // [P2-2] Per-step immutable overlay snapshot isolation across concurrent admin updates!
        let handle = EngramOverlayHandle::new();
        assert!(!handle.is_active());
        handle.set(Some(Arc::clone(&state_a)));
        assert!(handle.is_active());
        let mask42: Arc<[bool]> = Arc::from([false, true, false]);
        assert!(handle.register_step(42, Some(Arc::clone(&mask42))));

        // Concurrently mutate live overlay to state_b and then clear to None while step 42 is in flight!
        let state_b = Arc::new(EngramOverlayState::new(
            HashMap::new(),
            0.25,
            HashMap::new(),
            None,
            HashMap::new(),
            [0x77; 32],
        ));
        handle.set(Some(Arc::clone(&state_b)));
        let (snap_42, snap_mask_42) = handle.load_for_step(42).expect("step 42 snapshot pinned");
        assert_eq!(snap_42.digest, state_a.digest, "in-flight step 42 must see state_a");
        assert_eq!(snap_mask_42.as_deref(), Some(&[false, true, false][..]));

        // New step 43 sees state_b while step 42 STILL sees state_a!
        assert!(handle.register_step(43, None));
        let (snap_43, _) = handle.load_for_step(43).expect("step 43 snapshot");
        assert_eq!(snap_43.digest, state_b.digest);

        // Clearing live overlay to None leaves in-flight step 42 snapshot intact until clear_step(42)!
        handle.set(None);
        assert!(!handle.is_active());
        let (still_42, still_mask_42) = handle
            .load_for_step(42)
            .expect("step 42 snapshot must survive concurrent DELETE /admin/engram_overlay");
        assert_eq!(still_42.digest, state_a.digest);
        assert_eq!(still_mask_42.as_deref(), Some(&[false, true, false][..]));
        assert!(handle.load_for_step(99).is_none());

        handle.clear_step(42);
        handle.clear_step(43);
        assert!(handle.load_for_step(42).is_none());
        assert!(handle.load_for_step(43).is_none());
    }
}
