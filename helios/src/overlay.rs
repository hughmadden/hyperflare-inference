/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Runtime-loadable low-rank weight/steering overlays (`flare-runtime-overlay-v1`).
//!
//! A core exported with `--max-overlays N` reserves three zero-initialized device buffers:
//! - `runtime_overlay_meta`:   `int32[max_overlays, num_sites, num_layers, 4]`
//! - `runtime_overlay_scales`: `float32[max_overlays, num_sites, num_layers]`
//! - `runtime_overlay_pool`:   `float32[pool_vectors, hidden_size]`
//!
//! At `flare run` startup, one or more `--overlay <served-name>=<path>` safetensors files
//! are validated against the core's execution manifest, packed into those three buffers,
//! uploaded to every tensor-parallel rank, and exposed as separate selectable model names.

use std::path::PathBuf;

use crate::{Error, ExecutionError, Result};

/// Core parameter name carrying the per-request overlay slot (`0.0` = stock, `1.0..=N` = overlay).
pub const OVERLAY_SLOT_PARAMETER: &str = "overlay_slot";
/// Device buffer holding `(a_offset, b_offset, rank, c_offset_plus1)` metadata per `(slot, site, layer)`.
pub const OVERLAY_META_BUFFER: &str = "runtime_overlay_meta";
/// Device buffer holding per-layer scalar `alpha` per `(slot, site, layer)`.
pub const OVERLAY_SCALES_BUFFER: &str = "runtime_overlay_scales";
/// Device buffer holding shared FP32 direction and diagonal vectors.
pub const OVERLAY_POOL_BUFFER: &str = "runtime_overlay_pool";
/// Expected `__metadata__.format` value for runtime overlay safetensors files.
pub const OVERLAY_FORMAT: &str = "flare-runtime-overlay-v1";
/// Maximum supported low-rank order per `(site, layer)` entry (matches `b12x.norm.overlay_project`).
pub const MAX_OVERLAY_RANK: i32 = 16;

#[cfg(any(feature = "runtime-core", feature = "server"))]
const MAX_OVERLAY_HEADER_BYTES: usize = 8 * 1024 * 1024;
#[cfg(any(feature = "runtime-core", feature = "server"))]
const MAX_OVERLAY_FILE_BYTES: u64 = 256 * 1024 * 1024;

/// CLI specification parsed from `--overlay NAME=PATH`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OverlaySpec {
    pub name: String,
    pub path: PathBuf,
}

impl OverlaySpec {
    pub fn parse(value: &str) -> std::result::Result<Self, String> {
        let Some((name, path)) = value.split_once('=') else {
            return Err("overlay must have the form NAME=PATH".into());
        };
        if name.trim().is_empty() {
            return Err("overlay model name must not be empty".into());
        }
        if path.trim().is_empty() {
            return Err("overlay file path must not be empty".into());
        }
        Ok(Self {
            name: name.to_owned(),
            path: PathBuf::from(path),
        })
    }

    pub fn to_arg(&self) -> String {
        format!("{}={}", self.name, self.path.display())
    }
}

/// Active served overlay entry attached to `ServerConfig` and HTTP discovery/routing.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(
    any(feature = "runtime-core", feature = "server"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub struct ServedOverlay {
    pub name: String,
    pub slot: u32,
    /// Lowercase 64-hex-character SHA-256 of the raw overlay file bytes.
    pub sha256: String,
}

impl ServedOverlay {
    pub fn digest(&self) -> Result<[u8; 32]> {
        parse_sha256_hex(&self.sha256)
    }
}

pub fn parse_sha256_hex(hex: &str) -> Result<[u8; 32]> {
    if hex.len() != 64 || !hex.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(Error::execution(
            ExecutionError::Manifest,
            "overlay sha256 must be 64 hexadecimal characters",
        ));
    }
    let mut out = [0u8; 32];
    for (index, byte) in out.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&hex[index * 2..index * 2 + 2], 16).map_err(|_| {
            Error::execution(
                ExecutionError::Manifest,
                "overlay sha256 must be hexadecimal",
            )
        })?;
    }
    Ok(out)
}

pub fn format_sha256_hex(digest: &[u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write;
        let _ = write!(out, "{byte:02x}");
    }
    out
}

#[cfg(any(feature = "runtime-core", feature = "server"))]
fn sha256_bytes(bytes: &[u8]) -> [u8; 32] {
    #[cfg(feature = "frontend")]
    {
        use sha2::{Digest, Sha256};
        Sha256::digest(bytes).into()
    }
    #[cfg(all(not(feature = "frontend"), feature = "runtime-core"))]
    {
        let digest = ring::digest::digest(&ring::digest::SHA256, bytes);
        let mut out = [0u8; 32];
        out.copy_from_slice(digest.as_ref());
        out
    }
}

/// Packed device buffers ready to upload to every tensor-parallel rank.
#[cfg(any(feature = "runtime-core", feature = "server"))]
#[derive(Clone, Debug)]
pub struct PackedOverlays {
    pub served: Vec<ServedOverlay>,
    pub meta_bytes: Vec<u8>,
    pub scales_bytes: Vec<u8>,
    pub pool_bytes: Vec<u8>,
    pub used_vectors: usize,
    pub pool_vectors: usize,
}

#[cfg(any(feature = "runtime-core", feature = "server"))]
fn manifest_error(message: impl Into<String>) -> Error {
    Error::execution(ExecutionError::Manifest, message)
}

#[cfg(any(feature = "runtime-core", feature = "server"))]
struct OverlayGeometry {
    max_overlays: usize,
    num_sites: usize,
    num_layers: usize,
    pool_vectors: usize,
    hidden_size: usize,
}

#[cfg(any(feature = "runtime-core", feature = "server"))]
fn extract_geometry(manifest: &crate::execution::ExecutionManifest) -> Result<OverlayGeometry> {
    use crate::execution::Dtype;
    let find = |name: &str| {
        manifest.buffers.iter().find(|b| b.name == name).ok_or_else(|| {
            manifest_error(format!(
                "core was not exported with runtime overlay support (missing buffer {name:?}; re-export with --max-overlays)"
            ))
        })
    };
    let meta = find(OVERLAY_META_BUFFER)?;
    let scales = find(OVERLAY_SCALES_BUFFER)?;
    let pool = find(OVERLAY_POOL_BUFFER)?;

    if meta.dtype != Dtype::Int32 || meta.shape.len() != 4 || meta.shape[3] != 4 {
        return Err(manifest_error(format!(
            "buffer {OVERLAY_META_BUFFER:?} must have dtype int32 and shape [max_overlays, num_sites, num_layers, 4]"
        )));
    }
    let (max_overlays, num_sites, num_layers) = (meta.shape[0], meta.shape[1], meta.shape[2]);
    if max_overlays == 0 || num_sites == 0 || num_layers == 0 {
        return Err(manifest_error("runtime overlay metadata buffer has empty dimensions"));
    }
    let expected_meta_bytes = max_overlays
        .checked_mul(num_sites)
        .and_then(|v| v.checked_mul(num_layers))
        .and_then(|v| v.checked_mul(16))
        .ok_or_else(|| manifest_error("runtime overlay metadata size overflow"))?;
    if meta.nbytes != expected_meta_bytes {
        return Err(manifest_error("runtime overlay metadata byte size mismatch"));
    }

    if scales.dtype != Dtype::Float32
        || scales.shape != [max_overlays, num_sites, num_layers]
        || scales.nbytes != expected_meta_bytes / 4
    {
        return Err(manifest_error(format!(
            "buffer {OVERLAY_SCALES_BUFFER:?} must have dtype float32 and shape [{max_overlays}, {num_sites}, {num_layers}]"
        )));
    }

    if pool.dtype != Dtype::Float32 || pool.shape.len() != 2 {
        return Err(manifest_error(format!(
            "buffer {OVERLAY_POOL_BUFFER:?} must have dtype float32 and shape [pool_vectors, hidden_size]"
        )));
    }
    let (pool_vectors, hidden_size) = (pool.shape[0], pool.shape[1]);
    if pool_vectors == 0 || hidden_size == 0 || !hidden_size.is_multiple_of(4) {
        return Err(manifest_error("runtime overlay vector pool has invalid dimensions"));
    }
    let expected_pool_bytes = pool_vectors
        .checked_mul(hidden_size)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| manifest_error("runtime overlay pool size overflow"))?;
    if pool.nbytes != expected_pool_bytes {
        return Err(manifest_error("runtime overlay pool byte size mismatch"));
    }

    Ok(OverlayGeometry {
        max_overlays,
        num_sites,
        num_layers,
        pool_vectors,
        hidden_size,
    })
}

#[cfg(any(feature = "runtime-core", feature = "server"))]
struct ParsedSafetensors<'a> {
    metadata: Option<serde_json::Map<String, serde_json::Value>>,
    tensors: std::collections::BTreeMap<String, SafetensorsTensor<'a>>,
}

#[cfg(any(feature = "runtime-core", feature = "server"))]
struct SafetensorsTensor<'a> {
    dtype: String,
    shape: Vec<usize>,
    data: &'a [u8],
}

#[cfg(any(feature = "runtime-core", feature = "server"))]
fn parse_safetensors(bytes: &[u8]) -> Result<ParsedSafetensors<'_>> {
    if bytes.len() < 8 {
        return Err(manifest_error("overlay safetensors file is truncated"));
    }
    let header_len_u64 = u64::from_le_bytes(bytes[..8].try_into().unwrap());
    let header_len = usize::try_from(header_len_u64)
        .ok()
        .filter(|&len| len > 0 && len <= MAX_OVERLAY_HEADER_BYTES)
        .ok_or_else(|| manifest_error("overlay safetensors header length is invalid or too large"))?;
    let data_start = 8usize
        .checked_add(header_len)
        .filter(|&end| end <= bytes.len())
        .ok_or_else(|| manifest_error("overlay safetensors header exceeds file length"))?;
    let header_value: serde_json::Value =
        serde_json::from_slice(&bytes[8..data_start]).map_err(|error| {
            manifest_error(format!("invalid overlay safetensors header JSON: {error}"))
        })?;
    let header_obj = header_value
        .as_object()
        .ok_or_else(|| manifest_error("overlay safetensors header must be a JSON object"))?;
    let data_section = &bytes[data_start..];
    let mut metadata = None;
    let mut tensors = std::collections::BTreeMap::new();
    for (key, value) in header_obj {
        if key == "__metadata__" {
            let meta_obj = value
                .as_object()
                .ok_or_else(|| manifest_error("overlay __metadata__ must be a JSON object"))?;
            metadata = Some(meta_obj.clone());
            continue;
        }
        let entry = value
            .as_object()
            .ok_or_else(|| manifest_error(format!("tensor descriptor {key:?} must be an object")))?;
        let dtype = entry
            .get("dtype")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| manifest_error(format!("tensor {key:?} missing string dtype")))?
            .to_owned();
        let shape: Vec<usize> = entry
            .get("shape")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| manifest_error(format!("tensor {key:?} missing shape array")))?
            .iter()
            .map(|dim| {
                dim.as_u64()
                    .and_then(|v| usize::try_from(v).ok())
                    .ok_or_else(|| manifest_error(format!("tensor {key:?} has invalid shape")))
            })
            .collect::<Result<_>>()?;
        let offsets = entry
            .get("data_offsets")
            .and_then(serde_json::Value::as_array)
            .filter(|arr| arr.len() == 2)
            .ok_or_else(|| manifest_error(format!("tensor {key:?} missing [start, end] data_offsets")))?;
        let start = offsets[0]
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| manifest_error(format!("tensor {key:?} has invalid start offset")))?;
        let end = offsets[1]
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| manifest_error(format!("tensor {key:?} has invalid end offset")))?;
        if start > end || end > data_section.len() {
            return Err(manifest_error(format!(
                "tensor {key:?} data_offsets [{start}, {end}] out of bounds for {} data bytes",
                data_section.len()
            )));
        }
        let elem_bytes = match dtype.as_str() {
            "I32" | "F32" => 4usize,
            other => {
                return Err(manifest_error(format!(
                    "tensor {key:?} has unsupported dtype {other:?} (expected I32 or F32)"
                )));
            }
        };
        let expected_bytes = shape
            .iter()
            .try_fold(elem_bytes, |acc, &dim| acc.checked_mul(dim))
            .ok_or_else(|| manifest_error(format!("tensor {key:?} byte size overflow")))?;
        if end - start != expected_bytes {
            return Err(manifest_error(format!(
                "tensor {key:?} byte length {} differs from shape-derived size {expected_bytes}",
                end - start
            )));
        }
        tensors.insert(
            key.clone(),
            SafetensorsTensor {
                dtype,
                shape,
                data: &data_section[start..end],
            },
        );
    }
    Ok(ParsedSafetensors { metadata, tensors })
}

/// Read, validate, and pack `--overlay NAME=PATH` files against a core's execution manifest.
#[cfg(any(feature = "runtime-core", feature = "server"))]
pub fn pack_overlays(
    specs: &[OverlaySpec],
    manifest: &crate::execution::ExecutionManifest,
) -> Result<PackedOverlays> {
    let mut loaded = Vec::with_capacity(specs.len());
    for spec in specs {
        let metadata = std::fs::metadata(&spec.path).map_err(|error| {
            manifest_error(format!(
                "cannot access overlay {:?} ({}): {error}",
                spec.name,
                spec.path.display()
            ))
        })?;
        if metadata.len() > MAX_OVERLAY_FILE_BYTES {
            return Err(manifest_error(format!(
                "overlay {:?} ({}) exceeds {} byte limit",
                spec.name,
                spec.path.display(),
                MAX_OVERLAY_FILE_BYTES
            )));
        }
        let bytes = std::fs::read(&spec.path).map_err(|error| {
            manifest_error(format!(
                "cannot read overlay {:?} ({}): {error}",
                spec.name,
                spec.path.display()
            ))
        })?;
        loaded.push((spec.name.as_str(), bytes));
    }
    let refs: Vec<(&str, &[u8])> = loaded
        .iter()
        .map(|(name, bytes)| (*name, bytes.as_slice()))
        .collect();
    pack_overlay_bytes(&refs, manifest)
}

/// Validate and pack in-memory `(served_name, safetensors_bytes)` overlays against a manifest.
#[cfg(any(feature = "runtime-core", feature = "server"))]
pub fn pack_overlay_bytes(
    entries: &[(&str, &[u8])],
    manifest: &crate::execution::ExecutionManifest,
) -> Result<PackedOverlays> {
    let geom = extract_geometry(manifest)?;
    if entries.len() > geom.max_overlays {
        return Err(manifest_error(format!(
            "requested {} runtime overlays, but this core was exported with capacity for at most {}",
            entries.len(),
            geom.max_overlays
        )));
    }
    let meta_total_i32 = geom.max_overlays * geom.num_sites * geom.num_layers * 4;
    let scales_total_f32 = geom.max_overlays * geom.num_sites * geom.num_layers;
    let pool_total_bytes = geom.pool_vectors * geom.hidden_size * 4;

    let mut meta_bytes = vec![0u8; meta_total_i32 * 4];
    let mut scales_bytes = vec![0u8; scales_total_f32 * 4];
    let mut pool_bytes = vec![0u8; pool_total_bytes];
    let mut served = Vec::with_capacity(entries.len());
    let mut seen_names = std::collections::HashSet::with_capacity(entries.len());
    let mut pool_cursor = 0usize;

    let site_layer_count = geom.num_sites * geom.num_layers;

    for (index, &(name, raw_bytes)) in entries.iter().enumerate() {
        if name.trim().is_empty() {
            return Err(manifest_error("overlay model name must not be empty"));
        }
        if !seen_names.insert(name) {
            return Err(manifest_error(format!(
                "duplicate runtime overlay model name {name:?}"
            )));
        }
        let parsed = parse_safetensors(raw_bytes).map_err(|error| {
            manifest_error(format!("overlay {name:?}: {error}"))
        })?;
        let meta_hdr = parsed.metadata.as_ref().ok_or_else(|| {
            manifest_error(format!(
                "overlay {name:?} is missing __metadata__ header"
            ))
        })?;
        let format = meta_hdr
            .get("format")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        if format != OVERLAY_FORMAT {
            return Err(manifest_error(format!(
                "overlay {name:?} has format {format:?}, expected {OVERLAY_FORMAT:?}"
            )));
        }
        for (field, expected) in [
            ("hidden_size", geom.hidden_size),
            ("num_layers", geom.num_layers),
            ("num_sites", geom.num_sites),
        ] {
            if let Some(val) = meta_hdr.get(field).and_then(serde_json::Value::as_str) {
                let parsed_dim = val.parse::<usize>().map_err(|_| {
                    manifest_error(format!(
                        "overlay {name:?} has non-integer __metadata__.{field} = {val:?}"
                    ))
                })?;
                if parsed_dim != expected {
                    return Err(manifest_error(format!(
                        "overlay {name:?} {field} is {parsed_dim}, but core expects {expected}"
                    )));
                }
            }
        }

        let site_meta = parsed.tensors.get("site_meta").ok_or_else(|| {
            manifest_error(format!("overlay {name:?} missing required tensor \"site_meta\""))
        })?;
        let site_scales = parsed.tensors.get("site_scales").ok_or_else(|| {
            manifest_error(format!("overlay {name:?} missing required tensor \"site_scales\""))
        })?;
        let vectors = parsed.tensors.get("vectors").ok_or_else(|| {
            manifest_error(format!("overlay {name:?} missing required tensor \"vectors\""))
        })?;

        if site_meta.dtype != "I32" || site_meta.shape != [geom.num_sites, geom.num_layers, 4] {
            return Err(manifest_error(format!(
                "overlay {name:?} \"site_meta\" must be I32[{}, {}, 4], got {}[{:?}]",
                geom.num_sites, geom.num_layers, site_meta.dtype, site_meta.shape
            )));
        }
        if site_scales.dtype != "F32" || site_scales.shape != [geom.num_sites, geom.num_layers] {
            return Err(manifest_error(format!(
                "overlay {name:?} \"site_scales\" must be F32[{}, {}], got {}[{:?}]",
                geom.num_sites, geom.num_layers, site_scales.dtype, site_scales.shape
            )));
        }
        if vectors.dtype != "F32"
            || vectors.shape.len() != 2
            || vectors.shape[1] != geom.hidden_size
        {
            return Err(manifest_error(format!(
                "overlay {name:?} \"vectors\" must be F32[N, {}], got {}[{:?}]",
                geom.hidden_size, vectors.dtype, vectors.shape
            )));
        }
        let num_vecs = vectors.shape[0];
        let next_cursor = pool_cursor.checked_add(num_vecs).ok_or_else(|| {
            manifest_error("runtime overlay vector pool count overflow")
        })?;
        if next_cursor > geom.pool_vectors {
            return Err(manifest_error(format!(
                "overlay {name:?} needs {num_vecs} pool vectors ({next_cursor} total), exceeding core pool capacity {}",
                geom.pool_vectors
            )));
        }

        // Verify all vector entries are finite FP32 values.
        for chunk in vectors.data.chunks_exact(4) {
            let v = f32::from_le_bytes(chunk.try_into().unwrap());
            if !v.is_finite() {
                return Err(manifest_error(format!(
                    "overlay {name:?} contains non-finite value in \"vectors\""
                )));
            }
        }

        // Validate and relocate per-(site, layer) metadata + scales into slot `index`.
        let slot_meta_byte_base = index * site_layer_count * 16;
        let slot_scales_byte_base = index * site_layer_count * 4;
        for entry_idx in 0..site_layer_count {
            let src_m = &site_meta.data[entry_idx * 16..(entry_idx + 1) * 16];
            let a_off = i32::from_le_bytes(src_m[0..4].try_into().unwrap());
            let b_off = i32::from_le_bytes(src_m[4..8].try_into().unwrap());
            let rank = i32::from_le_bytes(src_m[8..12].try_into().unwrap());
            let c_off_plus1 = i32::from_le_bytes(src_m[12..16].try_into().unwrap());
            let alpha = f32::from_le_bytes(
                site_scales.data[entry_idx * 4..(entry_idx + 1) * 4]
                    .try_into()
                    .unwrap(),
            );
            if !alpha.is_finite() {
                return Err(manifest_error(format!(
                    "overlay {name:?} contains non-finite scale at site/layer index {entry_idx}"
                )));
            }
            if rank < 0 || rank > MAX_OVERLAY_RANK {
                return Err(manifest_error(format!(
                    "overlay {name:?} rank {rank} is outside supported range 0..={MAX_OVERLAY_RANK}"
                )));
            }
            let (out_a, out_b) = if rank > 0 {
                if a_off < 0 || b_off < 0 {
                    return Err(manifest_error(format!(
                        "overlay {name:?} has negative vector offset ({a_off}, {b_off}) with rank {rank}"
                    )));
                }
                let a_end = (a_off as usize).checked_add(rank as usize);
                let b_end = (b_off as usize).checked_add(rank as usize);
                if a_end.is_none_or(|e| e > num_vecs) || b_end.is_none_or(|e| e > num_vecs) {
                    return Err(manifest_error(format!(
                        "overlay {name:?} vector offsets ({a_off}, {b_off}) + rank {rank} exceed {num_vecs} vectors"
                    )));
                }
                let shifted_a = i32::try_from(pool_cursor + a_off as usize)
                    .map_err(|_| manifest_error("overlay vector offset exceeds i32"))?;
                let shifted_b = i32::try_from(pool_cursor + b_off as usize)
                    .map_err(|_| manifest_error("overlay vector offset exceeds i32"))?;
                (shifted_a, shifted_b)
            } else {
                (0i32, 0i32)
            };

            let out_c_plus1 = if c_off_plus1 < 0 {
                return Err(manifest_error(format!(
                    "overlay {name:?} has negative c_off_plus1 {c_off_plus1}"
                )));
            } else if c_off_plus1 > 0 {
                let c_idx = (c_off_plus1 - 1) as usize;
                if c_idx >= num_vecs {
                    return Err(manifest_error(format!(
                        "overlay {name:?} diagonal index {c_idx} exceeds {num_vecs} vectors"
                    )));
                }
                i32::try_from(pool_cursor + c_idx + 1)
                    .map_err(|_| manifest_error("overlay diagonal offset exceeds i32"))?
            } else {
                0i32
            };

            let dst_m = &mut meta_bytes
                [slot_meta_byte_base + entry_idx * 16..slot_meta_byte_base + (entry_idx + 1) * 16];
            dst_m[0..4].copy_from_slice(&out_a.to_le_bytes());
            dst_m[4..8].copy_from_slice(&out_b.to_le_bytes());
            dst_m[8..12].copy_from_slice(&rank.to_le_bytes());
            dst_m[12..16].copy_from_slice(&out_c_plus1.to_le_bytes());

            let dst_s = &mut scales_bytes
                [slot_scales_byte_base + entry_idx * 4..slot_scales_byte_base + (entry_idx + 1) * 4];
            dst_s.copy_from_slice(&alpha.to_le_bytes());
        }

        // Copy vectors into the shared pool at `pool_cursor`.
        let pool_byte_start = pool_cursor * geom.hidden_size * 4;
        pool_bytes[pool_byte_start..pool_byte_start + vectors.data.len()]
            .copy_from_slice(vectors.data);
        pool_cursor = next_cursor;

        let digest = sha256_bytes(raw_bytes);
        served.push(ServedOverlay {
            name: name.to_owned(),
            slot: (index + 1) as u32,
            sha256: format_sha256_hex(&digest),
        });
    }

    Ok(PackedOverlays {
        served,
        meta_bytes,
        scales_bytes,
        pool_bytes,
        used_vectors: pool_cursor,
        pool_vectors: geom.pool_vectors,
    })
}

#[cfg(all(test, any(feature = "runtime-core", feature = "server")))]
mod tests {
    use super::*;
    use crate::execution::{BufferDescriptor, Dtype, ExecutionManifest};

    fn test_manifest(
        max_overlays: usize,
        num_sites: usize,
        num_layers: usize,
        pool_vectors: usize,
        hidden_size: usize,
    ) -> ExecutionManifest {
        ExecutionManifest {
            abi_version: crate::execution::ABI_VERSION,
            completion_token_capacity: crate::execution::DEFAULT_COMPLETION_TOKEN_CAPACITY,
            input_frame_bytes: 0,
            context: 0,
            device: 0,
            max_active: 4,
            engram: None,
            offload: None,
            collectives: None,
            persistent_workers: Vec::new(),
            tuning_graphs: Vec::new(),
            peer_copy_graphs: Vec::new(),
            buffers: vec![
                BufferDescriptor {
                    name: OVERLAY_META_BUFFER.into(),
                    address: 0x1000,
                    nbytes: max_overlays * num_sites * num_layers * 4 * 4,
                    dtype: Dtype::Int32,
                    shape: vec![max_overlays, num_sites, num_layers, 4],
                    strides: vec![num_sites * num_layers * 4, num_layers * 4, 4, 1],
                },
                BufferDescriptor {
                    name: OVERLAY_SCALES_BUFFER.into(),
                    address: 0x2000,
                    nbytes: max_overlays * num_sites * num_layers * 4,
                    dtype: Dtype::Float32,
                    shape: vec![max_overlays, num_sites, num_layers],
                    strides: vec![num_sites * num_layers, num_layers, 1],
                },
                BufferDescriptor {
                    name: OVERLAY_POOL_BUFFER.into(),
                    address: 0x3000,
                    nbytes: pool_vectors * hidden_size * 4,
                    dtype: Dtype::Float32,
                    shape: vec![pool_vectors, hidden_size],
                    strides: vec![hidden_size, 1],
                },
            ],
            graphs: Vec::new(),
            cache: None,
        }
    }

    fn build_overlay_safetensors(
        num_sites: usize,
        num_layers: usize,
        hidden_size: usize,
        meta: &[[i32; 4]],
        scales: &[f32],
        vectors: &[f32],
    ) -> Vec<u8> {
        let num_vecs = vectors.len() / hidden_size;
        assert_eq!(meta.len(), num_sites * num_layers);
        assert_eq!(scales.len(), num_sites * num_layers);
        assert_eq!(vectors.len(), num_vecs * hidden_size);

        let mut payload = Vec::new();
        let meta_start = payload.len();
        for entry in meta {
            for word in entry {
                payload.extend_from_slice(&word.to_le_bytes());
            }
        }
        let meta_end = payload.len();
        let scales_start = payload.len();
        for &s in scales {
            payload.extend_from_slice(&s.to_le_bytes());
        }
        let scales_end = payload.len();
        let vec_start = payload.len();
        for &v in vectors {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let vec_end = payload.len();

        let header = serde_json::json!({
            "__metadata__": {
                "format": OVERLAY_FORMAT,
                "hidden_size": hidden_size.to_string(),
                "num_layers": num_layers.to_string(),
                "num_sites": num_sites.to_string(),
            },
            "site_meta": {
                "dtype": "I32",
                "shape": [num_sites, num_layers, 4],
                "data_offsets": [meta_start, meta_end],
            },
            "site_scales": {
                "dtype": "F32",
                "shape": [num_sites, num_layers],
                "data_offsets": [scales_start, scales_end],
            },
            "vectors": {
                "dtype": "F32",
                "shape": [num_vecs, hidden_size],
                "data_offsets": [vec_start, vec_end],
            },
        });
        let header_bytes = serde_json::to_vec(&header).unwrap();
        let mut file = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        file.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file.extend_from_slice(&header_bytes);
        file.extend_from_slice(&payload);
        file
    }

    #[test]
    fn overlay_spec_parses_and_rejects_malformed() {
        let spec = OverlaySpec::parse("ds41-ablit=/tmp/overlays/alpha.safetensors").unwrap();
        assert_eq!(spec.name, "ds41-ablit");
        assert_eq!(spec.path, PathBuf::from("/tmp/overlays/alpha.safetensors"));
        assert_eq!(spec.to_arg(), "ds41-ablit=/tmp/overlays/alpha.safetensors");
        // Paths containing '=' keep the full path after the first '='.
        let with_eq = OverlaySpec::parse("m=/tmp/a=b.safetensors").unwrap();
        assert_eq!(with_eq.path, PathBuf::from("/tmp/a=b.safetensors"));
        for bad in ["no-equals", "=path", "   =path", "name=", "name=   "] {
            assert!(OverlaySpec::parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn packs_multiple_overlays_with_relocated_offsets_and_deterministic_digests() {
        let (max_overlays, sites, layers, pool_vecs, hidden) = (4, 3, 4, 8, 8);
        let manifest = test_manifest(max_overlays, sites, layers, pool_vecs, hidden);

        // Overlay 1: 1 shared vector (drowzeys-style), active on site 0 layer 2 with alpha=3.5
        let mut meta1 = vec![[0i32; 4]; sites * layers];
        let mut scales1 = vec![0.0f32; sites * layers];
        meta1[2] = [0, 0, 1, 0];
        scales1[2] = 3.5;
        let vecs1 = vec![0.25f32; hidden];
        let file1 = build_overlay_safetensors(sites, layers, hidden, &meta1, &scales1, &vecs1);

        // Overlay 2: 3 vectors (warmind-style a, b, c), active on site 1 layer 3 with alpha=3.0
        let mut meta2 = vec![[0i32; 4]; sites * layers];
        let mut scales2 = vec![0.0f32; sites * layers];
        meta2[layers + 3] = [0, 1, 1, 3]; // a=0, b=1, rank=1, c_off_plus1=3 (idx 2)
        scales2[layers + 3] = 3.0;
        let mut vecs2 = vec![1.0f32; hidden];
        vecs2.extend(vec![2.0f32; hidden]);
        vecs2.extend(vec![3.0f32; hidden]);
        let file2 = build_overlay_safetensors(sites, layers, hidden, &meta2, &scales2, &vecs2);

        let packed = pack_overlay_bytes(
            &[("model-ablit", &file1), ("model-warmind", &file2)],
            &manifest,
        )
        .unwrap();

        assert_eq!(packed.served.len(), 2);
        assert_eq!(packed.served[0].name, "model-ablit");
        assert_eq!(packed.served[0].slot, 1);
        assert_eq!(packed.served[1].name, "model-warmind");
        assert_eq!(packed.served[1].slot, 2);
        assert_ne!(packed.served[0].sha256, packed.served[1].sha256);
        assert_eq!(packed.served[0].digest().unwrap(), sha256_bytes(&file1));
        assert_eq!(packed.served[1].digest().unwrap(), sha256_bytes(&file2));
        assert_eq!(packed.used_vectors, 4);
        assert_eq!(packed.pool_vectors, pool_vecs);

        // Check slot 0 (overlay 1) metadata at (site=0, layer=2)
        let read_i32 = |bytes: &[u8], idx: usize| {
            i32::from_le_bytes(bytes[idx * 4..(idx + 1) * 4].try_into().unwrap())
        };
        let read_f32 = |bytes: &[u8], idx: usize| {
            f32::from_le_bytes(bytes[idx * 4..(idx + 1) * 4].try_into().unwrap())
        };
        assert_eq!(
            [
                read_i32(&packed.meta_bytes, 2 * 4),
                read_i32(&packed.meta_bytes, 2 * 4 + 1),
                read_i32(&packed.meta_bytes, 2 * 4 + 2),
                read_i32(&packed.meta_bytes, 2 * 4 + 3),
            ],
            [0, 0, 1, 0]
        );
        assert_eq!(read_f32(&packed.scales_bytes, 2), 3.5);

        // Check slot 1 (overlay 2) metadata relocated by +1 vector at (site=1, layer=3)
        let slot1_entry = sites * layers + layers + 3;
        assert_eq!(
            [
                read_i32(&packed.meta_bytes, slot1_entry * 4),
                read_i32(&packed.meta_bytes, slot1_entry * 4 + 1),
                read_i32(&packed.meta_bytes, slot1_entry * 4 + 2),
                read_i32(&packed.meta_bytes, slot1_entry * 4 + 3),
            ],
            [1, 2, 1, 4] // a=0+1, b=1+1, rank=1, c_off_plus1=(2+1)+1=4
        );
        assert_eq!(read_f32(&packed.scales_bytes, slot1_entry), 3.0);

        // Check pool contents: vec 0 = 0.25, vec 1 = 1.0, vec 2 = 2.0, vec 3 = 3.0, vec 4 = 0.0
        assert_eq!(read_f32(&packed.pool_bytes, 0), 0.25);
        assert_eq!(read_f32(&packed.pool_bytes, hidden), 1.0);
        assert_eq!(read_f32(&packed.pool_bytes, 2 * hidden), 2.0);
        assert_eq!(read_f32(&packed.pool_bytes, 3 * hidden), 3.0);
        assert_eq!(read_f32(&packed.pool_bytes, 4 * hidden), 0.0);
    }

    #[test]
    fn rejects_missing_buffers_overflow_duplicates_and_bad_values() {
        let (sites, layers, hidden) = (3, 4, 8);
        let mut meta = vec![[0i32; 4]; sites * layers];
        let scales = vec![1.0f32; sites * layers];
        let vecs = vec![0.5f32; 2 * hidden];
        meta[0] = [0, 1, 1, 0];
        let valid = build_overlay_safetensors(sites, layers, hidden, &meta, &scales, &vecs);

        // Missing overlay buffers in manifest -> fail closed
        let mut empty_manifest = test_manifest(2, sites, layers, 4, hidden);
        empty_manifest.buffers.clear();
        assert!(
            pack_overlay_bytes(&[("a", &valid)], &empty_manifest)
                .unwrap_err()
                .to_string()
                .contains("--max-overlays")
        );

        // Too many overlays
        let small_slots = test_manifest(1, sites, layers, 8, hidden);
        assert!(
            pack_overlay_bytes(&[("a", &valid), ("b", &valid)], &small_slots)
                .unwrap_err()
                .to_string()
                .contains("at most 1")
        );

        // Duplicate model names
        let manifest = test_manifest(4, sites, layers, 8, hidden);
        assert!(
            pack_overlay_bytes(&[("dup", &valid), ("dup", &valid)], &manifest)
                .unwrap_err()
                .to_string()
                .contains("duplicate")
        );

        // Pool overflow
        let tiny_pool = test_manifest(4, sites, layers, 3, hidden);
        assert!(
            pack_overlay_bytes(&[("a", &valid), ("b", &valid)], &tiny_pool)
                .unwrap_err()
                .to_string()
                .contains("exceeding core pool capacity")
        );

        // Out-of-bounds vector offset
        let mut bad_meta = meta.clone();
        bad_meta[0] = [0, 2, 1, 0];
        let oob = build_overlay_safetensors(sites, layers, hidden, &bad_meta, &scales, &vecs);
        assert!(pack_overlay_bytes(&[("oob", &oob)], &manifest).is_err());

        // Non-finite vector value
        let mut nan_vecs = vecs.clone();
        nan_vecs[0] = f32::NAN;
        let nan_file = build_overlay_safetensors(sites, layers, hidden, &meta, &scales, &nan_vecs);
        assert!(pack_overlay_bytes(&[("nan", &nan_file)], &manifest).is_err());

        // Truncated file
        assert!(pack_overlay_bytes(&[("bad", &valid[..12])], &manifest).is_err());
    }
}
