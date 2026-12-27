/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Authenticated reader and validator for `PreparedWeightCatalog` core imports.
//!
//! Opens a signed payload-format core (file, directory, or local cache entry),
//! verifies Ed25519 signatures and referenced payload digests through Helios's
//! core verifier, validates each rank's `PreparedWeightCatalog` against its
//! fixed allocations and initializers, and reconstructs exact view or span
//! bytes with the Python GIL released.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use helios_core::core::{
    PayloadId, cache, container, conversion, prepared_weights, protection, reader,
    schema::{self, wire as pwire},
};
use helios_core::runtime_core::{
    compatible_for_weight_reuse, preparation_json, resolve_preparation,
    validate_preparation_manifest, wire as rwire,
};
use pyo3::{
    buffer::PyBuffer,
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::PyBytes,
};
use serde_json::{Value, json};

use super::{Result, invalid, weight_payload};

const PREPARED_CATALOG_VERSION: u32 = 1;
const BUFFER_COPY_CHUNK: usize = 16 << 20;

fn dtype_width(dtype: &str) -> Option<u32> {
    match dtype {
        "bool" | "uint8" | "int8" | "float8_e4m3fn" | "float8_e5m2" | "float8_e4m3fnuz"
        | "float8_e5m2fnuz" | "float8_e8m0fnu" => Some(1),
        "int16" | "uint16" | "float16" | "bfloat16" => Some(2),
        "int32" | "uint32" | "float32" | "complex32" => Some(4),
        "int64" | "uint64" | "float64" | "complex64" => Some(8),
        "complex128" => Some(16),
        _ => None,
    }
}

fn memory_name(memory: i32) -> Result<&'static str> {
    match rwire::Memory::try_from(memory) {
        Ok(rwire::Memory::Device) => Ok("device"),
        Ok(rwire::Memory::MappedHost) => Ok("mapped_host"),
        Ok(rwire::Memory::Peer) => Ok("peer"),
        Err(_) => Err(invalid(format!("unknown allocation memory kind {memory}"))),
    }
}

fn relocation_width(kind: i32) -> Result<u64> {
    match rwire::RelocationKind::try_from(kind) {
        Ok(rwire::RelocationKind::Pointer) => Ok(8),
        Ok(rwire::RelocationKind::TensorMap) => Ok(128),
        Err(_) => Err(invalid(format!("unknown relocation kind {kind}"))),
    }
}

fn is_weight_role(role: pwire::PayloadRole) -> bool {
    matches!(
        role,
        pwire::PayloadRole::Weights | pwire::PayloadRole::TunedWeights
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ViewStorageClass {
    Zero,
    Weights,
    TunedWeights,
    Mixed,
    InitialState,
}

impl ViewStorageClass {
    fn as_str(self) -> &'static str {
        match self {
            Self::Zero => "zero",
            Self::Weights => "weights",
            Self::TunedWeights => "tuned_weights",
            Self::Mixed => "mixed",
            Self::InitialState => "initial_state",
        }
    }
}

struct ValidatedView {
    view: pwire::PreparedWeightView,
    allocation_name: String,
    memory: &'static str,
    storage_class: ViewStorageClass,
}

struct AllocationInitializers {
    /// Indices into `rank_body.initializers` targeting this allocation with a readable role.
    plain: Vec<usize>,
    /// `(strided_idx, field_idx)` into `rank_body.strided_initializers` targeting this allocation
    /// with a readable role.
    strided: Vec<(usize, usize)>,
}

struct ValidatedRank {
    rank: u32,
    catalog_version: u32,
    views: Vec<ValidatedView>,
    view_index: BTreeMap<String, usize>,
    unavailable: Vec<String>,
    alloc_initializers: Vec<AllocationInitializers>,
}

struct ActivePlainInit {
    init_start: u64,
    init_end: u64,
    payload_slice: container::Slice,
}

struct ActiveStridedField<'a> {
    record_count: u64,
    record_stride: u64,
    field: &'a pwire::StridedField,
    inner_count: u64,
    inner_src_stride: u64,
    inner_dst_stride: u64,
    inner_span: u64,
    payload_slice: container::Slice,
}

struct SpanReadPlan<'a> {
    plain: Vec<ActivePlainInit>,
    strided: Vec<ActiveStridedField<'a>>,
}

impl SpanReadPlan<'_> {
    fn read_chunk_into(&self, chunk_offset: u64, dst: &mut [u8]) -> Result<()> {
        dst.fill(0);
        if dst.is_empty() {
            return Ok(());
        }
        let chunk_end = chunk_offset
            .checked_add(dst.len() as u64)
            .ok_or_else(|| invalid("read span offset overflow"))?;

        for init in &self.plain {
            let lo = chunk_offset.max(init.init_start);
            let hi = chunk_end.min(init.init_end);
            if lo >= hi {
                continue;
            }
            let src_rel = lo - init.init_start;
            let dst_rel = (lo - chunk_offset) as usize;
            let copy_len = (hi - lo) as usize;
            init.payload_slice
                .read_at(src_rel, &mut dst[dst_rel..dst_rel + copy_len])?;
        }

        for active in &self.strided {
            let field = active.field;
            let Some((rec_begin, rec_end)) = weight_payload::periodic_range_bounds(
                field.destination_offset,
                active.record_count,
                field.destination_stride,
                active.inner_span,
                chunk_offset,
                chunk_end,
            )?
            else {
                continue;
            };
            for rec in rec_begin..rec_end {
                let rec_dst_base = field
                    .destination_offset
                    .checked_add(
                        rec.checked_mul(field.destination_stride)
                            .ok_or_else(|| invalid("strided destination offset overflow"))?,
                    )
                    .ok_or_else(|| invalid("strided destination offset overflow"))?;
                let rec_src_base = rec
                    .checked_mul(active.record_stride)
                    .and_then(|s| s.checked_add(field.source_offset))
                    .ok_or_else(|| invalid("strided source offset overflow"))?;
                let Some((in_begin, in_end)) = weight_payload::periodic_range_bounds(
                    rec_dst_base,
                    active.inner_count,
                    active.inner_dst_stride,
                    field.nbytes,
                    chunk_offset,
                    chunk_end,
                )?
                else {
                    continue;
                };
                for inner in in_begin..in_end {
                    let piece_dst_start = rec_dst_base
                        .checked_add(
                            inner
                                .checked_mul(active.inner_dst_stride)
                                .ok_or_else(|| invalid("strided inner dst offset overflow"))?,
                        )
                        .ok_or_else(|| invalid("strided inner dst offset overflow"))?;
                    let piece_dst_end = piece_dst_start
                        .checked_add(field.nbytes)
                        .ok_or_else(|| invalid("strided inner dst end overflow"))?;
                    let lo = chunk_offset.max(piece_dst_start);
                    let hi = chunk_end.min(piece_dst_end);
                    if lo >= hi {
                        continue;
                    }
                    let piece_src_start = rec_src_base
                        .checked_add(
                            inner
                                .checked_mul(active.inner_src_stride)
                                .ok_or_else(|| invalid("strided inner src offset overflow"))?,
                        )
                        .ok_or_else(|| invalid("strided inner src offset overflow"))?;
                    let src_rel = piece_src_start
                        .checked_add(lo - piece_dst_start)
                        .ok_or_else(|| invalid("strided source read offset overflow"))?;
                    let dst_rel = (lo - chunk_offset) as usize;
                    let copy_len = (hi - lo) as usize;
                    active
                        .payload_slice
                        .read_at(src_rel, &mut dst[dst_rel..dst_rel + copy_len])?;
                }
            }
        }

        Ok(())
    }
}

struct RoleTracker {
    has_weights: bool,
    has_tuned: bool,
    has_initial_state: bool,
}

impl RoleTracker {
    fn new() -> Self {
        Self {
            has_weights: false,
            has_tuned: false,
            has_initial_state: false,
        }
    }

    fn record(
        &mut self,
        view_name: &str,
        role: pwire::PayloadRole,
        allow_initial_state: bool,
    ) -> Result<()> {
        match role {
            pwire::PayloadRole::Weights => {
                self.has_weights = true;
                Ok(())
            }
            pwire::PayloadRole::TunedWeights => {
                self.has_tuned = true;
                Ok(())
            }
            pwire::PayloadRole::InitialState => {
                if !allow_initial_state {
                    return Err(invalid(format!(
                        "prepared weight view {view_name:?} overlaps non-weight initial state"
                    )));
                }
                self.has_initial_state = true;
                Ok(())
            }
            _ => Err(invalid(format!(
                "prepared weight view {view_name:?} overlaps non-data payload role {role:?}"
            ))),
        }
    }

    fn finish(self) -> ViewStorageClass {
        if self.has_initial_state {
            ViewStorageClass::InitialState
        } else {
            match (self.has_weights, self.has_tuned) {
                (false, false) => ViewStorageClass::Zero,
                (true, false) => ViewStorageClass::Weights,
                (false, true) => ViewStorageClass::TunedWeights,
                (true, true) => ViewStorageClass::Mixed,
            }
        }
    }
}

fn ranges_overlap(a_start: u64, a_end: u64, b_start: u64, b_end: u64) -> bool {
    a_start < b_end && b_start < a_end
}

fn deployment_tensor_parallel(body: &pwire::DeploymentBody) -> Result<u32> {
    schema::effective_tensor_parallel(body)
        .ok_or_else(|| invalid("deployment has no effective tensor-parallel size"))
}

fn sampling_float_range_json(range: &rwire::SamplingFloatRange) -> Option<Value> {
    let mut map = serde_json::Map::new();
    if let Some(min) = range.min {
        map.insert("min".into(), json!(min));
    }
    if let Some(max) = range.max {
        map.insert("max".into(), json!(max));
    }
    (!map.is_empty()).then_some(Value::Object(map))
}

fn sampling_int_range_json(range: &rwire::SamplingIntRange) -> Option<Value> {
    let mut map = serde_json::Map::new();
    if let Some(min) = range.min {
        map.insert("min".into(), json!(min));
    }
    if let Some(max) = range.max {
        map.insert("max".into(), json!(max));
    }
    (!map.is_empty()).then_some(Value::Object(map))
}

fn sampling_defaults_json(sampling: &rwire::DefaultSamplingParameters) -> Value {
    let mut map = serde_json::Map::new();
    if let Some(seed) = sampling.seed {
        map.insert("seed".into(), json!(seed));
    }
    if let Some(temperature) = sampling.temperature {
        map.insert("temperature".into(), json!(temperature));
    }
    if let Some(top_k) = sampling.top_k {
        map.insert("top_k".into(), json!(top_k));
    }
    if let Some(top_p) = sampling.top_p {
        map.insert("top_p".into(), json!(top_p));
    }
    if let Some(min_p) = sampling.min_p {
        map.insert("min_p".into(), json!(min_p));
    }
    if let Some(repetition_penalty) = sampling.repetition_penalty {
        map.insert("repetition_penalty".into(), json!(repetition_penalty));
    }
    if let Some(presence_penalty) = sampling.presence_penalty {
        map.insert("presence_penalty".into(), json!(presence_penalty));
    }
    if let Some(frequency_penalty) = sampling.frequency_penalty {
        map.insert("frequency_penalty".into(), json!(frequency_penalty));
    }
    if let Some(ranges) = sampling.ranges.as_ref() {
        let mut rmap = serde_json::Map::new();
        if let Some(r) = ranges.temperature.as_ref().and_then(sampling_float_range_json) {
            rmap.insert("temperature".into(), r);
        }
        if let Some(r) = ranges.top_k.as_ref().and_then(sampling_int_range_json) {
            rmap.insert("top_k".into(), r);
        }
        if let Some(r) = ranges.top_p.as_ref().and_then(sampling_float_range_json) {
            rmap.insert("top_p".into(), r);
        }
        if let Some(r) = ranges.min_p.as_ref().and_then(sampling_float_range_json) {
            rmap.insert("min_p".into(), r);
        }
        if let Some(r) = ranges
            .repetition_penalty
            .as_ref()
            .and_then(sampling_float_range_json)
        {
            rmap.insert("repetition_penalty".into(), r);
        }
        if let Some(r) = ranges
            .presence_penalty
            .as_ref()
            .and_then(sampling_float_range_json)
        {
            rmap.insert("presence_penalty".into(), r);
        }
        if let Some(r) = ranges
            .frequency_penalty
            .as_ref()
            .and_then(sampling_float_range_json)
        {
            rmap.insert("frequency_penalty".into(), r);
        }
        if !rmap.is_empty() {
            map.insert("ranges".into(), Value::Object(rmap));
        }
    }
    Value::Object(map)
}

fn validate_rank_catalog(
    rank_body: &pwire::RankBody,
    allow_initial_state: bool,
    needed_payloads: &mut BTreeSet<Vec<u8>>,
) -> Result<ValidatedRank> {
    let catalog = prepared_weights::catalog(rank_body)?.ok_or_else(|| {
        invalid(format!(
            "rank {} does not carry a PreparedWeightCatalog",
            rank_body.rank
        ))
    })?;
    if catalog.version != PREPARED_CATALOG_VERSION {
        return Err(invalid(format!(
            "unsupported prepared weight catalog version {} on rank {}",
            catalog.version, rank_body.rank
        )));
    }

    let mut seen_names = BTreeSet::<&str>::new();
    for view in &catalog.views {
        if view.name.is_empty() || !seen_names.insert(view.name.as_str()) {
            return Err(invalid(format!(
                "duplicate or empty prepared weight view name {:?}",
                view.name
            )));
        }
    }
    let mut unavailable = Vec::with_capacity(catalog.unavailable.len());
    for name in &catalog.unavailable {
        if name.is_empty() {
            return Err(invalid("unavailable prepared weight name is empty"));
        }
        if !seen_names.insert(name.as_str()) {
            return Err(invalid(format!(
                "prepared weight name {name:?} is duplicated or appears in both views and unavailable"
            )));
        }
        unavailable.push(name.clone());
    }

    // Index plain and strided initializers by allocation name and allocation index.
    let alloc_index_by_name: BTreeMap<&str, usize> = rank_body
        .allocations
        .iter()
        .enumerate()
        .map(|(idx, alloc)| (alloc.name.as_str(), idx))
        .collect();
    let mut alloc_initializers: Vec<AllocationInitializers> = (0..rank_body.allocations.len())
        .map(|_| AllocationInitializers {
            plain: Vec::new(),
            strided: Vec::new(),
        })
        .collect();

    let mut plain_by_alloc: BTreeMap<&str, Vec<(&pwire::Initializer, pwire::PayloadRole, u64, u64)>> =
        BTreeMap::new();
    for (init_idx, init) in rank_body.initializers.iter().enumerate() {
        let Some(source) = init.source.as_ref() else {
            continue;
        };
        let slice = source
            .slice
            .as_ref()
            .ok_or_else(|| invalid("rank initializer has no payload slice"))?;
        if slice.nbytes == 0 {
            continue;
        }
        let role = schema::role_of(source)?;
        let start = init.destination_offset;
        let end = start
            .checked_add(slice.nbytes)
            .ok_or_else(|| invalid("rank initializer extent overflow"))?;
        plain_by_alloc
            .entry(init.allocation.as_str())
            .or_default()
            .push((init, role, start, end));
        if (is_weight_role(role)
            || (allow_initial_state && role == pwire::PayloadRole::InitialState))
            && let Some(&alloc_idx) = alloc_index_by_name.get(init.allocation.as_str())
        {
            alloc_initializers[alloc_idx].plain.push(init_idx);
        }
    }

    let mut strided_by_alloc: BTreeMap<
        &str,
        Vec<(&pwire::StridedInitializer, &pwire::StridedField, pwire::PayloadRole)>,
    > = BTreeMap::new();
    for (strided_idx, strided) in rank_body.strided_initializers.iter().enumerate() {
        if strided.record_count == 0 {
            continue;
        }
        let source = strided
            .source
            .as_ref()
            .ok_or_else(|| invalid("strided initializer has no source"))?;
        let role = schema::role_of(source)?;
        let readable_role = is_weight_role(role)
            || (allow_initial_state && role == pwire::PayloadRole::InitialState);
        let has_slice = source.slice.is_some();
        for (field_idx, field) in strided.fields.iter().enumerate() {
            if field.nbytes == 0 {
                continue;
            }
            strided_by_alloc
                .entry(field.allocation.as_str())
                .or_default()
                .push((strided, field, role));
            if readable_role
                && has_slice
                && let Some(&alloc_idx) = alloc_index_by_name.get(field.allocation.as_str())
            {
                alloc_initializers[alloc_idx]
                    .strided
                    .push((strided_idx, field_idx));
            }
        }
    }

    let mut views = Vec::with_capacity(catalog.views.len());
    let mut view_index = BTreeMap::new();
    for view in &catalog.views {
        let expected_width = dtype_width(&view.dtype).ok_or_else(|| {
            invalid(format!(
                "prepared weight view {:?} has unsupported dtype {:?}",
                view.name, view.dtype
            ))
        })?;
        if view.element_bytes != expected_width {
            return Err(invalid(format!(
                "prepared weight view {:?} element_bytes {} disagrees with dtype {:?} width {}",
                view.name, view.element_bytes, view.dtype, expected_width
            )));
        }

        let alloc = rank_body
            .allocations
            .get(view.allocation as usize)
            .ok_or_else(|| {
                invalid(format!(
                    "prepared weight view {:?} references absent allocation {}",
                    view.name, view.allocation
                ))
            })?;
        if alloc.sizing.is_some() {
            return Err(invalid(format!(
                "prepared weight view {:?} references runtime-sized allocation {:?}",
                view.name, alloc.name
            )));
        }
        let mem = memory_name(alloc.memory)?;
        if mem == "peer" {
            return Err(invalid(format!(
                "prepared weight view {:?} references peer allocation {:?}",
                view.name, alloc.name
            )));
        }
        let view_end = view
            .offset
            .checked_add(view.nbytes)
            .ok_or_else(|| invalid("prepared weight view offset overflow"))?;
        if view_end > alloc.nbytes {
            return Err(invalid(format!(
                "prepared weight view {:?} exceeds allocation {:?}",
                view.name, alloc.name
            )));
        }

        let runs = weight_payload::occupied_runs_for_layout(
            &view.name,
            u64::from(view.element_bytes),
            &view.shape,
            &view.stride,
        )?;
        if let Some(&(_, max_rel_end)) = runs.last() {
            if max_rel_end > view.nbytes {
                return Err(invalid(format!(
                    "prepared weight view {:?} occupied range exceeds declared nbytes",
                    view.name
                )));
            }
            view.offset
                .checked_add(max_rel_end)
                .ok_or_else(|| invalid("prepared weight view run offset overflow"))?;
        }
        for reloc in &alloc.relocations {
            let width = relocation_width(reloc.kind)?;
            let reloc_end = reloc
                .offset
                .checked_add(width)
                .ok_or_else(|| invalid("allocation relocation offset overflow"))?;
            if weight_payload::sorted_ranges_overlap(&runs, view.offset, reloc.offset, reloc_end) {
                return Err(invalid(format!(
                    "prepared weight view {:?} overlaps driver relocation at offset {}",
                    view.name, reloc.offset
                )));
            }
        }

        let mut roles = RoleTracker::new();
        if let Some(inits) = plain_by_alloc.get(alloc.name.as_str()) {
            for &(init, role, init_start, init_end) in inits {
                if !ranges_overlap(view.offset, view_end, init_start, init_end) {
                    continue;
                }
                let touched_occupied = weight_payload::sorted_ranges_overlap(
                    &runs,
                    view.offset,
                    init_start,
                    init_end,
                );
                if touched_occupied {
                    roles.record(&view.name, role, allow_initial_state)?;
                }
                if let Some(slice) = init.source.as_ref().and_then(|s| s.slice.as_ref()) {
                    if touched_occupied || is_weight_role(role) || allow_initial_state {
                        needed_payloads.insert(slice.payload_id.clone());
                    }
                }
            }
        }
        if let Some(strideds) = strided_by_alloc.get(alloc.name.as_str()) {
            for &(strided, field, role) in strideds {
                if !weight_payload::strided_field_overlaps_range(
                    field,
                    strided.record_count,
                    view.offset,
                    view_end,
                )? {
                    continue;
                }
                let mut touched_occupied = false;
                let first_run = runs
                    .partition_point(|&(_, rel_end)| view.offset + rel_end <= field.destination_offset);
                for &(rel_start, rel_end) in &runs[first_run..] {
                    let abs_start = view.offset + rel_start;
                    let abs_end = view.offset + rel_end;
                    if weight_payload::strided_field_overlaps_range(
                        field,
                        strided.record_count,
                        abs_start,
                        abs_end,
                    )? {
                        touched_occupied = true;
                        break;
                    }
                }
                if touched_occupied {
                    roles.record(&view.name, role, allow_initial_state)?;
                }
                if let Some(slice) = strided.source.as_ref().and_then(|s| s.slice.as_ref()) {
                    if touched_occupied || is_weight_role(role) || allow_initial_state {
                        needed_payloads.insert(slice.payload_id.clone());
                    }
                }
            }
        }

        let idx = views.len();
        view_index.insert(view.name.clone(), idx);
        views.push(ValidatedView {
            view: view.clone(),
            allocation_name: alloc.name.clone(),
            memory: mem,
            storage_class: roles.finish(),
        });
    }

    Ok(ValidatedRank {
        rank: rank_body.rank,
        catalog_version: catalog.version,
        views,
        view_index,
        unavailable,
        alloc_initializers,
    })
}

fn prepare_span_plan<'a>(
    rank: &'a pwire::RankBody,
    validated: &ValidatedRank,
    payloads: &reader::PayloadFiles,
    allocation_index: usize,
    span_offset: u64,
    span_len: u64,
) -> Result<SpanReadPlan<'a>> {
    let alloc = rank.allocations.get(allocation_index).ok_or_else(|| {
        invalid(format!(
            "allocation index {allocation_index} is out of bounds"
        ))
    })?;
    if alloc.sizing.is_some() {
        return Err(invalid(format!(
            "cannot read runtime-sized allocation {:?}",
            alloc.name
        )));
    }
    if memory_name(alloc.memory)? == "peer" {
        return Err(invalid(format!(
            "cannot read peer allocation {:?}",
            alloc.name
        )));
    }
    let span_end = span_offset
        .checked_add(span_len)
        .ok_or_else(|| invalid("read span offset overflow"))?;
    if span_end > alloc.nbytes {
        return Err(invalid(format!(
            "read span [{span_offset}, {span_end}) exceeds allocation {:?} ({} bytes)",
            alloc.name, alloc.nbytes
        )));
    }
    if span_len == 0 {
        return Ok(SpanReadPlan {
            plain: Vec::new(),
            strided: Vec::new(),
        });
    }

    let alloc_inits = &validated.alloc_initializers[allocation_index];
    let mut plain = Vec::new();
    for &init_idx in &alloc_inits.plain {
        let init = &rank.initializers[init_idx];
        let Some(slice) = init.source.as_ref().and_then(|s| s.slice.as_ref()) else {
            continue;
        };
        if slice.nbytes == 0 {
            continue;
        }
        let init_start = init.destination_offset;
        let init_end = init_start
            .checked_add(slice.nbytes)
            .ok_or_else(|| invalid("initializer extent overflow"))?;
        if !ranges_overlap(span_offset, span_end, init_start, init_end) {
            continue;
        }
        let payload_slice = payloads.slice(slice)?;
        plain.push(ActivePlainInit {
            init_start,
            init_end,
            payload_slice,
        });
    }

    let mut strided = Vec::new();
    for &(strided_idx, field_idx) in &alloc_inits.strided {
        let entry = &rank.strided_initializers[strided_idx];
        let field = &entry.fields[field_idx];
        if !weight_payload::strided_field_overlaps_range(
            field,
            entry.record_count,
            span_offset,
            span_end,
        )? {
            continue;
        }
        let Some(slice) = entry.source.as_ref().and_then(|s| s.slice.as_ref()) else {
            continue;
        };
        let (inner_count, inner_src_stride, inner_dst_stride) = schema::normalize_strided_inner(
            field.nbytes,
            field.inner_count,
            field.inner_source_stride,
            field.inner_destination_stride,
        )
        .ok_or_else(|| invalid("strided initializer has invalid inner geometry"))?;
        let inner_span = if inner_count == 1 {
            field.nbytes
        } else {
            (inner_count - 1)
                .checked_mul(inner_dst_stride)
                .and_then(|s| s.checked_add(field.nbytes))
                .ok_or_else(|| invalid("strided initializer inner extent overflow"))?
        };
        // Resolve the payload slice only after confirming this field overlaps the requested span.
        let payload_slice = payloads.slice(slice)?;
        strided.push(ActiveStridedField {
            record_count: entry.record_count,
            record_stride: entry.record_stride,
            field,
            inner_count,
            inner_src_stride,
            inner_dst_stride,
            inner_span,
            payload_slice,
        });
    }

    Ok(SpanReadPlan { plain, strided })
}

fn is_explicit_core_path(source: &str) -> bool {
    let path = Path::new(source);
    path.is_absolute()
        || source.starts_with("./")
        || source.starts_with("../")
        || source.starts_with(".\\")
        || source.starts_with("..\\")
        || source.ends_with(".safetensors")
}

fn resolve_source_path(
    source: &str,
    cache_dir: Option<&Path>,
) -> Result<(PathBuf, Option<cache::Entry>)> {
    let direct = PathBuf::from(source);
    if direct.exists() {
        return Ok((direct, None));
    }
    if is_explicit_core_path(source) {
        return Err(invalid(format!("core path does not exist: {source}")));
    }
    let Some(cache_dir) = cache_dir else {
        return Err(invalid(format!("core path does not exist: {source}")));
    };
    if !cache_dir.is_dir() {
        return Err(invalid(format!(
            "core {source:?} was not found on disk or in local model cache {}",
            cache_dir.display()
        )));
    }
    let root = cache::Root::open(cache_dir)?;
    let (model, version) = match source.rsplit_once('@') {
        Some((m, v)) if !m.is_empty() && !v.is_empty() => (m, Some(v)),
        _ => (source, None),
    };
    let key = cache::model_key(model)?;
    let entry = match version {
        Some(ver) => root.entry(&key, ver)?,
        None => root.resolve(&key)?.ok_or_else(|| {
            invalid(format!(
                "core {source:?} was not found on disk or in local model cache {}",
                cache_dir.display()
            ))
        })?,
    };
    let primary = root.primary(&entry)?;
    Ok((primary, Some(entry)))
}

fn select_deployment_index(
    catalog: &protection::VerifiedCore,
    deployment_id: Option<&str>,
    tensor_parallel: Option<u32>,
) -> Result<usize> {
    let count = catalog.deployment_count();
    if count == 0 {
        return Err(invalid("signed core contains no deployments"));
    }
    let mut descriptors = Vec::with_capacity(count);
    for index in 0..count {
        let body = catalog.deployment_body(index)?;
        let tp = deployment_tensor_parallel(&body)?;
        descriptors.push((index, body.deployment_id, tp));
    }
    if let Some(requested_id) = deployment_id {
        let Some((index, tp)) = descriptors
            .iter()
            .find(|(_, id, _)| id == requested_id)
            .map(|(index, _, tp)| (*index, *tp))
        else {
            let available: Vec<String> = descriptors
                .iter()
                .map(|(_, id, tp)| format!("{id} (tp={tp})"))
                .collect();
            return Err(invalid(format!(
                "deployment {requested_id:?} not found in core; available: {}",
                available.join(", ")
            )));
        };
        if let Some(requested_tp) = tensor_parallel
            && requested_tp != tp
        {
            return Err(invalid(format!(
                "deployment {requested_id:?} has tensor_parallel={tp}, disagreeing with requested --tensor-parallel {requested_tp}"
            )));
        }
        return Ok(index);
    }
    if let Some(requested_tp) = tensor_parallel {
        let matches: Vec<_> = descriptors
            .iter()
            .filter(|(_, _, tp)| *tp == requested_tp)
            .collect();
        return match matches.as_slice() {
            [(index, _, _)] => Ok(*index),
            [] => {
                let available: Vec<String> = descriptors
                    .iter()
                    .map(|(_, id, tp)| format!("{id} (tp={tp})"))
                    .collect();
                Err(invalid(format!(
                    "no deployment matches tensor_parallel={requested_tp}; available: {}",
                    available.join(", ")
                )))
            }
            many => {
                let available: Vec<String> = many
                    .iter()
                    .map(|(_, id, tp)| format!("{id} (tp={tp})"))
                    .collect();
                Err(invalid(format!(
                    "multiple deployments match tensor_parallel={requested_tp}; pass --deployment to select one of: {}",
                    available.join(", ")
                )))
            }
        };
    }
    if descriptors.len() == 1 {
        return Ok(0);
    }
    let available: Vec<String> = descriptors
        .iter()
        .map(|(_, id, tp)| format!("{id} (tp={tp})"))
        .collect();
    Err(invalid(format!(
        "core contains {} deployments; pass --deployment or --tensor-parallel to select one of: {}",
        descriptors.len(),
        available.join(", ")
    )))
}

struct PreparedCoreInner {
    source_path: PathBuf,
    verified: protection::VerifiedCore,
    deployment: pwire::DeploymentBody,
    tensor_parallel: u32,
    preparation: Option<rwire::PreparationManifest>,
    ranks: BTreeMap<u32, ValidatedRank>,
    payloads: Option<reader::PayloadFiles>,
    _entry: Option<cache::Entry>,
}

impl PreparedCoreInner {
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(not(test), allow(dead_code))]
    fn open(
        source: &str,
        profiles: &str,
        cache_dir: Option<&Path>,
        deployment: Option<&str>,
        tensor_parallel: Option<u32>,
        rank: Option<u32>,
        verify_payloads: bool,
        allow_initial_state: bool,
        load_payloads: bool,
        load_ranks: bool,
    ) -> Result<Self> {
        Self::open_with_identity(
            source,
            profiles,
            cache_dir,
            deployment,
            tensor_parallel,
            rank,
            verify_payloads,
            allow_initial_state,
            load_payloads,
            load_ranks,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn open_with_identity(
        source: &str,
        profiles: &str,
        cache_dir: Option<&Path>,
        deployment: Option<&str>,
        tensor_parallel: Option<u32>,
        rank: Option<u32>,
        verify_payloads: bool,
        allow_initial_state: bool,
        load_payloads: bool,
        load_ranks: bool,
        expected_envelope_digest: Option<&str>,
    ) -> Result<Self> {
        if load_payloads && !load_ranks {
            return Err(invalid("loading payloads requires load_ranks=true"));
        }
        let (path, entry) = resolve_source_path(source, cache_dir)?;
        if conversion::form(&path)?.is_none() {
            return Err(invalid(
                "legacy core format is unsupported for prepared-weight import; export a payload-format core",
            ));
        }
        let metadata = reader::Metadata::open(&path)?;
        let publishers = super::conversion::payload_publishers(profiles)?;
        let catalog = protection::verify_metadata(
            &metadata,
            &publishers,
            protection::Selection::Catalog,
        )?;
        if let Some(expected) = expected_envelope_digest {
            let actual = PayloadId::from_bytes(catalog.envelope_digest()).to_hex();
            if actual != expected {
                return Err(invalid(format!(
                    "reopened core envelope digest {actual} does not match expected {expected}"
                )));
            }
        }
        let deployment_index = select_deployment_index(&catalog, deployment, tensor_parallel)?;
        let (verified, deployment_body) = if load_ranks {
            let verified = catalog.into_deployment(deployment_index, rank)?;
            let deployment_body = verified
                .deployment()
                .ok_or_else(|| invalid("verified core is missing its selected deployment"))?
                .clone();
            (verified, deployment_body)
        } else {
            let deployment_body = catalog.deployment_body(deployment_index)?;
            (catalog, deployment_body)
        };
        let effective_tp = deployment_tensor_parallel(&deployment_body)?;
        #[allow(deprecated)]
        let preparation = resolve_preparation(
            deployment_body.preparation.as_ref(),
            deployment_body.rebuild.as_ref(),
        )?
        .map(|cow| cow.into_owned());

        let mut needed_payloads = BTreeSet::<Vec<u8>>::new();
        for asset in &verified.core().assets {
            let slice = asset
                .payload
                .as_ref()
                .and_then(|u| u.slice.as_ref())
                .ok_or_else(|| invalid("frontend asset has no payload slice"))?;
            verified.catalog().check_slice(slice)?;
            needed_payloads.insert(slice.payload_id.clone());
        }

        let mut ranks = BTreeMap::new();
        if load_ranks {
            for rank_body in verified.ranks() {
                let validated =
                    validate_rank_catalog(rank_body, allow_initial_state, &mut needed_payloads)?;
                ranks.insert(rank_body.rank, validated);
            }
        }

        let payloads = if load_payloads {
            let files = metadata.payloads(
                verified.catalog(),
                needed_payloads.iter().map(Vec::as_slice),
            )?;
            if verify_payloads {
                files.verify()?;
            }
            Some(files)
        } else {
            None
        };

        Ok(Self {
            source_path: path,
            verified,
            deployment: deployment_body,
            tensor_parallel: effective_tp,
            preparation,
            ranks,
            payloads,
            _entry: entry,
        })
    }

    fn require_payloads(&self) -> Result<&reader::PayloadFiles> {
        self.payloads.as_ref().ok_or_else(|| {
            invalid("prepared core was opened metadata-only without payload handles")
        })
    }

    fn rank_entry(&self, rank: u32) -> Result<&ValidatedRank> {
        self.ranks
            .get(&rank)
            .ok_or_else(|| invalid(format!("rank {rank} is not loaded in this prepared core")))
    }

    fn rank_body(&self, rank: u32) -> Result<&pwire::RankBody> {
        self.verified
            .rank(rank)
            .ok_or_else(|| invalid(format!("rank {rank} is not loaded in this prepared core")))
    }

    fn view_entry(&self, rank: u32, name: &str) -> Result<(&ValidatedRank, &ValidatedView)> {
        let rank_entry = self.rank_entry(rank)?;
        let idx = *rank_entry.view_index.get(name).ok_or_else(|| {
            if rank_entry.unavailable.iter().any(|u| u == name) {
                invalid(format!(
                    "prepared weight view {name:?} on rank {rank} is marked unavailable"
                ))
            } else {
                invalid(format!(
                    "prepared weight view {name:?} is absent from rank {rank}"
                ))
            }
        })?;
        Ok((rank_entry, &rank_entry.views[idx]))
    }

    fn prepare_span_plan(
        &self,
        rank: u32,
        allocation: usize,
        offset: u64,
        nbytes: u64,
    ) -> Result<SpanReadPlan<'_>> {
        let payloads = self.require_payloads()?;
        let rank_entry = self.rank_entry(rank)?;
        let rank_body = self.rank_body(rank)?;
        prepare_span_plan(rank_body, rank_entry, payloads, allocation, offset, nbytes)
    }

    fn read_view_into(&self, rank: u32, name: &str, dst: &mut [u8]) -> Result<usize> {
        let (_, view_entry) = self.view_entry(rank, name)?;
        let expected = usize::try_from(view_entry.view.nbytes)
            .map_err(|_| invalid("prepared weight view exceeds host memory size"))?;
        if dst.len() != expected {
            return Err(invalid(format!(
                "destination buffer length {} does not match view {:?} nbytes {}",
                dst.len(),
                name,
                expected
            )));
        }
        let plan = self.prepare_span_plan(
            rank,
            view_entry.view.allocation as usize,
            view_entry.view.offset,
            view_entry.view.nbytes,
        )?;
        plan.read_chunk_into(view_entry.view.offset, dst)?;
        Ok(expected)
    }

    fn read_allocation_span_into(
        &self,
        rank: u32,
        allocation: usize,
        offset: u64,
        dst: &mut [u8],
    ) -> Result<usize> {
        let plan = self.prepare_span_plan(rank, allocation, offset, dst.len() as u64)?;
        plan.read_chunk_into(offset, dst)?;
        Ok(dst.len())
    }

    fn read_asset(&self, name: &str) -> Result<Vec<u8>> {
        let payloads = self.require_payloads()?;
        let asset = self
            .verified
            .core()
            .assets
            .iter()
            .find(|a| a.name == name)
            .ok_or_else(|| invalid(format!("frontend asset {name:?} is absent from core")))?;
        let slice = asset
            .payload
            .as_ref()
            .and_then(|u| u.slice.as_ref())
            .ok_or_else(|| invalid(format!("frontend asset {name:?} has no payload slice")))?;
        let length = usize::try_from(slice.nbytes)
            .map_err(|_| invalid("frontend asset exceeds host memory size"))?;
        let mut bytes = vec![0u8; length];
        payloads.slice(slice)?.read_at(0, &mut bytes)?;
        let actual = protection::sha256(&bytes);
        if actual.as_slice() != asset.sha256.as_slice() {
            return Err(invalid(format!(
                "frontend asset {name:?} SHA-256 mismatch"
            )));
        }
        Ok(bytes)
    }

    fn validate_preparation(
        &self,
        manifest_json: &str,
        world_size: usize,
        architecture: &[i32],
    ) -> Result<()> {
        let value: Value = serde_json::from_str(manifest_json)?;
        let expected: rwire::PreparationManifest =
            super::binding::message("PreparationManifest", &value)?;
        validate_preparation_manifest(&expected)?;
        if self.tensor_parallel as usize != world_size {
            return Err(invalid(format!(
                "source deployment has tensor_parallel={}, cannot rebuild for world_size={world_size}",
                self.tensor_parallel
            )));
        }
        if self.deployment.architecture != architecture {
            return Err(invalid(format!(
                "source deployment targets architecture {:?}, cannot rebuild on {:?}",
                self.deployment.architecture, architecture
            )));
        }
        let previous = self.preparation.as_ref().ok_or_else(|| {
            invalid("source deployment has no PreparationManifest; cannot verify rebuild compatibility")
        })?;
        if !compatible_for_weight_reuse(previous, &expected) {
            return Err(invalid(
                "target rebuild parameters disagree with the source core's recipe, checkpoint provenance, or target/draft weight preparation semantics",
            ));
        }
        Ok(())
    }

    fn metadata_json(&self) -> Result<Value> {
        let core = self.verified.core();
        let publisher = core.publisher.as_ref().map(|p| {
            json!({
                "namespace": p.namespace,
                "official_source": p.official_source,
                "development": p.development,
                "license_name": p.license_name,
                "license_link": p.license_link,
                "ranks": p.ranks,
            })
        });
        let assets: Vec<Value> = core
            .assets
            .iter()
            .map(|asset| {
                let nbytes = asset
                    .payload
                    .as_ref()
                    .and_then(|u| u.slice.as_ref())
                    .map_or(0, |s| s.nbytes);
                let sha256_hex = asset
                    .sha256
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect::<String>();
                json!({
                    "name": asset.name,
                    "nbytes": nbytes,
                    "sha256": sha256_hex,
                })
            })
            .collect();
        let contract = self.deployment.contract.as_ref().map(|c| {
            json!({
                "model_id": c.model_id,
                "identity": c.identity,
                "max_sequence_tokens": c.max_sequence_tokens,
                "prefill_chunk_size": c.prefill_chunk_size,
                "pages": c.pages,
                "state_rows": c.state_rows,
                "snapshots": c.snapshots,
                "page_tokens": c.page_tokens,
                "speculative_widths": c.speculative_widths,
                "speculative_fixed_width": c.speculative_fixed_width,
                "max_new_tokens": c.max_new_tokens,
                "max_active": c.max_active,
                "served_names": c.served_names,
                "reserve_bytes": c.reserve_bytes,
                "queue_capacity": c.queue_capacity,
                "frontend_workers": c.frontend_workers,
                "max_body_bytes": c.max_body_bytes,
                "speculative_token_capacity": c.speculative_token_capacity,
                "decode_weight_bytes": c.decode_weight_bytes,
            })
        });
        let frontend = core
            .frontend
            .as_ref()
            .map(|f| super::binding::message_to_json("FrontendSettings", f))
            .transpose()?;
        let sampling_defaults = core.sampling_defaults.as_ref().map(sampling_defaults_json);
        let engram = self.deployment.engram.as_ref().map(|e| {
            json!({
                "pad_token_id": e.pad_token_id,
                "compressed_vocabulary": e.compressed_vocabulary,
                "tables": e.tables.len(),
            })
        });
        let ranks: Vec<Value> = self
            .ranks
            .values()
            .map(|rank_entry| {
                let views: Vec<Value> = rank_entry
                    .views
                    .iter()
                    .map(|entry| {
                        let v = &entry.view;
                        let packing = v.packing.as_ref().map(|p| {
                            json!({
                                "format": p.format,
                                "block_size": p.block_size,
                                "group_size": p.group_size,
                                "scale_atom_rows": p.scale_atom_rows,
                                "tile_order": p.tile_order,
                                "row_rotation": p.row_rotation,
                                "locality_tile": p.locality_tile,
                            })
                        });
                        let sources: Vec<Value> = v
                            .sources
                            .iter()
                            .map(|s| {
                                json!({
                                    "tensor": s.tensor,
                                    "ranges": s.ranges.iter().map(|r| [r.begin, r.end]).collect::<Vec<_>>(),
                                    "concatenation_axis": s.concatenation_axis,
                                    "piece_encoding": s.piece_encoding,
                                    "pieces": s.pieces.iter().map(|p| json!({
                                        "source_offset": p.source_offset,
                                        "destination_offset": p.destination_offset,
                                        "contiguous_bytes": p.contiguous_bytes,
                                        "extents": p.extents,
                                        "source_strides": p.source_strides,
                                        "destination_strides": p.destination_strides,
                                    })).collect::<Vec<_>>(),
                                })
                            })
                            .collect();
                        let padding: Vec<Value> = v
                            .padding
                            .iter()
                            .map(|p| {
                                let fill_hex: String =
                                    p.fill.iter().map(|b| format!("{b:02x}")).collect();
                                json!({
                                    "offset": p.offset,
                                    "nbytes": p.nbytes,
                                    "fill_hex": fill_hex,
                                })
                            })
                            .collect();
                        json!({
                            "name": v.name,
                            "group": v.group,
                            "dtype": v.dtype,
                            "element_bytes": v.element_bytes,
                            "shape": v.shape,
                            "stride": v.stride,
                            "layout_type": v.layout_type,
                            "allocation": v.allocation,
                            "allocation_name": entry.allocation_name,
                            "memory": entry.memory,
                            "offset": v.offset,
                            "nbytes": v.nbytes,
                            "storage_class": entry.storage_class.as_str(),
                            "packing": packing,
                            "sources": sources,
                            "padding": padding,
                            "statistics_domain": v.statistics_domain,
                        })
                    })
                    .collect();
                let external_extents: Vec<Value> = self
                    .verified
                    .rank(rank_entry.rank)
                    .map(|body| {
                        body.external_extents
                            .iter()
                            .map(|ext| {
                                json!({
                                    "channel": ext.channel,
                                    "segments": ext.segments.len(),
                                })
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                json!({
                    "rank": rank_entry.rank,
                    "version": rank_entry.catalog_version,
                    "views": views,
                    "unavailable": rank_entry.unavailable,
                    "external_extents": external_extents,
                })
            })
            .collect();

        Ok(json!({
            "source_path": self.source_path.display().to_string(),
            "core_id": PayloadId::from_bytes(self.verified.core_id()).to_hex(),
            "envelope_digest": PayloadId::from_bytes(self.verified.envelope_digest()).to_hex(),
            "model_identity": core.model_identity,
            "hardware_identity": core.hardware_identity,
            "publisher": publisher,
            "deployment_id": self.deployment.deployment_id,
            "tensor_parallel": self.tensor_parallel,
            "architecture": self.deployment.architecture,
            "preparation": self.preparation.as_ref().map(preparation_json),
            "serving_contract": contract,
            "frontend": frontend,
            "sampling_defaults": sampling_defaults,
            "engram": engram,
            "assets": assets,
            "ranks": ranks,
        }))
    }
}

#[pyclass(module = "flare_heliopause")]
pub(crate) struct NativePreparedCore {
    inner: Option<PreparedCoreInner>,
}

impl NativePreparedCore {
    fn active(&self) -> PyResult<&PreparedCoreInner> {
        self.inner
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("prepared core handle has been closed"))
    }
}

fn write_span_to_py_buffer(
    py: Python<'_>,
    inner: &PreparedCoreInner,
    rank: u32,
    allocation: usize,
    span_offset: u64,
    buffer: &Bound<'_, PyAny>,
    expected_len: Option<usize>,
) -> PyResult<usize> {
    let py_buf = PyBuffer::<u8>::get(buffer)?;
    if py_buf.readonly() {
        return Err(PyValueError::new_err(
            "destination buffer must be writable",
        ));
    }
    if !py_buf.is_c_contiguous() || py_buf.item_size() != 1 {
        return Err(PyValueError::new_err(
            "destination buffer must be a contiguous byte buffer",
        ));
    }
    let total = py_buf.len_bytes();
    if let Some(expected) = expected_len
        && total != expected
    {
        return Err(PyValueError::new_err(format!(
            "destination buffer length {total} does not match view nbytes {expected}"
        )));
    }
    let plan = inner
        .prepare_span_plan(rank, allocation, span_offset, total as u64)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    if total == 0 {
        return Ok(0);
    }
    let mut chunk = vec![0u8; total.min(BUFFER_COPY_CHUNK)];
    let mut done = 0usize;
    while done < total {
        let count = (total - done).min(chunk.len());
        let chunk_offset = span_offset
            .checked_add(done as u64)
            .ok_or_else(|| PyValueError::new_err("read span offset overflow"))?;
        py.detach(|| plan.read_chunk_into(chunk_offset, &mut chunk[..count]))
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let dst_cells = py_buf.as_mut_slice(py).ok_or_else(|| {
            PyValueError::new_err("destination buffer must be a contiguous writable byte buffer")
        })?;
        for (cell, &byte) in dst_cells[done..done + count].iter().zip(&chunk[..count]) {
            cell.set(byte);
        }
        done += count;
    }
    Ok(total)
}

#[pymethods]
impl NativePreparedCore {
    fn metadata(&self) -> PyResult<String> {
        let inner = self.active()?;
        let value = inner
            .metadata_json()
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        serde_json::to_string(&value)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    fn read_view<'py>(&self, py: Python<'py>, rank: u32, name: String) -> PyResult<Bound<'py, PyBytes>> {
        let inner = self.active()?;
        let bytes = py
            .detach(|| -> Result<Vec<u8>> {
                let (_, view_entry) = inner.view_entry(rank, &name)?;
                let len = usize::try_from(view_entry.view.nbytes)
                    .map_err(|_| invalid("prepared weight view exceeds host memory size"))?;
                let mut buffer = vec![0u8; len];
                inner.read_view_into(rank, &name, &mut buffer)?;
                Ok(buffer)
            })
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(PyBytes::new(py, &bytes))
    }

    fn read_view_into(
        &self,
        py: Python<'_>,
        rank: u32,
        name: String,
        buffer: &Bound<'_, PyAny>,
    ) -> PyResult<usize> {
        let inner = self.active()?;
        let (_, view_entry) = inner
            .view_entry(rank, &name)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let expected = usize::try_from(view_entry.view.nbytes)
            .map_err(|_| PyValueError::new_err("prepared weight view exceeds host memory size"))?;
        write_span_to_py_buffer(
            py,
            inner,
            rank,
            view_entry.view.allocation as usize,
            view_entry.view.offset,
            buffer,
            Some(expected),
        )
    }

    fn read_allocation_span<'py>(
        &self,
        py: Python<'py>,
        rank: u32,
        allocation: usize,
        offset: u64,
        nbytes: usize,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let inner = self.active()?;
        let bytes = py
            .detach(|| -> Result<Vec<u8>> {
                let mut buffer = vec![0u8; nbytes];
                inner.read_allocation_span_into(rank, allocation, offset, &mut buffer)?;
                Ok(buffer)
            })
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(PyBytes::new(py, &bytes))
    }

    fn read_allocation_span_into(
        &self,
        py: Python<'_>,
        rank: u32,
        allocation: usize,
        offset: u64,
        buffer: &Bound<'_, PyAny>,
    ) -> PyResult<usize> {
        let inner = self.active()?;
        write_span_to_py_buffer(py, inner, rank, allocation, offset, buffer, None)
    }

    fn read_asset<'py>(&self, py: Python<'py>, name: String) -> PyResult<Bound<'py, PyBytes>> {
        let inner = self.active()?;
        let bytes = py
            .detach(|| inner.read_asset(&name))
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(PyBytes::new(py, &bytes))
    }

    fn validate_preparation(
        &self,
        manifest: &str,
        world_size: usize,
        architecture: Vec<i32>,
    ) -> PyResult<()> {
        let inner = self.active()?;
        inner
            .validate_preparation(manifest, world_size, &architecture)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    fn close(&mut self) {
        self.inner = None;
    }
}

#[pyfunction]
#[pyo3(signature = (source, profiles, *, cache=None, deployment=None, tensor_parallel=None, rank=None, verify_payloads=true, allow_initial_state=false, load_payloads=true, load_ranks=true, expected_envelope_digest=None))]
#[allow(clippy::too_many_arguments)]
fn export_open_prepared_core(
    py: Python<'_>,
    source: String,
    profiles: String,
    cache: Option<String>,
    deployment: Option<String>,
    tensor_parallel: Option<u32>,
    rank: Option<u32>,
    verify_payloads: bool,
    allow_initial_state: bool,
    load_payloads: bool,
    load_ranks: bool,
    expected_envelope_digest: Option<String>,
) -> PyResult<NativePreparedCore> {
    let inner = py
        .detach(|| {
            PreparedCoreInner::open_with_identity(
                &source,
                &profiles,
                cache.as_deref().map(Path::new),
                deployment.as_deref(),
                tensor_parallel,
                rank,
                verify_payloads,
                allow_initial_state,
                load_payloads,
                load_ranks,
                expected_envelope_digest.as_deref(),
            )
        })
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(NativePreparedCore { inner: Some(inner) })
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<NativePreparedCore>()?;
    module.add_function(wrap_pyfunction!(export_open_prepared_core, module)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use helios_core::core::export as payload_export;
    use ring::signature::{Ed25519KeyPair, KeyPair as _};

    fn test_signer() -> (Ed25519KeyPair, String, [u8; 32]) {
        let seed = [0x42u8; 32];
        let key = Ed25519KeyPair::from_seed_unchecked(&seed).unwrap();
        let pub_bytes: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let profiles = serde_json::json!([{
            "name": "Test Publisher",
            "namespace": "test-org",
            "public_key": pub_bytes.to_vec(),
            "development": false,
        }])
        .to_string();
        (key, profiles, pub_bytes)
    }

    fn write_test_core(
        dir: &Path,
        key: &Ed25519KeyPair,
        pub_bytes: [u8; 32],
        deployments: Vec<(pwire::DeploymentBody, Vec<(pwire::RankBody, Vec<(pwire::PayloadRole, String, Vec<u8>)>)>)>,
        frontend_assets: Vec<(&str, Vec<u8>)>,
    ) {
        let scratch = tempfile::tempdir().unwrap();
        let mut file_counter = 0usize;
        let mut pin_bytes = |bytes: &[u8]| -> (PayloadId, payload_export::PayloadSource) {
            let path = scratch.path().join(format!("blob-{file_counter}.bin"));
            file_counter += 1;
            std::fs::write(&path, bytes).unwrap();
            let id = PayloadId::of(bytes);
            let source = payload_export::pin_file(&path, bytes.len() as u64).unwrap().into();
            (id, source)
        };

        let mut core_payloads = Vec::new();
        let mut core_assets = Vec::new();
        let mut seen_core = BTreeSet::new();
        for (name, bytes) in frontend_assets {
            let (id, source) = pin_bytes(&bytes);
            let nbytes = bytes.len() as u64;
            if seen_core.insert(id) {
                core_payloads.push(payload_export::PublishPayload {
                    role: pwire::PayloadRole::Frontend,
                    relative: String::new(),
                    source,
                    id,
                    tensor: Some(format!("frontend.{name}")),
                });
            }
            core_assets.push(pwire::FrontendAsset {
                name: name.to_string(),
                payload: Some(pwire::PayloadUse {
                    slice: Some(pwire::PayloadSlice {
                        payload_id: id.as_bytes().to_vec(),
                        offset: 0,
                        nbytes,
                    }),
                    role: pwire::PayloadRole::Frontend as i32,
                }),
                sha256: id.as_bytes().to_vec(),
            });
        }

        let graph_path = scratch.path().join("graph.bin");
        std::fs::write(&graph_path, b"dummy-graph").unwrap();

        let mut publish_deployments = Vec::new();
        for (dep_body, rank_specs) in deployments {
            let mut publish_ranks = Vec::new();
            for (mut rank_body, rank_blobs) in rank_specs {
                if rank_body.graphs.is_empty() {
                    rank_body.graphs.push(pwire::Graph {
                        name: "decode".into(),
                        flags: 0,
                        resource: 0,
                        node_count: 1,
                        edge_count: 0,
                        functions: vec![],
                        min_compute_sms: 0,
                        max_cluster_size: 0,
                    });
                }
                let mut rank_payloads = Vec::new();
                for (role, relative, bytes) in rank_blobs {
                    let (id, source) = pin_bytes(&bytes);
                    rank_payloads.push(payload_export::PublishPayload {
                        role,
                        relative,
                        source,
                        id,
                        tensor: None,
                    });
                }
                publish_ranks.push(payload_export::PublishRank {
                    body: rank_body,
                    payloads: rank_payloads,
                    resources: vec![payload_export::PublishResource {
                        kind: pwire::ExecutableKind::Graph,
                        path: graph_path.clone(),
                        nbytes: 11,
                    }],
                });
            }
            publish_deployments.push(payload_export::PublishDeployment {
                body: dep_body,
                payloads: vec![],
                ranks: publish_ranks,
            });
        }

        let core_id = [0x11u8; 32];
        let request = payload_export::PublishRequest {
            core: pwire::CoreBody {
                format_version: 2,
                core_id: core_id.to_vec(),
                model_identity: "test-org/toy-model".into(),
                hardware_identity: "NVIDIA RTX".into(),
                publisher: Some(pwire::PublisherMetadata {
                    namespace: "test-org".into(),
                    official_source: "https://huggingface.co/test-org/toy-model".into(),
                    development: false,
                    license_name: "Apache-2.0".into(),
                    license_link: "https://apache.org/licenses/LICENSE-2.0".into(),
                    ranks: 1,
                }),
                frontend: Some(rwire::FrontendSettings::default()),
                sampling_defaults: Some(rwire::DefaultSamplingParameters {
                    temperature: Some(1.0),
                    top_p: Some(1.0),
                    top_k: Some(0),
                    seed: Some(0),
                    min_p: Some(0.0),
                    repetition_penalty: Some(1.0),
                    presence_penalty: Some(0.0),
                    frequency_penalty: Some(0.0),
                    ranges: None,
                }),
                payloads: vec![],
                assets: core_assets,
                deployments: vec![],
            },
            payloads: core_payloads,
            deployments: publish_deployments,
            core_id,
            public_key: pub_bytes,
            accepted: "test-org".into(),
            no_weights: false,
        };
        std::fs::create_dir_all(dir).unwrap();
        payload_export::publish(&request, key, payload_export::Destination::Directory(dir)).unwrap();
    }

    fn base_preparation_manifest(max_concurrency: u64, online_mxfp8: bool) -> rwire::PreparationManifest {
        rwire::PreparationManifest {
            version: 1,
            recipe: "toy-recipe".into(),
            source_identity: "rev-001".into(),
            checkpoint_repository: "test-org/toy-model".into(),
            checkpoint_revision: "deadbeef".into(),
            local_checkpoint: false,
            reproduction_args: vec![
                "ignition".into(),
                "export".into(),
                "test-org/toy-model@deadbeef".into(),
            ],
            parameters: vec![
                rwire::PreparationParameter {
                    key: "max_concurrency".into(),
                    scope: rwire::PreparationParameterScope::Deployment as i32,
                    value: Some(rwire::PreparationValue {
                        value: Some(rwire::preparation_value::Value::UintValue(max_concurrency)),
                    }),
                },
                rwire::PreparationParameter {
                    key: "online_mxfp8".into(),
                    scope: rwire::PreparationParameterScope::TargetWeight as i32,
                    value: Some(rwire::PreparationValue {
                        value: Some(rwire::preparation_value::Value::BoolValue(online_mxfp8)),
                    }),
                },
            ],
        }
    }

    fn base_deployment(id: &str, tp: u32, prep: rwire::PreparationManifest) -> pwire::DeploymentBody {
        pwire::DeploymentBody {
            deployment_id: id.into(),
            architecture: vec![12, 0],
            rank_architectures: vec![],
            tensor_parallel: tp,
            contract: Some(rwire::ServingContract {
                model_id: "test-org/toy-model".into(),
                identity: "toy".into(),
                model_contract: Some(rwire::ModelContract::default()),
                max_sequence_tokens: 4096,
                prefill_chunk_size: 512,
                pages: 32,
                state_rows: 16,
                snapshots: 8,
                page_tokens: 64,
                max_active: Some(4),
                served_names: vec!["toy-model".into()],
                ..Default::default()
            }),
            cluster: None,
            #[allow(deprecated)]
            rebuild: None,
            engram: None,
            payloads: vec![],
            ranks: vec![],
            preparation: Some(prep),
        }
    }

    #[test]
    fn opens_verifies_and_reads_plain_strided_zero_elided_and_compressed_views() {
        let tmp = tempfile::tempdir().unwrap();
        let core_dir = tmp.path().join("core");
        let (key, profiles, pub_bytes) = test_signer();

        // Allocation 0 (512 bytes):
        // - [0..16): 4 float32 values (plain Initializer, Weights)
        // - [16..32): zero-elided gap (no initializer -> must read as zeros)
        // - [64..128): populated by 2D StridedInitializer (4 records * 16 bytes, picking 8 bytes per record at dst stride 16)
        // - [128..160): tuned weight view (TunedWeights)
        let mut plain_bytes = Vec::new();
        for v in [1.5f32, -2.25f32, 3.0f32, 4.75f32] {
            plain_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let plain_id = PayloadId::of(&plain_bytes);

        let mut strided_src = Vec::new();
        for rec in 0u32..4 {
            // 4 bytes padding + 8 bytes payload (two u32) + 4 bytes trailing
            strided_src.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
            strided_src.extend_from_slice(&(100 + rec * 2).to_le_bytes());
            strided_src.extend_from_slice(&(101 + rec * 2).to_le_bytes());
            strided_src.extend_from_slice(&0xAAAA_AAAAu32.to_le_bytes());
        }
        let strided_id = PayloadId::of(&strided_src);

        let tuned_bytes: Vec<u8> = (0u8..32).map(|i| i.wrapping_mul(3).wrapping_add(1)).collect();
        let tuned_id = PayloadId::of(&tuned_bytes);

        let mut rank = pwire::RankBody {
            rank: 0,
            deployment_id: "dep-0".into(),
            context: Some(rwire::Context::default()),
            allocations: vec![pwire::Allocation {
                name: "weights-0".into(),
                nbytes: 512,
                alignment: 256,
                address: Some(0x0800_0000_0000),
                memory: rwire::Memory::Device as i32,
                sizing: None,
                relocations: vec![],
            }],
            initializers: vec![
                pwire::Initializer {
                    allocation: "weights-0".into(),
                    destination_offset: 0,
                    source: Some(pwire::PayloadUse {
                        slice: Some(pwire::PayloadSlice {
                            payload_id: plain_id.as_bytes().to_vec(),
                            offset: 0,
                            nbytes: plain_bytes.len() as u64,
                        }),
                        role: pwire::PayloadRole::Weights as i32,
                    }),
                },
                pwire::Initializer {
                    allocation: "weights-0".into(),
                    destination_offset: 128,
                    source: Some(pwire::PayloadUse {
                        slice: Some(pwire::PayloadSlice {
                            payload_id: tuned_id.as_bytes().to_vec(),
                            offset: 0,
                            nbytes: tuned_bytes.len() as u64,
                        }),
                        role: pwire::PayloadRole::TunedWeights as i32,
                    }),
                },
            ],
            strided_initializers: vec![pwire::StridedInitializer {
                source: Some(pwire::PayloadUse {
                    slice: Some(pwire::PayloadSlice {
                        payload_id: strided_id.as_bytes().to_vec(),
                        offset: 0,
                        nbytes: strided_src.len() as u64,
                    }),
                    role: pwire::PayloadRole::Weights as i32,
                }),
                record_stride: 16,
                record_count: 4,
                fields: vec![pwire::StridedField {
                    allocation: "weights-0".into(),
                    destination_offset: 64,
                    destination_stride: 16,
                    source_offset: 4,
                    nbytes: 8,
                    inner_count: 1,
                    inner_source_stride: 0,
                    inner_destination_stride: 0,
                }],
            }],
            payloads: vec![
                pwire::PayloadDescriptor {
                    id: plain_id.as_bytes().to_vec(),
                    nbytes: plain_bytes.len() as u64,
                },
                pwire::PayloadDescriptor {
                    id: strided_id.as_bytes().to_vec(),
                    nbytes: strided_src.len() as u64,
                },
                pwire::PayloadDescriptor {
                    id: tuned_id.as_bytes().to_vec(),
                    nbytes: tuned_bytes.len() as u64,
                },
            ],
            prepared_weights: Some(pwire::PreparedWeightCatalog {
                version: 1,
                views: vec![
                    pwire::PreparedWeightView {
                        name: "weights.plain".into(),
                        group: "misc".into(),
                        dtype: "float32".into(),
                        element_bytes: 4,
                        shape: vec![2, 2],
                        stride: vec![2, 1],
                        layout_type: "toy.Container".into(),
                        allocation: 0,
                        offset: 0,
                        nbytes: 16,
                        packing: Some(pwire::PackingParameters {
                            format: "plain".into(),
                            ..Default::default()
                        }),
                        sources: vec![pwire::WeightSource {
                            tensor: "model.plain.weight".into(),
                            ranges: vec![
                                pwire::TensorRange { begin: 0, end: 2 },
                                pwire::TensorRange { begin: 0, end: 2 },
                            ],
                            concatenation_axis: 0,
                            pieces: vec![],
                            piece_encoding: String::new(),
                        }],
                        padding: vec![],
                        statistics_domain: "tensor".into(),
                    },
                    pwire::PreparedWeightView {
                        name: "weights.zero".into(),
                        group: "misc".into(),
                        dtype: "float32".into(),
                        element_bytes: 4,
                        shape: vec![4],
                        stride: vec![1],
                        layout_type: String::new(),
                        allocation: 0,
                        offset: 16,
                        nbytes: 16,
                        packing: None,
                        sources: vec![],
                        padding: vec![],
                        statistics_domain: String::new(),
                    },
                    pwire::PreparedWeightView {
                        name: "weights.strided".into(),
                        group: "layer-000".into(),
                        dtype: "uint32".into(),
                        element_bytes: 4,
                        shape: vec![4, 2],
                        stride: vec![4, 1],
                        layout_type: String::new(),
                        allocation: 0,
                        offset: 64,
                        nbytes: 56, // (3 * 4 + 1 * 1 + 1) * 4 = 56 bytes
                        packing: None,
                        sources: vec![],
                        padding: vec![],
                        statistics_domain: String::new(),
                    },
                    pwire::PreparedWeightView {
                        name: "weights.tuned".into(),
                        group: "layer-000".into(),
                        dtype: "uint8".into(),
                        element_bytes: 1,
                        shape: vec![32],
                        stride: vec![1],
                        layout_type: String::new(),
                        allocation: 0,
                        offset: 128,
                        nbytes: 32,
                        packing: None,
                        sources: vec![],
                        padding: vec![],
                        statistics_domain: String::new(),
                    },
                ],
                unavailable: vec!["weights.dropped".into()],
            }),
            ..Default::default()
        };
        // Compact catalog into zstd frame so compressed decoding is exercised too.
        prepared_weights::compact(&mut rank).unwrap();

        let tokenizer_bytes = br#"{"version":"1.0"}"#.to_vec();
        write_test_core(
            &core_dir,
            &key,
            pub_bytes,
            vec![(
                base_deployment("dep-0", 1, base_preparation_manifest(4, true)),
                vec![(
                    rank,
                    vec![
                        (pwire::PayloadRole::Weights, "weights/plain.safetensors".into(), plain_bytes.clone()),
                        (pwire::PayloadRole::Weights, "weights/strided.safetensors".into(), strided_src),
                        (pwire::PayloadRole::TunedWeights, "weights/tuned.safetensors".into(), tuned_bytes.clone()),
                    ],
                )],
            )],
            vec![("tokenizer", tokenizer_bytes.clone())],
        );

        let opened = PreparedCoreInner::open(
            core_dir.to_str().unwrap(),
            &profiles,
            None,
            None,
            None,
            None,
            true,
            false,
            true,
            true,
        )
        .unwrap();

        let meta = opened.metadata_json().unwrap();
        assert_eq!(meta["deployment_id"], "dep-0");
        assert_eq!(meta["preparation"]["recipe"], "toy-recipe");
        assert_eq!(meta["ranks"][0]["views"][0]["storage_class"], "weights");
        assert_eq!(meta["ranks"][0]["views"][1]["storage_class"], "zero");
        assert_eq!(meta["ranks"][0]["views"][2]["storage_class"], "weights");
        assert_eq!(meta["ranks"][0]["views"][3]["storage_class"], "tuned_weights");
        assert_eq!(meta["ranks"][0]["unavailable"], json!(["weights.dropped"]));

        // Plain view bytes match exactly.
        let mut buf = vec![0xEEu8; 16];
        opened.read_view_into(0, "weights.plain", &mut buf).unwrap();
        assert_eq!(buf, plain_bytes);

        // Zero-elided view reads all zeros.
        let mut zbuf = vec![0xEEu8; 16];
        opened.read_view_into(0, "weights.zero", &mut zbuf).unwrap();
        assert_eq!(zbuf, vec![0u8; 16]);

        // Strided view reconstructs exact scattered rows + zero gaps between strides.
        let mut sbuf = vec![0xEEu8; 56];
        opened.read_view_into(0, "weights.strided", &mut sbuf).unwrap();
        for rec in 0u32..4 {
            let base = (rec * 16) as usize;
            assert_eq!(&sbuf[base..base + 4], &(100 + rec * 2).to_le_bytes());
            assert_eq!(&sbuf[base + 4..base + 8], &(101 + rec * 2).to_le_bytes());
            if rec < 3 {
                assert_eq!(&sbuf[base + 8..base + 16], &[0u8; 8]);
            }
        }

        // Tuned view reads exact bytes.
        let mut tbuf = vec![0u8; 32];
        opened.read_view_into(0, "weights.tuned", &mut tbuf).unwrap();
        assert_eq!(tbuf, tuned_bytes);

        // Unavailable view errors clearly.
        assert!(opened.read_view_into(0, "weights.dropped", &mut [0u8; 4]).is_err());

        // Frontend asset reads and verifies SHA-256.
        assert_eq!(opened.read_asset("tokenizer").unwrap(), tokenizer_bytes);

        // Preparation compatibility accepts different deployment-scoped max_concurrency,
        // rejects different target-weight online_mxfp8, TP size, or architecture.
        let compat = json!({
            "version": 1,
            "recipe": "toy-recipe",
            "source_identity": "rev-002",
            "checkpoint_repository": "test-org/toy-model",
            "checkpoint_revision": "deadbeef",
            "local_checkpoint": false,
            "reproduction_args": ["ignition", "export", "test-org/toy-model@deadbeef"],
            "parameters": [
                {"key": "max_concurrency", "scope": "PREPARATION_PARAMETER_SCOPE_DEPLOYMENT", "value": {"uint_value": 16}},
                {"key": "online_mxfp8", "scope": "PREPARATION_PARAMETER_SCOPE_TARGET_WEIGHT", "value": {"bool_value": true}}
            ]
        });
        opened
            .validate_preparation(&compat.to_string(), 1, &[12, 0])
            .unwrap();
        assert!(opened.validate_preparation(&compat.to_string(), 2, &[12, 0]).is_err());
        assert!(opened.validate_preparation(&compat.to_string(), 1, &[12, 1]).is_err());

        let incompat = json!({
            "version": 1,
            "recipe": "toy-recipe",
            "source_identity": "rev-002",
            "checkpoint_repository": "test-org/toy-model",
            "checkpoint_revision": "deadbeef",
            "local_checkpoint": false,
            "reproduction_args": ["ignition", "export", "test-org/toy-model@deadbeef"],
            "parameters": [
                {"key": "max_concurrency", "scope": "PREPARATION_PARAMETER_SCOPE_DEPLOYMENT", "value": {"uint_value": 16}},
                {"key": "online_mxfp8", "scope": "PREPARATION_PARAMETER_SCOPE_TARGET_WEIGHT", "value": {"bool_value": false}}
            ]
        });
        assert!(opened.validate_preparation(&incompat.to_string(), 1, &[12, 0]).is_err());
    }

    #[test]
    fn rejects_relocation_overlap_initial_state_overlap_and_bad_dtype_width() {
        let tmp = tempfile::tempdir().unwrap();
        let (key, profiles, pub_bytes) = test_signer();
        let bytes = vec![1u8; 64];
        let id = PayloadId::of(&bytes);

        let make_rank = |role: pwire::PayloadRole, dtype: &str, elem: u32, relocs: Vec<rwire::Relocation>| {
            pwire::RankBody {
                rank: 0,
                deployment_id: "dep-0".into(),
                context: Some(rwire::Context::default()),
                allocations: vec![pwire::Allocation {
                    name: "a0".into(),
                    nbytes: 64,
                    alignment: 64,
                    address: Some(0x0800_0000_0000),
                    memory: rwire::Memory::Device as i32,
                    sizing: None,
                    relocations: relocs,
                }],
                initializers: vec![pwire::Initializer {
                    allocation: "a0".into(),
                    destination_offset: 0,
                    source: Some(pwire::PayloadUse {
                        slice: Some(pwire::PayloadSlice {
                            payload_id: id.as_bytes().to_vec(),
                            offset: 0,
                            nbytes: 64,
                        }),
                        role: role as i32,
                    }),
                }],
                payloads: vec![pwire::PayloadDescriptor {
                    id: id.as_bytes().to_vec(),
                    nbytes: 64,
                }],
                prepared_weights: Some(pwire::PreparedWeightCatalog {
                    version: 1,
                    views: vec![pwire::PreparedWeightView {
                        name: "w".into(),
                        group: "misc".into(),
                        dtype: dtype.into(),
                        element_bytes: elem,
                        shape: vec![16],
                        stride: vec![1],
                        layout_type: String::new(),
                        allocation: 0,
                        offset: 0,
                        nbytes: 64,
                        packing: None,
                        sources: vec![],
                        padding: vec![],
                        statistics_domain: String::new(),
                    }],
                    unavailable: vec![],
                }),
                ..Default::default()
            }
        };

        // 1. Overlapping pointer relocation fails validation.
        let reloc_dir = tmp.path().join("reloc");
        let reloc = rwire::Relocation {
            offset: 8,
            target: Some(rwire::Reference {
                allocation: "a0".into(),
                offset: 0,
            }),
            kind: rwire::RelocationKind::Pointer as i32,
        };
        write_test_core(
            &reloc_dir,
            &key,
            pub_bytes,
            vec![(
                base_deployment("dep-0", 1, base_preparation_manifest(4, false)),
                vec![(
                    make_rank(pwire::PayloadRole::Weights, "float32", 4, vec![reloc]),
                    vec![(pwire::PayloadRole::Weights, "weights/w.safetensors".into(), bytes.clone())],
                )],
            )],
            vec![],
        );
        let err = PreparedCoreInner::open(
            reloc_dir.to_str().unwrap(),
            &profiles,
            None,
            None,
            None,
            None,
            true,
            false,
            true,
            true,
        )
        .err()
        .expect("relocation overlap must be rejected");
        assert!(err.to_string().contains("relocation"), "unexpected error: {err}");

        // 2. InitialState overlap fails by default, succeeds only when allow_initial_state=true.
        let state_dir = tmp.path().join("state");
        write_test_core(
            &state_dir,
            &key,
            pub_bytes,
            vec![(
                base_deployment("dep-0", 1, base_preparation_manifest(4, false)),
                vec![(
                    make_rank(pwire::PayloadRole::InitialState, "float32", 4, vec![]),
                    vec![(pwire::PayloadRole::InitialState, "state/s.safetensors".into(), bytes.clone())],
                )],
            )],
            vec![],
        );
        assert!(
            PreparedCoreInner::open(
                state_dir.to_str().unwrap(),
                &profiles,
                None,
                None,
                None,
                None,
                true,
                false,
                true,
                true,
            )
            .is_err()
        );
        let allowed = PreparedCoreInner::open(
            state_dir.to_str().unwrap(),
            &profiles,
            None,
            None,
            None,
            None,
            true,
            true,
            true,
            true,
        )
        .unwrap();
        assert_eq!(allowed.metadata_json().unwrap()["ranks"][0]["views"][0]["storage_class"], "initial_state");

        // 3. Mismatched element_bytes vs dtype width fails validation.
        let dtype_dir = tmp.path().join("bad-dtype");
        write_test_core(
            &dtype_dir,
            &key,
            pub_bytes,
            vec![(
                base_deployment("dep-0", 1, base_preparation_manifest(4, false)),
                vec![(
                    make_rank(pwire::PayloadRole::Weights, "bfloat16", 4, vec![]),
                    vec![(pwire::PayloadRole::Weights, "weights/w.safetensors".into(), bytes)],
                )],
            )],
            vec![],
        );
        let err = PreparedCoreInner::open(
            dtype_dir.to_str().unwrap(),
            &profiles,
            None,
            None,
            None,
            None,
            true,
            false,
            true,
            true,
        )
        .err()
        .expect("dtype width mismatch must be rejected");
        assert!(err.to_string().contains("disagrees with dtype"), "unexpected error: {err}");
    }

    #[test]
    fn rejects_tampered_payload_digest_and_selects_multi_deployment() {
        let tmp = tempfile::tempdir().unwrap();
        let (key, profiles, pub_bytes) = test_signer();
        let bytes0 = vec![0x11u8; 32];
        let bytes1 = vec![0x22u8; 32];
        let id0 = PayloadId::of(&bytes0);
        let id1 = PayloadId::of(&bytes1);

        let make_simple_rank = |dep_id: &str, rank_idx: u32, id: PayloadId, nbytes: u64| {
            pwire::RankBody {
                rank: rank_idx,
                deployment_id: dep_id.into(),
                context: Some(rwire::Context::default()),
                allocations: vec![pwire::Allocation {
                    name: "a0".into(),
                    nbytes,
                    alignment: 64,
                    address: Some(0x0800_0000_0000),
                    memory: rwire::Memory::Device as i32,
                    sizing: None,
                    relocations: vec![],
                }],
                initializers: vec![pwire::Initializer {
                    allocation: "a0".into(),
                    destination_offset: 0,
                    source: Some(pwire::PayloadUse {
                        slice: Some(pwire::PayloadSlice {
                            payload_id: id.as_bytes().to_vec(),
                            offset: 0,
                            nbytes,
                        }),
                        role: pwire::PayloadRole::Weights as i32,
                    }),
                }],
                payloads: vec![pwire::PayloadDescriptor {
                    id: id.as_bytes().to_vec(),
                    nbytes,
                }],
                prepared_weights: Some(pwire::PreparedWeightCatalog {
                    version: 1,
                    views: vec![pwire::PreparedWeightView {
                        name: "w".into(),
                        group: "misc".into(),
                        dtype: "uint8".into(),
                        element_bytes: 1,
                        shape: vec![nbytes],
                        stride: vec![1],
                        layout_type: String::new(),
                        allocation: 0,
                        offset: 0,
                        nbytes,
                        packing: None,
                        sources: vec![],
                        padding: vec![],
                        statistics_domain: String::new(),
                    }],
                    unavailable: vec![],
                }),
                ..Default::default()
            }
        };

        let multi_dir = tmp.path().join("multi");
        write_test_core(
            &multi_dir,
            &key,
            pub_bytes,
            vec![
                (
                    base_deployment("sm120-tp1", 1, base_preparation_manifest(4, false)),
                    vec![(
                        make_simple_rank("sm120-tp1", 0, id0, 32),
                        vec![(pwire::PayloadRole::Weights, "weights/tp1.safetensors".into(), bytes0.clone())],
                    )],
                ),
                (
                    base_deployment("sm120-tp2", 2, base_preparation_manifest(8, false)),
                    vec![
                        (
                            make_simple_rank("sm120-tp2", 0, id0, 32),
                            vec![(pwire::PayloadRole::Weights, "weights/tp2-r0.safetensors".into(), bytes0.clone())],
                        ),
                        (
                            make_simple_rank("sm120-tp2", 1, id1, 32),
                            vec![(pwire::PayloadRole::Weights, "weights/tp2-r1.safetensors".into(), bytes1.clone())],
                        ),
                    ],
                ),
            ],
            vec![],
        );

        // Omitting deployment and TP on a multi-deployment core fails with available options.
        assert!(
            PreparedCoreInner::open(
                multi_dir.to_str().unwrap(),
                &profiles,
                None,
                None,
                None,
                None,
                true,
                false,
                true,
                true,
            )
            .is_err()
        );

        // Selecting by --tensor-parallel 2 succeeds and loads both ranks.
        let tp2 = PreparedCoreInner::open(
            multi_dir.to_str().unwrap(),
            &profiles,
            None,
            None,
            Some(2),
            None,
            true,
            false,
            true,
            true,
        )
        .unwrap();
        assert_eq!(tp2.deployment.deployment_id, "sm120-tp2");
        let mut r1 = vec![0u8; 32];
        tp2.read_view_into(1, "w", &mut r1).unwrap();
        assert_eq!(r1, bytes1);

        // Conflicting --deployment and --tensor-parallel fails.
        assert!(
            PreparedCoreInner::open(
                multi_dir.to_str().unwrap(),
                &profiles,
                None,
                Some("sm120-tp1"),
                Some(2),
                None,
                true,
                false,
                true,
                true,
            )
            .is_err()
        );

        // Tampering with a companion weight file's last byte must fail SHA-256 verification.
        let weight_file = multi_dir.join("weights/tp1.safetensors");
        let mut raw = std::fs::read(&weight_file).unwrap();
        let last = raw.last_mut().unwrap();
        *last ^= 0xFF;
        std::fs::write(&weight_file, &raw).unwrap();
        assert!(
            PreparedCoreInner::open(
                multi_dir.to_str().unwrap(),
                &profiles,
                None,
                Some("sm120-tp1"),
                None,
                None,
                true,
                false,
                true,
                true,
            )
            .is_err()
        );
    }

    #[test]
    fn strided_view_ignores_initial_state_in_unoccupied_holes() {
        let tmp = tempfile::tempdir().unwrap();
        let core_dir = tmp.path().join("strided-holes");
        let (key, profiles, pub_bytes) = test_signer();

        // Non-contiguous view: shape [2, 2], stride [4, 1], float32 (element_bytes=4):
        // - Row 0 occupied: [0..8)   (Weights)
        // - Hole (unoccupied): [8..16) (InitialState - must be ignored & read as zeros)
        // - Row 1 occupied: [16..24) (Weights)
        let row0: Vec<u8> = [1.0f32, 2.0f32].iter().flat_map(|v| v.to_le_bytes()).collect();
        let hole: Vec<u8> = vec![0xEEu8; 8];
        let row1: Vec<u8> = [3.0f32, 4.0f32].iter().flat_map(|v| v.to_le_bytes()).collect();
        let id_row0 = PayloadId::of(&row0);
        let id_hole = PayloadId::of(&hole);
        let id_row1 = PayloadId::of(&row1);

        let rank = pwire::RankBody {
            rank: 0,
            deployment_id: "dep-0".into(),
            context: Some(rwire::Context::default()),
            allocations: vec![pwire::Allocation {
                name: "a0".into(),
                nbytes: 32,
                alignment: 32,
                address: Some(0x0800_0000_0000),
                memory: rwire::Memory::Device as i32,
                sizing: None,
                relocations: vec![],
            }],
            initializers: vec![
                pwire::Initializer {
                    allocation: "a0".into(),
                    destination_offset: 0,
                    source: Some(pwire::PayloadUse {
                        slice: Some(pwire::PayloadSlice {
                            payload_id: id_row0.as_bytes().to_vec(),
                            offset: 0,
                            nbytes: 8,
                        }),
                        role: pwire::PayloadRole::Weights as i32,
                    }),
                },
                pwire::Initializer {
                    allocation: "a0".into(),
                    destination_offset: 8,
                    source: Some(pwire::PayloadUse {
                        slice: Some(pwire::PayloadSlice {
                            payload_id: id_hole.as_bytes().to_vec(),
                            offset: 0,
                            nbytes: 8,
                        }),
                        role: pwire::PayloadRole::InitialState as i32,
                    }),
                },
                pwire::Initializer {
                    allocation: "a0".into(),
                    destination_offset: 16,
                    source: Some(pwire::PayloadUse {
                        slice: Some(pwire::PayloadSlice {
                            payload_id: id_row1.as_bytes().to_vec(),
                            offset: 0,
                            nbytes: 8,
                        }),
                        role: pwire::PayloadRole::Weights as i32,
                    }),
                },
            ],
            payloads: vec![
                pwire::PayloadDescriptor { id: id_row0.as_bytes().to_vec(), nbytes: 8 },
                pwire::PayloadDescriptor { id: id_hole.as_bytes().to_vec(), nbytes: 8 },
                pwire::PayloadDescriptor { id: id_row1.as_bytes().to_vec(), nbytes: 8 },
            ],
            prepared_weights: Some(pwire::PreparedWeightCatalog {
                version: 1,
                views: vec![pwire::PreparedWeightView {
                    name: "strided".into(),
                    group: "misc".into(),
                    dtype: "float32".into(),
                    element_bytes: 4,
                    shape: vec![2, 2],
                    stride: vec![4, 1],
                    layout_type: String::new(),
                    allocation: 0,
                    offset: 0,
                    nbytes: 24,
                    packing: None,
                    sources: vec![],
                    padding: vec![],
                    statistics_domain: String::new(),
                }],
                unavailable: vec![],
            }),
            ..Default::default()
        };

        write_test_core(
            &core_dir,
            &key,
            pub_bytes,
            vec![(
                base_deployment("dep-0", 1, base_preparation_manifest(4, false)),
                vec![(
                    rank,
                    vec![
                        (pwire::PayloadRole::Weights, "weights/r0.safetensors".into(), row0.clone()),
                        (pwire::PayloadRole::InitialState, "state/hole.safetensors".into(), hole),
                        (pwire::PayloadRole::Weights, "weights/r1.safetensors".into(), row1.clone()),
                    ],
                )],
            )],
            vec![],
        );

        let opened = PreparedCoreInner::open(
            core_dir.to_str().unwrap(),
            &profiles,
            None,
            None,
            None,
            None,
            true,
            false,
            true,
            true,
        )
        .unwrap();
        let mut buf = vec![0xAAu8; 24];
        opened.read_view_into(0, "strided", &mut buf).unwrap();
        assert_eq!(&buf[0..8], row0.as_slice());
        assert_eq!(&buf[8..16], &[0u8; 8]);
        assert_eq!(&buf[16..24], row1.as_slice());
    }

    #[test]
    fn supports_zero_tensor_parallel_metadata_only_and_span_safety_checks() {
        let tmp = tempfile::tempdir().unwrap();
        let core_dir = tmp.path().join("legacy-tp0");
        let (key, profiles, pub_bytes) = test_signer();

        let bytes = vec![0x5Au8; 32];
        let id = PayloadId::of(&bytes);

        let rank = pwire::RankBody {
            rank: 0,
            deployment_id: "dep-tp0".into(),
            context: Some(rwire::Context::default()),
            allocations: vec![
                pwire::Allocation {
                    name: "fixed".into(),
                    nbytes: 32,
                    alignment: 32,
                    address: Some(0x0800_0000_0000),
                    memory: rwire::Memory::Device as i32,
                    sizing: None,
                    relocations: vec![],
                },
                pwire::Allocation {
                    name: "sized".into(),
                    nbytes: 0,
                    alignment: 64,
                    address: Some(0x0800_0001_0000),
                    memory: rwire::Memory::Device as i32,
                    sizing: Some(rwire::Sizing {
                        capacity: rwire::Capacity::KvPages as i32,
                        unit_bytes: 64,
                        minimum: 1,
                        maximum: 4,
                        pin_in_device: false,
                    }),
                    relocations: vec![],
                },
                pwire::Allocation {
                    name: "peer".into(),
                    nbytes: 64,
                    alignment: 64,
                    address: Some(0x0800_0002_0000),
                    memory: rwire::Memory::Peer as i32,
                    sizing: None,
                    relocations: vec![],
                },
            ],
            initializers: vec![pwire::Initializer {
                allocation: "fixed".into(),
                destination_offset: 0,
                source: Some(pwire::PayloadUse {
                    slice: Some(pwire::PayloadSlice {
                        payload_id: id.as_bytes().to_vec(),
                        offset: 0,
                        nbytes: 32,
                    }),
                    role: pwire::PayloadRole::Weights as i32,
                }),
            }],
            payloads: vec![pwire::PayloadDescriptor {
                id: id.as_bytes().to_vec(),
                nbytes: 32,
            }],
            prepared_weights: Some(pwire::PreparedWeightCatalog {
                version: 1,
                views: vec![pwire::PreparedWeightView {
                    name: "w".into(),
                    group: "misc".into(),
                    dtype: "uint8".into(),
                    element_bytes: 1,
                    shape: vec![32],
                    stride: vec![1],
                    layout_type: String::new(),
                    allocation: 0,
                    offset: 0,
                    nbytes: 32,
                    packing: None,
                    sources: vec![],
                    padding: vec![],
                    statistics_domain: String::new(),
                }],
                unavailable: vec![],
            }),
            ..Default::default()
        };

        // Deployment records tensor_parallel = 0 (legacy Protobuf default meaning ranks.len() == 1).
        write_test_core(
            &core_dir,
            &key,
            pub_bytes,
            vec![(
                base_deployment("dep-tp0", 0, base_preparation_manifest(4, false)),
                vec![(
                    rank,
                    vec![(
                        pwire::PayloadRole::Weights,
                        "weights/w.safetensors".into(),
                        bytes.clone(),
                    )],
                )],
            )],
            vec![],
        );

        // Selecting by --tensor-parallel 1 resolves effective_tensor_parallel == 1.
        let opened = PreparedCoreInner::open(
            core_dir.to_str().unwrap(),
            &profiles,
            None,
            None,
            Some(1),
            None,
            true,
            false,
            true,
            true,
        )
        .unwrap();
        assert_eq!(opened.metadata_json().unwrap()["tensor_parallel"], 1);

        let compat = json!({
            "version": 1,
            "recipe": "toy-recipe",
            "source_identity": "rev-002",
            "checkpoint_repository": "test-org/toy-model",
            "checkpoint_revision": "deadbeef",
            "local_checkpoint": false,
            "reproduction_args": ["ignition", "export", "test-org/toy-model@deadbeef"],
            "parameters": [
                {"key": "max_concurrency", "scope": "PREPARATION_PARAMETER_SCOPE_DEPLOYMENT", "value": {"uint_value": 8}},
                {"key": "online_mxfp8", "scope": "PREPARATION_PARAMETER_SCOPE_TARGET_WEIGHT", "value": {"bool_value": false}}
            ]
        });
        opened
            .validate_preparation(&compat.to_string(), 1, &[12, 0])
            .unwrap();

        // Zero-length span read succeeds on fixed allocation; runtime-sized and peer allocations fail.
        assert_eq!(
            opened.read_allocation_span_into(0, 0, 0, &mut []).unwrap(),
            0
        );
        assert!(
            opened
                .read_allocation_span_into(0, 1, 0, &mut [0u8; 8])
                .is_err()
        );
        assert!(
            opened
                .read_allocation_span_into(0, 2, 0, &mut [0u8; 8])
                .is_err()
        );

        // Deployment-only metadata open skips rank validation and rejects load_payloads=true.
        let meta_only = PreparedCoreInner::open(
            core_dir.to_str().unwrap(),
            &profiles,
            None,
            None,
            Some(1),
            None,
            false,
            false,
            false,
            false,
        )
        .unwrap();
        assert_eq!(meta_only.metadata_json().unwrap()["tensor_parallel"], 1);
        assert_eq!(meta_only.metadata_json().unwrap()["ranks"], json!([]));
        assert_eq!(meta_only.metadata_json().unwrap()["preparation"]["recipe"], "toy-recipe");

        assert!(
            PreparedCoreInner::open(
                core_dir.to_str().unwrap(),
                &profiles,
                None,
                None,
                Some(1),
                None,
                false,
                false,
                true,
                false,
            )
            .is_err()
        );
    }

    #[test]
    fn resolve_source_path_rejects_missing_explicit_paths_without_creating_cache() {
        let tmp = tempfile::tempdir().unwrap();
        let uncreated_cache = tmp.path().join("uncreated-core-cache");
        assert!(!uncreated_cache.exists());

        for missing in [
            tmp.path().join("missing-core").to_str().unwrap(),
            "./definitely-missing-core-path",
            "../definitely-missing-core-path",
            "missing-core.safetensors",
        ] {
            let err = resolve_source_path(missing, Some(&uncreated_cache))
                .err()
                .expect("missing explicit path must fail");
            assert!(
                err.to_string().contains("core path does not exist"),
                "unexpected error for {missing}: {err}"
            );
            assert!(
                !uncreated_cache.exists(),
                "resolve_source_path must not create cache directories for missing path {missing}"
            );
        }

        let err = resolve_source_path("org/nonexistent-model@v1", Some(&uncreated_cache))
            .err()
            .expect("missing cache directory must fail cleanly");
        assert!(
            err.to_string().contains("was not found on disk or in local model cache"),
            "unexpected error: {err}"
        );
        assert!(
            !uncreated_cache.exists(),
            "resolve_source_path must not create a missing cache directory on lookup"
        );
    }

    #[test]
    fn uncataloged_strided_initializers_do_not_break_view_reads() {
        let tmp = tempfile::tempdir().unwrap();
        let core_dir = tmp.path().join("uncataloged-strided");
        let (key, profiles, pub_bytes) = test_signer();

        // Cataloged view lives in allocation 0 [0..16).
        // Two uncataloged StridedInitializers exist on the same rank:
        //   1. Targeting allocation 1 (no cataloged views at all).
        //   2. Targeting allocation 0 [64..128) (disjoint from the cataloged view).
        // Neither payload is in `needed_payloads`; reading the cataloged view must not
        // eagerly resolve those unselected payloads.
        let view_bytes: Vec<u8> = (0u8..16).map(|i| i.wrapping_add(0x10)).collect();
        let view_id = PayloadId::of(&view_bytes);

        let uncat_other_alloc = vec![0xAAu8; 32];
        let uncat_other_id = PayloadId::of(&uncat_other_alloc);

        let uncat_same_alloc = vec![0xBBu8; 32];
        let uncat_same_id = PayloadId::of(&uncat_same_alloc);

        let rank = pwire::RankBody {
            rank: 0,
            deployment_id: "dep-0".into(),
            context: Some(rwire::Context::default()),
            allocations: vec![
                pwire::Allocation {
                    name: "a0".into(),
                    nbytes: 256,
                    alignment: 64,
                    address: Some(0x0800_0000_0000),
                    memory: rwire::Memory::Device as i32,
                    sizing: None,
                    relocations: vec![],
                },
                pwire::Allocation {
                    name: "a1-uncataloged".into(),
                    nbytes: 256,
                    alignment: 64,
                    address: Some(0x0800_0001_0000),
                    memory: rwire::Memory::Device as i32,
                    sizing: None,
                    relocations: vec![],
                },
            ],
            initializers: vec![pwire::Initializer {
                allocation: "a0".into(),
                destination_offset: 0,
                source: Some(pwire::PayloadUse {
                    slice: Some(pwire::PayloadSlice {
                        payload_id: view_id.as_bytes().to_vec(),
                        offset: 0,
                        nbytes: 16,
                    }),
                    role: pwire::PayloadRole::Weights as i32,
                }),
            }],
            strided_initializers: vec![
                pwire::StridedInitializer {
                    source: Some(pwire::PayloadUse {
                        slice: Some(pwire::PayloadSlice {
                            payload_id: uncat_other_id.as_bytes().to_vec(),
                            offset: 0,
                            nbytes: 32,
                        }),
                        role: pwire::PayloadRole::Weights as i32,
                    }),
                    record_stride: 16,
                    record_count: 2,
                    fields: vec![pwire::StridedField {
                        allocation: "a1-uncataloged".into(),
                        destination_offset: 0,
                        destination_stride: 16,
                        source_offset: 0,
                        nbytes: 8,
                        inner_count: 1,
                        inner_source_stride: 0,
                        inner_destination_stride: 0,
                    }],
                },
                pwire::StridedInitializer {
                    source: Some(pwire::PayloadUse {
                        slice: Some(pwire::PayloadSlice {
                            payload_id: uncat_same_id.as_bytes().to_vec(),
                            offset: 0,
                            nbytes: 32,
                        }),
                        role: pwire::PayloadRole::Weights as i32,
                    }),
                    record_stride: 16,
                    record_count: 2,
                    fields: vec![pwire::StridedField {
                        allocation: "a0".into(),
                        destination_offset: 64,
                        destination_stride: 16,
                        source_offset: 0,
                        nbytes: 8,
                        inner_count: 1,
                        inner_source_stride: 0,
                        inner_destination_stride: 0,
                    }],
                },
            ],
            payloads: vec![
                pwire::PayloadDescriptor {
                    id: view_id.as_bytes().to_vec(),
                    nbytes: 16,
                },
                pwire::PayloadDescriptor {
                    id: uncat_other_id.as_bytes().to_vec(),
                    nbytes: 32,
                },
                pwire::PayloadDescriptor {
                    id: uncat_same_id.as_bytes().to_vec(),
                    nbytes: 32,
                },
            ],
            prepared_weights: Some(pwire::PreparedWeightCatalog {
                version: 1,
                views: vec![pwire::PreparedWeightView {
                    name: "weights.cataloged".into(),
                    group: "misc".into(),
                    dtype: "uint8".into(),
                    element_bytes: 1,
                    shape: vec![16],
                    stride: vec![1],
                    layout_type: String::new(),
                    allocation: 0,
                    offset: 0,
                    nbytes: 16,
                    packing: None,
                    sources: vec![],
                    padding: vec![],
                    statistics_domain: String::new(),
                }],
                unavailable: vec!["weights.unavailable".into()],
            }),
            ..Default::default()
        };

        write_test_core(
            &core_dir,
            &key,
            pub_bytes,
            vec![(
                base_deployment("dep-0", 1, base_preparation_manifest(4, false)),
                vec![(
                    rank,
                    vec![
                        (
                            pwire::PayloadRole::Weights,
                            "weights/cataloged.safetensors".into(),
                            view_bytes.clone(),
                        ),
                        (
                            pwire::PayloadRole::Weights,
                            "weights/uncat-other.safetensors".into(),
                            uncat_other_alloc,
                        ),
                        (
                            pwire::PayloadRole::Weights,
                            "weights/uncat-same.safetensors".into(),
                            uncat_same_alloc,
                        ),
                    ],
                )],
            )],
            vec![],
        );

        let opened = PreparedCoreInner::open(
            core_dir.to_str().unwrap(),
            &profiles,
            None,
            None,
            None,
            None,
            true,
            false,
            true,
            true,
        )
        .unwrap();

        let mut buf = vec![0u8; 16];
        opened.read_view_into(0, "weights.cataloged", &mut buf).unwrap();
        assert_eq!(buf, view_bytes);

        // Multi-chunk reading via SpanReadPlan matches single-shot reads.
        let plan = opened.prepare_span_plan(0, 0, 0, 16).unwrap();
        let mut first_half = vec![0u8; 8];
        let mut second_half = vec![0u8; 8];
        plan.read_chunk_into(0, &mut first_half).unwrap();
        plan.read_chunk_into(8, &mut second_half).unwrap();
        assert_eq!(first_half, view_bytes[..8]);
        assert_eq!(second_half, view_bytes[8..]);
    }

    #[test]
    fn metadata_json_frontend_and_sampling_defaults_round_trip_through_serving_metadata() {
        let tmp = tempfile::tempdir().unwrap();
        let (key, profiles, pub_bytes) = test_signer();

        let cases = vec![
            (
                "vision-qwen-no-ranges",
                rwire::FrontendSettings {
                    tokenizer: Some(rwire::TokenizerSettings {
                        eos_token: Some("<|im_end|>".into()),
                        additional_special_tokens: Some(rwire::TokenList {
                            values: vec!["<|vision_start|>".into(), "<|vision_end|>".into()],
                        }),
                        ..Default::default()
                    }),
                    image: Some(rwire::ImageSettings {
                        profile: Some(rwire::image_settings::Profile::Qwen(
                            rwire::QwenImageSettings {
                                min_pixels: 3136,
                                max_pixels: 12845056,
                                position_side: 28,
                                image_token_id: 151655,
                                video_token_id: 151656,
                            },
                        )),
                    }),
                    eos_token_ids: vec![151645],
                    template_encoding: rwire::TemplateEncoding::TemplateText as i32,
                    prompt_encoder: rwire::PromptEncoder::PromptJinja as i32,
                    image_placeholder_token_id: Some(151655),
                    video: Some(rwire::VideoInputSettings {
                        temporal_patch_size: 2,
                        chunk_frames: 4,
                        fps: 2.0,
                        min_frames: 4,
                        max_frames: 64,
                        min_pixels: 3136,
                        max_pixels: 12845056,
                        framing: rwire::VideoFramingKind::TimestampedBracketedVideoFraming as i32,
                    }),
                },
                rwire::DefaultSamplingParameters {
                    seed: Some(0),
                    temperature: Some(0.7),
                    top_k: Some(20),
                    top_p: Some(0.8),
                    min_p: Some(0.0),
                    repetition_penalty: Some(1.0),
                    presence_penalty: Some(0.0),
                    frequency_penalty: Some(0.0),
                    ranges: None,
                },
                json!({
                    "tokenizer": {"path": "t.json", "sha256": "00"},
                    "chat_template": {"path": "c.jinja", "sha256": "11"},
                }),
            ),
            (
                "vision-deepseek-partial-ranges",
                rwire::FrontendSettings {
                    tokenizer: Some(rwire::TokenizerSettings {
                        eos_token: Some("<eos>".into()),
                        ..Default::default()
                    }),
                    image: Some(rwire::ImageSettings {
                        profile: Some(rwire::image_settings::Profile::Deepseek4(
                            rwire::Empty {},
                        )),
                    }),
                    eos_token_ids: vec![1],
                    template_encoding: rwire::TemplateEncoding::TemplateText as i32,
                    prompt_encoder: rwire::PromptEncoder::DeepseekV41 as i32,
                    image_placeholder_token_id: None,
                    video: None,
                },
                rwire::DefaultSamplingParameters {
                    seed: Some(42),
                    temperature: Some(1.0),
                    top_k: Some(-1),
                    top_p: Some(0.95),
                    min_p: Some(0.05),
                    repetition_penalty: Some(1.0),
                    presence_penalty: Some(0.0),
                    frequency_penalty: Some(0.0),
                    ranges: Some(rwire::SamplingRanges {
                        temperature: Some(rwire::SamplingFloatRange {
                            min: Some(0.1),
                            max: Some(2.0),
                        }),
                        top_k: Some(rwire::SamplingIntRange {
                            min: Some(-1),
                            max: Some(100),
                        }),
                        top_p: None,
                        min_p: None,
                        repetition_penalty: None,
                        presence_penalty: None,
                        frequency_penalty: None,
                    }),
                },
                json!({
                    "tokenizer": {"path": "t.json", "sha256": "00"},
                }),
            ),
        ];

        for (label, expected_frontend, expected_sampling, assets_json) in cases {
            let dir = tmp.path().join(label);
            let scratch = tempfile::tempdir().unwrap();
            let graph_path = scratch.path().join("graph.bin");
            std::fs::write(&graph_path, b"dummy-graph").unwrap();

            let bytes = vec![0x33u8; 16];
            let id = PayloadId::of(&bytes);
            let blob_path = scratch.path().join("w.bin");
            std::fs::write(&blob_path, &bytes).unwrap();
            let source = payload_export::pin_file(&blob_path, bytes.len() as u64)
                .unwrap()
                .into();

            let rank = pwire::RankBody {
                rank: 0,
                deployment_id: "dep-0".into(),
                context: Some(rwire::Context::default()),
                allocations: vec![pwire::Allocation {
                    name: "a0".into(),
                    nbytes: 16,
                    alignment: 16,
                    address: Some(0x0800_0000_0000),
                    memory: rwire::Memory::Device as i32,
                    sizing: None,
                    relocations: vec![],
                }],
                initializers: vec![pwire::Initializer {
                    allocation: "a0".into(),
                    destination_offset: 0,
                    source: Some(pwire::PayloadUse {
                        slice: Some(pwire::PayloadSlice {
                            payload_id: id.as_bytes().to_vec(),
                            offset: 0,
                            nbytes: 16,
                        }),
                        role: pwire::PayloadRole::Weights as i32,
                    }),
                }],
                graphs: vec![pwire::Graph {
                    name: "decode".into(),
                    flags: 0,
                    resource: 0,
                    node_count: 1,
                    edge_count: 0,
                    functions: vec![],
                    min_compute_sms: 0,
                    max_cluster_size: 0,
                }],
                payloads: vec![pwire::PayloadDescriptor {
                    id: id.as_bytes().to_vec(),
                    nbytes: 16,
                }],
                prepared_weights: Some(pwire::PreparedWeightCatalog {
                    version: 1,
                    views: vec![pwire::PreparedWeightView {
                        name: "w".into(),
                        group: "misc".into(),
                        dtype: "uint8".into(),
                        element_bytes: 1,
                        shape: vec![16],
                        stride: vec![1],
                        layout_type: String::new(),
                        allocation: 0,
                        offset: 0,
                        nbytes: 16,
                        packing: None,
                        sources: vec![],
                        padding: vec![],
                        statistics_domain: String::new(),
                    }],
                    unavailable: vec![],
                }),
                ..Default::default()
            };

            let core_id = [0x22u8; 32];
            let request = payload_export::PublishRequest {
                core: pwire::CoreBody {
                    format_version: 2,
                    core_id: core_id.to_vec(),
                    model_identity: "test-org/vision-model".into(),
                    hardware_identity: "NVIDIA RTX".into(),
                    publisher: Some(pwire::PublisherMetadata {
                        namespace: "test-org".into(),
                        official_source: "https://huggingface.co/test-org/vision-model".into(),
                        development: false,
                        license_name: "Apache-2.0".into(),
                        license_link: "https://apache.org/licenses/LICENSE-2.0".into(),
                        ranks: 1,
                    }),
                    frontend: Some(expected_frontend.clone()),
                    sampling_defaults: Some(expected_sampling),
                    payloads: vec![],
                    assets: vec![],
                    deployments: vec![],
                },
                payloads: vec![],
                deployments: vec![payload_export::PublishDeployment {
                    body: base_deployment("dep-0", 1, base_preparation_manifest(4, false)),
                    payloads: vec![],
                    ranks: vec![payload_export::PublishRank {
                        body: rank,
                        payloads: vec![payload_export::PublishPayload {
                            role: pwire::PayloadRole::Weights,
                            relative: "weights/w.safetensors".into(),
                            source,
                            id,
                            tensor: None,
                        }],
                        resources: vec![payload_export::PublishResource {
                            kind: pwire::ExecutableKind::Graph,
                            path: graph_path,
                            nbytes: 11,
                        }],
                    }],
                }],
                core_id,
                public_key: pub_bytes,
                accepted: "test-org".into(),
                no_weights: false,
            };
            std::fs::create_dir_all(&dir).unwrap();
            payload_export::publish(&request, &key, payload_export::Destination::Directory(&dir))
                .unwrap();

            let opened = PreparedCoreInner::open(
                dir.to_str().unwrap(),
                &profiles,
                None,
                None,
                None,
                None,
                true,
                false,
                true,
                true,
            )
            .unwrap();
            let meta = opened.metadata_json().unwrap();

            // Verify flattened Proto3 JSON shape for oneof ImageSettings.profile and omitted null ranges.
            assert!(
                meta["frontend"]["image"].get("profile").is_none(),
                "{label}: ImageSettings.profile must flatten oneof variant, got {}",
                meta["frontend"]
            );
            assert!(
                meta["sampling_defaults"]["seed"].is_u64(),
                "{label}: sampling_defaults.seed must be a JSON integer, got {}",
                meta["sampling_defaults"]
            );
            if expected_sampling.ranges.is_none() {
                assert!(
                    meta["sampling_defaults"].get("ranges").is_none(),
                    "{label}: absent ranges must be omitted, got {}",
                    meta["sampling_defaults"]
                );
            }

            // Round-trip directly through export_capture's serving_metadata validator.
            let server = json!({
                "model_id": "test-org/vision-model",
                "identity": "42",
                "served_names": ["vision-model"],
                "max_sequence_tokens": 4096,
                "prefill_chunk_size": 512,
                "pages": 32,
                "state_rows": 16,
                "snapshots": 8,
                "page_tokens": 64,
                "max_active": 4,
                "frontend": meta["frontend"],
                "sampling_defaults": meta["sampling_defaults"],
                "assets": assets_json,
            });
            let mut index = rwire::ModelIndex::default();
            crate::export::binding::serving_metadata(&mut index, &server)
                .unwrap_or_else(|e| panic!("{label}: serving_metadata rejected round-tripped metadata: {e}"));
            assert_eq!(index.frontend, Some(expected_frontend), "{label}: frontend round-trip mismatch");
            assert_eq!(index.sampling_defaults, Some(expected_sampling), "{label}: sampling_defaults round-trip mismatch");
        }
    }

    #[test]
    fn open_with_identity_rejects_replaced_core_with_same_metadata() {
        let tmp = tempfile::tempdir().unwrap();
        let core_dir = tmp.path().join("signed-core");
        let (key, profiles, pub_bytes) = test_signer();

        let make_rank = |payload: &[u8]| {
            let id = PayloadId::of(payload);
            let rank = pwire::RankBody {
                rank: 0,
                deployment_id: "dep-0".into(),
                context: Some(rwire::Context::default()),
                allocations: vec![pwire::Allocation {
                    name: "a0".into(),
                    nbytes: payload.len() as u64,
                    alignment: 16,
                    address: Some(0x0800_0000_0000),
                    memory: rwire::Memory::Device as i32,
                    sizing: None,
                    relocations: vec![],
                }],
                initializers: vec![pwire::Initializer {
                    allocation: "a0".into(),
                    destination_offset: 0,
                    source: Some(pwire::PayloadUse {
                        slice: Some(pwire::PayloadSlice {
                            payload_id: id.as_bytes().to_vec(),
                            offset: 0,
                            nbytes: payload.len() as u64,
                        }),
                        role: pwire::PayloadRole::Weights as i32,
                    }),
                }],
                prepared_weights: Some(pwire::PreparedWeightCatalog {
                    version: 1,
                    views: vec![pwire::PreparedWeightView {
                        name: "w".into(),
                        group: "g".into(),
                        dtype: "uint8".into(),
                        element_bytes: 1,
                        shape: vec![payload.len() as u64],
                        stride: vec![1],
                        layout_type: String::new(),
                        allocation: 0,
                        offset: 0,
                        nbytes: payload.len() as u64,
                        packing: None,
                        sources: vec![],
                        padding: vec![],
                        statistics_domain: String::new(),
                    }],
                    unavailable: vec![],
                }),
                ..Default::default()
            };
            (
                rank,
                vec![(
                    pwire::PayloadRole::Weights,
                    "weights/w.bin".into(),
                    payload.to_vec(),
                )],
            )
        };

        // First signed core.
        write_test_core(
            &core_dir,
            &key,
            pub_bytes,
            vec![(
                base_deployment("dep-0", 1, base_preparation_manifest(4, false)),
                vec![make_rank(&[1u8; 16])],
            )],
            vec![],
        );
        let original = PreparedCoreInner::open(
            core_dir.to_str().unwrap(),
            &profiles,
            None,
            Some("dep-0"),
            Some(1),
            None,
            true,
            false,
            true,
            true,
        )
        .unwrap();
        let original_meta = original.metadata_json().unwrap();
        let expected_digest = original_meta["envelope_digest"]
            .as_str()
            .expect("envelope_digest must be a hex string")
            .to_string();
        assert_eq!(expected_digest.len(), 64);

        // Matching digest reopens cleanly.
        let reopened = PreparedCoreInner::open_with_identity(
            core_dir.to_str().unwrap(),
            &profiles,
            None,
            Some("dep-0"),
            Some(1),
            Some(0),
            true,
            false,
            true,
            true,
            Some(&expected_digest),
        )
        .unwrap();
        assert_eq!(
            reopened.metadata_json().unwrap()["envelope_digest"].as_str(),
            Some(expected_digest.as_str())
        );

        // Replace with a second valid signed core sharing publisher, deployment, TP, and core_id.
        std::fs::remove_dir_all(&core_dir).unwrap();
        write_test_core(
            &core_dir,
            &key,
            pub_bytes,
            vec![(
                base_deployment("dep-0", 1, base_preparation_manifest(4, false)),
                vec![make_rank(&[2u8; 16])],
            )],
            vec![],
        );
        let err = match PreparedCoreInner::open_with_identity(
            core_dir.to_str().unwrap(),
            &profiles,
            None,
            Some("dep-0"),
            Some(1),
            Some(0),
            true,
            false,
            true,
            true,
            Some(&expected_digest),
        ) {
            Ok(_) => panic!("expected envelope digest mismatch after core replacement"),
            Err(err) => err,
        };
        assert!(
            err.to_string().contains("envelope digest"),
            "unexpected error: {err}"
        );
    }
}
