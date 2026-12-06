/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Shared validation and selection for every prepared model's graph catalog.

use crate::{
    Result,
    execution::{ExecutionManifest, GraphKind, SamplingMode},
    model::ModelConfig,
    scheduler::speculation,
};

pub fn validate(config: &ModelConfig, manifest: &ExecutionManifest) -> Result<()> {
    validate_inner(config, manifest).map_err(|error| match error {
        crate::Error::Execution(crate::ExecutionError::Manifest(_)) => error,
        _ => crate::ExecutionError::Manifest(crate::Failure::caused_by(error.to_string(), error))
            .into(),
    })
}

pub fn is_kind_variant_scoped(manifest: &ExecutionManifest, kind: GraphKind) -> bool {
    manifest.graphs.iter().any(|graph| {
        !graph.variant.is_empty()
            && (graph.kind == kind
                || (kind == GraphKind::Prefill && graph.kind == GraphKind::TerminalPrefill))
    })
}

pub fn effective_graph_variant<'a>(
    manifest: &ExecutionManifest,
    kind: GraphKind,
    variant: &'a str,
) -> &'a str {
    if is_kind_variant_scoped(manifest, kind) {
        variant
    } else {
        ""
    }
}

/// Returns true when a non-empty `variant` omits `GraphKind::Prefill` at `tokens`
/// while declaring `GraphKind::TerminalPrefill` at `tokens`, indicating that
/// non-terminal `Prefill` at `tokens` is encoder-only and shared with `variant == ""`.
pub fn shares_base_non_terminal_prefill(
    manifest: &ExecutionManifest,
    kind: GraphKind,
    tokens: usize,
    variant: &str,
) -> bool {
    if kind != GraphKind::Prefill || variant.is_empty() {
        return false;
    }
    let has_own_prefill = manifest.graphs.iter().any(|graph| {
        graph.kind == GraphKind::Prefill
            && graph.variant == variant
            && graph.token_capacity == tokens
    });
    if has_own_prefill {
        return false;
    }
    manifest.graphs.iter().any(|graph| {
        graph.kind == GraphKind::TerminalPrefill
            && graph.variant == variant
            && graph.token_capacity == tokens
    })
}

pub fn effective_graph_variant_for_shape<'a>(
    manifest: &ExecutionManifest,
    kind: GraphKind,
    tokens: usize,
    variant: &'a str,
) -> &'a str {
    if shares_base_non_terminal_prefill(manifest, kind, tokens, variant) {
        ""
    } else {
        effective_graph_variant(manifest, kind, variant)
    }
}

fn validate_inner(config: &ModelConfig, manifest: &ExecutionManifest) -> Result<()> {
    manifest.validate()?;
    if config.max_top_logprobs != manifest.max_top_logprobs()?
        || config.logprob_token_id_capacity != manifest.logprob_token_id_capacity()
    {
        return Err("model logprob capacity differs from its declared output buffers".into());
    }
    config.contract.validate(manifest)?;
    crate::model::contract::validate_model_variants(
        &config.variants,
        &config.contract.core_parameters,
    )?;
    config.sampling_ranges.validate(&config.sampling_defaults)?;
    if config
        .sampling_ranges
        .top_k
        .is_some_and(|range| range.max > config.contract.vocabulary as i32)
    {
        return Err("sampling top_k range exceeds the prepared vocabulary".into());
    }
    config.limits.validate_prefill()?;
    let page_tokens = crate::model::scheduler_capabilities(config).page_tokens;
    if config.model_id.is_empty()
        || config.limits.max_active == 0
        || config.limits.max_active > manifest.max_active
        || config.limits.request_slots != manifest.request_capacity()
        || config.limits.max_sequence_tokens == 0
        || config.limits.max_sequence_tokens > config.prepared_sequence_tokens
        || !config
            .prepared_sequence_tokens
            .is_multiple_of(page_tokens.max(1))
        || page_tokens == 0
        || !config
            .limits
            .max_sequence_tokens
            .is_multiple_of(page_tokens)
        || config.limits.pages == 0
        || config.limits.pages > i32::MAX as u32
        || config.limits.snapshots > i32::MAX as u32 - (config.limits.request_capacity() + 1) as u32
        || config.max_new_tokens == 0
        || config.max_new_tokens > i32::MAX as u32
        || config.sampling_defaults.top_k > config.contract.vocabulary as i32
        || config.eos_token_ids.len() > 8
        || config
            .eos_token_ids
            .iter()
            .any(|id| *id as usize >= config.contract.vocabulary)
    {
        return Err("invalid prepared model configuration".into());
    }
    speculation::validate_widths(&config.speculative_widths)?;
    if config.completion_token_capacity != manifest.completion_token_capacity
        || config.speculative_widths.iter().any(|&width| width > manifest.completion_token_capacity) {
        return Err("model widths exceed the declared completion capacity".into());
    }
    if !config.speculative_widths.is_empty() && config.speculative_token_capacity == 0 {
        return Err("speculative token capacity must be positive".into());
    }
    if config
        .speculative_fixed_width
        .is_some_and(|w| !config.speculative_widths.contains(&w))
    {
        return Err(
            "speculative_fixed_width must belong to the prepared speculative_widths".into(),
        );
    }
    let declared_variants = config.graph_variants();
    for graph in &manifest.graphs {
        if !declared_variants.contains(&graph.variant.as_str()) {
            return Err(format!(
                "prepared graph {:?} references undeclared graph variant {:?}",
                graph.name, graph.variant
            )
            .into());
        }
    }
    for &gv in &declared_variants {
        if !gv.is_empty() && !manifest.graphs.iter().any(|graph| graph.variant == gv) {
            return Err(format!("declared graph variant {gv:?} has no prepared graphs").into());
        }
    }
    for graph in &manifest.graphs {
        select_shape_with_drafts_variant(
            config,
            manifest,
            graph.kind,
            graph.batch_capacity,
            graph.token_capacity,
            graph.prefill_capacity,
            graph.packed_token_capacity,
            graph.draft_tokens,
            graph.sampling_mode,
            &graph.variant,
        )?;
    }
    let has_wider_width = config.speculative_widths.iter().any(|&width| width > 1);
    let mut any_spec = false;
    for &gv in &declared_variants {
        let gv_spec_variant = effective_graph_variant(manifest, GraphKind::Speculative, gv);
        let gv_decode_variant = effective_graph_variant(manifest, GraphKind::Decode, gv);
        let gv_has_spec = !config.speculative_widths.is_empty()
            && manifest
                .graphs
                .iter()
                .any(|graph| graph.kind == GraphKind::Speculative && graph.variant == gv_spec_variant);
        any_spec |= gv_has_spec;
        let lifecycle_batches: std::collections::BTreeSet<usize> = manifest
            .graphs
            .iter()
            .filter(|graph| {
                matches!(
                    graph.kind,
                    GraphKind::Init | GraphKind::Restore | GraphKind::Snapshot | GraphKind::Resume
                ) && graph.variant == effective_graph_variant(manifest, graph.kind, gv)
                    && graph.token_capacity == 1
                    && graph.prefill_capacity == 0
                    && graph.sampling_mode == SamplingMode::General
            })
            .map(|graph| graph.batch_capacity)
            .collect();
        if lifecycle_batches.is_empty() {
            return Err("prepared model lacks lifecycle graphs".into());
        }
        let generation_batches: std::collections::BTreeSet<usize> = manifest
            .graphs
            .iter()
            .filter(|graph| {
                if !gv_has_spec {
                    graph.kind == GraphKind::Decode
                        && graph.variant == gv_decode_variant
                        && graph.token_capacity == 1
                        && graph.prefill_capacity == 0
                        && graph.sampling_mode == SamplingMode::General
                } else {
                    graph.kind == GraphKind::Speculative && graph.variant == gv_spec_variant
                }
            })
            .map(|graph| graph.batch_capacity)
            .collect();
        if generation_batches.is_empty() {
            let missing = if !gv_has_spec { "Decode" } else { "speculative" };
            return Err(format!("prepared model lacks {missing} graph").into());
        }
        let required_batches: std::collections::BTreeSet<usize> =
            lifecycle_batches.union(&generation_batches).copied().collect();
        for &batch in &required_batches {
            for kind in [
                GraphKind::Init,
                GraphKind::Restore,
                GraphKind::Snapshot,
                GraphKind::Resume,
            ] {
                select_variant(config, manifest, kind, batch, 1, 0, SamplingMode::General, gv)?;
            }
            if !gv_has_spec {
                select_variant(
                    config,
                    manifest,
                    GraphKind::Decode,
                    batch,
                    1,
                    0,
                    SamplingMode::General,
                    gv,
                )?;
            }
        }
        select_variant(
            config,
            manifest,
            GraphKind::Prefill,
            1,
            config.limits.prefill_chunk_size,
            0,
            SamplingMode::General,
            gv,
        )?;
        if !gv.is_empty() {
            let terminal_caps: Vec<usize> = manifest
                .graphs
                .iter()
                .filter(|graph| graph.kind == GraphKind::TerminalPrefill && graph.variant == gv)
                .map(|graph| graph.token_capacity)
                .collect();
            for cap in terminal_caps {
                select_variant(
                    config,
                    manifest,
                    GraphKind::Prefill,
                    1,
                    cap,
                    0,
                    SamplingMode::General,
                    gv,
                )?;
            }
        }
        for &tokens in &config.contract.vision.patch_capacities {
            select_variant(
                config,
                manifest,
                GraphKind::Vision,
                1,
                tokens,
                0,
                SamplingMode::General,
                gv,
            )?;
        }
        if gv_has_spec {
            for &batch in &required_batches {
                if !manifest.graphs.iter().any(|graph| {
                    graph.kind == GraphKind::Speculative
                        && graph.variant == gv_spec_variant
                        && graph.batch_capacity == batch
                        && graph.token_capacity == 1
                }) {
                    return Err(format!(
                        "prepared model lacks width-one speculative graph for batch {batch}"
                    )
                    .into());
                }
                if has_wider_width
                    && batch * 2 <= config.speculative_token_capacity
                    && !manifest.graphs.iter().any(|graph| {
                        graph.kind == GraphKind::Speculative
                            && graph.variant == gv_spec_variant
                            && graph.batch_capacity == batch
                            && graph.token_capacity > 1
                    })
                {
                    return Err(
                        format!("prepared model lacks speculative graph for batch {batch}").into(),
                    );
                }
            }
        }
    }
    if !config.speculative_widths.is_empty() && !any_spec {
        return Err("prepared model lacks speculative graph".into());
    }
    Ok(())
}

fn speculative_shape(config: &ModelConfig, batch: usize, tokens: usize) -> bool {
    (1..=config.limits.request_slots).contains(&batch)
        && config.speculative_widths.contains(&tokens)
        && (tokens == 1 || (batch * tokens <= config.speculative_token_capacity && config
            .speculative_fixed_width
            .is_none_or(|width| width == tokens)))
}

pub fn select(
    config: &ModelConfig,
    manifest: &ExecutionManifest,
    kind: GraphKind,
    batch: usize,
    tokens: usize,
    prefill: usize,
    mode: SamplingMode,
) -> Result<usize> {
    select_variant(config, manifest, kind, batch, tokens, prefill, mode, "")
}

#[allow(clippy::too_many_arguments)]
pub fn select_variant(
    config: &ModelConfig,
    manifest: &ExecutionManifest,
    kind: GraphKind,
    batch: usize,
    tokens: usize,
    prefill: usize,
    mode: SamplingMode,
    variant: &str,
) -> Result<usize> {
    if kind == GraphKind::Speculative {
        let target_variant = effective_graph_variant_for_shape(manifest, kind, tokens, variant);
        let mut matching = manifest.graphs.iter().enumerate().filter(|(_, graph)|
            graph.kind == kind && graph.variant == target_variant
                && graph.batch_capacity == batch && graph.token_capacity == tokens
                && graph.prefill_capacity == prefill && graph.sampling_mode == mode);
        let (index, _) = matching.next().ok_or_else(|| format!("prepared model lacks speculative graph for batch {batch}, width {tokens}"))?;
        if matching.next().is_some() {
            return Err("speculative graph selection requires explicit draft and target-row capacities".into());
        }
        return Ok(index);
    }

    select_shape_variant(config, manifest, kind, batch, tokens, prefill, 0, mode, variant)
}

pub fn select_shape(
    config: &ModelConfig, manifest: &ExecutionManifest, kind: GraphKind,
    batch: usize, tokens: usize, prefill: usize, packed: usize, mode: SamplingMode,
) -> Result<usize> {
    select_shape_with_drafts_variant(config, manifest, kind, batch, tokens, prefill, packed, 0, mode, "")
}

#[allow(clippy::too_many_arguments)]
pub fn select_shape_variant(
    config: &ModelConfig, manifest: &ExecutionManifest, kind: GraphKind,
    batch: usize, tokens: usize, prefill: usize, packed: usize, mode: SamplingMode,
    variant: &str,
) -> Result<usize> {
    select_shape_with_drafts_variant(config, manifest, kind, batch, tokens, prefill, packed, 0, mode, variant)
}

pub fn select_shape_with_drafts(
    config: &ModelConfig, manifest: &ExecutionManifest, kind: GraphKind,
    batch: usize, tokens: usize, prefill: usize, packed: usize, drafts: usize, mode: SamplingMode,
) -> Result<usize> {
    select_shape_with_drafts_variant(
        config, manifest, kind, batch, tokens, prefill, packed, drafts, mode, "",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn select_shape_with_drafts_variant(
    config: &ModelConfig, manifest: &ExecutionManifest, kind: GraphKind,
    batch: usize, tokens: usize, prefill: usize, packed: usize, drafts: usize, mode: SamplingMode,
    variant: &str,
) -> Result<usize> {
    let target_variant = effective_graph_variant_for_shape(manifest, kind, tokens, variant);
    let variant_speculative = !config.speculative_widths.is_empty()
        && manifest.graphs.iter().any(|graph| {
            graph.kind == GraphKind::Speculative
                && graph.variant == effective_graph_variant(manifest, GraphKind::Speculative, variant)
        });
    let declared = (1..=config.limits.request_slots).contains(&batch)
        && match kind {
            GraphKind::Mixed => {
                batch >= 2
                    && prefill > 0
                    && prefill.is_multiple_of(64)
                    && prefill <= config.limits.prefill_chunk_size
                    && if !variant_speculative {
                        tokens == 1
                    } else {
                        speculative_shape(config, batch, tokens)
                    }
            }
            GraphKind::Prefill | GraphKind::TerminalPrefill | GraphKind::ScoredPrefill => {
                batch == 1
                    && tokens > 0
                    && tokens <= config.limits.prefill_chunk_size
                    && tokens.is_multiple_of(64)
            }
            GraphKind::Vision => {
                batch == 1 && config.contract.vision.patch_capacities.contains(&tokens)
            }
            GraphKind::Speculative => {
                config.speculative_widths.contains(&tokens)
                    && drafts < config.completion_token_capacity
                    && packed >= batch && packed <= batch.saturating_mul(tokens)
                    && (tokens == 1 || packed <= config.speculative_token_capacity)
            }
            _ => tokens == 1,
        };
    if !declared || (kind != GraphKind::Mixed && prefill != 0) {
        return Err(format!(
            "undeclared prepared graph kind or capacity: {kind:?}, batch {batch}, tokens {tokens}"
        )
        .into());
    }
    let mut matches = manifest.graphs.iter().enumerate().filter(|(_, graph)| {
        graph.kind == kind
            && graph.variant == target_variant
            && graph.batch_capacity == batch
            && graph.token_capacity == tokens
            && graph.prefill_capacity == prefill
            && graph.packed_token_capacity == packed
            && graph.draft_tokens == drafts
            && graph.sampling_mode == mode
    });
    let (index, _) = matches.next().ok_or_else(|| {
        format!("prepared model lacks {kind:?}/{mode:?} graph with batch {batch}, tokens {tokens}")
    })?;
    if matches.next().is_some() {
        return Err("ambiguous prepared model graph capacity".into());
    }
    Ok(index)
}
