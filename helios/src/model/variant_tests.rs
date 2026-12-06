/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::{
    ModelConfig, ModelVariant,
    catalog::{self, select_shape_with_drafts_variant},
    contract::{CoreParameter, CoreParameterRange, GraphOperation, validate_model_variants},
    testing,
};
use crate::execution::{ExecutionManifest, GraphKind, SamplingMode};
use std::collections::BTreeMap;

fn looped_qwen4_variants() -> Vec<ModelVariant> {
    vec![
        ModelVariant {
            model_name: "Qwen4-35B-A3B".into(),
            graph_variant: String::new(),
            aliases: vec!["qwen4-t1".into()],
            decode_weight_bytes: Some(3_000_000_000),
            default_core_parameters: BTreeMap::new(),
        },
        ModelVariant {
            model_name: "Qwen4-35B-A3B-Looped-T2".into(),
            graph_variant: "t2".into(),
            aliases: vec![],
            decode_weight_bytes: Some(4_500_000_000),
            default_core_parameters: BTreeMap::new(),
        },
        ModelVariant {
            model_name: "Qwen4-35B-A3B-Looped-T2-CD".into(),
            graph_variant: "t2".into(),
            aliases: vec![],
            decode_weight_bytes: Some(4_500_000_000),
            default_core_parameters: BTreeMap::from([("loop_cd_omega".into(), 0.20)]),
        },
        ModelVariant {
            model_name: "Qwen4-35B-A3B-Looped-T3".into(),
            graph_variant: "t3".into(),
            aliases: vec!["qwen4-t3".into()],
            decode_weight_bytes: Some(6_000_000_000),
            default_core_parameters: BTreeMap::new(),
        },
        ModelVariant {
            model_name: "Qwen4-35B-A3B-Looped-T3-CD".into(),
            graph_variant: "t3".into(),
            aliases: vec![],
            decode_weight_bytes: Some(6_000_000_000),
            default_core_parameters: BTreeMap::from([("loop_cd_omega".into(), 0.15)]),
        },
    ]
}

fn multi_variant_fixture(include_t2_speculative: bool) -> (ModelConfig, ExecutionManifest) {
    let mut config = super::tests::config();
    config.model_id = "Qwen4-35B-A3B".into();
    config.speculative_widths = vec![1, 2, 3, 4, 5, 6, 7, 8];
    config.speculative_token_capacity = 32;
    config.contract.core_parameters = vec![CoreParameter {
        name: "loop_cd_omega".into(),
        default_value: 0.0,
        range: Some(CoreParameterRange { min: 0.0, max: 1.0 }),
    }];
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
            let mut binding = testing::binding(
                "loop_cd_omega",
                super::contract::ValueSource::CoreParameter,
                super::contract::InputIndexing::RequestRow,
                0,
                0,
            );
            binding.parameter = "loop_cd_omega".into();
            graph.inputs.push(binding);
        }
    }
    config.variants = looped_qwen4_variants();

    let base_manifest = testing::manifest(&config);
    let mut contract_graphs = Vec::new();
    let mut manifest_graphs = Vec::new();

    for (gc, gd) in config.contract.graphs.iter().zip(base_manifest.graphs.iter()) {
        if gd.kind == GraphKind::Prefill && gd.batch_capacity != 1 {
            continue;
        }
        let scoped = matches!(
            gd.kind,
            GraphKind::Prefill | GraphKind::Decode | GraphKind::Speculative | GraphKind::Mixed
        );
        if !scoped {
            let mut vd = gd.clone();
            vd.handle = manifest_graphs.len() + 1;
            contract_graphs.push(gc.clone());
            manifest_graphs.push(vd);
            continue;
        }
        for variant in ["", "t2", "t3"] {
            if variant == "t2" && gd.kind == GraphKind::Speculative && !include_t2_speculative {
                continue;
            }
            let suffix = if variant.is_empty() {
                String::new()
            } else {
                format!("-{variant}")
            };
            let mut vc = gc.clone();
            vc.graph = format!("{}{suffix}", gc.graph);
            vc.variant = variant.to_owned();
            let mut vd = gd.clone();
            vd.name = vc.graph.clone();
            vd.variant = variant.to_owned();
            vd.handle = manifest_graphs.len() + 1;
            contract_graphs.push(vc);
            manifest_graphs.push(vd);
        }
    }

    config.contract.graphs = contract_graphs;
    let mut manifest = base_manifest;
    manifest.graphs = manifest_graphs;
    (config, manifest)
}

#[test]
fn multi_variant_catalog_validates_and_selects_exact_variant_graphs() {
    let (config, manifest) = multi_variant_fixture(true);
    validate_model_variants(&config.variants, &config.contract.core_parameters).unwrap();
    config.contract.validate(&manifest).unwrap();
    catalog::validate(&config, &manifest).unwrap();

    assert_eq!(config.graph_variants(), vec!["", "t2", "t3"]);
    assert_eq!(config.graph_variant_index(""), Some(0));
    assert_eq!(config.graph_variant_index("t2"), Some(1));
    assert_eq!(config.graph_variant_index("t3"), Some(2));
    assert_eq!(config.graph_variant_index("t4"), None);

    // Shared Init / Restore / Snapshot resolve to the shared "" graph regardless of variant.
    for kind in [GraphKind::Init, GraphKind::Restore, GraphKind::Snapshot] {
        let g_t1 = select_shape_with_drafts_variant(
            &config, &manifest, kind, 1, 1, 0, 0, 0, SamplingMode::General, "",
        )
        .unwrap();
        let g_t3 = select_shape_with_drafts_variant(
            &config, &manifest, kind, 1, 1, 0, 0, 0, SamplingMode::General, "t3",
        )
        .unwrap();
        assert_eq!(g_t1, g_t3);
        assert_eq!(manifest.graphs[g_t1].variant, "");
    }

    // Variant-scoped Prefill / Decode / Speculative resolve strictly per variant.
    let prefill_t1 = select_shape_with_drafts_variant(
        &config, &manifest, GraphKind::Prefill, 1, config.limits.prefill_chunk_size, 0, 0, 0,
        SamplingMode::General, "",
    )
    .unwrap();
    let prefill_t2 = select_shape_with_drafts_variant(
        &config, &manifest, GraphKind::Prefill, 1, config.limits.prefill_chunk_size, 0, 0, 0,
        SamplingMode::General, "t2",
    )
    .unwrap();
    let prefill_t3 = select_shape_with_drafts_variant(
        &config, &manifest, GraphKind::Prefill, 1, config.limits.prefill_chunk_size, 0, 0, 0,
        SamplingMode::General, "t3",
    )
    .unwrap();
    assert_eq!(manifest.graphs[prefill_t1].variant, "");
    assert_eq!(manifest.graphs[prefill_t2].variant, "t2");
    assert_eq!(manifest.graphs[prefill_t3].variant, "t3");
    assert_ne!(prefill_t1, prefill_t2);
    assert_ne!(prefill_t2, prefill_t3);

    let decode_t1 = select_shape_with_drafts_variant(
        &config, &manifest, GraphKind::Decode, 1, 1, 0, 0, 0, SamplingMode::General, "",
    )
    .unwrap();
    let decode_t3 = select_shape_with_drafts_variant(
        &config, &manifest, GraphKind::Decode, 1, 1, 0, 0, 0, SamplingMode::General, "t3",
    )
    .unwrap();
    assert_eq!(manifest.graphs[decode_t1].variant, "");
    assert_eq!(manifest.graphs[decode_t3].variant, "t3");

    let spec_t3 = select_shape_with_drafts_variant(
        &config, &manifest, GraphKind::Speculative, 1, 8, 0, 8, 7, SamplingMode::General, "t3",
    )
    .unwrap();
    assert_eq!(manifest.graphs[spec_t3].variant, "t3");

    // Unknown variant fails closed (never falls back to "").
    assert!(
        select_shape_with_drafts_variant(
            &config, &manifest, GraphKind::Decode, 1, 1, 0, 0, 0, SamplingMode::General, "t4",
        )
        .is_err()
    );
}

#[test]
fn mixed_decode_only_and_speculative_variants_validate_and_fail_closed_on_missing_spec() {
    let (config, manifest) = multi_variant_fixture(false);
    catalog::validate(&config, &manifest).unwrap();
    // t1 and t3 have speculative graphs; t2 does not and fails closed if speculative is asked.
    assert!(
        select_shape_with_drafts_variant(
            &config, &manifest, GraphKind::Speculative, 1, 8, 0, 8, 7, SamplingMode::General, "t3",
        )
        .is_ok()
    );
    assert!(
        select_shape_with_drafts_variant(
            &config, &manifest, GraphKind::Speculative, 1, 8, 0, 8, 7, SamplingMode::General, "t2",
        )
        .is_err()
    );
}

#[test]
fn multi_variant_validation_fails_closed_on_invalid_definitions_and_coverage_gaps() {
    let params = vec![CoreParameter {
        name: "loop_cd_omega".into(),
        default_value: 0.0,
        range: Some(CoreParameterRange { min: 0.0, max: 1.0 }),
    }];

    // Duplicate model_name
    let mut dup = looped_qwen4_variants();
    dup[1].model_name = dup[0].model_name.clone();
    assert!(validate_model_variants(&dup, &params).is_err());

    // Alias colliding with another variant's model_name
    let mut alias_hit = looped_qwen4_variants();
    alias_hit[1].aliases.push("Qwen4-35B-A3B-Looped-T3".into());
    assert!(validate_model_variants(&alias_hit, &params).is_err());

    // Undeclared default core parameter
    let mut bad_param = looped_qwen4_variants();
    bad_param[2]
        .default_core_parameters
        .insert("unknown_knob".into(), 0.5);
    assert!(validate_model_variants(&bad_param, &params).is_err());

    // Out-of-range default core parameter
    let mut oob = looped_qwen4_variants();
    oob[4]
        .default_core_parameters
        .insert("loop_cd_omega".into(), 1.5);
    assert!(validate_model_variants(&oob, &params).is_err());

    // Graph referencing an undeclared variant fails catalog validation
    let (mut cfg_undeclared, mut man_undeclared) = multi_variant_fixture(true);
    let mut extra_c = cfg_undeclared
        .contract
        .graphs
        .iter()
        .find(|g| g.kind == GraphOperation::Decode && g.variant == "t3")
        .unwrap()
        .clone();
    extra_c.graph = "Decode-1-1-t4".into();
    extra_c.variant = "t4".into();
    let mut extra_d = man_undeclared
        .graphs
        .iter()
        .find(|g| g.kind == GraphKind::Decode && g.variant == "t3")
        .unwrap()
        .clone();
    extra_d.name = extra_c.graph.clone();
    extra_d.variant = "t4".into();
    cfg_undeclared.contract.graphs.push(extra_c);
    man_undeclared.graphs.push(extra_d);
    assert!(catalog::validate(&cfg_undeclared, &man_undeclared).is_err());

    // Missing Prefill coverage for t3 fails closed (no silent fallback to "")
    let (mut cfg_gap, mut man_gap) = multi_variant_fixture(true);
    cfg_gap
        .contract
        .graphs
        .retain(|g| !(g.kind == GraphOperation::Prefill && g.variant == "t3"));
    man_gap
        .graphs
        .retain(|g| !(g.kind == GraphKind::Prefill && g.variant == "t3"));
    assert!(catalog::validate(&cfg_gap, &man_gap).is_err());

    // Missing Decode coverage for decode-only variant t2 fails closed (no silent fallback to "")
    let (mut cfg_decode_gap, mut man_decode_gap) = multi_variant_fixture(false);
    cfg_decode_gap
        .contract
        .graphs
        .retain(|g| !(g.kind == GraphOperation::Decode && g.variant == "t2"));
    man_decode_gap
        .graphs
        .retain(|g| !(g.kind == GraphKind::Decode && g.variant == "t2"));
    assert!(catalog::validate(&cfg_decode_gap, &man_decode_gap).is_err());

    // Contract vs manifest variant mismatch fails PreparedContract::validate
    let (cfg_mismatch, mut man_mismatch) = multi_variant_fixture(true);
    let idx = man_mismatch
        .graphs
        .iter()
        .position(|g| g.kind == GraphKind::Decode && g.variant == "t3")
        .unwrap();
    man_mismatch.graphs[idx].variant = "t2".into();
    assert!(cfg_mismatch.contract.validate(&man_mismatch).is_err());
}

#[cfg(all(feature = "runtime-core", feature = "server"))]
#[test]
fn multi_variant_protobuf_and_server_config_json_roundtrip() {
    use crate::runtime_core::wire;
    use prost::Message;

    let mut serving = wire::ServingContract {
        model_id: "Qwen4-35B-A3B".into(),
        max_active: Some(8),
        max_sequence_tokens: 4096,
        prefill_chunk_size: 512,
        pages: 64,
        snapshots: 16,
        max_new_tokens: Some(256),
        model_variants: vec![
            wire::ModelVariant {
                model_name: "Qwen4-35B-A3B".into(),
                graph_variant: String::new(),
                aliases: vec!["qwen4-t1".into()],
                decode_weight_bytes: Some(3_000_000_000),
                default_core_parameters: Default::default(),
            },
            wire::ModelVariant {
                model_name: "Qwen4-35B-A3B-Looped-T3-CD".into(),
                graph_variant: "t3".into(),
                aliases: vec!["qwen4-t3-cd".into()],
                decode_weight_bytes: Some(6_000_000_000),
                default_core_parameters: std::collections::HashMap::from([(
                    "loop_cd_omega".into(),
                    0.15f32,
                )]),
            },
        ],
        ..Default::default()
    };

    let bytes = serving.encode_to_vec();
    let decoded = wire::ServingContract::decode(bytes.as_slice()).unwrap();
    assert_eq!(decoded.model_variants.len(), 2);
    assert_eq!(decoded.model_variants[0].model_name, "Qwen4-35B-A3B");
    assert_eq!(decoded.model_variants[0].graph_variant, "");
    assert_eq!(decoded.model_variants[1].model_name, "Qwen4-35B-A3B-Looped-T3-CD");
    assert_eq!(decoded.model_variants[1].graph_variant, "t3");
    assert_eq!(
        decoded.model_variants[1].default_core_parameters.get("loop_cd_omega"),
        Some(&0.15f32)
    );

    // JSON round-trip matching runtime_core/protobuf.rs -> server/config.rs parsing
    let (cfg, _manifest) = multi_variant_fixture(true);
    let json = serde_json::to_value(&serving).unwrap();
    let parsed_variants: Vec<ModelVariant> =
        serde_json::from_value(json["model_variants"].clone()).unwrap();
    validate_model_variants(&parsed_variants, &cfg.contract.core_parameters).unwrap();
    assert_eq!(parsed_variants.len(), 2);
    assert_eq!(parsed_variants[0].model_name, "Qwen4-35B-A3B");
    assert_eq!(parsed_variants[1].model_name, "Qwen4-35B-A3B-Looped-T3-CD");
    assert_eq!(parsed_variants[1].graph_variant, "t3");
    assert_eq!(
        parsed_variants[1].default_core_parameters.get("loop_cd_omega"),
        Some(&0.15f32)
    );
    serving.model_variants.clear();
    let legacy_json = serde_json::to_value(&serving).unwrap();
    assert!(
        legacy_json.get("model_variants").is_none()
            || legacy_json["model_variants"].as_array().unwrap().is_empty()
    );
}

#[test]
fn ds41_shared_non_terminal_prefill_validates_resolves_and_fails_closed_below_terminal_threshold() {
    use super::contract::{GraphContract, InputIndexing, ValueSource};
    use crate::execution::GraphDescriptor;

    let mut config = super::tests::config();
    config.model_id = "DeepSeek-V4.1-Flash-1017".into();
    config.prepared_sequence_tokens = 8192;
    config.limits.max_sequence_tokens = 8192;
    config.limits.prefill_chunk_size = 4096;
    config.limits.pages = 256;
    config.speculative_widths = vec![1, 2, 3, 4, 5, 6, 7, 8];
    config.speculative_token_capacity = 32;
    config.contract.core_parameters = vec![
        CoreParameter {
            name: crate::overlay::OVERLAY_SLOT_PARAMETER.into(),
            default_value: 0.0,
            range: Some(CoreParameterRange { min: 0.0, max: 4.0 }),
        },
        CoreParameter {
            name: "loop_cd_omega".into(),
            default_value: 0.0,
            range: Some(CoreParameterRange { min: 0.0, max: 1.0 }),
        },
    ];
    config.variants = vec![
        ModelVariant {
            model_name: "DeepSeek-V4.1-Flash-1017".into(),
            graph_variant: String::new(),
            aliases: vec![],
            decode_weight_bytes: None,
            default_core_parameters: BTreeMap::new(),
        },
        ModelVariant {
            model_name: "DeepSeek-V4.1-Flash-1017-Looped".into(),
            graph_variant: "loop_t3".into(),
            aliases: vec![],
            decode_weight_bytes: None,
            default_core_parameters: BTreeMap::from([("loop_cd_omega".into(), 0.3)]),
        },
    ];

    let base_manifest = testing::manifest(&config);
    // Template contracts/descriptors from the base fixture
    let prefill_tpl_idx = base_manifest
        .graphs
        .iter()
        .position(|g| g.kind == GraphKind::Prefill && g.batch_capacity == 1)
        .unwrap();
    let prefill_c_tpl = config.contract.graphs[prefill_tpl_idx].clone();
    let prefill_d_tpl = base_manifest.graphs[prefill_tpl_idx].clone();

    let param_nbytes = config.limits.request_capacity() * 4;
    let base_host_end = base_manifest
        .graphs
        .iter()
        .flat_map(|g| g.input_bindings.iter())
        .map(|b| b.host_offset + b.nbytes)
        .max()
        .unwrap_or(0);
    let overlay_slot_offset = (base_host_end + 15) / 16 * 16;
    let omega_offset = overlay_slot_offset + ((param_nbytes + 15) / 16 * 16);
    let add_param_bindings = |gc: &mut GraphContract, gd: &mut GraphDescriptor, names: &[&str]| {
        for &name in names {
            let host_offset = if name == crate::overlay::OVERLAY_SLOT_PARAMETER {
                overlay_slot_offset
            } else {
                omega_offset
            };
            let mut binding =
                testing::binding(name, ValueSource::CoreParameter, InputIndexing::RequestRow, 0, 0);
            binding.parameter = name.into();
            gc.inputs.push(binding);
            gd.input_bindings.push(crate::execution::InputBinding {
                buffer_name: name.into(),
                host_offset,
                nbytes: param_nbytes,
            });
        }
    };

    let mut contract_graphs = Vec::new();
    let mut manifest_graphs = Vec::new();

    // Shared maintenance graphs + per-variant Decode/Speculative (omitting base Prefill/Mixed).
    for (gc, gd) in config.contract.graphs.iter().zip(base_manifest.graphs.iter()) {
        if matches!(
            gd.kind,
            GraphKind::Prefill | GraphKind::TerminalPrefill | GraphKind::Mixed
        ) {
            continue;
        }
        let scoped = matches!(gd.kind, GraphKind::Decode | GraphKind::Speculative);
        if !scoped {
            let mut vc = gc.clone();
            let mut vd = gd.clone();
            if gd.kind.is_text_forward() {
                add_param_bindings(
                    &mut vc,
                    &mut vd,
                    &[crate::overlay::OVERLAY_SLOT_PARAMETER],
                );
            }
            vd.handle = manifest_graphs.len() + 1;
            contract_graphs.push(vc);
            manifest_graphs.push(vd);
            continue;
        }
        for variant in ["", "loop_t3"] {
            let suffix = if variant.is_empty() {
                String::new()
            } else {
                format!("-{variant}")
            };
            let mut vc = gc.clone();
            vc.graph = format!("{}{suffix}", gc.graph);
            vc.variant = variant.to_owned();
            let mut vd = gd.clone();
            vd.name = vc.graph.clone();
            vd.variant = variant.to_owned();
            let params: &[&str] = if variant.is_empty() {
                &[crate::overlay::OVERLAY_SLOT_PARAMETER]
            } else {
                &[crate::overlay::OVERLAY_SLOT_PARAMETER, "loop_cd_omega"]
            };
            add_param_bindings(&mut vc, &mut vd, params);
            vd.handle = manifest_graphs.len() + 1;
            contract_graphs.push(vc);
            manifest_graphs.push(vd);
        }
    }

    // Exact DeepSeek-V4.1 prefill layout:
    // - variant="" has Prefill [128, 256, 512, 1024, 2048, 4096] + TerminalPrefill [256..4096]
    // - variant="loop_t3" has Prefill [128] + TerminalPrefill [256..4096] (omitting duplicate
    //   encoder-only non-terminal Prefill 256..4096!)
    for cap in [128usize, 256, 512, 1024, 2048, 4096] {
        // variant="" Prefill
        let mut vc = prefill_c_tpl.clone();
        vc.graph = format!("Prefill-{cap}");
        vc.variant = String::new();
        let mut vd = prefill_d_tpl.clone();
        vd.name = vc.graph.clone();
        vd.variant = String::new();
        vd.token_capacity = cap;
        add_param_bindings(
            &mut vc,
            &mut vd,
            &[crate::overlay::OVERLAY_SLOT_PARAMETER],
        );
        vd.handle = manifest_graphs.len() + 1;
        contract_graphs.push(vc);
        manifest_graphs.push(vd);

        if cap == 128 {
            // variant="loop_t3" Prefill 128 (terminal-capable full decoder — strictly variant-scoped!)
            let mut vc = prefill_c_tpl.clone();
            vc.graph = "Prefill-128-loop_t3".into();
            vc.variant = "loop_t3".into();
            let mut vd = prefill_d_tpl.clone();
            vd.name = vc.graph.clone();
            vd.variant = "loop_t3".into();
            vd.token_capacity = 128;
            add_param_bindings(
                &mut vc,
                &mut vd,
                &[crate::overlay::OVERLAY_SLOT_PARAMETER, "loop_cd_omega"],
            );
            vd.handle = manifest_graphs.len() + 1;
            contract_graphs.push(vc);
            manifest_graphs.push(vd);
        } else {
            // TerminalPrefill 256..4096 for BOTH "" and "loop_t3"
            for variant in ["", "loop_t3"] {
                let suffix = if variant.is_empty() {
                    String::new()
                } else {
                    format!("-{variant}")
                };
                let mut vc = prefill_c_tpl.clone();
                vc.graph = format!("TerminalPrefill-{cap}{suffix}");
                vc.kind = GraphOperation::TerminalPrefill;
                vc.variant = variant.to_owned();
                let mut vd = prefill_d_tpl.clone();
                vd.name = vc.graph.clone();
                vd.kind = GraphKind::TerminalPrefill;
                vd.variant = variant.to_owned();
                vd.token_capacity = cap;
                let params: &[&str] = if variant.is_empty() {
                    &[crate::overlay::OVERLAY_SLOT_PARAMETER]
                } else {
                    &[crate::overlay::OVERLAY_SLOT_PARAMETER, "loop_cd_omega"]
                };
                add_param_bindings(&mut vc, &mut vd, params);
                vd.handle = manifest_graphs.len() + 1;
                contract_graphs.push(vc);
                manifest_graphs.push(vd);
            }
        }
    }

    config.contract.graphs = contract_graphs;
    let mut manifest = base_manifest;
    manifest.graphs = manifest_graphs;
    manifest.input_frame_bytes = manifest
        .input_frame_bytes
        .max(omega_offset + param_nbytes);
    // Grow packed prompt/position buffers to cover 4096-token prefill capacity.
    for buf in &mut manifest.buffers {
        if matches!(
            buf.name.as_str(),
            "prompt_tokens" | "prompt_positions" | "image_feature_indices"
        ) {
            let row_bytes = buf.strides.first().copied().unwrap_or(1) * buf.dtype.size();
            if buf.shape.first().copied().unwrap_or(0) < 4096 {
                buf.shape[0] = 4096;
                buf.nbytes = 4096 * row_bytes;
            }
        }
    }
    for param in [crate::overlay::OVERLAY_SLOT_PARAMETER, "loop_cd_omega"] {
        if !manifest.buffers.iter().any(|b| b.name == param) {
            let next_addr = manifest
                .buffers
                .iter()
                .map(|b| b.address + b.nbytes)
                .max()
                .unwrap_or(4096);
            manifest.buffers.push(crate::execution::BufferDescriptor {
                name: param.into(),
                address: (next_addr + 255) / 256 * 256,
                nbytes: config.limits.request_capacity() * 4,
                dtype: crate::execution::Dtype::Float32,
                shape: vec![config.limits.request_capacity()],
                strides: vec![1],
            });
        }
    }

    // 1. Validation passes even though loop_t3 omits duplicate Prefill 256..4096!
    config.contract.validate(&manifest).unwrap();
    catalog::validate(&config, &manifest).unwrap();

    // 2. Non-terminal Prefill 256..4096 for "loop_t3" resolves cleanly to shared "" graph!
    for cap in [256usize, 512, 1024, 2048, 4096] {
        let idx_base = select_shape_with_drafts_variant(
            &config, &manifest, GraphKind::Prefill, 1, cap, 0, 0, 0, SamplingMode::General, "",
        )
        .unwrap();
        let idx_loop = select_shape_with_drafts_variant(
            &config, &manifest, GraphKind::Prefill, 1, cap, 0, 0, 0, SamplingMode::General, "loop_t3",
        )
        .unwrap();
        assert_eq!(idx_base, idx_loop, "Prefill {cap} must resolve to shared variant=\"\" graph");
        assert_eq!(manifest.graphs[idx_loop].variant, "");
        assert_eq!(manifest.graphs[idx_loop].name, format!("Prefill-{cap}"));

        // TerminalPrefill stays strictly variant-scoped!
        let term_base = select_shape_with_drafts_variant(
            &config, &manifest, GraphKind::TerminalPrefill, 1, cap, 0, 0, 0, SamplingMode::General, "",
        )
        .unwrap();
        let term_loop = select_shape_with_drafts_variant(
            &config, &manifest, GraphKind::TerminalPrefill, 1, cap, 0, 0, 0, SamplingMode::General, "loop_t3",
        )
        .unwrap();
        assert_ne!(term_base, term_loop);
        assert_eq!(manifest.graphs[term_loop].variant, "loop_t3");
    }

    // 3. Prefill 128 (terminal-capable) resolves strictly to "loop_t3"!
    let p128_base = select_shape_with_drafts_variant(
        &config, &manifest, GraphKind::Prefill, 1, 128, 0, 0, 0, SamplingMode::General, "",
    )
    .unwrap();
    let p128_loop = select_shape_with_drafts_variant(
        &config, &manifest, GraphKind::Prefill, 1, 128, 0, 0, 0, SamplingMode::General, "loop_t3",
    )
    .unwrap();
    assert_ne!(p128_base, p128_loop);
    assert_eq!(manifest.graphs[p128_base].variant, "");
    assert_eq!(manifest.graphs[p128_loop].variant, "loop_t3");

    // 4. Fail-closed: if loop_t3 omits Prefill 128, selecting ("loop_t3", Prefill, 128) MUST FAIL!
    let mut missing_128_cfg = config.clone();
    let mut missing_128_man = manifest.clone();
    missing_128_cfg
        .contract
        .graphs
        .retain(|g| g.graph != "Prefill-128-loop_t3");
    missing_128_man
        .graphs
        .retain(|g| g.name != "Prefill-128-loop_t3");
    assert!(
        select_shape_with_drafts_variant(
            &missing_128_cfg,
            &missing_128_man,
            GraphKind::Prefill,
            1,
            128,
            0,
            0,
            0,
            SamplingMode::General,
            "loop_t3",
        )
        .is_err(),
        "missing loop_t3 Prefill 128 must fail closed and never fall back to variant=\"\""
    );

    // 5. Fail-closed: if loop_t3 omits TerminalPrefill 4096 (without its own Prefill 4096),
    //    catalog::validate MUST FAIL!
    let mut missing_term_cfg = config.clone();
    let mut missing_term_man = manifest.clone();
    missing_term_cfg
        .contract
        .graphs
        .retain(|g| g.graph != "TerminalPrefill-4096-loop_t3");
    missing_term_man
        .graphs
        .retain(|g| g.name != "TerminalPrefill-4096-loop_t3");
    assert!(
        catalog::validate(&missing_term_cfg, &missing_term_man).is_err(),
        "missing loop_t3 TerminalPrefill 4096 without own Prefill 4096 must fail closed"
    );

    // 6. Contract bound core parameters distinguish stock ("") from looped ("loop_t3"):
    let bound_base = config.contract.bound_core_parameters_for_variant("").unwrap();
    let bound_loop = config
        .contract
        .bound_core_parameters_for_variant("loop_t3")
        .unwrap();
    assert!(bound_base.contains(crate::overlay::OVERLAY_SLOT_PARAMETER));
    assert!(!bound_base.contains("loop_cd_omega"));
    assert!(bound_loop.contains(crate::overlay::OVERLAY_SLOT_PARAMETER));
    assert!(bound_loop.contains("loop_cd_omega"));
}
