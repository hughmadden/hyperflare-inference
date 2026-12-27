/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::ServerConfig;
use crate::{
    Result,
    execution::ExecutionManifest,
    frontend::{
        Asset, Frontend, FrontendAssets, FrontendSettings,
        images::{ImageLimits, ImageProcessor},
    },
    model::ModelConfig,
    scheduler::SchedulerLimits,
};
use serde_json::Value;

#[derive(PartialEq, Eq)]
struct FrontendCacheKey {
    assets: Option<Value>,
    frontend: Option<Value>,
    template_defaults: Option<Value>,
    contract_frontend: Option<Value>,
}

pub(crate) struct PreloadedFrontend {
    key: FrontendCacheKey,
    frontend: Frontend,
}

fn frontend_cache_key(object: &serde_json::Map<String, Value>) -> FrontendCacheKey {
    FrontendCacheKey {
        assets: object.get("assets").cloned(),
        frontend: object.get("frontend").cloned(),
        template_defaults: object.get("template_defaults").cloned(),
        contract_frontend: object
            .get("model_contract")
            .and_then(|c| c.get("frontend"))
            .cloned(),
    }
}

fn load_frontend_inner(
    object: &serde_json::Map<String, Value>,
    frontend_settings: &FrontendSettings,
    contract_frontend: &crate::model::contract::FrontendContract,
    require_boundary_marks: bool,
) -> Result<Frontend> {
    let assets = object
        .get("assets")
        .and_then(Value::as_object)
        .ok_or("assets must contain verified frontend descriptors")?;
    let jinja = matches!(
        frontend_settings.prompt_encoder,
        crate::frontend::PromptEncoder::Jinja
    );
    let expected = if jinja {
        &["tokenizer", "chat_template"][..]
    } else {
        &["tokenizer"][..]
    };
    if assets.len() != expected.len() || expected.iter().any(|name| !assets.contains_key(*name)) {
        return Err(
            format!("runtime assets must contain exactly {}", expected.join(" and ")).into(),
        );
    }
    let asset = |name: &str| -> Result<Asset> {
        let descriptor = assets
            .get(name)
            .ok_or_else(|| format!("missing asset {name}"))?;
        Ok(Asset {
            range: match (descriptor.get("offset"), descriptor.get("nbytes")) {
                (None, None) => None,
                (Some(offset), Some(size)) => Some((
                    offset.as_u64().ok_or("invalid asset offset")?,
                    usize::try_from(size.as_u64().ok_or("invalid asset size")?)
                        .map_err(|_| "asset size exceeds usize")?,
                )),
                _ => return Err("asset range requires offset and nbytes".into()),
            },
            path: descriptor
                .get("path")
                .and_then(Value::as_str)
                .ok_or("asset path must be a string")?
                .into(),
            sha256: descriptor
                .get("sha256")
                .and_then(Value::as_str)
                .ok_or("asset sha256 must be a string")?
                .into(),
        })
    };
    let mut defaults = match object.get("template_defaults") {
        None => serde_json::Map::new(),
        Some(Value::Object(defaults)) => defaults.clone(),
        _ => return Err("template_defaults must be an object".into()),
    };
    defaults
        .entry("add_generation_prompt")
        .or_insert(Value::Bool(true));
    let assets = FrontendAssets {
        tokenizer: asset("tokenizer")?,
        tokens: frontend_settings.tokenizer.clone(),
        chat_template: jinja.then(|| asset("chat_template")).transpose()?,
    };
    let frontend = if require_boundary_marks {
        Frontend::load_with_settings(assets, defaults, frontend_settings)?
    } else {
        Frontend::load_with_settings_unmarked(assets, defaults, frontend_settings)?
    };
    let declared = crate::model::declared_control_tokens(&frontend, contract_frontend)?;
    let frontend = frontend
        .with_controls(declared)
        .with_reasoning_effort(contract_frontend.reasoning_effort.clone());
    frontend.validate_declared_reasoning_effort()?;
    frontend.prepare_token_bytes()?;
    let _ = frontend.reasoning_effort_vocabulary();
    Ok(frontend)
}

/// Pre-load the tokenizer and chat template from prepared server config on a background CPU thread.
#[cfg(any(feature = "runtime-core", test))]
pub(crate) fn preload_frontend(server_config: &Value) -> Result<PreloadedFrontend> {
    let object = server_config
        .as_object()
        .ok_or("server configuration must be a JSON object")?;
    let frontend_settings: FrontendSettings = serde_json::from_value(
        object
            .get("frontend")
            .ok_or("prepared frontend settings are required")?
            .clone(),
    )
    .map_err(|error| {
        crate::ExecutionError::Manifest(crate::Failure::caused_by(
            "invalid prepared frontend settings",
            error,
        ))
    })?;
    let contract: crate::model::PreparedContract = serde_json::from_value(
        object
            .get("model_contract")
            .ok_or("prepared model contract is required")?
            .clone(),
    )
    .map_err(|error| {
        crate::ExecutionError::Manifest(crate::Failure::caused_by(
            "invalid prepared model contract",
            error,
        ))
    })?;
    let frontend = load_frontend_inner(
        object,
        &frontend_settings,
        &contract.frontend,
        contract.has_text_output(),
    )?;
    Ok(PreloadedFrontend {
        key: frontend_cache_key(object),
        frontend,
    })
}

pub struct Bootstrap {
    pub model: ModelConfig,
    pub frontend: Frontend,
    pub images: Option<ImageProcessor>,
    pub server: ServerConfig,
}
impl Bootstrap {
    pub fn load(json: &str, manifest: &ExecutionManifest) -> Result<Self> {
        Self::load_with_preloaded(json, manifest, None)
    }

    pub(crate) fn load_with_preloaded(
        json: &str,
        manifest: &ExecutionManifest,
        preloaded: Option<PreloadedFrontend>,
    ) -> Result<Self> {
        let bootstrap = Self::load_inner(json, manifest, preloaded).map_err(|error| match error {
            crate::Error::Execution(crate::ExecutionError::State(_)) => {
                crate::ExecutionError::Manifest(crate::Failure::caused_by(error.to_string(), error))
                    .into()
            }
            _ => error,
        })?;
        flare_eos::trim_host_heap();
        Ok(bootstrap)
    }

    fn load_inner(
        json: &str,
        manifest: &ExecutionManifest,
        preloaded: Option<PreloadedFrontend>,
    ) -> Result<Self> {
        let value: Value = serde_json::from_str(json).map_err(|error| {
            crate::ExecutionError::Manifest(crate::Failure::caused_by(
                format!("invalid server configuration JSON: {error}"),
                error,
            ))
        })?;
        let object = value
            .as_object()
            .ok_or("server configuration must be a JSON object")?;
        if object.contains_key("generation_defaults") || object.contains_key("eos_token_ids") {
            return Err("sampling and token defaults require typed core fields".into());
        }
        let text = |name: &str| {
            object
                .get(name)
                .and_then(Value::as_str)
                .ok_or_else(|| format!("server configuration requires string {name}"))
        };
        let integer = |name: &str, default: Option<u64>| {
            object
                .get(name)
                .map(|value| {
                    value.as_u64().ok_or_else(|| {
                        format!("server configuration {name} must be a nonnegative integer")
                    })
                })
                .unwrap_or_else(|| {
                    default.ok_or_else(|| format!("server configuration requires {name}"))
                })
        };
        let identity = text("identity")?;
        let frontend_settings: FrontendSettings = serde_json::from_value(
            object
                .get("frontend")
                .ok_or("prepared frontend settings are required")?
                .clone(),
        )
        .map_err(|error| {
            crate::ExecutionError::Manifest(crate::Failure::caused_by(
                "invalid prepared frontend settings",
                error,
            ))
        })?;
        let contract: crate::model::PreparedContract = serde_json::from_value(
            object
                .get("model_contract")
                .ok_or("model_contract metadata is required")?
                .clone(),
        )
        .map_err(|error| {
            crate::ExecutionError::Manifest(crate::Failure::caused_by(
                format!("invalid model_contract metadata: {error}"),
                error,
            ))
        })?;
        let (sampling_defaults, sampling_ranges) =
            if contract.is_diffusion_only() && object.get("sampling_defaults").is_none_or(Value::is_null)
            {
                (
                    crate::model::SamplingParameters::default(),
                    crate::model::SamplingRanges::default(),
                )
            } else {
                let mut sampling = object
                    .get("sampling_defaults")
                    .and_then(Value::as_object)
                    .ok_or("prepared sampling defaults are required")?
                    .clone();
                let sampling_ranges: crate::model::SamplingRanges = serde_json::from_value(
                    sampling
                        .remove("ranges")
                        .unwrap_or_else(|| serde_json::json!({})),
                )
                .map_err(|error| {
                    crate::ExecutionError::Manifest(crate::Failure::caused_by(
                        "invalid prepared sampling ranges",
                        error,
                    ))
                })?;
                let sampling_defaults: crate::model::SamplingParameters =
                    serde_json::from_value(Value::Object(sampling)).map_err(|error| {
                        crate::ExecutionError::Manifest(crate::Failure::caused_by(
                            "invalid prepared sampling defaults",
                            error,
                        ))
                    })?;
                sampling_ranges.validate(&sampling_defaults)?;
                (sampling_defaults, sampling_ranges)
            };

        if identity.len() != 64 || !identity.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return Err("model identity must be 64 hexadecimal characters".into());
        }
        let mut digest = [0u8; 32];
        for (index, byte) in digest.iter_mut().enumerate() {
            *byte =
                u8::from_str_radix(&identity[index * 2..index * 2 + 2], 16).map_err(|error| {
                    crate::ExecutionError::Manifest(crate::Failure::caused_by(
                        error.to_string(),
                        error,
                    ))
                })?;
        }
        let diffusion_only = contract.is_diffusion_only();
        let prepared_sequence_tokens = usize::try_from(integer("max_sequence_tokens", None)?)
            .map_err(|_| "prepared context extent overflow")?;
        let mut model = ModelConfig {
            completion_token_capacity: manifest.completion_token_capacity,
            max_top_logprobs: manifest.max_top_logprobs()?,
            logprob_token_id_capacity: manifest.logprob_token_id_capacity(),
            prepared_sequence_tokens,
            contract,
            model_id: text("model_id")?.into(),
            identity: digest,
            limits: SchedulerLimits {
                request_slots: manifest.max_active.next_power_of_two(),
                max_active: usize::try_from(integer(
                    "max_active",
                    Some(manifest.max_active as u64),
                )?)
                .map_err(|_| "runtime concurrency exceeds usize")?,
                max_sequence_tokens: prepared_sequence_tokens,
                prefill_chunk_size: usize::try_from(integer(
                    "prefill_chunk_size",
                    Some(if diffusion_only { 0 } else { 4096 }),
                )?)
                    .map_err(|error| {
                        crate::ExecutionError::Manifest(crate::Failure::caused_by(
                            "prefill chunk extent overflow",
                            error,
                        ))
                    })?,
                pages: u32::try_from(integer("pages", diffusion_only.then_some(0))?).map_err(|error| {
                    crate::ExecutionError::Manifest(crate::Failure::caused_by(
                        "page capacity overflow",
                        error,
                    ))
                })?,
                snapshots: u32::try_from(integer("snapshots", diffusion_only.then_some(0))?).map_err(|error| {
                    crate::ExecutionError::Manifest(crate::Failure::caused_by(
                        "state row capacity overflow",
                        error,
                    ))
                })?,
            },
            eos_token_ids: frontend_settings.eos_token_ids.clone(),
            sampling_defaults,
            sampling_ranges,
            speculative_token_capacity: usize::try_from(integer("speculative_token_capacity", Some(0))?).map_err(|_| "speculative token capacity exceeds usize")?,
            decode_weight_bytes: integer("decode_weight_bytes", Some(0))?,
            speculative_fixed_width: object
                .get("speculative_fixed_width")
                .filter(|v| !v.is_null())
                .map(|v| {
                    v.as_u64()
                        .and_then(|v| usize::try_from(v).ok())
                        .ok_or("speculative_fixed_width must be an integer or null")
                })
                .transpose()?,
            speculative_widths: object
                .get("speculative_widths")
                .map(|v| {
                    v.as_array()
                        .ok_or("speculative_widths must be an array")?
                        .iter()
                        .map(|w| {
                            w.as_u64()
                                .and_then(|v| usize::try_from(v).ok())
                                .ok_or("invalid speculative width")
                        })
                        .collect::<std::result::Result<Vec<_>, _>>()
                })
                .transpose()?
                .unwrap_or_default(),
            max_new_tokens: u32::try_from(integer(
                "max_new_tokens",
                Some(if diffusion_only {
                    0
                } else {
                    integer("max_sequence_tokens", None)?
                }),
            )?)
            .map_err(|error| {
                crate::ExecutionError::Manifest(crate::Failure::caused_by(
                    "default output limit overflow",
                    error,
                ))
            })?,
            device_pages: match object.get("device_pages").filter(|v| !v.is_null()) {
                None => None,
                Some(_) => Some(u32::try_from(integer("device_pages", None)?).map_err(|error| {
                    crate::ExecutionError::Manifest(crate::Failure::caused_by(
                        "device KV page capacity overflow",
                        error,
                    ))
                })?),
            },
        };
        model
            .contract
            .graphs
            .retain(|g| manifest.graphs.iter().any(|m| m.name == g.graph));
        model.fit_context();
        crate::model::catalog::validate(&model, manifest)?;
        if let Some(value) = object
            .get("core_parameter_defaults")
            .filter(|value| !value.is_null())
        {
            let overrides = parse_core_parameter_defaults(value)?;
            crate::model::contract::apply_core_parameter_defaults(
                &mut model.contract.core_parameters,
                &overrides,
            )?;
        }
        let frontend = match preloaded {
            Some(preloaded) if preloaded.key == frontend_cache_key(object) => preloaded.frontend,
            _ => load_frontend_inner(
                object,
                &frontend_settings,
                &model.contract.frontend,
                model.contract.has_text_output(),
            )?,
        };
        if frontend_settings
            .image
            .as_ref()
            .map(|settings| settings.preparation_kind())
            != model.contract.frontend.image_preparation
        {
            return Err("image preparation identifier differs from its settings".into());
        }
        let images = if model.contract.vision.enabled() {
            let image_settings = frontend_settings
                .image
                .ok_or("vision requires prepared image settings")?;
            let mut processor = ImageProcessor::load(
                image_settings,
                image_limits(&model.contract.vision, model.limits.max_sequence_tokens)?,
            )?
            .with_video_settings(frontend_settings.video)?;
            validate_loaded_image_processor(&model, &mut processor, Some(&frontend))?;
            Some(processor)
        } else {
            if frontend_settings.image.is_some() {
                return Err("text-only model must not declare image settings".into());
            }
            if frontend_settings.video.is_some() {
                return Err("text-only model must not declare video settings".into());
            }
            None
        };
        let optional_text = |name: &str| match object.get(name) {
            None => Ok(String::new()),
            Some(Value::String(value)) => Ok(value.clone()),
            Some(_) => Err(format!("server configuration {name} must be a string")),
        };
        let served_names = match object.get("served_names") {
            None => Vec::new(),
            Some(Value::Array(names)) => names
                .iter()
                .map(|name| name.as_str().map(str::to_owned))
                .collect::<Option<Vec<_>>>()
                .ok_or("served_names must contain strings")?,
            Some(_) => return Err("served_names must be an array".into()),
        };
        let allowed_origins = match object.get("allowed_origins") {
            None => Vec::new(),
            Some(Value::Array(origins)) => {
                let raw = origins
                    .iter()
                    .map(|origin| origin.as_str().map(str::to_owned))
                    .collect::<Option<Vec<_>>>()
                    .ok_or("allowed_origins must contain strings")?;
                super::normalize_allowed_origins(&raw)?
            }
            Some(_) => return Err("allowed_origins must be an array".into()),
        };
        let model_aliases = match object.get("model_aliases").filter(|v| !v.is_null()) {
            None => Vec::new(),
            Some(Value::Array(entries)) => {
                let mut parsed = Vec::with_capacity(entries.len());
                for entry in entries {
                    let map = entry
                        .as_object()
                        .ok_or("model_aliases entries must be JSON objects")?;
                    let name = map
                        .get("name")
                        .and_then(Value::as_str)
                        .ok_or("model_aliases entry requires string name")?
                        .to_owned();
                    let mut core_parameters = crate::model::CoreParameters::new();
                    match map.get("core_parameters").filter(|v| !v.is_null()) {
                        None => {}
                        Some(Value::Object(params)) => {
                            for (key, value) in params {
                                if key.is_empty() {
                                    return Err(
                                        "model_aliases core_parameters names must be nonempty"
                                            .into(),
                                    );
                                }
                                let wide = value.as_f64().ok_or_else(|| {
                                    format!(
                                        "model_aliases.{name}.core_parameters.{key} must be a finite FP32 number"
                                    )
                                })?;
                                let narrowed = crate::model::contract::narrow_core_parameter(wide)
                                    .ok_or_else(|| {
                                        format!(
                                            "model_aliases.{name}.core_parameters.{key} is outside the finite FP32 range"
                                        )
                                    })?;
                                core_parameters.insert(key.clone(), narrowed);
                            }
                        }
                        Some(_) => {
                            return Err(
                                "model_aliases entry requires object core_parameters".into()
                            );
                        }
                    }
                    let mut allowed_core_parameters = std::collections::BTreeMap::new();
                    match map.get("allowed_core_parameters").filter(|v| !v.is_null()) {
                        None => {}
                        Some(Value::Object(allowed)) => {
                            for (key, values) in allowed {
                                if key.is_empty() {
                                    return Err(
                                        "model_aliases allowed_core_parameters names must be nonempty"
                                            .into(),
                                    );
                                }
                                let entries = values.as_array().ok_or_else(|| {
                                    format!(
                                        "model_aliases.{name}.allowed_core_parameters.{key} must be an array of finite FP32 numbers"
                                    )
                                })?;
                                if entries.is_empty() {
                                    return Err(format!(
                                        "model_aliases.{name}.allowed_core_parameters.{key} must not be empty"
                                    )
                                    .into());
                                }
                                let mut parsed_values = Vec::with_capacity(entries.len());
                                for value in entries {
                                    let wide = value.as_f64().ok_or_else(|| {
                                        format!(
                                            "model_aliases.{name}.allowed_core_parameters.{key} values must be finite FP32 numbers"
                                        )
                                    })?;
                                    let narrowed = crate::model::contract::narrow_core_parameter(
                                        wide,
                                    )
                                    .ok_or_else(|| {
                                        format!(
                                            "model_aliases.{name}.allowed_core_parameters.{key} value is outside the finite FP32 range"
                                        )
                                    })?;
                                    parsed_values.push(narrowed);
                                }
                                allowed_core_parameters.insert(key.clone(), parsed_values);
                            }
                        }
                        Some(_) => {
                            return Err(
                                "model_aliases allowed_core_parameters must be an object".into()
                            );
                        }
                    }
                    let locked_keys = core_parameters.keys().cloned().collect();
                    parsed.push(super::models::ModelAlias {
                        name,
                        core_parameters,
                        locked_keys,
                        allowed_core_parameters,
                    });
                }
                super::models::validate_and_resolve_aliases(&model.contract, &parsed)?
            }
            Some(_) => return Err("model_aliases must be an array".into()),
        };
        let (mut scheduling_policy, diffusion_scheduling_policy) = match object.get("scheduler_policy") {
            None => (
                crate::scheduler::PolicyConfig::default(),
                crate::scheduler::DiffusionPolicyConfig::default(),
            ),
            Some(Value::String(value)) if value == "balanced" => (
                crate::scheduler::PolicyConfig::default(),
                crate::scheduler::DiffusionPolicyConfig::default(),
            ),
            Some(Value::String(value)) if value == "throughput" => (
                crate::scheduler::PolicyConfig::throughput(),
                crate::scheduler::DiffusionPolicyConfig::throughput(),
            ),
            Some(Value::String(value)) if value == "interactive" => {
                reject_for_diffusion(model.contract.is_diffusion_only(), "scheduler_policy=interactive")?;
                (
                    crate::scheduler::PolicyConfig::interactive(),
                    crate::scheduler::DiffusionPolicyConfig::default(),
                )
            }
            Some(_) => return Err("scheduler_policy must be balanced, throughput or interactive".into()),
        };
        for (name, coefficient, positive) in [
            ("scheduler_terminal_value", &mut scheduling_policy.terminal_value, false),
            ("scheduler_terminal_age_price", &mut scheduling_policy.terminal_age_price, false),
            ("scheduler_output_token_value", &mut scheduling_policy.output_token_value, true),
            ("scheduler_token_fairness", &mut scheduling_policy.token_fairness, false),
            ("scheduler_delivery_fairness", &mut scheduling_policy.delivery_fairness, false),
            ("scheduler_decode_age_price", &mut scheduling_policy.decode_age_price, false),
            ("scheduler_adaptation_ms", &mut scheduling_policy.adaptation_ms, true),
            ("scheduler_ttft_target_ms", &mut scheduling_policy.ttft_target_ms, false),
        ] {
            if let Some(value) = object.get(name) {
                reject_for_diffusion(model.contract.is_diffusion_only(), name)?;
                *coefficient = value.as_f64()
                    .filter(|value| value.is_finite() && *value >= 0.0 && (!positive || *value > 0.0))
                    .ok_or_else(|| if positive { format!("{name} must be finite and positive") }
                        else { format!("{name} must be finite and nonnegative") })?;
            }
        }
        if let Some(value) = object.get("scheduler_checkpoint_extra_work_fraction") {
            reject_for_diffusion(
                model.contract.is_diffusion_only(),
                "scheduler_checkpoint_extra_work_fraction",
            )?;
            scheduling_policy.checkpoint_extra_work_fraction = value.as_f64()
                .filter(|value| value.is_finite() && (0.0..=1.0).contains(value))
                .ok_or("scheduler_checkpoint_extra_work_fraction must be finite and between zero and one")?;
        }
        if let Some(value) = object.get("scheduler_ttft_max_chunk") {
            reject_for_diffusion(model.contract.is_diffusion_only(), "scheduler_ttft_max_chunk")?;
            scheduling_policy.ttft_max_chunk = value.as_u64().and_then(|v| usize::try_from(v).ok())
                .ok_or("scheduler_ttft_max_chunk must be a nonnegative integer")?;
        }
        if let Some(value) = object.get("scheduler_ttft_decode_interleave") {
            reject_for_diffusion(model.contract.is_diffusion_only(), "scheduler_ttft_decode_interleave")?;
            scheduling_policy.ttft_decode_interleave = value.as_u64().and_then(|v| u32::try_from(v).ok())
                .ok_or("scheduler_ttft_decode_interleave must be a nonnegative 32-bit integer")?;
        }
        if let Some(value) = object.get("scheduler_ttft_order") {
            reject_for_diffusion(model.contract.is_diffusion_only(), "scheduler_ttft_order")?;
            use crate::scheduler::TtftOrder;
            scheduling_policy.ttft_order = match value.as_str() {
                Some("oldest") => TtftOrder::Oldest,
                Some("shortest") => TtftOrder::Shortest,
                _ => return Err("scheduler_ttft_order must be \"oldest\" or \"shortest\"".into()),
            };
        }
        if let Some(value) = object.get("scheduler_prefill_tail_merge") {
            reject_for_diffusion(model.contract.is_diffusion_only(), "scheduler_prefill_tail_merge")?;
            scheduling_policy.prefill_tail_merge = value
                .as_bool()
                .ok_or("scheduler_prefill_tail_merge must be a boolean")?;
        }
        if let Some(value) = object.get("scheduler_prefill_tail_balance") {
            reject_for_diffusion(model.contract.is_diffusion_only(), "scheduler_prefill_tail_balance")?;
            scheduling_policy.prefill_tail_balance = value
                .as_bool()
                .ok_or("scheduler_prefill_tail_balance must be a boolean")?;
        }
        if let Some(value) = object.get("scheduler_prefill_merge_min_rows") {
            reject_for_diffusion(model.contract.is_diffusion_only(), "scheduler_prefill_merge_min_rows")?;
            scheduling_policy.prefill_merge_min_rows = value.as_u64().and_then(|v| usize::try_from(v).ok())
                .ok_or("scheduler_prefill_merge_min_rows must be a nonnegative integer")?;
        }
        if let Some(value) = object.get("scheduler_prefix_coalesce_wait_fraction") {
            reject_for_diffusion(
                model.contract.is_diffusion_only(),
                "scheduler_prefix_coalesce_wait_fraction",
            )?;
            scheduling_policy.prefix_coalesce_wait_fraction = value
                .as_f64()
                .filter(|value| value.is_finite() && *value >= 0.0)
                .ok_or("scheduler_prefix_coalesce_wait_fraction must be finite and nonnegative")?;
        }
        for (name, field) in [
            (
                "scheduler_prefix_coalesce_min_wait_ms",
                &mut scheduling_policy.prefix_coalesce_min_wait_ms,
            ),
            (
                "scheduler_prefix_coalesce_max_wait_ms",
                &mut scheduling_policy.prefix_coalesce_max_wait_ms,
            ),
        ] {
            if let Some(value) = object.get(name) {
                reject_for_diffusion(model.contract.is_diffusion_only(), name)?;
                *field = value
                    .as_u64()
                    .ok_or_else(|| format!("{name} must be a nonnegative integer"))?;
            }
        }
        scheduling_policy.validate_prefix_policy()?;
        if let Some(value) = object.get("mtp_adaptive_verification_alpha") {
            reject_for_diffusion(
                model.contract.is_diffusion_only(),
                "mtp_adaptive_verification_alpha",
            )?;
            match value {
                serde_json::Value::Number(_) => {
                    scheduling_policy.adaptive_verification_alpha = value
                        .as_f64()
                        .filter(|v| v.is_finite() && *v > 0.0)
                        .ok_or("adaptive verification alpha must be finite and greater than zero")?;
                    scheduling_policy.adaptive_verification_alpha_by_batch.clear();
                }
                serde_json::Value::String(spec) => {
                    let (alpha, schedule) =
                        crate::scheduler::PolicyConfig::parse_adaptive_verification_alpha(spec)?;
                    scheduling_policy.adaptive_verification_alpha = alpha;
                    scheduling_policy.adaptive_verification_alpha_by_batch = schedule;
                }
                _ => {
                    return Err(
                        "adaptive verification alpha must be a finite positive number or max_batch:alpha schedule"
                            .into(),
                    );
                }
            }
        }
        let sleep_from_config = object
            .get("sleep_on_idle_from_config")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let raw_sleep_on_idle = object
            .get("sleep_on_idle_seconds")
            .filter(|value| !value.is_null())
            .map(|value| {
                value
                    .as_u64()
                    .filter(|&secs| secs > 0)
                    .map(std::time::Duration::from_secs)
                    .ok_or_else(|| {
                        crate::Error::from(
                            "server configuration sleep_on_idle_seconds must be a positive integer",
                        )
                    })
            })
            .transpose()?;
        let sleep_on_idle_level = match object.get("sleep_on_idle_level").filter(|v| !v.is_null()) {
            None => crate::execution::IdleSleepLevel::Auto,
            Some(Value::String(s)) => s.parse::<crate::execution::IdleSleepLevel>()?,
            Some(Value::Number(n)) if n.as_u64() == Some(1) => {
                crate::execution::IdleSleepLevel::Level1
            }
            Some(Value::Number(n)) if n.as_u64() == Some(2) => {
                crate::execution::IdleSleepLevel::Level2
            }
            Some(_) => {
                return Err(
                    "server configuration sleep_on_idle_level must be 1, 2, or \"auto\"".into(),
                );
            }
        };
        let wake_from_config = object
            .get("wake_on_request_from_config")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let raw_wake_on_request = match object.get("wake_on_request").filter(|v| !v.is_null()) {
            None => None,
            Some(Value::Bool(b)) => Some(*b),
            Some(_) => return Err("server configuration wake_on_request must be a boolean".into()),
        };
        let (sleep_on_idle, wake_on_request) = resolve_server_sleep_wake(
            raw_sleep_on_idle,
            sleep_from_config,
            raw_wake_on_request,
            wake_from_config,
            model.contract.is_diffusion_only(),
        )?;
        let admin_bind = match object.get("admin_bind").filter(|v| !v.is_null()) {
            None => None,
            Some(Value::String(raw)) => {
                let parsed: std::net::SocketAddr = raw.parse().map_err(|error| {
                    crate::ExecutionError::Manifest(crate::Failure::caused_by(
                        format!("invalid admin_bind socket address: {error}"),
                        error,
                    ))
                })?;
                if !parsed.ip().to_canonical().is_loopback() {
                    return Err(format!(
                        "server configuration admin_bind {parsed} must use a loopback IP address"
                    )
                    .into());
                }
                Some(parsed)
            }
            Some(_) => return Err("server configuration admin_bind must be a socket address string".into()),
        };
        let lora_dir = Some(optional_text("lora_dir")?)
            .filter(|dir| !dir.is_empty())
            .map(std::path::PathBuf::from);
        let lora_overlays = match object.get("lora_overlays").filter(|v| !v.is_null()) {
            None => Vec::new(),
            Some(Value::Array(entries)) => {
                let mut parsed = Vec::with_capacity(entries.len());
                for entry in entries {
                    let map = entry
                        .as_object()
                        .ok_or("lora_overlays entries must be JSON objects")?;
                    let name = map
                        .get("name")
                        .and_then(Value::as_str)
                        .filter(|n| !n.is_empty())
                        .ok_or("lora_overlays entry requires non-empty string name")?
                        .to_owned();
                    let path = map
                        .get("path")
                        .and_then(Value::as_str)
                        .filter(|p| !p.is_empty())
                        .ok_or("lora_overlays entry requires non-empty string path")?;
                    let slot = match map.get("slot").filter(|v| !v.is_null()) {
                        None => None,
                        Some(v) => Some(
                            v.as_u64()
                                .and_then(|n| usize::try_from(n).ok())
                                .ok_or("lora_overlays.slot must be a non-negative integer")?,
                        ),
                    };
                    let scale = match map.get("scale").filter(|v| !v.is_null()) {
                        None => 1.0_f32,
                        Some(v) => {
                            let wide = v
                                .as_f64()
                                .ok_or("lora_overlays.scale must be a finite number")?;
                            crate::model::contract::narrow_core_parameter(wide)
                                .ok_or("lora_overlays.scale is outside finite FP32 range")?
                        }
                    };
                    let alias = match map.get("alias").filter(|v| !v.is_null()) {
                        None => None,
                        Some(Value::String(s)) if !s.is_empty() => Some(s.clone()),
                        Some(_) => return Err("lora_overlays.alias must be a non-empty string".into()),
                    };
                    let uncensored_alias =
                        match map.get("uncensored_alias").filter(|v| !v.is_null()) {
                            None => None,
                            Some(Value::String(s)) if !s.is_empty() => Some(s.clone()),
                            Some(_) => {
                                return Err(
                                    "lora_overlays.uncensored_alias must be a non-empty string"
                                        .into(),
                                );
                            }
                        };
                    let allowed_scales = match map.get("allowed_scales").filter(|v| !v.is_null()) {
                        None => Vec::new(),
                        Some(Value::Array(arr)) => {
                            let mut scales = Vec::with_capacity(arr.len());
                            for item in arr {
                                let wide = item.as_f64().ok_or(
                                    "lora_overlays.allowed_scales values must be finite numbers",
                                )?;
                                scales.push(
                                    crate::model::contract::narrow_core_parameter(wide).ok_or(
                                        "lora_overlays.allowed_scales value is outside finite FP32 range",
                                    )?,
                                );
                            }
                            scales
                        }
                        Some(_) => {
                            return Err("lora_overlays.allowed_scales must be an array".into());
                        }
                    };
                    parsed.push(super::overlays::StartupLoraOverlay {
                        name,
                        path: std::path::PathBuf::from(path),
                        slot,
                        scale,
                        alias,
                        uncensored_alias,
                        allowed_scales,
                    });
                }
                parsed
            }
            Some(_) => return Err("lora_overlays must be an array".into()),
        };
        let thinking_loop_guard = match object.get("thinking_loop_guard").filter(|v| !v.is_null()) {
            None => super::ThinkingLoopGuardMode::Off,
            Some(Value::String(s)) => s
                .parse::<super::ThinkingLoopGuardMode>()
                .map_err(|error| format!("server configuration {error}"))?,
            Some(_) => {
                return Err("server configuration thinking_loop_guard must be a string".into());
            }
        };
        let alias_thinking_loop_guards = match object
            .get("alias_thinking_loop_guards")
            .filter(|v| !v.is_null())
        {
            None => std::collections::BTreeMap::new(),
            Some(Value::Object(map)) => {
                let mut parsed = std::collections::BTreeMap::new();
                for (alias, value) in map {
                    if alias.trim().is_empty() {
                        return Err(
                            "server configuration alias_thinking_loop_guards keys must be nonempty"
                                .into(),
                        );
                    }
                    let mode = value
                        .as_str()
                        .ok_or_else(|| {
                            format!(
                                "server configuration alias_thinking_loop_guards.{alias} must be a string"
                            )
                        })?
                        .parse::<super::ThinkingLoopGuardMode>()
                        .map_err(|error| {
                            format!(
                                "server configuration alias_thinking_loop_guards.{alias}: {error}"
                            )
                        })?;
                    parsed.insert(alias.clone(), mode);
                }
                parsed
            }
            Some(_) => {
                return Err(
                    "server configuration alias_thinking_loop_guards must be a JSON object".into(),
                );
            }
        };
        let lora_span_decode_skip = match object
            .get("lora_span_decode_skip")
            .filter(|v| !v.is_null())
        {
            None => true,
            Some(Value::Bool(v)) => *v,
            Some(_) => {
                return Err("server configuration lora_span_decode_skip must be boolean".into());
            }
        };
        let server = ServerConfig {
            log_to_stderr: true,
            scheduling_policy,
            diffusion_scheduling_policy,
            sleep_on_idle,
            sleep_on_idle_level,
            wake_on_request,
            qos_verifier: None,
            admin_bind,
            lora_dir,
            lora_overlays,
            lora_span_decode_skip,
            thinking_token_budget: object.get("thinking_token_budget")
                .filter(|value| !value.is_null())
                .map(|value| value.as_u64()
                    .and_then(|value| u32::try_from(value).ok())
                    .filter(|&value| value > 0)
                    .ok_or("server configuration thinking_token_budget must be a positive 32-bit integer"))
                .transpose()?,
            thinking_loop_guard,
            alias_thinking_loop_guards,
            api_key: Some(optional_text("api_key")?).filter(|key| !key.is_empty()),
            allowed_origins,
            admin_api_key: Some(optional_text("admin_api_key")?).filter(|key| !key.is_empty()),
            allow_unauthenticated_admin: object
                .get("allow_unauthenticated_admin")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            owner_header: Some(optional_text("owner_header")?).filter(|h| !h.is_empty()),
            enable_grpc_continuations: object
                .get("enable_grpc_continuations")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            served_names,
            model_aliases,
            context_hint: optional_text("context_hint")?,
            capacity_hint: optional_text("capacity_hint")?,
            video_dir: Some(optional_text("video_dir")?)
                .filter(|dir| !dir.is_empty())
                .map(std::path::PathBuf::from),
            audio_voices_dir: Some(optional_text("audio_voices_dir")?)
                .filter(|dir| !dir.is_empty())
                .map(std::path::PathBuf::from),
            bind: object
                .get("bind")
                .and_then(Value::as_str)
                .unwrap_or("127.0.0.1:8000")
                .parse()
                .map_err(|error| {
                    crate::ExecutionError::Manifest(crate::Failure::caused_by(
                        format!("invalid bind socket address: {error}"),
                        error,
                    ))
                })?,
            queue_capacity: usize::try_from(integer("queue_capacity", Some(16))?).map_err(
                |error| {
                    crate::ExecutionError::Manifest(crate::Failure::caused_by(
                        "request queue capacity overflow",
                        error,
                    ))
                },
            )?,
            event_capacity: usize::try_from(integer("event_capacity", Some(128))?).map_err(
                |error| {
                    crate::ExecutionError::Manifest(crate::Failure::caused_by(
                        "event queue capacity overflow",
                        error,
                    ))
                },
            )?,
            frontend_workers: usize::try_from(integer("frontend_workers", Some(2))?).map_err(
                |error| {
                    crate::ExecutionError::Manifest(crate::Failure::caused_by(
                        "frontend capacity overflow",
                        error,
                    ))
                },
            )?,
            max_body_bytes: usize::try_from(integer("max_body_bytes", Some(32 * 1024 * 1024))?)
                .map_err(|error| {
                    crate::ExecutionError::Manifest(crate::Failure::caused_by(
                        "HTTP body capacity overflow",
                        error,
                    ))
                })?,
        };
        server.validate_thinking_budget(&frontend, &model)?;
        Ok(Self {
            model,
            frontend,
            images,
            server,
        })
    }
}

fn parse_core_parameter_defaults(value: &Value) -> Result<crate::model::CoreParameters> {
    let object = value
        .as_object()
        .ok_or("server configuration core_parameter_defaults must be a JSON object")?;
    let mut result = crate::model::CoreParameters::new();
    for (name, value) in object {
        if name.is_empty() {
            return Err(
                "server configuration core_parameter_defaults names must be nonempty".into(),
            );
        }
        let wide = value.as_f64().ok_or_else(|| {
            format!(
                "server configuration core_parameter_defaults.{name} must be a finite FP32 number"
            )
        })?;
        let narrowed = crate::model::contract::narrow_core_parameter(wide).ok_or_else(|| {
            format!(
                "server configuration core_parameter_defaults.{name} must be a finite FP32 number"
            )
        })?;
        result.insert(name.clone(), narrowed);
    }
    Ok(result)
}

fn reject_for_diffusion(is_diffusion_only: bool, name: &str) -> Result<()> {
    if is_diffusion_only {
        return Err(
            format!("server configuration {name} is not supported for diffusion models").into(),
        );
    }
    Ok(())
}

fn resolve_server_sleep_wake(
    raw_sleep_on_idle: Option<std::time::Duration>,
    sleep_from_config: bool,
    raw_wake_on_request: Option<bool>,
    wake_from_config: bool,
    is_diffusion_only: bool,
) -> Result<(Option<std::time::Duration>, bool)> {
    #[cfg(feature = "runtime-core")]
    {
        use crate::runtime_core::policy::{SettingSource, resolve_sleep_wake};
        let sleep_src = if raw_sleep_on_idle.is_none() {
            SettingSource::Default
        } else if sleep_from_config {
            SettingSource::Config
        } else {
            SettingSource::Cli
        };
        let wake_src = if raw_wake_on_request.is_none() {
            SettingSource::Default
        } else if wake_from_config {
            SettingSource::Config
        } else {
            SettingSource::Cli
        };
        let plan = resolve_sleep_wake(
            raw_sleep_on_idle,
            sleep_src,
            raw_wake_on_request,
            wake_src,
            is_diffusion_only,
        )
        .map_err(crate::Error::from)?;
        if let Some(warning) = plan.warning {
            eprintln!("warning: {warning}");
        }
        Ok((plan.sleep_on_idle, plan.wake_on_request))
    }
    #[cfg(not(feature = "runtime-core"))]
    {
        let _ = (sleep_from_config, wake_from_config, is_diffusion_only);
        let wake = raw_wake_on_request.unwrap_or(raw_sleep_on_idle.is_some());
        Ok((raw_sleep_on_idle, wake))
    }
}

impl ServerConfig {
    pub(super) fn validate_thinking_budget(
        &self,
        frontend: &Frontend,
        model: &ModelConfig,
    ) -> Result<()> {
        if self.thinking_token_budget.is_some() {
            reject_for_diffusion(model.contract.is_diffusion_only(), "thinking_token_budget")?;
            let unsupported = "server configuration thinking_token_budget is not supported by this model's reasoning format";
            let messages = [serde_json::json!({"role":"user", "content":""})];
            let options = serde_json::Map::new();
            let rendered = frontend
                .render_chat(&messages, &options)
                .map_err(|error| format!("{unsupported}: {error}"))?;
            let output = crate::model::prepare_output(
                model,
                frontend,
                &rendered,
                &messages,
                &options,
                false,
                &[],
            )
            .map_err(|error| format!("{unsupported}: {error}"))?;
            super::request::thinking_budget_close(frontend, model, output.content.start)
                .map_err(|error| format!("server configuration {error}"))?
                .ok_or(unsupported)?;
        }
        Ok(())
    }
}

pub(crate) fn validate_loaded_image_processor(
    model: &ModelConfig,
    processor: &mut ImageProcessor,
    frontend: Option<&Frontend>,
) -> Result<()> {
    if let Some(expected) = model.contract.frontend.image_preparation
        && processor.preparation_kind() != expected
    {
        return Err("image preparation identifier differs from its settings".into());
    }
    let bracketed = model.contract.frontend.image_layout
        == Some(crate::model::contract::ImageLayoutKind::Bracketed);
    let row_broken = model.contract.frontend.image_layout
        == Some(crate::model::contract::ImageLayoutKind::RowBroken);
    let image_tokens = model.contract.frontend.image_tokens.as_ref();
    let span = image_tokens.and_then(|layout| layout.span.as_ref());
    if bracketed {
        let tokens =
            image_tokens.ok_or("bracketed image layout requires declared frontend.image_tokens")?;
        if let Some(span) = tokens.span.as_ref() {
            if tokens.feature_token == span.start_token
                || tokens.feature_token == span.end_token
                || span.start_token == span.end_token
            {
                return Err("bracketed image envelope token IDs must be distinct".into());
            }
        } else if processor.envelope().is_none() {
            return Err(
                "bracketed image layout without declared frontend.image_tokens.span requires an image processor with envelope tokens"
                    .into(),
            );
        }
    }
    if row_broken && processor.row_broken_spatial_merge_size().is_none() {
        return Err(
            "row-broken image layout requires a max-side patch-merge image processor".into(),
        );
    }
    let vision = &model.contract.vision;
    let width = processor.patch_features();
    if bracketed {
        let expected = vision.bracketed_patch_features();
        if width != expected {
            return Err(format!(
                "bracketed image layout patch width ({expected}) differs from image processor ({width}); re-export the core with vision.patch_features"
            )
            .into());
        }
    } else if row_broken {
        let expected = vision.row_broken_patch_features();
        if width != expected {
            return Err(format!(
                "row-broken image layout patch width ({expected}) differs from image processor ({width})"
            )
            .into());
        }
    } else if vision.patch_features != 0 && width != vision.patch_features {
        return Err(format!(
            "image preparation patch width ({width}) differs from prepared vision.patch_features ({})",
            vision.patch_features
        )
        .into());
    }
    if let Some(expected_pooling) = processor.expected_patches_per_feature()
        && vision.patches_per_feature != expected_pooling
    {
        return Err(format!(
            "image processor pooling area ({expected_pooling}) differs from prepared vision.patches_per_feature ({})",
            vision.patches_per_feature
        )
        .into());
    }
    let binds_image_context = model.contract.graphs.iter().any(|graph| {
        graph.inputs.iter().any(|input| {
            matches!(
                input.source,
                crate::model::contract::ValueSource::ImageLeftContext
                    | crate::model::contract::ValueSource::ImageRightContext
            )
        })
    });
    if binds_image_context && span.is_none() {
        return Err(
            "graphs binding image context require declared frontend.image_tokens.span".into(),
        );
    }
    let max_envelope = if bracketed {
        processor
            .max_image_tokens()
            .map(|max_tokens| {
                max_tokens
                    .checked_add(2)
                    .ok_or("maximum image envelope overflows")
            })
            .transpose()?
    } else if row_broken {
        processor.max_row_broken_tokens()?
    } else {
        None
    };
    if let (Some(span), Some(max_envelope)) = (span, max_envelope) {
        if model.limits.prefill_chunk_size > 0 && max_envelope > model.limits.prefill_chunk_size {
            return Err(format!(
                "maximum image envelope ({max_envelope} tokens) exceeds prefill_chunk_size ({})",
                model.limits.prefill_chunk_size
            )
            .into());
        }
        if max_envelope > span.max_tokens {
            return Err(format!(
                "maximum image envelope ({max_envelope} tokens) exceeds declared span max_tokens ({})",
                span.max_tokens
            )
            .into());
        }
    }
    if let Some(frontend) = frontend
        && let Some(resolved) = processor.bind_frontend(frontend)?
    {
        let tokens = image_tokens
            .ok_or("image processor with envelope tokens requires declared frontend.image_tokens")?;
        if resolved.image_id != tokens.feature_token {
            return Err(format!(
                "image placeholder token ID ({}) differs from declared frontend.image_tokens.feature_token ({})",
                resolved.image_id, tokens.feature_token
            )
            .into());
        }
        if let Some(span) = tokens.span.as_ref()
            && (resolved.start_id != span.start_token || resolved.end_id != span.end_token)
        {
            return Err(format!(
                "image envelope token IDs ({}, {}) differ from declared frontend.image_tokens.span ({}, {})",
                resolved.start_id, resolved.end_id, span.start_token, span.end_token
            )
            .into());
        }
    }
    if let Some(frontend) = frontend
        && let Some(resolved) = processor.bind_row_broken_frontend(frontend)?
        && let Some(tokens) = image_tokens
    {
        if resolved.image_id != tokens.feature_token {
            return Err(format!(
                "row-broken image token ID ({}) differs from declared frontend.image_tokens.feature_token ({})",
                resolved.image_id, tokens.feature_token
            )
            .into());
        }
        if let Some(span) = tokens.span.as_ref()
            && (resolved.image_id != span.start_token
                || resolved.end_id != span.end_token
                || !span.interior_tokens.contains(&resolved.break_id))
        {
            return Err(format!(
                "row-broken delimiter token IDs ({}, {}, {}) differ from declared frontend.image_tokens.span",
                resolved.image_id, resolved.break_id, resolved.end_id
            )
            .into());
        }
    }
    let glm_markers = if let Some(frontend) = frontend {
        processor.resolve_glm_markers_uncached(frontend)?
    } else {
        None
    };
    if let Some(resolved) = glm_markers {
        let tokens = image_tokens
            .ok_or("GLM image processor requires declared frontend.image_tokens")?;
        if resolved.image_id != tokens.feature_token {
            return Err(format!(
                "GLM image placeholder token ID ({}) differs from declared frontend.image_tokens.feature_token ({})",
                resolved.image_id, tokens.feature_token
            )
            .into());
        }
        if let Some(video_token) = tokens.video_feature_token {
            if resolved.video_id != Some(video_token) {
                return Err(format!(
                    "GLM video placeholder token ID ({:?}) differs from declared frontend.image_tokens.video_feature_token ({video_token})",
                    resolved.video_id
                )
                .into());
            }
            if processor.video_config().is_some_and(|cfg| {
                cfg.framing
                    == crate::frontend::images::video::VideoFramingKind::TimestampedBracketed
            }) {
                resolved.timestamp_delimiters()?;
            }
        }
    }
    if let Some(video_token) = image_tokens.and_then(|layout| layout.video_feature_token) {
        if processor.video_config().is_none() {
            return Err(
                "declared frontend.image_tokens.video_feature_token requires prepared frontend video settings"
                    .into(),
            );
        }
        if !matches!(
            (
                processor.preparation_kind(),
                model.contract.frontend.image_layout,
            ),
            (
                crate::model::contract::ImagePreparationKind::Qwen,
                Some(crate::model::contract::ImageLayoutKind::Qwen),
            ) | (
                crate::model::contract::ImagePreparationKind::Glm,
                Some(crate::model::contract::ImageLayoutKind::Glm),
            )
        ) {
            return Err(format!(
                "image preparation {:?} with layout {:?} does not support prepared frontend video inputs",
                processor.preparation_kind(),
                model.contract.frontend.image_layout
            )
            .into());
        }
        if let Some(processor_video_token) = processor.video_token_id()
            && processor_video_token != video_token
        {
            return Err(format!(
                "declared frontend.image_tokens.video_feature_token ({video_token}) differs from image processor video_token_id ({processor_video_token})"
            )
            .into());
        }
        if model.contract.frontend.image_layout
            == Some(crate::model::contract::ImageLayoutKind::Glm)
        {
            let tokens = image_tokens.expect("video_token comes from image_tokens");
            if video_token == tokens.feature_token {
                return Err(format!(
                    "GLM frontend.image_tokens.video_feature_token ({video_token}) must differ from feature_token ({})",
                    tokens.feature_token
                )
                .into());
            }
        }
    } else if processor.video_config().is_some() {
        return Err(
            "prepared frontend video settings require declared frontend.image_tokens.video_feature_token"
                .into(),
        );
    }
    if let Some(resolved) = glm_markers {
        processor.set_glm_markers(resolved);
    }
    Ok(())
}

pub(crate) fn image_limits(vision: &crate::model::VisionCapabilities, context_tokens: usize) -> Result<ImageLimits> {
    ImageLimits::for_vision(vision, context_tokens)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{frontend::images::ImageSettings, model::VisionCapabilities};

    #[test]
    fn image_limits_follow_graph_and_feature_storage_capacities() {
        for (features, merge, graph_patches, total) in [
            (16384, 4, 65536, 65536),
            (16384, 4, 16384, 65536),
            (1536, 9, 3456, 13824),
            (1024, 4, 16384, 4096),
        ] {
            let vision = VisionCapabilities {
                feature_slots: 4,
                features_per_request: features,
                max_images: 4,
                patches_per_feature: merge,
                patch_capacities: vec![graph_patches],
                patch_features: 0,
            };
            vision.validate().unwrap();
            let limits = image_limits(&vision, features * 3).unwrap();
            assert_eq!(limits.max_images, features * 3);
            assert_eq!(limits.max_total_patches, total * 3);
            assert_eq!(limits.max_patches_per_image, graph_patches.min(total));
            assert_eq!(limits.patches_per_feature, merge);
            assert_eq!(limits.max_image_tokens_per_prompt(), features * 3);
            assert_eq!(limits.max_image_tokens_per_image(), graph_patches.min(total) / merge);
            let expected_retention = ((graph_patches.min(total) as u64) * 4096).clamp(16 << 20, 64 << 20);
            assert_eq!(limits.source_retention_bytes().unwrap(), expected_retention);
            let processor = ImageProcessor::load(ImageSettings::Moonvit {}, limits).unwrap();
            assert_eq!(processor.preparation_counts().decoded_source_capacity, expected_retention);
            let geometry = processor.geometry(3584, 3584);
            if graph_patches == 65536 {
                let geometry = geometry.unwrap();
                assert_eq!(geometry.patches, 65536);
                assert_eq!(geometry.tokens, 16384);
            } else {
                assert!(geometry.is_err());
            }
        }
    }

    #[test]
    fn bootstrap_frontend_assets_match_the_prompt_encoder_contract() {
        use crate::execution::ExecutionManifest;
        use crate::frontend::PromptEncoder;
        use crate::model::contract::GraphOperation;
        use serde_json::json;
        use sha2::{Digest, Sha256};
        use std::path::PathBuf;

        struct FixtureDirectory(PathBuf);
        impl Drop for FixtureDirectory {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let directory = FixtureDirectory(std::env::temp_dir().join(format!(
            "flare-bootstrap-assets-{}-{}", std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
        )));
        std::fs::create_dir(&directory.0).unwrap();
        let vocab: tokenizers::models::bpe::Vocab = (0..128)
            .map(|id| ((id as u8 as char).to_string(), id))
            .collect();
        let mut tokenizer = tokenizers::Tokenizer::new(
            tokenizers::models::bpe::BPE::builder()
                .vocab_and_merges(vocab, vec![])
                .build()
                .unwrap(),
        );
        tokenizer
            .add_special_tokens(
                [
                    "<|start|>",
                    "<|message|>",
                    "<|eom|>",
                    "<|eot|>",
                    "<｜begin▁of▁sentence｜>",
                    "<｜end▁of▁sentence｜>",
                    "<｜System｜>",
                    "<｜User｜>",
                    "<｜Assistant｜>",
                    "<think>",
                ]
                .map(|text| tokenizers::AddedToken::from(text, true)),
            )
            .unwrap();
        let asset = |name: &str, bytes: &[u8]| {
            let path = directory.0.join(name);
            std::fs::write(&path, bytes).unwrap();
            json!({"path":path,"sha256":format!("{:x}", Sha256::digest(bytes))})
        };
        let tokenizer_asset = asset(
            "tokenizer.json",
            tokenizer.to_string(false).unwrap().as_bytes(),
        );
        let template_asset = asset("chat_template.jinja", b"{% mark %}{{ messages[0].content }}");
        let mut model =
            crate::frontend::test_support::model_config(crate::model::testing::metadata());
        model.prepared_sequence_tokens = 2048;
        model.limits = SchedulerLimits {
            request_slots: 1,
            max_active: 1,
            max_sequence_tokens: 2048,
            prefill_chunk_size: 512,
            pages: 64,
            snapshots: 40,
        };
        model.eos_token_ids = vec![0];
        model.contract.graphs.retain(|graph| {
            graph.kind != GraphOperation::Speculative && graph.graph.split('-').nth(1) == Some("1")
        });
        let mut manifest: ExecutionManifest = crate::model::testing::manifest(&model);
        for (index, graph) in manifest.graphs.iter_mut().enumerate() {
            graph.handle = index + 1;
        }
        crate::model::catalog::validate(&model, &manifest).unwrap();
        let config = json!({
            "identity":"11".repeat(32), "model_id":"bootstrap-assets",
            "max_sequence_tokens":model.prepared_sequence_tokens,
            "prefill_chunk_size":model.limits.prefill_chunk_size,
            "pages":model.limits.pages, "snapshots":model.limits.snapshots,
            "model_contract":model.contract, "sampling_defaults":model.sampling_defaults,
            "frontend":{"tokenizer":{},"eos_token_ids":[0]},
            "assets":{"tokenizer":tokenizer_asset}
        });
        for (suffix, supported) in [
            ("", false),
            (" to=self<|message|>", true),
            (" to=user<|message|>", true),
        ] {
            let template = format!("{{% mark %}}<|start|>assistant{suffix}");
            let mut configured = config.clone();
            configured["assets"]["chat_template"] = asset("recipient.jinja", template.as_bytes());
            configured["thinking_token_budget"] = json!(16);
            let syntax = &mut configured["model_contract"]["frontend"];
            syntax["assistant_marker"] = json!("<|start|>assistant");
            syntax["tools"] = json!(crate::model::contract::ToolParser {
                kind: crate::model::contract::ToolParserKind::Atem,
                wrapping_newlines: 0,
                tag_separator: String::new(),
                open: String::new(),
                close: String::new(),
                args_marker: String::new(),
                call_id_marker: String::new(),
            });
            syntax["reasoning"] = json!(crate::model::contract::ReasoningParser {
                kind: crate::model::contract::ReasoningParserKind::RecipientHeaders,
                open: "<|start|>assistant to=self<|message|>".into(),
                close: "<|eom|>".into(),
                wrapping_newlines: 0,
                terminal_markers: vec![],
            });
            let loaded = Bootstrap::load(&configured.to_string(), &manifest);
            if supported {
                assert_eq!(loaded.unwrap().server.thinking_token_budget, Some(16));
            } else {
                let error = loaded.err().unwrap();
                assert!(
                    error.to_string().contains("thinking_token_budget"),
                    "{error}"
                );
            }
        }
        let mut native = config.clone();
        native["frontend"]["prompt_encoder"] = json!(1);
        for budget in [
            json!(0),
            json!(-1),
            json!(1.5),
            json!(true),
            json!("16"),
            json!(u64::from(u32::MAX) + 1),
            json!(16),
        ] {
            let mut configured = native.clone();
            configured["thinking_token_budget"] = budget;
            let error = Bootstrap::load(&configured.to_string(), &manifest)
                .err()
                .unwrap();
            assert!(
                error.to_string().contains("thinking_token_budget"),
                "{error}"
            );
        }
        for supported in [false, true] {
            let mut tokenizer = tokenizer.clone();
            if supported {
                tokenizer
                    .add_special_tokens([tokenizers::AddedToken::from("</think>", true)])
                    .unwrap();
            }
            let mut configured = native.clone();
            configured["thinking_token_budget"] = json!(16);
            configured["assets"]["tokenizer"] = asset(
                "budget-tokenizer.json",
                tokenizer.to_string(false).unwrap().as_bytes(),
            );
            configured["model_contract"]["frontend"]["assistant_marker"] = json!("<｜Assistant｜>");
            configured["model_contract"]["frontend"]["reasoning"] =
                json!(crate::model::contract::ReasoningParser {
                    kind: crate::model::contract::ReasoningParserKind::ThinkTags,
                    open: "<think>".into(),
                    close: "</think>".into(),
                    wrapping_newlines: 0,
                    terminal_markers: vec![],
                });
            let loaded = Bootstrap::load(&configured.to_string(), &manifest);
            if supported {
                assert_eq!(loaded.unwrap().server.thinking_token_budget, Some(16));
            } else {
                assert!(
                    loaded
                        .err()
                        .unwrap()
                        .to_string()
                        .contains("thinking_token_budget")
                );
            }
        }
        {
            let mut tml_tokenizer = tokenizer.clone();
            tml_tokenizer
                .add_special_tokens(
                    crate::output::tml::CONTROL_MARKERS
                        .iter()
                        .map(|&s| tokenizers::AddedToken::from(s, true)),
                )
                .unwrap();
            let mut configured = config.clone();
            configured["frontend"]["prompt_encoder"] = json!(3);
            configured["thinking_token_budget"] = json!(16);
            configured["assets"]["tokenizer"] = asset(
                "tml-budget-tokenizer.json",
                tml_tokenizer.to_string(false).unwrap().as_bytes(),
            );
            configured["model_contract"]["frontend"]["assistant_marker"] = json!("<|message_model|>");
            configured["model_contract"]["frontend"]["reasoning"] =
                json!(crate::model::contract::ReasoningParser {
                    kind: crate::model::contract::ReasoningParserKind::ContentHeaders,
                    open: "<|content_thinking|>".into(),
                    close: "<|end_message|>".into(),
                    wrapping_newlines: 0,
                    terminal_markers: vec![],
                });
            configured["model_contract"]["frontend"]["tools"] =
                json!(crate::model::contract::ToolParser {
                    kind: crate::model::contract::ToolParserKind::TmlJson,
                    wrapping_newlines: 0,
                    tag_separator: String::new(),
                    open: String::new(),
                    close: String::new(),
                    args_marker: String::new(),
                    call_id_marker: String::new(),
                });
            let loaded = Bootstrap::load(&configured.to_string(), &manifest).unwrap();
            assert_eq!(loaded.server.thinking_token_budget, Some(16));
        }
        for (selector, expected) in [
            (1, PromptEncoder::DeepseekV4),
            (2, PromptEncoder::DeepseekV41),
        ] {
            let mut native = config.clone();
            native["frontend"]["prompt_encoder"] = selector.into();
            let loaded = Bootstrap::load(&native.to_string(), &manifest).unwrap();
            assert_eq!(loaded.frontend.prompt_encoder(), expected);
            assert_eq!(loaded.server.thinking_token_budget, None);
            for assets in [
                json!({}),
                json!({"chat_template":template_asset}),
                json!({"tokenizer":tokenizer_asset,"chat_template":template_asset}),
                json!({"tokenizer":tokenizer_asset,"extra":template_asset}),
            ] {
                native["assets"] = assets;
                let error = Bootstrap::load(&native.to_string(), &manifest)
                    .err()
                    .unwrap();
                assert!(
                    error
                        .to_string()
                        .contains("runtime assets must contain exactly tokenizer"),
                    "{error}"
                );
            }
        }
        let mut legacy = config.clone();
        let error = Bootstrap::load(&legacy.to_string(), &manifest)
            .err()
            .unwrap();
        assert!(
            error
                .to_string()
                .contains("runtime assets must contain exactly tokenizer and chat_template"),
            "{error}"
        );
        legacy["assets"]["chat_template"] = template_asset.clone();
        let loaded = Bootstrap::load(&legacy.to_string(), &manifest).unwrap();
        assert_eq!(loaded.frontend.prompt_encoder(), PromptEncoder::Jinja);
        assert!(loaded.server.qos_verifier.is_none());
        {
            let mut injected = legacy.clone();
            injected["qos_verifier"] = json!({
                "v": 1,
                "public_key": "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
                "targets": {"test-model": "flash"},
                "vip_slots": 0
            });
            let loaded = Bootstrap::load(&injected.to_string(), &manifest).unwrap();
            assert!(loaded.server.qos_verifier.is_none());
        }
        assert_eq!(loaded.server.scheduling_policy.adaptive_verification_alpha, 1.0);
        for preference in ["balanced", "throughput"] {
            let mut configured = legacy.clone();
            configured["scheduler_policy"] = preference.into();
            let defaults = Bootstrap::load(&configured.to_string(), &manifest).unwrap();
            assert_eq!(defaults.server.scheduling_policy.terminal_value, 256.0);
            assert_eq!(defaults.server.scheduling_policy.terminal_age_price, 1.0);
            assert_eq!(defaults.server.scheduling_policy.checkpoint_extra_work_fraction, 0.05);
            if preference == "balanced" {
                assert_eq!(
                    defaults.server.diffusion_scheduling_policy,
                    crate::scheduler::DiffusionPolicyConfig::default()
                );
                assert!(defaults.server.diffusion_scheduling_policy.delivery_fairness > 0.0);
                assert!(defaults.server.diffusion_scheduling_policy.step_age_price > 0.0);
            } else {
                assert_eq!(
                    defaults.server.diffusion_scheduling_policy,
                    crate::scheduler::DiffusionPolicyConfig::throughput()
                );
                assert_eq!(defaults.server.diffusion_scheduling_policy.delivery_fairness, 0.0);
                assert_eq!(defaults.server.diffusion_scheduling_policy.step_age_price, 0.0);
                assert!(defaults.server.diffusion_scheduling_policy.fairness > 0.0);
            }
            for fraction in [0.0, 0.05, 1.0] {
                let mut overrides = configured.clone();
                overrides["scheduler_checkpoint_extra_work_fraction"] = fraction.into();
                let loaded = Bootstrap::load(&overrides.to_string(), &manifest).unwrap();
                assert_eq!(loaded.server.scheduling_policy.checkpoint_extra_work_fraction, fraction);
            }
            for invalid in [json!(-0.1), json!(1.1), json!("NaN"), json!(null)] {
                let mut overrides = configured.clone();
                overrides["scheduler_checkpoint_extra_work_fraction"] = invalid;
                assert!(Bootstrap::load(&overrides.to_string(), &manifest).err().unwrap().to_string().contains("scheduler_checkpoint_extra_work_fraction"));
            }
            for key in ["scheduler_terminal_value", "scheduler_terminal_age_price"] {
                for number in [0.0, 0.5, 512.0] {
                    let mut overrides = configured.clone();
                    overrides[key] = number.into();
                    let loaded = Bootstrap::load(&overrides.to_string(), &manifest).unwrap();
                    assert_eq!(loaded.server.scheduling_policy.terminal_value,
                        if key == "scheduler_terminal_value" { number } else { 256.0 });
                    assert_eq!(loaded.server.scheduling_policy.terminal_age_price,
                        if key == "scheduler_terminal_age_price" { number } else { 1.0 });
                }
                for invalid in [json!(-1), json!("NaN"), json!(null)] {
                    let mut overrides = configured.clone();
                    overrides[key] = invalid;
                    assert!(Bootstrap::load(&overrides.to_string(), &manifest).err().unwrap()
                        .to_string().contains(key));
                }
            }
            configured["mtp_adaptive_verification_alpha"] = 0.5.into();
            let loaded = Bootstrap::load(&configured.to_string(), &manifest).unwrap();
            assert_eq!(loaded.server.scheduling_policy.adaptive_verification_alpha, 0.5);
            for invalid in [json!(0), json!(-0.5), json!("NaN"), json!(null)] {
                configured["mtp_adaptive_verification_alpha"] = invalid;
                assert!(Bootstrap::load(&configured.to_string(), &manifest).err().unwrap()
                    .to_string().contains("adaptive verification alpha"));
            }
        }
        assert_eq!(
            loaded.model.sampling_ranges,
            crate::model::SamplingRanges::default()
        );
        let request = json!({"temperature":0,"top_k":999,"seed":123});
        let prepare = |loaded: &Bootstrap| {
            super::super::request::sampling_parameters(
                request.as_object().unwrap(),
                &loaded.model.sampling_defaults,
                &loaded.model.sampling_ranges,
            )
            .unwrap()
        };
        let sampling = prepare(&loaded);
        assert_eq!(sampling.temperature, model.sampling_defaults.temperature);
        assert_eq!(sampling.top_k, model.sampling_defaults.top_k);
        assert_eq!(sampling.seed, 123);
        let mut bounded = legacy.clone();
        bounded["sampling_defaults"]["ranges"] = json!({
            "temperature":{"min":0.5,"max":1.5}, "top_k":{"min":-1,"max":100},
        });
        let loaded = Bootstrap::load(&bounded.to_string(), &manifest).unwrap();
        let sampling = prepare(&loaded);
        assert_eq!(sampling.temperature, 0.5);
        assert_eq!(sampling.top_k, 100);
        assert_eq!(sampling.seed, 123);
        bounded["sampling_defaults"]["ranges"]["temperature"]["min"] = json!(2.);
        assert!(Bootstrap::load(&bounded.to_string(), &manifest).is_err());
        bounded["sampling_defaults"]["ranges"]["temperature"]["min"] = json!(0.5);
        bounded["sampling_defaults"]["ranges"]["top_k"]["max"] = json!(model.contract.vocabulary + 1);
        assert!(
            Bootstrap::load(&bounded.to_string(), &manifest)
                .err()
                .unwrap()
                .to_string()
                .contains("top_k range")
        );
        for assets in [
            json!({"chat_template":template_asset}),
            json!({"tokenizer":tokenizer_asset,"chat_template":template_asset,"extra":tokenizer_asset}),
        ] {
            legacy["assets"] = assets;
            let error = Bootstrap::load(&legacy.to_string(), &manifest)
                .err()
                .unwrap();
            assert!(
                error
                    .to_string()
                    .contains("runtime assets must contain exactly tokenizer and chat_template"),
                "{error}"
            );
        }
        // The prepared syntax names `<think>`, `</think>`, `<tool_call>` and `</tool_call>`.
        // This tokenizer marks them ordinary and the template names none, so only the contract
        // makes request text that spells them literal. `/nothink` stays lexical.
        let ascii: tokenizers::models::bpe::Vocab = (0..128)
            .map(|id| ((id as u8 as char).to_string(), id))
            .collect();
        let mut ordinary = tokenizers::Tokenizer::new(
            tokenizers::models::bpe::BPE::builder()
                .vocab_and_merges(ascii, vec![])
                .build()
                .unwrap(),
        );
        ordinary
            .add_tokens(
                ["<think>", "</think>", "<tool_call>", "</tool_call>", "/nothink"]
                    .map(|text| tokenizers::AddedToken::from(text, false))
                    .to_vec(),
            )
            .unwrap();
        let mut declared = config.clone();
        declared["assets"] = json!({
            "tokenizer": asset("declared-tokenizer.json", ordinary.to_string(false).unwrap().as_bytes()),
            "chat_template": template_asset,
        });
        declared["model_contract"]["frontend"]["tools"] = json!(crate::model::contract::ToolParser {
            kind: crate::model::contract::ToolParserKind::QwenCoder,
            wrapping_newlines: 1,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        declared["model_contract"]["frontend"]["reasoning"] =
            json!(crate::model::contract::ReasoningParser {
                kind: crate::model::contract::ReasoningParserKind::ThinkTags,
                open: "<think>".into(),
                close: "</think>".into(),
                wrapping_newlines: 1,
                terminal_markers: vec![],
            });
        let loaded = Bootstrap::load(&declared.to_string(), &manifest).unwrap();
        let rendered = loaded
            .frontend
            .render_chat(
                &[json!({"role":"user","content":"a <think> </think> <tool_call> </tool_call> /nothink"})],
                &serde_json::Map::new(),
            )
            .unwrap();
        let count = |text: &str| {
            let id = loaded.frontend.encode(text, false).unwrap()[0];
            rendered.token_ids.iter().filter(|token| **token == id).count()
        };
        for marker in ["<think>", "</think>", "<tool_call>", "</tool_call>"] {
            assert_eq!(count(marker), 0, "{marker}");
        }
        assert_eq!(count("/nothink"), 1);
        let mut unknown = config;
        unknown["frontend"]["prompt_encoder"] = 99.into();
        let error = Bootstrap::load(&unknown.to_string(), &manifest)
            .err()
            .unwrap();
        assert!(
            error
                .to_string()
                .contains("invalid prepared frontend settings"),
            "{error}"
        );

        // Preloading a config that omits `template_defaults` must not cause a cache hit when a
        // subsequent load passes an explicit `"template_defaults": null`.
        let mut omitted = declared;
        omitted.as_object_mut().unwrap().remove("template_defaults");
        let preloaded = preload_frontend(&omitted).unwrap();
        let mut with_null = omitted.clone();
        with_null["template_defaults"] = Value::Null;
        let uncached_err = Bootstrap::load(&with_null.to_string(), &manifest)
            .err()
            .unwrap()
            .to_string();
        let cached_err =
            Bootstrap::load_with_preloaded(&with_null.to_string(), &manifest, Some(preloaded))
                .err()
                .unwrap()
                .to_string();
        assert!(
            uncached_err.contains("template_defaults must be an object"),
            "{uncached_err}"
        );
        assert_eq!(cached_err, uncached_err);

        // `scheduler_prefill_tail_balance` defaults false, accepts booleans, and rejects non-booleans.
        let mut balance_default = omitted.clone();
        balance_default.as_object_mut().unwrap().remove("scheduler_prefill_tail_balance");
        assert!(
            !Bootstrap::load(&balance_default.to_string(), &manifest)
                .unwrap()
                .server
                .scheduling_policy
                .prefill_tail_balance
        );
        let mut balance_on = balance_default.clone();
        balance_on["scheduler_prefill_tail_balance"] = json!(true);
        assert!(
            Bootstrap::load(&balance_on.to_string(), &manifest)
                .unwrap()
                .server
                .scheduling_policy
                .prefill_tail_balance
        );
        let mut balance_bad = balance_default.clone();
        balance_bad["scheduler_prefill_tail_balance"] = json!("off");
        assert!(
            Bootstrap::load(&balance_bad.to_string(), &manifest)
                .err()
                .unwrap()
                .to_string()
                .contains("scheduler_prefill_tail_balance must be a boolean")
        );

        // `scheduler_prefill_tail_merge` defaults false, accepts booleans, and rejects strings.
        assert!(
            !Bootstrap::load(&balance_default.to_string(), &manifest)
                .unwrap()
                .server
                .scheduling_policy
                .prefill_tail_merge
        );
        let mut merge_on = balance_default.clone();
        merge_on["scheduler_prefill_tail_merge"] = json!(true);
        assert!(
            Bootstrap::load(&merge_on.to_string(), &manifest)
                .unwrap()
                .server
                .scheduling_policy
                .prefill_tail_merge
        );
        let mut merge_bad = balance_default;
        merge_bad["scheduler_prefill_tail_merge"] = json!("tools-only");
        assert!(
            Bootstrap::load(&merge_bad.to_string(), &manifest)
                .err()
                .unwrap()
                .to_string()
                .contains("scheduler_prefill_tail_merge must be a boolean")
        );
    }

    #[test]
    fn loaded_area_budget_image_processor_validates_patch_width_and_envelope_chunk_bounds() {
        use crate::{
            frontend::images::AreaBudgetImageSettings,
            model::contract::{ImageLayoutKind, ImageSpan, ImageTokenLayout},
        };

        let make_model = |patch_features: usize, prefill_chunk_size: usize, span_max: usize| {
            let mut model =
                crate::frontend::test_support::model_config(crate::model::testing::metadata());
            model.limits.prefill_chunk_size = prefill_chunk_size;
            model.limits.max_sequence_tokens = 8192;
            model.limits.validate_prefill().unwrap();
            model.contract.vision = VisionCapabilities {
                feature_slots: 1,
                features_per_request: 1120,
                max_images: 4,
                patches_per_feature: 9,
                patch_capacities: vec![10_080],
                patch_features,
            };
            model.contract.vision.validate().unwrap();
            model.contract.frontend.image_layout = Some(ImageLayoutKind::Bracketed);
            model.contract.frontend.image_tokens = Some(ImageTokenLayout {
                feature_token: 258_880,
                span: Some(ImageSpan {
                    start_token: 255_999,
                    end_token: 258_882,
                    max_tokens: span_max,
                    interior_tokens: vec![],
                    unscoped_tokens: vec![],
                }),
            video_feature_token: None,
        });
            model
        };
        let load_area_budget = |max_soft_tokens: usize| {
            ImageProcessor::load(
                ImageSettings::AreaBudget(AreaBudgetImageSettings {
                    patch_size: 16,
                    pooling_kernel_size: 3,
                    max_soft_tokens,
                }),
                ImageLimits {
                    patches_per_feature: 9,
                    max_patches_per_image: 10_080,
                    max_total_patches: 10_080,
                    ..ImageLimits::default()
                },
            )
            .unwrap()
        };

        let mut proc_1120 = load_area_budget(1120);
        // Valid 64-aligned chunk boundaries around max_envelope = 1122: 1088 fails, 1152 passes.
        assert!(validate_loaded_image_processor(&make_model(768, 1152, 1122), &mut proc_1120, None).is_ok());
        assert!(
            validate_loaded_image_processor(&make_model(768, 1088, 1122), &mut proc_1120, None)
                .unwrap_err()
                .to_string()
                .contains("prefill_chunk_size")
        );
        // Exact span.max_tokens boundary: 1121 fails, 1122 passes.
        assert!(
            validate_loaded_image_processor(&make_model(768, 1152, 1121), &mut proc_1120, None)
                .unwrap_err()
                .to_string()
                .contains("span max_tokens")
        );
        // Missing patch_features (legacy 0 -> 1176) gives an actionable re-export error.
        let legacy_err = validate_loaded_image_processor(&make_model(0, 1152, 1122), &mut proc_1120, None)
            .unwrap_err()
            .to_string();
        assert!(legacy_err.contains("re-export"), "{legacy_err}");
        // Explicit mismatched patch_features reports both actual and expected widths.
        let mismatch_err =
            validate_loaded_image_processor(&make_model(588, 1152, 1122), &mut proc_1120, None)
                .unwrap_err()
                .to_string();
        assert!(mismatch_err.contains("768") && mismatch_err.contains("588"), "{mismatch_err}");

        let mut proc_280 = load_area_budget(280);
        // Valid 64-aligned chunk boundaries around max_envelope = 282: 256 fails, 320 passes.
        assert!(validate_loaded_image_processor(&make_model(768, 320, 282), &mut proc_280, None).is_ok());
        assert!(validate_loaded_image_processor(&make_model(768, 256, 282), &mut proc_280, None).is_err());

        // Diffusion-only cores set prefill_chunk_size = 0 and remain gated by span.max_tokens.
        let mut diffusion_only = make_model(768, 320, 282);
        diffusion_only.limits.prefill_chunk_size = 0;
        assert!(validate_loaded_image_processor(&diffusion_only, &mut proc_280, None).is_ok());
        diffusion_only
            .contract
            .frontend
            .image_tokens
            .as_mut()
            .unwrap()
            .span
            .as_mut()
            .unwrap()
            .max_tokens = 281;
        let diff_span_err = validate_loaded_image_processor(&diffusion_only, &mut proc_280, None)
            .unwrap_err()
            .to_string();
        assert!(diff_span_err.contains("span max_tokens"), "{diff_span_err}");

        // Graphs binding ImageLeftContext/ImageRightContext require declared image_tokens.span.
        for source in [
            crate::model::contract::ValueSource::ImageLeftContext,
            crate::model::contract::ValueSource::ImageRightContext,
        ] {
            let mut missing_span = make_model(768, 320, 282);
            missing_span.contract.frontend.image_tokens.as_mut().unwrap().span = None;
            missing_span.contract.graphs[0].inputs.push(crate::model::contract::ValueBinding {
                buffer: "ctx".into(),
                source,
                indexing: crate::model::contract::InputIndexing::PackedToken,
                value_offset: 0,
                padding: 0,
                tensor: String::new(),
                parameter: String::new(),
            });
            let err = validate_loaded_image_processor(&missing_span, &mut proc_280, None)
                .unwrap_err()
                .to_string();
            assert!(err.contains("image_tokens.span"), "{err}");
        }

        // PatchMerge enforces patches_per_feature == 4 and envelope bounds when span is present,
        // while keeping span-less MiniMax contracts valid.
        let make_patch_merge = |limits: ImageLimits| {
            ImageProcessor::load(
                crate::frontend::images::ImageSettings::PatchMerge(
                    crate::frontend::images::PatchMergeImageSettings {
                        patch_size: 14,
                        min_pixels: 3136,
                        max_pixels: 451584,
                        image_mean: [0.5, 0.5, 0.5],
                        image_std: [0.5, 0.5, 0.5],
                        image_token: "<|image|>".into(),
                        start_token: "<|image>".into(),
                        end_token: "<image|>".into(),
                    },
                ),
                limits,
            )
            .unwrap()
        };
        let mut pm_bad_pool_proc = make_patch_merge(ImageLimits::default());
        let pm_pool_err = validate_loaded_image_processor(
            &make_model(1176, 640, 578),
            &mut pm_bad_pool_proc,
            None,
        )
        .unwrap_err()
        .to_string();
        assert!(pm_pool_err.contains("patches_per_feature"), "{pm_pool_err}");

        let make_pm_model = |prefill_chunk_size: usize, with_span: bool| {
            let mut m = make_model(1176, prefill_chunk_size, 578);
            m.contract.vision.patches_per_feature = 4;
            if !with_span {
                m.contract.frontend.image_tokens.as_mut().unwrap().span = None;
            }
            m
        };
        let mut pm_proc = make_patch_merge(ImageLimits {
            patches_per_feature: 4,
            max_patches_per_image: 2304,
            max_total_patches: 2304,
            ..ImageLimits::default()
        });
        assert!(validate_loaded_image_processor(&make_pm_model(128, false), &mut pm_proc, None).is_ok());
        assert!(
            validate_loaded_image_processor(&make_pm_model(512, true), &mut pm_proc, None)
                .unwrap_err()
                .to_string()
                .contains("prefill_chunk_size")
        );
        assert!(validate_loaded_image_processor(&make_pm_model(640, true), &mut pm_proc, None).is_ok());

        // Width-matching processors without envelope expansion (e.g. Glm at 1176) are rejected for Bracketed.
        let mut glm_proc =
            ImageProcessor::load(crate::frontend::images::ImageSettings::Glm {}, ImageLimits::default())
                .unwrap();
        let glm_err =
            validate_loaded_image_processor(&make_pm_model(640, false), &mut glm_proc, None)
                .unwrap_err()
                .to_string();
        assert!(glm_err.contains("requires an image processor with envelope tokens"), "{glm_err}");

        // Tight 16-token span succeeds for PatchMerge when min_pixels == 784 excludes unreachable upscaling.
        let mut tight_pm_model = make_model(1176, 64, 16);
        tight_pm_model.contract.vision.patches_per_feature = 4;
        tight_pm_model.contract.vision.patch_capacities = vec![64];
        let mut tight_pm_proc = ImageProcessor::load(
            crate::frontend::images::ImageSettings::PatchMerge(
                crate::frontend::images::PatchMergeImageSettings {
                    patch_size: 14,
                    min_pixels: 784,
                    max_pixels: 784,
                    image_mean: [0.5, 0.5, 0.5],
                    image_std: [0.5, 0.5, 0.5],
                    image_token: "<|image|>".into(),
                    start_token: "<|image>".into(),
                    end_token: "<image|>".into(),
                },
            ),
            ImageLimits {
                patches_per_feature: 4,
                max_patches_per_image: 64,
                max_total_patches: 64,
                ..ImageLimits::default()
            },
        )
        .unwrap();
        assert!(validate_loaded_image_processor(&tight_pm_model, &mut tight_pm_proc, None).is_ok());
    }

    #[test]
    fn loaded_area_budget_and_patch_merge_validate_envelope_tokens() {
        use crate::{
            frontend::images::{AreaBudgetImageSettings, PatchMergeImageSettings},
            model::contract::{ImageLayoutKind, ImageSpan, ImageTokenLayout},
        };
        use sha2::{Digest, Sha256};
        use std::path::PathBuf;

        struct FixtureDir(PathBuf);
        impl Drop for FixtureDir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let dir = FixtureDir(std::env::temp_dir().join(format!(
            "flare-envelope-bind-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        )));
        std::fs::create_dir(&dir.0).unwrap();
        let write = |name: &str, bytes: &[u8]| -> Asset {
            let path = dir.0.join(name);
            std::fs::write(&path, bytes).unwrap();
            Asset {
                path,
                sha256: format!("{:x}", Sha256::digest(bytes)),
                range: None,
            }
        };
        let mut vocab: tokenizers::models::bpe::Vocab = (b'a'..=b'z')
            .map(|c| (String::from(c as char), u32::from(c - b'a')))
            .collect();
        vocab.insert(" ".into(), 26);
        let mut tok = tokenizers::Tokenizer::new(
            tokenizers::models::bpe::BPE::builder()
                .vocab_and_merges(vocab, vec![])
                .build()
                .unwrap(),
        );
        let added = ["<|image|>", "<|image>", "<image|>"]
            .map(|t| tokenizers::AddedToken::from(t, true));
        let count = tok.add_special_tokens(added).unwrap();
        assert_eq!(count, 3);
        let image_id = tok.encode("<|image|>", false).unwrap().get_ids()[0];
        let start_id = tok.encode("<|image>", false).unwrap().get_ids()[0];
        let end_id = tok.encode("<image|>", false).unwrap().get_ids()[0];
        let frontend = Frontend::load(
            FrontendAssets {
                tokenizer: write("tokenizer.json", tok.to_string(false).unwrap().as_bytes()),
                tokens: crate::frontend::test_support::tokens(&write(
                    "tokenizer_config.json",
                    br#"{"eos_token":"a"}"#,
                ))
                .unwrap(),
                chat_template: Some(write("template.jinja", b"{% mark %}{{ messages[0].content }}")),
            },
            Default::default(),
        )
        .unwrap();

        let make_model = |feature_token: u32, start_token: u32, end_token: u32| {
            let mut model =
                crate::frontend::test_support::model_config(crate::model::testing::metadata());
            model.limits.prefill_chunk_size = 320;
            model.limits.max_sequence_tokens = 8192;
            model.limits.validate_prefill().unwrap();
            model.contract.vision = VisionCapabilities {
                feature_slots: 1,
                features_per_request: 280,
                max_images: 4,
                patches_per_feature: 9,
                patch_capacities: vec![2520],
                patch_features: 768,
            };
            model.contract.vision.validate().unwrap();
            model.contract.frontend.image_layout = Some(ImageLayoutKind::Bracketed);
            model.contract.frontend.image_tokens = Some(ImageTokenLayout {
                feature_token,
                span: Some(ImageSpan {
                    start_token,
                    end_token,
                    max_tokens: 282,
                    interior_tokens: vec![],
                    unscoped_tokens: vec![],
                }),
            video_feature_token: None,
        });
            model
        };
        let load_area_proc = |patch_size: usize| {
            ImageProcessor::load(
                ImageSettings::AreaBudget(AreaBudgetImageSettings {
                    patch_size,
                    pooling_kernel_size: 3,
                    max_soft_tokens: 280,
                }),
                ImageLimits {
                    patches_per_feature: 9,
                    max_patches_per_image: 2520,
                    max_total_patches: 2520,
                    ..ImageLimits::default()
                },
            )
            .unwrap()
        };
        let load_pm_proc = |end_marker: &str| {
            ImageProcessor::load(
                ImageSettings::PatchMerge(PatchMergeImageSettings {
                    patch_size: 14,
                    min_pixels: 3136,
                    max_pixels: 451_584,
                    image_mean: [0.5, 0.5, 0.5],
                    image_std: [0.5, 0.5, 0.5],
                    image_token: "<|image|>".into(),
                    start_token: "<|image>".into(),
                    end_token: end_marker.into(),
                }),
                ImageLimits {
                    patches_per_feature: 4,
                    max_patches_per_image: 2304,
                    max_total_patches: 2304,
                    ..ImageLimits::default()
                },
            )
            .unwrap()
        };

        let mut ok_proc = load_area_proc(16);
        let ok_model = make_model(image_id, start_id, end_id);
        assert!(validate_loaded_image_processor(&ok_model, &mut ok_proc, Some(&frontend)).is_ok());
        assert!(ok_proc.envelope().is_none());

        // Span-bearing Bracketed contracts use contract image_tokens IDs directly even for text-only prompts.
        let text_prompt = frontend
            .render_chat(
                &[serde_json::json!({"role": "user", "content": "abc"})],
                serde_json::json!({"add_generation_prompt": true})
                    .as_object()
                    .unwrap(),
            )
            .unwrap();
        assert!(
            crate::frontend::images::layouts::bracketed::prepare_input(
                &frontend,
                Some(&ok_proc),
                &text_prompt,
                &[],
                ok_model.contract.frontend.image_tokens.as_ref(),
            )
            .is_ok()
        );
        let mut with_placeholder = text_prompt;
        with_placeholder.token_ids.push(image_id);
        assert!(
            crate::frontend::images::layouts::bracketed::prepare_input(
                &frontend,
                Some(&ok_proc),
                &with_placeholder,
                &[],
                ok_model.contract.frontend.image_tokens.as_ref(),
            )
            .is_err()
        );

        // Span-less AreaBudget (which carries no envelope strings) is rejected for Bracketed.
        let mut spanless_area = ok_model.clone();
        spanless_area.contract.frontend.image_tokens.as_mut().unwrap().span = None;
        let spanless_err = validate_loaded_image_processor(
            &spanless_area,
            &mut ok_proc,
            Some(&frontend),
        )
        .unwrap_err()
        .to_string();
        assert!(spanless_err.contains("requires an image processor with envelope tokens"), "{spanless_err}");

        // Colliding feature_token / start_token / end_token IDs fail bootstrap.
        let colliding = make_model(image_id, image_id, end_id);
        let collide_err = validate_loaded_image_processor(&colliding, &mut ok_proc, Some(&frontend))
            .unwrap_err()
            .to_string();
        assert!(collide_err.contains("distinct"), "{collide_err}");

        // Legacy MiniMax (patch_features: 0, Bracketed, PatchMerge, span: None) passes
        // bootstrap validation with a real Frontend and caches envelope token IDs.
        let mut legacy_pm_model = make_model(image_id, start_id, end_id);
        legacy_pm_model.contract.vision.patches_per_feature = 4;
        legacy_pm_model.contract.vision.patch_capacities = vec![2304];
        legacy_pm_model.contract.vision.patch_features = 0;
        legacy_pm_model.contract.frontend.image_tokens.as_mut().unwrap().span = None;
        let mut legacy_pm_proc = load_pm_proc("<image|>");
        assert!(
            validate_loaded_image_processor(
                &legacy_pm_model,
                &mut legacy_pm_proc,
                Some(&frontend),
            )
            .is_ok()
        );
        let pm_resolved = legacy_pm_proc.resolve_envelope(&frontend).unwrap();
        assert_eq!(
            (pm_resolved.image_id, pm_resolved.start_id, pm_resolved.end_id),
            (image_id, start_id, end_id)
        );

        // PatchMerge mismatched feature_token, mismatched span token, or multi-token string fails at bootstrap.
        let mut pm_model = legacy_pm_model.clone();
        pm_model.contract.vision.patch_features = 1176;
        let mut mismatched_feature = load_pm_proc("<image|>");
        pm_model.contract.frontend.image_tokens.as_mut().unwrap().feature_token = image_id + 100;
        let err = validate_loaded_image_processor(&pm_model, &mut mismatched_feature, Some(&frontend))
            .unwrap_err()
            .to_string();
        assert!(err.contains("feature_token"), "{err}");

        let mut span_pm_model = pm_model.clone();
        span_pm_model.limits.prefill_chunk_size = 640;
        span_pm_model.contract.frontend.image_tokens = Some(ImageTokenLayout {
            feature_token: image_id,
            span: Some(ImageSpan {
                start_token: start_id,
                end_token: end_id + 100,
                max_tokens: 578,
                interior_tokens: vec![],
                unscoped_tokens: vec![],
            }),
            video_feature_token: None,
        });
        let mut mismatched_span = load_pm_proc("<image|>");
        let err = validate_loaded_image_processor(&span_pm_model, &mut mismatched_span, Some(&frontend))
            .unwrap_err()
            .to_string();
        assert!(err.contains("image_tokens.span"), "{err}");

        // Multi-token envelope string fails at bootstrap.
        let mut multi_token = load_pm_proc("ab");
        pm_model.contract.frontend.image_tokens.as_mut().unwrap().feature_token = image_id;
        let err = validate_loaded_image_processor(&pm_model, &mut multi_token, Some(&frontend))
            .unwrap_err()
            .to_string();
        assert!(err.contains("one token"), "{err}");

        // Direct Server::start enforces the same processor width and layout invariants.
        let wide_area_proc = load_area_proc(32);
        let bad_model = make_model(image_id, start_id, end_id);
        let manifest = crate::model::testing::manifest(&bad_model);
        let err = match unsafe {
            crate::server::Server::start(
                manifest,
                bad_model,
                frontend,
                Some(wide_area_proc),
                crate::server::ServerConfig::default(),
                None,
            )
        } {
            Ok(_) => panic!("expected Server::start to fail"),
            Err(err) => err,
        };
        assert!(err.drained);
        assert!(
            err.message.to_string().contains("patch width (768) differs from image processor (3072)"),
            "{}",
            err.message
        );
    }

    #[test]
    fn diffusion_sleep_and_wake_resolve_identically_across_sources() {
        let idle = Some(std::time::Duration::from_secs(300));
        // Diffusion-only cores accept both config and CLI sleep/wake settings with implied wake
        // unless explicitly disabled, matching non-diffusion cores.
        assert_eq!(
            resolve_server_sleep_wake(idle, true, None, false, true).unwrap(),
            (idle, true)
        );
        assert_eq!(
            resolve_server_sleep_wake(idle, true, Some(false), true, true).unwrap(),
            (idle, false)
        );
        assert_eq!(
            resolve_server_sleep_wake(None, false, Some(true), true, true).unwrap(),
            (None, true)
        );
        assert_eq!(
            resolve_server_sleep_wake(idle, false, None, false, true).unwrap(),
            (idle, true)
        );
        assert_eq!(
            resolve_server_sleep_wake(None, false, Some(true), false, true).unwrap(),
            (None, true)
        );
        assert_eq!(
            resolve_server_sleep_wake(idle, true, Some(true), false, true).unwrap(),
            (idle, true)
        );
        // Non-diffusion cores keep implied wake unless explicitly disabled.
        assert_eq!(
            resolve_server_sleep_wake(idle, false, None, false, false).unwrap(),
            (idle, true)
        );
        assert_eq!(
            resolve_server_sleep_wake(idle, false, Some(false), false, false).unwrap(),
            (idle, false)
        );
    }

    #[test]
    fn validate_loaded_image_processor_binds_and_checks_row_broken() {
        use crate::{
            frontend::{
                Asset, FrontendAssets,
                images::{ImageSettings, MaxSidePatchMergeImageSettings},
            },
            model::contract::{ImageLayoutKind, ImagePreparationKind, ImageSpan, ImageTokenLayout},
        };
        use sha2::{Digest, Sha256};

        let root = std::env::temp_dir().join(format!(
            "flare-row-broken-config-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&root).unwrap();
        let vocab: tokenizers::models::bpe::Vocab = (0..128)
            .map(|id| ((id as u8 as char).to_string(), id))
            .collect();
        let bpe = tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(vocab, vec![])
            .build()
            .unwrap();
        let mut tok = tokenizers::Tokenizer::new(bpe);
        tok.add_special_tokens(
            ["[IMG]", "[IMG_BREAK]", "[IMG_END]"].map(|t| tokenizers::AddedToken::from(t, true)),
        )
        .unwrap();
        let tok_bytes = tok.to_string(false).unwrap().into_bytes();
        let tok_path = root.join("tokenizer.json");
        std::fs::write(&tok_path, &tok_bytes).unwrap();
        let tpl_bytes = b"{% mark %}{{ messages[0].content }}";
        let tpl_path = root.join("chat_template.jinja");
        std::fs::write(&tpl_path, tpl_bytes).unwrap();
        let frontend = Frontend::load(
            FrontendAssets {
                tokenizer: Asset {
                    range: None,
                    path: tok_path,
                    sha256: format!("{:x}", Sha256::digest(&tok_bytes)),
                },
                tokens: Default::default(),
                chat_template: Some(Asset {
                    range: None,
                    path: tpl_path,
                    sha256: format!("{:x}", Sha256::digest(tpl_bytes)),
                }),
            },
            serde_json::Map::new(),
        )
        .unwrap();
        std::fs::remove_dir_all(&root).unwrap();

        let img_id = frontend.tokenizer().token_to_id("[IMG]").unwrap();
        let brk_id = frontend.tokenizer().token_to_id("[IMG_BREAK]").unwrap();
        let end_id = frontend.tokenizer().token_to_id("[IMG_END]").unwrap();

        let make_model = |patch_features: usize,
                          patches_per_feature: usize,
                          end_tok: u32,
                          prefill_chunk_size: usize,
                          span_max: usize| {
            let mut model = crate::frontend::test_support::model_config(
                crate::model::testing::metadata(),
            );
            model.limits.prefill_chunk_size = prefill_chunk_size;
            model.contract.vision = VisionCapabilities {
                feature_slots: 1,
                features_per_request: 3025,
                max_images: 4,
                patches_per_feature,
                patch_capacities: vec![12100],
                patch_features,
            };
            model.contract.frontend.image_preparation = Some(ImagePreparationKind::MaxSidePatchMerge);
            model.contract.frontend.image_layout = Some(ImageLayoutKind::RowBroken);
            model.contract.frontend.image_tokens = Some(ImageTokenLayout {
                feature_token: img_id,
                span: Some(ImageSpan {
                    start_token: img_id,
                    end_token: end_tok,
                    max_tokens: span_max,
                    interior_tokens: vec![brk_id],
                    unscoped_tokens: vec![],
                }),
            video_feature_token: None,
        });
            model
        };

        let load_proc = || {
            ImageProcessor::load(
                ImageSettings::MaxSidePatchMerge(MaxSidePatchMergeImageSettings {
                    patch_size: 14,
                    spatial_merge_size: 2,
                    max_image_size: 1540,
                    image_mean: [0.48145466, 0.4578275, 0.40821073],
                    image_std: [0.26862954, 0.26130258, 0.27577711],
                    image_token: "[IMG]".into(),
                    image_break_token: "[IMG_BREAK]".into(),
                    image_end_token: "[IMG_END]".into(),
                }),
                ImageLimits {
                    max_patches_per_image: 12100,
                    max_total_patches: 24200,
                    patches_per_feature: 4,
                    ..Default::default()
                },
            )
            .unwrap()
        };

        let mut proc = load_proc();
        assert!(validate_loaded_image_processor(&make_model(588, 4, end_id, 4096, 3080), &mut proc, Some(&frontend)).is_ok());
        assert!(validate_loaded_image_processor(&make_model(0, 4, end_id, 3080, 3080), &mut proc, Some(&frontend)).is_ok());
        assert!(validate_loaded_image_processor(&make_model(588, 4, end_id, 0, 3080), &mut proc, Some(&frontend)).is_ok());

        let width_err = validate_loaded_image_processor(&make_model(768, 4, end_id, 4096, 3080), &mut proc, Some(&frontend))
            .unwrap_err()
            .to_string();
        assert!(width_err.contains("patch width"), "{width_err}");

        let merge_err = validate_loaded_image_processor(&make_model(588, 9, end_id, 4096, 3080), &mut proc, Some(&frontend))
            .unwrap_err()
            .to_string();
        assert!(merge_err.contains("patches_per_feature"), "{merge_err}");

        let span_err = validate_loaded_image_processor(&make_model(588, 4, end_id + 1, 4096, 3080), &mut proc, Some(&frontend))
            .unwrap_err()
            .to_string();
        assert!(span_err.contains("image_tokens.span"), "{span_err}");

        let chunk_err = validate_loaded_image_processor(&make_model(588, 4, end_id, 3079, 3080), &mut proc, Some(&frontend))
            .unwrap_err()
            .to_string();
        assert!(chunk_err.contains("prefill_chunk_size"), "{chunk_err}");

        let max_tokens_err = validate_loaded_image_processor(&make_model(588, 4, end_id, 4096, 3079), &mut proc, Some(&frontend))
            .unwrap_err()
            .to_string();
        assert!(max_tokens_err.contains("span max_tokens"), "{max_tokens_err}");

        let mut wrong_proc = ImageProcessor::load(
            ImageSettings::Moonvit {},
            ImageLimits {
                max_patches_per_image: 12100,
                max_total_patches: 24200,
                patches_per_feature: 4,
                ..Default::default()
            },
        )
        .unwrap();
        let mut wrong_model = make_model(588, 4, end_id, 4096, 3080);
        wrong_model.contract.frontend.image_preparation = None;
        let wrong_proc_err = validate_loaded_image_processor(&wrong_model, &mut wrong_proc, Some(&frontend))
            .unwrap_err()
            .to_string();
        assert!(wrong_proc_err.contains("max-side patch-merge"), "{wrong_proc_err}");
    }

    #[test]
    fn bootstrap_applies_and_validates_core_parameter_defaults() {
        use crate::execution::ExecutionManifest;
        use crate::model::contract::{
            CoreParameter, CoreParameterRange, GraphOperation, InputIndexing, ValueSource,
        };
        use serde_json::json;
        use sha2::{Digest, Sha256};
        use std::collections::BTreeMap;
        use std::path::PathBuf;

        struct FixtureDirectory(PathBuf);
        impl Drop for FixtureDirectory {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let directory = FixtureDirectory(std::env::temp_dir().join(format!(
            "flare-bootstrap-core-params-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        )));
        std::fs::create_dir(&directory.0).unwrap();
        let vocab: tokenizers::models::bpe::Vocab = (0..128)
            .map(|id| ((id as u8 as char).to_string(), id))
            .collect();
        let tokenizer = tokenizers::Tokenizer::new(
            tokenizers::models::bpe::BPE::builder()
                .vocab_and_merges(vocab, vec![])
                .build()
                .unwrap(),
        );
        let tokenizer_bytes = tokenizer.to_string(false).unwrap().into_bytes();
        let tokenizer_path = directory.0.join("tokenizer.json");
        std::fs::write(&tokenizer_path, &tokenizer_bytes).unwrap();
        let tokenizer_asset = json!({
            "path": tokenizer_path,
            "sha256": format!("{:x}", Sha256::digest(&tokenizer_bytes))
        });
        let template_bytes = b"{% mark %}{{ messages[0].content }}";
        let template_path = directory.0.join("chat_template.jinja");
        std::fs::write(&template_path, template_bytes).unwrap();
        let template_asset = json!({
            "path": template_path,
            "sha256": format!("{:x}", Sha256::digest(template_bytes))
        });

        let make_fixture = |with_params: bool| {
            let mut model =
                crate::frontend::test_support::model_config(crate::model::testing::metadata());
            model.prepared_sequence_tokens = 2048;
            model.limits = SchedulerLimits {
                request_slots: 1,
                max_active: 1,
                max_sequence_tokens: 2048,
                prefill_chunk_size: 512,
                pages: 64,
                snapshots: 40,
            };
            model.eos_token_ids = vec![0];
            model.contract.graphs.retain(|graph| {
                graph.kind != GraphOperation::Speculative
                    && graph.graph.split('-').nth(1) == Some("1")
            });
            if with_params {
                model.contract.core_parameters = vec![
                    CoreParameter {
                        name: "gain".into(),
                        default_value: 0.25,
                        range: Some(CoreParameterRange { min: 0.0, max: 2.0 }),
                    },
                    CoreParameter {
                        name: "bias".into(),
                        default_value: -1.0,
                        range: None,
                    },
                ];
                for graph in &mut model.contract.graphs {
                    if !graph.kind.is_text_forward() {
                        continue;
                    }
                    for (buffer, parameter) in [("req_gain", "gain"), ("req_bias", "bias")] {
                        let mut binding = crate::model::testing::binding(
                            buffer,
                            ValueSource::CoreParameter,
                            InputIndexing::RequestRow,
                            0,
                            0,
                        );
                        binding.parameter = parameter.into();
                        graph.inputs.push(binding);
                    }
                }
            }
            let mut manifest: ExecutionManifest = crate::model::testing::manifest(&model);
            for (index, graph) in manifest.graphs.iter_mut().enumerate() {
                graph.handle = index + 1;
            }
            let config = json!({
                "identity": "11".repeat(32),
                "model_id": "bootstrap-core-params",
                "max_sequence_tokens": model.prepared_sequence_tokens,
                "prefill_chunk_size": model.limits.prefill_chunk_size,
                "pages": model.limits.pages,
                "snapshots": model.limits.snapshots,
                "model_contract": model.contract,
                "sampling_defaults": model.sampling_defaults,
                "frontend": {"tokenizer": {}, "eos_token_ids": [0]},
                "assets": {"tokenizer": tokenizer_asset, "chat_template": template_asset}
            });
            (config, manifest)
        };

        let (config, manifest) = make_fixture(true);
        for unchanged in [None, Some(json!(null)), Some(json!({}))] {
            let mut configured = config.clone();
            if let Some(value) = unchanged {
                configured["core_parameter_defaults"] = value;
            }
            let loaded = Bootstrap::load(&configured.to_string(), &manifest).unwrap();
            assert_eq!(
                loaded.model.contract.resolve_core_parameters(&BTreeMap::new()).unwrap(),
                BTreeMap::from([("gain".into(), 0.25), ("bias".into(), -1.0)])
            );
        }

        let mut overridden = config.clone();
        overridden["core_parameter_defaults"] = json!({"gain": -0.0, "bias": 4.5});
        let loaded = Bootstrap::load(&overridden.to_string(), &manifest).unwrap();
        assert_eq!(loaded.model.contract.core_parameters[0].default_value.to_bits(), 0.0f32.to_bits());
        assert_eq!(
            loaded.model.contract.resolve_core_parameters(&BTreeMap::new()).unwrap(),
            BTreeMap::from([("gain".into(), 0.0), ("bias".into(), 4.5)])
        );
        // Per-request values still override the server default and clamp to the declared range.
        assert_eq!(
            loaded
                .model
                .contract
                .resolve_core_parameters(&BTreeMap::from([("gain".into(), 5.0)]))
                .unwrap(),
            BTreeMap::from([("gain".into(), 2.0), ("bias".into(), 4.5)])
        );

        let mut partial = config.clone();
        partial["core_parameter_defaults"] = json!({"gain": 2.0});
        let loaded = Bootstrap::load(&partial.to_string(), &manifest).unwrap();
        assert_eq!(
            loaded.model.contract.resolve_core_parameters(&BTreeMap::new()).unwrap(),
            BTreeMap::from([("gain".into(), 2.0), ("bias".into(), -1.0)])
        );

        for (bad, needle) in [
            (json!(1), "JSON object"),
            (json!([]), "JSON object"),
            (json!({"": 0.5}), "nonempty"),
            (json!({"gain": null}), "finite FP32"),
            (json!({"gain": true}), "finite FP32"),
            (json!({"gain": "0.5"}), "finite FP32"),
            (json!({"gain": 1e100}), "finite FP32"),
            (json!({"gain": 1e-100}), "finite FP32"),
            (json!({"unknown": 0.5}), "unknown"),
            (json!({"gain": -0.1}), "outside declared range"),
            (json!({"gain": 2.5}), "outside declared range"),
        ] {
            let mut configured = config.clone();
            configured["core_parameter_defaults"] = bad;
            let error = Bootstrap::load(&configured.to_string(), &manifest)
                .err()
                .unwrap()
                .to_string();
            assert!(error.contains(needle), "expected '{needle}' in '{error}'");
        }

        let (plain_config, plain_manifest) = make_fixture(false);
        let mut with_override = plain_config;
        with_override["core_parameter_defaults"] = json!({"gain": 0.5});
        let error = Bootstrap::load(&with_override.to_string(), &plain_manifest)
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("no core parameters"), "{error}");
    }

    #[test]
    fn validate_loaded_image_processor_enforces_video_feature_token_and_explicit_settings() {
        use crate::{
            frontend::images::{ImageLimits, ImageSettings, QwenImageSettings},
            model::{
                CoreCapabilities, Modality, VisionCapabilities,
                contract::{ImageLayoutKind, ImagePreparationKind, ImageTokenLayout},
            },
        };

        let make_model = |video_feature_token: Option<u32>| {
            let mut model =
                crate::frontend::test_support::model_config(crate::model::testing::metadata());
            model.contract.frontend.image_layout = Some(ImageLayoutKind::Qwen);
            model.contract.frontend.image_preparation = Some(ImagePreparationKind::Qwen);
            model.contract.frontend.position_dimensions = 3;
            model.contract.frontend.image_tokens = Some(ImageTokenLayout {
                feature_token: 248_056,
                video_feature_token,
                span: None,
            });
            model.contract.vision = VisionCapabilities {
                feature_slots: 1,
                features_per_request: 256,
                max_images: 4,
                patches_per_feature: 4,
                patch_capacities: vec![256, 1024],
                patch_features: 0,
            };
            model
        };
        let legacy_qwen = QwenImageSettings {
            min_pixels: 4096,
            max_pixels: 65_536,
            position_side: 48,
            image_token_id: 248_056,
            video_token_id: 248_057,
        };
        let video_settings = crate::frontend::images::video::VideoInputSettings {
            fps: 2.0,
            min_frames: 4,
            max_frames: 768,
            min_pixels: 4096,
            max_pixels: 65_536,
            temporal_patch_size: 2,
            chunk_frames: 2,
            framing: crate::frontend::images::video::VideoFramingKind::TimestampedBracketed,
        };
        let limits = ImageLimits {
            max_images: 4,
            max_patches_per_image: 1024,
            max_total_patches: 1024,
            patches_per_feature: 4,
            ..Default::default()
        };

        // Legacy Qwen core (no video_feature_token, no video settings) loads cleanly as image-only.
        let legacy_model = make_model(None);
        let mut legacy_proc =
            ImageProcessor::load(ImageSettings::Qwen(legacy_qwen.clone()), limits).unwrap();
        assert!(legacy_proc.video_config().is_none());
        validate_loaded_image_processor(&legacy_model, &mut legacy_proc, None).unwrap();
        let legacy_caps = CoreCapabilities::from_contract(
            &legacy_model.contract,
            &crate::model::testing::manifest(&legacy_model),
        )
        .unwrap();
        assert!(legacy_caps.accepts(Modality::Image));
        assert!(!legacy_caps.accepts(Modality::Video));

        // Declaring video_feature_token without frontend video settings fails load validation.
        let video_model = make_model(Some(248_057));
        let err = validate_loaded_image_processor(&video_model, &mut legacy_proc, None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("prepared frontend video settings"), "{err}");

        // Declaring frontend video settings without video_feature_token also fails load validation.
        let mut video_proc = ImageProcessor::load(ImageSettings::Qwen(legacy_qwen), limits)
            .unwrap()
            .with_video_settings(Some(video_settings))
            .unwrap();
        let err = validate_loaded_image_processor(&legacy_model, &mut video_proc, None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("video_feature_token"), "{err}");

        // Declaring a mismatched video_feature_token fails parity validation.
        let mismatched_model = make_model(Some(248_058));
        let err = validate_loaded_image_processor(&mismatched_model, &mut video_proc, None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("differs from image processor video_token_id"), "{err}");

        // Matching video_feature_token + complete video settings succeeds and derives Modality::Video.
        validate_loaded_image_processor(&video_model, &mut video_proc, None).unwrap();
        let video_caps = CoreCapabilities::from_contract(
            &video_model.contract,
            &crate::model::testing::manifest(&video_model),
        )
        .unwrap();
        assert!(video_caps.accepts(Modality::Image));
        assert!(video_caps.accepts(Modality::Video));

        // Unimplemented non-Qwen image layouts fail closed when video is declared.
        let mut wrong_layout_model = make_model(Some(248_057));
        wrong_layout_model.contract.frontend.image_layout = Some(ImageLayoutKind::Mimo);
        let err = validate_loaded_image_processor(&wrong_layout_model, &mut video_proc, None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("does not support prepared frontend video inputs"), "{err}");

        // Unimplemented non-Qwen preparation profiles fail closed in `with_video_settings`.
        let unit_video_settings = crate::frontend::images::video::VideoInputSettings {
            temporal_patch_size: 1,
            chunk_frames: 1,
            ..video_settings
        };
        for (settings, v_settings) in [
            (
                ImageSettings::Mimo(crate::frontend::images::MimoImageSettings {
                    min_pixels: 4096,
                    max_pixels: 65_536,
                    image_mean: [0.5; 3],
                    image_std: [0.5; 3],
                }),
                video_settings,
            ),
            (
                ImageSettings::PatchMerge(crate::frontend::images::PatchMergeImageSettings {
                    min_pixels: 4096,
                    max_pixels: 65_536,
                    patch_size: 14,
                    image_mean: [0.5; 3],
                    image_std: [0.5; 3],
                    image_token: "<|image|>".into(),
                    start_token: "<|image_start|>".into(),
                    end_token: "<|image_end|>".into(),
                }),
                video_settings,
            ),
            (ImageSettings::PaddedGrid {}, unit_video_settings),
            (ImageSettings::Moonvit {}, unit_video_settings),
            (ImageSettings::Radio {}, unit_video_settings),
            (ImageSettings::Deepseek4 {}, unit_video_settings),
        ] {
            let err = ImageProcessor::load(settings, limits)
                .unwrap()
                .with_video_settings(Some(v_settings))
                .err()
                .unwrap()
                .to_string();
            assert!(err.contains("does not support video"), "{err}");
        }
    }

    #[test]
    fn validate_loaded_image_processor_accepts_glm_video_and_enforces_tokens() {
        use crate::{
            frontend::{
                Asset, Frontend, FrontendAssets,
                images::{
                    ImageLimits, ImageSettings,
                    video::{VideoFramingKind, VideoInputSettings},
                },
            },
            model::{
                CoreCapabilities, Modality, VisionCapabilities,
                contract::{ImageLayoutKind, ImagePreparationKind, ImageTokenLayout},
            },
        };
        use serde_json::Map;
        use sha2::{Digest, Sha256};

        let make_frontend = |specials: &[&str]| {
            static SERIAL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let root = std::env::temp_dir().join(format!(
                "flare-glm-cfg-video-{}-{}",
                std::process::id(),
                SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&root).unwrap();
            let vocab: tokenizers::models::bpe::Vocab = (0..128)
                .map(|id| ((id as u8 as char).to_string(), id))
                .collect();
            let model = tokenizers::models::bpe::BPE::builder()
                .vocab_and_merges(vocab, vec![])
                .build()
                .unwrap();
            let mut tok = tokenizers::Tokenizer::new(model);
            tok.add_special_tokens(
                specials
                    .iter()
                    .map(|text| tokenizers::AddedToken::from(*text, true))
                    .collect::<Vec<_>>(),
            )
            .unwrap();
            let asset = |name: &str, bytes: &[u8]| {
                let path = root.join(name);
                std::fs::write(&path, bytes).unwrap();
                Asset {
                    range: None,
                    path,
                    sha256: format!("{:x}", Sha256::digest(bytes)),
                }
            };
            let frontend = Frontend::load(
                FrontendAssets {
                    tokenizer: asset("tokenizer.json", tok.to_string(false).unwrap().as_bytes()),
                    tokens: Default::default(),
                    chat_template: Some(asset(
                        "chat_template.jinja",
                        b"{% mark %}{{ messages[0].content }}",
                    )),
                },
                Map::new(),
            )
            .unwrap();
            std::fs::remove_dir_all(&root).unwrap();
            frontend
        };

        let frontend = make_frontend(&[
            "<|begin_of_image|>",
            "<|end_of_image|>",
            "<|begin_of_video|>",
            "<|end_of_video|>",
            "<|image|>",
            "<|video|>",
        ]);
        let image_id = frontend.encode("<|image|>", false).unwrap()[0];
        let video_id = frontend.encode("<|video|>", false).unwrap()[0];

        let mut model =
            crate::frontend::test_support::model_config(crate::model::testing::metadata());
        model.contract.frontend.image_layout = Some(ImageLayoutKind::Glm);
        model.contract.frontend.image_preparation = Some(ImagePreparationKind::Glm);
        model.contract.frontend.position_dimensions = 3;
        model.contract.frontend.image_tokens = Some(ImageTokenLayout {
            feature_token: image_id,
            video_feature_token: Some(video_id),
            span: None,
        });
        model.contract.vision = VisionCapabilities {
            feature_slots: 4,
            features_per_request: 8192,
            max_images: 4,
            patches_per_feature: 4,
            patch_capacities: vec![64, 256, 1024, 4096, 16384, 32768],
            patch_features: 0,
        };

        let video_settings = VideoInputSettings {
            temporal_patch_size: 2,
            chunk_frames: 2,
            fps: 2.0,
            min_frames: 2,
            max_frames: 2048,
            min_pixels: 16 * 2 * 28 * 28,
            max_pixels: 240_000 * 2 * 28 * 28,
            framing: VideoFramingKind::TimestampedBracketed,
        };
        let limits = ImageLimits {
            max_images: 16,
            max_patches_per_image: 32_768,
            max_total_patches: 128_000,
            patches_per_feature: 4,
            ..Default::default()
        };
        let mut proc = ImageProcessor::load(ImageSettings::Glm {}, limits)
            .unwrap()
            .with_video_settings(Some(video_settings))
            .unwrap();

        // Rejecting before any successful bind leaves `proc` completely unmutated.
        let mut missing_tokens_model = model.clone();
        missing_tokens_model.contract.frontend.image_tokens = None;
        let err = validate_loaded_image_processor(&missing_tokens_model, &mut proc, Some(&frontend))
            .unwrap_err()
            .to_string();
        assert!(err.contains("frontend.image_tokens"), "{err}");
        assert!(proc.cached_glm_markers().is_none());

        // Cross-paired Qwen layout with Glm video processor fails closed without mutating `proc`.
        let mut cross_layout_model = model.clone();
        cross_layout_model.contract.frontend.image_layout = Some(ImageLayoutKind::Qwen);
        let err = validate_loaded_image_processor(&cross_layout_model, &mut proc, Some(&frontend))
            .unwrap_err()
            .to_string();
        assert!(err.contains("does not support prepared frontend video inputs"), "{err}");
        assert!(proc.cached_glm_markers().is_none());

        validate_loaded_image_processor(&model, &mut proc, Some(&frontend)).unwrap();
        let caps = CoreCapabilities::from_contract(
            &model.contract,
            &crate::model::testing::manifest(&model),
        )
        .unwrap();
        assert!(caps.accepts(Modality::Image));
        assert!(caps.accepts(Modality::Video));

        // Startup validation caches resolved GLM markers on `proc` so request preparation reuses them.
        let cached = proc.cached_glm_markers().expect("markers bound on success");
        assert_eq!(cached.image_id, image_id);
        assert_eq!(cached.video_id, Some(video_id));
        assert!(cached.timestamp_delimiters().is_ok());

        // Mismatched video_feature_token fails closed against tokenizer without altering cached markers.
        let mut bad_token_model = model.clone();
        bad_token_model
            .contract
            .frontend
            .image_tokens
            .as_mut()
            .unwrap()
            .video_feature_token = Some(video_id + 1);
        let err = validate_loaded_image_processor(&bad_token_model, &mut proc, Some(&frontend))
            .unwrap_err()
            .to_string();
        assert!(err.contains("GLM video placeholder token ID"), "{err}");
        assert_eq!(proc.cached_glm_markers(), Some(cached));

        // Missing <|begin_of_image|> / <|end_of_image|> fails closed for TimestampedBracketed
        // and preserves the previously cached markers without partial mutation.
        let no_delims = make_frontend(&["<|image|>", "<|video|>"]);
        let mut model2 = model.clone();
        model2.contract.frontend.image_tokens = Some(ImageTokenLayout {
            feature_token: no_delims.encode("<|image|>", false).unwrap()[0],
            video_feature_token: Some(no_delims.encode("<|video|>", false).unwrap()[0]),
            span: None,
        });
        let err = validate_loaded_image_processor(&model2, &mut proc, Some(&no_delims))
            .unwrap_err()
            .to_string();
        assert!(err.contains("<|begin_of_image|>"), "{err}");
        assert_eq!(proc.cached_glm_markers(), Some(cached));

        // Equal image and video tokens fail closed even when frontend is None.
        let mut equal_token_model = model.clone();
        equal_token_model
            .contract
            .frontend
            .image_tokens
            .as_mut()
            .unwrap()
            .video_feature_token = Some(image_id);
        let err = validate_loaded_image_processor(&equal_token_model, &mut proc, None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("must differ from feature_token"), "{err}");

        // Cross-paired (Qwen, Glm) and (Glm, Qwen) video preparation/layout combinations fail closed.
        let mut qwen_proc = ImageProcessor::load(
            ImageSettings::Qwen(crate::frontend::images::QwenImageSettings {
                min_pixels: 4096,
                max_pixels: 65_536,
                position_side: 48,
                image_token_id: image_id,
                video_token_id: video_id,
            }),
            limits,
        )
        .unwrap()
        .with_video_settings(Some(video_settings))
        .unwrap();
        let mut qwen_prep_glm_layout = model.clone();
        qwen_prep_glm_layout.contract.frontend.image_preparation = Some(ImagePreparationKind::Qwen);
        qwen_prep_glm_layout.contract.frontend.image_layout = Some(ImageLayoutKind::Glm);
        for fe in [Some(&frontend), None] {
            let err = validate_loaded_image_processor(&qwen_prep_glm_layout, &mut qwen_proc, fe)
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("does not support prepared frontend video inputs"),
                "{err}"
            );
        }

        let mut glm_prep_qwen_layout = model.clone();
        glm_prep_qwen_layout.contract.frontend.image_preparation = Some(ImagePreparationKind::Glm);
        glm_prep_qwen_layout.contract.frontend.image_layout = Some(ImageLayoutKind::Qwen);
        for fe in [Some(&frontend), None] {
            let err = validate_loaded_image_processor(&glm_prep_qwen_layout, &mut proc, fe)
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("does not support prepared frontend video inputs"),
                "{err}"
            );
            assert_eq!(proc.cached_glm_markers(), Some(cached));
        }

        // Missing video_feature_token rejects GLM video settings without mutating cached markers.
        let mut image_only_model = model.clone();
        image_only_model
            .contract
            .frontend
            .image_tokens
            .as_mut()
            .unwrap()
            .video_feature_token = None;
        assert!(validate_loaded_image_processor(&image_only_model, &mut proc, Some(&frontend)).is_err());
        assert_eq!(proc.cached_glm_markers(), Some(cached));
    }

    #[test]
    fn bootstrap_parses_overlay_config_and_rejects_non_loopback_admin_bind() {
        use crate::model::contract::GraphOperation;
        use serde_json::json;
        use sha2::{Digest, Sha256};
        use std::path::PathBuf;

        struct FixtureDirectory(PathBuf);
        impl Drop for FixtureDirectory {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let directory = FixtureDirectory(std::env::temp_dir().join(format!(
            "flare-bootstrap-overlay-config-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        )));
        std::fs::create_dir(&directory.0).unwrap();
        let vocab: tokenizers::models::bpe::Vocab = (0..128)
            .map(|id| ((id as u8 as char).to_string(), id))
            .collect();
        let tokenizer = tokenizers::Tokenizer::new(
            tokenizers::models::bpe::BPE::builder()
                .vocab_and_merges(vocab, vec![])
                .build()
                .unwrap(),
        );
        let tokenizer_bytes = tokenizer.to_string(false).unwrap().into_bytes();
        let tokenizer_path = directory.0.join("tokenizer.json");
        std::fs::write(&tokenizer_path, &tokenizer_bytes).unwrap();
        let tokenizer_asset = json!({
            "path": tokenizer_path,
            "sha256": format!("{:x}", Sha256::digest(&tokenizer_bytes))
        });
        let template_bytes = b"{% mark %}{{ messages[0].content }}";
        let template_path = directory.0.join("chat_template.jinja");
        std::fs::write(&template_path, template_bytes).unwrap();
        let template_asset = json!({
            "path": template_path,
            "sha256": format!("{:x}", Sha256::digest(template_bytes))
        });

        let mut model =
            crate::frontend::test_support::model_config(crate::model::testing::metadata());
        model.prepared_sequence_tokens = 2048;
        model.limits = SchedulerLimits {
            request_slots: 1,
            max_active: 1,
            max_sequence_tokens: 2048,
            prefill_chunk_size: 512,
            pages: 64,
            snapshots: 40,
        };
        model.eos_token_ids = vec![0];
        model.contract.graphs.retain(|graph| {
            graph.kind != GraphOperation::Speculative && graph.graph.split('-').nth(1) == Some("1")
        });
        let mut manifest: ExecutionManifest = crate::model::testing::manifest(&model);
        for (index, graph) in manifest.graphs.iter_mut().enumerate() {
            graph.handle = index + 1;
        }
        let base = json!({
            "identity": "11".repeat(32),
            "model_id": "overlay-test-model",
            "max_sequence_tokens": model.prepared_sequence_tokens,
            "prefill_chunk_size": model.limits.prefill_chunk_size,
            "pages": model.limits.pages,
            "snapshots": model.limits.snapshots,
            "model_contract": model.contract,
            "sampling_defaults": model.sampling_defaults,
            "frontend": {"tokenizer": {}, "eos_token_ids": [0]},
            "assets": {"tokenizer": tokenizer_asset, "chat_template": template_asset}
        });

        let mut valid = base.clone();
        valid["admin_bind"] = json!("127.0.0.1:9099");
        valid["lora_dir"] = json!("/var/lib/flare/loras");
        valid["lora_overlays"] = json!([
            {
                "name": "reflex-a",
                "path": "reflex_a.safetensors",
                "slot": 0,
                "scale": 1.25,
                "alias": "base-reflex-a",
                "uncensored_alias": "base-reflex-a-uncensored",
                "allowed_scales": [0.0, 1.0, 1.25]
            }
        ]);
        let loaded = Bootstrap::load(&valid.to_string(), &manifest).unwrap();
        assert_eq!(
            loaded.server.admin_bind,
            Some("127.0.0.1:9099".parse().unwrap())
        );
        assert_eq!(
            loaded.server.lora_dir,
            Some(PathBuf::from("/var/lib/flare/loras"))
        );
        assert_eq!(loaded.server.lora_overlays.len(), 1);
        assert_eq!(loaded.server.lora_overlays[0].name, "reflex-a");
        assert_eq!(loaded.server.lora_overlays[0].slot, Some(0));
        assert_eq!(loaded.server.lora_overlays[0].scale, 1.25);
        assert_eq!(
            loaded.server.lora_overlays[0].alias.as_deref(),
            Some("base-reflex-a")
        );
        assert_eq!(
            loaded.server.lora_overlays[0].uncensored_alias.as_deref(),
            Some("base-reflex-a-uncensored")
        );
        assert_eq!(
            loaded.server.lora_overlays[0].allowed_scales,
            vec![0.0, 1.0, 1.25]
        );

        // IPv6 loopback is accepted.
        let mut ipv6_loopback = base.clone();
        ipv6_loopback["admin_bind"] = json!("[::1]:9099");
        let loaded_v6 = Bootstrap::load(&ipv6_loopback.to_string(), &manifest).unwrap();
        assert_eq!(
            loaded_v6.server.admin_bind,
            Some("[::1]:9099".parse().unwrap())
        );

        // Non-loopback admin_bind (including 0.0.0.0, ::, and IPv4-mapped non-loopback) fails closed.
        for bad_bind in [
            "0.0.0.0:9099",
            "192.0.2.10:9099",
            "[::]:9099",
            "[::ffff:192.0.2.10]:9099",
        ] {
            let mut bad = base.clone();
            bad["admin_bind"] = json!(bad_bind);
            let err = Bootstrap::load(&bad.to_string(), &manifest)
                .err()
                .expect("non-loopback admin_bind must fail closed")
                .to_string();
            assert!(err.contains("loopback"), "{bad_bind}: {err}");
        }

        // thinking_loop_guard, alias_thinking_loop_guards, and lora_span_decode_skip defaults + parsing.
        let defaults = Bootstrap::load(&base.to_string(), &manifest).unwrap();
        assert_eq!(
            defaults.server.thinking_loop_guard,
            crate::server::ThinkingLoopGuardMode::Off
        );
        assert!(defaults.server.alias_thinking_loop_guards.is_empty());
        assert!(defaults.server.lora_span_decode_skip);

        let mut custom = base.clone();
        custom["thinking_loop_guard"] = json!("greedy_close");
        custom["alias_thinking_loop_guards"] = json!({
            "alias-a": "dampen-copy",
            "alias-b": "off"
        });
        custom["lora_span_decode_skip"] = json!(false);
        let loaded_custom = Bootstrap::load(&custom.to_string(), &manifest).unwrap();
        assert_eq!(
            loaded_custom.server.thinking_loop_guard,
            crate::server::ThinkingLoopGuardMode::GreedyClose
        );
        assert_eq!(
            loaded_custom.server.alias_thinking_loop_guards.get("alias-a"),
            Some(&crate::server::ThinkingLoopGuardMode::DampenCopy)
        );
        assert_eq!(
            loaded_custom.server.alias_thinking_loop_guards.get("alias-b"),
            Some(&crate::server::ThinkingLoopGuardMode::Off)
        );
        assert!(!loaded_custom.server.lora_span_decode_skip);

        let mut bad_guard = base.clone();
        bad_guard["thinking_loop_guard"] = json!("bogus");
        assert!(Bootstrap::load(&bad_guard.to_string(), &manifest).is_err());

        let mut bad_skip = base.clone();
        bad_skip["lora_span_decode_skip"] = json!("yes");
        assert!(Bootstrap::load(&bad_skip.to_string(), &manifest).is_err());
    }
}
