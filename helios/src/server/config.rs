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
    let frontend = Frontend::load_with_settings(
        FrontendAssets {
            tokenizer: asset("tokenizer")?,
            tokens: frontend_settings.tokenizer.clone(),
            chat_template: jinja.then(|| asset("chat_template")).transpose()?,
        },
        defaults,
        frontend_settings,
    )?;
    let declared = crate::model::declared_control_tokens(&frontend, contract_frontend)?;
    let frontend = frontend.with_controls(declared);
    frontend.prepare_token_bytes()?;
    Ok(frontend)
}

/// Pre-load the tokenizer and chat template from prepared server config on a background CPU thread.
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
    let frontend = load_frontend_inner(object, &frontend_settings, &contract.frontend)?;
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
        Self::load_inner(json, manifest, preloaded).map_err(|error| match error {
            crate::Error::Execution(crate::ExecutionError::State(_)) => {
                crate::ExecutionError::Manifest(crate::Failure::caused_by(error.to_string(), error))
                    .into()
            }
            _ => error,
        })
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
        let contract = serde_json::from_value(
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
        let variants: Vec<crate::model::ModelVariant> = match object.get("model_variants") {
            None | Some(Value::Null) => Vec::new(),
            Some(value) => serde_json::from_value(value.clone()).map_err(|error| {
                crate::ExecutionError::Manifest(crate::Failure::caused_by(
                    format!("invalid model_variants metadata: {error}"),
                    error,
                ))
            })?,
        };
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
                prefill_chunk_size: usize::try_from(integer("prefill_chunk_size", Some(4096))?)
                    .map_err(|error| {
                        crate::ExecutionError::Manifest(crate::Failure::caused_by(
                            "prefill chunk extent overflow",
                            error,
                        ))
                    })?,
                pages: u32::try_from(integer("pages", None)?).map_err(|error| {
                    crate::ExecutionError::Manifest(crate::Failure::caused_by(
                        "page capacity overflow",
                        error,
                    ))
                })?,
                snapshots: u32::try_from(integer("snapshots", None)?).map_err(|error| {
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
            variants,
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
                Some(integer("max_sequence_tokens", None)?),
            )?)
            .map_err(|error| {
                crate::ExecutionError::Manifest(crate::Failure::caused_by(
                    "default output limit overflow",
                    error,
                ))
            })?,
        };
        model
            .contract
            .graphs
            .retain(|g| manifest.graphs.iter().any(|m| m.name == g.graph));
        model.fit_context();
        crate::model::catalog::validate(&model, manifest)?;
        let frontend = match preloaded {
            Some(preloaded) if preloaded.key == frontend_cache_key(object) => preloaded.frontend,
            _ => load_frontend_inner(object, &frontend_settings, &model.contract.frontend)?,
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
            Some(ImageProcessor::load(
                frontend_settings
                    .image
                    .ok_or("vision requires prepared image settings")?,
                image_limits(&model.contract.vision, model.limits.max_sequence_tokens)?,
            )?)
        } else {
            if frontend_settings.image.is_some() {
                return Err("text-only model must not declare image settings".into());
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
        let mut scheduling_policy = match object.get("scheduler_policy") {
            None => crate::scheduler::PolicyConfig::default()
                .with_active_decode_prefill_chunk_cap(Some(
                    crate::scheduler::ACTIVE_DECODE_PREFILL_CHUNK_CAP,
                )),
            Some(Value::String(value)) if value == "balanced" => {
                crate::scheduler::PolicyConfig::default().with_active_decode_prefill_chunk_cap(
                    Some(crate::scheduler::ACTIVE_DECODE_PREFILL_CHUNK_CAP),
                )
            }
            Some(Value::String(value)) if value == "throughput" => {
                crate::scheduler::PolicyConfig::throughput()
            }
            Some(_) => return Err("scheduler_policy must be balanced or throughput".into()),
        }
        .with_low_c_full_draft(crate::scheduler::speculation::DEFAULT_LOW_C_FULL_DRAFT);
        for (name, coefficient) in [
            ("scheduler_terminal_value", &mut scheduling_policy.terminal_value),
            ("scheduler_terminal_age_price", &mut scheduling_policy.terminal_age_price),
        ] {
            if let Some(value) = object.get(name) {
                *coefficient = value.as_f64()
                    .filter(|value| value.is_finite() && *value >= 0.0)
                    .ok_or_else(|| format!("{name} must be finite and nonnegative"))?;
            }
        }
        if let Some(value) = object.get("scheduler_checkpoint_extra_work_fraction") {
            scheduling_policy.checkpoint_extra_work_fraction = value.as_f64()
                .filter(|value| value.is_finite() && (0.0..=1.0).contains(value))
                .ok_or("scheduler_checkpoint_extra_work_fraction must be finite and between zero and one")?;
        }
        if let Some(value) = object.get("mtp_adaptive_verification_alpha") {
            scheduling_policy.adaptive_verification_alpha = value.as_f64()
                .filter(|v| v.is_finite() && *v > 0.0)
                .ok_or("adaptive verification alpha must be finite and greater than zero")?;
        }
        if let Some(value) = object.get("mtp_low_c_full_draft") {
            scheduling_policy.mtp_low_c_full_draft = value
                .as_bool()
                .ok_or("mtp_low_c_full_draft must be a boolean")?;
        } else if let Ok(raw) = std::env::var("FLARE_MTP_LOW_C_FULL_DRAFT") {
            match raw.trim().to_ascii_lowercase().as_str() {
                "1" | "true" | "yes" | "on" => scheduling_policy.mtp_low_c_full_draft = true,
                "0" | "false" | "no" | "off" => scheduling_policy.mtp_low_c_full_draft = false,
                _ => {
                    return Err(
                        "FLARE_MTP_LOW_C_FULL_DRAFT must be a boolean (true/false/1/0)".into(),
                    );
                }
            }
        }
        if let Some(value) = object.get("mtp_low_c_max_active") {
            let max_active = value
                .as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .filter(|&v| v >= 1)
                .ok_or("mtp_low_c_max_active must be a positive integer")?;
            scheduling_policy.mtp_low_c_max_active = max_active;
        } else if let Ok(raw) = std::env::var("FLARE_MTP_LOW_C_MAX_ACTIVE") {
            let max_active = raw
                .trim()
                .parse::<usize>()
                .ok()
                .filter(|&v| v >= 1)
                .ok_or("FLARE_MTP_LOW_C_MAX_ACTIVE must be a positive integer")?;
            scheduling_policy.mtp_low_c_max_active = max_active;
        }
        let server = ServerConfig {
            log_to_stderr: true,
            scheduling_policy,
            thinking_token_budget: object.get("thinking_token_budget")
                .filter(|value| !value.is_null())
                .map(|value| value.as_u64()
                    .and_then(|value| u32::try_from(value).ok())
                    .filter(|&value| value > 0)
                    .ok_or("server configuration thinking_token_budget must be a positive 32-bit integer"))
                .transpose()?,
            api_key: Some(optional_text("api_key")?).filter(|key| !key.is_empty()),
            served_names,
            context_hint: optional_text("context_hint")?,
            capacity_hint: optional_text("capacity_hint")?,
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

impl ServerConfig {
    pub(super) fn validate_thinking_budget(
        &self,
        frontend: &Frontend,
        model: &ModelConfig,
    ) -> Result<()> {
        if self.thinking_token_budget.is_some() {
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
        assert_eq!(loaded.server.scheduling_policy.adaptive_verification_alpha, 1.0);
        assert!(loaded.server.scheduling_policy.mtp_low_c_full_draft);
        assert_eq!(loaded.server.scheduling_policy.mtp_low_c_max_active, 2);
        assert_eq!(
            loaded.server.scheduling_policy.active_decode_prefill_chunk_cap,
            Some(crate::scheduler::ACTIVE_DECODE_PREFILL_CHUNK_CAP)
        );
        for preference in ["balanced", "throughput"] {
            let mut configured = legacy.clone();
            configured["scheduler_policy"] = preference.into();
            let defaults = Bootstrap::load(&configured.to_string(), &manifest).unwrap();
            assert!(defaults.server.scheduling_policy.mtp_low_c_full_draft);
            assert_eq!(defaults.server.scheduling_policy.mtp_low_c_max_active, 2);
            assert_eq!(
                defaults.server.scheduling_policy.active_decode_prefill_chunk_cap,
                if preference == "balanced" {
                    Some(crate::scheduler::ACTIVE_DECODE_PREFILL_CHUNK_CAP)
                } else {
                    None
                }
            );
            for flag in [false, true] {
                let mut overrides = configured.clone();
                overrides["mtp_low_c_full_draft"] = flag.into();
                let loaded = Bootstrap::load(&overrides.to_string(), &manifest).unwrap();
                assert_eq!(loaded.server.scheduling_policy.mtp_low_c_full_draft, flag);
            }
            for invalid in [json!(1), json!("true"), json!(null)] {
                let mut overrides = configured.clone();
                overrides["mtp_low_c_full_draft"] = invalid;
                assert!(Bootstrap::load(&overrides.to_string(), &manifest).err().unwrap()
                    .to_string().contains("mtp_low_c_full_draft"));
            }
            for max_active in [1usize, 2, 4] {
                let mut overrides = configured.clone();
                overrides["mtp_low_c_max_active"] = max_active.into();
                let loaded = Bootstrap::load(&overrides.to_string(), &manifest).unwrap();
                assert_eq!(loaded.server.scheduling_policy.mtp_low_c_max_active, max_active);
            }
            for invalid in [json!(0), json!(-1), json!("2"), json!(null)] {
                let mut overrides = configured.clone();
                overrides["mtp_low_c_max_active"] = invalid;
                assert!(Bootstrap::load(&overrides.to_string(), &manifest).err().unwrap()
                    .to_string().contains("mtp_low_c_max_active"));
            }
            assert_eq!(defaults.server.scheduling_policy.terminal_value, 256.0);
            assert_eq!(defaults.server.scheduling_policy.terminal_age_price, 1.0);
            assert_eq!(defaults.server.scheduling_policy.checkpoint_extra_work_fraction, 0.05);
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
        let mut with_null = omitted;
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
    }
}
