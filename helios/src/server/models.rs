/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Model discovery uses the same effective configuration as request admission.

use crate::model::ModelConfig;
use axum::{
    Json, Router,
    extract::{Path, State, rejection::JsonRejection},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};

#[derive(Clone, Debug)]
pub(super) struct ServedVariant {
    pub model_variant_index: usize,
    pub model_name: String,
    pub graph_variant: String,
    pub graph_variant_index: u16,
    pub default_core_parameters: crate::model::CoreParameters,
    pub decode_weight_bytes: u64,
    pub overlay_slot: Option<u32>,
    pub overlay_digest: Option<[u8; 32]>,
    pub overlay_sha256: Option<String>,
    pub parent_model: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum ModelResolveError {
    MissingModel,
    NotFound(String),
}

pub(super) struct ModelCatalog {
    variants: Vec<ServedVariant>,
    cards: Vec<Value>,
    lookup: HashMap<String, usize>,
    ollama_models: Vec<Value>,
    ollama_infos: Vec<Value>,
    strict_routing: bool,
    has_overlays: bool,
    has_overlay_param: bool,
}

pub(super) fn response_name<'a>(model: &'a ModelConfig, served_names: &'a [String]) -> &'a str {
    if let Some(custom) = served_names.iter().find(|name| !name.is_empty()) {
        return custom.as_str();
    }
    if let Some(base) = model
        .variants
        .iter()
        .find(|v| v.graph_variant.is_empty())
        .or_else(|| model.variants.first())
    {
        return base.model_name.as_str();
    }
    &model.model_id
}

impl ModelCatalog {
    #[cfg(test)]
    pub(super) fn new(
        model: &ModelConfig,
        served_names: &[String],
        thinking_token_budget: Option<u32>,
    ) -> Self {
        Self::try_new(model, served_names, &[], thinking_token_budget)
            .expect("valid test model catalog")
    }

    pub(super) fn try_new(
        model: &ModelConfig,
        served_names: &[String],
        overlays: &[crate::overlay::ServedOverlay],
        thinking_token_budget: Option<u32>,
    ) -> crate::Result<Self> {
        // The timestamp describes this serving instance, not the source checkpoint.
        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let has_multi_variants = !model.variants.is_empty();
        let has_overlays = !overlays.is_empty();
        let has_overlay_param = model
            .contract
            .core_parameters
            .iter()
            .any(|p| p.name == crate::overlay::OVERLAY_SLOT_PARAMETER);
        let strict_routing = has_multi_variants || has_overlays;
        // Bootstrap validated these capacities before serving; a text-only core has none.
        let limits = model
            .contract
            .vision
            .enabled()
            .then(|| {
                super::config::image_limits(
                    &model.contract.vision,
                    model.limits.max_sequence_tokens,
                )
                .ok()
            })
            .flatten();
        let mut capabilities = vec!["completion"];
        if model.contract.vision.enabled() {
            capabilities.push("vision");
        }
        if model.contract.frontend.tools.is_some() {
            capabilities.push("tools");
        }
        if model.contract.frontend.reasoning.is_some() {
            capabilities.push("thinking");
        }
        let base_details = json!({
            "parent_model": "",
            "format": "flare",
            "family": "",
            "families": [],
            "parameter_size": "",
            "quantization_level": "",
        });
        let base_overlay_slot = (has_overlay_param || has_overlays).then_some(0u32);
        let mut variants = Vec::new();
        let mut lookup = HashMap::new();
        let mut canonical_names = HashSet::new();
        let mut pending_aliases: Vec<(String, usize)> = Vec::new();

        if has_multi_variants {
            let base_index = model
                .variants
                .iter()
                .position(|v| v.graph_variant.is_empty())
                .unwrap_or(0);
            let declared_base_name = model.variants[base_index].model_name.as_str();
            let custom_base = served_names
                .iter()
                .find(|name| !name.is_empty())
                .map(String::as_str);
            let mut base_served_names = Vec::with_capacity(model.variants.len());
            for (idx, variant) in model.variants.iter().enumerate() {
                let served_name = if let Some(custom) = custom_base {
                    if idx == base_index {
                        custom.to_owned()
                    } else if let Some(suffix) = variant.model_name.strip_prefix(declared_base_name)
                    {
                        format!("{custom}{suffix}")
                    } else {
                        variant.model_name.clone()
                    }
                } else {
                    variant.model_name.clone()
                };
                if !canonical_names.insert(served_name.clone()) {
                    return Err(format!("duplicate served model name {served_name:?}").into());
                }
                let entry_idx = variants.len();
                let graph_variant_index = model
                    .graph_variant_index(&variant.graph_variant)
                    .unwrap_or(0);
                variants.push(ServedVariant {
                    model_variant_index: entry_idx,
                    model_name: served_name.clone(),
                    graph_variant: variant.graph_variant.clone(),
                    graph_variant_index,
                    default_core_parameters: variant.default_core_parameters.clone(),
                    decode_weight_bytes: model.variant_decode_weight_bytes(idx),
                    overlay_slot: base_overlay_slot,
                    overlay_digest: None,
                    overlay_sha256: None,
                    parent_model: None,
                });
                lookup.insert(served_name.clone(), entry_idx);
                base_served_names.push(served_name);
                if variant.model_name != base_served_names[idx] {
                    pending_aliases.push((variant.model_name.clone(), entry_idx));
                }
                for alias in &variant.aliases {
                    if !alias.is_empty() {
                        pending_aliases.push((alias.clone(), entry_idx));
                    }
                }
            }
            if !model.model_id.is_empty() {
                pending_aliases.push((model.model_id.clone(), base_index));
            }
            for name in served_names.iter().filter(|name| !name.is_empty()) {
                pending_aliases.push((name.clone(), base_index));
            }

            // Cartesian expansion: every runtime overlay automatically exposes
            // OVERLAY_NAME (for V_base) and OVERLAY_NAME + suffix_i (for each non-base V_i).
            for overlay in overlays {
                let digest = crate::overlay::parse_sha256_hex(&overlay.sha256)?;
                for (idx, variant) in model.variants.iter().enumerate() {
                    let ov_name = if idx == base_index {
                        overlay.name.clone()
                    } else if let Some(suffix) = variant.model_name.strip_prefix(declared_base_name)
                    {
                        format!("{}{suffix}", overlay.name)
                    } else {
                        format!("{}-{}", overlay.name, variant.model_name)
                    };
                    if !canonical_names.insert(ov_name.clone()) {
                        return Err(format!(
                            "duplicate runtime overlay model name {ov_name:?}"
                        )
                        .into());
                    }
                    let entry_idx = variants.len();
                    let graph_variant_index = model
                        .graph_variant_index(&variant.graph_variant)
                        .unwrap_or(0);
                    variants.push(ServedVariant {
                        model_variant_index: entry_idx,
                        model_name: ov_name.clone(),
                        graph_variant: variant.graph_variant.clone(),
                        graph_variant_index,
                        default_core_parameters: variant.default_core_parameters.clone(),
                        decode_weight_bytes: model.variant_decode_weight_bytes(idx),
                        overlay_slot: Some(overlay.slot),
                        overlay_digest: Some(digest),
                        overlay_sha256: Some(overlay.sha256.clone()),
                        parent_model: Some(base_served_names[idx].clone()),
                    });
                    lookup.insert(ov_name, entry_idx);
                }
            }
        } else {
            let base_id = response_name(model, served_names).to_owned();
            canonical_names.insert(base_id.clone());
            variants.push(ServedVariant {
                model_variant_index: 0,
                model_name: base_id.clone(),
                graph_variant: String::new(),
                graph_variant_index: 0,
                default_core_parameters: Default::default(),
                decode_weight_bytes: model.decode_weight_bytes,
                overlay_slot: base_overlay_slot,
                overlay_digest: None,
                overlay_sha256: None,
                parent_model: None,
            });
            lookup.insert(base_id.clone(), 0);
            for name in std::iter::once(&model.model_id)
                .chain(served_names)
                .filter(|name| !name.is_empty())
            {
                pending_aliases.push((name.clone(), 0));
            }
            for overlay in overlays {
                let digest = crate::overlay::parse_sha256_hex(&overlay.sha256)?;
                if !canonical_names.insert(overlay.name.clone()) {
                    return Err(format!(
                        "duplicate runtime overlay model name {:?}",
                        overlay.name
                    )
                    .into());
                }
                let entry_idx = variants.len();
                variants.push(ServedVariant {
                    model_variant_index: entry_idx,
                    model_name: overlay.name.clone(),
                    graph_variant: String::new(),
                    graph_variant_index: 0,
                    default_core_parameters: Default::default(),
                    decode_weight_bytes: model.decode_weight_bytes,
                    overlay_slot: Some(overlay.slot),
                    overlay_digest: Some(digest),
                    overlay_sha256: Some(overlay.sha256.clone()),
                    parent_model: Some(base_id.clone()),
                });
                lookup.insert(overlay.name.clone(), entry_idx);
            }
        }

        // Reject overlay names colliding with any base alias/model_id/served_name, and wire aliases.
        if has_overlays {
            let overlay_names: HashSet<&str> = variants
                .iter()
                .filter(|v| v.overlay_digest.is_some())
                .map(|v| v.model_name.as_str())
                .collect();
            for (alias, _) in &pending_aliases {
                if overlay_names.contains(alias.as_str()) {
                    return Err(format!(
                        "runtime overlay model name {alias:?} collides with a base model alias"
                    )
                    .into());
                }
            }
        }
        for (alias, entry_idx) in pending_aliases {
            lookup.entry(alias).or_insert(entry_idx);
        }

        let mut cards = Vec::with_capacity(variants.len());
        let mut ollama_models = Vec::with_capacity(variants.len());
        let mut ollama_infos = Vec::with_capacity(variants.len());
        for (index, variant) in variants.iter().enumerate() {
            let id = variant.model_name.as_str();
            let core_parameters: Vec<_> = model
                .contract
                .core_parameters
                .iter()
                .filter(|parameter| parameter.name != crate::overlay::OVERLAY_SLOT_PARAMETER)
                .map(|parameter| {
                    let default_value = variant
                        .default_core_parameters
                        .get(&parameter.name)
                        .copied()
                        .unwrap_or(parameter.default_value);
                    let range = parameter.range.map(|range| {
                        crate::model::contract::CoreParameterRange {
                            min: crate::model::contract::canonical_core_parameter(range.min),
                            max: crate::model::contract::canonical_core_parameter(range.max),
                        }
                    });
                    json!({
                        "name": &parameter.name,
                        "default": crate::model::contract::canonical_core_parameter(default_value),
                        "range": range,
                    })
                })
                .collect();
            let mut flare = json!({
                "vocab_size": model.contract.vocabulary,
                "max_top_logprobs": model.max_top_logprobs,
                "max_concurrency": model.limits.max_active,
                "prefill_chunk_size": model.limits.prefill_chunk_size,
                "default_max_tokens": model.max_new_tokens,
                "sampling_defaults": model.sampling_defaults,
                "thinking_token_budget": thinking_token_budget,
                "sampling_ranges": model.sampling_ranges,
                "core_parameters": core_parameters,
                "max_images_per_prompt": limits.map_or(0, |l| l.max_images),
                "max_image_tokens_per_prompt": limits.map_or(0, |l| l.max_image_tokens_per_prompt()),
                "image_feature_window_tokens": model.contract.vision.features_per_request,
                "max_image_tokens_per_image": limits.map_or(0, |l| l.max_image_tokens_per_image()),
                "max_image_pixels": limits.map_or(0, |l| l.max_input_pixels),
                "max_image_bytes": limits.map_or(0, |l| l.max_encoded_bytes),
                "input_modalities": if model.contract.vision.enabled() {
                    vec!["text", "image"]
                } else {
                    vec!["text"]
                },
                "output_modalities": ["text"],
            });
            if has_multi_variants {
                let obj = flare.as_object_mut().unwrap();
                obj.insert("graph_variant".into(), json!(variant.graph_variant));
                if variant.decode_weight_bytes > 0 {
                    obj.insert(
                        "decode_weight_bytes".into(),
                        json!(variant.decode_weight_bytes),
                    );
                }
            }
            if let (Some(slot), Some(sha256)) = (variant.overlay_slot, variant.overlay_sha256.as_ref())
            {
                flare.as_object_mut().unwrap().insert(
                    "overlay".into(),
                    json!({
                        "slot": slot,
                        "sha256": sha256,
                    }),
                );
            }
            // Match vLLM's ModelCard / ModelPermission wire fields while
            // advertising only features supported by this server.
            let card = json!({
                "id": id,
                "object": "model",
                "created": created,
                "owned_by": "local",
                "root": model.model_id,
                "parent": variant.parent_model,
                "max_model_len": model.limits.max_sequence_tokens,
                "permission": [{
                    "id": format!("modelperm-{created}-{index}"),
                    "object": "model_permission",
                    "created": created,
                    "allow_create_engine": false,
                    "allow_sampling": true,
                    "allow_logprobs": model.max_top_logprobs != 0,
                    "allow_search_indices": false,
                    "allow_view": true,
                    "allow_fine_tuning": false,
                    "organization": "*",
                    "group": null,
                    "is_blocking": false,
                }],
                "flare": flare,
            });
            let mut details = base_details.clone();
            if let Some(parent) = &variant.parent_model {
                details["parent_model"] = json!(parent);
            }
            let ollama_info = json!({
                "details": details,
                "capabilities": capabilities,
                "model_info": {
                    "general.name": id,
                    "flare.context_length": model.limits.max_sequence_tokens,
                    "flare.vocab_size": model.contract.vocabulary,
                },
            });
            // Discovery clients cache /api/show by digest, including across server restarts.
            let mut digest = Sha256::new();
            digest.update(model.identity);
            if has_multi_variants {
                digest.update(b"\0variant:");
                digest.update(variant.graph_variant.as_bytes());
                for (k, v) in &variant.default_core_parameters {
                    if k == crate::overlay::OVERLAY_SLOT_PARAMETER {
                        continue;
                    }
                    digest.update(b"\0param:");
                    digest.update(k.as_bytes());
                    digest.update(b"=");
                    digest.update(
                        crate::model::contract::canonical_core_parameter(*v).to_le_bytes(),
                    );
                }
            }
            if let Some(sha256) = &variant.overlay_sha256 {
                digest.update(b"\0overlay:");
                digest.update(sha256.as_bytes());
            }
            digest.update(ollama_info.to_string().as_bytes());
            let ollama_model = json!({
                "name": id,
                "model": id,
                "modified_at": "0001-01-01T00:00:00Z",
                "size": 0,
                "digest": format!("{:x}", digest.finalize()),
                "details": details,
            });
            cards.push(card);
            ollama_models.push(ollama_model);
            ollama_infos.push(ollama_info);
        }
        Ok(Self {
            variants,
            cards,
            lookup,
            ollama_models,
            ollama_infos,
            strict_routing,
            has_overlays,
            has_overlay_param,
        })
    }

    pub(super) fn is_strict(&self) -> bool {
        self.strict_routing
    }

    pub(super) fn forbids_client_overlay_slot(&self) -> bool {
        self.has_overlays || self.has_overlay_param
    }

    pub(super) fn metric_variant_labels(&self) -> Vec<(String, String)> {
        if !self.strict_routing {
            return Vec::new();
        }
        self.variants
            .iter()
            .map(|variant| (variant.model_name.clone(), variant.graph_variant.clone()))
            .collect()
    }

    pub(super) fn resolve_for_generation(
        &self,
        requested: Option<&str>,
    ) -> std::result::Result<&ServedVariant, ModelResolveError> {
        if !self.strict_routing {
            return Ok(&self.variants[0]);
        }
        match requested {
            None => {
                if self.has_overlays {
                    Err(ModelResolveError::MissingModel)
                } else {
                    Ok(&self.variants[0])
                }
            }
            Some(name) if name.trim().is_empty() => {
                if self.has_overlays {
                    Err(ModelResolveError::MissingModel)
                } else {
                    Err(ModelResolveError::NotFound(name.to_owned()))
                }
            }
            Some(name) => self
                .lookup
                .get(name)
                .map(|&index| &self.variants[index])
                .ok_or_else(|| ModelResolveError::NotFound(name.to_owned())),
        }
    }
}

pub(super) fn router_with_catalog<S>(catalog: Arc<ModelCatalog>) -> Router<S>
where
    S: Clone + Send + Sync + 'static,
{
    Router::new()
        .route("/v1/models", get(list))
        // A wildcard also accepts repository IDs such as organization/model.
        .route("/v1/models/{*model}", get(retrieve))
        .route("/api/tags", get(ollama_list))
        .route("/api/show", post(ollama_show))
        .with_state(catalog)
}

#[cfg(test)]
pub(super) fn router<S>(
    model: &ModelConfig,
    served_names: &[String],
    thinking_token_budget: Option<u32>,
) -> Router<S>
where
    S: Clone + Send + Sync + 'static,
{
    router_with_catalog(Arc::new(ModelCatalog::new(
        model,
        served_names,
        thinking_token_budget,
    )))
}

async fn ollama_list(State(catalog): State<Arc<ModelCatalog>>) -> Json<Value> {
    Json(json!({"models": &catalog.ollama_models}))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ShowRequest {
    model: String,
    #[serde(default, rename = "verbose")]
    _verbose: bool,
}

async fn ollama_show(
    State(catalog): State<Arc<ModelCatalog>>,
    request: Result<Json<ShowRequest>, JsonRejection>,
) -> Response {
    let request = match request {
        Ok(Json(request)) => request,
        Err(error) => {
            let status = match error.status() {
                StatusCode::UNPROCESSABLE_ENTITY => StatusCode::BAD_REQUEST,
                status => status,
            };
            return (status, Json(json!({"error": error.body_text()}))).into_response();
        }
    };
    if request.model.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "model is required"})),
        )
            .into_response();
    }
    if let Some(&index) = catalog.lookup.get(&request.model) {
        Json(catalog.ollama_infos[index].clone()).into_response()
    } else {
        (
            StatusCode::NOT_FOUND,
            Json(json!({
                "error": format!("model '{}' not found", request.model),
            })),
        )
            .into_response()
    }
}

async fn list(State(catalog): State<Arc<ModelCatalog>>) -> Json<Value> {
    Json(json!({"object": "list", "data": &catalog.cards}))
}

async fn retrieve(State(catalog): State<Arc<ModelCatalog>>, Path(model): Path<String>) -> Response {
    if let Some(&index) = catalog.lookup.get(&model) {
        Json(catalog.cards[index].clone()).into_response()
    } else {
        (
            StatusCode::NOT_FOUND,
            Json(json!({"error": {
                "message": format!("The model `{model}` does not exist."),
                "type": "invalid_request_error",
                "param": "model",
                "code": "model_not_found",
            }})),
        )
            .into_response()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        model::{SamplingParameters, VisionCapabilities},
        scheduler::SchedulerLimits,
    };
    use std::{
        io::{Read, Write},
        net::{SocketAddr, TcpStream},
        time::Duration,
    };

    fn config() -> ModelConfig {
        ModelConfig {
            completion_token_capacity: 16,
            max_top_logprobs: 0,
            logprob_token_id_capacity: 0,
            prepared_sequence_tokens: 16384,
            contract: crate::model::PreparedContract {
                vocabulary: 1024,
                input_vocabulary: 1024,
                ..crate::model::testing::metadata()
            },
            identity: [0; 32],
            model_id: "organization/model".into(),
            limits: SchedulerLimits {
                request_slots: 4,
                max_active: 3,
                max_sequence_tokens: 8192,
                prefill_chunk_size: 512,
                pages: 64,
                snapshots: 8,
            },
            eos_token_ids: vec![2],
            sampling_ranges: Default::default(),
            sampling_defaults: SamplingParameters {
                temperature: 0.75,
                top_p: 1.,
                top_k: -1,
                ..Default::default()
            },
            max_new_tokens: 2048,
            speculative_widths: vec![],
            speculative_fixed_width: None,
            speculative_token_capacity: 512,
            decode_weight_bytes: 0,
            variants: Vec::new(),
        }
    }

    #[test]
    fn metadata_reports_effective_limits_and_prepared_modalities() {
        let mut model = config();
        let text = ModelCatalog::new(&model, &[], None).cards[0].clone();
        assert_eq!(text["max_model_len"], 8192);
        assert_eq!(text["flare"]["max_concurrency"], 3);
        assert_eq!(text["flare"]["prefill_chunk_size"], 512);
        assert_eq!(text["flare"]["vocab_size"], 1024);
        assert_eq!(text["flare"]["default_max_tokens"], 2048);
        assert_eq!(text["flare"]["thinking_token_budget"], Value::Null);
        assert_eq!(
            text["flare"]["sampling_defaults"],
            json!(model.sampling_defaults)
        );
        assert_eq!(
            text["flare"]["sampling_ranges"],
            json!(model.sampling_ranges)
        );
        assert_eq!(text["flare"]["core_parameters"], json!([]));
        model.contract.core_parameters = vec![
            crate::model::contract::CoreParameter {
                name: "gain".into(),
                default_value: -0.,
                range: Some(crate::model::contract::CoreParameterRange {
                    min: -0.,
                    max: 1.,
                }),
            },
            crate::model::contract::CoreParameter {
                name: "residual_gain".into(),
                default_value: 0.25,
                range: None,
            },
        ];
        let parameter_card = ModelCatalog::new(&model, &[], None).cards[0].clone();
        assert_eq!(
            parameter_card["flare"]["core_parameters"],
            json!([
                {"name":"gain","default":0.,"range":{"min":0.,"max":1.}},
                {"name":"residual_gain","default":0.25,"range":null},
            ])
        );
        assert_eq!(
            parameter_card["flare"]["core_parameters"][0]["default"]
                .as_f64()
                .unwrap()
                .to_bits(),
            0.0f64.to_bits()
        );
        assert_eq!(text["flare"]["input_modalities"], json!(["text"]));
        assert_eq!(text["flare"]["output_modalities"], json!(["text"]));
        assert_eq!(text["flare"]["max_images_per_prompt"], 0);
        assert_eq!(text["flare"]["max_image_tokens_per_image"], 0);
        assert_eq!(text["flare"]["max_image_pixels"], 0);
        assert_eq!(text["flare"]["max_image_bytes"], 0);
        assert_eq!(text["permission"][0]["allow_logprobs"], false);
        assert_eq!(text["permission"][0]["allow_sampling"], true);
        assert_eq!(text["permission"][0]["allow_fine_tuning"], false);
        assert!(text["created"].as_u64().unwrap() > 0);
        assert_eq!(text["permission"][0]["created"], text["created"]);

        assert_eq!(text["flare"]["max_top_logprobs"], 0);
        model.max_top_logprobs = crate::execution::MAX_TOP_LOGPROBS;
        let logprobs = ModelCatalog::new(&model, &[], None).cards[0].clone();
        assert_eq!(logprobs["permission"][0]["allow_logprobs"], true);
        assert_eq!(
            logprobs["flare"]["max_top_logprobs"],
            crate::execution::MAX_TOP_LOGPROBS
        );
        model.limits.max_sequence_tokens = 4096;
        model.contract.vision = VisionCapabilities {
            feature_slots: 4,
            max_images: 4,
            features_per_request: 256,
            patches_per_feature: 4,
            patch_capacities: vec![1024],
        };
        let vision = ModelCatalog::new(&model, &[], None).cards[0].clone();
        assert_eq!(vision["max_model_len"], 4096);
        assert_eq!(
            vision["flare"]["input_modalities"],
            json!(["text", "image"])
        );
        assert_eq!(
            vision["flare"]["max_images_per_prompt"],
            model.limits.max_sequence_tokens
        );
        assert_eq!(
            vision["flare"]["max_image_tokens_per_prompt"],
            model.limits.max_sequence_tokens
        );
        assert_eq!(vision["flare"]["image_feature_window_tokens"], 256);
        // One image fits the smaller of one graph's patches and the live feature window.
        assert_eq!(vision["flare"]["max_image_tokens_per_image"], 256);
        assert_eq!(vision["flare"]["max_image_pixels"], 64 * 1024 * 1024);
        assert_eq!(vision["flare"]["max_image_bytes"], 32 * 1024 * 1024);
    }

    #[test]
    fn discovery_uses_the_first_nonempty_alias_or_checkpoint_id() {
        for (aliases, expected) in [
            (vec![], "organization/model"),
            (vec!["", ""], "organization/model"),
            (vec!["", "alias", "alias", "other"], "alias"),
            (vec!["organization/model", "alias"], "organization/model"),
        ] {
            let aliases = aliases.into_iter().map(String::from).collect::<Vec<_>>();
            let catalog = ModelCatalog::new(&config(), &aliases, None);
            assert_eq!(catalog.cards[0]["id"], expected);
            assert_eq!(catalog.cards[0]["root"], "organization/model");
            assert!(catalog.lookup.contains_key("organization/model"));
            assert!(!catalog.lookup.contains_key(""));
            assert!(
                aliases
                    .iter()
                    .filter(|name| !name.is_empty())
                    .all(|name| catalog.lookup.contains_key(name))
            );
        }
    }

    fn get(address: SocketAddr, path: &str) -> (u16, Value) {
        request(address, "GET", path, "")
    }

    fn request(address: SocketAddr, method: &str, path: &str, body: &str) -> (u16, Value) {
        let mut stream = TcpStream::connect_timeout(&address, Duration::from_secs(5)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        write!(
            stream,
            "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        let (headers, body) = response.split_once("\r\n\r\n").unwrap();
        assert!(headers.contains("application/json"));
        let status = headers.split_whitespace().nth(1).unwrap().parse().unwrap();
        (status, serde_json::from_str(body).unwrap())
    }

    #[test]
    fn ollama_capabilities_follow_prepared_frontend_and_vision() {
        use crate::model::contract::{
            ReasoningParser, ReasoningParserKind, ToolParser, ToolParserKind,
        };
        for vision in [false, true] {
            for tools in [false, true] {
                for thinking in [false, true] {
                    let mut model = config();
                    if vision {
                        model.contract.vision = VisionCapabilities {
                            feature_slots: 4,
                            max_images: 4,
                            features_per_request: 256,
                            patches_per_feature: 4,
                            patch_capacities: vec![1024],
                        };
                    }
                    model.contract.frontend.tools = tools.then(|| ToolParser {
                        kind: ToolParserKind::QwenCoder,
                        wrapping_newlines: 0,
                        tag_separator: String::new(),
                        open: String::new(),
                        close: String::new(),
                    });
                    model.contract.frontend.reasoning = thinking.then(|| ReasoningParser {
                        kind: ReasoningParserKind::ThinkTags,
                        open: "<think>".into(),
                        close: "</think>".into(),
                        wrapping_newlines: 0,
                        terminal_markers: vec![],
                    });
                    let catalog = ModelCatalog::new(&model, &[], None);
                    let capabilities = catalog.ollama_infos[0]["capabilities"].as_array().unwrap();
                    assert!(capabilities.contains(&json!("completion")));
                    assert_eq!(capabilities.contains(&json!("vision")), vision);
                    assert_eq!(capabilities.contains(&json!("tools")), tools);
                    assert_eq!(capabilities.contains(&json!("thinking")), thinking);
                    assert_eq!(
                        capabilities.len(),
                        1 + vision as usize + tools as usize + thinking as usize
                    );
                }
            }
        }
    }

    #[test]
    fn ollama_digest_invalidates_cached_metadata() {
        let mut model = config();
        let original = ModelCatalog::new(&model, &[], None).ollama_models[0]["digest"].clone();
        assert_eq!(
            original,
            ModelCatalog::new(&model, &[], None).ollama_models[0]["digest"]
        );
        model.limits.max_sequence_tokens /= 2;
        let reduced = ModelCatalog::new(&model, &[], None).ollama_models[0]["digest"].clone();
        assert_ne!(original, reduced);
        model.identity[0] = 1;
        assert_ne!(
            reduced,
            ModelCatalog::new(&model, &[], None).ollama_models[0]["digest"]
        );
        assert_ne!(
            original,
            ModelCatalog::new(&config(), &["alias".into()], None).ollama_models[0]["digest"]
        );
    }

    #[tokio::test]
    async fn ollama_http_discovery_resolves_aliases_and_validates_requests() {
        let aliases = [
            "alias",
            "organization/model",
            "alias",
            "",
            "alias with space",
        ]
        .map(String::from);
        let router = router::<()>(&config(), &aliases, None)
            .layer(axum::extract::DefaultBodyLimit::max(1024));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let serving = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        let result = tokio::task::spawn_blocking(move || {
            let (status, tags) = get(address, "/api/tags");
            assert_eq!(status, 200);
            let models = tags["models"].as_array().unwrap();
            assert_eq!(models.len(), 1);
            let model = &models[0];
            assert_eq!(model["name"], "alias");
            assert_eq!(model["model"], "alias");
            assert_eq!(model["details"]["format"], "flare");
            for field in ["family", "parameter_size", "quantization_level"] {
                assert!(model["details"][field].is_string());
            }
            assert_eq!(model["modified_at"], "0001-01-01T00:00:00Z");
            assert_eq!(model["size"], 0);
            assert_eq!(model["digest"].as_str().unwrap().len(), 64);
            let show = |body: Value| request(address, "POST", "/api/show", &body.to_string());
            let (status, info) = show(json!({"model": "alias"}));
            assert_eq!(status, 200);
            assert_eq!(info["details"], model["details"]);
            assert_eq!(info["capabilities"], json!(["completion"]));
            assert_eq!(info["model_info"]["general.name"], "alias");
            assert_eq!(info["model_info"]["flare.context_length"], 8192);
            assert_eq!(info["model_info"]["flare.vocab_size"], 1024);
            for name in ["organization/model", "alias with space"] {
                assert_eq!(
                    show(json!({"model": name, "verbose": true})),
                    (200, info.clone())
                );
            }
            assert_eq!(get(address, "/api/tags").1, tags);
            for body in [
                json!({}),
                json!({"model": ""}),
                json!({"model": null}),
                json!({"model": 1}),
                json!({"model": "alias", "verbose": "true"}),
                json!({"model": "alias", "options": {"num_ctx": 1}}),
            ] {
                let (status, error) = show(body);
                assert_eq!(status, 400);
                assert!(error["error"].is_string());
            }
            let (status, error) = show(json!({"model": "unknown"}));
            assert_eq!(status, 404);
            assert!(error["error"].as_str().unwrap().contains("unknown"));
            assert_eq!(request(address, "POST", "/api/show", "{").0, 400);
            assert_eq!(show(json!({"model": "x".repeat(2048)})).0, 413);
        })
        .await;
        serving.abort();
        result.unwrap();
    }

    #[tokio::test]
    async fn http_discovery_and_lookup_share_cards_and_handle_repository_ids() {
        let aliases = [
            "alias",
            "organization/model",
            "alias",
            "",
            "alias with space",
        ]
        .map(String::from);
        let router = router::<()>(&config(), &aliases, Some(1536));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let serving = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        let result = tokio::task::spawn_blocking(move || {
            let (status, list) = get(address, "/v1/models");
            assert_eq!(status, 200);
            assert_eq!(list["object"], "list");
            let cards = list["data"].as_array().unwrap();
            assert_eq!(cards.len(), 1);
            let card = &cards[0];
            assert_eq!(card["id"], "alias");
            assert_eq!(card["object"], "model");
            assert_eq!(card["owned_by"], "local");
            assert_eq!(card["root"], "organization/model");
            assert_eq!(card.get("parent"), Some(&Value::Null));
            assert_eq!(card["max_model_len"], 8192);
            assert_eq!(card["flare"]["thinking_token_budget"], 1536);
            assert_eq!(card["permission"][0]["object"], "model_permission");
            for path in [
                "/v1/models/organization/model",
                "/v1/models/organization%2Fmodel",
                "/v1/models/alias",
                "/v1/models/alias%20with%20space",
            ] {
                let (status, retrieved) = get(address, path);
                assert_eq!(status, 200, "{path}");
                assert_eq!(&retrieved, card);
            }
            assert_eq!(get(address, "/v1/models").1, list);
            for path in ["/v1/models/unknown", "/v1/models/organization/model/extra"] {
                let (status, error) = get(address, path);
                assert_eq!(status, 404);
                assert_eq!(error["error"]["type"], "invalid_request_error");
                assert_eq!(error["error"]["param"], "model");
                assert_eq!(error["error"]["code"], "model_not_found");
            }
        })
        .await;
        serving.abort();
        result.unwrap();
    }

    #[tokio::test]
    async fn multi_variant_discovery_advertises_all_variants_aliases_defaults_and_strict_routing() {
        use crate::model::{
            ModelVariant,
            contract::{CoreParameter, CoreParameterRange},
        };
        use std::collections::{BTreeMap, HashSet};

        let mut model = config();
        model.model_id = "Qwen4-35B-A3B".into();
        model.decode_weight_bytes = 3_000_000_000;
        model.contract.core_parameters = vec![CoreParameter {
            name: "loop_cd_omega".into(),
            default_value: 0.0,
            range: Some(CoreParameterRange { min: 0.0, max: 1.0 }),
        }];
        model.variants = vec![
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
        ];

        let catalog = Arc::new(ModelCatalog::new(&model, &[], None));
        assert!(catalog.is_strict());
        // Resolution check: None -> variant 0, aliases -> canonical variant, unknown -> Err
        assert_eq!(catalog.resolve_for_generation(None).unwrap().model_name, "Qwen4-35B-A3B");
        assert_eq!(catalog.resolve_for_generation(None).unwrap().graph_variant_index, 0);
        let t3 = catalog.resolve_for_generation(Some("qwen4-t3")).unwrap();
        assert_eq!(t3.model_name, "Qwen4-35B-A3B-Looped-T3");
        assert_eq!(t3.graph_variant_index, 2);
        assert_eq!(t3.model_variant_index, 3);
        let t3_cd = catalog.resolve_for_generation(Some("Qwen4-35B-A3B-Looped-T3-CD")).unwrap();
        assert_eq!(t3_cd.graph_variant_index, 2);
        assert_eq!(t3_cd.model_variant_index, 4);
        assert_eq!(t3_cd.default_core_parameters.get("loop_cd_omega"), Some(&0.15));
        assert_eq!(
            catalog.resolve_for_generation(Some("does-not-exist")).unwrap_err(),
            ModelResolveError::NotFound("does-not-exist".into())
        );

        let router = router_with_catalog::<()>(catalog);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let serving = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        let result = tokio::task::spawn_blocking(move || {
            let (status, list) = get(address, "/v1/models");
            assert_eq!(status, 200);
            let cards = list["data"].as_array().unwrap();
            assert_eq!(cards.len(), 5);
            let ids: Vec<&str> = cards.iter().map(|c| c["id"].as_str().unwrap()).collect();
            assert_eq!(
                ids,
                vec![
                    "Qwen4-35B-A3B",
                    "Qwen4-35B-A3B-Looped-T2",
                    "Qwen4-35B-A3B-Looped-T2-CD",
                    "Qwen4-35B-A3B-Looped-T3",
                    "Qwen4-35B-A3B-Looped-T3-CD",
                ]
            );
            assert_eq!(cards[0]["flare"]["graph_variant"], "");
            assert_eq!(cards[3]["flare"]["graph_variant"], "t3");
            assert_eq!(cards[4]["flare"]["graph_variant"], "t3");
            assert_eq!(cards[0]["flare"]["core_parameters"][0]["default"], 0.0);
            assert!(
                (cards[2]["flare"]["core_parameters"][0]["default"].as_f64().unwrap() - 0.20).abs()
                    < 1e-6
            );
            assert!(
                (cards[4]["flare"]["core_parameters"][0]["default"].as_f64().unwrap() - 0.15).abs()
                    < 1e-6
            );
            // Alias lookup resolves to canonical card
            let (status, via_alias) = get(address, "/v1/models/qwen4-t3");
            assert_eq!(status, 200);
            assert_eq!(via_alias, cards[3]);

            // /api/tags returns 5 distinct digests so discovery clients don't collapse variants
            let (status, tags) = get(address, "/api/tags");
            assert_eq!(status, 200);
            let ollama_models = tags["models"].as_array().unwrap();
            assert_eq!(ollama_models.len(), 5);
            let digests: HashSet<&str> = ollama_models
                .iter()
                .map(|m| m["digest"].as_str().unwrap())
                .collect();
            assert_eq!(digests.len(), 5);

            // /api/show resolves alias to canonical variant
            let (status, info) = request(address, "POST", "/api/show", r#"{"model":"qwen4-t3"}"#);
            assert_eq!(status, 200);
            assert_eq!(info["model_info"]["general.name"], "Qwen4-35B-A3B-Looped-T3");
        })
        .await;
        serving.abort();
        result.unwrap();
    }

    #[tokio::test]
    async fn cartesian_overlay_expansion_custom_served_name_multi_depth_and_duplicate_rejection() {
        use crate::model::{
            ModelVariant,
            contract::{CoreParameter, CoreParameterRange},
        };
        use crate::overlay::ServedOverlay;
        use std::collections::{BTreeMap, HashSet};

        let mut model = config();
        model.model_id = "DeepSeek-V4.1-Flash-1017".into();
        model.decode_weight_bytes = 12_000_000_000;
        model.contract.core_parameters = vec![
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
        model.variants = vec![
            ModelVariant {
                model_name: "DeepSeek-V4.1-Flash-1017".into(),
                graph_variant: String::new(),
                aliases: vec!["ds41-official".into()],
                decode_weight_bytes: Some(12_000_000_000),
                default_core_parameters: BTreeMap::new(),
            },
            ModelVariant {
                model_name: "DeepSeek-V4.1-Flash-1017-Looped".into(),
                graph_variant: "loop_t3".into(),
                aliases: vec![],
                decode_weight_bytes: Some(24_000_000_000),
                default_core_parameters: BTreeMap::from([("loop_cd_omega".into(), 0.3)]),
            },
        ];
        let overlays = vec![ServedOverlay {
            name: "DeepSeek-V4.1-Flash-1017-Uncensored".into(),
            slot: 1,
            sha256: "ab".repeat(32),
        }];

        // 1. Standard 4-endpoint DS4.1 expansion.
        let catalog = Arc::new(ModelCatalog::try_new(&model, &[], &overlays, None).unwrap());
        assert!(catalog.is_strict());
        assert!(catalog.forbids_client_overlay_slot());
        assert_eq!(
            catalog.resolve_for_generation(None).unwrap_err(),
            ModelResolveError::MissingModel
        );
        assert_eq!(
            catalog.resolve_for_generation(Some("missing")).unwrap_err(),
            ModelResolveError::NotFound("missing".into())
        );

        let official = catalog
            .resolve_for_generation(Some("DeepSeek-V4.1-Flash-1017"))
            .unwrap();
        let official_looped = catalog
            .resolve_for_generation(Some("DeepSeek-V4.1-Flash-1017-Looped"))
            .unwrap();
        let uncensored = catalog
            .resolve_for_generation(Some("DeepSeek-V4.1-Flash-1017-Uncensored"))
            .unwrap();
        let uncensored_looped = catalog
            .resolve_for_generation(Some("DeepSeek-V4.1-Flash-1017-Uncensored-Looped"))
            .unwrap();

        // Batching compatibility: Official & Uncensored share graph_variant_index 0;
        // Official-Looped & Uncensored-Looped share graph_variant_index 1.
        assert_eq!(official.graph_variant_index, 0);
        assert_eq!(uncensored.graph_variant_index, 0);
        assert_eq!(official_looped.graph_variant_index, 1);
        assert_eq!(uncensored_looped.graph_variant_index, 1);
        assert_eq!(official.overlay_slot, Some(0));
        assert_eq!(official.overlay_digest, None);
        assert_eq!(official_looped.overlay_slot, Some(0));
        assert_eq!(official_looped.overlay_digest, None);
        assert_eq!(uncensored.overlay_slot, Some(1));
        assert_eq!(uncensored.overlay_digest, Some([0xAB; 32]));
        assert_eq!(uncensored_looped.overlay_slot, Some(1));
        assert_eq!(uncensored_looped.overlay_digest, Some([0xAB; 32]));
        assert!((uncensored_looped.default_core_parameters["loop_cd_omega"] - 0.3).abs() < 1e-6);

        // Discovery over HTTP: 4 cards, overlay_slot hidden, loop_cd_omega visible, 4 distinct digests.
        let router = router_with_catalog::<()>(catalog);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let serving = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        let result = tokio::task::spawn_blocking(move || {
            let (status, list) = get(address, "/v1/models");
            assert_eq!(status, 200);
            let cards = list["data"].as_array().unwrap();
            assert_eq!(cards.len(), 4);
            let ids: Vec<&str> = cards.iter().map(|c| c["id"].as_str().unwrap()).collect();
            assert_eq!(
                ids,
                vec![
                    "DeepSeek-V4.1-Flash-1017",
                    "DeepSeek-V4.1-Flash-1017-Looped",
                    "DeepSeek-V4.1-Flash-1017-Uncensored",
                    "DeepSeek-V4.1-Flash-1017-Uncensored-Looped",
                ]
            );
            for card in cards {
                let params = card["flare"]["core_parameters"].as_array().unwrap();
                assert_eq!(params.len(), 1, "overlay_slot must be hidden: {params:?}");
                assert_eq!(params[0]["name"], "loop_cd_omega");
            }
            assert_eq!(cards[2]["parent"], "DeepSeek-V4.1-Flash-1017");
            assert_eq!(cards[2]["flare"]["overlay"]["slot"], 1);
            assert_eq!(cards[3]["parent"], "DeepSeek-V4.1-Flash-1017-Looped");
            assert_eq!(cards[3]["flare"]["overlay"]["slot"], 1);
            assert!(
                (cards[3]["flare"]["core_parameters"][0]["default"].as_f64().unwrap() - 0.3).abs()
                    < 1e-6
            );

            let (status, retrieved) = get(
                address,
                "/v1/models/DeepSeek-V4.1-Flash-1017-Uncensored-Looped",
            );
            assert_eq!(status, 200);
            assert_eq!(retrieved, cards[3]);

            let (status, tags) = get(address, "/api/tags");
            assert_eq!(status, 200);
            let models = tags["models"].as_array().unwrap();
            assert_eq!(models.len(), 4);
            let digests: HashSet<&str> = models
                .iter()
                .map(|m| m["digest"].as_str().unwrap())
                .collect();
            assert_eq!(digests.len(), 4);

            let (status, show) = request(
                address,
                "POST",
                "/api/show",
                r#"{"model":"DeepSeek-V4.1-Flash-1017-Uncensored-Looped"}"#,
            );
            assert_eq!(status, 200);
            assert_eq!(
                show["model_info"]["general.name"],
                "DeepSeek-V4.1-Flash-1017-Uncensored-Looped"
            );
            assert_eq!(
                show["details"]["parent_model"],
                "DeepSeek-V4.1-Flash-1017-Looped"
            );
        })
        .await;
        serving.abort();
        result.unwrap();

        // 2. Custom --served-model-name rewrites V_base and B+suffix variants, leaves non-prefixed intact.
        let mut custom_model = model.clone();
        custom_model.variants.push(ModelVariant {
            model_name: "special-thinker".into(),
            graph_variant: "loop_t2".into(),
            aliases: vec![],
            decode_weight_bytes: None,
            default_core_parameters: BTreeMap::new(),
        });
        let custom_overlays = vec![ServedOverlay {
            name: "ds41-unc".into(),
            slot: 1,
            sha256: "cd".repeat(32),
        }];
        let custom_cat = ModelCatalog::try_new(
            &custom_model,
            &["ds41-custom".into()],
            &custom_overlays,
            None,
        )
        .unwrap();
        let custom_ids: Vec<&str> = custom_cat
            .cards
            .iter()
            .map(|c| c["id"].as_str().unwrap())
            .collect();
        assert_eq!(
            custom_ids,
            vec![
                "ds41-custom",
                "ds41-custom-Looped",
                "special-thinker",
                "ds41-unc",
                "ds41-unc-Looped",
                "ds41-unc-special-thinker",
            ]
        );

        // 3. Multi-depth (--expose-all-loop-variants: 5 variants x 2 overlays = 15 unique endpoints).
        let mut multi_depth = model.clone();
        multi_depth.variants = vec![
            ModelVariant {
                model_name: "DeepSeek-V4.1-Flash-1017".into(),
                graph_variant: String::new(),
                aliases: vec![],
                decode_weight_bytes: None,
                default_core_parameters: BTreeMap::new(),
            },
            ModelVariant {
                model_name: "DeepSeek-V4.1-Flash-1017-Looped-T2".into(),
                graph_variant: "loop_t2".into(),
                aliases: vec![],
                decode_weight_bytes: None,
                default_core_parameters: BTreeMap::new(),
            },
            ModelVariant {
                model_name: "DeepSeek-V4.1-Flash-1017-Looped-T2-CD".into(),
                graph_variant: "loop_t2".into(),
                aliases: vec![],
                decode_weight_bytes: None,
                default_core_parameters: BTreeMap::from([("loop_cd_omega".into(), 0.2)]),
            },
            ModelVariant {
                model_name: "DeepSeek-V4.1-Flash-1017-Looped-T3".into(),
                graph_variant: "loop_t3".into(),
                aliases: vec![],
                decode_weight_bytes: None,
                default_core_parameters: BTreeMap::new(),
            },
            ModelVariant {
                model_name: "DeepSeek-V4.1-Flash-1017-Looped-T3-CD".into(),
                graph_variant: "loop_t3".into(),
                aliases: vec![],
                decode_weight_bytes: None,
                default_core_parameters: BTreeMap::from([("loop_cd_omega".into(), 0.3)]),
            },
        ];
        let two_overlays = vec![
            ServedOverlay {
                name: "DS41-Uncensored".into(),
                slot: 1,
                sha256: "11".repeat(32),
            },
            ServedOverlay {
                name: "DS41-Warmind".into(),
                slot: 2,
                sha256: "22".repeat(32),
            },
        ];
        let depth_cat = ModelCatalog::try_new(&multi_depth, &[], &two_overlays, None).unwrap();
        assert_eq!(depth_cat.cards.len(), 15);
        assert!(
            depth_cat
                .resolve_for_generation(Some("DS41-Warmind-Looped-T3-CD"))
                .is_ok()
        );
        let depth_digests: HashSet<&str> = depth_cat
            .ollama_models
            .iter()
            .map(|m| m["digest"].as_str().unwrap())
            .collect();
        assert_eq!(depth_digests.len(), 15);

        // 4. Duplicate model names rejected cleanly at startup validation.
        let mut bad_cfg = crate::server::ServerConfig::default();
        bad_cfg.overlays = vec![
            ServedOverlay {
                name: "ds41-dup".into(),
                slot: 1,
                sha256: "11".repeat(32),
            },
            ServedOverlay {
                name: "ds41-dup-Looped".into(),
                slot: 2,
                sha256: "22".repeat(32),
            },
        ];
        assert!(
            bad_cfg.validate_overlays(&model).is_err(),
            "Cartesian collision ds41-dup + -Looped == ds41-dup-Looped must be rejected"
        );
        bad_cfg.overlays = vec![ServedOverlay {
            name: "DeepSeek-V4.1-Flash-1017-Looped".into(),
            slot: 1,
            sha256: "11".repeat(32),
        }];
        assert!(
            bad_cfg.validate_overlays(&model).is_err(),
            "overlay colliding with base variant name must be rejected"
        );
    }

    #[tokio::test]
    async fn legacy_single_model_core_exposes_overlays_and_hides_overlay_slot() {
        let mut model = config();
        model.contract.core_parameters = vec![
            crate::model::contract::CoreParameter {
                name: crate::overlay::OVERLAY_SLOT_PARAMETER.into(),
                default_value: 0.0,
                range: Some(crate::model::contract::CoreParameterRange { min: 0.0, max: 4.0 }),
            },
            crate::model::contract::CoreParameter {
                name: "gain".into(),
                default_value: 0.5,
                range: None,
            },
        ];
        let overlays = vec![
            crate::overlay::ServedOverlay {
                name: "ds41-ablit".into(),
                slot: 1,
                sha256: "11".repeat(32),
            },
            crate::overlay::ServedOverlay {
                name: "ds41-warmind".into(),
                slot: 2,
                sha256: "22".repeat(32),
            },
        ];
        let aliases = vec!["ds41-stock".into()];
        let catalog = Arc::new(ModelCatalog::try_new(&model, &aliases, &overlays, None).unwrap());
        let router = router_with_catalog::<()>(catalog);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let serving = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        let result = tokio::task::spawn_blocking(move || {
            let (status, list) = get(address, "/v1/models");
            assert_eq!(status, 200);
            let cards = list["data"].as_array().unwrap();
            assert_eq!(cards.len(), 3);
            assert_eq!(cards[0]["id"], "ds41-stock");
            assert_eq!(cards[0]["parent"], Value::Null);
            assert_eq!(
                cards[0]["flare"]["core_parameters"],
                json!([{"name":"gain","default":0.5,"range":null}])
            );
            assert_eq!(cards[1]["id"], "ds41-ablit");
            assert_eq!(cards[1]["parent"], "ds41-stock");
            assert_eq!(cards[1]["flare"]["overlay"]["slot"], 1);
            assert_eq!(cards[2]["id"], "ds41-warmind");
            assert_eq!(cards[2]["parent"], "ds41-stock");
            assert_eq!(cards[2]["flare"]["overlay"]["slot"], 2);
        })
        .await;
        serving.abort();
        result.unwrap();
    }
}
