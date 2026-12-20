/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Model discovery uses the same effective configuration as request admission.

use crate::model::{CoreCapabilities, CoreParameters, Modality, ModelConfig, PreparedContract};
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

/// Server-side model alias binding a publicly advertised model name to a locked
/// set of core parameters (such as `steering_scale=0.0` vs `steering_scale=1.0`).
#[derive(Clone, Debug, PartialEq)]
pub struct ModelAlias {
    pub name: String,
    pub core_parameters: CoreParameters,
}

impl ModelAlias {
    /// Format this alias back into its canonical `--model-alias` CLI specification.
    pub fn to_cli_spec(&self) -> String {
        let params: Vec<String> = self
            .core_parameters
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        format!("{}={}", self.name, params.join(","))
    }
}

/// Parse a `--model-alias <ALIAS>=<key=val[,key2=val2,...]>` specification.
pub fn parse_model_alias(spec: &str) -> std::result::Result<ModelAlias, String> {
    let (name, rest) = spec.split_once('=').ok_or_else(|| {
        format!("invalid --model-alias {spec:?}: expected ALIAS=key=value[,key=value...]")
    })?;
    if name.trim().is_empty() {
        return Err("model alias name must not be empty".into());
    }
    if rest.trim().is_empty() {
        return Err(format!(
            "model alias {name:?} requires at least one key=value core parameter"
        ));
    }
    let mut core_parameters = CoreParameters::new();
    for entry in rest.split(',') {
        let entry = entry.trim();
        let (key, raw_val) = entry.split_once('=').ok_or_else(|| {
            format!("invalid core parameter {entry:?} in --model-alias {name:?}: expected key=value")
        })?;
        let key = key.trim();
        let raw_val = raw_val.trim();
        if key.is_empty() {
            return Err(format!(
                "core parameter name must not be empty in --model-alias {name:?}"
            ));
        }
        if core_parameters.contains_key(key) {
            return Err(format!(
                "duplicate core parameter {key:?} in --model-alias {name:?}"
            ));
        }
        let wide = raw_val.parse::<f64>().map_err(|_| {
            format!(
                "core parameter {key:?} value {raw_val:?} in --model-alias {name:?} must be a finite FP32 number"
            )
        })?;
        let narrowed = crate::model::contract::narrow_core_parameter(wide).ok_or_else(|| {
            format!(
                "core parameter {key:?} value {raw_val:?} in --model-alias {name:?} is outside the finite FP32 range"
            )
        })?;
        core_parameters.insert(key.to_owned(), narrowed);
    }
    Ok(ModelAlias {
        name: name.to_owned(),
        core_parameters,
    })
}

/// Validate model aliases against declared `core_parameters` before GPU load (used by CLI preflight).
pub fn validate_model_aliases_against_declarations(
    declared: &[crate::model::contract::CoreParameter],
    aliases: &[ModelAlias],
) -> crate::Result<()> {
    if aliases.is_empty() {
        return Ok(());
    }
    let mut seen = HashSet::with_capacity(aliases.len());
    for alias in aliases {
        if alias.name.trim().is_empty() {
            return Err("model alias name must not be empty".into());
        }
        if !seen.insert(alias.name.as_str()) {
            return Err(format!("duplicate model alias {:?}", alias.name).into());
        }
        if alias.core_parameters.is_empty() {
            return Err(format!(
                "model alias {:?} requires at least one locked core parameter",
                alias.name
            )
            .into());
        }
        for (key, &value) in &alias.core_parameters {
            let Some(decl) = declared.iter().find(|p| p.name == *key) else {
                return Err(format!(
                    "model alias {:?} references core parameter {key:?} not declared by this model core",
                    alias.name
                )
                .into());
            };
            let canonical = crate::model::contract::canonical_core_parameter(value);
            if !decl.validate_value(canonical) {
                return Err(format!(
                    "model alias {:?} sets core parameter {key:?} to {value}, outside the core's declared range",
                    alias.name
                )
                .into());
            }
        }
    }
    Ok(())
}

/// Validate configured model aliases against the loaded core's declared `core_parameters`
/// contract and resolve each alias to its full canonical parameter map.
pub(super) fn validate_and_resolve_aliases(
    contract: &PreparedContract,
    aliases: &[ModelAlias],
) -> crate::Result<Vec<ModelAlias>> {
    validate_model_aliases_against_declarations(&contract.core_parameters, aliases)?;
    let mut resolved = Vec::with_capacity(aliases.len());
    for alias in aliases {
        let full_parameters = contract.resolve_core_parameters(&alias.core_parameters)?;
        resolved.push(ModelAlias {
            name: alias.name.clone(),
            core_parameters: full_parameters,
        });
    }
    Ok(resolved)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum AliasRejection {
    /// Client supplied `core_parameters` while server-side locked aliases are active.
    CoreParametersLocked,
    /// Client omitted `model` (or provided a non-string/empty value) while aliases are active.
    MissingModel,
    /// Client requested an unknown `model` while aliases are active.
    UnknownModel(String),
}

impl AliasRejection {
    pub(super) fn into_http_parts(
        self,
        protocol: super::protocol::Protocol,
    ) -> (StatusCode, Value) {
        match self {
            Self::CoreParametersLocked => (
                StatusCode::BAD_REQUEST,
                protocol.error(
                    StatusCode::BAD_REQUEST,
                    "core_parameters cannot be supplied when model aliases are configured",
                ),
            ),
            Self::MissingModel => (
                StatusCode::BAD_REQUEST,
                protocol.error(
                    StatusCode::BAD_REQUEST,
                    "model is required when model aliases are configured",
                ),
            ),
            Self::UnknownModel(model) => {
                if protocol == super::protocol::Protocol::Messages {
                    (
                        StatusCode::NOT_FOUND,
                        protocol.error(
                            StatusCode::NOT_FOUND,
                            format!("The model `{model}` does not exist."),
                        ),
                    )
                } else {
                    (StatusCode::NOT_FOUND, model_not_found_body(&model))
                }
            }
        }
    }
}

/// Runtime lookup table mapping configured model alias names to locked core parameters.
#[derive(Clone, Debug, Default)]
pub(super) struct AliasBindings {
    aliases: Vec<ModelAlias>,
    by_name: HashMap<String, usize>,
}

impl AliasBindings {
    pub(super) fn from_resolved(aliases: Vec<ModelAlias>) -> Self {
        let mut by_name = HashMap::with_capacity(aliases.len());
        for (idx, alias) in aliases.iter().enumerate() {
            by_name.insert(alias.name.clone(), idx);
        }
        Self { aliases, by_name }
    }

    pub(super) fn is_configured(&self) -> bool {
        !self.aliases.is_empty()
    }

    pub(super) fn aliases(&self) -> &[ModelAlias] {
        &self.aliases
    }

    /// Resolve a generation request's `model` field against configured aliases.
    ///
    /// When no aliases are configured, returns `Ok((default_response_model, None))`
    /// without altering request `core_parameters`.
    /// When aliases are configured, unconditionally rejects any client-supplied
    /// `core_parameters` key (`HTTP 400`), requires a known configured alias name,
    /// and returns that alias's name together with its locked `CoreParameters`.
    pub(super) fn resolve_request(
        &self,
        requested_model: Option<&str>,
        client_supplied_core_parameters: bool,
        default_response_model: &str,
    ) -> std::result::Result<(String, Option<CoreParameters>), AliasRejection> {
        if self.aliases.is_empty() {
            return Ok((default_response_model.to_owned(), None));
        }
        if client_supplied_core_parameters {
            return Err(AliasRejection::CoreParametersLocked);
        }
        let Some(model) = requested_model.filter(|m| !m.is_empty()) else {
            return Err(AliasRejection::MissingModel);
        };
        let Some(&idx) = self.by_name.get(model) else {
            return Err(AliasRejection::UnknownModel(model.to_owned()));
        };
        let alias = &self.aliases[idx];
        Ok((alias.name.clone(), Some(alias.core_parameters.clone())))
    }
}

struct ModelEntry {
    card: Value,
    model_info: Value,
    ollama_model: Value,
    ollama_info: Value,
}

pub(super) struct ModelCatalog {
    entries: Vec<ModelEntry>,
    by_name: HashMap<String, usize>,
}

pub(super) fn response_name<'a>(model: &'a ModelConfig, served_names: &'a [String]) -> &'a str {
    served_names
        .iter()
        .find(|name| !name.is_empty())
        .map(String::as_str)
        .unwrap_or(&model.model_id)
}

pub(super) fn model_names(model: &ModelConfig, served_names: &[String]) -> Vec<String> {
    std::iter::once(&model.model_id)
        .chain(served_names)
        .filter(|name| !name.is_empty())
        .cloned()
        .collect()
}

impl ModelCatalog {
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn new(
        model: &ModelConfig,
        capabilities: &CoreCapabilities,
        served_names: &[String],
        thinking_token_budget: Option<u32>,
    ) -> Self {
        Self::new_with_aliases(model, capabilities, served_names, &[], thinking_token_budget)
    }

    pub(super) fn new_with_aliases(
        model: &ModelConfig,
        capabilities: &CoreCapabilities,
        served_names: &[String],
        model_aliases: &[ModelAlias],
        thinking_token_budget: Option<u32>,
    ) -> Self {
        // The timestamp describes this serving instance, not the source checkpoint.
        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        if model_aliases.is_empty() {
            let id = response_name(model, served_names);
            let entry = Self::build_entry(
                model,
                capabilities,
                id,
                None,
                thinking_token_budget,
                created,
            );
            let mut by_name = HashMap::new();
            for name in model_names(model, served_names) {
                by_name.insert(name, 0);
            }
            return Self {
                entries: vec![entry],
                by_name,
            };
        }

        let mut entries = Vec::with_capacity(model_aliases.len());
        let mut by_name = HashMap::with_capacity(model_aliases.len());
        for (idx, alias) in model_aliases.iter().enumerate() {
            let entry = Self::build_entry(
                model,
                capabilities,
                &alias.name,
                Some(&alias.core_parameters),
                thinking_token_budget,
                created,
            );
            by_name.insert(alias.name.clone(), idx);
            entries.push(entry);
        }
        Self { entries, by_name }
    }

    fn build_entry(
        model: &ModelConfig,
        capabilities: &CoreCapabilities,
        id: &str,
        locked_core_parameters: Option<&CoreParameters>,
        thinking_token_budget: Option<u32>,
        created: u64,
    ) -> ModelEntry {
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
        let core_parameters: Vec<_> = model
            .contract
            .core_parameters
            .iter()
            .map(|parameter| {
                if let Some(locked) = locked_core_parameters {
                    let value = crate::model::contract::canonical_core_parameter(
                        locked
                            .get(&parameter.name)
                            .copied()
                            .unwrap_or(parameter.default_value),
                    );
                    json!({
                        "name": &parameter.name,
                        "default": value,
                        "range": crate::model::contract::CoreParameterRange {
                            min: value,
                            max: value,
                        },
                        "locked": true,
                    })
                } else {
                    let range = parameter.range.map(|range| {
                        crate::model::contract::CoreParameterRange {
                            min: crate::model::contract::canonical_core_parameter(range.min),
                            max: crate::model::contract::canonical_core_parameter(range.max),
                        }
                    });
                    json!({
                        "name": &parameter.name,
                        "default": crate::model::contract::canonical_core_parameter(parameter.default_value),
                        "range": range,
                    })
                }
            })
            .collect();
        let produces_text = capabilities.produces(Modality::Text);
        let produces_image = capabilities.produces(Modality::Image);
        let produces_video = capabilities.serves_video();
        let accepts_image = capabilities.accepts(Modality::Image);
        let vocab_size = if produces_text {
            model.contract.vocabulary
        } else {
            model.contract.input_vocabulary
        };
        let mut flare = serde_json::Map::new();
        flare.insert("vocab_size".into(), json!(vocab_size));
        flare.insert("max_concurrency".into(), json!(model.limits.max_active));
        flare.insert("core_parameters".into(), json!(core_parameters));
        if produces_text {
            flare.insert("max_top_logprobs".into(), json!(model.max_top_logprobs));
            flare.insert(
                "prefill_chunk_size".into(),
                json!(model.limits.prefill_chunk_size),
            );
            flare.insert("default_max_tokens".into(), json!(model.max_new_tokens));
            flare.insert("sampling_defaults".into(), json!(model.sampling_defaults));
            flare.insert(
                "thinking_token_budget".into(),
                json!(thinking_token_budget),
            );
            flare.insert("sampling_ranges".into(), json!(model.sampling_ranges));
        }
        if accepts_image || produces_text {
            flare.insert(
                "max_images_per_prompt".into(),
                json!(limits.map_or(0, |l| l.max_images)),
            );
            flare.insert(
                "max_image_tokens_per_prompt".into(),
                json!(limits.map_or(0, |l| l.max_image_tokens_per_prompt())),
            );
            flare.insert(
                "image_feature_window_tokens".into(),
                json!(model.contract.vision.features_per_request),
            );
            flare.insert(
                "max_image_tokens_per_image".into(),
                json!(limits.map_or(0, |l| l.max_image_tokens_per_image())),
            );
            flare.insert(
                "max_image_pixels".into(),
                json!(limits.map_or(0, |l| l.max_input_pixels)),
            );
            flare.insert(
                "max_image_bytes".into(),
                json!(limits.map_or(0, |l| l.max_encoded_bytes)),
            );
        }
        if produces_image {
            let resolutions: Vec<String> = capabilities
                .image_outputs
                .iter()
                .map(|variant| format!("{}x{}", variant.width, variant.height))
                .collect();
            let default_resolution = capabilities
                .default_image_output()
                .map(|variant| format!("{}x{}", variant.width, variant.height))
                .unwrap_or_default();
            flare.insert("resolutions".into(), json!(resolutions));
            flare.insert("default_resolution".into(), json!(default_resolution));
            flare.insert("image_editing".into(), json!(capabilities.image_editing));
        }
        if produces_video {
            let video_variants: Vec<Value> = capabilities
                .video_outputs
                .iter()
                .map(|variant| {
                    json!({
                        "size": format!("{}x{}", variant.width, variant.height),
                        "width": variant.width,
                        "height": variant.height,
                        "frames": variant.frames,
                        "fps": variant.fps,
                        "seconds": super::videos::format_video_seconds(variant.frames, variant.fps),
                        "has_audio": variant.audio.is_some(),
                        "default": variant.default_variant,
                    })
                })
                .collect();
            let default_variant = capabilities.default_video_output();
            let default_video_size = default_variant
                .map(|variant| format!("{}x{}", variant.width, variant.height))
                .unwrap_or_default();
            let default_video_seconds = default_variant
                .map(|variant| super::videos::format_video_seconds(variant.frames, variant.fps))
                .unwrap_or_default();
            flare.insert("video_variants".into(), json!(video_variants));
            flare.insert("default_video_size".into(), json!(default_video_size));
            flare.insert("default_video_seconds".into(), json!(default_video_seconds));
            flare.insert("video_i2v".into(), json!(capabilities.image_editing));
        }
        if let Some(bounds) = capabilities.iteration_bounds {
            flare.insert(
                "steps".into(),
                json!({
                    "default": bounds.default_steps,
                    "min": bounds.min_steps,
                    "max": bounds.max_steps,
                }),
            );
        }
        let input_modalities: Vec<&str> = capabilities
            .input_modalities
            .iter()
            .map(|modality| modality.as_str())
            .collect();
        let output_modalities: Vec<&str> = capabilities
            .output_modalities
            .iter()
            .map(|modality| modality.as_str())
            .collect();
        let architecture = json!({
            "modality": format!("{}->{}", input_modalities.join("+"), output_modalities.join("+")),
            "input_modalities": &input_modalities,
            "output_modalities": &output_modalities,
        });
        flare.insert("input_modalities".into(), json!(&input_modalities));
        flare.insert("output_modalities".into(), json!(&output_modalities));
        let flare_metadata = Value::Object(flare);
        // Match vLLM's ModelCard / ModelPermission wire fields while
        // advertising only features supported by this server.
        let card = json!({
            "id": id,
            "object": "model",
            "created": created,
            "owned_by": "local",
            "root": model.model_id,
            "parent": null,
            "max_model_len": model.limits.max_sequence_tokens,
            "architecture": architecture,
            "permission": [{
                "id": format!("modelperm-{created}-0"),
                "object": "model_permission",
                "created": created,
                "allow_create_engine": false,
                "allow_sampling": produces_text,
                "allow_logprobs": capabilities.logprobs && model.max_top_logprobs != 0,
                "allow_search_indices": false,
                "allow_view": true,
                "allow_fine_tuning": false,
                "organization": "*",
                "group": null,
                "is_blocking": false,
            }],
            "flare": flare_metadata,
        });
        let mode = if produces_text {
            "chat"
        } else if produces_image {
            "image_generation"
        } else if produces_video {
            "video_generation"
        } else if capabilities.serves_audio_speech() {
            "audio_speech"
        } else {
            "chat"
        };
        let mut supported_endpoints = Vec::new();
        if produces_text {
            supported_endpoints.extend([
                "/v1/chat/completions",
                "/v1/responses",
                "/v1/messages",
                "/v1/completions",
            ]);
        }
        if produces_image {
            supported_endpoints.push("/v1/images/generations");
            if capabilities.image_editing {
                supported_endpoints.push("/v1/images/edits");
            }
        }
        if produces_video {
            supported_endpoints.push("/v1/videos");
        }
        if capabilities.serves_audio_speech() {
            supported_endpoints.push("/v1/audio/speech");
            supported_endpoints.push("/v1/audio/voices");
        }
        let mut info_fields = serde_json::Map::new();
        info_fields.insert("mode".into(), json!(mode));
        info_fields.insert("supported_endpoints".into(), json!(supported_endpoints));
        info_fields.insert("supports_vision".into(), json!(accepts_image));
        info_fields.insert(
            "max_input_tokens".into(),
            json!(model.limits.max_sequence_tokens),
        );
        if produces_image {
            let resolutions: Vec<String> = capabilities
                .image_outputs
                .iter()
                .map(|variant| format!("{}x{}", variant.width, variant.height))
                .collect();
            let default_resolution = capabilities
                .default_image_output()
                .map(|variant| format!("{}x{}", variant.width, variant.height))
                .unwrap_or_default();
            info_fields.insert("supported_sizes".into(), json!(resolutions));
            info_fields.insert("default_size".into(), json!(default_resolution));
        }
        if produces_video {
            let mut sizes = Vec::new();
            for variant in &capabilities.video_outputs {
                let label = format!("{}x{}", variant.width, variant.height);
                if !sizes.contains(&label) {
                    sizes.push(label);
                }
            }
            let default_video_size = capabilities
                .default_video_output()
                .map(|variant| format!("{}x{}", variant.width, variant.height))
                .unwrap_or_default();
            info_fields.insert("supported_video_sizes".into(), json!(sizes));
            info_fields.insert("default_video_size".into(), json!(default_video_size));
        }
        let model_info = json!({
            "model_name": id,
            "model_info": Value::Object(info_fields),
        });
        let mut ollama_capabilities = Vec::new();
        if produces_text {
            ollama_capabilities.push("completion");
        }
        if accepts_image {
            ollama_capabilities.push("vision");
        }
        if model.contract.frontend.tools.is_some() {
            ollama_capabilities.push("tools");
        }
        if model.contract.frontend.reasoning.is_some() {
            ollama_capabilities.push("thinking");
        }
        if produces_image {
            ollama_capabilities.push("image_generation");
        }
        if produces_video {
            ollama_capabilities.push("video_generation");
        }
        if capabilities.serves_audio_speech() {
            ollama_capabilities.push("audio_speech");
        }
        let details = json!({
            "parent_model": "",
            "format": "flare",
            "family": "",
            "families": [],
            "parameter_size": "",
            "quantization_level": "",
        });
        let ollama_info = json!({
            "details": details,
            "capabilities": ollama_capabilities,
            "model_info": {
                "general.name": id,
                "flare.context_length": model.limits.max_sequence_tokens,
                "flare.vocab_size": vocab_size,
            },
        });
        // Discovery clients cache /api/show by digest, including across server restarts.
        let mut digest = Sha256::new();
        digest.update(model.identity);
        if let Some(locked) = locked_core_parameters {
            for (k, v) in locked {
                digest.update((k.len() as u64).to_le_bytes());
                digest.update(k.as_bytes());
                digest.update(
                    crate::model::contract::canonical_core_parameter(*v)
                        .to_bits()
                        .to_le_bytes(),
                );
            }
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
        ModelEntry {
            card,
            model_info,
            ollama_model,
            ollama_info,
        }
    }

    pub(super) fn accepts(&self, name: &str) -> bool {
        self.by_name.contains_key(name)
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
        .route("/v1/model/info", get(model_info))
        .route("/model/info", get(model_info))
        .route("/api/tags", get(ollama_list))
        .route("/api/show", post(ollama_show))
        .with_state(catalog)
}

#[cfg(test)]
pub(super) fn router<S>(
    model: &ModelConfig,
    capabilities: &CoreCapabilities,
    served_names: &[String],
    thinking_token_budget: Option<u32>,
) -> Router<S>
where
    S: Clone + Send + Sync + 'static,
{
    router_with_catalog(Arc::new(ModelCatalog::new(
        model,
        capabilities,
        served_names,
        thinking_token_budget,
    )))
}

#[cfg(test)]
pub(super) fn router_with_aliases<S>(
    model: &ModelConfig,
    capabilities: &CoreCapabilities,
    served_names: &[String],
    model_aliases: &[ModelAlias],
    thinking_token_budget: Option<u32>,
) -> Router<S>
where
    S: Clone + Send + Sync + 'static,
{
    router_with_catalog(Arc::new(ModelCatalog::new_with_aliases(
        model,
        capabilities,
        served_names,
        model_aliases,
        thinking_token_budget,
    )))
}

async fn ollama_list(State(catalog): State<Arc<ModelCatalog>>) -> Json<Value> {
    let models: Vec<&Value> = catalog.entries.iter().map(|e| &e.ollama_model).collect();
    Json(json!({"models": models}))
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
    if let Some(&idx) = catalog.by_name.get(&request.model) {
        Json(catalog.entries[idx].ollama_info.clone()).into_response()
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
    let data: Vec<&Value> = catalog.entries.iter().map(|e| &e.card).collect();
    Json(json!({"object": "list", "data": data}))
}

async fn model_info(State(catalog): State<Arc<ModelCatalog>>) -> Json<Value> {
    let data: Vec<&Value> = catalog.entries.iter().map(|e| &e.model_info).collect();
    Json(json!({"data": data}))
}

pub(super) fn model_not_found_body(model: &str) -> Value {
    json!({"error": {
        "message": format!("The model `{model}` does not exist."),
        "type": "invalid_request_error",
        "param": "model",
        "code": "model_not_found",
    }})
}

async fn retrieve(State(catalog): State<Arc<ModelCatalog>>, Path(model): Path<String>) -> Response {
    if let Some(&idx) = catalog.by_name.get(&model) {
        Json(catalog.entries[idx].card.clone()).into_response()
    } else {
        (StatusCode::NOT_FOUND, Json(model_not_found_body(&model))).into_response()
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
            device_pages: None,
        }
    }

    fn capabilities_for(model: &ModelConfig) -> CoreCapabilities {
        let manifest = crate::model::testing::manifest(model);
        CoreCapabilities::from_contract(&model.contract, &manifest).unwrap()
    }

    #[test]
    fn metadata_reports_effective_limits_and_prepared_modalities() {
        let mut model = config();
        let text = ModelCatalog::new(&model, &capabilities_for(&model), &[], None).entries[0]
            .card
            .clone();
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
        let parameter_card =
            ModelCatalog::new(&model, &capabilities_for(&model), &[], None).entries[0]
                .card
                .clone();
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
        assert_eq!(
            text["architecture"],
            json!({
                "modality": "text->text",
                "input_modalities": ["text"],
                "output_modalities": ["text"],
            })
        );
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
        let logprobs = ModelCatalog::new(&model, &capabilities_for(&model), &[], None).entries[0]
            .card
            .clone();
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
            patch_features: 0,
        };
        let vision = ModelCatalog::new(&model, &capabilities_for(&model), &[], None).entries[0]
            .card
            .clone();
        assert_eq!(vision["max_model_len"], 4096);
        assert_eq!(
            vision["flare"]["input_modalities"],
            json!(["text", "image"])
        );
        assert_eq!(
            vision["architecture"],
            json!({
                "modality": "text+image->text",
                "input_modalities": ["text", "image"],
                "output_modalities": ["text"],
            })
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
            let model = config();
            let catalog = ModelCatalog::new(&model, &capabilities_for(&model), &aliases, None);
            assert_eq!(catalog.entries[0].card["id"], expected);
            assert_eq!(catalog.entries[0].card["root"], "organization/model");
            assert!(catalog.by_name.contains_key("organization/model"));
            assert!(!catalog.by_name.contains_key(""));
            assert!(
                aliases
                    .iter()
                    .filter(|name| !name.is_empty())
                    .all(|name| catalog.by_name.contains_key(name))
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
                            patch_features: 0,
                        };
                    }
                    model.contract.frontend.tools = tools.then(|| ToolParser {
                        kind: ToolParserKind::QwenCoder,
                        wrapping_newlines: 0,
                        tag_separator: String::new(),
                        open: String::new(),
                        close: String::new(),
                        args_marker: String::new(),
                        call_id_marker: String::new(),
                    });
                    model.contract.frontend.reasoning = thinking.then(|| ReasoningParser {
                        kind: ReasoningParserKind::ThinkTags,
                        open: "<think>".into(),
                        close: "</think>".into(),
                        wrapping_newlines: 0,
                        terminal_markers: vec![],
                    });
                    let catalog = ModelCatalog::new(&model, &capabilities_for(&model), &[], None);
                    let capabilities =
                        catalog.entries[0].ollama_info["capabilities"].as_array().unwrap();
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
        let caps = capabilities_for(&model);
        let original = ModelCatalog::new(&model, &caps, &[], None).entries[0].ollama_model
            ["digest"]
            .clone();
        assert_eq!(
            original,
            ModelCatalog::new(&model, &caps, &[], None).entries[0].ollama_model["digest"]
        );
        model.limits.max_sequence_tokens /= 2;
        let reduced = ModelCatalog::new(&model, &caps, &[], None).entries[0].ollama_model["digest"]
            .clone();
        assert_ne!(original, reduced);
        model.identity[0] = 1;
        assert_ne!(
            reduced,
            ModelCatalog::new(&model, &caps, &[], None).entries[0].ollama_model["digest"]
        );
        let fresh = config();
        assert_ne!(
            original,
            ModelCatalog::new(&fresh, &capabilities_for(&fresh), &["alias".into()], None)
                .entries[0]
                .ollama_model["digest"]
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
        let model = config();
        let router = router::<()>(&model, &capabilities_for(&model), &aliases, None)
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
        let model = config();
        let router = router::<()>(&model, &capabilities_for(&model), &aliases, Some(1536));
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
            let (status, info) = get(address, "/v1/model/info");
            assert_eq!(status, 200);
            assert_eq!(info["data"][0]["model_name"], "alias");
            assert_eq!(info["data"][0]["model_info"]["mode"], "chat");
            assert_eq!(
                info["data"][0]["model_info"]["supported_endpoints"],
                json!([
                    "/v1/chat/completions",
                    "/v1/responses",
                    "/v1/messages",
                    "/v1/completions"
                ])
            );
            assert_eq!(info["data"][0]["model_info"]["supports_vision"], false);
            assert_eq!(info["data"][0]["model_info"]["max_input_tokens"], 8192);
            assert_eq!(get(address, "/model/info"), (200, info));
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

    #[test]
    fn video_catalog_advertises_video_variants_endpoints_and_i2v() {
        let model = config();
        let caps = CoreCapabilities {
            input_modalities: vec![Modality::Text, Modality::Image],
            output_modalities: vec![Modality::Video, Modality::Audio],
            logprobs: false,
            prompt_logprobs: false,
            image_editing: true,
            preview_images: false,
            image_outputs: vec![],
            audio_outputs: vec![],
            speech: None,
            video_outputs: vec![crate::model::VideoOutputVariant {
                graph_name: "decode_720p".into(),
                graph_index: 2,
                buffer: "video_out".into(),
                kind: crate::model::contract::OutputKind::VideoNv12U8,
                width: 1280,
                height: 720,
                frames: 121,
                fps: 24,
                patch_tokens: 4096,
                default_variant: true,
                audio: Some(crate::model::AudioOutputSpec {
                    buffer: "audio_out".into(),
                    sample_rate: 24_000,
                    channels: 2,
                    samples_per_channel: 121_000,
                }),
            }],
            iteration_bounds: Some(crate::model::contract::IterationBounds {
                default_steps: 20,
                min_steps: 4,
                max_steps: 50,
            }),
        };
        let catalog = ModelCatalog::new(&model, &caps, &[], None);
        assert_eq!(
            catalog.entries[0].model_info["model_info"]["mode"],
            "video_generation"
        );
        assert_eq!(
            catalog.entries[0].model_info["model_info"]["supported_endpoints"],
            json!(["/v1/videos"])
        );
        assert_eq!(
            catalog.entries[0].model_info["model_info"]["supported_video_sizes"],
            json!(["1280x720"])
        );
        assert_eq!(
            catalog.entries[0].model_info["model_info"]["default_video_size"],
            "1280x720"
        );
        assert_eq!(
            catalog.entries[0].ollama_info["capabilities"],
            json!(["vision", "video_generation"])
        );
        assert_eq!(
            catalog.entries[0].card["flare"]["default_video_size"],
            "1280x720"
        );
        assert_eq!(
            catalog.entries[0].card["flare"]["default_video_seconds"],
            "5.04"
        );
        assert_eq!(catalog.entries[0].card["flare"]["video_i2v"], true);
        assert_eq!(
            catalog.entries[0].card["flare"]["video_variants"][0],
            json!({
                "size": "1280x720",
                "width": 1280,
                "height": 720,
                "frames": 121,
                "fps": 24,
                "seconds": "5.04",
                "has_audio": true,
                "default": true,
            })
        );

        // Unimplemented VIDEO_RGB_U8 (Modality::Video with empty video_outputs) must not
        // advertise video_generation mode or /v1/videos.
        let mut rgb_only_caps = caps;
        rgb_only_caps.video_outputs.clear();
        let rgb_catalog = ModelCatalog::new(&model, &rgb_only_caps, &[], None);
        assert_ne!(
            rgb_catalog.entries[0].model_info["model_info"]["mode"],
            "video_generation"
        );
        assert_eq!(
            rgb_catalog.entries[0].model_info["model_info"]["supported_endpoints"],
            json!([])
        );
        assert!(!rgb_catalog.entries[0].ollama_info["capabilities"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "video_generation"));
    }

    #[test]
    fn parse_model_alias_validates_syntax_and_fp32_bounds() {
        let stock = parse_model_alias("DeepSeek-V4.1-Flash-1214=steering_scale=-0.0").unwrap();
        assert_eq!(stock.name, "DeepSeek-V4.1-Flash-1214");
        assert_eq!(stock.core_parameters["steering_scale"].to_bits(), 0.0f32.to_bits());
        assert_eq!(stock.to_cli_spec(), "DeepSeek-V4.1-Flash-1214=steering_scale=0");

        let multi = parse_model_alias("org/model-v2=alpha=0.5,beta=1.0").unwrap();
        assert_eq!(multi.name, "org/model-v2");
        assert_eq!(multi.core_parameters["alpha"], 0.5);
        assert_eq!(multi.core_parameters["beta"], 1.0);
        assert_eq!(multi.to_cli_spec(), "org/model-v2=alpha=0.5,beta=1");

        for bad in [
            "",
            "no-equals",
            "=steering_scale=0.0",
            "   =steering_scale=0.0",
            "alias=",
            "alias=   ",
            "alias=steering_scale",
            "alias==1.0",
            "alias=steering_scale=nan",
            "alias=steering_scale=inf",
            "alias=steering_scale=1e300",
            "alias=steering_scale=1e-100",
            "alias=a=0.0,a=1.0",
        ] {
            assert!(parse_model_alias(bad).is_err(), "expected rejection for {bad:?}");
        }
    }

    #[test]
    fn validate_and_resolve_aliases_enforces_contract_and_locks_parameters() {
        let mut model = config();
        model.contract.core_parameters = vec![
            crate::model::contract::CoreParameter {
                name: "steering_scale".into(),
                default_value: 0.0,
                range: Some(crate::model::contract::CoreParameterRange { min: 0.0, max: 1.0 }),
            },
            crate::model::contract::CoreParameter {
                name: "aux_gain".into(),
                default_value: 0.25,
                range: None,
            },
        ];

        let raw = vec![
            parse_model_alias("DeepSeek-V4.1-Flash-1214=steering_scale=0.0").unwrap(),
            parse_model_alias("DeepSeek-V4.1-Flash-1214-Uncensored=steering_scale=1.0").unwrap(),
        ];
        let resolved = validate_and_resolve_aliases(&model.contract, &raw).unwrap();
        assert_eq!(resolved.len(), 2);
        assert_eq!(resolved[0].core_parameters["steering_scale"], 0.0);
        assert_eq!(resolved[0].core_parameters["aux_gain"], 0.25);
        assert_eq!(resolved[1].core_parameters["steering_scale"], 1.0);
        assert_eq!(resolved[1].core_parameters["aux_gain"], 0.25);

        let bindings = AliasBindings::from_resolved(resolved);
        assert!(bindings.is_configured());
        assert_eq!(
            bindings.resolve_request(Some("DeepSeek-V4.1-Flash-1214"), false, "fallback"),
            Ok((
                "DeepSeek-V4.1-Flash-1214".into(),
                Some(bindings.aliases()[0].core_parameters.clone()),
            ))
        );
        assert_eq!(
            bindings.resolve_request(
                Some("DeepSeek-V4.1-Flash-1214-Uncensored"),
                false,
                "fallback"
            ),
            Ok((
                "DeepSeek-V4.1-Flash-1214-Uncensored".into(),
                Some(bindings.aliases()[1].core_parameters.clone()),
            ))
        );
        assert_eq!(
            bindings.resolve_request(Some("DeepSeek-V4.1-Flash-1214"), true, "fallback"),
            Err(AliasRejection::CoreParametersLocked)
        );
        assert_eq!(
            bindings.resolve_request(None, false, "fallback"),
            Err(AliasRejection::MissingModel)
        );
        assert_eq!(
            bindings.resolve_request(Some("organization/model"), false, "fallback"),
            Err(AliasRejection::UnknownModel("organization/model".into()))
        );

        let unconfigured = AliasBindings::default();
        assert!(!unconfigured.is_configured());
        assert_eq!(
            unconfigured.resolve_request(Some("anything"), true, "default-name"),
            Ok(("default-name".into(), None))
        );

        assert!(
            validate_and_resolve_aliases(
                &model.contract,
                &[parse_model_alias("bad=undeclared=1.0").unwrap()]
            )
            .is_err()
        );
        assert!(
            validate_and_resolve_aliases(
                &model.contract,
                &[parse_model_alias("bad=steering_scale=1.5").unwrap()]
            )
            .is_err()
        );
        assert!(
            validate_and_resolve_aliases(
                &model.contract,
                &[
                    parse_model_alias("dup=steering_scale=0.0").unwrap(),
                    parse_model_alias("dup=steering_scale=1.0").unwrap(),
                ]
            )
            .is_err()
        );
    }

    #[tokio::test]
    async fn http_discovery_exposes_every_configured_model_alias_and_locked_parameters() {
        let mut model = config();
        model.contract.core_parameters = vec![crate::model::contract::CoreParameter {
            name: "steering_scale".into(),
            default_value: 0.0,
            range: Some(crate::model::contract::CoreParameterRange { min: 0.0, max: 1.0 }),
        }];
        let aliases = validate_and_resolve_aliases(
            &model.contract,
            &[
                parse_model_alias("DeepSeek-V4.1-Flash-1214=steering_scale=0.0").unwrap(),
                parse_model_alias("DeepSeek-V4.1-Flash-1214-Uncensored=steering_scale=1.0")
                    .unwrap(),
            ],
        )
        .unwrap();
        let router = router_with_aliases::<()>(&model, &capabilities_for(&model), &[], &aliases, None);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let serving = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        let result = tokio::task::spawn_blocking(move || {
            let (status, list) = get(address, "/v1/models");
            assert_eq!(status, 200);
            let cards = list["data"].as_array().unwrap();
            assert_eq!(cards.len(), 2);
            assert_eq!(cards[0]["id"], "DeepSeek-V4.1-Flash-1214");
            assert_eq!(cards[0]["root"], "organization/model");
            assert_eq!(
                cards[0]["flare"]["core_parameters"],
                json!([{"name":"steering_scale","default":0.0,"range":{"min":0.0,"max":0.0},"locked":true}])
            );
            assert_eq!(cards[1]["id"], "DeepSeek-V4.1-Flash-1214-Uncensored");
            assert_eq!(cards[1]["root"], "organization/model");
            assert_eq!(
                cards[1]["flare"]["core_parameters"],
                json!([{"name":"steering_scale","default":1.0,"range":{"min":1.0,"max":1.0},"locked":true}])
            );

            let (s0, c0) = get(address, "/v1/models/DeepSeek-V4.1-Flash-1214");
            assert_eq!(s0, 200);
            assert_eq!(c0, cards[0]);
            let (s1, c1) = get(address, "/v1/models/DeepSeek-V4.1-Flash-1214-Uncensored");
            assert_eq!(s1, 200);
            assert_eq!(c1, cards[1]);
            let (s_raw, err_raw) = get(address, "/v1/models/organization/model");
            assert_eq!(s_raw, 404);
            assert_eq!(err_raw["error"]["code"], "model_not_found");

            let (s_info, info) = get(address, "/v1/model/info");
            assert_eq!(s_info, 200);
            let infos = info["data"].as_array().unwrap();
            assert_eq!(infos.len(), 2);
            assert_eq!(infos[0]["model_name"], "DeepSeek-V4.1-Flash-1214");
            assert_eq!(infos[1]["model_name"], "DeepSeek-V4.1-Flash-1214-Uncensored");

            let (s_tags, tags) = get(address, "/api/tags");
            assert_eq!(s_tags, 200);
            let ollama_models = tags["models"].as_array().unwrap();
            assert_eq!(ollama_models.len(), 2);
            assert_eq!(ollama_models[0]["name"], "DeepSeek-V4.1-Flash-1214");
            assert_eq!(ollama_models[1]["name"], "DeepSeek-V4.1-Flash-1214-Uncensored");
            assert_ne!(ollama_models[0]["digest"], ollama_models[1]["digest"]);
        })
        .await;
        serving.abort();
        result.unwrap();
    }
}
