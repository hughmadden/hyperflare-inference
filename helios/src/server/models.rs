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
    collections::HashMap,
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
}

pub(super) struct ModelCatalog {
    variants: Vec<ServedVariant>,
    cards: Vec<Value>,
    lookup: HashMap<String, usize>,
    ollama_models: Vec<Value>,
    ollama_infos: Vec<Value>,
    strict_routing: bool,
}

pub(super) fn response_name<'a>(model: &'a ModelConfig, served_names: &'a [String]) -> &'a str {
    if let Some(first) = model.variants.first() {
        return first.model_name.as_str();
    }
    served_names
        .iter()
        .find(|name| !name.is_empty())
        .map(String::as_str)
        .unwrap_or(&model.model_id)
}

impl ModelCatalog {
    pub(super) fn new(
        model: &ModelConfig,
        served_names: &[String],
        thinking_token_budget: Option<u32>,
    ) -> Self {
        // The timestamp describes this serving instance, not the source checkpoint.
        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let strict_routing = !model.variants.is_empty();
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
        let details = json!({
            "parent_model": "",
            "format": "flare",
            "family": "",
            "families": [],
            "parameter_size": "",
            "quantization_level": "",
        });
        let mut variants = Vec::new();
        let mut lookup = HashMap::new();
        if strict_routing {
            for (index, variant) in model.variants.iter().enumerate() {
                let graph_variant_index = model
                    .graph_variant_index(&variant.graph_variant)
                    .unwrap_or(0);
                let served = ServedVariant {
                    model_variant_index: index,
                    model_name: variant.model_name.clone(),
                    graph_variant: variant.graph_variant.clone(),
                    graph_variant_index,
                    default_core_parameters: variant.default_core_parameters.clone(),
                    decode_weight_bytes: model.variant_decode_weight_bytes(index),
                };
                lookup.insert(served.model_name.clone(), index);
                for alias in &variant.aliases {
                    if !alias.is_empty() {
                        lookup.entry(alias.clone()).or_insert(index);
                    }
                }
                variants.push(served);
            }
            if !model.model_id.is_empty() {
                lookup.entry(model.model_id.clone()).or_insert(0);
            }
            for name in served_names.iter().filter(|name| !name.is_empty()) {
                lookup.entry(name.clone()).or_insert(0);
            }
        } else {
            let id = response_name(model, served_names).to_owned();
            variants.push(ServedVariant {
                model_variant_index: 0,
                model_name: id,
                graph_variant: String::new(),
                graph_variant_index: 0,
                default_core_parameters: Default::default(),
                decode_weight_bytes: model.decode_weight_bytes,
            });
            for name in std::iter::once(&model.model_id)
                .chain(served_names)
                .filter(|name| !name.is_empty())
            {
                lookup.insert(name.clone(), 0);
            }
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
            if strict_routing {
                let obj = flare.as_object_mut().unwrap();
                obj.insert("graph_variant".into(), json!(variant.graph_variant));
                if variant.decode_weight_bytes > 0 {
                    obj.insert(
                        "decode_weight_bytes".into(),
                        json!(variant.decode_weight_bytes),
                    );
                }
            }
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
            if strict_routing {
                digest.update(b"\0variant:");
                digest.update(variant.graph_variant.as_bytes());
                for (k, v) in &variant.default_core_parameters {
                    digest.update(b"\0param:");
                    digest.update(k.as_bytes());
                    digest.update(b"=");
                    digest.update(
                        crate::model::contract::canonical_core_parameter(*v).to_le_bytes(),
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
            cards.push(card);
            ollama_models.push(ollama_model);
            ollama_infos.push(ollama_info);
        }
        Self {
            variants,
            cards,
            lookup,
            ollama_models,
            ollama_infos,
            strict_routing,
        }
    }

    pub(super) fn is_strict(&self) -> bool {
        self.strict_routing
    }

    pub(super) fn resolve_for_generation(
        &self,
        requested: Option<&str>,
    ) -> std::result::Result<&ServedVariant, String> {
        if !self.strict_routing {
            return Ok(&self.variants[0]);
        }
        match requested {
            None => Ok(&self.variants[0]),
            Some(name) => self
                .lookup
                .get(name)
                .map(|&index| &self.variants[index])
                .ok_or_else(|| name.to_owned()),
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
            "does-not-exist"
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
}
