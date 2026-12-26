/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Model discovery uses the same effective configuration as request admission.

use crate::model::{CoreCapabilities, CoreParameters, Modality, ModelConfig, PreparedContract};
use axum::{
    Json, RequestExt, Router,
    extract::{Path, Request, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    sync::{Arc, RwLock},
    time::{SystemTime, UNIX_EPOCH},
};

/// Server-side model alias binding a publicly advertised model name to locked core
/// parameters, optionally with fail-closed per-alias allowlisted discrete overrides.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelAlias {
    pub name: String,
    /// Locked core parameter values (full resolved map after [`validate_and_resolve_aliases`]).
    pub core_parameters: CoreParameters,
    /// Core parameter names explicitly locked by configuration; these can never be overridden.
    pub locked_keys: BTreeSet<String>,
    /// Per-parameter discrete allowlist accepted from clients; keys are disjoint from locked keys.
    pub allowed_core_parameters: BTreeMap<String, Vec<f32>>,
}

impl ModelAlias {
    /// Format this alias back into its canonical `--model-alias` CLI specification.
    pub fn to_cli_spec(&self) -> String {
        let legacy_locked = self.locked_keys.is_empty()
            && self.allowed_core_parameters.is_empty()
            && !self.core_parameters.is_empty();
        let params: Vec<String> = self
            .core_parameters
            .iter()
            .filter(|(key, _)| legacy_locked || self.locked_keys.contains(*key))
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        let mut spec = format!("{}={}", self.name, params.join(","));
        if !self.allowed_core_parameters.is_empty() {
            let allowed: Vec<String> = self
                .allowed_core_parameters
                .iter()
                .map(|(key, values)| {
                    let values = values
                        .iter()
                        .map(|value| crate::model::contract::canonical_core_parameter(*value).to_string())
                        .collect::<Vec<_>>()
                        .join("|");
                    format!("{key}={values}")
                })
                .collect();
            spec.push_str(";allow:");
            spec.push_str(&allowed.join(","));
        }
        spec
    }
}

/// Parse a `--model-alias` specification:
/// `ALIAS=KEY=VAL[,...]` (fail-closed locked alias) or
/// `ALIAS=KEY=VAL[,...];allow:PARAM=V1|V2[,...]` (hybrid per-parameter allowlist).
pub fn parse_model_alias(spec: &str) -> std::result::Result<ModelAlias, String> {
    let (binding, allow_spec) = match spec.split_once(";allow:") {
        Some((binding, allow)) => (binding, Some(allow)),
        None => (spec, None),
    };
    let (name, rest) = binding.split_once('=').ok_or_else(|| {
        format!("invalid --model-alias {spec:?}: expected ALIAS=key=value[,key=value...]")
    })?;
    if name.trim().is_empty() {
        return Err("model alias name must not be empty".into());
    }
    let mut core_parameters = CoreParameters::new();
    if !rest.trim().is_empty() {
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
            core_parameters.insert(key.to_owned(), parse_alias_f32(raw_val, key, name)?);
        }
    } else if allow_spec.is_none() {
        return Err(format!(
            "model alias {name:?} requires at least one key=value core parameter"
        ));
    }
    let mut allowed_core_parameters = BTreeMap::new();
    if let Some(allow_spec) = allow_spec {
        if allow_spec.trim().is_empty() {
            return Err(format!(
                "model alias {name:?} has empty allowlist after ;allow:"
            ));
        }
        for entry in allow_spec.split(',') {
            let entry = entry.trim();
            let (key, raw_values) = entry.split_once('=').ok_or_else(|| {
                format!(
                    "invalid allowlist entry {entry:?} in --model-alias {name:?}: expected PARAM=V1|V2"
                )
            })?;
            let key = key.trim();
            if key.is_empty() {
                return Err(format!(
                    "allowlisted core parameter name must not be empty in --model-alias {name:?}"
                ));
            }
            if core_parameters.contains_key(key) {
                return Err(format!(
                    "core parameter {key:?} cannot be both locked and allowlisted in --model-alias {name:?}"
                ));
            }
            if allowed_core_parameters.contains_key(key) {
                return Err(format!(
                    "duplicate allowlisted core parameter {key:?} in --model-alias {name:?}"
                ));
            }
            let mut values = Vec::new();
            for raw_value in raw_values.split('|') {
                let raw_value = raw_value.trim();
                if raw_value.is_empty() {
                    return Err(format!(
                        "empty allowed value for core parameter {key:?} in --model-alias {name:?}"
                    ));
                }
                let value = parse_alias_f32(raw_value, key, name)?;
                if values.iter().any(|existing: &f32| existing.to_bits() == value.to_bits()) {
                    return Err(format!(
                        "duplicate allowed value {raw_value:?} for core parameter {key:?} in --model-alias {name:?}"
                    ));
                }
                values.push(value);
            }
            allowed_core_parameters.insert(key.to_owned(), values);
        }
    }
    if core_parameters.is_empty() && allowed_core_parameters.is_empty() {
        return Err(format!(
            "model alias {name:?} requires at least one locked or allowlisted core parameter"
        ));
    }
    let locked_keys = core_parameters.keys().cloned().collect();
    Ok(ModelAlias {
        name: name.to_owned(),
        core_parameters,
        locked_keys,
        allowed_core_parameters,
    })
}

fn parse_alias_f32(raw: &str, key: &str, alias: &str) -> std::result::Result<f32, String> {
    let wide = raw.parse::<f64>().map_err(|_| {
        format!(
            "core parameter {key:?} value {raw:?} in --model-alias {alias:?} must be a finite FP32 number"
        )
    })?;
    crate::model::contract::narrow_core_parameter(wide).ok_or_else(|| {
        format!(
            "core parameter {key:?} value {raw:?} in --model-alias {alias:?} is outside the finite FP32 range"
        )
    })
}

/// Parse a client `core_parameters` JSON value without resolving defaults.
pub(super) fn parse_client_core_parameters(
    value: &Value,
) -> std::result::Result<CoreParameters, String> {
    if value.is_null() {
        return Ok(CoreParameters::new());
    }
    let object = value
        .as_object()
        .ok_or_else(|| "core_parameters must be a JSON object".to_owned())?;
    let mut parameters = CoreParameters::new();
    for (key, value) in object {
        if key.is_empty() {
            return Err("core_parameters names must be nonempty".into());
        }
        let wide = value
            .as_f64()
            .ok_or_else(|| format!("core_parameters.{key} must be a finite FP32 number"))?;
        let narrowed = crate::model::contract::narrow_core_parameter(wide)
            .ok_or_else(|| format!("core_parameters.{key} is outside the finite FP32 range"))?;
        parameters.insert(key.clone(), narrowed);
    }
    Ok(parameters)
}

fn alias_locked_keys(alias: &ModelAlias) -> BTreeSet<String> {
    if !alias.locked_keys.is_empty() {
        return alias.locked_keys.clone();
    }
    if alias.allowed_core_parameters.is_empty() && !alias.core_parameters.is_empty() {
        return alias.core_parameters.keys().cloned().collect();
    }
    BTreeSet::new()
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
        let locked_keys = alias_locked_keys(alias);
        if locked_keys.is_empty() && alias.allowed_core_parameters.is_empty() {
            return Err(format!(
                "model alias {:?} requires at least one locked or allowlisted core parameter",
                alias.name
            )
            .into());
        }
        for key in &locked_keys {
            let Some(&value) = alias.core_parameters.get(key) else {
                return Err(format!(
                    "model alias {:?} declares locked core parameter {key:?} without a value",
                    alias.name
                )
                .into());
            };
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
        if alias.locked_keys.is_empty()
            && alias.allowed_core_parameters.is_empty()
            && !alias.core_parameters.is_empty()
        {
            // Legacy manually constructed locked alias: all core_parameters entries are locked.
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
        for (key, values) in &alias.allowed_core_parameters {
            if locked_keys.contains(key) {
                return Err(format!(
                    "model alias {:?} lists locked core parameter {key:?} in its allowlist",
                    alias.name
                )
                .into());
            }
            let Some(decl) = declared.iter().find(|p| p.name == *key) else {
                return Err(format!(
                    "model alias {:?} allowlists core parameter {key:?} not declared by this model core",
                    alias.name
                )
                .into());
            };
            if values.is_empty() {
                return Err(format!(
                    "model alias {:?} allowlists core parameter {key:?} without values",
                    alias.name
                )
                .into());
            }
            let mut seen_values = BTreeSet::new();
            for &value in values {
                let canonical = crate::model::contract::canonical_core_parameter(value);
                if !decl.validate_value(canonical) {
                    return Err(format!(
                        "model alias {:?} allowlists core parameter {key:?} value {value}, outside the core's declared range",
                        alias.name
                    )
                    .into());
                }
                if !seen_values.insert(canonical.to_bits()) {
                    return Err(format!(
                        "model alias {:?} allowlists duplicate value {value} for core parameter {key:?}",
                        alias.name
                    )
                    .into());
                }
            }
        }
    }
    Ok(())
}

/// Validate configured model aliases against the loaded core's declared `core_parameters`
/// contract and resolve each alias to its full canonical parameter baseline.
pub(super) fn validate_and_resolve_aliases(
    contract: &PreparedContract,
    aliases: &[ModelAlias],
) -> crate::Result<Vec<ModelAlias>> {
    validate_model_aliases_against_declarations(&contract.core_parameters, aliases)?;
    let mut resolved = Vec::with_capacity(aliases.len());
    for alias in aliases {
        let locked_keys = alias_locked_keys(alias);
        let mut explicit_locked = CoreParameters::new();
        for key in &locked_keys {
            let Some(&value) = alias.core_parameters.get(key) else {
                return Err(format!(
                    "model alias {:?} declares locked core parameter {key:?} without a value",
                    alias.name
                )
                .into());
            };
            explicit_locked.insert(key.clone(), value);
        }
        let full_parameters = contract.resolve_core_parameters(&explicit_locked)?;
        resolved.push(ModelAlias {
            name: alias.name.clone(),
            core_parameters: full_parameters,
            locked_keys,
            allowed_core_parameters: alias.allowed_core_parameters.clone(),
        });
    }
    Ok(resolved)
}

#[derive(Clone, Debug, PartialEq)]
pub(super) enum AliasRejection {
    /// Client supplied `core_parameters` while a locked-only alias is active.
    CoreParametersLocked,
    /// Client supplied a locked parameter on a hybrid alias.
    LockedCoreParameter(String),
    /// Client supplied a core parameter outside the alias's allowlist.
    CoreParameterNotAllowed(String),
    /// Client supplied a value outside an allowlisted parameter's discrete value set.
    CoreParameterValueNotAllowed { key: String, value: f32 },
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
                    "core_parameters cannot be supplied when locked model aliases are configured",
                ),
            ),
            Self::LockedCoreParameter(key) => (
                StatusCode::BAD_REQUEST,
                protocol.error(
                    StatusCode::BAD_REQUEST,
                    format!("core_parameters.{key} is locked by the selected model alias"),
                ),
            ),
            Self::CoreParameterNotAllowed(key) => (
                StatusCode::BAD_REQUEST,
                protocol.error(
                    StatusCode::BAD_REQUEST,
                    format!("core_parameters.{key} is not allowed by the selected model alias allowlist"),
                ),
            ),
            Self::CoreParameterValueNotAllowed { key, value } => (
                StatusCode::BAD_REQUEST,
                protocol.error(
                    StatusCode::BAD_REQUEST,
                    format!(
                        "core_parameters.{key} value {value} is not in the selected model alias allowlist"
                    ),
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

/// Runtime lookup table mapping configured model alias names to locked/allowlisted core parameters.
#[derive(Clone, Debug, Default)]
pub(super) struct AliasBindings {
    aliases: Vec<ModelAlias>,
    by_name: HashMap<String, usize>,
    /// True when static `--model-alias` entries were configured at startup, requiring every
    /// request to name an alias. When false, dynamic overlay aliases may still be advertised
    /// alongside the default base model without rejecting base-model requests.
    strict_aliases: bool,
    /// Dynamic overlay alias names that were previously published and later deleted. Requests
    /// naming a retired alias fail closed with `UnknownModel` (404) instead of silently falling
    /// back to the base model.
    retired_aliases: HashSet<String>,
}

/// Lab overlay core parameters that a loopback `admin_authorized` caller may merge onto a
/// locked `--model-alias` (e.g. `DeepSeek-V4.1-Flash-1214-Uncensored`), while non-admin
/// public callers remain strictly locked (`403`/`400`).
const ADMIN_ALIAS_OVERLAY_MERGE_PARAMETERS: &[&str] = &[
    "steer_profile",
    "router_profile",
    "span_lora_slot",
    "span_lora_scale",
    "lora_slot",
    "lora_scale",
];

impl AliasBindings {
    #[cfg(test)]
    pub(super) fn from_resolved(aliases: Vec<ModelAlias>) -> Self {
        let strict_aliases = !aliases.is_empty();
        Self::from_resolved_with_mode(aliases, strict_aliases, HashSet::new())
    }

    pub(super) fn from_resolved_with_mode(
        aliases: Vec<ModelAlias>,
        strict_aliases: bool,
        retired_aliases: HashSet<String>,
    ) -> Self {
        let mut by_name = HashMap::with_capacity(aliases.len());
        for (idx, alias) in aliases.iter().enumerate() {
            by_name.insert(alias.name.clone(), idx);
        }
        Self {
            aliases,
            by_name,
            strict_aliases,
            retired_aliases,
        }
    }

    pub(super) fn is_configured(&self) -> bool {
        self.strict_aliases
    }

    pub(super) fn aliases(&self) -> &[ModelAlias] {
        &self.aliases
    }

    /// Resolve a generation request's `model` field against configured aliases.
    ///
    /// Without configured static aliases, base-model requests return the default response model
    /// and leave client `core_parameters` untouched, while requests naming a dynamically published
    /// overlay alias resolve against that alias and requests naming a retired dynamic alias fail
    /// closed with `UnknownModel`. Locked-only aliases reject every client-supplied
    /// `core_parameters` value. Hybrid aliases validate every supplied key against the alias's
    /// allowlist and enforce exact canonical membership in each parameter's discrete value set;
    /// omitted allowlisted keys fall back to the alias's resolved default baseline.
    #[cfg(test)]
    pub(super) fn resolve_request(
        &self,
        requested_model: Option<&str>,
        client_supplied_core_parameters: bool,
        client_core_parameters: &CoreParameters,
        default_response_model: &str,
    ) -> std::result::Result<(String, Option<CoreParameters>), AliasRejection> {
        self.resolve_request_with_admin(
            requested_model,
            client_supplied_core_parameters,
            client_core_parameters,
            default_response_model,
            false,
        )
    }

    pub(super) fn resolve_request_with_admin(
        &self,
        requested_model: Option<&str>,
        client_supplied_core_parameters: bool,
        client_core_parameters: &CoreParameters,
        default_response_model: &str,
        admin_authorized: bool,
    ) -> std::result::Result<(String, Option<CoreParameters>), AliasRejection> {
        if self.aliases.is_empty() && !self.strict_aliases && self.retired_aliases.is_empty() {
            return Ok((default_response_model.to_owned(), None));
        }
        let requested = requested_model.filter(|m| !m.is_empty());
        let Some(model) = requested else {
            if self.strict_aliases {
                return Err(AliasRejection::MissingModel);
            }
            return Ok((default_response_model.to_owned(), None));
        };
        let Some(&idx) = self.by_name.get(model) else {
            if self.strict_aliases || self.retired_aliases.contains(model) {
                return Err(AliasRejection::UnknownModel(model.to_owned()));
            }
            return Ok((default_response_model.to_owned(), None));
        };
        let alias = &self.aliases[idx];
        if alias.allowed_core_parameters.is_empty() {
            if client_supplied_core_parameters {
                if !admin_authorized {
                    return Err(AliasRejection::CoreParametersLocked);
                }
                let mut resolved = alias.core_parameters.clone();
                for (key, &value) in client_core_parameters {
                    let canonical = crate::model::contract::canonical_core_parameter(value);
                    if !ADMIN_ALIAS_OVERLAY_MERGE_PARAMETERS.contains(&key.as_str()) {
                        let matches_locked = canonical.is_finite()
                            && alias.core_parameters.get(key).is_some_and(|locked_val| {
                                crate::model::contract::canonical_core_parameter(*locked_val)
                                    .to_bits()
                                    == canonical.to_bits()
                            });
                        if !matches_locked {
                            return Err(AliasRejection::LockedCoreParameter(key.clone()));
                        }
                        continue;
                    }
                    if !canonical.is_finite() {
                        return Err(AliasRejection::CoreParameterValueNotAllowed {
                            key: key.clone(),
                            value,
                        });
                    }
                    resolved.insert(key.clone(), canonical);
                }
                return Ok((alias.name.clone(), Some(resolved)));
            }
            return Ok((alias.name.clone(), Some(alias.core_parameters.clone())));
        }
        let mut resolved = alias.core_parameters.clone();
        if client_supplied_core_parameters {
            let locked = alias_locked_keys(alias);
            for (key, &value) in client_core_parameters {
                if admin_authorized && ADMIN_ALIAS_OVERLAY_MERGE_PARAMETERS.contains(&key.as_str()) {
                    let canonical = crate::model::contract::canonical_core_parameter(value);
                    if !canonical.is_finite() {
                        return Err(AliasRejection::CoreParameterValueNotAllowed {
                            key: key.clone(),
                            value,
                        });
                    }
                    resolved.insert(key.clone(), canonical);
                    continue;
                }
                if locked.contains(key) {
                    return Err(AliasRejection::LockedCoreParameter(key.clone()));
                }
                let Some(allowed) = alias.allowed_core_parameters.get(key) else {
                    return Err(AliasRejection::CoreParameterNotAllowed(key.clone()));
                };
                let canonical = crate::model::contract::canonical_core_parameter(value);
                let value_bits = canonical.to_bits();
                if !canonical.is_finite()
                    || !allowed.iter().any(|allowed_value| {
                        crate::model::contract::canonical_core_parameter(*allowed_value).to_bits()
                            == value_bits
                    })
                {
                    return Err(AliasRejection::CoreParameterValueNotAllowed {
                        key: key.clone(),
                        value,
                    });
                }
                resolved.insert(key.clone(), canonical);
            }
        }
        Ok((alias.name.clone(), Some(resolved)))
    }
}

/// Thread-safe dynamically updatable model alias registry and `/v1/models` catalog state.
///
/// Static `--model-alias` entries stay immutable; overlay admin mutations atomically publish,
/// update, or retire dynamic overlay aliases and rebuild the cached [`ModelCatalog`] snapshot
/// without restarting the server or blocking active generation streams.
pub(super) struct ModelAliases {
    model: ModelConfig,
    capabilities: Arc<CoreCapabilities>,
    served_names: Vec<String>,
    thinking_token_budget: Option<u32>,
    base_aliases: Vec<ModelAlias>,
    dynamic_aliases: Vec<ModelAlias>,
    retired_dynamic_aliases: HashSet<String>,
    bindings: AliasBindings,
    catalog: Arc<ModelCatalog>,
    tokenizer_names: Arc<[String]>,
}

impl ModelAliases {
    pub(super) fn new(
        model: ModelConfig,
        capabilities: Arc<CoreCapabilities>,
        served_names: Vec<String>,
        resolved_base_aliases: Vec<ModelAlias>,
        thinking_token_budget: Option<u32>,
    ) -> Self {
        let mut state = Self {
            model,
            capabilities,
            served_names,
            thinking_token_budget,
            base_aliases: resolved_base_aliases,
            dynamic_aliases: Vec::new(),
            retired_dynamic_aliases: HashSet::new(),
            bindings: AliasBindings::default(),
            catalog: Arc::new(ModelCatalog {
                entries: Vec::new(),
                by_name: HashMap::new(),
            }),
            tokenizer_names: Arc::from(Vec::<String>::new()),
        };
        state.rebuild();
        state
    }

    #[cfg(test)]
    pub(super) fn empty_for_test(
        model: &ModelConfig,
        capabilities: Arc<CoreCapabilities>,
        served_names: &[String],
    ) -> Arc<RwLock<Self>> {
        Arc::new(RwLock::new(Self::new(
            model.clone(),
            capabilities,
            served_names.to_vec(),
            Vec::new(),
            None,
        )))
    }

    fn rebuild(&mut self) {
        let strict = !self.base_aliases.is_empty();
        let mut all_aliases =
            Vec::with_capacity(self.base_aliases.len() + self.dynamic_aliases.len());
        all_aliases.extend(self.base_aliases.iter().cloned());
        all_aliases.extend(self.dynamic_aliases.iter().cloned());
        self.bindings = AliasBindings::from_resolved_with_mode(
            all_aliases.clone(),
            strict,
            self.retired_dynamic_aliases.clone(),
        );
        self.catalog = Arc::new(ModelCatalog::new_with_alias_mode(
            &self.model,
            &self.capabilities,
            &self.served_names,
            &all_aliases,
            strict,
            self.thinking_token_budget,
        ));
        let mut tok_names: Vec<String> = if strict {
            all_aliases.iter().map(|a| a.name.clone()).collect()
        } else {
            let mut names = model_names(&self.model, &self.served_names);
            for alias in &all_aliases {
                if !names.contains(&alias.name) {
                    names.push(alias.name.clone());
                }
            }
            names
        };
        tok_names.shrink_to_fit();
        self.tokenizer_names = Arc::from(tok_names);
    }

    pub(super) fn sync_served_names(&mut self, served_names: &[String]) {
        if self.served_names != served_names {
            self.served_names = served_names.to_vec();
            self.rebuild();
        }
    }

    pub(super) fn is_configured(&self) -> bool {
        self.bindings.is_configured()
    }

    pub(super) fn aliases(&self) -> &[ModelAlias] {
        self.bindings.aliases()
    }

    /// Returns the name of the first static `--model-alias` configured at startup that locks
    /// `lora_slot` or `span_lora_slot` to `slot`, preventing `DELETE /admin/loras/{name}` from
    /// unloading a slot pinned by a static alias (returning `409 Conflict`).
    pub(super) fn static_alias_locking_lora_slot(&self, slot: usize) -> Option<&str> {
        let target = i32::try_from(slot).ok()?;
        for alias in &self.base_aliases {
            let legacy_locked = alias.locked_keys.is_empty()
                && alias.allowed_core_parameters.is_empty()
                && !alias.core_parameters.is_empty();
            for key in ["lora_slot", "span_lora_slot"] {
                if !(legacy_locked || alias.locked_keys.contains(key)) {
                    continue;
                }
                if let Some(&value) = alias.core_parameters.get(key)
                    && value.is_finite()
                    && value >= 0.0
                    && (value - value.round()).abs() <= 1e-6
                    && value.round() as i32 == target
                {
                    return Some(alias.name.as_str());
                }
            }
        }
        None
    }

    pub(super) fn catalog(&self) -> Arc<ModelCatalog> {
        Arc::clone(&self.catalog)
    }

    pub(super) fn tokenizer_names(&self) -> Arc<[String]> {
        Arc::clone(&self.tokenizer_names)
    }

    pub(super) fn resolve_request(
        &self,
        requested_model: Option<&str>,
        client_supplied_core_parameters: bool,
        client_core_parameters: &CoreParameters,
        default_response_model: &str,
    ) -> std::result::Result<(String, Option<CoreParameters>), AliasRejection> {
        self.bindings.resolve_request_with_admin(
            requested_model,
            client_supplied_core_parameters,
            client_core_parameters,
            default_response_model,
            false,
        )
    }

    pub(super) fn resolve_request_with_admin(
        &self,
        requested_model: Option<&str>,
        client_supplied_core_parameters: bool,
        client_core_parameters: &CoreParameters,
        default_response_model: &str,
        admin_authorized: bool,
    ) -> std::result::Result<(String, Option<CoreParameters>), AliasRejection> {
        self.bindings.resolve_request_with_admin(
            requested_model,
            client_supplied_core_parameters,
            client_core_parameters,
            default_response_model,
            admin_authorized,
        )
    }

    /// Look up an alias's base `core_parameters` by name (used by admin `/admin/observatory/*`
    /// when `model` is specified). Returns `Ok(None)` when aliases are unconfigured and `name`
    /// does not match a dynamic alias, or `Err` when `name` is retired or unknown under strict aliases.
    pub(super) fn lookup_alias_core_parameters(
        &self,
        requested_model: &str,
    ) -> std::result::Result<Option<CoreParameters>, AliasRejection> {
        let (_, locked) = self.bindings.resolve_request_with_admin(
            Some(requested_model),
            false,
            &CoreParameters::new(),
            requested_model,
            true,
        )?;
        Ok(locked)
    }

    /// Reject collisions with static aliases, base model names (when static aliases are absent),
    /// or other dynamic aliases outside `allow_replace`.
    pub(super) fn check_dynamic_alias_collisions(
        &self,
        candidates: &[ModelAlias],
        allow_replace: &[String],
    ) -> crate::Result<()> {
        let base_model_names: Vec<String> = if self.base_aliases.is_empty() {
            model_names(&self.model, &self.served_names)
        } else {
            Vec::new()
        };
        let mut seen = HashSet::new();
        for alias in candidates {
            if !seen.insert(alias.name.as_str()) {
                return Err(crate::Error::admission(
                    crate::AdmissionError::Invalid,
                    format!("duplicate dynamic model alias {:?}", alias.name),
                ));
            }
            if self.base_aliases.iter().any(|b| b.name == alias.name) {
                return Err(crate::Error::admission(
                    crate::AdmissionError::Conflict,
                    format!(
                        "dynamic model alias {:?} collides with a configured static --model-alias",
                        alias.name
                    ),
                ));
            }
            if base_model_names.iter().any(|n| n == &alias.name) {
                return Err(crate::Error::admission(
                    crate::AdmissionError::Conflict,
                    format!(
                        "dynamic model alias {:?} collides with the base served model name",
                        alias.name
                    ),
                ));
            }
            if self.dynamic_aliases.iter().any(|d| d.name == alias.name)
                && !allow_replace.iter().any(|r| r == &alias.name)
            {
                return Err(crate::Error::admission(
                    crate::AdmissionError::Conflict,
                    format!("dynamic model alias {:?} is already registered", alias.name),
                ));
            }
        }
        Ok(())
    }

    /// Atomically insert or update dynamic overlay aliases and rebuild `/v1/models`.
    pub(super) fn upsert_dynamic_aliases(&mut self, aliases: Vec<ModelAlias>) -> crate::Result<()> {
        let replace_names: Vec<String> = aliases.iter().map(|a| a.name.clone()).collect();
        self.check_dynamic_alias_collisions(&aliases, &replace_names)?;
        for alias in aliases {
            self.retired_dynamic_aliases.remove(&alias.name);
            if let Some(existing) = self
                .dynamic_aliases
                .iter_mut()
                .find(|existing| existing.name == alias.name)
            {
                *existing = alias;
            } else {
                self.dynamic_aliases.push(alias);
            }
        }
        self.rebuild();
        Ok(())
    }

    /// Atomically retire dynamic overlay aliases by name and rebuild `/v1/models`.
    /// Retired names are tombstoned so requests targeting them fail closed (`404`) rather than
    /// falling back to the base model.
    pub(super) fn remove_dynamic_aliases(&mut self, names: &[String]) {
        if names.is_empty() {
            return;
        }
        let mut removed_any = false;
        self.dynamic_aliases.retain(|alias| {
            let remove = names.iter().any(|n| n == &alias.name);
            if remove {
                self.retired_dynamic_aliases.insert(alias.name.clone());
                removed_any = true;
            }
            !remove
        });
        if removed_any {
            self.rebuild();
        }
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
        Self::new_with_alias_mode(
            model,
            capabilities,
            served_names,
            model_aliases,
            !model_aliases.is_empty(),
            thinking_token_budget,
        )
    }

    pub(super) fn new_with_alias_mode(
        model: &ModelConfig,
        capabilities: &CoreCapabilities,
        served_names: &[String],
        model_aliases: &[ModelAlias],
        strict_aliases: bool,
        thinking_token_budget: Option<u32>,
    ) -> Self {
        // The timestamp describes this serving instance, not the source checkpoint.
        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        if !strict_aliases {
            let id = response_name(model, served_names);
            let mut entries = Vec::with_capacity(1 + model_aliases.len());
            let mut by_name = HashMap::new();
            entries.push(Self::build_entry(
                model,
                capabilities,
                id,
                None,
                thinking_token_budget,
                created,
            ));
            for name in model_names(model, served_names) {
                by_name.insert(name, 0);
            }
            for alias in model_aliases {
                let idx = entries.len();
                entries.push(Self::build_entry(
                    model,
                    capabilities,
                    &alias.name,
                    Some(alias),
                    thinking_token_budget,
                    created,
                ));
                by_name.insert(alias.name.clone(), idx);
            }
            return Self { entries, by_name };
        }

        let mut entries = Vec::with_capacity(model_aliases.len());
        let mut by_name = HashMap::with_capacity(model_aliases.len());
        for (idx, alias) in model_aliases.iter().enumerate() {
            let entry = Self::build_entry(
                model,
                capabilities,
                &alias.name,
                Some(alias),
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
        model_alias: Option<&ModelAlias>,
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
                if let Some(alias) = model_alias {
                    if let Some(allowed) = alias.allowed_core_parameters.get(&parameter.name) {
                        let range = parameter.range.map(|range| {
                            crate::model::contract::CoreParameterRange {
                                min: crate::model::contract::canonical_core_parameter(range.min),
                                max: crate::model::contract::canonical_core_parameter(range.max),
                            }
                        });
                        let allowed_values: Vec<f32> = allowed
                            .iter()
                            .map(|value| {
                                crate::model::contract::canonical_core_parameter(*value)
                            })
                            .collect();
                        return json!({
                            "name": &parameter.name,
                            "default": crate::model::contract::canonical_core_parameter(parameter.default_value),
                            "range": range,
                            "locked": false,
                            "allowlisted": true,
                            "allowed_values": allowed_values,
                        });
                    }
                    let value = crate::model::contract::canonical_core_parameter(
                        alias
                            .core_parameters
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
        if let Some(alias) = model_alias {
            for (k, v) in &alias.core_parameters {
                digest.update((k.len() as u64).to_le_bytes());
                digest.update(k.as_bytes());
                digest.update(
                    crate::model::contract::canonical_core_parameter(*v)
                        .to_bits()
                        .to_le_bytes(),
                );
            }
            for (key, values) in &alias.allowed_core_parameters {
                digest.update(b"allow:");
                digest.update((key.len() as u64).to_le_bytes());
                digest.update(key.as_bytes());
                digest.update((values.len() as u64).to_le_bytes());
                for value in values {
                    digest.update(
                        crate::model::contract::canonical_core_parameter(*value)
                            .to_bits()
                            .to_le_bytes(),
                    );
                }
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

    /// Render OpenAI `/v1/models` filtered strictly to the model/alias names permitted by
    /// `allowed_targets` (e.g., Signed QoS `VerifierConfig::targets`).
    pub(super) fn list_filtered(&self, allowed_targets: &HashSet<String>) -> Json<Value> {
        let data: Vec<&Value> = self
            .entries
            .iter()
            .enumerate()
            .filter(|(idx, entry)| {
                entry
                    .card
                    .get("id")
                    .and_then(Value::as_str)
                    .is_some_and(|id| allowed_targets.contains(id))
                    || self
                        .by_name
                        .iter()
                        .any(|(name, &entry_idx)| entry_idx == *idx && allowed_targets.contains(name))
            })
            .map(|(_, entry)| &entry.card)
            .collect();
        Json(json!({"object": "list", "data": data}))
    }
}

#[cfg(test)]
pub(super) fn router_with_catalog<S>(catalog: Arc<ModelCatalog>) -> Router<S>
where
    S: Clone + Send + Sync + 'static,
{
    Router::new()
        .route("/v1/models", get(list_static))
        // A wildcard also accepts repository IDs such as organization/model.
        .route("/v1/models/{*model}", get(retrieve_static))
        .route("/v1/model/info", get(model_info_static))
        .route("/model/info", get(model_info_static))
        .route("/api/tags", get(ollama_list_static))
        .route("/api/show", post(ollama_show_static))
        .with_state(catalog)
}

pub(super) fn router_with_dynamic_aliases<S>(aliases: Arc<RwLock<ModelAliases>>) -> Router<S>
where
    S: Clone + Send + Sync + 'static,
{
    Router::new()
        .route("/v1/models", get(list_dynamic))
        // A wildcard also accepts repository IDs such as organization/model.
        .route("/v1/models/{*model}", get(retrieve_dynamic))
        .route("/v1/model/info", get(model_info_dynamic))
        .route("/model/info", get(model_info_dynamic))
        .route("/api/tags", get(ollama_list_dynamic))
        .route("/api/show", post(ollama_show_dynamic))
        .with_state(aliases)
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

fn ollama_list_from(catalog: &ModelCatalog) -> Json<Value> {
    let models: Vec<&Value> = catalog.entries.iter().map(|e| &e.ollama_model).collect();
    Json(json!({"models": models}))
}

#[cfg(test)]
async fn ollama_list_static(State(catalog): State<Arc<ModelCatalog>>) -> Json<Value> {
    ollama_list_from(&catalog)
}

async fn ollama_list_dynamic(State(aliases): State<Arc<RwLock<ModelAliases>>>) -> Json<Value> {
    let catalog = aliases.read().unwrap_or_else(|e| e.into_inner()).catalog();
    ollama_list_from(&catalog)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ShowRequest {
    model: String,
    #[serde(default, rename = "verbose")]
    _verbose: bool,
}

fn is_json_content_type(headers: &axum::http::HeaderMap) -> bool {
    let Some(raw) = headers
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
    else {
        return false;
    };
    let essence = raw.split(';').next().unwrap_or("").trim().as_bytes();
    essence.eq_ignore_ascii_case(b"application/json")
        || (essence.len() > 17
            && essence[..12].eq_ignore_ascii_case(b"application/")
            && essence[essence.len() - 5..].eq_ignore_ascii_case(b"+json"))
}

async fn ollama_show_from(catalog: &ModelCatalog, request: Request) -> Response {
    if !is_json_content_type(request.headers()) {
        return (
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            Json(json!({"error": "Expected request with `Content-Type: application/json`"})),
        )
            .into_response();
    }
    let body = match super::read_bounded_body(
        request.into_limited_body(),
        super::CONTROL_MAX_BODY_BYTES,
        super::CONTROL_BODY_READ_TIMEOUT,
    )
    .await
    {
        Ok(bytes) => bytes,
        Err((status, message)) => {
            return (status, Json(json!({"error": message}))).into_response();
        }
    };
    let request: ShowRequest = match serde_json::from_slice(&body) {
        Ok(request) => request,
        Err(error) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": error.to_string()})),
            )
                .into_response();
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

#[cfg(test)]
async fn ollama_show_static(
    State(catalog): State<Arc<ModelCatalog>>,
    request: Request,
) -> Response {
    ollama_show_from(&catalog, request).await
}

async fn ollama_show_dynamic(
    State(aliases): State<Arc<RwLock<ModelAliases>>>,
    request: Request,
) -> Response {
    let catalog = aliases.read().unwrap_or_else(|e| e.into_inner()).catalog();
    ollama_show_from(&catalog, request).await
}

fn list_from(catalog: &ModelCatalog) -> Json<Value> {
    let data: Vec<&Value> = catalog.entries.iter().map(|e| &e.card).collect();
    Json(json!({"object": "list", "data": data}))
}

#[cfg(test)]
async fn list_static(State(catalog): State<Arc<ModelCatalog>>) -> Json<Value> {
    list_from(&catalog)
}

async fn list_dynamic(State(aliases): State<Arc<RwLock<ModelAliases>>>) -> Json<Value> {
    let catalog = aliases.read().unwrap_or_else(|e| e.into_inner()).catalog();
    list_from(&catalog)
}

fn model_info_from(catalog: &ModelCatalog) -> Json<Value> {
    let data: Vec<&Value> = catalog.entries.iter().map(|e| &e.model_info).collect();
    Json(json!({"data": data}))
}

#[cfg(test)]
async fn model_info_static(State(catalog): State<Arc<ModelCatalog>>) -> Json<Value> {
    model_info_from(&catalog)
}

async fn model_info_dynamic(State(aliases): State<Arc<RwLock<ModelAliases>>>) -> Json<Value> {
    let catalog = aliases.read().unwrap_or_else(|e| e.into_inner()).catalog();
    model_info_from(&catalog)
}

pub(super) fn model_not_found_body(model: &str) -> Value {
    json!({"error": {
        "message": format!("The model `{model}` does not exist."),
        "type": "invalid_request_error",
        "param": "model",
        "code": "model_not_found",
    }})
}

fn retrieve_from(catalog: &ModelCatalog, model: String) -> Response {
    if let Some(&idx) = catalog.by_name.get(&model) {
        Json(catalog.entries[idx].card.clone()).into_response()
    } else {
        (StatusCode::NOT_FOUND, Json(model_not_found_body(&model))).into_response()
    }
}

#[cfg(test)]
async fn retrieve_static(
    State(catalog): State<Arc<ModelCatalog>>,
    Path(model): Path<String>,
) -> Response {
    retrieve_from(&catalog, model)
}

async fn retrieve_dynamic(
    State(aliases): State<Arc<RwLock<ModelAliases>>>,
    Path(model): Path<String>,
) -> Response {
    let catalog = aliases.read().unwrap_or_else(|e| e.into_inner()).catalog();
    retrieve_from(&catalog, model)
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
        assert!(text["flare"].get("reasoning_effort").is_none());
        assert_eq!(
            text["flare"]["sampling_defaults"],
            json!(model.sampling_defaults)
        );
        assert_eq!(
            text["flare"]["sampling_ranges"],
            json!(model.sampling_ranges)
        );
        assert_eq!(text["flare"]["core_parameters"], json!([]));
        // A declared reasoning-effort vocabulary is a continuation-service capability; the
        // OpenAI model card carries no entry for it.
        let mut declared = config();
        declared.contract.frontend.reasoning_effort =
            Some(crate::model::contract::EnumValues {
                values: vec!["low".into(), "high".into()],
                default_value: "high".into(),
            });
        let declared_card =
            &ModelCatalog::new(&declared, &capabilities_for(&declared), &[], None).entries[0].card;
        assert!(declared_card["flare"].get("reasoning_effort").is_none());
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
        let request = format!(
            "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        stream.write_all(request.as_bytes()).unwrap();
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
    async fn ollama_show_enforces_control_body_limit_even_under_large_default_limit() {
        let model = config();
        let router = router::<()>(&model, &capabilities_for(&model), &["alias".into()], None)
            .layer(axum::extract::DefaultBodyLimit::max(1024 * 1024));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let serving = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        let result = tokio::task::spawn_blocking(move || {
            let oversized = json!({"model": "x".repeat(super::super::CONTROL_MAX_BODY_BYTES + 128)});
            let (status, _) = request(address, "POST", "/api/show", &oversized.to_string());
            assert_eq!(status, 413);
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
    fn parse_hybrid_alias_validates_allowlist_syntax_and_round_trips() {
        let hybrid = parse_model_alias(
            "DeepSeek-V4.1-Flash-1214-DSH=steering_scale=0.0;allow:atlas_stir_tool=0|1|2|3,atlas_stir_scale=0.0|1.0",
        )
        .unwrap();
        assert_eq!(hybrid.name, "DeepSeek-V4.1-Flash-1214-DSH");
        assert_eq!(hybrid.core_parameters.len(), 1);
        assert_eq!(hybrid.core_parameters["steering_scale"], 0.0);
        assert!(hybrid.locked_keys.contains("steering_scale"));
        assert_eq!(hybrid.allowed_core_parameters["atlas_stir_tool"], vec![0.0, 1.0, 2.0, 3.0]);
        assert_eq!(hybrid.allowed_core_parameters["atlas_stir_scale"], vec![0.0, 1.0]);
        assert_eq!(
            parse_model_alias(&hybrid.to_cli_spec()).unwrap(),
            hybrid,
            "to_cli_spec must round-trip hybrid aliases"
        );

        let allow_only = parse_model_alias("DSH=;allow:atlas_stir_tool=0|1").unwrap();
        assert!(allow_only.core_parameters.is_empty());
        assert!(allow_only.locked_keys.is_empty());
        assert_eq!(allow_only.allowed_core_parameters["atlas_stir_tool"], vec![0.0, 1.0]);

        for bad in [
            "alias=steering_scale=0.0;allow:",
            "alias=steering_scale=0.0;allow:steering_scale=1.0",
            "alias=steering_scale=0.0;allow:tool=0|1;allow:tool=2",
            "alias=steering_scale=0.0;allow:tool=0|1,tool=2|3",
            "alias=steering_scale=0.0;allow:tool=",
            "alias=steering_scale=0.0;allow:tool=0||1",
            "alias=steering_scale=0.0;allow:tool=0|0",
            "alias=steering_scale=0.0;allow:tool=nan",
            "alias=steering_scale=0.0;allow:=1",
            "alias=steering_scale=0.0;allow:tool",
        ] {
            assert!(parse_model_alias(bad).is_err(), "expected rejection for {bad:?}");
        }
    }

    #[test]
    fn hybrid_alias_validation_and_resolution_enforce_locked_allowed_and_default_rules() {
        let mut model = config();
        model.contract.core_parameters = vec![
            crate::model::contract::CoreParameter {
                name: "steering_scale".into(),
                default_value: 0.0,
                range: Some(crate::model::contract::CoreParameterRange { min: 0.0, max: 1.0 }),
            },
            crate::model::contract::CoreParameter {
                name: "atlas_stir_tool".into(),
                default_value: 0.0,
                range: Some(crate::model::contract::CoreParameterRange { min: 0.0, max: 3.0 }),
            },
            crate::model::contract::CoreParameter {
                name: "atlas_stir_scale".into(),
                default_value: 0.0,
                range: Some(crate::model::contract::CoreParameterRange { min: 0.0, max: 2.0 }),
            },
        ];
        let raw = parse_model_alias(
            "DSH=steering_scale=0.0;allow:atlas_stir_tool=0|1|2|3,atlas_stir_scale=0.0|1.0",
        )
        .unwrap();
        let resolved = validate_and_resolve_aliases(&model.contract, &[raw]).unwrap();
        assert_eq!(resolved[0].core_parameters["steering_scale"], 0.0);
        assert_eq!(resolved[0].core_parameters["atlas_stir_tool"], 0.0);
        assert_eq!(resolved[0].core_parameters["atlas_stir_scale"], 0.0);
        assert_eq!(resolved[0].locked_keys.len(), 1);
        assert!(resolved[0].locked_keys.contains("steering_scale"));

        let bindings = AliasBindings::from_resolved(resolved);
        let defaults = bindings
            .resolve_request(Some("DSH"), false, &CoreParameters::new(), "fallback")
            .unwrap();
        assert_eq!(defaults.0, "DSH");
        let defaults_map = defaults.1.unwrap();
        assert_eq!(defaults_map["steering_scale"], 0.0);
        assert_eq!(defaults_map["atlas_stir_tool"], 0.0);
        assert_eq!(defaults_map["atlas_stir_scale"], 0.0);

        let mut requested = CoreParameters::new();
        requested.insert("atlas_stir_tool".into(), 2.0);
        requested.insert("atlas_stir_scale".into(), 1.0);
        let selected = bindings
            .resolve_request(Some("DSH"), true, &requested, "fallback")
            .unwrap()
            .1
            .unwrap();
        assert_eq!(selected["steering_scale"], 0.0);
        assert_eq!(selected["atlas_stir_tool"], 2.0);
        assert_eq!(selected["atlas_stir_scale"], 1.0);

        // Empty supplied core_parameters on a hybrid alias falls back to defaults.
        let empty = bindings
            .resolve_request(Some("DSH"), true, &CoreParameters::new(), "fallback")
            .unwrap()
            .1
            .unwrap();
        assert_eq!(empty, defaults_map);

        let mut locked_override = CoreParameters::new();
        locked_override.insert("steering_scale".into(), 1.0);
        assert_eq!(
            bindings.resolve_request(Some("DSH"), true, &locked_override, "fallback"),
            Err(AliasRejection::LockedCoreParameter("steering_scale".into()))
        );
        let mut unknown = CoreParameters::new();
        unknown.insert("unknown_knob".into(), 1.0);
        assert_eq!(
            bindings.resolve_request(Some("DSH"), true, &unknown, "fallback"),
            Err(AliasRejection::CoreParameterNotAllowed("unknown_knob".into()))
        );
        let mut out_of_set = CoreParameters::new();
        out_of_set.insert("atlas_stir_tool".into(), 4.0);
        assert_eq!(
            bindings.resolve_request(Some("DSH"), true, &out_of_set, "fallback"),
            Err(AliasRejection::CoreParameterValueNotAllowed {
                key: "atlas_stir_tool".into(),
                value: 4.0,
            })
        );

        // Startup validation rejects undeclared and out-of-bounds allowlists.
        let undeclared = parse_model_alias("DSH=steering_scale=0.0;allow:missing=1").unwrap();
        assert!(validate_and_resolve_aliases(&model.contract, &[undeclared]).is_err());
        let out_of_bounds =
            parse_model_alias("DSH=steering_scale=0.0;allow:atlas_stir_tool=0|4").unwrap();
        assert!(validate_and_resolve_aliases(&model.contract, &[out_of_bounds]).is_err());
        assert!(
            parse_model_alias("DSH=steering_scale=0.0;allow:steering_scale=1.0").is_err(),
            "locked core parameters must not also be allowlisted"
        );

        let capabilities = capabilities_for(&model);
        let resolved = validate_and_resolve_aliases(
            &model.contract,
            &[parse_model_alias(
                "DSH=steering_scale=0.0;allow:atlas_stir_tool=0|1|2|3,atlas_stir_scale=0.0|1.0",
            )
            .unwrap()],
        )
        .unwrap();
        let catalog =
            ModelCatalog::new_with_aliases(&model, &capabilities, &[], &resolved, None);
        let card = &catalog.entries[0].card["flare"]["core_parameters"];
        assert_eq!(card[0]["name"], "steering_scale");
        assert_eq!(card[0]["locked"], true);
        assert_eq!(card[1]["name"], "atlas_stir_tool");
        assert_eq!(card[1]["locked"], false);
        assert_eq!(card[1]["allowlisted"], true);
        assert_eq!(card[1]["allowed_values"], json!([0.0, 1.0, 2.0, 3.0]));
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
            bindings.resolve_request(Some("DeepSeek-V4.1-Flash-1214"), false, &CoreParameters::new(), "fallback"),
            Ok((
                "DeepSeek-V4.1-Flash-1214".into(),
                Some(bindings.aliases()[0].core_parameters.clone()),
            ))
        );
        assert_eq!(
            bindings.resolve_request(
                Some("DeepSeek-V4.1-Flash-1214-Uncensored"),
                false,
                &CoreParameters::new(),
                "fallback"
            ),
            Ok((
                "DeepSeek-V4.1-Flash-1214-Uncensored".into(),
                Some(bindings.aliases()[1].core_parameters.clone()),
            ))
        );
        assert_eq!(
            bindings.resolve_request(Some("DeepSeek-V4.1-Flash-1214"), true, &CoreParameters::new(), "fallback"),
            Err(AliasRejection::CoreParametersLocked)
        );
        assert_eq!(
            bindings.resolve_request(None, false, &CoreParameters::new(), "fallback"),
            Err(AliasRejection::MissingModel)
        );
        assert_eq!(
            bindings.resolve_request(Some("organization/model"), false, &CoreParameters::new(), "fallback"),
            Err(AliasRejection::UnknownModel("organization/model".into()))
        );

        let unconfigured = AliasBindings::default();
        assert!(!unconfigured.is_configured());
        assert_eq!(
            unconfigured.resolve_request(Some("anything"), true, &CoreParameters::new(), "default-name"),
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

    #[test]
    fn retired_dynamic_lora_alias_fails_closed_until_reregistered() {
        let mut model = config();
        model.contract.core_parameters = vec![
            crate::model::contract::CoreParameter {
                name: "lora_slot".into(),
                default_value: -1.0,
                range: Some(crate::model::contract::CoreParameterRange { min: -1.0, max: 3.0 }),
            },
            crate::model::contract::CoreParameter {
                name: "lora_scale".into(),
                default_value: 0.0,
                range: Some(crate::model::contract::CoreParameterRange { min: -4.0, max: 4.0 }),
            },
        ];
        let caps = Arc::new(capabilities_for(&model));
        // Non-strict mode: no static --model-alias configured.
        let mut aliases = ModelAliases::new(model.clone(), caps, Vec::new(), Vec::new(), None);
        assert!(!aliases.is_configured());

        let dyn_alias = ModelAlias {
            name: "organization/model-lora-a".into(),
            core_parameters: std::collections::BTreeMap::from([
                ("lora_slot".into(), 0.0),
                ("lora_scale".into(), 1.0),
            ]),
            locked_keys: std::collections::BTreeSet::from([
                "lora_slot".into(),
                "lora_scale".into(),
            ]),
            allowed_core_parameters: std::collections::BTreeMap::new(),
        };
        aliases.upsert_dynamic_aliases(vec![dyn_alias.clone()]).unwrap();

        let (resolved_name, resolved_params) = aliases
            .resolve_request(
                Some("organization/model-lora-a"),
                false,
                &CoreParameters::new(),
                "organization/model",
            )
            .unwrap();
        assert_eq!(resolved_name, "organization/model-lora-a");
        assert_eq!(resolved_params.unwrap()["lora_slot"], 0.0);

        // Base model still resolves in non-strict mode.
        let (base_name, base_params) = aliases
            .resolve_request(
                Some("organization/model"),
                false,
                &CoreParameters::new(),
                "organization/model",
            )
            .unwrap();
        assert_eq!(base_name, "organization/model");
        assert!(base_params.is_none());

        // Retire dynamic alias -> subsequent requests naming it MUST fail closed with UnknownModel (404),
        // never silently falling back to the base model.
        aliases.remove_dynamic_aliases(&["organization/model-lora-a".into()]);
        let err = aliases
            .resolve_request(
                Some("organization/model-lora-a"),
                false,
                &CoreParameters::new(),
                "organization/model",
            )
            .unwrap_err();
        assert_eq!(
            err,
            AliasRejection::UnknownModel("organization/model-lora-a".into())
        );
        let (status, body) = err.into_http_parts(crate::server::protocol::Protocol::Chat);
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(body["error"]["code"], "model_not_found");

        // Base model continues to resolve cleanly.
        assert!(
            aliases
                .resolve_request(
                    Some("organization/model"),
                    false,
                    &CoreParameters::new(),
                    "organization/model",
                )
                .is_ok()
        );

        // Re-registering the same alias name clears its tombstone.
        aliases.upsert_dynamic_aliases(vec![dyn_alias]).unwrap();
        let (rereg_name, rereg_params) = aliases
            .resolve_request(
                Some("organization/model-lora-a"),
                false,
                &CoreParameters::new(),
                "organization/model",
            )
            .unwrap();
        assert_eq!(rereg_name, "organization/model-lora-a");
        assert_eq!(rereg_params.unwrap()["lora_scale"], 1.0);
    }

    #[test]
    fn admin_authorized_merges_lab_overlay_params_onto_locked_alias_while_public_stays_locked() {
        let mut model = config();
        model.contract.core_parameters = vec![
            crate::model::contract::CoreParameter {
                name: "steering_scale".into(),
                default_value: 0.0,
                range: Some(crate::model::contract::CoreParameterRange { min: 0.0, max: 1.0 }),
            },
            crate::model::contract::CoreParameter {
                name: "steer_profile".into(),
                default_value: 0.0,
                range: Some(crate::model::contract::CoreParameterRange { min: -1.0, max: 7.0 }),
            },
            crate::model::contract::CoreParameter {
                name: "router_profile".into(),
                default_value: -1.0,
                range: Some(crate::model::contract::CoreParameterRange { min: -1.0, max: 7.0 }),
            },
            crate::model::contract::CoreParameter {
                name: "span_lora_slot".into(),
                default_value: -1.0,
                range: Some(crate::model::contract::CoreParameterRange { min: -1.0, max: 3.0 }),
            },
            crate::model::contract::CoreParameter {
                name: "span_lora_scale".into(),
                default_value: 0.0,
                range: Some(crate::model::contract::CoreParameterRange { min: -4.0, max: 4.0 }),
            },
            crate::model::contract::CoreParameter {
                name: "lora_slot".into(),
                default_value: -1.0,
                range: Some(crate::model::contract::CoreParameterRange { min: -1.0, max: 3.0 }),
            },
            crate::model::contract::CoreParameter {
                name: "lora_scale".into(),
                default_value: 0.0,
                range: Some(crate::model::contract::CoreParameterRange { min: -4.0, max: 4.0 }),
            },
        ];
        let raw = vec![
            parse_model_alias("DeepSeek-V4.1-Flash-1214=steering_scale=0.0").unwrap(),
            parse_model_alias("DeepSeek-V4.1-Flash-1214-Uncensored=steering_scale=1.0").unwrap(),
        ];
        let resolved = validate_and_resolve_aliases(&model.contract, &raw).unwrap();
        let bindings = AliasBindings::from_resolved(resolved);

        let overlay_cp = CoreParameters::from([
            ("steer_profile".into(), 2.0),
            ("router_profile".into(), 3.0),
            ("span_lora_slot".into(), 0.0),
            ("span_lora_scale".into(), 1.0),
            ("lora_slot".into(), 1.0),
            ("lora_scale".into(), 0.5),
        ]);

        // Public caller (`admin_authorized == false`) MUST remain 100% locked!
        assert_eq!(
            bindings.resolve_request_with_admin(
                Some("DeepSeek-V4.1-Flash-1214-Uncensored"),
                true,
                &overlay_cp,
                "fallback",
                false,
            ),
            Err(AliasRejection::CoreParametersLocked)
        );

        // Loopback admin caller (`admin_authorized == true`) cleanly merges lab overlay keys
        // onto the locked `--model-alias` while preserving `steering_scale = 1.0`!
        let (alias_name, merged) = bindings
            .resolve_request_with_admin(
                Some("DeepSeek-V4.1-Flash-1214-Uncensored"),
                true,
                &overlay_cp,
                "fallback",
                true,
            )
            .unwrap();
        assert_eq!(alias_name, "DeepSeek-V4.1-Flash-1214-Uncensored");
        let merged = merged.expect("alias returns resolved core_parameters");
        assert_eq!(merged["steering_scale"], 1.0);
        assert_eq!(merged["steer_profile"], 2.0);
        assert_eq!(merged["router_profile"], 3.0);
        assert_eq!(merged["span_lora_slot"], 0.0);
        assert_eq!(merged["span_lora_scale"], 1.0);
        assert_eq!(merged["lora_slot"], 1.0);
        assert_eq!(merged["lora_scale"], 0.5);

        // Even for admin callers, overriding a locked non-overlay parameter (e.g. `steering_scale`)
        // to a different value MUST fail closed!
        let conflicting = CoreParameters::from([
            ("steering_scale".into(), 0.0),
            ("steer_profile".into(), 1.0),
        ]);
        assert_eq!(
            bindings.resolve_request_with_admin(
                Some("DeepSeek-V4.1-Flash-1214-Uncensored"),
                true,
                &conflicting,
                "fallback",
                true,
            ),
            Err(AliasRejection::LockedCoreParameter("steering_scale".into()))
        );

        // Supplying the identical locked value alongside overlay params succeeds for admin.
        let matching = CoreParameters::from([
            ("steering_scale".into(), 1.0),
            ("steer_profile".into(), 1.0),
        ]);
        let (_, merged_same) = bindings
            .resolve_request_with_admin(
                Some("DeepSeek-V4.1-Flash-1214-Uncensored"),
                true,
                &matching,
                "fallback",
                true,
            )
            .unwrap();
        assert_eq!(merged_same.unwrap()["steer_profile"], 1.0);
    }
}
