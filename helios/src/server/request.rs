/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::{inference::ToolChoice, runtime::{Prompt, ReasoningCut}};
use crate::{
    AdmissionError, Error, Failure, FrontendError, Result,
    frontend::{Frontend, images::ImageProcessor},
    model::{ModelConfig, SamplingParameters, SamplingRange, SamplingRanges},
};
use base64::Engine;
use serde_json::{Map, Value};

pub(super) mod clamps;

use clamps::{SamplingClamps, SamplingParameter};

pub const DEFAULT_PREDICTION_MAX_TOKENS: usize = 65_536;

pub(crate) fn tokenize_prediction(frontend: &Frontend, text: &str, max_tokens: usize) -> Vec<u32> {
    let Ok(mut tokens) = frontend.encode(text, false) else {
        return Vec::new();
    };
    if tokens.len() > max_tokens {
        tokens.truncate(max_tokens);
    }
    if tokens.capacity() > tokens.len() {
        tokens = tokens.as_slice().to_vec();
    }
    tokens
}

pub struct PreparedRequest {
    pub prompt: Prompt,
    pub stream: bool,
    pub output: crate::output::OutputConfig,
    pub rendered_prompt: String,
}

pub fn prepare(
    frontend: &Frontend,
    processor: Option<&ImageProcessor>,
    compiler: &crate::grammar::GrammarCompiler,
    config: &ModelConfig,
    body: Value,
) -> Result<PreparedRequest> {
    prepare_inner(frontend, processor, compiler, config, body).map_err(|error| match error {
        Error::Admission(_) => error,
        Error::Frontend(FrontendError::ImageDecode(_)) => {
            error.admission_context(AdmissionError::Image)
        }
        _ => error.admission_context(AdmissionError::Invalid),
    })
}

fn prepare_inner(
    frontend: &Frontend,
    processor: Option<&ImageProcessor>,
    compiler: &crate::grammar::GrammarCompiler,
    config: &ModelConfig,
    body: Value,
) -> Result<PreparedRequest> {
    if body.get("model").and_then(Value::as_str) != Some(config.model_id.as_str()) {
        return Err("requested model is not loaded".into());
    }
    let decoded = super::protocol::decode(super::protocol::Protocol::Chat, body, false)?;
    if decoded.request.choices != 1 {
        return Err("n must be 1 for single-request preparation".into());
    }
    let prepared = prepare_inference(
        frontend,
        processor,
        compiler,
        config,
        &decoded.request,
        0,
        false,
    )?;
    Ok(PreparedRequest {
        prompt: prepared.prompt,
        output: prepared.output.ok_or("chat requires parsed output")?,
        stream: decoded.stream,
        rendered_prompt: prepared.rendered_prompt,
    })
}

pub(super) struct PreparedInference {
    pub prompt: Prompt,
    pub output: Option<crate::output::OutputConfig>,
    pub rendered_prompt: String,
    pub echo: String,
    pub prefix: Option<crate::frontend::RenderedPrefix>,
    pub sampling_clamps: SamplingClamps,
}

impl PreparedInference {
    pub(super) fn clone_for_choice(&self, seed: u64, omit_prompt_logprobs: bool) -> Self {
        let mut prompt = self.prompt.clone();
        crate::frontend::images::PreparedImageInput::fork_video_clip_windows(
            &mut prompt.conditioned_inputs,
        );
        prompt.sampling.seed = seed;
        if omit_prompt_logprobs {
            prompt.prompt_logprobs = false;
        }
        Self {
            prompt,
            output: self.output.clone(),
            rendered_prompt: self.rendered_prompt.clone(),
            echo: self.echo.clone(),
            prefix: None,
            sampling_clamps: self.sampling_clamps,
        }
    }
}

/// Whether the prepared output parser matches an explicit reasoning close
/// marker by its ordinary text spelling when no close control token is set.
/// DeepSeek's DSML output parser receives PlainTokens whenever control tokens
/// exist, where its special-token thinking-end segment never matches text.
fn reasoning_close_spelling(output: &crate::output::OutputConfig) -> bool {
    use crate::model::contract::ToolParserKind;
    let dsml = output
        .syntax
        .tools
        .as_ref()
        .is_some_and(|tools| tools.kind == ToolParserKind::Dsml);
    !dsml || output.control_tokens.is_empty()
}

/// Derive implicit reasoning-end markers from the prepared output parser so
/// client stop scoping agrees with tool activation and token identity.
fn implicit_reasoning_end_markers(
    output: &crate::output::OutputConfig,
) -> Vec<super::ReasoningEndMarker> {
    use crate::model::contract::ToolParserKind;
    let Some(reasoning) = output.syntax.reasoning.as_ref() else {
        return Vec::new();
    };
    let Some(tools) = output.syntax.tools.as_ref() else {
        return Vec::new();
    };
    match tools.kind {
        ToolParserKind::Dsml => {
            if output.content.tools.is_empty() && !output.content.strip_tool_markup {
                return Vec::new();
            }
            // The pinned parser enters tool calls at plain `<` plus the DSML
            // special-token segment, regardless of the configured calls spelling.
            let special = deepseek_recipe_core::special_tokens::SpecialToken::Dsml.default_str();
            let text = format!("<{special}");
            let text_only = output.control_tokens.is_empty();
            let control_token = output
                .control_tokens
                .iter()
                .find(|(_, marker)| marker == special)
                .map(|(id, _)| *id);
            if !text_only && control_token.is_none() {
                // Nonempty control tokens select PlainTokens chunks, where an
                // ordinary spelling cannot match the special-token segment.
                return Vec::new();
            }
            vec![super::ReasoningEndMarker {
                text,
                kind: super::ReasoningEndMarkerKind::Dsml {
                    control_token,
                    text_only,
                },
            }]
        }
        kind => {
            if output.content.tools.is_empty() {
                return Vec::new();
            }
            let tool_open = match kind {
                ToolParserKind::QwenCoder | ToolParserKind::GlmArgumentTags => "<tool_call>",
                ToolParserKind::GemmaCall => "<|tool_call>",
                ToolParserKind::TaggedJson => tools.open.as_str(),
                ToolParserKind::MiniMaxXml => "]<]minimax[>[<tool_call>",
                _ => return Vec::new(),
            };
            if tool_open.is_empty()
                || !reasoning
                    .terminal_markers
                    .iter()
                    .any(|marker| marker == tool_open)
            {
                return Vec::new();
            }
            vec![super::ReasoningEndMarker {
                text: tool_open.to_owned(),
                kind: super::ReasoningEndMarkerKind::TaggedTool(kind),
            }]
        }
    }
}

pub(super) fn prepare_inference(
    frontend: &Frontend,
    processor: Option<&ImageProcessor>,
    compiler: &crate::grammar::GrammarCompiler,
    config: &ModelConfig,
    request: &super::inference::Request,
    index: usize,
    count_only: bool,
) -> Result<PreparedInference> {
    prepare_inference_cached(
        frontend, processor, compiler, config, request, index, count_only, None,
    )
}

pub(super) fn compile_strict_validators(
    compiler: &crate::grammar::GrammarCompiler,
    request: &super::inference::Request,
) -> Result<std::collections::HashMap<String, crate::grammar::TextGrammar>> {
    compile_strict_validators_with_raw_policy(compiler, request, false)
}

pub(super) fn compile_strict_validators_requiring_raw(
    compiler: &crate::grammar::GrammarCompiler,
    request: &super::inference::Request,
) -> Result<std::collections::HashMap<String, crate::grammar::TextGrammar>> {
    compile_strict_validators_with_raw_policy(compiler, request, true)
}

fn compile_strict_validators_with_raw_policy(
    compiler: &crate::grammar::GrammarCompiler,
    request: &super::inference::Request,
    require_raw: bool,
) -> Result<std::collections::HashMap<String, crate::grammar::TextGrammar>> {
    use std::collections::{HashMap, hash_map::Entry};
    let mut validators = HashMap::new();
    for tool in request.tools.iter().filter(|tool| tool.strict) {
        match validators.entry(tool.native_name()) {
            Entry::Occupied(e) => {
                return Err(format!("ambiguous strict tool name {:?}", e.key()).into());
            }
            Entry::Vacant(e) => {
                if require_raw && tool.declared_parameters && tool.raw_parameters.is_none() {
                    return Err(crate::Error::admission(
                        crate::AdmissionError::Grammar,
                        format!(
                            "strict tool {:?} is missing raw JSON parameters for exact bound validation",
                            e.key()
                        ),
                    ));
                }
                let validator = crate::grammar::strict::validate_strict_tool_schema_with_raw(
                    compiler,
                    e.key(),
                    &tool.parameters,
                    tool.raw_parameters.as_deref(),
                )?;
                e.insert(validator);
            }
        }
    }
    if !validators.is_empty() {
        for tool in request.tools.iter().filter(|tool| !tool.strict) {
            let conflict = match &tool.namespace {
                None => validators.contains_key(&tool.name),
                Some(_) => validators.contains_key(&tool.native_name()),
            };
            if conflict {
                return Err(format!("ambiguous strict tool name {:?}", tool.native_name()).into());
            }
        }
    }
    Ok(validators)
}

pub(super) fn prepare_inference_cached(
    frontend: &Frontend,
    processor: Option<&ImageProcessor>,
    compiler: &crate::grammar::GrammarCompiler,
    config: &ModelConfig,
    request: &super::inference::Request,
    index: usize,
    count_only: bool,
    input_store: Option<&flare_selene::input::InputStore>,
) -> Result<PreparedInference> {
    compile_strict_validators(compiler, request)?;
    for tool in &request.tools {
        if let Some(tool_grammar) = &tool.grammar {
            compiler.compile_text(&tool_grammar.syntax, &tool_grammar.source)?;
        }
    }
    prepare_validated_inference(frontend, processor, compiler, config, request, index, count_only, input_store)
}

pub(super) fn prepare_validated_inference(
    frontend: &Frontend,
    processor: Option<&ImageProcessor>,
    compiler: &crate::grammar::GrammarCompiler,
    config: &ModelConfig,
    request: &super::inference::Request,
    index: usize,
    count_only: bool,
    input_store: Option<&flare_selene::input::InputStore>,
) -> Result<PreparedInference> {
    prepare_validated_inference_with_prefix(
        frontend,
        processor,
        compiler,
        config,
        request,
        index,
        count_only,
        input_store,
        None,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_validated_inference_with_prefix(
    frontend: &Frontend,
    processor: Option<&ImageProcessor>,
    compiler: &crate::grammar::GrammarCompiler,
    config: &ModelConfig,
    request: &super::inference::Request,
    index: usize,
    count_only: bool,
    input_store: Option<&flare_selene::input::InputStore>,
    previous_prefix: Option<&crate::frontend::RenderedPrefix>,
    capture_prefix: bool,
) -> Result<PreparedInference> {
    prepare_inference_inner(frontend, processor, compiler, config, request, index, count_only,
        input_store, previous_prefix, capture_prefix, false)
}

pub(super) fn prepare_for_tokenization(
    frontend: &Frontend,
    processor: Option<&ImageProcessor>,
    compiler: &crate::grammar::GrammarCompiler,
    config: &ModelConfig,
    request: &super::inference::Request,
    input_store: Option<&flare_selene::input::InputStore>,
) -> Result<PreparedInference> {
    prepare_inference_inner(frontend, processor, compiler, config, request, 0, true,
        input_store, None, false, true)
}

#[allow(clippy::too_many_arguments)]
fn prepare_inference_inner(
    frontend: &Frontend,
    processor: Option<&ImageProcessor>,
    compiler: &crate::grammar::GrammarCompiler,
    config: &ModelConfig,
    request: &super::inference::Request,
    index: usize,
    count_only: bool,
    input_store: Option<&flare_selene::input::InputStore>,
    previous_prefix: Option<&crate::frontend::RenderedPrefix>,
    capture_prefix: bool,
    allow_over_context: bool,
) -> Result<PreparedInference> {
    use super::inference::{Constraint, RawPrompt};
    let opts = &request.options;
    if let Some(top) = opts.prompt_logprobs {
        if !config.contract.graphs.iter().any(|g| g.kind == crate::model::contract::GraphOperation::ScoredPrefill) {
            return Err("prompt logprobs are not available in this model core; export with --prompt-logprobs".into());
        }
        if top > crate::execution::MAX_TOP_LOGPROBS { return Err("prompt_logprobs exceeds 20".into()); }
    }
    if let Some(logprobs) = &opts.logprobs {
        if !logprobs.ids.is_empty() && config.logprob_token_id_capacity == 0 {
            return Err("logprob_token_ids are not available in this model core; re-export to enable them".into());
        }
        if config.max_top_logprobs == 0 {
            return Err("logprobs are not available in this model core".into());
        }
        if logprobs
            .ids
            .iter()
            .any(|id| *id as usize >= config.contract.vocabulary)
        {
            return Err("logprob_token_ids contains an ID outside the model vocabulary".into());
        }
        if logprobs.top > config.max_top_logprobs {
            return Err(format!("top_logprobs exceeds this core's maximum of {}", config.max_top_logprobs).into());
        }
    }
    let mut object = serde_json::to_value(&opts.sampling)
        .unwrap()
        .as_object()
        .unwrap()
        .clone();
    if let Some(limit) = opts.output_limit {
        object.insert("max_tokens".into(), limit.into());
    }
    let object = &object;
    let structured = opts.constraint.is_some();
    if let super::inference::Input::Conversation(messages) = &request.input {
        validate_media_parts(messages, processor)?;
    }
    let (normalized, raw, options) = template_inputs(frontend, request, index)?;
    let (rendered, echo, prefix) = if let Some(raw) = raw {
        let (mut token_ids, echo, decoded_text) = match raw {
            RawPrompt::Text(text) => (frontend.encode(text, true)?, text.clone(), None),
            RawPrompt::Tokens(ids) => {
                if ids.is_empty()
                    || ids
                        .iter()
                        .any(|id| *id as usize >= config.contract.vocabulary)
                {
                    return Err("token prompt must contain valid vocabulary IDs".into());
                }
                let decoded = frontend.decode(ids, false)?;
                (ids.clone(), decoded.clone(), Some(decoded))
            }
        };
        if token_ids.is_empty() {
            token_ids.push(
                frontend
                    .bos_token_id()
                    .ok_or("empty prompt requires a BOS token declared by the core")?,
            );
        }
        let text = match decoded_text {
            Some(text) => text,
            None => frontend.decode(&token_ids, false)?,
        };
        (
            crate::frontend::RenderedPrompt {
                message_boundaries: Vec::new(),
                text,
                token_ids,
                image_sources: Vec::new(),
                image_checkpoint_hints: Vec::new(),
                ordinary: Vec::new(),
            },
            echo,
            None,
        )
    } else if capture_prefix || previous_prefix.is_some() {
        let (rendered, next_prefix, _) =
            frontend.render_chat_with_prefix(&normalized, &options, previous_prefix)?;
        (rendered, String::new(), next_prefix)
    } else {
        (frontend.render_chat(&normalized, &options)?, String::new(), None)
    };
    let images = describe_images_salted(
        &rendered.image_sources,
        processor,
        input_store,
        opts.cache_salt.as_deref().map(str::as_bytes),
    )?;
    let no_images = images.is_empty();
    let output_options;
    let output_options = if request.tool_choice == ToolChoice::None {
        let mut map = options.clone();
        map.insert("tools".into(), Value::Array(Vec::new()));
        output_options = map;
        &output_options
    } else {
        &options
    };
    let output = if raw.is_some() {
        None
    } else {
        Some(crate::model::prepare_output_state(
            config,
            frontend,
            &rendered,
            &normalized,
            output_options,
            structured,
            compiler.delimiters(),
        )?)
    };
    let prompt_closed_reasoning = output.as_ref().is_some_and(|(_, closed)| *closed);
    let mut output = output.map(|(output, _)| output);
    if request.tool_choice == ToolChoice::None
        && !request.tools.is_empty()
        && let Some(output) = output.as_mut()
    {
        output.content.strip_tool_markup = true;
    }
    let tool_syntax = config
        .contract
        .frontend
        .tools
        .as_ref()
        .map(|t| (t.kind, t.wrapping_newlines as usize, t.tag_separator.clone()));
    let has_deferred_tools = request.tools.iter().any(|tool| tool.defer_loading);
    let activated_deferred = if has_deferred_tools {
        request.activated_deferred_tools()
    } else {
        std::collections::HashSet::new()
    };
    let allows_any_tools = match &request.tool_choice {
        ToolChoice::None => false,
        ToolChoice::Allowed { tools, .. } => !tools.is_empty(),
        ToolChoice::Auto | ToolChoice::Required | ToolChoice::Named(_) => true,
    };
    let selected_tool = |tool: &super::inference::Tool| {
        if !has_deferred_tools {
            return match &request.tool_choice {
                ToolChoice::Named(name) => tool.native_name() == *name,
                ToolChoice::Allowed { tools, .. } => {
                    let native = tool.native_name();
                    tools.iter().any(|allowed| allowed == &native)
                }
                ToolChoice::None => false,
                ToolChoice::Auto | ToolChoice::Required => true,
            };
        }
        let native = tool.native_name();
        let active = !tool.defer_loading
            || activated_deferred.contains(native.as_str())
            || matches!(&request.tool_choice, ToolChoice::Named(name) if name == &native);
        if !active {
            return false;
        }
        match &request.tool_choice {
            ToolChoice::Named(name) => native == *name,
            ToolChoice::Allowed { tools, .. } => tools.iter().any(|allowed| allowed == &native),
            ToolChoice::None => false,
            ToolChoice::Auto | ToolChoice::Required => true,
        }
    };
    if let Some(out) = output.as_mut() {
        if has_deferred_tools && request.tool_choice != ToolChoice::None {
            out.content.tools = request
                .tools
                .iter()
                .filter(|tool| selected_tool(tool))
                .map(|tool| tool_definition_value(tool, frontend.prompt_encoder(), false))
                .collect();
        } else if let ToolChoice::Allowed { tools, .. } = &request.tool_choice {
            out.content.tools.retain(|entry| {
                entry
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(Value::as_str)
                    .is_some_and(|name| tools.iter().any(|allowed| allowed == name))
            });
        }
    }
    let has_active_strict_tool = allows_any_tools
        && request
            .tools
            .iter()
            .any(|tool| tool.strict && selected_tool(tool));
    let has_compilable_custom_grammar = allows_any_tools
        && tool_syntax.as_ref().is_some_and(|(kind, _, _)| {
            request.tools.iter().any(|tool| {
                selected_tool(tool)
                    && tool.grammar.as_ref().is_some_and(|g| {
                        crate::grammar::strict::compiles_custom_tool_grammar(*kind, &g.syntax)
                    })
            })
        });
    let envelope = output
        .as_ref()
        .and_then(crate::output::OutputPipeline::grammar_envelope);
    let dsml_token = output.as_ref().and_then(|o| {
        let dsml_name = deepseek_recipe_core::special_tokens::SpecialToken::Dsml.default_str();
        o.control_tokens
            .iter()
            .find(|(_, m)| m == dsml_name)
            .cloned()
    });
    let require_call = matches!(
        request.tool_choice,
        ToolChoice::Required
            | ToolChoice::Named(_)
            | ToolChoice::Allowed { required: true, .. }
    );
    let continuation = requests_continuation(
        options
            .get("continue_final_message")
            .or_else(|| frontend.template_default("continue_final_message")),
    );
    // A call requirement constrains the wire format, not the argument schema. Keep
    // completion-time validation alone when the request cannot use a tool grammar.
    let constrain_choice = require_call
        && raw.is_none()
        && opts.token_stops.is_empty()
        && !opts.ignore_eos
        && !continuation
        && tool_syntax.as_ref().is_some_and(|syntax| {
            crate::grammar::strict::compiles_forced_tool_choice(
                syntax.0,
                matches!(opts.constraint, Some(Constraint::Lark(_))),
                output.as_ref().map(|out| out.content.start),
            )
        });
    let requires_dsml_choice_grammar = frontend.prompt_encoder().renders_tool_choice()
        && require_call
        && raw.is_none()
        && !continuation
        && !request.tools.is_empty()
        && envelope.as_ref().is_some_and(|e| !e.tool_body_start)
        && tool_syntax
            .as_ref()
            .is_some_and(|(kind, _, _)| *kind == crate::model::contract::ToolParserKind::Dsml)
        && dsml_token.is_some()
        && opts.token_stops.is_empty()
        && !opts.ignore_eos
        && !matches!(opts.constraint, Some(Constraint::Lark(_)))
        && request
            .tools
            .iter()
            .filter(|tool| selected_tool(tool))
            .all(|tool| crate::grammar::strict::valid_wire_ident(&tool.native_name()));
    let active_tools: Vec<crate::grammar::strict::StrictToolSpec> = if has_active_strict_tool
        || has_compilable_custom_grammar
        || constrain_choice
        || requires_dsml_choice_grammar
    {
            request
                .tools
                .iter()
                .filter(|tool| selected_tool(tool))
                .map(|tool| crate::grammar::strict::StrictToolSpec {
                    name: tool.native_name(),
                    constraint: if tool.strict {
                        crate::grammar::strict::ToolConstraint::StrictSchema(&tool.parameters)
                    } else if let Some(grammar) = &tool.grammar {
                        crate::grammar::strict::ToolConstraint::CustomGrammar {
                            syntax: &grammar.syntax,
                            source: &grammar.source,
                        }
                    } else {
                        crate::grammar::strict::ToolConstraint::Free
                    },
                })
                .collect()
        } else {
            Vec::new()
        };
    if !active_tools.is_empty() && raw.is_some() {
        return Err("strict function tools are not supported on raw Completions".into());
    }
    let grammar = if !active_tools.is_empty() {
        use crate::grammar::strict::{AnswerConstraint, ToolGrammarPlan};
        let answer_constraint = opts.constraint.as_ref().map(|c| match c {
            Constraint::JsonObject => AnswerConstraint::JsonObject,
            Constraint::Json(schema) => AnswerConstraint::Json(schema),
            Constraint::Lark(source) => AnswerConstraint::Lark(source),
        });
        let plan = ToolGrammarPlan {
            tools: active_tools,
            syntax: tool_syntax,
            dsml_token,
            allow_undeclared: request.tool_choice == ToolChoice::Auto,
            require_call,
            single_call: !request.parallel_tool_calls,
        };
        Some(compiler.compile_presented_strict_tools(answer_constraint, envelope.as_ref(), &plan, output.as_mut().map(|o| &mut o.content))?)
    } else {
        match &opts.constraint {
            Some(Constraint::JsonObject) => Some(compiler.compile_json_schema_in(
                &serde_json::json!({"type":"object"}),
                envelope.as_ref(),
            )?),
            Some(Constraint::Json(schema)) => {
                Some(compiler.compile_json_schema_in(schema, envelope.as_ref())?)
            }
            Some(Constraint::Lark(source)) => {
                Some(compiler.compile_lark_in(source, envelope.as_ref())?)
            }
            None => None,
        }
    };
    let mut message_boundaries = rendered.message_boundaries.clone();
    let media_conditioned_ends: Vec<usize> = {
        let mut cursor = 0usize;
        images
            .iter()
            .map(|input| {
                let count = match &input.source {
                    crate::frontend::images::ImageSource::VideoClip(_) => {
                        usize::try_from(input.description.geometry.grid_thw[0]).unwrap_or(1)
                    }
                    _ => 1,
                };
                cursor += count;
                cursor - 1
            })
            .collect()
    };
    let crate::model::PreparedInput {
        tokens,
        token_expansions,
        data,
        conditioning,
        conditioned_inputs,
    } = crate::model::prepare_image_inputs(config, frontend, processor, &rendered, images)?;
    let mut expansions = token_expansions.iter().peekable();
    let mut additional = 0;
    for boundary in &mut message_boundaries {
        let original = *boundary;
        while let Some((index, count)) = expansions.peek() {
            if *index >= original { break; }
            additional += count;
            expansions.next();
        }
        *boundary += additional;
    }
    if !rendered.image_checkpoint_hints.is_empty() {
        for &index in &rendered.image_checkpoint_hints {
            let conditioned_index = media_conditioned_ends
                .get(index)
                .copied()
                .ok_or("image checkpoint hint has no prepared image")?;
            let image = conditioned_inputs
                .get(conditioned_index)
                .ok_or("image checkpoint hint has no prepared image")?;
            if image.token_span.end < tokens.len() {
                message_boundaries.push(image.token_span.end);
            }
        }
        message_boundaries.sort_unstable();
        message_boundaries.dedup();
    }
    let (mut sampling, clamped) =
        sampling_parameters_clamped(object, &config.sampling_defaults, &config.sampling_ranges)?;
    sampling.seed = sampling.seed.wrapping_add(index as u64);
    let core_parameters = config
        .contract
        .resolve_core_parameters(&opts.core_parameters)?;
    let stop_sequences = opts.token_stops.clone();
    super::stops::TokenStops::new(stop_sequences.clone(), config.contract.vocabulary)?;
    let stop_strings = opts.stops.clone();
    super::stops::validate_strings(&stop_strings, !stop_sequences.is_empty())?;
    if grammar.is_some() && !stop_sequences.is_empty() {
        return Err("structured output cannot be combined with custom token stops".into());
    }
    if grammar.is_some() && continuation {
        return Err("structured output cannot continue an existing assistant message".into());
    }
    // Token counts, warmups, and zero-limit completions resolve sampling values but never sample.
    let no_output = count_only || (raw.is_some() && opts.output_limit == Some(0));
    let mut max_new_tokens = if no_output {
        if !allow_over_context && tokens.len() > config.limits.max_sequence_tokens {
            return Err(Error::admission(
                AdmissionError::Context,
                "prompt exceeds model context",
            ));
        }
        0
    } else {
        output_limit(
            object,
            config.max_new_tokens,
            tokens.len(),
            config.limits.max_sequence_tokens,
        )?
    };
    let reasoning_cut = if let Some(budget) = opts.thinking_budget {
        let unsupported = "thinking_token_budget is not supported by this model's reasoning format";
        let output = output.as_ref().ok_or(unsupported)?;
        // A prompt that ends outside reasoning lets the model open reasoning itself (Mistral 5
        // emits `[THINK]` as its first generated token), so the cut applies unless the prompt
        // already closed reasoning in the open assistant turn. The runtime forces the close only
        // when reasoning is open at the cap; otherwise the request resumes unchanged.
        let skip = output.content.start == crate::output::tagged::OutputStart::Content
            && (config.contract.frontend.reasoning.is_none() || prompt_closed_reasoning);
        let close = if skip {
            None
        } else {
            thinking_budget_close(frontend, config, output.content.start)?
        };
        if !skip
            && close.is_none()
            && matches!(budget, super::inference::ThinkingBudget::Required(_))
        {
            return Err(unsupported.into());
        }
        if let Some(close) = close {
            (budget.tokens() < u64::from(max_new_tokens)).then(|| {
                let budget = budget.tokens() as u32;
                let after = max_new_tokens - budget;
                let mut tokens = vec![close];
                if grammar.is_none() {
                    let tail = output.reasoning_close_tail();
                    if !tail.is_empty() && tokens.len() + tail.len() < after as usize {
                        tokens.extend(tail);
                    }
                }
                max_new_tokens = budget;
                ReasoningCut {
                    close: tokens,
                    after,
                    output: Some(output.clone()),
                }
            })
        } else {
            None
        }
    } else {
        None
    };
    let thinking_loop_guard = opts
        .thinking_loop_guard
        .unwrap_or(super::ThinkingLoopGuardMode::Off);
    let thinking_loop_guard_active = thinking_loop_guard.is_enabled()
        && (!thinking_loop_guard.greedy_only() || sampling.temperature == 0.0);
    let thinking_loop_output = if thinking_loop_guard_active && reasoning_cut.is_none() {
        output.clone()
    } else {
        None
    };
    let thinking_loop_close = if thinking_loop_guard.is_close() && thinking_loop_guard_active {
        if let Some(output) = output.as_ref() {
            let skip = output.content.start == crate::output::tagged::OutputStart::Content
                && (config.contract.frontend.reasoning.is_none() || prompt_closed_reasoning);
            let close = if skip {
                None
            } else {
                thinking_budget_close(frontend, config, output.content.start)?
            };
            if let Some(close) = close {
                let mut tokens = vec![close];
                if grammar.is_none() {
                    let tail = output.reasoning_close_tail();
                    if !tail.is_empty() {
                        tokens.extend(tail);
                    }
                }
                tokens
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };
    let ignore_eos = opts.ignore_eos;
    if ignore_eos && grammar.is_some() {
        return Err("structured output cannot ignore end-of-sequence tokens".into());
    }
    let tml_guard = if grammar.is_none() && raw.is_none() {
        output
            .as_ref()
            .filter(|out| {
                out.syntax
                    .tools
                    .as_ref()
                    .is_some_and(|t| t.kind == crate::model::contract::ToolParserKind::TmlJson)
            })
            .and_then(|out| {
                let allow_tools = !request.tools.is_empty() && allows_any_tools;
                let allow_thinking = crate::frontend::tml::thinking_enabled(frontend, &options);
                let eos_ids: &[u32] = if ignore_eos { &[] } else { &config.eos_token_ids };
                crate::output::tml::TmlFrameGuard::new(
                    out.content.start,
                    &out.control_tokens,
                    eos_ids,
                    config.contract.vocabulary,
                    allow_tools,
                    allow_thinking,
                )
            })
    } else {
        None
    };
    let first_is_system = normalized
        .first()
        .is_some_and(|m| matches!(m.get("role").and_then(Value::as_str), Some("system" | "developer")));
    let min_prev_boundaries = if first_is_system { 3 } else { 2 };
    let trailing_message_mutated = raw.is_none()
        && previous_prefix
            .zip(prefix.as_ref())
            .is_some_and(|(prev, next)| prev.trailing_message_mutated(next, min_prev_boundaries));
    let starts_reasoning = output
        .as_ref()
        .is_some_and(|o| o.content.start == crate::output::tagged::OutputStart::Reasoning);
    let preserve_message_anchor = if trailing_message_mutated {
        let last_message_end = prefix
            .as_ref()
            .and_then(crate::frontend::RenderedPrefix::last_message_token_end)
            .map(|original| {
                original
                    + token_expansions
                        .iter()
                        .take_while(|&&(index, _)| index < original)
                        .map(|&(_, count)| count)
                        .sum::<usize>()
            });
        if message_boundaries.len() >= 2
            && let Some(end) = last_message_end
            && end < tokens.len()
            && message_boundaries.last() == Some(&end)
        {
            message_boundaries.pop();
        }
        true
    } else if !starts_reasoning || count_only {
        false
    } else {
        !(raw.is_none() && frontend.generation_prompt_is_prefix_invariant(&options))
    };
    let reasoning_end_markers = output
        .as_ref()
        .map(implicit_reasoning_end_markers)
        .unwrap_or_default();
    let sampling_clamps = if no_output {
        SamplingClamps::default()
    } else {
        clamped
    };
    let copy_eligible = !no_output
        && config.supports_copy_proposals()
        && no_images
        && rendered.image_sources.is_empty()
        && conditioned_inputs.is_empty()
        && data.audio_reference.is_none()
        && grammar.is_none()
        && tml_guard.is_none()
        && opts.logprobs.is_none()
        && opts.prompt_logprobs.is_none()
        && (!sampling.is_stochastic() || config.supports_stochastic_copy_proposals());
    let prediction_tokens = if copy_eligible
        && let Some(prediction) = opts.prediction.as_deref()
    {
        tokenize_prediction(frontend, prediction, DEFAULT_PREDICTION_MAX_TOKENS)
    } else {
        Vec::new()
    };
    let untrusted_spans = if opts.untrusted_image_indices.is_empty() {
        opts.untrusted_spans.clone()
    } else {
        let mut merged = opts.untrusted_spans.clone();
        for &img_idx in &opts.untrusted_image_indices {
            let image = conditioned_inputs.get(img_idx).ok_or_else(|| {
                Error::admission(
                    AdmissionError::Invalid,
                    format!(
                        "untrusted_image_indices entry {img_idx} exceeds prepared image count {}",
                        conditioned_inputs.len()
                    ),
                )
            })?;
            let start = u32::try_from(image.token_span.start).map_err(|_| {
                Error::admission(AdmissionError::Invalid, "image token span start exceeds u32")
            })?;
            let end = u32::try_from(image.token_span.end).map_err(|_| {
                Error::admission(AdmissionError::Invalid, "image token span end exceeds u32")
            })?;
            if end > start {
                merged.push([start, end]);
            }
        }
        super::overlays::canonicalize_untrusted_spans(&merged)?
    };
    super::overlays::validate_untrusted_spans_within(&untrusted_spans, tokens.len())?;
    Ok(PreparedInference {
        prompt: Prompt {
            tokens,
            prediction_tokens,
            message_boundaries,
            data,
            conditioned_inputs,
            conditioning,
            sampling,
            core_parameters,
            max_new_tokens,
            reasoning_cut,
            thinking_loop_guard,
            thinking_loop_close,
            thinking_loop_output,
            stop_sequences,
            stop_strings,
            grammar,
            reasoning_start: Some(
                output
                    .as_ref()
                    .is_some_and(|out| out.content.start == crate::output::tagged::OutputStart::Reasoning),
            ),
            reasoning_end_markers,
            reasoning_close_spelling: output
                .as_ref()
                .is_none_or(reasoning_close_spelling),
            tml_guard,
            ignore_eos,
            cache_salt: opts.cache_salt.clone(),
            cache_write_policy: opts.cache_write_policy,
            logprobs: opts.logprobs.is_some(),
            logprob_token_ids: opts
                .logprobs
                .as_ref()
                .map_or_else(Vec::new, |options| options.ids.clone()),
            prompt_logprobs: opts.prompt_logprobs.is_some(),
            prefill_only: false,
            preserve_message_anchor,
            defer_uneconomical_anchor: trailing_message_mutated,
            overlay_digest: crate::cache::OverlayDigest::default(),
            overlay_lease: None,
            untrusted_spans,
            observatory_probe: false,
            observatory_flags: Default::default(),
            tap_recorder: None,
        },
        output,
        rendered_prompt: rendered.text,
        echo,
        prefix,
        sampling_clamps,
    })
}

fn tool_definition_value(
    tool: &super::inference::Tool,
    encoder: crate::frontend::PromptEncoder,
    include_defer_loading: bool,
) -> Value {
    let base = match tool
        .namespace_description
        .as_deref()
        .filter(|s| !s.is_empty())
    {
        Some(prefix) => format!("{prefix}\n{}", tool.description),
        None => tool.description.clone(),
    };
    let description = if let Some(grammar) = &tool.grammar {
        format!(
            "{base}\nPut the complete tool input in the input string. It must match this {} grammar exactly:\n{}",
            grammar.syntax, grammar.source
        )
    } else {
        base
    };
    let mut function = serde_json::json!({
        "name": tool.native_name(),
        "description": description,
        "parameters": tool.parameters,
    });
    // TMLv0 distinguishes absent parameters from an empty object schema.
    if !tool.declared_parameters && encoder == crate::frontend::PromptEncoder::TmlV0 {
        function.as_object_mut().unwrap().remove("parameters");
    }
    if include_defer_loading {
        function["defer_loading"] = Value::Bool(true);
    }
    serde_json::json!({"type": "function", "function": function})
}

fn format_updated_tool_schemas(tools: &[Value]) -> String {
    let schemas = tools
        .iter()
        .map(|tool| {
            let function = tool.get("function").unwrap_or(tool);
            serde_json::to_string(function).unwrap_or_default()
        })
        .collect::<Vec<_>>()
        .join("\n");
    format!("### Updated Tool Schemas\n\n{schemas}")
}

fn append_message_text(message: &mut Value, section: &str) -> Result<()> {
    match &mut message["content"] {
        Value::String(text) => {
            if !text.is_empty() {
                text.push_str("\n\n");
            }
            text.push_str(section);
        }
        Value::Array(parts) => {
            parts.push(serde_json::json!({"type": "text", "text": section}));
        }
        Value::Null => {
            message["content"] = Value::String(section.to_owned());
        }
        _ => return Err("system message content must be text".into()),
    }
    Ok(())
}

fn message_text_content(content: &Value) -> Result<String> {
    match content {
        Value::String(text) => Ok(text.clone()),
        Value::Array(parts) => Ok(parts
            .iter()
            .map(|part| {
                if part["type"] != "text" {
                    return Err("system message content must be text".into());
                }
                part["text"]
                    .as_str()
                    .ok_or_else(|| "system message content must be text".into())
            })
            .collect::<Result<Vec<_>>>()?
            .join("\n\n")),
        _ => Err("system message content must be text".into()),
    }
}

fn lower_tool_additions(
    normalized: &mut Vec<Value>,
    request: &super::inference::Request,
    encoder: crate::frontend::PromptEncoder,
) -> Result<()> {
    use crate::frontend::ToolAdditionFormat;
    if !normalized
        .iter()
        .any(|message| message.get("_tool_additions").is_some())
    {
        return Ok(());
    }
    let emit_additions = !matches!(request.tool_choice, ToolChoice::None | ToolChoice::Named(_));
    let tools_by_name: std::collections::HashMap<String, &super::inference::Tool> =
        if emit_additions {
            request
                .tools
                .iter()
                .filter(|tool| tool.defer_loading)
                .map(|tool| (tool.native_name(), tool))
                .collect()
        } else {
            std::collections::HashMap::new()
        };
    let mut seen = std::collections::HashSet::<&str>::new();
    let mut index = 0usize;
    while index < normalized.len() {
        let Some(names) = normalized[index]
            .as_object_mut()
            .and_then(|object| object.remove("_tool_additions"))
        else {
            index += 1;
            continue;
        };
        let names = names
            .as_array()
            .ok_or("internal _tool_additions must be an array")?;
        let selected: Vec<Value> = if !emit_additions {
            Vec::new()
        } else {
            names
                .iter()
                .filter_map(Value::as_str)
                .filter_map(|name| tools_by_name.get_key_value(name))
                .filter(|(canonical, _)| seen.insert(canonical.as_str()))
                .map(|(_, tool)| tool_definition_value(tool, encoder, false))
                .collect()
        };
        if selected.is_empty() {
            let empty_content = normalized[index]["content"] == ""
                || normalized[index]["content"]
                    .as_array()
                    .is_some_and(Vec::is_empty);
            if empty_content {
                normalized.remove(index);
                continue;
            }
            index += 1;
            continue;
        }
        match encoder.tool_addition_format() {
            ToolAdditionFormat::SystemTools => {
                normalized[index]["tools"] = Value::Array(selected);
            }
            ToolAdditionFormat::SystemReminder => {
                let section = format_updated_tool_schemas(&selected);
                append_message_text(&mut normalized[index], &section)?;
                if index > 0 {
                    let body = message_text_content(&normalized[index]["content"])?;
                    normalized[index]["role"] = Value::String("user".into());
                    normalized[index]["content"] =
                        Value::String(format!("<system-reminder>\n{body}\n</system-reminder>"));
                }
            }
            ToolAdditionFormat::InlineSystemText => {
                let section = format_updated_tool_schemas(&selected);
                append_message_text(&mut normalized[index], &section)?;
            }
        }
        index += 1;
    }
    Ok(())
}

/// Lowers a request into the normalized messages and options its prompt encoder
/// renders, or selects its raw prompt.
pub(super) fn template_inputs<'a>(
    frontend: &Frontend,
    request: &'a super::inference::Request,
    index: usize,
) -> Result<(Vec<Value>, Option<&'a super::inference::RawPrompt>, serde_json::Map<String, Value>)> {
    use super::inference::{Constraint, Input, ToolChoice};
    let opts = &request.options;
    let preserve_prefix_choice = matches!(request.tool_choice, ToolChoice::Allowed { .. });
    // Encoders without their own tool-choice and response-format syntax receive
    // shared instruction messages.
    let shared_lowering = !frontend.prompt_encoder().renders_tool_choice();
    let (mut normalized, raw) = match &request.input {
        Input::Conversation(messages) => (
            super::inference::template_messages(
                messages,
                if shared_lowering && !preserve_prefix_choice {
                    request.tool_choice.clone()
                } else {
                    ToolChoice::Auto
                },
                &request.checkpoint_hints,
                !frontend.prompt_encoder().renders_tool_errors(),
            )?,
            None,
        ),
        Input::Raw(prompts) => (vec![], Some(&prompts[index / request.choices])),
    };
    let encoder = frontend.prompt_encoder();
    lower_tool_additions(&mut normalized, request, encoder)?;
    frontend.normalize_inline_system_messages(&mut normalized)?;
    let mut options = opts.template.clone();
    let mut system_schema = None;
    if !preserve_prefix_choice {
        match &opts.constraint {
            Some(Constraint::Json(schema)) => {
                if frontend.renders_json_schema() {
                    options.insert("json_schema".into(), schema.clone());
                } else {
                    system_schema = Some(schema.clone());
                }
            }
            Some(Constraint::JsonObject) => {
                if frontend.renders_json_object_format() || !shared_lowering {
                    options.insert("response_format".into(), "json_object".into());
                } else {
                    system_schema = Some(serde_json::json!({"type":"object"}));
                }
            }
            _ => {}
        }
    }
    if raw.is_none()
        && let Some(schema) = system_schema
    {
        super::inference::append_system_instruction(
            &mut normalized,
            &format!(
                "Return the final answer as a JSON value matching this schema. Do not wrap it in Markdown fences or add text outside the JSON value. Tool calls may precede the final answer.\nJSON schema:\n{schema}"
            ),
        )?;
    }
    let tool_choice = match request.tool_choice {
        ToolChoice::Auto | ToolChoice::Allowed { .. } | ToolChoice::None => None,
        ToolChoice::Required => Some("required"),
        ToolChoice::Named(_) => Some("auto"),
    };
    if let Some(choice) = tool_choice {
        options.insert("tool_choice".into(), choice.into());
    }
    if options.get("reasoning_effort").is_none_or(Value::is_null) {
        if let Some(effort) = opts.effort {
            options.insert(
                "reasoning_effort".into(),
                frontend
                    .resolve_effort(effort_candidates(effort))?
                    .into(),
            );
        } else if raw.is_none() {
            // The declared default is what a request that names no effort is served, which is
            // what `GetCapabilities` reports as `default_reasoning_effort`. Keep an explicit
            // JSON null intact when no replacement is inserted so it overrides any frontend
            // default during prompt encoding.
            insert_default_reasoning_effort(frontend, &mut options);
        }
    }
    frontend.check_reasoning_effort(&options)?;

    if !request.tools.is_empty() {
        let native_defer = encoder.renders_deferred_tool_flag();
        options.insert(
            "tools".into(),
            Value::Array(
                request
                    .tools
                    .iter()
                    .filter(|tool| match &request.tool_choice {
                        ToolChoice::Named(name) => tool.native_name() == *name,
                        _ => native_defer || !tool.defer_loading,
                    })
                    .map(|tool| {
                        let include_defer = native_defer
                            && tool.defer_loading
                            && !matches!(&request.tool_choice, ToolChoice::Named(_));
                        tool_definition_value(tool, encoder, include_defer)
                    })
                    .collect(),
            ),
        );
    }
    if !options.contains_key("add_generation_prompt")
        && requests_continuation(options.get("continue_final_message"))
    {
        options.insert("add_generation_prompt".into(), Value::Bool(false));
    }
    Ok((normalized, raw, options))
}

/// Levels, best first, that satisfy an abstract [`super::inference::Effort`].
pub(super) fn effort_candidates(effort: super::inference::Effort) -> &'static [&'static str] {
    use super::inference::Effort;
    match effort {
        Effort::Minimal => &["minimal", "low", "medium", "high", "xhigh", "max"],
        Effort::Low => &["low", "minimal", "medium", "high", "xhigh", "max"],
        Effort::Medium => &["medium", "high", "low", "xhigh", "max", "minimal"],
        Effort::High => &["high", "medium", "max", "xhigh", "low", "minimal"],
        Effort::Max => &["max", "xhigh", "high", "medium", "low", "minimal"],
    }
}

/// Applies a requested `reasoning_effort` name to a turn's template options.
///
/// Standard levels resolve to the first level the loaded core accepts, and `none` disables
/// thinking through `enable_thinking`. Other names pass through for the encoder or the
/// core-declared vocabulary to accept or reject.
pub(super) fn apply_reasoning_effort(
    frontend: &Frontend,
    template: &mut Map<String, Value>,
    requested: &str,
) -> Result<()> {
    use super::inference::Effort;
    let candidates: &[&str] = match requested {
        "none" => {
            insert_effort_level(template, "none");
            return Ok(());
        }
        "minimal" => effort_candidates(Effort::Minimal),
        "low" => effort_candidates(Effort::Low),
        "medium" => effort_candidates(Effort::Medium),
        "high" => effort_candidates(Effort::High),
        "xhigh" => &["xhigh", "max", "high", "medium", "low", "minimal"],
        "max" => effort_candidates(Effort::Max),
        other => {
            insert_effort_level(template, other);
            return Ok(());
        }
    };
    let level = frontend.resolve_effort(candidates)?;
    insert_effort_level(template, level);
    Ok(())
}

/// Writes the resolved `reasoning_effort` a request is served: `none` disables thinking, and
/// every other level names the option.
fn insert_effort_level(template: &mut Map<String, Value>, level: &str) {
    if level == "none" {
        template.insert("enable_thinking".into(), false.into());
    } else {
        template.insert("reasoning_effort".into(), level.into());
    }
}

/// Adds the core-declared default `reasoning_effort` to a turn's template options.
///
/// A request that names no effort is served the level `GetCapabilities` reports as
/// `default_reasoning_effort`. A request that already disabled thinking names `none`, which no
/// level expresses, so the default is left out rather than restoring the effort it turned off.
pub(in crate::server) fn insert_default_reasoning_effort(
    frontend: &Frontend,
    template: &mut Map<String, Value>,
) {
    if template.get("enable_thinking") == Some(&Value::Bool(false)) {
        return;
    }
    if let Some(default) = frontend
        .declared_reasoning_effort()
        .map(|declared| declared.default_value.as_str())
        .filter(|default| !default.is_empty())
    {
        insert_effort_level(template, default);
    }
}

pub(super) fn thinking_budget_close(
    frontend: &Frontend,
    config: &ModelConfig,
    start: crate::output::tagged::OutputStart,
) -> Result<Option<u32>> {
    use crate::model::contract::ReasoningParserKind;
    use crate::output::tagged::OutputStart;
    let Some(syntax) = &config.contract.frontend.reasoning else {
        return Ok(None);
    };
    let supported_start = matches!(start, OutputStart::Reasoning | OutputStart::Content)
        || (matches!(start, OutputStart::RecipientFrame | OutputStart::RecipientHeader)
            && syntax.kind == ReasoningParserKind::ContentHeaders);
    if !supported_start {
        return Ok(None);
    }
    let close = frontend.encode(&syntax.close, false)?;
    Ok(match close.as_slice() {
        [close] => Some(*close),
        _ => None,
    })
}

fn output_limit(
    object: &Map<String, Value>,
    configured: u32,
    prompt: usize,
    context: usize,
) -> Result<u32> {
    let remaining = context.saturating_sub(prompt);
    let requested = object
        .get("max_completion_tokens")
        .filter(|v| !v.is_null())
        .or_else(|| object.get("max_tokens").filter(|v| !v.is_null()));
    let limit = match requested {
        Some(value) => value
            .as_u64()
            .ok_or("output limit must be a nonnegative integer")?,
        None => {
            if remaining == 0 {
                return Err(Error::admission(
                    AdmissionError::Context,
                    if prompt > context {
                        format!(
                            "prompt of {prompt} tokens exceeds this server's context of {context} tokens"
                        )
                    } else {
                        format!(
                            "prompt of {prompt} tokens fills this server's context of {context} tokens, leaving no room for output tokens"
                        )
                    },
                ));
            }
            (configured as usize).min(remaining) as u64
        }
    };
    let max_new_tokens = u32::try_from(limit).map_err(|error| {
        Error::Admission(AdmissionError::Invalid(Failure::caused_by(
            "output limit exceeds uint32",
            error,
        )))
    })?;
    if max_new_tokens == 0 || max_new_tokens > i32::MAX as u32 {
        return Err("output limit must be between 1 and 2147483647 tokens".into());
    }
    if prompt
        .checked_add(max_new_tokens as usize)
        .is_none_or(|count| count > context)
    {
        return Err(Error::admission(
            AdmissionError::Context,
            format!(
                "prompt of {prompt} tokens plus an output limit of {max_new_tokens} tokens exceeds this server's context of {context} tokens"
            ),
        ));
    }
    Ok(max_new_tokens)
}

fn requests_continuation(value: Option<&Value>) -> bool {
    value.is_some_and(|value| {
        value == &Value::Bool(true) || value.as_str().is_some_and(|field| !field.is_empty())
    })
}

/// `sampling_parameters_clamped` without clamp reporting, for callers that only need the
/// effective values.
#[cfg(test)]
pub(super) fn sampling_parameters(
    object: &Map<String, Value>,
    defaults: &SamplingParameters,
    ranges: &SamplingRanges,
) -> Result<SamplingParameters> {
    Ok(sampling_parameters_clamped(object, defaults, ranges)?.0)
}

/// Resolves a request's effective sampling parameters and reports which explicit finite
/// values lay outside the core's declared bound.
fn sampling_parameters_clamped(
    object: &Map<String, Value>,
    defaults: &SamplingParameters,
    ranges: &SamplingRanges,
) -> Result<(SamplingParameters, SamplingClamps)> {
    ranges.validate(defaults)?;
    let top_k = ranges
        .top_k
        .unwrap_or_else(|| SamplingRange::fixed(defaults.top_k));
    let mut clamps = SamplingClamps::default();
    let sampling = SamplingParameters {
        seed: integer(object, "seed", defaults.seed)?,
        temperature: sampling_number(
            object,
            SamplingParameter::Temperature,
            defaults.temperature,
            ranges.temperature,
            &mut clamps,
        )?,
        top_p: sampling_number(
            object,
            SamplingParameter::TopP,
            defaults.top_p,
            ranges.top_p,
            &mut clamps,
        )?,
        min_p: sampling_number(
            object,
            SamplingParameter::MinP,
            defaults.min_p,
            ranges.min_p,
            &mut clamps,
        )?,
        repetition_penalty: sampling_number(
            object,
            SamplingParameter::RepetitionPenalty,
            defaults.repetition_penalty,
            ranges.repetition_penalty,
            &mut clamps,
        )?,
        presence_penalty: sampling_number(
            object,
            SamplingParameter::PresencePenalty,
            defaults.presence_penalty,
            ranges.presence_penalty,
            &mut clamps,
        )?,
        frequency_penalty: sampling_number(
            object,
            SamplingParameter::FrequencyPenalty,
            defaults.frequency_penalty,
            ranges.frequency_penalty,
            &mut clamps,
        )?,
        top_k: object
            .get("top_k")
            .filter(|value| !value.is_null())
            .map(|value| {
                value
                    .as_i64()
                    .map(i128::from)
                    .or_else(|| value.as_u64().map(i128::from))
                    .map(|v| {
                        if !(i128::from(top_k.min)..=i128::from(top_k.max)).contains(&v) {
                            clamps.insert(SamplingParameter::TopK);
                        }
                        v.clamp(i128::from(top_k.min), i128::from(top_k.max)) as i32
                    })
                    .ok_or("top_k must be an integer")
            })
            .transpose()?
            .unwrap_or(defaults.top_k),
    };
    sampling.validate()?;
    Ok((sampling, clamps))
}

fn sampling_number(
    object: &Map<String, Value>,
    parameter: SamplingParameter,
    default: f32,
    range: Option<SamplingRange<f32>>,
    clamps: &mut SamplingClamps,
) -> Result<f32> {
    let range = range.unwrap_or_else(|| SamplingRange::fixed(default));
    let (min, max) = (f64::from(range.min), f64::from(range.max));
    object
        .get(parameter.name())
        .filter(|value| !value.is_null())
        .map(|value| {
            value
                .as_f64()
                .filter(|v| v.is_finite())
                .map(|v| {
                    let effective = v.clamp(min, max) as f32;
                    let effective = if effective == 0.0 { 0.0 } else { effective };
                    // JSON decimals can differ from their FP32 bound on widening.
                    // Count policy changes, not ordinary FP32 representation loss.
                    if effective != v as f32 {
                        clamps.insert(parameter);
                    }
                    effective
                })
                .ok_or_else(|| {
                    Error::admission(
                        AdmissionError::Invalid,
                        format!("{} must be a finite number", parameter.name()),
                    )
                })
        })
        .unwrap_or(Ok(default))
}

fn integer(object: &Map<String, Value>, name: &str, default: u64) -> Result<u64> {
    object
        .get(name)
        .map(|v| {
            v.as_u64().ok_or_else(|| {
                Error::admission(
                    AdmissionError::Invalid,
                    format!("{name} must be a nonnegative integer"),
                )
            })
        })
        .unwrap_or(Ok(default))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn png_data_url(width: u32, height: u32) -> String {
        let mut info = png::Info::with_size(width, height);
        info.color_type = png::ColorType::Rgb;
        info.bit_depth = png::BitDepth::Eight;
        let mut bytes = vec![];
        {
            let encoder = png::Encoder::with_info(&mut bytes, info).unwrap();
            let mut writer = encoder.write_header().unwrap();
            writer
                .write_image_data(&vec![255; width as usize * height as usize * 3])
                .unwrap();
        }
        format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(bytes)
        )
    }

    #[test]
    fn ignored_strict_tools_still_require_compiler_admissible_schemas() {
        use crate::server::inference::{Input, Options, Request, Tool};

        let compiler = crate::grammar::GrammarCompiler::new(
            &crate::grammar::tests::byte_tokenizer(),
            320,
            &[256, 257],
            &[],
        )
        .unwrap();
        let tool = |name: &str, parameters: Value| Tool {
            name: name.into(),
            namespace: None,
            namespace_description: None,
            description: String::new(),
            parameters,
            raw_parameters: None,
            declared_parameters: true,
            defer_loading: false,
            strict: true,
            custom: false,
            grammar: None,
        };
        let selected = tool(
            "selected",
            serde_json::json!({
                "type": "object",
                "additionalProperties": false
            }),
        );
        let invalid = tool(
            "ignored",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "n": {"type": "integer", "minimum": 5, "maximum": 1}
                },
                "required": ["n"],
                "additionalProperties": false
            }),
        );

        for tool_choice in [
            ToolChoice::None,
            ToolChoice::Named("selected".into()),
        ] {
            let mut request = Request {
                input: Input::Conversation(Vec::new()),
                checkpoint_hints: Vec::new(),
                options: Options::default(),
                tools: vec![selected.clone()],
                tool_choice,
                parallel_tool_calls: true,
                choices: 1,
            };
            assert!(compile_strict_validators(&compiler, &request).is_ok());
            request.tools.push(invalid.clone());
            assert!(compile_strict_validators(&compiler, &request).is_err());
            request.tools = vec![selected.clone(), selected.clone()];
            assert!(compile_strict_validators(&compiler, &request).err().unwrap().to_string().contains("ambiguous strict tool name"));
            for reverse in [false, true] {
                let loose = Tool { strict: false, ..selected.clone() };
                request.tools = vec![loose, selected.clone()];
                if reverse { request.tools.reverse(); }
                assert!(compile_strict_validators(&compiler, &request).err().unwrap().to_string().contains("ambiguous strict tool name"));
            }
        }
    }

    #[test]
    fn image_history_can_exceed_feature_storage_but_remains_context_bounded() {
        use crate::frontend::images::{ImageLimits, ImageSettings};
        let initial = ImageProcessor::load(ImageSettings::Deepseek4 {}, ImageLimits::default()).unwrap();
        let geometry = initial.geometry(1075, 1521).unwrap();
        let vision = crate::model::VisionCapabilities { feature_slots: 1, max_images: 1,
            features_per_request: geometry.tokens, patches_per_feature: 9,
            patch_capacities: vec![geometry.patches],
            patch_features: 0, };
        let context = 2 * geometry.tokens + 64;
        let limits = crate::server::config::image_limits(&vision, context).unwrap();
        let processor = ImageProcessor::load(ImageSettings::Deepseek4 {}, limits).unwrap();
        let url = png_data_url(1075, 1521);
        let images = describe_images(&[url.clone(), url.clone()], Some(&processor), None).unwrap();
        assert_eq!(images.len(), 2);
        assert!(images.iter().map(|image| image.description.geometry.tokens).sum::<usize>()
            > vision.features_per_request);
        assert_eq!(processor.preparation_counts().prepared_images, 0);
        let error = describe_images(&[url.clone(), url.clone(), url.clone()], Some(&processor), None).unwrap_err();
        assert!(error.to_string().contains(&format!("max_image_tokens_per_prompt is {context}")));
        let constrained = ImageProcessor::load(ImageSettings::Deepseek4 {}, ImageLimits {
            max_patches_per_image: geometry.patches - 9, ..limits
        }).unwrap();
        assert!(describe_images(&[url], Some(&constrained), None).unwrap_err().to_string()
            .contains("max_image_tokens_per_image"));
    }

    #[test]
    fn image_budget_rejections_report_the_whole_request_in_tokens_and_name_the_overrun() {
        use crate::frontend::images::{ImageLimits, ImageProcessor, ImageSettings};
        // DeepSeek merges nine 14-px patches into one image token.
        let page = ImageProcessor::load(ImageSettings::Deepseek4 {}, ImageLimits::default())
            .unwrap()
            .geometry(1075, 1521)
            .unwrap();
        let small = ImageProcessor::load(ImageSettings::Deepseek4 {}, ImageLimits::default())
            .unwrap()
            .geometry(200, 200)
            .unwrap();
        assert_eq!(page.patches, page.tokens * 9);
        let budget = 4 * page.tokens;
        let processor = ImageProcessor::load(
            ImageSettings::Deepseek4 {},
            ImageLimits {
                max_total_patches: budget * 9,
                max_patches_per_image: page.patches,
                patches_per_feature: 9,
                ..ImageLimits::default()
            },
        )
        .unwrap();
        let four = vec![png_data_url(1075, 1521); 4];
        assert_eq!(describe_images(&four, Some(&processor), None).unwrap().len(), 4);

        // Five pages: the fifth crosses the budget; the total covers all five.
        let five = vec![png_data_url(1075, 1521); 5];
        let error = describe_images(&five, Some(&processor), None).map(|images| images.len()).unwrap_err();
        assert!(matches!(error, Error::Admission(AdmissionError::Image(_))));
        let message = error.to_string();
        assert!(
            message.contains(&format!(
                "first 5 of 5 images need {} image tokens ({} patches); max_image_tokens_per_prompt is {budget} ({} patches)",
                5 * page.tokens,
                5 * page.patches,
                budget * 9
            )),
            "{message}"
        );
        assert!(
            message.contains(&format!("image 5 of 5 (1075x1521 px, {} tokens) crosses the budget", page.tokens)),
            "{message}"
        );

        // The loop short-circuits at the first crossing image, reporting the sum observed
        // through that image without decoding any remaining images.
        let crossing = |costs: &[usize]| {
            let mut sum = 0;
            costs.iter().position(|cost| { sum += cost; sum > budget }).unwrap() + 1
        };
        let mut mixed = vec![png_data_url(200, 200); 10];
        mixed.extend(five.iter().cloned());
        let mut costs = vec![small.tokens; 10];
        costs.extend([page.tokens; 5]);
        let mut patch_costs = vec![small.patches; 10];
        patch_costs.extend([page.patches; 5]);
        let forward = describe_images(&mixed, Some(&processor), None).map(|images| images.len()).unwrap_err().to_string();
        let forward_crossing = crossing(&costs);
        let forward_patches: usize = patch_costs[..forward_crossing].iter().sum();
        mixed.reverse();
        costs.reverse();
        patch_costs.reverse();
        let reverse = describe_images(&mixed, Some(&processor), None).map(|images| images.len()).unwrap_err().to_string();
        let reverse_crossing = crossing(&costs);
        let reverse_patches: usize = patch_costs[..reverse_crossing].iter().sum();
        assert_ne!(forward_crossing, reverse_crossing);
        assert!(
            forward.contains(&format!(
                "first {forward_crossing} of 15 images need {} image tokens ({forward_patches} patches)",
                processor.limits().tokens(forward_patches)
            )),
            "{forward}"
        );
        assert!(
            reverse.contains(&format!(
                "first {reverse_crossing} of 15 images need {} image tokens ({reverse_patches} patches)",
                processor.limits().tokens(reverse_patches)
            )),
            "{reverse}"
        );
        assert!(forward.contains(&format!("image {forward_crossing} of 15 (1075x1521 px")), "{forward}");
        assert!(reverse.contains(&format!("image {reverse_crossing} of 15 (1075x1521 px")), "{reverse}");

        // Single-image limits name the observed size and the limit in effect: a square image
        // normalizes to more tokens than one page, which is this processor's per-image cap.
        let oversized = describe_images(&[png_data_url(2000, 2000)], Some(&processor), None)
            .map(|_| ())
            .unwrap_err()
            .to_string();
        assert!(oversized.contains("max_image_tokens_per_image is"), "{oversized}");
        let processor = ImageProcessor::load(
            ImageSettings::Deepseek4 {},
            ImageLimits { max_input_pixels: 1000, ..ImageLimits::default() },
        )
        .unwrap();
        let pixels = describe_images(&[png_data_url(40, 40)], Some(&processor), None)
            .map(|_| ())
            .unwrap_err()
            .to_string();
        assert!(pixels.contains("image is 40x40 px; max_image_pixels is 1000"), "{pixels}");
    }
    #[test]
    fn gif_data_url_is_decoded_and_described() {
        use crate::frontend::images::{ImageLimits, ImageSettings};
        let encoded = include_bytes!("../../../tests/frontend/gif-inputs/frame-offset.gif");
        let url = format!(
            "data:image/gif;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(encoded)
        );
        let processor = ImageProcessor::load(ImageSettings::Moonvit {}, ImageLimits::default()).unwrap();
        let images = describe_images(&[url], Some(&processor), None).unwrap();
        assert_eq!(images.len(), 1);
        assert_eq!((images[0].description.width, images[0].description.height), (20, 12));
        let error = describe_images(&["data:image/gif;base64,AA==".into()], Some(&processor), None)
            .unwrap_err()
            .to_string();
        assert!(error.contains("invalid GIF"), "{error}");
    }

    #[test]
    fn source_cache_coalesces_decoding_and_preserves_media_validation() {
        use crate::frontend::images::{ImageLimits, ImageSettings};
        use flare_selene::input::{DiskBudget, InputStore};
        use std::sync::{Arc, Barrier};

        let processor = ImageProcessor::load(ImageSettings::Deepseek4 {}, ImageLimits::default()).unwrap();
        let store = InputStore::start(2 << 20, None, DiskBudget::new(0, 0)).unwrap();
        let source = png_data_url(200, 200);
        let barrier = Arc::new(Barrier::new(4));
        std::thread::scope(|scope| {
            let handles = (0..4).map(|_| {
                let barrier = barrier.clone();
                let processor = &processor;
                let store = &store;
                let source = &source;
                scope.spawn(move || {
                    barrier.wait();
                    describe_images(std::slice::from_ref(source), Some(processor), Some(store))
                        .unwrap()[0].description.clone()
                })
            }).collect::<Vec<_>>();
            let descriptions = handles.into_iter().map(|handle| handle.join().unwrap()).collect::<Vec<_>>();
            assert!(descriptions.windows(2).all(|pair| pair[0] == pair[1]));
        });
        assert_eq!(processor.preparation_counts().decoded_images, 1);
        assert_eq!(processor.preparation_counts().prepared_images, 0);
        let invalid = source.replacen("image/png", "image/jpeg", 1);
        assert!(describe_images(&[invalid], Some(&processor), Some(&store)).is_err());

        let restricted = ImageProcessor::load(
            ImageSettings::Deepseek4 {},
            ImageLimits { max_input_pixels: 1000, ..ImageLimits::default() },
        ).unwrap();
        let error = describe_images(&[source], Some(&restricted), Some(&store)).unwrap_err();
        assert!(error.to_string().contains("max_image_pixels is 1000"), "{error}");
    }

    #[test]
    fn describe_images_short_circuits_on_overrun_without_caching_rejected_images() {
        use crate::frontend::images::{ImageEncoding, ImageLimits, ImageSettings};
        use flare_selene::input::{DiskBudget, InputStore};

        let base = ImageProcessor::load(ImageSettings::Deepseek4 {}, ImageLimits::default()).unwrap();
        let small = base.geometry(200, 200).unwrap();
        let page = base.geometry(1075, 1521).unwrap();
        let budget_patches = small.patches + page.patches - 1;
        let processor = ImageProcessor::load(
            ImageSettings::Deepseek4 {},
            ImageLimits {
                max_total_patches: budget_patches,
                max_patches_per_image: page.patches,
                patches_per_feature: 9,
                ..ImageLimits::default()
            },
        )
        .unwrap();
        let store = InputStore::start(2 << 20, None, DiskBudget::new(0, 0)).unwrap();

        let small_url = png_data_url(200, 200);
        let page_url = png_data_url(1075, 1521);
        let trailing_invalid = "data:image/png;base64,not-valid-base64!!!".to_owned();
        let error = describe_images(
            &[small_url.clone(), page_url.clone(), trailing_invalid],
            Some(&processor),
            Some(&store),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("image 2 of 3"), "{error}");
        // Item 10 Pass-1 peeks header dimensions and short-circuits on image 2 before any full
        // pixel decode and before touching trailing_invalid.
        assert_eq!(processor.preparation_counts().decoded_images, 0);

        // The overrun image is never cached in input_store; trailing images are never decoded.
        let overrun_encoded = base64::engine::general_purpose::STANDARD
            .decode(page_url.strip_prefix("data:image/png;base64,").unwrap())
            .unwrap();
        let overrun_key = processor.source_identity(ImageEncoding::Png, &overrun_encoded);
        assert!(store.get_blocking(overrun_key, false).is_none());

        // Concurrent multi-image requests coalesce decoding under InputStore::source_guard.
        let coalesce_processor =
            ImageProcessor::load(ImageSettings::Deepseek4 {}, ImageLimits::default()).unwrap();
        let coalesce_store = InputStore::start(2 << 20, None, DiskBudget::new(0, 0)).unwrap();
        let img_a = png_data_url(160, 120);
        let img_b = png_data_url(180, 140);
        let batch = vec![img_a, img_b];
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for _ in 0..4 {
                let batch = &batch;
                let processor = &coalesce_processor;
                let store = &coalesce_store;
                handles.push(scope.spawn(move || {
                    describe_images(batch, Some(processor), Some(store)).unwrap()
                }));
            }
            for handle in handles {
                assert_eq!(handle.join().unwrap().len(), 2);
            }
        });
        assert_eq!(coalesce_processor.preparation_counts().decoded_images, 2);
    }

    #[test]
    fn item2_owner_salt_isolates_input_store_entries() {
        use crate::frontend::images::{ImageLimits, ImageSettings};
        use flare_selene::input::{DiskBudget, InputStore};
        let processor = ImageProcessor::load(
            ImageSettings::Deepseek4 {},
            ImageLimits::default(),
        )
        .unwrap();
        let store = InputStore::start(2 << 20, None, DiskBudget::new(0, 0)).unwrap();
        let source = png_data_url(64, 64);
        // Owner A populates the InputStore.
        let _ = describe_images_salted(
            std::slice::from_ref(&source),
            Some(&processor),
            Some(&store),
            Some(b"owner-alice"),
        )
        .unwrap();
        assert_eq!(processor.preparation_counts().decoded_images, 1);
        // Same owner A gets a cache hit (no extra decode).
        let _ = describe_images_salted(
            std::slice::from_ref(&source),
            Some(&processor),
            Some(&store),
            Some(b"owner-alice"),
        )
        .unwrap();
        assert_eq!(processor.preparation_counts().decoded_images, 1);
        // Distinct owner B must NOT share owner A's InputStore entry (decoded_images increments).
        let _ = describe_images_salted(
            std::slice::from_ref(&source),
            Some(&processor),
            Some(&store),
            Some(b"owner-bob"),
        )
        .unwrap();
        assert_eq!(processor.preparation_counts().decoded_images, 2);
    }

    #[test]
    fn omitted_output_limit_uses_remaining_context_and_explicit_limits_win() {
        let limit = |value: Value, configured, prompt| {
            output_limit(value.as_object().unwrap(), configured, prompt, 262144)
        };
        assert_eq!(limit(serde_json::json!({}), 262144, 144).unwrap(), 262000);
        assert_eq!(
            limit(serde_json::json!({"max_tokens":null}), 262144, 144).unwrap(),
            262000
        );
        assert_eq!(limit(serde_json::json!({}), 1024, 144).unwrap(), 1024);
        assert_eq!(limit(serde_json::json!({}), 1024, 262140).unwrap(), 4);
        assert_eq!(
            limit(serde_json::json!({"max_tokens":4096}), 1024, 144).unwrap(),
            4096
        );
        assert_eq!(
            limit(
                serde_json::json!({"max_tokens":32,"max_completion_tokens":64}),
                262144,
                144
            )
            .unwrap(),
            64
        );
        assert_eq!(
            limit(
                serde_json::json!({"max_tokens":32,"max_completion_tokens":null}),
                262144,
                144
            )
            .unwrap(),
            32
        );
        for body in [
            serde_json::json!({"max_tokens":0}),
            serde_json::json!({"max_tokens":-1}),
            serde_json::json!({"max_tokens":262144}),
            serde_json::json!({"max_tokens":"32"}),
        ] {
            assert!(limit(body, 262144, 144).is_err());
        }
        for (body, prompt) in [
            (serde_json::json!({"max_tokens":0}), 144),
            (serde_json::json!({"max_completion_tokens":0}), 262144),
        ] {
            let error = limit(body, 262144, prompt).unwrap_err();
            assert!(!matches!(error, Error::Admission(AdmissionError::Context(_))), "{error:?}");
            assert!(
                error.to_string().contains("output limit must be between 1 and 2147483647 tokens"),
                "{error}"
            );
        }
        for body in [
            serde_json::json!({}),
            serde_json::json!({"max_tokens":null}),
            serde_json::json!({"max_completion_tokens":null}),
        ] {
            let filled = limit(body.clone(), 262144, 262144).unwrap_err();
            assert!(matches!(filled, Error::Admission(AdmissionError::Context(_))), "{filled:?}");
            assert!(
                filled.to_string().contains("fills this server's context of 262144 tokens, leaving no room for output tokens"),
                "{filled}"
            );
            let exceeded = limit(body, 262144, 262145).unwrap_err();
            assert!(matches!(exceeded, Error::Admission(AdmissionError::Context(_))), "{exceeded:?}");
            assert!(
                exceeded.to_string().contains("prompt of 262145 tokens exceeds this server's context of 262144 tokens"),
                "{exceeded}"
            );
        }
        let explicit_overflow = limit(serde_json::json!({"max_tokens":1}), 262144, 262144).unwrap_err();
        assert!(
            matches!(explicit_overflow, Error::Admission(AdmissionError::Context(_))),
            "{explicit_overflow:?}"
        );
    }
    #[test]
    fn absent_sampling_ranges_fix_distribution_parameters_and_preserve_seed() {
        let defaults = SamplingParameters {
            seed: 123,
            temperature: 1.,
            top_p: 0.95,
            top_k: -1,
            ..SamplingParameters::default()
        };
        let ranges = SamplingRanges::default();
        let empty = sampling_parameters(&Map::new(), &defaults, &ranges).unwrap();
        assert_eq!(empty.top_k, -1);
        assert_eq!(empty.temperature, 1.);
        let values = serde_json::json!({"seed":0,"temperature":0.,"top_p":1,"top_k":0,
            "min_p":1.,"repetition_penalty":0.,"presence_penalty":-3.,"frequency_penalty":9.});
        let explicit = sampling_parameters(values.as_object().unwrap(), &defaults, &ranges).unwrap();
        assert_eq!(explicit.seed, 0);
        assert_eq!(explicit.values(), defaults.values());
        assert_eq!(explicit.top_k, defaults.top_k);
        assert_eq!(defaults.seed, 123);
        assert_eq!(defaults.temperature, 1.);
    }

    #[test]
    fn sampling_clamps_at_inclusive_model_bounds_before_validation_and_narrowing() {
        let defaults = SamplingParameters::default();
        let ranges = SamplingRanges {
            temperature: Some(SamplingRange { min: 0.5, max: 1.5 }),
            top_p: Some(SamplingRange { min: 0.5, max: 1. }),
            min_p: Some(SamplingRange { min: 0., max: 0.5 }),
            repetition_penalty: Some(SamplingRange { min: 0.5, max: 2. }),
            presence_penalty: Some(SamplingRange { min: -2., max: 2. }),
            frequency_penalty: Some(SamplingRange { min: -1., max: 1. }),
            top_k: Some(SamplingRange { min: 1, max: 100 }),
        };
        for (value, top_k, expected, expected_k) in [
            (
                -1e100,
                serde_json::json!(i64::MIN),
                [0.5, 0.5, 0., 0.5, -2., -1.],
                1,
            ),
            (
                1e100,
                serde_json::json!(u64::MAX),
                [1.5, 1., 0.5, 2., 2., 1.],
                100,
            ),
            (0.5, serde_json::json!(50), [0.5; 6], 50),
        ] {
            let body = serde_json::json!({"seed":u64::MAX,"temperature":value,"top_p":value,
                "min_p":value,"repetition_penalty":value,"presence_penalty":value,"frequency_penalty":value,"top_k":top_k});
            let result = sampling_parameters(body.as_object().unwrap(), &defaults, &ranges).unwrap();
            assert_eq!(result.values(), expected);
            assert_eq!(result.top_k, expected_k);
            assert_eq!(result.seed, u64::MAX);
        }
    }

    #[test]
    fn explicit_zero_temperature_requires_declared_range_and_otherwise_clamps_to_default() {
        let defaults = SamplingParameters {
            temperature: 1.0,
            ..SamplingParameters::default()
        };
        let without_range = SamplingRanges::default();
        let clamped =
            sampling_parameters(serde_json::json!({"temperature": 0.0}).as_object().unwrap(),
                &defaults, &without_range)
                .unwrap();
        assert_eq!(clamped.temperature, defaults.temperature);

        let with_range = SamplingRanges {
            temperature: Some(SamplingRange { min: 0.0, max: 2.0 }),
            ..SamplingRanges::default()
        };
        let greedy =
            sampling_parameters(serde_json::json!({"temperature": 0.0}).as_object().unwrap(),
                &defaults, &with_range)
                .unwrap();
        assert_eq!(greedy.temperature, 0.0);
        greedy.validate().unwrap();
        assert!(!greedy.is_stochastic());
    }

    #[test]
    fn negative_zero_temperature_normalizes_to_positive_zero_in_range() {
        let defaults = SamplingParameters {
            temperature: 1.0,
            ..SamplingParameters::default()
        };
        let ranges = SamplingRanges {
            temperature: Some(SamplingRange { min: 0.0, max: 2.0 }),
            ..SamplingRanges::default()
        };
        let greedy = sampling_parameters(
            serde_json::json!({"temperature": -0.0})
                .as_object()
                .unwrap(),
            &defaults,
            &ranges,
        )
        .unwrap();
        assert_eq!(greedy.temperature, 0.0);
        assert!(!greedy.temperature.is_sign_negative());
        greedy.validate().unwrap();
        assert!(!greedy.is_stochastic());
    }

    #[test]
    fn sampling_rejects_nonnumeric_values_and_fractional_top_k() {
        for body in [
            serde_json::json!({"temperature":"0.5"}),
            serde_json::json!({"temperature":false}),
            serde_json::json!({"top_k":1.5}),
            serde_json::json!({"seed":-1}),
        ] {
            assert!(
                sampling_parameters(
                    body.as_object().unwrap(),
                    &SamplingParameters::default(),
                    &SamplingRanges::default()
                )
                .is_err()
            );
        }
    }

    #[test]
    fn rfc2397_image_data_url_parsing_and_limits() {
        use crate::frontend::images::{ImageEncoding, ImageLimits, ImageSettings};

        // Case-insensitive scheme, MIME types, optional MIME parameters, image/jpg alias,
        // and whitespace-wrapped base64 payloads.
        assert_eq!(
            parse_image_data_url("DATA:IMAGE/PNG;BASE64,AA=="),
            Some(("AA==", ImageEncoding::Png))
        );
        assert_eq!(
            parse_image_data_url("DATA:IMAGE/JPEG;CHARSET=UTF-8;BASE64,AA=="),
            Some(("AA==", ImageEncoding::Jpeg))
        );
        assert_eq!(
            parse_image_data_url("data:image/jpg;charset=utf-8;name=scan.jpg;base64,AA=="),
            Some(("AA==", ImageEncoding::Jpeg))
        );
        assert_eq!(
            parse_image_data_url("Data:Image/WebP;Base64,AA=="),
            Some(("AA==", ImageEncoding::Webp))
        );
        assert_eq!(
            parse_image_data_url("data:image/gif;charset=binary;base64,AA=="),
            Some(("AA==", ImageEncoding::Gif))
        );

        // Reject missing ;base64, trailing or post-base64 segments, malformed parameters,
        // unsupported MIME types, non-data URLs, and non-ASCII headers without panicking.
        for bad in [
            "data: image/png;base64,AA==",
            "data:image/png,AA==",
            "data:image/png;base64;charset=utf-8,AA==",
            "data:image/png;base64;base64,AA==",
            "data:image/png;base64;,AA==",
            "data:image/png;;base64,AA==",
            "data:image/png;=utf-8;base64,AA==",
            "data:image/png;charset=;base64,AA==",
            "data:image/png;bogus;base64,AA==",
            "data:image/png;bad key=val;base64,AA==",
            "data:image/svg+xml;base64,AA==",
            "https://example.com/image.png",
            "data:image/png;base64",
            "ééééé,AA==",
        ] {
            assert_eq!(parse_image_data_url(bad), None, "expected None for {bad:?}");
        }

        // End-to-end describe_images with uppercase header, MIME parameter, and line-wrapped base64.
        let base_png = png_data_url(32, 32);
        let raw_b64 = base_png.strip_prefix("data:image/png;base64,").unwrap();
        let wrapped_b64 = raw_b64
            .as_bytes()
            .chunks(16)
            .map(|chunk| std::str::from_utf8(chunk).unwrap())
            .collect::<Vec<_>>()
            .join("\r\n  ");
        let wrapped_url = format!("DATA:IMAGE/PNG;CHARSET=UTF-8;BASE64,{wrapped_b64}\r\n");
        let processor =
            ImageProcessor::load(ImageSettings::Deepseek4 {}, ImageLimits::default()).unwrap();
        let images = describe_images(&[wrapped_url.clone()], Some(&processor), None).unwrap();
        assert_eq!(images.len(), 1);
        assert_eq!((images[0].description.width, images[0].description.height), (32, 32));

        // image/jpg alias routes to the JPEG decoder rather than failing data-URL admission.
        let jpg_err = describe_images(
            &["DATA:IMAGE/JPG;CHARSET=UTF-8;BASE64,AA==\n".into()],
            Some(&processor),
            None,
        )
        .unwrap_err()
        .to_string();
        assert!(
            !jpg_err.contains("requires a base64"),
            "image/jpg should pass data-URL admission and reach JPEG decode, got: {jpg_err}"
        );

        // Heavily whitespace-padded small payload decodes without eagerly allocating max_b64_bytes.
        let padded_url = format!(
            "DATA:IMAGE/PNG;BASE64,{}{}{}",
            " \r\n\t".repeat(16_384),
            raw_b64,
            "\r\n ".repeat(16_384)
        );
        let padded_images = describe_images(&[padded_url], Some(&processor), None).unwrap();
        assert_eq!(padded_images.len(), 1);
        assert_eq!(
            (padded_images[0].description.width, padded_images[0].description.height),
            (32, 32)
        );

        // Encoded-byte limit (`max_encoded_bytes = 16`, `max_b64_bytes = 24`) accepts exact-limit
        // payloads with trailing (`ws_pos == max_b64_bytes`) or internal (`ws_pos < max_b64_bytes`)
        // whitespace through base64/size validation, and rejects compact, wrapped, and exact
        // `max_b64_bytes + 1` payloads.
        let tiny_limit = ImageProcessor::load(
            ImageSettings::Deepseek4 {},
            ImageLimits {
                max_encoded_bytes: 16,
                ..ImageLimits::default()
            },
        )
        .unwrap();
        let exact_limit_trailing_ws = format!("data:image/png;base64,{}==", "A".repeat(22)) + "\r\n";
        let exact_limit_internal_ws =
            format!("data:image/png;base64,{}\r\n{}==\n", "A".repeat(12), "A".repeat(10));
        for at_limit in [exact_limit_trailing_ws, exact_limit_internal_ws] {
            let err = describe_images(&[at_limit], Some(&tiny_limit), None)
                .unwrap_err()
                .to_string();
            assert!(
                !err.contains("encoded image exceeds the configured byte limit")
                    && !err.contains("invalid image base64"),
                "exact-limit payload should pass byte-limit and base64 checks and reach PNG decode, got: {err}"
            );
        }
        let huge_compact = format!("data:image/png;base64,{}", "A".repeat(65_536));
        let compact_prefix_then_ws = format!("data:image/png;base64,{} \n", "A".repeat(25));
        let over_limit_after_ws_at_cap = format!("data:image/png;base64,{}\nA", "A".repeat(24));
        let over_limit_internal_ws =
            format!("data:image/png;base64,{}\n{}", "A".repeat(12), "A".repeat(13));
        for oversized in [
            base_png,
            wrapped_url,
            huge_compact,
            compact_prefix_then_ws,
            over_limit_after_ws_at_cap,
            over_limit_internal_ws,
        ] {
            let err = describe_images(&[oversized], Some(&tiny_limit), None)
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("encoded image exceeds the configured byte limit"),
                "expected byte-limit error, got: {err}"
            );
        }
    }

    #[test]
    fn video_data_url_parsing_admission_and_per_chunk_materialization() {
        use crate::frontend::images::video::{
            VideoConfig, VideoDecoder, VideoFramingKind, VideoInputSettings, VideoSeekPlan,
            VideoTrackProbe,
        };
        use crate::frontend::images::{
            ImageLimits, ImageSettings, QwenImageSettings, RgbImage, packing,
        };
        use crate::frontend::{Asset, Frontend, FrontendAssets};
        use crate::model::VisionCapabilities;
        use crate::model::contract::{ImageLayoutKind, ImagePreparationKind, ImageTokenLayout};
        use crate::scheduler::RequestHandle;
        use crate::server::inference::{Message, Part, Role};
        use sha2::{Digest, Sha256};
        use std::sync::{
            Arc,
            atomic::{AtomicBool, AtomicUsize, Ordering},
        };

        struct StubVideoDecoder {
            frames: usize,
            width: usize,
            height: usize,
            decode_calls: AtomicUsize,
            undrained: AtomicBool,
        }

        impl StubVideoDecoder {
            fn new(frames: usize, width: usize, height: usize) -> Self {
                Self {
                    frames,
                    width,
                    height,
                    decode_calls: AtomicUsize::new(0),
                    undrained: AtomicBool::new(false),
                }
            }
        }

        impl VideoDecoder for StubVideoDecoder {
            fn probe_mp4(
                &self,
                _bytes: &[u8],
                video: &VideoConfig,
                _limits: ImageLimits,
                timestamp_mode: crate::frontend::images::video::ChunkTimestampMode,
            ) -> Result<VideoTrackProbe> {
                assert_eq!(timestamp_mode, crate::frontend::images::video::ChunkTimestampMode::Midpoint);
                let chunks = self.frames.div_ceil(video.chunk_frames);
                Ok(VideoTrackProbe {
                    width: self.width,
                    height: self.height,
                    chunk_timestamps_ms: (0..chunks).map(|c| (c as u64) * 1000 + 250).collect(),
                    seek_plan: VideoSeekPlan {
                        sample_count: self.frames,
                        keep_indices: (0..self.frames).collect(),
                        closed_gop_keyframes: vec![0],
                    },
                })
            }

            fn decode_mp4_window(
                &self,
                _bytes: &[u8],
                _video: &VideoConfig,
                _limits: ImageLimits,
                _seek_plan: &VideoSeekPlan,
                _expected_src_width: usize,
                _expected_src_height: usize,
                _target_width: usize,
                _target_height: usize,
                start_frame: usize,
                _min_needed: usize,
                max_keep: usize,
            ) -> Result<Vec<Arc<RgbImage>>> {
                self.decode_calls.fetch_add(1, Ordering::Relaxed);
                let end = (start_frame + max_keep).min(self.frames);
                let mut frames = Vec::with_capacity(end.saturating_sub(start_frame));
                for idx in start_frame..end {
                    let v = (idx as u8).saturating_mul(40).saturating_add(10);
                    frames.push(Arc::new(
                        RgbImage::new(
                            self.width,
                            self.height,
                            vec![v; self.width * self.height * 3],
                        )
                        .unwrap(),
                    ));
                }
                Ok(frames)
            }

            fn is_undrained(&self) -> bool {
                self.undrained.load(Ordering::Acquire)
            }
        }

        // Build a minimal Qwen-style frontend with image/video/vision special tokens.
        let root = std::env::temp_dir().join(format!("flare-req-video-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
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
            [
                "<|image_pad|>",
                "<|video_pad|>",
                "<|vision_start|>",
                "<|vision_end|>",
            ]
            .map(|text| tokenizers::AddedToken::from(text, true)),
        )
        .unwrap();
        let image_id = tok.token_to_id("<|image_pad|>").unwrap();
        let video_id = tok.token_to_id("<|video_pad|>").unwrap();
        let start_id = tok.token_to_id("<|vision_start|>").unwrap();
        let end_id = tok.token_to_id("<|vision_end|>").unwrap();
        let asset = |name: &str, bytes: &[u8]| {
            let path = root.join(name);
            std::fs::write(&path, bytes).unwrap();
            Asset {
                range: None,
                path,
                sha256: format!("{:x}", Sha256::digest(bytes)),
            }
        };
        let template = b"{% for m in messages %}{% mark %}{% if m.content is iterable and m.content is not string %}{% for p in m.content %}{% if p.type == 'image' %}<|vision_start|><|image_pad|><|vision_end|>{% elif p.type == 'video' %}<|vision_start|><|video_pad|><|vision_end|>{% elif p.type == 'text' %}{{ p.text }}{% endif %}{% endfor %}{% else %}{{ m.content }}{% endif %}{% endfor %}";
        let frontend = Frontend::load(
            FrontendAssets {
                tokenizer: asset("tokenizer.json", tok.to_string(false).unwrap().as_bytes()),
                tokens: Default::default(),
                chat_template: Some(asset("chat_template.jinja", template)),
            },
            Default::default(),
        )
        .unwrap();
        let _ = std::fs::remove_dir_all(&root);

        // 1. Video data URL parsing (case-insensitive, optional params, strict MP4 + base64).
        assert_eq!(parse_video_data_url("data:video/mp4;base64,AA=="), Some("AA=="));
        assert_eq!(
            parse_video_data_url("DATA:VIDEO/MP4;CHARSET=BINARY;BASE64,AA=="),
            Some("AA==")
        );
        for bad in [
            "https://example.com/clip.mp4",
            "data:video/webm;base64,AA==",
            "data:image/png;base64,AA==",
            "data:video/mp4,AA==",
            "data:video/mp4;base64;extra=1,AA==",
        ] {
            assert_eq!(parse_video_data_url(bad), None, "expected None for {bad:?}");
        }

        let qwen_settings = QwenImageSettings {
            min_pixels: 4096,
            max_pixels: 65536,
            position_side: 48,
            image_token_id: image_id,
            video_token_id: video_id,
        };
        let video_settings = VideoInputSettings {
            fps: 2.0,
            min_frames: 4,
            max_frames: 768,
            min_pixels: 4096,
            max_pixels: 65536,
            temporal_patch_size: 2,
            chunk_frames: 2,
            framing: VideoFramingKind::TimestampedBracketed,
        };
        let limits = ImageLimits {
            max_images: 4,
            max_patches_per_image: 1024,
            max_total_patches: 1024,
            patches_per_feature: 4,
            ..ImageLimits::default()
        };
        let video_url = "data:video/mp4;base64,AAAAIGZ0eXBpc29t".to_string();
        let img_url = png_data_url(64, 64);

        // 2. Reject video on model without video settings, missing NVDEC decoder, undrained decoder, and non-MP4 URLs.
        let deepseek =
            ImageProcessor::load(ImageSettings::Deepseek4 {}, limits.clone()).unwrap();
        let video_msg = vec![Message {
            role: Role::User,
            parts: vec![Part::Video(video_url.clone())],
            phase: None,
        }];
        let err = validate_media_parts(&video_msg, Some(&deepseek))
            .unwrap_err()
            .to_string();
        assert!(err.contains("does not support video"), "{err}");

        let qwen_no_nvdec =
            ImageProcessor::load(ImageSettings::Qwen(qwen_settings.clone()), limits.clone())
                .unwrap()
                .with_video_settings(Some(video_settings))
                .unwrap();
        let err = validate_media_parts(&video_msg, Some(&qwen_no_nvdec))
            .unwrap_err()
            .to_string();
        assert!(err.contains("NVDEC"), "{err}");

        let undrained_stub = Arc::new(StubVideoDecoder::new(4, 64, 64));
        undrained_stub.undrained.store(true, Ordering::Release);
        let qwen_undrained = qwen_no_nvdec
            .clone()
            .with_video_decoder(undrained_stub);
        assert!(matches!(
            validate_media_parts(&video_msg, Some(&qwen_undrained)),
            Err(Error::Admission(AdmissionError::Unavailable(_)))
        ));
        assert!(matches!(
            describe_images(&[video_url.clone()], Some(&qwen_undrained), None),
            Err(Error::Admission(AdmissionError::Unavailable(_)))
        ));

        let main_stub = Arc::new(StubVideoDecoder::new(4, 64, 64));
        let qwen_with_stub = Arc::new(qwen_no_nvdec.with_video_decoder(main_stub.clone()));
        let remote_msg = vec![Message {
            role: Role::User,
            parts: vec![Part::Video("https://example.com/clip.mp4".into())],
            phase: None,
        }];
        let err = validate_media_parts(&remote_msg, Some(qwen_with_stub.as_ref()))
            .unwrap_err()
            .to_string();
        assert!(err.contains("data:video/mp4"), "{err}");

        // 3. End-to-end mixed image + video: describe (zero NVDEC!) -> render -> prepare_image_inputs -> materialize -> pack.
        let mixed_msg = vec![Message {
            role: Role::User,
            parts: vec![
                Part::Image(img_url.clone()),
                Part::Video(video_url.clone()),
                Part::Text("describe".into()),
            ],
            phase: None,
        }];
        validate_media_parts(&mixed_msg, Some(qwen_with_stub.as_ref())).unwrap();
        let described = describe_images(
            &[img_url, video_url.clone()],
            Some(qwen_with_stub.as_ref()),
            None,
        )
        .unwrap();
        assert_eq!(
            main_stub.decode_calls.load(Ordering::Relaxed),
            0,
            "admission describe_images must not invoke NVDEC decode"
        );
        assert_eq!(described.len(), 2);
        assert_eq!(described[0].description.geometry.grid_thw, [1, 4, 4]);
        assert_eq!(described[1].description.geometry.grid_thw, [2, 4, 4]);
        assert_eq!(described[1].description.video_chunk_timestamps_ms, vec![250, 1250]);

        let rendered_msgs = vec![
            serde_json::json!({
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "video"},
                    {"type": "text", "text": "describe"},
                ]
            }),
            serde_json::json!({
                "role": "assistant",
                "content": "ok",
            }),
        ];
        let rendered = frontend
            .render_chat(&rendered_msgs, &serde_json::Map::new())
            .unwrap();

        let mut config =
            crate::frontend::test_support::model_config(crate::model::testing::metadata());
        config.contract.frontend.image_layout = Some(ImageLayoutKind::Qwen);
        config.contract.frontend.image_preparation = Some(ImagePreparationKind::Qwen);
        config.contract.frontend.position_dimensions = 3;
        config.contract.frontend.image_tokens = Some(ImageTokenLayout {
            feature_token: image_id,
            video_feature_token: Some(video_id),
            span: None,
        });
        config.contract.vision = VisionCapabilities {
            feature_slots: 1,
            features_per_request: 256,
            max_images: 4,
            patches_per_feature: 4,
            patch_capacities: vec![256, 1024],
            patch_features: 0,
        };

        let prepared = crate::model::prepare_image_inputs(
            &config,
            &frontend,
            Some(qwen_with_stub.as_ref()),
            &rendered,
            described,
        )
        .unwrap();
        // Verify chat-templated video absorbs outer `<|vision_start|>`/`<|vision_end|>` delimiters:
        // 1 image + 2 temporal pairs = exactly 3 vision_start and 3 vision_end tokens, with no
        // duplicated adjacent delimiters.
        assert_eq!(
            prepared.tokens.iter().filter(|&&t| t == start_id).count(),
            3
        );
        assert_eq!(
            prepared.tokens.iter().filter(|&&t| t == end_id).count(),
            3
        );
        assert!(
            !prepared
                .tokens
                .windows(2)
                .any(|w| (w[0] == start_id && w[1] == start_id) || (w[0] == end_id && w[1] == end_id)),
            "spurious duplicate vision delimiters in {:?}",
            prepared.tokens
        );
        // Verify message boundary shift lands exactly on the start of the assistant message `"ok"`.
        let mut shifted_boundaries = rendered.message_boundaries.clone();
        let mut expansions = prepared.token_expansions.iter().peekable();
        let mut additional = 0usize;
        for boundary in &mut shifted_boundaries {
            let orig = *boundary;
            while let Some(&&(idx, count)) = expansions.peek() {
                if idx >= orig {
                    break;
                }
                additional += count;
                expansions.next();
            }
            *boundary += additional;
        }
        let assistant_boundary = *shifted_boundaries.last().unwrap();
        assert_eq!(
            &prepared.tokens[assistant_boundary..],
            frontend.encode("ok", false).unwrap().as_slice()
        );

        // 1 image + 2 temporal pairs = 3 conditioned vision inputs, each grid_thw = [1, 4, 4].
        assert_eq!(prepared.conditioned_inputs.len(), 3);
        let mut feature_offset = 0;
        let handle = RequestHandle {
            slot: 0,
            generation: 1,
        };
        for item in &prepared.conditioned_inputs {
            assert_eq!(item.geometry.grid_thw, [1, 4, 4]);
            assert_eq!(item.geometry.patches, 16);
            assert_eq!(item.geometry.tokens, 4);
            let processed = item.materialize().unwrap();
            let batch = packing::prepare(&config, handle, &processed, 0, feature_offset).unwrap();
            assert!(!batch.uploads().is_empty());
            feature_offset += item.geometry.tokens;
        }
        assert_eq!(feature_offset, 12);
        // Verify feature indices align with both image_id and video_id placeholders.
        let visual_tokens: Vec<u32> = prepared
            .tokens
            .iter()
            .zip(&prepared.data.vision_token_indices)
            .filter_map(|(&tok, &idx)| (idx >= 0).then_some(tok))
            .collect();
        assert_eq!(visual_tokens.len(), 12);
        assert_eq!(visual_tokens.iter().filter(|&&t| t == image_id).count(), 4);
        assert_eq!(visual_tokens.iter().filter(|&&t| t == video_id).count(), 8);

        // 4. Patch budget overrun rejects oversized clip from metadata probe with ZERO NVDEC decodes.
        let tight_limits = ImageLimits {
            max_images: 4,
            max_patches_per_image: 16,
            max_total_patches: 24,
            patches_per_feature: 4,
            ..ImageLimits::default()
        };
        let tight_stub = Arc::new(StubVideoDecoder::new(4, 64, 64));
        let tight_processor =
            ImageProcessor::load(ImageSettings::Qwen(qwen_settings), tight_limits)
                .unwrap()
                .with_video_settings(Some(video_settings))
                .unwrap()
                .with_video_decoder(tight_stub.clone());
        let budget_err = describe_images(&[video_url.clone(), video_url], Some(&tight_processor), None)
            .unwrap_err()
            .to_string();
        assert!(budget_err.contains("patch"), "{budget_err}");
        assert_eq!(
            tight_stub.decode_calls.load(Ordering::Relaxed),
            0,
            "over-budget videos must be rejected from metadata probe without invoking NVDEC decode"
        );

        // 5. `PreparedInference::clone_for_choice` decouples mutable `VideoClipSource` windows
        // across choices while keeping chunks of the same clip linked within each choice.
        let base_inference = PreparedInference {
            prompt: Prompt {
                tokens: prepared.tokens.clone(),
                prediction_tokens: Vec::new(),
                message_boundaries: Vec::new(),
                data: prepared.data.clone(),
                conditioned_inputs: prepared.conditioned_inputs.clone(),
                conditioning: prepared.conditioning.clone(),
                sampling: SamplingParameters::default(),
                core_parameters: Default::default(),
                max_new_tokens: 16,
                reasoning_cut: None,
                thinking_loop_guard: crate::server::ThinkingLoopGuardMode::Off,
                thinking_loop_close: Vec::new(),
                thinking_loop_output: None,
                stop_sequences: Vec::new(),
                stop_strings: Vec::new(),
                grammar: None,
                reasoning_start: None,
                reasoning_end_markers: Vec::new(),
                reasoning_close_spelling: true,
                tml_guard: None,
                ignore_eos: false,
                cache_salt: None,
                cache_write_policy: Default::default(),
                logprobs: false,
                logprob_token_ids: Vec::new(),
                prompt_logprobs: true,
                prefill_only: false,
                preserve_message_anchor: false,
                defer_uneconomical_anchor: false,
                overlay_digest: Default::default(),
                overlay_lease: None,
                untrusted_spans: Vec::new(),
                observatory_probe: false,
                observatory_flags: Default::default(),
                tap_recorder: None,
            },
            output: None,
            rendered_prompt: String::new(),
            echo: String::new(),
            prefix: None,
            sampling_clamps: SamplingClamps::default(),
        };
        let cloned = base_inference.clone_for_choice(42, true);
        let clip_ptrs = |inputs: &[crate::frontend::images::PreparedImageInput]| -> Vec<usize> {
            inputs
                .iter()
                .filter_map(|item| match &item.source {
                    crate::frontend::images::ImageSource::VideoChunk { clip, .. } => {
                        Some(Arc::as_ptr(clip) as usize)
                    }
                    _ => None,
                })
                .collect()
        };
        let base_clips = clip_ptrs(&base_inference.prompt.conditioned_inputs);
        let cloned_clips = clip_ptrs(&cloned.prompt.conditioned_inputs);
        assert_eq!(base_clips.len(), 2);
        assert_eq!(cloned_clips.len(), 2);
        assert_eq!(base_clips[0], base_clips[1]);
        assert_eq!(cloned_clips[0], cloned_clips[1]);
        assert_ne!(base_clips[0], cloned_clips[0]);
    }

    #[test]
    fn glm_video_end_to_end_admission_expansion_chunk_splitting_and_packing() {
        use crate::frontend::images::video::{
            ChunkTimestampMode, VideoConfig, VideoDecoder, VideoFramingKind, VideoInputSettings,
            VideoSeekPlan, VideoTrackProbe, chunk_timestamps_ms_for_mode,
        };
        use crate::frontend::images::{ImageLimits, ImageProcessor, ImageSettings, RgbImage};
        use crate::frontend::{Asset, Frontend, FrontendAssets};
        use crate::model::contract::{ImageLayoutKind, ImagePreparationKind, ImageTokenLayout};
        use crate::server::inference::{Message, Part, Role};
        use base64::{Engine as _, engine::general_purpose::STANDARD};
        use serde_json::json;
        use sha2::{Digest, Sha256};
        use std::sync::{Arc, atomic::{AtomicUsize, Ordering}};

        struct GlmEndToEndDecoder {
            decode_calls: AtomicUsize,
        }
        impl VideoDecoder for GlmEndToEndDecoder {
            fn probe_mp4(
                &self,
                _bytes: &[u8],
                cfg: &VideoConfig,
                _limits: ImageLimits,
                timestamp_mode: ChunkTimestampMode,
            ) -> Result<VideoTrackProbe> {
                assert_eq!(timestamp_mode, ChunkTimestampMode::ChunkStart);
                Ok(VideoTrackProbe {
                    width: 120,
                    height: 120,
                    seek_plan: VideoSeekPlan {
                        sample_count: 4,
                        keep_indices: vec![0, 1, 2, 3],
                        closed_gop_keyframes: vec![0],
                    },
                    chunk_timestamps_ms: chunk_timestamps_ms_for_mode(
                        &[0.0, 0.5, 1.0, 1.5],
                        cfg.chunk_frames,
                        timestamp_mode,
                    ),
                })
            }

            fn decode_mp4_window(
                &self,
                _bytes: &[u8],
                _cfg: &VideoConfig,
                _limits: ImageLimits,
                _seek_plan: &VideoSeekPlan,
                _expected_src_width: usize,
                _expected_src_height: usize,
                target_width: usize,
                target_height: usize,
                start_frame: usize,
                _min_needed: usize,
                max_keep: usize,
            ) -> Result<Vec<Arc<RgbImage>>> {
                self.decode_calls.fetch_add(1, Ordering::Relaxed);
                let end = (start_frame + max_keep).min(4);
                let mut frames = Vec::with_capacity(end - start_frame);
                for idx in start_frame..end {
                    frames.push(Arc::new(
                        RgbImage::new(
                            target_width,
                            target_height,
                            vec![(idx as u8 + 1) * 40; target_width * target_height * 3],
                        )
                        .unwrap(),
                    ));
                }
                Ok(frames)
            }
        }

        let root = std::env::temp_dir().join(format!("flare-req-glm-video-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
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
            [
                "<|begin_of_image|>",
                "<|end_of_image|>",
                "<|begin_of_video|>",
                "<|end_of_video|>",
                "<|image|>",
                "<|video|>",
            ]
            .map(|text| tokenizers::AddedToken::from(text, true)),
        )
        .unwrap();
        let img_id = tok.token_to_id("<|image|>").unwrap();
        let vid_id = tok.token_to_id("<|video|>").unwrap();
        let asset = |name: &str, bytes: &[u8]| {
            let path = root.join(name);
            std::fs::write(&path, bytes).unwrap();
            Asset {
                range: None,
                path,
                sha256: format!("{:x}", Sha256::digest(bytes)),
            }
        };
        let template = b"{% for m in messages %}{% mark %}{% if m.content is iterable and m.content is not string %}{% for p in m.content %}{% if p.type == 'image' %}<|begin_of_image|><|image|><|end_of_image|>{% elif p.type == 'video' %}<|begin_of_video|><|video|><|end_of_video|>{% elif p.type == 'text' %}{{ p.text }}{% endif %}{% endfor %}{% else %}{{ m.content }}{% endif %}{% endfor %}";
        let frontend = Frontend::load(
            FrontendAssets {
                tokenizer: asset("tokenizer.json", tok.to_string(false).unwrap().as_bytes()),
                tokens: Default::default(),
                chat_template: Some(asset("chat_template.jinja", template)),
            },
            Default::default(),
        )
        .unwrap();
        let _ = std::fs::remove_dir_all(&root);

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
        let stub = Arc::new(GlmEndToEndDecoder {
            decode_calls: AtomicUsize::new(0),
        });
        let processor = ImageProcessor::load(
            ImageSettings::Glm {},
            ImageLimits {
                max_patches_per_image: 1024,
                max_total_patches: 4096,
                patches_per_feature: 4,
                ..ImageLimits::default()
            },
        )
        .unwrap()
        .with_video_settings(Some(video_settings))
        .unwrap()
        .with_video_decoder(stub.clone());

        let video_url = format!("data:video/mp4;base64,{}", STANDARD.encode(b"fake-glm-mp4"));
        let messages = vec![
            Message {
                role: Role::User,
                parts: vec![
                    Part::Video(video_url.clone()),
                    Part::Text("describe".into()),
                ],
                phase: None,
            },
            Message {
                role: Role::Assistant,
                parts: vec![Part::Text("ok".into())],
                phase: None,
            },
        ];
        validate_media_parts(&messages, Some(&processor)).unwrap();
        let described = describe_images(&[video_url], Some(&processor), None).unwrap();
        assert_eq!(stub.decode_calls.load(Ordering::Relaxed), 0);
        assert_eq!(described.len(), 1);
        assert_eq!(described[0].description.geometry.grid_thw, [2, 10, 10]);
        assert_eq!(described[0].description.video_chunk_timestamps_ms, vec![0, 1000]);

        let raw_messages = vec![
            json!({"role": "user", "content": [
                {"type": "video_url", "video_url": {"url": "v"}},
                {"type": "text", "text": "describe"},
            ]}),
            json!({"role": "assistant", "content": "ok"}),
        ];
        let rendered = frontend.render_chat(&raw_messages, &serde_json::Map::new()).unwrap();
        let mut config = crate::frontend::test_support::model_config(crate::model::testing::metadata());
        config.limits.max_sequence_tokens = 2048;
        config.contract.vocabulary = 1000;
        config.contract.input_vocabulary = 1000;
        config.contract.frontend.image_layout = Some(ImageLayoutKind::Glm);
        config.contract.frontend.image_preparation = Some(ImagePreparationKind::Glm);
        config.contract.frontend.position_dimensions = 3;
        config.contract.frontend.rejected_tokens.clear();
        config.contract.frontend.image_tokens = Some(ImageTokenLayout {
            feature_token: img_id,
            video_feature_token: Some(vid_id),
            span: None,
        });
        config.contract.vision = crate::model::VisionCapabilities {
            feature_slots: 2,
            features_per_request: 256,
            max_images: 4,
            patches_per_feature: 4,
            patch_capacities: vec![256, 1024],
            patch_features: 0,
        };

        let prepared = crate::model::prepare_image_inputs(
            &config,
            &frontend,
            Some(&processor),
            &rendered,
            described,
        )
        .unwrap();
        // Split into 2 independent VideoChunk PreparedImageInputs with ChunkStart labels!
        assert_eq!(prepared.conditioned_inputs.len(), 2);
        let ts0 = frontend.encode("0.0 seconds", false).unwrap();
        let ts1 = frontend.encode("1.0 seconds", false).unwrap();
        assert!(prepared.tokens.windows(ts0.len()).any(|w| w == ts0.as_slice()));
        assert!(prepared.tokens.windows(ts1.len()).any(|w| w == ts1.as_slice()));
        assert_eq!(prepared.conditioning.len(), 2);
        assert_eq!(prepared.data.positions.len(), prepared.tokens.len());
        assert_eq!(stub.decode_calls.load(Ordering::Relaxed), 0);

        let handle = crate::scheduler::RequestHandle {
            slot: 0,
            generation: 1,
        };
        for (idx, chunk) in prepared.conditioned_inputs.iter().enumerate() {
            assert_eq!(chunk.geometry.grid_thw, [1, 10, 10]);
            assert_eq!(chunk.geometry.patches, 100);
            assert_eq!(chunk.geometry.tokens, 25);
            assert_eq!(chunk.feature_range, (idx * 25)..((idx + 1) * 25));
            let processed = chunk.materialize().unwrap();
            assert_eq!(processed.pixel_values.len(), 100 * 1176);
            let batch = crate::frontend::images::packing::prepare(
                &config,
                handle,
                &processed,
                0,
                chunk.feature_range.start,
            )
            .unwrap();
            assert!(!batch.uploads().is_empty());
        }
        // Sliding window decoded all 4 frames in 1 window call!
        assert_eq!(stub.decode_calls.load(Ordering::Relaxed), 1);
    }

    fn prediction_fixture() -> (
        Frontend,
        crate::grammar::GrammarCompiler,
        ModelConfig,
        crate::frontend::images::ImageProcessor,
    ) {
        use crate::frontend::images::{ImageLimits, ImageProcessor, ImageSettings};
        use crate::model::contract::{ImageLayoutKind, ImageTokenLayout};
        use sha2::{Digest, Sha256};
        let mut tokenizer = crate::grammar::tests::byte_tokenizer();
        tokenizer
            .add_special_tokens(
                ["<|media_pad|>", "<|media_begin|>", "<|media_content|>", "<|media_end|>"]
                    .map(|text| tokenizers::AddedToken::from(text, true)),
            )
            .unwrap();
        let bytes = tokenizer.to_string(false).unwrap();
        let template = "{% for m in messages %}{{ m.role }}|{% if m.content is string %}{{ m.content }}{% else %}{% for block in m.content %}{% if block.type == \"image\" %}<|media_pad|>{% else %}{{ block.text }}{% endif %}{% endfor %}{% endif %}{% mark %}{% endfor %}";
        static SERIAL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let directory = std::env::temp_dir().join(format!(
            "flare-request-prediction-{}-{}",
            std::process::id(),
            SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::create_dir(&directory).unwrap();
        let asset = |name: &str, bytes: &[u8]| {
            let path = directory.join(name);
            std::fs::write(&path, bytes).unwrap();
            crate::frontend::Asset {
                range: None,
                path,
                sha256: format!("{:x}", Sha256::digest(bytes)),
            }
        };
        let settings: crate::frontend::FrontendSettings = serde_json::from_value(
            serde_json::json!({"tokenizer": {}, "eos_token_ids": [256]}),
        )
        .unwrap();
        let frontend = Frontend::load_with_settings(
            crate::frontend::FrontendAssets {
                tokenizer: asset("tokenizer.json", bytes.as_bytes()),
                tokens: Default::default(),
                chat_template: Some(asset("chat.jinja", template.as_bytes())),
            },
            Default::default(),
            &settings,
        )
        .unwrap();
        std::fs::remove_dir_all(directory).unwrap();
        let mut config =
            crate::frontend::test_support::model_config(crate::model::testing::metadata());
        config.contract.vocabulary = frontend.tokenizer().get_vocab_size(true);
        config.contract.input_vocabulary = config.contract.vocabulary;
        config.eos_token_ids = vec![256];
        config.limits.max_sequence_tokens = 4096;
        config.contract.frontend.position_dimensions = 0;
        config.contract.frontend.image_layout = Some(ImageLayoutKind::Moonvit);
        config.contract.frontend.image_tokens = Some(ImageTokenLayout {
            feature_token: frontend.encode("<|media_pad|>", false).unwrap()[0],
            video_feature_token: None,
            span: None,
        });
        config.contract.frontend.rejected_tokens.clear();
        let processor = ImageProcessor::load(ImageSettings::Moonvit {}, ImageLimits::default()).unwrap();
        let geometry = processor.geometry(64, 64).unwrap();
        config.contract.vision = crate::model::VisionCapabilities {
            feature_slots: 2,
            features_per_request: geometry.tokens * 2,
            max_images: 2,
            patches_per_feature: 4,
            patch_capacities: vec![geometry.patches],
            patch_features: 0,
        };
        config.sampling_ranges.temperature = Some(SamplingRange {
            min: 0.1,
            max: 2.0,
        });
        config.sampling_ranges.top_k = Some(SamplingRange {
            min: -1,
            max: 100,
        });
        config
            .contract
            .graphs
            .iter_mut()
            .find(|graph| {
                graph.kind == crate::model::contract::GraphOperation::Speculative
                    && graph.graph == "Speculative-1-8"
            })
            .unwrap()
            .copy_proposals = Some(crate::model::contract::CopyProposalCapability::default());
        let compiler = crate::grammar::GrammarCompiler::new(
            frontend.tokenizer(),
            config.contract.vocabulary,
            &config.eos_token_ids,
            &[],
        )
        .unwrap();
        (frontend, compiler, config, processor)
    }

    #[test]
    fn prediction_tokenization_uses_raw_tokens_and_truncates() {
        let (frontend, _compiler, _config, _processor) = prediction_fixture();
        let encoded = frontend.encode("hello world", false).unwrap();
        assert_eq!(
            tokenize_prediction(&frontend, "hello world", DEFAULT_PREDICTION_MAX_TOKENS),
            encoded
        );
        assert_eq!(tokenize_prediction(&frontend, "hello world", 3), encoded[..3]);
        let long = "a".repeat(4 * 1024 * 1024);
        assert!(frontend.encode(&long, false).unwrap().len() > DEFAULT_PREDICTION_MAX_TOKENS);
        let truncated = tokenize_prediction(&frontend, &long, DEFAULT_PREDICTION_MAX_TOKENS);
        assert_eq!(truncated.len(), DEFAULT_PREDICTION_MAX_TOKENS);
        assert_eq!(truncated.capacity(), DEFAULT_PREDICTION_MAX_TOKENS);
        let short = tokenize_prediction(&frontend, "hello world", DEFAULT_PREDICTION_MAX_TOKENS);
        assert_eq!(short.capacity(), short.len());
    }

    #[test]
    fn prediction_tokenization_compacts_capacity_and_skips_non_copy_cores() {
        let (frontend, compiler, config, _processor) = prediction_fixture();
        let long = "a".repeat(DEFAULT_PREDICTION_MAX_TOKENS + 100);
        let encoded = frontend.encode(&long, false).unwrap();
        assert!(encoded.len() > DEFAULT_PREDICTION_MAX_TOKENS);
        let truncated = tokenize_prediction(&frontend, &long, DEFAULT_PREDICTION_MAX_TOKENS);
        assert_eq!(truncated.len(), DEFAULT_PREDICTION_MAX_TOKENS);
        assert_eq!(truncated.capacity(), DEFAULT_PREDICTION_MAX_TOKENS);
        let decoded = crate::server::protocol::decode(
            crate::server::protocol::Protocol::Chat,
            serde_json::json!({
                "max_tokens": 4,
                "top_k": 1,
                "prediction": {"type": "content", "content": "hello world"},
                "messages": [{"role": "user", "content": "hello"}]
            }),
            false,
        )
        .unwrap();
        let mut non_copy = config.clone();
        for graph in &mut non_copy.contract.graphs {
            graph.copy_proposals = None;
        }
        assert!(!non_copy.supports_copy_proposals());
        let prepared = prepare_inference(
            &frontend,
            None,
            &compiler,
            &non_copy,
            &decoded.request,
            0,
            false,
        )
        .unwrap();
        assert!(prepared.prompt.prediction_tokens.is_empty());
        let prepared = prepare_inference(
            &frontend,
            None,
            &compiler,
            &config,
            &decoded.request,
            0,
            false,
        )
        .unwrap();
        assert_eq!(
            prepared.prompt.prediction_tokens.capacity(),
            prepared.prompt.prediction_tokens.len()
        );
        assert_eq!(
            prepared.prompt.prediction_tokens,
            tokenize_prediction(&frontend, "hello world", DEFAULT_PREDICTION_MAX_TOKENS)
        );
    }

    #[test]
    fn multimodal_requests_ignore_prediction_tokens() {
        let (frontend, compiler, config, processor) = prediction_fixture();
        let decoded = crate::server::protocol::decode(
            crate::server::protocol::Protocol::Chat,
            serde_json::json!({
                "max_tokens": 4,
                "top_k": 1,
                "prediction": {"type": "content", "content": "hello world"},
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": "describe"},
                    {"type": "image_url", "image_url": {"url": png_data_url(64, 64)}}
                ]}]
            }),
            false,
        )
        .unwrap();
        let prepared = prepare_inference(
            &frontend,
            Some(&processor),
            &compiler,
            &config,
            &decoded.request,
            0,
            false,
        )
        .unwrap();
        assert!(!prepared.prompt.conditioned_inputs.is_empty());
        assert!(prepared.prompt.prediction_tokens.is_empty());

        let decoded = crate::server::protocol::decode(
            crate::server::protocol::Protocol::Chat,
            serde_json::json!({
                "max_tokens": 4,
                "top_k": 1,
                "prediction": {"type": "content", "content": "hello world"},
                "messages": [{"role": "user", "content": "hello"}]
            }),
            false,
        )
        .unwrap();
        let prepared = prepare_inference(
            &frontend,
            Some(&processor),
            &compiler,
            &config,
            &decoded.request,
            0,
            false,
        )
        .unwrap();
        assert_eq!(
            prepared.prompt.prediction_tokens,
            tokenize_prediction(&frontend, "hello world", DEFAULT_PREDICTION_MAX_TOKENS)
        );
        assert!(!prepared.prompt.prediction_tokens.is_empty());
        let mut disabled = config.clone();
        for graph in &mut disabled.contract.graphs {
            graph.copy_proposals = None;
        }
        assert!(!disabled.supports_copy_proposals());
        let prepared = prepare_inference(
            &frontend,
            Some(&processor),
            &compiler,
            &disabled,
            &decoded.request,
            0,
            false,
        )
        .unwrap();
        assert!(prepared.prompt.prediction_tokens.is_empty());
    }

    #[test]
    fn prediction_tokenization_skips_ineligible_requests() {
        let (frontend, compiler, config, _processor) = prediction_fixture();
        let prepare = |config: &ModelConfig, body: Value| {
            let decoded = crate::server::protocol::decode(
                crate::server::protocol::Protocol::Chat,
                body,
                false,
            )
            .unwrap();
            prepare_inference(&frontend, None, &compiler, config, &decoded.request, 0, false)
                .unwrap()
        };

        let grammar = prepare(
            &config,
            serde_json::json!({
                "max_tokens": 4,
                "top_k": 1,
                "response_format": {"type": "json_object"},
                "prediction": {"type": "content", "content": "hello world"},
                "messages": [{"role": "user", "content": "hello"}]
            }),
        );
        assert!(!grammar.prompt.sampling.is_stochastic());
        assert!(grammar.prompt.grammar.is_some());
        assert!(grammar.prompt.prediction_tokens.is_empty());

        let mut with_logprobs = config.clone();
        with_logprobs.max_top_logprobs = 5;
        let logprobs = prepare(
            &with_logprobs,
            serde_json::json!({
                "max_tokens": 4,
                "top_k": 1,
                "logprobs": true,
                "prediction": {"type": "content", "content": "hello world"},
                "messages": [{"role": "user", "content": "hello"}]
            }),
        );
        assert!(!logprobs.prompt.sampling.is_stochastic());
        assert!(logprobs.prompt.logprobs);
        assert!(logprobs.prompt.prediction_tokens.is_empty());

        let mut with_prompt_logprobs = config.clone();
        with_prompt_logprobs.max_top_logprobs = 5;
        let mut scored = with_prompt_logprobs
            .contract
            .graphs
            .iter()
            .find(|graph| graph.kind == crate::model::contract::GraphOperation::Prefill)
            .unwrap()
            .clone();
        scored.graph = "ScoredPrefill-test".into();
        scored.kind = crate::model::contract::GraphOperation::ScoredPrefill;
        with_prompt_logprobs.contract.graphs.push(scored);
        let prompt_logprobs = prepare(
            &with_prompt_logprobs,
            serde_json::json!({
                "max_tokens": 4,
                "top_k": 1,
                "prompt_logprobs": 1,
                "prediction": {"type": "content", "content": "hello world"},
                "messages": [{"role": "user", "content": "hello"}]
            }),
        );
        assert!(!prompt_logprobs.prompt.sampling.is_stochastic());
        assert!(prompt_logprobs.prompt.prompt_logprobs);
        assert!(prompt_logprobs.prompt.prediction_tokens.is_empty());

        let stochastic_body = serde_json::json!({
            "max_tokens": 4,
            "temperature": 0.7,
            "top_k": -1,
            "prediction": {"type": "content", "content": "hello world"},
            "messages": [{"role": "user", "content": "hello"}]
        });
        assert!(!config.supports_stochastic_copy_proposals());
        let ineligible = prepare(&config, stochastic_body.clone());
        assert!(ineligible.prompt.sampling.is_stochastic());
        assert!(ineligible.prompt.prediction_tokens.is_empty());

        let mut stochastic = config.clone();
        for graph in &mut stochastic.contract.graphs {
            if graph.copy_proposals.is_some() {
                graph.copy_proposals = Some(crate::model::contract::CopyProposalCapability {
                    stochastic_exact: true,
                    ..Default::default()
                });
            }
        }
        assert!(stochastic.supports_stochastic_copy_proposals());
        let eligible = prepare(&stochastic, stochastic_body);
        assert!(eligible.prompt.sampling.is_stochastic());
        assert_eq!(
            eligible.prompt.prediction_tokens,
            tokenize_prediction(&frontend, "hello world", DEFAULT_PREDICTION_MAX_TOKENS)
        );
        assert!(!eligible.prompt.prediction_tokens.is_empty());
    }
}

/// Parses an RFC 2397 base64 data URL (`data:<mime>[;<name>=<value>]*;base64,<payload>`)
/// case-insensitively and returns `(mime, base64_payload)`.
fn parse_data_url(url: &str) -> Option<(&str, &str)> {
    let (header, data) = url.split_once(',')?;
    let scheme = header.get(..5)?;
    if !scheme.eq_ignore_ascii_case("data:") {
        return None;
    }
    let meta = &header[5..];
    let mut parts = meta.split(';');
    let mime = parts.next()?.trim_end();
    let mut is_base64 = false;
    for part in parts {
        if is_base64 {
            return None;
        }
        let token = part.trim();
        if token.eq_ignore_ascii_case("base64") {
            is_base64 = true;
            continue;
        }
        let (name, value) = token.split_once('=')?;
        let name = name.trim();
        let value = value.trim();
        if name.is_empty() || name.bytes().any(|b| b.is_ascii_whitespace()) || value.is_empty() {
            return None;
        }
    }
    is_base64.then_some((mime, data))
}

/// Parses an RFC 2397 base64 image data URL (`data:<mime>[;<name>=<value>]*;base64,<payload>`)
/// case-insensitively and maps supported MIME types (including the `image/jpg` alias).
fn parse_image_data_url(url: &str) -> Option<(&str, crate::frontend::images::ImageEncoding)> {
    use crate::frontend::images::ImageEncoding;
    let (mime, data) = parse_data_url(url)?;
    let encoding = if mime.eq_ignore_ascii_case("image/png") {
        ImageEncoding::Png
    } else if mime.eq_ignore_ascii_case("image/jpeg") || mime.eq_ignore_ascii_case("image/jpg") {
        ImageEncoding::Jpeg
    } else if mime.eq_ignore_ascii_case("image/webp") {
        ImageEncoding::Webp
    } else if mime.eq_ignore_ascii_case("image/gif") {
        ImageEncoding::Gif
    } else {
        return None;
    };
    Some((data, encoding))
}

/// Parses a base64 `data:video/mp4;base64,...` data URL (case-insensitive header, optional
/// MIME parameters), matching the no-remote-fetch policy used for images.
fn parse_video_data_url(url: &str) -> Option<&str> {
    let (mime, data) = parse_data_url(url)?;
    mime.eq_ignore_ascii_case("video/mp4").then_some(data)
}

fn require_video_processor(processor: Option<&ImageProcessor>) -> Result<&ImageProcessor> {
    let processor = processor.filter(|p| p.video_config().is_some()).ok_or_else(|| {
        Error::admission(
            AdmissionError::Feature,
            "prepared model does not support video inputs",
        )
    })?;
    if !processor.has_video_decoder() {
        return Err(Error::admission(
            AdmissionError::Feature,
            "video input requires hardware NVDEC H.264 decoding, which is unavailable on this host",
        ));
    }
    if processor.is_video_decoder_undrained() {
        return Err(Error::admission(
            AdmissionError::Unavailable,
            "NVDEC video decoder is unavailable after an unconfirmed CUDA stream drain",
        ));
    }
    Ok(processor)
}

fn map_video_admission_error(error: Error) -> Error {
    match super::runtime::classify_image_preparation_error(error) {
        error @ Error::Admission(_) => error,
        other => other.admission_context(AdmissionError::Image),
    }
}

fn validate_media_parts(
    messages: &[super::inference::Message],
    processor: Option<&ImageProcessor>,
) -> Result<()> {
    fn check_parts(
        parts: &[super::inference::Part],
        processor: Option<&ImageProcessor>,
    ) -> Result<()> {
        for part in parts {
            match part {
                super::inference::Part::Video(url) => {
                    let _ = require_video_processor(processor)?;
                    if parse_video_data_url(url).is_none() {
                        return Err(Error::admission(
                            AdmissionError::Image,
                            "video input requires a base64 MP4 (data:video/mp4) data URL",
                        ));
                    }
                }
                super::inference::Part::Image(url) => {
                    if parse_video_data_url(url).is_some() {
                        return Err(Error::admission(
                            AdmissionError::Image,
                            "image input requires a base64 PNG, JPEG, WebP, or GIF data URL",
                        ));
                    }
                }
                super::inference::Part::ToolResult { content, .. } => {
                    check_parts(content, processor)?;
                }
                _ => {}
            }
        }
        Ok(())
    }
    for message in messages {
        check_parts(&message.parts, processor)?;
    }
    Ok(())
}

fn decode_bounded_base64(
    data: &str,
    max_encoded_bytes: usize,
    kind_label: &str,
) -> Result<Vec<u8>> {
    let max_b64_bytes = max_encoded_bytes.div_ceil(3).saturating_mul(4);
    let data_bytes = data.as_bytes();
    let prefix_len = data_bytes.len().min(max_b64_bytes.saturating_add(1));
    let stripped;
    let payload = match data_bytes[..prefix_len]
        .iter()
        .position(u8::is_ascii_whitespace)
    {
        None => {
            if data_bytes.len() > max_b64_bytes {
                return Err(Error::admission(
                    AdmissionError::Image,
                    format!("encoded {kind_label} exceeds the configured byte limit"),
                ));
            }
            data_bytes
        }
        Some(ws_pos) => {
            let mut buf = Vec::with_capacity(ws_pos);
            buf.extend_from_slice(&data_bytes[..ws_pos]);
            for &byte in &data_bytes[ws_pos + 1..] {
                if byte.is_ascii_whitespace() {
                    continue;
                }
                if buf.len() >= max_b64_bytes {
                    return Err(Error::admission(
                        AdmissionError::Image,
                        format!("encoded {kind_label} exceeds the configured byte limit"),
                    ));
                }
                buf.push(byte);
            }
            stripped = buf;
            stripped.as_slice()
        }
    };
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(payload)
        .map_err(|error| {
            Error::Admission(AdmissionError::Image(Failure::caused_by(
                format!("invalid {kind_label} base64: {error}"),
                error,
            )))
        })?;
    if bytes.len() > max_encoded_bytes {
        return Err(Error::admission(
            AdmissionError::Image,
            format!("encoded {kind_label} exceeds the configured byte limit"),
        ));
    }
    Ok(bytes)
}

pub(super) fn describe_images(
    sources: &[String],
    processor: Option<&ImageProcessor>,
    input_store: Option<&flare_selene::input::InputStore>,
) -> Result<Vec<crate::frontend::images::ImageInput>> {
    describe_images_salted(sources, processor, input_store, None)
}

fn describe_images_salted(
    sources: &[String],
    processor: Option<&ImageProcessor>,
    input_store: Option<&flare_selene::input::InputStore>,
    owner_salt: Option<&[u8]>,
) -> Result<Vec<crate::frontend::images::ImageInput>> {
    use crate::frontend::images::{ImageDescription, ImageEncoding, ImageInput};
    use std::sync::Arc;

    enum ParsedMedia {
        Video(ImageInput),
        Image(ImageEncoding, Vec<u8>),
    }

    if sources.is_empty() {
        return Ok(Vec::new());
    }
    if sources.len() > crate::security::MAX_IMAGES_PER_REQUEST {
        return Err(Error::admission(
            AdmissionError::Image,
            format!(
                "request contains {} images, exceeding the maximum of {} images per request",
                sources.len(),
                crate::security::MAX_IMAGES_PER_REQUEST
            ),
        ));
    }
    let processor = processor.ok_or_else(|| {
        Error::admission(
            AdmissionError::Feature,
            "prepared model does not support image inputs",
        )
    })?;
    processor
        .check_batch(sources.len(), 0)
        .map_err(|error| error.admission_context(AdmissionError::Image))?;

    // Pass 1 (Item 10 + #1326 short-circuit): Base64-decode, inspect header-only image
    // dimensions (or zero-NVDEC MP4 container metadata), and enforce the total batch & patch
    // budget BEFORE performing any full pixel decode. Short-circuit immediately on the first
    // item that crosses max_total_patches so trailing items are never decoded or cached.
    let mut parsed_entries = Vec::with_capacity(sources.len());
    let mut pre_patches = 0usize;
    for (index, url) in sources.iter().enumerate() {
        processor
            .check_batch(index + 1, 0)
            .map_err(|error| error.admission_context(AdmissionError::Image))?;
        if let Some(video_b64) = parse_video_data_url(url) {
            let processor = require_video_processor(Some(processor))?;
            let bytes = decode_bounded_base64(video_b64, processor.max_encoded_bytes(), "video")?;
            let input = processor
                .describe_video_mp4(bytes.into())
                .map_err(map_video_admission_error)?;
            let geometry = input.description.geometry;
            pre_patches = pre_patches
                .checked_add(geometry.patches)
                .ok_or_else(|| {
                    Error::admission(AdmissionError::Image, "image patch count overflow")
                })?;
            if pre_patches > processor.limits().max_total_patches {
                let overrun = crate::frontend::images::ImageOverrun {
                    ordinal: index + 1,
                    width: input.description.width,
                    height: input.description.height,
                    tokens: geometry.tokens,
                };
                return Err(processor
                    .check_budget(sources.len(), pre_patches, Some(overrun))
                    .unwrap_err()
                    .admission_context(AdmissionError::Image));
            }
            parsed_entries.push(ParsedMedia::Video(input));
            continue;
        }

        let (data, encoding) = parse_image_data_url(url).ok_or_else(|| {
            Error::admission(
                AdmissionError::Image,
                "image input requires a base64 PNG, JPEG, WebP, or GIF data URL",
            )
        })?;
        let bytes = decode_bounded_base64(data, processor.max_encoded_bytes(), "image")?;
        let (w, h) = processor
            .peek_dimensions(encoding, &bytes)
            .map_err(|error| error.admission_context(AdmissionError::Image))?;
        let geom = processor
            .geometry(w, h)
            .map_err(|error| error.admission_context(AdmissionError::Image))?;
        pre_patches = pre_patches
            .checked_add(geom.patches)
            .ok_or_else(|| Error::admission(AdmissionError::Image, "image patch count overflow"))?;
        if pre_patches > processor.limits().max_total_patches {
            let overrun = crate::frontend::images::ImageOverrun {
                ordinal: index + 1,
                width: w,
                height: h,
                tokens: geom.tokens,
            };
            return Err(processor
                .check_budget(sources.len(), pre_patches, Some(overrun))
                .unwrap_err()
                .admission_context(AdmissionError::Image));
        }
        parsed_entries.push(ParsedMedia::Image(encoding, bytes));
    }
    processor
        .check_budget(sources.len(), pre_patches, None)
        .map_err(|error| error.admission_context(AdmissionError::Image))?;

    // Pass 2: Full pixel decode under per-source coalescing lock (`source_guard`) with
    // owner-salted cache keys (Item 2).
    let mut images = Vec::with_capacity(parsed_entries.len());
    let mut image_patches = 0usize;
    for (index, entry) in parsed_entries.into_iter().enumerate() {
        let (encoding, bytes) = match entry {
            ParsedMedia::Video(input) => {
                let geometry = input.description.geometry;
                image_patches = image_patches
                    .checked_add(geometry.patches)
                    .ok_or_else(|| {
                        Error::admission(AdmissionError::Image, "image patch count overflow")
                    })?;
                if image_patches > processor.limits().max_total_patches {
                    let overrun = crate::frontend::images::ImageOverrun {
                        ordinal: index + 1,
                        width: input.description.width,
                        height: input.description.height,
                        tokens: geometry.tokens,
                    };
                    return Err(processor
                        .check_budget(sources.len(), image_patches, Some(overrun))
                        .unwrap_err()
                        .admission_context(AdmissionError::Image));
                }
                images.push(input);
                continue;
            }
            ParsedMedia::Image(encoding, bytes) => (encoding, bytes),
        };
        let source_key = processor.source_identity_with_salt(encoding, &bytes, owner_salt);
        let _source_guard = input_store.map(|store| store.source_guard(source_key));
        let cached_description = input_store.and_then(|store| {
            let record = store.get_blocking(source_key, false)?;
            let description = ImageDescription::decode(&record.metadata)
                .ok()
                .filter(|description| {
                    processor.geometry(description.width, description.height).ok()
                        == Some(description.geometry)
                });
            if description.is_none() {
                store.invalidate(source_key);
            }
            description
        });
        let (description, decoded, fresh_record) = match cached_description {
            Some(description) => (description, None, None),
            None => {
                let image = processor
                    .decode_encoded(encoding, &bytes)
                    .map_err(|error| error.admission_context(AdmissionError::Image))?;
                let description = processor
                    .describe_image(&image)
                    .map_err(|error| error.admission_context(AdmissionError::Image))?;
                let record = match input_store {
                    Some(_) => Some(Arc::new(flare_selene::input::PreparedInputRecord {
                        metadata: description.encode()?.into(),
                        payload: None,
                    })),
                    None => None,
                };
                (description, Some(image), record)
            }
        };
        let geometry = processor
            .geometry(description.width, description.height)
            .map_err(|error| error.admission_context(AdmissionError::Image))?;
        image_patches = image_patches
            .checked_add(geometry.patches)
            .ok_or_else(|| Error::admission(AdmissionError::Image, "image patch count overflow"))?;
        if image_patches > processor.limits().max_total_patches {
            let overrun = crate::frontend::images::ImageOverrun {
                ordinal: index + 1,
                width: description.width,
                height: description.height,
                tokens: geometry.tokens,
            };
            return Err(processor
                .check_budget(sources.len(), image_patches, Some(overrun))
                .unwrap_err()
                .admission_context(AdmissionError::Image));
        }
        if let (Some(store), Some(record)) = (input_store, fresh_record) {
            store.insert(source_key, record);
        }
        images.push(ImageInput {
            description,
            source: processor.encoded_source(encoding, bytes.into(), decoded),
        });
    }
    processor
        .check_budget(sources.len(), image_patches, None)
        .map_err(|error| error.admission_context(AdmissionError::Image))?;
    Ok(images)
}

#[cfg(test)]
#[path = "request/recipient_tests.rs"]
mod recipient_tests;

#[cfg(test)]
#[path = "request/tml_tests.rs"]
mod tml_tests;

#[cfg(test)]
#[path = "request/clamp_tests.rs"]
mod clamp_tests;
