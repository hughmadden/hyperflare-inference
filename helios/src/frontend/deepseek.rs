/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Official DeepSeek conversation encoding with normalized message positions.

use super::{Frontend, Json, Map, PromptEncoder, RenderedPrompt};
use crate::{Error, Failure, FrontendError, Result};
use deepseek_recipe_core::{
    conversation::{Conversation, ReasoningEffort, ResponseFormat},
    messages::{InputMessage, ToolCall},
    multimodal::{ImageDetail, ImageSource},
    prompt::Prompt,
    special_tokens::SpecialToken,
    tools::{ToolChoice, ToolDefinition},
};
use deepseek_recipe_encoding::{
    PromptEncoding, dsv4::DeepseekV4Encoding, dsv41::DeepseekV41Encoding,
};

const IMAGE_SPECIAL_TOKEN: &str = SpecialToken::Image.default_str();

pub(super) fn invalid(message: impl Into<String>) -> Error {
    Error::frontend(FrontendError::Input(Failure::new(message.into())))
}

fn content(value: &Json, hints: &[Json]) -> Result<(Prompt, Vec<ImageSource>)> {
    let mut prompt = Prompt::new();
    let mut images = Vec::new();
    if value.is_null() {
        return Ok((prompt, images));
    }
    if let Some(text) = value.as_str() {
        prompt.push_plain(text);
        for _ in hints {
            prompt.mark_checkpoint(text.len());
        }
        return Ok((prompt, images));
    }
    let parts = value
        .as_array()
        .ok_or_else(|| invalid("message content must be text or content blocks"))?;
    for (index, part) in parts.iter().enumerate() {
        if index != 0 {
            prompt.push_plain("\n\n");
        }
        match part["type"].as_str() {
            Some("text") => prompt.push_plain(
                part["text"]
                    .as_str()
                    .ok_or_else(|| invalid("text content must be a string"))?,
            ),
            Some("image_url") => {
                let url = part["image_url"]["url"]
                    .as_str()
                    .ok_or_else(|| invalid("image_url.url must be a string"))?;
                if !url
                    .get(..11)
                    .is_some_and(|prefix| prefix.eq_ignore_ascii_case("data:image/"))
                {
                    return Err(invalid("image input requires a data URL"));
                }
                prompt.push_special(IMAGE_SPECIAL_TOKEN);
                images.push(ImageSource::DataUrl {
                    data_url: url.to_owned(),
                    detail: ImageDetail::Auto,
                    path: String::new(),
                });
            }
            _ => return Err(invalid("unsupported DeepSeek content block")),
        }
        if hints.contains(&Json::from(index + 1))
            || (hints == [Json::from(0)] && index + 1 == parts.len())
        {
            prompt.mark_checkpoint(prompt.as_str().len());
        }
    }
    Ok((prompt, images))
}

fn parse_tool_definitions(value: &Json) -> Result<Vec<ToolDefinition>> {
    let mut tools = Vec::new();
    for tool in value
        .as_array()
        .ok_or_else(|| invalid("tools must be an array"))?
    {
        let function = tool.get("function").unwrap_or(tool);
        let defer_loading = match function
            .get("defer_loading")
            .or_else(|| tool.get("defer_loading"))
            .filter(|v| !v.is_null())
        {
            None => false,
            Some(Json::Bool(value)) => *value,
            Some(_) => return Err(invalid("tool defer_loading must be a boolean")),
        };
        tools.push(ToolDefinition {
            name: function["name"]
                .as_str()
                .ok_or_else(|| invalid("tool requires a name"))?
                .to_owned(),
            description: function
                .get("description")
                .filter(|v| !v.is_null())
                .map(|v| {
                    v.as_str()
                        .map(str::to_owned)
                        .ok_or_else(|| invalid("tool description must be text"))
                })
                .transpose()?,
            parameters: function
                .get("parameters")
                .cloned()
                .unwrap_or_else(|| serde_json::json!({"type":"object","properties":{}})),
            defer_loading,
            strict: function
                .get("strict")
                .filter(|v| !v.is_null())
                .map(|v| {
                    v.as_bool()
                        .ok_or_else(|| invalid("tool strict must be a boolean"))
                })
                .transpose()?,
        });
    }
    Ok(tools)
}

fn tool_arguments(value: &Json) -> Result<String> {
    let parsed = if let Some(text) = value.as_str() {
        serde_json::from_str::<Json>(text)
            .map_err(|_| invalid("tool arguments must contain a JSON object"))?
    } else {
        value.clone()
    };
    if !parsed.is_object() {
        return Err(invalid("tool arguments must contain a JSON object"));
    }
    serde_json::to_string(&parsed).map_err(|e| invalid(e.to_string()))
}

fn conversation(
    frontend: &Frontend,
    messages: &[Json],
    options: &Map<String, Json>,
) -> Result<(Conversation, Vec<(String, Vec<usize>)>, Option<u8>)> {
    if messages.is_empty() {
        return Err(invalid("cannot encode an empty conversation"));
    }
    for key in options.keys() {
        if matches!(
            key.as_str(),
            "bos_token"
                | "eos_token"
                | "unk_token"
                | "sep_token"
                | "pad_token"
                | "cls_token"
                | "mask_token"
                | "additional_special_tokens"
        ) {
            return Err(invalid(format!(
                "unsupported DeepSeek prompt option: {key}"
            )));
        }
    }
    let mut options = {
        let mut merged = frontend.defaults.clone();
        if options.contains_key("enable_thinking") && !options.contains_key("thinking_mode") {
            merged.remove("thinking_mode");
        }
        if options.contains_key("thinking_mode") {
            merged.remove("enable_thinking");
        }
        merged.extend(options.clone());
        merged
    };
    for key in options.keys() {
        if !matches!(
            key.as_str(),
            "thinking_mode"
                | "enable_thinking"
                | "reasoning_effort"
                | "add_generation_prompt"
                | "continue_final_message"
                | "drop_thinking"
                | "tools"
                | "tool_choice"
                | "response_format"
                | "documents"
                | "bos_token"
                | "eos_token"
                | "unk_token"
                | "sep_token"
                | "pad_token"
                | "cls_token"
                | "mask_token"
                | "additional_special_tokens"
        ) {
            return Err(invalid(format!(
                "unsupported DeepSeek prompt option: {key}"
            )));
        }
    }
    if !options.contains_key("thinking_mode") && !options.contains_key("enable_thinking") {
        options.insert("thinking_mode".into(), "thinking".into());
    }
    if let Some(value) = options.get("continue_final_message") {
        if !matches!(value, Json::Null | Json::Bool(false)) && value.as_str() != Some("") {
            return Err(invalid(
                "DeepSeek prompt encoding does not support continue_final_message",
            ));
        }
    }
    if options.get("add_generation_prompt") != Some(&Json::Bool(true)) {
        return Err(invalid(
            "DeepSeek prompt encoding requires add_generation_prompt=true",
        ));
    }
    if options.contains_key("drop_thinking") {
        return Err(invalid(
            "DeepSeek prompt encoding does not support drop_thinking",
        ));
    }
    if options.get("documents").is_some_and(|v| !v.is_null()) {
        return Err(invalid(
            "DeepSeek prompt encoding does not support documents",
        ));
    }
    let thinking_mode = match options.get("thinking_mode").filter(|v| !v.is_null()) {
        Some(Json::String(value)) if value == "thinking" => true,
        Some(Json::String(value)) if value == "chat" => false,
        Some(_) => return Err(invalid("thinking_mode must be thinking or chat")),
        None => match options.get("enable_thinking").filter(|v| !v.is_null()) {
            None => true,
            Some(Json::Bool(value)) => *value,
            _ => return Err(invalid("enable_thinking must be a boolean")),
        },
    };
    let effort_error = || {
        invalid(if frontend.prompt_encoder == PromptEncoder::DeepseekV41 {
            "reasoning_effort must be an integer from 1 through 100 or low, high, xhigh, or max"
        } else {
            "reasoning_effort must be low, high, xhigh, or max for DeepSeek V4"
        })
    };
    let (reasoning_effort, reasoning_effort_score) =
        match options.get("reasoning_effort").filter(|v| !v.is_null()) {
            None => (Some(ReasoningEffort::High), None),
            Some(Json::String(value)) => (
                Some(match value.as_str() {
                    "low" => ReasoningEffort::Low,
                    "high" => ReasoningEffort::High,
                    "xhigh" => ReasoningEffort::Xhigh,
                    "max" => ReasoningEffort::Max,
                    _ => return Err(effort_error()),
                }),
                None,
            ),
            Some(Json::Number(value)) if frontend.prompt_encoder == PromptEncoder::DeepseekV41 => {
                let score = value
                    .as_u64()
                    .filter(|score| (1..=100).contains(score))
                    .ok_or_else(effort_error)?;
                (None, Some(score as u8))
            }
            _ => return Err(effort_error()),
        };
    let tool_choice = match options
        .get("tool_choice")
        .filter(|v| !v.is_null())
        .map(|v| {
            v.as_str()
                .ok_or_else(|| invalid("tool_choice must be a string"))
        })
        .transpose()?
        .unwrap_or("auto")
    {
        "auto" => ToolChoice::Auto,
        "none" => ToolChoice::None,
        "required" => ToolChoice::Required,
        _ => return Err(invalid("unsupported tool_choice")),
    };
    let tools = match options.get("tools").filter(|v| !v.is_null()) {
        Some(value) => parse_tool_definitions(value)?,
        None => Vec::new(),
    };
    if tool_choice == ToolChoice::Required && tools.is_empty() {
        return Err(invalid("required tool choice needs at least one tool"));
    }
    // Required calls are checked at completion; thinking starts before the tool block.
    let tool_choice = if tool_choice == ToolChoice::Required && thinking_mode {
        ToolChoice::Auto
    } else {
        tool_choice
    };
    let response_format = match options.get("response_format").filter(|v| !v.is_null()) {
        None => ResponseFormat::Text,
        Some(value) if value == "text" || value["type"] == "text" => ResponseFormat::Text,
        Some(value) if value == "json_object" || value["type"] == "json_object" => {
            ResponseFormat::JsonObject
        }
        _ => return Err(invalid("unsupported DeepSeek response_format")),
    };
    let mut converted = Vec::new();
    let mut assistant_hints = Vec::new();
    for message in messages {
        if message.get("task").is_some() || message.get("prefix").is_some() {
            return Err(invalid(
                "DeepSeek task and assistant-prefill fields are unsupported",
            ));
        }
        let block_hints = message["_checkpoint_hints"]
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let (prompt, image_sources) = content(&message["content"], block_hints)?;
        let role = message["role"]
            .as_str()
            .ok_or_else(|| invalid("message requires a role"))?;
        if !image_sources.is_empty() && !matches!(role, "user" | "tool") {
            return Err(invalid("images require user or tool messages"));
        }
        converted.push(match role {
            "system" | "developer" => {
                let tools = message
                    .get("tools")
                    .filter(|v| !v.is_null())
                    .map(parse_tool_definitions)
                    .transpose()?
                    .filter(|tools| !tools.is_empty());
                InputMessage::System {
                    content: prompt,
                    image_sources,
                    tools,
                }
            }
            "user" => InputMessage::User {
                content: prompt,
                image_sources,
            },
            "tool" => InputMessage::Tool {
                content: prompt,
                image_sources,
                tool_call_id: Some(
                    message["tool_call_id"]
                        .as_str()
                        .ok_or_else(|| invalid("tool message requires tool_call_id"))?
                        .to_owned(),
                ),
            },
            "assistant" => {
                assistant_hints.push((
                    prompt.as_str().to_owned(),
                    prompt.checkpoint_hints().to_vec(),
                ));
                let reasoning_content = message
                    .get("reasoning_content")
                    .or_else(|| message.get("thinking"))
                    .filter(|v| !v.is_null())
                    .map(|v| {
                        v.as_str()
                            .map(str::to_owned)
                            .ok_or_else(|| invalid("assistant reasoning must be text"))
                    })
                    .transpose()?;
                let tool_calls = message
                    .get("tool_calls")
                    .filter(|v| !v.is_null())
                    .map(|calls| {
                        calls
                            .as_array()
                            .ok_or_else(|| invalid("tool_calls must be an array"))?
                            .iter()
                            .map(|call| {
                                let function = &call["function"];
                                Ok(ToolCall {
                                    id: call["id"].as_str().unwrap_or("").to_owned(),
                                    name: function["name"]
                                        .as_str()
                                        .ok_or_else(|| invalid("tool call requires a name"))?
                                        .to_owned(),
                                    arguments: tool_arguments(&function["arguments"])?,
                                })
                            })
                            .collect::<Result<Vec<_>>>()
                    })
                    .transpose()?;
                InputMessage::Assistant {
                    content: prompt.as_str().to_owned(),
                    reasoning_content,
                    tool_calls,
                    prefix: false,
                }
            }
            _ => return Err(invalid("unsupported DeepSeek message role")),
        });
    }
    Ok((
        Conversation {
            messages: converted,
            thinking_mode,
            tools,
            tool_choice,
            reasoning_effort,
            response_format,
        },
        assistant_hints,
        reasoning_effort_score,
    ))
}

/// Named reasoning efforts a request may pass to either DeepSeek prompt encoder.
pub(super) fn effort_levels() -> &'static [&'static str] {
    &["low", "high", "xhigh", "max"]
}

/// Level a request that names none is served under `frontend.defaults`.
pub(super) fn default_effort_level(frontend: &Frontend) -> String {
    match frontend.defaults.get("reasoning_effort").and_then(Json::as_str) {
        Some(level) if effort_levels().contains(&level) => level.to_owned(),
        _ => "high".to_owned(),
    }
}

pub(super) fn validate_defaults(frontend: &Frontend) -> Result<()> {
    conversation(
        frontend,
        &[serde_json::json!({"role":"user","content":""})],
        &Map::new(),
    )
    .map(|_| ())
}

fn official(
    encoder: PromptEncoder,
    conversation: &Conversation,
    reasoning_effort_score: Option<u8>,
) -> Result<deepseek_recipe_encoding::RenderedPrompt> {
    // Cap total tool calls + tool results before `DeepseekV41Encoding::render_conversation`
    // whose `sort_tool_results_by_call_order` is O(N^2) in tool results (Item 15).
    let mut tool_items: usize = 0;
    for msg in &conversation.messages {
        match msg {
            InputMessage::Tool { .. } => tool_items = tool_items.saturating_add(1),
            InputMessage::Assistant { tool_calls, .. } => {
                if let Some(calls) = tool_calls {
                    tool_items = tool_items.saturating_add(calls.len());
                }
            }
            _ => {}
        }
        if tool_items > crate::security::MAX_DEEPSEEK_TOOL_MESSAGES {
            return Err(invalid(format!(
                "conversation exceeds maximum of {} tool calls/results per request",
                crate::security::MAX_DEEPSEEK_TOOL_MESSAGES
            )));
        }
    }
    Ok(match encoder {
        PromptEncoder::DeepseekV4 => DeepseekV4Encoding::new().render_conversation(conversation),
        PromptEncoder::DeepseekV41 => {
            let mut encoder = DeepseekV41Encoding::new();
            if let Some(score) = reasoning_effort_score {
                encoder = encoder
                    .with_reasoning_effort_score(score)
                    .map_err(|error| invalid(error.to_string()))?;
            }
            encoder.render_conversation(conversation)
        }
        PromptEncoder::Jinja | PromptEncoder::TmlV0 | PromptEncoder::RawText => unreachable!(),
    })
}

/// Prompt rendering marks grounding tokens in assistant content and reasoning,
/// but tool-call arguments are rendered as DSML parameter text. Mark grounding
/// tokens only in replayed argument keys and rendered values so function names,
/// user text, tool results, and markup stay plain text.
fn extend_tool_call_argument_grounding(
    encoder: PromptEncoder,
    conversation: &Conversation,
    rendered: &mut deepseek_recipe_encoding::RenderedPrompt,
) {
    const GROUNDING: [SpecialToken; 8] = [
        SpecialToken::Ref,
        SpecialToken::RefEnd,
        SpecialToken::Box,
        SpecialToken::BoxEnd,
        SpecialToken::Point,
        SpecialToken::PointEnd,
        SpecialToken::Polygon,
        SpecialToken::PolygonEnd,
    ];
    if !matches!(
        encoder,
        PromptEncoder::DeepseekV4 | PromptEncoder::DeepseekV41
    ) {
        return;
    }
    fn push_tracked(
        block: &mut String,
        text: &str,
        tracked: &mut Vec<std::ops::Range<usize>>,
    ) {
        let start = block.len();
        block.push_str(text);
        tracked.push(start..block.len());
    }
    fn arguments(call: &ToolCall) -> serde_json::Map<String, serde_json::Value> {
        serde_json::from_str(&call.arguments).unwrap_or_else(|_| {
            let mut fallback = serde_json::Map::new();
            fallback.insert(
                "arguments".into(),
                serde_json::Value::String(call.arguments.clone()),
            );
            fallback
        })
    }
    let assistant_calls: Vec<Option<&[ToolCall]>> = conversation
        .messages
        .iter()
        .filter_map(|message| match message {
            InputMessage::Assistant { tool_calls, .. } => Some(tool_calls.as_deref()),
            _ => None,
        })
        .collect();
    let assistant = SpecialToken::Assistant.default_str();
    let eos = SpecialToken::Eos.default_str();
    let dsml = SpecialToken::Dsml.default_str();
    let mut additions = Vec::new();
    let mut assistant_index = 0usize;
    for bounds in rendered.message_boundaries.windows(2) {
        let (message_start, message_end) = (bounds[0], bounds[1]);
        let is_assistant = rendered.special_ranges.iter().any(|range| {
            range.start >= message_start
                && range.end <= message_end
                && &rendered.prompt[range.clone()] == assistant
        });
        if !is_assistant {
            continue;
        }
        let calls = assistant_calls
            .get(assistant_index)
            .copied()
            .flatten();
        assistant_index += 1;
        let Some(calls) = calls else { continue };
        let has_block = match encoder {
            PromptEncoder::DeepseekV4 => true,
            PromptEncoder::DeepseekV41 => !calls.is_empty(),
            _ => false,
        };
        if !has_block {
            continue;
        }
        let Some(eos_range) = rendered.special_ranges.iter().rev().find(|range| {
            range.start >= message_start
                && range.end <= message_end
                && rendered.prompt[range.start..range.end] == *eos
        }) else {
            continue;
        };
        let block_end = eos_range.start;
        let mut block = String::new();
        let mut tracked = Vec::new();
        match encoder {
            PromptEncoder::DeepseekV4 => {
                block.push_str(&format!("\n\n<{dsml}tool_calls>\n"));
                let mut sorted: Vec<&ToolCall> = calls.iter().collect();
                sorted.sort_by(|a, b| a.id.cmp(&b.id));
                for call in sorted {
                    block.push_str(&format!("<{dsml}invoke name=\"{}\">\n", call.name));
                    for (key, value) in arguments(call) {
                        let (is_str, value) = match value.as_str() {
                            Some(value) => ("true", value.to_owned()),
                            None => (
                                "false",
                                deepseek_recipe_core::json::stringify_spaced(&value),
                            ),
                        };
                        block.push_str(&format!("<{dsml}parameter name=\""));
                        push_tracked(&mut block, &key, &mut tracked);
                        block.push_str(&format!("\" string=\"{is_str}\">"));
                        push_tracked(&mut block, &value, &mut tracked);
                        block.push_str(&format!("</{dsml}parameter>\n"));
                    }
                    block.push_str(&format!("</{dsml}invoke>\n"));
                }
                block.push_str(&format!("</{dsml}tool_calls>"));
            }
            PromptEncoder::DeepseekV41 => {
                block.push_str(&format!("\n\n<{dsml} calls>\n"));
                for (index, call) in calls.iter().enumerate() {
                    if index > 0 {
                        block.push('\n');
                    }
                    block.push_str(&format!("<{dsml} invoke name=\"{}\">\n", call.name));
                    for (arg_index, (key, value)) in
                        arguments(call).into_iter().enumerate()
                    {
                        if arg_index > 0 {
                            block.push('\n');
                        }
                        let (is_str, value) = match value.as_str() {
                            Some(value) => ("true", value.to_owned()),
                            None => (
                                "false",
                                deepseek_recipe_core::json::stringify_python_style(&value),
                            ),
                        };
                        block.push_str(&format!("<{dsml} parameter name=\""));
                        push_tracked(&mut block, &key, &mut tracked);
                        block.push_str(&format!("\" string=\"{is_str}\">"));
                        push_tracked(&mut block, &value, &mut tracked);
                        block.push_str(&format!("</{dsml} parameter>"));
                    }
                    block.push_str(&format!("\n</{dsml} invoke>"));
                }
                block.push_str(&format!("\n</{dsml} calls>"));
            }
            _ => continue,
        }
        if block_end < message_start || block_end < block.len() {
            continue;
        }
        let block_start = block_end - block.len();
        if rendered.prompt[block_start..block_end] != block {
            continue;
        }
        for tracked_range in tracked {
            let segment = &block[tracked_range.clone()];
            for token in GROUNDING {
                let marker = token.default_str();
                for (offset, _) in segment.match_indices(marker) {
                    let start = block_start + tracked_range.start + offset;
                    let range = start..start + marker.len();
                    let overlaps = rendered
                        .special_ranges
                        .iter()
                        .any(|existing| existing.start < range.end && range.start < existing.end)
                        || additions
                            .iter()
                            .any(|existing: &std::ops::Range<usize>| {
                                existing.start < range.end && range.start < existing.end
                            });
                    if !overlaps {
                        additions.push(range);
                    }
                }
            }
        }
    }
    if !additions.is_empty() {
        rendered.special_ranges.extend(additions);
        rendered.special_ranges.sort_by_key(|range| range.start);
    }
}
pub(super) fn render(
    frontend: &Frontend,
    messages: &[Json],
    options: &Map<String, Json>,
) -> Result<RenderedPrompt> {
    Ok(render_with_prefix(frontend, messages, options, None, false)?.0)
}

pub(super) fn render_with_prefix(
    frontend: &Frontend,
    messages: &[Json],
    options: &Map<String, Json>,
    previous: Option<&super::RenderedPrefix>,
    build_prefix: bool,
) -> Result<(RenderedPrompt, Option<super::RenderedPrefix>, usize)> {
    let (conversation, assistant_hints, reasoning_effort_score) =
        conversation(frontend, messages, options)?;
    let mut rendered = official(
        frontend.prompt_encoder,
        &conversation,
        reasoning_effort_score,
    )?;
    extend_tool_call_argument_grounding(frontend.prompt_encoder, &conversation, &mut rendered);
    let image_sources = rendered
        .image_sources
        .into_iter()
        .map(|source| match source {
            ImageSource::DataUrl { data_url, .. } => Ok(data_url),
            _ => Err(invalid("image input requires a data URL")),
        })
        .collect::<Result<Vec<_>>>()?;
    let mut checkpoint_hints = rendered.checkpoint_hints.clone();
    if assistant_hints.iter().any(|(_, hints)| !hints.is_empty()) {
        let assistant = SpecialToken::Assistant.default_str();
        let thinking_end = SpecialToken::ThinkingEnd.default_str();
        let mut messages = assistant_hints.iter();
        for bounds in rendered.message_boundaries.windows(2) {
            let ranges = rendered
                .special_ranges
                .iter()
                .filter(|r| r.start >= bounds[0] && r.end <= bounds[1]);
            let Some(marker) = ranges
                .clone()
                .find(|r| &rendered.prompt[(*r).clone()] == assistant)
            else {
                continue;
            };
            let Some((content, hints)) = messages.next() else {
                return Err(invalid("unexpected rendered assistant message"));
            };
            if hints.is_empty() {
                continue;
            }
            let end = ranges
                .filter(|r| r.start >= marker.end)
                .find(|r| &rendered.prompt[(*r).clone()] == thinking_end)
                .ok_or_else(|| invalid("rendered assistant message lacks a thinking delimiter"))?
                .end;
            if rendered.prompt.get(end..end + content.len()) != Some(content.as_str()) {
                return Err(invalid(
                    "rendered assistant content does not match checkpoint hints",
                ));
            }
            checkpoint_hints.extend(hints.iter().map(|&offset| end + offset));
        }
        if messages.next().is_some() {
            return Err(invalid("rendered assistant message is missing"));
        }
    }
    if checkpoint_hints.is_empty()
        && !rendered.message_boundaries.windows(2).any(|w| w[0] > w[1])
        && let Some(super::RenderedPrefix {
            kind:
                super::prefix::PrefixKind::Deepseek {
                    text: prev_text,
                    token_ids: prev_ids,
                    special_cuts: prev_cuts,
                    mark_ends: prev_marks,
                },
        }) = previous
    {
        let lcp = super::prefix::longest_common_prefix(
            rendered.prompt.as_bytes(),
            prev_text.as_bytes(),
        );
        let mut matched = 0usize;
        let mut cut_byte = 0usize;
        let mut cut_tok = 0usize;
        let mut prefix_images = 0usize;
        for (range, &(s_start, s_end, tok_end, is_image)) in
            rendered.special_ranges.iter().zip(prev_cuts.iter())
        {
            if range.start != s_start
                || range.end != s_end
                || s_end > lcp
                || tok_end > prev_ids.len()
            {
                break;
            }
            matched += 1;
            cut_byte = s_end;
            cut_tok = tok_end;
            if is_image {
                prefix_images += 1;
            }
        }
        if matched > 0
            && cut_tok > 0
            && !rendered
                .message_boundaries
                .iter()
                .filter(|&&b| b < cut_byte)
                .any(|&b| prev_marks.binary_search_by_key(&b, |(m, _)| *m).is_err())
        {
            let mut special_cuts = if build_prefix {
                let mut cuts = Vec::with_capacity(rendered.special_ranges.len());
                cuts.extend_from_slice(&prev_cuts[..matched]);
                cuts
            } else {
                Vec::new()
            };
            let (suffix_ids, suffix_offsets) = encode_deepseek_segment(
                frontend,
                &rendered.prompt,
                &rendered.special_ranges[matched..],
                DeepseekSegmentPrefix {
                    start_byte: cut_byte,
                    token_base: cut_tok,
                    initial_images: prefix_images,
                },
                image_sources.len(),
                build_prefix.then_some(&mut special_cuts),
            )?;
            let total_tokens = cut_tok + suffix_ids.len();
            if let Some((mut message_boundaries, suffix_byte_marks)) =
                super::prefix::resolve_prefix_marks(
                    &rendered.message_boundaries,
                    cut_byte,
                    cut_tok,
                    total_tokens,
                    prev_marks,
                )
            {
                let suffix_len = rendered.prompt.len() - cut_byte;
                let suffix_boundary_tokens = super::boundaries::token_ends(
                    &suffix_byte_marks,
                    &[],
                    &suffix_offsets,
                    suffix_len,
                )?;
                for tok in suffix_boundary_tokens {
                    let shifted = cut_tok + tok;
                    if shifted < total_tokens && message_boundaries.last() != Some(&shifted) {
                        message_boundaries.push(shifted);
                    }
                }
                let mut token_ids = Vec::with_capacity(total_tokens);
                token_ids.extend_from_slice(&prev_ids[..cut_tok]);
                token_ids.extend_from_slice(&suffix_ids);
                let next_prefix = build_prefix.then(|| {
                    let suffix_marks = super::prefix::record_mark_ends(
                        &suffix_byte_marks,
                        &suffix_offsets,
                        suffix_len,
                    );
                    let mut mark_ends: Vec<(usize, Option<usize>)> = prev_marks
                        .iter()
                        .copied()
                        .filter(|&(b, _)| b < cut_byte)
                        .collect();
                    if rendered.message_boundaries.contains(&cut_byte) {
                        mark_ends.push((cut_byte, Some(cut_tok)));
                    }
                    for (b, tok) in suffix_marks {
                        mark_ends.push((b + cut_byte, tok.map(|t| t + cut_tok)));
                    }
                    super::RenderedPrefix {
                        kind: super::prefix::PrefixKind::Deepseek {
                            text: rendered.prompt.clone(),
                            token_ids: token_ids.clone(),
                            special_cuts,
                            mark_ends,
                        },
                    }
                });
                return Ok((
                    RenderedPrompt {
                        text: rendered.prompt,
                        token_ids,
                        image_sources,
                        image_checkpoint_hints: Vec::new(),
                        ordinary: Vec::new(),
                        message_boundaries,
                    },
                    next_prefix,
                    cut_tok,
                ));
            }
        }
    }
    let mut special_cuts = if build_prefix {
        Vec::with_capacity(rendered.special_ranges.len())
    } else {
        Vec::new()
    };
    let (token_ids, offsets) = encode_deepseek_segment(
        frontend,
        &rendered.prompt,
        &rendered.special_ranges,
        DeepseekSegmentPrefix::default(),
        image_sources.len(),
        build_prefix.then_some(&mut special_cuts),
    )?;
    let message_boundaries = super::boundaries::token_ends(
        &rendered.message_boundaries,
        &checkpoint_hints,
        &offsets,
        rendered.prompt.len(),
    )?;
    let next_prefix = build_prefix.then(|| {
        let mark_ends = super::prefix::record_mark_ends(
            &rendered.message_boundaries,
            &offsets,
            rendered.prompt.len(),
        );
        super::RenderedPrefix {
            kind: super::prefix::PrefixKind::Deepseek {
                text: rendered.prompt.clone(),
                token_ids: token_ids.clone(),
                special_cuts,
                mark_ends,
            },
        }
    });
    Ok((
        RenderedPrompt {
            text: rendered.prompt,
            token_ids,
            image_sources,
            image_checkpoint_hints: Vec::new(),
            ordinary: Vec::new(),
            message_boundaries,
        },
        next_prefix,
        0,
    ))
}

#[derive(Clone, Copy, Default)]
struct DeepseekSegmentPrefix {
    start_byte: usize,
    token_base: usize,
    initial_images: usize,
}

fn encode_deepseek_segment(
    frontend: &Frontend,
    prompt: &str,
    special_ranges: &[std::ops::Range<usize>],
    prefix: DeepseekSegmentPrefix,
    expected_images: usize,
    mut special_cuts: Option<&mut Vec<(usize, usize, usize, bool)>>,
) -> Result<(Vec<u32>, Vec<(usize, usize)>)> {
    let mut special_ids = Vec::with_capacity(special_ranges.len());
    let mut ordinary_spans = Vec::new();
    let mut start = prefix.start_byte;
    let mut image_count = prefix.initial_images;
    let added = frontend.tokenizer.get_added_vocabulary().get_vocab();
    for range in special_ranges {
        if start < range.start {
            ordinary_spans.push((&prompt[start..range.start], false));
        }
        let special = &prompt[range.clone()];
        let is_image = special == IMAGE_SPECIAL_TOKEN;
        let id = if is_image {
            image_count += 1;
            frontend.image_placeholder_token_id.ok_or_else(|| {
                invalid("image inputs require a prepared image placeholder token ID")
            })?
        } else {
            added
                .get(special)
                .copied()
                .ok_or_else(|| invalid(format!("missing DeepSeek special token: {special}")))?
        };
        special_ids.push((id, is_image));
        start = range.end;
    }
    if start < prompt.len() {
        ordinary_spans.push((&prompt[start..], false));
    }
    if image_count != expected_images {
        return Err(invalid(
            "image placeholder count does not match image sources",
        ));
    }
    let encoded = frontend.encode_spans(&ordinary_spans)?;
    let total = special_ids.len() + encoded.total_tokens();
    let mut token_ids = Vec::with_capacity(total);
    let mut offsets = Vec::with_capacity(total);
    let mut span_idx = 0usize;
    let mut pos = prefix.start_byte;
    for (range, (id, is_image)) in special_ranges.iter().zip(special_ids) {
        if pos < range.start {
            let (part_ids, part_offsets) = encoded.get(span_idx);
            token_ids.extend_from_slice(part_ids);
            offsets.extend(
                part_offsets
                    .iter()
                    .map(|&(a, b)| (pos + a - prefix.start_byte, pos + b - prefix.start_byte)),
            );
            span_idx += 1;
        }
        token_ids.push(id);
        offsets.push((range.start - prefix.start_byte, range.end - prefix.start_byte));
        if let Some(cuts) = special_cuts.as_deref_mut() {
            cuts.push((
                range.start,
                range.end,
                prefix.token_base + token_ids.len(),
                is_image,
            ));
        }
        pos = range.end;
    }
    if pos < prompt.len() {
        let (part_ids, part_offsets) = encoded.get(span_idx);
        token_ids.extend_from_slice(part_ids);
        offsets.extend(
            part_offsets
                .iter()
                .map(|&(a, b)| (pos + a - prefix.start_byte, pos + b - prefix.start_byte)),
        );
    }
    Ok((token_ids, offsets))
}

impl Frontend {
    pub fn image_placeholder_token_id(&self) -> Result<u32> {
        if let Some(id) = self.image_placeholder_token_id {
            return Ok(id);
        }
        let ids = self.encode("<｜deepseek_image｜>", false)?;
        if ids.len() != 1 {
            return Err(invalid("image placeholder must encode to one token"));
        }
        Ok(ids[0])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn content_accepts_case_insensitive_image_data_url_prefix() {
        let blocks = serde_json::json!([
            {"type": "image_url", "image_url": {"url": "DATA:IMAGE/JPEG;CHARSET=UTF-8;BASE64,AA=="}},
            {"type": "text", "text": "describe"}
        ]);
        let (_, images) = content(&blocks, &[]).unwrap();
        assert_eq!(images.len(), 1);

        let bad = serde_json::json!([
            {"type": "image_url", "image_url": {"url": "https://example.com/photo.png"}}
        ]);
        assert!(content(&bad, &[]).is_err());

        let non_ascii = serde_json::json!([
            {"type": "image_url", "image_url": {"url": "éééééééééééé"}}
        ]);
        assert!(content(&non_ascii, &[]).is_err());
    }
}
