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

#[derive(Clone, Debug, Default)]
struct MessageProvenance {
    /// Sorted, disjoint byte ranges relative to this message's `content` string.
    untrusted_bytes: Vec<(usize, usize)>,
    /// Per-image untrusted flags, 1:1 with this message's `image_sources`.
    untrusted_images: Vec<bool>,
}

fn parse_internal_utf8_spans(value: Option<&Json>, text: &str) -> Result<Vec<(usize, usize)>> {
    let Some(value) = value.filter(|v| !v.is_null()) else {
        return Ok(Vec::new());
    };
    let items = value
        .as_array()
        .ok_or_else(|| invalid("_untrusted_utf8_spans must be an array of [start, end] pairs"))?;
    if items.is_empty() {
        return Ok(Vec::new());
    }
    let mut spans = Vec::with_capacity(items.len());
    for item in items {
        let pair = item
            .as_array()
            .filter(|a| a.len() == 2)
            .ok_or_else(|| invalid("each _untrusted_utf8_spans entry must be a [start, end] pair"))?;
        let start = pair[0]
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| invalid("_untrusted_utf8_spans start must be a non-negative integer"))?;
        let end = pair[1]
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| invalid("_untrusted_utf8_spans end must be a non-negative integer"))?;
        if start >= end || end > text.len() || !text.is_char_boundary(start) || !text.is_char_boundary(end) {
            return Err(invalid(format!(
                "_untrusted_utf8_spans entry [{start}, {end}] is out of bounds or not on UTF-8 char boundaries"
            )));
        }
        spans.push((start, end));
    }
    spans.sort_unstable_by_key(|&(s, e)| (s, e));
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(spans.len());
    for (start, end) in spans {
        if let Some(last) = merged.last_mut()
            && start <= last.1
        {
            last.1 = last.1.max(end);
        } else {
            merged.push((start, end));
        }
    }
    Ok(merged)
}

fn content(
    value: &Json,
    msg_untrusted_spans: Option<&Json>,
    hints: &[Json],
) -> Result<(Prompt, Vec<ImageSource>, MessageProvenance)> {
    let mut prompt = Prompt::new();
    let mut images = Vec::new();
    let mut provenance = MessageProvenance::default();
    if value.is_null() {
        if msg_untrusted_spans
            .and_then(Json::as_array)
            .is_some_and(|a| !a.is_empty())
        {
            return Err(invalid(
                "_untrusted_utf8_spans cannot be set on null message content",
            ));
        }
        return Ok((prompt, images, provenance));
    }
    if let Some(text) = value.as_str() {
        provenance.untrusted_bytes = parse_internal_utf8_spans(msg_untrusted_spans, text)?;
        prompt.push_plain(text);
        for _ in hints {
            prompt.mark_checkpoint(text.len());
        }
        return Ok((prompt, images, provenance));
    }
    if msg_untrusted_spans
        .and_then(Json::as_array)
        .is_some_and(|a| !a.is_empty())
    {
        return Err(invalid(
            "message-level _untrusted_utf8_spans requires string content",
        ));
    }
    let parts = value
        .as_array()
        .ok_or_else(|| invalid("message content must be text or content blocks"))?;
    for (index, part) in parts.iter().enumerate() {
        if index != 0 {
            prompt.push_plain("\n\n");
        }
        let part_base = prompt.as_str().len();
        match part["type"].as_str() {
            Some("text") => {
                let text = part["text"]
                    .as_str()
                    .ok_or_else(|| invalid("text content must be a string"))?;
                let local_spans =
                    parse_internal_utf8_spans(part.get("_untrusted_utf8_spans"), text)?;
                for (s, e) in local_spans {
                    provenance.untrusted_bytes.push((part_base + s, part_base + e));
                }
                prompt.push_plain(text);
            }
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
                let untrusted = part
                    .get("_untrusted")
                    .and_then(Json::as_bool)
                    .unwrap_or(false);
                provenance.untrusted_images.push(untrusted);
            }
            _ => return Err(invalid("unsupported DeepSeek content block")),
        }
        if hints.contains(&Json::from(index + 1))
            || (hints == [Json::from(0)] && index + 1 == parts.len())
        {
            prompt.mark_checkpoint(prompt.as_str().len());
        }
    }
    Ok((prompt, images, provenance))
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
) -> Result<(
    Conversation,
    Vec<(String, Vec<usize>)>,
    Option<u8>,
    Vec<MessageProvenance>,
)> {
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
    let mut tools = Vec::new();
    if let Some(value) = options.get("tools").filter(|v| !v.is_null()) {
        for tool in value
            .as_array()
            .ok_or_else(|| invalid("tools must be an array"))?
        {
            let function = tool.get("function").unwrap_or(tool);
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
                defer_loading: false,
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
    }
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
    let mut provenances = Vec::with_capacity(messages.len());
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
        let (prompt, image_sources, provenance) = content(
            &message["content"],
            message.get("_untrusted_utf8_spans"),
            block_hints,
        )?;
        let role = message["role"]
            .as_str()
            .ok_or_else(|| invalid("message requires a role"))?;
        if !image_sources.is_empty() && !matches!(role, "user" | "tool") {
            return Err(invalid("images require user or tool messages"));
        }
        if matches!(role, "system" | "developer")
            && (!provenance.untrusted_bytes.is_empty()
                || provenance.untrusted_images.iter().any(|&u| u))
        {
            return Err(invalid(
                "system and developer messages cannot carry untrusted provenance",
            ));
        }
        provenances.push(provenance);
        converted.push(match role {
            "system" | "developer" => InputMessage::System {
                content: prompt,
                image_sources,
                tools: None,
            },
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
        provenances,
    ))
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

fn normalize_dsv41_with_provenance(
    conversation: &Conversation,
    provenances: &[MessageProvenance],
) -> Vec<(InputMessage, MessageProvenance)> {
    let mut norm: Vec<(InputMessage, MessageProvenance)> = Vec::with_capacity(conversation.messages.len());
    for (message, prov) in conversation.messages.iter().cloned().zip(provenances.iter().cloned()) {
        match (norm.last_mut(), message) {
            (
                Some((
                    InputMessage::User {
                        content: previous,
                        image_sources: previous_image_sources,
                    },
                    prev_prov,
                )),
                InputMessage::User {
                    content,
                    image_sources,
                },
            ) => {
                // Matches `dsv41::normalize_messages`: always inserts "\n\n" between adjacent Users.
                let shift = previous.as_str().len() + 2;
                previous.push_plain("\n\n");
                *previous += content;
                previous_image_sources.extend(image_sources);
                prev_prov
                    .untrusted_bytes
                    .extend(prov.untrusted_bytes.into_iter().map(|(s, e)| (s + shift, e + shift)));
                prev_prov.untrusted_images.extend(prov.untrusted_images);
            }
            (Some((InputMessage::LatestReminder { .. }, _)), InputMessage::LatestReminder { .. }) => {}
            (_, message) => norm.push((message, prov)),
        }
    }
    // Matches `dsv41::sort_tool_results_by_call_order` (stable sort within each User/Tool run).
    let mut call_ids_in_order: Vec<String> = Vec::new();
    let mut index = 0usize;
    while index < norm.len() {
        match &norm[index].0 {
            InputMessage::Assistant {
                tool_calls: Some(tool_calls),
                ..
            } if !tool_calls.is_empty() => {
                call_ids_in_order = tool_calls.iter().map(|tc| tc.id.clone()).collect();
                index += 1;
            }
            InputMessage::User { .. } | InputMessage::Tool { .. } => {
                let start = index;
                while index < norm.len()
                    && matches!(norm[index].0, InputMessage::User { .. } | InputMessage::Tool { .. })
                {
                    index += 1;
                }
                let tool_result_indices: Vec<usize> = (start..index)
                    .filter(|&ri| {
                        matches!(
                            norm[ri].0,
                            InputMessage::Tool {
                                tool_call_id: Some(_),
                                ..
                            }
                        )
                    })
                    .collect();
                if tool_result_indices.len() > 1 && !call_ids_in_order.is_empty() {
                    let mut tools: Vec<(InputMessage, MessageProvenance)> = tool_result_indices
                        .iter()
                        .map(|&ri| {
                            std::mem::replace(
                                &mut norm[ri],
                                (
                                    InputMessage::LatestReminder {
                                        content: String::new(),
                                    },
                                    MessageProvenance::default(),
                                ),
                            )
                        })
                        .collect();
                    tools.sort_by_key(|(msg, _)| match msg {
                        InputMessage::Tool { tool_call_id, .. } => call_ids_in_order
                            .iter()
                            .position(|id| Some(id) == tool_call_id.as_ref())
                            .unwrap_or(0),
                        _ => 0,
                    });
                    for (&ri, item) in tool_result_indices.iter().zip(tools) {
                        norm[ri] = item;
                    }
                }
            }
            _ => index += 1,
        }
    }
    let renders_tool_prompt =
        conversation.tool_choice != ToolChoice::None && !conversation.tools.is_empty();
    let has_response_format = matches!(
        conversation.response_format,
        ResponseFormat::JsonObject | ResponseFormat::JsonSchema(_)
    );
    if (renders_tool_prompt || has_response_format)
        && !matches!(norm.first().map(|(m, _)| m), Some(InputMessage::System { .. }))
    {
        norm.insert(
            0,
            (
                InputMessage::System {
                    content: Prompt::new(),
                    image_sources: Vec::new(),
                    tools: None,
                },
                MessageProvenance::default(),
            ),
        );
    }
    norm
}

fn normalize_dsv4_with_provenance(
    conversation: &Conversation,
    provenances: &[MessageProvenance],
) -> Vec<(InputMessage, MessageProvenance)> {
    let mut system_messages = Vec::new();
    let mut other_messages: Vec<(InputMessage, MessageProvenance)> = Vec::new();
    for (message, prov) in conversation.messages.iter().cloned().zip(provenances.iter().cloned()) {
        match (other_messages.last_mut(), message) {
            (
                _,
                InputMessage::System {
                    content,
                    image_sources,
                    ..
                },
            ) => {
                if !content.is_empty() {
                    system_messages.push((
                        InputMessage::System {
                            content,
                            image_sources,
                            tools: None,
                        },
                        prov,
                    ));
                }
            }
            (
                Some((
                    InputMessage::User {
                        content: previous,
                        image_sources: previous_image_sources,
                    },
                    prev_prov,
                )),
                InputMessage::User {
                    content,
                    image_sources,
                },
            ) => {
                // Matches `dsv4::normalize_messages`: inserts "\n\n" only when both are non-empty.
                if !content.is_empty() {
                    let shift = if !previous.is_empty() {
                        let s = previous.as_str().len() + 2;
                        previous.push_plain("\n\n");
                        s
                    } else {
                        0
                    };
                    *previous += content;
                    prev_prov
                        .untrusted_bytes
                        .extend(prov.untrusted_bytes.into_iter().map(|(s, e)| (s + shift, e + shift)));
                }
                previous_image_sources.extend(image_sources);
                prev_prov.untrusted_images.extend(prov.untrusted_images);
            }
            (_, message) => other_messages.push((message, prov)),
        }
    }
    let mut tool_result_ranges = Vec::new();
    for (index, (message, _)) in other_messages.iter_mut().enumerate() {
        if let InputMessage::Assistant {
            tool_calls: Some(tool_calls),
            ..
        } = message
        {
            tool_calls.sort_by(|a, b| a.id.cmp(&b.id));
            if !tool_calls.is_empty() {
                tool_result_ranges.push(index + 1..index + 1 + tool_calls.len());
            }
        }
    }
    for range in tool_result_ranges {
        let Some(results) = other_messages.get_mut(range) else {
            continue;
        };
        fn tool_sort_key(m: &InputMessage) -> (bool, Option<&str>) {
            match m {
                InputMessage::Tool { tool_call_id, .. } => (false, tool_call_id.as_deref()),
                _ => (true, None),
            }
        }
        results.sort_by(|(a, _), (b, _)| tool_sort_key(a).cmp(&tool_sort_key(b)));
    }
    system_messages.extend(other_messages);
    let renders_tool_prompt =
        conversation.tool_choice != ToolChoice::None && !conversation.tools.is_empty();
    let has_response_format = matches!(
        conversation.response_format,
        ResponseFormat::JsonObject | ResponseFormat::JsonSchema(_)
    );
    if renders_tool_prompt || has_response_format {
        let mut insert_at = system_messages
            .iter()
            .position(|(m, _)| !matches!(m, InputMessage::System { .. }))
            .unwrap_or(system_messages.len());
        let empty_sys = || {
            (
                InputMessage::System {
                    content: Prompt::new(),
                    image_sources: Vec::new(),
                    tools: None,
                },
                MessageProvenance::default(),
            )
        };
        if insert_at == 0 {
            system_messages.insert(0, empty_sys());
            insert_at = 1;
        }
        if renders_tool_prompt {
            system_messages.insert(insert_at, empty_sys());
            insert_at += 1;
        }
        if has_response_format {
            system_messages.insert(insert_at, empty_sys());
        }
    }
    system_messages
}

/// Propagates part-attached UTF-8 byte spans and per-image untrusted flags through
/// `DeepseekV4`/`DeepseekV41` normalization and rendering using exact closed-form byte
/// arithmetic (zero substring search), guarded by fail-closed slice equality checks.
fn propagate_provenance(
    encoder: PromptEncoder,
    conversation: &Conversation,
    provenances: &[MessageProvenance],
    rendered: &deepseek_recipe_encoding::RenderedPrompt,
) -> Result<(Vec<(usize, usize)>, Vec<usize>)> {
    if provenances
        .iter()
        .all(|p| p.untrusted_bytes.is_empty() && !p.untrusted_images.iter().any(|&u| u))
    {
        return Ok((Vec::new(), Vec::new()));
    }
    let norm = match encoder {
        PromptEncoder::DeepseekV41 => normalize_dsv41_with_provenance(conversation, provenances),
        PromptEncoder::DeepseekV4 => normalize_dsv4_with_provenance(conversation, provenances),
        PromptEncoder::Jinja | PromptEncoder::TmlV0 | PromptEncoder::RawText => unreachable!(),
    };
    if norm.len() + 1 != rendered.message_boundaries.len() {
        return Err(invalid(format!(
            "normalized DeepSeek message count {} does not match rendered boundary count {}",
            norm.len(),
            rendered.message_boundaries.len()
        )));
    }
    const TOOL_OPEN: &str = "<tool_result>";
    const TOOL_CLOSE: &str = "</tool_result>";
    let user_token = SpecialToken::User.default_str();
    let thinking_end_token = SpecialToken::ThinkingEnd.default_str();
    let mut global_bytes: Vec<(usize, usize)> = Vec::new();
    let mut all_untrusted_images: Vec<bool> = Vec::new();
    for (idx, (msg, prov)) in norm.iter().enumerate() {
        if matches!(
            msg,
            InputMessage::System { .. } | InputMessage::User { .. } | InputMessage::Tool { .. }
        ) {
            all_untrusted_images.extend(prov.untrusted_images.iter().copied());
        }
        if prov.untrusted_bytes.is_empty() {
            continue;
        }
        let msg_start = rendered.message_boundaries[idx];
        let msg_end = rendered.message_boundaries[idx + 1];
        if msg_start > msg_end || msg_end > rendered.prompt.len() {
            return Err(invalid("rendered DeepSeek message boundaries are out of range"));
        }
        match msg {
            InputMessage::User { content, .. } => {
                let text = content.as_str();
                let content_end = msg_end;
                let content_start = content_end
                    .checked_sub(text.len())
                    .filter(|&s| s >= msg_start)
                    .ok_or_else(|| invalid("rendered DeepSeek user content length exceeds message bounds"))?;
                let prefix = &rendered.prompt[msg_start..content_start];
                if idx > 0 {
                    let prev_is_user_or_tool = matches!(
                        norm[idx - 1].0,
                        InputMessage::User { .. } | InputMessage::Tool { .. }
                    );
                    let expected_prefix = if prev_is_user_or_tool { "\n\n" } else { user_token };
                    if prefix != expected_prefix {
                        return Err(invalid(
                            "rendered DeepSeek user prefix does not match expected structural delimiter",
                        ));
                    }
                } else if !prefix.ends_with(user_token) {
                    return Err(invalid(
                        "rendered leading DeepSeek user prefix does not end with user token",
                    ));
                }
                if rendered.prompt.get(content_start..content_end) != Some(text) {
                    return Err(invalid(
                        "rendered DeepSeek user content failed fail-closed provenance alignment check",
                    ));
                }
                for &(s, e) in &prov.untrusted_bytes {
                    let (bs, be) = (content_start + s, content_start + e);
                    if rendered.prompt.get(bs..be) != text.get(s..e) {
                        return Err(invalid(
                            "rendered DeepSeek user untrusted slice failed byte-exact verification",
                        ));
                    }
                    global_bytes.push((bs, be));
                }
            }
            InputMessage::Tool { content, .. } => {
                let text = content.as_str();
                let content_end = msg_end
                    .checked_sub(TOOL_CLOSE.len())
                    .ok_or_else(|| invalid("rendered DeepSeek tool message missing closing tag"))?;
                let content_start = content_end
                    .checked_sub(text.len())
                    .ok_or_else(|| invalid("rendered DeepSeek tool content length exceeds message bounds"))?;
                let open_start = content_start
                    .checked_sub(TOOL_OPEN.len())
                    .filter(|&s| s >= msg_start)
                    .ok_or_else(|| invalid("rendered DeepSeek tool message missing opening tag"))?;
                if rendered.prompt.get(open_start..content_start) != Some(TOOL_OPEN)
                    || rendered.prompt.get(content_end..msg_end) != Some(TOOL_CLOSE)
                    || rendered.prompt.get(content_start..content_end) != Some(text)
                {
                    return Err(invalid(
                        "rendered DeepSeek tool_result failed fail-closed provenance alignment check",
                    ));
                }
                let prefix = &rendered.prompt[msg_start..open_start];
                if idx > 0 {
                    let use_sep = match encoder {
                        PromptEncoder::DeepseekV41 => matches!(
                            norm[idx - 1].0,
                            InputMessage::User { .. } | InputMessage::Tool { .. }
                        ),
                        PromptEncoder::DeepseekV4 => matches!(norm[idx - 1].0, InputMessage::Tool { .. }),
                        _ => unreachable!(),
                    };
                    let expected_prefix = if use_sep { "\n\n" } else { user_token };
                    if prefix != expected_prefix {
                        return Err(invalid(
                            "rendered DeepSeek tool prefix does not match expected structural delimiter",
                        ));
                    }
                } else if !prefix.ends_with(user_token) {
                    return Err(invalid(
                        "rendered leading DeepSeek tool prefix does not end with user token",
                    ));
                }
                for &(s, e) in &prov.untrusted_bytes {
                    let (bs, be) = (content_start + s, content_start + e);
                    if rendered.prompt.get(bs..be) != text.get(s..e) {
                        return Err(invalid(
                            "rendered DeepSeek tool untrusted slice failed byte-exact verification",
                        ));
                    }
                    global_bytes.push((bs, be));
                }
            }
            InputMessage::Assistant { content, .. } => {
                let thinking_end = rendered
                    .special_ranges
                    .iter()
                    .filter(|r| r.start >= msg_start && r.end <= msg_end)
                    .find(|r| &rendered.prompt[(*r).clone()] == thinking_end_token)
                    .ok_or_else(|| {
                        invalid("rendered DeepSeek assistant message lacks a thinking delimiter")
                    })?
                    .end;
                let content_start = thinking_end;
                let content_end = content_start
                    .checked_add(content.len())
                    .filter(|&e| e <= msg_end)
                    .ok_or_else(|| invalid("rendered DeepSeek assistant content exceeds message bounds"))?;
                if rendered.prompt.get(content_start..content_end) != Some(content.as_str()) {
                    return Err(invalid(
                        "rendered DeepSeek assistant content failed fail-closed provenance alignment check",
                    ));
                }
                for &(s, e) in &prov.untrusted_bytes {
                    let (bs, be) = (content_start + s, content_start + e);
                    if rendered.prompt.get(bs..be) != content.get(s..e) {
                        return Err(invalid(
                            "rendered DeepSeek assistant untrusted slice failed byte-exact verification",
                        ));
                    }
                    global_bytes.push((bs, be));
                }
            }
            InputMessage::System { .. } | InputMessage::LatestReminder { .. } => {
                return Err(invalid(
                    "system and reminder messages cannot carry untrusted provenance",
                ));
            }
        }
    }
    if all_untrusted_images.len() != rendered.image_sources.len() {
        return Err(invalid(format!(
            "image provenance count {} does not match rendered image count {}",
            all_untrusted_images.len(),
            rendered.image_sources.len()
        )));
    }
    if global_bytes.len() > 1 {
        global_bytes.sort_unstable_by_key(|&(s, e)| (s, e));
        let mut merged: Vec<(usize, usize)> = Vec::with_capacity(global_bytes.len());
        for (start, end) in global_bytes {
            if let Some(last) = merged.last_mut()
                && start <= last.1
            {
                last.1 = last.1.max(end);
            } else {
                merged.push((start, end));
            }
        }
        global_bytes = merged;
    }
    let untrusted_image_indices = all_untrusted_images
        .into_iter()
        .enumerate()
        .filter_map(|(idx, untrusted)| untrusted.then_some(idx))
        .collect();
    Ok((global_bytes, untrusted_image_indices))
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
    let (conversation, assistant_hints, reasoning_effort_score, provenances) =
        conversation(frontend, messages, options)?;
    let rendered = official(
        frontend.prompt_encoder,
        &conversation,
        reasoning_effort_score,
    )?;
    let (global_untrusted_bytes, untrusted_image_indices) = propagate_provenance(
        frontend.prompt_encoder,
        &conversation,
        &provenances,
        &rendered,
    )?;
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
                    untrusted_span_cache: prev_span_cache,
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
        // Fail closed to cold full-offset encode whenever any untrusted byte span
        // straddles `cut_byte` OR misses `prev_span_cache` inside `[0..cut_byte)` (C2/C3 flip).
        let mut prefix_span_entries: Vec<((usize, usize), [u32; 2])> = Vec::new();
        let mut suffix_untrusted_bytes: Vec<(usize, usize)> = Vec::new();
        let mut spans_cacheable = true;
        if matched > 0 && cut_tok > 0 && !global_untrusted_bytes.is_empty() {
            for &(bs, be) in &global_untrusted_bytes {
                if bs < cut_byte && be > cut_byte {
                    spans_cacheable = false;
                    break;
                }
                if be <= cut_byte {
                    match prev_span_cache.binary_search_by_key(&(bs, be), |&(range, _)| range) {
                        Ok(idx) if (prev_span_cache[idx].1[1] as usize) <= cut_tok => {
                            prefix_span_entries.push(prev_span_cache[idx]);
                        }
                        _ => {
                            spans_cacheable = false;
                            break;
                        }
                    }
                } else {
                    suffix_untrusted_bytes.push((bs - cut_byte, be - cut_byte));
                }
            }
        }
        if matched > 0
            && cut_tok > 0
            && spans_cacheable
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
                let suffix_span_entries = super::prefix::map_byte_spans_to_token_spans(
                    &suffix_untrusted_bytes,
                    cut_byte,
                    &suffix_offsets,
                    cut_tok,
                )?;
                let mut all_span_entries = prefix_span_entries;
                all_span_entries.extend(suffix_span_entries);
                let untrusted_token_spans =
                    super::prefix::merge_mapped_token_spans(&all_span_entries);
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
                            untrusted_span_cache: all_span_entries,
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
                        untrusted_token_spans,
                        untrusted_image_indices,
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
    let all_span_entries = super::prefix::map_byte_spans_to_token_spans(
        &global_untrusted_bytes,
        0,
        &offsets,
        0,
    )?;
    let untrusted_token_spans = super::prefix::merge_mapped_token_spans(&all_span_entries);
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
                untrusted_span_cache: all_span_entries,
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
            untrusted_token_spans,
            untrusted_image_indices,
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
        let (_, images, _) = content(&blocks, None, &[]).unwrap();
        assert_eq!(images.len(), 1);

        let bad = serde_json::json!([
            {"type": "image_url", "image_url": {"url": "https://example.com/photo.png"}}
        ]);
        assert!(content(&bad, None, &[]).is_err());

        let non_ascii = serde_json::json!([
            {"type": "image_url", "image_url": {"url": "éééééééééééé"}}
        ]);
        assert!(content(&non_ascii, None, &[]).is_err());
    }
}
