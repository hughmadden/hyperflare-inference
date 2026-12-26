/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Protocol-neutral inputs lowered only at the model frontend boundary.

use crate::{AdmissionError, Error, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

#[derive(Clone, Debug, PartialEq)]
pub enum Input {
    Conversation(Vec<Message>),
    Raw(Vec<RawPrompt>),
}
#[derive(Clone, Debug, PartialEq)]
pub enum RawPrompt {
    Text(String),
    Tokens(Vec<u32>),
}
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    Developer,
    User,
    Assistant,
    Tool,
}
#[derive(Clone, Debug, PartialEq)]
pub struct Message {
    pub role: Role,
    pub parts: Vec<Part>,
    pub phase: Option<String>,
}
#[derive(Clone, Debug, PartialEq)]
pub enum Part {
    Text {
        text: String,
        untrusted_bytes: Vec<(usize, usize)>,
        /// True iff the wire message or content part explicitly declared `"trust"` or
        /// `"untrusted_utf8_spans"`. Used for per-part orphaned-fence detection and
        /// intentionally excluded from KV/prefix cache hashing.
        provenance_declared: bool,
    },
    Image {
        url: String,
        untrusted: bool,
    },
    Reasoning(String),
    ToolCall {
        id: Option<String>,
        name: String,
        arguments: Value,
        arguments_source: Option<String>,
    },
    ToolResult {
        id: Option<String>,
        /// The tool name a client gave the result, independent of its call.
        name: Option<String>,
        content: Vec<Part>,
        is_error: bool,
    },
}
impl Part {
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text {
            text: text.into(),
            untrusted_bytes: Vec::new(),
            provenance_declared: false,
        }
    }

    pub fn image(url: impl Into<String>) -> Self {
        Self::Image {
            url: url.into(),
            untrusted: false,
        }
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct Tool {
    pub name: String,
    pub namespace: Option<String>,
    pub namespace_description: Option<String>,
    pub description: String,
    pub parameters: Value,
    /// Raw JSON text of `parameters` for `strict: true` tools when decoded from
    /// wire bytes, preserving exact decimal tokens prior to binary64 parsing.
    pub raw_parameters: Option<String>,
    /// Whether the client declared `parameters`; `parameters` holds an empty
    /// object schema otherwise.
    pub declared_parameters: bool,
    pub strict: bool,
    pub custom: bool,
    pub grammar: Option<ToolGrammar>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ToolGrammar {
    pub syntax: String,
    pub source: String,
}
#[derive(Clone, Debug, PartialEq)]
pub enum ToolChoice {
    Auto,
    None,
    Required,
    Named(String),
    /// Grammar- and validator-only subset of declared tools that leaves the rendered prompt
    /// prefix invariant (`options["tools"]` and system instructions stay untouched).
    Allowed {
        tools: Vec<String>,
        required: bool,
    },
}
impl Tool {
    pub fn native_name(&self) -> String {
        match &self.namespace {
            Some(ns) => format!("{ns}__{}", self.name),
            None => self.name.clone(),
        }
    }
}
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct Sampling {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k: Option<serde_json::Number>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repetition_penalty: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f64>,
}
#[derive(Clone, Debug, PartialEq)]
pub enum Constraint {
    JsonObject,
    Json(Value),
    Lark(String),
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Effort {
    /// Below low. Prompt formats without a minimal level render low effort.
    Minimal,
    Low,
    /// Between low and high. Prompt formats without a distinct medium level render high effort.
    Medium,
    High,
    Max,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LogprobOptions {
    pub ids: Vec<u32>,
    pub top: usize,
    pub token_ids: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ThinkingBudget {
    Required(u64),
    Advisory(u64),
}
impl ThinkingBudget {
    pub fn tokens(self) -> u64 {
        match self {
            Self::Required(tokens) | Self::Advisory(tokens) => tokens,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Options {
    pub sampling: Sampling,
    pub core_parameters: crate::model::CoreParameters,
    pub untrusted_spans: Vec<[u32; 2]>,
    pub untrusted_image_indices: Vec<usize>,
    /// True when any message or content part supplied client W1 provenance fields
    /// (`"trust"` or `"untrusted_utf8_spans"`), including `"trusted"` or `[]`.
    pub w1_provenance_supplied: bool,
    /// True when the request explicitly supplied top-level raw token-indexed `untrusted_spans`.
    pub raw_untrusted_spans_supplied: bool,
    pub logprobs: Option<LogprobOptions>,
    pub prompt_logprobs: Option<usize>,
    pub effort: Option<Effort>,
    pub output_limit: Option<u64>,
    pub thinking_budget: Option<ThinkingBudget>,
    pub stops: Vec<String>,
    pub token_stops: Vec<Vec<u32>>,
    pub constraint: Option<Constraint>,
    pub ignore_eos: bool,
    pub cache_salt: Option<String>,
    pub cache_write_policy: crate::cache::PrefixCacheWritePolicy,
    pub prediction: Option<String>,
    pub template: Map<String, Value>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct Request {
    pub input: Input,
    // Message index and exclusive content-part end.
    pub checkpoint_hints: Vec<(usize, usize)>,
    pub options: Options,
    pub tools: Vec<Tool>,
    pub tool_choice: ToolChoice,
    pub parallel_tool_calls: bool,
    pub choices: usize,
}
impl Request {
    pub fn validate(&self) -> Result<()> {
        let mut names = std::collections::HashSet::new();
        for tool in &self.tools {
            if tool.name.is_empty()
                || !tool.parameters.is_object()
                || !names.insert(tool.native_name())
            {
                return Err(
                    "tool names must be nonempty and unambiguous, with object schemas".into(),
                );
            }
            if tool.strict && (tool.custom || !tool.declared_parameters) {
                return Err(
                    "strict function tools must declare an explicit object parameters schema"
                        .into(),
                );
            }
        }
        if self.tool_choice == ToolChoice::Required && self.tools.is_empty() {
            return Err("required tool choice needs at least one tool".into());
        }
        if let ToolChoice::Named(name) = &self.tool_choice {
            if !names.contains(name) {
                return Err(format!("selected tool {name:?} is not declared in tools").into());
            }
        }
        if let ToolChoice::Allowed { tools, required } = &self.tool_choice {
            if *required && tools.is_empty() {
                return Err(
                    "allowed tool choice with require_tool_call needs at least one tool".into(),
                );
            }
            for name in tools {
                if !names.contains(name) {
                    return Err(format!("allowed tool {name:?} is not declared in tools").into());
                }
            }
        }
        Ok(())
    }
    pub fn generation_count(&self) -> Result<usize> {
        let prompts = match &self.input {
            Input::Raw(prompts) => prompts.len(),
            _ => 1,
        };
        prompts
            .checked_mul(self.choices)
            .filter(|n| *n > 0)
            .ok_or_else(|| {
                Error::from("prompt and choice counts must be positive and fit in memory")
            })
    }
}
pub fn unsupported(message: impl Into<String>) -> Error {
    Error::admission(AdmissionError::Feature, message.into())
}

fn content(parts: &[Part]) -> Result<(Value, Option<Vec<(usize, usize)>>)> {
    let mut values = Vec::new();
    let mut single_text_untrusted = None;
    for part in parts {
        match part {
            Part::Text {
                text,
                untrusted_bytes,
                ..
            } => {
                let mut obj = json!({"type":"text","text":text});
                if !untrusted_bytes.is_empty() {
                    obj["_untrusted_utf8_spans"] = json!(untrusted_bytes);
                }
                if parts.len() == 1 && !untrusted_bytes.is_empty() {
                    single_text_untrusted = Some(untrusted_bytes.clone());
                }
                values.push(obj);
            }
            Part::Image { url, untrusted } => {
                let mut obj = json!({"type":"image_url","image_url":{"url":url}});
                if *untrusted {
                    obj["_untrusted"] = json!(true);
                }
                values.push(obj);
            }
            _ => return Err("tool result content must contain text or images".into()),
        }
    }
    if values.is_empty() {
        Ok((Value::String(String::new()), None))
    } else if values.len() == 1 && values[0]["type"] == "text" {
        Ok((values[0]["text"].clone(), single_text_untrusted))
    } else {
        Ok((Value::Array(values), None))
    }
}

/// Converts semantic parts to the message context consumed by prepared templates.
/// `failure_text` begins each failed tool result with a text part saying it
/// failed, for prompt formats that have no tool-error syntax; every result keeps
/// its `is_error` flag.
pub fn template_messages(
    messages: &[Message],
    tool_choice: ToolChoice,
    hints: &[(usize, usize)],
    failure_text: bool,
) -> Result<Vec<Value>> {
    let mut out = Vec::new();
    let lower_instructions = messages
        .iter()
        .any(|message| message.role == Role::Developer);
    let instructions: Vec<_> = messages
        .iter()
        .filter(|m| lower_instructions && matches!(m.role, Role::System | Role::Developer))
        .collect();
    if !instructions.is_empty() {
        let labeled = instructions.len() > 1 || instructions[0].role == Role::Developer;
        let mut sections = Vec::new();
        for instruction in instructions {
            let mut text = String::new();
            for part in &instruction.parts {
                let Part::Text {
                    text: value,
                    untrusted_bytes,
                    ..
                } = part
                else {
                    return Err("system and developer instructions require text".into());
                };
                if !untrusted_bytes.is_empty() {
                    return Err("system and developer instructions cannot carry untrusted provenance".into());
                }
                text.push_str(value);
            }
            if labeled {
                let role = if instruction.role == Role::System {
                    "System"
                } else {
                    "Developer"
                };
                sections.push(format!("{role} instructions:\n{text}"));
            } else {
                sections.push(text);
            }
        }
        out.push(json!({"role":"system","content":sections.join("\n\n")}));
    }
    let mut assistant_start = None;
    for (message_index, message) in messages.iter().enumerate() {
        if lower_instructions && matches!(message.role, Role::System | Role::Developer) {
            continue;
        }
        if message.role == Role::Assistant {
            if let Some(start) = assistant_start {
                order_tool_result_batch(&mut out[start..]);
            }
            assistant_start = Some(out.len());
        }
        let before = out.len();
        let mut current = json!({"role": message.role, "content": ""});
        let mut ordinary = Vec::new();
        let mut ordinary_hints = Vec::new();
        let flush = |current: &mut Value,
                     ordinary: &mut Vec<Part>,
                     hints: &mut Vec<usize>,
                     out: &mut Vec<Value>|
         -> Result<()> {
            let (content_value, msg_untrusted) = content(ordinary)?;
            current["content"] = content_value;
            if let Some(spans) = msg_untrusted {
                current["_untrusted_utf8_spans"] = json!(spans);
            }
            ordinary.clear();
            if !hints.is_empty() {
                current["_checkpoint_hints"] = json!(hints);
                hints.clear();
            }
            if current["content"] != ""
                || current.get("reasoning_content").is_some()
                || current.get("tool_calls").is_some()
            {
                out.push(current.clone());
            }
            *current = json!({"role": message.role, "content":""});
            Ok(())
        };
        for (part_index, part) in message.parts.iter().enumerate() {
            match part {
                Part::Text { .. } | Part::Image { .. } => {
                    if current.get("tool_calls").is_some() {
                        flush(&mut current, &mut ordinary, &mut ordinary_hints, &mut out)?;
                    }
                    ordinary.push(part.clone());
                    if hints.contains(&(message_index, part_index + 1)) {
                        ordinary_hints.push(ordinary.len());
                    }
                }
                Part::Reasoning(text) => {
                    if !ordinary.is_empty() || current.get("tool_calls").is_some() {
                        flush(&mut current, &mut ordinary, &mut ordinary_hints, &mut out)?;
                    }
                    let previous = current
                        .get("reasoning_content")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    current["reasoning_content"] = json!(format!("{previous}{text}"));
                }
                Part::ToolCall {
                    id,
                    name,
                    arguments,
                    arguments_source,
                } => {
                    if current.get("tool_calls").is_none() {
                        current["tool_calls"] = json!([]);
                    }
                    let mut call =
                        json!({"type":"function","function":{"name":name,"arguments":arguments}});
                    if let Some(source) = arguments_source {
                        call["function"]["arguments_source"] = json!(source);
                    }
                    if let Some(id) = id {
                        call["id"] = json!(id);
                    }
                    current["tool_calls"].as_array_mut().unwrap().push(call);
                }
                Part::ToolResult {
                    id,
                    name,
                    content: parts,
                    is_error,
                } => {
                    flush(&mut current, &mut ordinary, &mut ordinary_hints, &mut out)?;
                    let mut parts = parts.clone();
                    if *is_error && failure_text {
                        parts.insert(0, Part::text("Tool execution failed:"));
                    }
                    let (content_value, msg_untrusted) = content(&parts)?;
                    let mut result =
                        json!({"role":"tool","content":content_value,"is_error":is_error});
                    if let Some(spans) = msg_untrusted {
                        result["_untrusted_utf8_spans"] = json!(spans);
                    }
                    if let Some(id) = id {
                        result["tool_call_id"] = json!(id);
                    }
                    if let Some(name) = name {
                        result["name"] = json!(name);
                    }
                    if hints.contains(&(message_index, part_index + 1)) {
                        // Zero denotes a complete tool result, including its wrapper.
                        result["_checkpoint_hints"] = json!([0]);
                    }
                    out.push(result);
                }
            }
        }
        flush(&mut current, &mut ordinary, &mut ordinary_hints, &mut out)?;
        if before == out.len() {
            out.push(json!({"role":message.role,"content":""}));
        }
    }
    if let Some(start) = assistant_start {
        order_tool_result_batch(&mut out[start..]);
    }
    if tool_choice == ToolChoice::Required {
        let instruction = "You must call at least one of the provided tools in your next response. Choose the appropriate tool and arguments.";
        append_system_instruction(&mut out, instruction)?;
    }
    Ok(out)
}

/// Keeps result payloads in call order before templates can reorder their markers.
fn order_tool_result_batch(messages: &mut [Value]) {
    let mut ranks = std::collections::HashMap::new();
    // One semantic assistant turn can lower to several template messages when
    // text follows a call. All of its calls belong to the same result batch.
    for call in messages
        .iter()
        .filter(|message| message["role"] == "assistant")
        .filter_map(|message| message.get("tool_calls").and_then(Value::as_array))
        .flatten()
    {
        let Some(id) = call
            .get("id")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty())
        else {
            return;
        };
        if ranks.insert(id, ranks.len()).is_some() {
            return;
        }
    }
    let mut slots = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for (index, message) in messages.iter().enumerate().skip(1) {
        if message["role"] != "tool" {
            continue;
        }
        let Some(id) = message.get("tool_call_id").and_then(Value::as_str) else {
            return;
        };
        let Some(&rank) = ranks.get(id) else {
            return;
        };
        if !seen.insert(id) {
            return;
        }
        slots.push((index, rank));
    }
    // ID-less or ambiguous histories retain their template-defined behavior.
    // Only complete messages move; intervening text and each payload stay intact.
    let mut results: Vec<_> = slots
        .iter()
        .map(|&(index, rank)| (rank, std::mem::take(&mut messages[index])))
        .collect();
    results.sort_by_key(|&(rank, _)| rank);
    for ((index, _), (_, result)) in slots.into_iter().zip(results) {
        messages[index] = result;
    }
}

pub(super) fn append_system_instruction(
    messages: &mut Vec<Value>,
    instruction: &str,
) -> Result<()> {
    if let Some(message) = messages.first_mut().filter(|m| m["role"] == "system") {
        match &mut message["content"] {
            Value::String(text) => {
                text.push_str("\n\n");
                text.push_str(instruction);
            }
            Value::Array(parts) => parts.push(json!({"type":"text","text":instruction})),
            _ => return Err("system instructions require text".into()),
        }
    } else {
        messages.insert(0, json!({"role":"system","content":instruction}));
    }
    Ok(())
}

#[cfg(test)]
mod tool_result_order_tests {
    use super::*;

    fn calls(ids: &[Option<&str>]) -> Message {
        Message {
            role: Role::Assistant,
            parts: ids
                .iter()
                .enumerate()
                .map(|(index, id)| Part::ToolCall {
                    id: id.map(str::to_owned),
                    name: format!("lookup_{index}"),
                    arguments: json!({}),
                    arguments_source: None,
                })
                .collect(),
            phase: None,
        }
    }

    fn result(id: Option<&str>, label: &str) -> Message {
        Message {
            role: Role::Tool,
            parts: vec![Part::ToolResult {
                id: id.map(str::to_owned),
                name: None,
                content: vec![
                    Part::text(label),
                    Part::image(format!("image:{label}:1")),
                    Part::image(format!("image:{label}:2")),
                ],
                is_error: false,
            }],
            phase: None,
        }
    }

    fn user(text: &str) -> Message {
        Message {
            role: Role::User,
            parts: vec![Part::text(text)],
            phase: None,
        }
    }

    fn lower(messages: &[Message]) -> Vec<Value> {
        template_messages(messages, ToolChoice::Auto, &[], true).unwrap()
    }

    #[test]
    fn complete_payloads_follow_call_order_across_fixed_text_slots() {
        let assistant = calls(&[Some("a"), Some("b")]);
        let a = result(Some("a"), "alpha");
        let b = result(Some("b"), "beta");
        let text = Message {
            role: Role::User,
            parts: vec![
                Part::text("between"),
                Part::image("image:user"),
            ],
            phase: None,
        };
        let reversed = lower(&[assistant.clone(), b, text.clone(), a]);
        let expected = lower(&[
            assistant,
            result(Some("a"), "alpha"),
            text,
            result(Some("b"), "beta"),
        ]);
        assert_eq!(reversed, expected);
        assert_eq!(
            reversed[1]["content"][1]["image_url"]["url"],
            "image:alpha:1"
        );
        assert_eq!(
            reversed[1]["content"][2]["image_url"]["url"],
            "image:alpha:2"
        );
        assert_eq!(reversed[2]["content"][1]["image_url"]["url"], "image:user");
        assert_eq!(reversed[3]["content"][0]["text"], "beta");
    }

    #[test]
    fn reused_ids_are_bound_to_their_own_assistant_batch() {
        let messages = lower(&[
            calls(&[Some("a"), Some("b")]),
            result(Some("b"), "first beta"),
            result(Some("a"), "first alpha"),
            calls(&[Some("b"), Some("a")]),
            result(Some("a"), "second alpha"),
            result(Some("b"), "second beta"),
        ]);
        assert_eq!(messages[1]["content"][0]["text"], "first alpha");
        assert_eq!(messages[2]["content"][0]["text"], "first beta");
        assert_eq!(messages[4]["content"][0]["text"], "second beta");
        assert_eq!(messages[5]["content"][0]["text"], "second alpha");
    }

    #[test]
    fn partial_batches_sort_without_requiring_all_results() {
        let messages = lower(&[
            calls(&[Some("a"), Some("b"), Some("c")]),
            result(Some("c"), "gamma"),
            user("fixed"),
            result(Some("a"), "alpha"),
        ]);
        assert_eq!(messages[1]["tool_call_id"], "a");
        assert_eq!(messages[2]["content"], "fixed");
        assert_eq!(messages[3]["tool_call_id"], "c");
    }

    #[test]
    fn split_assistant_fragments_share_the_originating_call_batch() {
        let mut assistant = calls(&[Some("a"), Some("b"), Some("c")]);
        assistant.parts.insert(1, Part::text("continuing"));
        let messages = lower(&[
            assistant,
            result(Some("c"), "gamma"),
            result(Some("a"), "alpha"),
            result(Some("b"), "beta"),
        ]);
        assert_eq!(messages[0]["tool_calls"][0]["id"], "a");
        assert_eq!(messages[1]["tool_calls"][0]["id"], "b");
        assert_eq!(messages[2]["tool_call_id"], "a");
        assert_eq!(messages[3]["tool_call_id"], "b");
        assert_eq!(messages[4]["tool_call_id"], "c");
    }

    #[test]
    fn ambiguous_batches_retain_every_message_in_arrival_order() {
        let valid = json!({"role":"assistant", "tool_calls":[{"id":"a"},{"id":"b"}]});
        for (assistant, results) in [
            (
                json!({"role":"assistant","tool_calls":[{}, {"id":"b"}]}),
                vec![
                    json!({"role":"tool","tool_call_id":"b"}),
                    json!({"role":"tool"}),
                ],
            ),
            (
                json!({"role":"assistant","tool_calls":[{"id":"a"},{"id":"a"}]}),
                vec![
                    json!({"role":"tool","tool_call_id":"a"}),
                    json!({"role":"tool","tool_call_id":"a"}),
                ],
            ),
            (
                valid.clone(),
                vec![
                    json!({"role":"tool","tool_call_id":"b"}),
                    json!({"role":"tool"}),
                ],
            ),
            (
                valid.clone(),
                vec![
                    json!({"role":"tool","tool_call_id":"b"}),
                    json!({"role":"tool","tool_call_id":"unknown"}),
                ],
            ),
            (
                valid,
                vec![
                    json!({"role":"tool","tool_call_id":"b"}),
                    json!({"role":"tool","tool_call_id":"a"}),
                    json!({"role":"tool","tool_call_id":"b"}),
                ],
            ),
        ] {
            let mut messages = vec![assistant];
            messages.extend(results);
            let original = messages.clone();
            order_tool_result_batch(&mut messages);
            assert_eq!(messages, original);
        }
    }

    #[test]
    fn assistant_without_calls_ends_the_binding_scope() {
        let messages = lower(&[
            calls(&[Some("a"), Some("b")]),
            Message {
                role: Role::Assistant,
                parts: vec![Part::text("done")],
                phase: None,
            },
            result(Some("b"), "beta"),
            result(Some("a"), "alpha"),
        ]);
        assert_eq!(messages[2]["tool_call_id"], "b");
        assert_eq!(messages[3]["tool_call_id"], "a");
    }

    #[test]
    fn normalized_messages_keep_image_payload_and_marker_order() {
        let ordered = vec![
            calls(&[Some("a"), Some("b")]),
            result(Some("a"), "alpha"),
            result(Some("b"), "beta"),
        ];
        let mut reversed = ordered.clone();
        reversed.swap(1, 2);
        let render = |messages: &[Message]| {
            let mut normalized = lower(messages);
            let mut images = Vec::new();
            for message in &mut normalized {
                if let Some(parts) = message["content"].as_array_mut() {
                    for part in parts {
                        if part["type"] == "image_url" {
                            images.push(part["image_url"]["url"].as_str().unwrap().to_owned());
                            *part = json!({"type":"image"});
                        }
                    }
                }
            }
            let rendered = normalized.iter().map(|message| message["content"].to_string())
                .collect::<Vec<_>>().join("\n");
            (rendered, images)
        };
        let expected = render(&ordered);
        assert_eq!(render(&reversed), expected);
        assert_eq!(
            expected.1,
            [
                "image:alpha:1",
                "image:alpha:2",
                "image:beta:1",
                "image:beta:2"
            ]
        );
        assert_eq!(expected.0.matches("\"type\":\"image\"").count(), 4);
        assert!(expected.0.find("alpha").unwrap() < expected.0.find("beta").unwrap());
    }

    #[test]
    fn w1_template_messages_preserves_provenance_across_error_prefix_and_reorder() {
        let msgs = vec![
            calls(&[Some("a"), Some("b")]),
            Message {
                role: Role::Tool,
                parts: vec![Part::ToolResult {
                    id: Some("b".into()),
                    name: Some("lookup_1".into()),
                    is_error: true,
                    content: vec![
                        Part::Text {
                            text: "hostile_beta".into(),
                            untrusted_bytes: vec![(0, "hostile_beta".len())],
                            provenance_declared: true,
                        },
                        Part::Image {
                            url: "data:image/png;base64,BB==".into(),
                            untrusted: true,
                        },
                    ],
                }],
                phase: None,
            },
            Message {
                role: Role::Tool,
                parts: vec![Part::ToolResult {
                    id: Some("a".into()),
                    name: Some("lookup_0".into()),
                    is_error: false,
                    content: vec![Part::Text {
                        text: "trusted_alpha".into(),
                        untrusted_bytes: vec![],
                        provenance_declared: false,
                    }],
                }],
                phase: None,
            },
        ];
        let lowered = template_messages(&msgs, ToolChoice::Auto, &[], true).unwrap();
        // call "a" sorted before call "b"; call "b" has trusted failure prefix + preserved spans/image flag!
        assert_eq!(lowered[1]["tool_call_id"], "a");
        assert_eq!(lowered[1]["content"], "trusted_alpha");
        assert!(lowered[1].get("_untrusted_utf8_spans").is_none());

        assert_eq!(lowered[2]["tool_call_id"], "b");
        let b_parts = lowered[2]["content"].as_array().unwrap();
        assert_eq!(b_parts[0]["text"], "Tool execution failed:");
        assert!(b_parts[0].get("_untrusted_utf8_spans").is_none());
        assert_eq!(b_parts[1]["text"], "hostile_beta");
        assert_eq!(b_parts[1]["_untrusted_utf8_spans"], json!([[0, 12]]));
        assert_eq!(b_parts[2]["_untrusted"], json!(true));
    }
}
