/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Input control-token injection guards, persistent incremental UTF-8 decoding,
//! and DeepSeek V4.1 DSML stream parsing with explicit tool-group lifecycle events.

use std::collections::HashSet;

use crate::{
    AdmissionError, Error, Result,
    frontend::Frontend,
    model::contract::FrontendContract,
    output::{
        Event, Input, ModelOutput, Termination,
        dsml::DsmlOutput,
        tagged::{OutputConfig, OutputStart},
    },
};

/// Reserved multimodal image placeholder token ID rejected in untrusted text.
pub const IMAGE_PLACEHOLDER_TOKEN_ID: u32 = 129_264;

/// Structural markers that must never appear unescaped inside untrusted text.
const FORBIDDEN_RAW_MARKERS: [&str; 7] = [
    "｜DSML｜",
    "<｜DSML｜",
    "</think>",
    "<think>",
    "<｜System｜>",
    "<｜User｜>",
    "<｜Assistant｜>",
];

/// Lexical markers rejected strictly even when a tokenizer has no single-token entry.
const LEXICAL_REJECT_MARKERS: [&str; 4] = [
    "｜DSML｜",
    "<｜System｜>",
    "<｜User｜>",
    "<｜Assistant｜>",
];

/// Collect every forbidden control token ID for untrusted stream inputs.
pub fn collect_forbidden_control_tokens(
    frontend: &Frontend,
    syntax: &FrontendContract,
) -> Result<HashSet<u32>> {
    let mut forbidden: HashSet<u32> =
        crate::model::declared_control_tokens(frontend, syntax)?
            .into_iter()
            .collect();
    forbidden.insert(IMAGE_PLACEHOLDER_TOKEN_ID);
    for marker in FORBIDDEN_RAW_MARKERS {
        let encoded = frontend.encode(marker, false)?;
        if encoded.len() == 1 {
            forbidden.insert(encoded[0]);
        }
    }
    Ok(forbidden)
}

/// Reject raw unescaped atomic control markers in untrusted text payloads.
pub fn validate_untrusted_text_lexical(text: &str) -> Result<()> {
    for marker in LEXICAL_REJECT_MARKERS {
        if text.contains(marker) {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!("untrusted stream input contains forbidden control marker {marker:?}"),
            ));
        }
    }
    Ok(())
}

/// Fail closed if any encoded token ID belongs to the forbidden control set.
pub fn validate_untrusted_tokens(tokens: &[u32], forbidden: &HashSet<u32>) -> Result<()> {
    for &tok in tokens {
        if tok == IMAGE_PLACEHOLDER_TOKEN_ID || forbidden.contains(&tok) {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!("untrusted stream input produced forbidden control token {tok}"),
            ));
        }
    }
    Ok(())
}

/// Encode untrusted user or tool text with `add_special_tokens = false`, rejecting
/// declared control tokens, raw structural markers, and image placeholder token `129264`.
pub fn encode_untrusted_text(
    frontend: &Frontend,
    syntax: &FrontendContract,
    text: &str,
) -> Result<Vec<u32>> {
    validate_untrusted_text_lexical(text)?;
    let forbidden = collect_forbidden_control_tokens(frontend, syntax)?;
    let tokens = frontend.encode(text, false)?;
    validate_untrusted_tokens(&tokens, &forbidden)?;
    Ok(tokens)
}

/// Persistent per-stream incremental UTF-8 decoder.
///
/// Holds incomplete trailing UTF-8 byte sequences (1–3 bytes) across token steps
/// so byte-fallback multi-byte characters never emit spurious `U+FFFD` or drift
/// across channel boundaries.
#[derive(Clone, Debug, Default)]
pub struct StreamUtf8Decoder {
    pending: Vec<u8>,
}

impl StreamUtf8Decoder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn has_pending_bytes(&self) -> bool {
        !self.pending.is_empty()
    }

    /// Feed raw bytes and return the longest materialized valid UTF-8 prefix,
    /// retaining any incomplete trailing multi-byte sequence for subsequent calls.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> String {
        if bytes.is_empty() && self.pending.is_empty() {
            return String::new();
        }
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        let mut cursor = 0usize;
        while cursor < self.pending.len() {
            match std::str::from_utf8(&self.pending[cursor..]) {
                Ok(valid) => {
                    out.push_str(valid);
                    cursor = self.pending.len();
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        let valid = std::str::from_utf8(&self.pending[cursor..cursor + valid_up_to])
                            .expect("validated UTF-8 prefix");
                        out.push_str(valid);
                        cursor += valid_up_to;
                    }
                    if let Some(error_len) = err.error_len() {
                        out.push(char::REPLACEMENT_CHARACTER);
                        cursor += error_len;
                    } else {
                        // Incomplete trailing UTF-8 sequence: retain for the next token.
                        break;
                    }
                }
            }
        }
        if cursor > 0 {
            self.pending.drain(..cursor);
        }
        out
    }

    /// Flush any incomplete trailing bytes as replacement characters at stream close.
    pub fn finish(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let flushed = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        flushed
    }
}

/// Explicit DSML stream events preserving parallel-invoke boundaries and group close.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DsmlStreamEvent {
    Reasoning(String),
    Content(String),
    GroupOpen,
    CallOpen {
        index: usize,
        name: String,
    },
    CallArguments {
        index: usize,
        delta: String,
    },
    CallClose {
        index: usize,
        name: String,
        arguments: String,
    },
    GroupClose {
        call_count: usize,
    },
}

enum DsmlBackend {
    Spaced(DsmlOutput<true>),
    Compact(DsmlOutput<false>),
}

impl DsmlBackend {
    fn new(config: OutputConfig, spaced: bool, special_tokens: Vec<(u32, String)>) -> Self {
        if spaced {
            let mut inner = DsmlOutput::<true>::new(config);
            if !special_tokens.is_empty() {
                inner = inner.with_special_tokens(special_tokens);
            }
            Self::Spaced(inner)
        } else {
            let mut inner = DsmlOutput::<false>::new(config);
            if !special_tokens.is_empty() {
                inner = inner.with_special_tokens(special_tokens);
            }
            Self::Compact(inner)
        }
    }

    fn push(&mut self, input: Input<'_>) -> Result<Vec<Event>> {
        match self {
            Self::Spaced(inner) => inner.push(input),
            Self::Compact(inner) => inner.push(input),
        }
    }

    fn finish(self, cause: Termination) -> Result<Vec<Event>> {
        match self {
            Self::Spaced(mut inner) => inner.finish(cause),
            Self::Compact(mut inner) => inner.finish(cause),
        }
    }
}

#[derive(Clone, Debug)]
struct ActiveCall {
    index: usize,
    name: String,
    arguments: String,
}

/// Reusable DeepSeek V4.1 DSML parser wrapper emitting explicit
/// `GroupOpen` / `CallOpen` / `CallClose` / `GroupClose` lifecycle events.
pub struct StreamDsmlParser {
    enabled: bool,
    spaced: bool,
    start: OutputStart,
    tools: Vec<serde_json::Value>,
    special_tokens: Vec<(u32, String)>,
    backend: Option<DsmlBackend>,
    in_group: bool,
    group_calls: usize,
    active_call: Option<ActiveCall>,
    /// Tracks recent bytes strictly while checking for the group open marker before
    /// the first `ToolBegin`, or the closing tag while `in_group && active_call.is_none()`.
    marker_tail: String,
    /// Exact accepted text fed into the current parser cycle so `Clone` / restore
    /// reconstructs identical partial-marker and tool-group state.
    replay_log: String,
}

impl Clone for StreamDsmlParser {
    fn clone(&self) -> Self {
        let mut rebuilt = Self::new_with_enabled(
            self.enabled,
            self.spaced,
            self.tools.clone(),
            self.start,
            self.special_tokens.clone(),
        );
        if self.enabled && !self.replay_log.is_empty() {
            let _ = rebuilt.push_text(&self.replay_log);
        }
        rebuilt
    }
}

/// True when the active frontend contract declares DSML tool-call syntax.
pub fn frontend_uses_dsml(syntax: &FrontendContract) -> bool {
    syntax
        .tools
        .as_ref()
        .is_some_and(|t| t.kind == crate::model::contract::ToolParserKind::Dsml)
}

impl StreamDsmlParser {
    pub fn new(
        spaced: bool,
        tools: Vec<serde_json::Value>,
        start: OutputStart,
        special_tokens: Vec<(u32, String)>,
    ) -> Self {
        Self::new_with_enabled(true, spaced, tools, start, special_tokens)
    }

    pub fn new_with_enabled(
        enabled: bool,
        spaced: bool,
        tools: Vec<serde_json::Value>,
        start: OutputStart,
        special_tokens: Vec<(u32, String)>,
    ) -> Self {
        let config = OutputConfig {
            structured: false,
            start,
            tools: tools.clone(),
            strip_tool_markup: false,
        };
        let backend = enabled.then(|| DsmlBackend::new(config, spaced, special_tokens.clone()));
        Self {
            enabled,
            spaced,
            start,
            tools,
            special_tokens,
            backend,
            in_group: false,
            group_calls: 0,
            active_call: None,
            marker_tail: String::new(),
            replay_log: String::new(),
        }
    }

    fn open_marker(&self) -> &'static str {
        if self.spaced {
            "<｜DSML｜ calls>"
        } else {
            "<｜DSML｜tool_calls>"
        }
    }

    fn close_marker(&self) -> &'static str {
        if self.spaced {
            "</｜DSML｜ calls>"
        } else {
            "</｜DSML｜tool_calls>"
        }
    }

    fn reset_for_continuation(&mut self) {
        if !self.enabled {
            return;
        }
        let config = OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools: self.tools.clone(),
            strip_tool_markup: false,
        };
        self.backend = Some(DsmlBackend::new(
            config,
            self.spaced,
            self.special_tokens.clone(),
        ));
        self.replay_log.clear();
    }

    pub fn in_tool_group(&self) -> bool {
        self.in_group
    }

    pub fn push_token(&mut self, token: u32) -> Result<Vec<DsmlStreamEvent>> {
        if !self.enabled {
            return Ok(Vec::new());
        }
        let backend = self
            .backend
            .as_mut()
            .ok_or("stream DSML parser is finished")?;
        let raw = backend.push(Input::Token(token))?;
        Ok(self.translate_events(raw))
    }

    pub fn push_text(&mut self, text: &str) -> Result<Vec<DsmlStreamEvent>> {
        if !self.enabled || text.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        let mut rest = text;
        let open = self.open_marker();
        let close = self.close_marker();
        let max_tail = open.len().max(close.len()).saturating_mul(2);

        while !rest.is_empty() {
            let chunk_end = if self.in_group && self.active_call.is_none() {
                let mut combined = self.marker_tail.clone();
                combined.push_str(rest);
                if let Some(found_at) = combined.find(close) {
                    let close_end_in_combined = found_at + close.len();
                    if close_end_in_combined > self.marker_tail.len() {
                        close_end_in_combined - self.marker_tail.len()
                    } else {
                        rest.len()
                    }
                } else {
                    rest.len()
                }
            } else {
                rest.len()
            };

            let piece = &rest[..chunk_end];
            rest = &rest[chunk_end..];

            let raw = self
                .backend
                .as_mut()
                .ok_or("stream DSML parser is finished")?
                .push(Input::Text(piece))?;
            self.replay_log.push_str(piece);
            let translated = self.translate_events(raw);

            // Detect group opener even before the first `ToolBegin` so early tool results
            // posted between `<｜DSML｜ calls>` and `<｜DSML｜ invoke>` are held safely.
            if !self.in_group {
                let mut probe = self.marker_tail.clone();
                probe.push_str(piece);
                if probe.contains(open) {
                    self.in_group = true;
                    self.group_calls = 0;
                    self.marker_tail.clear();
                    out.push(DsmlStreamEvent::GroupOpen);
                }
            }
            out.extend(translated);

            if self.in_group && self.active_call.is_none() {
                self.marker_tail.push_str(piece);
                if self.marker_tail.contains(close) {
                    let call_count = self.group_calls;
                    self.in_group = false;
                    self.group_calls = 0;
                    self.marker_tail.clear();
                    out.push(DsmlStreamEvent::GroupClose { call_count });
                    self.reset_for_continuation();
                } else if self.marker_tail.len() > max_tail {
                    let mut trim_from = self.marker_tail.len() - max_tail;
                    while !self.marker_tail.is_char_boundary(trim_from) {
                        trim_from += 1;
                    }
                    self.marker_tail.drain(..trim_from);
                }
            } else if !self.in_group {
                self.marker_tail.push_str(piece);
                if self.marker_tail.len() > max_tail {
                    let mut trim_from = self.marker_tail.len() - max_tail;
                    while !self.marker_tail.is_char_boundary(trim_from) {
                        trim_from += 1;
                    }
                    self.marker_tail.drain(..trim_from);
                }
            }
        }
        Ok(out)
    }

    pub fn finish(mut self, cause: Termination) -> Result<Vec<DsmlStreamEvent>> {
        if !self.enabled {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        if let Some(backend) = self.backend.take() {
            let raw = backend.finish(cause)?;
            out.extend(self.translate_events(raw));
        }
        if self.in_group
            && self.active_call.is_none()
            && self.marker_tail.contains(self.close_marker())
        {
            out.push(DsmlStreamEvent::GroupClose {
                call_count: self.group_calls,
            });
            self.in_group = false;
            self.group_calls = 0;
        }
        Ok(out)
    }

    fn translate_events(&mut self, events: Vec<Event>) -> Vec<DsmlStreamEvent> {
        let mut out = Vec::new();
        for ev in events {
            match ev {
                Event::Reasoning(text) => out.push(DsmlStreamEvent::Reasoning(text)),
                Event::Content(text) => out.push(DsmlStreamEvent::Content(text)),
                Event::ToolBegin { index, name, .. } => {
                    if !self.in_group {
                        self.in_group = true;
                        self.group_calls = 0;
                        self.marker_tail.clear();
                        out.push(DsmlStreamEvent::GroupOpen);
                    }
                    self.active_call = Some(ActiveCall {
                        index,
                        name: name.clone(),
                        arguments: String::new(),
                    });
                    self.marker_tail.clear();
                    out.push(DsmlStreamEvent::CallOpen { index, name });
                }
                Event::ToolArguments { index, text } => {
                    if let Some(call) = self.active_call.as_mut()
                        && call.index == index
                    {
                        call.arguments.push_str(&text);
                    }
                    out.push(DsmlStreamEvent::CallArguments { index, delta: text });
                }
                Event::ToolEnd { index } => {
                    if let Some(call) = self.active_call.take() {
                        debug_assert_eq!(call.index, index);
                        self.group_calls += 1;
                        self.marker_tail.clear();
                        out.push(DsmlStreamEvent::CallClose {
                            index: call.index,
                            name: call.name,
                            arguments: call.arguments,
                        });
                    }
                }
                Event::TokenLogprobs(_) | Event::ContentLogprobs(_) => {}
            }
        }
        out
    }
}
