/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! TMLv0 output frames: content-kind headers with named JSON tool invocations.
//!
//! A frame is an optional role header with an optional author or tool name, one
//! content-kind token, a body, and `<|end_message|>`. Framing tokens take effect
//! only when generated as control tokens; inside a body every control token other
//! than the frame and turn ends is literal text, as tml-renderers parses it.
//! Output that TMLv0 rejects stays visible: ordinary text at a frame boundary is
//! model text, and a JSON invocation that is malformed, unregistered or names a
//! different tool than its header is shown as its payload text.

use super::{
    Event, Input, Termination,
    tagged::{OutputConfig, OutputStart},
};
use crate::Result;
use serde::Deserialize;
use serde_json::{Value, value::RawValue};
use std::collections::VecDeque;

const MODEL: &str = "<|message_model|>";
const USER: &str = "<|message_user|>";
const SYSTEM: &str = "<|message_system|>";
const TOOL: &str = "<|message_tool|>";
const TEXT: &str = "<|content_text|>";
const THINK: &str = "<|content_thinking|>";
const JSON_CALL: &str = "<|content_invoke_tool_json|>";
const TEXT_CALL: &str = "<|content_invoke_tool_text|>";
const TOOL_ERROR: &str = "<|content_tool_error|>";
const XML: &str = "<|content_xml|>";
const IMAGE: &str = "<|content_image|>";
const END: &str = "<|end_message|>";
const TURN_END: &str = "<|content_model_end_sampling|>";
const BEGIN: &str = "<|begin_of_text|>";

/// Framing markers; each must be one tokenizer token and frames output only as that token.
pub(crate) const CONTROL_MARKERS: [&str; 14] = [
    MODEL, USER, SYSTEM, TOOL, TEXT, THINK, JSON_CALL, TEXT_CALL, TOOL_ERROR, XML, IMAGE, END,
    TURN_END, BEGIN,
];

/// Returns `[<|message_model|>, <|content_text|>]` from validated single-token control markers.
pub(crate) fn text_frame_opener(control_tokens: &[(u32, String)]) -> Option<[u32; 2]> {
    let model = control_tokens
        .iter()
        .find(|(_, marker)| marker == MODEL)
        .map(|(id, _)| *id)?;
    let text = control_tokens
        .iter()
        .find(|(_, marker)| marker == TEXT)
        .map(|(id, _)| *id)?;
    Some([model, text])
}

#[derive(Clone, Copy, PartialEq)]
enum Body {
    Text,
    Thinking,
    Call,
    /// Tool errors, text invocations and other content kinds, shown as text.
    Visible,
}

fn body_kind(marker: &str) -> Option<Body> {
    match marker {
        TEXT => Some(Body::Text),
        THINK => Some(Body::Thinking),
        JSON_CALL => Some(Body::Call),
        TEXT_CALL | TOOL_ERROR | XML | IMAGE => Some(Body::Visible),
        _ => None,
    }
}

#[derive(Clone, Copy, PartialEq)]
enum State {
    /// Between frames.
    Frame,
    /// After a leading control token that frames nothing; text waits for a header.
    Skip,
    /// Ordinary text generated at a frame boundary, ended by the next control token.
    Unframed,
    Header { model: bool },
    Body { kind: Body, model: bool },
    Closed,
}

/// The parser start after a prompt, from the last framing control token in it.
pub(crate) fn prompt_start(prompt: &[u32], control_tokens: &[(u32, String)]) -> OutputStart {
    let marker = prompt.iter().rev().find_map(|id| {
        control_tokens
            .iter()
            .find(|(token, marker)| token == id && CONTROL_MARKERS.contains(&marker.as_str()))
            .map(|(_, marker)| marker.as_str())
    });
    match marker {
        Some(MODEL | USER | SYSTEM | TOOL) => OutputStart::RecipientHeader,
        Some(THINK) => OutputStart::Reasoning,
        Some(JSON_CALL) => OutputStart::ToolBody,
        Some(TEXT | TEXT_CALL | TOOL_ERROR | XML | IMAGE) => OutputStart::Content,
        _ => OutputStart::RecipientFrame,
    }
}

pub struct TmlOutput {
    state: State,
    /// Escaped generated text with framing markers inserted only for control tokens.
    buffer: String,
    name: Option<String>,
    tools: Vec<Value>,
    calls: usize,
    received: usize,
    spans: Vec<Option<std::ops::Range<usize>>>,
    control_tokens: Vec<(u32, String)>,
    pending_controls: VecDeque<String>,
    pending_text: String,
    call_scan_pos: usize,
}

fn escape(text: &str) -> String {
    text.replace('&', "&amp;").replace('<', "&lt;")
}
fn unescape(text: &str) -> String {
    text.replace("&lt;", "<").replace("&amp;", "&")
}
fn partial(text: &str, marker: &str) -> usize {
    (1..marker.len())
        .rev()
        .find(|&n| text.ends_with(&marker[..n]))
        .unwrap_or(0)
}
fn first(buffer: &str, markers: &[&'static str]) -> Option<(usize, &'static str)> {
    markers
        .iter()
        .filter_map(|&marker| buffer.find(marker).map(|at| (at, marker)))
        .min_by_key(|(at, _)| *at)
}

impl TmlOutput {
    pub fn new(config: OutputConfig, control_tokens: Vec<(u32, String)>) -> Self {
        Self {
            state: match config.start {
                OutputStart::RecipientHeader => State::Header { model: true },
                OutputStart::RecipientFrame => State::Frame,
                OutputStart::Content => State::Body { kind: Body::Text, model: true },
                OutputStart::Reasoning => State::Body { kind: Body::Thinking, model: true },
                OutputStart::ToolBody => State::Body { kind: Body::Call, model: true },
            },
            buffer: String::new(),
            name: None,
            tools: config.tools,
            calls: 0,
            received: 0,
            spans: vec![],
            control_tokens,
            pending_controls: VecDeque::new(),
            pending_text: String::new(),
            call_scan_pos: 0,
        }
    }

    pub fn reasoning_open(&self) -> bool {
        self.state == State::Body { kind: Body::Thinking, model: true }
    }
    pub fn content_spans(&self) -> Vec<Option<std::ops::Range<usize>>> {
        self.spans.clone()
    }
    pub fn consumed_bytes(&self) -> usize {
        self.received
            .saturating_sub(unescape(&self.buffer).len() + self.pending_text.len())
    }

    pub fn push(&mut self, input: Input<'_>) -> Result<Vec<Event>> {
        self.spans.clear();
        let text = match input {
            Input::Token(id) => {
                if let Some((_, marker)) =
                    self.control_tokens.iter().find(|(token, _)| *token == id)
                {
                    self.pending_controls.push_back(marker.clone());
                }
                return Ok(vec![]);
            }
            Input::Text(text) => text,
        };
        self.received += text.len();
        self.pending_text.push_str(text);
        while let Some(marker) = self.pending_controls.front() {
            if let Some(at) = self.pending_text.find(marker) {
                self.buffer.push_str(&escape(&self.pending_text[..at]));
                self.buffer.push_str(marker);
                self.pending_text.drain(..at + marker.len());
                self.pending_controls.pop_front();
            } else {
                let n = self.pending_text.len() - partial(&self.pending_text, marker);
                self.buffer.push_str(&escape(&self.pending_text[..n]));
                self.pending_text.drain(..n);
                break;
            }
        }
        if self.pending_controls.is_empty() {
            self.buffer
                .push_str(&escape(&std::mem::take(&mut self.pending_text)));
        }
        self.drain()
    }

    /// Takes `visible` buffered body bytes and emits them for a model frame.
    fn emit(&mut self, kind: Body, model: bool, visible: usize, events: &mut Vec<Event>) {
        if visible == 0 {
            return;
        }
        let start = self.consumed_bytes();
        let text = unescape(&self.buffer[..visible]);
        self.buffer.drain(..visible);
        if !model {
            return;
        }
        if kind == Body::Thinking {
            events.push(Event::Reasoning(text));
        } else {
            self.spans.push(Some(start..start + text.len()));
            events.push(Event::Content(text));
        }
    }

    fn drain(&mut self) -> Result<Vec<Event>> {
        let mut events = vec![];
        loop {
            match self.state {
                State::Closed => {
                    // Generation ends at the turn end; later text has no frame.
                    self.buffer.clear();
                    break;
                }
                State::Frame | State::Skip => {
                    let skipping = self.state == State::Skip;
                    let Some((at, marker)) = first(&self.buffer, &CONTROL_MARKERS) else {
                        if !skipping && !self.buffer.is_empty() {
                            self.state = State::Unframed;
                            continue;
                        }
                        self.buffer.clear();
                        break;
                    };
                    if at > 0 && !skipping {
                        self.state = State::Unframed;
                        continue;
                    }
                    self.buffer.drain(..at + marker.len());
                    self.name = None;
                    self.state = match marker {
                        MODEL => State::Header { model: true },
                        USER | SYSTEM | TOOL => State::Header { model: false },
                        TURN_END => State::Closed,
                        // A frame end between frames closes nothing.
                        END => self.state,
                        other => body_kind(other)
                            .map_or(State::Skip, |kind| State::Body { kind, model: true }),
                    };
                }
                State::Unframed => {
                    let end = first(&self.buffer, &CONTROL_MARKERS);
                    let visible = end.map_or(self.buffer.len(), |(at, _)| at);
                    self.emit(Body::Text, true, visible, &mut events);
                    match end {
                        Some((_, END)) => {
                            self.buffer.drain(..END.len());
                            self.state = State::Frame;
                        }
                        Some(_) => self.state = State::Frame,
                        None => break,
                    }
                }
                State::Header { model } => {
                    let Some((at, marker)) = first(&self.buffer, &CONTROL_MARKERS) else {
                        if self.buffer.len() > 1 << 20 {
                            return Err("TML header exceeds the 1 MiB parser bound".into());
                        }
                        break;
                    };
                    let name = unescape(&self.buffer[..at]);
                    self.buffer.drain(..at + marker.len());
                    self.state = match marker {
                        MODEL => State::Header { model: true },
                        USER | SYSTEM | TOOL => State::Header { model: false },
                        END => State::Frame,
                        TURN_END => State::Closed,
                        other => match body_kind(other) {
                            Some(kind) => {
                                self.name = (!name.is_empty()).then_some(name);
                                State::Body { kind, model }
                            }
                            None => State::Header { model },
                        },
                    };
                }
                State::Body { kind, model } => {
                    let end = first(&self.buffer, &[END, TURN_END]);
                    if kind == Body::Call {
                        if self.buffer.len() > 1 << 20 {
                            return Err("TML tool call exceeds the 1 MiB parser bound".into());
                        }
                        let body_slice = end.map_or(self.buffer.as_str(), |(at, _)| &self.buffer[..at]);
                        let mut scan_from = self
                            .call_scan_pos
                            .min(body_slice.len())
                            .saturating_sub(JSON_CALL.len() - 1);
                        while scan_from > 0 && !body_slice.is_char_boundary(scan_from) {
                            scan_from -= 1;
                        }
                        // Ordinary text is `&lt;`-escaped, so an unescaped JSON_CALL
                        // marker inside Body::Call can only come from a repeated
                        // `<|content_invoke_tool_json|>` control token.
                        if body_slice[scan_from..].contains(JSON_CALL) {
                            return Err(
                                "TML tool call received repeated invocation marker".into(),
                            );
                        }
                        let Some((at, marker)) = end else {
                            self.call_scan_pos = self.buffer.len();
                            break;
                        };
                        self.call_scan_pos = 0;
                        let start = self.consumed_bytes();
                        let body = unescape(&self.buffer[..at]);
                        self.buffer.drain(..at + marker.len());
                        if model {
                            events.extend(self.call_or_text(&body, start));
                        }
                    } else {
                        let visible = end.map_or(self.buffer.len(), |(at, _)| at);
                        self.emit(kind, model, visible, &mut events);
                        let Some((_, marker)) = end else { break };
                        self.buffer.drain(..marker.len());
                    }
                    self.state = if end.is_some_and(|(_, marker)| marker == END) {
                        State::Frame
                    } else {
                        State::Closed
                    };
                }
            }
        }
        Ok(events)
    }

    /// A registered invocation, or its payload as visible text when TMLv0 rejects it.
    fn call_or_text(&mut self, body: &str, start: usize) -> Vec<Event> {
        if let Some(events) = self.call(body) {
            return events;
        }
        if body.is_empty() {
            return vec![];
        }
        self.spans.push(Some(start..start + body.len()));
        vec![Event::Content(body.to_owned())]
    }

    fn call(&mut self, body: &str) -> Option<Vec<Event>> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct RawCall<'a> {
            name: String,
            #[serde(borrow)]
            args: &'a RawValue,
        }

        let parsed: RawCall<'_> = serde_json::from_str(body).ok()?;
        let args = parsed.args.get().trim();
        if !args.starts_with('{')
            || !self
                .tools
                .iter()
                .any(|tool| tool["function"]["name"] == parsed.name)
            || self.name.as_ref().is_some_and(|header| header != &parsed.name)
        {
            return None;
        }
        let index = self.calls;
        self.calls += 1;
        Some(vec![
            Event::ToolBegin {
                index,
                name: parsed.name,
                id: None,
            },
            Event::ToolArguments {
                index,
                text: args.to_owned(),
            },
            Event::ToolEnd { index },
        ])
    }

    pub fn finish(&mut self, cause: Termination) -> Result<Vec<Event>> {
        self.spans.clear();
        if matches!(cause, Termination::Cancelled | Termination::ExecutionError) {
            self.buffer.clear();
            self.pending_text.clear();
            self.pending_controls.clear();
            self.call_scan_pos = 0;
            return Ok(vec![]);
        }
        self.buffer
            .push_str(&escape(&std::mem::take(&mut self.pending_text)));
        self.pending_controls.clear();
        let mut events = self.drain()?;
        if let State::Body { kind: Body::Call, model: true } = self.state {
            let start = self.consumed_bytes();
            let body = unescape(&std::mem::take(&mut self.buffer));
            // A call cut off by the output limit, a stop string, or a protocol stop is never executed.
            if cause == Termination::Eos {
                events.extend(self.call_or_text(&body, start));
            }
        }
        // An unterminated header carries no content.
        self.buffer.clear();
        self.call_scan_pos = 0;
        self.state = State::Closed;
        Ok(events)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TmlGuardBody {
    Text,
    Thinking,
    Call,
    Unframed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TmlGuardState {
    FrameBoundary,
    ModelHeaderStart,
    ModelHeaderName,
    InBody { kind: TmlGuardBody, has_visible: bool },
    Closed,
}

/// Decision returned by [`TmlFrameGuard::check`] before a generated token is published.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum TmlGuardDecision {
    /// Token obeys the TMLv0 frame protocol and the guard DFA has advanced.
    Allow,
    /// Legal continuation set is a singleton: roll back before this token and inject `token`.
    InjectToken(u32),
    /// Legal continuation set has multiple tokens: roll back before this token and sample
    /// one token with the provided int32 vocabulary bitmask, then return to unconstrained mode.
    MaskSingleStep(Vec<i32>),
    /// Empty-frame spin or intervention cap reached: cleanly terminate generation.
    Terminate,
}

/// Lazy O(1) TMLv0 frame-protocol guard for unconstrained (`grammar.is_none()`) requests.
///
/// Keeps the common path completely unconstrained (`grammar_constrained = false`, preserving
/// two-frame pipelining and full speculative width) and intervenes only when a generated token
/// violates the TMLv0 frame grammar (e.g., an undeclared tool header when `tools=[]`, a
/// `<|content_thinking|>` frame when `effort == 0`, a repeated `<|content_invoke_tool_json|>`
/// inside a call body, or a spoofed non-model role header).
#[derive(Clone, Debug)]
pub(crate) struct TmlFrameGuard {
    model: u32,
    user: Option<u32>,
    system: Option<u32>,
    tool: Option<u32>,
    text: u32,
    think: u32,
    json_call: u32,
    end: u32,
    turn_end: u32,
    text_call: Option<u32>,
    tool_error: Option<u32>,
    xml: Option<u32>,
    image: Option<u32>,
    begin: Option<u32>,
    eos_ids: Vec<u32>,
    vocab_size: usize,
    allow_tools: bool,
    allow_thinking: bool,
    state: TmlGuardState,
    consecutive_empty_frames: u8,
    interventions: u8,
}

impl TmlFrameGuard {
    const MAX_EMPTY_FRAMES: u8 = 8;
    const MAX_INTERVENTIONS: u8 = 32;

    pub(crate) fn new(
        start: OutputStart,
        control_tokens: &[(u32, String)],
        eos_ids: &[u32],
        vocab_size: usize,
        allow_tools: bool,
        allow_thinking: bool,
    ) -> Option<Self> {
        let find = |marker: &str| {
            control_tokens
                .iter()
                .find(|(_, m)| m == marker)
                .map(|(id, _)| *id)
        };
        let state = match start {
            OutputStart::RecipientFrame => TmlGuardState::FrameBoundary,
            OutputStart::RecipientHeader => TmlGuardState::ModelHeaderStart,
            OutputStart::Content => TmlGuardState::InBody {
                kind: TmlGuardBody::Text,
                has_visible: true,
            },
            OutputStart::Reasoning => TmlGuardState::InBody {
                kind: TmlGuardBody::Thinking,
                has_visible: true,
            },
            OutputStart::ToolBody => TmlGuardState::InBody {
                kind: TmlGuardBody::Call,
                has_visible: true,
            },
        };
        Some(Self {
            model: find(MODEL)?,
            user: find(USER),
            system: find(SYSTEM),
            tool: find(TOOL),
            text: find(TEXT)?,
            think: find(THINK)?,
            json_call: find(JSON_CALL)?,
            end: find(END)?,
            turn_end: find(TURN_END)?,
            text_call: find(TEXT_CALL),
            tool_error: find(TOOL_ERROR),
            xml: find(XML),
            image: find(IMAGE),
            begin: find(BEGIN),
            eos_ids: eos_ids.to_vec(),
            vocab_size,
            allow_tools,
            allow_thinking,
            state,
            consecutive_empty_frames: 0,
            interventions: 0,
        })
    }

    #[cfg(test)]
    pub(crate) fn allows_thinking(&self) -> bool {
        self.allow_thinking
    }

    #[cfg(test)]
    pub(crate) fn allows_tools(&self) -> bool {
        self.allow_tools
    }

    fn is_eos(&self, token: u32) -> bool {
        token == self.turn_end || self.eos_ids.contains(&token)
    }

    fn is_non_model_role(&self, token: u32) -> bool {
        Some(token) == self.user || Some(token) == self.system || Some(token) == self.tool
    }

    fn is_other_visible_content(&self, token: u32) -> bool {
        Some(token) == self.text_call
            || Some(token) == self.tool_error
            || Some(token) == self.xml
            || Some(token) == self.image
    }

    fn is_any_control(&self, token: u32) -> bool {
        token == self.model
            || token == self.text
            || token == self.think
            || token == self.json_call
            || token == self.end
            || token == self.turn_end
            || self.is_non_model_role(token)
            || self.is_other_visible_content(token)
            || Some(token) == self.begin
    }

    fn enter_body(&mut self, kind: TmlGuardBody) -> TmlGuardDecision {
        self.state = TmlGuardState::InBody {
            kind,
            has_visible: false,
        };
        TmlGuardDecision::Allow
    }

    fn mask_only(&self, allowed: &[u32]) -> Vec<i32> {
        let mut mask = vec![0i32; self.vocab_size.div_ceil(32)];
        for &tok in allowed {
            let idx = tok as usize;
            if idx < self.vocab_size {
                mask[idx / 32] |= (1u32 << (idx % 32)) as i32;
            }
        }
        mask
    }

    fn mask_ban(&self, banned: &[u32]) -> Vec<i32> {
        let mut mask = vec![-1i32; self.vocab_size.div_ceil(32)];
        let rem = self.vocab_size % 32;
        if rem != 0 {
            if let Some(last) = mask.last_mut() {
                *last = ((1u32 << rem) - 1) as i32;
            }
        }
        for &tok in banned {
            let idx = tok as usize;
            if idx < self.vocab_size {
                mask[idx / 32] &= !((1u32 << (idx % 32)) as i32);
            }
        }
        mask
    }

    fn banned_controls(&self, extra: &[u32]) -> Vec<u32> {
        let mut banned = Vec::with_capacity(14 + extra.len());
        banned.extend_from_slice(extra);
        for tok in [
            self.user,
            self.system,
            self.tool,
            self.text_call,
            self.tool_error,
            self.xml,
            self.image,
            self.begin,
        ]
        .into_iter()
        .flatten()
        {
            banned.push(tok);
        }
        banned
    }

    fn intervene(&mut self, decision: impl FnOnce(&Self) -> TmlGuardDecision) -> TmlGuardDecision {
        self.interventions = self.interventions.saturating_add(1);
        if self.interventions > Self::MAX_INTERVENTIONS {
            self.state = TmlGuardState::Closed;
            TmlGuardDecision::Terminate
        } else {
            decision(self)
        }
    }

    fn record_empty_frame(&mut self, next: TmlGuardState) -> TmlGuardDecision {
        self.consecutive_empty_frames = self.consecutive_empty_frames.saturating_add(1);
        if self.consecutive_empty_frames >= Self::MAX_EMPTY_FRAMES {
            self.state = TmlGuardState::Closed;
            TmlGuardDecision::Terminate
        } else {
            self.state = next;
            TmlGuardDecision::Allow
        }
    }

    fn no_tool_header_recovery(&mut self) -> TmlGuardDecision {
        if self.allow_thinking {
            self.intervene(|g| TmlGuardDecision::MaskSingleStep(g.mask_only(&[g.text, g.think])))
        } else {
            self.intervene(|g| TmlGuardDecision::InjectToken(g.text))
        }
    }

    /// Advances the DFA for a token injected by the runtime (e.g., `InjectToken` or `reasoning_cut`).
    pub(crate) fn advance_injected(&mut self, token: u32) {
        let _ = self.step(token, false);
    }

    /// Evaluates a candidate generated token before publication.
    ///
    /// On [`TmlGuardDecision::Allow`], the DFA has already transitioned.
    /// On [`TmlGuardDecision::InjectToken`] or [`TmlGuardDecision::MaskSingleStep`],
    /// the DFA state stays at the pre-token position so the caller can roll back
    /// and either inject the token (calling [`Self::advance_injected`]) or sample
    /// one masked token and pass it back through [`Self::check`].
    pub(crate) fn check(&mut self, token: u32) -> TmlGuardDecision {
        self.step(token, true)
    }

    fn step(&mut self, token: u32, enforce: bool) -> TmlGuardDecision {
        if self.is_eos(token) {
            self.state = TmlGuardState::Closed;
            return TmlGuardDecision::Allow;
        }
        match self.state {
            TmlGuardState::Closed => TmlGuardDecision::Allow,
            TmlGuardState::FrameBoundary => {
                if token == self.model {
                    self.state = TmlGuardState::ModelHeaderStart;
                    TmlGuardDecision::Allow
                } else if token == self.text || self.is_other_visible_content(token) {
                    self.enter_body(TmlGuardBody::Text)
                } else if token == self.think {
                    if !enforce || self.allow_thinking {
                        self.enter_body(TmlGuardBody::Thinking)
                    } else if !self.allow_tools {
                        self.intervene(|g| TmlGuardDecision::InjectToken(g.text))
                    } else {
                        self.intervene(|g| {
                            let banned = g.banned_controls(&[g.think]);
                            TmlGuardDecision::MaskSingleStep(g.mask_ban(&banned))
                        })
                    }
                } else if token == self.json_call {
                    if !enforce || self.allow_tools {
                        self.enter_body(TmlGuardBody::Call)
                    } else {
                        self.no_tool_header_recovery()
                    }
                } else if token == self.end {
                    if enforce {
                        self.record_empty_frame(TmlGuardState::FrameBoundary)
                    } else {
                        TmlGuardDecision::Allow
                    }
                } else if self.is_non_model_role(token) {
                    if enforce {
                        self.intervene(|g| {
                            TmlGuardDecision::MaskSingleStep(g.mask_only(&[g.model, g.turn_end]))
                        })
                    } else {
                        TmlGuardDecision::Allow
                    }
                } else if Some(token) == self.begin {
                    TmlGuardDecision::Allow
                } else {
                    self.consecutive_empty_frames = 0;
                    self.state = TmlGuardState::InBody {
                        kind: TmlGuardBody::Unframed,
                        has_visible: true,
                    };
                    TmlGuardDecision::Allow
                }
            }
            TmlGuardState::ModelHeaderStart => {
                if token == self.text || self.is_other_visible_content(token) {
                    self.enter_body(TmlGuardBody::Text)
                } else if Some(token) == self.begin {
                    TmlGuardDecision::Allow
                } else if token == self.think {
                    if !enforce || self.allow_thinking {
                        self.enter_body(TmlGuardBody::Thinking)
                    } else if !self.allow_tools {
                        self.intervene(|g| TmlGuardDecision::InjectToken(g.text))
                    } else {
                        self.intervene(|g| {
                            let banned = g.banned_controls(&[
                                g.think,
                                g.model,
                                g.end,
                                g.turn_end,
                                g.json_call,
                            ]);
                            TmlGuardDecision::MaskSingleStep(g.mask_ban(&banned))
                        })
                    }
                } else if token == self.json_call {
                    if !enforce || self.allow_tools {
                        self.enter_body(TmlGuardBody::Call)
                    } else {
                        self.no_tool_header_recovery()
                    }
                } else if token == self.end {
                    if enforce {
                        self.record_empty_frame(TmlGuardState::FrameBoundary)
                    } else {
                        self.state = TmlGuardState::FrameBoundary;
                        TmlGuardDecision::Allow
                    }
                } else if !enforce {
                    if token == self.model {
                        self.state = TmlGuardState::ModelHeaderStart;
                    } else if !self.is_non_model_role(token) {
                        self.state = TmlGuardState::ModelHeaderName;
                    }
                    TmlGuardDecision::Allow
                } else if !self.allow_tools {
                    // Undeclared tool/recipient name or invalid control token when no tools exist.
                    self.no_tool_header_recovery()
                } else if self.is_non_model_role(token) || token == self.model {
                    self.intervene(|g| {
                        let mut extra = vec![g.model, g.end, g.turn_end];
                        if !g.allow_thinking {
                            extra.push(g.think);
                        }
                        let banned = g.banned_controls(&extra);
                        TmlGuardDecision::MaskSingleStep(g.mask_ban(&banned))
                    })
                } else {
                    self.state = TmlGuardState::ModelHeaderName;
                    TmlGuardDecision::Allow
                }
            }
            TmlGuardState::ModelHeaderName => {
                if token == self.json_call {
                    self.enter_body(TmlGuardBody::Call)
                } else if token == self.text || self.is_other_visible_content(token) {
                    self.enter_body(TmlGuardBody::Text)
                } else if token == self.think {
                    if !enforce || self.allow_thinking {
                        self.enter_body(TmlGuardBody::Thinking)
                    } else {
                        self.intervene(|g| {
                            TmlGuardDecision::MaskSingleStep(g.mask_only(&[g.text, g.json_call]))
                        })
                    }
                } else if token == self.end {
                    if enforce {
                        self.record_empty_frame(TmlGuardState::FrameBoundary)
                    } else {
                        self.state = TmlGuardState::FrameBoundary;
                        TmlGuardDecision::Allow
                    }
                } else if token == self.model {
                    if enforce {
                        self.record_empty_frame(TmlGuardState::ModelHeaderStart)
                    } else {
                        self.state = TmlGuardState::ModelHeaderStart;
                        TmlGuardDecision::Allow
                    }
                } else if enforce && (self.is_non_model_role(token) || Some(token) == self.begin) {
                    self.intervene(|g| {
                        TmlGuardDecision::MaskSingleStep(
                            g.mask_only(&[g.json_call, g.text, g.end]),
                        )
                    })
                } else {
                    TmlGuardDecision::Allow
                }
            }
            TmlGuardState::InBody { kind, has_visible } => {
                if token == self.end {
                    if has_visible || !enforce {
                        if has_visible {
                            self.consecutive_empty_frames = 0;
                        }
                        self.state = TmlGuardState::FrameBoundary;
                        TmlGuardDecision::Allow
                    } else {
                        self.record_empty_frame(TmlGuardState::FrameBoundary)
                    }
                } else if enforce && kind == TmlGuardBody::Call && token == self.json_call {
                    self.intervene(|g| {
                        let banned = g.banned_controls(&[g.json_call, g.model, g.text, g.think]);
                        TmlGuardDecision::MaskSingleStep(g.mask_ban(&banned))
                    })
                } else if kind == TmlGuardBody::Unframed && self.is_any_control(token) {
                    let saved = self.state;
                    self.state = TmlGuardState::FrameBoundary;
                    let decision = self.step(token, enforce);
                    if matches!(
                        decision,
                        TmlGuardDecision::InjectToken(_) | TmlGuardDecision::MaskSingleStep(_)
                    ) {
                        self.state = saved;
                    }
                    decision
                } else {
                    self.state = TmlGuardState::InBody {
                        kind,
                        has_visible: true,
                    };
                    TmlGuardDecision::Allow
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn test_controls() -> Vec<(u32, String)> {
        CONTROL_MARKERS
            .iter()
            .enumerate()
            .map(|(i, s)| (i as u32 + 1, (*s).to_owned()))
            .collect()
    }

    fn ctrl_id(controls: &[(u32, String)], marker: &str) -> u32 {
        controls.iter().find(|(_, m)| m == marker).unwrap().0
    }

    fn parser(start: OutputStart) -> TmlOutput {
        TmlOutput::new(
            OutputConfig {
                structured: false,
                start,
                tools: vec![json!({"type":"function","function":{"name":"lookup"}})],
                strip_tool_markup: false,
            },
            test_controls(),
        )
    }

    fn feed(p: &mut TmlOutput, marker: &str, fragmented: bool) -> Result<Vec<Event>> {
        let id = p
            .control_tokens
            .iter()
            .find(|(_, m)| m == marker)
            .unwrap()
            .0;
        let mut events = p.push(Input::Token(id))?;
        if fragmented {
            for c in marker.chars() {
                events.extend(p.push(Input::Text(&c.to_string()))?);
            }
        } else {
            events.extend(p.push(Input::Text(marker))?);
        }
        Ok(events)
    }

    type Parsed = (String, String, Vec<(String, String)>);

    /// Feeds framing markers as control tokens and other pieces as ordinary text.
    fn run(start: OutputStart, pieces: &[&str], cause: Termination) -> Parsed {
        let mut p = parser(start);
        let mut events = vec![];
        for piece in pieces {
            if CONTROL_MARKERS.contains(piece) {
                events.extend(feed(&mut p, piece, true).unwrap());
            } else {
                events.extend(p.push(Input::Text(piece)).unwrap());
            }
        }
        events.extend(p.finish(cause).unwrap());
        let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), vec![]);
        for event in events {
            match event {
                Event::Reasoning(text) => reasoning.push_str(&text),
                Event::Content(text) => content.push_str(&text),
                Event::ToolBegin { name, .. } => calls.push((name, String::new())),
                Event::ToolArguments { text, .. } => calls.last_mut().unwrap().1.push_str(&text),
                _ => {}
            }
        }
        (reasoning, content, calls)
    }

    #[test]
    fn content_headers_stream_reasoning_content_and_parallel_tools() {
        for fragmented in [false, true] {
            let mut p = parser(OutputStart::RecipientHeader);
            assert!(feed(&mut p, THINK, fragmented).unwrap().is_empty());
            assert!(p.reasoning_open());
            assert_eq!(
                p.push(Input::Text("Plan 世界")).unwrap(),
                vec![Event::Reasoning("Plan 世界".into())]
            );
            feed(&mut p, END, fragmented).unwrap();
            for index in 0..2 {
                feed(&mut p, MODEL, fragmented).unwrap();
                p.push(Input::Text("lookup")).unwrap();
                feed(&mut p, JSON_CALL, fragmented).unwrap();
                p.push(Input::Text(
                    r#"{"name":"lookup","args":{"q":"世界 <|end_message|>","n":3}}"#,
                ))
                .unwrap();
                assert_eq!(
                    feed(&mut p, END, fragmented).unwrap(),
                    vec![
                        Event::ToolBegin {
                            index,
                            name: "lookup".into(),
                            id: None
                        },
                        Event::ToolArguments {
                            index,
                            text: r#"{"q":"世界 <|end_message|>","n":3}"#.into()
                        },
                        Event::ToolEnd { index },
                    ]
                );
            }
            feed(&mut p, MODEL, fragmented).unwrap();
            feed(&mut p, TEXT, fragmented).unwrap();
            let before = p.received;
            assert_eq!(
                p.push(Input::Text("Answer & café")).unwrap(),
                vec![Event::Content("Answer & café".into())]
            );
            assert_eq!(
                p.content_spans(),
                vec![Some(before..before + "Answer & café".len())]
            );
            feed(&mut p, END, fragmented).unwrap();
            assert!(p.finish(Termination::Eos).unwrap().is_empty());
        }
    }

    #[test]
    fn ordinary_delimiter_spellings_remain_content() {
        let mut p = parser(OutputStart::Content);
        let text = "literal <|end_message|><|message_model|><|content_thinking|> &lt;|";
        let mut result = String::new();
        for c in text.chars() {
            for event in p.push(Input::Text(&c.to_string())).unwrap() {
                let Event::Content(value) = event else {
                    panic!("ordinary text changed framing")
                };
                result.push_str(&value);
            }
        }
        assert_eq!(result, text);
        assert!(p.finish(Termination::OutputLimit).unwrap().is_empty());
    }

    #[test]
    fn frames_without_headers_and_frames_of_other_authors() {
        let frame = OutputStart::RecipientFrame;
        let call = r#"{"name":"lookup","args":{}}"#;
        assert_eq!(
            run(frame, &[THINK, "t", END, TEXT, "a", END, JSON_CALL, call, END], Termination::Eos),
            ("t".into(), "a".into(), vec![("lookup".into(), "{}".into())])
        );
        assert_eq!(
            run(frame, &[USER, TEXT, "echo", END, MODEL, "bob", TEXT, "hi", END, TOOL, "lookup", TEXT, "x", END],
                Termination::Eos),
            (String::new(), "hi".into(), vec![])
        );
        let skipped = [BEGIN, "noise", END, "echo", MODEL, TEXT, "x", END];
        assert_eq!(run(frame, &skipped, Termination::Eos).1, "x");
        assert_eq!(run(frame, &["plain", END, MODEL, TEXT, " more", END], Termination::Eos).1, "plain more");
        assert_eq!(
            run(frame, &["plain", MODEL, THINK, "t", END], Termination::Eos),
            ("t".into(), "plain".into(), vec![])
        );
        let visible = [MODEL, TOOL_ERROR, "bad", END, MODEL, "lookup", TEXT_CALL, "raw", END, MODEL, TEXT, "a",
                       MODEL, "b", END];
        assert_eq!(run(frame, &visible, Termination::Eos).1, "badrawa<|message_model|>b");
    }

    #[test]
    fn rejected_invocations_surface_as_text_and_open_calls_complete_only_at_eos() {
        let frame = OutputStart::RecipientFrame;
        for body in [
            r#"{"name":"other","args":{}}"#,
            r#"{"name":"lookup","args":[]}"#,
            r#"{"name":"lookup","args":{},"extra":1}"#,
            r#"{"name":7,"args":{}}"#,
            "incomplete",
        ] {
            assert_eq!(run(frame, &[MODEL, JSON_CALL, body, END], Termination::Eos).1, body);
            assert_eq!(run(OutputStart::ToolBody, &[body], Termination::Eos).1, body);
        }
        assert_eq!(
            run(frame, &[MODEL, "other", JSON_CALL, r#"{"name":"lookup","args":{}}"#, END], Termination::Eos).1,
            r#"{"name":"lookup","args":{}}"#
        );
        let open = [MODEL, "lookup", JSON_CALL, r#"{"name":"lookup","args":{"ok":true}}"#];
        assert_eq!(run(frame, &open, Termination::Eos).2, vec![("lookup".into(), r#"{"ok":true}"#.into())]);
        for cause in [Termination::OutputLimit, Termination::UserStop, Termination::Cancelled, Termination::ExecutionError] {
            assert_eq!(run(frame, &open, cause), Parsed::default());
        }
        assert_eq!(run(frame, &[MODEL, "lookup"], Termination::Eos), Parsed::default());
    }

    #[test]
    fn prompt_tail_selects_the_parser_start() {
        let controls = test_controls();
        let id = |marker: &str| ctrl_id(&controls, marker);
        for (tail, start) in [
            (vec![id(TEXT), 100, id(END)], OutputStart::RecipientFrame),
            (vec![id(END), id(TURN_END)], OutputStart::RecipientFrame),
            (vec![id(MODEL)], OutputStart::RecipientHeader),
            (vec![id(MODEL), id(TEXT), 100, 101], OutputStart::Content),
            (vec![id(MODEL), id(THINK), 100], OutputStart::Reasoning),
            (vec![id(MODEL), 100, id(JSON_CALL)], OutputStart::ToolBody),
            (vec![100], OutputStart::RecipientFrame),
        ] {
            assert_eq!(prompt_start(&tail, &controls), start);
        }
    }

    #[test]
    fn header_buffer_enforces_one_mib_bound() {
        let mut p = parser(OutputStart::RecipientHeader);
        let oversized = "x".repeat((1 << 20) + 1);
        let error = p
            .push(Input::Text(&oversized))
            .err()
            .expect("oversized TML header must fail");
        assert!(error.to_string().contains("1 MiB"), "{error}");
    }

    #[test]
    fn call_preserves_raw_json_arguments_including_arbitrary_precision_integers() {
        let big = "123456789012345678901234567890";
        let args = format!(r#"{{"z":{big},"a":-999999999999999999999999999999,"nested":{{"id":{big}}}}}"#);
        let payload = format!(r#"{{"args":{args},"name":"lookup"}}"#);
        let parsed = run(
            OutputStart::RecipientFrame,
            &[MODEL, "lookup", JSON_CALL, &payload, END],
            Termination::Eos,
        );
        assert_eq!(parsed.2, vec![("lookup".into(), args)]);

        let duplicate = r#"{"name":"lookup","name":"lookup","args":{}}"#;
        assert_eq!(
            run(
                OutputStart::RecipientFrame,
                &[MODEL, "lookup", JSON_CALL, duplicate, END],
                Termination::Eos,
            )
            .1,
            duplicate
        );
    }

    #[test]
    fn repeated_invocation_marker_in_call_body_fails_immediately() {
        let mut p = parser(OutputStart::RecipientFrame);
        feed(&mut p, MODEL, false).unwrap();
        p.push(Input::Text("Bash")).unwrap();
        feed(&mut p, JSON_CALL, false).unwrap();
        let error = feed(&mut p, JSON_CALL, false)
            .err()
            .expect("second JSON_CALL control token inside Body::Call must fail immediately");
        assert!(error.to_string().contains("repeated invocation marker"), "{error}");

        // Coalesced JSON_CALL + END in a single Input::Text chunk must also fail immediately.
        let mut coalesced = parser(OutputStart::RecipientFrame);
        feed(&mut coalesced, MODEL, false).unwrap();
        coalesced.push(Input::Text("Bash")).unwrap();
        feed(&mut coalesced, JSON_CALL, false).unwrap();
        let controls = test_controls();
        coalesced.push(Input::Token(ctrl_id(&controls, JSON_CALL))).unwrap();
        coalesced.push(Input::Token(ctrl_id(&controls, END))).unwrap();
        let coalesced_err = coalesced
            .push(Input::Text(&format!("prefix 世界 {JSON_CALL}{END}")))
            .err()
            .expect("coalesced repeated JSON_CALL + END in one chunk must fail");
        assert!(
            coalesced_err.to_string().contains("repeated invocation marker"),
            "{coalesced_err}"
        );

        // Literal marker text inside a JSON string argument remains escaped and valid.
        let mut ok = parser(OutputStart::RecipientFrame);
        feed(&mut ok, MODEL, false).unwrap();
        ok.push(Input::Text("lookup")).unwrap();
        feed(&mut ok, JSON_CALL, false).unwrap();
        ok.push(Input::Text("{\"name\":\"lookup\",\"args\":{\"raw\":\"世界 "))
            .unwrap();
        ok.push(Input::Text("<|content_invoke_tool_json|>\"}}"))
            .unwrap();
        let events = feed(&mut ok, END, false).unwrap();
        assert!(matches!(events.first(), Some(Event::ToolBegin { name, .. }) if name == "lookup"));
    }

    fn mask_allows(mask: &[i32], token: u32) -> bool {
        let idx = token as usize;
        ((mask[idx / 32] as u32) >> (idx % 32)) & 1 == 1
    }

    #[test]
    fn frame_guard_catches_bash_header_when_no_tools_and_injects_text() {
        let controls = test_controls();
        let id = |m| ctrl_id(&controls, m);
        let vocab = 128;
        let mut guard = TmlFrameGuard::new(
            OutputStart::RecipientFrame,
            &controls,
            &[id(TURN_END)],
            vocab,
            false,
            false,
        )
        .unwrap();

        assert_eq!(guard.check(id(MODEL)), TmlGuardDecision::Allow);
        // Attempted thinking on frame 1 when effort=0 -> exact singleton InjectToken(TEXT).
        assert_eq!(guard.check(id(THINK)), TmlGuardDecision::InjectToken(id(TEXT)));
        guard.advance_injected(id(TEXT));
        // Normal text preface + END + MODEL.
        assert_eq!(guard.check(50), TmlGuardDecision::Allow);
        assert_eq!(guard.check(51), TmlGuardDecision::Allow);
        assert_eq!(guard.check(id(END)), TmlGuardDecision::Allow);
        assert_eq!(guard.check(id(MODEL)), TmlGuardDecision::Allow);
        // Hallucinated 'Bash' token (id 99) -> caught immediately before JSON_CALL!
        assert_eq!(guard.check(99), TmlGuardDecision::InjectToken(id(TEXT)));
        guard.advance_injected(id(TEXT));
        assert_eq!(guard.check(52), TmlGuardDecision::Allow);
        assert_eq!(guard.check(id(END)), TmlGuardDecision::Allow);
        assert_eq!(guard.check(id(TURN_END)), TmlGuardDecision::Allow);
    }

    #[test]
    fn frame_guard_masks_text_or_think_when_no_tools_and_thinking_allowed() {
        let controls = test_controls();
        let id = |m| ctrl_id(&controls, m);
        let mut guard = TmlFrameGuard::new(
            OutputStart::RecipientFrame,
            &controls,
            &[id(TURN_END)],
            100,
            false,
            true,
        )
        .unwrap();

        assert_eq!(guard.check(id(MODEL)), TmlGuardDecision::Allow);
        match guard.check(77) {
            TmlGuardDecision::MaskSingleStep(mask) => {
                assert_eq!(mask.len(), 100usize.div_ceil(32));
                assert!(mask_allows(&mask, id(TEXT)));
                assert!(mask_allows(&mask, id(THINK)));
                assert!(!mask_allows(&mask, 77));
                assert!(!mask_allows(&mask, id(JSON_CALL)));
            }
            other => panic!("expected MaskSingleStep, got {other:?}"),
        }
        // Masked GPU step returns TEXT; DFA advances cleanly.
        assert_eq!(guard.check(id(TEXT)), TmlGuardDecision::Allow);
        assert_eq!(guard.check(60), TmlGuardDecision::Allow);
    }

    #[test]
    fn frame_guard_bans_thinking_and_repeated_invoke_when_tools_allowed() {
        let controls = test_controls();
        let id = |m| ctrl_id(&controls, m);
        let vocab = 100;
        let mut guard = TmlFrameGuard::new(
            OutputStart::RecipientFrame,
            &controls,
            &[id(TURN_END)],
            vocab,
            true,
            false,
        )
        .unwrap();

        assert_eq!(guard.check(id(MODEL)), TmlGuardDecision::Allow);
        // THINK forbidden even with tools enabled; TEXT and ordinary tool-name tokens stay allowed.
        match guard.check(id(THINK)) {
            TmlGuardDecision::MaskSingleStep(mask) => {
                assert!(!mask_allows(&mask, id(THINK)));
                assert!(!mask_allows(&mask, id(JSON_CALL)));
                assert!(mask_allows(&mask, id(TEXT)));
                assert!(mask_allows(&mask, 77)); // tool name token
                // Padding bits above vocab_size must be zero.
                let pad_bits = (mask[3] as u32) >> (vocab % 32);
                assert_eq!(pad_bits, 0);
            }
            other => panic!("expected MaskSingleStep, got {other:?}"),
        }
        // Tool name + JSON_CALL allowed.
        assert_eq!(guard.check(77), TmlGuardDecision::Allow);
        assert_eq!(guard.check(id(JSON_CALL)), TmlGuardDecision::Allow);
        // Second JSON_CALL inside Body::Call is caught and banned while '{' (token 88) stays allowed.
        match guard.check(id(JSON_CALL)) {
            TmlGuardDecision::MaskSingleStep(mask) => {
                assert!(!mask_allows(&mask, id(JSON_CALL)));
                assert!(mask_allows(&mask, 88));
                assert!(mask_allows(&mask, id(END)));
            }
            other => panic!("expected MaskSingleStep, got {other:?}"),
        }
        assert_eq!(guard.check(88), TmlGuardDecision::Allow);
        assert_eq!(guard.check(id(END)), TmlGuardDecision::Allow);
    }

    #[test]
    fn frame_guard_caps_empty_frame_spin_and_blocks_role_spoofing() {
        let controls = test_controls();
        let id = |m| ctrl_id(&controls, m);
        let mut guard = TmlFrameGuard::new(
            OutputStart::RecipientFrame,
            &controls,
            &[id(TURN_END)],
            100,
            false,
            false,
        )
        .unwrap();

        match guard.check(id(USER)) {
            TmlGuardDecision::MaskSingleStep(mask) => {
                assert!(mask_allows(&mask, id(MODEL)));
                assert!(mask_allows(&mask, id(TURN_END)));
                assert!(!mask_allows(&mask, id(USER)));
            }
            other => panic!("expected MaskSingleStep for USER role spoof, got {other:?}"),
        }

        for i in 0..TmlFrameGuard::MAX_EMPTY_FRAMES {
            assert_eq!(guard.check(id(MODEL)), TmlGuardDecision::Allow);
            assert_eq!(guard.check(id(TEXT)), TmlGuardDecision::Allow);
            let decision = guard.check(id(END));
            if i + 1 < TmlFrameGuard::MAX_EMPTY_FRAMES {
                assert_eq!(decision, TmlGuardDecision::Allow);
            } else {
                assert_eq!(decision, TmlGuardDecision::Terminate);
            }
        }
        assert_eq!(guard.state, TmlGuardState::Closed);
        assert_eq!(guard.check(id(USER)), TmlGuardDecision::Allow);
    }

    #[test]
    fn frame_guard_matches_tml_output_for_all_states_and_control_markers() {
        let controls = test_controls();
        let id = |m| ctrl_id(&controls, m);

        // Regression test: when allow_tools == false, ModelHeaderStart must still allow
        // other visible content markers (XML/IMAGE/TEXT_CALL/TOOL_ERROR) and BEGIN no-op,
        // matching TmlOutput::drain, while still catching undeclared tool names and JSON_CALL.
        for allow_thinking in [false, true] {
            for marker in [TEXT, TEXT_CALL, TOOL_ERROR, XML, IMAGE] {
                let mut guard = TmlFrameGuard::new(
                    OutputStart::RecipientHeader,
                    &controls,
                    &[id(TURN_END)],
                    128,
                    false,
                    allow_thinking,
                )
                .unwrap();
                assert_eq!(
                    guard.check(id(marker)),
                    TmlGuardDecision::Allow,
                    "ModelHeaderStart must allow {marker} when allow_tools=false"
                );
                assert_eq!(
                    guard.state,
                    TmlGuardState::InBody { kind: TmlGuardBody::Text, has_visible: false }
                );
                // Verify TmlOutput accepts the same sequence as visible content.
                assert_eq!(
                    run(OutputStart::RecipientHeader, &[marker, "ok", END], Termination::Eos).1,
                    "ok"
                );
            }

            let mut begin_guard = TmlFrameGuard::new(
                OutputStart::RecipientHeader,
                &controls,
                &[id(TURN_END)],
                128,
                false,
                allow_thinking,
            )
            .unwrap();
            assert_eq!(begin_guard.check(id(BEGIN)), TmlGuardDecision::Allow);
            assert_eq!(begin_guard.state, TmlGuardState::ModelHeaderStart);
            assert_eq!(
                run(OutputStart::RecipientHeader, &[BEGIN, TEXT, "ok", END], Termination::Eos).1,
                "ok"
            );
        }

        // Cross-check every guard state x control marker: any marker allowed by TmlFrameGuard
        // must also be accepted without error by TmlOutput from the matching parser state.
        let states: &[(OutputStart, &[&str])] = &[
            (OutputStart::RecipientFrame, &[]),
            (OutputStart::RecipientHeader, &[]),
            (OutputStart::RecipientHeader, &["lookup"]),
            (OutputStart::Content, &[]),
            (OutputStart::Reasoning, &[]),
            (OutputStart::ToolBody, &[]),
        ];
        for &(start, prefix) in states {
            for marker in CONTROL_MARKERS {
                let mut guard = TmlFrameGuard::new(
                    start,
                    &controls,
                    &[id(TURN_END)],
                    128,
                    true,
                    true,
                )
                .unwrap();
                let mut out = parser(start);
                for piece in prefix {
                    assert_eq!(guard.check(77), TmlGuardDecision::Allow);
                    out.push(Input::Text(piece)).unwrap();
                }
                if guard.check(id(marker)) == TmlGuardDecision::Allow {
                    feed(&mut out, marker, false).unwrap_or_else(|e| {
                        panic!("TmlOutput rejected guard-allowed {marker} from {start:?}/{prefix:?}: {e}")
                    });
                }
            }
        }
    }

    #[test]
    fn frame_guard_edge_cases_continue_body_unframed_rollback_and_long_headers() {
        let controls = test_controls();
        let id = |m| ctrl_id(&controls, m);

        // Continue-final-message starts with has_visible=true, so an immediate END is not empty.
        for start in [OutputStart::Content, OutputStart::Reasoning, OutputStart::ToolBody] {
            let mut guard =
                TmlFrameGuard::new(start, &controls, &[id(TURN_END)], 128, false, false).unwrap();
            assert_eq!(guard.check(id(END)), TmlGuardDecision::Allow);
            assert_eq!(guard.consecutive_empty_frames, 0);
        }

        // Unframed body rollback must preserve InBody::Unframed when an intervening control fails.
        let mut unframed = TmlFrameGuard::new(
            OutputStart::RecipientFrame,
            &controls,
            &[id(TURN_END)],
            128,
            false,
            false,
        )
        .unwrap();
        assert_eq!(unframed.check(50), TmlGuardDecision::Allow);
        let saved = unframed.state;
        assert_eq!(
            saved,
            TmlGuardState::InBody { kind: TmlGuardBody::Unframed, has_visible: true }
        );
        assert_eq!(
            unframed.check(id(THINK)),
            TmlGuardDecision::InjectToken(id(TEXT))
        );
        assert_eq!(unframed.state, saved);

        // Long model header (> 64 tokens) remains legal when allow_tools == true.
        let mut long_hdr = TmlFrameGuard::new(
            OutputStart::RecipientHeader,
            &controls,
            &[id(TURN_END)],
            128,
            true,
            true,
        )
        .unwrap();
        for _ in 0..80 {
            assert_eq!(long_hdr.check(77), TmlGuardDecision::Allow);
        }
        assert_eq!(long_hdr.check(id(JSON_CALL)), TmlGuardDecision::Allow);

        // Exceeding MAX_INTERVENTIONS transitions directly to Closed.
        let mut capped = TmlFrameGuard::new(
            OutputStart::RecipientHeader,
            &controls,
            &[id(TURN_END)],
            128,
            false,
            false,
        )
        .unwrap();
        for _ in 0..TmlFrameGuard::MAX_INTERVENTIONS {
            assert_eq!(capped.check(99), TmlGuardDecision::InjectToken(id(TEXT)));
        }
        assert_eq!(capped.check(99), TmlGuardDecision::Terminate);
        assert_eq!(capped.state, TmlGuardState::Closed);
    }

    #[test]
    fn tml_output_protocol_stop_drops_unclosed_call_without_executing_or_leaking() {
        // First emit a completed tool call, then open a second call that never closes
        // before a guard ProtocolStop arrives: only the prior closed call executes.
        let (reasoning, content, calls) = run(
            OutputStart::RecipientFrame,
            &[
                MODEL,
                "lookup",
                JSON_CALL,
                r#"{"name":"lookup","args":{"q":"a"}}"#,
                END,
                MODEL,
                "lookup",
                JSON_CALL,
                r#"{"name":"lookup","args":{"q":"b"}}"#,
            ],
            Termination::ProtocolStop,
        );
        assert!(reasoning.is_empty());
        assert!(content.is_empty(), "unclosed call must not leak as content: {content:?}");
        assert_eq!(calls.len(), 1, "only the prior closed call may execute: {calls:?}");
        assert_eq!(calls[0].0, "lookup");

        // Truncated JSON inside an unclosed call is also dropped rather than leaked.
        let (reasoning2, content2, calls2) = run(
            OutputStart::RecipientFrame,
            &[MODEL, "lookup", JSON_CALL, r#"{"name":"lookup","args":{"q":"#],
            Termination::ProtocolStop,
        );
        assert!(reasoning2.is_empty());
        assert!(content2.is_empty(), "truncated unclosed call must not leak: {content2:?}");
        assert!(calls2.is_empty(), "truncated unclosed call must not execute: {calls2:?}");
    }
}
