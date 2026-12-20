/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Translate DeepSeek DSML output into shared output events.

use super::{
    Event, Input, ModelOutput, Termination,
    tagged::{OutputConfig, OutputStart},
};
use crate::Result;
use deepseek_recipe::stream::output_parser::ChunkKind;
use serde::de::{Deserializer, MapAccess, Visitor};
use serde_json::Value;
use std::collections::HashSet;
use std::ops::Range;

const BUFFER_LIMIT: usize = 1024 * 1024;

pub(crate) const CONTROL_MARKERS: [&str; 2] = [
    deepseek_recipe_core::special_tokens::SpecialToken::ThinkingEnd.default_str(),
    deepseek_recipe_core::special_tokens::SpecialToken::Dsml.default_str(),
];

#[derive(Default)]
struct Call {
    name: String,
    arguments: String,
    strict: bool,
    has_argument: bool,
    /// Where the current `string="false"` value starts in `arguments`.
    literal: Option<usize>,
    literal_quoted: bool,
    literal_escaped: bool,
    published_argument_bytes: usize,
}

impl Call {
    fn check_size(&self) -> Result<()> {
        if self.name.len().saturating_add(self.arguments.len()) > BUFFER_LIMIT {
            return Err("DeepSeek tool call exceeds the 1 MiB buffer bound".into());
        }
        Ok(())
    }

    /// Publishes argument bytes appended since the previous call.
    ///
    /// A value whose `string="false"` text may still be rewritten stays private
    /// until `close_literal` decides, so published text never changes afterwards.
    fn publish(&mut self, index: usize, out: &mut Vec<Parsed>) -> Result<()> {
        self.check_size()?;
        if self.literal.is_some() || self.published_argument_bytes == self.arguments.len() {
            return Ok(());
        }
        out.push(Parsed {
            event: Event::ToolArguments {
                index,
                text: self.arguments[self.published_argument_bytes..].to_owned(),
            },
            span: None,
        });
        self.published_argument_bytes = self.arguments.len();
        Ok(())
    }

    /// Retain the model's text when it cannot be decoded as a value in the argument object.
    fn close_literal(&mut self) {
        let Some(start) = self.literal.take() else {
            return;
        };
        self.literal_quoted = false;
        self.literal_escaped = false;
        let text = &self.arguments[start..];
        // A one-element array consumes the same nesting level as the argument object
        // and requires the parameter to contain exactly one JSON value.
        if serde_json::from_str::<[Value; 1]>(&format!("[{text}]")).is_err() {
            let retained = serde_json::to_string(text).expect("serializing a string cannot fail");
            self.arguments.replace_range(start.., &retained);
        }
    }
}

struct Parsed {
    event: Event,
    span: Option<Range<usize>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Match3 {
    Full,
    Partial,
    None,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DsmlAt {
    Open(usize),
    Close(usize),
    Partial,
    None,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OpenWordParse {
    Full {
        tag: &'static str,
        spaced: bool,
        end: usize,
    },
    Partial,
    None,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InvokeParse {
    Full { len: usize },
    Partial,
    None,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CloseParse {
    Full { tag: &'static str, len: usize },
    Partial,
    None,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BlockParse {
    Full { tag: &'static str, len: usize },
    Partial,
    None,
}

enum ParamHeaderParse {
    Full {
        len: usize,
        spaced: bool,
        key: String,
        string_attr: Option<bool>,
    },
    Partial,
    Malformed {
        consume_len: usize,
    },
    NotParameter,
}

enum ValueKind {
    String { stack: Vec<String> },
    Raw { json_in_string: bool },
    Inferred { key: String, raw: String },
}

enum State {
    Reasoning { strip_newlines: bool },
    Content { strip_newlines: bool },
    BlockOpenPending { reasoning: bool, opener_len: usize },
    WrapperStart,
    WrapperName { name: String },
    NamedJson { depth: usize, in_string: bool, escaped: bool },
    WrapperClose,
    ToolCalls,
    ToolName { name: String },
    InvokeAfterName,
    InvokeBody,
    ParamValue { kind: ValueKind },
    SkipMalformedParam,
    Finished,
}

const DSML_SPECIAL: &str = "｜DSML｜";
const THINKING_END: &str = "</think>";

fn dsml_marker_pattern(closing: bool) -> Vec<(u8, bool)> {
    let mut pattern = vec![(b'<', false)];
    if closing {
        pattern.push((b'/', false));
    }
    pattern.extend(DSML_SPECIAL.bytes().map(|byte| (byte, true)));
    pattern
}

fn thinking_end_pattern() -> Vec<(u8, bool)> {
    THINKING_END.bytes().map(|byte| (byte, true)).collect()
}

fn plain_pattern(text: &str) -> Vec<(u8, bool)> {
    text.bytes().map(|byte| (byte, false)).collect()
}

const OPEN_TAGS: [&str; 6] = [
    "function_calls",
    "tool_calls",
    "parameter",
    "tool_call",
    "invoke",
    "calls",
];
const CLOSE_TAGS: [&str; 6] = [
    "function_calls",
    "parameter",
    "tool_calls",
    "tool_call",
    "invoke",
    "calls",
];

fn is_block_tag(tag: &str) -> bool {
    matches!(tag, "calls" | "tool_calls" | "function_calls" | "tool_call")
}

struct Parser {
    buf: String,
    kinds: Vec<u8>,
    pos: usize,
    base: usize,
    state: State,
    call: Option<Call>,
    calls: usize,
    strict_tools: HashSet<String>,
    parse_tool_calls: bool,
    param_mode: Option<bool>,
}

impl Parser {
    fn new(start: OutputStart, strict_tools: HashSet<String>, parse_tool_calls: bool) -> Self {
        let state = if start == OutputStart::ToolBody {
            State::ToolCalls
        } else if start == OutputStart::Reasoning {
            State::Reasoning {
                strip_newlines: true,
            }
        } else {
            State::Content {
                strip_newlines: true,
            }
        };
        Self {
            buf: String::new(),
            kinds: Vec::new(),
            pos: 0,
            base: 0,
            state,
            call: None,
            calls: 0,
            strict_tools,
            parse_tool_calls,
            param_mode: None,
        }
    }

    fn append(&mut self, text: &str, kind: ChunkKind) {
        let kind = match kind {
            ChunkKind::Text => 0,
            ChunkKind::PlainTokens => 1,
            ChunkKind::SpecialToken => 2,
        };
        self.buf.push_str(text);
        self.kinds.extend(std::iter::repeat_n(kind, text.len()));
    }

    fn consumed(&self) -> usize {
        self.base + self.pos
    }

    fn at_end(&self) -> bool {
        self.pos >= self.buf.len()
    }

    fn remaining(&self) -> &[u8] {
        &self.buf.as_bytes()[self.pos..]
    }

    fn remaining_str(&self) -> &str {
        &self.buf[self.pos..]
    }

    fn compact(&mut self) {
        if self.pos == 0 {
            return;
        }
        if self.pos >= self.buf.len() {
            self.base += self.pos;
            self.buf.clear();
            self.kinds.clear();
            self.pos = 0;
        } else if self.pos >= 4096 {
            self.buf.drain(..self.pos);
            self.kinds.drain(..self.pos);
            self.base += self.pos;
            self.pos = 0;
        }
    }

    fn match_pattern_at(&self, offset: usize, pattern: &[(u8, bool)]) -> Match3 {
        let rem = self.remaining();
        if offset >= rem.len() {
            return if pattern.is_empty() {
                Match3::Full
            } else {
                Match3::Partial
            };
        }
        for (i, &(byte, special)) in pattern.iter().enumerate() {
            let at = offset + i;
            if at >= rem.len() {
                return Match3::Partial;
            }
            if rem[at] != byte {
                return Match3::None;
            }
            let kind = self.kinds[self.pos + at];
            if kind != 0 {
                if special {
                    if kind != 2 {
                        return Match3::None;
                    }
                } else if kind != 1 {
                    return Match3::None;
                }
            }
        }
        Match3::Full
    }

    fn plain_status_at(&self, offset: usize, text: &str) -> Match3 {
        self.match_pattern_at(offset, &plain_pattern(text))
    }

    fn dsml_at(&self, offset: usize) -> DsmlAt {
        let open = self.match_pattern_at(offset, &dsml_marker_pattern(false));
        let close = self.match_pattern_at(offset, &dsml_marker_pattern(true));
        if open == Match3::Full {
            DsmlAt::Open(1 + DSML_SPECIAL.len())
        } else if close == Match3::Full {
            DsmlAt::Close(2 + DSML_SPECIAL.len())
        } else if open == Match3::Partial || close == Match3::Partial {
            DsmlAt::Partial
        } else {
            DsmlAt::None
        }
    }

    fn parse_open_word_at(&self, offset: usize, marker_len: usize) -> OpenWordParse {
        let rem = self.remaining();
        let mut i = offset + marker_len;
        let mut spaced = false;
        loop {
            if i >= rem.len() {
                return OpenWordParse::Partial;
            }
            if rem[i] == b' ' || rem[i] == b'\t' {
                spaced = true;
                i += 1;
            } else {
                break;
            }
        }
        match self.tag_word_at(i, &OPEN_TAGS) {
            (Some((tag, end)), _) => OpenWordParse::Full { tag, spaced, end },
            (None, true) => OpenWordParse::Partial,
            (None, false) => OpenWordParse::None,
        }
    }

    fn parse_block_open_at(&self, offset: usize) -> BlockParse {
        let marker_len = match self.dsml_at(offset) {
            DsmlAt::Open(len) => len,
            DsmlAt::Partial => return BlockParse::Partial,
            _ => return BlockParse::None,
        };
        let word = match self.parse_open_word_at(offset, marker_len) {
            OpenWordParse::Full { tag, end, .. } if is_block_tag(tag) => (tag, end),
            OpenWordParse::Partial => return BlockParse::Partial,
            _ => return BlockParse::None,
        };
        let rem = self.remaining();
        let mut i = word.1;
        loop {
            if i >= rem.len() {
                return BlockParse::Partial;
            }
            if rem[i] == b' ' || rem[i] == b'\t' {
                i += 1;
            } else {
                break;
            }
        }
        if rem[i] == b'>' && self.kinds[self.pos + i] != 2 {
            BlockParse::Full {
                tag: word.0,
                len: i + 1,
            }
        } else {
            BlockParse::None
        }
    }

    fn thinking_close_at(&self, offset: usize) -> Match3 {
        self.match_pattern_at(offset, &thinking_end_pattern())
    }

    fn tag_word_at(
        &self,
        offset: usize,
        tags: &[&'static str],
    ) -> (Option<(&'static str, usize)>, bool) {
        let rem = self.remaining();
        let mut partial = false;
        for &tag in tags {
            match self.plain_status_at(offset, tag) {
                Match3::Full => {
                    let end = offset + tag.len();
                    if end < rem.len() {
                        let next = rem[end];
                        if next.is_ascii_alphanumeric() || next == b'_' {
                            continue;
                        }
                        return (Some((tag, end)), false);
                    }
                    if !partial {
                        return (Some((tag, end)), true);
                    }
                }
                Match3::Partial => partial = true,
                Match3::None => {}
            }
        }
        (None, partial)
    }

    fn parse_open_word(&self, marker_len: usize) -> OpenWordParse {
        self.parse_open_word_at(0, marker_len)
    }

    fn parse_close_tag(&self, marker_len: usize) -> CloseParse {
        let rem = self.remaining();
        let rem_len = rem.len();
        let mut i = marker_len;
        loop {
            if i >= rem_len {
                return CloseParse::Partial;
            }
            if rem[i] == b' ' || rem[i] == b'\t' {
                i += 1;
            } else {
                break;
            }
        }
        let (tag, word_end) = match self.tag_word_at(i, &CLOSE_TAGS) {
            (Some(found), _) => found,
            (None, true) => return CloseParse::Partial,
            (None, false) => return CloseParse::None,
        };
        let mut j = word_end;
        loop {
            if j >= rem_len {
                return CloseParse::Partial;
            }
            if rem[j] == b' ' || rem[j] == b'\t' {
                j += 1;
            } else {
                break;
            }
        }
        if rem[j] == b'>' && self.kinds[self.pos + j] != 2 {
            CloseParse::Full { tag, len: j + 1 }
        } else {
            CloseParse::None
        }
    }

    fn parse_invoke_open_at(&self, offset: usize) -> InvokeParse {
        let marker_len = match self.dsml_at(offset) {
            DsmlAt::Open(len) => len,
            DsmlAt::Partial => return InvokeParse::Partial,
            _ => return InvokeParse::None,
        };
        let word = match self.parse_open_word_at(offset, marker_len) {
            OpenWordParse::Full { tag, end, .. } if tag == "invoke" => end,
            OpenWordParse::Partial => return InvokeParse::Partial,
            _ => return InvokeParse::None,
        };
        let rem = self.remaining();
        let rem_len = rem.len();
        let mut i = word;
        loop {
            if i >= rem_len {
                return InvokeParse::Partial;
            }
            if rem[i] == b' ' || rem[i] == b'\t' {
                i += 1;
            } else {
                break;
            }
        }
        match self.plain_status_at(i, "name") {
            Match3::Full => i += 4,
            Match3::Partial => return InvokeParse::Partial,
            Match3::None => return InvokeParse::None,
        }
        loop {
            if i >= rem_len {
                return InvokeParse::Partial;
            }
            if rem[i] == b' ' || rem[i] == b'\t' {
                i += 1;
            } else {
                break;
            }
        }
        if i >= rem_len {
            return InvokeParse::Partial;
        }
        if rem[i] != b'=' || self.kinds[self.pos + i] == 2 {
            return InvokeParse::None;
        }
        i += 1;
        loop {
            if i >= rem_len {
                return InvokeParse::Partial;
            }
            if rem[i] == b' ' || rem[i] == b'\t' {
                i += 1;
            } else {
                break;
            }
        }
        if i >= rem_len {
            return InvokeParse::Partial;
        }
        if rem[i] != b'"' || self.kinds[self.pos + i] == 2 {
            return InvokeParse::None;
        }
        InvokeParse::Full { len: i + 1 }
    }

    fn parse_invoke_open(&self) -> InvokeParse {
        self.parse_invoke_open_at(0)
    }

    fn parse_parameter_header(&self) -> Result<ParamHeaderParse> {
        let marker_len = match self.dsml_at(0) {
            DsmlAt::Open(len) => len,
            _ => return Ok(ParamHeaderParse::NotParameter),
        };
        let rem = self.remaining();
        let rem_len = rem.len();
        let mut i = marker_len;
        let mut spaced = false;
        loop {
            if i >= rem_len {
                return Ok(ParamHeaderParse::Partial);
            }
            if rem[i] == b' ' || rem[i] == b'\t' {
                spaced = true;
                i += 1;
            } else {
                break;
            }
        }
        match self.plain_status_at(i, "parameter") {
            Match3::Full => i += "parameter".len(),
            Match3::Partial => return Ok(ParamHeaderParse::Partial),
            Match3::None => return Ok(ParamHeaderParse::NotParameter),
        }
        if i < rem_len {
            let next = rem[i];
            if next.is_ascii_alphanumeric() || next == b'_' {
                return Ok(ParamHeaderParse::NotParameter);
            }
        } else {
            return Ok(ParamHeaderParse::Partial);
        }
        let skip_ws = |i: &mut usize| -> bool {
            loop {
                if *i >= rem_len {
                    return false;
                }
                let byte = rem[*i];
                if matches!(byte, b' ' | b'\t' | b'\n' | b'\r') {
                    *i += 1;
                } else {
                    return true;
                }
            }
        };
        if !skip_ws(&mut i) {
            return Ok(ParamHeaderParse::Partial);
        }
        match self.plain_status_at(i, "name") {
            Match3::Full => i += 4,
            Match3::Partial => return Ok(ParamHeaderParse::Partial),
            Match3::None => {
                return Ok(ParamHeaderParse::Malformed {
                    consume_len: i.max(marker_len),
                });
            }
        }
        if !skip_ws(&mut i) {
            return Ok(ParamHeaderParse::Partial);
        }
        if i >= rem_len {
            return Ok(ParamHeaderParse::Partial);
        }
        if rem[i] != b'=' || self.kinds[self.pos + i] == 2 {
            return Ok(ParamHeaderParse::Malformed {
                consume_len: i.max(marker_len),
            });
        }
        i += 1;
        if !skip_ws(&mut i) {
            return Ok(ParamHeaderParse::Partial);
        }
        if i >= rem_len {
            return Ok(ParamHeaderParse::Partial);
        }
        if rem[i] != b'"' || self.kinds[self.pos + i] == 2 {
            return Ok(ParamHeaderParse::Malformed {
                consume_len: i.max(marker_len),
            });
        }
        i += 1;
        let key_start = i;
        loop {
            if i >= rem_len {
                return Ok(ParamHeaderParse::Partial);
            }
            let byte = rem[i];
            if byte == b'\\' {
                i += 1;
                if i >= rem_len {
                    return Ok(ParamHeaderParse::Partial);
                }
                let ch = std::str::from_utf8(&rem[i..])
                    .ok()
                    .and_then(|s| s.chars().next())
                    .map(char::len_utf8)
                    .unwrap_or(1);
                i += ch;
                continue;
            }
            if byte == b'"' {
                break;
            }
            i += 1;
        }
        let key_raw = std::str::from_utf8(&rem[key_start..i])
            .map_err(|error| format!("invalid DeepSeek parameter name: {error}"))?;
        let key = serde_json::from_str::<String>(&format!("\"{key_raw}\""))
            .unwrap_or_else(|_| key_raw.to_owned());
        i += 1;
        loop {
            if i >= rem_len {
                return Ok(ParamHeaderParse::Partial);
            }
            if rem[i] == b' ' || rem[i] == b'\t' {
                i += 1;
            } else {
                break;
            }
        }
        if i >= rem_len {
            return Ok(ParamHeaderParse::Partial);
        }
        if rem[i] == b'>' && self.kinds[self.pos + i] != 2 {
            return Ok(ParamHeaderParse::Full {
                len: i + 1,
                spaced,
                key,
                string_attr: None,
            });
        }
        if rem[i] != b's' {
            return Ok(ParamHeaderParse::Malformed {
                consume_len: i.max(marker_len),
            });
        }
        match self.plain_status_at(i, "string") {
            Match3::Full => i += "string".len(),
            Match3::Partial => return Ok(ParamHeaderParse::Partial),
            Match3::None => {
                return Ok(ParamHeaderParse::Malformed {
                    consume_len: i.max(marker_len),
                });
            }
        }
        if !skip_ws(&mut i) {
            return Ok(ParamHeaderParse::Partial);
        }
        if i >= rem_len {
            return Ok(ParamHeaderParse::Partial);
        }
        if rem[i] != b'=' || self.kinds[self.pos + i] == 2 {
            return Ok(ParamHeaderParse::Malformed {
                consume_len: i.max(marker_len),
            });
        }
        i += 1;
        if !skip_ws(&mut i) {
            return Ok(ParamHeaderParse::Partial);
        }
        if i >= rem_len {
            return Ok(ParamHeaderParse::Partial);
        }
        if rem[i] != b'"' || self.kinds[self.pos + i] == 2 {
            return Ok(ParamHeaderParse::Malformed {
                consume_len: i.max(marker_len),
            });
        }
        i += 1;
        let value_start = i;
        loop {
            if i >= rem_len {
                return Ok(ParamHeaderParse::Partial);
            }
            if rem[i] == b'"' {
                break;
            }
            i += 1;
        }
        let string_attr = match &rem[value_start..i] {
            b"true" => true,
            b"false" => false,
            _ => {
                return Err("invalid DeepSeek parameter string attribute".into());
            }
        };
        i += 1;
        loop {
            if i >= rem_len {
                return Ok(ParamHeaderParse::Partial);
            }
            if rem[i] == b' ' || rem[i] == b'\t' {
                i += 1;
            } else {
                break;
            }
        }
        if i >= rem_len {
            return Ok(ParamHeaderParse::Partial);
        }
        if rem[i] != b'>' || self.kinds[self.pos + i] == 2 {
            return Err("invalid DeepSeek parameter attribute syntax".into());
        }
        Ok(ParamHeaderParse::Full {
            len: i + 1,
            spaced,
            key,
            string_attr: Some(string_attr),
        })
    }
}

impl Parser {
    fn has_quoted_literal(&self) -> bool {
        self.call.as_ref().is_some_and(|call| call.literal_quoted)
    }

    fn skip_until_lt(&mut self) {
        let rem = self.remaining();
        if rem.is_empty() {
            return;
        }
        if rem[0] == b'<' {
            self.pos += 1;
            return;
        }
        if let Some(index) = rem.iter().position(|&byte| byte == b'<') {
            self.pos += index;
        } else {
            self.pos += rem.len();
        }
    }

    fn append_raw(&mut self, slice: &str, out: &mut Vec<Parsed>) -> Result<()> {
        if slice.is_empty() {
            return Ok(());
        }
        let index = self.calls;
        let call = self
            .call
            .as_mut()
            .ok_or("DeepSeek tool arguments have no call")?;
        if call.strict && call.literal.is_some() {
            for byte in slice.bytes() {
                if call.literal_escaped {
                    call.literal_escaped = false;
                } else if call.literal_quoted && byte == b'\\' {
                    call.literal_escaped = true;
                } else if byte == b'"' {
                    call.literal_quoted = !call.literal_quoted;
                }
            }
        }
        call.arguments.push_str(slice);
        call.publish(index, out)
    }

    fn append_string_data(&mut self, slice: &str, out: &mut Vec<Parsed>) -> Result<()> {
        if slice.is_empty() {
            return Ok(());
        }
        let index = self.calls;
        let escaped = serde_json::to_string(slice).expect("serializing a string cannot fail");
        let call = self
            .call
            .as_mut()
            .ok_or("DeepSeek tool arguments have no call")?;
        call.arguments.push_str(&escaped[1..escaped.len() - 1]);
        call.publish(index, out)
    }

    fn start_parameter(
        &mut self,
        key: String,
        string_attr: Option<bool>,
        out: &mut Vec<Parsed>,
    ) -> Result<ValueKind> {
        let Some(is_string) = string_attr else {
            return Ok(ValueKind::Inferred {
                key,
                raw: String::new(),
            });
        };
        let index = self.calls;
        let call = self
            .call
            .as_mut()
            .ok_or("DeepSeek tool arguments have no call")?;
        if call.has_argument {
            call.close_literal();
            call.arguments.push_str(", ");
        } else {
            call.arguments.push('{');
            call.has_argument = true;
        }
        let key = serde_json::to_string(&key).expect("serializing a string cannot fail");
        call.arguments.push_str(&key);
        call.arguments.push_str(": ");
        if is_string {
            call.arguments.push('"');
            call.literal = None;
            call.publish(index, out)?;
            Ok(ValueKind::String { stack: Vec::new() })
        } else {
            call.literal = Some(call.arguments.len());
            Ok(ValueKind::Raw {
                json_in_string: false,
            })
        }
    }

    fn finish_string_parameter(&mut self, out: &mut Vec<Parsed>) -> Result<()> {
        let index = self.calls;
        let call = self
            .call
            .as_mut()
            .ok_or("DeepSeek tool arguments have no call")?;
        call.arguments.push('"');
        call.publish(index, out)
    }

    fn finish_raw_parameter(&mut self, out: &mut Vec<Parsed>) -> Result<()> {
        let index = self.calls;
        let call = self
            .call
            .as_mut()
            .ok_or("DeepSeek tool arguments have no call")?;
        call.close_literal();
        call.publish(index, out)
    }

    fn finish_inferred_parameter(
        &mut self,
        key: String,
        raw: String,
        out: &mut Vec<Parsed>,
    ) -> Result<()> {
        let value = infer_value_json(&raw)?;
        let index = self.calls;
        let call = self
            .call
            .as_mut()
            .ok_or("DeepSeek tool arguments have no call")?;
        if call.has_argument {
            call.close_literal();
            call.arguments.push_str(", ");
        } else {
            call.arguments.push('{');
            call.has_argument = true;
        }
        let key = serde_json::to_string(&key).expect("serializing a string cannot fail");
        call.arguments.push_str(&key);
        call.arguments.push_str(": ");
        call.arguments.push_str(&value);
        call.literal = None;
        call.publish(index, out)
    }

    fn finish_call(&mut self, out: &mut Vec<Parsed>) -> Result<()> {
        let index = self.calls;
        let mut call = self
            .call
            .take()
            .ok_or("DeepSeek tool arguments have no call")?;
        call.close_literal();
        if call.has_argument {
            call.arguments.push('}');
        } else {
            call.arguments.push_str("{}");
        }
        validate_arguments(&call.arguments)?;
        call.publish(index, out)?;
        out.push(Parsed {
            event: Event::ToolEnd { index },
            span: None,
        });
        self.calls += 1;
        Ok(())
    }

    fn feed(&mut self, text: &str, kind: ChunkKind) -> Result<Vec<Parsed>> {
        self.append(text, kind);
        let mut out = Vec::new();
        while self.step(&mut out)? {}
        self.compact();
        Ok(out)
    }

    fn step(&mut self, out: &mut Vec<Parsed>) -> Result<bool> {
        let state = std::mem::replace(&mut self.state, State::Finished);
        let (next, progressed) = self.step_state(state, out)?;
        self.state = next;
        Ok(progressed)
    }

    fn step_state(&mut self, state: State, out: &mut Vec<Parsed>) -> Result<(State, bool)> {
        match state {
            State::Reasoning { strip_newlines } => self.step_text(true, strip_newlines, out),
            State::Content { strip_newlines } => self.step_text(false, strip_newlines, out),
            State::BlockOpenPending {
                reasoning,
                opener_len,
            } => self.step_block_open_pending(reasoning, opener_len, out),
            State::WrapperStart => self.step_wrapper_start(out),
            State::WrapperName { mut name } => self.step_wrapper_name(&mut name, out),
            State::NamedJson {
                mut depth,
                mut in_string,
                mut escaped,
            } => self.step_named_json(&mut depth, &mut in_string, &mut escaped),
            State::WrapperClose => self.step_wrapper_close(out),
            State::ToolCalls => self.step_tool_calls(out),
            State::ToolName { mut name } => {
                if self.at_end() {
                    return Ok((State::ToolName { name }, false));
                }
                let rem = self.remaining();
                let quote = rem.iter().position(|&byte| byte == b'"');
                let end = quote.unwrap_or(rem.len());
                let piece = std::str::from_utf8(&rem[..end])
                    .map_err(|error| format!("invalid DeepSeek tool name: {error}"))?;
                name.push_str(piece);
                self.pos += end;
                if name.len() > BUFFER_LIMIT {
                    return Err("DeepSeek tool call exceeds the 1 MiB buffer bound".into());
                }
                if quote.is_none() {
                    return Ok((State::ToolName { name }, true));
                }
                self.pos += 1;
                if name.is_empty() {
                    return Err("tool function name is empty".into());
                }
                let call = Call {
                    name: name.clone(),
                    strict: self.strict_tools.contains(&name),
                    ..Call::default()
                };
                call.check_size()?;
                out.push(Parsed {
                    event: Event::ToolBegin {
                        index: self.calls,
                        name,
                        id: None,
                    },
                    span: None,
                });
                self.call = Some(call);
                Ok((State::InvokeAfterName, true))
            }
            State::InvokeAfterName => {
                if self.at_end() {
                    return Ok((State::InvokeAfterName, false));
                }
                loop {
                    if self.at_end() {
                        return Ok((State::InvokeAfterName, true));
                    }
                    let byte = self.remaining()[0];
                    if matches!(byte, b' ' | b'\t' | b'\n' | b'\r') {
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                if self.remaining()[0] != b'>' {
                    if self.call.is_some() {
                        self.finish_call(out)?;
                    }
                    return Ok((State::ToolCalls, true));
                }
                self.pos += 1;
                Ok((State::InvokeBody, true))
            }
            State::InvokeBody => self.step_invoke_body(out),
            State::ParamValue { kind } => match kind {
                ValueKind::String { stack } => self.step_param_string(stack, out),
                ValueKind::Raw { json_in_string } => self.step_param_raw(json_in_string, out),
                ValueKind::Inferred { key, raw } => self.step_param_inferred(key, raw, out),
            },
            State::SkipMalformedParam => self.step_skip_malformed(out),
            State::Finished => {
                if self.at_end() {
                    Ok((State::Finished, false))
                } else {
                    self.pos = self.buf.len();
                    Ok((State::Finished, true))
                }
            }
        }
    }

    fn step_text(
        &mut self,
        reasoning: bool,
        strip_newlines: bool,
        out: &mut Vec<Parsed>,
    ) -> Result<(State, bool)> {
        let rebuild = |strip: bool| {
            if reasoning {
                State::Reasoning {
                    strip_newlines: strip,
                }
            } else {
                State::Content {
                    strip_newlines: strip,
                }
            }
        };
        if self.at_end() {
            return Ok((rebuild(strip_newlines), false));
        }
        if strip_newlines {
            if self.remaining()[0] == b'\n' {
                self.pos += 1;
                return Ok((rebuild(true), true));
            }
        }
        if reasoning && self.remaining()[0] == b'\n' {
            let rem = self.remaining();
            let newlines = rem.iter().take_while(|&&byte| byte == b'\n').count();
            if newlines == rem.len() {
                return Ok((rebuild(false), false));
            }
            match self.thinking_close_at(newlines) {
                Match3::Full => {
                    self.pos += newlines + THINKING_END.len();
                    return Ok((
                        State::Content {
                            strip_newlines: true,
                        },
                        true,
                    ));
                }
                Match3::Partial => return Ok((rebuild(false), false)),
                Match3::None => {
                    let text = std::str::from_utf8(&rem[..newlines])
                        .map_err(|error| format!("invalid DeepSeek output: {error}"))?
                        .to_owned();
                    self.pos += newlines;
                    out.push(Parsed {
                        event: Event::Reasoning(text),
                        span: None,
                    });
                    return Ok((rebuild(false), true));
                }
            }
        }
        if self.remaining()[0] == b'<' {
            if reasoning {
                match self.thinking_close_at(0) {
                    Match3::Full => {
                        self.pos += THINKING_END.len();
                        return Ok((
                            State::Content {
                                strip_newlines: true,
                            },
                            true,
                        ));
                    }
                    Match3::Partial => return Ok((rebuild(false), false)),
                    Match3::None => {}
                }
            } else {
                match self.thinking_close_at(0) {
                    Match3::Full => {
                        self.pos += THINKING_END.len();
                        return Ok((rebuild(false), true));
                    }
                    Match3::Partial => return Ok((rebuild(false), false)),
                    Match3::None => {}
                }
            }
            if self.parse_tool_calls {
                match self.plain_status_at(0, "<tool_call>") {
                    Match3::Full => {
                        self.pos += "<tool_call>".len();
                        return Ok((State::WrapperStart, true));
                    }
                    Match3::Partial => return Ok((rebuild(false), false)),
                    Match3::None => {}
                }
                match self.dsml_at(0) {
                    DsmlAt::Close(marker_len) => match self.parse_close_tag(marker_len) {
                        CloseParse::Full { len, .. } => {
                            self.pos += len;
                            return Ok((rebuild(false), true));
                        }
                        CloseParse::Partial => return Ok((rebuild(false), false)),
                        CloseParse::None => {}
                    },
                    DsmlAt::Open(marker_len) => match self.parse_open_word(marker_len) {
                        OpenWordParse::Partial => return Ok((rebuild(false), false)),
                        OpenWordParse::Full { tag, .. } if is_block_tag(tag) => {
                            match self.parse_block_open_at(0) {
                                BlockParse::Full { len, .. } => {
                                    return Ok((
                                        State::BlockOpenPending {
                                            reasoning,
                                            opener_len: len,
                                        },
                                        true,
                                    ));
                                }
                                BlockParse::Partial => return Ok((rebuild(false), false)),
                                BlockParse::None => {
                                    self.pos += marker_len;
                                    return Ok((State::ToolCalls, true));
                                }
                            }
                        }
                        _ => {
                            self.pos += marker_len;
                            return Ok((State::ToolCalls, true));
                        }
                    },
                    DsmlAt::Partial => return Ok((rebuild(false), false)),
                    DsmlAt::None => {}
                }
            }
        }
        let rem = self.remaining();
        let end = if rem[0] == b'<' {
            1 + rem[1..]
                .iter()
                .position(|&byte| byte == b'<')
                .unwrap_or(rem.len() - 1)
        } else {
            rem.iter()
                .position(|&byte| byte == b'<')
                .unwrap_or(rem.len())
        };
        let text = std::str::from_utf8(&rem[..end])
            .map_err(|error| format!("invalid DeepSeek output: {error}"))?
            .to_owned();
        let start = self.base + self.pos;
        self.pos += end;
        let span = Some(start..start + end);
        out.push(Parsed {
            event: if reasoning {
                Event::Reasoning(text)
            } else {
                Event::Content(text)
            },
            span: if reasoning { None } else { span },
        });
        Ok((rebuild(false), true))
    }

    fn step_tool_calls(&mut self, _out: &mut Vec<Parsed>) -> Result<(State, bool)> {
        if self.at_end() {
            return Ok((State::ToolCalls, false));
        }
        match self.dsml_at(0) {
            DsmlAt::Open(_) => match self.parse_invoke_open() {
                InvokeParse::Full { len } => {
                    self.pos += len;
                    Ok((State::ToolName { name: String::new() }, true))
                }
                InvokeParse::Partial => Ok((State::ToolCalls, false)),
                InvokeParse::None => {
                    let marker_len = match self.dsml_at(0) {
                        DsmlAt::Open(len) => len,
                        _ => 1,
                    };
                    self.pos += marker_len;
                    Ok((State::ToolCalls, true))
                }
            },
            DsmlAt::Close(marker_len) => match self.parse_close_tag(marker_len) {
                CloseParse::Full { tag, len } => {
                    self.pos += len;
                    if is_block_tag(tag) {
                        Ok((State::Finished, true))
                    } else {
                        Ok((State::ToolCalls, true))
                    }
                }
                CloseParse::Partial => Ok((State::ToolCalls, false)),
                CloseParse::None => {
                    self.pos += marker_len;
                    Ok((State::ToolCalls, true))
                }
            },
            DsmlAt::Partial => Ok((State::ToolCalls, false)),
            DsmlAt::None => {
                let rem = self.remaining();
                let bare = "invoke name=\"";
                let invoke_at = rem
                    .windows(bare.len())
                    .position(|window| window == bare.as_bytes());
                let lt_at = rem.iter().position(|&byte| byte == b'<');
                if let Some(invoke_at) = invoke_at
                    && lt_at.is_none_or(|lt| invoke_at < lt)
                    && self.plain_status_at(invoke_at, bare) == Match3::Full
                {
                    self.pos += invoke_at + bare.len();
                    return Ok((State::ToolName { name: String::new() }, true));
                }
                if lt_at == Some(0) {
                    self.pos += 1;
                } else if let Some(lt_at) = lt_at {
                    self.pos += lt_at;
                } else {
                    self.pos += rem.len();
                }
                Ok((State::ToolCalls, true))
            }
        }
    }

    fn step_invoke_body(&mut self, out: &mut Vec<Parsed>) -> Result<(State, bool)> {
        if self.at_end() {
            return Ok((State::InvokeBody, false));
        }
        match self.dsml_at(0) {
            DsmlAt::Open(marker_len) => match self.parse_parameter_header()? {
                ParamHeaderParse::Full {
                    len,
                    spaced,
                    key,
                    string_attr,
                } => {
                    if let Some(mode) = self.param_mode {
                        if mode != spaced {
                            return Err(
                                "mixed DeepSeek parameter spellings in one function_calls block"
                                    .into(),
                            );
                        }
                    } else {
                        self.param_mode = Some(spaced);
                    }
                    self.pos += len;
                    let kind = self.start_parameter(key, string_attr, out)?;
                    Ok((State::ParamValue { kind }, true))
                }
                ParamHeaderParse::Partial => Ok((State::InvokeBody, false)),
                ParamHeaderParse::Malformed { consume_len } => {
                    let advance = consume_len
                        .max(marker_len)
                        .min(self.buf.len().saturating_sub(self.pos))
                        .max(1);
                    self.pos += advance;
                    Ok((State::SkipMalformedParam, true))
                }
                ParamHeaderParse::NotParameter => {
                    self.pos += marker_len;
                    Ok((State::InvokeBody, true))
                }
            },
            DsmlAt::Close(marker_len) => match self.parse_close_tag(marker_len) {
                CloseParse::Full { tag, len } => {
                    self.pos += len;
                    if tag == "invoke" {
                        self.finish_call(out)?;
                        Ok((State::ToolCalls, true))
                    } else if is_block_tag(tag) {
                        if self.call.is_some() {
                            self.finish_call(out)?;
                        }
                        Ok((State::Finished, true))
                    } else {
                        Ok((State::InvokeBody, true))
                    }
                }
                CloseParse::Partial => Ok((State::InvokeBody, false)),
                CloseParse::None => {
                    self.pos += marker_len;
                    Ok((State::InvokeBody, true))
                }
            },
            DsmlAt::Partial => Ok((State::InvokeBody, false)),
            DsmlAt::None => {
                self.skip_until_lt();
                Ok((State::InvokeBody, true))
            }
        }
    }

    fn step_skip_malformed(&mut self, out: &mut Vec<Parsed>) -> Result<(State, bool)> {
        if self.at_end() {
            return Ok((State::SkipMalformedParam, false));
        }
        match self.dsml_at(0) {
            DsmlAt::Close(marker_len) => match self.parse_close_tag(marker_len) {
                CloseParse::Full { tag, len } => {
                    self.pos += len;
                    if tag == "parameter" {
                        Ok((State::InvokeBody, true))
                    } else if tag == "invoke" {
                        self.finish_call(out)?;
                        Ok((State::ToolCalls, true))
                    } else if is_block_tag(tag) {
                        if self.call.is_some() {
                            self.finish_call(out)?;
                        }
                        Ok((State::Finished, true))
                    } else {
                        Ok((State::SkipMalformedParam, true))
                    }
                }
                CloseParse::Partial => Ok((State::SkipMalformedParam, false)),
                CloseParse::None => {
                    self.pos += marker_len;
                    Ok((State::SkipMalformedParam, true))
                }
            },
            DsmlAt::Partial => Ok((State::SkipMalformedParam, false)),
            DsmlAt::Open(_) | DsmlAt::None => {
                self.skip_until_lt();
                Ok((State::SkipMalformedParam, true))
            }
        }
    }

    fn step_param_string(
        &mut self,
        mut stack: Vec<String>,
        out: &mut Vec<Parsed>,
    ) -> Result<(State, bool)> {
        let mut progressed = false;
        loop {
            if self.at_end() {
                return Ok((
                    State::ParamValue {
                        kind: ValueKind::String { stack },
                    },
                    progressed,
                ));
            }
            match self.dsml_at(0) {
                DsmlAt::Partial => {
                    return Ok((
                        State::ParamValue {
                            kind: ValueKind::String { stack },
                        },
                        progressed,
                    ));
                }
                DsmlAt::Open(marker_len) => match self.parse_open_word(marker_len) {
                    OpenWordParse::Partial => {
                        return Ok((
                            State::ParamValue {
                                kind: ValueKind::String { stack },
                            },
                            progressed,
                        ));
                    }
                    OpenWordParse::Full { tag, end, .. } => {
                        stack.push(tag.to_owned());
                        let slice = self.remaining_str()[..end].to_owned();
                        self.append_string_data(&slice, out)?;
                        self.pos += end;
                        progressed = true;
                    }
                    OpenWordParse::None => {
                        let slice = self.remaining_str()[..marker_len].to_owned();
                        self.append_string_data(&slice, out)?;
                        self.pos += marker_len;
                        progressed = true;
                    }
                },
                DsmlAt::Close(marker_len) => match self.parse_close_tag(marker_len) {
                    CloseParse::Partial => {
                        return Ok((
                            State::ParamValue {
                                kind: ValueKind::String { stack },
                            },
                            progressed,
                        ));
                    }
                    CloseParse::Full { tag, len } => {
                        if tag == "parameter"
                            && stack.last().map(String::as_str) != Some("parameter")
                        {
                            self.pos += len;
                            self.finish_string_parameter(out)?;
                            return Ok((State::InvokeBody, true));
                        }
                        if tag == "invoke"
                            && stack.last().map(String::as_str) != Some("invoke")
                        {
                            self.pos += len;
                            self.finish_string_parameter(out)?;
                            self.finish_call(out)?;
                            return Ok((State::ToolCalls, true));
                        }
                        if stack.last().map(String::as_str) == Some(tag) {
                            stack.pop();
                        }
                        let slice = self.remaining_str()[..len].to_owned();
                        self.append_string_data(&slice, out)?;
                        self.pos += len;
                        progressed = true;
                    }
                    CloseParse::None => {
                        let slice = self.remaining_str()[..marker_len].to_owned();
                        self.append_string_data(&slice, out)?;
                        self.pos += marker_len;
                        progressed = true;
                    }
                },
                DsmlAt::None => {
                    let rem = self.remaining();
                    let len = if rem[0] == b'<' {
                        1
                    } else {
                        rem.iter()
                            .position(|&byte| byte == b'<')
                            .unwrap_or(rem.len())
                    };
                    let slice = self.remaining_str()[..len].to_owned();
                    self.append_string_data(&slice, out)?;
                    self.pos += len;
                    progressed = true;
                }
            }
        }
    }

    fn raw_parameter_closer_boundary(&self, closer_len: usize) -> Match3 {
        let rem = self.remaining();
        if closer_len >= rem.len() {
            return Match3::Partial;
        }
        let mut i = closer_len;
        while i < rem.len() && matches!(rem[i], b' ' | b'\t' | b'\n' | b'\r') {
            i += 1;
        }
        if i >= rem.len() {
            Match3::Partial
        } else if rem[i] == b'<' {
            Match3::Full
        } else {
            Match3::None
        }
    }

    fn step_param_raw(
        &mut self,
        mut json_in_string: bool,
        out: &mut Vec<Parsed>,
    ) -> Result<(State, bool)> {
        let mut progressed = false;
        loop {
            if self.at_end() {
                return Ok((
                    State::ParamValue {
                        kind: ValueKind::Raw { json_in_string },
                    },
                    progressed,
                ));
            }
            let rem = self.remaining();
            let byte = rem[0];
            if byte == b'"' {
                self.append_raw("\"", out)?;
                self.pos += 1;
                json_in_string = !json_in_string;
                progressed = true;
                continue;
            }
            if byte == b'\\' && json_in_string {
                if rem.len() < 2 {
                    return Ok((
                        State::ParamValue {
                            kind: ValueKind::Raw { json_in_string },
                        },
                        progressed,
                    ));
                }
                let next_len = std::str::from_utf8(&rem[1..])
                    .ok()
                    .and_then(|text| text.chars().next())
                    .map(char::len_utf8)
                    .unwrap_or(1);
                let total = 1 + next_len;
                let slice = self.remaining_str()[..total].to_owned();
                self.append_raw(&slice, out)?;
                self.pos += total;
                progressed = true;
                continue;
            }
            if byte == b'<' {
                match self.dsml_at(0) {
                    DsmlAt::Partial => {
                        return Ok((
                            State::ParamValue {
                                kind: ValueKind::Raw { json_in_string },
                            },
                            progressed,
                        ));
                    }
                    DsmlAt::Close(marker_len) => match self.parse_close_tag(marker_len) {
                        CloseParse::Partial => {
                            return Ok((
                                State::ParamValue {
                                    kind: ValueKind::Raw { json_in_string },
                                },
                                progressed,
                            ));
                        }
                        CloseParse::Full { tag, len } if tag == "parameter" => {
                            if json_in_string {
                                match self.raw_parameter_closer_boundary(len) {
                                    Match3::Full => {
                                        self.pos += len;
                                        self.finish_raw_parameter(out)?;
                                        return Ok((State::InvokeBody, true));
                                    }
                                    Match3::Partial => {
                                        return Ok((
                                            State::ParamValue {
                                                kind: ValueKind::Raw { json_in_string },
                                            },
                                            progressed,
                                        ));
                                    }
                                    Match3::None => {
                                        let slice = self.remaining_str()[..len].to_owned();
                                        self.append_raw(&slice, out)?;
                                        self.pos += len;
                                        progressed = true;
                                        continue;
                                    }
                                }
                            }
                            self.pos += len;
                            self.finish_raw_parameter(out)?;
                            return Ok((State::InvokeBody, true));
                        }
                        CloseParse::Full { len, .. } => {
                            let slice = self.remaining_str()[..len].to_owned();
                            self.append_raw(&slice, out)?;
                            self.pos += len;
                            progressed = true;
                            continue;
                        }
                        CloseParse::None => {
                            let slice = self.remaining_str()[..marker_len].to_owned();
                            self.append_raw(&slice, out)?;
                            self.pos += marker_len;
                            progressed = true;
                            continue;
                        }
                    },
                    DsmlAt::Open(marker_len) => {
                        let slice = self.remaining_str()[..marker_len].to_owned();
                        self.append_raw(&slice, out)?;
                        self.pos += marker_len;
                        progressed = true;
                        continue;
                    }
                    DsmlAt::None => {
                        self.append_raw("<", out)?;
                        self.pos += 1;
                        progressed = true;
                        continue;
                    }
                }
            }
            let stop = rem
                .iter()
                .position(|&current| {
                    current == b'"'
                        || current == b'<'
                        || (json_in_string && current == b'\\')
                })
                .unwrap_or(rem.len());
            let stop = stop.max(1);
            let slice = self.remaining_str()[..stop].to_owned();
            self.append_raw(&slice, out)?;
            self.pos += stop;
            progressed = true;
        }
    }

    fn step_param_inferred(
        &mut self,
        key: String,
        mut raw: String,
        out: &mut Vec<Parsed>,
    ) -> Result<(State, bool)> {
        let mut progressed = false;
        loop {
            if self.at_end() {
                return Ok((
                    State::ParamValue {
                        kind: ValueKind::Inferred { key, raw },
                    },
                    progressed,
                ));
            }
            let rem = self.remaining();
            if rem[0] == b'<' {
                match self.dsml_at(0) {
                    DsmlAt::Partial => {
                        return Ok((
                            State::ParamValue {
                                kind: ValueKind::Inferred { key, raw },
                            },
                            progressed,
                        ));
                    }
                    DsmlAt::Close(marker_len) => match self.parse_close_tag(marker_len) {
                        CloseParse::Partial => {
                            return Ok((
                                State::ParamValue {
                                    kind: ValueKind::Inferred { key, raw },
                                },
                                progressed,
                            ));
                        }
                        CloseParse::Full { tag, len } if tag == "parameter" => {
                            self.pos += len;
                            self.finish_inferred_parameter(key, raw, out)?;
                            return Ok((State::InvokeBody, true));
                        }
                        CloseParse::Full { len, .. } => {
                            raw.push_str(&self.remaining_str()[..len]);
                            self.pos += len;
                            progressed = true;
                            continue;
                        }
                        CloseParse::None => {
                            raw.push_str(&self.remaining_str()[..marker_len]);
                            self.pos += marker_len;
                            progressed = true;
                            continue;
                        }
                    },
                    DsmlAt::Open(marker_len) => {
                        if raw.trim().is_empty() {
                            return Ok((State::InvokeBody, true));
                        }
                        raw.push_str(&self.remaining_str()[..marker_len]);
                        self.pos += marker_len;
                        progressed = true;
                        continue;
                    }
                    DsmlAt::None => {
                        raw.push('<');
                        self.pos += 1;
                        progressed = true;
                        continue;
                    }
                }
            }
            let stop = rem.iter().position(|&byte| byte == b'<').unwrap_or(rem.len());
            raw.push_str(&self.remaining_str()[..stop]);
            self.pos += stop;
            progressed = true;
        }
    }

    fn step_block_open_pending(
        &mut self,
        reasoning: bool,
        opener_len: usize,
        out: &mut Vec<Parsed>,
    ) -> Result<(State, bool)> {
        let pending = State::BlockOpenPending {
            reasoning,
            opener_len,
        };
        if self.at_end() {
            return Ok((pending, false));
        }
        let rem = self.remaining();
        let mut i = opener_len;
        while i < rem.len() && matches!(rem[i], b' ' | b'\t' | b'\n' | b'\r') {
            i += 1;
        }
        if i >= rem.len() {
            return Ok((pending, false));
        }
        match self.parse_invoke_open_at(i) {
            InvokeParse::Full { .. } => {
                self.pos += i;
                return Ok((State::ToolCalls, true));
            }
            InvokeParse::Partial => return Ok((pending, false)),
            InvokeParse::None => {}
        }
        let slice = self.remaining_str()[..opener_len].to_owned();
        let start = self.base + self.pos;
        self.pos += opener_len;
        if reasoning {
            out.push(Parsed {
                event: Event::Reasoning(slice),
                span: None,
            });
            Ok((
                State::Reasoning {
                    strip_newlines: false,
                },
                true,
            ))
        } else {
            out.push(Parsed {
                event: Event::Content(slice),
                span: Some(start..start + opener_len),
            });
            Ok((
                State::Content {
                    strip_newlines: false,
                },
                true,
            ))
        }
    }

    fn append_named_arguments(&mut self, slice: &str) -> Result<()> {
        if slice.is_empty() {
            return Ok(());
        }
        let call = self
            .call
            .as_mut()
            .ok_or("DeepSeek tool arguments have no call")?;
        call.arguments.push_str(slice);
        call.check_size()
    }

    fn finish_named_call(&mut self, out: &mut Vec<Parsed>) -> Result<()> {
        let index = self.calls;
        let mut call = self
            .call
            .take()
            .ok_or("DeepSeek tool arguments have no call")?;
        validate_arguments(&call.arguments)?;
        call.publish(index, out)?;
        out.push(Parsed {
            event: Event::ToolEnd { index },
            span: None,
        });
        self.calls += 1;
        Ok(())
    }

    fn step_wrapper_start(&mut self, _out: &mut Vec<Parsed>) -> Result<(State, bool)> {
        let mut progressed = false;
        loop {
            if self.at_end() {
                return Ok((State::WrapperStart, progressed));
            }
            let byte = self.remaining()[0];
            if matches!(byte, b' ' | b'\t' | b'\n' | b'\r') {
                self.pos += 1;
                progressed = true;
            } else {
                break;
            }
        }
        match self.dsml_at(0) {
            DsmlAt::Open(_) => Ok((
                State::Content {
                    strip_newlines: false,
                },
                true,
            )),
            DsmlAt::Partial => Ok((State::WrapperStart, progressed)),
            _ => Ok((State::WrapperName { name: String::new() }, true)),
        }
    }

    fn step_wrapper_name(
        &mut self,
        name: &mut String,
        out: &mut Vec<Parsed>,
    ) -> Result<(State, bool)> {
        if self.at_end() {
            return Ok((State::WrapperName { name: name.clone() }, false));
        }
        let rem = self.remaining();
        if let Some(brace) = rem.iter().position(|&byte| byte == b'{') {
            let piece = std::str::from_utf8(&rem[..brace])
                .map_err(|error| format!("invalid DeepSeek tool name: {error}"))?;
            name.push_str(piece);
            let name = name.trim().to_owned();
            self.pos += brace + 1;
            if name.is_empty() {
                return Err("tool function name is empty".into());
            }
            if name.len() > BUFFER_LIMIT {
                return Err("DeepSeek tool call exceeds the 1 MiB buffer bound".into());
            }
            let mut call = Call {
                name: name.clone(),
                strict: self.strict_tools.contains(&name),
                ..Call::default()
            };
            call.arguments.push('{');
            call.check_size()?;
            out.push(Parsed {
                event: Event::ToolBegin {
                    index: self.calls,
                    name,
                    id: None,
                },
                span: None,
            });
            self.call = Some(call);
            Ok((
                State::NamedJson {
                    depth: 1,
                    in_string: false,
                    escaped: false,
                },
                true,
            ))
        } else {
            let piece = std::str::from_utf8(rem)
                .map_err(|error| format!("invalid DeepSeek tool name: {error}"))?;
            name.push_str(piece);
            if name.len() > BUFFER_LIMIT {
                return Err("DeepSeek tool call exceeds the 1 MiB buffer bound".into());
            }
            self.pos += rem.len();
            Ok((State::WrapperName { name: name.clone() }, true))
        }
    }

    fn step_named_json(
        &mut self,
        depth: &mut usize,
        in_string: &mut bool,
        escaped: &mut bool,
    ) -> Result<(State, bool)> {
        let mut progressed = false;
        loop {
            if self.at_end() {
                return Ok((
                    State::NamedJson {
                        depth: *depth,
                        in_string: *in_string,
                        escaped: *escaped,
                    },
                    progressed,
                ));
            }
            let rem = self.remaining();
            let byte = rem[0];
            if *in_string {
                if *escaped {
                    let next_len = std::str::from_utf8(rem)
                        .ok()
                        .and_then(|text| text.chars().next())
                        .map(char::len_utf8)
                        .unwrap_or(1);
                    let slice = self.remaining_str()[..next_len].to_owned();
                    self.append_named_arguments(&slice)?;
                    self.pos += next_len;
                    *escaped = false;
                    progressed = true;
                    continue;
                }
                if byte == b'\\' {
                    self.append_named_arguments("\\")?;
                    self.pos += 1;
                    *escaped = true;
                    progressed = true;
                    continue;
                }
                if byte == b'"' {
                    self.append_named_arguments("\"")?;
                    self.pos += 1;
                    *in_string = false;
                    progressed = true;
                    continue;
                }
                let stop = rem
                    .iter()
                    .position(|&current| current == b'\\' || current == b'"')
                    .unwrap_or(rem.len());
                let stop = stop.max(1);
                let slice = self.remaining_str()[..stop].to_owned();
                self.append_named_arguments(&slice)?;
                self.pos += stop;
                progressed = true;
                continue;
            }
            match byte {
                b'"' => {
                    self.append_named_arguments("\"")?;
                    self.pos += 1;
                    *in_string = true;
                    progressed = true;
                }
                b'{' => {
                    *depth += 1;
                    self.append_named_arguments("{")?;
                    self.pos += 1;
                    progressed = true;
                }
                b'}' => {
                    *depth = depth.saturating_sub(1);
                    self.append_named_arguments("}")?;
                    self.pos += 1;
                    progressed = true;
                    if *depth == 0 {
                        return Ok((State::WrapperClose, true));
                    }
                }
                _ => {
                    let stop = rem
                        .iter()
                        .position(|&current| current == b'"' || current == b'{' || current == b'}')
                        .unwrap_or(rem.len())
                        .max(1);
                    let slice = self.remaining_str()[..stop].to_owned();
                    self.append_named_arguments(&slice)?;
                    self.pos += stop;
                    progressed = true;
                }
            }
        }
    }

    fn step_wrapper_close(&mut self, out: &mut Vec<Parsed>) -> Result<(State, bool)> {
        if self.at_end() {
            return Ok((State::WrapperClose, false));
        }
        let byte = self.remaining()[0];
        if matches!(byte, b' ' | b'\t' | b'\n' | b'\r') {
            self.pos += 1;
            return Ok((State::WrapperClose, true));
        }
        match self.plain_status_at(0, "</tool_call>") {
            Match3::Full => {
                self.pos += "</tool_call>".len();
                self.finish_named_call(out)?;
                Ok((
                    State::Content {
                        strip_newlines: false,
                    },
                    true,
                ))
            }
            Match3::Partial => Ok((State::WrapperClose, false)),
            Match3::None => {
                self.finish_named_call(out)?;
                Ok((
                    State::Content {
                        strip_newlines: false,
                    },
                    true,
                ))
            }
        }
    }

    fn finish(self, cause: Termination) -> Result<Vec<Parsed>> {
        let mut out = Vec::new();
        if matches!(cause, Termination::Cancelled | Termination::ExecutionError) {
            return Ok(out);
        }
        match &self.state {
            State::Content { strip_newlines } => {
                let mut start = self.pos;
                if *strip_newlines {
                    while start < self.buf.len() && self.buf.as_bytes()[start] == b'\n' {
                        start += 1;
                    }
                }
                if start < self.buf.len() {
                    let text = self.buf[start..].to_owned();
                    let abs = self.base + start;
                    out.push(Parsed {
                        event: Event::Content(text),
                        span: Some(abs..self.base + self.buf.len()),
                    });
                }
            }
            State::Reasoning { strip_newlines } => {
                let mut start = self.pos;
                if *strip_newlines {
                    while start < self.buf.len() && self.buf.as_bytes()[start] == b'\n' {
                        start += 1;
                    }
                }
                if start < self.buf.len() {
                    let text = self.buf[start..].to_owned();
                    out.push(Parsed {
                        event: Event::Reasoning(text),
                        span: None,
                    });
                }
            }
            State::BlockOpenPending { reasoning, .. } => {
                if self.pos < self.buf.len() {
                    let text = self.buf[self.pos..].to_owned();
                    if *reasoning {
                        out.push(Parsed {
                            event: Event::Reasoning(text),
                            span: None,
                        });
                    } else {
                        let start = self.base + self.pos;
                        let end = self.base + self.buf.len();
                        out.push(Parsed {
                            event: Event::Content(text),
                            span: Some(start..end),
                        });
                    }
                }
            }
            _ => {}
        }
        if cause == Termination::Eos && self.call.is_some() {
            return Err("incomplete DeepSeek tool call at end of response".into());
        }
        Ok(out)
    }
}

fn infer_value_json(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    let lower = trimmed.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "nan" | "+nan" | "-nan" | "inf" | "+inf" | "-inf" | "infinity" | "+infinity" | "-infinity"
    ) {
        return Err("non-finite DeepSeek tool argument value".into());
    }
    match serde_json::from_str::<Value>(trimmed) {
        Ok(value) => Ok(serde_json::to_string(&value).expect("serializing JSON cannot fail")),
        Err(error) => {
            if trimmed.parse::<f64>().is_ok_and(|value| !value.is_finite()) {
                return Err("non-finite DeepSeek tool argument value".into());
            }
            let message = error.to_string();
            if message.contains("out of range") {
                return Err("non-finite DeepSeek tool argument value".into());
            }
            Ok(serde_json::to_string(raw).expect("serializing a string cannot fail"))
        }
    }
}

pub struct DsmlOutput<const SPACED: bool> {
    consumed: usize,
    reasoning_open: bool,
    spans: Vec<Option<Range<usize>>>,
    parser: Option<Parser>,
    structured: bool,
    verbatim: bool,
    special_tokens: Vec<(u32, String)>,
    last_token: Option<u32>,
    offset: usize,
}

impl<const SPACED: bool> DsmlOutput<SPACED> {
    fn apply_parsed(&mut self, parsed: Vec<Parsed>, events: &mut Vec<Event>) {
        for parsed in parsed {
            if matches!(parsed.event, Event::Content(_)) {
                self.spans.push(parsed.span);
            }
            if self.reasoning_open && !matches!(parsed.event, Event::Reasoning(_)) {
                self.reasoning_open = false;
            }
            events.push(parsed.event);
        }
        if let Some(parser) = &self.parser {
            self.consumed = parser.consumed();
        }
    }

    fn feed(&mut self, text: &str, kind: ChunkKind, events: &mut Vec<Event>) -> Result<()> {
        let parsed = self
            .parser
            .as_mut()
            .ok_or("output presentation is finished")?
            .feed(text, kind)?;
        if self.structured
            && !self.verbatim
            && parsed
                .iter()
                .any(|parsed| matches!(&parsed.event, Event::Content(text) if !text.trim().is_empty()))
        {
            self.verbatim = true;
        }
        self.apply_parsed(parsed, events);
        Ok(())
    }

    fn present(&mut self, text: &str, kind: ChunkKind, events: &mut Vec<Event>) -> Result<()> {
        let mut rest = text;
        while self.structured
            && !self.verbatim
            && !rest.is_empty()
            && kind != ChunkKind::SpecialToken
        {
            let length = rest.chars().next().unwrap().len_utf8();
            self.feed(&rest[..length], kind, events)?;
            self.offset += length;
            rest = &rest[length..];
        }
        if !rest.is_empty() {
            if self.verbatim {
                let start = self.offset;
                self.offset += rest.len();
                self.consumed = self.offset;
                self.spans.push(Some(start..self.offset));
                events.push(Event::Content(rest.to_owned()));
            } else {
                self.feed(rest, kind, events)?;
                self.offset += rest.len();
            }
        }
        Ok(())
    }

    pub fn reasoning_open(&self) -> bool {
        self.reasoning_open
    }

    pub fn with_special_tokens(mut self, tokens: Vec<(u32, String)>) -> Self {
        self.special_tokens = tokens;
        self
    }
}

impl<const SPACED: bool> ModelOutput for DsmlOutput<SPACED> {
    type Config = OutputConfig;

    fn new(config: OutputConfig) -> Self {
        let strict_tools: HashSet<String> = config
            .tools
            .iter()
            .filter_map(|tool| {
                let f = tool.get("function")?;
                (f["strict"].as_bool() == Some(true))
                    .then(|| f["name"].as_str())
                    .flatten()
                    .map(str::to_owned)
            })
            .collect();
        Self {
            consumed: 0,
            reasoning_open: config.start == OutputStart::Reasoning,
            spans: vec![],
            parser: Some(Parser::new(
                config.start,
                strict_tools,
                !config.tools.is_empty(),
            )),
            structured: config.structured,
            verbatim: false,
            special_tokens: Vec::new(),
            last_token: None,
            offset: 0,
        }
    }

    fn grammar_envelope(config: &Self::Config) -> Option<crate::grammar::OutputEnvelope> {
        Some(crate::grammar::OutputEnvelope {
            recipient: None,
            reasoning_end: (config.start == OutputStart::Reasoning).then_some("</think>".into()),
            tool: (!config.tools.is_empty()).then_some(if SPACED {
                ("<｜DSML｜ calls>".into(), "</｜DSML｜ calls>".into())
            } else {
                ("<｜DSML｜tool_calls>".into(), "</｜DSML｜tool_calls>".into())
            }),
            function: None,
            tool_ends_reasoning: false,
            response: None,
            message_close: None,
            tool_body_start: config.start == OutputStart::ToolBody,
        })
    }

    fn content_spans(&self) -> Vec<Option<Range<usize>>> {
        self.spans.clone()
    }
    fn consumed_bytes(&self) -> usize {
        self.consumed
    }
    fn push(&mut self, input: Input<'_>) -> Result<Vec<Event>> {
        self.spans.clear();
        if self.parser.is_none() {
            return Err("output presentation is finished".into());
        }
        let text = match input {
            Input::Token(token) => {
                self.last_token = Some(token);
                return Ok(vec![]);
            }
            Input::Text(text) => text,
        };
        let special = self.last_token.take().and_then(|token| {
            self.special_tokens
                .iter()
                .find(|(id, _)| *id == token)
                .map(|(_, text)| text.clone())
        });
        let plain_kind = if self.special_tokens.is_empty() {
            ChunkKind::Text
        } else {
            ChunkKind::PlainTokens
        };
        let mut events = Vec::new();
        if let Some(marker) = special {
            if !text.ends_with(&marker) {
                return Err("DeepSeek control token does not match decoded text".into());
            }
            let end = text.len() - marker.len();
            self.present(&text[..end], plain_kind, &mut events)?;
            let quoted = self
                .parser
                .as_ref()
                .is_some_and(Parser::has_quoted_literal);
            let kind = if marker == "｜DSML｜" && quoted {
                ChunkKind::PlainTokens
            } else {
                ChunkKind::SpecialToken
            };
            self.present(&text[end..], kind, &mut events)?;
        } else {
            self.present(text, plain_kind, &mut events)?;
        }
        Ok(events)
    }

    fn finish(&mut self, cause: Termination) -> Result<Vec<Event>> {
        self.spans.clear();
        let parser = self
            .parser
            .take()
            .ok_or("output presentation is finished")?;
        if matches!(cause, Termination::Cancelled | Termination::ExecutionError) {
            return Ok(vec![]);
        }
        let mut events = Vec::new();
        if !self.verbatim {
            let parsed = parser.finish(cause)?;
            for parsed in parsed {
                if matches!(parsed.event, Event::Content(_)) {
                    self.spans.push(parsed.span);
                }
                if self.reasoning_open && !matches!(parsed.event, Event::Reasoning(_)) {
                    self.reasoning_open = false;
                }
                events.push(parsed.event);
            }
        }
        self.consumed = self.offset;
        Ok(events)
    }
}

fn validate_arguments(arguments: &str) -> Result<()> {
    struct Arguments;
    impl<'de> Visitor<'de> for Arguments {
        type Value = ();
        fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
            formatter.write_str("a tool argument object with nonempty, unique keys")
        }
        fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> std::result::Result<(), M::Error> {
            let mut keys = HashSet::new();
            while let Some(key) = map.next_key::<String>()? {
                if key.is_empty() || !keys.insert(key) {
                    return Err(serde::de::Error::custom(
                        "tool argument names must be nonempty and unique",
                    ));
                }
                map.next_value::<Value>()?;
            }
            Ok(())
        }
    }
    let mut decoder = serde_json::Deserializer::from_str(arguments);
    decoder
        .deserialize_map(Arguments)
        .map_err(|error| format!("invalid DeepSeek tool arguments: {error}"))?;
    decoder
        .end()
        .map_err(|error| format!("invalid DeepSeek tool arguments: {error}"))?;
    Ok(())
}

#[cfg(test)]
mod deepseek41_syntax_tests {
    use super::*;
    use crate::output::tagged::OutputConfig;
    type DeepSeekOutput = DsmlOutput<true>;
    use crate::output::{Input, ModelOutput, Termination};
    use crate::server::output::Accumulator;
    use serde_json::json;

    #[test]
    fn every_utf8_split_preserves_multiple_calls_and_typed_values() {
        let text = "thought</think><｜DSML｜ calls>\n<｜DSML｜ invoke name=\"lookup\">\n<｜DSML｜ parameter name=\"city\" string=\"true\">東京</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"lookup\"><｜DSML｜ parameter name=\"n\" string=\"false\">3</｜DSML｜ parameter></｜DSML｜ invoke>\n</｜DSML｜ calls>";
        for split in text.char_indices().map(|(offset, _)| offset) {
            let mut parser = DeepSeekOutput::new(OutputConfig {
                structured: false,
                start: crate::output::tagged::OutputStart::Reasoning,
                tools: vec![json!({"type":"function", "function":{"name":"lookup"}})],
            });
            let mut output = Accumulator::new("request".into());
            output
                .apply(parser.push(Input::Text(&text[..split])).unwrap())
                .unwrap();
            output
                .apply(parser.push(Input::Text(&text[split..])).unwrap())
                .unwrap();
            output
                .apply(parser.finish(Termination::Eos).unwrap())
                .unwrap();
            output.finish().unwrap();
            let message = output.message();
            assert_eq!(message["reasoning_content"], "thought");
            assert_eq!(message["tool_calls"].as_array().unwrap().len(), 2);
            assert_eq!(
                message["tool_calls"][0]["function"]["arguments"],
                "{\"city\": \"東京\"}"
            );
            assert_eq!(
                message["tool_calls"][1]["function"]["arguments"],
                "{\"n\": 3}"
            );
        }
    }
}

#[cfg(test)]
mod deepseek4_syntax_tests {
    use super::*;
    use crate::output::tagged::OutputConfig;
    type DeepSeekOutput = DsmlOutput<false>;
    use crate::output::{Input, ModelOutput, Termination};
    use crate::server::output::Accumulator;
    use serde_json::json;

    #[test]
    fn every_utf8_split_preserves_multiple_calls_and_typed_values() {
        let text = "thought</think><｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"lookup\">\n<｜DSML｜parameter name=\"city\" string=\"true\">東京</｜DSML｜parameter>\n</｜DSML｜invoke>\n<｜DSML｜invoke name=\"lookup\"><｜DSML｜parameter name=\"n\" string=\"false\">3</｜DSML｜parameter></｜DSML｜invoke>\n</｜DSML｜tool_calls>";
        for split in text.char_indices().map(|(offset, _)| offset) {
            let mut parser = DeepSeekOutput::new(OutputConfig {
                structured: false,
                start: crate::output::tagged::OutputStart::Reasoning,
                tools: vec![json!({"type":"function", "function":{"name":"lookup"}})],
            });
            let mut output = Accumulator::new("request".into());
            output
                .apply(parser.push(Input::Text(&text[..split])).unwrap())
                .unwrap();
            output
                .apply(parser.push(Input::Text(&text[split..])).unwrap())
                .unwrap();
            output
                .apply(parser.finish(Termination::Eos).unwrap())
                .unwrap();
            output.finish().unwrap();
            let message = output.message();
            assert_eq!(message["reasoning_content"], "thought");
            assert_eq!(message["tool_calls"].as_array().unwrap().len(), 2);
            assert_eq!(
                message["tool_calls"][0]["function"]["arguments"],
                "{\"city\": \"東京\"}"
            );
            assert_eq!(
                message["tool_calls"][1]["function"]["arguments"],
                "{\"n\": 3}"
            );
        }
    }
}

#[cfg(test)]
mod reasoning_close_tests {
    use super::*;
    use crate::output::tagged::OutputConfig;
    use crate::output::{Input, ModelOutput, Termination};
    use crate::server::output::Accumulator;

    /// The reported shape: reasoning, its close delimiter token, a short answer, a
    /// second close delimiter token, and the rest of the answer. The DeepSeek
    /// parser skips a thinking-end token outside reasoning, so no close delimiter
    /// reaches content. A plain-text spelling is plain tokens and stays content.
    fn check<const SPACED: bool>(feed: usize, spelled: bool) {
        let close = (128822, "</think>".to_owned());
        let mut parser = DsmlOutput::<SPACED>::new(OutputConfig {
            structured: false,
            start: OutputStart::Reasoning,
            tools: vec![],
        })
        .with_special_tokens(vec![(128821, "<think>".to_owned()), close.clone()]);
        let mut output = Accumulator::new("close".into());
        let second = if spelled { None } else { Some(close.0) };
        let pieces = [
            (None, "Reason."),
            (Some(close.0), close.1.as_str()),
            (None, "Answer."),
            (second, close.1.as_str()),
            (None, "More."),
        ];
        for (token, text) in pieces {
            if let Some(token) = token {
                output
                    .apply(parser.push(Input::Token(token)).unwrap())
                    .unwrap();
                output
                    .apply(parser.push(Input::Text(text)).unwrap())
                    .unwrap();
            } else if feed == 0 {
                output
                    .apply(parser.push(Input::Text(text)).unwrap())
                    .unwrap();
            } else {
                for character in text.chars() {
                    output
                        .apply(parser.push(Input::Text(&character.to_string())).unwrap())
                        .unwrap();
                }
            }
        }
        output
            .apply(parser.finish(Termination::Eos).unwrap())
            .unwrap();
        output.finish().unwrap();
        let message = output.message();
        assert_eq!(message["reasoning_content"], "Reason.");
        assert_eq!(
            message["content"],
            if spelled { "Answer.</think>More." } else { "Answer.More." }
        );
    }

    #[test]
    fn compact_close_delimiter_tokens_after_reasoning_never_become_content() {
        for feed in 0..2 {
            check::<false>(feed, false);
            check::<false>(feed, true);
        }
    }

    #[test]
    fn spaced_close_delimiter_tokens_after_reasoning_never_become_content() {
        for feed in 0..2 {
            check::<true>(feed, false);
            check::<true>(feed, true);
        }
    }
}

#[cfg(test)]
mod prefixed_tool_tests {
    use super::*;
    use crate::output::tagged::{OutputConfig, OutputStart};
    use crate::output::{Input, ModelOutput, Termination};
    use crate::server::output::Accumulator;
    use serde_json::json;

    fn check<const SPACED: bool>() {
        let separator = if SPACED { " " } else { "" };
        let close = if SPACED {
            "</｜DSML｜ calls>"
        } else {
            "</｜DSML｜tool_calls>"
        };
        let text = format!(
            "\n<｜DSML｜{separator}invoke name=\"lookup\"><｜DSML｜{separator}parameter name=\"city\" string=\"true\">東京</｜DSML｜{separator}parameter></｜DSML｜{separator}invoke>{close}"
        );
        for split in text
            .char_indices()
            .map(|(offset, _)| offset)
            .chain([text.len()])
        {
            let mut parser = DsmlOutput::<SPACED>::new(OutputConfig {
                structured: true,
                start: OutputStart::ToolBody,
                tools: vec![json!({"type":"function", "function":{"name":"lookup"}})],
            });
            let mut output = Accumulator::new("request".into());
            output
                .apply(parser.push(Input::Text(&text[..split])).unwrap())
                .unwrap();
            output
                .apply(parser.push(Input::Text(&text[split..])).unwrap())
                .unwrap();
            output
                .apply(parser.finish(Termination::Eos).unwrap())
                .unwrap();
            output.finish().unwrap();
            let message = output.message();
            assert_eq!(message["tool_calls"][0]["function"]["name"], "lookup");
            assert_eq!(
                message["tool_calls"][0]["function"]["arguments"],
                "{\"city\": \"東京\"}"
            );
            assert!(message.get("reasoning_content").is_none_or(Value::is_null));
        }
    }

    #[test]
    fn compact_tool_body_accepts_every_utf8_split() {
        check::<false>();
    }

    #[test]
    fn spaced_tool_body_accepts_every_utf8_split() {
        check::<true>();
    }
}

#[cfg(test)]
mod retained_literal_tests {
    use super::*;
    use crate::output::tagged::{OutputConfig, OutputStart};
    use crate::output::{Input, ModelOutput, Termination};
    use crate::server::output::Accumulator;
    use serde_json::json;

    /// One call whose `string="false"` values are, in order, `values`, between two
    /// `string="true"` parameters. The output is fed in two pieces split at every
    /// character boundary, and then one character at a time.
    fn arguments<const SPACED: bool>(values: &[&str]) -> Result<Vec<Value>> {
        let separator = if SPACED { " " } else { "" };
        let calls = if SPACED { "calls" } else { "tool_calls" };
        let mut text = format!(
            "thought</think><｜DSML｜{separator}{calls}>\n<｜DSML｜{separator}invoke name=\"run\">\n<｜DSML｜{separator}parameter name=\"label\" string=\"true\">a \"b\" \\.</｜DSML｜{separator}parameter>\n"
        );
        for (index, value) in values.iter().enumerate() {
            text.push_str(&format!(
                "<｜DSML｜{separator}parameter name=\"v{index}\" string=\"false\">{value}</｜DSML｜{separator}parameter>\n"
            ));
        }
        text.push_str(&format!(
            "<｜DSML｜{separator}parameter name=\"tail\" string=\"true\">[\"kept\\.\"</｜DSML｜{separator}parameter>\n</｜DSML｜{separator}invoke>\n</｜DSML｜{separator}{calls}>"
        ));
        let characters: Vec<_> = text
            .char_indices()
            .map(|(offset, character)| &text[offset..offset + character.len_utf8()])
            .collect();
        let mut feeds: Vec<Vec<&str>> = text
            .char_indices()
            .map(|(offset, _)| vec![&text[..offset], &text[offset..]])
            .collect();
        feeds.push(characters);
        let mut results = Vec::new();
        for feed in feeds {
            let mut parser = DsmlOutput::<SPACED>::new(OutputConfig {
                structured: false,
                start: OutputStart::Reasoning,
                tools: vec![json!({"type":"function", "function":{"name":"run"}})],
            });
            let mut output = Accumulator::new("request".into());
            for piece in feed {
                output.apply(parser.push(Input::Text(piece))?)?;
            }
            output.apply(parser.finish(Termination::Eos)?)?;
            output.finish()?;
            let message = output.message();
            assert_eq!(message["tool_calls"].as_array().unwrap().len(), 1);
            let text = message["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap();
            results.push(serde_json::from_str(text).expect("arguments are a JSON object"));
        }
        results.dedup();
        assert_eq!(results.len(), 1, "every feed parses alike");
        Ok(results)
    }

    fn check<const SPACED: bool>() {
        // Shell text written as JSON by hand: an invalid escape, an unescaped
        // quote, an unterminated string, trailing text, and an empty value.
        let invalid = [
            r#"["grep -E '[0-9]+\.[0-9]+' a.log"]"#,
            r#"{"command": "sed 's/"old"/new/g'"}"#,
            r#""echo unterminated"#,
            "3 apples",
            "",
        ];
        let parsed = arguments::<SPACED>(&invalid).unwrap();
        assert_eq!(parsed[0]["label"], "a \"b\" \\.");
        for (index, raw) in invalid.iter().enumerate() {
            assert_eq!(parsed[0][format!("v{index}")], json!(raw));
        }
        // A string parameter after a retained value is escaped as before.
        assert_eq!(parsed[0]["tail"], "[\"kept\\.\"");
        // Valid JSON values keep their type, also between and after retained ones.
        let mixed = ["[1, \"a\\\\.b\"]", "nope", " {\"k\": null} ", "true"];
        let parsed = arguments::<SPACED>(&mixed).unwrap();
        assert_eq!(
            parsed[0],
            json!({"label": "a \"b\" \\.", "v0": [1, "a\\.b"], "v1": "nope", "v2": {"k": null}, "v3": true, "tail": "[\"kept\\.\""})
        );
    }

    #[test]
    fn compact_invalid_json_values_are_retained_as_strings() {
        check::<false>();
    }

    #[test]
    fn spaced_invalid_json_values_are_retained_as_strings() {
        check::<true>();
    }
}

#[cfg(test)]
mod streaming_tests {
    use super::*;
    use crate::output::tagged::{OutputConfig, OutputStart};
    use crate::output::{Input, ModelOutput, Termination};
    use crate::server::output::Accumulator;
    use serde_json::json;

    fn config() -> OutputConfig {
        OutputConfig {
            structured: false,
            start: OutputStart::Reasoning,
            tools: vec![json!({"type":"function", "function":{"name":"write"}})],
        }
    }

    fn envelope(parameters: &str) -> String {
        format!("thought</think><｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"write\">\n{parameters}</｜DSML｜invoke>\n</｜DSML｜tool_calls>")
    }

    fn string_parameter(name: &str, value: &str) -> String {
        format!(
            "<｜DSML｜parameter name=\"{name}\" string=\"true\">{value}</｜DSML｜parameter>\n"
        )
    }

    fn arguments(events: &[Event]) -> String {
        events
            .iter()
            .filter_map(|event| match event {
                Event::ToolArguments { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect()
    }

    fn finish_arguments(parser: &mut DsmlOutput<false>, output: &mut Accumulator) {
        output
            .apply(parser.finish(Termination::Eos).unwrap())
            .unwrap();
        output.finish().unwrap();
    }

    #[test]
    fn a_call_opens_and_publishes_arguments_before_its_envelope_closes() {
        let content = "x".repeat(64);
        let text = envelope(&format!(
            "{}{}",
            string_parameter("path", "a.txt"),
            string_parameter("content", &content)
        ));
        let expected = format!("{{\"path\": \"a.txt\", \"content\": \"{content}\"}}");
        let envelope_close = text.find("</｜DSML｜invoke>").unwrap();
        let mut parser = DsmlOutput::<false>::new(config());
        let mut output = Accumulator::new("stream".into());
        let mut published = String::new();
        let mut began = false;
        let mut ended = false;
        for (at, character) in text.char_indices() {
            let before_close = at < envelope_close;
            for event in parser.push(Input::Text(&character.to_string())).unwrap() {
                if before_close {
                    assert!(
                        !matches!(event, Event::ToolEnd { .. }),
                        "the call ended before its envelope closed"
                    );
                    match &event {
                        Event::ToolBegin { index, name, .. } => {
                            assert_eq!((*index, name.as_str()), (0, "write"));
                            assert!(published.is_empty(), "arguments preceded the call header");
                            began = true;
                        }
                        Event::ToolArguments { text, .. } => published.push_str(text),
                        _ => {}
                    }
                } else if matches!(event, Event::ToolEnd { .. }) {
                    ended = true;
                }
                output.apply(vec![event]).unwrap();
            }
        }
        assert!(began, "the call was announced only when its envelope closed");
        assert!(
            expected.starts_with(&published),
            "published fragments are not a prefix of the arguments: {published}"
        );
        assert!(ended, "the completed call never ended");
        finish_arguments(&mut parser, &mut output);
        let stored = output.message()["tool_calls"][0]["function"]["arguments"]
            .as_str()
            .unwrap()
            .to_owned();
        assert_eq!(stored, expected);
    }

    #[test]
    fn published_fragments_reconstruct_the_stored_arguments_at_every_split() {
        let content = "é".repeat(24);
        let text = envelope(&format!(
            "{}{}{}",
            string_parameter("path", "a.txt"),
            string_parameter("content", &content),
            "<｜DSML｜parameter name=\"count\" string=\"false\">42</｜DSML｜parameter>\n"
        ));
        let expected = format!("{{\"path\": \"a.txt\", \"content\": \"{content}\", \"count\": 42}}");
        let invoke_close = text.find("</｜DSML｜invoke>").unwrap();
        for split in text
            .char_indices()
            .map(|(at, _)| at)
            .chain([text.len(), invoke_close])
        {
            let mut parser = DsmlOutput::<false>::new(config());
            let mut output = Accumulator::new("split".into());
            let mut events = parser.push(Input::Text(&text[..split])).unwrap();
            events.extend(parser.push(Input::Text(&text[split..])).unwrap());
            let fragments = arguments(&events);
            let begins = events
                .iter()
                .filter(|event| matches!(event, Event::ToolBegin { .. }))
                .count();
            let ends = events
                .iter()
                .filter(|event| matches!(event, Event::ToolEnd { .. }))
                .count();
            output.apply(events).unwrap();
            finish_arguments(&mut parser, &mut output);
            let stored = output.message()["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap()
                .to_owned();
            assert_eq!((begins, ends), (1, 1), "split {split}");
            assert_eq!(fragments, expected, "split {split}");
            assert_eq!(stored, expected, "split {split}");
        }
        // A push that stops before the invoke close already published a prefix.
        let mut parser = DsmlOutput::<false>::new(config());
        let published = arguments(&parser.push(Input::Text(&text[..invoke_close])).unwrap());
        assert!(!published.is_empty(), "nothing was published before the envelope closed");
        assert!(expected.starts_with(&published), "{published}");
    }

    #[test]
    fn a_rewritten_literal_value_publishes_only_its_final_text() {
        let text = envelope(&format!(
            "{}{}{}",
            string_parameter("label", "a \"b\""),
            "<｜DSML｜parameter name=\"v\" string=\"false\">3 apples</｜DSML｜parameter>\n",
            string_parameter("tail", "x")
        ));
        let tail = text.find("<｜DSML｜parameter name=\"tail\"").unwrap();
        let cut = tail + text[tail..].find('>').unwrap() + 1;
        let mut parser = DsmlOutput::<false>::new(config());
        let mut events = parser.push(Input::Text(&text[..cut])).unwrap();
        let published = arguments(&events);
        assert!(
            published.contains("\"v\": \"3 apples\""),
            "the retained value was not published when the next parameter opened: {published}"
        );
        assert!(!published.contains("\"v\": 3 apples"), "{published}");
        assert!(!events.iter().any(|event| matches!(event, Event::ToolEnd { .. })));
        events.extend(parser.push(Input::Text(&text[cut..])).unwrap());
        assert_eq!(
            serde_json::from_str::<Value>(&arguments(&events)).unwrap(),
            json!({"label": "a \"b\"", "v": "3 apples", "tail": "x"})
        );
    }

    #[test]
    fn a_truncated_announced_call_is_omitted_from_the_stored_message() {
        for (parameters, cut_at, publishes) in [
            (
                string_parameter("content", &"x".repeat(32)),
                "</｜DSML｜parameter>",
                true,
            ),
            (String::new(), ">\n</｜DSML｜invoke>", false),
        ] {
            let text = envelope(&parameters);
            let cut = text.find(cut_at).unwrap();
            for cause in [
                Termination::OutputLimit,
                Termination::UserStop,
                Termination::ExecutionError,
            ] {
                let mut parser = DsmlOutput::<false>::new(config());
                let mut output = Accumulator::new("truncated".into());
                let events = parser.push(Input::Text(&text[..cut])).unwrap();
                assert!(
                    events.iter().any(|event| matches!(event, Event::ToolBegin { index: 0, name, .. } if name == "write")),
                    "the call name was never announced"
                );
                assert_eq!(!arguments(&events).is_empty(), publishes, "{cut_at}");
                assert!(
                    !events
                        .iter()
                        .any(|event| matches!(event, Event::ToolEnd { .. }))
                );
                output.apply(events).unwrap();
                output.apply(parser.finish(cause).unwrap()).unwrap();
                output.discard_unfinished_call();
                output.finish().unwrap();
                assert!(output.message().get("tool_calls").is_none(), "{cause:?}");
            }
        }
    }

    #[test]
    fn dsml_truncated_second_call_keeps_the_completed_first_call() {
        let text = "thought</think><｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"write\"><｜DSML｜parameter name=\"path\" string=\"true\">a.txt</｜DSML｜parameter></｜DSML｜invoke>\n<｜DSML｜invoke name=\"write\"><｜DSML｜parameter name=\"path\" string=\"true\">b";
        for cause in [
            Termination::OutputLimit,
            Termination::UserStop,
            Termination::ExecutionError,
        ] {
            let mut parser = DsmlOutput::<false>::new(config());
            let mut output = Accumulator::new("two_calls".into());
            output.apply(parser.push(Input::Text(text)).unwrap()).unwrap();
            output
                .apply(parser.finish(cause).unwrap())
                .unwrap();
            output.discard_unfinished_call();
            output.finish().unwrap();
            let message = output.message();
            assert_eq!(message["reasoning_content"], "thought", "{cause:?}");
            let calls = message["tool_calls"].as_array().unwrap();
            assert_eq!(calls.len(), 1, "{cause:?}");
            assert_eq!(calls[0]["function"]["arguments"], "{\"path\": \"a.txt\"}");
        }
    }
}

#[cfg(test)]
mod rejection_tests {
    use super::*;
    use crate::output::tagged::{OutputConfig, OutputStart};
    use crate::output::{Input, ModelOutput, Termination};
    use serde_json::json;

    fn parser() -> DsmlOutput<false> {
        DsmlOutput::new(OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools: vec![json!({"type":"function", "function":{"name":"write"}})],
        })
    }

    #[test]
    fn end_of_sequence_inside_an_announced_call_is_an_error() {
        let mut parser = parser();
        let events = parser.push(Input::Text(
            "<｜DSML｜tool_calls><｜DSML｜invoke name=\"write\"><｜DSML｜parameter name=\"q\" string=\"true\">par",
        )).unwrap();
        assert!(events.iter().any(|event| matches!(event, Event::ToolBegin { .. })));
        assert!(events.iter().any(|event| matches!(event, Event::ToolArguments { .. })));
        assert!(parser.finish(Termination::Eos).is_err());
    }

    #[test]
    fn a_rejected_argument_object_fails_after_its_fragments_are_published() {
        let text = "<｜DSML｜tool_calls><｜DSML｜invoke name=\"write\"><｜DSML｜parameter name=\"q\" string=\"true\">a</｜DSML｜parameter><｜DSML｜parameter name=\"q\" string=\"true\">b</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>";
        let first_value = text.find("</｜DSML｜parameter>").unwrap() + "</｜DSML｜parameter>".len();
        let mut parser = parser();
        let events = parser.push(Input::Text(&text[..first_value])).unwrap();
        assert!(
            events
                .iter()
                .any(|event| matches!(event, Event::ToolBegin { index: 0, name, .. } if name == "write")),
            "the call name was never announced"
        );
        assert!(
            events.iter().any(|event| matches!(event, Event::ToolArguments { text, .. } if !text.is_empty())),
            "no argument fragment was published before the rejection"
        );
        let err = parser.push(Input::Text(&text[first_value..])).unwrap_err();
        assert!(err.to_string().contains("unique"), "{err}");
    }
}
