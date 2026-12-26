/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use crate::{
    AdmissionError, Error, Result,
    server::{ReasoningEndMarker, ReasoningEndMarkerKind},
};

pub(super) struct TokenStops {
    sequences: Vec<Vec<u32>>,
    held: Vec<u32>,
    held_billable: Vec<bool>,
}
impl TokenStops {
    pub fn new(sequences: Vec<Vec<u32>>, vocabulary: usize) -> Result<Self> {
        if sequences.len() > 16
            || sequences.iter().any(|sequence| {
                sequence.is_empty()
                    || sequence.len() > 64
                    || sequence.iter().any(|token| *token as usize >= vocabulary)
            })
        {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "token stops allow at most sixteen nonempty sequences of at most 64 vocabulary IDs",
            ));
        }
        Ok(Self {
            sequences,
            held: Vec::with_capacity(64),
            held_billable: Vec::with_capacity(64),
        })
    }
    pub fn push(&mut self, token: u32) -> (Vec<u32>, bool) {
        let (visible, matched, _) = self.push_billable(token, true);
        (visible, matched)
    }
    pub fn push_billable(&mut self, token: u32, billable: bool) -> (Vec<u32>, bool, usize) {
        self.held.push(token);
        self.held_billable.push(billable);
        if let Some(length) = self
            .sequences
            .iter()
            .filter(|sequence| self.held.ends_with(sequence))
            .map(Vec::len)
            .max()
        {
            let visible_len = self.held.len() - length;
            let visible = self.held.drain(..visible_len).collect();
            let accepted_billable = self
                .held_billable
                .drain(..visible_len)
                .filter(|&billable| billable)
                .count();
            self.held.clear();
            self.held_billable.clear();
            return (visible, true, accepted_billable);
        }
        let retain = self
            .sequences
            .iter()
            .flat_map(|sequence| {
                (1..sequence.len())
                    .rev()
                    .filter(|length| self.held.ends_with(&sequence[..*length]))
                    .take(1)
            })
            .max()
            .unwrap_or(0);
        let visible_len = self.held.len() - retain;
        let visible = self.held.drain(..visible_len).collect();
        let accepted_billable = self
            .held_billable
            .drain(..visible_len)
            .filter(|&billable| billable)
            .count();
        (visible, false, accepted_billable)
    }
    pub fn finish(&mut self) -> Vec<u32> {
        self.finish_billable().0
    }
    pub fn finish_billable(&mut self) -> (Vec<u32>, usize) {
        let visible = std::mem::take(&mut self.held);
        let accepted_billable = self
            .held_billable
            .drain(..)
            .filter(|&billable| billable)
            .count();
        (visible, accepted_billable)
    }
}

pub(super) fn validate_strings(strings: &[String], token_stops: bool) -> Result<()> {
    if strings.len() > 4
        || strings.iter().any(String::is_empty)
        || strings.iter().map(String::len).sum::<usize>() > 4096
    {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "stop allows at most four nonempty strings totaling at most 4096 UTF-8 bytes",
        ));
    }
    if !strings.is_empty() && token_stops {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "stop cannot be combined with stop_token_ids or stop_token_sequences",
        ));
    }
    Ok(())
}

struct StringStops {
    strings: Vec<String>,
    held: String,
    matched: Option<String>,
}
impl StringStops {
    fn new(strings: Vec<String>) -> Result<Self> {
        validate_strings(&strings, false)?;
        Ok(Self {
            strings,
            held: String::new(),
            matched: None,
        })
    }
    fn push(&mut self, text: &str) -> (String, bool) {
        if self.matched.is_some() {
            return (String::new(), true);
        }
        self.held.push_str(text);
        if let Some((_, at, matched)) = self
            .strings
            .iter()
            .enumerate()
            .filter_map(|(i, stop)| self.held.find(stop).map(|at| (at + stop.len(), at, i)))
            .min()
        {
            let visible = self.held[..at].to_owned();
            self.held.clear();
            self.matched = Some(self.strings[matched].clone());
            return (visible, true);
        }
        let retain = self
            .strings
            .iter()
            .flat_map(|stop| {
                stop.char_indices()
                    .skip(1)
                    .map(|(length, _)| length)
                    .filter(|length| self.held.ends_with(&stop[..*length]))
            })
            .max()
            .unwrap_or(0);
        (self.held.drain(..self.held.len() - retain).collect(), false)
    }
    fn finish(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}

#[derive(Clone, Debug)]
struct SpanTokenMeta {
    token: u32,
    start: usize,
    end: usize,
    billable: bool,
    silent: bool,
    emit_piece: bool,
}

struct Span {
    tokens: Vec<SpanTokenMeta>,
    text: String,
    entries: Vec<(usize, super::token_spans::ReturnedLogprob)>,
}

fn append_span(
    text: &mut String,
    tokens: &mut Vec<SpanTokenMeta>,
    entries: &mut Vec<(usize, super::token_spans::ReturnedLogprob)>,
    span: Span,
) {
    let base = text.len();
    for mut token in span.tokens {
        token.start += base;
        token.end += base;
        tokens.push(token);
    }
    for (start, entry) in span.entries {
        entries.push((start + base, entry));
    }
    text.push_str(&span.text);
}

fn split_span(mut span: Span, cut: usize) -> (Span, Span) {
    let cut = cut.min(span.text.len());
    let tail_text = span.text.split_off(cut);
    let mut prefix_tokens = Vec::new();
    let mut tail_tokens = Vec::new();
    for mut token in span.tokens.drain(..) {
        if token.end <= cut {
            prefix_tokens.push(token);
        } else if token.start < cut {
            // A token straddling a reasoning boundary (e.g. `</think>`) already
            // publishes its prefix slice, so bill it once in `prefix_tokens` and
            // keep its residual post-cut slice in `tail_tokens` with
            // `billable: false, emit_piece: false` so post-reasoning stop
            // trimming yields exact 1x billing without leaking a clipped control.
            prefix_tokens.push(SpanTokenMeta {
                token: token.token,
                start: token.start,
                end: cut,
                billable: token.billable,
                silent: token.silent,
                emit_piece: false,
            });
            tail_tokens.push(SpanTokenMeta {
                token: token.token,
                start: 0,
                end: token.end.saturating_sub(cut),
                billable: false,
                silent: false,
                emit_piece: false,
            });
        } else {
            token.start -= cut;
            token.end -= cut;
            tail_tokens.push(token);
        }
    }
    let mut prefix_entries = Vec::new();
    let mut tail_entries = Vec::new();
    for (start, entry) in span.entries.drain(..) {
        if start < cut || (start == cut && (entry.silent || tail_text.is_empty())) {
            prefix_entries.push((start, entry));
        } else {
            tail_entries.push((start - cut, entry));
        }
    }
    (
        Span {
            tokens: prefix_tokens,
            text: span.text,
            entries: prefix_entries,
        },
        Span {
            tokens: tail_tokens,
            text: tail_text,
            entries: tail_entries,
        },
    )
}

fn marker_has_control_token(
    held: &std::collections::VecDeque<Span>,
    start: usize,
    end: usize,
    control_token: u32,
) -> bool {
    let mut base = 0usize;
    for span in held {
        let span_end = base + span.text.len();
        if span_end > start && base < end {
            for token in &span.tokens {
                if !token.emit_piece || token.token != control_token {
                    continue;
                }
                let token_start = base + token.start;
                let token_end = base + token.end;
                if token_start <= start && token_end >= end {
                    return true;
                }
                if token.start == token.end && token_start >= start && token_start <= end {
                    return true;
                }
            }
        }
        base = span_end;
    }
    false
}

pub(super) struct TextStops<'a> {
    spans_decoder: super::token_spans::TokenSpans<'a>,
    logprobs_tracked: bool,
    pending_billable: Vec<(bool, bool)>,
    pending_entries: Vec<(usize, super::token_spans::ReturnedLogprob)>,
    stops: StringStops,
    pending_tokens: Vec<SpanTokenMeta>,
    spans: std::collections::VecDeque<Span>,
    visible_bytes: usize,
    reasoning_close: Option<String>,
    reasoning_close_token: Option<u32>,
    reasoning_close_spelling: bool,
    reasoning_end_markers: Vec<ReasoningEndMarker>,
    reasoning_open: bool,
    reasoning_hold: std::collections::VecDeque<Span>,
    reasoning_text: String,
}
impl<'a> TextStops<'a> {
    pub fn matched(&self) -> Option<&str> {
        self.stops.matched.as_deref()
    }
    pub fn new(frontend: &'a crate::frontend::Frontend, strings: Vec<String>) -> Result<Self> {
        Ok(Self {
            spans_decoder: super::token_spans::TokenSpans::new(frontend),
            logprobs_tracked: false,
            pending_billable: Vec::new(),
            pending_entries: vec![],
            stops: StringStops::new(strings)?,
            pending_tokens: Vec::new(),
            spans: std::collections::VecDeque::new(),
            visible_bytes: 0,
            reasoning_close: None,
            reasoning_close_token: None,
            reasoning_close_spelling: true,
            reasoning_end_markers: Vec::new(),
            reasoning_open: false,
            reasoning_hold: std::collections::VecDeque::new(),
            reasoning_text: String::new(),
        })
    }
    pub fn with_reasoning(
        mut self,
        close: String,
        open: bool,
        close_token: Option<u32>,
        end_markers: Vec<ReasoningEndMarker>,
        close_spelling: bool,
    ) -> Self {
        self.reasoning_close = Some(close);
        self.reasoning_close_token = close_token;
        self.reasoning_close_spelling = close_spelling;
        self.reasoning_end_markers = end_markers;
        self.reasoning_open = open;
        self
    }
    pub fn track(&mut self, _frontend: &'a crate::frontend::Frontend) {
        self.logprobs_tracked = true;
    }
    pub fn push_logprob(
        &mut self,
        token: u32,
        value: crate::execution::TokenLogprobs,
        silent: bool,
    ) -> Result<(Vec<crate::output::Piece>, bool)> {
        self.push_logprob_billable(token, value, silent, true)
            .map(|(pieces, matched, _)| (pieces, matched))
    }
    pub fn push_logprob_billable(
        &mut self,
        token: u32,
        value: crate::execution::TokenLogprobs,
        silent: bool,
        billable: bool,
    ) -> Result<(Vec<crate::output::Piece>, bool, usize)> {
        if !self.logprobs_tracked {
            return Err("logprob stop decoder was not initialized".into());
        }
        self.push_tracked(token, Some(value), silent, billable, !silent)
    }
    pub fn push_billable(
        &mut self,
        token: u32,
        billable: bool,
    ) -> Result<(Vec<crate::output::Piece>, bool, usize)> {
        self.push_tracked(token, None, false, billable, true)
    }
    #[allow(dead_code)] // Consumed by Commit 2d.2 (server/runtime QoS stop accounting).
    pub fn push_silent_billable(
        &mut self,
        token: u32,
        billable: bool,
    ) -> Result<(Vec<crate::output::Piece>, bool, usize)> {
        self.push_tracked(token, None, true, billable, false)
    }
    fn push_tracked(
        &mut self,
        token: u32,
        value: Option<crate::execution::TokenLogprobs>,
        silent: bool,
        billable: bool,
        emit_piece: bool,
    ) -> Result<(Vec<crate::output::Piece>, bool, usize)> {
        if self.stops.matched.is_some() {
            return Ok((vec![], true, 0));
        }
        let span = if silent {
            self.spans_decoder.silent(token, value)
        } else {
            self.spans_decoder.push(token, value)?
        };
        self.pending_billable.push((billable, emit_piece));
        match span {
            Some(span) => self.accept_span(span, false),
            None => Ok((vec![], false, 0)),
        }
    }
    fn accept_span(
        &mut self,
        span: super::token_spans::Span,
        finish: bool,
    ) -> Result<(Vec<crate::output::Piece>, bool, usize)> {
        if span.tokens.len() != self.pending_billable.len() {
            return Err("decoder token count disagrees with pending stop accounting".into());
        }
        let text_len = span.text.len();
        let mut all_explicit_silent = !span.tokens.is_empty();
        let span_empty = span.text.is_empty();
        let count = span.tokens.len();
        let mut tokens = Vec::with_capacity(count);
        let mut entries = Vec::new();
        for (index, (billable, emit_piece)) in self.pending_billable.drain(..).enumerate() {
            let token = &span.tokens[index];
            all_explicit_silent &= token.silent;
            let start = token.start.min(text_len);
            let end = if token.silent {
                start
            } else {
                span.tokens[index + 1..]
                    .iter()
                    .find(|next| next.start > start)
                    .map_or(text_len, |next| next.start)
                    .min(text_len)
            };
            if let Some(entry) = &token.logprob {
                entries.push((start, entry.clone()));
            }
            tokens.push(SpanTokenMeta {
                token: token.token,
                start,
                end,
                billable,
                silent: token.silent || span_empty,
                emit_piece,
            });
        }
        let internal = Span {
            tokens,
            text: span.text,
            entries,
        };
        if self.reasoning_open
            && self.reasoning_close_token.is_some_and(|close| {
                internal
                    .tokens
                    .iter()
                    .any(|token| token.emit_piece && token.token == close)
            })
        {
            let mut pieces = Vec::new();
            let mut accepted_billable = 0usize;
            // An explicit close token ends reasoning even when an earlier span is
            // held behind a possible implicit opener prefix.
            accepted_billable += self.flush_reasoning_hold(&mut pieces);
            self.reasoning_open = false;
            let cut = internal
                .tokens
                .iter()
                .filter(|token| {
                    token.emit_piece
                        && self
                            .reasoning_close_token
                            .is_some_and(|close| token.token == close)
                })
                .map(|token| token.end)
                .max()
                .unwrap_or(internal.text.len())
                .min(internal.text.len());
            if cut < internal.text.len() {
                let (prefix, tail) = split_span(internal, cut);
                if !prefix.text.is_empty() || !prefix.tokens.is_empty() {
                    accepted_billable += self.push_unscanned_span(prefix, &mut pieces);
                }
                self.pending_tokens.extend(tail.tokens);
                self.pending_entries.extend(tail.entries);
                let (more, matched, more_billable) = self.accept_text(tail.text, finish);
                pieces.extend(more);
                accepted_billable += more_billable;
                return Ok((pieces, matched, accepted_billable));
            }
            self.pending_tokens.extend(internal.tokens);
            self.pending_entries.extend(internal.entries);
            let (more, more_billable) = self.accept_unscanned(internal.text);
            pieces.extend(more);
            accepted_billable += more_billable;
            return Ok((pieces, false, accepted_billable));
        }
        self.pending_tokens.extend(internal.tokens);
        self.pending_entries.extend(internal.entries);
        if !self.reasoning_open && all_explicit_silent && span_empty {
            self.spans.push_back(Span {
                tokens: std::mem::take(&mut self.pending_tokens),
                entries: std::mem::take(&mut self.pending_entries),
                text: String::new(),
            });
        }
        Ok(self.accept_text(internal.text, finish))
    }
    pub fn push(&mut self, token: u32) -> Result<(Vec<crate::output::Piece>, bool)> {
        self.push_billable(token, true)
            .map(|(pieces, matched, _)| (pieces, matched))
    }
    pub fn finish(&mut self, eos: Option<u32>) -> Result<(Vec<crate::output::Piece>, bool)> {
        self.finish_billable(eos)
            .map(|(pieces, matched, _)| (pieces, matched))
    }
    pub fn finish_billable(
        &mut self,
        eos: Option<u32>,
    ) -> Result<(Vec<crate::output::Piece>, bool, usize)> {
        let span = self.spans_decoder.finish()?;
        let (mut pieces, matched, mut accepted_billable) = self.accept_span(span, true)?;
        if !matched {
            pieces.extend(
                self.pending_entries
                    .drain(..)
                    .map(|(_, entry)| crate::output::Piece::Logprob(entry)),
            );
            for token in self.pending_tokens.drain(..) {
                if token.billable {
                    accepted_billable += 1;
                }
                if token.emit_piece {
                    pieces.push(crate::output::Piece::Token(token.token));
                }
            }
            pieces.extend(eos.map(crate::output::Piece::Token));
        }
        Ok((pieces, matched, accepted_billable))
    }
    fn release_spans(&mut self, pieces: &mut Vec<crate::output::Piece>) -> usize {
        use crate::output::Piece;
        let mut accepted_billable = 0usize;
        while self
            .spans
            .front()
            .is_some_and(|span| span.text.len() <= self.visible_bytes)
        {
            let span = self.spans.pop_front().unwrap();
            self.visible_bytes -= span.text.len();
            let emit_span_text = !span.text.is_empty()
                || span.tokens.iter().any(|token| token.emit_piece)
                || !span.entries.is_empty();
            pieces.extend(
                span.entries
                    .into_iter()
                    .map(|(_, entry)| Piece::Logprob(entry)),
            );
            for token in span.tokens {
                if token.billable {
                    accepted_billable += 1;
                }
                if token.emit_piece {
                    pieces.push(Piece::Token(token.token));
                }
            }
            if emit_span_text {
                pieces.push(Piece::Text(span.text));
            }
        }
        accepted_billable
    }
    fn push_unscanned_span(&mut self, span: Span, pieces: &mut Vec<crate::output::Piece>) -> usize {
        let length = span.text.len();
        self.spans.push_back(span);
        self.visible_bytes += length;
        self.release_spans(pieces)
    }
    fn accept_unscanned(&mut self, text: String) -> (Vec<crate::output::Piece>, usize) {
        let mut pieces = Vec::new();
        let accepted = if !text.is_empty()
            || !self.pending_tokens.is_empty()
            || !self.pending_entries.is_empty()
        {
            let span = Span {
                tokens: std::mem::take(&mut self.pending_tokens),
                entries: std::mem::take(&mut self.pending_entries),
                text,
            };
            self.push_unscanned_span(span, &mut pieces)
        } else {
            self.release_spans(&mut pieces)
        };
        (pieces, accepted)
    }
    fn flush_reasoning_hold(&mut self, pieces: &mut Vec<crate::output::Piece>) -> usize {
        self.reasoning_text.clear();
        let mut accepted = 0usize;
        while let Some(span) = self.reasoning_hold.pop_front() {
            accepted += self.push_unscanned_span(span, pieces);
        }
        accepted
    }
    fn accept_text(
        &mut self,
        text: String,
        finish: bool,
    ) -> (Vec<crate::output::Piece>, bool, usize) {
        use crate::output::Piece;
        if self.reasoning_open {
            if self.reasoning_close_token.is_some() && self.reasoning_end_markers.is_empty() {
                // Single-token reasoning delimiters toggle only on that token ID;
                // ordinary text that spells the marker never ends reasoning.
                let (pieces, accepted) = self.accept_unscanned(text);
                return (pieces, false, accepted);
            }
            if self.reasoning_close_token.is_none()
                && !self.reasoning_close_spelling
                && self.reasoning_end_markers.is_empty()
            {
                // PlainTokens presentation requires a special-token thinking-end
                // segment; an ordinary spelling cannot close reasoning.
                let (pieces, accepted) = self.accept_unscanned(text);
                return (pieces, false, accepted);
            }
            if self.reasoning_close.is_none() && self.reasoning_end_markers.is_empty() {
                let (pieces, accepted) = self.accept_unscanned(text);
                return (pieces, false, accepted);
            }
            if !text.is_empty()
                || !self.pending_tokens.is_empty()
                || !self.pending_entries.is_empty()
            {
                self.reasoning_text.push_str(&text);
                self.reasoning_hold.push_back(Span {
                    tokens: std::mem::take(&mut self.pending_tokens),
                    entries: std::mem::take(&mut self.pending_entries),
                    text,
                });
            }
            let mut boundary: Option<(usize, usize)> = None;
            let mut undecided_at: Option<usize> = None;
            {
                let combined = self.reasoning_text.as_str();
                let mut consider = |at: usize, length: usize| {
                    if boundary.is_none_or(|(best, _)| at < best) {
                        boundary = Some((at, length));
                    }
                };
                if self.reasoning_close_spelling
                    && self.reasoning_close_token.is_none()
                    && let Some(close) = &self.reasoning_close
                    && let Some(at) = combined.find(close.as_str())
                {
                    consider(at, close.len());
                }
                for marker in &self.reasoning_end_markers {
                    let marker_text = marker.text();
                    if marker_text.is_empty() {
                        continue;
                    }
                    for (at, found) in combined.match_indices(marker_text) {
                        match marker.kind {
                            ReasoningEndMarkerKind::TaggedTool(kind) => {
                                match crate::output::OutputPipeline::tool_opener_starts_call(
                                    kind,
                                    &combined[at..],
                                ) {
                                    Some(false) => continue,
                                    Some(true) => consider(at, found.len()),
                                    None => {
                                        undecided_at =
                                            Some(undecided_at.map_or(at, |prev| prev.min(at)));
                                    }
                                }
                                break;
                            }
                            ReasoningEndMarkerKind::Dsml {
                                control_token,
                                text_only,
                            } => {
                                // The parser matches plain `<` followed by the DSML
                                // special-token segment; when control tokens exist, the
                                // segment must come from that control token.
                                let matched = text_only
                                    || control_token.is_some_and(|token| {
                                        let start = at + 1;
                                        let end = at + found.len();
                                        start <= end
                                            && marker_has_control_token(
                                                &self.reasoning_hold,
                                                start,
                                                end,
                                                token,
                                            )
                                    });
                                if matched {
                                    consider(at, found.len());
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            if let Some((at, marker_len)) = boundary {
                let end = at + marker_len;
                let mut pieces = Vec::new();
                let mut accepted_billable = 0usize;
                let mut tail = String::new();
                let mut tail_tokens = Vec::new();
                let mut tail_entries = Vec::new();
                let mut offset = 0usize;
                while let Some(span) = self.reasoning_hold.pop_front() {
                    let span_end = offset + span.text.len();
                    if span_end <= end {
                        offset = span_end;
                        accepted_billable += self.push_unscanned_span(span, &mut pieces);
                    } else {
                        let cut = end.saturating_sub(offset).min(span.text.len());
                        if cut > 0 {
                            let (prefix, tail_span) = split_span(span, cut);
                            if !prefix.text.is_empty() || !prefix.tokens.is_empty() {
                                accepted_billable +=
                                    self.push_unscanned_span(prefix, &mut pieces);
                            }
                            append_span(&mut tail, &mut tail_tokens, &mut tail_entries, tail_span);
                        } else {
                            append_span(&mut tail, &mut tail_tokens, &mut tail_entries, span);
                        }
                        break;
                    }
                }
                while let Some(span) = self.reasoning_hold.pop_front() {
                    append_span(&mut tail, &mut tail_tokens, &mut tail_entries, span);
                }
                self.reasoning_text.clear();
                self.reasoning_open = false;
                self.pending_tokens = tail_tokens;
                self.pending_entries = tail_entries;
                let (more, matched, more_billable) = self.accept_text(tail, finish);
                pieces.extend(more);
                accepted_billable += more_billable;
                return (pieces, matched, accepted_billable);
            }
            if finish {
                let mut pieces = Vec::new();
                let accepted = self.flush_reasoning_hold(&mut pieces);
                return (pieces, false, accepted);
            }
            let keep_from = {
                let combined = self.reasoning_text.as_str();
                let mut retain = 0usize;
                let mut markers: Vec<&str> = self
                    .reasoning_end_markers
                    .iter()
                    .filter(|marker| match marker.kind {
                        ReasoningEndMarkerKind::Dsml {
                            control_token,
                            text_only,
                        } => text_only || control_token.is_some(),
                        ReasoningEndMarkerKind::TaggedTool(_) => true,
                    })
                    .map(ReasoningEndMarker::text)
                    .filter(|marker| !marker.is_empty())
                    .collect();
                if self.reasoning_close_spelling
                    && self.reasoning_close_token.is_none()
                    && let Some(close) = &self.reasoning_close
                {
                    markers.push(close.as_str());
                }
                for marker in markers {
                    for length in marker
                        .char_indices()
                        .map(|(at, _)| at)
                        .skip(1)
                        .chain(std::iter::once(marker.len()))
                        .filter(|&length| combined.ends_with(&marker[..length]))
                    {
                        retain = retain.max(length);
                    }
                }
                undecided_at.map_or(combined.len() - retain, |at| {
                    (combined.len() - retain).min(at)
                })
            };
            let mut pieces = Vec::new();
            let mut accepted_billable = 0usize;
            let mut release = 0usize;
            while let Some(front) = self.reasoning_hold.front() {
                let front_len = front.text.len();
                if release + front_len <= keep_from {
                    let span = self.reasoning_hold.pop_front().unwrap();
                    release += front_len;
                    accepted_billable += self.push_unscanned_span(span, &mut pieces);
                } else if release < keep_from
                    && front_len > crate::output::tagged::MAX_UNDECIDED_HEADER_BYTES
                {
                    // Split only an oversized straddling piece so retained state stays
                    // bounded while ordinary token spans keep their whole-piece flush.
                    let cut = keep_from - release;
                    let span = self.reasoning_hold.pop_front().unwrap();
                    let (prefix, tail) = split_span(span, cut);
                    if !prefix.text.is_empty() || !prefix.tokens.is_empty() {
                        accepted_billable += self.push_unscanned_span(prefix, &mut pieces);
                    }
                    self.reasoning_hold.push_front(tail);
                    release += cut;
                    break;
                } else {
                    break;
                }
            }
            if release > 0 {
                self.reasoning_text.drain(..release);
            }
            return (pieces, false, accepted_billable);
        }
        let (visible, matched) = self.stops.push(&text);
        self.visible_bytes += visible.len();
        if !text.is_empty() {
            self.spans.push_back(Span {
                tokens: std::mem::take(&mut self.pending_tokens),
                entries: std::mem::take(&mut self.pending_entries),
                text,
            });
        }
        if finish && !matched {
            self.visible_bytes += self.stops.finish().len();
        }
        let mut pieces = Vec::new();
        let mut accepted_billable = self.release_spans(&mut pieces);
        if matched {
            // A clipped token cannot act as a whole-token protocol control.
            if let Some(span) = self.spans.front() {
                let mut entry_discarded = false;
                for (start, entry) in &span.entries {
                    if *start < self.visible_bytes || (entry.silent && !entry_discarded) {
                        pieces.push(Piece::Logprob(entry.clone()));
                    } else {
                        entry_discarded = true;
                    }
                }
                let mut token_discarded = false;
                for token in &span.tokens {
                    if token.start < self.visible_bytes || (token.silent && !token_discarded) {
                        if token.billable {
                            accepted_billable += 1;
                        }
                    } else {
                        token_discarded = true;
                    }
                }
                if self.visible_bytes != 0 {
                    pieces.push(Piece::Text(span.text[..self.visible_bytes].to_owned()));
                }
            }
            self.visible_bytes = 0;
            self.pending_tokens.clear();
            self.pending_entries.clear();
            self.spans.clear();
        }
        (pieces, matched, accepted_billable)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn invalid_stop_admission_has_typed_errors() {
        assert!(matches!(
            TokenStops::new(vec![vec![]], 10).err().unwrap(),
            Error::Admission(AdmissionError::Invalid(_))
        ));
        assert!(matches!(
            validate_strings(&[String::new()], false).unwrap_err(),
            Error::Admission(AdmissionError::Invalid(_))
        ));
        assert!(matches!(
            validate_strings(&["end".into()], true).unwrap_err(),
            Error::Admission(AdmissionError::Invalid(_))
        ));
    }

    #[test]
    fn overlapping_stop_prefixes_are_held_without_losing_ordinary_tokens() {
        let mut stops = TokenStops::new(vec![vec![1, 2, 3], vec![2, 4]], 248320).unwrap();
        assert_eq!(stops.push(9), (vec![9], false));
        assert_eq!(stops.push(1), (vec![], false));
        assert_eq!(stops.push(2), (vec![], false));
        assert_eq!(stops.push(4), (vec![1], true));
        assert!(stops.finish().is_empty());
    }
    #[test]
    fn terminal_flush_preserves_an_unfinished_stop_prefix() {
        let mut stops = TokenStops::new(vec![vec![1, 2, 3]], 248320).unwrap();
        assert_eq!(stops.push(1), (vec![], false));
        assert_eq!(stops.finish(), vec![1]);
    }
}

#[cfg(test)]
pub(super) mod string_tests {
    use super::*;
    use crate::frontend::{Asset, Frontend, FrontendAssets};
    use sha2::{Digest, Sha256};

    pub(crate) fn frontend() -> Frontend {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!(
            "flare-stop-tokenizer-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&root).unwrap();
        let vocab: tokenizers::models::bpe::Vocab = [
            "before", "ENDafter", "<0xE4>", "<0xB8>", "<0x96>", "<0xE7>", "<0x95>", "<0x8C>", "x",
            "ST", "OP", "<0xEF>", "<0xBF>", "<0xBD>", " ",
        ]
        .into_iter()
        .enumerate()
        .map(|(i, t)| (t.to_owned(), i as u32))
        .collect();
        let model = tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(vocab, vec![])
            .build()
            .unwrap();
        let mut tokenizer = tokenizers::Tokenizer::new(model);
        tokenizer.with_decoder(Some(tokenizers::decoders::sequence::Sequence::new(vec![
            tokenizers::decoders::byte_fallback::ByteFallback::default().into(),
            tokenizers::decoders::fuse::Fuse::default().into(),
            tokenizers::decoders::strip::Strip::new(' ', 1, 0).into(),
        ])));
        let asset = |name: &str, bytes: &[u8]| {
            let path = root.join(name);
            std::fs::write(&path, bytes).unwrap();
            Asset {
                range: None,
                path,
                sha256: format!("{:x}", Sha256::digest(bytes)),
            }
        };
        let result = Frontend::load(
            FrontendAssets {
                tokenizer: asset(
                    "tokenizer.json",
                    tokenizer.to_string(false).unwrap().as_bytes(),
                ),
                tokens: Default::default(),
                chat_template: Some(asset("chat_template.jinja", b"{% mark %}{{ messages[0].content }}")),
            },
            Default::default(),
        )
        .unwrap();
        std::fs::remove_dir_all(root).unwrap();
        result
    }

    #[test]
    fn first_stop_wins_inside_a_token_and_overlapping_prefixes_are_held() {
        for splits in [vec!["abcSTOPtailEND"], vec!["a", "bcST", "OPtailEND"]] {
            let mut stops =
                StringStops::new(vec!["END".into(), "STOP".into(), "STORK".into()]).unwrap();
            let mut visible = String::new();
            let mut matched = false;
            for piece in splits {
                let (text, hit) = stops.push(piece);
                visible.push_str(&text);
                matched |= hit;
            }
            assert_eq!(visible, "abc");
            assert!(matched);
            assert_eq!(stops.matched.as_deref(), Some("STOP"));
            assert_eq!(stops.push("more"), (String::new(), true));
            assert_eq!(stops.finish(), "");
        }
        let mut stops = StringStops::new(vec!["abc".into(), "bX".into()]).unwrap();
        assert_eq!(stops.push("ab"), (String::new(), false));
        assert_eq!(stops.push("Xafter"), ("a".into(), true));
    }

    #[test]
    fn every_utf8_chunk_boundary_preserves_visible_prefix_and_unmatched_suffix() {
        let full = "café 世界ENDdiscard";
        for split in full.char_indices().map(|(at, _)| at) {
            let mut stops = StringStops::new(vec!["世界END".into(), "é!".into()]).unwrap();
            let (a, _) = stops.push(&full[..split]);
            let (b, hit) = stops.push(&full[split..]);
            assert!(hit);
            assert_eq!(a + &b, "café ");
            assert_eq!(stops.matched.as_deref(), Some("世界END"));
        }
        let mut stops = StringStops::new(vec!["世界END".into()]).unwrap();
        assert_eq!(stops.push("ok世界EN"), ("ok".into(), false));
        assert_eq!(stops.finish(), "世界EN");
    }

    fn text(pieces: Vec<crate::output::Piece>) -> String {
        pieces
            .into_iter()
            .filter_map(|piece| match piece {
                crate::output::Piece::Text(text) => Some(text),
                _ => None,
            })
            .collect()
    }
    fn push_text(stops: &mut TextStops<'_>, token: u32) -> (String, bool) {
        let (pieces, matched) = stops.push(token).unwrap();
        (text(pieces), matched)
    }
    fn finish_text(stops: &mut TextStops<'_>) -> (String, bool) {
        let (pieces, matched) = stops.finish(None).unwrap();
        (text(pieces), matched)
    }

    #[test]
    fn incremental_decoder_handles_split_utf8_and_subtoken_stops() {
        let frontend = frontend();
        let mut stops = TextStops::new(&frontend, vec!["世界".into()]).unwrap();
        assert_eq!(push_text(&mut stops, 0), ("before".into(), false));
        for token in [2, 3, 4, 5, 6] {
            assert_eq!(push_text(&mut stops, token), (String::new(), false));
        }
        assert_eq!(push_text(&mut stops, 7), (String::new(), true));
        assert_eq!(finish_text(&mut stops), (String::new(), true));
        let mut stops = TextStops::new(&frontend, vec!["END".into()]).unwrap();
        assert_eq!(push_text(&mut stops, 0), ("before".into(), false));
        assert_eq!(push_text(&mut stops, 1), (String::new(), true));
        let mut stops = TextStops::new(&frontend, vec!["STOP".into()]).unwrap();
        assert_eq!(push_text(&mut stops, 9), (String::new(), false));
        assert_eq!(finish_text(&mut stops), ("ST".into(), false));
        let mut stops = TextStops::new(&frontend, vec!["\u{fffd}".into()]).unwrap();
        assert_eq!(push_text(&mut stops, 2), (String::new(), false));
        assert_eq!(finish_text(&mut stops), (String::new(), true));
    }

    #[test]
    fn invalid_or_incompatible_stop_contracts_are_rejected() {
        for values in [
            vec![String::new()],
            vec!["a".into(); 5],
            vec!["x".repeat(4097)],
        ] {
            assert!(validate_strings(&values, false).is_err());
        }
        assert!(validate_strings(&["STOP".into()], true).is_err());
        assert!(validate_strings(&["STOP".into()], false).is_ok());
        assert!(validate_strings(&[], true).is_ok());
    }
    #[test]
    fn held_spans_release_before_later_token_controls_and_clipped_tokens_have_no_control() {
        use crate::output::Piece::{Text, Token};
        let frontend =
            crate::server::output::tests::frontend(&["beforeST", "<control>", "visibleENDhidden"]);
        let mut stops = TextStops::new(&frontend, vec!["STOP".into()]).unwrap();
        assert_eq!(stops.push(0).unwrap(), (vec![], false));
        assert_eq!(
            stops.push(1).unwrap(),
            (
                vec![
                    Token(0),
                    Text("beforeST".into()),
                    Token(1),
                    Text("<control>".into())
                ],
                false
            )
        );
        assert_eq!(stops.finish(Some(99)).unwrap(), (vec![Token(99)], false));
        let mut stops = TextStops::new(&frontend, vec!["END".into()]).unwrap();
        assert_eq!(stops.push(2).unwrap(), (vec![Text("visible".into())], true));
        assert_eq!(stops.finish(Some(99)).unwrap(), (vec![], true));
    }
    #[test]
    fn closing_marker_and_clipped_visible_suffix_sharing_token_emit_no_control() {
        use crate::output::Piece::Token;
        let frontend =
            crate::server::output::tests::frontend(&["r</think>visENDhidden", "d"]);
        for tracked in [false, true] {
            let mut stops = TextStops::new(&frontend, vec!["END".into()])
                .unwrap()
                .with_reasoning("</think>".into(), true, None, Vec::new(), true);
            if tracked {
                stops.track(&frontend);
            }
            let (pieces, matched) = if tracked {
                stops
                    .push_logprob(
                        0,
                        crate::execution::TokenLogprobs {
                            token: 0,
                            logprob: -1.0,
                            top: vec![],
                        },
                        false,
                    )
                    .unwrap()
            } else {
                stops.push(0).unwrap()
            };
            assert!(matched, "tracked={tracked}: stop in visible suffix was not matched");
            assert!(
                !pieces.iter().any(|piece| matches!(piece, Token(_))),
                "tracked={tracked}: clipped token identity leaked as a whole-token control: {pieces:?}"
            );
            let text: String = pieces
                .iter()
                .filter_map(|piece| match piece {
                    crate::output::Piece::Text(text) => Some(text.as_str()),
                    _ => None,
                })
                .collect();
            assert_eq!(
                text, "r</think>vis",
                "tracked={tracked}: reasoning prefix or clipped visible suffix changed"
            );
            assert_eq!(
                stops.finish(Some(99)).unwrap(),
                (vec![], true),
                "tracked={tracked}: finish must not emit the clipped token identity"
            );
        }
    }

    #[test]
    fn explicit_token_close_flushes_held_reasoning_before_closing() {
        use crate::model::contract::ToolParserKind;
        use crate::output::Piece::{Logprob, Text, Token};
        let frontend =
            crate::server::output::tests::frontend(&["r<", "</think>", "visibleENDhidden", "d"]);
        let marker = ReasoningEndMarker {
            text: "<tool_call>".into(),
            kind: ReasoningEndMarkerKind::TaggedTool(ToolParserKind::QwenCoder),
        };
        let logprob = |token| crate::execution::TokenLogprobs {
            token,
            logprob: -1.0,
            top: vec![],
        };
        for tracked in [false, true] {
            let mut stops = TextStops::new(&frontend, vec!["END".into()])
                .unwrap()
                .with_reasoning("</think>".into(), true, Some(1), vec![marker.clone()], true);
            if tracked {
                stops.track(&frontend);
            }
            let (pieces, matched) = if tracked {
                let (first, first_matched) =
                    stops.push_logprob(0, logprob(0), false).unwrap();
                assert!(
                    first.is_empty() && !first_matched,
                    "tracked={tracked}: partial opener was released before the close token"
                );
                stops.push_logprob(1, logprob(1), false).unwrap()
            } else {
                let (first, first_matched) = stops.push(0).unwrap();
                assert!(
                    first.is_empty() && !first_matched,
                    "tracked={tracked}: partial opener was released before the close token"
                );
                stops.push(1).unwrap()
            };
            assert!(!matched, "tracked={tracked}: close token itself matched a stop");
            let tokens: Vec<u32> = pieces
                .iter()
                .filter_map(|piece| match piece {
                    Token(token) => Some(*token),
                    _ => None,
                })
                .collect();
            assert_eq!(
                tokens,
                vec![0, 1],
                "tracked={tracked}: held reasoning token identity was lost: {pieces:?}"
            );
            let text: String = pieces
                .iter()
                .filter_map(|piece| match piece {
                    Text(text) => Some(text.as_str()),
                    _ => None,
                })
                .collect();
            assert_eq!(
                text, "r<</think>",
                "tracked={tracked}: held reasoning text was lost: {pieces:?}"
            );
            if tracked {
                let entries: Vec<u32> = pieces
                    .iter()
                    .filter_map(|piece| match piece {
                        Logprob(entry) => Some(entry.value.token),
                        _ => None,
                    })
                    .collect();
                assert_eq!(
                    entries,
                    vec![0, 1],
                    "held reasoning logprobs were lost: {pieces:?}"
                );
            }
            assert_eq!(
                stops.finish(None).unwrap(),
                (vec![], false),
                "tracked={tracked}: finish emitted a leftover held span"
            );
        }
    }

    #[test]
    fn literal_tagged_tool_marker_does_not_end_reasoning_for_client_stops() {
        use crate::model::contract::ToolParserKind;
        use crate::output::Piece::Text;
        let frontend =
            crate::server::output::tests::frontend(&["mention <tool_call>", " in prose bc", "after"]);
        let marker = ReasoningEndMarker {
            text: "<tool_call>".into(),
            kind: ReasoningEndMarkerKind::TaggedTool(ToolParserKind::QwenCoder),
        };
        let mut stops = TextStops::new(&frontend, vec!["bc".into()])
            .unwrap()
            .with_reasoning("</think>".into(), true, None, vec![marker], true);
        let (first, matched) = stops.push(0).unwrap();
        assert!(!matched, "literal opener prefix matched a stop");
        let (second, matched) = stops.push(1).unwrap();
        assert!(
            !matched,
            "literal tool opener in reasoning ended reasoning and exposed the stop string"
        );
        let text: String = first
            .into_iter()
            .chain(second)
            .filter_map(|piece| match piece {
                Text(text) => Some(text),
                _ => None,
            })
            .collect();
        assert_eq!(text, "mention <tool_call> in prose bc");
        assert_eq!(stops.matched(), None);
        let (_, matched) = stops.push(2).unwrap();
        assert!(!matched, "reasoning reopened as visible content");
    }

    fn dsml_frontend() -> Frontend {
        crate::server::output::tests::frontend(&[
            "r",
            "<",
            "｜DSML｜",
            "｜D",
            "SML｜",
            " calls>",
            "tool_calls>",
            "bc",
            "d",
        ])
    }

    fn segmented_dsml_marker(control_token: Option<u32>, text_only: bool) -> ReasoningEndMarker {
        ReasoningEndMarker {
            text: "<｜DSML｜".into(),
            kind: ReasoningEndMarkerKind::Dsml {
                control_token,
                text_only,
            },
        }
    }

    #[test]
    fn dsml_segmented_boundary_requires_control_token_and_resumes_visible_stops() {
        let frontend = dsml_frontend();
        let token = |name: &str| frontend.tokenizer().token_to_id(name).unwrap();
        let (r, lt, genuine, ordinary_a, ordinary_b, bc) = (
            token("r"),
            token("<"),
            token("｜DSML｜"),
            token("｜D"),
            token("SML｜"),
            token("bc"),
        );
        let marker = segmented_dsml_marker(Some(genuine), false);
        for suffix in [" calls>", "tool_calls>"] {
            let suffix = token(suffix);
            let mut visible = String::new();
            let mut stops = TextStops::new(&frontend, vec!["bc".into()])
                .unwrap()
                .with_reasoning("</think>".into(), true, None, vec![marker.clone()], true);
            for token in [r, lt, genuine, suffix] {
                let (text, matched) = push_text(&mut stops, token);
                assert!(!matched);
                visible.push_str(&text);
            }
            let (pieces, matched) = stops.push(bc).unwrap();
            assert!(matched, "genuine DSML control token did not end reasoning");
            assert!(
                !pieces
                    .iter()
                    .any(|piece| matches!(piece, crate::output::Piece::Token(_))),
                "matched stop emitted a whole-token control: {pieces:?}"
            );
            assert_eq!(
                visible,
                format!("r<｜DSML｜{}", decode_suffix(&frontend, suffix)),
                "the opener stays in output for the parser while stops resume after it"
            );
            assert_eq!(stops.matched(), Some("bc"));

            let mut ordinary = TextStops::new(&frontend, vec!["bc".into()])
                .unwrap()
                .with_reasoning("</think>".into(), true, None, vec![marker.clone()], true);
            let mut text = String::new();
            for token in [r, lt, ordinary_a, ordinary_b, suffix, bc] {
                let (part, matched) = push_text(&mut ordinary, token);
                assert!(
                    !matched,
                    "ordinary DSML spelling ended reasoning for suffix {suffix}"
                );
                text.push_str(&part);
            }
            assert_eq!(
                text,
                format!("r<｜DSML｜{}bc", decode_suffix(&frontend, suffix))
            );
            assert_eq!(ordinary.matched(), None);

            let mut spelling_only = TextStops::new(&frontend, vec!["bc".into()])
                .unwrap()
                .with_reasoning(
                    "</think>".into(),
                    true,
                    None,
                    vec![segmented_dsml_marker(None, true)],
                    true,
                );
            let mut text = String::new();
            for token in [r, lt, ordinary_a, ordinary_b, suffix] {
                let (part, _) = push_text(&mut spelling_only, token);
                text.push_str(&part);
            }
            let (_, matched) = push_text(&mut spelling_only, bc);
            assert!(matched, "spelling-only mode did not end reasoning");
            assert_eq!(
                text,
                format!("r<｜DSML｜{}", decode_suffix(&frontend, suffix))
            );
        }
        let mut plain_tokens = TextStops::new(&frontend, vec!["bc".into()])
            .unwrap()
            .with_reasoning(
                "</think>".into(),
                true,
                None,
                vec![segmented_dsml_marker(None, false)],
                true,
            );
        let mut text = String::new();
        for token in [r, lt, genuine, token(" calls>"), bc] {
            let (part, matched) = push_text(&mut plain_tokens, token);
            assert!(!matched, "PlainTokens DSML marker matched without a control token");
            text.push_str(&part);
        }
        assert_eq!(text, "r<｜DSML｜ calls>bc");
        assert_eq!(plain_tokens.matched(), None);
    }

    fn decode_suffix(frontend: &Frontend, token: u32) -> String {
        frontend.decode(&[token], false).unwrap()
    }

    #[test]
    fn long_undecided_tool_headers_are_bounded_and_released() {
        use crate::model::contract::ToolParserKind;
        let frontend =
            crate::server::output::tests::frontend(&["r", "<tool_call>", "<function=", "a", "Z"]);
        let token = |name: &str| frontend.tokenizer().token_to_id(name).unwrap();
        let max = crate::output::tagged::MAX_UNDECIDED_HEADER_BYTES;
        for (kind, prefix, expected_prefix) in [
            (
                ToolParserKind::QwenCoder,
                vec![token("<tool_call>"), token("<function=")],
                "<tool_call><function=",
            ),
            (
                ToolParserKind::GlmArgumentTags,
                vec![token("<tool_call>")],
                "<tool_call>",
            ),
        ] {
            let marker = ReasoningEndMarker {
                text: "<tool_call>".into(),
                kind: ReasoningEndMarkerKind::TaggedTool(kind),
            };
            let mut stops = TextStops::new(&frontend, vec!["Z".into()])
                .unwrap()
                .with_reasoning("</think>".into(), true, None, vec![marker], true);
            let mut emitted = String::new();
            let (part, matched) = push_text(&mut stops, token("r"));
            assert!(!matched);
            emitted.push_str(&part);
            for id in prefix {
                let (part, matched) = push_text(&mut stops, id);
                assert!(!matched);
                emitted.push_str(&part);
            }
            let a = token("a");
            for _ in 0..(max * 4) {
                let (part, matched) = push_text(&mut stops, a);
                assert!(!matched, "{kind:?}: stop string matched inside reasoning");
                emitted.push_str(&part);
            }
            assert!(
                emitted.len() >= max * 3,
                "{kind:?}: long unfinished header retained {} of {} bytes while streaming",
                max * 4 + expected_prefix.len(),
                emitted.len()
            );
            let (rest, matched) = finish_text(&mut stops);
            assert!(!matched);
            emitted.push_str(&rest);
            assert_eq!(
                emitted,
                format!("r{expected_prefix}{}", "a".repeat(max * 4)),
                "{kind:?}"
            );
            assert_eq!(stops.matched(), None);
        }
    }

    #[test]
    fn partial_dsml_controls_do_not_spelling_close_reasoning() {
        let frontend = crate::server::output::tests::frontend(&[
            "r",
            "<",
            "｜DSML｜",
            " calls>",
            "</think>",
            "bc",
            "d",
        ]);
        let token = |name: &str| frontend.tokenizer().token_to_id(name).unwrap();
        let marker = segmented_dsml_marker(Some(token("｜DSML｜")), false);
        let mut stops = TextStops::new(&frontend, vec!["bc".into()])
            .unwrap()
            .with_reasoning("</think>".into(), true, None, vec![marker.clone()], false);
        let mut text = String::new();
        for name in ["r", "</think>", "bc"] {
            let (part, matched) = push_text(&mut stops, token(name));
            assert!(
                !matched,
                "ordinary </think> spelling ended reasoning under PlainTokens"
            );
            text.push_str(&part);
        }
        let (rest, matched) = finish_text(&mut stops);
        assert!(!matched);
        text.push_str(&rest);
        assert_eq!(text, "r</think>bc");
        assert_eq!(stops.matched(), None);

        let mut genuine = TextStops::new(&frontend, vec!["bc".into()])
            .unwrap()
            .with_reasoning("</think>".into(), true, None, vec![marker], false);
        for name in ["r", "<", "｜DSML｜", " calls>"] {
            assert!(!push_text(&mut genuine, token(name)).1);
        }
        let (_, matched) = push_text(&mut genuine, token("bc"));
        assert!(
            matched,
            "genuine DSML control token did not resume client stop scanning"
        );
        assert_eq!(genuine.matched(), Some("bc"));
    }

    #[test]
    fn long_opener_whitespace_settles_within_bound_and_keeps_reasoning_stops_scoped() {
        use crate::model::contract::ToolParserKind;
        let frontend = crate::server::output::tests::frontend(&[
            "r",
            "<tool_call>",
            " ",
            "a",
            "Z",
        ]);
        let token = |name: &str| frontend.tokenizer().token_to_id(name).unwrap();
        let max = crate::output::tagged::MAX_UNDECIDED_HEADER_BYTES;
        for kind in [ToolParserKind::QwenCoder, ToolParserKind::GlmArgumentTags] {
            let marker = ReasoningEndMarker {
                text: "<tool_call>".into(),
                kind: ReasoningEndMarkerKind::TaggedTool(kind),
            };
            let mut stops = TextStops::new(&frontend, vec!["Z".into()])
                .unwrap()
                .with_reasoning("</think>".into(), true, None, vec![marker], true);
            let mut emitted = String::new();
            let (part, matched) = push_text(&mut stops, token("r"));
            assert!(!matched);
            emitted.push_str(&part);
            let (part, matched) = push_text(&mut stops, token("<tool_call>"));
            assert!(!matched);
            emitted.push_str(&part);
            let space = token(" ");
            for _ in 0..(max * 4) {
                let (part, matched) = push_text(&mut stops, space);
                assert!(!matched, "{kind:?}: stop matched inside reasoning");
                emitted.push_str(&part);
            }
            assert!(
                emitted.len() >= max * 3,
                "{kind:?}: long opener whitespace retained {} of {} bytes while streaming",
                max * 4 - emitted.len(),
                max * 4
            );
            let (part, matched) = push_text(&mut stops, token("Z"));
            assert!(!matched, "{kind:?}: settled header exposed a client stop");
            emitted.push_str(&part);
            let (rest, matched) = finish_text(&mut stops);
            assert!(!matched);
            emitted.push_str(&rest);
            assert_eq!(
                emitted,
                format!("r<tool_call>{}Z", " ".repeat(max * 4)),
                "{kind:?}"
            );
            assert_eq!(stops.matched(), None);
        }
    }

    #[test]
    fn absent_tool_markers_leave_stops_scoped_to_reasoning_and_visible_regions() {
        use crate::output::Piece::Text;
        let frontend = crate::server::output::tests::frontend(&[
            "<tool_call>bc",
            "</think>visibleENDhidden",
        ]);
        let mut stops = TextStops::new(&frontend, vec!["bc".into(), "END".into()])
            .unwrap()
            .with_reasoning("</think>".into(), true, None, Vec::new(), true);
        let (pieces, matched) = stops.push(0).unwrap();
        assert!(
            !matched,
            "inactive tool marker ended reasoning and exposed an in-reasoning stop"
        );
        let text: String = pieces
            .into_iter()
            .filter_map(|piece| match piece {
                Text(text) => Some(text),
                _ => None,
            })
            .collect();
        assert_eq!(text, "<tool_call>bc");
        let (_, matched) = stops.push(1).unwrap();
        assert!(matched, "explicit close did not resume client stop matching");
        assert_eq!(stops.matched(), Some("END"));
    }

    #[test]
    fn first_completed_overlap_is_independent_of_every_chunk_partition() {
        let input = "abcdef";
        for split_bits in 0..(1 << (input.len() - 1)) {
            let mut stops = StringStops::new(vec!["abcdef".into(), "bc".into()]).unwrap();
            let mut start = 0;
            let mut output = String::new();
            let mut matched = false;
            for end in 1..=input.len() {
                if end == input.len() || split_bits & (1 << (end - 1)) != 0 {
                    let (text, hit) = stops.push(&input[start..end]);
                    output.push_str(&text);
                    matched |= hit;
                    start = end;
                }
            }
            assert!(matched);
            assert_eq!(output, "a", "partition {split_bits}");
        }
        let mut stops = StringStops::new(vec!["bc".into(), "abc".into()]).unwrap();
        assert_eq!(stops.push("abc"), (String::new(), true));
    }

    #[test]
    fn straddling_reasoning_close_with_immediate_post_reasoning_stop_bills_exactly_once() {
        use crate::output::Piece::{Logprob, Token};

        let lp = |token| crate::execution::TokenLogprobs {
            token,
            logprob: -0.5,
            top: vec![],
        };

        // 1. Single token straddling `</think>` with an immediate byte-0 post-reasoning stop:
        //    must publish the reasoning prefix `"r</think>"`, clip `"ENDhidden"`, emit zero
        //    whole-token controls, and charge exact 1x QoS billing (not 0x or 2x).
        let immediate_frontend =
            crate::server::output::tests::frontend(&["r</think>ENDhidden", "r</think>visENDhidden"]);
        for (token_id, expected_text) in [(0u32, "r</think>"), (1u32, "r</think>vis")] {
            for tracked in [false, true] {
                for billable in [true, false] {
                    let mut stops = TextStops::new(&immediate_frontend, vec!["END".into()])
                        .unwrap()
                        .with_reasoning("</think>".into(), true, None, Vec::new(), true);
                    if tracked {
                        stops.track(&immediate_frontend);
                    }
                    let (pieces, matched, accepted) = if tracked {
                        stops
                            .push_logprob_billable(token_id, lp(token_id), false, billable)
                            .unwrap()
                    } else {
                        stops.push_billable(token_id, billable).unwrap()
                    };
                    assert!(
                        matched,
                        "token={token_id} tracked={tracked} billable={billable}: post-reasoning stop must match"
                    );
                    assert_eq!(
                        accepted,
                        usize::from(billable),
                        "token={token_id} tracked={tracked} billable={billable}: straddling token must bill exact 1x (or 0x if non-billable)"
                    );
                    assert!(
                        !pieces.iter().any(|piece| matches!(piece, Token(_))),
                        "token={token_id} tracked={tracked}: straddling clipped token must not emit Piece::Token: {pieces:?}"
                    );
                    if tracked {
                        let logged: Vec<u32> = pieces
                            .iter()
                            .filter_map(|piece| match piece {
                                Logprob(entry) => Some(entry.value.token),
                                _ => None,
                            })
                            .collect();
                        assert_eq!(
                            logged,
                            vec![token_id],
                            "token={token_id}: straddling token logprob must be emitted once"
                        );
                    }
                    assert_eq!(text(pieces), expected_text);
                    assert_eq!(stops.matched(), Some("END"));
                    assert_eq!(stops.finish_billable(Some(99)).unwrap(), (vec![], true, 0));
                }
            }
        }

        // 2. Adjacent non-straddling control: `"r</think>"` bills 1x + emits Token(0), followed by
        //    `"ENDhidden"` which trims at byte 0 and bills 0x.
        let split_frontend = crate::server::output::tests::frontend(&["r</think>", "ENDhidden"]);
        for tracked in [false, true] {
            let mut stops = TextStops::new(&split_frontend, vec!["END".into()])
                .unwrap()
                .with_reasoning("</think>".into(), true, None, Vec::new(), true);
            if tracked {
                stops.track(&split_frontend);
            }
            let (p0, m0, c0) = if tracked {
                stops.push_logprob_billable(0, lp(0), false, true).unwrap()
            } else {
                stops.push_billable(0, true).unwrap()
            };
            assert!(!m0);
            assert_eq!(c0, 1);
            assert_eq!(text(p0), "r</think>");
            let (p1, m1, c1) = if tracked {
                stops.push_logprob_billable(1, lp(1), false, true).unwrap()
            } else {
                stops.push_billable(1, true).unwrap()
            };
            assert!(m1);
            assert_eq!(c1, 0);
            assert!(p1.is_empty());
            assert_eq!(stops.finish_billable(Some(99)).unwrap(), (vec![], true, 0));
        }
    }

    #[test]
    fn provisional_byte_fallback_never_rewrites_published_text() {
        let frontend = frontend();
        let mut stops = TextStops::new(&frontend, vec!["END".into()]).unwrap();
        for token in [2, 3] {
            assert_eq!(stops.push_billable(token, true).unwrap(), (vec![], false, 0));
        }
        let (pieces, matched, accepted) = stops.push_billable(4, true).unwrap();
        assert_eq!((text(pieces), matched, accepted), ("世".into(), false, 3));
        assert_eq!(stops.push_billable(5, true).unwrap(), (vec![], false, 0));
        // Terminal flush commits only the uncommitted replacement byte without rewriting "世".
        let (pieces, matched, accepted) = stops.finish_billable(None).unwrap();
        assert_eq!(
            pieces,
            vec![
                crate::output::Piece::Token(5),
                crate::output::Piece::Text("\u{fffd}".into()),
            ]
        );
        assert_eq!((matched, accepted), (false, 1));
        assert_eq!(stops.finish_billable(None).unwrap(), (vec![], false, 0));

        let mut stops = TextStops::new(&frontend, vec!["界".into()]).unwrap();
        stops.track(&frontend);
        for token in 2..=7 {
            let value = crate::execution::TokenLogprobs {
                token,
                logprob: -0.25,
                top: vec![],
            };
            let (pieces, matched, accepted) =
                stops.push_logprob_billable(token, value, false, true).unwrap();
            assert_eq!(matched, token == 7);
            assert_eq!(accepted, if token == 4 { 3 } else { 0 });
            if token == 4 {
                let starts: Vec<_> = pieces
                    .iter()
                    .filter_map(|p| match p {
                        crate::output::Piece::Logprob(entry) => {
                            Some((entry.start, entry.text_offset))
                        }
                        _ => None,
                    })
                    .collect();
                assert_eq!(starts, vec![(0, 0); 3]);
                assert_eq!(text(pieces), "世");
            } else {
                assert!(pieces.is_empty());
            }
        }
        assert_eq!(stops.finish_billable(None).unwrap(), (vec![], true, 0));
    }

    #[test]
    fn stripped_token_before_byte_zero_stop_has_one_charge_with_or_without_logprobs() {
        let frontend = frontend();
        let mut stops = TextStops::new(&frontend, vec!["END".into()]).unwrap();
        assert_eq!(stops.push_billable(14, true).unwrap(), (vec![], false, 0));
        assert_eq!(stops.push_billable(1, true).unwrap(), (vec![], true, 1));
        let mut stops = TextStops::new(&frontend, vec!["END".into()]).unwrap();
        stops.track(&frontend);
        let lp = |token| crate::execution::TokenLogprobs {
            token,
            logprob: -0.25,
            top: vec![],
        };
        assert_eq!(
            stops.push_logprob_billable(14, lp(14), false, true).unwrap(),
            (vec![], false, 0)
        );
        let (pieces, matched, count) = stops.push_logprob_billable(1, lp(1), false, true).unwrap();
        assert_eq!((matched, count), (true, 1));
        assert!(matches!(
            pieces.as_slice(),
            [crate::output::Piece::Logprob(entry)] if entry.value.token == 14 && entry.silent
        ));
    }

    #[test]
    fn missing_accounting_never_implies_a_billable_token() {
        let frontend = frontend();
        let mut stops = TextStops::new(&frontend, vec!["END".into()]).unwrap();
        assert_eq!(stops.push_billable(2, false).unwrap(), (vec![], false, 0));
        stops.pending_billable.clear();
        assert!(stops.push_billable(1, true).is_err());
    }

    #[test]
    fn text_stops_accounts_clipped_multitoken_utf8_and_non_billable_prefixes() {
        let frontend = frontend();
        // ByteFallback emits one replacement character per invalid byte.
        // The two bytes before END occupy six bytes of decoded text.
        let mut stops = TextStops::new(&frontend, vec!["END".into()]).unwrap();
        assert_eq!(stops.push_billable(2, true).unwrap(), (vec![], false, 0));
        assert_eq!(stops.push_billable(3, true).unwrap(), (vec![], false, 0));
        let (pieces, matched, accepted) = stops.push_billable(1, true).unwrap();
        assert!(matched);
        assert_eq!(text(pieces), "\u{fffd}\u{fffd}");
        assert_eq!(accepted, 2);
        assert_eq!(stops.finish_billable(None).unwrap(), (vec![], true, 0));

        // Non-billable prefix tokens clipped ahead of a billable stop token charge 0.
        let mut stops = TextStops::new(&frontend, vec!["END".into()]).unwrap();
        assert_eq!(stops.push_billable(2, false).unwrap(), (vec![], false, 0));
        assert_eq!(stops.push_billable(3, false).unwrap(), (vec![], false, 0));
        let (pieces, matched, accepted) = stops.push_billable(1, true).unwrap();
        assert!(matched);
        assert_eq!(text(pieces), "\u{fffd}\u{fffd}");
        assert_eq!(accepted, 0);
        // Mixed billable and non-billable prefix tokens clip accurately by per-token billable flag.
        let mut stops = TextStops::new(&frontend, vec!["END".into()]).unwrap();
        assert_eq!(stops.push_billable(2, true).unwrap(), (vec![], false, 0));
        assert_eq!(stops.push_billable(3, false).unwrap(), (vec![], false, 0));
        let (pieces, matched, accepted) = stops.push_billable(1, true).unwrap();
        assert!(matched);
        assert_eq!(text(pieces), "\u{fffd}\u{fffd}");
        assert_eq!(accepted, 1);
        // Post-match silent tokens never bill or emit after a stop has already matched.
        assert_eq!(
            stops.push_silent_billable(8, true).unwrap(),
            (vec![], true, 0)
        );

        // Silent billable EOS embedded inside a split UTF-8 span ahead of a matched stop bills both
        // the visible UTF-8 byte token and the preceding silent EOS (2), with or without logprobs.
        let mut stops = TextStops::new(&frontend, vec!["END".into()]).unwrap();
        assert_eq!(stops.push_billable(2, true).unwrap(), (vec![], false, 0));
        assert_eq!(
            stops.push_silent_billable(8, true).unwrap(),
            (vec![], false, 0)
        );
        let (pieces, matched, accepted) = stops.push_billable(1, true).unwrap();
        assert!(matched);
        assert_eq!(text(pieces), "\u{fffd}");
        assert_eq!(accepted, 2);

        let mut stops = TextStops::new(&frontend, vec!["END".into()]).unwrap();
        stops.track(&frontend);
        let mk_lp = |tok: u32| crate::execution::TokenLogprobs {
            token: tok,
            logprob: -0.25,
            top: vec![],
        };
        assert_eq!(
            stops.push_logprob_billable(2, mk_lp(2), false, true).unwrap(),
            (vec![], false, 0)
        );
        assert_eq!(
            stops.push_logprob_billable(8, mk_lp(8), true, true).unwrap(),
            (vec![], false, 0)
        );
        let (pieces, matched, accepted) =
            stops.push_logprob_billable(1, mk_lp(1), false, true).unwrap();
        assert!(matched);
        assert_eq!(accepted, 2);
        assert_eq!(
            pieces
                .iter()
                .filter(|piece| matches!(piece, crate::output::Piece::Logprob(_)))
                .count(),
            2
        );
        assert_eq!(text(pieces), "\u{fffd}");
    }

    #[test]
    fn byte_fallback_terminal_and_continuation_preserve_committed_prefix_and_charges() {
        use crate::output::Piece;

        let frontend = frontend();
        let lp = |token| crate::execution::TokenLogprobs {
            token,
            logprob: -0.25,
            top: vec![],
        };
        let token_pieces = |pieces: &[Piece]| -> Vec<u32> {
            pieces
                .iter()
                .filter_map(|p| match p {
                    Piece::Token(id) => Some(*id),
                    _ => None,
                })
                .collect()
        };
        let logprob_meta = |pieces: &[Piece]| -> Vec<(u32, usize, usize, bool, f32)> {
            pieces
                .iter()
                .filter_map(|p| match p {
                    Piece::Logprob(e) => Some((
                        e.value.token,
                        e.start,
                        e.text_offset,
                        e.silent,
                        e.value.logprob,
                    )),
                    _ => None,
                })
                .collect()
        };

        // 1. Held prefix "世" ([2,3,4]) + pending incomplete byte 5 (<0xE7>) under stop = ["世界"].
        for eos in [None, Some(99u32)] {
            let mut stops = TextStops::new(&frontend, vec!["世界".into()]).unwrap();
            for token in [2, 3, 4, 5] {
                assert_eq!(stops.push_billable(token, true).unwrap(), (vec![], false, 0));
            }
            let (pieces, matched, accepted) = stops.finish_billable(eos).unwrap();
            assert!(!matched);
            assert_eq!(accepted, 4);
            let mut expected_tokens = vec![2, 3, 4, 5];
            if let Some(eos_id) = eos {
                assert_eq!(pieces.last(), Some(&Piece::Token(eos_id)));
                expected_tokens.push(eos_id);
            }
            assert_eq!(token_pieces(&pieces), expected_tokens);
            assert_eq!(text(pieces), "世\u{fffd}");
        }

        // Same held-prefix terminal flush with logprobs enabled preserves exact token offsets and charges.
        let mut stops = TextStops::new(&frontend, vec!["世界".into()]).unwrap();
        stops.track(&frontend);
        for token in [2, 3, 4, 5] {
            assert_eq!(
                stops
                    .push_logprob_billable(token, lp(token), false, true)
                    .unwrap(),
                (vec![], false, 0)
            );
        }
        let (pieces, matched, accepted) = stops.finish_billable(None).unwrap();
        assert!(!matched);
        assert_eq!(accepted, 4);
        assert_eq!(
            logprob_meta(&pieces),
            vec![
                (2, 0, 0, false, -0.25),
                (3, 0, 0, false, -0.25),
                (4, 0, 0, false, -0.25),
                (5, 3, 1, false, -0.25),
            ]
        );
        assert_eq!(text(pieces), "世\u{fffd}");

        // 2. Published prefix "世" ([2,3,4]) + pending incomplete byte 5 under stop = ["END"].
        let mut stops = TextStops::new(&frontend, vec!["END".into()]).unwrap();
        for token in [2, 3] {
            assert_eq!(stops.push_billable(token, true).unwrap(), (vec![], false, 0));
        }
        let (pieces, matched, accepted) = stops.push_billable(4, true).unwrap();
        assert_eq!((text(pieces), matched, accepted), ("世".into(), false, 3));
        assert_eq!(stops.push_billable(5, true).unwrap(), (vec![], false, 0));
        let (pieces, matched, accepted) = stops.finish_billable(None).unwrap();
        assert_eq!(
            (text(pieces), matched, accepted),
            ("\u{fffd}".into(), false, 1)
        );

        let mut stops = TextStops::new(&frontend, vec!["END".into()]).unwrap();
        stops.track(&frontend);
        for token in [2, 3] {
            assert_eq!(
                stops
                    .push_logprob_billable(token, lp(token), false, true)
                    .unwrap(),
                (vec![], false, 0)
            );
        }
        let (pieces, matched, accepted) = stops.push_logprob_billable(4, lp(4), false, true).unwrap();
        assert!(!matched);
        assert_eq!(accepted, 3);
        assert_eq!(
            logprob_meta(&pieces),
            vec![
                (2, 0, 0, false, -0.25),
                (3, 0, 0, false, -0.25),
                (4, 0, 0, false, -0.25),
            ]
        );
        assert_eq!(text(pieces), "世");
        assert_eq!(
            stops.push_logprob_billable(5, lp(5), false, true).unwrap(),
            (vec![], false, 0)
        );
        let (pieces, matched, accepted) = stops.finish_billable(None).unwrap();
        assert!(!matched);
        assert_eq!(accepted, 1);
        assert_eq!(logprob_meta(&pieces), vec![(5, 3, 1, false, -0.25)]);
        assert_eq!(text(pieces), "\u{fffd}");

        // 3. Continuation [8] ("x") after [2,3,4,5]: both held prefix and published prefix emit one U+FFFD + "x".
        let mut stops = TextStops::new(&frontend, vec!["世界".into()]).unwrap();
        for token in [2, 3, 4, 5] {
            assert_eq!(stops.push_billable(token, true).unwrap(), (vec![], false, 0));
        }
        let (pieces, matched, accepted) = stops.push_billable(8, true).unwrap();
        assert!(!matched);
        assert_eq!(accepted, 5);
        assert_eq!(token_pieces(&pieces), vec![2, 3, 4, 5, 8]);
        assert_eq!(text(pieces), "世\u{fffd}x");
        assert_eq!(stops.finish_billable(None).unwrap(), (vec![], false, 0));

        let mut stops = TextStops::new(&frontend, vec!["世界".into()]).unwrap();
        stops.track(&frontend);
        for token in [2, 3, 4, 5] {
            assert_eq!(
                stops
                    .push_logprob_billable(token, lp(token), false, true)
                    .unwrap(),
                (vec![], false, 0)
            );
        }
        let (pieces, matched, accepted) = stops.push_logprob_billable(8, lp(8), false, true).unwrap();
        assert!(!matched);
        assert_eq!(accepted, 5);
        assert_eq!(
            logprob_meta(&pieces),
            vec![
                (2, 0, 0, false, -0.25),
                (3, 0, 0, false, -0.25),
                (4, 0, 0, false, -0.25),
                (5, 3, 1, false, -0.25),
                (8, 6, 2, false, -0.25),
            ]
        );
        assert_eq!(text(pieces), "世\u{fffd}x");
        assert_eq!(stops.finish_billable(None).unwrap(), (vec![], false, 0));

        let mut stops = TextStops::new(&frontend, vec!["END".into()]).unwrap();
        for token in [2, 3] {
            assert_eq!(stops.push_billable(token, true).unwrap(), (vec![], false, 0));
        }
        let (pieces, matched, accepted) = stops.push_billable(4, true).unwrap();
        assert_eq!((text(pieces), matched, accepted), ("世".into(), false, 3));
        assert_eq!(stops.push_billable(5, true).unwrap(), (vec![], false, 0));
        let (pieces, matched, accepted) = stops.push_billable(8, true).unwrap();
        assert_eq!(
            (text(pieces), matched, accepted),
            ("\u{fffd}x".into(), false, 2)
        );
        assert_eq!(stops.finish_billable(None).unwrap(), (vec![], false, 0));

        // 4. Valid non-ASCII + multi-byte invalid trailing run [5, 6] (terminal & continuation) and stop boundaries.
        let mut stops = TextStops::new(&frontend, vec!["END".into()]).unwrap();
        for token in [2, 3] {
            assert_eq!(stops.push_billable(token, true).unwrap(), (vec![], false, 0));
        }
        assert_eq!(
            stops
                .push_billable(4, true)
                .map(|(p, m, c)| (text(p), m, c))
                .unwrap(),
            ("世".into(), false, 3)
        );
        for token in [5, 6] {
            assert_eq!(stops.push_billable(token, true).unwrap(), (vec![], false, 0));
        }
        let (pieces, matched, accepted) = stops.finish_billable(None).unwrap();
        assert_eq!(
            (text(pieces), matched, accepted),
            ("\u{fffd}\u{fffd}".into(), false, 2)
        );

        let mut stops = TextStops::new(&frontend, vec!["END".into()]).unwrap();
        for token in [2, 3] {
            assert_eq!(stops.push_billable(token, true).unwrap(), (vec![], false, 0));
        }
        assert_eq!(
            stops
                .push_billable(4, true)
                .map(|(p, m, c)| (text(p), m, c))
                .unwrap(),
            ("世".into(), false, 3)
        );
        for token in [5, 6] {
            assert_eq!(stops.push_billable(token, true).unwrap(), (vec![], false, 0));
        }
        let (pieces, matched, accepted) = stops.push_billable(8, true).unwrap();
        assert_eq!(
            (text(pieces), matched, accepted),
            ("\u{fffd}\u{fffd}x".into(), false, 3)
        );

        // Stop inside trailing token after valid + invalid run clips stop bytes without leaking "ENDafter".
        let mut stops = TextStops::new(&frontend, vec!["END".into()]).unwrap();
        for token in [2, 3] {
            assert_eq!(stops.push_billable(token, true).unwrap(), (vec![], false, 0));
        }
        assert_eq!(
            stops
                .push_billable(4, true)
                .map(|(p, m, c)| (text(p), m, c))
                .unwrap(),
            ("世".into(), false, 3)
        );
        assert_eq!(stops.push_billable(5, true).unwrap(), (vec![], false, 0));
        let (pieces, matched, accepted) = stops.push_billable(1, true).unwrap();
        assert_eq!(
            (text(pieces), matched, accepted),
            ("\u{fffd}".into(), true, 1)
        );
        assert_eq!(stops.finish_billable(None).unwrap(), (vec![], true, 0));

        // Stop matching the held prefix + terminal replacement byte suppresses all matched bytes.
        let mut stops = TextStops::new(&frontend, vec!["世\u{fffd}".into()]).unwrap();
        for token in [2, 3, 4, 5] {
            assert_eq!(stops.push_billable(token, true).unwrap(), (vec![], false, 0));
        }
        assert_eq!(stops.finish_billable(None).unwrap(), (vec![], true, 0));

        // 5. Healthy controls: Strip(' ', 1, 0) preserves post-prefix space after committed ByteFallback.
        let mut stops = TextStops::new(&frontend, vec!["END".into()]).unwrap();
        let mut emitted = String::new();
        let mut total = 0usize;
        for token in [2, 3, 4, 14, 8] {
            let (pieces, matched, accepted) = stops.push_billable(token, true).unwrap();
            assert!(!matched);
            emitted.push_str(&text(pieces));
            total += accepted;
        }
        let (pieces, matched, accepted) = stops.finish_billable(None).unwrap();
        assert!(!matched);
        emitted.push_str(&text(pieces));
        total += accepted;
        assert_eq!((emitted.as_str(), total), ("世 x", 5));

        let mut stops = TextStops::new(&frontend, vec!["END".into()]).unwrap();
        let mut emitted = String::new();
        let mut total = 0usize;
        for token in [2, 3, 4, 5, 14] {
            let (pieces, matched, accepted) = stops.push_billable(token, true).unwrap();
            assert!(!matched);
            emitted.push_str(&text(pieces));
            total += accepted;
        }
        let (pieces, matched, accepted) = stops.finish_billable(None).unwrap();
        assert!(!matched);
        emitted.push_str(&text(pieces));
        total += accepted;
        assert_eq!((emitted.as_str(), total), ("世\u{fffd} ", 5));

        // 6. 2-byte ("é") and 4-byte ("😀") ByteFallback prefixes + invalid trailing byte + continuation,
        //    plus negative control proving non-ByteFallback prefix rewrites remain rejected.
        let custom_frontend = |pieces: &[&str], decoder_json: serde_json::Value| -> Frontend {
            static CUSTOM_NEXT: std::sync::atomic::AtomicUsize =
                std::sync::atomic::AtomicUsize::new(0);
            let root = std::env::temp_dir().join(format!(
                "flare-stop-custom-{}-{}",
                std::process::id(),
                CUSTOM_NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&root).unwrap();
            let vocab: tokenizers::models::bpe::Vocab = pieces
                .iter()
                .enumerate()
                .map(|(i, t)| ((*t).to_owned(), i as u32))
                .collect();
            let model = tokenizers::models::bpe::BPE::builder()
                .vocab_and_merges(vocab, vec![])
                .build()
                .unwrap();
            let mut tokenizer = tokenizers::Tokenizer::new(model);
            let decoder: tokenizers::decoders::DecoderWrapper =
                serde_json::from_value(decoder_json).unwrap();
            tokenizer.with_decoder(Some(decoder));
            let asset = |name: &str, bytes: &[u8]| {
                let path = root.join(name);
                std::fs::write(&path, bytes).unwrap();
                Asset {
                    range: None,
                    path,
                    sha256: format!("{:x}", Sha256::digest(bytes)),
                }
            };
            let result = Frontend::load(
                FrontendAssets {
                    tokenizer: asset(
                        "tokenizer.json",
                        tokenizer.to_string(false).unwrap().as_bytes(),
                    ),
                    tokens: Default::default(),
                    chat_template: Some(asset(
                        "chat_template.jinja",
                        b"{% mark %}{{ messages[0].content }}",
                    )),
                },
                Default::default(),
            )
            .unwrap();
            std::fs::remove_dir_all(root).unwrap();
            result
        };

        let utf8_widths = custom_frontend(
            &[
                "<0xC3>", "<0xA9>", "<0xF0>", "<0x9F>", "<0x98>", "<0x80>", "<0xE7>", "x",
            ],
            serde_json::json!({
                "type": "Sequence",
                "decoders": [
                    {"type": "ByteFallback"},
                    {"type": "Fuse"},
                    {"type": "Strip", "content": " ", "start": 1, "stop": 0}
                ]
            }),
        );
        for (prefix_ids, prefix_str) in [(&[0u32, 1][..], "é"), (&[2u32, 3, 4, 5][..], "😀")] {
            let mut stops = TextStops::new(&utf8_widths, vec!["END".into()]).unwrap();
            let mut emitted = String::new();
            let mut total = 0usize;
            for &id in prefix_ids.iter().chain(&[6]) {
                let (pieces, matched, accepted) = stops.push_billable(id, true).unwrap();
                assert!(!matched);
                emitted.push_str(&text(pieces));
                total += accepted;
            }
            let (pieces, matched, accepted) = stops.finish_billable(None).unwrap();
            assert!(!matched);
            emitted.push_str(&text(pieces));
            total += accepted;
            assert_eq!(emitted, format!("{prefix_str}\u{fffd}"));
            assert_eq!(total, prefix_ids.len() + 1);

            let mut stops = TextStops::new(&utf8_widths, vec!["END".into()]).unwrap();
            let mut emitted = String::new();
            let mut total = 0usize;
            for &id in prefix_ids.iter().chain(&[6, 7]) {
                let (pieces, matched, accepted) = stops.push_billable(id, true).unwrap();
                assert!(!matched);
                emitted.push_str(&text(pieces));
                total += accepted;
            }
            let (pieces, matched, accepted) = stops.finish_billable(None).unwrap();
            assert!(!matched);
            emitted.push_str(&text(pieces));
            total += accepted;
            assert_eq!(emitted, format!("{prefix_str}\u{fffd}x"));
            assert_eq!(total, prefix_ids.len() + 2);
        }

        // Non-ByteFallback decoder that rewrites an already-emitted prefix must still fail strictly.
        let mutating = custom_frontend(
            &["a", "b"],
            serde_json::json!({
                "type": "Sequence",
                "decoders": [
                    {"type": "Fuse"},
                    {"type": "Replace", "pattern": {"String": "ab"}, "content": "X"}
                ]
            }),
        );
        let mut decoder = mutating.incremental_decoder(false);
        assert_eq!(decoder.push(&[0]).unwrap(), Some("a".into()));
        assert!(decoder.push(&[1]).and_then(|_| decoder.finish()).is_err());
    }

    #[test]
    fn ignored_eos_with_logprobs_matches_no_logprobs_protocol_tokens_and_charges() {
        use crate::output::Piece;

        let frontend = frontend();
        let lp = |token| crate::execution::TokenLogprobs {
            token,
            logprob: -0.5,
            top: vec![],
        };
        let token_pieces = |pieces: &[Piece]| -> Vec<u32> {
            pieces
                .iter()
                .filter_map(|p| match p {
                    Piece::Token(id) => Some(*id),
                    _ => None,
                })
                .collect()
        };
        let logprob_tokens = |pieces: &[Piece]| -> Vec<(u32, bool)> {
            pieces
                .iter()
                .filter_map(|p| match p {
                    Piece::Logprob(e) => Some((e.value.token, e.silent)),
                    _ => None,
                })
                .collect()
        };

        // 1. Immediate ignored EOS: logprobs emits Logprob + empty Text but never Piece::Token(eos).
        let mut no_lp = TextStops::new(&frontend, vec!["STOP".into()]).unwrap();
        let (pieces_off, matched_off, charged_off) = no_lp.push_silent_billable(10, true).unwrap();
        let mut with_lp = TextStops::new(&frontend, vec!["STOP".into()]).unwrap();
        with_lp.track(&frontend);
        let (pieces_on, matched_on, charged_on) =
            with_lp.push_logprob_billable(10, lp(10), true, true).unwrap();
        assert_eq!((matched_off, charged_off), (false, 1));
        assert_eq!((matched_on, charged_on), (false, 1));
        assert_eq!(token_pieces(&pieces_off), Vec::<u32>::new());
        assert_eq!(token_pieces(&pieces_on), Vec::<u32>::new());
        assert_eq!(logprob_tokens(&pieces_on), vec![(10, true)]);
        assert_eq!(text(pieces_off), "");
        assert_eq!(text(pieces_on), "");

        // 2. Ignored EOS behind held prefix "ST" (9), released by "x" (8): identical Token pieces & charges.
        let mut no_lp = TextStops::new(&frontend, vec!["STOP".into()]).unwrap();
        assert_eq!(no_lp.push_billable(9, true).unwrap(), (vec![], false, 0));
        assert_eq!(
            no_lp.push_silent_billable(0, true).unwrap(),
            (vec![], false, 0)
        );
        let (pieces_off, matched_off, charged_off) = no_lp.push_billable(8, true).unwrap();

        let mut with_lp = TextStops::new(&frontend, vec!["STOP".into()]).unwrap();
        with_lp.track(&frontend);
        assert_eq!(
            with_lp.push_logprob_billable(9, lp(9), false, true).unwrap(),
            (vec![], false, 0)
        );
        assert_eq!(
            with_lp.push_logprob_billable(0, lp(0), true, true).unwrap(),
            (vec![], false, 0)
        );
        let (pieces_on, matched_on, charged_on) =
            with_lp.push_logprob_billable(8, lp(8), false, true).unwrap();

        assert_eq!((matched_off, charged_off), (false, 3));
        assert_eq!((matched_on, charged_on), (false, 3));
        assert_eq!(token_pieces(&pieces_off), vec![9, 8]);
        assert_eq!(token_pieces(&pieces_on), vec![9, 8]);
        assert_eq!(
            logprob_tokens(&pieces_on),
            vec![(9, false), (0, true), (8, false)]
        );
        assert_eq!(text(pieces_off), "STx");
        assert_eq!(text(pieces_on), "STx");

        // 3. Ignored EOS behind held prefix "ST" (9), matched by "OP" (10): zero leaked tokens/logprobs/charges.
        let mut no_lp = TextStops::new(&frontend, vec!["STOP".into()]).unwrap();
        assert_eq!(no_lp.push_billable(9, true).unwrap(), (vec![], false, 0));
        assert_eq!(
            no_lp.push_silent_billable(0, true).unwrap(),
            (vec![], false, 0)
        );
        assert_eq!(no_lp.push_billable(10, true).unwrap(), (vec![], true, 0));

        let mut with_lp = TextStops::new(&frontend, vec!["STOP".into()]).unwrap();
        with_lp.track(&frontend);
        assert_eq!(
            with_lp.push_logprob_billable(9, lp(9), false, true).unwrap(),
            (vec![], false, 0)
        );
        assert_eq!(
            with_lp.push_logprob_billable(0, lp(0), true, true).unwrap(),
            (vec![], false, 0)
        );
        assert_eq!(
            with_lp
                .push_logprob_billable(10, lp(10), false, true)
                .unwrap(),
            (vec![], true, 0)
        );

        // 4. Stripped first token (" ", 14) before byte-zero stop ("ENDafter", 1): identical charge, no leaked stop.
        let mut no_lp = TextStops::new(&frontend, vec!["END".into()]).unwrap();
        assert_eq!(no_lp.push_billable(14, true).unwrap(), (vec![], false, 0));
        assert_eq!(no_lp.push_billable(1, true).unwrap(), (vec![], true, 1));

        let mut with_lp = TextStops::new(&frontend, vec!["END".into()]).unwrap();
        with_lp.track(&frontend);
        assert_eq!(
            with_lp
                .push_logprob_billable(14, lp(14), false, true)
                .unwrap(),
            (vec![], false, 0)
        );
        let (pieces_on, matched_on, charged_on) =
            with_lp.push_logprob_billable(1, lp(1), false, true).unwrap();
        assert_eq!((matched_on, charged_on), (true, 1));
        assert_eq!(token_pieces(&pieces_on), Vec::<u32>::new());
        assert_eq!(logprob_tokens(&pieces_on), vec![(14, true)]);
        assert_eq!(text(pieces_on), "");
    }

    #[test]
    fn text_stops_accounts_silent_ignore_eos_across_held_prefixes_and_logprobs() {
        use crate::output::Piece;
        let frontend = frontend();

        // Immediate silent billable EOS with no held prefix charges 1 and emits no protocol pieces.
        let mut stops = TextStops::new(&frontend, vec!["STOP".into()]).unwrap();
        let (pieces, matched, accepted) = stops.push_silent_billable(8, true).unwrap();
        assert!(pieces.is_empty());
        assert!(!matched);
        assert_eq!(accepted, 1);

        // Silent billable EOS behind held prefix "ST" (9) releases when "x" (8) breaks the stop.
        let mut stops = TextStops::new(&frontend, vec!["STOP".into()]).unwrap();
        assert_eq!(stops.push_billable(9, true).unwrap(), (vec![], false, 0));
        assert_eq!(
            stops.push_silent_billable(0, true).unwrap(),
            (vec![], false, 0)
        );
        let (pieces, matched, accepted) = stops.push_billable(8, true).unwrap();
        assert!(!matched);
        assert_eq!(
            pieces,
            vec![
                Piece::Token(9),
                Piece::Text("ST".into()),
                Piece::Token(8),
                Piece::Text("x".into()),
            ]
        );
        assert_eq!(accepted, 3);

        // Silent billable EOS behind held prefix "ST" (9) is discarded when "OP" (10) matches "STOP".
        let mut stops = TextStops::new(&frontend, vec!["STOP".into()]).unwrap();
        assert_eq!(stops.push_billable(9, true).unwrap(), (vec![], false, 0));
        assert_eq!(
            stops.push_silent_billable(0, true).unwrap(),
            (vec![], false, 0)
        );
        let (pieces, matched, accepted) = stops.push_billable(10, true).unwrap();
        assert!(matched);
        assert!(pieces.is_empty());
        assert_eq!(accepted, 0);

        // Terminal flush appends terminating EOS Piece::Token without billing it, while billing held "ST".
        let mut stops = TextStops::new(&frontend, vec!["STOP".into()]).unwrap();
        assert_eq!(stops.push_billable(9, true).unwrap(), (vec![], false, 0));
        let (pieces, matched, accepted) = stops.finish_billable(Some(99)).unwrap();
        assert!(!matched);
        assert_eq!(
            pieces,
            vec![Piece::Token(9), Piece::Text("ST".into()), Piece::Token(99)]
        );
        assert_eq!(accepted, 1);

        // Logprob silent billable EOS emits Piece::Logprob + empty Piece::Text without Piece::Token and bills 1.
        let mut stops = TextStops::new(&frontend, vec!["STOP".into()]).unwrap();
        stops.track(&frontend);
        let lp = crate::execution::TokenLogprobs {
            token: 8,
            logprob: -0.5,
            top: vec![],
        };
        let (pieces, matched, accepted) = stops.push_logprob_billable(8, lp, true, true).unwrap();
        assert!(!matched);
        assert_eq!(accepted, 1);
        assert_eq!(pieces.len(), 2);
        assert!(matches!(
            pieces[0],
            Piece::Logprob(ref entry)
                if entry.silent
                    && entry.value.token == 8
                    && entry.start == 0
                    && entry.text_offset == 0
        ));
        assert_eq!(pieces[1], Piece::Text(String::new()));
        assert!(pieces.iter().all(|piece| !matches!(piece, Piece::Token(_))));
        assert_eq!(stops.finish_billable(None).unwrap(), (vec![], false, 0));
    }
}
