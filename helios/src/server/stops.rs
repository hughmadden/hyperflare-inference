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
        })
    }
    pub fn push(&mut self, token: u32) -> (Vec<u32>, bool) {
        self.held.push(token);
        if let Some(length) = self
            .sequences
            .iter()
            .filter(|sequence| self.held.ends_with(sequence))
            .map(Vec::len)
            .max()
        {
            let visible = self.held.drain(..self.held.len() - length).collect();
            self.held.clear();
            return (visible, true);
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
        (self.held.drain(..self.held.len() - retain).collect(), false)
    }
    pub fn finish(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.held)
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
struct SpanToken {
    token: u32,
    start: usize,
    end: usize,
}

struct Span {
    tokens: Vec<SpanToken>,
    text: String,
    entries: Vec<(usize, super::token_spans::ReturnedLogprob)>,
}

fn append_span(
    text: &mut String,
    tokens: &mut Vec<SpanToken>,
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
    let mut straddling = Vec::new();
    for mut token in span.tokens.drain(..) {
        if token.end <= cut {
            prefix_tokens.push(token);
        } else {
            if token.start < cut {
                straddling.push(token.start);
                token.start = 0;
                token.end = token.end.saturating_sub(cut);
            } else {
                token.start -= cut;
                token.end -= cut;
            }
            tail_tokens.push(token);
        }
    }
    let mut prefix_entries = Vec::new();
    let mut tail_entries = Vec::new();
    for (start, entry) in span.entries.drain(..) {
        if start >= cut {
            tail_entries.push((start - cut, entry));
        } else if straddling.contains(&start) {
            tail_entries.push((0, entry));
        } else {
            prefix_entries.push((start, entry));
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
                if token.token != control_token {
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
    decoder: crate::frontend::IncrementalDecoder<'a>,
    tracked: Option<super::token_spans::TokenSpans<'a>>,
    pending_entries: Vec<(usize, super::token_spans::ReturnedLogprob)>,
    stops: StringStops,
    pending_tokens: Vec<SpanToken>,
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
            decoder: frontend.incremental_decoder(false),
            tracked: None,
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
    pub fn track(&mut self, frontend: &'a crate::frontend::Frontend) {
        self.tracked = Some(super::token_spans::TokenSpans::new(frontend));
    }
    pub fn push_logprob(
        &mut self,
        token: u32,
        value: crate::execution::TokenLogprobs,
        silent: bool,
    ) -> Result<(Vec<crate::output::Piece>, bool)> {
        self.push_tracked(token, Some(value), silent)
    }
    fn push_tracked(
        &mut self,
        token: u32,
        value: Option<crate::execution::TokenLogprobs>,
        silent: bool,
    ) -> Result<(Vec<crate::output::Piece>, bool)> {
        let tracked = self
            .tracked
            .as_mut()
            .ok_or("logprob stop decoder was not initialized")?;
        let span = if silent {
            tracked.silent(token, value)
        } else {
            tracked.push(token, value)?
        };
        Ok(span.map_or((vec![], false), |span| self.accept_span(span, false)))
    }
    fn accept_span(&mut self, span: super::token_spans::Span, finish: bool) -> (Vec<crate::output::Piece>, bool) {
        let text_len = span.text.len();
        let silent = !span.tokens.is_empty()
            && span.tokens.iter().all(|token| token.logprob.as_ref().is_some_and(|e| e.silent));
        let count = span.tokens.len();
        let mut tokens = Vec::with_capacity(count);
        let mut entries = Vec::new();
        for index in 0..count {
            let token = &span.tokens[index];
            let start = token.start.min(text_len);
            let end = span.tokens[index + 1..]
                .iter()
                .find(|next| next.start > start)
                .map_or(text_len, |next| next.start)
                .min(text_len);
            if let Some(entry) = &token.logprob {
                entries.push((start, entry.clone()));
            }
            tokens.push(SpanToken {
                token: token.token,
                start,
                end,
            });
        }
        let internal = Span {
            tokens,
            text: span.text,
            entries,
        };
        if self.reasoning_open
            && self
                .reasoning_close_token
                .is_some_and(|close| internal.tokens.iter().any(|token| token.token == close))
        {
            let mut pieces = Vec::new();
            // An explicit close token ends reasoning even when an earlier span is
            // held behind a possible implicit opener prefix.
            self.flush_reasoning_hold(&mut pieces);
            self.reasoning_open = false;
            let cut = internal
                .tokens
                .iter()
                .filter(|token| {
                    self.reasoning_close_token
                        .is_some_and(|close| token.token == close)
                })
                .map(|token| token.end)
                .max()
                .unwrap_or(internal.text.len())
                .min(internal.text.len());
            if cut < internal.text.len() {
                let (prefix, tail) = split_span(internal, cut);
                if !prefix.text.is_empty() || !prefix.tokens.is_empty() {
                    self.push_unscanned_span(prefix, &mut pieces);
                }
                self.pending_tokens = tail.tokens;
                self.pending_entries = tail.entries;
                let (more, matched) = self.accept_text(tail.text, finish);
                pieces.extend(more);
                return (pieces, matched);
            }
            self.pending_tokens.extend(internal.tokens);
            self.pending_entries.extend(internal.entries);
            if silent && internal.text.is_empty() {
                self.spans.push_back(Span {
                    tokens: std::mem::take(&mut self.pending_tokens),
                    entries: std::mem::take(&mut self.pending_entries),
                    text: String::new(),
                });
            }
            pieces.extend(self.accept_unscanned(internal.text));
            return (pieces, false);
        }
        self.pending_tokens.extend(internal.tokens);
        self.pending_entries.extend(internal.entries);
        if silent && internal.text.is_empty() {
            self.spans.push_back(Span {
                tokens: std::mem::take(&mut self.pending_tokens),
                entries: std::mem::take(&mut self.pending_entries),
                text: String::new(),
            });
        }
        self.accept_text(internal.text, finish)
    }
    pub fn push(&mut self, token: u32) -> Result<(Vec<crate::output::Piece>, bool)> {
        if self.tracked.is_some() {
            return self.push_tracked(token, None, false);
        }
        self.pending_tokens.push(SpanToken {
            token,
            start: 0,
            end: 0,
        });
        let text = self.decoder.push(&[token])?.unwrap_or_default();
        if !text.is_empty() {
            for pending in &mut self.pending_tokens {
                pending.start = 0;
                pending.end = text.len();
            }
        }
        if self.reasoning_open && self.reasoning_close_token == Some(token) {
            self.reasoning_open = false;
            let mut pieces = Vec::new();
            // An explicit close token ends reasoning even when an earlier span is
            // held behind a possible implicit opener prefix.
            self.flush_reasoning_hold(&mut pieces);
            pieces.extend(self.accept_unscanned(text));
            return Ok((pieces, false));
        }
        Ok(self.accept_text(text, false))
    }
    pub fn finish(&mut self, eos: Option<u32>) -> Result<(Vec<crate::output::Piece>, bool)> {
        let (mut pieces, matched) = if let Some(tracked) = &mut self.tracked {
            let span = tracked.finish()?;
            self.accept_span(span, true)
        } else {
            let text = self.decoder.finish()?;
            self.accept_text(text, true)
        };
        if !matched {
            pieces.extend(self.pending_entries.drain(..).map(|(_, entry)| crate::output::Piece::Logprob(entry)));
            pieces.extend(
                self.pending_tokens
                    .drain(..)
                    .map(|token| crate::output::Piece::Token(token.token)),
            );
            pieces.extend(eos.map(crate::output::Piece::Token));
        }
        Ok((pieces, matched))
    }
    fn release_spans(&mut self, pieces: &mut Vec<crate::output::Piece>) {
        use crate::output::Piece;
        while self
            .spans
            .front()
            .is_some_and(|span| span.text.len() <= self.visible_bytes)
        {
            let span = self.spans.pop_front().unwrap();
            self.visible_bytes -= span.text.len();
            pieces.extend(span.entries.into_iter().map(|(_, entry)| Piece::Logprob(entry)));
            pieces.extend(span.tokens.into_iter().map(|token| Piece::Token(token.token)));
            pieces.push(Piece::Text(span.text));
        }
    }
    fn push_unscanned_span(&mut self, span: Span, pieces: &mut Vec<crate::output::Piece>) {
        let length = span.text.len();
        self.spans.push_back(span);
        self.visible_bytes += length;
        self.release_spans(pieces);
    }
    fn accept_unscanned(&mut self, text: String) -> Vec<crate::output::Piece> {
        let mut pieces = Vec::new();
        if !text.is_empty() {
            let span = Span {
                tokens: std::mem::take(&mut self.pending_tokens),
                entries: std::mem::take(&mut self.pending_entries),
                text,
            };
            self.push_unscanned_span(span, &mut pieces);
        } else {
            self.release_spans(&mut pieces);
        }
        pieces
    }
    fn flush_reasoning_hold(&mut self, pieces: &mut Vec<crate::output::Piece>) {
        self.reasoning_text.clear();
        while let Some(span) = self.reasoning_hold.pop_front() {
            self.push_unscanned_span(span, pieces);
        }
    }
    fn accept_text(&mut self, text: String, finish: bool) -> (Vec<crate::output::Piece>, bool) {
        use crate::output::Piece;
        if self.reasoning_open {
            if self.reasoning_close_token.is_some() && self.reasoning_end_markers.is_empty() {
                // Single-token reasoning delimiters toggle only on that token ID;
                // ordinary text that spells the marker never ends reasoning.
                return (self.accept_unscanned(text), false);
            }
            if self.reasoning_close_token.is_none()
                && !self.reasoning_close_spelling
                && self.reasoning_end_markers.is_empty()
            {
                // PlainTokens presentation requires a special-token thinking-end
                // segment; an ordinary spelling cannot close reasoning.
                return (self.accept_unscanned(text), false);
            }
            if self.reasoning_close.is_none() && self.reasoning_end_markers.is_empty() {
                return (self.accept_unscanned(text), false);
            }
            if !text.is_empty() {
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
                let mut tail = String::new();
                let mut tail_tokens = Vec::new();
                let mut tail_entries = Vec::new();
                let mut offset = 0usize;
                while let Some(span) = self.reasoning_hold.pop_front() {
                    let span_end = offset + span.text.len();
                    if span_end <= end {
                        offset = span_end;
                        self.push_unscanned_span(span, &mut pieces);
                    } else {
                        let cut = end.saturating_sub(offset).min(span.text.len());
                        if cut > 0 {
                            let (prefix, tail_span) = split_span(span, cut);
                            if !prefix.text.is_empty() || !prefix.tokens.is_empty() {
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
                let (more, matched) = self.accept_text(tail, finish);
                pieces.extend(more);
                return (pieces, matched);
            }
            if finish {
                let mut pieces = Vec::new();
                self.flush_reasoning_hold(&mut pieces);
                return (pieces, false);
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
            let mut release = 0usize;
            while let Some(front) = self.reasoning_hold.front() {
                let front_len = front.text.len();
                if release + front_len <= keep_from {
                    let span = self.reasoning_hold.pop_front().unwrap();
                    release += front_len;
                    self.push_unscanned_span(span, &mut pieces);
                } else if release < keep_from
                    && front_len > crate::output::tagged::MAX_UNDECIDED_HEADER_BYTES
                {
                    // Split only an oversized straddling piece so retained state stays
                    // bounded while ordinary token spans keep their whole-piece flush.
                    let cut = keep_from - release;
                    let span = self.reasoning_hold.pop_front().unwrap();
                    let (prefix, tail) = split_span(span, cut);
                    if !prefix.text.is_empty() || !prefix.tokens.is_empty() {
                        self.push_unscanned_span(prefix, &mut pieces);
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
            return (pieces, false);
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
        self.release_spans(&mut pieces);
        if matched {
            // A clipped token cannot act as a whole-token protocol control.
            if let Some(span) = self.spans.front() {
                let mut discarded = false;
                for (start, entry) in &span.entries {
                    if *start < self.visible_bytes || (entry.silent && !discarded) {
                        pieces.push(Piece::Logprob(entry.clone()));
                    } else {
                        discarded = true;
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
        (pieces, matched)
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
            "ST", "OP", "<0xEF>", "<0xBF>", "<0xBD>",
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
}
