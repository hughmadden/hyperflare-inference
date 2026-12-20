/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Campaign API-A runtime stop-string regression: client stop strings must not
//! terminate a thinking response while the matching text is still inside the
//! reasoning channel.

use super::*;

struct StopRun {
    delivered: Vec<u32>,
    finished: Option<(u32, &'static str, crate::output::Termination, Option<String>)>,
    consumed: usize,
}

fn configured_reasoning_markers(fixture: &Fixture) -> Vec<crate::server::ReasoningEndMarker> {
    use crate::model::contract::ToolParserKind;
    use crate::server::{ReasoningEndMarker, ReasoningEndMarkerKind};
    let Some(tools) = fixture.config.contract.frontend.tools.as_ref() else {
        return Vec::new();
    };
    let Some(reasoning) = fixture.config.contract.frontend.reasoning.as_ref() else {
        return Vec::new();
    };
    match tools.kind {
        ToolParserKind::Dsml => {
            let text = if tools.tag_separator == " " {
                "<｜DSML｜ calls>"
            } else {
                "<｜DSML｜tool_calls>"
            };
            let control_token = fixture
                .frontend
                .tokenizer()
                .token_to_id(text)
                .or_else(|| fixture.frontend.tokenizer().token_to_id("｜DSML｜"));
            vec![ReasoningEndMarker {
                text: text.into(),
                kind: ReasoningEndMarkerKind::Dsml { control_token },
            }]
        }
        kind => reasoning
            .terminal_markers
            .iter()
            .map(|marker| ReasoningEndMarker {
                text: marker.clone(),
                kind: ReasoningEndMarkerKind::TaggedTool(kind),
            })
            .collect(),
    }
}

fn run_stop_stream(
    fixture: &Fixture,
    tokens: &[u32],
    stops: &[&str],
    reasoning_start: Option<bool>,
) -> StopRun {
    run_stop_stream_with_markers(
        fixture,
        tokens,
        stops,
        reasoning_start,
        configured_reasoning_markers(fixture),
    )
}

fn run_stop_stream_with_markers(
    fixture: &Fixture,
    tokens: &[u32],
    stops: &[&str],
    reasoning_start: Option<bool>,
    reasoning_end_markers: Vec<crate::server::ReasoningEndMarker>,
) -> StopRun {
    let (sender, receiver) = mpsc::channel();
    let (mut incoming, mut generation) = fixture.incoming(vec![0], (tokens.len() + 8) as u32);
    incoming.prompt.stop_strings = stops.iter().map(|stop| (*stop).to_owned()).collect();
    incoming.prompt.reasoning_start = reasoning_start;
    incoming.prompt.reasoning_end_markers = reasoning_end_markers;
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    let mut worker = fixture.worker(receiver);
    assert_eq!(
        worker.admit().unwrap(),
        std::ops::ControlFlow::Continue(true)
    );

    let mut sequence = 0u64;
    let mut next = 0usize;
    for _ in 0..(tokens.len() + 64) {
        if worker.active.iter().all(Option::is_none) {
            break;
        }
        let step = worker
            .plan()
            .unwrap()
            .0
            .expect("stream worker must make progress");
        sequence += 1;
        worker.reserve_and_pack(&step, Fence(sequence)).unwrap();
        let lane = &step.lanes[0];
        let live = worker.scheduler.request(lane.request).unwrap();
        let generates = matches!(step.kind, GraphKind::Decode | GraphKind::Resume)
            || (step.kind == GraphKind::Prefill
                && lane.start_position + lane.tokens as u64 == live.prompt_tokens as u64);
        let token = if generates {
            let token = tokens
                .get(next)
                .copied()
                .expect("supplied token stream ended before the request finished");
            next += 1;
            Some(token)
        } else {
            None
        };
        let mut frame = completion(&worker, &step, sequence, token);
        if token.is_some_and(|token| worker.config.eos_token_ids.contains(&token))
            && !worker.active[lane.request.slot as usize]
                .as_ref()
                .unwrap()
                .incoming
                .prompt
                .ignore_eos
        {
            frame.records[lane.request.slot as usize].status = 2;
        }
        worker.complete(step.kind, frame).unwrap();
        worker.publish().unwrap();
    }
    assert!(
        worker.active.iter().all(Option::is_none),
        "request did not terminate after {} generated tokens",
        next
    );

    let mut delivered = Vec::new();
    let mut finished = None;
    while let Ok(event) = generation.events.try_recv() {
        match event {
            GenerationEvent::Protocol(pieces) => {
                for piece in pieces {
                    if let crate::output::Piece::Token(token) = piece {
                        delivered.push(token);
                    }
                }
            }
            GenerationEvent::Token(token) => delivered.push(token),
            GenerationEvent::Finished {
                generated_tokens,
                reason,
                termination,
                stop_sequence,
                ..
            } => {
                finished = Some((generated_tokens, reason, termination, stop_sequence));
            }
            GenerationEvent::ObservedToken { .. } | GenerationEvent::LogprobToken(_) => {}
            other => panic!("unexpected generation event: {other:?}"),
        }
    }
    StopRun {
        delivered,
        finished,
        consumed: next,
    }
}

#[test]
fn t035_client_stop_strings_ignore_reasoning_until_visible_content() {
    let fixture = Fixture::reasoning();
    let token = |name: &str| fixture.frontend.tokenizer().token_to_id(name).unwrap();
    let (a, b, c, d) = (token("a"), token("b"), token("c"), token("d"));
    let think_end = token("</think>");
    let eos = token("<eos>");

    // Reasoning text "abc" contains the stop string "bc"; visible content "d"
    // does not. The stop must not terminate the response inside reasoning.
    let reasoning_only = run_stop_stream(
        &fixture,
        &[a, b, c, think_end, d, eos],
        &["bc"],
        Some(true),
    );
    let (generated, _, termination, stop_sequence) = reasoning_only
        .finished
        .as_ref()
        .expect("first stream must emit a terminal event");
    assert_ne!(
        *termination,
        crate::output::Termination::UserStop,
        "stop string inside reasoning terminated generation (generated={generated}, consumed={}, stop={stop_sequence:?})",
        reasoning_only.consumed
    );
    assert_eq!(
        *stop_sequence, None,
        "stop_sequence must not report a reasoning-only match"
    );
    assert!(
        reasoning_only.delivered.contains(&think_end),
        "reasoning close token was never delivered; delivered={:?}",
        reasoning_only.delivered
    );
    assert!(
        reasoning_only.delivered.contains(&d),
        "visible content after reasoning was never delivered; delivered={:?}",
        reasoning_only.delivered
    );

    // The same stop string appearing in visible content after the reasoning
    // close marker still terminates at the visible occurrence, not earlier.
    let visible_match = run_stop_stream(
        &fixture,
        &[a, b, c, think_end, b, c, eos],
        &["bc"],
        Some(true),
    );
    let (generated, _, termination, stop_sequence) = visible_match
        .finished
        .as_ref()
        .expect("second stream must emit a terminal event");
    assert_eq!(
        *termination,
        crate::output::Termination::UserStop,
        "visible stop string after reasoning did not stop generation"
    );
    assert_eq!(stop_sequence.as_deref(), Some("bc"));
    assert!(
        *generated >= 6,
        "stop matched inside reasoning before reaching visible content: generated={generated}, consumed={}, delivered={:?}",
        visible_match.consumed,
        visible_match.delivered
    );
}


fn with_think_tags(mut fixture: Fixture) -> Fixture {
    fixture.config.contract.frontend.reasoning = Some(
        crate::model::contract::ReasoningParser {
            kind: crate::model::contract::ReasoningParserKind::ThinkTags,
            open: "<think>".into(),
            close: "</think>".into(),
            wrapping_newlines: 0,
            terminal_markers: vec![],
        },
    );
    fixture
}

fn with_tools(mut fixture: Fixture, tools: crate::model::contract::ToolParser, terminals: Vec<&str>) -> Fixture {
    fixture.config.contract.frontend.tools = Some(tools);
    fixture.config.contract.frontend.reasoning = Some(
        crate::model::contract::ReasoningParser {
            kind: crate::model::contract::ReasoningParserKind::ThinkTags,
            open: "<think>".into(),
            close: "</think>".into(),
            wrapping_newlines: 0,
            terminal_markers: terminals.into_iter().map(str::to_owned).collect(),
        },
    );
    fixture
}

#[test]
fn t035_split_reasoning_close_marker_reassembles_across_pieces() {
    let fixture = with_think_tags(Fixture::with_template(
        b"{% mark %}{{ messages[0].content }}",
        &["<eos>", "<think>", "</thi", "nk>"],
        &[],
    ));
    let encoded = fixture.frontend.encode("</think>", false).unwrap();
    assert_eq!(
        encoded.len(),
        2,
        "fixture must split the reasoning close marker across two tokens: {encoded:?}"
    );
    let split = encoded.into_iter().map(|id| id as u32).collect::<Vec<_>>();
    let token = |name: &str| fixture.frontend.tokenizer().token_to_id(name).unwrap();
    let (a, b, c, d, eos) = (
        token("a"),
        token("b"),
        token("c"),
        token("d"),
        token("<eos>"),
    );

    let reasoning_only = run_stop_stream(
        &fixture,
        &[a, b, c, split[0], split[1], d, eos],
        &["bc"],
        Some(true),
    );
    let (generated, _, termination, stop_sequence) = reasoning_only
        .finished
        .as_ref()
        .expect("reasoning-only stream must finish");
    assert_ne!(
        *termination,
        crate::output::Termination::UserStop,
        "stop inside reasoning terminated generation (generated={generated}, consumed={}, stop={stop_sequence:?})",
        reasoning_only.consumed
    );
    assert_eq!(*stop_sequence, None);

    let visible_match = run_stop_stream(
        &fixture,
        &[split[0], split[1], b, c, d, eos],
        &["bc"],
        Some(true),
    );
    let (generated, _, termination, stop_sequence) = visible_match
        .finished
        .as_ref()
        .expect("visible stream must finish");
    assert_eq!(
        *termination,
        crate::output::Termination::UserStop,
        "stop after a split reasoning close marker was not applied (generated={generated}, consumed={}, delivered={:?})",
        visible_match.consumed,
        visible_match.delivered
    );
    assert_eq!(stop_sequence.as_deref(), Some("bc"));
}

#[test]
fn t035_literal_close_marker_text_does_not_toggle_single_token_delimiter() {
    let fixture = with_think_tags(Fixture::with_template(
        b"{% mark %}{{ messages[0].content }}",
        &["<eos>", "<think>", "</think>"],
        &["z</think>bc"],
    ));
    let literal = fixture
        .frontend
        .tokenizer()
        .token_to_id("z</think>bc")
        .unwrap();
    let close = fixture
        .frontend
        .tokenizer()
        .token_to_id("</think>")
        .unwrap();
    assert_eq!(
        fixture.frontend.decode(&[literal], false).unwrap(),
        "z</think>bc"
    );
    assert_ne!(literal, close);
    let token = |name: &str| fixture.frontend.tokenizer().token_to_id(name).unwrap();
    let (d, eos) = (token("d"), token("<eos>"));

    let literal_only = run_stop_stream(
        &fixture,
        &[literal, close, d, eos],
        &["bc"],
        Some(true),
    );
    let (generated, _, termination, stop_sequence) = literal_only
        .finished
        .as_ref()
        .expect("literal-marker stream must finish");
    assert_ne!(
        *termination,
        crate::output::Termination::UserStop,
        "literal close marker text prematurely enabled visible stops (generated={generated}, consumed={}, stop={stop_sequence:?})",
        literal_only.consumed
    );
    assert_eq!(*stop_sequence, None);
}

#[test]
fn t035_client_stop_strings_apply_when_generation_starts_visible() {
    let fixture = Fixture::reasoning();
    let token = |name: &str| fixture.frontend.tokenizer().token_to_id(name).unwrap();
    let (a, b, c, eos) = (token("a"), token("b"), token("c"), token("<eos>"));
    let visible_start = run_stop_stream(&fixture, &[a, b, c, eos], &["bc"], Some(false));
    let (_, _, termination, stop_sequence) = visible_start
        .finished
        .as_ref()
        .expect("visible-start stream must finish");
    assert_eq!(
        *termination,
        crate::output::Termination::UserStop,
        "stop string from a visible start was ignored"
    );
    assert_eq!(stop_sequence.as_deref(), Some("bc"));
}

#[test]
fn t035_implicit_reasoning_termination_resumes_client_stops() {
    use crate::model::contract::{ToolParser, ToolParserKind};

    let qwen_fixture = with_tools(
        Fixture::reasoning(),
        ToolParser {
            kind: ToolParserKind::QwenCoder,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
        },
        vec!["<tool_call>"],
    );
    let dsml_fixture = with_tools(
        with_think_tags(Fixture::with_template(
            b"a{% mark %}assistant<think>",
            &["<eos>", "<think>", "</think>", "<｜DSML｜ calls>"],
            &[],
        )),
        ToolParser {
            kind: ToolParserKind::Dsml,
            wrapping_newlines: 0,
            tag_separator: " ".into(),
            open: String::new(),
            close: String::new(),
        },
        vec![],
    );

    for (label, fixture, opener, minimum_generated) in [
        ("terminal-marker", qwen_fixture, "<tool_call>", 7),
        ("dsml-opener", dsml_fixture, "<｜DSML｜ calls>", 5),
    ] {
        let token = |name: &str| fixture.frontend.tokenizer().token_to_id(name).unwrap();
        let (b, c, eos) = (token("b"), token("c"), token("<eos>"));
        let opener = token(opener);
        let mut stream = vec![b, c, opener];
        if label == "terminal-marker" {
            stream.push(token("<function=lookup>"));
            stream.push(token("<parameter=n>"));
        }
        stream.extend([b, c, eos]);
        let run = run_stop_stream(&fixture, &stream, &["bc"], Some(true));
        let (generated, _, termination, stop_sequence) = run
            .finished
            .as_ref()
            .expect("stream must emit a terminal event");
        assert_eq!(
            *termination,
            crate::output::Termination::UserStop,
            "{label}: stop string after implicit reasoning termination was ignored (generated={generated}, consumed={}, stop={stop_sequence:?})",
            run.consumed
        );
        assert_eq!(stop_sequence.as_deref(), Some("bc"), "{label}");
        assert!(
            *generated >= minimum_generated,
            "{label}: stop matched inside reasoning before the implicit boundary (generated={generated}, consumed={}, delivered={:?})",
            run.consumed,
            run.delivered
        );
    }
}

#[test]
fn t035_literal_tool_marker_does_not_end_reasoning_for_client_stops() {
    use crate::model::contract::{ToolParser, ToolParserKind};
    let fixture = with_tools(
        Fixture::reasoning(),
        ToolParser {
            kind: ToolParserKind::QwenCoder,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
        },
        vec!["<tool_call>"],
    );
    let token = |name: &str| fixture.frontend.tokenizer().token_to_id(name).unwrap();
    let (a, b, c, d, think_end, eos) = (
        token("a"),
        token("b"),
        token("c"),
        token("d"),
        token("</think>"),
        token("<eos>"),
    );
    let marker = token("<tool_call>");
    let run = run_stop_stream(
        &fixture,
        &[marker, a, b, c, think_end, d, eos],
        &["bc"],
        Some(true),
    );
    let (generated, _, termination, stop_sequence) = run
        .finished
        .as_ref()
        .expect("literal-marker stream must emit a terminal event");
    assert_ne!(
        *termination,
        crate::output::Termination::UserStop,
        "literal tool marker in reasoning exposed an in-reasoning stop (generated={generated}, consumed={}, stop={stop_sequence:?})",
        run.consumed
    );
    assert_eq!(*stop_sequence, None);
    assert!(
        run.delivered.contains(&think_end),
        "literal marker closed reasoning before the explicit close token; delivered={:?}",
        run.delivered
    );
}

#[test]
fn t035_inactive_tool_markers_do_not_end_reasoning_for_client_stops() {
    use crate::model::contract::{ToolParser, ToolParserKind};
    let qwen_fixture = with_tools(
        Fixture::reasoning(),
        ToolParser {
            kind: ToolParserKind::QwenCoder,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
        },
        vec!["<tool_call>"],
    );
    let dsml_fixture = with_tools(
        with_think_tags(Fixture::with_template(
            b"a{% mark %}assistant<think>",
            &["<eos>", "<think>", "</think>", "<｜DSML｜ calls>"],
            &[],
        )),
        ToolParser {
            kind: ToolParserKind::Dsml,
            wrapping_newlines: 0,
            tag_separator: " ".into(),
            open: String::new(),
            close: String::new(),
        },
        vec![],
    );
    for (label, fixture, opener) in [
        ("terminal-marker", qwen_fixture, "<tool_call>"),
        ("dsml-opener", dsml_fixture, "<｜DSML｜ calls>"),
    ] {
        let token = |name: &str| fixture.frontend.tokenizer().token_to_id(name).unwrap();
        let (b, c, d, think_end, eos) = (
            token("b"),
            token("c"),
            token("d"),
            token("</think>"),
            token("<eos>"),
        );
        let opener = token(opener);
        let mut stream = vec![opener];
        if label == "terminal-marker" {
            stream.push(token("<function=lookup>"));
            stream.push(token("<parameter=n>"));
        }
        stream.extend([b, c, think_end, d, eos]);
        let run = run_stop_stream_with_markers(
            &fixture,
            &stream,
            &["bc"],
            Some(true),
            Vec::new(),
        );
        let (generated, _, termination, stop_sequence) = run
            .finished
            .as_ref()
            .expect("inactive-marker stream must emit a terminal event");
        assert_ne!(
            *termination,
            crate::output::Termination::UserStop,
            "{label}: inactive tool marker exposed an in-reasoning stop (generated={generated}, consumed={}, stop={stop_sequence:?})",
            run.consumed
        );
        assert_eq!(*stop_sequence, None, "{label}");
        assert!(
            run.delivered.contains(&think_end),
            "{label}: inactive marker closed reasoning before the explicit close token; delivered={:?}",
            run.delivered
        );
    }
}
