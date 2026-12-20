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
            let control_token = fixture
                .frontend
                .tokenizer()
                .token_to_id("｜DSML｜");
            vec![ReasoningEndMarker {
                text: "<｜DSML｜".into(),
                kind: ReasoningEndMarkerKind::Dsml {
                    control_token,
                    text_only: false,
                },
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
    run_stop_stream_with_spelling(
        fixture,
        tokens,
        stops,
        reasoning_start,
        reasoning_end_markers,
        true,
    )
}

fn run_stop_stream_with_spelling(
    fixture: &Fixture,
    tokens: &[u32],
    stops: &[&str],
    reasoning_start: Option<bool>,
    reasoning_end_markers: Vec<crate::server::ReasoningEndMarker>,
    reasoning_close_spelling: bool,
) -> StopRun {
    let (sender, receiver) = mpsc::channel();
    let (mut incoming, mut generation) = fixture.incoming(vec![0], (tokens.len() + 8) as u32);
    incoming.prompt.stop_strings = stops.iter().map(|stop| (*stop).to_owned()).collect();
    incoming.prompt.reasoning_start = reasoning_start;
    incoming.prompt.reasoning_end_markers = reasoning_end_markers;
    incoming.prompt.reasoning_close_spelling = reasoning_close_spelling;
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
            &["<eos>", "<think>", "</think>", "｜DSML｜"],
            &["<", " calls>", "tool_calls>"],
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

    for (label, fixture, minimum_generated) in [
        ("terminal-marker", qwen_fixture, 7),
        ("dsml-opener", dsml_fixture, 7),
    ] {
        let token = |name: &str| fixture.frontend.tokenizer().token_to_id(name).unwrap();
        let (b, c, eos) = (token("b"), token("c"), token("<eos>"));
        let mut stream = vec![b, c];
        if label == "terminal-marker" {
            stream.push(token("<tool_call>"));
            stream.push(token("<function=lookup>"));
            stream.push(token("<parameter=n>"));
        } else {
            stream.push(token("<"));
            stream.push(token("｜DSML｜"));
            stream.push(token(" calls>"));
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
fn t035_partial_dsml_controls_runtime_keeps_ordinary_spelling_in_reasoning() {
    use crate::model::contract::{ToolParser, ToolParserKind};
    let fixture = with_tools(
        Fixture::with_template(
            b"a{% mark %}assistant<think>",
            &["<eos>", "<think>", "</thi", "nk>", "｜DSML｜"],
            &["<", " calls>"],
        ),
        ToolParser {
            kind: ToolParserKind::Dsml,
            wrapping_newlines: 0,
            tag_separator: " ".into(),
            open: String::new(),
            close: String::new(),
        },
        vec![],
    );
    let token = |name: &str| fixture.frontend.tokenizer().token_to_id(name).unwrap();
    let close = fixture.frontend.encode("</think>", false).unwrap();
    assert_eq!(
        close.len(),
        2,
        "partial-control fixture must lack a dedicated thinking-end control token"
    );
    let (a, b, c, eos) = (token("a"), token("b"), token("c"), token("<eos>"));
    let mut stream = vec![a];
    stream.extend(close.iter().copied());
    stream.extend([b, c, eos]);
    let markers = configured_reasoning_markers(&fixture);
    assert!(
        matches!(
            markers.as_slice(),
            [crate::server::ReasoningEndMarker {
                kind: crate::server::ReasoningEndMarkerKind::Dsml {
                    control_token: Some(_),
                    text_only: false,
                },
                ..
            }]
        ),
        "fixture must expose the DSML control token as an implicit boundary"
    );
    let run = run_stop_stream_with_spelling(
        &fixture,
        &stream,
        &["bc"],
        Some(true),
        markers,
        false,
    );
    let (generated, _, termination, stop_sequence) = run
        .finished
        .as_ref()
        .expect("partial-control stream must emit a terminal event");
    assert_ne!(
        *termination,
        crate::output::Termination::UserStop,
        "ordinary </think> spelling ended reasoning and exposed a stop: generated={generated}, consumed={}, stop={stop_sequence:?}",
        run.consumed
    );
    assert_eq!(*stop_sequence, None);
    assert!(run.delivered.contains(&close[0]) && run.delivered.contains(&close[1]));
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
            &["<eos>", "<think>", "</think>", "｜DSML｜"],
            &["<", " calls>", "tool_calls>"],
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
    for (label, fixture) in [
        ("terminal-marker", qwen_fixture),
        ("dsml-opener", dsml_fixture),
    ] {
        let token = |name: &str| fixture.frontend.tokenizer().token_to_id(name).unwrap();
        let (b, c, d, think_end, eos) = (
            token("b"),
            token("c"),
            token("d"),
            token("</think>"),
            token("<eos>"),
        );
        let mut stream = Vec::new();
        if label == "terminal-marker" {
            stream.push(token("<tool_call>"));
            stream.push(token("<function=lookup>"));
            stream.push(token("<parameter=n>"));
        } else {
            stream.push(token("<"));
            stream.push(token("｜DSML｜"));
            stream.push(token(" calls>"));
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

struct ProductionStopRun {
    consumed: usize,
    finished: Option<(u32, &'static str, crate::output::Termination, Option<String>)>,
    message: serde_json::Value,
    tracked_logprobs: Vec<u32>,
}

fn deepseek_dsml_fixture(separator: &str) -> Fixture {
    use crate::frontend::{
        Asset, Frontend, FrontendAssets, FrontendSettings, PromptEncoder, TokenizerSettings,
    };
    use crate::model::contract::{ReasoningParser, ReasoningParserKind, ToolParser, ToolParserKind};
    use serde_json::{Map, json};
    use sha2::{Digest, Sha256};
    use tokenizers::{AddedToken, Tokenizer};

    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let mut alphabet: Vec<_> = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet()
        .into_iter()
        .collect();
    alphabet.sort_unstable();
    let model = tokenizers::models::bpe::BPE::builder()
        .vocab_and_merges(
            alphabet
                .into_iter()
                .enumerate()
                .map(|(id, c)| (c.to_string(), id as u32))
                .collect::<tokenizers::models::bpe::Vocab>(),
            vec![],
        )
        .build()
        .unwrap();
    let mut tokenizer = Tokenizer::new(model);
    tokenizer.with_pre_tokenizer(Some(
        tokenizers::pre_tokenizers::byte_level::ByteLevel::new(false, true, false),
    ));
    tokenizer.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
    tokenizer
        .add_special_tokens(
            [
                "<｜begin▁of▁sentence｜>",
                "<｜end▁of▁sentence｜>",
                "<｜System｜>",
                "<｜User｜>",
                "<｜Assistant｜>",
                "<think>",
                "</think>",
                "<｜deepseek_image｜>",
            ]
            .map(|s| AddedToken::from(s, true)),
        )
        .unwrap();
    tokenizer
        .add_tokens([AddedToken::from("｜DSML｜", false)])
        .unwrap();
    let eos_id = tokenizer.token_to_id("<｜end▁of▁sentence｜>").unwrap();
    let image_id = tokenizer.token_to_id("<｜deepseek_image｜>").unwrap();
    let bytes = tokenizer.to_string(false).unwrap();
    let path = std::env::temp_dir().join(format!(
        "flare-runtime-campaign-api-a-{}-{}.json",
        std::process::id(),
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    std::fs::write(&path, &bytes).unwrap();
    let settings: FrontendSettings = serde_json::from_value(json!({
        "prompt_encoder": i32::from(PromptEncoder::DeepseekV41),
        "tokenizer": {},
        "eos_token_ids": [eos_id],
        "image_placeholder_token_id": image_id,
    }))
    .unwrap();
    let frontend = Frontend::load_with_settings(
        FrontendAssets {
            tokenizer: Asset {
                range: None,
                path: path.clone(),
                sha256: format!("{:x}", Sha256::digest(bytes.as_bytes())),
            },
            tokens: TokenizerSettings::default(),
            chat_template: None,
        },
        Map::new(),
        &settings,
    )
    .unwrap();
    std::fs::remove_file(path).unwrap();

    let mut contract = crate::model::testing::metadata();
    contract.frontend = crate::frontend::test_support::contract("deepseek41").frontend;
    // The synthetic execution metadata graphs declare three-axis positions.
    contract.frontend.position_dimensions = 3;
    contract.frontend.tools = Some(ToolParser {
        kind: ToolParserKind::Dsml,
        wrapping_newlines: 0,
        tag_separator: separator.into(),
        open: String::new(),
        close: String::new(),
    });
    contract.frontend.reasoning = Some(ReasoningParser {
        kind: ReasoningParserKind::ThinkTags,
        open: "<think>".into(),
        close: "</think>".into(),
        wrapping_newlines: 0,
        terminal_markers: vec![],
    });
    let mut config = crate::frontend::test_support::model_config(contract);
    config.completion_token_capacity = 64;
    config.max_top_logprobs = 20;
    config.prepared_sequence_tokens = 4096;
    config.model_id = "deepseek-dsml-runtime".into();
    config.identity = [23; 32];
    config.eos_token_ids = vec![eos_id];
    config.max_new_tokens = 192;
    config.limits = SchedulerLimits {
        request_slots: 4,
        max_active: 4,
        max_sequence_tokens: 4096,
        prefill_chunk_size: 4096,
        pages: 64,
        snapshots: 16,
    };
    for graph in &mut config.contract.graphs {
        graph.inputs.retain(|binding| {
            !matches!(
                binding.source,
                crate::model::contract::ValueSource::ImageFeatureIndex
                    | crate::model::contract::ValueSource::ImageFeatureSlot
            )
        });
    }
    Fixture {
        config,
        frontend,
        stop: AtomicBool::new(false),
        metrics: Arc::new(crate::server::metrics::Metrics::new(0, 0, 0, 16)),
    }
}

fn encode_dsml_genuine(frontend: &Frontend, text: &str) -> Vec<u32> {
    let dsml = frontend.tokenizer().token_to_id("｜DSML｜").unwrap();
    let mut ids = Vec::new();
    for (index, part) in text.split("｜DSML｜").enumerate() {
        if index > 0 {
            ids.push(dsml);
        }
        if !part.is_empty() {
            ids.extend(frontend.encode(part, false).unwrap());
        }
    }
    ids
}

fn run_production_stream(
    fixture: &Fixture,
    body: serde_json::Value,
    tokens: &[u32],
) -> ProductionStopRun {
    use crate::output::{Event, OutputPipeline};
    use crate::server::output::{Accumulator, Decoder as OutputDecoder};
    use crate::server::protocol::{Protocol, decode};

    let decoded = decode(Protocol::Chat, body, false).unwrap();
    let delimiters = crate::model::reasoning_delimiter_tokens(
        &fixture.frontend,
        &fixture.config.contract.frontend,
    )
    .unwrap();
    let compiler = crate::grammar::GrammarCompiler::new(
        fixture.frontend.tokenizer(),
        fixture.config.contract.vocabulary,
        &fixture.config.eos_token_ids,
        &delimiters,
    )
    .unwrap();
    let prepared = crate::server::request::prepare_inference(
        &fixture.frontend,
        None,
        &compiler,
        &fixture.config,
        &decoded.request,
        0,
        false,
    )
    .unwrap();
    let crate::server::request::PreparedInference { prompt, output, .. } = prepared;
    assert!(prompt.logprobs, "production regression request must track logprobs");
    let mut decoder = OutputDecoder::<OutputPipeline>::new(
        &fixture.frontend,
        &fixture.config.eos_token_ids,
        output,
    );
    decoder.track_logprobs(&fixture.frontend, false);
    let mut accumulator = Accumulator::new("prepared".into());
    let mut tracked_logprobs = Vec::new();
    let mut finished = None;

    let (sender, receiver) = mpsc::channel();
    let (mut incoming, mut generation) = fixture.incoming(vec![], 0);
    incoming.prompt = prompt;
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    let mut worker = fixture.worker(receiver);
    assert_eq!(
        worker.admit().unwrap(),
        std::ops::ControlFlow::Continue(true)
    );
    let mut drain = |generation: &mut Generation| {
        while let Ok(event) = generation.events.try_recv() {
            let events = match event {
                GenerationEvent::Protocol(pieces) => decoder.push_protocol(pieces).unwrap(),
                GenerationEvent::Token(token) => decoder.push(token).unwrap(),
                GenerationEvent::LogprobToken(value) => decoder.push_logprob(value).unwrap(),
                GenerationEvent::Finished {
                    generated_tokens,
                    reason,
                    termination,
                    stop_sequence,
                    ..
                } => {
                    let events = decoder.finish(termination).unwrap();
                    finished = Some((generated_tokens, reason, termination, stop_sequence));
                    events
                }
                GenerationEvent::ObservedToken { .. } => continue,
                other => panic!("unexpected generation event: {other:?}"),
            };
            for event in &events {
                if let Event::TokenLogprobs(entries) = event {
                    tracked_logprobs.extend(entries.iter().map(|entry| entry.value.token));
                }
            }
            accumulator.apply(events).unwrap();
        }
    };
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
        let slot = lane.request.slot as usize;
        let eos = token.is_some_and(|token| worker.config.eos_token_ids.contains(&token));
        if eos
            && !worker.active[slot]
                .as_ref()
                .unwrap()
                .incoming
                .prompt
                .ignore_eos
        {
            frame.records[slot].status = 2;
        }
        if let Some(token) = token
            && !eos
            && worker.active[slot]
                .as_ref()
                .unwrap()
                .incoming
                .prompt
                .logprobs
        {
            let mut values = vec![vec![None; worker.config.completion_token_capacity]; 4];
            values[slot][0] = Some(crate::execution::TokenLogprobs {
                token,
                logprob: -0.5,
                top: vec![],
            });
            frame.logprobs = Some(values);
        }
        worker.complete(step.kind, frame).unwrap();
        worker.publish().unwrap();
        drain(&mut generation);
    }
    assert!(
        worker.active.iter().all(Option::is_none),
        "request did not terminate after {} generated tokens",
        next
    );
    drain(&mut generation);
    accumulator.finish().unwrap();
    ProductionStopRun {
        consumed: next,
        finished,
        message: accumulator.message(),
        tracked_logprobs,
    }
}

fn production_dsml_body() -> serde_json::Value {
    serde_json::json!({
        "model": "deepseek-dsml-runtime",
        "messages": [{"role": "user", "content": "Find the value in the archive."}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Find a value",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}}
                }
            }
        }],
        "tool_choice": "none",
        "stop": ["STOP", "Z"],
        "logprobs": true,
        "max_completion_tokens": 512,
    })
}

#[test]
fn t035_production_prepared_prompt_dsml_implicit_termination_matches_decoder() {
    use crate::output::Termination;
    for contract_separator in [" ", ""] {
        let fixture = deepseek_dsml_fixture(contract_separator);
        let z = fixture.frontend.tokenizer().token_to_id("Z").unwrap();
        for spelling in [" calls>", "tool_calls>"] {
            let compact = spelling == "tool_calls>";
            let block = if compact {
                "<｜DSML｜tool_calls><｜DSML｜invoke name=\"lookup\"><｜DSML｜parameter name=\"query\" string=\"true\">x</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>"
            } else {
                "<｜DSML｜ calls><｜DSML｜ invoke name=\"lookup\"><｜DSML｜ parameter name=\"query\" string=\"true\">x</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"
            };
            let text = format!("think STOP a{block}VisibleAfter.ZHiddenAfterZ");
            let mut tokens = encode_dsml_genuine(&fixture.frontend, &text);
            tokens.push(fixture.config.eos_token_ids[0]);
            let z_index = tokens.iter().position(|&token| token == z).unwrap();
            let run = run_production_stream(&fixture, production_dsml_body(), &tokens);
            let (_, reason, termination, stop_sequence) = run
                .finished
                .as_ref()
                .expect("prepared stream must emit a terminal event");
            assert_eq!(
                *termination,
                Termination::UserStop,
                "contract={contract_separator:?} spelling={spelling:?} did not stop: generated={}, message={}",
                run.consumed,
                run.message
            );
            assert_eq!(*reason, "stop", "contract={contract_separator:?} spelling={spelling:?}");
            assert_eq!(
                stop_sequence.as_deref(),
                Some("Z"),
                "contract={contract_separator:?} spelling={spelling:?}"
            );
            assert!(
                run.consumed <= z_index + 1,
                "contract={contract_separator:?} spelling={spelling:?}: visible stop did not terminate at its token"
            );
            assert_eq!(
                run.message["reasoning_content"], "think STOP a",
                "contract={contract_separator:?} spelling={spelling:?}"
            );
            assert_eq!(
                run.message["content"], "VisibleAfter.",
                "contract={contract_separator:?} spelling={spelling:?}"
            );
            assert!(run.message.get("tool_calls").is_none());
            assert_eq!(
                run.tracked_logprobs,
                tokens[..z_index],
                "contract={contract_separator:?} spelling={spelling:?}: tracked logprobs diverged"
            );
        }
    }
}

#[test]
fn t035_production_prepared_prompt_ordinary_dsml_spelling_does_not_end_reasoning() {
    use crate::output::Termination;
    let fixture = deepseek_dsml_fixture(" ");
    let dsml = fixture.frontend.tokenizer().token_to_id("｜DSML｜").unwrap();
    let mut tokens = fixture.frontend.encode("think STOP a<", false).unwrap();
    for part in ["｜D", "SML｜"] {
        let ids = fixture.frontend.encode(part, false).unwrap();
        assert!(
            !ids.contains(&dsml),
            "ordinary tokenization unexpectedly used the DSML control token"
        );
        tokens.extend(ids);
    }
    tokens.extend(
        fixture
            .frontend
            .encode(" calls>VisibleAfter.ZHiddenAfterZ", false)
            .unwrap(),
    );
    tokens.push(fixture.config.eos_token_ids[0]);
    let run = run_production_stream(
        &fixture,
        production_dsml_body(),
        &tokens,
    );
    let (_, reason, termination, stop_sequence) = run
        .finished
        .as_ref()
        .expect("ordinary stream must emit a terminal event");
    assert_ne!(
        *termination,
        Termination::UserStop,
        "ordinary DSML tokenization ended reasoning and exposed visible stops: generated={}, stop={stop_sequence:?}",
        run.consumed
    );
    assert_eq!(*reason, "stop");
    assert_eq!(*stop_sequence, None);
    assert_eq!(
        run.message["reasoning_content"],
        "think STOP a<｜DSML｜ calls>VisibleAfter.ZHiddenAfterZ"
    );
    assert!(run.message.get("content").is_none_or(|content| content.is_null()));
    assert!(run.message.get("tool_calls").is_none());
    assert_eq!(
        run.tracked_logprobs,
        tokens[..tokens.len() - 1],
        "ordinary reasoning stream changed tracked token sequence"
    );
}

