/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

#![cfg(feature = "server")]

use flare_helios::{
    model::PreparedContract,
    output::{Event, Input, OutputConfig, OutputPipeline, Termination, tagged::OutputStart},
};
use serde_json::{Map, Value, json};

const TOOLS: &[&str] = &["write_file", "http_request", "read_file", "lookup", "get_weather", "render"];

fn pipeline(spaced: bool, start: OutputStart, tools: Vec<Value>) -> OutputPipeline {
    let contract: PreparedContract = serde_json::from_str(if spaced {
        include_str!("support/contracts/deepseek41.json")
    } else {
        include_str!("support/contracts/deepseek4.json")
    })
    .unwrap();
    OutputPipeline::new(OutputConfig {
        syntax: contract.frontend,
        control_tokens: vec![],
        content: flare_helios::output::tagged::OutputConfig {
            structured: false,
            start,
            tools,
        },
    })
}

fn tools() -> Vec<Value> {
    TOOLS
        .iter()
        .map(|name| json!({"type":"function","function":{"name":name}}))
        .collect()
}

#[derive(Debug, Default, PartialEq, Eq)]
struct Parsed {
    content: String,
    reasoning: String,
    calls: Vec<(String, String)>,
    ended: usize,
}

impl Parsed {
    fn event(&mut self, event: Event) {
        match event {
            Event::TokenLogprobs(_) | Event::ContentLogprobs(_) => {}
            Event::Content(text) => self.content.push_str(&text),
            Event::Reasoning(text) => self.reasoning.push_str(&text),
            Event::ToolBegin { name, .. } => self.calls.push((name, String::new())),
            Event::ToolArguments { index, text } => self.calls[index].1.push_str(&text),
            Event::ToolEnd { index } => {
                assert_eq!(index, self.ended);
                self.ended += 1;
            }
        }
    }

    fn arguments(&self) -> Vec<Value> {
        self.calls
            .iter()
            .map(|(_, args)| serde_json::from_str(args).expect("arguments are JSON"))
            .collect()
    }

    fn call_arguments(&self, name: &str) -> Vec<Value> {
        self.calls
            .iter()
            .filter(|(call, _)| call == name)
            .map(|(_, args)| serde_json::from_str(args).expect("arguments are JSON"))
            .collect()
    }
}

fn run(
    chunks: &[&str],
    spaced: bool,
    start: OutputStart,
    end: Termination,
) -> flare_helios::Result<Parsed> {
    let mut output = pipeline(spaced, start, tools());
    let mut parsed = Parsed::default();
    for text in chunks {
        for event in output.push(Input::Text(text))? {
            parsed.event(event);
        }
    }
    for event in output.finish(end)? {
        parsed.event(event);
    }
    Ok(parsed)
}

fn whole(text: &str, spaced: bool) -> flare_helios::Result<Parsed> {
    run(&[text], spaced, OutputStart::Content, Termination::Eos)
}

fn characters(text: &str) -> Vec<&str> {
    text.char_indices()
        .map(|(at, character)| &text[at..at + character.len_utf8()])
        .collect()
}

/// Parse whole and split at every UTF-8 character boundary, returning the whole
/// result only after the split parses agree on content, calls and endings.
fn whole_and_chars(text: &str, spaced: bool) -> flare_helios::Result<Parsed> {
    let delta = whole(text, spaced)?;
    let chars = characters(text);
    let split = run(&chars, spaced, OutputStart::Content, Termination::Eos)?;
    assert_eq!(delta, split, "whole and character-split parses disagree");
    for split_at in text
        .char_indices()
        .map(|(at, _)| at)
        .chain([text.len()])
    {
        let two = run(
            &[&text[..split_at], &text[split_at..]],
            spaced,
            OutputStart::Content,
            Termination::Eos,
        )?;
        assert_eq!(delta, two, "split at {split_at} disagrees");
    }
    Ok(delta)
}

/// A malformed call block is expected to be rejected: either the parser returns
/// an error or it completes with no tool calls. Returning any call violates it.
fn rejected(result: flare_helios::Result<Parsed>) -> bool {
    match result {
        Err(_) => true,
        Ok(parsed) => parsed.calls.is_empty(),
    }
}

fn block_tags(spaced: bool) -> (&'static str, &'static str) {
    if spaced {
        ("<｜DSML｜ calls>", "</｜DSML｜ calls>")
    } else {
        ("<｜DSML｜tool_calls>", "</｜DSML｜tool_calls>")
    }
}

#[cfg(feature = "frontend")]
fn t043_frontend(
    encoder: flare_helios::frontend::PromptEncoder,
    grounding_tokens: &[&str],
) -> flare_helios::frontend::Frontend {
    use flare_helios::frontend::{
        Asset, Frontend, FrontendAssets, FrontendSettings, TokenizerSettings,
    };
    use sha2::{Digest, Sha256};
    use tokenizers::{AddedToken, Tokenizer};

    let model = tokenizers::models::wordlevel::WordLevel::builder()
        .vocab([("[UNK]".into(), 0)].into_iter().collect())
        .unk_token("[UNK]".into())
        .build()
        .unwrap();
    let mut tokenizer = Tokenizer::new(model);
    tokenizer.with_pre_tokenizer(Some(tokenizers::pre_tokenizers::whitespace::Whitespace));
    let controls = [
        "<｜begin▁of▁sentence｜>",
        "<｜System｜>",
        "<｜User｜>",
        "<｜Assistant｜>",
        "<think>",
        "</think>",
        "<｜end▁of▁sentence｜>",
        "<｜deepseek_image｜>",
        "｜DSML｜",
    ];
    let mut tokens: Vec<String> = controls.iter().map(|token| (*token).to_owned()).collect();
    tokens.extend(grounding_tokens.iter().map(|token| (*token).to_owned()));
    tokenizer
        .add_special_tokens(tokens.iter().map(|token| AddedToken::from(token.clone(), true)))
        .unwrap();
    let bytes = tokenizer.to_string(false).unwrap().into_bytes();
    let path = std::env::temp_dir().join(format!(
        "flare-campaign-dsml-{}-{:?}.json",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::write(&path, &bytes).unwrap();
    let settings: FrontendSettings = serde_json::from_value(json!({
        "tokenizer": {},
        "eos_token_ids": [],
        "prompt_encoder": i32::from(encoder),
        "image_placeholder_token_id": null,
        "template_encoding": 0
    }))
    .unwrap();
    let frontend = Frontend::load_with_settings(
        FrontendAssets {
            tokenizer: Asset {
                path: path.clone(),
                sha256: format!("{:x}", Sha256::digest(&bytes)),
                range: None,
            },
            tokens: TokenizerSettings::default(),
            chat_template: None,
        },
        Map::new(),
        &settings,
    );
    std::fs::remove_file(path).unwrap();
    frontend.unwrap()
}

#[cfg(feature = "frontend")]
fn grounding_id_count(
    frontend: &flare_helios::frontend::Frontend,
    prompt: &flare_helios::frontend::RenderedPrompt,
    marker: &str,
) -> usize {
    let id = frontend
        .tokenizer()
        .token_to_id(marker)
        .unwrap_or_else(|| panic!("synthetic tokenizer lacks {marker}"));
    prompt.token_ids.iter().filter(|&&t| t == id).count()
}

#[test]
fn t043_replayed_tool_call_arguments_preserve_grounding_token_ids() {
    use flare_helios::frontend::PromptEncoder;

    let grounding = [
        "<｜ref｜>",
        "<｜/ref｜>",
        "<｜box｜>",
        "<｜/box｜>",
        "<｜point｜>",
        "<｜/point｜>",
        "<｜polygon｜>",
        "<｜/polygon｜>",
    ];
    let arguments = json!({
        "<｜ref｜>item<｜/ref｜>": "<｜box｜>target<｜/box｜>",
        "nested": {
            "<｜point｜>2<｜/point｜>": ["<｜polygon｜>3<｜/polygon｜>"]
        }
    })
    .to_string();
    let messages = [
        json!({"role": "user", "content": "Locate the highlighted item."}),
        json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": {"name": "locate", "arguments": arguments}
            }]
        }),
        json!({"role": "tool", "tool_call_id": "call_1", "content": "ok"}),
        json!({"role": "user", "content": "Continue."}),
    ];
    let options = json!({"enable_thinking": false});
    for encoder in [PromptEncoder::DeepseekV4, PromptEncoder::DeepseekV41] {
        let frontend = t043_frontend(encoder, &grounding);
        let prompt = frontend
            .render_chat(&messages, options.as_object().unwrap())
            .unwrap();

        // Every grounding marker is present in the rendered DSML argument text.
        assert!(prompt.text.contains("name=\"<｜ref｜>item<｜/ref｜>\""));
        assert!(prompt.text.contains("string=\"true\"><｜box｜>target<｜/box｜>"));

        // The rendered special token IDs, not plain BPE/character IDs, must carry
        // each marker in the replayed tool-call arguments (PR #3/#4, vLLM #74951).
        // Each grounding marker appears once across the argument keys and values.
        for marker in grounding {
            assert_eq!(
                grounding_id_count(&frontend, &prompt, marker),
                1,
                "{encoder:?}: grounding marker {marker} must appear once in encoded tool arguments; \
                 rendered prompt snippet: {:?}",
                prompt.text
            );
        }
        assert_eq!(frontend.prompt_encoder(), encoder);
    }
}

#[test]
fn t043b_grounding_matching_is_limited_to_replayed_tool_arguments() {
    use flare_helios::frontend::PromptEncoder;

    let grounding = [
        "<｜ref｜>",
        "<｜/ref｜>",
        "<｜box｜>",
        "<｜/box｜>",
        "<｜point｜>",
        "<｜/point｜>",
        "<｜polygon｜>",
        "<｜/polygon｜>",
    ];
    let arguments = json!({
        "<｜point｜>key": "value<｜/point｜>",
        "plain": "ok"
    })
    .to_string();
    let messages = [
        json!({"role": "user", "content": "User prose has <｜ref｜> literally."}),
        json!({
            "role": "assistant",
            "content": "Assistant <｜/ref｜> prose.",
            "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": {"name": "fn_<｜box｜>_<｜/box｜>", "arguments": arguments}
            }]
        }),
        json!({"role": "tool", "tool_call_id": "call_1", "content": "Tool ignores <｜polygon｜> result."}),
    ];
    let options = json!({"enable_thinking": false});
    for encoder in [PromptEncoder::DeepseekV4, PromptEncoder::DeepseekV41] {
        let frontend = t043_frontend(encoder, &grounding);
        let prompt = frontend
            .render_chat(&messages, options.as_object().unwrap())
            .unwrap();
        // Dependency rendering still marks grounding tokens in assistant prose.
        assert_eq!(grounding_id_count(&frontend, &prompt, "<｜/ref｜>"), 1);
        // Only replayed argument keys and values gain special-token marking.
        assert_eq!(grounding_id_count(&frontend, &prompt, "<｜point｜>"), 1);
        assert_eq!(grounding_id_count(&frontend, &prompt, "<｜/point｜>"), 1);
        for (label, marker) in [
            ("user text", "<｜ref｜>"),
            ("function name closing", "<｜/box｜>"),
            ("function name opening", "<｜box｜>"),
            ("tool result", "<｜polygon｜>"),
        ] {
            assert_eq!(
                grounding_id_count(&frontend, &prompt, marker),
                0,
                "{encoder:?}: {label} marker {marker} must remain plain text: {:?}",
                prompt.text
            );
        }
    }
}

#[test]
#[ignore = "BLOCKED: DSF-B044/B045 require upstream deepseek-recipe parser fix and approved pin bump"]
fn t044a_unspaced_function_calls_and_nested_markup() {
    let note = "# DSML parsing notes\n\nA tool block:\n<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"read_file\">\n<｜DSML｜parameter name=\"path\" string=\"true\">ops/index.md</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜function_calls>\n\nA malformed header such as `<｜DSML｜invoke name=\"probe\"` (no closing bracket) must not swallow the block.";
    let unspaced_fc = format!(
        "<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"write_file\">\n<｜DSML｜parameter name=\"path\" string=\"true\">notes/dsml-parsing.md</｜DSML｜parameter>\n<｜DSML｜parameter name=\"content\" string=\"true\">{note}</｜DSML｜parameter>\n</｜DSML｜invoke>\n<｜DSML｜invoke name=\"http_request\">\n<｜DSML｜parameter name=\"headers\" string=\"false\">{{\"X-Trace-Header\":\"<｜DSML｜invoke name=\\\"probe\\\"\"}}</｜DSML｜parameter>\n<｜DSML｜parameter name=\"body\" string=\"true\">{note}</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜function_calls>"
    );
    for spaced in [false, true] {
        let parsed = whole_and_chars(&unspaced_fc, spaced).unwrap();
        assert_eq!(parsed.content, "");
        assert_eq!(parsed.calls.len(), 2, "calls: {:?}", parsed.calls);
        assert_eq!(parsed.ended, 2);
        assert_eq!(
            parsed.arguments(),
            vec![
                json!({"path": "notes/dsml-parsing.md", "content": note}),
                json!({
                    "headers": {"X-Trace-Header": "<｜DSML｜invoke name=\"probe\""},
                    "body": note
                }),
            ]
        );
    }

    for spaced in [false, true] {
        let s = if spaced { " " } else { "" };
        let (open, close) = block_tags(spaced);
        let inner = format!(
            "Example:\n{open}\n<｜DSML｜{s}invoke name=\"read_file\">\n<｜DSML｜{s}parameter name=\"path\" string=\"true\">ops/index.md</｜DSML｜{s}parameter>\n</｜DSML｜{s}invoke>\n{close}\nMalformed: <｜DSML｜{s}invoke name=\"probe\" trailing"
        );
        let text = format!(
            "{open}\n<｜DSML｜{s}invoke name=\"write_file\">\n<｜DSML｜{s}parameter name=\"path\" string=\"true\">a.md</｜DSML｜{s}parameter>\n<｜DSML｜{s}parameter name=\"content\" string=\"true\">{inner}</｜DSML｜{s}parameter>\n</｜DSML｜{s}invoke>\n<｜DSML｜{s}invoke name=\"http_request\">\n<｜DSML｜{s}parameter name=\"headers\" string=\"false\">{{\"X-Trace-Header\":\"<｜DSML｜invoke name=\\\"probe\\\"\"}}</｜DSML｜{s}parameter>\n<｜DSML｜{s}parameter name=\"body\" string=\"true\">{inner}</｜DSML｜{s}parameter>\n</｜DSML｜{s}invoke>\n{close}"
        );
        let parsed = whole_and_chars(&text, spaced).unwrap();
        assert_eq!(parsed.content, "");
        assert_eq!(parsed.calls.len(), 2, "spaced={spaced}: {:?}", parsed.calls);
        assert_eq!(parsed.ended, 2);
        assert_eq!(
            parsed.arguments(),
            vec![
                json!({"path": "a.md", "content": inner}),
                json!({
                    "headers": {"X-Trace-Header": "<｜DSML｜invoke name=\"probe\""},
                    "body": inner
                }),
            ],
            "spaced={spaced}"
        );
    }

    // A quoted, unclosed DSML opener inside a string argument still closes at
    // the outer parameter closer.
    let quoted = "<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"write_file\">\n<｜DSML｜parameter name=\"path\" string=\"true\">doc.md</｜DSML｜parameter>\n<｜DSML｜parameter name=\"content\" string=\"true\">Starts with <｜DSML｜function_calls> and <｜DSML｜invoke name=\"x\">.</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜function_calls>";
    for spaced in [false, true] {
        let parsed = whole_and_chars(quoted, spaced).unwrap();
        assert_eq!(parsed.content, "");
        assert_eq!(parsed.calls.len(), 1);
        assert_eq!(
            parsed.arguments(),
            vec![json!({
                "path": "doc.md",
                "content": "Starts with <｜DSML｜function_calls> and <｜DSML｜invoke name=\"x\">."
            })]
        );
    }

    // A function_calls block with spaced parameter tags is accepted too, and a
    // well-formed call inside accepts every split.
    for text in [
        "<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"lookup\">\n<｜DSML｜ parameter name=\"q\" string=\"true\">hi</｜DSML｜ parameter>\n</｜DSML｜invoke>\n</｜DSML｜function_calls>",
        "<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"lookup\">\n<｜DSML｜parameter name=\"q\" string=\"true\">hi</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜function_calls>",
    ] {
        let parsed = whole_and_chars(text, false).unwrap();
        assert_eq!(parsed.calls.len(), 1);
        assert_eq!(parsed.arguments(), vec![json!({"q": "hi"})]);
    }
}

#[test]
#[ignore = "BLOCKED: DSF-B044/B045 require upstream deepseek-recipe parser fix and approved pin bump"]
fn t044b_literal_closing_block_tag_inside_string_arguments() {
    for spaced in [false, true] {
        let s = if spaced { " " } else { "" };
        let (open, close) = block_tags(spaced);
        let literal = format!("before {close} mid </｜DSML｜tool_calls> after");
        let text = format!(
            "{open}\n<｜DSML｜{s}invoke name=\"lookup\">\n<｜DSML｜{s}parameter name=\"query\" string=\"true\">{literal}</｜DSML｜{s}parameter>\n</｜DSML｜{s}invoke>\n{close}"
        );
        let parsed = whole_and_chars(&text, spaced).unwrap();
        assert_eq!(parsed.content, "");
        assert_eq!(parsed.calls.len(), 1, "spaced={spaced}");
        assert_eq!(
            parsed.arguments(),
            vec![json!({"query": literal})],
            "spaced={spaced}: literal closing block tag must stay argument text"
        );
    }
}

#[test]
#[ignore = "BLOCKED: DSF-B044/B045 require upstream deepseek-recipe parser fix and approved pin bump"]
fn t044c_dsml_close_marker_inside_json_string_argument() {
    for spaced in [false, true] {
        let s = if spaced { " " } else { "" };
        let (open, close) = block_tags(spaced);
        let value = format!(
            "{{\"text\":\"a </｜DSML｜{s}parameter> b\", \"nested\":\"<｜DSML｜{s}parameter name=\\\"x\\\" string=\\\"true\\\">\"}}"
        );
        let text = format!(
            "{open}\n<｜DSML｜{s}invoke name=\"lookup\">\n<｜DSML｜{s}parameter name=\"body\" string=\"false\">{value}</｜DSML｜{s}parameter>\n</｜DSML｜{s}invoke>\n{close}"
        );
        let parsed = whole_and_chars(&text, spaced).unwrap();
        assert_eq!(parsed.content, "");
        assert_eq!(parsed.calls.len(), 1, "spaced={spaced}");
        assert_eq!(
            parsed.arguments(),
            vec![json!({
                "body": {
                    "text": format!("a </｜DSML｜{s}parameter> b"),
                    "nested": format!("<｜DSML｜{s}parameter name=\"x\" string=\"true\">")
                }
            })],
            "spaced={spaced}: DSML close marker inside JSON string must stay data"
        );
    }
}

#[test]
#[ignore = "BLOCKED: DSF-B044/B045 require upstream deepseek-recipe parser fix and approved pin bump"]
fn t044d_json_style_parameter_opener_is_skipped_and_following_parameters_kept() {
    for spaced in [false, true] {
        let s = if spaced { " " } else { "" };
        let (open, close) = block_tags(spaced);
        let text = format!(
            "{open}\n<｜DSML｜{s}invoke name=\"render\">\n<｜DSML｜{s}parameter name=\"title\" string=\"true\">t</｜DSML｜{s}parameter>\n<｜DSML｜{s}parameter name=\"headline\": {{\"field\":\"cards\",\"agg\":\"last\"}}</｜DSML｜{s}parameter>\n<｜DSML｜{s}parameter name=\"n\" string=\"false\">3</｜DSML｜{s}parameter>\n</｜DSML｜{s}invoke>\n{close}"
        );
        let parsed = whole_and_chars(&text, spaced)
            .unwrap_or_else(|error| panic!("spaced={spaced}: malformed opener must be skipped, got {error}"));
        assert_eq!(parsed.calls.len(), 1, "spaced={spaced}: {:?}", parsed.calls);
        assert_eq!(
            parsed.arguments(),
            vec![json!({"title": "t", "n": 3})],
            "spaced={spaced}: malformed JSON-style opener must be discarded, following parameters kept"
        );

        let typed_colon = format!(
            "{open}\n<｜DSML｜{s}invoke name=\"lookup\">\n<｜DSML｜{s}parameter name=\"a:b\" string=\"true\">x</｜DSML｜{s}parameter>\n</｜DSML｜{s}invoke>\n{close}"
        );
        let parsed = whole_and_chars(&typed_colon, spaced).unwrap();
        assert_eq!(parsed.arguments(), vec![json!({"a:b": "x"})]);
    }
}

#[test]
#[ignore = "BLOCKED: DSF-B044/B045 require upstream deepseek-recipe parser fix and approved pin bump"]
fn t044e_parameter_missing_string_attribute_is_inferred_and_finite() {
    for spaced in [false, true] {
        let s = if spaced { " " } else { "" };
        let (open, close) = block_tags(spaced);
        let params = [
            ("q", "hello", json!({"q": "hello"})),
            ("n", "3", json!({"n": 3})),
            ("flag", "true", json!({"flag": true})),
            ("obj", "{\"a\":1}", json!({"obj": {"a": 1}})),
        ];
        for (name, value, expected) in params {
            let text = format!(
                "{open}\n<｜DSML｜{s}invoke name=\"lookup\">\n<｜DSML｜{s}parameter name=\"{name}\">{value}</｜DSML｜{s}parameter>\n</｜DSML｜{s}invoke>\n{close}"
            );
            let parsed = whole_and_chars(&text, spaced).unwrap();
            assert_eq!(parsed.calls.len(), 1);
            assert_eq!(
                parsed.arguments(),
                vec![expected],
                "spaced={spaced}: parameter without string attribute must infer {name}={value}"
            );
        }
        for non_finite in ["NaN", "Infinity", "1e400"] {
            let text = format!(
                "{open}\n<｜DSML｜{s}invoke name=\"lookup\">\n<｜DSML｜{s}parameter name=\"n\">{non_finite}</｜DSML｜{s}parameter>\n</｜DSML｜{s}invoke>\n{close}"
            );
            assert!(
                rejected(whole(&text, spaced)),
                "spaced={spaced}: non-finite inferred value {non_finite} must be rejected"
            );
        }
    }
}

#[test]
#[ignore = "BLOCKED: DSF-B044/B045 require upstream deepseek-recipe parser fix and approved pin bump"]
fn t044f_malformed_sibling_attribute_rejects_whole_block() {
    for spaced in [false, true] {
        let s = if spaced { " " } else { "" };
        let (open, close) = block_tags(spaced);
        for (label, text) in [
            (
                "malformed first then valid sibling",
                format!(
                    "{open}\n<｜DSML｜{s}invoke name=\"lookup\">\n<｜DSML｜{s}parameter name=\"q\" string=\"yes\">x</｜DSML｜{s}parameter>\n</｜DSML｜{s}invoke>\n<｜DSML｜{s}invoke name=\"lookup\">\n<｜DSML｜{s}parameter name=\"a\" string=\"true\">ok</｜DSML｜{s}parameter>\n</｜DSML｜{s}invoke>\n{close}"
                ),
            ),
            (
                "valid first then malformed sibling",
                format!(
                    "{open}\n<｜DSML｜{s}invoke name=\"lookup\">\n<｜DSML｜{s}parameter name=\"a\" string=\"true\">ok</｜DSML｜{s}parameter>\n</｜DSML｜{s}invoke>\n<｜DSML｜{s}invoke name=\"lookup\">\n<｜DSML｜{s}parameter name=\"q\" string=\"yes\">x</｜DSML｜{s}parameter>\n</｜DSML｜{s}invoke>\n{close}"
                ),
            ),
        ] {
            let whole_result = whole(&text, spaced);
            assert!(
                rejected(whole_result),
                "spaced={spaced} {label}: malformed parameter attribute must reject the whole block, \
                 not return a partial or merged call"
            );
            let chars = characters(&text);
            assert!(
                rejected(run(&chars, spaced, OutputStart::Content, Termination::Eos)),
                "spaced={spaced} {label}: character-split parse must reject the whole block"
            );
        }
    }
}

#[test]
#[ignore = "BLOCKED: DSF-B044/B045 require upstream deepseek-recipe parser fix and approved pin bump"]
fn t044g_mixed_parameter_spellings_are_rejected() {
    let mixed = "<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"write_file\">\n<｜DSML｜ parameter name=\"path\" string=\"true\">a.md</｜DSML｜ parameter>\n<｜DSML｜parameter name=\"content\" string=\"true\">hi</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜function_calls>";
    for spaced in [false, true] {
        assert!(
            rejected(whole(mixed, spaced)),
            "spaced={spaced}: mixed spaced/unspaced parameter spellings in one function_calls block must be rejected"
        );
        assert!(
            rejected(run(&characters(mixed), spaced, OutputStart::Content, Termination::Eos)),
            "spaced={spaced}: character-split parse must reject mixed parameter spellings"
        );
    }
}

#[test]
#[ignore = "BLOCKED: DSF-B044/B045 require upstream deepseek-recipe parser fix and approved pin bump"]
fn t045a_orphan_and_headless_dsml_markup_never_leaks_to_content() {
    for spaced in [false, true] {
        let s = if spaced { " " } else { "" };
        let (_, close) = block_tags(spaced);
        let orphan_cases = [
            ("orphan invoke closer", format!("hello</｜DSML｜{s}invoke> world")),
            (
                "orphan parameter closer",
                format!("hello</｜DSML｜{s}parameter> world"),
            ),
            (
                "orphan block closer",
                format!("hello{close} world"),
            ),
        ];
        for (label, text) in orphan_cases {
            let parsed = whole_and_chars(&text, spaced).unwrap();
            assert!(
                !parsed.content.contains("｜DSML｜") && !parsed.content.contains("DSML"),
                "spaced={spaced} {label}: orphan DSML markup leaked into content: {:?}",
                parsed.content
            );
            assert!(parsed.content.contains("hello"), "spaced={spaced} {label}: lost preceding prose: {:?}", parsed.content);
            assert!(parsed.content.contains("world"), "spaced={spaced} {label}: lost following prose: {:?}", parsed.content);
            assert!(parsed.calls.is_empty());
        }

        // A headless parameter fragment must never be emitted as content.
        let headless = format!("hello<｜DSML｜{s}parameter name=\"x\" string=\"true\">orphan fragment");
        let parsed = whole_and_chars(&headless, spaced).unwrap();
        assert!(
            !parsed.content.contains("｜DSML｜") && !parsed.content.contains("parameter"),
            "spaced={spaced}: headless DSML fragment leaked into content: {:?}",
            parsed.content
        );
        assert!(!parsed.content.contains("orphan fragment"));
        assert!(parsed.calls.is_empty());
    }
}

#[test]
#[ignore = "BLOCKED: DSF-B044/B045 require upstream deepseek-recipe parser fix and approved pin bump"]
fn t045b_prose_dsml_opener_does_not_swallow_content_or_reasoning() {
    for spaced in [false, true] {
        let s = if spaced { " " } else { "" };
        let (open, _) = block_tags(spaced);
        let prose_cases = [
            format!("Plan: {open} and its meaning"),
            format!("Plan: <｜DSML｜{s}calls> and its meaning"),
            format!("Format: `{open}` is an example."),
        ];
        for text in prose_cases {
            let parsed = whole_and_chars(&text, spaced)
                .unwrap_or_else(|error| panic!("spaced={spaced}: prose with DSML opener errored: {error}"));
            assert_eq!(
                parsed.content, text,
                "spaced={spaced}: a DSML opener written as prose must stay content"
            );
            assert!(parsed.calls.is_empty(), "spaced={spaced}: prose opener produced calls");
        }

        // Reasoning-channel example: a DSML opener in reasoning with no invoke
        // following must not delete the marker or the answer after </think>.
        let reasoning = format!("Let me show {open} syntax.</think>Final answer");
        let parsed = run(&[&reasoning], spaced, OutputStart::Reasoning, Termination::Eos).unwrap();
        assert_eq!(
            parsed.reasoning, format!("Let me show {open} syntax."),
            "spaced={spaced}: reasoning with a DSML example was truncated: {:?}",
            parsed.reasoning
        );
        assert_eq!(parsed.content, "Final answer", "spaced={spaced}");
        assert!(parsed.calls.is_empty());

        // A real invoke is still parsed when one follows.
        let (_, close) = block_tags(spaced);
        let real = format!(
            "Plan: {open}\n<｜DSML｜{s}invoke name=\"lookup\">\n<｜DSML｜{s}parameter name=\"q\" string=\"true\">hi</｜DSML｜{s}parameter>\n</｜DSML｜{s}invoke>\n{close}"
        );
        let parsed = whole(&real, spaced).unwrap();
        assert_eq!(parsed.content, "Plan: ");
        assert_eq!(parsed.calls.len(), 1);
        assert_eq!(parsed.arguments(), vec![json!({"q": "hi"})]);
    }
}

#[test]
#[ignore = "BLOCKED: DSF-B044/B045 require upstream deepseek-recipe parser fix and approved pin bump"]
fn t045c_wrapper_recovery_named_json_and_dsml_wrappers() {
    for spaced in [false, true] {
        let s = if spaced { " " } else { "" };
        let (open, close) = block_tags(spaced);

        // A named JSON tool call inside <tool_call> is recovered as a call.
        let named = "<tool_call>get_weather{\"city\":\"Paris\"}</tool_call>";
        let parsed = whole_and_chars(named, spaced)
            .unwrap_or_else(|error| panic!("spaced={spaced}: named JSON tool call errored: {error}"));
        assert_eq!(parsed.content, "", "spaced={spaced}: wrapper leaked into content");
        assert_eq!(parsed.calls.len(), 1, "spaced={spaced}: {:?}", parsed.calls);
        assert_eq!(parsed.calls[0].0, "get_weather");
        assert_eq!(
            serde_json::from_str::<Value>(&parsed.calls[0].1).unwrap(),
            json!({"city": "Paris"})
        );

        // <tool_call> immediately before a DSML calls block is part of the
        // wrapper and must not leak into content.
        let wrapped_dsml = format!(
            "<tool_call>\n{open}\n<｜DSML｜{s}invoke name=\"lookup\">\n<｜DSML｜{s}parameter name=\"q\" string=\"true\">hi</｜DSML｜{s}parameter>\n</｜DSML｜{s}invoke>\n{close}\n</tool_call>"
        );
        let parsed = whole_and_chars(&wrapped_dsml, spaced).unwrap();
        assert_eq!(
            parsed.content, "",
            "spaced={spaced}: <tool_call> wrapper leaked into content: {:?}",
            parsed.content
        );
        assert_eq!(parsed.calls.len(), 1, "spaced={spaced}: {:?}", parsed.calls);
        assert_eq!(parsed.arguments(), vec![json!({"q": "hi"})]);

        // A stray </tool_call> after the DSML closer is consumed, not content.
        let stray = format!(
            "{open}\n<｜DSML｜{s}invoke name=\"lookup\">\n<｜DSML｜{s}parameter name=\"q\" string=\"true\">hi</｜DSML｜{s}parameter>\n</｜DSML｜{s}invoke>\n{close}\n</tool_call>"
        );
        let parsed = whole_and_chars(&stray, spaced).unwrap();
        assert_eq!(parsed.content, "");
        assert_eq!(parsed.arguments(), vec![json!({"q": "hi"})]);

        // Drifted tool_calls/tool_call wrapper spellings around a valid call are
        // recovered without leaking wrapper bytes; this invariant already holds.
        let drifted = [
            "<｜DSML｜tool_calls>\n<｜DSML｜ invoke name=\"lookup\">\n<｜DSML｜ parameter name=\"q\" string=\"true\">hi</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜tool_calls>",
            "<｜DSML｜tool_call>\n<｜DSML｜ invoke name=\"lookup\">\n<｜DSML｜ parameter name=\"q\" string=\"true\">hi</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜tool_call>",
        ];
        for text in drifted {
            let parsed = whole_and_chars(text, spaced).unwrap();
            assert_eq!(parsed.content, "", "spaced={spaced}: drifted wrapper leaked: {:?}", parsed.content);
            assert_eq!(parsed.arguments(), vec![json!({"q": "hi"})]);
        }
    }
}

#[test]
#[ignore = "BLOCKED: DSF-B044/B045 require upstream deepseek-recipe parser fix and approved pin bump"]
fn t045d_malformed_or_interrupted_invoke_wrapper_preserves_valid_call() {
    for spaced in [false, true] {
        let s = if spaced { " " } else { "" };
        let (open, close) = block_tags(spaced);
        let shapes = [
            (
                "malformed invoke header without '>'",
                format!(
                    "{open}\n<｜DSML｜{s}invoke name=\"probe\"\n<｜DSML｜{s}invoke name=\"lookup\">\n<｜DSML｜{s}parameter name=\"q\" string=\"true\">ok</｜DSML｜{s}parameter>\n</｜DSML｜{s}invoke>\n{close}"
                ),
            ),
            (
                "interrupted invoke missing parameter closer",
                format!(
                    "{open}\n<｜DSML｜{s}invoke name=\"write\"><｜DSML｜{s}parameter name=\"x\" string=\"true\">junk</｜DSML｜{s}invoke>\n<｜DSML｜{s}invoke name=\"lookup\"><｜DSML｜{s}parameter name=\"q\" string=\"true\">ok</｜DSML｜{s}parameter></｜DSML｜{s}invoke>\n{close}"
                ),
            ),
        ];
        for (label, text) in shapes {
            let whole_result = whole(&text, spaced);
            let parsed = whole_result.unwrap_or_else(|error| {
                panic!("spaced={spaced} {label}: valid later invoke was not preserved: {error}")
            });
            assert!(
                !parsed.content.contains("｜DSML｜") && !parsed.content.contains("DSML"),
                "spaced={spaced} {label}: raw DSML leaked into content: {:?}",
                parsed.content
            );
            let lookup = parsed.call_arguments("lookup");
            assert_eq!(
                lookup,
                vec![json!({"q": "ok"})],
                "spaced={spaced} {label}: valid later call lost or corrupted: {:?}",
                parsed.calls
            );
            let chars = characters(&text);
            let split = run(&chars, spaced, OutputStart::Content, Termination::Eos)
                .unwrap_or_else(|error| panic!("spaced={spaced} {label}: char split errored: {error}"));
            assert_eq!(parsed, split, "spaced={spaced} {label}: char-split parse differs");
        }
    }
}
