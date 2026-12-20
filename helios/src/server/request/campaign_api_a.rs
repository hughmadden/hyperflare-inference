/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Campaign API-A request, tool-choice, custom-Lark and DSML output regressions.

use super::*;
use crate::frontend::{
    Asset, Frontend, FrontendAssets, FrontendSettings, PromptEncoder, TokenizerSettings,
};
use crate::grammar::GrammarCompiler;
use crate::output::OutputPipeline;
use crate::server::output::{Accumulator, Decoder as OutputDecoder};
use crate::server::protocol::{Protocol, decode};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::sync::atomic::{AtomicU64, Ordering};
use tokenizers::{AddedToken, Tokenizer};

static FIXTURE_ID: AtomicU64 = AtomicU64::new(0);

struct Fixture {
    frontend: Frontend,
    compiler: GrammarCompiler,
    config: ModelConfig,
}

fn tokenizer_asset() -> Asset {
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
    let bytes = tokenizer.to_string(false).unwrap();
    let path = std::env::temp_dir().join(format!(
        "flare-campaign-api-a-{}-{}.json",
        std::process::id(),
        FIXTURE_ID.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::write(&path, &bytes).unwrap();
    Asset {
        path,
        sha256: format!("{:x}", Sha256::digest(bytes.as_bytes())),
        range: None,
    }
}

impl Fixture {
    fn new() -> Self {
        let asset = tokenizer_asset();
        let settings: FrontendSettings = serde_json::from_value(json!({
            "prompt_encoder": i32::from(PromptEncoder::DeepseekV41),
            "tokenizer": {},
            "eos_token_ids": [257],
            "image_placeholder_token_id": Tokenizer::from_file(&asset.path)
                .unwrap()
                .token_to_id("<｜deepseek_image｜>")
                .unwrap(),
        }))
        .unwrap();
        let frontend = Frontend::load_with_settings(
            FrontendAssets {
                tokenizer: Asset {
                    path: asset.path.clone(),
                    sha256: asset.sha256.clone(),
                    range: asset.range,
                },
                tokens: TokenizerSettings::default(),
                chat_template: None,
            },
            Map::new(),
            &settings,
        )
        .unwrap();
        std::fs::remove_file(asset.path).unwrap();
        let mut config =
            crate::frontend::test_support::model_config(crate::frontend::test_support::contract(
                "deepseek41",
            ));
        config.eos_token_ids = vec![
            frontend
                .tokenizer()
                .token_to_id("<｜end▁of▁sentence｜>")
                .unwrap(),
        ];
        let compiler = GrammarCompiler::new(
            frontend.tokenizer(),
            config.contract.vocabulary,
            &config.eos_token_ids,
            &crate::model::reasoning_delimiter_tokens(&frontend, &config.contract.frontend).unwrap(),
        )
        .unwrap();
        Self {
            frontend,
            compiler,
            config,
        }
    }

    fn prepare(&self, protocol: Protocol, body: Value) -> PreparedInference {
        let decoded = decode(protocol, body, false).unwrap_or_else(|error| {
            panic!("failed to decode {protocol:?} request: {error}");
        });
        prepare_inference(
            &self.frontend,
            None,
            &self.compiler,
            &self.config,
            &decoded.request,
            0,
            false,
        )
        .unwrap_or_else(|error| panic!("failed to prepare {protocol:?} request: {error}"))
    }

    fn request_accepts(&self, protocol: Protocol, body: &Value, text: &str) -> bool {
        let mut prepared = self.prepare(protocol, body.clone());
        let Some(mut grammar) = prepared.prompt.grammar.take() else {
            return false;
        };
        self.frontend
            .encode(text, false)
            .unwrap()
            .into_iter()
            .chain(self.config.eos_token_ids.iter().copied())
            .all(|id| grammar.advance(id).is_ok())
    }
}

fn tools_for(protocol: Protocol, count: usize) -> Value {
    Value::Array(
        (0..count)
            .map(|index| {
                let name = format!("campaign_tool_{index:02}");
                let description = format!("Tool number {index} for the campaign regression test.");
                let parameters = json!({
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Lookup key"}
                    },
                    "required": ["query"]
                });
                match protocol {
                    Protocol::Chat => json!({
                        "type": "function",
                        "function": {
                            "name": name,
                            "description": description,
                            "parameters": parameters
                        }
                    }),
                    Protocol::Messages => json!({
                        "name": name,
                        "description": description,
                        "input_schema": parameters
                    }),
                    Protocol::Responses => json!({
                        "type": "function",
                        "name": name,
                        "description": description,
                        "parameters": parameters
                    }),
                    Protocol::Completions => unreachable!(),
                }
            })
            .collect(),
    )
}

fn choice_for(protocol: Protocol, choice: &str) -> Value {
    match (protocol, choice) {
        (Protocol::Messages, "auto") => json!({"type": "auto"}),
        (Protocol::Messages, "none") => json!({"type": "none"}),
        _ => json!(choice),
    }
}

fn request_with_choice(protocol: Protocol, tools: &Value, choice: &str) -> Value {
    match protocol {
        Protocol::Chat => json!({
            "model": "campaign-model",
            "messages": [
                {"role": "system", "content": "Policy"},
                {"role": "user", "content": "Find the value in the archive."},
            ],
            "tools": tools,
            "tool_choice": choice_for(protocol, choice),
        }),
        Protocol::Messages => json!({
            "model": "campaign-model",
            "max_tokens": 64,
            "system": "Policy",
            "messages": [{"role": "user", "content": "Find the value in the archive."}],
            "tools": tools,
            "tool_choice": choice_for(protocol, choice),
        }),
        Protocol::Responses => json!({
            "model": "campaign-model",
            "input": "Find the value in the archive.",
            "instructions": "Policy",
            "tools": tools,
            "tool_choice": choice_for(protocol, choice),
        }),
        Protocol::Completions => unreachable!(),
    }
}

#[test]
fn t031_custom_lark_tool_grammar_consumes_dsml_closing_delimiters() {
    let fixture = Fixture::new();
    let body = json!({
        "model": "campaign-model",
        "input": "Run the command",
        "tools": [
            {
                "type": "function",
                "name": "exec_command",
                "strict": false,
                "parameters": {
                    "type": "object",
                    "properties": {"cmd": {"type": "string"}}
                }
            },
            {
                "type": "custom",
                "name": "exec",
                "description": "Run a command.",
                "format": {
                    "type": "grammar",
                    "syntax": "lark",
                    "definition": "start: /[\\s\\S]+/"
                }
            }
        ],
        "tool_choice": "auto",
        "parallel_tool_calls": false
    });
    let mut prepared = fixture.prepare(Protocol::Responses, body);
    let mut grammar = prepared.prompt.grammar.take().expect(
        "custom Lark tool must compile a generation grammar; baseline lacks custom tool grammar support",
    );
    let dsml_id = fixture
        .frontend
        .tokenizer()
        .token_to_id("｜DSML｜")
        .unwrap();
    let think_end = fixture
        .frontend
        .tokenizer()
        .token_to_id("</think>")
        .unwrap();
    let wire = "<｜DSML｜ calls><｜DSML｜ invoke name=\"exec\"><｜DSML｜ parameter name=\"input\" string=\"true\">echo HELLO</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>";
    let mut ids = fixture.frontend.encode("thought", false).unwrap();
    ids.push(think_end);
    for (index, part) in wire.split("｜DSML｜").enumerate() {
        if index > 0 {
            ids.push(dsml_id);
        }
        if !part.is_empty() {
            ids.extend(fixture.frontend.encode(part, false).unwrap());
        }
    }
    let eos = *fixture.config.eos_token_ids.first().unwrap();
    for &id in &ids {
        assert!(
            grammar
                .try_advance_unmasked(id)
                .unwrap_or_else(|error| panic!("grammar error at token {id}: {error}")),
            "grammar rejected valid custom tool token {id}"
        );
    }
    grammar.sync_mask().unwrap();
    assert!(
        grammar.allows(eos),
        "grammar kept EOS masked after the closing DSML calls delimiter"
    );
    assert!(
        grammar.try_advance_unmasked(eos).unwrap() && grammar.is_stopped(),
        "grammar did not stop on EOS after the closing DSML calls delimiter"
    );
}

#[test]
fn t032_tool_choice_none_keeps_offered_tools_in_the_rendered_prompt() {
    let fixture = Fixture::new();
    let mut failures = Vec::new();
    for protocol in [Protocol::Chat, Protocol::Messages, Protocol::Responses] {
        let tools = tools_for(protocol, 12);
        let automatic = fixture.prepare(
            protocol,
            request_with_choice(protocol, &tools, "auto"),
        );
        let none = fixture.prepare(
            protocol,
            request_with_choice(protocol, &tools, "none"),
        );
        if !automatic.rendered_prompt.contains("campaign_tool_00") {
            failures.push(format!(
                "{protocol:?}: auto request did not render the tool block"
            ));
            continue;
        }
        if none.rendered_prompt != automatic.rendered_prompt {
            failures.push(format!(
                "{protocol:?}: tool_choice=none changed rendered prompt ({} vs {} bytes)",
                none.rendered_prompt.len(),
                automatic.rendered_prompt.len()
            ));
        }
        if none.prompt.tokens != automatic.prompt.tokens {
            failures.push(format!(
                "{protocol:?}: tool_choice=none changed prompt tokens ({} vs {})",
                none.prompt.tokens.len(),
                automatic.prompt.tokens.len()
            ));
        }
        if !none.output.as_ref().is_some_and(|output| output.content.tools.is_empty()) {
            failures.push(format!(
                "{protocol:?}: tool_choice=none retained active reply-time tools"
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("; "));
}

#[test]
fn t033_tool_choice_none_does_not_leak_raw_dsml_markup() {
    let fixture = Fixture::new();
    let tools = json!([{
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Find a value",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}}
            }
        }
    }]);
    let prepared = fixture.prepare(
        Protocol::Chat,
        json!({
            "model": "campaign-model",
            "messages": [{"role": "user", "content": "Remember the lookup tool."}],
            "tools": tools,
            "tool_choice": "none"
        }),
    );
    let output = prepared.output.expect("chat output config");
    let mut decoder = OutputDecoder::<OutputPipeline>::new(
        &fixture.frontend,
        &fixture.config.eos_token_ids,
        Some(output),
    );
    let text = "thought</think>\nVisible before.\n<｜DSML｜ calls><｜DSML｜ invoke name=\"lookup\"><｜DSML｜ parameter name=\"query\" string=\"true\">café</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>\nVisible after.";
    let ids = fixture.frontend.encode(text, false).unwrap();
    let mut accumulator = Accumulator::new("campaign".into());
    let mut tool_events = 0usize;
    let outcome = (|| -> crate::Result<()> {
        for id in ids {
            let events = decoder.push(id)?;
            tool_events += events
                .iter()
                .filter(|event| {
                    matches!(
                        event,
                        crate::output::Event::ToolBegin { .. }
                            | crate::output::Event::ToolArguments { .. }
                            | crate::output::Event::ToolEnd { .. }
                    )
                })
                .count();
            accumulator.apply(events)?;
        }
        let events = decoder.finish(crate::output::Termination::Eos)?;
        tool_events += events
            .iter()
            .filter(|event| {
                matches!(
                    event,
                    crate::output::Event::ToolBegin { .. }
                        | crate::output::Event::ToolArguments { .. }
                        | crate::output::Event::ToolEnd { .. }
                )
            })
            .count();
        accumulator.apply(events)?;
        accumulator.finish()?;
        Ok(())
    })();
    outcome.expect("tool_choice=none response must decode successfully");
    assert_eq!(tool_events, 0, "tool_choice=none must emit no tool events");
    assert!(!accumulator.has_tools());
    let message = accumulator.message();
    assert!(message.get("tool_calls").is_none());
    let content = message["content"]
        .as_str()
        .expect("tool_choice=none response must retain assistant content");
    assert!(
        content.contains("Visible before.") && content.contains("Visible after."),
        "surrounding assistant content was not preserved: {content:?}"
    );
    assert_eq!(
        message["reasoning_content"].as_str(),
        Some("thought"),
        "reasoning content was not preserved: {message}"
    );
    assert!(
        !content.contains("DSML")
            && !content.contains("invoke name=")
            && !content.contains("parameter name=")
            && !content.contains("｜DSML｜"),
        "raw DSML tool markup leaked into message content under tool_choice=none: {content:?}"
    );
}

#[test]
fn t033_tool_choice_none_suppresses_repeated_dsml_blocks_separated_by_prose() {
    let fixture = Fixture::new();
    let tools = json!([{
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Find a value",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}}
            }
        }
    }]);
    let prepared = fixture.prepare(
        Protocol::Chat,
        json!({
            "model": "campaign-model",
            "messages": [{"role": "user", "content": "Remember the lookup tool."}],
            "tools": tools,
            "tool_choice": "none"
        }),
    );
    let output = prepared.output.expect("chat output config");
    let mut decoder = OutputDecoder::<OutputPipeline>::new(
        &fixture.frontend,
        &fixture.config.eos_token_ids,
        Some(output),
    );
    let call = |value: &str| format!(
        "<｜DSML｜ calls><｜DSML｜ invoke name=\"lookup\"><｜DSML｜ parameter name=\"query\" string=\"true\">{value}</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"
    );
    let text = format!(
        "thought</think>\nFirst visible.\n{}\nMiddle prose.\n{}\nLast visible.",
        call("café"),
        call("tea"),
    );
    let ids = fixture.frontend.encode(&text, false).unwrap();
    let mut accumulator = Accumulator::new("campaign".into());
    let mut tool_events = 0usize;
    let outcome = (|| -> crate::Result<()> {
        for id in ids {
            let events = decoder.push(id)?;
            tool_events += events
                .iter()
                .filter(|event| {
                    matches!(
                        event,
                        crate::output::Event::ToolBegin { .. }
                            | crate::output::Event::ToolArguments { .. }
                            | crate::output::Event::ToolEnd { .. }
                    )
                })
                .count();
            accumulator.apply(events)?;
        }
        let events = decoder.finish(crate::output::Termination::Eos)?;
        tool_events += events
            .iter()
            .filter(|event| {
                matches!(
                    event,
                    crate::output::Event::ToolBegin { .. }
                        | crate::output::Event::ToolArguments { .. }
                        | crate::output::Event::ToolEnd { .. }
                )
            })
            .count();
        accumulator.apply(events)?;
        accumulator.finish()?;
        Ok(())
    })();
    outcome.expect("tool_choice=none response with repeated tool blocks must decode");
    assert_eq!(tool_events, 0, "tool_choice=none must emit no tool events");
    assert!(!accumulator.has_tools());
    let message = accumulator.message();
    assert!(message.get("tool_calls").is_none());
    let content = message["content"]
        .as_str()
        .expect("tool_choice=none response must retain assistant content");
    assert_eq!(
        content, "First visible.\nMiddle prose.\nLast visible.",
        "prose between or around stripped tool blocks was dropped or joined: {content:?}"
    );
    assert_eq!(
        message["reasoning_content"].as_str(),
        Some("thought"),
        "reasoning content was not preserved: {message}"
    );
    assert!(
        !content.contains("DSML")
            && !content.contains("invoke name=")
            && !content.contains("parameter name=")
            && !content.contains("｜DSML｜")
            && !content.contains("café")
            && !content.contains("tea"),
        "raw DSML tool markup leaked from a later tool block: {content:?}"
    );
}

#[test]
fn t035_reasoning_end_markers_follow_active_tools_and_dsml_control_token() {
    let fixture = Fixture::new();
    let tools = json!([{
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Find a value",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}}
            }
        }
    }]);
    let prepare = |tools: Option<Value>, choice: Option<&str>| {
        let mut body = json!({
            "model": "campaign-model",
            "messages": [{"role": "user", "content": "Remember the lookup tool."}],
        });
        if let Some(tools) = tools {
            body["tools"] = tools;
        }
        if let Some(choice) = choice {
            body["tool_choice"] = json!(choice);
        }
        fixture.prepare(Protocol::Chat, body)
    };
    let dsml_id = fixture
        .frontend
        .tokenizer()
        .token_to_id("｜DSML｜")
        .expect("fixture tokenizer defines the DSML control token");
    for choice in [None, Some("none")] {
        let prepared = prepare(Some(tools.clone()), choice);
        let markers = &prepared.prompt.reasoning_end_markers;
        assert_eq!(markers.len(), 1, "choice={choice:?}");
        assert_eq!(
            markers[0].text(),
            "<｜DSML｜",
            "choice={choice:?}: the parser boundary is plain `<` plus the DSML control token"
        );
        assert_eq!(
            markers[0].kind,
            crate::server::ReasoningEndMarkerKind::Dsml {
                control_token: Some(dsml_id),
                text_only: false,
            },
            "choice={choice:?}: DSML marker must carry control-token identity"
        );
    }
    let inactive = prepare(None, None);
    assert!(
        inactive.prompt.reasoning_end_markers.is_empty(),
        "requests without offered tools must not activate implicit tool markers"
    );
    let stripped_tools = prepare(Some(tools), Some("none"));
    assert_eq!(
        stripped_tools.prompt.reasoning_end_markers.len(),
        1,
        "tool_choice=none with offered tools still parses stripped DSML markup"
    );
}

#[test]
fn t035_reasoning_end_markers_ignore_dsml_spelling_and_handle_partial_controls() {
    let dsml_id = Fixture::new()
        .frontend
        .tokenizer()
        .token_to_id("｜DSML｜")
        .unwrap();
    let tools = json!([{
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Find a value",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}}
            }
        }
    }]);
    let body = json!({
        "model": "campaign-model",
        "messages": [{"role": "user", "content": "Remember the lookup tool."}],
        "tools": tools,
    });
    for separator in [" ", ""] {
        let mut fixture = Fixture::new();
        fixture
            .config
            .contract
            .frontend
            .tools
            .as_mut()
            .unwrap()
            .tag_separator = separator.into();
        let prepared = fixture.prepare(Protocol::Chat, body.clone());
        let markers = &prepared.prompt.reasoning_end_markers;
        assert_eq!(markers.len(), 1, "separator={separator:?}");
        assert_eq!(markers[0].text(), "<｜DSML｜", "separator={separator:?}");
        assert_eq!(
            markers[0].kind,
            crate::server::ReasoningEndMarkerKind::Dsml {
                control_token: Some(dsml_id),
                text_only: false,
            },
            "separator={separator:?}"
        );
    }

    let base = Fixture::new().prepare(Protocol::Chat, body);
    let mut output = base.output.expect("chat output config");
    let derived = super::implicit_reasoning_end_markers(&output);
    assert_eq!(derived.len(), 1);
    assert_eq!(
        derived[0].kind,
        crate::server::ReasoningEndMarkerKind::Dsml {
            control_token: Some(dsml_id),
            text_only: false,
        }
    );

    output.control_tokens.clear();
    let text_only = super::implicit_reasoning_end_markers(&output);
    assert_eq!(text_only.len(), 1);
    assert_eq!(text_only[0].text(), "<｜DSML｜");
    assert_eq!(
        text_only[0].kind,
        crate::server::ReasoningEndMarkerKind::Dsml {
            control_token: None,
            text_only: true,
        },
        "no control tokens selects the parser's spelling-only Text chunks"
    );
    assert!(
        super::reasoning_close_spelling(&output),
        "no control tokens selects spelling-only explicit reasoning close"
    );

    let think_end = Fixture::new()
        .frontend
        .tokenizer()
        .token_to_id("</think>")
        .unwrap();
    output.control_tokens = vec![(think_end, "</think>".into())];
    assert!(
        super::implicit_reasoning_end_markers(&output).is_empty(),
        "PlainTokens chunks with no DSML control token cannot match an ordinary spelling"
    );
    assert!(
        !super::reasoning_close_spelling(&output),
        "PlainTokens chunks cannot match an ordinary thinking-end spelling"
    );

    output.control_tokens = vec![(dsml_id, "｜DSML｜".into())];
    let partial = super::implicit_reasoning_end_markers(&output);
    assert_eq!(partial.len(), 1, "DSML control token remains an implicit boundary");
    assert_eq!(partial[0].text(), "<｜DSML｜");
    assert_eq!(
        partial[0].kind,
        crate::server::ReasoningEndMarkerKind::Dsml {
            control_token: Some(dsml_id),
            text_only: false,
        }
    );
    assert!(
        !super::reasoning_close_spelling(&output),
        "DSML controls without a dedicated thinking-end token use PlainTokens, not spelling"
    );

    use crate::output::{Input as OutputInput, Termination};
    let mut pipeline = OutputPipeline::new(output.clone());
    let mut accumulator = Accumulator::new("partial-dsml-parser".into());
    accumulator
        .apply(
            pipeline
                .push(OutputInput::Text("reason </think> bc"))
                .unwrap(),
        )
        .unwrap();
    accumulator
        .apply(pipeline.finish(Termination::Eos).unwrap())
        .unwrap();
    accumulator.finish().unwrap();
    assert_eq!(
        accumulator.message()["reasoning_content"], "reason </think> bc",
        "pinned parser must keep ordinary </think> spelling in reasoning under PlainTokens"
    );
    assert!(
        accumulator.message().get("content").is_none_or(|content| content.is_null())
    );
}

#[test]
fn t034_deepseek_required_and_named_tool_choice_constrain_dsml_generation() {
    let fixture = Fixture::new();
    let tools = json!([
        {
            "type": "function",
            "function": {
                "name": "calculator",
                "description": "Evaluate an expression",
                "parameters": {
                    "type": "object",
                    "properties": {"expression": {"type": "string"}}
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "other",
                "description": "Another tool",
                "parameters": {
                    "type": "object",
                    "properties": {"expression": {"type": "string"}}
                }
            }
        }
    ]);
    let call = "<｜DSML｜ calls><｜DSML｜ invoke name=\"calculator\"><｜DSML｜ parameter name=\"expression\" string=\"true\">7 * 8</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>";
    let other_call = "<｜DSML｜ calls><｜DSML｜ invoke name=\"other\"><｜DSML｜ parameter name=\"expression\" string=\"true\">7 * 8</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>";
    let prose = "7 times 8 is 56.";
    let mut failures = Vec::new();
    for (label, choice) in [
        ("required", json!("required")),
        (
            "named",
            json!({"type": "function", "function": {"name": "calculator"}}),
        ),
    ] {
        let body = json!({
            "model": "campaign-model",
            "messages": [{"role": "user", "content": "What is 7 times 8?"}],
            "tools": tools,
            "tool_choice": choice,
        });
        let prepared = fixture.prepare(Protocol::Chat, body.clone());
        if prepared.prompt.grammar.is_none() {
            failures.push(format!(
                "{label}: non-strict DSML tool_choice attached no generation grammar"
            ));
            continue;
        }
        if fixture.request_accepts(
            Protocol::Chat,
            &body,
            &format!("Thinking.</think>{prose}"),
        ) {
            failures.push(format!(
                "{label}: grammar accepted plain prose after </think>"
            ));
        }
        if fixture.request_accepts(
            Protocol::Chat,
            &body,
            &format!("Thinking.</think>{prose}\n\n{call}"),
        ) {
            failures.push(format!(
                "{label}: grammar accepted pre-tool prose before the DSML block"
            ));
        }
        if !fixture.request_accepts(
            Protocol::Chat,
            &body,
            &format!("Thinking.</think>{call}"),
        ) {
            failures.push(format!(
                "{label}: grammar rejected a valid thinking + DSML call"
            ));
        }
        let accepts_other = fixture.request_accepts(
            Protocol::Chat,
            &body,
            &format!("Thinking.</think>{other_call}"),
        );
        if label == "named" && accepts_other {
            failures.push(
                "named: grammar accepted the unselected declared tool \"other\"".into(),
            );
        }
        if label == "required" && !accepts_other {
            failures.push("required: grammar rejected the declared tool \"other\"".into());
        }
    }

    let strict_tools = json!([
        {
            "type": "function",
            "function": {
                "name": "calculator",
                "description": "Evaluate an expression",
                "strict": true,
                "parameters": {
                    "type": "object",
                    "properties": {"expression": {"type": "string"}},
                    "required": ["expression"],
                    "additionalProperties": false
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "other",
                "description": "Another tool",
                "parameters": {
                    "type": "object",
                    "properties": {"expression": {"type": "string"}}
                }
            }
        }
    ]);
    let strict_body = json!({
        "model": "campaign-model",
        "messages": [{"role": "user", "content": "What is 7 times 8?"}],
        "tools": strict_tools,
        "tool_choice": "required",
    });
    let strict = fixture.prepare(Protocol::Chat, strict_body.clone());
    if strict.prompt.grammar.is_none() {
        failures.push("strict required: no generation grammar was attached".into());
    } else {
        if fixture.request_accepts(
            Protocol::Chat,
            &strict_body,
            &format!("Thinking.</think>{prose}\n\n{call}"),
        ) {
            failures.push(
                "strict required: grammar admitted unbounded pre-tool prose before the DSML block"
                    .into(),
            );
        }
        if !fixture.request_accepts(
            Protocol::Chat,
            &strict_body,
            &format!("Thinking.</think>{call}"),
        ) {
            failures.push("strict required: grammar rejected a valid thinking + DSML call".into());
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("; "));
}

#[test]
fn t035_request_preparation_initializes_reasoning_stop_scope() {
    let fixture = Fixture::new();
    let chat = fixture.prepare(
        Protocol::Chat,
        json!({
            "model": "campaign-model",
            "messages": [{"role": "user", "content": "Think first, then answer."}]
        }),
    );
    assert_eq!(
        chat.prompt.reasoning_start,
        Some(true),
        "DeepSeek chat requests that start in reasoning must initialize reasoning_start"
    );
    let raw = fixture.prepare(
        Protocol::Completions,
        json!({
            "model": "campaign-model",
            "prompt": "Visible completion"
        }),
    );
    assert_eq!(
        raw.prompt.reasoning_start,
        Some(false),
        "direct completions start in visible content and must disable reasoning-scoped stops"
    );
}
