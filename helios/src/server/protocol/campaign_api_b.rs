/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Campaign baseline tests for API entries DSF-B037..B042 and B046..B049.

use super::{Encoder, Protocol, PromptUsage, decode};
use crate::{
    frontend::{
        Asset, Frontend, FrontendAssets, FrontendSettings, PromptEncoder, TokenizerSettings,
    },
    grammar::GrammarCompiler,
    output::{Event, Input, OutputConfig, OutputPipeline, Termination, tagged::OutputStart},
    server::{
        inference::{
            Constraint, Effort, Input as InferenceInput, Role, ThinkingBudget, Tool, ToolChoice,
        },
        request::prepare_inference,
    },
};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::sync::atomic::{AtomicU64, Ordering};
use tokenizers::{AddedToken, Tokenizer};

static FIXTURE_ID: AtomicU64 = AtomicU64::new(0);

fn native(encoder: PromptEncoder) -> (Frontend, GrammarCompiler, crate::model::ModelConfig) {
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
                "<｜Assistant｜>",
                "<think>",
                "</think>",
                "<｜deepseek_image｜>",
                "<｜System｜>",
                "<｜User｜>",
            ]
            .map(|s| AddedToken::from(s, true)),
        )
        .unwrap();
    tokenizer
        .add_tokens([AddedToken::from("｜DSML｜", false)])
        .unwrap();
    let eos = tokenizer.token_to_id("<｜end▁of▁sentence｜>").unwrap();
    let bytes = tokenizer.to_string(false).unwrap();
    let path = std::env::temp_dir().join(format!(
        "flare-campaign-api-b-{}-{}.json",
        std::process::id(),
        FIXTURE_ID.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::write(&path, &bytes).unwrap();
    let settings: FrontendSettings = serde_json::from_value(json!({
        "tokenizer": {},
        "eos_token_ids": [eos],
        "prompt_encoder": i32::from(encoder),
        "image_placeholder_token_id": tokenizer.token_to_id("<｜deepseek_image｜>").unwrap(),
    }))
    .unwrap();
    let frontend = Frontend::load_with_settings(
        FrontendAssets {
            tokenizer: Asset {
                path: path.clone(),
                sha256: format!("{:x}", Sha256::digest(bytes.as_bytes())),
                range: None,
            },
            tokens: TokenizerSettings::default(),
            chat_template: None,
        },
        Map::new(),
        &settings,
    )
    .unwrap();
    std::fs::remove_file(path).unwrap();
    let mut config = crate::frontend::test_support::model_config(
        crate::frontend::test_support::contract(if encoder == PromptEncoder::DeepseekV4 {
            "deepseek4"
        } else {
            "deepseek41"
        }),
    );
    config.eos_token_ids = vec![eos];
    let compiler = GrammarCompiler::new(
        frontend.tokenizer(),
        config.contract.vocabulary,
        &config.eos_token_ids,
        &[],
    )
    .unwrap();
    (frontend, compiler, config)
}

fn inference_tool(name: &str, custom: bool) -> Tool {
    Tool {
        name: name.into(),
        namespace: None,
        namespace_description: None,
        description: "campaign fixture tool".into(),
        parameters: if custom {
            json!({"type":"object","properties":{"input":{"type":"string"}},"required":["input"]})
        } else {
            json!({"type":"object","properties":{}})
        },
        raw_parameters: None,
        declared_parameters: true,
        strict: false,
        custom,
        grammar: None,
    }
}

fn encoder(protocol: Protocol, tools: Vec<Tool>) -> Encoder {
    Encoder::new(
        protocol,
        "campaign".into(),
        "model".into(),
        1,
        1,
        vec![PromptUsage {
            tokens: 12,
            image_tokens: 0,
        }],
        tools,
        ToolChoice::Auto,
        true,
        false,
        json!({}),
    )
}

fn dsml_pipeline(spaced: bool, start: OutputStart, tools: Vec<Value>) -> OutputPipeline {
    let contract = crate::frontend::test_support::contract(if spaced {
        "deepseek41"
    } else {
        "deepseek4"
    });
    OutputPipeline::new(OutputConfig {
        syntax: contract.frontend,
        control_tokens: vec![],
        content: crate::output::tagged::OutputConfig {
            structured: false,
            start,
            tools,
        },
    })
}

fn feed_dsml(
    text: &str,
    spaced: bool,
    start: OutputStart,
    termination: Termination,
    tools: Vec<Value>,
    char_chunks: bool,
) -> crate::Result<Vec<Event>> {
    let mut output = dsml_pipeline(spaced, start, tools);
    let mut events = Vec::new();
    if char_chunks {
        for (at, character) in text.char_indices() {
            events.extend(
                output.push(Input::Text(
                    &text[at..at + character.len_utf8()],
                ))?,
            );
        }
    } else {
        events.extend(output.push(Input::Text(text))?);
    }
    events.extend(output.finish(termination)?);
    Ok(events)
}

#[test]
fn t037_messages_omitted_thinking_defaults_disabled() {
    let (frontend, compiler, config) = native(PromptEncoder::DeepseekV41);
    let body = json!({
        "model": config.model_id,
        "max_tokens": 32,
        "messages": [{"role":"user","content":"Hi"}]
    });
    for count in [false, true] {
        let decoded = decode(Protocol::Messages, body.clone(), count).expect("messages request decodes");
        assert_eq!(
            decoded.request.options.template.get("enable_thinking"),
            Some(&json!(false)),
            "omitted Anthropic thinking must default to disabled (count={count}), template={:?}",
            decoded.request.options.template
        );
    }
    let decoded = decode(Protocol::Messages, body.clone(), false).unwrap();
    let prepared = prepare_inference(&frontend, None, &compiler, &config, &decoded.request, 0, false)
        .expect("omitted-thinking messages prepares");
    assert_eq!(
        prepared.output.as_ref().unwrap().content.start,
        OutputStart::Content,
        "omitted Anthropic thinking must not prepare a reasoning-start output: {}",
        prepared.rendered_prompt
    );
    assert!(
        !prepared.rendered_prompt.ends_with("<think>"),
        "omitted Anthropic thinking rendered an open thinking marker: {}",
        prepared.rendered_prompt
    );

    // Explicit thinking still enables reasoning.
    let explicit = json!({
        "model": config.model_id,
        "max_tokens": 32,
        "thinking": {"type":"enabled"},
        "messages": [{"role":"user","content":"Hi"}]
    });
    let decoded = decode(Protocol::Messages, explicit, false).unwrap();
    assert_eq!(
        decoded.request.options.template.get("enable_thinking"),
        Some(&json!(true))
    );
    let prepared = prepare_inference(&frontend, None, &compiler, &config, &decoded.request, 0, false)
        .unwrap();
    assert_eq!(
        prepared.output.unwrap().content.start,
        OutputStart::Reasoning
    );
}

#[test]
fn t038_messages_thinking_budget_not_above_max_tokens() {
    let (frontend, compiler, config) = native(PromptEncoder::DeepseekV41);
    let body = json!({
        "model": config.model_id,
        "max_tokens": 100,
        "thinking": {"type":"enabled","budget_tokens":200},
        "messages": [{"role":"user","content":"Hello"}]
    });
    match decode(Protocol::Messages, body.clone(), false) {
        Err(error) => {
            let message = error.to_string();
            assert!(
                message.contains("budget") || message.contains("max_tokens") || message.contains("thinking"),
                "budget rejection must name the budget/max_tokens relation: {message}"
            );
        }
        Ok(decoded) => {
            let prepared = prepare_inference(
                &frontend,
                None,
                &compiler,
                &config,
                &decoded.request,
                0,
                false,
            )
            .expect("budget >= max_tokens prep");
            assert!(
                prepared.prompt.reasoning_cut.is_some(),
                "budget_tokens=200 with max_tokens=100 was silently accepted without a hard cut"
            );
        }
    }

    // A budget smaller than max_tokens still installs a hard cut.
    let below = json!({
        "model": config.model_id,
        "max_tokens": 100,
        "thinking": {"type":"enabled","budget_tokens":32},
        "messages": [{"role":"user","content":"Hello"}]
    });
    let decoded = decode(Protocol::Messages, below, false).unwrap();
    assert_eq!(
        decoded.request.options.thinking_budget,
        Some(ThinkingBudget::Advisory(32))
    );
    let prepared = prepare_inference(&frontend, None, &compiler, &config, &decoded.request, 0, false)
        .unwrap();
    assert!(prepared.prompt.reasoning_cut.is_some());

    // Omitting budget keeps the server default path and is accepted.
    let omitted = json!({
        "model": config.model_id,
        "max_tokens": 100,
        "thinking": {"type":"enabled"},
        "messages": [{"role":"user","content":"Hello"}]
    });
    let decoded = decode(Protocol::Messages, omitted, false).unwrap();
    assert_eq!(decoded.request.options.thinking_budget, None);
    prepare_inference(&frontend, None, &compiler, &config, &decoded.request, 0, false).unwrap();
}

#[test]
fn t039_responses_configuration_update_input() {
    let body = json!({
        "input": [
            {"type":"configuration_update","reasoning":{"effort":"high"}},
            {"role":"user","content":"Reply with OK."}
        ]
    });
    let decoded = decode(Protocol::Responses, body, false).unwrap_or_else(|error| {
        panic!("Responses configuration_update input was rejected: {error}")
    });
    assert_eq!(decoded.request.options.effort, Some(Effort::High));
    let InferenceInput::Conversation(messages) = &decoded.request.input else {
        panic!("expected a conversation input");
    };
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].role, Role::User);

    // text.format overrides apply to structured-output extraction.
    let json_object = json!({
        "input": [
            {"type":"configuration_update","text":{"format":{"type":"json_object"}}},
            {"role":"user","content":"count"}
        ]
    });
    let decoded = decode(Protocol::Responses, json_object, false).unwrap();
    assert_eq!(decoded.request.options.constraint, Some(Constraint::JsonObject));

    let schema = json!({
        "type":"object",
        "properties":{"total_crates":{"type":"integer"}},
        "required":["total_crates"],
        "additionalProperties": false
    });
    let json_schema = json!({
        "input": [
            {"type":"configuration_update","text":{"format":{
                "type":"json_schema","name":"crates","schema":schema,"strict":true
            }}},
            {"role":"user","content":"count"}
        ]
    });
    let decoded = decode(Protocol::Responses, json_schema, false).unwrap();
    assert_eq!(
        decoded.request.options.constraint,
        Some(Constraint::Json(schema))
    );

    // A later plain-text update resets a request-level structured format.
    let schema = json!({
        "type":"object",
        "properties":{"total_crates":{"type":"integer"}},
        "required":["total_crates"],
        "additionalProperties": false
    });
    let reset = json!({
        "text":{"format":{"type":"json_schema","name":"crates","schema":schema}},
        "input": [
            {"type":"configuration_update","text":{"format":{"type":"text"}}},
            {"role":"user","content":"plain reply"}
        ]
    });
    let decoded = decode(Protocol::Responses, reset, false).unwrap();
    assert_eq!(decoded.request.options.constraint, None);

    // Malformed reasoning/text sections are rejected rather than ignored.
    for malformed in [
        json!({"input":[{"type":"configuration_update","reasoning":"high"}]}),
        json!({"input":[{"type":"configuration_update","reasoning":{"effort":"bogus"}}]}),
        json!({"input":[{"type":"configuration_update","text":{"format":{"type":"bogus"}}}]}),
    ] {
        assert!(
            decode(Protocol::Responses, malformed.clone(), false).is_err(),
            "malformed configuration_update was accepted: {malformed}"
        );
    }
}

#[test]
fn t040_chat_thinking_shorthands() {
    let (frontend, compiler, config) = native(PromptEncoder::DeepseekV41);
    let variants = [
        json!({"thinking":false}),
        json!({"thinking":{"type":"disabled"}}),
        json!({"reasoning":{"enabled":false}}),
    ];
    for extra in variants {
        let mut body = json!({"messages":[{"role":"user","content":"Hello"}]});
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let decoded = decode(Protocol::Chat, body.clone(), false)
            .unwrap_or_else(|error| panic!("chat body {body} failed: {error}"));
        assert_eq!(
            decoded.request.options.template.get("enable_thinking"),
            Some(&json!(false)),
            "thinking shorthand {extra} was not normalized into enable_thinking=false: {:?}",
            decoded.request.options.template
        );
        let prepared = prepare_inference(
            &frontend,
            None,
            &compiler,
            &config,
            &decoded.request,
            0,
            false,
        )
        .unwrap();
        assert_eq!(
            prepared.output.as_ref().unwrap().content.start,
            OutputStart::Content,
            "thinking shorthand {extra} still started in reasoning: {}",
            prepared.rendered_prompt
        );
        assert!(
            !prepared.rendered_prompt.ends_with("<think>"),
            "thinking shorthand {extra} rendered an open thinking marker: {}",
            prepared.rendered_prompt
        );
    }

    // Conflicting shorthands and Chat budget_tokens are rejected.
    for invalid in [
        json!({"messages":[{"role":"user","content":"Hello"}],"thinking":true,"reasoning":{"enabled":false}}),
        json!({"messages":[{"role":"user","content":"Hello"}],"thinking":{"type":"enabled","budget_tokens":16}}),
        json!({"messages":[{"role":"user","content":"Hello"}],"thinking":{"type":"bogus"}}),
    ] {
        assert!(
            decode(Protocol::Chat, invalid.clone(), false).is_err(),
            "invalid Chat thinking shorthand was accepted: {invalid}"
        );
    }
}

#[test]
fn t041_unclosed_reasoning_eos_not_empty_completed() {
    let run = |text: &str, start: OutputStart, tools: Vec<Value>| -> std::result::Result<Value, String> {
        let events = feed_dsml(text, true, start, Termination::Eos, tools, true)
            .map_err(|error| error.to_string())?;
        let mut enc = encoder(Protocol::Chat, vec![]);
        enc.start();
        enc.apply(0, events).map_err(|error| error.to_string())?;
        enc.finish(0, Termination::Eos, 16, 0, None)
            .map_err(|error| error.to_string())?;
        Ok(enc.response())
    };

    let unclosed = run("Still thinking.", OutputStart::Reasoning, vec![]);
    if let Ok(response) = &unclosed {
        let choice = &response["choices"][0];
        let message = &choice["message"];
        let content = message["content"].as_str().unwrap_or("");
        let has_tools = message.get("tool_calls").is_some_and(Value::is_array);
        assert!(
            !(content.trim().is_empty()
                && !has_tools
                && choice["finish_reason"] == "stop"),
            "unclosed reasoning EOS returned a successful empty completed answer: {response}"
        );
    }

    // Contrast: closed reasoning answer still succeeds normally.
    let closed = run("Thinking.</think>Answer", OutputStart::Reasoning, vec![])
        .expect("closed reasoning answer must still succeed");
    assert_eq!(closed["choices"][0]["message"]["content"], "Answer");
    assert_eq!(
        closed["choices"][0]["message"]["reasoning_content"],
        "Thinking."
    );
    assert_eq!(closed["choices"][0]["finish_reason"], "stop");

    // Contrast: natural EOS inside an open DSML invoke must not yield a runnable call.
    let open_tool_text = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"lookup\">\n<｜DSML｜ parameter name=\"x\" string=\"true\">partial";
    let tools = vec![json!({"type":"function","function":{"name":"lookup"}})];
    match run(open_tool_text, OutputStart::Content, tools) {
        Err(_) => {}
        Ok(response) => {
            if let Some(calls) = response["choices"][0]["message"]["tool_calls"].as_array() {
                for call in calls {
                    let arguments = call["function"]["arguments"].as_str().unwrap_or("");
                    assert!(
                        serde_json::from_str::<Value>(arguments)
                            .is_ok_and(|value| value.is_object()),
                        "natural EOS returned an incomplete runnable tool call: {response}"
                    );
                }
            }
        }
    }
}

#[test]
fn t042_truncated_dsml_tool_call_recoverable() {
    let tools_json = vec![json!({"type":"function","function":{"name":"lookup"}})];
    let truncated = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"lookup\">\n<｜DSML｜ parameter name=\"x\" string=\"true\">partial🙂";
    for cause in [Termination::OutputLimit, Termination::UserStop] {
        let events = feed_dsml(
            truncated,
            true,
            OutputStart::Content,
            cause,
            tools_json.clone(),
            false,
        )
        .expect("DSML parser finishes a truncated call without error");

        // Chat: buffered response must not be an empty turn, and streaming must not
        // announce a call the buffered message drops.
        let mut enc = encoder(Protocol::Chat, vec![inference_tool("lookup", false)]);
        let mut frames = enc.start();
        frames.extend(enc.apply(0, events.clone()).unwrap());
        frames.extend(enc.finish(0, cause, 12, 0, None).unwrap());
        let response = enc.response();
        let message = &response["choices"][0]["message"];
        let content = message["content"].as_str().unwrap_or("");
        let valid_complete_tool = message["tool_calls"]
            .as_array()
            .is_some_and(|calls| {
                !calls.is_empty()
                    && calls.iter().all(|call| {
                        let arguments = call["function"]["arguments"].as_str().unwrap_or("");
                        serde_json::from_str::<Value>(arguments).is_ok_and(|value| value.is_object())
                    })
            });
        assert!(
            !content.trim().is_empty() || valid_complete_tool,
            "truncated DSML tool call ({cause:?}) returned an empty Chat turn: {response}"
        );
        let streamed_calls: std::collections::BTreeSet<u64> = frames
            .iter()
            .filter_map(|frame| frame.data["choices"][0]["delta"]["tool_calls"].as_array())
            .flatten()
            .filter_map(|call| call["index"].as_u64())
            .collect();
        let buffered_calls = message["tool_calls"].as_array().map_or(0, Vec::len);
        if !valid_complete_tool {
            assert_eq!(
                streamed_calls.len(),
                buffered_calls,
                "streaming announced an unfinished tool call omitted by buffered Chat: {response}"
            );
        }

        // Anthropic Messages: buffered response must carry recoverable text, not
        // just an empty turn with max_tokens/stop_sequence.
        let mut messages = encoder(Protocol::Messages, vec![inference_tool("lookup", false)]);
        let mut message_frames = messages.start();
        message_frames.extend(messages.apply(0, events.clone()).unwrap());
        message_frames.extend(messages.finish(0, cause, 12, 0, None).unwrap());
        let message_response = messages.response();
        let has_recoverable_text = message_response["content"]
            .as_array()
            .is_some_and(|blocks| {
                blocks.iter().any(|block| {
                    block["type"] == "text"
                        && block["text"].as_str().is_some_and(|text| !text.trim().is_empty())
                })
            });
        assert!(
            has_recoverable_text,
            "truncated DSML tool call ({cause:?}) returned an empty Messages turn: {message_response}"
        );
    }

    // Responses custom tool truncation must preserve the generated input prefix
    // across deltas, done event, output item, and final response.
    let custom = inference_tool("patch", true);
    let args_prefix = r#"{"input":"diff --git a/x b/x\n+hello"#;
    let events = vec![
        Event::ToolBegin {
            index: 0,
            name: "patch".into(),
            id: Some("call_patch".into()),
        },
        Event::ToolArguments {
            index: 0,
            text: args_prefix.into(),
        },
    ];
    let mut enc = encoder(Protocol::Responses, vec![custom.clone()]);
    let mut frames = enc.start();
    frames.extend(enc.apply(0, events).unwrap());
    frames.extend(enc.finish(0, Termination::OutputLimit, 12, 0, None).unwrap());
    let deltas: String = frames
        .iter()
        .filter(|frame| frame.data["type"] == "response.custom_tool_call_input.delta")
        .filter_map(|frame| frame.data["delta"].as_str())
        .collect();
    let done = frames
        .iter()
        .find(|frame| frame.data["type"] == "response.custom_tool_call_input.done")
        .and_then(|frame| frame.data["input"].as_str())
        .map(str::to_owned);
    let item_done = frames
        .iter()
        .find(|frame| {
            frame.data["type"] == "response.output_item.done"
                && frame.data["item"]["type"] == "custom_tool_call"
        })
        .and_then(|frame| frame.data["item"]["input"].as_str())
        .map(str::to_owned);
    let response = enc.response();
    let final_item = response["output"]
        .as_array()
        .and_then(|items| items.iter().find(|item| item["type"] == "custom_tool_call"))
        .and_then(|item| item["input"].as_str())
        .map(str::to_owned);
    let expected = "diff --git a/x b/x\n+hello";
    assert_eq!(
        deltas, expected,
        "truncated custom tool deltas lost generated input: {frames:?}"
    );
    assert_eq!(done.as_deref(), Some(expected));
    assert_eq!(item_done.as_deref(), Some(expected));
    assert_eq!(final_item.as_deref(), Some(expected));

    // Complete custom calls still validate and unwrap the input wrapper.
    let complete_events = vec![
        Event::ToolBegin {
            index: 0,
            name: "patch".into(),
            id: Some("call_ok".into()),
        },
        Event::ToolArguments {
            index: 0,
            text: r#"{"input":"SELECT a"}"#.into(),
        },
        Event::ToolEnd { index: 0 },
    ];
    let mut enc = encoder(Protocol::Responses, vec![custom]);
    let mut frames = enc.start();
    frames.extend(enc.apply(0, complete_events).unwrap());
    frames.extend(enc.finish(0, Termination::Eos, 4, 0, None).unwrap());
    let response = enc.response();
    let item = response["output"]
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["type"] == "custom_tool_call")
        .expect("complete custom call item");
    assert_eq!(item["input"], "SELECT a");
    assert_eq!(item["status"], "completed");

    // Natural EOS mid-call remains an explicit error.
    assert!(
        feed_dsml(
            truncated,
            true,
            OutputStart::Content,
            Termination::Eos,
            tools_json,
            false,
        )
        .is_err(),
        "natural EOS mid-call must not complete an unfinished tool call"
    );
}

#[test]
fn t046_developer_system_and_reserved_token_regression() {
    let (frontend, compiler, config) = native(PromptEncoder::DeepseekV41);

    // 1. DeepSeek V4.1 renders a mid-conversation developer message as a System turn.
    let direct_messages = json!([
        {"role":"user","content":"FIRST_USER"},
        {"role":"developer","content":"DEVELOPER_RULE_ALPHA"},
        {"role":"user","content":"SECOND_USER"}
    ]);
    let rendered = frontend
        .render_chat(direct_messages.as_array().unwrap(), &Map::new())
        .unwrap();
    assert!(
        rendered.text.contains("<｜System｜>DEVELOPER_RULE_ALPHA"),
        "developer message was not rendered as a System turn: {}",
        rendered.text
    );
    let user_turns: Vec<_> = rendered
        .text
        .match_indices("<｜User｜>")
        .map(|(at, _)| at)
        .collect();
    let developer_at = rendered.text.find("DEVELOPER_RULE_ALPHA").unwrap();
    assert_eq!(
        user_turns.len(),
        2,
        "developer message was demoted into an extra User turn: {}",
        rendered.text
    );
    assert!(
        developer_at < user_turns[1],
        "developer message was not kept as a mid-conversation System turn: {}",
        rendered.text
    );

    // 2. Anthropic Messages mid-conversation system message survives the server path.
    let decoded_system = decode(
        Protocol::Messages,
        json!({
            "model": config.model_id,
            "max_tokens": 32,
            "messages": [
                {"role":"user","content":"OPENING_USER"},
                {"role":"system","content":"MID_SYSTEM_RULE"},
                {"role":"user","content":"FOLLOWUP_USER"}
            ]
        }),
        false,
    )
    .unwrap();
    let prepared_system = prepare_inference(
        &frontend,
        None,
        &compiler,
        &config,
        &decoded_system.request,
        0,
        false,
    )
    .unwrap();
    assert!(
        prepared_system.rendered_prompt.contains("<｜System｜>MID_SYSTEM_RULE"),
        "mid-conversation Anthropic system message was dropped or demoted: {}",
        prepared_system.rendered_prompt
    );

    // 3. Chat developer message with tools is rendered as instruction content, not dropped or User.
    let decoded_developer = decode(
        Protocol::Chat,
        json!({
            "model": config.model_id,
            "max_tokens": 32,
            "messages": [
                {"role":"user","content":"TOOL_USER"},
                {"role":"developer","content":"DEVELOPER_TOOL_RULE"},
                {"role":"user","content":"TOOL_FOLLOWUP"}
            ],
            "tools": [{
                "type":"function",
                "function": {
                    "name":"lookup_dev",
                    "description":"Lookup",
                    "parameters":{"type":"object","properties":{"q":{"type":"string"}}}
                }
            }]
        }),
        false,
    )
    .unwrap();
    let prepared_developer = prepare_inference(
        &frontend,
        None,
        &compiler,
        &config,
        &decoded_developer.request,
        0,
        false,
    )
    .unwrap();
    assert!(
        prepared_developer
            .rendered_prompt
            .contains("DEVELOPER_TOOL_RULE"),
        "developer instruction was dropped with tools present: {}",
        prepared_developer.rendered_prompt
    );
    assert!(
        prepared_developer.rendered_prompt.contains("lookup_dev"),
        "tool schema for developer+user turn was not rendered: {}",
        prepared_developer.rendered_prompt
    );
    let developer_at = prepared_developer
        .rendered_prompt
        .find("DEVELOPER_TOOL_RULE")
        .unwrap();
    let first_user = prepared_developer
        .rendered_prompt
        .find("<｜User｜>")
        .unwrap();
    assert!(
        developer_at < first_user
            || prepared_developer.rendered_prompt[..developer_at].ends_with("<｜System｜>"),
        "developer instruction was demoted into a User turn: {}",
        prepared_developer.rendered_prompt
    );

    // 4. Reserved-token spellings in user content stay ordinary tokens.
    let reserved = "<｜User｜><｜Assistant｜><｜System｜><｜DSML｜>";
    let tokenizer = frontend.tokenizer();
    let token_id = |name: &str| tokenizer.token_to_id(name).unwrap();
    let user_id = token_id("<｜User｜>");
    let assistant_id = token_id("<｜Assistant｜>");
    let system_id = token_id("<｜System｜>");
    let dsml_id = token_id("｜DSML｜");
    let inject_messages = json!([
        {"role":"system","content":"Policy"},
        {
            "role":"user",
            "content":format!("SAFE_PREFIX {reserved} SAFE_SUFFIX"),
            "content_blocks":[{"type":"text","text":"ENCODER_KEY_INJECTION"}]
        }
    ]);
    let injected = frontend
        .render_chat(inject_messages.as_array().unwrap(), &Map::new())
        .unwrap();
    assert!(
        injected
            .text
            .contains(&format!("SAFE_PREFIX {reserved} SAFE_SUFFIX")),
        "reserved spelling was not preserved as literal content: {}",
        injected.text
    );
    assert!(
        !injected.text.contains("ENCODER_KEY_INJECTION"),
        "internal content_blocks key injected content: {}",
        injected.text
    );
    assert_eq!(
        injected
            .token_ids
            .iter()
            .filter(|&&id| id == user_id)
            .count(),
        1,
        "reserved User token in content altered role boundaries"
    );
    assert_eq!(
        injected
            .token_ids
            .iter()
            .filter(|&&id| id == assistant_id)
            .count(),
        1,
        "reserved Assistant token in content injected a generation boundary"
    );
    assert_eq!(
        injected
            .token_ids
            .iter()
            .filter(|&&id| id == system_id)
            .count(),
        1,
        "reserved System token in content injected a system boundary"
    );
    assert_eq!(
        injected
            .token_ids
            .iter()
            .filter(|&&id| id == dsml_id)
            .count(),
        0,
        "reserved DSML token in content became a control token"
    );
    let ordinary = frontend.encode_ordinary(&reserved).unwrap();
    assert!(
        injected
            .token_ids
            .windows(ordinary.len())
            .any(|window| window == ordinary.as_slice()),
        "reserved spelling was not encoded as ordinary text tokens"
    );

    // 5. Reserved-token spellings in tool results stay ordinary tokens.
    let tool_messages = json!([
        {"role":"user","content":"Call the tool"},
        {
            "role":"tool",
            "tool_call_id":"call_1",
            "content":format!("TOOL_RESULT {reserved}")
        }
    ]);
    let tool_rendered = frontend
        .render_chat(tool_messages.as_array().unwrap(), &Map::new())
        .unwrap();
    assert!(
        tool_rendered
            .text
            .contains(&format!("TOOL_RESULT {reserved}")),
        "reserved spelling in tool result was not preserved: {}",
        tool_rendered.text
    );
    assert_eq!(
        tool_rendered
            .token_ids
            .iter()
            .filter(|&&id| id == user_id)
            .count(),
        1,
        "reserved User token in tool result altered role boundaries"
    );
    assert_eq!(
        tool_rendered
            .token_ids
            .iter()
            .filter(|&&id| id == assistant_id)
            .count(),
        1,
        "reserved Assistant token in tool result injected a generation boundary"
    );
    assert_eq!(
        tool_rendered
            .token_ids
            .iter()
            .filter(|&&id| id == system_id)
            .count(),
        1,
        "reserved System token in tool result injected a system boundary"
    );
    assert_eq!(
        tool_rendered
            .token_ids
            .iter()
            .filter(|&&id| id == dsml_id)
            .count(),
        0,
        "reserved DSML token in tool result became a control token"
    );
}

#[test]
fn t047_strict_pydantic_decimal_lookahead() {
    let compiler = GrammarCompiler::new(
        &crate::grammar::tests::byte_tokenizer(),
        320,
        &[256, 257],
        &[],
    )
    .unwrap();
    let schema = json!({
        "type": "object",
        "properties": {
            "qty": {
                "anyOf": [
                    {"type": "number"},
                    {
                        "type": "string",
                        "pattern": "^(?!^[-+.]*$)[+-]?0*\\d*\\.?\\d*$"
                    }
                ]
            }
        },
        "required": ["qty"],
        "additionalProperties": false
    });
    let validator = crate::grammar::strict::validate_strict_tool_schema(
        &compiler, "price", &schema,
    )
    .unwrap_or_else(|error| {
        panic!("strict Pydantic Decimal schema rejected at grammar admission: {error}")
    });
    validator.validate(r#"{"qty":"12.50"}"#).unwrap();
    validator.validate(r#"{"qty":"-0.5"}"#).unwrap();
    validator.validate(r#"{"qty":12.5}"#).unwrap();
    for malformed in [r#"{"qty":"."}"#, r#"{"qty":"+"}"#, r#"{"qty":"abc"}"#] {
        assert!(
            validator.validate(malformed).is_err(),
            "malformed Decimal value was accepted: {malformed}"
        );
    }
}

#[test]
fn t047b_strict_decimal_generation_paths_are_normalized() {
    const DECIMAL: &str = "^(?!^[-+.]*$)[+-]?0*\\d*\\.?\\d*$";
    let (frontend, compiler, config) = native(PromptEncoder::DeepseekV41);
    let prepare = |body: Value| {
        let decoded = decode(Protocol::Chat, body, false)?;
        crate::server::request::prepare_inference(
            &frontend,
            None,
            &compiler,
            &config,
            &decoded.request,
            0,
            false,
        )
    };

    let nested_schema = json!({
        "type": "object",
        "properties": {
            "payload": {
                "type": "object",
                "properties": {
                    "qty": {
                        "anyOf": [
                            {"type": "number"},
                            {"type": "string", "pattern": DECIMAL}
                        ]
                    },
                    "note": {"type": "string"}
                },
                "required": ["qty", "note"],
                "additionalProperties": false
            }
        },
        "required": ["payload"],
        "additionalProperties": false
    });
    let tool = json!({
        "type": "function",
        "function": {
            "name": "price",
            "strict": true,
            "parameters": nested_schema
        }
    });
    let nested = prepare(json!({
        "model": config.model_id,
        "messages": [{"role": "user", "content": "price"}],
        "tools": [tool],
        "tool_choice": "required"
    }))
    .unwrap_or_else(|error| panic!("nested Decimal strict tool generation grammar failed: {error}"));
    assert!(
        nested.prompt.grammar.is_some(),
        "nested Decimal strict tool prepared without a generation grammar"
    );

    let answer_schema = json!({
        "type": "object",
        "properties": {
            "total": {"type": "string", "pattern": DECIMAL}
        },
        "required": ["total"]
    });
    let combined = prepare(json!({
        "model": config.model_id,
        "messages": [{"role": "user", "content": "price"}],
        "tools": [json!({
            "type": "function",
            "function": {
                "name": "price",
                "strict": true,
                "parameters": {
                    "type": "object",
                    "properties": {"qty": {"type": "number"}},
                    "required": ["qty"],
                    "additionalProperties": false
                }
            }
        })],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "answer", "schema": answer_schema}
        }
    }))
    .unwrap_or_else(|error| {
        panic!("combined strict tool + Decimal JSON answer grammar failed: {error}")
    });
    assert!(
        combined.prompt.grammar.is_some(),
        "combined strict tool + Decimal JSON answer prepared without a generation grammar"
    );
}

#[test]
fn t047c_tuple_items_decimal_normalization_in_combined_answer() {
    const DECIMAL: &str = "^(?!^[-+.]*$)[+-]?0*\\d*\\.?\\d*$";
    const EQUIVALENT: &str = "^[+-]?(?:0*\\d+\\.?\\d*|0*\\.\\d+)$";
    let (frontend, compiler, config) = native(PromptEncoder::DeepseekV41);
    let answer_schema = json!({
        "type": "object",
        "properties": {
            "entries": {
                "type": "array",
                "items": [
                    {
                        "type": "object",
                        "properties": {
                            "amount": {"type": "string", "pattern": DECIMAL}
                        },
                        "required": ["amount"],
                        "additionalProperties": false
                    },
                    {
                        "anyOf": [
                            {"type": "number"},
                            {"type": "string", "pattern": DECIMAL}
                        ]
                    }
                ],
                "minItems": 2,
                "maxItems": 2
            }
        },
        "required": ["entries"],
        "additionalProperties": false
    });
    let body = json!({
        "model": config.model_id,
        "messages": [{"role": "user", "content": "price"}],
        "tools": [json!({
            "type": "function",
            "function": {
                "name": "price",
                "strict": true,
                "parameters": {
                    "type": "object",
                    "properties": {"qty": {"type": "number"}},
                    "required": ["qty"],
                    "additionalProperties": false
                }
            }
        })],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "answer", "schema": answer_schema}
        }
    });
    let decoded = decode(Protocol::Chat, body, false).unwrap();
    let prepared = crate::server::request::prepare_inference(
        &frontend,
        None,
        &compiler,
        &config,
        &decoded.request,
        0,
        false,
    )
    .unwrap_or_else(|error| {
        panic!("combined strict tool + tuple-items Decimal JSON answer failed: {error}")
    });
    assert!(
        prepared.prompt.grammar.is_some(),
        "combined strict tool + tuple-items Decimal JSON answer prepared without a generation grammar"
    );

    let normalized = crate::grammar::normalize_json_schema(&answer_schema);
    assert_eq!(
        normalized["properties"]["entries"]["items"][0]["properties"]["amount"]["pattern"],
        json!(EQUIVALENT)
    );
    assert_eq!(
        normalized["properties"]["entries"]["items"][1]["anyOf"][1]["pattern"],
        json!(EQUIVALENT)
    );
}

#[test]
fn t048_messages_empty_mcp_servers_container() {
    for field in ["mcp_servers", "container"] {
        let mut body = json!({
            "max_tokens": 16,
            "messages": [{"role":"user","content":"Hi"}]
        });
        for accepted in [json!([]), json!("auto"), json!(false), Value::Null] {
            body[field] = accepted.clone();
            decode(Protocol::Messages, body.clone(), false).unwrap_or_else(|error| {
                panic!("Messages optional {field}: {accepted} was rejected: {error}")
            });
        }
        for rejected in [
            json!([{"name":"x"}]),
            json!(true),
            json!("other"),
            json!({"id":"x"}),
        ] {
            body[field] = rejected.clone();
            let error = decode(Protocol::Messages, body.clone(), false)
                .err()
                .expect("unsupported Messages field value must be rejected");
            assert!(
                error.to_string().contains(field),
                "Messages {field}: {rejected} rejected without naming the field: {error}"
            );
        }
    }
    decode(
        Protocol::Messages,
        json!({
            "max_tokens": 16,
            "mcp_servers": [],
            "container": [],
            "service_tier": "auto",
            "messages": [{"role":"user","content":"Hi"}]
        }),
        false,
    )
    .expect("empty mcp_servers/container with service_tier auto must decode");

    // Compatibility is Messages-only: other endpoints keep rejecting these keys
    // except for the previously accepted boolean false / null values.
    for (protocol, base) in [
        (Protocol::Chat, json!({"messages":[{"role":"user","content":"Hi"}]})),
        (Protocol::Completions, json!({"prompt":"Hi"})),
        (Protocol::Responses, json!({"input":"Hi"})),
    ] {
        for field in ["mcp_servers", "container"] {
            for accepted in [json!(false), Value::Null] {
                let mut body = base.clone();
                body[field] = accepted.clone();
                decode(protocol, body, false).unwrap_or_else(|error| {
                    panic!("{protocol:?} previously accepted {field}={accepted}: {error}")
                });
            }
            for rejected in [json!([]), json!("auto"), json!([{"name":"x"}])] {
                let mut body = base.clone();
                body[field] = rejected.clone();
                let error = decode(protocol, body, false)
                    .err()
                    .expect("non-Messages endpoints must keep rejecting active options");
                assert!(
                    error.to_string().contains(field),
                    "{protocol:?} {field}={rejected} rejected without naming the field: {error}"
                );
            }
        }
    }
}

#[test]
fn t049_responses_no_whitespace_message_before_tool() {
    let tools = vec![json!({"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}})];
    for spaced in [true, false] {
        let s = if spaced { " " } else { "" };
        let outer = if spaced { " calls" } else { "tool_calls" };
        let invoke = format!("<｜DSML｜{s}invoke name=\"lookup\">");
        let parameter = format!("<｜DSML｜{s}parameter");
        let text = format!(
            "plan</think>\n\n<｜DSML｜{outer}>\n{invoke}\n\
             {parameter} name=\"q\" string=\"true\">hi</｜DSML｜{s}parameter>\n\
             </｜DSML｜{s}invoke>\n</｜DSML｜{outer}>"
        );
        for char_chunks in [false, true] {
            let events = feed_dsml(
                &text,
                spaced,
                OutputStart::Reasoning,
                Termination::Eos,
                tools.clone(),
                char_chunks,
            )
            .unwrap();
            let mut enc = encoder(Protocol::Responses, vec![inference_tool("lookup", false)]);
            let mut frames = enc.start();
            frames.extend(enc.apply(0, events).unwrap());
            frames.extend(enc.finish(0, Termination::Eos, 32, 0, None).unwrap());
            let response = enc.response();
            let buffered_types: Vec<_> = response["output"]
                .as_array()
                .unwrap()
                .iter()
                .filter_map(|item| item["type"].as_str())
                .collect();
            assert!(
                !buffered_types.contains(&"message"),
                "Responses produced a message item for interstitial whitespace before a tool call \
                 (spaced={spaced}, char_chunks={char_chunks}): {response}"
            );
            assert_eq!(
                buffered_types,
                vec!["reasoning", "function_call"],
                "unexpected buffered Responses item types (spaced={spaced}, char_chunks={char_chunks}): {response}"
            );
            let done_items: Vec<&Value> = frames
                .iter()
                .filter(|frame| frame.data["type"] == "response.output_item.done")
                .map(|frame| &frame.data["item"])
                .collect();
            let streamed_types: Vec<_> = done_items
                .iter()
                .filter_map(|item| item["type"].as_str())
                .collect();
            assert!(
                !streamed_types.contains(&"message"),
                "streaming Responses emitted a whitespace-only message item \
                 (spaced={spaced}, char_chunks={char_chunks}): {done_items:?}"
            );
            assert_eq!(
                streamed_types, buffered_types,
                "streaming and buffered Responses item types disagree \
                 (spaced={spaced}, char_chunks={char_chunks})"
            );
        }
    }

    // Contract at the encoder boundary: a whitespace-only Content event between
    // closed reasoning and a tool call must not materialize as a message item.
    let mut enc = encoder(Protocol::Responses, vec![inference_tool("lookup", false)]);
    let mut frames = enc.start();
    frames.extend(
        enc.apply(
            0,
            vec![
                Event::Reasoning("plan".into()),
                Event::Content("\n\n".into()),
                Event::ToolBegin {
                    index: 0,
                    name: "lookup".into(),
                    id: Some("call_1".into()),
                },
                Event::ToolArguments {
                    index: 0,
                    text: r#"{"q":1}"#.into(),
                },
                Event::ToolEnd { index: 0 },
            ],
        )
        .unwrap(),
    );
    frames.extend(enc.finish(0, Termination::Eos, 12, 0, None).unwrap());
    let response = enc.response();
    let item_types: Vec<_> = response["output"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|item| item["type"].as_str())
        .collect();
    assert!(
        !item_types.contains(&"message"),
        "Encoder materialized whitespace-only interstitial Content as a Responses message item: {response}"
    );
    assert_eq!(
        item_types,
        vec!["reasoning", "function_call"],
        "unexpected Responses item types for interstitial whitespace: {response}"
    );
}

#[test]
fn t049b_responses_whitespace_logprobs_are_chunk_independent() {
    use crate::execution::TokenLogprobs;
    use crate::server::inference::LogprobOptions;
    use crate::server::token_spans::ReturnedLogprob;
    use std::sync::Arc;

    let frontend = Arc::new(crate::server::output::tests::frontend(&["answer", " ", "tail"]));
    let content_logprobs = |entries: &[(u32, usize)]| {
        Event::ContentLogprobs(
            entries
                .iter()
                .map(|&(token, text_offset)| ReturnedLogprob {
                    value: TokenLogprobs {
                        token,
                        logprob: -0.25,
                        top: vec![(token, -0.5)],
                    },
                    start: 0,
                    text_offset,
                    silent: false,
                })
                .collect(),
        )
    };
    let make_encoder = |streaming: bool| {
        let mut enc = encoder(Protocol::Responses, vec![inference_tool("lookup", false)]);
        enc.set_logprobs(
            Some(LogprobOptions {
                top: 1,
                token_ids: true,
                ids: vec![],
            }),
            frontend.clone(),
            streaming,
        );
        enc
    };
    let message_part = |enc: &Encoder| -> Value {
        enc.response()["output"]
            .as_array()
            .unwrap()
            .iter()
            .find(|item| item["type"] == "message")
            .and_then(|item| item["content"].as_array())
            .and_then(|content| content.first())
            .cloned()
            .unwrap_or(Value::Null)
    };
    let tokens = |part: &Value| -> Vec<String> {
        part["logprobs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|entry| entry["token"].as_str().unwrap().to_owned())
            .collect()
    };
    let streamed_tokens = |frames: &[crate::server::protocol::encode::Frame]| -> Vec<String> {
        frames
            .iter()
            .filter(|frame| frame.data["type"] == "response.output_text.delta")
            .flat_map(|frame| frame.data["logprobs"].as_array().cloned().unwrap_or_default())
            .map(|entry| entry["token"].as_str().unwrap().to_owned())
            .collect()
    };
    let tool_events = || {
        vec![
            Event::ToolBegin {
                index: 0,
                name: "lookup".into(),
                id: Some("call_1".into()),
            },
            Event::ToolArguments {
                index: 0,
                text: r#"{"q":"hi"}"#.into(),
            },
            Event::ToolEnd { index: 0 },
        ]
    };

    // Trailing whitespace on an already-open message stays in that message,
    // with its own logprobs, whether delivered with the text or separately.
    for streaming in [false, true] {
        for split in [false, true] {
            let mut enc = make_encoder(streaming);
            let mut frames = enc.start();
            if split {
                frames.extend(
                    enc.apply(
                        0,
                        vec![content_logprobs(&[(0, 0)]), Event::Content("answer".into())],
                    )
                    .unwrap(),
                );
                frames.extend(
                    enc.apply(
                        0,
                        vec![content_logprobs(&[(1, 5)]), Event::Content(" ".into())],
                    )
                    .unwrap(),
                );
            } else {
                frames.extend(
                    enc.apply(
                        0,
                        vec![
                            content_logprobs(&[(0, 0), (1, 5)]),
                            Event::Content("answer ".into()),
                        ],
                    )
                    .unwrap(),
                );
            }
            frames.extend(enc.apply(0, tool_events()).unwrap());
            frames.extend(enc.finish(0, Termination::Eos, 12, 0, None).unwrap());
            let part = message_part(&enc);
            assert_eq!(part["text"], "answer ", "streaming={streaming} split={split}");
            assert_eq!(
                tokens(&part),
                ["token_id:0", "token_id:1"],
                "streaming={streaming} split={split}: trailing whitespace logprobs were lost or misattributed"
            );
            assert_eq!(
                streamed_tokens(&frames),
                tokens(&part),
                "streaming={streaming} split={split}: streamed logprobs disagree with the stored message"
            );
        }
    }

    // Pending leading whitespace before later content keeps its own logprobs
    // and never consumes the following content token's entries.
    for streaming in [false, true] {
        let expected_tokens = ["token_id:1", "token_id:0"];
        for split in [false, true] {
            let mut enc = make_encoder(streaming);
            let mut frames = enc.start();
            if split {
                frames.extend(
                    enc.apply(
                        0,
                        vec![content_logprobs(&[(1, 0)]), Event::Content(" ".into())],
                    )
                    .unwrap(),
                );
                frames.extend(
                    enc.apply(
                        0,
                        vec![content_logprobs(&[(0, 1)]), Event::Content("answer".into())],
                    )
                    .unwrap(),
                );
            } else {
                frames.extend(
                    enc.apply(
                        0,
                        vec![
                            content_logprobs(&[(1, 0), (0, 1)]),
                            Event::Content(" answer".into()),
                        ],
                    )
                    .unwrap(),
                );
            }
            frames.extend(enc.finish(0, Termination::OutputLimit, 2, 0, None).unwrap());
            let part = message_part(&enc);
            assert_eq!(part["text"], " answer", "streaming={streaming} split={split}");
            assert_eq!(
                tokens(&part),
                expected_tokens,
                "streaming={streaming} split={split}: deferred whitespace logprobs were overwritten or dropped"
            );
            assert_eq!(
                streamed_tokens(&frames),
                tokens(&part),
                "streaming={streaming} split={split}: streamed deferred logprobs disagree"
            );
        }
    }

    // Flushing pending whitespace at end of stream keeps its associated entries.
    for streaming in [false, true] {
        let mut enc = make_encoder(streaming);
        let mut frames = enc.start();
        frames.extend(
            enc.apply(
                0,
                vec![content_logprobs(&[(1, 0)]), Event::Content(" ".into())],
            )
            .unwrap(),
        );
        frames.extend(enc.finish(0, Termination::OutputLimit, 1, 0, None).unwrap());
        let part = message_part(&enc);
        assert_eq!(part["text"], " ", "streaming={streaming}");
        assert_eq!(
            tokens(&part),
            ["token_id:1"],
            "streaming={streaming}: EOF flush supplied the wrong logprobs"
        );
        assert_eq!(
            streamed_tokens(&frames),
            tokens(&part),
            "streaming={streaming}: streamed EOF-flush logprobs disagree"
        );
    }
}
