/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! End-to-end single-port HTTP/1.1 + HTTP/2 gRPC integration tests for
//! `ContinuationService` (`GetCapabilities`, `CreateContinuation`,
//! `GetContinuation`, `DeleteContinuation`, streaming `Append`, bidirectional
//! `Session` with strict tools and `CancelTurn`, and Bearer auth).

use super::*;
use crate::server::{
    continuations::ContinuationStore,
    grpc::proto::{
        AnswerConstraint, AppendChunk, AppendHeader, AppendRequest, CancelTurn,
        ConversationMessage, CreateContinuationRequest, DeleteContinuationRequest,
        GetCapabilitiesRequest, GetContinuationRequest, MessagePart, Role, SessionClientEvent,
        StartTurn, ToolChoice, ToolChoiceMode, ToolDefinition, ToolResultPart, answer_constraint,
        append_request, continuation_service_client::ContinuationServiceClient, message_part,
        session_client_event, session_server_event,
    },
    router,
};
use axum::http::StatusCode;
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    net::SocketAddr,
    sync::atomic::{AtomicUsize, Ordering},
    time::Duration,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tonic::{Code, Request, metadata::MetadataValue, transport::Endpoint};

/// ChatML template with `<think>...</think>` reasoning and Qwen tool calls.
const GRPC_TOOL_TEMPLATE: &str = concat!(
    "{% if tools %}<|im_start|>tools\n{{ tools | tojson }}<|im_end|>\n{% endif %}",
    "{% for m in messages %}<|im_start|>{{ m.role }}\n",
    "{% if m.reasoning_content %}<think>{{ m.reasoning_content }}</think>{% endif %}",
    "{% if m.content is string %}{{ m.content }}{% endif %}",
    "{% if m.tool_calls %}{% for tc in m.tool_calls %}",
    "<tool_call><function={{ tc.function.name }}>",
    "{% for k, v in tc.function.arguments|items %}<parameter={{ k }}>{{ v }}</parameter>{% endfor %}",
    "</function></tool_call>",
    "{% endfor %}{% endif %}",
    "{% if not (loop.last and continue_final_message) %}<|im_end|>\n{% mark %}{% endif %}",
    "{% endfor %}{% if not continue_final_message %}<|im_start|>assistant{{ '\n' }}{% endif %}"
);

/// Byte-level ChatML tokenizer over `template`, with the id of its end-of-turn token.
fn chatml_frontend(template: &str) -> (Frontend, u32) {
    static SERIAL: AtomicUsize = AtomicUsize::new(0);
    let directory = std::env::temp_dir().join(format!(
        "flare-grpc-test-{}-{}",
        std::process::id(),
        SERIAL.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::create_dir_all(&directory);
    let mut alphabet: Vec<_> = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet()
        .into_iter()
        .collect();
    alphabet.sort_unstable();
    let vocabulary: tokenizers::models::bpe::Vocab = alphabet
        .into_iter()
        .enumerate()
        .map(|(id, ch)| (ch.to_string(), id as u32))
        .collect();
    let mut tokenizer = tokenizers::Tokenizer::new(
        tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(vocabulary, vec![])
            .build()
            .unwrap(),
    );
    tokenizer.with_pre_tokenizer(Some(
        tokenizers::pre_tokenizers::byte_level::ByteLevel::new(false, true, false),
    ));
    tokenizer.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
    tokenizer
        .add_special_tokens(
            [
                "<|im_start|>",
                "<|im_end|>",
                "<think>",
                "</think>",
                "<tool_call>",
                "</tool_call>",
            ]
            .map(|s| tokenizers::AddedToken::from(s, true)),
        )
        .unwrap();
    let eos = tokenizer.token_to_id("<|im_end|>").unwrap();
    let tok_bytes = tokenizer.to_string(false).unwrap();
    let tok_path = directory.join("tokenizer.json");
    let tpl_path = directory.join("chat_template.jinja");
    std::fs::write(&tok_path, &tok_bytes).unwrap();
    std::fs::write(&tpl_path, template).unwrap();
    let frontend = Frontend::load(
        FrontendAssets {
            tokenizer: Asset {
                path: tok_path,
                sha256: format!("{:x}", Sha256::digest(tok_bytes.as_bytes())),
                range: None,
            },
            tokens: crate::frontend::TokenizerSettings::default(),
            chat_template: Some(Asset {
                path: tpl_path,
                sha256: format!("{:x}", Sha256::digest(template.as_bytes())),
                range: None,
            }),
        },
        serde_json::Map::new(),
    )
    .unwrap();
    let _ = std::fs::remove_dir_all(&directory);
    (frontend, eos)
}

/// Byte-level ChatML fixture with `<think>...</think>` reasoning and Qwen tool calls.
fn grpc_tool_fixture() -> Fixture {
    let (frontend, eos) = chatml_frontend(GRPC_TOOL_TEMPLATE);
    let mut fixture = Fixture::new();
    fixture.frontend = frontend;
    fixture.config.eos_token_ids = vec![eos];
    fixture.config.limits.max_sequence_tokens = 16_384;
    fixture.config.max_new_tokens = 512;
    fixture.config.logprob_token_id_capacity = 16;
    fixture.config.contract.frontend.assistant_marker = "<|im_start|>assistant\n".into();
    fixture.config.contract.frontend.reasoning = Some(crate::model::contract::ReasoningParser {
        kind: crate::model::contract::ReasoningParserKind::ThinkTags,
        open: "<think>".into(),
        close: "</think>".into(),
        wrapping_newlines: 0,
        terminal_markers: Vec::new(),
    });
    fixture.config.contract.frontend.tools = Some(crate::model::contract::ToolParser {
        kind: crate::model::contract::ToolParserKind::QwenCoder,
        open: "<tool_call>".into(),
        close: "</tool_call>".into(),
        tag_separator: "=".into(),
        wrapping_newlines: 0,
        args_marker: String::new(),
        call_id_marker: String::new(),
    });
    for graph in &mut fixture.config.contract.graphs {
        graph.inputs.retain(|binding| {
            !matches!(
                binding.source,
                crate::model::contract::ValueSource::ImageFeatureIndex
                    | crate::model::contract::ValueSource::ImageFeatureSlot
            )
        });
    }
    fixture
}

async fn spawn_grpc_http_server(
    api_key: Option<String>,
    served_names: Vec<String>,
    has_grammar_delivery: bool,
    reasoning_effort: Option<crate::model::contract::EnumValues>,
) -> (
    SocketAddr,
    Arc<Frontend>,
    mpsc::Receiver<WorkerMessage>,
    tokio::task::JoinHandle<()>,
) {
    spawn_grpc_http_server_from(
        grpc_tool_fixture(),
        api_key,
        served_names,
        has_grammar_delivery,
        reasoning_effort,
    )
    .await
}

async fn spawn_grpc_http_server_from(
    fixture: Fixture,
    api_key: Option<String>,
    served_names: Vec<String>,
    has_grammar_delivery: bool,
    reasoning_effort: Option<crate::model::contract::EnumValues>,
) -> (
    SocketAddr,
    Arc<Frontend>,
    mpsc::Receiver<WorkerMessage>,
    tokio::task::JoinHandle<()>,
) {
    let (addr, frontend, receiver, _admin_rx, server_task) = spawn_grpc_http_server_with_admin(
        fixture,
        api_key,
        served_names,
        has_grammar_delivery,
        reasoning_effort,
    )
    .await;
    (addr, frontend, receiver, server_task)
}

async fn spawn_grpc_http_server_with_admin(
    mut fixture: Fixture,
    api_key: Option<String>,
    served_names: Vec<String>,
    has_grammar_delivery: bool,
    reasoning_effort: Option<crate::model::contract::EnumValues>,
) -> (
    SocketAddr,
    Arc<Frontend>,
    mpsc::Receiver<WorkerMessage>,
    mpsc::Receiver<AdminCommand>,
    tokio::task::JoinHandle<()>,
) {
    let vocabulary = fixture.frontend.tokenizer().get_vocab_size(true);
    fixture.config.contract.vocabulary = vocabulary;
    fixture.config.contract.input_vocabulary = vocabulary;
    fixture.config.sampling_defaults.top_k = -1;
    fixture.config.contract.frontend.reasoning_effort = reasoning_effort;
    let declared_effort = fixture.config.contract.frontend.reasoning_effort.clone();
    let delimiters =
        crate::model::reasoning_delimiter_tokens(&fixture.frontend, &fixture.config.contract.frontend)
            .unwrap();
    let grammar = crate::grammar::GrammarCompiler::new(
        fixture.frontend.tokenizer(),
        vocabulary,
        &fixture.config.eos_token_ids,
        &delimiters,
    )
    .unwrap();
    let (sender, receiver) = mpsc::sync_channel::<WorkerMessage>(16);
    let (admin_tx, admin_rx) = mpsc::sync_channel(16);
    let model = Arc::new(ModelRuntime {
        sender,
        admin_tx,
        stop: Arc::new(AtomicBool::new(false)),
        healthy: Arc::new(AtomicBool::new(true)),
        sleep_controller: Arc::new(Mutex::new(None)),
        sleep_state: Arc::new(Mutex::new(crate::execution::SleepStatus::default())),
        sleep_transitioning: Arc::new(AtomicBool::new(false)),
        active_vips: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        config: Arc::new(fixture.config),
        diffusion_catalog: None,
        event_capacity: 256,
        capacity: Arc::new(tokio::sync::Semaphore::new(8)),
        thread: Mutex::new(None),
        shutdown: Mutex::new(Some(Shutdown {
            drained: true,
            error: None,
        })),
        finished: Arc::new((Mutex::new(true), Condvar::new())),
        metrics: fixture.metrics,
        input_store: None,
        has_grammar_delivery,
        manifest_buffers: Arc::new(Vec::new()),
        world_size: 1,
        max_resume_batch: 0,
        has_scored_prefill: false,
        tap_hub: crate::server::observatory::TapHub::new(),
        engram_overlays: Vec::new(),
        engram_tables: Vec::new(),
        lora_span_decode_skip: true,
    });
    let manifest = crate::model::testing::manifest(model.config());
    let capabilities = Arc::new(
        crate::model::CoreCapabilities::from_contract(&model.config().contract, &manifest)
            .unwrap(),
    );
    // Serving loads the declared vocabulary into the frontend, so the fixture does too.
    let frontend = Arc::new(fixture.frontend.with_reasoning_effort(declared_effort));
    let continuations = Arc::new(ContinuationStore::default());
    let response_model =
        crate::server::models::response_name(model.config(), &served_names).to_owned();
    let aliases = crate::server::models::ModelAliases::empty_for_test(
        model.config(),
        capabilities.clone(),
        &served_names,
    );
    let state = Arc::new(crate::server::HttpState {
        first_response: Arc::new(crate::server::latency::FirstResponseSamples::default()),
        log_to_stderr: false,
        runtime: crate::server::ServingRuntime::Text {
            model,
            grammar: Some(Arc::new(grammar)),
        },
        capabilities,
        frontend: frontend.clone(),
        images: None,
        frontend_slots: Arc::new(tokio::sync::Semaphore::new(2)),
        ingress_slots: Arc::new(tokio::sync::Semaphore::new(8)),
        websockets: Arc::default(),
        control_slots: Arc::new(tokio::sync::Semaphore::new(16)),
        telemetry_slots: Arc::new(tokio::sync::Semaphore::new(16)),
        max_body_bytes: 1024 * 1024,
        frontend_capacity: 2,
        ingress_capacity: 8,
        run: crate::server::run_id(),
        ids: Default::default(),
        api_key,
        allowed_origins: Vec::new(),
        admin_api_key: None,
        allow_unauthenticated_admin: false,
        owner_header: None,
        enable_grpc_continuations: true,
        videos: None,
        voice_store: None,
        responses: Arc::new(crate::server::responses::ResponseStore::default()),
        continuations,
        served_names: served_names.clone(),
        thinking_token_budget: None,
        thinking_loop_guard: crate::server::ThinkingLoopGuardMode::Off,
        alias_thinking_loop_guards: std::collections::BTreeMap::new(),
        context_hint: String::new(),
        capacity_hint: String::new(),
        response_model,
        started: std::time::Instant::now(),
        generated: Default::default(),
        accepting: Mutex::new(true),
        sleep_paused_admission: AtomicBool::new(false),
        sleep_on_idle: None,
        sleep_on_idle_level: crate::execution::IdleSleepLevel::Auto,
        wake_on_request: false,
        last_activity_ms: std::sync::atomic::AtomicU64::new(0),
        shutdown_tx: tokio::sync::watch::channel(false).0,
        admin_lock: Arc::new(tokio::sync::Mutex::new(())),
        in_flight_wake: Mutex::new(None),
        chat_prefixes: Mutex::new(crate::server::http::ChatPrefixCache::default()),
        traces: Arc::new(crate::server::traces::TraceStore::default()),
        streams: Arc::new(crate::stream::StreamManager::default()),
        aliases,
        overlays: crate::server::overlays::OverlayManager::empty(),
        observatory: crate::server::observatory::ObservatoryState::empty(),
        qos: None,
    });
    let app = router(state, &served_names, 1024 * 1024);
    let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = tcp.local_addr().unwrap();
    let listener = crate::server::listener::HttpListener::with_limits(tcp, false, 64);
    let server_task = tokio::spawn(async move {
        let _ = crate::server::listener::serve_http(listener, app, std::future::pending()).await;
    });
    (addr, frontend, receiver, admin_rx, server_task)
}

async fn http_get_json(addr: SocketAddr, uri: &str, bearer: Option<&str>) -> (StatusCode, Value) {
    let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
    let mut req = format!("GET {uri} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n");
    if let Some(token) = bearer {
        req.push_str(&format!("Authorization: Bearer {token}\r\n"));
    }
    req.push_str("\r\n");
    stream.write_all(req.as_bytes()).await.unwrap();
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await.unwrap();
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("HTTP response header separator");
    let header_str = std::str::from_utf8(&raw[..split]).unwrap();
    let code_u16: u16 = header_str
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    let status = StatusCode::from_u16(code_u16).unwrap();
    let body_bytes = &raw[split + 4..];
    let body = if header_str
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked")
    {
        let mut out = Vec::new();
        let mut input = body_bytes;
        while let Some(pos) = input.windows(2).position(|w| w == b"\r\n") {
            let size_str = std::str::from_utf8(&input[..pos]).unwrap().trim();
            let size = usize::from_str_radix(size_str.split(';').next().unwrap(), 16).unwrap();
            input = &input[pos + 2..];
            if size == 0 {
                break;
            }
            out.extend_from_slice(&input[..size]);
            input = &input[size + 2..];
        }
        serde_json::from_slice(&out).unwrap()
    } else {
        serde_json::from_slice(body_bytes).unwrap()
    };
    (status, body)
}

fn user_msg(text: &str) -> ConversationMessage {
    ConversationMessage {
        role: Role::User as i32,
        parts: vec![MessagePart {
            part: Some(message_part::Part::Text(text.to_owned())),
        }],
        phase: String::new(),
    }
}

#[tokio::test]
async fn single_port_http_and_grpc_capabilities_continuations_append_and_session() {
    let (addr, frontend, receiver, server_task) =
        spawn_grpc_http_server(None, vec!["flare-code-alias".into()], true, None).await;

    // 1. Verify HTTP/1.1 endpoints continue working on the exact same port.
    let (health_status, health_json) = http_get_json(addr, "/health", None).await;
    assert_eq!(health_status, StatusCode::OK);
    assert_eq!(health_json["status"], "ok");

    let (models_status, models_json) = http_get_json(addr, "/v1/models", None).await;
    assert_eq!(models_status, StatusCode::OK);
    let model_ids: Vec<&str> = models_json["data"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|m| m["id"].as_str())
        .collect();
    assert!(model_ids.contains(&"flare-code-alias"));

    // 2. Connect real tonic HTTP/2 gRPC client on the same bound port.
    let channel = Endpoint::from_shared(format!("http://{addr}"))
        .unwrap()
        .connect()
        .await
        .unwrap();
    let mut client = ContinuationServiceClient::new(channel);

    // 3. GetCapabilities reports every structural field accurately.
    let caps = client
        .get_capabilities(GetCapabilitiesRequest {})
        .await
        .unwrap()
        .into_inner();
    assert_eq!(caps.model_id, "qwen-worker-phases");
    assert!(caps.served_names.contains(&"qwen-worker-phases".to_owned()));
    assert!(caps.served_names.contains(&"flare-code-alias".to_owned()));
    assert_eq!(caps.max_model_len, 16_384);
    assert!(caps.strict_tools);
    assert!(caps.speculative_grammar_delivery);
    assert_eq!(caps.tool_parser_kind, "qwen_coder");
    assert!(caps.allow_logprobs);
    assert!(!caps.is_sleeping);
    assert_eq!(caps.sleep_level, 0);
    assert!(caps.reasoning_efforts.is_empty());
    assert!(caps.default_reasoning_effort.is_empty());

    // Spawn mock worker thread handling incoming text/prefill requests.
    let worker_frontend = frontend.clone();
    let prefill_seen = Arc::new(AtomicUsize::new(0));
    let worker_prefill_seen = prefill_seen.clone();
    let cancel_observed = Arc::new(AtomicBool::new(false));
    let worker_cancel_observed = cancel_observed.clone();
    let turn_counter = Arc::new(AtomicUsize::new(0));
    let worker_turn_counter = turn_counter.clone();
    let worker_stop = Arc::new(AtomicBool::new(false));
    let worker_stop_flag = worker_stop.clone();
    let worker_thread = std::thread::spawn(move || {
        while !worker_stop_flag.load(Ordering::Acquire) {
            let msg = match receiver.recv_timeout(Duration::from_millis(20)) {
                Ok(msg) => msg,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            };
            let WorkerMessage::Text(mut group) = msg else {
                continue;
            };
            let incoming = group.remove(0);
            let prompt_tokens = incoming.prompt.tokens.len();
            if incoming.prompt.prefill_only {
                assert_eq!(incoming.prompt.max_new_tokens, 0);
                assert!(incoming.prompt.preserve_message_anchor);
                let idx = worker_prefill_seen.fetch_add(1, Ordering::AcqRel);
                let reused = if idx > 0 { (prompt_tokens / 2) as u64 } else { 0 };
                if let Some(adm) = incoming.admission.lock().unwrap().take() {
                    let _ = adm.send(Ok(()));
                }
                let _ = incoming.events.blocking_send(GenerationEvent::Finished {
                    prompt_tokens,
                    generated_tokens: 0,
                    reused_prompt_tokens: reused,
                    reason: "stop",
                    termination: crate::output::Termination::Eos,
                    stop_sequence: None,
                });
                continue;
            }
            let turn = worker_turn_counter.fetch_add(1, Ordering::AcqRel);
            if turn == 0 {
                assert!(
                    incoming.prompt.grammar.is_some(),
                    "StartTurn with strict tool must compile RequestGrammar"
                );
                let reply = "<think>Check README</think><tool_call><function=read_file><parameter=path>helios/Cargo.toml</parameter></function></tool_call>";
                let tokens = worker_frontend.encode(reply, false).unwrap();
                if let Some(adm) = incoming.admission.lock().unwrap().take() {
                    let _ = adm.send(Ok(()));
                }
                if let Some(ft) = incoming.first_token.take() {
                    let _ = ft.send(Ok(prompt_tokens as u64));
                }
                for &tok in &tokens {
                    let _ = incoming.events.blocking_send(GenerationEvent::Token(tok));
                }
                let _ = incoming.events.blocking_send(GenerationEvent::Finished {
                    prompt_tokens,
                    generated_tokens: tokens.len() as u32,
                    reused_prompt_tokens: prompt_tokens as u64,
                    reason: "stop",
                    termination: crate::output::Termination::Eos,
                    stop_sequence: None,
                });
            } else {
                if let Some(adm) = incoming.admission.lock().unwrap().take() {
                    let _ = adm.send(Ok(()));
                }
                let started = std::time::Instant::now();
                while started.elapsed() < Duration::from_secs(5) {
                    if incoming.cancelled.load(Ordering::Acquire) {
                        worker_cancel_observed.store(true, Ordering::Release);
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
            }
        }
    });

    // 4. CreateContinuation (prefill), GetContinuation, DeleteContinuation.
    let static_params = json!({
        "type": "object",
        "properties": { "path": { "type": "string" } },
        "required": ["path"],
        "additionalProperties": false
    });
    let created = client
        .create_continuation(CreateContinuationRequest {
            messages: vec![user_msg("Let's inspect the repo.")],
            tools: vec![ToolDefinition {
                name: "read_file".into(),
                description: "Read a file".into(),
                parameters_json: static_params.to_string(),
                strict: true,
            }],
            core_parameters: HashMap::new(),
            cache_salt: "session-1".into(),
            prefill: true,
            reasoning_effort: None,
        })
        .await
        .unwrap()
        .into_inner();
    assert!(!created.continuation_id.is_empty());
    assert!(created.consumed_tokens > 0);
    assert_eq!(created.message_count, 1);

    let fetched = client
        .get_continuation(GetContinuationRequest {
            continuation_id: created.continuation_id.clone(),
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(fetched.continuation_id, created.continuation_id);
    assert_eq!(fetched.consumed_tokens, created.consumed_tokens);

    // 5. Client-streaming Append with intermediate flush_prefill + final EOF flush.
    let append_stream = futures_util::stream::iter(vec![
        AppendRequest {
            payload: Some(append_request::Payload::Header(AppendHeader {
                parent_continuation_id: created.continuation_id.clone(),
                role: Role::User as i32,
                tool_call_id: String::new(),
                tool_name: String::new(),
                is_error: false,
                tools: Vec::new(),
                core_parameters: HashMap::new(),
                cache_salt: String::new(),
                ephemeral_prefix_cache: false,
            })),
        },
        AppendRequest {
            payload: Some(append_request::Payload::Chunk(AppendChunk {
                text: "chunk one ".into(),
                flush_prefill: true,
            })),
        },
        AppendRequest {
            payload: Some(append_request::Payload::Chunk(AppendChunk {
                text: "chunk two".into(),
                flush_prefill: false,
            })),
        },
    ]);
    let appended = client.append(append_stream).await.unwrap().into_inner();
    let appended_info = appended
        .continuation
        .expect("Append must return ContinuationInfo");
    assert_eq!(appended_info.parent_continuation_id, created.continuation_id);
    assert_eq!(appended_info.message_count, 2);
    assert!(appended.prompt_tokens > created.consumed_tokens);
    assert!(appended.reused_tokens > 0);
    assert_eq!(prefill_seen.load(Ordering::Acquire), 3);

    // 6. Bidirectional Session: StartTurn (with strict tool) and CancelTurn.
    let (tx, mut rx) = tokio::sync::mpsc::channel::<SessionClientEvent>(16);
    let outbound = async_stream::stream! {
        while let Some(ev) = rx.recv().await {
            yield ev;
        }
    };
    let mut session_stream = client.session(outbound).await.unwrap().into_inner();

    tx.send(SessionClientEvent {
        event: Some(session_client_event::Event::Start(StartTurn {
            parent_continuation_id: appended_info.continuation_id.clone(),
            delta_messages: vec![user_msg("Read helios/Cargo.toml")],
            tools: vec![ToolDefinition {
                name: "read_file".into(),
                description: "Read a file".into(),
                parameters_json: static_params.to_string(),
                strict: true,
            }],
            tool_choice: Some(ToolChoice {
                mode: ToolChoiceMode::ToolChoiceRequired as i32,
                named_tool: String::new(),
                allowed_tools: Vec::new(),
                require_tool_call: false,
            }),
            parallel_tool_calls: false,
            answer_constraint: None,
            sampling: None,
            core_parameters: HashMap::new(),
            cache_salt: String::new(),
            continue_final_message: String::new(),
            max_output_tokens: Some(64),
            thinking_token_budget: None,
            require_exact_prefix: false,
            reasoning_effort: None,
            ephemeral_prefix_cache: false,
        })),
    })
    .await
    .unwrap();

    let mut saw_started = false;
    let mut reasoning_acc = String::new();
    let mut tool_args_deltas = String::new();
    let mut tool_completed_json = None;
    let mut completed_turn = None;
    while let Some(msg) = session_stream.message().await.unwrap() {
        match msg.event.unwrap() {
            session_server_event::Event::Started(s) => {
                saw_started = true;
                assert!(s.speculative_grammar_active);
            }
            session_server_event::Event::ReasoningDelta(r) => reasoning_acc.push_str(&r.text),
            session_server_event::Event::ToolCallDelta(tc) => {
                assert_eq!(tc.name, "read_file");
                if tc.completed {
                    tool_completed_json = Some(tc.arguments_json);
                } else {
                    tool_args_deltas.push_str(&tc.arguments_delta);
                }
            }
            session_server_event::Event::Completed(c) => {
                completed_turn = Some(c);
                break;
            }
            session_server_event::Event::Error(e) => panic!("unexpected session error: {e:?}"),
            _ => {}
        }
    }
    assert!(saw_started);
    assert_eq!(reasoning_acc, "Check README");
    assert!(!tool_args_deltas.is_empty());
    let final_args: Value = serde_json::from_str(&tool_completed_json.unwrap()).unwrap();
    assert_eq!(final_args, json!({"path": "helios/Cargo.toml"}));
    let completed_turn = completed_turn.unwrap();
    assert_eq!(completed_turn.finish_reason, "tool_calls");
    let turn_cont = completed_turn.continuation.unwrap();
    assert_eq!(turn_cont.message_count, 4);

    // StartTurn + CancelTurn cancels the live Helios generation handle.
    tx.send(SessionClientEvent {
        event: Some(session_client_event::Event::Start(StartTurn {
            parent_continuation_id: turn_cont.continuation_id.clone(),
            delta_messages: vec![user_msg("block until cancelled")],
            tools: Vec::new(),
            tool_choice: Some(ToolChoice {
                mode: ToolChoiceMode::ToolChoiceNone as i32,
                named_tool: String::new(),
                allowed_tools: Vec::new(),
                require_tool_call: false,
            }),
            parallel_tool_calls: false,
            answer_constraint: None,
            sampling: None,
            core_parameters: HashMap::new(),
            cache_salt: String::new(),
            continue_final_message: String::new(),
            max_output_tokens: Some(16),
            thinking_token_budget: None,
            require_exact_prefix: false,
            reasoning_effort: None,
            ephemeral_prefix_cache: false,
        })),
    })
    .await
    .unwrap();

    let wait_start = std::time::Instant::now();
    while turn_counter.load(Ordering::Acquire) < 2 && wait_start.elapsed() < Duration::from_secs(2) {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(turn_counter.load(Ordering::Acquire), 2);
    tx.send(SessionClientEvent {
        event: Some(session_client_event::Event::Cancel(CancelTurn {})),
    })
    .await
    .unwrap();
    let cancel_wait = std::time::Instant::now();
    while !cancel_observed.load(Ordering::Acquire) && cancel_wait.elapsed() < Duration::from_secs(2)
    {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(
        cancel_observed.load(Ordering::Acquire),
        "CancelTurn must immediately cancel the in-flight Helios generation handle"
    );

    // DeleteContinuation removes the record and returns NotFound on subsequent lookups.
    let del = client
        .delete_continuation(DeleteContinuationRequest {
            continuation_id: created.continuation_id.clone(),
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner();
    assert!(del.deleted);
    let missing = client
        .get_continuation(GetContinuationRequest {
            continuation_id: created.continuation_id,
        })
        .await
        .unwrap_err();
    assert_eq!(missing.code(), Code::NotFound);

    drop(tx);
    drop(session_stream);
    drop(client);
    worker_stop.store(true, Ordering::Release);
    server_task.abort();
    let _ = server_task.await;
    worker_thread.join().unwrap();
}

#[test]
fn turn_template_options_carry_the_declared_default_reasoning_effort() {
    let fixture = grpc_tool_fixture();
    let mut template = serde_json::Map::new();
    crate::server::request::insert_default_reasoning_effort(&fixture.frontend, &mut template);
    assert!(template.is_empty());
    let declared = fixture
        .frontend
        .with_reasoning_effort(Some(crate::model::contract::EnumValues {
            values: vec!["low".into(), "max".into()],
            default_value: "max".into(),
        }));
    crate::server::request::insert_default_reasoning_effort(&declared, &mut template);
    assert_eq!(template["reasoning_effort"], json!("max"));
}

#[tokio::test]
async fn get_capabilities_reports_the_declared_reasoning_effort_vocabulary() {
    let (addr, _frontend, _receiver, server_task) = spawn_grpc_http_server(
        None,
        vec!["effort-alias".into()],
        true,
        Some(crate::model::contract::EnumValues {
            values: vec!["low".into(), "high".into(), "max".into()],
            default_value: "high".into(),
        }),
    )
    .await;
    let channel = Endpoint::from_shared(format!("http://{addr}"))
        .unwrap()
        .connect()
        .await
        .unwrap();
    let mut client = ContinuationServiceClient::new(channel);
    let caps = client
        .get_capabilities(GetCapabilitiesRequest {})
        .await
        .unwrap()
        .into_inner();
    assert_eq!(caps.reasoning_efforts, ["low", "high", "max"]);
    assert_eq!(caps.default_reasoning_effort, "high");
    let (models_status, models_json) = http_get_json(addr, "/v1/models", None).await;
    assert_eq!(models_status, StatusCode::OK);
    assert!(models_json["data"][0]["flare"]
        .get("reasoning_effort")
        .is_none());
    server_task.abort();
}

#[tokio::test]
async fn get_capabilities_reports_the_vocabulary_a_template_implements_without_a_declaration() {
    let mut fixture = grpc_tool_fixture();
    let (frontend, _eos) = chatml_frontend(&format!(
        "{GRPC_TOOL_TEMPLATE}{}",
        concat!(
            "{% if reasoning_effort is defined and reasoning_effort %}",
            "effort={{ reasoning_effort }}{% else %}effort=high{% endif %}"
        )
    ));
    fixture.frontend = frontend;
    let (addr, _frontend, _receiver, server_task) = spawn_grpc_http_server_from(
        fixture,
        None,
        vec!["effort-inferred".into()],
        true,
        None,
    )
    .await;
    let channel = Endpoint::from_shared(format!("http://{addr}"))
        .unwrap()
        .connect()
        .await
        .unwrap();
    let mut client = ContinuationServiceClient::new(channel);
    let caps = client
        .get_capabilities(GetCapabilitiesRequest {})
        .await
        .unwrap()
        .into_inner();
    assert_eq!(
        caps.reasoning_efforts,
        ["low", "medium", "high", "xhigh", "max"]
    );
    assert_eq!(caps.default_reasoning_effort, "high");
    server_task.abort();
}

#[test]
fn session_turn_reasoning_effort_overrides_the_declared_default() {
    let declared = grpc_tool_fixture()
        .frontend
        .with_reasoning_effort(Some(crate::model::contract::EnumValues {
            values: vec!["low".into(), "high".into(), "max".into()],
            default_value: "high".into(),
        }));
    let turn = |requested: Option<&str>| {
        let mut template = serde_json::Map::new();
        let resolved =
            crate::server::grpc::set_turn_reasoning_effort(&declared, &mut template, requested);
        (template, resolved)
    };

    let (template, resolved) = turn(None);
    resolved.unwrap();
    assert_eq!(template["reasoning_effort"], json!("high"));

    let (template, resolved) = turn(Some("max"));
    resolved.unwrap();
    assert_eq!(template["reasoning_effort"], json!("max"));

    // Abstract levels select the first declared level of their preference ladder.
    let (template, resolved) = turn(Some("xhigh"));
    resolved.unwrap();
    assert_eq!(template["reasoning_effort"], json!("max"));
    let (template, resolved) = turn(Some("medium"));
    resolved.unwrap();
    assert_eq!(template["reasoning_effort"], json!("high"));

    let (template, resolved) = turn(Some("none"));
    resolved.unwrap();
    assert_eq!(template["enable_thinking"], json!(false));
    assert!(template.get("reasoning_effort").is_none());

    // A declared default of `none` is served the same way a request for `none` is, and a turn
    // that disabled thinking keeps it disabled instead of collecting the default level.
    let none_default = grpc_tool_fixture()
        .frontend
        .with_reasoning_effort(Some(crate::model::contract::EnumValues {
            values: vec!["none".into(), "high".into()],
            default_value: "none".into(),
        }));
    let mut template = serde_json::Map::new();
    crate::server::grpc::set_turn_reasoning_effort(&none_default, &mut template, None).unwrap();
    assert_eq!(template["enable_thinking"], json!(false));
    assert!(template.get("reasoning_effort").is_none());

    let mut template = serde_json::Map::new();
    template.insert("enable_thinking".into(), json!(false));
    crate::server::grpc::set_turn_reasoning_effort(&declared, &mut template, None).unwrap();
    assert_eq!(template["enable_thinking"], json!(false));
    assert!(template.get("reasoning_effort").is_none());

    let (_template, resolved) = turn(Some("turbo"));
    assert!(
        resolved
            .unwrap_err()
            .to_string()
            .contains("reasoning_effort must be one of low, high, max"),
    );

    // A core without a declared vocabulary accepts any name at this stage, and its encoder
    // rejects the values it does not implement.
    let undeclared = grpc_tool_fixture();
    let mut template = serde_json::Map::new();
    crate::server::grpc::set_turn_reasoning_effort(&undeclared.frontend, &mut template, Some("turbo"))
        .unwrap();
    assert_eq!(template["reasoning_effort"], json!("turbo"));

    // When both `xhigh` and `max` are supported, `xhigh` stays `xhigh` rather than
    // silently upgrading to `max` (on declared vocabularies and native DeepSeek encoders).
    let with_xhigh = grpc_tool_fixture()
        .frontend
        .with_reasoning_effort(Some(crate::model::contract::EnumValues {
            values: vec!["low".into(), "high".into(), "xhigh".into(), "max".into()],
            default_value: "high".into(),
        }));
    let mut template = serde_json::Map::new();
    crate::server::grpc::set_turn_reasoning_effort(&with_xhigh, &mut template, Some("xhigh"))
        .unwrap();
    assert_eq!(template["reasoning_effort"], json!("xhigh"));

    for encoder in [
        crate::frontend::PromptEncoder::DeepseekV4,
        crate::frontend::PromptEncoder::DeepseekV41,
    ] {
        let dir = std::env::temp_dir().join(format!(
            "flare-grpc-ds-effort-{}-{:?}",
            std::process::id(),
            encoder
        ));
        let _ = std::fs::create_dir_all(&dir);
        let tok_bytes = grpc_tool_fixture().frontend.tokenizer().to_string(false).unwrap();
        let tok_path = dir.join("tokenizer.json");
        std::fs::write(&tok_path, &tok_bytes).unwrap();
        let settings = crate::frontend::FrontendSettings {
            prompt_encoder: encoder,
            image_placeholder_token_id: None,
            tokenizer: crate::frontend::TokenizerSettings::default(),
            eos_token_ids: Vec::new(),
            template_encoding: crate::frontend::TemplateEncoding::Text,
            #[cfg(feature = "images")]
            image: None,
            #[cfg(feature = "images")]
            video: None,
        };
        let ds_frontend = Frontend::load_with_settings_unmarked(
            FrontendAssets {
                tokenizer: Asset {
                    path: tok_path,
                    sha256: format!("{:x}", Sha256::digest(tok_bytes.as_bytes())),
                    range: None,
                },
                tokens: settings.tokenizer.clone(),
                chat_template: None,
            },
            serde_json::Map::new(),
            &settings,
        )
        .unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let mut template = serde_json::Map::new();
        crate::server::grpc::set_turn_reasoning_effort(&ds_frontend, &mut template, Some("xhigh"))
            .unwrap();
        assert_eq!(template["reasoning_effort"], json!("xhigh"), "{encoder:?}");
    }
}

#[tokio::test]
async fn append_inherits_non_default_reasoning_effort_preserving_require_exact_prefix() {
    let mut fixture = grpc_tool_fixture();
    let effort_template = format!(
        "{{% if reasoning_effort is defined and reasoning_effort %}}effort={{{{ reasoning_effort }}}};{{% else %}}effort=high;{{% endif %}}{GRPC_TOOL_TEMPLATE}"
    );
    let (frontend, _eos) = chatml_frontend(&effort_template);
    fixture.frontend = frontend;
    let (addr, frontend, receiver, server_task) = spawn_grpc_http_server_from(
        fixture,
        None,
        vec!["effort-append".into()],
        true,
        Some(crate::model::contract::EnumValues {
            values: vec!["low".into(), "high".into(), "max".into()],
            default_value: "high".into(),
        }),
    )
    .await;

    let worker_stop = Arc::new(AtomicBool::new(false));
    let worker_stop_bg = worker_stop.clone();
    let worker_frontend = frontend.clone();
    let captured_prompts: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let captured_prompts_bg = captured_prompts.clone();

    let worker_thread = std::thread::spawn(move || {
        let mut generation_idx = 0usize;
        while !worker_stop_bg.load(Ordering::Acquire) {
            let msg = match receiver.recv_timeout(std::time::Duration::from_millis(5)) {
                Ok(msg) => msg,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            };
            let WorkerMessage::Text(mut group) = msg else {
                continue;
            };
            let incoming = group.remove(0);
            let prompt_tokens = incoming.prompt.tokens.clone();
            let prompt_len = prompt_tokens.len();
            captured_prompts_bg
                .lock()
                .unwrap()
                .push(worker_frontend.decode(&prompt_tokens, false).unwrap());

            if incoming.prompt.prefill_only {
                if let Some(adm) = incoming.admission.lock().unwrap().take() {
                    let _ = adm.send(Ok(()));
                }
                let _ = incoming.events.blocking_send(GenerationEvent::Finished {
                    prompt_tokens: prompt_len,
                    generated_tokens: 0,
                    reused_prompt_tokens: prompt_len as u64,
                    reason: "stop",
                    termination: crate::output::Termination::Eos,
                    stop_sequence: None,
                });
                continue;
            }

            generation_idx += 1;
            let reply_text = match generation_idx {
                1 => "<tool_call><function=shell><parameter=cmd>echo ok</parameter></function></tool_call>",
                _ => "Done after shell.",
            };
            let tokens = worker_frontend.encode(reply_text, false).unwrap();
            let generated = tokens.len() as u32;
            if let Some(adm) = incoming.admission.lock().unwrap().take() {
                let _ = adm.send(Ok(()));
            }
            if let Some(ft) = incoming.first_token.take() {
                let _ = ft.send(Ok(prompt_len as u64));
            }
            for tok in tokens {
                let _ = incoming.events.blocking_send(GenerationEvent::Token(tok));
            }
            let _ = incoming.events.blocking_send(GenerationEvent::Finished {
                prompt_tokens: prompt_len,
                generated_tokens: generated,
                reused_prompt_tokens: prompt_len as u64,
                reason: "stop",
                termination: crate::output::Termination::Eos,
                stop_sequence: None,
            });
        }
    });

    let channel = Endpoint::from_shared(format!("http://{addr}"))
        .unwrap()
        .connect()
        .await
        .unwrap();
    let mut client = ContinuationServiceClient::new(channel);

    let shell_tool = ToolDefinition {
        name: "shell".into(),
        description: "Run shell command".into(),
        parameters_json: json!({
            "type": "object",
            "properties": { "cmd": { "type": "string" } },
            "required": ["cmd"],
            "additionalProperties": false
        })
        .to_string(),
        strict: true,
    };

    // 1. Create root continuation with non-default effort `low` and prefill=true.
    let root = client
        .create_continuation(CreateContinuationRequest {
            messages: vec![ConversationMessage {
                role: Role::System as i32,
                parts: vec![MessagePart {
                    part: Some(message_part::Part::Text("System header.".into())),
                }],
                phase: String::new(),
            }],
            tools: vec![shell_tool],
            core_parameters: HashMap::new(),
            cache_salt: "effort-append-session".into(),
            prefill: true,
            reasoning_effort: Some("low".into()),
        })
        .await
        .unwrap()
        .into_inner();

    let run_one =
        |mut c: ContinuationServiceClient<tonic::transport::Channel>, start: StartTurn| async move {
            let (tx, mut rx) = tokio::sync::mpsc::channel::<SessionClientEvent>(4);
            let outbound = async_stream::stream! {
                while let Some(ev) = rx.recv().await {
                    yield ev;
                }
            };
            let mut stream = c.session(outbound).await.unwrap().into_inner();
            tx.send(SessionClientEvent {
                event: Some(session_client_event::Event::Start(start)),
            })
            .await
            .unwrap();
            let mut parent_prefix = 0u64;
            let mut call_id = String::new();
            let mut cont_id = String::new();
            while let Some(msg) = stream.message().await.unwrap() {
                match msg.event.unwrap() {
                    session_server_event::Event::Started(s) => {
                        parent_prefix = s.parent_prefix_tokens;
                    }
                    session_server_event::Event::ToolCallDelta(tc) if tc.completed => {
                        call_id = tc.id;
                    }
                    session_server_event::Event::Completed(done) => {
                        cont_id = done.continuation.unwrap().continuation_id;
                        break;
                    }
                    session_server_event::Event::Error(err) => {
                        panic!("unexpected turn error: {} - {}", err.code, err.message);
                    }
                    _ => {}
                }
            }
            (cont_id, call_id, parent_prefix)
        };

    // 2. Round 1 with non-default effort `low` and require_exact_prefix=true matches root prefill.
    let (turn1_cont, shell_call_id, _) = run_one(
        client.clone(),
        StartTurn {
            parent_continuation_id: root.continuation_id.clone(),
            delta_messages: vec![user_msg("Run echo ok")],
            tools: Vec::new(),
            tool_choice: None,
            parallel_tool_calls: true,
            answer_constraint: None,
            sampling: None,
            core_parameters: HashMap::new(),
            cache_salt: String::new(),
            continue_final_message: String::new(),
            max_output_tokens: Some(64),
            thinking_token_budget: None,
            require_exact_prefix: true,
            reasoning_effort: Some("low".into()),
            ephemeral_prefix_cache: false,
        },
    )
    .await;

    // 3. Stream tool output via Append; Append must inherit effort `low` from turn1_cont.
    let append_stream = futures_util::stream::iter(vec![
        AppendRequest {
            payload: Some(append_request::Payload::Header(AppendHeader {
                parent_continuation_id: turn1_cont,
                role: Role::Tool as i32,
                tool_call_id: shell_call_id,
                tool_name: "shell".into(),
                is_error: false,
                tools: Vec::new(),
                core_parameters: HashMap::new(),
                cache_salt: String::new(),
                ephemeral_prefix_cache: false,
            })),
        },
        AppendRequest {
            payload: Some(append_request::Payload::Chunk(AppendChunk {
                text: "ok\n".into(),
                flush_prefill: true,
            })),
        },
    ]);
    let appended = client.append(append_stream).await.unwrap().into_inner();
    let app_cont = appended.continuation.unwrap().continuation_id;

    // 4. Resume directly from Append with empty delta_messages + require_exact_prefix=true + `low`.
    let (_, _, post_append_prefix) = run_one(
        client.clone(),
        StartTurn {
            parent_continuation_id: app_cont,
            delta_messages: Vec::new(),
            tools: Vec::new(),
            tool_choice: None,
            parallel_tool_calls: true,
            answer_constraint: None,
            sampling: None,
            core_parameters: HashMap::new(),
            cache_salt: String::new(),
            continue_final_message: String::new(),
            max_output_tokens: Some(64),
            thinking_token_budget: None,
            require_exact_prefix: true,
            reasoning_effort: Some("low".into()),
            ephemeral_prefix_cache: false,
        },
    )
    .await;
    assert_eq!(post_append_prefix, appended.prompt_tokens);

    // Every prefill and turn prompt must render `effort=low;`, never reverting to `effort=high;`.
    let prompts = captured_prompts.lock().unwrap();
    assert_eq!(prompts.len(), 4);
    for (idx, prompt) in prompts.iter().enumerate() {
        assert!(
            prompt.starts_with("effort=low;"),
            "prompt {idx} reverted effort: {prompt:?}"
        );
    }

    worker_stop.store(true, Ordering::Release);
    server_task.abort();
    let _ = server_task.await;
    worker_thread.join().unwrap();
}

#[tokio::test]
async fn session_turn_rejects_reasoning_effort_outside_the_declared_vocabulary() {
    let (addr, _frontend, _receiver, server_task) = spawn_grpc_http_server(
        None,
        vec!["effort-reject".into()],
        true,
        Some(crate::model::contract::EnumValues {
            values: vec!["low".into(), "high".into()],
            default_value: "high".into(),
        }),
    )
    .await;
    let channel = Endpoint::from_shared(format!("http://{addr}"))
        .unwrap()
        .connect()
        .await
        .unwrap();
    let mut client = ContinuationServiceClient::new(channel);
    let (tx, mut rx) = tokio::sync::mpsc::channel::<SessionClientEvent>(16);
    let outbound = async_stream::stream! {
        while let Some(ev) = rx.recv().await {
            yield ev;
        }
    };
    let mut stream = client.session(outbound).await.unwrap().into_inner();
    tx.send(SessionClientEvent {
        event: Some(session_client_event::Event::Start(StartTurn {
            parent_continuation_id: String::new(),
            delta_messages: vec![user_msg("Reject an undeclared effort")],
            tools: Vec::new(),
            tool_choice: None,
            parallel_tool_calls: false,
            answer_constraint: None,
            sampling: None,
            core_parameters: HashMap::new(),
            cache_salt: String::new(),
            continue_final_message: String::new(),
            max_output_tokens: Some(16),
            thinking_token_budget: None,
            require_exact_prefix: false,
            reasoning_effort: Some("turbo".into()),
            ephemeral_prefix_cache: false,
        })),
    })
    .await
    .unwrap();
    let event = tokio::time::timeout(Duration::from_secs(10), stream.message())
        .await
        .expect("a rejected turn must report the error instead of holding the turn open")
        .unwrap()
        .unwrap()
        .event
        .unwrap();
    match event {
        session_server_event::Event::Error(err) => {
            assert_eq!(err.code, "invalid_argument");
            assert!(
                err.message
                    .contains("reasoning_effort must be one of low, high"),
                "unexpected message: {}",
                err.message,
            );
        }
        other => panic!("expected a rejected turn, got {other:?}"),
    }
    server_task.abort();
}

#[tokio::test]
async fn grpc_bearer_auth_returns_unauthenticated_and_accepts_valid_key() {
    let (addr, _frontend, _receiver, server_task) =
        spawn_grpc_http_server(
            Some("flare-secret-key".into()),
            vec!["auth-alias".into()],
            false,
            None,
        )
        .await;

    let (health_status, _) = http_get_json(addr, "/health", None).await;
    assert_eq!(health_status, StatusCode::OK);

    let (unauth_http, _) = http_get_json(addr, "/v1/models", None).await;
    assert_eq!(unauth_http, StatusCode::UNAUTHORIZED);
    let (auth_http, _) = http_get_json(addr, "/v1/models", Some("flare-secret-key")).await;
    assert_eq!(auth_http, StatusCode::OK);

    let channel = Endpoint::from_shared(format!("http://{addr}"))
        .unwrap()
        .connect()
        .await
        .unwrap();
    let mut client = ContinuationServiceClient::new(channel);

    let missing_err = client
        .get_capabilities(GetCapabilitiesRequest {})
        .await
        .unwrap_err();
    assert_eq!(missing_err.code(), Code::Unauthenticated);

    let mut wrong_req = Request::new(GetCapabilitiesRequest {});
    wrong_req
        .metadata_mut()
        .insert("authorization", MetadataValue::from_static("Bearer wrong-key"));
    let wrong_err = client.get_capabilities(wrong_req).await.unwrap_err();
    assert_eq!(wrong_err.code(), Code::Unauthenticated);

    let mut ok_req = Request::new(GetCapabilitiesRequest {});
    ok_req.metadata_mut().insert(
        "authorization",
        MetadataValue::from_static("Bearer flare-secret-key"),
    );
    let caps = client.get_capabilities(ok_req).await.unwrap().into_inner();
    assert_eq!(caps.model_id, "qwen-worker-phases");

    drop(client);
    server_task.abort();
    let _ = server_task.await;
}

#[tokio::test]
async fn grpc_allowed_tools_preserves_exact_prefix_and_enforces_header_immutability() {
    let (addr, frontend, receiver, server_task) =
        spawn_grpc_http_server(None, vec!["prefix-test".into()], true, None).await;

    let worker_frontend = frontend.clone();
    let captured_prompts: Arc<std::sync::Mutex<Vec<Vec<u32>>>> =
        Arc::new(std::sync::Mutex::new(Vec::new()));
    let worker_prompts = captured_prompts.clone();
    let worker_stop = Arc::new(AtomicBool::new(false));
    let worker_stop_flag = worker_stop.clone();

    let worker_thread = std::thread::spawn(move || {
        let mut generation_idx = 0usize;
        while !worker_stop_flag.load(Ordering::Acquire) {
            let msg = match receiver.recv_timeout(Duration::from_millis(20)) {
                Ok(msg) => msg,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            };
            let WorkerMessage::Text(mut group) = msg else {
                continue;
            };
            let incoming = group.remove(0);
            let prompt_tokens = incoming.prompt.tokens.clone();
            let prompt_len = prompt_tokens.len();
            if incoming.prompt.prefill_only {
                worker_prompts.lock().unwrap().push(prompt_tokens);
                if let Some(adm) = incoming.admission.lock().unwrap().take() {
                    let _ = adm.send(Ok(()));
                }
                let _ = incoming.events.blocking_send(GenerationEvent::Finished {
                    prompt_tokens: prompt_len,
                    generated_tokens: 0,
                    reused_prompt_tokens: 0,
                    reason: "stop",
                    termination: crate::output::Termination::Eos,
                    stop_sequence: None,
                });
                continue;
            }
            worker_prompts.lock().unwrap().push(prompt_tokens);
            generation_idx += 1;
            let grammar = incoming
                .prompt
                .grammar
                .as_ref()
                .expect("TOOL_CHOICE_ALLOWED turns must compile strict grammar");
            let eos_id = worker_frontend.encode("<|im_end|>", false).unwrap()[0];
            let grammar_accepts = |text: &str| -> bool {
                let mut g = grammar.clone();
                for tok in worker_frontend.encode(text, false).unwrap() {
                    if g.advance(tok).is_err() {
                        return false;
                    }
                }
                g.advance(eos_id).is_ok()
            };
            let reply_text = match generation_idx {
                1 => {
                    // Trunk turn: grammar must accept `explore` and reject `read`.
                    let ok_call = "<tool_call><function=explore><parameter=q>hi</parameter></function></tool_call>";
                    assert!(
                        grammar_accepts(ok_call),
                        "trunk grammar must accept allowed tool `explore`"
                    );
                    let bad_call = "<tool_call><function=read><parameter=path>a</parameter></function></tool_call>";
                    assert!(
                        !grammar_accepts(bad_call),
                        "trunk grammar must reject disallowed tool `read`"
                    );
                    ok_call
                }
                2 => {
                    // Fork turn: grammar must accept `read` and reject `explore` and plain text.
                    let ok_call = "<tool_call><function=read><parameter=path>a</parameter></function></tool_call>";
                    assert!(
                        grammar_accepts(ok_call),
                        "fork grammar must accept allowed tool `read`"
                    );
                    let bad_tool = "<tool_call><function=explore><parameter=q>x</parameter></function></tool_call>";
                    assert!(
                        !grammar_accepts(bad_tool),
                        "fork grammar must reject disallowed tool `explore`"
                    );
                    assert!(
                        !grammar_accepts("just prose"),
                        "fork grammar with require_tool_call=true must reject plain prose"
                    );
                    ok_call
                }
                _ => {
                    // Empty allowed_tools + JsonSchema answer_constraint: accept JSON, reject tools.
                    let ok_json = "{\"ok\":true}";
                    assert!(
                        grammar_accepts(ok_json),
                        "empty allowed_tools + JsonSchema must accept schema JSON"
                    );
                    let bad_call = "<tool_call><function=read><parameter=path>a</parameter></function></tool_call>";
                    assert!(
                        !grammar_accepts(bad_call),
                        "empty allowed_tools must reject tool calls"
                    );
                    ok_json
                }
            };
            let tokens = worker_frontend.encode(reply_text, false).unwrap();
            let generated = tokens.len() as u32;
            if let Some(adm) = incoming.admission.lock().unwrap().take() {
                let _ = adm.send(Ok(()));
            }
            if let Some(ft) = incoming.first_token.take() {
                let _ = ft.send(Ok(prompt_len as u64));
            }
            for tok in tokens {
                let _ = incoming.events.blocking_send(GenerationEvent::Token(tok));
            }
            let _ = incoming.events.blocking_send(GenerationEvent::Finished {
                prompt_tokens: prompt_len,
                generated_tokens: generated,
                reused_prompt_tokens: prompt_len as u64,
                reason: "stop",
                termination: crate::output::Termination::Eos,
                stop_sequence: None,
            });
        }
    });

    let channel = Endpoint::from_shared(format!("http://{addr}"))
        .unwrap()
        .connect()
        .await
        .unwrap();
    let mut client = ContinuationServiceClient::new(channel);

    let explore_schema = json!({
        "type": "object",
        "properties": { "q": { "type": "string" } },
        "required": ["q"],
        "additionalProperties": false
    });
    let read_schema = json!({
        "type": "object",
        "properties": { "path": { "type": "string" } },
        "required": ["path"],
        "additionalProperties": false
    });
    let all_tools = vec![
        ToolDefinition {
            name: "explore".into(),
            description: "Explore".into(),
            parameters_json: explore_schema.to_string(),
            strict: true,
        },
        ToolDefinition {
            name: "read".into(),
            description: "Read".into(),
            parameters_json: read_schema.to_string(),
            strict: true,
        },
    ];

    let root = client
        .create_continuation(CreateContinuationRequest {
            messages: vec![ConversationMessage {
                role: Role::System as i32,
                parts: vec![MessagePart {
                    part: Some(message_part::Part::Text("System header.".into())),
                }],
                phase: String::new(),
            }],
            tools: all_tools.clone(),
            core_parameters: HashMap::new(),
            cache_salt: "zero-dup-session".into(),
            prefill: true,
            reasoning_effort: None,
        })
        .await
        .unwrap()
        .into_inner();

    let (tx, mut rx) = tokio::sync::mpsc::channel::<SessionClientEvent>(16);
    let outbound = async_stream::stream! {
        while let Some(ev) = rx.recv().await {
            yield ev;
        }
    };
    let mut stream = client.session(outbound).await.unwrap().into_inner();

    // 1. Trunk turn: only `explore` allowed, require_exact_prefix=true.
    tx.send(SessionClientEvent {
        event: Some(session_client_event::Event::Start(StartTurn {
            parent_continuation_id: root.continuation_id.clone(),
            delta_messages: vec![user_msg("Inspect a")],
            tools: Vec::new(),
            tool_choice: Some(ToolChoice {
                mode: ToolChoiceMode::ToolChoiceAllowed as i32,
                named_tool: String::new(),
                allowed_tools: vec!["explore".into()],
                require_tool_call: false,
            }),
            parallel_tool_calls: true,
            answer_constraint: None,
            sampling: None,
            core_parameters: HashMap::new(),
            cache_salt: String::new(),
            continue_final_message: String::new(),
            max_output_tokens: Some(64),
            thinking_token_budget: None,
            require_exact_prefix: true,
            reasoning_effort: None,
            ephemeral_prefix_cache: false,
        })),
    })
    .await
    .unwrap();

    let mut trunk_call_id = String::new();
    let mut trunk_cont_id = String::new();
    let mut trunk_parent_prefix = 0u64;
    while let Some(msg) = stream.message().await.unwrap() {
        match msg.event.unwrap() {
            session_server_event::Event::Started(s) => trunk_parent_prefix = s.parent_prefix_tokens,
            session_server_event::Event::ToolCallDelta(tc) if tc.completed => {
                trunk_call_id = tc.id;
            }
            session_server_event::Event::Completed(c) => {
                trunk_cont_id = c.continuation.unwrap().continuation_id;
                break;
            }
            session_server_event::Event::Error(e) => panic!("trunk turn failed: {e:?}"),
            _ => {}
        }
    }
    assert!(trunk_parent_prefix > 0);
    assert!(!trunk_call_id.is_empty());

    // 2. Direct fork off trunk continuation with only `read` allowed + require_exact_prefix=true.
    tx.send(SessionClientEvent {
        event: Some(session_client_event::Event::Start(StartTurn {
            parent_continuation_id: trunk_cont_id.clone(),
            delta_messages: vec![ConversationMessage {
                role: Role::Tool as i32,
                parts: vec![MessagePart {
                    part: Some(message_part::Part::ToolResult(ToolResultPart {
                        id: trunk_call_id.clone(),
                        name: "explore".into(),
                        content: "Fork active.".into(),
                        is_error: false,
                        image_urls: Vec::new(),
                    })),
                }],
                phase: String::new(),
            }],
            tools: Vec::new(),
            tool_choice: Some(ToolChoice {
                mode: ToolChoiceMode::ToolChoiceAllowed as i32,
                named_tool: String::new(),
                allowed_tools: vec!["read".into()],
                require_tool_call: true,
            }),
            parallel_tool_calls: true,
            answer_constraint: None,
            sampling: None,
            core_parameters: HashMap::new(),
            cache_salt: String::new(),
            continue_final_message: String::new(),
            max_output_tokens: Some(64),
            thinking_token_budget: None,
            require_exact_prefix: true,
            reasoning_effort: None,
            ephemeral_prefix_cache: false,
        })),
    })
    .await
    .unwrap();

    let mut fork_call_id = String::new();
    let mut fork_cont_id = String::new();
    let mut fork_parent_prefix = 0u64;
    while let Some(msg) = stream.message().await.unwrap() {
        match msg.event.unwrap() {
            session_server_event::Event::Started(s) => fork_parent_prefix = s.parent_prefix_tokens,
            session_server_event::Event::ToolCallDelta(tc) if tc.completed => {
                fork_call_id = tc.id;
            }
            session_server_event::Event::Completed(c) => {
                fork_cont_id = c.continuation.unwrap().continuation_id;
                break;
            }
            session_server_event::Event::Error(e) => panic!("fork turn failed: {e:?}"),
            _ => {}
        }
    }
    assert!(fork_parent_prefix > trunk_parent_prefix);

    // 3. Empty allowed_tools + JsonSchema answer_constraint: prefix must remain 100% intact.
    let ok_schema = json!({
        "type": "object",
        "properties": { "ok": { "type": "boolean" } },
        "required": ["ok"],
        "additionalProperties": false
    });
    tx.send(SessionClientEvent {
        event: Some(session_client_event::Event::Start(StartTurn {
            parent_continuation_id: fork_cont_id.clone(),
            delta_messages: vec![ConversationMessage {
                role: Role::Tool as i32,
                parts: vec![MessagePart {
                    part: Some(message_part::Part::ToolResult(ToolResultPart {
                        id: fork_call_id,
                        name: "read".into(),
                        content: "L1: ok".into(),
                        is_error: false,
                        image_urls: Vec::new(),
                    })),
                }],
                phase: String::new(),
            }],
            tools: Vec::new(),
            tool_choice: Some(ToolChoice {
                mode: ToolChoiceMode::ToolChoiceAllowed as i32,
                named_tool: String::new(),
                allowed_tools: Vec::new(),
                require_tool_call: false,
            }),
            parallel_tool_calls: false,
            answer_constraint: Some(AnswerConstraint {
                constraint: Some(answer_constraint::Constraint::JsonSchema(
                    ok_schema.to_string(),
                )),
            }),
            sampling: None,
            core_parameters: HashMap::new(),
            cache_salt: String::new(),
            continue_final_message: String::new(),
            max_output_tokens: Some(64),
            thinking_token_budget: None,
            require_exact_prefix: true,
            reasoning_effort: None,
            ephemeral_prefix_cache: false,
        })),
    })
    .await
    .unwrap();

    while let Some(msg) = stream.message().await.unwrap() {
        match msg.event.unwrap() {
            session_server_event::Event::Completed(_) => break,
            session_server_event::Event::Error(e) => panic!("json turn failed: {e:?}"),
            _ => {}
        }
    }

    // Verify token-for-token exact prefix continuity across root -> trunk -> fork -> json turns.
    {
        let prompts = captured_prompts.lock().unwrap();
        assert_eq!(prompts.len(), 4);
        assert!(
            prompts[2].starts_with(&prompts[1]),
            "fork prompt must start with 100% of trunk prompt tokens"
        );
        assert!(
            prompts[3].starts_with(&prompts[2]),
            "empty allowed_tools + JsonSchema turn must start with 100% of fork prompt tokens"
        );
    }

    // 4. Attempting to replace declared tools on a child turn fails closed with failed_precondition.
    tx.send(SessionClientEvent {
        event: Some(session_client_event::Event::Start(StartTurn {
            parent_continuation_id: trunk_cont_id.clone(),
            delta_messages: vec![user_msg("swap tools")],
            tools: vec![all_tools[0].clone()],
            tool_choice: None,
            parallel_tool_calls: true,
            answer_constraint: None,
            sampling: None,
            core_parameters: HashMap::new(),
            cache_salt: String::new(),
            continue_final_message: String::new(),
            max_output_tokens: Some(16),
            thinking_token_budget: None,
            require_exact_prefix: false,
            reasoning_effort: None,
            ephemeral_prefix_cache: false,
        })),
    })
    .await
    .unwrap();
    let err = match stream.message().await.unwrap().unwrap().event.unwrap() {
        session_server_event::Event::Error(e) => e,
        other => panic!("expected failed_precondition error, got {other:?}"),
    };
    assert_eq!(err.code, "failed_precondition");
    assert!(err.message.contains("cannot change declared tools"));

    // 5. ToolChoice::Named (which filters rendered `tools` from `[explore, read]` down to
    // `[explore]` at token 0) with require_exact_prefix=true fails closed with failed_precondition.
    // (Note: under DSF-B032, ToolChoice::None intentionally keeps offered `tools` rendered to
    // preserve prefix reuse while suppressing reply-time calls.)
    tx.send(SessionClientEvent {
        event: Some(session_client_event::Event::Start(StartTurn {
            parent_continuation_id: trunk_cont_id,
            delta_messages: vec![user_msg("filter tools")],
            tools: Vec::new(),
            tool_choice: Some(ToolChoice {
                mode: ToolChoiceMode::ToolChoiceNamed as i32,
                named_tool: "explore".into(),
                allowed_tools: Vec::new(),
                require_tool_call: false,
            }),
            parallel_tool_calls: false,
            answer_constraint: None,
            sampling: None,
            core_parameters: HashMap::new(),
            cache_salt: String::new(),
            continue_final_message: String::new(),
            max_output_tokens: Some(16),
            thinking_token_budget: None,
            require_exact_prefix: true,
            reasoning_effort: None,
            ephemeral_prefix_cache: false,
        })),
    })
    .await
    .unwrap();
    let err = match stream.message().await.unwrap().unwrap().event.unwrap() {
        session_server_event::Event::Error(e) => e,
        other => panic!("expected failed_precondition on prefix divergence, got {other:?}"),
    };
    assert_eq!(err.code, "failed_precondition");
    assert!(err.message.contains("exact continuation prefix violated"));

    drop(tx);
    drop(stream);
    drop(client);
    worker_stop.store(true, Ordering::Release);
    server_task.abort();
    let _ = server_task.await;
    worker_thread.join().unwrap();
}


#[tokio::test]
async fn grpc_parallel_forks_inherit_thinking_and_append_chains_with_exact_prefix() {
    let (addr, frontend, receiver, server_task) =
        spawn_grpc_http_server(None, vec!["grpc-fork-test".into()], true, None).await;

    let worker_stop = Arc::new(AtomicBool::new(false));
    let worker_stop_bg = worker_stop.clone();
    let worker_frontend = frontend.clone();
    let captured_prompts: Arc<Mutex<Vec<Vec<u32>>>> = Arc::new(Mutex::new(Vec::new()));
    let captured_prompts_bg = captured_prompts.clone();

    let worker_thread = std::thread::spawn(move || {
        let mut generation_idx = 0usize;
        while !worker_stop_bg.load(Ordering::Acquire) {
            let msg = match receiver.recv_timeout(Duration::from_millis(20)) {
                Ok(msg) => msg,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            };
            let WorkerMessage::Text(mut group) = msg else {
                continue;
            };
            let incoming = group.remove(0);
            let prompt_tokens = incoming.prompt.tokens.clone();
            let prompt_len = prompt_tokens.len();
            captured_prompts_bg.lock().unwrap().push(prompt_tokens);

            if incoming.prompt.prefill_only {
                if let Some(adm) = incoming.admission.lock().unwrap().take() {
                    let _ = adm.send(Ok(()));
                }
                let _ = incoming.events.blocking_send(GenerationEvent::Finished {
                    prompt_tokens: prompt_len,
                    generated_tokens: 0,
                    reused_prompt_tokens: prompt_len as u64,
                    reason: "stop",
                    termination: crate::output::Termination::Eos,
                    stop_sequence: None,
                });
                continue;
            }

            generation_idx += 1;
            let reply_text = match generation_idx {
                1 => "<think>secret number 84729</think><tool_call><function=explore><parameter=q>guess</parameter></function></tool_call>",
                2 => "<tool_call><function=shell><parameter=cmd>echo ok</parameter></function></tool_call>",
                3 => "<tool_call><function=finish><parameter=summary>84729</parameter></function></tool_call>",
                4 => "<tool_call><function=finish><parameter=summary>sibling-84729</parameter></function></tool_call>",
                _ => "Fork reported 84729.",
            };
            let tokens = worker_frontend.encode(reply_text, false).unwrap();
            let generated = tokens.len() as u32;
            if let Some(adm) = incoming.admission.lock().unwrap().take() {
                let _ = adm.send(Ok(()));
            }
            if let Some(ft) = incoming.first_token.take() {
                let _ = ft.send(Ok(prompt_len as u64));
            }
            for tok in tokens {
                let _ = incoming.events.blocking_send(GenerationEvent::Token(tok));
            }
            let _ = incoming.events.blocking_send(GenerationEvent::Finished {
                prompt_tokens: prompt_len,
                generated_tokens: generated,
                reused_prompt_tokens: prompt_len as u64,
                reason: "stop",
                termination: crate::output::Termination::Eos,
                stop_sequence: None,
            });
        }
    });

    let channel = Endpoint::from_shared(format!("http://{addr}"))
        .unwrap()
        .connect()
        .await
        .unwrap();
    let mut client = ContinuationServiceClient::new(channel);

    let obj_one = |field: &str| {
        json!({
            "type": "object",
            "properties": { field: { "type": "string" } },
            "required": [field],
            "additionalProperties": false
        })
        .to_string()
    };
    let all_tools = vec![
        ToolDefinition {
            name: "explore".into(),
            description: "Explore".into(),
            parameters_json: obj_one("q"),
            strict: true,
        },
        ToolDefinition {
            name: "shell".into(),
            description: "Shell".into(),
            parameters_json: obj_one("cmd"),
            strict: true,
        },
        ToolDefinition {
            name: "finish".into(),
            description: "Finish".into(),
            parameters_json: obj_one("summary"),
            strict: true,
        },
    ];

    let root = client
        .create_continuation(CreateContinuationRequest {
            messages: vec![ConversationMessage {
                role: Role::System as i32,
                parts: vec![MessagePart {
                    part: Some(message_part::Part::Text("System header.".into())),
                }],
                phase: String::new(),
            }],
            tools: all_tools,
            core_parameters: HashMap::new(),
            cache_salt: "think-fork-session".into(),
            prefill: true,
            reasoning_effort: None,
        })
        .await
        .unwrap()
        .into_inner();

    let run_one = |mut c: ContinuationServiceClient<tonic::transport::Channel>, start: StartTurn| async move {
        let (tx, mut rx) = tokio::sync::mpsc::channel::<SessionClientEvent>(4);
        let outbound = async_stream::stream! {
            while let Some(ev) = rx.recv().await {
                yield ev;
            }
        };
        let mut stream = c.session(outbound).await.unwrap().into_inner();
        tx.send(SessionClientEvent {
            event: Some(session_client_event::Event::Start(start)),
        })
        .await
        .unwrap();
        let mut parent_prefix = 0u64;
        let mut prompt_tokens = 0u64;
        let mut call_id = String::new();
        let mut cont_id = String::new();
        while let Some(msg) = stream.message().await.unwrap() {
            match msg.event.unwrap() {
                session_server_event::Event::Started(s) => {
                    parent_prefix = s.parent_prefix_tokens;
                    prompt_tokens = s.prompt_tokens;
                }
                session_server_event::Event::ToolCallDelta(tc) if tc.completed => {
                    call_id = tc.id;
                }
                session_server_event::Event::Completed(done) => {
                    cont_id = done.continuation.unwrap().continuation_id;
                    break;
                }
                session_server_event::Event::Error(e) => panic!("unexpected turn error: {e:?}"),
                _ => {}
            }
        }
        (cont_id, call_id, prompt_tokens, parent_prefix)
    };

    // 1. Trunk turn thinks `<think>secret number 84729</think>` and calls `explore`.
    let (trunk_cont, trunk_call_id, trunk_prompt_tokens, _) = run_one(
        client.clone(),
        StartTurn {
            parent_continuation_id: root.continuation_id.clone(),
            delta_messages: vec![user_msg("Think of a number and explore")],
            tools: Vec::new(),
            tool_choice: Some(ToolChoice {
                mode: ToolChoiceMode::ToolChoiceAllowed as i32,
                named_tool: String::new(),
                allowed_tools: vec!["explore".into()],
                require_tool_call: false,
            }),
            parallel_tool_calls: true,
            answer_constraint: None,
            sampling: None,
            core_parameters: HashMap::new(),
            cache_salt: String::new(),
            continue_final_message: String::new(),
            max_output_tokens: Some(64),
            thinking_token_budget: None,
            require_exact_prefix: true,
            reasoning_effort: None,
            ephemeral_prefix_cache: false,
        },
    )
    .await;

    // 2. Fork 1 off `trunk_cont` runs `shell`, streams tool output via `Append`, then resumes with
    //    `delta_messages = []` and `require_exact_prefix = true`.
    let (fork1_cont, shell_call_id, _fork1_prompt, fork1_parent_prefix) = run_one(
        client.clone(),
        StartTurn {
            parent_continuation_id: trunk_cont.clone(),
            delta_messages: vec![ConversationMessage {
                role: Role::Tool as i32,
                parts: vec![MessagePart {
                    part: Some(message_part::Part::ToolResult(ToolResultPart {
                        id: trunk_call_id.clone(),
                        name: "explore".into(),
                        content: "Fork 1 active.".into(),
                        is_error: false,
                        image_urls: Vec::new(),
                    })),
                }],
                phase: String::new(),
            }],
            tools: Vec::new(),
            tool_choice: Some(ToolChoice {
                mode: ToolChoiceMode::ToolChoiceAllowed as i32,
                named_tool: String::new(),
                allowed_tools: vec!["shell".into(), "finish".into()],
                require_tool_call: true,
            }),
            parallel_tool_calls: true,
            answer_constraint: None,
            sampling: None,
            core_parameters: HashMap::new(),
            cache_salt: String::new(),
            continue_final_message: String::new(),
            max_output_tokens: Some(64),
            thinking_token_budget: None,
            require_exact_prefix: true,
            reasoning_effort: None,
            ephemeral_prefix_cache: false,
        },
    )
    .await;
    assert!(
        fork1_parent_prefix > trunk_prompt_tokens,
        "fork1 parent_prefix_tokens ({fork1_parent_prefix}) must cover trunk prompt ({trunk_prompt_tokens}) plus generated <think> tokens; fork1_tail={:?}",
        {
            let prompts = captured_prompts.lock().unwrap();
            let tail = &prompts[2][trunk_prompt_tokens.saturating_sub(2) as usize..];
            (tail.to_vec(), frontend.decode(tail, false).unwrap())
        }
    );

    let append_stream = futures_util::stream::iter(vec![
        AppendRequest {
            payload: Some(append_request::Payload::Header(AppendHeader {
                parent_continuation_id: fork1_cont.clone(),
                role: Role::Tool as i32,
                tool_call_id: shell_call_id,
                tool_name: "shell".into(),
                is_error: false,
                tools: Vec::new(),
                core_parameters: HashMap::new(),
                cache_salt: String::new(),
                ephemeral_prefix_cache: false,
            })),
        },
        AppendRequest {
            payload: Some(append_request::Payload::Chunk(AppendChunk {
                text: "ok\n".into(),
                flush_prefill: true,
            })),
        },
        AppendRequest {
            payload: Some(append_request::Payload::Chunk(AppendChunk {
                text: "[exit code: 0]".into(),
                flush_prefill: false,
            })),
        },
    ]);
    let app_resp = client.append(append_stream).await.unwrap().into_inner();
    let app_cont = app_resp.continuation.unwrap().continuation_id;
    let app_prompt_tokens = app_resp.prompt_tokens;

    // Eagerly delete fork1_cont immediately after Append advances the worker lineage.
    client
        .delete_continuation(DeleteContinuationRequest {
            continuation_id: fork1_cont,
            ..Default::default()
        })
        .await
        .unwrap();

    // Resume Fork 1 directly from Append continuation with empty delta_messages + exact prefix.
    let (fork1_done, _, _, fork1_after_append_prefix) = run_one(
        client.clone(),
        StartTurn {
            parent_continuation_id: app_cont.clone(),
            delta_messages: Vec::new(),
            tools: Vec::new(),
            tool_choice: Some(ToolChoice {
                mode: ToolChoiceMode::ToolChoiceAllowed as i32,
                named_tool: String::new(),
                allowed_tools: vec!["shell".into(), "finish".into()],
                require_tool_call: true,
            }),
            parallel_tool_calls: true,
            answer_constraint: None,
            sampling: None,
            core_parameters: HashMap::new(),
            cache_salt: String::new(),
            continue_final_message: String::new(),
            max_output_tokens: Some(64),
            thinking_token_budget: None,
            require_exact_prefix: true,
            reasoning_effort: None,
            ephemeral_prefix_cache: false,
        },
    )
    .await;
    assert_eq!(fork1_after_append_prefix, app_prompt_tokens);

    client
        .delete_continuation(DeleteContinuationRequest {
            continuation_id: app_cont,
            ..Default::default()
        })
        .await
        .unwrap();
    client
        .delete_continuation(DeleteContinuationRequest {
            continuation_id: fork1_done,
            ..Default::default()
        })
        .await
        .unwrap();

    // 3. Sibling Fork 2 branches off the SAME `trunk_cont` with require_exact_prefix=true.
    let (fork2_done, _, _, fork2_parent_prefix) = run_one(
        client.clone(),
        StartTurn {
            parent_continuation_id: trunk_cont.clone(),
            delta_messages: vec![ConversationMessage {
                role: Role::Tool as i32,
                parts: vec![MessagePart {
                    part: Some(message_part::Part::ToolResult(ToolResultPart {
                        id: trunk_call_id.clone(),
                        name: "explore".into(),
                        content: "Fork 2 active.".into(),
                        is_error: false,
                        image_urls: Vec::new(),
                    })),
                }],
                phase: String::new(),
            }],
            tools: Vec::new(),
            tool_choice: Some(ToolChoice {
                mode: ToolChoiceMode::ToolChoiceAllowed as i32,
                named_tool: String::new(),
                allowed_tools: vec!["shell".into(), "finish".into()],
                require_tool_call: true,
            }),
            parallel_tool_calls: true,
            answer_constraint: None,
            sampling: None,
            core_parameters: HashMap::new(),
            cache_salt: String::new(),
            continue_final_message: String::new(),
            max_output_tokens: Some(64),
            thinking_token_budget: None,
            require_exact_prefix: true,
            reasoning_effort: None,
            ephemeral_prefix_cache: false,
        },
    )
    .await;
    assert_eq!(fork2_parent_prefix, fork1_parent_prefix);
    client
        .delete_continuation(DeleteContinuationRequest {
            continuation_id: fork2_done,
            ..Default::default()
        })
        .await
        .unwrap();

    // 4. Verify `trunk_cont` survived all fork deletions and trunk continues with exact prefix.
    client
        .get_continuation(GetContinuationRequest {
            continuation_id: trunk_cont.clone(),
        })
        .await
        .unwrap();
    let (_trunk_final, _, _, trunk_round2_prefix) = run_one(
        client.clone(),
        StartTurn {
            parent_continuation_id: trunk_cont,
            delta_messages: vec![ConversationMessage {
                role: Role::Tool as i32,
                parts: vec![MessagePart {
                    part: Some(message_part::Part::ToolResult(ToolResultPart {
                        id: trunk_call_id,
                        name: "explore".into(),
                        content: "Summary: 84729".into(),
                        is_error: false,
                        image_urls: Vec::new(),
                    })),
                }],
                phase: String::new(),
            }],
            tools: Vec::new(),
            tool_choice: Some(ToolChoice {
                mode: ToolChoiceMode::ToolChoiceAllowed as i32,
                named_tool: String::new(),
                allowed_tools: vec!["explore".into()],
                require_tool_call: false,
            }),
            parallel_tool_calls: true,
            answer_constraint: None,
            sampling: None,
            core_parameters: HashMap::new(),
            cache_salt: String::new(),
            continue_final_message: String::new(),
            max_output_tokens: Some(64),
            thinking_token_budget: None,
            require_exact_prefix: true,
            reasoning_effort: None,
            ephemeral_prefix_cache: false,
        },
    )
    .await;
    assert_eq!(trunk_round2_prefix, fork1_parent_prefix);

    // Verify rendered Fork 1 prompt actually contains the trunk's `<think>secret number 84729</think>`.
    {
        let prompts = captured_prompts.lock().unwrap();
        let fork1_decoded = frontend.decode(&prompts[2], false).unwrap();
        assert!(
            fork1_decoded.contains("<think>secret number 84729</think>"),
            "fork prompt must inherit trunk's thinking block verbatim: {fork1_decoded:?}"
        );
    }

    drop(client);
    worker_stop.store(true, Ordering::Release);
    server_task.abort();
    let _ = server_task.await;
    worker_thread.join().unwrap();
}

#[tokio::test]
async fn grpc_cancel_turn_preserves_parent_continuation_and_allows_exact_prefix_retry() {
    let (addr, frontend, receiver, server_task) =
        spawn_grpc_http_server(None, vec!["grpc-cancel-test".into()], true, None).await;

    let worker_stop = Arc::new(AtomicBool::new(false));
    let worker_stop_bg = worker_stop.clone();
    let worker_frontend = frontend.clone();

    let worker_thread = std::thread::spawn(move || {
        let mut generation_idx = 0usize;
        while !worker_stop_bg.load(Ordering::Acquire) {
            let msg = match receiver.recv_timeout(Duration::from_millis(20)) {
                Ok(msg) => msg,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            };
            let WorkerMessage::Text(mut group) = msg else {
                continue;
            };
            let incoming = group.remove(0);
            let prompt_len = incoming.prompt.tokens.len();
            if incoming.prompt.prefill_only {
                if let Some(adm) = incoming.admission.lock().unwrap().take() {
                    let _ = adm.send(Ok(()));
                }
                let _ = incoming.events.blocking_send(GenerationEvent::Finished {
                    prompt_tokens: prompt_len,
                    generated_tokens: 0,
                    reused_prompt_tokens: prompt_len as u64,
                    reason: "stop",
                    termination: crate::output::Termination::Eos,
                    stop_sequence: None,
                });
                continue;
            }
            generation_idx += 1;
            if let Some(adm) = incoming.admission.lock().unwrap().take() {
                let _ = adm.send(Ok(()));
            }
            if let Some(ft) = incoming.first_token.take() {
                let _ = ft.send(Ok(prompt_len as u64));
            }
            if generation_idx == 1 {
                // Emit one token and wait for cancellation (receiver closed).
                let tok = worker_frontend.encode("wait", false).unwrap()[0];
                let _ = incoming.events.blocking_send(GenerationEvent::Token(tok));
                let deadline = std::time::Instant::now() + Duration::from_secs(2);
                while !incoming.events.is_closed() && std::time::Instant::now() < deadline {
                    std::thread::sleep(Duration::from_millis(10));
                }
            } else {
                let tokens = worker_frontend.encode("Recovered after cancel.", false).unwrap();
                let generated = tokens.len() as u32;
                for tok in tokens {
                    let _ = incoming.events.blocking_send(GenerationEvent::Token(tok));
                }
                let _ = incoming.events.blocking_send(GenerationEvent::Finished {
                    prompt_tokens: prompt_len,
                    generated_tokens: generated,
                    reused_prompt_tokens: prompt_len as u64,
                    reason: "stop",
                    termination: crate::output::Termination::Eos,
                    stop_sequence: None,
                });
            }
        }
    });

    let channel = Endpoint::from_shared(format!("http://{addr}"))
        .unwrap()
        .connect()
        .await
        .unwrap();
    let mut client = ContinuationServiceClient::new(channel);

    let root = client
        .create_continuation(CreateContinuationRequest {
            messages: vec![ConversationMessage {
                role: Role::System as i32,
                parts: vec![MessagePart {
                    part: Some(message_part::Part::Text("System header.".into())),
                }],
                phase: String::new(),
            }],
            tools: Vec::new(),
            core_parameters: HashMap::new(),
            cache_salt: "cancel-session".into(),
            prefill: true,
            reasoning_effort: None,
        })
        .await
        .unwrap()
        .into_inner();

    let (tx, mut rx) = tokio::sync::mpsc::channel::<SessionClientEvent>(16);
    let outbound = async_stream::stream! {
        while let Some(ev) = rx.recv().await {
            yield ev;
        }
    };
    let mut stream = client.session(outbound).await.unwrap().into_inner();

    // Start turn 1 and cancel immediately after TurnStarted arrives.
    tx.send(SessionClientEvent {
        event: Some(session_client_event::Event::Start(StartTurn {
            parent_continuation_id: root.continuation_id.clone(),
            delta_messages: vec![user_msg("Long turn to cancel")],
            tools: Vec::new(),
            tool_choice: None,
            parallel_tool_calls: false,
            answer_constraint: None,
            sampling: None,
            core_parameters: HashMap::new(),
            cache_salt: String::new(),
            continue_final_message: String::new(),
            max_output_tokens: Some(64),
            thinking_token_budget: None,
            require_exact_prefix: true,
            reasoning_effort: None,
            ephemeral_prefix_cache: false,
        })),
    })
    .await
    .unwrap();
    // Wait for Turn 1's Started + first streamed token before cancelling so no stale Turn 1
    // TextDelta stays queued ahead of Turn 2 on the same bidirectional session stream.
    match stream.message().await.unwrap().unwrap().event.unwrap() {
        session_server_event::Event::Started(_) => {}
        other => panic!("expected Started before cancel, got {other:?}"),
    }
    match stream.message().await.unwrap().unwrap().event.unwrap() {
        session_server_event::Event::TextDelta(_) => {}
        other => panic!("expected first TextDelta before cancel, got {other:?}"),
    }
    tx.send(SessionClientEvent {
        event: Some(session_client_event::Event::Cancel(CancelTurn {})),
    })
    .await
    .unwrap();

    // Parent continuation must remain intact and immediately usable for the next turn.
    client
        .get_continuation(GetContinuationRequest {
            continuation_id: root.continuation_id.clone(),
        })
        .await
        .unwrap();

    tx.send(SessionClientEvent {
        event: Some(session_client_event::Event::Start(StartTurn {
            parent_continuation_id: root.continuation_id.clone(),
            delta_messages: vec![user_msg("Retry after cancel")],
            tools: Vec::new(),
            tool_choice: None,
            parallel_tool_calls: false,
            answer_constraint: None,
            sampling: None,
            core_parameters: HashMap::new(),
            cache_salt: String::new(),
            continue_final_message: String::new(),
            max_output_tokens: Some(64),
            thinking_token_budget: None,
            require_exact_prefix: true,
            reasoning_effort: None,
            ephemeral_prefix_cache: false,
        })),
    })
    .await
    .unwrap();
    let mut recovered_text = String::new();
    while let Some(msg) = stream.message().await.unwrap() {
        match msg.event.unwrap() {
            session_server_event::Event::TextDelta(t) => recovered_text.push_str(&t.text),
            session_server_event::Event::Completed(_) => break,
            session_server_event::Event::Error(e) => panic!("retry after cancel failed: {e:?}"),
            _ => {}
        }
    }
    assert_eq!(recovered_text, "Recovered after cancel.");

    drop(tx);
    drop(stream);
    drop(client);
    worker_stop.store(true, Ordering::Release);
    server_task.abort();
    let _ = server_task.await;
    worker_thread.join().unwrap();
}


#[tokio::test]
async fn grpc_continue_final_message_merges_assistant_parts_and_preserves_exact_prefix() {
    let (addr, frontend, receiver, server_task) =
        spawn_grpc_http_server(None, vec!["grpc-continue-test".into()], true, None).await;

    let worker_stop = Arc::new(AtomicBool::new(false));
    let worker_stop_bg = worker_stop.clone();
    let worker_frontend = frontend.clone();
    let captured_prompts = Arc::new(Mutex::new(Vec::<Vec<u32>>::new()));
    let captured_prompts_bg = captured_prompts.clone();

    let worker_thread = std::thread::spawn(move || {
        let mut generation_idx = 0usize;
        while !worker_stop_bg.load(Ordering::Acquire) {
            let msg = match receiver.recv_timeout(Duration::from_millis(20)) {
                Ok(msg) => msg,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            };
            let WorkerMessage::Text(mut group) = msg else {
                continue;
            };
            let incoming = group.remove(0);
            let prompt_len = incoming.prompt.tokens.len();
            captured_prompts_bg
                .lock()
                .unwrap()
                .push(incoming.prompt.tokens.clone());
            if incoming.prompt.prefill_only {
                if let Some(adm) = incoming.admission.lock().unwrap().take() {
                    let _ = adm.send(Ok(()));
                }
                let _ = incoming.events.blocking_send(GenerationEvent::Finished {
                    prompt_tokens: prompt_len,
                    generated_tokens: 0,
                    reused_prompt_tokens: prompt_len as u64,
                    reason: "stop",
                    termination: crate::output::Termination::Eos,
                    stop_sequence: None,
                });
                continue;
            }
            generation_idx += 1;
            if let Some(adm) = incoming.admission.lock().unwrap().take() {
                let _ = adm.send(Ok(()));
            }
            if let Some(ft) = incoming.first_token.take() {
                let _ = ft.send(Ok(prompt_len as u64));
            }
            let reply = if generation_idx == 1 {
                "Final merged answer."
            } else {
                "Follow-up confirmed."
            };
            let tokens = worker_frontend.encode(reply, false).unwrap();
            let generated = tokens.len() as u32;
            for tok in tokens {
                let _ = incoming.events.blocking_send(GenerationEvent::Token(tok));
            }
            let _ = incoming.events.blocking_send(GenerationEvent::Finished {
                prompt_tokens: prompt_len,
                generated_tokens: generated,
                reused_prompt_tokens: prompt_len as u64,
                reason: "stop",
                termination: crate::output::Termination::Eos,
                stop_sequence: None,
            });
        }
    });

    let channel = Endpoint::from_shared(format!("http://{addr}"))
        .unwrap()
        .connect()
        .await
        .unwrap();
    let mut client = ContinuationServiceClient::new(channel);

    let root = client
        .create_continuation(CreateContinuationRequest {
            messages: vec![ConversationMessage {
                role: Role::System as i32,
                parts: vec![MessagePart {
                    part: Some(message_part::Part::Text("System header.".into())),
                }],
                phase: String::new(),
            }],
            tools: Vec::new(),
            core_parameters: HashMap::new(),
            cache_salt: "continue-final-session".into(),
            prefill: true,
            reasoning_effort: None,
        })
        .await
        .unwrap()
        .into_inner();

    let (tx, mut rx) = tokio::sync::mpsc::channel::<SessionClientEvent>(16);
    let outbound = async_stream::stream! {
        while let Some(ev) = rx.recv().await {
            yield ev;
        }
    };
    let mut stream = client.session(outbound).await.unwrap().into_inner();

    // Turn 1 continues a partial assistant reasoning message with continue_final_message="content".
    tx.send(SessionClientEvent {
        event: Some(session_client_event::Event::Start(StartTurn {
            parent_continuation_id: root.continuation_id.clone(),
            delta_messages: vec![
                user_msg("Solve the problem"),
                ConversationMessage {
                    role: Role::Assistant as i32,
                    parts: vec![MessagePart {
                        part: Some(message_part::Part::Reasoning("kept plan".into())),
                    }],
                    phase: String::new(),
                },
            ],
            tools: Vec::new(),
            tool_choice: None,
            parallel_tool_calls: false,
            answer_constraint: None,
            sampling: None,
            core_parameters: HashMap::new(),
            cache_salt: String::new(),
            continue_final_message: "content".into(),
            max_output_tokens: Some(64),
            thinking_token_budget: None,
            require_exact_prefix: true,
            reasoning_effort: None,
            ephemeral_prefix_cache: false,
        })),
    })
    .await
    .unwrap();
    let mut turn1_cont = None;
    while let Some(msg) = stream.message().await.unwrap() {
        match msg.event.unwrap() {
            session_server_event::Event::Completed(done) => {
                turn1_cont = done.continuation.map(|c| c.continuation_id);
                break;
            }
            session_server_event::Event::Error(e) => {
                panic!("turn 1 continue_final_message failed: {e:?}")
            }
            _ => {}
        }
    }
    let turn1_cont = turn1_cont.expect("turn 1 continuation");

    // Turn 2 branches from Turn 1 with require_exact_prefix=true. If Turn 1 had pushed a duplicate
    // Role::Assistant message, template rendering would insert an extra assistant turn boundary
    // and fail exact-prefix verification.
    tx.send(SessionClientEvent {
        event: Some(session_client_event::Event::Start(StartTurn {
            parent_continuation_id: turn1_cont,
            delta_messages: vec![user_msg("Now summarize")],
            tools: Vec::new(),
            tool_choice: None,
            parallel_tool_calls: false,
            answer_constraint: None,
            sampling: None,
            core_parameters: HashMap::new(),
            cache_salt: String::new(),
            continue_final_message: String::new(),
            max_output_tokens: Some(64),
            thinking_token_budget: None,
            require_exact_prefix: true,
            reasoning_effort: None,
            ephemeral_prefix_cache: false,
        })),
    })
    .await
    .unwrap();
    let mut turn2_text = String::new();
    while let Some(msg) = stream.message().await.unwrap() {
        match msg.event.unwrap() {
            session_server_event::Event::TextDelta(t) => turn2_text.push_str(&t.text),
            session_server_event::Event::Completed(_) => break,
            session_server_event::Event::Error(e) => {
                panic!("turn 2 exact-prefix child turn failed: {e:?}")
            }
            _ => {}
        }
    }
    assert_eq!(turn2_text, "Follow-up confirmed.");

    let prompts = captured_prompts.lock().unwrap();
    let turn2_decoded = frontend.decode(prompts.last().unwrap(), false).unwrap();
    assert!(
        turn2_decoded.contains("<|im_start|>assistant\n<think>kept plan</think>Final merged answer.<|im_end|>\n<|im_start|>user\nNow summarize"),
        "expected single merged assistant turn without duplicate assistant header: {turn2_decoded:?}"
    );

    drop(tx);
    drop(stream);
    drop(client);
    worker_stop.store(true, Ordering::Release);
    server_task.abort();
    let _ = server_task.await;
    worker_thread.join().unwrap();
}

#[tokio::test]
async fn grpc_ephemeral_branch_evicts_vram_up_to_parent_on_delete_and_abort() {
    let fixture = grpc_tool_fixture();
    let identity = fixture.config.identity;
    let eos = fixture.config.eos_token_ids[0];
    let (addr, frontend, rx, admin_rx, server_task) =
        spawn_grpc_http_server_with_admin(fixture, None, vec!["evict-test".into()], true, None)
            .await;

    let reply_tokens = frontend.encode("branch reply", false).unwrap();
    // Padded tool-call reply for worker round 1 so its raw generated tokens diverge from
    // the canonicalized re-render in the following Append (matching real multi-round tool calls).
    let diverged_tool_tokens = frontend
        .encode(
            "<tool_call>\n<function=finish>\n<parameter=summary>step one</parameter>\n</function>\n</tool_call>",
            false,
        )
        .unwrap();
    let captured_policies = Arc::new(Mutex::new(Vec::<crate::cache::PrefixCacheWritePolicy>::new()));
    let captured_evictions = Arc::new(Mutex::new(Vec::<(usize, u64, usize)>::new()));
    let cache_snapshot = Arc::new(Mutex::new((0usize, None::<crate::cache::CheckpointId>)));
    let worker_policies = Arc::clone(&captured_policies);
    let worker_evictions = Arc::clone(&captured_evictions);
    let worker_snapshot = Arc::clone(&cache_snapshot);
    let worker_stop = Arc::new(AtomicBool::new(false));
    let worker_stop_bg = Arc::clone(&worker_stop);

    // Back the mock worker with a real PrefixCheckpointCache so we verify exact key matching,
    // trunk preservation, sibling preservation, only_child restoration, and abort cleanup end to end.
    let worker_thread = std::thread::spawn(move || {
        let mut cache = crate::cache::PrefixCheckpointCache::new(identity, 128, 128, 64).unwrap();
        let mut next_page = 0u32;
        let mut next_snap = 1u32;
        let mut epoch = 1u64;
        let mut trunk_leaf_id: Option<crate::cache::CheckpointId> = None;
        let mut decode_turn_idx = 0usize;

        let update_snapshot = |cache: &crate::cache::PrefixCheckpointCache,
                               trunk_leaf_id: Option<crate::cache::CheckpointId>| {
            let stats = cache.stats();
            let total = stats.published_checkpoints + stats.pending_checkpoints;
            let trunk_only_child = trunk_leaf_id
                .and_then(|id| cache.checkpoint(id).ok())
                .and_then(|cp| cp.only_child());
            *worker_snapshot.lock().unwrap() = (total, trunk_only_child);
        };

        let publish_for_prompt = |cache: &mut crate::cache::PrefixCheckpointCache,
                                  next_page: &mut u32,
                                  next_snap: &mut u32,
                                  epoch: &mut u64,
                                  tokens: &[u32],
                                  salt: Option<&str>|
         -> (u64, Option<crate::cache::CheckpointId>) {
            let mut history = crate::cache::PrefixHistory::with_core_parameters_and_salt(
                identity,
                std::iter::empty::<(&str, f32)>(),
                salt,
            );
            history.append(tokens, &[]).unwrap();
            let initial_lookup = cache.lookup(&history).unwrap();
            let consumed = tokens.len() as u64;
            let mut parent = initial_lookup.checkpoint;
            let mut parent_tokens = initial_lookup.consumed_tokens;
            // Publish page-aligned checkpoints (every 64 tokens, matching RequestScheduler's
            // chunked prefill) plus the terminal endpoint so mid-turn prefixes match realistic
            // page boundaries.
            let mut boundary = ((parent_tokens / 64) + 1) * 64;
            while boundary <= consumed {
                let tail_pages = vec![crate::cache::PageId(*next_page)];
                *next_page += 1;
                let snap = crate::cache::SnapshotId(*next_snap);
                *next_snap += 1;
                *epoch += 1;
                let res = cache
                    .publish_with_retention(
                        &history,
                        &crate::cache::Publication {
                            parent,
                            consumed_tokens: boundary,
                            tail_pages,
                            snapshot: crate::cache::StateSnapshot {
                                id: snap,
                                consumed_tokens: boundary,
                            },
                            ready_after: crate::cache::Fence(0),
                        },
                        crate::cache::RetentionRole::Anchor,
                        *epoch,
                    )
                    .unwrap();
                parent = Some(res.id());
                parent_tokens = boundary;
                boundary += 64;
            }
            if consumed > parent_tokens {
                let snap = crate::cache::SnapshotId(*next_snap);
                *next_snap += 1;
                *epoch += 1;
                let res = cache
                    .publish_with_retention(
                        &history,
                        &crate::cache::Publication {
                            parent,
                            consumed_tokens: consumed,
                            tail_pages: Vec::new(),
                            snapshot: crate::cache::StateSnapshot {
                                id: snap,
                                consumed_tokens: consumed,
                            },
                            ready_after: crate::cache::Fence(0),
                        },
                        crate::cache::RetentionRole::Endpoint,
                        *epoch,
                    )
                    .unwrap();
                parent = Some(res.id());
            }
            (initial_lookup.consumed_tokens, parent)
        };

        while !worker_stop_bg.load(Ordering::Acquire) {
            while let Ok(cmd) = admin_rx.try_recv() {
                if let AdminCommand::EvictPrefixBranch {
                    histories,
                    retain_up_to_tokens,
                    reply,
                } = cmd
                {
                    let report = cache
                        .evict_branch(&histories, retain_up_to_tokens)
                        .map(|ev| {
                            let _ = cache.advance_completed(crate::cache::Fence(0));
                            let stats = cache.stats();
                            crate::execution::CacheEvictionReport {
                                evicted_checkpoints: ev.retired.len(),
                                evicted_pages: ev.pages_scheduled,
                                evicted_snapshots: ev.snapshots_scheduled,
                                remaining_checkpoints: stats.published_checkpoints
                                    + stats.pending_checkpoints,
                            }
                        });
                    update_snapshot(&cache, trunk_leaf_id);
                    if let Ok(ref rep) = report {
                        worker_evictions.lock().unwrap().push((
                            rep.evicted_checkpoints,
                            retain_up_to_tokens,
                            rep.remaining_checkpoints,
                        ));
                    }
                    if let Some(reply) = reply {
                        let _ = reply.send(report);
                    }
                }
            }
            if let Ok(WorkerMessage::Text(group)) = rx.recv_timeout(Duration::from_millis(10)) {
                for incoming in group {
                    worker_policies
                        .lock()
                        .unwrap()
                        .push(incoming.prompt.cache_write_policy);
                    let effective_salt = incoming
                        .derived_cache_salt
                        .as_deref()
                        .or_else(|| incoming.prompt.cache_salt());
                    let prompt_len = incoming.prompt.tokens.len();
                    let (reused, _) = publish_for_prompt(
                        &mut cache,
                        &mut next_page,
                        &mut next_snap,
                        &mut epoch,
                        &incoming.prompt.tokens,
                        effective_salt,
                    );
                    if let Some(adm) = incoming.admission.lock().unwrap().take() {
                        let _ = adm.send(Ok(()));
                    }
                    if incoming.prompt.prefill_only {
                        update_snapshot(&cache, trunk_leaf_id);
                        let _ = incoming.events.blocking_send(GenerationEvent::Finished {
                            prompt_tokens: prompt_len,
                            generated_tokens: 0,
                            reused_prompt_tokens: reused,
                            reason: "stop",
                            termination: crate::output::Termination::Eos,
                            stop_sequence: None,
                        });
                    } else {
                        if let Some(ft) = incoming.first_token.take() {
                            let _ = ft.send(Ok(reused));
                        }
                        // Turn 0 is the trunk turn (exact prefix for both workers); turn 1 is
                        // worker 1 emitting a padded tool call whose canonicalized re-render
                        // diverges in Append; later turns emit plain text.
                        let emitted = if decode_turn_idx == 1 {
                            &diverged_tool_tokens
                        } else {
                            &reply_tokens
                        };
                        let is_trunk_turn = decode_turn_idx == 0;
                        decode_turn_idx += 1;
                        for &tok in emitted {
                            let _ = incoming.events.blocking_send(GenerationEvent::Token(tok));
                        }
                        // Include EOS in the published terminal checkpoint (matching
                        // RequestScheduler::finish) so round-1's terminal endpoint diverges
                        // from the subsequent re-rendered prompt.
                        let mut full = incoming.prompt.tokens.clone();
                        full.extend_from_slice(emitted);
                        full.push(eos);
                        let (_, full_leaf) = publish_for_prompt(
                            &mut cache,
                            &mut next_page,
                            &mut next_snap,
                            &mut epoch,
                            &full,
                            effective_salt,
                        );
                        if is_trunk_turn {
                            trunk_leaf_id = full_leaf;
                        }
                        update_snapshot(&cache, trunk_leaf_id);
                        let _ = incoming.events.blocking_send(GenerationEvent::Token(eos));
                        let _ = incoming.events.blocking_send(GenerationEvent::Finished {
                            prompt_tokens: prompt_len,
                            generated_tokens: emitted.len() as u32 + 1,
                            reused_prompt_tokens: reused,
                            reason: "stop",
                            termination: crate::output::Termination::Eos,
                            stop_sequence: None,
                        });
                    }
                }
            }
        }
    });

    let channel = Endpoint::from_shared(format!("http://{addr}"))
        .unwrap()
        .connect()
        .await
        .unwrap();
    let mut client = ContinuationServiceClient::new(channel);

    let tool_def = ToolDefinition {
        name: "finish".into(),
        description: "Finish".into(),
        parameters_json: r#"{"type":"object","properties":{"summary":{"type":"string"}},"required":["summary"]}"#.into(),
        strict: false,
    };

    // 1. Create trunk continuation with a reserved-prefix cache_salt (verifying
    //    escape_raw_cache_salt parity between Prompt::derive_cache_salt and
    //    build_continuation_prefix_history) and complete one trunk turn so both
    //    worker branches fork directly from trunk's completed terminal checkpoint.
    let trunk_base = client
        .create_continuation(CreateContinuationRequest {
            messages: vec![
                ConversationMessage {
                    role: Role::System as i32,
                    parts: vec![MessagePart {
                        part: Some(message_part::Part::Text("system ".repeat(24))),
                    }],
                    phase: String::new(),
                },
                user_msg(&"trunk context ".repeat(16)),
            ],
            tools: vec![tool_def],
            core_parameters: HashMap::new(),
            cache_salt: "flare-raw-v1:evict-sess".into(),
            prefill: false,
            reasoning_effort: None,
        })
        .await
        .unwrap()
        .into_inner();
    let (tx0, rx0) = tokio::sync::mpsc::channel::<SessionClientEvent>(4);
    let out0 = async_stream::stream! {
        let mut rx = rx0;
        while let Some(ev) = rx.recv().await { yield ev; }
    };
    let mut stream0 = client.session(out0).await.unwrap().into_inner();
    tx0.send(SessionClientEvent {
        event: Some(session_client_event::Event::Start(StartTurn {
            parent_continuation_id: trunk_base.continuation_id.clone(),
            delta_messages: Vec::new(),
            tools: Vec::new(),
            tool_choice: None,
            parallel_tool_calls: false,
            answer_constraint: None,
            sampling: None,
            core_parameters: HashMap::new(),
            cache_salt: String::new(),
            continue_final_message: String::new(),
            max_output_tokens: Some(64),
            thinking_token_budget: None,
            require_exact_prefix: false,
            reasoning_effort: None,
            ephemeral_prefix_cache: false,
        })),
    })
    .await
    .unwrap();
    let mut trunk = None;
    while let Some(msg) = stream0.message().await.unwrap() {
        if let session_server_event::Event::Completed(done) = msg.event.unwrap() {
            trunk = done.continuation;
            break;
        }
    }
    let trunk = trunk.expect("trunk continuation");
    drop(tx0);
    drop(stream0);
    assert!(trunk.consumed_tokens >= 64);
    let trunk_checkpoint_count = cache_snapshot.lock().unwrap().0;
    assert!(trunk_checkpoint_count >= 2);

    // 2. Run an ephemeral worker turn + streaming Append off the trunk.
    let (tx1, rx1) = tokio::sync::mpsc::channel::<SessionClientEvent>(4);
    let out1 = async_stream::stream! {
        let mut rx = rx1;
        while let Some(ev) = rx.recv().await { yield ev; }
    };
    let mut stream1 = client.session(out1).await.unwrap().into_inner();
    tx1.send(SessionClientEvent {
        event: Some(session_client_event::Event::Start(StartTurn {
            parent_continuation_id: trunk.continuation_id.clone(),
            delta_messages: vec![user_msg(&"worker-1 step ".repeat(16))],
            tools: Vec::new(),
            tool_choice: None,
            parallel_tool_calls: false,
            answer_constraint: None,
            sampling: None,
            core_parameters: HashMap::new(),
            cache_salt: String::new(),
            continue_final_message: String::new(),
            max_output_tokens: Some(64),
            thinking_token_budget: None,
            require_exact_prefix: false,
            reasoning_effort: None,
            ephemeral_prefix_cache: true,
        })),
    })
    .await
    .unwrap();
    let mut w1_id = None;
    while let Some(msg) = stream1.message().await.unwrap() {
        if let session_server_event::Event::Completed(done) = msg.event.unwrap() {
            w1_id = done.continuation.map(|c| c.continuation_id);
            break;
        }
    }
    let w1_id = w1_id.expect("worker round 1 continuation");
    drop(tx1);
    drop(stream1);

    let (atx, arx) = tokio::sync::mpsc::channel::<AppendRequest>(8);
    let astream = async_stream::stream! {
        let mut rx = arx;
        while let Some(ev) = rx.recv().await { yield ev; }
    };
    atx.send(AppendRequest {
        payload: Some(append_request::Payload::Header(AppendHeader {
            parent_continuation_id: w1_id.clone(),
            role: Role::Tool as i32,
            tool_call_id: "c1".into(),
            tool_name: "shell".into(),
            is_error: false,
            tools: Vec::new(),
            core_parameters: HashMap::new(),
            cache_salt: String::new(),
            ephemeral_prefix_cache: true,
        })),
    })
    .await
    .unwrap();
    atx.send(AppendRequest {
        payload: Some(append_request::Payload::Chunk(AppendChunk {
            text: "chunk-one ".repeat(16),
            flush_prefill: true,
        })),
    })
    .await
    .unwrap();
    atx.send(AppendRequest {
        payload: Some(append_request::Payload::Chunk(AppendChunk {
            text: "chunk-two ".repeat(16),
            flush_prefill: true,
        })),
    })
    .await
    .unwrap();
    drop(atx);
    let w2_id = client
        .append(astream)
        .await
        .unwrap()
        .into_inner()
        .continuation
        .unwrap()
        .continuation_id;

    // Advancing W1 -> W2 deletes W1 with evict_prefix_cache=true stopping at W2, which
    // keeps W1's shared prefix intact for W2 while immediately evicting W1's diverged
    // EOS side-leaf so final worker teardown can collapse the entire branch back to trunk.
    let adv_del = client
        .delete_continuation(DeleteContinuationRequest {
            continuation_id: w1_id,
            evict_prefix_cache: true,
            evict_stop_continuation_id: w2_id.clone(),
        })
        .await
        .unwrap()
        .into_inner();
    assert!(adv_del.deleted);
    assert!(
        adv_del.evicted_checkpoints >= 1,
        "diverged round-1 EOS side-leaf must evict on W1->W2 advance"
    );
    let before_sibling_count = cache_snapshot.lock().unwrap().0;

    // 3. Create a sibling branch off the trunk so we verify siblings stay intact.
    let (tx_sib, rx_sib) = tokio::sync::mpsc::channel::<SessionClientEvent>(4);
    let out_sib = async_stream::stream! {
        let mut rx = rx_sib;
        while let Some(ev) = rx.recv().await { yield ev; }
    };
    let mut stream_sib = client.session(out_sib).await.unwrap().into_inner();
    tx_sib
        .send(SessionClientEvent {
            event: Some(session_client_event::Event::Start(StartTurn {
                parent_continuation_id: trunk.continuation_id.clone(),
                delta_messages: vec![user_msg(&"sibling-2 step ".repeat(16))],
                tools: Vec::new(),
                tool_choice: None,
                parallel_tool_calls: false,
                answer_constraint: None,
                sampling: None,
                core_parameters: HashMap::new(),
                cache_salt: String::new(),
                continue_final_message: String::new(),
                max_output_tokens: Some(64),
                thinking_token_budget: None,
                require_exact_prefix: false,
                reasoning_effort: None,
                ephemeral_prefix_cache: true,
            })),
        })
        .await
        .unwrap();
    let mut sib_id = None;
    while let Some(msg) = stream_sib.message().await.unwrap() {
        if let session_server_event::Event::Completed(done) = msg.event.unwrap() {
            sib_id = done.continuation.map(|c| c.continuation_id);
            break;
        }
    }
    let sib_id = sib_id.expect("sibling continuation");
    drop(tx_sib);
    drop(stream_sib);
    let (after_sibling_count, trunk_only_child_before_delete) = *cache_snapshot.lock().unwrap();
    let sibling_only_checkpoints = after_sibling_count - before_sibling_count;
    assert!(sibling_only_checkpoints >= 2);
    assert_eq!(
        trunk_only_child_before_delete, None,
        "trunk must have 2 children (worker + sibling) before worker teardown"
    );

    // 4. Delete worker 1's leaf with evict_prefix_cache=true stopping at trunk:
    //    must evict worker 1's entire subtree (including Append side-leaves) while
    //    leaving trunk and sibling intact and restoring trunk.only_child.
    let fin_del = client
        .delete_continuation(DeleteContinuationRequest {
            continuation_id: w2_id,
            evict_prefix_cache: true,
            evict_stop_continuation_id: trunk.continuation_id.clone(),
        })
        .await
        .unwrap()
        .into_inner();
    assert!(fin_del.deleted);
    assert!(
        fin_del.evicted_checkpoints >= 3,
        "expected worker prompt, reply, and Append checkpoints to evict; got {}",
        fin_del.evicted_checkpoints
    );
    assert!(fin_del.evicted_pages > 0);
    let (after_worker_evict_count, trunk_only_child_after_delete) = *cache_snapshot.lock().unwrap();
    assert_eq!(
        after_worker_evict_count,
        trunk_checkpoint_count + sibling_only_checkpoints,
        "worker branch teardown must leave only trunk + sibling checkpoints"
    );
    assert!(
        trunk_only_child_after_delete.is_some(),
        "worker branch teardown must restore trunk.only_child to sibling root"
    );

    // 5a. Probe a turn off the sibling continuation to verify sibling's checkpoints
    //     above trunk survived worker 1's eviction, then evict the probe up to sibling.
    let (tx_probe, rx_probe) = tokio::sync::mpsc::channel::<SessionClientEvent>(4);
    let out_probe = async_stream::stream! {
        let mut rx = rx_probe;
        while let Some(ev) = rx.recv().await { yield ev; }
    };
    let mut stream_probe = client.session(out_probe).await.unwrap().into_inner();
    tx_probe
        .send(SessionClientEvent {
            event: Some(session_client_event::Event::Start(StartTurn {
                parent_continuation_id: sib_id.clone(),
                delta_messages: vec![user_msg(&"sibling-probe ".repeat(16))],
                tools: Vec::new(),
                tool_choice: None,
                parallel_tool_calls: false,
                answer_constraint: None,
                sampling: None,
                core_parameters: HashMap::new(),
                cache_salt: String::new(),
                continue_final_message: String::new(),
                max_output_tokens: Some(64),
                thinking_token_budget: None,
                require_exact_prefix: false,
                reasoning_effort: None,
                ephemeral_prefix_cache: true,
            })),
        })
        .await
        .unwrap();
    let mut probe_reused = 0u64;
    let mut probe_id = None;
    while let Some(msg) = stream_probe.message().await.unwrap() {
        match msg.event.unwrap() {
            session_server_event::Event::Started(started) => probe_reused = started.reused_tokens,
            session_server_event::Event::Completed(done) => {
                probe_id = done.continuation.map(|c| c.continuation_id);
                break;
            }
            session_server_event::Event::Error(err) => {
                panic!("sibling probe failed unexpectedly: {err:?}")
            }
            _ => {}
        }
    }
    assert!(
        probe_reused > trunk.consumed_tokens,
        "sibling prefix ({probe_reused}) must remain cached above trunk ({})",
        trunk.consumed_tokens
    );
    drop(tx_probe);
    drop(stream_probe);
    let probe_del = client
        .delete_continuation(DeleteContinuationRequest {
            continuation_id: probe_id.expect("probe continuation"),
            evict_prefix_cache: true,
            evict_stop_continuation_id: sib_id.clone(),
        })
        .await
        .unwrap()
        .into_inner();
    assert!(probe_del.deleted);
    assert!(probe_del.evicted_checkpoints >= 1);

    // 5b. Run a failed ephemeral turn (TOOL_CHOICE_REQUIRED unsatisfied) off sibling:
    //     BranchAbortCleanup must automatically evict its newly published checkpoints.
    let evictions_before_abort = captured_evictions.lock().unwrap().len();
    let (tx_fail, rx_fail) = tokio::sync::mpsc::channel::<SessionClientEvent>(4);
    let out_fail = async_stream::stream! {
        let mut rx = rx_fail;
        while let Some(ev) = rx.recv().await { yield ev; }
    };
    let mut stream_fail = client.session(out_fail).await.unwrap().into_inner();
    tx_fail
        .send(SessionClientEvent {
            event: Some(session_client_event::Event::Start(StartTurn {
                parent_continuation_id: sib_id.clone(),
                delta_messages: vec![user_msg(&"abort-round ".repeat(16))],
                tools: Vec::new(),
                tool_choice: Some(ToolChoice {
                    mode: ToolChoiceMode::ToolChoiceRequired as i32,
                    named_tool: String::new(),
                    allowed_tools: Vec::new(),
                    require_tool_call: false,
                }),
                parallel_tool_calls: false,
                answer_constraint: None,
                sampling: None,
                core_parameters: HashMap::new(),
                cache_salt: String::new(),
                continue_final_message: String::new(),
                max_output_tokens: Some(64),
                thinking_token_budget: None,
                require_exact_prefix: false,
                reasoning_effort: None,
                ephemeral_prefix_cache: true,
            })),
        })
        .await
        .unwrap();
    let mut saw_started = false;
    let mut fail_error = None;
    while let Some(msg) = stream_fail.message().await.unwrap() {
        match msg.event.unwrap() {
            session_server_event::Event::Started(_) => {
                saw_started = true;
            }
            session_server_event::Event::Error(err) => {
                fail_error = Some(err);
                break;
            }
            _ => {}
        }
    }
    let fail_error = fail_error.expect("unsatisfied TOOL_CHOICE_REQUIRED must error");
    assert!(
        saw_started,
        "expected Started before post-generation TOOL_CHOICE_REQUIRED error, got early error: {fail_error:?}"
    );
    drop(tx_fail);
    drop(stream_fail);

    // Wait briefly for the detached BranchAbortCleanup eviction to execute on the worker thread.
    let mut saw_abort_eviction = false;
    for _ in 0..40 {
        if captured_evictions.lock().unwrap().len() > evictions_before_abort {
            saw_abort_eviction = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(15)).await;
    }
    assert!(
        saw_abort_eviction,
        "aborted ephemeral turn must trigger BranchAbortCleanup eviction"
    );
    assert!(
        captured_evictions
            .lock()
            .unwrap()
            .last()
            .is_some_and(|&(evicted, _, _)| evicted >= 1),
        "aborted ephemeral turn must evict its newly published checkpoints"
    );

    // 6. Fail-safe: missing evict_stop_continuation_id deletes the record without evicting VRAM.
    let missing_stop = client
        .delete_continuation(DeleteContinuationRequest {
            continuation_id: sib_id,
            evict_prefix_cache: true,
            evict_stop_continuation_id: "cont-missing-stop".into(),
        })
        .await
        .unwrap()
        .into_inner();
    assert!(missing_stop.deleted);
    assert_eq!(missing_stop.evicted_checkpoints, 0);

    // Verify trunk used Default policy while ephemeral turns/Appends used GpuOnly.
    let policies = captured_policies.lock().unwrap();
    assert_eq!(policies[0], crate::cache::PrefixCacheWritePolicy::Default);
    assert!(
        policies[1..]
            .iter()
            .all(|&p| p == crate::cache::PrefixCacheWritePolicy::GpuOnly),
        "ephemeral worker turns and appends must use GpuOnly policy: {policies:?}"
    );
    drop(policies);

    drop(client);
    worker_stop.store(true, Ordering::Release);
    server_task.abort();
    let _ = server_task.await;
    worker_thread.join().unwrap();
}

#[tokio::test]
async fn grpc_ephemeral_abort_evicts_generated_tokens_and_diverged_first_append() {
    let fixture = grpc_tool_fixture();
    let identity = fixture.config.identity;
    let eos = fixture.config.eos_token_ids[0];
    let (addr, frontend, rx, admin_rx, server_task) =
        spawn_grpc_http_server_with_admin(fixture, None, vec!["evict-abort-test".into()], true, None)
            .await;

    // A long generated reply (> 64 tokens) with whitespace inside a tool-call tag so:
    // 1. Mid-turn abort after generation publishes a checkpoint strictly deeper than prompt_tokens.
    // 2. When a completed turn's assistant message is re-rendered by a subsequent Append,
    //    GRPC_TOOL_TEMPLATE strips the extra whitespace and diverges strictly before parent_total.
    let padded_tool_reply = format!(
        "<tool_call>\n<function=finish>\n<parameter=summary>{}</parameter>\n</function>\n</tool_call>",
        "diverged summary ".repeat(12)
    );
    let padded_tool_tokens = frontend.encode(&padded_tool_reply, false).unwrap();
    assert!(padded_tool_tokens.len() > 96);
    let long_gen_tokens = frontend.encode(&"generated chunk ".repeat(12), false).unwrap();
    assert!(long_gen_tokens.len() > 96);

    let cache_count = Arc::new(AtomicUsize::new(0));
    let worker_cache_count = Arc::clone(&cache_count);
    let captured_evictions = Arc::new(Mutex::new(Vec::<(usize, u64, usize)>::new()));
    let worker_evictions = Arc::clone(&captured_evictions);
    let worker_stop = Arc::new(AtomicBool::new(false));
    let worker_stop_bg = Arc::clone(&worker_stop);

    // Scripted worker behavior per incoming request:
    // 0: trunk CreateContinuation(prefill=true) -> succeed
    // 1: ephemeral StartTurn -> publish prompt + prompt+long_gen_tokens (simulating
    //    preemption/park or near-finish checkpoint publication), emit all tokens + Error
    // 2: ephemeral StartTurn -> publish prompt + prompt+long_gen_tokens, buffer all tokens
    //    without Finished/Error, and wait for client CancelTurn to abort run_session_turn
    //    while generated tokens are still buffered in generation.events
    // 3: normal StartTurn (parent for Append test) -> emit padded_tool_tokens + EOS + Finished
    // 4: ephemeral Append (first prefill, diverging before parent_total) -> publish prompt
    //    checkpoints in (shared, parent_total] then fail with GenerationEvent::Error
    let worker_thread = std::thread::spawn(move || {
        let mut cache = crate::cache::PrefixCheckpointCache::new(identity, 128, 128, 64).unwrap();
        let mut next_page = 0u32;
        let mut next_snap = 1u32;
        let mut epoch = 1u64;
        let mut request_idx = 0usize;

        let publish_for_prompt = |cache: &mut crate::cache::PrefixCheckpointCache,
                                  next_page: &mut u32,
                                  next_snap: &mut u32,
                                  epoch: &mut u64,
                                  tokens: &[u32],
                                  salt: Option<&str>| {
            let mut history = crate::cache::PrefixHistory::with_core_parameters_and_salt(
                identity,
                std::iter::empty::<(&str, f32)>(),
                salt,
            );
            history.append(tokens, &[]).unwrap();
            let initial_lookup = cache.lookup(&history).unwrap();
            let consumed = tokens.len() as u64;
            let mut parent = initial_lookup.checkpoint;
            let mut parent_tokens = initial_lookup.consumed_tokens;
            let mut boundary = ((parent_tokens / 64) + 1) * 64;
            while boundary <= consumed {
                let tail_pages = vec![crate::cache::PageId(*next_page)];
                *next_page += 1;
                let snap = crate::cache::SnapshotId(*next_snap);
                *next_snap += 1;
                *epoch += 1;
                let res = cache
                    .publish_with_retention(
                        &history,
                        &crate::cache::Publication {
                            parent,
                            consumed_tokens: boundary,
                            tail_pages,
                            snapshot: crate::cache::StateSnapshot {
                                id: snap,
                                consumed_tokens: boundary,
                            },
                            ready_after: crate::cache::Fence(0),
                        },
                        crate::cache::RetentionRole::Anchor,
                        *epoch,
                    )
                    .unwrap();
                parent = Some(res.id());
                parent_tokens = boundary;
                boundary += 64;
            }
            if consumed > parent_tokens {
                let snap = crate::cache::SnapshotId(*next_snap);
                *next_snap += 1;
                *epoch += 1;
                let _ = cache
                    .publish_with_retention(
                        &history,
                        &crate::cache::Publication {
                            parent,
                            consumed_tokens: consumed,
                            tail_pages: Vec::new(),
                            snapshot: crate::cache::StateSnapshot {
                                id: snap,
                                consumed_tokens: consumed,
                            },
                            ready_after: crate::cache::Fence(0),
                        },
                        crate::cache::RetentionRole::Endpoint,
                        *epoch,
                    )
                    .unwrap();
            }
            initial_lookup.consumed_tokens
        };

        let update_count = |cache: &crate::cache::PrefixCheckpointCache| {
            let stats = cache.stats();
            worker_cache_count.store(
                stats.published_checkpoints + stats.pending_checkpoints,
                Ordering::Release,
            );
        };

        let mut held_incoming = Vec::new();
        while !worker_stop_bg.load(Ordering::Acquire) {
            held_incoming.retain(|inc: &super::Incoming| !inc.cancelled.load(Ordering::Acquire));
            while let Ok(cmd) = admin_rx.try_recv() {
                if let AdminCommand::EvictPrefixBranch {
                    histories,
                    retain_up_to_tokens,
                    reply,
                } = cmd
                {
                    let report = cache
                        .evict_branch(&histories, retain_up_to_tokens)
                        .map(|ev| {
                            let _ = cache.advance_completed(crate::cache::Fence(0));
                            let stats = cache.stats();
                            crate::execution::CacheEvictionReport {
                                evicted_checkpoints: ev.retired.len(),
                                evicted_pages: ev.pages_scheduled,
                                evicted_snapshots: ev.snapshots_scheduled,
                                remaining_checkpoints: stats.published_checkpoints
                                    + stats.pending_checkpoints,
                            }
                        });
                    update_count(&cache);
                    if let Ok(ref rep) = report {
                        worker_evictions.lock().unwrap().push((
                            rep.evicted_checkpoints,
                            retain_up_to_tokens,
                            rep.remaining_checkpoints,
                        ));
                    }
                    if let Some(reply) = reply {
                        let _ = reply.send(report);
                    }
                }
            }
            if let Ok(WorkerMessage::Text(group)) = rx.recv_timeout(Duration::from_millis(10)) {
                for incoming in group {
                    let idx = request_idx;
                    request_idx += 1;
                    let effective_salt = incoming
                        .derived_cache_salt
                        .as_deref()
                        .or_else(|| incoming.prompt.cache_salt());
                    let prompt_len = incoming.prompt.tokens.len();
                    let reused = publish_for_prompt(
                        &mut cache,
                        &mut next_page,
                        &mut next_snap,
                        &mut epoch,
                        &incoming.prompt.tokens,
                        effective_salt,
                    );
                    if idx != 2
                        && let Some(adm) = incoming.admission.lock().unwrap().take()
                    {
                        let _ = adm.send(Ok(()));
                    }
                    match idx {
                        0 => {
                            update_count(&cache);
                            let _ = incoming.events.blocking_send(GenerationEvent::Finished {
                                prompt_tokens: prompt_len,
                                generated_tokens: 0,
                                reused_prompt_tokens: reused,
                                reason: "stop",
                                termination: crate::output::Termination::Eos,
                                stop_sequence: None,
                            });
                        }
                        1 => {
                            // Publish a checkpoint strictly deeper than prompt_tokens (prompt +
                            // long_gen_tokens), enqueue tokens and then an Error before Finished.
                            if let Some(ft) = incoming.first_token.take() {
                                let _ = ft.send(Ok(reused));
                            }
                            let mut full = incoming.prompt.tokens.clone();
                            full.extend_from_slice(&long_gen_tokens);
                            publish_for_prompt(
                                &mut cache,
                                &mut next_page,
                                &mut next_snap,
                                &mut epoch,
                                &full,
                                effective_salt,
                            );
                            update_count(&cache);
                            for &tok in &long_gen_tokens {
                                let _ = incoming.events.blocking_send(GenerationEvent::Token(tok));
                            }
                            let _ = incoming.events.blocking_send(GenerationEvent::Error(
                                crate::Error::Execution(crate::ExecutionError::Device { code: 1 }),
                            ));
                        }
                        2 => {
                            // Publish prompt + long_gen_tokens and buffer all tokens in
                            // incoming.events BEFORE releasing admission so the client's
                            // CancelTurn after Started cannot outrun token buffering, and keep
                            // incoming alive until cancelled so EOF does not pre-empt CancelTurn.
                            let mut full = incoming.prompt.tokens.clone();
                            full.extend_from_slice(&long_gen_tokens);
                            publish_for_prompt(
                                &mut cache,
                                &mut next_page,
                                &mut next_snap,
                                &mut epoch,
                                &full,
                                effective_salt,
                            );
                            update_count(&cache);
                            for &tok in &long_gen_tokens {
                                incoming
                                    .events
                                    .try_send(GenerationEvent::Token(tok))
                                    .expect("event buffer capacity must hold long_gen_tokens");
                            }
                            if let Some(ft) = incoming.first_token.take() {
                                let _ = ft.send(Ok(reused));
                            }
                            if let Some(adm) = incoming.admission.lock().unwrap().take() {
                                let _ = adm.send(Ok(()));
                            }
                            held_incoming.push(incoming);
                        }
                        3 => {
                            if let Some(ft) = incoming.first_token.take() {
                                let _ = ft.send(Ok(reused));
                            }
                            for &tok in &padded_tool_tokens {
                                let _ = incoming.events.blocking_send(GenerationEvent::Token(tok));
                            }
                            let mut full = incoming.prompt.tokens.clone();
                            full.extend_from_slice(&padded_tool_tokens);
                            full.push(eos);
                            publish_for_prompt(
                                &mut cache,
                                &mut next_page,
                                &mut next_snap,
                                &mut epoch,
                                &full,
                                effective_salt,
                            );
                            update_count(&cache);
                            let _ = incoming.events.blocking_send(GenerationEvent::Token(eos));
                            let _ = incoming.events.blocking_send(GenerationEvent::Finished {
                                prompt_tokens: prompt_len,
                                generated_tokens: padded_tool_tokens.len() as u32 + 1,
                                reused_prompt_tokens: reused,
                                reason: "stop",
                                termination: crate::output::Termination::Eos,
                                stop_sequence: None,
                            });
                        }
                        4 => {
                            // First ephemeral Append prefill fails after publishing checkpoints
                            // in (shared, parent_total].
                            update_count(&cache);
                            let _ = incoming.events.blocking_send(GenerationEvent::Error(
                                crate::Error::Execution(crate::ExecutionError::Device { code: 2 }),
                            ));
                        }
                        _ => unreachable!("unexpected request index {idx}"),
                    }
                }
            }
        }
    });

    let channel = Endpoint::from_shared(format!("http://{addr}"))
        .unwrap()
        .connect()
        .await
        .unwrap();
    let mut client = ContinuationServiceClient::new(channel);
    let tool_def = ToolDefinition {
        name: "finish".into(),
        description: "Finish".into(),
        parameters_json:
            r#"{"type":"object","properties":{"summary":{"type":"string"}},"required":["summary"]}"#
                .into(),
        strict: false,
    };

    // 0. Create trunk continuation.
    let trunk = client
        .create_continuation(CreateContinuationRequest {
            messages: vec![
                ConversationMessage {
                    role: Role::System as i32,
                    parts: vec![MessagePart {
                        part: Some(message_part::Part::Text("system ".repeat(24))),
                    }],
                    phase: String::new(),
                },
                user_msg(&"trunk prompt ".repeat(16)),
            ],
            tools: vec![tool_def],
            core_parameters: HashMap::new(),
            cache_salt: "abort-sess".into(),
            prefill: true,
            reasoning_effort: None,
        })
        .await
        .unwrap()
        .into_inner();
    let trunk_count = cache_count.load(Ordering::Acquire);
    assert!(trunk_count >= 2);

    // 1. Mid-turn abort/error after generated-token checkpoint publication: BranchAbortCleanup
    //    must include generated_tokens and evict both generated and prompt checkpoints back to trunk.
    let (tx1, rx1) = tokio::sync::mpsc::channel::<SessionClientEvent>(4);
    let out1 = async_stream::stream! {
        let mut rx = rx1;
        while let Some(ev) = rx.recv().await { yield ev; }
    };
    let mut stream1 = client.session(out1).await.unwrap().into_inner();
    tx1.send(SessionClientEvent {
        event: Some(session_client_event::Event::Start(StartTurn {
            parent_continuation_id: trunk.continuation_id.clone(),
            delta_messages: vec![user_msg(&"abort-with-gen ".repeat(16))],
            tools: Vec::new(),
            tool_choice: None,
            parallel_tool_calls: false,
            answer_constraint: None,
            sampling: None,
            core_parameters: HashMap::new(),
            cache_salt: String::new(),
            continue_final_message: String::new(),
            max_output_tokens: Some(256),
            thinking_token_budget: None,
            require_exact_prefix: false,
            reasoning_effort: None,
            ephemeral_prefix_cache: true,
        })),
    })
    .await
    .unwrap();
    let mut saw_error = false;
    while let Some(msg) = stream1.message().await.unwrap() {
        if matches!(msg.event.unwrap(), session_server_event::Event::Error(_)) {
            saw_error = true;
            break;
        }
    }
    assert!(saw_error, "expected simulated mid-turn GenerationEvent::Error");
    drop(tx1);
    drop(stream1);

    for _ in 0..40 {
        if !captured_evictions.lock().unwrap().is_empty() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(15)).await;
    }
    let first_eviction = captured_evictions
        .lock()
        .unwrap()
        .first()
        .copied()
        .expect("mid-turn abort must trigger BranchAbortCleanup eviction");
    assert!(
        first_eviction.0 >= 2,
        "mid-turn abort must evict generated-token and prompt checkpoints; got {first_eviction:?}"
    );
    assert_eq!(
        first_eviction.2, trunk_count,
        "mid-turn abort must leave zero stranded checkpoints above trunk"
    );

    // 1b. Client CancelTurn right after Started while generated tokens remain buffered in
    //     generation.events: GenerationAbortGuard::drop must drain try_recv() and evict
    //     generated-token and prompt checkpoints back to trunk.
    let evictions_before_cancel = captured_evictions.lock().unwrap().len();
    let (tx1b, rx1b) = tokio::sync::mpsc::channel::<SessionClientEvent>(4);
    let out1b = async_stream::stream! {
        let mut rx = rx1b;
        while let Some(ev) = rx.recv().await { yield ev; }
    };
    let mut stream1b = client.session(out1b).await.unwrap().into_inner();
    tx1b.send(SessionClientEvent {
        event: Some(session_client_event::Event::Start(StartTurn {
            parent_continuation_id: trunk.continuation_id.clone(),
            delta_messages: vec![user_msg(&"cancel-with-buffered-gen ".repeat(16))],
            tools: Vec::new(),
            tool_choice: None,
            parallel_tool_calls: false,
            answer_constraint: None,
            sampling: None,
            core_parameters: HashMap::new(),
            cache_salt: String::new(),
            continue_final_message: String::new(),
            max_output_tokens: Some(256),
            thinking_token_budget: None,
            require_exact_prefix: false,
            reasoning_effort: None,
            ephemeral_prefix_cache: true,
        })),
    })
    .await
    .unwrap();
    while let Some(msg) = stream1b.message().await.unwrap() {
        if matches!(msg.event.unwrap(), session_server_event::Event::Started(_)) {
            let _ = tx1b
                .send(SessionClientEvent {
                    event: Some(session_client_event::Event::Cancel(CancelTurn {})),
                })
                .await;
            break;
        }
    }
    drop(tx1b);
    drop(stream1b);

    for _ in 0..40 {
        if captured_evictions.lock().unwrap().len() > evictions_before_cancel {
            break;
        }
        tokio::time::sleep(Duration::from_millis(15)).await;
    }
    let cancel_eviction = captured_evictions
        .lock()
        .unwrap()
        .last()
        .copied()
        .expect("mid-turn CancelTurn must trigger BranchAbortCleanup eviction");
    assert!(
        cancel_eviction.0 >= 2,
        "mid-turn CancelTurn must evict buffered-token and prompt checkpoints; got {cancel_eviction:?}"
    );
    assert_eq!(
        cancel_eviction.2, trunk_count,
        "mid-turn CancelTurn must leave zero stranded checkpoints above trunk"
    );

    // 2. Create a parent continuation whose generated tool call contains whitespace that
    //    re-renders shorter in Append, making shared < parent_total.
    let (tx2, rx2) = tokio::sync::mpsc::channel::<SessionClientEvent>(4);
    let out2 = async_stream::stream! {
        let mut rx = rx2;
        while let Some(ev) = rx.recv().await { yield ev; }
    };
    let mut stream2 = client.session(out2).await.unwrap().into_inner();
    tx2.send(SessionClientEvent {
        event: Some(session_client_event::Event::Start(StartTurn {
            parent_continuation_id: trunk.continuation_id.clone(),
            delta_messages: vec![user_msg(&"parent-for-append ".repeat(16))],
            tools: Vec::new(),
            tool_choice: None,
            parallel_tool_calls: false,
            answer_constraint: None,
            sampling: None,
            core_parameters: HashMap::new(),
            cache_salt: String::new(),
            continue_final_message: String::new(),
            max_output_tokens: Some(256),
            thinking_token_budget: None,
            require_exact_prefix: false,
            reasoning_effort: None,
            ephemeral_prefix_cache: true,
        })),
    })
    .await
    .unwrap();
    let mut parent_turn = None;
    while let Some(msg) = stream2.message().await.unwrap() {
        if let session_server_event::Event::Completed(done) = msg.event.unwrap() {
            parent_turn = done.continuation;
            break;
        }
    }
    let parent_turn = parent_turn.expect("parent turn continuation");
    drop(tx2);
    drop(stream2);
    let pre_append_count = cache_count.load(Ordering::Acquire);
    let evictions_before_append = captured_evictions.lock().unwrap().len();

    // 3. First-prefill ephemeral Append that diverges from parent before parent_total and errors:
    //    abort_cleanup must already have narrowed retain_up_to_tokens to shared BEFORE prefill_anchor,
    //    so checkpoints published in (shared, parent_total] are evicted.
    let (atx, arx) = tokio::sync::mpsc::channel::<AppendRequest>(4);
    let astream = async_stream::stream! {
        let mut rx = arx;
        while let Some(ev) = rx.recv().await { yield ev; }
    };
    atx.send(AppendRequest {
        payload: Some(append_request::Payload::Header(AppendHeader {
            parent_continuation_id: parent_turn.continuation_id.clone(),
            role: Role::Tool as i32,
            tool_call_id: "c1".into(),
            tool_name: "finish".into(),
            is_error: false,
            tools: Vec::new(),
            core_parameters: HashMap::new(),
            cache_salt: String::new(),
            ephemeral_prefix_cache: true,
        })),
    })
    .await
    .unwrap();
    atx.send(AppendRequest {
        payload: Some(append_request::Payload::Chunk(AppendChunk {
            text: "ok".into(),
            flush_prefill: true,
        })),
    })
    .await
    .unwrap();
    drop(atx);
    let append_err = client.append(astream).await;
    assert!(append_err.is_err(), "simulated first-prefill append error must fail");

    for _ in 0..40 {
        if captured_evictions.lock().unwrap().len() > evictions_before_append {
            break;
        }
        tokio::time::sleep(Duration::from_millis(15)).await;
    }
    let append_eviction = captured_evictions
        .lock()
        .unwrap()
        .last()
        .copied()
        .expect("aborted first-prefill Append must trigger BranchAbortCleanup");
    assert!(
        append_eviction.1 < parent_turn.consumed_tokens,
        "first-prefill Append abort must narrow retain_up_to_tokens ({}) below parent_total ({})",
        append_eviction.1,
        parent_turn.consumed_tokens
    );
    assert!(
        append_eviction.0 >= 1,
        "first-prefill Append abort must evict checkpoints published in (shared, parent_total]: {append_eviction:?}"
    );
    assert_eq!(
        append_eviction.2, pre_append_count,
        "first-prefill Append abort must leave zero stranded checkpoints above parent"
    );

    drop(client);
    worker_stop.store(true, Ordering::Release);
    server_task.abort();
    let _ = server_task.await;
    worker_thread.join().unwrap();
}

#[tokio::test]
async fn grpc_create_continuation_prefill_and_session_enforce_overlay_binding_and_pin_lease() {
    use crate::execution::{BufferDescriptor, Dtype};
    use crate::model::contract::{CoreParameter, CoreParameterRange};
    use crate::server::overlays::{OverlayGeometry, OverlayManager, StartupLoraOverlay};
    use std::sync::atomic::AtomicBool;

    let mut fixture = grpc_tool_fixture();
    let vocabulary = fixture.frontend.tokenizer().get_vocab_size(true);
    fixture.config.contract.vocabulary = vocabulary;
    fixture.config.contract.input_vocabulary = vocabulary;
    fixture.config.sampling_defaults.top_k = -1;
    fixture.config.contract.core_parameters = vec![
        CoreParameter {
            name: "lora_slot".into(),
            default_value: -1.0,
            range: Some(CoreParameterRange { min: -1.0, max: 1.0 }),
        },
        CoreParameter {
            name: "lora_scale".into(),
            default_value: 0.0,
            range: Some(CoreParameterRange { min: -4.0, max: 4.0 }),
        },
    ];
    let delimiters = crate::model::reasoning_delimiter_tokens(
        &fixture.frontend,
        &fixture.config.contract.frontend,
    )
    .unwrap();
    let grammar = crate::grammar::GrammarCompiler::new(
        fixture.frontend.tokenizer(),
        vocabulary,
        &fixture.config.eos_token_ids,
        &delimiters,
    )
    .unwrap();
    let (sender, receiver) = mpsc::sync_channel::<WorkerMessage>(16);
    let (admin_tx, _admin_rx) = mpsc::sync_channel(4);
    let model = Arc::new(ModelRuntime {
        sender,
        admin_tx,
        stop: Arc::new(AtomicBool::new(false)),
        healthy: Arc::new(AtomicBool::new(true)),
        sleep_controller: Arc::new(Mutex::new(None)),
        sleep_state: Arc::new(Mutex::new(crate::execution::SleepStatus::default())),
        sleep_transitioning: Arc::new(AtomicBool::new(false)),
        active_vips: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        config: Arc::new(fixture.config),
        diffusion_catalog: None,
        event_capacity: 256,
        capacity: Arc::new(tokio::sync::Semaphore::new(8)),
        thread: Mutex::new(None),
        shutdown: Mutex::new(Some(Shutdown {
            drained: true,
            error: None,
        })),
        finished: Arc::new((Mutex::new(true), Condvar::new())),
        metrics: fixture.metrics,
        input_store: None,
        has_grammar_delivery: false,
        manifest_buffers: Arc::new(Vec::new()),
        world_size: 1,
        max_resume_batch: 0,
        has_scored_prefill: false,
        tap_hub: crate::server::observatory::TapHub::new(),
        engram_overlays: Vec::new(),
        engram_tables: Vec::new(),
        lora_span_decode_skip: true,
    });
    let manifest = crate::model::testing::manifest(model.config());
    let capabilities = Arc::new(
        crate::model::CoreCapabilities::from_contract(&model.config().contract, &manifest).unwrap(),
    );
    let frontend = Arc::new(fixture.frontend);
    let continuations = Arc::new(ContinuationStore::default());
    let response_model = crate::server::models::response_name(model.config(), &[]).to_owned();
    let aliases = crate::server::models::ModelAliases::empty_for_test(
        model.config(),
        capabilities.clone(),
        &[],
    );

    // Export minimal 2-slot, 2-layer, max_rank=4 LoRA geometry on rank 0.
    let make_buf = |name: &str, dtype: Dtype, shape: Vec<usize>, address: usize| {
        let elems: usize = shape.iter().product();
        let mut strides = vec![1usize; shape.len()];
        for i in (0..shape.len().saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * shape[i + 1];
        }
        BufferDescriptor {
            name: name.to_owned(),
            address,
            nbytes: elems * dtype.size(),
            dtype,
            shape,
            strides,
        }
    };
    let overlay_bufs = vec![
        make_buf("lora_global_active", Dtype::Int32, vec![1], 0x10_0000),
        make_buf("lora_active_mask", Dtype::Int32, vec![2, 2, 8], 0x10_1000),
        make_buf("lora_slot_peft_scale", Dtype::Float32, vec![2, 2, 8], 0x10_2000),
        make_buf("lora_wq_a_a", Dtype::Bfloat16, vec![2, 2, 16, 4], 0x10_3000),
        make_buf("lora_wq_a_b", Dtype::Bfloat16, vec![2, 2, 4, 8], 0x10_4000),
    ];
    let geometry = OverlayGeometry::discover(&overlay_bufs, 1, vocabulary).unwrap();
    let overlays = Arc::new(OverlayManager::new(geometry, None, || Ok(None)).unwrap());

    let state = Arc::new(crate::server::HttpState {
        first_response: Arc::new(crate::server::latency::FirstResponseSamples::default()),
        log_to_stderr: false,
        runtime: crate::server::ServingRuntime::Text {
            model: model.clone(),
            grammar: Some(Arc::new(grammar)),
        },
        capabilities,
        frontend: frontend.clone(),
        images: None,
        frontend_slots: Arc::new(tokio::sync::Semaphore::new(2)),
        ingress_slots: Arc::new(tokio::sync::Semaphore::new(8)),
        control_slots: Arc::new(tokio::sync::Semaphore::new(16)),
        telemetry_slots: Arc::new(tokio::sync::Semaphore::new(16)),
        websockets: Arc::default(),
        max_body_bytes: 1024 * 1024,
        frontend_capacity: 2,
        ingress_capacity: 8,
        run: crate::server::run_id(),
        ids: Default::default(),
        api_key: None,
        allowed_origins: Vec::new(),
        admin_api_key: None,
        allow_unauthenticated_admin: false,
        owner_header: None,
        enable_grpc_continuations: true,
        videos: None,
        voice_store: None,
        responses: Arc::new(crate::server::responses::ResponseStore::default()),
        continuations,
        served_names: Vec::new(),
        thinking_token_budget: None,
        thinking_loop_guard: crate::server::ThinkingLoopGuardMode::GreedyClose,
        alias_thinking_loop_guards: std::collections::BTreeMap::new(),
        context_hint: String::new(),
        capacity_hint: String::new(),
        response_model,
        aliases: aliases.clone(),
        overlays: overlays.clone(),
        observatory: crate::server::observatory::ObservatoryState::empty(),
        started: std::time::Instant::now(),
        generated: Mutex::new(std::collections::VecDeque::new()),
        accepting: Mutex::new(true),
        sleep_paused_admission: AtomicBool::new(false),
        sleep_on_idle: None,
        sleep_on_idle_level: crate::execution::IdleSleepLevel::Level1,
        wake_on_request: false,
        last_activity_ms: std::sync::atomic::AtomicU64::new(0),
        shutdown_tx: tokio::sync::watch::channel(false).0,
        admin_lock: Arc::new(tokio::sync::Mutex::new(())),
        in_flight_wake: Mutex::new(None),
        chat_prefixes: Mutex::new(crate::server::http::ChatPrefixCache::default()),
        traces: Arc::new(crate::server::traces::TraceStore::default()),
        streams: Arc::new(crate::stream::StreamManager::default()),
        qos: None,
    });

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = router(state.clone(), &[], 1024 * 1024);
    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let captured_digests = Arc::new(Mutex::new(Vec::<crate::cache::OverlayDigest>::new()));
    let captured_active_during_work = Arc::new(Mutex::new(Vec::<u64>::new()));
    let captured_loop_guards = Arc::new(Mutex::new(Vec::<crate::server::ThinkingLoopGuardMode>::new()));
    let worker_stop = Arc::new(AtomicBool::new(false));
    let digests_clone = captured_digests.clone();
    let active_clone = captured_active_during_work.clone();
    let loop_guards_clone = captured_loop_guards.clone();
    let overlays_worker = overlays.clone();
    let stop_clone = worker_stop.clone();
    let ok_tokens = frontend.encode("OK", false).unwrap();
    let worker_thread = std::thread::spawn(move || {
        while !stop_clone.load(Ordering::Acquire) {
            match receiver.recv_timeout(Duration::from_millis(20)) {
                Ok(WorkerMessage::Text(mut group)) => {
                    let incoming = group.remove(0);
                    assert!(
                        incoming.prompt.overlay_lease.is_some(),
                        "gRPC request referencing active LoRA slot must hold OverlaySlotLease"
                    );
                    digests_clone.lock().unwrap().push(incoming.prompt.overlay_digest);
                    let active_count = overlays_worker.status_loras_json()["loras"][0]
                        ["active_requests"]
                        .as_u64()
                        .unwrap_or(0);
                    active_clone.lock().unwrap().push(active_count);
                    if let Some(adm) = incoming.admission.lock().unwrap().take() {
                        let _ = adm.send(Ok(()));
                    }
                    let prompt_len = incoming.prompt.tokens.len();
                    if incoming.prompt.prefill_only {
                        let _ = incoming.events.blocking_send(GenerationEvent::Finished {
                            reused_prompt_tokens: 0,
                            prompt_tokens: prompt_len,
                            generated_tokens: 0,
                            reason: "stop",
                            termination: crate::output::Termination::Eos,
                            stop_sequence: None,
                        });
                    } else {
                        loop_guards_clone
                            .lock()
                            .unwrap()
                            .push(incoming.prompt.thinking_loop_guard);
                        if let Some(ft) = incoming.first_token.take() {
                            let _ = ft.send(Ok(prompt_len as u64));
                        }
                        for &tok in &ok_tokens {
                            let _ = incoming.events.blocking_send(GenerationEvent::Token(tok));
                        }
                        let _ = incoming.events.blocking_send(GenerationEvent::Finished {
                            reused_prompt_tokens: 0,
                            prompt_tokens: prompt_len,
                            generated_tokens: ok_tokens.len() as u32,
                            reason: "stop",
                            termination: crate::output::Termination::Eos,
                            stop_sequence: None,
                        });
                    }
                    // Dropping `incoming` releases the RAII `OverlaySlotLease`.
                }
                Ok(_) => {}
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
    });

    let endpoint = Endpoint::from_shared(format!("http://{addr}")).unwrap();
    let mut client = ContinuationServiceClient::connect(endpoint).await.unwrap();

    // 1. Before loading any adapter, CreateContinuation(prefill=true) targeting slot 0 MUST fail closed.
    let unloaded_err = client
        .create_continuation(CreateContinuationRequest {
            messages: vec![user_msg("Hello")],
            tools: Vec::new(),
            core_parameters: HashMap::from([
                ("lora_slot".to_owned(), 0.0),
                ("lora_scale".to_owned(), 1.0),
            ]),
            cache_salt: String::new(),
            reasoning_effort: None,
            prefill: true,
        })
        .await
        .unwrap_err();
    assert_eq!(
        unloaded_err.code(),
        Code::Aborted,
        "expected fail-closed Aborted on unloaded lora_slot: {unloaded_err:?}"
    );

    // 2. Load a valid safetensors adapter into slot 0.
    let tmp_dir = std::env::temp_dir().join(format!(
        "flare-grpc-overlay-test-{}-{}",
        std::process::id(),
        crate::server::run_id()
    ));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let st_path = tmp_dir.join("adapter_model.safetensors");
    {
        let a_bytes = vec![0x00u8, 0x3fu8].repeat(2 * 16); // BF16 0.5
        let b_bytes = vec![0x00u8, 0x3fu8].repeat(8 * 2);
        let header = json!({
            "layers.0.attn.linears.wq_a.lora_A.weight": {
                "dtype": "BF16",
                "shape": [2, 16],
                "data_offsets": [0, a_bytes.len()],
            },
            "layers.0.attn.linears.wq_a.lora_B.weight": {
                "dtype": "BF16",
                "shape": [8, 2],
                "data_offsets": [a_bytes.len(), a_bytes.len() + b_bytes.len()],
            }
        })
        .to_string();
        let header_bytes = header.as_bytes();
        let mut raw = Vec::with_capacity(8 + header_bytes.len() + a_bytes.len() + b_bytes.len());
        raw.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        raw.extend_from_slice(header_bytes);
        raw.extend_from_slice(&a_bytes);
        raw.extend_from_slice(&b_bytes);
        std::fs::write(&st_path, &raw).unwrap();
    }
    overlays
        .load_startup_overlays(
            &[StartupLoraOverlay {
                name: "grpc-adapter".to_owned(),
                path: st_path,
                slot: Some(0),
                scale: 1.0,
                alias: None,
                uncensored_alias: None,
                allowed_scales: Vec::new(),
            }],
            model.config(),
            &aliases,
            &|_| Ok(()),
        )
        .unwrap();

    // 3. CreateContinuation(prefill=true) with loaded slot 0 pins OverlaySlotLease during prefill,
    //    stamps OverlayDigest, and drops active_requests back to 0 on completion.
    let created = client
        .create_continuation(CreateContinuationRequest {
            messages: vec![user_msg("System prompt")],
            tools: Vec::new(),
            core_parameters: HashMap::from([
                ("lora_slot".to_owned(), 0.0),
                ("lora_scale".to_owned(), 1.0),
            ]),
            cache_salt: String::new(),
            reasoning_effort: None,
            prefill: true,
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(overlays.status_loras_json()["loras"][0]["active_requests"], 0);

    // 4. Bidirectional Session StartTurn binds overlay on loaded slot 0 AND rejects unloaded slot 1.
    let (tx, mut rx) = tokio::sync::mpsc::channel::<SessionClientEvent>(16);
    let outbound = async_stream::stream! {
        while let Some(ev) = rx.recv().await {
            yield ev;
        }
    };
    let mut stream = client.session(outbound).await.unwrap().into_inner();
    tx.send(SessionClientEvent {
        event: Some(session_client_event::Event::Start(StartTurn {
            parent_continuation_id: created.continuation_id.clone(),
            delta_messages: vec![user_msg("Follow up")],
            tools: Vec::new(),
            tool_choice: None,
            parallel_tool_calls: false,
            answer_constraint: None,
            sampling: None,
            core_parameters: HashMap::from([
                ("lora_slot".to_owned(), 0.0),
                ("lora_scale".to_owned(), 1.0),
            ]),
            cache_salt: String::new(),
            continue_final_message: String::new(),
            max_output_tokens: Some(16),
            thinking_token_budget: None,
            require_exact_prefix: false,
            ephemeral_prefix_cache: false,
            reasoning_effort: None,
        })),
    })
    .await
    .unwrap();
    let mut completed = false;
    while let Some(msg) = stream.message().await.unwrap() {
        match msg.event.unwrap() {
            session_server_event::Event::Completed(_) => {
                completed = true;
                break;
            }
            session_server_event::Event::Error(e) => panic!("loaded slot turn failed: {e:?}"),
            _ => {}
        }
    }
    assert!(completed);

    // Unloaded slot 1 in Session emits an explicit session error event fail-closed.
    tx.send(SessionClientEvent {
        event: Some(session_client_event::Event::Start(StartTurn {
            parent_continuation_id: created.continuation_id,
            delta_messages: vec![user_msg("Unloaded slot turn")],
            tools: Vec::new(),
            tool_choice: None,
            parallel_tool_calls: false,
            answer_constraint: None,
            sampling: None,
            core_parameters: HashMap::from([
                ("lora_slot".to_owned(), 1.0),
                ("lora_scale".to_owned(), 1.0),
            ]),
            cache_salt: String::new(),
            continue_final_message: String::new(),
            max_output_tokens: Some(16),
            thinking_token_budget: None,
            require_exact_prefix: false,
            ephemeral_prefix_cache: false,
            reasoning_effort: None,
        })),
    })
    .await
    .unwrap();
    let mut saw_error = false;
    while let Some(msg) = stream.message().await.unwrap() {
        if let session_server_event::Event::Error(_) = msg.event.unwrap() {
            saw_error = true;
            break;
        }
    }
    assert!(saw_error, "expected Session error on unloaded lora_slot 1");

    // Verify both prefill_anchor and Session turn pinned active_requests == 1 and stamped identical
    // non-empty OverlayDigest for slot 0.
    let digests = captured_digests.lock().unwrap();
    assert_eq!(digests.len(), 2);
    assert!(digests[0].lora_slot_digest.is_some());
    assert_eq!(digests[0], digests[1]);
    assert_eq!(*captured_active_during_work.lock().unwrap(), vec![1, 1]);
    assert_eq!(
        *captured_loop_guards.lock().unwrap(),
        vec![crate::server::ThinkingLoopGuardMode::GreedyClose]
    );
    assert_eq!(overlays.status_loras_json()["loras"][0]["active_requests"], 0);

    drop(tx);
    drop(stream);
    drop(client);
    worker_stop.store(true, Ordering::Release);
    server_task.abort();
    let _ = server_task.await;
    worker_thread.join().unwrap();
    let _ = std::fs::remove_dir_all(&tmp_dir);
}
