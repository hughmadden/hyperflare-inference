/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use std::collections::HashSet;

use serde_json::json;

use crate::{
    output::tagged::OutputStart,
    stream::{
        engine::{
            EnqueueOutcome, SpeculativeCommitAction, StreamError, StreamManager, StreamState,
            decide_stream_commit,
        },
        safety::{
            DsmlStreamEvent, IMAGE_PLACEHOLDER_TOKEN_ID, StreamDsmlParser, StreamUtf8Decoder,
            validate_untrusted_text_lexical, validate_untrusted_tokens,
        },
        types::{
            Channel, ChannelMarkerConfig, CheckpointSaveRequest, Class, CommitParityMode,
            Delivery, ForkRequest, StreamConfig, StreamInputRequest, TelemetryEventKind,
            validate_stream_id,
        },
    },
};

fn make_state(class: Class, commit_mode: CommitParityMode) -> StreamState {
    let cfg = StreamConfig {
        class,
        commit_mode,
        system_prompt: "You are a concise assistant.".into(),
        channels: vec![ChannelMarkerConfig {
            channel: Channel(1),
            open_marker: "<ch1>".into(),
            close_marker: "</ch1>".into(),
            sampling: None,
        }],
        boundary_delimiters: vec![".".into(), "\n".into()],
        dsml_spaced: true,
        ..StreamConfig::default()
    };
    StreamState::new("s1".into(), "owner-a".into(), 1, cfg, vec![10, 11, 12])
}

#[test]
fn speculative_truncation_emits_rollback_and_width_one_parity() {
    // Stage 1a: exact full acceptance with zero pending parks cleanly.
    assert_eq!(
        decide_stream_commit(CommitParityMode::Rollback, 4, 4, false, false, false),
        SpeculativeCommitAction::CheckpointPark
    );
    // Stage 1a: accepted < proposed emits Rollback (never CheckpointPark).
    assert_eq!(
        decide_stream_commit(CommitParityMode::Rollback, 4, 2, false, false, false),
        SpeculativeCommitAction::Rollback {
            keep_tokens: 2,
            discard_tokens: 2,
        }
    );
    // Stage 1a: pending / error / deferred_prefill force Rollback even if accepted == proposed.
    for (pending, err, deferred) in [(true, false, false), (false, true, false), (false, false, true)] {
        assert_eq!(
            decide_stream_commit(CommitParityMode::Rollback, 3, 3, pending, err, deferred),
            SpeculativeCommitAction::Rollback {
                keep_tokens: 3,
                discard_tokens: 0,
            }
        );
    }
    // Width-1 parity clamps step width to 1 token.
    assert_eq!(
        decide_stream_commit(CommitParityMode::WidthOneParity, 4, 4, false, false, false),
        SpeculativeCommitAction::Rollback {
            keep_tokens: 1,
            discard_tokens: 3,
        }
    );
    assert_eq!(
        decide_stream_commit(CommitParityMode::WidthOneParity, 1, 1, false, false, false),
        SpeculativeCommitAction::CheckpointPark
    );
    // Stage 1b hook exposes PreCommitCap when truncated.
    assert_eq!(
        decide_stream_commit(CommitParityMode::PreCommitCap, 4, 2, false, false, false),
        SpeculativeCommitAction::PreCommitCap { keep_tokens: 2 }
    );
}

#[test]
fn delivery_now_preempts_pause_and_latches_barge_in() {
    let mut st = make_state(Class::Interactive, CommitParityMode::Rollback);
    st.enqueue_input(StreamInputRequest {
        role: "user".into(),
        text: "pause-msg".into(),
        delivery: Delivery::Pause,
        tool_call_id: None,
        images: Vec::new(),
        allow_channels: None,
        absorb: false,
    })
    .unwrap();
    st.enqueue_input(StreamInputRequest {
        role: "user".into(),
        text: "boundary-msg".into(),
        delivery: Delivery::Boundary,
        tool_call_id: None,
        images: Vec::new(),
        allow_channels: None,
        absorb: false,
    })
    .unwrap();
    // Simulate active feeding burst; Delivery::Now must latch barge-in and jump ahead.
    st.feeding = Some(1);
    let outcome = st
        .enqueue_input(StreamInputRequest {
            role: "user".into(),
            text: "urgent-now".into(),
            delivery: Delivery::Now,
            tool_call_id: None,
            images: Vec::new(),
            allow_channels: None,
            absorb: false,
        })
        .unwrap();
    assert!(matches!(outcome, EnqueueOutcome::Queued { preempted: true, .. }));
    assert!(st.barge_in_pending);

    let ordered: Vec<_> = st.drain_inbox_to_deltas().into_iter().map(|d| d.text).collect();
    assert_eq!(ordered, vec!["urgent-now", "pause-msg", "boundary-msg"]);
    assert!(!st.barge_in_pending);
}

#[test]
fn allow_channel_mask_blocks_speculative_spill() {
    let mut st = make_state(Class::Interactive, CommitParityMode::Rollback);
    st.allow_channels = Some([Channel(0)].into_iter().collect());
    let proposed = vec![
        (1, b"ok ".to_vec()),
        (2, b"<ch1>".to_vec()),
        (3, b"disallowed".to_vec()),
    ];
    let outcome = st
        .accept_speculative_block(&proposed, false, false, false)
        .unwrap();
    assert!(outcome.disallowed_channel_hit);
    assert_eq!(outcome.accepted_tokens, 1);
    assert_eq!(outcome.committed_text_delta, "ok ");
    assert_eq!(outcome.active_channel, Channel(0));
    assert_eq!(
        outcome.action,
        SpeculativeCommitAction::Rollback {
            keep_tokens: 1,
            discard_tokens: 2,
        }
    );
}

#[test]
fn boundary_predicate_runs_on_decoded_utf8_not_raw_bytes() {
    let sample = "東京🚀.";
    let bytes = sample.as_bytes();
    let mut dec = StreamUtf8Decoder::new();
    let mut assembled = String::new();
    for &b in bytes {
        let piece = dec.push_bytes(&[b]);
        assert!(
            !piece.contains(char::REPLACEMENT_CHARACTER),
            "byte-by-byte UTF-8 must never emit U+FFFD"
        );
        assembled.push_str(&piece);
    }
    assert!(!dec.has_pending_bytes());
    assert_eq!(assembled, sample);

    // Same multi-byte sequence split across speculative tokens triggers Boundary cleanly.
    let mut st = make_state(Class::Interactive, CommitParityMode::Rollback);
    let proposed: Vec<(u32, Vec<u8>)> = bytes
        .iter()
        .enumerate()
        .map(|(i, &b)| (100 + i as u32, vec![b]))
        .collect();
    let outcome = st
        .accept_speculative_block(&proposed, false, false, false)
        .unwrap();
    assert_eq!(outcome.committed_text_delta, sample);
    assert!(!outcome.committed_text_delta.contains(char::REPLACEMENT_CHARACTER));
    assert_eq!(outcome.boundary_hit.as_deref(), Some("."));
}

#[test]
fn immutable_system_prefix_unchanged_across_turn_inputs() {
    let mut st = make_state(Class::Interactive, CommitParityMode::Rollback);
    let original_sha = st.immutable_system_prefix.prefix_sha256.clone();
    let original_tokens = st.immutable_system_prefix.system_tokens.clone();
    assert!(st.immutable_system_prefix.thinking_mode);

    st.enqueue_input(StreamInputRequest {
        role: "user".into(),
        text: "turn 1".into(),
        delivery: Delivery::Now,
        tool_call_id: None,
        images: Vec::new(),
        allow_channels: Some(vec![Channel(0)]),
        absorb: false,
    })
    .unwrap();
    let _ = st.drain_inbox_to_deltas();
    st.enqueue_input(StreamInputRequest {
        role: "user".into(),
        text: "turn 2".into(),
        delivery: Delivery::Boundary,
        tool_call_id: None,
        images: Vec::new(),
        allow_channels: Some(vec![Channel(0), Channel(1)]),
        absorb: true,
    })
    .unwrap();
    let _ = st.drain_inbox_to_deltas();

    assert_eq!(st.immutable_system_prefix.prefix_sha256, original_sha);
    assert_eq!(st.immutable_system_prefix.system_tokens, original_tokens);
    assert_eq!(st.turn_deltas.len(), 2);
}

#[test]
fn dsml_parallel_invokes_and_nonblocking_tool_hold() {
    let tools = vec![json!({"type":"function","function":{"name":"lookup"}})];
    let mut parser = StreamDsmlParser::new(true, tools.clone(), OutputStart::Content, Vec::new());
    let text = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"lookup\">\n<｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"lookup\">\n<｜DSML｜ parameter name=\"n\" string=\"false\">2</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    let events = parser.push_text(text).unwrap();
    assert!(events.contains(&DsmlStreamEvent::GroupOpen));
    assert!(events.contains(&DsmlStreamEvent::CallOpen {
        index: 0,
        name: "lookup".into()
    }));
    assert!(events.contains(&DsmlStreamEvent::CallClose {
        index: 0,
        name: "lookup".into(),
        arguments: "{\"city\": \"Paris\"}".into()
    }));
    assert!(events.contains(&DsmlStreamEvent::CallOpen {
        index: 1,
        name: "lookup".into()
    }));
    assert!(events.contains(&DsmlStreamEvent::CallClose {
        index: 1,
        name: "lookup".into(),
        arguments: "{\"n\": 2}".into()
    }));
    assert!(events.contains(&DsmlStreamEvent::GroupClose { call_count: 2 }));
    assert!(!parser.in_tool_group());

    // StreamState holds early tool POSTs while the parallel group is open and releases on GroupClose.
    let mut cfg = StreamConfig::default();
    cfg.tools = tools;
    cfg.boundary_delimiters.clear();
    let mut st = StreamState::new("s-tools".into(), "owner-a".into(), 1, cfg, vec![1]);

    let first_half = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"lookup\"><｜DSML｜ parameter name=\"k\" string=\"true\">a</｜DSML｜ parameter></｜DSML｜ invoke>\n";
    let res1 = st
        .accept_speculative_block(&[(10, first_half.as_bytes().to_vec())], false, false, false)
        .unwrap();
    assert!(!res1.tool_group_closed);
    assert!(st.dsml_parser.in_tool_group());

    let held = st
        .enqueue_input(StreamInputRequest {
            role: "tool".into(),
            text: "tool-1-result".into(),
            delivery: Delivery::Now,
            tool_call_id: Some("call_0".into()),
            images: Vec::new(),
            allow_channels: None,
            absorb: false,
        })
        .unwrap();
    assert!(matches!(held, EnqueueOutcome::HeldForToolGroup { .. }));
    assert_eq!(st.held_tools.len(), 1);
    assert!(st.inbox.is_empty());

    let second_half = "<｜DSML｜ invoke name=\"lookup\"><｜DSML｜ parameter name=\"k\" string=\"true\">b</｜DSML｜ parameter></｜DSML｜ invoke>\n</｜DSML｜ calls>";
    let res2 = st
        .accept_speculative_block(&[(11, second_half.as_bytes().to_vec())], false, false, false)
        .unwrap();
    assert!(res2.tool_group_closed);
    assert_eq!(res2.released_tools, 1);
    assert_eq!(st.held_tools.len(), 0);
    assert_eq!(st.inbox.len(), 1);
    assert_eq!(st.inbox[0].text, "tool-1-result");
}

#[test]
fn injection_guard_rejects_control_tokens_and_image_placeholder_129264() {
    let mut forbidden = HashSet::new();
    forbidden.insert(999);
    assert!(validate_untrusted_tokens(&[1, 2, 3], &forbidden).is_ok());
    assert!(validate_untrusted_tokens(&[1, 999], &forbidden).is_err());
    assert!(validate_untrusted_tokens(&[IMAGE_PLACEHOLDER_TOKEN_ID], &HashSet::new()).is_err());

    assert!(validate_untrusted_text_lexical("ordinary text").is_ok());
    for bad in ["｜DSML｜ calls>", "<｜System｜>", "<｜User｜>", "<｜Assistant｜>"] {
        assert!(
            validate_untrusted_text_lexical(bad).is_err(),
            "expected injection rejection for {bad:?}"
        );
    }
    assert!(validate_stream_id("checkpoints").is_err());
    assert!(validate_stream_id("../bad").is_err());
    assert!(validate_stream_id("stream-ok_1").is_ok());
}

#[test]
fn fork_and_checkpoint_fail_closed_on_all_five_unfed_sources() {
    let dir = std::env::temp_dir().join(format!(
        "flare-helios-stream-unfed-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let mgr = StreamManager::new(Some(dir.clone()));
    mgr.create_stream("owner-a".into(), Some("parent".into()), StreamConfig::default(), vec![1, 2])
        .unwrap();
    let handle = mgr.get_stream_handle("parent", "owner-a").unwrap();

    for source in 0..5 {
        {
            let mut st = handle.lock().unwrap();
            st.inbox.clear();
            st.feeding = None;
            st.held_tools.clear();
            st.parked_images.clear();
            st.prefill_fences.clear();
            match source {
                0 => st.inbox.push_back(crate::stream::engine::QueuedInput {
                    seq: 1,
                    role: "user".into(),
                    text: "x".into(),
                    delivery: Delivery::Boundary,
                    tool_call_id: None,
                    images: Vec::new(),
                    allow_channels: None,
                    absorb: false,
                }),
                1 => st.feeding = Some(7),
                2 => st.held_tools.push(crate::stream::engine::QueuedInput {
                    seq: 2,
                    role: "tool".into(),
                    text: "t".into(),
                    delivery: Delivery::Now,
                    tool_call_id: None,
                    images: Vec::new(),
                    allow_channels: None,
                    absorb: false,
                }),
                3 => st.parked_images.push_back(crate::stream::engine::ParkedImage {
                    input_seq: 3,
                    image_ref: "img0".into(),
                    data_present: true,
                }),
                4 => st.prefill_fences.push(42),
                _ => unreachable!(),
            }
        }
        assert!(
            matches!(
                mgr.fork_stream("parent", "owner-a", ForkRequest::default()),
                Err(StreamError::UnfedInputPending(_))
            ),
            "fork must fail closed for unfed source {source}"
        );
        assert!(
            matches!(
                mgr.save_checkpoint(
                    "parent",
                    "owner-a",
                    CheckpointSaveRequest {
                        checkpoint_id: "cp-1".into(),
                        metadata: None,
                    },
                    "model-x",
                    "tpl-sha",
                ),
                Err(StreamError::UnfedInputPending(_))
            ),
            "checkpoint save must fail closed for unfed source {source}"
        );
    }

    // Once all five unfed sources drain, both fork and checkpoint save succeed.
    {
        let mut st = handle.lock().unwrap();
        st.inbox.clear();
        st.feeding = None;
        st.held_tools.clear();
        st.parked_images.clear();
        st.prefill_fences.clear();
    }
    let child = mgr
        .fork_stream(
            "parent",
            "owner-a",
            ForkRequest {
                stream_id: Some("child".into()),
                ..ForkRequest::default()
            },
        )
        .unwrap();
    assert_eq!(child.stream_id, "child");
    assert!(child.generation > 1);

    let cp = mgr
        .save_checkpoint(
            "parent",
            "owner-a",
            CheckpointSaveRequest {
                checkpoint_id: "cp-1".into(),
                metadata: Some(json!({"label": "baseline"})),
            },
            "model-x",
            "tpl-sha",
        )
        .unwrap();
    assert!(cp.persisted_on_disk);
    assert_eq!(mgr.list_checkpoints("owner-a").len(), 1);
    assert!(mgr.list_checkpoints("owner-b").is_empty());
    assert!(mgr.get_checkpoint("owner-b", "cp-1", Some("model-x")).is_err());
    assert!(mgr.delete_checkpoint("owner-b", "cp-1").is_err());
    assert!(mgr.get_checkpoint("owner-a", "cp-1", Some("other-model")).is_err());

    // Reopening StreamManager from disk restores owner-scoped checkpoint records automatically.
    let reopened = StreamManager::new(Some(dir.clone()));
    assert_eq!(reopened.list_checkpoints("owner-a").len(), 1);
    assert!(reopened.list_checkpoints("owner-b").is_empty());
    assert!(reopened.delete_checkpoint("owner-b", "cp-1").is_err());
    reopened.delete_checkpoint("owner-a", "cp-1").unwrap();
    assert!(reopened.list_checkpoints("owner-a").is_empty());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn inline_channel_marker_and_split_boundary_and_snapshot_restore_state() {
    let mut cfg = StreamConfig {
        channels: vec![ChannelMarkerConfig {
            channel: Channel(1),
            open_marker: "<ch1>".into(),
            close_marker: "</ch1>".into(),
            sampling: None,
        }],
        boundary_delimiters: vec!["END".into()],
        ..StreamConfig::default()
    };
    cfg.tools = vec![json!({"type":"function","function":{"name":"lookup"}})];
    let mut st = StreamState::new("s-inline".into(), "owner-a".into(), 1, cfg, vec![1]);
    st.allow_channels = Some([Channel(0)].into_iter().collect());

    // Single token piece `<ch1>secret` must block before leaking channel 1 content.
    let blocked = st
        .accept_speculative_block(&[(1, b"<ch1>secret".to_vec())], false, false, false)
        .unwrap();
    assert!(blocked.disallowed_channel_hit);
    assert_eq!(blocked.accepted_tokens, 0);

    // Split multi-char boundary delimiter `E` + `ND` triggers boundary hit.
    let split = st
        .accept_speculative_block(&[(2, b"E".to_vec()), (3, b"ND".to_vec()), (4, b"more".to_vec())], false, false, false)
        .unwrap();
    assert_eq!(split.boundary_hit.as_deref(), Some("END"));
    assert_eq!(split.accepted_tokens, 2);

    // Snapshot after partial marker `<ch` and restore preserves marker_tail & channel detection.
    let mut st2 = make_state(Class::Interactive, CommitParityMode::Rollback);
    st2.accept_speculative_block(&[(1, b"<ch".to_vec())], false, false, false)
        .unwrap();
    st2.save_snapshot("mid".into()).unwrap();
    st2.accept_speculative_block(&[(2, b"junk".to_vec())], false, false, false)
        .unwrap();
    st2.restore_snapshot("mid").unwrap();
    let after = st2
        .accept_speculative_block(&[(3, b"1>hi".to_vec())], false, false, false)
        .unwrap();
    assert_eq!(after.active_channel, Channel(1));

    // Telemetry rejects mismatched generation BEFORE subscribing.
    assert!(matches!(
        st2.subscribe_telemetry_for_generation(Some(999)),
        Err(StreamError::Conflict(_))
    ));
    assert!(st2.subscribe_telemetry_for_generation(Some(st2.generation)).is_ok());

    // Split DSML group opener before first invoke holds early tool results.
    let mut parser = StreamDsmlParser::new(true, vec![], OutputStart::Content, vec![]);
    let evs = parser.push_text("<｜DSML｜ calls>\n").unwrap();
    assert!(evs.contains(&DsmlStreamEvent::GroupOpen));
    assert!(parser.in_tool_group());
}

#[test]
fn parked_images_preserve_fifo_and_fail_closed_on_missing_recovery() {
    let mut st = make_state(Class::Interactive, CommitParityMode::Rollback);
    st.enqueue_input(StreamInputRequest {
        role: "user".into(),
        text: "first".into(),
        delivery: Delivery::Pause,
        tool_call_id: None,
        images: vec!["img-1".into(), "img-2".into()],
        allow_channels: None,
        absorb: false,
    })
    .unwrap();
    st.enqueue_input(StreamInputRequest {
        role: "user".into(),
        text: "second".into(),
        delivery: Delivery::Pause,
        tool_call_id: None,
        images: vec!["img-3".into()],
        allow_channels: None,
        absorb: false,
    })
    .unwrap();
    let ordered: Vec<_> = st
        .recover_parked_images()
        .unwrap()
        .into_iter()
        .map(|i| i.image_ref)
        .collect();
    assert_eq!(ordered, vec!["img-1", "img-2", "img-3"]);

    // Missing buffer fails closed.
    st.parked_images.push_back(crate::stream::engine::ParkedImage {
        input_seq: 9,
        image_ref: "missing-img".into(),
        data_present: false,
    });
    assert!(matches!(
        st.recover_parked_images(),
        Err(StreamError::MissingImageBuffer(_))
    ));
}

#[test]
fn telemetry_filters_by_stream_and_generation_excludes_batch_and_signals_lag() {
    let mut batch = make_state(Class::Batch, CommitParityMode::Rollback);
    let mut batch_rx = batch.subscribe_telemetry();
    batch.emit_telemetry(TelemetryEventKind::TokenCommitted {
        token_id: 1,
        text: "ignored".into(),
        channel: Channel(0),
    });
    assert!(matches!(batch_rx.try_recv(), Err(tokio::sync::broadcast::error::TryRecvError::Empty)));

    // Speculative rollback never emits TokenCommitted for discarded tokens.
    let mut interactive = make_state(Class::Interactive, CommitParityMode::Rollback);
    let mut rx = interactive.subscribe_telemetry();
    let outcome = interactive
        .accept_speculative_block(
            &[(1, b"keep.".to_vec()), (2, b"dropped".to_vec())],
            false,
            false,
            false,
        )
        .unwrap();
    assert_eq!(outcome.accepted_tokens, 1);
    let ev1 = rx.try_recv().unwrap();
    assert_eq!(ev1.stream_id, "s1");
    assert_eq!(ev1.generation, 1);
    assert!(matches!(ev1.kind, TelemetryEventKind::TokenCommitted { token_id: 1, .. }));
    let ev2 = rx.try_recv().unwrap();
    assert!(matches!(ev2.kind, TelemetryEventKind::SpeculativeRollback { keep_tokens: 1, discard_tokens: 1 }));
    let ev3 = rx.try_recv().unwrap();
    assert!(matches!(ev3.kind, TelemetryEventKind::BoundaryReached { .. }));
    assert!(matches!(rx.try_recv(), Err(tokio::sync::broadcast::error::TryRecvError::Empty)));

    // Overflowing broadcast buffer produces explicit Lagged(skipped) signal.
    let mut slow_rx = interactive.subscribe_telemetry();
    for i in 0..(crate::stream::engine::TELEMETRY_CHANNEL_CAPACITY + 10) {
        interactive.emit_telemetry(TelemetryEventKind::TokenCommitted {
            token_id: i as u32,
            text: "x".into(),
            channel: Channel(0),
        });
    }
    assert!(matches!(slow_rx.try_recv(), Err(tokio::sync::broadcast::error::TryRecvError::Lagged(10))));
}

#[tokio::test]
async fn managed_streams_middleware_allows_exact_routes_and_rejects_malformed() {
    use axum::{Router, middleware, routing::get};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let app = Router::new()
        .route("/v1/streams", get(|| async { "ok" }).post(|| async { "ok" }))
        .route("/v1/streams/checkpoints", get(|| async { "ok" }))
        .route(
            "/v1/streams/checkpoints/{checkpoint_id}",
            get(|| async { "ok" }).delete(|| async { "ok" }),
        )
        .route("/v1/streams/{id}", get(|| async { "ok" }).delete(|| async { "ok" }))
        .route("/v1/streams/{id}/telemetry", get(|| async { "ok" }))
        .route_layer(middleware::from_fn(crate::stream::http::only_exact_managed_streams));

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    for (method, uri, expected) in [
        ("GET", "/v1/streams", 200u16),
        ("POST", "/v1/streams", 200u16),
        ("GET", "/v1/streams/checkpoints", 200u16),
        ("DELETE", "/v1/streams/checkpoints/cp1", 200u16),
        ("GET", "/v1/streams/s1/telemetry?generation=3", 200u16),
        ("GET", "/v1/streams/", 404u16),
        ("GET", "/v1/streams?foo=1", 404u16),
        ("GET", "/v1/streams/s1/telemetry?bad=1", 404u16),
    ] {
        let mut conn = tokio::net::TcpStream::connect(addr).await.unwrap();
        let req = format!("{method} {uri} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        conn.write_all(req.as_bytes()).await.unwrap();
        let mut buf = Vec::new();
        conn.read_to_end(&mut buf).await.unwrap();
        let status_line = std::str::from_utf8(&buf)
            .unwrap()
            .lines()
            .next()
            .unwrap();
        let code: u16 = status_line.split_whitespace().nth(1).unwrap().parse().unwrap();
        assert_eq!(code, expected, "{method} {uri} -> {status_line}");
    }
    server.abort();
}

#[test]
fn atomic_delete_preserves_replacement_owner_and_evaluate_json_has_both_fields() {
    use crate::stream::{StreamManager, types::EvaluateResponse};

    let mgr = StreamManager::new(None);
    mgr.create_stream("owner-a".into(), Some("shared-id".into()), StreamConfig::default(), vec![1])
        .unwrap();
    // Owner B cannot delete owner A's stream.
    assert!(matches!(
        mgr.delete_stream("shared-id", "owner-b"),
        Err(StreamError::Forbidden(_))
    ));
    // Owner A deletes it; owner B creates same ID; stale second delete by owner A must NOT remove B's stream.
    mgr.delete_stream("shared-id", "owner-a").unwrap();
    mgr.create_stream("owner-b".into(), Some("shared-id".into()), StreamConfig::default(), vec![2])
        .unwrap();
    assert!(matches!(
        mgr.delete_stream("shared-id", "owner-a"),
        Err(StreamError::Forbidden(_))
    ));
    assert!(mgr.get_stream_handle("shared-id", "owner-b").is_ok());

    // EvaluateResponse::Evaluated serializes both `logprobs` and `probabilities`.
    let resp = EvaluateResponse::Evaluated {
        stream_id: "s1".into(),
        generation: 1,
        logprobs: vec![-0.2, -1.7],
        probabilities: vec![0.818, 0.182],
        winner: 0,
        mass: 1.0,
        prefix_tokens: 4,
    };
    let val = serde_json::to_value(&resp).unwrap();
    assert!(val.get("logprobs").and_then(|v| v.as_array()).is_some());
    assert!(val.get("probabilities").and_then(|v| v.as_array()).is_some());
}

#[test]
fn delivered_inputs_precede_model_output_in_transcript_without_forging_markers() {
    let mut st = make_state(Class::Interactive, CommitParityMode::Rollback);
    // Input carries `<ch1` (trailing partial marker); subsequent model `>` must NOT switch to channel 1.
    let seq = match st
        .enqueue_input(StreamInputRequest {
            role: "user".into(),
            text: "ALPHA <ch1".into(),
            delivery: Delivery::Now,
            tool_call_id: None,
            images: Vec::new(),
            allow_channels: None,
            absorb: false,
        })
        .unwrap()
    {
        EnqueueOutcome::Queued { seq, .. } => seq,
        other => panic!("unexpected enqueue outcome: {other:?}"),
    };
    let input_tokens = vec![200u32, 201];
    let proposed = vec![(300u32, b">".to_vec()), (301u32, b"BETA".to_vec())];
    let outcome = st
        .accept_speculative_block_with_inputs(&[seq], &input_tokens, &proposed, false, false, false)
        .unwrap();
    assert_eq!(outcome.active_channel, crate::stream::types::Channel(0));

    let summary = st.summary_with_transcript(true);
    let ids = summary.committed_token_ids.unwrap();
    // Initial system tokens [10, 11, 12], then U [200, 201], then A [300, 301].
    assert_eq!(ids, vec![10, 11, 12, 200, 201, 300, 301]);
    let transcript = summary.transcript.unwrap();
    let u_pos = transcript.find("ALPHA <ch1").expect("input text missing");
    let a_pos = transcript.find(">BETA").expect("model text missing");
    assert!(u_pos < a_pos, "input must precede model output: {transcript:?}");
    assert!(!transcript.contains("</ch1>"));

    // Standalone commit_delivered_inputs (prefill_only / absorb) also preserves text without touching markers.
    let seq2 = match st
        .enqueue_input(StreamInputRequest {
            role: "tool".into(),
            text: "GAMMA <ch1>".into(),
            delivery: Delivery::Now,
            tool_call_id: Some("call-7".into()),
            images: Vec::new(),
            allow_channels: None,
            absorb: true,
        })
        .unwrap()
    {
        EnqueueOutcome::Queued { seq, .. } => seq,
        other => panic!("unexpected enqueue outcome: {other:?}"),
    };
    st.commit_delivered_inputs(&[seq2], &[202]).unwrap();
    let summary2 = st.summary_with_transcript(true);
    let transcript2 = summary2.transcript.unwrap();
    assert!(transcript2.contains("[tool:call-7]\nGAMMA <ch1>\n"), "{transcript2:?}");
    let out2 = st
        .accept_speculative_block(&[(302u32, b"ok".to_vec())], false, false, false)
        .unwrap();
    assert_eq!(out2.active_channel, crate::stream::types::Channel(0));

    // H1 guard: missing staged seq must fail closed without appending tokens or text.
    let before_tokens = st.committed_tokens.clone();
    let before_text = st.committed_text.clone();
    assert!(matches!(
        st.commit_delivered_inputs(&[99999], &[777]),
        Err(StreamError::Conflict(_))
    ));
    assert_eq!(st.committed_tokens, before_tokens);
    assert_eq!(st.committed_text, before_text);
}

#[test]
fn pending_pin_outcomes_are_demuxed_without_discarding_concurrent_callers() {
    use crate::stream::StreamManager;
    let mgr = StreamManager::new(None);
    let make_key = || flare_selene::PrefixKey {
        consumed_tokens: 1,
        digest: [0u8; 16],
    };
    let make_pin = |id: &str| flare_selene::NamedCheckpointPin {
        version: flare_selene::named_pins::NAMED_PIN_SCHEMA_VERSION,
        id: id.into(),
        key: make_key(),
        ancestors: Vec::new(),
        created_unix_ms: 42,
        metadata_json: None,
    };
    let drained = vec![
        flare_selene::NamedPinOutcome {
            id: "pin-a".into(),
            generation: 1,
            key: make_key(),
            result: Ok(make_pin("pin-a")),
        },
        flare_selene::NamedPinOutcome {
            id: "pin-b".into(),
            generation: 2,
            key: make_key(),
            result: Ok(make_pin("pin-b")),
        },
    ];
    let got_a = mgr.ingest_and_take_pin_outcome("pin-a", drained);
    assert_eq!(got_a.unwrap().unwrap().id, "pin-a");
    assert!(mgr.take_buffered_pin_outcome("pin-a").is_none());
    let got_b = mgr.take_buffered_pin_outcome("pin-b");
    assert_eq!(got_b.unwrap().unwrap().id, "pin-b");
    assert!(mgr.take_buffered_pin_outcome("pin-b").is_none());
}
