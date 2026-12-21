/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;
use std::collections::{BTreeSet, VecDeque};

const CAPACITY: usize = 2;
const RESPONSES: usize = 3;
const OUTPUT_EVENTS: u64 = 2;
const MAX_DEPTH: usize = 10;
type Action = [u64; 3];

#[derive(Default)]
struct Response {
    producer: Option<Incoming>,
    reader: Option<Generation>,
    group: usize,
    sent: u64,
    received: u64,
    terminal: u64,
}

struct Responses {
    runtime: ModelRuntime,
    receiver: mpsc::Receiver<WorkerMessage>,
    rows: [Response; RESPONSES],
    sizes: [u64; RESPONSES],
}

impl Responses {
    fn new(fixture: &Fixture) -> Self {
        let (mut runtime, receiver) = group_runtime(fixture, CAPACITY);
        runtime.event_capacity = 2;
        Self {
            runtime,
            receiver,
            rows: std::array::from_fn(|_| Response::default()),
            sizes: [0; RESPONSES],
        }
    }

    fn prompt() -> Prompt {
        Fixture::prompt_for(
            vec![0],
            OUTPUT_EVENTS as u32,
            PromptData {
                positions: vec![[0; 3]],
                vision_token_indices: vec![-1],
                ..Default::default()
            },
        )
    }

    fn projection(&self) -> Vec<u64> {
        let mut state = vec![self.runtime.capacity.available_permits() as u64];
        state.extend(self.sizes);
        for row in &self.rows {
            let cancellation = row
                .producer
                .as_ref()
                .map(|p| &p.cancelled)
                .or_else(|| row.reader.as_ref().map(|r| &r.cancelled));
            state.extend([
                row.group as u64,
                u64::from(row.producer.is_some()),
                u64::from(row.reader.is_some()),
                row.sent,
                row.received,
                row.reader.as_ref().map_or(0, |r| r.events.len() as u64),
                row.terminal,
                u64::from(cancellation.is_some_and(|c| c.load(Ordering::Acquire))),
            ]);
        }
        state
    }

    fn assert_ownership(&self) {
        let held: u64 = self
            .sizes
            .iter()
            .enumerate()
            .filter_map(|(group, &size)| {
                self.rows
                    .iter()
                    .any(|row| {
                        row.group == group + 1 && (row.producer.is_some() || row.reader.is_some())
                    })
                    .then_some(size)
            })
            .sum();
        assert_eq!(
            self.runtime.capacity.available_permits() as u64 + held,
            CAPACITY as u64,
            "retained output lost its admission reservation"
        );
        for row in &self.rows {
            if let Some(producer) = &row.producer {
                assert_eq!(
                    producer.failure.lock().unwrap().is_some(),
                    row.terminal == 2,
                    "response queue must cover its complete output allowance"
                );
                if row.reader.is_none() {
                    assert!(producer.cancelled.load(Ordering::Acquire));
                }
            }
            if let Some(reader) = &row.reader {
                assert_eq!(row.sent, row.received + reader.events.len() as u64);
            }
        }
    }

    fn apply(&mut self, [kind, arg, value]: Action) {
        if kind == 1 || kind == 8 {
            let slots: Vec<_> = (0..RESPONSES)
                .filter(|slot| arg & (1 << slot) != 0)
                .collect();
            let result = self
                .runtime
                .generate_many(slots.iter().map(|_| Self::prompt()).collect());
            if kind == 8 {
                assert!(
                    matches!(result, Err(Error::Admission(AdmissionError::Capacity(_)))),
                    "unread responses must prevent excess admission"
                );
                return;
            }
            let readers = result.unwrap();
            let producers = self.receiver.try_recv().unwrap().into_text();
            self.sizes[value as usize - 1] = slots.len() as u64;
            for ((slot, producer), reader) in slots.into_iter().zip(producers).zip(readers) {
                self.rows[slot] = Response {
                    producer: Some(producer),
                    reader: Some(reader),
                    group: value as usize,
                    ..Default::default()
                };
            }
            return;
        }
        let row = &mut self.rows[arg as usize - 1];
        match kind {
            2 | 9 => {
                row.producer.as_ref().unwrap().emit_token(1);
                if kind == 2 {
                    row.sent += 1;
                }
            }
            3 => {
                row.producer
                    .as_ref()
                    .unwrap()
                    .emit_finished(GenerationEvent::Finished {
                        prompt_tokens: 1,
                        generated_tokens: row.sent as u32,
                        reused_prompt_tokens: 0,
                        reason: "length",
                        stop_sequence: None,
                        termination: crate::output::Termination::OutputLimit,
                    });
                row.sent += 1;
                row.terminal = 1;
            }
            4 => {
                row.reader.as_mut().unwrap().events.try_recv().unwrap();
                row.received += 1;
            }
            5 => {
                drop(row.reader.take());
            }
            6 => {
                drop(row.producer.take());
            }
            7 | 10 => {
                let error =
                    Error::execution(ExecutionError::Worker, "response lifecycle test failure");
                row.producer.as_ref().unwrap().fail(error);
                if kind == 7 {
                    row.sent += 1;
                    row.terminal = 2;
                }
            }
            11 => row.reader.as_ref().unwrap().cancel(),
            _ => unreachable!(),
        }
        if row.reader.is_none() && row.producer.is_none() {
            let group = row.group;
            *row = Response::default();
            if !self.rows.iter().any(|other| other.group == group) {
                self.sizes[group - 1] = 0;
            }
        }
    }

    fn actions(&self) -> Vec<Action> {
        let mut actions = Vec::new();
        let free = self.rows.iter().enumerate().fold(0, |mask, (slot, row)| {
            mask | if row.group == 0 { 1u64 << slot } else { 0 }
        });
        for mask in 1u64..1 << RESPONSES {
            if mask & free != mask || mask.count_ones() as usize > CAPACITY {
                continue;
            }
            if mask.count_ones() as usize <= self.runtime.capacity.available_permits() {
                let group = self.sizes.iter().position(|size| *size == 0).unwrap() + 1;
                actions.push([1, mask, group as u64]);
            } else {
                actions.push([8, mask, 0]);
            }
        }
        for (slot, row) in self.rows.iter().enumerate() {
            let id = slot as u64 + 1;
            if row.producer.is_some() {
                if row.reader.is_none() {
                    actions.extend([[9, id, 0], [6, id, 0]]);
                } else if row.terminal == 0 {
                    if row.sent < OUTPUT_EVENTS {
                        actions.push([2, id, 0]);
                    }
                    actions.extend([[3, id, 0], [7, id, 0]]);
                } else {
                    actions.push([6, id, 0]);
                    if row.terminal == 2 {
                        actions.push([10, id, 0]);
                    }
                }
            }
            if let Some(reader) = &row.reader {
                if !reader.cancelled.load(Ordering::Acquire) {
                    actions.push([11, id, 0]);
                }
                actions.push([5, id, 0]);
                if !reader.events.is_empty() {
                    actions.push([4, id, 0]);
                }
            }
        }
        actions
    }
}

#[test]
fn native_responses_match_lifecycle_model() {
    let fixture = Fixture::new();
    let mut paths = VecDeque::from([vec![]]);
    let mut visited = BTreeSet::from([Responses::new(&fixture).projection()]);
    let mut edges = BTreeSet::new();
    let mut kinds = BTreeSet::new();
    let mut shared_retention = false;
    let mut completed_unread = false;
    let mut cancelled_terminal = false;
    while let Some(path) = paths.pop_front() {
        let mut state = Responses::new(&fixture);
        for action in &path {
            state.apply(*action);
        }
        state.assert_ownership();
        if path.len() == MAX_DEPTH {
            continue;
        }
        let before = state.projection();
        for action in state.actions() {
            let mut next = Responses::new(&fixture);
            for step in &path {
                next.apply(*step);
            }
            next.apply(action);
            next.assert_ownership();
            let after = next.projection();
            kinds.insert(action[0]);
            shared_retention |= next.sizes.iter().enumerate().any(|(group, &size)| {
                size == 2
                    && next
                        .rows
                        .iter()
                        .filter(|row| row.group == group + 1)
                        .count()
                        == 1
            });
            completed_unread |= next.rows.iter().any(|row| {
                row.producer.is_none()
                    && row
                        .reader
                        .as_ref()
                        .is_some_and(|reader| !reader.events.is_empty())
            });
            cancelled_terminal |= next.rows.iter().any(|row| {
                row.terminal == 1 && row.reader.as_ref().is_some_and(|reader| {
                    reader.cancelled.load(Ordering::Acquire)
                })
            });
            edges.insert((before.clone(), action, after.clone()));
            if visited.insert(after) {
                let mut extended = path.clone();
                extended.push(action);
                paths.push_back(extended);
            }
        }
    }
    assert_eq!(kinds, (1..=11).collect());
    assert!(shared_retention && completed_unread && cancelled_terminal);
    let mut recycled = Responses::new(&fixture);
    for _ in 0..3 {
        for action in [
            [1, 3, 1],
            [3, 1, 0],
            [6, 1, 0],
            [5, 1, 0],
            [5, 2, 0],
            [6, 2, 0],
        ] {
            let before = recycled.projection();
            recycled.apply(action);
            recycled.assert_ownership();
            edges.insert((before, action, recycled.projection()));
        }
        assert_eq!(recycled.runtime.capacity.available_permits(), CAPACITY);
    }
    for (before, action, after) in &edges {
        println!("RESPONSE_EDGE [{before:?},{action:?},{after:?}]");
    }
    println!(
        "RESPONSE_COVERAGE states={} edges={} depth={MAX_DEPTH}",
        visited.len(),
        edges.len()
    );
}

#[tokio::test]
async fn terminal_stream_frames_retain_http_admission_after_native_retirement() {
    use axum::{Extension, extract::State};
    use futures_util::StreamExt;
    use serde_json::json;
    for path in [
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/messages",
        "/v1/responses",
    ] {
        for drop_terminal in [false, true] {
            let (sender, receiver) = mpsc::sync_channel(4);
            let state = http_state(sender, None);
            let ingress = Arc::new(state.ingress_slots.clone().acquire_owned().await.unwrap());
            let mut body = json!({"model":"qwen-worker-phases", "stream":true,
            "messages":[{"role":"user", "content":"a"}], "max_tokens":2});
            if path == "/v1/completions" {
                body = json!({"model":"qwen-worker-phases", "stream":true, "prompt":"a", "max_tokens":2});
            }
            if path == "/v1/responses" {
                body = json!({"model":"qwen-worker-phases", "stream":true, "input":"a", "max_output_tokens":2});
            }
            let request = axum::http::Request::builder()
                .method("POST")
                .uri(path)
                .header("content-type", "application/json")
                .header("anthropic-version", "2023-06-01")
                .body(axum::body::Body::from(body.to_string()))
                .unwrap();
            let response = super::super::super::http::generate(
                State(state.clone()),
                Extension(ingress),
                request,
            )
            .await;
            assert_eq!(response.status(), axum::http::StatusCode::OK, "{path}");
            let incoming = receiver.try_recv().unwrap().into_text().remove(0);
            incoming.notify_admission(Ok(()));
            incoming.observe_token(1, 0);
            incoming.emit_token(1);
            incoming.emit_finished(GenerationEvent::Finished {
                prompt_tokens: incoming.prompt.tokens.len(),
                generated_tokens: 1,
                reused_prompt_tokens: 0,
                reason: "length",
                stop_sequence: None,
                termination: crate::output::Termination::OutputLimit,
            });
            drop(incoming);
            let mut reader = response.into_body().into_data_stream();
            assert_eq!(state.runtime.as_text().unwrap().capacity.available_permits(), 3);
            while state.runtime.as_text().unwrap().capacity.available_permits() < 4 {
                assert!(reader.next().await.unwrap().is_ok());
            }
            assert_eq!(
                state.ingress_slots.available_permits(),
                3,
                "terminal stream frames lost HTTP admission before delivery"
            );
            if !drop_terminal {
                while let Some(chunk) = reader.next().await {
                    assert!(chunk.is_ok());
                    assert_eq!(
                        state.ingress_slots.available_permits(),
                        3,
                        "terminal stream frames lost HTTP admission before delivery"
                    );
                }
                assert_eq!(
                    state.ingress_slots.available_permits(),
                    4,
                    "completed stream retained HTTP admission after EOF"
                );
            }
            drop(reader);
            assert_eq!(state.ingress_slots.available_permits(), 4);
        }
    }
}

fn large_token_fixture() -> (Fixture, u32) {
    let chunk = "x".repeat(1024);
    let mut fixture = Fixture::with_template(
        b"{% mark %}{{ messages[0].content }}",
        &["<eos>"],
        &[chunk.as_str()],
    );
    fixture.config.prepared_sequence_tokens = 16_384;
    fixture.config.limits.max_sequence_tokens = 16_384;
    fixture.config.max_new_tokens = 8_192;
    let token = fixture.frontend.tokenizer().token_to_id(&chunk).unwrap();
    (fixture, token)
}

#[tokio::test]
async fn stalled_unread_streaming_responses_time_out_and_release_admission_slots() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let (fixture, big_token) = large_token_fixture();
    let (sender, receiver) = mpsc::sync_channel(8);
    let state = http_state_for(fixture, sender, None, &[]);
    let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = tcp.local_addr().unwrap();
    let listener = super::super::super::listener::HttpListener::with_limits(tcp, false, 16)
        .with_write_timeout(std::time::Duration::from_millis(300));
    let router = super::super::super::router(state.clone(), &[], 65_536);
    let server = tokio::spawn(async move { axum::serve(listener, router).await });

    let body = serde_json::json!({
        "model": "qwen-worker-phases",
        "stream": true,
        "messages": [{"role": "user", "content": "a"}],
        "max_tokens": 8_192
    })
    .to_string();
    let http_req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );

    // Exhaust all 4 HTTP ingress slots with streaming clients that never read responses.
    let mut stalled_clients = Vec::new();
    for _ in 0..4 {
        let mut client = tokio::net::TcpStream::connect(address).await.unwrap();
        client.write_all(http_req.as_bytes()).await.unwrap();
        stalled_clients.push(client);
    }

    // Complete generation on the worker and drop every `Incoming` so the engine is idle
    // while unread output saturates socket send buffers.
    let incomings = tokio::task::spawn_blocking(move || {
        (0..4)
            .map(|_| {
                receiver
                    .recv_timeout(std::time::Duration::from_secs(5))
                    .unwrap()
                    .into_text()
                    .remove(0)
            })
            .collect::<Vec<_>>()
    })
    .await
    .unwrap();
    for incoming in incomings {
        incoming.notify_admission(Ok(()));
        incoming.observe_token(big_token, 0);
        for _ in 0..8_192 {
            incoming.emit_token(big_token);
        }
        incoming.emit_finished(GenerationEvent::Finished {
            prompt_tokens: incoming.prompt.tokens.len(),
            generated_tokens: 8_192,
            reused_prompt_tokens: 0,
            reason: "length",
            stop_sequence: None,
            termination: crate::output::Termination::OutputLimit,
        });
        drop(incoming);
    }

    // Confirm admission is temporarily full and rejects new requests with HTTP 429
    // before the write-stall timeout fires.
    assert_eq!(state.ingress_slots.available_permits(), 0);
    assert_eq!(state.runtime.as_text().unwrap().capacity.available_permits(), 0);
    let count_body = serde_json::json!({
        "model": "qwen-worker-phases",
        "messages": [{"role": "user", "content": "a"}]
    })
    .to_string();
    let count_req = format!(
        "POST /v1/messages/count_tokens HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nanthropic-version: 2023-06-01\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{count_body}",
        count_body.len()
    );
    {
        let mut rejected_probe = tokio::net::TcpStream::connect(address).await.unwrap();
        rejected_probe.write_all(count_req.as_bytes()).await.unwrap();
        let mut rejected_reply = String::new();
        tokio::time::timeout(
            std::time::Duration::from_secs(5),
            rejected_probe.read_to_string(&mut rejected_reply),
        )
        .await
        .expect("429 probe timed out")
        .unwrap();
        assert!(
            rejected_reply.starts_with("HTTP/1.1 429 Too Many Requests\r\n"),
            "expected HTTP 429 while stalled: {rejected_reply}"
        );
    }

    // Keep all 4 stalled sockets open; the server must still abort them and reclaim
    // all HTTP ingress permits, model capacity permits, and terminal outcomes.
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(5);
    loop {
        if state.ingress_slots.available_permits() == 4
            && state.runtime.as_text().unwrap().capacity.available_permits() == 4
        {
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "stalled streams did not release admission slots: ingress={} model_capacity={} cancelled={} completed={}",
            state.ingress_slots.available_permits(),
            state.runtime.as_text().unwrap().capacity.available_permits(),
            state.runtime.metrics().cancelled.load(Ordering::Relaxed),
            state.runtime.metrics().completed.load(Ordering::Relaxed),
        );
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }

    assert_eq!(state.runtime.metrics().cancelled.load(Ordering::Relaxed), 4);
    assert_eq!(state.runtime.metrics().completed.load(Ordering::Relaxed), 0);

    // Keep stalled client handles alive past verification so release did not rely on client drop.
    assert_eq!(stalled_clients.len(), 4);

    // Verify a subsequent request is admitted and served cleanly (not HTTP 429).
    let mut probe = tokio::net::TcpStream::connect(address).await.unwrap();
    probe.write_all(count_req.as_bytes()).await.unwrap();
    let mut reply = String::new();
    tokio::time::timeout(std::time::Duration::from_secs(5), probe.read_to_string(&mut reply))
        .await
        .expect("post-recovery request timed out")
        .unwrap();
    assert!(reply.starts_with("HTTP/1.1 200 OK\r\n"), "unexpected reply: {reply}");
    assert_eq!(state.ingress_slots.available_permits(), 4);

    drop(stalled_clients);
    server.abort();
}

#[tokio::test]
async fn stalled_unread_stream_during_active_generation_cancels_producer() {
    use tokio::io::AsyncWriteExt;

    let (fixture, big_token) = large_token_fixture();
    let (sender, receiver) = mpsc::sync_channel(4);
    let state = http_state_for(fixture, sender, None, &[]);
    let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = tcp.local_addr().unwrap();
    let listener = super::super::super::listener::HttpListener::with_limits(tcp, false, 8)
        .with_write_timeout(std::time::Duration::from_millis(150));
    let router = super::super::super::router(state.clone(), &[], 65_536);
    let server = tokio::spawn(async move { axum::serve(listener, router).await });

    let body = serde_json::json!({
        "model": "qwen-worker-phases",
        "stream": true,
        "messages": [{"role": "user", "content": "a"}],
        "max_tokens": 8_192
    })
    .to_string();
    let http_req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    let mut stalled_client = tokio::net::TcpStream::connect(address).await.unwrap();
    stalled_client.write_all(http_req.as_bytes()).await.unwrap();

    let incoming = tokio::task::spawn_blocking(move || {
        receiver
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap()
            .into_text()
            .remove(0)
    })
    .await
    .unwrap();
    incoming.notify_admission(Ok(()));
    incoming.observe_token(big_token, 0);
    for _ in 0..8_191 {
        incoming.emit_token(big_token);
    }

    // Producer is still active; write-stall timeout must signal cancellation to the worker.
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(5);
    while !incoming.cancelled.load(Ordering::Acquire) {
        assert!(
            tokio::time::Instant::now() < deadline,
            "stalled client did not cancel active producer"
        );
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    incoming.finish_cancelled(Carried::default());
    drop(incoming);

    let release_deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(5);
    while state.ingress_slots.available_permits() < 4
        || state.runtime.as_text().unwrap().capacity.available_permits() < 4
    {
        assert!(tokio::time::Instant::now() < release_deadline);
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    assert_eq!(state.runtime.metrics().cancelled.load(Ordering::Relaxed), 1);
    drop(stalled_client);
    server.abort();
}

#[tokio::test]
async fn long_prefill_wait_exceeding_write_timeout_completes_healthy_stream() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let (sender, receiver) = mpsc::sync_channel(4);
    let state = http_state(sender, None);
    let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = tcp.local_addr().unwrap();
    let write_timeout = std::time::Duration::from_millis(120);
    let listener = super::super::super::listener::HttpListener::with_limits(tcp, false, 8)
        .with_write_timeout(write_timeout);
    let router = super::super::super::router(state.clone(), &[], 65_536);
    let server = tokio::spawn(async move { axum::serve(listener, router).await });

    let body = serde_json::json!({
        "model": "qwen-worker-phases",
        "stream": true,
        "messages": [{"role": "user", "content": "a"}],
        "max_tokens": 2
    })
    .to_string();
    let http_req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let mut client = tokio::net::TcpStream::connect(address).await.unwrap();
    client.write_all(http_req.as_bytes()).await.unwrap();

    let incoming = tokio::task::spawn_blocking(move || {
        receiver
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap()
            .into_text()
            .remove(0)
    })
    .await
    .unwrap();

    // Wait longer than `write_timeout` before emitting any token (simulating long prefill/queueing).
    tokio::time::sleep(write_timeout * 3).await;
    assert!(!incoming.cancelled.load(Ordering::Acquire));

    incoming.notify_admission(Ok(()));
    incoming.observe_token(1, 0);
    incoming.emit_token(1);
    incoming.emit_finished(GenerationEvent::Finished {
        prompt_tokens: incoming.prompt.tokens.len(),
        generated_tokens: 1,
        reused_prompt_tokens: 0,
        reason: "length",
        stop_sequence: None,
        termination: crate::output::Termination::OutputLimit,
    });
    drop(incoming);

    let mut response = String::new();
    tokio::time::timeout(std::time::Duration::from_secs(5), client.read_to_string(&mut response))
        .await
        .expect("healthy stream timed out")
        .unwrap();
    assert!(response.starts_with("HTTP/1.1 200 OK\r\n"), "{response}");
    assert!(response.contains("data: [DONE]"), "{response}");
    assert_eq!(state.runtime.metrics().completed.load(Ordering::Relaxed), 1);
    assert_eq!(state.runtime.metrics().cancelled.load(Ordering::Relaxed), 0);
    assert_eq!(state.ingress_slots.available_permits(), 4);
    assert_eq!(state.runtime.as_text().unwrap().capacity.available_permits(), 4);

    server.abort();
}
