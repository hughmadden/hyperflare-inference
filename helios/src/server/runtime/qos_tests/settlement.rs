/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;
use crate::{
    execution::TokenLogprobs,
    grammar::GrammarCompiler,
    output::{
        OutputConfig, Piece, Termination,
        tagged::{OutputConfig as Tags, OutputStart},
        tml::{CONTROL_MARKERS, TmlFrameGuard},
    },
};

fn byte_fallback_fixture() -> Fixture {
    static SERIAL: AtomicUsize = AtomicUsize::new(0);
    let directory = std::env::temp_dir().join(format!(
        "flare-qos-settlement-bf-{}-{}",
        std::process::id(),
        SERIAL.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir(&directory).unwrap();
    let vocab: tokenizers::models::bpe::Vocab = [
        "before", "ENDafter", "<0xE4>", "<0xB8>", "<0x96>", "<0xE7>", "<0x95>", "<0x8C>", "x",
        "ST", "OP",
    ]
    .into_iter()
    .enumerate()
    .map(|(id, token)| (token.to_owned(), id as u32))
    .collect();
    let mut tokenizer = tokenizers::Tokenizer::new(
        tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(vocab, vec![])
            .build()
            .unwrap(),
    );
    tokenizer.with_decoder(Some(tokenizers::decoders::sequence::Sequence::new(vec![
        tokenizers::decoders::byte_fallback::ByteFallback::default().into(),
        tokenizers::decoders::fuse::Fuse::default().into(),
    ])));
    tokenizer
        .add_special_tokens([tokenizers::AddedToken::from("<eos>", true)])
        .unwrap();
    let eos = tokenizer.token_to_id("<eos>").unwrap();
    let asset = |name: &str, bytes: &[u8]| {
        let path = directory.join(name);
        std::fs::write(&path, bytes).unwrap();
        Asset {
            range: None,
            path,
            sha256: format!("{:x}", Sha256::digest(bytes)),
        }
    };
    let frontend = Frontend::load(
        FrontendAssets {
            tokenizer: asset(
                "tokenizer.json",
                tokenizer.to_string(false).unwrap().as_bytes(),
            ),
            tokens: Default::default(),
            chat_template: Some(asset("chat.jinja", b"{% mark %}{{ messages[0].content }}")),
        },
        Default::default(),
    )
    .unwrap();
    std::fs::remove_dir_all(directory).unwrap();
    Fixture {
        config: ModelConfig {
            completion_token_capacity: 16,
            max_top_logprobs: 4,
            logprob_token_id_capacity: 0,
            prepared_sequence_tokens: 128,
            contract: crate::model::testing::metadata(),
            identity: [29; 32],
            model_id: "qos-settlement-bf".into(),
            limits: SchedulerLimits {
                request_slots: 4,
                max_active: 4,
                max_sequence_tokens: 128,
                prefill_chunk_size: 64,
                pages: 16,
                snapshots: 16,
            },
            eos_token_ids: vec![eos],
            sampling_ranges: Default::default(),
            sampling_defaults: SamplingParameters::default(),
            max_new_tokens: 16,
            speculative_widths: vec![1, 4],
            speculative_fixed_width: Some(4),
            speculative_token_capacity: 512,
            decode_weight_bytes: 0,
            device_pages: None,
        },
        frontend,
        stop: AtomicBool::new(false),
        metrics: Arc::new(crate::server::metrics::Metrics::new(0, 0, 0, 16)),
    }
}

fn tml_fixture() -> (Fixture, Vec<(u32, String)>) {
    let mut specials = vec!["<eos>"];
    specials.extend_from_slice(&CONTROL_MARKERS);
    let mut fixture = Fixture::with_template(
        b"{% mark %}{{ messages[0].content }}",
        &specials,
        &["ST", "OP"],
    );
    fixture.config.speculative_widths = vec![1, 4];
    fixture.config.speculative_fixed_width = Some(4);
    let controls: Vec<(u32, String)> = CONTROL_MARKERS
        .iter()
        .map(|&marker| {
            let id = fixture
                .frontend
                .tokenizer()
                .token_to_id(marker)
                .expect("TML control marker present in test tokenizer");
            (id, marker.to_owned())
        })
        .collect();
    (fixture, controls)
}

fn ctrl_id(controls: &[(u32, String)], marker: &str) -> u32 {
    controls
        .iter()
        .find(|(_, text)| text == marker)
        .map(|(id, _)| *id)
        .unwrap()
}

fn paced_grant(subject: u8, tps: u32, now: Instant) -> Grant {
    let mut g = grant(subject, "flash", 1, Lane::Default);
    g.rolling = Some(Window {
        tps,
        until: now + Duration::from_secs(60),
    });
    g
}

fn drain_events(generation: &mut Generation) -> Vec<GenerationEvent> {
    let mut out = Vec::new();
    while let Ok(event) = generation.events.try_recv() {
        out.push(event);
    }
    out
}

fn complete_step_with_tokens_and_logprobs(
    worker: &mut Worker<'_>,
    step: &ScheduledPlan,
    sequence: u64,
    tokens_by_slot: &[(usize, Vec<u32>, i64)],
    include_logprobs: bool,
    now: Instant,
) {
    let slots = worker.config.limits.request_capacity();
    let mut records = vec![CompletionRecord::default(); slots];
    let mut logprobs =
        include_logprobs.then(|| vec![vec![None; worker.config.completion_token_capacity]; slots]);
    for (row, lane) in step.lanes.iter().enumerate() {
        let kind = step.lane_kind(row);
        let slot = lane.request.slot as usize;
        let live = worker.scheduler.request(lane.request).unwrap();
        let entry = tokens_by_slot.iter().find(|(s, _, _)| *s == slot);
        let (emitted, status) = match entry {
            Some((_, toks, status)) => (toks.as_slice(), *status),
            None => (&[][..], 1),
        };
        if matches!(
            kind,
            GraphKind::Init | GraphKind::Restore | GraphKind::Snapshot | GraphKind::Vision
        ) {
            assert!(
                emitted.is_empty(),
                "state-transfer lane {kind:?} (slot {slot}) cannot emit tokens"
            );
            records[slot] = CompletionRecord {
                generation: lane.request.generation as i64,
                submission_sequence: sequence as i64,
                consumed_tokens: live.consumed_tokens as i64,
                generated_tokens: live.generated_tokens as i64,
                token_id: -1,
                status,
                ..Default::default()
            };
            continue;
        }
        if let Some(lp_slots) = logprobs.as_mut() {
            for (pos, &tok) in emitted.iter().enumerate() {
                lp_slots[slot][pos] = Some(TokenLogprobs {
                    token: tok,
                    logprob: -0.25,
                    top: vec![(tok, -0.25)],
                });
            }
        }
        let consumed_tokens = if status == 3 {
            live.consumed_tokens as i64
        } else if matches!(kind, GraphKind::Speculative | GraphKind::Decode) {
            live.consumed_tokens as i64 + emitted.len() as i64
        } else {
            (lane.start_position + lane.tokens as u64) as i64
        };
        let mut record = CompletionRecord {
            generation: lane.request.generation as i64,
            submission_sequence: sequence as i64,
            consumed_tokens,
            generated_tokens: live.generated_tokens as i64 + emitted.len() as i64,
            token_id: emitted.last().map_or(-1, |&t| i64::from(t)),
            status,
            ..Default::default()
        };
        if kind == GraphKind::Speculative {
            let mut vec_tokens = vec![-1i64; 8usize.max(step.token_capacity).max(emitted.len())];
            for (i, &tok) in emitted.iter().enumerate() {
                vec_tokens[i] = i64::from(tok);
            }
            let offered = if status == 2 && emitted.is_empty() {
                0
            } else {
                lane.tokens.saturating_sub(1) as i64
            };
            let accepted_drafts = emitted.len().saturating_sub(1).min(offered as usize) as i64;
            record.vector = Some(crate::execution::TokenVector {
                emitted_count: emitted.len() as i64,
                offered_drafts: offered,
                accepted_drafts,
                verification_width: step.token_capacity as i64,
                draft_cache_consumed: record.consumed_tokens.saturating_sub(1),
                tokens: vec_tokens,
                ..Default::default()
            });
        }
        records[slot] = record;
    }
    let frame = FrameCompletion {
        logprobs,
        prompt_logprobs: None,
        proposal_confidence: None,
        speculative_survival: None,
        outputs: Vec::new(),
            video_outputs: Vec::new(),
        fence: Fence(sequence),
        graph_index: 0,
        timing: Default::default(),
        records: records.into(),
    };
    worker.complete_at(step.kind, frame, now).unwrap();
}

#[allow(clippy::too_many_arguments)]
fn complete_retired_step(
    worker: &mut Worker<'_>,
    handle: RequestHandle,
    kind: GraphKind,
    token_capacity: usize,
    lane_tokens: usize,
    sequence: u64,
    consumed_before: u64,
    generated_before: u32,
    emitted: &[u32],
    status: i64,
    now: Instant,
) {
    complete_retired_step_with_logprobs(
        worker,
        handle,
        kind,
        token_capacity,
        lane_tokens,
        sequence,
        consumed_before,
        generated_before,
        emitted,
        status,
        None,
        now,
    );
}

#[allow(clippy::too_many_arguments)]
fn complete_retired_step_with_logprobs(
    worker: &mut Worker<'_>,
    handle: RequestHandle,
    kind: GraphKind,
    token_capacity: usize,
    lane_tokens: usize,
    sequence: u64,
    consumed_before: u64,
    generated_before: u32,
    emitted: &[u32],
    status: i64,
    slot_logprobs: Option<Vec<Option<TokenLogprobs>>>,
    now: Instant,
) {
    let slot = handle.slot as usize;
    let slots = worker.config.limits.request_capacity();
    let mut records = vec![CompletionRecord::default(); slots];
    let logprobs = slot_logprobs.map(|values| {
        let mut all = vec![vec![None; worker.config.completion_token_capacity]; slots];
        for (pos, value) in values.into_iter().enumerate() {
            all[slot][pos] = value;
        }
        all
    });
    let is_state_transfer = matches!(
        kind,
        GraphKind::Init | GraphKind::Restore | GraphKind::Snapshot | GraphKind::Vision
    );
    assert!(
        !is_state_transfer || emitted.is_empty(),
        "retired state-transfer step {kind:?} cannot emit tokens"
    );
    let mut record = if is_state_transfer {
        CompletionRecord {
            generation: handle.generation as i64,
            submission_sequence: sequence as i64,
            consumed_tokens: consumed_before as i64,
            generated_tokens: generated_before as i64,
            token_id: -1,
            status,
            ..Default::default()
        }
    } else {
        let consumed_tokens = if status == 3 {
            consumed_before as i64
        } else if matches!(kind, GraphKind::Speculative | GraphKind::Decode) {
            (consumed_before + emitted.len() as u64) as i64
        } else {
            (consumed_before + emitted.len().max(1) as u64) as i64
        };
        CompletionRecord {
            generation: handle.generation as i64,
            submission_sequence: sequence as i64,
            consumed_tokens,
            generated_tokens: (generated_before + emitted.len() as u32) as i64,
            token_id: emitted.last().map_or(-1, |&t| i64::from(t)),
            status,
            ..Default::default()
        }
    };
    if kind == GraphKind::Speculative {
        let mut vec_tokens = vec![-1i64; 8usize.max(token_capacity).max(emitted.len())];
        for (i, &tok) in emitted.iter().enumerate() {
            vec_tokens[i] = i64::from(tok);
        }
        let offered = if status == 2 && emitted.is_empty() {
            0
        } else {
            lane_tokens.saturating_sub(1) as i64
        };
        let accepted_drafts = emitted
            .len()
            .saturating_sub(1)
            .min(offered as usize) as i64;
        record.vector = Some(crate::execution::TokenVector {
            emitted_count: emitted.len() as i64,
            offered_drafts: offered,
            accepted_drafts,
            verification_width: token_capacity as i64,
            draft_cache_consumed: record.consumed_tokens.saturating_sub(1),
            tokens: vec_tokens,
            ..Default::default()
        });
    }
    records[slot] = record;
    worker
        .complete_at(
            kind,
            FrameCompletion {
                logprobs,
                prompt_logprobs: None,
                proposal_confidence: None,
                speculative_survival: None,
                outputs: Vec::new(),
            video_outputs: Vec::new(),
                fence: Fence(sequence),
                graph_index: 0,
                timing: Default::default(),
                records: records.into(),
            },
            now,
        )
        .unwrap();
}

/// Drive the single active request through its initial preparation phases
/// (`Init`/`Restore`, `Prefill`/`Resume`, and any prompt-anchor `Snapshot`)
/// until it reaches `RequestPhase::Decode`, emitting `prefill_token` with
/// status 1 on its sampling step.
fn drive_single_to_decode_with_token(
    worker: &mut Worker<'_>,
    seq: &mut u64,
    prefill_token: u32,
    include_logprobs: bool,
    now: Instant,
) -> RequestHandle {
    let mut active_handles = worker.active.iter().flatten().map(|entry| entry.request);
    let handle = active_handles
        .next()
        .expect("single active request before driving to Decode");
    assert!(
        active_handles.next().is_none(),
        "drive_single_to_decode_with_token requires exactly one active request"
    );
    let mut sampled = false;
    for _ in 0..32 {
        if worker.scheduler.request(handle).unwrap().phase == RequestPhase::Decode {
            assert!(
                sampled,
                "request reached Decode without executing an initial sampling step"
            );
            return handle;
        }
        let step = worker
            .plan_at(now)
            .unwrap()
            .0
            .expect("pre-decode step while driving request to Decode");
        assert!(
            matches!(
                step.kind,
                GraphKind::Init
                    | GraphKind::Restore
                    | GraphKind::Prefill
                    | GraphKind::TerminalPrefill
                    | GraphKind::ScoredPrefill
                    | GraphKind::Resume
                    | GraphKind::Snapshot
                    | GraphKind::Vision
            ),
            "unexpected pre-decode graph kind {:?}",
            step.kind
        );
        assert_eq!(step.lanes.len(), 1);
        assert_eq!(step.lanes[0].request, handle);
        *seq += 1;
        worker.reserve_and_pack(&step, Fence(*seq)).unwrap();
        let live = worker.scheduler.request(handle).unwrap();
        if qos::step_lane_samples(&step, 0, live) {
            assert!(
                !sampled,
                "expected a single initial sampling step before Decode"
            );
            sampled = true;
            complete_step_with_tokens_and_logprobs(
                worker,
                &step,
                *seq,
                &[(handle.slot as usize, vec![prefill_token], 1)],
                include_logprobs,
                now,
            );
        } else {
            complete_step_with_tokens_and_logprobs(worker, &step, *seq, &[], false, now);
        }
    }
    panic!("request did not reach RequestPhase::Decode within 32 steps");
}

#[test]
fn live_and_drain_text_stops_bill_ignore_eos_tokens_with_and_without_held_prefix() {
    let fixture = byte_fallback_fixture();
    let eos = fixture.config.eos_token_ids[0];
    let tok_before = 0u32;
    let tok_x = 8u32;
    let tok_st = 9u32;
    let tok_op = 10u32;
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    worker.scheduler.enable_speculation(&[1, 4]).unwrap();
    worker.scheduler.fixed_speculative_width(Some(4)).unwrap();
    let t0 = Instant::now();
    let mut seq = 0u64;

    // 1. Live ignore_eos=true + stop_strings=["STOP"] + logprobs=false:
    //    bare silent EOS charges 1 (500ms at 2 tps) without emitting extra protocol pieces.
    let g1 = paced_grant(1, 2, t0);
    let (mut req1, mut gen1) = incoming_with_qos(&fixture, vec![tok_before], 16, g1.clone(), 0, Some(t0));
    req1.prompt.stop_strings = vec!["STOP".into()];
    req1.prompt.ignore_eos = true;
    worker.enqueue_at(vec![req1], t0);
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    let h1 = drive_single_to_decode_with_token(&mut worker, &mut seq, tok_before, false, t0);
    let prefill1_events = drain_events(&mut gen1);
    assert_eq!(prefill1_events.len(), 2);
    assert!(matches!(
        prefill1_events[0],
        GenerationEvent::ObservedToken {
            token,
            timestamp_ns: None,
        } if token == tok_before
    ));
    assert!(matches!(
        &prefill1_events[1],
        GenerationEvent::Protocol(pieces)
            if pieces == &vec![Piece::Token(tok_before), Piece::Text("before".into())]
    ));

    let t1 = t0 + Duration::from_millis(500);
    let step = worker.plan_at(t1).unwrap().0.expect("spec step for bare ignore_eos");
    assert_eq!(step.kind, GraphKind::Speculative);
    seq += 1;
    worker.reserve_and_pack(&step, Fence(seq)).unwrap();
    complete_step_with_tokens_and_logprobs(
        &mut worker,
        &step,
        seq,
        &[(h1.slot as usize, vec![eos], 1)],
        false,
        t1,
    );
    assert_eq!(
        worker.qos.as_ref().unwrap().table.next_eligible(&g1, t1),
        t1 + Duration::from_millis(500),
        "live ignore_eos=true EOS with stop_strings must bill 1 token"
    );
    let events = drain_events(&mut gen1);
    assert_eq!(
        events.len(),
        1,
        "non-logprob silent EOS must emit only ObservedToken and no protocol pieces"
    );
    assert!(matches!(
        events[0],
        GenerationEvent::ObservedToken {
            token,
            timestamp_ns: None,
        } if token == eos
    ));

    // Held prefix "ST" + silent EOS + "x" releases all 3 billable tokens (1500ms at 2 tps)
    // while emitting only the ordinary non-logprob pieces for "ST" and "x".
    let t2 = t1 + Duration::from_millis(500);
    let step = worker.plan_at(t2).unwrap().0.expect("spec step for ST+eos+x");
    assert_eq!(step.kind, GraphKind::Speculative);
    seq += 1;
    worker.reserve_and_pack(&step, Fence(seq)).unwrap();
    complete_step_with_tokens_and_logprobs(
        &mut worker,
        &step,
        seq,
        &[(h1.slot as usize, vec![tok_st, eos, tok_x], 1)],
        false,
        t2,
    );
    assert_eq!(
        worker.qos.as_ref().unwrap().table.next_eligible(&g1, t2),
        t2 + Duration::from_millis(1500)
    );
    let proto: Vec<Piece> = drain_events(&mut gen1)
        .into_iter()
        .filter_map(|ev| match ev {
            GenerationEvent::Protocol(pieces) => Some(pieces),
            _ => None,
        })
        .flatten()
        .collect();
    assert_eq!(
        proto,
        vec![
            Piece::Token(tok_st),
            Piece::Text("ST".into()),
            Piece::Token(tok_x),
            Piece::Text("x".into()),
        ]
    );

    // Held prefix "ST" + silent EOS + "OP" + surplus "x" matches "STOP" -> 0 tokens billed.
    let t3 = t2 + Duration::from_millis(1500);
    let step = worker.plan_at(t3).unwrap().0.expect("spec step for ST+eos+OP+x");
    assert_eq!(step.kind, GraphKind::Speculative);
    seq += 1;
    worker.reserve_and_pack(&step, Fence(seq)).unwrap();
    complete_step_with_tokens_and_logprobs(
        &mut worker,
        &step,
        seq,
        &[(h1.slot as usize, vec![tok_st, eos, tok_op, tok_x], 1)],
        false,
        t3,
    );
    assert_eq!(
        worker.qos.as_ref().unwrap().table.next_eligible(&g1, t3),
        t3,
        "stop match over held ST+eos+OP must discard all four tokens"
    );
    assert!(worker.active.iter().all(Option::is_none));

    // 2. Live ignore_eos=true + stop_strings=["STOP"] + logprobs=true:
    //    preserves silent Piece::Logprob delivery and charges 1 token.
    let g2 = paced_grant(2, 2, t0);
    let (mut req2, mut gen2) =
        incoming_with_qos(&fixture, vec![tok_before], 16, g2.clone(), 0, Some(t0));
    req2.prompt.stop_strings = vec!["STOP".into()];
    req2.prompt.ignore_eos = true;
    req2.prompt.logprobs = true;
    worker.enqueue_at(vec![req2], t0);
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    let h2 = drive_single_to_decode_with_token(&mut worker, &mut seq, tok_before, true, t0);
    let prefill2_events = drain_events(&mut gen2);
    assert_eq!(prefill2_events.len(), 2);
    assert!(matches!(
        prefill2_events[0],
        GenerationEvent::ObservedToken {
            token,
            timestamp_ns: None,
        } if token == tok_before
    ));
    let GenerationEvent::Protocol(prefill2_pieces) = &prefill2_events[1] else {
        panic!("expected logprob protocol pieces from prefill, got {:?}", prefill2_events[1]);
    };
    assert_eq!(prefill2_pieces.len(), 3);
    assert!(matches!(
        prefill2_pieces[0],
        Piece::Logprob(ref entry) if !entry.silent && entry.value.token == tok_before
    ));
    assert_eq!(prefill2_pieces[1], Piece::Token(tok_before));
    assert_eq!(prefill2_pieces[2], Piece::Text("before".into()));

    let t4 = t0 + Duration::from_millis(500);
    let step = worker.plan_at(t4).unwrap().0.expect("logprob ignore_eos step");
    assert_eq!(step.kind, GraphKind::Speculative);
    seq += 1;
    worker.reserve_and_pack(&step, Fence(seq)).unwrap();
    complete_step_with_tokens_and_logprobs(
        &mut worker,
        &step,
        seq,
        &[(h2.slot as usize, vec![eos], 1)],
        true,
        t4,
    );
    assert_eq!(
        worker.qos.as_ref().unwrap().table.next_eligible(&g2, t4),
        t4 + Duration::from_millis(500)
    );
    let lp_events = drain_events(&mut gen2);
    assert_eq!(lp_events.len(), 2);
    assert!(matches!(
        lp_events[0],
        GenerationEvent::ObservedToken {
            token,
            timestamp_ns: None,
        } if token == eos
    ));
    let GenerationEvent::Protocol(lp_pieces) = &lp_events[1] else {
        panic!("expected protocol pieces for logprob ignore_eos token, got {:?}", lp_events[1]);
    };
    assert_eq!(lp_pieces.len(), 2);
    assert!(matches!(
        lp_pieces[0],
        Piece::Logprob(ref entry) if entry.silent && entry.value.token == eos
    ));
    assert_eq!(lp_pieces[1], Piece::Text(String::new()));
    assert!(
        !lp_pieces
            .iter()
            .any(|piece| matches!(piece, Piece::Token(_))),
        "silent ignored EOS with logprobs must not inject Piece::Token into protocol"
    );
    gen2.cancel();
    assert_eq!(
        worker.drain_and_reap_at(t4).unwrap(),
        ControlFlow::Continue(true)
    );

    // 3. Disconnected post-cancel drain with ignore_eos=true + stop_strings=["STOP"]:
    //    bare [eos] bills 1; [ST, eos, x] bills 3; [ST, eos, OP, x] bills 0.
    for (idx, (burst, expected_tokens)) in [
        (vec![eos], 1usize),
        (vec![tok_st, eos, tok_x], 3usize),
        (vec![tok_st, eos, tok_op, tok_x], 0usize),
    ]
    .into_iter()
    .enumerate()
    {
        let g = paced_grant(10 + idx as u8, 2, t0);
        let (mut req, gen_handle) =
            incoming_with_qos(&fixture, vec![tok_before], 16, g.clone(), 0, Some(t0));
        req.prompt.stop_strings = vec!["STOP".into()];
        req.prompt.ignore_eos = true;
        worker.enqueue_at(vec![req], t0);
        assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
        let h = drive_single_to_decode_with_token(&mut worker, &mut seq, tok_before, false, t0);
        let t_step = t0 + Duration::from_millis(500);
        let step = worker.plan_at(t_step).unwrap().0.expect("drain spec step");
        assert_eq!(step.kind, GraphKind::Speculative);
        seq += 1;
        worker.reserve_and_pack(&step, Fence(seq)).unwrap();
        let live = worker.scheduler.request(h).unwrap();
        let consumed_before = live.consumed_tokens;
        let generated_before = live.generated_tokens;

        gen_handle.cancel();
        assert_eq!(
            worker.drain_and_reap_at(t_step).unwrap(),
            ControlFlow::Continue(true)
        );
        complete_retired_step(
            &mut worker,
            h,
            step.kind,
            step.token_capacity,
            step.lanes[0].tokens,
            seq,
            consumed_before,
            generated_before,
            &burst,
            1,
            t_step,
        );
        assert_eq!(
            worker.qos.as_ref().unwrap().table.next_eligible(&g, t_step),
            t_step + Duration::from_millis(expected_tokens as u64 * 500),
            "post-cancel drain burst #{idx} must bill {expected_tokens} token(s)"
        );
    }

    // 4. Control: ignore_eos=false terminating EOS with stop_strings=["STOP"] flushes held "ST" (1)
    //    and appends Piece::Token(eos) without billing EOS.
    let g_term = paced_grant(20, 2, t0);
    let (mut req_term, mut gen_term) =
        incoming_with_qos(&fixture, vec![tok_before], 16, g_term.clone(), 0, Some(t0));
    req_term.prompt.stop_strings = vec!["STOP".into()];
    worker.enqueue_at(vec![req_term], t0);
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    let h_term = drive_single_to_decode_with_token(&mut worker, &mut seq, tok_before, false, t0);
    let term_prefill_events = drain_events(&mut gen_term);
    assert_eq!(term_prefill_events.len(), 2);
    assert!(matches!(
        term_prefill_events[0],
        GenerationEvent::ObservedToken {
            token,
            timestamp_ns: None,
        } if token == tok_before
    ));
    assert!(matches!(
        &term_prefill_events[1],
        GenerationEvent::Protocol(pieces)
            if pieces == &vec![Piece::Token(tok_before), Piece::Text("before".into())]
    ));
    let t_term = t0 + Duration::from_millis(500);
    let step = worker.plan_at(t_term).unwrap().0.expect("terminating eos step");
    assert_eq!(step.kind, GraphKind::Speculative);
    seq += 1;
    worker.reserve_and_pack(&step, Fence(seq)).unwrap();
    complete_step_with_tokens_and_logprobs(
        &mut worker,
        &step,
        seq,
        &[(h_term.slot as usize, vec![tok_st, eos], 2)],
        false,
        t_term,
    );
    // "ST" is still held until publish_at finishes the stream.
    assert_eq!(
        worker.qos.as_ref().unwrap().table.next_eligible(&g_term, t_term),
        t_term
    );
    if worker.scheduler.request(h_term).unwrap().phase == RequestPhase::Snapshot {
        let snap = worker.plan_at(t_term).unwrap().0.unwrap();
        assert_eq!(snap.kind, GraphKind::Snapshot);
        seq += 1;
        worker.reserve_and_pack(&snap, Fence(seq)).unwrap();
        complete_step_with_tokens_and_logprobs(&mut worker, &snap, seq, &[], false, t_term);
    }
    assert!(worker.publish_at(t_term).unwrap());
    assert_eq!(
        worker.qos.as_ref().unwrap().table.next_eligible(&g_term, t_term),
        t_term + Duration::from_millis(500),
        "terminating EOS must bill only held ST (1), never EOS"
    );
    let term_events = drain_events(&mut gen_term);
    let term_pieces: Vec<Piece> = term_events
        .iter()
        .filter_map(|ev| match ev {
            GenerationEvent::Protocol(pieces) => Some(pieces.clone()),
            _ => None,
        })
        .flatten()
        .collect();
    assert_eq!(
        term_pieces,
        vec![Piece::Token(tok_st), Piece::Text("ST".into()), Piece::Token(eos)]
    );
}

#[test]
fn live_and_drain_text_stops_charge_all_prefix_tokens_in_clipped_utf8_span() {
    let fixture = byte_fallback_fixture();
    let tok_before = 0u32;
    let tok_end_after = 1u32;
    let tok_e4 = 2u32;
    let tok_b8 = 3u32;
    let tok_96 = 4u32;
    let tok_x = 8u32;
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    worker.scheduler.enable_speculation(&[1, 4]).unwrap();
    worker.scheduler.fixed_speculative_width(Some(4)).unwrap();
    let t0 = Instant::now();
    let mut seq = 0u64;

    // Live: [<0xE4>, <0xB8>, "ENDafter", "x"] decodes via ByteFallback to "\u{fffd}\u{fffd}ENDafter"
    // (one U+FFFD per invalid fallback byte). Stop "END" clips at byte 6, so both UTF-8 prefix
    // tokens (<0xE4>, <0xB8>) must bill (2 = 1000ms) with 0 charge for clipped "ENDafter".
    let g_live = paced_grant(30, 2, t0);
    let (mut req_live, mut gen_live) =
        incoming_with_qos(&fixture, vec![tok_before], 16, g_live.clone(), 0, Some(t0));
    req_live.prompt.stop_strings = vec!["END".into()];
    worker.enqueue_at(vec![req_live], t0);
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    let h_live = drive_single_to_decode_with_token(&mut worker, &mut seq, tok_before, false, t0);
    let _ = drain_events(&mut gen_live);
    let t1 = t0 + Duration::from_millis(500);
    let step = worker.plan_at(t1).unwrap().0.expect("live utf8 clip step");
    assert_eq!(step.kind, GraphKind::Speculative);
    seq += 1;
    worker.reserve_and_pack(&step, Fence(seq)).unwrap();
    complete_step_with_tokens_and_logprobs(
        &mut worker,
        &step,
        seq,
        &[(
            h_live.slot as usize,
            vec![tok_e4, tok_b8, tok_end_after, tok_x],
            1,
        )],
        false,
        t1,
    );
    assert_eq!(
        worker.qos.as_ref().unwrap().table.next_eligible(&g_live, t1),
        t1 + Duration::from_secs(1),
        "live clipped 2-token UTF-8 prefix before END must bill 2 tokens"
    );
    let events = drain_events(&mut gen_live);
    assert!(events.iter().any(|ev| matches!(
        ev,
        GenerationEvent::Protocol(pieces) if pieces == &[Piece::Text("\u{fffd}\u{fffd}".into())]
    )));
    assert!(events.iter().any(|ev| matches!(
        ev,
        GenerationEvent::Finished {
            reason: "stop",
            termination: Termination::UserStop,
            stop_sequence: Some(stop),
            ..
        } if stop == "END"
    )));

    // Post-cancel drain: identical [<0xE4>, <0xB8>, "ENDafter", "x"] burst charges 2 tokens (1000ms).
    let g_drain = paced_grant(31, 2, t0);
    let (mut req_drain, gen_drain) =
        incoming_with_qos(&fixture, vec![tok_before], 16, g_drain.clone(), 0, Some(t0));
    req_drain.prompt.stop_strings = vec!["END".into()];
    worker.enqueue_at(vec![req_drain], t0);
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    let h_drain = drive_single_to_decode_with_token(&mut worker, &mut seq, tok_before, false, t0);
    let step = worker.plan_at(t1).unwrap().0.expect("drain utf8 clip step");
    assert_eq!(step.kind, GraphKind::Speculative);
    seq += 1;
    worker.reserve_and_pack(&step, Fence(seq)).unwrap();
    let live = worker.scheduler.request(h_drain).unwrap();
    let (consumed_before, generated_before) = (live.consumed_tokens, live.generated_tokens);
    gen_drain.cancel();
    assert_eq!(
        worker.drain_and_reap_at(t1).unwrap(),
        ControlFlow::Continue(true)
    );
    complete_retired_step(
        &mut worker,
        h_drain,
        step.kind,
        step.token_capacity,
        step.lanes[0].tokens,
        seq,
        consumed_before,
        generated_before,
        &[tok_e4, tok_b8, tok_end_after, tok_x],
        1,
        t1,
    );
    assert_eq!(
        worker.qos.as_ref().unwrap().table.next_eligible(&g_drain, t1),
        t1 + Duration::from_secs(1),
        "drain clipped 2-token UTF-8 prefix before END must bill 2 tokens"
    );

    // Valid 3-byte UTF-8 char ("世" = <0xE4><0xB8><0x96>) followed by "ENDafter":
    // stop "END" charges 3 (all 3 byte tokens of "世"); stop "世END" charges 0.
    for (idx, (stop_str, expected_tokens)) in [("END", 3usize), ("世END", 0usize)]
        .into_iter()
        .enumerate()
    {
        let g = paced_grant(32 + idx as u8, 2, t0);
        let (mut req, _gen) =
            incoming_with_qos(&fixture, vec![tok_before], 16, g.clone(), 0, Some(t0));
        req.prompt.stop_strings = vec![stop_str.into()];
        worker.enqueue_at(vec![req], t0);
        assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
        let h = drive_single_to_decode_with_token(&mut worker, &mut seq, tok_before, false, t0);
        let step = worker.plan_at(t1).unwrap().0.expect("valid 3-byte utf8 step");
        assert_eq!(step.kind, GraphKind::Speculative);
        seq += 1;
        worker.reserve_and_pack(&step, Fence(seq)).unwrap();
        complete_step_with_tokens_and_logprobs(
            &mut worker,
            &step,
            seq,
            &[(h.slot as usize, vec![tok_e4, tok_b8, tok_96, tok_end_after], 1)],
            false,
            t1,
        );
        assert_eq!(
            worker.qos.as_ref().unwrap().table.next_eligible(&g, t1),
            t1 + Duration::from_millis(expected_tokens as u64 * 500),
            "stop {stop_str:?} over 3-byte UTF-8 + ENDafter must bill {expected_tokens}"
        );
    }
}

#[test]
fn post_cancel_drain_preserves_held_text_stop_markers_across_completion_records() {
    let mut fixture = byte_fallback_fixture();
    fixture.config.speculative_widths = vec![];
    fixture.config.speculative_fixed_width = None;
    let tok_before = 0u32;
    let tok_x = 8u32;
    let tok_st = 9u32;
    let tok_op = 10u32;
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    worker
        .scheduler
        .configure_policy(crate::scheduler::PolicyConfig::throughput())
        .unwrap();
    let mut graphs = crate::model::testing::manifest(&fixture.config).graphs;
    graphs.retain(|g| g.kind != GraphKind::Decode || g.batch_capacity == 1);
    for graph in &mut graphs {
        graph.estimated_duration_ns = match graph.kind {
            GraphKind::Decode => 10_000_000_000,
            _ => 100_000,
        };
    }
    worker
        .scheduler
        .advance_to(crate::server::observation::monotonic_ns())
        .unwrap();
    worker.scheduler.measured_graph_durations(&graphs).unwrap();
    let t0 = Instant::now();
    let mut seq = 0u64;

    // Two pipelined Decode frames both in flight on cancel:
    // Case A: frame 1 emits "ST" (held), frame 2 emits "OP" (matches "STOP") -> 0 total billed.
    // Case B: frame 1 emits "ST" (held), frame 2 emits "x" (breaks stop) -> 2 total billed.
    for (idx, (second_token, expected_total)) in [(tok_op, 0usize), (tok_x, 2usize)]
        .into_iter()
        .enumerate()
    {
        let subject = 40 + idx as u8;
        // Start unthrottled under rev 1 so two Decode frames pipeline cleanly.
        let rev1 = grant(subject, "flash", 1, Lane::Default);
        let (mut req, gen_req) =
            incoming_with_qos(&fixture, vec![tok_before], 16, rev1, 0, Some(t0));
        req.prompt.stop_strings = vec!["STOP".into()];
        worker.enqueue_at(vec![req], t0);
        assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
        let h = drive_single_to_decode_with_token(&mut worker, &mut seq, tok_before, false, t0);

        let d1 = worker.plan_at(t0).unwrap().0.expect("pipelined Decode #1");
        assert_eq!(d1.kind, GraphKind::Decode);
        seq += 1;
        let seq1 = seq;
        worker.reserve_and_pack(&d1, Fence(seq1)).unwrap();

        let d2 = worker.plan_at(t0).unwrap().0.expect("pipelined Decode #2");
        assert_eq!(d2.kind, GraphKind::Decode);
        seq += 1;
        let seq2 = seq;
        worker.reserve_and_pack(&d2, Fence(seq2)).unwrap();

        // Activate rev 2 (2 tps) via a cancelled carrier while both Decode frames are in flight.
        let mut rev2 = grant(subject, "flash", 2, Lane::Default);
        rev2.rolling = Some(Window {
            tps: 2,
            until: t0 + Duration::from_secs(60),
        });
        let (carrier, g_carrier) =
            incoming_with_qos(&fixture, vec![tok_before], 2, rev2.clone(), 0, Some(t0));
        worker.enqueue_at(vec![carrier], t0);
        g_carrier.cancel();
        assert_eq!(
            worker.drain_and_reap_at(t0).unwrap(),
            ControlFlow::Continue(true)
        );

        let live = worker.scheduler.request(h).unwrap();
        let (consumed_before, generated_before) = (live.consumed_tokens, live.generated_tokens);
        gen_req.cancel();
        assert_eq!(
            worker.drain_and_reap_at(t0).unwrap(),
            ControlFlow::Continue(true)
        );
        assert_eq!(worker.qos.as_ref().unwrap().retiring.len(), 1);

        // Drain frame 1 ("ST", status=1): holds prefix, charges 0, retiring remains active.
        complete_retired_step(
            &mut worker,
            h,
            GraphKind::Decode,
            1,
            1,
            seq1,
            consumed_before,
            generated_before,
            &[tok_st],
            1,
            t0,
        );
        assert_eq!(worker.qos.as_ref().unwrap().retiring.len(), 1);
        assert_eq!(
            worker.qos.as_ref().unwrap().table.next_eligible(&rev2, t0),
            t0
        );

        // Drain frame 2: resolves held "ST" from frame 1 across the completion boundary.
        complete_retired_step(
            &mut worker,
            h,
            GraphKind::Decode,
            1,
            1,
            seq2,
            consumed_before + 1,
            generated_before + 1,
            &[second_token],
            1,
            t0,
        );
        assert!(worker.qos.as_ref().unwrap().retiring.is_empty());
        assert_eq!(
            worker.qos.as_ref().unwrap().table.next_eligible(&rev2, t0),
            t0 + Duration::from_millis(expected_total as u64 * 500),
            "pipelined held-stop drain case #{idx} must bill {expected_total}"
        );
    }

    // Case C: zero-new-token terminal drain record (status=2, generated_tokens == prev) flushes
    // a previously held "ST" stop prefix across completion records instead of returning 0 early.
    let mut text_stops = crate::server::stops::TextStops::new(
        &fixture.frontend,
        vec!["STOP".into()],
    )
    .unwrap();
    let (_, matched, initial) = text_stops.push_billable(tok_st, true).unwrap();
    assert!(!matched);
    assert_eq!(initial, 0);
    let mut retiring = qos::RetiringQos {
        handle: RequestHandle { slot: 0, generation: 1 },
        grant: paced_grant(49, 2, t0),
        through: Fence(2),
        sampling_through: Some(Fence(2)),
        accounted_generated_tokens: 1,
        async_grammar: false,
        acceptor: Some(qos::DrainAcceptor {
            tml_guard: None,
            grammar: None,
            reasoning: None,
            stops: crate::server::stops::TokenStops::new(vec![], 64).unwrap(),
            text_stops: Some(text_stops),
            ignore_eos: false,
            logprobs: false,
            one_shot_mask_active: false,
            max_new_tokens: 4,
            prompt_tokens: 1,
            max_sequence_tokens: 128,
            reasoning_cut_after: None,
            can_toggle_in_place: true,
        }),
    };
    let terminal_zero_delta = CompletionRecord {
        generation: 1,
        submission_sequence: 2,
        consumed_tokens: 2,
        generated_tokens: 1,
        token_id: -1,
        status: 2,
        ..Default::default()
    };
    assert_eq!(
        retiring
            .consume_drained_tokens(
                Fence(2),
                &terminal_zero_delta,
                None,
                &fixture.config.eos_token_ids,
                fixture.config.contract.vocabulary,
            )
            .unwrap(),
        1,
        "status=2 drain with 0 new tokens must still flush held billable prefix"
    );
    assert!(retiring.acceptor.is_none());
}

#[test]
fn post_cancel_drain_one_shot_park_and_async_grammar_settle_accurately() {
    let mut fixture = Fixture::reasoning();
    fixture.config.speculative_widths = vec![1, 4];
    fixture.config.speculative_fixed_width = Some(4);
    let tok_a = fixture.frontend.tokenizer().token_to_id("a").unwrap();
    let tok_b = fixture.frontend.tokenizer().token_to_id("b").unwrap();
    let tok_d = fixture.frontend.tokenizer().token_to_id("d").unwrap();
    let vocab = fixture.config.contract.vocabulary;
    let delimiters = crate::model::reasoning_delimiter_tokens(
        &fixture.frontend,
        &fixture.config.contract.frontend,
    )
    .unwrap();
    let compiler = GrammarCompiler::new(
        fixture.frontend.tokenizer(),
        vocab,
        &fixture.config.eos_token_ids,
        &delimiters,
    )
    .unwrap();
    let make_grammar = || compiler.compile_lark_in(r#"start: "a" "b""#, None).unwrap();
    let make_three_step_grammar = || compiler.compile_lark_in(r#"start: "a" "b" "d""#, None).unwrap();
    let mask_allows = |mask: &[i32], token: u32| -> bool {
        let word = mask[(token as usize) / 32] as u32;
        ((word >> (token % 32)) & 1) != 0
    };
    let mask_words = vocab.div_ceil(32);

    let (_sender, receiver) = mpsc::channel();
    let mut manifest = crate::model::testing::manifest(&fixture.config);
    for graph in &mut manifest.graphs {
        if matches!(
            graph.kind,
            GraphKind::Prefill
                | GraphKind::TerminalPrefill
                | GraphKind::Resume
                | GraphKind::Decode
                | GraphKind::Speculative
                | GraphKind::Mixed
        ) {
            graph.grammar_delivery = true;
        }
    }
    let scheduler = RequestScheduler::new(
        fixture.config.identity,
        fixture.config.limits,
        crate::model::scheduler_capabilities_with_manifest(&fixture.config, &manifest).unwrap(),
    )
    .unwrap();
    let (_admin_tx, admin_rx) = mpsc::channel();
    let mut worker = Worker::new(
        &fixture.config,
        &fixture.frontend,
        &fixture.stop,
        &fixture.metrics,
        scheduler,
        receiver,
        admin_rx,
        Arc::new(Mutex::new(None)),
        Arc::new(Mutex::new(crate::execution::SleepStatus::default())),
        4,
    );
    worker.inputs = Some(crate::model::Inputs::new(&fixture.config, &manifest).unwrap());
    worker
        .scheduler
        .configure_policy(crate::scheduler::PolicyConfig::throughput())
        .unwrap();
    worker.scheduler.enable_speculation(&[1, 4]).unwrap();
    worker.scheduler.fixed_speculative_width(Some(4)).unwrap();
    // Single-lane speculative verifier keeps sibling ready while target runs alone.
    worker.scheduler.speculative_graphs(&[(1, 4)]).unwrap();
    let mut graphs = manifest.graphs.clone();
    graphs.retain(|g| g.kind != GraphKind::Decode || g.batch_capacity == 1);
    for graph in &mut graphs {
        graph.estimated_duration_ns = match graph.kind {
            GraphKind::Speculative | GraphKind::Decode => 10_000_000_000,
            _ => 100_000,
        };
    }
    worker
        .scheduler
        .advance_to(crate::server::observation::monotonic_ns())
        .unwrap();
    worker.scheduler.measured_graph_durations(&graphs).unwrap();
    let controller = crate::grammar_delivery::Controller::new_for_test(
        crate::grammar_delivery::Descriptor {
            mailbox_buffer: "grammar_proposal_mailbox".into(),
            row_mask_index_buffer: "grammar_row_mask_index".into(),
            masks_buffer: "grammar_masks".into(),
            ready_event: "grammar_ready".into(),
            max_packed_rows: 16,
            mask_words,
            commit_token_capacity: fixture.config.completion_token_capacity,
            readiness_interval: None,
        },
        fixture.config.limits.request_capacity(),
        fixture.config.completion_token_capacity,
    )
    .unwrap();
    worker.grammar_delivery = Some(controller.clone());
    worker.async_grammar_covers_standard = true;
    worker.can_toggle_grammar_in_place = false;
    let t0 = Instant::now();
    let mut seq = 0u64;

    // Case 1a: Cancel an `async_grammar` request mid-flight with a sibling on the same scope
    // (2 tps): drain_and_reap MUST keep `(slot, generation)` registered in `grammar_delivery`
    // while `RetiringQos` is still in flight so mid-graph masking stays enforced, legal
    // post-"a" drain `[tok_b]` bills exact 1 token (500ms), and the slot unregisters
    // immediately once `completed` reaches `entry.through`.
    let g_sib = grant(50, "flash", 1, Lane::Default);
    let mut g_req = grant(50, "flash", 1, Lane::Vip);
    g_req.nonce = [51; 16];
    let (sib, _g_sib_handle) = incoming_with_qos(&fixture, vec![tok_b], 16, g_sib, 0, Some(t0));
    let (mut req, g_req_handle) = incoming_with_qos(&fixture, vec![tok_a], 16, g_req, 0, Some(t0));
    req.prompt.grammar = Some(make_grammar());

    worker.enqueue_at(vec![sib], t0);
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    let _h_sib = drive_single_to_decode_with_token(&mut worker, &mut seq, tok_a, false, t0);

    worker.enqueue_at(vec![req], t0);
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    let h_req_init = active_handle_for_prompt(&worker, tok_a).unwrap();
    assert!(
        worker.active[h_req_init.slot as usize]
            .as_ref()
            .unwrap()
            .async_grammar,
        "grammar request must bind async_grammar when standard async coverage is enabled"
    );
    assert_ne!(
        controller.active_slot_mask() & (1u64 << h_req_init.slot),
        0,
        "async grammar slot must be registered in controller"
    );
    let mut vip_reached_decode = false;
    for _ in 0..32 {
        let h_req = active_handle_for_prompt(&worker, tok_a).unwrap();
        if worker.scheduler.request(h_req).unwrap().phase == RequestPhase::Decode {
            vip_reached_decode = true;
            break;
        }
        let step = worker.plan_at(t0).unwrap().0.unwrap();
        seq += 1;
        worker.reserve_and_pack(&step, Fence(seq)).unwrap();
        let mut toks = Vec::new();
        for (row, lane) in step.lanes.iter().enumerate() {
            let live = worker.scheduler.request(lane.request).unwrap();
            if qos::step_lane_samples(&step, row, live) {
                toks.push((lane.request.slot as usize, vec![tok_a], 1));
            }
        }
        complete_step_with_tokens_and_logprobs(&mut worker, &step, seq, &toks, false, t0);
    }
    assert!(vip_reached_decode, "VIP async_grammar request must reach Decode within 32 steps");

    // Activate rev 2 (2 tps) on scope 50 before req's speculative step.
    let mut rev2 = grant(50, "flash", 2, Lane::Default);
    rev2.rolling = Some(Window {
        tps: 2,
        until: t0 + Duration::from_secs(60),
    });
    let (carrier, g_carrier) =
        incoming_with_qos(&fixture, vec![tok_d], 2, rev2.clone(), 0, Some(t0));
    worker.enqueue_at(vec![carrier], t0);
    g_carrier.cancel();
    assert_eq!(
        worker.drain_and_reap_at(t0).unwrap(),
        ControlFlow::Continue(true)
    );

    // VIP async_grammar request runs alone on the single-lane speculative graph; cancel mid-flight.
    let step = worker.plan_at(t0).unwrap().0.expect("VIP req speculative step");
    assert_eq!(step.kind, GraphKind::Speculative);
    assert!(step.lanes[0].tokens >= 2);
    assert_eq!(step_lanes_prompt_tags(&worker, &step), vec![tok_a]);
    let h_req = active_handle_for_prompt(&worker, tok_a).unwrap();
    seq += 1;
    worker.reserve_and_pack(&step, Fence(seq)).unwrap();
    let live = worker.scheduler.request(h_req).unwrap();
    let (consumed_before, generated_before) = (live.consumed_tokens, live.generated_tokens);

    g_req_handle.cancel();
    assert_eq!(
        worker.drain_and_reap_at(t0).unwrap(),
        ControlFlow::Continue(true)
    );
    // (a) Retiring async_grammar slot MUST stay registered while in flight so mid-graph
    //     masking cannot drop to unconstrained on draining frames.
    assert_ne!(
        controller.active_slot_mask() & (1u64 << h_req.slot),
        0,
        "retiring async_grammar slot must remain registered in grammar_delivery while in flight"
    );
    let (_, post_a_mask) = controller
        .probe_slot_mask_for_test(h_req.slot as usize, h_req.generation)
        .expect("retiring async_grammar slot must retain constrained mask");
    assert!(
        mask_allows(&post_a_mask, tok_b) && !mask_allows(&post_a_mask, tok_a),
        "post-\"a\" retiring mask must allow only \"b\" and disallow \"a\""
    );
    // Retiring sampling flight blocks sibling before drain completes.
    assert!(worker.plan_at(t0).unwrap().0.is_none());

    // (c) Legal post-"a" drain `[tok_b]` bills exact 1 token (500 ms).
    let drain_toks: &[u32] = &[tok_b];
    let expected_ms = 500u64;
    complete_retired_step(
        &mut worker,
        h_req,
        step.kind,
        step.token_capacity,
        step.lanes[0].tokens,
        seq,
        consumed_before,
        generated_before,
        drain_toks,
        1,
        t0,
    );
    assert!(worker.qos.as_ref().unwrap().retiring.is_empty());
    // (d) Slot unregisters immediately once `completed` reaches `entry.through`.
    assert_eq!(
        controller.active_slot_mask() & (1u64 << h_req.slot),
        0,
        "retiring async_grammar slot must unregister once completed reaches entry.through"
    );
    assert_eq!(
        worker.qos.as_ref().unwrap().table.next_eligible(&rev2, t0),
        t0 + Duration::from_millis(expected_ms),
        "legal post-\"a\" async_grammar drain [tok_b] must bill exact 1 token (500 ms)"
    );
    assert!(
        worker
            .plan_at(t0 + Duration::from_millis(expected_ms - 1))
            .unwrap()
            .0
            .is_none()
    );
    let sib_step = worker
        .plan_at(t0 + Duration::from_millis(expected_ms))
        .unwrap()
        .0
        .expect("sibling resumes at exact debt expiry");
    assert_eq!(step_lanes_prompt_tags(&worker, &sib_step), vec![tok_b]);
    _g_sib_handle.cancel();
    assert_eq!(
        worker
            .drain_and_reap_at(t0 + Duration::from_millis(expected_ms))
            .unwrap(),
        ControlFlow::Continue(true)
    );

    // Case 1b: (b) 2-frame pipelined `async_grammar` drain (`start: "a" "b" "d"`):
    // Start unthrottled on scope 51 so two frames pipeline in flight (`seq1`, `seq2`).
    // After cancel, slot stays registered across frame 1, `confirm_committed` advances
    // the evaluator from post-"a" -> post-"ab" so frame 2 retains its constrained mask
    // allowing `"d"`, bills exact 1 token per frame (1000 ms total), and unregisters at `seq2`.
    let t_pipe = t0 + Duration::from_millis(expected_ms);
    let g_pipe_rev1 = grant(51, "flash", 1, Lane::Default);
    let (mut req_pipe, gen_pipe) =
        incoming_with_qos(&fixture, vec![tok_a], 16, g_pipe_rev1, 0, Some(t_pipe));
    req_pipe.prompt.grammar = Some(make_three_step_grammar());
    worker.enqueue_at(vec![req_pipe], t_pipe);
    assert_eq!(worker.admit_at(t_pipe).unwrap(), ControlFlow::Continue(true));
    let h_pipe = drive_single_to_decode_with_token(&mut worker, &mut seq, tok_a, false, t_pipe);
    assert_ne!(
        controller.active_slot_mask() & (1u64 << h_pipe.slot),
        0,
        "2-frame pipelined async_grammar request must register in controller"
    );

    let pipe_step1 = worker.plan_at(t_pipe).unwrap().0.expect("pipelined frame 1");
    seq += 1;
    let pipe_seq1 = seq;
    worker.reserve_and_pack(&pipe_step1, Fence(pipe_seq1)).unwrap();

    let pipe_step2 = worker.plan_at(t_pipe).unwrap().0.expect("pipelined frame 2");
    seq += 1;
    let pipe_seq2 = seq;
    worker.reserve_and_pack(&pipe_step2, Fence(pipe_seq2)).unwrap();

    // Activate rev 2 (2 tps) on scope 51 via a cancelled carrier while both frames are in flight.
    let mut g_pipe_rev2 = grant(51, "flash", 2, Lane::Default);
    g_pipe_rev2.rolling = Some(Window {
        tps: 2,
        until: t_pipe + Duration::from_secs(60),
    });
    let (pipe_carrier, gen_pipe_carrier) =
        incoming_with_qos(&fixture, vec![tok_d], 2, g_pipe_rev2.clone(), 0, Some(t_pipe));
    worker.enqueue_at(vec![pipe_carrier], t_pipe);
    gen_pipe_carrier.cancel();
    assert_eq!(
        worker.drain_and_reap_at(t_pipe).unwrap(),
        ControlFlow::Continue(true)
    );

    let live_pipe = worker.scheduler.request(h_pipe).unwrap();
    let (pipe_consumed_before, pipe_generated_before) =
        (live_pipe.consumed_tokens, live_pipe.generated_tokens);
    gen_pipe.cancel();
    assert_eq!(
        worker.drain_and_reap_at(t_pipe).unwrap(),
        ControlFlow::Continue(true)
    );
    assert_eq!(worker.qos.as_ref().unwrap().retiring.len(), 1);
    assert_ne!(
        controller.active_slot_mask() & (1u64 << h_pipe.slot),
        0,
        "2-frame retiring slot must remain registered before frame 1 drains"
    );
    let (_, pipe_mask_before_f1) = controller
        .probe_slot_mask_for_test(h_pipe.slot as usize, h_pipe.generation)
        .expect("retiring 2-frame slot must retain post-\"a\" mask before frame 1");
    assert!(
        mask_allows(&pipe_mask_before_f1, tok_b)
            && !mask_allows(&pipe_mask_before_f1, tok_a)
            && !mask_allows(&pipe_mask_before_f1, tok_d),
        "before frame 1 drain, mask must allow only \"b\""
    );

    // Frame 1 (`pipe_seq1 < entry.through == pipe_seq2`) drains legal post-"a" `[tok_b]`:
    // calls `confirm_committed` so frame 2 sees the constrained post-"ab" mask allowing `"d"`.
    complete_retired_step(
        &mut worker,
        h_pipe,
        pipe_step1.kind,
        pipe_step1.token_capacity,
        pipe_step1.lanes[0].tokens,
        pipe_seq1,
        pipe_consumed_before,
        pipe_generated_before,
        &[tok_b],
        1,
        t_pipe,
    );
    assert_eq!(worker.qos.as_ref().unwrap().retiring.len(), 1);
    assert_ne!(
        controller.active_slot_mask() & (1u64 << h_pipe.slot),
        0,
        "retiring 2-frame slot must stay registered while frame 2 is still in flight"
    );
    let (applied_seq, pipe_mask_after_f1) = controller
        .probe_slot_mask_for_test(h_pipe.slot as usize, h_pipe.generation)
        .expect("retiring 2-frame slot must retain advanced constrained mask for frame 2");
    assert_eq!(
        applied_seq, pipe_seq1,
        "frame 1 drain must confirm committed tokens to grammar_delivery"
    );
    assert!(
        mask_allows(&pipe_mask_after_f1, tok_d)
            && !mask_allows(&pipe_mask_after_f1, tok_a)
            && !mask_allows(&pipe_mask_after_f1, tok_b),
        "after frame 1 drain [tok_b], constrained mask for frame 2 must allow only \"d\""
    );
    assert_eq!(
        worker.qos.as_ref().unwrap().table.next_eligible(&g_pipe_rev2, t_pipe),
        t_pipe + Duration::from_millis(500),
        "frame 1 drain [tok_b] must bill exact 1 token (500 ms)"
    );

    // Frame 2 (`pipe_seq2 == entry.through`) drains legal post-"ab" `[tok_d]`:
    // bills the second token (1000 ms total) and immediately unregisters the slot.
    complete_retired_step(
        &mut worker,
        h_pipe,
        pipe_step2.kind,
        pipe_step2.token_capacity,
        pipe_step2.lanes[0].tokens,
        pipe_seq2,
        pipe_consumed_before + 1,
        pipe_generated_before + 1,
        &[tok_d],
        1,
        t_pipe,
    );
    assert!(worker.qos.as_ref().unwrap().retiring.is_empty());
    assert_eq!(
        controller.active_slot_mask() & (1u64 << h_pipe.slot),
        0,
        "2-frame retiring slot must unregister immediately when completed reaches entry.through"
    );
    assert_eq!(
        worker.qos.as_ref().unwrap().table.next_eligible(&g_pipe_rev2, t_pipe),
        t_pipe + Duration::from_millis(1000),
        "2-frame pipelined drain [tok_b] + [tok_d] must bill exact 2 tokens (1000 ms)"
    );

    // Case 2: One-shot mask rollback during post-cancel drain excludes trailing burst tokens:
    // active request with `one_shot_mask` cancelled mid-speculative burst [a, b] accepts `a`,
    // triggers one-shot Rollback (`skipped == 1`), bills exact 1 token (500ms) and drops `b`.
    let g_osm = paced_grant(52, 2, t0);
    let (req_osm, gen_osm) =
        incoming_with_qos(&fixture, vec![tok_a], 16, g_osm.clone(), 0, Some(t0));
    worker.enqueue_at(vec![req_osm], t0);
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    let h_osm = drive_single_to_decode_with_token(&mut worker, &mut seq, tok_a, false, t0);
    let t_osm = t0 + Duration::from_millis(500);
    let step = worker.plan_at(t_osm).unwrap().0.expect("one-shot spec step");
    assert_eq!(step.kind, GraphKind::Speculative);
    assert!(step.lanes[0].tokens >= 2);
    worker.active[h_osm.slot as usize]
        .as_mut()
        .unwrap()
        .incoming
        .one_shot_mask = Some(vec![-1i32; mask_words]);
    seq += 1;
    worker.reserve_and_pack(&step, Fence(seq)).unwrap();
    let live = worker.scheduler.request(h_osm).unwrap();
    let (consumed_before, generated_before) = (live.consumed_tokens, live.generated_tokens);
    gen_osm.cancel();
    assert_eq!(
        worker.drain_and_reap_at(t_osm).unwrap(),
        ControlFlow::Continue(true)
    );
    complete_retired_step(
        &mut worker,
        h_osm,
        GraphKind::Speculative,
        step.token_capacity,
        step.lanes[0].tokens,
        seq,
        consumed_before,
        generated_before,
        &[tok_a, tok_b],
        1,
        t_osm,
    );
    assert_eq!(
        worker.qos.as_ref().unwrap().table.next_eligible(&g_osm, t_osm),
        t_osm + Duration::from_millis(500),
        "one-shot mask rollback on drain must bill only token 0 (`a`) and drop trailing `b`"
    );

    // Case 3: Cancel while `pending_one_shot_park.is_some()` and terminal Snapshot is in flight:
    // completing the one-shot token live (`skipped == 0`, `pending == 0`, `can_toggle_in_place = false`)
    // arms `pending_one_shot_park` (billing 1 token = 500ms) and transitions to `Snapshot`.
    // Cancelling while the Snapshot is in flight retains the retiring fence for cap=1 and bills 0.
    let mut rev1_park = grant(55, "flash", 1, Lane::Default);
    rev1_park.max_concurrent = Some(1);
    let (req_park, gen_park) =
        incoming_with_qos(&fixture, vec![tok_a], 16, rev1_park, 0, Some(t0));
    worker.enqueue_at(vec![req_park], t0);
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    let h_park = drive_single_to_decode_with_token(&mut worker, &mut seq, tok_a, false, t0);

    // Queue a cap-blocked waiter on scope 55 (rev 2, cap=1, 2 tps).
    let mut rev2_park = grant(55, "flash", 2, Lane::Default);
    rev2_park.max_concurrent = Some(1);
    rev2_park.rolling = Some(Window {
        tps: 2,
        until: t0 + Duration::from_secs(60),
    });
    rev2_park.nonce = [56; 16];
    let (waiter, _gen_waiter) =
        incoming_with_qos(&fixture, vec![tok_b], 8, rev2_park.clone(), 0, Some(t0));
    worker.enqueue_at(vec![waiter], t0);
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(false));
    assert_eq!(worker.pending.len(), 1);

    // Arm one_shot_mask on the single in-flight decode step (pending == 0 -> OneShotPark).
    let f1 = worker.plan_at(t0).unwrap().0.expect("one-shot frame 1");
    assert_eq!(f1.kind, GraphKind::Speculative);
    worker.active[h_park.slot as usize]
        .as_mut()
        .unwrap()
        .incoming
        .one_shot_mask = Some(vec![-1i32; mask_words]);
    seq += 1;
    let seq1 = seq;
    worker.reserve_and_pack(&f1, Fence(seq1)).unwrap();

    // Complete frame 1 LIVE with 1 token [a]: skipped == 0, pending == 0, can_toggle_in_place = false
    // -> CheckpointPark arms `pending_one_shot_park`, bills 1 token (500ms), and enters Snapshot.
    complete_step_with_tokens_and_logprobs(
        &mut worker,
        &f1,
        seq1,
        &[(h_park.slot as usize, vec![tok_a], 1)],
        false,
        t0,
    );
    assert!(
        worker.active[h_park.slot as usize]
            .as_ref()
            .unwrap()
            .pending_one_shot_park
            .is_some(),
        "single-token one-shot clear must arm pending_one_shot_park when can_toggle_in_place=false"
    );
    assert_eq!(
        worker
            .qos
            .as_ref()
            .unwrap()
            .table
            .next_eligible(&rev2_park, t0),
        t0 + Duration::from_millis(500)
    );

    // Submit the terminal Snapshot step (allowed even while paced because Snapshot does not sample).
    let snap = worker.plan_at(t0).unwrap().0.expect("pending_one_shot_park Snapshot step");
    assert_eq!(snap.kind, GraphKind::Snapshot);
    seq += 1;
    let seq_snap = seq;
    worker.reserve_and_pack(&snap, Fence(seq_snap)).unwrap();

    // Cancel while `pending_one_shot_park.is_some()` and Snapshot is still in flight.
    let live = worker.scheduler.request(h_park).unwrap();
    let (consumed_before, generated_before) = (live.consumed_tokens, live.generated_tokens);
    gen_park.cancel();
    assert_eq!(
        worker.admit_at(t0).unwrap(),
        ControlFlow::Continue(true)
    );
    // Retiring slot still counts toward cap=1, so waiter cannot admit until Snapshot drains.
    assert_eq!(worker.qos.as_ref().unwrap().retiring.len(), 1);
    assert!(worker.qos.as_ref().unwrap().retiring[0].acceptor.is_none());
    assert_eq!(worker.pending.len(), 1);

    // Drain Snapshot: MUST charge 0 additional tokens (debt stays 500ms!).
    complete_retired_step(
        &mut worker,
        h_park,
        GraphKind::Snapshot,
        snap.token_capacity,
        snap.lanes[0].tokens,
        seq_snap,
        consumed_before,
        generated_before,
        &[],
        2,
        t0,
    );
    assert!(worker.qos.as_ref().unwrap().retiring.is_empty());
    assert_eq!(
        worker
            .qos
            .as_ref()
            .unwrap()
            .table
            .next_eligible(&rev2_park, t0),
        t0 + Duration::from_millis(500),
        "draining Snapshot behind pending_one_shot_park must bill 0 additional tokens"
    );
    // Now that Snapshot drained, the cap=1 waiter can admit.
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    assert!(worker.pending.is_empty());
}

#[test]
fn live_and_drain_tml_guard_excludes_rejected_and_injected_tokens_and_flushes_held_stops() {
    let (fixture, controls) = tml_fixture();
    let tok_a = fixture.frontend.tokenizer().token_to_id("a").unwrap();
    let tok_b = fixture.frontend.tokenizer().token_to_id("b").unwrap();
    let tok_st = fixture.frontend.tokenizer().token_to_id("ST").unwrap();
    let tok_think = ctrl_id(&controls, "<|content_thinking|>");
    let tok_user = ctrl_id(&controls, "<|message_user|>");
    let tok_end = ctrl_id(&controls, "<|end_message|>");
    let vocab = fixture.config.contract.vocabulary;
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    worker.scheduler.enable_speculation(&[1, 4]).unwrap();
    worker.scheduler.fixed_speculative_width(Some(4)).unwrap();
    let t0 = Instant::now();
    let mut seq = 0u64;

    // 1. TmlGuardDecision::InjectToken with held text stop prefix "ST" (stop "STOP"):
    //    rejected <|content_thinking|>, injected <|content_text|>, and trailing `a` all bill 0,
    //    while held "ST" released ahead of injected <|content_text|> bills 1 (500ms at 2 tps)
    //    in BOTH live completion and post-cancel drain.
    for (idx, post_cancel_drain) in [false, true].into_iter().enumerate() {
        let g = paced_grant(60 + idx as u8, 2, t0);
        let (mut req, gen_req) =
            incoming_with_qos(&fixture, vec![tok_a], 16, g.clone(), 0, Some(t0));
        req.prompt.stop_strings = vec!["STOP".into()];
        req.prompt.tml_guard = Some(
            TmlFrameGuard::new(
                OutputStart::RecipientFrame,
                &controls,
                &fixture.config.eos_token_ids,
                vocab,
                false,
                false,
            )
            .unwrap(),
        );
        worker.enqueue_at(vec![req], t0);
        assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
        // Prefill emits "ST": TML enters InBody(Unframed) and TextStops holds "ST" (0 charged yet).
        let h = drive_single_to_decode_with_token(&mut worker, &mut seq, tok_st, false, t0);
        assert_eq!(worker.qos.as_ref().unwrap().table.next_eligible(&g, t0), t0);

        let step = worker.plan_at(t0).unwrap().0.expect("TML inject step");
        assert_eq!(step.kind, GraphKind::Speculative);
        seq += 1;
        worker.reserve_and_pack(&step, Fence(seq)).unwrap();
        if post_cancel_drain {
            let live = worker.scheduler.request(h).unwrap();
            let (consumed_before, generated_before) = (live.consumed_tokens, live.generated_tokens);
            gen_req.cancel();
            assert_eq!(
                worker.drain_and_reap_at(t0).unwrap(),
                ControlFlow::Continue(true)
            );
            complete_retired_step(
                &mut worker,
                h,
                step.kind,
                step.token_capacity,
                step.lanes[0].tokens,
                seq,
                consumed_before,
                generated_before,
                &[tok_think, tok_a, tok_b],
                1,
                t0,
            );
        } else {
            complete_step_with_tokens_and_logprobs(
                &mut worker,
                &step,
                seq,
                &[(h.slot as usize, vec![tok_think, tok_a, tok_b], 1)],
                false,
                t0,
            );
            // Live parked the continuation; cancel the parked request to clean up for next iteration.
            gen_req.cancel();
            assert_eq!(
                worker.drain_and_reap_at(t0).unwrap(),
                ControlFlow::Continue(true)
            );
        }
        assert_eq!(
            worker.qos.as_ref().unwrap().table.next_eligible(&g, t0),
            t0 + Duration::from_millis(500),
            "TML InjectToken (drain={post_cancel_drain}) must bill only flushed held ST (1), not rejected/injected/surplus"
        );
    }

    // 2. TmlGuardDecision::MaskSingleStep on post-cancel drain:
    //    [<|message_user|>, a, b] rejects <|message_user|> and discards `a`, `b` -> 0 billed.
    let g_mask = paced_grant(62, 2, t0);
    let (mut req_mask, gen_mask) =
        incoming_with_qos(&fixture, vec![tok_a], 16, g_mask.clone(), 0, Some(t0));
    req_mask.prompt.tml_guard = Some(
        TmlFrameGuard::new(
            OutputStart::RecipientFrame,
            &controls,
            &fixture.config.eos_token_ids,
            vocab,
            false,
            true,
        )
        .unwrap(),
    );
    worker.enqueue_at(vec![req_mask], t0);
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    // Prefill emits <|end_message|> (1 billable token, keeps TML at FrameBoundary).
    let h_mask = drive_single_to_decode_with_token(&mut worker, &mut seq, tok_end, false, t0);
    let t_mask = t0 + Duration::from_millis(500);
    let step = worker.plan_at(t_mask).unwrap().0.expect("TML mask step");
    assert_eq!(step.kind, GraphKind::Speculative);
    seq += 1;
    worker.reserve_and_pack(&step, Fence(seq)).unwrap();
    let live = worker.scheduler.request(h_mask).unwrap();
    let (consumed_before, generated_before) = (live.consumed_tokens, live.generated_tokens);
    gen_mask.cancel();
    assert_eq!(
        worker.drain_and_reap_at(t_mask).unwrap(),
        ControlFlow::Continue(true)
    );
    complete_retired_step(
        &mut worker,
        h_mask,
        step.kind,
        step.token_capacity,
        step.lanes[0].tokens,
        seq,
        consumed_before,
        generated_before,
        &[tok_user, tok_a, tok_b],
        1,
        t_mask,
    );
    assert_eq!(
        worker
            .qos
            .as_ref()
            .unwrap()
            .table
            .next_eligible(&g_mask, t_mask),
        t_mask,
        "TML MaskSingleStep post-cancel drain must bill 0 for rejected token and trailing burst"
    );

    // 3. TmlGuardDecision::Terminate (8th consecutive empty frame) with 7 held TokenStops tokens:
    //    flushes the 7 held billable tokens and excludes the rejected 8th token and trailing `a`
    //    in BOTH live completion and post-cancel drain (7 tokens = 3500ms at 2 tps).
    for (idx, post_cancel_drain) in [false, true].into_iter().enumerate() {
        let g_term = paced_grant(64 + idx as u8, 2, t0);
        let (mut req_term, gen_term) =
            incoming_with_qos(&fixture, vec![tok_a], 16, g_term.clone(), 0, Some(t0));
        req_term.prompt.stop_sequences = vec![vec![tok_end; 9]];
        req_term.prompt.tml_guard = Some(
            TmlFrameGuard::new(
                OutputStart::RecipientFrame,
                &controls,
                &fixture.config.eos_token_ids,
                vocab,
                false,
                false,
            )
            .unwrap(),
        );
        worker.enqueue_at(vec![req_term], t0);
        assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
        // Prefill emits 1st <|end_message|> (held in TokenStops, 0 charged yet).
        let h = drive_single_to_decode_with_token(&mut worker, &mut seq, tok_end, false, t0);
        // Two speculative steps emit 3 + 3 = 6 more <|end_message|> (7 held total, 0 charged yet).
        for _ in 0..2 {
            let step = worker.plan_at(t0).unwrap().0.expect("held empty-frame burst");
            assert_eq!(step.kind, GraphKind::Speculative);
            seq += 1;
            worker.reserve_and_pack(&step, Fence(seq)).unwrap();
            complete_step_with_tokens_and_logprobs(
                &mut worker,
                &step,
                seq,
                &[(h.slot as usize, vec![tok_end, tok_end, tok_end], 1)],
                false,
                t0,
            );
        }
        assert_eq!(
            worker.qos.as_ref().unwrap().table.next_eligible(&g_term, t0),
            t0
        );

        let step = worker.plan_at(t0).unwrap().0.expect("8th empty-frame terminate");
        assert_eq!(step.kind, GraphKind::Speculative);
        seq += 1;
        worker.reserve_and_pack(&step, Fence(seq)).unwrap();
        if post_cancel_drain {
            let live = worker.scheduler.request(h).unwrap();
            let (consumed_before, generated_before) = (live.consumed_tokens, live.generated_tokens);
            gen_term.cancel();
            assert_eq!(
                worker.drain_and_reap_at(t0).unwrap(),
                ControlFlow::Continue(true)
            );
            complete_retired_step(
                &mut worker,
                h,
                step.kind,
                step.token_capacity,
                step.lanes[0].tokens,
                seq,
                consumed_before,
                generated_before,
                &[tok_end, tok_a],
                1,
                t0,
            );
        } else {
            complete_step_with_tokens_and_logprobs(
                &mut worker,
                &step,
                seq,
                &[(h.slot as usize, vec![tok_end, tok_a], 1)],
                false,
                t0,
            );
        }
        assert_eq!(
            worker.qos.as_ref().unwrap().table.next_eligible(&g_term, t0),
            t0 + Duration::from_millis(3500),
            "TML Terminate (drain={post_cancel_drain}) must flush 7 held tokens and exclude rejected 8th + surplus"
        );
    }
}

#[test]
fn live_reasoning_cut_with_text_stops_bills_held_reasoning_and_excludes_forced_close() {
    let fixture = Fixture::reasoning();
    let tok_a = fixture.frontend.tokenizer().token_to_id("a").unwrap();
    let tok_close = fixture.frontend.tokenizer().token_to_id("</think>").unwrap();
    let delimiters = crate::model::reasoning_delimiter_tokens(
        &fixture.frontend,
        &fixture.config.contract.frontend,
    )
    .unwrap();
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let t0 = Instant::now();
    let mut seq = 0u64;

    let g = paced_grant(70, 2, t0);
    let (mut req, _gen_req) = incoming_with_qos(&fixture, vec![tok_a], 1, g.clone(), 0, Some(t0));
    req.prompt.stop_strings = vec!["ab".into()];
    req.prompt.reasoning_cut = Some(ReasoningCut {
        close: vec![tok_close],
        after: 2,
        output: Some(OutputConfig {
            syntax: fixture.config.contract.frontend.clone(),
            control_tokens: delimiters,
            content: Tags {
                structured: false,
                start: OutputStart::Reasoning,
                tools: vec![],
                strip_tool_markup: false,
            },
        }),
    });
    worker.enqueue_at(vec![req], t0);
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));

    // Init -> Prefill (emits `a`, held in TextStops as prefix of "ab") -> optional Snapshot.
    let init = worker.plan_at(t0).unwrap().0.unwrap();
    assert_eq!(init.kind, GraphKind::Init);
    seq += 1;
    worker.reserve_and_pack(&init, Fence(seq)).unwrap();
    complete_step_with_tokens_and_logprobs(&mut worker, &init, seq, &[], false, t0);

    let prefill = worker.plan_at(t0).unwrap().0.unwrap();
    assert_eq!(prefill.kind, GraphKind::Prefill);
    let h = prefill.lanes[0].request;
    seq += 1;
    worker.reserve_and_pack(&prefill, Fence(seq)).unwrap();
    complete_step_with_tokens_and_logprobs(
        &mut worker,
        &prefill,
        seq,
        &[(h.slot as usize, vec![tok_a], 2)],
        false,
        t0,
    );
    if worker.scheduler.request(h).unwrap().phase == RequestPhase::Snapshot {
        let snap = worker.plan_at(t0).unwrap().0.unwrap();
        assert_eq!(snap.kind, GraphKind::Snapshot);
        seq += 1;
        worker.reserve_and_pack(&snap, Fence(seq)).unwrap();
        complete_step_with_tokens_and_logprobs(&mut worker, &snap, seq, &[], false, t0);
    }
    // Under B035 (`reasoning_open == true` by default on a reasoning model), post-reasoning
    // `stop_strings` do not hold ordinary reasoning text: `a` is published and billed immediately
    // (1 token = 500ms), and `publish_at` injecting forced `</think>` (`billable = false`) keeps
    // total debt at exact 500ms (never billing the forced control close).
    assert_eq!(
        worker.qos.as_ref().unwrap().table.next_eligible(&g, t0),
        t0 + Duration::from_millis(500)
    );
    assert!(worker.publish_at(t0).unwrap());
    assert_eq!(worker.parked.len(), 1);
    assert_eq!(worker.parked[0].0.prompt.tokens.last(), Some(&tok_close));
    assert_eq!(
        worker.qos.as_ref().unwrap().table.next_eligible(&g, t0),
        t0 + Duration::from_millis(500),
        "reasoning_cut must keep billed reasoning `a` (1) while excluding forced </think>"
    );

    // Also prove a reasoning token genuinely held inside `TextStops.reasoning_hold` (a partial
    // multi-token `</think>` spelling prefix `"</th"` when `</think>` is not a single special
    // token) is buffered at 0 debt until `publish_at` injects forced `["</th", "ink>"]`
    // (`billable = false`), which flushes the held `"</th"` (1 token = 500ms) while still
    // excluding the forced close tokens.
    let mut held_fixture = Fixture::with_template(
        b"a{% mark %}assistant<think>",
        &["<eos>", "<think>"],
        &["</th", "ink>"],
    );
    held_fixture.config.contract.frontend.assistant_marker = "assistant".into();
    held_fixture.config.contract.frontend.reasoning =
        Some(crate::model::contract::ReasoningParser {
            kind: crate::model::contract::ReasoningParserKind::ThinkTags,
            open: "<think>".into(),
            close: "</think>".into(),
            wrapping_newlines: 0,
            terminal_markers: vec![],
        });
    for graph in &mut held_fixture.config.contract.graphs {
        graph.inputs.retain(|binding| {
            !matches!(
                binding.source,
                crate::model::contract::ValueSource::ImageFeatureIndex
                    | crate::model::contract::ValueSource::ImageFeatureSlot
            )
        });
    }
    let tok_partial = held_fixture.frontend.tokenizer().token_to_id("</th").unwrap();
    let tok_ink = held_fixture.frontend.tokenizer().token_to_id("ink>").unwrap();
    let tok_a2 = held_fixture.frontend.tokenizer().token_to_id("a").unwrap();
    let delimiters2 = crate::model::reasoning_delimiter_tokens(
        &held_fixture.frontend,
        &held_fixture.config.contract.frontend,
    )
    .unwrap();
    let (_s_held, r_held) = mpsc::channel();
    let mut held_worker = held_fixture.worker(r_held);
    let mut seq2 = 0u64;
    let g2 = paced_grant(71, 2, t0);
    let (mut req2, _gen_req2) =
        incoming_with_qos(&held_fixture, vec![tok_a2], 1, g2.clone(), 0, Some(t0));
    req2.prompt.stop_strings = vec!["ab".into()];
    req2.prompt.reasoning_cut = Some(ReasoningCut {
        close: vec![tok_partial, tok_ink],
        after: 3,
        output: Some(OutputConfig {
            syntax: held_fixture.config.contract.frontend.clone(),
            control_tokens: delimiters2,
            content: Tags {
                structured: false,
                start: OutputStart::Reasoning,
                tools: vec![],
                strip_tool_markup: false,
            },
        }),
    });
    held_worker.enqueue_at(vec![req2], t0);
    assert_eq!(held_worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    let init2 = held_worker.plan_at(t0).unwrap().0.unwrap();
    seq2 += 1;
    held_worker.reserve_and_pack(&init2, Fence(seq2)).unwrap();
    complete_step_with_tokens_and_logprobs(&mut held_worker, &init2, seq2, &[], false, t0);
    let prefill2 = held_worker.plan_at(t0).unwrap().0.unwrap();
    let h2 = prefill2.lanes[0].request;
    seq2 += 1;
    held_worker.reserve_and_pack(&prefill2, Fence(seq2)).unwrap();
    complete_step_with_tokens_and_logprobs(
        &mut held_worker,
        &prefill2,
        seq2,
        &[(h2.slot as usize, vec![tok_partial], 2)],
        false,
        t0,
    );
    if held_worker.scheduler.request(h2).unwrap().phase == RequestPhase::Snapshot {
        let snap2 = held_worker.plan_at(t0).unwrap().0.unwrap();
        seq2 += 1;
        held_worker.reserve_and_pack(&snap2, Fence(seq2)).unwrap();
        complete_step_with_tokens_and_logprobs(&mut held_worker, &snap2, seq2, &[], false, t0);
    }
    assert_eq!(
        held_worker.qos.as_ref().unwrap().table.next_eligible(&g2, t0),
        t0,
        "partial </think> prefix must remain held in reasoning_hold at 0 debt before publish_at"
    );
    assert!(held_worker.publish_at(t0).unwrap());
    assert_eq!(held_worker.parked.len(), 1);
    assert_eq!(held_worker.parked[0].0.prompt.tokens.last(), Some(&tok_ink));
    assert_eq!(
        held_worker.qos.as_ref().unwrap().table.next_eligible(&g2, t0),
        t0 + Duration::from_millis(500),
        "reasoning_cut must release and bill held reasoning prefix `</th` (1) while excluding forced </think>"
    );
}

#[test]
fn unmanaged_default_preserves_events_prefix_commits_cancel_fencing_and_idle_wait() {
    let fixture = byte_fallback_fixture();
    let eos = fixture.config.eos_token_ids[0];
    let tok_before = 0u32;
    let tok_st = 9u32;
    let tok_x = 8u32;
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    worker.scheduler.enable_speculation(&[1, 4]).unwrap();
    worker.scheduler.fixed_speculative_width(Some(4)).unwrap();
    let t0 = Instant::now();
    let mut seq = 0u64;

    // 1. Unmanaged request with stop_strings=["STOP"] and ignore_eos=false preserves exact events,
    //    prefix commit, and keeps worker.qos lazily None.
    let (mut req1, mut gen1) = fixture.incoming(vec![tok_before; 64], 4);
    req1.prompt.stop_strings = vec!["STOP".into()];
    worker.enqueue_at(vec![req1], t0);
    assert!(worker.qos.is_none());
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    assert!(worker.qos.is_none());
    let h1 = drive_single_to_decode_with_token(&mut worker, &mut seq, tok_before, false, t0);
    let step = worker.plan_at(t0).unwrap().0.unwrap();
    assert_eq!(step.kind, GraphKind::Speculative);
    seq += 1;
    worker.reserve_and_pack(&step, Fence(seq)).unwrap();
    complete_step_with_tokens_and_logprobs(
        &mut worker,
        &step,
        seq,
        &[(h1.slot as usize, vec![tok_st, eos], 2)],
        false,
        t0,
    );
    if worker.scheduler.request(h1).unwrap().phase == RequestPhase::Snapshot {
        let snap = worker.plan_at(t0).unwrap().0.unwrap();
        assert_eq!(snap.kind, GraphKind::Snapshot);
        seq += 1;
        worker.reserve_and_pack(&snap, Fence(seq)).unwrap();
        complete_step_with_tokens_and_logprobs(&mut worker, &snap, seq, &[], false, t0);
    }
    assert!(worker.publish_at(t0).unwrap());
    assert!(!worker.scheduler.prefix_cache_empty());
    assert!(worker.qos.is_none());
    let events1 = drain_events(&mut gen1);
    let pieces1: Vec<Piece> = events1
        .iter()
        .filter_map(|ev| match ev {
            GenerationEvent::Protocol(p) => Some(p.clone()),
            _ => None,
        })
        .flatten()
        .collect();
    assert_eq!(
        pieces1,
        vec![
            Piece::Token(tok_before),
            Piece::Text("before".into()),
            Piece::Token(tok_st),
            Piece::Text("ST".into()),
            Piece::Token(eos),
        ]
    );
    assert!(events1.iter().any(|ev| matches!(
        ev,
        GenerationEvent::Finished {
            reason: "stop",
            termination: Termination::Eos,
            ..
        }
    )));

    // 2. Unmanaged cancellation while a GPU step is in flight fences the retiring slot until
    //    complete_at drains it, emits Cancelled, and keeps idle_wait_at at the base 2ms with qos=None.
    let (req2, mut gen2) = fixture.incoming(vec![tok_x], 8);
    worker.enqueue_at(vec![req2], t0);
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    let h2 = drive_single_to_decode_with_token(&mut worker, &mut seq, tok_x, false, t0);
    let step2 = worker.plan_at(t0).unwrap().0.unwrap();
    assert_eq!(step2.kind, GraphKind::Speculative);
    seq += 1;
    worker.reserve_and_pack(&step2, Fence(seq)).unwrap();
    let live2 = worker.scheduler.request(h2).unwrap();
    let (consumed_before, generated_before) = (live2.consumed_tokens, live2.generated_tokens);

    gen2.cancel();
    assert_eq!(
        worker.drain_and_reap_at(t0).unwrap(),
        ControlFlow::Continue(true)
    );
    assert!(worker.qos.is_none());
    assert_eq!(worker.scheduler.stats().retiring_slots, 1);
    assert!(drain_events(&mut gen2).iter().any(|ev| matches!(
        ev,
        GenerationEvent::Finished {
            termination: Termination::Cancelled,
            ..
        }
    )));
    complete_retired_step(
        &mut worker,
        h2,
        step2.kind,
        step2.token_capacity,
        step2.lanes[0].tokens,
        seq,
        consumed_before,
        generated_before,
        &[tok_x],
        1,
        t0,
    );
    assert_eq!(worker.scheduler.stats().retiring_slots, 0);
    assert!(worker.qos.is_none());
    assert_eq!(worker.idle_wait_at(t0), Duration::from_millis(2));
}

#[test]
fn post_cancel_drain_final_status1_idle_parked_and_rollback_flush_held_stops_not_device_error() {
    let fixture = byte_fallback_fixture();
    let tok_before = 0u32;
    let tok_st = 9u32;
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    worker.scheduler.enable_speculation(&[1, 4]).unwrap();
    worker.scheduler.fixed_speculative_width(Some(4)).unwrap();
    let t0 = Instant::now();
    let mut seq = 0u64;

    // 1. Final draining frame with status=1 ending on unresolved held stop prefix "ST"
    //    must flush surviving held billable tokens when completion_fence == through.
    let g_final = paced_grant(80, 2, t0);
    let (mut req_final, gen_final) =
        incoming_with_qos(&fixture, vec![tok_before], 16, g_final.clone(), 0, Some(t0));
    req_final.prompt.stop_strings = vec!["STOP".into()];
    worker.enqueue_at(vec![req_final], t0);
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    let h_final = drive_single_to_decode_with_token(&mut worker, &mut seq, tok_before, false, t0);
    let t1 = t0 + Duration::from_millis(500);
    let step = worker.plan_at(t1).unwrap().0.expect("final status=1 drain step");
    assert_eq!(step.kind, GraphKind::Speculative);
    seq += 1;
    worker.reserve_and_pack(&step, Fence(seq)).unwrap();
    let live = worker.scheduler.request(h_final).unwrap();
    let (consumed_before, generated_before) = (live.consumed_tokens, live.generated_tokens);
    gen_final.cancel();
    assert_eq!(
        worker.drain_and_reap_at(t1).unwrap(),
        ControlFlow::Continue(true)
    );
    complete_retired_step(
        &mut worker,
        h_final,
        step.kind,
        step.token_capacity,
        step.lanes[0].tokens,
        seq,
        consumed_before,
        generated_before,
        &[tok_st],
        1,
        t1,
    );
    assert!(worker.qos.as_ref().unwrap().retiring.is_empty());
    assert_eq!(
        worker
            .qos
            .as_ref()
            .unwrap()
            .table
            .next_eligible(&g_final, t1),
        t1 + Duration::from_millis(500),
        "final status=1 drain fence must flush held billable ST (1 token)"
    );

    // 2. Cancelling an idle active request (last_use <= completed) with held "ST" flushes 1 token.
    let g_idle = paced_grant(81, 2, t0);
    let (mut req_idle, gen_idle) =
        incoming_with_qos(&fixture, vec![tok_before], 16, g_idle.clone(), 0, Some(t0));
    req_idle.prompt.stop_strings = vec!["STOP".into()];
    worker.enqueue_at(vec![req_idle], t0);
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    let _h_idle = drive_single_to_decode_with_token(&mut worker, &mut seq, tok_st, false, t0);
    assert_eq!(
        worker
            .qos
            .as_ref()
            .unwrap()
            .table
            .next_eligible(&g_idle, t0),
        t0
    );
    gen_idle.cancel();
    assert_eq!(
        worker.drain_and_reap_at(t0).unwrap(),
        ControlFlow::Continue(true)
    );
    assert_eq!(
        worker
            .qos
            .as_ref()
            .unwrap()
            .table
            .next_eligible(&g_idle, t0),
        t0 + Duration::from_millis(500),
        "cancelling idle active request with held ST must flush 1 billable token"
    );

    // 3. Cancelling a parked request with held "ST" flushes 1 token.
    let g_parked = paced_grant(82, 2, t0);
    let (mut req_parked, gen_parked) =
        incoming_with_qos(&fixture, vec![tok_before], 16, g_parked.clone(), 0, Some(t0));
    req_parked.prompt.stop_strings = vec!["STOP".into()];
    worker.enqueue_at(vec![req_parked], t0);
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    let h_parked = drive_single_to_decode_with_token(&mut worker, &mut seq, tok_st, false, t0);
    worker.scheduler.cancel(h_parked).unwrap();
    worker.requeue(h_parked, false);
    assert_eq!(worker.parked.len(), 1);
    gen_parked.cancel();
    assert_eq!(
        worker.drain_and_reap_at(t0).unwrap(),
        ControlFlow::Continue(true)
    );
    assert!(worker.parked.is_empty());
    assert_eq!(
        worker
            .qos
            .as_ref()
            .unwrap()
            .table
            .next_eligible(&g_parked, t0),
        t0 + Duration::from_millis(500),
        "cancelling parked request with held ST must flush 1 billable token"
    );

    // 4. Device error (status=3) during post-cancel drain must NOT flush held "ST".
    let g_err = paced_grant(83, 2, t0);
    let (mut req_err, gen_err) =
        incoming_with_qos(&fixture, vec![tok_before], 16, g_err.clone(), 0, Some(t0));
    req_err.prompt.stop_strings = vec!["STOP".into()];
    worker.enqueue_at(vec![req_err], t0);
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    let h_err = drive_single_to_decode_with_token(&mut worker, &mut seq, tok_st, false, t0);
    let step_err = worker.plan_at(t0).unwrap().0.expect("device error drain step");
    assert_eq!(step_err.kind, GraphKind::Speculative);
    seq += 1;
    worker.reserve_and_pack(&step_err, Fence(seq)).unwrap();
    let live = worker.scheduler.request(h_err).unwrap();
    let (consumed_before, generated_before) = (live.consumed_tokens, live.generated_tokens);
    gen_err.cancel();
    assert_eq!(
        worker.drain_and_reap_at(t0).unwrap(),
        ControlFlow::Continue(true)
    );
    complete_retired_step(
        &mut worker,
        h_err,
        step_err.kind,
        step_err.token_capacity,
        step_err.lanes[0].tokens,
        seq,
        consumed_before,
        generated_before,
        &[],
        3,
        t0,
    );
    assert!(worker.qos.as_ref().unwrap().retiring.is_empty());
    assert_eq!(
        worker
            .qos
            .as_ref()
            .unwrap()
            .table
            .next_eligible(&g_err, t0),
        t0,
        "device error status=3 on drain must not flush held ST"
    );

    // 5. Cancel while `pending_one_shot_park.is_some()` with `a` still held by
    //    stop_strings=["ab"] flushes the already-accepted `a` (1 token) while retaining
    //    a non-charging retiring fence for the in-flight Snapshot frame.
    let mut r_fixture = Fixture::reasoning();
    r_fixture.config.speculative_widths = vec![1, 4];
    r_fixture.config.speculative_fixed_width = Some(4);
    let tok_a = r_fixture.frontend.tokenizer().token_to_id("a").unwrap();
    let tok_b = r_fixture.frontend.tokenizer().token_to_id("b").unwrap();
    let tok_d = r_fixture.frontend.tokenizer().token_to_id("d").unwrap();
    let mask_words = r_fixture.config.contract.vocabulary.div_ceil(32);
    let (_s2, r2) = mpsc::channel();
    let mut r_worker = r_fixture.worker(r2);
    r_worker
        .scheduler
        .configure_policy(crate::scheduler::PolicyConfig::throughput())
        .unwrap();
    r_worker.scheduler.enable_speculation(&[1, 4]).unwrap();
    r_worker.scheduler.fixed_speculative_width(Some(4)).unwrap();
    r_worker.scheduler.speculative_graphs(&[(1, 4)]).unwrap();
    let mut graphs = crate::model::testing::manifest(&r_fixture.config).graphs;
    graphs.retain(|g| g.kind != GraphKind::Decode || g.batch_capacity == 1);
    for graph in &mut graphs {
        graph.estimated_duration_ns = match graph.kind {
            GraphKind::Speculative | GraphKind::Decode => 10_000_000_000,
            _ => 100_000,
        };
    }
    r_worker
        .scheduler
        .advance_to(crate::server::observation::monotonic_ns())
        .unwrap();
    r_worker.scheduler.measured_graph_durations(&graphs).unwrap();
    r_worker.can_toggle_grammar_in_place = false;
    let mut r_seq = 0u64;

    let rev1 = grant(84, "flash", 1, Lane::Default);
    let (mut req_gp, gen_gp) =
        incoming_with_qos(&r_fixture, vec![tok_d], 16, rev1, 0, Some(t0));
    req_gp.prompt.stop_strings = vec!["ab".into()];
    req_gp.prompt.reasoning_start = Some(false);
    r_worker.enqueue_at(vec![req_gp], t0);
    assert_eq!(r_worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    let h_gp = drive_single_to_decode_with_token(&mut r_worker, &mut r_seq, tok_d, false, t0);

    // Activate rev 2 (2 tps) via cancelled carrier before frame 1 completes.
    let mut rev2 = grant(84, "flash", 2, Lane::Default);
    rev2.rolling = Some(Window {
        tps: 2,
        until: t0 + Duration::from_secs(60),
    });
    let (carrier, g_carrier) =
        incoming_with_qos(&r_fixture, vec![tok_b], 2, rev2.clone(), 0, Some(t0));
    r_worker.enqueue_at(vec![carrier], t0);
    g_carrier.cancel();
    assert_eq!(
        r_worker.drain_and_reap_at(t0).unwrap(),
        ControlFlow::Continue(true)
    );

    let f1 = r_worker.plan_at(t0).unwrap().0.expect("osp frame 1");
    assert_eq!(f1.kind, GraphKind::Speculative);
    r_worker.active[h_gp.slot as usize]
        .as_mut()
        .unwrap()
        .incoming
        .one_shot_mask = Some(vec![-1i32; mask_words]);
    r_seq += 1;
    let seq1 = r_seq;
    r_worker.reserve_and_pack(&f1, Fence(seq1)).unwrap();

    // Frame 1 completes live with [a]: held by TextStops("ab") (0 charged yet)
    // and arms pending_one_shot_park (entering Snapshot).
    complete_step_with_tokens_and_logprobs(
        &mut r_worker,
        &f1,
        seq1,
        &[(h_gp.slot as usize, vec![tok_a], 1)],
        false,
        t0,
    );
    assert!(
        r_worker.active[h_gp.slot as usize]
            .as_ref()
            .unwrap()
            .pending_one_shot_park
            .is_some()
    );
    assert_eq!(
        r_worker.qos.as_ref().unwrap().table.next_eligible(&rev2, t0),
        t0
    );

    // Submit the terminal Snapshot so the slot has an in-flight frame when cancelled.
    let snap = r_worker.plan_at(t0).unwrap().0.expect("osp snapshot");
    assert_eq!(snap.kind, GraphKind::Snapshot);
    r_seq += 1;
    let seq_snap = r_seq;
    r_worker.reserve_and_pack(&snap, Fence(seq_snap)).unwrap();

    // Cancel while pending_one_shot_park is armed: flushes already-accepted held `a` (1)
    // and retains a non-charging retiring fence for the in-flight Snapshot.
    let live = r_worker.scheduler.request(h_gp).unwrap();
    let (consumed_before, generated_before) = (live.consumed_tokens, live.generated_tokens);
    gen_gp.cancel();
    assert_eq!(
        r_worker.drain_and_reap_at(t0).unwrap(),
        ControlFlow::Continue(true)
    );
    assert_eq!(r_worker.qos.as_ref().unwrap().retiring.len(), 1);
    assert!(r_worker.qos.as_ref().unwrap().retiring[0].acceptor.is_none());
    assert_eq!(
        r_worker.qos.as_ref().unwrap().table.next_eligible(&rev2, t0),
        t0 + Duration::from_millis(500),
        "cancelling pending_one_shot_park must flush held accepted `a` (1 token)"
    );
    complete_retired_step(
        &mut r_worker,
        h_gp,
        GraphKind::Snapshot,
        snap.token_capacity,
        snap.lanes[0].tokens,
        seq_snap,
        consumed_before,
        generated_before,
        &[],
        2,
        t0,
    );
    assert!(r_worker.qos.as_ref().unwrap().retiring.is_empty());
    assert_eq!(
        r_worker.qos.as_ref().unwrap().table.next_eligible(&rev2, t0),
        t0 + Duration::from_millis(500),
        "draining Snapshot behind pending_one_shot_park must charge 0"
    );

    // 6. One-shot rollback during post-cancel drain with previously held stop prefix "a"
    //    (stop_strings=["ab"]) releases accepted held "a" + "d" (2) and excludes rolled-back "b".
    let g_rb = paced_grant(85, 2, t0);
    let (mut req_rb, gen_rb) =
        incoming_with_qos(&r_fixture, vec![tok_d], 16, g_rb.clone(), 0, Some(t0));
    req_rb.prompt.stop_strings = vec!["ab".into()];
    req_rb.prompt.reasoning_start = Some(false);
    r_worker.enqueue_at(vec![req_rb], t0);
    assert_eq!(r_worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    // Prefill emits `a` (held in TextStops("ab"), 0 charged yet).
    let h_rb = drive_single_to_decode_with_token(&mut r_worker, &mut r_seq, tok_a, false, t0);
    assert_eq!(
        r_worker.qos.as_ref().unwrap().table.next_eligible(&g_rb, t0),
        t0
    );
    let step_rb = r_worker.plan_at(t0).unwrap().0.expect("rollback drain step");
    assert_eq!(step_rb.kind, GraphKind::Speculative);
    r_worker.active[h_rb.slot as usize]
        .as_mut()
        .unwrap()
        .incoming
        .one_shot_mask = Some(vec![-1i32; mask_words]);
    r_seq += 1;
    r_worker.reserve_and_pack(&step_rb, Fence(r_seq)).unwrap();
    let live = r_worker.scheduler.request(h_rb).unwrap();
    let (consumed_before, generated_before) = (live.consumed_tokens, live.generated_tokens);
    gen_rb.cancel();
    assert_eq!(
        r_worker.drain_and_reap_at(t0).unwrap(),
        ControlFlow::Continue(true)
    );
    complete_retired_step(
        &mut r_worker,
        h_rb,
        step_rb.kind,
        step_rb.token_capacity,
        step_rb.lanes[0].tokens,
        r_seq,
        consumed_before,
        generated_before,
        &[tok_d, tok_b],
        1,
        t0,
    );
    assert_eq!(
        r_worker.qos.as_ref().unwrap().table.next_eligible(&g_rb, t0),
        t0 + Duration::from_millis(1000),
        "one-shot rollback drain must flush held `a` + accepted `d` (2) and exclude rolled-back `b`"
    );
}

#[test]
fn live_and_drain_ignore_eos_in_split_utf8_missing_logprob_and_malformed_drain_fail_closed() {
    let fixture = byte_fallback_fixture();
    let eos = fixture.config.eos_token_ids[0];
    let tok_before = 0u32;
    let tok_end_after = 1u32;
    let tok_e4 = 2u32;
    let tok_x = 8u32;
    let tok_st = 9u32;
    let vocab = fixture.config.contract.vocabulary;
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    worker.scheduler.enable_speculation(&[1, 4]).unwrap();
    worker.scheduler.fixed_speculative_width(Some(4)).unwrap();
    let t0 = Instant::now();
    let mut seq = 0u64;

    // 1. `[<0xE4>, EOS, "ENDafter"]` with ignore_eos=true and stop=["END"] charges 2
    //    across all four combinations of (live vs drain) x (logprobs=false vs logprobs=true).
    for (idx, (drain, want_logprobs)) in [
        (false, false),
        (false, true),
        (true, false),
        (true, true),
    ]
    .into_iter()
    .enumerate()
    {
        let g = paced_grant(90 + idx as u8, 2, t0);
        let (mut req, gen_req) =
            incoming_with_qos(&fixture, vec![tok_before], 16, g.clone(), 0, Some(t0));
        req.prompt.stop_strings = vec!["END".into()];
        req.prompt.ignore_eos = true;
        req.prompt.logprobs = want_logprobs;
        worker.enqueue_at(vec![req], t0);
        assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
        let h = drive_single_to_decode_with_token(
            &mut worker,
            &mut seq,
            tok_before,
            want_logprobs,
            t0,
        );
        let t1 = t0 + Duration::from_millis(500);
        let step = worker.plan_at(t1).unwrap().0.expect("utf8+eos step");
        assert_eq!(step.kind, GraphKind::Speculative);
        seq += 1;
        worker.reserve_and_pack(&step, Fence(seq)).unwrap();
        let burst = [tok_e4, eos, tok_end_after];
        if drain {
            let live = worker.scheduler.request(h).unwrap();
            let (consumed_before, generated_before) = (live.consumed_tokens, live.generated_tokens);
            gen_req.cancel();
            assert_eq!(
                worker.drain_and_reap_at(t1).unwrap(),
                ControlFlow::Continue(true)
            );
            let slot_lp = want_logprobs.then(|| {
                burst
                    .iter()
                    .map(|&tok| {
                        Some(TokenLogprobs {
                            token: tok,
                            logprob: -0.25,
                            top: vec![(tok, -0.25)],
                        })
                    })
                    .collect()
            });
            complete_retired_step_with_logprobs(
                &mut worker,
                h,
                step.kind,
                step.token_capacity,
                step.lanes[0].tokens,
                seq,
                consumed_before,
                generated_before,
                &burst,
                1,
                slot_lp,
                t1,
            );
        } else {
            complete_step_with_tokens_and_logprobs(
                &mut worker,
                &step,
                seq,
                &[(h.slot as usize, burst.to_vec(), 1)],
                want_logprobs,
                t1,
            );
        }
        assert_eq!(
            worker.qos.as_ref().unwrap().table.next_eligible(&g, t1),
            t1 + Duration::from_secs(1),
            "[<0xE4>, EOS, ENDafter] (drain={drain}, logprobs={want_logprobs}) must bill 2"
        );
    }

    // 2. Missing raw logprob record fails closed identically in live and post-cancel drain:
    //    - `[tok_before, tok_x(missing)]` bills 1 (tok_before) and stops without billing tok_x.
    //    - `[tok_st(held), tok_x(missing)]` bills 0 (fails without flushing held tok_st).
    for (idx, (drain, first_tok, expected_tokens)) in [
        (false, tok_before, 1usize),
        (true, tok_before, 1usize),
        (false, tok_st, 0usize),
        (true, tok_st, 0usize),
    ]
    .into_iter()
    .enumerate()
    {
        let g = paced_grant(95 + idx as u8, 2, t0);
        let (mut req, mut gen_req) =
            incoming_with_qos(&fixture, vec![tok_before], 16, g.clone(), 0, Some(t0));
        req.prompt.stop_strings = vec!["STOP".into()];
        req.prompt.logprobs = true;
        worker.enqueue_at(vec![req], t0);
        assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
        let h = drive_single_to_decode_with_token(&mut worker, &mut seq, tok_before, true, t0);
        let _ = drain_events(&mut gen_req);
        let t1 = t0 + Duration::from_millis(500);
        let step = worker.plan_at(t1).unwrap().0.expect("missing lp step");
        assert_eq!(step.kind, GraphKind::Speculative);
        seq += 1;
        worker.reserve_and_pack(&step, Fence(seq)).unwrap();
        let slot = h.slot as usize;
        let partial_lp = vec![
            Some(TokenLogprobs {
                token: first_tok,
                logprob: -0.25,
                top: vec![(first_tok, -0.25)],
            }),
            None,
        ];
        if drain {
            let live = worker.scheduler.request(h).unwrap();
            let (consumed_before, generated_before) = (live.consumed_tokens, live.generated_tokens);
            gen_req.cancel();
            assert_eq!(
                worker.drain_and_reap_at(t1).unwrap(),
                ControlFlow::Continue(true)
            );
            complete_retired_step_with_logprobs(
                &mut worker,
                h,
                step.kind,
                step.token_capacity,
                step.lanes[0].tokens,
                seq,
                consumed_before,
                generated_before,
                &[first_tok, tok_x],
                1,
                Some(partial_lp),
                t1,
            );
        } else {
            let slots = worker.config.limits.request_capacity();
            let live = worker.scheduler.request(h).unwrap();
            let mut records = vec![CompletionRecord::default(); slots];
            let mut vec_tokens = vec![-1i64; 8];
            vec_tokens[0] = i64::from(first_tok);
            vec_tokens[1] = i64::from(tok_x);
            records[slot] = CompletionRecord {
                generation: h.generation as i64,
                submission_sequence: seq as i64,
                consumed_tokens: (live.consumed_tokens + 2) as i64,
                generated_tokens: (live.generated_tokens + 2) as i64,
                token_id: i64::from(tok_x),
                status: 1,
                vector: Some(crate::execution::TokenVector {
                    emitted_count: 2,
                    offered_drafts: step.lanes[0].tokens.saturating_sub(1) as i64,
                    accepted_drafts: 1,
                    verification_width: step.token_capacity as i64,
                    draft_cache_consumed: (live.consumed_tokens + 1) as i64,
                    tokens: vec_tokens,
                    ..Default::default()
                }),
                ..Default::default()
            };
            let mut logprobs = vec![vec![None; worker.config.completion_token_capacity]; slots];
            logprobs[slot][0] = partial_lp[0].clone();
            worker
                .complete_at(
                    step.kind,
                    FrameCompletion {
                        logprobs: Some(logprobs),
                        prompt_logprobs: None,
                        proposal_confidence: None,
                        speculative_survival: None,
                        outputs: Vec::new(),
            video_outputs: Vec::new(),
                        fence: Fence(seq),
                        graph_index: 0,
                        timing: Default::default(),
                        records: records.into(),
                    },
                    t1,
                )
                .unwrap();
            assert!(
                drain_events(&mut gen_req)
                    .iter()
                    .any(|ev| matches!(ev, GenerationEvent::Error(_))),
                "live missing raw logprob must fail the request"
            );
        }
        assert_eq!(
            worker.qos.as_ref().unwrap().table.next_eligible(&g, t1),
            t1 + Duration::from_millis(expected_tokens as u64 * 500),
            "missing logprob (drain={drain}, first={first_tok}) must bill {expected_tokens} without flushing"
        );
    }

    // 3. Malformed draining CompletionRecords fail closed with ExecutionError::Completion
    //    and clear the retiring acceptor so no later flush can fire.
    let make_retiring = |accounted: u32| qos::RetiringQos {
        handle: RequestHandle {
            slot: 0,
            generation: 1,
        },
        grant: paced_grant(99, 2, t0),
        through: Fence(2),
        sampling_through: Some(Fence(2)),
        accounted_generated_tokens: accounted,
        async_grammar: false,
        acceptor: Some(qos::DrainAcceptor {
            tml_guard: None,
            grammar: None,
            reasoning: None,
            stops: crate::server::stops::TokenStops::new(vec![], vocab).unwrap(),
            text_stops: None,
            ignore_eos: false,
            logprobs: false,
            one_shot_mask_active: false,
            max_new_tokens: 8,
            prompt_tokens: 1,
            max_sequence_tokens: 128,
            reasoning_cut_after: None,
            can_toggle_in_place: true,
        }),
    };

    let malformed_cases = [
        // Regressing generated_tokens < accounted
        (
            2u32,
            CompletionRecord {
                generation: 1,
                submission_sequence: 2,
                generated_tokens: 1,
                token_id: 0,
                status: 1,
                ..Default::default()
            },
        ),
        // Multi-token delta without vector
        (
            0u32,
            CompletionRecord {
                generation: 1,
                submission_sequence: 2,
                generated_tokens: 2,
                token_id: 0,
                status: 1,
                vector: None,
                ..Default::default()
            },
        ),
        // Vector shorter than generated_tokens delta
        (
            0u32,
            CompletionRecord {
                generation: 1,
                submission_sequence: 2,
                generated_tokens: 3,
                token_id: 0,
                status: 1,
                vector: Some(crate::execution::TokenVector {
                    emitted_count: 3,
                    tokens: vec![0, 1],
                    ..Default::default()
                }),
                ..Default::default()
            },
        ),
        // Out-of-vocabulary token ID
        (
            0u32,
            CompletionRecord {
                generation: 1,
                submission_sequence: 2,
                generated_tokens: 1,
                token_id: vocab as i64,
                status: 1,
                ..Default::default()
            },
        ),
        // Negative token ID inside vector[..count]
        (
            0u32,
            CompletionRecord {
                generation: 1,
                submission_sequence: 2,
                generated_tokens: 2,
                token_id: 0,
                status: 1,
                vector: Some(crate::execution::TokenVector {
                    emitted_count: 2,
                    tokens: vec![0, -1, -1, -1],
                    ..Default::default()
                }),
                ..Default::default()
            },
        ),
    ];

    for (idx, (accounted, record)) in malformed_cases.into_iter().enumerate() {
        let mut retiring = make_retiring(accounted);
        let err = retiring
            .consume_drained_tokens(
                Fence(2),
                &record,
                None,
                &fixture.config.eos_token_ids,
                vocab,
            )
            .expect_err(&format!("malformed drain case #{idx} must fail closed"));
        assert!(matches!(err, Error::Execution(ExecutionError::Completion(_))));
        assert!(retiring.acceptor.is_none());
        assert_eq!(retiring.flush_on_retire(), 0);
    }
}

#[test]
fn sleep_wake_drains_cancelled_qos_flight_and_preserves_1025_sleep_gates() {
    struct LocalSleepController {
        state: Mutex<crate::execution::SleepStatus>,
    }

    impl crate::execution::SleepController for LocalSleepController {
        fn validate(&self, _level: crate::execution::SleepLevel) -> Result<()> {
            Ok(())
        }
        fn status(&self) -> crate::execution::SleepStatus {
            *self.state.lock().unwrap()
        }
        fn sleep(
            &self,
            level: crate::execution::SleepLevel,
        ) -> Result<crate::execution::SleepOutcome> {
            let mut state = self.state.lock().unwrap();
            state.is_sleeping = true;
            state.level = Some(level.as_u8());
            state.reclaimed_bytes = 1024;
            Ok(crate::execution::SleepOutcome {
                level: level.as_u8(),
                reclaimed_bytes: 1024,
                kept_mapped_bytes: 0,
                host_backup_bytes: 0,
            })
        }
        fn wake(&self) -> Result<crate::execution::WakeOutcome> {
            let mut state = self.state.lock().unwrap();
            *state = crate::execution::SleepStatus::default();
            Ok(crate::execution::WakeOutcome {
                restored_bytes: 1024,
            })
        }
    }

    struct SingleDrainExecutor {
        manifest: ExecutionManifest,
        pending: VecDeque<FrameCompletion>,
    }

    impl RuntimeExecutor for SingleDrainExecutor {
        fn manifest(&self) -> &ExecutionManifest {
            &self.manifest
        }
        fn can_submit_step(&self, _graph: usize, _empty: bool, _feedback: bool) -> bool {
            false
        }
        fn next_fence(&self) -> Result<Fence> {
            Ok(Fence(99))
        }
        fn submit_step(
            &mut self,
            _graph: usize,
            _uploads: &[crate::execution::Upload<'_>],
            _empty: bool,
            _feedback: bool,
        ) -> Result<Option<Fence>> {
            Ok(None)
        }
        fn poll(&mut self) -> Result<Option<FrameCompletion>> {
            Ok(self.pending.pop_front())
        }
        fn park(&self) -> bool {
            false
        }
        fn outstanding(&self) -> usize {
            self.pending.len()
        }
        fn has_copy_gate(&self) -> bool {
            false
        }
        fn set_offload_background_urgent(&self, _urgent: bool) {}
        fn close(&mut self) -> Shutdown {
            Shutdown {
                drained: true,
                error: None,
            }
        }
    }

    let fixture = byte_fallback_fixture();
    let tok_before = 0u32;
    let tok_st = 9u32;
    let (sender, receiver) = mpsc::channel();
    let sleep_transitioning = AtomicBool::new(false);
    let mut worker = fixture.worker(receiver);
    worker.scheduler.enable_speculation(&[1, 4]).unwrap();
    worker.scheduler.fixed_speculative_width(Some(4)).unwrap();
    worker.attach_sleep_transitioning(&sleep_transitioning);
    let controller = Arc::new(LocalSleepController {
        state: Mutex::new(crate::execution::SleepStatus::default()),
    });
    *worker.sleep_controller.lock().unwrap() = Some(controller);

    let now = Instant::now();
    let g = paced_grant(105, 1, now);
    let (mut req, gen_req) =
        incoming_with_qos(&fixture, vec![tok_before], 16, g.clone(), 0, Some(now));
    req.prompt.stop_strings = vec!["STOP".into()];
    worker.enqueue_at(vec![req], now);
    assert_eq!(worker.admit_at(now).unwrap(), ControlFlow::Continue(true));
    let mut seq = 0u64;
    // Prefill emits "ST" (held by TextStops("STOP"), 0 debt so next step plans immediately).
    let h = drive_single_to_decode_with_token(&mut worker, &mut seq, tok_st, false, now);
    let step = worker.plan_at(now).unwrap().0.expect("sleep drain step");
    assert_eq!(step.kind, GraphKind::Speculative);
    seq += 1;
    worker.reserve_and_pack(&step, Fence(seq)).unwrap();
    let live = worker.scheduler.request(h).unwrap();
    let (consumed_before, generated_before) = (live.consumed_tokens, live.generated_tokens);

    // Cancel right before sleep: handle_sleep must reap, drain the retiring GPU frame,
    // settle the held billable prefix into qos.table, empty retiring, and sleep cleanly.
    gen_req.cancel();
    let manifest = crate::model::testing::manifest(&fixture.config);
    let spec_graph_index = manifest
        .graphs
        .iter()
        .position(|graph| graph.kind == GraphKind::Speculative)
        .expect("speculative graph present in test manifest");
    let mut records = vec![CompletionRecord::default(); fixture.config.limits.request_capacity()];
    records[h.slot as usize] = CompletionRecord {
        generation: h.generation as i64,
        submission_sequence: seq as i64,
        consumed_tokens: (consumed_before + 1) as i64,
        generated_tokens: (generated_before + 1) as i64,
        token_id: i64::from(tok_st),
        status: 1,
        vector: Some(crate::execution::TokenVector {
            emitted_count: 1,
            offered_drafts: step.lanes[0].tokens.saturating_sub(1) as i64,
            accepted_drafts: 0,
            verification_width: step.token_capacity as i64,
            draft_cache_consumed: consumed_before as i64,
            tokens: vec![i64::from(tok_st), -1, -1, -1, -1, -1, -1, -1],
            ..Default::default()
        }),
        ..Default::default()
    };
    let mut executor = SingleDrainExecutor {
        manifest,
        pending: VecDeque::from([FrameCompletion {
            logprobs: None,
            prompt_logprobs: None,
            proposal_confidence: None,
            speculative_survival: None,
            outputs: Vec::new(),
            video_outputs: Vec::new(),
            fence: Fence(seq),
            graph_index: spec_graph_index,
            timing: Default::default(),
            records: records.into(),
        }]),
    };

    let sleep_timeout = Duration::from_secs(2);
    let sleep_report = worker
        .handle_sleep(
            &mut executor,
            crate::execution::SleepLevel::Level1,
            sleep_timeout,
        )
        .expect("handle_sleep must drain cancelled QoS flight cleanly");
    assert_eq!(sleep_report.level, 1);
    assert!(!sleep_transitioning.load(Ordering::Acquire));
    assert_eq!(
        worker.sleeping_level(),
        Some(crate::execution::SleepLevel::Level1)
    );
    assert!(worker.qos.as_ref().unwrap().retiring.is_empty());
    let after_sleep = Instant::now();
    assert!(
        worker
            .qos
            .as_ref()
            .unwrap()
            .table
            .next_eligible(&g, after_sleep)
            > after_sleep,
        "sleep drain must settle both held and drained ST tokens (2s debt at 1 tps)"
    );

    // While sleeping, arriving requests are rejected with AdmissionError::Unavailable.
    let (stray, mut gen_stray) =
        incoming_with_qos(&fixture, vec![tok_before], 2, g.clone(), 0, Some(after_sleep));
    sender.send(WorkerMessage::Text(vec![stray])).unwrap();
    let _ = worker.poll_sleep_channels(|_, _| Ok(())).unwrap();
    assert!(matches!(
        gen_stray.events.try_recv(),
        Ok(GenerationEvent::AdmissionRejected(Error::Admission(
            AdmissionError::Unavailable(_)
        )))
    ));

    // Wake restores awake state without discarding settled QoS state or leaving sleep_transitioning set.
    let wake_report = worker
        .handle_wake(&mut executor)
        .expect("handle_wake must succeed cleanly");
    assert_eq!(wake_report.restored_bytes, 1024);
    assert!(worker.sleeping_level().is_none());
    assert!(!sleep_transitioning.load(Ordering::Acquire));
    assert!(worker.qos.as_ref().unwrap().retiring.is_empty());
}

#[test]
fn active_and_retiring_fail_closed_on_mid_burst_terminating_eos_while_preserving_valid_tail_eos() {
    let fixture = byte_fallback_fixture();
    let eos = fixture.config.eos_token_ids[0];
    let tok_before = 0u32;
    let tok_x = 8u32;
    let tok_st = 9u32;
    let t0 = Instant::now();

    // 1. Mid-burst terminating EOS ([ST, eos, x], ignore_eos=false, status=2) violates the device
    //    commit-clipping contract and must fail closed on BOTH active and retiring lanes without
    //    committing the fence, silently rewriting the prefix, releasing the slot early, delivering
    //    post-EOS tokens, or billing held/post-EOS tokens.
    for drain in [false, true] {
        let (_sender, receiver) = mpsc::channel();
        let mut worker = fixture.worker(receiver);
        worker.scheduler.enable_speculation(&[1, 4]).unwrap();
        worker.scheduler.fixed_speculative_width(Some(4)).unwrap();
        let mut seq = 0u64;
        let mut g = paced_grant(71 + u8::from(drain), 2, t0);
        g.max_concurrent = Some(1);
        let (mut req, mut gen_req) =
            incoming_with_qos(&fixture, vec![tok_before], 16, g.clone(), 0, Some(t0));
        req.prompt.stop_strings = vec!["STOP".into()];
        worker.enqueue_at(vec![req], t0);
        assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
        let h = drive_single_to_decode_with_token(&mut worker, &mut seq, tok_before, false, t0);
        let _ = drain_events(&mut gen_req);

        let t1 = t0 + Duration::from_millis(500);
        let step = worker.plan_at(t1).unwrap().0.expect("speculative step");
        assert_eq!(step.kind, GraphKind::Speculative);
        seq += 1;
        worker.reserve_and_pack(&step, Fence(seq)).unwrap();
        let live = worker.scheduler.request(h).unwrap();
        let (consumed_before, generated_before) = (live.consumed_tokens, live.generated_tokens);
        let completed_before = worker.scheduler.completed();

        if drain {
            gen_req.cancel();
            assert_eq!(
                worker.drain_and_reap_at(t1).unwrap(),
                ControlFlow::Continue(true)
            );
            assert_eq!(worker.qos.as_ref().unwrap().retiring.len(), 1);
            assert_eq!(worker.scheduler.stats().retiring_slots, 1);
        }

        let slot = h.slot as usize;
        let mut records = vec![CompletionRecord::default(); worker.config.limits.request_capacity()];
        let mut vec_tokens = vec![-1i64; 8usize.max(step.token_capacity)];
        vec_tokens[0] = i64::from(tok_st);
        vec_tokens[1] = i64::from(eos);
        vec_tokens[2] = i64::from(tok_x);
        records[slot] = CompletionRecord {
            generation: h.generation as i64,
            submission_sequence: seq as i64,
            consumed_tokens: (consumed_before + 3) as i64,
            generated_tokens: (generated_before + 3) as i64,
            token_id: i64::from(tok_x),
            status: 2,
            vector: Some(crate::execution::TokenVector {
                emitted_count: 3,
                offered_drafts: step.lanes[0].tokens.saturating_sub(1) as i64,
                accepted_drafts: 2,
                verification_width: step.token_capacity as i64,
                draft_cache_consumed: (consumed_before + 2) as i64,
                tokens: vec_tokens,
                ..Default::default()
            }),
            ..Default::default()
        };
        let err = worker
            .complete_at(
                step.kind,
                FrameCompletion {
                    logprobs: None,
                    prompt_logprobs: None,
                    proposal_confidence: None,
                    speculative_survival: None,
                    outputs: Vec::new(),
            video_outputs: Vec::new(),
                    fence: Fence(seq),
                    graph_index: 0,
                    timing: Default::default(),
                    records: records.into(),
                },
                t1,
            )
            .expect_err("mid-burst terminating EOS must fail closed");
        assert!(
            matches!(err, Error::Execution(ExecutionError::Completion(_))),
            "mid-burst terminating EOS (drain={drain}) must fail with ExecutionError::Completion, got {err:?}"
        );
        assert_eq!(
            worker.scheduler.completed(),
            completed_before,
            "mid-burst terminating EOS (drain={drain}) must not commit or release the fence"
        );
        assert_eq!(
            worker.qos.as_ref().unwrap().table.next_eligible(&g, t1),
            t1,
            "mid-burst terminating EOS (drain={drain}) must not rewrite or bill any prefix token"
        );
        if drain {
            assert_eq!(worker.qos.as_ref().unwrap().retiring.len(), 1);
            assert_eq!(worker.scheduler.stats().retiring_slots, 1);
        } else {
            assert!(
                drain_events(&mut gen_req).is_empty(),
                "active mid-burst terminating EOS must not deliver post-EOS tokens or finish"
            );
            assert!(worker.active[slot].is_some());
        }
    }

    // 2. Healthy controls: valid burst-tail EOS ([ST, eos], status=2) settles identically on
    //    active and retiring (1 bill for held ST, 0 for EOS, one Termination::Eos), and
    //    ignore_eos=true mid-burst ([eos, x], status=1) stays legal and bills both tokens.
    for drain in [false, true] {
        let (_sender, receiver) = mpsc::channel();
        let mut worker = fixture.worker(receiver);
        worker.scheduler.enable_speculation(&[1, 4]).unwrap();
        worker.scheduler.fixed_speculative_width(Some(4)).unwrap();
        let mut seq = 0u64;
        let g = paced_grant(73 + u8::from(drain), 2, t0);
        let (mut req, mut gen_req) =
            incoming_with_qos(&fixture, vec![tok_before], 16, g.clone(), 0, Some(t0));
        req.prompt.stop_strings = vec!["STOP".into()];
        worker.enqueue_at(vec![req], t0);
        assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
        let h = drive_single_to_decode_with_token(&mut worker, &mut seq, tok_before, false, t0);
        let _ = drain_events(&mut gen_req);

        let t1 = t0 + Duration::from_millis(500);
        let step = worker.plan_at(t1).unwrap().0.expect("tail eos step");
        seq += 1;
        worker.reserve_and_pack(&step, Fence(seq)).unwrap();
        let live = worker.scheduler.request(h).unwrap();
        let (consumed_before, generated_before) = (live.consumed_tokens, live.generated_tokens);

        if drain {
            gen_req.cancel();
            assert_eq!(
                worker.drain_and_reap_at(t1).unwrap(),
                ControlFlow::Continue(true)
            );
            complete_retired_step(
                &mut worker,
                h,
                step.kind,
                step.token_capacity,
                step.lanes[0].tokens,
                seq,
                consumed_before,
                generated_before,
                &[tok_st, eos],
                2,
                t1,
            );
            assert!(worker.qos.as_ref().unwrap().retiring.is_empty());
        } else {
            complete_step_with_tokens_and_logprobs(
                &mut worker,
                &step,
                seq,
                &[(h.slot as usize, vec![tok_st, eos], 2)],
                false,
                t1,
            );
            if worker.scheduler.request(h).unwrap().phase == RequestPhase::Snapshot {
                let snap = worker.plan_at(t1).unwrap().0.unwrap();
                seq += 1;
                worker.reserve_and_pack(&snap, Fence(seq)).unwrap();
                complete_step_with_tokens_and_logprobs(&mut worker, &snap, seq, &[], false, t1);
            }
            assert!(worker.publish_at(t1).unwrap());
            let events = drain_events(&mut gen_req);
            let finished: Vec<_> = events
                .iter()
                .filter(|ev| {
                    matches!(
                        ev,
                        GenerationEvent::Finished {
                            termination: Termination::Eos,
                            ..
                        }
                    )
                })
                .collect();
            assert_eq!(finished.len(), 1);
        }
        assert_eq!(
            worker.qos.as_ref().unwrap().table.next_eligible(&g, t1),
            t1 + Duration::from_millis(500),
            "valid tail EOS (drain={drain}) must bill held ST (1) and exclude EOS"
        );
    }

    for drain in [false, true] {
        let (_sender, receiver) = mpsc::channel();
        let mut worker = fixture.worker(receiver);
        worker.scheduler.enable_speculation(&[1, 4]).unwrap();
        worker.scheduler.fixed_speculative_width(Some(4)).unwrap();
        let mut seq = 0u64;
        let g = paced_grant(75 + u8::from(drain), 2, t0);
        let (mut req, mut gen_req) =
            incoming_with_qos(&fixture, vec![tok_before], 16, g.clone(), 0, Some(t0));
        req.prompt.ignore_eos = true;
        worker.enqueue_at(vec![req], t0);
        assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
        let h = drive_single_to_decode_with_token(&mut worker, &mut seq, tok_before, false, t0);
        let _ = drain_events(&mut gen_req);

        let t1 = t0 + Duration::from_millis(500);
        let step = worker.plan_at(t1).unwrap().0.expect("ignore_eos step");
        seq += 1;
        worker.reserve_and_pack(&step, Fence(seq)).unwrap();
        let live = worker.scheduler.request(h).unwrap();
        let (consumed_before, generated_before) = (live.consumed_tokens, live.generated_tokens);
        if drain {
            gen_req.cancel();
            assert_eq!(
                worker.drain_and_reap_at(t1).unwrap(),
                ControlFlow::Continue(true)
            );
            complete_retired_step(
                &mut worker,
                h,
                step.kind,
                step.token_capacity,
                step.lanes[0].tokens,
                seq,
                consumed_before,
                generated_before,
                &[eos, tok_x],
                1,
                t1,
            );
        } else {
            complete_step_with_tokens_and_logprobs(
                &mut worker,
                &step,
                seq,
                &[(h.slot as usize, vec![eos, tok_x], 1)],
                false,
                t1,
            );
        }
        assert_eq!(
            worker.qos.as_ref().unwrap().table.next_eligible(&g, t1),
            t1 + Duration::from_secs(1),
            "ignore_eos=true mid-burst [eos, x] (drain={drain}) must stay legal and bill 2"
        );
    }
}

#[test]
fn active_and_retiring_enforce_terminal_eos_status_and_reject_post_terminal_pipelined_frames() {
    let mut fixture = byte_fallback_fixture();
    fixture.config.speculative_widths = vec![];
    fixture.config.speculative_fixed_width = None;
    let eos = fixture.config.eos_token_ids[0];
    let tok_before = 0u32;
    let tok_x = 8u32;
    let tok_st = 9u32;
    let t0 = Instant::now();

    let setup_pipelined_decode = |subject: u8, drain: bool| {
        let (sender, receiver) = mpsc::channel();
        let mut worker = fixture.worker(receiver);
        let mut graphs = crate::model::testing::manifest(&fixture.config).graphs;
        graphs.retain(|g| g.kind != GraphKind::Decode || g.batch_capacity == 1);
        for graph in &mut graphs {
            graph.estimated_duration_ns = match graph.kind {
                GraphKind::Decode => 10_000_000_000,
                _ => 100_000,
            };
        }
        worker
            .scheduler
            .advance_to(crate::server::observation::monotonic_ns())
            .unwrap();
        worker.scheduler.measured_graph_durations(&graphs).unwrap();

        let mut seq = 0u64;
        let rev1 = grant(subject, "flash", 1, Lane::Default);
        let (mut req, mut gen_req) =
            incoming_with_qos(&fixture, vec![tok_before], 8, rev1, 0, Some(t0));
        req.prompt.stop_strings = vec!["STOP".into()];
        worker.enqueue_at(vec![req], t0);
        assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
        // Prefill emits "ST" so "ST" is held across the pipelined Decode frames.
        let h = drive_single_to_decode_with_token(&mut worker, &mut seq, tok_st, false, t0);
        let prefill_events = drain_events(&mut gen_req);
        assert_eq!(
            prefill_events.len(),
            1,
            "held prefill token ST must emit only ObservedToken before decode"
        );
        assert!(matches!(
            prefill_events[0],
            GenerationEvent::ObservedToken {
                token,
                timestamp_ns: None,
            } if token == tok_st
        ));

        // Pipeline two Decode frames (seq1, seq2) while unpaced under rev 1.
        let step1 = worker.plan_at(t0).unwrap().0.expect("decode frame 1");
        assert_eq!(step1.kind, GraphKind::Decode);
        seq += 1;
        let seq1 = seq;
        worker.reserve_and_pack(&step1, Fence(seq1)).unwrap();

        let step2 = worker.plan_at(t0).unwrap().0.expect("decode frame 2");
        assert_eq!(step2.kind, GraphKind::Decode);
        seq += 1;
        let seq2 = seq;
        worker.reserve_and_pack(&step2, Fence(seq2)).unwrap();

        // Activate rev 2 (2 tps) via a cancelled policy carrier so billing is observable.
        let mut rev2 = grant(subject, "flash", 2, Lane::Default);
        rev2.rolling = Some(Window {
            tps: 2,
            until: t0 + Duration::from_secs(60),
        });
        let (carrier, g_carrier) =
            incoming_with_qos(&fixture, vec![tok_x], 4, rev2.clone(), 0, Some(t0));
        worker.enqueue_at(vec![carrier], t0);
        g_carrier.cancel();
        assert_eq!(
            worker.drain_and_reap_at(t0).unwrap(),
            ControlFlow::Continue(true)
        );

        let live = worker.scheduler.request(h).unwrap();
        let (consumed_before, generated_before) = (live.consumed_tokens, live.generated_tokens);
        if drain {
            gen_req.cancel();
            assert_eq!(
                worker.drain_and_reap_at(t0).unwrap(),
                ControlFlow::Continue(true)
            );
            assert_eq!(worker.qos.as_ref().unwrap().retiring.len(), 1);
            let cancel_events = drain_events(&mut gen_req);
            assert_eq!(cancel_events.len(), 1);
            assert!(matches!(
                cancel_events[0],
                GenerationEvent::Finished {
                    prompt_tokens: 1,
                    generated_tokens: 1,
                    reused_prompt_tokens: 0,
                    reason: "stop",
                    termination: Termination::Cancelled,
                    stop_sequence: None,
                }
            ));
        }
        (
            worker,
            sender,
            gen_req,
            h,
            rev2,
            seq1,
            seq2,
            consumed_before,
            generated_before,
        )
    };

    let decode_frame = |slots: usize,
                        handle: RequestHandle,
                        sequence: u64,
                        consumed: u64,
                        generated: u32,
                        token: Option<u32>,
                        status: i64| {
        let mut records = vec![CompletionRecord::default(); slots];
        records[handle.slot as usize] = CompletionRecord {
            generation: handle.generation as i64,
            submission_sequence: sequence as i64,
            consumed_tokens: consumed as i64,
            generated_tokens: generated as i64,
            token_id: token.map_or(-1, i64::from),
            status,
            ..Default::default()
        };
        FrameCompletion {
            logprobs: None,
            prompt_logprobs: None,
            proposal_confidence: None,
            speculative_survival: None,
            outputs: Vec::new(),
            video_outputs: Vec::new(),
            fence: Fence(sequence),
            graph_index: 0,
            timing: Default::default(),
            records: records.into(),
        }
    };

    // 1. status=1 terminating EOS before max_new_tokens (generated=2 < 8) must fail closed on
    //    BOTH active and retiring lanes without advancing the fence or charging held "ST".
    for drain in [false, true] {
        let (
            mut worker,
            _sender,
            mut gen_req,
            h,
            rev2,
            seq1,
            _seq2,
            consumed_before,
            generated_before,
        ) = setup_pipelined_decode(80 + u8::from(drain), drain);
        let completed_before = worker.scheduler.completed();
        let bad_f1 = decode_frame(
            worker.config.limits.request_capacity(),
            h,
            seq1,
            consumed_before + 1,
            generated_before + 1,
            Some(eos),
            1,
        );
        let err = worker
            .complete_at(GraphKind::Decode, bad_f1, t0)
            .expect_err("status=1 terminating EOS before max_new_tokens must fail closed");
        assert!(
            matches!(err, Error::Execution(ExecutionError::Completion(_))),
            "status=1 EOS before budget (drain={drain}) must fail with ExecutionError::Completion, got {err:?}"
        );
        assert_eq!(worker.scheduler.completed(), completed_before);
        assert_eq!(
            worker.qos.as_ref().unwrap().table.next_eligible(&rev2, t0),
            t0
        );
        assert!(
            drain_events(&mut gen_req).is_empty(),
            "rejected status=1 EOS frame (drain={drain}) must emit no events"
        );
        if drain {
            assert_eq!(worker.qos.as_ref().unwrap().retiring.len(), 1);
            assert_eq!(worker.scheduler.stats().retiring_slots, 1);
        } else {
            assert_eq!(
                worker.active[h.slot as usize].as_ref().unwrap().last_token,
                Some(tok_st)
            );
            assert_eq!(
                worker.scheduler.request(h).unwrap().generated_tokens,
                generated_before
            );
        }
    }

    // 2. Valid pipelined EOS control: f1 emits [eos] with status=2, f2 drains as a finished no-op
    //    ([], status=2). Both active and retiring keep the fence/slot occupied until f2, produce
    //    one terminal outcome, and charge exactly 1 accepted billable token (held "ST", never EOS),
    //    while keeping terminal EOS presentation distinct from accepted output billing.
    for drain in [false, true] {
        let (
            mut worker,
            _sender,
            mut gen_req,
            h,
            rev2,
            seq1,
            seq2,
            consumed_before,
            generated_before,
        ) = setup_pipelined_decode(82 + u8::from(drain), drain);
        let f1 = decode_frame(
            worker.config.limits.request_capacity(),
            h,
            seq1,
            consumed_before + 1,
            generated_before + 1,
            Some(eos),
            2,
        );
        worker.complete_at(GraphKind::Decode, f1, t0).unwrap();
        assert_eq!(worker.scheduler.completed(), Fence(seq1));
        if drain {
            assert_eq!(
                worker.qos.as_ref().unwrap().retiring.len(),
                1,
                "retiring slot must stay fenced until pipelined f2 completes"
            );
            assert_eq!(worker.scheduler.stats().retiring_slots, 1);
            assert!(drain_events(&mut gen_req).is_empty());
            // Retiring f1 already observes terminal status=2 + EOS and settles held ST once.
            assert_eq!(
                worker.qos.as_ref().unwrap().table.next_eligible(&rev2, t0),
                t0 + Duration::from_millis(500)
            );
        } else {
            assert!(matches!(
                worker.scheduler.request(h).unwrap().phase,
                RequestPhase::Finishing | RequestPhase::Snapshot
            ));
            let f1_events = drain_events(&mut gen_req);
            assert_eq!(
                f1_events.len(),
                1,
                "valid active f1 terminating EOS must emit only ObservedToken(eos) while ST stays held"
            );
            assert!(matches!(
                f1_events[0],
                GenerationEvent::ObservedToken {
                    token,
                    timestamp_ns: None,
                } if token == eos
            ));
            assert_eq!(
                worker.active[h.slot as usize].as_ref().unwrap().last_token,
                Some(eos)
            );
            assert_eq!(
                worker.qos.as_ref().unwrap().table.next_eligible(&rev2, t0),
                t0
            );
            assert!(!worker.publish_at(t0).unwrap());
        }

        let f2 = decode_frame(
            worker.config.limits.request_capacity(),
            h,
            seq2,
            consumed_before + 1,
            generated_before + 1,
            None,
            2,
        );
        worker.complete_at(GraphKind::Decode, f2, t0).unwrap();
        assert_eq!(worker.scheduler.completed(), Fence(seq2));
        if drain {
            assert!(worker.qos.as_ref().unwrap().retiring.is_empty());
            assert_eq!(worker.scheduler.stats().retiring_slots, 0);
            assert!(drain_events(&mut gen_req).is_empty());
        } else {
            assert!(
                drain_events(&mut gen_req).is_empty(),
                "valid finished no-op f2 must emit no events before publish_at"
            );
            assert_eq!(
                worker.qos.as_ref().unwrap().table.next_eligible(&rev2, t0),
                t0
            );
            if worker.scheduler.request(h).unwrap().phase == RequestPhase::Snapshot {
                let snap = worker.plan_at(t0).unwrap().0.expect("terminal snapshot");
                assert_eq!(snap.kind, GraphKind::Snapshot);
                let snap_seq = seq2 + 1;
                worker.reserve_and_pack(&snap, Fence(snap_seq)).unwrap();
                complete_step_with_tokens_and_logprobs(
                    &mut worker,
                    &snap,
                    snap_seq,
                    &[],
                    false,
                    t0,
                );
                assert!(drain_events(&mut gen_req).is_empty());
            }
            assert!(worker.publish_at(t0).unwrap());
            assert!(worker.active.iter().all(Option::is_none));
            let events = drain_events(&mut gen_req);
            assert_eq!(events.len(), 2);
            assert!(matches!(
                &events[0],
                GenerationEvent::Protocol(pieces)
                    if pieces == &vec![
                        Piece::Token(tok_st),
                        Piece::Text("ST".into()),
                        Piece::Token(eos),
                    ]
            ));
            assert!(matches!(
                events[1],
                GenerationEvent::Finished {
                    prompt_tokens: 1,
                    generated_tokens: 2,
                    reused_prompt_tokens: 0,
                    reason: "stop",
                    termination: Termination::Eos,
                    stop_sequence: None,
                }
            ));
        }
        assert_eq!(
            worker.qos.as_ref().unwrap().table.next_eligible(&rev2, t0),
            t0 + Duration::from_millis(500),
            "valid pipelined EOS (drain={drain}) must charge exactly held ST (1) once"
        );
    }

    // 3. Post-terminal pipelined emission: after f1 finishes on device ([eos], status=2), a
    //    trailing f2 that emits [x] with status=2 MUST fail closed on BOTH active and retiring
    //    lanes without emitting events, billing x, mutating request state, or releasing fence seq2.
    for drain in [false, true] {
        let (
            mut worker,
            _sender,
            mut gen_req,
            h,
            rev2,
            seq1,
            seq2,
            consumed_before,
            generated_before,
        ) = setup_pipelined_decode(84 + u8::from(drain), drain);
        let f1 = decode_frame(
            worker.config.limits.request_capacity(),
            h,
            seq1,
            consumed_before + 1,
            generated_before + 1,
            Some(eos),
            2,
        );
        worker.complete_at(GraphKind::Decode, f1, t0).unwrap();
        let completed_after_f1 = worker.scheduler.completed();
        assert_eq!(completed_after_f1, Fence(seq1));
        if drain {
            assert!(drain_events(&mut gen_req).is_empty());
            assert_eq!(worker.qos.as_ref().unwrap().retiring.len(), 1);
            assert_eq!(worker.scheduler.stats().retiring_slots, 1);
            assert_eq!(
                worker.qos.as_ref().unwrap().table.next_eligible(&rev2, t0),
                t0 + Duration::from_millis(500)
            );
        } else {
            let f1_events = drain_events(&mut gen_req);
            assert_eq!(
                f1_events.len(),
                1,
                "valid f1 terminating EOS must emit only ObservedToken(eos) before bad f2"
            );
            assert!(matches!(
                f1_events[0],
                GenerationEvent::ObservedToken {
                    token,
                    timestamp_ns: None,
                } if token == eos
            ));
            assert_eq!(
                worker.active[h.slot as usize].as_ref().unwrap().last_token,
                Some(eos)
            );
            assert_eq!(
                worker.scheduler.request(h).unwrap().generated_tokens,
                generated_before + 1
            );
            assert_eq!(
                worker.qos.as_ref().unwrap().table.next_eligible(&rev2, t0),
                t0
            );
        }

        let bad_f2 = decode_frame(
            worker.config.limits.request_capacity(),
            h,
            seq2,
            consumed_before + 2,
            generated_before + 2,
            Some(tok_x),
            2,
        );
        let err = worker
            .complete_at(GraphKind::Decode, bad_f2, t0)
            .expect_err("post-terminal pipelined token emission must fail closed");
        assert!(
            matches!(err, Error::Execution(ExecutionError::Completion(_))),
            "post-terminal f2 emission (drain={drain}) must fail with ExecutionError::Completion, got {err:?}"
        );
        assert_eq!(
            worker.scheduler.completed(),
            completed_after_f1,
            "post-terminal f2 rejection (drain={drain}) must not release fence seq2 early"
        );
        assert!(
            drain_events(&mut gen_req).is_empty(),
            "rejected post-terminal f2 (drain={drain}) must emit no events"
        );
        if drain {
            assert_eq!(worker.qos.as_ref().unwrap().retiring.len(), 1);
            assert_eq!(worker.scheduler.stats().retiring_slots, 1);
            // Only held "ST" from valid f1 was billed; post-terminal tok_x must not add debt.
            assert_eq!(
                worker.qos.as_ref().unwrap().table.next_eligible(&rev2, t0),
                t0 + Duration::from_millis(500)
            );
        } else {
            assert_eq!(
                worker.active[h.slot as usize].as_ref().unwrap().last_token,
                Some(eos)
            );
            assert_eq!(
                worker.scheduler.request(h).unwrap().generated_tokens,
                generated_before + 1
            );
            assert_eq!(
                worker.qos.as_ref().unwrap().table.next_eligible(&rev2, t0),
                t0
            );
        }
    }

    // 4. Negative control: after f1 finishes on device (status=2), a trailing f2 with status=1
    //    and 0 emitted tokens is already rejected upstream for live Finishing/Snapshot lanes
    //    (scheduler.rs:4233-4237) and also fails closed for retiring lanes with no state/charge change.
    for drain in [false, true] {
        let (
            mut worker,
            _sender,
            mut gen_req,
            h,
            rev2,
            seq1,
            seq2,
            consumed_before,
            generated_before,
        ) = setup_pipelined_decode(86 + u8::from(drain), drain);
        let f1 = decode_frame(
            worker.config.limits.request_capacity(),
            h,
            seq1,
            consumed_before + 1,
            generated_before + 1,
            Some(eos),
            2,
        );
        worker.complete_at(GraphKind::Decode, f1, t0).unwrap();
        if drain {
            assert!(drain_events(&mut gen_req).is_empty());
            assert_eq!(
                worker.qos.as_ref().unwrap().table.next_eligible(&rev2, t0),
                t0 + Duration::from_millis(500)
            );
        } else {
            let f1_events = drain_events(&mut gen_req);
            assert_eq!(f1_events.len(), 1);
            assert!(matches!(
                f1_events[0],
                GenerationEvent::ObservedToken {
                    token,
                    timestamp_ns: None,
                } if token == eos
            ));
            assert_eq!(
                worker.qos.as_ref().unwrap().table.next_eligible(&rev2, t0),
                t0
            );
        }
        let bad_running_f2 = decode_frame(
            worker.config.limits.request_capacity(),
            h,
            seq2,
            consumed_before + 1,
            generated_before + 1,
            None,
            1,
        );
        assert!(
            worker
                .complete_at(GraphKind::Decode, bad_running_f2, t0)
                .is_err(),
            "status=1 trailing frame after device finish (drain={drain}) must be rejected"
        );
        assert_eq!(worker.scheduler.completed(), Fence(seq1));
        assert!(
            drain_events(&mut gen_req).is_empty(),
            "rejected status=1 trailing frame (drain={drain}) must emit no events"
        );
        if drain {
            assert_eq!(worker.qos.as_ref().unwrap().retiring.len(), 1);
            assert_eq!(worker.scheduler.stats().retiring_slots, 1);
            assert_eq!(
                worker.qos.as_ref().unwrap().table.next_eligible(&rev2, t0),
                t0 + Duration::from_millis(500)
            );
        } else {
            assert_eq!(
                worker.active[h.slot as usize].as_ref().unwrap().last_token,
                Some(eos)
            );
            assert_eq!(
                worker.scheduler.request(h).unwrap().generated_tokens,
                generated_before + 1
            );
            assert_eq!(
                worker.qos.as_ref().unwrap().table.next_eligible(&rev2, t0),
                t0
            );
        }
    }
}

#[test]
fn retiring_over_budget_overlong_and_zero_capacity_speculative_grammar_fail_closed() {
    let mut fixture = Fixture::reasoning();
    fixture.config.speculative_widths = vec![1, 4];
    fixture.config.speculative_fixed_width = Some(4);
    let tok_a = fixture.frontend.tokenizer().token_to_id("a").unwrap();
    let tok_c = fixture.frontend.tokenizer().token_to_id("c").unwrap();
    let tok_d = fixture.frontend.tokenizer().token_to_id("d").unwrap();
    let tok_x = fixture.frontend.tokenizer().token_to_id("x").unwrap();
    let vocab = fixture.config.contract.vocabulary;
    let t0 = Instant::now();

    let delimiters = crate::model::reasoning_delimiter_tokens(
        &fixture.frontend,
        &fixture.config.contract.frontend,
    )
    .unwrap();
    let compiler = GrammarCompiler::new(
        fixture.frontend.tokenizer(),
        vocab,
        &fixture.config.eos_token_ids,
        &delimiters,
    )
    .unwrap();
    let make_grammar = || compiler.compile_lark_in(r#"start: "a" "b""#, None).unwrap();

    // 1. Real Worker retiring over-budget speculative drain (max_new_tokens=3, drain claims
    //    generated_tokens=4) must fail closed before scheduler.complete without releasing the
    //    fence or billing held/over-budget tokens.
    {
        let (_sender, receiver) = mpsc::channel();
        let mut worker = fixture.worker(receiver);
        worker.scheduler.enable_speculation(&[1, 4]).unwrap();
        worker.scheduler.fixed_speculative_width(Some(4)).unwrap();
        let mut seq = 0u64;
        let mut g = paced_grant(90, 2, t0);
        g.max_concurrent = Some(1);
        let (mut req, gen_req) =
            incoming_with_qos(&fixture, vec![tok_c], 3, g.clone(), 0, Some(t0));
        req.prompt.stop_strings = vec!["ab".into()];
        req.prompt.reasoning_start = Some(false);
        worker.enqueue_at(vec![req], t0);
        assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
        // Prefill emits "a" (held by stop_strings=["ab"], 0 initial debt, generated=1).
        let h = drive_single_to_decode_with_token(&mut worker, &mut seq, tok_a, false, t0);

        let step = worker.plan_at(t0).unwrap().0.expect("speculative step");
        assert_eq!(step.kind, GraphKind::Speculative);
        seq += 1;
        worker.reserve_and_pack(&step, Fence(seq)).unwrap();
        let live = worker.scheduler.request(h).unwrap();
        let (consumed_before, generated_before) = (live.consumed_tokens, live.generated_tokens);
        let completed_before = worker.scheduler.completed();

        gen_req.cancel();
        assert_eq!(
            worker.drain_and_reap_at(t0).unwrap(),
            ControlFlow::Continue(true)
        );
        assert_eq!(worker.qos.as_ref().unwrap().retiring.len(), 1);

        let slot = h.slot as usize;
        let mut records = vec![CompletionRecord::default(); worker.config.limits.request_capacity()];
        let mut vec_tokens = vec![-1i64; 8usize.max(step.token_capacity)];
        vec_tokens[0] = i64::from(tok_c);
        vec_tokens[1] = i64::from(tok_d);
        vec_tokens[2] = i64::from(tok_x);
        records[slot] = CompletionRecord {
            generation: h.generation as i64,
            submission_sequence: seq as i64,
            consumed_tokens: (consumed_before + 3) as i64,
            generated_tokens: (generated_before + 3) as i64, // 4 > max_new_tokens (3)
            token_id: i64::from(tok_x),
            status: 2,
            vector: Some(crate::execution::TokenVector {
                emitted_count: 3,
                offered_drafts: 3,
                accepted_drafts: 2,
                verification_width: step.token_capacity as i64,
                draft_cache_consumed: (consumed_before + 2) as i64,
                tokens: vec_tokens,
                ..Default::default()
            }),
            ..Default::default()
        };
        let err = worker
            .complete_at(
                step.kind,
                FrameCompletion {
                    logprobs: None,
                    prompt_logprobs: None,
                    proposal_confidence: None,
                    speculative_survival: None,
                    outputs: Vec::new(),
            video_outputs: Vec::new(),
                    fence: Fence(seq),
                    graph_index: 0,
                    timing: Default::default(),
                    records: records.into(),
                },
                t0,
            )
            .expect_err("retiring over-budget speculative drain must fail closed");
        assert!(matches!(err, Error::Execution(ExecutionError::Completion(_))));
        assert_eq!(worker.scheduler.completed(), completed_before);
        assert_eq!(worker.qos.as_ref().unwrap().retiring.len(), 1);
        assert_eq!(worker.scheduler.stats().retiring_slots, 1);
        assert_eq!(
            worker.qos.as_ref().unwrap().table.next_eligible(&g, t0),
            t0
        );
    }

    // 2. Upstream negative controls proving live over-budget completions and overlong admissions
    //    are already rejected by scheduler.rs:4221 and scheduler.rs:2656-2670.
    {
        let (_sender, receiver) = mpsc::channel();
        let mut worker = fixture.worker(receiver);
        worker.scheduler.enable_speculation(&[1, 4]).unwrap();
        worker.scheduler.fixed_speculative_width(Some(4)).unwrap();

        let (overlong_req, _gen_overlong) = fixture.incoming(
            vec![tok_a; fixture.config.limits.max_sequence_tokens],
            1,
        );
        assert!(
            matches!(
                worker.scheduler.plan_admission(&overlong_req.spec()),
                Err(Error::Admission(AdmissionError::Invalid(_)))
            ),
            "prompt + max_new_tokens > max_sequence_tokens must fail upstream"
        );

        let mut seq = 0u64;
        let (req, _gen_req) = fixture.incoming(vec![tok_c], 3);
        worker.enqueue_at(vec![req], t0);
        assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
        let h = drive_single_to_decode_with_token(&mut worker, &mut seq, tok_a, false, t0);
        let step = worker.plan_at(t0).unwrap().0.expect("live speculative step");
        seq += 1;
        worker.reserve_and_pack(&step, Fence(seq)).unwrap();
        let live = worker.scheduler.request(h).unwrap();
        let slot = h.slot as usize;
        let mut records = vec![CompletionRecord::default(); worker.config.limits.request_capacity()];
        let mut vec_tokens = vec![-1i64; 8usize.max(step.token_capacity)];
        vec_tokens[0] = i64::from(tok_c);
        vec_tokens[1] = i64::from(tok_d);
        vec_tokens[2] = i64::from(tok_x);
        records[slot] = CompletionRecord {
            generation: h.generation as i64,
            submission_sequence: seq as i64,
            consumed_tokens: (live.consumed_tokens + 3) as i64,
            generated_tokens: (live.generated_tokens + 3) as i64, // 4 > 3
            token_id: i64::from(tok_x),
            status: 2,
            vector: Some(crate::execution::TokenVector {
                emitted_count: 3,
                offered_drafts: 3,
                accepted_drafts: 2,
                verification_width: step.token_capacity as i64,
                draft_cache_consumed: (live.consumed_tokens + 2) as i64,
                tokens: vec_tokens,
                ..Default::default()
            }),
            ..Default::default()
        };
        assert!(
            worker
                .complete_at(
                    step.kind,
                    FrameCompletion {
                        logprobs: None,
                        prompt_logprobs: None,
                        proposal_confidence: None,
                        speculative_survival: None,
                        outputs: Vec::new(),
            video_outputs: Vec::new(),
                        fence: Fence(seq),
                        graph_index: 0,
                        timing: Default::default(),
                        records: records.into(),
                    },
                    t0,
                )
                .is_err(),
            "live over-budget completion must be rejected upstream by scheduler.rs:4221"
        );
    }

    // 3. Direct RetiringQos::consume_drained_tokens checks for over-budget and overlong
    //    one-shot drains with a held stop prefix "a": both must fail closed with 0 flushed/billed
    //    tokens, whereas a valid in-budget one-shot rollback flushes held "a" + accepted "d" (2)
    //    and excludes trailing rolled-back tokens.
    let make_retiring_with_one_shot =
        |accounted: u32, max_new_tokens: u32, prompt_tokens: usize, max_sequence_tokens: usize| {
            let mut text_stops =
                crate::server::stops::TextStops::new(&fixture.frontend, vec!["ab".into()]).unwrap();
            let (_, matched, initial) = text_stops.push_billable(tok_a, true).unwrap();
            assert!(!matched && initial == 0);
            qos::RetiringQos {
                handle: RequestHandle {
                    slot: 0,
                    generation: 1,
                },
                grant: paced_grant(91, 2, t0),
                through: Fence(2),
                sampling_through: Some(Fence(2)),
                accounted_generated_tokens: accounted,
                async_grammar: false,
                acceptor: Some(qos::DrainAcceptor {
                    tml_guard: None,
                    grammar: None,
                    reasoning: None,
                    stops: crate::server::stops::TokenStops::new(vec![], vocab).unwrap(),
                    text_stops: Some(text_stops),
                    ignore_eos: false,
                    logprobs: false,
                    one_shot_mask_active: true,
                    max_new_tokens,
                    prompt_tokens,
                    max_sequence_tokens,
                    reasoning_cut_after: None,
                    can_toggle_in_place: false,
                }),
            }
        };

    let spec_burst_record = |generated: i64| CompletionRecord {
        generation: 1,
        submission_sequence: 2,
        consumed_tokens: generated + 1,
        generated_tokens: generated,
        token_id: i64::from(tok_c),
        status: 1,
        vector: Some(crate::execution::TokenVector {
            emitted_count: 2,
            offered_drafts: 2,
            accepted_drafts: 1,
            verification_width: 4,
            draft_cache_consumed: generated,
            tokens: vec![i64::from(tok_d), i64::from(tok_c), -1, -1, -1, -1, -1, -1],
            ..Default::default()
        }),
        ..Default::default()
    };

    // Over-budget (generated 4 > max_new_tokens 2): fail closed, 0 flush.
    let mut over_budget = make_retiring_with_one_shot(2, 2, 1, 128);
    let err = over_budget
        .consume_drained_tokens(
            Fence(2),
            &spec_burst_record(4),
            None,
            &fixture.config.eos_token_ids,
            vocab,
        )
        .expect_err("over-budget drain must fail closed");
    assert!(matches!(err, Error::Execution(ExecutionError::Completion(_))));
    assert!(over_budget.acceptor.is_none());
    assert_eq!(over_budget.flush_on_retire(), 0);

    // Overlong (prompt 127 + generated 3 = 130 > max_sequence_tokens 128): fail closed, 0 flush.
    let mut overlong = make_retiring_with_one_shot(1, 8, 127, 128);
    let err = overlong
        .consume_drained_tokens(
            Fence(2),
            &spec_burst_record(3),
            None,
            &fixture.config.eos_token_ids,
            vocab,
        )
        .expect_err("overlong drain must fail closed");
    assert!(matches!(err, Error::Execution(ExecutionError::Completion(_))));
    assert!(overlong.acceptor.is_none());
    assert_eq!(overlong.flush_on_retire(), 0);

    // Healthy control: valid in-budget one-shot rollback flushes held "a" + accepted "d" (2)
    // and excludes the trailing rolled-back token "c".
    let mut valid_rollback = make_retiring_with_one_shot(1, 4, 1, 128);
    assert_eq!(
        valid_rollback
            .consume_drained_tokens(
                Fence(2),
                &spec_burst_record(3),
                None,
                &fixture.config.eos_token_ids,
                vocab,
            )
            .unwrap(),
        2
    );
    assert!(valid_rollback.acceptor.is_none());
    let _ = make_grammar();
}

#[test]
fn retiring_inconsistent_vector_and_step_geometry_fail_closed_without_bypassing_device_errors() {
    let fixture = byte_fallback_fixture();
    let tok_before = 0u32;
    let tok_x = 8u32;
    let tok_st = 9u32;
    let vocab = fixture.config.contract.vocabulary;
    let t0 = Instant::now();

    let setup_retiring_spec = |subject: u8| {
        let (sender, receiver) = mpsc::channel();
        let mut worker = fixture.worker(receiver);
        worker.scheduler.enable_speculation(&[1, 4]).unwrap();
        worker.scheduler.fixed_speculative_width(Some(4)).unwrap();
        let mut seq = 0u64;
        let g = paced_grant(subject, 2, t0);
        let (mut req, gen_req) =
            incoming_with_qos(&fixture, vec![tok_before], 16, g.clone(), 0, Some(t0));
        req.prompt.stop_strings = vec!["STOP".into()];
        worker.enqueue_at(vec![req], t0);
        assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
        let h = drive_single_to_decode_with_token(&mut worker, &mut seq, tok_st, false, t0);
        let step = worker.plan_at(t0).unwrap().0.expect("speculative step");
        assert_eq!(step.kind, GraphKind::Speculative);
        seq += 1;
        worker.reserve_and_pack(&step, Fence(seq)).unwrap();
        let live = worker.scheduler.request(h).unwrap();
        let (consumed_before, generated_before) = (live.consumed_tokens, live.generated_tokens);
        let completed_before = worker.scheduler.completed();
        gen_req.cancel();
        assert_eq!(
            worker.drain_and_reap_at(t0).unwrap(),
            ControlFlow::Continue(true)
        );
        assert_eq!(worker.qos.as_ref().unwrap().retiring.len(), 1);
        (
            worker,
            sender,
            h,
            g,
            step,
            seq,
            consumed_before,
            generated_before,
            completed_before,
        )
    };

    // 1. Retiring vector.emitted_count > count (emitted_count=3, generated delta=2): internally
    //    valid TokenVector passes validate_vector and model::validate_completion, yet must fail
    //    closed without silently truncating/rewriting the vector or releasing the fence early.
    {
        let (
            mut worker,
            _sender,
            h,
            g,
            step,
            seq,
            consumed_before,
            generated_before,
            completed_before,
        ) = setup_retiring_spec(92);
        let slot = h.slot as usize;
        let mut records = vec![CompletionRecord::default(); worker.config.limits.request_capacity()];
        let mut vec_tokens = vec![-1i64; 8usize.max(step.token_capacity)];
        vec_tokens[0] = i64::from(tok_before);
        vec_tokens[1] = i64::from(tok_x);
        vec_tokens[2] = i64::from(tok_st);
        records[slot] = CompletionRecord {
            generation: h.generation as i64,
            submission_sequence: seq as i64,
            consumed_tokens: (consumed_before + 2) as i64,
            generated_tokens: (generated_before + 2) as i64,
            token_id: i64::from(tok_st),
            status: 1,
            vector: Some(crate::execution::TokenVector {
                emitted_count: 3,
                offered_drafts: 3,
                accepted_drafts: 2,
                verification_width: step.token_capacity as i64,
                draft_cache_consumed: (consumed_before + 1) as i64,
                tokens: vec_tokens,
                ..Default::default()
            }),
            ..Default::default()
        };
        let err = worker
            .complete_at(
                step.kind,
                FrameCompletion {
                    logprobs: None,
                    prompt_logprobs: None,
                    proposal_confidence: None,
                    speculative_survival: None,
                    outputs: Vec::new(),
            video_outputs: Vec::new(),
                    fence: Fence(seq),
                    graph_index: 0,
                    timing: Default::default(),
                    records: records.into(),
                },
                t0,
            )
            .expect_err("vector.emitted_count > delta must fail closed");
        assert!(matches!(err, Error::Execution(ExecutionError::Completion(_))));
        assert_eq!(worker.scheduler.completed(), completed_before);
        assert_eq!(worker.qos.as_ref().unwrap().retiring.len(), 1);
        assert_eq!(worker.qos.as_ref().unwrap().table.next_eligible(&g, t0), t0);
    }

    // 2. Retiring count == 0 with vector.emitted_count == 1 must fail closed rather than skipping
    //    record.vector when delta == 0.
    {
        let (
            mut worker,
            _sender,
            h,
            g,
            step,
            seq,
            consumed_before,
            generated_before,
            completed_before,
        ) = setup_retiring_spec(93);
        let slot = h.slot as usize;
        let mut records = vec![CompletionRecord::default(); worker.config.limits.request_capacity()];
        let mut vec_tokens = vec![-1i64; 8usize.max(step.token_capacity)];
        vec_tokens[0] = i64::from(tok_x);
        records[slot] = CompletionRecord {
            generation: h.generation as i64,
            submission_sequence: seq as i64,
            consumed_tokens: consumed_before as i64,
            generated_tokens: generated_before as i64,
            token_id: i64::from(tok_x),
            status: 2,
            vector: Some(crate::execution::TokenVector {
                emitted_count: 1,
                offered_drafts: 3,
                accepted_drafts: 0,
                verification_width: step.token_capacity as i64,
                draft_cache_consumed: consumed_before.saturating_sub(1) as i64,
                tokens: vec_tokens,
                ..Default::default()
            }),
            ..Default::default()
        };
        let err = worker
            .complete_at(
                step.kind,
                FrameCompletion {
                    logprobs: None,
                    prompt_logprobs: None,
                    proposal_confidence: None,
                    speculative_survival: None,
                    outputs: Vec::new(),
            video_outputs: Vec::new(),
                    fence: Fence(seq),
                    graph_index: 0,
                    timing: Default::default(),
                    records: records.into(),
                },
                t0,
            )
            .expect_err("vector.emitted_count == 1 with delta == 0 must fail closed");
        assert!(matches!(err, Error::Execution(ExecutionError::Completion(_))));
        assert_eq!(worker.scheduler.completed(), completed_before);
        assert_eq!(worker.qos.as_ref().unwrap().retiring.len(), 1);
        assert_eq!(worker.qos.as_ref().unwrap().table.next_eligible(&g, t0), t0);
    }

    // 3. Retiring Speculative lane missing its TokenVector must fail closed (matching
    //    scheduler.rs:4206-4208 for live lanes).
    {
        let (
            mut worker,
            _sender,
            h,
            g,
            step,
            seq,
            consumed_before,
            generated_before,
            completed_before,
        ) = setup_retiring_spec(94);
        let slot = h.slot as usize;
        let mut records = vec![CompletionRecord::default(); worker.config.limits.request_capacity()];
        records[slot] = CompletionRecord {
            generation: h.generation as i64,
            submission_sequence: seq as i64,
            consumed_tokens: (consumed_before + 1) as i64,
            generated_tokens: (generated_before + 1) as i64,
            token_id: i64::from(tok_x),
            status: 1,
            vector: None,
            ..Default::default()
        };
        let err = worker
            .complete_at(
                step.kind,
                FrameCompletion {
                    logprobs: None,
                    prompt_logprobs: None,
                    proposal_confidence: None,
                    speculative_survival: None,
                    outputs: Vec::new(),
            video_outputs: Vec::new(),
                    fence: Fence(seq),
                    graph_index: 0,
                    timing: Default::default(),
                    records: records.into(),
                },
                t0,
            )
            .expect_err("retiring speculative completion without vector must fail closed");
        assert!(matches!(err, Error::Execution(ExecutionError::Completion(_))));
        assert_eq!(worker.scheduler.completed(), completed_before);
        assert_eq!(worker.qos.as_ref().unwrap().retiring.len(), 1);
        assert_eq!(worker.qos.as_ref().unwrap().table.next_eligible(&g, t0), t0);
    }

    // 4. Retiring width-1 Decode lane: multi-token vector (count=2 > width=1), running zero-token
    //    completion (status=1, count=0), and invalid status=4 all fail closed before commit.
    let mut decode_fixture = byte_fallback_fixture();
    decode_fixture.config.speculative_widths = vec![];
    decode_fixture.config.speculative_fixed_width = None;
    for case in 0..3u8 {
        let (_sender, receiver) = mpsc::channel();
        let mut worker = decode_fixture.worker(receiver);
        let mut seq = 0u64;
        let g = paced_grant(95 + case, 2, t0);
        let (mut req, gen_req) =
            incoming_with_qos(&decode_fixture, vec![tok_before], 16, g.clone(), 0, Some(t0));
        req.prompt.stop_strings = vec!["STOP".into()];
        worker.enqueue_at(vec![req], t0);
        assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
        let h = drive_single_to_decode_with_token(&mut worker, &mut seq, tok_st, false, t0);
        let step = worker.plan_at(t0).unwrap().0.expect("decode step");
        assert_eq!(step.kind, GraphKind::Decode);
        seq += 1;
        worker.reserve_and_pack(&step, Fence(seq)).unwrap();
        let live = worker.scheduler.request(h).unwrap();
        let (consumed_before, generated_before) = (live.consumed_tokens, live.generated_tokens);
        let completed_before = worker.scheduler.completed();
        gen_req.cancel();
        assert_eq!(
            worker.drain_and_reap_at(t0).unwrap(),
            ControlFlow::Continue(true)
        );

        let slot = h.slot as usize;
        let mut records = vec![CompletionRecord::default(); worker.config.limits.request_capacity()];
        records[slot] = match case {
            // Decode count=2 > width=1 with forged vector
            0 => CompletionRecord {
                generation: h.generation as i64,
                submission_sequence: seq as i64,
                consumed_tokens: (consumed_before + 2) as i64,
                generated_tokens: (generated_before + 2) as i64,
                token_id: i64::from(tok_x),
                status: 1,
                vector: Some(crate::execution::TokenVector {
                    emitted_count: 2,
                    offered_drafts: 1,
                    accepted_drafts: 1,
                    verification_width: 2,
                    draft_cache_consumed: -1,
                    tokens: vec![i64::from(tok_before), i64::from(tok_x), -1, -1],
                    ..Default::default()
                }),
                ..Default::default()
            },
            // Decode running zero-token completion (status=1, count=0)
            1 => CompletionRecord {
                generation: h.generation as i64,
                submission_sequence: seq as i64,
                consumed_tokens: (consumed_before + 1) as i64,
                generated_tokens: generated_before as i64,
                token_id: -1,
                status: 1,
                ..Default::default()
            },
            // Invalid status=4 with matching generation and submission_sequence
            _ => CompletionRecord {
                generation: h.generation as i64,
                submission_sequence: seq as i64,
                consumed_tokens: (consumed_before + 1) as i64,
                generated_tokens: (generated_before + 1) as i64,
                token_id: i64::from(tok_x),
                status: 4,
                ..Default::default()
            },
        };
        let err = worker
            .complete_at(
                step.kind,
                FrameCompletion {
                    logprobs: None,
                    prompt_logprobs: None,
                    proposal_confidence: None,
                    speculative_survival: None,
                    outputs: Vec::new(),
            video_outputs: Vec::new(),
                    fence: Fence(seq),
                    graph_index: 0,
                    timing: Default::default(),
                    records: records.into(),
                },
                t0,
            )
            .expect_err("malformed retiring Decode record must fail closed");
        assert!(
            matches!(err, Error::Execution(ExecutionError::Completion(_))),
            "malformed Decode case #{case} must fail with ExecutionError::Completion, got {err:?}"
        );
        assert_eq!(worker.scheduler.completed(), completed_before);
        assert_eq!(worker.qos.as_ref().unwrap().retiring.len(), 1);
        assert_eq!(worker.qos.as_ref().unwrap().table.next_eligible(&g, t0), t0);
    }

    // 5. Healthy control: retiring device error (status=3, emitted_count=0) is never bypassed or
    //    misclassified as malformed; it commits the fence, retires the slot, and withholds held "ST".
    {
        let (
            mut worker,
            _sender,
            h,
            g,
            step,
            seq,
            consumed_before,
            generated_before,
            _completed_before,
        ) = setup_retiring_spec(98);
        complete_retired_step(
            &mut worker,
            h,
            step.kind,
            step.token_capacity,
            step.lanes[0].tokens,
            seq,
            consumed_before,
            generated_before,
            &[],
            3,
            t0,
        );
        assert_eq!(worker.scheduler.completed(), Fence(seq));
        assert!(worker.qos.as_ref().unwrap().retiring.is_empty());
        assert_eq!(worker.scheduler.stats().retiring_slots, 0);
        assert_eq!(worker.qos.as_ref().unwrap().table.next_eligible(&g, t0), t0);
    }

    // 6. Upstream negative controls already rejected before retiring QoS accounting:
    //    - status=3 with emitted_count=1 (transport.rs:226 validate_vector)
    //    - out-of-vocab token in vector.tokens (model.rs:412-414 validate_completion)
    //    - live lane vector.emitted_count != delta (scheduler.rs:4198-4205)
    {
        let (
            mut worker,
            _sender,
            h,
            _g,
            step,
            seq,
            consumed_before,
            generated_before,
            completed_before,
        ) = setup_retiring_spec(99);
        let slot = h.slot as usize;

        let mut bad_status3 =
            vec![CompletionRecord::default(); worker.config.limits.request_capacity()];
        let mut v3 = vec![-1i64; 8usize.max(step.token_capacity)];
        v3[0] = i64::from(tok_x);
        bad_status3[slot] = CompletionRecord {
            generation: h.generation as i64,
            submission_sequence: seq as i64,
            consumed_tokens: consumed_before as i64,
            generated_tokens: generated_before as i64,
            token_id: i64::from(tok_x),
            status: 3,
            vector: Some(crate::execution::TokenVector {
                emitted_count: 1,
                offered_drafts: 3,
                accepted_drafts: 0,
                verification_width: step.token_capacity as i64,
                draft_cache_consumed: -1,
                tokens: v3,
                ..Default::default()
            }),
            ..Default::default()
        };
        assert!(
            worker
                .complete_at(
                    step.kind,
                    FrameCompletion {
                        logprobs: None,
                        prompt_logprobs: None,
                        proposal_confidence: None,
                        speculative_survival: None,
                        outputs: Vec::new(),
            video_outputs: Vec::new(),
                        fence: Fence(seq),
                        graph_index: 0,
                        timing: Default::default(),
                        records: bad_status3.into(),
                    },
                    t0,
                )
                .is_err(),
            "status=3 with emitted_count=1 must be rejected upstream by transport.rs:226"
        );
        assert_eq!(worker.scheduler.completed(), completed_before);

        let mut bad_oov =
            vec![CompletionRecord::default(); worker.config.limits.request_capacity()];
        let mut voov = vec![-1i64; 8usize.max(step.token_capacity)];
        voov[0] = vocab as i64;
        bad_oov[slot] = CompletionRecord {
            generation: h.generation as i64,
            submission_sequence: seq as i64,
            consumed_tokens: (consumed_before + 1) as i64,
            generated_tokens: (generated_before + 1) as i64,
            token_id: vocab as i64,
            status: 1,
            vector: Some(crate::execution::TokenVector {
                emitted_count: 1,
                offered_drafts: 3,
                accepted_drafts: 0,
                verification_width: step.token_capacity as i64,
                draft_cache_consumed: consumed_before as i64,
                tokens: voov,
                ..Default::default()
            }),
            ..Default::default()
        };
        assert!(
            worker
                .complete_at(
                    step.kind,
                    FrameCompletion {
                        logprobs: None,
                        prompt_logprobs: None,
                        proposal_confidence: None,
                        speculative_survival: None,
                        outputs: Vec::new(),
            video_outputs: Vec::new(),
                        fence: Fence(seq),
                        graph_index: 0,
                        timing: Default::default(),
                        records: bad_oov.into(),
                    },
                    t0,
                )
                .is_err(),
            "out-of-vocab token in vector must be rejected upstream by model.rs:412-414"
        );
        assert_eq!(worker.scheduler.completed(), completed_before);
    }

    {
        let (_sender, receiver) = mpsc::channel();
        let mut worker = fixture.worker(receiver);
        worker.scheduler.enable_speculation(&[1, 4]).unwrap();
        worker.scheduler.fixed_speculative_width(Some(4)).unwrap();
        let mut seq = 0u64;
        let (req, _gen_req) = fixture.incoming(vec![tok_before], 16);
        worker.enqueue_at(vec![req], t0);
        assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
        let h = drive_single_to_decode_with_token(&mut worker, &mut seq, tok_before, false, t0);
        let step = worker.plan_at(t0).unwrap().0.expect("live speculative step");
        seq += 1;
        worker.reserve_and_pack(&step, Fence(seq)).unwrap();
        let live = worker.scheduler.request(h).unwrap();
        let slot = h.slot as usize;
        let mut records = vec![CompletionRecord::default(); worker.config.limits.request_capacity()];
        let mut vec_tokens = vec![-1i64; 8usize.max(step.token_capacity)];
        vec_tokens[0] = i64::from(tok_before);
        vec_tokens[1] = i64::from(tok_x);
        vec_tokens[2] = i64::from(tok_st);
        records[slot] = CompletionRecord {
            generation: h.generation as i64,
            submission_sequence: seq as i64,
            consumed_tokens: (live.consumed_tokens + 2) as i64,
            generated_tokens: (live.generated_tokens + 2) as i64,
            token_id: i64::from(tok_st),
            status: 1,
            vector: Some(crate::execution::TokenVector {
                emitted_count: 3,
                offered_drafts: 3,
                accepted_drafts: 2,
                verification_width: step.token_capacity as i64,
                draft_cache_consumed: (live.consumed_tokens + 1) as i64,
                tokens: vec_tokens,
                ..Default::default()
            }),
            ..Default::default()
        };
        assert!(
            worker
                .complete_at(
                    step.kind,
                    FrameCompletion {
                        logprobs: None,
                        prompt_logprobs: None,
                        proposal_confidence: None,
                        speculative_survival: None,
                        outputs: Vec::new(),
            video_outputs: Vec::new(),
                        fence: Fence(seq),
                        graph_index: 0,
                        timing: Default::default(),
                        records: records.into(),
                    },
                    t0,
                )
                .is_err(),
            "live vector.emitted_count != delta must be rejected upstream by scheduler.rs:4198-4205"
        );
    }
}

#[test]
fn live_and_retiring_reject_extreme_generated_counters_without_panic_or_allocation() {
    let mut decode_fixture = byte_fallback_fixture();
    decode_fixture.config.speculative_widths = vec![];
    decode_fixture.config.speculative_fixed_width = None;
    let tok_before = 0u32;
    let tok_x = 8u32;
    let tok_st = 9u32;
    let vocab = decode_fixture.config.contract.vocabulary;
    let t0 = Instant::now();

    // 1. Live non-vector Decode lane: extreme signed counters (i64::MAX, i64::MIN, -1) must be
    //    rejected cleanly without integer overflow, panic, or unbounded allocation, leaving the
    //    in-flight fence open so a valid normal scalar completion still succeeds afterward.
    {
        let (_sender, receiver) = mpsc::channel();
        let mut worker = decode_fixture.worker(receiver);
        let mut seq = 0u64;
        let g = paced_grant(101, 2, t0);
        let (mut req, mut gen_req) =
            incoming_with_qos(&decode_fixture, vec![tok_before], 16, g.clone(), 0, Some(t0));
        req.prompt.stop_strings = vec!["STOP".into()];
        worker.enqueue_at(vec![req], t0);
        assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
        let h = drive_single_to_decode_with_token(&mut worker, &mut seq, tok_st, false, t0);
        let _ = drain_events(&mut gen_req);

        let step = worker.plan_at(t0).unwrap().0.expect("live decode step");
        assert_eq!(step.kind, GraphKind::Decode);
        seq += 1;
        worker.reserve_and_pack(&step, Fence(seq)).unwrap();
        let live = worker.scheduler.request(h).unwrap();
        let consumed_before = live.consumed_tokens;
        let completed_before = worker.scheduler.completed();
        let slot = h.slot as usize;

        for extreme in [i64::MAX, i64::MIN, -1] {
            let mut records =
                vec![CompletionRecord::default(); worker.config.limits.request_capacity()];
            records[slot] = CompletionRecord {
                generation: h.generation as i64,
                submission_sequence: seq as i64,
                consumed_tokens: (consumed_before + 1) as i64,
                generated_tokens: extreme,
                token_id: i64::from(tok_x),
                status: 1,
                vector: None,
                ..Default::default()
            };
            assert!(
                worker
                    .complete_at(
                        step.kind,
                        FrameCompletion {
                            logprobs: None,
                            prompt_logprobs: None,
                            proposal_confidence: None,
                            speculative_survival: None,
                            outputs: Vec::new(),
            video_outputs: Vec::new(),
                            fence: Fence(seq),
                            graph_index: 0,
                            timing: Default::default(),
                            records: records.into(),
                        },
                        t0,
                    )
                    .is_err(),
                "live Decode completion with generated_tokens={extreme} must fail cleanly"
            );
            assert_eq!(worker.scheduler.completed(), completed_before);
            assert!(drain_events(&mut gen_req).is_empty());
            assert_eq!(worker.qos.as_ref().unwrap().table.next_eligible(&g, t0), t0);
        }

        // Healthy control on the same non-vector Decode path after rejecting extremes.
        complete_step_with_tokens_and_logprobs(
            &mut worker,
            &step,
            seq,
            &[(slot, vec![tok_x], 1)],
            false,
            t0,
        );
        assert_eq!(worker.scheduler.completed(), Fence(seq));
        assert_eq!(
            worker.qos.as_ref().unwrap().table.next_eligible(&g, t0),
            t0 + Duration::from_secs(1),
            "valid scalar completion must bill held ST + x (2 tokens = 1s at 2 tps)"
        );
    }

    // 2. Live Speculative lane: extreme generated_tokens = i64::MAX with an internally valid
    //    1-token vector (passing model::validate_completion and validate_vector) must fail cleanly
    //    without unbounded allocation, and a valid speculative burst still completes afterward.
    {
        let spec_fixture = byte_fallback_fixture();
        let (_sender, receiver) = mpsc::channel();
        let mut worker = spec_fixture.worker(receiver);
        worker.scheduler.enable_speculation(&[1, 4]).unwrap();
        worker.scheduler.fixed_speculative_width(Some(4)).unwrap();
        let mut seq = 0u64;
        let g = paced_grant(102, 2, t0);
        let (req, _gen_req) =
            incoming_with_qos(&spec_fixture, vec![tok_before], 16, g.clone(), 0, Some(t0));
        worker.enqueue_at(vec![req], t0);
        assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
        let h = drive_single_to_decode_with_token(&mut worker, &mut seq, tok_before, false, t0);
        let t1 = t0 + Duration::from_millis(500);
        let step = worker.plan_at(t1).unwrap().0.expect("live spec step");
        assert_eq!(step.kind, GraphKind::Speculative);
        seq += 1;
        worker.reserve_and_pack(&step, Fence(seq)).unwrap();
        let live = worker.scheduler.request(h).unwrap();
        let (consumed_before, generated_before) = (live.consumed_tokens, live.generated_tokens);
        let completed_before = worker.scheduler.completed();
        let slot = h.slot as usize;

        let mut records = vec![CompletionRecord::default(); worker.config.limits.request_capacity()];
        let mut vec_tokens = vec![-1i64; 8usize.max(step.token_capacity)];
        vec_tokens[0] = i64::from(tok_x);
        records[slot] = CompletionRecord {
            generation: h.generation as i64,
            submission_sequence: seq as i64,
            consumed_tokens: (consumed_before + 1) as i64,
            generated_tokens: i64::MAX,
            token_id: i64::from(tok_x),
            status: 1,
            vector: Some(crate::execution::TokenVector {
                emitted_count: 1,
                offered_drafts: 3,
                accepted_drafts: 0,
                verification_width: step.token_capacity as i64,
                draft_cache_consumed: consumed_before as i64,
                tokens: vec_tokens,
                ..Default::default()
            }),
            ..Default::default()
        };
        assert!(
            worker
                .complete_at(
                    step.kind,
                    FrameCompletion {
                        logprobs: None,
                        prompt_logprobs: None,
                        proposal_confidence: None,
                        speculative_survival: None,
                        outputs: Vec::new(),
            video_outputs: Vec::new(),
                        fence: Fence(seq),
                        graph_index: 0,
                        timing: Default::default(),
                        records: records.into(),
                    },
                    t1,
                )
                .is_err(),
            "live Speculative completion with generated_tokens=i64::MAX must fail cleanly"
        );
        assert_eq!(worker.scheduler.completed(), completed_before);
        assert_eq!(worker.scheduler.request(h).unwrap().generated_tokens, generated_before);

        complete_step_with_tokens_and_logprobs(
            &mut worker,
            &step,
            seq,
            &[(slot, vec![tok_x], 1)],
            false,
            t1,
        );
        assert_eq!(worker.scheduler.completed(), Fence(seq));
        assert_eq!(
            worker.qos.as_ref().unwrap().table.next_eligible(&g, t1),
            t1 + Duration::from_millis(500)
        );
    }

    // 3. Retiring Decode lane: extreme signed counters (i64::MAX, i64::MIN) fail closed before
    //    scheduler.complete without allocating or releasing the fence early, and a subsequent
    //    valid scalar drain still settles held ST + x cleanly.
    {
        let (_sender, receiver) = mpsc::channel();
        let mut worker = decode_fixture.worker(receiver);
        let mut seq = 0u64;
        let g = paced_grant(103, 2, t0);
        let (mut req, gen_req) =
            incoming_with_qos(&decode_fixture, vec![tok_before], 16, g.clone(), 0, Some(t0));
        req.prompt.stop_strings = vec!["STOP".into()];
        worker.enqueue_at(vec![req], t0);
        assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
        let h = drive_single_to_decode_with_token(&mut worker, &mut seq, tok_st, false, t0);
        let step = worker.plan_at(t0).unwrap().0.expect("retiring decode step");
        assert_eq!(step.kind, GraphKind::Decode);
        seq += 1;
        worker.reserve_and_pack(&step, Fence(seq)).unwrap();
        let live = worker.scheduler.request(h).unwrap();
        let (consumed_before, generated_before) = (live.consumed_tokens, live.generated_tokens);
        let completed_before = worker.scheduler.completed();
        let slot = h.slot as usize;

        gen_req.cancel();
        assert_eq!(
            worker.drain_and_reap_at(t0).unwrap(),
            ControlFlow::Continue(true)
        );
        assert_eq!(worker.qos.as_ref().unwrap().retiring.len(), 1);

        for extreme in [i64::MAX, i64::MIN] {
            let mut records =
                vec![CompletionRecord::default(); worker.config.limits.request_capacity()];
            records[slot] = CompletionRecord {
                generation: h.generation as i64,
                submission_sequence: seq as i64,
                consumed_tokens: (consumed_before + 1) as i64,
                generated_tokens: extreme,
                token_id: i64::from(tok_x),
                status: 1,
                vector: None,
                ..Default::default()
            };
            let err = worker
                .complete_at(
                    step.kind,
                    FrameCompletion {
                        logprobs: None,
                        prompt_logprobs: None,
                        proposal_confidence: None,
                        speculative_survival: None,
                        outputs: Vec::new(),
            video_outputs: Vec::new(),
                        fence: Fence(seq),
                        graph_index: 0,
                        timing: Default::default(),
                        records: records.into(),
                    },
                    t0,
                )
                .expect_err("retiring extreme generated_tokens must fail closed");
            assert!(matches!(err, Error::Execution(ExecutionError::Completion(_))));
            assert_eq!(worker.scheduler.completed(), completed_before);
            assert_eq!(worker.qos.as_ref().unwrap().retiring.len(), 1);
            assert_eq!(worker.qos.as_ref().unwrap().table.next_eligible(&g, t0), t0);
        }

        complete_retired_step(
            &mut worker,
            h,
            step.kind,
            step.token_capacity,
            step.lanes[0].tokens,
            seq,
            consumed_before,
            generated_before,
            &[tok_x],
            1,
            t0,
        );
        assert_eq!(worker.scheduler.completed(), Fence(seq));
        assert!(worker.qos.as_ref().unwrap().retiring.is_empty());
        assert_eq!(
            worker.qos.as_ref().unwrap().table.next_eligible(&g, t0),
            t0 + Duration::from_secs(1)
        );
    }

    // 4. Direct RetiringQos::consume_drained_tokens extreme counters (i64::MAX, i64::MIN) and
    //    multi-token scalar (count=4, vector: None) fail closed with 0 flushed tokens.
    for extreme in [i64::MAX, i64::MIN, 5] {
        let mut text_stops =
            crate::server::stops::TextStops::new(&decode_fixture.frontend, vec!["STOP".into()])
                .unwrap();
        let (_, matched, initial) = text_stops.push_billable(tok_st, true).unwrap();
        assert!(!matched && initial == 0);
        let mut retiring = qos::RetiringQos {
            handle: RequestHandle {
                slot: 0,
                generation: 1,
            },
            grant: paced_grant(104, 2, t0),
            through: Fence(2),
            sampling_through: Some(Fence(2)),
            accounted_generated_tokens: 1,
            async_grammar: false,
            acceptor: Some(qos::DrainAcceptor {
                tml_guard: None,
                grammar: None,
                reasoning: None,
                stops: crate::server::stops::TokenStops::new(vec![], vocab).unwrap(),
                text_stops: Some(text_stops),
                ignore_eos: false,
                logprobs: false,
                one_shot_mask_active: false,
                max_new_tokens: 16,
                prompt_tokens: 1,
                max_sequence_tokens: 128,
                reasoning_cut_after: None,
                can_toggle_in_place: true,
            }),
        };
        let record = CompletionRecord {
            generation: 1,
            submission_sequence: 2,
            consumed_tokens: 2,
            generated_tokens: extreme,
            token_id: i64::from(tok_x),
            status: 1,
            vector: None,
            ..Default::default()
        };
        let err = retiring
            .consume_drained_tokens(
                Fence(2),
                &record,
                None,
                &decode_fixture.config.eos_token_ids,
                vocab,
            )
            .expect_err("extreme/multi-token scalar drain must fail closed");
        assert!(matches!(err, Error::Execution(ExecutionError::Completion(_))));
        assert!(retiring.acceptor.is_none());
        assert_eq!(retiring.flush_on_retire(), 0);
    }
}
