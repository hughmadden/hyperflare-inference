/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;
use super::phase_tests::{Fixture, budget_cut};
use crate::{
    cache::Fence,
    execution::{CompletionRecord, FrameCompletion},
    frontend::{Asset, Frontend, FrontendAssets},
    model::PromptData,
    qos::{Grant, Lane, Scope, Window},
    scheduler::SchedulerLimits,
};
use sha2::{Digest, Sha256};
use std::{
    ops::ControlFlow,
    sync::atomic::AtomicUsize,
    time::{Duration, Instant},
};

#[path = "qos_tests/queue.rs"]
mod queue;
#[path = "qos_tests/settlement.rs"]
mod settlement;

fn scope(subject_tag: u8, model: &str) -> Scope {
    Scope {
        subject: [subject_tag; 16],
        model: Arc::from(model),
    }
}

fn grant(subject_tag: u8, model: &str, revision: u64, lane: Lane) -> Grant {
    Grant {
        scope: scope(subject_tag, model),
        revision,
        lane,
        batch_wait: Duration::ZERO,
        max_concurrent: None,
        rolling: None,
        monthly: None,
        audience: Arc::from("test-audience"),
        nonce: [subject_tag.wrapping_add(revision as u8); 16],
    }
}

fn incoming_with_qos(
    fixture: &Fixture,
    tokens: Vec<u32>,
    limit: u32,
    grant: Grant,
    vip_slots: usize,
    enqueued_at: Option<Instant>,
) -> (Incoming, Generation) {
    let (mut incoming, generation) = fixture.incoming(tokens, limit);
    incoming.qos = Some(match enqueued_at {
        Some(at) => qos::QosRequest::with_enqueued_at(grant, vip_slots, at),
        None => qos::QosRequest::new(grant, vip_slots),
    });
    (incoming, generation)
}

fn active_prompt_tokens(worker: &Worker<'_>) -> Vec<Vec<u32>> {
    worker
        .active
        .iter()
        .flatten()
        .map(|entry| entry.incoming.prompt.tokens.clone())
        .collect()
}

fn active_handle_for_prompt(worker: &Worker<'_>, first_token: u32) -> Option<RequestHandle> {
    worker
        .active
        .iter()
        .flatten()
        .find(|entry| entry.incoming.prompt.tokens.first() == Some(&first_token))
        .map(|entry| entry.request)
}

fn step_lanes_prompt_tags(worker: &Worker<'_>, step: &ScheduledStep) -> Vec<u32> {
    step.lanes
        .iter()
        .filter_map(|lane| {
            worker
                .active(lane.request)
                .and_then(|active| active.incoming.prompt.tokens.first().copied())
        })
        .collect()
}

fn complete_step_with_tokens(
    worker: &mut Worker<'_>,
    step: &ScheduledPlan,
    sequence: u64,
    tokens_by_slot: &[(usize, Vec<u32>, i64)],
    now: Instant,
) {
    let mut records = vec![CompletionRecord::default(); worker.config.limits.request_capacity()];
    for lane in &step.lanes {
        let slot = lane.request.slot as usize;
        let live = worker.scheduler.request(lane.request).unwrap();
        let entry = tokens_by_slot.iter().find(|(s, _, _)| *s == slot);
        let (emitted, status) = match entry {
            Some((_, toks, status)) => (toks.as_slice(), *status),
            None => (&[][..], 1),
        };
        let mut record = CompletionRecord {
            generation: lane.request.generation as i64,
            submission_sequence: sequence as i64,
            consumed_tokens: (lane.start_position + lane.tokens as u64) as i64,
            generated_tokens: live.generated_tokens as i64 + emitted.len() as i64,
            token_id: emitted.last().map_or(-1, |&t| i64::from(t)),
            status,
            ..Default::default()
        };
        if step.kind == GraphKind::Speculative {
            record.consumed_tokens = live.consumed_tokens as i64 + emitted.len() as i64;
            let mut vec_tokens = vec![-1i64; 8];
            for (i, &tok) in emitted.iter().enumerate() {
                vec_tokens[i] = i64::from(tok);
            }
            let offered = lane.tokens.saturating_sub(1) as i64;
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
    };
    worker.complete_at(step.kind, frame, now).unwrap();
}

fn drive_to_decode(
    worker: &mut Worker<'_>,
    sequence: &mut u64,
    now: Instant,
) {
    for _ in 0..64 {
        let all_decode = !worker.active.iter().all(Option::is_none)
            && worker.active.iter().flatten().all(|entry| {
                worker
                    .scheduler
                    .request(entry.request)
                    .is_ok_and(|live| live.phase == RequestPhase::Decode)
            });
        if all_decode {
            break;
        }
        let Some(step) = worker.plan_at(now).unwrap().0 else {
            break;
        };
        *sequence += 1;
        worker.reserve_and_pack(&step, Fence(*sequence)).unwrap();
        let mut tokens = Vec::new();
        for (row, lane) in step.lanes.iter().enumerate() {
            let live = worker.scheduler.request(lane.request).unwrap();
            if qos::step_lane_samples(&step, row, live) {
                tokens.push((lane.request.slot as usize, vec![1], 1));
            }
        }
        complete_step_with_tokens(worker, &step, *sequence, &tokens, now);
    }
}

struct NoSubmitTestExecutor {
    manifest: ExecutionManifest,
}

impl RuntimeExecutor for NoSubmitTestExecutor {
    fn manifest(&self) -> &ExecutionManifest {
        &self.manifest
    }

    fn can_submit_step(&self, _graph: usize, _empty: bool, _feedback: bool) -> bool {
        false
    }

    fn next_fence(&self) -> Result<Fence> {
        Ok(Fence(1))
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
        Ok(None)
    }

    fn park(&self) -> bool {
        false
    }

    fn outstanding(&self) -> usize {
        0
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

#[test]
fn runtime_generate_for_output_with_qos_validates_batches_and_preserves_unmanaged_default() {
    let mut fixture = Fixture::new();
    fixture
        .config
        .contract
        .graphs
        .retain(|graph| graph.kind != crate::model::contract::GraphOperation::Speculative);
    let mut manifest = crate::model::testing::manifest(&fixture.config);
    for (index, graph) in manifest.graphs.iter_mut().enumerate() {
        graph.handle = index + 1;
    }
    let runtime = ModelRuntime::start_with_executor(
        manifest,
        fixture.config.clone(),
        8,
        16,
        Arc::new(fixture.frontend),
        Default::default(),
        Default::default(),
        |manifest| Ok(NoSubmitTestExecutor { manifest }),
    )
    .unwrap();

    let make_prompt = |tok: u32| {
        Fixture::prompt_for(
            vec![tok],
            2,
            PromptData {
                positions: vec![[0; 3]],
                vision_token_indices: vec![-1],
                ..Default::default()
            },
        )
    };

    // Multi-prompt batch with QoS is rejected as invalid (signed QoS v1 requires n=1).
    let err = runtime
        .generate_for_output_with_qos(
            vec![make_prompt(0), make_prompt(1)],
            None,
            Some((grant(1, "flash", 1, Lane::Default), 0)),
        )
        .err()
        .expect("n=2 protected batch must be rejected");
    assert!(matches!(err, Error::Admission(AdmissionError::Invalid(_))));

    // vip_slots >= max_active is rejected as invalid.
    let err = runtime
        .generate_for_output_with_qos(
            vec![make_prompt(0)],
            None,
            Some((
                grant(1, "flash", 1, Lane::Vip),
                runtime.config().limits.max_active,
            )),
        )
        .err()
        .expect("vip_slots == max_active must be rejected");
    assert!(matches!(err, Error::Admission(AdmissionError::Invalid(_))));

    // Unmanaged path (qos = None) keeps multi-prompt support untouched.
    let unmanaged = runtime
        .generate_for_output(vec![make_prompt(0), make_prompt(1)], None)
        .unwrap();
    assert_eq!(unmanaged.len(), 2);
    drop(unmanaged);

    // Valid protected single-prompt request is accepted.
    let protected = runtime
        .generate_for_output_with_qos(
            vec![make_prompt(2)],
            None,
            Some((grant(2, "flash", 1, Lane::Vip), 1)),
        )
        .unwrap();
    assert_eq!(protected.len(), 1);
    drop(protected);
    let shutdown = runtime.close();
    assert!(shutdown.drained);
    assert!(shutdown.error.is_none());
}

#[test]
fn worker_qos_grant_conflict_rejects_request_without_failing_worker() {
    let fixture = Fixture::new();
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let base = Instant::now();

    let mut first_grant = grant(10, "flash", 5, Lane::Default);
    first_grant.max_concurrent = Some(2);
    let (first, _g1) = incoming_with_qos(&fixture, vec![0], 2, first_grant, 0, Some(base));

    // Same revision with a conflicting concurrency cap must be rejected at worker enqueue.
    let mut conflict_grant = grant(10, "flash", 5, Lane::Default);
    conflict_grant.max_concurrent = Some(1);
    let (conflict, mut g_conflict) =
        incoming_with_qos(&fixture, vec![1], 2, conflict_grant, 0, Some(base));

    // A healthy sibling arriving in the same batch must still be admitted cleanly.
    let valid_grant = grant(11, "flash", 1, Lane::Default);
    let (valid, _g2) = incoming_with_qos(&fixture, vec![2], 2, valid_grant, 0, Some(base));

    worker.enqueue_at(vec![first, conflict, valid], base);
    assert!(matches!(
        g_conflict.events.try_recv(),
        Ok(GenerationEvent::AdmissionRejected(Error::Admission(
            AdmissionError::Conflict(_)
        )))
    ));
    assert_eq!(worker.pending.len(), 2);
    assert_eq!(worker.admit_at(base).unwrap(), ControlFlow::Continue(true));
    assert_eq!(worker.active.iter().flatten().count(), 2);
    assert!(worker.pending.is_empty());
}

#[test]
fn worker_qos_unmanaged_default_keeps_lazy_table_and_fifo_order() {
    let mut fixture = Fixture::new();
    fixture.config.limits.max_active = 1;
    let (sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let (r0, _g0) = fixture.incoming(vec![0], 2);
    let (r1, _g1) = fixture.incoming(vec![1], 2);
    sender.send(WorkerMessage::Text(vec![r0, r1])).unwrap();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    assert!(worker.qos.is_none());
    assert_eq!(active_prompt_tokens(&worker), vec![vec![0]]);
    assert_eq!(worker.pending.len(), 1);
}

#[test]
fn worker_qos_aging_promotes_batch_at_deadline_and_orders_vip_default_batch() {
    let mut fixture = Fixture::new();
    fixture.config.limits.max_active = 1;
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let t0 = Instant::now();

    let mut b_grant = grant(1, "X", 1, Lane::Batch);
    b_grant.batch_wait = Duration::from_secs(5);
    let n_grant = grant(2, "X", 1, Lane::Default);
    let m_grant = grant(3, "X", 1, Lane::Default);
    let v_grant = grant(4, "X", 1, Lane::Vip);

    let (b, gb) = incoming_with_qos(&fixture, vec![0], 2, b_grant, 0, Some(t0));
    let (n, gn) = incoming_with_qos(
        &fixture,
        vec![1],
        2,
        n_grant,
        0,
        Some(t0 + Duration::from_secs(2)),
    );
    let (m, gm) = incoming_with_qos(
        &fixture,
        vec![2],
        2,
        m_grant,
        0,
        Some(t0 + Duration::from_secs(6)),
    );
    let (v, gv) = incoming_with_qos(
        &fixture,
        vec![3],
        2,
        v_grant,
        0,
        Some(t0 + Duration::from_secs(7)),
    );

    worker.enqueue_at(vec![b], t0);
    worker.enqueue_at(vec![n], t0 + Duration::from_secs(2));
    worker.enqueue_at(vec![m], t0 + Duration::from_secs(6));
    worker.enqueue_at(vec![v], t0 + Duration::from_secs(7));

    // At t=8s: V (VIP), N (default@2s), B (promoted@5s), M (default@6s).
    let mut order = Vec::new();
    let gens = [gb, gn, gm, gv];
    for step_ms in [8000u64, 8002, 8004, 8006] {
        let now = t0 + Duration::from_millis(step_ms);
        assert_eq!(worker.admit_at(now).unwrap(), ControlFlow::Continue(true));
        let active = worker.active.iter().flatten().next().unwrap();
        let tag = active.incoming.prompt.tokens[0];
        order.push(tag);
        gens[tag as usize].cancel();
        assert_eq!(
            worker.drain_and_reap_at(now + Duration::from_millis(1)).unwrap(),
            ControlFlow::Continue(true)
        );
    }
    assert_eq!(order, vec![3, 1, 0, 2]);
}

#[test]
fn worker_qos_batch_is_work_conserving_and_vip_reserves_only_until_active() {
    let mut fixture = Fixture::new();
    fixture.config.limits.max_active = 2;
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let t0 = Instant::now();

    let mut b_grant = grant(1, "X", 1, Lane::Batch);
    b_grant.batch_wait = Duration::from_secs(60);
    let n_grant = grant(2, "X", 1, Lane::Default);
    let v_grant = grant(3, "X", 1, Lane::Vip);

    let (b, gb) = incoming_with_qos(&fixture, vec![0], 4, b_grant, 1, Some(t0));
    worker.enqueue_at(vec![b], t0);
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    // Batch uses spare non-reserved capacity immediately (2 free > 1 VIP slot).
    assert_eq!(active_prompt_tokens(&worker), vec![vec![0]]);

    // Default N waits because the remaining 1 free slot is reserved for VIP headroom.
    let (n, _gn) = incoming_with_qos(
        &fixture,
        vec![1],
        4,
        n_grant,
        1,
        Some(t0 + Duration::from_millis(1)),
    );
    worker.enqueue_at(vec![n], t0 + Duration::from_millis(1));
    assert_eq!(
        worker.admit_at(t0 + Duration::from_millis(1)).unwrap(),
        ControlFlow::Continue(false)
    );
    assert_eq!(active_prompt_tokens(&worker), vec![vec![0]]);
    assert_eq!(worker.pending.len(), 1);

    // VIP V claims the reserved slot immediately.
    let (v, _gv) = incoming_with_qos(
        &fixture,
        vec![2],
        4,
        v_grant,
        1,
        Some(t0 + Duration::from_millis(2)),
    );
    worker.enqueue_at(vec![v], t0 + Duration::from_millis(2));
    assert_eq!(
        worker.admit_at(t0 + Duration::from_millis(2)).unwrap(),
        ControlFlow::Continue(true)
    );
    assert_eq!(worker.active.iter().flatten().count(), 2);
    assert!(active_handle_for_prompt(&worker, 2).is_some());

    // Once B cancels while VIP V remains active, vip_reserved drops to 0 so N admits.
    gb.cancel();
    assert_eq!(
        worker.admit_at(t0 + Duration::from_millis(5)).unwrap(),
        ControlFlow::Continue(true)
    );
    assert_eq!(worker.active.iter().flatten().count(), 2);
    assert!(active_handle_for_prompt(&worker, 2).is_some());
    assert!(active_handle_for_prompt(&worker, 1).is_some());
    assert!(worker.pending.is_empty());
}

#[test]
fn worker_qos_cap_avoids_head_of_line_blocking_and_preserves_over_cap_active_work() {
    let fixture = Fixture::new();
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let t0 = Instant::now();

    // Start with cap=2 for keyA/X and admit two active requests.
    let mut cap2 = grant(1, "X", 1, Lane::Default);
    cap2.max_concurrent = Some(2);
    let (a1, ga1) = incoming_with_qos(&fixture, vec![0], 4, cap2.clone(), 0, Some(t0));
    let (a2, ga2) = incoming_with_qos(&fixture, vec![1], 4, cap2, 0, Some(t0));
    worker.enqueue_at(vec![a1, a2], t0);
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    assert_eq!(worker.active.iter().flatten().count(), 2);

    // Revision 2 lowers cap to 1 while both a1 and a2 are active; a3 waits, other scope admits.
    let mut cap1 = grant(1, "X", 2, Lane::Default);
    cap1.max_concurrent = Some(1);
    let (a3, _ga3) = incoming_with_qos(&fixture, vec![2], 4, cap1, 0, Some(t0));
    let mut other_model = grant(1, "Y", 1, Lane::Default);
    other_model.max_concurrent = Some(1);
    let (b1, _gb1) = incoming_with_qos(&fixture, vec![3], 4, other_model, 0, Some(t0));
    worker.enqueue_at(vec![a3, b1], t0);
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    assert_eq!(worker.active.iter().flatten().count(), 3);
    assert!(active_handle_for_prompt(&worker, 3).is_some());
    assert_eq!(worker.pending.len(), 1);

    // Over-cap active requests a1 and a2 keep planning and decoding normally.
    let mut seq = 0;
    drive_to_decode(&mut worker, &mut seq, t0);
    let decode = worker.plan_at(t0).unwrap().0.expect("over-cap decode plan");
    assert_eq!(decode.kind, GraphKind::Decode);
    let tags = step_lanes_prompt_tags(&worker, &decode);
    assert!(tags.contains(&0) && tags.contains(&1));

    // Dropping from 2 -> 1 active is still at cap=1, so a3 remains waiting.
    ga1.cancel();
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    assert_eq!(worker.pending.len(), 1);

    // Dropping from 1 -> 0 active falls below cap=1, so a3 admits.
    ga2.cancel();
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    assert!(worker.pending.is_empty());
    assert!(active_handle_for_prompt(&worker, 2).is_some());
}

#[test]
fn worker_qos_parked_request_preserves_enqueue_instant_and_readmitted_batch_band() {
    let mut fixture = Fixture::new();
    fixture.config.limits.max_active = 1;
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let t0 = Instant::now();

    let mut b_grant = grant(1, "X", 1, Lane::Batch);
    b_grant.batch_wait = Duration::from_secs(60);
    let (b, gb) = incoming_with_qos(&fixture, vec![0], 4, b_grant, 0, Some(t0));
    worker.enqueue_at(vec![b], t0);
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    let handle = active_handle_for_prompt(&worker, 0).unwrap();

    // Park B after admission; readmitted batch enters default band at original enqueue time t0.
    worker.scheduler.cancel(handle).unwrap();
    worker.requeue(handle, false);
    assert_eq!(worker.parked.len(), 1);
    assert_eq!(
        worker.parked.front().unwrap().0.qos.as_ref().unwrap().enqueued_at,
        Some(t0)
    );

    let (d, gd) = incoming_with_qos(
        &fixture,
        vec![1],
        4,
        grant(2, "X", 1, Lane::Default),
        0,
        Some(t0 + Duration::from_secs(1)),
    );
    let (v, gv) = incoming_with_qos(
        &fixture,
        vec![2],
        4,
        grant(3, "X", 1, Lane::Vip),
        0,
        Some(t0 + Duration::from_secs(2)),
    );
    worker.enqueue_at(vec![d], t0 + Duration::from_secs(1));
    worker.enqueue_at(vec![v], t0 + Duration::from_secs(2));

    let t3 = t0 + Duration::from_secs(3);
    // VIP V jumps ahead of parked B.
    assert_eq!(worker.admit_at(t3).unwrap(), ControlFlow::Continue(true));
    assert_eq!(active_prompt_tokens(&worker), vec![vec![2]]);
    gv.cancel();
    assert_eq!(
        worker.drain_and_reap_at(t3).unwrap(),
        ControlFlow::Continue(true)
    );

    // Parked readmitted B (default band @ t0) precedes pending default D (@ t1).
    assert_eq!(worker.admit_at(t3).unwrap(), ControlFlow::Continue(true));
    assert_eq!(active_prompt_tokens(&worker), vec![vec![0]]);
    gb.cancel();
    assert_eq!(
        worker.drain_and_reap_at(t3).unwrap(),
        ControlFlow::Continue(true)
    );

    // Finally pending default D admits.
    assert_eq!(worker.admit_at(t3).unwrap(), ControlFlow::Continue(true));
    assert_eq!(active_prompt_tokens(&worker), vec![vec![1]]);
    drop(gd);
}

#[test]
fn worker_qos_siblings_share_debt_staggered_resets_and_timed_idle_wake() {
    let mut fixture = Fixture::new();
    fixture.config.speculative_widths = vec![1, 4];
    fixture.config.speculative_fixed_width = Some(4);
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    worker.scheduler.enable_speculation(&[1, 4]).unwrap();
    worker.scheduler.fixed_speculative_width(Some(4)).unwrap();
    let t0 = Instant::now();

    // Admit A, B (scope keyA, rev 1 unthrottled) and C (scope keyC) and advance all three to Decode.
    let unthrottled_a = grant(1, "X", 1, Lane::Default);
    let mut unthrottled_b = unthrottled_a.clone();
    unthrottled_b.nonce = [99; 16];
    let healthy = grant(2, "X", 1, Lane::Default);

    let (a, _ga) = incoming_with_qos(&fixture, vec![0], 16, unthrottled_a, 0, Some(t0));
    let (b, _gb) = incoming_with_qos(&fixture, vec![1], 16, unthrottled_b, 0, Some(t0));
    let (c, _gc) = incoming_with_qos(&fixture, vec![2], 16, healthy, 0, Some(t0));
    let mut seq = 0u64;
    worker.enqueue_at(vec![a, b, c], t0);
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    assert_eq!(worker.active.iter().flatten().count(), 3);
    drive_to_decode(&mut worker, &mut seq, t0);

    // Activate rev 2 staggered windows for keyA at t0: monthly 1 tps until t0+1s, rolling 2 tps until t0+4s.
    let mut paced = grant(1, "X", 2, Lane::Default);
    paced.max_concurrent = Some(2);
    paced.monthly = Some(Window {
        tps: 1,
        until: t0 + Duration::from_secs(1),
    });
    paced.rolling = Some(Window {
        tps: 2,
        until: t0 + Duration::from_secs(4),
    });
    let (rev_update, g_rev) = incoming_with_qos(&fixture, vec![3], 4, paced, 0, Some(t0));
    worker.enqueue_at(vec![rev_update], t0);
    // Reap the policy-carrying waiter immediately while keeping rev 2 active in the worker's Table.
    g_rev.cancel();
    assert_eq!(
        worker.drain_and_reap_at(t0).unwrap(),
        ControlFlow::Continue(true)
    );

    // Exact conformance.json Case 4 replay on Worker (single-flight-batch-per-scope):
    // At t0 (paced under rev 2): A(0) and B(1) co-batch alongside unrelated C(2) into one
    // verification step and pay combined accepted-token debt (2 + 3 = 5 tokens -> 3000ms).
    let step = worker
        .plan_at(t0)
        .unwrap()
        .0
        .expect("co-batched paced siblings plus unrelated C");
    assert_eq!(step.kind, GraphKind::Speculative);
    let tags = step_lanes_prompt_tags(&worker, &step);
    assert!(tags.contains(&0) && tags.contains(&1) && tags.contains(&2));

    // Complete A (2 tokens) + B (3 tokens) = 5 tokens (1s@1tps + 2s@2tps = 3000ms debt).
    seq += 1;
    worker.reserve_and_pack(&step, Fence(seq)).unwrap();
    let slot_a = active_handle_for_prompt(&worker, 0).unwrap().slot as usize;
    let slot_b = active_handle_for_prompt(&worker, 1).unwrap().slot as usize;
    let slot_c = active_handle_for_prompt(&worker, 2).unwrap().slot as usize;
    complete_step_with_tokens(
        &mut worker,
        &step,
        seq,
        &[
            (slot_a, vec![1, 2], 1),
            (slot_b, vec![1, 2, 3], 1),
            (slot_c, vec![1], 1),
        ],
        t0,
    );

    // At t0 + 2999ms, both A and sibling B are debt-blocked; healthy C runs alone.
    let t_before_first = t0 + Duration::from_millis(2999);
    let step_c_only = worker
        .plan_at(t_before_first)
        .unwrap()
        .0
        .expect("healthy C must progress while A and B are debt-blocked");
    assert_eq!(step_lanes_prompt_tags(&worker, &step_c_only), vec![2]);

    // Idle wait clamps to the exact remaining 400us (< 2ms base) when near next_eligible,
    // and caps at 2ms when farther away so incoming/cancel remains responsive.
    assert_eq!(
        worker.idle_wait_at(t0 + Duration::from_millis(2999) + Duration::from_micros(600)),
        Duration::from_micros(400)
    );
    assert_eq!(
        worker.idle_wait_at(t0 + Duration::from_millis(2000)),
        Duration::from_millis(2)
    );

    // At t0 + 3000ms, debt clears while rolling 2 tps window is still active: A, B, and C
    // all co-batch again; charging 4 tokens on A clamps due time to rolling expiry at 4000ms.
    let t_second = t0 + Duration::from_millis(3000);
    let step_second = worker
        .plan_at(t_second)
        .unwrap()
        .0
        .expect("A and B unblock and co-batch at 3000ms");
    let tags_second = step_lanes_prompt_tags(&worker, &step_second);
    assert!(tags_second.contains(&0) && tags_second.contains(&1) && tags_second.contains(&2));
    seq += 1;
    worker.reserve_and_pack(&step_second, Fence(seq)).unwrap();
    complete_step_with_tokens(
        &mut worker,
        &step_second,
        seq,
        &[
            (slot_a, vec![1, 2, 3], 1),
            (slot_b, vec![1], 1),
            (slot_c, vec![1], 1),
        ],
        t_second,
    );

    // 4 tokens at 2 tps from 3000ms would run until 5000ms, but rolling window ends at 4000ms:
    // blocked at 3999ms (C only), unblocked and unpaced at 4000ms (all three co-batch).
    let step_3999 = worker
        .plan_at(t0 + Duration::from_millis(3999))
        .unwrap()
        .0
        .expect("C runs at 3999ms");
    assert_eq!(step_lanes_prompt_tags(&worker, &step_3999), vec![2]);

    let step_all = worker
        .plan_at(t0 + Duration::from_secs(4))
        .unwrap()
        .0
        .expect("A and B unblock and co-batch at rolling window expiry");
    let tags_all = step_lanes_prompt_tags(&worker, &step_all);
    assert!(tags_all.contains(&0) && tags_all.contains(&1) && tags_all.contains(&2));
}

#[test]
fn worker_qos_async_overlapping_flight_blocks_sibling_even_when_throttled_after_submit() {
    let fixture = Fixture::new();
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    worker
        .scheduler
        .configure_policy(crate::scheduler::PolicyConfig::throughput())
        .unwrap();
    // Keep B and C out of A's flight by offering only a single-lane decode.
    // A wider graph may include both even when its estimated cost is higher.
    let mut graphs = crate::model::testing::manifest(&fixture.config).graphs;
    graphs.retain(|g| g.kind != GraphKind::Decode || g.batch_capacity == 1);
    assert!(graphs.iter().any(|g| g.kind == GraphKind::Decode));
    for graph in &mut graphs {
        graph.estimated_duration_ns = match graph.kind {
            // Keep the submission window open across the control and throttled probes.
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

    // A (VIP) and B (Default) share scope 7 unthrottled under revision 1; C is an unrelated scope.
    let grant_a = grant(7, "flash", 1, Lane::Vip);
    let mut grant_b = grant(7, "flash", 1, Lane::Default);
    grant_b.nonce = [71; 16];
    let grant_c = grant(8, "flash", 1, Lane::Default);
    let (a, _ga) = incoming_with_qos(&fixture, vec![0], 8, grant_a, 0, Some(t0));
    let (b, _gb) = incoming_with_qos(&fixture, vec![1], 8, grant_b, 0, Some(t0));
    let (c, gc) = incoming_with_qos(&fixture, vec![2], 8, grant_c, 0, Some(t0));
    // Drive Default siblings B and C to Decode first so VIP A does not outrun them during setup,
    // then admit VIP A and advance it to Decode as well.
    let mut seq = 0u64;
    worker.enqueue_at(vec![b, c], t0);
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    drive_to_decode(&mut worker, &mut seq, t0);

    worker.enqueue_at(vec![a], t0);
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    assert_eq!(worker.active.iter().flatten().count(), 3);
    drive_to_decode(&mut worker, &mut seq, t0);

    // Submit A's unthrottled batch-1 Decode (Fence seq) WITHOUT completing it (async in-flight).
    let step_a = worker.plan_at(t0).unwrap().0.expect("A decode");
    assert_eq!(step_a.kind, GraphKind::Decode);
    assert_eq!(step_lanes_prompt_tags(&worker, &step_a), vec![0]);
    seq += 1;
    worker.reserve_and_pack(&step_a, Fence(seq)).unwrap();
    let handle_a = active_handle_for_prompt(&worker, 0).unwrap();
    assert!(worker.scheduler.sampling_in_flight(handle_a).unwrap());

    // Control check before revision 2: the submission window is genuinely open and unthrottled A
    // can pipeline a second Decode behind its own in-flight step.
    let control = worker
        .plan_at(t0)
        .unwrap()
        .0
        .expect("unthrottled A must be able to pipeline while window is open");
    assert_eq!(control.kind, GraphKind::Decode);
    assert_eq!(step_lanes_prompt_tags(&worker, &control), vec![0]);

    // While A's unthrottled Decode is still in flight, revision 2 activates a 2 tps window on scope 7.
    let mut grant_rev2 = grant(7, "flash", 2, Lane::Default);
    grant_rev2.rolling = Some(Window {
        tps: 2,
        until: t0 + Duration::from_secs(10),
    });
    let (rev_carrier, g_rev) =
        incoming_with_qos(&fixture, vec![4], 4, grant_rev2.clone(), 0, Some(t0));
    worker.enqueue_at(vec![rev_carrier], t0);
    g_rev.cancel();
    assert_eq!(
        worker.drain_and_reap_at(t0).unwrap(),
        ControlFlow::Continue(true)
    );

    // With A's previously unthrottled flight still live under revision 2, BOTH A (in-flight) and
    // sibling B (Decode, pending == 0) must be blocked from sampling while unrelated C pipelines!
    let step_c_only = worker
        .plan_at(t0)
        .unwrap()
        .0
        .expect("healthy unrelated C must pipeline while scope 7 flight blocks A and B");
    assert_eq!(step_c_only.kind, GraphKind::Decode);
    assert_eq!(step_lanes_prompt_tags(&worker, &step_c_only), vec![2]);

    // Admit multi-chunk sibling D (80 prompt tokens = 2 chunks) while debt is still 0 (before A
    // completes), then complete A's Decode -> charges 1 token at 2 tps (500ms debt).
    let mut grant_d = grant_rev2;
    grant_d.nonce = [72; 16];
    let (d, _gd) = incoming_with_qos(&fixture, vec![3; 80], 8, grant_d, 0, Some(t0));
    worker.enqueue_at(vec![d], t0);
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    assert!(active_handle_for_prompt(&worker, 3).is_some());

    complete_step_with_tokens(
        &mut worker,
        &step_a,
        seq,
        &[(handle_a.slot as usize, vec![2], 1)],
        t0,
    );

    // Retire unrelated C so only scope 7 (A Decode, B Decode, D Init/Prefill) remains active.
    gc.cancel();
    assert_eq!(
        worker.drain_and_reap_at(t0).unwrap(),
        ControlFlow::Continue(true)
    );

    // While debt-blocked at t0 + 100ms, D's non-sampling Init and non-terminal Prefill chunk
    // (first 64 of 80 tokens) must still make progress.
    let t_debt = t0 + Duration::from_millis(100);
    let step_init_d = worker
        .plan_at(t_debt)
        .unwrap()
        .0
        .expect("D Init must proceed while debt-blocked");
    assert_eq!(step_init_d.kind, GraphKind::Init);
    assert_eq!(step_lanes_prompt_tags(&worker, &step_init_d), vec![3]);
    seq += 1;
    worker.reserve_and_pack(&step_init_d, Fence(seq)).unwrap();
    complete_step_with_tokens(&mut worker, &step_init_d, seq, &[], t_debt);

    let step_chunk1 = worker
        .plan_at(t_debt)
        .unwrap()
        .0
        .expect("D non-terminal Prefill chunk must proceed while debt-blocked");
    assert_eq!(step_chunk1.kind, GraphKind::Prefill);
    assert_eq!(step_lanes_prompt_tags(&worker, &step_chunk1), vec![3]);
    assert_eq!(step_chunk1.lanes[0].tokens, 64);
    seq += 1;
    worker.reserve_and_pack(&step_chunk1, Fence(seq)).unwrap();
    complete_step_with_tokens(&mut worker, &step_chunk1, seq, &[], t_debt);

    // Now D's remaining 16-token Prefill chunk is terminal (samples) and A and B are in Decode:
    // all three must stay gated through t0 + 499ms until debt clears at t0 + 500ms.
    assert!(worker.plan_at(t_debt).unwrap().0.is_none());
    assert!(
        worker
            .plan_at(t0 + Duration::from_millis(499))
            .unwrap()
            .0
            .is_none()
    );

    // At t0 + 500ms, debt clears and sampling resumes.
    let resumed = worker
        .plan_at(t0 + Duration::from_millis(500))
        .unwrap()
        .0
        .expect("sampling resumes once debt clears");
    assert!(matches!(
        resumed.kind,
        GraphKind::Prefill | GraphKind::Decode
    ));
}

#[test]
fn worker_qos_post_cancel_drain_protects_slot_flight_and_charges_committed_tokens() {
    let mut fixture = Fixture::new();
    fixture.config.speculative_widths = vec![1, 4];
    fixture.config.speculative_fixed_width = Some(4);
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    worker.scheduler.enable_speculation(&[1, 4]).unwrap();
    worker.scheduler.fixed_speculative_width(Some(4)).unwrap();
    // A single-lane verifier leaves a2 ready but not in flight when a1 cancels.
    worker.scheduler.speculative_graphs(&[(1, 4)]).unwrap();
    let mut graphs = crate::model::testing::manifest(&fixture.config).graphs;
    for graph in &mut graphs {
        graph.estimated_duration_ns = match graph.kind {
            GraphKind::Speculative | GraphKind::Decode => 10_000_000_000,
            _ => 100_000,
        };
    }
    worker.scheduler.measured_graph_durations(&graphs).unwrap();
    let t0 = Instant::now();

    // Start under revision 1 (cap=2, unthrottled) so both a1 (VIP) and a2 (Default) reach Decode.
    let mut rev1_a1 = grant(21, "flash", 1, Lane::Vip);
    rev1_a1.max_concurrent = Some(2);
    let mut rev1_a2 = grant(21, "flash", 1, Lane::Default);
    rev1_a2.max_concurrent = Some(2);
    rev1_a2.nonce = [22; 16];

    let (a1, ga1) = incoming_with_qos(&fixture, vec![0], 8, rev1_a1, 0, Some(t0));
    let (a2, _ga2) = incoming_with_qos(&fixture, vec![1], 8, rev1_a2, 0, Some(t0));
    // Drive Default a2 to Decode first so VIP a1 does not outrun a2 during setup, then admit a1.
    let mut seq = 0u64;
    worker.enqueue_at(vec![a2], t0);
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    drive_to_decode(&mut worker, &mut seq, t0);

    worker.enqueue_at(vec![a1], t0);
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    assert_eq!(worker.active.iter().flatten().count(), 2);
    drive_to_decode(&mut worker, &mut seq, t0);

    // Revision 2 activates 2 tps pacing with cap=2; a3 queues while a1 and a2 fill both cap seats.
    let mut rev2_a3 = grant(21, "flash", 2, Lane::Default);
    rev2_a3.max_concurrent = Some(2);
    rev2_a3.rolling = Some(Window {
        tps: 2,
        until: t0 + Duration::from_secs(30),
    });
    rev2_a3.nonce = [23; 16];
    let (a3, _ga3) = incoming_with_qos(&fixture, vec![2], 8, rev2_a3.clone(), 0, Some(t0));
    worker.enqueue_at(vec![a3], t0);
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(false));
    assert_eq!(worker.pending.len(), 1);

    // Commit speculative verification step for a1 alone (Fence seq), still in flight on GPU.
    let t_spec = t0;
    let spec_step = worker.plan_at(t_spec).unwrap().0.expect("a1 speculative step");
    assert_eq!(spec_step.kind, GraphKind::Speculative);
    assert_eq!(step_lanes_prompt_tags(&worker, &spec_step), vec![0]);
    seq += 1;
    worker.reserve_and_pack(&spec_step, Fence(seq)).unwrap();
    let handle_a1 = active_handle_for_prompt(&worker, 0).unwrap();
    let slot_a1 = handle_a1.slot as usize;
    let live_a1 = worker.scheduler.request(handle_a1).unwrap();
    let live_consumed_before = live_a1.consumed_tokens;
    let live_generated_before = live_a1.generated_tokens;

    // Client cancels a1 BEFORE its in-flight GPU step completes.
    ga1.cancel();
    assert_eq!(worker.admit_at(t_spec).unwrap(), ControlFlow::Continue(true));
    // Active (a2 = 1) + retiring (a1 = 1) == cap 2: a3 MUST NOT admit until a1 drains!
    assert_eq!(worker.active.iter().flatten().count(), 1);
    assert!(active_handle_for_prompt(&worker, 1).is_some());
    assert_eq!(worker.pending.len(), 1);
    assert_eq!(worker.qos.as_ref().unwrap().retiring.len(), 1);
    // Retiring a1's in-flight sampling also blocks active sibling a2 from sampling before drain.
    assert!(worker.plan_at(t_spec).unwrap().0.is_none());

    // GPU step drains with 3 emitted tokens (out of 4 verification width; 1 draft rejected).
    let mut records = vec![CompletionRecord::default(); worker.config.limits.request_capacity()];
    records[slot_a1] = CompletionRecord {
        generation: handle_a1.generation as i64,
        submission_sequence: seq as i64,
        consumed_tokens: (live_consumed_before + 3) as i64,
        generated_tokens: (live_generated_before + 3) as i64,
        token_id: 3,
        status: 1,
        vector: Some(crate::execution::TokenVector {
            emitted_count: 3,
            offered_drafts: 3,
            accepted_drafts: 2,
            verification_width: 4,
            draft_cache_consumed: (live_consumed_before + 2) as i64,
            tokens: vec![1, 2, 3, -1, -1, -1, -1, -1],
            ..Default::default()
        }),
        ..Default::default()
    };
    worker
        .complete_at(
            GraphKind::Speculative,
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
            t_spec,
        )
        .unwrap();
    assert!(worker.qos.as_ref().unwrap().retiring.is_empty());
    assert_eq!(
        worker.qos.as_ref().unwrap().table.next_eligible(&rev2_a3, t_spec),
        t_spec + Duration::from_millis(1500)
    );

    // The 3 post-cancel drain tokens charged 1500ms debt at 2 tps: even after a1 is cancelled and
    // drained, active sibling a2 CANNOT submit sampling before debt clears at +1500ms.
    assert!(
        worker
            .plan_at(t_spec + Duration::from_millis(1499))
            .unwrap()
            .0
            .is_none()
    );

    // At +1500ms, debt clears: a2 submits sampling again and a3 admits into the freed cap seat.
    let step_a2 = worker
        .plan_at(t_spec + Duration::from_millis(1500))
        .unwrap()
        .0
        .expect("a2 resumes sampling once post-cancel drain debt clears");
    assert_eq!(step_a2.kind, GraphKind::Speculative);
    assert_eq!(step_lanes_prompt_tags(&worker, &step_a2), vec![1]);

    assert_eq!(
        worker
            .admit_at(t_spec + Duration::from_millis(1500))
            .unwrap(),
        ControlFlow::Continue(true)
    );
    assert!(worker.pending.is_empty());
    assert!(active_handle_for_prompt(&worker, 2).is_some());
}

#[test]
fn worker_qos_debt_does_not_block_admission_only_terminal_sampling_after_cancel() {
    let mut fixture = Fixture::new();
    fixture.config.speculative_widths = vec![1, 4];
    fixture.config.speculative_fixed_width = Some(4);
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    worker.scheduler.enable_speculation(&[1, 4]).unwrap();
    worker.scheduler.fixed_speculative_width(Some(4)).unwrap();
    let t0 = Instant::now();

    let mut scope_grant = grant(25, "flash", 1, Lane::Default);
    scope_grant.max_concurrent = Some(1);
    scope_grant.rolling = Some(Window {
        tps: 2,
        until: t0 + Duration::from_secs(30),
    });

    let (a1, ga1) = incoming_with_qos(&fixture, vec![0], 8, scope_grant.clone(), 0, Some(t0));
    let mut grant_a2 = scope_grant.clone();
    grant_a2.nonce = [26; 16];
    let (a2, _ga2) = incoming_with_qos(&fixture, vec![1; 80], 8, grant_a2, 0, Some(t0));
    worker.enqueue_at(vec![a1, a2], t0);
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    assert_eq!(active_prompt_tokens(&worker), vec![vec![0]]);
    assert_eq!(worker.pending.len(), 1);

    let mut seq = 0u64;
    drive_to_decode(&mut worker, &mut seq, t0);
    // Advance past a1 prefill's 1-token debt (500ms at 2 tps).
    let t_spec = t0 + Duration::from_millis(500);
    let spec_step = worker.plan_at(t_spec).unwrap().0.expect("a1 speculative step");
    assert_eq!(spec_step.kind, GraphKind::Speculative);
    seq += 1;
    worker.reserve_and_pack(&spec_step, Fence(seq)).unwrap();
    let handle_a1 = active_handle_for_prompt(&worker, 0).unwrap();
    let slot_a1 = handle_a1.slot as usize;
    let live_a1 = worker.scheduler.request(handle_a1).unwrap();
    let live_consumed_before = live_a1.consumed_tokens;
    let live_generated_before = live_a1.generated_tokens;

    // Cancel a1 while in flight: retiring seat (1) == cap 1 blocks a2 admission until drain.
    ga1.cancel();
    assert_eq!(worker.admit_at(t_spec).unwrap(), ControlFlow::Continue(true));
    assert!(worker.active.iter().all(Option::is_none));
    assert_eq!(worker.pending.len(), 1);
    assert_eq!(worker.qos.as_ref().unwrap().retiring.len(), 1);

    // Drain a1 with 3 committed tokens -> retiring clears (0 < cap 1), 1500ms debt starts.
    let mut records = vec![CompletionRecord::default(); worker.config.limits.request_capacity()];
    records[slot_a1] = CompletionRecord {
        generation: handle_a1.generation as i64,
        submission_sequence: seq as i64,
        consumed_tokens: (live_consumed_before + 3) as i64,
        generated_tokens: (live_generated_before + 3) as i64,
        token_id: 3,
        status: 1,
        vector: Some(crate::execution::TokenVector {
            emitted_count: 3,
            offered_drafts: 3,
            accepted_drafts: 2,
            verification_width: 4,
            draft_cache_consumed: (live_consumed_before + 2) as i64,
            tokens: vec![1, 2, 3, -1, -1, -1, -1, -1],
            ..Default::default()
        }),
        ..Default::default()
    };
    worker
        .complete_at(
            GraphKind::Speculative,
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
            t_spec,
        )
        .unwrap();
    assert!(worker.qos.as_ref().unwrap().retiring.is_empty());

    // Once retiring drains (0 active + 0 retiring < cap 1), pacing debt must NOT block a2
    // admission or non-sampling prep (Init + first 64-token Prefill chunk); only a2's final
    // sampling chunk (64..80) must wait until debt clears at t_spec + 1500ms.
    let t_debt = t_spec + Duration::from_millis(100);
    assert_eq!(worker.admit_at(t_debt).unwrap(), ControlFlow::Continue(true));
    assert!(worker.pending.is_empty());
    assert!(active_handle_for_prompt(&worker, 1).is_some());

    let step_init = worker.plan_at(t_debt).unwrap().0.expect("a2 Init under debt");
    assert_eq!(step_init.kind, GraphKind::Init);
    seq += 1;
    worker.reserve_and_pack(&step_init, Fence(seq)).unwrap();
    complete_step_with_tokens(&mut worker, &step_init, seq, &[], t_debt);

    let step_chunk1 = worker
        .plan_at(t_debt)
        .unwrap()
        .0
        .expect("a2 non-terminal Prefill chunk under debt");
    assert_eq!(step_chunk1.kind, GraphKind::Prefill);
    assert_eq!(step_chunk1.lanes[0].tokens, 64);
    seq += 1;
    worker.reserve_and_pack(&step_chunk1, Fence(seq)).unwrap();
    complete_step_with_tokens(&mut worker, &step_chunk1, seq, &[], t_debt);

    // Terminal sampling chunk (remaining 16 tokens) cannot submit before debt clears at +1500ms.
    assert!(
        worker
            .plan_at(t_spec + Duration::from_millis(1499))
            .unwrap()
            .0
            .is_none()
    );
    let step_terminal = worker
        .plan_at(t_spec + Duration::from_millis(1500))
        .unwrap()
        .0
        .expect("a2 terminal Prefill submits once debt clears");
    assert_eq!(step_terminal.kind, GraphKind::Prefill);
    assert_eq!(step_terminal.lanes[0].tokens, 16);
}

#[test]
fn worker_qos_billing_trims_stops_excludes_eos_injected_control_and_post_stop_surplus() {
    let mut fixture = Fixture::new();
    fixture.config.speculative_widths = vec![1, 4];
    fixture.config.speculative_fixed_width = Some(4);
    let eos = fixture.config.eos_token_ids[0];
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    worker.scheduler.enable_speculation(&[1, 4]).unwrap();
    worker.scheduler.fixed_speculative_width(Some(4)).unwrap();
    let t0 = Instant::now();

    // Case 1: speculative burst [1, 2, 3 (stop), 4 (post-stop surplus)] charges only 2 tokens.
    let mut g1 = grant(31, "flash", 1, Lane::Default);
    g1.rolling = Some(Window {
        tps: 2,
        until: t0 + Duration::from_secs(30),
    });
    let (mut req1, _gen1) = incoming_with_qos(&fixture, vec![0], 8, g1.clone(), 0, Some(t0));
    req1.prompt.stop_sequences = vec![vec![3]];
    worker.enqueue_at(vec![req1], t0);
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    let mut seq = 0u64;
    drive_to_decode(&mut worker, &mut seq, t0);
    let t1 = t0 + Duration::from_millis(500);
    let step = worker.plan_at(t1).unwrap().0.expect("speculative burst");
    assert_eq!(step.kind, GraphKind::Speculative);
    seq += 1;
    worker.reserve_and_pack(&step, Fence(seq)).unwrap();
    let slot = active_handle_for_prompt(&worker, 0).unwrap().slot as usize;
    complete_step_with_tokens(&mut worker, &step, seq, &[(slot, vec![1, 2, 3, 4], 1)], t1);
    // 2 tokens at 2 tps = 1000ms debt (NOT 4 tokens = 2000ms!).
    assert_eq!(
        worker.qos.as_ref().unwrap().table.next_eligible(&g1, t1),
        t1 + Duration::from_secs(1)
    );

    // Case 2: terminating EOS (ignore_eos = false) charges 0 for EOS; only pre-EOS token counts.
    let mut g2 = grant(32, "flash", 1, Lane::Default);
    g2.rolling = Some(Window {
        tps: 2,
        until: t0 + Duration::from_secs(30),
    });
    let (req2, _gen2) = incoming_with_qos(&fixture, vec![1], 8, g2.clone(), 0, Some(t0));
    worker.enqueue_at(vec![req2], t0);
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    drive_to_decode(&mut worker, &mut seq, t0);
    let t2 = t0 + Duration::from_millis(500);
    let step = worker.plan_at(t2).unwrap().0.expect("eos burst");
    seq += 1;
    worker.reserve_and_pack(&step, Fence(seq)).unwrap();
    let handle2 = active_handle_for_prompt(&worker, 1).unwrap();
    let slot = handle2.slot as usize;
    complete_step_with_tokens(&mut worker, &step, seq, &[(slot, vec![1, eos], 2)], t2);
    // Only token `1` is billable (500ms debt), EOS is excluded.
    assert_eq!(
        worker.qos.as_ref().unwrap().table.next_eligible(&g2, t2),
        t2 + Duration::from_millis(500)
    );
    // Terminal checkpoint capture is skipped under the default 5% extra-work budget on this
    // uniform-duration fixture, so EOS transitions directly to Finishing (run Snapshot only if
    // allocated), then publish retires the slot without charging EOS.
    let phase2 = worker.scheduler.request(handle2).unwrap().phase;
    if phase2 == RequestPhase::Snapshot {
        let snap = worker.plan_at(t2).unwrap().0.expect("terminal snapshot");
        assert_eq!(snap.kind, GraphKind::Snapshot);
        seq += 1;
        worker.reserve_and_pack(&snap, Fence(seq)).unwrap();
        complete_step_with_tokens(&mut worker, &snap, seq, &[], t2);
    } else {
        assert_eq!(phase2, RequestPhase::Finishing);
    }
    assert!(worker.publish_at(t2).unwrap());
    assert!(worker.active.iter().all(Option::is_none));
    assert_eq!(
        worker.qos.as_ref().unwrap().table.next_eligible(&g2, t2),
        t2 + Duration::from_millis(500)
    );

    // Case 3: reasoning_cut injected close token is NOT billed, while hidden reasoning tokens ARE.
    let mut g3 = grant(33, "flash", 1, Lane::Default);
    g3.rolling = Some(Window {
        tps: 2,
        until: t0 + Duration::from_secs(30),
    });
    let (mut req3, _gen3) = incoming_with_qos(&fixture, vec![2], 1, g3.clone(), 0, Some(t0));
    req3.prompt.reasoning_cut = Some(budget_cut(4, 2));
    worker.enqueue_at(vec![req3], t0);
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    // Init -> Prefill (emits 1 hidden reasoning token = 500ms debt) -> prompt-anchor Snapshot ->
    // publish injects forced close token 4 and parks the continuation without charging token 4.
    for expected in [GraphKind::Init, GraphKind::Prefill, GraphKind::Snapshot] {
        let step = worker.plan_at(t0).unwrap().0.unwrap();
        assert_eq!(step.kind, expected);
        seq += 1;
        worker.reserve_and_pack(&step, Fence(seq)).unwrap();
        let toks = if expected == GraphKind::Prefill {
            vec![(step.lanes[0].request.slot as usize, vec![1], 2)]
        } else {
            vec![]
        };
        complete_step_with_tokens(&mut worker, &step, seq, &toks, t0);
    }
    assert_eq!(
        worker.qos.as_ref().unwrap().table.next_eligible(&g3, t0),
        t0 + Duration::from_millis(500)
    );
    assert!(worker.publish_at(t0).unwrap());
    assert_eq!(worker.parked.len(), 1);
    assert_eq!(worker.parked[0].0.prompt.tokens.last(), Some(&4));
    // Forced close token 4 was injected in publish_at and must NOT add any pacing debt!
    assert_eq!(
        worker.qos.as_ref().unwrap().table.next_eligible(&g3, t0),
        t0 + Duration::from_millis(500)
    );
}

#[test]
fn worker_qos_bounded_resource_backfill_protects_large_head_without_counting_cap_blocks() {
    let mut fixture = Fixture::new();
    // Fixture metadata uses page_tokens = 64 and prepared_sequence_tokens = 128.
    // With pages = 2, one 1-page active holder leaves 1 free page: a 65-token head
    // needs 2 pages and hits Capacity, while 1-token followers need 1 page and fit.
    fixture.config.limits.request_slots = 4;
    fixture.config.limits.max_active = 2;
    fixture.config.limits.pages = 2;
    fixture.config.limits.max_sequence_tokens = 128;
    fixture.config.limits.prefill_chunk_size = 64;
    let page_tokens = fixture.config.contract.cache.page_tokens;
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let t0 = Instant::now();

    // Occupy 1 page with an active holder so only 1 page remains free.
    let (holder, g_holder) = incoming_with_qos(
        &fixture,
        vec![0],
        1,
        grant(1, "X", 1, Lane::Default),
        0,
        Some(t0),
    );
    worker.enqueue_at(vec![holder], t0);
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    assert_eq!(worker.scheduler.free_page_count(), 1);

    // Enqueue 1 large request needing 2 pages (65 prompt tokens + 1 output <= 128) at t0+1ms.
    let big_tokens = vec![1u32; page_tokens + 1];
    let (big, _g_big) = incoming_with_qos(
        &fixture,
        big_tokens,
        1,
        grant(2, "X", 1, Lane::Default),
        0,
        Some(t0 + Duration::from_millis(1)),
    );
    worker.enqueue_at(vec![big], t0 + Duration::from_millis(1));

    // Up to MAX_QOS_RESOURCE_BACKFILL (8) small followers may backfill one by one past `big`.
    for i in 0..qos::MAX_QOS_RESOURCE_BACKFILL {
        let tag = (10 + i) as u8;
        let (small, g_small) = incoming_with_qos(
            &fixture,
            vec![2],
            1,
            grant(tag, "X", 1, Lane::Default),
            0,
            Some(t0 + Duration::from_millis(2 + i as u64)),
        );
        worker.enqueue_at(vec![small], t0 + Duration::from_millis(2 + i as u64));
        assert_eq!(
            worker
                .admit_at(t0 + Duration::from_millis(2 + i as u64))
                .unwrap(),
            ControlFlow::Continue(true)
        );
        assert_eq!(
            worker.active.iter().flatten().count(),
            2,
            "backfill #{i} must admit"
        );
        g_small.cancel();
        assert_eq!(
            worker
                .drain_and_reap_at(t0 + Duration::from_millis(2 + i as u64))
                .unwrap(),
            ControlFlow::Continue(true)
        );
    }

    // The 9th small follower must NOT bypass `big`: `big` is now protected against starvation.
    let (ninth, _g_ninth) = incoming_with_qos(
        &fixture,
        vec![3],
        1,
        grant(99, "X", 1, Lane::Default),
        0,
        Some(t0 + Duration::from_secs(1)),
    );
    worker.enqueue_at(vec![ninth], t0 + Duration::from_secs(1));
    assert_eq!(
        worker.admit_at(t0 + Duration::from_secs(1)).unwrap(),
        ControlFlow::Continue(false)
    );
    assert_eq!(worker.active.iter().flatten().count(), 1);
    assert_eq!(worker.pending.len(), 2);

    // Releasing the holder frees the 2nd page so `big` admits immediately.
    g_holder.cancel();
    assert_eq!(
        worker.admit_at(t0 + Duration::from_secs(2)).unwrap(),
        ControlFlow::Continue(true)
    );
    assert_eq!(worker.active.iter().flatten().count(), 1);
    assert_eq!(
        worker
            .active
            .iter()
            .flatten()
            .next()
            .unwrap()
            .incoming
            .prompt
            .tokens
            .len(),
        page_tokens + 1
    );
}

#[test]
fn worker_qos_many_capped_waiters_do_not_consume_backfill_budget_or_block_other_scopes() {
    let fixture = Fixture::new();
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let t0 = Instant::now();

    let mut capped = grant(40, "X", 1, Lane::Default);
    capped.max_concurrent = Some(1);
    let (active_a, _ga) = incoming_with_qos(&fixture, vec![0], 4, capped.clone(), 0, Some(t0));
    worker.enqueue_at(vec![active_a], t0);
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));

    // Queue more than MAX_QOS_RESOURCE_BACKFILL (12 > 8) cap-blocked waiters from the same scope,
    // followed by one eligible request from an unrelated scope.
    let mut queued = Vec::new();
    let mut gens = Vec::new();
    for i in 0..12u8 {
        let mut g = capped.clone();
        g.nonce = [100 + i; 16];
        let (inc, generation) = incoming_with_qos(
            &fixture,
            vec![1],
            4,
            g,
            0,
            Some(t0 + Duration::from_millis(1 + u64::from(i))),
        );
        queued.push(inc);
        gens.push(generation);
    }
    let (other, _g_other) = incoming_with_qos(
        &fixture,
        vec![2],
        4,
        grant(41, "X", 1, Lane::Default),
        0,
        Some(t0 + Duration::from_secs(1)),
    );
    queued.push(other);
    worker.enqueue_at(queued, t0 + Duration::from_secs(1));
    assert_eq!(
        worker.admit_at(t0 + Duration::from_secs(1)).unwrap(),
        ControlFlow::Continue(true)
    );

    assert_eq!(worker.active.iter().flatten().count(), 2);
    assert!(active_handle_for_prompt(&worker, 2).is_some());
    assert_eq!(worker.pending.len(), 12);
    drop(gens);
}

#[test]
fn worker_qos_paced_scope_serializes_single_sampling_lane_rotates_fairly_and_preserves_prep() {
    let fixture = Fixture::new();
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let mut graphs = crate::model::testing::manifest(&fixture.config).graphs;
    for graph in &mut graphs {
        graph.estimated_duration_ns = match graph.kind {
            // Keep the submission window open to prove in-flight serialization on a 2nd plan.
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

    // Admit two siblings A(0), B(1) in scope 61 (unpaced rev 1) and two siblings U1(2), U2(3)
    // in unpaced scope 62, advancing all four to Decode.
    let mut g_a = grant(61, "flash", 1, Lane::Default);
    g_a.max_concurrent = Some(3);
    let mut g_b = g_a.clone();
    g_b.nonce = [62; 16];
    let g_u1 = grant(62, "flash", 1, Lane::Default);
    let mut g_u2 = g_u1.clone();
    g_u2.nonce = [63; 16];

    let (a, ga) = incoming_with_qos(&fixture, vec![0], 16, g_a, 0, Some(t0));
    let (b, _gb) = incoming_with_qos(&fixture, vec![1], 16, g_b, 0, Some(t0));
    let (u1, gu1) = incoming_with_qos(&fixture, vec![2], 16, g_u1, 0, Some(t0));
    let (u2, gu2) = incoming_with_qos(&fixture, vec![3], 16, g_u2, 0, Some(t0));
    worker.enqueue_at(vec![a, b, u1, u2], t0);
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    let mut seq = 0u64;
    drive_to_decode(&mut worker, &mut seq, t0);

    // Activate rev 2 pacing (2 tps) on scope 61 via a cancelled policy carrier.
    let mut paced = grant(61, "flash", 2, Lane::Default);
    paced.max_concurrent = Some(3);
    paced.rolling = Some(Window {
        tps: 2,
        until: t0 + Duration::from_secs(30),
    });
    let (carrier, g_carrier) = incoming_with_qos(&fixture, vec![4], 4, paced.clone(), 0, Some(t0));
    worker.enqueue_at(vec![carrier], t0);
    g_carrier.cancel();
    assert_eq!(
        worker.drain_and_reap_at(t0).unwrap(),
        ControlFlow::Continue(true)
    );

    // Repeated non-committing plans stay deterministic: paced scope 61 siblings A(0) and B(1)
    // co-batch into one verification step alongside unpaced scope 62 siblings U1(2) and U2(3).
    let probe1 = worker.plan_at(t0).unwrap().0.expect("paced decode plan 1");
    let probe2 = worker.plan_at(t0).unwrap().0.expect("paced decode plan 2");
    assert_eq!(probe1.kind, GraphKind::Decode);
    assert_eq!(
        step_lanes_prompt_tags(&worker, &probe1),
        step_lanes_prompt_tags(&worker, &probe2),
        "repeated non-committing plans must stay deterministic"
    );
    let tags1 = step_lanes_prompt_tags(&worker, &probe1);
    assert!(tags1.contains(&0) && tags1.contains(&1));
    assert!(tags1.contains(&2) && tags1.contains(&3));

    // Commit step 1 without completing: while scope 61's single verification batch is in flight,
    // neither A nor B may enter a pipelined 2nd frame, while unpaced U1 and U2 still pipeline.
    seq += 1;
    let fence1 = seq;
    worker.reserve_and_pack(&probe1, Fence(fence1)).unwrap();
    let pipelined = worker
        .plan_at(t0)
        .unwrap()
        .0
        .expect("unpaced scope 62 must still pipeline while scope 61 is in flight");
    let pipe_tags = step_lanes_prompt_tags(&worker, &pipelined);
    assert!(!pipe_tags.contains(&0) && !pipe_tags.contains(&1));
    assert!(pipe_tags.contains(&2) && pipe_tags.contains(&3));

    let slot_a = active_handle_for_prompt(&worker, 0).unwrap().slot as usize;
    let slot_b = active_handle_for_prompt(&worker, 1).unwrap().slot as usize;
    let slot_u1 = active_handle_for_prompt(&worker, 2).unwrap().slot as usize;
    let slot_u2 = active_handle_for_prompt(&worker, 3).unwrap().slot as usize;
    complete_step_with_tokens(
        &mut worker,
        &probe1,
        fence1,
        &[
            (slot_a, vec![1], 1),
            (slot_b, vec![1], 1),
            (slot_u1, vec![1], 1),
            (slot_u2, vec![1], 1),
        ],
        t0,
    );

    // Combined 2 tokens at 2 tps = 1000ms debt: at +999ms neither A nor B may sample; U1/U2 continue.
    let under_debt = worker
        .plan_at(t0 + Duration::from_millis(999))
        .unwrap()
        .0
        .expect("unpaced scope continues under peer debt");
    let debt_tags = step_lanes_prompt_tags(&worker, &under_debt);
    assert!(!debt_tags.contains(&0) && !debt_tags.contains(&1));
    assert!(debt_tags.contains(&2) && debt_tags.contains(&3));

    // At +1000ms (debt clears), scope 61 co-batches A and B again; cancelling A leaves B active.
    let t2 = t0 + Duration::from_secs(1);
    let step2_preview = worker.plan_at(t2).unwrap().0.expect("co-batch resumes at +1000ms");
    let tags2 = step_lanes_prompt_tags(&worker, &step2_preview);
    assert!(tags2.contains(&0) && tags2.contains(&1));
    assert!(tags2.contains(&2) && tags2.contains(&3));

    ga.cancel();
    gu1.cancel();
    gu2.cancel();
    assert_eq!(
        worker.drain_and_reap_at(t2).unwrap(),
        ControlFlow::Continue(true)
    );
    let after_cancel = worker
        .plan_at(t2)
        .unwrap()
        .0
        .expect("B must continue sampling cleanly after A cancels");
    assert_eq!(step_lanes_prompt_tags(&worker, &after_cancel), vec![1]);

    // Run B once at t2 to create 500ms debt, then admit multi-chunk sibling P(4, 80 tokens = 2
    // chunks) into the same paced scope 61: P must admit despite debt, progress non-sampling Init
    // and chunk 1 (64 tokens) while gated under debt, and once debt clears at most one sampling
    // lane plans across B and P.
    let step_b = worker.plan_at(t2).unwrap().0.expect("B decode before debt");
    assert_eq!(step_b.kind, GraphKind::Decode);
    assert_eq!(step_lanes_prompt_tags(&worker, &step_b), vec![1]);
    seq += 1;
    worker.reserve_and_pack(&step_b, Fence(seq)).unwrap();
    complete_step_with_tokens(&mut worker, &step_b, seq, &[(slot_b, vec![1], 1)], t2);

    let mut g_p = paced;
    g_p.nonce = [64; 16];
    let (p, _gp) = incoming_with_qos(&fixture, vec![4; 80], 8, g_p, 0, Some(t2));
    worker.enqueue_at(vec![p], t2);
    assert_eq!(worker.admit_at(t2).unwrap(), ControlFlow::Continue(true));

    let t_debt = t2 + Duration::from_millis(100);
    let p_init = worker
        .plan_at(t_debt)
        .unwrap()
        .0
        .expect("P Init must proceed while scope 61 is debt-blocked");
    assert_eq!(p_init.kind, GraphKind::Init);
    assert_eq!(step_lanes_prompt_tags(&worker, &p_init), vec![4]);
    seq += 1;
    worker.reserve_and_pack(&p_init, Fence(seq)).unwrap();
    complete_step_with_tokens(&mut worker, &p_init, seq, &[], t_debt);

    let p_chunk1 = worker
        .plan_at(t_debt)
        .unwrap()
        .0
        .expect("P non-terminal Prefill chunk must proceed while scope 61 is debt-blocked");
    assert_eq!(p_chunk1.kind, GraphKind::Prefill);
    assert_eq!(step_lanes_prompt_tags(&worker, &p_chunk1), vec![4]);
    assert_eq!(p_chunk1.lanes[0].tokens, 64);
    seq += 1;
    worker.reserve_and_pack(&p_chunk1, Fence(seq)).unwrap();
    complete_step_with_tokens(&mut worker, &p_chunk1, seq, &[], t_debt);

    // Terminal 16-token chunk and B Decode stay gated until debt clears at t2 + 500ms, then at
    // most ONE sampling lane executes.
    assert!(worker.plan_at(t_debt).unwrap().0.is_none());
    let resumed = worker
        .plan_at(t2 + Duration::from_millis(500))
        .unwrap()
        .0
        .expect("one sampling lane resumes once debt clears");
    assert_eq!(resumed.lanes.len(), 1);
}

#[test]
fn worker_qos_paced_scope_skips_unlaunchable_sibling_and_gates_false_before_true() {
    // 1. A sibling next in cyclic order that is not yet sampling-ready (Initialize / non-terminal
    // multi-chunk Prefill) must never pin a paced scope's single sampling grant away from a ready
    // Decode sibling, while still advancing its own non-sampling prep and sampling once ready.
    let fixture = Fixture::new();
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let t0 = Instant::now();

    let mut paced = grant(65, "flash", 1, Lane::Default);
    paced.max_concurrent = Some(3);
    paced.rolling = Some(Window {
        tps: 2,
        until: t0 + Duration::from_secs(60),
    });

    // Admit B(1) first, drive it to Decode, and complete one paced Decode so the fair cursor
    // advances past B(seq=1).
    let mut g_b = paced.clone();
    g_b.nonce = [10; 16];
    let (b, _gb) = incoming_with_qos(&fixture, vec![1], 16, g_b, 0, Some(t0));
    worker.enqueue_at(vec![b], t0);
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    let mut seq = 0u64;
    drive_to_decode(&mut worker, &mut seq, t0);
    let t1 = t0 + Duration::from_secs(1);
    let first_b = worker.plan_at(t1).unwrap().0.expect("B initial paced decode");
    assert_eq!(first_b.kind, GraphKind::Decode);
    assert_eq!(step_lanes_prompt_tags(&worker, &first_b), vec![1]);
    seq += 1;
    worker.reserve_and_pack(&first_b, Fence(seq)).unwrap();
    let slot_b = active_handle_for_prompt(&worker, 1).unwrap().slot as usize;
    complete_step_with_tokens(&mut worker, &first_b, seq, &[(slot_b, vec![1], 1)], t1);

    // At t2 = t1 + 1s (debt clear), admit multi-chunk A(0, 80 tokens) so A(seq=2) is next in
    // cyclic order yet not directly sampling-ready. Verify B continues decoding, A completes its
    // non-sampling Init + chunk 1 and then samples its terminal 16-token chunk, and no step ever
    // schedules more than one sampling lane from scope 65.
    let t2 = t1 + Duration::from_secs(1);
    let mut g_a = paced.clone();
    g_a.nonce = [11; 16];
    let (a, _ga) = incoming_with_qos(&fixture, vec![0; 80], 8, g_a, 0, Some(t2));
    worker.enqueue_at(vec![a], t2);
    assert_eq!(worker.admit_at(t2).unwrap(), ControlFlow::Continue(true));
    assert_eq!(worker.active.iter().flatten().count(), 2);

    let mut b_decoded = false;
    let mut a_sampled_terminal = false;
    let mut now = t2;
    for _ in 0..16 {
        let Some(step) = worker.plan_at(now).unwrap().0 else {
            now += Duration::from_millis(500);
            continue;
        };
        if step.kind == GraphKind::Decode && step_lanes_prompt_tags(&worker, &step).contains(&1) {
            b_decoded = true;
        }
        if step.kind == GraphKind::Prefill
            && step_lanes_prompt_tags(&worker, &step) == vec![0]
            && step.lanes[0].tokens == 16
        {
            a_sampled_terminal = true;
        }
        seq += 1;
        worker.reserve_and_pack(&step, Fence(seq)).unwrap();
        let mut tokens = Vec::new();
        for (row, lane) in step.lanes.iter().enumerate() {
            let live = worker.scheduler.request(lane.request).unwrap();
            if qos::step_lane_samples(&step, row, live) {
                tokens.push((lane.request.slot as usize, vec![1], 1));
            }
        }
        complete_step_with_tokens(&mut worker, &step, seq, &tokens, now);
        if b_decoded && a_sampled_terminal {
            break;
        }
    }
    assert!(b_decoded, "ready Decode sibling B must decode while A runs non-sampling prep");
    assert!(a_sampled_terminal, "multi-chunk sibling A must reach and sample its terminal chunk");

    // 2. Gate false before true under tight KV page pressure: place newer B at slot 0 (lower slot
    // index) and older A at slot 1. When A becomes debt-gated (true -> false) in the same
    // refresh_qos_gates pass that unblocks page-starved newer B (false -> true), gating A false
    // first must cause older A to yield instead of newer B self-preempting.
    let mut tight = Fixture::new();
    tight.config.prepared_sequence_tokens = 256;
    tight.config.limits.max_sequence_tokens = 256;
    tight.config.limits.max_active = 2;
    tight.config.limits.pages = 4;
    let (_tx2, rx2) = mpsc::channel();
    let mut w2 = tight.worker(rx2);
    let t_p0 = Instant::now();

    // Occupy slot 0 briefly with a dummy so older A lands in slot 1, then release slot 0 for B.
    let (dummy, g_dummy) = incoming_with_qos(
        &tight,
        vec![9],
        1,
        grant(68, "flash", 1, Lane::Default),
        0,
        Some(t_p0),
    );
    let g_a_unpaced = grant(66, "flash", 1, Lane::Default);
    let (req_a, mut ga2) = incoming_with_qos(&tight, vec![0], 100, g_a_unpaced, 0, Some(t_p0));
    w2.enqueue_at(vec![dummy, req_a], t_p0);
    assert_eq!(w2.admit_at(t_p0).unwrap(), ControlFlow::Continue(true));
    let handle_a = active_handle_for_prompt(&w2, 0).unwrap();
    assert_eq!(handle_a.slot, 1);
    g_dummy.cancel();
    assert_eq!(
        w2.drain_and_reap_at(t_p0).unwrap(),
        ControlFlow::Continue(true)
    );

    let mut g_b_paced = grant(67, "flash", 1, Lane::Default);
    g_b_paced.rolling = Some(Window {
        tps: 2,
        until: t_p0 + Duration::from_secs(120),
    });
    let (req_b, mut gb2) = incoming_with_qos(&tight, vec![1; 64], 100, g_b_paced, 0, Some(t_p0));
    w2.enqueue_at(vec![req_b], t_p0);
    assert_eq!(w2.admit_at(t_p0).unwrap(), ControlFlow::Continue(true));
    let handle_b = active_handle_for_prompt(&w2, 1).unwrap();
    assert_eq!(handle_b.slot, 0);
    assert_eq!(w2.scheduler.free_page_count(), 0);

    // Advance A and B to Decode, then advance B to consumed_tokens == 126 (one token before the
    // 2-page decode horizon boundary at 127). Drain each Generation's 64-event channel per step so
    // the test reader does not trigger event_budget_exceeded cancellation during the 63-token setup.
    let mut seq2 = 0u64;
    let mut t_cur = t_p0;
    for _ in 0..80 {
        let b_live = w2.scheduler.request(handle_b).unwrap();
        let a_live = w2.scheduler.request(handle_a).unwrap();
        if a_live.phase == RequestPhase::Decode
            && b_live.phase == RequestPhase::Decode
            && b_live.consumed_tokens == 126
        {
            break;
        }
        let step = w2.plan_at(t_cur).unwrap().0.expect("setup step");
        seq2 += 1;
        w2.reserve_and_pack(&step, Fence(seq2)).unwrap();
        let mut tokens = Vec::new();
        for (row, lane) in step.lanes.iter().enumerate() {
            let live = w2.scheduler.request(lane.request).unwrap();
            if qos::step_lane_samples(&step, row, live) {
                tokens.push((lane.request.slot as usize, vec![1], 1));
            }
        }
        complete_step_with_tokens(&mut w2, &step, seq2, &tokens, t_cur);
        while ga2.events.try_recv().is_ok() {}
        while gb2.events.try_recv().is_ok() {}
        t_cur += Duration::from_secs(1);
    }
    assert_eq!(w2.scheduler.request(handle_a).unwrap().phase, RequestPhase::Decode);
    assert_eq!(w2.scheduler.request(handle_b).unwrap().phase, RequestPhase::Decode);
    assert_eq!(w2.scheduler.request(handle_b).unwrap().consumed_tokens, 126);
    assert_eq!(w2.scheduler.stats().preemptions, 0);

    // Activate 4 tps pacing (250ms/token) on scope 66 (A) via a cancelled carrier so A clears debt
    // earlier than B (2 tps = 500ms/token).
    let mut g_a_paced = grant(66, "flash", 2, Lane::Default);
    g_a_paced.rolling = Some(Window {
        tps: 4,
        until: t_cur + Duration::from_secs(60),
    });
    let (a_carrier, g_a_carrier) =
        incoming_with_qos(&tight, vec![3], 4, g_a_paced, 0, Some(t_cur));
    w2.enqueue_at(vec![a_carrier], t_cur);
    g_a_carrier.cancel();
    assert_eq!(
        w2.drain_and_reap_at(t_cur).unwrap(),
        ControlFlow::Continue(true)
    );
    assert_eq!(w2.active.iter().flatten().count(), 2);

    // Commit Decode({A, B}) at t_cur so B crosses consumed=127, then call plan_at while the step
    // is in flight so both A and B are gated false before completion (preventing preemption during
    // complete_at).
    let cross_step = w2.plan_at(t_cur).unwrap().0.expect("cross boundary decode");
    assert_eq!(cross_step.kind, GraphKind::Decode);
    assert_eq!(cross_step.lanes.len(), 2);
    seq2 += 1;
    let cross_fence = seq2;
    w2.reserve_and_pack(&cross_step, Fence(cross_fence)).unwrap();
    let _ = w2.plan_at(t_cur).unwrap();
    complete_step_with_tokens(
        &mut w2,
        &cross_step,
        cross_fence,
        &[
            (handle_a.slot as usize, vec![1], 1),
            (handle_b.slot as usize, vec![1], 1),
        ],
        t_cur,
    );
    while ga2.events.try_recv().is_ok() {}
    while gb2.events.try_recv().is_ok() {}
    assert_eq!(w2.scheduler.request(handle_b).unwrap().consumed_tokens, 127);
    assert_eq!(w2.scheduler.stats().preemptions, 0);

    // At t_cur + 300ms, A's 250ms debt has cleared while B remains gated until +500ms. Run A once
    // so A incurs debt until +550ms while keeping one uncommitted partial tail page to yield.
    let t_a_only = t_cur + Duration::from_millis(300);
    let step_a = w2
        .plan_at(t_a_only)
        .unwrap()
        .0
        .expect("A decodes alone at +300ms");
    assert_eq!(step_a.kind, GraphKind::Decode);
    assert_eq!(step_lanes_prompt_tags(&w2, &step_a), vec![0]);
    seq2 += 1;
    w2.reserve_and_pack(&step_a, Fence(seq2)).unwrap();
    complete_step_with_tokens(
        &mut w2,
        &step_a,
        seq2,
        &[(handle_a.slot as usize, vec![1], 1)],
        t_a_only,
    );
    while ga2.events.try_recv().is_ok() {}
    assert_eq!(w2.scheduler.stats().preemptions, 0);

    // At t_cur + 500ms, slot 0 (newer B, page-starved at 127) unblocks while slot 1 (older A) is
    // debt-blocked until +550ms. Debt-gated older A must yield instead of newer B self-preempting.
    let t_handoff = t_cur + Duration::from_millis(500);
    let first_after = w2.plan_at(t_handoff).unwrap().0;
    assert!(
        w2.scheduler.request(handle_a).unwrap().preempted(),
        "debt-gated older A must yield ahead of unblocking newer B"
    );
    assert!(
        !w2.scheduler.request(handle_b).unwrap().preempted(),
        "unblocking newer B must not self-preempt"
    );
    let snap = first_after.expect("debt-gated older A must schedule its single terminal Snapshot");
    assert_eq!(snap.kind, GraphKind::Snapshot);
    assert_eq!(step_lanes_prompt_tags(&w2, &snap), vec![0]);
    assert_eq!(w2.scheduler.stats().preemptions, 1);
    seq2 += 1;
    w2.reserve_and_pack(&snap, Fence(seq2)).unwrap();
    complete_step_with_tokens(&mut w2, &snap, seq2, &[], t_handoff);
    assert_eq!(
        w2.scheduler.stats().preemptions,
        1,
        "completing A's terminal Snapshot before publish must not self-preempt B"
    );
    assert!(!w2.scheduler.request(handle_b).unwrap().preempted());
    assert!(w2.publish_at(t_handoff).unwrap());
    assert_eq!(w2.parked.len(), 1);
    assert!(!w2.scheduler.request(handle_b).unwrap().preempted());
    assert_eq!(w2.scheduler.stats().preemptions, 1);
    let step_b = w2
        .plan_at(t_handoff)
        .unwrap()
        .0
        .expect("B must decode once debt-gated older A yields its pages");
    assert_eq!(step_b.kind, GraphKind::Decode);
    assert_eq!(step_lanes_prompt_tags(&w2, &step_b), vec![1]);
}

#[test]
fn worker_qos_paced_scope_bounds_prereq_vip_and_batch_progress_under_high_rate() {
    let fixture = Fixture::new();
    let t0 = Instant::now();

    // 1. At 200 tps (5ms debt per token, 10ms step interval so debt clears every step), a VIP
    // Restore or Initialize prerequisite sibling in the same paced scope must not starve behind a
    // continuously decoding Default sibling.
    let (_tx1, rx1) = mpsc::channel();
    let mut w1 = fixture.worker(rx1);
    let mut seq1 = 0u64;

    // Seed a published 64-token GPU checkpoint [2; 64] so a subsequent VIP arrival enters Restore.
    let (seed, mut g_seed) = incoming_with_qos(
        &fixture,
        vec![2; 64],
        1,
        grant(80, "flash", 1, Lane::Default),
        0,
        Some(t0),
    );
    w1.enqueue_at(vec![seed], t0);
    assert_eq!(w1.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    for _ in 0..8 {
        if w1.active.iter().all(Option::is_none) {
            break;
        }
        if let Some(step) = w1.plan_at(t0).unwrap().0 {
            seq1 += 1;
            w1.reserve_and_pack(&step, Fence(seq1)).unwrap();
            let mut tokens = Vec::new();
            for (row, lane) in step.lanes.iter().enumerate() {
                let live = w1.scheduler.request(lane.request).unwrap();
                if qos::step_lane_samples(&step, row, live) {
                    tokens.push((lane.request.slot as usize, vec![1], 2));
                }
            }
            complete_step_with_tokens(&mut w1, &step, seq1, &tokens, t0);
            while g_seed.events.try_recv().is_ok() {}
        }
        let _ = w1.publish_at(t0).unwrap();
    }
    assert!(w1.active.iter().all(Option::is_none));

    let mut paced200 = grant(81, "flash", 1, Lane::Default);
    paced200.max_concurrent = Some(3);
    paced200.rolling = Some(Window {
        tps: 200,
        until: t0 + Duration::from_secs(120),
    });
    let (dec, mut g_dec) = incoming_with_qos(&fixture, vec![0], 40, paced200.clone(), 0, Some(t0));
    w1.enqueue_at(vec![dec], t0);
    assert_eq!(w1.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    drive_to_decode(&mut w1, &mut seq1, t0 + Duration::from_secs(1));
    while g_dec.events.try_recv().is_ok() {}

    // Admit VIP Restore sibling R ([2; 64] + [3]) in the same paced scope 81 at 200 tps.
    let mut now1 = t0 + Duration::from_secs(2);
    let mut g_restore = paced200.clone();
    g_restore.lane = Lane::Vip;
    g_restore.nonce = [81; 16];
    let mut restore_prompt = vec![2; 64];
    restore_prompt.push(3);
    let (req_r, mut g_r) = incoming_with_qos(&fixture, restore_prompt, 8, g_restore, 0, Some(now1));
    w1.enqueue_at(vec![req_r], now1);
    assert_eq!(w1.admit_at(now1).unwrap(), ControlFlow::Continue(true));
    let handle_r = active_handle_for_prompt(&w1, 2).unwrap();
    assert_eq!(
        w1.scheduler.request(handle_r).unwrap().phase,
        RequestPhase::Restore
    );

    for _ in 0..4 {
        if w1.scheduler.request(handle_r).unwrap().phase == RequestPhase::Decode {
            break;
        }
        let step = w1.plan_at(now1).unwrap().0.expect("200 tps restore step");
        seq1 += 1;
        w1.reserve_and_pack(&step, Fence(seq1)).unwrap();
        let mut tokens = Vec::new();
        for (row, lane) in step.lanes.iter().enumerate() {
            let live = w1.scheduler.request(lane.request).unwrap();
            if qos::step_lane_samples(&step, row, live) {
                tokens.push((lane.request.slot as usize, vec![1], 1));
            }
        }
        complete_step_with_tokens(&mut w1, &step, seq1, &tokens, now1);
        while g_dec.events.try_recv().is_ok() {}
        while g_r.events.try_recv().is_ok() {}
        now1 += Duration::from_millis(10);
    }
    assert_eq!(
        w1.scheduler.request(handle_r).unwrap().phase,
        RequestPhase::Decode,
        "VIP Restore sibling must reach Decode promptly at 200 tps without starving behind Default Decode"
    );

    // Admit VIP Initialize sibling I ([4]) in the same paced scope 81 at 200 tps.
    let mut g_init = paced200;
    g_init.lane = Lane::Vip;
    g_init.nonce = [82; 16];
    let (req_i, mut g_i) = incoming_with_qos(&fixture, vec![4], 8, g_init, 0, Some(now1));
    w1.enqueue_at(vec![req_i], now1);
    assert_eq!(w1.admit_at(now1).unwrap(), ControlFlow::Continue(true));
    let handle_i = active_handle_for_prompt(&w1, 4).unwrap();
    assert_eq!(
        w1.scheduler.request(handle_i).unwrap().phase,
        RequestPhase::Initialize
    );
    for _ in 0..16 {
        if w1.scheduler.request(handle_i).unwrap().phase == RequestPhase::Decode {
            break;
        }
        let step = w1.plan_at(now1).unwrap().0.expect("200 tps init step");
        seq1 += 1;
        w1.reserve_and_pack(&step, Fence(seq1)).unwrap();
        let mut tokens = Vec::new();
        for (row, lane) in step.lanes.iter().enumerate() {
            let live = w1.scheduler.request(lane.request).unwrap();
            if qos::step_lane_samples(&step, row, live) {
                tokens.push((lane.request.slot as usize, vec![1], 1));
            }
        }
        complete_step_with_tokens(&mut w1, &step, seq1, &tokens, now1);
        while g_dec.events.try_recv().is_ok() {}
        while g_r.events.try_recv().is_ok() {}
        while g_i.events.try_recv().is_ok() {}
        now1 += Duration::from_millis(10);
    }
    assert_eq!(
        w1.scheduler.request(handle_i).unwrap().phase,
        RequestPhase::Decode,
        "VIP Initialize sibling must reach Decode promptly at 200 tps"
    );

    // 2. Multi-chunk Default sibling (OtherPrereq, 80 tokens = 2 chunks) must also make bounded
    // progress against a continuously decoding Default sibling at 200 tps even when debt always
    // clears before every step.
    let (_tx2, rx2) = mpsc::channel();
    let mut w2 = fixture.worker(rx2);
    let mut seq2 = 0u64;
    let mut scope82 = grant(82, "flash", 1, Lane::Default);
    scope82.max_concurrent = Some(2);
    scope82.rolling = Some(Window {
        tps: 200,
        until: t0 + Duration::from_secs(120),
    });
    let (d2, mut g_d2) = incoming_with_qos(&fixture, vec![0], 48, scope82.clone(), 0, Some(t0));
    w2.enqueue_at(vec![d2], t0);
    assert_eq!(w2.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    drive_to_decode(&mut w2, &mut seq2, t0 + Duration::from_secs(1));
    while g_d2.events.try_recv().is_ok() {}

    let mut now2 = t0 + Duration::from_secs(2);
    let mut g_multi = scope82;
    g_multi.nonce = [83; 16];
    let (multi, mut g_m) = incoming_with_qos(&fixture, vec![1; 80], 8, g_multi, 0, Some(now2));
    w2.enqueue_at(vec![multi], now2);
    assert_eq!(w2.admit_at(now2).unwrap(), ControlFlow::Continue(true));
    let handle_m = active_handle_for_prompt(&w2, 1).unwrap();
    for _ in 0..32 {
        if w2.scheduler.request(handle_m).unwrap().phase == RequestPhase::Decode {
            break;
        }
        let Some(step) = w2.plan_at(now2).unwrap().0 else {
            now2 += Duration::from_millis(3);
            continue;
        };
        seq2 += 1;
        w2.reserve_and_pack(&step, Fence(seq2)).unwrap();
        let mut tokens = Vec::new();
        for (row, lane) in step.lanes.iter().enumerate() {
            let live = w2.scheduler.request(lane.request).unwrap();
            if qos::step_lane_samples(&step, row, live) {
                tokens.push((lane.request.slot as usize, vec![1], 1));
            }
        }
        complete_step_with_tokens(&mut w2, &step, seq2, &tokens, now2);
        let _ = w2.publish_at(now2).unwrap();
        while g_d2.events.try_recv().is_ok() {}
        while g_m.events.try_recv().is_ok() {}
        now2 += Duration::from_millis(3);
    }
    assert_eq!(
        w2.scheduler.request(handle_m).unwrap().phase,
        RequestPhase::Decode,
        "multi-chunk Default sibling must make bounded progress at 200 tps"
    );

    // 3. Four concurrent streams in one scope under throttle_tps = 200 co-batch into batch = 4
    // decode steps while enforcing single-flight serialization (no pipelined 2nd frame while the
    // verification batch is in flight) and charging combined 4-token debt (20ms at 200 tps).
    let mut f3 = Fixture::new();
    f3.config.limits.request_slots = 4;
    f3.config.limits.max_active = 4;
    f3.config.limits.pages = 16;
    let (_tx3, rx3) = mpsc::channel();
    let mut w3 = f3.worker(rx3);
    let mut seq3 = 0u64;
    let mut base_g = grant(83, "flash", 1, Lane::Default);
    base_g.max_concurrent = Some(4);
    let mut reqs = Vec::new();
    let mut gens = Vec::new();
    for i in 0..4u8 {
        let mut g = base_g.clone();
        g.nonce = [84 + i; 16];
        let (inc, handle_gen) = incoming_with_qos(&f3, vec![i as u32], 32, g, 0, Some(t0));
        reqs.push(inc);
        gens.push(handle_gen);
    }
    w3.enqueue_at(reqs, t0);
    assert_eq!(w3.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    drive_to_decode(&mut w3, &mut seq3, t0);
    for handle_gen in &mut gens {
        while handle_gen.events.try_recv().is_ok() {}
    }

    let now3 = t0 + Duration::from_secs(1);
    let mut rev2 = grant(83, "flash", 2, Lane::Default);
    rev2.max_concurrent = Some(4);
    rev2.rolling = Some(Window {
        tps: 200,
        until: t0 + Duration::from_secs(120),
    });
    let (carrier, g_carrier) = incoming_with_qos(&f3, vec![9], 4, rev2, 0, Some(now3));
    w3.enqueue_at(vec![carrier], now3);
    g_carrier.cancel();
    assert_eq!(
        w3.drain_and_reap_at(now3).unwrap(),
        ControlFlow::Continue(true)
    );

    let batch4 = w3
        .plan_at(now3)
        .unwrap()
        .0
        .expect("4 concurrent streams at 200 tps must co-batch into batch=4");
    assert_eq!(batch4.kind, GraphKind::Decode);
    assert_eq!(batch4.lanes.len(), 4);
    seq3 += 1;
    let f_b4 = seq3;
    w3.reserve_and_pack(&batch4, Fence(f_b4)).unwrap();
    // Single-flight-batch-per-scope blocks overlapping 2nd frame while batch4 is in flight.
    assert!(w3.plan_at(now3).unwrap().0.is_none());
    let completions: Vec<_> = batch4
        .lanes
        .iter()
        .map(|l| (l.request.slot as usize, vec![1], 1))
        .collect();
    complete_step_with_tokens(&mut w3, &batch4, f_b4, &completions, now3);
    for handle_gen in &mut gens {
        while handle_gen.events.try_recv().is_ok() {}
    }
    // 4 tokens @ 200 tps = 20ms debt: blocked at +19ms, batch=4 again at +20ms.
    assert!(w3.plan_at(now3 + Duration::from_millis(19)).unwrap().0.is_none());
    let next_batch4 = w3
        .plan_at(now3 + Duration::from_millis(20))
        .unwrap()
        .0
        .expect("batch=4 resumes at +20ms");
    assert_eq!(next_batch4.lanes.len(), 4);
}

#[test]
fn worker_qos_noncommitting_cross_scope_probes_preserve_priority_and_unscheduled_rotates() {
    let mut fixture = Fixture::new();
    fixture.config.limits.request_slots = 4;
    fixture.config.limits.max_active = 4;
    fixture.config.limits.pages = 16;
    let (_tx, rx) = mpsc::channel();
    let mut worker = fixture.worker(rx);
    let mut graphs = crate::model::testing::manifest(&fixture.config).graphs;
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

    // Scope 84 (S1): VIP A(0) + Default B(1).
    // Scope 85 (S2): Default C(2).
    // Scope 86 (S3): Default U(3), used to hold one in-flight Decode frame so grammar-constrained A
    // requires an empty queue and cannot launch while unconstrained B and C can.
    let mut g_a = grant(84, "flash", 1, Lane::Vip);
    g_a.max_concurrent = Some(2);
    let mut g_b = grant(84, "flash", 1, Lane::Default);
    g_b.max_concurrent = Some(2);
    g_b.nonce = [91; 16];
    let mut g_c = grant(85, "flash", 1, Lane::Default);
    g_c.max_concurrent = Some(2);
    let mut g_u = grant(86, "flash", 1, Lane::Default);
    g_u.rolling = Some(Window {
        tps: 4,
        until: t0 + Duration::from_secs(120),
    });

    let (a, mut ga) = incoming_with_qos(&fixture, vec![0], 32, g_a, 0, Some(t0));
    let (b, mut gb) = incoming_with_qos(&fixture, vec![1], 32, g_b, 0, Some(t0));
    let (c, mut gc) = incoming_with_qos(&fixture, vec![2], 32, g_c, 0, Some(t0));
    let (u, mut gu) = incoming_with_qos(&fixture, vec![3], 32, g_u, 0, Some(t0));
    worker.enqueue_at(vec![a, b, c, u], t0);
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    let mut seq = 0u64;
    drive_to_decode(&mut worker, &mut seq, t0);
    for g in [&mut ga, &mut gb, &mut gc, &mut gu] {
        while g.events.try_recv().is_ok() {}
    }

    // Activate rev 2 pacing (2 tps) on S1 and S2 via cancelled carriers.
    let t1 = t0 + Duration::from_secs(1);
    for (subject, tag) in [(84u8, 0u32), (85u8, 1u32)] {
        let mut p = grant(subject, "flash", 2, Lane::Default);
        p.max_concurrent = Some(2);
        p.rolling = Some(Window {
            tps: 2,
            until: t1 + Duration::from_secs(120),
        });
        let (carrier, g_carrier) = incoming_with_qos(&fixture, vec![tag], 2, p, 0, Some(t1));
        worker.enqueue_at(vec![carrier], t1);
        g_carrier.cancel();
        assert_eq!(
            worker.drain_and_reap_at(t1).unwrap(),
            ControlFlow::Continue(true)
        );
    }

    // Under single-flight-batch-per-scope, all 4 decode lanes co-batch at t1:
    // S1 (A+B = 2 tok @ 2 tps -> 1000ms), S2 (C = 1 tok @ 2 tps -> 500ms), U (1 tok @ 4 tps -> 250ms).
    let setup_step = worker.plan_at(t1).unwrap().0.expect("initial paced decode");
    let setup_tags = step_lanes_prompt_tags(&worker, &setup_step);
    assert!(setup_tags.contains(&0) && setup_tags.contains(&1));
    assert!(setup_tags.contains(&2) && setup_tags.contains(&3));
    seq += 1;
    worker.reserve_and_pack(&setup_step, Fence(seq)).unwrap();
    let slot_a = active_handle_for_prompt(&worker, 0).unwrap().slot as usize;
    let slot_b = active_handle_for_prompt(&worker, 1).unwrap().slot as usize;
    let slot_c = active_handle_for_prompt(&worker, 2).unwrap().slot as usize;
    let slot_u = active_handle_for_prompt(&worker, 3).unwrap().slot as usize;
    complete_step_with_tokens(
        &mut worker,
        &setup_step,
        seq,
        &[
            (slot_a, vec![1], 1),
            (slot_b, vec![1], 1),
            (slot_c, vec![1], 1),
            (slot_u, vec![1], 1),
        ],
        t1,
    );
    for g in [&mut ga, &mut gb, &mut gc, &mut gu] {
        while g.events.try_recv().is_ok() {}
    }

    let handle_a = active_handle_for_prompt(&worker, 0).unwrap();
    worker
        .scheduler
        .set_grammar_constrained(handle_a, true)
        .unwrap();

    // At t1 + 300ms, submit U(3) alone WITHOUT completing it so U holds 1 in-flight Decode frame.
    let t_u = t1 + Duration::from_millis(300);
    let u_step = worker.plan_at(t_u).unwrap().0.expect("U decodes alone");
    assert_eq!(step_lanes_prompt_tags(&worker, &u_step), vec![3]);
    seq += 1;
    let u_fence = seq;
    worker.reserve_and_pack(&u_step, Fence(u_fence)).unwrap();

    // At t_probe = t1 + 1000ms, S1 and S2 clear debt while U is in flight: because all seated
    // siblings of S1 (VIP A + Default B) and S2 (C) are eligible in the winning Decode cohort
    // and grammar-constrained VIP A requires an empty queue, policy.rs drains U first rather than
    // yielding to lower-value work, and repeated non-committing probes stay deterministic.
    let t_probe = t1 + Duration::from_secs(1);
    assert!(
        worker.plan_at(t_probe).unwrap().0.is_none(),
        "winning cohort containing grammar-constrained VIP A must wait for in-flight U to drain"
    );
    assert!(worker.plan_at(t_probe).unwrap().0.is_none());

    // Complete U: once the queue is empty, VIP A(0), Default B(1), and Default C(2) co-batch immediately.
    complete_step_with_tokens(
        &mut worker,
        &u_step,
        u_fence,
        &[(slot_u, vec![1], 1)],
        t_probe,
    );
    while gu.events.try_recv().is_ok() {}
    let after_drain = worker
        .plan_at(t_probe)
        .unwrap()
        .0
        .expect("VIP A joins B and C once queue drains");
    let after_tags = step_lanes_prompt_tags(&worker, &after_drain);
    assert!(
        after_tags.contains(&0) && after_tags.contains(&1) && after_tags.contains(&2),
        "grammar-constrained VIP A must co-batch with siblings once queue is empty"
    );
}

#[test]
fn worker_qos_simultaneous_unblock_protects_vip_over_lower_slot_default() {
    let t0 = Instant::now();

    // 1. Preemption protection on simultaneous unblock: place older VIP C in slot 1 and newer
    // Default B in slot 0 under tight 4-page pressure. When both scopes clear 500ms debt in the
    // same refresh_qos_gates pass with B page-starved at consumed = 127, batched gate application
    // must mark VIP C runnable before refilling so B yields instead of preempting VIP C.
    let mut tight = Fixture::new();
    tight.config.prepared_sequence_tokens = 256;
    tight.config.limits.max_sequence_tokens = 256;
    tight.config.limits.max_active = 2;
    tight.config.limits.pages = 4;
    let (_tx1, rx1) = mpsc::channel();
    let mut w1 = tight.worker(rx1);

    let (dummy, g_dummy) = incoming_with_qos(
        &tight,
        vec![9],
        1,
        grant(68, "flash", 1, Lane::Default),
        0,
        Some(t0),
    );
    let mut g_vip = grant(69, "flash", 1, Lane::Vip);
    g_vip.rolling = Some(Window {
        tps: 2,
        until: t0 + Duration::from_secs(180),
    });
    let (req_c, mut gc) = incoming_with_qos(&tight, vec![0; 40], 100, g_vip, 0, Some(t0));
    // Admit dummy into slot 0 first so priority-banded QoS admission places VIP req_c in slot 1.
    w1.enqueue_at(vec![dummy], t0);
    assert_eq!(w1.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    w1.enqueue_at(vec![req_c], t0);
    assert_eq!(w1.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    let handle_c = active_handle_for_prompt(&w1, 0).unwrap();
    assert_eq!(handle_c.slot, 1);
    g_dummy.cancel();
    assert_eq!(
        w1.drain_and_reap_at(t0).unwrap(),
        ControlFlow::Continue(true)
    );

    let mut g_def = grant(70, "flash", 1, Lane::Default);
    g_def.rolling = Some(Window {
        tps: 2,
        until: t0 + Duration::from_secs(180),
    });
    let (req_b, mut gb) = incoming_with_qos(&tight, vec![1; 64], 100, g_def, 0, Some(t0));
    w1.enqueue_at(vec![req_b], t0);
    assert_eq!(w1.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    let handle_b = active_handle_for_prompt(&w1, 1).unwrap();
    assert_eq!(handle_b.slot, 0);
    assert_eq!(w1.scheduler.free_page_count(), 0);

    let mut seq1 = 0u64;
    let mut t_cur = t0;
    for _ in 0..96 {
        let c_live = w1.scheduler.request(handle_c).unwrap();
        let b_live = w1.scheduler.request(handle_b).unwrap();
        if c_live.phase == RequestPhase::Decode
            && b_live.phase == RequestPhase::Decode
            && b_live.consumed_tokens == 126
        {
            break;
        }
        let step = w1.plan_at(t_cur).unwrap().0.expect("setup step");
        seq1 += 1;
        w1.reserve_and_pack(&step, Fence(seq1)).unwrap();
        let mut tokens = Vec::new();
        for (row, lane) in step.lanes.iter().enumerate() {
            let live = w1.scheduler.request(lane.request).unwrap();
            if qos::step_lane_samples(&step, row, live) {
                tokens.push((lane.request.slot as usize, vec![1], 1));
            }
        }
        complete_step_with_tokens(&mut w1, &step, seq1, &tokens, t_cur);
        while gc.events.try_recv().is_ok() {}
        while gb.events.try_recv().is_ok() {}
        t_cur += Duration::from_secs(1);
    }
    assert_eq!(w1.scheduler.request(handle_b).unwrap().consumed_tokens, 126);
    assert_eq!(w1.scheduler.request(handle_c).unwrap().phase, RequestPhase::Decode);
    assert!(w1.scheduler.request(handle_c).unwrap().consumed_tokens < 125);
    assert_eq!(w1.scheduler.stats().preemptions, 0);

    // Commit Decode({C, B}) at t_cur, gating both false while in flight so both clear 500ms debt
    // together at t_cur + 500ms with B page-starved at consumed = 127.
    let cross = w1.plan_at(t_cur).unwrap().0.expect("cross decode");
    assert_eq!(cross.kind, GraphKind::Decode);
    assert_eq!(cross.lanes.len(), 2);
    seq1 += 1;
    w1.reserve_and_pack(&cross, Fence(seq1)).unwrap();
    let _ = w1.plan_at(t_cur).unwrap();
    complete_step_with_tokens(
        &mut w1,
        &cross,
        seq1,
        &[
            (handle_c.slot as usize, vec![1], 1),
            (handle_b.slot as usize, vec![1], 1),
        ],
        t_cur,
    );
    while gc.events.try_recv().is_ok() {}
    while gb.events.try_recv().is_ok() {}
    assert_eq!(w1.scheduler.request(handle_b).unwrap().consumed_tokens, 127);
    assert_eq!(w1.scheduler.stats().preemptions, 0);
    // Both scopes remain debt-gated at +499ms before simultaneously clearing debt at +500ms.
    assert!(
        w1.plan_at(t_cur + Duration::from_millis(499))
            .unwrap()
            .0
            .is_none()
    );
    assert_eq!(w1.scheduler.stats().preemptions, 0);

    let t_unblock = t_cur + Duration::from_millis(500);
    let snap = w1
        .plan_at(t_unblock)
        .unwrap()
        .0
        .expect("starved Default B must yield via Snapshot rather than preempting VIP C");
    assert_eq!(snap.kind, GraphKind::Snapshot);
    assert_eq!(step_lanes_prompt_tags(&w1, &snap), vec![1]);
    assert!(w1.scheduler.request(handle_b).unwrap().preempted());
    assert!(
        !w1.scheduler.request(handle_c).unwrap().preempted(),
        "simultaneously unblocking slot-1 VIP C must never be preempted by slot-0 Default B"
    );
    assert_eq!(w1.scheduler.stats().preemptions, 1);

    seq1 += 1;
    w1.reserve_and_pack(&snap, Fence(seq1)).unwrap();
    complete_step_with_tokens(&mut w1, &snap, seq1, &[], t_unblock);
    assert_eq!(w1.scheduler.stats().preemptions, 1);
    assert!(!w1.scheduler.request(handle_c).unwrap().preempted());
    assert!(w1.publish_at(t_unblock).unwrap());
    let vip_dec = w1
        .plan_at(t_unblock)
        .unwrap()
        .0
        .expect("VIP C decodes cleanly after Default B yields");
    assert_eq!(vip_dec.kind, GraphKind::Decode);
    assert_eq!(step_lanes_prompt_tags(&w1, &vip_dec), vec![0]);

    // 2. VIP-first lookahead refill on simultaneous unblock: with 1 free page and both slot-0
    // Default B and slot-1 VIP C wanting 1 lookahead page on the same +500ms unblock, VIP C must
    // receive the free page ahead of lower-slot Default B.
    let mut five = Fixture::new();
    five.config.prepared_sequence_tokens = 256;
    five.config.limits.max_sequence_tokens = 256;
    five.config.limits.max_active = 3;
    five.config.limits.pages = 5;
    let (_tx2, rx2) = mpsc::channel();
    let mut w2 = five.worker(rx2);

    let (dummy2, g_dummy2) = incoming_with_qos(
        &five,
        vec![9],
        1,
        grant(71, "flash", 1, Lane::Default),
        0,
        Some(t0),
    );
    let mut g_vip2 = grant(72, "flash", 1, Lane::Vip);
    g_vip2.rolling = Some(Window {
        tps: 2,
        until: t0 + Duration::from_secs(120),
    });
    let (req_c2, mut gc2) = incoming_with_qos(&five, vec![0; 64], 128, g_vip2, 0, Some(t0));
    // Admit dummy2 into slot 0 first so priority-banded QoS admission places VIP req_c2 in slot 1.
    w2.enqueue_at(vec![dummy2], t0);
    assert_eq!(w2.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    w2.enqueue_at(vec![req_c2], t0);
    assert_eq!(w2.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    let handle_c2 = active_handle_for_prompt(&w2, 0).unwrap();
    assert_eq!(handle_c2.slot, 1);
    g_dummy2.cancel();
    assert_eq!(
        w2.drain_and_reap_at(t0).unwrap(),
        ControlFlow::Continue(true)
    );

    let mut g_def2 = grant(73, "flash", 1, Lane::Default);
    g_def2.rolling = Some(Window {
        tps: 2,
        until: t0 + Duration::from_secs(120),
    });
    let (req_b2, mut gb2) = incoming_with_qos(&five, vec![1; 64], 128, g_def2, 0, Some(t0));
    let (holder, mut g_holder) = incoming_with_qos(
        &five,
        vec![2],
        60,
        grant(74, "flash", 1, Lane::Default),
        0,
        Some(t0),
    );
    w2.enqueue_at(vec![req_b2, holder], t0);
    assert_eq!(w2.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    let handle_b2 = active_handle_for_prompt(&w2, 1).unwrap();
    let handle_holder = active_handle_for_prompt(&w2, 2).unwrap();
    assert_eq!(handle_b2.slot, 0);
    assert_eq!(w2.scheduler.free_page_count(), 0);

    let mut seq2 = 0u64;
    let mut t2 = t0;
    for _ in 0..32 {
        let c_live = w2.scheduler.request(handle_c2).unwrap();
        let b_live = w2.scheduler.request(handle_b2).unwrap();
        let h_live = w2.scheduler.request(handle_holder).unwrap();
        if c_live.phase == RequestPhase::Decode
            && b_live.phase == RequestPhase::Decode
            && h_live.phase == RequestPhase::Decode
            && c_live.consumed_tokens >= 65
            && b_live.consumed_tokens >= 65
        {
            break;
        }
        let step = w2.plan_at(t2).unwrap().0.expect("refill setup step");
        seq2 += 1;
        w2.reserve_and_pack(&step, Fence(seq2)).unwrap();
        let mut tokens = Vec::new();
        for (row, lane) in step.lanes.iter().enumerate() {
            let live = w2.scheduler.request(lane.request).unwrap();
            if qos::step_lane_samples(&step, row, live) {
                tokens.push((lane.request.slot as usize, vec![1], 1));
            }
        }
        complete_step_with_tokens(&mut w2, &step, seq2, &tokens, t2);
        while gc2.events.try_recv().is_ok() {}
        while gb2.events.try_recv().is_ok() {}
        while g_holder.events.try_recv().is_ok() {}
        t2 += Duration::from_secs(1);
    }
    assert_eq!(w2.scheduler.request(handle_c2).unwrap().phase, RequestPhase::Decode);
    assert_eq!(w2.scheduler.request(handle_b2).unwrap().phase, RequestPhase::Decode);
    assert_eq!(w2.scheduler.request(handle_holder).unwrap().phase, RequestPhase::Decode);
    assert!(w2.scheduler.request(handle_c2).unwrap().consumed_tokens < 125);
    assert!(w2.scheduler.request(handle_b2).unwrap().consumed_tokens < 125);

    // Run one co-batched Decode({C, B, holder}) so both C and B incur 500ms debt simultaneously
    // with 0 reserved pages, then cancel holder to expose 1 free page while both are debt-blocked.
    let both = w2.plan_at(t2).unwrap().0.expect("co-batched decode");
    assert_eq!(both.kind, GraphKind::Decode);
    assert_eq!(both.lanes.len(), 3);
    seq2 += 1;
    w2.reserve_and_pack(&both, Fence(seq2)).unwrap();
    complete_step_with_tokens(
        &mut w2,
        &both,
        seq2,
        &[
            (handle_c2.slot as usize, vec![1], 1),
            (handle_b2.slot as usize, vec![1], 1),
            (handle_holder.slot as usize, vec![1], 1),
        ],
        t2,
    );
    while gc2.events.try_recv().is_ok() {}
    while gb2.events.try_recv().is_ok() {}
    while g_holder.events.try_recv().is_ok() {}
    g_holder.cancel();
    assert_eq!(
        w2.drain_and_reap_at(t2).unwrap(),
        ControlFlow::Continue(true)
    );
    assert_eq!(w2.scheduler.free_page_count(), 1);
    assert_eq!(w2.scheduler.request(handle_b2).unwrap().reserved_page_count(), 0);
    assert_eq!(w2.scheduler.request(handle_c2).unwrap().reserved_page_count(), 0);
    // Both scopes stay debt-blocked at +499ms without taking the free page.
    assert!(
        w2.plan_at(t2 + Duration::from_millis(499))
            .unwrap()
            .0
            .is_none()
    );
    assert_eq!(w2.scheduler.free_page_count(), 1);

    // At t2 + 500ms both unblock together: VIP C (slot 1) must win the single free lookahead page.
    let resumed = w2
        .plan_at(t2 + Duration::from_millis(500))
        .unwrap()
        .0
        .expect("both resume on debt expiry");
    assert_eq!(resumed.kind, GraphKind::Decode);
    assert_eq!(w2.scheduler.free_page_count(), 0);
    assert_eq!(
        w2.scheduler.request(handle_c2).unwrap().reserved_page_count(),
        1,
        "slot-1 VIP C must receive the free lookahead page ahead of slot-0 Default B"
    );
    assert_eq!(
        w2.scheduler.request(handle_b2).unwrap().reserved_page_count(),
        0
    );
}

#[test]
fn worker_qos_simultaneous_unblock_distinguishing_controls() {
    let t0 = Instant::now();

    // 1. Admission-priority control: enqueuing [Default, Vip] in one batch admits Vip into slot 0
    // ahead of Default in slot 1 (proving priority-banded admission, not FIFO).
    let mut adm_fix = Fixture::new();
    adm_fix.config.limits.max_active = 2;
    adm_fix.config.limits.pages = 4;
    let (_tx_a, rx_a) = mpsc::channel();
    let mut wa = adm_fix.worker(rx_a);
    let (def_a, _gd_a) = incoming_with_qos(
        &adm_fix,
        vec![1],
        4,
        grant(75, "flash", 1, Lane::Default),
        0,
        Some(t0),
    );
    let (vip_a, _gv_a) = incoming_with_qos(
        &adm_fix,
        vec![2],
        4,
        grant(76, "flash", 1, Lane::Vip),
        0,
        Some(t0),
    );
    wa.enqueue_at(vec![def_a, vip_a], t0);
    assert_eq!(wa.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    assert_eq!(active_handle_for_prompt(&wa, 2).unwrap().slot, 0);
    assert_eq!(active_handle_for_prompt(&wa, 1).unwrap().slot, 1);

    // 2. Asymmetric-debt control: slot-1 VIP C (1 tps = 1000ms) vs slot-0 Default B (2 tps = 500ms,
    // starved at consumed = 127). At +500ms B clears debt while VIP C stays debt-gated, so
    // debt-gated VIP C legitimately yields to runnable B.
    let mut asym = Fixture::new();
    asym.config.prepared_sequence_tokens = 256;
    asym.config.limits.max_sequence_tokens = 256;
    asym.config.limits.max_active = 2;
    asym.config.limits.pages = 4;
    let (_tx_y, rx_y) = mpsc::channel();
    let mut wy = asym.worker(rx_y);

    let (dummy_y, g_dummy_y) = incoming_with_qos(
        &asym,
        vec![9],
        1,
        grant(77, "flash", 1, Lane::Default),
        0,
        Some(t0),
    );
    let mut g_vip_slow = grant(78, "flash", 1, Lane::Vip);
    g_vip_slow.rolling = Some(Window {
        tps: 1,
        until: t0 + Duration::from_secs(180),
    });
    let (req_cy, mut gcy) = incoming_with_qos(&asym, vec![0; 40], 100, g_vip_slow, 0, Some(t0));
    wy.enqueue_at(vec![dummy_y], t0);
    assert_eq!(wy.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    wy.enqueue_at(vec![req_cy], t0);
    assert_eq!(wy.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    let handle_cy = active_handle_for_prompt(&wy, 0).unwrap();
    assert_eq!(handle_cy.slot, 1);
    g_dummy_y.cancel();
    assert_eq!(
        wy.drain_and_reap_at(t0).unwrap(),
        ControlFlow::Continue(true)
    );

    let mut g_def_fast = grant(79, "flash", 1, Lane::Default);
    g_def_fast.rolling = Some(Window {
        tps: 2,
        until: t0 + Duration::from_secs(180),
    });
    let (req_by, mut gby) = incoming_with_qos(&asym, vec![1; 64], 100, g_def_fast, 0, Some(t0));
    wy.enqueue_at(vec![req_by], t0);
    assert_eq!(wy.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    let handle_by = active_handle_for_prompt(&wy, 1).unwrap();
    assert_eq!(handle_by.slot, 0);

    let mut seq_y = 0u64;
    let mut ty = t0;
    for _ in 0..96 {
        let c_live = wy.scheduler.request(handle_cy).unwrap();
        let b_live = wy.scheduler.request(handle_by).unwrap();
        if c_live.phase == RequestPhase::Decode
            && b_live.phase == RequestPhase::Decode
            && b_live.consumed_tokens == 126
        {
            break;
        }
        let step = wy.plan_at(ty).unwrap().0.expect("asym setup step");
        seq_y += 1;
        wy.reserve_and_pack(&step, Fence(seq_y)).unwrap();
        let mut tokens = Vec::new();
        for (row, lane) in step.lanes.iter().enumerate() {
            let live = wy.scheduler.request(lane.request).unwrap();
            if qos::step_lane_samples(&step, row, live) {
                tokens.push((lane.request.slot as usize, vec![1], 1));
            }
        }
        complete_step_with_tokens(&mut wy, &step, seq_y, &tokens, ty);
        while gcy.events.try_recv().is_ok() {}
        while gby.events.try_recv().is_ok() {}
        ty += Duration::from_secs(1);
    }
    assert_eq!(wy.scheduler.request(handle_by).unwrap().consumed_tokens, 126);
    let cross_y = wy.plan_at(ty).unwrap().0.expect("asym cross decode");
    assert_eq!(cross_y.lanes.len(), 2);
    seq_y += 1;
    wy.reserve_and_pack(&cross_y, Fence(seq_y)).unwrap();
    let _ = wy.plan_at(ty).unwrap();
    complete_step_with_tokens(
        &mut wy,
        &cross_y,
        seq_y,
        &[
            (handle_cy.slot as usize, vec![1], 1),
            (handle_by.slot as usize, vec![1], 1),
        ],
        ty,
    );
    while gcy.events.try_recv().is_ok() {}
    while gby.events.try_recv().is_ok() {}
    assert_eq!(wy.scheduler.request(handle_by).unwrap().consumed_tokens, 127);

    let t_asym = ty + Duration::from_millis(500);
    let snap_cy = wy
        .plan_at(t_asym)
        .unwrap()
        .0
        .expect("debt-gated VIP C must yield when Default B reaches zero debt first");
    assert_eq!(snap_cy.kind, GraphKind::Snapshot);
    assert_eq!(step_lanes_prompt_tags(&wy, &snap_cy), vec![0]);
    assert!(wy.scheduler.request(handle_cy).unwrap().preempted());
    assert!(!wy.scheduler.request(handle_by).unwrap().preempted());
    assert_eq!(wy.scheduler.stats().preemptions, 1);

    // 3. Same-lane priority control (pages = 5, both Default) vs surplus capacity control (pages = 6):
    // downgrading slot-1 C to Default lets slot-0 B take the single free lookahead page, whereas
    // pages = 6 (2 free pages) grants lookahead pages to both slot-1 VIP and slot-0 Default.
    let run_lookahead_control = |pages: u32, slot1_lane: Lane, tag_base: u8| -> (usize, usize, usize) {
        let mut fix = Fixture::new();
        fix.config.prepared_sequence_tokens = 256;
        fix.config.limits.max_sequence_tokens = 256;
        fix.config.limits.max_active = 3;
        fix.config.limits.pages = pages;
        let (_tx, rx) = mpsc::channel();
        let mut w = fix.worker(rx);

        let (dum, g_dum) = incoming_with_qos(
            &fix,
            vec![9],
            1,
            grant(tag_base, "flash", 1, Lane::Default),
            0,
            Some(t0),
        );
        let mut g_s1 = grant(tag_base + 1, "flash", 1, slot1_lane);
        g_s1.rolling = Some(Window {
            tps: 2,
            until: t0 + Duration::from_secs(120),
        });
        let (r_s1, mut g1) = incoming_with_qos(&fix, vec![0; 64], 128, g_s1, 0, Some(t0));
        w.enqueue_at(vec![dum], t0);
        assert_eq!(w.admit_at(t0).unwrap(), ControlFlow::Continue(true));
        w.enqueue_at(vec![r_s1], t0);
        assert_eq!(w.admit_at(t0).unwrap(), ControlFlow::Continue(true));
        let h_s1 = active_handle_for_prompt(&w, 0).unwrap();
        assert_eq!(h_s1.slot, 1);
        g_dum.cancel();
        assert_eq!(w.drain_and_reap_at(t0).unwrap(), ControlFlow::Continue(true));

        let mut g_s0 = grant(tag_base + 2, "flash", 1, Lane::Default);
        g_s0.rolling = Some(Window {
            tps: 2,
            until: t0 + Duration::from_secs(120),
        });
        let (r_s0, mut g0) = incoming_with_qos(&fix, vec![1; 64], 128, g_s0, 0, Some(t0));
        let (hld, mut gh) = incoming_with_qos(
            &fix,
            vec![2],
            60,
            grant(tag_base + 3, "flash", 1, Lane::Default),
            0,
            Some(t0),
        );
        w.enqueue_at(vec![r_s0, hld], t0);
        assert_eq!(w.admit_at(t0).unwrap(), ControlFlow::Continue(true));
        let h_s0 = active_handle_for_prompt(&w, 1).unwrap();
        let h_hld = active_handle_for_prompt(&w, 2).unwrap();
        assert_eq!(h_s0.slot, 0);

        let mut seq = 0u64;
        let mut t = t0;
        for _ in 0..32 {
            let l1 = w.scheduler.request(h_s1).unwrap();
            let l0 = w.scheduler.request(h_s0).unwrap();
            let lh = w.scheduler.request(h_hld).unwrap();
            if l1.phase == RequestPhase::Decode
                && l0.phase == RequestPhase::Decode
                && lh.phase == RequestPhase::Decode
                && l1.consumed_tokens >= 65
                && l0.consumed_tokens >= 65
            {
                break;
            }
            let step = w.plan_at(t).unwrap().0.expect("control setup step");
            seq += 1;
            w.reserve_and_pack(&step, Fence(seq)).unwrap();
            let mut tokens = Vec::new();
            for (row, lane) in step.lanes.iter().enumerate() {
                let live = w.scheduler.request(lane.request).unwrap();
                if qos::step_lane_samples(&step, row, live) {
                    tokens.push((lane.request.slot as usize, vec![1], 1));
                }
            }
            complete_step_with_tokens(&mut w, &step, seq, &tokens, t);
            while g1.events.try_recv().is_ok() {}
            while g0.events.try_recv().is_ok() {}
            while gh.events.try_recv().is_ok() {}
            t += Duration::from_secs(1);
        }
        let both = w.plan_at(t).unwrap().0.expect("control co-batched decode");
        assert_eq!(both.lanes.len(), 3);
        seq += 1;
        w.reserve_and_pack(&both, Fence(seq)).unwrap();
        complete_step_with_tokens(
            &mut w,
            &both,
            seq,
            &[
                (h_s1.slot as usize, vec![1], 1),
                (h_s0.slot as usize, vec![1], 1),
                (h_hld.slot as usize, vec![1], 1),
            ],
            t,
        );
        while g1.events.try_recv().is_ok() {}
        while g0.events.try_recv().is_ok() {}
        while gh.events.try_recv().is_ok() {}
        gh.cancel();
        assert_eq!(w.drain_and_reap_at(t).unwrap(), ControlFlow::Continue(true));
        let resumed = w
            .plan_at(t + Duration::from_millis(500))
            .unwrap()
            .0
            .expect("control unblock");
        assert_eq!(resumed.kind, GraphKind::Decode);
        (
            w.scheduler.request(h_s0).unwrap().reserved_page_count(),
            w.scheduler.request(h_s1).unwrap().reserved_page_count(),
            w.scheduler.free_page_count(),
        )
    };

    // Scarce 1 free page + both Default: slot 0 takes the page (no VIP override).
    assert_eq!(run_lookahead_control(5, Lane::Default, 80), (1, 0, 0));
    // Surplus 2 free pages + slot-1 VIP: both slot-0 Default and slot-1 VIP receive lookahead.
    assert_eq!(run_lookahead_control(6, Lane::Vip, 84), (1, 1, 0));
}

#[test]
fn worker_qos_terminal_prefill_intermediate_cut_does_not_mark_sampling_and_final_chunk_schedules() {
    let mut fixture = Fixture::new();
    fixture.config.limits.pages = 16;
    fixture.config.limits.max_active = 4;
    fixture.config.limits.request_slots = 4;
    let mut terminal_contract = fixture
        .config
        .contract
        .graphs
        .iter()
        .find(|g| {
            g.kind == crate::model::contract::GraphOperation::Prefill
                && g.graph.split('-').nth(1) == Some("1")
        })
        .cloned()
        .expect("prefill batch-1 contract graph");
    terminal_contract.kind = crate::model::contract::GraphOperation::TerminalPrefill;
    terminal_contract.graph = "TerminalPrefill-1-64".into();
    fixture.config.contract.graphs.push(terminal_contract);
    let (_tx, rx) = mpsc::channel();
    let mut worker = fixture.worker(rx);
    worker.scheduler.prefill_graphs(&[64]).unwrap();
    worker.scheduler.terminal_prefill_graphs(&[64]).unwrap();
    let t0 = Instant::now();

    // 96-token VIP prompt with an interior message boundary at 64 tokens.
    let mut prompt = vec![7u32; 96];
    prompt[0] = 1;
    let mut vip_grant = grant(90, "flash", 1, Lane::Vip);
    vip_grant.rolling = Some(Window {
        tps: 100,
        until: t0 + Duration::from_secs(60),
    });
    let (mut vip_inc, _g_vip) = incoming_with_qos(&fixture, prompt, 8, vip_grant, 0, Some(t0));
    vip_inc.prompt.message_boundaries = vec![64];

    // Competing paced Default decoder.
    let mut def_grant = grant(91, "flash", 1, Lane::Default);
    def_grant.rolling = Some(Window {
        tps: 100,
        until: t0 + Duration::from_secs(60),
    });
    let (def_inc, mut g_def) = incoming_with_qos(&fixture, vec![2], 16, def_grant, 0, Some(t0));

    worker.enqueue_at(vec![def_inc], t0);
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    let mut seq = 0u64;
    drive_to_decode(&mut worker, &mut seq, t0);
    while g_def.events.try_recv().is_ok() {}

    let t1 = t0 + Duration::from_secs(1);
    worker.enqueue_at(vec![vip_inc], t1);
    assert_eq!(worker.admit_at(t1).unwrap(), ControlFlow::Continue(true));
    let vip_handle = active_handle_for_prompt(&worker, 1).unwrap();

    // Drive VIP through Init and its intermediate 0..64 chunk.
    let mut saw_intermediate_chunk = false;
    let mut saw_final_chunk = false;
    let mut now = t1;
    for _ in 0..8 {
        let step = worker.plan_at(now).unwrap().0.expect("step");
        seq += 1;
        let fence = Fence(seq);
        let vip_row = step.lanes.iter().position(|l| l.request == vip_handle);
        if let Some(row) = vip_row {
            let live = worker.scheduler.request(vip_handle).unwrap();
            if step.lanes[row].start_position == 0 && step.lanes[row].tokens == 64 {
                saw_intermediate_chunk = true;
                assert!(
                    !qos::step_lane_samples(&step, row, live),
                    "intermediate chunk 0..64 (< 96) must not be classified as sampling even on TerminalPrefill"
                );
            }
            if step.lanes[row].start_position == 64 && step.lanes[row].tokens == 32 {
                saw_final_chunk = true;
                assert!(qos::step_lane_samples(&step, row, live));
            }
        }
        worker.reserve_and_pack(&step, fence).unwrap();
        if saw_intermediate_chunk && !saw_final_chunk {
            let active_vip = worker.active(vip_handle).unwrap();
            assert_ne!(
                active_vip.last_sampling_fence,
                Some(fence),
                "intermediate non-sampling prefill chunk must not record last_sampling_fence"
            );
        }
        let mut completions = Vec::new();
        for (row, lane) in step.lanes.iter().enumerate() {
            let live = worker.scheduler.request(lane.request).unwrap();
            if qos::step_lane_samples(&step, row, live) {
                completions.push((lane.request.slot as usize, vec![1], 1));
            }
        }
        complete_step_with_tokens(&mut worker, &step, seq, &completions, now);
        while g_def.events.try_recv().is_ok() {}
        now += Duration::from_millis(50);
        if saw_final_chunk {
            break;
        }
    }
    assert!(saw_intermediate_chunk);
    assert!(saw_final_chunk);
}

#[test]
fn worker_qos_table_evicts_idle_scopes_after_grace_and_protects_in_transit_scopes() {
    let fixture = Fixture::new();
    let (_tx, rx) = mpsc::channel();
    let mut worker = fixture.worker(rx);
    let mut qos_state = qos::QosState::default();
    qos_state.table = crate::qos::Table::with_max_scopes(4);
    let in_transit: crate::qos::signed::InTransitScopes =
        std::sync::Arc::new(std::sync::Mutex::new(std::collections::HashMap::new()));
    qos_state.in_transit_tracker = Some(in_transit.clone());
    worker.qos = Some(qos_state);

    let t0 = Instant::now();
    let mut seq = 0u64;
    // Complete 4 distinct unthrottled scopes (subjects 1..=4).
    for tag in 1..=4u8 {
        let g = grant(tag, "flash", 1, Lane::Default);
        let (inc, handle_gen) = incoming_with_qos(&fixture, vec![tag as u32], 1, g, 0, Some(t0));
        worker.enqueue_at(vec![inc], t0);
        assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
        drive_to_decode(&mut worker, &mut seq, t0);
        handle_gen.cancel();
        assert_eq!(worker.drain_and_reap_at(t0).unwrap(), ControlFlow::Continue(true));
    }
    assert_eq!(worker.qos.as_ref().unwrap().table.len(), 4);

    // Mark all 4 scopes as in-transit: even past SCOPE_EVICTION_GRACE, a 5th scope must fail closed.
    let t_after_grace = t0 + crate::qos::SCOPE_EVICTION_GRACE + Duration::from_secs(1);
    {
        let mut map = in_transit.lock().unwrap();
        for tag in 1..=4u8 {
            map.insert(scope(tag, "flash"), 1);
        }
    }
    let (inc5_blocked, mut g5_blocked) = incoming_with_qos(
        &fixture,
        vec![5],
        1,
        grant(5, "flash", 1, Lane::Default),
        0,
        Some(t_after_grace),
    );
    worker.enqueue_at(vec![inc5_blocked], t_after_grace);
    assert!(matches!(
        g5_blocked.admission.try_recv(),
        Ok(Err(Error::Admission(AdmissionError::Capacity(_))))
    ));

    // Clear in-transit on scope 1 only: scope 1 evicts cleanly, scopes 2..4 remain protected,
    // and scope 5 is accepted.
    in_transit.lock().unwrap().remove(&scope(1, "flash"));
    let (inc5_ok, g5_ok) = incoming_with_qos(
        &fixture,
        vec![5],
        1,
        grant(5, "flash", 1, Lane::Default),
        0,
        Some(t_after_grace),
    );
    worker.enqueue_at(vec![inc5_ok], t_after_grace);
    assert_eq!(
        worker.admit_at(t_after_grace).unwrap(),
        ControlFlow::Continue(true)
    );
    assert_eq!(worker.qos.as_ref().unwrap().table.len(), 4);
    drop(g5_ok);
}

#[test]
fn worker_qos_next_admission_clamps_available_slots_by_max_active() {
    let mut fixture = Fixture::new();
    fixture.config.limits.request_slots = 4;
    fixture.config.limits.max_active = 3;
    fixture.config.limits.pages = 16;
    let active_vips_counter = std::sync::atomic::AtomicUsize::new(0);
    let (_tx, rx) = mpsc::channel();
    let mut worker = fixture.worker(rx);
    worker.attach_active_vips(&active_vips_counter);
    let t0 = Instant::now();

    // Seat 2 Default requests (max_active = 3, request_slots = 4, vip_slots = 1).
    let (d1, _gd1) = incoming_with_qos(&fixture, vec![1], 8, grant(1, "flash", 1, Lane::Default), 1, Some(t0));
    let (d2, _gd2) = incoming_with_qos(&fixture, vec![2], 8, grant(2, "flash", 1, Lane::Default), 1, Some(t0));
    worker.enqueue_at(vec![d1, d2], t0);
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    assert_eq!(worker.scheduler.active_request_count(), 2);
    assert_eq!(worker.scheduler.free_slot_count(), 1);

    // Case A (W1B-03): With ONLY Default d3 queued and 1 remaining max_active slot reserved for
    // vip_slots=1 (active_vips=0), next_admission must return None (directly exercising the guard).
    let (d3, _gd3) = incoming_with_qos(&fixture, vec![3], 8, grant(3, "flash", 1, Lane::Default), 1, Some(t0));
    worker.enqueue_at(vec![d3], t0);
    assert!(
        next_admission(
            &worker.scheduler,
            worker.config.limits.max_active,
            &worker.active,
            &worker.parked,
            &worker.pending,
            worker.qos.as_ref(),
        )
        .is_none(),
        "ordinary waiter must not be selected when the sole remaining max_active slot is VIP-reserved"
    );

    // Case B: Adding a 64-token VIP waiter lets next_admission select the VIP for that reserved slot.
    let (vip, _gvip) = incoming_with_qos(&fixture, vec![4; 64], 8, grant(4, "flash", 1, Lane::Vip), 1, Some(t0));
    worker.enqueue_at(vec![vip], t0);
    let next = next_admission(
        &worker.scheduler,
        worker.config.limits.max_active,
        &worker.active,
        &worker.parked,
        &worker.pending,
        worker.qos.as_ref(),
    )
    .expect("VIP waiter must be selected for the final reserved slot");
    assert_eq!(next.prompt_tokens, 64);

    // Case C: Once VIP is seated (active_vips=1, max_active 3/3 full, available_slots=0) and
    // vip_reserved = 1 - 1 = 0, ordinary waiter d3 IS returned for Selene export_fits parity.
    assert_eq!(active_vips_counter.load(Ordering::Acquire), 0);
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    assert_eq!(active_vips_counter.load(Ordering::Acquire), 1);
    assert_eq!(worker.scheduler.active_request_count(), 3);
    let next_full = next_admission(
        &worker.scheduler,
        worker.config.limits.max_active,
        &worker.active,
        &worker.parked,
        &worker.pending,
        worker.qos.as_ref(),
    )
    .expect("ordinary waiter must remain visible to export_fits when available_slots==0 and vip_reserved==0");
    assert_eq!(next_full.prompt_tokens, 1);

    // Verify retiring the active VIP immediately drops active_vips back to 0.
    let vip_handle = active_handle_for_prompt(&worker, 4).unwrap();
    worker.retire(&[vip_handle]).unwrap();
    assert_eq!(active_vips_counter.load(Ordering::Acquire), 0);
}

#[test]
fn worker_qos_paced_scope_admits_arriving_terminal_prefills_into_cobatch_without_starving_vip_or_decode() {
    // 1. Live-repro: 4 Default siblings in a 15 tok/s paced scope with speculative W=6.
    // All 4 must finish terminal prefill promptly and co-batch B=4 instead of starving
    // sibling #4 behind Speculative(1..3).
    let mut fixture = Fixture::new();
    fixture.config.speculative_widths = vec![1, 4];
    fixture.config.speculative_fixed_width = Some(4);
    let (_tx, rx) = mpsc::channel();
    let mut worker = fixture.worker(rx);
    worker.scheduler.enable_speculation(&[1, 4]).unwrap();
    let mut graphs = crate::model::testing::manifest(&fixture.config).graphs;
    for g in &mut graphs {
        g.estimated_duration_ns = match g.kind {
            GraphKind::Prefill => 30_000_000,
            GraphKind::Decode => 15_000_000,
            GraphKind::Speculative => 20_000_000,
            _ => 5_000_000,
        };
    }
    worker.scheduler.measured_graph_durations(&graphs).unwrap();
    worker.scheduler.advance_to(crate::server::observation::monotonic_ns()).unwrap();
    let t0 = Instant::now();
    let mut g_paced = grant(88, "flash", 4, Lane::Default);
    g_paced.rolling = Some(Window { tps: 15, until: t0 + Duration::from_secs(60) });
    let mut seq = 0u64;
    let mut reqs = Vec::new();
    let mut gens = Vec::new();
    for tag in 1u8..=4 {
        let mut g = g_paced.clone();
        g.nonce = [88, tag as u8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let (inc, g_rx) = incoming_with_qos(&fixture, vec![tag as u32; 32], 32, g, 0, Some(t0));
        reqs.push(inc);
        gens.push(g_rx);
    }
    worker.enqueue_at(reqs, t0);
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));

    let mut now = t0;
    let mut prefills_done = 0usize;
    let mut saw_b4_cobatch = false;
    for _ in 0..24 {
        if let Some(step) = worker.plan_at(now).unwrap().0 {
            seq += 1;
            worker.reserve_and_pack(&step, Fence(seq)).unwrap();
            let mut tokens = Vec::new();
            let mut tags = Vec::new();
            for (row, lane) in step.lanes.iter().enumerate() {
                let live = worker.scheduler.request(lane.request).unwrap();
                let tag = worker.active[lane.request.slot as usize]
                    .as_ref()
                    .unwrap()
                    .incoming
                    .prompt
                    .tokens[0];
                tags.push(tag);
                if qos::step_lane_samples(&step, row, live) {
                    let count = if step.kind == GraphKind::Speculative { 4 } else { 1 };
                    tokens.push((lane.request.slot as usize, vec![1; count], 1));
                }
            }
            if step.kind == GraphKind::Prefill {
                prefills_done += 1;
            }
            if matches!(step.kind, GraphKind::Decode | GraphKind::Speculative) && tags.len() == 4 {
                saw_b4_cobatch = true;
                complete_step_with_tokens(&mut worker, &step, seq, &tokens, now);
                break;
            }
            complete_step_with_tokens(&mut worker, &step, seq, &tokens, now);
            let _ = worker.publish_at(now).unwrap();
        } else {
            now += Duration::from_millis(80);
        }
    }
    assert_eq!(prefills_done, 4, "all 4 paced siblings must finish terminal prefill promptly");
    assert!(saw_b4_cobatch, "all 4 paced siblings must co-batch B=4 immediately after terminal prefills");
    drop(gens);

    // 2. VIP Decode in the same paced scope must NEVER be held back by a Default TerminalPrefill.
    let fixture2 = Fixture::new();
    let (_tx2, rx2) = mpsc::channel();
    let mut w2 = fixture2.worker(rx2);
    let t1 = Instant::now();
    let mut g_vip = grant(89, "flash", 4, Lane::Vip);
    g_vip.rolling = Some(Window { tps: 15, until: t1 + Duration::from_secs(60) });
    let mut g_def = grant(89, "flash", 4, Lane::Default);
    g_def.nonce = [89; 16];
    g_def.rolling = g_vip.rolling;
    let (r_vip, _gv) = incoming_with_qos(&fixture2, vec![10; 16], 16, g_vip, 1, Some(t1));
    w2.enqueue_at(vec![r_vip], t1);
    assert_eq!(w2.admit_at(t1).unwrap(), ControlFlow::Continue(true));
    let mut seq2 = 0u64;
    drive_to_decode(&mut w2, &mut seq2, t1);
    // Seat Default sibling and run its non-sampling Init while VIP is debt-blocked at t1,
    // so Default sits in Prefill awaiting terminal sample when debt clears at t1b.
    let (r_def, _gd) = incoming_with_qos(&fixture2, vec![20; 16], 16, g_def, 1, Some(t1));
    w2.enqueue_at(vec![r_def], t1);
    assert_eq!(w2.admit_at(t1).unwrap(), ControlFlow::Continue(true));
    let def_h = active_handle_for_prompt(&w2, 20).unwrap();
    let init_step = w2.plan_at(t1).unwrap().0.expect("non-sampling Init during VIP debt");
    assert_eq!(init_step.kind, GraphKind::Init);
    seq2 += 1;
    w2.reserve_and_pack(&init_step, Fence(seq2)).unwrap();
    complete_step_with_tokens(&mut w2, &init_step, seq2, &[], t1);
    assert_eq!(w2.scheduler.request(def_h).unwrap().phase, RequestPhase::Prefill);
    let t1b = t1 + Duration::from_secs(1);
    let vip_h = active_handle_for_prompt(&w2, 10).unwrap();
    assert_eq!(w2.scheduler.request(vip_h).unwrap().phase, RequestPhase::Decode);
    // Plan next step: VIP Decode must win (never blocked by lower-band Default TerminalPrefill).
    let next_vip = w2.plan_at(t1b).unwrap().0.expect("VIP Decode step must schedule immediately");
    let vip_tags = step_lanes_prompt_tags(&w2, &next_vip);
    assert!(
        vip_tags.contains(&10),
        "VIP Decode must never be delayed by a lower-band Default TerminalPrefill in the same scope, got {vip_tags:?}"
    );

    // 3. Streak bound (MAX_PACED_PREFILL_STREAK) prevents continuous 1-token Default prefills
    // from starving a seated Default Decode sibling in the same paced scope.
    let fixture3 = Fixture::new();
    let (_tx3, rx3) = mpsc::channel();
    let mut w3 = fixture3.worker(rx3);
    let mut graphs3 = crate::model::testing::manifest(&fixture3.config).graphs;
    for g in &mut graphs3 {
        g.estimated_duration_ns = match g.kind {
            GraphKind::Prefill => 50_000_000,
            GraphKind::Decode => 1_000_000,
            _ => 5_000_000,
        };
    }
    w3.scheduler.measured_graph_durations(&graphs3).unwrap();
    let t2 = Instant::now();
    let mut g_d = grant(90, "flash", 4, Lane::Default);
    g_d.rolling = Some(Window { tps: 15, until: t2 + Duration::from_secs(60) });
    let (r_d0, _gd0) = incoming_with_qos(&fixture3, vec![30; 16], 16, g_d.clone(), 0, Some(t2));
    w3.enqueue_at(vec![r_d0], t2);
    assert_eq!(w3.admit_at(t2).unwrap(), ControlFlow::Continue(true));
    let mut seq3 = 0u64;
    drive_to_decode(&mut w3, &mut seq3, t2);

    // Seat another Default sibling and run its non-sampling Init while d0 is debt-blocked at t2.
    let mut g_d1 = g_d.clone();
    g_d1.nonce = [90; 16];
    let (r_d1, _gd1) = incoming_with_qos(&fixture3, vec![31; 16], 1, g_d1, 0, Some(t2));
    w3.enqueue_at(vec![r_d1], t2);
    assert_eq!(w3.admit_at(t2).unwrap(), ControlFlow::Continue(true));
    let d1_h = active_handle_for_prompt(&w3, 31).unwrap();
    let init3 = w3.plan_at(t2).unwrap().0.expect("non-sampling Init during Default debt");
    assert_eq!(init3.kind, GraphKind::Init);
    seq3 += 1;
    w3.reserve_and_pack(&init3, Fence(seq3)).unwrap();
    complete_step_with_tokens(&mut w3, &init3, seq3, &[], t2);
    assert_eq!(w3.scheduler.request(d1_h).unwrap().phase, RequestPhase::Prefill);
    let t2b = t2 + Duration::from_secs(1);
    // Below streak limit: Default Prefill (tag 31) is scheduled ahead of Default Decode (tag 30).
    let prefill_step = w3.plan_at(t2b).unwrap().0.expect("Default TerminalPrefill must schedule");
    assert_eq!(prefill_step.kind, GraphKind::Prefill);
    assert_eq!(step_lanes_prompt_tags(&w3, &prefill_step), vec![31]);
    // At MAX_PACED_PREFILL_STREAK: Default Decode (tag 30) MUST unlock (no Decode starvation).
    w3.qos
        .as_mut()
        .unwrap()
        .prefill_priority_streak
        .insert(g_d.scope.clone(), qos::MAX_PACED_PREFILL_STREAK);
    let unlocked_step = w3.plan_at(t2b).unwrap().0.expect("Default Decode must unlock once streak limit is hit");
    assert!(
        step_lanes_prompt_tags(&w3, &unlocked_step).contains(&30),
        "Default Decode must unlock once MAX_PACED_PREFILL_STREAK is reached, got {:?} ({:?})",
        unlocked_step.kind,
        step_lanes_prompt_tags(&w3, &unlocked_step)
    );
}

#[test]
fn worker_qos_w2_01_paced_vip_prefill_hold_preserves_vip_decode_kv_and_non_preemption() {
    // Tight KV: seat a paced debt-free VIP Decode (V_dec), a same-scope VIP Prefill (V_pre),
    // and an ordinary Default Decode (D_ord) needing KV pages. Holding V_dec 1 step for V_pre
    // must keep sampling_allowed == true so V_dec retains its KV reservations and is never
    // preempted to feed D_ord.
    // 5 pages total (page_tokens=64): V_dec takes 1 private + 1 reserved = 2 pages,
    // D_ord takes 1 private + 1 reserved = 2 pages (or 0 reserved when tight),
    // V_pre takes 1 private page -> 0 free pages, D_ord crosses page boundary (64 prompt tok)
    // and needs a mandatory decode page. Holding V_dec for V_pre must NEVER strip V_dec's
    // reserved page or let preempt_newest preempt V_dec for D_ord.
    // Fixture page_tokens=64 -> a 64-tok prompt fills 1 complete private page so Decode needs
    // 1 mandatory reserved decode_horizon page for its next token. With 4 total pages:
    //   V_dec (64 tok): 1 private + 1 mandatory reserved = 2 pages
    //   V_pre (16 tok): 1 private = 1 page
    //   D_ord (64 tok): 1 private + 0 reserved (0 free pages -> mandatory decode deficit!)
    let mut fixture = Fixture::new();
    fixture.config.limits.pages = 4;
    fixture.config.limits.max_active = 4;
    fixture.config.limits.request_slots = 4;
    let (_tx, rx) = mpsc::channel();
    let mut worker = fixture.worker(rx);
    let t0 = Instant::now();
    let mut g_vip = grant(91, "flash", 4, Lane::Vip);
    g_vip.rolling = Some(Window { tps: 15, until: t0 + Duration::from_secs(60) });
    let (r_vdec, _gv1) = incoming_with_qos(&fixture, vec![1; 64], 32, g_vip.clone(), 1, Some(t0));
    worker.enqueue_at(vec![r_vdec], t0);
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    let mut seq = 0u64;
    drive_to_decode(&mut worker, &mut seq, t0);
    let vdec_h = active_handle_for_prompt(&worker, 1).unwrap();

    // Seat V_pre (same paced VIP scope) AND non-VIP D_ord while V_dec is debt-blocked at t0.
    let mut g_vpre = g_vip.clone();
    g_vpre.nonce = [91; 16];
    let (r_vpre, _gv2) = incoming_with_qos(&fixture, vec![3; 16], 16, g_vpre, 1, Some(t0));
    let (r_dord, _gd1) = incoming_with_qos(&fixture, vec![2; 64], 32, grant(92, "flash", 4, Lane::Default), 1, Some(t0));
    worker.enqueue_at(vec![r_vpre, r_dord], t0);
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    let vpre_h = active_handle_for_prompt(&worker, 3).unwrap();
    let dord_h = active_handle_for_prompt(&worker, 2).unwrap();
    for _ in 0..8 {
        if worker.scheduler.request(vpre_h).unwrap().phase == RequestPhase::Prefill
            && worker.scheduler.request(dord_h).unwrap().phase == RequestPhase::Decode
        {
            break;
        }
        let s = worker.plan_at(t0).unwrap().0.expect("advance V_pre/D_ord during VIP debt");
        seq += 1;
        worker.reserve_and_pack(&s, Fence(seq)).unwrap();
        let mut toks = Vec::new();
        for (row, lane) in s.lanes.iter().enumerate() {
            let live = worker.scheduler.request(lane.request).unwrap();
            if qos::step_lane_samples(&s, row, live) {
                toks.push((lane.request.slot as usize, vec![1], 1));
            }
        }
        complete_step_with_tokens(&mut worker, &s, seq, &toks, t0);
    }
    assert_eq!(worker.scheduler.request(vpre_h).unwrap().phase, RequestPhase::Prefill);
    assert_eq!(worker.scheduler.request(dord_h).unwrap().phase, RequestPhase::Decode);
    assert_eq!(worker.scheduler.free_page_count(), 0, "KV pool must be 100% full (0 free pages)");

    // Debt clears at t1: refresh_qos_gates unlocks VIP scope (sampling_allowed == true) while
    // holding V_dec 1 step for V_pre via hold_for_sibling_prefill. Under 0 free pages,
    // refill_reservations + preempt_newest MUST preempt non-VIP D_ord (never debt-free VIP V_dec)
    // to fund V_dec's mandatory decode_horizon reservation, and once D_ord's cleanup Snapshot drains,
    // V_pre runs its terminal prefill while V_dec holds >=1 reserved page and stays un-preempted.
    let t1 = t0 + Duration::from_secs(1);
    let mut step = worker.plan_at(t1).unwrap().0.expect("cleanup or V_pre step");
    if step.kind == GraphKind::Snapshot {
        assert_eq!(step_lanes_prompt_tags(&worker, &step), vec![2], "preempted non-VIP D_ord cleans up");
        assert!(worker.scheduler.request(dord_h).unwrap().preempted(), "non-VIP D_ord must yield ahead of debt-free VIP V_dec");
        assert!(!worker.scheduler.request(vdec_h).unwrap().preempted(), "debt-free VIP V_dec must NEVER be preempted");
        seq += 1;
        worker.reserve_and_pack(&step, Fence(seq)).unwrap();
        complete_step_with_tokens(&mut worker, &step, seq, &[], t1);
        let _ = worker.publish_at(t1).unwrap();
        step = worker.plan_at(t1).unwrap().0.expect("V_pre terminal prefill schedules after D_ord cleanup");
    }
    assert_eq!(step.kind, GraphKind::Prefill);
    assert_eq!(step_lanes_prompt_tags(&worker, &step), vec![3]);
    let vdec_live = worker.scheduler.request(vdec_h).unwrap();
    assert!(!vdec_live.preempted(), "debt-free VIP decoder must never be preempted while held for VIP sibling prefill");
    assert!(
        vdec_live.reserved_page_count() >= 1,
        "debt-free VIP decoder must obtain/retain its decode_horizon KV reservation during 1-step sibling prefill hold, got {}",
        vdec_live.reserved_page_count()
    );
}

#[test]
fn worker_qos_w2_02_paced_default_prefill_never_suppresses_vip_grammar_or_multichunk_prefill() {
    // Subcase A: 32-tok grammar-constrained VIP Prefill alongside Default Decode + Default 32-tok Prefill.
    let fixture = Fixture::new();
    let (_tx, rx) = mpsc::channel();
    let mut w = fixture.worker(rx);
    let t0 = Instant::now();
    let mut g_def = grant(93, "flash", 4, Lane::Default);
    g_def.rolling = Some(Window { tps: 15, until: t0 + Duration::from_secs(60) });
    let (r_ddec, _gd0) = incoming_with_qos(&fixture, vec![10; 16], 16, g_def.clone(), 1, Some(t0));
    w.enqueue_at(vec![r_ddec], t0);
    assert_eq!(w.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    let mut seq = 0u64;
    drive_to_decode(&mut w, &mut seq, t0);

    // Seat Default 16-tok Prefill AND VIP 16-tok grammar-constrained Prefill during debt at t0.
    let mut g_dpre = g_def.clone();
    g_dpre.nonce = [93, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let (r_dpre, _gd1) = incoming_with_qos(&fixture, vec![11; 16], 16, g_dpre, 1, Some(t0));
    let mut g_vip = g_def.clone();
    g_vip.lane = Lane::Vip;
    g_vip.nonce = [93, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let (r_vip, _gv1) = incoming_with_qos(&fixture, vec![12; 16], 16, g_vip, 1, Some(t0));
    w.enqueue_at(vec![r_dpre, r_vip], t0);
    assert_eq!(w.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    let dpre_h = active_handle_for_prompt(&w, 11).unwrap();
    let vip_h = active_handle_for_prompt(&w, 12).unwrap();
    w.scheduler.set_grammar_constrained(vip_h, true).unwrap();
    for _ in 0..4 {
        if w.scheduler.request(dpre_h).unwrap().phase == RequestPhase::Prefill
            && w.scheduler.request(vip_h).unwrap().phase == RequestPhase::Prefill
        {
            break;
        }
        let s = w.plan_at(t0).unwrap().0.expect("Init during debt");
        assert_eq!(s.kind, GraphKind::Init);
        seq += 1;
        w.reserve_and_pack(&s, Fence(seq)).unwrap();
        complete_step_with_tokens(&mut w, &s, seq, &[], t0);
    }
    let t1 = t0 + Duration::from_secs(1);
    let step = w.plan_at(t1).unwrap().0.expect("VIP grammar Prefill must schedule");
    assert_eq!(
        step_lanes_prompt_tags(&w, &step),
        vec![12],
        "Default Prefill must never suppress grammar-constrained VIP Prefill in the same paced scope"
    );

    // Subcase B: VIP 100-tok Prefill (where 64-tok chunk < 100 means has_non_sampling_prefill_work == true)
    // alongside Default Decode + Default 16-tok Prefill with prefill_catalog = [64, 128].
    let mut fixture_b = Fixture::new();
    fixture_b.config.limits.pages = 32;
    fixture_b.config.limits.prefill_chunk_size = 128;
    let (_tx_b, rx_b) = mpsc::channel();
    let mut wb = fixture_b.worker(rx_b);
    wb.scheduler.prefill_graphs(&[64, 128]).unwrap();
    let tb0 = Instant::now();
    let mut g_def_b = grant(94, "flash", 4, Lane::Default);
    g_def_b.rolling = Some(Window { tps: 15, until: tb0 + Duration::from_secs(60) });
    let (r_ddec_b, _gdb0) = incoming_with_qos(&fixture_b, vec![20; 16], 16, g_def_b.clone(), 1, Some(tb0));
    wb.enqueue_at(vec![r_ddec_b], tb0);
    assert_eq!(wb.admit_at(tb0).unwrap(), ControlFlow::Continue(true));
    let mut seq_b = 0u64;
    drive_to_decode(&mut wb, &mut seq_b, tb0);

    let mut g_dpre_b = g_def_b.clone();
    g_dpre_b.nonce = [94, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let (r_dpre_b, _gdb1) = incoming_with_qos(&fixture_b, vec![21; 16], 16, g_dpre_b, 1, Some(tb0));
    let mut g_vip_b = g_def_b.clone();
    g_vip_b.lane = Lane::Vip;
    g_vip_b.nonce = [94, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let (r_vip_b, _gvb1) = incoming_with_qos(&fixture_b, vec![22; 100], 16, g_vip_b, 1, Some(tb0));
    wb.enqueue_at(vec![r_dpre_b, r_vip_b], tb0);
    assert_eq!(wb.admit_at(tb0).unwrap(), ControlFlow::Continue(true));
    let dpre_bh = active_handle_for_prompt(&wb, 21).unwrap();
    let vip_bh = active_handle_for_prompt(&wb, 22).unwrap();
    for _ in 0..4 {
        if wb.scheduler.request(dpre_bh).unwrap().phase == RequestPhase::Prefill
            && wb.scheduler.request(vip_bh).unwrap().phase == RequestPhase::Prefill
        {
            break;
        }
        let s = wb.plan_at(tb0).unwrap().0.expect("Init during debt");
        if s.kind == GraphKind::Init {
            seq_b += 1;
            wb.reserve_and_pack(&s, Fence(seq_b)).unwrap();
            complete_step_with_tokens(&mut wb, &s, seq_b, &[], tb0);
        } else {
            break;
        }
    }
    let tb1 = tb0 + Duration::from_secs(1);
    let step_b = wb.plan_at(tb1).unwrap().0.expect("VIP 100-tok Prefill must schedule ahead of Default");
    assert_eq!(
        step_lanes_prompt_tags(&wb, &step_b),
        vec![22],
        "Default Prefill must never suppress VIP 100-tok Prefill in the same paced scope"
    );
}

#[test]
fn worker_qos_w2_03_admitted_batch_prefill_joins_default_cobatch_as_ordinary_work() {
    let mut fixture = Fixture::new();
    fixture.config.speculative_widths = vec![1, 4];
    fixture.config.speculative_fixed_width = Some(4);
    let (_tx, rx) = mpsc::channel();
    let mut worker = fixture.worker(rx);
    worker.scheduler.enable_speculation(&[1, 4]).unwrap();
    let mut graphs = crate::model::testing::manifest(&fixture.config).graphs;
    for g in &mut graphs {
        g.estimated_duration_ns = match g.kind {
            GraphKind::Prefill => 30_000_000,
            GraphKind::Decode => 15_000_000,
            GraphKind::Speculative => 20_000_000,
            _ => 5_000_000,
        };
    }
    worker.scheduler.measured_graph_durations(&graphs).unwrap();
    let t0 = Instant::now();
    let mut g_def = grant(95, "flash", 4, Lane::Default);
    g_def.rolling = Some(Window { tps: 15, until: t0 + Duration::from_secs(60) });
    let (r_def, _gd) = incoming_with_qos(&fixture, vec![40; 16], 32, g_def.clone(), 0, Some(t0));
    worker.enqueue_at(vec![r_def], t0);
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    let mut seq = 0u64;
    drive_to_decode(&mut worker, &mut seq, t0);

    // Seat an admitted Batch sibling (batch_wait_s = 0) in the same paced scope.
    let mut g_batch = g_def.clone();
    g_batch.lane = Lane::Batch;
    g_batch.batch_wait = Duration::ZERO;
    g_batch.nonce = [95; 16];
    let (r_batch, _gb) = incoming_with_qos(&fixture, vec![41; 16], 32, g_batch, 0, Some(t0));
    worker.enqueue_at(vec![r_batch], t0);
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    let batch_h = active_handle_for_prompt(&worker, 41).unwrap();
    let init_s = worker.plan_at(t0).unwrap().0.expect("Batch Init during debt");
    assert_eq!(init_s.kind, GraphKind::Init);
    seq += 1;
    worker.reserve_and_pack(&init_s, Fence(seq)).unwrap();
    complete_step_with_tokens(&mut worker, &init_s, seq, &[], t0);
    assert_eq!(worker.scheduler.request(batch_h).unwrap().phase, RequestPhase::Prefill);

    // Debt clears: admitted Batch Prefill must run ahead of Default speculative Decode (same ordinary tier).
    let t1 = t0 + Duration::from_secs(1);
    let step = worker.plan_at(t1).unwrap().0.expect("admitted Batch Prefill must run");
    assert_eq!(step.kind, GraphKind::Prefill);
    assert_eq!(step_lanes_prompt_tags(&worker, &step), vec![41]);
}

#[test]
fn worker_qos_w2_04_awaiting_terminal_prefill_evaluates_terminal_catalog_assuming_sampling_allowed() {
    let mut fixture = Fixture::new();
    fixture.config.limits.pages = 32;
    fixture.config.limits.prefill_chunk_size = 128;
    let mut terminal_contract = fixture
        .config
        .contract
        .graphs
        .iter()
        .find(|g| g.kind == crate::model::contract::GraphOperation::Prefill && g.graph.starts_with("Prefill-1-"))
        .cloned()
        .expect("prefill batch-1 contract graph");
    terminal_contract.kind = crate::model::contract::GraphOperation::TerminalPrefill;
    terminal_contract.graph = "TerminalPrefill-1-64".into();
    fixture.config.contract.graphs.push(terminal_contract);

    let (_tx, rx) = mpsc::channel();
    let mut worker = fixture.worker(rx);
    worker.scheduler.prefill_graphs(&[64, 128]).unwrap();
    worker.scheduler.terminal_prefill_graphs(&[64]).unwrap();
    // Register cost ONLY on (Prefill, 128) — NOT on (TerminalPrefill, 64).
    let mut graphs = crate::model::testing::manifest(&fixture.config).graphs;
    graphs.retain(|g| !(g.kind == GraphKind::TerminalPrefill && g.token_capacity == 64));
    for g in &mut graphs {
        g.estimated_duration_ns = 1_000_000;
    }
    worker.scheduler.measured_graph_durations(&graphs).unwrap();

    let t0 = Instant::now();
    let (r, _gr) = incoming_with_qos(&fixture, vec![50; 32], 8, grant(96, "flash", 4, Lane::Default), 0, Some(t0));
    worker.enqueue_at(vec![r], t0);
    assert_eq!(worker.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    let h = active_handle_for_prompt(&worker, 50).unwrap();
    let init = worker.plan_at(t0).unwrap().0.expect("Init");
    assert_eq!(init.kind, GraphKind::Init);
    worker.reserve_and_pack(&init, Fence(1)).unwrap();
    complete_step_with_tokens(&mut worker, &init, 1, &[], t0);
    assert_eq!(worker.scheduler.request(h).unwrap().phase, RequestPhase::Prefill);

    // Even while sampling_allowed == false (debt-gated before refresh_qos_gates flips it to true),
    // awaiting_terminal_prefill_sample must evaluate terminal_only assuming sampling_allowed == true
    // and return false when (TerminalPrefill, 64) has no cost entry.
    worker.scheduler.set_service_gate(h, false, false).unwrap();
    assert!(
        !worker.scheduler.awaiting_terminal_prefill_sample(h).unwrap(),
        "awaiting_terminal_prefill_sample must evaluate terminal_only assuming sampling_allowed == true"
    );
}
