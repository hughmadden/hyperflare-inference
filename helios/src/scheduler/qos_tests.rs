/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Scheduler service-gate, sampling-in-flight, VIP cohort preference, and preemption tests.

use super::*;
use crate::execution::{
    ExecutionTiming, GraphDescriptor, PrefixAllocation, SamplingMode, TokenVector,
};

const MS: u64 = 1_000_000;

impl LiveRequest {
    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn reserved_page_count(&self) -> usize {
        self.reserved_pages.len()
    }
}

fn timing_ns(ns: u64) -> ExecutionTiming {
    let mut gpu_ns = [None; 16];
    gpu_ns[0] = Some(ns.max(1));
    ExecutionTiming {
        gpu_ns,
        ..Default::default()
    }
}

fn timing_ms(ms: u64) -> ExecutionTiming {
    timing_ns(ms * MS)
}

fn graph(
    kind: GraphKind,
    batch: usize,
    tokens: usize,
    prefill: usize,
    packed: usize,
    drafts: usize,
    ms: u64,
) -> GraphDescriptor {
    GraphDescriptor {
        name: format!("{kind:?}-{batch}-{tokens}-{prefill}-{packed}-{drafts}"),
        kind,
        sampling_mode: SamplingMode::General,
        handle: 1,
        batch_capacity: batch,
        token_capacity: tokens,
        prefill_capacity: prefill,
        packed_token_capacity: packed,
        draft_tokens: drafts,
        confidence_width: 0,
        estimated_duration_ns: ms * MS,
        input_bindings: vec![],
        output_bindings: vec![],
        tuned_bindings: vec![],
        grammar_delivery: false,
    }
}

fn base_scheduler(
    max_active: usize,
    chunk: usize,
    pages: u32,
    snapshots: u32,
    speculative_allocations: Vec<(usize, usize, usize, usize, PrefixAllocation)>,
) -> RequestScheduler {
    RequestScheduler::new(
        [9u8; 32],
        SchedulerLimits {
            max_active,
            request_slots: max_active.next_power_of_two(),
            max_sequence_tokens: 4096,
            prefill_chunk_size: chunk,
            pages,
            snapshots,
        },
        SchedulerCapabilities {
            completion_token_capacity: 8,
            vocabulary: 32_000,
            page_tokens: 64,
            vision: crate::model::VisionCapabilities::disabled(),
            draft_pages_per_request: 0,
            completion_inputs: vec![],
            async_grammar_graphs: vec![],
            speculative_allocations,
            state_rows_per_request: None,
            core_parameters: vec![],
        },
    )
    .unwrap()
}

fn prompt_spec(seed: u32, len: usize, max_new_tokens: u32) -> RequestSpec {
    RequestSpec {
        prompt: (0..len).map(|i| seed * 100_000 + i as u32 + 1).collect(),
        message_boundaries: vec![],
        conditioning: vec![],
        max_new_tokens,
        grammar_constrained: false,
        prompt_logprobs: false,
        prefill_only: false,
        growable_output: false,
        preserve_message_anchor: false,
        cache_write_policy: PrefixCacheWritePolicy::Default,
    }
}

fn growable_spec(seed: u32, len: usize, max_new_tokens: u32) -> RequestSpec {
    RequestSpec {
        growable_output: true,
        ..prompt_spec(seed, len, max_new_tokens)
    }
}

fn standard_graphs(
    max_batch: usize,
    prefill_caps: &[usize],
    terminal_caps: &[usize],
) -> Vec<GraphDescriptor> {
    let mut graphs = Vec::new();
    for batch in [1usize, 2, 4, 8].into_iter().filter(|&b| b <= max_batch) {
        graphs.push(graph(GraphKind::Init, batch, 1, 0, 0, 0, 1));
        graphs.push(graph(GraphKind::Restore, batch, 1, 0, 0, 0, 1));
        graphs.push(graph(GraphKind::Snapshot, batch, 1, 0, 0, 0, 1));
        graphs.push(graph(GraphKind::Resume, batch, 1, 0, 0, 0, 4 + batch as u64));
        graphs.push(graph(GraphKind::Decode, batch, 1, 0, 0, 0, 4 + batch as u64));
    }
    for &cap in prefill_caps {
        graphs.push(graph(GraphKind::Prefill, 1, cap, 0, 0, 0, 2 + cap as u64 / 64));
    }
    for &cap in terminal_caps {
        graphs.push(graph(
            GraphKind::TerminalPrefill,
            1,
            cap,
            0,
            0,
            0,
            3 + cap as u64 / 64,
        ));
    }
    graphs
}

fn make_records(
    scheduler: &RequestScheduler,
    step: &ScheduledStep,
    fence: Fence,
    token_base: i32,
) -> Vec<CompletionRecord> {
    let mut records = vec![CompletionRecord::default(); scheduler.limits.request_capacity()];
    for (row, lane) in step.lanes.iter().enumerate() {
        let req = scheduler.request(lane.request).unwrap();
        let kind = step.lane_kind(row);
        if matches!(
            kind,
            GraphKind::Init | GraphKind::Restore | GraphKind::Snapshot | GraphKind::Vision
        ) {
            records[lane.request.slot as usize] = CompletionRecord {
                generation: lane.request.generation as i64,
                submission_sequence: fence.0 as i64,
                status: 1,
                consumed_tokens: req.consumed_tokens as i64,
                generated_tokens: req.generated_tokens as i64,
                token_id: -1,
                ..Default::default()
            };
        } else if kind == GraphKind::Speculative {
            let emitted = 1i64;
            let next_generated = req.generated_tokens as i64 + emitted;
            let next_consumed = req.consumed_tokens as i64 + emitted;
            let status = if next_generated >= req.max_new_tokens as i64 { 2 } else { 1 };
            let mut tokens = vec![-1i64; 8];
            tokens[0] = i64::from(token_base + row as i32);
            records[lane.request.slot as usize] = CompletionRecord {
                generation: lane.request.generation as i64,
                submission_sequence: fence.0 as i64,
                status,
                consumed_tokens: next_consumed,
                generated_tokens: next_generated,
                token_id: tokens[0],
                vector: Some(TokenVector {
                    verification_width: step.token_capacity as i64,
                    offered_drafts: lane.tokens.saturating_sub(1) as i64,
                    accepted_drafts: 0,
                    emitted_count: emitted,
                    tokens,
                    ..TokenVector::default()
                }),
                ..Default::default()
            };
        } else {
            let next_consumed = lane.start_position + lane.tokens as u64;
            let samples = RequestScheduler::lane_samples(kind, req, lane.start_position, lane.tokens);
            let next_generated = req.generated_tokens as i64 + i64::from(samples);
            let status = if samples && next_generated >= req.max_new_tokens as i64 {
                2
            } else {
                1
            };
            records[lane.request.slot as usize] = CompletionRecord {
                generation: lane.request.generation as i64,
                submission_sequence: fence.0 as i64,
                status,
                consumed_tokens: next_consumed as i64,
                generated_tokens: next_generated,
                token_id: if samples { i64::from(token_base + row as i32) } else { -1 },
                ..Default::default()
            };
        }
    }
    records
}

fn step_timing(kind: GraphKind) -> ExecutionTiming {
    match kind {
        GraphKind::Init | GraphKind::Restore | GraphKind::Snapshot | GraphKind::Vision => {
            timing_ms(1)
        }
        _ => timing_ms(5),
    }
}

fn run_step(
    scheduler: &mut RequestScheduler,
    fence: &mut u64,
    token_base: i32,
) -> (ScheduledPlan, Vec<GeneratedToken>) {
    let plan = scheduler.plan().expect("expected a schedulable plan");
    *fence += 1;
    let f = Fence(*fence);
    scheduler.commit(&plan, f).unwrap();
    let records = make_records(scheduler, &plan, f, token_base);
    let generated = scheduler
        .complete(f, &records, step_timing(plan.kind))
        .unwrap();
    for g in &generated {
        if scheduler.request(g.request).is_ok() {
            let _ = scheduler.published_output(g.request, f);
        }
    }
    (plan, generated)
}

/// Executes one planned step while advancing the scheduler clock and observing the
/// step's configured duration, matching production runtime completion timing.
fn run_step_timed(
    scheduler: &mut RequestScheduler,
    fence: &mut u64,
    token_base: i32,
) -> (ScheduledPlan, Vec<GeneratedToken>) {
    let plan = scheduler.plan().expect("expected a schedulable plan");
    *fence += 1;
    let f = Fence(*fence);
    let duration_ns = plan.estimated_duration_ns.max(MS);
    scheduler.commit(&plan, f).unwrap();
    let next_now = scheduler.now_ns.saturating_add(duration_ns);
    scheduler.advance_to(next_now).unwrap();
    let records = make_records(scheduler, &plan, f, token_base);
    let generated = scheduler
        .complete(f, &records, timing_ns(duration_ns))
        .unwrap();
    for g in &generated {
        if scheduler.request(g.request).is_ok() {
            let _ = scheduler.published_output(g.request, f);
        }
    }
    (plan, generated)
}

/// Completes a prompt-end boundary Snapshot (non-sampling) and asserts transition to Decode.
fn complete_prompt_boundary_snapshot(
    scheduler: &mut RequestScheduler,
    handle: RequestHandle,
    fence: &mut u64,
) {
    assert_eq!(
        scheduler.request(handle).unwrap().phase,
        RequestPhase::Snapshot,
        "handle {handle:?} must be waiting for its prompt boundary Snapshot"
    );
    let before_prompt_cps = scheduler.stats().prompt_checkpoints;
    let snap = scheduler.plan().expect("expected prompt boundary Snapshot");
    assert_eq!(
        snap.kind,
        GraphKind::Snapshot,
        "expected Snapshot for {handle:?}, got {:?} on lanes {:?}",
        snap.kind,
        snap.lanes
    );
    assert!(snap.lanes.iter().any(|l| l.request == handle));
    *fence += 1;
    let f = Fence(*fence);
    scheduler.commit(&snap, f).unwrap();
    assert!(!scheduler.sampling_in_flight(handle).unwrap());
    let records = make_records(scheduler, &snap, f, -1);
    assert!(scheduler.complete(f, &records, timing_ms(1)).unwrap().is_empty());
    assert_eq!(
        scheduler.stats().prompt_checkpoints,
        before_prompt_cps + snap.lanes.len() as u64
    );
    assert_eq!(scheduler.request(handle).unwrap().phase, RequestPhase::Decode);
}

#[test]
fn service_gate_defaults_and_slot_reuse_are_generation_scoped() {
    let mut s = base_scheduler(2, 256, 64, 16, vec![]);
    s.prefill_graphs(&[256]).unwrap();
    s.measured_graph_durations(&standard_graphs(2, &[256], &[])).unwrap();

    let h1 = s.admit(prompt_spec(1, 128, 4)).unwrap();
    assert!(!s.sampling_in_flight(h1).unwrap());

    // Advance h1 through Init, final Prefill, and prompt boundary Snapshot into Decode using
    // defaults (vip=false, sampling_allowed=true).
    let mut fence = 0u64;
    let (init_plan, _) = run_step(&mut s, &mut fence, 10);
    assert_eq!(init_plan.kind, GraphKind::Init);
    let (prefill_plan, generated) = run_step(&mut s, &mut fence, 20);
    assert_eq!(prefill_plan.kind, GraphKind::Prefill);
    assert_eq!(generated.len(), 1);
    complete_prompt_boundary_snapshot(&mut s, h1, &mut fence);

    // Block sampling on h1 and verify an already-planned Decode cannot commit.
    let decode_plan = s.plan().unwrap();
    assert_eq!(decode_plan.kind, GraphKind::Decode);
    s.set_service_gate(h1, true, false).unwrap();
    assert!(s.commit(&decode_plan, Fence(fence + 1)).is_err());
    assert_eq!(s.submitted(), Fence(fence));
    assert!(s.plan().is_none());

    // Cancel h1 and admit h2 into the reused physical slot (generation + 1).
    s.cancel(h1).unwrap();
    let h2 = s.admit(prompt_spec(2, 128, 4)).unwrap();
    assert_eq!(h2.slot, h1.slot);
    assert!(h2.generation > h1.generation);

    // Stale handle h1 must fail both gate configuration and flight queries.
    assert!(s.set_service_gate(h1, false, true).is_err());
    assert!(s.sampling_in_flight(h1).is_err());

    // Reused slot starts with fresh defaults: h2 runs Init and sampling Prefill without extra setup.
    let (init2, _) = run_step(&mut s, &mut fence, 30);
    assert_eq!(init2.kind, GraphKind::Init);
    let prefill2 = s.plan().unwrap();
    assert_eq!(prefill2.kind, GraphKind::Prefill);
    // No-op set_service_gate with identical defaults preserves plan validity.
    s.set_service_gate(h2, false, true).unwrap();
    fence += 1;
    s.commit(&prefill2, Fence(fence)).unwrap();
    assert!(s.sampling_in_flight(h2).unwrap());
    assert!(s.sampling_in_flight(h1).is_err());
    let records = make_records(&s, &prefill2, Fence(fence), 40);
    s.complete(Fence(fence), &records, timing_ms(5)).unwrap();
    assert!(!s.sampling_in_flight(h2).unwrap());
    assert_eq!(s.request(h2).unwrap().phase, RequestPhase::Snapshot);
}

#[test]
fn partial_prefill_advances_while_final_sampling_chunk_blocks_and_unblocks() {
    // Configure both Prefill [256, 512, 1024] and TerminalPrefill [512, 1024] (window = 256).
    let mut s = base_scheduler(2, 1024, 128, 16, vec![]);
    s.prefill_graphs(&[256, 512, 1024]).unwrap();
    s.terminal_prefill_graphs(&[512, 1024]).unwrap();
    s.measured_graph_durations(&standard_graphs(2, &[256, 512, 1024], &[512, 1024]))
        .unwrap();

    // Prompt length 1024 fits in one 1024-token TerminalPrefill, which samples; while gated
    // off, the scheduler must advance non-sampling chunks instead and hold the final chunk.
    let h = s.admit(prompt_spec(1, 1024, 4)).unwrap();
    s.set_service_gate(h, false, false).unwrap();

    let mut fence = 0u64;
    let init = s.plan().unwrap();
    assert_eq!(init.kind, GraphKind::Init);
    fence += 1;
    s.commit(&init, Fence(fence)).unwrap();
    assert!(!s.sampling_in_flight(h).unwrap());
    let records = make_records(&s, &init, Fence(fence), 1);
    s.complete(Fence(fence), &records, timing_ms(1)).unwrap();

    // Non-sampling prefill chunks advance until only a sampling chunk remains.
    let mut prefill_steps = 0usize;
    while let Some(plan) = s.plan() {
        assert!(plan.kind.is_prefill());
        let lane = &plan.lanes[0];
        assert!(
            (lane.start_position + lane.tokens as u64) < 1024,
            "gated prefill must never reach prompt_tokens"
        );
        fence += 1;
        s.commit(&plan, Fence(fence)).unwrap();
        assert!(!s.sampling_in_flight(h).unwrap());
        let records = make_records(&s, &plan, Fence(fence), 10);
        let generated = s.complete(Fence(fence), &records, timing_ms(5)).unwrap();
        assert!(generated.is_empty());
        prefill_steps += 1;
        assert!(prefill_steps <= 4);
    }
    assert!(prefill_steps >= 1);
    let consumed = s.request(h).unwrap().consumed_tokens;
    assert!(consumed > 0 && consumed < 1024);
    assert_eq!(s.request(h).unwrap().phase, RequestPhase::Prefill);
    assert!(s.plan().is_none());

    // Unblocking permits the final sampling TerminalPrefill and tracks sampling_in_flight.
    s.set_service_gate(h, false, true).unwrap();
    let final_plan = s.plan().unwrap();
    assert_eq!(final_plan.kind, GraphKind::TerminalPrefill);
    assert_eq!(
        final_plan.lanes[0].start_position + final_plan.lanes[0].tokens as u64,
        1024
    );
    fence += 1;
    s.commit(&final_plan, Fence(fence)).unwrap();
    assert!(s.sampling_in_flight(h).unwrap());
    // Re-gating while final TerminalPrefill is in flight keeps sampling_in_flight true until
    // completion, then still permits the non-sampling prompt boundary Snapshot while blocking Decode.
    s.set_service_gate(h, false, false).unwrap();
    assert!(s.sampling_in_flight(h).unwrap());
    let records = make_records(&s, &final_plan, Fence(fence), 99);
    let generated = s.complete(Fence(fence), &records, timing_ms(6)).unwrap();
    assert_eq!(generated.len(), 1);
    assert!(!s.sampling_in_flight(h).unwrap());
    assert!(!s.request(h).unwrap().deferred_prefill());

    // Prompt boundary Snapshot is non-sampling and advances even while sampling_allowed == false.
    complete_prompt_boundary_snapshot(&mut s, h, &mut fence);
    // Decode is blocked while sampling_allowed remains false, and resumes once unblocked.
    assert!(s.plan().is_none());
    s.set_service_gate(h, false, true).unwrap();
    let dec = s.plan().unwrap();
    assert_eq!(dec.kind, GraphKind::Decode);
    assert_eq!(dec.lanes[0].request, h);
}

#[test]
fn interior_terminal_prefill_cut_and_boundary_snapshot_advance_while_gated() {
    let mut s = base_scheduler(2, 1024, 128, 16, vec![]);
    s.prefill_graphs(&[256, 512, 1024]).unwrap();
    s.terminal_prefill_graphs(&[512, 1024]).unwrap();
    s.measured_graph_durations(&standard_graphs(2, &[256, 512, 1024], &[512, 1024]))
        .unwrap();

    // 1024-token prompt with an interior anchor boundary at 512.
    let mut req = prompt_spec(2, 1024, 4);
    req.message_boundaries = vec![512];
    req.preserve_message_anchor = true;
    let h = s.admit(req).unwrap();
    s.set_service_gate(h, false, false).unwrap();

    let mut fence = 0u64;
    let (init, _) = run_step(&mut s, &mut fence, 1);
    assert_eq!(init.kind, GraphKind::Init);

    // Interior TerminalPrefill at cut 512 does not sample and must proceed while gated.
    let cut_plan = s.plan().unwrap();
    assert_eq!(cut_plan.kind, GraphKind::TerminalPrefill);
    assert_eq!(cut_plan.lanes[0].tokens, 512);
    fence += 1;
    s.commit(&cut_plan, Fence(fence)).unwrap();
    assert!(!s.sampling_in_flight(h).unwrap());
    let records = make_records(&s, &cut_plan, Fence(fence), 2);
    assert!(s.complete(Fence(fence), &records, timing_ms(5)).unwrap().is_empty());

    // Boundary Snapshot at 512 is non-sampling and must proceed while gated.
    assert_eq!(s.request(h).unwrap().phase, RequestPhase::Snapshot);
    let snap_plan = s.plan().unwrap();
    assert_eq!(snap_plan.kind, GraphKind::Snapshot);
    fence += 1;
    s.commit(&snap_plan, Fence(fence)).unwrap();
    assert!(!s.sampling_in_flight(h).unwrap());
    let records = make_records(&s, &snap_plan, Fence(fence), 3);
    s.complete(Fence(fence), &records, timing_ms(1)).unwrap();
    assert_eq!(s.stats().message_checkpoints, 1);

    // Remaining 512 tokens can take one non-sampling 256 chunk, then block before sampling 1024.
    let chunk = s.plan().unwrap();
    assert_eq!(chunk.kind, GraphKind::Prefill);
    assert_eq!(chunk.lanes[0].start_position, 512);
    assert_eq!(chunk.lanes[0].tokens, 256);
    fence += 1;
    s.commit(&chunk, Fence(fence)).unwrap();
    assert!(!s.sampling_in_flight(h).unwrap());
    let records = make_records(&s, &chunk, Fence(fence), 4);
    s.complete(Fence(fence), &records, timing_ms(3)).unwrap();
    assert_eq!(s.request(h).unwrap().consumed_tokens, 768);
    assert!(s.plan().is_none());

    // Unblocking runs the final 256-token sampling chunk.
    s.set_service_gate(h, false, true).unwrap();
    let tail = s.plan().unwrap();
    assert_eq!(tail.lanes[0].start_position, 768);
    assert_eq!(tail.lanes[0].tokens, 256);
    fence += 1;
    s.commit(&tail, Fence(fence)).unwrap();
    assert!(s.sampling_in_flight(h).unwrap());
    let records = make_records(&s, &tail, Fence(fence), 5);
    assert_eq!(s.complete(Fence(fence), &records, timing_ms(3)).unwrap().len(), 1);
}

#[test]
fn preloaded_cache_hit_restore_advances_while_resume_blocks_and_terminal_snapshot_drains() {
    let mut s = base_scheduler(2, 256, 64, 16, vec![]);
    s.prefill_graphs(&[256]).unwrap();
    s.measured_graph_durations(&standard_graphs(2, &[256], &[])).unwrap();

    // Seed GPU prefix cache with a prompt checkpoint at token 128.
    let mut seed_req = prompt_spec(5, 128, 1);
    seed_req.message_boundaries = vec![128];
    let h1 = s.admit(seed_req).unwrap();
    let mut fence = 0u64;
    let (p1, _) = run_step(&mut s, &mut fence, 10);
    assert_eq!(p1.kind, GraphKind::Init);
    let (p2, gen1) = run_step(&mut s, &mut fence, 11);
    assert_eq!(p2.kind, GraphKind::Prefill);
    assert_eq!(gen1.len(), 1);
    while s.request(h1).unwrap().phase != RequestPhase::Finishing {
        let (snap, _) = run_step(&mut s, &mut fence, 12);
        assert_eq!(snap.kind, GraphKind::Snapshot);
    }
    let cp_prompt = s.finish(h1).unwrap().expect("prompt checkpoint published");

    // Case A: Short preloaded cache hit (max_new_tokens = 2, 10ms productive decode -> 0.5ms
    // budget < 1ms Snapshot cost) skips terminal Snapshot via checkpoint_skip_work_budget and
    // transitions directly to Finishing while preserving the reused prefix checkpoint.
    let h2 = s.admit(prompt_spec(5, 128, 2)).unwrap();
    assert_eq!(s.request(h2).unwrap().phase, RequestPhase::Restore);
    assert_eq!(s.request(h2).unwrap().consumed_tokens, 128);
    assert_eq!(s.request(h2).unwrap().reused_prompt_tokens(), 128);
    s.set_service_gate(h2, false, false).unwrap();

    // Restore does not sample and must advance while gated.
    let restore = s.plan().unwrap();
    assert_eq!(restore.kind, GraphKind::Restore);
    fence += 1;
    s.commit(&restore, Fence(fence)).unwrap();
    assert!(!s.sampling_in_flight(h2).unwrap());
    let records = make_records(&s, &restore, Fence(fence), 20);
    s.complete(Fence(fence), &records, timing_ms(1)).unwrap();

    // After Restore, h2 enters Resume (which samples) and must block until unblocked.
    assert_eq!(s.request(h2).unwrap().phase, RequestPhase::Resume);
    assert!(s.plan().is_none());

    // Unblock h2: Resume runs, reports sampling_in_flight, and produces token 1.
    s.set_service_gate(h2, false, true).unwrap();
    let resume = s.plan().unwrap();
    assert_eq!(resume.kind, GraphKind::Resume);
    fence += 1;
    s.commit(&resume, Fence(fence)).unwrap();
    assert!(s.sampling_in_flight(h2).unwrap());
    // Re-gate while Resume is in flight: flight remains reported until completion.
    s.set_service_gate(h2, false, false).unwrap();
    assert!(s.sampling_in_flight(h2).unwrap());
    let records = make_records(&s, &resume, Fence(fence), 21);
    let gen2 = s.complete(Fence(fence), &records, timing_ms(5)).unwrap();
    assert_eq!(gen2.len(), 1);
    assert!(!s.sampling_in_flight(h2).unwrap());
    assert_eq!(s.request(h2).unwrap().phase, RequestPhase::Decode);
    assert!(s.plan().is_none());

    // Unblock for the 2nd (final) token: work budget (0.5ms) < Snapshot cost (1ms) skips
    // terminal capture and lands in Finishing directly.
    let skips_before = s.stats().checkpoint_skip_work_budget;
    s.set_service_gate(h2, false, true).unwrap();
    let final_dec = s.plan().unwrap();
    assert_eq!(final_dec.kind, GraphKind::Decode);
    fence += 1;
    s.commit(&final_dec, Fence(fence)).unwrap();
    assert!(s.sampling_in_flight(h2).unwrap());
    s.set_service_gate(h2, false, false).unwrap();
    let records = make_records(&s, &final_dec, Fence(fence), 22);
    let gen3 = s.complete(Fence(fence), &records, timing_ms(5)).unwrap();
    assert_eq!(gen3.len(), 1);
    assert!(!s.sampling_in_flight(h2).unwrap());
    assert_eq!(s.stats().checkpoint_skip_work_budget, skips_before + 1);
    assert_eq!(s.request(h2).unwrap().phase, RequestPhase::Finishing);
    assert_eq!(s.finish(h2).unwrap(), Some(cp_prompt));

    // Case B: Longer preloaded cache hit (max_new_tokens = 5, 25ms productive decode -> 1.25ms
    // allowance >= 1ms Snapshot cost) allocates a terminal Snapshot, drains it while gated off,
    // publishes a deeper checkpoint at 132 tokens, and serves a subsequent cache hit from it.
    let h3 = s.admit(prompt_spec(5, 128, 5)).unwrap();
    assert_eq!(s.request(h3).unwrap().phase, RequestPhase::Restore);
    s.set_service_gate(h3, false, false).unwrap();
    let (r3, _) = run_step(&mut s, &mut fence, 30);
    assert_eq!(r3.kind, GraphKind::Restore);
    assert_eq!(s.request(h3).unwrap().phase, RequestPhase::Resume);
    assert!(s.plan().is_none());

    s.set_service_gate(h3, false, true).unwrap();
    let (res3, g3_0) = run_step(&mut s, &mut fence, 31);
    assert_eq!(res3.kind, GraphKind::Resume);
    assert_eq!(g3_0.len(), 1);
    for step_idx in 1..4 {
        let (d, g) = run_step(&mut s, &mut fence, 31 + step_idx);
        assert_eq!(d.kind, GraphKind::Decode);
        assert_eq!(g.len(), 1);
    }
    // Commit final (5th) token and re-gate before completion so terminal Snapshot runs gated.
    let last_dec = s.plan().unwrap();
    assert_eq!(last_dec.kind, GraphKind::Decode);
    fence += 1;
    s.commit(&last_dec, Fence(fence)).unwrap();
    assert!(s.sampling_in_flight(h3).unwrap());
    s.set_service_gate(h3, false, false).unwrap();
    let records = make_records(&s, &last_dec, Fence(fence), 35);
    let last_gen = s.complete(Fence(fence), &records, timing_ms(5)).unwrap();
    assert_eq!(last_gen.len(), 1);
    assert!(!s.sampling_in_flight(h3).unwrap());
    assert_eq!(s.request(h3).unwrap().consumed_tokens, 132);

    // Terminal cleanup Snapshot is non-sampling and must drain even while sampling_allowed == false.
    assert_eq!(s.request(h3).unwrap().phase, RequestPhase::Snapshot);
    let endpoints_before = s.stats().checkpoint_endpoint_captures;
    let pubs_before = s.stats().snapshot_publications;
    let term_snap = s.plan().unwrap();
    assert_eq!(term_snap.kind, GraphKind::Snapshot);
    fence += 1;
    s.commit(&term_snap, Fence(fence)).unwrap();
    assert!(!s.sampling_in_flight(h3).unwrap());
    let records = make_records(&s, &term_snap, Fence(fence), 36);
    s.complete(Fence(fence), &records, timing_ms(1)).unwrap();
    assert_eq!(s.stats().checkpoint_endpoint_captures, endpoints_before + 1);
    assert_eq!(s.request(h3).unwrap().phase, RequestPhase::Finishing);
    let h3_prefix: Vec<u32> = s.request(h3).unwrap().tokens()[..132].to_vec();
    let cp_terminal = s.finish(h3).unwrap().expect("terminal checkpoint published");
    assert_ne!(cp_terminal, cp_prompt);
    assert_eq!(s.stats().snapshot_publications, pubs_before + 1);

    // Verify a follow-up request with the 132-token history reuses the terminal checkpoint.
    let mut reuse_spec = prompt_spec(5, 128, 2);
    reuse_spec.prompt = h3_prefix;
    let h4 = s.admit(reuse_spec).unwrap();
    assert_eq!(s.request(h4).unwrap().phase, RequestPhase::Restore);
    assert_eq!(s.request(h4).unwrap().reused_prompt_tokens(), 132);
    assert_eq!(s.request(h4).unwrap().prefix(), Some(cp_terminal));
}

#[test]
fn overlapping_flights_mixed_and_packed_verifier_track_sampling_and_gate() {
    // 1. Overlapping pipelined Prefill (partial non-sampling + final sampling), prompt boundary
    // Snapshot, and two overlapping Decode flights.
    let mut s = base_scheduler(2, 512, 128, 16, vec![]);
    s.prefill_graphs(&[256, 512]).unwrap();
    s.measured_graph_durations(&standard_graphs(2, &[256, 512], &[])).unwrap();

    let h = s.admit(prompt_spec(1, 512, 6)).unwrap();
    let mut fence = 0u64;
    let (init, _) = run_step(&mut s, &mut fence, 1);
    assert_eq!(init.kind, GraphKind::Init);

    // Block sampling during chunk 1 so it picks partial 256 (non-sampling), then unblock for chunk 2.
    s.set_service_gate(h, false, false).unwrap();
    let chunk1 = s.plan().unwrap();
    assert_eq!(chunk1.kind, GraphKind::Prefill);
    assert_eq!(chunk1.lanes[0].tokens, 256);
    fence += 1;
    let f1 = Fence(fence);
    s.commit(&chunk1, f1).unwrap();
    assert!(!s.sampling_in_flight(h).unwrap());

    // While chunk 1 is still in flight, unblock and overlap final sampling chunk 2.
    s.set_service_gate(h, false, true).unwrap();
    let chunk2 = s.plan().unwrap();
    assert_eq!(chunk2.kind, GraphKind::Prefill);
    assert_eq!(chunk2.lanes[0].start_position, 256);
    assert_eq!(chunk2.lanes[0].tokens, 256);
    fence += 1;
    let f2 = Fence(fence);
    s.commit(&chunk2, f2).unwrap();
    assert!(s.sampling_in_flight(h).unwrap());

    // Completing chunk 1 leaves chunk 2's sampling flight active; completing chunk 2 clears it.
    let rec1 = make_records(&s, &chunk1, f1, 2);
    s.complete(f1, &rec1, timing_ms(4)).unwrap();
    assert!(s.sampling_in_flight(h).unwrap());
    let rec2 = make_records(&s, &chunk2, f2, 3);
    s.complete(f2, &rec2, timing_ms(4)).unwrap();
    assert!(!s.sampling_in_flight(h).unwrap());

    // Final Prefill arms a prompt boundary Snapshot before entering Decode.
    complete_prompt_boundary_snapshot(&mut s, h, &mut fence);

    // Two overlapping Decode frames: flight stays true until both complete.
    let d1 = s.plan().unwrap();
    assert_eq!(d1.kind, GraphKind::Decode);
    fence += 1;
    let df1 = Fence(fence);
    s.commit(&d1, df1).unwrap();
    assert!(s.sampling_in_flight(h).unwrap());

    let d2 = s.plan().unwrap();
    assert_eq!(d2.kind, GraphKind::Decode);
    fence += 1;
    let df2 = Fence(fence);
    s.commit(&d2, df2).unwrap();
    assert!(s.sampling_in_flight(h).unwrap());

    let drec1 = make_records(&s, &d1, df1, 4);
    s.complete(df1, &drec1, timing_ms(5)).unwrap();
    assert!(s.sampling_in_flight(h).unwrap());
    let drec2 = make_records(&s, &d2, df2, 5);
    s.complete(df2, &drec2, timing_ms(5)).unwrap();
    assert!(!s.sampling_in_flight(h).unwrap());

    // 2. Mixed graph: partial prefill lane is non-sampling while decode lane is sampling, and
    // blocking sampling on the prefill lane stops its final chunk without truncating decode.
    let mut mixed = base_scheduler(4, 256, 128, 16, vec![]);
    mixed.prefill_graphs(&[256]).unwrap();
    mixed.mixed_graphs(&[(2, 1, 256)]).unwrap();
    let mut mg = standard_graphs(4, &[256], &[]);
    // Make Mixed attractive when pairing decode + prefill.
    mg.push(graph(GraphKind::Mixed, 2, 1, 256, 0, 0, 5));
    mixed.measured_graph_durations(&mg).unwrap();

    let hd = mixed.admit(prompt_spec(10, 128, 8)).unwrap();
    let mut mfence = 0u64;
    run_step(&mut mixed, &mut mfence, 10); // Init hd
    run_step(&mut mixed, &mut mfence, 11); // Prefill hd -> prompt Snapshot
    complete_prompt_boundary_snapshot(&mut mixed, hd, &mut mfence);

    let hp = mixed.admit(prompt_spec(11, 512, 8)).unwrap();
    while mixed.request(hp).unwrap().phase == RequestPhase::Initialize {
        run_step(&mut mixed, &mut mfence, 13);
    }
    mixed.set_service_gate(hp, false, false).unwrap();

    // First 256 tokens of hp are non-sampling and can run in Mixed alongside hd.
    let mix_step = mixed.plan().unwrap();
    assert_eq!(mix_step.kind, GraphKind::Mixed);
    assert!(mix_step.mixed.as_ref().unwrap().prefill_row.is_some());
    mfence += 1;
    let mf1 = Fence(mfence);
    mixed.commit(&mix_step, mf1).unwrap();
    assert!(mixed.sampling_in_flight(hd).unwrap());
    assert!(!mixed.sampling_in_flight(hp).unwrap());
    let mrec1 = make_records(&mixed, &mix_step, mf1, 14);
    mixed.complete(mf1, &mrec1, timing_ms(5)).unwrap();
    assert_eq!(mixed.request(hp).unwrap().consumed_tokens, 256);

    // Remaining 256 tokens of hp would sample, so hp is gated off while hd continues decoding.
    let next = mixed.plan().unwrap();
    assert!(next.lanes.iter().any(|l| l.request == hd));
    assert!(next.lanes.iter().all(|l| l.request != hp));

    // 3. Packed speculative verifier tracks sampling_in_flight and respects the sampling gate.
    let mut spec_s = base_scheduler(
        2,
        256,
        128,
        16,
        vec![(2, 3, 4, 8, PrefixAllocation::Host)],
    );
    spec_s.prefill_graphs(&[256]).unwrap();
    spec_s.enable_speculation(&[1, 4]).unwrap();
    spec_s.speculative_graphs(&[(1, 1), (2, 4)]).unwrap();
    let mut sg = standard_graphs(2, &[256], &[]);
    sg.retain(|g| g.kind != GraphKind::Decode);
    sg.push(graph(GraphKind::Speculative, 1, 1, 0, 1, 0, 6));
    sg.push(graph(GraphKind::Speculative, 2, 4, 0, 8, 3, 7));
    spec_s.measured_graph_durations(&sg).unwrap();

    let hs = spec_s.admit(prompt_spec(20, 128, 10)).unwrap();
    let mut sfence = 0u64;
    run_step(&mut spec_s, &mut sfence, 1); // Init
    run_step(&mut spec_s, &mut sfence, 2); // Prefill -> prompt Snapshot
    complete_prompt_boundary_snapshot(&mut spec_s, hs, &mut sfence);

    let sp = spec_s.plan().unwrap();
    assert_eq!(sp.kind, GraphKind::Speculative);
    sfence += 1;
    let sf = Fence(sfence);
    spec_s.commit(&sp, sf).unwrap();
    assert!(spec_s.sampling_in_flight(hs).unwrap());
    let srec = make_records(&spec_s, &sp, sf, 30);
    spec_s.complete(sf, &srec, timing_ms(7)).unwrap();
    assert!(!spec_s.sampling_in_flight(hs).unwrap());

    spec_s.set_service_gate(hs, false, false).unwrap();
    assert!(spec_s.plan().is_none());
}

#[test]
fn ordinary_scope_progresses_while_unrelated_scope_is_paced_and_shared_scope_sibling_gates() {
    let mut s = base_scheduler(4, 256, 128, 16, vec![]);
    s.prefill_graphs(&[256]).unwrap();
    s.measured_graph_durations(&standard_graphs(4, &[256], &[])).unwrap();

    let paced = s.admit(prompt_spec(1, 128, 6)).unwrap();
    let mut fence = 0u64;
    run_step(&mut s, &mut fence, 1); // Init paced
    run_step(&mut s, &mut fence, 2); // Prefill paced -> prompt Snapshot
    complete_prompt_boundary_snapshot(&mut s, paced, &mut fence);
    assert_eq!(s.request(paced).unwrap().generated_tokens, 1);

    // Freeze paced scope; capture a pre-gate Decode plan to check commit rejection too.
    let stale_plan = s.plan().unwrap();
    assert_eq!(stale_plan.lanes[0].request, paced);
    s.set_service_gate(paced, false, false).unwrap();
    assert!(s.commit(&stale_plan, Fence(fence + 1)).is_err());
    assert_eq!(s.submitted(), Fence(fence));

    // Admit an unrelated healthy request and drive its complete lifecycle while paced stays blocked:
    // Init -> Prefill (token 1) -> prompt Snapshot -> Decode x3 (tokens 2..4) -> terminal Snapshot.
    let healthy = s.admit(prompt_spec(2, 128, 4)).unwrap();
    let expected_kinds = [
        GraphKind::Init,
        GraphKind::Prefill,
        GraphKind::Snapshot,
        GraphKind::Decode,
        GraphKind::Decode,
        GraphKind::Decode,
        GraphKind::Snapshot,
    ];
    let mut healthy_tokens = 0usize;
    for (step_idx, &expected_kind) in expected_kinds.iter().enumerate() {
        let (plan, generated) = run_step(&mut s, &mut fence, 50 + step_idx as i32);
        assert_eq!(plan.kind, expected_kind);
        assert!(
            plan.lanes.iter().all(|lane| lane.request == healthy),
            "paced request must not be scheduled while sampling_allowed is false"
        );
        healthy_tokens += generated.len();
    }
    assert_eq!(healthy_tokens, 4);
    assert_eq!(s.request(healthy).unwrap().phase, RequestPhase::Finishing);
    assert!(s.finish(healthy).unwrap().is_some());
    assert_eq!(s.request(paced).unwrap().generated_tokens, 1);
    assert_eq!(s.request(paced).unwrap().phase, RequestPhase::Decode);

    // Shared-scope sibling: commit paced's Decode (in flight!), admit a same-scope sibling with a
    // 512-token prompt gated off due to paced's active sampling flight, plus a fresh unrelated scope.
    s.set_service_gate(paced, false, true).unwrap();
    let paced_dec = s.plan().unwrap();
    assert_eq!(paced_dec.kind, GraphKind::Decode);
    assert_eq!(paced_dec.lanes[0].request, paced);
    fence += 1;
    let paced_fence = Fence(fence);
    s.commit(&paced_dec, paced_fence).unwrap();
    assert!(s.sampling_in_flight(paced).unwrap());

    // Sibling is gated while paced's flight is active: sibling still finishes Init and partial
    // Prefill [0..256) once the paced flight completes, then holds [256..512) until unblocked.
    let sibling = s.admit(prompt_spec(3, 512, 4)).unwrap();
    s.set_service_gate(sibling, false, false).unwrap();
    s.set_service_gate(paced, false, false).unwrap();
    assert!(s.sampling_in_flight(paced).unwrap());

    let paced_rec = make_records(&s, &paced_dec, paced_fence, 70);
    let paced_gen = s.complete(paced_fence, &paced_rec, timing_ms(5)).unwrap();
    assert_eq!(paced_gen.len(), 1);
    assert!(!s.sampling_in_flight(paced).unwrap());
    assert_eq!(s.request(paced).unwrap().generated_tokens, 2);

    // Sibling advances Init and partial Prefill while still gated, then stops at 256/512.
    let (sib_init, _) = run_step(&mut s, &mut fence, 71);
    assert_eq!(sib_init.kind, GraphKind::Init);
    assert_eq!(sib_init.lanes[0].request, sibling);
    let (sib_chunk1, sib_gen1) = run_step(&mut s, &mut fence, 72);
    assert_eq!(sib_chunk1.kind, GraphKind::Prefill);
    assert_eq!(sib_chunk1.lanes[0].request, sibling);
    assert_eq!(sib_chunk1.lanes[0].tokens, 256);
    assert!(sib_gen1.is_empty());
    assert!(s.plan().is_none());

    // Unblocking sibling allows its final sampling Prefill while paced remains gated off.
    s.set_service_gate(sibling, false, true).unwrap();
    let (sib_final, sib_gen2) = run_step(&mut s, &mut fence, 73);
    assert_eq!(sib_final.kind, GraphKind::Prefill);
    assert_eq!(sib_final.lanes[0].request, sibling);
    assert_eq!(sib_final.lanes[0].start_position, 256);
    assert_eq!(sib_gen2.len(), 1);
    complete_prompt_boundary_snapshot(&mut s, sibling, &mut fence);
    assert_eq!(s.request(paced).unwrap().generated_tokens, 2);
}

#[test]
fn resize_and_tight_snapshot_storage_never_emit_gated_sampling_or_starve_peers() {
    // Case 1: With [256, 512] and 0 free snapshots, an interior message boundary at 256 cannot
    // take a snapshot cut; gated prefill must still select non-sampling 256 and never expand to 512.
    let mut s = base_scheduler(2, 512, 64, 0, vec![]);
    s.prefill_graphs(&[256, 512]).unwrap();
    s.measured_graph_durations(&standard_graphs(2, &[256, 512], &[])).unwrap();

    let mut req = prompt_spec(1, 512, 4);
    req.message_boundaries = vec![256];
    let h = s.admit(req).unwrap();
    let mut fence = 0u64;
    run_step(&mut s, &mut fence, 1); // Init
    s.set_service_gate(h, false, false).unwrap();

    let plan = s.plan().unwrap();
    assert_eq!(plan.kind, GraphKind::Prefill);
    assert_eq!(plan.lanes[0].tokens, 256);
    fence += 1;
    s.commit(&plan, Fence(fence)).unwrap();
    assert!(!s.sampling_in_flight(h).unwrap());
    let records = make_records(&s, &plan, Fence(fence), 2);
    s.complete(Fence(fence), &records, timing_ms(4)).unwrap();
    assert!(s.plan().is_none());

    // Case 2: With only [512] and 0 free snapshots, an interior boundary at 256 disappears on
    // quote; gated h1 must not shadow healthy peer h2 with a phantom estimated cut.
    let mut s2 = base_scheduler(2, 512, 64, 0, vec![]);
    s2.prefill_graphs(&[512]).unwrap();
    s2.measured_graph_durations(&standard_graphs(2, &[512], &[])).unwrap();

    let mut r1 = prompt_spec(1, 512, 4);
    r1.message_boundaries = vec![256];
    let h1 = s2.admit(r1).unwrap();
    let h2 = s2.admit(prompt_spec(2, 128, 4)).unwrap();
    let mut f2 = 0u64;
    run_step(&mut s2, &mut f2, 10); // Batched Init for h1 and h2
    s2.set_service_gate(h1, false, false).unwrap();

    let plan2 = s2.plan().unwrap();
    assert_eq!(plan2.lanes.len(), 1);
    assert_eq!(plan2.lanes[0].request, h2);
}

#[test]
fn vip_preferred_in_decode_packed_prefill_mixed_and_preserves_backfill() {
    // 1. Decode batch=2 with 2 older normals + 1 newer VIP: VIP + 1 normal backfill win.
    let mut s = base_scheduler(4, 256, 128, 16, vec![]);
    s.prefill_graphs(&[256]).unwrap();
    let mut graphs = standard_graphs(4, &[256], &[]);
    graphs.retain(|g| !(g.kind == GraphKind::Decode && g.batch_capacity > 2));
    s.measured_graph_durations(&graphs).unwrap();

    let n0 = s.admit(prompt_spec(1, 128, 10)).unwrap();
    let n1 = s.admit(prompt_spec(2, 128, 10)).unwrap();
    let mut fence = 0u64;
    // Drive n0 and n1 through Init, Prefill, and prompt Snapshot into Decode, then age them.
    while s.request(n0).unwrap().phase != RequestPhase::Decode
        || s.request(n1).unwrap().phase != RequestPhase::Decode
    {
        run_step(&mut s, &mut fence, 10);
    }
    s.advance_to(200 * MS).unwrap();
    let vip = s.admit(prompt_spec(3, 128, 10)).unwrap();
    s.set_service_gate(vip, true, true).unwrap();

    // VIP Init, Prefill, and prompt boundary Snapshot all preempt aged normal Decode work.
    let vip_init = s.plan().unwrap();
    assert_eq!(vip_init.kind, GraphKind::Init);
    assert_eq!(vip_init.lanes[0].request, vip);
    run_step(&mut s, &mut fence, 20);

    let vip_prefill = s.plan().unwrap();
    assert_eq!(vip_prefill.kind, GraphKind::Prefill);
    assert_eq!(vip_prefill.lanes[0].request, vip);
    run_step(&mut s, &mut fence, 21);

    complete_prompt_boundary_snapshot(&mut s, vip, &mut fence);

    // All three are now in Decode; batch=2 must pick VIP + 1 normal backfill.
    let dec = s.plan().unwrap();
    assert_eq!(dec.kind, GraphKind::Decode);
    assert_eq!(dec.lanes.len(), 2);
    assert!(dec.lanes.iter().any(|l| l.request == vip));
    assert!(dec.lanes.iter().any(|l| l.request == n0 || l.request == n1));

    // 2. Packed prefill cohort prefers VIP and backfills remaining token budget with normal.
    let mut ps = base_scheduler(4, 256, 128, 16, vec![]);
    ps.prefill_graphs(&[256]).unwrap();
    ps.packed_prefill_graphs(&[(GraphKind::TerminalPrefill, 2, 128, 256)])
        .unwrap();
    let mut pg = standard_graphs(4, &[256], &[]);
    pg.push(graph(GraphKind::TerminalPrefill, 2, 128, 0, 256, 0, 3));
    ps.measured_graph_durations(&pg).unwrap();

    let p0 = ps.admit(prompt_spec(1, 128, 4)).unwrap();
    let p1 = ps.admit(prompt_spec(2, 128, 4)).unwrap();
    let p_vip = ps.admit(prompt_spec(3, 128, 4)).unwrap();
    ps.set_arrival(p0, 0, None).unwrap();
    ps.set_arrival(p1, 0, None).unwrap();
    ps.advance_to(100 * MS).unwrap();
    ps.set_arrival(p_vip, 100 * MS, None).unwrap();
    let mut pfence = 0u64;
    let (init_all, _) = run_step(&mut ps, &mut pfence, 1);
    assert_eq!(init_all.kind, GraphKind::Init);
    assert_eq!(init_all.lanes.len(), 3);

    ps.set_service_gate(p_vip, true, true).unwrap();
    let packed_plan = ps.plan().unwrap();
    assert_eq!(packed_plan.kind, GraphKind::TerminalPrefill);
    assert_eq!(packed_plan.batch_capacity, 2);
    assert_eq!(packed_plan.lanes.len(), 2);
    assert!(packed_plan.lanes.iter().any(|l| l.request == p_vip));
    assert!(packed_plan.lanes.iter().any(|l| l.request == p0 || l.request == p1));

    // Blocking sampling on p_vip excludes it from the final packed prefill so p0 + p1 pack cleanly.
    ps.set_service_gate(p_vip, true, false).unwrap();
    let packed_normals = ps.plan().unwrap();
    assert_eq!(packed_normals.kind, GraphKind::TerminalPrefill);
    assert_eq!(packed_normals.lanes.len(), 2);
    assert!(packed_normals.lanes.iter().all(|l| l.request != p_vip));

    // 3. Mixed(B=2) does not displace one of two VIP decoders for a normal prefill.
    let mut ms = base_scheduler(4, 256, 128, 16, vec![]);
    ms.prefill_graphs(&[256]).unwrap();
    ms.mixed_graphs(&[(2, 1, 256)]).unwrap();
    let mut mg = standard_graphs(4, &[256], &[]);
    mg.retain(|g| !(g.kind == GraphKind::Decode && g.batch_capacity > 2));
    mg.push(graph(GraphKind::Mixed, 2, 1, 256, 0, 0, 5));
    ms.measured_graph_durations(&mg).unwrap();

    let v0 = ms.admit(prompt_spec(1, 128, 10)).unwrap();
    let v1 = ms.admit(prompt_spec(2, 128, 10)).unwrap();
    ms.set_service_gate(v0, true, true).unwrap();
    ms.set_service_gate(v1, true, true).unwrap();
    let mut mfence = 0u64;
    while ms.request(v0).unwrap().phase != RequestPhase::Decode
        || ms.request(v1).unwrap().phase != RequestPhase::Decode
    {
        run_step(&mut ms, &mut mfence, 1);
    }
    let normal_p = ms.admit(prompt_spec(3, 256, 10)).unwrap();
    ms.set_service_gate(v0, false, true).unwrap();
    ms.set_service_gate(v1, false, true).unwrap();
    while ms.request(normal_p).unwrap().phase == RequestPhase::Initialize {
        run_step(&mut ms, &mut mfence, 5);
    }
    assert_eq!(ms.request(normal_p).unwrap().phase, RequestPhase::Prefill);
    ms.set_service_gate(v0, true, true).unwrap();
    ms.set_service_gate(v1, true, true).unwrap();
    ms.advance_to(500 * MS).unwrap();

    let mixed_or_decode = ms.plan().unwrap();
    assert_eq!(mixed_or_decode.lanes.len(), 2);
    assert!(mixed_or_decode.lanes.iter().any(|l| l.request == v0));
    assert!(mixed_or_decode.lanes.iter().any(|l| l.request == v1));
    assert!(mixed_or_decode.lanes.iter().all(|l| l.request != normal_p));
}

#[test]
fn page_refill_and_preemption_protect_vip_without_priority_only_kills() {
    // 1. Plenty of pages: VIP never preempts ordinary work solely for priority.
    let mut calm = base_scheduler(4, 256, 32, 16, vec![]);
    calm.prefill_graphs(&[256]).unwrap();
    calm.measured_graph_durations(&standard_graphs(4, &[256], &[])).unwrap();
    let n = calm.admit(growable_spec(1, 64, 256)).unwrap();
    let v = calm.admit(growable_spec(2, 64, 256)).unwrap();
    calm.set_service_gate(v, true, true).unwrap();
    let mut fence = 0u64;
    for i in 0..8 {
        run_step(&mut calm, &mut fence, 10 + i);
    }
    assert_eq!(calm.stats().preemptions, 0);
    assert!(!calm.request(n).unwrap().preempted());
    assert!(!calm.request(v).unwrap().preempted());

    // 2a. VIP-first page refill: slot 0 (normal) and slot 1 (VIP) both want a lookahead page
    // when a single page is freed by cancelling an unexecuted holder request; VIP takes it first.
    let mut refill_s = base_scheduler(4, 256, 5, 4, vec![]);
    refill_s.prefill_graphs(&[256]).unwrap();
    refill_s.measured_graph_durations(&standard_graphs(4, &[256], &[])).unwrap();
    let rn = refill_s.admit(growable_spec(1, 64, 256)).unwrap();
    let rv = refill_s.admit(growable_spec(2, 64, 256)).unwrap();
    let holder = refill_s.admit(prompt_spec(99, 32, 1)).unwrap();
    assert_eq!(refill_s.free_page_count(), 0);
    // Gate holder off so only rn and rv advance into Decode while holder retains the 5th page.
    refill_s.set_service_gate(holder, false, false).unwrap();
    let mut rfence = 0u64;
    let (init_r, _) = run_step(&mut refill_s, &mut rfence, 1); // Init all 3
    assert_eq!(init_r.kind, GraphKind::Init);
    assert_eq!(init_r.lanes.len(), 3);
    // Both ordinary peers complete Prefill before their batched prompt boundary Snapshot;
    // holder stays gated in Prefill while retaining the 5th page.
    let (p1, _) = run_step(&mut refill_s, &mut rfence, 2);
    assert_eq!(p1.kind, GraphKind::Prefill);
    let (p2, _) = run_step(&mut refill_s, &mut rfence, 3);
    assert_eq!(p2.kind, GraphKind::Prefill);
    assert_ne!(p1.lanes[0].request, p2.lanes[0].request);
    assert!(p1.lanes[0].request == rn || p2.lanes[0].request == rn);
    assert!(p1.lanes[0].request == rv || p2.lanes[0].request == rv);
    assert_eq!(refill_s.request(rn).unwrap().phase, RequestPhase::Snapshot);
    assert_eq!(refill_s.request(rv).unwrap().phase, RequestPhase::Snapshot);
    assert_eq!(refill_s.request(holder).unwrap().phase, RequestPhase::Prefill);
    complete_prompt_boundary_snapshot(&mut refill_s, rn, &mut rfence);
    assert_eq!(refill_s.request(rv).unwrap().phase, RequestPhase::Decode);
    assert_eq!(refill_s.free_page_count(), 0);
    refill_s.set_service_gate(rn, false, true).unwrap();
    refill_s.set_service_gate(rv, true, true).unwrap();
    let before_n = refill_s.request(rn).unwrap().reserved_pages.len();
    let before_v = refill_s.request(rv).unwrap().reserved_pages.len();
    // Cancelling holder releases its 1 page and triggers refill_reservations(): VIP (slot 1) wins it.
    refill_s.cancel(holder).unwrap();
    assert_eq!(refill_s.request(rv).unwrap().reserved_pages.len(), before_v + 1);
    assert_eq!(refill_s.request(rn).unwrap().reserved_pages.len(), before_n);

    // 2b. Tight KV pages under real decode growth: older Normal (slot 0) is preempted before newer
    // VIP (slot 1).
    let mut tight = base_scheduler(4, 256, 5, 4, vec![]);
    tight.prefill_graphs(&[256]).unwrap();
    tight.measured_graph_durations(&standard_graphs(4, &[256], &[])).unwrap();

    let n0 = tight.admit(growable_spec(1, 64, 256)).unwrap();
    let v1 = tight.admit(growable_spec(2, 64, 256)).unwrap();
    assert_eq!(tight.free_page_count(), 1);
    let mut tfence = 0u64;
    let (init_t, _) = run_step(&mut tight, &mut tfence, 1); // Init both
    assert_eq!(init_t.kind, GraphKind::Init);
    assert_eq!(init_t.lanes.len(), 2);
    tight.set_service_gate(v1, true, true).unwrap();
    let (prefill_v1, _) = run_step(&mut tight, &mut tfence, 2); // Prefill v1 -> prompt Snapshot
    assert_eq!(prefill_v1.kind, GraphKind::Prefill);
    assert_eq!(prefill_v1.lanes[0].request, v1);
    complete_prompt_boundary_snapshot(&mut tight, v1, &mut tfence);
    // Entering Decode triggers refill_reservations(), giving v1 the 1 free lookahead page.
    assert_eq!(tight.free_page_count(), 0);
    assert_eq!(tight.request(v1).unwrap().reserved_pages.len(), 2);
    assert_eq!(tight.stats().preemptions, 0);

    // Temporarily gate v1 to move n0 from Prefill through prompt Snapshot into Decode.
    tight.set_service_gate(v1, false, false).unwrap();
    let (prefill_n0, _) = run_step(&mut tight, &mut tfence, 3); // Prefill n0 -> prompt Snapshot
    assert_eq!(prefill_n0.kind, GraphKind::Prefill);
    assert_eq!(prefill_n0.lanes[0].request, n0);
    complete_prompt_boundary_snapshot(&mut tight, n0, &mut tfence);
    tight.set_service_gate(v1, true, true).unwrap();

    // Advance both decoders until KV page exhaustion triggers preemption.
    // Even though v1 has higher admission_order than n0, n0 must be the victim.
    for step in 0..80 {
        if tight.stats().preemptions > 0 {
            break;
        }
        run_step(&mut tight, &mut tfence, 100 + step);
    }
    assert_eq!(tight.stats().preemptions, 1);
    assert!(tight.request(n0).unwrap().preempted());
    assert!(!tight.request(v1).unwrap().preempted());
    assert_eq!(tight.request(v1).unwrap().phase, RequestPhase::Decode);

    // 3. When a VIP is starved and an ordinary request was preempted into Snapshot, plan() must
    // schedule the preempted normal's Snapshot even while another VIP is eligible for Decode.
    let mut starve = base_scheduler(4, 256, 7, 4, vec![]);
    starve.prefill_graphs(&[256]).unwrap();
    starve.measured_graph_durations(&standard_graphs(4, &[256], &[])).unwrap();

    let sn = starve.admit(growable_spec(1, 64, 256)).unwrap();
    let sv1 = starve.admit(growable_spec(2, 64, 256)).unwrap();
    let sv2 = starve.admit(growable_spec(3, 64, 256)).unwrap();
    assert_eq!(starve.free_page_count(), 1);
    let mut sfence = 0u64;
    let (init_s, _) = run_step(&mut starve, &mut sfence, 1); // Init all 3
    assert_eq!(init_s.kind, GraphKind::Init);
    assert_eq!(init_s.lanes.len(), 3);
    // Give sv2 VIP first so sv2 enters Decode first and receives the 1 extra lookahead page.
    starve.set_service_gate(sv2, true, true).unwrap();
    let (prefill_sv2, _) = run_step(&mut starve, &mut sfence, 2); // Prefill sv2 -> prompt Snapshot
    assert_eq!(prefill_sv2.kind, GraphKind::Prefill);
    assert_eq!(prefill_sv2.lanes[0].request, sv2);
    complete_prompt_boundary_snapshot(&mut starve, sv2, &mut sfence);
    assert_eq!(starve.free_page_count(), 0);
    // Keep sv2 runnable (holding its 3rd page) while prioritizing sn and sv1 through Prefill and
    // their batched prompt boundary Snapshot into Decode.
    starve.set_service_gate(sv2, false, true).unwrap();
    starve.set_service_gate(sn, true, true).unwrap();
    starve.set_service_gate(sv1, true, true).unwrap();

    // Advance sn and sv1 through Prefill and their batched prompt boundary Snapshot into Decode.
    let (ps1, _) = run_step(&mut starve, &mut sfence, 3);
    assert_eq!(ps1.kind, GraphKind::Prefill);
    let (ps2, _) = run_step(&mut starve, &mut sfence, 4);
    assert_eq!(ps2.kind, GraphKind::Prefill);
    assert_ne!(ps1.lanes[0].request, ps2.lanes[0].request);
    assert_eq!(starve.request(sn).unwrap().phase, RequestPhase::Snapshot);
    assert_eq!(starve.request(sv1).unwrap().phase, RequestPhase::Snapshot);
    complete_prompt_boundary_snapshot(&mut starve, sn, &mut sfence);
    assert_eq!(starve.request(sv1).unwrap().phase, RequestPhase::Decode);

    starve.set_service_gate(sn, false, true).unwrap();
    starve.set_service_gate(sv1, true, true).unwrap();
    starve.set_service_gate(sv2, true, true).unwrap();

    // Drive until sv1 hits page boundary (starved) while sv2 still fits next rounds:
    // sn (normal) must be preempted into Snapshot, and plan() must run sn's Snapshot ahead of sv2.
    for i in 0..80 {
        if starve.request(sn).unwrap().preempted() {
            break;
        }
        run_step(&mut starve, &mut sfence, 200 + i);
    }
    assert!(starve.request(sn).unwrap().preempted());
    assert!(!starve.request(sv1).unwrap().preempted());
    assert!(!starve.request(sv2).unwrap().preempted());
    assert!(starve.has_starved_vip());
    assert_eq!(starve.request(sn).unwrap().phase, RequestPhase::Snapshot);
    let rescue = starve.plan().unwrap();
    assert_eq!(rescue.kind, GraphKind::Snapshot);
    assert!(rescue.lanes.iter().any(|l| l.request == sn));
    // Completing sn's Snapshot and finishing sn frees pages and unblocks starved sv1.
    let (sn_snap, _) = run_step(&mut starve, &mut sfence, 290);
    assert_eq!(sn_snap.kind, GraphKind::Snapshot);
    starve.finish(sn).unwrap();
    assert!(!starve.has_starved_vip());
    let unblocked = starve.plan().unwrap();
    assert_eq!(unblocked.kind, GraphKind::Decode);
    assert!(unblocked.lanes.iter().any(|l| l.request == sv1));

    // 4. VIP-only KV exhaustion still preempts newest VIP so older VIP makes progress without deadlock.
    let mut vip_only = base_scheduler(2, 256, 4, 4, vec![]);
    vip_only.prefill_graphs(&[256]).unwrap();
    vip_only.measured_graph_durations(&standard_graphs(2, &[256], &[])).unwrap();
    let va = vip_only.admit(growable_spec(1, 64, 256)).unwrap();
    let vb = vip_only.admit(growable_spec(2, 64, 256)).unwrap();
    vip_only.set_service_gate(va, true, true).unwrap();
    vip_only.set_service_gate(vb, true, true).unwrap();
    let mut vfence = 0u64;
    for i in 0..80 {
        if vip_only.stats().preemptions > 0 {
            break;
        }
        run_step(&mut vip_only, &mut vfence, 300 + i);
    }
    assert_eq!(vip_only.stats().preemptions, 1);
    assert!(vip_only.request(vb).unwrap().preempted());
    assert!(!vip_only.request(va).unwrap().preempted());

    // 5. Even when a VIP is actively starved (has_starved_vip == true), an in-flight normal
    // decoder (pending > 0) prevents preempt_newest from evicting a VIP; once the normal
    // completes and drops to pending == 0, the ordinary decoder yields instead of the VIP.
    let mut inflight = base_scheduler(2, 256, 4, 4, vec![]);
    inflight.prefill_graphs(&[256]).unwrap();
    inflight.measured_graph_durations(&standard_graphs(2, &[256], &[])).unwrap();
    let in_n = inflight.admit(growable_spec(1, 64, 256)).unwrap();
    let in_v = inflight.admit(growable_spec(2, 64, 256)).unwrap();
    assert_eq!(inflight.free_page_count(), 0);
    let mut ifence = 0u64;
    let (init_i, _) = run_step(&mut inflight, &mut ifence, 1); // Init both
    assert_eq!(init_i.kind, GraphKind::Init);
    assert_eq!(init_i.lanes.len(), 2);
    let (pi1, _) = run_step(&mut inflight, &mut ifence, 2);
    assert_eq!(pi1.kind, GraphKind::Prefill);
    let (pi2, _) = run_step(&mut inflight, &mut ifence, 3);
    assert_eq!(pi2.kind, GraphKind::Prefill);
    complete_prompt_boundary_snapshot(&mut inflight, in_v, &mut ifence);
    assert_eq!(inflight.request(in_n).unwrap().phase, RequestPhase::Decode);

    // Commit one batched Decode so both decoders hold two committed pages (0 revocable reserved
    // pages), then advance in_v to consumed=126 (one token before decode_horizon crosses page 2)
    // while in_n waits.
    let (both_dec, _) = run_step(&mut inflight, &mut ifence, 399);
    assert_eq!(both_dec.kind, GraphKind::Decode);
    assert_eq!(both_dec.lanes.len(), 2);
    inflight.set_service_gate(in_n, false, false).unwrap();
    inflight.set_service_gate(in_v, true, true).unwrap();
    for step in 0..61 {
        let (d, _) = run_step(&mut inflight, &mut ifence, 400 + step);
        assert_eq!(d.kind, GraphKind::Decode);
        assert_eq!(d.lanes[0].request, in_v);
    }
    assert_eq!(inflight.request(in_v).unwrap().consumed_tokens, 126);
    assert_eq!(inflight.stats().preemptions, 0);

    // Pipeline Decode(in_v) (crosses into starvation at 127) ahead of Decode(in_n) (pending == 1).
    let v_plan = inflight.plan().unwrap();
    assert_eq!(v_plan.kind, GraphKind::Decode);
    assert_eq!(v_plan.lanes[0].request, in_v);
    ifence += 1;
    let fv = Fence(ifence);
    inflight.commit(&v_plan, fv).unwrap();

    inflight.set_service_gate(in_v, true, false).unwrap();
    inflight.set_service_gate(in_n, false, true).unwrap();
    let n_plan = inflight.plan().unwrap();
    assert_eq!(n_plan.kind, GraphKind::Decode);
    assert_eq!(n_plan.lanes[0].request, in_n);
    ifence += 1;
    let fn_fence = Fence(ifence);
    inflight.commit(&n_plan, fn_fence).unwrap();
    inflight.set_service_gate(in_v, true, true).unwrap();

    // Completing fv leaves in_v starved (pending == 0) while in_n still has pending == 1:
    // refill_reservations / preempt_newest must NOT evict in_v while an ordinary decoder is in flight.
    let v_rec = make_records(&inflight, &v_plan, fv, 500);
    inflight.complete(fv, &v_rec, timing_ms(5)).unwrap();
    assert!(inflight.has_starved_vip());
    assert_eq!(inflight.stats().preemptions, 0);
    assert!(!inflight.request(in_v).unwrap().preempted());
    inflight.preempt_newest().unwrap();
    assert_eq!(inflight.stats().preemptions, 0);
    assert!(!inflight.request(in_v).unwrap().preempted());

    // Once fn_fence completes (in_n pending -> 0), the ordinary decoder is preempted instead of VIP.
    let n_rec = make_records(&inflight, &n_plan, fn_fence, 501);
    inflight.complete(fn_fence, &n_rec, timing_ms(5)).unwrap();
    assert_eq!(inflight.stats().preemptions, 1);
    assert!(inflight.request(in_n).unwrap().preempted());
    assert!(!inflight.request(in_v).unwrap().preempted());
}

fn long_context_scheduler(
    max_active: usize,
    max_sequence_tokens: usize,
    chunk: usize,
    pages: u32,
    snapshots: u32,
) -> RequestScheduler {
    RequestScheduler::new(
        [9u8; 32],
        SchedulerLimits {
            max_active,
            request_slots: max_active.next_power_of_two(),
            max_sequence_tokens,
            prefill_chunk_size: chunk,
            pages,
            snapshots,
        },
        SchedulerCapabilities {
            completion_token_capacity: 8,
            vocabulary: 32_000,
            page_tokens: 64,
            vision: crate::model::VisionCapabilities::disabled(),
            draft_pages_per_request: 0,
            completion_inputs: vec![],
            async_grammar_graphs: vec![],
            speculative_allocations: vec![],
            state_rows_per_request: None,
            core_parameters: vec![],
        },
    )
    .unwrap()
}

#[test]
fn debt_gated_decoder_never_steals_refill_blocks_admission_or_preempts_runnable_peer() {
    // 1. Debt-gated older ordinary decoder yields under page pressure instead of preempting a
    // newer runnable peer.
    let mut s = base_scheduler(2, 256, 4, 4, vec![]);
    s.prefill_graphs(&[256]).unwrap();
    s.measured_graph_durations(&standard_graphs(2, &[256], &[])).unwrap();

    let h0 = s.admit(growable_spec(1, 64, 256)).unwrap();
    let h1 = s.admit(growable_spec(2, 64, 256)).unwrap();
    assert_eq!(s.free_page_count(), 0);
    let mut fence = 0u64;
    let (init, _) = run_step(&mut s, &mut fence, 1);
    assert_eq!(init.kind, GraphKind::Init);
    assert_eq!(init.lanes.len(), 2);
    let (p0, _) = run_step(&mut s, &mut fence, 2);
    assert_eq!(p0.kind, GraphKind::Prefill);
    let (p1, _) = run_step(&mut s, &mut fence, 3);
    assert_eq!(p1.kind, GraphKind::Prefill);
    complete_prompt_boundary_snapshot(&mut s, h0, &mut fence);
    assert_eq!(s.request(h1).unwrap().phase, RequestPhase::Decode);

    s.set_service_gate(h0, false, false).unwrap();
    for i in 0..140 {
        if s.stats().preemptions > 0 {
            break;
        }
        let (step, _) = run_step(&mut s, &mut fence, 100 + i);
        assert_eq!(step.kind, GraphKind::Decode);
        assert_eq!(step.lanes.len(), 1);
        assert_eq!(step.lanes[0].request, h1);
    }
    assert_eq!(s.stats().preemptions, 1);
    assert!(s.request(h0).unwrap().preempted());
    assert!(!s.request(h1).unwrap().preempted());
    assert_eq!(s.request(h0).unwrap().phase, RequestPhase::Finishing);
    s.finish(h0).unwrap();
    let after_yield = s.plan().unwrap();
    assert_eq!(after_yield.kind, GraphKind::Decode);
    assert_eq!(after_yield.lanes[0].request, h1);

    // 2. Debt-gated older VIP decoder also yields under page pressure instead of forcing a
    // runnable ordinary peer to self-preempt and stall progress.
    let mut s2 = base_scheduler(2, 256, 4, 4, vec![]);
    s2.prefill_graphs(&[256]).unwrap();
    s2.measured_graph_durations(&standard_graphs(2, &[256], &[])).unwrap();

    let v0 = s2.admit(growable_spec(1, 64, 256)).unwrap();
    let n1 = s2.admit(growable_spec(2, 64, 256)).unwrap();
    assert_eq!(s2.free_page_count(), 0);
    let mut f2 = 0u64;
    run_step(&mut s2, &mut f2, 1);
    run_step(&mut s2, &mut f2, 2);
    run_step(&mut s2, &mut f2, 3);
    complete_prompt_boundary_snapshot(&mut s2, v0, &mut f2);
    assert_eq!(s2.request(n1).unwrap().phase, RequestPhase::Decode);

    s2.set_service_gate(v0, true, false).unwrap();
    for i in 0..140 {
        if s2.stats().preemptions > 0 {
            break;
        }
        let (step, _) = run_step(&mut s2, &mut f2, 200 + i);
        assert_eq!(step.kind, GraphKind::Decode);
        assert_eq!(step.lanes.len(), 1);
        assert_eq!(step.lanes[0].request, n1);
    }
    assert_eq!(s2.stats().preemptions, 1);
    assert!(s2.request(v0).unwrap().preempted());
    assert!(!s2.request(n1).unwrap().preempted());
    assert_eq!(s2.request(n1).unwrap().phase, RequestPhase::Decode);

    // 3. A debt-gated VIP at its page boundary neither steals free pages, blocks growable
    // admissions, nor preempts peers; once unblocked it immediately refills and resumes.
    let mut s3 = base_scheduler(4, 256, 6, 4, vec![]);
    s3.prefill_graphs(&[256]).unwrap();
    s3.measured_graph_durations(&standard_graphs(4, &[256], &[])).unwrap();

    let gv = s3.admit(growable_spec(1, 64, 256)).unwrap();
    let peer = s3.admit(growable_spec(2, 64, 256)).unwrap();
    let holder = s3.admit(growable_spec(3, 64, 256)).unwrap();
    assert_eq!(s3.free_page_count(), 0);
    s3.set_service_gate(gv, true, true).unwrap();
    s3.set_service_gate(peer, false, false).unwrap();
    s3.set_service_gate(holder, false, false).unwrap();
    let mut f3 = 0u64;
    while s3.request(gv).unwrap().phase != RequestPhase::Decode {
        run_step(&mut s3, &mut f3, 300);
    }
    for i in 0..62 {
        let (d, _) = run_step(&mut s3, &mut f3, 310 + i);
        assert_eq!(d.kind, GraphKind::Decode);
        assert_eq!(d.lanes[0].request, gv);
    }
    assert_eq!(s3.request(gv).unwrap().consumed_tokens, 126);
    assert_eq!(s3.stats().preemptions, 0);

    // Commit token 63 (crossing page boundary at 127) and gate gv off before completion.
    let boundary_step = s3.plan().unwrap();
    assert_eq!(boundary_step.kind, GraphKind::Decode);
    f3 += 1;
    let bf = Fence(f3);
    s3.commit(&boundary_step, bf).unwrap();
    s3.set_service_gate(gv, true, false).unwrap();
    let brec = make_records(&s3, &boundary_step, bf, 399);
    s3.complete(bf, &brec, timing_ms(5)).unwrap();
    assert_eq!(s3.request(gv).unwrap().consumed_tokens, 127);
    assert!(!s3.fits_next_rounds(s3.request(gv).unwrap()));
    assert_eq!(s3.stats().preemptions, 0);
    assert!(!s3.request(peer).unwrap().preempted());
    assert!(!s3.has_starved_vip());
    assert!(!s3.has_starved_request());

    // Releasing holder's 2 pages does not feed gated gv, and a new growable admission succeeds.
    s3.cancel(holder).unwrap();
    assert_eq!(s3.free_page_count(), 2);
    assert!(s3.request(gv).unwrap().reserved_pages.is_empty());
    let newcomer = s3.admit(growable_spec(4, 64, 256)).unwrap();
    s3.cancel(newcomer).unwrap();
    assert_eq!(s3.free_page_count(), 2);
    assert!(s3.request(gv).unwrap().reserved_pages.is_empty());

    // Unblocking gv immediately refills from free pages so Decode resumes without deadlock.
    s3.set_service_gate(gv, true, true).unwrap();
    assert!(!s3.request(gv).unwrap().reserved_pages.is_empty());
    assert!(s3.fits_next_rounds(s3.request(gv).unwrap()));
    let resumed = s3.plan().unwrap();
    assert_eq!(resumed.kind, GraphKind::Decode);
    assert_eq!(resumed.lanes[0].request, gv);
}

#[test]
fn multi_vip_and_solo_vip_reject_slow_non_vip_mixed_and_packed_prefill_hijack() {
    // 1. Decode(1..=2) at 8..9ms vs Mixed(2|4, 1, 4096) at 120ms: neither 2 VIPs nor 1 VIP
    // should be hijacked by a slow Default 4096-token prefill in Mixed.
    let mut s = long_context_scheduler(4, 8192, 4096, 256, 16);
    s.prefill_graphs(&[256, 4096]).unwrap();
    s.mixed_graphs(&[(2, 1, 4096), (4, 1, 4096)]).unwrap();
    let mut graphs = Vec::new();
    for batch in [1usize, 2, 4] {
        graphs.push(graph(GraphKind::Init, batch, 1, 0, 0, 0, 1));
        graphs.push(graph(GraphKind::Restore, batch, 1, 0, 0, 0, 1));
        graphs.push(graph(GraphKind::Snapshot, batch, 1, 0, 0, 0, 1));
        graphs.push(graph(GraphKind::Resume, batch, 1, 0, 0, 0, 5));
    }
    graphs.push(graph(GraphKind::Decode, 1, 1, 0, 0, 0, 8));
    graphs.push(graph(GraphKind::Decode, 2, 1, 0, 0, 0, 9));
    graphs.push(graph(GraphKind::Prefill, 1, 256, 0, 0, 0, 5));
    graphs.push(graph(GraphKind::Prefill, 1, 4096, 0, 0, 0, 115));
    graphs.push(graph(GraphKind::Mixed, 2, 1, 4096, 0, 0, 120));
    graphs.push(graph(GraphKind::Mixed, 4, 1, 4096, 0, 0, 120));
    s.measured_graph_durations(&graphs).unwrap();

    let v1 = s.admit(prompt_spec(1, 128, 32)).unwrap();
    let v2 = s.admit(prompt_spec(2, 128, 32)).unwrap();
    let mut fence = 0u64;
    while s.request(v1).unwrap().phase != RequestPhase::Decode
        || s.request(v2).unwrap().phase != RequestPhase::Decode
    {
        run_step_timed(&mut s, &mut fence, 10);
    }
    let default_long = s.admit(prompt_spec(3, 4096, 16)).unwrap();
    s.set_service_gate(v1, false, false).unwrap();
    s.set_service_gate(v2, false, false).unwrap();
    let (init_d, _) = run_step_timed(&mut s, &mut fence, 20);
    assert_eq!(init_d.kind, GraphKind::Init);
    assert_eq!(s.request(default_long).unwrap().phase, RequestPhase::Prefill);

    s.set_service_gate(v1, true, true).unwrap();
    s.set_service_gate(v2, true, true).unwrap();
    let two_vip = s.plan().unwrap();
    assert_eq!(two_vip.kind, GraphKind::Decode);
    assert_eq!(two_vip.lanes.len(), 2);
    assert!(two_vip.lanes.iter().any(|l| l.request == v1));
    assert!(two_vip.lanes.iter().any(|l| l.request == v2));

    // With only one runnable VIP v1 alongside Default 4096-token prefill, Decode({v1})
    // at 8ms must beat Mixed({v1, default_long}) at 120ms.
    s.set_service_gate(v2, false, false).unwrap();
    let solo_vip = s.plan().unwrap();
    assert_eq!(solo_vip.kind, GraphKind::Decode);
    assert_eq!(solo_vip.lanes.len(), 1);
    assert_eq!(solo_vip.lanes[0].request, v1);

    // A newly admitted 3rd VIP still reaches Decode and decodes alongside 2 decoding VIPs
    // under realistic advancing time even when max Decode batch is 2 (no VIP starvation).
    s.cancel(default_long).unwrap();
    s.set_service_gate(v2, true, true).unwrap();
    let v3 = s.admit(prompt_spec(4, 128, 16)).unwrap();
    s.set_service_gate(v3, true, true).unwrap();
    for i in 0..16 {
        if s.request(v3).unwrap().phase == RequestPhase::Decode {
            break;
        }
        run_step_timed(&mut s, &mut fence, 30 + i);
    }
    assert_eq!(s.request(v3).unwrap().phase, RequestPhase::Decode);
    let (v3_decode, v3_gen) = run_step_timed(&mut s, &mut fence, 50);
    assert_eq!(v3_decode.kind, GraphKind::Decode);
    assert_eq!(v3_decode.lanes.len(), 2);
    assert!(v3_decode.lanes.iter().any(|l| l.request == v3));
    assert!(v3_gen.iter().any(|g| g.request == v3));
    assert_eq!(s.request(v3).unwrap().generated_tokens, 2);

    // 2. Short VIP prefill (128 tokens, 10ms) must beat PackedPrefill({vip, default_2048}) at 65ms
    // even when PackedPrefill has higher total ValueRate and wins for non-VIPs.
    let mut ps = long_context_scheduler(4, 8192, 4096, 256, 16);
    ps.prefill_graphs(&[128, 2048, 4096]).unwrap();
    ps.packed_prefill_graphs(&[(GraphKind::Prefill, 2, 2048, 4096)])
        .unwrap();
    let mut pg = Vec::new();
    for batch in [1usize, 2, 4] {
        pg.push(graph(GraphKind::Init, batch, 1, 0, 0, 0, 1));
        pg.push(graph(GraphKind::Restore, batch, 1, 0, 0, 0, 1));
        pg.push(graph(GraphKind::Snapshot, batch, 1, 0, 0, 0, 1));
        pg.push(graph(GraphKind::Resume, batch, 1, 0, 0, 0, 5));
        pg.push(graph(GraphKind::Decode, batch, 1, 0, 0, 0, 8));
    }
    pg.push(graph(GraphKind::Prefill, 1, 128, 0, 0, 0, 10));
    pg.push(graph(GraphKind::Prefill, 1, 2048, 0, 0, 0, 60));
    pg.push(graph(GraphKind::Prefill, 1, 4096, 0, 0, 0, 115));
    pg.push(graph(GraphKind::Prefill, 2, 2048, 0, 4096, 0, 65));
    ps.measured_graph_durations(&pg).unwrap();

    let pv = ps.admit(prompt_spec(10, 128, 8)).unwrap();
    let pd = ps.admit(prompt_spec(11, 2048, 8)).unwrap();
    let mut pfence = 0u64;
    let (pinit, _) = run_step_timed(&mut ps, &mut pfence, 1);
    assert_eq!(pinit.kind, GraphKind::Init);
    assert_eq!(pinit.lanes.len(), 2);

    // Healthy non-VIP control: PackedPrefill({pv, pd}) beats solo Prefill on ValueRate.
    let control_packed = ps.plan().unwrap();
    assert_eq!(control_packed.kind, GraphKind::Prefill);
    assert_eq!(control_packed.batch_capacity, 2);
    assert_eq!(control_packed.packed_token_capacity, 4096);
    assert_eq!(control_packed.lanes.len(), 2);
    assert!(control_packed.lanes.iter().any(|l| l.request == pv));
    assert!(control_packed.lanes.iter().any(|l| l.request == pd));

    // Marking pv VIP rejects VIP-degrading PackedPrefill and executes solo Prefill(128) on pv.
    ps.set_service_gate(pv, true, true).unwrap();
    let (prefill_pick, prefill_gen) = run_step_timed(&mut ps, &mut pfence, 10);
    assert_eq!(prefill_pick.kind, GraphKind::Prefill);
    assert_eq!(prefill_pick.batch_capacity, 1);
    assert_eq!(prefill_pick.token_capacity, 128);
    assert_eq!(prefill_pick.lanes.len(), 1);
    assert_eq!(prefill_pick.lanes[0].request, pv);
    assert_eq!(prefill_gen.len(), 1);
    assert_eq!(prefill_gen[0].request, pv);
    assert_eq!(ps.request(pv).unwrap().phase, RequestPhase::Snapshot);
    assert_eq!(ps.request(pd).unwrap().phase, RequestPhase::Prefill);
}

#[test]
fn natural_terminal_snapshot_runs_ahead_of_vip_decode_and_frees_slot_for_queued_vip() {
    let mut s = base_scheduler(2, 256, 64, 4, vec![]);
    s.prefill_graphs(&[256]).unwrap();
    s.measured_graph_durations(&standard_graphs(2, &[256], &[])).unwrap();

    let d = s.admit(prompt_spec(1, 128, 4)).unwrap();
    let v1 = s.admit(prompt_spec(2, 128, 32)).unwrap();
    let mut fence = 0u64;
    while s.request(d).unwrap().phase != RequestPhase::Decode
        || s.request(v1).unwrap().phase != RequestPhase::Decode
    {
        run_step(&mut s, &mut fence, 10);
    }

    // Drive d to natural EOS so it enters RequestPhase::Snapshot (terminal cleanup, !preempted).
    s.set_service_gate(v1, false, false).unwrap();
    for i in 0..3 {
        let (step, _) = run_step(&mut s, &mut fence, 20 + i);
        assert_eq!(step.kind, GraphKind::Decode);
        assert_eq!(step.lanes[0].request, d);
    }
    assert_eq!(s.request(d).unwrap().phase, RequestPhase::Snapshot);
    assert!(!s.request(d).unwrap().preempted());

    // Unblock long-running VIP v1 and verify all slots are occupied (queued VIP v2 cannot admit).
    s.set_service_gate(v1, true, true).unwrap();
    assert!(s.admit(prompt_spec(3, 128, 8)).is_err());

    // Terminal cleanup Snapshot on naturally finished Default d must run ahead of VIP Decode so
    // d finishes and releases its slot for queued VIP v2 immediately.
    let term_plan = s.plan().unwrap();
    assert_eq!(term_plan.kind, GraphKind::Snapshot);
    assert_eq!(term_plan.lanes.len(), 1);
    assert_eq!(term_plan.lanes[0].request, d);
    let (completed_snap, _) = run_step(&mut s, &mut fence, 30);
    assert_eq!(completed_snap.kind, GraphKind::Snapshot);
    assert_eq!(s.request(d).unwrap().phase, RequestPhase::Finishing);
    assert!(s.finish(d).unwrap().is_some());

    let v2 = s.admit(prompt_spec(3, 128, 8)).unwrap();
    s.set_service_gate(v2, true, true).unwrap();
    assert_eq!(s.request(v2).unwrap().phase, RequestPhase::Initialize);
}

#[test]
fn non_vip_makes_bounded_progress_under_continuous_vip_decode_and_long_prefill() {
    // 1. Admitted non-VIP advances Init -> Prefill -> prompt Snapshot -> Decode within bounded
    // VIP deferrals during continuous VIP Decode, then backfills alongside the VIP.
    let mut s = base_scheduler(4, 256, 128, 16, vec![]);
    s.prefill_graphs(&[256]).unwrap();
    s.measured_graph_durations(&standard_graphs(4, &[256], &[])).unwrap();

    let v1 = s.admit(prompt_spec(1, 128, 64)).unwrap();
    s.set_service_gate(v1, true, true).unwrap();
    let mut fence = 0u64;
    while s.request(v1).unwrap().phase != RequestPhase::Decode {
        run_step(&mut s, &mut fence, 1);
    }

    let d = s.admit(prompt_spec(2, 256, 16)).unwrap();
    assert_eq!(s.request(d).unwrap().phase, RequestPhase::Initialize);
    for i in 0..RequestScheduler::VIP_DEFERRAL_LIMIT {
        let (step, _) = run_step(&mut s, &mut fence, 10 + i as i32);
        assert_eq!(step.kind, GraphKind::Decode);
        assert_eq!(step.lanes.len(), 1);
        assert_eq!(step.lanes[0].request, v1);
    }
    let (promoted_init, _) = run_step(&mut s, &mut fence, 50);
    assert_eq!(promoted_init.kind, GraphKind::Init);
    assert_eq!(promoted_init.lanes[0].request, d);

    for i in 0..(3 * RequestScheduler::VIP_DEFERRAL_LIMIT + 4) {
        if s.request(d).unwrap().phase == RequestPhase::Decode {
            break;
        }
        run_step(&mut s, &mut fence, 60 + i as i32);
    }
    assert_eq!(s.request(d).unwrap().phase, RequestPhase::Decode);
    let batched = s.plan().unwrap();
    assert_eq!(batched.kind, GraphKind::Decode);
    assert_eq!(batched.lanes.len(), 2);
    assert!(batched.lanes.iter().any(|l| l.request == v1));
    assert!(batched.lanes.iter().any(|l| l.request == d));

    // 2. Under full-batch 2-VIP Decode(B=2), a 3rd non-VIP decoder receives a bounded liveness
    // step alongside one VIP, then {v1, v2} resume immediately on the following step.
    let mut s2 = base_scheduler(4, 256, 128, 16, vec![]);
    s2.prefill_graphs(&[256]).unwrap();
    let mut g2 = standard_graphs(4, &[256], &[]);
    g2.retain(|g| !(g.kind == GraphKind::Decode && g.batch_capacity > 2));
    s2.measured_graph_durations(&g2).unwrap();

    let va = s2.admit(prompt_spec(1, 128, 32)).unwrap();
    let vb = s2.admit(prompt_spec(2, 128, 32)).unwrap();
    let dn = s2.admit(prompt_spec(3, 128, 32)).unwrap();
    let mut f2 = 0u64;
    while s2.request(va).unwrap().phase != RequestPhase::Decode
        || s2.request(vb).unwrap().phase != RequestPhase::Decode
        || s2.request(dn).unwrap().phase != RequestPhase::Decode
    {
        run_step(&mut s2, &mut f2, 100);
    }
    s2.set_service_gate(va, true, true).unwrap();
    s2.set_service_gate(vb, true, true).unwrap();

    for i in 0..RequestScheduler::VIP_DEFERRAL_LIMIT {
        let (step, _) = run_step(&mut s2, &mut f2, 200 + i as i32);
        assert_eq!(step.kind, GraphKind::Decode);
        assert_eq!(step.lanes.len(), 2);
        assert!(step.lanes.iter().any(|l| l.request == va));
        assert!(step.lanes.iter().any(|l| l.request == vb));
    }
    let (promoted_dec, _) = run_step(&mut s2, &mut f2, 250);
    assert_eq!(promoted_dec.kind, GraphKind::Decode);
    assert_eq!(promoted_dec.lanes.len(), 2);
    assert!(promoted_dec.lanes.iter().any(|l| l.request == dn));
    assert!(promoted_dec.lanes.iter().any(|l| l.request == va || l.request == vb));

    let next_vip = s2.plan().unwrap();
    assert_eq!(next_vip.kind, GraphKind::Decode);
    assert_eq!(next_vip.lanes.len(), 2);
    assert!(next_vip.lanes.iter().any(|l| l.request == va));
    assert!(next_vip.lanes.iter().any(|l| l.request == vb));
}

#[test]
fn gated_vip_prerequisite_and_refresh_probe_never_preempt_runnable_peers() {
    // 1. A debt-gated VIP in Restore (whose next phase is gated Resume) must never preempt a
    // runnable ordinary decoder, yet still completes Restore when no runnable peer contends.
    let mut s = base_scheduler(4, 256, 64, 16, vec![]);
    s.prefill_graphs(&[256]).unwrap();
    s.measured_graph_durations(&standard_graphs(4, &[256], &[])).unwrap();

    let mut seed = prompt_spec(5, 128, 1);
    seed.message_boundaries = vec![128];
    let h_seed = s.admit(seed).unwrap();
    let mut fence = 0u64;
    while s.request(h_seed).unwrap().phase != RequestPhase::Finishing {
        run_step(&mut s, &mut fence, 1);
    }
    let cp = s.finish(h_seed).unwrap().expect("seed checkpoint published");

    let n_run = s.admit(prompt_spec(6, 128, 16)).unwrap();
    while s.request(n_run).unwrap().phase != RequestPhase::Decode {
        run_step(&mut s, &mut fence, 10);
    }

    let v_gated = s.admit(prompt_spec(5, 128, 4)).unwrap();
    assert_eq!(s.request(v_gated).unwrap().phase, RequestPhase::Restore);
    assert_eq!(s.request(v_gated).unwrap().prefix(), Some(cp));
    s.set_service_gate(v_gated, true, false).unwrap();

    let pick = s.plan().unwrap();
    assert_eq!(pick.kind, GraphKind::Decode);
    assert_eq!(pick.lanes[0].request, n_run);

    // Once n_run is also gated, v_gated still completes non-sampling Restore and blocks at Resume.
    s.set_service_gate(n_run, false, false).unwrap();
    let (rest, _) = run_step(&mut s, &mut fence, 20);
    assert_eq!(rest.kind, GraphKind::Restore);
    assert_eq!(rest.lanes[0].request, v_gated);
    assert_eq!(s.request(v_gated).unwrap().phase, RequestPhase::Resume);
    assert!(s.plan().is_none());

    // 2. Funded timing refresh preserves multi-VIP count (rejecting stale Decode(1) when 2 VIPs
    // are active) while permitting a non-degrading stale Decode(4) refresh covering both VIPs.
    let build_decode_refresh_case = |include_decode_4: bool| {
        let mut rs = base_scheduler(4, 256, 128, 16, vec![]);
        rs.prefill_graphs(&[256]).unwrap();
        let mut rg = Vec::new();
        for batch in [1usize, 2, 4] {
            rg.push(graph(GraphKind::Init, batch, 1, 0, 0, 0, 1));
            rg.push(graph(GraphKind::Restore, batch, 1, 0, 0, 0, 1));
            rg.push(graph(GraphKind::Snapshot, batch, 1, 0, 0, 0, 1));
            rg.push(graph(GraphKind::Resume, batch, 1, 0, 0, 0, 5));
        }
        rg.push(graph(GraphKind::Decode, 1, 1, 0, 0, 0, 8));
        rg.push(graph(GraphKind::Decode, 2, 1, 0, 0, 0, 9));
        if include_decode_4 {
            rg.push(graph(GraphKind::Decode, 4, 1, 0, 0, 0, 10));
        }
        rg.push(graph(GraphKind::Prefill, 1, 256, 0, 0, 0, 5));
        rs.measured_graph_durations(&rg).unwrap();

        let v1 = rs.admit(prompt_spec(1, 128, 32)).unwrap();
        let v2 = rs.admit(prompt_spec(2, 128, 32)).unwrap();
        let mut rfence = 0u64;
        while rs.request(v1).unwrap().phase != RequestPhase::Decode
            || rs.request(v2).unwrap().phase != RequestPhase::Decode
        {
            run_step(&mut rs, &mut rfence, 1);
        }
        rs.set_service_gate(v1, true, true).unwrap();
        rs.set_service_gate(v2, true, true).unwrap();

        // Expire all observations, then refresh Decode(2) once so Decode(1) (and optional
        // Decode(4)) remain stale while Decode(2) is fresh.
        rs.advance_to(31_000 * MS).unwrap();
        let fresh_dec = rs.plan().unwrap();
        assert_eq!(fresh_dec.kind, GraphKind::Decode);
        assert_eq!(fresh_dec.batch_capacity, 2);
        rfence += 1;
        let ff = Fence(rfence);
        rs.commit(&fresh_dec, ff).unwrap();
        let frec = make_records(&rs, &fresh_dec, ff, 50);
        rs.complete(ff, &frec, timing_ms(9)).unwrap();
        rs.refresh.credit_ns = refresh::CREDIT_CAP_NS;
        assert!(rs.refresh_ready());
        (rs, v1, v2, rfence)
    };

    let (rs_no_b4, v1, v2, _) = build_decode_refresh_case(false);
    let no_hijack = rs_no_b4.plan().unwrap();
    assert_eq!(no_hijack.origin, PlanOrigin::Ordinary);
    assert_eq!(no_hijack.kind, GraphKind::Decode);
    assert_eq!(no_hijack.batch_capacity, 2);
    assert!(no_hijack.lanes.iter().any(|l| l.request == v1));
    assert!(no_hijack.lanes.iter().any(|l| l.request == v2));

    let (mut rs_with_b4, v1b, v2b, mut rfence_b4) = build_decode_refresh_case(true);
    let dec4_key = cost::Key {
        drafts: 0,
        kind: GraphKind::Decode,
        batch: 4,
        tokens: 1,
        prefill: 0,
        packed: 0,
    };
    assert!(!rs_with_b4.costs.is_fresh(dec4_key));
    let safe_probe = rs_with_b4.plan().unwrap();
    assert_eq!(safe_probe.origin, PlanOrigin::RefreshStart(dec4_key));
    assert_eq!(safe_probe.kind, GraphKind::Decode);
    assert_eq!(safe_probe.batch_capacity, 4);
    assert!(safe_probe.lanes.iter().any(|l| l.request == v1b));
    assert!(safe_probe.lanes.iter().any(|l| l.request == v2b));
    rfence_b4 += 1;
    let dec4_fence = Fence(rfence_b4);
    rs_with_b4.commit(&safe_probe, dec4_fence).unwrap();
    let dec4_rec = make_records(&rs_with_b4, &safe_probe, dec4_fence, 60);
    let dec4_gen = rs_with_b4
        .complete(dec4_fence, &dec4_rec, timing_ms(10))
        .unwrap();
    assert_eq!(dec4_gen.len(), 2);
    assert!(rs_with_b4.costs.is_fresh(dec4_key));
    assert!(!rs_with_b4.refresh.active());

    // 3. Funded timing refresh also rejects a stale VIP-degrading PackedPrefill({vip, default})
    // probe when solo Prefill shapes are fresh, while still refreshing PackedPrefill for non-VIPs.
    let mut pr = long_context_scheduler(4, 8192, 4096, 256, 16);
    pr.prefill_graphs(&[128, 2048, 4096]).unwrap();
    pr.packed_prefill_graphs(&[(GraphKind::Prefill, 2, 2048, 4096)])
        .unwrap();
    let mut prg = Vec::new();
    for batch in [1usize, 2, 4] {
        prg.push(graph(GraphKind::Init, batch, 1, 0, 0, 0, 1));
        prg.push(graph(GraphKind::Restore, batch, 1, 0, 0, 0, 1));
        prg.push(graph(GraphKind::Snapshot, batch, 1, 0, 0, 0, 1));
        prg.push(graph(GraphKind::Resume, batch, 1, 0, 0, 0, 5));
        prg.push(graph(GraphKind::Decode, batch, 1, 0, 0, 0, 8));
    }
    prg.push(graph(GraphKind::Prefill, 1, 128, 0, 0, 0, 10));
    prg.push(graph(GraphKind::Prefill, 1, 2048, 0, 0, 0, 60));
    prg.push(graph(GraphKind::Prefill, 1, 4096, 0, 0, 0, 115));
    prg.push(graph(GraphKind::Prefill, 2, 2048, 0, 4096, 0, 75));
    pr.measured_graph_durations(&prg).unwrap();

    let key_pf128 = cost::Key {
        drafts: 0,
        kind: GraphKind::Prefill,
        batch: 1,
        tokens: 128,
        prefill: 0,
        packed: 0,
    };
    let key_pf2048 = cost::Key {
        drafts: 0,
        kind: GraphKind::Prefill,
        batch: 1,
        tokens: 2048,
        prefill: 0,
        packed: 0,
    };
    let key_pf4096 = cost::Key {
        drafts: 0,
        kind: GraphKind::Prefill,
        batch: 1,
        tokens: 4096,
        prefill: 0,
        packed: 0,
    };
    let key_packed = cost::Key {
        drafts: 0,
        kind: GraphKind::Prefill,
        batch: 2,
        tokens: 2048,
        prefill: 0,
        packed: 4096,
    };

    // Prime all three solo prefill shapes [128, 2048, 4096] at t=31s so
    // PackedPrefill(2, 2048, 4096) is the only stale prefill shape remaining from t=0.
    let prime1 = pr.admit(prompt_spec(30, 128, 4)).unwrap();
    let mut prfence = 0u64;
    let (p_init1, _) = run_step(&mut pr, &mut prfence, 1);
    assert_eq!(p_init1.kind, GraphKind::Init);
    pr.advance_to(31_000 * MS).unwrap();
    let fresh_pf1 = pr.plan().unwrap();
    assert_eq!(fresh_pf1.kind, GraphKind::Prefill);
    assert_eq!(fresh_pf1.token_capacity, 128);
    prfence += 1;
    let pf_f1 = Fence(prfence);
    pr.commit(&fresh_pf1, pf_f1).unwrap();
    let pf_rec1 = make_records(&pr, &fresh_pf1, pf_f1, 2);
    pr.complete(pf_f1, &pf_rec1, timing_ms(10)).unwrap();
    pr.cancel(prime1).unwrap();

    let prime2 = pr.admit(prompt_spec(33, 2048, 4)).unwrap();
    let (p_init2, _) = run_step(&mut pr, &mut prfence, 3);
    assert_eq!(p_init2.kind, GraphKind::Init);
    let fresh_pf2 = pr.plan().unwrap();
    assert_eq!(fresh_pf2.kind, GraphKind::Prefill);
    assert_eq!(fresh_pf2.token_capacity, 2048);
    prfence += 1;
    let pf_f2 = Fence(prfence);
    pr.commit(&fresh_pf2, pf_f2).unwrap();
    let pf_rec2 = make_records(&pr, &fresh_pf2, pf_f2, 4);
    pr.complete(pf_f2, &pf_rec2, timing_ms(60)).unwrap();
    pr.cancel(prime2).unwrap();

    let prime3 = pr.admit(prompt_spec(34, 4096, 4)).unwrap();
    let (p_init3, _) = run_step(&mut pr, &mut prfence, 5);
    assert_eq!(p_init3.kind, GraphKind::Init);
    let fresh_pf3 = pr.plan().unwrap();
    assert_eq!(fresh_pf3.kind, GraphKind::Prefill);
    assert_eq!(fresh_pf3.token_capacity, 4096);
    prfence += 1;
    let pf_f3 = Fence(prfence);
    pr.commit(&fresh_pf3, pf_f3).unwrap();
    let pf_rec3 = make_records(&pr, &fresh_pf3, pf_f3, 6);
    pr.complete(pf_f3, &pf_rec3, timing_ms(115)).unwrap();
    pr.cancel(prime3).unwrap();

    assert!(pr.costs.is_fresh(key_pf128));
    assert!(pr.costs.is_fresh(key_pf2048));
    assert!(pr.costs.is_fresh(key_pf4096));
    assert!(!pr.costs.is_fresh(key_packed));

    let pv = pr.admit(prompt_spec(31, 128, 8)).unwrap();
    let pd = pr.admit(prompt_spec(32, 2048, 8)).unwrap();
    let (init2, _) = run_step(&mut pr, &mut prfence, 7);
    assert_eq!(init2.kind, GraphKind::Init);
    assert_eq!(init2.lanes.len(), 2);
    pr.set_service_gate(pv, true, true).unwrap();
    pr.refresh.credit_ns = refresh::CREDIT_CAP_NS;
    assert!(pr.refresh_ready());

    let no_packed_hijack = pr.plan().unwrap();
    assert_eq!(no_packed_hijack.origin, PlanOrigin::Ordinary);
    assert_eq!(no_packed_hijack.kind, GraphKind::Prefill);
    assert_eq!(no_packed_hijack.batch_capacity, 1);
    assert_eq!(no_packed_hijack.token_capacity, 128);
    assert_eq!(no_packed_hijack.lanes[0].request, pv);
    prfence += 1;
    let vip_pf = Fence(prfence);
    pr.commit(&no_packed_hijack, vip_pf).unwrap();
    let vip_pf_rec = make_records(&pr, &no_packed_hijack, vip_pf, 8);
    let vip_pf_gen = pr.complete(vip_pf, &vip_pf_rec, timing_ms(10)).unwrap();
    assert_eq!(vip_pf_gen.len(), 1);
    assert_eq!(vip_pf_gen[0].request, pv);
    assert_eq!(pr.request(pv).unwrap().phase, RequestPhase::Snapshot);
    assert_eq!(pr.request(pd).unwrap().phase, RequestPhase::Prefill);
    assert!(!pr.costs.is_fresh(key_packed));

    // Healthy non-VIP control: with no VIP contending, funded refresh probes and refreshes
    // stale PackedPrefill(2, 2048, 4096) cleanly.
    pr.cancel(pv).unwrap();
    pr.cancel(pd).unwrap();
    let d1 = pr.admit(prompt_spec(35, 128, 8)).unwrap();
    let d2 = pr.admit(prompt_spec(36, 2048, 8)).unwrap();
    pr.refresh.credit_ns = 0.0;
    let (init_ctrl, _) = run_step(&mut pr, &mut prfence, 15);
    assert_eq!(init_ctrl.kind, GraphKind::Init);
    assert_eq!(init_ctrl.lanes.len(), 2);
    pr.refresh.credit_ns = refresh::CREDIT_CAP_NS;
    assert!(pr.refresh_ready());

    let packed_probe = pr.plan().unwrap();
    assert_eq!(packed_probe.origin, PlanOrigin::RefreshStart(key_packed));
    assert_eq!(packed_probe.kind, GraphKind::Prefill);
    assert_eq!(packed_probe.batch_capacity, 2);
    assert_eq!(packed_probe.packed_token_capacity, 4096);
    assert_eq!(packed_probe.lanes.len(), 2);
    assert!(packed_probe.lanes.iter().any(|l| l.request == d1));
    assert!(packed_probe.lanes.iter().any(|l| l.request == d2));
    prfence += 1;
    let probe_fence = Fence(prfence);
    pr.commit(&packed_probe, probe_fence).unwrap();
    let probe_rec = make_records(&pr, &packed_probe, probe_fence, 20);
    let probe_gen = pr.complete(probe_fence, &probe_rec, timing_ms(75)).unwrap();
    assert_eq!(probe_gen.len(), 2);
    assert_eq!(pr.request(d1).unwrap().phase, RequestPhase::Snapshot);
    assert_eq!(pr.request(d2).unwrap().phase, RequestPhase::Snapshot);
    assert!(pr.costs.is_fresh(key_packed));
    assert!(!pr.refresh.active());
}

#[test]
fn gated_decode_revokes_unused_reservations_and_preserves_non_revocable_owners() {
    // 1. Gating a growable Decode request false (pending == 0) revokes already-acquired
    // reserved_pages, invalidates pre-revocation plans via epoch bump, and refills a starved peer
    // on a pure true -> false transition without deadlock.
    let mut s = base_scheduler(2, 256, 4, 8, vec![]);
    s.prefill_graphs(&[256]).unwrap();
    s.measured_graph_durations(&standard_graphs(2, &[256], &[])).unwrap();

    let h_a = s.admit(growable_spec(1, 64, 256)).unwrap();
    let h_b = s.admit(growable_spec(2, 64, 256)).unwrap();
    assert_eq!(s.free_page_count(), 0);
    let mut fence = 0u64;
    run_step(&mut s, &mut fence, 1); // Init both
    run_step(&mut s, &mut fence, 2); // Prefill 1
    run_step(&mut s, &mut fence, 3); // Prefill 2
    complete_prompt_boundary_snapshot(&mut s, h_a, &mut fence);
    assert_eq!(s.request(h_b).unwrap().phase, RequestPhase::Decode);
    assert_eq!(s.request(h_a).unwrap().reserved_pages.len(), 1);
    assert_eq!(s.request(h_b).unwrap().reserved_pages.len(), 1);

    let pre_revoke_plan = s.plan().unwrap();
    assert_eq!(pre_revoke_plan.kind, GraphKind::Decode);
    s.set_service_gate(h_a, false, false).unwrap();
    assert!(
        s.request(h_a).unwrap().reserved_pages.is_empty(),
        "true -> false on growable Decode must revoke unused reserved_pages"
    );
    assert!(
        s.commit(&pre_revoke_plan, Fence(fence + 1)).is_err(),
        "revoking reserved_pages must bump epoch and reject stale pre-revocation plans"
    );
    // The revoked page immediately refills runnable peer h_b (1 -> 2 reserved pages).
    assert_eq!(s.request(h_b).unwrap().reserved_pages.len(), 2);
    assert_eq!(s.free_page_count(), 0);

    // 2. Gating a growable Decode request false while pending == 1 safely revokes remaining
    // unused reserved_pages (already-committed in-flight pages live in private_pages) and
    // completes cleanly.
    let b_plan = s.plan().unwrap();
    assert_eq!(b_plan.kind, GraphKind::Decode);
    assert_eq!(b_plan.lanes.len(), 1);
    assert_eq!(b_plan.lanes[0].request, h_b);
    fence += 1;
    let bf = Fence(fence);
    s.commit(&b_plan, bf).unwrap();
    // Commit popped 1 reserved page into private_pages, leaving 1 unused reserved page on h_b.
    assert_eq!(s.request(h_b).unwrap().pending(), 1);
    assert_eq!(s.request(h_b).unwrap().reserved_pages.len(), 1);
    s.set_service_gate(h_b, false, false).unwrap();
    assert!(
        s.request(h_b).unwrap().reserved_pages.is_empty(),
        "unused reserved_pages are revocable even while pending == 1"
    );
    assert_eq!(s.free_page_count(), 1);
    let brec = make_records(&s, &b_plan, bf, 20);
    assert_eq!(s.complete(bf, &brec, timing_ms(5)).unwrap().len(), 1);
    assert_eq!(s.request(h_b).unwrap().pending(), 0);
    assert_eq!(s.free_page_count(), 1);

    // 3. Entering Decode from prompt Snapshot while ALREADY sampling_allowed == false must revoke
    // initial output reserved_pages back to free_pages instead of retaining them.
    let mut s_enter = base_scheduler(2, 256, 4, 8, vec![]);
    s_enter.prefill_graphs(&[256]).unwrap();
    s_enter
        .measured_graph_durations(&standard_graphs(2, &[256], &[]))
        .unwrap();
    let h_enter = s_enter.admit(growable_spec(3, 64, 256)).unwrap();
    let mut f_enter = 0u64;
    run_step(&mut s_enter, &mut f_enter, 1); // Init
    let pf_plan = s_enter.plan().unwrap();
    assert_eq!(pf_plan.kind, GraphKind::Prefill);
    f_enter += 1;
    let pf_f = Fence(f_enter);
    s_enter.commit(&pf_plan, pf_f).unwrap();
    // Gate false before Prefill completes so h_enter enters Snapshot and then Decode already false.
    s_enter.set_service_gate(h_enter, false, false).unwrap();
    assert_eq!(
        s_enter.request(h_enter).unwrap().reserved_pages.len(),
        1,
        "gated Prefill must retain its reserved output page before entering Decode"
    );
    let pf_rec = make_records(&s_enter, &pf_plan, pf_f, 10);
    assert_eq!(s_enter.complete(pf_f, &pf_rec, timing_ms(5)).unwrap().len(), 1);
    assert_eq!(s_enter.request(h_enter).unwrap().phase, RequestPhase::Snapshot);
    assert_eq!(
        s_enter.request(h_enter).unwrap().reserved_pages.len(),
        1,
        "gated Snapshot must retain its reserved output page before entering Decode"
    );
    complete_prompt_boundary_snapshot(&mut s_enter, h_enter, &mut f_enter);
    assert_eq!(s_enter.request(h_enter).unwrap().phase, RequestPhase::Decode);
    assert!(
        s_enter.request(h_enter).unwrap().reserved_pages.is_empty(),
        "entering Decode while already gated false must revoke initial output reserved_pages"
    );
    assert_eq!(s_enter.free_page_count(), 3);

    // 4. Non-revocable controls: fixed-capacity (!growable_output) Decode and gated Resume keep
    // all reserved_pages intact and execute cleanly once unblocked.
    let mut s_ctrl = base_scheduler(2, 256, 8, 8, vec![]);
    s_ctrl.prefill_graphs(&[256]).unwrap();
    s_ctrl
        .measured_graph_durations(&standard_graphs(2, &[256], &[]))
        .unwrap();
    let h_fixed = s_ctrl.admit(prompt_spec(4, 64, 128)).unwrap();
    let mut f_ctrl = 0u64;
    run_step(&mut s_ctrl, &mut f_ctrl, 1); // Init
    run_step(&mut s_ctrl, &mut f_ctrl, 2); // Prefill -> prompt Snapshot
    complete_prompt_boundary_snapshot(&mut s_ctrl, h_fixed, &mut f_ctrl);
    let fixed_reserved_before = s_ctrl.request(h_fixed).unwrap().reserved_pages.len();
    assert!(fixed_reserved_before >= 2);
    s_ctrl.set_service_gate(h_fixed, false, false).unwrap();
    assert_eq!(
        s_ctrl.request(h_fixed).unwrap().reserved_pages.len(),
        fixed_reserved_before,
        "!growable_output Decode must never lose its fixed reserved_pages"
    );
    s_ctrl.set_service_gate(h_fixed, false, true).unwrap();
    let (fixed_dec, _) = run_step(&mut s_ctrl, &mut f_ctrl, 3);
    assert_eq!(fixed_dec.kind, GraphKind::Decode);
    assert_eq!(fixed_dec.lanes[0].request, h_fixed);

    // Gated Resume preserves its reserved output page (reusing h_fixed's prompt checkpoint).
    let h_res = s_ctrl.admit(growable_spec(4, 64, 128)).unwrap();
    assert_eq!(s_ctrl.request(h_res).unwrap().phase, RequestPhase::Restore);
    s_ctrl.set_service_gate(h_res, false, false).unwrap();
    s_ctrl.set_service_gate(h_fixed, false, false).unwrap();
    let (rest, _) = run_step(&mut s_ctrl, &mut f_ctrl, 4);
    assert_eq!(rest.kind, GraphKind::Restore);
    assert_eq!(s_ctrl.request(h_res).unwrap().phase, RequestPhase::Resume);
    assert_eq!(
        s_ctrl.request(h_res).unwrap().reserved_pages.len(),
        1,
        "gated Resume must retain its reserved output page"
    );
    s_ctrl.set_service_gate(h_res, false, true).unwrap();
    let (res_step, _) = run_step(&mut s_ctrl, &mut f_ctrl, 5);
    assert_eq!(res_step.kind, GraphKind::Resume);
    assert_eq!(res_step.lanes[0].request, h_res);
}

#[test]
fn terminating_reclaimable_pages_prevent_self_preemption_without_waiting_on_pinned_work() {
    // 1. Single-victim Snapshot(A) -> Finishing before finish(A): starved B (missing = 1) must
    // not self-preempt when A's terminal Snapshot completes, and finish(A) unblocks B cleanly.
    let mut s1 = base_scheduler(2, 256, 4, 8, vec![]);
    s1.prefill_graphs(&[256]).unwrap();
    s1.measured_graph_durations(&standard_graphs(2, &[256], &[]))
        .unwrap();
    let a1 = s1.admit(growable_spec(1, 50, 256)).unwrap();
    let b1 = s1.admit(growable_spec(2, 64, 256)).unwrap();
    let mut f1 = 0u64;
    while s1.request(a1).unwrap().phase != RequestPhase::Decode
        || s1.request(b1).unwrap().phase != RequestPhase::Decode
        || s1.request(b1).unwrap().consumed_tokens < 126
    {
        run_step(&mut s1, &mut f1, 1);
    }
    assert_eq!(s1.request(b1).unwrap().consumed_tokens, 126);
    assert!(s1.request(a1).unwrap().reserved_pages.is_empty());
    assert_eq!(s1.stats().preemptions, 0);
    // Gate a1 false and advance b1 across 126 -> 127 so a1 enters terminal Snapshot (preemptions=1).
    s1.set_service_gate(a1, false, false).unwrap();
    let (cross1, _) = run_step(&mut s1, &mut f1, 200);
    assert_eq!(cross1.kind, GraphKind::Decode);
    assert_eq!(cross1.lanes[0].request, b1);
    assert_eq!(s1.stats().preemptions, 1);
    assert!(s1.request(a1).unwrap().preempted());
    assert_eq!(s1.request(a1).unwrap().phase, RequestPhase::Snapshot);
    assert!(!s1.request(b1).unwrap().preempted());

    // Completing Snapshot(a1) leaves a1 in Finishing (not yet retired via finish(a1)); a1's
    // reclaimable pages (>= 1) must prevent b1 from self-preempting into an involuntary 2nd Snapshot.
    let (snap_a1, _) = run_step(&mut s1, &mut f1, 201);
    assert_eq!(snap_a1.kind, GraphKind::Snapshot);
    assert_eq!(snap_a1.lanes[0].request, a1);
    assert_eq!(s1.request(a1).unwrap().phase, RequestPhase::Finishing);
    assert_eq!(
        s1.stats().preemptions,
        1,
        "completing a1's Snapshot before finish(a1) must not self-preempt b1"
    );
    assert!(!s1.request(b1).unwrap().preempted());
    assert_eq!(s1.request(b1).unwrap().phase, RequestPhase::Decode);
    s1.finish(a1).unwrap();
    let b1_next = s1.plan().unwrap();
    assert_eq!(b1_next.kind, GraphKind::Decode);
    assert_eq!(b1_next.lanes[0].request, b1);

    // 2. Multi-victim case (missing = 2 with 1-page victims sharing a peer-pinned prefix):
    // with pages = 4, page_tokens = 8, speculative_widths = [1, 5] (decode_horizon = 10),
    // speculative_graphs = [(1, 1)], VIP b2 advances to consumed = 15 (1 shared + 1 private) and
    // victims v1, v2 each commit 1 private page via a real Speculative(1, 1) decode step (not
    // Resume, which commits 0 KV tokens). Victim 1 (v2, 1 reclaimable page < missing = 2)
    // legitimately triggers victim 2 (v1) once Snapshot(v2) completes; once both v2 and v1 are
    // preempted Finishing/Snapshot (2 >= 2), completing Snapshot(v1) and finishing v2 must NOT
    // self-preempt VIP b2, and finishing v1 unblocks b2 cleanly.
    let mut s2 = RequestScheduler::new(
        [9u8; 32],
        SchedulerLimits {
            max_active: 4,
            request_slots: 4,
            max_sequence_tokens: 256,
            prefill_chunk_size: 64,
            pages: 4,
            snapshots: 8,
        },
        SchedulerCapabilities {
            completion_token_capacity: 8,
            vocabulary: 32_000,
            page_tokens: 8,
            vision: crate::model::VisionCapabilities::disabled(),
            draft_pages_per_request: 0,
            completion_inputs: vec![],
            async_grammar_graphs: vec![],
            speculative_allocations: vec![],
            state_rows_per_request: None,
            core_parameters: vec![],
        },
    )
    .unwrap();
    s2.prefill_graphs(&[64]).unwrap();
    s2.enable_speculation(&[1, 5]).unwrap();
    s2.speculative_graphs(&[(1, 1)]).unwrap();
    let mut sg2 = standard_graphs(4, &[64], &[]);
    sg2.retain(|g| g.kind != GraphKind::Decode);
    sg2.push(graph(GraphKind::Speculative, 1, 1, 0, 1, 0, 6));
    s2.measured_graph_durations(&sg2).unwrap();

    let mut f2 = 0u64;
    let mut seed2 = prompt_spec(5, 8, 1);
    seed2.message_boundaries = vec![8];
    let h_seed2 = s2.admit(seed2).unwrap();
    while s2.request(h_seed2).unwrap().phase != RequestPhase::Finishing {
        run_step(&mut s2, &mut f2, 1);
    }
    let cp_shared = s2.finish(h_seed2).unwrap().expect("shared 8-token checkpoint");
    assert_eq!(s2.free_page_count(), 3);

    // Admit VIP b2 first, advance through Restore -> Resume -> 7 Speculative(1, 1) steps to
    // consumed = 15 (1 shared + 1 committed private page), gating false before step 7 completes
    // so its unused reserved pages return to free_pages (free == 2).
    let b2 = s2.admit(growable_spec(5, 8, 20)).unwrap();
    assert_eq!(s2.request(b2).unwrap().prefix(), Some(cp_shared));
    s2.set_service_gate(b2, true, true).unwrap();
    let (b2_rest, _) = run_step(&mut s2, &mut f2, 10);
    assert_eq!(b2_rest.kind, GraphKind::Restore);
    let (b2_res, _) = run_step(&mut s2, &mut f2, 11);
    assert_eq!(b2_res.kind, GraphKind::Resume);
    assert_eq!(s2.request(b2).unwrap().consumed_tokens, 8);
    assert_eq!(s2.request(b2).unwrap().private_pages.len(), 0);
    for i in 0..6 {
        let (step, _) = run_step(&mut s2, &mut f2, 12 + i);
        assert_eq!(step.kind, GraphKind::Speculative);
    }
    assert_eq!(s2.request(b2).unwrap().consumed_tokens, 14);
    assert_eq!(s2.request(b2).unwrap().private_pages.len(), 1);
    let b2_step7 = s2.plan().unwrap();
    assert_eq!(b2_step7.kind, GraphKind::Speculative);
    f2 += 1;
    let b2_f7 = Fence(f2);
    s2.commit(&b2_step7, b2_f7).unwrap();
    s2.set_service_gate(b2, true, false).unwrap();
    let b2_rec7 = make_records(&s2, &b2_step7, b2_f7, 19);
    assert_eq!(s2.complete(b2_f7, &b2_rec7, timing_ms(6)).unwrap().len(), 1);
    assert_eq!(s2.request(b2).unwrap().phase, RequestPhase::Decode);
    assert_eq!(s2.request(b2).unwrap().consumed_tokens, 15);
    assert_eq!(s2.request(b2).unwrap().private_pages.len(), 1);
    assert!(s2.request(b2).unwrap().reserved_pages.is_empty());
    assert_eq!(s2.free_page_count(), 2);

    // Admit v1 and v2 with execution_limit = 8 + 4 + 4 = 16 (admission_pages = 1, fits_next_rounds
    // satisfied by 1 reserved page). Advance each through Restore -> Resume -> 1 Speculative(1, 1)
    // step gated false before completion so each owns 1 committed private page at consumed = 9 > 8.
    let v1 = s2.admit(growable_spec(5, 8, 4)).unwrap();
    let v2 = s2.admit(growable_spec(5, 8, 4)).unwrap();
    assert_eq!(s2.free_page_count(), 0);
    assert_eq!(s2.request(v1).unwrap().prefix(), Some(cp_shared));
    assert_eq!(s2.request(v2).unwrap().prefix(), Some(cp_shared));

    let (rest_v, _) = run_step(&mut s2, &mut f2, 20);
    assert_eq!(rest_v.kind, GraphKind::Restore);
    assert_eq!(rest_v.lanes.len(), 2);
    s2.set_service_gate(v1, false, false).unwrap();
    s2.set_service_gate(v2, false, false).unwrap();

    for (handle, tok) in [(v1, 21), (v2, 23)] {
        s2.set_service_gate(handle, false, true).unwrap();
        let (res, _) = run_step(&mut s2, &mut f2, tok);
        assert_eq!(res.kind, GraphKind::Resume);
        assert_eq!(res.lanes[0].request, handle);
        assert_eq!(s2.request(handle).unwrap().phase, RequestPhase::Decode);
        assert_eq!(s2.request(handle).unwrap().consumed_tokens, 8);
        assert_eq!(s2.request(handle).unwrap().private_pages.len(), 0);
        assert_eq!(s2.request(handle).unwrap().reserved_pages.len(), 1);

        let dec = s2.plan().unwrap();
        assert_eq!(dec.kind, GraphKind::Speculative);
        assert_eq!(dec.lanes[0].request, handle);
        f2 += 1;
        let df = Fence(f2);
        s2.commit(&dec, df).unwrap();
        s2.set_service_gate(handle, false, false).unwrap();
        let drec = make_records(&s2, &dec, df, tok + 1);
        assert_eq!(s2.complete(df, &drec, timing_ms(6)).unwrap().len(), 1);
        assert_eq!(s2.request(handle).unwrap().phase, RequestPhase::Decode);
        assert_eq!(s2.request(handle).unwrap().consumed_tokens, 9);
        assert_eq!(s2.request(handle).unwrap().private_pages.len(), 1);
        assert!(s2.request(handle).unwrap().reserved_pages.is_empty());
    }
    assert_eq!(s2.free_page_count(), 0);
    assert_eq!(s2.stats().preemptions, 0);

    // Unblocking VIP b2 (missing = 2: 15 + 10 = 25 -> 4 pages, held = 2) preempts newest victim v2.
    s2.set_service_gate(b2, true, true).unwrap();
    assert_eq!(s2.stats().preemptions, 1);
    assert!(s2.request(v2).unwrap().preempted());
    assert_eq!(s2.request(v2).unwrap().phase, RequestPhase::Snapshot);
    assert!(!s2.request(v1).unwrap().preempted());
    assert!(!s2.request(b2).unwrap().preempted());

    // Completing Snapshot(v2) leaves only 1 reclaimable page (cp_shared is pinned by b2 & v1),
    // which is < missing(2), so v1 is legitimately preempted into Snapshot without touching b2.
    let (snap_v2, _) = run_step(&mut s2, &mut f2, 30);
    assert_eq!(snap_v2.kind, GraphKind::Snapshot);
    assert_eq!(snap_v2.lanes[0].request, v2);
    assert_eq!(s2.request(v2).unwrap().phase, RequestPhase::Finishing);
    assert_eq!(s2.stats().preemptions, 2);
    assert!(s2.request(v1).unwrap().preempted());
    assert_eq!(s2.request(v1).unwrap().phase, RequestPhase::Snapshot);
    assert!(!s2.request(b2).unwrap().preempted());

    // Completing Snapshot(v1) leaves v2 (1) + v1 (1) = 2 reclaimable pages >= missing(2), so b2
    // MUST NOT self-preempt on Snapshot(v1) completion OR on finish(v2) while v1 is still Finishing.
    let (snap_v1, _) = run_step(&mut s2, &mut f2, 31);
    assert_eq!(snap_v1.kind, GraphKind::Snapshot);
    assert_eq!(snap_v1.lanes[0].request, v1);
    assert_eq!(s2.request(v1).unwrap().phase, RequestPhase::Finishing);
    assert_eq!(s2.stats().preemptions, 2);
    assert!(!s2.request(b2).unwrap().preempted());
    assert_eq!(s2.request(b2).unwrap().phase, RequestPhase::Decode);

    s2.finish(v2).unwrap();
    assert_eq!(s2.stats().preemptions, 2);
    assert!(!s2.request(b2).unwrap().preempted());
    assert_eq!(s2.request(b2).unwrap().reserved_pages.len(), 1);

    s2.finish(v1).unwrap();
    assert_eq!(s2.stats().preemptions, 2);
    assert_eq!(s2.request(b2).unwrap().reserved_pages.len(), 2);
    let b2_run = s2.plan().unwrap();
    assert_eq!(b2_run.kind, GraphKind::Speculative);
    assert_eq!(b2_run.lanes[0].request, b2);

    // Capacity control: with only 3 total pages (held = 2, need = 2 -> 4 > 3), unblocking a
    // growable decoder that exceeds pool capacity exits via non-preemptive finish_early without
    // preempting peers (preemptions == 0).
    let mut s_cap = RequestScheduler::new(
        [9u8; 32],
        SchedulerLimits {
            max_active: 2,
            request_slots: 2,
            max_sequence_tokens: 256,
            prefill_chunk_size: 64,
            pages: 3,
            snapshots: 8,
        },
        SchedulerCapabilities {
            completion_token_capacity: 8,
            vocabulary: 32_000,
            page_tokens: 8,
            vision: crate::model::VisionCapabilities::disabled(),
            draft_pages_per_request: 0,
            completion_inputs: vec![],
            async_grammar_graphs: vec![],
            speculative_allocations: vec![],
            state_rows_per_request: None,
            core_parameters: vec![],
        },
    )
    .unwrap();
    s_cap.prefill_graphs(&[64]).unwrap();
    s_cap.enable_speculation(&[1, 5]).unwrap();
    s_cap.speculative_graphs(&[(1, 1)]).unwrap();
    s_cap.measured_graph_durations(&sg2).unwrap();
    let mut f_cap = 0u64;
    let mut seed_cap = prompt_spec(5, 8, 1);
    seed_cap.message_boundaries = vec![8];
    let h_seed_cap = s_cap.admit(seed_cap).unwrap();
    while s_cap.request(h_seed_cap).unwrap().phase != RequestPhase::Finishing {
        run_step(&mut s_cap, &mut f_cap, 1);
    }
    s_cap.finish(h_seed_cap).unwrap().expect("cap control checkpoint");
    let b_cap = s_cap.admit(growable_spec(5, 8, 20)).unwrap();
    let (r_cap, _) = run_step(&mut s_cap, &mut f_cap, 2);
    assert_eq!(r_cap.kind, GraphKind::Restore);
    let (res_cap, _) = run_step(&mut s_cap, &mut f_cap, 3);
    assert_eq!(res_cap.kind, GraphKind::Resume);
    for i in 0..10 {
        if s_cap.request(b_cap).unwrap().phase != RequestPhase::Decode {
            break;
        }
        run_step(&mut s_cap, &mut f_cap, 4 + i);
    }
    assert_eq!(s_cap.request(b_cap).unwrap().consumed_tokens, 15);
    assert_eq!(
        s_cap.stats().preemptions,
        0,
        "impossible pool capacity must finish early rather than preempt"
    );
    assert!(!s_cap.request(b_cap).unwrap().preempted());
    assert!(matches!(
        s_cap.request(b_cap).unwrap().phase,
        RequestPhase::Snapshot | RequestPhase::Finishing
    ));

    // 3a. Non-reclaimable preempted Finishing corner case: a preempted Finishing request with 0
    // private/reserved pages whose prefix checkpoint is ALSO pinned by live peer b3 satisfies
    // is_reclaimable_terminating yet yields 0 reclaimable pages; refill_reservations must NOT
    // wait on it and must immediately preempt page-holding peer c3.
    let mut s3 = base_scheduler(4, 256, 4, 8, vec![]);
    s3.prefill_graphs(&[256]).unwrap();
    s3.measured_graph_durations(&standard_graphs(4, &[256], &[]))
        .unwrap();
    let mut f3 = 0u64;
    let mut seed3 = prompt_spec(7, 64, 1);
    seed3.message_boundaries = vec![64];
    let h_seed3 = s3.admit(seed3).unwrap();
    while s3.request(h_seed3).unwrap().phase != RequestPhase::Finishing {
        run_step(&mut s3, &mut f3, 1);
    }
    let shared_cp3 = s3
        .finish(h_seed3)
        .unwrap()
        .expect("shared prompt checkpoint published");
    assert_eq!(s3.free_page_count(), 3);

    // Admit c3 before a_pre so a_pre has higher admission_order and is preempted first into
    // Finishing with 0 private/reserved pages while sharing shared_cp3 with b3.
    let c3 = s3.admit(growable_spec(8, 64, 256)).unwrap();
    let a_pre = s3.admit(growable_spec(7, 64, 256)).unwrap();
    assert_eq!(s3.request(a_pre).unwrap().prefix(), Some(shared_cp3));
    assert_eq!(s3.free_page_count(), 0);
    s3.set_service_gate(c3, false, false).unwrap();
    while s3.request(a_pre).unwrap().phase != RequestPhase::Resume {
        let (step, _) = run_step(&mut s3, &mut f3, 2);
        assert!(matches!(step.kind, GraphKind::Init | GraphKind::Restore));
    }
    let a_res = s3.plan().unwrap();
    assert_eq!(a_res.kind, GraphKind::Resume);
    assert_eq!(a_res.lanes[0].request, a_pre);
    f3 += 1;
    let af = Fence(f3);
    s3.commit(&a_res, af).unwrap();
    s3.set_service_gate(a_pre, false, false).unwrap();
    let arec = make_records(&s3, &a_res, af, 3);
    assert_eq!(s3.complete(af, &arec, timing_ms(5)).unwrap().len(), 1);
    assert_eq!(s3.request(a_pre).unwrap().phase, RequestPhase::Decode);
    assert!(s3.request(a_pre).unwrap().private_pages.is_empty());
    assert!(s3.request(a_pre).unwrap().reserved_pages.is_empty());
    assert_eq!(s3.free_page_count(), 1);

    let b3 = s3.admit(growable_spec(7, 64, 256)).unwrap();
    assert_eq!(s3.request(b3).unwrap().prefix(), Some(shared_cp3));
    assert_eq!(s3.free_page_count(), 0);
    s3.set_service_gate(c3, false, true).unwrap();
    while s3.request(b3).unwrap().phase != RequestPhase::Decode
        || s3.request(c3).unwrap().phase != RequestPhase::Decode
        || s3.request(c3).unwrap().consumed_tokens < 65
        || s3.request(b3).unwrap().consumed_tokens < 65
    {
        run_step(&mut s3, &mut f3, 10);
    }
    assert!(s3.request(c3).unwrap().reserved_pages.is_empty());
    s3.set_service_gate(c3, false, false).unwrap();
    for i in 0..70 {
        if s3.stats().preemptions > 0 {
            break;
        }
        let (step, _) = run_step(&mut s3, &mut f3, 50 + i);
        assert_eq!(step.kind, GraphKind::Decode);
        assert_eq!(step.lanes[0].request, b3);
    }
    // Newer gated a_pre was preempted first into Finishing with 0 reclaimable pages (shared_cp3
    // remains pinned by b3). Promoting b3 triggers refill_reservations, which must NOT wait on
    // a_pre and must immediately preempt page-holding peer c3.
    assert_eq!(s3.stats().preemptions, 1);
    assert!(s3.request(a_pre).unwrap().preempted());
    assert_eq!(s3.request(a_pre).unwrap().phase, RequestPhase::Finishing);
    assert!(s3.request(a_pre).unwrap().private_pages.is_empty());
    assert!(s3.request(a_pre).unwrap().reserved_pages.is_empty());
    assert!(!s3.request(c3).unwrap().preempted());
    s3.set_service_gate(b3, true, true).unwrap();
    assert_eq!(
        s3.stats().preemptions,
        2,
        "preempted Finishing a_pre holding only a peer-pinned prefix must not suppress preempting c3"
    );
    assert!(s3.request(c3).unwrap().preempted());
    assert!(!s3.request(b3).unwrap().preempted());

    // 3b. Natural un-reaped Finishing holding private pages must NOT count toward guaranteed
    // reclamation and must never deadlock a starved growable peer.
    let mut s4 = base_scheduler(2, 256, 4, 8, vec![]);
    s4.prefill_graphs(&[256]).unwrap();
    s4.measured_graph_durations(&standard_graphs(2, &[256], &[]))
        .unwrap();
    let natural = s4.admit(prompt_spec(9, 64, 2)).unwrap();
    let grower = s4.admit(growable_spec(10, 64, 256)).unwrap();
    assert_eq!(s4.free_page_count(), 0);
    let mut f4 = 0u64;
    while s4.request(natural).unwrap().phase != RequestPhase::Finishing
        || s4.request(grower).unwrap().phase != RequestPhase::Decode
    {
        run_step(&mut s4, &mut f4, 1);
    }
    assert!(!s4.request(natural).unwrap().preempted());
    assert!(!s4.request(natural).unwrap().private_pages.is_empty());
    // Leave natural un-reaped (no finish(natural)) and advance grower until it hits page boundary:
    // grower must preempt itself rather than stalling with plan() == None.
    for i in 0..70 {
        if s4.request(grower).unwrap().preempted() {
            break;
        }
        let (step, _) = run_step(&mut s4, &mut f4, 100 + i);
        assert_eq!(step.kind, GraphKind::Decode);
        assert_eq!(step.lanes[0].request, grower);
    }
    assert!(
        s4.request(grower).unwrap().preempted(),
        "un-reaped natural Finishing request must not suppress preemption and deadlock grower"
    );
    assert!(!s4.request(natural).unwrap().preempted());
    assert_eq!(s4.stats().preemptions, 1);
    let snap_grower = s4
        .plan()
        .expect("preempted grower must remain schedulable via Snapshot");
    assert_eq!(snap_grower.kind, GraphKind::Snapshot);
    assert_eq!(snap_grower.lanes[0].request, grower);
}

#[test]
fn two_stage_refill_protects_mandatory_horizon_and_avoids_lookahead_checkpoint_eviction() {
    // 1. Preempted victim at an exact page boundary (consumed = 128, 0 partial tail pages freed):
    // Stage 1 mandatory horizon (need = 1) still evicts the victim's unpinned checkpoint so the
    // surviving starved decoder unblocks cleanly without deadlock.
    let mut s_bound = base_scheduler(2, 256, 5, 8, vec![]);
    s_bound.prefill_graphs(&[256]).unwrap();
    s_bound
        .measured_graph_durations(&standard_graphs(2, &[256], &[]))
        .unwrap();
    let older_b = s_bound.admit(growable_spec(1, 64, 256)).unwrap();
    let victim_b = s_bound.admit(growable_spec(2, 128, 256)).unwrap();
    assert_eq!(s_bound.free_page_count(), 0);
    let mut fb = 0u64;
    // Hold victim_b gated during older_b setup so victim_b never decodes past its 128-token
    // prompt boundary, then gate victim_b false before its prompt Snapshot completes.
    s_bound.set_service_gate(victim_b, false, false).unwrap();
    while s_bound.request(older_b).unwrap().phase != RequestPhase::Decode {
        run_step(&mut s_bound, &mut fb, 1);
    }
    s_bound.set_service_gate(older_b, false, false).unwrap();
    s_bound.set_service_gate(victim_b, false, true).unwrap();
    let (pf_v, _) = run_step(&mut s_bound, &mut fb, 2);
    assert_eq!(pf_v.kind, GraphKind::Prefill);
    assert_eq!(pf_v.lanes[0].request, victim_b);
    assert_eq!(s_bound.request(victim_b).unwrap().phase, RequestPhase::Snapshot);
    s_bound.set_service_gate(victim_b, false, false).unwrap();
    let (snap_v, _) = run_step(&mut s_bound, &mut fb, 3);
    assert_eq!(snap_v.kind, GraphKind::Snapshot);
    assert_eq!(snap_v.lanes[0].request, victim_b);
    assert_eq!(s_bound.request(victim_b).unwrap().phase, RequestPhase::Decode);
    assert_eq!(s_bound.request(victim_b).unwrap().consumed_tokens, 128);
    assert!(s_bound.request(victim_b).unwrap().private_pages.is_empty());
    assert!(s_bound.request(victim_b).unwrap().reserved_pages.is_empty());
    // Unblocking older_b grants both freed reserved pages (Stage 1 + Stage 2 -> 3 total pages).
    s_bound.set_service_gate(older_b, false, true).unwrap();
    assert_eq!(s_bound.free_page_count(), 0);
    for i in 0..135 {
        if s_bound.request(victim_b).unwrap().preempted() {
            break;
        }
        let (step, _) = run_step(&mut s_bound, &mut fb, 20 + i);
        assert_eq!(step.kind, GraphKind::Decode);
        assert_eq!(step.lanes[0].request, older_b);
    }
    assert!(s_bound.request(victim_b).unwrap().preempted());
    assert_eq!(s_bound.request(victim_b).unwrap().phase, RequestPhase::Finishing);
    assert!(!s_bound.request(older_b).unwrap().preempted());
    assert_eq!(s_bound.free_page_count(), 0);
    let evictions_before = s_bound.stats().snapshot_evictions;
    // finish(victim_b) unpins its exact-128-token checkpoint (0 partial pages freed): Stage 1
    // mandatory horizon (need = 1) must evict that checkpoint so older_b immediately resumes.
    s_bound.finish(victim_b).unwrap();
    assert!(
        s_bound.stats().snapshot_evictions > evictions_before,
        "mandatory decode horizon must evict unpinned checkpoint when victim frees 0 partial pages"
    );
    assert!(s_bound.fits_next_rounds(s_bound.request(older_b).unwrap()));
    let resumed_b = s_bound.plan().unwrap();
    assert_eq!(resumed_b.kind, GraphKind::Decode);
    assert_eq!(resumed_b.lanes[0].request, older_b);

    // 2. Opportunistic lookahead (Stage 2) must NOT evict a freshly published preemption
    // checkpoint when the victim's freed partial page already satisfies Stage 1 mandatory need.
    let mut s_keep = base_scheduler(2, 256, 6, 8, vec![]);
    s_keep.prefill_graphs(&[256]).unwrap();
    s_keep
        .measured_graph_durations(&standard_graphs(2, &[256], &[]))
        .unwrap();
    s_keep.enable_publications();
    let older_k = s_keep.admit(growable_spec(11, 60, 400)).unwrap();
    let newer_k = s_keep.admit(growable_spec(12, 60, 400)).unwrap();
    let mut fk = 0u64;
    while !s_keep.request(newer_k).unwrap().preempted() {
        run_step(&mut s_keep, &mut fk, 1);
    }
    assert_eq!(s_keep.request(newer_k).unwrap().phase, RequestPhase::Snapshot);
    assert!(!s_keep.request(older_k).unwrap().preempted());
    let (snap_k, _) = run_step(&mut s_keep, &mut fk, 2);
    assert_eq!(snap_k.kind, GraphKind::Snapshot);
    assert_eq!(snap_k.lanes[0].request, newer_k);
    // Completing Snapshot(newer_k) keeps older_k alive (no cascade self-preemption).
    assert!(!s_keep.request(older_k).unwrap().preempted());
    assert_eq!(s_keep.request(older_k).unwrap().phase, RequestPhase::Decode);
    s_keep.take_publications();
    let evictions_before_finish = s_keep.stats().snapshot_evictions;
    let cp_kept = s_keep.finish(newer_k).unwrap().expect("preemption checkpoint published");
    assert_eq!(
        s_keep.stats().snapshot_evictions,
        evictions_before_finish,
        "Stage 2 lookahead must not evict freshly published checkpoint once Stage 1 need is met"
    );
    assert_eq!(
        s_keep.take_publications().iter().map(|p| p.id).collect::<Vec<_>>(),
        vec![cp_kept]
    );
    assert!(s_keep.fits_next_rounds(s_keep.request(older_k).unwrap()));
    assert_eq!(s_keep.request(older_k).unwrap().reserved_pages.len(), 1);

    // 3. Stage 1 vs Stage 2 VIP fairness: a non-starved slot-0 VIP (need = 0, want = 1) must NOT
    // steal the single freed page from a starved slot-1 Ordinary peer (need = 1), preventing a
    // wasted preemption; once fin_f's terminal Snapshot + finish frees a surplus page, Stage 2
    // grants it to VIP lookahead.
    let mut s_fair = base_scheduler(4, 256, 6, 8, vec![]);
    s_fair.prefill_graphs(&[256]).unwrap();
    let mut fg = standard_graphs(4, &[256], &[]);
    for g in &mut fg {
        match g.kind {
            // Flat 5 ms memory-bound decode across batches 1/2/4 so all 3 decoders co-batch.
            GraphKind::Decode => g.estimated_duration_ns = 5 * MS,
            // 25 ms prefill gives a 1.25 ms default 5% checkpoint budget (> 1 ms Snapshot).
            GraphKind::Prefill => g.estimated_duration_ns = 25 * MS,
            _ => {}
        }
    }
    s_fair.measured_graph_durations(&fg).unwrap();
    let vip_f = s_fair.admit(growable_spec(21, 50, 256)).unwrap();
    let ord_f = s_fair.admit(growable_spec(22, 64, 256)).unwrap();
    let fin_f = s_fair.admit(growable_spec(23, 1, 128)).unwrap();
    assert_eq!(vip_f.slot, 0);
    assert_eq!(ord_f.slot, 1);
    assert_eq!(fin_f.slot, 2);
    assert_eq!(s_fair.free_page_count(), 0);
    let mut ff = 0u64;
    // Init all three, then deterministically advance ord_f (1 shared + 1 private, consumed = 65)
    // and vip_f (1 private + 1 reserved, consumed = 50) into Decode while fin_f stays paused in
    // Prefill holding both its reserved pages (free = 0 throughout).
    let (init_f, _) = run_step_timed(&mut s_fair, &mut ff, 1);
    assert_eq!(init_f.kind, GraphKind::Init);
    assert_eq!(init_f.lanes.len(), 3);
    s_fair.set_service_gate(vip_f, false, false).unwrap();
    s_fair.set_service_gate(fin_f, false, false).unwrap();
    let (pf_ord, _) = run_step_timed(&mut s_fair, &mut ff, 2);
    assert_eq!(pf_ord.kind, GraphKind::Prefill);
    assert_eq!(pf_ord.lanes[0].request, ord_f);
    complete_prompt_boundary_snapshot(&mut s_fair, ord_f, &mut ff);
    let (ord_first_dec, _) = run_step_timed(&mut s_fair, &mut ff, 3);
    assert_eq!(ord_first_dec.kind, GraphKind::Decode);
    assert_eq!(ord_first_dec.lanes[0].request, ord_f);
    assert_eq!(s_fair.request(ord_f).unwrap().consumed_tokens, 65);
    assert!(s_fair.request(ord_f).unwrap().reserved_pages.is_empty());

    s_fair.set_service_gate(ord_f, false, false).unwrap();
    s_fair.set_service_gate(vip_f, false, true).unwrap();
    let (pf_vip, _) = run_step_timed(&mut s_fair, &mut ff, 4);
    assert_eq!(pf_vip.kind, GraphKind::Prefill);
    assert_eq!(pf_vip.lanes[0].request, vip_f);
    complete_prompt_boundary_snapshot(&mut s_fair, vip_f, &mut ff);
    assert_eq!(s_fair.request(vip_f).unwrap().consumed_tokens, 50);

    // Co-decode vip_f and ord_f together for 61 steps to ord_f = 126, vip_f = 111 (2 pages each).
    s_fair.set_service_gate(ord_f, false, true).unwrap();
    while s_fair.request(ord_f).unwrap().consumed_tokens < 126 {
        let (dec, _) = run_step_timed(&mut s_fair, &mut ff, 10);
        assert_eq!(dec.kind, GraphKind::Decode);
        assert_eq!(dec.lanes.len(), 2);
    }
    assert_eq!(s_fair.request(ord_f).unwrap().consumed_tokens, 126);
    assert_eq!(s_fair.request(vip_f).unwrap().consumed_tokens, 111);
    assert_eq!(
        s_fair.request(vip_f).unwrap().shared_pages.len()
            + s_fair.request(vip_f).unwrap().private_pages.len(),
        2
    );
    assert_eq!(
        s_fair.request(ord_f).unwrap().shared_pages.len()
            + s_fair.request(ord_f).unwrap().private_pages.len(),
        2
    );
    assert!(s_fair.request(vip_f).unwrap().reserved_pages.is_empty());
    assert!(s_fair.request(ord_f).unwrap().reserved_pages.is_empty());

    // Advance fin_f through Prefill and its prompt boundary Snapshot into Decode (1 private +
    // 1 reserved page) while vip_f and ord_f pause.
    s_fair.set_service_gate(vip_f, false, false).unwrap();
    s_fair.set_service_gate(ord_f, false, false).unwrap();
    s_fair.set_service_gate(fin_f, false, true).unwrap();
    let (pf_fin, _) = run_step_timed(&mut s_fair, &mut ff, 20);
    assert_eq!(pf_fin.kind, GraphKind::Prefill);
    assert_eq!(pf_fin.lanes[0].request, fin_f);
    complete_prompt_boundary_snapshot(&mut s_fair, fin_f, &mut ff);
    assert_eq!(s_fair.request(fin_f).unwrap().consumed_tokens, 1);
    assert_eq!(s_fair.request(fin_f).unwrap().private_pages.len(), 1);
    assert_eq!(s_fair.request(fin_f).unwrap().reserved_pages.len(), 1);
    assert_eq!(s_fair.free_page_count(), 0);

    // Unblock slot-0 VIP vip_f (need = 0, want = 1), slot-1 Ordinary ord_f, and fin_f together.
    s_fair.set_service_gate(vip_f, true, true).unwrap();
    s_fair.set_service_gate(ord_f, false, true).unwrap();
    let co_plan = s_fair.plan().unwrap();
    assert_eq!(co_plan.kind, GraphKind::Decode);
    assert_eq!(co_plan.lanes.len(), 3);
    ff += 1;
    let cf = Fence(ff);
    s_fair.commit(&co_plan, cf).unwrap();
    let mut crec = make_records(&s_fair, &co_plan, cf, 30);
    // Mark fin_f finished (status = 2) so complete releases fin_f's 1 reserved page into free_pages
    // on the exact step where ord_f crosses 126 -> 127 (need = 1) while vip_f has need = 0, want = 1.
    crec[fin_f.slot as usize].status = 2;
    let co_generated = s_fair.complete(cf, &crec, timing_ms(5)).unwrap();
    for g in &co_generated {
        let _ = s_fair.published_output(g.request, cf);
    }

    assert_eq!(s_fair.request(ord_f).unwrap().consumed_tokens, 127);
    assert_eq!(s_fair.request(vip_f).unwrap().consumed_tokens, 112);
    assert_eq!(s_fair.request(fin_f).unwrap().consumed_tokens, 2);
    assert_eq!(s_fair.request(fin_f).unwrap().phase, RequestPhase::Snapshot);
    assert_eq!(
        s_fair.stats().preemptions,
        0,
        "VIP lookahead must not steal the single freed page from a starved ordinary peer"
    );
    assert!(!s_fair.request(ord_f).unwrap().preempted());
    assert!(!s_fair.request(vip_f).unwrap().preempted());
    assert_eq!(s_fair.request(ord_f).unwrap().reserved_pages.len(), 1);
    assert!(s_fair.request(vip_f).unwrap().reserved_pages.is_empty());
    assert_eq!(s_fair.free_page_count(), 0);

    // Completing fin_f's terminal Snapshot and finishing fin_f frees its 1 partial private page as
    // genuine surplus: Stage 2 now grants it to VIP lookahead while ord_f keeps its mandatory page.
    let endpoint_captures_before = s_fair.stats().checkpoint_endpoint_captures;
    let publications_before = s_fair.stats().snapshot_publications;
    let (snap_fin, _) = run_step_timed(&mut s_fair, &mut ff, 40);
    assert_eq!(snap_fin.kind, GraphKind::Snapshot);
    assert_eq!(snap_fin.lanes[0].request, fin_f);
    assert_eq!(
        s_fair.stats().checkpoint_endpoint_captures,
        endpoint_captures_before + 1
    );
    assert_eq!(s_fair.request(fin_f).unwrap().phase, RequestPhase::Finishing);
    assert!(s_fair.request(vip_f).unwrap().reserved_pages.is_empty());
    assert_eq!(s_fair.request(ord_f).unwrap().reserved_pages.len(), 1);
    let cp_fin = s_fair
        .finish(fin_f)
        .unwrap()
        .expect("terminal checkpoint published for fin_f");
    assert_eq!(
        s_fair.stats().snapshot_publications,
        publications_before + 1
    );
    assert_eq!(s_fair.request(vip_f).unwrap().reserved_pages.len(), 1);
    assert_eq!(s_fair.request(ord_f).unwrap().reserved_pages.len(), 1);
    assert_eq!(s_fair.free_page_count(), 0);
    assert_eq!(s_fair.stats().preemptions, 0);
    let _ = cp_fin;
}

#[test]
fn two_bin_speculative_vip_priority_protects_deep_vip_over_faster_shallow_ordinary() {
    // Exercise 2-bin context stratification (<64K shallow bin 0 vs >=64K deep bin 1) in both
    // `add_candidate_for_spec_bin` (`require_mask`) and `packed_round_candidates_with_curves`
    // (`fixed_round_candidate` + `rank`): a deep VIP must never be dropped in favor of a faster
    // shallow ordinary cohort, while a shallow VIP may run in shallow bin 0 ahead of deep ordinary.
    let setup = |spec_shapes: &[(usize, usize)]| {
        let mut s = RequestScheduler::new(
            [9u8; 32],
            SchedulerLimits {
                max_active: 4,
                request_slots: 4,
                max_sequence_tokens: 131_072,
                prefill_chunk_size: 64,
                pages: 64,
                snapshots: 8,
            },
            SchedulerCapabilities {
                completion_token_capacity: 8,
                vocabulary: 32_000,
                page_tokens: 64,
                vision: crate::model::VisionCapabilities::disabled(),
                draft_pages_per_request: 0,
                completion_inputs: vec![],
                async_grammar_graphs: vec![],
                speculative_allocations: vec![],
                state_rows_per_request: None,
                core_parameters: vec![],
            },
        )
        .unwrap();
        let mut graphs = standard_graphs(4, &[64], &[64]);
        graphs.push(graph(GraphKind::Speculative, 1, 4, 0, 4, 3, 10));
        graphs.push(graph(GraphKind::Speculative, 2, 4, 0, 8, 3, 25));
        s.measured_graph_durations(&graphs).unwrap();
        s.enable_speculation(&[1, 4]).unwrap();
        s.speculative_graphs(spec_shapes).unwrap();
        s.advance_to(10 * MS).unwrap();

        let ord_shallow = s.admit(prompt_spec(1, 32, 32)).unwrap();
        let vip_deep = s.admit(prompt_spec(2, 32, 32)).unwrap();
        let mut fence = 0u64;
        for _ in 0..8 {
            if s.request(ord_shallow).unwrap().phase == RequestPhase::Decode
                && s.request(vip_deep).unwrap().phase == RequestPhase::Decode
            {
                break;
            }
            let _ = run_step_timed(&mut s, &mut fence, 5);
        }
        assert_eq!(s.request(ord_shallow).unwrap().phase, RequestPhase::Decode);
        assert_eq!(s.request(vip_deep).unwrap().phase, RequestPhase::Decode);

        let deep_pos = cost::SPEC_DEEP_CONTEXT_THRESHOLD;
        {
            let req = s.request_mut(vip_deep).unwrap();
            req.consumed_tokens = deep_pos;
            req.scheduled_consumed = deep_pos;
        }
        assert_eq!(
            cost::spec_context_bin_for_pos(s.request(vip_deep).unwrap().scheduled_consumed),
            1
        );
        assert_eq!(
            cost::spec_context_bin_for_pos(s.request(ord_shallow).unwrap().scheduled_consumed),
            0
        );
        // Observe fast shallow bin-0 (4ms) vs slower deep bin-1 (25ms) so bin-0 has strictly higher
        // throughput rate than bin-1 before testing VIP precedence.
        s.set_service_gate(vip_deep, false, false).unwrap();
        let (shallow_step, _) = run_step_timed(&mut s, &mut fence, 4);
        assert_eq!(shallow_step.kind, GraphKind::Speculative);
        s.set_service_gate(ord_shallow, false, false).unwrap();
        s.set_service_gate(vip_deep, true, true).unwrap();
        let (deep_step, _) = run_step_timed(&mut s, &mut fence, 25);
        assert_eq!(deep_step.kind, GraphKind::Speculative);
        s.set_service_gate(ord_shallow, false, true).unwrap();
        (s, ord_shallow, vip_deep)
    };

    // Batch-1 speculative: deep bin-1 VIP strictly beats 6x faster shallow bin-0 ordinary, and
    // flipping roles makes shallow bin-0 VIP strictly beat deep bin-1 ordinary.
    let (mut s1, ord_shallow, vip_deep) = setup(&[(1, 4)]);
    s1.set_service_gate(vip_deep, true, true).unwrap();
    s1.set_service_gate(ord_shallow, false, true).unwrap();
    let plan = s1.plan().expect("deep VIP must be planned on batch-1 speculative");
    assert_eq!(plan.kind, GraphKind::Speculative);
    assert_eq!(
        plan.lanes.iter().map(|l| l.request).collect::<Vec<_>>(),
        vec![vip_deep],
        "deep bin-1 VIP must strictly beat faster shallow bin-0 ordinary on batch-1 speculative"
    );

    s1.set_service_gate(vip_deep, false, true).unwrap();
    s1.set_service_gate(ord_shallow, true, true).unwrap();
    let plan_flip = s1.plan().expect("shallow VIP must be planned on batch-1 speculative");
    assert_eq!(plan_flip.kind, GraphKind::Speculative);
    assert_eq!(
        plan_flip.lanes.iter().map(|l| l.request).collect::<Vec<_>>(),
        vec![ord_shallow],
        "shallow bin-0 VIP must strictly beat deep bin-1 ordinary"
    );

    // Batch-2 speculative: 2-bin policy must never drop runnable deep VIP for a shallow-only
    // ordinary bin-0 cohort even though bin-0 is 6x faster.
    let (mut s2, ord_shallow2, vip_deep2) = setup(&[(1, 4), (2, 4)]);
    s2.set_service_gate(vip_deep2, true, true).unwrap();
    s2.set_service_gate(ord_shallow2, false, true).unwrap();
    let plan2 = s2.plan().expect("plan with batch-2 speculative");
    assert!(
        plan2.lanes.iter().any(|l| l.request == vip_deep2),
        "2-bin speculative selection must always include runnable deep VIP"
    );
}
