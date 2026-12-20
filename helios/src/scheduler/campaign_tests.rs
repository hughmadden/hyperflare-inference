/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Campaign regression tests for DSF-B001..DSF-B010 (helios scheduler/cost/speculation/metrics/prefix).
//! These tests are intentionally written as behaviour-revealing baselines: each `tNNN_*` test
//! exercises the pre-fix invariant and records honestly whether the invariant already holds.

use super::*;
use crate::execution::{
    ExecutionTiming, GraphDescriptor, GraphKind, PrefixAllocation, SamplingMode, TokenVector,
};
use super::cost::ActionCosts;
use super::policy::Candidate;
use std::panic::AssertUnwindSafe;

const MS: u64 = 1_000_000;
type TestResult = std::result::Result<(), String>;

// ---------------------------------------------------------------------------
// Shared test helpers
// ---------------------------------------------------------------------------

fn gpu_time(ns: u64) -> ExecutionTiming {
    let mut gpu_ns = [None; 16];
    gpu_ns[0] = Some(ns);
    ExecutionTiming { gpu_ns, ..Default::default() }
}

fn campaign_engine(active: usize, speculative: bool) -> RequestScheduler {
    let mut s = RequestScheduler::new(
        [7; 32],
        SchedulerLimits {
            max_active: active,
            request_slots: active.next_power_of_two(),
            max_sequence_tokens: 8192,
            prefill_chunk_size: 512,
            pages: 1024,
            snapshots: 256,
        },
        SchedulerCapabilities {
            completion_token_capacity: 16,
            vocabulary: 1024,
            page_tokens: 64,
            vision: crate::model::VisionCapabilities::disabled(),
            draft_pages_per_request: 0,
            completion_inputs: vec![],
            speculative_allocations: vec![],
            state_rows_per_request: None,
            core_parameters: vec![],
        },
    )
    .unwrap();
    let mut graphs = super::tests::duration_graphs(active);
    for g in &mut graphs {
        g.estimated_duration_ns = match g.kind {
            GraphKind::Prefill => (g.token_capacity as u64 / 64 + 1) * MS,
            GraphKind::Decode => MS + (g.batch_capacity as u64 - 1) * MS / 4,
            GraphKind::Speculative => {
                MS + (g.batch_capacity as u64 - 1) * MS / 4
                    + (g.token_capacity as u64 - 1) * MS / 2
            }
            _ => MS / 10,
        };
    }
    s.measured_graph_durations(&graphs).unwrap();
    if speculative {
        s.enable_speculation(&[1, 2, 4, 8]).unwrap();
    }
    s
}

fn spec_request(prompt: Vec<u32>, max_new: u32) -> RequestSpec {
    RequestSpec {
        prompt,
        message_boundaries: vec![],
        conditioning: vec![],
        max_new_tokens: max_new,
        grammar_constrained: false,
        prompt_logprobs: false,
        growable_output: false,
        preserve_message_anchor: false,
    }
}

fn add_req(s: &mut RequestScheduler, id: u32, prompt: usize, output: u32) -> RequestHandle {
    s.admit(spec_request(vec![id; prompt], output)).unwrap()
}

fn add_seq(s: &mut RequestScheduler, start: u32, prompt: usize, output: u32) -> RequestHandle {
    let tokens = (start..start + prompt as u32).collect();
    s.admit(spec_request(tokens, output)).unwrap()
}

fn request_records(
    s: &RequestScheduler,
    plan: &ScheduledPlan,
    fence: Fence,
    accepted: usize,
) -> Vec<CompletionRecord> {
    let mut records = vec![CompletionRecord::default(); s.limits.request_capacity()];
    for (row, lane) in plan.lanes.iter().enumerate() {
        let kind = plan.lane_kind(row);
        let Ok(r) = s.request(lane.request) else { continue; };
        let count = match kind {
            GraphKind::Prefill | GraphKind::TerminalPrefill => {
                usize::from(r.consumed_tokens + lane.tokens as u64 == r.prompt_tokens as u64)
            }
            GraphKind::Resume | GraphKind::Decode => 1,
            GraphKind::Speculative => lane.tokens.min(accepted + 1),
            _ => 0,
        };
        let consumed = if kind == GraphKind::Speculative {
            r.consumed_tokens + count as u64
        } else {
            lane.start_position + lane.tokens as u64
        };
        let generated = r.generated_tokens + count as u32;
        let mut record = CompletionRecord {
            generation: lane.request.generation as i64,
            submission_sequence: fence.0 as i64,
            consumed_tokens: consumed as i64,
            generated_tokens: generated as i64,
            token_id: if count == 0 { -1 } else { 99 },
            status: if count > 0 && generated == r.max_new_tokens { 2 } else { 1 },
            ..Default::default()
        };
        if kind == GraphKind::Speculative {
            let mut tokens = vec![-1; 16];
            tokens[..count].fill(99);
            record.vector = Some(TokenVector {
                emitted_count: count as i64,
                offered_drafts: (plan.token_capacity - 1) as i64,
                accepted_drafts: (count - 1) as i64,
                verification_width: plan.token_capacity as i64,
                draft_cache_consumed: -1,
                tokens,
                ..Default::default()
            });
        }
        records[lane.request.slot as usize] = record;
    }
    records
}

fn finish_idle(s: &mut RequestScheduler) {
    let finished: Vec<_> = s
        .slots
        .iter()
        .filter_map(|slot| slot.request.as_ref())
        .filter(|r| r.phase == RequestPhase::Finishing && r.pending == 0)
        .map(|r| r.handle)
        .collect();
    for h in finished {
        s.finish(h).unwrap();
    }
}

fn complete_timed(
    s: &mut RequestScheduler,
    plan: &ScheduledPlan,
    fence: Fence,
    accepted: usize,
    publish: bool,
    timing: ExecutionTiming,
) {
    let records = request_records(s, plan, fence, accepted);
    let output = s.complete(fence, &records, timing).unwrap();
    if publish {
        for token in output {
            s.published_output(token.request, fence).unwrap();
        }
    }
    finish_idle(s);
}

fn step_round(s: &mut RequestScheduler, accepted: usize) -> ScheduledPlan {
    let plan = s.plan().expect("runnable trace must make progress");
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    s.advance_to(s.now_ns + plan.estimated_duration_ns()).unwrap();
    complete_timed(
        s,
        &plan,
        fence,
        accepted,
        true,
        gpu_time(plan.estimated_duration_ns()),
    );
    plan
}

fn ready(s: &mut RequestScheduler, handles: &[RequestHandle]) {
    for _ in 0..200 {
        if handles
            .iter()
            .all(|h| s.request(*h).unwrap().phase == RequestPhase::Decode)
        {
            return;
        }
        step_round(s, 0);
    }
    panic!("requests did not reach decode");
}

fn initialize_handle(s: &mut RequestScheduler, handle: RequestHandle) {
    let plan = s.phase_plan(GraphKind::Init, Some(handle));
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    let records = state_records_local(s, &plan, fence);
    s.complete(fence, &records, Default::default()).unwrap();
}

fn state_records_local(
    s: &RequestScheduler,
    plan: &ScheduledPlan,
    fence: Fence,
) -> Vec<CompletionRecord> {
    let mut records = vec![CompletionRecord::default(); s.limits.request_capacity()];
    for lane in &plan.lanes {
        let r = s.request(lane.request).unwrap();
        records[lane.request.slot as usize] = CompletionRecord {
            generation: lane.request.generation as i64,
            submission_sequence: fence.0 as i64,
            consumed_tokens: r.consumed_tokens as i64,
            generated_tokens: r.generated_tokens as i64,
            token_id: -1,
            status: 1,
            ..Default::default()
        };
    }
    records
}

fn set_cost(s: &mut RequestScheduler, kind: GraphKind, batch: usize, capacity: usize, nanos: u64) {
    let step = ScheduledStep {
        draft_tokens: if kind == GraphKind::Speculative { capacity - 1 } else { 0 },
        packed_token_capacity: if kind == GraphKind::Speculative { batch * capacity } else { 0 },
        kind,
        batch_capacity: batch,
        token_capacity: capacity,
        mixed: None,
        lanes: Vec::new(),
        requires_feedback: false,
    };
    s.costs.set_measured(&step, nanos);
}

/// Runs independent sub-cases and reports every baseline failure instead of stopping at the first.
fn run_cases(cases: Vec<(&'static str, Box<dyn FnOnce() -> TestResult>)>) {
    let mut failures = Vec::new();
    for (name, case) in cases {
        match std::panic::catch_unwind(AssertUnwindSafe(case)) {
            Ok(Ok(())) => {}
            Ok(Err(error)) => failures.push(format!("[{name}] {error}")),
            Err(payload) => {
                let message = payload
                    .downcast_ref::<&str>()
                    .map(|value| (*value).to_string())
                    .or_else(|| payload.downcast_ref::<String>().cloned())
                    .unwrap_or_else(|| "panic".to_string());
                failures.push(format!("[{name}] panicked: {message}"));
            }
        }
    }
    assert!(failures.is_empty(), "sub-case failures:\n{}", failures.join("\n"));
}

fn finish_prompt_checkpoint(
    s: &mut RequestScheduler,
    prompt: Vec<u32>,
    max_new: u32,
) -> Option<CheckpointId> {
    let handle = s.admit(spec_request(prompt, max_new)).unwrap();
    finish_admitted_prompt(s, handle, max_new)
}

fn finish_prompt_checkpoint_with_salt(
    s: &mut RequestScheduler,
    prompt: Vec<u32>,
    max_new: u32,
    cache_salt: Option<&str>,
) -> Option<CheckpointId> {
    let spec = spec_request(prompt, max_new);
    let plan = s
        .plan_admission_with_core_parameters_and_salt(&spec, &Default::default(), cache_salt)
        .unwrap();
    let handle = s.admit_planned(spec, plan, None).unwrap().handle;
    finish_admitted_prompt(s, handle, max_new)
}

fn finish_admitted_prompt(
    s: &mut RequestScheduler,
    handle: RequestHandle,
    max_new: u32,
) -> Option<CheckpointId> {
    initialize_handle(s, handle);
    let prefill = s.plan().unwrap();
    assert!(
        matches!(prefill.kind, GraphKind::Prefill | GraphKind::TerminalPrefill),
        "expected prefill plan, got {:?}",
        prefill.kind
    );
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&prefill, fence).unwrap();
    let req = s.request(handle).unwrap();
    let prompt_tokens = req.prompt_tokens as i64;
    let generated = i64::from(max_new > 0);
    let status = if max_new <= 1 { 2 } else { 1 };
    let record = CompletionRecord {
        generation: handle.generation as i64,
        submission_sequence: fence.0 as i64,
        consumed_tokens: prompt_tokens,
        generated_tokens: generated,
        token_id: if generated > 0 { 99 } else { -1 },
        status,
        ..Default::default()
    };
    let mut records = vec![CompletionRecord::default(); s.limits.request_capacity()];
    records[handle.slot as usize] = record.clone();
    let output = s.complete(fence, &records, Default::default()).unwrap();
    for token in output {
        s.published_output(token.request, fence).unwrap();
    }
    // Terminal snapshot publishes the prompt endpoint as a GPU checkpoint.
    let plan = s.phase_plan(GraphKind::Snapshot, Some(handle));
    assert_eq!(plan.kind, GraphKind::Snapshot);
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    let records = state_records_local(s, &plan, fence);
    s.complete(fence, &records, Default::default()).unwrap();
    s.finish(handle).unwrap()
}

// ---------------------------------------------------------------------------
// DSF-B001 / T001: pipelined errored request resurrection and forecast pollution
// ---------------------------------------------------------------------------

fn t001_make_scheduler() -> RequestScheduler {
    let mut s = RequestScheduler::new(
        [9; 32],
        SchedulerLimits {
            request_slots: 2,
            max_active: 2,
            max_sequence_tokens: 4096,
            prefill_chunk_size: 512,
            pages: 256,
            snapshots: 8,
        },
        SchedulerCapabilities {
            completion_token_capacity: 16,
            vocabulary: 1024,
            page_tokens: 64,
            vision: crate::model::VisionCapabilities::disabled(),
            draft_pages_per_request: 0,
            completion_inputs: vec![],
            speculative_allocations: vec![],
            state_rows_per_request: None,
            core_parameters: vec![],
        },
    )
    .unwrap();
    let graphs = super::tests::duration_graphs(2);
    s.measured_graph_durations(&graphs).unwrap();
    s
}

fn t001_records(
    handle: RequestHandle,
    fence: u64,
    consumed: i64,
    generated: i64,
    token: i64,
    status: i64,
) -> Vec<CompletionRecord> {
    let mut records = vec![CompletionRecord::default(); 4];
    records[handle.slot as usize] = CompletionRecord {
        generation: handle.generation as i64,
        submission_sequence: fence as i64,
        consumed_tokens: consumed,
        generated_tokens: generated,
        token_id: token,
        status,
        error_code: 0,
        ..Default::default()
    };
    records
}

fn t001_single_lane_packed_engine(page_tokens: usize) -> RequestScheduler {
    let mut scheduler = {
        let mut s = RequestScheduler::new(
            [7; 32],
            SchedulerLimits {
                max_active: 1,
                request_slots: 1,
                max_sequence_tokens: 8192,
                prefill_chunk_size: 512,
                pages: 1024,
                snapshots: 256,
            },
            SchedulerCapabilities {
                completion_token_capacity: 16,
                vocabulary: 1024,
                page_tokens,
                vision: crate::model::VisionCapabilities::disabled(),
                draft_pages_per_request: 0,
                completion_inputs: vec![],
                speculative_allocations: vec![],
                state_rows_per_request: None,
                core_parameters: vec![],
            },
        )
        .unwrap();
        let mut graphs = super::tests::duration_graphs(1);
        for g in &mut graphs {
            g.estimated_duration_ns = match g.kind {
                GraphKind::Prefill => (g.token_capacity as u64 / 64 + 1) * MS,
                GraphKind::Decode => MS,
                GraphKind::Speculative => MS,
                _ => MS / 10,
            };
        }
        s.measured_graph_durations(&graphs).unwrap();
        s.enable_speculation(&[1, 2, 4, 8]).unwrap();
        s
    };
    scheduler.enable_speculation(&[1, 8]).unwrap();
    let mut graphs = super::tests::duration_graphs(1);
    for graph in &mut graphs {
        graph.estimated_duration_ns = 10 * MS;
    }
    graphs.push(GraphDescriptor {
        output_bindings: vec![],
        tuned_bindings: vec![],
        confidence_width: 7,
        name: "speculative-b1-d7-w8-p3".into(),
        kind: GraphKind::Speculative,
        sampling_mode: SamplingMode::General,
        draft_tokens: 7,
        handle: 1,
        batch_capacity: 1,
        token_capacity: 8,
        packed_token_capacity: 3,
        prefill_capacity: 0,
        estimated_duration_ns: MS,
        input_bindings: vec![],
    });
    scheduler.measured_graph_durations(&graphs).unwrap();
    scheduler.capabilities.speculative_allocations =
        vec![(1, 7, 8, 3, PrefixAllocation::Gpu)];
    scheduler
}

fn t001_packed_records(
    scheduler: &RequestScheduler,
    plan: &ScheduledPlan,
    fence: Fence,
    accepted: usize,
) -> Vec<CompletionRecord> {
    let mut records = request_records(scheduler, plan, fence, accepted);
    for lane in &plan.lanes {
        records[lane.request.slot as usize].vector.as_mut().unwrap().offered_drafts =
            lane.tokens.min(plan.packed_token_capacity).saturating_sub(1) as i64;
    }
    records
}

#[test]
fn t001_pipelined_errored_request_drains_without_resurrection_or_forecast_pollution() {
    let cases: Vec<(&'static str, Box<dyn FnOnce() -> TestResult>)> = vec![
        (
            "pipelined-errored-prefill",
            Box::new(|| {
                for (frame2_status, frame2_generated, frame2_token, frame2_err) in
                    [(1, 0i64, -1i64, 0i64), (2, 1, 99, 0), (3, 0, -1, 42)]
                {
                    let mut s = t001_make_scheduler();
                    let h = s.admit(super::tests::spec(2560, 8)).unwrap();
                    let init_plan = s.plan().unwrap();
                    assert_eq!(init_plan.kind, GraphKind::Init);
                    s.commit(&init_plan, Fence(1)).unwrap();
                    s.complete(Fence(1), &t001_records(h, 1, 0, 0, -1, 1), Default::default())
                        .unwrap();

                    let chunk0 = s.plan().unwrap();
                    assert_eq!(chunk0.kind, GraphKind::Prefill);
                    assert_eq!(chunk0.lanes[0].start_position, 0);
                    s.commit(&chunk0, Fence(2)).unwrap();

                    let chunk1 = s
                        .plan()
                        .expect("non-terminal Prefill chunk 0 must pipeline chunk 1");
                    assert_eq!(chunk1.kind, GraphKind::Prefill);
                    let chunk1_end =
                        (chunk1.lanes[0].start_position + chunk1.lanes[0].tokens as u64) as i64;
                    s.commit(&chunk1, Fence(3)).unwrap();
                    assert_eq!(s.request(h).unwrap().pending, 2);
                    let frozen_consumed = s.request(h).unwrap().consumed_tokens;
                    let frozen_generated = s.request(h).unwrap().generated_tokens;
                    let frozen_prefill = s.request(h).unwrap().accounting.committed_prefill_tokens;
                    let frozen_output = s.request(h).unwrap().accounting.committed_output_tokens;

                    let mut err_rec = t001_records(h, 2, 0, 0, -1, 3);
                    err_rec[h.slot as usize].error_code = 7;
                    let out_err = s.complete(Fence(2), &err_rec, Default::default()).unwrap();
                    assert!(out_err.is_empty());
                    assert_eq!(s.request(h).unwrap().phase, RequestPhase::Finishing);
                    assert_eq!(s.request(h).unwrap().error_code, Some(7));
                    assert_eq!(s.request(h).unwrap().pending, 1);

                    let consumed = if frame2_status == 3 { 0 } else { chunk1_end };
                    let mut rec2 = t001_records(
                        h,
                        3,
                        consumed,
                        frame2_generated,
                        frame2_token,
                        frame2_status,
                    );
                    rec2[h.slot as usize].error_code = frame2_err;
                    let out2 = s.complete(Fence(3), &rec2, Default::default()).map_err(|e| {
                        format!("draining pipelined Prefill status={frame2_status} failed: {e}")
                    })?;
                    assert!(
                        out2.is_empty(),
                        "errored request emitted tokens on frame2_status={frame2_status}"
                    );
                    let req = s.request(h).unwrap();
                    assert_eq!(
                        req.phase,
                        RequestPhase::Finishing,
                        "status={frame2_status} resurrected errored request to {:?}",
                        req.phase
                    );
                    assert_eq!(
                        req.error_code,
                        Some(7),
                        "first error_code overwritten on status={frame2_status}: {:?}",
                        req.error_code
                    );
                    assert_eq!(req.consumed_tokens, frozen_consumed);
                    assert_eq!(req.generated_tokens, frozen_generated);
                    assert_eq!(req.pending, 0);
                    assert_eq!(req.accounting.committed_prefill_tokens, frozen_prefill);
                    assert_eq!(req.accounting.committed_output_tokens, frozen_output);
                    assert_eq!(s.finish(h).unwrap(), None);
                    s.assert_idle().unwrap();
                }
                Ok(())
            }),
        ),
        (
            "pipelined-errored-decode",
            Box::new(|| {
                for (frame2_status, gen_delta, tok_id) in
                    [(1, 2i64, 42i64), (1, 0i64, -1i64), (2, 2i64, 42i64)]
                {
                    let mut s = campaign_engine(1, false);
                    let h = add_req(&mut s, 1, 64, 16);
                    ready(&mut s, &[h]);
                    let frozen_consumed = s.request(h).unwrap().consumed_tokens;
                    let frozen_generated = s.request(h).unwrap().generated_tokens;
                    let frozen_prefill = s.request(h).unwrap().accounting.committed_prefill_tokens;
                    let frozen_output = s.request(h).unwrap().accounting.committed_output_tokens;

                    let frame1 = s.plan().unwrap();
                    assert_eq!(frame1.kind, GraphKind::Decode);
                    let f1 = Fence(s.submitted.0 + 1);
                    s.commit(&frame1, f1).unwrap();
                    let frame2 = s.plan().unwrap();
                    assert_eq!(frame2.kind, GraphKind::Decode);
                    let f2 = Fence(s.submitted.0 + 1);
                    s.commit(&frame2, f2).unwrap();
                    assert_eq!(s.request(h).unwrap().pending, 2);

                    let mut rec1 = request_records(&s, &frame1, f1, 0);
                    let r1 = &mut rec1[h.slot as usize];
                    r1.status = 3;
                    r1.error_code = 7;
                    r1.consumed_tokens = frozen_consumed as i64;
                    r1.generated_tokens = frozen_generated as i64;
                    r1.token_id = -1;
                    let out1 = s.complete(f1, &rec1, gpu_time(MS)).unwrap();
                    assert!(out1.is_empty());
                    assert_eq!(s.request(h).unwrap().phase, RequestPhase::Finishing);
                    assert_eq!(s.request(h).unwrap().error_code, Some(7));
                    assert_eq!(s.request(h).unwrap().pending, 1);

                    let mut rec2 = request_records(&s, &frame2, f2, 0);
                    let r2 = &mut rec2[h.slot as usize];
                    r2.status = frame2_status;
                    r2.error_code = 0;
                    r2.consumed_tokens = (frame2.lanes[0].start_position
                        + frame2.lanes[0].tokens as u64) as i64;
                    r2.generated_tokens = frozen_generated as i64 + gen_delta;
                    r2.token_id = tok_id;
                    let out2 = s
                        .complete(f2, &rec2, gpu_time(MS))
                        .map_err(|e| {
                            format!("draining pipelined Decode status={frame2_status} failed: {e}")
                        })?;
                    assert!(out2.is_empty(), "errored decode emitted tokens");
                    let req = s.request(h).unwrap();
                    assert_eq!(
                        req.phase,
                        RequestPhase::Finishing,
                        "status={frame2_status} resurrected decode request to {:?}",
                        req.phase
                    );
                    assert_eq!(req.error_code, Some(7));
                    assert_eq!(req.consumed_tokens, frozen_consumed);
                    assert_eq!(req.generated_tokens, frozen_generated);
                    assert_eq!(req.pending, 0);
                    assert_eq!(req.accounting.committed_prefill_tokens, frozen_prefill);
                    assert_eq!(req.accounting.committed_output_tokens, frozen_output);
                    s.assert_idle().unwrap();
                }
                Ok(())
            }),
        ),
        (
            "pipelined-errored-speculative-forecast",
            Box::new(|| {
                for (frame2_status, vec_emitted, accepted_drafts, counter_delta) in
                    [(1, 2i64, 1i64, 4i64), (2, 2, 1, 4), (1, 0, 0, 0)]
                {
                    let mut s = t001_single_lane_packed_engine(64);
                    let h = add_req(&mut s, 5, 64, 16);
                    ready(&mut s, &[h]);
                    let frozen_consumed = s.request(h).unwrap().consumed_tokens;
                    let frozen_generated = s.request(h).unwrap().generated_tokens;
                    let pre_error_prefix = s.request(h).unwrap().prefix();

                    let frame1 = s.plan().unwrap();
                    assert_eq!(frame1.kind, GraphKind::Speculative);
                    let f1 = Fence(s.submitted.0 + 1);
                    s.commit(&frame1, f1).unwrap();
                    let frame2 = s.plan().unwrap();
                    assert_eq!(frame2.kind, GraphKind::Speculative);
                    let f2 = Fence(s.submitted.0 + 1);
                    s.commit(&frame2, f2).unwrap();
                    assert_eq!(s.request(h).unwrap().pending, 2);

                    let mut rec1 = t001_packed_records(&s, &frame1, f1, 0);
                    let r1 = &mut rec1[h.slot as usize];
                    r1.status = 3;
                    r1.error_code = 7;
                    r1.consumed_tokens = frozen_consumed as i64;
                    r1.generated_tokens = frozen_generated as i64;
                    r1.token_id = -1;
                    {
                        let v1 = r1.vector.as_mut().unwrap();
                        v1.emitted_count = 0;
                        v1.accepted_drafts = 0;
                        v1.tokens.fill(-1);
                    }
                    let out1 = s
                        .complete_packed_round(f1, &rec1, gpu_time(MS), &[vec![0.5; 15]])
                        .unwrap();
                    assert!(out1.is_empty());
                    assert_eq!(s.request(h).unwrap().error_code, Some(7));
                    assert_eq!(s.request(h).unwrap().phase, RequestPhase::Finishing);

                    let pop_before = s.forecasts.population.clone();

                    let mut rec2 = t001_packed_records(&s, &frame2, f2, accepted_drafts as usize);
                    let r2 = &mut rec2[h.slot as usize];
                    r2.status = frame2_status;
                    r2.error_code = 0;
                    r2.consumed_tokens = frozen_consumed as i64 + counter_delta;
                    r2.generated_tokens = frozen_generated as i64 + counter_delta;
                    {
                        let v2 = r2.vector.as_mut().unwrap();
                        v2.emitted_count = vec_emitted;
                        v2.accepted_drafts = accepted_drafts;
                        if vec_emitted == 0 {
                            v2.tokens.fill(-1);
                            r2.token_id = -1;
                        } else {
                            r2.token_id = v2.tokens[vec_emitted as usize - 1];
                        }
                    }
                    let out2 = s
                        .complete_packed_round(f2, &rec2, gpu_time(MS), &[vec![0.95; 15]])
                        .map_err(|e| {
                            format!(
                                "draining pipelined Speculative status={frame2_status} failed: {e}"
                            )
                        })?;
                    assert!(out2.is_empty(), "errored speculative frame emitted tokens");
                    let req = s.request(h).unwrap();
                    assert_eq!(
                        req.phase,
                        RequestPhase::Finishing,
                        "speculative status={frame2_status} resurrected request to {:?}",
                        req.phase
                    );
                    assert_eq!(req.error_code, Some(7));
                    assert_eq!(req.consumed_tokens, frozen_consumed);
                    assert_eq!(req.generated_tokens, frozen_generated);
                    assert_eq!(req.pending, 0);
                    assert_eq!(req.acceptance.rounds(), 0);
                    assert_eq!(
                        s.forecasts.population, pop_before,
                        "draining errored speculative lane polluted forecast population"
                    );
                    assert_eq!(s.finish(h).unwrap(), pre_error_prefix);
                    s.assert_idle().unwrap();
                }
                Ok(())
            }),
        ),
    ];
    run_cases(cases);
}

// ---------------------------------------------------------------------------
// DSF-B002 / T002: post-TTL partial prefill extrapolation and strata
// ---------------------------------------------------------------------------

fn t002_graph(name: &str, kind: GraphKind, capacity: usize) -> GraphDescriptor {
    GraphDescriptor {
        output_bindings: vec![],
        tuned_bindings: vec![],
        confidence_width: 0,
        draft_tokens: 0,
        packed_token_capacity: 0,
        name: name.into(),
        kind,
        sampling_mode: SamplingMode::General,
        handle: 1,
        batch_capacity: 1,
        token_capacity: capacity,
        prefill_capacity: 0,
        estimated_duration_ns: 0,
        input_bindings: vec![],
    }
}

fn t002_step(kind: GraphKind, capacity: usize, work: usize, start_position: u64) -> ScheduledStep {
    ScheduledStep {
        draft_tokens: 0,
        kind,
        batch_capacity: 1,
        token_capacity: capacity,
        packed_token_capacity: 0,
        mixed: None,
        lanes: vec![ScheduledLane {
            request: RequestHandle { slot: 0, generation: 1 },
            start_position,
            tokens: work,
        }],
        requires_feedback: false,
    }
}

fn t002_spec_graph(width: usize) -> GraphDescriptor {
    GraphDescriptor {
        output_bindings: vec![],
        tuned_bindings: vec![],
        confidence_width: width - 1,
        draft_tokens: width - 1,
        packed_token_capacity: width,
        name: format!("b1w{width}"),
        kind: GraphKind::Speculative,
        sampling_mode: SamplingMode::General,
        handle: 1,
        batch_capacity: 1,
        token_capacity: width,
        prefill_capacity: 0,
        estimated_duration_ns: 0,
        input_bindings: vec![],
    }
}

fn t002_spec_step(width: usize) -> ScheduledStep {
    ScheduledStep {
        draft_tokens: width - 1,
        kind: GraphKind::Speculative,
        batch_capacity: 1,
        token_capacity: width,
        packed_token_capacity: width,
        mixed: None,
        lanes: vec![],
        requires_feedback: false,
    }
}

#[test]
fn t002_post_ttl_partial_prefill_caps_extrapolation_and_splits_low_fill_strata() {
    let cases: Vec<(&'static str, Box<dyn FnOnce() -> TestResult>)> = vec![
        (
            "post-ttl-partial-prefill-cap",
            Box::new(|| {
                let ttl = PolicyConfig::default().estimate_ttl_ns;
                let graphs = vec![
                    t002_graph("p256", GraphKind::Prefill, 256),
                    t002_graph("t4096", GraphKind::TerminalPrefill, 4096),
                ];
                let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
                costs.advance_to(1_000, ttl);
                costs.observe(
                    &t002_step(GraphKind::Prefill, 256, 256, 0),
                    gpu_time(85 * MS),
                );
                let full = costs
                    .prefill_duration(GraphKind::Prefill, 256, 256, 0)
                    .ok_or("missing full prediction")?;
                if full.abs_diff(85 * MS) > MS {
                    return Err(format!("full baseline setup expected ~85 ms, got {full} ns"));
                }
                costs.advance_to(ttl + 2_000, ttl);
                costs.observe(
                    &t002_step(GraphKind::Prefill, 256, 142, 0),
                    gpu_time(82_400_000),
                );
                let pred = costs
                    .prefill_duration(GraphKind::Prefill, 256, 256, 0)
                    .ok_or("missing post-TTL prediction")?;
                if pred > 86 * MS {
                    return Err(format!(
                        "post-TTL partial 142/256 at 82.4 ms extrapolated Prefill:256 to {pred} ns (>86 ms); expected cap near 85 ms full baseline"
                    ));
                }
                Ok(())
            }),
        ),
        (
            "tiny-tail-medium-partial-strata",
            Box::new(|| {
                let ttl = PolicyConfig::default().estimate_ttl_ns;
                let graphs = vec![t002_graph("p256", GraphKind::Prefill, 256)];
                let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
                costs.advance_to(1_000, ttl);
                costs.observe(
                    &t002_step(GraphKind::Prefill, 256, 256, 0),
                    gpu_time(85 * MS),
                );
                costs.advance_to(ttl + 2_000, ttl);
                // Tiny tail u=0.0625 and medium partial u=0.25; with only 2 fill strata these
                // collide in one bucket, while post-TTL cap should hold the 85 ms baseline.
                costs.observe(
                    &t002_step(GraphKind::Prefill, 256, 16, 0),
                    gpu_time(10 * MS),
                );
                costs.observe(
                    &t002_step(GraphKind::Prefill, 256, 64, 0),
                    gpu_time(30 * MS),
                );
                let pred = costs
                    .prefill_duration(GraphKind::Prefill, 256, 256, 0)
                    .ok_or("missing prediction")?;
                if !(84 * MS..=88 * MS).contains(&pred) {
                    return Err(format!(
                        "post-TTL 16/256 (10 ms) + 64/256 (30 ms) predicted Prefill:256 {pred} ns; expected capped near 85 ms baseline"
                    ));
                }
                Ok(())
            }),
        ),
        (
            "post-ttl-speculative-spike-hold",
            Box::new(|| {
                let ttl = PolicyConfig::default().estimate_ttl_ns;
                let graphs = vec![t002_spec_graph(8)];
                let mut costs = ActionCosts::prepared(&graphs, 8).unwrap();
                let step = t002_spec_step(8);
                let key = cost::Key::from_step(&step);
                costs.advance_to(1_000, ttl);
                costs.observe(&step, gpu_time(28 * MS));
                let confirmed_at = 1_000 + 10 * MS;
                costs.advance_to(confirmed_at, ttl);
                costs.observe(&step, gpu_time(28 * MS));
                let confirmed = costs.duration(GraphKind::Speculative, 1, 8);
                if confirmed != Some(28 * MS) {
                    return Err(format!("confirmed setup expected 28 ms, got {confirmed:?}"));
                }
                if costs.decode_duration_key(key, 0) != Some(28 * MS) {
                    return Err(format!(
                        "confirmed KV-aware lookup expected 28 ms, got {:?}",
                        costs.decode_duration_key(key, 0)
                    ));
                }
                // Isolated post-TTL 43% spike must be held at the confirmed 28 ms. Expiry is
                // relative to the preceding observation at confirmed_at.
                let first_probe = confirmed_at + ttl + 2_000;
                costs.advance_to(first_probe, ttl);
                if costs.is_fresh(key) {
                    return Err("first speculative probe clock is still within TTL".into());
                }
                costs.observe(&step, gpu_time(40 * MS));
                let held = costs.duration(GraphKind::Speculative, 1, 8);
                if held != Some(28 * MS) {
                    return Err(format!(
                        "isolated post-TTL speculative spike replaced confirmed 28 ms with {held:?}"
                    ));
                }
                if costs.decode_duration_key(key, 0) != Some(28 * MS) {
                    return Err(format!(
                        "isolated post-TTL spike changed KV-aware lookup to {:?}",
                        costs.decode_duration_key(key, 0)
                    ));
                }
                // A second consecutive post-TTL probe confirms the sustained slowdown.
                let second_probe = first_probe + ttl + 2_000;
                costs.advance_to(second_probe, ttl);
                if costs.is_fresh(key) {
                    return Err("second speculative probe clock is still within TTL".into());
                }
                costs.observe(&step, gpu_time(40 * MS));
                let sustained = costs.duration(GraphKind::Speculative, 1, 8);
                if sustained != Some(40 * MS) {
                    return Err(format!(
                        "second consecutive post-TTL probe should confirm 40 ms, got {sustained:?}"
                    ));
                }
                if costs.decode_duration_key(key, 0) != Some(40 * MS) {
                    return Err(format!(
                        "sustained post-TTL KV-aware lookup expected 40 ms, got {:?}",
                        costs.decode_duration_key(key, 0)
                    ));
                }
                Ok(())
            }),
        ),
        (
            "borrowed-context-slope-debiases-nonzero-context-baseline",
            Box::new(|| {
                let ttl = PolicyConfig::default().estimate_ttl_ns;
                let graphs = vec![
                    t002_graph("p2048", GraphKind::Prefill, 2048),
                    t002_graph("p4096", GraphKind::Prefill, 4096),
                ];
                let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
                costs.advance_to(1_000_000_000, ttl);
                // Larger peer: full 4096 at 100 ms (pos 0) and 420 ms (pos 65536, h=16),
                // giving a 20 ms per h context slope (10 ms per h borrowed by capacity 2048).
                costs.observe(
                    &t002_step(GraphKind::Prefill, 4096, 4096, 0),
                    gpu_time(100 * MS),
                );
                costs.observe(
                    &t002_step(GraphKind::Prefill, 4096, 4096, 65_536),
                    gpu_time(420 * MS),
                );
                // Smaller 2048 full-chunk observed only at pos 2048 (ctx bin 0, h=0.5) for 60 ms.
                costs.observe(
                    &t002_step(GraphKind::Prefill, 2048, 2048, 2048),
                    gpu_time(60 * MS),
                );
                let pos0 = costs
                    .prefill_duration(GraphKind::Prefill, 2048, 2048, 0)
                    .ok_or("missing debiased pos0 prediction")?;
                if !(54 * MS..=56 * MS).contains(&pos0) {
                    return Err(format!(
                        "borrowed context slope did not adjust intercept at pos 0: got {pos0} ns; expected ~55 ms from 60 ms observed at h=0.5"
                    ));
                }
                let pos_obs = costs
                    .prefill_duration(GraphKind::Prefill, 2048, 2048, 2048)
                    .ok_or("missing borrowed-context prediction at observed pos")?;
                if !(59 * MS..=61 * MS).contains(&pos_obs) {
                    return Err(format!(
                        "intercept-adjusted predictor changed observed nonzero-context cost: got {pos_obs} ns; expected ~60 ms"
                    ));
                }
                let affine = costs
                    .prefill_predictor(GraphKind::Prefill, 2048)
                    .ok_or("missing predictor")?
                    .full_chunk_affine();
                let expected_intercept = 55_000_000.0;
                let expected_slope = 10_000_000.0 / 4096.0;
                if (affine.intercept_ns - expected_intercept).abs() > 1_000_000.0
                    || (affine.slope_per_pos_ns - expected_slope).abs() > 10.0
                {
                    return Err(format!(
                        "full-chunk affine intercept/slope {:?} did not match debiased ~{expected_intercept}/{expected_slope}",
                        affine
                    ));
                }
                Ok(())
            }),
        ),
        (
            "mixed-borrowed-slope-preserves-measured-decode-only-cost",
            Box::new(|| {
                use crate::scheduler::MixedStep;
                let ttl = PolicyConfig::default().estimate_ttl_ns;
                let make_mixed = |name: &str, batch: usize, width: usize, prefill: usize| GraphDescriptor {
                    output_bindings: vec![],
                    tuned_bindings: vec![],
                    confidence_width: 0,
                    draft_tokens: 0,
                    packed_token_capacity: 0,
                    name: name.into(),
                    kind: GraphKind::Mixed,
                    sampling_mode: SamplingMode::General,
                    handle: 1,
                    batch_capacity: batch,
                    token_capacity: width,
                    prefill_capacity: prefill,
                    estimated_duration_ns: 0,
                    input_bindings: vec![],
                };
                let mixed_step = |batch: usize,
                                  width: usize,
                                  prefill: usize,
                                  prompt: Option<(usize, u64)>| ScheduledStep {
                    draft_tokens: 0,
                    kind: GraphKind::Mixed,
                    batch_capacity: batch,
                    token_capacity: width,
                    packed_token_capacity: 0,
                    mixed: Some(MixedStep {
                        prefill_capacity: prefill,
                        prefill_row: prompt.map(|_| 0),
                        speculative: width > 1,
                    }),
                    lanes: match prompt {
                        Some((tokens, start_position)) => vec![
                            ScheduledLane {
                                request: RequestHandle { slot: 0, generation: 1 },
                                start_position,
                                tokens,
                            },
                            ScheduledLane {
                                request: RequestHandle { slot: 1, generation: 1 },
                                start_position: 128,
                                tokens: width,
                            },
                        ],
                        None => vec![ScheduledLane {
                            request: RequestHandle { slot: 1, generation: 1 },
                            start_position: 128,
                            tokens: width,
                        }],
                    },
                    requires_feedback: true,
                };
                let graphs = vec![
                    make_mixed("m4-1-1024", 4, 1, 1024),
                    make_mixed("m4-1-512", 4, 1, 512),
                ];
                let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
                costs.advance_to(1_000_000, ttl);
                // Larger peer: decode-only 15 ms, full 100 ms at pos 0, 180 ms at pos 32768
                // (h=8), so the 512-token Mixed graph borrows 5 ms per h.
                costs.observe(&mixed_step(4, 1, 1024, None), gpu_time(15 * MS));
                costs.observe(&mixed_step(4, 1, 1024, Some((1024, 0))), gpu_time(100 * MS));
                costs.observe(
                    &mixed_step(4, 1, 1024, Some((1024, 32_768))),
                    gpu_time(180 * MS),
                );
                // Smaller Mixed graph: measured decode-only 10 ms and nonzero-context full
                // observation at pos 2048 (h=0.5) of 60 ms.
                costs.observe(&mixed_step(4, 1, 512, None), gpu_time(10 * MS));
                costs.observe(
                    &mixed_step(4, 1, 512, Some((512, 2048))),
                    gpu_time(60 * MS),
                );
                let decode_only = costs.mixed_duration(4, 1, 512, 0, 0);
                if decode_only != Some(10 * MS) {
                    return Err(format!(
                        "borrowed context slope corrupted measured decode-only Mixed pricing: got {decode_only:?}; expected 10 ms"
                    ));
                }
                let observed = costs.mixed_duration(4, 1, 512, 512, 2048);
                if observed != Some(60 * MS) {
                    return Err(format!(
                        "borrowed context slope changed observed nonzero-context Mixed cost: got {observed:?}; expected 60 ms"
                    ));
                }
                let pos0 = costs
                    .mixed_duration(4, 1, 512, 512, 0)
                    .ok_or("missing mixed pos0 prediction")?;
                if !(57 * MS..=58 * MS).contains(&pos0) {
                    return Err(format!(
                        "borrowed context slope pos0 expected ~57.5 ms, got {pos0} ns"
                    ));
                }
                let affine = costs
                    .mixed_entry(4, 1, 512)
                    .flatten()
                    .ok_or("missing mixed predictor")?
                    .full_chunk_affine();
                if (affine.intercept_ns - 57_500_000.0).abs() > 1_000.0
                    || (affine.slope_per_pos_ns - 5_000_000.0 / 4096.0).abs() > 10.0
                {
                    return Err(format!(
                        "mixed full-chunk affine did not preserve zero-fill anchor: {affine:?}"
                    ));
                }
                Ok(())
            }),
        ),
    ];
    run_cases(cases);
}

// ---------------------------------------------------------------------------
// DSF-B003 / T003: speculative acceptance UCB monotonicity and wakeup probe ranking
// ---------------------------------------------------------------------------

#[test]
fn t003_speculation_ucb_monotone_forgetting_and_wakeup_probe_value_rate() {
    let cases: Vec<(&'static str, Box<dyn FnOnce() -> TestResult>)> = vec![
        (
            "optimistic-curve-monotone-and-mean-bounded",
            Box::new(|| {
                let mut profile = speculation::AcceptanceProfile::new(8);
                for g in 0..16u32 {
                    profile.observe(g, 1, 0, true, None);
                }
                let ucb = profile.curve(16, true);
                let mean = profile.curve(16, false);
                if !(ucb[0] < 0.5) {
                    return Err(format!("depth 0 UCB did not drop: {ucb:?}"));
                }
                if ucb[1] > ucb[0] * 0.5 + 1e-12 {
                    return Err(format!(
                        "deeper conditional compounded to {:.4} instead of decaying from {:.4}: {ucb:?}",
                        ucb[1], ucb[0]
                    ));
                }
                if ucb[6] >= 0.02 {
                    return Err(format!("deep tail UCB did not decay geometrically: {ucb:?}"));
                }
                for depth in 0..ucb.len() {
                    if ucb[depth] + 1e-12 < mean[depth] {
                        return Err(format!(
                            "depth {depth}: optimistic {} < mean {}",
                            ucb[depth], mean[depth]
                        ));
                    }
                }
                // Mixture profile (saturated low depth 0, high deeper means) must keep
                // optimistic >= mean at every depth.
                let mut population = Vec::with_capacity(7);
                let mut prev = 0.30f32;
                population.push(prev);
                for _ in 1..7 {
                    prev *= 0.90;
                    population.push(prev);
                }
                let mut mixture = speculation::AcceptanceProfile::seeded(8, &population);
                let survival_depth0 = [0.30f32];
                for _ in 0..256 {
                    mixture.observe(0, 1, 0, true, Some(&survival_depth0));
                }
                let m = mixture.curve(0, false);
                let u = mixture.curve(0, true);
                for depth in 0..m.len() {
                    if u[depth] + 1e-12 < m[depth] {
                        return Err(format!(
                            "mixture depth {depth}: optimistic {} < mean {}",
                            u[depth], m[depth]
                        ));
                    }
                }
                // Accepted calibration contract (K3r B003): log-space pooling that keeps
                // optimistic conditionals non-increasing can lift the first conditional well
                // above the raw shallow UCB (0.49351 -> 0.76928 on this fixture). Pin the
                // documented pooled-envelope inflation explicitly instead of leaving it implicit.
                let expected_pooled = 0.769276259916437f64;
                if (u[0] - expected_pooled).abs() > 1e-6 {
                    return Err(format!(
                        "mixture pooled optimistic first conditional {:.6} deviated from documented 0.769276 inflation contract",
                        u[0]
                    ));
                }
                if !(u[0] > 0.74) {
                    return Err(format!(
                        "mixture pooled optimistic first conditional unexpectedly stayed near raw shallow UCB: {}",
                        u[0]
                    ));
                }

                // Per-depth conditional acceptance is the ratio of consecutive survival
                // probabilities. Optimistic conditionals must stay non-increasing; flooring the
                // UCB cap at a deeper higher mean must not let it rise.
                let conditionals = |curve: &[f64]| -> Vec<f64> {
                    let mut prev = 1.0f64;
                    curve
                        .iter()
                        .map(|&survival| {
                            let conditional = if prev > 1e-12 {
                                survival / prev
                            } else {
                                0.0
                            };
                            prev = survival;
                            conditional
                        })
                        .collect()
                };
                for (label, curve) in [
                    ("rejection-optimistic", &ucb),
                    ("mixture-optimistic", &u),
                ] {
                    let conditional = conditionals(curve);
                    for depth in 1..conditional.len() {
                        if conditional[depth] > conditional[depth - 1] + 1e-9 {
                            return Err(format!(
                                "{label} conditional acceptance increased at depth {depth}: {:.4} -> {:.4} ({conditional:?})",
                                conditional[depth - 1],
                                conditional[depth]
                            ));
                        }
                    }
                }
                Ok(())
            }),
        ),
        (
            "prefix-estimate-half-life-and-weight-cap",
            Box::new(|| {
                let estimate = speculation::PrefixEstimate::new(0.5, 0);
                let weight_32 = estimate.weight_at(32);
                if weight_32 > 1.0 + 1e-9 {
                    return Err(format!(
                        "PrefixEstimate weight_at(32)={weight_32:.4}; expected 32-token half-life (1.0)"
                    ));
                }
                let mut saturated = speculation::PrefixEstimate::new(0.5, 0);
                for _ in 0..256 {
                    saturated.observe(0.0, 0);
                }
                let mean = saturated.mean();
                let upper = saturated.upper(0);
                let expected_radius = (20.0f64.ln() / (2.0 * 40.0)).sqrt();
                if (upper - (mean + expected_radius)).abs() > 1e-9 {
                    return Err(format!(
                        "saturated UCB {upper:.4} does not match 40-weight cap radius {expected_radius:.4} around mean {mean:.4}"
                    ));
                }
                Ok(())
            }),
        ),
        (
            "width-one-wakeup-probe-ranks-by-optimistic-value-rate",
            Box::new(|| {
                let mut s = campaign_engine(1, true);
                s.configure_policy(PolicyConfig::throughput()).unwrap();
                let handle = add_req(&mut s, 1, 64, 4096);
                ready(&mut s, &[handle]);
                let generated = s.request(handle).unwrap().generated_tokens;
                for _ in 0..256 {
                    s.request_mut(handle)
                        .unwrap()
                        .acceptance
                        .observe(generated, 7, 0, true, None);
                }
                set_cost(&mut s, GraphKind::Speculative, 1, 1, 10 * MS);
                set_cost(&mut s, GraphKind::Speculative, 1, 2, 18 * MS);
                set_cost(&mut s, GraphKind::Speculative, 1, 4, 15 * MS);
                for width in [3, 5, 6, 7, 8] {
                    set_cost(&mut s, GraphKind::Speculative, 1, width, 30 * MS);
                }
                let (values, age_price, _) = s.lane_values(s.window_remaining().unwrap());
                let mut ordinary_candidates = Vec::new();
                s.candidates(&mut ordinary_candidates, &values, age_price);
                let ordinary_count = s.prune_padding(&mut ordinary_candidates);
                let ordinary = ordinary_candidates[..ordinary_count]
                    .iter()
                    .copied()
                    .max_by(|a, b| a.rate.compare(b.rate))
                    .ok_or("no ordinary candidate")?;
                assert_eq!(ordinary.kind, GraphKind::Speculative);
                assert_eq!((ordinary.draft_tokens, ordinary.capacity), (0, 1));
                let mut optimistic_candidates = Vec::new();
                s.packed_round_candidates(&mut optimistic_candidates, &values, age_price, true);
                if !optimistic_candidates
                    .iter()
                    .filter(|c| c.kind == GraphKind::Speculative && c.capacity > 1)
                    .all(|c| !c.rate.compare(ordinary.rate).is_gt())
                {
                    return Err("precondition failed: wider speculative rate > ordinary".into());
                }
                let probe = s
                    .acceptance_probe(ordinary, &values, age_price)
                    .ok_or("wakeup probe unexpectedly None")?;
                if probe.capacity != 4 {
                    return Err(format!(
                        "wakeup probe picked width {} instead of width 4 (highest optimistic ValueRate)",
                        probe.capacity
                    ));
                }
                let decode_ordinary = Candidate { kind: GraphKind::Decode, ..ordinary };
                if s.acceptance_probe(decode_ordinary, &values, age_price).is_some() {
                    return Err("non-speculative ordinary winner entered wakeup probe".into());
                }
                let wide_ordinary = Candidate { draft_tokens: 1, capacity: 2, ..ordinary };
                if s.acceptance_probe(wide_ordinary, &values, age_price).is_some() {
                    return Err("non-width-one ordinary entered wakeup probe".into());
                }
                let orig_max_new = s.request(handle).unwrap().max_new_tokens;
                s.request_mut(handle).unwrap().max_new_tokens = generated + 4;
                if s.acceptance_probe(ordinary, &values, age_price).map(|c| c.capacity) != Some(2) {
                    return Err("eligible_probe should permit width 2 under 4 remaining tokens".into());
                }
                s.request_mut(handle).unwrap().max_new_tokens = generated + 2;
                if s.acceptance_probe(ordinary, &values, age_price).is_some() {
                    return Err("eligible_probe allowed width >= remaining output tokens".into());
                }
                s.request_mut(handle).unwrap().max_new_tokens = orig_max_new;
                let orig_max_seq = s.limits.max_sequence_tokens;
                let consumed = s.request(handle).unwrap().scheduled_consumed as usize;
                s.limits.max_sequence_tokens = consumed + 4;
                if s.acceptance_probe(ordinary, &values, age_price).map(|c| c.capacity) != Some(2) {
                    return Err("eligible_probe should permit width 2 under 4 remaining sequence tokens".into());
                }
                s.limits.max_sequence_tokens = consumed + 2;
                if s.acceptance_probe(ordinary, &values, age_price).is_some() {
                    return Err("eligible_probe allowed width >= remaining sequence tokens".into());
                }
                s.limits.max_sequence_tokens = orig_max_seq;
                set_cost(&mut s, GraphKind::Speculative, 1, 2, 13 * MS);
                set_cost(&mut s, GraphKind::Speculative, 1, 4, 25 * MS);
                let reversed = s.acceptance_probe(ordinary, &values, age_price).ok_or("reverse probe None")?;
                if reversed.capacity != 2 {
                    return Err(format!(
                        "reversed duration advantage picked width {} instead of 2",
                        reversed.capacity
                    ));
                }
                Ok(())
            }),
        ),
    ];
    run_cases(cases);
}

// ---------------------------------------------------------------------------
// DSF-B004 / T004: cold-start speculative spike and contradicted narrower siblings
// ---------------------------------------------------------------------------

fn t004_with_kv(mut step: ScheduledStep, tokens: usize) -> ScheduledStep {
    step.lanes = vec![ScheduledLane {
        request: RequestHandle { slot: 0, generation: 1 },
        start_position: 10_000,
        tokens,
    }];
    step
}

#[test]
fn t004_speculative_cold_start_spike_and_narrow_sibling_staleness() {
    let cases: Vec<(&'static str, Box<dyn FnOnce() -> TestResult>)> = vec![
        (
            "cold-start-first-replay-discard",
            Box::new(|| {
                let ttl = PolicyConfig::default().estimate_ttl_ns;
                let graphs = vec![t002_spec_graph(8), t002_spec_graph(4)];
                let mut costs = ActionCosts::prepared(&graphs, 8).unwrap();
                let step = t004_with_kv(t002_spec_step(8), 8);
                let key = cost::Key::from_step(&step);
                let kv = 10_000u64;
                costs.advance_to(20 * MS, ttl);
                costs.observe(&step, gpu_time(20 * MS));
                costs.advance_to(40 * MS, ttl);
                costs.observe(&step, gpu_time(10 * MS));
                let retained = costs.duration(GraphKind::Speculative, 1, 8);
                if retained != Some(10 * MS) {
                    return Err(format!(
                        "cold-start 20 ms spike followed by 10 ms replay retained {retained:?}; expected 10 ms (median averaging kept the cold sample)"
                    ));
                }
                let kv_retained = costs.decode_duration_key(key, kv);
                if kv_retained != Some(10 * MS) {
                    return Err(format!(
                        "KV stratum pricing retained {kv_retained:?} after cold-start 20 ms -> 10 ms; expected 10 ms"
                    ));
                }
                let via_get = costs.get(&step);
                if via_get != Some(10 * MS) {
                    return Err(format!(
                        "costs.get used {via_get:?} for KV-aware speculative step; expected 10 ms"
                    ));
                }
                if costs.observation_for_kv(key, kv).map(|(nanos, _, fresh)| (nanos, fresh))
                    != Some((10 * MS, true))
                {
                    return Err(format!(
                        "KV-aware observation {:?} did not expose fresh 10 ms pricing",
                        costs.observation_for_kv(key, kv)
                    ));
                }
                Ok(())
            }),
        ),
        (
            "contradicted-narrower-confirmed-sibling-stale",
            Box::new(|| {
                let ttl = PolicyConfig::default().estimate_ttl_ns;
                let graphs = vec![t002_spec_graph(8), t002_spec_graph(4)];
                let mut costs = ActionCosts::prepared(&graphs, 8).unwrap();
                let w8 = t004_with_kv(t002_spec_step(8), 8);
                let w4 = t004_with_kv(t002_spec_step(4), 4);
                let key4 = cost::Key::from_step(&w4);
                let key8 = cost::Key::from_step(&w8);
                let kv = 10_000u64;
                // Confirm wider width 8 at 10 ms and narrower width 4 at 12 ms (>10% slower).
                costs.advance_to(10 * MS, ttl);
                costs.observe(&w8, gpu_time(10 * MS));
                costs.advance_to(20 * MS, ttl);
                costs.observe(&w8, gpu_time(10 * MS));
                costs.advance_to(30 * MS, ttl);
                costs.observe(&w4, gpu_time(12 * MS));
                costs.advance_to(40 * MS, ttl);
                costs.observe(&w4, gpu_time(12 * MS));
                // Warm wider replay should mark the contradicted narrow sibling stale for refresh
                // while retaining its 12 ms ranking cost.
                costs.advance_to(50 * MS, ttl);
                costs.observe(&w8, gpu_time(10 * MS));
                let retained = costs.duration(GraphKind::Speculative, 1, 4);
                if retained != Some(12 * MS) {
                    return Err(format!(
                        "contradicted narrower sibling lost ranking cost 12 ms: {retained:?}"
                    ));
                }
                if costs.is_fresh(key4) {
                    return Err(
                        "contradicted narrower sibling w4 (12 ms) remained fresh against 10 ms wider w8; expected stale for funded refresh"
                            .into(),
                    );
                }
                if costs.is_fresh_for_kv(key4, kv) {
                    return Err(
                        "contradicted narrower sibling w4 remained KV-fresh; StaleSingleSample was bypassed by KV-stratum freshness"
                            .into(),
                    );
                }
                if costs.observation_for_kv(key4, kv).is_none_or(|(_, _, fresh)| fresh) {
                    return Err(format!(
                        "KV-aware observation for stale w4 reported fresh: {:?}",
                        costs.observation_for_kv(key4, kv)
                    ));
                }
                if !costs.stale_keys_for_kv(kv).any(|key| key == key4) {
                    return Err("stale w4 missing from stale_keys_for_kv".into());
                }
                if !costs.is_fresh_for_kv(key8, kv) {
                    return Err("warm wider baseline w8 was marked KV-stale".into());
                }
                if costs.decode_duration_key(key4, kv) != Some(12 * MS)
                    || costs.decode_duration_key(key8, kv) != Some(10 * MS)
                {
                    return Err(format!(
                        "stale-sibling KV ranking prices changed: w4={:?} w8={:?}",
                        costs.decode_duration_key(key4, kv),
                        costs.decode_duration_key(key8, kv)
                    ));
                }
                Ok(())
            }),
        ),
        (
            "cross-stratum-refresh-cannot-resurrect-contradicted-stratum",
            Box::new(|| {
                let ttl = PolicyConfig::default().estimate_ttl_ns;
                let graphs = vec![t002_spec_graph(8), t002_spec_graph(4)];
                let mut costs = ActionCosts::prepared(&graphs, 8).unwrap();
                let with_kv = |step: ScheduledStep, tokens: usize, start_position: u64| {
                    let mut step = step;
                    step.lanes = vec![ScheduledLane {
                        request: RequestHandle { slot: 0, generation: 1 },
                        start_position,
                        tokens,
                    }];
                    step
                };
                let w8_deep = with_kv(t002_spec_step(8), 8, 10_000);
                let w4_deep = with_kv(t002_spec_step(4), 4, 10_000);
                let w4_short = with_kv(t002_spec_step(4), 4, 1_000);
                let key4 = cost::Key::from_step(&w4_deep);
                let key8 = cost::Key::from_step(&w8_deep);
                let kv_deep = 10_000u64;
                let kv_short = 1_000u64;

                // 1. Confirm width 4 at 12 ms and width 8 at 10 ms with 10,000 KV tokens.
                costs.advance_to(10 * MS, ttl);
                costs.observe(&w8_deep, gpu_time(10 * MS));
                costs.advance_to(20 * MS, ttl);
                costs.observe(&w8_deep, gpu_time(10 * MS));
                costs.advance_to(30 * MS, ttl);
                costs.observe(&w4_deep, gpu_time(12 * MS));
                costs.advance_to(40 * MS, ttl);
                costs.observe(&w4_deep, gpu_time(12 * MS));

                // 2. Observe the wider graph and establish that width 4 is stale at 10,000 KV.
                costs.advance_to(50 * MS, ttl);
                costs.observe(&w8_deep, gpu_time(10 * MS));
                if costs.is_fresh_for_kv(key4, kv_deep) {
                    return Err("setup failed: contradicted w4 at 10,000 KV is not stale".into());
                }

                // 3. Refresh width 4 at 1,000 KV within the original TTL.
                costs.advance_to(60 * MS, ttl);
                costs.observe(&w4_short, gpu_time(9 * MS));
                if !costs.is_fresh_for_kv(key4, kv_short) {
                    return Err("w4 refresh at 1,000 KV did not confirm the refreshed stratum".into());
                }
                if costs.decode_duration_key(key4, kv_short) != Some(9 * MS) {
                    return Err(format!(
                        "w4 refreshed 1,000-KV stratum priced {:?}; expected 9 ms",
                        costs.decode_duration_key(key4, kv_short)
                    ));
                }
                // An unmeasured deeper stratum may only interpolate/extrapolate from fresh
                // measurements; the invalidated 10,000-KV median must not price it.
                let kv_unmeasured = 40_000u64;
                if costs.decode_duration_key(key4, kv_unmeasured) != Some(9 * MS) {
                    return Err(format!(
                        "unmeasured 40,000-KV lookup used invalidated deep median: got {:?}; expected fresh shallow 9 ms",
                        costs.decode_duration_key(key4, kv_unmeasured)
                    ));
                }
                if !costs.is_fresh_for_kv(key4, kv_unmeasured) {
                    return Err(
                        "unmeasured 40,000-KV lookup was not fresh from the refreshed 1,000-KV measurement"
                            .into(),
                    );
                }
                if costs
                    .observation_for_kv(key4, kv_unmeasured)
                    .is_none_or(|(nanos, _, fresh)| nanos != 9 * MS || !fresh)
                {
                    return Err(format!(
                        "KV observation at unmeasured 40,000 KV did not report fresh 9 ms: {:?}",
                        costs.observation_for_kv(key4, kv_unmeasured)
                    ));
                }

                // Packed candidate pricing must preserve the retained exact-stratum stale
                // ranking cost while pricing unmeasured strata from fresh shallow data only.
                let packed_w4 = costs
                    .packed_round_shapes()
                    .find(|shape| shape.batch == 1 && shape.width == 4 && shape.tokens == 4)
                    .ok_or("missing packed width-4 shape")?;
                if packed_w4.duration_for(kv_deep) != 12 * MS {
                    return Err(format!(
                        "packed stale exact-stratum w4 at 10,000 KV priced {} ns; expected retained 12 ms ranking cost",
                        packed_w4.duration_for(kv_deep)
                    ));
                }
                if packed_w4.duration_for(kv_short) != 9 * MS {
                    return Err(format!(
                        "packed fresh w4 at 1,000 KV priced {} ns; expected 9 ms",
                        packed_w4.duration_for(kv_short)
                    ));
                }
                if packed_w4.duration_for(kv_unmeasured) != 9 * MS {
                    return Err(format!(
                        "packed unmeasured 40,000-KV w4 used invalidated deep median: priced {} ns; expected fresh 9 ms",
                        packed_w4.duration_for(kv_unmeasured)
                    ));
                }

                // 4. Query width 4 again at 10,000 KV: the contradicted stratum must remain
                // stale instead of becoming eligible again because another stratum refreshed.
                if costs.is_fresh_for_kv(key4, kv_deep) {
                    return Err(
                        "cross-stratum refresh at 1,000 KV resurrected the contradicted width-4 measurement at 10,000 KV"
                            .into(),
                    );
                }
                if costs.observation_for_kv(key4, kv_deep).is_none_or(|(_, _, fresh)| fresh) {
                    return Err(format!(
                        "KV-aware observation for resurrected deep w4 reported fresh: {:?}",
                        costs.observation_for_kv(key4, kv_deep)
                    ));
                }
                if !costs.stale_keys_for_kv(kv_deep).any(|key| key == key4) {
                    return Err(
                        "contradicted deep w4 missing from stale_keys_for_kv after cross-stratum refresh"
                            .into(),
                    );
                }
                if costs.decode_duration_key(key4, kv_deep) != Some(12 * MS) {
                    return Err(format!(
                        "stale contradicted deep w4 lost retained 12 ms ranking cost: {:?}",
                        costs.decode_duration_key(key4, kv_deep)
                    ));
                }
                if !costs.is_fresh_for_kv(key8, kv_deep) {
                    return Err("warm wider baseline w8 was marked KV-stale".into());
                }

                // A direct refresh of the contradicted deep stratum replaces the stale sample
                // and restores freshness only for that stratum.
                costs.advance_to(70 * MS, ttl);
                costs.observe(&w4_deep, gpu_time(10 * MS));
                if !costs.is_fresh_for_kv(key4, kv_deep) {
                    return Err(
                        "direct refresh of contradicted deep w4 did not restore freshness".into(),
                    );
                }
                if costs.decode_duration_key(key4, kv_deep) != Some(10 * MS) {
                    return Err(format!(
                        "direct deep refresh priced {:?}; expected 10 ms",
                        costs.decode_duration_key(key4, kv_deep)
                    ));
                }
                if !costs.is_fresh_for_kv(key4, kv_short)
                    || costs.decode_duration_key(key4, kv_short) != Some(9 * MS)
                {
                    return Err("direct deep refresh disturbed the separately refreshed 1,000-KV stratum".into());
                }
                Ok(())
            }),
        ),
        (
            "invalidated-median-excluded-from-fresh-clamping",
            Box::new(|| {
                let ttl = PolicyConfig::default().estimate_ttl_ns;
                let graphs = vec![t002_spec_graph(8), t002_spec_graph(4)];
                let mut costs = ActionCosts::prepared(&graphs, 8).unwrap();
                let with_kv = |step: ScheduledStep, tokens: usize, start_position: u64| {
                    let mut step = step;
                    step.lanes = vec![ScheduledLane {
                        request: RequestHandle { slot: 0, generation: 1 },
                        start_position,
                        tokens,
                    }];
                    step
                };
                let w8_deep = with_kv(t002_spec_step(8), 8, 10_000);
                let w4_deep = with_kv(t002_spec_step(4), 4, 10_000);
                let w4_short = with_kv(t002_spec_step(4), 4, 1_000);
                let key4 = cost::Key::from_step(&w4_deep);
                let kv_deep = 10_000u64;
                let kv_short = 1_000u64;

                // Confirm width 4 at 12 ms and width 8 at 10 ms with 10,000 KV tokens,
                // then contradiction marks width 4 stale.
                costs.advance_to(10 * MS, ttl);
                costs.observe(&w8_deep, gpu_time(10 * MS));
                costs.advance_to(20 * MS, ttl);
                costs.observe(&w8_deep, gpu_time(10 * MS));
                costs.advance_to(30 * MS, ttl);
                costs.observe(&w4_deep, gpu_time(12 * MS));
                costs.advance_to(40 * MS, ttl);
                costs.observe(&w4_deep, gpu_time(12 * MS));
                costs.advance_to(50 * MS, ttl);
                costs.observe(&w8_deep, gpu_time(10 * MS));
                if costs.is_fresh_for_kv(key4, kv_deep) {
                    return Err("setup failed: contradicted w4 at 10,000 KV is not stale".into());
                }

                // A fresh shallow sample slower than the contradicted deep median must
                // not be clamped down by that invalidated median.
                costs.advance_to(60 * MS, ttl);
                costs.observe(&w4_short, gpu_time(15 * MS));
                if costs.decode_duration_key(key4, kv_short) != Some(15 * MS) {
                    return Err(format!(
                        "fresh 1,000-KV measurement 15 ms was clamped by invalidated 10,000-KV 12 ms median: got {:?}",
                        costs.decode_duration_key(key4, kv_short)
                    ));
                }
                if costs.decode_duration_key(key4, 40_000) != Some(15 * MS) {
                    return Err(format!(
                        "unmeasured 40,000-KV lookup did not use fresh 15 ms shallow measurement: got {:?}",
                        costs.decode_duration_key(key4, 40_000)
                    ));
                }
                if costs.decode_duration_key(key4, kv_deep) != Some(12 * MS) {
                    return Err(format!(
                        "stale contradicted deep w4 lost retained 12 ms ranking cost: {:?}",
                        costs.decode_duration_key(key4, kv_deep)
                    ));
                }
                if costs.is_fresh_for_kv(key4, kv_deep) {
                    return Err("contradicted deep w4 became fresh after shallow refresh".into());
                }
                Ok(())
            }),
        ),
        (
            "packed-pricing-excludes-entirely-invalidated-peer",
            Box::new(|| {
                let ttl = PolicyConfig::default().estimate_ttl_ns;
                let graphs = vec![t002_spec_graph(8), t002_spec_graph(4), t002_spec_graph(2)];
                let mut costs = ActionCosts::prepared(&graphs, 8).unwrap();
                let with_kv = |width: usize, start_position: u64| {
                    let mut step = t002_spec_step(width);
                    step.lanes = vec![ScheduledLane {
                        request: RequestHandle { slot: 0, generation: 1 },
                        start_position,
                        tokens: width,
                    }];
                    step
                };
                let w4_short = with_kv(4, 1_000);
                let w4_deep = with_kv(4, 10_000);
                let w2_short = with_kv(2, 1_000);
                let w8_short = with_kv(8, 1_000);
                let key2 = cost::Key::from_step(&w2_short);
                let key4 = cost::Key::from_step(&w4_short);
                let kv_deep = 10_000u64;

                // Width 4 is fresh at 10 ms shallow and 20 ms deep, then width 8 at 9 ms
                // invalidates that entire width-4 graph while width 2 remains fresh at 8 ms.
                costs.advance_to(10 * MS, ttl);
                costs.observe(&w4_short, gpu_time(10 * MS));
                costs.advance_to(20 * MS, ttl);
                costs.observe(&w4_short, gpu_time(10 * MS));
                costs.advance_to(30 * MS, ttl);
                costs.observe(&w4_deep, gpu_time(20 * MS));
                costs.advance_to(40 * MS, ttl);
                costs.observe(&w2_short, gpu_time(8 * MS));
                costs.advance_to(50 * MS, ttl);
                costs.observe(&w2_short, gpu_time(8 * MS));
                costs.advance_to(60 * MS, ttl);
                costs.observe(&w8_short, gpu_time(9 * MS));
                costs.advance_to(70 * MS, ttl);
                costs.observe(&w8_short, gpu_time(9 * MS));

                if costs.is_fresh_for_kv(key4, kv_deep) {
                    return Err(
                        "setup failed: contradicted width-4 deep stratum remained fresh".into(),
                    );
                }
                if !costs.is_fresh_for_kv(key2, kv_deep) {
                    return Err(
                        "setup failed: fresh width-2 shallow measurement is not fresh at 10,000 KV"
                            .into(),
                    );
                }
                let direct = costs.decode_duration_key(key2, kv_deep);
                if direct != Some(8 * MS) {
                    return Err(format!(
                        "direct width-2 10,000-KV lookup priced {direct:?}; expected 8 ms"
                    ));
                }
                let packed = costs
                    .packed_round_shapes()
                    .find(|shape| shape.batch == 1 && shape.width == 2 && shape.tokens == 2)
                    .ok_or("missing packed width-2 shape")?
                    .duration_for(kv_deep);
                if Some(packed) != direct {
                    return Err(format!(
                        "packed width-2 10,000-KV lookup priced {packed} ns using entirely invalidated width-4 peer; expected direct fresh 8 ms"
                    ));
                }
                Ok(())
            }),
        ),
        (
            "consecutive-spikes-in-independent-kv-strata-require-independent-confirmation",
            Box::new(|| {
                let ttl = PolicyConfig::default().estimate_ttl_ns;
                let graphs = vec![t002_spec_graph(4)];
                let mut costs = ActionCosts::prepared(&graphs, 8).unwrap();
                let with_kv = |start_position: u64| {
                    let mut step = t002_spec_step(4);
                    step.lanes = vec![ScheduledLane {
                        request: RequestHandle { slot: 0, generation: 1 },
                        start_position,
                        tokens: 4,
                    }];
                    step
                };
                let short = with_kv(1_000);
                let deep = with_kv(10_000);
                let key = cost::Key::from_step(&short);
                let kv_short = 1_000u64;
                let kv_deep = 10_000u64;

                // Confirm shallow at 9 ms and observe deep at 10 ms.
                costs.advance_to(10 * MS, ttl);
                costs.observe(&short, gpu_time(9 * MS));
                costs.advance_to(20 * MS, ttl);
                costs.observe(&short, gpu_time(9 * MS));
                costs.advance_to(30 * MS, ttl);
                costs.observe(&deep, gpu_time(10 * MS));
                if !costs.is_fresh_for_kv(key, kv_short)
                    || !costs.is_fresh_for_kv(key, kv_deep)
                {
                    return Err("setup failed: shallow and deep strata are not both fresh".into());
                }

                // An isolated deep 20 ms spike awaits confirmation and must leave the
                // independently measured shallow stratum fresh at 9 ms.
                costs.advance_to(40 * MS, ttl);
                costs.observe(&deep, gpu_time(20 * MS));
                if costs.is_fresh_for_kv(key, kv_deep) {
                    return Err(
                        "deep 20 ms spike was accepted without independent confirmation".into(),
                    );
                }
                if !costs.is_fresh_for_kv(key, kv_short)
                    || costs.decode_duration_key(key, kv_short) != Some(9 * MS)
                {
                    return Err(format!(
                        "deep pending spike disturbed independent shallow stratum: fresh={} price={:?}",
                        costs.is_fresh_for_kv(key, kv_short),
                        costs.decode_duration_key(key, kv_short)
                    ));
                }

                // A shallow 15 ms spike immediately after the deep pending spike must be
                // held and marked pending on its own stratum, not confirmed by the shared
                // graph-level stale state.
                costs.advance_to(50 * MS, ttl);
                costs.observe(&short, gpu_time(15 * MS));
                if costs.is_fresh_for_kv(key, kv_short) {
                    return Err(
                        "shallow 15 ms spike was confirmed using the deep stratum's pending spike instead of independent confirmation"
                            .into(),
                    );
                }
                if costs.decode_duration_key(key, kv_short) != Some(9 * MS) {
                    return Err(format!(
                        "shallow pending 15 ms spike displaced held 9 ms ranking cost: got {:?}",
                        costs.decode_duration_key(key, kv_short)
                    ));
                }
                if costs.is_fresh_for_kv(key, kv_deep) {
                    return Err("shallow spike cleared the deep pending spike".into());
                }

                // Confirming the deep spike restores only the deep stratum; the shallow
                // pending spike remains stale until its own follow-up replay.
                costs.advance_to(60 * MS, ttl);
                costs.observe(&deep, gpu_time(20 * MS));
                if !costs.is_fresh_for_kv(key, kv_deep)
                    || costs.decode_duration_key(key, kv_deep) != Some(20 * MS)
                {
                    return Err(format!(
                        "deep follow-up replay did not independently confirm 20 ms: fresh={} price={:?}",
                        costs.is_fresh_for_kv(key, kv_deep),
                        costs.decode_duration_key(key, kv_deep)
                    ));
                }
                if costs.is_fresh_for_kv(key, kv_short) {
                    return Err(
                        "confirming the deep spike also confirmed the shallow pending spike"
                            .into(),
                    );
                }
                if costs.decode_duration_key(key, kv_short) != Some(9 * MS) {
                    return Err(format!(
                        "deep spike confirmation changed held shallow 9 ms cost to {:?}",
                        costs.decode_duration_key(key, kv_short)
                    ));
                }

                // Its own follow-up replay confirms the shallow sustained shift.
                costs.advance_to(70 * MS, ttl);
                costs.observe(&short, gpu_time(15 * MS));
                if !costs.is_fresh_for_kv(key, kv_short)
                    || costs.decode_duration_key(key, kv_short) != Some(15 * MS)
                {
                    return Err(format!(
                        "shallow follow-up replay did not independently confirm 15 ms: fresh={} price={:?}",
                        costs.is_fresh_for_kv(key, kv_short),
                        costs.decode_duration_key(key, kv_short)
                    ));
                }
                if !costs.is_fresh_for_kv(key, kv_deep)
                    || costs.decode_duration_key(key, kv_deep) != Some(20 * MS)
                {
                    return Err(format!(
                        "shallow confirmation disturbed confirmed deep 20 ms stratum: fresh={} price={:?}",
                        costs.is_fresh_for_kv(key, kv_deep),
                        costs.decode_duration_key(key, kv_deep)
                    ));
                }
                Ok(())
            }),
        ),
        (
            "prediction-timestamp-reports-only-used-fresh-neighbours",
            Box::new(|| {
                let ttl = PolicyConfig::default().estimate_ttl_ns;
                let graphs = vec![t002_spec_graph(4)];
                let mut costs = ActionCosts::prepared(&graphs, 8).unwrap();
                let with_kv = |start_position: u64| {
                    let mut step = t002_spec_step(4);
                    step.lanes = vec![ScheduledLane {
                        request: RequestHandle { slot: 0, generation: 1 },
                        start_position,
                        tokens: 4,
                    }];
                    step
                };
                let shallow = with_kv(4_096);
                let deep = with_kv(131_072);
                let unrelated = with_kv(2_097_152);
                let key = cost::Key::from_step(&shallow);
                costs.advance_to(1_000, ttl);
                costs.observe(&shallow, gpu_time(20 * MS));
                costs.advance_to(2_000, ttl);
                costs.observe(&deep, gpu_time(28 * MS));
                costs.advance_to(9_000, ttl);
                costs.observe(&unrelated, gpu_time(80 * MS));
                costs.advance_to(10_000, ttl);

                let observed = costs
                    .observation_for_kv(key, 50_000)
                    .ok_or("missing observation at 50,000 KV")?;
                if observed.0 != 24 * MS || !observed.2 {
                    return Err(format!(
                        "setup failed: unmeasured 50,000-KV prediction was {:?}",
                        (observed.0, observed.2)
                    ));
                }
                if observed.1 != Some(2_000) {
                    return Err(format!(
                        "unmeasured 50,000-KV prediction reported unrelated newer timestamp {:?}; expected used-neighbour timestamp 2000",
                        observed.1
                    ));
                }
                Ok(())
            }),
        ),
        (
            "alternating-shallow-deep-latency-does-not-invalidate-independent-stratum",
            Box::new(|| {
                let ttl = PolicyConfig::default().estimate_ttl_ns;
                let graphs = vec![t002_spec_graph(4)];
                let mut costs = ActionCosts::prepared(&graphs, 8).unwrap();
                let with_kv = |start_position: u64| {
                    let mut step = t002_spec_step(4);
                    step.lanes = vec![ScheduledLane {
                        request: RequestHandle { slot: 0, generation: 1 },
                        start_position,
                        tokens: 4,
                    }];
                    step
                };
                let short = with_kv(1_000);
                let deep = with_kv(10_000);
                let key = cost::Key::from_step(&short);
                let kv_short = 1_000u64;
                let kv_deep = 10_000u64;

                // Confirm the shallow baseline at 9 ms, then observe ordinary deeper-context
                // latency of 10 ms.
                costs.advance_to(10 * MS, ttl);
                costs.observe(&short, gpu_time(9 * MS));
                costs.advance_to(20 * MS, ttl);
                costs.observe(&short, gpu_time(9 * MS));
                costs.advance_to(30 * MS, ttl);
                costs.observe(&deep, gpu_time(10 * MS));

                // Alternating the original deep 12 ms and shallow 9 ms samples must not
                // classify context-dependent latency as a spike or invalidate the other
                // independently measured stratum.
                for cycle in 0..4u64 {
                    let deep_at = (40 + cycle * 20) * MS;
                    costs.advance_to(deep_at, ttl);
                    costs.observe(&deep, gpu_time(12 * MS));
                    if !costs.is_fresh_for_kv(key, kv_short) {
                        return Err(format!(
                            "cycle {cycle}: deep 12 ms observation invalidated the independently refreshed 1,000-KV shallow stratum"
                        ));
                    }
                    if !costs.is_fresh_for_kv(key, kv_deep) {
                        return Err(format!(
                            "cycle {cycle}: deep 12 ms observation left the 10,000-KV stratum stale"
                        ));
                    }
                    if costs.stale_keys_for_kv(kv_short).any(|stale| stale == key) {
                        return Err(format!(
                            "cycle {cycle}: shallow stratum entered stale_keys_for_kv after a deep observation"
                        ));
                    }
                    if costs.decode_duration_key(key, kv_short) != Some(9 * MS) {
                        return Err(format!(
                            "cycle {cycle}: shallow stratum price changed to {:?} after a deep observation",
                            costs.decode_duration_key(key, kv_short)
                        ));
                    }

                    let short_at = deep_at + 10 * MS;
                    costs.advance_to(short_at, ttl);
                    costs.observe(&short, gpu_time(9 * MS));
                    if !costs.is_fresh_for_kv(key, kv_short)
                        || !costs.is_fresh_for_kv(key, kv_deep)
                    {
                        return Err(format!(
                            "cycle {cycle}: alternating shallow observation made strata stale: shallow={} deep={}",
                            costs.is_fresh_for_kv(key, kv_short),
                            costs.is_fresh_for_kv(key, kv_deep)
                        ));
                    }
                }
                Ok(())
            }),
        ),
        (
            "pending-deep-spike-does-not-suppress-shallow-sibling-invalidation",
            Box::new(|| {
                let ttl = PolicyConfig::default().estimate_ttl_ns;
                let graphs = vec![t002_spec_graph(8), t002_spec_graph(4)];
                let mut costs = ActionCosts::prepared(&graphs, 8).unwrap();
                let with_kv = |width: usize, start_position: u64| {
                    let mut step = t002_spec_step(width);
                    step.lanes = vec![ScheduledLane {
                        request: RequestHandle { slot: 0, generation: 1 },
                        start_position,
                        tokens: width,
                    }];
                    step
                };
                let w4_short = with_kv(4, 1_000);
                let w4_deep = with_kv(4, 10_000);
                let w8_short = with_kv(8, 1_000);
                let key4 = cost::Key::from_step(&w4_short);
                let key8 = cost::Key::from_step(&w8_short);
                let kv_short = 1_000u64;
                let kv_deep = 10_000u64;

                // Confirm width 4 shallow at 12 ms, then observe deep 14 ms followed by an
                // isolated 28 ms slowdown that leaves a pending deep spike.
                costs.advance_to(10 * MS, ttl);
                costs.observe(&w4_short, gpu_time(12 * MS));
                costs.advance_to(20 * MS, ttl);
                costs.observe(&w4_short, gpu_time(12 * MS));
                costs.advance_to(30 * MS, ttl);
                costs.observe(&w4_deep, gpu_time(14 * MS));
                costs.advance_to(40 * MS, ttl);
                costs.observe(&w4_deep, gpu_time(28 * MS));
                if costs.is_fresh_for_kv(key4, kv_deep) {
                    return Err("setup failed: deep width-4 28 ms spike is fresh".into());
                }
                if !costs.is_fresh_for_kv(key4, kv_short) {
                    return Err("setup failed: shallow width-4 stratum is not fresh".into());
                }

                // An ordinary shallow observation while the deep spike is pending keeps the
                // independently measured shallow stratum fresh at its 12 ms ranking cost.
                costs.advance_to(50 * MS, ttl);
                costs.observe(&w4_short, gpu_time(12 * MS));
                if !costs.is_fresh_for_kv(key4, kv_short)
                    || costs.decode_duration_key(key4, kv_short) != Some(12 * MS)
                {
                    return Err(format!(
                        "setup failed: shallow width-4 ordinary observation did not stay fresh at 12 ms: fresh={} price={:?}",
                        costs.is_fresh_for_kv(key4, kv_short),
                        costs.decode_duration_key(key4, kv_short),
                    ));
                }

                // Confirming width 8 at 10 ms contradicts the 12 ms width-4 shallow cost and
                // must mark width 4 stale for funded refresh despite the unrelated deep pending
                // spike.
                costs.advance_to(60 * MS, ttl);
                costs.observe(&w8_short, gpu_time(10 * MS));
                costs.advance_to(70 * MS, ttl);
                costs.observe(&w8_short, gpu_time(10 * MS));
                if !costs.is_fresh_for_kv(key8, kv_short)
                    || costs.decode_duration_key(key8, kv_short) != Some(10 * MS)
                {
                    return Err("setup failed: width-8 baseline did not confirm at 10 ms".into());
                }
                if costs.is_fresh_for_kv(key4, kv_short) {
                    return Err(
                        "pending deep width-4 spike suppressed shallow sibling invalidation: 12 ms width-4 shallow stayed fresh against 10 ms width-8"
                            .into(),
                    );
                }
                if !costs.stale_keys_for_kv(kv_short).any(|key| key == key4) {
                    return Err(
                        "contradicted width-4 shallow stratum missing from stale_keys_for_kv for funded refresh"
                            .into(),
                    );
                }
                if costs.decode_duration_key(key4, kv_short) != Some(12 * MS) {
                    return Err(format!(
                        "contradicted width-4 shallow ranking changed to {:?}; expected retained 12 ms",
                        costs.decode_duration_key(key4, kv_short)
                    ));
                }
                Ok(())
            }),
        ),
        (
            "pending-spike-graph-state-transitions-after-confirmations",
            Box::new(|| {
                let ttl = PolicyConfig::default().estimate_ttl_ns;
                let graphs = vec![t002_spec_graph(4)];
                let mut costs = ActionCosts::prepared(&graphs, 8).unwrap();
                let with_kv = |start_position: u64| {
                    let mut step = t002_spec_step(4);
                    step.lanes = vec![ScheduledLane {
                        request: RequestHandle { slot: 0, generation: 1 },
                        start_position,
                        tokens: 4,
                    }];
                    step
                };
                let short = with_kv(1_000);
                let deep = with_kv(10_000);
                let key = cost::Key::from_step(&short);
                let kv_short = 1_000u64;
                let kv_deep = 10_000u64;

                // Confirm shallow at 9 ms and observe deep at 10 ms.
                costs.advance_to(10 * MS, ttl);
                costs.observe(&short, gpu_time(9 * MS));
                costs.advance_to(20 * MS, ttl);
                costs.observe(&short, gpu_time(9 * MS));
                costs.advance_to(30 * MS, ttl);
                costs.observe(&deep, gpu_time(10 * MS));

                // Deep 20 ms spike pending: graph-level state is stale.
                costs.advance_to(40 * MS, ttl);
                costs.observe(&deep, gpu_time(20 * MS));
                if costs.is_fresh(key) {
                    return Err("pending deep spike left graph-level state fresh".into());
                }

                // Shallow 15 ms spike also pending: graph-level state remains stale.
                costs.advance_to(50 * MS, ttl);
                costs.observe(&short, gpu_time(15 * MS));
                if costs.is_fresh(key) {
                    return Err("two pending spikes left graph-level state fresh".into());
                }

                // Confirming deep leaves shallow pending, so the graph-level state must stay
                // StaleSingleSample rather than reporting Confirmed.
                costs.advance_to(60 * MS, ttl);
                costs.observe(&deep, gpu_time(20 * MS));
                if !costs.is_fresh_for_kv(key, kv_deep)
                    || costs.decode_duration_key(key, kv_deep) != Some(20 * MS)
                {
                    return Err(format!(
                        "deep follow-up did not confirm 20 ms: fresh={} price={:?}",
                        costs.is_fresh_for_kv(key, kv_deep),
                        costs.decode_duration_key(key, kv_deep)
                    ));
                }
                if costs.is_fresh_for_kv(key, kv_short)
                    || costs.decode_duration_key(key, kv_short) != Some(9 * MS)
                {
                    return Err(format!(
                        "shallow pending spike did not stay held at 9 ms: fresh={} price={:?}",
                        costs.is_fresh_for_kv(key, kv_short),
                        costs.decode_duration_key(key, kv_short)
                    ));
                }
                if costs.is_fresh(key) {
                    return Err(
                        "confirming one of two pending spikes set graph-level state Confirmed while the shallow spike remained pending"
                            .into(),
                    );
                }

                // Confirming shallow clears the last pending spike and restores graph-level
                // freshness.
                costs.advance_to(70 * MS, ttl);
                costs.observe(&short, gpu_time(15 * MS));
                if !costs.is_fresh_for_kv(key, kv_short)
                    || costs.decode_duration_key(key, kv_short) != Some(15 * MS)
                {
                    return Err(format!(
                        "shallow follow-up did not confirm 15 ms: fresh={} price={:?}",
                        costs.is_fresh_for_kv(key, kv_short),
                        costs.decode_duration_key(key, kv_short)
                    ));
                }
                if !costs.is_fresh(key) {
                    return Err(
                        "confirming the last pending spike left graph-level state stale".into(),
                    );
                }
                if !costs.is_fresh_for_kv(key, kv_deep)
                    || costs.decode_duration_key(key, kv_deep) != Some(20 * MS)
                {
                    return Err(format!(
                        "shallow confirmation disturbed deep 20 ms stratum: fresh={} price={:?}",
                        costs.is_fresh_for_kv(key, kv_deep),
                        costs.decode_duration_key(key, kv_deep)
                    ));
                }
                Ok(())
            }),
        ),
        (
            "isolated-spike-preserves-pre-spike-ranking-until-confirmation",
            Box::new(|| {
                let ttl = PolicyConfig::default().estimate_ttl_ns;
                let graphs = vec![t002_spec_graph(4)];
                let mut costs = ActionCosts::prepared(&graphs, 8).unwrap();
                let with_kv = |start_position: u64| {
                    let mut step = t002_spec_step(4);
                    step.lanes = vec![ScheduledLane {
                        request: RequestHandle { slot: 0, generation: 1 },
                        start_position,
                        tokens: 4,
                    }];
                    step
                };
                let short = with_kv(1_000);
                let deep = with_kv(10_000);
                let key = cost::Key::from_step(&short);
                let kv_short = 1_000u64;
                let kv_deep = 10_000u64;

                // Confirm shallow at 9 ms, then observe deep once at 10 ms.
                costs.advance_to(10 * MS, ttl);
                costs.observe(&short, gpu_time(9 * MS));
                costs.advance_to(20 * MS, ttl);
                costs.observe(&short, gpu_time(9 * MS));
                costs.advance_to(30 * MS, ttl);
                costs.observe(&deep, gpu_time(10 * MS));
                let pre_spike_scalar = costs.duration(GraphKind::Speculative, 1, 4);
                if pre_spike_scalar != Some(9 * MS)
                    || costs.decode_duration_key(key, kv_deep) != Some(10 * MS)
                {
                    return Err(format!(
                        "setup failed: pre-spike ranking scalar={pre_spike_scalar:?} deep={:?}",
                        costs.decode_duration_key(key, kv_deep)
                    ));
                }

                // An isolated 20 ms spike is held pending and must preserve the pre-spike deep
                // ranking median 10 ms instead of averaging the spike into the replay window.
                costs.advance_to(40 * MS, ttl);
                costs.observe(&deep, gpu_time(20 * MS));
                if costs.is_fresh_for_kv(key, kv_deep) {
                    return Err("deep 20 ms spike was accepted without confirmation".into());
                }
                if costs.decode_duration_key(key, kv_deep) != Some(10 * MS) {
                    return Err(format!(
                        "isolated deep 20 ms spike altered retained ranking median from 10 ms to {:?}",
                        costs.decode_duration_key(key, kv_deep)
                    ));
                }
                if costs.duration(GraphKind::Speculative, 1, 4) != pre_spike_scalar {
                    return Err(format!(
                        "isolated deep 20 ms spike altered scalar replay median from {pre_spike_scalar:?} to {:?}",
                        costs.duration(GraphKind::Speculative, 1, 4)
                    ));
                }
                if !costs.is_fresh_for_kv(key, kv_short)
                    || costs.decode_duration_key(key, kv_short) != Some(9 * MS)
                {
                    return Err(format!(
                        "pending deep spike disturbed shallow stratum: fresh={} price={:?}",
                        costs.is_fresh_for_kv(key, kv_short),
                        costs.decode_duration_key(key, kv_short)
                    ));
                }

                // The confirming follow-up replay adopts the sustained 20 ms deep shift without
                // disturbing the independently fresh shallow stratum.
                costs.advance_to(50 * MS, ttl);
                costs.observe(&deep, gpu_time(20 * MS));
                if !costs.is_fresh_for_kv(key, kv_deep)
                    || costs.decode_duration_key(key, kv_deep) != Some(20 * MS)
                {
                    return Err(format!(
                        "deep follow-up replay did not confirm 20 ms: fresh={} price={:?}",
                        costs.is_fresh_for_kv(key, kv_deep),
                        costs.decode_duration_key(key, kv_deep)
                    ));
                }
                if !costs.is_fresh_for_kv(key, kv_short)
                    || costs.decode_duration_key(key, kv_short) != Some(9 * MS)
                {
                    return Err(format!(
                        "deep spike confirmation disturbed shallow 9 ms stratum: fresh={} price={:?}",
                        costs.is_fresh_for_kv(key, kv_short),
                        costs.decode_duration_key(key, kv_short)
                    ));
                }
                Ok(())
            }),
        ),
        (
            "pending-wide-sibling-confirmation-invalidates-contradicted-narrow-shallow",
            Box::new(|| {
                let ttl = PolicyConfig::default().estimate_ttl_ns;
                let graphs = vec![t002_spec_graph(8), t002_spec_graph(4)];
                let mut costs = ActionCosts::prepared(&graphs, 8).unwrap();
                let with_kv = |width: usize, start_position: u64| {
                    let mut step = t002_spec_step(width);
                    step.lanes = vec![ScheduledLane {
                        request: RequestHandle { slot: 0, generation: 1 },
                        start_position,
                        tokens: width,
                    }];
                    step
                };
                let w4_short = with_kv(4, 1_000);
                let w8_short = with_kv(8, 1_000);
                let w8_deep = with_kv(8, 10_000);
                let key4 = cost::Key::from_step(&w4_short);
                let key8 = cost::Key::from_step(&w8_short);

                // Confirm width 8 shallow at 5 ms, then observe deep 14 ms followed by a
                // pending 28 ms spike. A later shallow 10 ms observation is also pending.
                costs.advance_to(10 * MS, ttl);
                costs.observe(&w8_short, gpu_time(5 * MS));
                costs.advance_to(20 * MS, ttl);
                costs.observe(&w8_short, gpu_time(5 * MS));
                costs.advance_to(30 * MS, ttl);
                costs.observe(&w8_deep, gpu_time(14 * MS));
                costs.advance_to(40 * MS, ttl);
                costs.observe(&w8_deep, gpu_time(28 * MS));
                if costs.is_fresh_for_kv(key8, 10_000) {
                    return Err("setup failed: width-8 deep 28 ms spike is fresh".into());
                }
                costs.advance_to(50 * MS, ttl);
                costs.observe(&w8_short, gpu_time(10 * MS));
                if costs.is_fresh_for_kv(key8, 1_000) {
                    return Err(
                        "setup failed: width-8 shallow 10 ms spike was accepted without replay"
                            .into(),
                    );
                }

                // Confirm width 4 shallow at 12 ms while width 8 shallow and deep are pending.
                costs.advance_to(60 * MS, ttl);
                costs.observe(&w4_short, gpu_time(12 * MS));
                costs.advance_to(70 * MS, ttl);
                costs.observe(&w4_short, gpu_time(12 * MS));

                // The final width-8 shallow replay confirms the shallow stratum at 10 ms while
                // the unrelated deep pending spike keeps graph-level state StaleSingleSample.
                costs.advance_to(80 * MS, ttl);
                costs.observe(&w8_short, gpu_time(10 * MS));
                if !costs.is_fresh_for_kv(key8, 1_000)
                    || costs.decode_duration_key(key8, 1_000) != Some(10 * MS)
                {
                    return Err(format!(
                        "width-8 shallow replay did not confirm 10 ms: fresh={} price={:?}",
                        costs.is_fresh_for_kv(key8, 1_000),
                        costs.decode_duration_key(key8, 1_000)
                    ));
                }
                if costs.is_fresh(key8) {
                    return Err(
                        "width-8 graph-level state should remain StaleSingleSample while its deep spike is pending"
                            .into(),
                    );
                }
                if costs.is_fresh_for_kv(key8, 10_000) {
                    return Err("width-8 shallow confirmation cleared the deep pending spike".into());
                }

                // The confirmed 10 ms shallow stratum must invalidate contradicted width-4
                // shallow at 12 ms without requiring graph-level Confirmed.
                if costs.is_fresh_for_kv(key4, 1_000) {
                    return Err(
                        "pending deep width-8 spike suppressed shallow sibling invalidation: width-4 shallow 12 ms stayed fresh against confirmed width-8 shallow 10 ms"
                            .into(),
                    );
                }
                if !costs.stale_keys_for_kv(1_000).any(|key| key == key4) {
                    return Err(
                        "contradicted width-4 shallow stratum missing from stale_keys_for_kv for funded refresh"
                            .into(),
                    );
                }
                if costs.decode_duration_key(key4, 1_000) != Some(12 * MS) {
                    return Err(format!(
                        "contradicted width-4 shallow ranking changed to {:?}; expected retained 12 ms",
                        costs.decode_duration_key(key4, 1_000)
                    ));
                }
                Ok(())
            }),
        ),
        (
            "contradiction-compares-like-for-like-kv-strata",
            Box::new(|| {
                let ttl = PolicyConfig::default().estimate_ttl_ns;
                let graphs = vec![t002_spec_graph(8), t002_spec_graph(4)];
                let mut costs = ActionCosts::prepared(&graphs, 8).unwrap();
                let with_kv = |width: usize, start_position: u64| {
                    let mut step = t002_spec_step(width);
                    step.lanes = vec![ScheduledLane {
                        request: RequestHandle { slot: 0, generation: 1 },
                        start_position,
                        tokens: width,
                    }];
                    step
                };
                let w4_short = with_kv(4, 1_000);
                let w4_deep = with_kv(4, 10_000);
                let w8_short = with_kv(8, 1_000);
                let key4 = cost::Key::from_step(&w4_short);

                // Width 4 shallow confirms at 9 ms; deep confirms at 18 ms, then a 36 ms spike
                // leaves the deep stratum pending while the shallow stratum stays fresh at 9 ms.
                // The pooled scalar median becomes 13.5 ms from the mixed 9 ms and 18 ms samples.
                costs.advance_to(10 * MS, ttl);
                costs.observe(&w4_short, gpu_time(9 * MS));
                costs.advance_to(20 * MS, ttl);
                costs.observe(&w4_short, gpu_time(9 * MS));
                costs.advance_to(30 * MS, ttl);
                costs.observe(&w4_deep, gpu_time(18 * MS));
                costs.advance_to(40 * MS, ttl);
                costs.observe(&w4_deep, gpu_time(18 * MS));
                costs.advance_to(50 * MS, ttl);
                costs.observe(&w4_deep, gpu_time(36 * MS));
                if costs.is_fresh_for_kv(key4, 10_000) {
                    return Err("setup failed: width-4 deep 36 ms spike is fresh".into());
                }
                if costs.decode_duration_key(key4, 10_000) != Some(18 * MS) {
                    return Err(format!(
                        "pending deep 36 ms spike displaced pre-spike 18 ms ranking: {:?}",
                        costs.decode_duration_key(key4, 10_000)
                    ));
                }
                let pre_contradiction_scalar = costs.duration(GraphKind::Speculative, 1, 4);
                if pre_contradiction_scalar != Some(13_500_000) {
                    return Err(format!(
                        "setup failed: mixed-stratum scalar median was {pre_contradiction_scalar:?}; expected 13.5 ms"
                    ));
                }

                // Confirming width 8 shallow at 10 ms must compare against width 4 shallow 9 ms,
                // not the pooled 13.5 ms scalar median.
                costs.advance_to(60 * MS, ttl);
                costs.observe(&w8_short, gpu_time(10 * MS));
                costs.advance_to(70 * MS, ttl);
                costs.observe(&w8_short, gpu_time(10 * MS));
                if !costs.is_fresh_for_kv(key4, 1_000)
                    || costs.decode_duration_key(key4, 1_000) != Some(9 * MS)
                {
                    return Err(format!(
                        "width-4 shallow 9 ms was invalidated against width-8 shallow 10 ms by a different KV population: fresh={} price={:?}",
                        costs.is_fresh_for_kv(key4, 1_000),
                        costs.decode_duration_key(key4, 1_000)
                    ));
                }
                if costs.stale_keys_for_kv(1_000).any(|key| key == key4) {
                    return Err(
                        "width-4 shallow 9 ms entered stale_keys_for_kv after width-8 shallow confirmation"
                            .into(),
                    );
                }
                if costs.is_fresh_for_kv(key4, 10_000)
                    || costs.decode_duration_key(key4, 10_000) != Some(18 * MS)
                {
                    return Err(format!(
                        "width-4 deep pending spike was disturbed by like-for-like sibling check: fresh={} price={:?}",
                        costs.is_fresh_for_kv(key4, 10_000),
                        costs.decode_duration_key(key4, 10_000)
                    ));
                }
                if costs.duration(GraphKind::Speculative, 1, 4) != pre_contradiction_scalar {
                    return Err(format!(
                        "like-for-like sibling check changed scalar ranking median from {pre_contradiction_scalar:?} to {:?}",
                        costs.duration(GraphKind::Speculative, 1, 4)
                    ));
                }
                Ok(())
            }),
        ),
        (
            "sibling-invalidation-preserves-pending-deep-confirmation",
            Box::new(|| {
                let ttl = PolicyConfig::default().estimate_ttl_ns;
                let graphs = vec![t002_spec_graph(8), t002_spec_graph(4)];
                let mut costs = ActionCosts::prepared(&graphs, 8).unwrap();
                let with_kv = |width: usize, start_position: u64| {
                    let mut step = t002_spec_step(width);
                    step.lanes = vec![ScheduledLane {
                        request: RequestHandle { slot: 0, generation: 1 },
                        start_position,
                        tokens: width,
                    }];
                    step
                };
                let w4_short = with_kv(4, 1_000);
                let w4_deep = with_kv(4, 10_000);
                let w8_short = with_kv(8, 1_000);
                let key4 = cost::Key::from_step(&w4_short);

                // Confirm width 4 shallow at 12 ms, then leave its deep 28 ms spike pending.
                costs.advance_to(10 * MS, ttl);
                costs.observe(&w4_short, gpu_time(12 * MS));
                costs.advance_to(20 * MS, ttl);
                costs.observe(&w4_short, gpu_time(12 * MS));
                costs.advance_to(30 * MS, ttl);
                costs.observe(&w4_deep, gpu_time(14 * MS));
                costs.advance_to(40 * MS, ttl);
                costs.observe(&w4_deep, gpu_time(28 * MS));
                if costs.is_fresh_for_kv(key4, 10_000) {
                    return Err("setup failed: width-4 deep 28 ms spike is fresh".into());
                }

                // Width 8 shallow 10 ms invalidates contradicted width-4 shallow 12 ms; the
                // unrelated deep pending confirmation must survive.
                costs.advance_to(50 * MS, ttl);
                costs.observe(&w8_short, gpu_time(10 * MS));
                costs.advance_to(60 * MS, ttl);
                costs.observe(&w8_short, gpu_time(10 * MS));
                if costs.is_fresh_for_kv(key4, 1_000) {
                    return Err("setup failed: contradicted width-4 shallow 12 ms stayed fresh".into());
                }
                if costs.decode_duration_key(key4, 10_000) != Some(14 * MS) {
                    return Err(format!(
                        "sibling invalidation changed held deep ranking from 14 ms to {:?}",
                        costs.decode_duration_key(key4, 10_000)
                    ));
                }

                // Refresh width-4 shallow at 9 ms without erasing the deep confirmation
                // obligation; the deep replay 28 ms must confirm rather than restart as an
                // initial spike against the retained 14 ms baseline.
                costs.advance_to(70 * MS, ttl);
                costs.observe(&w4_short, gpu_time(9 * MS));
                if !costs.is_fresh_for_kv(key4, 1_000)
                    || costs.decode_duration_key(key4, 1_000) != Some(9 * MS)
                {
                    return Err(format!(
                        "width-4 shallow refresh did not restore fresh 9 ms: fresh={} price={:?}",
                        costs.is_fresh_for_kv(key4, 1_000),
                        costs.decode_duration_key(key4, 1_000)
                    ));
                }
                if costs.is_fresh_for_kv(key4, 10_000)
                    || costs.decode_duration_key(key4, 10_000) != Some(14 * MS)
                {
                    return Err(format!(
                        "width-4 shallow refresh disturbed pending deep spike: fresh={} price={:?}",
                        costs.is_fresh_for_kv(key4, 10_000),
                        costs.decode_duration_key(key4, 10_000)
                    ));
                }

                costs.advance_to(80 * MS, ttl);
                costs.observe(&w4_deep, gpu_time(28 * MS));
                if !costs.is_fresh_for_kv(key4, 10_000)
                    || costs.decode_duration_key(key4, 10_000) != Some(28 * MS)
                {
                    return Err(format!(
                        "pending deep replay 28 ms was reclassified as an initial spike against retained 14 ms: fresh={} price={:?}",
                        costs.is_fresh_for_kv(key4, 10_000),
                        costs.decode_duration_key(key4, 10_000)
                    ));
                }
                if !costs.is_fresh_for_kv(key4, 1_000)
                    || costs.decode_duration_key(key4, 1_000) != Some(9 * MS)
                {
                    return Err(format!(
                        "deep confirmation disturbed refreshed shallow 9 ms: fresh={} price={:?}",
                        costs.is_fresh_for_kv(key4, 1_000),
                        costs.decode_duration_key(key4, 1_000)
                    ));
                }
                if !costs.is_fresh(key4) {
                    return Err(
                        "confirming the last pending spike did not restore graph-level Confirmed freshness"
                            .into(),
                    );
                }
                Ok(())
            }),
        ),
        (
            "pending-confirmation-order-with-both-strata-pending",
            Box::new(|| {
                let ttl = PolicyConfig::default().estimate_ttl_ns;
                let graphs = vec![t002_spec_graph(4)];
                let mut costs = ActionCosts::prepared(&graphs, 8).unwrap();
                let with_kv = |start_position: u64| {
                    let mut step = t002_spec_step(4);
                    step.lanes = vec![ScheduledLane {
                        request: RequestHandle { slot: 0, generation: 1 },
                        start_position,
                        tokens: 4,
                    }];
                    step
                };
                let short = with_kv(1_000);
                let deep = with_kv(10_000);
                let key = cost::Key::from_step(&short);

                costs.advance_to(10 * MS, ttl);
                costs.observe(&short, gpu_time(9 * MS));
                costs.advance_to(20 * MS, ttl);
                costs.observe(&short, gpu_time(9 * MS));
                costs.advance_to(30 * MS, ttl);
                costs.observe(&deep, gpu_time(10 * MS));

                // Both strata pending: deep 20 ms spike then shallow 15 ms spike.
                costs.advance_to(40 * MS, ttl);
                costs.observe(&deep, gpu_time(20 * MS));
                costs.advance_to(50 * MS, ttl);
                costs.observe(&short, gpu_time(15 * MS));
                if costs.is_fresh(key) {
                    return Err("two pending spikes left graph-level state fresh".into());
                }

                // Confirm the shallow pending stratum first; the deep pending stratum keeps the
                // graph-level summary StaleSingleSample.
                costs.advance_to(60 * MS, ttl);
                costs.observe(&short, gpu_time(15 * MS));
                if !costs.is_fresh_for_kv(key, 1_000)
                    || costs.decode_duration_key(key, 1_000) != Some(15 * MS)
                {
                    return Err(format!(
                        "shallow-first confirmation did not restore shallow 15 ms: fresh={} price={:?}",
                        costs.is_fresh_for_kv(key, 1_000),
                        costs.decode_duration_key(key, 1_000)
                    ));
                }
                if costs.is_fresh_for_kv(key, 10_000)
                    || costs.decode_duration_key(key, 10_000) != Some(10 * MS)
                {
                    return Err(format!(
                        "shallow confirmation disturbed pending deep 10 ms ranking: fresh={} price={:?}",
                        costs.is_fresh_for_kv(key, 10_000),
                        costs.decode_duration_key(key, 10_000)
                    ));
                }
                if costs.is_fresh(key) {
                    return Err(
                        "confirming shallow first set graph-level state Confirmed while deep remained pending"
                            .into(),
                    );
                }

                // Confirm the deep pending stratum last.
                costs.advance_to(70 * MS, ttl);
                costs.observe(&deep, gpu_time(20 * MS));
                if !costs.is_fresh_for_kv(key, 10_000)
                    || costs.decode_duration_key(key, 10_000) != Some(20 * MS)
                {
                    return Err(format!(
                        "deep-last confirmation did not restore deep 20 ms: fresh={} price={:?}",
                        costs.is_fresh_for_kv(key, 10_000),
                        costs.decode_duration_key(key, 10_000)
                    ));
                }
                if !costs.is_fresh_for_kv(key, 1_000)
                    || costs.decode_duration_key(key, 1_000) != Some(15 * MS)
                {
                    return Err(format!(
                        "deep-last confirmation disturbed shallow 15 ms: fresh={} price={:?}",
                        costs.is_fresh_for_kv(key, 1_000),
                        costs.decode_duration_key(key, 1_000)
                    ));
                }
                if !costs.is_fresh(key) {
                    return Err(
                        "confirming the last pending spike did not return graph-level state to Confirmed"
                            .into(),
                    );
                }
                Ok(())
            }),
        ),
        (
            "post-ttl-isolated-spike-preserves-stratum-ranking-and-confirms",
            Box::new(|| {
                let ttl = PolicyConfig::default().estimate_ttl_ns;
                let graphs = vec![t002_spec_graph(4)];
                let mut costs = ActionCosts::prepared(&graphs, 8).unwrap();
                let with_kv = |start_position: u64| {
                    let mut step = t002_spec_step(4);
                    step.lanes = vec![ScheduledLane {
                        request: RequestHandle { slot: 0, generation: 1 },
                        start_position,
                        tokens: 4,
                    }];
                    step
                };
                let short = with_kv(1_000);
                let deep = with_kv(10_000);
                let key = cost::Key::from_step(&short);

                costs.advance_to(10 * MS, ttl);
                costs.observe(&short, gpu_time(9 * MS));
                costs.advance_to(20 * MS, ttl);
                costs.observe(&short, gpu_time(9 * MS));
                costs.advance_to(30 * MS, ttl);
                costs.observe(&deep, gpu_time(10 * MS));
                let pre_spike_scalar = costs.duration(GraphKind::Speculative, 1, 4);
                if pre_spike_scalar != Some(9 * MS)
                    || costs.decode_duration_key(key, 10_000) != Some(10 * MS)
                {
                    return Err(format!(
                        "setup failed: pre-spike scalar={pre_spike_scalar:?} deep={:?}",
                        costs.decode_duration_key(key, 10_000)
                    ));
                }

                // Advance exactly past TTL for both strata, then inject an isolated post-TTL
                // slow spike. The retained deep median and scalar replay median must not move
                // until the follow-up replay confirms the sustained shift.
                let post_ttl = 30 * MS + ttl + 1;
                costs.advance_to(post_ttl, ttl);
                if costs.is_fresh_for_kv(key, 1_000) || costs.is_fresh_for_kv(key, 10_000) {
                    return Err("setup failed: strata remained fresh past TTL".into());
                }
                costs.observe(&deep, gpu_time(20 * MS));
                if costs.is_fresh_for_kv(key, 10_000) {
                    return Err("post-TTL deep 20 ms spike was accepted without confirmation".into());
                }
                if costs.decode_duration_key(key, 10_000) != Some(10 * MS) {
                    return Err(format!(
                        "post-TTL isolated spike altered retained deep median from 10 ms to {:?}",
                        costs.decode_duration_key(key, 10_000)
                    ));
                }
                if costs.decode_duration_key(key, 1_000) != Some(9 * MS) {
                    return Err(format!(
                        "post-TTL spike altered TTL-stale shallow retained ranking from 9 ms to {:?}",
                        costs.decode_duration_key(key, 1_000)
                    ));
                }
                if costs.duration(GraphKind::Speculative, 1, 4) != pre_spike_scalar {
                    return Err(format!(
                        "post-TTL isolated spike altered scalar replay median from {pre_spike_scalar:?} to {:?}",
                        costs.duration(GraphKind::Speculative, 1, 4)
                    ));
                }

                costs.advance_to(post_ttl + 1_000, ttl);
                costs.observe(&deep, gpu_time(20 * MS));
                if !costs.is_fresh_for_kv(key, 10_000)
                    || costs.decode_duration_key(key, 10_000) != Some(20 * MS)
                {
                    return Err(format!(
                        "post-TTL confirming replay did not confirm 20 ms: fresh={} price={:?}",
                        costs.is_fresh_for_kv(key, 10_000),
                        costs.decode_duration_key(key, 10_000)
                    ));
                }
                if costs.duration(GraphKind::Speculative, 1, 4) != Some(20 * MS) {
                    return Err(format!(
                        "post-TTL confirming replay did not reset scalar median to 20 ms: {:?}",
                        costs.duration(GraphKind::Speculative, 1, 4)
                    ));
                }
                if costs.is_fresh_for_kv(key, 1_000)
                    || costs.decode_duration_key(key, 1_000) != Some(20 * MS)
                {
                    return Err(format!(
                        "TTL-expired shallow stratum did not report stale fresh-neighbor pricing 20 ms: fresh={} price={:?}",
                        costs.is_fresh_for_kv(key, 1_000),
                        costs.decode_duration_key(key, 1_000)
                    ));
                }
                if !costs.is_fresh(key) {
                    return Err(
                        "confirming the last pending spike did not restore graph-level freshness"
                            .into(),
                    );
                }
                Ok(())
            }),
        ),
        (
            "ttl-boundary-timestamp-all-stale-fallback-and-packed-parity",
            Box::new(|| {
                let ttl = PolicyConfig::default().estimate_ttl_ns;
                let graphs = vec![t002_spec_graph(4)];
                let mut costs = ActionCosts::prepared(&graphs, 8).unwrap();
                let with_kv = |start_position: u64| {
                    let mut step = t002_spec_step(4);
                    step.lanes = vec![ScheduledLane {
                        request: RequestHandle { slot: 0, generation: 1 },
                        start_position,
                        tokens: 4,
                    }];
                    step
                };
                let short = with_kv(1_000);
                let deep = with_kv(10_000);
                let key = cost::Key::from_step(&short);
                let kv_short = 1_000u64;
                let kv_deep = 10_000u64;
                let kv_unmeasured = 40_000u64;

                costs.advance_to(1_000, ttl);
                costs.observe(&deep, gpu_time(12 * MS));
                costs.advance_to(2_000, ttl);
                costs.observe(&short, gpu_time(9 * MS));

                // Immediately before TTL equality the deep stratum is still fresh.
                costs.advance_to(1_000 + ttl - 1, ttl);
                if !costs.is_fresh_for_kv(key, kv_deep)
                    || costs.decode_duration_key(key, kv_deep) != Some(12 * MS)
                {
                    return Err(format!(
                        "deep stratum was not fresh one nanosecond before TTL: fresh={} price={:?}",
                        costs.is_fresh_for_kv(key, kv_deep),
                        costs.decode_duration_key(key, kv_deep)
                    ));
                }

                // At exact TTL equality the deep stratum is stale while the shallower
                // observation remains fresh. The fresh shallow measurement prices both the
                // stale exact stratum and unmeasured lookups, with packed/direct parity.
                costs.advance_to(1_000 + ttl, ttl);
                if costs.is_fresh_for_kv(key, kv_deep) {
                    return Err("stratum was fresh at exact TTL equality".into());
                }
                if !costs.is_fresh_for_kv(key, kv_short) {
                    return Err("shallow stratum unexpectedly stale at deep TTL boundary".into());
                }
                let direct_deep = costs.decode_duration_key(key, kv_deep);
                if direct_deep != Some(9 * MS) {
                    return Err(format!(
                        "TTL-stale exact deep stratum did not use fresh shallow neighbour 9 ms: got {direct_deep:?}"
                    ));
                }
                if costs.decode_duration_key(key, kv_unmeasured) != Some(9 * MS)
                    || !costs.is_fresh_for_kv(key, kv_unmeasured)
                {
                    return Err(format!(
                        "unmeasured 40,000-KV prediction did not use fresh shallow 9 ms: fresh={} price={:?}",
                        costs.is_fresh_for_kv(key, kv_unmeasured),
                        costs.decode_duration_key(key, kv_unmeasured)
                    ));
                }
                let unmeasured_obs = costs
                    .observation_for_kv(key, kv_unmeasured)
                    .ok_or("missing unmeasured observation")?;
                if unmeasured_obs.0 != 9 * MS
                    || unmeasured_obs.1 != Some(2_000)
                    || !unmeasured_obs.2
                {
                    return Err(format!(
                        "unmeasured prediction reported {:?}; expected fresh 9 ms at used-neighbour timestamp 2000",
                        unmeasured_obs
                    ));
                }
                let direct_deep_ns = direct_deep.ok_or("missing direct deep price")?;
                let packed = costs
                    .packed_round_shapes()
                    .find(|shape| shape.batch == 1 && shape.width == 4 && shape.tokens == 4)
                    .ok_or("missing packed width-4 shape")?;
                if packed.duration_for(kv_deep) != direct_deep_ns {
                    return Err(format!(
                        "packed TTL-stale deep lookup priced {} ns; direct price is {direct_deep_ns} ns",
                        packed.duration_for(kv_deep)
                    ));
                }
                if packed.duration_for(kv_short) != 9 * MS
                    || packed.duration_for(kv_unmeasured) != 9 * MS
                {
                    return Err(format!(
                        "packed fresh/unmeasured lookups diverged: short={} unmeasured={}; expected 9 ms",
                        packed.duration_for(kv_short),
                        packed.duration_for(kv_unmeasured)
                    ));
                }

                // Once every stratum is stale, retained medians are the all-stale fallback
                // and packed/direct lookups agree while unmeasured timestamps use the
                // retained neighbour actually selected.
                costs.advance_to(2_000 + ttl, ttl);
                if costs.is_fresh_for_kv(key, kv_short)
                    || costs.is_fresh_for_kv(key, kv_deep)
                    || costs.is_fresh_for_kv(key, kv_unmeasured)
                {
                    return Err("all-stale fallback unexpectedly reported fresh".into());
                }
                let stale_direct_deep = costs.decode_duration_key(key, kv_deep);
                if stale_direct_deep != Some(12 * MS)
                    || costs.decode_duration_key(key, kv_short) != Some(9 * MS)
                    || costs.decode_duration_key(key, kv_unmeasured) != Some(12 * MS)
                {
                    return Err(format!(
                        "all-stale fallback prices diverged: deep={:?} short={:?} unmeasured={:?}",
                        stale_direct_deep,
                        costs.decode_duration_key(key, kv_short),
                        costs.decode_duration_key(key, kv_unmeasured)
                    ));
                }
                let stale_obs = costs
                    .observation_for_kv(key, kv_unmeasured)
                    .ok_or("missing all-stale unmeasured observation")?;
                if stale_obs.0 != 12 * MS || stale_obs.1 != Some(1_000) || stale_obs.2 {
                    return Err(format!(
                        "all-stale unmeasured prediction reported {:?}; expected retained 12 ms from timestamp 1000 and stale",
                        stale_obs
                    ));
                }
                let stale_direct_deep_ns =
                    stale_direct_deep.ok_or("missing all-stale direct deep price")?;
                let stale_packed = costs
                    .packed_round_shapes()
                    .find(|shape| shape.batch == 1 && shape.width == 4 && shape.tokens == 4)
                    .ok_or("missing all-stale packed width-4 shape")?;
                if stale_packed.duration_for(kv_deep) != stale_direct_deep_ns
                    || stale_packed.duration_for(kv_short) != 9 * MS
                    || stale_packed.duration_for(kv_unmeasured) != 12 * MS
                {
                    return Err(format!(
                        "all-stale packed lookups diverged: deep={} short={} unmeasured={}",
                        stale_packed.duration_for(kv_deep),
                        stale_packed.duration_for(kv_short),
                        stale_packed.duration_for(kv_unmeasured)
                    ));
                }
                Ok(())
            }),
        ),
    ];
    run_cases(cases);
}

// ---------------------------------------------------------------------------
// DSF-B005 / T005: narrow GPU-confidence round updates deep forecasts
// ---------------------------------------------------------------------------

#[test]
fn t005_narrow_gpu_confidence_round_updates_deep_forecasts_without_calibrating_unverified_depths() {
    let mut s = campaign_engine(1, true);
    s.capabilities.speculative_allocations = vec![(1, 7, 8, 8, PrefixAllocation::Gpu)];
    let handle = add_req(&mut s, 1, 64, 4096);
    {
        let request = s.request_mut(handle).unwrap();
        request.phase = RequestPhase::Decode;
        request.consumed_tokens = 80;
        request.scheduled_consumed = 80;
        request.generated_tokens = 17;
    }
    let round = ScheduledStep {
        kind: GraphKind::Speculative,
        batch_capacity: 1,
        draft_tokens: 7,
        token_capacity: 8,
        packed_token_capacity: 8,
        mixed: None,
        requires_feedback: false,
        lanes: vec![ScheduledLane {
            request: handle,
            start_position: 80,
            tokens: 3,
        }],
    };
    let mut records = vec![CompletionRecord::default(); s.limits.request_capacity()];
    let confidence = vec![vec![0.95f32; 7]];
    let realized = vec![(0usize, 0usize, 0.5f64), (0usize, 2usize, 0.0f64), (0usize, 4usize, 0.0f64)];
    for step_index in 0..16u32 {
        let generated = 18 + step_index as i64;
        records[handle.slot as usize] = CompletionRecord {
            status: 1,
            generated_tokens: generated,
            vector: Some(TokenVector {
                emitted_count: 1,
                offered_drafts: 5,
                verification_width: 8,
                ..Default::default()
            }),
            ..Default::default()
        };
        s.request_mut(handle).unwrap().generated_tokens = generated as u32;
        s.observe_packed_forecasts(&round, &records, &confidence, &realized);
    }
    let depth0_global_cal = s.forecasts.calibration_factor(0);
    let depth0_request_cal = s.forecasts.request_calibration_factor(handle, 0);
    assert!(
        depth0_global_cal < 0.75,
        "realized depth 0 global calibration should reflect observed 0.5 vs predicted 0.95, got {depth0_global_cal}",
    );
    assert!(
        depth0_request_cal < 0.75,
        "realized depth 0 request calibration should reflect observed 0.5 vs predicted 0.95, got {depth0_request_cal}",
    );
    for depth in 3..=6 {
        let geometric_prior = 0.5f64.powi(depth as i32 + 1);
        let population = f64::from(s.forecasts.population[depth]);
        assert!(
            population > geometric_prior + 0.25,
            "depth {depth} population prior should advance from GPU confidence above geometric prior {geometric_prior}, got {population}",
        );
        assert!(
            (s.forecasts.calibration_factor(depth) - depth0_global_cal).abs() < 1e-12,
            "unverified depth {depth} global calibration must inherit verified depth 0 ({depth0_global_cal}), got {}",
            s.forecasts.calibration_factor(depth),
        );
        assert!(
            (s.forecasts.request_calibration_factor(handle, depth) - depth0_request_cal).abs() < 1e-12,
            "unverified depth {depth} request calibration must inherit verified depth 0 ({depth0_request_cal}), got {}",
            s.forecasts.request_calibration_factor(handle, depth),
        );
    }
    assert_eq!(s.forecasts.surplus_depth_one_entries(), 16);
    assert_eq!(s.forecasts.surplus_deep_entries(), 16);
}

// ---------------------------------------------------------------------------
// DSF-B006 / T006: retraction/readmission age preservation and long-prefill aging
// ---------------------------------------------------------------------------

fn t006_sample_round(scheduler: &mut RequestScheduler, fence: u64) -> ScheduledStep {
    let plan = scheduler.plan().unwrap();
    let step = plan.step.clone();
    scheduler.commit(&plan, Fence(fence)).unwrap();
    if matches!(
        step.kind,
        GraphKind::Init | GraphKind::Restore | GraphKind::Snapshot | GraphKind::Vision
    ) {
        let records = state_records_local(scheduler, &plan, Fence(fence));
        scheduler.complete(Fence(fence), &records, Default::default()).unwrap();
        return step;
    }
    let mut output = vec![CompletionRecord::default(); scheduler.limits.request_capacity()];
    for lane in &step.lanes {
        let request = scheduler.request(lane.request).unwrap();
        output[lane.request.slot as usize] = CompletionRecord {
            generation: lane.request.generation as i64,
            submission_sequence: fence as i64,
            consumed_tokens: (lane.start_position + lane.tokens as u64) as i64,
            generated_tokens: request.generated_tokens as i64 + 1,
            token_id: 100,
            status: 1,
            ..Default::default()
        };
    }
    scheduler
        .complete(Fence(fence), &output, Default::default())
        .unwrap();
    step
}

fn t006_growable(tokens: usize, max_new: u32) -> RequestSpec {
    RequestSpec {
        growable_output: true,
        ..spec_request(vec![0; tokens], max_new)
    }
}

#[test]
fn t006_retracted_request_retains_arrival_age_and_aging_prevents_long_prefill_starvation() {
    let cases: Vec<(&'static str, Box<dyn FnOnce() -> TestResult>)> = vec![
        (
            "retraction-readmission-preserves-arrival-and-last-output",
            Box::new(|| {
                let mut s = super::tests::scheduler(2, 6, 4);
                s.enable_publications();
                let original_arrival = s.now_ns;
                let older = s.admit(t006_growable(60, 400)).unwrap();
                let newer = s.admit(t006_growable(60, 400)).unwrap();
                let mut fence = 1;
                while !s.request(newer).unwrap().preempted() {
                    t006_sample_round(&mut s, fence);
                    fence += 1;
                    assert!(fence < 1000, "no request ran out of pages");
                }
                if s.request(older).unwrap().preempted() {
                    return Err("older request was preempted instead of newest".into());
                }
                let request = s.request(newer).unwrap();
                let tokens = request.tokens().to_vec();
                let remaining = 400 - request.generated_tokens;
                let last_output_ns = s.now_ns;
                // Publish the preempted request's terminal checkpoint and retire it.
                let plan = s.phase_plan(GraphKind::Snapshot, Some(newer));
                let snap_fence = Fence(s.submitted.0 + 1);
                s.commit(&plan, snap_fence).unwrap();
                let records = state_records_local(&s, &plan, snap_fence);
                s.complete(snap_fence, &records, Default::default()).unwrap();
                s.take_publications();
                let checkpoint = s.finish(newer).unwrap().unwrap();
                s.cancel(older).unwrap();
                s.advance_to(s.now_ns + 5_000 * MS).unwrap();
                // Runtime readmits the continuation with its carried original arrival and
                // last output publication time.
                let resumed = s
                    .admit(RequestSpec {
                        prompt: tokens,
                        growable_output: true,
                        ..spec_request(vec![0; 1], remaining)
                    })
                    .unwrap();
                if s.request(resumed).unwrap().prefix() != Some(checkpoint) {
                    return Err("readmitted request did not restore published checkpoint".into());
                }
                s.set_arrival(resumed, original_arrival, Some(last_output_ns)).unwrap();
                let req = s.request(resumed).unwrap();
                if req.accounting.arrival_ns != original_arrival {
                    return Err(format!(
                        "readmitted arrival {} != original {original_arrival}",
                        req.accounting.arrival_ns
                    ));
                }
                if req.accounting.first_output_wait_ns != last_output_ns.max(original_arrival) {
                    return Err(format!(
                        "readmitted first_output_wait {} != last_output {last_output_ns}",
                        req.accounting.first_output_wait_ns
                    ));
                }
                Ok(())
            }),
        ),
        (
            "aging-prioritizes-older-long-prefill",
            Box::new(|| {
                // One decoding request plus two prefilling requests need three active lanes.
                let mut s = campaign_engine(4, false);
                let decoder = add_req(&mut s, 1, 64, 1024);
                ready(&mut s, &[decoder]);
                let old_arrival = s.now_ns;
                let old = add_req(&mut s, 2, 512, 64);
                s.set_arrival(old, old_arrival, None).unwrap();
                initialize_handle(&mut s, old);
                s.advance_to(old_arrival + 500 * MS).unwrap();
                let fresh = add_req(&mut s, 3, 512, 64);
                initialize_handle(&mut s, fresh);
                let old_wait = s.request(old).unwrap().accounting.first_output_wait_ns;
                if old_wait != old_arrival {
                    return Err(format!(
                        "old request wait start {old_wait} != arrival {old_arrival}"
                    ));
                }
                let (values, _, _) = s.lane_values(s.window_remaining().unwrap());
                let old_value = values[old.slot as usize].first_output_value;
                let fresh_value = values[fresh.slot as usize].first_output_value;
                if !(old_value > 0.0 && old_value > fresh_value) {
                    return Err(format!(
                        "older long prefill age value {old_value} not greater than fresh arrival {fresh_value}"
                    ));
                }
                Ok(())
            }),
        ),
        (
            "bounded-progress-under-shorter-arrivals",
            Box::new(|| {
                let mut s = campaign_engine(4, false);
                let old = add_req(&mut s, 1, 1024, 32);
                let old_arrival = s.now_ns;
                s.set_arrival(old, old_arrival, None).unwrap();
                initialize_handle(&mut s, old);
                let mut short_next = 0u32;
                // Fill remaining active lanes with much shorter arrivals, then keep replenishing
                // them as they finish while the old long prefill is still pending.
                while short_next < 3 && s.has_available_slot() {
                    let short = add_req(&mut s, 100 + short_next, 64, 1);
                    initialize_handle(&mut s, short);
                    short_next += 1;
                }
                let mut old_progress_rounds = 0usize;
                for round in 0..128 {
                    if s.request(old).map(|r| r.phase).ok() != Some(RequestPhase::Prefill) {
                        break;
                    }
                    if short_next < 8 && s.has_available_slot() {
                        let short = add_req(&mut s, 100 + short_next, 64, 1);
                        initialize_handle(&mut s, short);
                        short_next += 1;
                    }
                    let plan = s.plan().ok_or_else(|| "plan failed".to_string())?;
                    let fence = Fence(s.submitted.0 + 1);
                    s.commit(&plan, fence).map_err(|error| format!("commit failed: {error}"))?;
                    s.advance_to(s.now_ns + plan.estimated_duration_ns())
                        .map_err(|error| format!("advance failed: {error}"))?;
                    complete_timed(
                        &mut s,
                        &plan,
                        fence,
                        0,
                        true,
                        gpu_time(plan.estimated_duration_ns()),
                    );
                    if plan
                        .lanes
                        .iter()
                        .any(|lane| lane.request.slot == old.slot)
                    {
                        old_progress_rounds += 1;
                    }
                    if round == 127 && s.request(old).map(|r| r.phase).ok() == Some(RequestPhase::Prefill) {
                        return Err(format!(
                            "old 1024-token prefill remained starved after 128 rounds with {short_next} shorter arrivals"
                        ));
                    }
                }
                if old_progress_rounds == 0 {
                    return Err("old long prefill never received a scheduled round".into());
                }
                if short_next < 3 {
                    return Err(format!(
                        "only {short_next} shorter arrivals were introduced; expected bounded-progress contention"
                    ));
                }
                Ok(())
            }),
        ),
    ];
    run_cases(cases);
}

// ---------------------------------------------------------------------------
// DSF-B007 / T007: admission GPU prefix-hit accounting / requeue double counting
// ---------------------------------------------------------------------------

#[test]
fn t007_one_token_hit_and_requeued_admission_prefix_metric() {
    let mut s = super::tests::scheduler(2, 16, 8);
    let seed_checkpoint = finish_prompt_checkpoint(&mut s, vec![99], 1);
    assert!(seed_checkpoint.is_some(), "seed 1-token terminal checkpoint must publish");
    let before = s.stats();
    // A long prompt sharing only the single seed token still counts as a request-level hit.
    let prompt: Vec<u32> = std::iter::once(99).chain(1..128).collect();
    let first = s.admit(spec_request(prompt.clone(), 4)).unwrap();
    let after_first = s.stats();
    assert_eq!(after_first.cache_hits, before.cache_hits + 1);
    assert_eq!(s.request(first).unwrap().reused_prompt_tokens(), 1);
    assert_eq!(s.request(first).unwrap().gpu_lookup_tokens(), 1);
    // Cancel the assignment before any text admission/prefill, then requeue/re-admit it.
    s.cancel(first).unwrap();
    let requeued = s.admit(spec_request(prompt, 4)).unwrap();
    let after_requeue = s.stats();
    assert_eq!(s.request(requeued).unwrap().reused_prompt_tokens(), 1);
    assert_eq!(s.request(requeued).unwrap().gpu_lookup_tokens(), 1);
    assert!(
        after_requeue.cache_hits >= after_first.cache_hits,
        "re-admission must record lookup accounting"
    );

    // An inbound host restore extending a GPU miss must not be reported as GPU lookup length;
    // the worker histogram test uses this original GPU length instead of total reused tokens.
    let mut host = super::tests::scheduler(2, 32, 8);
    let host_spec = spec_request(vec![42; 70], 4);
    let host_plan = host.plan_admission(&host_spec).unwrap();
    assert_eq!(host_plan.resident_tokens(), 0);
    let host_key = host_plan.history().key_at(64).unwrap();
    let host_admitted = host
        .admit_planned(
            host_spec,
            host_plan,
            Some(crate::scheduler::InboundRequest {
                key: host_key,
                consumed_tokens: 64,
                pages: 1,
            }),
        )
        .unwrap();
    let host_request = host.request(host_admitted.handle).unwrap();
    assert_eq!(host_request.reused_prompt_tokens(), 64);
    assert_eq!(
        host_request.gpu_lookup_tokens(),
        0,
        "host restoration on a GPU miss must not count as GPU prefix lookup length"
    );
}

// ---------------------------------------------------------------------------
// DSF-B008 / T008: request-level hit ratio saturates without token-weighted denominator
// ---------------------------------------------------------------------------

#[test]
fn t008_metrics_distinguish_request_hits_from_token_weighted_reuse() {
    let mut s = super::tests::scheduler(3, 32, 16);
    assert!(finish_prompt_checkpoint(&mut s, vec![99], 1).is_some());
    let seed2: Vec<u32> = (200..264).collect();
    assert!(finish_prompt_checkpoint(&mut s, seed2.clone(), 1).is_some());
    // Start a measurement window after seeding.
    s.stats.cache_lookups = 0;
    s.stats.cache_hits = 0;
    s.stats.reused_tokens = 0;
    s.stats.cache_lookup_tokens = 0;

    // Request A reuses 1 token out of a 512-token prompt.
    let prompt_a: Vec<u32> = std::iter::once(99).chain(0..511).collect();
    let a = s.admit(spec_request(prompt_a, 4)).unwrap();
    // Request B reuses a 64-token prefix out of a 1024-token prompt.
    let prompt_b: Vec<u32> = seed2.iter().copied().chain(0..960).collect();
    let b = s.admit(spec_request(prompt_b, 4)).unwrap();
    let stats = s.stats();
    assert_eq!(s.request(a).unwrap().reused_prompt_tokens(), 1);
    assert_eq!(s.request(b).unwrap().reused_prompt_tokens(), 64);
    assert_eq!(stats.cache_lookups, 2);
    assert_eq!(stats.cache_hits, 2);
    let request_level_ratio = stats.cache_hits as f64 / stats.cache_lookups as f64;
    assert!((request_level_ratio - 1.0).abs() < 1e-12);
    assert_eq!(stats.reused_tokens, 65);
    assert_eq!(stats.cache_lookup_tokens, 1536);
    let token_weighted_ratio = stats.reused_tokens as f64 / stats.cache_lookup_tokens as f64;
    assert!(
        (token_weighted_ratio - 65.0 / 1536.0).abs() < 1e-12,
        "token-weighted reuse ratio {token_weighted_ratio} must be 65/1536"
    );
}

// ---------------------------------------------------------------------------
// DSF-B009 / T009: cache_salt prefix-cache namespace isolation
// ---------------------------------------------------------------------------

#[test]
fn t009_cache_salt_namespace_isolation_contract_and_digest_behavior() {
    // Existing unsalted digest behavior must remain deterministic and backward compatible.
    let mut unsalted_a = crate::cache::PrefixHistory::with_core_parameters([3; 32], [("alpha", 0.5f32)]);
    let mut unsalted_b = crate::cache::PrefixHistory::with_core_parameters([3; 32], [("alpha", 0.5f32)]);
    let tokens: Vec<u32> = (0..128).collect();
    unsalted_a.append(&tokens, &[]).unwrap();
    unsalted_b.append(&tokens, &[]).unwrap();
    assert_eq!(unsalted_a.aligned_boundaries(), unsalted_b.aligned_boundaries());

    // Same-salt GPU lookup isolates cross-salt requests, including an unaligned 70-token
    // checkpoint endpoint (not a page or hash-block multiple).
    let mut s = super::tests::scheduler(4, 64, 16);
    let shared: Vec<u32> = (10..80).collect();
    assert!(finish_prompt_checkpoint_with_salt(&mut s, shared.clone(), 1, Some("tenant-a")).is_some());
    let longer: Vec<u32> = shared.iter().copied().chain(1000..1060).collect();
    let plan = |s: &mut RequestScheduler, salt: Option<&str>| {
        s.plan_admission_with_core_parameters_and_salt(
            &spec_request(longer.clone(), 4),
            &Default::default(),
            salt,
        )
        .unwrap()
        .resident_tokens()
    };
    assert_eq!(plan(&mut s, Some("tenant-a")), 70);
    assert_eq!(plan(&mut s, Some("tenant-b")), 0);
    assert_eq!(plan(&mut s, None), 0);
    assert_eq!(plan(&mut s, Some("")), 0);
    let cross_plan = s
        .plan_admission_with_core_parameters_and_salt(
            &spec_request(longer.clone(), 4),
            &Default::default(),
            Some("tenant-b"),
        )
        .unwrap();
    let admitted = s
        .admit_planned(spec_request(longer, 4), cross_plan, None)
        .unwrap();
    assert_eq!(s.request(admitted.handle).unwrap().reused_prompt_tokens(), 0);
    assert_eq!(s.request(admitted.handle).unwrap().gpu_lookup_tokens(), 0);
}

// ---------------------------------------------------------------------------
// DSF-B010 / T010: in-flight prefix checkpoint coalescing wait
// ---------------------------------------------------------------------------

#[test]
fn t010_inflight_prefix_coalesce_wait_contract_and_cold_follower_behavior() {
    // Characterise baseline default-off: a follower arriving while a leader is still prefilling
    // the shared prefix sees no ready resident checkpoint and would admit cold.
    let mut baseline = super::tests::scheduler(4, 32, 16);
    baseline.policy.checkpoint_extra_work_fraction = 2.0;
    let mut leader_spec = spec_request(vec![7; 128], 8);
    leader_spec.message_boundaries = vec![64];
    let leader = baseline.admit(leader_spec.clone()).unwrap();
    let follower_plan = baseline.plan_admission(&leader_spec).unwrap();
    assert_eq!(follower_plan.resident_tokens(), 0);
    let follower = baseline.admit(leader_spec).unwrap();
    let stats = baseline.stats();
    assert_eq!(baseline.request(follower).unwrap().reused_prompt_tokens(), 0);
    assert_eq!(stats.cache_hits, 0);
    assert_ne!(leader, follower);
    assert_eq!(
        baseline.policy().prefix_coalesce_max_wait_ms,
        0,
        "default policy must keep coalescing wait disabled"
    );

    // Enabled bounded coalescing identifies the in-flight leader on its planned boundary.
    let mut enabled = campaign_engine(4, false);
    let mut policy = PolicyConfig::throughput();
    policy.prefix_coalesce_wait_fraction = 1.5;
    policy.prefix_coalesce_min_wait_ms = 50;
    policy.prefix_coalesce_max_wait_ms = 1000;
    enabled.configure_policy(policy).unwrap();
    assert!(enabled.policy().prefix_coalesce_max_wait_ms > 0);
    let enabled_leader_spec = spec_request(vec![7; 128], 8);
    let enabled_leader = enabled.admit(enabled_leader_spec.clone()).unwrap();
    let plan = enabled.plan_admission(&enabled_leader_spec).unwrap();
    assert_eq!(plan.resident_tokens(), 0);
    let detected = enabled
        .inflight_prefix_leader(&plan)
        .expect("enabled coalescing must identify an in-flight prefix leader");
    assert_eq!(detected.handle, enabled_leader);
    assert!(detected.matched_tokens >= 64);
    assert!(enabled.is_prefix_leader_active(detected));

    // Snapshot pressure can make an interior storage-quoted checkpoint cut infeasible even
    // when the non-storage estimate still lists it; leader detection must use the feasible
    // selection so followers never wait for a checkpoint that cannot be captured.
    let mut pressure = campaign_engine(4, false);
    pressure.prefill_graphs(&[64, 128, 256, 512]).unwrap();
    let mut pressure_policy = PolicyConfig::throughput();
    pressure_policy.checkpoint_extra_work_fraction = 0.5;
    pressure_policy.prefix_coalesce_wait_fraction = 1.5;
    pressure_policy.prefix_coalesce_min_wait_ms = 50;
    pressure_policy.prefix_coalesce_max_wait_ms = 1000;
    pressure.configure_policy(pressure_policy).unwrap();
    for cap in [64usize, 128, 256, 512] {
        set_cost(
            &mut pressure,
            GraphKind::Prefill,
            1,
            cap,
            cap as u64 * 100_000,
        );
    }
    set_cost(&mut pressure, GraphKind::Snapshot, 1, 1, 100_000);
    let mut long_spec = spec_request(vec![1; 200], 8);
    long_spec.message_boundaries = vec![100, 200];
    let long_leader = pressure.admit(long_spec).unwrap();
    let follower_tokens: Vec<u32> = std::iter::repeat(1)
        .take(100)
        .chain(std::iter::repeat(2).take(100))
        .collect();
    let long_follower = spec_request(follower_tokens, 8);
    let long_plan = pressure.plan_admission(&long_follower).unwrap();
    let matched = pressure
        .inflight_prefix_leader(&long_plan)
        .expect("planned 100-token message cut should identify the leader before pressure");
    assert_eq!(matched.handle, long_leader);
    assert_eq!(matched.matched_tokens, 100);
    let mut held = Vec::new();
    while let Some(snapshot) = pressure.reserve_snapshot(0) {
        held.push(snapshot);
    }
    assert!(pressure.free_snapshots.is_empty());
    assert!(
        pressure.inflight_prefix_leader(&long_plan).is_none(),
        "storage-infeasible 100-token cut must not identify a leader while snapshots are exhausted"
    );
    drop(held);
}
