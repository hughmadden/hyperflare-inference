/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Campaign regression test for DSF-B001 (pipelined errored request drain / forecast pollution).
//! These tests are intentionally written as behaviour-revealing baselines: each `tNNN_*` test
//! exercises the pre-fix invariant and records honestly whether the invariant already holds.

use super::*;
use crate::execution::{
    ExecutionTiming, GraphDescriptor, GraphKind, PrefixAllocation, SamplingMode, TokenVector,
};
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
            async_grammar_graphs: vec![],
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
        prefill_only: false,
        growable_output: false,
        preserve_message_anchor: false,
        cache_write_policy: Default::default(),
    }
}

fn add_req(s: &mut RequestScheduler, id: u32, prompt: usize, output: u32) -> RequestHandle {
    s.admit(spec_request(vec![id; prompt], output)).unwrap()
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
            async_grammar_graphs: vec![],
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
                async_grammar_graphs: vec![],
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
        grammar_delivery: false,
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
                for (frame2_status, gen_delta, tok_id, frozen_consumed_frame) in
                    [(1, 2i64, 42i64, false), (1, 0i64, -1i64, true),
                     (1, 0i64, -1i64, false), (2, 2i64, 42i64, false)]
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
                    r2.consumed_tokens = if frozen_consumed_frame {
                        frozen_consumed as i64
                    } else {
                        (frame2.lanes[0].start_position + frame2.lanes[0].tokens as u64) as i64
                    };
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
                    assert!(
                        !s.forecasts.has_request_forecast(h),
                        "draining errored speculative lane retained a request forecast"
                    );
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
