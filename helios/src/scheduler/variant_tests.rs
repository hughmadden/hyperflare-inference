/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;
use crate::execution::{ExecutionTiming, GraphDescriptor, GraphKind, SamplingMode, TokenVector};
use crate::model::{
    CoreParameters,
    contract::{CoreParameter, CoreParameterRange},
};
use std::collections::BTreeMap;

fn core_param_defs() -> Vec<CoreParameter> {
    vec![CoreParameter {
        name: "loop_cd_omega".into(),
        default_value: 0.0,
        range: Some(CoreParameterRange { min: 0.0, max: 1.0 }),
    }]
}

fn omega(value: f32) -> CoreParameters {
    BTreeMap::from([("loop_cd_omega".into(), value)])
}

fn variant_graphs(max_batch: usize, t2_speculative: bool) -> Vec<GraphDescriptor> {
    let mut graphs = Vec::new();
    let make = |name: String,
                variant: &str,
                kind: GraphKind,
                batch: usize,
                tokens: usize,
                drafts: usize,
                packed: usize,
                ns: u64| GraphDescriptor {
        name,
        variant: variant.to_owned(),
        kind,
        sampling_mode: SamplingMode::General,
        handle: 1,
        batch_capacity: batch,
        token_capacity: tokens,
        prefill_capacity: 0,
        packed_token_capacity: packed,
        draft_tokens: drafts,
        confidence_width: 0,
        estimated_duration_ns: ns,
        input_bindings: vec![],
        tuned_bindings: vec![],
    };

    // Shared maintenance graphs (variant = "")
    for kind in [GraphKind::Init, GraphKind::Restore, GraphKind::Snapshot] {
        for batch in 1..=max_batch {
            graphs.push(make(format!("{kind:?}-{batch}"), "", kind, batch, 1, 0, 0, 100_000));
        }
    }

    // Per-variant Prefill, Decode, and optional Speculative graphs with distinct durations
    for (variant, mult) in [("", 1u64), ("t2", 2u64), ("t3", 3u64)] {
        let suffix = if variant.is_empty() {
            String::new()
        } else {
            format!("-{variant}")
        };
        for cap in [64usize, 128, 256, 512] {
            graphs.push(make(
                format!("Prefill-{cap}{suffix}"),
                variant,
                GraphKind::Prefill,
                1,
                cap,
                0,
                0,
                cap as u64 * 10_000 * mult,
            ));
        }
        for batch in 1..=max_batch {
            graphs.push(make(
                format!("Decode-{batch}{suffix}"),
                variant,
                GraphKind::Decode,
                batch,
                1,
                0,
                0,
                1_000_000 * mult,
            ));
            if variant != "t2" || t2_speculative {
                for width in [1usize, 4] {
                    graphs.push(make(
                        format!("Speculative-{batch}-{width}{suffix}"),
                        variant,
                        GraphKind::Speculative,
                        batch,
                        width,
                        width - 1,
                        batch * width,
                        (1_100_000 + width as u64 * 50_000) * mult,
                    ));
                }
            }
        }
    }
    graphs
}

fn multi_variant_scheduler(max_batch: usize, t2_speculative: bool, with_spec: bool) -> RequestScheduler {
    multi_variant_scheduler_with_params(max_batch, t2_speculative, with_spec, core_param_defs())
}

fn multi_variant_scheduler_with_params(
    max_batch: usize,
    t2_speculative: bool,
    with_spec: bool,
    core_parameters: Vec<CoreParameter>,
) -> RequestScheduler {
    let limits = SchedulerLimits {
        request_slots: max_batch,
        max_active: max_batch,
        max_sequence_tokens: 1024,
        prefill_chunk_size: 512,
        pages: 64,
        snapshots: 32,
    };
    let caps = SchedulerCapabilities {
        completion_token_capacity: 8,
        speculative_allocations: vec![],
        vocabulary: 32_000,
        page_tokens: 64,
        vision: crate::model::VisionCapabilities::disabled(),
        draft_pages_per_request: 1,
        completion_inputs: vec![],
        state_rows_per_request: None,
        core_parameters,
    };
    let mut scheduler = RequestScheduler::new([0x42; 32], limits, caps).unwrap();
    if with_spec {
        scheduler.enable_speculation(&[1, 4]).unwrap();
    }
    let mut graphs = variant_graphs(max_batch, t2_speculative);
    if !with_spec {
        graphs.retain(|g| g.kind != GraphKind::Speculative);
    }
    scheduler.configure_variants(&["", "t2", "t3"], &graphs).unwrap();
    // Mark all graphs measured so policy picks deterministically without cold refresh noise.
    for g in &graphs {
        let variant = match g.variant.as_str() {
            "" => scheduler.step_variant_for(g.kind, 0),
            "t2" => scheduler.step_variant_for(g.kind, 1),
            "t3" => scheduler.step_variant_for(g.kind, 2),
            _ => unreachable!(),
        };
        scheduler.costs.set_measured(
            &ScheduledStep {
                kind: g.kind,
                variant,
                batch_capacity: g.batch_capacity,
                token_capacity: g.token_capacity,
                packed_token_capacity: g.packed_token_capacity,
                draft_tokens: g.draft_tokens,
                mixed: None,
                lanes: vec![],
                requires_feedback: false,
            },
            g.estimated_duration_ns,
        );
    }
    scheduler
}

fn admit_variant(
    scheduler: &mut RequestScheduler,
    tokens: Vec<u32>,
    max_new_tokens: u32,
    variant: u16,
    params: &CoreParameters,
) -> RequestHandle {
    let spec = RequestSpec {
        message_boundaries: vec![],
        prompt: tokens,
        conditioning: vec![],
        max_new_tokens,
        grammar_constrained: false,
        prompt_logprobs: false,
        growable_output: true,
        preserve_message_anchor: false,
    };
    let plan = scheduler
        .plan_admission_with_variant_and_core_parameters(&spec, variant, params)
        .unwrap();
    scheduler.admit_planned(spec, plan, None).unwrap().handle
}

fn execute_step(scheduler: &mut RequestScheduler, plan: &ScheduledPlan, fence: u64, duration_ns: u64) {
    let step = &plan.step;
    scheduler.commit(plan, Fence(fence)).unwrap();
    let mut records = vec![CompletionRecord::default(); scheduler.limits.request_capacity()];
    for lane in &step.lanes {
        let live = scheduler.request(lane.request).unwrap();
        let slot = lane.request.slot as usize;
        let is_prefill = step.kind.is_prefill();
        let is_decode = matches!(step.kind, GraphKind::Decode | GraphKind::Speculative);
        let generated = if is_prefill {
            let end = lane.start_position + lane.tokens as u64;
            live.generated_tokens as i64 + i64::from(end == live.prompt_tokens as u64)
        } else if step.kind == GraphKind::Speculative && lane.tokens > 1 {
            // Variant 0 accepts 1 draft (2 tokens), variant 2 accepts 3 drafts (4 tokens)
            let emit = if live.variant == 2 { 4 } else { 2 }
                .min(lane.tokens)
                .min((live.max_new_tokens - live.generated_tokens).max(1) as usize);
            live.generated_tokens as i64 + emit as i64
        } else if is_decode {
            live.generated_tokens as i64 + 1
        } else {
            live.generated_tokens as i64
        };
        let emitted = (generated - live.generated_tokens as i64).max(0) as usize;
        let vector = (step.kind == GraphKind::Speculative).then(|| {
            let mut tokens = vec![-1i64; scheduler.capabilities.completion_token_capacity];
            for item in &mut tokens[..emitted] {
                *item = 99;
            }
            TokenVector {
                verification_width: step.token_capacity as i64,
                emitted_count: emitted as i64,
                offered_drafts: lane.tokens.saturating_sub(1) as i64,
                accepted_drafts: emitted.saturating_sub(1) as i64,
                tokens,
                ..Default::default()
            }
        });
        let consumed = if is_prefill {
            (lane.start_position + lane.tokens as u64) as i64
        } else if is_decode {
            (live.consumed_tokens + emitted as u64) as i64
        } else {
            live.consumed_tokens as i64
        };
        let status = if generated >= live.max_new_tokens as i64 && (is_prefill || is_decode) {
            2
        } else {
            1
        };
        records[slot] = CompletionRecord {
            generation: lane.request.generation as i64,
            submission_sequence: fence as i64,
            consumed_tokens: consumed,
            generated_tokens: generated,
            token_id: if emitted > 0 { 99 } else { -1 },
            status,
            vector,
            ..CompletionRecord::default()
        };
    }
    let mut gpu_ns = [None; 16];
    gpu_ns[0] = Some(duration_ns);
    scheduler
        .complete(
            Fence(fence),
            &records,
            ExecutionTiming {
                gpu_ns,
                wall_ns: duration_ns,
                queued: false,
                readiness: None,
            },
        )
        .unwrap();
}

#[test]
fn scheduler_cohorts_separate_variants_share_maintenance_and_batch_same_variant_cd() {
    let mut scheduler = multi_variant_scheduler(4, true, false);
    let h_t1 = admit_variant(&mut scheduler, vec![10; 64], 4, 0, &omega(0.0));
    let h_t2 = admit_variant(&mut scheduler, vec![20; 64], 4, 1, &omega(0.0));
    let h_t3 = admit_variant(&mut scheduler, vec![30; 64], 4, 2, &omega(0.0));
    let h_t3_cd = admit_variant(&mut scheduler, vec![40; 64], 4, 2, &omega(0.15));

    let mut saw_shared_multi_variant_init = false;
    let mut saw_batched_t3_and_t3_cd = false;
    let mut decode_variants_seen = [false; 3];
    let mut fence = 1u64;

    for _ in 0..100 {
        let Some(plan) = scheduler.plan() else {
            break;
        };
        let step = &plan.step;
        let lane_variants: Vec<u16> = step
            .lanes
            .iter()
            .map(|l| scheduler.request(l.request).unwrap().variant)
            .collect();

        if matches!(step.kind, GraphKind::Init | GraphKind::Restore | GraphKind::Snapshot) {
            assert_eq!(step.variant, None, "maintenance step must be shared");
            if step.kind == GraphKind::Init
                && lane_variants.contains(&0)
                && lane_variants.contains(&2)
            {
                saw_shared_multi_variant_init = true;
            }
        } else {
            let v = step
                .variant
                .expect("variant-scoped step must carry Some(variant)");
            assert!(
                lane_variants.iter().all(|&lv| lv == v),
                "step {:?} mixed variants {:?}",
                step.kind,
                lane_variants
            );
            if step.kind == GraphKind::Decode {
                decode_variants_seen[v as usize] = true;
                if v == 2
                    && step.lanes.iter().any(|l| l.request == h_t3)
                    && step.lanes.iter().any(|l| l.request == h_t3_cd)
                {
                    saw_batched_t3_and_t3_cd = true;
                }
            }
        }

        let ns = plan.estimated_duration_ns().max(1_000_000);
        execute_step(&mut scheduler, &plan, fence, ns);
        fence += 1;

        for handle in [h_t1, h_t2, h_t3, h_t3_cd] {
            if scheduler
                .request(handle)
                .is_ok_and(|live| live.phase == RequestPhase::Finishing)
            {
                scheduler.finish(handle).unwrap();
            }
        }
    }

    assert!(saw_shared_multi_variant_init, "Init should batch across variants");
    assert!(
        saw_batched_t3_and_t3_cd,
        "T=3 and T=3-CD share graph_variant='t3' and should batch together"
    );
    assert_eq!(decode_variants_seen, [true, true, true]);
    scheduler.assert_idle().unwrap();
}

#[test]
fn scheduler_commit_rejects_cross_variant_step_fail_closed() {
    let mut scheduler = multi_variant_scheduler(4, true, false);
    let h_t1 = admit_variant(&mut scheduler, vec![1; 64], 4, 0, &omega(0.0));
    let h_t3 = admit_variant(&mut scheduler, vec![2; 64], 4, 2, &omega(0.0));
    // Move both through Init + Prefill to Decode
    let mut fence = 1u64;
    while scheduler.request(h_t1).unwrap().phase != RequestPhase::Decode
        || scheduler.request(h_t3).unwrap().phase != RequestPhase::Decode
    {
        let plan = scheduler.plan().unwrap();
        execute_step(&mut scheduler, &plan, fence, 1_000_000);
        fence += 1;
    }

    let mut bad_plan = scheduler.plan().unwrap();
    assert_eq!(bad_plan.step.kind, GraphKind::Decode);
    let other = if bad_plan.step.variant == Some(0) { h_t3 } else { h_t1 };
    let other_live = scheduler.request(other).unwrap();
    let other_epoch = other_live.epoch;
    bad_plan.step.batch_capacity = 2;
    bad_plan.step.lanes.push(ScheduledLane {
        request: other,
        start_position: other_live.consumed_tokens,
        tokens: 1,
    });
    bad_plan.epochs.push(other_epoch);
    let err = scheduler.commit(&bad_plan, Fence(fence)).unwrap_err();
    assert!(
        err.to_string().contains("variant"),
        "expected variant mismatch error, got: {err}"
    );
}

#[test]
fn scheduler_tracks_independent_costs_and_forecasts_and_mixed_speculation() {
    // T=1 and T=3 have speculative graphs; T=2 is decode-only.
    let mut scheduler = multi_variant_scheduler(4, false, true);
    assert!(scheduler.variant_speculative(0));
    assert!(!scheduler.variant_speculative(1));
    assert!(scheduler.variant_speculative(2));

    let h_t1 = admit_variant(&mut scheduler, vec![11; 64], 6, 0, &omega(0.0));
    let h_t2 = admit_variant(&mut scheduler, vec![22; 64], 4, 1, &omega(0.0));
    let h_t3 = admit_variant(&mut scheduler, vec![33; 64], 6, 2, &omega(0.0));

    let mut saw_t1_spec = false;
    let mut saw_t2_decode_only = false;
    let mut saw_t3_spec = false;
    let mut fence = 1u64;

    for _ in 0..100 {
        let Some(plan) = scheduler.plan() else {
            break;
        };
        let step = &plan.step;
        if step.variant == Some(1) {
            assert_ne!(
                step.kind,
                GraphKind::Speculative,
                "decode-only variant t2 must never schedule Speculative"
            );
            if step.kind == GraphKind::Decode {
                saw_t2_decode_only = true;
            }
        }
        if step.kind == GraphKind::Speculative {
            if step.variant == Some(0) {
                saw_t1_spec = true;
            }
            if step.variant == Some(2) {
                saw_t3_spec = true;
            }
        }
        // Feed distinct observed GPU timings per variant: T=1 ~ 1ms, T=3 ~ 9ms
        let observed_ns = match step.variant {
            Some(0) => 1_000_000,
            Some(1) => 4_000_000,
            Some(2) => 9_000_000,
            None => 100_000,
            _ => unreachable!(),
        };
        execute_step(&mut scheduler, &plan, fence, observed_ns);
        fence += 1;
        for handle in [h_t1, h_t2, h_t3] {
            if scheduler
                .request(handle)
                .is_ok_and(|live| live.phase == RequestPhase::Finishing)
            {
                scheduler.finish(handle).unwrap();
            }
        }
    }

    assert!(saw_t1_spec && saw_t2_decode_only && saw_t3_spec);

    // Feed distinct observed GPU timings per variant and verify independent cost & forecast tables:
    // T=1 Speculative observed at 1ms, T=3 Speculative observed at 9ms.
    let spec_t1_ns = scheduler
        .costs
        .duration(Some(0), GraphKind::Speculative, 1, 4)
        .unwrap();
    let spec_t3_ns = scheduler
        .costs
        .duration(Some(2), GraphKind::Speculative, 1, 4)
        .unwrap();
    assert!(
        spec_t3_ns > spec_t1_ns * 3,
        "T=3 speculative duration ({spec_t3_ns}) must track independently from T=1 ({spec_t1_ns})"
    );

    // Independent prefill delta estimation across 2x 512-token chunks:
    // T=3 512-token prefill (15.36ms) is 3x slower than T=1 (5.12ms).
    let delta_t1 = scheduler
        .estimate_prefill_delta_ns_for_variant(0, 1024, 0, 512, false, &[], &[])
        .unwrap();
    let delta_t3 = scheduler
        .estimate_prefill_delta_ns_for_variant(2, 1024, 0, 512, false, &[], &[])
        .unwrap();
    assert!(
        delta_t3 > delta_t1 * 2,
        "T=3 prefill estimate ({delta_t3}) must stay independent from T=1 ({delta_t1})"
    );
}

#[test]
fn prefix_cache_isolation_across_vram_and_selene_ram() {
    use flare_selene::{
        HostStore, InboundTicket, Layout, StoreEvent, StoreOutcome,
        memory::MemoryStore,
        slab::SlabPool,
        testing::{SimulatedGpu, geometry, poll_until},
    };
    use std::time::{Duration, Instant};

    let mut scheduler = multi_variant_scheduler(4, true, false);
    scheduler.enable_publications();

    let prompt: Vec<u32> = (100..228).collect(); // 128 tokens = 2 pages
    let mut fence = 1u64;

    // 1. Run identical prompt on T=1 (variant=0, omega=0.0) and publish VRAM checkpoint.
    let h_t1 = admit_variant(&mut scheduler, prompt.clone(), 1, 0, &omega(0.0));
    assert_eq!(scheduler.request(h_t1).unwrap().reused_prompt_tokens(), 0);
    while scheduler.request(h_t1).unwrap().phase != RequestPhase::Finishing {
        let plan = scheduler.plan().unwrap();
        execute_step(&mut scheduler, &plan, fence, 1_000_000);
        fence += 1;
    }
    let cp_t1 = scheduler.finish(h_t1).unwrap().expect("T=1 checkpoint");
    let pubs_t1 = scheduler.take_publications();
    assert!(!pubs_t1.is_empty());

    // 2. Verify VRAM isolation:
    //    - Repeat T=1 hits 128 tokens in VRAM.
    //    - T=2 (variant=1), T=3 (variant=2), and T=3-CD (variant=2, omega=0.15) hit 0 tokens!
    let h_t1_hit = admit_variant(&mut scheduler, prompt.clone(), 1, 0, &omega(0.0));
    assert_eq!(scheduler.request(h_t1_hit).unwrap().reused_prompt_tokens(), 128);
    assert_eq!(scheduler.request(h_t1_hit).unwrap().prefix, Some(cp_t1));
    scheduler.cancel(h_t1_hit).unwrap();

    let h_t2_miss = admit_variant(&mut scheduler, prompt.clone(), 1, 1, &omega(0.0));
    assert_eq!(scheduler.request(h_t2_miss).unwrap().reused_prompt_tokens(), 0);
    scheduler.cancel(h_t2_miss).unwrap();

    let h_t3 = admit_variant(&mut scheduler, prompt.clone(), 1, 2, &omega(0.0));
    assert_eq!(scheduler.request(h_t3).unwrap().reused_prompt_tokens(), 0);
    while scheduler.request(h_t3).unwrap().phase != RequestPhase::Finishing {
        let plan = scheduler.plan().unwrap();
        execute_step(&mut scheduler, &plan, fence, 3_000_000);
        fence += 1;
    }
    let cp_t3 = scheduler.finish(h_t3).unwrap().expect("T=3 checkpoint");
    assert_ne!(cp_t1, cp_t3);
    let pubs_t3 = scheduler.take_publications();
    assert!(!pubs_t3.is_empty());

    // T=3 repeats hit T=3's own checkpoint, while T=3-CD (omega=0.15) gets ZERO cross-hit!
    let h_t3_hit = admit_variant(&mut scheduler, prompt.clone(), 1, 2, &omega(0.0));
    assert_eq!(scheduler.request(h_t3_hit).unwrap().reused_prompt_tokens(), 128);
    assert_eq!(scheduler.request(h_t3_hit).unwrap().prefix, Some(cp_t3));
    scheduler.cancel(h_t3_hit).unwrap();

    let h_t3_cd = admit_variant(&mut scheduler, prompt.clone(), 1, 2, &omega(0.15));
    assert_eq!(scheduler.request(h_t3_cd).unwrap().reused_prompt_tokens(), 0);
    while scheduler.request(h_t3_cd).unwrap().phase != RequestPhase::Finishing {
        let plan = scheduler.plan().unwrap();
        execute_step(&mut scheduler, &plan, fence, 3_000_000);
        fence += 1;
    }
    let cp_t3_cd = scheduler.finish(h_t3_cd).unwrap().expect("T=3-CD checkpoint");
    assert_ne!(cp_t3_cd, cp_t1);
    assert_ne!(cp_t3_cd, cp_t3);
    let pubs_t3_cd = scheduler.take_publications();
    assert!(!pubs_t3_cd.is_empty());

    // 3. Verify Selene RAM (MemoryStore) isolation + distinct restored payload bytes!
    let geom = [geometry(64, &[("kv", 4096)], 4096)];
    let layout = Layout::new(&geom).unwrap();
    let (copier, gpu) = SimulatedGpu::shared_mapped(&geom).unwrap();
    for (buffers, bytes) in [
        (&gpu.pages, layout.page_record_bytes),
        (&gpu.rows, layout.row_record_bytes),
    ] {
        buffers
            .lock()
            .unwrap()
            .extend((0..128).map(|id| (id, vec![0u8; bytes as usize])));
    }
    let pool = SlabPool::new(layout.page_record_bytes, 32, 0).unwrap();
    let mut mem = MemoryStore::new([0x42; 32], pool, copier).unwrap();

    let history_for = |variant: &str, w: f32| {
        let mut h = PrefixHistory::with_variant_and_core_parameters(
            [0x42; 32],
            variant,
            [("loop_cd_omega", w)],
        );
        h.append(&prompt, &[]).unwrap();
        h
    };
    let hist_t1 = history_for("", 0.0);
    let hist_t3 = history_for("t3", 0.0);
    let hist_t3_cd = history_for("t3", 0.15);

    // Stamp distinct bytes on the published GPU pages & snapshot row for T=1 (0x11)
    let pub_t1 = pubs_t1.last().unwrap().clone();
    for p in &pub_t1.chain_pages {
        gpu.pages.lock().unwrap().get_mut(&p.0).unwrap().fill(0x11);
    }
    gpu.rows
        .lock()
        .unwrap()
        .get_mut(&pub_t1.slot.0)
        .unwrap()
        .fill(0x11);
    assert_eq!(mem.store(&pub_t1).unwrap(), StoreOutcome::Queued);
    poll_until(&mut mem, Instant::now() + Duration::from_secs(5), |e| {
        matches!(e, StoreEvent::Stored { checkpoint, result: Ok(_), .. } if *checkpoint == pub_t1.id)
    });

    // While only T=1 is in RAM, T=3 and T=3-CD MUST NOT cross-hit!
    assert!(mem.lookup(&hist_t1, 0, u64::MAX).is_some());
    assert!(mem.lookup(&hist_t3, 0, u64::MAX).is_none());
    assert!(mem.lookup(&hist_t3_cd, 0, u64::MAX).is_none());

    // Now store T=3 (0x33) and T=3-CD (0xCD) with identical prompt tokens.
    let pub_t3 = pubs_t3.last().unwrap().clone();
    for p in &pub_t3.chain_pages {
        gpu.pages.lock().unwrap().get_mut(&p.0).unwrap().fill(0x33);
    }
    gpu.rows
        .lock()
        .unwrap()
        .get_mut(&pub_t3.slot.0)
        .unwrap()
        .fill(0x33);
    assert_eq!(mem.store(&pub_t3).unwrap(), StoreOutcome::Queued);
    poll_until(&mut mem, Instant::now() + Duration::from_secs(5), |e| {
        matches!(e, StoreEvent::Stored { checkpoint, result: Ok(_), .. } if *checkpoint == pub_t3.id)
    });

    let pub_t3_cd = pubs_t3_cd.last().unwrap().clone();
    for p in &pub_t3_cd.chain_pages {
        gpu.pages.lock().unwrap().get_mut(&p.0).unwrap().fill(0xCD);
    }
    gpu.rows
        .lock()
        .unwrap()
        .get_mut(&pub_t3_cd.slot.0)
        .unwrap()
        .fill(0xCD);
    assert_eq!(mem.store(&pub_t3_cd).unwrap(), StoreOutcome::Queued);
    poll_until(&mut mem, Instant::now() + Duration::from_secs(5), |e| {
        matches!(e, StoreEvent::Stored { checkpoint, result: Ok(_), .. } if *checkpoint == pub_t3_cd.id)
    });

    // Restore each variant into fresh destination pages/rows and verify exact payload bytes!
    for (idx, (hist, expected_byte)) in [
        (&hist_t1, 0x11u8),
        (&hist_t3, 0x33u8),
        (&hist_t3_cd, 0xCDu8),
    ]
    .into_iter()
    .enumerate()
    {
        let hit = mem.lookup(hist, 0, u64::MAX).expect("expected RAM hit");
        assert_eq!(hit.consumed_tokens, 128);
        let dst_pages: Vec<PageId> = (0..hit.pages)
            .map(|p| PageId(80 + idx as u32 * 8 + p as u32))
            .collect();
        let dst_row = StateSlotId(80 + idx as u32);
        let key = hit.key;
        mem.fetch(
            hit,
            InboundTicket {
                key,
                pages: dst_pages.clone(),
                slot: dst_row,
            },
        )
        .unwrap();
        poll_until(&mut mem, Instant::now() + Duration::from_secs(5), |e| {
            matches!(e, StoreEvent::Fetched { key: k, result: Ok(_) } if *k == key)
        });
        for p in &dst_pages {
            assert!(
                gpu.pages.lock().unwrap()[&p.0]
                    .iter()
                    .all(|&b| b == expected_byte),
                "RAM restore corrupted or cross-contaminated page payload for byte 0x{expected_byte:02x}"
            );
        }
        assert!(
            gpu.rows.lock().unwrap()[&dst_row.0]
                .iter()
                .all(|&b| b == expected_byte),
            "RAM restore corrupted or cross-contaminated row payload for byte 0x{expected_byte:02x}"
        );
    }
    mem.close().unwrap();
}

#[test]
fn prefix_cache_isolation_across_selene_disk_and_cold_restart() {
    use flare_selene::{
        CaptureRole, HostStore, InboundTicket, Layout, StoreEvent, StoreOutcome,
        disk::DiskThread,
        disk_store::{DiskStore, Staged},
        record,
        slab::SlabPool,
        testing::{SimulatedGpu, directory_lock, geometry, poll_until},
    };
    use std::time::{Duration, Instant};

    // Start disk I/O thread; skip cleanly only when running inside a container whose
    // seccomp profile blocks io_uring_setup (PermissionDenied), matching host-verified DiskStore tests.
    let disk_thread = match DiskThread::start("variant-disk-test") {
        Ok(thread) => thread,
        Err(err)
            if err.cause().is_some_and(|c| {
                c.downcast_ref::<std::io::Error>()
                    .is_some_and(|io| io.kind() == std::io::ErrorKind::PermissionDenied)
            }) =>
        {
            return;
        }
        Err(err) => panic!("failed to start DiskThread: {err}"),
    };

    let identity = [0x77u8; 32];
    let fingerprint = [0x33u8; 16];
    let geom = vec![geometry(64, &[("kv", 4096)], 4096)];
    let layout = Layout::new(&geom).unwrap();
    let dir = std::env::temp_dir().join(format!(
        "flare-variant-disk-isolation-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();

    let (copier, gpu) = SimulatedGpu::shared_mapped(&geom).unwrap();
    for (buffers, bytes) in [
        (&gpu.pages, layout.page_record_bytes),
        (&gpu.rows, layout.row_record_bytes),
    ] {
        buffers
            .lock()
            .unwrap()
            .extend((0..64).map(|id| (id, vec![0u8; bytes as usize])));
    }

    let prompt: Vec<u32> = (500..628).collect();
    let make_history = |variant: &str, w: f32| {
        let mut h = PrefixHistory::with_variant_and_core_parameters(
            identity,
            variant,
            [("loop_cd_omega", w)],
        );
        h.append(&prompt, &[]).unwrap();
        h
    };
    let h_t1 = make_history("", 0.0);
    let h_t3 = make_history("t3", 0.0);
    let h_t3_cd = make_history("t3", 0.15);

    let make_pub = |id: u64, h: &PrefixHistory, base: u32, byte: u8| {
        let pages = vec![PageId(base), PageId(base + 1)];
        let slot = StateSlotId(base);
        for p in &pages {
            gpu.pages.lock().unwrap().get_mut(&p.0).unwrap().fill(byte);
        }
        gpu.rows.lock().unwrap().get_mut(&slot.0).unwrap().fill(byte);
        PublishedCheckpoint {
            capture_role: CaptureRole::Endpoint,
            id: CheckpointId::new(id),
            key: h.key_at(128).unwrap(),
            ancestors: Vec::new(),
            bucket: h.bucket_at(128).unwrap(),
            chain_pages: pages,
            tail_pages: 2,
            slot,
            prefill_saved_ns: 500_000_000,
        }
    };

    // Phase 1: store T=1 (0x11) and T=3 (0x33) onto real disk files.
    {
        let pool = SlabPool::new(layout.page_record_bytes, 32, 0).unwrap();
        let transport = Box::new(Staged::new(Some(pool), copier.clone(), disk_thread));
        let mut disk = DiskStore::new(
            directory_lock(&dir).unwrap(),
            identity,
            fingerprint,
            1 << 30,
            geom.clone(),
            Vec::new(),
            transport,
        )
        .unwrap();

        let pub_t1 = make_pub(1, &h_t1, 1, 0x11);
        assert_eq!(disk.store(&pub_t1).unwrap(), StoreOutcome::Queued);
        poll_until(&mut disk, Instant::now() + Duration::from_secs(5), |e| {
            matches!(e, StoreEvent::Stored { checkpoint, result: Ok(_), .. } if *checkpoint == CheckpointId::new(1))
        });

        // T=3 and T=3-CD MUST NOT hit T=1 on disk!
        assert!(disk.lookup(&h_t1, 0, u64::MAX).is_some());
        assert!(disk.lookup(&h_t3, 0, u64::MAX).is_none());
        assert!(disk.lookup(&h_t3_cd, 0, u64::MAX).is_none());

        let pub_t3 = make_pub(2, &h_t3, 10, 0x33);
        assert_eq!(disk.store(&pub_t3).unwrap(), StoreOutcome::Queued);
        poll_until(&mut disk, Instant::now() + Duration::from_secs(5), |e| {
            matches!(e, StoreEvent::Stored { checkpoint, result: Ok(_), .. } if *checkpoint == CheckpointId::new(2))
        });

        disk.close().unwrap();
    }

    // Phase 2: Cold restart — scan directory & reopen a fresh DiskStore!
    {
        let lock = directory_lock(&dir).unwrap();
        let rank_sizes: Vec<_> = layout
            .ranks
            .iter()
            .map(|r| record::RankSizes {
                planes: r.plane_bytes.clone(),
                row_bytes: r.row_bytes,
            })
            .collect();
        let scanned = record::scan(&lock, &identity, &fingerprint, layout.page_tokens, &rank_sizes)
            .unwrap();
        assert_eq!(scanned.len(), 2, "expected 2 isolated variant records on disk");

        let pool = SlabPool::new(layout.page_record_bytes, 32, 0).unwrap();
        let transport = Box::new(Staged::new(
            Some(pool),
            copier.clone(),
            DiskThread::start("variant-disk-reopen").unwrap(),
        ));
        let mut reopened = DiskStore::new(
            lock,
            identity,
            fingerprint,
            1 << 30,
            geom,
            scanned,
            transport,
        )
        .unwrap();

        // T=3-CD still misses after reopen; T=1 and T=3 each restore their own exact payload!
        assert!(reopened.lookup(&h_t3_cd, 0, u64::MAX).is_none());

        for (base, (hist, expected_byte)) in [(30u32, (&h_t1, 0x11u8)), (40u32, (&h_t3, 0x33u8))] {
            let hit = reopened
                .lookup(hist, 0, u64::MAX)
                .expect("expected disk hit after cold restart");
            assert_eq!(hit.consumed_tokens, 128);
            let dst_pages = vec![PageId(base), PageId(base + 1)];
            let dst_row = StateSlotId(base);
            let key = hit.key;
            reopened
                .fetch(
                    hit,
                    InboundTicket {
                        key,
                        pages: dst_pages.clone(),
                        slot: dst_row,
                    },
                )
                .unwrap();
            poll_until(&mut reopened, Instant::now() + Duration::from_secs(5), |e| {
                matches!(e, StoreEvent::Fetched { key: k, result: Ok(_) } if *k == key)
            });
            for p in &dst_pages {
                assert!(
                    gpu.pages.lock().unwrap()[&p.0]
                        .iter()
                        .all(|&b| b == expected_byte),
                    "Disk restore mismatch for byte 0x{expected_byte:02x}"
                );
            }
            assert!(
                gpu.rows.lock().unwrap()[&dst_row.0]
                    .iter()
                    .all(|&b| b == expected_byte),
                "Disk row restore mismatch for byte 0x{expected_byte:02x}"
            );
        }
        reopened.close().unwrap();
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn unbound_core_parameters_do_not_fragment_t1_prefix_cache_while_preserving_steering_and_t3_omega()
{
    let defs = vec![
        CoreParameter {
            name: "steering_scale".into(),
            default_value: 0.0,
            range: Some(CoreParameterRange { min: 0.0, max: 2.0 }),
        },
        CoreParameter {
            name: "loop_cd_omega".into(),
            default_value: 0.0,
            range: Some(CoreParameterRange { min: 0.0, max: 0.5 }),
        },
    ];
    let mut scheduler = multi_variant_scheduler_with_params(4, false, false, defs);
    let params = |steering_scale: f32, loop_cd_omega: f32| -> CoreParameters {
        BTreeMap::from([
            ("steering_scale".to_owned(), steering_scale),
            ("loop_cd_omega".to_owned(), loop_cd_omega),
        ])
    };
    // T=1 ("") binds only steering_scale (not loop_cd_omega); T=3 ("t3") binds both.
    scheduler
        .configure_variant_core_parameters(BTreeMap::from([
            (
                String::new(),
                BTreeSet::from(["steering_scale".to_owned()]),
            ),
            (
                "t3".to_owned(),
                BTreeSet::from(["steering_scale".to_owned(), "loop_cd_omega".to_owned()]),
            ),
        ]))
        .unwrap();

    let prompt: Vec<u32> = (100..228).collect();
    let spec = RequestSpec {
        message_boundaries: vec![],
        prompt: prompt.clone(),
        conditioning: vec![],
        max_new_tokens: 2,
        grammar_constrained: false,
        prompt_logprobs: false,
        growable_output: true,
        preserve_message_anchor: false,
    };

    // Official (variant=0, "", steering_scale=0.0): unbound loop_cd_omega=0.5 MUST produce the
    // EXACT SAME PrefixHistory hash as loop_cd_omega=0.0.
    let official_default = scheduler
        .plan_admission_with_variant_and_core_parameters(&spec, 0, &params(0.0, 0.0))
        .unwrap();
    let official_override = scheduler
        .plan_admission_with_variant_and_core_parameters(&spec, 0, &params(0.0, 0.5))
        .unwrap();
    assert_eq!(
        official_default.history().key_at(0),
        official_override.history().key_at(0),
        "unbound loop_cd_omega must not fragment T=1 Official root prefix hash"
    );
    assert_eq!(
        official_default.history().key_at(128),
        official_override.history().key_at(128),
        "unbound loop_cd_omega must not fragment T=1 Official prompt prefix hash"
    );

    // WARMIND (variant=0, "", steering_scale=1.0): unbound loop_cd_omega=0.5 MUST produce the
    // EXACT SAME PrefixHistory hash as loop_cd_omega=0.0, while staying isolated from Official!
    let warmind_default = scheduler
        .plan_admission_with_variant_and_core_parameters(&spec, 0, &params(1.0, 0.0))
        .unwrap();
    let warmind_override = scheduler
        .plan_admission_with_variant_and_core_parameters(&spec, 0, &params(1.0, 0.5))
        .unwrap();
    assert_eq!(
        warmind_default.history().key_at(128),
        warmind_override.history().key_at(128),
        "unbound loop_cd_omega must not fragment T=1 WARMIND prefix hash"
    );
    assert_ne!(
        warmind_default.history().key_at(128),
        official_default.history().key_at(128),
        "bound steering_scale isolation between Official and WARMIND must stay intact"
    );

    // Looped T=3 (variant=2, "t3"): BOTH steering_scale and loop_cd_omega ARE bound, so varying
    // either MUST produce distinct PrefixHistory hashes!
    let t3_0 = scheduler
        .plan_admission_with_variant_and_core_parameters(&spec, 2, &params(0.0, 0.0))
        .unwrap();
    let t3_cd = scheduler
        .plan_admission_with_variant_and_core_parameters(&spec, 2, &params(0.0, 0.15))
        .unwrap();
    let t3_warmind = scheduler
        .plan_admission_with_variant_and_core_parameters(&spec, 2, &params(1.0, 0.0))
        .unwrap();
    assert_ne!(
        t3_0.history().key_at(0),
        t3_cd.history().key_at(0),
        "bound loop_cd_omega=0.0 vs 0.15 on T=3 must produce distinct root hashes"
    );
    assert_ne!(
        t3_0.history().key_at(128),
        t3_cd.history().key_at(128),
        "bound loop_cd_omega=0.0 vs 0.15 on T=3 must produce distinct prompt hashes"
    );
    assert_ne!(
        t3_0.history().key_at(128),
        t3_warmind.history().key_at(128),
        "bound steering_scale=0.0 vs 1.0 on T=3 must produce distinct prompt hashes"
    );

    // End-to-end VRAM cache reuse check: publish Official default -> Official with omega=0.5 hits 128!
    let h = scheduler
        .admit_planned(spec.clone(), official_default, None)
        .unwrap()
        .handle;
    let mut fence = 1u64;
    while scheduler.request(h).unwrap().phase != RequestPhase::Finishing {
        let plan = scheduler.plan().unwrap();
        execute_step(&mut scheduler, &plan, fence, 1_000_000);
        fence += 1;
    }
    scheduler.finish(h).unwrap();
    let hit = scheduler
        .plan_admission_with_variant_and_core_parameters(&spec, 0, &params(0.0, 0.5))
        .unwrap();
    assert_eq!(
        hit.resident_tokens(),
        128,
        "Official with unbound loop_cd_omega=0.5 must hit 100% of default Official VRAM prefix"
    );
    let miss_warmind = scheduler
        .plan_admission_with_variant_and_core_parameters(&spec, 0, &params(1.0, 0.0))
        .unwrap();
    assert_eq!(
        miss_warmind.resident_tokens(),
        0,
        "WARMIND (steering_scale=1.0) must never reuse Official (steering_scale=0.0) VRAM prefix"
    );
}

#[test]
fn warmind_and_official_sharing_variant_maintain_independent_forecasts() {
    use crate::execution::{
        ExecutionTiming, GraphDescriptor, PrefixAllocation, SamplingMode, TokenVector,
    };

    // Wave 4 F-06b: Official (variant=0, steering_scale=0.0) and WARMIND (variant=0,
    // steering_scale=1.0) share graph_variant="" (variant 0) and can be co-batched in the
    // exact same Speculative round. Keying Forecasts by `(variant, core_parameters_hash)`
    // guarantees independent DepthCalibration, population, and SurplusHistory across
    // steering values while unbound parameters (loop_cd_omega) stay coalesced.
    let mut scheduler = RequestScheduler::new(
        [13; 32],
        SchedulerLimits {
            request_slots: 4,
            max_active: 4,
            max_sequence_tokens: 2048,
            prefill_chunk_size: 256,
            pages: 128,
            snapshots: 16,
        },
        SchedulerCapabilities {
            completion_token_capacity: 8,
            vocabulary: 1024,
            page_tokens: 64,
            vision: crate::model::VisionCapabilities::disabled(),
            draft_pages_per_request: 0,
            completion_inputs: vec![],
            speculative_allocations: vec![],
            state_rows_per_request: None,
            core_parameters: vec![
                CoreParameter {
                    name: "steering_scale".into(),
                    default_value: 0.0,
                    range: Some(CoreParameterRange { min: 0.0, max: 1.0 }),
                },
                CoreParameter {
                    name: "loop_cd_omega".into(),
                    default_value: 0.0,
                    range: Some(CoreParameterRange { min: 0.0, max: 1.0 }),
                },
            ],
        },
    )
    .unwrap();
    scheduler
        .configure_variant_core_parameters(BTreeMap::from([(
            String::new(),
            BTreeSet::from(["steering_scale".to_string()]),
        )]))
        .unwrap();
    scheduler.enable_speculation(&[1, 4, 8]).unwrap();

    let mut graphs = Vec::new();
    let mut handle = 1usize;
    for batch in [1usize, 2, 4] {
        for kind in [
            GraphKind::Init,
            GraphKind::Restore,
            GraphKind::Snapshot,
            GraphKind::Resume,
            GraphKind::Decode,
        ] {
            graphs.push(GraphDescriptor {
                variant: String::new(),
                name: format!("{kind:?}-b{batch}"),
                kind,
                sampling_mode: SamplingMode::General,
                confidence_width: 0,
                draft_tokens: 0,
                handle,
                batch_capacity: batch,
                token_capacity: 1,
                packed_token_capacity: 0,
                prefill_capacity: 0,
                estimated_duration_ns: 1_000_000,
                input_bindings: vec![],
                tuned_bindings: vec![],
            });
            handle += 1;
        }
    }
    let mut allocs = Vec::new();
    for batch in [1usize, 2] {
        for width in [1usize, 4, 8] {
            let drafts = width - 1;
            let packed = batch * width;
            graphs.push(GraphDescriptor {
                variant: String::new(),
                name: format!("spec-b{batch}-w{width}"),
                kind: GraphKind::Speculative,
                sampling_mode: SamplingMode::General,
                confidence_width: drafts,
                draft_tokens: drafts,
                handle,
                batch_capacity: batch,
                token_capacity: width,
                packed_token_capacity: packed,
                prefill_capacity: 0,
                estimated_duration_ns: 7_000_000,
                input_bindings: vec![],
                tuned_bindings: vec![],
            });
            handle += 1;
            if drafts > 0 {
                allocs.push((batch, drafts, width, packed, PrefixAllocation::Gpu));
            }
        }
    }
    scheduler.measured_graph_durations(&graphs).unwrap();
    scheduler.capabilities.speculative_allocations = allocs;

    let params = |steering: f32, omega: f32| {
        BTreeMap::from([
            ("steering_scale".to_string(), steering),
            ("loop_cd_omega".to_string(), omega),
        ])
    };
    let admit = |s: &mut RequestScheduler, token: u32, steering: f32, omega: f32| {
        let spec = RequestSpec {
            prompt: vec![token; 64],
            message_boundaries: vec![],
            conditioning: vec![],
            max_new_tokens: 256,
            grammar_constrained: false,
            prompt_logprobs: false,
            growable_output: false,
            preserve_message_anchor: false,
        };
        let plan = s
            .plan_admission_with_variant_and_core_parameters(&spec, 0, &params(steering, omega))
            .unwrap();
        let h = s.admit_planned(spec, plan, None).unwrap().handle;
        let req = s.request_mut(h).unwrap();
        req.phase = RequestPhase::Decode;
        req.consumed_tokens = 64;
        req.scheduled_consumed = 64;
        req.generated_tokens = 1;
        h
    };

    let h_official = admit(&mut scheduler, 10, 0.0, 0.0);
    let h_official_unbound = admit(&mut scheduler, 11, 0.0, 0.5);
    let h_warmind = admit(&mut scheduler, 20, 1.0, 0.0);

    let key_official = scheduler.request(h_official).unwrap().forecast_key();
    let key_official_unbound = scheduler.request(h_official_unbound).unwrap().forecast_key();
    let key_warmind = scheduler.request(h_warmind).unwrap().forecast_key();
    assert_eq!(
        key_official, key_official_unbound,
        "unbound loop_cd_omega must not fragment Official forecast key"
    );
    assert_ne!(
        key_official, key_warmind,
        "WARMIND (steering_scale=1.0) and Official (steering_scale=0.0) must have distinct forecast keys"
    );
    // Cancel the unbound duplicate so Official and WARMIND co-batch cleanly at B=2.
    scheduler.cancel(h_official_unbound).unwrap();

    // Run 12 co-batched B=2 speculative rounds where BOTH Official and WARMIND execute in the
    // exact same variant=0 step, with sharply different acceptance/calibration profiles:
    // - Official: high confidence (0.90) AND high realized acceptance (0.90) -> factor ~ 1.0, high pop.
    // - WARMIND: overconfident draft head (0.90) with lower realized acceptance (0.30) -> factor << 0.6, low pop.
    let mut fence = 1u64;
    for _ in 0..12 {
        let plan = scheduler.plan().unwrap();
        assert_eq!(plan.kind, GraphKind::Speculative);
        assert_eq!(plan.lanes.len(), 2, "Official and WARMIND should co-batch in B=2");
        let f = Fence(fence);
        fence += 1;
        scheduler.commit(&plan, f).unwrap();
        scheduler.advance_to(scheduler.now_ns + 7_000_000).unwrap();

        let slots = scheduler.limits.request_capacity();
        let mut records = vec![CompletionRecord::default(); slots];
        let mut survival = vec![vec![-1.0f32; 7]; slots];
        let mut confidence = vec![vec![0.0f32; 7]; plan.batch_capacity];

        for (row, lane) in plan.lanes.iter().enumerate() {
            let req = scheduler.request(lane.request).unwrap();
            let is_warmind = lane.request == h_warmind;
            let offered = lane.tokens.saturating_sub(1);
            let conf_p = if is_warmind { 0.85f32 } else { 0.90f32 };
            let real_p = if is_warmind { 0.30f64 } else { 0.90f64 };
            let mut surv = 1.0f64;
            for d in 0..offered {
                surv *= real_p;
                survival[lane.request.slot as usize][d] = surv as f32;
                confidence[row][d] = conf_p;
            }
            let accepted = if is_warmind { 1 } else { offered.min(5) };
            let emitted = (accepted + 1).min(offered + 1);
            let mut tokens = vec![-1i64; 8];
            for item in tokens.iter_mut().take(emitted) {
                *item = 7;
            }
            records[lane.request.slot as usize] = CompletionRecord {
                generation: lane.request.generation as i64,
                submission_sequence: f.0 as i64,
                consumed_tokens: req.consumed_tokens as i64 + emitted as i64,
                generated_tokens: req.generated_tokens as i64 + emitted as i64,
                token_id: 7,
                status: 1,
                error_code: 0,
                vector: Some(TokenVector {
                    verification_width: lane.tokens as i64,
                    offered_drafts: offered as i64,
                    accepted_drafts: accepted as i64,
                    emitted_count: emitted as i64,
                    draft_cache_consumed: -1,
                    tokens,
                    ..Default::default()
                }),
                ..Default::default()
            };
        }

        let mut gpu_ns = [None; 16];
        gpu_ns[0] = Some(7_000_000);
        let timing = ExecutionTiming {
            gpu_ns,
            wall_ns: 7_000_000,
            ..Default::default()
        };
        let output = scheduler
            .complete_packed_round_with_survival(f, &records, timing, &confidence, Some(&survival))
            .unwrap();
        for tok in output {
            let _ = scheduler.published_output(tok.request, f);
        }
    }

    let official_fc = scheduler.forecasts_for_key(key_official);
    let warmind_fc = scheduler.forecasts_for_key(key_warmind);

    // 1. Independent DepthCalibration: Official stays calibrated near 1.0; WARMIND drops sharply.
    let official_cal = official_fc.calibration_factor(0);
    let warmind_cal = warmind_fc.calibration_factor(0);
    assert!(
        official_cal > 0.90,
        "Official calibration_factor(0) should stay near 1.0, got {official_cal:.3}"
    );
    assert!(
        warmind_cal < 0.65,
        "WARMIND calibration_factor(0) should adapt downward independently, got {warmind_cal:.3}"
    );

    // 2. Independent population & SurplusHistory: both populated independently (12 entries each),
    //    and default `(0, 0)` forecast state remains completely untouched!
    assert_eq!(official_fc.surplus_deep_entries(), 12);
    assert_eq!(warmind_fc.surplus_deep_entries(), 12);
    assert_eq!(scheduler.forecasts.surplus_deep_entries(), 0);
    assert!(
        official_fc.population[0] > warmind_fc.population[0],
        "Official population[0] ({}) should exceed WARMIND ({})",
        official_fc.population[0],
        warmind_fc.population[0]
    );
}
