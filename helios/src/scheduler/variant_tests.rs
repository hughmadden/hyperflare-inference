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
        core_parameters: core_param_defs(),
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

fn ds41_overlay_core_param_defs() -> Vec<CoreParameter> {
    vec![
        CoreParameter {
            name: crate::overlay::OVERLAY_SLOT_PARAMETER.into(),
            default_value: 0.0,
            range: Some(CoreParameterRange { min: 0.0, max: 4.0 }),
        },
        CoreParameter {
            name: "loop_cd_omega".into(),
            default_value: 0.0,
            range: Some(CoreParameterRange { min: 0.0, max: 1.0 }),
        },
    ]
}

fn ds41_overlay_params(slot: f32, omega: f32) -> CoreParameters {
    BTreeMap::from([
        (crate::overlay::OVERLAY_SLOT_PARAMETER.into(), slot),
        ("loop_cd_omega".into(), omega),
    ])
}

fn ds41_two_depth_scheduler(max_batch: usize) -> RequestScheduler {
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
        core_parameters: ds41_overlay_core_param_defs(),
    };
    let mut scheduler = RequestScheduler::new([0x55; 32], limits, caps).unwrap();
    scheduler.enable_speculation(&[1, 4]).unwrap();
    let mut graphs = variant_graphs(max_batch, true);
    graphs.retain(|g| g.variant != "t2");
    for g in &mut graphs {
        if g.variant == "t3" {
            g.variant = "loop_t3".into();
        }
    }
    scheduler
        .configure_variants(&["", "loop_t3"], &graphs)
        .unwrap();
    for g in &graphs {
        let variant = match g.variant.as_str() {
            "" => scheduler.step_variant_for(g.kind, 0),
            "loop_t3" => scheduler.step_variant_for(g.kind, 1),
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

#[test]
fn unified_overlay_and_base_batch_together_within_same_variant_never_across_depths() {
    let mut scheduler = ds41_two_depth_scheduler(4);
    let digest_unc = [0x99u8; 32];

    let admit = |sched: &mut RequestScheduler,
                 tokens: Vec<u32>,
                 variant: u16,
                 slot: f32,
                 omega: f32,
                 digest: Option<[u8; 32]>| {
        let spec = RequestSpec {
            message_boundaries: vec![],
            prompt: tokens,
            conditioning: vec![],
            max_new_tokens: 16,
            grammar_constrained: false,
            prompt_logprobs: false,
            growable_output: true,
            preserve_message_anchor: false,
        };
        let params = ds41_overlay_params(slot, omega);
        let plan = sched
            .plan_admission_with_variant_core_parameters_and_salt(&spec, variant, &params, digest)
            .unwrap();
        sched.admit_planned(spec, plan, None).unwrap().handle
    };

    // Admit all 4 DS4.1 endpoints concurrently:
    let h_official = admit(&mut scheduler, vec![10; 128], 0, 0.0, 0.0, None);
    let h_uncensored = admit(&mut scheduler, vec![11; 128], 0, 1.0, 0.0, Some(digest_unc));
    let h_official_looped = admit(&mut scheduler, vec![12; 128], 1, 0.0, 0.3, None);
    let h_uncensored_looped =
        admit(&mut scheduler, vec![13; 128], 1, 1.0, 0.3, Some(digest_unc));

    let mut batched_t1_pair = false;
    let mut batched_t3_pair = false;
    let mut fence = 1u64;
    for _ in 0..80 {
        let Some(plan) = scheduler.plan() else {
            break;
        };
        let step = &plan.step;
        let step_lanes: Vec<RequestHandle> = step.lanes.iter().map(|l| l.request).collect();
        // T=1 (variant 0) and T=3 (variant 1) must NEVER mix in any compute step!
        if step.kind.is_prefill()
            || matches!(
                step.kind,
                GraphKind::Decode | GraphKind::Speculative | GraphKind::Mixed
            )
        {
            let v_set: std::collections::HashSet<u16> = step_lanes
                .iter()
                .map(|&h| scheduler.request(h).unwrap().variant)
                .collect();
            assert_eq!(
                v_set.len(),
                1,
                "mixed variants in {:?} step: {:?}",
                step.kind,
                step_lanes
            );
            assert_eq!(step.variant, v_set.into_iter().next());
            if matches!(step.kind, GraphKind::Decode | GraphKind::Speculative) {
                if step_lanes.contains(&h_official) && step_lanes.contains(&h_uncensored) {
                    assert_eq!(step.variant, Some(0));
                    batched_t1_pair = true;
                }
                if step_lanes.contains(&h_official_looped)
                    && step_lanes.contains(&h_uncensored_looped)
                {
                    assert_eq!(step.variant, Some(1));
                    batched_t3_pair = true;
                }
            }
        }
        execute_step(&mut scheduler, &plan, fence, 1_000_000);
        fence += 1;
    }

    assert!(
        batched_t1_pair,
        "Official + Uncensored (both variant_id=0) must batch together in the same decode step"
    );
    assert!(
        batched_t3_pair,
        "Official-Looped + Uncensored-Looped (both variant_id=1) must batch together in the same decode step"
    );
}

#[test]
fn unified_four_endpoint_prefix_isolation_and_slot_swap_across_vram_ram_and_disk() {
    use flare_selene::{
        CaptureRole, HostStore, InboundTicket, Layout, StoreEvent,
        disk::DiskThread,
        disk_store::{DiskStore, Staged},
        memory::MemoryStore,
        record,
        slab::SlabPool,
        testing::{SimulatedGpu, directory_lock, geometry, poll_until},
    };
    use std::time::{Duration, Instant};

    let mut scheduler = ds41_two_depth_scheduler(4);
    let prompt: Vec<u32> = (100..228).collect(); // 128 tokens = 2 pages
    let digest_a = [0xAAu8; 32];
    let digest_b = [0xBBu8; 32];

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

    // 1. VRAM isolation across all 4 endpoints + slot-order swap preserving 100% hit.
    // Publish Official (v=0, slot=0, None) and Uncensored-Looped (v=1, slot=1, digest_a) in VRAM.
    let mut fence = 1u64;
    for (variant, slot, omega, digest) in [
        (0u16, 0.0f32, 0.0f32, None),
        (1u16, 1.0f32, 0.3f32, Some(digest_a)),
    ] {
        let params = ds41_overlay_params(slot, omega);
        let plan = scheduler
            .plan_admission_with_variant_core_parameters_and_salt(&spec, variant, &params, digest)
            .unwrap();
        assert_eq!(plan.resident_tokens(), 0);
        let h = scheduler.admit_planned(spec.clone(), plan, None).unwrap().handle;
        for _ in 0..16 {
            let Some(step_plan) = scheduler.plan() else {
                break;
            };
            execute_step(&mut scheduler, &step_plan, fence, 1_000_000);
            fence += 1;
            if scheduler.request(h).is_err() {
                break;
            }
        }
        if scheduler.request(h).is_ok() {
            scheduler.cancel(h).unwrap();
        }
    }

    // Official hits its own VRAM prefix (128 tokens).
    assert_eq!(
        scheduler
            .plan_admission_with_variant_core_parameters_and_salt(
                &spec,
                0,
                &ds41_overlay_params(0.0, 0.0),
                None
            )
            .unwrap()
            .resident_tokens(),
        128
    );
    // Official-Looped misses Official's VRAM prefix (0 tokens).
    assert_eq!(
        scheduler
            .plan_admission_with_variant_core_parameters_and_salt(
                &spec,
                1,
                &ds41_overlay_params(0.0, 0.3),
                None
            )
            .unwrap()
            .resident_tokens(),
        0
    );
    // Uncensored base misses both Official and Uncensored-Looped VRAM prefixes (0 tokens).
    assert_eq!(
        scheduler
            .plan_admission_with_variant_core_parameters_and_salt(
                &spec,
                0,
                &ds41_overlay_params(1.0, 0.0),
                Some(digest_a)
            )
            .unwrap()
            .resident_tokens(),
        0
    );
    // Uncensored-Looped swapped to slot=2 STILL hits 100% (128 tokens) via digest_a!
    assert_eq!(
        scheduler
            .plan_admission_with_variant_core_parameters_and_salt(
                &spec,
                1,
                &ds41_overlay_params(2.0, 0.3),
                Some(digest_a)
            )
            .unwrap()
            .resident_tokens(),
        128
    );
    // Different overlay (digest_b) on slot=1 looped misses (0 tokens)!
    assert_eq!(
        scheduler
            .plan_admission_with_variant_core_parameters_and_salt(
                &spec,
                1,
                &ds41_overlay_params(1.0, 0.3),
                Some(digest_b)
            )
            .unwrap()
            .resident_tokens(),
        0
    );
    // Client overriding loop_cd_omega=0.0 on Uncensored-Looped misses omega=0.3 (0 tokens)!
    assert_eq!(
        scheduler
            .plan_admission_with_variant_core_parameters_and_salt(
                &spec,
                1,
                &ds41_overlay_params(1.0, 0.0),
                Some(digest_a)
            )
            .unwrap()
            .resident_tokens(),
        0
    );

    // 2. Selene MemoryStore isolation + slot-order swap across all 4 endpoints + overlay B.
    let identity = [0x88u8; 32];
    let fingerprint = [0x44u8; 16];
    let geom = vec![geometry(64, &[("kv", 4096)], 4096)];
    let layout = Layout::new(&geom).unwrap();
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

    let make_hist = |variant: &str, slot: f32, omega: f32, digest: Option<[u8; 32]>| {
        let mut h = PrefixHistory::with_variant_core_parameters_and_salt(
            identity,
            variant,
            [
                (crate::overlay::OVERLAY_SLOT_PARAMETER, slot),
                ("loop_cd_omega", omega),
            ],
            digest,
        );
        h.append(&prompt, &[]).unwrap();
        h
    };
    let h_official = make_hist("", 0.0, 0.0, None);
    let h_official_looped = make_hist("loop_t3", 0.0, 0.3, None);
    let h_a_base_s1 = make_hist("", 1.0, 0.0, Some(digest_a));
    let h_a_looped_s1 = make_hist("loop_t3", 1.0, 0.3, Some(digest_a));
    let h_b_base_s2 = make_hist("", 2.0, 0.0, Some(digest_b));
    let h_b_looped_s2 = make_hist("loop_t3", 2.0, 0.3, Some(digest_b));

    // Reordered after restart: B=slot1, A=slot2.
    let h_a_base_s2 = make_hist("", 2.0, 0.0, Some(digest_a));
    let h_a_looped_s2 = make_hist("loop_t3", 2.0, 0.3, Some(digest_a));
    let h_b_base_s1 = make_hist("", 1.0, 0.0, Some(digest_b));
    let h_b_looped_s1 = make_hist("loop_t3", 1.0, 0.3, Some(digest_b));
    let h_a_looped_omega0 = make_hist("loop_t3", 2.0, 0.0, Some(digest_a));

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

    {
        let pool = SlabPool::new(layout.page_record_bytes, 64, 0).unwrap();
        let mut mem = MemoryStore::new(identity, pool, copier.clone()).unwrap();
        let entries = [
            (1u64, &h_official, 0u32, 0x11u8),
            (2, &h_official_looped, 4, 0x22),
            (3, &h_a_base_s1, 8, 0x33),
            (4, &h_a_looped_s1, 12, 0x44),
            (5, &h_b_base_s2, 16, 0x55),
            (6, &h_b_looped_s2, 20, 0x66),
        ];
        for (id, hist, base, byte) in entries {
            let cp = make_pub(id, hist, base, byte);
            let outcome = mem.store(&cp).unwrap();
            assert_eq!(outcome, flare_selene::StoreOutcome::Queued, "entry {id} store outcome");
            poll_until(&mut mem, Instant::now() + Duration::from_secs(5), |e| {
                matches!(e, StoreEvent::Stored { checkpoint, result: Ok(_), .. } if *checkpoint == CheckpointId::new(id))
            });
        }
        // Unstored omega=0.0 misses cleanly.
        assert!(mem.lookup(&h_a_looped_omega0, 0, u64::MAX).is_none());
        // Swapped-slot lookups hit exact payloads in RAM!
        for (dst_base, hist, expected_byte) in [
            (30u32, &h_official, 0x11u8),
            (34, &h_official_looped, 0x22),
            (38, &h_a_base_s2, 0x33),
            (42, &h_a_looped_s2, 0x44),
            (46, &h_b_base_s1, 0x55),
            (50, &h_b_looped_s1, 0x66),
        ] {
            let hit = mem
                .lookup(hist, 0, u64::MAX)
                .unwrap_or_else(|| panic!("expected RAM hit for byte 0x{expected_byte:02x}"));
            assert_eq!(hit.consumed_tokens, 128);
            let dst_pages = vec![PageId(dst_base), PageId(dst_base + 1)];
            let dst_row = StateSlotId(dst_base);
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
                assert!(gpu.pages.lock().unwrap()[&p.0].iter().all(|&b| b == expected_byte));
            }
            assert!(gpu.rows.lock().unwrap()[&dst_row.0].iter().all(|&b| b == expected_byte));
        }
        mem.close().unwrap();
    }

    // 3. Real Selene DiskStore cold-restart isolation + slot-order swap (when io_uring is permitted).
    let disk_thread = match DiskThread::start("unified-overlay-disk") {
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
    let dir = std::env::temp_dir().join(format!(
        "flare-unified-overlay-disk-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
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
        for (id, hist, base, byte) in [
            (10u64, &h_official, 0u32, 0xA1u8),
            (11, &h_official_looped, 4, 0xA2),
            (12, &h_a_base_s1, 8, 0xA3),
            (13, &h_a_looped_s1, 12, 0xA4),
        ] {
            let cp = make_pub(id, hist, base, byte);
            disk.store(&cp).unwrap();
            poll_until(&mut disk, Instant::now() + Duration::from_secs(5), |e| {
                matches!(e, StoreEvent::Stored { checkpoint, result: Ok(_), .. } if *checkpoint == CheckpointId::new(id))
            });
        }
        disk.close().unwrap();
    }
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
        assert_eq!(scanned.len(), 4);
        let pool = SlabPool::new(layout.page_record_bytes, 32, 0).unwrap();
        let transport = Box::new(Staged::new(
            Some(pool),
            copier.clone(),
            DiskThread::start("unified-overlay-disk-reopen").unwrap(),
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
        assert!(reopened.lookup(&h_a_looped_omega0, 0, u64::MAX).is_none());
        assert!(reopened.lookup(&h_b_looped_s1, 0, u64::MAX).is_none());
        // After cold restart with swapped slots (A moved from slot 1 to slot 2): 100% hit!
        for (dst_base, hist, expected_byte) in [
            (30u32, &h_official, 0xA1u8),
            (34, &h_official_looped, 0xA2),
            (38, &h_a_base_s2, 0xA3),
            (42, &h_a_looped_s2, 0xA4),
        ] {
            let hit = reopened
                .lookup(hist, 0, u64::MAX)
                .expect("expected DiskStore cold-restart hit");
            let dst_pages = vec![PageId(dst_base), PageId(dst_base + 1)];
            let dst_row = StateSlotId(dst_base);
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
                assert!(gpu.pages.lock().unwrap()[&p.0].iter().all(|&b| b == expected_byte));
            }
            assert!(gpu.rows.lock().unwrap()[&dst_row.0].iter().all(|&b| b == expected_byte));
        }
        reopened.close().unwrap();
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn unbound_core_parameters_do_not_fragment_t1_prefix_cache_while_t3_isolates_omega() {
    let mut scheduler = ds41_two_depth_scheduler(4);
    // T=1 ("") binds only overlay_slot (not loop_cd_omega); T=3 ("loop_t3") binds both.
    scheduler
        .configure_variant_core_parameters(BTreeMap::from([
            (
                String::new(),
                BTreeSet::from([crate::overlay::OVERLAY_SLOT_PARAMETER.to_owned()]),
            ),
            (
                "loop_t3".to_owned(),
                BTreeSet::from([
                    crate::overlay::OVERLAY_SLOT_PARAMETER.to_owned(),
                    "loop_cd_omega".to_owned(),
                ]),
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
    let digest_unc = [0xCCu8; 32];

    // Official (variant=0, ""): loop_cd_omega=0.5 MUST produce the EXACT SAME PrefixHistory hash
    // as default Official (loop_cd_omega=0.0)!
    let official_default = scheduler
        .plan_admission_with_variant_core_parameters_and_salt(
            &spec,
            0,
            &ds41_overlay_params(0.0, 0.0),
            None,
        )
        .unwrap();
    let official_override = scheduler
        .plan_admission_with_variant_core_parameters_and_salt(
            &spec,
            0,
            &ds41_overlay_params(0.0, 0.5),
            None,
        )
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

    // Uncensored (variant=0, "", overlay_digest=Some(digest_unc)): loop_cd_omega=0.5 MUST produce
    // the EXACT SAME PrefixHistory hash as default Uncensored, while staying isolated from Official!
    let unc_default = scheduler
        .plan_admission_with_variant_core_parameters_and_salt(
            &spec,
            0,
            &ds41_overlay_params(1.0, 0.0),
            Some(digest_unc),
        )
        .unwrap();
    let unc_override = scheduler
        .plan_admission_with_variant_core_parameters_and_salt(
            &spec,
            0,
            &ds41_overlay_params(1.0, 0.5),
            Some(digest_unc),
        )
        .unwrap();
    assert_eq!(
        unc_default.history().key_at(128),
        unc_override.history().key_at(128),
        "unbound loop_cd_omega must not fragment T=1 Uncensored prefix hash"
    );
    assert_ne!(
        unc_default.history().key_at(128),
        official_default.history().key_at(128),
        "overlay_digest isolation between Official and Uncensored must stay intact"
    );

    // Official-Looped (variant=1, "loop_t3"): loop_cd_omega IS bound, so 0.0 vs 0.3 MUST produce
    // DISTINCT PrefixHistory hashes!
    let looped_0 = scheduler
        .plan_admission_with_variant_core_parameters_and_salt(
            &spec,
            1,
            &ds41_overlay_params(0.0, 0.0),
            None,
        )
        .unwrap();
    let looped_03 = scheduler
        .plan_admission_with_variant_core_parameters_and_salt(
            &spec,
            1,
            &ds41_overlay_params(0.0, 0.3),
            None,
        )
        .unwrap();
    assert_ne!(
        looped_0.history().key_at(0),
        looped_03.history().key_at(0),
        "bound loop_cd_omega=0.0 vs 0.3 on T=3 Official-Looped must produce distinct root hashes"
    );
    assert_ne!(
        looped_0.history().key_at(128),
        looped_03.history().key_at(128),
        "bound loop_cd_omega=0.0 vs 0.3 on T=3 Official-Looped must produce distinct prompt hashes"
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
        .plan_admission_with_variant_core_parameters_and_salt(
            &spec,
            0,
            &ds41_overlay_params(0.0, 0.5),
            None,
        )
        .unwrap();
    assert_eq!(
        hit.resident_tokens(),
        128,
        "Official with unbound loop_cd_omega=0.5 must hit 100% of default Official VRAM prefix"
    );
}

#[test]
fn ds41_shared_non_terminal_prefill_runs_6000_token_loop_t3_prompt_end_to_end() {
    let max_batch = 4usize;
    let limits = SchedulerLimits {
        request_slots: max_batch,
        max_active: max_batch,
        max_sequence_tokens: 8192,
        prefill_chunk_size: 4096,
        pages: 256,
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
        core_parameters: ds41_overlay_core_param_defs(),
    };
    let mut scheduler = RequestScheduler::new([0x66; 32], limits, caps).unwrap();
    scheduler.enable_speculation(&[1, 4]).unwrap();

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

    let mut graphs = Vec::new();
    for kind in [GraphKind::Init, GraphKind::Restore, GraphKind::Snapshot, GraphKind::Resume] {
        for batch in 1..=max_batch {
            graphs.push(make(format!("{kind:?}-{batch}"), "", kind, batch, 1, 0, 0, 100_000));
        }
    }
    // Exact DeepSeek-V4.1 prefill catalog:
    // - variant="" has Prefill [128, 256, 512, 1024, 2048, 4096] + TerminalPrefill [256..4096]
    // - variant="loop_t3" has ONLY Prefill [128] + TerminalPrefill [256..4096]
    for cap in [128usize, 256, 512, 1024, 2048, 4096] {
        graphs.push(make(
            format!("Prefill-{cap}"),
            "",
            GraphKind::Prefill,
            1,
            cap,
            0,
            0,
            500_000 + cap as u64 * 10_000,
        ));
        if cap == 128 {
            graphs.push(make(
                "Prefill-128-loop_t3".into(),
                "loop_t3",
                GraphKind::Prefill,
                1,
                128,
                0,
                0,
                1_500_000 + 128 * 30_000,
            ));
        } else {
            graphs.push(make(
                format!("TerminalPrefill-{cap}"),
                "",
                GraphKind::TerminalPrefill,
                1,
                cap,
                0,
                0,
                1_000_000 + cap as u64 * 12_000,
            ));
            graphs.push(make(
                format!("TerminalPrefill-{cap}-loop_t3"),
                "loop_t3",
                GraphKind::TerminalPrefill,
                1,
                cap,
                0,
                0,
                3_000_000 + cap as u64 * 36_000,
            ));
        }
    }
    for (variant, mult) in [("", 1u64), ("loop_t3", 3u64)] {
        let suffix = if variant.is_empty() {
            String::new()
        } else {
            format!("-{variant}")
        };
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

    scheduler
        .configure_variants(&["", "loop_t3"], &graphs)
        .unwrap();
    for g in &graphs {
        let variant_idx = if g.variant.is_empty() { 0 } else { 1 };
        let step_variant =
            scheduler.step_variant_for_capacity(g.kind, g.token_capacity, variant_idx);
        scheduler.costs.set_measured(
            &ScheduledStep {
                kind: g.kind,
                variant: step_variant,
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

    // Verify shared non-terminal Prefill 256..4096 maps to None for BOTH variants,
    // while Prefill 128 and TerminalPrefill 256..4096 stay strictly variant-scoped!
    assert_eq!(scheduler.step_variant_for_capacity(GraphKind::Prefill, 128, 0), Some(0));
    assert_eq!(scheduler.step_variant_for_capacity(GraphKind::Prefill, 128, 1), Some(1));
    assert_eq!(scheduler.step_variant_for_capacity(GraphKind::Prefill, 4096, 0), None);
    assert_eq!(scheduler.step_variant_for_capacity(GraphKind::Prefill, 4096, 1), None);
    assert_eq!(scheduler.step_variant_for_capacity(GraphKind::TerminalPrefill, 2048, 0), Some(0));
    assert_eq!(scheduler.step_variant_for_capacity(GraphKind::TerminalPrefill, 2048, 1), Some(1));

    // Admit a 6000-token loop_t3 prompt (variant=1) and run it end-to-end:
    // Init -> shared Prefill 4096 (step.variant == None) -> loop_t3 TerminalPrefill 2048
    // (step.variant == Some(1)) -> loop_t3 Speculative (step.variant == Some(1)) -> Finishing!
    let spec = RequestSpec {
        message_boundaries: vec![],
        prompt: vec![42u32; 6000],
        conditioning: vec![],
        max_new_tokens: 4,
        grammar_constrained: false,
        prompt_logprobs: false,
        growable_output: true,
        preserve_message_anchor: false,
    };
    let params = ds41_overlay_params(0.0, 0.3);
    let plan = scheduler
        .plan_admission_with_variant_core_parameters_and_salt(&spec, 1, &params, None)
        .unwrap();
    let handle = scheduler.admit_planned(spec, plan, None).unwrap().handle;

    let mut saw_shared_prefill_4096 = false;
    let mut saw_loop_terminal_prefill_2048 = false;
    let mut saw_loop_decode_or_spec = false;
    let mut fence = 1u64;

    for _ in 0..32 {
        let Some(step_plan) = scheduler.plan() else {
            break;
        };
        let step = &step_plan.step;
        if step.kind == GraphKind::Prefill && step.token_capacity == 4096 {
            assert_eq!(
                step.variant, None,
                "non-terminal Prefill 4096 must execute on shared variant=\"\" graph (step.variant=None)"
            );
            assert_eq!(step.lanes[0].tokens, 4096);
            saw_shared_prefill_4096 = true;
        } else if step.kind == GraphKind::TerminalPrefill && step.token_capacity == 2048 {
            assert_eq!(
                step.variant,
                Some(1),
                "TerminalPrefill 2048 must execute strictly on loop_t3 (step.variant=Some(1))"
            );
            assert_eq!(step.lanes[0].start_position, 4096);
            assert_eq!(step.lanes[0].tokens, 1904);
            saw_loop_terminal_prefill_2048 = true;
        } else if matches!(step.kind, GraphKind::Decode | GraphKind::Speculative) {
            assert_eq!(step.variant, Some(1));
            saw_loop_decode_or_spec = true;
        }

        // Execute step; verify request.variant remains 1 after every step including shared Prefill!
        let step_kind = step.kind;
        execute_step(&mut scheduler, &step_plan, fence, 1_500_000);
        fence += 1;
        let live = scheduler.request(handle).unwrap();
        assert_eq!(
            live.variant, 1,
            "request.variant must remain 1 across {step_kind:?}"
        );
        if live.phase == RequestPhase::Finishing {
            scheduler.finish(handle).unwrap();
            break;
        }
    }

    assert!(saw_shared_prefill_4096, "expected shared Prefill 4096 chunk");
    assert!(
        saw_loop_terminal_prefill_2048,
        "expected loop_t3 TerminalPrefill 2048 chunk"
    );
    assert!(
        saw_loop_decode_or_spec,
        "expected loop_t3 Decode/Speculative after TerminalPrefill"
    );
    scheduler.assert_idle().unwrap();

    // Shared cost model verification: the 1.5ms observation from loop_t3's shared Prefill 4096
    // blended into the shared cost entry seen by variant="" as well (initial 41.46ms -> 21.48ms)!
    let shared_ns = scheduler
        .costs
        .prefill_duration(None, GraphKind::Prefill, 4096, 4096, 0)
        .unwrap();
    assert!(
        shared_ns < 41_460_000,
        "expected shared Prefill 4096 cost to update from 41_460_000 after 1.5ms loop_t3 run, got {shared_ns}"
    );

    // Fail-closed commit() guard: executing Prefill 128 (NOT shared!) for loop_t3 with
    // step.variant = None MUST be rejected by commit()!
    let short_spec = RequestSpec {
        message_boundaries: vec![],
        prompt: vec![7u32; 64],
        conditioning: vec![],
        max_new_tokens: 2,
        grammar_constrained: false,
        prompt_logprobs: false,
        growable_output: true,
        preserve_message_anchor: false,
    };
    let short_plan = scheduler
        .plan_admission_with_variant_core_parameters_and_salt(&short_spec, 1, &params, None)
        .unwrap();
    let short_h = scheduler
        .admit_planned(short_spec, short_plan, None)
        .unwrap()
        .handle;
    let init_plan = scheduler.plan().unwrap();
    assert_eq!(init_plan.step.kind, GraphKind::Init);
    execute_step(&mut scheduler, &init_plan, fence, 100_000);
    fence += 1;
    let mut p128_plan = scheduler.plan().unwrap();
    assert_eq!(p128_plan.step.kind, GraphKind::Prefill);
    assert_eq!(p128_plan.step.token_capacity, 128);
    assert_eq!(p128_plan.step.variant, Some(1));
    p128_plan.step.variant = None;
    let err = scheduler.commit(&p128_plan, Fence(fence)).unwrap_err();
    assert!(
        err.to_string().contains("variant"),
        "expected commit() to reject step.variant=None on non-shared Prefill 128, got: {err}"
    );
    scheduler.cancel(short_h).unwrap();
}
