/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;

fn submit(runtime: &ModelRuntime, subject: u8, lane: Lane) -> Result<Generation> {
    let prompt = Fixture::prompt_for(
        vec![1],
        2,
        PromptData {
            positions: vec![[0; 3]],
            vision_token_indices: vec![-1],
            ..Default::default()
        },
    );
    Ok(runtime
        .generate_for_output_with_qos(
            vec![prompt],
            None,
            Some((grant(subject, "flash", 1, lane), 1)),
        )?
        .pop()
        .unwrap())
}

#[test]
fn a_managed_burst_can_use_all_native_permits_while_the_worker_is_busy() {
    let mut fixture = Fixture::new();
    fixture
        .config
        .contract
        .graphs
        .retain(|g| g.kind != crate::model::contract::GraphOperation::Speculative);
    let mut manifest = crate::model::testing::manifest(&fixture.config);
    for (index, graph) in manifest.graphs.iter_mut().enumerate() {
        graph.handle = index + 1;
    }
    let active = fixture.config.limits.max_active;
    struct BlockingParkExecutor {
        inner: NoSubmitTestExecutor,
        entered: mpsc::SyncSender<()>,
        release: mpsc::Receiver<()>,
        blocked: std::sync::atomic::AtomicBool,
        released: std::sync::atomic::AtomicBool,
    }

    impl RuntimeExecutor for BlockingParkExecutor {
        fn manifest(&self) -> &ExecutionManifest {
            self.inner.manifest()
        }
        fn can_submit_step(&self, graph: usize, empty: bool, blocks: bool) -> bool {
            self.inner.can_submit_step(graph, empty, blocks)
        }
        fn next_fence(&self) -> Result<Fence> {
            self.inner.next_fence()
        }
        fn submit_step(
            &mut self,
            graph: usize,
            uploads: &[crate::execution::Upload<'_>],
            empty: bool,
            blocks: bool,
        ) -> Result<Option<Fence>> {
            self.inner.submit_step(graph, uploads, empty, blocks)
        }
        fn poll(&mut self) -> Result<Option<FrameCompletion>> {
            self.inner.poll()
        }
        fn park(&self) -> bool {
            if !self.blocked.swap(true, Ordering::AcqRel) {
                let _ = self.entered.try_send(());
                let _ = self.release.recv_timeout(Duration::from_secs(5));
                self.released.store(true, Ordering::Release);
                return true;
            }
            self.inner.park()
        }
        fn outstanding(&self) -> usize {
            if self.released.load(Ordering::Acquire) {
                self.inner.outstanding()
            } else {
                1
            }
        }
        fn has_copy_gate(&self) -> bool {
            self.inner.has_copy_gate()
        }
        fn set_offload_background_urgent(&self, urgent: bool) {
            self.inner.set_offload_background_urgent(urgent);
        }
        fn close(&mut self) -> Shutdown {
            self.inner.close()
        }
    }

    let (entered_tx, entered_rx) = mpsc::sync_channel(1);
    let (release_tx, release_rx) = mpsc::sync_channel(1);
    let runtime = ModelRuntime::start_with_runtime_executor(
        manifest,
        fixture.config,
        2,
        16,
        Arc::new(fixture.frontend),
        Default::default(),
        Default::default(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        None,
        None,
        false,
        None,
        true,
        true,
        move |manifest, _| {
            Ok((
                BlockingParkExecutor {
                    inner: NoSubmitTestExecutor { manifest },
                    entered: entered_tx,
                    release: release_rx,
                    blocked: std::sync::atomic::AtomicBool::new(false),
                    released: std::sync::atomic::AtomicBool::new(false),
                },
                None,
                std::time::Duration::ZERO,
            ))
        },
    )
    .unwrap();
    let budget = Duration::from_secs(3);
    // Wait until the busy worker (one synthetic outstanding step) enters `park`, then
    // fill the entire permit-bounded managed channel (`queue_capacity + max_active`)
    // before releasing the worker.
    entered_rx
        .recv_timeout(budget)
        .expect("worker must enter park");
    let mut readers = Vec::new();
    for subject in 0..active + 1 {
        readers.push(submit(&runtime, subject as u8, Lane::Default).unwrap());
    }
    let mut vip = submit(&runtime, 100, Lane::Vip).unwrap();
    assert!(matches!(
        submit(&runtime, 101, Lane::Vip),
        Err(Error::Admission(AdmissionError::Capacity(_)))
    ));
    release_tx.send(()).unwrap();
    tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap()
        .block_on(async {
            tokio::time::timeout(budget, &mut vip.admission)
                .await
                .unwrap()
                .unwrap()
                .unwrap();
        });
    drop(readers);
    drop(vip);
    assert!(runtime.close().drained);
}

#[test]
fn cancelled_before_dequeue_still_updates_a_siblings_policy() {
    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let at = Instant::now();
    let first = grant(1, "X", 1, Lane::Default);
    let (a, _a) = incoming_with_qos(&fixture, vec![0], 8, first.clone(), 0, Some(at));
    worker.enqueue_at(vec![a], at);
    assert!(worker.admit_at(at).unwrap().is_continue());
    assert!(active_handle_for_prompt(&worker, 0).is_some());
    let mut revision = grant(1, "X", 2, Lane::Default);
    revision.rolling = Some(Window {
        tps: 2,
        until: at + Duration::from_secs(5),
    });
    let (b, gone) = incoming_with_qos(&fixture, vec![1], 8, revision, 0, Some(at));
    sender.send(WorkerMessage::Text(vec![b])).unwrap();
    gone.cancel();
    assert!(worker.drain_and_reap_at(at).unwrap().is_continue());
    assert!(worker.pending.is_empty());
    let state = worker.qos.as_mut().unwrap();
    assert!(
        state.table.is_paced(&first, at),
        "verified tighter revision was discarded with its disconnected reader"
    );
    state.table.accepted(&first, 1, at);
    assert!(
        !state
            .table
            .can_sample(&first, false, at + Duration::from_millis(499))
    );
    assert!(
        state
            .table
            .can_sample(&first, false, at + Duration::from_millis(500))
    );
    assert_eq!(worker.metrics.cancelled.load(Ordering::Acquire), 1);
}

#[test]
fn full_default_wait_list_cannot_hide_a_reserved_vip_arrival() {
    let mut fixture = Fixture::new();
    fixture.config.limits.max_active = 4;
    let (sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    worker.queue_capacity = 2;
    let at = Instant::now();
    let mut readers = Vec::new();
    for i in 0..5 {
        let (request, generation) = incoming_with_qos(
            &fixture,
            vec![i % 3],
            4,
            grant(10 + i as u8, "X", 1, Lane::Default),
            1,
            Some(at),
        );
        sender.send(WorkerMessage::Text(vec![request])).unwrap();
        readers.push(generation);
        assert!(worker.admit_at(at).unwrap().is_continue());
    }
    assert_eq!(worker.pending.len(), 2);
    assert_eq!(worker.active.iter().flatten().count(), 3);
    let (vip, _reader) = incoming_with_qos(
        &fixture,
        vec![3],
        4,
        grant(25, "X", 1, Lane::Vip),
        1,
        Some(at),
    );
    sender.send(WorkerMessage::Text(vec![vip])).unwrap();
    for _ in 0..3 {
        assert!(worker.admit_at(at).unwrap().is_continue());
    }
    assert!(
        active_handle_for_prompt(&worker, 3).is_some(),
        "a full pending queue hid the eligible VIP from its reserved slot"
    );
    assert_eq!(worker.pending.len(), 2);
    assert_eq!(worker.active.iter().flatten().count(), 4);
    drop(readers);
}

#[test]
fn worker_qos_parked_continuations_cap_new_admissions_resume_on_cap_shrink_without_double_count() {
    let t0 = Instant::now();

    // 1. A parked continuation counts against NEW same-scope admissions (even higher-priority VIP
    // arrivals) while never self-counting on its own resume, and never head-of-line blocks other
    // scopes.
    let fixture = Fixture::new();
    let (_tx1, rx1) = mpsc::channel();
    let mut w1 = fixture.worker(rx1);
    let mut cap1_default = grant(71, "flash", 1, Lane::Default);
    cap1_default.max_concurrent = Some(1);
    let (a, ga) = incoming_with_qos(&fixture, vec![0], 8, cap1_default, 0, Some(t0));
    w1.enqueue_at(vec![a], t0);
    assert_eq!(w1.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    let handle_a = active_handle_for_prompt(&w1, 0).unwrap();
    w1.scheduler.cancel(handle_a).unwrap();
    w1.requeue(handle_a, false);
    assert_eq!(w1.parked.len(), 1);
    assert!(w1.active.iter().all(Option::is_none));

    // Enqueue a NEW VIP arrival in the same scope (inspected before parked Default A in queue
    // order) plus an unrelated scope request.
    let mut cap1_vip = grant(71, "flash", 1, Lane::Vip);
    cap1_vip.max_concurrent = Some(1);
    cap1_vip.nonce = [72; 16];
    let (b_vip, _gb) = incoming_with_qos(&fixture, vec![1], 8, cap1_vip, 0, Some(t0));
    let (other, _g_other) = incoming_with_qos(
        &fixture,
        vec![2],
        8,
        grant(72, "flash", 1, Lane::Default),
        0,
        Some(t0),
    );
    w1.enqueue_at(vec![b_vip, other], t0);
    assert_eq!(w1.admit_at(t0).unwrap(), ControlFlow::Continue(true));

    // Parked A must resume (never self-counted), unrelated scope 72 must admit, and NEW same-scope
    // VIP B must remain queued in pending while A occupies the single cap seat.
    assert!(
        active_handle_for_prompt(&w1, 0).is_some(),
        "parked continuation A must resume without self-counting"
    );
    assert!(
        active_handle_for_prompt(&w1, 2).is_some(),
        "unrelated scope must admit without head-of-line blocking"
    );
    assert!(
        active_handle_for_prompt(&w1, 1).is_none(),
        "new same-scope arrival must not admit past parked continuation"
    );
    assert!(w1.parked.is_empty());
    assert_eq!(w1.pending.len(), 1);
    // Cap-blocked waiter must not trigger busy spin in idle_wait_at.
    assert_eq!(w1.idle_wait_at(t0), Duration::from_millis(2));

    // Once A cancels, B admits cleanly.
    ga.cancel();
    assert_eq!(w1.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    assert!(active_handle_for_prompt(&w1, 1).is_some());
    assert!(w1.pending.is_empty());

    // 2. Cap shrink (2 -> 1) with two already-accepted parked siblings must NOT deadlock: they
    // resume one at a time while still respecting the new concurrent running cap of 1 and blocking
    // new arrivals until both parked siblings finish.
    let (_tx2, rx2) = mpsc::channel();
    let mut w2 = fixture.worker(rx2);
    let mut cap2 = grant(73, "flash", 1, Lane::Default);
    cap2.max_concurrent = Some(2);
    let mut cap2_b = cap2.clone();
    cap2_b.nonce = [74; 16];
    let (p1, gp1) = incoming_with_qos(&fixture, vec![0], 8, cap2, 0, Some(t0));
    let (p2, gp2) = incoming_with_qos(&fixture, vec![1], 8, cap2_b, 0, Some(t0));
    w2.enqueue_at(vec![p1, p2], t0);
    assert_eq!(w2.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    assert_eq!(w2.active.iter().flatten().count(), 2);

    let h_p1 = active_handle_for_prompt(&w2, 0).unwrap();
    let h_p2 = active_handle_for_prompt(&w2, 1).unwrap();
    w2.scheduler.cancel(h_p1).unwrap();
    w2.requeue(h_p1, false);
    w2.scheduler.cancel(h_p2).unwrap();
    w2.requeue(h_p2, false);
    assert_eq!(w2.parked.len(), 2);
    assert!(w2.active.iter().all(Option::is_none));

    // Revision 2 shrinks cap to 1 via a new pending arrival p3.
    let mut cap1_rev2 = grant(73, "flash", 2, Lane::Vip);
    cap1_rev2.max_concurrent = Some(1);
    cap1_rev2.nonce = [75; 16];
    let (p3, _gp3) = incoming_with_qos(&fixture, vec![2], 8, cap1_rev2, 0, Some(t0));
    w2.enqueue_at(vec![p3], t0);
    assert_eq!(w2.admit_at(t0).unwrap(), ControlFlow::Continue(true));

    // Exactly ONE parked sibling resumes (no deadlock, respects running cap=1); p3 stays pending.
    assert_eq!(w2.active.iter().flatten().count(), 1);
    assert_eq!(w2.parked.len(), 1);
    assert_eq!(w2.pending.len(), 1);
    assert!(active_handle_for_prompt(&w2, 2).is_none());
    let first_resumed_tag = w2
        .active
        .iter()
        .flatten()
        .next()
        .unwrap()
        .incoming
        .prompt
        .tokens[0];
    if first_resumed_tag == 0 {
        gp1.cancel();
    } else {
        gp2.cancel();
    }

    // Reaping the first resumed sibling allows the second parked sibling to resume; p3 still waits.
    assert_eq!(w2.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    assert_eq!(w2.active.iter().flatten().count(), 1);
    assert!(w2.parked.is_empty());
    assert_eq!(w2.pending.len(), 1);
    assert!(active_handle_for_prompt(&w2, 2).is_none());
    if first_resumed_tag == 0 {
        gp2.cancel();
    } else {
        gp1.cancel();
    }

    // Once both parked siblings complete/cancel, new arrival p3 admits cleanly.
    assert_eq!(w2.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    assert!(active_handle_for_prompt(&w2, 2).is_some());
    assert!(w2.pending.is_empty());

    // 3. Avoid double-counting retiring frames: when X parks with publish_terminal=false while its
    // prior GPU step is still draining (1 retiring + 1 parked for the same request) under cap=2,
    // a new arrival Y must see occupancy 1 (< 2) and admit, while X waits to resume until its
    // retiring frame drains so physical running seats never exceed cap=2.
    let (_tx3, rx3) = mpsc::channel();
    let mut w3 = fixture.worker(rx3);
    let mut cap2_ret = grant(74, "flash", 1, Lane::Default);
    cap2_ret.max_concurrent = Some(2);
    let (x, _gx) = incoming_with_qos(&fixture, vec![0], 8, cap2_ret.clone(), 0, Some(t0));
    w3.enqueue_at(vec![x], t0);
    assert_eq!(w3.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    let mut seq3 = 0u64;
    drive_to_decode(&mut w3, &mut seq3, t0);

    let step_x = w3.plan_at(t0).unwrap().0.expect("X decode step");
    assert_eq!(step_x.kind, GraphKind::Decode);
    seq3 += 1;
    let x_fence = seq3;
    w3.reserve_and_pack(&step_x, Fence(x_fence)).unwrap();
    let handle_x = active_handle_for_prompt(&w3, 0).unwrap();
    let slot_x = handle_x.slot as usize;
    let (x_consumed_before, x_generated_before) = {
        let live = w3.scheduler.request(handle_x).unwrap();
        (live.consumed_tokens, live.generated_tokens)
    };

    // Park X without finishing its draining GPU step (records RetiringQos + pushes X into parked).
    w3.park_with_tokens_and_mask(slot_x, vec![0, 1], 1, 7, false, None)
        .unwrap();
    assert!(w3.active.iter().all(Option::is_none));
    assert_eq!(w3.parked.len(), 1);
    assert_eq!(w3.qos.as_ref().unwrap().retiring.len(), 1);

    // Enqueue NEW VIP Y and NEW Default Z in scope 74 (cap=2): Y must admit (occupancy=1, NOT
    // double-counted as 2!), while Z and parked X wait until X's retiring frame drains.
    let mut g_y = grant(74, "flash", 1, Lane::Vip);
    g_y.max_concurrent = Some(2);
    g_y.nonce = [76; 16];
    let mut g_z = grant(74, "flash", 1, Lane::Default);
    g_z.max_concurrent = Some(2);
    g_z.nonce = [77; 16];
    let (y, _gy) = incoming_with_qos(&fixture, vec![1], 8, g_y, 0, Some(t0));
    let (z, _gz) = incoming_with_qos(&fixture, vec![2], 8, g_z, 0, Some(t0));
    w3.enqueue_at(vec![y, z], t0);
    assert_eq!(w3.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    assert!(
        active_handle_for_prompt(&w3, 1).is_some(),
        "Y must admit into 2nd cap seat without double-counting X's retiring frame and parked entry"
    );
    assert_eq!(w3.active.iter().flatten().count(), 1);
    assert_eq!(w3.parked.len(), 1);
    assert_eq!(w3.pending.len(), 1);

    // Complete X's retiring GPU frame: retiring clears, X resumes into seat 2, Z remains pending.
    let mut records = vec![CompletionRecord::default(); w3.config.limits.request_capacity()];
    records[slot_x] = CompletionRecord {
        generation: handle_x.generation as i64,
        submission_sequence: x_fence as i64,
        consumed_tokens: (x_consumed_before + 1) as i64,
        generated_tokens: (x_generated_before + 1) as i64,
        token_id: 2,
        status: 1,
        ..Default::default()
    };
    w3.complete_at(
        GraphKind::Decode,
        FrameCompletion {
            logprobs: None,
            prompt_logprobs: None,
            proposal_confidence: None,
            speculative_survival: None,
            outputs: Vec::new(),
            video_outputs: Vec::new(),
            fence: Fence(x_fence),
            graph_index: 0,
            timing: Default::default(),
            records: records.into(),
        },
        t0,
    )
    .unwrap();
    assert!(w3.qos.as_ref().unwrap().retiring.is_empty());
    assert_eq!(w3.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    assert_eq!(w3.active.iter().flatten().count(), 2);
    assert!(active_handle_for_prompt(&w3, 0).is_some());
    assert!(active_handle_for_prompt(&w3, 1).is_some());
    assert!(w3.parked.is_empty());
    assert_eq!(w3.pending.len(), 1);

    // 4. Cancelling a parked continuation unblocks new same-scope admissions cleanly.
    let (_tx4, rx4) = mpsc::channel();
    let mut w4 = fixture.worker(rx4);
    let mut cap1_c = grant(75, "flash", 1, Lane::Default);
    cap1_c.max_concurrent = Some(1);
    let mut cap1_c2 = cap1_c.clone();
    cap1_c2.nonce = [78; 16];
    let (c1, gc1) = incoming_with_qos(&fixture, vec![0], 8, cap1_c, 0, Some(t0));
    w4.enqueue_at(vec![c1], t0);
    assert_eq!(w4.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    let h_c1 = active_handle_for_prompt(&w4, 0).unwrap();
    w4.scheduler.cancel(h_c1).unwrap();
    w4.requeue(h_c1, false);
    let (c2, _gc2) = incoming_with_qos(&fixture, vec![1], 8, cap1_c2, 0, Some(t0));
    w4.enqueue_at(vec![c2], t0);
    gc1.cancel();
    assert_eq!(w4.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    assert!(w4.parked.is_empty());
    assert!(w4.pending.is_empty());
    assert!(active_handle_for_prompt(&w4, 1).is_some());
}

#[test]
fn worker_qos_post_completion_debt_revokes_gate_before_admission_without_double_billing() {
    // 1. Control (`max_new_tokens = 16`, `execution_limit = 80`): by consumed = 65, B already
    // holds two committed 64-token pages (128-token capacity >= 80), so page 2 must stay free
    // across debt-blocking (+499ms), gate unblock (plan_at(+500ms)), and reserve_and_pack commit.
    let mut ctrl = Fixture::new();
    ctrl.config.prepared_sequence_tokens = 256;
    ctrl.config.limits.max_sequence_tokens = 256;
    ctrl.config.limits.max_active = 2;
    ctrl.config.limits.pages = 3;
    let (_tx_ctrl, rx_ctrl) = mpsc::channel();
    let mut wc = ctrl.worker(rx_ctrl);
    let t0 = Instant::now();

    let mut g_b_ctrl = grant(90, "flash", 1, Lane::Default);
    g_b_ctrl.rolling = Some(Window {
        tps: 2,
        until: t0 + Duration::from_secs(60),
    });
    let (req_b_ctrl, mut gb_ctrl) =
        incoming_with_qos(&ctrl, vec![1; 64], 16, g_b_ctrl.clone(), 0, Some(t0));
    let (spacer_ctrl, mut g_sp_ctrl) = incoming_with_qos(
        &ctrl,
        vec![2],
        32,
        grant(94, "flash", 1, Lane::Default),
        0,
        Some(t0),
    );
    wc.enqueue_at(vec![req_b_ctrl, spacer_ctrl], t0);
    assert_eq!(wc.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    assert_eq!(wc.scheduler.free_page_count(), 0);

    let mut seq_c = 0u64;
    drive_to_decode(&mut wc, &mut seq_c, t0);
    while gb_ctrl.events.try_recv().is_ok() {}
    while g_sp_ctrl.events.try_recv().is_ok() {}

    let t1 = t0 + Duration::from_secs(1);
    let step_c = wc.plan_at(t1).unwrap().0.expect("control decode step");
    assert_eq!(step_c.kind, GraphKind::Decode);
    assert_eq!(step_c.lanes.len(), 2);
    let handle_b_ctrl = active_handle_for_prompt(&wc, 1).unwrap();
    let handle_sp_ctrl = active_handle_for_prompt(&wc, 2).unwrap();
    seq_c += 1;
    wc.reserve_and_pack(&step_c, Fence(seq_c)).unwrap();
    complete_step_with_tokens(
        &mut wc,
        &step_c,
        seq_c,
        &[
            (handle_b_ctrl.slot as usize, vec![1], 1),
            (handle_sp_ctrl.slot as usize, vec![1], 1),
        ],
        t1,
    );
    while gb_ctrl.events.try_recv().is_ok() {}
    while g_sp_ctrl.events.try_recv().is_ok() {}
    assert_eq!(wc.scheduler.request(handle_b_ctrl).unwrap().consumed_tokens, 65);
    assert_eq!(
        wc.qos.as_ref().unwrap().table.next_eligible(&g_b_ctrl, t1),
        t1 + Duration::from_millis(500)
    );
    g_sp_ctrl.cancel();
    assert_eq!(
        wc.drain_and_reap_at(t1).unwrap(),
        ControlFlow::Continue(true)
    );
    assert_eq!(wc.scheduler.free_page_count(), 1);
    assert!(
        wc.plan_at(t1 + Duration::from_millis(499))
            .unwrap()
            .0
            .is_none()
    );
    assert_eq!(wc.scheduler.free_page_count(), 1);
    let b_ctrl_resumed = wc
        .plan_at(t1 + Duration::from_millis(500))
        .unwrap()
        .0
        .expect("control B unblocks at exact 500ms debt expiry");
    assert_eq!(b_ctrl_resumed.kind, GraphKind::Decode);
    assert_eq!(step_lanes_prompt_tags(&wc, &b_ctrl_resumed), vec![1]);
    assert_eq!(
        wc.scheduler.free_page_count(),
        1,
        "execution_limit=80 already fits in 2 committed pages so unblock must not reserve page 2"
    );
    assert_eq!(wc.scheduler.request(handle_b_ctrl).unwrap().reserved_page_count(), 0);
    seq_c += 1;
    wc.reserve_and_pack(&b_ctrl_resumed, Fence(seq_c)).unwrap();
    assert_eq!(wc.scheduler.free_page_count(), 1);
    assert_eq!(wc.scheduler.request(handle_b_ctrl).unwrap().reserved_page_count(), 0);

    // 2. Real 3rd-page horizon demand (`max_new_tokens = 128`, `execution_limit = 192`,
    // `admission_pages = 2`): at consumed = 65, B genuinely wants page 2 (`want = 1`). Under a
    // single submission window (no plan_at while in flight) and 0 free KV pages, completing B's
    // step must revoke its service gate immediately after charging debt so cancelling Spacer does
    // not let debt-blocked B steal page 2 from waiting admission C; page 2 stays free through
    // +499ms, drops 1 -> 0 into B.reserved_pages on plan_at(+500ms), and remains 0 across
    // reserve_and_pack commit without double-billing.
    let mut tight = Fixture::new();
    tight.config.prepared_sequence_tokens = 256;
    tight.config.limits.max_sequence_tokens = 256;
    tight.config.limits.max_active = 2;
    tight.config.limits.pages = 3;
    let (_tx, rx) = mpsc::channel();
    let mut w = tight.worker(rx);

    // B (scope 91, paced 2 tps = 500ms/token): 64-token prompt + limit 128 -> admission_pages = 2.
    // Spacer (scope 92, unpaced): 1-token prompt + limit 32 -> 1 page. Total = 3 pages (0 free).
    let mut g_b = grant(91, "flash", 1, Lane::Default);
    g_b.rolling = Some(Window {
        tps: 2,
        until: t0 + Duration::from_secs(60),
    });
    let g_spacer = grant(92, "flash", 1, Lane::Default);
    let (req_b, mut gb) = incoming_with_qos(&tight, vec![1; 64], 128, g_b.clone(), 0, Some(t0));
    let (spacer, mut g_sp) = incoming_with_qos(&tight, vec![2], 32, g_spacer, 0, Some(t0));
    w.enqueue_at(vec![req_b, spacer], t0);
    assert_eq!(w.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    assert_eq!(w.scheduler.free_page_count(), 0);

    let mut seq = 0u64;
    drive_to_decode(&mut w, &mut seq, t0);
    while gb.events.try_recv().is_ok() {}
    while g_sp.events.try_recv().is_ok() {}

    // At t1 (debt clear), submit ONE Decode({B, Spacer}) step and complete it directly without any
    // intervening plan_at (submission_window == 1). B consumes token 65, using both its committed
    // pages (want = 1 horizon page on refill, fits_next_rounds = true) and incurring 500ms debt.
    let step = w.plan_at(t1).unwrap().0.expect("decode step for B and Spacer");
    assert_eq!(step.kind, GraphKind::Decode);
    assert_eq!(step.lanes.len(), 2);
    let handle_b = active_handle_for_prompt(&w, 1).unwrap();
    let handle_sp = active_handle_for_prompt(&w, 2).unwrap();
    seq += 1;
    w.reserve_and_pack(&step, Fence(seq)).unwrap();
    complete_step_with_tokens(
        &mut w,
        &step,
        seq,
        &[
            (handle_b.slot as usize, vec![1], 1),
            (handle_sp.slot as usize, vec![1], 1),
        ],
        t1,
    );
    while gb.events.try_recv().is_ok() {}
    while g_sp.events.try_recv().is_ok() {}
    assert_eq!(w.scheduler.request(handle_b).unwrap().consumed_tokens, 65);
    assert_eq!(w.scheduler.free_page_count(), 0);
    assert_eq!(w.scheduler.request(handle_b).unwrap().reserved_page_count(), 0);
    assert_eq!(
        w.qos.as_ref().unwrap().table.next_eligible(&g_b, t1),
        t1 + Duration::from_millis(500)
    );

    // Without calling plan_at first (matching the worker loop order complete -> reap/publish ->
    // admit), cancel Spacer so its 1 page returns via retire() -> refill_reservations(). Because
    // complete_at already revoked debt-blocked B's service gate, B must NOT steal Spacer's freed
    // page into B's horizon reservation, leaving the 1 page free for waiting arrival C.
    g_sp.cancel();
    assert_eq!(
        w.drain_and_reap_at(t1).unwrap(),
        ControlFlow::Continue(true)
    );
    assert_eq!(
        w.scheduler.free_page_count(),
        1,
        "debt-blocked B must not steal freed page into its horizon reservation after complete_at"
    );
    assert_eq!(w.scheduler.request(handle_b).unwrap().reserved_page_count(), 0);

    let (req_c, mut gc) = incoming_with_qos(
        &tight,
        vec![3],
        1,
        grant(93, "flash", 1, Lane::Default),
        0,
        Some(t1),
    );
    w.enqueue_at(vec![req_c], t1);
    assert_eq!(w.admit_at(t1).unwrap(), ControlFlow::Continue(true));
    assert!(
        active_handle_for_prompt(&w, 3).is_some(),
        "new 1-page admission C must admit immediately while B is debt-blocked"
    );
    assert!(w.pending.is_empty());

    // Complete and retire C under B's 500ms debt, verifying C frees its 1 page cleanly.
    for _ in 0..8 {
        if active_handle_for_prompt(&w, 3).is_none() {
            break;
        }
        if let Some(c_step) = w.plan_at(t1 + Duration::from_millis(100)).unwrap().0 {
            assert_eq!(step_lanes_prompt_tags(&w, &c_step), vec![3]);
            seq += 1;
            w.reserve_and_pack(&c_step, Fence(seq)).unwrap();
            let mut tokens = Vec::new();
            for (row, lane) in c_step.lanes.iter().enumerate() {
                let live = w.scheduler.request(lane.request).unwrap();
                if qos::step_lane_samples(&c_step, row, live) {
                    tokens.push((lane.request.slot as usize, vec![1], 2));
                }
            }
            complete_step_with_tokens(
                &mut w,
                &c_step,
                seq,
                &tokens,
                t1 + Duration::from_millis(100),
            );
            while gc.events.try_recv().is_ok() {}
        }
        let _ = w.publish_at(t1 + Duration::from_millis(100)).unwrap();
    }
    assert!(active_handle_for_prompt(&w, 3).is_none());
    assert_eq!(w.scheduler.free_page_count(), 1);
    assert_eq!(w.scheduler.request(handle_b).unwrap().reserved_page_count(), 0);

    // Exact single-token debt check (no double-billing): B stays blocked at +499ms (page 2 still
    // free) and unblocks at +500ms, refilling page 2 into B.reserved_pages during plan_at and
    // keeping free_page_count == 0 across reserve_and_pack commit.
    assert!(
        w.plan_at(t1 + Duration::from_millis(499))
            .unwrap()
            .0
            .is_none()
    );
    assert_eq!(w.scheduler.free_page_count(), 1);
    assert_eq!(w.scheduler.request(handle_b).unwrap().reserved_page_count(), 0);
    let b_resumed = w
        .plan_at(t1 + Duration::from_millis(500))
        .unwrap()
        .0
        .expect("B must unblock at exact 500ms debt expiry without double-billing");
    assert_eq!(b_resumed.kind, GraphKind::Decode);
    assert_eq!(step_lanes_prompt_tags(&w, &b_resumed), vec![1]);
    assert_eq!(w.scheduler.free_page_count(), 0);
    assert_eq!(w.scheduler.request(handle_b).unwrap().reserved_page_count(), 1);
    seq += 1;
    w.reserve_and_pack(&b_resumed, Fence(seq)).unwrap();
    assert_eq!(w.scheduler.free_page_count(), 0);
    assert_eq!(w.scheduler.request(handle_b).unwrap().reserved_page_count(), 1);
}

#[test]
fn worker_qos_co_batched_completion_bills_debt_before_refill_without_theft_or_preemption() {
    let t0 = Instant::now();

    // 1. Co-batched Decode({B, Fin}) under submission_window == 1: Fin finishes early (status = 2)
    // and releases its unused reserved page during complete_at while paced B incurs 500ms debt
    // with want = 1. Deferred refill must charge B's debt and gate B false BEFORE refill so B
    // cannot steal Fin's freed page.
    let mut tight1 = Fixture::new();
    tight1.config.prepared_sequence_tokens = 256;
    tight1.config.limits.max_sequence_tokens = 256;
    tight1.config.limits.max_active = 2;
    tight1.config.limits.pages = 4;
    let eos = tight1.config.eos_token_ids[0];
    let (_tx1, rx1) = mpsc::channel();
    let mut w1 = tight1.worker(rx1);

    let mut g_b1 = grant(95, "flash", 1, Lane::Default);
    g_b1.rolling = Some(Window {
        tps: 2,
        until: t0 + Duration::from_secs(60),
    });
    let (req_b1, mut gb1) = incoming_with_qos(&tight1, vec![1; 64], 128, g_b1.clone(), 0, Some(t0));
    let (req_fin, mut g_fin) = incoming_with_qos(
        &tight1,
        vec![2],
        128,
        grant(96, "flash", 1, Lane::Default),
        0,
        Some(t0),
    );
    w1.enqueue_at(vec![req_b1, req_fin], t0);
    assert_eq!(w1.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    assert_eq!(w1.scheduler.free_page_count(), 0);

    let mut seq1 = 0u64;
    drive_to_decode(&mut w1, &mut seq1, t0);
    while gb1.events.try_recv().is_ok() {}
    while g_fin.events.try_recv().is_ok() {}

    let t1 = t0 + Duration::from_secs(1);
    let step1 = w1.plan_at(t1).unwrap().0.expect("co-batched Decode({B, Fin})");
    assert_eq!(step1.kind, GraphKind::Decode);
    assert_eq!(step1.lanes.len(), 2);
    let handle_b1 = active_handle_for_prompt(&w1, 1).unwrap();
    let handle_fin = active_handle_for_prompt(&w1, 2).unwrap();
    assert_eq!(w1.scheduler.request(handle_fin).unwrap().reserved_page_count(), 1);
    seq1 += 1;
    w1.reserve_and_pack(&step1, Fence(seq1)).unwrap();
    complete_step_with_tokens(
        &mut w1,
        &step1,
        seq1,
        &[
            (handle_b1.slot as usize, vec![1], 1),
            (handle_fin.slot as usize, vec![eos], 2),
        ],
        t1,
    );
    while gb1.events.try_recv().is_ok() {}
    while g_fin.events.try_recv().is_ok() {}
    assert_eq!(w1.scheduler.request(handle_b1).unwrap().consumed_tokens, 65);
    assert_eq!(
        w1.qos.as_ref().unwrap().table.next_eligible(&g_b1, t1),
        t1 + Duration::from_millis(500)
    );
    assert_eq!(
        w1.scheduler.free_page_count(),
        1,
        "debt-incurring B must not steal Fin's released reserved page during complete_at"
    );
    assert_eq!(w1.scheduler.request(handle_b1).unwrap().reserved_page_count(), 0);

    // Once debt clears at +500ms, B refills the freed page and decodes cleanly.
    assert!(
        w1.plan_at(t1 + Duration::from_millis(499))
            .unwrap()
            .0
            .is_none()
    );
    let b1_resumed = w1
        .plan_at(t1 + Duration::from_millis(500))
        .unwrap()
        .0
        .expect("B unblocks after 500ms debt");
    assert_eq!(b1_resumed.kind, GraphKind::Decode);
    assert_eq!(step_lanes_prompt_tags(&w1, &b1_resumed), vec![1]);
    assert_eq!(w1.scheduler.free_page_count(), 0);
    assert_eq!(w1.scheduler.request(handle_b1).unwrap().reserved_page_count(), 1);

    // 2. Co-batched Decode({B, P}) under submission_window == 1: paced B crosses its 2-page
    // horizon boundary (126 -> 127, !fits_next_rounds) on the same step that incurs 500ms debt.
    // Because refill runs AFTER billing B's debt and gating B false, runnable peer P must NOT be
    // preempted during complete_at.
    let mut tight2 = Fixture::new();
    tight2.config.prepared_sequence_tokens = 256;
    tight2.config.limits.max_sequence_tokens = 256;
    tight2.config.limits.max_active = 2;
    tight2.config.limits.pages = 4;
    let (_tx2, rx2) = mpsc::channel();
    let mut w2 = tight2.worker(rx2);

    let mut g_b2 = grant(97, "flash", 1, Lane::Default);
    g_b2.rolling = Some(Window {
        tps: 2,
        until: t0 + Duration::from_secs(120),
    });
    let (req_b2, mut gb2) = incoming_with_qos(&tight2, vec![1; 64], 128, g_b2, 0, Some(t0));
    let (req_p, mut gp) = incoming_with_qos(
        &tight2,
        vec![2; 50],
        128,
        grant(98, "flash", 1, Lane::Default),
        0,
        Some(t0),
    );
    w2.enqueue_at(vec![req_b2, req_p], t0);
    assert_eq!(w2.admit_at(t0).unwrap(), ControlFlow::Continue(true));
    assert_eq!(w2.scheduler.free_page_count(), 0);
    let handle_b2 = active_handle_for_prompt(&w2, 1).unwrap();
    let handle_p = active_handle_for_prompt(&w2, 2).unwrap();

    let mut seq2 = 0u64;
    let mut t_cur = t0;
    for _ in 0..80 {
        let b_live = w2.scheduler.request(handle_b2).unwrap();
        let p_live = w2.scheduler.request(handle_p).unwrap();
        if b_live.phase == RequestPhase::Decode
            && p_live.phase == RequestPhase::Decode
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
        while gb2.events.try_recv().is_ok() {}
        while gp.events.try_recv().is_ok() {}
        t_cur += Duration::from_secs(1);
    }
    assert_eq!(w2.scheduler.request(handle_b2).unwrap().consumed_tokens, 126);
    assert_eq!(w2.scheduler.stats().preemptions, 0);

    // Submit Decode({B, P}) and complete it directly without an in-flight plan_at.
    let cross = w2.plan_at(t_cur).unwrap().0.expect("boundary crossing step");
    assert_eq!(cross.kind, GraphKind::Decode);
    assert_eq!(cross.lanes.len(), 2);
    seq2 += 1;
    w2.reserve_and_pack(&cross, Fence(seq2)).unwrap();
    complete_step_with_tokens(
        &mut w2,
        &cross,
        seq2,
        &[
            (handle_b2.slot as usize, vec![1], 1),
            (handle_p.slot as usize, vec![1], 1),
        ],
        t_cur,
    );
    while gb2.events.try_recv().is_ok() {}
    while gp.events.try_recv().is_ok() {}
    assert_eq!(w2.scheduler.request(handle_b2).unwrap().consumed_tokens, 127);
    assert_eq!(
        w2.scheduler.stats().preemptions,
        0,
        "debt-incurring B crossing page boundary must not preempt runnable peer P in complete_at"
    );
    assert!(!w2.scheduler.request(handle_p).unwrap().preempted());
    assert!(!w2.scheduler.request(handle_b2).unwrap().preempted());
    let next_p = w2
        .plan_at(t_cur)
        .unwrap()
        .0
        .expect("runnable peer P continues decoding while B is debt-gated");
    assert_eq!(next_p.kind, GraphKind::Decode);
    assert_eq!(step_lanes_prompt_tags(&w2, &next_p), vec![2]);
}
