//! CPU ownership checks for two transfer keys and two or three ranks.
//!
//! The fixture controls when each rank dequeues and when its copy reports a
//! result. The production worker chooses the request; its reply channel feeds
//! the production coordinator. No CUDA work or stream drain runs here.

use std::collections::BTreeSet;

use super::*;
use flare_selene::testing::geometry;

struct Fixture {
    transfers: Transfers,
}

impl Fixture {
    fn new(ranks: usize) -> Self {
        let client_id = next_client_id();
        let (replies, receiver) = mpsc::channel();
        let rank_geom = geometry(64, &[("k", 8192)], 4096);
        let layout = Layout::new(&vec![rank_geom.clone(); ranks]).unwrap();
        let ranks = (0..ranks)
            .map(|rank_idx| {
                let spec = RankSpec::new(
                    rank_geom.clone(),
                    layout.ranks[rank_idx].clone(),
                    false,
                    None,
                    None,
                );
                let worker = Arc::new(SharedRankWorker::new(rank_idx, spec));
                RankHandle {
                    client_id,
                    worker: Some(worker),
                    part: None,
                    outstanding: 0,
                }
            })
            .collect();
        Self {
            transfers: Transfers {
                client_id,
                decode: None,
                profile: None,
                receive_profiles: Vec::new(),
                async_host_codec: None,
                layout,
                ranks,
                reply_sender: Some(replies),
                receiver,
                pending: HashMap::new(),
                detach_error: None,
            },
        }
    }

    fn submit(&mut self, job: Job, accepted: usize) -> Result<()> {
        // Exercise refusal at the locked offer, after the all-rank liveness
        // precheck. Masks are independent fault injections, not worker restarts.
        for (rank, handle) in self.transfers.ranks.iter().enumerate() {
            let worker = handle.worker.as_ref().unwrap();
            worker.state.lock().unwrap().worker_stopped = accepted & (1 << rank) == 0;
        }
        let result = self.transfers.submit(job.clone());
        for (rank, handle) in self.transfers.ranks.iter().enumerate() {
            let worker = handle.worker.as_ref().unwrap();
            let mut state = worker.state.lock().unwrap();
            state.worker_stopped = false;
            let queue = match job.direction {
                Direction::In => &state.inbound,
                Direction::Out => &state.outbound,
            };
            assert_eq!(queue.len(), usize::from(accepted & (1 << rank) != 0));
            if let Some(request) = queue.front() {
                assert_eq!(request.job, job);
            }
        }
        result
    }

    fn dequeue(&self, rank: usize) -> RankRequest {
        let worker = self.transfers.ranks[rank].worker.as_ref().unwrap();
        // No background thread consumes these queues. A missing request must
        // fail the witness rather than put pop_next to sleep.
        let state = worker.state.lock().unwrap();
        assert!(!state.inbound.is_empty() || !state.outbound.is_empty());
        drop(state);
        worker.pop_next().unwrap()
    }

    fn finish(&self, rank: usize, request: RankRequest, result: Result<()>, bytes: u64) {
        request
            .reply_to
            .send(RankReply {
                id: request.job.id,
                window: request.job.window,
                rank,
                result,
                bytes,
                active_elapsed: Duration::ZERO,
            })
            .unwrap();
        let worker = self.transfers.ranks[rank].worker.as_ref().unwrap();
        worker.clear_executing();
    }
}

fn job(window: usize, distinct_ids: bool) -> Job {
    Job {
        codec: None,
        id: JobId(if distinct_ids { window as u64 + 1 } else { 1 }),
        window: if distinct_ids { 0 } else { window as u32 },
        direction: if window == 0 {
            Direction::Out
        } else {
            Direction::In
        },
        pages: vec![],
        row: None,
        replication: Default::default(),
    }
}

fn error_code(error: &Error) -> usize {
    let text = error.to_string();
    if let Some(rank) = text.strip_prefix("copy rank ") {
        return 4 + rank.parse::<usize>().unwrap();
    }
    let rank = text
        .strip_prefix("rank ")
        .unwrap()
        .split(' ')
        .next()
        .unwrap();
    1 + rank.parse::<usize>().unwrap()
}

fn projection(
    transfers: &Transfers,
    accepted: [usize; 2],
    done: [usize; 2],
    jobs: &[Job; 2],
    replies: &[Reply],
) -> Vec<usize> {
    let mut result = Vec::new();
    for window in 0..2 {
        let key = (jobs[window].id, jobs[window].window);
        let pending = transfers.pending.get(&key);
        let finished: Vec<_> = replies
            .iter()
            .filter(|reply| (reply.id, reply.window) == key)
            .collect();
        let error = pending
            .and_then(|pending| pending.error.as_ref())
            .or_else(|| {
                finished
                    .first()
                    .and_then(|reply| reply.result.as_ref().err())
            });
        let bytes = pending
            .map(|pending| pending.bytes)
            .or_else(|| finished.first().map(|reply| reply.bytes))
            .unwrap_or(0);
        result.extend([
            accepted[window],
            done[window],
            usize::from(pending.is_some()),
            finished.len(),
            error.map(error_code).unwrap_or(0),
            bytes as usize,
        ]);
    }
    result.extend(transfers.ranks.iter().map(|rank| rank.outstanding));
    result.resize(15, 0);
    result.push(transfers.ranks.len());
    result
}

fn record(
    edges: &mut BTreeSet<Vec<Vec<usize>>>,
    before: Vec<usize>,
    action: [usize; 3],
    after: Vec<usize>,
) {
    edges.insert(vec![before, action.to_vec(), after]);
}

fn schedules(accepted: [usize; 2], ranks: usize) -> Vec<Vec<(usize, usize)>> {
    fn visit(
        accepted: [usize; 2],
        ranks: usize,
        done: [usize; 2],
        path: &mut Vec<(usize, usize)>,
        result: &mut Vec<Vec<(usize, usize)>>,
    ) {
        if done == accepted {
            result.push(path.clone());
            return;
        }
        for window in 0..2 {
            for rank in 0..ranks {
                let bit = 1 << rank;
                if accepted[window] & bit == 0 || done[window] & bit != 0 {
                    continue;
                }
                let mut next = done;
                next[window] |= bit;
                path.push((window, rank));
                visit(accepted, ranks, next, path, result);
                path.pop();
            }
        }
    }
    let mut result = Vec::new();
    visit(accepted, ranks, [0; 2], &mut Vec::new(), &mut result);
    result
}

#[test]
fn offload_transfers_match_model() {
    let mut edges = BTreeSet::new();
    let mut cases = 0;
    for ranks in 2..=3 {
        let mut fixture = Fixture::new(ranks);
        for first in 0..1 << ranks {
            for second in 0..1 << ranks {
                let masks = [first, second];
                for path in schedules(masks, ranks) {
                    let mut capture_first = [false; 3];
                    for &(window, rank) in path.iter().rev() {
                        capture_first[rank] = window == 0;
                    }
                    for failures in 0..1 << path.len() {
                        for distinct_ids in [false, true] {
                            cases += 1;
                            let jobs = [job(0, distinct_ids), job(1, distinct_ids)];
                            let mut executing: [Option<RankRequest>; 3] = [None, None, None];
                            let mut accepted = [0; 2];
                            let mut done = [0; 2];
                            let mut replies = Vec::new();
                            let mut bytes = [0; 2];
                            let mut errors = [0; 2];
                            assert_eq!(fixture.transfers.in_flight(), 0);
                            for window in 0..2 {
                                let before = projection(
                                    &fixture.transfers,
                                    accepted,
                                    done,
                                    &jobs,
                                    &replies,
                                );
                                let result =
                                    fixture.submit(jobs[window].clone(), masks[window]);
                                assert_eq!(result.is_ok(), masks[window] != 0);
                                if result.is_ok() {
                                    accepted[window] = masks[window];
                                    errors[window] = (0..ranks)
                                        .find(|rank| masks[window] & (1 << rank) == 0)
                                        .map_or(0, |rank| 1 + rank);
                                }
                                record(
                                    &mut edges,
                                    before,
                                    [1, window, masks[window]],
                                    projection(
                                        &fixture.transfers,
                                        accepted,
                                        done,
                                        &jobs,
                                        &replies,
                                    ),
                                );
                                if result.is_ok() {
                                    let before = projection(
                                        &fixture.transfers,
                                        accepted,
                                        done,
                                        &jobs,
                                        &replies,
                                    );
                                    let error = fixture
                                        .transfers
                                        .submit(jobs[window].clone())
                                        .unwrap_err();
                                    assert!(error.to_string().contains("already in flight"));
                                    record(
                                        &mut edges,
                                        before,
                                        [4, window, 0],
                                        projection(
                                            &fixture.transfers,
                                            accepted,
                                            done,
                                            &jobs,
                                            &replies,
                                        ),
                                    );
                                }
                                if window == 0 {
                                    // A capture can win only if already taken before the
                                    // restore arrives (the streak limit is not reached here).
                                    for (rank, &early) in capture_first.iter().enumerate() {
                                        if early {
                                            executing[rank] = Some(fixture.dequeue(rank));
                                        }
                                    }
                                }
                            }
                            for (index, &(window, rank)) in path.iter().enumerate() {
                                let failed = failures & (1 << index) != 0;
                                let before = projection(
                                    &fixture.transfers,
                                    accepted,
                                    done,
                                    &jobs,
                                    &replies,
                                );
                                let request = executing[rank]
                                    .take()
                                    .unwrap_or_else(|| fixture.dequeue(rank));
                                assert_eq!(
                                    request.job, jobs[window],
                                    "rank must finish its executing capture or choose the queued restore"
                                );
                                let result = if failed {
                                    Err(invalid(format!("copy rank {rank}")))
                                } else {
                                    Ok(())
                                };
                                let copied = if failed { 0 } else { rank as u64 + 1 };
                                fixture.finish(rank, request, result, copied);
                                fixture.transfers.poll(&mut replies);
                                done[window] |= 1 << rank;
                                if failed && errors[window] == 0 {
                                    errors[window] = 4 + rank;
                                }
                                if !failed {
                                    bytes[window] += rank as u64 + 1;
                                }
                                for w in 0..2 {
                                    let key = (jobs[w].id, jobs[w].window);
                                    let remaining =
                                        (accepted[w] & !done[w]).count_ones() as usize;
                                    assert_eq!(
                                        fixture.transfers.pending.contains_key(&key),
                                        remaining != 0,
                                        "accepted rank replies must retain pending ownership until the final reply"
                                    );
                                    if let Some(pending) = fixture.transfers.pending.get(&key) {
                                        assert_eq!(pending.remaining, remaining);
                                    }
                                    let aggregate: Vec<_> = replies
                                        .iter()
                                        .filter(|reply| (reply.id, reply.window) == key)
                                        .collect();
                                    assert_eq!(
                                        aggregate.len(),
                                        usize::from(accepted[w] != 0 && remaining == 0),
                                        "exactly one aggregate reply follows all accepted rank replies"
                                    );
                                    if let Some(reply) = aggregate.first() {
                                        assert_eq!(reply.direction, jobs[w].direction);
                                        assert_eq!(reply.bytes, bytes[w]);
                                        assert_eq!(
                                            reply
                                                .result
                                                .as_ref()
                                                .err()
                                                .map(error_code)
                                                .unwrap_or(0),
                                            errors[w], "aggregate must retain the first offer or copy error"
                                        );
                                    }
                                }
                                for rank in 0..ranks {
                                    assert_eq!(
                                        fixture.transfers.ranks[rank].outstanding,
                                        (0..2)
                                            .filter(
                                                |&w| accepted[w] & !done[w] & (1 << rank) != 0
                                            )
                                            .count()
                                    );
                                }
                                record(
                                    &mut edges,
                                    before,
                                    [2, window, rank + 3 * usize::from(failed)],
                                    projection(
                                        &fixture.transfers,
                                        accepted,
                                        done,
                                        &jobs,
                                        &replies,
                                    ),
                                );
                            }
                            let before =
                                projection(&fixture.transfers, accepted, done, &jobs, &replies);
                            fixture.transfers.poll(&mut replies);
                            record(
                                &mut edges,
                                before,
                                [3, 0, 0],
                                projection(&fixture.transfers, accepted, done, &jobs, &replies),
                            );
                            assert_eq!(
                                replies.len(),
                                masks.iter().filter(|&&mask| mask != 0).count()
                            );
                        }
                    }
                }
            }
        }
    }
    println!(
        "offload transfer scenarios {cases}; distinct edges {}",
        edges.len()
    );
    for edge in edges {
        println!("OFFLOAD_EDGE {edge:?}");
    }
}

#[test]
fn a_failed_packed_decode_fences_the_other_two_ranks_before_release() {
    let mut f = Fixture::new(3);
    let mut work = job(1, true);
    work.codec = Some(flare_selene::codec_copy::Window::restore_pinned(0, vec![]));
    f.submit(work.clone(), 7).unwrap();
    let mut replies = Vec::new();
    for rank in [1, 2, 0] {
        let request = f.dequeue(rank);
        let result = if rank == 1 {
            Err(invalid("original codec checksum mismatch"))
        } else {
            Ok(())
        };
        f.finish(rank, request, result, 0);
        f.transfers.poll(&mut replies);
        if rank != 0 {
            assert!(replies.is_empty());
            assert_eq!(f.transfers.in_flight(), 1);
        }
    }
    assert_eq!(replies.len(), 1);
    assert_eq!(
        replies.pop().unwrap().result.unwrap_err().to_string(),
        "original codec checksum mismatch"
    );
    assert_eq!(f.transfers.in_flight(), 0);
}

#[test]
fn failed_restore_returns_credit_only_after_each_rank_reply_is_consumed() {
    let mut f = Fixture::new(2);
    let capture = |window: usize| Job {
        window: window as u32,
        ..job(0, false)
    };
    let restore = job(1, true);
    for window in 0..QUEUE_DEPTH - 1 {
        f.transfers.submit(capture(window)).unwrap();
    }
    f.transfers.submit(restore.clone()).unwrap();
    let extra = capture(QUEUE_DEPTH - 1);
    let mut replies = Vec::new();
    for rank in 0..2 {
        let request = f.dequeue(rank);
        assert_eq!(request.job, restore);
        let result = if rank == 0 {
            Err(invalid("restore failed"))
        } else {
            Ok(())
        };
        f.finish(rank, request, result, 0);
        let refusal = f.transfers.submit(extra.clone()).unwrap_err();
        assert!(
            refusal.to_string().contains(&format!("queue for rank {rank} holds")),
            "only a consumed rank reply can return its credit: {refusal}"
        );
        f.transfers.poll(&mut replies);
        if rank == 0 {
            assert!(replies.is_empty());
            assert_eq!(f.transfers.in_flight(), QUEUE_DEPTH);
        }
    }
    assert_eq!(replies.len(), 1);
    let reply = replies.pop().unwrap();
    assert_eq!((reply.id, reply.window), (restore.id, restore.window));
    assert_eq!(reply.result.unwrap_err().to_string(), "restore failed");
    f.transfers.submit(extra).unwrap();
    for window in 0..QUEUE_DEPTH {
        for rank in 0..2 {
            let request = f.dequeue(rank);
            assert_eq!(request.job, capture(window));
            f.finish(rank, request, Ok(()), 1);
        }
        f.transfers.poll(&mut replies);
        assert_eq!(replies.len(), 1);
        let reply = replies.pop().unwrap();
        assert_eq!((reply.id, reply.window), (JobId(1), window as u32));
        assert_eq!(reply.bytes, 2);
        reply.result.unwrap();
    }
    assert_eq!(f.transfers.in_flight(), 0);
    assert!(f.transfers.ranks.iter().all(|handle| handle.outstanding == 0));
    f.transfers.close().unwrap();
}
