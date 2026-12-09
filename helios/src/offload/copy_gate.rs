/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Coordinates host prefix-cache Copy Engine transfers against in-graph peer copies.
//!
//! Tensor-parallel graphs that drive peer-to-peer transfers through CUDA Copy Engine
//! nodes (`Node::Copy` targeting `Memory::Peer`, such as `b12x`'s PCIe DMA ring
//! collectives) can deadlock on discrete PCIe GPUs when another stream issues
//! concurrent device-to-host or host-to-device Copy Engine batches on the same
//! devices. This gate lets offload workers issue batches concurrently across ranks
//! while no peer-copy graph is in flight, pauses new offload batches between
//! `BATCH_BYTES` windows while peer-copy graphs execute, and grants bounded
//! fairness turns to waiting offload batches under continuous pipelined peer-copy
//! traffic so neither inbound restores nor outbound checkpoint unpins starve.

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use flare_selene::Direction;

use crate::{Error, ExecutionError, Result, cache::Fence};

/// Maximum time a model worker waits for in-flight offload Copy Engine batches
/// to drain before failing the submission rather than hanging silently.
/// Aligned with `ThreadedExecutor`'s 120 s stall deadline.
pub const PEER_GRAPH_GATE_TIMEOUT: Duration = Duration::from_secs(120);

/// Maximum consecutive peer-copy graph admissions while only background outbound
/// offload batches (`Direction::Out`) are waiting before the gate yields one
/// concurrent wave to waiting offload workers. Bounds starvation under 2-frame
/// pipelined decode while keeping background evictions unobtrusive to decode ITL.
const MAX_PEER_STREAK_WHILE_OUTBOUND_WAITING: usize = 32;

/// Maximum consecutive peer-copy graph admissions while at least one foreground
/// inbound restore batch (`Direction::In`) is waiting before the gate yields a
/// wave so foreground prefix restores make rapid progress under concurrent decode.
const MAX_PEER_STREAK_WHILE_INBOUND_WAITING: usize = 1;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
enum Turn {
    #[default]
    Peer,
    Offload,
}

#[derive(Clone, Default, Debug, PartialEq, Eq, Hash)]
struct State {
    peer_graphs_active: usize,
    peer_graphs_waiting: usize,
    offload_batches_active: usize,
    inbound_batches_waiting: usize,
    outbound_batches_waiting: usize,
    outbound_paused: bool,
    peer_entries_while_offload_waiting: usize,
    turn: Turn,
    offload_wave_remaining: usize,
}

impl State {
    #[cfg(test)]
    fn offload_batches_waiting(&self) -> usize {
        self.inbound_batches_waiting + self.outbound_batches_waiting
    }

    fn active_offload_waiters(&self) -> usize {
        self.inbound_batches_waiting
            + if self.outbound_paused {
                0
            } else {
                self.outbound_batches_waiting
            }
    }

    fn peer_streak_limit(&self) -> usize {
        if self.inbound_batches_waiting > 0 {
            MAX_PEER_STREAK_WHILE_INBOUND_WAITING
        } else {
            MAX_PEER_STREAK_WHILE_OUTBOUND_WAITING
        }
    }

    fn maybe_arm_offload_wave(&mut self) -> bool {
        let waiting = self.active_offload_waiters();
        if self.peer_graphs_active == 0
            && self.turn == Turn::Peer
            && waiting > 0
            && self.peer_entries_while_offload_waiting >= self.peer_streak_limit()
        {
            self.turn = Turn::Offload;
            // When foreground restores are waiting, grant the wave to waiting
            // inbound restores so background evictions cannot consume their slots.
            self.offload_wave_remaining = if self.inbound_batches_waiting > 0 {
                self.inbound_batches_waiting
            } else {
                waiting
            };
            self.peer_entries_while_offload_waiting = 0;
            true
        } else {
            false
        }
    }

    fn peer_needs_wait(&self) -> bool {
        self.offload_batches_active > 0
            || (self.peer_graphs_active == 0
                && self.turn == Turn::Offload
                && self.offload_wave_remaining > 0)
    }

    fn enter_peer(&mut self) {
        self.turn = Turn::Peer;
        if self.active_offload_waiters() > 0 {
            self.peer_entries_while_offload_waiting += 1;
        } else {
            self.peer_entries_while_offload_waiting = 0;
        }
        self.peer_graphs_active += 1;
    }

    fn exit_peer(&mut self) -> bool {
        self.peer_graphs_active = self.peer_graphs_active.saturating_sub(1);
        if self.peer_graphs_active == 0 {
            if !self.maybe_arm_offload_wave() && self.active_offload_waiters() == 0 {
                self.peer_entries_while_offload_waiting = 0;
                if self.offload_wave_remaining == 0 {
                    self.turn = Turn::Peer;
                }
            }
            true
        } else {
            false
        }
    }

    fn exit_offload(&mut self) -> bool {
        self.offload_batches_active = self.offload_batches_active.saturating_sub(1);
        self.offload_batches_active == 0
    }
}

/// Per-runtime gate serializing offload Copy Engine batches against peer-copy graphs.
///
/// Offload workers on different ranks may hold [`OffloadBatchGuard`] concurrently.
/// Multiple pipelined peer-copy graphs may hold [`PeerGraphGuard`] concurrently.
/// Peer-copy graphs take priority by default, yield a bounded concurrent wave to
/// waiting offload batches after [`MAX_PEER_STREAK_WHILE_INBOUND_WAITING`] (for
/// foreground `Direction::In` restores) or [`MAX_PEER_STREAK_WHILE_OUTBOUND_WAITING`]
/// (for background `Direction::Out` evictions) consecutive admissions so pipelined
/// decode cannot starve offload, and fail with a timeout error if an offload batch
/// fails to drain within [`PEER_GRAPH_GATE_TIMEOUT`]. Every guard releases on drop
/// including panic unwind.
#[derive(Default, Debug)]
pub struct CopyEngineGate {
    state: Mutex<State>,
    changed: Condvar,
}

impl CopyEngineGate {
    pub fn new() -> Self {
        Self::default()
    }

    /// Pause or resume background `Direction::Out` Copy Engine batches between
    /// `BATCH_BYTES` windows while foreground `Direction::In` restores remain unaffected.
    ///
    /// Used on copy-gated hosts while active decode runs with comfortable VRAM
    /// headroom so any previously-started idle outbound checkpoint pauses cleanly
    /// without contending with active decode or draining peer-copy pipelines, then
    /// resumes immediately on idle, VRAM pressure, foreground inbound restore, or
    /// shutdown.
    pub fn set_outbound_paused(&self, paused: bool) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.outbound_paused == paused {
            return;
        }
        state.outbound_paused = paused;
        if paused {
            if state.turn == Turn::Offload {
                state.offload_wave_remaining =
                    state.offload_wave_remaining.min(state.inbound_batches_waiting);
                if state.offload_wave_remaining == 0 {
                    state.turn = Turn::Peer;
                }
            }
            if state.inbound_batches_waiting == 0 {
                state.peer_entries_while_offload_waiting = 0;
            }
        }
        self.changed.notify_all();
    }

    #[cfg(test)]
    pub(crate) fn is_outbound_paused(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .outbound_paused
    }

    #[cfg(test)]
    pub(crate) fn outbound_batches_waiting(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .outbound_batches_waiting
    }

    /// True when waiting offload batches have earned the next Copy Engine turn so
    /// a pipelined executor should pause submitting additional frames until active
    /// peer-copy frames drain to zero.
    pub fn should_yield_to_offload(&self) -> bool {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.turn == Turn::Offload
            || (state.active_offload_waiters() > 0
                && state.peer_entries_while_offload_waiting >= state.peer_streak_limit())
    }

    /// Wait up to [`PEER_GRAPH_GATE_TIMEOUT`] for any in-flight offload Copy Engine
    /// batches to finish and hold the gate open for a peer-copy graph until the
    /// returned guard drops.
    pub fn enter_peer_graph(self: &Arc<Self>) -> Result<PeerGraphGuard> {
        self.enter_peer_graph_timeout(PEER_GRAPH_GATE_TIMEOUT)
    }

    /// Bounded variant of [`Self::enter_peer_graph`] with an explicit timeout.
    fn enter_peer_graph_timeout(
        self: &Arc<Self>,
        timeout: Duration,
    ) -> Result<PeerGraphGuard> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.maybe_arm_offload_wave() {
            self.changed.notify_all();
        }
        // Only wait for an offload turn when no peer graph is currently active so
        // a single-threaded pipelined caller can never self-deadlock on its own frame.
        if state.peer_needs_wait() {
            state.peer_graphs_waiting += 1;
            let deadline = Instant::now() + timeout;
            while state.peer_needs_wait() {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    state.peer_graphs_waiting = state.peer_graphs_waiting.saturating_sub(1);
                    if state.peer_graphs_waiting == 0 {
                        self.changed.notify_all();
                    }
                    return Err(Error::execution(
                        ExecutionError::Drain,
                        format!(
                            "timed out after {timeout:?} waiting for offload Copy Engine batches to drain \
                             (offload_active={}, offload_waiting={}, inbound_waiting={}, outbound_waiting={}, outbound_paused={}, turn={:?}, wave_remaining={})",
                            state.offload_batches_active,
                            state.active_offload_waiters(),
                            state.inbound_batches_waiting,
                            state.outbound_batches_waiting,
                            state.outbound_paused,
                            state.turn,
                            state.offload_wave_remaining,
                        ),
                    ));
                }
                let (guard, wait_res) = self
                    .changed
                    .wait_timeout(state, remaining)
                    .unwrap_or_else(|e| e.into_inner());
                state = guard;
                if wait_res.timed_out() && state.peer_needs_wait() {
                    continue;
                }
            }
            state.peer_graphs_waiting = state.peer_graphs_waiting.saturating_sub(1);
        }
        state.enter_peer();
        Ok(PeerGraphGuard {
            gate: Arc::clone(self),
        })
    }

    fn offload_must_wait_for(s: &State, direction: Direction) -> bool {
        s.peer_graphs_active > 0
            || (direction == Direction::Out
                && (s.outbound_paused || s.inbound_batches_waiting > 0))
            || (s.peer_graphs_waiting > 0
                && !(s.turn == Turn::Offload && s.offload_wave_remaining > 0))
    }

    fn take_offload_lease(&self, state: &mut State) -> OffloadBatchGuard<'_> {
        if state.turn == Turn::Offload && state.offload_wave_remaining > 0 {
            state.offload_wave_remaining -= 1;
            if state.offload_wave_remaining == 0 {
                state.turn = Turn::Peer;
            }
        }
        state.offload_batches_active += 1;
        OffloadBatchGuard { gate: self }
    }

    /// Wait until no peer-copy graph is active and this background outbound batch is
    /// permitted to run, returning the active offload batch lease.
    pub fn enter_offload_batch(&self) -> OffloadBatchGuard<'_> {
        self.enter_offload_batch_for(Direction::Out)
    }

    /// Wait until no peer-copy graph is active and this offload batch is permitted to
    /// run for `direction`, returning the active offload batch lease.
    ///
    /// Foreground `Direction::In` restores earn an earlier fairness turn from peer-copy
    /// graphs (`MAX_PEER_STREAK_WHILE_INBOUND_WAITING`) and take priority over queued
    /// background `Direction::Out` batches while waiting.
    pub fn enter_offload_batch_for(&self, direction: Direction) -> OffloadBatchGuard<'_> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if Self::offload_must_wait_for(&state, direction) {
            match direction {
                Direction::In => state.inbound_batches_waiting += 1,
                Direction::Out => state.outbound_batches_waiting += 1,
            }
            #[cfg(test)]
            self.changed.notify_all();
            while Self::offload_must_wait_for(&state, direction) {
                state = self.changed.wait(state).unwrap_or_else(|e| e.into_inner());
            }
            match direction {
                Direction::In => {
                    state.inbound_batches_waiting =
                        state.inbound_batches_waiting.saturating_sub(1);
                    if state.inbound_batches_waiting == 0
                        && !state.outbound_paused
                        && state.outbound_batches_waiting > 0
                        && state.peer_graphs_waiting == 0
                    {
                        self.changed.notify_all();
                    }
                }
                Direction::Out => {
                    state.outbound_batches_waiting =
                        state.outbound_batches_waiting.saturating_sub(1);
                }
            }
        }
        self.take_offload_lease(&mut state)
    }

    /// Acquire an active offload batch lease immediately for `direction` when no peer-copy
    /// graph blocks entry; returns `None` without waiting or mutating wait/wave counters.
    pub fn try_enter_offload_batch_for(&self, direction: Direction) -> Option<OffloadBatchGuard<'_>> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if Self::offload_must_wait_for(&state, direction) {
            return None;
        }
        Some(self.take_offload_lease(&mut state))
    }

    /// Acquire an active offload batch lease immediately when no peer-copy graph blocks
    /// entry; returns `None` without waiting or mutating wait/wave counters otherwise.
    pub fn try_enter_offload_batch(&self) -> Option<OffloadBatchGuard<'_>> {
        self.try_enter_offload_batch_for(Direction::Out)
    }

    /// Wait until at least `count` offload batches are blocked inside
    /// [`Self::enter_offload_batch`], panicking if `timeout` elapses first.
    #[cfg(test)]
    pub(crate) fn wait_offload_waiting(&self, count: usize, timeout: Duration) {
        let deadline = Instant::now() + timeout;
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while state.offload_batches_waiting() < count {
            let remaining = deadline.saturating_duration_since(Instant::now());
            assert!(
                !remaining.is_zero(),
                "timed out after {timeout:?} waiting for {count} offload batch(es) at CopyEngineGate (saw {})",
                state.offload_batches_waiting()
            );
            let (guard, _) = self
                .changed
                .wait_timeout(state, remaining)
                .unwrap_or_else(|e| e.into_inner());
            state = guard;
        }
    }
}

/// Active peer-copy graph lease; dropping resumes paused offload batches once the
/// last active peer-copy graph completes.
#[derive(Debug)]
pub struct PeerGraphGuard {
    gate: Arc<CopyEngineGate>,
}

impl Drop for PeerGraphGuard {
    fn drop(&mut self) {
        let mut state = self.gate.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.exit_peer() {
            self.gate.changed.notify_all();
        }
    }
}

/// Active offload Copy Engine batch lease; dropping unblocks waiting peer-copy
/// graphs once all active offload batches finish.
#[derive(Debug)]
pub struct OffloadBatchGuard<'a> {
    gate: &'a CopyEngineGate,
}

impl Drop for OffloadBatchGuard<'_> {
    fn drop(&mut self) {
        let mut state = self.gate.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.exit_offload() {
            self.gate.changed.notify_all();
        }
    }
}

/// Tracks active [`PeerGraphGuard`] leases in fence order for an executor loop.
#[derive(Debug, Default)]
pub struct PeerGraphLeases {
    copy_gate: Option<Arc<CopyEngineGate>>,
    peer_copy_graphs: Vec<bool>,
    guards: VecDeque<(Fence, PeerGraphGuard)>,
}

impl PeerGraphLeases {
    pub fn new(copy_gate: Option<Arc<CopyEngineGate>>, peer_copy_graphs: Vec<bool>) -> Self {
        Self {
            copy_gate,
            peer_copy_graphs,
            guards: VecDeque::new(),
        }
    }

    /// True when the executor holds at least one active peer-copy lease and waiting
    /// offload batches have earned a bounded turn, signaling the worker to drain
    /// in-flight frames before submitting another pipelined frame.
    pub fn should_drain_for_offload(&self) -> bool {
        !self.guards.is_empty()
            && self
                .copy_gate
                .as_deref()
                .is_some_and(CopyEngineGate::should_yield_to_offload)
    }

    /// Acquire a peer-copy lease when `graph` contains peer-copy nodes and a gate is attached.
    pub fn enter(&self, graph: usize) -> Result<Option<PeerGraphGuard>> {
        if self.peer_copy_graphs.get(graph).copied().unwrap_or(false) {
            self.copy_gate
                .as_ref()
                .map(CopyEngineGate::enter_peer_graph)
                .transpose()
        } else {
            Ok(None)
        }
    }

    /// Record an acquired lease against its submitted fence.
    pub fn track(&mut self, fence: Option<Fence>, guard: Option<PeerGraphGuard>) {
        if let (Some(fence), Some(guard)) = (fence, guard) {
            self.guards.push_back((fence, guard));
        }
    }

    /// Release every lease whose fence completed at or before `fence`.
    pub fn release_through(&mut self, fence: Fence) {
        while self
            .guards
            .front()
            .is_some_and(|(queued, _)| *queued <= fence)
        {
            self.guards.pop_front();
        }
    }

    /// Release all remaining leases after executor drain or teardown so host-store
    /// close cannot block waiting on paused offload threads.
    pub fn clear(&mut self) {
        self.guards.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        Barrier,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    };
    use std::thread;

    #[test]
    fn offload_batches_run_concurrently_across_ranks() {
        let gate = Arc::new(CopyEngineGate::new());
        let barrier = Arc::new(Barrier::new(2));
        let workers: Vec<_> = (0..2)
            .map(|_| {
                let gate = Arc::clone(&gate);
                let barrier = Arc::clone(&barrier);
                thread::spawn(move || {
                    let _guard = gate.enter_offload_batch();
                    barrier.wait();
                })
            })
            .collect();
        for worker in workers {
            worker.join().unwrap();
        }
    }

    #[test]
    fn peer_graph_waits_for_active_offload_and_blocks_new_batches_until_all_complete() {
        let gate = Arc::new(CopyEngineGate::new());
        let offload_started = Arc::new(Barrier::new(2));
        let release_offload = Arc::new(Barrier::new(2));
        let peer_entered = Arc::new(AtomicBool::new(false));
        let second_offload_entered = Arc::new(AtomicBool::new(false));

        // 1. Start an offload batch and hold it active.
        let g1 = Arc::clone(&gate);
        let started = Arc::clone(&offload_started);
        let release = Arc::clone(&release_offload);
        let first_offload = thread::spawn(move || {
            let _guard = g1.enter_offload_batch();
            started.wait();
            release.wait();
        });
        offload_started.wait();

        // 2. Request a peer-copy graph: it must block while first_offload is active.
        let g2 = Arc::clone(&gate);
        let entered = Arc::clone(&peer_entered);
        let peer_ready = Arc::new(Barrier::new(2));
        let peer_release = Arc::new(Barrier::new(2));
        let pr = Arc::clone(&peer_ready);
        let pl = Arc::clone(&peer_release);
        let peer_thread = thread::spawn(move || {
            let guard1 = g2.enter_peer_graph().unwrap();
            // Pipelined second peer-copy graph must enter immediately without blocking.
            let guard2 = g2.enter_peer_graph().unwrap();
            entered.store(true, Ordering::Release);
            pr.wait();
            drop(guard1);
            // Still holding guard2: new offload batches must stay blocked.
            thread::sleep(Duration::from_millis(20));
            pl.wait();
            drop(guard2);
        });

        thread::sleep(Duration::from_millis(15));
        assert!(
            !peer_entered.load(Ordering::Acquire),
            "peer-copy graph entered while offload batch was active"
        );

        // 3. Release first offload -> peer-copy graph enters.
        release_offload.wait();
        first_offload.join().unwrap();
        peer_ready.wait();
        assert!(peer_entered.load(Ordering::Acquire));

        // 4. Start a second offload batch while guard2 is still active -> must block.
        let g3 = Arc::clone(&gate);
        let second_entered = Arc::clone(&second_offload_entered);
        let second_offload = thread::spawn(move || {
            let _guard = g3.enter_offload_batch();
            second_entered.store(true, Ordering::Release);
        });

        thread::sleep(Duration::from_millis(15));
        assert!(
            !second_offload_entered.load(Ordering::Acquire),
            "offload batch entered while pipelined peer-copy graph was still active"
        );

        // 5. Release guard2 -> second offload completes.
        peer_release.wait();
        peer_thread.join().unwrap();
        second_offload.join().unwrap();
        assert!(second_offload_entered.load(Ordering::Acquire));
    }

    #[test]
    fn peer_graph_takes_priority_over_continuous_offload_stream() {
        let gate = Arc::new(CopyEngineGate::new());
        let stop = Arc::new(AtomicBool::new(false));
        let completed = Arc::new(AtomicUsize::new(0));
        let workers: Vec<_> = (0..2)
            .map(|_| {
                let gate = Arc::clone(&gate);
                let stop = Arc::clone(&stop);
                let completed = Arc::clone(&completed);
                thread::spawn(move || {
                    while !stop.load(Ordering::Acquire) {
                        let _guard = gate.enter_offload_batch();
                        completed.fetch_add(1, Ordering::Relaxed);
                        thread::sleep(Duration::from_millis(1));
                    }
                })
            })
            .collect();

        while completed.load(Ordering::Relaxed) < 4 {
            thread::yield_now();
        }
        let started = Instant::now();
        let guard = gate.enter_peer_graph().unwrap();
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "peer-copy graph was starved by continuous offload batches"
        );
        drop(guard);
        stop.store(true, Ordering::Release);
        for worker in workers {
            worker.join().unwrap();
        }
    }

    #[test]
    fn offload_makes_forward_progress_under_pipelined_peer_graphs() {
        let gate = Arc::new(CopyEngineGate::new());
        let stop = Arc::new(AtomicBool::new(false));
        let offload_completed = Arc::new(AtomicUsize::new(0));

        // Simulate Worker::run's single-threaded 2-frame pipelined loop using
        // PeerGraphLeases: poll one completed frame, pause pipelining whenever
        // should_drain_for_offload() is true, and otherwise submit up to depth 2.
        let gp = Arc::clone(&gate);
        let sp = Arc::clone(&stop);
        let pipeline = thread::spawn(move || {
            let mut leases = PeerGraphLeases::new(Some(gp), vec![true]);
            let mut in_flight: VecDeque<Fence> = VecDeque::new();
            let mut next_fence = 1u64;
            while !sp.load(Ordering::Acquire) {
                while in_flight.len() < 2 && !leases.should_drain_for_offload() {
                    let guard = leases.enter(0).unwrap();
                    let fence = Fence(next_fence);
                    next_fence += 1;
                    leases.track(Some(fence), guard);
                    in_flight.push_back(fence);
                }
                thread::sleep(Duration::from_millis(1));
                if let Some(done) = in_flight.pop_front() {
                    leases.release_through(done);
                }
            }
            leases.clear();
        });

        // Two offload ranks must both make repeated forward progress concurrently.
        let workers: Vec<_> = (0..2)
            .map(|_| {
                let gate = Arc::clone(&gate);
                let completed = Arc::clone(&offload_completed);
                thread::spawn(move || {
                    for _ in 0..4 {
                        let _guard = gate.enter_offload_batch();
                        completed.fetch_add(1, Ordering::Relaxed);
                        thread::sleep(Duration::from_millis(1));
                    }
                })
            })
            .collect();

        let started = Instant::now();
        for worker in workers {
            worker.join().unwrap();
        }
        assert_eq!(offload_completed.load(Ordering::Acquire), 8);
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "offload starved under 2-frame pipelined peer graphs"
        );
        stop.store(true, Ordering::Release);
        pipeline.join().unwrap();
    }

    #[test]
    fn enter_peer_graph_times_out_without_stranding_gate() {
        let gate = Arc::new(CopyEngineGate::new());
        let offload = gate.enter_offload_batch();
        let err = gate
            .enter_peer_graph_timeout(Duration::from_millis(20))
            .expect_err("peer graph must time out while offload holds the gate");
        assert!(
            err.to_string().contains("timed out"),
            "unexpected timeout error: {err}"
        );
        // Releasing the stuck offload batch must leave the gate clean for both sides.
        drop(offload);
        let peer = gate
            .enter_peer_graph_timeout(Duration::from_millis(100))
            .unwrap();
        drop(peer);
        let _offload2 = gate.enter_offload_batch();
    }

    #[test]
    fn panic_unwind_releases_guards_without_stranding_waiters() {
        let gate = Arc::new(CopyEngineGate::new());
        let g = Arc::clone(&gate);
        let _ = thread::spawn(move || {
            let _guard = g.enter_peer_graph().unwrap();
            panic!("simulated panic holding peer graph guard");
        })
        .join();
        // Subsequent offload batch must acquire immediately.
        let offload = gate.enter_offload_batch();
        drop(offload);

        let g = Arc::clone(&gate);
        let _ = thread::spawn(move || {
            let _guard = g.enter_offload_batch();
            panic!("simulated panic holding offload batch guard");
        })
        .join();
        // Subsequent peer-copy graph must acquire immediately.
        let _peer = gate.enter_peer_graph().unwrap();
    }

    #[test]
    fn peer_graph_leases_release_in_fence_order_and_clear_on_close() {
        let gate = Arc::new(CopyEngineGate::new());
        let mut leases = PeerGraphLeases::new(Some(Arc::clone(&gate)), vec![false, true]);

        // Unflagged graph takes no lease.
        assert!(leases.enter(0).unwrap().is_none());

        // Track two pipelined peer-copy graphs on fences 10 and 11.
        let g1 = leases.enter(1).unwrap();
        assert!(g1.is_some());
        leases.track(Some(Fence(10)), g1);
        let g2 = leases.enter(1).unwrap();
        assert!(g2.is_some());
        leases.track(Some(Fence(11)), g2);

        // Completing fence 10 pops only the first lease; offload must still block on fence 11.
        leases.release_through(Fence(10));
        let entered = Arc::new(AtomicBool::new(false));
        let g_off = Arc::clone(&gate);
        let ent = Arc::clone(&entered);
        let worker = thread::spawn(move || {
            let _guard = g_off.enter_offload_batch();
            ent.store(true, Ordering::Release);
        });
        thread::sleep(Duration::from_millis(15));
        assert!(
            !entered.load(Ordering::Acquire),
            "offload entered while fence 11 lease was still active"
        );

        // Clearing residual leases on close immediately unblocks waiting offload.
        leases.clear();
        worker.join().unwrap();
        assert!(entered.load(Ordering::Acquire));
    }

    #[test]
    fn peer_deferred_ready_drains_active_frames_for_waiting_offload() {
        // Exercises the serve_rank PREPARE -> deferred READY -> poll drain -> READY -> COMMIT
        // protocol when rank 0 pipelines frames while the peer's local gate has waiting offload.
        let gate = Arc::new(CopyEngineGate::new());
        let stop = Arc::new(AtomicBool::new(false));
        let offload_completed = Arc::new(AtomicUsize::new(0));

        let gp = Arc::clone(&gate);
        let sp = Arc::clone(&stop);
        let peer = thread::spawn(move || {
            let mut leases = PeerGraphLeases::new(Some(gp), vec![true]);
            let mut in_flight: VecDeque<Fence> = VecDeque::new();
            let mut prepared: Option<Fence> = None;
            let mut ready_pending = false;
            let mut next_fence = 1u64;
            while !sp.load(Ordering::Acquire) {
                // Incoming PREPARE from rank 0 whenever peer has capacity (< 2 in-flight).
                if prepared.is_none() && in_flight.len() < 2 {
                    let fence = Fence(next_fence);
                    next_fence += 1;
                    prepared = Some(fence);
                    if leases.should_drain_for_offload() {
                        ready_pending = true;
                    } else {
                        // Immediate READY -> COMMIT -> enter + track.
                        let fence = prepared.take().unwrap();
                        let guard = leases.enter(0).unwrap();
                        leases.track(Some(fence), guard);
                        in_flight.push_back(fence);
                    }
                }
                thread::sleep(Duration::from_millis(1));
                if let Some(done) = in_flight.pop_front() {
                    leases.release_through(done);
                }
                if ready_pending && !leases.should_drain_for_offload() {
                    ready_pending = false;
                    let fence = prepared.take().unwrap();
                    let guard = leases.enter(0).unwrap();
                    leases.track(Some(fence), guard);
                    in_flight.push_back(fence);
                }
            }
            leases.clear();
        });

        let g_off = Arc::clone(&gate);
        let completed = Arc::clone(&offload_completed);
        let worker = thread::spawn(move || {
            for _ in 0..4 {
                let _guard = g_off.enter_offload_batch();
                completed.fetch_add(1, Ordering::Relaxed);
                thread::sleep(Duration::from_millis(1));
            }
        });

        let started = Instant::now();
        worker.join().unwrap();
        assert_eq!(offload_completed.load(Ordering::Acquire), 4);
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "peer offload starved under deferred-READY pipelining"
        );
        stop.store(true, Ordering::Release);
        peer.join().unwrap();
    }

    #[test]
    fn try_enter_offload_batch_returns_none_without_blocking_or_burning_wave_tokens() {
        let gate = Arc::new(CopyEngineGate::new());

        // Active peer-copy graph blocks immediate entry without mutating waiting/wave state.
        let peer = gate.enter_peer_graph().unwrap();
        assert!(
            gate.try_enter_offload_batch().is_none(),
            "try_enter_offload_batch must return None while peer-copy graphs block entry"
        );
        {
            let state = gate.state.lock().unwrap();
            assert_eq!(state.offload_batches_active, 0);
            assert_eq!(state.offload_batches_waiting(), 0);
        }
        drop(peer);

        // Uncontended try-enter acquires and releases cleanly.
        let lease = gate
            .try_enter_offload_batch()
            .expect("uncontended try_enter_offload_batch must succeed");
        assert_eq!(gate.state.lock().unwrap().offload_batches_active, 1);
        drop(lease);
        assert_eq!(gate.state.lock().unwrap().offload_batches_active, 0);

        // Waiting peer-copy graph (not in Turn::Offload wave) also rejects try-enter immediately.
        {
            let mut state = gate.state.lock().unwrap();
            state.peer_graphs_waiting = 1;
            state.turn = Turn::Peer;
            state.offload_wave_remaining = 0;
        }
        assert!(gate.try_enter_offload_batch().is_none());
        {
            let mut state = gate.state.lock().unwrap();
            assert_eq!(state.offload_batches_active, 0);
            assert_eq!(state.offload_batches_waiting(), 0);
            state.peer_graphs_waiting = 0;
        }
    }

    #[test]
    fn copy_engine_gate_matches_model() {
        use std::collections::{BTreeSet, HashSet};

        const MAX_PEERS: usize = 2;
        const MAX_OFFLOAD: usize = 3;

        type GateProjection = [u64; 7];
        type GateAction = [u64; 3];

        fn project(s: &State) -> GateProjection {
            [
                s.peer_graphs_active as u64,
                s.peer_graphs_waiting as u64,
                s.offload_batches_active as u64,
                s.offload_batches_waiting() as u64,
                s.peer_entries_while_offload_waiting
                    .min(MAX_PEER_STREAK_WHILE_OUTBOUND_WAITING) as u64,
                match s.turn {
                    Turn::Peer => 0,
                    Turn::Offload => 1,
                },
                s.offload_wave_remaining as u64,
            ]
        }

        fn canonical(mut s: State) -> State {
            s.peer_entries_while_offload_waiting = s
                .peer_entries_while_offload_waiting
                .min(MAX_PEER_STREAK_WHILE_OUTBOUND_WAITING);
            s
        }

        let gate = CopyEngineGate::new();
        let initial = State::default();
        let mut visited: HashSet<GateProjection> = HashSet::new();
        let mut queue: VecDeque<State> = VecDeque::from([initial]);
        let mut edges: BTreeSet<(GateProjection, GateAction, GateProjection)> = BTreeSet::new();
        let mut seen_actions: [bool; 11] = [false; 11];

        while let Some(current) = queue.pop_front() {
            let before = project(&current);
            if !visited.insert(before) {
                continue;
            }
            assert!(
                !(current.peer_graphs_active > 0 && current.offload_batches_active > 0),
                "mutual exclusion violated in state {current:?}"
            );
            // Verify should_yield_to_offload() against production method on the live gate.
            *gate.state.lock().unwrap() = current.clone();
            let expected_yield = current.turn == Turn::Offload
                || (current.offload_batches_waiting() > 0
                    && current.peer_entries_while_offload_waiting
                        >= MAX_PEER_STREAK_WHILE_OUTBOUND_WAITING);
            assert_eq!(gate.should_yield_to_offload(), expected_yield);

            let mut record = |action_code: u64, next_state: State| {
                let next_state = canonical(next_state);
                let after = project(&next_state);
                seen_actions[action_code as usize] = true;
                edges.insert((before, [action_code, 0, 0], after));
                if !visited.contains(&after) {
                    queue.push_back(next_state);
                }
            };

            // Action 1 / 2: enter_peer_graph_timeout initial check (immediate enter vs wait).
            if current.peer_graphs_active + current.peer_graphs_waiting < MAX_PEERS {
                let mut s = current.clone();
                s.maybe_arm_offload_wave();
                if !s.peer_needs_wait() {
                    s.enter_peer();
                    record(1, s);
                } else {
                    s.peer_graphs_waiting += 1;
                    record(2, s);
                }
            }

            // Action 3: waiting peer wakes and acquires lease.
            if current.peer_graphs_waiting > 0 && !current.peer_needs_wait() {
                let mut s = current.clone();
                s.peer_graphs_waiting -= 1;
                s.enter_peer();
                record(3, s);
            }

            // Action 4: waiting peer times out.
            if current.peer_graphs_waiting > 0 && current.peer_needs_wait() {
                let mut s = current.clone();
                s.peer_graphs_waiting -= 1;
                record(4, s);
            }

            // Action 5: active peer guard drops.
            if current.peer_graphs_active > 0 {
                let mut s = current.clone();
                s.exit_peer();
                record(5, s);
            }

            // Action 6 / 7: enter_offload_batch / try_enter_offload_batch entry vs wait.
            if current.offload_batches_active + current.offload_batches_waiting() < MAX_OFFLOAD {
                if !CopyEngineGate::offload_must_wait_for(&current, Direction::Out) {
                    *gate.state.lock().unwrap() = current.clone();
                    let guard = gate
                        .try_enter_offload_batch()
                        .expect("try_enter_offload_batch must succeed when !offload_must_wait");
                    let after_state = gate.state.lock().unwrap().clone();
                    std::mem::forget(guard);
                    record(6, after_state);
                } else {
                    let mut s = current.clone();
                    s.outbound_batches_waiting += 1;
                    record(7, s);
                }
            }

            // Action 8: waiting offload batch wakes and acquires lease.
            if current.outbound_batches_waiting > 0
                && !CopyEngineGate::offload_must_wait_for(&current, Direction::Out)
            {
                let mut s = current.clone();
                s.outbound_batches_waiting -= 1;
                let guard = gate.take_offload_lease(&mut s);
                std::mem::forget(guard);
                record(8, s);
            }

            // Action 9: try_enter_offload_batch rejects without mutating state.
            if CopyEngineGate::offload_must_wait_for(&current, Direction::Out) {
                *gate.state.lock().unwrap() = current.clone();
                assert!(
                    gate.try_enter_offload_batch().is_none(),
                    "try_enter_offload_batch must return None when offload_must_wait"
                );
                let after_state = gate.state.lock().unwrap().clone();
                assert_eq!(after_state, current);
                record(9, after_state);
            }

            // Action 10: active offload batch guard drops.
            if current.offload_batches_active > 0 {
                let mut s = current.clone();
                s.exit_offload();
                record(10, s);
            }
        }

        for code in 1..=10 {
            assert!(
                seen_actions[code],
                "CopyEngineGate conformance test missed action {code}"
            );
        }
        for (before, action, after) in &edges {
            println!("COPY_ENGINE_GATE_EDGE [{before:?}, {action:?}, {after:?}]");
        }
        println!(
            "COPY_ENGINE_GATE_COVERAGE states={} edges={}",
            visited.len(),
            edges.len()
        );
    }

    #[test]
    fn inbound_restore_earns_faster_yield_and_priority_without_peer_overlap() {
        let gate = Arc::new(CopyEngineGate::new());

        // 1. Outbound eviction requires MAX_PEER_STREAK_WHILE_OUTBOUND_WAITING peer entries
        //    before yield; an arriving foreground inbound restore drops the streak threshold
        //    immediately to MAX_PEER_STREAK_WHILE_INBOUND_WAITING (1).
        assert!(MAX_PEER_STREAK_WHILE_OUTBOUND_WAITING > MAX_PEER_STREAK_WHILE_INBOUND_WAITING);
        let peer1 = gate.enter_peer_graph().unwrap();
        let g_out = Arc::clone(&gate);
        let out_done = Arc::new(AtomicBool::new(false));
        let out_done_t = Arc::clone(&out_done);
        let out_worker = thread::spawn(move || {
            let _guard = g_out.enter_offload_batch_for(Direction::Out);
            out_done_t.store(true, Ordering::Release);
        });
        while gate
            .state
            .lock()
            .unwrap()
            .outbound_batches_waiting
            == 0
        {
            thread::yield_now();
        }
        // One peer entry while only outbound is waiting is below MAX_PEER_STREAK_WHILE_OUTBOUND_WAITING.
        let peer2 = gate.enter_peer_graph().unwrap();
        assert!(
            !gate.should_yield_to_offload(),
            "background outbound eviction must not trigger yield after 1 peer entry (threshold={MAX_PEER_STREAK_WHILE_OUTBOUND_WAITING})"
        );

        // Now a foreground inbound restore starts waiting -> yield triggers immediately.
        let g_in = Arc::clone(&gate);
        let in_order = Arc::new(Mutex::new(Vec::<&'static str>::new()));
        let in_order_t = Arc::clone(&in_order);
        let in_worker = thread::spawn(move || {
            let _guard = g_in.enter_offload_batch_for(Direction::In);
            in_order_t.lock().unwrap().push("in");
            thread::sleep(Duration::from_millis(10));
        });
        while gate
            .state
            .lock()
            .unwrap()
            .inbound_batches_waiting
            == 0
        {
            thread::yield_now();
        }
        assert!(
            gate.should_yield_to_offload(),
            "foreground inbound restore must trigger yield after 1 peer entry"
        );
        assert!(!out_done.load(Ordering::Acquire));

        // Release both peer guards: inbound acquires first, and outbound also finishes cleanly.
        drop(peer1);
        drop(peer2);
        in_worker.join().unwrap();
        out_worker.join().unwrap();
        assert_eq!(*in_order.lock().unwrap(), vec!["in"]);
        assert!(out_done.load(Ordering::Acquire));

        // 2. Concurrent stress: 2-frame pipelined peer loop + 2 inbound restore ranks +
        //    2 outbound eviction ranks must maintain strict mutual exclusion (0 overlap)
        //    and complete promptly without deadlock or starvation.
        let stop = Arc::new(AtomicBool::new(false));
        let active_peers = Arc::new(AtomicUsize::new(0));
        let active_offloads = Arc::new(AtomicUsize::new(0));
        let in_completed = Arc::new(AtomicUsize::new(0));
        let out_completed = Arc::new(AtomicUsize::new(0));

        let gp = Arc::clone(&gate);
        let sp = Arc::clone(&stop);
        let ap = Arc::clone(&active_peers);
        let ao = Arc::clone(&active_offloads);
        let pipeline = thread::spawn(move || {
            let mut leases = PeerGraphLeases::new(Some(gp), vec![true]);
            let mut in_flight: VecDeque<Fence> = VecDeque::new();
            let mut next_fence = 1u64;
            while !sp.load(Ordering::Acquire) {
                while in_flight.len() < 2 && !leases.should_drain_for_offload() {
                    let guard = leases.enter(0).unwrap();
                    assert_eq!(
                        ao.load(Ordering::Acquire),
                        0,
                        "peer graph overlapped with active offload batch"
                    );
                    ap.fetch_add(1, Ordering::AcqRel);
                    let fence = Fence(next_fence);
                    next_fence += 1;
                    leases.track(Some(fence), guard);
                    in_flight.push_back(fence);
                }
                thread::sleep(Duration::from_millis(1));
                if let Some(done) = in_flight.pop_front() {
                    ap.fetch_sub(1, Ordering::AcqRel);
                    leases.release_through(done);
                }
            }
            while in_flight.pop_front().is_some() {
                ap.fetch_sub(1, Ordering::AcqRel);
            }
            leases.clear();
        });

        let mut workers = Vec::new();
        for _ in 0..2 {
            let gate = Arc::clone(&gate);
            let ap = Arc::clone(&active_peers);
            let ao = Arc::clone(&active_offloads);
            let done = Arc::clone(&in_completed);
            workers.push(thread::spawn(move || {
                for _ in 0..8 {
                    let _guard = gate.enter_offload_batch_for(Direction::In);
                    ao.fetch_add(1, Ordering::AcqRel);
                    assert_eq!(
                        ap.load(Ordering::Acquire),
                        0,
                        "inbound restore overlapped with active peer graph"
                    );
                    thread::sleep(Duration::from_millis(1));
                    ao.fetch_sub(1, Ordering::AcqRel);
                    done.fetch_add(1, Ordering::Relaxed);
                }
            }));
        }
        for _ in 0..2 {
            let gate = Arc::clone(&gate);
            let ap = Arc::clone(&active_peers);
            let ao = Arc::clone(&active_offloads);
            let done = Arc::clone(&out_completed);
            workers.push(thread::spawn(move || {
                for _ in 0..4 {
                    let _guard = gate.enter_offload_batch_for(Direction::Out);
                    ao.fetch_add(1, Ordering::AcqRel);
                    assert_eq!(
                        ap.load(Ordering::Acquire),
                        0,
                        "outbound eviction overlapped with active peer graph"
                    );
                    thread::sleep(Duration::from_millis(1));
                    ao.fetch_sub(1, Ordering::AcqRel);
                    done.fetch_add(1, Ordering::Relaxed);
                }
            }));
        }

        let started = Instant::now();
        for worker in workers {
            worker.join().unwrap();
        }
        assert_eq!(in_completed.load(Ordering::Acquire), 16);
        assert_eq!(out_completed.load(Ordering::Acquire), 8);
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "inbound/outbound offload stalled under pipelined peer graphs"
        );
        stop.store(true, Ordering::Release);
        pipeline.join().unwrap();
    }

    #[test]
    fn outbound_pause_holds_evictions_during_active_decode_without_blocking_inbound_or_peer_graphs()
    {
        let gate = Arc::new(CopyEngineGate::new());
        gate.set_outbound_paused(true);

        // 1. Waiting Direction::Out stays paused and NEVER triggers should_yield_to_offload()
        //    or blocks peer graphs even across 64 consecutive peer entries.
        let out_done = Arc::new(AtomicBool::new(false));
        let g_out = Arc::clone(&gate);
        let out_done_t = Arc::clone(&out_done);
        let out_worker = thread::spawn(move || {
            let _guard = g_out.enter_offload_batch_for(Direction::Out);
            out_done_t.store(true, Ordering::Release);
        });
        while gate.state.lock().unwrap().outbound_batches_waiting == 0 {
            thread::yield_now();
        }
        for _ in 0..64 {
            let peer = gate.enter_peer_graph_timeout(Duration::from_millis(200)).unwrap();
            assert!(
                !gate.should_yield_to_offload(),
                "paused outbound worker must never trigger peer-graph pipeline drain"
            );
            drop(peer);
        }
        assert!(!out_done.load(Ordering::Acquire));

        // 2. Foreground Direction::In still earns yield after 1 peer entry and completes
        //    promptly even while outbound_paused == true.
        let peer1 = gate.enter_peer_graph().unwrap();
        let g_in = Arc::clone(&gate);
        let in_done = Arc::new(AtomicBool::new(false));
        let in_done_t = Arc::clone(&in_done);
        let in_worker = thread::spawn(move || {
            let _guard = g_in.enter_offload_batch_for(Direction::In);
            in_done_t.store(true, Ordering::Release);
        });
        while gate.state.lock().unwrap().inbound_batches_waiting == 0 {
            thread::yield_now();
        }
        let peer2 = gate.enter_peer_graph().unwrap();
        assert!(gate.should_yield_to_offload());
        drop(peer1);
        drop(peer2);
        in_worker.join().unwrap();
        assert!(in_done.load(Ordering::Acquire));
        assert!(
            !out_done.load(Ordering::Acquire),
            "outbound worker must stay paused while outbound_paused == true"
        );

        // 3. Unpausing immediately wakes and completes the paused outbound worker.
        gate.set_outbound_paused(false);
        out_worker.join().unwrap();
        assert!(out_done.load(Ordering::Acquire));

        // 4. Disarming an already-armed outbound wave via set_outbound_paused(true) unblocks
        //    a waiting peer graph immediately without deadlock or timeout.
        let peer_hold = gate.enter_peer_graph().unwrap();
        let g_out2 = Arc::clone(&gate);
        let out2_done = Arc::new(AtomicBool::new(false));
        let out2_done_t = Arc::clone(&out2_done);
        let out2_worker = thread::spawn(move || {
            let _guard = g_out2.enter_offload_batch_for(Direction::Out);
            out2_done_t.store(true, Ordering::Release);
        });
        while gate.state.lock().unwrap().outbound_batches_waiting == 0 {
            thread::yield_now();
        }
        {
            let mut s = gate.state.lock().unwrap();
            s.peer_entries_while_offload_waiting = MAX_PEER_STREAK_WHILE_OUTBOUND_WAITING;
        }
        gate.set_outbound_paused(true);
        drop(peer_hold);
        let peer_after = gate
            .enter_peer_graph_timeout(Duration::from_millis(200))
            .expect("peer graph must not hang when outbound is paused");
        drop(peer_after);
        assert!(!out2_done.load(Ordering::Acquire));
        gate.set_outbound_paused(false);
        out2_worker.join().unwrap();
        assert!(out2_done.load(Ordering::Acquire));
    }
}
