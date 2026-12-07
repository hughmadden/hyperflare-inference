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

/// Maximum wall-clock wait for a blocked active offload batch before the gate yields
/// an offload lease as soon as active peer-copy graphs drain.
/// Prevents multi-second cold prefill chunks (3-5 s each) from starving a ~20 ms
/// Selene DRAM restore across multiple chunk durations, while leaving fast decode
/// steps on single-wave turns.
const MAX_OFFLOAD_WAIT_BEFORE_YIELD: Duration = Duration::from_millis(50);

/// Time-bounded offload lease granted when an active offload batch waited at least
/// [`MAX_OFFLOAD_WAIT_BEFORE_YIELD`] behind a long peer-copy graph (e.g. a
/// multi-second cold prefill chunk). Allows a full multi-window (~65k, 8-window)
/// Selene DRAM restore to complete cleanly between two cold chunks (<0.5% cold
/// overhead) rather than starving one 64-page window per chunk.
const OFFLOAD_LONG_WAVE_BUDGET: Duration = Duration::from_millis(40);

/// Short idle grace inside an active [`OFFLOAD_LONG_WAVE_BUDGET`] window so
/// Selene can submit the next 64-page window of an in-flight restore without
/// losing the lease, while letting a waiting peer graph resume promptly once
/// all restore windows finish.
const OFFLOAD_WAVE_IDLE_GRACE: Duration = Duration::from_millis(4);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Turn {
    #[default]
    Peer,
    Offload,
}

/// Resolve the optional long-wave offload lease budget when elastic cold-expert
/// decode pacing is active (`current_slots < max_slots` with active decode).
///
/// Defaults to `None` (`0 ms`): suppresses the 40 ms continuous long-wave lease
/// and bounds each offload turn to a single concurrent window per rank so Selene
/// DRAM restores do not starve concurrent zero-copy `W_host` PCIe reads. Set
/// `FLARE_COPY_GATE_ELASTIC_COLD_MAX_WAVE_MS` to a positive millisecond value to
/// allow a shorter bounded lease, or `"off"` to keep the standard 40 ms budget.
fn configured_elastic_cold_long_wave_budget() -> Option<Duration> {
    match std::env::var("FLARE_COPY_GATE_ELASTIC_COLD_MAX_WAVE_MS") {
        Ok(raw) => {
            let trimmed = raw.trim().to_ascii_lowercase();
            if matches!(trimmed.as_str(), "off" | "none" | "unlimited" | "false") {
                return Some(OFFLOAD_LONG_WAVE_BUDGET);
            }
            match trimmed.parse::<u64>() {
                Ok(0) => None,
                Ok(ms) => Some(Duration::from_millis(ms).min(OFFLOAD_LONG_WAVE_BUDGET)),
                Err(_) => None,
            }
        }
        Err(_) => None,
    }
}

#[derive(Debug)]
struct State {
    peer_graphs_active: usize,
    peer_graphs_waiting: usize,
    offload_batches_active: usize,
    inbound_batches_waiting: usize,
    outbound_batches_waiting: usize,
    outbound_paused: bool,
    inbound_waiting_since: Option<Instant>,
    outbound_waiting_since: Option<Instant>,
    peer_entries_while_offload_waiting: usize,
    turn: Turn,
    offload_wave_remaining: usize,
    offload_wave_deadline: Option<Instant>,
    offload_wave_idle_since: Option<Instant>,
    /// True while an Elastic VMM core has cold experts (`current_slots < max_slots`)
    /// and active decode without pending prefill chunks, bounding offload turns to
    /// single-window bursts so Selene H2D does not starve concurrent `W_host` reads.
    elastic_cold_decode_pacing: bool,
    elastic_cold_long_wave_budget: Option<Duration>,
}

impl Default for State {
    fn default() -> Self {
        Self {
            peer_graphs_active: 0,
            peer_graphs_waiting: 0,
            offload_batches_active: 0,
            inbound_batches_waiting: 0,
            outbound_batches_waiting: 0,
            outbound_paused: false,
            inbound_waiting_since: None,
            outbound_waiting_since: None,
            peer_entries_while_offload_waiting: 0,
            turn: Turn::Peer,
            offload_wave_remaining: 0,
            offload_wave_deadline: None,
            offload_wave_idle_since: None,
            elastic_cold_decode_pacing: false,
            elastic_cold_long_wave_budget: configured_elastic_cold_long_wave_budget(),
        }
    }
}

impl State {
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

    fn active_waiting_since(&self) -> Option<Instant> {
        if self.inbound_batches_waiting > 0 {
            self.inbound_waiting_since
        } else if !self.outbound_paused && self.outbound_batches_waiting > 0 {
            self.outbound_waiting_since
        } else {
            None
        }
    }

    fn offload_wait_exceeded(&self) -> bool {
        self.active_waiting_since()
            .is_some_and(|since| since.elapsed() >= MAX_OFFLOAD_WAIT_BEFORE_YIELD)
    }

    fn offload_earned_turn(&self) -> bool {
        self.active_offload_waiters() > 0
            && (self.peer_entries_while_offload_waiting >= self.peer_streak_limit()
                || self.offload_wait_exceeded())
    }

    fn offload_long_wave_active(&self, now: Instant) -> bool {
        if self.turn != Turn::Offload {
            return false;
        }
        let Some(deadline) = self.offload_wave_deadline else {
            return false;
        };
        if now >= deadline {
            return false;
        }
        if self.offload_batches_active > 0 || self.active_offload_waiters() > 0 {
            return true;
        }
        self.offload_wave_idle_since
            .is_none_or(|idle| now.saturating_duration_since(idle) < OFFLOAD_WAVE_IDLE_GRACE)
    }

    fn offload_wave_open(&self, now: Instant) -> bool {
        self.turn == Turn::Offload
            && (self.offload_wave_remaining > 0 || self.offload_long_wave_active(now))
    }

    fn offload_wave_next_expiry(&self) -> Option<Instant> {
        if self.turn != Turn::Offload {
            return None;
        }
        let deadline = self.offload_wave_deadline?;
        if self.offload_batches_active == 0
            && self.active_offload_waiters() == 0
            && let Some(idle) = self.offload_wave_idle_since
        {
            return Some(deadline.min(idle + OFFLOAD_WAVE_IDLE_GRACE));
        }
        Some(deadline)
    }

    fn clear_offload_wave(&mut self) {
        self.turn = Turn::Peer;
        self.offload_wave_remaining = 0;
        self.offload_wave_deadline = None;
        self.offload_wave_idle_since = None;
    }

    fn maybe_arm_offload_wave(&mut self) -> bool {
        if self.peer_graphs_active == 0 && self.turn == Turn::Peer && self.offload_earned_turn() {
            let long_wait = self.offload_wait_exceeded();
            self.turn = Turn::Offload;
            // When foreground restores are waiting, grant the wave to waiting
            // inbound restores so background evictions cannot consume their slots.
            self.offload_wave_remaining = if self.inbound_batches_waiting > 0 {
                self.inbound_waiting_since = None;
                self.inbound_batches_waiting
            } else {
                self.outbound_waiting_since = None;
                self.active_offload_waiters()
            };
            let long_wave_budget = if self.elastic_cold_decode_pacing {
                self.elastic_cold_long_wave_budget
            } else {
                Some(OFFLOAD_LONG_WAVE_BUDGET)
            };
            self.offload_wave_deadline = long_wait
                .then_some(long_wave_budget)
                .flatten()
                .map(|budget| Instant::now() + budget);
            self.offload_wave_idle_since = None;
            self.peer_entries_while_offload_waiting = 0;
            true
        } else {
            false
        }
    }
}

/// Per-runtime gate serializing offload Copy Engine batches against peer-copy graphs.
///
/// Offload workers on different ranks may hold [`OffloadBatchGuard`] concurrently.
/// Multiple pipelined peer-copy graphs may hold [`PeerGraphGuard`] concurrently.
/// Peer-copy graphs take priority by default, yield a bounded concurrent wave to
/// waiting offload batches after [`MAX_PEER_STREAK_WHILE_INBOUND_WAITING`] (for
/// foreground `Direction::In` restores), [`MAX_PEER_STREAK_WHILE_OUTBOUND_WAITING`]
/// (for background `Direction::Out` evictions), or [`MAX_OFFLOAD_WAIT_BEFORE_YIELD`]
/// wall-clock wait behind long prefill chunks, and fail with a timeout error if an
/// offload batch fails to drain within [`PEER_GRAPH_GATE_TIMEOUT`]. Every guard
/// releases on drop including panic unwind.
#[derive(Default, Debug)]
pub struct CopyEngineGate {
    state: Mutex<State>,
    changed: Condvar,
}

impl CopyEngineGate {
    pub fn new() -> Self {
        Self::default()
    }

    /// Enable or disable single-window offload pacing when Elastic VMM has cold
    /// experts (`current_slots < max_slots`) under active decode.
    pub fn set_elastic_cold_decode_pacing(&self, enabled: bool) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.elastic_cold_decode_pacing = enabled;
    }

    /// Whether Elastic VMM cold-expert decode pacing is currently active.
    pub fn elastic_cold_decode_pacing(&self) -> bool {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.elastic_cold_decode_pacing
    }

    /// Pause or resume background `Direction::Out` Copy Engine batches between
    /// `BATCH_BYTES` windows while foreground `Direction::In` restores remain unaffected.
    ///
    /// Used on copy-gated PCIe hosts while active decode runs with comfortable VRAM
    /// headroom so any previously-started idle outbound checkpoint pauses cleanly
    /// without draining 2-frame peer-copy decode pipelines, then resumes immediately
    /// on idle, VRAM pressure, foreground inbound restore, or shutdown.
    pub fn set_outbound_paused(&self, paused: bool) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.outbound_paused == paused {
            return;
        }
        state.outbound_paused = paused;
        if paused {
            state.outbound_waiting_since = None;
            if state.turn == Turn::Offload {
                state.offload_wave_remaining =
                    state.offload_wave_remaining.min(state.inbound_batches_waiting);
                if state.inbound_batches_waiting == 0 {
                    state.clear_offload_wave();
                }
            }
            if state.inbound_batches_waiting == 0 {
                state.peer_entries_while_offload_waiting = 0;
            }
        } else if state.outbound_batches_waiting > 0 && state.outbound_waiting_since.is_none() {
            state.outbound_waiting_since = Some(Instant::now());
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

    /// True when waiting offload batches have earned the next Copy Engine turn so
    /// a pipelined executor should pause submitting additional frames until active
    /// peer-copy frames drain to zero.
    pub fn should_yield_to_offload(&self) -> bool {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.offload_wave_open(Instant::now()) || state.offload_earned_turn()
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
        let needs_wait = |s: &State, now: Instant| {
            s.offload_batches_active > 0
                || (s.peer_graphs_active == 0 && s.offload_wave_open(now))
        };
        if needs_wait(&state, Instant::now()) {
            state.peer_graphs_waiting += 1;
            let deadline = Instant::now() + timeout;
            loop {
                let now = Instant::now();
                if !needs_wait(&state, now) {
                    break;
                }
                let remaining = deadline.saturating_duration_since(now);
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
                let wait_step = if state.offload_batches_active == 0 {
                    state
                        .offload_wave_next_expiry()
                        .map(|expiry| remaining.min(expiry.saturating_duration_since(now)))
                        .unwrap_or(remaining)
                } else {
                    remaining
                };
                if wait_step.is_zero() {
                    continue;
                }
                let (guard, _) = self
                    .changed
                    .wait_timeout(state, wait_step)
                    .unwrap_or_else(|e| e.into_inner());
                state = guard;
            }
            state.peer_graphs_waiting = state.peer_graphs_waiting.saturating_sub(1);
        }
        state.clear_offload_wave();
        if state.active_offload_waiters() > 0 {
            state.peer_entries_while_offload_waiting += 1;
        } else {
            state.peer_entries_while_offload_waiting = 0;
        }
        state.peer_graphs_active += 1;
        Ok(PeerGraphGuard {
            gate: Arc::clone(self),
        })
    }

    fn offload_must_wait(s: &State, direction: Direction, now: Instant) -> bool {
        s.peer_graphs_active > 0
            || (direction == Direction::Out
                && (s.outbound_paused || s.inbound_batches_waiting > 0))
            || (s.peer_graphs_waiting > 0 && !s.offload_wave_open(now))
    }

    fn take_offload_lease(&self, state: &mut State) -> OffloadBatchGuard<'_> {
        let now = Instant::now();
        state.offload_wave_idle_since = None;
        if state.turn == Turn::Offload {
            if state.offload_wave_remaining > 0 {
                state.offload_wave_remaining -= 1;
            }
            if state.offload_wave_remaining == 0 && !state.offload_long_wave_active(now) {
                state.clear_offload_wave();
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
        if Self::offload_must_wait(&state, direction, Instant::now()) {
            match direction {
                Direction::In => {
                    if state.inbound_waiting_since.is_none() {
                        state.inbound_waiting_since = Some(Instant::now());
                    }
                    state.inbound_batches_waiting += 1;
                }
                Direction::Out => {
                    if !state.outbound_paused && state.outbound_waiting_since.is_none() {
                        state.outbound_waiting_since = Some(Instant::now());
                    }
                    state.outbound_batches_waiting += 1;
                }
            }
            #[cfg(test)]
            self.changed.notify_all();
            while Self::offload_must_wait(&state, direction, Instant::now()) {
                state = self.changed.wait(state).unwrap_or_else(|e| e.into_inner());
            }
            match direction {
                Direction::In => {
                    state.inbound_batches_waiting =
                        state.inbound_batches_waiting.saturating_sub(1);
                    if state.inbound_batches_waiting == 0 {
                        state.inbound_waiting_since = None;
                        if !state.outbound_paused
                            && state.outbound_batches_waiting > 0
                            && state.peer_graphs_waiting == 0
                        {
                            self.changed.notify_all();
                        }
                    }
                }
                Direction::Out => {
                    state.outbound_batches_waiting =
                        state.outbound_batches_waiting.saturating_sub(1);
                    if state.outbound_batches_waiting == 0 {
                        state.outbound_waiting_since = None;
                    }
                }
            }
        }
        self.take_offload_lease(&mut state)
    }

    /// Acquire an active offload batch lease immediately when no peer-copy graph blocks
    /// entry; returns `None` without waiting or mutating wait/wave counters otherwise.
    #[cfg(test)]
    pub fn try_enter_offload_batch(&self) -> Option<OffloadBatchGuard<'_>> {
        self.try_enter_offload_batch_for(Direction::In)
    }

    /// Direction-aware non-blocking variant of [`Self::enter_offload_batch_for`].
    pub fn try_enter_offload_batch_for(
        &self,
        direction: Direction,
    ) -> Option<OffloadBatchGuard<'_>> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if Self::offload_must_wait(&state, direction, Instant::now()) {
            return None;
        }
        Some(self.take_offload_lease(&mut state))
    }

    /// Wait until at least `count` offload batches are blocked inside
    /// [`Self::enter_offload_batch`] or [`Self::enter_offload_batch_for`],
    /// panicking if `timeout` elapses first.
    #[cfg(test)]
    pub(crate) fn wait_offload_waiting(&self, count: usize, timeout: Duration) {
        let deadline = Instant::now() + timeout;
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while state.inbound_batches_waiting + state.outbound_batches_waiting < count {
            let remaining = deadline.saturating_duration_since(Instant::now());
            assert!(
                !remaining.is_zero(),
                "timed out after {timeout:?} waiting for {count} offload batch(es) at CopyEngineGate (saw {})",
                state.inbound_batches_waiting + state.outbound_batches_waiting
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
        state.peer_graphs_active = state.peer_graphs_active.saturating_sub(1);
        if state.peer_graphs_active == 0 {
            if !state.maybe_arm_offload_wave() && state.active_offload_waiters() == 0 {
                state.peer_entries_while_offload_waiting = 0;
                if !state.offload_wave_open(Instant::now()) {
                    state.clear_offload_wave();
                }
            }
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
        state.offload_batches_active = state.offload_batches_active.saturating_sub(1);
        if state.offload_batches_active == 0 {
            if state.turn == Turn::Offload
                && state.offload_wave_deadline.is_some()
                && state.active_offload_waiters() == 0
            {
                state.offload_wave_idle_since = Some(Instant::now());
            }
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
            assert_eq!(state.inbound_batches_waiting + state.outbound_batches_waiting, 0);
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
            assert_eq!(state.inbound_batches_waiting + state.outbound_batches_waiting, 0);
            state.peer_graphs_waiting = 0;
        }
    }

    #[test]
    fn long_wait_offload_wave_caps_at_budget_so_peer_cannot_starve() {
        let gate = Arc::new(CopyEngineGate::new());
        let first_peer = gate.enter_peer_graph().unwrap();

        let stop = Arc::new(AtomicBool::new(false));
        let (waiting_tx, waiting_rx) = std::sync::mpsc::channel();
        let gate_offload = Arc::clone(&gate);
        let stop_c = Arc::clone(&stop);
        let worker = thread::spawn(move || {
            waiting_tx.send(()).unwrap();
            while !stop_c.load(Ordering::Acquire) {
                let _guard = gate_offload.enter_offload_batch();
                thread::sleep(Duration::from_millis(2));
            }
        });

        waiting_rx.recv().unwrap();
        thread::sleep(Duration::from_millis(65));
        let start = Instant::now();
        drop(first_peer);

        let second_peer = gate
            .enter_peer_graph_timeout(Duration::from_millis(500))
            .unwrap();
        let waited = start.elapsed();
        assert!(
            waited < Duration::from_millis(250),
            "peer graph waited {waited:?}, exceeding bounded long-wave lease"
        );
        stop.store(true, Ordering::Release);
        drop(second_peer);
        worker.join().unwrap();
    }

    #[test]
    fn elastic_cold_decode_pacing_caps_offload_turn_to_single_window_without_long_lease() {
        let gate = Arc::new(CopyEngineGate::new());
        {
            let mut st = gate.state.lock().unwrap();
            st.elastic_cold_long_wave_budget = None;
        }
        gate.set_elastic_cold_decode_pacing(true);
        assert!(gate.elastic_cold_decode_pacing());

        let first_peer = gate.enter_peer_graph().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let batches_before_second_peer = Arc::new(AtomicUsize::new(0));
        let second_peer_entered = Arc::new(AtomicBool::new(false));
        let (waiting_tx, waiting_rx) = std::sync::mpsc::channel();

        let gate_offload = Arc::clone(&gate);
        let stop_c = Arc::clone(&stop);
        let batches_c = Arc::clone(&batches_before_second_peer);
        let entered_c = Arc::clone(&second_peer_entered);
        let worker = thread::spawn(move || {
            waiting_tx.send(()).unwrap();
            while !stop_c.load(Ordering::Acquire) {
                let _guard = gate_offload.enter_offload_batch();
                if !entered_c.load(Ordering::Acquire) {
                    batches_c.fetch_add(1, Ordering::Relaxed);
                }
                thread::sleep(Duration::from_millis(2));
            }
        });

        waiting_rx.recv().unwrap();
        thread::sleep(Duration::from_millis(65));
        let start = Instant::now();
        drop(first_peer);

        let second_peer = gate
            .enter_peer_graph_timeout(Duration::from_millis(500))
            .unwrap();
        second_peer_entered.store(true, Ordering::Release);
        let waited = start.elapsed();
        let count = batches_before_second_peer.load(Ordering::Relaxed);
        assert!(
            count <= 2 && waited < Duration::from_millis(35),
            "expected single-window offload turn under elastic cold-decode pacing (batches={count}, waited={waited:?})"
        );
        stop.store(true, Ordering::Release);
        drop(second_peer);
        worker.join().unwrap();

        gate.set_elastic_cold_decode_pacing(false);
        assert!(!gate.elastic_cold_decode_pacing());
    }

    #[test]
    fn outbound_pause_holds_evictions_during_active_decode_without_blocking_inbound_or_peer_graphs()
    {
        let gate = Arc::new(CopyEngineGate::new());
        gate.set_outbound_paused(true);

        // 1. Waiting Direction::Out stays paused and NEVER triggers should_yield_to_offload()
        //    or blocks peer graphs even across >60 ms and 64 consecutive peer entries.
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
        thread::sleep(Duration::from_millis(65));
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
